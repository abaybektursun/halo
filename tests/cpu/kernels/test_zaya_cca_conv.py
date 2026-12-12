#!/usr/bin/env python
# Copyright 2026 Halo Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU unit and ``TRITON_INTERPRET=1`` tests for Kernel #18 (``halo.kernels.zaya_cca_conv``):
F+B parity (FP32 + BF16), exact ``doc_bleed == 0.0`` fwd & bwd, ``position_ids=None`` & ``cu_seqlens``,
``do_not_specialize`` AST + SM90 0-spill invariants, training-gated ``zaya.py`` dispatch guards,
env flag opt-outs, and ``ZayaForCausalLM`` integration."""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest
import torch
import triton
from transformers.models.zaya import ZayaConfig
from transformers.models.zaya.modeling_zaya import ZayaCCAProjection, ZayaForCausalLM
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import halo.kernels.zaya_cca_conv as zaya_kern
import halo.models.families.zaya as zaya_family
from halo.kernels.fused_profile import (
    ALL_PROMOTED_ENV_VAR,
    DEFAULT_ON_FUSED_KERNEL_FLAGS,
    get_fused_kernel_spec,
)
from halo.kernels.zaya_cca_conv import (
    eager_zaya_doc_causal_cca_conv,
    fused_zaya_cca_conv_enabled,
    fused_zaya_doc_causal_cca_conv,
)
from halo.models.families.zaya import (
    _document_causal_cca_conv,
    _same_document_masks,
    patch_zaya_packed_document_isolation,
)
from tests.common.models import TINY_ZAYA_CONFIG


def test_env_flags_and_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = get_fused_kernel_spec("HALO_FUSED_ZAYA_CCA_CONV")
    assert spec.default_on is True
    assert spec.read_at_import is False
    assert spec.module == "halo.kernels.zaya_cca_conv"
    assert "HALO_FUSED_ZAYA_CCA_CONV" in DEFAULT_ON_FUSED_KERNEL_FLAGS

    for key in (ALL_PROMOTED_ENV_VAR, "HALO_FUSED_ZAYA_CCA_CONV"):
        monkeypatch.delenv(key, raising=False)
    assert fused_zaya_cca_conv_enabled() is True

    monkeypatch.setenv("HALO_FUSED_ZAYA_CCA_CONV", "0")
    assert fused_zaya_cca_conv_enabled() is False

    monkeypatch.delenv("HALO_FUSED_ZAYA_CCA_CONV", raising=False)
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    assert fused_zaya_cca_conv_enabled() is False

    # Explicit per-kernel opt-in overrides HALO_FUSED_ALL_PROMOTED=0.
    monkeypatch.setenv("HALO_FUSED_ZAYA_CCA_CONV", "1")
    assert fused_zaya_cca_conv_enabled() is True


@pytest.mark.parametrize(
    ("env_override", "expected"),
    [
        ({}, 1),
        ({"HALO_FUSED_ZAYA_CCA_CONV": "0"}, 0),
        ({"HALO_FUSED_ALL_PROMOTED": "0"}, 0),
        ({"HALO_FUSED_ALL_PROMOTED": "0", "HALO_FUSED_ZAYA_CCA_CONV": "1"}, 1),
    ],
)
def test_env_flags_subprocess(env_override: dict[str, str], expected: int) -> None:
    env = os.environ.copy()
    for key in (ALL_PROMOTED_ENV_VAR, "HALO_FUSED_ZAYA_CCA_CONV"):
        env.pop(key, None)
    env.update(env_override)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from halo.kernels.zaya_cca_conv import fused_zaya_cca_conv_enabled; print(int(fused_zaya_cca_conv_enabled()))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert int(proc.stdout.strip()) == expected


def test_do_not_specialize_ast_and_triton_metadata() -> None:
    expected_dns = {
        "_cca_fwd": ["N", "T"],
        "_cca_bwd_x": ["N", "T"],
        "_cca_bwd_w": ["N", "T", "TPC"],
    }
    src = inspect.getsource(zaya_kern)
    tree = ast.parse(src)
    found: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected_dns:
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple)):
                            found[node.name] = [elt.value for elt in kw.value.elts if isinstance(elt, ast.Constant)]

    assert found == expected_dns
    for kname, dns_list in expected_dns.items():
        kern = getattr(zaya_kern, kname)
        actual_dns = [p.name for p in kern.params if p.do_not_specialize]
        assert actual_dns == dns_list, f"{kname}: expected {dns_list}, got {actual_dns}"
        static_names = ("C", "W", "BT", "BW", "IS_FP32") + (("S", "TPC") if kname != "_cca_bwd_w" else ())
        for static_name in static_names:
            matches = [p for p in kern.params if p.name == static_name]
            assert matches, f"{kname}: missing expected constexpr {static_name}"
            assert matches[0].is_constexpr and not matches[0].do_not_specialize


def test_sm90_all_5_kernels_compile_cleanly() -> None:
    """All 5 Zaya CCA Triton kernels compile cleanly to SM90 PTX & cubin (0 B spills on compose/bwd_w/chain)."""
    target = GPUTarget("cuda", 90, 32)
    ptxas_bin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas-blackwell"
    specs = [
        (
            "_cca_compose",
            {
                "dw_ptr": "*bf16",
                "gw_ptr": "*bf16",
                "db_ptr": "*bf16",
                "gb_ptr": "*bf16",
                "wc_ptr": "*bf16",
                "bias_ptr": "*fp32",
            },
            {"W": 64, "KD": 3, "KG": 2, "S": 4, "BW": 64},
            8,
            3,
        ),
        (
            "_cca_fwd",
            {
                "x_ptr": "*bf16",
                "w_ptr": "*bf16",
                "b_ptr": "*fp32",
                "doc_ptr": "*i32",
                "out_ptr": "*bf16",
                "N": "i32",
                "T": "i32",
            },
            {"C": 1024, "W": 64, "S": 4, "BT": 128, "BW": 64, "TPC": 4, "IS_FP32": False},
            8,
            3,
        ),
        (
            "_cca_bwd_x",
            {
                "dy_ptr": "*bf16",
                "w_ptr": "*bf16",
                "doc_ptr": "*i32",
                "dx_ptr": "*bf16",
                "N": "i32",
                "T": "i32",
            },
            {"C": 1024, "W": 64, "S": 4, "BT": 128, "BW": 64, "TPC": 4, "IS_FP32": False},
            8,
            3,
        ),
        (
            "_cca_bwd_w",
            {
                "x_ptr": "*bf16",
                "dy_ptr": "*bf16",
                "doc_ptr": "*i32",
                "pw_ptr": "*fp32",
                "pb_ptr": "*fp32",
                "N": "i32",
                "T": "i32",
                "G": "i32",
                "S": "i32",
                "TPC": "i32",
            },
            {"C": 1024, "W": 64, "BT": 128, "BW": 64, "IS_FP32": False},
            8,
            3,
        ),
        (
            "_cca_chain",
            {
                "d_ptr": "*fp32",
                "dw_ptr": "*bf16",
                "gw_ptr": "*bf16",
                "dB_ptr": "*fp32",
                "db_ptr": "*bf16",
                "agw_ptr": "*fp32",
                "adw_ptr": "*fp32",
                "adb_ptr": "*fp32",
                "q_ptr": "*bf16",
            },
            {"W": 64, "KD": 3, "KG": 2, "S": 4, "BW": 64},
            8,
            3,
        ),
    ]
    for name, sig, consts, nw, ns_ in specs:
        compiled = triton.compile(
            ASTSource(fn=getattr(zaya_kern, name), signature=sig, constexprs=consts),
            target=target,
            options={"num_warps": nw, "num_stages": ns_},
        )
        assert "ptx" in compiled.asm and compiled.asm["ptx"]
        if ptxas_bin.is_file():
            with (
                tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as ptx_f,
                tempfile.NamedTemporaryFile(suffix=".cubin") as cubin_f,
            ):
                ptx_f.write(compiled.asm["ptx"])
                ptx_f.flush()
                proc = subprocess.run(
                    [str(ptxas_bin), "-arch=sm_90a", "-v", ptx_f.name, "-o", cubin_f.name],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=60,
                )
                assert Path(cubin_f.name).stat().st_size > 0
                if name in ("_cca_compose", "_cca_bwd_w", "_cca_chain"):
                    assert "0 bytes spill stores, 0 bytes spill loads" in proc.stderr, (
                        f"{name} spilled:\n{proc.stderr}"
                    )


@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("boundary_mode", ["none", "position_ids", "cu_seqlens"])
def test_cpu_fallback_public_api_and_cu_seqlens_parity(with_bias: bool, boundary_mode: str) -> None:
    torch.manual_seed(11)
    B, T, G, W, Kd, Kg = 1, 15, 4, 8, 3, 2
    C = G * W
    x = torch.randn(B, T, C, dtype=torch.float32, requires_grad=True)
    dw = torch.randn(C, 1, Kd, dtype=torch.float32, requires_grad=True)
    db = torch.randn(C, dtype=torch.float32, requires_grad=True) if with_bias else None
    gw = torch.randn(C, W, Kg, dtype=torch.float32, requires_grad=True)
    gb = torch.randn(C, dtype=torch.float32, requires_grad=True) if with_bias else None

    pos = None
    cu = None
    if boundary_mode == "position_ids":
        pos = torch.cat([torch.arange(5), torch.arange(4), torch.arange(6)]).unsqueeze(0)
    elif boundary_mode == "cu_seqlens":
        cu = torch.tensor([0, 5, 9, 15], dtype=torch.int32)

    out = fused_zaya_doc_causal_cca_conv(x, dw, db, gw, gb, groups=G, position_ids=pos, cu_seqlens=cu)
    ref_pos = torch.cat([torch.arange(5), torch.arange(4), torch.arange(6)]).unsqueeze(0) if cu is not None else pos
    ref = eager_zaya_doc_causal_cca_conv(
        x.detach(),
        dw.detach(),
        None if db is None else db.detach(),
        gw.detach(),
        None if gb is None else gb.detach(),
        groups=G,
        position_ids=ref_pos,
    )
    torch.testing.assert_close(out, ref, rtol=0.0, atol=0.0)
    out.sum().backward()
    assert x.grad is not None and dw.grad is not None and gw.grad is not None
    if with_bias:
        assert db is not None and db.grad is not None
        assert gb is not None and gb.grad is not None


def test_empty_tensor_autograd() -> None:
    x = torch.empty((1, 0, 16), dtype=torch.float32, requires_grad=True)
    dw = torch.randn((16, 1, 3), dtype=torch.float32, requires_grad=True)
    db = torch.randn((16,), dtype=torch.float32, requires_grad=True)
    gw = torch.randn((16, 4, 2), dtype=torch.float32, requires_grad=True)
    gb = torch.randn((16,), dtype=torch.float32, requires_grad=True)
    out = fused_zaya_doc_causal_cca_conv(x, dw, db, gw, gb, groups=4)
    assert out.shape == (1, 0, 16)
    out.sum().backward()
    assert dw.grad is not None and db.grad is not None and gw.grad is not None and gb.grad is not None


def test_triton_interpret_fb_parity_doc_bleed_zero_and_gradcheck() -> None:
    """Run all 5 Triton kernels in ``TRITON_INTERPRET=1`` covering:
    1. Exact F+B parity in FP32 and BF16 across packed multi-doc, ``position_ids=None``,
       ``cu_seqlens``, ``bias=None``, small ``W < 16``, non-pow2 ``W``, and multi-row ``B > 1``.
    2. Strict ``doc_bleed == 0.0`` in BOTH forward and backward across packed document boundaries.
    3. Partial ``requires_grad`` masks (including frozen ``depthwise_bias`` with trainable ``grouped_weight``).
    4. Central finite-difference gradcheck in FP32 against FP64 reference.
    """
    script = textwrap.dedent(
        """
        import numpy as np
        import torch
        import triton.language as tl
        import triton.runtime.interpreter as _interp
        import halo.kernels.zaya_cca_conv as zc

        # Work around Triton 3.9 interpreter create_dot passing raw uint16 bf16 bit patterns to np.matmul.
        _orig_create_dot = _interp.InterpreterBuilder.create_dot

        def _bf16_aware_create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
            if a.dtype.scalar == tl.bfloat16 or b.dtype.scalar == tl.bfloat16:
                a_f32 = (
                    _interp._convert_float(a.data, a.dtype, tl.float32, None).view(np.float32)
                    if a.dtype.scalar == tl.bfloat16
                    else a.data
                )
                b_f32 = (
                    _interp._convert_float(b.data, b.dtype, tl.float32, None).view(np.float32)
                    if b.dtype.scalar == tl.bfloat16
                    else b.data
                )
                return _interp.TensorHandle(np.matmul(a_f32, b_f32, dtype=d.data.dtype) + d.data, d.dtype.scalar)
            return _orig_create_dot(self, a, b, d, input_precision, max_num_imprecise_acc)

        _interp.InterpreterBuilder.create_dot = _bf16_aware_create_dot

        # 1. F+B parity across FP32 & BF16, packed docs, position_ids=None, cu_seqlens, bias=None, B>1, non-pow2 W
        cases = [
            # (B, T, G, W, Kd, Kg, dtype, pos_kind, with_db, with_gb)
            (1, 24, 4, 16, 3, 2, torch.float32, "packed", True, True),
            (1, 24, 4, 16, 3, 2, torch.bfloat16, "packed", True, True),
            (2, 19, 3, 12, 2, 3, torch.float32, "packed_b", True, True),
            (2, 19, 3, 12, 2, 3, torch.bfloat16, "packed_1", True, True),
            (1, 20, 4, 8, 3, 2, torch.float32, "none", True, True),
            (1, 20, 4, 8, 3, 2, torch.bfloat16, "none", True, True),
            (1, 18, 2, 16, 2, 4, torch.float32, "cu_seqlens", True, True),
            (1, 16, 2, 16, 3, 2, torch.float32, "packed", False, False),
            (1, 16, 2, 16, 3, 2, torch.float32, "packed", True, False),
            (1, 16, 2, 16, 3, 2, torch.float32, "packed", False, True),
            (1, 16, 2, 16, 3, 2, torch.float32, "nonzero_start", True, True),
        ]
        for idx, (B, T, G, W, Kd, Kg, dt, pos_kind, with_db, with_gb) in enumerate(cases):
            torch.manual_seed(100 + idx)
            C = G * W
            x = torch.randn(B, T, C, dtype=dt, requires_grad=True)
            dw = (torch.randn(C, 1, Kd, dtype=dt) * 0.2).detach().requires_grad_(True)
            db = (torch.randn(C, dtype=dt) * 0.1).detach().requires_grad_(True) if with_db else None
            gw = (torch.randn(C, W, Kg, dtype=dt) * 0.15).detach().requires_grad_(True)
            gb = (torch.randn(C, dtype=dt) * 0.1).detach().requires_grad_(True) if with_gb else None

            pos = None
            cu = None
            if pos_kind == "packed":
                pos = torch.cat([torch.arange(7), torch.arange(5), torch.arange(T - 12)]).unsqueeze(0)
            elif pos_kind == "packed_b":
                r0 = torch.cat([torch.arange(6), torch.arange(4), torch.arange(T - 10)])
                r1 = torch.cat([torch.arange(0), torch.arange(1), torch.arange(1), torch.arange(T - 2)])
                pos = torch.stack([r0, r1], dim=0)
            elif pos_kind == "packed_1":
                pos = torch.cat([torch.arange(8), torch.arange(T - 8)]).unsqueeze(0)
            elif pos_kind == "cu_seqlens":
                cu = torch.tensor([0, 5, 11, T], dtype=torch.int32)
            elif pos_kind == "nonzero_start":
                pos = torch.tensor([[3, 4, 0, 1, 2, 0, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5]], dtype=torch.long)

            x_r = x.detach().clone().requires_grad_(True)
            dw_r = dw.detach().clone().requires_grad_(True)
            db_r = db.detach().clone().requires_grad_(True) if with_db else None
            gw_r = gw.detach().clone().requires_grad_(True)
            gb_r = gb.detach().clone().requires_grad_(True) if with_gb else None

            doc = zc._build_doc_ids(B, T, x.device, position_ids=pos, cu_seqlens=cu)
            out = zc._ZayaCCAConvFn.apply(x, dw, db, gw, gb, doc, G)
            ref = zc.eager_zaya_doc_causal_cca_conv(
                x_r, dw_r, db_r, gw_r, gb_r, groups=G, position_ids=pos, cu_seqlens=cu
            )
            assert out.shape == ref.shape and out.dtype == dt
            is_bf16 = dt == torch.bfloat16
            fwd_tol = 2e-2 if is_bf16 else 1e-4
            torch.testing.assert_close(out.float(), ref.float(), rtol=fwd_tol, atol=fwd_tol)

            dy = torch.randn_like(out)
            out.backward(dy)
            ref.backward(dy)

            bwd_tol = 5e-2 if is_bf16 else 5e-4
            for name, got, exp in (
                ("x", x.grad, x_r.grad),
                ("dw", dw.grad, dw_r.grad),
                ("db", None if db is None else db.grad, None if db_r is None else db_r.grad),
                ("gw", gw.grad, gw_r.grad),
                ("gb", None if gb is None else gb.grad, None if gb_r is None else gb_r.grad),
            ):
                if exp is None:
                    assert got is None, f"case {idx} {name} expected None"
                else:
                    assert got is not None and got.dtype == exp.dtype and got.shape == exp.shape
                    torch.testing.assert_close(got.float(), exp.float(), rtol=bwd_tol, atol=bwd_tol)

        # 2. Exact doc_bleed == 0.0 in BOTH forward AND backward across packed document boundaries!
        for dt in (torch.float32, torch.bfloat16):
            torch.manual_seed(777)
            B, T, G, W, Kd, Kg = 1, 20, 4, 16, 3, 2
            C = G * W
            doc_a_len = 9
            pos = torch.cat([torch.arange(doc_a_len), torch.arange(T - doc_a_len)]).unsqueeze(0)
            doc = zc._build_doc_ids(B, T, torch.device("cpu"), position_ids=pos)

            x1 = torch.randn(B, T, C, dtype=dt, requires_grad=True)
            x2 = x1.detach().clone()
            x2[:, :doc_a_len] = torch.randn(B, doc_a_len, C, dtype=dt) * 10.0  # drastically perturb doc A!
            x2.requires_grad_(True)
            dw = (torch.randn(C, 1, Kd, dtype=dt) * 0.25)
            db = (torch.randn(C, dtype=dt) * 0.1)
            gw = (torch.randn(C, W, Kg, dtype=dt) * 0.2)
            gb = (torch.randn(C, dtype=dt) * 0.1)

            y1 = zc._ZayaCCAConvFn.apply(x1, dw, db, gw, gb, doc, G)
            y2 = zc._ZayaCCAConvFn.apply(x2, dw, db, gw, gb, doc, G)
            fwd_bleed = (y1[:, doc_a_len:] - y2[:, doc_a_len:]).abs().max().item()
            assert fwd_bleed == 0.0, f"Forward doc_bleed={fwd_bleed} for {dt}"

            # Upstream gradient ONLY on doc B -> doc A input grad MUST be identically 0.0!
            dy = torch.zeros_like(y1)
            dy[:, doc_a_len:] = torch.randn(B, T - doc_a_len, C, dtype=dt)
            y1.backward(dy)
            bwd_bleed_a = x1.grad[:, :doc_a_len].abs().max().item()
            assert bwd_bleed_a == 0.0, f"Backward doc_bleed into doc A={bwd_bleed_a} for {dt}"

            # And doc B input grad must be unaffected when doc A changes!
            y2.backward(dy)
            bwd_bleed_b = (x1.grad[:, doc_a_len:] - x2.grad[:, doc_a_len:]).abs().max().item()
            assert bwd_bleed_b == 0.0, f"Backward doc_bleed into doc B={bwd_bleed_b} for {dt}"

        # 3. Partial requires_grad masks (including frozen db with trainable gw!)
        for mask in (
            (True, False, False, False, False),
            (False, True, False, False, False),
            (False, False, True, False, False),
            (False, False, False, True, False),
            (False, False, False, False, True),
            (True, False, False, True, False),
        ):
            torch.manual_seed(42)
            B, T, G, W, Kd, Kg = 1, 12, 2, 16, 3, 2
            C = G * W
            x = torch.randn(B, T, C, requires_grad=mask[0])
            dw = torch.randn(C, 1, Kd, requires_grad=mask[1])
            db = torch.randn(C, requires_grad=mask[2])
            gw = torch.randn(C, W, Kg, requires_grad=mask[3])
            gb = torch.randn(C, requires_grad=mask[4])
            doc = zc._build_doc_ids(B, T, x.device)
            out = zc._ZayaCCAConvFn.apply(x, dw, db, gw, gb, doc, G)
            dy = torch.randn_like(out)
            out.backward(dy)

            # Check grad presence and exact match when gw trains with frozen db
            for t_in, need in zip((x, dw, db, gw, gb), mask, strict=True):
                assert (t_in.grad is not None) == need
            if mask[3]:
                gw_r = gw.detach().clone().requires_grad_(True)
                ref = zc.eager_zaya_doc_causal_cca_conv(x.detach(), dw.detach(), db.detach(), gw_r, gb.detach(), groups=G)
                ref.backward(dy)
                torch.testing.assert_close(gw.grad, gw_r.grad, rtol=1e-4, atol=1e-4)

        # 4. Central finite-difference gradcheck in FP32 vs FP64 reference
        torch.manual_seed(999)
        B, T, G, W, Kd, Kg = 1, 10, 2, 8, 3, 2
        C = G * W
        pos = torch.cat([torch.arange(4), torch.arange(6)]).unsqueeze(0)
        doc = zc._build_doc_ids(B, T, torch.device("cpu"), position_ids=pos)
        x = torch.randn(B, T, C, dtype=torch.float32, requires_grad=True)
        dw = (torch.randn(C, 1, Kd, dtype=torch.float32) * 0.3).detach().requires_grad_(True)
        db = (torch.randn(C, dtype=torch.float32) * 0.2).detach().requires_grad_(True)
        gw = (torch.randn(C, W, Kg, dtype=torch.float32) * 0.2).detach().requires_grad_(True)
        gb = (torch.randn(C, dtype=torch.float32) * 0.2).detach().requires_grad_(True)
        probe = torch.randn(B, T, C, dtype=torch.float32)

        out = zc._ZayaCCAConvFn.apply(x, dw, db, gw, gb, doc, G)
        (out * probe).sum().backward()

        probe64 = probe.double()
        base64 = [t.detach().double() for t in (x, dw, db, gw, gb)]
        eps_fd = 1e-6
        for idx_p, (t_in, label) in enumerate(zip((x, dw, db, gw, gb), ("x", "dw", "db", "gw", "gb"), strict=True)):
            v = torch.randn_like(t_in)
            v = v / v.norm()
            v64 = v.double()
            args_p = list(base64)
            args_m = list(base64)
            args_p[idx_p] = base64[idx_p] + eps_fd * v64
            args_m[idx_p] = base64[idx_p] - eps_fd * v64
            lp = (zc.eager_zaya_doc_causal_cca_conv(*args_p, groups=G, position_ids=pos) * probe64).sum().item()
            lm = (zc.eager_zaya_doc_causal_cca_conv(*args_m, groups=G, position_ids=pos) * probe64).sum().item()
            fd = (lp - lm) / (2.0 * eps_fd)
            ana = (t_in.grad.double() * v64).sum().item()
            assert abs(fd - ana) <= 1e-4 * max(1.0, abs(fd)), f"FD mismatch {label}: {fd=} vs {ana=}"

        print("ZAYA_CCA_TRITON_INTERPRET_ALL_PASS")
        """
    )
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"TRITON_INTERPRET subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZAYA_CCA_TRITON_INTERPRET_ALL_PASS" in proc.stdout


def test_zaya_dispatch_training_gate_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``zaya._document_causal_cca_conv`` strictly gates fused dispatch on training
    (``torch.is_grad_enabled()``), CUDA, not compiling, env flags, and no conv hooks."""
    torch.manual_seed(5)
    config = ZayaConfig(**TINY_ZAYA_CONFIG)
    projection = ZayaCCAProjection(config, layer_idx=0)
    C = projection.conv_qk_depthwise.in_channels
    qk = torch.randn(1, 10, C)
    pos = torch.cat([torch.arange(4), torch.arange(6)]).unsqueeze(0)
    same_doc = _same_document_masks(pos, 10, projection.conv_kernel_size, qk.device)

    called: list[str] = []

    def _spy_fused(qk_states, dw, db, gw, gb, *, groups, position_ids=None, cu_seqlens=None):
        called.append("fused")
        return eager_zaya_doc_causal_cca_conv(
            qk_states, dw, db, gw, gb, groups=groups, position_ids=position_ids, cu_seqlens=cu_seqlens
        )

    monkeypatch.setattr(zaya_family, "fused_zaya_doc_causal_cca_conv", _spy_fused)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    monkeypatch.delenv("HALO_FUSED_ZAYA_CCA_CONV", raising=False)

    # 1. Training (grad_enabled) + CUDA + not compiling -> dispatches to fused!
    with torch.enable_grad():
        out_fused = _document_causal_cca_conv(projection, qk, same_doc, position_ids=pos)
    assert called == ["fused"]

    # 2. Inference (no_grad) -> MUST stay on eager (zero inference regression)!
    called.clear()
    with torch.no_grad():
        out_infer = _document_causal_cca_conv(projection, qk, same_doc, position_ids=pos)
    assert called == []
    torch.testing.assert_close(out_fused.detach(), out_infer, rtol=1e-5, atol=1e-6)

    # 3. Compiling -> MUST stay on eager!
    called.clear()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.enable_grad():
        _ = _document_causal_cca_conv(projection, qk, same_doc, position_ids=pos)
    assert called == []
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # 4. HALO_FUSED_ZAYA_CCA_CONV=0 -> MUST stay on eager!
    called.clear()
    monkeypatch.setenv("HALO_FUSED_ZAYA_CCA_CONV", "0")
    with torch.enable_grad():
        _ = _document_causal_cca_conv(projection, qk, same_doc, position_ids=pos)
    assert called == []
    monkeypatch.delenv("HALO_FUSED_ZAYA_CCA_CONV", raising=False)

    # 5. HALO_FUSED_ALL_PROMOTED=0 -> MUST stay on eager!
    called.clear()
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    with torch.enable_grad():
        _ = _document_causal_cca_conv(projection, qk, same_doc, position_ids=pos)
    assert called == []
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)

    # 6. Forward hook on conv_qk_depthwise -> MUST stay on eager!
    called.clear()
    handle = projection.conv_qk_depthwise.register_forward_hook(lambda _m, _i, o: o)
    try:
        with torch.enable_grad():
            _ = _document_causal_cca_conv(projection, qk, same_doc, position_ids=pos)
        assert called == []
    finally:
        handle.remove()

    # After removing hook, fused dispatches again!
    called.clear()
    with torch.enable_grad():
        _ = _document_causal_cca_conv(projection, qk, same_doc, position_ids=pos)
    assert called == ["fused"]


def test_zaya_model_integration_training_vs_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end ``ZayaForCausalLM`` integration test verifying exact F+B logit & grad parity
    and training-only fused dispatch across packed multi-document sequences."""
    patch_zaya_packed_document_isolation()
    torch.manual_seed(1234)
    model_fused = ZayaForCausalLM(ZayaConfig(**{**TINY_ZAYA_CONFIG, "experts_implementation": "eager"})).train()
    model_eager = ZayaForCausalLM(ZayaConfig(**{**TINY_ZAYA_CONFIG, "experts_implementation": "eager"})).train()
    model_eager.load_state_dict(model_fused.state_dict())

    input_ids = torch.randint(4, 512, (1, 12))
    position_ids = torch.cat([torch.arange(5), torch.arange(7)]).unsqueeze(0)

    # Eager baseline F+B
    monkeypatch.setenv("HALO_FUSED_ZAYA_CCA_CONV", "0")
    logits_eager = model_eager(input_ids=input_ids, position_ids=position_ids, use_cache=False).logits
    logits_eager.float().pow(2).mean().backward()

    # Fused dispatch spy (simulating CUDA)
    dispatch_count = 0
    orig_fused = zaya_family.fused_zaya_doc_causal_cca_conv

    def _counting_fused(*args, **kwargs):
        nonlocal dispatch_count
        dispatch_count += 1
        return orig_fused(*args, **kwargs)

    monkeypatch.delenv("HALO_FUSED_ZAYA_CCA_CONV", raising=False)
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    monkeypatch.setattr(zaya_family, "fused_zaya_doc_causal_cca_conv", _counting_fused)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    monkeypatch.setattr(zaya_kern, "_can_use_triton_zaya_cca_conv", lambda *_a, **_kw: False)

    logits_fused = model_fused(input_ids=input_ids, position_ids=position_ids, use_cache=False).logits
    assert dispatch_count == len(model_fused.model.layers)
    logits_fused.float().pow(2).mean().backward()

    torch.testing.assert_close(logits_fused, logits_eager, rtol=1e-5, atol=1e-6)
    for (name, p_f), (_, p_e) in zip(model_fused.named_parameters(), model_eager.named_parameters(), strict=True):
        if p_e.grad is None:
            assert p_f.grad is None, name
        else:
            assert p_f.grad is not None, name
            torch.testing.assert_close(p_f.grad, p_e.grad, rtol=1e-5, atol=1e-6)

    # Under no_grad, ZayaForCausalLM must NOT dispatch to fused!
    dispatch_count = 0
    with torch.no_grad():
        _ = model_fused(input_ids=input_ids, position_ids=position_ids, use_cache=False)
    assert dispatch_count == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
