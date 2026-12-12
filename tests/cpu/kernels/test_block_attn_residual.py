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

"""CPU unit and ``TRITON_INTERPRET=1`` tests for promoted BlockAttentionResidual v2
(``halo.kernels.block_attn_residual``): F+B parity, finite-difference gradcheck, bit-exact
``M=1`` vs ``M=5[0]`` Theseus stability, ``torch.compile(fullgraph=True)`` 0-break/0-recompile,
``do_not_specialize`` AST + SM90 0-spill invariants, and env flag opt-outs."""

from __future__ import annotations

import ast
import inspect
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest
import torch
import torch._dynamo
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import halo.kernels.block_attn_residual as bar_mod
from halo.kernels.block_attn_residual import (
    _eager_block_attention_residual,
    fused_block_attention_residual,
    fused_block_attn_residual_compiled_enabled,
    fused_block_attn_residual_enabled,
)
from halo.kernels.fused_profile import (
    ALL_PROMOTED_ENV_VAR,
    DEFAULT_ON_FUSED_KERNEL_FLAGS,
    get_fused_kernel_spec,
)


def _reference_block_attn_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    *,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + eps)
    if norm_weight is not None:
        normed = normed * norm_weight.float()
    q2d = queries.float().view(-1, partial_block_states.shape[-1])
    weights = (normed @ q2d.T * (partial_block_states.shape[-1] ** -0.5)).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def test_env_flags_default_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = get_fused_kernel_spec("HALO_FUSED_BLOCK_ATTN_RESIDUAL")
    assert spec.default_on is True
    assert spec.module == "halo.kernels.block_attn_residual"
    assert "HALO_FUSED_BLOCK_ATTN_RESIDUAL" in DEFAULT_ON_FUSED_KERNEL_FLAGS

    for key in (ALL_PROMOTED_ENV_VAR, "HALO_FUSED_BLOCK_ATTN_RESIDUAL", "HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED"):
        monkeypatch.delenv(key, raising=False)
    assert fused_block_attn_residual_enabled() is True
    assert fused_block_attn_residual_compiled_enabled() is False

    # Opt-in HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED=1 enables the custom_op compiled path.
    monkeypatch.setenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED", "1")
    assert fused_block_attn_residual_enabled() is True
    assert fused_block_attn_residual_compiled_enabled() is True

    monkeypatch.setenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED", "0")
    assert fused_block_attn_residual_enabled() is True
    assert fused_block_attn_residual_compiled_enabled() is False

    monkeypatch.delenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED", raising=False)
    monkeypatch.setenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL", "0")
    assert fused_block_attn_residual_enabled() is False
    assert fused_block_attn_residual_compiled_enabled() is False

    # Even explicit compiled opt-in stays off when the base kernel is disabled.
    monkeypatch.setenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED", "1")
    assert fused_block_attn_residual_compiled_enabled() is False

    monkeypatch.delenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL", raising=False)
    monkeypatch.delenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED", raising=False)
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    assert fused_block_attn_residual_enabled() is False
    assert fused_block_attn_residual_compiled_enabled() is False

    # HALO_FUSED_ALL_PROMOTED=1 must not silently enable the compiled custom_op path.
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "1")
    assert fused_block_attn_residual_enabled() is True
    assert fused_block_attn_residual_compiled_enabled() is False

    # Explicit per-kernel opt-in overrides global HALO_FUSED_ALL_PROMOTED=0.
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    monkeypatch.setenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL", "1")
    assert fused_block_attn_residual_enabled() is True
    assert fused_block_attn_residual_compiled_enabled() is False
    monkeypatch.setenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED", "1")
    assert fused_block_attn_residual_compiled_enabled() is True


@pytest.mark.parametrize(
    ("env_override", "expected"),
    [
        ({}, (1, 0)),
        ({"HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED": "1"}, (1, 1)),
        ({"HALO_FUSED_ALL_PROMOTED": "1"}, (1, 0)),
        ({"HALO_FUSED_BLOCK_ATTN_RESIDUAL": "0"}, (0, 0)),
        ({"HALO_FUSED_BLOCK_ATTN_RESIDUAL": "0", "HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED": "1"}, (0, 0)),
        ({"HALO_FUSED_ALL_PROMOTED": "0"}, (0, 0)),
        ({"HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED": "0"}, (1, 0)),
        ({"HALO_FUSED_ALL_PROMOTED": "0", "HALO_FUSED_BLOCK_ATTN_RESIDUAL": "1"}, (1, 0)),
        (
            {
                "HALO_FUSED_ALL_PROMOTED": "0",
                "HALO_FUSED_BLOCK_ATTN_RESIDUAL": "1",
                "HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED": "1",
            },
            (1, 1),
        ),
    ],
)
def test_env_flags_subprocess_opt_out(env_override: dict[str, str], expected: tuple[int, int]) -> None:
    env = os.environ.copy()
    for key in (ALL_PROMOTED_ENV_VAR, "HALO_FUSED_BLOCK_ATTN_RESIDUAL", "HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED"):
        env.pop(key, None)
    env.update(env_override)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from halo.kernels.block_attn_residual import "
                "fused_block_attn_residual_enabled, fused_block_attn_residual_compiled_enabled; "
                "print(int(fused_block_attn_residual_enabled()), int(fused_block_attn_residual_compiled_enabled()))"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    got = tuple(int(x) for x in proc.stdout.strip().split())
    assert got == expected


def test_do_not_specialize_ast_and_triton_metadata() -> None:
    expected_dns = {
        "_decode_stage1_k": ["n_tokens"],
        "_decode_stage2_combine_k": ["n_tokens"],
        "_train_fwd_k": ["n_tokens"],
        "_train_bwd_scalars_k": ["n_tokens"],
        "_train_bwd_apply_k": ["n_tokens", "chunk_size"],
        "_dq_reduce_k": ["n_cta"],
    }
    src = inspect.getsource(bar_mod)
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
        kern = getattr(bar_mod, kname)
        actual_dns = [p.name for p in kern.params if p.do_not_specialize]
        assert actual_dns == dns_list, f"{kname}: expected {dns_list}, got {actual_dns}"
        for static_name in ("BLOCK_H", "Q_PAD", "K_PAD", "HS_PAD", "SAVE_BWD", "NEEDS_DB", "NEEDS_DP", "NEEDS_DQ"):
            matches = [p for p in kern.params if p.name == static_name]
            if matches:
                assert matches[0].is_constexpr and not matches[0].do_not_specialize


def test_sm90_v2_kernels_fp64_scalars_and_zero_spills() -> None:
    """All 6 promoted v2 kernels compile cleanly for SM90 with fp64 scalars and emit 0 B PTXAS spills."""
    target = GPUTarget("cuda", 90, 32)
    ptxas_bin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas-blackwell"

    specs = [
        (
            "_decode_stage1_k",
            {
                "BS": "*bf16",
                "PBS": "*bf16",
                "QP": "*fp32",
                "PARTIALS": "*fp32",
                "n_tokens": "i32",
                "K": "i32",
                "KP1": "i32",
                "Q": "i32",
                "H": "i32",
                "HS": "i32",
            },
            {"BLOCK_H": 128, "Q_PAD": 2},
            4,
            3,
        ),
        (
            "_decode_stage2_combine_k",
            {
                "BS": "*bf16",
                "PBS": "*bf16",
                "PARTIALS": "*fp32",
                "OUT": "*fp32",
                "n_tokens": "i32",
                "K": "i32",
                "KP1": "i32",
                "Q": "i32",
                "H": "i32",
                "HS": "i32",
                "inv_h": "fp64",
                "eps": "fp64",
                "scale": "fp64",
                "W_SAVE": "*fp32",
                "RSTD_SAVE": "*fp32",
            },
            {"BLOCK_H": 128, "HS_PAD": 32, "K_PAD": 16, "Q_PAD": 4, "SAVE_BWD": True},
            4,
            3,
        ),
        (
            "_train_fwd_k",
            {
                "BS": "*bf16",
                "PBS": "*bf16",
                "QP": "*fp32",
                "OUT": "*fp32",
                "W_SAVE": "*fp32",
                "RSTD_SAVE": "*fp32",
                "n_tokens": "i32",
                "K": "i32",
                "KP1": "i32",
                "Q": "i32",
                "H": "i32",
                "inv_h": "fp64",
                "eps": "fp64",
                "scale": "fp64",
            },
            {"BLOCK_H": 256, "K_PAD": 16, "Q_PAD": 4, "SAVE_BWD": True},
            8,
            2,
        ),
        (
            "_train_bwd_scalars_k",
            {
                "BS": "*bf16",
                "PBS": "*bf16",
                "QP": "*fp32",
                "G": "*fp32",
                "W_SAVE": "*fp32",
                "RSTD_SAVE": "*fp32",
                "A_OUT": "*fp32",
                "B_OUT": "*fp32",
                "E_OUT": "*fp32",
                "n_tokens": "i32",
                "K": "i32",
                "KP1": "i32",
                "Q": "i32",
                "H": "i32",
                "inv_h": "fp64",
                "scale": "fp64",
            },
            {"BLOCK_H": 256, "K_PAD": 16, "Q_PAD": 4},
            8,
            2,
        ),
        (
            "_train_bwd_apply_k",
            {
                "BS": "*bf16",
                "PBS": "*bf16",
                "QP": "*fp32",
                "G": "*fp32",
                "A_IN": "*fp32",
                "B_IN": "*fp32",
                "E_IN": "*fp32",
                "DBS": "*bf16",
                "DPBS": "*bf16",
                "DQP": "*fp32",
                "n_tokens": "i32",
                "chunk_size": "i32",
                "K": "i32",
                "KP1": "i32",
                "Q": "i32",
                "H": "i32",
            },
            {"BLOCK_H": 256, "Q_PAD": 4, "NEEDS_DB": True, "NEEDS_DP": True, "NEEDS_DQ": True},
            4,
            2,
        ),
        (
            "_dq_reduce_k",
            {
                "DQP": "*fp32",
                "DQ": "*fp32",
                "n_cta": "i32",
                "Q": "i32",
                "H": "i32",
            },
            {"BLOCK_H": 256},
            4,
            3,
        ),
    ]
    for name, sig, consts, nw, ns_ in specs:
        compiled = triton.compile(
            ASTSource(fn=getattr(bar_mod, name), signature=sig, constexprs=consts),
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
                assert "0 bytes spill stores, 0 bytes spill loads" in proc.stderr, f"{name} spilled:\n{proc.stderr}"
                m = re.search(r"Used (\d+) registers", proc.stderr)
                assert m is not None and int(m.group(1)) <= 64, f"{name} reg spike:\n{proc.stderr}"


@pytest.mark.parametrize("k_blocks", [0, 1, 8, 20])
@pytest.mark.parametrize("n_queries", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_weight", [False, True])
def test_cpu_fallback_public_api_and_empty_inputs(
    k_blocks: int, n_queries: int, dtype: torch.dtype, with_weight: bool
) -> None:
    torch.manual_seed(17 + k_blocks * 10 + n_queries)
    h = 64
    bs = torch.randn(2, 5, k_blocks, h, dtype=dtype, requires_grad=True)
    pbs = torch.randn(2, 5, h, dtype=dtype, requires_grad=True)
    q = torch.randn(n_queries, h, dtype=torch.float32, requires_grad=True)
    nw = torch.randn(h, dtype=torch.float32, requires_grad=True) if with_weight else None

    bs_r = bs.detach().clone().requires_grad_(True)
    pbs_r = pbs.detach().clone().requires_grad_(True)
    q_r = q.detach().clone().requires_grad_(True)
    nw_r = nw.detach().clone().requires_grad_(True) if nw is not None else None

    out = fused_block_attention_residual(bs, pbs, q, norm_weight=nw, eps=1e-6)
    ref = _reference_block_attn_residual(bs_r, pbs_r, q_r, norm_weight=nw_r, eps=1e-6)
    assert out.dtype == torch.float32
    assert out.shape == (2, 5, n_queries, h)
    torch.testing.assert_close(out, ref, rtol=0.0, atol=0.0)

    g = torch.randn_like(out)
    out.backward(g)
    ref.backward(g)
    torch.testing.assert_close(pbs.grad, pbs_r.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(q.grad, q_r.grad, rtol=0.0, atol=0.0)
    if k_blocks > 0:
        torch.testing.assert_close(bs.grad, bs_r.grad, rtol=0.0, atol=0.0)
    if nw is not None and nw_r is not None:
        torch.testing.assert_close(nw.grad, nw_r.grad, rtol=0.0, atol=0.0)


def test_empty_tokens_and_empty_queries_autograd() -> None:
    bs = torch.empty((0, 4, 32), dtype=torch.float32, requires_grad=True)
    pbs = torch.empty((0, 32), dtype=torch.float32, requires_grad=True)
    q = torch.randn((2, 32), dtype=torch.float32, requires_grad=True)
    out = fused_block_attention_residual(bs, pbs, q)
    assert out.shape == (0, 2, 32) and out.dtype == torch.float32
    out.sum().backward()
    assert bs.grad is not None and pbs.grad is not None and q.grad is not None

    bs2 = torch.randn((2, 3, 32), dtype=torch.float32, requires_grad=True)
    pbs2 = torch.randn((2, 32), dtype=torch.float32, requires_grad=True)
    q2 = torch.empty((0, 32), dtype=torch.float32, requires_grad=True)
    out2 = fused_block_attention_residual(bs2, pbs2, q2)
    assert out2.shape == (2, 0, 32) and out2.dtype == torch.float32


def test_triton_interpret_fb_parity_gradcheck_theseus_and_fullgraph_compile() -> None:
    """Run all promoted v2 Triton kernels in a ``TRITON_INTERPRET=1`` subprocess covering:
    1. Exact F+B parity across K=(0,1,4,8,17), Q=(1,2,4), N=(1,5,16,64,70), H=(64,256,300), BF16/FP32/mixed.
    2. Central finite-difference gradcheck in FP32 for K=(0,4), Q=(2,4) on both Split-H and train_fwd paths.
    3. Bit-exact ``M=1`` vs ``M=5[0]`` vs ``M=16[0]`` parity (``max_abs == 0.0``) for Compiled Theseus 2.0.
    4. ``torch.compile(fullgraph=True)`` 0 graph breaks & 0 steady recompiles across M=(1,5,8,16) (infer & train).
    """
    script = textwrap.dedent(
        """
        import torch
        import torch._dynamo
        import halo.kernels.block_attn_residual as bar

        def ref_fn(bs, pbs, q, eps=1e-6):
            return bar._eager_block_attention_residual(bs, pbs, q, None, eps)

        # 1. F+B numerical parity across Split-H (n<=64, H>=256) and train_fwd (n>64 or H<256),
        #    covering K=(0,1,4,8,17), Q=(1,2,4), N=(1,5,16,64,70), H=(64,256,300), FP32/BF16/mixed.
        cases = [
            # (N, K, Q, H, bs_dtype, pbs_dtype, q_dtype)
            (1, 0, 2, 256, torch.bfloat16, torch.bfloat16, torch.float32),
            (5, 1, 2, 256, torch.bfloat16, torch.bfloat16, torch.float32),
            (16, 4, 4, 256, torch.bfloat16, torch.float32, torch.float32),
            (64, 8, 2, 256, torch.bfloat16, torch.bfloat16, torch.float32),
            (70, 8, 4, 256, torch.bfloat16, torch.float32, torch.float32),
            (5, 8, 2, 300, torch.float32, torch.float32, torch.float32),
            (4, 17, 2, 256, torch.float32, torch.float32, torch.float32),
            (3, 4, 1, 64, torch.float32, torch.float32, torch.float32),
            (64, 0, 4, 64, torch.bfloat16, torch.bfloat16, torch.float32),
            (5, 4, 2, 256, torch.float32, torch.float32, torch.bfloat16),
        ]
        for idx, (N, K, Q, H, bs_dt, pbs_dt, q_dt) in enumerate(cases):
            torch.manual_seed(100 + idx)
            bs = torch.randn(1, N, K, H, dtype=bs_dt, requires_grad=True)
            pbs = torch.randn(1, N, H, dtype=pbs_dt, requires_grad=True)
            q = torch.randn(Q, H, dtype=q_dt, requires_grad=True)
            bs_r = bs.detach().clone().requires_grad_(True)
            pbs_r = pbs.detach().clone().requires_grad_(True)
            q_r = q.detach().clone().requires_grad_(True)

            out = bar._FusedBlockAttnResV2.apply(bs, pbs, q, 1e-6)
            ref = ref_fn(bs_r, pbs_r, q_r, 1e-6)
            assert out.shape == ref.shape and out.dtype == torch.float32
            fwd_err = (out - ref).abs().max().item()
            assert fwd_err < 1e-4, f"case {idx} fwd_err={fwd_err}"

            # Also check inference custom_op matches forward bit-for-bit/tightly
            out_inf = bar._bar_v2_custom_infer(bs.detach(), pbs.detach(), q.detach(), 1e-6)
            assert torch.equal(out.detach(), out_inf), f"case {idx} infer vs train_fwd mismatch"

            g = torch.randn_like(out)
            out.backward(g)
            ref.backward(g)
            for name, got, exp in (("bs", bs.grad, bs_r.grad), ("pbs", pbs.grad, pbs_r.grad), ("q", q.grad, q_r.grad)):
                assert got is not None and exp is not None
                assert got.shape == exp.shape and got.dtype == exp.dtype
                if got.numel() == 0:
                    continue
                is_bf16 = got.dtype == torch.bfloat16
                tol = 2e-2 if is_bf16 else 2e-4
                torch.testing.assert_close(got.float(), exp.float(), rtol=tol, atol=tol)

        # Partial requires_grad masks
        for need_bs, need_pbs, need_q in ((True, False, False), (False, True, False), (False, False, True), (True, True, False)):
            torch.manual_seed(77)
            bs = torch.randn(2, 3, 4, 256, dtype=torch.float32, requires_grad=need_bs)
            pbs = torch.randn(2, 3, 256, dtype=torch.float32, requires_grad=need_pbs)
            q = torch.randn(2, 256, dtype=torch.float32, requires_grad=need_q)
            out = bar._FusedBlockAttnResV2.apply(bs, pbs, q, 1e-6)
            out.sum().backward()
            assert (bs.grad is not None) == need_bs
            assert (pbs.grad is not None) == need_pbs
            assert (q.grad is not None) == need_q

        # 2. Central finite-difference gradcheck (FP64 mathematical FD vs v2 Triton analytical grad) across K=(0, 4), Q=(2, 4), H=(64, 256)
        eps_fd = 1e-6
        for K, Q, H in ((0, 2, 256), (4, 2, 256), (4, 4, 64)):
            torch.manual_seed(300 + K * 10 + Q + H)
            bs = torch.randn(2, K, H, dtype=torch.float32, requires_grad=True)
            pbs = torch.randn(2, H, dtype=torch.float32, requires_grad=True)
            q = torch.randn(Q, H, dtype=torch.float32, requires_grad=True)
            probe = torch.randn(2, Q, H, dtype=torch.float32)

            out = bar._FusedBlockAttnResV2.apply(bs, pbs, q, 1e-6)
            (out * probe).sum().backward()

            probe64 = probe.double()
            def _loss_fp64(b_, p_, q_):
                st = torch.cat([b_, p_.unsqueeze(-2)], dim=-2).double()
                nm = st * torch.rsqrt(st.square().mean(dim=-1, keepdim=True) + 1e-6)
                w = (nm @ q_.double().T * (H ** -0.5)).softmax(dim=-2)
                return ((w.transpose(-1, -2) @ nm) * probe64).sum().item()

            # Check directional central finite-difference in FP64 along random unit vectors
            bs64, pbs64, q64 = bs.detach().double(), pbs.detach().double(), q.detach().double()
            for tensor, grad, label in ((bs, bs.grad, "bs"), (pbs, pbs.grad, "pbs"), (q, q.grad, "q")):
                if tensor.numel() == 0:
                    continue
                v = torch.randn_like(tensor)
                v = v / v.norm()
                v64 = v.double()
                if label == "bs":
                    lp = _loss_fp64(bs64 + eps_fd * v64, pbs64, q64)
                    lm = _loss_fp64(bs64 - eps_fd * v64, pbs64, q64)
                elif label == "pbs":
                    lp = _loss_fp64(bs64, pbs64 + eps_fd * v64, q64)
                    lm = _loss_fp64(bs64, pbs64 - eps_fd * v64, q64)
                else:
                    lp = _loss_fp64(bs64, pbs64, q64 + eps_fd * v64)
                    lm = _loss_fp64(bs64, pbs64, q64 - eps_fd * v64)
                fd = (lp - lm) / (2.0 * eps_fd)
                ana = (grad.double() * v64).sum().item()
                assert abs(fd - ana) <= 1e-4 * max(1.0, abs(fd)), f"FD mismatch {K=} {Q=} {H=} {label}: {fd=} vs {ana=}"

        # 3. Exact M=1 vs M=5[0] vs M=16[0] bit-exact parity (max_abs == 0.0!) for Compiled Theseus 2.0
        for H in (64, 256, 300):
            for K in (0, 1, 8):
                for Q in (2, 4):
                    for dt in (torch.bfloat16, torch.float32):
                        torch.manual_seed(500 + H + K + Q)
                        bs16 = torch.randn(1, 16, K, H, dtype=dt)
                        pbs16 = torch.randn(1, 16, H, dtype=dt)
                        q = torch.randn(Q, H, dtype=torch.float32)
                        o1 = bar._bar_v2_custom_infer(bs16[:, :1], pbs16[:, :1], q, 1e-6)
                        o5 = bar._bar_v2_custom_infer(bs16[:, :5], pbs16[:, :5], q, 1e-6)
                        o16 = bar._bar_v2_custom_infer(bs16, pbs16, q, 1e-6)
                        assert (o1[:, 0] - o5[:, 0]).abs().max().item() == 0.0
                        assert torch.equal(o1[:, 0], o5[:, 0])
                        assert (o1[:, 0] - o16[:, 0]).abs().max().item() == 0.0
                        assert torch.equal(o1[:, 0], o16[:, 0])

        # 4. torch.compile(fullgraph=True, dynamic=True) 0 graph breaks & 0 steady recompiles across M=(1,5,8,16)
        torch._dynamo.reset()
        infer_compiles = []
        def _count_infer(gm, example_inputs):
            infer_compiles.append(tuple(tuple(x.shape) for x in example_inputs if torch.is_tensor(x)))
            return gm.forward

        @torch.compile(fullgraph=True, dynamic=True, backend=_count_infer)
        def _compiled_infer(bs, pbs, q):
            return bar._bar_v2_custom_infer(bs, pbs, q, 1e-6)

        q2 = torch.randn(2, 256, dtype=torch.float32)
        seen_counts = []
        for M in (1, 5, 8, 16, 1, 5, 8, 16):
            bs = torch.randn(1, M, 8, 256, dtype=torch.bfloat16)
            pbs = torch.randn(1, M, 256, dtype=torch.bfloat16)
            with torch.inference_mode():
                y = _compiled_infer(bs, pbs, q2)
            assert (y - ref_fn(bs, pbs, q2)).abs().max().item() < 1e-4
            seen_counts.append(len(infer_compiles))
        assert len(infer_compiles) <= 2, f"Too many compiles: {infer_compiles}"
        assert seen_counts[-4:] == [seen_counts[-5]] * 4, f"Steady-state recompile detected: {seen_counts}"

        # Also verify fullgraph=True compiled F+B training via _bar_v2_custom_train_fwd
        torch._dynamo.reset()
        @torch.compile(fullgraph=True, backend="aot_eager")
        def _compiled_train(bs, pbs, q):
            return bar._bar_v2_custom_train_fwd(bs, pbs, q, 1e-6)[0]

        for K, Q in ((0, 2), (4, 4)):
            torch.manual_seed(900 + K + Q)
            bs = torch.randn(1, 5, K, 256, dtype=torch.float32, requires_grad=True)
            pbs = torch.randn(1, 5, 256, dtype=torch.float32, requires_grad=True)
            qt = torch.randn(Q, 256, dtype=torch.float32, requires_grad=True)
            bs_r, pbs_r, qt_r = [t.detach().clone().requires_grad_(True) for t in (bs, pbs, qt)]
            yc = _compiled_train(bs, pbs, qt)
            yr = ref_fn(bs_r, pbs_r, qt_r)
            g = torch.randn_like(yr)
            yc.backward(g)
            yr.backward(g)
            assert (yc - yr).abs().max().item() < 1e-5
            assert (pbs.grad - pbs_r.grad).abs().max().item() < 1e-4
            assert (qt.grad - qt_r.grad).abs().max().item() < 1e-4
            if K > 0:
                assert (bs.grad - bs_r.grad).abs().max().item() < 1e-4

        print("TRITON_INTERPRET_ALL_PASS")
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
    assert "TRITON_INTERPRET_ALL_PASS" in proc.stdout


def test_compiled_dispatch_routing_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default compiled routing uses native Inductor (0 ``halo_bar`` custom_op nodes),
    eager & ``grad_enabled`` stay on BlockAttnRes v2 Triton, and opt-in
    ``HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED=1`` routes through the ``halo_bar`` custom_ops."""
    called: list[str] = []

    def _fake_infer(bs, pbs, q, eps):
        called.append("custom_infer")
        return _eager_block_attention_residual(bs, pbs, q, None, eps)

    def _fake_train(bs, pbs, q, eps):
        called.append("custom_train")
        out = _eager_block_attention_residual(bs, pbs, q, None, eps)
        return out, out.new_empty(0), out.new_empty(0)

    def _fake_v2_fwd(bs, pbs, q, eps, save_bwd):
        called.append("v2_eager_fwd" if not save_bwd else "v2_train_fwd")
        out = _eager_block_attention_residual(bs, pbs, q, None, eps)
        return out, bs, pbs, q, out.new_empty(0), out.new_empty(0), 0, 0, 0, 0

    def _fake_v2_apply(bs, pbs, q, eps):
        called.append("v2_autograd_apply")
        return _eager_block_attention_residual(bs, pbs, q, None, eps)

    monkeypatch.setattr(bar_mod, "_bar_v2_custom_infer", _fake_infer)
    monkeypatch.setattr(bar_mod, "_bar_v2_custom_train_fwd", _fake_train)
    monkeypatch.setattr(bar_mod, "_bar_v2_forward_impl", _fake_v2_fwd)
    monkeypatch.setattr(bar_mod._FusedBlockAttnResV2, "apply", staticmethod(_fake_v2_apply))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    monkeypatch.delenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL", raising=False)
    monkeypatch.delenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED", raising=False)

    bs = torch.randn(1, 5, 4, 64)
    pbs = torch.randn(1, 5, 64)
    q = torch.randn(2, 64)
    pbs_g = pbs.clone().requires_grad_(True)

    # 1. Default (HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED unset):
    #    - Compiled no_grad routes to native Inductor (0 halo_bar custom_op calls).
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad():
        _ = fused_block_attention_residual(bs, pbs, q)
    assert called == []

    #    - Eager no_grad & eager grad_enabled stay on BlockAttnRes v2 Triton!
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    with torch.no_grad():
        _ = fused_block_attention_residual(bs, pbs, q)
    assert called == ["v2_eager_fwd"]

    called.clear()
    _ = fused_block_attention_residual(bs, pbs_g, q)
    assert called == ["v2_autograd_apply"]

    # 2. Opt-in HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED=1 routes compiled infer & train through custom_ops.
    monkeypatch.setenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED", "1")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    called.clear()
    with torch.no_grad():
        _ = fused_block_attention_residual(bs, pbs, q)
    assert called == ["custom_infer"]

    called.clear()
    _ = fused_block_attention_residual(bs, pbs_g, q)
    assert called == ["custom_train"]

    # 3. Disabling compiled or base flag falls back to eager.
    called.clear()
    monkeypatch.setenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED", "0")
    with torch.no_grad():
        _ = fused_block_attention_residual(bs, pbs, q)
    assert called == []

    called.clear()
    monkeypatch.setenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED", "1")
    monkeypatch.setenv("HALO_FUSED_BLOCK_ATTN_RESIDUAL", "0")
    with torch.no_grad():
        _ = fused_block_attention_residual(bs, pbs, q)
    assert called == []


def test_default_compiled_fx_graph_has_zero_halo_bar_custom_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under default env (``HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED`` unset), ``torch.compile(fullgraph=True)``
    emits 0 ``halo_bar`` custom_op nodes and compiles with 0 steady recompiles across dynamic seq lens."""
    for key in (ALL_PROMOTED_ENV_VAR, "HALO_FUSED_BLOCK_ATTN_RESIDUAL", "HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED"):
        monkeypatch.delenv(key, raising=False)

    torch._dynamo.reset()
    captured_graphs: list[torch.fx.GraphModule] = []

    def _capture_backend(gm: torch.fx.GraphModule, _example_inputs):
        captured_graphs.append(gm)
        return gm.forward

    @torch.compile(fullgraph=True, dynamic=True, backend=_capture_backend)
    def _fn(bs: torch.Tensor, pbs: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return fused_block_attention_residual(bs, pbs, q)

    q = torch.randn(2, 64)
    counts: list[int] = []
    with torch.inference_mode():
        for seq_len in (1, 5, 8, 16, 1, 5, 8, 16):
            bs = torch.randn(1, seq_len, 4, 64)
            pbs = torch.randn(1, seq_len, 64)
            y = _fn(bs, pbs, q)
            ref = _reference_block_attn_residual(bs, pbs, q)
            torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-6)
            counts.append(len(captured_graphs))

    assert len(captured_graphs) <= 2
    assert counts[-4:] == [counts[-5]] * 4, f"Steady-state recompile detected: {counts}"
    halo_bar_nodes = [node for gm in captured_graphs for node in gm.graph.nodes if "halo_bar" in str(node.target)]
    assert halo_bar_nodes == [], f"Unexpected halo_bar custom_op nodes in default compiled graph: {halo_bar_nodes}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
