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

"""Deterministic CPU + ``TRITON_INTERPRET=1`` + offline SM90 ptxas tests for
``halo.kernels.inkling2_l2clip_norms`` (Kernel #20) and its wiring into ``halo.models.families.inkling2``."""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import triton
import triton.language as tl
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import (
    Inkling2L2Clip,
    Inkling2LogScaledL2Clip,
    Inkling2RMSNorm,
    Inkling2ScaledL2Clip,
)
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopL2Clip,
    Inkling2LoopLogScaledL2Clip,
    Inkling2LoopRMSNorm,
    Inkling2LoopScaledL2Clip,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import halo.kernels.inkling2_l2clip_norms as k20_mod
import halo.models.families.inkling2 as inkling2_mod
from halo.kernels.fused_profile import (
    ALL_PROMOTED_ENV_VAR,
    DEFAULT_ON_FUSED_KERNEL_FLAGS,
    get_fused_kernel_spec,
)
from halo.kernels.inkling2_l2clip_norms import (
    eager_l2clip_norm,
    fused_inkling2_rmsnorm,
    fused_l2clip,
    fused_l2clip_norms_enabled,
    fused_log_scaled_l2clip,
    fused_scaled_l2clip,
)
from halo.models.families.inkling2 import apply_inkling2_patches


def test_env_flag_registry_and_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = get_fused_kernel_spec("HALO_FUSED_L2CLIP_NORMS")
    assert spec.module == "halo.kernels.inkling2_l2clip_norms"
    assert spec.default_on is True
    assert spec.read_at_import is False
    assert "HALO_FUSED_L2CLIP_NORMS" in DEFAULT_ON_FUSED_KERNEL_FLAGS

    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    monkeypatch.delenv("HALO_FUSED_L2CLIP_NORMS", raising=False)
    assert fused_l2clip_norms_enabled() is True

    monkeypatch.setenv("HALO_FUSED_L2CLIP_NORMS", "0")
    assert fused_l2clip_norms_enabled() is False

    monkeypatch.delenv("HALO_FUSED_L2CLIP_NORMS", raising=False)
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    assert fused_l2clip_norms_enabled() is False

    monkeypatch.setenv("HALO_FUSED_L2CLIP_NORMS", "1")
    assert fused_l2clip_norms_enabled() is True


def test_do_not_specialize_ast() -> None:
    """AST check: all 5 K20 kernels must mark dynamic M / NUM_SPLITS in do_not_specialize."""
    src = inspect.getsource(k20_mod)
    tree = ast.parse(src)
    expected = {
        "_l2clip_norm_fwd_small_k": {"M"},
        "_l2clip_norm_fwd_large_k": {"M"},
        "_l2clip_norm_bwd_small_k": {"M", "NUM_SPLITS"},
        "_l2clip_norm_bwd_large_k": {"M", "NUM_SPLITS"},
        "_reduce_dscale_k": {"NUM_SPLITS", "D"},
    }
    found: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected:
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple)):
                            found[node.name] = {
                                elt.value
                                for elt in kw.value.elts
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                            }
    assert found == expected


def test_sm90_ptxas_zero_spill() -> None:
    """Offline SM90 ptxas-blackwell check: 0 B stack frame, 0 B spill stores, 0 B spill loads on ALL 5 kernels."""
    target = GPUTarget("cuda", 90, 32)
    ptxas_bin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas-blackwell"
    assert ptxas_bin.is_file(), f"ptxas-blackwell not found at {ptxas_bin}"

    specs = [
        (
            "_l2clip_norm_fwd_small_k",
            {
                "x_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "pos_ptr": "*i64",
                "out_ptr": "*bf16",
                "M": "i32",
                "threshold": "fp32",
                "log_alpha": "fp32",
                "log_n_floor": "fp32",
                "eps": "fp32",
            },
            {
                "G": 32,
                "D": 128,
                "BD": 128,
                "HAS_SCALE": True,
                "HAS_POS": True,
                "IS_RMS": False,
                "OUT_DTYPE": tl.bfloat16,
            },
            2,
        ),
        (
            "_l2clip_norm_fwd_large_k",
            {
                "x_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "pos_ptr": "*bf16",
                "out_ptr": "*bf16",
                "M": "i32",
                "D": "i32",
                "threshold": "fp32",
                "log_alpha": "fp32",
                "log_n_floor": "fp32",
                "eps": "fp32",
            },
            {
                "G": 1,
                "BLOCK_D": 512,
                "HAS_SCALE": True,
                "HAS_POS": False,
                "IS_RMS": True,
                "OUT_DTYPE": tl.bfloat16,
            },
            8,
        ),
        (
            "_l2clip_norm_bwd_small_k",
            {
                "dy_ptr": "*bf16",
                "x_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "pos_ptr": "*i64",
                "dx_ptr": "*bf16",
                "ds_part_ptr": "*fp32",
                "M": "i32",
                "NUM_SPLITS": "i32",
                "threshold": "fp32",
                "log_alpha": "fp32",
                "log_n_floor": "fp32",
                "eps": "fp32",
            },
            {
                "G": 32,
                "D": 128,
                "BD": 128,
                "HAS_SCALE": True,
                "HAS_POS": True,
                "IS_RMS": False,
                "COMPUTE_DSCALE": True,
                "IN_DTYPE": tl.bfloat16,
            },
            2,
        ),
        (
            "_l2clip_norm_bwd_large_k",
            {
                "dy_ptr": "*bf16",
                "x_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "pos_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "ds_part_ptr": "*fp32",
                "M": "i32",
                "D": "i32",
                "NUM_SPLITS": "i32",
                "threshold": "fp32",
                "log_alpha": "fp32",
                "log_n_floor": "fp32",
                "eps": "fp32",
            },
            {
                "G": 1,
                "BLOCK_D": 512,
                "HAS_SCALE": True,
                "HAS_POS": False,
                "IS_RMS": True,
                "COMPUTE_DSCALE": True,
                "IN_DTYPE": tl.bfloat16,
            },
            8,
        ),
        (
            "_reduce_dscale_k",
            {"part_ptr": "*fp32", "out_ptr": "*fp32", "NUM_SPLITS": "i32", "D": "i32"},
            {"G": 32, "BD": 128},
            2,
        ),
        (
            "_reduce_dscale_k",
            {"part_ptr": "*fp32", "out_ptr": "*fp32", "NUM_SPLITS": "i32", "D": "i32"},
            {"G": 1, "BD": 512},
            4,
        ),
    ]
    for name, sig, consts, nw in specs:
        compiled = triton.compile(
            ASTSource(fn=getattr(k20_mod, name), signature=sig, constexprs=consts),
            target=target,
            options={"num_warps": nw, "num_stages": 3},
        )
        assert compiled.asm.get("ptx")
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
            assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in proc.stderr, (
                f"{name} spilled:\n{proc.stderr}"
            )


def _tiny_cfg(is_loop: bool):
    if is_loop:
        return Inkling2LoopTextConfig(
            vocab_size=64,
            unpadded_vocab_size=64,
            hidden_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=8,
            sliding_window_size=16,
            rel_extent=16,
            d_rel=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            loop_layer_index_start=2,
            loop_layer_index_end=4,
            loop_num_passes=2,
            loop_gate_rank=8,
            n_layers_per_attn_res_block=2,
            log_scaling_alpha=0.15,
            log_scaling_n_floor=4,
        )
    return Inkling2TextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=16,
        rel_extent=16,
        d_rel=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        log_scaling_alpha=0.15,
        log_scaling_n_floor=4,
    )


def test_cpu_fallback_parity_all_variants() -> None:
    """CPU fallback wrappers match exact fp32-promoted eager references across all 4 variants."""
    torch.manual_seed(29)
    x4 = torch.randn(2, 6, 4, 8, dtype=torch.float32) * 3.0
    x3 = torch.randn(2, 6, 32, dtype=torch.float32)
    sc = torch.rand(4, 8, dtype=torch.float32) + 0.5
    w = torch.rand(32, dtype=torch.float32) + 0.5
    pos = torch.tensor([[0, 2, 4, 8, 16, 32], [1, 3, 5, 9, 17, 33]], dtype=torch.long)

    assert torch.equal(fused_l2clip(x4, 3.0), eager_l2clip_norm(x4, threshold=3.0))
    assert torch.equal(fused_scaled_l2clip(x4, sc, 3.0), eager_l2clip_norm(x4, sc, threshold=3.0))
    assert torch.equal(
        fused_log_scaled_l2clip(x4, sc, pos, 3.0, 0.2, 4.0),
        eager_l2clip_norm(x4, sc, pos, threshold=3.0, log_scaling_alpha=0.2, log_scaling_n_floor=4.0),
    )
    assert torch.equal(fused_inkling2_rmsnorm(x3, w, eps=1e-5), eager_l2clip_norm(x3, w, threshold=0.0, eps=1e-5))


@pytest.mark.parametrize("is_loop", [False, True])
def test_inkling2_l2clip_norms_wiring_k11_and_guards(monkeypatch: pytest.MonkeyPatch, is_loop: bool) -> None:
    apply_inkling2_patches()
    torch.manual_seed(31)
    cfg = _tiny_cfg(is_loop)
    l2_cls = Inkling2LoopL2Clip if is_loop else Inkling2L2Clip
    sc_cls = Inkling2LoopScaledL2Clip if is_loop else Inkling2ScaledL2Clip
    log_cls = Inkling2LoopLogScaledL2Clip if is_loop else Inkling2LogScaledL2Clip
    rms_cls = Inkling2LoopRMSNorm if is_loop else Inkling2RMSNorm

    m_l2 = l2_cls(2.5)
    m_sc = sc_cls(4, 8, 2.5)
    m_log = log_cls(cfg, 4, 8, 2.5)
    m_rms = rms_cls(32, eps=1e-6)
    with torch.no_grad():
        m_sc.scale.uniform_(0.5, 1.5)
        m_log.scale.uniform_(0.5, 1.5)
        m_rms.weight.uniform_(0.5, 1.5)

    x4 = torch.randn(2, 8, 4, 8) * 2.0
    x3 = torch.randn(2, 8, 32)
    pos = torch.arange(8).unsqueeze(0).expand(2, 8).contiguous()

    # Capture CPU references before monkeypatching.
    ref_l2 = m_l2(x4)
    ref_sc = m_sc(x4, pos)
    ref_log = m_log(x4, pos)
    ref_rms = m_rms(x3)

    hits: list[str] = []
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    monkeypatch.delenv("HALO_FUSED_L2CLIP_NORMS", raising=False)
    monkeypatch.setattr(
        inkling2_mod,
        "fused_l2clip",
        lambda x, thr, *, eps=1e-6: (hits.append("l2"), eager_l2clip_norm(x, threshold=thr, eps=eps))[1],
    )
    monkeypatch.setattr(
        inkling2_mod,
        "fused_scaled_l2clip",
        lambda x, s, thr, *, eps=1e-6: (hits.append("sc"), eager_l2clip_norm(x, s, threshold=thr, eps=eps))[1],
    )
    monkeypatch.setattr(
        inkling2_mod,
        "fused_log_scaled_l2clip",
        lambda x, s, p, thr, a, nf, *, eps=1e-6: (
            hits.append("log"),
            eager_l2clip_norm(x, s, p, threshold=thr, log_scaling_alpha=a, log_scaling_n_floor=nf, eps=eps),
        )[1],
    )
    monkeypatch.setattr(
        inkling2_mod,
        "fused_inkling2_rmsnorm",
        lambda x, w, *, eps=1e-6: (hits.append("rms"), eager_l2clip_norm(x, w, threshold=0.0, eps=eps))[1],
    )

    # 1. CPU stays upstream.
    assert hits == []
    _ = (m_l2(x4), m_sc(x4, pos), m_log(x4, pos), m_rms(x3))
    assert hits == []

    # 2. Fake CUDA dispatches all 4 variants in BOTH no_grad decode AND enable_grad training.
    monkeypatch.setattr(k20_mod, "_is_cuda_tensor", lambda _t: True)
    with torch.no_grad():
        torch.testing.assert_close(m_l2(x4), ref_l2, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(m_sc(x4, pos), ref_sc, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(m_log(x4, pos), ref_log, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(m_rms(x3), ref_rms, rtol=1e-6, atol=1e-6)
    assert hits == ["l2", "sc", "log", "rms"]

    with torch.enable_grad():
        _ = (m_l2(x4), m_sc(x4, pos), m_log(x4, pos), m_rms(x3))
    assert hits == ["l2", "sc", "log", "rms", "l2", "sc", "log", "rms"]

    # 3. Opt-out via HALO_FUSED_L2CLIP_NORMS=0 and HALO_FUSED_ALL_PROMOTED=0.
    monkeypatch.setenv("HALO_FUSED_L2CLIP_NORMS", "0")
    _ = (m_l2(x4), m_sc(x4, pos), m_log(x4, pos), m_rms(x3))
    assert len(hits) == 8

    monkeypatch.delenv("HALO_FUSED_L2CLIP_NORMS", raising=False)
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    _ = (m_l2(x4), m_sc(x4, pos), m_log(x4, pos), m_rms(x3))
    assert len(hits) == 8

    # 4. FSDP2 & submodule-hook guards bypass cleanly.
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    m_rms._fsdp_state = object()
    _ = m_rms(x3)
    assert len(hits) == 8
    delattr(m_rms, "_fsdp_state")

    hook_fired: list[bool] = []
    h = m_log.log_scale.register_forward_hook(lambda _m, _i, o: (hook_fired.append(True), o)[1])
    try:
        _ = m_log(x4, pos)
    finally:
        h.remove()
    assert hook_fired == [True]
    # m_log bypassed fused_log_scaled_l2clip (log count stayed 2), delegating to upstream (which still ran l2_clip).
    assert hits.count("log") == 2
    hits_before_compile = len(hits)

    # 5. K11: torch.compile(fullgraph=True) bypasses all 4 norms with 0 custom_op nodes!
    class _AllFour(torch.nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor, p: torch.Tensor):
            return m_l2(a), m_sc(a, p), m_log(a, p), m_rms(b)

    torch._dynamo.reset()
    gms: list[torch.fx.GraphModule] = []

    def _cap(gm: torch.fx.GraphModule, _ex):
        gms.append(gm)
        return gm.forward

    compiled = torch.compile(_AllFour(), fullgraph=True, backend=_cap)
    with torch.no_grad():
        o_l2, o_sc, o_log, o_rms = compiled(x4, x3, pos)
    torch.testing.assert_close(o_l2, ref_l2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(o_sc, ref_sc, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(o_log, ref_log, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(o_rms, ref_rms, rtol=1e-5, atol=1e-5)
    assert len(hits) == hits_before_compile
    for gm in gms:
        for node in gm.graph.nodes:
            assert "l2clip" not in str(node.target)


_INTERP_PROBE = r"""
import os
import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopL2Clip,
    Inkling2LoopLogScaledL2Clip,
    Inkling2LoopRMSNorm,
    Inkling2LoopScaledL2Clip,
)
import halo.kernels.inkling2_gated_out_proj as k19
import halo.kernels.inkling2_l2clip_norms as k20
from halo.models.families.inkling2 import apply_inkling2_patches

torch.manual_seed(123)
k20._is_cuda_tensor = lambda _t: True

# 1. Exact F+B parity for ALL 4 variants (small D <= 128 and large D > 128), BF16 & FP32:
for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2.5e-2)):
    # 1a. L2Clip (including both clipped & unclipped rows + all-zero row edge case)
    for D in (16, 64, 160):
        x = torch.randn(2, 6, 4, D, dtype=dtype) * 4.0
        x[0, 0, 0].zero_()  # exact zero norm edge case
        x[0, 1, 0] *= 0.01  # unclipped row
        dy = torch.randn_like(x)
        xr = x.clone().requires_grad_(True)
        yr = k20.eager_l2clip_norm(xr, threshold=5.0, eps=1e-6)
        (dxr,) = torch.autograd.grad(yr, (xr,), dy)

        xt = x.clone().requires_grad_(True)
        yt = k20.fused_l2clip(xt, 5.0, eps=1e-6)
        (dxt,) = torch.autograd.grad(yt, (xt,), dy)
        torch.testing.assert_close(yt.float(), yr.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(dxt.float(), dxr.float(), rtol=tol, atol=tol)

    # 1b. ScaledL2Clip with B=1 non-contiguous dy (from .transpose(1, 2) in QueryProjection!)
    for D in (16, 64, 160):
        x = torch.randn(1, 10, 4, D, dtype=dtype) * 3.0
        s = (torch.rand(4, D, dtype=dtype) + 0.5)
        dy_nc = torch.randn(1, 4, 10, D, dtype=dtype).transpose(1, 2)  # non-contiguous (1, 10, 4, D)!
        assert not dy_nc.is_contiguous()

        xr, sr = x.clone().requires_grad_(True), s.clone().requires_grad_(True)
        yr = k20.eager_l2clip_norm(xr, sr, threshold=4.0, eps=1e-6)
        dxr, dsr = torch.autograd.grad(yr, (xr, sr), dy_nc)

        xt, st = x.clone().requires_grad_(True), s.clone().requires_grad_(True)
        yt = k20.fused_scaled_l2clip(xt, st, 4.0, eps=1e-6)
        dxt, dst = torch.autograd.grad(yt, (xt, st), dy_nc)
        torch.testing.assert_close(yt.float(), yr.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(dxt.float(), dxr.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(dst.float(), dsr.float(), rtol=tol, atol=tol)

    # 1c. LogScaledL2Clip crossing n_floor (below, equal, above!) + broadcast position_ids [1, L] with B=3!
    for pos_shape in ((3, 12), (1, 12)):
        for D in (16, 64, 160):
            x = torch.randn(3, 12, 4, D, dtype=dtype) * 3.0
            s = (torch.rand(4, D, dtype=dtype) + 0.5)
            pos = torch.tensor([0, 1, 3, 4, 5, 7, 8, 15, 31, 63, 127, 255], dtype=torch.long)
            pos = pos.unsqueeze(0).expand(pos_shape).contiguous()
            dy = torch.randn_like(x)

            xr, sr = x.clone().requires_grad_(True), s.clone().requires_grad_(True)
            yr = k20.eager_l2clip_norm(xr, sr, pos, threshold=5.0, log_scaling_alpha=0.2, log_scaling_n_floor=8.0, eps=1e-6)
            dxr, dsr = torch.autograd.grad(yr, (xr, sr), dy)

            xt, st = x.clone().requires_grad_(True), s.clone().requires_grad_(True)
            yt = k20.fused_log_scaled_l2clip(xt, st, pos, 5.0, 0.2, 8.0, eps=1e-6)
            dxt, dst = torch.autograd.grad(yt, (xt, st), dy)
            torch.testing.assert_close(yt.float(), yr.float(), rtol=tol, atol=tol)
            torch.testing.assert_close(dxt.float(), dxr.float(), rtol=tol, atol=tol)
            torch.testing.assert_close(dst.float(), dsr.float(), rtol=tol, atol=tol)

    # 1d. RMSNorm (small D <= 128 AND large non-pow2 D > 128 with atomic_add!)
    for D in (32, 128, 300, 600):
        x = torch.randn(2, 7, D, dtype=dtype)
        w = (torch.rand(D, dtype=dtype) + 0.5)
        dy = torch.randn_like(x)

        xr, wr = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        yr = k20.eager_l2clip_norm(xr, wr, threshold=0.0, eps=1e-5)
        dxr, dwr = torch.autograd.grad(yr, (xr, wr), dy)

        xt, wt = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        yt = k20.fused_inkling2_rmsnorm(xt, wt, eps=1e-5)
        dxt, dwt = torch.autograd.grad(yt, (xt, wt), dy)
        torch.testing.assert_close(yt.float(), yr.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(dxt.float(), dxr.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(dwt.float(), dwr.float(), rtol=tol, atol=tol)

# 2. Central finite-difference verification on all 4 variants (FP32).
eps_fd = 1e-3
# 2a. LogScaledL2Clip crossing n_floor + clipped/unclipped rows
x_fd = torch.randn(2, 5, 2, 8, dtype=torch.float32) * 2.5
s_fd = torch.rand(2, 8, dtype=torch.float32) + 0.5
pos_fd = torch.tensor([[0, 2, 4, 8, 20], [1, 3, 5, 10, 30]], dtype=torch.long)
w_out = torch.randn_like(x_fd)

xt, st = x_fd.clone().requires_grad_(True), s_fd.clone().requires_grad_(True)
loss = (k20.fused_log_scaled_l2clip(xt, st, pos_fd, 4.0, 0.25, 4.0, eps=1e-6) * w_out).sum()
dx_an, ds_an = torch.autograd.grad(loss, (xt, st))

dx_num = torch.zeros_like(x_fd)
ds_num = torch.zeros_like(s_fd)
with torch.no_grad():
    for i in range(x_fd.numel()):
        xp = x_fd.clone(); xp.view(-1)[i] += eps_fd
        xm = x_fd.clone(); xm.view(-1)[i] -= eps_fd
        dx_num.view(-1)[i] = ((k20.fused_log_scaled_l2clip(xp, s_fd, pos_fd, 4.0, 0.25, 4.0) - k20.fused_log_scaled_l2clip(xm, s_fd, pos_fd, 4.0, 0.25, 4.0)) * w_out).sum() / (2 * eps_fd)
    for i in range(s_fd.numel()):
        sp = s_fd.clone(); sp.view(-1)[i] += eps_fd
        sm = s_fd.clone(); sm.view(-1)[i] -= eps_fd
        ds_num.view(-1)[i] = ((k20.fused_log_scaled_l2clip(x_fd, sp, pos_fd, 4.0, 0.25, 4.0) - k20.fused_log_scaled_l2clip(x_fd, sm, pos_fd, 4.0, 0.25, 4.0)) * w_out).sum() / (2 * eps_fd)

torch.testing.assert_close(dx_an, dx_num, rtol=3e-3, atol=3e-3)
torch.testing.assert_close(ds_an, ds_num, rtol=3e-3, atol=3e-3)

# 2b. RMSNorm (large D=140 > 128 path!)
xr_fd = torch.randn(2, 3, 140, dtype=torch.float32)
wr_fd = torch.rand(140, dtype=torch.float32) + 0.5
wo_r = torch.randn_like(xr_fd)
xt, wt = xr_fd.clone().requires_grad_(True), wr_fd.clone().requires_grad_(True)
loss_r = (k20.fused_inkling2_rmsnorm(xt, wt, eps=1e-5) * wo_r).sum()
dxr_an, dwr_an = torch.autograd.grad(loss_r, (xt, wt))
# Spot-check 24 random coordinates for speed
with torch.no_grad():
    for i in range(0, xr_fd.numel(), 37):
        xp = xr_fd.clone(); xp.view(-1)[i] += eps_fd
        xm = xr_fd.clone(); xm.view(-1)[i] -= eps_fd
        num = ((k20.fused_inkling2_rmsnorm(xp, wr_fd, eps=1e-5) - k20.fused_inkling2_rmsnorm(xm, wr_fd, eps=1e-5)) * wo_r).sum() / (2 * eps_fd)
        assert abs(float(dxr_an.view(-1)[i]) - float(num)) < 3e-3
    for i in range(0, wr_fd.numel(), 7):
        wp = wr_fd.clone(); wp.view(-1)[i] += eps_fd
        wm = wr_fd.clone(); wm.view(-1)[i] -= eps_fd
        num = ((k20.fused_inkling2_rmsnorm(xr_fd, wp, eps=1e-5) - k20.fused_inkling2_rmsnorm(xr_fd, wm, eps=1e-5)) * wo_r).sum() / (2 * eps_fd)
        assert abs(float(dwr_an.view(-1)[i]) - float(num)) < 3e-3

# 3. End-to-end tiny Inkling2LoopForCausalLM forward + backward parity with BOTH K19 & K20 active!
apply_inkling2_patches()
k19._is_cuda_tensor = lambda _t: True
cfg = Inkling2LoopTextConfig(
    vocab_size=64,
    unpadded_vocab_size=64,
    hidden_size=32,
    moe_intermediate_size=16,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    swa_num_attention_heads=4,
    swa_num_key_value_heads=2,
    swa_head_dim=8,
    sliding_window_size=8,
    rel_extent=8,
    d_rel=4,
    n_routed_experts=4,
    num_experts_per_tok=2,
    loop_layer_index_start=2,
    loop_layer_index_end=4,
    loop_num_passes=2,
    loop_gate_rank=8,
    n_layers_per_attn_res_block=2,
    log_scaling_alpha=0.15,
    log_scaling_n_floor=4,
    _attn_implementation="eager",
)
model_ref = Inkling2LoopForCausalLM(cfg).train()
model_fused = Inkling2LoopForCausalLM(cfg).train()
model_fused.load_state_dict(model_ref.state_dict())

input_ids = torch.randint(0, 64, (2, 10))
labels = torch.randint(0, 64, (2, 10))
pos_ids = torch.arange(10).unsqueeze(0).expand(2, 10).contiguous()

os.environ["HALO_FUSED_ALL_PROMOTED"] = "0"
out_ref = model_ref(input_ids=input_ids, position_ids=pos_ids, labels=labels, use_cache=False)
out_ref.loss.backward()

os.environ.pop("HALO_FUSED_ALL_PROMOTED", None)
out_fused = model_fused(input_ids=input_ids, position_ids=pos_ids, labels=labels, use_cache=False)
out_fused.loss.backward()

torch.testing.assert_close(out_fused.logits, out_ref.logits, rtol=1e-4, atol=1e-4)
torch.testing.assert_close(out_fused.loss, out_ref.loss, rtol=1e-4, atol=1e-4)
for (n1, p1), (n2, p2) in zip(model_ref.named_parameters(), model_fused.named_parameters(), strict=True):
    assert n1 == n2
    if p1.grad is not None:
        assert p2.grad is not None, f"Missing grad for {n2}"
        torch.testing.assert_close(p2.grad, p1.grad, rtol=5e-4, atol=5e-4)

print("K20_L2CLIP_NORMS_INTERP_OK")
"""


def test_triton_interpreter_parity_finite_diff_and_tiny_inkling2_loop() -> None:
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "K20_L2CLIP_NORMS_INTERP_OK" in proc.stdout, (
        f"K20 interpreter check failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
