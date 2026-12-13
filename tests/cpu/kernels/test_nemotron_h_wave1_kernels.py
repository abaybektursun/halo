#!/usr/bin/env python
"""CPU ``TRITON_INTERPRET=1`` F+B parity, dispatch wiring, and config-pruning tests for the Wave-1 Nemotron-H stack:
Mamba-2 SSD (``BUG-5`` NaN guards + ``BN_BWD=64`` + SM120 pruning), K23 gated RMSNorm, K09 group-limited top-k,
K10 GRPO TIS score centering, K21 selective logprobs, and the 3 new fusions (``relu2``, ``causal_conv1d``,
``router_gemm`` + default-on ``HALO_EP_SHARED_OVERLAP``)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

import halo.env as halo_env
import halo.kernels.triton_mamba2_ssd as ssd_mod
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.kernels.fused_profile import fused_profile_status
from halo.kernels.nemotron_h_causal_conv1d import (
    eager_nemotron_h_causal_conv1d,
    fused_nemotron_h_causal_conv1d,
    fused_nemotron_h_causal_conv1d_enabled,
)
from halo.kernels.nemotron_h_gated_rmsnorm import (
    eager_nemotron_h_gated_rmsnorm,
    fused_nemotron_h_gated_rmsnorm_enabled,
)
from halo.kernels.nemotron_h_relu2 import (
    eager_nemotron_h_relu2,
    fused_nemotron_h_relu2,
    fused_nemotron_h_relu2_enabled,
)
from halo.kernels.nemotron_h_router_gemm import (
    eager_nemotron_h_router_gemm,
    fused_nemotron_h_router_gemm,
    fused_nemotron_h_router_gemm_enabled,
)
from halo.kernels.selective_logprobs import eager_selective_logprobs, fused_selective_logprobs_enabled

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_fused_profile_flags_default_on_and_opt_out():
    status = fused_profile_status()
    assert status["HALO_FUSED_NEMOTRON_H_GATED_RMSNORM"] is True
    assert status["HALO_FUSED_EP_GROUP_LIMITED_TOPK"] is True
    assert status["HALO_FUSED_GRPO_SCORE_CENTERING"] is True
    assert status["HALO_FUSED_SELECTIVE_LOGPROBS"] is True
    assert status["HALO_FUSED_NEMOTRON_H_RELU2"] is True
    assert status["HALO_FUSED_NEMOTRON_H_CAUSAL_CONV1D"] is True
    assert status["HALO_FUSED_NEMOTRON_H_ROUTER_GEMM"] is True
    assert fused_nemotron_h_gated_rmsnorm_enabled() is True
    assert fused_selective_logprobs_enabled() is True
    assert fused_nemotron_h_relu2_enabled() is True
    assert fused_nemotron_h_causal_conv1d_enabled() is True
    assert fused_nemotron_h_router_gemm_enabled() is True

    with halo_env.env_pinned("HALO_FUSED_ALL_PROMOTED", "0"):
        assert fused_nemotron_h_relu2_enabled() is False
        assert fused_nemotron_h_causal_conv1d_enabled() is False
        assert fused_nemotron_h_router_gemm_enabled() is False
        with halo_env.env_pinned("HALO_FUSED_NEMOTRON_H_RELU2", "1"):
            assert fused_nemotron_h_relu2_enabled() is True


def test_ep_nemotron_h_shared_overlap_default_on_with_env_override(monkeypatch):
    monkeypatch.delenv("HALO_EP_SHARED_OVERLAP", raising=False)
    nemotron_stub = SimpleNamespace(_SHARED_OVERLAP_DEFAULT=EPNemotronHMoELayer._SHARED_OVERLAP_DEFAULT)
    base_stub = SimpleNamespace(_SHARED_OVERLAP_DEFAULT=EPMoELayerBase._SHARED_OVERLAP_DEFAULT)
    assert EPMoELayerBase._shared_overlap_enabled(nemotron_stub) is True
    assert EPMoELayerBase._shared_overlap_enabled(base_stub) is False

    with halo_env.env_pinned("HALO_EP_SHARED_OVERLAP", "0"):
        assert EPMoELayerBase._shared_overlap_enabled(nemotron_stub) is False
    with halo_env.env_pinned("HALO_EP_SHARED_OVERLAP", "1"):
        assert EPMoELayerBase._shared_overlap_enabled(base_stub) is True


def test_ssd_bwd_config_pruning_sm90_bn64_vs_sm120_smem_guard(monkeypatch):
    if ssd_mod.triton is None:
        pytest.skip("Triton not installed")

    k6a_configs = ssd_mod._k6a_chunk_bwd_dx_da.configs
    k6c_configs = ssd_mod._k6c_chunk_bwd_db.configs
    assert len(k6a_configs) <= 4 and len(k6c_configs) <= 4
    assert any(cfg.kwargs.get("BN_BWD") == 64 for cfg in k6a_configs)
    assert any(cfg.kwargs.get("BN_BWD") == 64 for cfg in k6c_configs)

    # Hopper SM90: picks BN_BWD=64, num_stages=1 for 2-slice ybar (unlocks WGMMA).
    monkeypatch.setattr(ssd_mod, "is_consumer_blackwell_gpu", lambda: False)
    pruned_sm90 = ssd_mod._prune_bwd_configs(
        k6a_configs, {}, C=128, P=64, N=128, YBAR_2SLICE=True, XBC_2SLICE=False
    )
    assert pruned_sm90
    assert all(cfg.kwargs["BN_BWD"] == 64 and cfg.num_stages == 1 for cfg in pruned_sm90)

    # Consumer Blackwell SM120 (99 KiB SMEM): guards to BN_BWD=32, num_stages=1.
    monkeypatch.setattr(ssd_mod, "is_consumer_blackwell_gpu", lambda: True)
    pruned_sm120 = ssd_mod._prune_bwd_configs(
        k6a_configs, {}, C=128, P=64, N=128, YBAR_2SLICE=True, XBC_2SLICE=False
    )
    assert pruned_sm120
    assert all(cfg.kwargs["BN_BWD"] == 32 and cfg.num_stages == 1 for cfg in pruned_sm120)

    # Forward _k3 on SM120 also prunes to num_stages=1.
    k3_sm120 = ssd_mod._prune_fwd_configs(ssd_mod._k3_chunk_scan.configs, {})
    assert k3_sm120 and all(cfg.num_stages == 1 for cfg in k3_sm120)


def test_eager_cpu_fallbacks_match_upstream_references():
    torch.manual_seed(7)
    x = torch.randn(4, 33, dtype=torch.float32)
    ref_relu2 = torch.nn.functional.relu(x).pow(2)
    torch.testing.assert_close(fused_nemotron_h_relu2(x), ref_relu2)
    torch.testing.assert_close(eager_nemotron_h_relu2(x), ref_relu2)

    xc = torch.randn(2, 16, 21)
    wc = torch.randn(16, 4)
    bc = torch.randn(16)
    seq_idx = torch.tensor([[0] * 7 + [1] * 14, [0] * 10 + [1] * 11], dtype=torch.int32)
    torch.testing.assert_close(
        fused_nemotron_h_causal_conv1d(xc, wc, bc, activation="silu", seq_idx=seq_idx),
        eager_nemotron_h_causal_conv1d(xc, wc, bc, activation="silu", seq_idx=seq_idx),
    )

    xr = torch.randn(11, 64, dtype=torch.bfloat16)
    wr = torch.randn(16, 64, dtype=torch.bfloat16)
    out_r = fused_nemotron_h_router_gemm(xr, wr)
    assert out_r.dtype == torch.float32
    torch.testing.assert_close(out_r, eager_nemotron_h_router_gemm(xr, wr))

    # Gated RMSNorm & selective logprobs eager fallback checks
    g_h = torch.randn(2, 5, 32)
    g_g = torch.randn(2, 5, 32)
    g_w = torch.randn(32)
    norm_mod = nemotron_modeling.NemotronHRMSNormGated(32, group_size=16, eps=1e-6)
    with torch.no_grad():
        norm_mod.weight.copy_(g_w)
        torch.testing.assert_close(eager_nemotron_h_gated_rmsnorm(g_h, g_g, g_w, 16, 1e-6), norm_mod(g_h, g_g))

    logits = torch.randn(2, 5, 37)
    idx = torch.randint(0, 37, (2, 5))
    torch.testing.assert_close(
        eager_selective_logprobs(logits, idx),
        torch.log_softmax(logits.float(), dim=-1).gather(-1, idx.unsqueeze(-1)).squeeze(-1),
    )


_INTERPRET_PARITY_SCRIPT = r'''
import os
os.environ["TRITON_INTERPRET"] = "1"

import numpy as np
import torch
import triton
import triton.language as tl
from triton.runtime import interpreter as _triton_interp

# Work around Triton 3.9 interpreter bf16 matmul cast bug strictly in CPU test harness.
def _patched_create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
    a_data, b_data = a.data, b.data
    if a.dtype.scalar == tl.bfloat16:
        a_data = _triton_interp._convert_float(a_data, tl.bfloat16, tl.float32, None).view(np.float32)
    if b.dtype.scalar == tl.bfloat16:
        b_data = _triton_interp._convert_float(b_data, tl.bfloat16, tl.float32, None).view(np.float32)
    return _triton_interp.TensorHandle(np.matmul(a_data, b_data, dtype=d.data.dtype) + d.data, d.dtype.scalar)

_triton_interp.InterpreterBuilder.create_dot = _patched_create_dot

import halo.kernels.triton_mamba2_ssd as ssd
from halo.models.families.nemotron_h import _document_chunk_scan
from halo.kernels.nemotron_h_relu2 import _run_triton_nemotron_h_relu2, eager_nemotron_h_relu2
from halo.kernels.nemotron_h_causal_conv1d import _run_triton_nemotron_h_causal_conv1d, eager_nemotron_h_causal_conv1d
from halo.kernels.nemotron_h_router_gemm import _run_triton_nemotron_h_router_gemm, eager_nemotron_h_router_gemm
from halo.kernels.nemotron_h_gated_rmsnorm import _run_triton_nemotron_h_gated_rmsnorm, eager_nemotron_h_gated_rmsnorm
from halo.kernels.ep_group_limited_topk import _run_triton_ep_group_limited_topk, eager_ep_group_limited_topk
from halo.kernels.grpo_score_centering import _run_triton_grpo_score_centering_tis, eager_grpo_score_centering_tis
from halo.kernels.selective_logprobs import _run_triton_selective_logprobs, eager_selective_logprobs

torch.manual_seed(2026)

# 1. Fused relu2 (FP32 + BF16 + non-contiguous + inf-grad NaN guard)
for dtype, tol in ((torch.float32, 1e-6), (torch.bfloat16, 2e-2)):
    x0 = torch.randn(3, 37, dtype=dtype)
    x0[0, 0] = 0.0
    x0[0, 1] = -2.5
    xr = x0.clone().requires_grad_(True)
    xt = x0.clone().requires_grad_(True)
    yr = eager_nemotron_h_relu2(xr)
    yt = _run_triton_nemotron_h_relu2(xt)
    torch.testing.assert_close(yt, yr, rtol=tol, atol=tol)
    dy = torch.randn_like(yr)
    yr.backward(dy)
    yt.backward(dy)
    torch.testing.assert_close(xt.grad, xr.grad, rtol=tol, atol=tol)

# Verify inf grad at x <= 0 produces finite 0.0 (no 0 * inf = NaN).
x_nan = torch.tensor([-1.0, 0.0, 2.0], dtype=torch.float32, requires_grad=True)
y_nan = _run_triton_nemotron_h_relu2(x_nan)
y_nan.backward(torch.tensor([float("inf"), float("inf"), 1.0]))
assert torch.isfinite(x_nan.grad).all()
assert x_nan.grad.tolist() == [0.0, 0.0, 4.0]

# 2. Fused causal_conv1d + silu (channel-last strided view + seq_idx + K=4, K=3 + bias/no-bias)
for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 3e-2)):
    for K, act, use_bias, use_seq in (
        (4, "silu", True, True),
        (4, "silu", True, False),
        (4, None, False, True),
        (3, "silu", True, True),
    ):
        B, S, D = 2, 37, 73
        proj = torch.randn(B, S, D + 32, dtype=dtype) * 0.5
        x_base = proj[:, :, 16 : 16 + D].transpose(1, 2)  # strided channel-last like NemotronHMamba2Mixer!
        w_base = torch.randn(D, K, dtype=dtype) * 0.4
        b_base = (torch.randn(D, dtype=dtype) * 0.2) if use_bias else None
        seq = torch.tensor([[0] * 11 + [1] * 1 + [2] * 25, [0] * 19 + [1] * 18], dtype=torch.int32) if use_seq else None

        xr = x_base.clone().detach().requires_grad_(True)
        wr = w_base.clone().detach().requires_grad_(True)
        br = b_base.clone().detach().requires_grad_(True) if use_bias else None
        xt = x_base.clone().detach().requires_grad_(True)
        wt = w_base.clone().detach().requires_grad_(True)
        bt = b_base.clone().detach().requires_grad_(True) if use_bias else None

        yr = eager_nemotron_h_causal_conv1d(xr, wr, br, activation=act, seq_idx=seq)
        yt = _run_triton_nemotron_h_causal_conv1d(xt, wt, bt, activation=act, seq_idx=seq)
        torch.testing.assert_close(yt, yr, rtol=tol, atol=tol)
        dy = torch.randn_like(yr) * 0.5
        yr.backward(dy)
        yt.backward(dy)
        torch.testing.assert_close(xt.grad, xr.grad, rtol=tol, atol=tol)
        torch.testing.assert_close(wt.grad, wr.grad, rtol=tol, atol=tol)
        if use_bias:
            torch.testing.assert_close(bt.grad, br.grad, rtol=tol, atol=tol)

# 3. Zero-copy Router GEMM (BF16xBF16, BF16xFP32, FP32xFP32)
for x_dt, w_dt, tol in (
    (torch.bfloat16, torch.bfloat16, 2e-2),
    (torch.bfloat16, torch.float32, 2e-2),
    (torch.float32, torch.float32, 1e-4),
):
    M, N, K = 71, 67, 133
    x0 = torch.randn(M, K, dtype=x_dt) * 0.3
    w0 = torch.randn(N, K, dtype=w_dt) * 0.3
    xr, wr = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    xt, wt = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    yr = eager_nemotron_h_router_gemm(xr, wr)
    yt = _run_triton_nemotron_h_router_gemm(xt, wt)
    assert yt.dtype == torch.float32
    torch.testing.assert_close(yt, yr, rtol=tol, atol=tol)
    dy = torch.randn_like(yr) * 0.3
    yr.backward(dy)
    yt.backward(dy)
    torch.testing.assert_close(xt.grad, xr.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(wt.grad, wr.grad, rtol=tol, atol=tol)

# 4. Ported K23 gated RMSNorm (F+B in FP32 exact + BF16)
for dt_n, tol_n, tol_dw in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 8e-2)):
    h0 = torch.randn(2, 13, 128, dtype=dt_n)
    g0 = torch.randn(2, 13, 128, dtype=dt_n)
    w0 = torch.randn(128, dtype=dt_n)
    hr, gr, wr = h0.clone().requires_grad_(True), g0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    ht, gt, wt = h0.clone().requires_grad_(True), g0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    yr = eager_nemotron_h_gated_rmsnorm(hr, gr, wr, group_size=64, eps=1e-6)
    yt = _run_triton_nemotron_h_gated_rmsnorm(ht, gt, wt, group_size=64, eps=1e-6)
    torch.testing.assert_close(yt, yr, rtol=tol_n, atol=tol_n)
    dy = torch.randn_like(yr)
    yr.backward(dy)
    yt.backward(dy)
    torch.testing.assert_close(ht.grad, hr.grad, rtol=tol_n, atol=tol_n)
    torch.testing.assert_close(gt.grad, gr.grad, rtol=tol_n, atol=tol_n)
    torch.testing.assert_close(wt.grad, wr.grad, rtol=tol_dw, atol=tol_dw)

# 5. Ported K09 EP group-limited top-k (Nemotron sigmoid geometry: E=32, K=6, n_group=4, topk_group=2)
rl0 = torch.randn(17, 32, dtype=torch.float32)
rb0 = torch.randn(32, dtype=torch.float32) * 0.1
rl_r, rl_t = rl0.clone().requires_grad_(True), rl0.clone().requires_grad_(True)
ir, wr = eager_ep_group_limited_topk(rl_r, rb0, top_k=6, n_group=4, topk_group=2, routed_scaling_factor=2.5)
it, wt = _run_triton_ep_group_limited_topk(rl_t, rb0, top_k=6, n_group=4, topk_group=2, routed_scaling_factor=2.5, norm_topk_prob=True, eps=1e-20)
ir_s, or_s = ir.sort(dim=-1)
it_s, ot_s = it.sort(dim=-1)
assert torch.equal(ir_s, it_s)
torch.testing.assert_close(wt.gather(1, ot_s), wr.gather(1, or_s), rtol=1e-5, atol=1e-5)
gw = torch.randn_like(wr)
# Apply same gradient keyed by sorted expert order.
gw_t = torch.empty_like(gw).scatter_(1, ot_s, gw.gather(1, or_s))
wr.backward(gw)
wt.backward(gw_t)
torch.testing.assert_close(rl_t.grad, rl_r.grad, rtol=1e-5, atol=1e-5)

# 6. Ported K10 GRPO TIS score centering (F+B)
lpy0 = -torch.rand(2, 9) * 3.0
lph0 = -torch.rand(2, 9, 8) * 3.0 - 0.5
qy0 = -torch.rand(2, 9) * 3.0
qh0 = -torch.rand(2, 9, 8) * 3.0 - 0.5
hm0 = torch.rand(2, 9, 8) > 0.2
act0 = torch.rand(2, 9) > 0.2
lpy_r, lph_r = lpy0.clone().requires_grad_(True), lph0.clone().requires_grad_(True)
lpy_t, lph_t = lpy0.clone().requires_grad_(True), lph0.clone().requires_grad_(True)
out_r = eager_grpo_score_centering_tis(lpy_r, lph_r, qy0, qh0, hm0, act0, tis_clip=2.0, eps=1e-6)
out_t = _run_triton_grpo_score_centering_tis(lpy_t, lph_t, qy0, qh0, hm0, act0, tis_clip=2.0, eps=1e-6)
for a, b in zip(out_t, out_r, strict=True):
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
g_c = torch.randn_like(out_r[0])
out_r[0].backward(g_c)
out_t[0].backward(g_c)
torch.testing.assert_close(lpy_t.grad, lpy_r.grad, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(lph_t.grad, lph_r.grad, rtol=1e-5, atol=1e-5)

# 7. Ported K21 selective logprobs (F+B with row_mask)
lg0 = torch.randn(2, 7, 137, dtype=torch.bfloat16)
id0 = torch.randint(0, 137, (2, 7))
rm0 = torch.tensor([[1, 1, 0, 1, 1, 0, 1], [0, 1, 1, 1, 0, 1, 1]], dtype=torch.bool)
lg_r, lg_t = lg0.clone().requires_grad_(True), lg0.clone().requires_grad_(True)
lp_r = eager_selective_logprobs(lg_r, id0, rm0)
lp_t = _run_triton_selective_logprobs(lg_t, id0, rm0)
torch.testing.assert_close(lp_t, lp_r, rtol=1e-4, atol=1e-4)
glp = torch.randn_like(lp_r)
lp_r.backward(glp)
lp_t.backward(glp)
torch.testing.assert_close(lg_t.grad, lg_r.grad, rtol=2e-2, atol=2e-2)

# 8. Mamba-2 SSD with BN_BWD=64 + BUG-5 NaN guards + packed seq_idx across chunk boundary!
# Bypass autotuner timing on CPU interpreter by fixing single deterministic configs (exercising BN_BWD=64!).
ssd._k1_chunk_state.configs = [triton.Config({"BK": 32}, num_warps=4, num_stages=1)]
ssd._k3_chunk_scan.configs = [triton.Config({}, num_warps=4, num_stages=1)]
ssd._k4_bwd_local.configs = [triton.Config({"BK": 32}, num_warps=4, num_stages=1)]
ssd._k6a_chunk_bwd_dx_da.configs = [triton.Config({"BN_BWD": 64}, num_warps=4, num_stages=1)]
ssd._k6c_chunk_bwd_db.configs = [triton.Config({"BN_BWD": 64}, num_warps=4, num_stages=1)]
ssd._k6b_chunk_bwd_dc.configs = [triton.Config({}, num_warps=4, num_stages=1)]
ssd._k6a_chunk_bwd_dx_da.prune_configs_by = None
ssd._k6c_chunk_bwd_db.prune_configs_by = None
ssd._k6b_chunk_bwd_dc.prune_configs_by = None
ssd._k3_chunk_scan.prune_configs_by = None
ssd._k1_chunk_state.prune_configs_by = None
ssd._k4_bwd_local.prune_configs_by = None

B, S, H, G, P, N, C = 1, 96, 4, 2, 16, 16, 64
# Packed segments: doc 0 ends before chunk boundary, doc 1 spans chunk boundary, doc 2 is 1 token, doc 3 finishes!
seq_s = torch.tensor([[0] * 25 + [1] * 45 + [2] * 1 + [3] * 25], dtype=torch.int32)

# Exact FP32 F+B parity (proving BN_BWD=64 + Ozaki 2-slice + segment boundaries match to < 5e-4!)
for ssd_dt, fwd_tol, bwd_tol in ((torch.float32, 5e-4, 1e-3), (torch.bfloat16, 2e-2, 4e-2)):
    x_s = torch.randn(B, S, H, P, dtype=ssd_dt) * 0.5
    dt_s = torch.randn(B, S, H, dtype=ssd_dt) - 2.0
    A_s = -0.3 * torch.arange(1, H + 1, dtype=torch.float32)
    B_s = torch.randn(B, S, G, N, dtype=ssd_dt) * 0.5
    C_s = torch.randn(B, S, G, N, dtype=ssd_dt) * 0.5
    D_s = torch.linspace(0.5, 1.5, H, dtype=ssd_dt)
    db_s = torch.linspace(-0.5, 0.5, H, dtype=ssd_dt)

    ref_in = [t.clone().detach().requires_grad_(True) for t in (x_s, dt_s, A_s, B_s, C_s, D_s, db_s)]
    tri_in = [t.clone().detach().requires_grad_(True) for t in (x_s, dt_s, A_s, B_s, C_s, D_s, db_s)]

    y_ref = _document_chunk_scan(
        ref_in[0], ref_in[1], ref_in[2], ref_in[3], ref_in[4],
        chunk_size=C, D=ref_in[5], dt_bias=ref_in[6], initial_states=None,
        dt_softplus=True, dt_limit=(0.0, float("inf")), return_final_states=False, seq_idx=seq_s,
    )
    y_tri = ssd.triton_mamba2_ssd(
        tri_in[0], tri_in[1], tri_in[2], tri_in[3], tri_in[4],
        chunk_size=C, D=tri_in[5], dt_bias=tri_in[6], initial_states=None,
        dt_softplus=True, dt_limit=(0.0, float("inf")), return_final_states=False, seq_idx=seq_s,
    )
    assert torch.isfinite(y_tri).all()
    torch.testing.assert_close(y_tri, y_ref, rtol=fwd_tol, atol=fwd_tol)

    gy = torch.randn_like(y_ref) * 0.5
    y_ref.backward(gy)
    y_tri.backward(gy)
    for nm, tr, tt in zip(("dx", "ddt", "dA", "dB", "dC", "dD", "ddt_bias"), ref_in, tri_in, strict=True):
        assert torch.isfinite(tt.grad).all(), f"{nm} non-finite"
        torch.testing.assert_close(tt.grad, tr.grad, rtol=bwd_tol, atol=bwd_tol, msg=f"SSD ({ssd_dt}) grad mismatch: {nm}")

# BUG-5 extreme-decay / segment-boundary NaN stress test: huge negative A*dt causes underflow/overflow if unguarded!
dt_ext = torch.full((B, S, H), 100.0, dtype=torch.float32, requires_grad=True)
x_ext = torch.randn(B, S, H, P, dtype=torch.float32, requires_grad=True)
A_ext = torch.full((H,), -10.0, dtype=torch.float32, requires_grad=True)
B_ext = torch.randn(B, S, G, N, dtype=torch.float32, requires_grad=True)
C_ext = torch.randn(B, S, G, N, dtype=torch.float32, requires_grad=True)
y_ext = ssd.triton_mamba2_ssd(x_ext, dt_ext, A_ext, B_ext, C_ext, chunk_size=C, seq_idx=seq_s)
assert torch.isfinite(y_ext).all(), "extreme decay fwd produced NaN/Inf"
y_ext.sum().backward()
for nm, t in (("x", x_ext), ("dt", dt_ext), ("A", A_ext), ("B", B_ext), ("C", C_ext)):
    assert torch.isfinite(t.grad).all(), f"extreme decay bwd {nm} produced NaN/Inf"

print("ALL_TRITON_INTERPRET_PARITY_OK")
'''


def test_all_wave1_kernels_triton_interpret_fb_parity():
    if ssd_mod.triton is None:
        pytest.skip("Triton not installed")
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", _INTERPRET_PARITY_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert proc.returncode == 0, f"TRITON_INTERPRET parity failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL_TRITON_INTERPRET_PARITY_OK" in proc.stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
