"""CPU parity, analytical backward, custom_op / fullgraph torch.compile, router patcher, and Triton-interpreter
tests for the fused ElasticGGLR Top-K router."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2TopKRouter

from halo.kernels.fused_profile import ALL_PROMOTED_ENV_VAR, fused_profile_status, get_fused_kernel_spec
from halo.kernels.inkling2_topk_router import (
    FusedElasticGGLRTopKRouter,
    build_stacked_elastic_tensors_from_router,
    eager_elastic_gglr_topk_renormalize,
    eager_sigmoid_topk_renormalize,
    fused_elastic_gglr_router_enabled,
    fused_elastic_gglr_topk_renormalize,
    fused_inv_l2_norm,
)
from halo.models.families.inkling2 import apply_inkling2_patches, patch_elastic_gglr_router_class


def _make_inputs(
    num_rows: int,
    base_e: int,
    total_e: int,
    hidden_dim: int = 32,
    *,
    seed: int = 42,
):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((num_rows, hidden_dim), generator=gen, dtype=torch.float32)
    w_all = torch.randn((total_e, hidden_dim), generator=gen, dtype=torch.float32) * 0.25
    ema_mean = torch.randn((total_e,), generator=gen, dtype=torch.float32) * 0.5
    ema_mean[:base_e] = 0.0
    ema_inv_std = torch.rand((total_e,), generator=gen, dtype=torch.float32) + 0.5
    ema_inv_std[:base_e] = 1.0
    sel_bias = torch.randn((total_e,), generator=gen, dtype=torch.float32) * 0.2
    gain_scale = torch.rand((total_e,), generator=gen, dtype=torch.float32) * 2.0 + 0.5
    gain_scale[:base_e] = 0.0
    gain_bias = torch.randn((total_e,), generator=gen, dtype=torch.float32) * 0.3
    gain_bias[:base_e] = 0.0
    return x, w_all, ema_mean, ema_inv_std, sel_bias, gain_scale, gain_bias


@pytest.mark.parametrize("num_rows", [0, 1, 8, 17])
@pytest.mark.parametrize(("base_e", "total_e", "top_k"), [(16, 16, 4), (16, 24, 4), (16, 32, 8)])
@pytest.mark.parametrize("scale", [0.0, 2.5, 8.0])
def test_elastic_gglr_forward_and_backward_parity(
    num_rows: int,
    base_e: int,
    total_e: int,
    top_k: int,
    scale: float,
):
    x, w_all, ema_m, ema_is, sel_b, g_scale, g_bias = _make_inputs(num_rows, base_e, total_e)
    raw_logits = F.linear(x, w_all)
    raw_inv_x = torch.linalg.vector_norm(x, dim=-1).clamp_min(1e-6).reciprocal()
    grad_w = torch.randn((num_rows, top_k), generator=torch.Generator().manual_seed(99), dtype=torch.float32)

    l_ref = raw_logits.clone().requires_grad_(True)
    ix_ref = raw_inv_x.clone().requires_grad_(True)
    gs_ref = g_scale.clone().requires_grad_(True)
    gb_ref = g_bias.clone().requires_grad_(True)
    ew, ei = eager_elastic_gglr_topk_renormalize(
        l_ref, ix_ref, ema_m, ema_is, sel_b, gs_ref, gb_ref, base_e, top_k, scale
    )

    l_dut = raw_logits.clone().requires_grad_(True)
    ix_dut = raw_inv_x.clone().requires_grad_(True)
    gs_dut = g_scale.clone().requires_grad_(True)
    gb_dut = g_bias.clone().requires_grad_(True)
    fw, fi = fused_elastic_gglr_topk_renormalize(
        l_dut, ix_dut, ema_m, ema_is, sel_b, gs_dut, gb_dut, base_e, top_k, scale
    )

    assert torch.equal(fi, ei)
    torch.testing.assert_close(fw, ew, atol=1e-6, rtol=1e-6)

    (ew * grad_w).sum().backward()
    (fw * grad_w).sum().backward()
    torch.testing.assert_close(l_dut.grad, l_ref.grad, atol=1e-6, rtol=1e-6)
    if total_e > base_e:
        torch.testing.assert_close(ix_dut.grad, ix_ref.grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(gs_dut.grad, gs_ref.grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(gb_dut.grad, gb_ref.grad, atol=1e-6, rtol=1e-6)
    else:
        assert ix_dut.grad is None
        assert gs_dut.grad is None
        assert gb_dut.grad is None


def test_base_only_elastic_matches_stock_sigmoid_topk():
    x, w_all, ema_m, ema_is, sel_b, g_scale, g_bias = _make_inputs(11, 32, 32, seed=7)
    logits = F.linear(x, w_all)
    sw, si = eager_sigmoid_topk_renormalize(logits, sel_b, 8, 8.0)
    with torch.no_grad():
        fw, fi = fused_elastic_gglr_topk_renormalize(
            logits, None, ema_m, ema_is, sel_b, g_scale, g_bias, 32, 8, 8.0, flat_x=x
        )
    assert torch.equal(fi, si)
    torch.testing.assert_close(fw, sw, atol=1e-6, rtol=1e-6)


def test_fused_inv_l2_norm_forward_and_backward_including_clamp():
    x_raw = torch.randn((6, 16), generator=torch.Generator().manual_seed(13), dtype=torch.float32)
    x_raw[0].zero_()  # Exercises the ||x|| < eps clamp branch where d(inv_norm)/dx == 0.
    grad_out = torch.randn((6,), generator=torch.Generator().manual_seed(14), dtype=torch.float32)

    x_ref = x_raw.clone().requires_grad_(True)
    y_ref = torch.linalg.vector_norm(x_ref, dim=-1).clamp_min(1e-6).reciprocal()
    (y_ref * grad_out).sum().backward()

    x_dut = x_raw.clone().requires_grad_(True)
    y_dut = fused_inv_l2_norm(x_dut, eps=1e-6)
    (y_dut * grad_out).sum().backward()

    torch.testing.assert_close(y_dut, y_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x_dut.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    assert (x_dut.grad[0] == 0.0).all()


@pytest.mark.parametrize("use_custom_op", [False, True], ids=["inductor_algebraic", "custom_op"])
def test_fused_elastic_router_module_eager_and_fullgraph_compile(use_custom_op: bool):
    x, w_all, ema_m, ema_is, sel_b, g_scale, g_bias = _make_inputs(8, 16, 24, hidden_dim=32, seed=21)
    router = FusedElasticGGLRTopKRouter(
        w_all,
        ema_m,
        ema_is,
        sel_b,
        g_scale,
        g_bias,
        base_n_experts=16,
        top_k=4,
        routed_scaling_factor=8.0,
    ).eval()
    router.use_custom_op_in_compile = use_custom_op
    hidden = x.view(2, 4, 32).to(torch.bfloat16)

    with torch.no_grad():
        logits_eager, w_eager, idx_eager = router(hidden)
        compiled = torch.compile(router, fullgraph=True, backend="aot_eager")
        logits_comp, w_comp, idx_comp = compiled(hidden)

    torch.testing.assert_close(logits_comp, logits_eager, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(w_comp, w_eager, atol=1e-6, rtol=1e-6)
    assert torch.equal(idx_comp, idx_eager)


class _StubElasticRouter(nn.Module):
    """Minimal stand-in matching the ElasticGGLRTopKRouter contract for ``patch_elastic_gglr_router_class``."""

    def __init__(self, base_e: int = 8, bank_e: int = 4, hidden_dim: int = 16, top_k: int = 4):
        super().__init__()
        torch.manual_seed(31)
        self.base_n_experts = base_e
        self.hidden_dim = hidden_dim
        self.top_k = top_k
        self.routed_scaling_factor = 4.0
        self.gain_temp = 2.0
        self.norm_eps = 1e-5
        self.base_weight = nn.Parameter(torch.randn(base_e, hidden_dim) * 0.2)
        self.base_bias = nn.Parameter(torch.randn(base_e) * 0.1)
        self.bank_weights = nn.ParameterList([nn.Parameter(torch.randn(bank_e, hidden_dim) * 0.2) for _ in range(2)])
        self.bank_sel_biases = nn.ParameterList([nn.Parameter(torch.randn(bank_e) * 0.1) for _ in range(2)])
        self.bank_gain_biases = nn.ParameterList([nn.Parameter(torch.randn(bank_e) * 0.1) for _ in range(2)])
        self.bank_enabled = [True, False]
        self._ema_means = [torch.randn(bank_e) * 0.2 for _ in range(2)]
        self._ema_vars = [torch.rand(bank_e) + 0.25 for _ in range(2)]
        self._eval_cache_valid = False
        self._eval_active_banks = True
        self.capture_for_ds = False
        self.track_stats = False
        self._r3_ctrl = None
        self.use_fused_triton = True
        self.orig_calls = 0

    @property
    def num_banks(self) -> int:
        return len(self.bank_weights)

    def get_ema_stats(self, bank_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._ema_means[bank_idx], self._ema_vars[bank_idx]

    def prepare_eval_cache(self) -> None:
        self._eval_cache_valid = True

    def invalidate_eval_cache(self) -> None:
        self._eval_cache_valid = False

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.orig_calls += 1
        packed = build_stacked_elastic_tensors_from_router(self)
        flat = hidden_states.float().reshape(-1, self.hidden_dim)
        logits = F.linear(flat, packed["w_all"])
        inv_x = torch.linalg.vector_norm(flat, dim=-1).clamp_min(1e-6).reciprocal()
        w, idx = eager_elastic_gglr_topk_renormalize(
            logits,
            inv_x,
            packed["ema_mean"],
            packed["ema_inv_std"],
            packed["sel_bias"],
            packed["gain_scale"],
            packed["gain_bias"],
            self.base_n_experts,
            self.top_k,
            self.routed_scaling_factor,
        )
        return logits, w, idx


def test_patch_elastic_gglr_router_class_prepare_forward_invalidate_and_disabled_bank():
    patch_elastic_gglr_router_class(_StubElasticRouter)
    # Idempotent re-patch
    patch_elastic_gglr_router_class(_StubElasticRouter)

    router = _StubElasticRouter().eval()
    packed = build_stacked_elastic_tensors_from_router(router)
    assert packed["w_all"].shape == (16, 16)
    # Bank 1 (indices 12..15) is disabled and masked to -1e9.
    assert (packed["sel_bias"][12:] == -1e9).all()

    h = torch.randn((2, 5, 16), generator=torch.Generator().manual_seed(55), dtype=torch.bfloat16)
    with torch.no_grad():
        ref_l, ref_w, ref_i = router(h)
        assert router.orig_calls == 1

        router.prepare_eval_cache()
        fused_l, fused_w, fused_i = router(h)
        assert router.orig_calls == 1, "fused eval path bypassed orig_forward"
        assert (fused_i < 12).all(), "disabled bank experts must never be selected"
        torch.testing.assert_close(fused_l, ref_l, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(fused_w, ref_w, atol=1e-6, rtol=1e-6)
        assert torch.equal(fused_i, ref_i)

        router.invalidate_eval_cache()
        assert router._fused_w_all is None
        router(h)
        assert router.orig_calls == 2, "invalidated cache falls back to orig_forward"


def test_elastic_gglr_triton_kernels_in_interpreter_fwd_and_bwd():
    """Run the actual ElasticGGLR Triton kernels under TRITON_INTERPRET=1 on CPU."""
    script = """
import torch
import triton
from halo.kernels.inkling2_topk_router import (
    _fused_elastic_gglr_topk_renorm_bwd_kernel,
    _fused_elastic_gglr_topk_renorm_fwd_kernel,
    _inv_l2_norm_fwd_kernel,
    _launch_fwd,
    _router_block_config,
    eager_elastic_gglr_topk_renormalize,
)

for num_rows, base_e, total_e, top_k, scale in [
    (4, 16, 24, 4, 8.0),   # BLOCK_M=1 decode path with fused inv_x_norm
    (17, 16, 32, 8, 2.5),  # BLOCK_M=16 prefill path with external inv_x_norm
    (4, 16, 16, 4, 8.0),   # HAS_BANKS=False base-only path
]:
    gen = torch.Generator().manual_seed(77)
    H = 64
    x = torch.randn((num_rows, H), generator=gen, dtype=torch.float32)
    logits = torch.randn((num_rows, total_e), generator=gen, dtype=torch.float32)
    ema_m = torch.randn((total_e,), generator=gen, dtype=torch.float32) * 0.3
    ema_is = torch.rand((total_e,), generator=gen, dtype=torch.float32) + 0.5
    sel_b = torch.randn((total_e,), generator=gen, dtype=torch.float32) * 0.2
    g_scale = torch.rand((total_e,), generator=gen, dtype=torch.float32) + 0.5
    g_bias = torch.randn((total_e,), generator=gen, dtype=torch.float32) * 0.2
    ema_m[:base_e] = 0.0
    ema_is[:base_e] = 1.0
    g_scale[:base_e] = 0.0
    g_bias[:base_e] = 0.0
    grad_w = torch.randn((num_rows, top_k), generator=gen, dtype=torch.float32)

    inv_x_ref = torch.linalg.vector_norm(x, dim=-1).clamp_min(1e-6).reciprocal()
    inv_x_triton = torch.empty((num_rows,), dtype=torch.float32)
    _inv_l2_norm_fwd_kernel[(num_rows,)](x, inv_x_triton, num_rows, H, x.stride(0), x.stride(1), 1e-6, BLOCK_H=64)
    assert (inv_x_triton - inv_x_ref).abs().max().item() < 1e-6

    l_req = logits.clone().requires_grad_(True)
    ix_req = inv_x_ref.clone().requires_grad_(True)
    gs_req = g_scale.clone().requires_grad_(True)
    gb_req = g_bias.clone().requires_grad_(True)
    ew, ei = eager_elastic_gglr_topk_renormalize(
        l_req, ix_req, ema_m, ema_is, sel_b, gs_req, gb_req, base_e, top_k, scale
    )
    (ew * grad_w).sum().backward()

    has_banks = total_e > base_e
    block_m, block_n, num_warps = _router_block_config(num_rows, total_e)
    num_ctas = triton.cdiv(num_rows, block_m)
    fuse_inv_x = has_banks and block_m == 1

    tw = torch.empty((num_rows, top_k), dtype=torch.float32)
    ti = torch.empty((num_rows, top_k), dtype=torch.int64)
    twsum = torch.empty((num_rows,), dtype=torch.float32)
    _fused_elastic_gglr_topk_renorm_fwd_kernel[(num_ctas,)](
        logits, x, inv_x_triton, ema_m, ema_is, sel_b, g_scale, g_bias,
        tw, ti, twsum, num_rows, total_e, base_e, H,
        logits.stride(0), logits.stride(1), x.stride(0), x.stride(1), inv_x_triton.stride(0),
        ema_m.stride(0), ema_is.stride(0), sel_b.stride(0), g_scale.stride(0), g_bias.stride(0),
        scale, 1e-20, 1e-6,
        TOPK=top_k, BLOCK_M=block_m, BLOCK_N=block_n,
        SAVE_WSUM=True, HAS_BANKS=has_banks, FUSE_INV_X_NORM=fuse_inv_x,
        num_warps=num_warps,
    )
    e_ord = torch.argsort(ei, dim=-1)
    t_ord = torch.argsort(ti, dim=-1)
    assert torch.equal(ei.gather(1, e_ord), ti.gather(1, t_ord))
    assert (ew.gather(1, e_ord) - tw.gather(1, t_ord)).abs().max().item() < 1e-6
    if not has_banks:
        sw_t, si_t, _ = _launch_fwd(logits, sel_b, top_k, scale, 1e-20, save_wsum=False)
        assert torch.equal(ti, si_t)
        assert torch.equal(tw, sw_t)

    grad_w_t = torch.zeros_like(grad_w)
    for r in range(num_rows):
        pos = {int(ei[r, j]): j for j in range(top_k)}
        for j in range(top_k):
            grad_w_t[r, j] = grad_w[r, pos[int(ti[r, j])]]
    gl = torch.empty_like(logits)
    gix = torch.zeros((num_rows,), dtype=torch.float32)
    part_gs = torch.empty((num_ctas, total_e), dtype=torch.float32)
    part_gb = torch.empty((num_ctas, total_e), dtype=torch.float32)
    _fused_elastic_gglr_topk_renorm_bwd_kernel[(num_ctas,)](
        logits, inv_x_triton, g_scale, g_bias, tw, ti, twsum, grad_w_t,
        gl, gix, part_gs, part_gb,
        num_rows, total_e, base_e,
        logits.stride(0), logits.stride(1), inv_x_triton.stride(0), g_scale.stride(0), g_bias.stride(0),
        tw.stride(0), tw.stride(1), ti.stride(0), ti.stride(1), grad_w_t.stride(0), grad_w_t.stride(1),
        gl.stride(0), gl.stride(1), scale,
        TOPK=top_k, BLOCK_M=block_m, BLOCK_N=block_n, HAS_BANKS=has_banks, num_warps=num_warps,
    )
    assert (gl - l_req.grad).abs().max().item() < 1e-6
    if has_banks:
        assert (gix - ix_req.grad).abs().max().item() < 1e-6
        ggs = part_gs.sum(dim=0, dtype=torch.float64).to(torch.float32)
        ggb = part_gb.sum(dim=0, dtype=torch.float64).to(torch.float32)
        ggs[:base_e] = 0.0
        ggb[:base_e] = 0.0
        assert (ggs - gs_req.grad).abs().max().item() < 1e-5
        assert (ggb - gb_req.grad).abs().max().item() < 1e-5
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"Triton interpreter failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


def test_production_inkling2_router_wires_fused_elastic_gglr_with_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HALO_FUSED_ELASTIC_GGLR_ROUTER and HALO_FUSED_ALL_PROMOTED dispatch Inkling2TopKRouter
    through FusedElasticGGLRTopKRouter with exact CPU parity, clean state_dict, and live weight invalidation."""
    spec = get_fused_kernel_spec("HALO_FUSED_ELASTIC_GGLR_ROUTER")
    assert spec.default_on is False
    assert spec.module == "halo.kernels.inkling2_topk_router"

    monkeypatch.delenv("HALO_FUSED_ELASTIC_GGLR_ROUTER", raising=False)
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    assert fused_elastic_gglr_router_enabled() is False
    assert fused_profile_status()["HALO_FUSED_ELASTIC_GGLR_ROUTER"] is False

    # Global 1-flag opt-out keeps HALO_FUSED_ELASTIC_GGLR_ROUTER disabled.
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    assert fused_elastic_gglr_router_enabled() is False
    assert fused_profile_status()["HALO_FUSED_ELASTIC_GGLR_ROUTER"] is False

    apply_inkling2_patches()
    torch.manual_seed(123)
    cfg = Inkling2TextConfig(
        hidden_size=32,
        num_local_experts=16,
        num_experts_per_tok=4,
        routed_scaling_factor=8.0,
    )
    router_ref = Inkling2TopKRouter(cfg).eval()
    router_dut = Inkling2TopKRouter(cfg).eval()
    nn.init.normal_(router_ref.weight, std=0.2)
    nn.init.normal_(router_ref.e_score_correction_bias, std=0.3)
    router_dut.load_state_dict(router_ref.state_dict())
    expected_state_keys = set(router_ref.state_dict().keys())

    h = torch.randn((2, 7, 32), generator=torch.Generator().manual_seed(456), dtype=torch.bfloat16)
    with torch.no_grad():
        ref_logits, ref_weights, ref_indices = router_ref(h)

    # Confirm default unset flags do NOT dispatch standard Inkling2TopKRouter through FusedElasticGGLRTopKRouter,
    # and explicit HALO_FUSED_ELASTIC_GGLR_ROUTER=1 opts in and executes FusedElasticGGLRTopKRouter.forward.
    call_count = 0
    orig_fused_fwd = FusedElasticGGLRTopKRouter.forward

    def _counting_forward(self, hidden_states):
        nonlocal call_count
        call_count += 1
        return orig_fused_fwd(self, hidden_states)

    monkeypatch.setattr(FusedElasticGGLRTopKRouter, "forward", _counting_forward)
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    monkeypatch.delenv("HALO_FUSED_ELASTIC_GGLR_ROUTER", raising=False)
    assert fused_elastic_gglr_router_enabled() is False
    with torch.no_grad():
        router_dut(h)
    assert call_count == 0

    monkeypatch.setenv("HALO_FUSED_ELASTIC_GGLR_ROUTER", "1")
    assert fused_elastic_gglr_router_enabled() is True
    assert fused_profile_status()["HALO_FUSED_ELASTIC_GGLR_ROUTER"] is True

    with torch.no_grad():
        dut_logits, dut_weights, dut_indices = router_dut(h)

    assert call_count == 1
    assert set(router_dut.state_dict().keys()) == expected_state_keys
    torch.testing.assert_close(dut_logits, ref_logits, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dut_weights, ref_weights, atol=1e-6, rtol=1e-6)
    assert torch.equal(dut_indices, ref_indices)

    # Enable via HALO_FUSED_ALL_PROMOTED=1 (with individual flag unset) and verify cache invalidates on weight update.
    monkeypatch.delenv("HALO_FUSED_ELASTIC_GGLR_ROUTER", raising=False)
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "1")
    assert fused_elastic_gglr_router_enabled() is True
    assert fused_profile_status()["HALO_FUSED_ELASTIC_GGLR_ROUTER"] is True

    with torch.no_grad():
        delta_w = torch.randn_like(router_dut.weight) * 0.1
        router_ref.weight.add_(delta_w)
        router_dut.weight.add_(delta_w)
        ref_l2, ref_w2, ref_i2 = router_ref(h)
        dut_l2, dut_w2, dut_i2 = router_dut(h)

    assert call_count == 3  # 1 on router_ref + 1 on router_dut after mutation
    torch.testing.assert_close(dut_l2, ref_l2, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dut_w2, ref_w2, atol=1e-6, rtol=1e-6)
    assert torch.equal(dut_i2, ref_i2)

    # Explicit 0 overrides HALO_FUSED_ALL_PROMOTED=1.
    monkeypatch.setenv("HALO_FUSED_ELASTIC_GGLR_ROUTER", "0")
    assert fused_elastic_gglr_router_enabled() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
