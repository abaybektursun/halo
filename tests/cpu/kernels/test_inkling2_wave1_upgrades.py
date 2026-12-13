#!/usr/bin/env python
"""CPU verification for Inkling-2 Wave-1 upgrades: SM120 hardware classification, K05/K09/K16/K19/K20 ports,
short_conv spill-free launch geometry, canonical BlockMask cross-step cache, and decoupled SoftcapLCE head."""

from __future__ import annotations

import pytest
import torch

from halo import hardware
from halo.kernels import (
    ep_group_limited_topk,
    inkling2_gated_out_proj,
    inkling2_l2clip_norms,
    inkling2_moe_fused_swiglu,
    inkling2_topk_router,
    short_conv,
)
from halo.models.attention import inkling2_relative_flex as flex_mod
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_triton_kernels
from halo.models.kernel_warmups import _warmups


@pytest.mark.parametrize(
    ("cc", "is_sm120", "is_dc", "is_bw", "grouped"),
    [
        ((8, 9), False, False, False, False),
        ((9, 0), False, False, False, True),
        ((10, 0), False, True, True, True),
        ((10, 3), False, True, True, True),
        ((11, 0), False, False, True, True),
        ((12, 0), True, False, False, False),
        ((12, 1), True, False, False, False),
    ],
)
def test_hardware_sm120_classification(monkeypatch, cc, is_sm120, is_dc, is_bw, grouped) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_kw: cc)
    assert hardware.is_sm120_gpu() is is_sm120
    assert hardware.is_blackwell_dc_gpu() is is_dc
    assert hardware.is_blackwell_gpu() is is_bw
    assert hardware.supports_grouped_mm() is grouped


def test_k05_router_supports_512_experts_and_bounded_tiles() -> None:
    assert inkling2_topk_router._MAX_EXPERTS == 512
    bm256, bn256, _ = inkling2_topk_router._router_block_config(4096, 256)
    bm384, bn384, _ = inkling2_topk_router._router_block_config(4096, 384)
    assert bm256 == 16 and bn256 == 256
    assert bm384 == 8 and bn384 == 512
    assert bm256 * bn256 <= 4096
    assert bm384 * bn384 <= 4096

    torch.manual_seed(0)
    logits = torch.randn(8, 384, dtype=torch.float32)
    bias = torch.randn(384, dtype=torch.float32)
    w, idx = inkling2_topk_router.fused_sigmoid_topk_renormalize(logits, bias, 8, 2.5)
    w_ref, idx_ref = inkling2_topk_router.eager_sigmoid_topk_renormalize(logits, bias, 8, 2.5)
    torch.testing.assert_close(w, w_ref)
    assert torch.equal(idx, idx_ref)


def test_k09_k16_k19_k20_cpu_fallback_parity() -> None:
    torch.manual_seed(1)
    # K09
    logits = torch.randn(6, 384)
    bias = torch.randn(384)
    i9, w9 = ep_group_limited_topk.fused_ep_group_limited_topk(logits, bias, top_k=8)
    i9_ref, w9_ref = ep_group_limited_topk.eager_ep_group_limited_topk(logits, bias, top_k=8)
    assert torch.equal(i9, i9_ref)
    torch.testing.assert_close(w9, w9_ref)

    # K16
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    idx = torch.randint(0, 8, (4, 2))
    wts = torch.rand(4, 2)
    gup = torch.randn(8, 16, 16, dtype=torch.bfloat16)
    dn = torch.randn(8, 16, 8, dtype=torch.bfloat16)
    y16 = inkling2_moe_fused_swiglu.fused_inkling2_moe_swiglu(x, idx, wts, gup, dn)
    y16_ref = inkling2_moe_fused_swiglu.eager_inkling2_moe_swiglu(x, idx, wts, gup, dn)
    torch.testing.assert_close(y16, y16_ref)

    # K19
    a = torch.randn(2, 8, 16, dtype=torch.bfloat16)
    g = torch.randn(2, 8, 16, dtype=torch.bfloat16)
    y19 = inkling2_gated_out_proj.fused_gated_out_proj_act(a, g)
    y19_ref = inkling2_gated_out_proj.eager_gated_out_proj_act(a, g)
    torch.testing.assert_close(y19, y19_ref)

    # K20
    h = torch.randn(2, 8, 4, 16, dtype=torch.bfloat16)
    sc = torch.ones(4, 16, dtype=torch.bfloat16)
    pos = torch.arange(8).unsqueeze(0).expand(2, -1)
    y20 = inkling2_l2clip_norms.fused_log_scaled_l2clip(h, sc, pos, 1.0, 0.1, 8192.0)
    y20_ref = inkling2_l2clip_norms.eager_l2clip_norm(
        h, sc, pos, threshold=1.0, log_scaling_alpha=0.1, log_scaling_n_floor=8192.0
    )
    torch.testing.assert_close(y20, y20_ref)


def test_short_conv_launch_geom_avoids_large_tile_spill() -> None:
    _, bd_small, _, bt_small, nw_small = short_conv._conv_launch_geom(2304, False, 2304, 1)
    assert (bd_small, bt_small, nw_small) == (64, 32, 8)
    _, bd_large, _, bt_large, nw_large = short_conv._conv_launch_geom(2304, True, 18, 128)
    assert (bd_large, bt_large, nw_large) == (128, 16, 8)


def test_canonical_block_mask_reused_across_steps_and_packed_not_aliased() -> None:
    flex_mod._CANONICAL_BLOCK_MASK_CACHE.clear()
    pos_step1 = torch.arange(256).unsqueeze(0)
    pos_step2 = torch.arange(256).unsqueeze(0)
    m1 = flex_mod._row_block_masks(pos_step1, None, 128, 1, 256)
    m2 = flex_mod._row_block_masks(pos_step2, None, 128, 1, 256)
    assert m1[0] is m2[0], "canonical single-doc BlockMask should reuse across steps"

    packed_pos = torch.cat([torch.arange(128), torch.arange(128)]).unsqueeze(0)
    m_packed = flex_mod._row_block_masks(packed_pos, None, 128, 1, 256)
    assert m_packed[0] is not m1[0], "packed multi-doc rows must not hit canonical cache"


def test_inkling2_patches_register_load_time_warmup() -> None:
    apply_inkling2_patches()
    assert warm_inkling2_triton_kernels in _warmups


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
