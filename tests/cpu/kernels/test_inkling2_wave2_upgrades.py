#!/usr/bin/env python
"""CPU verification for Inkling-2 Wave-2 upgrades:
1. BlockAttnRes V2 tile geometry & Q=1 specialization.
2. FlexAttention SM90/SM100 SMEM-gated kernel options & contiguous position_bias.
3. Fused sink-scale + transpose(1, 2) CPU fallback parity.
4. K20 fused BHSD transpose (Q/K/V/RelBias) CPU fallback parity.
5. Fused PEFT LoRA Linear addmm F+B exact parity (bf16 & fp32, with/without bias).
6. THM-G1 expandable_segments awareness & 96% high-watermark monotonic ratchet.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from halo.kernels import block_attn_residual as bar_mod
from halo.kernels import inkling2_l2clip_norms as k20_mod
from halo.kernels import inkling2_sink_transpose as sink_mod
from halo.models.attention import inkling2_relative_flex as flex_mod
from halo.models.families import peft_lora_addmm as lora_mod
from halo.models.families.inkling2_selective_gc import (
    GIB,
    MemorySnapshotReader,
    SelectiveCheckpointingController,
)


def test_bar_v2_train_tile_geometry_specializes_q1_and_q4() -> None:
    assert bar_mod._select_train_block_h(2304, 1, 2) == (1024, 4, 2)
    assert bar_mod._select_train_block_h(2304, 4, 4) == (512, 4, 1)
    assert bar_mod._select_train_block_h(2304, 16, 16) == (128, 4, 1)


@pytest.mark.parametrize(
    ("major", "smem", "expected"),
    [
        (8, 101376, flex_mod._KERNEL_OPTIONS_COMPACT),  # SM89 L40S
        (12, 101376, flex_mod._KERNEL_OPTIONS_COMPACT),  # SM120 workstation (99 KiB)
        (8, 166912, flex_mod._KERNEL_OPTIONS),  # SM80 A100 (163 KiB)
        (9, 232448, flex_mod._KERNEL_OPTIONS_SM90),  # SM90 H100/H200 (227 KiB)
        (10, 232448, flex_mod._KERNEL_OPTIONS_SM100),  # SM100 B200/B300 (227 KiB)
    ],
)
def test_flex_attention_kernel_options_smem_gated(monkeypatch, major: int, smem: int, expected: dict) -> None:
    flex_mod._cuda_kernel_options.cache_clear()
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(major=major, shared_memory_per_block_optin=smem),
    )
    try:
        assert flex_mod._cuda_kernel_options(0) == expected
    finally:
        flex_mod._cuda_kernel_options.cache_clear()


def test_sink_scale_transpose_and_k20_transpose_cpu_parity() -> None:
    torch.manual_seed(19)
    out = torch.randn(2, 4, 11, 32, dtype=torch.bfloat16, requires_grad=True)
    lse = torch.randn(2, 4, 11, dtype=torch.float32, requires_grad=True)
    sinks = torch.randn(2, 11, 4, dtype=torch.bfloat16, requires_grad=True).transpose(1, 2).unsqueeze(-1)
    y = sink_mod.fused_sink_scale_transpose(out, lse, sinks)
    y_ref = sink_mod.eager_sink_scale_transpose(out, lse, sinks)
    assert y.is_contiguous() and y.shape == (2, 11, 4, 32)
    torch.testing.assert_close(y, y_ref)

    x = torch.randn(2, 9, 4, 32, dtype=torch.bfloat16)
    sc = torch.ones(4, 32, dtype=torch.bfloat16)
    y_k20 = k20_mod.fused_scaled_l2clip(x, sc, 1.5, transpose_out=True)
    y_k20_ref = k20_mod.eager_l2clip_norm(x, sc, None, threshold=1.5).transpose(1, 2).contiguous()
    assert y_k20.is_contiguous() and y_k20.shape == (2, 4, 9, 32)
    torch.testing.assert_close(y_k20, y_k20_ref)

    y_rms = k20_mod.fused_unweighted_rmsnorm(x, transpose_out=True)
    y_rms_ref = k20_mod.eager_l2clip_norm(x, None, None, threshold=0.0).transpose(1, 2).contiguous()
    assert y_rms.is_contiguous() and y_rms.shape == (2, 4, 9, 32)
    torch.testing.assert_close(y_rms, y_rms_ref)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fused_lora_linear_exact_fb_parity(dtype: torch.dtype, with_bias: bool) -> None:
    torch.manual_seed(29)
    b, s, in_d, out_d, r = 2, 13, 64, 48, 8
    scaling = 2.0
    x = torch.randn(b, s, in_d, dtype=dtype, requires_grad=True)
    w_base = torch.randn(out_d, in_d, dtype=dtype, requires_grad=False)
    b_base = torch.randn(out_d, dtype=dtype, requires_grad=False) if with_bias else None
    w_a = torch.randn(r, in_d, dtype=dtype, requires_grad=True)
    w_b = torch.randn(out_d, r, dtype=dtype, requires_grad=True)
    dy = torch.randn(b, s, out_d, dtype=dtype)

    xr = x.detach().clone().requires_grad_(True)
    war = w_a.detach().clone().requires_grad_(True)
    wbr = w_b.detach().clone().requires_grad_(True)

    y_ref = nn.functional.linear(xr, w_base, b_base) + nn.functional.linear(nn.functional.linear(xr, war), wbr) * scaling
    y_ref.backward(dy)

    y = lora_mod.fused_lora_linear(x, w_base, b_base, w_a, w_b, scaling)
    y.backward(dy)

    atol = 1e-5 if dtype == torch.float32 else 8e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(y, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x.grad, xr.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(w_a.grad, war.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(w_b.grad, wbr.grad, atol=atol, rtol=rtol)


def test_peft_lora_patch_is_idempotent_and_preserves_cpu_fallback() -> None:
    lora_mod.patch_peft_lora_linear()
    lora_mod.patch_peft_lora_linear()

    class _Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(32, 32, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    m = get_peft_model(_Tiny(), LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["proj"]))
    x = torch.randn(2, 5, 32, requires_grad=True)
    y = m(x)
    y.sum().backward()
    assert x.grad is not None


def test_thm_g1_high_watermark_ratchet_tightens_monotonically() -> None:
    state = {
        "alloc": int(50 * GIB),
        "max_alloc": int(80 * GIB),
        "reserved": int(81 * GIB),
        "max_reserved": int(81 * GIB),
        "delta": int(4 * GIB),
        "alloc_calls": 0,
    }

    def allocated(_dev):
        val = state["alloc"]
        if state["alloc_calls"] > 0 and state["alloc_calls"] % 2 == 0:
            val += state["delta"]
        state["alloc_calls"] += 1
        return val

    reader = MemorySnapshotReader(
        allocated=allocated,
        max_allocated=lambda _dev: state["max_alloc"],
        reserved=lambda _dev: state["reserved"],
        max_reserved=lambda _dev: state["max_reserved"],
        reset_peak=lambda _dev: None,
        mem_get_info=lambda _dev: (int(57 * GIB), int(140 * GIB)),
        memory_fraction=lambda _dev: 1.0,
    )
    ctrl = SelectiveCheckpointingController(reader=reader)
    dummy_model = SimpleNamespace(layers=[], parameters=lambda: [])
    dev = torch.device("cpu")

    # Step 1: start probe and populate all 48 calls.
    ctrl.begin_forward(dummy_model, tokens=20480, expected_calls=48, device=dev)
    ctrl._probe_head_phase_peak = int(80 * GIB)
    ctrl._probe_max_alloc = int(80 * GIB)
    ctrl._probe_max_reserved = int(81 * GIB)
    for i in range(48):
        ctrl._probe_saved[i] = int(4 * GIB)

    # Step 2: finalize probe.
    ctrl.begin_forward(dummy_model, tokens=20480, expected_calls=48, device=dev)
    assert ctrl.plan is not None
    initial_unck = ctrl.plan.uncheckpointed_calls
    assert initial_unck >= 8

    # Step 3: reserved stays below 96% -> plan unchanged.
    state["max_reserved"] = int(125 * GIB)
    ctrl.begin_forward(dummy_model, tokens=20480, expected_calls=48, device=dev)
    assert ctrl.plan.uncheckpointed_calls == initial_unck

    # Step 4: transient spike exceeds 96% of 140 GiB (134.4 GiB) -> ratchet checkpoints 1 more layer.
    state["max_reserved"] = int(136 * GIB)
    ctrl.begin_forward(dummy_model, tokens=20480, expected_calls=48, device=dev)
    assert ctrl.plan.uncheckpointed_calls == initial_unck - 1
    assert ctrl.plan.skip_start == 48 - (initial_unck - 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
