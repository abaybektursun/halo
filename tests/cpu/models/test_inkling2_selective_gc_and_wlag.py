"""CPU unit tests for frozen ShortConvolution w_lag caching, 1-pass frozen ShortConv backward,
and Step-1-probed per-call selective activation checkpointing (THM-G1) on Inkling2Loop."""

from __future__ import annotations

import copy
import math

import pytest
import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopShortConvolution,
)

import halo.kernels.short_conv as short_conv_mod
import halo.models.families.inkling2_selective_gc as selective_gc_mod
from halo.models.families.inkling2 import _SHORT_CONV_WLAG_CACHE_ATTR, _static_conv_w_lag, apply_inkling2_patches
from halo.models.families.inkling2_selective_gc import (
    _CONTROLLER_ATTR,
    GIB,
    MemorySnapshotReader,
    SelectiveCheckpointingController,
    select_uncheckpointed_suffix,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT


def _make_fake_reader(
    *,
    total_gib: float,
    free_gib: float,
    base_alloc_gib: float,
    step1_peak_gib: float,
    step1_reserved_gib: float,
    per_call_saved_gib: float,
    mem_fraction: float = 1.0,
) -> tuple[MemorySnapshotReader, dict[str, int]]:
    """Deterministic fake CUDA memory reader that simulates Step-1 recompute allocation deltas."""
    state = {
        "alloc": int(base_alloc_gib * GIB),
        "peak": int(step1_peak_gib * GIB),
        "reserved": int(step1_reserved_gib * GIB),
        "delta": int(per_call_saved_gib * GIB),
        "alloc_calls": 0,
    }

    def allocated(_dev):
        # Alternate base and base+delta across paired (before, after) recompute readings.
        val = state["alloc"]
        if state["alloc_calls"] > 0 and state["alloc_calls"] % 2 == 0:
            val += state["delta"]
        state["alloc_calls"] += 1
        return val

    reader = MemorySnapshotReader(
        allocated=allocated,
        max_allocated=lambda _dev: state["peak"],
        reserved=lambda _dev: state["reserved"],
        max_reserved=lambda _dev: state["reserved"],
        reset_peak=lambda _dev: None,
        mem_get_info=lambda _dev: (int(free_gib * GIB), int(total_gib * GIB)),
        memory_fraction=lambda _dev: mem_fraction,
    )
    return reader, state


# ---------------------------------------------------------------------------
# 1. w_lag cache correctness & invalidation
# ---------------------------------------------------------------------------


def test_static_conv_w_lag_caches_frozen_weight_and_invalidates_on_mutation():
    cfg = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    conv_mod = Inkling2LoopShortConvolution(cfg.hidden_size, conv_kernel_size=4, layer_idx=0, conv_idx=0)
    conv_mod.conv1d.weight.requires_grad_(False)

    ref = conv_mod.conv1d.weight.squeeze(1).flip(-1).t().contiguous()
    w1 = _static_conv_w_lag(conv_mod, conv_mod.conv1d.weight)
    w2 = _static_conv_w_lag(conv_mod, conv_mod.conv1d.weight)

    assert w1 is w2
    assert torch.equal(w1, ref)
    assert w1.is_contiguous() and not w1.requires_grad

    # In-place mutation bumps weight._version -> cache must refresh with new values.
    with torch.no_grad():
        conv_mod.conv1d.weight.add_(0.5)
    w3 = _static_conv_w_lag(conv_mod, conv_mod.conv1d.weight)
    assert w3 is not w1
    assert torch.equal(w3, conv_mod.conv1d.weight.squeeze(1).flip(-1).t().contiguous())

    # Switching to trainable clears cache and preserves autograd to conv1d.weight.
    conv_mod.conv1d.weight.requires_grad_(True)
    w_train = _static_conv_w_lag(conv_mod, conv_mod.conv1d.weight)
    assert not hasattr(conv_mod, _SHORT_CONV_WLAG_CACHE_ATTR)
    assert w_train.requires_grad
    w_train.sum().backward()
    assert conv_mod.conv1d.weight.grad is not None
    assert torch.allclose(conv_mod.conv1d.weight.grad, torch.ones_like(conv_mod.conv1d.weight))


# ---------------------------------------------------------------------------
# 2. short_conv frozen-weight 1-pass backward & zero x save
# ---------------------------------------------------------------------------


def test_triton_short_conv_frozen_weight_skips_x_save_and_dv_kernel(monkeypatch):
    events: list[tuple[str, dict]] = []
    saved_records: list[tuple] = []

    class _FakeKernel:
        def __init__(self, name: str):
            self.name = name

        def __getitem__(self, _grid):
            def _launch(*_args, **kwargs):
                events.append((self.name, kwargs))

            return _launch

    monkeypatch.setattr(short_conv_mod, "_short_conv_fwd_kernel", _FakeKernel("fwd"))
    monkeypatch.setattr(short_conv_mod, "_short_conv_bwd_dv_kernel", _FakeKernel("bwd_dv"))
    monkeypatch.setattr(short_conv_mod, "_short_conv_bwd_dx_kernel", _FakeKernel("bwd_dx"))

    orig_bwd = short_conv_mod._TritonShortConvFn.backward

    def _recording_bwd(ctx, grad_y):
        saved_records.append(ctx.saved_tensors)
        return orig_bwd(ctx, grad_y)

    monkeypatch.setattr(short_conv_mod._TritonShortConvFn, "backward", _recording_bwd)

    # Case A: Frozen static weight (LoRA SFT) -> x is NOT saved, bwd_dv is NOT launched, bwd_dx gets HAS_OUT_SCALE=True.
    x = torch.randn(1, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 32, dtype=torch.bfloat16, requires_grad=False)
    scale = 1.0 / math.sqrt(5)
    y = short_conv_mod.triton_short_conv(x, w_static=w, kernel_size=4, residual_add=True, out_scale=scale)
    y.backward(torch.ones_like(y))

    assert len(saved_records) == 1
    assert saved_records[0][0] is None, "Frozen static ShortConv must not save activation x for backward"
    assert [name for name, _ in events] == ["fwd", "bwd_dx"]
    assert events[1][1]["HAS_OUT_SCALE"] is True

    # Case B: Trainable static weight -> x IS saved, bwd_dv IS launched, bwd_dx gets HAS_OUT_SCALE=False.
    events.clear()
    saved_records.clear()
    x2 = torch.randn(1, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(4, 32, dtype=torch.bfloat16, requires_grad=True)
    y2 = short_conv_mod.triton_short_conv(x2, w_static=w2, kernel_size=4, residual_add=True, out_scale=scale)
    y2.backward(torch.ones_like(y2))

    assert saved_records[0][0] is not None
    assert [name for name, _ in events] == ["fwd", "bwd_dv", "bwd_dx"]
    assert events[2][1]["HAS_OUT_SCALE"] is False


# ---------------------------------------------------------------------------
# 3. THM-G1 memory budgeting across H200 / H100 / L40S / capped devices
# ---------------------------------------------------------------------------


def test_select_uncheckpointed_suffix_h200_sweeps_and_small_gpu_safety():
    # H200 141 GiB, 1k x 1: 48 calls @ 0.20 GiB -> ALL 48/48 calls uncheckpointed.
    plan_1k = select_uncheckpointed_suffix(
        [int(0.20 * GIB)] * 48,
        forward_head_peak=int(50.5 * GIB),
        step1_peak=int(50.8 * GIB),
        step1_reserved=int(52.8 * GIB),
        total_bytes=int(141 * GIB),
        free_bytes=int(86 * GIB),
        current_reserved=int(53 * GIB),
    )
    assert plan_1k.uncheckpointed_calls == 48
    assert plan_1k.skip_start == 0
    assert plan_1k.predicted_peak_bytes <= plan_1k.alloc_budget_bytes

    # H200 141 GiB, 16k tokens: 48 calls @ 2.8 GiB -> partial suffix fits cleanly with >= 10 GiB safety reserve.
    plan_16k = select_uncheckpointed_suffix(
        [int(2.8 * GIB)] * 48,
        forward_head_peak=int(67.0 * GIB),
        step1_peak=int(73.4 * GIB),
        step1_reserved=int(76.5 * GIB),
        total_bytes=int(141 * GIB),
        free_bytes=int(62 * GIB),
        current_reserved=int(77 * GIB),
        expandable_segments=True,
    )
    assert 15 <= plan_16k.uncheckpointed_calls <= 22
    assert plan_16k.skip_start == 48 - plan_16k.uncheckpointed_calls
    assert plan_16k.predicted_peak_bytes <= plan_16k.alloc_budget_bytes
    assert plan_16k.total_device_bytes - plan_16k.alloc_budget_bytes >= 12 * GIB

    # H200 139.8 GiB, 4096x5 (real Wave-1 telemetry): calibrated budget (~126 GiB) uncheckpoints >= 10/48 calls
    # (up from 7/48 under the old 16 GiB + 1.04x cushion) while preserving >= 12 GiB total cushion.
    plan_4096x5 = select_uncheckpointed_suffix(
        [int(4.10 * GIB)] * 48,
        forward_head_peak=int(80.53 * GIB),
        step1_peak=int(80.53 * GIB),
        step1_reserved=int(81.20 * GIB),
        total_bytes=int(139.80 * GIB),
        free_bytes=int(57.50 * GIB),
        current_reserved=int(81.20 * GIB),
        expandable_segments=True,
    )
    assert 9 <= plan_4096x5.uncheckpointed_calls <= 13
    assert plan_4096x5.total_device_bytes - plan_4096x5.alloc_budget_bytes >= 12 * GIB

    # H100 80 GiB, tight memory: step1 peak 72 GiB already past safe budget -> stays 100% checkpointed.
    plan_h100 = select_uncheckpointed_suffix(
        [int(1.6 * GIB)] * 48,
        forward_head_peak=int(68.0 * GIB),
        step1_peak=int(72.0 * GIB),
        step1_reserved=int(75.0 * GIB),
        total_bytes=int(80 * GIB),
        free_bytes=int(3 * GIB),
        current_reserved=int(75 * GIB),
    )
    assert plan_h100.uncheckpointed_calls == 0
    assert plan_h100.skip_start == 48

    # L40S 48 GiB: tight memory -> cleanly stays 100% checkpointed.
    plan_l40s = select_uncheckpointed_suffix(
        [int(0.5 * GIB)] * 48,
        forward_head_peak=int(37.0 * GIB),
        step1_peak=int(40.0 * GIB),
        step1_reserved=int(42.0 * GIB),
        total_bytes=int(48 * GIB),
        free_bytes=int(4 * GIB),
        current_reserved=int(42 * GIB),
    )
    assert plan_l40s.uncheckpointed_calls == 0

    # Capped H200 (memory_fraction=0.66 -> ~93 GiB cap): respects per-process memory fraction!
    plan_capped = select_uncheckpointed_suffix(
        [int(2.8 * GIB)] * 48,
        forward_head_peak=int(67.0 * GIB),
        step1_peak=int(73.4 * GIB),
        step1_reserved=int(76.5 * GIB),
        total_bytes=int(141 * GIB),
        free_bytes=int(62 * GIB),
        current_reserved=int(77 * GIB),
        memory_fraction=0.66,
    )
    assert plan_capped.uncheckpointed_calls < plan_16k.uncheckpointed_calls
    assert plan_capped.total_device_bytes == int(141 * GIB * 0.66)
    assert plan_capped.predicted_peak_bytes <= plan_capped.alloc_budget_bytes

    plan_tight_cap = select_uncheckpointed_suffix(
        [int(2.8 * GIB)] * 48,
        forward_head_peak=int(67.0 * GIB),
        step1_peak=int(73.4 * GIB),
        step1_reserved=int(76.5 * GIB),
        total_bytes=int(141 * GIB),
        free_bytes=int(62 * GIB),
        current_reserved=int(77 * GIB),
        memory_fraction=0.55,
    )
    assert plan_tight_cap.uncheckpointed_calls == 0

    # Lazy optimizer state reserve shifts peaks up so full FT never over-commits.
    plan_opt = select_uncheckpointed_suffix(
        [int(0.5 * GIB)] * 48,
        forward_head_peak=int(55.0 * GIB),
        step1_peak=int(56.0 * GIB),
        step1_reserved=int(58.0 * GIB),
        total_bytes=int(141 * GIB),
        free_bytes=int(80 * GIB),
        current_reserved=int(59 * GIB),
        opt_state_reserve=int(72.0 * GIB),
    )
    assert plan_opt.uncheckpointed_calls == 0


# ---------------------------------------------------------------------------
# 4. End-to-end Inkling2Loop THM-G1 parity, partial suffix, re-probe & guards
# ---------------------------------------------------------------------------


def _prep_tiny_lora_like_model(seed: int = 13) -> Inkling2LoopForCausalLM:
    apply_inkling2_patches()
    torch.manual_seed(seed)
    cfg = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    model = Inkling2LoopForCausalLM(cfg).float()
    # Mimic LoRA SFT: freeze everything except attention projection linears.
    for name, p in model.named_parameters():
        p.requires_grad_("self_attn" in name and "linear" in name)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    return model


@pytest.mark.parametrize("per_call_gib,expect_full_unckpt", [(0.1, True), (5.0, False)])
def test_inkling2_loop_selective_gc_exact_parity_and_recompute_reduction(
    monkeypatch, per_call_gib: float, expect_full_unckpt: bool
):
    """Step-1 probe + Step-2/3 selective checkpointing produces bit-identical losses and grads vs full GC."""
    ref_model = _prep_tiny_lora_like_model(seed=17)
    opt_model = copy.deepcopy(ref_model)

    # Disable selective GC on reference model via env switch.
    reader, _ = _make_fake_reader(
        total_gib=141.0,
        free_gib=85.0,
        base_alloc_gib=50.0,
        step1_peak_gib=55.0,
        step1_reserved_gib=57.0,
        per_call_saved_gib=per_call_gib,
    )
    ctrl = SelectiveCheckpointingController(reader=reader)
    setattr(opt_model.model, _CONTROLLER_ATTR, ctrl)

    # Count actual recompute calls on opt_model by spying on checkpoint invocations.
    ckpt_calls = {"count": 0}
    orig_inner_list = []
    for layer in opt_model.model.layers:
        orig_fn = layer._gradient_checkpointing_func
        orig_inner_list.append(orig_fn)

        def _counting_wrapper(fn, *args, _orig=orig_fn, **kwargs):
            ckpt_calls["count"] += 1
            return _orig(fn, *args, **kwargs)

        _counting_wrapper.__wrapped__ = orig_fn
        layer._gradient_checkpointing_func = _counting_wrapper

    expected_calls = (
        opt_model.config.loop_layer_index_start
        + opt_model.config.loop_num_passes
        * (opt_model.config.loop_layer_index_end - opt_model.config.loop_layer_index_start)
        + (opt_model.config.num_hidden_layers - opt_model.config.loop_layer_index_end)
    )

    gen = torch.Generator().manual_seed(99)
    for step in range(3):
        ids = torch.randint(0, ref_model.config.vocab_size, (1, 12), generator=gen)

        # Reference (full checkpointing)
        monkeypatch.setattr(selective_gc_mod, "_SELECTIVE_GC_ENABLED", False)
        ref_model.zero_grad(set_to_none=True)
        loss_ref = ref_model(input_ids=ids, use_cache=False).logits.float().square().mean()
        loss_ref.backward()

        # Selective GC (THM-G1)
        monkeypatch.setattr(selective_gc_mod, "_SELECTIVE_GC_ENABLED", True)
        ckpt_calls["count"] = 0
        opt_model.zero_grad(set_to_none=True)
        loss_opt = opt_model(input_ids=ids, use_cache=False).logits.float().square().mean()
        loss_opt.backward()

        torch.testing.assert_close(loss_opt, loss_ref, atol=1e-6, rtol=1e-6)
        for (n, p_ref), (_, p_opt) in zip(ref_model.named_parameters(), opt_model.named_parameters(), strict=True):
            if p_ref.requires_grad:
                assert p_opt.grad is not None, n
                torch.testing.assert_close(p_opt.grad, p_ref.grad, atol=1e-5, rtol=1e-5, msg=f"step={step} {n}")

        if step == 0:
            # Step 1 MUST run 100% checkpointed while probing.
            assert ckpt_calls["count"] == expected_calls
            assert ctrl.is_probing is True
        else:
            assert ctrl.plan is not None
            assert ctrl.is_probing is False
            if expect_full_unckpt:
                assert ctrl.plan.uncheckpointed_calls == expected_calls
                assert ckpt_calls["count"] == 0
            else:
                assert 0 < ctrl.plan.uncheckpointed_calls < expected_calls
                assert ckpt_calls["count"] == expected_calls - ctrl.plan.uncheckpointed_calls

    # Variable-length safety: larger token count must invalidate plan and re-probe under full checkpointing.
    bigger_ids = torch.randint(0, ref_model.config.vocab_size, (1, 20), generator=gen)
    ckpt_calls["count"] = 0
    opt_model.zero_grad(set_to_none=True)
    opt_model(input_ids=bigger_ids, use_cache=False).logits.float().square().mean().backward()
    assert ctrl.is_probing is True
    assert ckpt_calls["count"] == expected_calls


def test_inkling2_loop_selective_gc_guards_explicit_policy_and_distributed(monkeypatch):
    model = _prep_tiny_lora_like_model(seed=23)
    reader, _ = _make_fake_reader(
        total_gib=141.0,
        free_gib=85.0,
        base_alloc_gib=50.0,
        step1_peak_gib=55.0,
        step1_reserved_gib=57.0,
        per_call_saved_gib=0.1,
    )
    ctrl = SelectiveCheckpointingController(reader=reader)
    setattr(model.model, _CONTROLLER_ATTR, ctrl)

    ids = torch.randint(0, model.config.vocab_size, (1, 8))

    # Multi-rank distributed world -> must NOT activate.
    monkeypatch.setattr(selective_gc_mod, "_is_multi_rank_world", lambda: True)
    model(input_ids=ids, use_cache=False).logits.sum().backward()
    assert ctrl.is_probing is False and ctrl.plan is None

    # Explicit every_n_layers (not all layers checkpointed) -> must NOT activate.
    monkeypatch.setattr(selective_gc_mod, "_is_multi_rank_world", lambda: False)
    model.model.layers[1].gradient_checkpointing = False
    model.zero_grad(set_to_none=True)
    model(input_ids=ids, use_cache=False).logits.sum().backward()
    assert ctrl.is_probing is False and ctrl.plan is None

    # Eval mode -> must NOT activate.
    model.model.layers[1].gradient_checkpointing = True
    model.eval()
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    assert ctrl.is_probing is False and ctrl.plan is None


def test_inkling2_loop_selective_gc_survives_on_step_begin_peak_reset(monkeypatch):
    """Simulates EfficiencyCallback.on_step_begin() calling reset_peak_memory_stats() right before Step 2:
    max_allocated drops to idle weights+opt (49.29 GiB) while max_reserved stays at 98.27 GiB; _finalize_probe()
    must still use the true Step-1 peak (97.32 GiB) and uninflated frag ratio (~1.04, not 1.25)."""
    monkeypatch.setattr(selective_gc_mod, "_SELECTIVE_GC_ENABLED", True)
    model = _prep_tiny_lora_like_model(seed=31)

    state = {
        "alloc": int(49.29 * GIB),
        "max_alloc": int(97.32 * GIB),
        "reserved": int(98.27 * GIB),
        "max_reserved": int(98.27 * GIB),
        "delta": int(1.5 * GIB),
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
        mem_get_info=lambda _dev: (int(41.0 * GIB), int(141.0 * GIB)),
        memory_fraction=lambda _dev: 1.0,
    )
    ctrl = SelectiveCheckpointingController(reader=reader)
    setattr(model.model, _CONTROLLER_ATTR, ctrl)

    ids = torch.randint(0, model.config.vocab_size, (1, 10))
    # Step 1: probes under full checkpointing with true peaks (97.32 / 98.27 GiB).
    model.zero_grad(set_to_none=True)
    model(input_ids=ids, use_cache=False).logits.float().square().mean().backward()
    assert ctrl.is_probing is True

    # Simulate EfficiencyCallback.on_step_begin() resetting max_allocated down to idle weights+opt right before Step 2.
    state["max_alloc"] = int(49.29 * GIB)

    # Step 2: _finalize_probe() runs; must retain true 97.32 GiB step1_peak and ~1.04 frag ratio (~117 GiB budget).
    model.zero_grad(set_to_none=True)
    model(input_ids=ids, use_cache=False).logits.float().square().mean().backward()
    assert ctrl.plan is not None
    assert ctrl.plan.step1_peak_bytes >= int(97.32 * GIB)
    # Without the fix, raw_frag = 98.27 / 49.29 = 1.99 -> clamped 1.25 -> alloc_budget ~= 97.9 GiB (< 100 GiB).
    # With the fix, raw_frag = 98.27 / 97.32 = 1.01 -> clamped 1.04 -> alloc_budget ~= 117.7 GiB (> 115 GiB).
    assert ctrl.plan.alloc_budget_bytes > int(115.0 * GIB)
    assert ctrl.plan.uncheckpointed_calls > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
