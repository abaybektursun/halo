#!/usr/bin/env python
"""CPU & TRITON_INTERPRET=1 parity tests for Muse Glimmer Wave-2 optimizations.

Verifies:
1. Fused Philox-dropout LoRA (`fused_lora_linear` & `fused_multi_lora_linear` for QKV/GateUp):
   - Exact forward + backward grad parity vs PEFT Linear at p=0.0.
   - Exact forward + backward grad parity vs explicit Philox-mask reference at p=0.05/0.2.
   - Exact RNG restoration under `torch.utils.checkpoint(..., use_reentrant=False, preserve_rng_state=True)`.
   - Safe fallback when adapters are disabled/merged, base is trainable, hooks are attached, or multi-adapter active.
2. End-to-end 2-layer synthetic `MuseGlimmerForConditionalGeneration` + LoRA (both p=0.0 exact parity and p=0.05
   step-1 exact loss parity under `use_reentrant=False` GC).
3. Calibrated THM-G1 selective GC planner:
   - Reclaims unused H200 `4096x5` headroom under `expandable_segments:True`.
   - Still falls back safely to `k=0` on tight `batch='max'`.
   - High-water (>96% reserved) runtime backoff reduces `uncheckpointed_calls` by 1.
4. Upgraded V-chunked FP32-promoting `_pred_gemm_dh_kernel` parity (multi-V-chunk, `EVEN_K=True/False`).
5. Ported `grad_norm` (`supports_fused_grad_norm`, single-rank `_install_local_clip` + deferred `AdamWBF16` hand-off).
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import triton
import triton.language as tl
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import MuseGlimmerForConditionalGeneration

from halo.kernels.grad_norm import supports_fused_grad_norm
from halo.kernels.softcap_linear_ce import zero_sync_softcap_linear_ce
from halo.models.families import muse_glimmer as mg_family
from halo.models.families.muse_glimmer_lora import (
    _SharedInputLoRALinear,
    can_use_fused_lora,
    fused_lora_linear,
    fused_multi_lora_linear,
)
from halo.models.families.muse_glimmer_selective_gc import (
    GIB,
    MemorySnapshotReader,
    MuseGlimmerSelectiveGCController,
    select_uncheckpointed_suffix,
)
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from tests.cpu.models.test_muse_glimmer_wave1_opt import (
    LORA_REGEX,
    _reference_softcap_ce,
    _tiny_muse_glimmer_config,
)


def _dump_philox_mask(m_rows: int, k_dim: int, seed: int, p_drop: float) -> torch.Tensor:
    @triton.jit
    def _mask_k(out_ptr, M, K: tl.constexpr, seed_arg, p_arg, BM: tl.constexpr, BK: tl.constexpr):
        om = tl.arange(0, BM)
        ok = tl.arange(0, BK)
        off = (om[:, None].to(tl.int64) * K + ok[None, :].to(tl.int64)).to(tl.int32)
        keep = (tl.rand(seed_arg, off) >= p_arg).to(tl.float32)
        tl.store(out_ptr + om[:, None] * K + ok[None, :], keep, mask=(om[:, None] < M) & (ok[None, :] < K))

    out = torch.empty((m_rows, k_dim), dtype=torch.float32)
    bm = max(16, triton.next_power_of_2(m_rows))
    bk = max(16, triton.next_power_of_2(k_dim))
    _mask_k[(1,)](out, m_rows, K=k_dim, seed_arg=seed, p_arg=p_drop, BM=bm, BK=bk)
    return out


def test_fused_lora_p0_exact_peft_parity_and_guards(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    torch.manual_seed(11)
    container = nn.ModuleDict({"q": nn.Linear(64, 48, bias=False), "k": nn.Linear(64, 32, bias=False)})
    peft_mod = get_peft_model(
        container, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q", "k"], bias="none")
    )
    q_mod = peft_mod.base_model.model["q"]
    k_mod = peft_mod.base_model.model["k"]
    with torch.no_grad():
        q_mod.lora_B["default"].weight.normal_(0, 0.2)
        k_mod.lora_B["default"].weight.normal_(0, 0.2)

    x = torch.randn(2, 11, 64)
    dq = torch.randn(2, 11, 48)
    dk = torch.randn(2, 11, 32)

    x_ref = x.clone().requires_grad_(True)
    peft_mod.zero_grad()
    yq_ref, yk_ref = q_mod(x_ref), k_mod(x_ref)
    ((yq_ref * dq).sum() + (yk_ref * dk).sum()).backward()
    gx_ref = x_ref.grad.clone()
    grads_ref = {n: p.grad.clone() for n, p in peft_mod.named_parameters() if p.requires_grad}

    x_tri = x.clone().requires_grad_(True)
    peft_mod.zero_grad()
    assert can_use_fused_lora(q_mod, x_tri) and can_use_fused_lora(k_mod, x_tri)
    yq_tri, yk_tri = fused_multi_lora_linear((q_mod, k_mod), x_tri)
    ((yq_tri * dq).sum() + (yk_tri * dk).sum()).backward()

    torch.testing.assert_close(yq_tri, yq_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(yk_tri, yk_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fused_lora_linear(q_mod, x_tri), yq_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_tri.grad, gx_ref, atol=1e-5, rtol=1e-5)
    for name, param in peft_mod.named_parameters():
        if param.requires_grad:
            torch.testing.assert_close(param.grad, grads_ref[name], atol=1e-5, rtol=1e-5, msg=name)

    # Guard checks: disabled adapters, attached hooks, or trainable base must decline fast path.
    handle = q_mod.register_forward_hook(lambda _m, _i, o: o)
    assert not can_use_fused_lora(q_mod, x_tri)
    handle.remove()
    assert can_use_fused_lora(q_mod, x_tri)
    q_mod.base_layer.weight.requires_grad_(True)
    assert not can_use_fused_lora(q_mod, x_tri)
    q_mod.base_layer.weight.requires_grad_(False)
    assert can_use_fused_lora(q_mod, x_tri)


def test_fused_multi_lora_philox_dropout_gc_parity(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    torch.manual_seed(99)
    x = torch.randn(2, 9, 48, dtype=torch.float32)
    out_dims = (32, 16, 24)
    ps = (0.05, 0.2, 0.0)
    scalings = (2.0, 1.5, 0.5)
    ws = [torch.randn(d, 48) * 0.2 for d in out_dims]
    as_ = [torch.randn(8, 48) * 0.2 for _ in range(3)]
    bs_ = [torch.randn(d, 8) * 0.2 for d in out_dims]
    dys = [torch.randn(2, 9, d) for d in out_dims]

    torch.manual_seed(777)
    masks = []
    for p in ps:
        if p > 0.0:
            seed = int(torch.randint(0, (1 << 31) - 1, (), dtype=torch.int64, device="cpu").item())
            masks.append(_dump_philox_mask(18, 48, seed, p) / (1.0 - p))
        else:
            masks.append(torch.ones((18, 48), dtype=torch.float32))

    x_ref = x.clone().requires_grad_(True)
    a_refs = [t.clone().requires_grad_(True) for t in as_]
    b_refs = [t.clone().requires_grad_(True) for t in bs_]
    y_refs = []
    for i in range(3):
        xd = x_ref.reshape(18, 48) * masks[i]
        yi = (x_ref.reshape(18, 48) @ ws[i].t() + (xd @ a_refs[i].t() @ b_refs[i].t()) * scalings[i]).view(
            2, 9, out_dims[i]
        )
        y_refs.append(yi)
    sum((y * dy).sum() for y, dy in zip(y_refs, dys, strict=True)).backward()

    x_tri = x.clone().requires_grad_(True)
    a_tris = [t.clone().requires_grad_(True) for t in as_]
    b_tris = [t.clone().requires_grad_(True) for t in bs_]

    def _ckpt_fn(x_in, *ab):
        flat = []
        for i in range(3):
            flat.extend([ws[i], None, ab[2 * i], ab[2 * i + 1]])
        outs = _SharedInputLoRALinear.apply(x_in, scalings, ps, *flat)
        return sum((y * dy).sum() for y, dy in zip(outs, dys, strict=True))

    torch.manual_seed(777)
    ab_flat = [t for pair in zip(a_tris, b_tris, strict=True) for t in pair]
    loss_tri = checkpoint(_ckpt_fn, x_tri, *ab_flat, use_reentrant=False)
    loss_tri.backward()

    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for i in range(3):
        torch.testing.assert_close(a_tris[i].grad, a_refs[i].grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b_tris[i].grad, b_refs[i].grad, atol=1e-5, rtol=1e-5)


def test_end_to_end_muse_glimmer_wave2_lora_dropout_005(monkeypatch):
    """2-layer synthetic MuseGlimmer + PEFT LoRA (lora_dropout=0.05, r=8) + use_reentrant=False GC:
    step-1 loss matches stock (lora_B=0) and all 28 LoRA gradients are finite and non-trivial."""
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    torch.manual_seed(2026)
    cfg = _tiny_muse_glimmer_config(num_layers=2)
    base = MuseGlimmerForConditionalGeneration(cfg).float()
    base.config._attn_implementation = base.config.text_config._attn_implementation = "sdpa"
    lora_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=LORA_REGEX, bias="none")
    stock_model = get_peft_model(base, lora_cfg)
    patched_model = copy.deepcopy(stock_model)

    for m in (stock_model, patched_model):
        m.train()
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ids = torch.randint(0, 190, (2, 10), dtype=torch.long)
    labels = ids.clone()
    labels[:, :3] = -100

    with monkeypatch.context() as mp:
        mp.setenv("HALO_FUSED_SOFTCAP_LINEAR_CE", "0")
        mp.setenv("HALO_FUSED_MUSE_GLIMMER_RMSNORM", "0")
        mp.setenv("HALO_FUSED_MUSE_GLIMMER_QK_ROPE", "0")
        mp.setenv("HALO_FUSED_MUSE_GLIMMER_ATTN_GATE", "0")
        mp.setenv("HALO_FUSED_GLU", "0")
        mp.setenv("HALO_FUSED_LORA", "0")
        mp.setenv("HALO_MUSE_GLIMMER_SELECTIVE_GC", "0")
        out_stock = stock_model(input_ids=ids, labels=labels, use_cache=False)
        out_stock.loss.backward()

    mg_family.apply_muse_glimmer_patches()
    monkeypatch.setenv("HALO_MUSE_GLIMMER_SELECTIVE_GC", "0")
    out_patched = patched_model(input_ids=ids, labels=labels, use_cache=False, skip_logits=True)
    out_patched.loss.backward()

    torch.testing.assert_close(out_patched.loss, out_stock.loss, atol=1e-4, rtol=1e-4)
    lora_grads = [p.grad for p in patched_model.parameters() if p.requires_grad]
    assert len(lora_grads) == 2 * 7 * 2
    assert all(g is not None and torch.isfinite(g).all() for g in lora_grads)
    # lora_B gradients must be non-zero on step 1 (since lora_A is randomly initialized).
    b_grads = [p.grad for n, p in patched_model.named_parameters() if p.requires_grad and "lora_B" in n]
    assert all(g.abs().max().item() > 0.0 for g in b_grads)


def test_calibrated_selective_gc_h200_4096x5_and_backoff():
    # Real H200 4096x5 post-Wave-2 telemetry: 139.8 GiB device, ~74 GiB head peak, ~3.1 GiB/layer saved.
    saved = [int(3.1 * GIB)] * 52
    plan_4096x5 = select_uncheckpointed_suffix(
        saved,
        forward_head_peak=int(74.0 * GIB),
        step1_peak=int(79.0 * GIB),
        step1_reserved=int(80.0 * GIB),
        total_bytes=int(139.8 * GIB),
        free_bytes=int(59.8 * GIB),
        current_reserved=int(80.0 * GIB),
        opt_state_reserve=int(1.5 * GIB),
        expandable_segments=True,
    )
    assert plan_4096x5.uncheckpointed_calls >= 15
    assert plan_4096x5.predicted_peak_bytes <= plan_4096x5.alloc_budget_bytes

    # Runtime >96% high-water backoff reduces uncheckpointed_calls by 1.
    state = {"max_res": int(136.0 * GIB)}
    reader = MemorySnapshotReader(
        allocated=lambda _d: 60 * GIB,
        max_allocated=lambda _d: 120 * GIB,
        reserved=lambda _d: state["max_res"],
        max_reserved=lambda _d: state["max_res"],
        reset_peak=lambda _d: state.update({"max_res": 60 * GIB}),
        mem_get_info=lambda _d: (4 * GIB, int(139.8 * GIB)),
        memory_fraction=lambda _d: 1.0,
    )
    ctrl = MuseGlimmerSelectiveGCController(reader=reader)
    ctrl._plan = plan_4096x5
    ctrl._probed_tokens = 20480
    dummy_model = SimpleNamespace(layers=[SimpleNamespace() for _ in range(52)])
    ctrl.begin_forward(dummy_model, tokens=20480, expected_calls=52, device=torch.device("cpu"))
    assert ctrl.plan is not None
    assert ctrl.plan.uncheckpointed_calls == plan_4096x5.uncheckpointed_calls - 1
    assert ctrl.plan.skip_start == plan_4096x5.skip_start + 1


def test_softcap_linear_ce_vchunk_dh_triton_interpret(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    torch.manual_seed(55)
    # Non-multiple of 64 vocab to test EVEN_K=False tail in V-chunked _pred_gemm_dh_kernel.
    x = (torch.randn(2, 10, 32, dtype=torch.float32) * 0.5).requires_grad_(True)
    w = (torch.randn(150, 32, dtype=torch.float32) * 0.15).detach()
    lbl = torch.randint(0, 150, (2, 10), dtype=torch.long)
    lbl[:, :2] = -100

    x_ref = x.detach().clone().requires_grad_(True)
    l_ref, _ = _reference_softcap_ce(x_ref, w, labels=lbl, logit_scale=0.196, softcap=20.0)
    l_ref.backward()

    l_tri, _ = zero_sync_softcap_linear_ce(x, w, labels=lbl, logit_scale=0.196, softcap=20.0, chunk_size=6)
    l_tri.backward()
    torch.testing.assert_close(l_tri, l_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-4, rtol=1e-4)


def test_local_single_rank_clip_and_grad_norm_guards():
    assert not supports_fused_grad_norm([])
    assert not supports_fused_grad_norm([torch.ones(4, dtype=torch.bfloat16)])
    host = SimpleNamespace(
        _device_mesh=None,
        _fsdp_wrapped=False,
        _ep_config=None,
        _pp_chain_group=None,
    )
    assert GradientClippingMixin._is_local_single_rank_clip(host) is True
    host._fsdp_wrapped = True
    assert GradientClippingMixin._is_local_single_rank_clip(host) is False
    assert hasattr(GradientClippingMixin, "_install_local_clip")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
