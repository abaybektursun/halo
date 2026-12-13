#!/usr/bin/env python
"""CPU & TRITON_INTERPRET=1 parity tests for Muse Glimmer Wave-1 optimizations.

Verifies:
1. Hardened ZeroSyncSoftcapLinearCE (M_chunk clamp, sech^2/Taylor/expm1, vec4 pad, active-row compaction, 0 atomics).
2. Fused (1+w) centered sandwich RMSNorm + fused residual add + weightless RMSNorm (single-pass & multi-pass D).
3. Fused weightless QK-RMSNorm + q * qk_scale_factor + optional RoPE (sliding RoPE & NoPE layers).
4. Fused attention output gate (attn_out * sigmoid(gate)).
5. End-to-end 2-layer synthetic MuseGlimmerForConditionalGeneration with LoRA + use_reentrant=False GC vs stock HF.
6. THM-G1 HBM-aware selective activation checkpointing (Step-1 probe, Step-2 suffix skip, OOM-safe fallback, re-probe).
7. SM120 workstation Blackwell classification in halo.hardware.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from halo import hardware
from halo.kernels.muse_glimmer_attn_gate import eager_sigmoid_gate_mul, fused_sigmoid_gate_mul
from halo.kernels.muse_glimmer_qk_norm_rope import (
    eager_muse_glimmer_qk_norm_rope,
    fused_muse_glimmer_qk_norm_rope,
)
from halo.kernels.muse_glimmer_rmsnorm import (
    eager_muse_glimmer_rmsnorm,
    fused_muse_glimmer_rmsnorm,
)
from halo.kernels.muse_spark_residual_gate import eager_muse_spark_residual_gate, fused_muse_spark_residual_gate
from halo.kernels.softcap_linear_ce import zero_sync_softcap_linear_ce
from halo.models.families import muse_glimmer as mg_family
from halo.models.families.muse_glimmer_selective_gc import (
    _CONTROLLER_ATTR,
    GIB,
    MemorySnapshotReader,
    MuseGlimmerSelectiveGCController,
    select_uncheckpointed_suffix,
)

LORA_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


def _reference_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    vocab_size: int | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    w_eff = weight if vocab_size is None else weight[:vocab_size]
    b_eff = None if bias is None else (bias if vocab_size is None else bias[:vocab_size])
    if shift_labels is None:
        assert labels is not None
        h = hidden[..., :-1, :].reshape(-1, hidden.shape[-1])
        t = labels[..., 1:].reshape(-1)
    else:
        h = hidden.reshape(-1, hidden.shape[-1])
        t = shift_labels.reshape(-1)
    logits = F.linear(h.float(), w_eff.float())
    if logit_scale is not None:
        logits = logits * logit_scale
    if b_eff is not None:
        logits = logits + b_eff.float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss_sum = F.cross_entropy(logits, t, ignore_index=ignore_index, reduction="sum")
    mask = t != ignore_index
    n_valid = mask.sum(dtype=torch.float32)
    if num_items_in_batch is None:
        denom = n_valid.clamp_min(1.0)
    elif isinstance(num_items_in_batch, torch.Tensor):
        denom = num_items_in_batch.float().reshape(()).clamp_min(1.0)
    else:
        denom = torch.tensor(float(num_items_in_batch), dtype=torch.float32).clamp_min(1.0)
    loss = loss_sum / denom
    with torch.no_grad():
        acc = ((logits.argmax(dim=-1) == t) & mask).sum(dtype=torch.float32) / n_valid.clamp_min(1.0)
    return loss, acc


@pytest.mark.parametrize(
    ("b", "s", "h", "v", "cut_v", "train_w", "use_shift", "num_items", "scale", "softcap"),
    [
        (2, 11, 32, 133, None, False, False, None, 0.19611613513818404, 20.0),
        (2, 11, 32, 133, None, True, False, None, 0.19611613513818404, 20.0),
        (1, 19, 48, 140, 129, True, True, 12, 0.25, 15.0),
        (2, 9, 32, 130, None, False, False, torch.tensor(10), None, None),
    ],
)
def test_softcap_linear_ce_triton_interpret_parity(
    monkeypatch, b, s, h, v, cut_v, train_w, use_shift, num_items, scale, softcap
):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    torch.manual_seed(17)
    eff_v = cut_v or v
    x = (torch.randn(b, s, h, dtype=torch.float32) * 0.7).detach()
    w = (torch.randn(v, h, dtype=torch.float32) * 0.15).detach()
    tgt = torch.randint(0, eff_v, (b, s), dtype=torch.long)
    tgt[:, : max(1, s // 3)] = -100  # prompt masking (train_on_completions_only)

    x_ref = x.clone().requires_grad_(True)
    w_ref = w.clone().requires_grad_(train_w)
    loss_ref, acc_ref = _reference_softcap_ce(
        x_ref,
        w_ref,
        labels=None if use_shift else tgt,
        shift_labels=tgt if use_shift else None,
        logit_scale=scale,
        softcap=softcap,
        vocab_size=cut_v,
        num_items_in_batch=num_items,
    )
    loss_ref.backward()

    x_tri = x.clone().requires_grad_(True)
    w_tri = w.clone().requires_grad_(train_w)
    loss_tri, acc_tri = zero_sync_softcap_linear_ce(
        x_tri,
        w_tri,
        labels=None if use_shift else tgt,
        shift_labels=tgt if use_shift else None,
        logit_scale=scale,
        softcap=softcap,
        vocab_size=cut_v,
        num_items_in_batch=num_items,
        chunk_size=8,  # force multi-chunk M_chunk clamping & accumulation
        return_token_accuracy=True,
    )
    loss_tri.backward()

    torch.testing.assert_close(loss_tri, loss_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(acc_tri, acc_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    if train_w:
        torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=1e-4, rtol=1e-4)
        if cut_v is not None:
            assert torch.equal(w_tri.grad[cut_v:], torch.zeros_like(w_tri.grad[cut_v:]))
    else:
        assert w_tri.grad is None


def test_softcap_linear_ce_all_ignored_and_extreme_logits_triton_interpret(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    torch.manual_seed(0)

    # All-ignored labels must produce exact zero loss and gradients (never NaN).
    h = torch.randn(2, 7, 32, dtype=torch.float32, requires_grad=True)
    w = torch.randn(130, 32, dtype=torch.float32, requires_grad=True)
    ignored = torch.full((2, 7), -100, dtype=torch.long)
    loss, acc = zero_sync_softcap_linear_ce(
        h, w, labels=ignored, logit_scale=0.196, softcap=20.0, chunk_size=4, return_token_accuracy=True
    )
    loss.backward()
    assert loss.item() == 0.0 and acc.item() == 0.0
    assert torch.isfinite(h.grad).all() and (h.grad == 0).all()
    assert torch.isfinite(w.grad).all() and (w.grad == 0).all()

    # Extreme small & large pre-cap logits exercising 5th-order Taylor + sech^2 + expm1.
    h2 = torch.cat([torch.full((1, 4, 32), 1e-4), torch.full((1, 4, 32), 20.0)], dim=1).requires_grad_(True)
    w2 = (torch.randn(130, 32) * 0.5).requires_grad_(True)
    lbl = torch.randint(0, 130, (1, 8), dtype=torch.long)
    h2_ref = h2.detach().clone().requires_grad_(True)
    w2_ref = w2.detach().clone().requires_grad_(True)
    l_ref, _ = _reference_softcap_ce(h2_ref, w2_ref, labels=lbl, logit_scale=0.196, softcap=20.0)
    l_ref.backward()
    l_tri, _ = zero_sync_softcap_linear_ce(
        h2, w2, labels=lbl, logit_scale=0.196, softcap=20.0, chunk_size=4, return_token_accuracy=True
    )
    l_tri.backward()
    assert torch.isfinite(l_tri) and torch.isfinite(h2.grad).all() and torch.isfinite(w2.grad).all()
    torch.testing.assert_close(l_tri, l_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(h2.grad, h2_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w2.grad, w2_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    ("m", "d", "offset", "with_weight", "train_w", "with_residual"),
    [
        (11, 96, 1.0, True, False, False),  # single-pass centered LoRA
        (11, 96, 1.0, True, True, True),  # single-pass centered + residual + dw
        (7, 96, 0.0, False, False, False),  # weightless RMSNorm
        (5, 2112, 1.0, True, False, True),  # multi-pass non-pow2 (>2048) LoRA + residual
        (5, 2112, 1.0, True, True, True),  # multi-pass non-pow2 (>2048) full SFT + residual
    ],
)
def test_muse_glimmer_rmsnorm_triton_interpret_parity(
    monkeypatch, m, d, offset, with_weight, train_w, with_residual
):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    torch.manual_seed(23)
    x = torch.randn(2, m, d, dtype=torch.float32)
    w = torch.randn(d, dtype=torch.float32) * 0.2 if with_weight else None
    res = torch.randn(2, m, d, dtype=torch.float32) if with_residual else None
    grad_out = torch.randn(2, m, d, dtype=torch.float32)
    eps = 1e-8 if with_residual else 1e-5

    x_ref = x.clone().requires_grad_(True)
    w_ref = None if w is None else w.clone().requires_grad_(train_w)
    r_ref = None if res is None else res.clone().requires_grad_(True)
    y_ref = eager_muse_glimmer_rmsnorm(x_ref, w_ref, eps, offset=offset, residual=r_ref)
    y_ref.backward(grad_out)

    x_tri = x.clone().requires_grad_(True)
    w_tri = None if w is None else w.clone().requires_grad_(train_w)
    r_tri = None if res is None else res.clone().requires_grad_(True)
    y_tri = fused_muse_glimmer_rmsnorm(x_tri, w_tri, eps, offset=offset, residual=r_tri)
    y_tri.backward(grad_out)

    torch.testing.assert_close(y_tri, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    if w_tri is not None and train_w:
        torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    if r_tri is not None:
        torch.testing.assert_close(r_tri.grad, r_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("rope_mode", ["none", "2d_full", "3d_batched", "3d_half"])
def test_muse_glimmer_qk_norm_rope_triton_interpret_parity(monkeypatch, rope_mode):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    torch.manual_seed(31)
    B, S, H_q, H_k, D = 2, 11, 6, 2, 32
    q = torch.randn(B, S, H_q, D, dtype=torch.float32)
    k = torch.randn(B, S, H_k, D, dtype=torch.float32)
    if rope_mode == "none":
        cos, sin = None, None
    elif rope_mode == "2d_full":
        angles = torch.randn(S, D // 2)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
    elif rope_mode == "3d_batched":
        angles = torch.randn(B, S, D // 2)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
    else:
        angles = torch.randn(B, S, D // 2)
        cos, sin = angles.cos(), angles.sin()

    # Non-contiguous upstream gradients (simulating FA/SDPA transposed backward).
    goq = torch.randn(B, S, H_q, D).transpose(1, 2)
    gok = torch.randn(B, S, H_k, D).transpose(1, 2)

    q_ref, k_ref = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
    oq_ref, ok_ref = eager_muse_glimmer_qk_norm_rope(q_ref, k_ref, cos, sin, eps=1e-5, q_scale=3.87)
    (oq_ref * goq).sum().add((ok_ref * gok).sum()).backward()

    q_tri, k_tri = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
    oq_tri, ok_tri = fused_muse_glimmer_qk_norm_rope(q_tri, k_tri, cos, sin, eps=1e-5, q_scale=3.87)
    (oq_tri * goq).sum().add((ok_tri * gok).sum()).backward()

    torch.testing.assert_close(oq_tri, oq_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ok_tri, ok_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(q_tri.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_tri.grad, k_ref.grad, atol=1e-5, rtol=1e-5)


def test_muse_glimmer_attn_gate_triton_interpret_parity(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    torch.manual_seed(41)
    a = torch.randn(2, 13, 96, dtype=torch.float32)
    g = torch.randn(2, 13, 96, dtype=torch.float32)
    dout = torch.randn_like(a)

    a_ref, g_ref = a.clone().requires_grad_(True), g.clone().requires_grad_(True)
    y_ref = eager_sigmoid_gate_mul(a_ref, g_ref)
    y_ref.backward(dout)

    a_tri, g_tri = a.clone().requires_grad_(True), g.clone().requires_grad_(True)
    y_tri = fused_sigmoid_gate_mul(a_tri, g_tri)
    y_tri.backward(dout)

    torch.testing.assert_close(y_tri, y_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(a_tri.grad, a_ref.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(g_tri.grad, g_ref.grad, atol=1e-6, rtol=1e-6)


def test_muse_spark_residual_gate_cpu_parity():
    torch.manual_seed(5)
    res = torch.randn(2, 7, 32, dtype=torch.float32, requires_grad=True)
    hid = torch.randn(2, 7, 32, dtype=torch.float32, requires_grad=True)
    gate = torch.randn(32, dtype=torch.float32, requires_grad=True)
    out = fused_muse_spark_residual_gate(res, hid, gate, 0.3, 1e-3)
    ref = eager_muse_spark_residual_gate(res, hid, gate, 0.3, 1e-3)
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)


def _tiny_muse_glimmer_config(num_layers: int = 2) -> MuseGlimmerConfig:
    return MuseGlimmerConfig(
        image_token_id=200,
        video_token_id=201,
        out_hidden_size=32,
        projector_hidden_size=32,
        text_config={
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "hidden_activation": "silu",
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "sliding_window": 8,
            "tie_word_embeddings": False,
            "layer_types": ["sliding_attention", "full_attention"] * (num_layers // 2),
            "layer_rope_theta": [500000.0, 0] * (num_layers // 2),
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "patch_size": 4,
            "patch_temporal": 2,
            "pos_emb_height": 2,
            "pos_emb_width": 2,
            "merge_size": 2,
            "layer_types": ["full_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"},
        },
    )


def test_end_to_end_muse_glimmer_lora_matches_stock_exact(monkeypatch):
    """2-layer synthetic MuseGlimmerForConditionalGeneration with LoRA + use_reentrant=False GC:
    patched Wave-1 stack under TRITON_INTERPRET=1 reproduces stock HF loss & every LoRA gradient."""
    torch.manual_seed(1234)
    cfg = _tiny_muse_glimmer_config(num_layers=2)
    base_stock = MuseGlimmerForConditionalGeneration(cfg).float()
    base_stock.config._attn_implementation = base_stock.config.text_config._attn_implementation = "sdpa"
    lora_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=LORA_REGEX, bias="none")
    stock_model = get_peft_model(base_stock, lora_cfg)
    patched_model = copy.deepcopy(stock_model)

    for m in (stock_model, patched_model):
        m.train()
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ids = torch.randint(0, 190, (2, 12), dtype=torch.long)
    labels = ids.clone()
    labels[:, :4] = -100  # train_on_completions_only

    # 1. Stock unmodified forward + backward (all HALO_FUSED_* disabled).
    with monkeypatch.context() as mp:
        mp.setenv("HALO_FUSED_SOFTCAP_LINEAR_CE", "0")
        mp.setenv("HALO_FUSED_MUSE_GLIMMER_RMSNORM", "0")
        mp.setenv("HALO_FUSED_MUSE_GLIMMER_QK_ROPE", "0")
        mp.setenv("HALO_FUSED_MUSE_GLIMMER_ATTN_GATE", "0")
        mp.setenv("HALO_FUSED_GLU", "0")
        mp.setenv("HALO_MUSE_GLIMMER_SELECTIVE_GC", "0")
        out_stock = stock_model(input_ids=ids, labels=labels, use_cache=False)
        out_stock.loss.backward()

    # 2. Patched Wave-1 stack (runs real Triton kernels when TRITON_INTERPRET=1, else fused eager CPU path).
    mg_family.apply_muse_glimmer_patches()
    monkeypatch.setenv("HALO_MUSE_GLIMMER_SELECTIVE_GC", "0")
    out_patched = patched_model(input_ids=ids, labels=labels, use_cache=False, skip_logits=True)
    out_patched.loss.backward()

    assert out_patched.logits is None, "Fused SoftcapLinearCE must not materialize [B, S, V] logits"
    assert getattr(out_patched, "token_accuracy", None) is not None
    torch.testing.assert_close(out_patched.loss, out_stock.loss, atol=1e-4, rtol=1e-4)

    # Verify token_accuracy matches stock argmax accuracy exactly.
    with torch.no_grad():
        shift_logits = out_stock.logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        expected_acc = ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().float() / mask.sum().float()
    torch.testing.assert_close(out_patched.token_accuracy, expected_acc, atol=1e-5, rtol=1e-5)

    # Verify every single LoRA parameter gradient matches stock HF.
    stock_grads = {name: p.grad for name, p in stock_model.named_parameters() if p.requires_grad}
    assert len(stock_grads) == 2 * 7 * 2  # 2 layers * 7 projections * (lora_A + lora_B)
    for name, param in patched_model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(param.grad, stock_grads[name], atol=1e-4, rtol=1e-4, msg=name)


def test_selective_gc_planner_budget_and_oom_safety():
    # Generous H200 141 GiB headroom (4k x 1, ~60 GiB weights, ~1 GiB/layer): uncheckpoints suffix layers safely.
    saved = [1 * GIB] * 52
    plan_generous = select_uncheckpointed_suffix(
        saved,
        forward_head_peak=62 * GIB,
        step1_peak=65 * GIB,
        step1_reserved=68 * GIB,
        total_bytes=141 * GIB,
        free_bytes=73 * GIB,
        current_reserved=68 * GIB,
        opt_state_reserve=2 * GIB,
    )
    assert 0 < plan_generous.uncheckpointed_calls <= 52
    assert plan_generous.predicted_peak_bytes <= plan_generous.alloc_budget_bytes

    # Tight batch='max' headroom (step1 already near budget): safely falls back to k=0 (full GC).
    plan_tight = select_uncheckpointed_suffix(
        saved,
        forward_head_peak=120 * GIB,
        step1_peak=126 * GIB,
        step1_reserved=132 * GIB,
        total_bytes=141 * GIB,
        free_bytes=9 * GIB,
        current_reserved=132 * GIB,
        opt_state_reserve=2 * GIB,
    )
    assert plan_tight.uncheckpointed_calls == 0
    assert plan_tight.skip_start == 52


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_selective_gc_controller_probes_step1_and_skips_step2_exact(monkeypatch, use_reentrant):
    """THM-G1 controller on a 4-layer MuseGlimmerTextModel: probes Step 1 under full GC, uncheckpoints suffix on
    Step 2 with identical loss/grads, and safely re-probes if a larger sequence arrives."""
    mg_family.apply_muse_glimmer_patches()
    monkeypatch.setenv("HALO_MUSE_GLIMMER_SELECTIVE_GC", "1")
    monkeypatch.setenv("HALO_FUSED_SOFTCAP_LINEAR_CE", "0")
    monkeypatch.setenv("HALO_FUSED_MUSE_GLIMMER_RMSNORM", "0")
    monkeypatch.setenv("HALO_FUSED_MUSE_GLIMMER_QK_ROPE", "0")
    monkeypatch.setenv("HALO_FUSED_MUSE_GLIMMER_ATTN_GATE", "0")

    torch.manual_seed(77)
    cfg = _tiny_muse_glimmer_config(num_layers=4)
    model_gc = MuseGlimmerForConditionalGeneration(cfg).float().train()
    model_gc.config._attn_implementation = model_gc.config.text_config._attn_implementation = "sdpa"
    model_sel = copy.deepcopy(model_gc)

    for m in (model_gc, model_sel):
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})

    # Fake CUDA-like memory reader: 141 GiB GPU, 60 GiB base, 2 GiB per recomputed layer.
    state = {"alloc": 60 * GIB, "max_alloc": 62 * GIB, "max_res": 64 * GIB}
    call_counter = {"n": 0}

    def fake_alloc(_dev):
        # Simulate layer allocation growth during backward probe.
        call_counter["n"] += 1
        return state["alloc"] + (call_counter["n"] % 2) * (2 * GIB)

    reader = MemorySnapshotReader(
        allocated=fake_alloc,
        max_allocated=lambda _d: state["max_alloc"],
        reserved=lambda _d: 64 * GIB,
        max_reserved=lambda _d: state["max_res"],
        reset_peak=lambda _d: None,
        mem_get_info=lambda _d: (77 * GIB, 141 * GIB),
        memory_fraction=lambda _d: 1.0,
    )
    ctrl = MuseGlimmerSelectiveGCController(reader=reader)
    setattr(model_sel.model.language_model, _CONTROLLER_ATTR, ctrl)

    ids = torch.randint(0, 190, (1, 10), dtype=torch.long)

    # Step 1: full GC probe.
    model_sel.zero_grad()
    loss_s1 = model_sel(input_ids=ids, labels=ids, use_cache=False).loss
    loss_s1.backward()
    assert ctrl.is_probing and ctrl.plan is None

    # Reference full GC step.
    model_gc.zero_grad()
    loss_ref = model_gc(input_ids=ids, labels=ids, use_cache=False).loss
    loss_ref.backward()
    torch.testing.assert_close(loss_s1, loss_ref, atol=1e-6, rtol=1e-6)

    # Step 2: resolves suffix plan and skips recompute with identical gradients.
    model_sel.zero_grad()
    loss_s2 = model_sel(input_ids=ids, labels=ids, use_cache=False).loss
    loss_s2.backward()
    assert not ctrl.is_probing
    assert ctrl.plan is not None and ctrl.plan.uncheckpointed_calls == 4
    torch.testing.assert_close(loss_s2, loss_ref, atol=1e-6, rtol=1e-6)
    for (n1, p1), (_, p2) in zip(model_sel.named_parameters(), model_gc.named_parameters(), strict=True):
        if p2.grad is None:
            assert p1.grad is None, n1
        else:
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-5, msg=n1)

    # Step 3 with larger sequence: safely invalidates plan and re-probes under full GC.
    ids_big = torch.randint(0, 190, (1, 16), dtype=torch.long)
    model_sel.zero_grad()
    model_sel(input_ids=ids_big, labels=ids_big, use_cache=False).loss.backward()
    assert ctrl.is_probing and ctrl.plan is None


@pytest.mark.parametrize(
    ("capability", "is_dc_bw", "is_ws_bw", "grouped_mm"),
    [
        ((8, 9), False, False, False),
        ((9, 0), False, False, True),
        ((10, 0), True, False, True),
        ((10, 3), True, False, True),
        ((11, 0), True, False, True),
        ((12, 0), False, True, False),
    ],
)
def test_hardware_sm120_classification(monkeypatch, capability, is_dc_bw, is_ws_bw, grouped_mm):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: capability)
    assert hardware.is_blackwell_gpu() is is_dc_bw
    assert hardware.is_blackwell_workstation_gpu() is is_ws_bw
    assert hardware.supports_grouped_mm() is grouped_mm


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
