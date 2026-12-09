#!/usr/bin/env python
"""Shared-prompt prefix KV deduplication, MergeLSE fp32 cotangent parity, and SDPG / SelfDistill trainer checks."""

from __future__ import annotations

import types
from collections import defaultdict

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.configs.distillation import SDPGArguments
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.trainers.distillation.divergences import reverse_kl_loss
from halo.trainers.distillation.prefix_cache import (
    SHARED_PREFIX_MIN_TOKENS,
    MergeLSE,
    batch_common_prefix_length,
    gqa_causal_attention_ref,
    group_identical_prefixes,
    shared_prefix_causal_attention,
    shared_prefix_lengths,
    should_share_prefix,
)
from halo.trainers.distillation.sdpg import DistributedSDPGTrainer
from halo.trainers.distillation.self_distillation import DistributedSelfDistillationTrainer
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

VOCAB = TINY_QWEN3_CONFIG["vocab_size"]


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def test_crossover_law_and_prefix_grouping():
    assert SHARED_PREFIX_MIN_TOKENS == 512
    assert not should_share_prefix(511, 4)
    assert should_share_prefix(512, 2)
    assert not should_share_prefix(1024, 1)

    a = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 9, 9, 9]])
    b = torch.tensor([[1, 2, 3, 8, 5], [1, 2, 9, 9, 0]])
    assert shared_prefix_lengths(a, b).tolist() == [3, 4]
    assert batch_common_prefix_length(a) == 2

    p_ids = torch.tensor([[0, 5, 6, 7], [0, 5, 6, 7], [1, 2, 3, 4], [0, 5, 6, 7], [1, 2, 3, 4]])
    p_mask = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]])
    u_idx, g_idx, min_valid = group_identical_prefixes(p_ids, p_mask)
    assert u_idx.tolist() == [0, 2]
    assert g_idx.tolist() == [0, 0, 1, 0, 1]
    assert min_valid == 3


@pytest.mark.parametrize("window_size", [None, 5], ids=["full-sink-gqa", "sliding-window"])
def test_merge_lse_and_shared_prefix_causal_attention_fp64_grad_parity(window_size):
    gen = torch.Generator().manual_seed(11)
    l_p, l_c, g_grad, g_nograd, h_q, h_kv, d_h = 8, 5, 3, 2, 4, 2, 16

    def _p(shape):
        return torch.randn(shape, generator=gen, dtype=torch.float64, requires_grad=True)

    q_p, k_p, v_p = _p((1, l_p, h_q, d_h)), _p((1, l_p, h_kv, d_h)), _p((1, l_p, h_kv, d_h))
    q_g, k_g, v_g = _p((g_grad, l_c, h_q, d_h)), _p((g_grad, l_c, h_kv, d_h)), _p((g_grad, l_c, h_kv, d_h))
    q_ng = torch.randn((g_nograd, l_c, h_q, d_h), generator=gen, dtype=torch.float64)
    k_ng = torch.randn((g_nograd, l_c, h_kv, d_h), generator=gen, dtype=torch.float64)
    v_ng = torch.randn((g_nograd, l_c, h_kv, d_h), generator=gen, dtype=torch.float64)
    sinks = torch.randn((h_q,), generator=gen, dtype=torch.float64, requires_grad=True)

    res = shared_prefix_causal_attention(
        q_p, k_p, v_p, q_g, k_g, v_g, q_ng, k_ng, v_ng, sinks=sinks, window_size=window_size
    )
    expected_kv = l_p if window_size is None else min(l_p, window_size - 1)
    assert res["kv_cache_tokens"] == expected_kv

    w_p = torch.randn_like(res["out_p"])
    w_g = torch.randn_like(res["out_grad"])
    loss_shared = (res["out_p"] * w_p).sum() + (res["out_grad"] * w_g).sum()
    grads_shared = torch.autograd.grad(loss_shared, (q_p, k_p, v_p, q_g, k_g, v_g, sinks))

    # Flat reference (duplicates prefix g_grad times + runs nograd branches independently).
    q_p_ref, k_p_ref, v_p_ref, q_g_ref, k_g_ref, v_g_ref, sinks_ref = [
        t.detach().clone().requires_grad_(True) for t in (q_p, k_p, v_p, q_g, k_g, v_g, sinks)
    ]
    qg_cat = torch.cat([q_p_ref.expand(g_grad, -1, -1, -1), q_g_ref], dim=1)
    kg_cat = torch.cat([k_p_ref.expand(g_grad, -1, -1, -1), k_g_ref], dim=1)
    vg_cat = torch.cat([v_p_ref.expand(g_grad, -1, -1, -1), v_g_ref], dim=1)
    out_g_full = gqa_causal_attention_ref(qg_cat, kg_cat, vg_cat, sinks=sinks_ref, window_size=window_size)
    with torch.no_grad():
        qng_cat = torch.cat([q_p_ref.expand(g_nograd, -1, -1, -1), q_ng], dim=1)
        kng_cat = torch.cat([k_p_ref.expand(g_nograd, -1, -1, -1), k_ng], dim=1)
        vng_cat = torch.cat([v_p_ref.expand(g_nograd, -1, -1, -1), v_ng], dim=1)
        out_ng_full = gqa_causal_attention_ref(qng_cat, kng_cat, vng_cat, sinks=sinks_ref, window_size=window_size)

    torch.testing.assert_close(res["out_grad"], out_g_full[:, l_p:], atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(res["out_nograd"], out_ng_full[:, l_p:], atol=1e-11, rtol=1e-11)

    loss_ref = (out_g_full[:1, :l_p] * w_p).sum() + (out_g_full[:, l_p:] * w_g).sum()
    grads_ref = torch.autograd.grad(loss_ref, (q_p_ref, k_p_ref, v_p_ref, q_g_ref, k_g_ref, v_g_ref, sinks_ref))
    for gs, gr in zip(grads_shared, grads_ref, strict=True):
        torch.testing.assert_close(gs, gr, atol=1e-11, rtol=1e-11)

    # Edge case: MergeLSE must remain finite when both branches are completely masked out (-inf).
    out_inf, lse_inf = MergeLSE.apply(
        torch.zeros(1, 2, 1, 4),
        torch.full((1, 1, 2), -float("inf")),
        torch.zeros(1, 2, 1, 4),
        torch.full((1, 1, 2), -float("inf")),
    )
    assert torch.isfinite(out_inf).all() and (lse_inf == -float("inf")).all()


def _sdpg_trainer(model, *, enable_cache: bool, min_tokens: int) -> DistributedSDPGTrainer:
    trainer = object.__new__(DistributedSDPGTrainer)
    trainer.model = model
    trainer.sdpg = SDPGArguments(sdpg_beta_base=0.5, sdpg_temperature=1.0)
    trainer.sdpg_loss_fn = reverse_kl_loss
    trainer.opd_positive_advantage_only = False
    trainer.enable_prefix_cache = enable_cache
    trainer.prefix_cache_min_tokens = min_tokens
    trainer.model_kwarg_keys = {"input_ids", "attention_mask", "logits_to_keep"}
    trainer._use_chunked_grpo_logprobs = False
    trainer.state = types.SimpleNamespace(global_step=1, max_steps=10)
    trainer.current_gradient_accumulation_steps = 1
    trainer.args = types.SimpleNamespace(per_device_train_batch_size=4, per_device_eval_batch_size=4, report_to=[])
    trainer.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m)
    return trainer


@pytest.mark.parametrize("family", ["qwen3", "qwen3_lora", "inkling2_loop"])
def test_sdpg_trainer_grouped_prefix_cache_reduces_prefix_tokens_with_parity(family):
    torch.manual_seed(3)
    if family == "inkling2_loop":
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).eval()
        vocab = model.config.get_text_config().vocab_size
    elif family == "qwen3_lora":
        base = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager"))
        model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"])).eval()
        vocab = VOCAB
    else:
        model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).eval()
        vocab = VOCAB

    # Two distinct prompts, two rollouts each (B=4, U=2).
    p_a = torch.tensor([5, 6, 7, 8, 9, 10])
    p_b = torch.tensor([11, 12, 13, 14, 15, 16])
    prefix_ids = torch.stack([p_a, p_a, p_b, p_b])
    prefix_mask = torch.ones_like(prefix_ids)
    comp_ids = torch.tensor([[17, 18, 19, 2], [20, 21, 2, 0], [22, 23, 2, 0], [24, 25, 26, 2]]) % vocab
    comp_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 1]])

    t_nocache = _sdpg_trainer(model, enable_cache=False, min_tokens=4)
    t_cache = _sdpg_trainer(model, enable_cache=True, min_tokens=4)

    shapes: list[tuple[int, int]] = []
    backbone = model.base_model.model if family == "qwen3_lora" else model
    target = backbone.model if hasattr(backbone, "model") else backbone
    hook = target.register_forward_pre_hook(
        lambda _m, _a, kw: shapes.append(tuple(kw["input_ids"].shape)), with_kwargs=True
    )

    with torch.no_grad():
        ref_logits = t_nocache._completion_logits(model, prefix_ids, prefix_mask, comp_ids, comp_mask)
        shapes_nocache = list(shapes)
        shapes.clear()
        cached_logits = t_cache._completion_logits(model, prefix_ids, prefix_mask, comp_ids, comp_mask)
        shapes_cache = list(shapes)
    hook.remove()

    # Without cache: (4, 10) = 40 forward tokens. With cache: (2, 6) + (4, 4) = 28 forward tokens (U=2 prefixes once).
    assert shapes_nocache == [(4, 10)]
    assert shapes_cache == [(2, 6), (4, 4)]
    valid = comp_mask.unsqueeze(-1).bool()
    torch.testing.assert_close(cached_logits * valid, ref_logits * valid, atol=1e-5, rtol=1e-5)

    # Also verify backbone hidden states path used by chunked OPD matches identically.
    with torch.no_grad():
        ref_h = t_nocache._teacher_hidden_states(model, prefix_ids, prefix_mask, comp_ids, comp_mask, dense=False)
        cached_h = t_cache._teacher_hidden_states(model, prefix_ids, prefix_mask, comp_ids, comp_mask, dense=False)
    torch.testing.assert_close(cached_h * valid, ref_h * valid, atol=1e-5, rtol=1e-5)


def test_self_distillation_trainer_common_prefix_cache_matches_logits_and_grads(monkeypatch):
    monkeypatch.setattr(
        DistributedOnlineGRPOTrainer, "_compute_loss", lambda *a, **k: torch.tensor(0.0), raising=False
    )

    def _run_step(chunked: bool, use_cache: bool):
        torch.manual_seed(5)
        model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).train()
        trainer = object.__new__(DistributedSelfDistillationTrainer)
        trainer.model = model
        trainer._reference_model = None
        trainer.sdpg = SDPGArguments(sdpg_beta_base=0.5, sdpg_temperature=1.0)
        trainer.sdpg_loss_fn = reverse_kl_loss
        trainer.reference_kl_coef = 0.0
        trainer.reference_kl_loss_fn = None
        trainer._reference_vocab_width = None
        trainer.confidence_weight_opd = False
        trainer.opd_exclude_eos = False
        trainer.use_chunked_distillation_loss = chunked
        trainer.enable_prefix_cache = use_cache
        trainer.prefix_cache_min_tokens = 4
        trainer._stop_token_ids, trainer._stop_ids_tensor = set(), None
        trainer.state = types.SimpleNamespace(global_step=1, max_steps=5)
        trainer._warned_empty_labels = True
        trainer._vision_reuse_setup, trainer._vision_reuse_active = True, False
        trainer._chunked_loss_modules = None
        trainer.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m)
        trainer.args = types.SimpleNamespace(max_length=64)
        trainer.eval_split_rows = lambda n: n
        trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        trainer.store_batch_metrics = lambda *a, **k: None

        # Shared 6-token prompt prefix across both teacher rows before distinct hints and responses.
        shared = [3, 4, 5, 6, 7, 8]
        s_rows = [shared + [10, 11, 2], shared + [12, 13, 14, 2]]
        t_rows = [shared + [20, 10, 11, 2], shared + [21, 22, 12, 13, 14, 2]]
        width_s = max(len(r) for r in s_rows)
        width_t = max(len(r) for r in t_rows)
        ids = torch.tensor([r + [0] * (width_s - len(r)) for r in s_rows])
        mask = torch.tensor([[1] * len(r) + [0] * (width_s - len(r)) for r in s_rows])
        labels = torch.tensor(
            [[-100] * (len(shared)) + r[len(shared) :] + [-100] * (width_s - len(r)) for r in s_rows]
        )
        t_ids = torch.tensor([r + [0] * (width_t - len(r)) for r in t_rows])
        t_mask = torch.tensor([[1] * len(r) + [0] * (width_t - len(r)) for r in t_rows])
        t_labels = torch.tensor(
            [
                [LABEL_IGNORE_INDEX] * (len(r) - (len(s_rows[i]) - len(shared)))
                + r[-(len(s_rows[i]) - len(shared)) :]
                + [LABEL_IGNORE_INDEX] * (width_t - len(r))
                for i, r in enumerate(t_rows)
            ]
        )
        batch = {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": labels,
            "teacher_input_ids": t_ids,
            "teacher_attention_mask": t_mask,
            "teacher_labels": t_labels,
        }
        loss = trainer.compute_loss(model, batch)
        loss.backward()
        return loss.detach(), {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    for chunked in (False, True):
        loss_off, grads_off = _run_step(chunked, use_cache=False)
        loss_on, grads_on = _run_step(chunked, use_cache=True)
        torch.testing.assert_close(loss_on, loss_off, atol=1e-5, rtol=1e-5)
        for name in grads_off:
            torch.testing.assert_close(grads_on[name], grads_off[name], atol=1e-5, rtol=1e-4, msg=f"{chunked}:{name}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
