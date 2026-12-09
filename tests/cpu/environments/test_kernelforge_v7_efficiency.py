#!/usr/bin/env python
"""CPU tests for the §II.1 1A-1E RL efficiency stack: teacher prefix-cache spike guard,
row-compaction + periodic host sync + bit-exact LoRA rollout merge, THM-G1 + ShortConv + ref cache,
parallel-compile serialized-timing verifier + persistent baseline cache, and rollout economics."""

from __future__ import annotations

import threading
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

import datasets
import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopShortConvolution
from trl import SFTConfig

import halo.kernels.short_conv as short_conv_mod
from halo.configs.distillation import SDPGArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.tasks.kernelforge.environment import (
    KernelForgeEnvironment,
    PrescriberCoderCollector,
    should_skip_turn1_for_turn0_outcomes,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    PersistentBaselineCache,
    make_persistent_baseline_key,
    run_parallel_compile_serialized_timing,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.families.inkling2 import _SHORT_CONV_WLAG_CACHE_ATTR, _static_conv_w_lag, apply_inkling2_patches
from halo.models.families.inkling2_selective_gc import (
    GIB,
    MemorySnapshotReader,
    SelectiveCheckpointingController,
    select_uncheckpointed_suffix,
)
from halo.trainers.distillation.divergences import reverse_kl_loss
from halo.trainers.distillation.prefix_cache import model_supports_prefix_kv_cache
from halo.trainers.distillation.self_distillation import DistributedSelfDistillationTrainer
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from scripts.environments.inference.local_hf_generator import LocalInklingGenerator, merged_lora_for_rollout
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    VerifiedReplayBuffer,
    _KernelForgeSelfDistillCollator,
    _KernelForgeSelfDistillTrainer,
    assemble_round_training_rows,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    parse_args as bakeoff_parse_args,
)
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# ---------------------------------------------------------------------------
# 1A: No Inkling2Loop prefix-cache eager fallback + teacher-before-student
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunked", [True, False], ids=["chunked", "full_logits"])
def test_1a_inkling2_loop_skips_prefix_cache_and_runs_teacher_before_student(
    monkeypatch: pytest.MonkeyPatch, chunked: bool
) -> None:
    apply_inkling2_patches()
    monkeypatch.setattr(
        DistributedOnlineGRPOTrainer, "_compute_loss", lambda *a, **k: torch.tensor(0.0), raising=False
    )

    torch.manual_seed(7)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    qwen = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).eval()

    # Relative-flex Inkling2Loop must refuse prefix KV caching; standard Qwen3 eager remains eligible.
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    assert not model_supports_prefix_kv_cache(model)
    assert model_supports_prefix_kv_cache(qwen)
    # Run forward on CPU using eager kernels while still verifying self-distillation blocks prefix splitting.
    model.config._attn_implementation = "eager"

    events: list[tuple[bool, tuple[int, int], bool]] = []
    hook = model.model.register_forward_pre_hook(
        lambda _m, _a, kw: events.append(
            (torch.is_grad_enabled(), tuple(kw["input_ids"].shape), bool(kw.get("use_cache", False)))
        ),
        with_kwargs=True,
    )

    def _make_trainer(enable_cache: bool) -> DistributedSelfDistillationTrainer:
        t = object.__new__(DistributedSelfDistillationTrainer)
        t.model = model
        t._reference_model = None
        t.sdpg = SDPGArguments(sdpg_beta_base=0.5, sdpg_temperature=1.0)
        t.sdpg_loss_fn = reverse_kl_loss
        t.reference_kl_coef = 0.0
        t.reference_kl_loss_fn = None
        t._reference_vocab_width = None
        t.confidence_weight_opd = False
        t.opd_exclude_eos = False
        t.use_chunked_distillation_loss = chunked
        t.enable_prefix_cache = enable_cache
        t.prefix_cache_min_tokens = 4
        t._stop_token_ids, t._stop_ids_tensor = set(), None
        t.state = types.SimpleNamespace(global_step=1, max_steps=5)
        t._warned_empty_labels = True
        t._vision_reuse_setup, t._vision_reuse_active = True, False
        t._chunked_loss_modules = None
        t.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m)
        t.args = types.SimpleNamespace(max_length=64)
        t.eval_split_rows = lambda n: n
        t._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        t.store_batch_metrics = lambda *a, **k: None
        return t

    vocab = model.config.get_text_config().vocab_size
    shared = [3, 4, 5, 6, 7, 8]
    s_rows = [shared + [10 % vocab, 11 % vocab, 2], shared + [12 % vocab, 13 % vocab, 14 % vocab, 2]]
    t_rows = [
        shared + [15 % vocab, 10 % vocab, 11 % vocab, 2],
        shared + [16 % vocab, 17 % vocab, 12 % vocab, 13 % vocab, 14 % vocab, 2],
    ]
    w_s = max(len(r) for r in s_rows)
    w_t = max(len(r) for r in t_rows)
    batch = {
        "input_ids": torch.tensor([r + [0] * (w_s - len(r)) for r in s_rows]),
        "attention_mask": torch.tensor([[1] * len(r) + [0] * (w_s - len(r)) for r in s_rows]),
        "labels": torch.tensor(
            [
                [LABEL_IGNORE_INDEX] * len(shared) + r[len(shared) :] + [LABEL_IGNORE_INDEX] * (w_s - len(r))
                for r in s_rows
            ]
        ),
        "teacher_input_ids": torch.tensor([r + [0] * (w_t - len(r)) for r in t_rows]),
        "teacher_attention_mask": torch.tensor([[1] * len(r) + [0] * (w_t - len(r)) for r in t_rows]),
        "teacher_labels": torch.tensor(
            [
                [LABEL_IGNORE_INDEX] * (len(r) - (len(s_rows[i]) - len(shared)))
                + r[-(len(s_rows[i]) - len(shared)) :]
                + [LABEL_IGNORE_INDEX] * (w_t - len(r))
                for i, r in enumerate(t_rows)
            ]
        ),
    }

    try:
        trainer_on = _make_trainer(enable_cache=True)
        model.zero_grad(set_to_none=True)
        loss_on = trainer_on.compute_loss(model, dict(batch))
        loss_on.backward()
        grads_on = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    finally:
        hook.remove()

    # Exactly 2 full-sequence passes: detached teacher FIRST (no use_cache split!), then student with grad.
    assert len(events) == 2
    assert events[0] == (False, (2, w_t), False), f"Expected detached full teacher first, got {events}"
    assert events[1] == (True, (2, w_s), False), f"Expected student second, got {events}"

    trainer_off = _make_trainer(enable_cache=False)
    model.zero_grad(set_to_none=True)
    loss_off = trainer_off.compute_loss(model, dict(batch))
    loss_off.backward()
    torch.testing.assert_close(loss_on.detach(), loss_off.detach(), atol=1e-6, rtol=1e-6)
    for name, grad in grads_on.items():
        torch.testing.assert_close(grad, dict(model.named_parameters())[name].grad, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 1B: Compaction on overflow, periodic stop-check parity, bit-exact LoRA merge
# ---------------------------------------------------------------------------


def test_1b_compaction_triggers_on_static_compile_overflow_and_periodic_stop_parity() -> None:
    torch.manual_seed(13)
    vocab = 32
    eos_id = 2
    ct_id = 29
    end_msg_id = 30
    msg_model_id = 31

    class _ScriptedCausalModel(nn.Module):
        """Deterministic tiny causal LM whose next token depends solely on step & row signature."""

        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))
            self.config = types.SimpleNamespace(use_cache=True, vocab_size=vocab)
            # Row 0 finishes at step 2; row 1 finishes at step 9; row 2 hits think cap then finishes at step 12.
            self.scripts = {
                5: [10, 11, eos_id, 12, 13, 14, 15, 16, 17, 18, 19, 20, eos_id],
                6: [10, 11, 12, 13, 14, 15, 16, 17, 18, eos_id, 19, 20, eos_id],
                7: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, eos_id],
            }

        def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
            return {"input_ids": input_ids, **kwargs}

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            use_cache: bool = True,
            logits_to_keep: int | None = None,
        ):
            bsz, seq = input_ids.shape
            if past_key_values is None:
                row_sigs = input_ids[:, -1].clone()
                step_idx = 0
                kv = ((row_sigs.unsqueeze(-1).float(), torch.zeros(bsz, 1, dtype=torch.float32)),)
            else:
                row_sigs = past_key_values[0][0][:, 0].long()
                step_idx = int(past_key_values[0][1].size(1))
                kv = ((past_key_values[0][0], torch.zeros(bsz, step_idx + 1, dtype=torch.float32)),)
            logits = torch.full((bsz, 1, vocab), -10.0)
            for i in range(bsz):
                sig = int(row_sigs[i].item())
                seq_plan = self.scripts.get(sig, [eos_id])
                tok = seq_plan[min(step_idx, len(seq_plan) - 1)]
                logits[i, 0, tok] = 10.0
            return types.SimpleNamespace(logits=logits, past_key_values=kv)

    class _MiniTok:
        eos_token_id = eos_id
        pad_token_id = 0
        padding_side = "left"
        chat_template = None

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return {
                "<|content_text|>": [ct_id],
                "<|end_message|>": [end_msg_id],
                "<|message_model|>": [msg_model_id],
            }.get(text, [10])

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=8192):
            rows = []
            for t in texts:
                sig = 5 if "R0" in t else (6 if "R1" in t else 7)
                rows.append([9, 9, 9, 9, 9, 9, 9, 9, 9, sig])
            ids = torch.tensor(rows, dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(self, ids, skip_special_tokens=False) -> str:
            toks = ids.tolist() if hasattr(ids, "tolist") else list(ids)
            specials = {
                ct_id: "<|content_text|>",
                end_msg_id: "<|end_message|>",
                msg_model_id: "<|message_model|>",
                eos_id: "<|eos|>",
            }
            return " ".join(specials.get(int(t), f"t{int(t)}") for t in toks)

    model = _ScriptedCausalModel()
    tok = _MiniTok()

    # Prompt width 10 + max_new 14 = 24 > max_cache_len 16 -> overflows StaticCache!
    # Bug fix: compile_decode_mode is set, yet overflow MUST STILL enter _generate_with_row_compaction.
    compact_calls: list[int] = []

    def _run_gen(interval: int) -> tuple[list[str], dict[tuple[str, str], Any]]:
        gen = LocalInklingGenerator(
            model,
            tok,
            batch_size=3,
            temperature=0.0,
            max_tokens_override=14,
            compile_decode_mode="default",
            max_cache_len=16,
            compact_finished=True,
            stop_check_interval=interval,
            training_think_cap=True,
            coder_think_cap=4,
            coder_code_cap=10,
        )
        orig = gen._generate_with_row_compaction

        def _spy(**kw):
            compact_calls.append(interval)
            return orig(**kw)

        gen._generate_with_row_compaction = _spy  # type: ignore[method-assign]
        outs = gen(["R0 prompt", "R1 prompt", "R2 prompt"])
        return outs, dict(gen.raw_history)

    outs_1, hist_1 = _run_gen(1)
    outs_8, hist_8 = _run_gen(8)

    assert compact_calls == [1, 8], "Overflowing StaticCache must still invoke row-compacting eager decode"
    assert outs_8 == outs_1
    assert hist_8 == hist_1


def test_1b_merged_lora_for_rollout_bit_exact_restore_zero_bf16_drift() -> None:
    torch.manual_seed(17)
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    base = LlamaForCausalLM(cfg).to(torch.bfloat16)
    peft_model = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=16, target_modules=["q_proj", "v_proj"]),
    ).to(torch.bfloat16)
    # Use large lora_B weights so naive bf16 merge+unmerge causes measurable rounding drift.
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "lora_B" in name:
                p.normal_(mean=0.0, std=2.5)

    orig_weights = {
        name: p.detach().clone() for name, p in peft_model.named_parameters() if "base_layer.weight" in name
    }
    assert orig_weights

    x = torch.randint(0, 32, (2, 6))
    with torch.no_grad():
        unmerged_logits = peft_model(input_ids=x).logits.clone()

    for _ in range(10):
        with merged_lora_for_rollout(peft_model):
            # Inside context: adapters are merged onto base weights and logits match unmerged forward.
            merged_flags = [bool(getattr(m, "merged", False)) for m in peft_model.modules() if hasattr(m, "merge")]
            assert merged_flags and all(merged_flags)
            with torch.no_grad():
                merged_logits = peft_model(input_ids=x).logits
            torch.testing.assert_close(merged_logits, unmerged_logits, atol=5e-2, rtol=5e-2)

        # Outside context: bit-exact base weight restoration (zero bf16 W + BA - BA drift!).
        merged_flags_after = [bool(getattr(m, "merged", False)) for m in peft_model.modules() if hasattr(m, "merge")]
        assert merged_flags_after and not any(merged_flags_after)
        for name, p in peft_model.named_parameters():
            if name in orig_weights:
                assert torch.equal(p.detach(), orig_weights[name]), f"bf16 drift detected in {name}"

    # Verify exception safety restores bit-exact weights too.
    with pytest.raises(RuntimeError, match="boom"), merged_lora_for_rollout(peft_model):
        raise RuntimeError("boom")
    for name, p in peft_model.named_parameters():
        if name in orig_weights:
            assert torch.equal(p.detach(), orig_weights[name])


# ---------------------------------------------------------------------------
# 1C: THM-G1 selective GC + w_lag cache + 1-pass frozen ShortConv + ref cache
# ---------------------------------------------------------------------------


def test_1c_thm_g1_selective_gc_wlag_cache_and_short_conv_frozen_bwd(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. THM-G1 suffix planner + Step-1 peak preservation across on_step_begin peak reset.
    plan = select_uncheckpointed_suffix(
        [int(0.8 * GIB)] * 48,
        forward_head_peak=int(64 * GIB),
        step1_peak=int(68 * GIB),
        step1_reserved=int(72 * GIB),
        total_bytes=int(141 * GIB),
        free_bytes=int(69 * GIB),
        current_reserved=int(72 * GIB),
        opt_state_reserve=int(0.2 * GIB),
    )
    assert plan.uncheckpointed_calls >= 30
    assert plan.predicted_peak_bytes <= plan.alloc_budget_bytes

    peak_box = {"peak": int(70 * GIB), "reserved": int(75 * GIB)}
    reader = MemorySnapshotReader(
        allocated=lambda _d: int(52 * GIB),
        max_allocated=lambda _d: peak_box["peak"],
        reserved=lambda _d: peak_box["reserved"],
        max_reserved=lambda _d: peak_box["reserved"],
        reset_peak=lambda _d: peak_box.update(peak=int(52 * GIB)),
        mem_get_info=lambda _d: (int(66 * GIB), int(141 * GIB)),
        memory_fraction=lambda _d: 1.0,
    )
    ctrl = SelectiveCheckpointingController(reader=reader)
    ctrl._probe_max_alloc = int(70 * GIB)
    ctrl._probe_max_reserved = int(75 * GIB)
    ctrl._probe_expected_calls = 4
    ctrl._probe_saved = {i: int(0.5 * GIB) for i in range(4)}
    ctrl._probe_tokens = 1024
    ctrl._probe_start_alloc = int(52 * GIB)
    ctrl.is_probing = True
    # Simulate Trainer on_step_begin() resetting max_memory_allocated before Step 2 starts.
    peak_box["peak"] = int(52 * GIB)
    ctrl._finalize_probe(torch.device("cpu"))
    assert ctrl.plan is not None
    assert ctrl.plan.step1_peak_bytes >= int(70 * GIB)

    # 2. _static_conv_w_lag caches frozen weight and invalidates on mutation / requires_grad.
    cfg = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    conv_mod = Inkling2LoopShortConvolution(cfg.hidden_size, conv_kernel_size=4, layer_idx=0, conv_idx=0)
    conv_mod.conv1d.weight.requires_grad_(False)
    w1 = _static_conv_w_lag(conv_mod, conv_mod.conv1d.weight)
    w2 = _static_conv_w_lag(conv_mod, conv_mod.conv1d.weight)
    assert w1 is w2
    assert torch.equal(w1, conv_mod.conv1d.weight.squeeze(1).flip(-1).t().contiguous())
    with torch.no_grad():
        conv_mod.conv1d.weight.add_(0.25)
    w3 = _static_conv_w_lag(conv_mod, conv_mod.conv1d.weight)
    assert w3 is not w1
    conv_mod.conv1d.weight.requires_grad_(True)
    w_train = _static_conv_w_lag(conv_mod, conv_mod.conv1d.weight)
    assert not hasattr(conv_mod, _SHORT_CONV_WLAG_CACHE_ATTR)
    assert w_train.requires_grad

    # 3. 1-pass frozen ShortConv backward skips x save and _short_conv_bwd_dv_kernel.
    launches: list[tuple[str, dict[str, Any]]] = []
    saved_x_flags: list[bool] = []

    class _FakeKernel:
        def __init__(self, name: str) -> None:
            self.name = name

        def __getitem__(self, _grid):
            def _launch(*_args, **kwargs):
                launches.append((self.name, kwargs))

            return _launch

    monkeypatch.setattr(short_conv_mod, "_short_conv_fwd_kernel", _FakeKernel("fwd"))
    monkeypatch.setattr(short_conv_mod, "_short_conv_bwd_dv_kernel", _FakeKernel("bwd_dv"))
    monkeypatch.setattr(short_conv_mod, "_short_conv_bwd_dx_kernel", _FakeKernel("bwd_dx"))
    orig_bwd = short_conv_mod._TritonShortConvFn.backward

    def _spy_bwd(ctx, grad_y):
        saved_x_flags.append(ctx.saved_tensors[0] is not None)
        return orig_bwd(ctx, grad_y)

    monkeypatch.setattr(short_conv_mod._TritonShortConvFn, "backward", staticmethod(_spy_bwd))

    x = torch.randn(2, 16, 32, requires_grad=True)
    w_frozen = torch.randn(4, 32, requires_grad=False)
    y = short_conv_mod.triton_short_conv(x, w_static=w_frozen, kernel_size=4, residual_add=True, out_scale=0.5)
    y.sum().backward()
    assert saved_x_flags == [False], "Frozen ShortConv must not save input x for backward"
    kernel_names = [n for n, _ in launches]
    assert kernel_names == ["fwd", "bwd_dx"], f"Expected 1-pass bwd_dx only, got {kernel_names}"
    assert launches[-1][1]["HAS_OUT_SCALE"] is True


def test_1c_ref_rows_cross_epoch_cache_and_zero_redundant_chunked_ref_ce(tmp_path: Path) -> None:
    torch.manual_seed(29)
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    peft_model = get_peft_model(
        LlamaForCausalLM(cfg),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]),
    )
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.25)

    class _TinyTok(PreTrainedTokenizer):
        def __init__(self) -> None:
            super().__init__(eos_token="<eos>", pad_token="<pad>", padding_side="right")

        @property
        def vocab_size(self) -> int:
            return 32

        def get_vocab(self) -> dict[str, int]:
            return {"<pad>": 0, "<unk>": 1, "<eos>": 2}

        def _tokenize(self, text: str, **kwargs: Any) -> list[str]:
            return text.split()

        def _convert_token_to_id(self, token: str) -> int:
            return self.get_vocab().get(token, 1)

        def _convert_id_to_token(self, index: int) -> str:
            return {0: "<pad>", 1: "<unk>", 2: "<eos>"}.get(index, f"t{index}")

        def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None):
            return ()

    tok = _TinyTok()
    collator_stub = _KernelForgeSelfDistillCollator.__new__(_KernelForgeSelfDistillCollator)
    collator_stub.tokenizer = tok
    collator_stub.hint_template = "{solution}"
    collator_stub.confidence_field = "confidence"
    collator_stub.confidence_power = 1.0
    collator_stub.confidence_normalizer = 1.0

    ex_w = {
        "input_ids": [3, 4, 5, 6, 7, 2],
        "labels": [-100, -100, 5, 6, 7, 2],
        "teacher_input_ids": [8, 9, 3, 4, 5, 6, 7, 2],
        "teacher_labels": [-100, -100, -100, -100, 5, 6, 7, 2],
        "confidence": 1.0,
        "opd_weight": 0.0,
        "sft_weight": 1.0,
        "pair_role": 1,
        "dpo_pair_id": "p0",
    }
    ex_l = {
        "input_ids": [3, 4, 10, 11, 12, 13, 14, 2],
        "labels": [-100, -100, 10, 11, 12, 13, 14, 2],
        "teacher_input_ids": [8, 9, 3, 4, 10, 11, 12, 13, 14, 2],
        "teacher_labels": [-100, -100, -100, -100, 10, 11, 12, 13, 14, 2],
        "confidence": 0.0,
        "opd_weight": 0.0,
        "sft_weight": 0.0,
        "pair_role": -1,
        "dpo_pair_id": "p0",
    }
    batch_ep1 = collator_stub([ex_w, ex_l])
    batch_ep2 = collator_stub([ex_l, ex_w])  # Reversed row order on Epoch 2 still hits per-row cache!

    dummy_ds = datasets.Dataset.from_list([{"input_ids": [3, 4, 5, 6]}])
    p_cfg = ParallelismConfig(
        ep_size=1, tp_size=1, cp_size=1, pp_size=1, expert_tp_size=1, use_grouped_gemm=False, bf16_optimizer=False
    )

    def _build(chunked: bool) -> _KernelForgeSelfDistillTrainer:
        cfg_local = SFTConfig(
            output_dir=str(tmp_path / f"ref_cache_{int(chunked)}"),
            per_device_train_batch_size=2,
            max_steps=1,
            report_to="none",
            use_cpu=True,
            bf16=False,
            gradient_checkpointing=False,
            remove_unused_columns=False,
            dataset_kwargs={"skip_prepare_dataset": True},
        )
        return _KernelForgeSelfDistillTrainer(
            model=peft_model,
            args=cfg_local,
            train_dataset=dummy_ds,
            processing_class=tok,
            peft_config=None,
            data_collator=types.SimpleNamespace(builds_teacher_branch=True),
            parallelism_config=p_cfg,
            moe_balancing="none",
            sdpg_loss="jensen_shannon",
            sdpg_jsd_beta=0.5,
            sdpg_temperature=1.0,
            sdpg_beta_base=0.0,
            reference_kl_coef=0.02,
            reference_kl_loss="unnormalized_kl",
            confidence_weight_opd=True,
            opd_exclude_eos=True,
            use_chunked_distillation_loss=chunked,
            dpo_margin_coef=0.25,
            dpo_beta=2.0,
            dpo_gamma=0.10,
        )

    t_chunked = _build(chunked=True)
    t_full = _build(chunked=False)

    ref_ce_calls = [0]
    orig_ref_ce = _KernelForgeSelfDistillTrainer._chunked_ref_ce

    def _spy_ref_ce(*a, **kw):
        ref_ce_calls[0] += 1
        return orig_ref_ce(*a, **kw)

    t_chunked._chunked_ref_ce = _spy_ref_ce  # type: ignore[method-assign]

    peft_model.train()
    loss_ep1 = t_chunked.compute_loss(peft_model, {k: v.clone() for k, v in batch_ep1.items()})
    assert ref_ce_calls[0] == 0, (
        "Fused ProjectedTarget(returns_cross_entropy=True) must skip redundant _chunked_ref_ce"
    )
    assert t_chunked._ref_forwards_executed == 1
    assert t_chunked._ref_forwards_cached == 0

    loss_full = t_full.compute_loss(peft_model, {k: v.clone() for k, v in batch_ep1.items()})
    torch.testing.assert_close(loss_ep1.detach(), loss_full.detach(), atol=1e-5, rtol=1e-5)

    # Epoch 2 with reversed row order: 100% cache hit, 0 new reference backbone forwards, exact parity!
    loss_ep2 = t_chunked.compute_loss(peft_model, {k: v.clone() for k, v in batch_ep2.items()})
    assert t_chunked._ref_forwards_executed == 1
    assert t_chunked._ref_forwards_cached == 1
    loss_full_ep2 = t_full.compute_loss(peft_model, {k: v.clone() for k, v in batch_ep2.items()})
    torch.testing.assert_close(loss_ep2.detach(), loss_full_ep2.detach(), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 1D: Persistent baseline cache + parallel compile with GPU timing lock
# ---------------------------------------------------------------------------


def test_1d_persistent_baseline_cache_hit_miss_and_key_isolation(tmp_path: Path) -> None:
    cache_file = tmp_path / "baselines.json"
    cache = PersistentBaselineCache(cache_file)
    ref_a = "class Model:\n    pass\n"
    ref_b = "class Model:\n    x = 1\n"

    k_a_sm90_bf16 = make_persistent_baseline_key(
        reference_code=ref_a, target_arch="SM90", dtype="bf16", allow_tf32=True
    )
    k_a_sm90_fp32 = make_persistent_baseline_key(
        reference_code=ref_a, target_arch="SM90", dtype="fp32", allow_tf32=True
    )
    k_a_sm90_notf32 = make_persistent_baseline_key(
        reference_code=ref_a, target_arch="SM90", dtype="bf16", allow_tf32=False
    )
    k_a_sm100_bf16 = make_persistent_baseline_key(
        reference_code=ref_a, target_arch="SM100", dtype="bf16", allow_tf32=True
    )
    k_b_sm90_bf16 = make_persistent_baseline_key(
        reference_code=ref_b, target_arch="SM90", dtype="bf16", allow_tf32=True
    )
    assert len({k_a_sm90_bf16, k_a_sm90_fp32, k_a_sm90_notf32, k_a_sm100_bf16, k_b_sm90_bf16}) == 5

    assert cache.get(k_a_sm90_bf16) is None
    assert cache.misses == 1 and cache.hits == 0

    entry = {
        "eager_timing": {"median_ms": 1.25, "iqr_ms": 0.02},
        "compile_timing": {"median_ms": 0.42, "iqr_ms": 0.01, "mode": "max-autotune-no-cudagraphs"},
    }
    cache.put(k_a_sm90_bf16, entry)
    assert cache_file.is_file()

    # Reload in a brand new instance simulating a subsequent round / process.
    reloaded = PersistentBaselineCache(cache_file)
    hit = reloaded.get(k_a_sm90_bf16)
    assert hit is not None
    assert hit["compile_timing"]["median_ms"] == pytest.approx(0.42)
    assert hit["eager_timing"]["median_ms"] == pytest.approx(1.25)
    assert reloaded.hits == 1 and reloaded.misses == 0

    # Directory path mode creates <dir>/baseline_cache.json cleanly.
    dir_cache = PersistentBaselineCache(tmp_path / "dir_store")
    dir_cache.put(k_b_sm90_bf16, 0.77)
    assert (tmp_path / "dir_store" / "baseline_cache.json").is_file()


def test_1d_parallel_compile_with_strictly_serialized_gpu_timing_lock() -> None:
    lock_stats = threading.Lock()
    state = {"cur_compile": 0, "max_compile": 0, "cur_time": 0, "max_time": 0}
    barrier = threading.Barrier(4, timeout=5.0)

    def _compile_fn(item: int) -> int:
        with lock_stats:
            state["cur_compile"] += 1
            state["max_compile"] = max(state["max_compile"], state["cur_compile"])
        # Barrier proves all 4 compile workers execute concurrently!
        barrier.wait()
        time.sleep(0.02)
        with lock_stats:
            state["cur_compile"] -= 1
        return item * 10

    def _time_fn(item: int, compiled: int) -> tuple[int, int]:
        with lock_stats:
            state["cur_time"] += 1
            state["max_time"] = max(state["max_time"], state["cur_time"])
        time.sleep(0.015)
        with lock_stats:
            state["cur_time"] -= 1
        return (item, compiled)

    results = run_parallel_compile_serialized_timing([0, 1, 2, 3], _compile_fn, _time_fn, max_workers=4)
    assert results == [(0, 0), (1, 10), (2, 20), (3, 30)]
    assert state["max_compile"] == 4, "Compile stage must run concurrently across workers"
    assert state["max_time"] == 1, "GPU L2-flushed timing stage must be strictly mutually exclusive"

    # Also verify KernelForgeEnvironment.verify_batch_for_specs runs concurrently and preserves order.
    env_state = {"cur": 0, "max": 0}
    env_barrier = threading.Barrier(2, timeout=5.0)

    def _mock_verifier(req: dict[str, Any]) -> dict[str, Any]:
        with lock_stats:
            env_state["cur"] += 1
            env_state["max"] = max(env_state["max"], env_state["cur"])
        env_barrier.wait()
        with lock_stats:
            env_state["cur"] -= 1
        return {"ast_passed": True, "correctness_passed": True, "seed": req["seed"]}

    env = KernelForgeEnvironment(target_arch="SM90", verifier_compile_workers=2, verifier_fn=_mock_verifier)
    valid_code = (
        "import torch\nimport triton\nimport triton.language as tl\n\n"
        "@triton.jit\ndef k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):\n"
        "    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
        "    m = idx < n\n    tl.store(y_ptr + idx, tl.load(x_ptr + idx, mask=m), mask=m)\n\n"
        "class ModelNew(torch.nn.Module):\n    def forward(self, x):\n"
        "        y = torch.empty_like(x)\n        k[(1,)](x, y, x.numel(), BLOCK=64)\n        return y\n"
    )
    specs = [
        {"reference_code": "class Model: pass", "target_arch": "SM90", "seed": i, "min_bytes_moved": 16, "flops": 16}
        for i in (11, 22)
    ]
    batch_res = env.verify_batch_for_specs([(s, valid_code) for s in specs])
    assert [r["seed"] for r in batch_res] == [11, 22]
    assert env_state["max"] == 2


# ---------------------------------------------------------------------------
# 1E: Rollout economics defaults (keep_frac=1.0 + conditional Turn-1 skip)
# ---------------------------------------------------------------------------


def test_1e_keep_frac_default_1_0_and_conditional_turn1_fast_skip() -> None:
    args = bakeoff_parse_args(["--train_dataset", "train.jsonl", "--num_plans", "3", "--output_dir", "out"])
    assert args.energy_is_keep_frac == pytest.approx(1.0)
    assert args.turn1_skip_fast_threshold == pytest.approx(1.30)
    assert args.max_cache_len == 7168
    assert args.verifier_compile_workers == 4

    # Default assemble_round_training_rows keeps 100% of winning on-policy rows (bypassed=True).
    rows = [
        {"problem_id": f"p{i}", "role": "coder", "advantage": float(i + 1), "confidence": 1.0, "pair_role": 0}
        for i in range(24)
    ]
    cand_rows, _, eis_stats, _ = assemble_round_training_rows(rows, VerifiedReplayBuffer())
    assert len(cand_rows) == 24
    assert eis_stats["bypassed"] is True

    # Conditional Turn-1 skip on 3 problems:
    # - p_fast_clean: corr_ok=True, spills=0, speedup=1.45 >= 1.30 -> SKIPS Turn-1!
    # - p_fast_spills: corr_ok=True, spills=2, speedup=1.50 >= 1.30 -> RUNS Turn-1 (non-zero spills)!
    # - p_slow_clean: corr_ok=True, spills=0, speedup=1.15 < 1.30 -> RUNS Turn-1 (below threshold)!
    valid_kernel = (
        "import torch\nimport triton\nimport triton.language as tl\n\n"
        "@triton.jit\ndef k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):\n"
        "    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
        "    m = idx < n\n    tl.store(y_ptr + idx, tl.load(x_ptr + idx, mask=m), mask=m)\n\n"
        "class ModelNew(torch.nn.Module):\n    def forward(self, x):\n"
        "        y = torch.empty_like(x)\n        k[(1,)](x, y, x.numel(), BLOCK=64)\n        return y\n"
    )
    problems = [
        {
            "problem_id": pid,
            "family": "fused_eltwise",
            "bottleneck_class": "memory_bound_fusion",
            "target_arch": "SM90",
            "reference_code": f"# {pid}\nclass Model:\n    pass\n",
            "min_bytes_moved": 1024,
            "flops": 1024,
            "seed": idx,
        }
        for idx, pid in enumerate(["p_fast_clean", "p_fast_spills", "p_slow_clean"])
    ]

    def _verifier(req: dict[str, Any]) -> dict[str, Any]:
        ref = req["reference_code"]
        if "p_fast_clean" in ref:
            cand_ms, spills = 1.0 / 1.45, 0
        elif "p_fast_spills" in ref:
            cand_ms, spills = 1.0 / 1.50, 2
        else:
            cand_ms, spills = 1.0 / 1.15, 0
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "crashed": False,
            "candidate_timing": {"median_ms": cand_ms, "iqr_ms": 0.01},
            "compile_timing": {"median_ms": 1.0, "iqr_ms": 0.01},
            "eager_timing": {"median_ms": 1.2, "iqr_ms": 0.01},
            "kernels_metadata": [{"n_spills": spills, "ptx": {"vec4_load_ratio": 0.9}}],
            "privileged_feedback": "<privileged_compiler_feedback>ok</privileged_compiler_feedback>",
        }

    env = KernelForgeEnvironment(target_arch="SM90", verifier_fn=_verifier)
    coder_prompt_batches: list[list[str]] = []

    def _coder_gen(prompts: list[str]) -> list[str]:
        coder_prompt_batches.append(list(prompts))
        return [f"```python\n{valid_kernel}\n```" for _ in prompts]

    collector = PrescriberCoderCollector(
        env,
        num_plans=0,
        coders_per_slot=2,
        include_null_plan=True,
        enable_turn1=True,
        turn1_branches=1,
        turn1_coders_per_parent=2,
        turn1_skip_fast_threshold=1.30,
    )
    batches = collector.collect_batch(problems, prescriber_generate_fn=None, coder_generate_fn=_coder_gen)
    assert len(batches) == 3
    by_pid = {b.problem_id: b for b in batches}

    # p_fast_clean skipped Turn-1 completely (only 2 Turn-0 coders, 0 Turn-1 coders).
    assert by_pid["p_fast_clean"].metrics["turn1_skipped_fast"] == 1.0
    assert [c.turn for c in by_pid["p_fast_clean"].coders] == [0, 0]
    assert not should_skip_turn1_for_turn0_outcomes(by_pid["p_fast_clean"].coders, 0.0)

    # p_fast_spills and p_slow_clean both ran Turn-1 (2 Turn-0 + 2 Turn-1 coders each).
    assert by_pid["p_fast_spills"].metrics["turn1_skipped_fast"] == 0.0
    assert sorted(c.turn for c in by_pid["p_fast_spills"].coders) == [0, 0, 1, 1]
    assert by_pid["p_slow_clean"].metrics["turn1_skipped_fast"] == 0.0
    assert sorted(c.turn for c in by_pid["p_slow_clean"].coders) == [0, 0, 1, 1]

    # Turn-1 prompt batch contained ONLY the 2 non-skipped problems (4 prompts, not 6 -> 33% savings).
    assert len(coder_prompt_batches) == 2
    assert len(coder_prompt_batches[0]) == 6
    assert len(coder_prompt_batches[1]) == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
