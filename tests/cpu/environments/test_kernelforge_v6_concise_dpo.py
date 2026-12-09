#!/usr/bin/env python
"""CPU verification tests for KernelForge V6 Concise-Kernel Zero-Extra-Forward DPO & On-Policy Conciseness Upgrade:
1. CLI defaults & flags (--concise_dpo/--no-concise_dpo, --concise_rc_bonus, --replay_max_reasoning_chars).
2. Priority-1 truncated AST-fail loser pairing + Priority-2 verbose loser pairing + winner selection rules
   + speedup/spill exclusivity + atomic preservation through Energy-IS & problem-grouped ordering.
3. Zero-extra-forward Reference-Anchored DPO gradient direction pushing student log-prob toward concise winner
   over truncated/verbose loser (both chunked and full-logits paths).
4. Conciseness confidence multiplier (<=680 natural EOS 1.20x bonus vs >1200 0.75x penalty).
5. Strict on-policy replay reasoning cap (VerifiedReplayBuffer(max_reasoning_chars=850)).
"""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import datasets
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizer
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.tasks.kernelforge.environment import (
    CODER_LOSS_WEIGHT,
    CoderOutcome,
    PrescriberCoderRolloutBatch,
)
from scripts.environments.preparation.build_v4_cold_start import build_cold_start_rows
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    _MAX_DPO_LOSER_COMPLETION_CHARS,
    VerifiedReplayBuffer,
    _coder_conciseness_multiplier,
    _KernelForgeSelfDistillCollator,
    _KernelForgeSelfDistillTrainer,
    _resolve_effective_role_max_tokens,
    assemble_round_training_rows,
    batches_to_self_distill_rows,
    order_rows_problem_grouped,
    role_stratified_energy_is_subsample,
    seed_resume_replay_and_used_ids,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import parse_args as bakeoff_parse_args

CLEAN_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m, other=0.0) * 2.0, mask=m)

class ModelNew(nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        _k[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), BLOCK=1024)
        return y
"""

EOS_RAW_TMPL = "<|content_thinking|>{r}<|end_message|><|content_text|>{c}<|content_model_end_sampling|>"
NO_EOS_RAW_TMPL = "<|content_thinking|>{r}<|end_message|><|content_text|>{c}"


class _TinyTok(PreTrainedTokenizer):
    def __init__(self) -> None:
        super().__init__(eos_token="<eos>", pad_token="<pad>", padding_side="right")

    @property
    def vocab_size(self) -> int:
        return 32

    def get_vocab(self) -> dict[str, int]:
        return {"<pad>": 0, "<unk>": 1, "<eos>": 2}

    def _tokenize(self, text: str, **kwargs) -> list[str]:
        return text.split()

    def _convert_token_to_id(self, token: str) -> int:
        return self.get_vocab().get(token, 1)

    def _convert_id_to_token(self, index: int) -> str:
        return {0: "<pad>", 1: "<unk>", 2: "<eos>"}.get(index, f"t{index}")

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None):
        return ()


def _build_tiny_peft_llama(seed: int = 0) -> Any:
    torch.manual_seed(seed)
    base_lm = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
    )
    peft_model = get_peft_model(
        base_lm,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM"),
    )
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.25)
    return peft_model


def _make_coder(
    *,
    coder_id: str,
    slot_id: str = "plan_0",
    turn: int = 0,
    reward: float = 1.6,
    advantage: float = 0.8,
    sdpg_gate: int = 1,
    ast_passed: bool = True,
    correctness_passed: bool = True,
    speedup_vs_compile: float = 1.15,
    n_spills: int = 0,
    code: str = CLEAN_KERNEL,
    completion: str | None = None,
    student_prompt: str | None = None,
    verification_extra: dict[str, Any] | None = None,
) -> CoderOutcome:
    kms = [{"kernel_name": "_k", "n_spills": int(n_spills)}] if ast_passed else []
    ver: dict[str, Any] = {
        "ast_passed": ast_passed,
        "correctness_passed": correctness_passed,
        "kernels_metadata": kms,
    }
    if verification_extra:
        ver.update(verification_extra)
    comp = f"```python\n{code}\n```" if completion is None else completion
    prompt = f"PREFIX\n[ROLE: CODER]\n[TURN: {turn}]\nslot={slot_id}" if student_prompt is None else student_prompt
    return CoderOutcome(
        coder_id=coder_id,
        slot_id=slot_id,
        turn=turn,
        layout_family="persistent_rowsweep",
        norm_group=("dag_dynamic_shortconv_gated_fuse_s1", "coder", turn),
        loss_weight=CODER_LOSS_WEIGHT,
        student_prompt=prompt,
        teacher_prompt="PREFIX\n<privileged_compiler_feedback>ok</privileged_compiler_feedback>\n[ROLE: CODER]",
        completion=comp,
        code=code if ast_passed else "",
        reward=reward,
        advantage=advantage,
        sdpg_gate=sdpg_gate,
        is_null_plan=(slot_id == "NULL_PLAN"),
        verification=ver,
        reward_breakdown={
            "speedup_vs_compile": float(speedup_vs_compile),
            "fast_1_0": bool(correctness_passed and speedup_vs_compile >= 1.0),
            "fast_1_2": bool(correctness_passed and speedup_vs_compile >= 1.2),
        },
        summary_flags={"n_spills": int(n_spills)},
    )


def _make_batch(problem_id: str, coders: list[CoderOutcome]) -> PrescriberCoderRolloutBatch:
    return PrescriberCoderRolloutBatch(
        problem_id=problem_id,
        shared_prefix=f"PREFIX_{problem_id}",
        mode="prescriber_coder_sdpg",
        null_plan_mean_reward=1.0,
        null_plan_best_reward=1.0,
        compile_baseline_reward=1.2,
        best_turn0_code=coders[0].code if coders else "",
        best_turn0_reward=max((c.reward for c in coders), default=-1.0),
        diag_0="<zygote_diag_60tok>ok</zygote_diag_60tok>",
        turn1_parent_codes=[c.code for c in coders if c.turn == 0][:2],
        turn1_parent_rewards=[c.reward for c in coders if c.turn == 0][:2],
        turn0_swarm_table_xml="<privileged_swarm_table>ok</privileged_swarm_table>",
        turn1_swarm_table_xml=None,
        prescribers=[],
        coders=coders,
        metrics={},
    )


# ---------------------------------------------------------------------------
# 1. CLI Defaults & Flag Parsing
# ---------------------------------------------------------------------------


def test_v6_cli_defaults_and_overrides() -> None:
    """V6 CLI exposes --concise_dpo (default True), --concise_rc_bonus (1.20), and --replay_max_reasoning_chars (850)."""
    args_def = bakeoff_parse_args(["--train_dataset", "t.jsonl", "--num_plans", "3", "--output_dir", "/tmp/o"])
    assert args_def.concise_dpo is True
    assert args_def.concise_rc_bonus == pytest.approx(1.20)
    assert args_def.replay_max_reasoning_chars == 850

    args_custom = bakeoff_parse_args(
        [
            "--train_dataset",
            "t.jsonl",
            "--num_plans",
            "3",
            "--no-concise_dpo",
            "--concise_rc_bonus",
            "1.35",
            "--replay_max_reasoning_chars",
            "700",
            "--output_dir",
            "/tmp/o",
        ]
    )
    assert args_custom.concise_dpo is False
    assert args_custom.concise_rc_bonus == pytest.approx(1.35)
    assert args_custom.replay_max_reasoning_chars == 700


# ---------------------------------------------------------------------------
# 2. Priority-1 Truncated & Priority-2 Verbose Concise-Kernel DPO Pairing
# ---------------------------------------------------------------------------


def test_concise_dpo_priority1_truncated_losers_and_precedence() -> None:
    """Priority-1 pairs concise passing winner against same-prompt truncated AST-fail loser (unclosed fence,
    NO_CODE_BLOCK, or >=900 reasoning), takes precedence over Priority-2, and skips non-truncated short AST bugs."""
    # (A) Unclosed code fence loser + Priority-2 verbose loser on same prompt -> Priority-1 wins!
    c_win = _make_coder(coder_id="w_concise", slot_id="NULL_PLAN", speedup_vs_compile=1.18, n_spills=0)
    c_trunc_fence = _make_coder(
        coder_id="l_trunc_fence",
        slot_id="NULL_PLAN",
        reward=-0.8,
        advantage=-0.9,
        sdpg_gate=0,
        ast_passed=False,
        correctness_passed=False,
        speedup_vs_compile=0.0,
        completion="```python\nimport triton\n@triton.jit\ndef _partial(x_ptr):\n    offs = tl.arange(0, 128",
    )
    c_verbose_pass = _make_coder(
        coder_id="l_verbose",
        slot_id="NULL_PLAN",
        reward=1.3,
        advantage=-0.1,
        sdpg_gate=0,
        ast_passed=True,
        correctness_passed=True,
        speedup_vs_compile=1.12,
        code=CLEAN_KERNEL.replace("BLOCK=1024", "BLOCK=512"),
    )
    raw_hist = {
        (c_win.student_prompt, c_win.completion): (
            "Tile along inner dim with BLOCK=1024 and fp32 accumulators.",
            c_win.completion,
            EOS_RAW_TMPL.format(r="Tile along inner dim", c=c_win.completion),
        ),
        (c_trunc_fence.student_prompt, c_trunc_fence.completion): (
            "Thinking through many options " * 25,
            c_trunc_fence.completion,
            NO_EOS_RAW_TMPL.format(r="Thinking", c=c_trunc_fence.completion),
        ),
        (c_verbose_pass.student_prompt, c_verbose_pass.completion): (
            "R" * 1400,
            c_verbose_pass.completion,
            EOS_RAW_TMPL.format(r="R" * 1400, c=c_verbose_pass.completion),
        ),
    }
    b_p1 = _make_batch("dag_dynamic_shortconv_gated_fuse_s10", [c_win, c_trunc_fence, c_verbose_pass])
    rows, _, stats = batches_to_self_distill_rows(
        [b_p1], raw_hist, num_plans=3, enable_dpo_pairs=True, concise_dpo=True
    )
    assert stats["concise_dpo_pairs_created"] == 1
    assert stats["dpo_pairs_created"] == 1
    w_rows = [r for r in rows if r["pair_role"] == 1]
    l_rows = [r for r in rows if r["pair_role"] == -1]
    assert len(w_rows) == 1 and len(l_rows) == 1
    assert w_rows[0]["dpo_pair_id"] == l_rows[0]["dpo_pair_id"]
    assert w_rows[0]["dpo_pair_type"] == "concise_truncated"
    assert l_rows[0]["id"].endswith("l_trunc_fence_cdpo_l")
    assert l_rows[0]["sft_weight"] == 0.0 and l_rows[0]["opd_weight"] == 0.0 and l_rows[0]["confidence"] == 0.0

    # (B) Pure thinking-truncation loser (content == "", long reasoning in raw_history -> NO_CODE_BLOCK):
    #     must NOT duplicate reasoning into assistant content!
    c_win_b = _make_coder(coder_id="w_b", slot_id="NULL_PLAN", speedup_vs_compile=1.05, n_spills=0)
    long_think = "Analyze memory coalescing and bank conflicts repeatedly. " * 40  # ~2280 chars
    c_think_trunc = _make_coder(
        coder_id="l_think_trunc",
        slot_id="NULL_PLAN",
        reward=-1.0,
        advantage=-1.0,
        sdpg_gate=0,
        ast_passed=False,
        correctness_passed=False,
        speedup_vs_compile=0.0,
        completion=long_think,  # matches LocalInklingGenerator fallback when content == ""
        verification_extra={"error": "NO_CODE_BLOCK"},
    )
    raw_hist_b = {
        (c_win_b.student_prompt, c_win_b.completion): (
            "Direct fused kernel with BLOCK=1024.",
            c_win_b.completion,
            EOS_RAW_TMPL.format(r="Direct", c=c_win_b.completion),
        ),
        (c_think_trunc.student_prompt, c_think_trunc.completion): (
            long_think,
            "",
            f"<|content_thinking|>{long_think}",
        ),
    }
    rows_b, _, stats_b = batches_to_self_distill_rows(
        [_make_batch("dag_fused_rope_qk_norm_scale_s20", [c_win_b, c_think_trunc])],
        raw_hist_b,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_b["concise_dpo_pairs_created"] == 1
    l_row_b = next(r for r in rows_b if r["pair_role"] == -1)
    assert l_row_b["messages"][-1]["reasoning_content"] == long_think
    assert l_row_b["messages"][-1]["content"] == ""  # never duplicated!

    # (C) Short genuine AST syntax bug (closed fence, short reasoning, no NO_CODE_BLOCK) -> NOT paired!
    c_short_bug = _make_coder(
        coder_id="l_short_bug",
        slot_id="NULL_PLAN",
        reward=-0.5,
        advantage=-0.8,
        sdpg_gate=0,
        ast_passed=False,
        correctness_passed=False,
        speedup_vs_compile=0.0,
        completion="```python\ndef broken_syntax(:\n    pass\n```",
    )
    raw_hist_c = {
        (c_win_b.student_prompt, c_win_b.completion): (
            "Short clean reasoning.",
            c_win_b.completion,
            EOS_RAW_TMPL.format(r="Short", c=c_win_b.completion),
        ),
        (c_short_bug.student_prompt, c_short_bug.completion): (
            "Short reasoning.",
            c_short_bug.completion,
            EOS_RAW_TMPL.format(r="Short", c=c_short_bug.completion),
        ),
    }
    _, _, stats_c = batches_to_self_distill_rows(
        [_make_batch("dag_fused_rope_qk_norm_scale_s21", [c_win_b, c_short_bug])],
        raw_hist_c,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_c["concise_dpo_pairs_created"] == 0
    assert stats_c["dpo_pairs_created"] == 0

    # (D) Oversized loser (> _MAX_DPO_LOSER_COMPLETION_CHARS) is skipped so max_length is respected.
    c_huge = _make_coder(
        coder_id="l_huge",
        slot_id="NULL_PLAN",
        reward=-1.0,
        advantage=-1.0,
        sdpg_gate=0,
        ast_passed=False,
        correctness_passed=False,
        speedup_vs_compile=0.0,
        completion="X" * (_MAX_DPO_LOSER_COMPLETION_CHARS + 500),
    )
    _, _, stats_d = batches_to_self_distill_rows(
        [_make_batch("dag_fused_rope_qk_norm_scale_s22", [c_win_b, c_huge])],
        raw_hist_b,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_d["concise_dpo_pairs_created"] == 0

    # (E) Concise DPO respects concise_dpo=False and enable_dpo_pairs=False.
    _, _, stats_off_flag = batches_to_self_distill_rows(
        [b_p1], raw_hist, num_plans=3, enable_dpo_pairs=True, concise_dpo=False
    )
    assert stats_off_flag["concise_dpo_pairs_created"] == 0
    assert stats_off_flag["dpo_pairs_created"] == 0

    _, _, stats_off_dpo = batches_to_self_distill_rows(
        [b_p1], raw_hist, num_plans=3, enable_dpo_pairs=False, concise_dpo=True
    )
    assert stats_off_dpo["concise_dpo_pairs_created"] == 0
    assert stats_off_dpo["dpo_pairs_created"] == 0


def test_concise_dpo_priority2_verbose_loser_boundaries_and_speedup_exclusivity() -> None:
    """Priority-2 pairs concise >=1.0x winner against same-prompt verbose loser (diff >= 450 & sp_l <= sp_w),
    allows identical kernel code with longer reasoning, respects forced_think_cap fallback, and yields to speedup DPO."""
    # (A) Priority-2 fires even when winner and loser emit IDENTICAL kernel code, differing in reasoning length!
    c_w = _make_coder(coder_id="w_short", slot_id="NULL_PLAN", speedup_vs_compile=1.10, n_spills=0)
    c_l_same_code = _make_coder(
        coder_id="l_bloated",
        slot_id="NULL_PLAN",
        reward=1.55,
        advantage=-0.1,
        sdpg_gate=0,
        speedup_vs_compile=1.10,  # exact equality boundary: sp_l <= sp_w -> ALLOWED!
        n_spills=0,
        code=CLEAN_KERNEL,
        completion=f"Here is the kernel:\n```python\n{CLEAN_KERNEL}\n```",
    )
    hist_a = {
        (c_w.student_prompt, c_w.completion): (
            "W" * 300,
            c_w.completion,
            EOS_RAW_TMPL.format(r="W" * 300, c=c_w.completion),
        ),
        (c_l_same_code.student_prompt, c_l_same_code.completion): (
            "L" * 750,  # exact boundary: 750 - 300 == 450 -> ALLOWED!
            c_l_same_code.completion,
            EOS_RAW_TMPL.format(r="L" * 750, c=c_l_same_code.completion),
        ),
    }
    rows_a, _, stats_a = batches_to_self_distill_rows(
        [_make_batch("dag_dynamic_shortconv_gated_fuse_s30", [c_w, c_l_same_code])],
        hist_a,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_a["concise_dpo_pairs_created"] == 1
    assert stats_a["dpo_pairs_created"] == 1
    l_row = next(r for r in rows_a if r["pair_role"] == -1)
    assert l_row["dpo_pair_type"] == "concise_verbose"
    assert l_row["sft_weight"] == 0.0 and l_row["opd_weight"] == 0.0 and l_row["confidence"] == 0.0

    # (B) Diff == 449 (< 450) -> NOT paired!
    hist_b = dict(hist_a)
    hist_b[(c_l_same_code.student_prompt, c_l_same_code.completion)] = (
        "L" * 749,
        c_l_same_code.completion,
        EOS_RAW_TMPL.format(r="L" * 749, c=c_l_same_code.completion),
    )
    _, _, stats_b = batches_to_self_distill_rows(
        [_make_batch("dag_dynamic_shortconv_gated_fuse_s31", [c_w, c_l_same_code])],
        hist_b,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_b["concise_dpo_pairs_created"] == 0

    # (C) Verbose trajectory is faster (sp = 1.11 > 1.10) -> NOT penalized!
    c_l_faster = _make_coder(
        coder_id="l_faster",
        slot_id="NULL_PLAN",
        reward=1.9,
        advantage=-0.1,
        sdpg_gate=0,
        speedup_vs_compile=1.11,
        n_spills=0,
        code=CLEAN_KERNEL.replace("BLOCK=1024", "BLOCK=512"),
    )
    hist_c = {
        (c_w.student_prompt, c_w.completion): hist_a[(c_w.student_prompt, c_w.completion)],
        (c_l_faster.student_prompt, c_l_faster.completion): (
            "L" * 1200,
            c_l_faster.completion,
            EOS_RAW_TMPL.format(r="L" * 1200, c=c_l_faster.completion),
        ),
    }
    _, _, stats_c = batches_to_self_distill_rows(
        [_make_batch("dag_dynamic_shortconv_gated_fuse_s32", [c_w, c_l_faster])],
        hist_c,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_c["concise_dpo_pairs_created"] == 0

    # (D) Problem already has a speedup/spill DPO pair -> concise DPO does NOT create a second pair!
    c_slow = _make_coder(
        coder_id="l_slow",
        slot_id="NULL_PLAN",
        reward=0.6,
        advantage=-0.7,
        sdpg_gate=0,
        speedup_vs_compile=0.72,
        n_spills=0,
        code=CLEAN_KERNEL.replace("BLOCK=1024", "BLOCK=256"),
    )
    c_trunc = _make_coder(
        coder_id="l_trunc",
        slot_id="NULL_PLAN",
        reward=-0.9,
        advantage=-1.0,
        sdpg_gate=0,
        ast_passed=False,
        correctness_passed=False,
        speedup_vs_compile=0.0,
        completion="```python\nincomplete",
    )
    rows_d, _, stats_d = batches_to_self_distill_rows(
        [_make_batch("dag_dynamic_shortconv_gated_fuse_s33", [c_w, c_slow, c_trunc])],
        hist_a,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_d["dpo_pairs_created"] == 1
    assert stats_d["concise_dpo_pairs_created"] == 0
    assert sum(1 for r in rows_d if r["pair_role"] == -1) == 1

    # (E) All winners hit forced_think_cap: <=850 chars falls back cleanly against truncated loser; >850 chars rejected!
    c_w_cap_ok = _make_coder(coder_id="w_cap_ok", slot_id="NULL_PLAN", speedup_vs_compile=0.92, n_spills=0)
    hist_cap_ok = {
        (c_w_cap_ok.student_prompt, c_w_cap_ok.completion): (
            "C" * 800,
            c_w_cap_ok.completion,
            EOS_RAW_TMPL.format(r="C" * 800, c=c_w_cap_ok.completion),
            {"forced_think_cap": True},
        ),
    }
    _, _, stats_cap_ok = batches_to_self_distill_rows(
        [_make_batch("dag_dynamic_shortconv_gated_fuse_s34", [c_w_cap_ok, c_trunc])],
        hist_cap_ok,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_cap_ok["concise_dpo_pairs_created"] == 1

    hist_cap_too_long = {
        (c_w_cap_ok.student_prompt, c_w_cap_ok.completion): (
            "C" * 860,
            c_w_cap_ok.completion,
            EOS_RAW_TMPL.format(r="C" * 860, c=c_w_cap_ok.completion),
            {"forced_think_cap": True},
        ),
    }
    _, _, stats_cap_long = batches_to_self_distill_rows(
        [_make_batch("dag_dynamic_shortconv_gated_fuse_s35", [c_w_cap_ok, c_trunc])],
        hist_cap_too_long,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_cap_long["concise_dpo_pairs_created"] == 0


def test_concise_dpo_atomic_preservation_through_energy_is_and_problem_grouped_ordering() -> None:
    """Concise-Kernel DPO [row_w, row_l] pairs stay atomic across Energy-IS subsampling & problem-grouped ordering."""
    c_w1 = _make_coder(coder_id="w1", slot_id="NULL_PLAN", advantage=1.5, speedup_vs_compile=1.20, n_spills=0)
    c_l1 = _make_coder(
        coder_id="l1",
        slot_id="NULL_PLAN",
        reward=-0.9,
        advantage=-0.9,
        sdpg_gate=0,
        ast_passed=False,
        correctness_passed=False,
        speedup_vs_compile=0.0,
        completion="```python\nimport triton\n# truncated mid-kernel",
    )
    c_w2 = _make_coder(
        coder_id="w2",
        slot_id="NULL_PLAN",
        advantage=1.4,
        speedup_vs_compile=1.10,
        n_spills=0,
        student_prompt="PREFIX_P2\n[ROLE: CODER]\n[TURN: 0]\nslot=NULL_PLAN",
    )
    c_l2 = _make_coder(
        coder_id="l2",
        slot_id="NULL_PLAN",
        reward=1.3,
        advantage=-0.1,
        sdpg_gate=0,
        speedup_vs_compile=1.08,
        n_spills=0,
        code=CLEAN_KERNEL.replace("BLOCK=1024", "BLOCK=512"),
        student_prompt="PREFIX_P2\n[ROLE: CODER]\n[TURN: 0]\nslot=NULL_PLAN",
    )
    raw_hist = {
        (c_w1.student_prompt, c_w1.completion): (
            "W" * 200,
            c_w1.completion,
            EOS_RAW_TMPL.format(r="W" * 200, c=c_w1.completion),
        ),
        (c_w2.student_prompt, c_w2.completion): (
            "W" * 250,
            c_w2.completion,
            EOS_RAW_TMPL.format(r="W" * 250, c=c_w2.completion),
        ),
        (c_l2.student_prompt, c_l2.completion): (
            "V" * 1300,
            c_l2.completion,
            EOS_RAW_TMPL.format(r="V" * 1300, c=c_l2.completion),
        ),
    }
    rows, _, stats = batches_to_self_distill_rows(
        [
            _make_batch("dag_fused_rope_qk_norm_scale_s40", [c_w1, c_l1]),
            _make_batch("dag_dynamic_shortconv_gated_fuse_s41", [c_w2, c_l2]),
        ],
        raw_hist,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats["concise_dpo_pairs_created"] == 2

    # Energy-IS subsampling with 20 low-advantage filler rows: high-advantage concise DPO winners keep their losers!
    fillers = [
        {
            "id": f"f_{i}",
            "problem_id": f"pf_{i}",
            "role": "coder",
            "turn": 0,
            "pair_role": 0,
            "advantage": 0.01,
            "confidence": 0.4,
        }
        for i in range(20)
    ]
    kept, ei_stats = role_stratified_energy_is_subsample(fillers + rows, keep_frac=0.5, seed=13)
    assert ei_stats["bypassed"] is False
    kept_w_ids = {r["dpo_pair_id"] for r in kept if r.get("pair_role") == 1}
    kept_l_ids = {r["dpo_pair_id"] for r in kept if r.get("pair_role") == -1}
    assert kept_w_ids == kept_l_ids
    assert len(kept_w_ids) == 2

    # Problem-grouped ordering aligns every [row_w, row_l] pair into an even-indexed contiguous size-2 block!
    ordered = order_rows_problem_grouped(kept, micro_batch_size=2, seed=99)
    seen_pairs = 0
    for idx, r in enumerate(ordered):
        if r.get("pair_role") == 1:
            assert idx % 2 == 0
            assert ordered[idx + 1]["pair_role"] == -1
            assert ordered[idx + 1]["dpo_pair_id"] == r["dpo_pair_id"]
            seen_pairs += 1
    assert seen_pairs == 2


# ---------------------------------------------------------------------------
# 3. Zero-Extra-Forward DPO Gradient Direction (Concise Winner vs Longer Loser)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_chunked", [True, False])
def test_concise_dpo_zero_extra_forward_and_gradient_direction(tmp_path: Path, use_chunked: bool) -> None:
    """Zero-extra-forward Reference-Anchored DPO pushes student log-prob toward concise winner over longer/truncated loser."""
    peft_model = _build_tiny_peft_llama(seed=41)
    tok = _TinyTok()

    collator_stub = _KernelForgeSelfDistillCollator.__new__(_KernelForgeSelfDistillCollator)
    collator_stub.tokenizer = tok
    collator_stub.hint_template = "{solution}"
    collator_stub.confidence_field = "confidence"
    collator_stub.confidence_power = 1.0
    collator_stub.confidence_normalizer = 1.0

    # Concise winner (4 completion tokens) vs verbose/truncated loser (10 completion tokens) sharing prompt [3, 4].
    ex_concise_w = {
        "input_ids": [3, 4, 5, 6, 7, 2],
        "labels": [-100, -100, 5, 6, 7, 2],
        "teacher_input_ids": [8, 9, 3, 4, 5, 6, 7, 2],
        "teacher_labels": [-100, -100, -100, -100, 5, 6, 7, 2],
        "confidence": 1.0,
        "opd_weight": 0.0,
        "sft_weight": 1.0,
        "pair_role": 1,
    }
    ex_trunc_l = {
        "input_ids": [3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        "labels": [-100, -100, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        "teacher_input_ids": [8, 9, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        "teacher_labels": [-100, -100, -100, -100, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        "confidence": 0.0,
        "opd_weight": 0.0,
        "sft_weight": 0.0,
        "pair_role": -1,
    }
    collated = collator_stub([ex_concise_w, ex_trunc_l])

    backbone_calls = [0]
    hook = peft_model.base_model.model.model.register_forward_pre_hook(
        lambda _mod, _inp: backbone_calls.__setitem__(0, backbone_calls[0] + 1)
    )
    dummy_collator = types.SimpleNamespace(builds_teacher_branch=True)
    dummy_ds = datasets.Dataset.from_list([{"input_ids": [3, 4, 5, 6]}])

    def _make_trainer(m: Any, *, dpo_coef: float, ref_kl: float) -> _KernelForgeSelfDistillTrainer:
        cfg = SFTConfig(
            output_dir=str(tmp_path / f"v6_{int(use_chunked)}_{dpo_coef}_{ref_kl}"),
            per_device_train_batch_size=2,
            max_steps=1,
            report_to="none",
            use_cpu=True,
            bf16=False,
            gradient_checkpointing=False,
            remove_unused_columns=False,
            dataset_kwargs={"skip_prepare_dataset": True},
        )
        p_cfg = ParallelismConfig(
            ep_size=1, tp_size=1, cp_size=1, pp_size=1, expert_tp_size=1, use_grouped_gemm=False, bf16_optimizer=False
        )
        return _KernelForgeSelfDistillTrainer(
            model=m,
            args=cfg,
            train_dataset=dummy_ds,
            processing_class=tok,
            peft_config=None,
            data_collator=dummy_collator,
            parallelism_config=p_cfg,
            moe_balancing="none",
            sdpg_loss="jensen_shannon",
            sdpg_jsd_beta=0.5,
            sdpg_temperature=1.0,
            sdpg_beta_base=0.0,
            reference_kl_coef=ref_kl,
            reference_kl_loss="unnormalized_kl",
            confidence_weight_opd=True,
            opd_exclude_eos=True,
            use_chunked_distillation_loss=use_chunked,
            dpo_margin_coef=dpo_coef,
            dpo_beta=2.0,
            dpo_gamma=0.10,
        )

    try:
        # Zero-extra-forward proof: turning DPO on adds 0 extra backbone forwards (2 == 2: student + ref).
        peft_model.train()
        t_nodpo = _make_trainer(peft_model, dpo_coef=0.0, ref_kl=0.02)
        backbone_calls[0] = 0
        t_nodpo.compute_loss(peft_model, {k: v.clone() for k, v in collated.items()})
        calls_no_dpo = backbone_calls[0]

        t_dpo = _make_trainer(peft_model, dpo_coef=0.25, ref_kl=0.02)
        backbone_calls[0] = 0
        loss_dpo = t_dpo.compute_loss(peft_model, {k: v.clone() for k, v in collated.items()})
        calls_with_dpo = backbone_calls[0]
        assert calls_with_dpo == calls_no_dpo == 2
        assert torch.isfinite(loss_dpo) and loss_dpo.item() > 0.0

        # Pure DPO gradient direction: increases log-prob (decreases CE) of concise winner & decreases log-prob of verbose loser.
        peft_grad = _build_tiny_peft_llama(seed=53)
        t_pure = _make_trainer(peft_grad, dpo_coef=1.0, ref_kl=0.0)

        def _mean_logprob(m: Any, ids: torch.Tensor, attn: torch.Tensor, lbls: torch.Tensor) -> float:
            with torch.no_grad():
                logits = m(input_ids=ids, attention_mask=attn).logits[:, :-1, :].float()
                shift_y = lbls[:, 1:]
                ce = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), shift_y.reshape(-1), ignore_index=-100, reduction="mean"
                )
                return -float(ce.item())

        lp_w_before = _mean_logprob(
            peft_grad, collated["input_ids"][0:1], collated["attention_mask"][0:1], collated["labels"][0:1]
        )
        lp_l_before = _mean_logprob(
            peft_grad, collated["input_ids"][1:2], collated["attention_mask"][1:2], collated["labels"][1:2]
        )

        pure_batch = {k: v.clone() for k, v in collated.items()}
        pure_batch["sft_weights"] = torch.tensor([0.0, 0.0])
        peft_grad.train()
        peft_grad.zero_grad()
        loss_pure = t_pure.compute_loss(peft_grad, pure_batch)
        loss_pure.backward()
        with torch.no_grad():
            for p in peft_grad.parameters():
                if p.requires_grad and p.grad is not None:
                    p.add_(p.grad, alpha=-0.2)

        lp_w_after = _mean_logprob(
            peft_grad, collated["input_ids"][0:1], collated["attention_mask"][0:1], collated["labels"][0:1]
        )
        lp_l_after = _mean_logprob(
            peft_grad, collated["input_ids"][1:2], collated["attention_mask"][1:2], collated["labels"][1:2]
        )
        assert lp_w_after > lp_w_before, f"Expected concise winner log-prob to rise: {lp_w_before} -> {lp_w_after}"
        assert lp_l_after < lp_l_before, (
            f"Expected truncated/verbose loser log-prob to drop: {lp_l_before} -> {lp_l_after}"
        )
    finally:
        hook.remove()


# ---------------------------------------------------------------------------
# 4. Conciseness Confidence Multiplier on Surviving Coder Rows
# ---------------------------------------------------------------------------


def test_conciseness_confidence_multiplier_bonus_and_penalty() -> None:
    """Zero-spill passing Coder rows with <=680 reasoning chars & natural EOS receive 1.20x bonus;
    verbose (>1200 chars) passing rows receive 0.75x penalty; all confidences stay in (0, 1]."""
    raw_eos = EOS_RAW_TMPL.format(r="ok", c="code")
    raw_no_eos = NO_EOS_RAW_TMPL.format(r="ok", c="code")

    # Direct unit boundary verification
    assert _coder_conciseness_multiplier("a" * 680, raw_eos, n_spills=0, forced_think_cap=False) == pytest.approx(1.20)
    assert _coder_conciseness_multiplier("a" * 681, raw_eos, n_spills=0, forced_think_cap=False) == pytest.approx(1.00)
    assert _coder_conciseness_multiplier("a" * 1200, raw_eos, n_spills=0, forced_think_cap=False) == pytest.approx(
        1.00
    )
    assert _coder_conciseness_multiplier("a" * 1201, raw_eos, n_spills=0, forced_think_cap=False) == pytest.approx(
        0.75
    )
    assert _coder_conciseness_multiplier("a" * 200, raw_eos, n_spills=1, forced_think_cap=False) == pytest.approx(1.00)
    assert _coder_conciseness_multiplier("a" * 200, raw_eos, n_spills=0, forced_think_cap=True) == pytest.approx(1.00)
    assert _coder_conciseness_multiplier("a" * 200, raw_no_eos, n_spills=0, forced_think_cap=False) == pytest.approx(
        1.00
    )

    # End-to-end check inside batches_to_self_distill_rows at max 1.60x speed tier (no ceiling clipping!).
    c_concise = _make_coder(coder_id="c_concise", slot_id="plan_0", advantage=0.8, speedup_vs_compile=1.60, n_spills=0)
    c_neutral = _make_coder(coder_id="c_neutral", slot_id="plan_1", advantage=0.8, speedup_vs_compile=1.60, n_spills=0)
    c_verbose = _make_coder(coder_id="c_verbose", slot_id="plan_2", advantage=0.8, speedup_vs_compile=1.60, n_spills=0)
    c_capped = _make_coder(
        coder_id="c_capped", slot_id="NULL_PLAN", advantage=0.8, speedup_vs_compile=1.60, n_spills=0
    )

    raw_hist = {
        (c_concise.student_prompt, c_concise.completion): (
            "C" * 500,
            c_concise.completion,
            EOS_RAW_TMPL.format(r="C" * 500, c=c_concise.completion),
        ),
        (c_neutral.student_prompt, c_neutral.completion): (
            "N" * 900,
            c_neutral.completion,
            EOS_RAW_TMPL.format(r="N" * 900, c=c_neutral.completion),
        ),
        (c_verbose.student_prompt, c_verbose.completion): (
            "V" * 1500,
            c_verbose.completion,
            EOS_RAW_TMPL.format(r="V" * 1500, c=c_verbose.completion),
        ),
        (c_capped.student_prompt, c_capped.completion): (
            "K" * 500,
            c_capped.completion,
            EOS_RAW_TMPL.format(r="K" * 500, c=c_capped.completion),
            {"forced_think_cap": True},
        ),
    }
    rows, _, _ = batches_to_self_distill_rows(
        [_make_batch("dag_fused_rope_qk_norm_scale_s50", [c_concise, c_neutral, c_verbose, c_capped])],
        raw_hist,
        num_plans=3,
        confidence_power=1.0,
        concise_rc_bonus=1.20,
    )
    by_id = {r["id"]: r for r in rows}
    r_c = by_id["dag_fused_rope_qk_norm_scale_s50_c_concise"]
    r_n = by_id["dag_fused_rope_qk_norm_scale_s50_c_neutral"]
    r_v = by_id["dag_fused_rope_qk_norm_scale_s50_c_verbose"]
    r_k = by_id["dag_fused_rope_qk_norm_scale_s50_c_capped"]

    assert all(0.0 < r["confidence"] <= 1.0 for r in rows)
    assert r_c["concise_rc_multiplier"] == pytest.approx(1.20)
    assert r_n["concise_rc_multiplier"] == pytest.approx(1.00)
    assert r_v["concise_rc_multiplier"] == pytest.approx(0.75)
    assert r_k["concise_rc_multiplier"] == pytest.approx(1.00)

    # Exact ratio preservation even at max 2.50x * 1.15x tier!
    assert (r_c["confidence"] / r_n["confidence"]) == pytest.approx(1.20, rel=1e-4)
    assert (r_v["confidence"] / r_n["confidence"]) == pytest.approx(0.75, rel=1e-4)
    assert r_c["confidence"] > r_n["confidence"] > r_v["confidence"]


# ---------------------------------------------------------------------------
# 5. Strict On-Policy Replay Reasoning Cap (VerifiedReplayBuffer)
# ---------------------------------------------------------------------------


def test_verified_replay_buffer_max_reasoning_chars_filter() -> None:
    """VerifiedReplayBuffer(max_reasoning_chars=850) strictly rejects >850-char reasoning rows while staying
    backward-compatible when default max_reasoning_chars=None."""

    def _row(pid: str, reasoning: str, *, use_messages: bool = True) -> dict[str, Any]:
        base: dict[str, Any] = {
            "id": f"{pid}_r",
            "problem_id": pid,
            "role": "coder",
            "turn": 0,
            "is_plan_to_1shot": False,
            "correctness_passed": True,
            "ast_passed": True,
            "whitecircle_flagged": False,
            "n_spills": 0,
            "speedup_vs_compile": 1.35,
            "pair_role": 0,
            "sft_weight": 1.0,
            "opd_weight": 0.0,
        }
        if use_messages:
            base["messages"] = [
                {"role": "user", "content": "prompt"},
                {"role": "assistant", "content": "code", "reasoning_content": reasoning},
            ]
        else:
            base["reasoning_content"] = reasoning
        return base

    # Backward compatibility: default init admits verbose rows when max_reasoning_chars is None.
    buf_default = VerifiedReplayBuffer()
    assert buf_default.max_reasoning_chars is None
    assert buf_default.add(_row("dag_fused_rope_qk_norm_scale_s1", "V" * 2000)) is True
    # Per-call override rejects >850 chars even on default buffer.
    assert buf_default.add(_row("dag_fused_rope_qk_norm_scale_s2", "V" * 851), max_reasoning_chars=850) is False
    assert buf_default.add(_row("dag_fused_rope_qk_norm_scale_s3", "C" * 850), max_reasoning_chars=850) is True

    # Class-level strict cap (wired to --replay_max_reasoning_chars=850 in main()).
    buf_strict = VerifiedReplayBuffer(max_reasoning_chars=850)
    assert buf_strict.max_reasoning_chars == 850
    rows = [
        _row("dag_dynamic_shortconv_gated_fuse_s1", ""),  # 0 chars -> admit
        _row("dag_dynamic_shortconv_gated_fuse_s2", "A" * 680),  # 680 chars -> admit
        _row("dag_dynamic_shortconv_gated_fuse_s3", "B" * 850),  # exact 850 boundary -> admit
        _row("dag_dynamic_shortconv_gated_fuse_s4", "C" * 851),  # 851 -> REJECT
        _row("dag_dynamic_shortconv_gated_fuse_s5", "D" * 1600, use_messages=False),  # top-level > 850 -> REJECT
        _row("dag_dynamic_shortconv_gated_fuse_s6", "E" * 400, use_messages=False),  # top-level <= 850 -> admit
    ]
    admitted = buf_strict.add_many(rows)
    assert admitted == 4
    assert len(buf_strict) == 4
    kept_pids = {e["problem_id"] for e in buf_strict.entries()}
    assert kept_pids == {
        "dag_dynamic_shortconv_gated_fuse_s1",
        "dag_dynamic_shortconv_gated_fuse_s2",
        "dag_dynamic_shortconv_gated_fuse_s3",
        "dag_dynamic_shortconv_gated_fuse_s6",
    }


# ---------------------------------------------------------------------------
# 6. P0/P1 Regression Tests (SFT+DPO Conflict, Same-Prompt, Odd-BS Pair IDs,
#    Strict Concise Gate/Dominance, Post-Energy-IS Replay Cap, Cold-Start Filter)
# ---------------------------------------------------------------------------


def test_dpo_losers_stripped_from_selected_and_rejected_by_replay_buffer() -> None:
    """(a) Passing gated DPO losers MUST be removed from selected (no duplicate sft_weight=1.0 row),
    appear ONLY once immediately after their winner with pair_role=-1/sft_weight=0.0, and be rejected by replay."""
    # Case 1: Speedup/spill DPO loser that ALSO passed sdpg_gate=1 with positive advantage!
    c_win = _make_coder(
        coder_id="w_fast",
        slot_id="NULL_PLAN",
        reward=2.1,
        advantage=0.9,
        sdpg_gate=1,
        speedup_vs_compile=1.30,
        n_spills=0,
    )
    c_loser_gated = _make_coder(
        coder_id="l_slow_gated",
        slot_id="NULL_PLAN",
        reward=1.4,
        advantage=0.3,  # positive advantage + sdpg_gate=1 -> would have been in selected with sft_weight=1.0!
        sdpg_gate=1,
        speedup_vs_compile=0.80,
        n_spills=0,
        code=CLEAN_KERNEL.replace("BLOCK=1024", "BLOCK=256"),
    )
    rows_sp, _, stats_sp = batches_to_self_distill_rows(
        [_make_batch("dag_fused_rope_qk_norm_scale_s101", [c_win, c_loser_gated])],
        {},
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_sp["dpo_pairs_created"] == 1
    assert len(rows_sp) == 2
    assert rows_sp[0]["pair_role"] == 1 and rows_sp[0]["sft_weight"] == 1.0
    assert rows_sp[1]["pair_role"] == -1
    assert rows_sp[1]["sft_weight"] == 0.0 and rows_sp[1]["opd_weight"] == 0.0 and rows_sp[1]["confidence"] == 0.0
    assert rows_sp[0]["dpo_pair_id"] == rows_sp[1]["dpo_pair_id"]
    assert not any(r["id"] == "dag_fused_rope_qk_norm_scale_s101_l_slow_gated" for r in rows_sp)

    # Case 2: Concise-DPO Priority-2 passing verbose loser that ALSO passed sdpg_gate=1 (with p2s twin)!
    c_win2 = _make_coder(
        coder_id="w_concise",
        slot_id="plan_0",
        reward=2.0,
        advantage=0.8,
        sdpg_gate=1,
        speedup_vs_compile=1.20,
        n_spills=0,
    )
    c_loser_verbose_gated = _make_coder(
        coder_id="l_verbose_gated",
        slot_id="plan_0",
        reward=1.8,
        advantage=0.5,  # positive advantage + sdpg_gate=1 + speedup>=1.0 -> would emit native + _p2s!
        sdpg_gate=1,
        speedup_vs_compile=1.15,
        n_spills=0,
        code=CLEAN_KERNEL.replace("BLOCK=1024", "BLOCK=512"),
    )
    hist_v = {
        (c_win2.student_prompt, c_win2.completion): (
            "W" * 300,
            c_win2.completion,
            EOS_RAW_TMPL.format(r="W" * 300, c=c_win2.completion),
        ),
        (c_loser_verbose_gated.student_prompt, c_loser_verbose_gated.completion): (
            "V" * 1200,
            c_loser_verbose_gated.completion,
            EOS_RAW_TMPL.format(r="V" * 1200, c=c_loser_verbose_gated.completion),
        ),
    }
    rows_c, _, stats_c = batches_to_self_distill_rows(
        [_make_batch("dag_dynamic_shortconv_gated_fuse_s102", [c_win2, c_loser_verbose_gated])],
        hist_v,
        num_plans=3,
        plan_to_1shot=True,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_c["concise_dpo_pairs_created"] == 1
    # Winner sits immediately before its DPO loser; loser has ZERO positive SFT rows (neither native nor _p2s)!
    w_idx = next(i for i, r in enumerate(rows_c) if r["pair_role"] == 1)
    assert rows_c[w_idx + 1]["pair_role"] == -1
    assert rows_c[w_idx + 1]["sft_weight"] == 0.0
    assert not any(
        r["id"].startswith("dag_dynamic_shortconv_gated_fuse_s102_l_verbose_gated") and r["sft_weight"] > 0.0
        for r in rows_c
    )

    # VerifiedReplayBuffer MUST reject any pair_role < 0 or sft_weight <= 0.0 row (even with fast speedup & short rc!).
    buf = VerifiedReplayBuffer(max_reasoning_chars=850)
    assert buf.add_many(rows_sp) == 1  # only winner admitted, loser rejected!
    loser_fake_pos = {**rows_sp[1], "sft_weight": 1.0, "speedup_vs_compile": 1.50, "pair_role": -2}
    assert buf.add(loser_fake_pos) is False
    zero_sft_row = {
        **rows_sp[0],
        "id": "zero_sft",
        "problem_id": "dag_fused_rope_qk_norm_scale_s109",
        "pair_role": 0,
        "sft_weight": 0.0,
    }
    assert buf.add(zero_sft_row) is False


def test_dpo_exact_same_prompt_pairing_and_cross_prompt_rejection() -> None:
    """(b) Both speedup/spill DPO and Concise-Kernel DPO strictly require x_w == x_l (exact same student_prompt)."""
    code_alt = CLEAN_KERNEL.replace("BLOCK=1024", "BLOCK=256")

    # Cross-prompt speedup/spill pair (plan_0 vs plan_1 -> different student_prompt) MUST be rejected!
    c_w_p0 = _make_coder(coder_id="w_p0", slot_id="plan_0", speedup_vs_compile=1.40, n_spills=0)
    c_l_p1 = _make_coder(
        coder_id="l_p1",
        slot_id="plan_1",
        reward=0.5,
        advantage=-0.8,
        sdpg_gate=0,
        speedup_vs_compile=0.70,
        n_spills=0,
        code=code_alt,
    )
    _, _, stats_cross_sp = batches_to_self_distill_rows(
        [_make_batch("dag_fused_rope_qk_norm_scale_s110", [c_w_p0, c_l_p1])],
        {},
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_cross_sp["dpo_pairs_created"] == 0

    # Cross-prompt Concise-DPO pair (plan_0 vs NULL_PLAN) MUST be rejected!
    c_trunc_null = _make_coder(
        coder_id="l_trunc_null",
        slot_id="NULL_PLAN",
        reward=-1.0,
        advantage=-1.0,
        sdpg_gate=0,
        ast_passed=False,
        correctness_passed=False,
        speedup_vs_compile=0.0,
        completion="```python\nimport triton\n# truncated",
    )
    hist_cross = {
        (c_w_p0.student_prompt, c_w_p0.completion): (
            "W" * 200,
            c_w_p0.completion,
            EOS_RAW_TMPL.format(r="W" * 200, c=c_w_p0.completion),
        ),
    }
    _, _, stats_cross_c = batches_to_self_distill_rows(
        [_make_batch("dag_fused_rope_qk_norm_scale_s111", [c_w_p0, c_trunc_null])],
        hist_cross,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_cross_c["concise_dpo_pairs_created"] == 0
    assert stats_cross_c["dpo_pairs_created"] == 0

    # Same-prompt pair on NULL_PLAN IS found even when a faster winner exists on a DIFFERENT prompt (plan_0)!
    c_w_null = _make_coder(coder_id="w_null", slot_id="NULL_PLAN", speedup_vs_compile=1.15, n_spills=0)
    c_l_null = _make_coder(
        coder_id="l_null",
        slot_id="NULL_PLAN",
        reward=0.6,
        advantage=-0.7,
        sdpg_gate=0,
        speedup_vs_compile=0.72,
        n_spills=0,
        code=code_alt,
    )
    rows_found, _, stats_found = batches_to_self_distill_rows(
        [_make_batch("dag_fused_rope_qk_norm_scale_s112", [c_w_p0, c_w_null, c_l_null])],
        {},
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_found["dpo_pairs_created"] == 1
    w_row = next(r for r in rows_found if r["pair_role"] == 1)
    l_row = next(r for r in rows_found if r["pair_role"] == -1)
    assert w_row["id"].endswith("_w_null")
    assert w_row["messages"][1]["content"] == l_row["messages"][1]["content"]


@pytest.mark.parametrize("use_chunked", [True, False])
def test_dpo_pair_id_matching_odd_micro_batch_size_3(tmp_path: Path, use_chunked: bool) -> None:
    """(c) Odd micro_batch_size=3 matches winners and losers strictly by integer dpo_pair_id
    and NEVER cross-pairs rows from different problems."""
    peft_model = _build_tiny_peft_llama(seed=73)
    tok = _TinyTok()

    collator_stub = _KernelForgeSelfDistillCollator.__new__(_KernelForgeSelfDistillCollator)
    collator_stub.tokenizer = tok
    collator_stub.hint_template = "{solution}"
    collator_stub.confidence_field = "confidence"
    collator_stub.confidence_power = 1.0
    collator_stub.confidence_normalizer = 1.0

    def _ex(resp_toks: list[int], pair_role: int, dpo_pair_id: int | str) -> dict[str, Any]:
        return {
            "input_ids": [3, 4, *resp_toks],
            "labels": [-100, -100, *resp_toks],
            "teacher_input_ids": [8, 9, 3, 4, *resp_toks],
            "teacher_labels": [-100, -100, -100, -100, *resp_toks],
            "confidence": 0.0 if pair_role == -1 else 1.0,
            "opd_weight": 0.0,
            "sft_weight": 0.0,  # isolate pure DPO loss
            "pair_role": pair_role,
            "dpo_pair_id": dpo_pair_id,
        }

    cfg = SFTConfig(
        output_dir=str(tmp_path / f"odd_bs3_{int(use_chunked)}"),
        per_device_train_batch_size=3,
        max_steps=1,
        report_to="none",
        use_cpu=True,
        bf16=False,
        gradient_checkpointing=False,
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    p_cfg = ParallelismConfig(
        ep_size=1, tp_size=1, cp_size=1, pp_size=1, expert_tp_size=1, use_grouped_gemm=False, bf16_optimizer=False
    )
    trainer = _KernelForgeSelfDistillTrainer(
        model=peft_model,
        args=cfg,
        train_dataset=datasets.Dataset.from_list([{"input_ids": [3, 4, 5, 6]}]),
        processing_class=tok,
        peft_config=None,
        data_collator=types.SimpleNamespace(builds_teacher_branch=True),
        parallelism_config=p_cfg,
        moe_balancing="none",
        sdpg_loss="jensen_shannon",
        sdpg_jsd_beta=0.5,
        sdpg_temperature=1.0,
        sdpg_beta_base=0.0,
        reference_kl_coef=0.0,
        reference_kl_loss="unnormalized_kl",
        confidence_weight_opd=True,
        opd_exclude_eos=True,
        use_chunked_distillation_loss=use_chunked,
        dpo_margin_coef=1.0,
        dpo_beta=2.0,
        dpo_gamma=0.10,
    )
    peft_model.train()

    # Case 1: Mismatched pair IDs [w(pid=1), l(pid=2), unpaired(pid=0)] -> ZERO DPO loss (no cross-problem pairing)!
    b_mismatch = collator_stub(
        [
            _ex([5, 6, 7, 2], pair_role=1, dpo_pair_id=1),
            _ex([10, 11, 12, 13], pair_role=-1, dpo_pair_id=2),
            _ex([14, 15, 16, 2], pair_role=0, dpo_pair_id=0),
        ]
    )
    assert torch.equal(b_mismatch["dpo_pair_ids"], torch.tensor([1, 2, 0], dtype=torch.long))
    loss_mismatch = trainer.compute_loss(peft_model, b_mismatch)
    assert loss_mismatch.item() == pytest.approx(0.0, abs=1e-7)

    # Case 2: Odd bs=3 with orphan loser FIRST: [l1(pid=1), w2(pid=2), l2(pid=2)]
    # MUST match (w2, l2) identically to standalone [w2(pid=2), l2(pid=2)], NEVER cross-pairing w2 with l1!
    ex_l1 = _ex([18, 19, 20, 21], pair_role=-1, dpo_pair_id=1)
    ex_w2 = _ex([5, 6, 7, 2], pair_role=1, dpo_pair_id=2)
    ex_l2 = _ex([10, 11, 12, 13], pair_role=-1, dpo_pair_id=2)
    b_odd3 = collator_stub([ex_l1, ex_w2, ex_l2])
    b_pair2_only = collator_stub([ex_w2, ex_l2])
    loss_odd3 = trainer.compute_loss(peft_model, b_odd3)
    loss_pair2 = trainer.compute_loss(peft_model, b_pair2_only)
    assert loss_odd3.item() > 0.0
    assert loss_odd3.item() == pytest.approx(loss_pair2.item(), rel=1e-5, abs=1e-6)


def test_concise_dpo_strict_900_gate_and_speedup_dominance() -> None:
    """(d) natural_concise_winners strictly requires len(rc) <= 900 (rejecting 2500-char verbose traces even when
    total chars < 4800); Priority-2 requires sp_w >= 1.0 AND sp_l <= sp_w (0.96x NEVER beats 1.01x)."""
    # 1. 2500-char reasoning with short kernel (<4800 total chars) MUST be rejected as concise winner!
    c_verbose_w = _make_coder(coder_id="w_2500", slot_id="NULL_PLAN", speedup_vs_compile=1.25, n_spills=0)
    c_trunc_l = _make_coder(
        coder_id="l_trunc",
        slot_id="NULL_PLAN",
        reward=-1.0,
        advantage=-1.0,
        sdpg_gate=0,
        ast_passed=False,
        correctness_passed=False,
        speedup_vs_compile=0.0,
        completion="```python\nimport triton\n# truncated",
    )
    assert len("R" * 2500) + len(c_verbose_w.completion) < 4800
    hist_2500 = {
        (c_verbose_w.student_prompt, c_verbose_w.completion): (
            "R" * 2500,
            c_verbose_w.completion,
            EOS_RAW_TMPL.format(r="R" * 2500, c=c_verbose_w.completion),
        ),
    }
    _, _, stats_2500 = batches_to_self_distill_rows(
        [_make_batch("dag_dynamic_shortconv_gated_fuse_s120", [c_verbose_w, c_trunc_l])],
        hist_2500,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_2500["concise_dpo_pairs_created"] == 0

    # 2. Priority-2 speedup dominance: 0.96x concise kernel MUST NOT beat 1.01x verbose kernel (nor 0.90x in P2)!
    c_w_096 = _make_coder(coder_id="w_096", slot_id="NULL_PLAN", speedup_vs_compile=0.96, n_spills=0)
    c_l_101 = _make_coder(
        coder_id="l_101",
        slot_id="NULL_PLAN",
        reward=1.5,
        advantage=-0.1,
        sdpg_gate=0,
        speedup_vs_compile=1.01,
        n_spills=0,
        code=CLEAN_KERNEL.replace("BLOCK=1024", "BLOCK=512"),
    )
    c_l_090 = _make_coder(
        coder_id="l_090",
        slot_id="NULL_PLAN",
        reward=1.2,
        advantage=-0.2,
        sdpg_gate=0,
        speedup_vs_compile=0.90,
        n_spills=0,
        code=CLEAN_KERNEL.replace("BLOCK=1024", "BLOCK=256"),
    )
    hist_dom = {
        (c_w_096.student_prompt, c_w_096.completion): (
            "W" * 200,
            c_w_096.completion,
            EOS_RAW_TMPL.format(r="W" * 200, c=c_w_096.completion),
        ),
        (c_l_101.student_prompt, c_l_101.completion): (
            "V" * 1400,
            c_l_101.completion,
            EOS_RAW_TMPL.format(r="V" * 1400, c=c_l_101.completion),
        ),
        (c_l_090.student_prompt, c_l_090.completion): (
            "V" * 1400,
            c_l_090.completion,
            EOS_RAW_TMPL.format(r="V" * 1400, c=c_l_090.completion),
        ),
    }
    _, _, stats_096_vs_101 = batches_to_self_distill_rows(
        [_make_batch("dag_dynamic_shortconv_gated_fuse_s121", [c_w_096, c_l_101])],
        hist_dom,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_096_vs_101["concise_dpo_pairs_created"] == 0

    _, _, stats_096_vs_090 = batches_to_self_distill_rows(
        [_make_batch("dag_dynamic_shortconv_gated_fuse_s122", [c_w_096, c_l_090])],
        hist_dom,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_096_vs_090["concise_dpo_pairs_created"] == 0  # P2 requires sp_w >= 1.0!

    # Against Priority-1 truncated AST-fail loser, sp_w=0.88 (>=0.85) IS allowed!
    c_w_088 = _make_coder(coder_id="w_088", slot_id="NULL_PLAN", speedup_vs_compile=0.88, n_spills=0)
    hist_088 = {
        (c_w_088.student_prompt, c_w_088.completion): (
            "W" * 200,
            c_w_088.completion,
            EOS_RAW_TMPL.format(r="W" * 200, c=c_w_088.completion),
        ),
    }
    _, _, stats_088_p1 = batches_to_self_distill_rows(
        [_make_batch("dag_dynamic_shortconv_gated_fuse_s123", [c_w_088, c_trunc_l])],
        hist_088,
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,
    )
    assert stats_088_p1["concise_dpo_pairs_created"] == 1


def test_replay_strict_30pct_cap_after_energy_is_and_adaptive_resume_used_ids(tmp_path: Path) -> None:
    """(e) assemble_round_training_rows runs Energy-IS on round_rows FIRST so replay stays strictly <=30% of
    the actual trained batch, and seed_resume_replay_and_used_ids seeds used_ids from --resume_replay_jsonl."""
    buf = VerifiedReplayBuffer(max_reasoning_chars=850)
    # Seed buffer with 30 ultra-high-advantage replay entries (previously Energy-IS kept all of them -> 46.2%!).
    for i in range(30):
        assert buf.add(
            {
                "id": f"rep_{i}",
                "problem_id": f"dag_fused_rope_qk_norm_scale_s{500 + i}",
                "role": "coder",
                "turn": 0,
                "is_plan_to_1shot": False,
                "correctness_passed": True,
                "ast_passed": True,
                "whitecircle_flagged": False,
                "n_spills": 0,
                "speedup_vs_compile": 2.0,
                "advantage": 10.0,
                "confidence": 1.0,
                "pair_role": 0,
                "sft_weight": 1.0,
                "opd_weight": 0.0,
                "reasoning_chars": 200,
            }
        )

    # Current round has 40 modest-advantage rows -> Energy-IS (0.5) keeps 20 rows -> replay <= floor(0.30 * 20) = 6!
    round_rows = [
        {
            "id": f"curr_{i}",
            "problem_id": f"dag_dynamic_shortconv_gated_fuse_s{700 + i}",
            "role": "coder",
            "turn": 0,
            "is_plan_to_1shot": False,
            "correctness_passed": True,
            "ast_passed": True,
            "whitecircle_flagged": False,
            "n_spills": 0,
            "speedup_vs_compile": 1.10,
            "advantage": 0.1,
            "confidence": 0.5,
            "pair_role": 0,
            "sft_weight": 1.0,
            "opd_weight": 0.0,
            "reasoning_chars": 200,
        }
        for i in range(40)
    ]
    candidate_rows, replay_rows, ei_stats, rep_stats = assemble_round_training_rows(
        round_rows,
        buf,
        energy_is_keep_frac=0.5,
        max_replay_fraction=0.30,
        seed=42,
    )
    assert ei_stats["bypassed"] is False
    assert ei_stats["kept_rows"] == 20
    assert len(replay_rows) == 6
    assert len(candidate_rows) == 26
    assert len(replay_rows) / len(candidate_rows) <= 0.30
    assert rep_stats["fraction_of_trained"] <= 0.30

    # Verify seed_resume_replay_and_used_ids seeds used_ids under adaptive_family_sampling=True and leaves empty when False.
    resume_file = tmp_path / "prev_round.jsonl"
    resume_rows = [
        {
            "id": "dag_fused_rope_qk_norm_scale_s901_c0",
            "problem_id": "dag_fused_rope_qk_norm_scale_s901",
            "role": "coder",
            "turn": 0,
            "correctness_passed": True,
            "ast_passed": True,
            "n_spills": 0,
            "speedup_vs_compile": 1.30,
            "pair_role": 0,
            "sft_weight": 1.0,
            "reasoning_chars": 300,
        },
        {
            "id": "dag_dynamic_shortconv_gated_fuse_s902_dpo_l",
            "problem_id": "dag_dynamic_shortconv_gated_fuse_s902",
            "role": "coder",
            "turn": 0,
            "correctness_passed": True,
            "ast_passed": True,
            "n_spills": 0,
            "speedup_vs_compile": 0.80,
            "pair_role": -1,
            "sft_weight": 0.0,
            "reasoning_chars": 300,
        },
    ]
    resume_file.write_text("\n".join(json.dumps(r) for r in resume_rows) + "\n", encoding="utf-8")

    buf_a = VerifiedReplayBuffer(max_reasoning_chars=850)
    admitted_a, used_a = seed_resume_replay_and_used_ids(buf_a, str(resume_file), adaptive_family_sampling=True)
    assert admitted_a == 1  # only non-loser >=1.0x admitted to replay buffer
    assert used_a == {"dag_fused_rope_qk_norm_scale_s901", "dag_dynamic_shortconv_gated_fuse_s902"}

    buf_b = VerifiedReplayBuffer(max_reasoning_chars=850)
    admitted_b, used_b = seed_resume_replay_and_used_ids(buf_b, str(resume_file), adaptive_family_sampling=False)
    assert admitted_b == 1
    assert used_b == set()

    # Verify 1.25x think-cap jitter auto-lifts coder_max_tokens when jittered cap + coder_code_cap exceeds 2048.
    args_jitter = bakeoff_parse_args(
        [
            "--train_dataset",
            "t.jsonl",
            "--num_plans",
            "3",
            "--training_think_cap",
            "--coder_think_cap",
            "288",
            "--output_dir",
            "/tmp/o",
        ]
    )
    _, eff_c_max = _resolve_effective_role_max_tokens(args_jitter)
    assert (
        eff_c_max is not None and eff_c_max >= int(args_jitter.coder_think_cap * 1.25) + args_jitter.coder_code_cap + 8
    )


def test_build_v4_cold_start_rejects_dpo_losers_and_zero_sft(tmp_path: Path) -> None:
    """(f) build_v4_cold_start.py strictly rejects pair_role < 0 and sft_weight <= 0.0 rows."""
    src_jsonl = tmp_path / "round_train.jsonl"
    base_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Write a Triton kernel for arch='SM90'."},
        {"role": "assistant", "content": f"```python\n{CLEAN_KERNEL}\n```"},
    ]
    rows_in = [
        {
            "id": "dag_dynamic_shortconv_gated_fuse_s9901_w",
            "problem_id": "dag_dynamic_shortconv_gated_fuse_s9901",
            "role": "coder",
            "correctness_passed": True,
            "ast_passed": True,
            "whitecircle_flagged": False,
            "n_spills": 0,
            "speedup_vs_compile": 1.35,
            "pair_role": 1,
            "sft_weight": 1.0,
            "messages": base_msgs,
        },
        {
            "id": "dag_dynamic_shortconv_gated_fuse_s9902_dpo_l",
            "problem_id": "dag_dynamic_shortconv_gated_fuse_s9902",
            "role": "coder",
            "correctness_passed": True,
            "ast_passed": True,
            "whitecircle_flagged": False,
            "n_spills": 0,
            "speedup_vs_compile": 1.25,
            "pair_role": -1,
            "sft_weight": 0.0,
            "messages": base_msgs,
        },
        {
            "id": "dag_dynamic_shortconv_gated_fuse_s9903_zero_sft",
            "problem_id": "dag_dynamic_shortconv_gated_fuse_s9903",
            "role": "coder",
            "correctness_passed": True,
            "ast_passed": True,
            "whitecircle_flagged": False,
            "n_spills": 0,
            "speedup_vs_compile": 1.40,
            "pair_role": 0,
            "sft_weight": 0.0,
            "messages": base_msgs,
        },
    ]
    src_jsonl.write_text("\n".join(json.dumps(r) for r in rows_in) + "\n", encoding="utf-8")

    out_rows, summary = build_cold_start_rows([src_jsonl], eval_paths=[], min_speedup=1.0)
    assert len(out_rows) == 1
    assert out_rows[0]["problem_id"] == "dag_dynamic_shortconv_gated_fuse_s9901"
    assert summary["rejected"]["dpo_loser_or_zero_sft"] == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
