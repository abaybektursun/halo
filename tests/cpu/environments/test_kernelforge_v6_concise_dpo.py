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
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    _MAX_DPO_LOSER_COMPLETION_CHARS,
    VerifiedReplayBuffer,
    _coder_conciseness_multiplier,
    _KernelForgeSelfDistillCollator,
    _KernelForgeSelfDistillTrainer,
    batches_to_self_distill_rows,
    order_rows_problem_grouped,
    role_stratified_energy_is_subsample,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import parse_args as bakeoff_parse_args

pytestmark = pytest.mark.cpu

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
    return CoderOutcome(
        coder_id=coder_id,
        slot_id=slot_id,
        turn=turn,
        layout_family="persistent_rowsweep",
        norm_group=("dag_dynamic_shortconv_gated_fuse_s1", "coder", turn),
        loss_weight=CODER_LOSS_WEIGHT,
        student_prompt=f"PREFIX\n[ROLE: CODER]\n[TURN: {turn}]\nslot={slot_id}\ncid={coder_id}",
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
    """Priority-1 pairs concise passing winner against truncated AST-fail loser (unclosed fence, NO_CODE_BLOCK,
    or >=900 reasoning), takes precedence over Priority-2, and skips non-truncated short AST syntax errors."""
    # (A) Unclosed code fence loser + Priority-2 verbose loser on same problem -> Priority-1 wins!
    c_win = _make_coder(coder_id="w_concise", slot_id="plan_0", speedup_vs_compile=1.18, n_spills=0)
    c_trunc_fence = _make_coder(
        coder_id="l_trunc_fence",
        slot_id="plan_1",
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
        slot_id="plan_2",
        reward=1.3,
        advantage=-0.1,
        sdpg_gate=0,
        ast_passed=True,
        correctness_passed=True,
        speedup_vs_compile=1.12,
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
        slot_id="plan_1",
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
        slot_id="plan_1",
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
        slot_id="plan_1",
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
    """Priority-2 pairs concise winner against verbose loser (diff >= 450 & loser_sp <= winner_sp + 0.05),
    allows identical kernel code with longer reasoning, respects forced_think_cap fallback, and yields to speedup DPO."""
    # (A) Priority-2 fires even when winner and loser emit IDENTICAL kernel code, differing only in reasoning length!
    c_w = _make_coder(coder_id="w_short", slot_id="plan_0", speedup_vs_compile=1.10, n_spills=0)
    c_l_same_code = _make_coder(
        coder_id="l_bloated",
        slot_id="plan_1",
        reward=1.55,
        advantage=-0.1,
        sdpg_gate=0,
        speedup_vs_compile=1.15,  # exact boundary: 1.10 + 0.05 = 1.15 -> ALLOWED!
        n_spills=0,
        code=CLEAN_KERNEL,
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

    # (C) Verbose trajectory is genuinely much faster (sp = 1.25 > 1.10 + 0.05) -> NOT penalized!
    c_l_faster = _make_coder(
        coder_id="l_faster",
        slot_id="plan_1",
        reward=1.9,
        advantage=-0.1,
        sdpg_gate=0,
        speedup_vs_compile=1.25,
        n_spills=0,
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
        slot_id="plan_2",
        reward=0.6,
        advantage=-0.7,
        sdpg_gate=0,
        speedup_vs_compile=0.72,
        n_spills=0,
        code=CLEAN_KERNEL.replace("BLOCK=1024", "BLOCK=256"),
    )
    c_trunc = _make_coder(
        coder_id="l_trunc",
        slot_id="plan_3",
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

    # (E) All winners hit forced_think_cap: <=850 chars falls back cleanly; >850 chars rejected!
    c_w_cap_ok = _make_coder(coder_id="w_cap_ok", slot_id="plan_0", speedup_vs_compile=0.92, n_spills=0)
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
    c_w1 = _make_coder(coder_id="w1", slot_id="plan_0", advantage=1.5, speedup_vs_compile=1.20, n_spills=0)
    c_l1 = _make_coder(
        coder_id="l1",
        slot_id="plan_1",
        reward=-0.9,
        advantage=-0.9,
        sdpg_gate=0,
        ast_passed=False,
        correctness_passed=False,
        speedup_vs_compile=0.0,
        completion="```python\nimport triton\n# truncated mid-kernel",
    )
    c_w2 = _make_coder(coder_id="w2", slot_id="plan_0", advantage=1.4, speedup_vs_compile=1.10, n_spills=0)
    c_l2 = _make_coder(
        coder_id="l2",
        slot_id="plan_1",
        reward=1.3,
        advantage=-0.1,
        sdpg_gate=0,
        speedup_vs_compile=1.08,
        n_spills=0,
    )
    raw_hist = {
        (c_w1.student_prompt, c_w1.completion): ("W" * 200, c_w1.completion, EOS_RAW_TMPL.format(r="W" * 200, c=c_w1.completion)),
        (c_w2.student_prompt, c_w2.completion): ("W" * 250, c_w2.completion, EOS_RAW_TMPL.format(r="W" * 250, c=c_w2.completion)),
        (c_l2.student_prompt, c_l2.completion): ("V" * 1300, c_l2.completion, EOS_RAW_TMPL.format(r="V" * 1300, c=c_l2.completion)),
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
        {"id": f"f_{i}", "problem_id": f"pf_{i}", "role": "coder", "turn": 0, "pair_role": 0, "advantage": 0.01, "confidence": 0.4}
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
        assert lp_l_after < lp_l_before, f"Expected truncated/verbose loser log-prob to drop: {lp_l_before} -> {lp_l_after}"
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
    assert _coder_conciseness_multiplier("a" * 1200, raw_eos, n_spills=0, forced_think_cap=False) == pytest.approx(1.00)
    assert _coder_conciseness_multiplier("a" * 1201, raw_eos, n_spills=0, forced_think_cap=False) == pytest.approx(0.75)
    assert _coder_conciseness_multiplier("a" * 200, raw_eos, n_spills=1, forced_think_cap=False) == pytest.approx(1.00)
    assert _coder_conciseness_multiplier("a" * 200, raw_eos, n_spills=0, forced_think_cap=True) == pytest.approx(1.00)
    assert _coder_conciseness_multiplier("a" * 200, raw_no_eos, n_spills=0, forced_think_cap=False) == pytest.approx(1.00)

    # End-to-end check inside batches_to_self_distill_rows at max 1.60x speed tier (no ceiling clipping!).
    c_concise = _make_coder(coder_id="c_concise", slot_id="plan_0", advantage=0.8, speedup_vs_compile=1.60, n_spills=0)
    c_neutral = _make_coder(coder_id="c_neutral", slot_id="plan_1", advantage=0.8, speedup_vs_compile=1.60, n_spills=0)
    c_verbose = _make_coder(coder_id="c_verbose", slot_id="plan_2", advantage=0.8, speedup_vs_compile=1.60, n_spills=0)
    c_capped = _make_coder(coder_id="c_capped", slot_id="NULL_PLAN", advantage=0.8, speedup_vs_compile=1.60, n_spills=0)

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
