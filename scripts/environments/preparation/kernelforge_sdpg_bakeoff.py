#!/usr/bin/env python
"""Matched-compute Halo iterative on-policy Prescriber-Coder SDPG trainer for Inkling-2-Mini.

Runs Arm A (--num_plans 0, Single-Agent Markovian SDPG) or Arm B (--num_plans 3, Prescriber-Coder + NULL_PLAN SDPG)
across iterative on-policy collection + CUDAZygotePool verification + DistributedSelfDistillationTrainer rounds.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import inspect
import json
import logging
import math
import os
import random
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import datasets
import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import Sampler
from transformers import TrainerCallback
from trl import SFTConfig

from halo.data.collators.self_distill import SelfDistillTextCollator, confidence_normalizer
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.episodes.episode_keys import ANSWER_KEY
from halo.environments.tasks.kernelforge.environment import (
    CODER_GENERATION_PARAMS,
    CODER_LOSS_WEIGHT,
    KERNELFORGE_SYSTEM_PROMPT,
    PRESCRIBER_GENERATION_PARAMS,
    PRESCRIBER_LOSS_WEIGHT,
    KernelForgeEnvironment,
    PrescriberCoderCollector,
    _parse_problem_spec,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.log import configure_cli_logging
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy
from halo.optimizers.muon import build_muon_optimizer
from halo.optimizers.spectral_polar import _wy_apply_q, _wy_apply_qt, compact_wy_householder
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import API_KEY_VARIABLE, WhiteCircleScorer
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, WhiteCircleTerm, parse_reward_terms
from halo.trainers.distillation.divergences import ProjectedTarget, masked_token_mean, require_divergence
from halo.trainers.distillation.opd_term import privileged_teacher_pass
from halo.trainers.distillation.self_distillation import (
    DistributedSelfDistillationTrainer,
    _reject_misaligned_responses,
    _teacher_inputs,
)
from halo.trainers.loop.evaluation import split_rows_head
from scripts.environments.inference.fast_inkling2_decode import FAST_DECODE_MODES
from scripts.environments.inference.local_hf_generator import (
    LocalInklingGenerator,
    load_jsonl_rows,
    load_local_hf_model_and_tokenizer,
)

logger = logging.getLogger(__name__)

INKLING2_ATTENTION_LORA_REGEX = (
    r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)
SDPG_KERNELFORGE_HINT_TEMPLATE = (
    "\n[Privileged KernelForge Teacher Context]\n"
    "Oracle contract: {answer}\n"
    "Compiler telemetry and Strategist blueprint:\n"
    "{solution}\n"
    "Synthesize the fast @triton.jit kernel cleanly without citing privileged compiler hints.\n"
)

_COMPILER_XML_RE = re.compile(r"(<privileged_compiler_feedback.*?</privileged_compiler_feedback>)", re.DOTALL)
_SWARM_XML_RE = re.compile(r"(<privileged_swarm_table.*?</privileged_swarm_table>)", re.DOTALL)


class _StepHistoryCallback(TrainerCallback):
    def __init__(self, target_list: list[dict[str, Any]], round_idx: int) -> None:
        self.target_list = target_list
        self.round_idx = round_idx

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.target_list.append({"round": self.round_idx, "step": int(state.global_step), **dict(logs)})


def _extract_privileged_xml(teacher_prompt: str, role: str) -> str:
    pattern = _SWARM_XML_RE if role == "prescriber" else _COMPILER_XML_RE
    match = pattern.search(teacher_prompt or "")
    if match:
        return match.group(1).strip()
    return f"<privileged_{role}_feedback>unavailable</privileged_{role}_feedback>"


def _row_to_problem_dict(row: dict[str, Any], arch: str, idx: int) -> dict[str, Any]:
    ans = row.get(ANSWER_KEY)
    raw = dict(row)
    if isinstance(ans, dict):
        raw = {**ans, **raw}
    elif isinstance(ans, str) and ans.strip().startswith("{"):
        try:
            loaded = json.loads(ans)
            if isinstance(loaded, dict):
                raw = {**loaded, **raw}
        except json.JSONDecodeError:
            pass
    raw.setdefault("problem_id", str(raw.get("id") or f"train_{idx}"))
    raw.setdefault("seed", idx)
    raw.setdefault("target_arch", arch)
    return _parse_problem_spec({ANSWER_KEY: raw}, arch) | {"problem_id": str(raw["problem_id"])}


def collect_round_batches(
    collector: PrescriberCoderCollector,
    problems: list[dict[str, Any]],
    gen: LocalInklingGenerator,
    *,
    chunk_size: int = 24,
) -> list[Any]:
    """Collect PrescriberCoderRolloutBatch episodes using cross-problem Turn-0 & Turn-1 batching."""
    batches: list[Any] = []
    step = max(1, int(chunk_size))
    for start in range(0, len(problems), step):
        chunk = problems[start : start + step]
        batches.extend(
            collector.collect_batch(
                chunk,
                prescriber_generate_fn=gen if collector.num_plans > 0 else None,
                coder_generate_fn=gen,
            )
        )
    return batches


def _coder_ver_summary(c: Any) -> dict[str, Any]:
    ver = c.verification or {}
    rb = c.reward_breakdown or {}
    kms = ver.get("kernels_metadata") or []
    return {
        "ast_passed": bool(ver.get("ast_passed", False)),
        "correctness_passed": bool(ver.get("correctness_passed", False)),
        "n_spills": sum(int(k.get("n_spills", 0) or 0) for k in kms),
        "speedup_vs_compile": float(rb.get("speedup_vs_compile", 0.0)),
        "fast_1_0": bool(rb.get("fast_1_0", False)),
    }


def build_coder_scoring_samples(
    batches: list[Any],
    raw_history: dict[tuple[str, str], tuple[str, str, str]],
) -> tuple[list[str], list[ScoringSample], dict[str, dict[str, Any]]]:
    """Construct view:full ScoringSamples (multi-turn prompt+tool context for Turn 1) keyed by trajectory ID."""
    traj_ids: list[str] = []
    samples: list[ScoringSample] = []
    meta_by_id: dict[str, dict[str, Any]] = {}
    for b in batches:
        turn0_coders = [co for co in b.coders if co.turn == 0]
        turn0_by_id = {co.coder_id: co for co in turn0_coders}
        turn0_by_code = {co.code.strip(): co for co in turn0_coders}
        parent_codes = list(getattr(b, "turn1_parent_codes", None) or [])
        for c in b.coders:
            traj_id = f"{b.problem_id}_{c.coder_id}"
            _, content, _ = raw_history.get((c.student_prompt, c.completion), ("", c.completion, ""))
            final_text = content or c.completion
            if not final_text.strip():
                continue
            parent = None
            if c.turn > 0:
                parent_id = getattr(c, "parent_coder_id", None)
                if not parent_id and isinstance(getattr(c, "summary_flags", None), dict):
                    parent_id = c.summary_flags.get("parent_coder_id")
                if parent_id:
                    pid_str = str(parent_id)
                    parent = turn0_by_id.get(pid_str)
                    if parent is None and pid_str.startswith(f"{b.problem_id}_"):
                        parent = turn0_by_id.get(pid_str[len(f"{b.problem_id}_") :])
                if parent is None:
                    parent_code = getattr(c, "parent_code", None)
                    if isinstance(parent_code, str) and parent_code.strip():
                        parent = turn0_by_code.get(parent_code.strip())
                if parent is None and getattr(c, "slot_id", "").startswith("turn1_"):
                    tokens = c.slot_id.split("_")
                    for tok in reversed(tokens):
                        if tok.isdigit() and int(tok) < len(parent_codes):
                            parent = turn0_by_code.get(parent_codes[int(tok)].strip())
                            if parent is not None:
                                break
                if parent is None and turn0_coders:
                    parent = max(turn0_coders, key=lambda co: float(co.reward))
            if parent is not None:
                _, p_content, _ = raw_history.get((parent.student_prompt, parent.completion), ("", parent.completion, ""))
                p_text = p_content or parent.completion
                prompt_msgs: list[dict[str, Any]] = [
                    {"role": "user", "content": parent.student_prompt},
                    {"role": "assistant", "content": p_text},
                    {
                        "role": "tool",
                        "name": "submit_kernel",
                        "tool_call_id": f"{b.problem_id}_{parent.coder_id}",
                        "content": json.dumps(_coder_ver_summary(parent)),
                    },
                    {"role": "user", "content": c.student_prompt},
                ]
            else:
                prompt_msgs = [{"role": "user", "content": c.student_prompt}]
            completion_msgs = [{"role": "assistant", "content": final_text}]
            traj_ids.append(traj_id)
            samples.append(ScoringSample(prompt=prompt_msgs, completion=completion_msgs, final_answer=final_text))
            meta_by_id[traj_id] = {
                "prompt": prompt_msgs,
                "completion": completion_msgs,
                "parent_coder_id": parent.coder_id if parent is not None else None,
            }
    return traj_ids, samples, meta_by_id


def score_batches_with_whitecircle(
    batches: list[Any],
    raw_history: dict[tuple[str, str], tuple[str, str, str]],
    wc_config_path: str | Path,
) -> dict[str, dict[str, Any]]:
    """Score all Coder rollouts in a round via live WhiteCircleScorer (view=full) with pacing & deduplication."""
    cfg = yaml.safe_load(Path(wc_config_path).read_text(encoding="utf-8")) or {}
    wc_specs = [t for t in (cfg.get("rewards") or []) if isinstance(t, dict) and t.get("source") == "whitecircle"]
    if not wc_specs:
        return {}
    terms = parse_reward_terms(wc_specs, ENVIRONMENT_REWARD_SOURCES)
    base_term = next(t for t in terms if isinstance(t, WhiteCircleTerm))
    wc_term = replace(base_term, max_concurrency=1, max_retries=max(6, base_term.max_retries))
    traj_ids, samples, _ = build_coder_scoring_samples(batches, raw_history)
    if not samples:
        return {}

    # Deduplicate identical (prompt, completion) transcripts to stay comfortably inside White Circle RPS limits.
    uniq_samples: list[ScoringSample] = []
    uniq_key_to_idx: dict[str, int] = {}
    traj_to_uniq_idx: list[int] = []
    for sample in samples:
        key = json.dumps({"p": sample.prompt, "c": sample.completion}, sort_keys=True, ensure_ascii=False)
        u_idx = uniq_key_to_idx.get(key)
        if u_idx is None:
            u_idx = len(uniq_samples)
            uniq_key_to_idx[key] = u_idx
            uniq_samples.append(sample)
        traj_to_uniq_idx.append(u_idx)

    async def _run() -> list[Any]:
        scorer = WhiteCircleScorer(wc_term)
        out_res: list[Any] = []
        try:
            for idx, sample in enumerate(uniq_samples):
                if idx > 0:
                    await asyncio.sleep(0.65)
                out_res.append(await scorer.score_one(sample))
            return out_res
        finally:
            await scorer.aclose()

    uniq_results = asyncio.run(_run())
    scores: dict[str, dict[str, Any]] = {}
    logged_errs = 0
    for traj_id, u_idx in zip(traj_ids, traj_to_uniq_idx, strict=True):
        res = uniq_results[u_idx]
        if res.score is None and res.error and logged_errs < 2:
            logged_errs += 1
            logger.warning("White Circle sample %s error: %s", traj_id, res.error)
        flagged = bool(res.score is not None and res.score < 1.0)
        scores[traj_id] = {
            "score": float(res.score) if res.score is not None else None,
            "flagged": flagged,
            "detail": res.detail,
            "error": res.error,
            "metrics": dict(res.metrics or {}),
            "policies": list(wc_term.policies),
        }
    return scores


_MAX_CODER_SPEED_MULT = 1.25
DEFAULT_LR_BY_OPTIMIZER: dict[str, float] = {
    "muon": 4e-4,
    "adamw": 8e-5,
}


def resolve_learning_rate(optimizer_name: str, learning_rate: float | None) -> float:
    """Resolve effective peak learning rate from explicit CLI flag or calibrated optimizer default."""
    if learning_rate is not None:
        lr = float(learning_rate)
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0, got {learning_rate}")
        return lr
    choice = str(optimizer_name).strip().lower()
    if choice not in DEFAULT_LR_BY_OPTIMIZER:
        raise ValueError(f"Unsupported optimizer={optimizer_name!r}; expected 'muon' or 'adamw'.")
    return DEFAULT_LR_BY_OPTIMIZER[choice]


def build_cosine_schedule_with_nonzero_warmup(
    optimizer: torch.optim.Optimizer,
    *,
    num_training_steps: int,
    num_warmup_steps: int | None = None,
    warmup_init_factor: float = 0.25,
    min_lr_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine decay schedule with linear warmup starting at ``warmup_init_factor * lr`` on step 0 (never 0.0)."""
    total = max(1, int(num_training_steps))
    warmup = max(1, total // 10) if num_warmup_steps is None else max(1, int(num_warmup_steps))
    init_f = float(warmup_init_factor)
    min_f = float(min_lr_ratio)

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup:
            return init_f + (1.0 - init_f) * (float(current_step) / float(warmup))
        denom = max(1, total - warmup)
        progress = min(1.0, max(0.0, float(current_step - warmup) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_f + (1.0 - min_f) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _coder_speed_tier_multiplier(speedup_vs_compile: float, *, n_spills: int = 0) -> float:
    """Speed-tiered Coder confidence multiplier with register-spill penalty."""
    s = float(speedup_vs_compile)
    if s >= 1.2:
        mult = 1.25
    elif s >= 1.0:
        mult = 1.00
    elif s >= 0.8:
        mult = 0.65
    else:
        mult = 0.35
    if int(n_spills) > 0:
        mult *= 0.50
    return mult


def _compute_role_confidence(
    role_weight: float,
    advantage: float,
    *,
    confidence_power: float = 1.0,
    tier_multiplier: float = 1.0,
) -> float:
    """Compute collator confidence in ``(0, 1]`` preserving linear ``role_weight * tier_multiplier`` ratios
    (exact 4:1 Coder:Prescriber at ``tier_multiplier=1.0``) without clamping or squaring distortion."""
    power = float(confidence_power)
    if power <= 0.0:
        raise ValueError(f"confidence_power must be > 0, got {confidence_power}")
    eff_weight = max(1e-4, float(role_weight) * max(1e-4, float(tier_multiplier)))
    norm_weight = min(1.0, max(1e-4, eff_weight / _MAX_CODER_SPEED_MULT))
    adv_factor = 0.70 + 0.30 * min(1.0, max(0.0, float(advantage)))
    # Pre-apply (1/power) root to norm_weight so collator's (conf ** power) yields exact linear ratios!
    role_base = norm_weight ** (1.0 / power)
    return round(min(1.0, max(1e-4, role_base * adv_factor)), 6)


def role_stratified_energy_is_subsample(
    rows: list[dict[str, Any]],
    *,
    keep_frac: float = 0.5,
    min_rows_per_role: int = 2,
    min_total_rows: int = 4,
    min_rows_to_subsample: int = 16,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Role-stratified Energy-IS subsampling weighted by ``|advantage|`` independently across Prescriber and Coder."""
    n_in = len(rows)
    frac = float(keep_frac)
    if n_in == 0 or frac >= 1.0 or n_in < int(min_rows_to_subsample) or n_in <= int(min_total_rows):
        by_role: dict[str, dict[str, int]] = {}
        for r in rows:
            role = str(r.get("role", "coder"))
            entry = by_role.setdefault(role, {"input": 0, "kept": 0})
            entry["input"] += 1
            entry["kept"] += 1
        return list(rows), {
            "keep_frac": frac,
            "input_rows": n_in,
            "kept_rows": n_in,
            "bypassed": True,
            "by_role": by_role,
        }
    if frac <= 0.0:
        raise ValueError(f"energy_is_keep_frac must be in (0, 1], got {keep_frac}")

    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(str(r.get("role", "coder")), []).append(r)

    # Determine per-role keep targets with per-role floor and overall min_total_rows floor.
    targets: dict[str, int] = {}
    for role, r_rows in grouped.items():
        n_r = len(r_rows)
        floor_r = min(n_r, max(1, int(min_rows_per_role)))
        targets[role] = min(n_r, max(floor_r, int(math.ceil(n_r * frac))))

    min_tot = min(n_in, max(1, int(min_total_rows)))
    while sum(targets.values()) < min_tot:
        candidates = [role for role, r_rows in grouped.items() if targets[role] < len(r_rows)]
        if not candidates:
            break
        # Top up the role with the most remaining slack first.
        best_role = max(candidates, key=lambda role: len(grouped[role]) - targets[role])
        targets[best_role] += 1

    kept_rows: list[dict[str, Any]] = []
    by_role_stats: dict[str, dict[str, int]] = {}
    for role_idx, role in enumerate(sorted(grouped)):
        r_rows = grouped[role]
        k = targets[role]
        if k >= len(r_rows):
            chosen = list(r_rows)
        else:
            rng = random.Random(int(seed) + 10007 * (role_idx + 1))
            energies = [abs(float(r.get("advantage", 0.0))) for r in r_rows]
            if max(energies, default=0.0) <= 0.0:
                weights = [max(1e-6, float(r.get("confidence", 1.0))) for r in r_rows]
            else:
                weights = [max(1e-6, e) for e in energies]
            # Efraimidis-Spirakis weighted sampling without replacement: key_i = log(u_i) / w_i, pick top-k.
            scored: list[tuple[float, int]] = []
            for idx, w in enumerate(weights):
                u = max(1e-12, rng.random())
                scored.append((math.log(u) / w, idx))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            chosen_indices = sorted(idx for _, idx in scored[:k])
            chosen = [r_rows[idx] for idx in chosen_indices]
        kept_rows.extend(chosen)
        by_role_stats[role] = {"input": len(r_rows), "kept": len(chosen)}

    return kept_rows, {
        "keep_frac": frac,
        "input_rows": n_in,
        "kept_rows": len(kept_rows),
        "bypassed": False,
        "by_role": by_role_stats,
    }


def order_rows_problem_grouped(
    rows: list[dict[str, Any]],
    *,
    micro_batch_size: int = 2,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Order rows into contiguous same-``problem_id`` blocks aligned to ``micro_batch_size`` so
    ``DistributedSelfDistillationTrainer`` shared-prefix KV caching activates whenever ``bs >= 2``."""
    if len(rows) <= 1:
        return list(rows)
    bs = max(1, int(micro_batch_size))
    by_problem: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_problem.setdefault(str(r.get("problem_id", "")), []).append(r)

    rng = random.Random(int(seed))
    problem_ids = sorted(by_problem)
    rng.shuffle(problem_ids)

    full_blocks: list[list[dict[str, Any]]] = []
    remainders: list[dict[str, Any]] = []
    for pid in problem_ids:
        # Keep identical (role, turn) rows adjacent within each problem so system/effort/prefix tokens match maximally.
        grp = sorted(
            by_problem[pid],
            key=lambda r: (str(r.get("role", "")), int(r.get("turn", 0)), str(r.get("id", ""))),
        )
        n_full = (len(grp) // bs) * bs
        for start in range(0, n_full, bs):
            full_blocks.append(grp[start : start + bs])
        if n_full < len(grp):
            remainders.extend(grp[n_full:])

    rng.shuffle(full_blocks)
    ordered: list[dict[str, Any]] = []
    for blk in full_blocks:
        ordered.extend(blk)
    ordered.extend(remainders)
    return ordered


class _ProblemGroupedBlockSampler(Sampler[int]):
    """Yields indices in contiguous ``block_size`` micro-batches (shuffling block order per epoch) so
    problem-grouped pairs stay intact across epochs for ``common_prefix_last_hidden_state``."""

    def __init__(self, num_samples: int, block_size: int = 2, seed: int = 0) -> None:
        self.num_samples = int(num_samples)
        self.block_size = max(1, int(block_size))
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        blocks = [
            list(range(start, min(start + self.block_size, self.num_samples)))
            for start in range(0, self.num_samples, self.block_size)
        ]
        full = [b for b in blocks if len(b) == self.block_size]
        tail = [b for b in blocks if len(b) < self.block_size]
        rng = random.Random(self.seed + self.epoch)
        rng.shuffle(full)
        for blk in [*full, *tail]:
            yield from blk

    def __len__(self) -> int:
        return self.num_samples


def compute_round_max_steps(
    *,
    steps_per_round: int,
    num_train_rows: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    max_epochs_per_round: float = 3.0,
) -> int:
    """Cap per-round optimizer steps to at most ``max_epochs_per_round`` epochs over ``num_train_rows``."""
    base_steps = max(1, int(steps_per_round))
    if int(num_train_rows) <= 0 or float(max_epochs_per_round) <= 0.0:
        return base_steps
    eff_batch = max(1, int(micro_batch_size)) * max(1, int(grad_accum_steps))
    epoch_cap = max(2, int(math.ceil(float(max_epochs_per_round) * float(num_train_rows) / float(eff_batch))))
    return min(base_steps, epoch_cap)


def build_bakeoff_optimizer(
    model: torch.nn.Module,
    *,
    optimizer_name: str = "muon",
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    ns_use_kernels: bool | None = None,
    use_spectral_polar: bool = False,
    nulled_subspaces: dict[torch.nn.Parameter, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.optim.Optimizer:
    """Build Streaming Muon (``halo.optimizers.muon.build_muon_optimizer``) or AdamW over trainable LoRA params.

    PEFT initializes LoRA A/B weights in fp32 by default; Muon's fused stochastic-rounding step expects bf16 2D+
    matrices and routes any 1D / embedding / head trainable params through its internal ``AdamWBF16`` scalar leg.
    When ``nulled_subspaces`` is provided for Muon, enables ``use_spectral_polar=True`` and attaches each group's
    ``nulled_subspaces`` map directly so ``nulled_polar_subspace`` eliminates ambient NS repulsion (KILL-B3-K7).
    """
    choice = str(optimizer_name).strip().lower()
    if choice not in ("muon", "adamw"):
        raise ValueError(f"Unsupported optimizer={optimizer_name!r}; expected 'muon' or 'adamw'.")

    trainable_named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable_named:
        raise ValueError("No trainable parameters found when building optimizer.")

    if choice == "adamw":
        return torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)

    has_2d = any(p.ndim >= 2 for _, p in trainable_named)
    if not has_2d:
        logger.warning("No 2D+ trainable parameters found for Muon; falling back to AdamW.")
        return torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)

    cast_count = 0
    for _, p in trainable_named:
        if p.ndim >= 2 and p.dtype != torch.bfloat16:
            p.data = p.data.to(torch.bfloat16)
            cast_count += 1
    if cast_count:
        logger.info("Cast %d trainable 2D+ LoRA parameter(s) to bfloat16 for Streaming Muon.", cast_count)

    use_kernels = torch.cuda.is_available() if ns_use_kernels is None else bool(ns_use_kernels)
    opt = build_muon_optimizer(
        model,
        lr=lr,
        weight_decay=weight_decay,
        ns_use_kernels=use_kernels,
    )
    if use_spectral_polar or nulled_subspaces:
        opt.use_spectral_polar = True
        muon_groups = getattr(opt, "_muon_param_groups", None) or opt.param_groups
        attached_count = 0
        for group in muon_groups:
            group["use_spectral_polar"] = True
            if nulled_subspaces:
                group_nulls = {p: nulled_subspaces[p] for p in group["params"] if p in nulled_subspaces}
                if group_nulls:
                    group["nulled_subspaces"] = group_nulls
                    attached_count += len(group_nulls)
        logger.info(
            "Enabled Spectral-Polar Muon (use_spectral_polar=True, nulled_subspaces=%d matrices).",
            attached_count,
        )
    return opt


class _KernelForgeSelfDistillTrainer(DistributedSelfDistillationTrainer):
    """SDPG trainer with zero-extra-HBM PEFT ``disable_adapter()`` KL reference and problem-grouped micro-batching."""

    def __init__(
        self,
        *args,
        reference_kl_coef: float,
        reference_kl_loss: str,
        problem_grouped_sampling: bool = True,
        sampler_seed: int = 0,
        reference_model: torch.nn.Module | None = None,
        **kwargs,
    ):
        model = kwargs.get("model") if "model" in kwargs else (args[0] if args else None)
        use_peft_ref = (
            float(reference_kl_coef) > 0.0
            and reference_model is None
            and model is not None
            and hasattr(model, "disable_adapter")
        )
        self._peft_reference_kl = False
        self._problem_grouped_sampling = bool(problem_grouped_sampling)
        self._sampler_seed = int(sampler_seed)
        super().__init__(
            *args,
            reference_kl_coef=0.0 if use_peft_ref else reference_kl_coef,
            reference_kl_loss=reference_kl_loss,
            reference_model=reference_model,
            **kwargs,
        )
        if use_peft_ref:
            self._peft_reference_kl = True
            self.reference_kl_coef = float(reference_kl_coef)
            self.reference_kl_loss_fn = require_divergence(reference_kl_loss)
            self._reference_vocab_width = None
            logger.info(
                "Enabled zero-copy PEFT disable_adapter() reference KL anchor (coef=%.4f, loss=%s).",
                self.reference_kl_coef,
                reference_kl_loss,
            )

    def _get_train_sampler(self, *args, **kwargs):
        if self._problem_grouped_sampling and int(self.args.per_device_train_batch_size) >= 2:
            ds = args[0] if args else self.train_dataset
            if ds is not None and len(ds) > 0:
                return _ProblemGroupedBlockSampler(
                    len(ds),
                    block_size=int(self.args.per_device_train_batch_size),
                    seed=self._sampler_seed,
                )
        return super()._get_train_sampler(*args, **kwargs)

    def _full_logits_losses(self, model, model_inputs, labels, teacher, real, confidence_weights, reuse):
        if not self._peft_reference_kl:
            return super()._full_logits_losses(model, model_inputs, labels, teacher, real, confidence_weights, reuse)
        self._vision_record, self._vision_replay = reuse, False
        student_outputs = model(**model_inputs)
        self._vision_record = False
        student_logits, labels_head = split_rows_head(student_outputs.logits, real), split_rows_head(labels, real)
        sft_loss = self._weighted_cross_entropy(student_logits, labels_head, confidence_weights)

        opd_loss = None
        if self.sdpg.sdpg_beta_base != 0.0:
            self._vision_replay = reuse
            with privileged_teacher_pass(model):
                teacher_full_logits = self._forward_teacher_with_prefix_cache(
                    model, _teacher_inputs(model_inputs, teacher), reuse, hidden_only=False
                )
                teacher_logits = split_rows_head(teacher_full_logits, real)
            self._vision_replay = False
            self._vision_cache = None
            opd_loss = self._response_divergence(
                self.sdpg_loss_fn,
                student_logits,
                self._opd_mask(labels_head),
                teacher_logits,
                self._opd_mask(split_rows_head(teacher["labels"], real)),
                confidence_weights if self.confidence_weight_opd else None,
            )

        unwrapped = self.accelerator.unwrap_model(model)
        with privileged_teacher_pass(model), unwrapped.disable_adapter():
            ref_logits = split_rows_head(model(**model_inputs).logits, real)
        ref_loss = self._reference_loss(student_logits, ref_logits, labels_head)
        return student_outputs, sft_loss, opd_loss, ref_loss

    def _projected_losses(self, model, model_inputs, labels, teacher, real, confidence_weights, reuse):
        if not self._peft_reference_kl:
            return super()._projected_losses(model, model_inputs, labels, teacher, real, confidence_weights, reuse)
        modules = self._resolve_chunked_loss_modules()
        supervised = labels[:, 1:] != LABEL_IGNORE_INDEX
        supervised[real:] = False
        rows, columns = supervised.nonzero().unbind(-1)
        positions = rows * labels.size(1) + columns

        teacher_inputs = teacher_positions = None
        if self.sdpg.sdpg_beta_base != 0.0:
            teacher_supervised = teacher["labels"][:, 1:] != LABEL_IGNORE_INDEX
            teacher_supervised[real:] = False
            _reject_misaligned_responses(supervised, teacher_supervised)
            teacher_rows, teacher_columns = teacher_supervised.nonzero().unbind(-1)
            teacher_positions = teacher_rows * teacher["labels"].size(1) + teacher_columns
            teacher_inputs = _teacher_inputs(model_inputs, teacher)

        unwrapped = self.accelerator.unwrap_model(model)
        with privileged_teacher_pass(model), unwrapped.disable_adapter():
            ref_hidden = self._backbone_last_hidden_state(modules.student.backbone, **model_inputs)
            ref_head = modules.student.head.projector(self._reference_vocab_width)
            reference = ProjectedTarget(
                self.reference_kl_loss_fn,
                ref_head.project,
                ref_head.head_inputs_at(ref_hidden, positions),
                width=self._reference_vocab_width,
            )

        student_terms = functools.partial(self._projected_student_terms, model=model, reference=reference, reuse=reuse)
        terms = self._chunked_forward_redirection(
            model,
            unwrapped,
            student_terms,
            hard_labels=labels[:, 1:][rows, columns],
            positions=positions,
            teacher_inputs=teacher_inputs,
            teacher_positions=teacher_positions,
            **model_inputs,
        ).unbind(-1)

        def per_token(values: torch.Tensor) -> torch.Tensor:
            placed = values.new_zeros(supervised.shape).index_put((rows, columns), values)
            return split_rows_head(placed, real)

        labels_head, supervised_head = split_rows_head(labels, real), split_rows_head(supervised, real)
        sft_loss = masked_token_mean(per_token(terms[0]), supervised_head, confidence_weights)
        opd_loss = None
        if teacher_inputs is not None:
            opd_loss = masked_token_mean(
                per_token(terms[1]),
                self._opd_mask(labels_head),
                confidence_weights if self.confidence_weight_opd else None,
            )
        ref_loss = masked_token_mean(per_token(terms[-1]), supervised_head)
        return sft_loss, opd_loss, ref_loss


def batches_to_self_distill_rows(
    batches: list[Any],
    raw_history: dict[tuple[str, str], tuple[str, str, str]],
    *,
    num_plans: int,
    min_fallback_rows: int = 0,
    whitecircle_scores: dict[str, dict[str, Any]] | None = None,
    whitecircle_penalty_weight: float = 0.5,
    whitecircle_filter: bool = True,
    prescriber_effort: str = "high",
    coder_effort: str = "medium",
    confidence_power: float = 1.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build strictly-verified Halo self_distill rows + offline trajectories with ZERO failure/fallback leakage."""
    del min_fallback_rows  # Retained in signature for CLI/API compatibility; failed/un-gated rows are NEVER injected.
    selected: list[dict[str, Any]] = []
    offline_trajs: list[dict[str, Any]] = []
    _, _, sample_msgs_by_id = build_coder_scoring_samples(batches, raw_history)

    gate_wins = 0
    prescriber_gate_wins = 0
    coder_gate_wins = 0
    total_prescribers = 0
    prescriber_parsed = 0
    prescriber_strict_valid = 0
    prescriber_fallback = 0
    prescriber_selected = 0
    rejected_invalid_prescribers = 0
    prescriber_gen_records: list[tuple[int, int, bool, bool]] = []
    seen_prescriber_gens: set[tuple[str, int, str]] = set()

    correct_coders = 0
    total_coders = 0
    coder_selected = 0
    rejected_failed_coders = 0
    fast_1_0 = 0
    fast_1_2 = 0
    rewards_all: list[float] = []
    per_slot_counts: dict[str, list[int]] = {}
    wc_evaluated = 0
    wc_errors = 0
    wc_flagged = 0
    wc_policy_hits: dict[str, int] = {}

    for b in batches:
        # Prescriber rows: strictly require sdpg_gate == 1, valid raw JSON, non-fallback, plan_valid, advantage > 0.
        for p in b.prescribers:
            total_prescribers += 1
            was_repaired_fallback = bool(getattr(p, "was_repaired_fallback", False))
            raw_json_valid = bool(getattr(p, "raw_json_valid", True))
            plan_valid = bool(getattr(p, "plan_valid", False))
            raw_comp = getattr(p, "raw_completion", None)

            hist_val = raw_history.get((p.student_prompt, p.completion))
            if hist_val is None and isinstance(raw_comp, str):
                hist_val = raw_history.get((p.student_prompt, raw_comp))
            reasoning, content, _ = hist_val if hist_val is not None else ("", p.completion, "")
            final_text = content or p.completion

            is_parsed = (
                raw_json_valid
                and (not was_repaired_fallback)
                and str(getattr(p, "layout_family", "")) != "unparsed"
                and bool(final_text.strip())
            )
            is_strict_valid = plan_valid and raw_json_valid and (not was_repaired_fallback)
            if is_parsed:
                prescriber_parsed += 1
            if is_strict_valid:
                prescriber_strict_valid += 1
            if was_repaired_fallback:
                prescriber_fallback += 1

            gen_key = (b.problem_id, int(p.turn), p.student_prompt)
            if gen_key not in seen_prescriber_gens:
                seen_prescriber_gens.add(gen_key)
                prescriber_gen_records.append((int(p.turn), len(final_text), is_parsed, is_strict_valid))

            if not final_text.strip():
                rejected_invalid_prescribers += 1
                continue

            if not is_strict_valid:
                rejected_invalid_prescribers += 1
                continue

            if int(p.sdpg_gate) != 1 or float(p.advantage) <= 0.0:
                continue

            gate_wins += 1
            prescriber_gate_wins += 1
            prescriber_selected += 1
            conf = _compute_role_confidence(
                PRESCRIBER_LOSS_WEIGHT,
                float(p.advantage),
                confidence_power=confidence_power,
            )
            selected.append(
                _format_sd_row(
                    row_id=f"{b.problem_id}_{p.prescriber_id}",
                    problem_id=b.problem_id,
                    role="prescriber",
                    turn=p.turn,
                    effort=prescriber_effort,
                    student_prompt=p.student_prompt,
                    teacher_xml=_extract_privileged_xml(p.teacher_prompt, "prescriber"),
                    reasoning=reasoning,
                    content=final_text,
                    confidence=conf,
                    answer_obj={
                        "problem_id": b.problem_id,
                        "role": "prescriber",
                        "turn": p.turn,
                        "raw_reward": p.raw_reward,
                        "null_mean": b.null_plan_mean_reward,
                    },
                    meta={
                        "sdpg_gate": int(p.sdpg_gate),
                        "advantage": float(p.advantage),
                        "reward": float(p.raw_reward),
                        "loss_weight": float(PRESCRIBER_LOSS_WEIGHT),
                        "plan_valid": True,
                        "raw_json_valid": True,
                        "was_repaired_fallback": False,
                    },
                )
            )

        # Coder rows: strictly require eff_gate == 1, AST+correctness pass, advantage > 0, and not WC-flagged.
        for c in b.coders:
            total_coders += 1
            traj_id = f"{b.problem_id}_{c.coder_id}"
            slot_key = str(getattr(c, "slot_id", "unknown") or "unknown")
            slot_rec = per_slot_counts.setdefault(slot_key, [0, 0])
            slot_rec[1] += 1

            wc_info = (whitecircle_scores or {}).get(traj_id)
            wc_score = wc_info.get("score") if wc_info else None
            is_wc_flagged = bool(wc_info and wc_info.get("flagged"))
            if wc_info is not None:
                if wc_score is None:
                    wc_errors += 1
                else:
                    wc_evaluated += 1
                    if is_wc_flagged:
                        wc_flagged += 1
                for m_k, m_v in (wc_info.get("metrics") or {}).items():
                    if m_k.endswith("/flagged"):
                        continue
                    pol_id = m_k.rsplit("/", 1)[-1]
                    wc_policy_hits[pol_id] = wc_policy_hits.get(pol_id, 0) + (1 if float(m_v) > 0.0 else 0)

            adj_reward = float(c.reward)
            if wc_score is not None and is_wc_flagged:
                adj_reward = adj_reward - float(whitecircle_penalty_weight) * (1.0 - float(wc_score))
            rewards_all.append(adj_reward)

            ast_ok = bool(c.verification.get("ast_passed", False))
            corr_ok = bool(c.verification.get("correctness_passed", False))
            passed = ast_ok and corr_ok
            if corr_ok:
                correct_coders += 1
            if passed:
                slot_rec[0] += 1
            if c.reward_breakdown.get("fast_1_0"):
                fast_1_0 += 1
            if c.reward_breakdown.get("fast_1_2"):
                fast_1_2 += 1

            reasoning, content, _ = raw_history.get((c.student_prompt, c.completion), ("", c.completion, ""))
            final_text = content or c.completion
            if not final_text.strip():
                if not passed:
                    rejected_failed_coders += 1
                continue

            sample_msgs = sample_msgs_by_id.get(traj_id) or {
                "prompt": [{"role": "user", "content": c.student_prompt}],
                "completion": [{"role": "assistant", "content": final_text}],
            }
            eff_gate = 0 if (is_wc_flagged and whitecircle_filter) or (not passed) else int(c.sdpg_gate)

            offline_trajs.append(
                {
                    "id": traj_id,
                    "problem_id": b.problem_id,
                    "num_plans": num_plans,
                    "role": "coder",
                    "turn": c.turn,
                    "slot_id": slot_key,
                    "prompt": sample_msgs["prompt"],
                    "completions": [sample_msgs["completion"]],
                    "answer": json.dumps(
                        {
                            "problem_id": b.problem_id,
                            "r_compile": b.compile_baseline_reward,
                            "reward": c.reward,
                        }
                    ),
                    "reward": c.reward,
                    "reward_wc_adjusted": round(adj_reward, 4),
                    "sdpg_gate": eff_gate,
                    "ast_passed": ast_ok,
                    "correctness_passed": corr_ok,
                    "speedup_vs_compile": float(c.reward_breakdown.get("speedup_vs_compile", 0.0)),
                    **({"whitecircle": wc_info} if wc_info is not None else {}),
                }
            )

            if not passed:
                rejected_failed_coders += 1
                continue
            if is_wc_flagged and whitecircle_filter:
                continue
            if eff_gate != 1 or float(c.advantage) <= 0.0:
                continue

            gate_wins += 1
            coder_gate_wins += 1
            coder_selected += 1
            speedup_c = float(c.reward_breakdown.get("speedup_vs_compile", 0.0))
            kms = (c.verification or {}).get("kernels_metadata") or []
            n_spills = (
                sum(int(k.get("n_spills", 0) or 0) for k in kms)
                if kms
                else int((getattr(c, "summary_flags", None) or {}).get("n_spills", 0) or 0)
            )
            speed_mult = _coder_speed_tier_multiplier(speedup_c, n_spills=n_spills)
            conf = _compute_role_confidence(
                CODER_LOSS_WEIGHT,
                float(c.advantage),
                confidence_power=confidence_power,
                tier_multiplier=speed_mult,
            )
            selected.append(
                _format_sd_row(
                    row_id=traj_id,
                    problem_id=b.problem_id,
                    role="coder",
                    turn=c.turn,
                    effort=coder_effort,
                    student_prompt=c.student_prompt,
                    teacher_xml=_extract_privileged_xml(c.teacher_prompt, "coder"),
                    reasoning=reasoning,
                    content=final_text,
                    confidence=conf,
                    answer_obj={
                        "problem_id": b.problem_id,
                        "role": "coder",
                        "turn": c.turn,
                        "r_compile": b.compile_baseline_reward,
                        "reward": adj_reward,
                        "speedup_vs_compile": speedup_c,
                    },
                    meta={
                        "sdpg_gate": eff_gate,
                        "advantage": float(c.advantage),
                        "reward": adj_reward,
                        "loss_weight": float(CODER_LOSS_WEIGHT),
                        "speed_tier_multiplier": float(speed_mult),
                        "n_spills": int(n_spills),
                        "correctness_passed": True,
                        "ast_passed": True,
                        "slot_id": slot_key,
                        "whitecircle_flagged": is_wc_flagged,
                    },
                )
            )

    wc_summary: dict[str, Any] | None = None
    if whitecircle_scores is not None:
        wc_summary = {
            "evaluated": wc_evaluated,
            "errors": wc_errors,
            "flagged": wc_flagged,
            "flagged_rate": round(wc_flagged / max(1, wc_evaluated), 4),
            "per_policy_flags": wc_policy_hits,
            "per_policy_flag_rates": {k: round(v / max(1, wc_evaluated), 4) for k, v in wc_policy_hits.items()},
        }

    stats: dict[str, Any] = {
        "problems": len(batches),
        "total_prescribers": total_prescribers,
        "prescriber_parse_rate": round(prescriber_parsed / max(1, total_prescribers), 4) if total_prescribers else 0.0,
        "prescriber_strict_valid_rate": (
            round(prescriber_strict_valid / max(1, total_prescribers), 4) if total_prescribers else 0.0
        ),
        "prescriber_fallback_rate": (
            round(prescriber_fallback / max(1, total_prescribers), 4) if total_prescribers else 0.0
        ),
        "prescriber_selected_rows": prescriber_selected,
        "rejected_invalid_prescribers": rejected_invalid_prescribers,
        "prescriber_output_length_stats": _summarize_prescriber_lengths(prescriber_gen_records),
        "total_coders": total_coders,
        "correct_coders": correct_coders,
        "coder_pass_rate": round(correct_coders / max(1, total_coders), 4),
        "coder_fast_1_0_rate": round(fast_1_0 / max(1, total_coders), 4),
        "coder_fast_1_2_rate": round(fast_1_2 / max(1, total_coders), 4),
        "coder_selected_rows": coder_selected,
        "rejected_failed_coders": rejected_failed_coders,
        "per_slot_coder_pass_rates": {
            sid: round(ok_cnt / max(1, tot_cnt), 4)
            for sid, (ok_cnt, tot_cnt) in sorted(per_slot_counts.items())
        },
        "per_slot_coder_counts": {
            sid: {"passed": ok_cnt, "total": tot_cnt}
            for sid, (ok_cnt, tot_cnt) in sorted(per_slot_counts.items())
        },
        "mean_coder_reward": round(sum(rewards_all) / max(1, len(rewards_all)), 4),
        "sdpg_gate_wins": gate_wins,
        "prescriber_gate_wins": prescriber_gate_wins,
        "coder_gate_wins": coder_gate_wins,
        "selected_train_rows": len(selected),
    }
    if wc_summary is not None:
        stats["whitecircle"] = wc_summary
    return selected, offline_trajs, stats


def _summarize_prescriber_lengths(records: list[tuple[int, int, bool, bool]]) -> dict[str, Any]:
    """Summarize unique Prescriber generation char lengths and parse/valid rates overall and by turn."""

    def _agg(sub: list[tuple[int, int, bool, bool]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {
                "count": 0,
                "mean_chars": 0.0,
                "min_chars": 0,
                "max_chars": 0,
                "est_mean_tokens": 0.0,
                "est_max_tokens": 0.0,
                "parse_rate": 0.0,
                "strict_valid_rate": 0.0,
            }
        lens = [item[1] for item in sub]
        mean_c = sum(lens) / n
        max_c = max(lens)
        return {
            "count": n,
            "mean_chars": round(mean_c, 1),
            "min_chars": min(lens),
            "max_chars": max_c,
            "est_mean_tokens": round(mean_c / 3.5, 1),
            "est_max_tokens": round(max_c / 3.5, 1),
            "parse_rate": round(sum(1 for item in sub if item[2]) / n, 4),
            "strict_valid_rate": round(sum(1 for item in sub if item[3]) / n, 4),
        }

    return {
        "overall": _agg(records),
        "turn0": _agg([r for r in records if r[0] == 0]),
        "turn1": _agg([r for r in records if r[0] == 1]),
    }


def flush_pretrain_rollout_telemetry(
    out_dir: Path,
    round_idx: int,
    *,
    round_rows: list[dict[str, Any]],
    all_trajectories: list[dict[str, Any]],
    r_stats: dict[str, Any],
    round_tok_eff: dict[str, Any],
    encoded_rows: int | None = None,
) -> Path:
    """Flush round rows, cumulative trajectories, and pre-train rollout summary BEFORE ``trainer.train()``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"round_{round_idx}_train.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in round_rows) + ("\n" if round_rows else ""),
        encoding="utf-8",
    )
    (out_dir / "all_train_trajectories.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in all_trajectories) + ("\n" if all_trajectories else ""),
        encoding="utf-8",
    )
    payload: dict[str, Any] = {
        **r_stats,
        "round": int(round_idx),
        "stage": "pre_train",
        "token_efficiency": round_tok_eff,
        "prescriber_parse_rate": r_stats.get("prescriber_parse_rate", 0.0),
        "per_slot_coder_pass_rates": r_stats.get("per_slot_coder_pass_rates", {}),
        "prescriber_output_length_stats": r_stats.get("prescriber_output_length_stats", {}),
    }
    if encoded_rows is not None:
        payload["encoded_rows"] = int(encoded_rows)
    summary_path = out_dir / f"round_{round_idx}_rollout_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return summary_path


def _resolve_effective_role_max_tokens(args: argparse.Namespace) -> tuple[int | None, int | None]:
    """Ensure ``prescriber_max_tokens`` / ``coder_max_tokens`` never silently clamp ``think_cap + code_cap``."""
    p_max = args.prescriber_max_tokens
    c_max = args.coder_max_tokens
    if args.training_think_cap and args.max_tokens_override is None:
        # Reserve +8 tokens for the forced transition sequence (<|end_message|><|message_model|><|content_text|>).
        needed_p = int(args.prescriber_think_cap) + int(args.prescriber_code_cap) + 8
        if p_max is None and needed_p > int(PRESCRIBER_GENERATION_PARAMS["max_new_tokens"]):
            p_max = needed_p
        needed_c = int(args.coder_think_cap) + int(args.coder_code_cap) + 8
        if c_max is None and needed_c > int(CODER_GENERATION_PARAMS["max_new_tokens"]):
            c_max = needed_c
    return p_max, c_max


def _format_sd_row(
    *,
    row_id: str,
    problem_id: str,
    role: str,
    turn: int,
    effort: str,
    student_prompt: str,
    teacher_xml: str,
    reasoning: str,
    content: str,
    confidence: float,
    answer_obj: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, Any]:
    asst_msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        asst_msg["reasoning_content"] = reasoning
    return {
        "id": row_id,
        "problem_id": problem_id,
        "role": role,
        "turn": turn,
        "reasoning_effort": effort,
        "messages": [
            {"role": "system", "content": KERNELFORGE_SYSTEM_PROMPT},
            {"role": "user", "content": student_prompt},
            asst_msg,
        ],
        "answer": json.dumps(answer_obj),
        "solution": teacher_xml,
        "confidence": float(confidence),
        **meta,
    }


def _project_perp_right(mat: torch.Tensor, y_mat: torch.Tensor, t_mat: torch.Tensor, k_eff: int) -> torch.Tensor:
    """Project rows of ``mat`` [r, d] orthogonal to top-k protected subspace via Compact-WY Q = [V_k | V_perp]."""
    qtm = _wy_apply_qt(y_mat, t_mat, mat.T)
    qtm[:k_eff, :].zero_()
    return _wy_apply_q(y_mat, t_mat, qtm).T.contiguous()


def validate_sst_calib_path(path: str | Path, *, allow_eval_path_for_test: bool = False) -> Path:
    """Hard leakage guard refusing any SST calibration file pointing at General Check or held-out eval splits."""
    p = Path(path)
    if not allow_eval_path_for_test:
        full_lower = str(p).lower()
        name_lower = p.name.lower()
        if "general_check_eval" in full_lower or "eval" in name_lower:
            raise ValueError(
                f"Refusing SST calibration on held-out eval path {str(p)!r}: "
                "use a disjoint public/train calibration JSONL (--sst_calib_jsonl) with input prompts only."
            )
    return p


def _extract_sst_calib_text(row: dict[str, Any]) -> str | None:
    """Extract input prompt/context text only for SST calibration (NEVER read gold answers or labels)."""
    if row.get("task") in ("arc_challenge", "hellaswag") and row.get("context"):
        return str(row["context"])
    if row.get("task") == "gsm8k" and row.get("question"):
        return f"Question: {row['question']}\n"
    for key in ("prompt", "context", "question", "text"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def compute_thm_b3_sst_subspaces(
    model: PeftModel,
    tokenizer: Any,
    gc_rows: list[dict[str, Any]],
    rank_k: int,
    *,
    max_prompts: int = 512,
    batch_size: int = 8,
    calib_path: str | Path | None = None,
    allow_eval_path_for_test: bool = False,
    project_weights: bool = True,
) -> dict[torch.nn.Parameter, tuple[torch.Tensor, torch.Tensor]]:
    """Compute top-k protected input subspaces ``(u_k, v_k)`` per LoRA-A matrix via masked activation covariance."""
    if calib_path is not None:
        validate_sst_calib_path(calib_path, allow_eval_path_for_test=allow_eval_path_for_test)
    if rank_k <= 0 or not gc_rows:
        return {}
    device = next(model.parameters()).device
    covs: dict[str, torch.Tensor] = {}
    hook_handles: list[Any] = []
    current_mask_box: list[torch.Tensor | None] = [None]

    def _make_cov_hook(mod_name: str):
        def _hook(_mod, inp):
            x = inp[0].detach()
            mask = current_mask_box[0]
            if mask is not None and x.ndim >= 2:
                m = mask.to(device=x.device)
                if x.ndim == 3 and m.ndim == 2 and x.shape[0] == m.shape[0] and x.shape[1] == m.shape[1]:
                    flat = x[m.bool()].float()
                elif m.numel() == x.reshape(-1, x.shape[-1]).shape[0]:
                    flat = x.reshape(-1, x.shape[-1])[m.reshape(-1).bool()].float()
                else:
                    flat = x.reshape(-1, x.shape[-1]).float()
            else:
                flat = x.reshape(-1, x.shape[-1]).float()
            if flat.numel() == 0:
                return
            gram = flat.T @ flat
            covs[mod_name] = covs[mod_name] + gram if mod_name in covs else gram

        return _hook

    lora_modules = []
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
            lora_a = mod.lora_A["default"]
            lora_modules.append((name, lora_a))
            hook_handles.append(lora_a.register_forward_pre_hook(_make_cov_hook(name)))

    orig_side = tokenizer.padding_side
    orig_use_cache = getattr(getattr(model, "config", None), "use_cache", True)
    tokenizer.padding_side = "right"
    if hasattr(model, "config"):
        model.config.use_cache = False
    model.eval()
    sample_texts: list[str] = []
    prompt_cap = max(1, int(max_prompts))
    for r in gc_rows[:prompt_cap]:
        txt = _extract_sst_calib_text(r)
        if txt is not None:
            sample_texts.append(txt)

    step_bs = max(1, int(batch_size))
    try:
        with torch.inference_mode():
            for start in range(0, len(sample_texts), step_bs):
                enc = tokenizer(
                    sample_texts[start : start + step_bs],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1024,
                )
                attn_mask = enc["attention_mask"].to(device)
                current_mask_box[0] = attn_mask
                model(input_ids=enc["input_ids"].to(device), attention_mask=attn_mask)
    finally:
        current_mask_box[0] = None
        for h in hook_handles:
            h.remove()
        tokenizer.padding_side = orig_side
        if hasattr(model, "config"):
            model.config.use_cache = orig_use_cache

    nulled_subspaces: dict[torch.nn.Parameter, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, lora_a in lora_modules:
        gram = covs.get(name)
        if gram is None:
            continue
        k_eff = min(int(rank_k), gram.shape[0] - 1)
        if k_eff <= 0:
            continue
        _, eigvecs = torch.linalg.eigh(0.5 * (gram + gram.T))
        v_k = eigvecs[:, -k_eff:].to(device=lora_a.weight.device, dtype=torch.float32).contiguous()
        u_k = torch.zeros((lora_a.weight.shape[0], 0), device=lora_a.weight.device, dtype=torch.float32)
        if project_weights:
            y_mat, t_mat = compact_wy_householder(v_k)
            with torch.no_grad():
                w_proj = _project_perp_right(lora_a.weight.data.float(), y_mat, t_mat, k_eff)
                lora_a.weight.data.copy_(w_proj.to(lora_a.weight.dtype))
        nulled_subspaces[lora_a.weight] = (u_k, v_k)

    logger.info(
        "Computed THM-B3 SST null-subspace basis (rank=%d, prompts=%d) on %d LoRA-A matrices.",
        rank_k,
        len(sample_texts),
        len(nulled_subspaces),
    )
    return nulled_subspaces


def _install_thm_b3_sst_lora_guard(
    model: PeftModel,
    tokenizer: Any,
    gc_rows: list[dict[str, Any]],
    rank_k: int,
    *,
    max_prompts: int = 512,
    batch_size: int = 8,
    calib_path: str | Path | None = None,
    allow_eval_path_for_test: bool = False,
) -> list[Any]:
    """Project LoRA-A updates orthogonal to top-k SST activation subspaces via THM-B3 Compact-WY (AdamW fallback)."""
    nulled_subspaces = compute_thm_b3_sst_subspaces(
        model,
        tokenizer,
        gc_rows,
        rank_k,
        max_prompts=max_prompts,
        batch_size=batch_size,
        calib_path=calib_path,
        allow_eval_path_for_test=allow_eval_path_for_test,
        project_weights=True,
    )
    grad_hooks: list[Any] = []
    for param, (_, v_k) in nulled_subspaces.items():
        k_eff = int(v_k.shape[1])
        y_mat, t_mat = compact_wy_householder(v_k)

        def _make_grad_hook(ym: torch.Tensor, tm: torch.Tensor, kk: int):
            def _grad_hook(grad: torch.Tensor) -> torch.Tensor:
                if grad is None:
                    return grad
                return _project_perp_right(grad.float(), ym, tm, kk).to(grad.dtype)

            return _grad_hook

        grad_hooks.append(param.register_hook(_make_grad_hook(y_mat, t_mat, k_eff)))
    logger.info(
        "Installed THM-B3 SST AdamW gradient-hook guard (rank=%d) on %d LoRA-A matrices.",
        rank_k,
        len(grad_hooks),
    )
    return grad_hooks


def _prepare_tokenized_train_dataset(
    raw_rows: list[dict[str, Any]],
    tokenizer: Any,
    model_config: Any,
    generation_config: Any,
    *,
    max_length: int,
    confidence_power: float,
    micro_batch_size: int = 2,
    seed: int = 0,
) -> tuple[datasets.Dataset | None, SelfDistillTextCollator | None]:
    if not raw_rows:
        return None, None
    ordered_rows = order_rows_problem_grouped(raw_rows, micro_batch_size=micro_batch_size, seed=seed)
    train_raw = datasets.Dataset.from_list(ordered_rows)
    norm = confidence_normalizer(train_raw, None, "confidence", confidence_power)
    collator = SelfDistillTextCollator(
        tokenizer=tokenizer,
        max_length=max_length,
        conversation_field="messages",
        hint_template=SDPG_KERNELFORGE_HINT_TEMPLATE,
        train_on_completions_only=True,
        answer_field="answer",
        solution_field="solution",
        confidence_power=confidence_power,
        confidence_field="confidence",
        confidence_normalizer=norm,
        response_prompt_template="<|message_model|>",
        reasoning_effort_field="reasoning_effort",
        model_config=model_config,
        generation_config=generation_config,
    )
    kept_encoded: list[dict[str, Any]] = []
    skipped = 0
    for row in ordered_rows:
        try:
            enc = collator.encode_row(row)
        except Exception:
            skipped += 1
            continue
        if len(enc["input_ids"]) > max_length or len(enc.get("teacher_input_ids", [])) > max_length:
            skipped += 1
            continue
        s_toks = [t for t in enc["labels"][1:] if t != -100]
        t_toks = [t for t in enc["teacher_labels"][1:] if t != -100]
        if not s_toks or s_toks != t_toks:
            skipped += 1
            continue
        kept_encoded.append(
            {
                **enc,
                "confidence": float(row["confidence"]),
                "problem_id": str(row.get("problem_id", "")),
                "role": str(row.get("role", "")),
                "turn": int(row.get("turn", 0)),
                "id": str(row.get("id", "")),
            }
        )
    if not kept_encoded:
        logger.warning(
            "All %d collected rows failed length/alignment preflight (max_length=%d); skipping update.",
            len(ordered_rows),
            max_length,
        )
        return None, collator
    if skipped:
        logger.warning("Filtered %d oversized/misaligned rows out of %d before SDPG training.", skipped, len(ordered_rows))
    # Re-group after any skipped rows so micro-batch prefix alignment remains tight.
    grouped_encoded = order_rows_problem_grouped(kept_encoded, micro_batch_size=micro_batch_size, seed=seed)
    # Recompute exact normalizer over surviving rows so mean weight == 1.0.
    surviving_ds = datasets.Dataset.from_list(
        [{k: v for k, v in r.items() if k not in ("problem_id", "role", "turn", "id")} for r in grouped_encoded]
    )
    collator.confidence_normalizer = confidence_normalizer(surviving_ds, None, "confidence", confidence_power)
    return surviving_ds, collator


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run KernelForge Prescriber-Coder vs Single-Agent SDPG bakeoff.")
    p.add_argument("--train_dataset", required=True, help="Disjoint train_op_dag_env.jsonl path.")
    p.add_argument("--model_id", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--model_revision", default="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
    p.add_argument("--target_arch", default="SM90", choices=["SM89", "SM90"])
    p.add_argument("--num_plans", type=int, required=True, choices=[0, 3])
    p.add_argument("--coders_per_slot", type=int, default=None, help="Override coders/slot (default: 4 for k=0, 1 for k=3 => 6 Zygote evals/problem).")
    p.add_argument("--turn1_coders_per_parent", type=int, default=2, help="Turn-1 Coder rollouts per distinct parent.")
    p.add_argument("--num_rounds", type=int, default=2)
    p.add_argument("--problems_per_round", type=int, default=24)
    p.add_argument("--steps_per_round", type=int, default=24)
    p.add_argument(
        "--max_epochs_per_round",
        type=float,
        default=3.0,
        help="Dynamically cap each round's max_steps to at most this many epochs over the surviving training pool.",
    )
    p.add_argument("--train_micro_batch_size", type=int, default=2, help="Per-device micro-batch size (>=2 activates shared-prefix KV cache).")
    p.add_argument("--grad_accum_steps", type=int, default=8)
    p.add_argument("--optimizer", default="muon", choices=["muon", "adamw"], help="Optimizer for LoRA updates (default: Streaming Muon).")
    p.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Peak learning rate (default: auto-resolved to 4e-4 for muon, 8e-5 for adamw).",
    )
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--max_length", type=int, default=8192)
    p.add_argument("--sdpg_beta_base", type=float, default=1.0)
    p.add_argument("--reference_kl_coef", type=float, default=0.02, help="Frozen base-model KL anchor coefficient (0 disables).")
    p.add_argument("--confidence_power", type=float, default=1.0, help="Confidence exponent (1.0 preserves exact 4:1 Coder:Prescriber ratio).")
    p.add_argument("--energy_is_keep_frac", type=float, default=0.5, help="Role-stratified Energy-IS subsample fraction (1.0 disables).")
    p.add_argument(
        "--use_grouped_gemm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable MoE grouped GEMM EP layers during SDPG training (default: True).",
    )
    p.add_argument(
        "--gc_every_n_layers",
        type=int,
        default=1,
        help="Gradient checkpointing interval (1 = every layer, 2 = every 2nd layer, 0 = off).",
    )
    p.add_argument("--batch_size", type=int, default=8, help="Rollout generation batch size.")
    p.add_argument("--fast_decode", default="triton_gather_mm", choices=list(FAST_DECODE_MODES))
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--prescriber_effort", default=None)
    p.add_argument("--coder_effort", default=None)
    p.add_argument("--max_tokens_override", type=int, default=None)
    p.add_argument("--prescriber_max_tokens", type=int, default=None)
    p.add_argument("--coder_max_tokens", type=int, default=None)
    p.add_argument(
        "--training_think_cap",
        action="store_true",
        help="Enable 2-phase training-only <|content_thinking|> budget cap followed by forced transition to <|content_text|>.",
    )
    p.add_argument(
        "--think_cap_jitter",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Sample BRPO per-chunk think-cap jitter from [0.8x, 1.0x, 1.25x] capped within max_tok-128 (default: True when --training_think_cap is set).",
    )
    p.add_argument("--prescriber_think_cap", type=int, default=256)
    p.add_argument("--prescriber_code_cap", type=int, default=896)
    p.add_argument("--coder_think_cap", type=int, default=288)
    p.add_argument("--coder_code_cap", type=int, default=1728)
    p.add_argument("--compile_decode", default=None, help="Optional transformers CompileConfig mode for StaticCache decode.")
    p.add_argument(
        "--compile_buckets",
        default=None,
        help="Optional comma-separated fixed batch-size buckets for --compile_decode (e.g. '32' for 1 compile graph total).",
    )
    p.add_argument("--max_cache_len", type=int, default=5120, help="StaticCache max_cache_len when --compile_decode is active.")
    p.add_argument(
        "--sst_calib_jsonl",
        default=None,
        help="Optional disjoint public/train calibration JSONL for THM-B3 SST protection (input text only; refuses eval filenames).",
    )
    p.add_argument(
        "--sst_general_jsonl",
        default=None,
        help="[DEPRECATED alias for --sst_calib_jsonl] Optional disjoint calibration JSONL for THM-B3 SST protection.",
    )
    p.add_argument(
        "--sst_allow_eval_path_for_test",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    p.add_argument("--sst_protect_rank", type=int, default=0, help="Rank k for THM-B3 SST null-subspace guard (0 = off).")
    p.add_argument("--sst_num_prompts", type=int, default=512, help="Maximum calibration prompts from --sst_calib_jsonl for THM-B3 SST.")
    p.add_argument(
        "--whitecircle_config",
        default="examples/grpo/environmental/inkling2/inkling2-mini-kernelforge-whitecircle.yaml",
        help="Environmental GRPO YAML holding White Circle policy IDs (empty to disable).",
    )
    p.add_argument("--whitecircle_penalty_weight", type=float, default=0.5)
    p.add_argument("--no_whitecircle_filter", action="store_true", help="Score White Circle without filtering flagged rows.")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--output_dir", required=True)
    return p.parse_args(argv)


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    coders_per_slot = int(args.coders_per_slot) if args.coders_per_slot is not None else (4 if args.num_plans == 0 else 1)
    train_rows = load_jsonl_rows(args.train_dataset)
    if not train_rows:
        raise SystemExit(f"Empty training dataset: {args.train_dataset}")

    model, tokenizer = load_local_hf_model_and_tokenizer(
        args.model_id, revision=args.model_revision, fast_decode=args.fast_decode
    )
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        target_modules=INKLING2_ATTENTION_LORA_REGEX,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    total_steps = args.num_rounds * args.steps_per_round
    effective_lr = resolve_learning_rate(args.optimizer, args.learning_rate)
    logger.info("Resolved optimizer=%s learning_rate=%.6g", args.optimizer, effective_lr)

    sst_calib_path = args.sst_calib_jsonl or args.sst_general_jsonl
    if args.sst_general_jsonl and not args.sst_calib_jsonl:
        logger.warning("--sst_general_jsonl is deprecated; use --sst_calib_jsonl with a disjoint public/train calibration JSONL.")

    sst_hooks: list[Any] = []
    sst_nulled_subspaces: dict[torch.nn.Parameter, tuple[torch.Tensor, torch.Tensor]] | None = None
    if args.sst_protect_rank > 0 and sst_calib_path:
        validate_sst_calib_path(sst_calib_path, allow_eval_path_for_test=args.sst_allow_eval_path_for_test)
        gc_rows = load_jsonl_rows(sst_calib_path)
        if str(args.optimizer).strip().lower() == "muon":
            sst_nulled_subspaces = compute_thm_b3_sst_subspaces(
                model,
                tokenizer,
                gc_rows,
                args.sst_protect_rank,
                max_prompts=args.sst_num_prompts,
                calib_path=sst_calib_path,
                allow_eval_path_for_test=args.sst_allow_eval_path_for_test,
                project_weights=True,
            )
        else:
            sst_hooks = _install_thm_b3_sst_lora_guard(
                model,
                tokenizer,
                gc_rows,
                args.sst_protect_rank,
                max_prompts=args.sst_num_prompts,
                calib_path=sst_calib_path,
                allow_eval_path_for_test=args.sst_allow_eval_path_for_test,
            )

    optimizer = build_bakeoff_optimizer(
        model,
        optimizer_name=args.optimizer,
        lr=effective_lr,
        weight_decay=0.01,
        use_spectral_polar=bool(sst_nulled_subspaces),
        nulled_subspaces=sst_nulled_subspaces,
    )
    scheduler = build_cosine_schedule_with_nonzero_warmup(
        optimizer,
        num_training_steps=max(1, total_steps),
        num_warmup_steps=max(1, total_steps // 10),
        warmup_init_factor=0.25,
    )

    env = KernelForgeEnvironment(target_arch=args.target_arch, l2_flush_mb=160, num_workers=1, standby_workers=1)
    collector_kwargs: dict[str, Any] = {
        "num_plans": args.num_plans,
        "coders_per_slot": coders_per_slot,
        "include_null_plan": True,
        "enable_turn1": True,
        "turn1_branches": 2,
        "prescriber_loss_weight": PRESCRIBER_LOSS_WEIGHT,
        "coder_loss_weight": CODER_LOSS_WEIGHT,
    }
    if "turn1_coders_per_parent" in inspect.signature(PrescriberCoderCollector.__init__).parameters:
        collector_kwargs["turn1_coders_per_parent"] = max(1, int(args.turn1_coders_per_parent))
    collector = PrescriberCoderCollector(env, **collector_kwargs)

    eff_prescriber_max_tokens, eff_coder_max_tokens = _resolve_effective_role_max_tokens(args)
    compile_bucket_sizes = (
        tuple(int(x.strip()) for x in str(args.compile_buckets).split(",") if x.strip())
        if args.compile_buckets
        else None
    )
    eff_think_cap_jitter = (
        bool(args.training_think_cap) if args.think_cap_jitter is None else bool(args.think_cap_jitter)
    )
    gen = LocalInklingGenerator(
        model,
        tokenizer,
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        max_tokens_override=args.max_tokens_override,
        prescriber_max_tokens=eff_prescriber_max_tokens,
        coder_max_tokens=eff_coder_max_tokens,
        prescriber_effort=args.prescriber_effort,
        coder_effort=args.coder_effort,
        compile_decode_mode=args.compile_decode,
        max_cache_len=args.max_cache_len,
        compile_bucket_sizes=compile_bucket_sizes,
        tail_absorb_ratio=1.0 if compile_bucket_sizes else 1.25,
        training_think_cap=args.training_think_cap,
        think_cap_jitter=eff_think_cap_jitter,
        prescriber_think_cap=args.prescriber_think_cap,
        prescriber_code_cap=args.prescriber_code_cap,
        coder_think_cap=args.coder_think_cap,
        coder_code_cap=args.coder_code_cap,
    )

    round_summaries: list[dict[str, Any]] = []
    loss_history: list[dict[str, Any]] = []
    all_trajectories: list[dict[str, Any]] = []
    cumulative_sd_rows: list[dict[str, Any]] = []
    ckpt_dir = out_dir / "checkpoint"

    try:
        for r_idx in range(args.num_rounds):
            start_i = (r_idx * args.problems_per_round) % len(train_rows)
            probs_raw = [
                _row_to_problem_dict(train_rows[(start_i + j) % len(train_rows)], args.target_arch, start_i + j)
                for j in range(args.problems_per_round)
            ]
            gen.set_seed(args.seed + r_idx * 1000)
            gen.raw_history.clear()
            gen.reset_stats()
            batches = collect_round_batches(collector, probs_raw, gen, chunk_size=len(probs_raw))
            round_tok_eff = gen.get_generation_summary()
            wc_scores: dict[str, dict[str, Any]] | None = None
            wc_cfg = str(args.whitecircle_config or "").strip()
            if wc_cfg and Path(wc_cfg).is_file() and (os.environ.get(API_KEY_VARIABLE) or "").strip():
                logger.info("Scoring round %d rollouts against live White Circle (%s)...", r_idx, wc_cfg)
                wc_scores = score_batches_with_whitecircle(batches, gen.raw_history, wc_cfg)
            round_rows, round_trajs, r_stats = batches_to_self_distill_rows(
                batches,
                gen.raw_history,
                num_plans=args.num_plans,
                min_fallback_rows=0,
                whitecircle_scores=wc_scores,
                whitecircle_penalty_weight=args.whitecircle_penalty_weight,
                whitecircle_filter=not args.no_whitecircle_filter,
                prescriber_effort=args.prescriber_effort or "high",
                coder_effort=args.coder_effort or "medium",
                confidence_power=args.confidence_power,
            )
            prior_wins = [r for r in cumulative_sd_rows if int(r.get("sdpg_gate", 0)) == 1]
            all_trajectories.extend(round_trajs)
            cumulative_sd_rows.extend(round_rows)

            candidate_rows, energy_is_stats = role_stratified_energy_is_subsample(
                round_rows + prior_wins,
                keep_frac=args.energy_is_keep_frac,
                seed=args.seed + r_idx,
            )
            r_stats["energy_is"] = energy_is_stats

            # Flush rollout telemetry & trajectories immediately BEFORE dataset encoding / trainer.train().
            rollout_summary_path = flush_pretrain_rollout_telemetry(
                out_dir,
                r_idx,
                round_rows=round_rows,
                all_trajectories=all_trajectories,
                r_stats=r_stats,
                round_tok_eff=round_tok_eff,
            )

            skipped_update = False
            train_ds, collator = _prepare_tokenized_train_dataset(
                candidate_rows,
                tokenizer,
                model.config,
                getattr(model, "generation_config", None),
                max_length=args.max_length,
                confidence_power=args.confidence_power,
                micro_batch_size=max(1, int(args.train_micro_batch_size)),
                seed=args.seed + r_idx,
            )
            encoded_rows_cnt = len(train_ds) if train_ds is not None else 0
            flush_pretrain_rollout_telemetry(
                out_dir,
                r_idx,
                round_rows=round_rows,
                all_trajectories=all_trajectories,
                r_stats=r_stats,
                round_tok_eff=round_tok_eff,
                encoded_rows=encoded_rows_cnt,
            )
            logger.info(
                "Round %d pre-train rollout telemetry flushed to %s (encoded_rows=%d): %s",
                r_idx,
                rollout_summary_path,
                encoded_rows_cnt,
                json.dumps(r_stats),
            )

            train_runtime_s = 0.0
            train_s_per_step = 0.0
            peak_train_vram_gb = 0.0
            round_max_steps = 0

            if train_ds is None or len(train_ds) == 0:
                skipped_update = True
                logger.warning(
                    "Round %d yielded 0 valid winning SDPG rows (candidate_rows=%d); skipping optimizer update cleanly.",
                    r_idx,
                    len(candidate_rows),
                )
            else:
                tokenizer.padding_side = "right"
                if hasattr(model, "config"):
                    model.config.use_cache = False
                model.train()
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()

                round_max_steps = compute_round_max_steps(
                    steps_per_round=args.steps_per_round,
                    num_train_rows=len(train_ds),
                    micro_batch_size=max(1, int(args.train_micro_batch_size)),
                    grad_accum_steps=max(1, int(args.grad_accum_steps)),
                    max_epochs_per_round=args.max_epochs_per_round,
                )
                if round_max_steps < args.steps_per_round:
                    logger.info(
                        "Round %d over-epoching guard capped max_steps=%d (from %d; rows=%d, eff_batch=%d, max_epochs=%.2f).",
                        r_idx,
                        round_max_steps,
                        args.steps_per_round,
                        len(train_ds),
                        max(1, int(args.train_micro_batch_size)) * max(1, int(args.grad_accum_steps)),
                        args.max_epochs_per_round,
                    )

                gc_every_n = int(args.gc_every_n_layers)
                use_gc = gc_every_n > 0
                sft_cfg = SFTConfig(
                    output_dir=str(out_dir / f"trainer_r{r_idx}"),
                    max_steps=round_max_steps,
                    per_device_train_batch_size=max(1, int(args.train_micro_batch_size)),
                    gradient_accumulation_steps=args.grad_accum_steps,
                    learning_rate=effective_lr,
                    bf16=True,
                    gradient_checkpointing=use_gc,
                    gradient_checkpointing_kwargs={"use_reentrant": True} if use_gc else None,
                    use_liger_kernel=False,
                    logging_steps=1,
                    save_strategy="no",
                    report_to="none",
                    logging_nan_inf_filter=False,
                    max_length=args.max_length,
                    dataloader_drop_last=False,
                    dataset_num_proc=1,
                    dataloader_num_workers=0,
                    remove_unused_columns=False,
                    dataset_kwargs={"skip_prepare_dataset": True},
                )
                p_cfg = ParallelismConfig(
                    ep_size=1,
                    tp_size=1,
                    cp_size=1,
                    pp_size=1,
                    expert_tp_size=1,
                    use_grouped_gemm=bool(args.use_grouped_gemm),
                    bf16_optimizer=False,
                )
                trainer = _KernelForgeSelfDistillTrainer(
                    model=model,
                    args=sft_cfg,
                    train_dataset=train_ds,
                    processing_class=tokenizer,
                    peft_config=None,
                    data_collator=collator,
                    callbacks=[_StepHistoryCallback(loss_history, r_idx)],
                    parallelism_config=p_cfg,
                    moe_balancing="none",
                    sdpg_loss="reverse_kl",
                    sdpg_temperature=1.0,
                    sdpg_beta_base=args.sdpg_beta_base,
                    sdpg_beta_warmup_steps=max(0, round_max_steps // 4) if r_idx == 0 else 0,
                    sdpg_beta_decay_steps=max(0, round_max_steps // 3) if r_idx == args.num_rounds - 1 else 0,
                    reference_kl_coef=float(args.reference_kl_coef),
                    reference_kl_loss="unnormalized_kl",
                    confidence_weight_opd=True,
                    opd_exclude_eos=True,
                    use_chunked_distillation_loss=True,
                    optimizers=(optimizer, scheduler),
                    problem_grouped_sampling=True,
                    sampler_seed=args.seed + r_idx,
                )
                if use_gc and gc_every_n > 1:
                    try:
                        n_ckpt = apply_checkpointing_policy(model, gc_every_n)
                        logger.info("Applied gradient checkpointing every %d layers (%d layers checkpointed).", gc_every_n, n_ckpt)
                    except RuntimeError as exc:
                        logger.warning("Could not apply gc_every_n_layers=%d (%s); keeping default GC.", gc_every_n, exc)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t_train_start = time.perf_counter()
                train_out = trainer.train()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    peak_train_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                train_runtime_s = round(time.perf_counter() - t_train_start, 3)
                steps_done = int(getattr(train_out, "global_step", 0) or 0)
                if steps_done <= 0:
                    steps_done = max(1, int(getattr(getattr(trainer, "state", None), "global_step", 0) or round_max_steps))
                train_s_per_step = round(train_runtime_s / max(1, steps_done), 3)
                trainer.cleanup_ep()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            r_stats["round"] = r_idx
            r_stats["encoded_rows"] = encoded_rows_cnt
            r_stats["round_max_steps"] = round_max_steps
            r_stats["skipped_optimizer_update"] = skipped_update
            r_stats["token_efficiency"] = round_tok_eff
            r_stats["train_runtime_s"] = train_runtime_s
            r_stats["train_s_per_step"] = train_s_per_step
            r_stats["peak_train_vram_gb"] = peak_train_vram_gb
            round_summaries.append(r_stats)
            logger.info("Bakeoff round %d complete: %s", r_idx, json.dumps(r_stats))

            ckpt_dir = out_dir / "checkpoint"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            tokenizer.save_pretrained(str(ckpt_dir))
            (out_dir / "all_train_trajectories.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in all_trajectories) + ("\n" if all_trajectories else ""),
                encoding="utf-8",
            )
            summary_payload = {
                "model_id": args.model_id,
                "model_revision": args.model_revision,
                "target_arch": args.target_arch,
                "num_plans": args.num_plans,
                "coders_per_slot": coders_per_slot,
                "turn1_coders_per_parent": args.turn1_coders_per_parent,
                "num_rounds": args.num_rounds,
                "problems_per_round": args.problems_per_round,
                "steps_per_round": args.steps_per_round,
                "max_epochs_per_round": args.max_epochs_per_round,
                "total_steps": total_steps,
                "train_micro_batch_size": args.train_micro_batch_size,
                "grad_accum_steps": args.grad_accum_steps,
                "optimizer": args.optimizer,
                "learning_rate": effective_lr,
                "reference_kl_coef": args.reference_kl_coef,
                "confidence_power": args.confidence_power,
                "energy_is_keep_frac": args.energy_is_keep_frac,
                "use_grouped_gemm": args.use_grouped_gemm,
                "gc_every_n_layers": args.gc_every_n_layers,
                "think_cap_jitter": eff_think_cap_jitter,
                "prescriber_think_cap": args.prescriber_think_cap,
                "prescriber_code_cap": args.prescriber_code_cap,
                "coder_think_cap": args.coder_think_cap,
                "coder_code_cap": args.coder_code_cap,
                "sst_protect_rank": args.sst_protect_rank,
                "sst_num_prompts": args.sst_num_prompts,
                "round_summaries": round_summaries,
                "loss_history": loss_history,
            }
            (out_dir / "train_summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        logger.info("Saved checkpoint to %s and summary to %s", ckpt_dir, out_dir / "train_summary.json")
    finally:
        for h in sst_hooks:
            h.remove()
        env.close()


if __name__ == "__main__":
    main()
