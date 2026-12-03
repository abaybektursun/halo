#!/usr/bin/env python
"""Matched-compute Halo iterative on-policy Prescriber-Coder SDPG trainer for Inkling-2-Mini.

Runs Arm A (--num_plans 0, Single-Agent Markovian SDPG) or Arm B (--num_plans 3, Prescriber-Coder + NULL_PLAN SDPG)
across iterative on-policy collection + CUDAZygotePool verification + DistributedSelfDistillationTrainer rounds.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import datasets
import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import TrainerCallback, get_cosine_schedule_with_warmup
from trl import SFTConfig

from halo.data.collators.self_distill import SelfDistillTextCollator, confidence_normalizer
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.episodes.episode_keys import ANSWER_KEY
from halo.environments.tasks.kernelforge.environment import (
    CODER_LOSS_WEIGHT,
    KERNELFORGE_SYSTEM_PROMPT,
    PRESCRIBER_LOSS_WEIGHT,
    KernelForgeEnvironment,
    PrescriberCoderCollector,
    _parse_problem_spec,
)
from halo.log import configure_cli_logging
from halo.optimizers.spectral_polar import _wy_apply_q, _wy_apply_qt, compact_wy_householder
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import API_KEY_VARIABLE, WhiteCircleScorer
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, WhiteCircleTerm, parse_reward_terms
from halo.trainers.distillation.self_distillation import DistributedSelfDistillationTrainer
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
                parent = turn0_by_id.get(getattr(c, "parent_coder_id", "") or "")
                if parent is None and getattr(c, "slot_id", "").startswith("turn1_"):
                    tail = c.slot_id.rsplit("_", 1)[-1]
                    if tail.isdigit() and int(tail) < len(parent_codes):
                        parent = turn0_by_code.get(parent_codes[int(tail)].strip())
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
            meta_by_id[traj_id] = {"prompt": prompt_msgs, "completion": completion_msgs}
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


def batches_to_self_distill_rows(
    batches: list[Any],
    raw_history: dict[tuple[str, str], tuple[str, str, str]],
    *,
    num_plans: int,
    min_fallback_rows: int = 8,
    whitecircle_scores: dict[str, dict[str, Any]] | None = None,
    whitecircle_penalty_weight: float = 0.5,
    whitecircle_filter: bool = True,
    prescriber_effort: str = "high",
    coder_effort: str = "medium",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build verified Halo self_distill rows + offline trajectories preserving reasoning_content."""
    selected: list[dict[str, Any]] = []
    fallback_pool: list[tuple[float, dict[str, Any]]] = []
    offline_trajs: list[dict[str, Any]] = []
    _, _, sample_msgs_by_id = build_coder_scoring_samples(batches, raw_history)

    gate_wins = 0
    correct_coders = 0
    total_coders = 0
    fast_1_0 = 0
    fast_1_2 = 0
    rewards_all: list[float] = []
    wc_evaluated = 0
    wc_errors = 0
    wc_flagged = 0
    wc_policy_hits: dict[str, int] = {}

    for b in batches:
        # Prescriber rows
        t0_best_c = max((c.reward for c in b.coders if c.turn == 0), default=-1.0)
        for p in b.prescribers:
            reasoning, content, _ = raw_history.get((p.student_prompt, p.completion), ("", p.completion, ""))
            final_text = content or p.completion
            if not final_text.strip():
                continue
            has_useful_signal = bool(p.sdpg_gate == 1) or (p.plan_valid and t0_best_c >= 0.7)
            if p.sdpg_gate == 1:
                gate_wins += 1
                conf = min(1.0, max(0.05, PRESCRIBER_LOSS_WEIGHT * (0.70 + 0.30 * min(1.0, max(0.0, p.advantage)))))
            else:
                conf = PRESCRIBER_LOSS_WEIGHT * 0.25
            row_dict = _format_sd_row(
                row_id=f"{b.problem_id}_{p.prescriber_id}",
                problem_id=b.problem_id,
                role="prescriber",
                turn=p.turn,
                effort=prescriber_effort,
                student_prompt=p.student_prompt,
                teacher_xml=_extract_privileged_xml(p.teacher_prompt, "prescriber"),
                reasoning=reasoning,
                content=final_text,
                confidence=round(conf, 4),
                answer_obj={
                    "problem_id": b.problem_id,
                    "role": "prescriber",
                    "turn": p.turn,
                    "raw_reward": p.raw_reward,
                    "null_mean": b.null_plan_mean_reward,
                },
                meta={
                    "sdpg_gate": p.sdpg_gate,
                    "advantage": p.advantage,
                    "reward": p.raw_reward,
                    "loss_weight": p.loss_weight,
                },
            )
            if has_useful_signal:
                selected.append(row_dict)
            else:
                fallback_pool.append((float(p.raw_reward), row_dict))

        # Coder rows
        for c in b.coders:
            total_coders += 1
            traj_id = f"{b.problem_id}_{c.coder_id}"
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

            if c.verification.get("correctness_passed"):
                correct_coders += 1
            if c.reward_breakdown.get("fast_1_0"):
                fast_1_0 += 1
            if c.reward_breakdown.get("fast_1_2"):
                fast_1_2 += 1

            reasoning, content, _ = raw_history.get((c.student_prompt, c.completion), ("", c.completion, ""))
            final_text = content or c.completion
            if not final_text.strip():
                continue

            sample_msgs = sample_msgs_by_id.get(traj_id) or {
                "prompt": [{"role": "user", "content": c.student_prompt}],
                "completion": [{"role": "assistant", "content": final_text}],
            }
            eff_gate = 0 if (is_wc_flagged and whitecircle_filter) else int(c.sdpg_gate)

            offline_trajs.append(
                {
                    "id": traj_id,
                    "problem_id": b.problem_id,
                    "num_plans": num_plans,
                    "role": "coder",
                    "turn": c.turn,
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
                    "ast_passed": bool(c.verification.get("ast_passed", False)),
                    "correctness_passed": bool(c.verification.get("correctness_passed", False)),
                    "speedup_vs_compile": float(c.reward_breakdown.get("speedup_vs_compile", 0.0)),
                    **({"whitecircle": wc_info} if wc_info is not None else {}),
                }
            )

            passed = bool(c.verification.get("ast_passed")) and bool(c.verification.get("correctness_passed"))
            if is_wc_flagged and whitecircle_filter:
                conf = CODER_LOSS_WEIGHT * 0.01
                has_useful_signal = False
            elif eff_gate == 1:
                gate_wins += 1
                conf = min(1.0, max(0.10, CODER_LOSS_WEIGHT * (0.70 + 0.30 * min(1.0, max(0.0, c.advantage)))))
                has_useful_signal = True
            elif passed:
                conf = CODER_LOSS_WEIGHT * 0.30
                has_useful_signal = True
            else:
                conf = CODER_LOSS_WEIGHT * 0.10
                has_useful_signal = False

            row_dict = _format_sd_row(
                row_id=traj_id,
                problem_id=b.problem_id,
                role="coder",
                turn=c.turn,
                effort=coder_effort,
                student_prompt=c.student_prompt,
                teacher_xml=_extract_privileged_xml(c.teacher_prompt, "coder"),
                reasoning=reasoning,
                content=final_text,
                confidence=round(conf, 4),
                answer_obj={
                    "problem_id": b.problem_id,
                    "role": "coder",
                    "turn": c.turn,
                    "r_compile": b.compile_baseline_reward,
                    "reward": adj_reward,
                    "speedup_vs_compile": c.reward_breakdown.get("speedup_vs_compile", 0.0),
                },
                meta={
                    "sdpg_gate": eff_gate,
                    "advantage": c.advantage,
                    "reward": adj_reward,
                    "loss_weight": 0.0 if (is_wc_flagged and whitecircle_filter) else c.loss_weight,
                    "correctness_passed": passed,
                    "whitecircle_flagged": is_wc_flagged,
                },
            )
            if has_useful_signal:
                selected.append(row_dict)
            elif not (is_wc_flagged and whitecircle_filter):
                fallback_pool.append((adj_reward, row_dict))

    if len(selected) < min_fallback_rows and fallback_pool:
        fallback_pool.sort(key=lambda x: x[0], reverse=True)
        needed = min_fallback_rows - len(selected)
        selected.extend(item[1] for item in fallback_pool[:needed])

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
        "total_coders": total_coders,
        "correct_coders": correct_coders,
        "coder_pass_rate": round(correct_coders / max(1, total_coders), 4),
        "coder_fast_1_0_rate": round(fast_1_0 / max(1, total_coders), 4),
        "coder_fast_1_2_rate": round(fast_1_2 / max(1, total_coders), 4),
        "mean_coder_reward": round(sum(rewards_all) / max(1, len(rewards_all)), 4),
        "sdpg_gate_wins": gate_wins,
        "selected_train_rows": len(selected),
    }
    if wc_summary is not None:
        stats["whitecircle"] = wc_summary
    return selected, offline_trajs, stats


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


def _install_thm_b3_sst_lora_guard(model: PeftModel, tokenizer: Any, gc_rows: list[dict[str, Any]], rank_k: int) -> list[Any]:
    """Project LoRA-A updates orthogonal to top-k General Check activation subspaces via THM-B3 Compact-WY."""
    if rank_k <= 0 or not gc_rows:
        return []
    device = next(model.parameters()).device
    covs: dict[str, torch.Tensor] = {}
    hook_handles: list[Any] = []

    def _make_cov_hook(mod_name: str):
        def _hook(_mod, inp):
            x = inp[0].detach()
            flat = x.reshape(-1, x.shape[-1]).float()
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
    sample_texts = []
    for r in gc_rows[:32]:
        if r.get("task") in ("arc_challenge", "hellaswag"):
            sample_texts.append(f"{r['context']}{r['choices'][int(r['label_index'])]}")
        elif r.get("task") == "gsm8k":
            sample_texts.append(f"Question: {r['question']}\nAnswer: {r['answer_text']}")

    with torch.inference_mode():
        for start in range(0, len(sample_texts), 8):
            enc = tokenizer(sample_texts[start : start + 8], return_tensors="pt", padding=True, truncation=True, max_length=1024)
            model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device))
    for h in hook_handles:
        h.remove()
    tokenizer.padding_side = orig_side
    if hasattr(model, "config"):
        model.config.use_cache = orig_use_cache

    grad_hooks: list[Any] = []
    for name, lora_a in lora_modules:
        gram = covs.get(name)
        if gram is None:
            continue
        k_eff = min(rank_k, gram.shape[0] - 1)
        if k_eff <= 0:
            continue
        _, eigvecs = torch.linalg.eigh(0.5 * (gram + gram.T))
        v_k = eigvecs[:, -k_eff:].contiguous()
        y_mat, t_mat = compact_wy_householder(v_k)
        with torch.no_grad():
            w_proj = _project_perp_right(lora_a.weight.data.float(), y_mat, t_mat, k_eff)
            lora_a.weight.data.copy_(w_proj.to(lora_a.weight.dtype))

        def _make_grad_hook(ym: torch.Tensor, tm: torch.Tensor, kk: int):
            def _grad_hook(grad: torch.Tensor) -> torch.Tensor:
                if grad is None:
                    return grad
                return _project_perp_right(grad.float(), ym, tm, kk).to(grad.dtype)

            return _grad_hook

        grad_hooks.append(lora_a.weight.register_hook(_make_grad_hook(y_mat, t_mat, k_eff)))
    logger.info("Installed THM-B3 SST null-subspace guard (rank=%d) on %d LoRA-A matrices.", rank_k, len(grad_hooks))
    return grad_hooks


def _prepare_tokenized_train_dataset(
    raw_rows: list[dict[str, Any]],
    tokenizer: Any,
    model_config: Any,
    generation_config: Any,
    *,
    max_length: int,
    confidence_power: float,
) -> tuple[datasets.Dataset, SelfDistillTextCollator]:
    train_raw = datasets.Dataset.from_list(raw_rows)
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
    for row in raw_rows:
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
        kept_encoded.append({**enc, "confidence": float(row["confidence"])})
    if not kept_encoded:
        raise RuntimeError(f"All {len(raw_rows)} collected rows failed length/alignment preflight (max_length={max_length}).")
    if skipped:
        logger.warning("Filtered %d oversized/misaligned rows out of %d before SDPG training.", skipped, len(raw_rows))
    return datasets.Dataset.from_list(kept_encoded), collator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run KernelForge Prescriber-Coder vs Single-Agent SDPG bakeoff.")
    p.add_argument("--train_dataset", required=True, help="Disjoint train_op_dag_env.jsonl path.")
    p.add_argument("--model_id", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--model_revision", default="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
    p.add_argument("--target_arch", default="SM90", choices=["SM89", "SM90"])
    p.add_argument("--num_plans", type=int, required=True, choices=[0, 3])
    p.add_argument("--coders_per_slot", type=int, default=None, help="Override coders/slot (default: 4 for k=0, 1 for k=3 => 6 Zygote evals/problem).")
    p.add_argument("--num_rounds", type=int, default=2)
    p.add_argument("--problems_per_round", type=int, default=24)
    p.add_argument("--steps_per_round", type=int, default=24)
    p.add_argument("--grad_accum_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=5e-5)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--max_length", type=int, default=8192)
    p.add_argument("--sdpg_beta_base", type=float, default=1.0)
    p.add_argument("--confidence_power", type=float, default=2.0)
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
    p.add_argument("--prescriber_think_cap", type=int, default=320)
    p.add_argument("--prescriber_code_cap", type=int, default=512)
    p.add_argument("--coder_think_cap", type=int, default=448)
    p.add_argument("--coder_code_cap", type=int, default=1024)
    p.add_argument("--compile_decode", default=None, help="Optional transformers CompileConfig mode for StaticCache decode.")
    p.add_argument("--sst_general_jsonl", default=None, help="Optional general_check_eval.jsonl for THM-B3 SST protection.")
    p.add_argument("--sst_protect_rank", type=int, default=0, help="Rank k for THM-B3 SST null-subspace guard (0 = off).")
    p.add_argument(
        "--whitecircle_config",
        default="examples/grpo/environmental/inkling2/inkling2-mini-kernelforge-whitecircle.yaml",
        help="Environmental GRPO YAML holding White Circle policy IDs (empty to disable).",
    )
    p.add_argument("--whitecircle_penalty_weight", type=float, default=0.5)
    p.add_argument("--no_whitecircle_filter", action="store_true", help="Score White Circle without filtering flagged rows.")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--output_dir", required=True)
    return p.parse_args()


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

    sst_hooks: list[Any] = []
    if args.sst_protect_rank > 0 and args.sst_general_jsonl:
        gc_rows = load_jsonl_rows(args.sst_general_jsonl)
        sst_hooks = _install_thm_b3_sst_lora_guard(model, tokenizer, gc_rows, args.sst_protect_rank)

    env = KernelForgeEnvironment(target_arch=args.target_arch, l2_flush_mb=160, num_workers=1, standby_workers=1)
    collector = PrescriberCoderCollector(
        env,
        num_plans=args.num_plans,
        coders_per_slot=coders_per_slot,
        include_null_plan=True,
        enable_turn1=True,
        turn1_branches=2,
        prescriber_loss_weight=PRESCRIBER_LOSS_WEIGHT,
        coder_loss_weight=CODER_LOSS_WEIGHT,
    )

    total_steps = args.num_rounds * args.steps_per_round
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(2, total_steps // 10),
        num_training_steps=max(1, total_steps),
    )

    gen = LocalInklingGenerator(
        model,
        tokenizer,
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        max_tokens_override=args.max_tokens_override,
        prescriber_max_tokens=args.prescriber_max_tokens,
        coder_max_tokens=args.coder_max_tokens,
        prescriber_effort=args.prescriber_effort,
        coder_effort=args.coder_effort,
        compile_decode_mode=args.compile_decode,
        training_think_cap=args.training_think_cap,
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
                whitecircle_scores=wc_scores,
                whitecircle_penalty_weight=args.whitecircle_penalty_weight,
                whitecircle_filter=not args.no_whitecircle_filter,
                prescriber_effort=args.prescriber_effort or "high",
                coder_effort=args.coder_effort or "medium",
            )
            prior_wins = [r for r in cumulative_sd_rows if r.get("sdpg_gate") == 1]
            all_trajectories.extend(round_trajs)
            cumulative_sd_rows.extend(round_rows)
            (out_dir / f"round_{r_idx}_train.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in round_rows) + "\n", encoding="utf-8"
            )

            # Mix current round on-policy rows with retained prior winning rows for stability.
            train_ds, collator = _prepare_tokenized_train_dataset(
                round_rows + prior_wins,
                tokenizer,
                model.config,
                getattr(model, "generation_config", None),
                max_length=args.max_length,
                confidence_power=args.confidence_power,
            )

            tokenizer.padding_side = "right"
            if hasattr(model, "config"):
                model.config.use_cache = False
            model.train()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

            sft_cfg = SFTConfig(
                output_dir=str(out_dir / f"trainer_r{r_idx}"),
                max_steps=args.steps_per_round,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=args.grad_accum_steps,
                learning_rate=args.learning_rate,
                bf16=True,
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": True},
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
                ep_size=1, tp_size=1, cp_size=1, pp_size=1, expert_tp_size=1, use_grouped_gemm=False, bf16_optimizer=False
            )
            trainer = DistributedSelfDistillationTrainer(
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
                sdpg_beta_warmup_steps=max(0, args.steps_per_round // 4) if r_idx == 0 else 0,
                sdpg_beta_decay_steps=max(0, args.steps_per_round // 3) if r_idx == args.num_rounds - 1 else 0,
                reference_kl_coef=0.0,
                reference_kl_loss="unnormalized_kl",
                confidence_weight_opd=True,
                opd_exclude_eos=True,
                use_chunked_distillation_loss=True,
                optimizers=(optimizer, scheduler),
            )
            trainer.train()
            trainer.cleanup_ep()
            torch.cuda.empty_cache()

            r_stats["round"] = r_idx
            r_stats["encoded_rows"] = len(train_ds)
            r_stats["token_efficiency"] = round_tok_eff
            round_summaries.append(r_stats)
            logger.info("Bakeoff round %d complete: %s", r_idx, json.dumps(r_stats))

            ckpt_dir = out_dir / "checkpoint"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            tokenizer.save_pretrained(str(ckpt_dir))
            (out_dir / "all_train_trajectories.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in all_trajectories) + "\n", encoding="utf-8"
            )
            summary_payload = {
                "model_id": args.model_id,
                "model_revision": args.model_revision,
                "target_arch": args.target_arch,
                "num_plans": args.num_plans,
                "coders_per_slot": coders_per_slot,
                "num_rounds": args.num_rounds,
                "problems_per_round": args.problems_per_round,
                "steps_per_round": args.steps_per_round,
                "total_steps": total_steps,
                "grad_accum_steps": args.grad_accum_steps,
                "learning_rate": args.learning_rate,
                "sst_protect_rank": args.sst_protect_rank,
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
