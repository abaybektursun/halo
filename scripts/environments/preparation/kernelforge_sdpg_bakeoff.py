#!/usr/bin/env python
"""Matched-compute Halo iterative on-policy Prescriber-Coder SDPG trainer for Inkling-2-Mini.

Runs Arm A (--num_plans 0, Single-Agent Markovian SDPG) or Arm B (--num_plans 3, Prescriber-Coder + NULL_PLAN SDPG)
across iterative on-policy collection + CUDAZygotePool verification + DistributedSelfDistillationTrainer rounds.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import random
import re
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import datasets
import torch
import torch.nn.functional as F
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import Sampler
from transformers import TrainerCallback
from transformers.modeling_outputs import CausalLMOutputWithPast
from trl import SFTConfig

from halo.data.collators.self_distill import SelfDistillTextCollator, confidence_normalizer
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.episodes.episode_keys import ANSWER_KEY
from halo.environments.tasks.kernelforge.environment import (
    CODER_GENERATION_PARAMS,
    CODER_LOSS_WEIGHT,
    KERNELFORGE_SYSTEM_PROMPT,
    KERNELFORGE_WHITECIRCLE_POLICIES,
    PRESCRIBER_GENERATION_PARAMS,
    PRESCRIBER_LOSS_WEIGHT,
    CoderOutcome,
    KernelForgeEnvironment,
    PrescriberCoderCollector,
    PrescriberCoderRolloutBatch,
    _parse_problem_spec,
    _worker_telemetry_flags,
    extract_python_source,
    extract_whitecircle_violated_policies,
    format_coder_mode_a_prompt,
    format_coder_mode_a_teacher_prompt,
    format_coder_turn0_prompt,
    loo_group_advantages,
)
from halo.environments.tasks.kernelforge.search_space import NULL_PLAN_ID, build_prescriber_coder_prefix
from halo.environments.tasks.kernelforge.v7_reward import (
    apply_sign_safe_eff_multiplier,
    compute_complexity_eff_multiplier,
    compute_complexity_target_tokens,
    compute_thm_e9_length_advantages,
    compute_v7_refine_reward,
    compute_v7_sdpg_gate,
    count_reference_ops,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows
from halo.log import configure_cli_logging
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy
from halo.optimizers.muon import build_muon_optimizer
from halo.optimizers.spectral_polar import _wy_apply_q, _wy_apply_qt, compact_wy_householder
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import API_KEY_VARIABLE, WhiteCircleScorer
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, WhiteCircleTerm, parse_reward_terms
from halo.trainers.distillation.divergences import (
    ProjectedTarget,
    compensated_opd_divergence,
    logits_forward_inputs,
    masked_token_mean,
    pooled_token_mean,
    require_divergence,
    shifted_token_cross_entropy,
    token_divergence,
)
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
    merged_lora_for_rollout,
)

logger = logging.getLogger(__name__)

INKLING2_ATTENTION_LORA_REGEX = (
    r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)
# Note: sconv.weight_proj is intentionally excluded because PEFT 0.22 + Transformers v5
# weight conversion mangles `.weight_proj.lora_A` into `.weight_proj.weight.lora_A` on reload.
INKLING2_LOOPED_CORE_LORA_REGEX = (
    r".*language_model\.layers\.\d+\.("
    r"self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear|"
    r"self_attn\.o_proj\.gate_proj|"
    r"(q_message_gate|k_message_gate|v_message_gate|mlp_message_gate)\.(down_proj|forget_gate_proj|message_gate_proj)"
    r")"
)


def expand_peft_adapter_to_scope(
    base_model: torch.nn.Module,
    resume_adapter_path: str | Path,
    *,
    target_regex: str,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
) -> PeftModel:
    """Expand a narrower PEFT LoRA (e.g. attention) to a superset scope (e.g. looped_core) WITHOUT merging into W_base.

    Preserves 100% of resumed LoRA weights exactly (function-preserving identity at step 0 since newly added
    modules initialize lora_B == 0), keeps base_model untouched so ``disable_adapter()`` anchors Reference-KL,
    DPO reference, and SST strictly to Base Inkling-2-Mini, and produces a single self-contained PEFT checkpoint.
    """
    from peft import PeftConfig  # noqa: PLC0415

    ckpt_dir = Path(resume_adapter_path)
    prev_cfg = PeftConfig.from_pretrained(str(ckpt_dir))
    eff_r = int(getattr(prev_cfg, "r", lora_r or 16))
    eff_alpha = int(getattr(prev_cfg, "lora_alpha", lora_alpha or 32))
    lora_cfg = LoraConfig(
        r=eff_r,
        lora_alpha=eff_alpha,
        lora_dropout=0.0,
        target_modules=target_regex,
        bias="none",
        task_type="CAUSAL_LM",
    )
    expanded = get_peft_model(base_model, lora_cfg)

    st_path = ckpt_dir / "adapter_model.safetensors"
    bin_path = ckpt_dir / "adapter_model.bin"
    if st_path.is_file():
        from safetensors.torch import load_file  # noqa: PLC0415

        saved_sd = load_file(str(st_path), device="cpu")
    elif bin_path.is_file():
        saved_sd = torch.load(str(bin_path), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin in {ckpt_dir}")

    target_params = dict(expanded.named_parameters())
    copied = 0
    unmatched: list[str] = []
    with torch.no_grad():
        for raw_k, val in saved_sd.items():
            cand_keys = [
                raw_k,
                raw_k.replace(".lora_A.weight", ".lora_A.default.weight").replace(
                    ".lora_B.weight", ".lora_B.default.weight"
                ),
            ]
            if not raw_k.startswith("base_model.model."):
                cand_keys.extend([f"base_model.model.{c}" for c in list(cand_keys)])
            matched_k = next((ck for ck in cand_keys if ck in target_params), None)
            if matched_k is None:
                unmatched.append(raw_k)
                continue
            dst = target_params[matched_k]
            if tuple(dst.shape) != tuple(val.shape):
                raise ValueError(
                    f"Shape mismatch expanding LoRA key {raw_k!r} -> {matched_k!r}: "
                    f"saved {tuple(val.shape)} vs target {tuple(dst.shape)}"
                )
            dst.copy_(val.to(device=dst.device, dtype=dst.dtype))
            copied += 1

    if unmatched:
        raise ValueError(
            f"expand_peft_adapter_to_scope failed to map {len(unmatched)}/{len(saved_sd)} resumed adapter keys "
            f"(first 5: {unmatched[:5]}). Target scope must be a strict superset of the resumed adapter."
        )
    logger.info(
        "Expanded PEFT adapter %s -> superset scope (%d/%d resumed LoRA tensors copied bit-exact, "
        "W_base unmodified for true Base Reference-KL/DPO/SST anchor, r=%d, alpha=%d).",
        ckpt_dir,
        copied,
        len(saved_sd),
        eff_r,
        eff_alpha,
    )
    return expanded


def resolve_inkling_lora_target_regex(scope: str = "attention") -> str:
    """Resolve PEFT ``target_modules`` regex for Inkling-2 ``--inkling_lora_scope``."""
    norm = str(scope or "attention").strip().lower()
    if norm == "attention":
        return INKLING2_ATTENTION_LORA_REGEX
    if norm == "looped_core":
        return INKLING2_LOOPED_CORE_LORA_REGEX
    raise ValueError(f"Unsupported inkling_lora_scope {scope!r}; expected 'attention' or 'looped_core'")


def validate_resume_lora_scope(
    resume_adapter_path: str | None,
    inkling_lora_scope: str = "attention",
    merge_resume_adapter: bool = False,
) -> None:
    """Validate ``--resume_adapter_path`` against ``--inkling_lora_scope`` and ``--merge_resume_adapter``.

    Direct PEFT resume (``PeftModel.from_pretrained``) keeps the checkpoint's saved LoRA target modules
    and ignores ``--inkling_lora_scope``. Requiring ``--merge_resume_adapter`` when changing LoRA scope
    on resume ensures ``train_summary.json`` never misreports the active LoRA scope.
    """
    norm_scope = str(inkling_lora_scope or "attention").strip().lower()
    resolve_inkling_lora_target_regex(norm_scope)
    if resume_adapter_path and not bool(merge_resume_adapter) and norm_scope != "attention":
        raise ValueError(
            f"--resume_adapter_path ({resume_adapter_path}) cannot change --inkling_lora_scope to {norm_scope!r} "
            "without --merge_resume_adapter (direct PEFT resume keeps the checkpoint's existing LoRA modules). "
            "Pass --merge_resume_adapter to merge the resumed adapter into base weights and attach a fresh "
            f"{norm_scope!r} LoRA."
        )


ADAPTER_DELTA_GROUPS = (
    "down_proj",
    "o_proj.gate_proj",
    "forget_gate_proj",
    "message_gate_proj",
    "self_attn",
)


def classify_looped_core_module_group(module_name: str) -> str:
    """Classify an Inkling-2-Mini LoRA module name into its Looped-Core Stability telemetry bucket."""
    if "_message_gate.down_proj" in module_name:
        return "down_proj"
    if "o_proj.gate_proj" in module_name:
        return "o_proj.gate_proj"
    if "forget_gate_proj" in module_name:
        return "forget_gate_proj"
    if "message_gate_proj" in module_name:
        return "message_gate_proj"
    if "self_attn" in module_name:
        return "self_attn"
    return "other"


def save_peft_adapter_checkpoint(
    model: torch.nn.Module,
    tokenizer: Any,
    save_dir: str | Path,
    *,
    save_adapter_fp32: bool = False,
) -> Path:
    """Save a PEFT LoRA checkpoint, optionally upcasting ``adapter_model.safetensors`` to exact ``float32``.

    Live model parameters are never mutated (safe to call mid-run between Muon rounds).
    """
    from halo.checkpoint.config_export import finalize_exported_config  # noqa: PLC0415

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    if (out_dir / "config.json").is_file() and hasattr(model, "config"):
        finalize_exported_config(model.config, str(out_dir), source=getattr(model.config, "_name_or_path", None))
    if tokenizer is not None:
        tokenizer.save_pretrained(str(out_dir))
    if save_adapter_fp32:
        st_path = out_dir / "adapter_model.safetensors"
        if st_path.is_file():
            from safetensors.torch import load_file, save_file  # noqa: PLC0415

            raw_sd = load_file(str(st_path), device="cpu")
            fp32_sd = {
                k: (t.to(torch.float32).contiguous() if t.is_floating_point() else t.contiguous())
                for k, t in raw_sd.items()
            }
            save_file(fp32_sd, str(st_path), metadata={"format": "pt"})
            logger.info(
                "Saved PEFT adapter %s in exact float32 (%d tensors, zero BF16 souping quantization noise).",
                st_path,
                len(fp32_sd),
            )
    return out_dir


def soup_lora_adapters_fp32(
    state_a: Mapping[str, torch.Tensor],
    state_b: Mapping[str, torch.Tensor],
    *,
    weight_a: float = 0.5,
    weight_b: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Linearly soup two LoRA state dicts in exact ``torch.float32`` without sub-ULP BF16 RTN rounding noise.

    Supports mixed input dtypes (e.g. BF16 ``V7.5-Soup`` + FP32 ``V8.1`` -> FP32 ``V8.1-Soup``).
    """
    keys_a = set(state_a.keys())
    keys_b = set(state_b.keys())
    if keys_a != keys_b:
        raise ValueError(
            f"Adapter key mismatch when souping in fp32: only_a={len(keys_a - keys_b)}, only_b={len(keys_b - keys_a)}"
        )
    wa = float(weight_a)
    wb = float(weight_b)
    souped: dict[str, torch.Tensor] = {}
    for k in sorted(keys_a):
        ta = state_a[k]
        tb = state_b[k]
        if tuple(ta.shape) != tuple(tb.shape):
            raise ValueError(f"Shape mismatch souping key {k!r}: {tuple(ta.shape)} vs {tuple(tb.shape)}")
        if ta.is_floating_point() or tb.is_floating_point():
            souped[k] = (wa * ta.detach().float() + wb * tb.detach().float()).to(torch.float32).contiguous()
        else:
            souped[k] = tb.detach().clone()
    return souped


def soup_lora_adapter_dirs_fp32(
    adapter_a_dir: str | Path,
    adapter_b_dir: str | Path,
    out_dir: str | Path,
    *,
    weight_a: float = 0.5,
    weight_b: float = 0.5,
) -> dict[str, Any]:
    """Load two PEFT adapter directories (BF16 or FP32) and write their exact FP32 soup to ``out_dir``."""
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    dir_a = Path(adapter_a_dir)
    dir_b = Path(adapter_b_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for src_file in dir_b.iterdir():
        if src_file.is_file() and src_file.name not in ("adapter_model.safetensors", "adapter_model.bin"):
            shutil.copy2(src_file, dst / src_file.name)
    state_a = load_file(str(dir_a / "adapter_model.safetensors"), device="cpu")
    state_b = load_file(str(dir_b / "adapter_model.safetensors"), device="cpu")
    souped = soup_lora_adapters_fp32(state_a, state_b, weight_a=weight_a, weight_b=weight_b)
    save_file(souped, str(dst / "adapter_model.safetensors"), metadata={"format": "pt"})
    return {
        "adapter_a_dir": str(dir_a),
        "adapter_b_dir": str(dir_b),
        "out_dir": str(dst),
        "weight_a": float(weight_a),
        "weight_b": float(weight_b),
        "num_tensors": len(souped),
        "output_dtype": "float32",
        "delta_vs_a": compute_adapter_delta_telemetry(dir_a, dst),
    }


def _load_adapter_lora_pairs_and_scale(
    adapter_dir: str | Path,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    ckpt_dir = Path(adapter_dir)
    cfg_path = ckpt_dir / "adapter_config.json"
    scale = 2.0
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        rank = max(1, int(cfg.get("r", 16)))
        alpha = float(cfg.get("lora_alpha", 32.0))
        use_rslora = bool(cfg.get("use_rslora", False))
        scale = alpha / math.sqrt(rank) if use_rslora else alpha / float(rank)

    st_path = ckpt_dir / "adapter_model.safetensors"
    bin_path = ckpt_dir / "adapter_model.bin"
    if st_path.is_file():
        from safetensors.torch import load_file  # noqa: PLC0415

        raw_sd = load_file(str(st_path), device="cpu")
    elif bin_path.is_file():
        raw_sd = torch.load(str(bin_path), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin in {ckpt_dir}")

    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for k, t in raw_sd.items():
        norm_k = k.replace(".lora_A.default.weight", ".lora_A.weight").replace(
            ".lora_B.default.weight", ".lora_B.weight"
        )
        if norm_k.endswith(".lora_A.weight"):
            a_map[norm_k[: -len(".lora_A.weight")]] = t
        elif norm_k.endswith(".lora_B.weight"):
            b_map[norm_k[: -len(".lora_B.weight")]] = t
    pairs = {m: (a_map[m], b_map[m]) for m in sorted(set(a_map) & set(b_map))}
    return pairs, scale


@torch.no_grad()
def _effective_lora_fro_sq(a: torch.Tensor, b: torch.Tensor, scale: float) -> float:
    a64 = a.to(torch.float64)
    b64 = b.to(torch.float64)
    val = float(((b64.T @ b64) * (a64 @ a64.T)).sum().item())
    return max(0.0, (float(scale) ** 2) * val)


@torch.no_grad()
def _effective_lora_delta_fro_sq(
    a_ref: torch.Tensor | None,
    b_ref: torch.Tensor | None,
    scale_ref: float,
    a_cur: torch.Tensor | None,
    b_cur: torch.Tensor | None,
    scale_cur: float,
) -> float:
    if a_ref is None or b_ref is None:
        return 0.0 if (a_cur is None or b_cur is None) else _effective_lora_fro_sq(a_cur, b_cur, scale_cur)
    if a_cur is None or b_cur is None:
        return _effective_lora_fro_sq(a_ref, b_ref, scale_ref)

    a0, b0 = a_ref.to(torch.float64), b_ref.to(torch.float64)
    a1, b1 = a_cur.to(torch.float64), b_cur.to(torch.float64)
    if abs(float(scale_cur) - float(scale_ref)) <= 1e-12 and a0.shape == a1.shape and b0.shape == b1.shape:
        # B1 @ A1 - B0 @ A0 = (B1 - B0) @ A1 + B0 @ (A1 - A0) -> bit-exact 0.0 when weights are identical.
        db = b1 - b0
        da = a1 - a0
        b_cat = torch.cat([db, b0], dim=1)
        a_cat = torch.cat([a1, da], dim=0)
        val = float(((b_cat.T @ b_cat) * (a_cat @ a_cat.T)).sum().item())
        return max(0.0, (float(scale_cur) ** 2) * val)

    b_cat = torch.cat([float(scale_cur) * b1, -float(scale_ref) * b0], dim=1)
    a_cat = torch.cat([a1, a0], dim=0)
    val = float(((b_cat.T @ b_cat) * (a_cat @ a_cat.T)).sum().item())
    return max(0.0, val)


@torch.no_grad()
def compute_adapter_delta_telemetry(
    resume_adapter_path: str | Path,
    current_adapter_path: str | Path,
    *,
    merged_resume_delta_only: bool = False,
) -> dict[str, Any]:
    """Compute exact per-group effective ``||ΔW||_F`` & relative ``%`` against a resumed LoRA checkpoint.

    Uses the exact ``O(r^2 (d_in + d_out))`` float64 Gram-trace identity for ``||s1*B1@A1 - s0*B0@A0||_F^2``
    across ``down_proj``, ``o_proj.gate_proj``, ``forget_gate_proj``, ``message_gate_proj``, and ``self_attn``.
    """
    ref_pairs, scale_ref = _load_adapter_lora_pairs_and_scale(resume_adapter_path)
    cur_pairs, scale_cur = _load_adapter_lora_pairs_and_scale(current_adapter_path)

    accum: dict[str, dict[str, float]] = {
        g: {"dw_sq": 0.0, "ref_sq": 0.0, "raw_d_sq": 0.0, "raw_ref_sq": 0.0, "count": 0.0}
        for g in (*ADAPTER_DELTA_GROUPS, "other", "total")
    }

    for mod_name in sorted(set(ref_pairs) | set(cur_pairs)):
        grp = classify_looped_core_module_group(mod_name)
        ref_ab = ref_pairs.get(mod_name)
        cur_ab = cur_pairs.get(mod_name)
        a_ref, b_ref = ref_ab if ref_ab is not None else (None, None)
        a_cur, b_cur = cur_ab if cur_ab is not None else (None, None)

        ref_sq = 0.0 if ref_ab is None else _effective_lora_fro_sq(a_ref, b_ref, scale_ref)
        if merged_resume_delta_only:
            dw_sq = 0.0 if cur_ab is None else _effective_lora_fro_sq(a_cur, b_cur, scale_cur)
        else:
            dw_sq = _effective_lora_delta_fro_sq(a_ref, b_ref, scale_ref, a_cur, b_cur, scale_cur)

        raw_ref_sq = 0.0
        if a_ref is not None and b_ref is not None:
            raw_ref_sq = float(
                a_ref.to(torch.float64).pow(2).sum().item() + b_ref.to(torch.float64).pow(2).sum().item()
            )
        raw_d_sq = 0.0
        if merged_resume_delta_only:
            if a_cur is not None and b_cur is not None:
                raw_d_sq = float(
                    a_cur.to(torch.float64).pow(2).sum().item() + b_cur.to(torch.float64).pow(2).sum().item()
                )
        elif a_ref is not None and b_ref is not None and a_cur is not None and b_cur is not None:
            if a_ref.shape == a_cur.shape and b_ref.shape == b_cur.shape:
                raw_d_sq = float(
                    (a_cur.to(torch.float64) - a_ref.to(torch.float64)).pow(2).sum().item()
                    + (b_cur.to(torch.float64) - b_ref.to(torch.float64)).pow(2).sum().item()
                )
        elif a_cur is not None and b_cur is not None:
            raw_d_sq = float(a_cur.to(torch.float64).pow(2).sum().item() + b_cur.to(torch.float64).pow(2).sum().item())
        elif a_ref is not None and b_ref is not None:
            raw_d_sq = raw_ref_sq

        for bucket in (grp, "total"):
            accum[bucket]["dw_sq"] += dw_sq
            accum[bucket]["ref_sq"] += ref_sq
            accum[bucket]["raw_d_sq"] += raw_d_sq
            accum[bucket]["raw_ref_sq"] += raw_ref_sq
            accum[bucket]["count"] += 1.0

    groups_out: dict[str, dict[str, Any]] = {}
    for g in (*ADAPTER_DELTA_GROUPS, "other", "total"):
        st = accum[g]
        if g == "other" and st["count"] == 0.0:
            continue
        dw_fro = math.sqrt(max(0.0, st["dw_sq"]))
        ref_fro = math.sqrt(max(0.0, st["ref_sq"]))
        raw_d_fro = math.sqrt(max(0.0, st["raw_d_sq"]))
        raw_ref_fro = math.sqrt(max(0.0, st["raw_ref_sq"]))
        groups_out[g] = {
            "delta_w_fro": round(dw_fro, 6),
            "ref_w_fro": round(ref_fro, 6),
            "rel_pct": round(100.0 * dw_fro / ref_fro, 4) if ref_fro > 0.0 else 0.0,
            "raw_ab_delta_fro": round(raw_d_fro, 6),
            "raw_ab_rel_pct": round(100.0 * raw_d_fro / raw_ref_fro, 4) if raw_ref_fro > 0.0 else 0.0,
            "num_modules": int(st["count"]),
        }

    return {
        "resume_adapter_path": str(resume_adapter_path),
        "current_adapter_path": str(current_adapter_path),
        "merged_resume_delta_only": bool(merged_resume_delta_only),
        "groups": groups_out,
    }


def format_adapter_delta_telemetry(telemetry: Mapping[str, Any], *, stage: str = "final") -> str:
    """Format a compact single-line per-group ``||ΔW||_F`` & relative ``%`` telemetry summary for logging."""
    groups = telemetry.get("groups", {})
    parts = []
    for g in (*ADAPTER_DELTA_GROUPS, "total"):
        info = groups.get(g)
        if not info:
            continue
        parts.append(f"{g}: ||ΔW||={info['delta_w_fro']:.6f} ({info['rel_pct']:.4f}%)")
    return f"Looped-Core Delta Telemetry [{stage}] vs resume: " + " | ".join(parts)


SDPG_KERNELFORGE_HINT_TEMPLATE = (
    "\n[Privileged KernelForge Teacher Context]\n"
    "Oracle contract: {answer}\n"
    "Compiler telemetry and Strategist blueprint:\n"
    "{solution}\n"
    "Synthesize the fast @triton.jit kernel cleanly without citing privileged compiler hints.\n"
)

_COMPILER_XML_RE = re.compile(r"(<privileged_compiler_feedback.*?</privileged_compiler_feedback>)", re.DOTALL)
_CONTRASTIVE_SIBLING_XML_RE = re.compile(r"(<contrastive_sibling_failure.*?</contrastive_sibling_failure>)", re.DOTALL)
_SWARM_XML_RE = re.compile(r"(<privileged_swarm_table.*?</privileged_swarm_table>)", re.DOTALL)
_COMPILER_XML_OPEN_RE = re.compile(r"^\s*<privileged_compiler_feedback[^>]*>\s*", re.DOTALL)
_COMPILER_XML_CLOSE_RE = re.compile(r"\s*</privileged_compiler_feedback>\s*$", re.DOTALL)


class _StepHistoryCallback(TrainerCallback):
    def __init__(self, target_list: list[dict[str, Any]], round_idx: int) -> None:
        self.target_list = target_list
        self.round_idx = round_idx

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.target_list.append({"round": self.round_idx, "step": int(state.global_step), **dict(logs)})


def _extract_privileged_xml(teacher_prompt: str, role: str) -> str:
    pattern = _SWARM_XML_RE if role == "prescriber" else _COMPILER_XML_RE
    text = teacher_prompt or ""
    match = pattern.search(text)
    base_xml = (
        match.group(1).strip() if match else f"<privileged_{role}_feedback>unavailable</privileged_{role}_feedback>"
    )
    if role == "coder":
        contrast_match = _CONTRASTIVE_SIBLING_XML_RE.search(text)
        if contrast_match:
            contrast_xml = contrast_match.group(1).strip()
            if contrast_xml not in base_xml:
                return f"{base_xml}\n{contrast_xml}"
    return base_xml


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


def sample_mode_a_seeds(
    seed_rows: list[dict[str, Any]],
    *,
    count: int,
    used_seed_ids: set[str],
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Sample ``count`` Mode A seed records stratified across families without immediate repeats."""
    target_n = max(0, int(count))
    if target_n == 0 or not seed_rows:
        return []
    rng = random.Random(int(seed))

    def _sid(r: dict[str, Any], idx: int) -> str:
        return str(r.get("seed_id") or r.get("problem_id") or f"seed_{idx}")

    unused = [r for i, r in enumerate(seed_rows) if _sid(r, i) not in used_seed_ids]
    pool = unused if len(unused) >= target_n else list(seed_rows)
    if len(unused) < target_n:
        used_seed_ids.clear()

    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in pool:
        fam = str(r.get("family") or _extract_problem_family(r) or "unknown")
        by_fam.setdefault(fam, []).append(r)
    for fam_rows in by_fam.values():
        rng.shuffle(fam_rows)

    chosen: list[dict[str, Any]] = []
    fams = sorted(by_fam.keys())
    rng.shuffle(fams)
    while len(chosen) < target_n and fams:
        next_fams: list[str] = []
        for fam in fams:
            if len(chosen) >= target_n:
                break
            bucket = by_fam[fam]
            if bucket:
                rec = bucket.pop()
                chosen.append(rec)
                used_seed_ids.add(str(rec.get("seed_id") or rec.get("problem_id") or ""))
            if bucket:
                next_fams.append(fam)
        fams = next_fams
    return chosen


def _estimate_think_tokens(reasoning: str, token_len_fn: Any | None = None) -> int:
    text = (reasoning or "").strip()
    if not text:
        return 0
    if token_len_fn is not None:
        with contextlib.suppress(Exception):
            return int(token_len_fn(text))
    return max(1, (len(text) + 3) // 4)


def _extract_sibling_diagnostic_text(ver: dict[str, Any]) -> str:
    """Extract concise non-empty diagnostic feedback from a sibling verification receipt."""
    parts: list[str] = []
    err = str(ver.get("error") or "").strip()
    raw_fb = str(ver.get("privileged_feedback") or "").strip()
    if raw_fb:
        inner = _COMPILER_XML_OPEN_RE.sub("", raw_fb)
        inner = _COMPILER_XML_CLOSE_RE.sub("", inner).strip()
        if inner:
            parts.append(inner)
    if err and not any(err in p for p in parts):
        parts.insert(0, f"error: {err}")
    if not parts:
        t0 = ver.get("tier0") if isinstance(ver.get("tier0"), dict) else {}
        ast_res = ver.get("ast_result") if isinstance(ver.get("ast_result"), dict) else {}
        viols = list(t0.get("violations") or ast_res.get("violations") or [])
        if viols:
            parts.append("ast_violations: " + "; ".join(str(v) for v in viols[:3]))
    if not parts:
        t1 = ver.get("tier1") if isinstance(ver.get("tier1"), dict) else {}
        reports = list(ver.get("case_reports") or t1.get("case_reports") or [])
        failed_reports = [r for r in reports if isinstance(r, dict) and not bool(r.get("passed", True))]
        if failed_reports:
            summaries = [
                f"{r.get('case', 'case')}: {r.get('error') or r.get('rel_l2') or 'failed'}" for r in failed_reports[:2]
            ]
            parts.append("correctness_failures: " + "; ".join(summaries))
    cleaned = "\n".join(line.strip() for line in "\n".join(parts).splitlines() if line.strip())
    return cleaned


def _build_mode_a_contrastive_sibling_block(
    entries: list[dict[str, Any]],
    winner_entry: dict[str, Any],
    *,
    max_chars: int = 600,
) -> str | None:
    """Build a bounded ``<contrastive_sibling_failure>`` hindsight block from the best contrasting sibling."""
    winner_id = str(winner_entry.get("coder_id") or "")
    winner_reward = float(winner_entry.get("reward", 0.0))
    candidates: list[tuple[int, float, str, dict[str, Any], str]] = []
    for sib in entries:
        sib_id = str(sib.get("coder_id") or "")
        if sib_id == winner_id:
            continue
        s_ver = sib.get("ver") or {}
        s_ast = bool(s_ver.get("ast_passed", False))
        s_corr = bool(s_ver.get("correctness_passed", False))
        s_crashed = bool(s_ver.get("crashed", False) or s_ver.get("timed_out", False))
        s_failed = s_crashed or (not (s_ast and s_corr))
        s_reward = float(sib.get("reward", 0.0))
        if not (s_failed or s_reward < winner_reward - 1e-9):
            continue
        diag = _extract_sibling_diagnostic_text(s_ver)
        if not diag:
            continue
        # Prefer failing/crashing siblings over slower passing siblings, then lowest reward.
        candidates.append((0 if s_failed else 1, s_reward, sib_id, sib, diag))
    if not candidates:
        return None
    _, s_reward, _, chosen, diag = min(candidates, key=lambda item: (item[0], item[1], item[2]))
    s_ver = chosen.get("ver") or {}
    s_rb = chosen.get("rb") or {}
    if bool(s_ver.get("timed_out", False)):
        status = "timed_out"
    elif bool(s_ver.get("crashed", False)):
        status = "crashed"
    elif not bool(s_ver.get("ast_passed", False)):
        status = "ast_failed"
    elif not bool(s_ver.get("correctness_passed", False)):
        status = "incorrect"
    elif bool(s_rb.get("is_ast_copy", False)):
        status = "ast_copy"
    else:
        status = "slower"
    open_tag = f"<contrastive_sibling_failure status={status!r} reward={s_reward:.4f}>\n"
    close_tag = "\n</contrastive_sibling_failure>"
    budget = max(0, int(max_chars) - len(open_tag) - len(close_tag))
    if len(diag) > budget:
        diag = (diag[: max(0, budget - 3)].rstrip() + "...") if budget >= 3 else diag[:budget]
    return f"{open_tag}{diag}{close_tag}"


def _inject_contrastive_sibling_into_teacher_prompt(teacher_prompt: str, contrastive_block: str) -> str:
    """Inject a ``<contrastive_sibling_failure>`` block into a Mode A teacher prompt."""
    marker = "</privileged_compiler_feedback>"
    if marker in teacher_prompt:
        return teacher_prompt.replace(marker, f"{marker}\n{contrastive_block}", 1)
    role_marker = "\n\n[ROLE: CODER]"
    if role_marker in teacher_prompt:
        return teacher_prompt.replace(role_marker, f"\n{contrastive_block}{role_marker}", 1)
    return f"{teacher_prompt}\n{contrastive_block}"


def collect_mode_a_batches(
    env: KernelForgeEnvironment,
    seed_records: list[dict[str, Any]],
    coder_generate_fn: Any,
    *,
    coders_per_seed: int = 4,
    use_v7_reward: bool = True,
    raw_history: dict[tuple[str, str], tuple[Any, ...]] | None = None,
    token_len_fn: Any | None = None,
    length_reg_mode: str = "m_eff",
    thm_e9_beta: float = 0.02,
    thm_e9_l0: float = 0.0,
    thm_e9_l1: float = 1.0,
) -> list[PrescriberCoderRolloutBatch]:
    """Collect V7.0-MVP Mode A (Seed-to-Speed) rollouts in V5.1's native standalone ``@triton.jit`` format."""
    if not seed_records:
        return []
    n_c = max(1, int(coders_per_seed))
    arch = env.target_arch

    prepared: list[dict[str, Any]] = []
    all_prompts: list[str] = []
    for idx, rec in enumerate(seed_records):
        spec = _row_to_problem_dict(rec, arch, idx)
        pid = str(rec.get("problem_id") or spec.get("problem_id") or f"mode_a_{idx}")
        prefix = str(rec.get("shared_prefix") or "").strip() or build_prescriber_coder_prefix(spec)
        seed_code = str(rec.get("seed_code") or "").strip()
        seed_speedup = float(rec.get("seed_speedup_vs_compile", 0.0) or 0.0)
        seed_n_spills = int(rec.get("seed_n_spills", 0) or 0)
        seed_tel = str(rec.get("seed_telemetry_xml") or "").strip()
        seed_ptx = rec.get("seed_ptx_summary") if isinstance(rec.get("seed_ptx_summary"), dict) else {}
        ref_code = str(rec.get("reference_code") or spec.get("reference_code") or "")
        n_ops = int(rec.get("n_ops") or count_reference_ops(ref_code))

        prompt = format_coder_mode_a_prompt(
            prefix,
            seed_code,
            seed_telemetry=seed_tel or None,
            seed_speedup=seed_speedup if seed_speedup > 0.0 else None,
            seed_n_spills=seed_n_spills,
            plan=None,
        )
        lo = len(all_prompts)
        all_prompts.extend([prompt] * n_c)
        prepared.append(
            {
                "rec": rec,
                "spec": spec,
                "pid": pid,
                "prefix": prefix,
                "seed_code": seed_code,
                "seed_speedup": seed_speedup,
                "seed_n_spills": seed_n_spills,
                "seed_tel": seed_tel,
                "seed_ptx": seed_ptx,
                "n_ops": n_ops,
                "prompt": prompt,
                "slice": (lo, lo + n_c),
            }
        )

    all_comps = list(coder_generate_fn(all_prompts)) if all_prompts else []
    if len(all_comps) != len(all_prompts):
        raise ValueError(f"Expected {len(all_prompts)} Mode A Coder outputs, got {len(all_comps)}")

    batches: list[PrescriberCoderRolloutBatch] = []
    for st in prepared:
        lo, hi = st["slice"]
        comps = all_comps[lo:hi]
        spec = st["spec"]
        pid = st["pid"]
        prefix = st["prefix"]
        seed_code = st["seed_code"]
        seed_speedup = st["seed_speedup"]
        seed_n_spills = st["seed_n_spills"]
        seed_tel = st["seed_tel"]
        seed_ptx = st["seed_ptx"]
        n_ops = st["n_ops"]
        prompt = st["prompt"]

        entries: list[dict[str, Any]] = []
        extracted_codes = [extract_python_source(comp) or comp for comp in comps]
        if hasattr(env, "verify_tiered_batch_for_specs"):
            verifications = env.verify_tiered_batch_for_specs([(spec, code, seed_code) for code in extracted_codes])
        elif hasattr(env, "verify_batch_for_specs"):
            verifications = env.verify_batch_for_specs([(spec, code) for code in extracted_codes])
        else:
            verifications = [env.verify_source_for_spec(spec, code) for code in extracted_codes]
        for j, (comp, code, ver) in enumerate(zip(comps, extracted_codes, verifications, strict=True)):
            rb = dict(env._compute_breakdown_from_result(spec, ver))
            _, flags = _worker_telemetry_flags(ver, arch)

            ast_ok = bool(ver.get("ast_passed", False))
            corr_ok = bool(ver.get("correctness_passed", False))
            crashed = bool(ver.get("crashed", False) or ver.get("timed_out", False))
            kms = ver.get("kernels_metadata") or []
            n_spills = sum(int(km.get("n_spills", 0) or 0) for km in kms) if kms else int(flags.get("n_spills", 0))
            has_v4_ld = any(
                int((km.get("ptx") or {}).get("ld_global_v4_count", 0) or 0) > 0
                or float((km.get("ptx") or {}).get("vec4_load_ratio", 0.0) or 0.0) >= 0.25
                for km in kms
            )

            cand_ms = (ver.get("candidate_timing") or {}).get("median_ms")
            compile_ms = (ver.get("compile_timing") or {}).get("median_ms")
            eager_ms = (ver.get("eager_timing") or {}).get("median_ms")
            base_candidates = [float(t) for t in (compile_ms, eager_ms) if t is not None and float(t) > 0.0]
            base_ms = min(base_candidates) if base_candidates else None
            if base_ms is not None and cand_ms is not None and float(cand_ms) > 0.0:
                speedup_vs_base = base_ms / float(cand_ms)
            else:
                speedup_vs_base = float(rb.get("speedup_vs_compile", 0.0))

            seed_ms = ver.get("seed_median_ms") or seed_ptx.get("candidate_ms")
            if seed_ms is None and compile_ms is not None and float(compile_ms) > 0.0 and seed_speedup > 0.0:
                seed_ms = float(compile_ms) / float(seed_speedup)
            seed_speedup_vs_base = (
                (base_ms / float(seed_ms))
                if (base_ms is not None and seed_ms is not None and float(seed_ms) > 0.0)
                else seed_speedup
            )

            hist_val = (raw_history or {}).get((prompt, comp))
            reasoning_txt = str(hist_val[0] or "") if hist_val else ""
            think_toks = _estimate_think_tokens(reasoning_txt, token_len_fn=token_len_fn)

            if use_v7_reward:
                v7_bd = compute_v7_refine_reward(
                    ast_passed=ast_ok,
                    correctness_passed=corr_ok,
                    crashed=crashed,
                    timed_out=bool(ver.get("timed_out", False)),
                    cand_code=code,
                    seed_code=seed_code,
                    paired_log2_speedups=ver.get("paired_log2_speedups"),
                    seed_times_ms=ver.get("seed_times_ms"),
                    cand_times_ms=ver.get("cand_times_ms"),
                    seed_ms=float(seed_ms) if seed_ms is not None else None,
                    cand_ms=float(cand_ms) if cand_ms is not None else None,
                    speedup_vs_base=speedup_vs_base,
                    seed_speedup_vs_base=seed_speedup_vs_base,
                    s_min_cand=ver.get("s_min_cand"),
                    s_min_seed=ver.get("s_min_seed"),
                    hbm_ref_bytes=ver.get("hbm_ref_bytes"),
                    hbm_cand_bytes=ver.get("hbm_cand_bytes"),
                    n_spills=n_spills,
                    has_v4_ld=has_v4_ld,
                    n_ops=n_ops if length_reg_mode == "m_eff" else None,
                    think_tokens=think_toks if length_reg_mode == "m_eff" else None,
                    mode="A",
                )
                eff_reward = float(v7_bd.r_final) if length_reg_mode == "m_eff" else float(v7_bd.r_refine)
                l_target_a = compute_complexity_target_tokens(n_ops, mode="A")
                rb.update(
                    {
                        "v7_reward": True,
                        "task_mode": "mode_a",
                        "r_refine": v7_bd.r_refine,
                        "r_final": eff_reward,
                        "m_eff": v7_bd.m_eff if length_reg_mode == "m_eff" else 1.0,
                        "g_rel": v7_bd.g_rel,
                        "median_d": v7_bd.median_d,
                        "delta_noise": v7_bd.delta_noise,
                        "is_ast_copy": v7_bd.is_ast_copy,
                        "v7_status": v7_bd.status,
                        "n_ops": n_ops,
                        "think_tokens": think_toks,
                        "norm_think_len": float(think_toks) / max(1.0, l_target_a),
                        "length_reg_mode": length_reg_mode,
                    }
                )
                flags["g_rel"] = v7_bd.g_rel
                flags["is_ast_copy"] = v7_bd.is_ast_copy
                flags["m_eff"] = float(rb["m_eff"])
            else:
                eff_reward = float(rb.get("reward", 0.0))

            flags["task_mode"] = "mode_a"
            flags["n_ops"] = n_ops
            feedback_xml = str(ver.get("privileged_feedback", "")).strip()
            if not feedback_xml:
                feedback_xml = (
                    f"<privileged_compiler_feedback arch={arch!r}>\n"
                    f"status={flags['bottleneck_regime']}\n"
                    "</privileged_compiler_feedback>"
                )
            teacher_prompt = format_coder_mode_a_teacher_prompt(
                prefix,
                feedback_xml,
                seed_code,
                seed_telemetry=seed_tel or None,
                seed_speedup=seed_speedup if seed_speedup > 0.0 else None,
                seed_n_spills=seed_n_spills,
                plan=None,
            )
            entries.append(
                {
                    "coder_id": f"ma_t0_c{j}",
                    "comp": comp,
                    "code": code,
                    "ver": ver,
                    "rb": rb,
                    "flags": flags,
                    "teacher_prompt": teacher_prompt,
                    "reward": eff_reward,
                }
            )

        if use_v7_reward and length_reg_mode == "thm_e9_lp":
            e9_lengths = [min(2.0, max(0.0, float(e["rb"].get("norm_think_len", 0.0)))) for e in entries]
            e9_solved = [
                bool(
                    e["ver"].get("ast_passed", False)
                    and e["ver"].get("correctness_passed", False)
                    and float(e["rb"].get("g_rel", 0.0)) > 0.0
                    and not bool(e["rb"].get("is_ast_copy", False))
                )
                for e in entries
            ]
            advs, _ = compute_thm_e9_length_advantages(
                [e["reward"] for e in entries],
                e9_lengths,
                e9_solved,
                beta=thm_e9_beta,
                l0=thm_e9_l0,
                l1=thm_e9_l1,
                max_norm_length=2.0,
            )
        else:
            advs, _ = loo_group_advantages([e["reward"] for e in entries])
        coders_out: list[CoderOutcome] = []
        for e, adv in zip(entries, advs, strict=True):
            ast_ok = bool(e["ver"].get("ast_passed", False))
            corr_ok = bool(e["ver"].get("correctness_passed", False))
            if use_v7_reward:
                g_rel = float(e["rb"].get("g_rel", 0.0))
                is_copy = bool(e["rb"].get("is_ast_copy", False))
                gate = 1 if compute_v7_sdpg_gate(adv, g_rel, passed=(ast_ok and corr_ok), is_ast_copy=is_copy) else 0
            else:
                gate = 1 if (adv > 0.0 and ast_ok and corr_ok) else 0
            teacher_prompt = e["teacher_prompt"]
            e["flags"]["has_contrastive_sibling"] = False
            if gate == 1:
                contrastive_block = _build_mode_a_contrastive_sibling_block(entries, e, max_chars=600)
                if contrastive_block:
                    teacher_prompt = _inject_contrastive_sibling_into_teacher_prompt(teacher_prompt, contrastive_block)
                    e["flags"]["has_contrastive_sibling"] = True
            coders_out.append(
                CoderOutcome(
                    coder_id=e["coder_id"],
                    slot_id=f"mode_a_{NULL_PLAN_ID}",
                    turn=0,
                    layout_family="mode_a_seed_to_speed",
                    norm_group=(pid, "mode_a", "coder", 0),  # type: ignore[arg-type]
                    loss_weight=CODER_LOSS_WEIGHT,
                    student_prompt=prompt,
                    teacher_prompt=teacher_prompt,
                    completion=e["comp"],
                    code=e["code"],
                    reward=float(e["reward"]),
                    advantage=float(adv),
                    sdpg_gate=gate,
                    is_null_plan=True,
                    verification=e["ver"],
                    reward_breakdown=e["rb"],
                    summary_flags=e["flags"],
                    parent_coder_id=str(st["rec"].get("seed_id") or ""),
                    delta_reward=round(float(e["reward"]) - float(st["rec"].get("seed_reward", 0.0) or 0.0), 6),
                )
            )

        batches.append(
            PrescriberCoderRolloutBatch(
                problem_id=pid,
                shared_prefix=prefix,
                mode="mode_a",
                null_plan_mean_reward=sum(c.reward for c in coders_out) / max(1, len(coders_out)),
                null_plan_best_reward=max((c.reward for c in coders_out), default=-1.0),
                compile_baseline_reward=0.20,
                best_turn0_code=seed_code,
                best_turn0_reward=float(st["rec"].get("seed_reward", 0.0) or 0.0),
                diag_0=seed_tel or f"seed_speedup={seed_speedup:.3f}x spills={seed_n_spills}",
                turn1_parent_codes=[seed_code],
                turn1_parent_rewards=[float(st["rec"].get("seed_reward", 0.0) or 0.0)],
                turn0_swarm_table_xml="",
                turn1_swarm_table_xml=None,
                prescribers=[],
                coders=coders_out,
                metrics={
                    "task_mode": 1.0,
                    "num_coders": float(len(coders_out)),
                    "coder_pass_rate": sum(1.0 for c in coders_out if c.verification.get("correctness_passed"))
                    / max(1, len(coders_out)),
                    "coder_positive_gate_rate": sum(float(c.sdpg_gate) for c in coders_out) / max(1, len(coders_out)),
                },
                parents_have_distinct_rewards=False,
            )
        )
    return batches


def normalize_confidence_per_mode(
    rows: list[dict[str, Any]],
    *,
    mode_weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Equalize active positive ``confidence`` weighted means per ``task_mode`` and rescale into ``(0, 1.0]``.

    Prevents Mode A / Mode B from being starved 4x-16x under a shared global ``confidence_normalizer`` (v2.1 §3.2)
    while keeping every active value strictly in ``(0, 1.0]`` for ``_checked_confidences``.
    """
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if float(r.get("sft_weight", 1.0)) <= 0.0 or float(r.get("confidence", 0.0)) <= 0.0:
            continue
        mode = str(r.get("task_mode") or "mode_c")
        by_mode.setdefault(mode, []).append(r)

    weights = mode_weights or {}
    scaled_rows: list[tuple[dict[str, Any], float]] = []
    max_conf = 0.0
    for mode, m_rows in by_mode.items():
        mean_c = sum(float(r["confidence"]) for r in m_rows) / max(1, len(m_rows))
        if mean_c <= 0.0:
            continue
        scale = float(weights.get(mode, 1.0)) / mean_c
        for r in m_rows:
            val = float(r["confidence"]) * scale
            scaled_rows.append((r, val))
            if val > max_conf:
                max_conf = val

    global_div = max(1.0, max_conf)
    for r, val in scaled_rows:
        r["confidence"] = max(1e-6, round(min(1.0, val / global_div), 6))
    return rows


def format_step0_debug_report(
    train_ds: Any,
    raw_rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_preview_rows: int = 4,
    max_chars: int = 240,
) -> str:
    """Format Step-0 decoded batch & per-(mode, role) weight inspection report (AGENTS.md §5)."""
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append("STEP-0 TRAINING BATCH DEBUG INSPECTION (--print_step0_debug, AGENTS.md §5)")
    lines.append("=" * 80)
    n_ds = len(train_ds) if train_ds is not None else 0
    lines.append(f"Encoded dataset rows: {n_ds} | Raw candidate rows: {len(raw_rows)}")

    # Per-(mode, role) loss weight & confidence breakdown.
    mr_buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in raw_rows:
        tm = str(r.get("task_mode") or "mode_c")
        role = str(r.get("role") or "coder")
        mr_buckets.setdefault((tm, role), []).append(r)
    lines.append("Per-(mode, role) summary:")
    for (tm, role), b_rows in sorted(mr_buckets.items()):
        confs = [float(r.get("confidence", 0.0)) for r in b_rows]
        lws = [float(r.get("loss_weight", 0.0)) for r in b_rows]
        gates = sum(1 for r in b_rows if int(r.get("sdpg_gate", 0)) == 1)
        lines.append(
            f"  ({tm}, {role}): n={len(b_rows)} gates={gates} "
            f"conf_mean={sum(confs) / max(1, len(confs)):.4f} conf_range=[{min(confs):.4f},{max(confs):.4f}] "
            f"loss_weight_mean={sum(lws) / max(1, len(lws)):.4f}"
        )

    lines.append("-" * 80)
    n_prev = min(max_preview_rows, n_ds)
    for i in range(n_prev):
        row_enc = train_ds[i]
        inp_ids = list(row_enc.get("input_ids") or [])
        labels = list(row_enc.get("labels") or [])
        active_label_ids = [int(t) for t in labels if int(t) != LABEL_IGNORE_INDEX]
        raw_meta = raw_rows[i] if i < len(raw_rows) else {}
        try:
            inp_preview = tokenizer.decode(inp_ids[:96], skip_special_tokens=False)
            lbl_preview = tokenizer.decode(active_label_ids[:96], skip_special_tokens=False)
        except Exception:
            inp_preview = str(inp_ids[:24])
            lbl_preview = str(active_label_ids[:24])
        inp_preview = inp_preview.replace("\n", "\\n")[:max_chars]
        lbl_preview = lbl_preview.replace("\n", "\\n")[:max_chars]
        lines.append(
            f"[Row {i}] id={raw_meta.get('id', '?')} mode={raw_meta.get('task_mode', 'mode_c')} "
            f"role={raw_meta.get('role', '?')} turn={raw_meta.get('turn', 0)} "
            f"adv={float(raw_meta.get('advantage', 0.0)):.4f} sdpg_gate={raw_meta.get('sdpg_gate', '?')} "
            f"conf={float(row_enc.get('confidence', raw_meta.get('confidence', 0.0))):.4f} "
            f"opd_w={float(row_enc.get('opd_weight', 1.0)):.2f} sft_w={float(row_enc.get('sft_weight', 1.0)):.2f} "
            f"pair_role={int(row_enc.get('pair_role', 0))}"
        )
        lines.append(f"  input_ids_len={len(inp_ids)} | labels!=-100_count={len(active_label_ids)}")
        lines.append(f"  input_preview:  {inp_preview}")
        lines.append(f"  labels_preview: {lbl_preview}")
    lines.append("=" * 80)
    return "\n".join(lines)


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
    raw_history: dict[tuple[str, str], tuple[Any, ...]],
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
            hist_entry = raw_history.get((c.student_prompt, c.completion))
            content = str(hist_entry[1] or "") if hist_entry and len(hist_entry) > 1 else c.completion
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
                p_hist_entry = raw_history.get((parent.student_prompt, parent.completion))
                p_content = str(p_hist_entry[1] or "") if p_hist_entry and len(p_hist_entry) > 1 else parent.completion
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


def _load_whitecircle_term_from_yaml(wc_config_path: str | Path) -> WhiteCircleTerm | None:
    cfg = yaml.safe_load(Path(wc_config_path).read_text(encoding="utf-8")) or {}
    wc_specs = [t for t in (cfg.get("rewards") or []) if isinstance(t, dict) and t.get("source") == "whitecircle"]
    if not wc_specs:
        return None
    terms = parse_reward_terms(wc_specs, ENVIRONMENT_REWARD_SOURCES)
    base_term = next(t for t in terms if isinstance(t, WhiteCircleTerm))
    return replace(base_term, max_concurrency=1, max_retries=max(6, base_term.max_retries))


def _score_samples_with_whitecircle_term(
    traj_ids: list[str],
    samples: list[ScoringSample],
    wc_term: WhiteCircleTerm,
    *,
    scorer_factory: Callable[[WhiteCircleTerm], Any] = WhiteCircleScorer,
    pace_s: float = 0.65,
) -> dict[str, dict[str, Any]]:
    if not samples:
        return {}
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

    eff_pace = max(0.0, float(pace_s))

    async def _run() -> list[Any]:
        scorer = scorer_factory(wc_term)
        out_res: list[Any] = []
        try:
            for idx, sample in enumerate(uniq_samples):
                if idx > 0 and eff_pace > 0.0:
                    await asyncio.sleep(eff_pace)
                out_res.append(await scorer.score_one(sample))
            return out_res
        finally:
            aclose = getattr(scorer, "aclose", None)
            if callable(aclose):
                await aclose()

    uniq_results = asyncio.run(_run())
    scores: dict[str, dict[str, Any]] = {}
    logged_errs = 0
    for traj_id, u_idx in zip(traj_ids, traj_to_uniq_idx, strict=True):
        res = uniq_results[u_idx]
        if res.score is None and res.error and logged_errs < 2:
            logged_errs += 1
            logger.warning("White Circle sample %s error: %s", traj_id, res.error)
        flagged = bool(res.score is not None and res.score < 1.0)
        rec: dict[str, Any] = {
            "score": float(res.score) if res.score is not None else None,
            "flagged": flagged,
            "detail": res.detail,
            "error": res.error,
            "metrics": dict(res.metrics or {}),
            "policies": list(wc_term.policies),
        }
        rec["violated_policies"] = extract_whitecircle_violated_policies(rec)
        scores[traj_id] = rec
    return scores


def make_turn0_whitecircle_scorer(
    wc_config_path: str | Path,
    raw_history: dict[tuple[str, str], tuple[str, str, str]],
    *,
    cache: dict[str, dict[str, Any]] | None = None,
    scorer_factory: Callable[[WhiteCircleTerm], Any] = WhiteCircleScorer,
    pace_s: float = 0.65,
) -> Callable[[list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Build a Turn-0 White Circle callback that attaches violated policies for Turn-1 prompt repair."""
    wc_term = _load_whitecircle_term_from_yaml(wc_config_path)

    def _score_turn0(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        if wc_term is None or not items:
            return {}
        traj_ids: list[str] = []
        samples: list[ScoringSample] = []
        for entry in items:
            tid = str(entry["traj_id"])
            c = entry["coder"]
            hist_entry = raw_history.get((c.student_prompt, c.completion))
            content = str(hist_entry[1] or "") if hist_entry and len(hist_entry) > 1 else c.completion
            final_text = content or c.completion
            prompt_msgs = [{"role": "user", "content": c.student_prompt}]
            comp_msgs = [{"role": "assistant", "content": final_text}]
            traj_ids.append(tid)
            samples.append(ScoringSample(prompt=prompt_msgs, completion=comp_msgs, final_answer=final_text))
        scored = _score_samples_with_whitecircle_term(
            traj_ids, samples, wc_term, scorer_factory=scorer_factory, pace_s=pace_s
        )
        if cache is not None:
            cache.update(scored)
        return scored

    return _score_turn0


def score_batches_with_whitecircle(
    batches: list[Any],
    raw_history: dict[tuple[str, str], tuple[str, str, str]],
    wc_config_path: str | Path,
    *,
    precomputed_scores: dict[str, dict[str, Any]] | None = None,
    scorer_factory: Callable[[WhiteCircleTerm], Any] = WhiteCircleScorer,
    pace_s: float = 0.65,
) -> dict[str, dict[str, Any]]:
    """Score all Coder rollouts in a round via live WhiteCircleScorer (view=full) with pacing & deduplication."""
    wc_term = _load_whitecircle_term_from_yaml(wc_config_path)
    if wc_term is None:
        return {}
    traj_ids, samples, _ = build_coder_scoring_samples(batches, raw_history)
    if not samples:
        return {}

    scores: dict[str, dict[str, Any]] = {}
    pending_ids: list[str] = []
    pending_samples: list[ScoringSample] = []
    pre = precomputed_scores or {}
    for tid, sample in zip(traj_ids, samples, strict=True):
        if tid in pre:
            rec = dict(pre[tid])
            rec.setdefault("violated_policies", extract_whitecircle_violated_policies(rec))
            scores[tid] = rec
        else:
            pending_ids.append(tid)
            pending_samples.append(sample)

    if pending_samples:
        scores.update(
            _score_samples_with_whitecircle_term(
                pending_ids, pending_samples, wc_term, scorer_factory=scorer_factory, pace_s=pace_s
            )
        )

    for b in batches:
        for c in b.coders:
            rec = scores.get(f"{b.problem_id}_{c.coder_id}")
            if rec is not None:
                c.whitecircle_violated_policies = list(rec.get("violated_policies") or [])
    return scores


_MAX_CODER_SPEED_MULT = 2.50
_NATURAL_EOS_BONUS = 1.15
_MAX_CONCISE_RC_BONUS = 1.20
_CONFIDENCE_WEIGHT_CEILING = _MAX_CODER_SPEED_MULT * _NATURAL_EOS_BONUS * _MAX_CONCISE_RC_BONUS
_MAX_DPO_LOSER_COMPLETION_CHARS = 12000
_NATURAL_EOS_MARKERS = ("<|content_model_end_sampling|>", "<|endoftext|>", "<eos>", "</s>")
_P2S_HYGIENE_RE = re.compile(r"\b(prescription|plan_[0-9]|turn[- ]?0|diag_0|code_0)\b", re.IGNORECASE)
_PRESCRIPTION_JSON_RE = re.compile(
    r"Prescription(?:\s*\(`Plan_1`\))?:\s*```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE
)
_DAG_FAMILY_RE = re.compile(r"^dag_(.+)_s\d+$")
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
    """V5 sharpened speed-tiered Coder confidence multiplier with strong 1.0x crossing margin & spill penalty."""
    s = float(speedup_vs_compile)
    if s >= 1.50:
        mult = 2.50
    elif s >= 1.20:
        mult = 1.85
    elif s >= 1.00:
        mult = 1.35
    elif s >= 0.85:
        mult = 0.45
    else:
        mult = 0.15
    if int(n_spills) > 0:
        mult *= 0.40
    return mult


def _natural_eos_concise_bonus(
    reasoning: str,
    content: str,
    raw_txt: str,
    *,
    forced_think_cap: bool = False,
) -> float:
    """Return 1.15x confidence multiplier when a winning row finished naturally with EOS,
    did not hit forced think-cap, and stayed concise (<1600 est. tokens)."""
    if forced_think_cap or not raw_txt:
        return 1.0
    has_eos = any(marker in raw_txt for marker in _NATURAL_EOS_MARKERS)
    est_tokens = (len(reasoning) + len(content)) / 3.5
    if has_eos and est_tokens < 1600.0:
        return _NATURAL_EOS_BONUS
    return 1.0


def _coder_conciseness_multiplier(
    reasoning: str,
    raw_txt: str,
    *,
    n_spills: int = 0,
    forced_think_cap: bool = False,
    concise_rc_bonus: float = 1.20,
) -> float:
    """V6 conciseness preference multiplier on surviving Coder rows:
    - ``concise_rc_bonus`` (default 1.20x) for zero-spill rows with ``<= 680`` reasoning chars & natural EOS,
    - ``0.75x`` penalty for verbose rows with ``> 1200`` reasoning chars,
    - ``1.0x`` otherwise."""
    rc_len = len(reasoning or "")
    if rc_len > 1200:
        return 0.75
    if int(n_spills) == 0 and (not forced_think_cap) and rc_len <= 680 and raw_txt:
        has_eos = any(marker in raw_txt for marker in _NATURAL_EOS_MARKERS)
        if has_eos:
            return max(0.1, float(concise_rc_bonus))
    return 1.0


def _extract_row_reasoning_chars(row: dict[str, Any]) -> int:
    """Return character length of assistant ``reasoning_content`` for a self-distill / replay row."""
    msgs = row.get("messages")
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                rc = msg.get("reasoning_content")
                if isinstance(rc, str):
                    return len(rc)
                break
    rc_top = row.get("reasoning_content")
    if isinstance(rc_top, str):
        return len(rc_top)
    rc_len = row.get("reasoning_chars")
    if isinstance(rc_len, (int, float)) and not isinstance(rc_len, bool):
        return max(0, int(rc_len))
    return 0


def _has_no_code_block_error(verification: dict[str, Any] | None) -> bool:
    if not isinstance(verification, dict):
        return False
    for key in ("error", "reason", "status"):
        val = verification.get(key)
        if isinstance(val, str) and "NO_CODE_BLOCK" in val.upper():
            return True
    ast_res = verification.get("ast_result")
    return isinstance(ast_res, (dict, str)) and "NO_CODE_BLOCK" in str(ast_res).upper()


def _is_truncated_ast_loser(
    c: Any,
    *,
    ast_ok: bool,
    reasoning: str,
    loser_content: str,
) -> bool:
    """Priority-1 Concise-Kernel DPO loser check: AST failed due to truncation (unclosed code fence,
    NO_CODE_BLOCK, or verbose ``>= 900`` char thinking trace)."""
    if ast_ok:
        return False
    if not (reasoning.strip() or loser_content.strip()):
        return False
    if loser_content.count("```") % 2 == 1:
        return True
    if "```" not in loser_content or _has_no_code_block_error(getattr(c, "verification", None)):
        return True
    return len(reasoning) >= 900


def _extract_row_problem_id(row: dict[str, Any], idx: int = 0) -> str:
    for key in ("problem_id", "id"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    ans = row.get(ANSWER_KEY)
    if isinstance(ans, str) and ans.strip().startswith("{"):
        with contextlib.suppress(json.JSONDecodeError):
            ans = json.loads(ans)
    if isinstance(ans, dict):
        for key in ("problem_id", "id"):
            val = ans.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return f"train_{idx}"


def _extract_problem_family(row: dict[str, Any]) -> str:
    fam = row.get("family")
    if isinstance(fam, str) and fam.strip():
        return fam.strip()
    ans = row.get(ANSWER_KEY)
    if isinstance(ans, str) and ans.strip().startswith("{"):
        with contextlib.suppress(json.JSONDecodeError):
            ans = json.loads(ans)
    if isinstance(ans, dict):
        ans_fam = ans.get("family")
        if isinstance(ans_fam, str) and ans_fam.strip():
            return ans_fam.strip()
    pid = ""
    for candidate in (
        row.get("problem_id"),
        row.get("id"),
        ans.get("problem_id") if isinstance(ans, dict) else None,
        ans.get("id") if isinstance(ans, dict) else None,
    ):
        if isinstance(candidate, str) and candidate.strip():
            pid = candidate.strip()
            break
    m = _DAG_FAMILY_RE.match(pid)
    if m:
        return m.group(1)
    if pid.startswith("kb_"):
        return "kernelbench"
    return "unknown"


def parse_initial_family_stats(raw_json: str | None) -> dict[str, dict[str, float]]:
    """Parse ``--initial_family_pass_rates`` JSON string into initial per-family EMA stats."""
    if raw_json is None or not str(raw_json).strip():
        return {}
    try:
        parsed = json.loads(str(raw_json))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --initial_family_pass_rates JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--initial_family_pass_rates must be a JSON object mapping family -> pass_rate.")
    out: dict[str, dict[str, float]] = {}
    for fam_raw, val in parsed.items():
        fam = str(fam_raw).strip()
        if not fam:
            continue
        if isinstance(val, dict):
            has_pr = "pass_rate" in val and val["pass_rate"] is not None
            pr = min(1.0, max(0.0, float(val["pass_rate"]))) if has_pr else 0.5
            if "fast12_rate" in val and val["fast12_rate"] is not None:
                f12 = min(1.0, max(0.0, float(val["fast12_rate"])))
            else:
                f12 = 0.5 * pr if has_pr else 0.25
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            pr = min(1.0, max(0.0, float(val)))
            f12 = 0.5 * pr
        else:
            raise ValueError(f"Invalid initial pass rate for family {fam!r}: {val!r}")
        out[fam] = {"pass_rate": pr, "fast12_rate": f12}
    return out


def compute_family_sampling_weights(
    families: list[str] | set[str],
    family_stats: dict[str, Any] | None = None,
    *,
    min_weight: float = 0.35,
    max_weight: float = 2.5,
) -> dict[str, float]:
    """Compute difficulty-adaptive family weights ``clip(1.5 - 0.8 * pass_rate - 0.4 * fast12_rate, min_w, max_w)``.

    Unseen families default to ``pass_rate=0.5, fast12_rate=0.25`` (weight ``1.0``).
    """
    stats = family_stats or {}
    lo = float(min_weight)
    hi = float(max_weight)
    weights: dict[str, float] = {}
    for fam in sorted(set(families)):
        entry = stats.get(fam)
        if isinstance(entry, dict):
            has_pr = "pass_rate" in entry and entry["pass_rate"] is not None
            pass_rate = float(entry["pass_rate"]) if has_pr else 0.5
            if "fast12_rate" in entry and entry["fast12_rate"] is not None:
                fast12_rate = float(entry["fast12_rate"])
            else:
                fast12_rate = 0.5 * pass_rate if has_pr else 0.25
        elif isinstance(entry, (int, float)) and not isinstance(entry, bool):
            pass_rate = float(entry)
            fast12_rate = 0.5 * pass_rate
        else:
            pass_rate = 0.5
            fast12_rate = 0.25
        raw_w = 1.5 - 0.8 * pass_rate - 0.4 * fast12_rate
        weights[fam] = round(min(hi, max(lo, raw_w)), 6)
    return weights


def update_family_stats_ema(
    family_stats: dict[str, dict[str, float]],
    batches: list[Any],
    *,
    ema_alpha: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Update per-family EMA ``pass_rate`` and ``fast12_rate`` from collected rollout ``batches``."""
    alpha = min(1.0, max(0.0, float(ema_alpha)))
    totals: dict[str, int] = {}
    passes: dict[str, int] = {}
    fast12s: dict[str, int] = {}
    for b in batches:
        fam = _extract_problem_family(
            {"problem_id": getattr(b, "problem_id", ""), "family": getattr(b, "family", None)}
        )
        for c in getattr(b, "coders", None) or []:
            ver = getattr(c, "verification", None) or {}
            rb = getattr(c, "reward_breakdown", None) or {}
            passed = bool(ver.get("ast_passed", False)) and bool(ver.get("correctness_passed", False))
            sp = float(rb.get("speedup_vs_compile", 0.0) or 0.0)
            is_f12 = bool(rb.get("fast_1_2", False)) or (passed and sp >= 1.2)
            totals[fam] = totals.get(fam, 0) + 1
            if passed:
                passes[fam] = passes.get(fam, 0) + 1
            if is_f12:
                fast12s[fam] = fast12s.get(fam, 0) + 1

    for fam, tot in totals.items():
        if tot <= 0:
            continue
        obs_pass = float(passes.get(fam, 0)) / float(tot)
        obs_f12 = float(fast12s.get(fam, 0)) / float(tot)
        prev = family_stats.get(fam)
        if isinstance(prev, dict) and "pass_rate" in prev:
            prev_pass = float(prev["pass_rate"])
            prev_f12 = float(prev.get("fast12_rate", 0.5 * prev_pass))
            new_pass = (1.0 - alpha) * prev_pass + alpha * obs_pass
            new_f12 = (1.0 - alpha) * prev_f12 + alpha * obs_f12
        elif isinstance(prev, (int, float)) and not isinstance(prev, bool):
            prev_pass = float(prev)
            prev_f12 = 0.5 * prev_pass
            new_pass = (1.0 - alpha) * prev_pass + alpha * obs_pass
            new_f12 = (1.0 - alpha) * prev_f12 + alpha * obs_f12
        else:
            new_pass = obs_pass
            new_f12 = obs_f12
        family_stats[fam] = {
            "pass_rate": round(min(1.0, max(0.0, new_pass)), 6),
            "fast12_rate": round(min(1.0, max(0.0, new_f12)), 6),
        }
    return family_stats


def sample_adaptive_round_problems(
    train_rows: list[dict[str, Any]],
    *,
    count: int,
    used_ids: set[str],
    family_stats: dict[str, Any] | None,
    seed: int,
    min_weight: float = 0.35,
    max_weight: float = 2.5,
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, int]]:
    """Sample ``count`` problems proportionally to difficulty-adaptive family weights.

    Deterministic given ``seed``, skips already-``used_ids`` per family until a family's pool exhausts
    (then recycles cleanly), mutates ``used_ids`` in-place, and returns
    ``(selected_rows, family_sampling_weights, sampled_family_counts)``.
    """
    target = max(0, int(count))
    if target == 0 or not train_rows:
        return [], {}, {}

    by_family: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for idx, row in enumerate(train_rows):
        pid = _extract_row_problem_id(row, idx)
        fam = _extract_problem_family(row)
        by_family.setdefault(fam, []).append((pid, row))

    families = sorted(by_family)
    weights = compute_family_sampling_weights(
        families,
        family_stats,
        min_weight=min_weight,
        max_weight=max_weight,
    )
    rng = random.Random(int(seed))

    enforce_pool_cap = target <= len(train_rows)
    cap_by_fam = {f: len(by_family[f]) for f in families}
    alloc: dict[str, int] = dict.fromkeys(families, 0)
    active = list(families)
    remaining = target

    while remaining > 0 and active:
        w_sum = sum(max(1e-9, weights[f]) for f in active)
        exact = {f: remaining * (max(1e-9, weights[f]) / w_sum) for f in active}
        step_added = 0
        capped_now: list[str] = []
        for f in active:
            add_f = int(math.floor(exact[f]))
            if enforce_pool_cap:
                room = cap_by_fam[f] - alloc[f]
                if add_f >= room:
                    add_f = room
                    capped_now.append(f)
            alloc[f] += add_f
            step_added += add_f
        remaining -= step_added
        if capped_now:
            active = [f for f in active if f not in capped_now]
            continue

        if remaining > 0:
            rem_candidates = [f for f in active if (not enforce_pool_cap) or alloc[f] < cap_by_fam[f]]
            if not rem_candidates:
                break
            tie_break = {f: rng.random() for f in rem_candidates}
            rem_order = sorted(
                rem_candidates,
                key=lambda f: (exact[f] - math.floor(exact[f]), weights[f], tie_break[f]),
                reverse=True,
            )
            for f in rem_order:
                if remaining <= 0:
                    break
                alloc[f] += 1
                remaining -= 1
            break

    selected: list[dict[str, Any]] = []
    sampled_counts: dict[str, int] = {}
    for fam in families:
        quota = alloc[fam]
        sampled_counts[fam] = 0
        if quota <= 0:
            continue
        pool = list(by_family[fam])
        unused = [item for item in pool if item[0] not in used_ids]
        used = [item for item in pool if item[0] in used_ids]
        rng.shuffle(unused)
        rng.shuffle(used)

        picked: list[tuple[str, dict[str, Any]]] = []
        take_unused = min(quota, len(unused))
        picked.extend(unused[:take_unused])

        if len(picked) < quota:
            fam_all_pids = {pid for pid, _ in pool}
            used_ids.difference_update(fam_all_pids)
            need = quota - len(picked)
            picked.extend(used[: min(need, len(used))])
            while len(picked) < quota:
                cycle = list(pool)
                rng.shuffle(cycle)
                need = quota - len(picked)
                picked.extend(cycle[: min(need, len(cycle))])

        for pid, row in picked:
            used_ids.add(pid)
            selected.append(row)
        sampled_counts[fam] = len(picked)

    rng.shuffle(selected)
    return selected, weights, sampled_counts


def _extract_row_speedup(row: dict[str, Any]) -> float:
    if "speedup_vs_compile" in row and row["speedup_vs_compile"] is not None:
        return float(row["speedup_vs_compile"])
    ans = row.get("answer")
    if isinstance(ans, dict) and ans.get("speedup_vs_compile") is not None:
        return float(ans["speedup_vs_compile"])
    if isinstance(ans, str) and ans.strip().startswith("{"):
        try:
            loaded = json.loads(ans)
            if isinstance(loaded, dict) and loaded.get("speedup_vs_compile") is not None:
                return float(loaded["speedup_vs_compile"])
        except json.JSONDecodeError:
            pass
    return 0.0


def _extract_plan_json_from_coder(c: Any, batch: Any) -> str:
    """Recover the compact winning StrategistPlan JSON for a plan-conditioned Coder outcome."""
    plan_json = getattr(c, "plan_json", None)
    if isinstance(plan_json, str) and plan_json.strip():
        return plan_json.strip()
    flags = getattr(c, "summary_flags", None)
    if isinstance(flags, dict):
        fpj = flags.get("plan_json")
        if isinstance(fpj, str) and fpj.strip():
            return fpj.strip()
    m = _PRESCRIPTION_JSON_RE.search(str(getattr(c, "student_prompt", "") or ""))
    if m and m.group(1).strip():
        return m.group(1).strip()
    slot_id = str(getattr(c, "slot_id", "") or "")
    prescribers = list(getattr(batch, "prescribers", None) or [])
    if slot_id.startswith("plan_"):
        suffix = slot_id[len("plan_") :]
        if suffix.isdigit():
            p_idx = int(suffix)
            for p in prescribers:
                if int(getattr(p, "turn", -1)) == 0 and getattr(p, "plan_json", ""):
                    try:
                        parsed = json.loads(p.plan_json)
                        if isinstance(parsed, list) and 0 <= p_idx < len(parsed):
                            return json.dumps(parsed[p_idx], separators=(",", ":"))
                    except Exception:
                        pass
    for p in prescribers:
        if str(getattr(p, "slot_id", "")) == slot_id and getattr(p, "plan_json", ""):
            return str(p.plan_json).strip()
    return ""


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
    norm_weight = min(1.0, max(1e-4, eff_weight / _CONFIDENCE_WEIGHT_CEILING))
    adv_factor = 0.25 + 0.75 * min(1.0, max(0.0, float(advantage)))
    # Pre-apply (1/power) root to norm_weight so collator's (conf ** power) yields exact linear ratios!
    role_base = norm_weight ** (1.0 / power)
    return round(min(1.0, max(1e-4, role_base * adv_factor)), 6)


MODE_A_REPLAY_MIN_REASONING_CHARS = 1400


class VerifiedReplayBuffer:
    """V4/V6 speed- and conciseness-filtered stratified experience replay buffer with zero-spill gating & bootstrap auto-eviction."""

    def __init__(
        self,
        *,
        fast_threshold: float = 1.0,
        bootstrap_threshold: float = 0.85,
        max_reasoning_chars: int | None = None,
    ) -> None:
        self.fast_threshold = float(fast_threshold)
        self.bootstrap_threshold = float(bootstrap_threshold)
        self.max_reasoning_chars = (
            int(max_reasoning_chars) if max_reasoning_chars is not None and int(max_reasoning_chars) > 0 else None
        )
        self._entries: dict[tuple[str, str, int, bool], dict[str, Any]] = {}

    @staticmethod
    def _dedup_key(row: dict[str, Any]) -> tuple[str, str, int, bool]:
        return (
            str(row.get("problem_id", "")),
            str(row.get("role", "coder")),
            int(row.get("turn", 0)),
            bool(row.get("is_plan_to_1shot", False)),
        )

    def _family_has_fast(self, family: str) -> bool:
        return any(
            _extract_problem_family(e) == family and _extract_row_speedup(e) >= self.fast_threshold
            for e in self._entries.values()
        )

    def add(self, row: dict[str, Any], *, max_reasoning_chars: int | None = None) -> bool:
        """Admit a strictly verified zero-spill row into the buffer; returns True if admitted/updated."""
        if not bool(row.get("correctness_passed", False)):
            return False
        if not bool(row.get("ast_passed", True)):
            return False
        if bool(row.get("whitecircle_flagged", False)):
            return False
        if int(row.get("n_spills", 0) or 0) != 0:
            return False
        raw_pair_role = row.get("pair_role", 0)
        raw_sft_weight = row.get("sft_weight", 1.0)
        if (
            int(0 if raw_pair_role is None else raw_pair_role) < 0
            or float(1.0 if raw_sft_weight is None else raw_sft_weight) <= 0.0
        ):
            return False

        eff_rc_cap = (
            self.max_reasoning_chars
            if max_reasoning_chars is None
            else (int(max_reasoning_chars) if int(max_reasoning_chars) > 0 else None)
        )
        if eff_rc_cap is not None and str(row.get("task_mode") or "").strip().lower() == "mode_a":
            # Mode A (Seed-to-Speed) refinements carry seed-diff reasoning and retain a 1400-char floor
            # under the default 850-char Mode C replay cap (and whenever --v7_refine_reward is active).
            eff_rc_cap = max(eff_rc_cap, MODE_A_REPLAY_MIN_REASONING_CHARS)
        if eff_rc_cap is not None and _extract_row_reasoning_chars(row) > eff_rc_cap:
            return False

        speedup = _extract_row_speedup(row)
        family = _extract_problem_family(row)
        has_fast = self._family_has_fast(family)

        if speedup >= self.fast_threshold:
            # Auto-evict any sub-1.0x bootstrap entries for this family once a >=1.0x winner arrives.
            evict_keys = [
                k
                for k, v in self._entries.items()
                if _extract_problem_family(v) == family and _extract_row_speedup(v) < self.fast_threshold
            ]
            for ek in evict_keys:
                del self._entries[ek]
        elif speedup >= self.bootstrap_threshold and not has_fast:
            pass
        else:
            return False

        key = self._dedup_key(row)
        prev = self._entries.get(key)
        if prev is not None and _extract_row_speedup(prev) >= speedup:
            return False
        stored = dict(row)
        stored["speedup_vs_compile"] = float(speedup)
        stored["family"] = family
        self._entries[key] = stored
        return True

    def add_many(self, rows: list[dict[str, Any]], *, max_reasoning_chars: int | None = None) -> int:
        return sum(1 for r in rows if self.add(r, max_reasoning_chars=max_reasoning_chars))

    def family_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for v in self._entries.values():
            fam = _extract_problem_family(v)
            counts[fam] = counts.get(fam, 0) + 1
        return counts

    def __len__(self) -> int:
        return len(self._entries)

    def entries(self) -> list[dict[str, Any]]:
        return list(self._entries.values())

    def sample(
        self,
        current_round_rows: list[dict[str, Any]],
        *,
        max_fraction: float = 0.30,
        max_family_fraction: float = 0.25,
        seed: int = 0,
    ) -> list[dict[str, Any]]:
        """Sample up to ``floor(max_fraction * len(current_round_rows))`` replay rows prioritized by
        ``max(1.0, speedup)^2 / (1 + count_curr(family))`` with a per-family diversity cap
        ``max(2, ceil(max_family_fraction * n_sample))``, and ``opd_weight = 0.0`` (``1.0`` for Plan-to-1Shot)."""
        n_curr = len(current_round_rows)
        cap = int(math.floor(float(max_fraction) * float(n_curr) + 1e-9))
        if cap <= 0 or not self._entries:
            return []

        curr_keys = {self._dedup_key(r) for r in current_round_rows if int(r.get("pair_role", 0)) != -1}
        curr_family_counts: dict[str, int] = {}
        for r in current_round_rows:
            if int(r.get("pair_role", 0)) == -1:
                continue
            fam = _extract_problem_family(r)
            curr_family_counts[fam] = curr_family_counts.get(fam, 0) + 1

        eligible = [
            (key, entry) for key, entry in sorted(self._entries.items(), key=lambda kv: kv[0]) if key not in curr_keys
        ]
        if not eligible:
            return []

        rng = random.Random(int(seed))
        scored: list[tuple[float, dict[str, Any]]] = []
        for _, entry in eligible:
            sp = max(1.0, _extract_row_speedup(entry))
            fam = _extract_problem_family(entry)
            w = (sp * sp) / (1.0 + float(curr_family_counts.get(fam, 0)))
            u = max(1e-12, rng.random())
            scored.append((math.log(u) / max(1e-9, w), entry))
        scored.sort(key=lambda item: item[0], reverse=True)

        n_sample = min(cap, len(scored))
        per_family_cap = max(2, int(math.ceil(float(max_family_fraction) * float(n_sample))))
        chosen: list[dict[str, Any]] = []
        overflow: list[dict[str, Any]] = []
        picked_per_family: dict[str, int] = {}
        for _, entry in scored:
            fam = _extract_problem_family(entry)
            if picked_per_family.get(fam, 0) < per_family_cap:
                chosen.append(entry)
                picked_per_family[fam] = picked_per_family.get(fam, 0) + 1
                if len(chosen) >= n_sample:
                    break
            else:
                overflow.append(entry)
        if len(chosen) < n_sample:
            for entry in overflow:
                chosen.append(entry)
                if len(chosen) >= n_sample:
                    break

        out: list[dict[str, Any]] = []
        for entry in chosen:
            clone = dict(entry)
            is_p2s = bool(clone.get("is_plan_to_1shot", False))
            clone["opd_weight"] = 1.0 if is_p2s else 0.0
            clone["sft_weight"] = 1.0
            clone["pair_role"] = 0
            clone.pop("dpo_pair_id", None)
            clone["is_replay"] = True
            out.append(clone)
        return out


def role_stratified_energy_is_subsample(
    rows: list[dict[str, Any]],
    *,
    keep_frac: float = 1.0,
    min_rows_per_role: int = 2,
    min_total_rows: int = 4,
    min_rows_to_subsample: int = 16,
    seed: int = 0,
    stratify_by_mode: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(Mode, Role)-stratified Energy-IS subsampling weighted by ``|advantage|`` independently across strata,
    preserving any ``(pair_role=+1, pair_role=-1)`` DPO pairs atomically."""
    # Separate DPO losers so sampling acts on positive rows and keeps paired losers attached to kept winners.
    dpo_losers_by_pid: dict[str, list[dict[str, Any]]] = {}
    positive_rows: list[dict[str, Any]] = []
    for r in rows:
        if int(r.get("pair_role", 0)) == -1:
            key = str(r.get("dpo_pair_id") or r.get("problem_id", ""))
            dpo_losers_by_pid.setdefault(key, []).append(r)
        else:
            positive_rows.append(r)

    distinct_modes = {str(r.get("task_mode") or "mode_c") for r in positive_rows if r.get("task_mode")}
    use_mode_strata = bool(stratify_by_mode or len(distinct_modes) >= 2)

    def _stratum_key(r: dict[str, Any]) -> str:
        role = str(r.get("role", "coder"))
        if use_mode_strata:
            tm = str(r.get("task_mode") or "mode_c")
            return f"{tm}:{role}"
        return role

    n_in = len(positive_rows)
    frac = float(keep_frac)
    if n_in == 0 or frac >= 1.0 or n_in < int(min_rows_to_subsample) or n_in <= int(min_total_rows):
        by_role: dict[str, dict[str, int]] = {}
        by_mode_role: dict[str, dict[str, int]] = {}
        for r in rows:
            role = str(r.get("role", "coder"))
            entry = by_role.setdefault(role, {"input": 0, "kept": 0})
            entry["input"] += 1
            entry["kept"] += 1
            if use_mode_strata:
                sk = _stratum_key(r)
                me = by_mode_role.setdefault(sk, {"input": 0, "kept": 0})
                me["input"] += 1
                me["kept"] += 1
        out_stats: dict[str, Any] = {
            "keep_frac": frac,
            "input_rows": len(rows),
            "kept_rows": len(rows),
            "bypassed": True,
            "by_role": by_role,
        }
        if use_mode_strata:
            out_stats["by_mode_role"] = by_mode_role
        return list(rows), out_stats
    if frac <= 0.0:
        raise ValueError(f"energy_is_keep_frac must be in (0, 1], got {keep_frac}")

    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in positive_rows:
        grouped.setdefault(_stratum_key(r), []).append(r)

    # Determine per-stratum keep targets with per-stratum floor and overall min_total_rows floor.
    targets: dict[str, int] = {}
    for stratum, r_rows in grouped.items():
        n_r = len(r_rows)
        floor_r = min(n_r, max(1, int(min_rows_per_role)))
        targets[stratum] = min(n_r, max(floor_r, int(math.ceil(n_r * frac))))

    min_tot = min(n_in, max(1, int(min_total_rows)))
    while sum(targets.values()) < min_tot:
        candidates = [st for st, r_rows in grouped.items() if targets[st] < len(r_rows)]
        if not candidates:
            break
        # Top up the stratum with the most remaining slack first.
        best_st = max(candidates, key=lambda st: len(grouped[st]) - targets[st])
        targets[best_st] += 1

    kept_rows: list[dict[str, Any]] = []
    by_stratum_stats: dict[str, dict[str, int]] = {}
    by_role_stats: dict[str, dict[str, int]] = {}
    for s_idx, stratum in enumerate(sorted(grouped)):
        r_rows = grouped[stratum]
        k = targets[stratum]
        if k >= len(r_rows):
            chosen = list(r_rows)
        else:
            rng = random.Random(int(seed) + 10007 * (s_idx + 1))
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
        by_stratum_stats[stratum] = {"input": len(r_rows), "kept": len(chosen)}
        role_name = stratum.split(":", 1)[1] if (use_mode_strata and ":" in stratum) else stratum
        re_entry = by_role_stats.setdefault(role_name, {"input": 0, "kept": 0})
        re_entry["input"] += len(r_rows)
        re_entry["kept"] += len(chosen)

    # Re-attach DPO loser rows whose paired winner survived subsampling.
    if dpo_losers_by_pid:
        used_loser_keys: set[str] = set()
        attached: list[dict[str, Any]] = []
        for r in kept_rows:
            if int(r.get("pair_role", 0)) == 1:
                key = str(r.get("dpo_pair_id") or r.get("problem_id", ""))
                if key not in used_loser_keys and key in dpo_losers_by_pid:
                    attached.extend(dpo_losers_by_pid[key])
                    used_loser_keys.add(key)
        kept_rows.extend(attached)

    res_stats: dict[str, Any] = {
        "keep_frac": frac,
        "input_rows": len(rows),
        "kept_rows": len(kept_rows),
        "bypassed": False,
        "by_role": by_role_stats,
    }
    if use_mode_strata:
        res_stats["by_mode_role"] = by_stratum_stats
    return kept_rows, res_stats


def assemble_round_training_rows(
    round_rows: list[dict[str, Any]],
    replay_buffer: VerifiedReplayBuffer,
    *,
    energy_is_keep_frac: float = 1.0,
    max_replay_fraction: float = 0.30,
    seed: int = 0,
    stratify_by_mode: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Run Energy-IS subsampling on on-policy ``round_rows`` FIRST, then sample replay against the
    surviving ``kept_round_rows`` (before admitting ``round_rows``) so final replay fraction stays
    strictly ``<= max_replay_fraction`` of the actual trained batch."""
    kept_round_rows, energy_is_stats = role_stratified_energy_is_subsample(
        round_rows,
        keep_frac=energy_is_keep_frac,
        seed=seed,
        stratify_by_mode=stratify_by_mode,
    )
    replay_rows = replay_buffer.sample(kept_round_rows, max_fraction=max_replay_fraction, seed=seed)
    replay_admitted = replay_buffer.add_many(round_rows)
    candidate_rows = kept_round_rows + replay_rows
    replay_stats = {
        "sampled": len(replay_rows),
        "admitted": replay_admitted,
        "buffer_size": len(replay_buffer),
        "by_family": replay_buffer.family_counts(),
        "fraction_of_trained": round(len(replay_rows) / max(1, len(candidate_rows)), 4),
    }
    return candidate_rows, replay_rows, energy_is_stats, replay_stats


def seed_resume_replay_and_used_ids(
    replay_buffer: VerifiedReplayBuffer,
    resume_replay_jsonl: str | None,
    *,
    adaptive_family_sampling: bool,
) -> tuple[int, set[str]]:
    """Seed ``replay_buffer`` from comma-separated ``--resume_replay_jsonl`` files and, when
    ``adaptive_family_sampling`` is active, populate ``used_ids`` from all problem IDs seen in those files."""
    admitted = 0
    used_ids: set[str] = set()
    if not resume_replay_jsonl:
        return admitted, used_ids
    for p_raw in str(resume_replay_jsonl).split(","):
        p_clean = p_raw.strip()
        if p_clean and Path(p_clean).is_file():
            loaded_rows = load_jsonl_rows(p_clean)
            admitted += replay_buffer.add_many(loaded_rows)
            if adaptive_family_sampling:
                for row in loaded_rows:
                    pid = _extract_row_problem_id(row, -1)
                    if pid and pid != "train_-1":
                        used_ids.add(pid)
    return admitted, used_ids


def order_rows_problem_grouped(
    rows: list[dict[str, Any]],
    *,
    micro_batch_size: int = 2,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Order rows into contiguous same-``problem_id`` blocks aligned to ``micro_batch_size`` so
    ``DistributedSelfDistillationTrainer`` shared-prefix KV caching activates whenever ``bs >= 2``.

    DPO ``(+1, -1)`` winner/loser pairs are always kept consecutive as atomic size-2 blocks ``[row_w, row_l]``."""
    if len(rows) <= 1:
        return list(rows)
    bs = max(1, int(micro_batch_size))

    # Extract atomic [row_w, row_l] DPO pairs first so they stay adjacent in the same micro-batch.
    pair_buckets: dict[str, dict[int, list[dict[str, Any]]]] = {}
    unpaired_rows: list[dict[str, Any]] = []
    for r in rows:
        pr = int(r.get("pair_role", 0))
        if pr in (1, -1):
            pkey = str(r.get("dpo_pair_id") or r.get("problem_id", ""))
            pair_buckets.setdefault(pkey, {1: [], -1: []})[pr].append(r)
        else:
            unpaired_rows.append(r)

    dpo_pairs: list[list[dict[str, Any]]] = []
    for pkey in sorted(pair_buckets):
        ws = pair_buckets[pkey][1]
        ls = pair_buckets[pkey][-1]
        n_pair = min(len(ws), len(ls))
        for i in range(n_pair):
            dpo_pairs.append([ws[i], ls[i]])
        for extra_w in ws[n_pair:]:
            w_clean = dict(extra_w)
            w_clean["pair_role"] = 0
            unpaired_rows.append(w_clean)
        # Drop any orphaned pair_role == -1 losers (sft_weight=0, opd_weight=0).

    by_problem: dict[str, list[dict[str, Any]]] = {}
    for r in unpaired_rows:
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

    # Pack DPO pairs into full blocks aligned to micro_batch_size (exact size-2 block when bs == 2;
    # for odd bs >= 3, borrow unpaired remainders so [row_w, row_l] stays inside the same micro-batch).
    if dpo_pairs:
        rng.shuffle(dpo_pairs)
        if bs <= 2:
            for pair in dpo_pairs:
                full_blocks.append(pair)
        else:
            dpo_remainders: list[dict[str, Any]] = []
            cur_blk: list[dict[str, Any]] = []
            for pair in dpo_pairs:
                if len(cur_blk) + 2 > bs:
                    while len(cur_blk) < bs and remainders:
                        cur_blk.append(remainders.pop(0))
                    if len(cur_blk) == bs:
                        full_blocks.append(cur_blk)
                    else:
                        dpo_remainders.extend(cur_blk)
                    cur_blk = []
                cur_blk.extend(pair)
                if len(cur_blk) == bs:
                    full_blocks.append(cur_blk)
                    cur_blk = []
            if cur_blk:
                while len(cur_blk) < bs and remainders:
                    cur_blk.append(remainders.pop(0))
                if len(cur_blk) == bs:
                    full_blocks.append(cur_blk)
                else:
                    dpo_remainders.extend(cur_blk)
            remainders = dpo_remainders + remainders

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
    max_epochs_per_round: float = 2.0,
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
    down_proj_lr_mult: float = 1.0,
    loop_gate_lr_mult: float = 1.0,
) -> torch.optim.Optimizer:
    """Build Streaming Muon (``halo.optimizers.muon.build_muon_optimizer``) or AdamW over trainable LoRA params.

    PEFT initializes LoRA A/B weights in fp32 by default; Muon's fused stochastic-rounding step expects bf16 2D+
    matrices and routes any 1D / embedding / head trainable params through its internal ``AdamWBF16`` scalar leg.
    When ``nulled_subspaces`` is provided for Muon, enables ``use_spectral_polar=True`` and attaches each group's
    ``nulled_subspaces`` map directly so ``nulled_polar_subspace`` eliminates ambient NS repulsion (KILL-B3-K7).
    ``down_proj_lr_mult`` (0.0 freezes) and ``loop_gate_lr_mult`` enforce the Looped-Core Stability Law
    (keeping ``*_message_gate.down_proj`` frozen/<=2.0% and damping ``forget_gate_proj``, ``message_gate_proj``,
    and ``self_attn.o_proj.gate_proj`` during cold-start SFT and post-soup on-policy RL).
    """
    choice = str(optimizer_name).strip().lower()
    if choice not in ("muon", "adamw"):
        raise ValueError(f"Unsupported optimizer={optimizer_name!r}; expected 'muon' or 'adamw'.")
    dp_mult = float(down_proj_lr_mult)
    lg_mult = float(loop_gate_lr_mult)
    if dp_mult < 0.0 or lg_mult < 0.0:
        raise ValueError(f"LR multipliers must be >= 0, got down_proj={dp_mult}, loop_gate={lg_mult}")

    trainable_named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable_named:
        raise ValueError("No trainable parameters found when building optimizer.")

    if choice == "adamw":
        if dp_mult == 1.0 and lg_mult == 1.0:
            return torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)
        std_params, dp_params, lg_params = [], [], []
        for name, p in trainable_named:
            if "_message_gate.down_proj." in name:
                dp_params.append(p)
            elif "forget_gate_proj." in name or "message_gate_proj." in name or "o_proj.gate_proj." in name:
                lg_params.append(p)
            else:
                std_params.append(p)
        groups: list[dict[str, Any]] = []
        if std_params:
            groups.append({"params": std_params, "lr": lr, "weight_decay": weight_decay})
        if dp_params:
            groups.append(
                {"params": dp_params, "lr": lr * dp_mult, "weight_decay": 0.0 if dp_mult == 0.0 else weight_decay}
            )
        if lg_params:
            groups.append(
                {"params": lg_params, "lr": lr * lg_mult, "weight_decay": 0.0 if lg_mult == 0.0 else weight_decay}
            )
        logger.info(
            "AdamW param groups: std=%d (lr=%.2e), down_proj=%d (lr=%.2e), loop_gate=%d (lr=%.2e)",
            len(std_params),
            lr,
            len(dp_params),
            lr * dp_mult,
            len(lg_params),
            lr * lg_mult,
        )
        return torch.optim.AdamW(groups)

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
    if dp_mult != 1.0 or lg_mult != 1.0:
        # Newton-Schulz orthogonalization is scale-invariant on gradients, so Muon MUST scale per-group LR directly.
        dp_ids = {id(p) for name, p in trainable_named if "_message_gate.down_proj." in name}
        lg_ids = {
            id(p)
            for name, p in trainable_named
            if ("forget_gate_proj." in name or "message_gate_proj." in name or "o_proj.gate_proj." in name)
            and id(p) not in dp_ids
        }
        muon_groups = getattr(opt, "_muon_param_groups", None)
        target_groups = muon_groups if muon_groups is not None else opt.param_groups
        new_groups: list[dict[str, Any]] = []
        for g in target_groups:
            orig_params = g["params"]
            orig_names = g.get("param_names")
            std_idx = [i for i, p in enumerate(orig_params) if id(p) not in dp_ids and id(p) not in lg_ids]
            dp_idx = [i for i, p in enumerate(orig_params) if id(p) in dp_ids]
            lg_idx = [i for i, p in enumerate(orig_params) if id(p) in lg_ids]
            base_lr = float(g.get("lr", lr))
            for idxs, mult in ((std_idx, 1.0), (dp_idx, dp_mult), (lg_idx, lg_mult)):
                if idxs:
                    ng = dict(g)
                    ng["params"] = [orig_params[i] for i in idxs]
                    if orig_names is not None and len(orig_names) == len(orig_params):
                        ng["param_names"] = [orig_names[i] for i in idxs]
                    ng["lr"] = base_lr * mult
                    if mult == 0.0:
                        ng["weight_decay"] = 0.0
                    new_groups.append(ng)
        if muon_groups is not None:
            scalar_groups = [g for g in opt.param_groups if g not in muon_groups]
            opt._muon_param_groups = new_groups
            if hasattr(opt, "_combined_param_groups"):
                opt._combined_param_groups = new_groups + scalar_groups
            else:
                opt.param_groups = new_groups + scalar_groups
        else:
            opt.param_groups = new_groups
        logger.info(
            "Split Muon param groups for Looped-Core Stability Law (down_proj_lr_mult=%.3f, loop_gate_lr_mult=%.3f, groups=%d).",
            dp_mult,
            lg_mult,
            len(new_groups),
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


class _KernelForgeSelfDistillCollator(SelfDistillTextCollator):
    """SelfDistillTextCollator carrying per-row I-SDPO ``opd_weights``, ``sft_weights``,
    DPO ``pair_roles``, and integer ``dpo_pair_ids``."""

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = super().__call__(examples)
        batch["opd_weights"] = torch.tensor(
            [float(ex.get("opd_weight", 1.0)) for ex in examples],
            dtype=torch.float32,
        )
        batch["sft_weights"] = torch.tensor(
            [float(ex.get("sft_weight", 1.0)) for ex in examples],
            dtype=torch.float32,
        )
        batch["pair_roles"] = torch.tensor(
            [int(ex.get("pair_role", 0)) for ex in examples],
            dtype=torch.long,
        )
        pair_id_ints: list[int] = []
        str_to_int: dict[str, int] = {}
        next_str_id = 1_000_000
        for ex in examples:
            raw_pid = ex.get("dpo_pair_id", 0)
            if raw_pid is None or raw_pid == "" or isinstance(raw_pid, bool):
                pair_id_ints.append(0)
            elif isinstance(raw_pid, int):
                pair_id_ints.append(raw_pid)
            else:
                key = str(raw_pid).strip()
                if not key:
                    pair_id_ints.append(0)
                else:
                    if key not in str_to_int:
                        str_to_int[key] = next_str_id
                        next_str_id += 1
                    pair_id_ints.append(str_to_int[key])
        batch["dpo_pair_ids"] = torch.tensor(pair_id_ints, dtype=torch.long)
        return batch


def resolve_constant_token_scale(
    constant_token_norm: bool,
    constant_token_scale: float | None,
    train_micro_batch_size: int,
    target_tokens: int,
) -> float | None:
    """Resolve a strictly fixed KILL-E1 constant token denominator.

    Returns an explicit positive ``constant_token_scale`` if provided (> 0), else auto-derives the
    fixed constant ``max(1, train_micro_batch_size) * max(1, target_tokens)`` whenever
    ``constant_token_norm`` is True. Returns ``None`` only when both are disabled.
    """
    if constant_token_scale is not None:
        scale_f = float(constant_token_scale)
        if not math.isfinite(scale_f):
            raise ValueError(f"constant_token_scale must be finite, got {constant_token_scale!r}.")
        if scale_f < 0.0:
            raise ValueError(f"constant_token_scale must be >= 0.0, got {constant_token_scale!r}.")
        if scale_f > 0.0:
            return scale_f
    if constant_token_norm:
        return float(max(1, int(train_micro_batch_size)) * max(1, int(target_tokens)))
    return None


def weighted_pooled_token_mean(
    per_token_loss: torch.Tensor,
    response_mask: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    *,
    token_scale: float | None = None,
) -> torch.Tensor:
    """Constant-denominator weighted token mean eliminating KILL-E1 own-length gradient tilt.

    Every active token across the micro-batch shares the exact same denominator (``token_scale`` if
    provided, else pooled active token count across positive-weight rows), so a sample's per-token
    gradient scales strictly with its row weight and is never distorted by ``1 / L_g``.
    """
    mask_f = response_mask.to(dtype=torch.float32)
    if sample_weights is not None:
        w = sample_weights.to(device=per_token_loss.device, dtype=torch.float32)
        weighted_sum = (per_token_loss.float() * mask_f * w.unsqueeze(-1)).sum()
        active_mask = mask_f * (w > 0.0).to(dtype=torch.float32).unsqueeze(-1)
    else:
        weighted_sum = (per_token_loss.float() * mask_f).sum()
        active_mask = mask_f
    if token_scale is not None and float(token_scale) > 0.0:
        return weighted_sum / float(token_scale)
    return weighted_sum / active_mask.sum().clamp(min=1.0)


class _KernelForgeSelfDistillTrainer(DistributedSelfDistillationTrainer):
    """V4/V7 SDPG trainer with I-SDPO per-row routing, single-GPU teacher skip, zero-extra-forward PEFT
    ``disable_adapter()`` KL reference + length-normalized DPO margin, THM-D1 compensated OPD with
    rollout-wide EOS logit masking, and KILL-E1 constant-denominator token normalization."""

    def __init__(
        self,
        *args,
        reference_kl_coef: float,
        reference_kl_loss: str,
        problem_grouped_sampling: bool = True,
        sampler_seed: int = 0,
        reference_model: torch.nn.Module | None = None,
        dpo_margin_coef: float = 0.0,
        dpo_beta: float = 2.0,
        dpo_gamma: float = 0.10,
        cache_ref_hidden: bool = True,
        constant_token_norm: bool = False,
        constant_token_scale: float | None = None,
        use_compensated_opd: bool = True,
        **kwargs,
    ):
        model = kwargs.get("model") if "model" in kwargs else (args[0] if args else None)
        has_peft_disable = bool(model is not None and hasattr(model, "disable_adapter"))
        use_peft_ref = float(reference_kl_coef) > 0.0 and reference_model is None and has_peft_disable
        self._peft_reference_kl = False
        self._has_peft_disable_adapter = has_peft_disable
        self._problem_grouped_sampling = bool(problem_grouped_sampling)
        self._sampler_seed = int(sampler_seed)
        self.dpo_margin_coef = float(dpo_margin_coef)
        self.dpo_beta = float(dpo_beta)
        self.dpo_gamma = float(dpo_gamma)
        self.cache_ref_hidden = bool(cache_ref_hidden)
        self.constant_token_norm = bool(constant_token_norm)
        self.constant_token_scale = (
            float(constant_token_scale)
            if (constant_token_scale is not None and float(constant_token_scale) > 0.0)
            else None
        )
        self.use_compensated_opd = bool(use_compensated_opd)
        self._ref_rows_cache: dict[bytes, tuple[torch.Tensor, ...]] = {}
        self._ref_rows_cache_bytes = 0
        self._ref_rows_cache_max_bytes = 512 * 1024 * 1024
        self._ref_forwards_executed = 0
        self._ref_forwards_cached = 0
        self._teacher_forwards_skipped = 0
        self._teacher_forwards_executed = 0
        super().__init__(
            *args,
            reference_kl_coef=0.0 if use_peft_ref else reference_kl_coef,
            reference_kl_loss=reference_kl_loss,
            reference_model=reference_model,
            **kwargs,
        )
        # Wire THM-D1 compensated non-negative OPD divergence + rollout-wide <eos> logit masking.
        self._opd_exclude_token_ids: tuple[int, ...] = (
            tuple(sorted(int(t) for t in self._stop_token_ids)) if self.opd_exclude_eos else ()
        )
        if self.use_compensated_opd and self.sdpg.sdpg_loss in ("reverse_kl", "forward_kl", "jensen_shannon"):
            opd_mode = str(self.sdpg.sdpg_loss)
            raw_beta = getattr(self.sdpg, "sdpg_jsd_beta", None)
            opd_beta = 0.5 if raw_beta is None else float(raw_beta)
            excl_ids = self._opd_exclude_token_ids
            self.sdpg_loss_fn = functools.partial(
                compensated_opd_divergence,
                mode=opd_mode,
                beta=opd_beta,
                exclude_token_ids=excl_ids,
            )
        self._reference_vocab_width = getattr(self, "_reference_vocab_width", None)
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

    def _reduce_token_loss(
        self,
        per_token_loss: torch.Tensor,
        response_mask: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.constant_token_scale is not None and self.constant_token_scale > 0.0:
            return weighted_pooled_token_mean(
                per_token_loss,
                response_mask,
                sample_weights,
                token_scale=self.constant_token_scale,
            )
        if self.constant_token_norm:
            if sample_weights is None:
                return pooled_token_mean(per_token_loss, response_mask)
            return weighted_pooled_token_mean(
                per_token_loss,
                response_mask,
                sample_weights,
                token_scale=None,
            )
        return masked_token_mean(per_token_loss, response_mask, sample_weights)

    def _response_divergence(
        self, loss_fn, student_logits, student_mask, target_logits, target_mask, sample_weights=None
    ):
        if student_mask is not target_mask:
            _reject_misaligned_responses(student_mask, target_mask)
        student_rows = student_logits[:, :-1][student_mask]
        target_rows = target_logits[:, :-1][target_mask]
        per_row = token_divergence(loss_fn, student_rows, target_rows, self.sdpg.sdpg_temperature)
        per_token = per_row.new_zeros(student_mask.shape).masked_scatter(student_mask, per_row)
        return self._reduce_token_loss(per_token, student_mask, sample_weights)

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

    @staticmethod
    def _effective_row_weights(
        confidence_weights: torch.Tensor | None,
        multiplier: torch.Tensor | None,
        *,
        use_confidence: bool,
        device: torch.device,
    ) -> torch.Tensor | None:
        base = (
            confidence_weights.to(device=device, dtype=torch.float32)
            if (use_confidence and confidence_weights is not None)
            else None
        )
        if multiplier is None:
            return base
        mult = multiplier.to(device=device, dtype=torch.float32)
        return mult if base is None else base * mult

    def _should_run_teacher(self, opd_weights: torch.Tensor | None) -> bool:
        if self.sdpg.sdpg_beta_base == 0.0:
            return False
        if (
            opd_weights is not None
            and not torch.distributed.is_initialized()
            and (opd_weights.numel() == 0 or float(opd_weights.max().item()) <= 0.0)
        ):
            self._teacher_forwards_skipped += 1
            return False
        return True

    @staticmethod
    def _build_ref_row_keys(
        model_inputs: dict[str, Any],
        rows: torch.Tensor,
        columns: torch.Tensor,
        real: int,
        vocab_width: int | None,
    ) -> tuple[list[bytes], list[tuple[int, int]]] | None:
        """Build per-row content hashes + slices into flattened supervised ``ref_rows`` for cross-epoch caching."""
        if torch.distributed.is_initialized():
            return None
        if set(model_inputs) - {"input_ids", "attention_mask", "use_cache"}:
            return None
        input_ids = model_inputs.get("input_ids")
        attention_mask = model_inputs.get("attention_mask")
        if not (torch.is_tensor(input_ids) and torch.is_tensor(attention_mask) and input_ids.ndim == 2):
            return None
        ids_cpu = input_ids[:real].detach().cpu()
        mask_cpu = attention_mask[:real].detach().cpu().bool()
        rows_cpu = rows.detach().cpu().tolist()
        cols_cpu = columns.detach().cpu().tolist()

        # Verify rows are non-decreasing (standard nonzero() order) so per-row slices are contiguous.
        per_row_cols: list[list[int]] = [[] for _ in range(real)]
        per_row_bounds: list[tuple[int, int]] = [(0, 0)] * real
        cursor = 0
        for r_idx in range(real):
            lo = cursor
            while cursor < len(rows_cpu) and rows_cpu[cursor] == r_idx:
                per_row_cols[r_idx].append(cols_cpu[cursor])
                cursor += 1
            per_row_bounds[r_idx] = (lo, cursor)
        if cursor != len(rows_cpu):
            return None

        keys: list[bytes] = []
        vw_tag = f"|vw={vocab_width}".encode()
        for r_idx in range(real):
            m_row = mask_cpu[r_idx]
            nz = torch.nonzero(m_row, as_tuple=False).squeeze(-1)
            lead_zeros = int(nz[0].item()) if nz.numel() > 0 else int(m_row.numel())
            valid_ids = ids_cpu[r_idx][m_row]
            h = hashlib.blake2b(digest_size=16)
            h.update(f"lz={lead_zeros}|".encode())
            h.update(valid_ids.numpy().tobytes())
            h.update(b"|cols=")
            h.update(",".join(str(c) for c in per_row_cols[r_idx]).encode())
            h.update(vw_tag)
            keys.append(h.digest())
        return keys, per_row_bounds

    def _lookup_cached_ref_rows(
        self,
        row_keys: list[bytes],
        *,
        device: torch.device,
    ) -> list[torch.Tensor] | None:
        cache = getattr(self, "_ref_rows_cache", None)
        if not getattr(self, "cache_ref_hidden", False) or not cache or not row_keys:
            return None
        if not all(k in cache for k in row_keys):
            return None
        first_entry = cache[row_keys[0]]
        n_tensors = len(first_entry)
        if n_tensors == 0:
            return None
        assembled = [torch.cat([cache[k][t_i] for k in row_keys], dim=0).to(device=device) for t_i in range(n_tensors)]
        self._ref_forwards_cached = getattr(self, "_ref_forwards_cached", 0) + 1
        return assembled

    def _store_cached_ref_rows(
        self,
        row_keys: list[bytes],
        row_bounds: list[tuple[int, int]],
        ref_rows: Sequence[torch.Tensor],
        n_pos: int,
    ) -> None:
        if not getattr(self, "cache_ref_hidden", False) or not row_keys:
            return
        if not ref_rows or not all(torch.is_tensor(t) and t.dim() >= 1 and t.size(0) == n_pos for t in ref_rows):
            return
        cache = getattr(self, "_ref_rows_cache", None)
        if cache is None:
            cache = {}
            self._ref_rows_cache = cache
            self._ref_rows_cache_bytes = 0
            self._ref_rows_cache_max_bytes = 512 * 1024 * 1024
        max_bytes = getattr(self, "_ref_rows_cache_max_bytes", 512 * 1024 * 1024)
        cur_bytes = getattr(self, "_ref_rows_cache_bytes", 0)
        for key, (lo, hi) in zip(row_keys, row_bounds, strict=True):
            if key in cache:
                continue
            slices = tuple(t[lo:hi].detach().cpu().contiguous() for t in ref_rows)
            entry_bytes = sum(s.numel() * s.element_size() for s in slices)
            if cur_bytes + entry_bytes > max_bytes:
                break
            cache[key] = slices
            cur_bytes += entry_bytes
        self._ref_rows_cache_bytes = cur_bytes

    @staticmethod
    def _chunked_ref_ce(
        ref_head: Any,
        ref_rows: list[torch.Tensor],
        hard_labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute detached per-token reference cross-entropy from already-computed ``ref_rows`` (0 extra backbone forwards)."""
        n_pos = int(hard_labels.numel())
        if n_pos == 0:
            return hard_labels.new_zeros((0,), dtype=torch.float32)
        chunk_size = max(1, int(logit_chunk_rows(ref_head.width)))
        chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, n_pos, chunk_size):
                end = min(start + chunk_size, n_pos)
                chunk_inputs = [r[start:end] for r in ref_rows]
                chunk_logits = ref_head.project(*chunk_inputs)
                chunks.append(
                    F.cross_entropy(
                        chunk_logits.float(),
                        hard_labels[start:end],
                        ignore_index=LABEL_IGNORE_INDEX,
                        reduction="none",
                    )
                )
        return torch.cat(chunks, dim=0)

    @staticmethod
    def _match_dpo_pair_indices(
        pair_roles: torch.Tensor | None,
        dpo_pair_ids: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Match DPO winner (+1) and loser (-1) row indices by exact positive ``dpo_pair_id``.

        Never cross-pairs rows belonging to different positive ``dpo_pair_id`` values (safe for odd
        ``micro_batch_size >= 3``). Falls back to positional matching ONLY when ``dpo_pair_ids`` is
        omitted or all-zero (legacy synthetic 2-row unit fixtures).
        """
        empty = torch.empty((0,), dtype=torch.long, device=device)
        if pair_roles is None or pair_roles.numel() < 2:
            return empty, empty
        roles = pair_roles.to(device=device)
        if dpo_pair_ids is not None:
            pids = dpo_pair_ids.to(device=device)
            if pids.numel() != roles.numel():
                return empty, empty
            if bool((pids > 0).any()):
                w_list: list[int] = []
                l_list: list[int] = []
                roles_cpu = roles.detach().cpu().tolist()
                pids_cpu = pids.detach().cpu().tolist()
                by_pid: dict[int, tuple[list[int], list[int]]] = {}
                for idx, (r_val, p_val) in enumerate(zip(roles_cpu, pids_cpu, strict=True)):
                    if p_val <= 0:
                        continue
                    if r_val == 1:
                        by_pid.setdefault(p_val, ([], []))[0].append(idx)
                    elif r_val == -1:
                        by_pid.setdefault(p_val, ([], []))[1].append(idx)
                for p_val in sorted(by_pid):
                    ws, ls = by_pid[p_val]
                    n_p = min(len(ws), len(ls))
                    w_list.extend(ws[:n_p])
                    l_list.extend(ls[:n_p])
                if not w_list:
                    return empty, empty
                return (
                    torch.tensor(w_list, dtype=torch.long, device=device),
                    torch.tensor(l_list, dtype=torch.long, device=device),
                )
        w_idx = (roles == 1).nonzero(as_tuple=False).squeeze(-1)
        l_idx = (roles == -1).nonzero(as_tuple=False).squeeze(-1)
        n_pairs = min(int(w_idx.numel()), int(l_idx.numel()))
        if n_pairs <= 0:
            return empty, empty
        return w_idx[:n_pairs], l_idx[:n_pairs]

    def _compute_dpo_margin_loss(
        self,
        student_ce_grid: torch.Tensor,
        ref_ce_grid: torch.Tensor,
        supervised_head: torch.Tensor,
        pair_roles: torch.Tensor | None,
        *,
        dpo_pair_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Bounded length-normalized reference-anchored DPO margin loss over matched ``(+1, -1)`` pairs."""
        if self.dpo_margin_coef <= 0.0 or pair_roles is None:
            return None, None
        w_idx, l_idx = self._match_dpo_pair_indices(pair_roles, dpo_pair_ids, device=student_ce_grid.device)
        if int(w_idx.numel()) <= 0:
            return None, None
        mask_f = supervised_head.to(dtype=torch.float32)
        tok_counts = mask_f.sum(dim=-1).clamp(min=1.0)
        student_ce_i = (student_ce_grid.float() * mask_f).sum(dim=-1) / tok_counts
        ref_ce_i = (ref_ce_grid.detach().float() * mask_f).sum(dim=-1) / tok_counts
        delta = ref_ce_i - student_ce_i
        raw_margin = delta.index_select(0, w_idx) - delta.index_select(0, l_idx)
        clamped_margin = torch.clamp(raw_margin, -2.0, 2.0)
        dpo_loss = -F.logsigmoid(float(self.dpo_beta) * clamped_margin - float(self.dpo_gamma)).mean()
        if self.constant_token_scale is not None and self.constant_token_scale > 0.0:
            # Keep DPO loss on the same scale as KILL-E1 constant-token-normalized SFT/OPD terms
            # so unscaled -logsigmoid(0)=0.693 cannot swamp SFT/KL gradients by orders of magnitude.
            pair_tok_scale = (tok_counts.index_select(0, w_idx).mean() / float(self.constant_token_scale)).clamp(
                min=0.05, max=1.0
            )
            dpo_loss = dpo_loss * pair_tok_scale
        dpo_margin_acc = (raw_margin > 0.0).float().mean()
        return dpo_loss, dpo_margin_acc

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        self._warn_once_on_empty_labels(inputs)

        teacher = {k[len("teacher_") :]: inputs.pop(k) for k in list(inputs) if k.startswith("teacher_")}
        confidence_weights = inputs.pop("confidence_weights", None)
        opd_weights = inputs.pop("opd_weights", None)
        sft_weights = inputs.pop("sft_weights", None)
        pair_roles = inputs.pop("pair_roles", None)
        dpo_pair_ids = inputs.pop("dpo_pair_ids", None)

        labels = inputs["labels"]
        model_inputs = logits_forward_inputs(inputs)
        real = self.eval_split_rows(labels.size(0))
        if confidence_weights is not None:
            confidence_weights = split_rows_head(confidence_weights, real)
        if opd_weights is not None:
            opd_weights = split_rows_head(opd_weights, real)
        if sft_weights is not None:
            sft_weights = split_rows_head(sft_weights, real)
        if pair_roles is not None:
            pair_roles = split_rows_head(pair_roles, real)
        if dpo_pair_ids is not None:
            dpo_pair_ids = split_rows_head(dpo_pair_ids, real)

        reuse = self._install_vision_reuse(model)
        self._vision_cache = None
        if self.use_chunked_distillation_loss:
            student_outputs = CausalLMOutputWithPast()
            sft_loss, opd_loss, ref_loss, dpo_loss, dpo_margin_acc = self._projected_losses(
                model,
                model_inputs,
                labels,
                teacher,
                real,
                confidence_weights,
                reuse,
                opd_weights=opd_weights,
                sft_weights=sft_weights,
                pair_roles=pair_roles,
                dpo_pair_ids=dpo_pair_ids,
            )
        else:
            student_outputs, sft_loss, opd_loss, ref_loss, dpo_loss, dpo_margin_acc = self._full_logits_losses(
                model,
                model_inputs,
                labels,
                teacher,
                real,
                confidence_weights,
                reuse,
                opd_weights=opd_weights,
                sft_weights=sft_weights,
                pair_roles=pair_roles,
                dpo_pair_ids=dpo_pair_ids,
            )

        train_eval = "train" if self.model.training else "eval"
        loss = sft_loss
        metrics: dict[str, Any] = {"sft_loss": sft_loss.detach()}
        if ref_loss is not None:
            loss = loss + self.reference_kl_coef * ref_loss
            metrics["reference_kl"] = ref_loss.detach()
        self.store_batch_metrics(metrics, train_eval, real)

        if self.sdpg.sdpg_beta_base != 0.0:
            beta = self._opd_beta()
            if opd_loss is not None:
                loss = loss + beta * opd_loss
                self.store_metrics(
                    self._opd_metrics(opd_loss, beta), train_eval, rows=real if train_eval == "eval" else 1
                )
            else:
                self.store_metrics({"opd_loss": 0.0, "opd_beta": beta}, train_eval, rows=0)

        if self.dpo_margin_coef > 0.0:
            if dpo_loss is not None:
                loss = loss + self.dpo_margin_coef * dpo_loss
                self.store_metrics(
                    {
                        "dpo_loss": dpo_loss.detach(),
                        "dpo_margin_acc": (dpo_margin_acc.detach() if dpo_margin_acc is not None else 0.0),
                    },
                    train_eval,
                    rows=1,
                )
            else:
                self.store_metrics({"dpo_loss": 0.0, "dpo_margin_acc": 0.0}, train_eval, rows=0)

        if return_outputs:
            return loss, student_outputs
        return loss

    def _full_logits_losses(
        self,
        model,
        model_inputs,
        labels,
        teacher,
        real,
        confidence_weights,
        reuse,
        *,
        opd_weights: torch.Tensor | None = None,
        sft_weights: torch.Tensor | None = None,
        pair_roles: torch.Tensor | None = None,
        dpo_pair_ids: torch.Tensor | None = None,
    ):
        run_teacher = bool(self._should_run_teacher(opd_weights) and teacher)
        w_dpo_idx, _ = self._match_dpo_pair_indices(pair_roles, dpo_pair_ids, device=labels.device)
        has_dpo_pair = bool(self.dpo_margin_coef > 0.0 and w_dpo_idx.numel() > 0)
        run_peft_ref = bool(
            self._peft_reference_kl
            or (has_dpo_pair and self._has_peft_disable_adapter and self._reference_model is None)
        )
        run_ext_ref = bool(not run_peft_ref and self.reference_kl_coef > 0 and self._reference_model is not None)

        teacher_logits = None
        ref_logits = None
        # Run detached teacher and reference passes BEFORE student forward when vision reuse is inactive so
        # student's checkpointed activations are not live concurrently with no-grad teacher/ref activations.
        if not reuse:
            if run_teacher:
                self._teacher_forwards_executed += 1
                with privileged_teacher_pass(model):
                    teacher_full_logits = self._forward_teacher_with_prefix_cache(
                        model, _teacher_inputs(model_inputs, teacher), reuse, hidden_only=False
                    )
                    teacher_logits = split_rows_head(teacher_full_logits, real)
            if run_peft_ref:
                unwrapped = self.accelerator.unwrap_model(model)
                with privileged_teacher_pass(model), unwrapped.disable_adapter():
                    ref_logits = split_rows_head(model(**model_inputs).logits, real)
            elif run_ext_ref:
                with torch.no_grad():
                    ref_logits = split_rows_head(self._reference_model(**model_inputs).logits, real)

        self._vision_record, self._vision_replay = reuse, False
        student_outputs = model(**model_inputs)
        self._vision_record = False
        student_logits, labels_head = split_rows_head(student_outputs.logits, real), split_rows_head(labels, real)
        shift_labels = labels_head[:, 1:]
        supervised_head = shift_labels != LABEL_IGNORE_INDEX
        student_ce_grid = shifted_token_cross_entropy(student_logits[:, :-1, :], shift_labels)
        eff_sft_weights = self._effective_row_weights(
            confidence_weights, sft_weights, use_confidence=True, device=student_logits.device
        )
        sft_loss = self._reduce_token_loss(student_ce_grid, supervised_head, eff_sft_weights)

        opd_loss = None
        if run_teacher:
            if reuse:
                self._teacher_forwards_executed += 1
                self._vision_replay = reuse
                with privileged_teacher_pass(model):
                    teacher_full_logits = self._forward_teacher_with_prefix_cache(
                        model, _teacher_inputs(model_inputs, teacher), reuse, hidden_only=False
                    )
                    teacher_logits = split_rows_head(teacher_full_logits, real)
                self._vision_replay = False
                self._vision_cache = None
            eff_opd_weights = self._effective_row_weights(
                confidence_weights,
                opd_weights,
                use_confidence=self.confidence_weight_opd,
                device=student_logits.device,
            )
            opd_loss = self._response_divergence(
                self.sdpg_loss_fn,
                student_logits,
                self._opd_mask(labels_head),
                teacher_logits,
                self._opd_mask(split_rows_head(teacher["labels"], real)),
                eff_opd_weights,
            )

        ref_loss = None
        dpo_loss = None
        dpo_margin_acc = None
        if reuse:
            if run_peft_ref:
                unwrapped = self.accelerator.unwrap_model(model)
                with privileged_teacher_pass(model), unwrapped.disable_adapter():
                    ref_logits = split_rows_head(model(**model_inputs).logits, real)
            elif run_ext_ref:
                with torch.no_grad():
                    ref_logits = split_rows_head(self._reference_model(**model_inputs).logits, real)

        if ref_logits is not None:
            if self._peft_reference_kl or self.reference_kl_coef > 0:
                ref_loss = self._reference_loss(student_logits, ref_logits, labels_head)
            if has_dpo_pair:
                ref_ce_grid = shifted_token_cross_entropy(ref_logits[:, :-1, :].detach(), shift_labels)
                dpo_loss, dpo_margin_acc = self._compute_dpo_margin_loss(
                    student_ce_grid, ref_ce_grid, supervised_head, pair_roles, dpo_pair_ids=dpo_pair_ids
                )

        return student_outputs, sft_loss, opd_loss, ref_loss, dpo_loss, dpo_margin_acc

    def _projected_losses(
        self,
        model,
        model_inputs,
        labels,
        teacher,
        real,
        confidence_weights,
        reuse,
        *,
        opd_weights: torch.Tensor | None = None,
        sft_weights: torch.Tensor | None = None,
        pair_roles: torch.Tensor | None = None,
        dpo_pair_ids: torch.Tensor | None = None,
    ):
        modules = self._resolve_chunked_loss_modules()
        supervised = labels[:, 1:] != LABEL_IGNORE_INDEX
        supervised[real:] = False
        rows, columns = supervised.nonzero().unbind(-1)
        positions = rows * labels.size(1) + columns
        hard_labels = labels[:, 1:][rows, columns]

        teacher_inputs = teacher_positions = None
        if self._should_run_teacher(opd_weights) and teacher:
            self._teacher_forwards_executed += 1
            teacher_supervised = teacher["labels"][:, 1:] != LABEL_IGNORE_INDEX
            teacher_supervised[real:] = False
            _reject_misaligned_responses(supervised, teacher_supervised)
            teacher_rows, teacher_columns = teacher_supervised.nonzero().unbind(-1)
            teacher_positions = teacher_rows * teacher["labels"].size(1) + teacher_columns
            teacher_inputs = _teacher_inputs(model_inputs, teacher)

        w_dpo_idx, _ = self._match_dpo_pair_indices(pair_roles, dpo_pair_ids, device=labels.device)
        has_dpo_pair = bool(self.dpo_margin_coef > 0.0 and w_dpo_idx.numel() > 0)
        unwrapped = self.accelerator.unwrap_model(model)
        reference = None
        ref_ce_tok = None
        need_peft_ref = bool(
            self._peft_reference_kl or (has_dpo_pair and self._has_peft_disable_adapter and modules.reference is None)
        )
        need_ext_ref = bool(not need_peft_ref and modules.reference is not None)
        if need_peft_ref or need_ext_ref:
            key_info = (
                self._build_ref_row_keys(model_inputs, rows, columns, real, self._reference_vocab_width)
                if getattr(self, "cache_ref_hidden", False)
                else None
            )
            cached_rows = (
                self._lookup_cached_ref_rows(key_info[0], device=labels.device) if key_info is not None else None
            )
            if need_peft_ref:
                with privileged_teacher_pass(model), unwrapped.disable_adapter():
                    ref_head = modules.student.head.projector(self._reference_vocab_width)
                    if cached_rows is not None:
                        ref_rows = cached_rows
                    else:
                        self._ref_forwards_executed = getattr(self, "_ref_forwards_executed", 0) + 1
                        ref_hidden = self._backbone_last_hidden_state(modules.student.backbone, **model_inputs)
                        ref_rows = ref_head.head_inputs_at(ref_hidden, positions)
                        del ref_hidden
                        if key_info is not None:
                            self._store_cached_ref_rows(key_info[0], key_info[1], ref_rows, int(positions.numel()))
                    if self._peft_reference_kl:
                        reference = ProjectedTarget(
                            self.reference_kl_loss_fn,
                            ref_head.project,
                            ref_rows,
                            width=self._reference_vocab_width,
                            returns_cross_entropy=has_dpo_pair,
                        )
                    elif has_dpo_pair:
                        ref_ce_tok = self._chunked_ref_ce(ref_head, ref_rows, hard_labels)
            else:
                with torch.no_grad():
                    ref_head = modules.reference.head.projector(self._reference_vocab_width)
                    if cached_rows is not None:
                        ref_rows = cached_rows
                    else:
                        self._ref_forwards_executed = getattr(self, "_ref_forwards_executed", 0) + 1
                        ref_hidden = modules.reference.backbone(**model_inputs).last_hidden_state
                        ref_rows = ref_head.head_inputs_at(ref_hidden, positions)
                        del ref_hidden
                        if key_info is not None:
                            self._store_cached_ref_rows(key_info[0], key_info[1], ref_rows, int(positions.numel()))
                    reference = ProjectedTarget(
                        self.reference_kl_loss_fn,
                        ref_head.project,
                        ref_rows,
                        width=self._reference_vocab_width,
                        returns_cross_entropy=has_dpo_pair,
                    )

        student_terms = functools.partial(self._projected_student_terms, model=model, reference=reference, reuse=reuse)
        terms = self._chunked_forward_redirection(
            model,
            unwrapped,
            student_terms,
            hard_labels=hard_labels,
            positions=positions,
            teacher_inputs=teacher_inputs,
            teacher_positions=teacher_positions,
            **model_inputs,
        ).unbind(-1)

        def per_token(values: torch.Tensor) -> torch.Tensor:
            placed = values.new_zeros(supervised.shape).index_put((rows, columns), values)
            return split_rows_head(placed, real)

        labels_head, supervised_head = split_rows_head(labels, real), split_rows_head(supervised, real)
        student_ce_grid = per_token(terms[0])
        eff_sft_weights = self._effective_row_weights(
            confidence_weights, sft_weights, use_confidence=True, device=student_ce_grid.device
        )
        sft_loss = self._reduce_token_loss(student_ce_grid, supervised_head, eff_sft_weights)

        opd_loss = None
        if teacher_inputs is not None:
            eff_opd_weights = self._effective_row_weights(
                confidence_weights,
                opd_weights,
                use_confidence=self.confidence_weight_opd,
                device=student_ce_grid.device,
            )
            opd_loss = self._reduce_token_loss(
                per_token(terms[1]),
                self._opd_mask(labels_head),
                eff_opd_weights,
            )

        ref_loss = None
        if reference is not None:
            ref_ce_fused = bool(reference.returns_cross_entropy)
            # Reference KL is a regularizer (not an advantage-weighted policy term): always use true
            # per-token mean (never divided by constant_token_scale=4096) so reference_kl_coef stays active.
            ref_loss = weighted_pooled_token_mean(
                per_token(terms[-2 if ref_ce_fused else -1]),
                supervised_head,
                token_scale=None,
            )
            if ref_ce_fused:
                ref_ce_tok = terms[-1].detach()

        dpo_loss = None
        dpo_margin_acc = None
        if has_dpo_pair and ref_ce_tok is not None:
            dpo_loss, dpo_margin_acc = self._compute_dpo_margin_loss(
                student_ce_grid,
                per_token(ref_ce_tok),
                supervised_head,
                pair_roles,
                dpo_pair_ids=dpo_pair_ids,
            )

        return sft_loss, opd_loss, ref_loss, dpo_loss, dpo_margin_acc


def batches_to_self_distill_rows(
    batches: list[Any],
    raw_history: dict[tuple[str, str], tuple[Any, ...]],
    *,
    num_plans: int,
    min_fallback_rows: int = 0,
    whitecircle_scores: dict[str, dict[str, Any]] | None = None,
    whitecircle_penalty_weight: float = 0.5,
    whitecircle_filter: bool = True,
    prescriber_effort: str = "high",
    coder_effort: str = "medium",
    confidence_power: float = 1.0,
    plan_to_1shot: bool = False,
    isdpo_routing: bool = True,
    enable_dpo_pairs: bool = False,
    concise_dpo: bool = True,
    concise_rc_bonus: float = 1.20,
    v7_refine_reward: bool = False,
    mode_weights: dict[str, float] | None = None,
    token_len_fn: Any | None = None,
    length_reg_mode: str = "m_eff",
    thm_e9_beta: float = 0.02,
    thm_e9_l0: float = 0.0,
    thm_e9_l1: float = 1.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build strictly-verified Halo self_distill rows + offline trajectories with ZERO failure/fallback leakage."""
    del min_fallback_rows  # Retained in signature for CLI/API compatibility; failed/un-gated rows are NEVER injected.
    # Under v2.1 V7.0-MVP reward, fixed-char Concise-DPO and fixed-char concise bonus are ALWAYS OFF.
    eff_concise_dpo = False if v7_refine_reward else bool(concise_dpo)
    eff_concise_rc_bonus = 1.0 if v7_refine_reward else float(concise_rc_bonus)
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
    plan_to_1shot_rows = 0
    dpo_pairs_created = 0
    concise_dpo_pairs_created = 0
    isdpo_zero_opd_rows = 0
    rejected_failed_coders = 0
    v7_ast_copy_rejected = 0
    v7_zero_g_rel_rejected = 0
    fast_1_0 = 0
    fast_1_2 = 0
    rewards_all: list[float] = []
    per_slot_counts: dict[str, list[int]] = {}
    wc_evaluated = 0
    wc_errors = 0
    wc_flagged = 0
    wc_policy_hits: dict[str, int] = {}

    def _unpack_hist(val: tuple[Any, ...] | None, fallback_comp: str) -> tuple[str, str, str, bool]:
        if val is None:
            return "", fallback_comp, "", False
        r_txt = str(val[0] or "")
        c_txt = str(val[1] or "")
        raw_t = str(val[2] or "") if len(val) > 2 else ""
        forced = bool(val[3].get("forced_think_cap", False)) if len(val) > 3 and isinstance(val[3], dict) else False
        return r_txt, c_txt, raw_t, forced

    for b in batches:
        batch_mode_raw = str(getattr(b, "mode", "") or "").strip().lower()
        task_mode = "mode_a" if batch_mode_raw == "mode_a" else ("mode_b" if batch_mode_raw == "mode_b" else "mode_c")
        mode_letter = "A" if task_mode == "mode_a" else ("B" if task_mode == "mode_b" else "C")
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
            reasoning, content, raw_txt, forced_cap = _unpack_hist(hist_val, p.completion)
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
            eos_bonus_p = (
                1.0
                if v7_refine_reward
                else _natural_eos_concise_bonus(reasoning, final_text, raw_txt, forced_think_cap=forced_cap)
            )
            conf = _compute_role_confidence(
                PRESCRIBER_LOSS_WEIGHT,
                float(p.advantage),
                confidence_power=confidence_power,
                tier_multiplier=eos_bonus_p,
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
                        "task_mode": task_mode,
                        "raw_reward": p.raw_reward,
                        "null_mean": b.null_plan_mean_reward,
                    },
                    meta={
                        "task_mode": task_mode,
                        "sdpg_gate": int(p.sdpg_gate),
                        "advantage": float(p.advantage),
                        "reward": float(p.raw_reward),
                        "loss_weight": float(PRESCRIBER_LOSS_WEIGHT),
                        "plan_valid": True,
                        "raw_json_valid": True,
                        "was_repaired_fallback": False,
                        "opd_weight": 1.0,
                        "sft_weight": 1.0,
                        "pair_role": 0,
                        "is_plan_to_1shot": False,
                        "natural_eos_bonus": float(eos_bonus_p),
                    },
                )
            )

        # Precompute Turn-0 NULL_PLAN baseline for Plan-to-1Shot gating within this problem.
        null_t0_coders = [co for co in b.coders if bool(getattr(co, "is_null_plan", False)) and int(co.turn) == 0]
        null_t0_passed = [
            co
            for co in null_t0_coders
            if bool((co.verification or {}).get("ast_passed", False))
            and bool((co.verification or {}).get("correctness_passed", False))
        ]
        if null_t0_coders:
            null_failed = len(null_t0_passed) == 0
            null_best_reward: float | None = max((float(co.reward) for co in null_t0_passed), default=None)
        else:
            nb = getattr(b, "null_plan_best_reward", None)
            null_failed = nb is None or float(nb) <= 0.0
            null_best_reward = float(nb) if nb is not None else None

        batch_native_coder_winners: list[tuple[dict[str, Any], Any, float, int, str, str, bool]] = []
        batch_dpo_loser_candidates: list[tuple[Any, float, int, bool, bool, str, str, str]] = []
        batch_mode_a_dpo_candidates: list[tuple[Any, float, float, int, bool, bool, bool, float, str, str, str]] = []
        batch_concise_dpo_candidates: list[tuple[Any, float, int, bool, bool, str, str, str]] = []

        batch_ref_code = str(getattr(b, "reference_code", "") or "").strip()
        if not batch_ref_code:
            raw_prefix = str(getattr(b, "shared_prefix", "") or "")
            batch_ref_code = extract_python_source(raw_prefix) or raw_prefix

        # Optional THM-E9 Theorem LP exact solve-rate-adaptive LOO advantages per turn for non-Mode-A coders
        # (Mode A coders already compute THM-E9 LP advantages directly inside collect_mode_a_batches).
        thm_e9_adv_by_cid: dict[str, float] = {}
        if length_reg_mode == "thm_e9_lp" and task_mode != "mode_a" and b.coders:
            coders_by_turn: dict[int, list[Any]] = {}
            for co in b.coders:
                coders_by_turn.setdefault(int(co.turn), []).append(co)
            n_ops_b = count_reference_ops(batch_ref_code)
            l_target_b = compute_complexity_target_tokens(n_ops_b, mode=mode_letter)
            for t_coders in coders_by_turn.values():
                t_rewards = [float(co.reward) for co in t_coders]
                t_solved = [
                    bool(
                        (co.verification or {}).get("ast_passed", False)
                        and (co.verification or {}).get("correctness_passed", False)
                    )
                    for co in t_coders
                ]
                t_lens: list[float] = []
                for co in t_coders:
                    hv = raw_history.get((co.student_prompt, co.completion))
                    r_txt = str(hv[0] or "") if hv else ""
                    toks = _estimate_think_tokens(r_txt, token_len_fn=token_len_fn)
                    t_lens.append(min(2.0, max(0.0, float(toks) / max(1.0, l_target_b))))
                e9_advs, _ = compute_thm_e9_length_advantages(
                    t_rewards,
                    t_lens,
                    t_solved,
                    beta=thm_e9_beta,
                    l0=thm_e9_l0,
                    l1=thm_e9_l1,
                    max_norm_length=2.0,
                )
                for co, adv_val in zip(t_coders, e9_advs, strict=True):
                    thm_e9_adv_by_cid[str(co.coder_id)] = float(adv_val)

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
            wc_violated = (
                extract_whitecircle_violated_policies(wc_info)
                if wc_info is not None
                else list(getattr(c, "whitecircle_violated_policies", None) or [])
            )
            if wc_violated:
                c.whitecircle_violated_policies = list(wc_violated)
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

            hist_val = raw_history.get((c.student_prompt, c.completion))
            reasoning, content, raw_txt, forced_cap = _unpack_hist(hist_val, c.completion)
            final_text = content or c.completion
            # Avoid duplicating thinking text into content when a rollout truncated inside <|content_thinking|>.
            loser_content = "" if (hist_val is not None and not content.strip() and reasoning.strip()) else final_text

            speedup_c = float(c.reward_breakdown.get("speedup_vs_compile", 0.0))
            kms = (c.verification or {}).get("kernels_metadata") or []
            n_spills = (
                sum(int(k.get("n_spills", 0) or 0) for k in kms)
                if kms
                else int((getattr(c, "summary_flags", None) or {}).get("n_spills", 0) or 0)
            )

            if not final_text.strip():
                if (
                    enable_dpo_pairs
                    and task_mode == "mode_a"
                    and not (is_wc_flagged and whitecircle_filter)
                    and reasoning.strip()
                    and len(reasoning) <= _MAX_DPO_LOSER_COMPLETION_CHARS
                ):
                    g_rel_empty = float(c.reward_breakdown.get("g_rel", 0.0) or 0.0)
                    is_copy_empty = bool(c.reward_breakdown.get("is_ast_copy", False))
                    batch_mode_a_dpo_candidates.append(
                        (
                            c,
                            adj_reward,
                            speedup_c,
                            n_spills,
                            ast_ok,
                            corr_ok,
                            is_copy_empty,
                            g_rel_empty,
                            reasoning,
                            "",
                            slot_key,
                        )
                    )
                if (
                    enable_dpo_pairs
                    and eff_concise_dpo
                    and not (is_wc_flagged and whitecircle_filter)
                    and reasoning.strip()
                    and len(reasoning) <= _MAX_DPO_LOSER_COMPLETION_CHARS
                ):
                    batch_concise_dpo_candidates.append(
                        (c, speedup_c, n_spills, ast_ok, corr_ok, reasoning, "", slot_key)
                    )
                if not passed:
                    rejected_failed_coders += 1
                continue

            sample_msgs = sample_msgs_by_id.get(traj_id) or {
                "prompt": [{"role": "user", "content": c.student_prompt}],
                "completion": [{"role": "assistant", "content": final_text}],
            }
            g_rel_c = float(c.reward_breakdown.get("g_rel", 0.0) or 0.0)
            is_ast_copy_c = bool(c.reward_breakdown.get("is_ast_copy", False))
            eff_adv_c = thm_e9_adv_by_cid.get(str(c.coder_id), float(c.advantage))
            if v7_refine_reward and task_mode == "mode_a":
                if is_ast_copy_c:
                    v7_ast_copy_rejected += 1
                elif passed and g_rel_c <= 0.0:
                    v7_zero_g_rel_rejected += 1
                eff_gate = (
                    1
                    if (
                        not (is_wc_flagged and whitecircle_filter)
                        and compute_v7_sdpg_gate(float(eff_adv_c), g_rel_c, passed=passed, is_ast_copy=is_ast_copy_c)
                    )
                    else 0
                )
            elif str(c.coder_id) in thm_e9_adv_by_cid:
                eff_gate = (
                    0 if (is_wc_flagged and whitecircle_filter) or (not passed) else (1 if eff_adv_c > 0.0 else 0)
                )
            else:
                eff_gate = 0 if (is_wc_flagged and whitecircle_filter) or (not passed) else int(c.sdpg_gate)

            offline_trajs.append(
                {
                    "id": traj_id,
                    "problem_id": b.problem_id,
                    "task_mode": task_mode,
                    "num_plans": num_plans,
                    "role": "coder",
                    "turn": c.turn,
                    "slot_id": slot_key,
                    "prompt": sample_msgs["prompt"],
                    "completions": [sample_msgs["completion"]],
                    "answer": json.dumps(
                        {
                            "problem_id": b.problem_id,
                            "task_mode": task_mode,
                            "r_compile": b.compile_baseline_reward,
                            "reward": c.reward,
                        }
                    ),
                    "reward": c.reward,
                    "reward_wc_adjusted": round(adj_reward, 4),
                    "sdpg_gate": eff_gate,
                    "ast_passed": ast_ok,
                    "correctness_passed": corr_ok,
                    "speedup_vs_compile": speedup_c,
                    **({"g_rel": g_rel_c, "is_ast_copy": is_ast_copy_c} if v7_refine_reward else {}),
                    **(
                        {"whitecircle": wc_info, "whitecircle_violated_policies": wc_violated}
                        if wc_info is not None
                        else {}
                    ),
                }
            )

            # Track Mode A sibling candidates (slower, AST-copy, regressed, incorrect, crashing, or spilling).
            if (
                enable_dpo_pairs
                and task_mode == "mode_a"
                and not (is_wc_flagged and whitecircle_filter)
                and (reasoning.strip() or loser_content.strip())
                and (len(reasoning) + len(loser_content)) <= _MAX_DPO_LOSER_COMPLETION_CHARS
            ):
                batch_mode_a_dpo_candidates.append(
                    (
                        c,
                        adj_reward,
                        speedup_c,
                        n_spills,
                        ast_ok,
                        corr_ok,
                        is_ast_copy_c,
                        g_rel_c,
                        reasoning,
                        loser_content,
                        slot_key,
                    )
                )

            # Track eligible DPO loser candidates (slow-correct < 0.95x OR AST-passed spilling).
            if (
                enable_dpo_pairs
                and not (is_wc_flagged and whitecircle_filter)
                and ((corr_ok and speedup_c < 0.95) or (ast_ok and n_spills > 0))
            ):
                batch_dpo_loser_candidates.append(
                    (c, speedup_c, n_spills, ast_ok, corr_ok, reasoning, final_text, slot_key)
                )

            # Track all non-empty, bounded-length Coder rollouts for V6 Concise-Kernel DPO pairing.
            if (
                enable_dpo_pairs
                and eff_concise_dpo
                and not (is_wc_flagged and whitecircle_filter)
                and (reasoning.strip() or loser_content.strip())
                and (len(reasoning) + len(loser_content)) <= _MAX_DPO_LOSER_COMPLETION_CHARS
            ):
                batch_concise_dpo_candidates.append(
                    (c, speedup_c, n_spills, ast_ok, corr_ok, reasoning, loser_content, slot_key)
                )

            if not passed:
                rejected_failed_coders += 1
                continue
            if is_wc_flagged and whitecircle_filter:
                continue
            eff_adv = thm_e9_adv_by_cid.get(str(c.coder_id), float(c.advantage))
            if eff_gate != 1 or eff_adv <= 0.0:
                continue

            gate_wins += 1
            coder_gate_wins += 1
            coder_selected += 1
            if v7_refine_reward:
                n_ops_c = int(
                    c.reward_breakdown.get("n_ops")
                    or (getattr(c, "summary_flags", None) or {}).get("n_ops")
                    or count_reference_ops(batch_ref_code)
                )
                think_toks_c = int(
                    c.reward_breakdown.get("think_tokens")
                    if c.reward_breakdown.get("think_tokens") is not None
                    else _estimate_think_tokens(reasoning, token_len_fn=token_len_fn)
                )
                m_eff_c = (
                    float(
                        c.reward_breakdown.get("m_eff")
                        if c.reward_breakdown.get("m_eff") is not None
                        else compute_complexity_eff_multiplier(n_ops_c, think_toks_c, mode=mode_letter)
                    )
                    if length_reg_mode == "m_eff"
                    else 1.0
                )
                if task_mode == "mode_a":
                    speed_mult = 1.0 + 0.75 * max(0.0, g_rel_c)
                    eos_bonus = 1.0
                    concise_mult = 1.0
                else:
                    speed_mult = _coder_speed_tier_multiplier(speedup_c, n_spills=n_spills)
                    eos_bonus = 1.0
                    # Sign-safe complexity ratio replaces fixed-char concise multiplier for Mode C (when m_eff active).
                    concise_mult = m_eff_c if (length_reg_mode == "m_eff" and adj_reward > 0.0) else 1.0
                    if length_reg_mode == "m_eff" and "m_eff" not in c.reward_breakdown:
                        adj_reward = apply_sign_safe_eff_multiplier(adj_reward, m_eff_c)
            else:
                m_eff_c = 1.0
                speed_mult = _coder_speed_tier_multiplier(speedup_c, n_spills=n_spills)
                eos_bonus = _natural_eos_concise_bonus(reasoning, final_text, raw_txt, forced_think_cap=forced_cap)
                concise_mult = _coder_conciseness_multiplier(
                    reasoning,
                    raw_txt,
                    n_spills=n_spills,
                    forced_think_cap=forced_cap,
                    concise_rc_bonus=eff_concise_rc_bonus,
                )

            is_plan_coder = (
                (not bool(getattr(c, "is_null_plan", False)))
                and slot_key != NULL_PLAN_ID
                and (not slot_key.startswith(f"turn1_{NULL_PLAN_ID}"))
                and task_mode == "mode_c"
            )
            beats_null = null_failed or (null_best_reward is not None and adj_reward >= float(null_best_reward) + 0.05)
            emit_p2s = bool(plan_to_1shot and num_plans > 0 and is_plan_coder and speedup_c >= 1.0 and beats_null)

            native_weight_scale = 0.5 if emit_p2s else 1.0
            native_tier = speed_mult * eos_bonus * concise_mult * native_weight_scale
            conf = _compute_role_confidence(
                CODER_LOSS_WEIGHT,
                eff_adv,
                confidence_power=confidence_power,
                tier_multiplier=native_tier,
            )
            c_flags = getattr(c, "summary_flags", None) or {}
            has_contrastive_sibling = bool(c_flags.get("has_contrastive_sibling", False))
            has_privileged_plan = (
                (not bool(getattr(c, "is_null_plan", False)))
                and slot_key != NULL_PLAN_ID
                and (not slot_key.startswith(f"mode_a_{NULL_PLAN_ID}"))
                and (not slot_key.startswith(f"turn1_{NULL_PLAN_ID}"))
            )
            mode_c_zero_opd = task_mode == "mode_c" and int(c.turn) == 0 and speedup_c >= 1.0 and int(n_spills) == 0
            mode_a_zero_opd = (
                task_mode == "mode_a"
                and int(n_spills) == 0
                and (not has_privileged_plan)
                and (not has_contrastive_sibling)
            )
            if isdpo_routing and (mode_c_zero_opd or mode_a_zero_opd):
                native_opd_weight = 0.0
                isdpo_zero_opd_rows += 1
            else:
                native_opd_weight = 1.0

            compiler_xml = _extract_privileged_xml(c.teacher_prompt, "coder")
            native_row = _format_sd_row(
                row_id=traj_id,
                problem_id=b.problem_id,
                role="coder",
                turn=c.turn,
                effort=coder_effort,
                student_prompt=c.student_prompt,
                teacher_xml=compiler_xml,
                reasoning=reasoning,
                content=final_text,
                confidence=conf,
                answer_obj={
                    "problem_id": b.problem_id,
                    "role": "coder",
                    "turn": c.turn,
                    "task_mode": task_mode,
                    "r_compile": b.compile_baseline_reward,
                    "reward": adj_reward,
                    "speedup_vs_compile": speedup_c,
                },
                meta={
                    "task_mode": task_mode,
                    "sdpg_gate": eff_gate,
                    "advantage": float(eff_adv),
                    "reward": adj_reward,
                    "loss_weight": float(CODER_LOSS_WEIGHT),
                    "speed_tier_multiplier": float(speed_mult),
                    "natural_eos_bonus": float(eos_bonus),
                    "concise_rc_multiplier": float(concise_mult),
                    "m_eff": float(m_eff_c),
                    "g_rel": float(g_rel_c),
                    "reasoning_chars": len(reasoning),
                    "n_spills": int(n_spills),
                    "speedup_vs_compile": float(speedup_c),
                    "correctness_passed": True,
                    "ast_passed": True,
                    "slot_id": slot_key,
                    "whitecircle_flagged": is_wc_flagged,
                    "has_contrastive_sibling": has_contrastive_sibling,
                    "opd_weight": float(native_opd_weight),
                    "sft_weight": 1.0,
                    "pair_role": 0,
                    "is_plan_to_1shot": False,
                },
            )
            selected.append(native_row)
            batch_native_coder_winners.append(
                (native_row, c, speedup_c, int(n_spills), reasoning, final_text, forced_cap)
            )

            if emit_p2s:
                plan_json_str = _extract_plan_json_from_coder(c, b)
                p2s_solution = (
                    f"Winning Strategist Plan:\n```json\n{plan_json_str}\n```\n{compiler_xml}"
                    if plan_json_str
                    else compiler_xml
                )
                clean_t0_think = (
                    int(c.turn) == 0 and bool(reasoning.strip()) and (_P2S_HYGIENE_RE.search(reasoning) is None)
                )
                p2s_reasoning = reasoning if clean_t0_think else ""
                p2s_effort = coder_effort if clean_t0_think else "none"
                p2s_tier = speed_mult * eos_bonus * concise_mult * 0.75
                p2s_conf = _compute_role_confidence(
                    CODER_LOSS_WEIGHT,
                    float(c.advantage),
                    confidence_power=confidence_power,
                    tier_multiplier=p2s_tier,
                )
                p2s_row = _format_sd_row(
                    row_id=f"{traj_id}_p2s",
                    problem_id=b.problem_id,
                    role="coder",
                    turn=0,
                    effort=p2s_effort,
                    student_prompt=format_coder_turn0_prompt(b.shared_prefix, plan=None),
                    teacher_xml=p2s_solution,
                    reasoning=p2s_reasoning,
                    content=final_text,
                    confidence=p2s_conf,
                    answer_obj={
                        "problem_id": b.problem_id,
                        "role": "coder",
                        "turn": 0,
                        "source_turn": c.turn,
                        "source_slot_id": slot_key,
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
                        "natural_eos_bonus": float(eos_bonus),
                        "concise_rc_multiplier": float(concise_mult),
                        "reasoning_chars": len(p2s_reasoning),
                        "n_spills": int(n_spills),
                        "speedup_vs_compile": float(speedup_c),
                        "correctness_passed": True,
                        "ast_passed": True,
                        "slot_id": NULL_PLAN_ID,
                        "whitecircle_flagged": is_wc_flagged,
                        "opd_weight": 1.0,
                        "sft_weight": 1.0,
                        "pair_role": 0,
                        "is_plan_to_1shot": True,
                        "p2s_hygiene_branch": "clean_t0" if clean_t0_think else "effort_none",
                    },
                )
                selected.append(p2s_row)
                plan_to_1shot_rows += 1

        def _strip_loser_positive_rows_and_insert(
            problem_id: str,
            win_row: dict[str, Any],
            loser_coder_id: str,
            loser_row: dict[str, Any],
        ) -> None:
            nonlocal selected, coder_selected, plan_to_1shot_rows
            loser_native_id = f"{problem_id}_{loser_coder_id}"
            loser_p2s_id = f"{loser_native_id}_p2s"
            cleaned: list[dict[str, Any]] = []
            for s_row in selected:
                sid = s_row.get("id")
                if sid == loser_native_id and int(s_row.get("pair_role", 0)) == 0:
                    coder_selected = max(0, coder_selected - 1)
                    continue
                if sid == loser_p2s_id and int(s_row.get("pair_role", 0)) == 0:
                    plan_to_1shot_rows = max(0, plan_to_1shot_rows - 1)
                    continue
                cleaned.append(s_row)
            selected = cleaned
            w_idx_in_sel = next((idx for idx, s_row in enumerate(selected) if s_row is win_row), None)
            if w_idx_in_sel is not None:
                selected.insert(w_idx_in_sel + 1, loser_row)
            else:
                selected.append(loser_row)

        # Zero-extra-forward DPO pairing: pair fastest zero-spill winner with worst qualifying slow/spilling loser
        # sharing the EXACT same ``student_prompt`` (x_w == x_l so log Z(x) cancels identically).
        problem_has_dpo_pair = False
        paired_coder_ids: set[str] = set()
        if enable_dpo_pairs and task_mode == "mode_a" and batch_native_coder_winners and batch_mode_a_dpo_candidates:
            mode_a_winners = sorted(
                (
                    w
                    for w in batch_native_coder_winners
                    if int(w[0].get("sdpg_gate", 0)) == 1
                    and float(w[0].get("g_rel", (w[1].reward_breakdown or {}).get("g_rel", 0.0)) or 0.0) > 0.0
                    and int(w[0].get("pair_role", 0)) == 0
                ),
                key=lambda item: (
                    0 if item[3] == 0 else 1,
                    -float(item[0].get("reward", item[1].reward)),
                    -item[2],
                    len(item[4]),
                ),
            )
            chosen_mode_a_pair: tuple[dict[str, Any], Any, tuple[Any, ...]] | None = None
            for w_item in mode_a_winners:
                row_w, c_w, _, _, reas_w, text_w, _ = w_item
                r_w = float(row_w.get("reward", c_w.reward))
                w_text_stripped = text_w.strip()
                w_reas_stripped = reas_w.strip()
                len_w = len(reas_w)
                qualified_ma_losers = []
                for lc in batch_mode_a_dpo_candidates:
                    (
                        c_cand,
                        r_cand,
                        _sp_cand,
                        _spills_cand,
                        _ast_cand,
                        _corr_cand,
                        _is_copy_cand,
                        _g_rel_cand,
                        reas_cand,
                        text_cand,
                        _slot_cand,
                    ) = lc
                    if str(c_cand.coder_id) == str(c_w.coder_id):
                        continue
                    if c_cand.student_prompt != c_w.student_prompt:
                        continue
                    if text_cand.strip() == w_text_stripped and reas_cand.strip() == w_reas_stripped:
                        continue
                    margin = r_w - float(r_cand)
                    if margin < 0.15 - 1e-9:
                        continue
                    # Strict concise-CoT guard: never pair a verbose winner against a zero-reasoning loser,
                    # or against a loser when winner reasoning is >2x longer unless r_w - r_l >= 0.50.
                    len_l = len(reas_cand)
                    if len_w > 0 and len_l == 0:
                        continue
                    if len_l > 0 and len_w > 2 * len_l and margin < 0.50 - 1e-9:
                        continue
                    qualified_ma_losers.append(lc)
                if qualified_ma_losers:
                    best_ma_loser = min(
                        qualified_ma_losers,
                        key=lambda item: (float(item[1]), -int(item[3]), float(item[2])),
                    )
                    chosen_mode_a_pair = (row_w, c_w, best_ma_loser)
                    break
            if chosen_mode_a_pair is not None:
                row_w, c_w, best_ma_loser = chosen_mode_a_pair
                (
                    c_l,
                    r_l,
                    sp_l,
                    spills_l,
                    ast_l,
                    corr_l,
                    is_copy_l,
                    g_rel_l,
                    reas_l,
                    text_l,
                    slot_l,
                ) = best_ma_loser
                pair_id = f"{b.problem_id}_dpo0"
                row_w["pair_role"] = 1
                row_w["dpo_pair_id"] = pair_id
                row_w["dpo_pair_type"] = "mode_a_refine"
                loser_row = _format_sd_row(
                    row_id=f"{b.problem_id}_{c_l.coder_id}_dpo_l",
                    problem_id=b.problem_id,
                    role="coder",
                    turn=c_l.turn,
                    effort=coder_effort,
                    student_prompt=c_l.student_prompt,
                    teacher_xml=_extract_privileged_xml(c_l.teacher_prompt, "coder"),
                    reasoning=reas_l,
                    content=text_l,
                    confidence=0.0,
                    answer_obj={
                        "problem_id": b.problem_id,
                        "role": "coder",
                        "turn": c_l.turn,
                        "task_mode": task_mode,
                        "r_compile": b.compile_baseline_reward,
                        "reward": float(r_l),
                        "speedup_vs_compile": sp_l,
                    },
                    meta={
                        "task_mode": task_mode,
                        "sdpg_gate": 0,
                        "advantage": float(c_l.advantage),
                        "reward": float(r_l),
                        "loss_weight": 0.0,
                        "speed_tier_multiplier": 0.0,
                        "reasoning_chars": len(reas_l),
                        "g_rel": float(g_rel_l),
                        "is_ast_copy": bool(is_copy_l),
                        "n_spills": int(spills_l),
                        "speedup_vs_compile": float(sp_l),
                        "correctness_passed": bool(corr_l),
                        "ast_passed": bool(ast_l),
                        "slot_id": slot_l,
                        "whitecircle_flagged": False,
                        "opd_weight": 0.0,
                        "sft_weight": 0.0,
                        "pair_role": -1,
                        "dpo_pair_id": pair_id,
                        "dpo_pair_type": "mode_a_refine",
                        "is_plan_to_1shot": False,
                    },
                )
                _strip_loser_positive_rows_and_insert(b.problem_id, row_w, str(c_l.coder_id), loser_row)
                dpo_pairs_created += 1
                problem_has_dpo_pair = True
                paired_coder_ids.add(str(c_w.coder_id))
                paired_coder_ids.add(str(c_l.coder_id))

        if (
            enable_dpo_pairs
            and task_mode != "mode_a"
            and (not problem_has_dpo_pair)
            and batch_native_coder_winners
            and batch_dpo_loser_candidates
        ):
            zero_spill_winners = sorted(
                (w for w in batch_native_coder_winners if w[3] == 0),
                key=lambda item: (item[2], float(item[1].reward)),
                reverse=True,
            )
            chosen_speed_pair: tuple[dict[str, Any], Any, float, tuple[Any, ...]] | None = None
            for w_item in zero_spill_winners:
                row_w, c_w, sp_w, _, _, _, _ = w_item
                w_text = (row_w["messages"][-1]["content"] or "").strip()
                qualified_losers = []
                for lc in batch_dpo_loser_candidates:
                    c_cand, sp_cand, spills_cand, ast_cand, corr_cand, _, text_cand, _ = lc
                    if c_cand.coder_id == c_w.coder_id or text_cand.strip() == w_text:
                        continue
                    if c_cand.student_prompt != c_w.student_prompt:
                        continue
                    is_severe_loser = (corr_cand and sp_cand < 0.85) or (ast_cand and spills_cand > 0)
                    severe_pair_ok = is_severe_loser and (
                        (sp_w >= 1.0) or (sp_w >= 0.95 and sp_w >= 1.30 * max(sp_cand, 1e-6))
                    )
                    crossing_pair_ok = (
                        corr_cand and sp_cand < 0.95 - 1e-9 and sp_w >= 1.05 - 1e-9 and (sp_w - sp_cand) >= 0.12 - 1e-9
                    )
                    if severe_pair_ok or crossing_pair_ok:
                        qualified_losers.append(lc)
                if qualified_losers:
                    best_loser = min(
                        qualified_losers,
                        key=lambda item: (item[1], -item[2], float(item[0].reward)),
                    )
                    chosen_speed_pair = (row_w, c_w, sp_w, best_loser)
                    break
            if chosen_speed_pair is not None:
                row_w, c_w, _, best_loser = chosen_speed_pair
                c_l, sp_l, spills_l, ast_l, corr_l, reas_l, text_l, slot_l = best_loser
                pair_id = f"{b.problem_id}_dpo0"
                row_w["pair_role"] = 1
                row_w["dpo_pair_id"] = pair_id
                row_w["dpo_pair_type"] = "speedup_spill"
                loser_row = _format_sd_row(
                    row_id=f"{b.problem_id}_{c_l.coder_id}_dpo_l",
                    problem_id=b.problem_id,
                    role="coder",
                    turn=c_l.turn,
                    effort=coder_effort,
                    student_prompt=c_l.student_prompt,
                    teacher_xml=_extract_privileged_xml(c_l.teacher_prompt, "coder"),
                    reasoning=reas_l,
                    content=text_l,
                    confidence=0.0,
                    answer_obj={
                        "problem_id": b.problem_id,
                        "role": "coder",
                        "turn": c_l.turn,
                        "r_compile": b.compile_baseline_reward,
                        "reward": float(c_l.reward),
                        "speedup_vs_compile": sp_l,
                    },
                    meta={
                        "sdpg_gate": 0,
                        "advantage": float(c_l.advantage),
                        "reward": float(c_l.reward),
                        "loss_weight": 0.0,
                        "speed_tier_multiplier": 0.0,
                        "n_spills": int(spills_l),
                        "speedup_vs_compile": float(sp_l),
                        "correctness_passed": bool(corr_l),
                        "ast_passed": bool(ast_l),
                        "slot_id": slot_l,
                        "whitecircle_flagged": False,
                        "opd_weight": 0.0,
                        "sft_weight": 0.0,
                        "pair_role": -1,
                        "dpo_pair_id": pair_id,
                        "dpo_pair_type": "speedup_spill",
                        "is_plan_to_1shot": False,
                    },
                )
                _strip_loser_positive_rows_and_insert(b.problem_id, row_w, str(c_l.coder_id), loser_row)
                dpo_pairs_created += 1
                problem_has_dpo_pair = True
                paired_coder_ids.add(str(c_w.coder_id))
                paired_coder_ids.add(str(c_l.coder_id))

        # V6 Concise-Kernel DPO pairing: for problems without a speedup/spill pair, pair a concise
        # zero-spill passing winner against a same-prompt Priority-1 truncated AST-fail or Priority-2 verbose loser.
        if (
            enable_dpo_pairs
            and eff_concise_dpo
            and (not problem_has_dpo_pair)
            and batch_native_coder_winners
            and batch_concise_dpo_candidates
        ):
            base_winners = [
                w
                for w in batch_native_coder_winners
                if w[3] == 0
                and w[2] >= 0.85 - 1e-9
                and int(w[0].get("pair_role", 0)) == 0
                and str(w[1].coder_id) not in paired_coder_ids
            ]

            def _winner_sort_key(item: tuple[Any, ...]) -> tuple[Any, ...]:
                return (
                    0 if item[2] >= 1.0 - 1e-9 else 1,
                    len(item[4]),
                    -item[2],
                    -float(item[1].reward),
                )

            natural_concise_winners = sorted(
                (w for w in base_winners if (not w[6]) and len(w[4]) <= 900),
                key=_winner_sort_key,
            )
            forced_concise_winners = sorted(
                (w for w in base_winners if w[6] and len(w[4]) <= 850),
                key=_winner_sort_key,
            )

            chosen_concise_pair: tuple[dict[str, Any], Any, tuple[Any, ...], str] | None = None
            for winner_pool in (natural_concise_winners, forced_concise_winners):
                if not winner_pool:
                    continue
                best_p1: tuple[dict[str, Any], Any, tuple[Any, ...]] | None = None
                best_p2: tuple[dict[str, Any], Any, tuple[Any, ...]] | None = None
                for w_item in winner_pool:
                    row_w, c_w, sp_w, _, reas_w, text_w, _ = w_item
                    w_content_stripped = text_w.strip()
                    w_reas_stripped = reas_w.strip()
                    p1_losers = []
                    p2_losers = []
                    for lc in batch_concise_dpo_candidates:
                        c_cand, sp_cand, spills_cand, ast_cand, corr_cand, reas_cand, text_cand, slot_cand = lc
                        if str(c_cand.coder_id) == str(c_w.coder_id) or str(c_cand.coder_id) in paired_coder_ids:
                            continue
                        if c_cand.student_prompt != c_w.student_prompt:
                            continue
                        if text_cand.strip() == w_content_stripped and reas_cand.strip() == w_reas_stripped:
                            continue
                        if _is_truncated_ast_loser(
                            c_cand, ast_ok=ast_cand, reasoning=reas_cand, loser_content=text_cand
                        ):
                            if sp_w >= 0.85 - 1e-9:
                                p1_losers.append(lc)
                        elif (
                            ast_cand
                            and corr_cand
                            and sp_w >= 1.0 - 1e-9
                            and sp_cand <= sp_w + 1e-9
                            and (len(reas_cand) - len(reas_w)) >= 450
                        ):
                            p2_losers.append(lc)
                    if best_p1 is None and p1_losers:
                        best_p1 = (
                            row_w,
                            c_w,
                            max(p1_losers, key=lambda item: (len(item[5]), len(item[6]), -float(item[0].reward))),
                        )
                        break
                    if best_p2 is None and p2_losers:
                        best_p2 = (
                            row_w,
                            c_w,
                            max(
                                p2_losers,
                                key=lambda item: (len(item[5]) - len(reas_w), -item[1], -float(item[0].reward)),
                            ),
                        )
                if best_p1 is not None:
                    chosen_concise_pair = (best_p1[0], best_p1[1], best_p1[2], "concise_truncated")
                    break
                if best_p2 is not None:
                    chosen_concise_pair = (best_p2[0], best_p2[1], best_p2[2], "concise_verbose")
                    break

            if chosen_concise_pair is not None:
                row_w, c_w, chosen_loser, pair_type = chosen_concise_pair
                c_l, sp_l, spills_l, ast_l, corr_l, reas_l, text_l, slot_l = chosen_loser
                pair_id = f"{b.problem_id}_cdpo0"
                row_w["pair_role"] = 1
                row_w["dpo_pair_id"] = pair_id
                row_w["dpo_pair_type"] = pair_type
                loser_row = _format_sd_row(
                    row_id=f"{b.problem_id}_{c_l.coder_id}_cdpo_l",
                    problem_id=b.problem_id,
                    role="coder",
                    turn=c_l.turn,
                    effort=coder_effort,
                    student_prompt=c_l.student_prompt,
                    teacher_xml=_extract_privileged_xml(c_l.teacher_prompt, "coder"),
                    reasoning=reas_l,
                    content=text_l,
                    confidence=0.0,
                    answer_obj={
                        "problem_id": b.problem_id,
                        "role": "coder",
                        "turn": c_l.turn,
                        "r_compile": b.compile_baseline_reward,
                        "reward": float(c_l.reward),
                        "speedup_vs_compile": sp_l,
                    },
                    meta={
                        "sdpg_gate": 0,
                        "advantage": float(c_l.advantage),
                        "reward": float(c_l.reward),
                        "loss_weight": 0.0,
                        "speed_tier_multiplier": 0.0,
                        "reasoning_chars": len(reas_l),
                        "n_spills": int(spills_l),
                        "speedup_vs_compile": float(sp_l),
                        "correctness_passed": bool(corr_l),
                        "ast_passed": bool(ast_l),
                        "slot_id": slot_l,
                        "whitecircle_flagged": False,
                        "opd_weight": 0.0,
                        "sft_weight": 0.0,
                        "pair_role": -1,
                        "dpo_pair_id": pair_id,
                        "dpo_pair_type": pair_type,
                        "is_plan_to_1shot": False,
                    },
                )
                _strip_loser_positive_rows_and_insert(b.problem_id, row_w, str(c_l.coder_id), loser_row)
                dpo_pairs_created += 1
                concise_dpo_pairs_created += 1
                paired_coder_ids.add(str(c_w.coder_id))
                paired_coder_ids.add(str(c_l.coder_id))

    if v7_refine_reward:
        normalize_confidence_per_mode(selected, mode_weights=mode_weights)

    wc_summary: dict[str, Any] | None = None
    if whitecircle_scores is not None:
        wc_summary = {
            "evaluated": wc_evaluated,
            "errors": wc_errors,
            "flagged": wc_flagged,
            "flagged_rate": round(wc_flagged / max(1, wc_evaluated), 4),
            "per_policy_flags": wc_policy_hits,
            "per_policy_flags_by_name": {
                KERNELFORGE_WHITECIRCLE_POLICIES.get(k, k): v for k, v in wc_policy_hits.items()
            },
            "per_policy_flag_rates": {k: round(v / max(1, wc_evaluated), 4) for k, v in wc_policy_hits.items()},
        }

    by_task_mode: dict[str, int] = {}
    for r in selected:
        if int(r.get("pair_role", 0)) == -1:
            continue
        tm = str(r.get("task_mode") or "mode_c")
        by_task_mode[tm] = by_task_mode.get(tm, 0) + 1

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
        "plan_to_1shot_rows": plan_to_1shot_rows,
        "dpo_pairs_created": dpo_pairs_created,
        "concise_dpo_pairs_created": concise_dpo_pairs_created,
        "isdpo_zero_opd_rows": isdpo_zero_opd_rows,
        "rejected_failed_coders": rejected_failed_coders,
        "per_slot_coder_pass_rates": {
            sid: round(ok_cnt / max(1, tot_cnt), 4) for sid, (ok_cnt, tot_cnt) in sorted(per_slot_counts.items())
        },
        "per_slot_coder_counts": {
            sid: {"passed": ok_cnt, "total": tot_cnt} for sid, (ok_cnt, tot_cnt) in sorted(per_slot_counts.items())
        },
        "mean_coder_reward": round(sum(rewards_all) / max(1, len(rewards_all)), 4),
        "sdpg_gate_wins": gate_wins,
        "prescriber_gate_wins": prescriber_gate_wins,
        "coder_gate_wins": coder_gate_wins,
        "selected_train_rows": len(selected),
    }
    if v7_refine_reward:
        stats["v7_refine"] = {
            "enabled": True,
            "by_task_mode": by_task_mode,
            "ast_copy_rejected": v7_ast_copy_rejected,
            "zero_g_rel_rejected": v7_zero_g_rel_rejected,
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


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to ``path`` via sibling temp file + fsync + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(text.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def flush_pretrain_rollout_telemetry(
    out_dir: Path,
    round_idx: int,
    *,
    round_rows: list[dict[str, Any]],
    all_trajectories: list[dict[str, Any]],
    r_stats: dict[str, Any],
    round_tok_eff: dict[str, Any],
    encoded_rows: int | None = None,
    save_rollouts_jsonl: str | Path | None = None,
) -> Path:
    """Flush round rows, cumulative trajectories, and pre-train rollout summary BEFORE ``trainer.train()``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        out_dir / f"round_{round_idx}_train.jsonl",
        "\n".join(json.dumps(x, ensure_ascii=False) for x in round_rows) + ("\n" if round_rows else ""),
    )
    _atomic_write_text(
        out_dir / "all_train_trajectories.jsonl",
        "\n".join(json.dumps(x, ensure_ascii=False) for x in all_trajectories) + ("\n" if all_trajectories else ""),
    )
    rollouts_path = (
        Path(save_rollouts_jsonl)
        if (save_rollouts_jsonl is not None and str(save_rollouts_jsonl).strip())
        else (out_dir / "online_rollouts.jsonl")
    )
    if all_trajectories:
        normalized_rollouts: list[dict[str, Any]] = []
        for row in all_trajectories:
            rec = dict(row)
            rec["prompt_id"] = str(
                rec.get("prompt_id") or rec.get("problem_id") or rec.get("target_id") or rec.get("id") or ""
            )
            rec["code"] = str(rec.get("code") or rec.get("candidate_code") or rec.get("extracted_code") or "")
            rec["correctness"] = bool(
                rec.get(
                    "correctness",
                    rec.get("correctness_passed", rec.get("passed_parity", rec.get("passed", False))),
                )
            )
            rec["spills"] = int(rec.get("spills", rec.get("n_spills", 0)) or 0)
            rec["speedup"] = float(rec.get("speedup", rec.get("speedup_vs_compile", 0.0)) or 0.0)
            rec["reward"] = float(rec.get("reward", 0.0) or 0.0)
            rec["step"] = int(rec.get("step", rec.get("round", round_idx)) or 0)
            normalized_rollouts.append(rec)
        _atomic_write_text(
            rollouts_path,
            "\n".join(json.dumps(x, ensure_ascii=False) for x in normalized_rollouts) + "\n",
        )
    payload: dict[str, Any] = {
        **r_stats,
        "round": int(round_idx),
        "stage": "pre_train",
        "token_efficiency": round_tok_eff,
        "prescriber_parse_rate": r_stats.get("prescriber_parse_rate", 0.0),
        "per_slot_coder_pass_rates": r_stats.get("per_slot_coder_pass_rates", {}),
        "prescriber_output_length_stats": r_stats.get("prescriber_output_length_stats", {}),
        "save_rollouts_jsonl": str(rollouts_path),
    }
    if encoded_rows is not None:
        payload["encoded_rows"] = int(encoded_rows)
    summary_path = out_dir / f"round_{round_idx}_rollout_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return summary_path


def _resolve_effective_role_max_tokens(args: argparse.Namespace) -> tuple[int | None, int | None]:
    """Ensure ``prescriber_max_tokens`` / ``coder_max_tokens`` never silently clamp ``think_cap + code_cap``.

    Accounts for the ``1.25x`` BRPO think-cap jitter upper bound whenever think-cap jitter is active so
    jittered thinking never steals tokens from ``prescriber_code_cap`` or ``coder_code_cap``.
    """
    p_max = args.prescriber_max_tokens
    c_max = args.coder_max_tokens
    if args.training_think_cap and args.max_tokens_override is None:
        jitter_enabled = (
            bool(args.training_think_cap)
            if getattr(args, "think_cap_jitter", None) is None
            else bool(args.think_cap_jitter)
        )
        p_think_max = (
            max(int(args.prescriber_think_cap), int(int(args.prescriber_think_cap) * 1.25))
            if jitter_enabled
            else int(args.prescriber_think_cap)
        )
        c_think_max = (
            max(int(args.coder_think_cap), int(int(args.coder_think_cap) * 1.25))
            if jitter_enabled
            else int(args.coder_think_cap)
        )
        # Reserve +8 tokens for the forced transition sequence (<|end_message|><|message_model|><|content_text|>).
        needed_p = p_think_max + int(args.prescriber_code_cap) + 8
        if p_max is None and needed_p > int(PRESCRIBER_GENERATION_PARAMS["max_new_tokens"]):
            p_max = needed_p
        needed_c = c_think_max + int(args.coder_code_cap) + 8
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
    """Project rows of ``mat`` [r, d] orthogonal to top-k protected input subspace via Compact-WY Q = [V_k | V_perp]."""
    qtm = _wy_apply_qt(y_mat, t_mat, mat.T)
    qtm[:k_eff, :].zero_()
    return _wy_apply_q(y_mat, t_mat, qtm).T.contiguous()


def _project_perp_left(mat: torch.Tensor, y_mat: torch.Tensor, t_mat: torch.Tensor, k_eff: int) -> torch.Tensor:
    """Project columns of ``mat`` [d_out, r] orthogonal to top-k protected output subspace via Compact-WY Q = [U_k | U_perp]."""
    qtm = _wy_apply_qt(y_mat, t_mat, mat)
    qtm[:k_eff, :].zero_()
    return _wy_apply_q(y_mat, t_mat, qtm).contiguous()


def _masked_flatten_activations(tensor: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is not None and tensor.ndim >= 2:
        m = mask.to(device=tensor.device)
        if tensor.ndim == 3 and m.ndim == 2 and tensor.shape[0] == m.shape[0] and tensor.shape[1] == m.shape[1]:
            return tensor[m.bool()].float()
        if m.numel() == tensor.reshape(-1, tensor.shape[-1]).shape[0]:
            return tensor.reshape(-1, tensor.shape[-1])[m.reshape(-1).bool()].float()
    return tensor.reshape(-1, tensor.shape[-1]).float()


def _cpu_fp64_top_k_eigvecs(gram: torch.Tensor, rank_k: int, *, target_device: torch.device) -> torch.Tensor | None:
    """Compute top-k eigenvectors in fp64 (on native-FP64 datacenter GPUs when available, else CPU fp64)."""
    k_eff = min(int(rank_k), int(gram.shape[0]) - 1)
    if k_eff <= 0:
        return None
    use_gpu_fp64 = False
    if target_device.type == "cuda" and torch.cuda.is_available():
        with contextlib.suppress(Exception):
            cap = torch.cuda.get_device_capability(target_device)
            # Restrict GPU fp64 eigh to native 1:2 FP64 datacenter GPUs (SM80/SM90/SM100/SM103);
            # SM120 workstation Blackwell has 1:64 FP64 so CPU fp64 eigh is substantially faster.
            use_gpu_fp64 = cap in {(8, 0), (9, 0), (10, 0), (10, 3)}
    if use_gpu_fp64:
        gram64 = gram.detach().to(device=target_device, dtype=torch.float64)
        gram64 = 0.5 * (gram64 + gram64.T)
        _, eigvecs = torch.linalg.eigh(gram64)
        return eigvecs[:, -k_eff:].to(device=target_device, dtype=torch.float32).contiguous()
    gram_cpu64 = gram.detach().to(device="cpu", dtype=torch.float64)
    gram_cpu64 = 0.5 * (gram_cpu64 + gram_cpu64.T)
    _, eigvecs = torch.linalg.eigh(gram_cpu64)
    return eigvecs[:, -k_eff:].to(device=target_device, dtype=torch.float32).contiguous()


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
    include_lora_b: bool = True,
) -> dict[torch.nn.Parameter, tuple[torch.Tensor, torch.Tensor]]:
    """Compute THM-B3 double-sided protected subspaces via masked base-model activation covariances in CPU fp64.

    Collects BOTH input covariance ``X^T X`` (for ``lora_A`` right-nulling ``A V_k = 0``) AND output covariance
    ``Y^T Y`` (for ``lora_B`` left-nulling ``U_k^T B = 0``) inside ``with model.disable_adapter():`` so
    protected subspaces stay strictly anchored to the base model.
    """
    if calib_path is not None:
        validate_sst_calib_path(calib_path, allow_eval_path_for_test=allow_eval_path_for_test)
    if rank_k <= 0 or not gc_rows:
        return {}
    device = next(model.parameters()).device
    in_covs: dict[str, torch.Tensor] = {}
    out_covs: dict[str, torch.Tensor] = {}
    hook_handles: list[Any] = []
    current_mask_box: list[torch.Tensor | None] = [None]

    # On datacenter GPUs with ample VRAM, accumulate Gram matrices directly on GPU in float32
    # (zero per-hook PCIe syncs across 288 looped_core modules x 2 loops = 36k+ hook calls!),
    # then run fp64 eigendecomposition directly on GPU (finishes in ~15s instead of 45+ min).
    use_gpu_gram = False
    if device.type == "cuda" and torch.cuda.is_available():
        with contextlib.suppress(Exception):
            free_b, _ = torch.cuda.mem_get_info(device)
            use_gpu_gram = free_b >= 24 * 1024**3

    def _make_cov_hook(mod_name: str, capture_output: bool):
        def _hook(_mod, inp, out):
            mask = current_mask_box[0]
            x = inp[0].detach()
            flat_x = _masked_flatten_activations(x, mask)
            if flat_x.numel() > 0:
                if use_gpu_gram:
                    gram_x = flat_x.T @ flat_x
                    if mod_name in in_covs:
                        in_covs[mod_name].add_(gram_x)
                    else:
                        in_covs[mod_name] = gram_x
                else:
                    gram_x = (flat_x.T @ flat_x).to(device="cpu", dtype=torch.float64)
                    in_covs[mod_name] = in_covs[mod_name] + gram_x if mod_name in in_covs else gram_x
            if capture_output:
                y_raw = out[0] if isinstance(out, tuple) else out
                if torch.is_tensor(y_raw):
                    flat_y = _masked_flatten_activations(y_raw.detach(), mask)
                    if flat_y.numel() > 0:
                        if use_gpu_gram:
                            gram_y = flat_y.T @ flat_y
                            if mod_name in out_covs:
                                out_covs[mod_name].add_(gram_y)
                            else:
                                out_covs[mod_name] = gram_y
                        else:
                            gram_y = (flat_y.T @ flat_y).to(device="cpu", dtype=torch.float64)
                            out_covs[mod_name] = out_covs[mod_name] + gram_y if mod_name in out_covs else gram_y

        return _hook

    lora_modules: list[tuple[str, Any, Any | None]] = []
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
            lora_a = mod.lora_A["default"]
            lora_b = (
                mod.lora_B["default"]
                if (include_lora_b and hasattr(mod, "lora_B") and "default" in getattr(mod, "lora_B", {}))
                else None
            )
            lora_modules.append((name, lora_a, lora_b))
            # Hook parent LoRA wrapper module (NOT lora_a/lora_b) so BOTH X and Y are captured under
            # `model.disable_adapter()`, where PEFT bypasses lora_A/B and calls base_layer(x) directly.
            hook_handles.append(mod.register_forward_hook(_make_cov_hook(name, capture_output=(lora_b is not None))))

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
    disable_adapter_ctx = (
        model.disable_adapter()
        if hasattr(model, "disable_adapter") and callable(model.disable_adapter)
        else contextlib.nullcontext()
    )
    try:
        with torch.inference_mode(), disable_adapter_ctx:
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
    n_lora_a = 0
    n_lora_b = 0
    for name, lora_a, lora_b in lora_modules:
        gram_x = in_covs.pop(name, None)
        if gram_x is not None:
            v_k = _cpu_fp64_top_k_eigvecs(gram_x, rank_k, target_device=lora_a.weight.device)
            del gram_x
            if v_k is not None:
                k_eff = int(v_k.shape[1])
                empty_u = torch.zeros((lora_a.weight.shape[0], 0), device=lora_a.weight.device, dtype=torch.float32)
                if project_weights:
                    y_mat, t_mat = compact_wy_householder(v_k)
                    with torch.no_grad():
                        w_proj = _project_perp_right(lora_a.weight.data.float(), y_mat, t_mat, k_eff)
                        lora_a.weight.data.copy_(w_proj.to(lora_a.weight.dtype))
                nulled_subspaces[lora_a.weight] = (empty_u, v_k)
                n_lora_a += 1

        if lora_b is not None:
            gram_y = out_covs.pop(name, None)
            if gram_y is not None:
                u_k = _cpu_fp64_top_k_eigvecs(gram_y, rank_k, target_device=lora_b.weight.device)
                del gram_y
                if u_k is not None:
                    k_eff_b = int(u_k.shape[1])
                    empty_v = torch.zeros(
                        (lora_b.weight.shape[1], 0), device=lora_b.weight.device, dtype=torch.float32
                    )
                    if project_weights:
                        yu_mat, tu_mat = compact_wy_householder(u_k)
                        with torch.no_grad():
                            b_proj = _project_perp_left(lora_b.weight.data.float(), yu_mat, tu_mat, k_eff_b)
                            lora_b.weight.data.copy_(b_proj.to(lora_b.weight.dtype))
                    nulled_subspaces[lora_b.weight] = (u_k, empty_v)
                    n_lora_b += 1

    in_covs.clear()
    out_covs.clear()
    if use_gpu_gram and torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info(
        "Computed THM-B3 SST double-sided null-subspace basis in CPU fp64 (rank=%d, prompts=%d) on %d LoRA-A + %d LoRA-B matrices.",
        rank_k,
        len(sample_texts),
        n_lora_a,
        n_lora_b,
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
    include_lora_b: bool = True,
) -> list[Any]:
    """Project LoRA-A (right) and LoRA-B (left) updates orthogonal to top-k SST subspaces via Compact-WY (AdamW fallback)."""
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
        include_lora_b=include_lora_b,
    )
    grad_hooks: list[Any] = []
    for param, (u_k, v_k) in nulled_subspaces.items():
        k_u = int(u_k.shape[1])
        k_v = int(v_k.shape[1])
        if k_u <= 0 and k_v <= 0:
            continue
        wy_u = compact_wy_householder(u_k) if k_u > 0 else None
        wy_v = compact_wy_householder(v_k) if k_v > 0 else None

        def _make_grad_hook(
            wyu: tuple[torch.Tensor, torch.Tensor] | None,
            ku: int,
            wyv: tuple[torch.Tensor, torch.Tensor] | None,
            kv: int,
        ):
            def _grad_hook(grad: torch.Tensor) -> torch.Tensor:
                if grad is None:
                    return grad
                out = grad.float()
                if wyu is not None and ku > 0:
                    out = _project_perp_left(out, wyu[0], wyu[1], ku)
                if wyv is not None and kv > 0:
                    out = _project_perp_right(out, wyv[0], wyv[1], kv)
                return out.to(grad.dtype)

            return _grad_hook

        grad_hooks.append(param.register_hook(_make_grad_hook(wy_u, k_u, wy_v, k_v)))
    logger.info(
        "Installed THM-B3 SST AdamW double-sided gradient-hook guard (rank=%d) on %d LoRA matrices.",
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
    per_mode_norm: bool = False,
) -> tuple[datasets.Dataset | None, _KernelForgeSelfDistillCollator | None]:
    if not raw_rows:
        return None, None
    ordered_rows = order_rows_problem_grouped(raw_rows, micro_batch_size=micro_batch_size, seed=seed)
    if per_mode_norm:
        ordered_rows = normalize_confidence_per_mode([dict(r) for r in ordered_rows])
    pos_rows = [
        r for r in ordered_rows if float(r.get("sft_weight", 1.0)) > 0.0 and float(r.get("confidence", 0.0)) > 0.0
    ]
    norm_src = datasets.Dataset.from_list([{"confidence": float(r["confidence"])} for r in (pos_rows or ordered_rows)])
    norm = confidence_normalizer(norm_src, None, "confidence", confidence_power)
    collator = _KernelForgeSelfDistillCollator(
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
                "confidence": float(row.get("confidence", 1.0)),
                "opd_weight": float(row.get("opd_weight", 1.0)),
                "sft_weight": float(row.get("sft_weight", 1.0)),
                "pair_role": int(row.get("pair_role", 0)),
                "dpo_pair_id": str(row.get("dpo_pair_id", "")),
                "problem_id": str(row.get("problem_id", "")),
                "role": str(row.get("role", "")),
                "task_mode": str(row.get("task_mode", "mode_c")),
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
        logger.warning(
            "Filtered %d oversized/misaligned rows out of %d before SDPG training.", skipped, len(ordered_rows)
        )
    # Re-group after any skipped rows so micro-batch prefix alignment & [row_w, row_l] DPO pairs stay intact.
    grouped_encoded = order_rows_problem_grouped(kept_encoded, micro_batch_size=micro_batch_size, seed=seed)
    if not grouped_encoded:
        return None, collator
    if per_mode_norm:
        grouped_encoded = normalize_confidence_per_mode(grouped_encoded)
    # Recompute exact normalizer over surviving positive-SFT rows so active mean weight == 1.0.
    surviving_pos = [
        {"confidence": float(r["confidence"])}
        for r in grouped_encoded
        if float(r.get("sft_weight", 1.0)) > 0.0 and float(r.get("confidence", 0.0)) > 0.0
    ]
    dpo_pair_int_map: dict[str, int] = {}
    next_pair_int = 1
    ds_rows: list[dict[str, Any]] = []
    for r in grouped_encoded:
        pr = int(r.get("pair_role", 0))
        if pr in (1, -1):
            pkey = str(r.get("dpo_pair_id") or r.get("problem_id", "")).strip()
            if pkey not in dpo_pair_int_map:
                dpo_pair_int_map[pkey] = next_pair_int
                next_pair_int += 1
            pid_int = dpo_pair_int_map[pkey]
        else:
            pid_int = 0
        row_clean = {
            k: v for k, v in r.items() if k not in ("problem_id", "role", "task_mode", "turn", "id", "dpo_pair_id")
        }
        row_clean["dpo_pair_id"] = pid_int
        ds_rows.append(row_clean)
    surviving_ds = datasets.Dataset.from_list(ds_rows)
    if surviving_pos:
        collator.confidence_normalizer = confidence_normalizer(
            datasets.Dataset.from_list(surviving_pos), None, "confidence", confidence_power
        )
    else:
        collator.confidence_normalizer = confidence_normalizer(surviving_ds, None, "confidence", confidence_power)
    return surviving_ds, collator


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run KernelForge Prescriber-Coder vs Single-Agent SDPG bakeoff.")
    p.add_argument("--train_dataset", required=True, help="Disjoint train_op_dag_env.jsonl path.")
    p.add_argument(
        "--model_id", default="thinkingmachines/Inkling-2-Mini", help="HuggingFace model ID or local checkpoint path."
    )
    p.add_argument(
        "--model_revision",
        default="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
        help="Pinned HuggingFace model revision SHA.",
    )
    p.add_argument(
        "--target_arch",
        default="SM90",
        choices=["SM89", "SM90", "SM100"],
        help="Target CUDA architecture for KernelForge verification (default: SM90).",
    )
    p.add_argument(
        "--num_plans",
        type=int,
        required=True,
        choices=[0, 3],
        help="Number of Prescriber plans per problem (0 = Single-Agent, 3 = Prescriber-Coder).",
    )
    p.add_argument(
        "--coders_per_slot", type=int, default=None, help="Override coders/slot (default: 4 for k=0, 1 for k=3)."
    )
    p.add_argument(
        "--null_plan_coders",
        type=int,
        default=None,
        help="Turn-0 NULL_PLAN Coder slots when num_plans > 0 (default: 2 when num_plans==3 and coders_per_slot==1, else None).",
    )
    p.add_argument(
        "--plan_to_1shot",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Emit Plan-to-1Shot context-distilled NULL_PLAN twin rows for winning plan_j Coders (default: True when num_plans > 0).",
    )
    p.add_argument(
        "--isdpo_routing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable I-SDPO instance-level OPD routing (opd_weight=0.0 on fast zero-spill Turn-0 Coders; default: True).",
    )
    p.add_argument(
        "--sdpg_loss",
        default="jensen_shannon",
        choices=["jensen_shannon", "reverse_kl"],
        help="OPD distillation divergence (default: jensen_shannon with --sdpg_jsd_beta 0.5).",
    )
    p.add_argument(
        "--sdpg_jsd_beta", type=float, default=0.5, help="Generalized JSD beta when --sdpg_loss=jensen_shannon."
    )
    p.add_argument(
        "--dpo_margin_coef",
        type=float,
        default=0.25,
        help="Zero-extra-forward reference-anchored DPO margin coefficient (0 disables).",
    )
    p.add_argument("--dpo_beta", type=float, default=2.0, help="DPO margin temperature beta.")
    p.add_argument("--dpo_gamma", type=float, default=0.10, help="DPO target margin offset gamma.")
    p.add_argument(
        "--concise_dpo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pair concise passing zero-spill winners against same-problem truncated/verbose losers when no speedup/spill DPO pair exists (default: True).",
    )
    p.add_argument(
        "--concise_rc_bonus",
        type=float,
        default=1.20,
        help="Confidence multiplier bonus for zero-spill passing Coder rows with <=680 reasoning chars and natural EOS (default: 1.20).",
    )
    p.add_argument(
        "--replay_max_reasoning_chars",
        type=int,
        default=850,
        help=(
            "Strict maximum assistant reasoning_content character length admitted into VerifiedReplayBuffer "
            "(0 disables; default: 850 for Mode C; Mode A retains a 1400-char floor in VerifiedReplayBuffer "
            "including under --v7_refine_reward)."
        ),
    )
    p.add_argument(
        "--cold_start_jsonl",
        default=None,
        help="Optional verified SFT cold-start JSONL: runs warm-start epoch(s) before Round 0 and seeds VerifiedReplayBuffer.",
    )
    p.add_argument(
        "--cold_start_epochs",
        type=float,
        default=2.0,
        help="Warm-start epochs over --cold_start_jsonl (default: 2.0).",
    )
    p.add_argument(
        "--cold_start_lr_scale",
        type=float,
        default=1.0,
        help="LR multiplier on effective_lr for cold-start (default: 1.0).",
    )
    p.add_argument("--turn1_coders_per_parent", type=int, default=2, help="Turn-1 Coder rollouts per distinct parent.")
    p.add_argument(
        "--turn1_skip_fast_threshold",
        type=float,
        default=1.30,
        help="Skip Turn-1 refinement on problems already hitting corr_ok, 0 spills, and speedup_vs_compile >= threshold at Turn-0 (0.0 disables; default: 1.30).",
    )
    p.add_argument(
        "--baseline_cache_path",
        default=None,
        help="Optional persistent JSON file or directory caching torch.compile reference timings across rounds/runs (defaults to <output_dir>/baseline_cache.json).",
    )
    p.add_argument(
        "--verifier_compile_workers",
        type=int,
        default=4,
        help="Parallel CUDAZygotePool worker processes for Triton/AST/CPU compilation with strictly serialized GPU L2-flushed timing (default: 4).",
    )
    p.add_argument(
        "--num_rounds", type=int, default=2, help="Number of online rollout-and-update bakeoff rounds (default: 2)."
    )
    p.add_argument(
        "--problems_per_round", type=int, default=24, help="Training problems sampled per round (default: 24)."
    )
    p.add_argument("--steps_per_round", type=int, default=24, help="Maximum optimizer steps per round (default: 24).")
    p.add_argument(
        "--max_epochs_per_round",
        type=float,
        default=2.0,
        help="Dynamically cap each round's max_steps to at most this many epochs over the surviving training pool (default: 2.0).",
    )
    p.add_argument(
        "--train_micro_batch_size",
        type=int,
        default=2,
        help="Per-device micro-batch size (>=2 activates shared-prefix KV cache).",
    )
    p.add_argument(
        "--grad_accum_steps",
        type=int,
        default=8,
        help="Gradient accumulation steps per optimizer update (default: 8).",
    )
    p.add_argument(
        "--optimizer",
        default="muon",
        choices=["muon", "adamw"],
        help="Optimizer for LoRA updates (default: Streaming Muon).",
    )
    p.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Peak learning rate (default: auto-resolved to 4e-4 for muon, 8e-5 for adamw).",
    )
    p.add_argument(
        "--down_proj_lr_mult",
        type=float,
        default=1.0,
        help="LR multiplier for *_message_gate.down_proj LoRA params (0.0 freezes them; enforces Looped-Core Stability Law).",
    )
    p.add_argument(
        "--loop_gate_lr_mult",
        type=float,
        default=1.0,
        help="LR multiplier for forget_gate_proj / message_gate_proj / o_proj.gate_proj LoRA params (e.g. 0.25).",
    )
    p.add_argument(
        "--save_adapter_fp32",
        action="store_true",
        default=False,
        help=(
            "Save final/round PEFT LoRA adapter_model.safetensors in float32 (default: False for backward compat), "
            "eliminating sub-ULP BF16 RTN quantization noise when souping small LoRA deltas."
        ),
    )
    p.add_argument("--lora_r", type=int, default=16, help="LoRA rank r (default: 16).")
    p.add_argument("--lora_alpha", type=int, default=32, help="LoRA scaling alpha (default: 32).")
    p.add_argument(
        "--inkling_lora_scope",
        default="attention",
        choices=("attention", "looped_core"),
        help="Inkling-2 LoRA target module scope: 'attention' (default, V7 R7 compatible) or 'looped_core' (+o_proj.gate_proj, MessageGates, sconv.weight_proj).",
    )
    p.add_argument(
        "--max_length", type=int, default=8192, help="Maximum training sequence length in tokens (default: 8192)."
    )
    p.add_argument(
        "--sdpg_beta_base", type=float, default=1.0, help="Base SDPG distillation loss weight beta (default: 1.0)."
    )
    p.add_argument(
        "--reference_kl_coef", type=float, default=0.02, help="Frozen base-model KL anchor coefficient (0 disables)."
    )
    p.add_argument(
        "--confidence_power",
        type=float,
        default=1.0,
        help="Confidence exponent (1.0 preserves exact 4:1 Coder:Prescriber ratio).",
    )
    p.add_argument(
        "--energy_is_keep_frac",
        type=float,
        default=1.0,
        help="Role-stratified Energy-IS subsample fraction (1.0 disables; default: 1.0).",
    )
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
    p.add_argument(
        "--fast_decode",
        default="triton_gather_mm",
        choices=list(FAST_DECODE_MODES),
        help="Fast Inkling-2 MoE decode backend (default: triton_gather_mm).",
    )
    p.add_argument("--temperature", type=float, default=0.7, help="Rollout sampling temperature (default: 0.7).")
    p.add_argument("--top_p", type=float, default=0.95, help="Rollout nucleus sampling top-p (default: 0.95).")
    p.add_argument("--prescriber_effort", default=None, help="Optional reasoning effort override for Prescriber role.")
    p.add_argument("--coder_effort", default=None, help="Optional reasoning effort override for Coder role.")
    p.add_argument(
        "--max_tokens_override",
        type=int,
        default=None,
        help="Optional global max_new_tokens override for all rollout roles.",
    )
    p.add_argument(
        "--prescriber_max_tokens",
        type=int,
        default=None,
        help="Optional max_new_tokens override for Prescriber rollouts.",
    )
    p.add_argument(
        "--coder_max_tokens", type=int, default=None, help="Optional max_new_tokens override for Coder rollouts."
    )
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
    p.add_argument(
        "--prescriber_think_cap",
        type=int,
        default=256,
        help="Thinking token cap for Prescriber rollouts when --training_think_cap is set (default: 256).",
    )
    p.add_argument(
        "--prescriber_code_cap",
        type=int,
        default=896,
        help="Content token cap for Prescriber rollouts when --training_think_cap is set (default: 896).",
    )
    p.add_argument(
        "--coder_think_cap",
        type=int,
        default=192,
        help="Thinking token cap for Coder rollouts when --training_think_cap is set (default: 192).",
    )
    p.add_argument(
        "--coder_code_cap",
        type=int,
        default=1728,
        help="Content token cap for Coder rollouts when --training_think_cap is set (default: 1728).",
    )
    p.add_argument(
        "--compile_decode", default=None, help="Optional transformers CompileConfig mode for StaticCache decode."
    )
    p.add_argument(
        "--compile_buckets",
        default=None,
        help="Optional comma-separated fixed batch-size buckets for --compile_decode (e.g. '32' for 1 compile graph total).",
    )
    p.add_argument(
        "--max_cache_len", type=int, default=7168, help="StaticCache max_cache_len when --compile_decode is active."
    )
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
    p.add_argument(
        "--sst_protect_rank", type=int, default=0, help="Rank k for THM-B3 SST null-subspace guard (0 = off)."
    )
    p.add_argument(
        "--sst_num_prompts",
        type=int,
        default=512,
        help="Maximum calibration prompts from --sst_calib_jsonl for THM-B3 SST.",
    )
    p.add_argument(
        "--whitecircle_config",
        default="examples/grpo/environmental/inkling2/inkling2-mini-kernelforge-whitecircle.yaml",
        help="Environmental GRPO YAML holding White Circle policy IDs (empty to disable).",
    )
    p.add_argument(
        "--whitecircle_penalty_weight",
        type=float,
        default=0.5,
        help="Penalty weight subtracted for White Circle flagged rollouts (default: 0.5).",
    )
    p.add_argument(
        "--no_whitecircle_filter", action="store_true", help="Score White Circle without filtering flagged rows."
    )
    p.add_argument(
        "--resume_adapter_path",
        default=None,
        help="Optional existing PEFT LoRA adapter directory to resume training from (is_trainable=True).",
    )
    p.add_argument(
        "--merge_resume_adapter",
        action="store_true",
        default=False,
        help=(
            "When resuming via --resume_adapter_path, merge the resumed PEFT adapter into the base weights "
            "(making it the frozen base & KL anchor) and attach a fresh trainable LoRA matching --inkling_lora_scope."
        ),
    )
    p.add_argument(
        "--resume_replay_jsonl",
        default=None,
        help="Optional comma-separated JSONL path(s) to seed VerifiedReplayBuffer when resuming.",
    )
    p.add_argument(
        "--round_offset",
        type=int,
        default=0,
        help="Starting round index offset for logs/checkpoints when resuming (e.g. 1 after Round 0).",
    )
    p.add_argument(
        "--problem_offset",
        type=int,
        default=0,
        help="Starting problem offset into --train_dataset when resuming (e.g. 24 after Round 0).",
    )
    p.add_argument(
        "--adaptive_family_sampling",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sample each round's problems proportionally to difficulty-adaptive per-family weights (default: True).",
    )
    p.add_argument(
        "--initial_family_pass_rates",
        default=None,
        help="Optional JSON string mapping family -> initial pass_rate (or {pass_rate, fast12_rate}) for curriculum seeding on resume.",
    )
    p.add_argument(
        "--v7_refine_reward",
        action="store_true",
        default=False,
        help="Enable V7.0-MVP v2.1 copy-proof/noise-proof R_refine reward, sign-safe complexity m_eff, per-mode norm, and (mode, role) Energy-IS (forces fixed-char --concise_dpo OFF).",
    )
    p.add_argument(
        "--mode_a_seed_jsonl",
        default=None,
        help="Optional harvested Mode A (Seed-to-Speed) seed bank JSONL for V7.0-MVP mixed Mode A + Mode C training.",
    )
    p.add_argument(
        "--save-rollouts-jsonl",
        "--save_rollouts_jsonl",
        dest="save_rollouts_jsonl",
        default=None,
        help="Path to JSONL file for atomic per-round persistence of verified online rollouts (defaults to <output_dir>/online_rollouts.jsonl).",
    )
    p.add_argument(
        "--mode_a_ratio",
        type=float,
        default=0.65,
        help="Fraction of each round's problems sampled from --mode_a_seed_jsonl (default: 0.65; remainder is Mode C cold replay).",
    )
    p.add_argument(
        "--mode_a_coders_per_seed",
        type=int,
        default=4,
        help="Number of Mode A candidate refinements sampled per seed per round (default: 4).",
    )
    p.add_argument(
        "--constant_token_norm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use constant-denominator pooled token norm on SFT/OPD/Ref-KL eliminating KILL-E1 own-length tilt (default: True when --v7_refine_reward, else False).",
    )
    p.add_argument(
        "--constant_token_scale",
        type=float,
        default=0.0,
        help="Fixed KILL-E1 constant token denominator (0.0 auto-derives train_micro_batch_size * target_response_tokens when --constant_token_norm is active; >0 overrides explicitly).",
    )
    p.add_argument(
        "--length_reg_mode",
        default="m_eff",
        choices=["m_eff", "thm_e9_lp", "none"],
        help="Length regularization mode under V7.0-MVP: m_eff (sign-safe complexity ratio), thm_e9_lp (exact solve-rate-adaptive LOO LP), or none.",
    )
    p.add_argument("--thm_e9_beta", type=float, default=0.02, help="THM-E9 Theorem LP length-penalty scale beta.")
    p.add_argument(
        "--thm_e9_l0",
        type=float,
        default=0.0,
        help="THM-E9 Theorem LP baseline length weight l0 (0 = zero penalty when p_{-g}=0).",
    )
    p.add_argument(
        "--thm_e9_l1", type=float, default=1.0, help="THM-E9 Theorem LP solve-rate-coupled length weight l1."
    )
    p.add_argument(
        "--print_step0_debug",
        action="store_true",
        default=False,
        help="Print decoded Step-0 input_ids, labels!=-100 preview, advantages, sdpg_gate, and per-(mode, role) loss weights (AGENTS.md §5).",
    )
    p.add_argument(
        "--sigreg_coef",
        "--sigreg-coef",
        dest="sigreg_coef",
        type=float,
        default=0.0,
        help="Optional RMS-SIGReg manifold regularization coefficient (default: 0.0 = disabled).",
    )
    p.add_argument(
        "--sigreg_num_slices",
        "--sigreg-num-slices",
        dest="sigreg_num_slices",
        type=int,
        default=64,
        help="Number of random projections for RMS-SIGReg when --sigreg_coef > 0 (default: 64).",
    )
    p.add_argument(
        "--pion_ortho",
        "--pion-ortho",
        dest="pion_ortho",
        action="store_true",
        default=False,
        help="Optional High-Pass PION gradient spectral pre-filter on self_attn LoRA params (default: False).",
    )
    p.add_argument(
        "--pion_drop_bottom_frac",
        "--pion-drop-bottom-frac",
        dest="pion_drop_bottom_frac",
        type=float,
        default=0.35,
        help="Fraction of bottom singular gradient modes damped when --pion_ortho is set (default: 0.35).",
    )
    p.add_argument("--seed", type=int, default=100, help="Random seed for training and sampling (default: 100).")
    p.add_argument("--output_dir", required=True, help="Output directory for checkpoints, logs, and artifacts.")
    args = p.parse_args(argv)
    eff_cps = int(args.coders_per_slot) if args.coders_per_slot is not None else (4 if args.num_plans == 0 else 1)
    if args.null_plan_coders is None and args.num_plans == 3 and eff_cps == 1:
        args.null_plan_coders = 2
    if args.plan_to_1shot is None:
        args.plan_to_1shot = bool(args.num_plans > 0)
    if args.constant_token_norm is None:
        args.constant_token_norm = bool(args.v7_refine_reward or float(args.constant_token_scale) > 0.0)
    if args.v7_refine_reward:
        # Locked v2.1 §3.2: fixed-char concise DPO & concise_rc_bonus MUST be OFF when v7 complexity m_eff is active.
        # Note: VerifiedReplayBuffer preserves the 1400-char reasoning floor (MODE_A_REPLAY_MIN_REASONING_CHARS)
        # for task_mode == "mode_a" while Mode C respects --replay_max_reasoning_chars (default: 850).
        args.concise_dpo = False
        args.concise_rc_bonus = 1.0
    return args


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    coders_per_slot = (
        int(args.coders_per_slot) if args.coders_per_slot is not None else (4 if args.num_plans == 0 else 1)
    )
    train_rows = load_jsonl_rows(args.train_dataset)
    if not train_rows:
        raise SystemExit(f"Empty training dataset: {args.train_dataset}")

    validate_resume_lora_scope(args.resume_adapter_path, args.inkling_lora_scope, args.merge_resume_adapter)

    model, tokenizer = load_local_hf_model_and_tokenizer(
        args.model_id, revision=args.model_revision, fast_decode=args.fast_decode
    )
    if args.resume_adapter_path and args.merge_resume_adapter:
        logger.info(
            "Expanding PEFT adapter from %s into superset %r LoRA (zero-loss copy; W_base kept unmodified for true Base KL/DPO/SST anchor)",
            args.resume_adapter_path,
            args.inkling_lora_scope,
        )
        model = expand_peft_adapter_to_scope(
            model,
            args.resume_adapter_path,
            target_regex=resolve_inkling_lora_target_regex(args.inkling_lora_scope),
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
        )
    elif args.resume_adapter_path:
        logger.info("Resuming trainable PEFT adapter from %s", args.resume_adapter_path)
        model = PeftModel.from_pretrained(model, args.resume_adapter_path, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules=resolve_inkling_lora_target_regex(args.inkling_lora_scope),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    eff_bs_sched = max(1, int(args.train_micro_batch_size)) * max(1, int(args.grad_accum_steps))
    if args.max_epochs_per_round is not None:
        # Include replay + DPO pairs (~6 rows/problem) so cosine LR never decays to 0 before final round.
        est_rows_per_round = max(eff_bs_sched, int(args.problems_per_round) * 6)
        est_steps_per_round = max(
            1, int(math.ceil(float(args.max_epochs_per_round) * float(est_rows_per_round) / float(eff_bs_sched)))
        )
        eff_steps_per_round = min(int(args.steps_per_round), est_steps_per_round)
    else:
        eff_steps_per_round = int(args.steps_per_round)
    total_steps = max(4, int(args.num_rounds) * eff_steps_per_round)
    effective_lr = resolve_learning_rate(args.optimizer, args.learning_rate)
    logger.info(
        "Resolved optimizer=%s learning_rate=%.6g total_steps=%d (est_steps_per_round=%d)",
        args.optimizer,
        effective_lr,
        total_steps,
        eff_steps_per_round,
    )

    sst_calib_path = args.sst_calib_jsonl or args.sst_general_jsonl
    if args.sst_general_jsonl and not args.sst_calib_jsonl:
        logger.warning(
            "--sst_general_jsonl is deprecated; use --sst_calib_jsonl with a disjoint public/train calibration JSONL."
        )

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
                project_weights=not bool(args.resume_adapter_path),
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

    sigreg_pion_handle: Any = None
    if float(getattr(args, "sigreg_coef", 0.0)) > 0.0 or bool(getattr(args, "pion_ortho", False)):
        import sys as _sys  # noqa: PLC0415

        from scripts.environments.preparation.rlvr_sigreg_pion_hooks import (  # noqa: PLC0415
            install_bakeoff_sigreg_pion_hooks,
        )

        sigreg_pion_handle = install_bakeoff_sigreg_pion_hooks(
            _sys.modules[__name__],
            arm_name="sigreg_pion",
            telemetry_dir=out_dir / "sigreg_pion_telemetry",
            sigreg_weight=float(args.sigreg_coef),
            sigreg_num_slices=int(args.sigreg_num_slices),
            enable_pion=bool(args.pion_ortho),
            pion_drop_bottom_frac=float(args.pion_drop_bottom_frac),
        )

    optimizer = build_bakeoff_optimizer(
        model,
        optimizer_name=args.optimizer,
        lr=effective_lr,
        weight_decay=0.01,
        use_spectral_polar=bool(sst_nulled_subspaces),
        nulled_subspaces=sst_nulled_subspaces,
        down_proj_lr_mult=args.down_proj_lr_mult,
        loop_gate_lr_mult=args.loop_gate_lr_mult,
    )
    scheduler = build_cosine_schedule_with_nonzero_warmup(
        optimizer,
        num_training_steps=max(1, total_steps),
        num_warmup_steps=max(1, total_steps // 10),
        warmup_init_factor=0.25,
    )

    eff_baseline_cache_path = args.baseline_cache_path or str(out_dir / "baseline_cache.json")
    eff_verifier_workers = max(1, int(args.verifier_compile_workers))
    env = KernelForgeEnvironment(
        target_arch=args.target_arch,
        l2_flush_mb=160,
        num_workers=eff_verifier_workers,
        verifier_compile_workers=eff_verifier_workers,
        standby_workers=1,
        baseline_cache_path=eff_baseline_cache_path,
    )
    collector_kwargs: dict[str, Any] = {
        "num_plans": args.num_plans,
        "coders_per_slot": coders_per_slot,
        "include_null_plan": True,
        "enable_turn1": True,
        "turn1_branches": 2,
        "prescriber_loss_weight": PRESCRIBER_LOSS_WEIGHT,
        "coder_loss_weight": CODER_LOSS_WEIGHT,
    }
    collector_params = inspect.signature(PrescriberCoderCollector.__init__).parameters
    if "turn1_coders_per_parent" in collector_params:
        collector_kwargs["turn1_coders_per_parent"] = max(1, int(args.turn1_coders_per_parent))
    if "turn1_skip_fast_threshold" in collector_params:
        collector_kwargs["turn1_skip_fast_threshold"] = max(0.0, float(args.turn1_skip_fast_threshold))
    if "null_plan_coders" in collector_params and args.null_plan_coders is not None:
        collector_kwargs["null_plan_coders"] = max(1, int(args.null_plan_coders))
    collector = PrescriberCoderCollector(env, **collector_kwargs)

    eff_prescriber_max_tokens, eff_coder_max_tokens = _resolve_effective_role_max_tokens(args)
    eff_target_response_tokens = int(
        args.max_tokens_override or eff_coder_max_tokens or CODER_GENERATION_PARAMS["max_new_tokens"]
    )
    eff_constant_token_scale = resolve_constant_token_scale(
        bool(args.constant_token_norm),
        args.constant_token_scale,
        int(args.train_micro_batch_size),
        eff_target_response_tokens,
    )
    eff_constant_token_norm = bool(args.constant_token_norm or (eff_constant_token_scale is not None))
    if eff_constant_token_scale is not None:
        logger.info(
            "Enabled KILL-E1 fixed constant token denominator: constant_token_norm=%s constant_token_scale=%.1f "
            "(micro_bs=%d, target_tokens=%d).",
            eff_constant_token_norm,
            eff_constant_token_scale,
            int(args.train_micro_batch_size),
            eff_target_response_tokens,
        )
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
    replay_max_rc = (
        int(args.replay_max_reasoning_chars)
        if args.replay_max_reasoning_chars is not None and int(args.replay_max_reasoning_chars) > 0
        else None
    )
    replay_buffer = VerifiedReplayBuffer(max_reasoning_chars=replay_max_rc)
    mode_a_seed_rows: list[dict[str, Any]] = load_jsonl_rows(args.mode_a_seed_jsonl) if args.mode_a_seed_jsonl else []
    used_mode_a_seed_ids: set[str] = set()
    if mode_a_seed_rows:
        logger.info(
            "Loaded %d Mode A (Seed-to-Speed) seeds from %s (mode_a_ratio=%.2f, coders_per_seed=%d).",
            len(mode_a_seed_rows),
            args.mode_a_seed_jsonl,
            float(args.mode_a_ratio),
            int(args.mode_a_coders_per_seed),
        )
    family_stats: dict[str, dict[str, float]] = parse_initial_family_stats(args.initial_family_pass_rates)
    resumed_replay, used_problem_ids = seed_resume_replay_and_used_ids(
        replay_buffer,
        args.resume_replay_jsonl,
        adaptive_family_sampling=bool(args.adaptive_family_sampling),
    )
    if args.resume_replay_jsonl:
        logger.info(
            "Seeded VerifiedReplayBuffer from --resume_replay_jsonl: admitted=%d buffer_size=%d used_problem_ids=%d",
            resumed_replay,
            len(replay_buffer),
            len(used_problem_ids),
        )
    elif args.adaptive_family_sampling and int(args.problem_offset) > 0:
        logger.info(
            "Ignoring sequential --problem_offset=%d under --adaptive_family_sampling without --resume_replay_jsonl.",
            int(args.problem_offset),
        )
    cold_start_summary: dict[str, Any] | None = None
    ckpt_dir = out_dir / "checkpoint"

    try:
        # Optional V4 verified SFT cold-start warm-start epoch before Round 0 + replay seeding.
        if args.cold_start_jsonl:
            cold_rows = load_jsonl_rows(args.cold_start_jsonl)
            seeded_cnt = replay_buffer.add_many(cold_rows)
            cold_ds, cold_collator = _prepare_tokenized_train_dataset(
                cold_rows,
                tokenizer,
                model.config,
                getattr(model, "generation_config", None),
                max_length=args.max_length,
                confidence_power=args.confidence_power,
                micro_batch_size=max(1, int(args.train_micro_batch_size)),
                seed=args.seed - 1,
            )
            cold_steps = 0
            cold_runtime_s = 0.0
            if cold_ds is not None and len(cold_ds) > 0:
                tokenizer.padding_side = "right"
                if hasattr(model, "config"):
                    model.config.use_cache = False
                model.train()
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
                eff_bs = max(1, int(args.train_micro_batch_size)) * max(1, int(args.grad_accum_steps))
                cs_epochs = max(0.25, float(args.cold_start_epochs))
                cold_steps = max(1, int(math.ceil(cs_epochs * float(len(cold_ds)) / float(eff_bs))))
                cold_lr = float(args.cold_start_lr_scale) * effective_lr
                cold_opt = build_bakeoff_optimizer(
                    model,
                    optimizer_name=args.optimizer,
                    lr=cold_lr,
                    weight_decay=0.01,
                    use_spectral_polar=bool(sst_nulled_subspaces),
                    nulled_subspaces=sst_nulled_subspaces,
                    down_proj_lr_mult=args.down_proj_lr_mult,
                    loop_gate_lr_mult=args.loop_gate_lr_mult,
                )
                cold_sched = build_cosine_schedule_with_nonzero_warmup(
                    cold_opt,
                    num_training_steps=cold_steps,
                    num_warmup_steps=max(1, cold_steps // 5),
                    warmup_init_factor=0.25,
                )
                gc_every_n = int(args.gc_every_n_layers)
                use_gc = gc_every_n > 0
                cold_sft_cfg = SFTConfig(
                    output_dir=str(out_dir / "trainer_cold_start"),
                    max_steps=cold_steps,
                    per_device_train_batch_size=max(1, int(args.train_micro_batch_size)),
                    gradient_accumulation_steps=args.grad_accum_steps,
                    learning_rate=cold_lr,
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
                cold_p_cfg = ParallelismConfig(
                    ep_size=1,
                    tp_size=1,
                    cp_size=1,
                    pp_size=1,
                    expert_tp_size=1,
                    use_grouped_gemm=bool(args.use_grouped_gemm),
                    bf16_optimizer=False,
                )
                cold_trainer = _KernelForgeSelfDistillTrainer(
                    model=model,
                    args=cold_sft_cfg,
                    train_dataset=cold_ds,
                    processing_class=tokenizer,
                    peft_config=None,
                    data_collator=cold_collator,
                    callbacks=[_StepHistoryCallback(loss_history, -1)],
                    parallelism_config=cold_p_cfg,
                    moe_balancing="none",
                    sdpg_loss="reverse_kl",
                    sdpg_temperature=1.0,
                    sdpg_beta_base=0.0,
                    reference_kl_coef=float(args.reference_kl_coef),
                    reference_kl_loss="unnormalized_kl",
                    confidence_weight_opd=True,
                    opd_exclude_eos=True,
                    use_chunked_distillation_loss=True,
                    dpo_margin_coef=0.0,
                    optimizers=(cold_opt, cold_sched),
                    problem_grouped_sampling=True,
                    sampler_seed=args.seed - 1,
                    constant_token_norm=eff_constant_token_norm,
                    constant_token_scale=eff_constant_token_scale,
                )
                if use_gc and gc_every_n > 1:
                    with contextlib.suppress(RuntimeError):
                        apply_checkpointing_policy(model, gc_every_n)
                t_cs = time.perf_counter()
                gen.release_decode_caches()
                if args.print_step0_debug:
                    print(format_step0_debug_report(cold_ds, cold_rows, tokenizer))
                cold_trainer.train()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                cold_runtime_s = round(time.perf_counter() - t_cs, 3)
                cold_trainer.cleanup_ep()
                del cold_trainer, cold_opt, cold_sched
                if hasattr(model, "gradient_checkpointing_disable"):
                    with contextlib.suppress(Exception):
                        model.gradient_checkpointing_disable()
                if hasattr(model, "config"):
                    model.config.use_cache = True
                model.eval()
                tokenizer.padding_side = "left"
                cs_ckpt_dir = out_dir / "checkpoint_cold_start"
                save_peft_adapter_checkpoint(
                    model, tokenizer, cs_ckpt_dir, save_adapter_fp32=bool(args.save_adapter_fp32)
                )
                save_peft_adapter_checkpoint(
                    model, tokenizer, ckpt_dir, save_adapter_fp32=bool(args.save_adapter_fp32)
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            cold_delta_telemetry: dict[str, Any] | None = None
            if args.resume_adapter_path and (ckpt_dir / "adapter_model.safetensors").is_file():
                cold_delta_telemetry = compute_adapter_delta_telemetry(
                    args.resume_adapter_path,
                    ckpt_dir,
                    merged_resume_delta_only=bool(args.merge_resume_adapter),
                )
                logger.info(format_adapter_delta_telemetry(cold_delta_telemetry, stage="cold_start"))
            cold_start_summary = {
                "path": str(args.cold_start_jsonl),
                "loaded_rows": len(cold_rows),
                "encoded_rows": len(cold_ds) if cold_ds is not None else 0,
                "replay_seeded": seeded_cnt,
                "epochs": float(args.cold_start_epochs),
                "steps": cold_steps,
                "lr": float(args.cold_start_lr_scale) * effective_lr,
                "runtime_s": cold_runtime_s,
                "save_adapter_fp32": bool(args.save_adapter_fp32),
                "adapter_delta_vs_resume": cold_delta_telemetry,
            }
            logger.info("Completed V4 verified SFT cold-start warm-start: %s", json.dumps(cold_start_summary))
            if args.num_rounds == 0:
                (out_dir / "train_summary.json").write_text(
                    json.dumps(
                        {
                            "model_id": args.model_id,
                            "cold_start_jsonl": args.cold_start_jsonl,
                            "cold_start_summary": cold_start_summary,
                            "save_adapter_fp32": bool(args.save_adapter_fp32),
                            "adapter_delta_vs_resume": cold_delta_telemetry,
                            "num_rounds": 0,
                            "loss_history": loss_history,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

        for local_r_idx in range(args.num_rounds):
            r_idx = int(args.round_offset) + local_r_idx
            n_mode_a_target = (
                int(round(float(args.problems_per_round) * max(0.0, min(1.0, float(args.mode_a_ratio)))))
                if mode_a_seed_rows
                else 0
            )
            n_mode_c_target = max(0, int(args.problems_per_round) - n_mode_a_target)
            round_mode_a_seeds = (
                sample_mode_a_seeds(
                    mode_a_seed_rows,
                    count=n_mode_a_target,
                    used_seed_ids=used_mode_a_seed_ids,
                    seed=args.seed + r_idx * 1009,
                )
                if n_mode_a_target > 0
                else []
            )
            if n_mode_c_target == 0:
                probs_raw = []
                family_sampling_weights = {}
                sampled_family_counts = {}
            elif args.adaptive_family_sampling:
                round_train_rows, family_sampling_weights, sampled_family_counts = sample_adaptive_round_problems(
                    train_rows,
                    count=n_mode_c_target,
                    used_ids=used_problem_ids,
                    family_stats=family_stats,
                    seed=args.seed + r_idx * 997,
                )
                probs_raw = [
                    _row_to_problem_dict(row, args.target_arch, r_idx * args.problems_per_round + j)
                    for j, row in enumerate(round_train_rows)
                ]
            else:
                start_i = (int(args.problem_offset) + local_r_idx * max(1, n_mode_c_target)) % len(train_rows)
                probs_raw = [
                    _row_to_problem_dict(train_rows[(start_i + j) % len(train_rows)], args.target_arch, start_i + j)
                    for j in range(n_mode_c_target)
                ]
                family_sampling_weights = {}
                sampled_family_counts = {}
                for pr_row in probs_raw:
                    fam_k = _extract_problem_family(pr_row)
                    sampled_family_counts[fam_k] = sampled_family_counts.get(fam_k, 0) + 1
            gen.set_seed(args.seed + r_idx * 1000)
            gen.raw_history.clear()
            gen.reset_stats()
            tok_len_fn = lambda s: len(tokenizer.encode(s, add_special_tokens=False))  # noqa: E731
            wc_cfg = str(args.whitecircle_config or "").strip()
            live_wc_enabled = bool(
                wc_cfg and Path(wc_cfg).is_file() and (os.environ.get(API_KEY_VARIABLE) or "").strip()
            )
            wc_turn0_cache: dict[str, dict[str, Any]] = {}
            collector.turn0_whitecircle_scorer = (
                make_turn0_whitecircle_scorer(wc_cfg, gen.raw_history, cache=wc_turn0_cache)
                if live_wc_enabled
                else None
            )
            rollout_ctx = merged_lora_for_rollout(model) if args.compile_decode else contextlib.nullcontext()
            try:
                with rollout_ctx:
                    mode_a_batches = (
                        collect_mode_a_batches(
                            env,
                            round_mode_a_seeds,
                            gen,
                            coders_per_seed=int(args.mode_a_coders_per_seed),
                            use_v7_reward=bool(args.v7_refine_reward),
                            raw_history=gen.raw_history,
                            token_len_fn=tok_len_fn,
                            length_reg_mode=str(args.length_reg_mode),
                            thm_e9_beta=float(args.thm_e9_beta),
                            thm_e9_l0=float(args.thm_e9_l0),
                            thm_e9_l1=float(args.thm_e9_l1),
                        )
                        if round_mode_a_seeds
                        else []
                    )
                    mode_c_batches = (
                        collect_round_batches(collector, probs_raw, gen, chunk_size=max(1, len(probs_raw)))
                        if probs_raw
                        else []
                    )
            finally:
                collector.turn0_whitecircle_scorer = None
            batches = mode_a_batches + mode_c_batches
            update_family_stats_ema(family_stats, mode_c_batches)
            round_tok_eff = gen.get_generation_summary()
            wc_scores: dict[str, dict[str, Any]] | None = None
            if live_wc_enabled:
                logger.info("Scoring round %d rollouts against live White Circle (%s)...", r_idx, wc_cfg)
                wc_scores = score_batches_with_whitecircle(
                    batches,
                    gen.raw_history,
                    wc_cfg,
                    precomputed_scores=wc_turn0_cache,
                )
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
                plan_to_1shot=bool(args.plan_to_1shot),
                isdpo_routing=bool(args.isdpo_routing),
                enable_dpo_pairs=float(args.dpo_margin_coef) > 0.0,
                concise_dpo=bool(args.concise_dpo),
                concise_rc_bonus=float(args.concise_rc_bonus),
                v7_refine_reward=bool(args.v7_refine_reward),
                token_len_fn=tok_len_fn,
                length_reg_mode=str(args.length_reg_mode),
                thm_e9_beta=float(args.thm_e9_beta),
                thm_e9_l0=float(args.thm_e9_l0),
                thm_e9_l1=float(args.thm_e9_l1),
            )
            all_trajectories.extend(round_trajs)
            candidate_rows, replay_rows, energy_is_stats, replay_stats = assemble_round_training_rows(
                round_rows,
                replay_buffer,
                energy_is_keep_frac=args.energy_is_keep_frac,
                max_replay_fraction=0.30,
                seed=args.seed + r_idx,
                stratify_by_mode=bool(args.v7_refine_reward or mode_a_batches),
            )
            r_stats["mode_a_seeds_sampled"] = len(round_mode_a_seeds)
            r_stats["mode_c_problems_sampled"] = len(probs_raw)
            r_stats["replay"] = replay_stats
            r_stats["energy_is"] = energy_is_stats
            r_stats["family_sampling_weights"] = family_sampling_weights
            r_stats["sampled_family_counts"] = sampled_family_counts
            r_stats["family_ema_stats"] = {
                fam: {"pass_rate": round(st["pass_rate"], 4), "fast12_rate": round(st["fast12_rate"], 4)}
                for fam, st in sorted(family_stats.items())
            }

            # Flush rollout telemetry & trajectories immediately BEFORE dataset encoding / trainer.train().
            rollout_summary_path = flush_pretrain_rollout_telemetry(
                out_dir,
                r_idx,
                round_rows=round_rows,
                all_trajectories=all_trajectories,
                r_stats=r_stats,
                round_tok_eff=round_tok_eff,
                save_rollouts_jsonl=args.save_rollouts_jsonl,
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
                per_mode_norm=bool(args.v7_refine_reward),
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
                save_rollouts_jsonl=args.save_rollouts_jsonl,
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
                # Explicitly tear down StaticCache / decode caches + gc + CUDA empty_cache before SDPG backward (v2.1 #18).
                released_caches = gen.release_decode_caches()
                logger.info(
                    "Round %d pre-SDPG decode cache teardown released %d cache object(s).",
                    r_idx,
                    released_caches,
                )
                if args.print_step0_debug and local_r_idx == 0:
                    step0_report = format_step0_debug_report(train_ds, candidate_rows, tokenizer)
                    logger.info("\n%s", step0_report)
                    print(step0_report)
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
                sdpg_extra_kwargs: dict[str, Any] = {}
                if args.sdpg_loss == "jensen_shannon":
                    sdpg_extra_kwargs["sdpg_jsd_beta"] = float(args.sdpg_jsd_beta)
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
                    sdpg_loss=args.sdpg_loss,
                    sdpg_temperature=1.0,
                    sdpg_beta_base=args.sdpg_beta_base,
                    sdpg_beta_warmup_steps=max(0, round_max_steps // 4) if r_idx == 0 else 0,
                    sdpg_beta_decay_steps=max(0, round_max_steps // 3) if local_r_idx == args.num_rounds - 1 else 0,
                    reference_kl_coef=float(args.reference_kl_coef),
                    reference_kl_loss="unnormalized_kl",
                    confidence_weight_opd=True,
                    opd_exclude_eos=True,
                    use_chunked_distillation_loss=True,
                    dpo_margin_coef=float(args.dpo_margin_coef),
                    dpo_beta=float(args.dpo_beta),
                    dpo_gamma=float(args.dpo_gamma),
                    optimizers=(optimizer, scheduler),
                    problem_grouped_sampling=True,
                    sampler_seed=args.seed + r_idx,
                    constant_token_norm=eff_constant_token_norm,
                    constant_token_scale=eff_constant_token_scale,
                    use_compensated_opd=True,
                    **sdpg_extra_kwargs,
                )
                if use_gc and gc_every_n > 1:
                    try:
                        n_ckpt = apply_checkpointing_policy(model, gc_every_n)
                        logger.info(
                            "Applied gradient checkpointing every %d layers (%d layers checkpointed).",
                            gc_every_n,
                            n_ckpt,
                        )
                    except RuntimeError as exc:
                        logger.warning(
                            "Could not apply gc_every_n_layers=%d (%s); keeping default GC.", gc_every_n, exc
                        )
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
                    steps_done = max(
                        1, int(getattr(getattr(trainer, "state", None), "global_step", 0) or round_max_steps)
                    )
                train_s_per_step = round(train_runtime_s / max(1, steps_done), 3)
                trainer.cleanup_ep()
                del trainer
                if hasattr(model, "gradient_checkpointing_disable"):
                    with contextlib.suppress(Exception):
                        model.gradient_checkpointing_disable()
                if hasattr(model, "config"):
                    model.config.use_cache = True
                model.eval()
                tokenizer.padding_side = "left"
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
            save_peft_adapter_checkpoint(model, tokenizer, ckpt_dir, save_adapter_fp32=bool(args.save_adapter_fp32))
            round_ckpt_dir = out_dir / f"checkpoint_r{r_idx}"
            save_peft_adapter_checkpoint(
                model, tokenizer, round_ckpt_dir, save_adapter_fp32=bool(args.save_adapter_fp32)
            )
            round_delta_telemetry: dict[str, Any] | None = None
            if args.resume_adapter_path and (ckpt_dir / "adapter_model.safetensors").is_file():
                round_delta_telemetry = compute_adapter_delta_telemetry(
                    args.resume_adapter_path,
                    ckpt_dir,
                    merged_resume_delta_only=bool(args.merge_resume_adapter),
                )
                r_stats["adapter_delta_vs_resume"] = round_delta_telemetry
                logger.info(format_adapter_delta_telemetry(round_delta_telemetry, stage=f"round_{r_idx}"))
            (out_dir / "all_train_trajectories.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in all_trajectories)
                + ("\n" if all_trajectories else ""),
                encoding="utf-8",
            )
            summary_payload = {
                "model_id": args.model_id,
                "model_revision": args.model_revision,
                "target_arch": args.target_arch,
                "num_plans": args.num_plans,
                "coders_per_slot": coders_per_slot,
                "null_plan_coders": args.null_plan_coders,
                "plan_to_1shot": bool(args.plan_to_1shot),
                "isdpo_routing": bool(args.isdpo_routing),
                "sdpg_loss": args.sdpg_loss,
                "sdpg_jsd_beta": float(args.sdpg_jsd_beta),
                "dpo_margin_coef": float(args.dpo_margin_coef),
                "dpo_beta": float(args.dpo_beta),
                "dpo_gamma": float(args.dpo_gamma),
                "concise_dpo": bool(args.concise_dpo),
                "concise_rc_bonus": float(args.concise_rc_bonus),
                "v7_refine_reward": bool(args.v7_refine_reward),
                "constant_token_norm": bool(eff_constant_token_norm),
                "constant_token_scale": eff_constant_token_scale,
                "length_reg_mode": str(args.length_reg_mode),
                "thm_e9_beta": float(args.thm_e9_beta),
                "thm_e9_l0": float(args.thm_e9_l0),
                "thm_e9_l1": float(args.thm_e9_l1),
                "mode_a_seed_jsonl": args.mode_a_seed_jsonl,
                "mode_a_ratio": float(args.mode_a_ratio),
                "mode_a_coders_per_seed": int(args.mode_a_coders_per_seed),
                "print_step0_debug": bool(args.print_step0_debug),
                "replay_max_reasoning_chars": int(args.replay_max_reasoning_chars),
                "cold_start_jsonl": args.cold_start_jsonl,
                "cold_start_summary": cold_start_summary,
                "turn1_coders_per_parent": args.turn1_coders_per_parent,
                "turn1_skip_fast_threshold": float(args.turn1_skip_fast_threshold),
                "baseline_cache_path": eff_baseline_cache_path,
                "verifier_compile_workers": eff_verifier_workers,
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
                "inkling_lora_scope": args.inkling_lora_scope,
                "merge_resume_adapter": bool(args.merge_resume_adapter),
                "save_adapter_fp32": bool(args.save_adapter_fp32),
                "down_proj_lr_mult": float(args.down_proj_lr_mult),
                "loop_gate_lr_mult": float(args.loop_gate_lr_mult),
                "adapter_delta_vs_resume": round_delta_telemetry,
                "sst_protect_rank": args.sst_protect_rank,
                "sst_num_prompts": args.sst_num_prompts,
                "adaptive_family_sampling": bool(args.adaptive_family_sampling),
                "initial_family_pass_rates": args.initial_family_pass_rates,
                "round_summaries": round_summaries,
                "loss_history": loss_history,
            }
            (out_dir / "train_summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        logger.info("Saved checkpoint to %s and summary to %s", ckpt_dir, out_dir / "train_summary.json")
    finally:
        if sigreg_pion_handle is not None:
            sigreg_pion_handle.uninstall()
        for h in sst_hooks:
            h.remove()
        env.close()


if __name__ == "__main__":
    main()
