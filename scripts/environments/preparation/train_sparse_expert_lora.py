# Copyright 2026 Halo Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reproducible sparse MoE Expert-LoRA trainer (concise SFT + DPO + K-FAC + BF16 RTN STE).

Reproduces 48-expert (``Iter 2c C1``) and 72-expert (``Wave 5.1``) ``TargetedExpertLoRA``
checkpoints with R3 routing replay and SHA-256 zero-drift guards on untouched experts.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from halo.environments.tasks.kernelforge.sparse_expert_lora import (
    SparseExpertLoRAConfig,
    TargetedExpertLoRA,
    build_kfac_nullspace_projector,
    export_sparse_expert_lora_checkpoint,
    fold_sparse_expert_lora_into_model,
    parse_target_experts_spec,
    resolve_moe_backbone,
    snapshot_non_target_expert_hashes,
    tensor_sha256,
    verify_non_target_expert_hashes,
)
from halo.kernels.distillation_divergences import (
    fused_forward_kl_vocab_sum,
    fused_generalized_jsd_vocab_sum,
    fused_reverse_kl_vocab_sum,
)
from halo.kernels.logprobs import logit_chunk_rows, selective_logprobs

logger = logging.getLogger(__name__)

DEFAULT_ONLINE_ROLLOUTS_FILENAME = "online_rollouts.jsonl"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def resolve_rollouts_jsonl_path(
    output_dir: str | Path,
    save_rollouts_jsonl: str | Path | None = None,
) -> Path:
    """Resolve the online rollout persistence JSONL path (defaults to ``<output_dir>/online_rollouts.jsonl``)."""
    if save_rollouts_jsonl is not None and str(save_rollouts_jsonl).strip():
        return Path(save_rollouts_jsonl)
    return Path(output_dir) / DEFAULT_ONLINE_ROLLOUTS_FILENAME


def normalize_verified_rollout_record(
    rollout: Mapping[str, Any],
    *,
    step: int,
) -> dict[str, Any]:
    """Normalize a verified online rollout dict into the mandatory persistent JSONL record schema."""
    rec = dict(rollout)
    prompt_id = str(rec.get("prompt_id") or rec.get("problem_id") or rec.get("target_id") or rec.get("id") or "")
    code = str(rec.get("code") or rec.get("candidate_code") or rec.get("extracted_code") or "")
    raw_correct = rec.get(
        "correctness",
        rec.get(
            "correctness_passed",
            rec.get("passed_parity", rec.get("passed", False)),
        ),
    )
    raw_spills = rec.get("spills", rec.get("n_spills", 0))
    raw_speedup = rec.get("speedup", rec.get("speedup_vs_compile", 0.0))
    raw_reward = rec.get("reward", 0.0)
    raw_step = rec.get("step", step)

    rec["prompt_id"] = prompt_id
    rec["code"] = code
    rec["correctness"] = bool(raw_correct)
    rec["spills"] = int(raw_spills or 0)
    rec["speedup"] = float(raw_speedup or 0.0)
    rec["reward"] = float(raw_reward or 0.0)
    rec["step"] = int(step if raw_step is None else raw_step)
    return rec


class OnlineRolloutPersistenceWriter:
    """Atomic per-step JSONL writer ensuring zero verified online RLVR rollouts are lost across steps."""

    def __init__(
        self,
        output_dir: str | Path,
        save_rollouts_jsonl: str | Path | None = None,
    ) -> None:
        self.path: Path = resolve_rollouts_jsonl_path(output_dir, save_rollouts_jsonl)
        self.total_persisted: int = 0
        self.steps_persisted: int = 0

    def append_step_rollouts(
        self,
        step: int,
        rollouts: Sequence[Mapping[str, Any]],
    ) -> int:
        """Atomically append all verified rollouts for ``step`` via temp-file + fsync + ``os.replace``."""
        if not rollouts:
            return 0
        normalized = [normalize_verified_rollout_record(r, step=step) for r in rollouts]
        new_payload = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in normalized).encode("utf-8")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing = self.path.read_bytes() if self.path.is_file() else b""
        if existing and not existing.endswith(b"\n"):
            existing += b"\n"

        tmp_path = self.path.with_name(f".{self.path.name}.tmp.{os.getpid()}.{int(step)}")
        try:
            with tmp_path.open("wb") as fh:
                fh.write(existing)
                fh.write(new_payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        self.total_persisted += len(normalized)
        self.steps_persisted += 1
        return len(normalized)


def compute_target_logprobs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    use_chunked: bool = True,
) -> torch.Tensor:
    """Compute exact fp32 next-token target log-probs via chunked ``selective_logprobs`` (with eager fallback).

    Eliminates materializing a full ``[T, V]`` fp32 ``log_softmax`` plane (e.g. ``V = 200,058``) for backward.
    Accepts ``[T, V]`` + ``[T]`` or ``[B, T, V]`` + ``[B, T]``.
    """
    squeeze_batch = logits.dim() == 2
    logits_3d = logits.unsqueeze(0) if squeeze_batch else logits
    targets_2d = targets.unsqueeze(0) if squeeze_batch else targets
    if use_chunked:
        try:
            lp = selective_logprobs(logits_3d, targets_2d)
            return lp.squeeze(0) if squeeze_batch else lp
        except Exception as exc:
            logger.warning(
                "Chunked selective_logprobs failed (%s: %s); falling back to eager log_softmax.",
                type(exc).__name__,
                exc,
            )
    lp_eager = F.log_softmax(logits_3d.float(), dim=-1).gather(-1, targets_2d.unsqueeze(-1)).squeeze(-1)
    return lp_eager.squeeze(0) if squeeze_batch else lp_eager


@torch.no_grad()
def compute_target_logprobs_and_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    use_chunked: bool = True,
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact fp32 target log-probs and token Shannon entropy in row chunks without a full ``[T, V]`` fp32 copy."""
    if logits.dim() != 2 or targets.dim() != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError(
            f"Expected 2D logits [T, V] and 1D targets [T], got logits={tuple(logits.shape)}, targets={tuple(targets.shape)}"
        )
    seq_len, vocab = logits.shape
    if seq_len == 0:
        empty = torch.empty(0, dtype=torch.float32, device=logits.device)
        return empty, empty
    if not use_chunked:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        ref_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        ent = -(log_probs.exp() * log_probs).sum(dim=-1)
        return ref_lp, ent

    rows_per_chunk = max(1, int(chunk_rows) if chunk_rows is not None else min(256, logit_chunk_rows(vocab)))
    lp_parts: list[torch.Tensor] = []
    ent_parts: list[torch.Tensor] = []
    for start in range(0, seq_len, rows_per_chunk):
        end = min(seq_len, start + rows_per_chunk)
        chunk_lp = F.log_softmax(logits[start:end].float(), dim=-1)
        chunk_tgt = targets[start:end]
        lp_parts.append(chunk_lp.gather(-1, chunk_tgt.unsqueeze(-1)).squeeze(-1))
        ent_parts.append(-(chunk_lp.exp() * chunk_lp).sum(dim=-1))
    return torch.cat(lp_parts, dim=0), torch.cat(ent_parts, dim=0)


def compute_vocab_kl_divergence(
    student_logits: torch.Tensor,
    *,
    teacher_logits: torch.Tensor | None = None,
    ref_logprobs: torch.Tensor | None = None,
    targets: torch.Tensor | None = None,
    mode: str = "k3",
    temperature: float = 1.0,
    jsd_beta: float = 0.5,
    use_fused: bool = True,
) -> torch.Tensor:
    """Compute scalar KL/divergence using Halo's promoted fused ``distillation_divergences`` or chunked log-probs.

    Modes:
    - ``"k3"``: exact token-level K3 KL ``mean(exp(clamp(ref_lp - lp)) - 1 - clamp(ref_lp - lp))`` using chunked
      ``selective_logprobs`` (no full ``[T, V]`` fp32 allocation).
    - ``"reverse_kl"`` / ``"forward_kl"`` / ``"jsd"``: full-vocab distillation divergence against ``teacher_logits``,
      routed through ``halo.kernels.distillation_divergences`` when ``use_fused=True`` (with exact eager fallback).
    """
    norm_mode = str(mode).strip().lower()
    if norm_mode == "k3":
        if ref_logprobs is None or targets is None:
            raise ValueError("mode='k3' requires both ref_logprobs and targets")
        lp = compute_target_logprobs(student_logits, targets, use_chunked=use_fused)
        log_ratio = (ref_logprobs.to(device=lp.device, dtype=torch.float32) - lp).clamp(-5.0, 5.0)
        return (torch.exp(log_ratio) - 1.0 - log_ratio).mean()

    if teacher_logits is None:
        raise ValueError(f"mode={mode!r} requires teacher_logits")

    temp = float(temperature)
    if use_fused:
        try:
            if norm_mode == "reverse_kl":
                return fused_reverse_kl_vocab_sum(student_logits, teacher_logits, temperature=temp).mean()
            if norm_mode == "forward_kl":
                return fused_forward_kl_vocab_sum(student_logits, teacher_logits, temperature=temp).mean()
            if norm_mode == "jsd":
                return fused_generalized_jsd_vocab_sum(
                    student_logits, teacher_logits, temperature=temp, beta=float(jsd_beta)
                ).mean()
        except Exception as exc:
            logger.warning(
                "Fused distillation divergence (%s) failed (%s: %s); falling back to eager fp32.",
                norm_mode,
                type(exc).__name__,
                exc,
            )

    s_lp = F.log_softmax(student_logits.float() / temp, dim=-1)
    t_lp = F.log_softmax(teacher_logits.detach().float() / temp, dim=-1)
    scale = temp * temp
    if norm_mode == "reverse_kl":
        return (s_lp.exp() * (s_lp - t_lp) * scale).sum(dim=-1).mean()
    if norm_mode == "forward_kl":
        return (t_lp.exp() * (t_lp - s_lp) * scale).sum(dim=-1).mean()
    if norm_mode == "jsd":
        beta = float(jsd_beta)
        if beta == 1.0:
            return (s_lp.exp() * (s_lp - t_lp) * scale).sum(dim=-1).mean()
        if beta == 0.0:
            return (t_lp.exp() * (t_lp - s_lp) * scale).sum(dim=-1).mean()
        mix_lp = torch.logaddexp(t_lp + math.log(beta), s_lp + math.log1p(-beta))
        t_term = t_lp.exp() * (t_lp - mix_lp)
        s_term = s_lp.exp() * (s_lp - mix_lp)
        return ((beta * t_term + (1.0 - beta) * s_term) * scale).sum(dim=-1).mean()
    raise ValueError(f"Unsupported KL mode {mode!r}; expected one of ('k3', 'reverse_kl', 'forward_kl', 'jsd')")


def compute_eaft_weights(
    ref_entropy: torch.Tensor,
    *,
    min_weight: float = 0.15,
    max_weight: float = 1.5,
    protect_tail_tokens: int = 16,
) -> torch.Tensor:
    """Compute normalized EAFT token weights while protecting the closing fence + EOS tail."""
    ent_mean = ref_entropy.mean().clamp(min=0.1)
    weights = (ref_entropy / ent_mean).clamp(min=float(min_weight), max=float(max_weight))
    if protect_tail_tokens > 0 and weights.numel() >= protect_tail_tokens:
        weights = weights.clone()
        weights[-protect_tail_tokens:] = weights[-protect_tail_tokens:].clamp(min=1.0)
    return weights / weights.mean().clamp(min=1e-6)


def compute_dpo_step_coeffs(
    delta_w_val: float,
    delta_l_val: float,
    *,
    beta: float = 16.0,
    target_margin: float = 0.02,
    margin_clamp: float = 2.0,
) -> tuple[float, float, float]:
    """Compute ``(raw_margin, dpo_loss_val, grad_coeff)`` for two-pass exact chain-rule DPO."""
    raw_margin = float(delta_w_val) - float(delta_l_val)
    eff_margin = raw_margin - float(target_margin)
    clamped_m = max(-float(margin_clamp), min(float(margin_clamp), eff_margin))
    dpo_loss = float(-F.logsigmoid(torch.tensor(float(beta) * clamped_m, dtype=torch.float32)).item())
    if -float(margin_clamp) < eff_margin < float(margin_clamp):
        g_coeff = -float(beta) * float(
            torch.sigmoid(torch.tensor(-float(beta) * clamped_m, dtype=torch.float32)).item()
        )
    else:
        g_coeff = 0.0
    return raw_margin, dpo_loss, g_coeff


def resolve_dataset_files(
    dataset_path: str | Path | None,
    *,
    sft_jsonl: str | Path | None = None,
    dpo_jsonl: str | Path | None = None,
    sst_train_jsonl: str | Path | None = None,
    sst_val_jsonl: str | Path | None = None,
) -> dict[str, Path | None]:
    """Resolve SFT, optional DPO, and optional SST general-calibration JSONL paths."""
    sft_p = Path(sft_jsonl) if sft_jsonl else None
    dpo_p = Path(dpo_jsonl) if dpo_jsonl else None
    sst_tr_p = Path(sst_train_jsonl) if sst_train_jsonl else None
    sst_val_p = Path(sst_val_jsonl) if sst_val_jsonl else None

    if dataset_path is not None:
        dp = Path(dataset_path)
        if dp.is_file():
            if sft_p is None:
                sft_p = dp
        elif dp.is_dir():
            if sft_p is None:
                for cand in ("sft_sdpo_train.jsonl", "sft_train.jsonl", "train.jsonl"):
                    if (dp / cand).is_file():
                        sft_p = dp / cand
                        break
            if dpo_p is None and (dp / "dpo_train.jsonl").is_file():
                dpo_p = dp / "dpo_train.jsonl"
            if sst_tr_p is None and (dp / "sst_calib_train.jsonl").is_file():
                sst_tr_p = dp / "sst_calib_train.jsonl"
            if sst_val_p is None and (dp / "sst_calib_val.jsonl").is_file():
                sst_val_p = dp / "sst_calib_val.jsonl"
        else:
            raise FileNotFoundError(f"--dataset-path does not exist: {dp}")

    if sft_p is None or not sft_p.is_file():
        raise FileNotFoundError(
            f"Could not locate SFT training JSONL (dataset_path={dataset_path}, sft_jsonl={sft_jsonl})."
        )
    return {
        "sft": sft_p,
        "dpo": dpo_p if (dpo_p is not None and dpo_p.is_file()) else None,
        "sst_train": sst_tr_p if (sst_tr_p is not None and sst_tr_p.is_file()) else None,
        "sst_val": sst_val_p if (sst_val_p is not None and sst_val_p.is_file()) else None,
    }


def install_sparse_expert_lora_wrappers(
    backbone: Any,
    cfg: SparseExpertLoRAConfig,
    *,
    use_grouped_mm: bool = False,
    use_active_grouped_mm: bool = False,
) -> dict[int, TargetedExpertLoRA]:
    """Install ``TargetedExpertLoRA`` wrappers onto the specified target layers of ``backbone``."""
    wrappers: dict[int, TargetedExpertLoRA] = {}
    for li in cfg.target_layers:
        orig_exp = backbone.layers[li].mlp.experts
        wrap = TargetedExpertLoRA(
            base_experts=orig_exp,
            layer_idx=li,
            target_expert_ids=cfg.layer_to_experts[li],
            r=cfg.rank,
            lora_alpha=cfg.lora_alpha,
            use_grouped_mm=use_grouped_mm,
            use_active_grouped_mm=use_active_grouped_mm,
        )
        backbone.layers[li].mlp.experts = wrap
        wrappers[li] = wrap
    return wrappers


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train sparse MoE Expert-LoRA (Iter 2c / Wave 5.1 concise SFT + DPO + K-FAC + BF16 RTN STE)."
    )
    parser.add_argument(
        "--model-id",
        "--model_id",
        dest="model_id",
        default="thinkingmachines/Inkling-2-Mini",
        help="HuggingFace model ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--model-revision",
        "--model_revision",
        dest="model_revision",
        default=None,
        help="Optional HuggingFace model revision SHA.",
    )
    parser.add_argument(
        "--looped-core-adapter",
        "--looped_core_adapter",
        "--adapter-path",
        "--adapter_path",
        dest="looped_core_adapter",
        default=None,
        help="Optional base looped-core PEFT LoRA adapter merged via M8-Fast prior to expert LoRA training.",
    )
    parser.add_argument(
        "--anchor-expert-lora",
        "--anchor_expert_lora",
        dest="anchor_expert_lora",
        default=None,
        help="Optional prior sparse expert LoRA checkpoint folded via BF16 RTN before training.",
    )
    parser.add_argument(
        "--target-experts-json",
        "--target_experts_json",
        dest="target_experts_json",
        required=True,
        help="JSON specifying target layers & expert IDs (either expert_lora_config.json or target_experts_*.json).",
    )
    parser.add_argument(
        "--dataset-path",
        "--dataset_path",
        "--stage-dir",
        "--stage_dir",
        dest="dataset_path",
        default=None,
        help="Directory holding sft_sdpo_train.jsonl (+ optional dpo_train.jsonl, sst_calib_*.jsonl) or single SFT JSONL.",
    )
    parser.add_argument(
        "--sft-jsonl",
        "--sft_jsonl",
        dest="sft_jsonl",
        default=None,
        help="Path to SFT/SDPO training JSONL (overrides --dataset-path auto-discovery).",
    )
    parser.add_argument(
        "--dpo-jsonl",
        "--dpo_jsonl",
        dest="dpo_jsonl",
        default=None,
        help="Optional path to DPO preference pairs JSONL.",
    )
    parser.add_argument(
        "--sst-train-jsonl",
        "--sst_train_jsonl",
        dest="sst_train_jsonl",
        default=None,
        help="Optional SST K-FAC calibration train JSONL.",
    )
    parser.add_argument(
        "--sst-val-jsonl",
        "--sst_val_jsonl",
        dest="sst_val_jsonl",
        default=None,
        help="Optional SST K-FAC calibration validation JSONL.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "--out_dir",
        dest="output_dir",
        required=True,
        help="Output directory for sparse expert LoRA checkpoints and metrics.",
    )
    parser.add_argument(
        "--save-rollouts-jsonl",
        "--save_rollouts_jsonl",
        dest="save_rollouts_jsonl",
        default=None,
        help=(
            "Path to JSONL file for atomic per-step persistence of verified online rollouts "
            "(defaults to <output_dir>/online_rollouts.jsonl whenever online rollouts run)."
        ),
    )
    parser.add_argument("--rank", type=int, default=16, help="Sparse expert LoRA rank r (default: 16).")
    parser.add_argument(
        "--lora-alpha",
        "--lora_alpha",
        "--alpha",
        dest="lora_alpha",
        type=float,
        default=32.0,
        help="Sparse expert LoRA alpha scaling (default: 32.0).",
    )
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Peak learning rate (default: 1.5e-4).")
    parser.add_argument(
        "--min-lr",
        "--min_lr",
        dest="min_lr",
        type=float,
        default=1.5e-5,
        help="Cosine schedule minimum learning rate (default: 1.5e-5).",
    )
    parser.add_argument(
        "--weight-decay",
        "--weight_decay",
        dest="weight_decay",
        type=float,
        default=0.01,
        help="AdamW weight decay (default: 0.01).",
    )
    parser.add_argument(
        "--num-epochs",
        "--num_epochs",
        dest="num_epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3).",
    )
    parser.add_argument(
        "--ste-start-epoch",
        "--ste_start_epoch",
        dest="ste_start_epoch",
        type=int,
        default=3,
        help="1-indexed epoch at which BF16 RTN STE activates (default: 3).",
    )
    parser.add_argument(
        "--bf16-rtn-ste",
        "--bf16_rtn_ste",
        dest="bf16_rtn_ste",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Merge-Aware BF16 RTN Straight-Through Estimator starting at --ste-start-epoch (default: True).",
    )
    parser.add_argument(
        "--kfac-general-nullspace",
        "--kfac_general_nullspace",
        dest="kfac_general_nullspace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Project expert LoRA A updates into the K-FAC general-text nullspace when SST calibration data is provided.",
    )
    parser.add_argument(
        "--k-null-gu",
        "--k_null_gu",
        dest="k_null_gu",
        type=int,
        default=384,
        help="K-FAC nullspace protected rank for gate_up_proj (default: 384).",
    )
    parser.add_argument(
        "--k-null-dn",
        "--k_null_dn",
        dest="k_null_dn",
        type=int,
        default=256,
        help="K-FAC nullspace protected rank for down_proj (default: 256).",
    )
    parser.add_argument(
        "--gamma-tail",
        "--gamma_tail",
        dest="gamma_tail",
        type=float,
        default=8.0,
        help="K-FAC tail damping factor gamma (default: 8.0).",
    )
    parser.add_argument(
        "--lambda-dpo",
        "--lambda_dpo",
        dest="lambda_dpo",
        type=float,
        default=0.50,
        help="DPO loss weight (default: 0.50).",
    )
    parser.add_argument(
        "--dpo-beta",
        "--dpo_beta",
        dest="dpo_beta",
        type=float,
        default=16.0,
        help="DPO margin temperature beta (default: 16.0).",
    )
    parser.add_argument(
        "--dpo-target-margin",
        "--dpo_target_margin",
        dest="dpo_target_margin",
        type=float,
        default=0.02,
        help="Target margin offset for DPO hinge/logistic loss (default: 0.02).",
    )
    parser.add_argument(
        "--dpo-chosen-nll-coef",
        "--dpo_chosen_nll_coef",
        dest="dpo_chosen_nll_coef",
        type=float,
        default=0.08,
        help="Auxiliary chosen-response NLL anchor coefficient in DPO loss (default: 0.08).",
    )
    parser.add_argument(
        "--lambda-kl",
        "--lambda_kl",
        dest="lambda_kl",
        type=float,
        default=0.08,
        help="Reference KL regularization weight (default: 0.08).",
    )
    parser.add_argument(
        "--use-fused-kl",
        "--use_fused_kl",
        dest="use_fused_kl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use chunked selective_logprobs and fused distillation_divergences instead of eager fp32 log_softmax.",
    )
    parser.add_argument(
        "--grad-accum",
        "--grad_accum",
        dest="grad_accum",
        type=int,
        default=4,
        help="Gradient accumulation steps (default: 4).",
    )
    parser.add_argument(
        "--max-seq-len",
        "--max_seq_len",
        dest="max_seq_len",
        type=int,
        default=4096,
        help="Maximum sequence length in tokens (default: 4096).",
    )
    parser.add_argument(
        "--max-completion-tokens",
        "--max_completion_tokens",
        "--max-comp-tokens",
        "--max_comp_tokens",
        dest="max_completion_tokens",
        type=int,
        default=1800,
        help="Maximum completion length in tokens (default: 1800).",
    )
    parser.add_argument(
        "--sr-seed",
        "--sr_seed",
        dest="sr_seed",
        type=int,
        default=42,
        help="Stochastic rounding seed for M8-Fast adapter merge (default: 42).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for training (default: 42).")
    return parser


def _probe_grouped_mm_autograd(device: torch.device) -> tuple[bool, bool]:
    if device.type != "cuda":
        return False, False
    try:
        a_test = torch.randn((16, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
        b_test = torch.randn((4, 64, 64), device=device, dtype=torch.bfloat16)
        offs_test = torch.tensor([0, 8, 8, 16], device=device, dtype=torch.int32)
        out_test = F.grouped_mm(a_test, b_test, offs=offs_test)
        out_test.float().sum().backward()
        if a_test.grad is not None and bool(torch.isfinite(a_test.grad).all().item()):
            return True, False
    except Exception:
        pass
    try:
        a_test = torch.randn((16, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
        b_test = torch.randn((2, 64, 64), device=device, dtype=torch.bfloat16)
        offs_test = torch.tensor([8, 16], device=device, dtype=torch.int32)
        out_test = F.grouped_mm(a_test, b_test, offs=offs_test)
        out_test.float().sum().backward()
        if a_test.grad is not None and bool(torch.isfinite(a_test.grad).all().item()):
            return False, True
    except Exception:
        pass
    return False, False


def _apply_looped_core_m8_fast_inplace(
    model: nn.Module,
    adapter_dir: Path,
    *,
    sr_seed: int = 42,
) -> list[tuple[str, nn.Module]]:
    """Apply a looped-core PEFT adapter in-place using M8-Fast (FP32 loop gates + keyed SR BF16 self_attn)."""
    from scripts.environments.preparation.merge_m8_fast import (  # noqa: PLC0415
        classify_lora_module_name,
        derive_h10_key,
        keyed_stochastic_round_fp32_to_bf16,
    )

    device = next(model.parameters()).device
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
    st = load_file(str(adapter_dir / "adapter_model.safetensors"))
    base_mod_map = dict(model.named_modules())

    down_proj_mods: list[tuple[str, nn.Module]] = []
    with torch.no_grad():
        for k_a in sorted(k for k in st if ".lora_A." in k):
            k_b = k_a.replace(".lora_A.", ".lora_B.")
            mod_path = re.sub(r"^(?:base_model\.model\.)+", "", k_a.split(".lora_A.")[0])
            mod = base_mod_map[mod_path]
            bucket = classify_lora_module_name(mod_path)
            base_f32 = mod.weight.detach().to(device=device, dtype=torch.float32)
            wa = st[k_a].to(device=device, dtype=torch.float32)
            wb = st[k_b].to(device=device, dtype=torch.float32)
            merged_f32 = base_f32 + (wb @ wa) * scaling
            if bucket == "message_gate_down":
                mod.weight = nn.Parameter(merged_f32.clone(), requires_grad=False)
                down_proj_mods.append((mod_path, mod))
            elif bucket in ("forget_gate_proj", "message_gate_proj"):
                mod.weight.data.copy_(merged_f32)
            else:
                depth, stream = derive_h10_key(mod_path)
                mod.weight.data.copy_(
                    keyed_stochastic_round_fp32_to_bf16(
                        merged_f32,
                        seed=int(sr_seed),
                        depth=depth,
                        stream=stream,
                    )
                )
    return down_proj_mods


def main(
    argv: Sequence[str] | None = None,
    *,
    online_rollout_callback: Callable[[int, int], Sequence[Mapping[str, Any]]] | None = None,
) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
        force=True,
    )

    t_all0 = time.monotonic()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from halo.environments.tasks.kernelforge.r3_sspo_switcher import R3RoutingController  # noqa: PLC0415
    from scripts.environments.inference.local_hf_generator import load_local_hf_model_and_tokenizer  # noqa: PLC0415

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoint_sparse_expert_lora"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rollout_persister = OnlineRolloutPersistenceWriter(out_dir, args.save_rollouts_jsonl)

    raw_target_spec = json.loads(Path(args.target_experts_json).read_text(encoding="utf-8"))
    raw_target_spec["rank"] = args.rank
    raw_target_spec["lora_alpha"] = args.lora_alpha
    raw_target_spec["scaling"] = float(args.lora_alpha) / float(args.rank)
    expert_cfg = parse_target_experts_spec(raw_target_spec)

    ds_files = resolve_dataset_files(
        args.dataset_path,
        sft_jsonl=args.sft_jsonl,
        dpo_jsonl=args.dpo_jsonl,
        sst_train_jsonl=args.sst_train_jsonl,
        sst_val_jsonl=args.sst_val_jsonl,
    )
    sft_rows = load_jsonl(ds_files["sft"])  # type: ignore[arg-type]
    dpo_rows = load_jsonl(ds_files["dpo"]) if ds_files["dpo"] is not None else []
    sst_train_rows = load_jsonl(ds_files["sst_train"]) if ds_files["sst_train"] is not None else []
    sst_val_rows = load_jsonl(ds_files["sst_val"]) if ds_files["sst_val"] is not None else []

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_local_hf_model_and_tokenizer(
        model_id=args.model_id,
        revision=args.model_revision,
        adapter_path=None,
        merge_adapter=False,
        dtype_name="bfloat16" if device_str == "cuda" else "float32",
        device=device_str,
        fast_decode="grouped_mm",
    )
    device = next(model.parameters()).device
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False

    down_proj_mods: list[tuple[str, nn.Module]] = []
    if args.looped_core_adapter:
        down_proj_mods = _apply_looped_core_m8_fast_inplace(
            model, Path(args.looped_core_adapter), sr_seed=args.sr_seed
        )
    if args.anchor_expert_lora:
        fold_sparse_expert_lora_into_model(
            model,
            args.anchor_expert_lora,
            merge_mode="bf16_rtn",
            verify_untouched_sha256=True,
        )

    for p in model.parameters():
        p.requires_grad_(False)

    backbone = resolve_moe_backbone(model)
    hidden_size = int(getattr(backbone.config, "hidden_size", 2304))
    moe_inter = int(getattr(backbone.config, "moe_intermediate_size", 1152))

    down_proj_hashes_before = {name: tensor_sha256(mod.weight) for name, mod in down_proj_mods}
    nontarget_hashes_before = snapshot_non_target_expert_hashes(
        backbone, expert_cfg.layer_to_experts, include_routers=True
    )

    use_grouped_mm, use_active_grouped_mm = _probe_grouped_mm_autograd(device)

    # Optional K-FAC General-Text Input Nullspace Projectors
    proj_hard_gu_cpu: dict[int, torch.Tensor] = {}
    proj_grad_gu_cpu: dict[int, torch.Tensor] = {}
    proj_hard_dn_cpu: dict[int, torch.Tensor] = {}
    proj_grad_dn_cpu: dict[int, torch.Tensor] = {}
    kfac_energy_summary: dict[str, Any] = {}

    if args.kfac_general_nullspace and sst_train_rows:
        sst_train_texts = [
            str(r.get("prompt", "")).strip() for r in sst_train_rows if str(r.get("prompt", "")).strip()
        ]
        grams_gu = {
            li: torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float64)
            for li in expert_cfg.target_layers
        }
        grams_dn = {
            li: {
                e: torch.zeros((moe_inter, moe_inter), device=device, dtype=torch.float64)
                for e in expert_cfg.layer_to_experts[li]
            }
            for li in expert_cfg.target_layers
        }
        tok_counts = {li: 0 for li in expert_cfg.target_layers}
        mask_box: list[torch.Tensor | None] = [None]
        handles = []

        def _make_pre_hook(li: int):
            exp_mod = backbone.layers[li].mlp.experts
            w_gu = exp_mod.gate_up_proj
            e_list = expert_cfg.layer_to_experts[li]

            def _hook(_mod: Any, hook_args: tuple[Any, ...]) -> None:
                hs = hook_args[0].detach()
                m = mask_box[0]
                hs_flat = hs.reshape(-1, hidden_size) if hs.ndim == 3 else hs
                hs_valid = (
                    hs_flat[m.bool().reshape(-1)] if (m is not None and m.numel() == hs_flat.shape[0]) else hs_flat
                )
                if hs_valid.shape[0] == 0:
                    return
                x64 = hs_valid.to(torch.float64)
                grams_gu[li].add_(x64.T @ x64)
                tok_counts[li] += int(hs_valid.shape[0])
                x_w = hs_valid.to(w_gu.dtype)
                for e_id in e_list:
                    gu_e = F.linear(x_w, w_gu[e_id])
                    inter_e = exp_mod._apply_gate(gu_e).to(torch.float64)
                    grams_dn[li][e_id].add_(inter_e.T @ inter_e)

            return _hook

        for li in expert_cfg.target_layers:
            handles.append(backbone.layers[li].mlp.experts.register_forward_pre_hook(_make_pre_hook(li)))

        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            with torch.no_grad():
                for start in range(0, len(sst_train_texts), 8):
                    enc = tokenizer(
                        sst_train_texts[start : start + 8],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=1024,
                    )
                    attn = enc["attention_mask"].to(device)
                    mask_box[0] = attn
                    model(input_ids=enc["input_ids"].to(device), attention_mask=attn, use_cache=False)
        finally:
            mask_box[0] = None
            for h in handles:
                h.remove()
            tokenizer.padding_side = orig_side

        for li in expert_cfg.target_layers:
            denom = max(1, tok_counts[li])
            ph_gu, pg_gu, e_gu = build_kfac_nullspace_projector(
                grams_gu[li] / denom, k_null=args.k_null_gu, gamma_tail=args.gamma_tail
            )
            proj_hard_gu_cpu[li] = ph_gu
            proj_grad_gu_cpu[li] = pg_gu
            ph_dn_list, pg_dn_list, e_dn_list = [], [], []
            for e_id in expert_cfg.layer_to_experts[li]:
                ph_d, pg_d, e_d = build_kfac_nullspace_projector(
                    grams_dn[li][e_id] / denom, k_null=args.k_null_dn, gamma_tail=args.gamma_tail
                )
                ph_dn_list.append(ph_d)
                pg_dn_list.append(pg_d)
                e_dn_list.append(e_d)
            proj_hard_dn_cpu[li] = torch.stack(ph_dn_list, dim=0)
            proj_grad_dn_cpu[li] = torch.stack(pg_dn_list, dim=0)
            kfac_energy_summary[f"L{li:02d}"] = {
                "gu_energy_nulled": round(e_gu, 4),
                "dn_mean_energy_nulled": round(float(np.mean(e_dn_list)), 4),
            }
        del grams_gu, grams_dn
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    wrappers = install_sparse_expert_lora_wrappers(
        backbone,
        expert_cfg,
        use_grouped_mm=use_grouped_mm,
        use_active_grouped_mm=use_active_grouped_mm,
    )

    @torch.no_grad()
    def _project_params_nullspace() -> None:
        if not proj_hard_gu_cpu:
            return
        for li, wrap in wrappers.items():
            wrap.lora_A_gu.data.copy_(wrap.lora_A_gu.data @ proj_hard_gu_cpu[li].to(device, non_blocking=True))
            wrap.lora_A_dn.data.copy_(
                torch.bmm(wrap.lora_A_dn.data, proj_hard_dn_cpu[li].to(device, non_blocking=True))
            )

    @torch.no_grad()
    def _project_grads_kfac() -> None:
        if not proj_grad_gu_cpu:
            return
        for li, wrap in wrappers.items():
            if wrap.lora_A_gu.grad is not None:
                wrap.lora_A_gu.grad.data.copy_(
                    wrap.lora_A_gu.grad.data @ proj_grad_gu_cpu[li].to(device, non_blocking=True)
                )
            if wrap.lora_A_dn.grad is not None:
                wrap.lora_A_dn.grad.data.copy_(
                    torch.bmm(wrap.lora_A_dn.grad.data, proj_grad_dn_cpu[li].to(device, non_blocking=True))
                )

    _project_params_nullspace()
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    r3_ctrl = R3RoutingController(model)
    r3_ctrl.install()

    def _build_pair_tokens(
        system_prompt: str,
        user_prompt: str,
        completion: str,
        max_len: int,
        *,
        allow_truncate: bool = False,
        max_comp: int | None = None,
    ) -> tuple[list[int], int, bool]:
        msgs: list[dict[str, str]] = []
        if system_prompt.strip():
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_prompt})
        p_no_gen = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="minimal"
        )
        p_with_gen = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="minimal"
        )
        if completion.startswith("<|message_model|>"):
            full_text = p_no_gen + completion
            prompt_text = p_with_gen if full_text.startswith(p_with_gen) else p_no_gen
        else:
            full_text = tokenizer.apply_chat_template(
                msgs + [{"role": "assistant", "content": completion}],
                tokenize=False,
                add_generation_prompt=False,
                reasoning_effort="minimal",
            )
            prompt_text = p_with_gen

        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        comp_len_raw = len(full_ids) - len(prompt_ids)
        was_truncated = False

        if max_comp is not None and comp_len_raw > max_comp:
            return [], 0, True
        if len(full_ids) > max_len:
            if not allow_truncate:
                return [], 0, True
            full_ids = full_ids[:max_len]
            was_truncated = True
        p_len = min(len(prompt_ids), max(1, len(full_ids) - 1))
        return full_ids, p_len, was_truncated

    sft_encoded: list[dict[str, Any]] = []
    for r in sft_rows:
        ids, p_len, trunc = _build_pair_tokens(
            str(r.get("system_prompt", "")),
            str(r.get("user_prompt", r.get("prompt", ""))),
            str(r.get("assistant_content", r.get("completion", ""))),
            args.max_seq_len,
            allow_truncate=False,
            max_comp=args.max_completion_tokens,
        )
        comp_len = len(ids) - p_len
        if (not trunc) and (16 <= comp_len <= args.max_completion_tokens):
            sft_encoded.append(
                {
                    "id": str(r.get("id", len(sft_encoded))),
                    "family": str(r.get("family", "unknown")),
                    "weight": float(r.get("sample_weight", 1.0)),
                    "input_ids": ids,
                    "prompt_len": p_len,
                    "comp_len": comp_len,
                }
            )
    if not sft_encoded:
        raise RuntimeError("No SFT rows survived concise / zero-truncation filter.")

    dpo_encoded: list[dict[str, Any]] = []
    for r in dpo_rows:
        w_ids, w_plen, w_trunc = _build_pair_tokens(
            str(r.get("system_prompt", "")),
            str(r.get("user_prompt", "")),
            str(r.get("chosen", "")),
            args.max_seq_len,
            allow_truncate=False,
            max_comp=args.max_completion_tokens,
        )
        l_ids, l_plen, _ = _build_pair_tokens(
            str(r.get("system_prompt", "")),
            str(r.get("user_prompt", "")),
            str(r.get("rejected", "")),
            args.max_seq_len,
            allow_truncate=True,
            max_comp=None,
        )
        if (not w_trunc) and (16 <= len(w_ids) - w_plen <= args.max_completion_tokens) and (len(l_ids) - l_plen >= 16):
            dpo_encoded.append(
                {
                    "id": str(r.get("id", len(dpo_encoded))),
                    "weight": float(r.get("sample_weight", 1.0)),
                    "w_ids": w_ids,
                    "w_plen": w_plen,
                    "l_ids": l_ids,
                    "l_plen": l_plen,
                }
            )

    @torch.no_grad()
    def _record_ref_and_r3(ids: list[int], p_len: int) -> tuple[torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
        inp = torch.tensor([ids], device=device, dtype=torch.long)
        r3_ctrl.start_record()
        out = model(input_ids=inp, use_cache=False)
        masks = r3_ctrl.stop_record_and_extract()[0]
        comp_start = max(0, p_len - 1)
        c_logits = out.logits[0, comp_start:-1]
        c_targets = inp[0, 1:][comp_start:]
        ref_lp, ent = compute_target_logprobs_and_entropy(c_logits, c_targets, use_chunked=bool(args.use_fused_kl))
        return ref_lp.cpu().to(torch.float32), ent.cpu().to(torch.float32), masks

    for w in wrappers.values():
        w.enabled = False
    for item in sft_encoded:
        item["ref_lp"], item["ref_ent"], item["r3_masks"] = _record_ref_and_r3(item["input_ids"], item["prompt_len"])
    for item in dpo_encoded:
        item["w_ref_lp"], item["w_ref_ent"], item["w_r3_masks"] = _record_ref_and_r3(item["w_ids"], item["w_plen"])
        item["l_ref_lp"], _, item["l_r3_masks"] = _record_ref_and_r3(item["l_ids"], item["l_plen"])
    for w in wrappers.values():
        w.enabled = True

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    steps_per_epoch = max(len(sft_encoded), len(dpo_encoded))
    opt_steps_per_epoch = math.ceil(steps_per_epoch / max(1, args.grad_accum))
    total_opt_steps = opt_steps_per_epoch * max(1, args.num_epochs)
    warmup_steps = max(2, int(0.10 * total_opt_steps))

    def _get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    global_opt_step = 0
    epoch_telemetry: list[dict[str, Any]] = []

    try:
        for epoch in range(1, args.num_epochs + 1):
            t_ep0 = time.monotonic()
            use_ste = bool(args.bf16_rtn_ste and epoch >= args.ste_start_epoch)
            for w in wrappers.values():
                w.merge_ste = use_ste
                w.track_activations = True
                w.total_slots_seen = 0
                w.target_slots_seen = 0

            sft_order = list(range(len(sft_encoded)))
            dpo_order = list(range(len(dpo_encoded)))
            rng_ep = random.Random(args.seed + epoch * 1009)
            rng_ep.shuffle(sft_order)
            rng_ep.shuffle(dpo_order)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            ep_sft_losses: list[float] = []
            ep_dpo_losses: list[float] = []
            ep_dpo_margins: list[float] = []

            for micro_i in range(steps_per_epoch):
                sft_item = sft_encoded[sft_order[micro_i % len(sft_order)]]
                inp_s = torch.tensor([sft_item["input_ids"]], device=device, dtype=torch.long)
                ref_lp_s = sft_item["ref_lp"].to(device)
                eaft_w = compute_eaft_weights(sft_item["ref_ent"].to(device))

                with r3_ctrl.replay_batch([sft_item["r3_masks"]], max_len=len(sft_item["input_ids"])):
                    out_s = model(input_ids=inp_s, use_cache=False)
                    comp_start = max(0, sft_item["prompt_len"] - 1)
                    c_logits = out_s.logits[0, comp_start:-1]
                    c_targets = inp_s[0, 1:][comp_start:]
                    lp_s = compute_target_logprobs(c_logits, c_targets, use_chunked=bool(args.use_fused_kl))
                    nll_eaft = -(eaft_w * lp_s).mean()
                    log_ratio = (ref_lp_s - lp_s).clamp(-5.0, 5.0)
                    k3_kl = (torch.exp(log_ratio) - 1.0 - log_ratio).mean()
                    loss_sft = (
                        float(sft_item["weight"]) * (nll_eaft + float(args.lambda_kl) * k3_kl) / float(args.grad_accum)
                    )
                    loss_sft.backward()
                ep_sft_losses.append(float(nll_eaft.detach().item()))

                if dpo_encoded and args.lambda_dpo > 0.0:
                    dpo_item = dpo_encoded[dpo_order[micro_i % len(dpo_order)]]
                    w_ref_lp = dpo_item["w_ref_lp"].to(device)
                    l_ref_lp = dpo_item["l_ref_lp"].to(device)
                    inp_w = torch.tensor([dpo_item["w_ids"]], device=device, dtype=torch.long)
                    inp_l = torch.tensor([dpo_item["l_ids"]], device=device, dtype=torch.long)

                    with (
                        torch.no_grad(),
                        r3_ctrl.replay_batch([dpo_item["l_r3_masks"]], max_len=len(dpo_item["l_ids"])),
                    ):
                        out_l_ng = model(input_ids=inp_l, use_cache=False)
                        l_cs = max(0, dpo_item["l_plen"] - 1)
                        l_lp_ng = compute_target_logprobs(
                            out_l_ng.logits[0, l_cs:-1],
                            inp_l[0, 1:][l_cs:],
                            use_chunked=bool(args.use_fused_kl),
                        )
                        delta_l_val = float((l_lp_ng - l_ref_lp).mean().item())

                    with r3_ctrl.replay_batch([dpo_item["w_r3_masks"]], max_len=len(dpo_item["w_ids"])):
                        out_w = model(input_ids=inp_w, use_cache=False)
                        w_cs = max(0, dpo_item["w_plen"] - 1)
                        w_lp = compute_target_logprobs(
                            out_w.logits[0, w_cs:-1],
                            inp_w[0, 1:][w_cs:],
                            use_chunked=bool(args.use_fused_kl),
                        )
                        delta_w = (w_lp - w_ref_lp).mean()
                        raw_margin_val, dpo_loss_val, g_coeff = compute_dpo_step_coeffs(
                            float(delta_w.detach().item()),
                            delta_l_val,
                            beta=args.dpo_beta,
                            target_margin=args.dpo_target_margin,
                        )
                        w_ew = compute_eaft_weights(dpo_item["w_ref_ent"].to(device))
                        chosen_nll = -(w_ew * w_lp).mean()
                        scale_dpo = float(dpo_item["weight"]) * float(args.lambda_dpo) / float(args.grad_accum)
                        (scale_dpo * (g_coeff * delta_w + float(args.dpo_chosen_nll_coef) * chosen_nll)).backward()

                    if g_coeff != 0.0:
                        with r3_ctrl.replay_batch([dpo_item["l_r3_masks"]], max_len=len(dpo_item["l_ids"])):
                            out_l = model(input_ids=inp_l, use_cache=False)
                            l_cs = max(0, dpo_item["l_plen"] - 1)
                            l_lp = compute_target_logprobs(
                                out_l.logits[0, l_cs:-1],
                                inp_l[0, 1:][l_cs:],
                                use_chunked=bool(args.use_fused_kl),
                            )
                            delta_l = (l_lp - l_ref_lp).mean()
                            (scale_dpo * (-g_coeff * delta_l)).backward()

                    ep_dpo_losses.append(dpo_loss_val)
                    ep_dpo_margins.append(raw_margin_val)

                is_step = ((micro_i + 1) % max(1, args.grad_accum) == 0) or (micro_i == steps_per_epoch - 1)
                if is_step:
                    if online_rollout_callback is not None:
                        step_rollouts = online_rollout_callback(global_opt_step, epoch)
                        if step_rollouts:
                            rollout_persister.append_step_rollouts(global_opt_step, step_rollouts)
                    _project_grads_kfac()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    cur_lr = _get_lr(global_opt_step)
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    _project_params_nullspace()
                    global_opt_step += 1

            epoch_telemetry.append(
                {
                    "epoch": epoch,
                    "merge_ste": use_ste,
                    "epoch_wall_s": round(time.monotonic() - t_ep0, 2),
                    "train_sft_loss": round(float(np.mean(ep_sft_losses)), 5),
                    "train_dpo_loss": round(float(np.mean(ep_dpo_losses)), 5) if ep_dpo_losses else 0.0,
                    "train_dpo_margin": round(float(np.mean(ep_dpo_margins)), 5) if ep_dpo_margins else 0.0,
                }
            )
    finally:
        r3_ctrl.uninstall()

    down_proj_drifted = [
        name for name, mod in down_proj_mods if tensor_sha256(mod.weight) != down_proj_hashes_before[name]
    ]
    if down_proj_drifted:
        raise RuntimeError(f"down_proj drifted during sparse expert LoRA training: {down_proj_drifted}")
    drift_audit = verify_non_target_expert_hashes(
        backbone, expert_cfg.layer_to_experts, nontarget_hashes_before, include_routers=True
    )

    export_sparse_expert_lora_checkpoint(
        wrappers,
        ckpt_dir,
        metadata={
            "base_model": args.model_id,
            "looped_core_adapter": args.looped_core_adapter,
            "max_seq_len": args.max_seq_len,
            "max_comp_tokens": args.max_completion_tokens,
            "sft_encoded_count": len(sft_encoded),
            "dpo_encoded_count": len(dpo_encoded),
            "merge_ste_polished": bool(args.bf16_rtn_ste),
            "sr_seed": args.sr_seed,
        },
    )

    report = {
        "config": vars(args),
        "sft_family_counts": dict(Counter(x["family"] for x in sft_encoded)),
        "sft_encoded": len(sft_encoded),
        "dpo_encoded": len(dpo_encoded),
        "sst_val_count": len(sst_val_rows),
        "kfac_nullspace_summary": kfac_energy_summary,
        "drift_audit": drift_audit,
        "epoch_telemetry": epoch_telemetry,
        "checkpoint_dir": str(ckpt_dir),
        "save_rollouts_jsonl": str(rollout_persister.path),
        "online_rollouts_persisted": rollout_persister.total_persisted,
        "online_rollout_steps_persisted": rollout_persister.steps_persisted,
        "total_train_wall_s": round(time.monotonic() - t_all0, 2),
    }
    (out_dir / "sparse_expert_train_telemetry.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("Sparse Expert LoRA training complete -> %s", ckpt_dir)
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
