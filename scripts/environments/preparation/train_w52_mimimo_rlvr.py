#!/usr/bin/env python3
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

"""Wave 5.2-MiMiMo: Full-Cycle 96-Expert + Pass-Untied Control Plane Online Verifier-in-the-Loop RLVR.

Implements arXiv:2612.13385 (MiMiMo "Tied Memory / Untied Control") on top of Inkling-2-Mini +
Arm 1A (M8-Fast) + Iter 2c C1 (48-expert) + Wave 5.1b (72-expert):
  1. Frozen Anchor: 100% of shared attention, embeddings, norms, LM head, all 48 FP32 ``down_proj``,
     all 24 base routers, all 96 base ``forget/message_gate_proj``, and all non-target experts remain
     bit-exact frozen (SHA-256 audited).
  2. Full-Cycle 96-Expert LoRA (``r=16, alpha=32``, Step-0 ``max_abs == 0.0``):
     48 Early-Loop (``L7-L11, L13``) + 24 Late-Loop (``L14-L17``) + 24 Unlooped Coda (``L18-L20``).
  3. Pass-Untied Control Plane (``MiMiMoPassUntiedController``):
     - ``PassUntiedSpecialistRouterDelta`` on looped target layers across all 3 passes with non-positive
       bias clamp, soft cross-pass tie regularization, and per-pass K-FAC general-text nullspace projection.
     - ``Pass2MessageGateLoRA`` (``r=8, alpha=16``) active only on Pass 2 of the native FP32
       ``forget/message_gate_proj`` projections with K-FAC nullspace projection and relative-delta cap.
  4. Asymmetric looped-core vs unlooped-coda regularization + compiled online RLVR with atomic
     per-step verified rollout persistence via ``OnlineRolloutPersistenceWriter``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch._dynamo
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from halo.environments.tasks.kernelforge.mimimo_control_plane import (
    MiMiMoPassUntiedController,
    Pass2MessageGateLoRA,
    build_asymmetric_mimimo_param_groups,
)
from halo.environments.tasks.kernelforge.sparse_expert_lora import (
    fold_sparse_expert_lora_into_model,
    tensor_sha256,
)
from halo.kernels.fused_profile import fused_profile_status
from scripts.environments.preparation.train_sparse_expert_lora import (
    OnlineRolloutPersistenceWriter,
    resolve_rollouts_jsonl_path,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
VALID_WC_POLICY_MODES = ("all", "passing_only", "ast_passed")


def append_step_metrics_jsonl(metrics_path: Path, step_rec: dict[str, Any]) -> None:
    """Append one per-step metrics JSON object atomically (flush + fsync) to a JSONL file."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(step_rec, sort_keys=False) + "\n"
    with metrics_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def build_default_stock_base_target_experts_spec(backbone_config: Any) -> dict[str, Any]:
    """Build a deterministic 96-expert (or scaled tiny-model) target spec directly from ``backbone.config``.

    On 26.4B Inkling-2-Mini (24 layers, loop ``[6, 18)``, 128 experts), selects 48 Early-Loop
    (``L7-L11, L13``, 8/layer) + 24 Late-Loop (``L14-L17``, 6/layer) + 24 Unlooped Coda
    (``L18-L20``, 8/layer) = 96 experts. On smaller configs (e.g. ``TINY_INKLING2_LOOP_TEXT``),
    scales deterministically to the available looped and coda layers and expert counts.
    """
    num_layers = int(getattr(backbone_config, "num_hidden_layers", 24))
    loop_start = int(getattr(backbone_config, "loop_layer_index_start", 6))
    loop_end = int(getattr(backbone_config, "loop_layer_index_end", min(18, num_layers)))
    num_experts = int(getattr(backbone_config, "num_local_experts", getattr(backbone_config, "n_routed_experts", 128)))

    if num_layers >= 21 and loop_start <= 7 and loop_end >= 18 and num_experts >= 8:
        early_layers = [7, 8, 9, 10, 11, 13]
        late_layers = [14, 15, 16, 17]
        coda_layers = [18, 19, 20]
        layer_to_experts: dict[str, list[int]] = {}
        for li in early_layers:
            layer_to_experts[str(li)] = list(range(8))
        for li in late_layers:
            layer_to_experts[str(li)] = list(range(6))
        for li in coda_layers:
            layer_to_experts[str(li)] = list(range(8))
        looped_core_layers = early_layers + late_layers
        target_layers = looped_core_layers + coda_layers
    else:
        looped_all = list(range(max(0, loop_start), min(loop_end, num_layers)))
        coda_all = list(range(min(loop_end, num_layers), num_layers))
        if not looped_all and num_layers > 0:
            looped_all = [0]
        looped_core_layers = looped_all[: max(1, min(len(looped_all), 4))]
        coda_layers = coda_all[: max(0, min(len(coda_all), 2))]
        target_layers = sorted(set(looped_core_layers + coda_layers))
        k_exp = max(1, min(num_experts, 4))
        layer_to_experts = {str(li): list(range(k_exp)) for li in target_layers}

    return {
        "schema_version": "w52_mimimo_stock_base_targets.v1",
        "source": "from_stock_base_auto",
        "target_layers": target_layers,
        "looped_core_layers": looped_core_layers,
        "coda_layers": coda_layers,
        "layer_to_experts": layer_to_experts,
        "total_target_experts": sum(len(v) for v in layer_to_experts.values()),
    }


def score_rollouts_with_whitecircle(
    *,
    parsed_rollouts: Sequence[dict[str, Any]],
    ver_results: Sequence[dict[str, Any]],
    wc_live_weight: float,
    wc_policy_mode: str = "all",
    system_prompt: str = "",
    wc_config: str | Path | None = None,
    wc_scorer: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Optionally evaluate rollouts via live White Circle policy gating and compute per-rollout penalties.

    When ``wc_live_weight <= 0.0``, performs zero White Circle API calls (exact backwards compatibility).
    Otherwise evaluates rollouts selected by ``wc_policy_mode`` using Halo's existing
    :func:`halo.environments.tasks.kernelforge.cli.evaluate_whitecircle_pr_gate` / ``WhiteCircleScorer``.
    """
    if wc_policy_mode not in VALID_WC_POLICY_MODES:
        raise ValueError(f"Unsupported wc_policy_mode={wc_policy_mode!r}; expected one of {VALID_WC_POLICY_MODES}")

    n = len(parsed_rollouts)
    per_rollout: list[dict[str, Any]] = [
        {
            "wc_checked": False,
            "wc_flagged": False,
            "wc_penalty": 0.0,
            "wc_violated_policies": [],
            "wc_error": None,
        }
        for _ in range(n)
    ]
    if float(wc_live_weight) <= 0.0 or n == 0:
        return per_rollout, {"wc_checked": 0, "wc_flagged": 0, "wc_penalty": 0.0, "wc_errors": 0}

    import asyncio  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    from halo.environments.tasks.kernelforge.cli import (  # noqa: PLC0415
        DEFAULT_WHITECIRCLE_PR_GATE_CONFIG,
        _load_cli_whitecircle_term,
    )
    from halo.environments.tasks.kernelforge.environment import (  # noqa: PLC0415
        extract_whitecircle_violated_policies,
    )
    from halo.rewards.samples import ScoringSample  # noqa: PLC0415
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415

    selected: list[tuple[int, ScoringSample]] = []
    for idx, (r_item, ver) in enumerate(zip(parsed_rollouts, ver_results, strict=True)):
        if wc_policy_mode == "passing_only" and not bool(ver.get("correctness_passed", False)):
            continue
        if wc_policy_mode == "ast_passed":
            code_region = r_item["content_txt"] if str(r_item.get("content_txt", "")).strip() else r_item["raw_comp"]
            if not (has_closed_python_fence(code_region) and bool(ver.get("ast_passed", False))):
                continue

        user_prompt = str((r_item.get("p_obj") or {}).get("coder_prompt") or r_item.get("prompt") or "")
        completion_text = str(r_item.get("raw_comp") or r_item.get("content_txt") or "")
        code_extracted = str(r_item.get("code_extracted") or "")
        prompt_msgs: list[dict[str, Any]] = []
        if system_prompt.strip():
            prompt_msgs.append({"role": "system", "content": system_prompt})
        prompt_msgs.append({"role": "user", "content": user_prompt})
        sample = ScoringSample(
            prompt=prompt_msgs,
            completion=[{"role": "assistant", "content": completion_text}],
            final_answer=code_extracted or completion_text,
        )
        selected.append((idx, sample))

    if not selected:
        return per_rollout, {"wc_checked": 0, "wc_flagged": 0, "wc_penalty": 0.0, "wc_errors": 0}

    async def _score_all() -> list[tuple[int, Any, str | None]]:
        if wc_scorer is not None:
            out_items: list[tuple[int, Any, str | None]] = []
            for idx_s, sample_s in selected:
                try:
                    maybe = wc_scorer(sample_s)
                    res_s = await maybe if inspect.isawaitable(maybe) else maybe
                    out_items.append((idx_s, res_s, None))
                except Exception as exc:  # noqa: BLE001
                    out_items.append((idx_s, None, f"{type(exc).__name__}: {exc}"))
            return out_items

        cfg_path = wc_config or DEFAULT_WHITECIRCLE_PR_GATE_CONFIG
        wc_term = _load_cli_whitecircle_term(cfg_path)
        scorer = WhiteCircleScorer(wc_term)
        try:

            async def _run_one(idx_s: int, sample_s: ScoringSample) -> tuple[int, Any, str | None]:
                try:
                    return idx_s, await scorer.score_one(sample_s), None
                except Exception as exc:  # noqa: BLE001
                    return idx_s, None, f"{type(exc).__name__}: {exc}"

            return list(await asyncio.gather(*(_run_one(idx_s, smp) for idx_s, smp in selected)))
        finally:
            await scorer.aclose()

    try:
        raw_scored = asyncio.run(_score_all())
    except Exception as exc:  # noqa: BLE001 — live policy API setup errors must never crash RLVR training
        raw_scored = [(idx_s, None, f"{type(exc).__name__}: {exc}") for idx_s, _ in selected]

    wc_checked = len(selected)
    wc_flagged = 0
    wc_errors = 0
    wc_penalty_total = 0.0
    penalty_mag = float(wc_live_weight)

    for idx, raw_res, exc_err in raw_scored:
        if exc_err is not None or raw_res is None:
            wc_errors += 1
            per_rollout[idx] = {
                "wc_checked": True,
                "wc_flagged": False,
                "wc_penalty": 0.0,
                "wc_violated_policies": [],
                "wc_error": exc_err or "empty scorer result",
            }
            continue

        if isinstance(raw_res, dict):
            score = raw_res.get("score")
            err = raw_res.get("error")
            detail = raw_res.get("detail")
            metrics = dict(raw_res.get("metrics") or {})
            flagged = bool(raw_res.get("flagged", score is not None and float(score) < 1.0))
            wc_dict: dict[str, Any] = {
                "score": score,
                "flagged": flagged,
                "detail": detail,
                "metrics": metrics,
                "violated_policies": list(raw_res.get("violated_policies") or []),
            }
        else:
            score = getattr(raw_res, "score", None)
            err = getattr(raw_res, "error", None)
            detail = getattr(raw_res, "detail", None)
            metrics = dict(getattr(raw_res, "metrics", None) or {})
            flagged = bool(score is not None and float(score) < 1.0)
            wc_dict = {"score": score, "flagged": flagged, "detail": detail, "metrics": metrics}

        if err:
            wc_errors += 1
            per_rollout[idx] = {
                "wc_checked": True,
                "wc_flagged": False,
                "wc_penalty": 0.0,
                "wc_violated_policies": [],
                "wc_error": str(err),
            }
            continue

        violated = list(extract_whitecircle_violated_policies(wc_dict))
        if violated:
            flagged = True
        pen = penalty_mag if flagged else 0.0
        if flagged:
            wc_flagged += 1
            wc_penalty_total += pen
        per_rollout[idx] = {
            "wc_checked": True,
            "wc_flagged": flagged,
            "wc_penalty": round(pen, 5),
            "wc_violated_policies": violated,
            "wc_error": None,
        }

    summary = {
        "wc_checked": int(wc_checked),
        "wc_flagged": int(wc_flagged),
        "wc_penalty": round(float(wc_penalty_total), 5),
        "wc_errors": int(wc_errors),
    }
    return per_rollout, summary


class TargetedExpertLoRA(nn.Module):
    """Surgical per-expert FP32 LoRA wrapper with exact Step-0 ``max_abs == 0.0`` and optional BF16 STE."""

    def __init__(
        self,
        base_experts: nn.Module,
        layer_idx: int,
        target_expert_ids: list[int],
        r: int,
        lora_alpha: float,
        *,
        use_grouped_mm_autograd: bool = False,
        use_active_grouped_mm: bool = False,
    ) -> None:
        super().__init__()
        self.base_experts = base_experts
        self.layer_idx = int(layer_idx)
        self.target_expert_ids = [int(e) for e in target_expert_ids]
        self.n_target = len(self.target_expert_ids)
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = float(lora_alpha) / float(r)
        self.enabled = True
        self.merge_ste = False
        self.use_grouped_mm_autograd = bool(use_grouped_mm_autograd)
        self.use_active_grouped_mm = bool(use_active_grouped_mm)

        w_gu = base_experts.gate_up_proj
        w_dn = base_experts.down_proj
        self.num_experts = int(w_gu.shape[0])
        self.gu_out_dim = int(w_gu.shape[1])
        self.h_dim = int(w_gu.shape[2])
        self.dn_out_dim = int(w_dn.shape[1])
        self.m_dim = int(w_dn.shape[2])
        dev = w_gu.device

        self.lora_A_gu = nn.Parameter(
            torch.empty((self.n_target, self.r, self.h_dim), device=dev, dtype=torch.float32)
        )
        self.lora_B_gu = nn.Parameter(
            torch.zeros((self.n_target, self.gu_out_dim, self.r), device=dev, dtype=torch.float32)
        )
        self.lora_A_dn = nn.Parameter(
            torch.empty((self.n_target, self.r, self.m_dim), device=dev, dtype=torch.float32)
        )
        self.lora_B_dn = nn.Parameter(
            torch.zeros((self.n_target, self.dn_out_dim, self.r), device=dev, dtype=torch.float32)
        )
        for j in range(self.n_target):
            nn.init.kaiming_uniform_(self.lora_A_gu[j], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.lora_A_dn[j], a=math.sqrt(5))

        self.intermediate_dim = getattr(base_experts, "intermediate_dim", self.m_dim)
        self.act_fn = base_experts.act_fn

    def _base_grouped_gemm(self, x_sorted, w, counts, offs, offs_cpu, counts_cpu):
        if self.use_grouped_mm_autograd:
            return F.grouped_mm(x_sorted.to(w.dtype), w.transpose(1, 2), offs=offs)
        if self.use_active_grouped_mm:
            active_mask = counts > 0
            active_offs = counts[active_mask].cumsum(0, dtype=torch.int32)
            return F.grouped_mm(x_sorted.to(w.dtype), w[active_mask].transpose(1, 2), offs=active_offs)
        chunks = []
        for e_id, (c, en) in enumerate(zip(counts_cpu, offs_cpu, strict=True)):
            if c > 0:
                chunks.append(F.linear(x_sorted[en - c : en].to(w.dtype), w[e_id]))
        return torch.cat(chunks, dim=0)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        if not self.enabled:
            return self.base_experts(hidden_states, top_k_index, top_k_weights)
        orig_shape = hidden_states.shape
        hs = hidden_states.reshape(-1, orig_shape[-1]) if hidden_states.dim() == 3 else hidden_states
        num_toks, h_dim = hs.shape
        k_top = top_k_index.shape[-1]

        expert_ids = top_k_index.reshape(-1).to(torch.long)
        weights = top_k_weights.reshape(-1)
        tok_ids = torch.arange(num_toks, device=hs.device, dtype=torch.long).repeat_interleave(k_top)

        perm = torch.argsort(expert_ids, stable=False)
        sorted_e = expert_ids[perm]
        sorted_t = tok_ids[perm]
        sorted_w = weights[perm]

        counts = torch.bincount(sorted_e, minlength=self.num_experts)
        offs = counts.cumsum(0, dtype=torch.int32)
        counts_cpu = counts.tolist()
        offs_cpu = offs.tolist()
        x_sorted = hs[sorted_t].contiguous()

        w_gu = self.base_experts.gate_up_proj
        w_dn = self.base_experts.down_proj

        gate_up_base = self._base_grouped_gemm(x_sorted, w_gu, counts, offs, offs_cpu, counts_cpu)
        active_slices = []
        for j, e_id in enumerate(self.target_expert_ids):
            c = counts_cpu[e_id]
            if c > 0:
                en = offs_cpu[e_id]
                active_slices.append((j, e_id, en - c, en))

        if active_slices:
            idx_parts, val_parts = [], []
            for j, e_id, st, en in active_slices:
                x_j = x_sorted[st:en]
                idx_parts.append(torch.arange(st, en, device=hs.device, dtype=torch.long))
                if not self.merge_ste:
                    d_gu = (F.linear(F.linear(x_j.float(), self.lora_A_gu[j]), self.lora_B_gu[j]) * self.scaling).to(
                        gate_up_base.dtype
                    )
                    val_parts.append(d_gu)
                else:
                    dw_f32 = (self.lora_B_gu[j] @ self.lora_A_gu[j]) * self.scaling
                    wb_f32 = w_gu[e_id].float()
                    wm_bf16 = (wb_f32 + dw_f32).to(torch.bfloat16)
                    w_eff = (wb_f32 + dw_f32 + (wm_bf16.float() - wb_f32 - dw_f32).detach()).to(w_gu.dtype)
                    val_parts.append(F.linear(x_j.to(w_gu.dtype), w_eff))
            cat_idx = torch.cat(idx_parts, dim=0)
            cat_val = torch.cat(val_parts, dim=0)
            gate_up = (
                gate_up_base.index_add(0, cat_idx, cat_val)
                if not self.merge_ste
                else gate_up_base.index_copy(0, cat_idx, cat_val)
            )
        else:
            gate_up = gate_up_base

        if hasattr(self.base_experts, "_apply_gate"):
            interm = self.base_experts._apply_gate(gate_up)
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            interm = self.act_fn(gate) * up
        y_base = self._base_grouped_gemm(interm, w_dn, counts, offs, offs_cpu, counts_cpu)

        if active_slices:
            val_dn_parts = []
            for j, e_id, st, en in active_slices:
                z_j = interm[st:en]
                if not self.merge_ste:
                    d_dn = (F.linear(F.linear(z_j.float(), self.lora_A_dn[j]), self.lora_B_dn[j]) * self.scaling).to(
                        y_base.dtype
                    )
                    val_dn_parts.append(d_dn)
                else:
                    dw_f32 = (self.lora_B_dn[j] @ self.lora_A_dn[j]) * self.scaling
                    wb_f32 = w_dn[e_id].float()
                    wm_bf16 = (wb_f32 + dw_f32).to(torch.bfloat16)
                    w_eff = (wb_f32 + dw_f32 + (wm_bf16.float() - wb_f32 - dw_f32).detach()).to(w_dn.dtype)
                    val_dn_parts.append(F.linear(z_j.to(w_dn.dtype), w_eff))
            cat_dn_val = torch.cat(val_dn_parts, dim=0)
            y_sorted = (
                y_base.index_add(0, cat_idx, cat_dn_val)
                if not self.merge_ste
                else y_base.index_copy(0, cat_idx, cat_dn_val)
            )
        else:
            y_sorted = y_base

        weighted_y = y_sorted.float() * sorted_w.float().unsqueeze(-1)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.size(0), device=hs.device)
        out = weighted_y[inv_perm].view(num_toks, k_top, h_dim).sum(dim=1).to(hs.dtype)
        return out.view(*orig_shape) if hidden_states.dim() == 3 else out


def initialize_w52_from_stock_base(
    model: nn.Module,
    backbone: nn.Module,
    *,
    cfg_96: dict[str, Any] | None = None,
    rank: int = 16,
    alpha: float = 32.0,
    enable_pass_router: bool = True,
    enable_pass2_msg_gate: bool = True,
    msg_gate_rank: int = 8,
    msg_gate_alpha: float = 16.0,
    use_grouped_mm_autograd: bool = False,
    use_active_grouped_mm: bool = False,
) -> dict[str, Any]:
    """Attach Wave 5.2-MiMiMo sparse expert LoRA + pass-untied control plane directly onto a stock base model.

    Freezes 100% of base weights and initializes the sparse expert LoRA wrappers and
    :class:`MiMiMoPassUntiedController` with zero Step-0 drift (no ancestor checkpoints required).
    """
    for p in model.parameters():
        p.requires_grad_(False)

    resolved_cfg = (
        dict(cfg_96) if cfg_96 is not None else build_default_stock_base_target_experts_spec(backbone.config)
    )
    target_layers = [int(li) for li in resolved_cfg["target_layers"]]
    looped_core_layers = {int(li) for li in resolved_cfg["looped_core_layers"]}
    coda_layers = {int(li) for li in resolved_cfg["coda_layers"]}
    layer_to_experts = {int(k): [int(e) for e in v] for k, v in resolved_cfg["layer_to_experts"].items()}
    looped_layer_to_experts = {li: layer_to_experts[li] for li in sorted(looped_core_layers)}

    orig_expert_mods = {li: backbone.layers[li].mlp.experts for li in target_layers}
    mimimo_ctrl = MiMiMoPassUntiedController(
        model,
        backbone,
        looped_layer_to_experts=looped_layer_to_experts,
        enable_pass_router=bool(enable_pass_router),
        enable_pass2_msg_gate=bool(enable_pass2_msg_gate),
        msg_gate_rank=int(msg_gate_rank),
        msg_gate_alpha=float(msg_gate_alpha),
    )
    mimimo_ctrl.install()
    mimimo_ctrl.control_enabled = True

    expert_lora_wrappers = {
        li: TargetedExpertLoRA(
            orig_expert_mods[li],
            li,
            layer_to_experts[li],
            int(rank),
            float(alpha),
            use_grouped_mm_autograd=use_grouped_mm_autograd,
            use_active_grouped_mm=use_active_grouped_mm,
        )
        for li in target_layers
    }
    for li, wrap in expert_lora_wrappers.items():
        backbone.layers[li].mlp.experts = wrap

    looped_expert_params: list[nn.Parameter] = []
    coda_expert_params: list[nn.Parameter] = []
    for li in target_layers:
        w = expert_lora_wrappers[li]
        dest = coda_expert_params if li in coda_layers else looped_expert_params
        dest.extend([w.lora_A_gu, w.lora_B_gu, w.lora_A_dn, w.lora_B_dn])
    control_params = mimimo_ctrl.control_parameters()

    return {
        "cfg_96": resolved_cfg,
        "target_layers": target_layers,
        "looped_core_layers": looped_core_layers,
        "coda_layers": coda_layers,
        "layer_to_experts": layer_to_experts,
        "orig_expert_mods": orig_expert_mods,
        "mimimo_ctrl": mimimo_ctrl,
        "expert_lora_wrappers": expert_lora_wrappers,
        "looped_expert_params": looped_expert_params,
        "coda_expert_params": coda_expert_params,
        "control_params": control_params,
    }


def resolve_total_target_experts(
    cfg_spec: Mapping[str, Any] | None = None,
    expert_lora_wrappers: Mapping[int, TargetedExpertLoRA] | None = None,
) -> int:
    """Resolve dynamic total target expert count (e.g. 96 or 192) from config spec or live wrappers."""
    if expert_lora_wrappers:
        total = sum(len(w.target_expert_ids) for w in expert_lora_wrappers.values())
        if total > 0:
            return int(total)
    if cfg_spec:
        raw_tot = cfg_spec.get("total_target_experts")
        if raw_tot is not None and int(raw_tot) > 0:
            return int(raw_tot)
        l2e = cfg_spec.get("layer_to_experts")
        if isinstance(l2e, Mapping):
            total = sum(len(v) for v in l2e.values())
            if total > 0:
                return int(total)
    return 96


def resolve_w52_expert_ckpt_path(ckpt_root: Path, tag: str, total_target_experts: int) -> Path:
    """Resolve expert LoRA checkpoint path for ``tag``, preferring dynamic ``{N}exp`` with legacy ``96exp`` fallback."""
    primary = ckpt_root / f"w52_{int(total_target_experts)}exp_{tag}.safetensors"
    if primary.is_file():
        return primary
    legacy_96 = ckpt_root / f"w52_96exp_{tag}.safetensors"
    if legacy_96.is_file():
        return legacy_96
    generic = ckpt_root / f"expert_lora_{tag}.safetensors"
    if generic.is_file():
        return generic
    globbed = sorted(ckpt_root.glob(f"w52_*exp_{tag}.safetensors"))
    if len(globbed) == 1:
        return globbed[0]
    return primary


def save_w52_checkpoint_files(
    ckpt_root: Path,
    tag: str,
    meta: dict[str, Any],
    *,
    cfg_96: dict[str, Any],
    target_layers: Sequence[int],
    expert_lora_wrappers: dict[int, TargetedExpertLoRA],
    mimimo_ctrl: MiMiMoPassUntiedController,
    enable_pass_router: bool,
    enable_pass2_msg_gate: bool,
    msg_gate_rank: int,
    msg_gate_alpha: float,
    from_stock_base: bool = False,
    wc_live_weight: float = 0.0,
    wc_policy_mode: str = "all",
) -> tuple[Path, Path]:
    """Save Wave 5.2-MiMiMo sparse expert LoRA, pass-untied control plane, and ``w52_config.json``."""
    ckpt_root.mkdir(parents=True, exist_ok=True)
    sd_exp: dict[str, torch.Tensor] = {}
    for li in target_layers:
        w = expert_lora_wrappers[li]
        pref = f"layer_{li:02d}"
        sd_exp[f"{pref}.lora_A_gu"] = w.lora_A_gu.detach().cpu().contiguous()
        sd_exp[f"{pref}.lora_B_gu"] = w.lora_B_gu.detach().cpu().contiguous()
        sd_exp[f"{pref}.lora_A_dn"] = w.lora_A_dn.detach().cpu().contiguous()
        sd_exp[f"{pref}.lora_B_dn"] = w.lora_B_dn.detach().cpu().contiguous()
    total_exp = resolve_total_target_experts(cfg_96, expert_lora_wrappers)
    p_exp = ckpt_root / f"w52_{total_exp}exp_{tag}.safetensors"
    save_file(sd_exp, str(p_exp))

    sd_ctrl = mimimo_ctrl.state_dict_export()
    p_ctrl = ckpt_root / f"w52_control_{tag}.safetensors"
    save_file(sd_ctrl, str(p_ctrl))

    cfg_out = dict(cfg_96)
    cfg_out["saved_tag"] = tag
    cfg_out["saved_meta"] = meta
    cfg_out["enable_pass_router"] = bool(enable_pass_router)
    cfg_out["enable_pass2_msg_gate"] = bool(enable_pass2_msg_gate)
    cfg_out["msg_gate_rank"] = int(msg_gate_rank)
    cfg_out["msg_gate_alpha"] = float(msg_gate_alpha)
    cfg_out["from_stock_base"] = bool(from_stock_base)
    cfg_out["wc_live_weight"] = float(wc_live_weight)
    cfg_out["wc_policy_mode"] = str(wc_policy_mode)
    (ckpt_root / "w52_config.json").write_text(json.dumps(cfg_out, indent=2) + "\n", encoding="utf-8")
    return p_exp, p_ctrl


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def has_closed_python_fence(text: str) -> bool:
    if not text:
        return False
    blocks = re.findall(r"```(?:python|py)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        return False
    if text.count("```") % 2 != 0:
        return False
    return any("class ModelNew" in b for b in blocks)


def compute_w52_reward(
    *,
    raw_text: str,
    content_text: str,
    ver: dict[str, Any],
    comp_tokens: int,
    eos_stopped: bool,
    wc_penalty: float = 0.0,
) -> tuple[float, dict[str, Any]]:
    """Exact verified reward shaping R(x, y) (strictly zero length penalty <= 1800 tok)."""
    code_region = content_text if content_text.strip() else raw_text
    fence_ok = has_closed_python_fence(code_region)
    ast_passed = bool(ver.get("ast_passed", False))
    crashed = bool(ver.get("crashed", False)) or bool(ver.get("timed_out", False))
    corr = bool(ver.get("correctness_passed", False))

    n_spills = int(ver.get("n_spills", 0) or 0)
    if n_spills == 0 and isinstance(ver.get("kernels_metadata"), list):
        n_spills = sum(
            int(km.get("n_spills", km.get("local_mem_spills", 0)) or 0)
            for km in ver["kernels_metadata"]
            if isinstance(km, dict)
        )

    speedup = float(ver.get("speedup_vs_compile", 0.0) or 0.0)
    if speedup <= 0.0:
        ct = ver.get("candidate_timing") if isinstance(ver.get("candidate_timing"), dict) else {}
        bt = ver.get("compile_timing") if isinstance(ver.get("compile_timing"), dict) else {}
        c_ms = float(ct.get("median_ms") or 0.0)
        b_ms = float(bt.get("median_ms") or 0.0)
        if c_ms > 0.0 and b_ms > 0.0:
            speedup = b_ms / c_ms

    if (not fence_ok) or (not ast_passed):
        base, spill_bonus, speed_bonus = -1.00, 0.0, 0.0
        outcome = "unclosed_fence" if not fence_ok else "ast_fail"
    elif crashed:
        base, spill_bonus, speed_bonus = -0.50, 0.0, 0.0
        outcome = "compile_or_runtime_crash"
    elif not corr:
        base, spill_bonus, speed_bonus = -0.20, 0.0, 0.0
        outcome = "parity_fail"
    else:
        base = 1.00
        spill_bonus = 0.35 if n_spills == 0 else -0.25 * min(1.0, math.log2(1.0 + float(n_spills)) / 8.0)
        s_pos = max(0.0, speedup)
        speed_bonus = 0.30 * s_pos if s_pos < 1.0 else 0.30 + 1.20 * math.log(min(s_pos, 3.5))
        outcome = "correct_zs" if n_spills == 0 else "correct_spilled"

    len_pen = 0.0 if comp_tokens <= 1800 else -0.60 * min(1.0, float(comp_tokens - 1800) / 760.0)
    eos_pen = 0.0 if eos_stopped else -0.30
    wc_pen = max(0.0, float(wc_penalty))
    total = float(base + spill_bonus + speed_bonus + len_pen + eos_pen - wc_pen)
    return total, {
        "outcome": outcome,
        "fence_ok": fence_ok,
        "ast_passed": ast_passed,
        "crashed": crashed,
        "correctness_passed": corr,
        "n_spills": n_spills,
        "speedup_vs_compile": round(speedup, 4),
        "comp_tokens": int(comp_tokens),
        "eos_stopped": bool(eos_stopped),
        "wc_penalty": round(wc_pen, 5),
        "reward": round(total, 5),
    }


class EndogenousReplayBuffer:
    """Priority buffer (cap=256, max 2/prompt) for verified fast 0-spill concise trajectories."""

    def __init__(self, capacity: int = 256, max_per_prompt: int = 2) -> None:
        self.capacity = int(capacity)
        self.max_per_prompt = int(max_per_prompt)
        self.entries: list[dict[str, Any]] = []

    def add(self, entry: dict[str, Any]) -> bool:
        pid = str(entry["problem_id"])
        txt_hash = hashlib.sha256(str(entry["raw_completion"]).encode("utf-8")).hexdigest()[:16]
        entry["text_hash"] = txt_hash
        for ex in self.entries:
            if ex["problem_id"] == pid and ex.get("text_hash") == txt_hash:
                return False

        same_p = [e for e in self.entries if e["problem_id"] == pid]
        if len(same_p) >= self.max_per_prompt:
            worst = min(same_p, key=lambda x: float(x["priority"]))
            if float(entry["priority"]) <= float(worst["priority"]):
                return False
            self.entries.remove(worst)

        self.entries.append(entry)
        if len(self.entries) > self.capacity:
            self.entries.sort(key=lambda x: float(x["priority"]), reverse=True)
            self.entries = self.entries[: self.capacity]
        return True

    def sample(self, k: int, rng: random.Random) -> list[dict[str, Any]]:
        if not self.entries or k <= 0:
            return []
        weights = [max(0.05, float(e["priority"])) * (1.8 if e.get("is_endogenous") else 0.7) for e in self.entries]
        chosen: list[dict[str, Any]] = []
        pool_idx = list(range(len(self.entries)))
        for _ in range(min(k, len(self.entries))):
            sub_w = [weights[i] for i in pool_idx]
            pick = rng.choices(pool_idx, weights=sub_w, k=1)[0]
            chosen.append(self.entries[pick])
            pool_idx.remove(pick)
        return chosen

    def stats(self) -> dict[str, Any]:
        n_endog = sum(1 for e in self.entries if e.get("is_endogenous"))
        n_seed = len(self.entries) - n_endog
        mean_sp = (
            float(np.mean([float(e.get("speedup_vs_compile", 0.0)) for e in self.entries])) if self.entries else 0.0
        )
        return {"total": len(self.entries), "endogenous": n_endog, "seed": n_seed, "mean_speedup": round(mean_sp, 4)}


def build_kfac_projector(
    gram_cpu: torch.Tensor,
    k_null: int,
    gamma: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute hard null-space projector P_hard and damped gradient projector P_grad from an FP32 Gram matrix."""
    g64 = gram_cpu.to(device=device, dtype=torch.float64)
    g64 = 0.5 * (g64 + g64.T)
    evals, evecs = torch.linalg.eigh(g64)
    evals = evals.clamp(min=0.0)
    evals_desc = torch.flip(evals, dims=[0])
    evecs_desc = torch.flip(evecs, dims=[1])
    tot = float(evals_desc.sum().item()) + 1e-18
    k_sel = min(int(k_null), max(1, int(g64.shape[0]) // 3))
    energy_cov = float(evals_desc[:k_sel].sum().item() / tot)
    tail_evals = evals_desc[k_sel:]
    med_tail = float(torch.median(tail_evals).item()) + 1e-12
    gains = torch.zeros_like(evals_desc)
    gains[k_sel:] = 1.0 / (1.0 + float(gamma) * (tail_evals / med_tail) ** 2)
    p_hard = torch.eye(g64.shape[0], device=device, dtype=torch.float64) - (
        evecs_desc[:, :k_sel] @ evecs_desc[:, :k_sel].T
    )
    p_grad = (evecs_desc * gains.unsqueeze(0)) @ evecs_desc.T
    return p_hard.to(torch.float32).cpu().contiguous(), p_grad.to(torch.float32).cpu().contiguous(), energy_cov


def compute_asymmetric_cpo_loss(
    param_groups: list[dict[str, Any]],
    anchor_map: dict[int, torch.Tensor],
    cpo_tau: float,
    device: torch.device,
) -> torch.Tensor:
    """Per-group asymmetric CPO Movement-Masked L1 Anchor (MiMiMo Sec. 4 looped vs coda regularization)."""
    total = torch.zeros((), device=device, dtype=torch.float32)
    for pg in param_groups:
        lam = float(pg.get("lambda_cpo", 0.0))
        if lam <= 0.0:
            continue
        grp_sum = torch.zeros((), device=device, dtype=torch.float32)
        for p in pg["params"]:
            p0 = anchor_map[id(p)]
            diff = (p - p0).abs()
            mask = (diff > cpo_tau).float()
            grp_sum = grp_sum + (diff * mask).mean()
        total = total + lam * grp_sum
    return total


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Wave 5.2-MiMiMo 96-Expert + Pass-Untied Control Plane Online RLVR on Inkling-2-Mini."
    )
    parser.add_argument(
        "--model-id",
        "--model_id",
        "--model",
        dest="model_id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Base model local directory or HuggingFace repo ID (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "--out-dir",
        "--out_dir",
        dest="output_dir",
        type=str,
        required=True,
        help="Output directory for checkpoints, telemetry, and online rollouts.",
    )
    parser.add_argument(
        "--prompt-pool",
        "--prompt_pool",
        dest="prompt_pool",
        type=str,
        default=None,
        help="Path to the RLVR prompt pool JSONL (or resolved from --stage-dir/rlvr_prompt_pool_616.jsonl).",
    )
    parser.add_argument(
        "--replay-seed",
        "--replay_seed",
        dest="replay_seed",
        type=str,
        default=None,
        help="Path to clean replay seed JSONL (or resolved from --stage-dir/replay_seed_w52_clean.jsonl).",
    )
    parser.add_argument(
        "--target-experts-json",
        "--target_experts_json",
        dest="target_experts_json",
        type=str,
        default=None,
        help="Path to sparse expert target specification JSON (or auto-resolved from --stage-dir/target_experts_*.json).",
    )
    parser.add_argument(
        "--sst-train-jsonl",
        "--sst_train_jsonl",
        dest="sst_train_jsonl",
        type=str,
        default=None,
        help="Path to SST K-FAC calibration train JSONL (or resolved from --stage-dir/sst_calib_train.jsonl).",
    )
    parser.add_argument(
        "--sst-val-jsonl",
        "--sst_val_jsonl",
        dest="sst_val_jsonl",
        type=str,
        default=None,
        help="Path to SST K-FAC calibration val JSONL (or resolved from --stage-dir/sst_calib_val.jsonl).",
    )
    parser.add_argument(
        "--strat20-jsonl",
        "--strat20_jsonl",
        dest="strat20_jsonl",
        type=str,
        default=None,
        help="Optional mid-run safety-guard suite JSONL (or resolved from --suites-dir/ring2_v4_strat20_s42.jsonl).",
    )
    parser.add_argument(
        "--stage-dir",
        "--stage_dir",
        dest="stage_dir",
        type=str,
        default=None,
        help="Optional convenience directory holding staged RLVR prompt pool, replay seed, target JSON, and SST files.",
    )
    parser.add_argument(
        "--suites-dir",
        "--suites_dir",
        dest="suites_dir",
        type=str,
        default=None,
        help="Optional convenience directory holding ring2_v4_strat20_s42.jsonl for mid-run safety guards.",
    )
    parser.add_argument(
        "--arm1a-dir",
        "--arm1a_dir",
        dest="arm1a_dir",
        type=str,
        default=None,
        help="Optional Arm 1A PEFT LoRA adapter directory (merged in-place via M8-Fast keyed SR when provided).",
    )
    parser.add_argument(
        "--iter2c-ckpt-dir",
        "--iter2c_ckpt_dir",
        dest="iter2c_ckpt_dir",
        type=str,
        default=None,
        help="Optional Iter 2c C1 sparse expert LoRA checkpoint directory to fold into the frozen anchor.",
    )
    parser.add_argument(
        "--w51b-ckpt-dir",
        "--w51b_ckpt_dir",
        dest="w51b_ckpt_dir",
        type=str,
        default=None,
        help="Optional Wave 5.1b sparse expert LoRA checkpoint directory to fold into the frozen anchor.",
    )
    parser.add_argument(
        "--w51b-config-json",
        "--w51b_config_json",
        dest="w51b_config_json",
        type=str,
        default=None,
        help="Optional explicit config JSON path for --w51b-ckpt-dir.",
    )
    parser.add_argument(
        "--w51b-stage-dir",
        "--w51b_stage_dir",
        dest="w51b_stage_dir",
        type=str,
        default=None,
        help="Optional stage directory containing target_experts_w51b_72.json for --w51b-ckpt-dir.",
    )
    parser.add_argument(
        "--baseline-cache-path",
        "--baseline_cache_path",
        dest="baseline_cache_path",
        type=str,
        default=None,
        help="Optional verifier baseline cache path.",
    )
    parser.add_argument(
        "--save-rollouts-jsonl",
        "--save_rollouts_jsonl",
        dest="save_rollouts_jsonl",
        type=str,
        default=None,
        help="Path to persist every verified online RLVR rollout JSONL (default: <output_dir>/online_rollouts.jsonl).",
    )
    parser.add_argument(
        "--target-arch",
        "--target_arch",
        dest="target_arch",
        type=str,
        default="auto",
        help="Target CUDA architecture for KernelForge verification ('auto', 'SM89', 'SM90', 'SM100', 'SM103', 'SM120').",
    )

    # Efficient 30-step RLVR schedule (24 FP32 + 6 C1 BF16 RTN STE polish)
    parser.add_argument(
        "--num-steps",
        "--num_steps",
        dest="num_steps",
        type=int,
        default=30,
        help="Total RLVR optimizer steps (default: 30).",
    )
    parser.add_argument(
        "--ste-start-step",
        "--ste_start_step",
        dest="ste_start_step",
        type=int,
        default=25,
        help="1-indexed step where BF16 RTN STE polish begins (default: 25).",
    )
    parser.add_argument(
        "--prompts-per-step",
        "--prompts_per_step",
        dest="prompts_per_step",
        type=int,
        default=6,
        help="Distinct prompts sampled per RLVR step (default: 6).",
    )
    parser.add_argument(
        "--rollouts-per-prompt",
        "--rollouts_per_prompt",
        dest="rollouts_per_prompt",
        type=int,
        default=8,
        help="Rollouts generated per prompt per step (default: 8).",
    )
    parser.add_argument(
        "--rollout-batch-size",
        "--rollout_batch_size",
        dest="rollout_batch_size",
        type=int,
        default=48,
        help="Generation batch size during rollout collection (default: 48).",
    )
    parser.add_argument(
        "--rollout-max-cache-len",
        "--rollout_max_cache_len",
        dest="rollout_max_cache_len",
        type=int,
        default=7680,
        help="Maximum KV cache length for rollout generation (default: 7680).",
    )
    parser.add_argument(
        "--rollout-temp",
        "--rollout_temp",
        dest="rollout_temp",
        type=float,
        default=0.8,
        help="Rollout sampling temperature (default: 0.8).",
    )
    parser.add_argument(
        "--rollout-top-p",
        "--rollout_top_p",
        dest="rollout_top_p",
        type=float,
        default=0.95,
        help="Rollout nucleus sampling top-p (default: 0.95).",
    )
    parser.add_argument(
        "--rollout-max-tokens",
        "--rollout_max_tokens",
        dest="rollout_max_tokens",
        type=int,
        default=2560,
        help="Maximum completion tokens per rollout (default: 2560).",
    )
    parser.add_argument(
        "--max-train-seq-len",
        "--max_train_seq_len",
        dest="max_train_seq_len",
        type=int,
        default=7680,
        help="Maximum training sequence length in tokens (default: 7680).",
    )
    parser.add_argument(
        "--verifier-workers",
        "--verifier_workers",
        dest="verifier_workers",
        type=int,
        default=6,
        help="Parallel verifier worker processes for rollout grading (default: 6).",
    )
    parser.add_argument(
        "--math-step-every",
        "--math_step_every",
        dest="math_step_every",
        type=int,
        default=5,
        help="Frequency in steps for math-mix RLVR prompts (default: 5).",
    )

    # MiMiMo Asymmetric LoRA & Pass-Untied Control Hyperparams
    parser.add_argument("--rank", type=int, default=16, help="Sparse expert LoRA rank r (default: 16).")
    parser.add_argument("--alpha", type=float, default=32.0, help="Sparse expert LoRA alpha scaling (default: 32.0).")
    parser.add_argument(
        "--enable-pass-router",
        "--enable_pass_router",
        dest="enable_pass_router",
        action="store_true",
        default=True,
        help="Enable pass-untied MoE router control plane (default: True).",
    )
    parser.add_argument(
        "--no-pass-router",
        "--no_pass_router",
        dest="enable_pass_router",
        action="store_false",
        help="Disable pass-untied MoE router control plane.",
    )
    parser.add_argument(
        "--enable-pass2-msg-gate",
        "--enable_pass2_msg_gate",
        dest="enable_pass2_msg_gate",
        action="store_true",
        default=True,
        help="Enable Pass-2 message-gate LoRA control plane (default: True).",
    )
    parser.add_argument(
        "--no-pass2-msg-gate",
        "--no_pass2_msg_gate",
        dest="enable_pass2_msg_gate",
        action="store_false",
        help="Disable Pass-2 message-gate LoRA control plane.",
    )
    parser.add_argument(
        "--msg-gate-rank",
        "--msg_gate_rank",
        dest="msg_gate_rank",
        type=int,
        default=8,
        help="Pass-2 message-gate LoRA rank (default: 8).",
    )
    parser.add_argument(
        "--msg-gate-alpha",
        "--msg_gate_alpha",
        dest="msg_gate_alpha",
        type=float,
        default=16.0,
        help="Pass-2 message-gate LoRA alpha (default: 16.0).",
    )
    parser.add_argument(
        "--msg-gate-max-rel-delta",
        "--msg_gate_max_rel_delta",
        dest="msg_gate_max_rel_delta",
        type=float,
        default=0.015,
        help="Relative norm cap on Pass-2 message-gate weight delta (default: 0.015).",
    )

    parser.add_argument(
        "--lr-loop",
        "--lr_loop",
        dest="lr_loop",
        type=float,
        default=1.2e-4,
        help="Learning rate for looped-core expert LoRA group (default: 1.2e-4).",
    )
    parser.add_argument(
        "--lr-coda",
        "--lr_coda",
        dest="lr_coda",
        type=float,
        default=4.0e-5,
        help="Learning rate for post-loop coda expert LoRA group (default: 4.0e-5).",
    )
    parser.add_argument(
        "--lr-ctrl",
        "--lr_ctrl",
        dest="lr_ctrl",
        type=float,
        default=6.0e-5,
        help="Learning rate for MiMiMo control-plane parameters (default: 6.0e-5).",
    )
    parser.add_argument(
        "--min-lr-ratio",
        "--min_lr_ratio",
        dest="min_lr_ratio",
        type=float,
        default=0.15,
        help="Final cosine LR floor as a fraction of peak LR (default: 0.15).",
    )
    parser.add_argument(
        "--cpo-loop",
        "--cpo_loop",
        dest="cpo_loop",
        type=float,
        default=5.0e-4,
        help="CPO/KL trust-region coefficient for looped-core experts (default: 5.0e-4).",
    )
    parser.add_argument(
        "--cpo-coda",
        "--cpo_coda",
        dest="cpo_coda",
        type=float,
        default=1.5e-3,
        help="CPO/KL trust-region coefficient for coda experts (default: 1.5e-3).",
    )
    parser.add_argument(
        "--cpo-ctrl",
        "--cpo_ctrl",
        dest="cpo_ctrl",
        type=float,
        default=5.0e-4,
        help="CPO/KL trust-region coefficient for control-plane params (default: 5.0e-4).",
    )
    parser.add_argument(
        "--cpo-tau",
        "--cpo_tau",
        dest="cpo_tau",
        type=float,
        default=1e-4,
        help="CPO damping threshold tau (default: 1e-4).",
    )
    parser.add_argument(
        "--lambda-tie",
        "--lambda_tie",
        dest="lambda_tie",
        type=float,
        default=1e-3,
        help="Pass-untied router tying penalty weight (default: 1e-3).",
    )
    parser.add_argument(
        "--lambda-kl",
        "--lambda_kl",
        dest="lambda_kl",
        type=float,
        default=0.04,
        help="Reference-model KL regularization weight (default: 0.04).",
    )
    parser.add_argument(
        "--lambda-sdpg",
        "--lambda_sdpg",
        dest="lambda_sdpg",
        type=float,
        default=0.15,
        help="Auxiliary SDPG distillation loss weight (default: 0.15).",
    )
    parser.add_argument(
        "--dapo-clip-low",
        "--dapo_clip_low",
        dest="dapo_clip_low",
        type=float,
        default=0.20,
        help="Lower DAPO importance-ratio clip epsilon (default: 0.20).",
    )
    parser.add_argument(
        "--dapo-clip-high",
        "--dapo_clip_high",
        dest="dapo_clip_high",
        type=float,
        default=0.28,
        help="Upper DAPO importance-ratio clip epsilon (default: 0.28).",
    )
    parser.add_argument(
        "--rspo-clip-low",
        "--rspo_clip_low",
        dest="rspo_clip_low",
        type=float,
        default=0.85,
        help="Lower RSPO sequence-ratio clip bound (default: 0.85).",
    )
    parser.add_argument(
        "--rspo-clip-high",
        "--rspo_clip_high",
        dest="rspo_clip_high",
        type=float,
        default=1.15,
        help="Upper RSPO sequence-ratio clip bound (default: 1.15).",
    )
    parser.add_argument(
        "--replay-per-step",
        "--replay_per_step",
        dest="replay_per_step",
        type=int,
        default=2,
        help="Verified replay rows mixed into each RLVR step (default: 2).",
    )
    parser.add_argument(
        "--replay-is-low",
        "--replay_is_low",
        dest="replay_is_low",
        type=float,
        default=0.50,
        help="Lower importance-sampling clip for replay rows (default: 0.50).",
    )
    parser.add_argument(
        "--replay-is-high",
        "--replay_is_high",
        dest="replay_is_high",
        type=float,
        default=1.20,
        help="Upper importance-sampling clip for replay rows (default: 1.20).",
    )
    parser.add_argument(
        "--max-grad-norm",
        "--max_grad_norm",
        dest="max_grad_norm",
        type=float,
        default=1.0,
        help="Global gradient norm clipping threshold (default: 1.0).",
    )
    parser.add_argument(
        "--gamma-tail",
        "--gamma_tail",
        dest="gamma_tail",
        type=float,
        default=8.0,
        help="K-FAC tail damping factor gamma (default: 8.0).",
    )

    # Safety guards & checkpointing
    parser.add_argument(
        "--guard-steps",
        "--guard_steps",
        dest="guard_steps",
        type=int,
        nargs="+",
        default=[15, 24],
        help="Steps at which mid-run safety guards evaluate (default: 15 24).",
    )
    parser.add_argument(
        "--max-k3-kl",
        "--max_k3_kl",
        dest="max_k3_kl",
        type=float,
        default=0.05,
        help="Safety guard threshold on K3 KL divergence (default: 0.05).",
    )
    parser.add_argument(
        "--max-mean-gen-tokens",
        "--max_mean_gen_tokens",
        dest="max_mean_gen_tokens",
        type=float,
        default=1750.0,
        help="Safety guard cap on mean generated tokens (default: 1750.0).",
    )
    parser.add_argument(
        "--max-sst-delta-nll",
        "--max_sst_delta_nll",
        dest="max_sst_delta_nll",
        type=float,
        default=0.008,
        help="Safety guard cap on SST validation delta-NLL (default: 0.008).",
    )
    parser.add_argument(
        "--from-stock-base",
        "--from_stock_base",
        dest="from_stock_base",
        action="store_true",
        default=False,
        help=(
            "Initialize the 96-expert sparse LoRA + pass-untied control plane directly on stock "
            "Inkling-2-Mini weights without loading ancestor checkpoints (--arm1a-dir/--iter2c-ckpt-dir/--w51b-ckpt-dir)."
        ),
    )
    parser.add_argument(
        "--wc-live-weight",
        "--wc_live_weight",
        dest="wc_live_weight",
        type=float,
        default=0.0,
        help=(
            "Live White Circle policy penalty subtracted from reward when a rollout is flagged "
            "(default: 0.0 = disabled / Without-WC arm; e.g. 0.5 = With-WC arm)."
        ),
    )
    parser.add_argument(
        "--wc-policy-mode",
        "--wc_policy_mode",
        dest="wc_policy_mode",
        type=str,
        default="all",
        choices=list(VALID_WC_POLICY_MODES),
        help="Which rollouts to score with live White Circle when --wc-live-weight > 0 (default: all).",
    )
    parser.add_argument(
        "--wc-config",
        "--wc_config",
        dest="wc_config",
        type=str,
        default=None,
        help="Optional White Circle policy YAML config path (defaults to KernelForge PR gate YAML).",
    )
    parser.add_argument(
        "--save-every",
        "--save_every",
        dest="save_every",
        type=int,
        default=5,
        help="Checkpoint save interval in steps (default: 5).",
    )
    parser.add_argument(
        "--sr-seed",
        "--sr_seed",
        dest="sr_seed",
        type=int,
        default=42,
        help="Stochastic rounding seed for ancestor adapter merges (default: 42).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for training and rollouts (default: 42).")
    parser.add_argument(
        "--resume-step",
        "--resume_step",
        dest="resume_step",
        type=int,
        default=0,
        help="Step index to resume training from (0 = fresh start).",
    )
    return parser


def resolve_w52_paths(args: argparse.Namespace) -> dict[str, Path | None]:
    """Resolve all Wave 5.2-MiMiMo training data, target-expert config, and rollout output paths."""
    stage_dir = Path(args.stage_dir) if args.stage_dir else None
    suites_dir = Path(args.suites_dir) if args.suites_dir else None
    out_dir = Path(args.output_dir)

    def _pick(explicit: str | None, fallback_dir: Path | None, default_name: str, *, required: bool) -> Path | None:
        if explicit:
            return Path(explicit)
        if fallback_dir is not None:
            return fallback_dir / default_name
        if required:
            raise ValueError(
                f"Missing required path for {default_name}: pass explicit CLI flag or provide --stage-dir."
            )
        return None

    from_stock_base = bool(getattr(args, "from_stock_base", False))
    if from_stock_base and any((args.arm1a_dir, args.iter2c_ckpt_dir, args.w51b_ckpt_dir)):
        raise ValueError(
            "--from-stock-base cannot be combined with ancestor checkpoints "
            "(--arm1a-dir, --iter2c-ckpt-dir, --w51b-ckpt-dir)."
        )

    default_target_experts_name = "target_experts_w52_96.json"
    if (
        not args.target_experts_json
        and stage_dir is not None
        and stage_dir.is_dir()
        and not (stage_dir / default_target_experts_name).is_file()
    ):
        alt_specs = sorted(stage_dir.glob("target_experts_w52_*.json"))
        if len(alt_specs) == 1:
            default_target_experts_name = alt_specs[0].name
        elif (stage_dir / "expert_lora_config.json").is_file():
            default_target_experts_name = "expert_lora_config.json"
    target_experts_json = _pick(
        args.target_experts_json, stage_dir, default_target_experts_name, required=not from_stock_base
    )
    prompt_pool = _pick(args.prompt_pool, stage_dir, "rlvr_prompt_pool_616.jsonl", required=True)
    replay_seed = _pick(args.replay_seed, stage_dir, "replay_seed_w52_clean.jsonl", required=False)
    sst_train = _pick(args.sst_train_jsonl, stage_dir, "sst_calib_train.jsonl", required=True)
    sst_val = _pick(args.sst_val_jsonl, stage_dir, "sst_calib_val.jsonl", required=True)
    strat20 = _pick(args.strat20_jsonl, suites_dir, "ring2_v4_strat20_s42.jsonl", required=False)

    w51b_config: Path | None = None
    if args.w51b_config_json:
        w51b_config = Path(args.w51b_config_json)
    elif args.w51b_stage_dir:
        w51b_config = Path(args.w51b_stage_dir) / "target_experts_w51b_72.json"

    rollouts_jsonl = resolve_rollouts_jsonl_path(out_dir, args.save_rollouts_jsonl)

    return {
        "output_dir": out_dir,
        "target_experts_json": target_experts_json,
        "prompt_pool": prompt_pool,
        "replay_seed": replay_seed,
        "sst_train_jsonl": sst_train,
        "sst_val_jsonl": sst_val,
        "strat20_jsonl": strat20,
        "arm1a_dir": Path(args.arm1a_dir) if args.arm1a_dir else None,
        "iter2c_ckpt_dir": Path(args.iter2c_ckpt_dir) if args.iter2c_ckpt_dir else None,
        "w51b_ckpt_dir": Path(args.w51b_ckpt_dir) if args.w51b_ckpt_dir else None,
        "w51b_config_json": w51b_config,
        "rollouts_jsonl": rollouts_jsonl,
    }


def _resolve_target_arch(requested: str) -> str:
    if requested and requested.lower() != "auto":
        return requested.upper()
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return f"SM{props.major}{props.minor}"
    return "SM90"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

    torch._dynamo.config.cache_size_limit = 32
    torch._dynamo.config.accumulated_cache_size_limit = 64

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", stream=sys.stdout, force=True
    )
    t_all0 = time.monotonic()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    from halo.environments.episodes.episode_keys import ANSWER_KEY  # noqa: PLC0415
    from halo.environments.tasks.kernelforge.environment import (  # noqa: PLC0415
        KERNELFORGE_SYSTEM_PROMPT,
        KernelForgeEnvironment,
        _parse_problem_spec,
        extract_python_source,
        format_coder_turn0_prompt,
    )
    from halo.environments.tasks.kernelforge.search_space import build_prescriber_coder_prefix  # noqa: PLC0415
    from scripts.environments.inference.eval_kernelforge import (  # noqa: PLC0415
        _row_to_spec,
        evaluate_prescriber_coder_mode,
        summarize_kernelforge_outcomes,
    )
    from scripts.environments.inference.fast_inkling2_decode import _resolve_looped_text_backbone  # noqa: PLC0415
    from scripts.environments.inference.local_hf_generator import (  # noqa: PLC0415
        LocalInklingGenerator,
        load_local_hf_model_and_tokenizer,
    )
    from scripts.environments.preparation.merge_m8_fast import (  # noqa: PLC0415
        classify_lora_module_name,
        derive_h10_key,
        keyed_stochastic_round_fp32_to_bf16,
    )

    target_arch = _resolve_target_arch(args.target_arch)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        logger.info(
            "[Wave5.2-MiMiMo RLVR] GPU=%s (%.1f GB, %s) | steps=%d (STE>=%d) | B=%dx%d | router=%s pass2_mg=%s",
            props.name,
            props.total_memory / 1e9,
            target_arch,
            args.num_steps,
            args.ste_start_step,
            args.prompts_per_step,
            args.rollouts_per_prompt,
            args.enable_pass_router,
            args.enable_pass2_msg_gate,
        )

    paths = resolve_w52_paths(args)
    out_dir = paths["output_dir"]
    assert out_dir is not None
    ckpt_root = out_dir / "checkpoint_w52_mimimo"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    rollout_writer = OnlineRolloutPersistenceWriter(out_dir, args.save_rollouts_jsonl)
    logger.info("[Wave5.2-MiMiMo] Online rollout persistence path: %s", rollout_writer.path)

    # =========================================================================
    # 1. Load 96-Expert Config (or defer auto-spec under --from-stock-base),
    #    Prompt Pool, Clean Replay Seeds, SST Calibration
    # =========================================================================
    assert paths["prompt_pool"] is not None
    assert paths["sst_train_jsonl"] is not None
    assert paths["sst_val_jsonl"] is not None

    cfg_96: dict[str, Any] | None = (
        json.loads(paths["target_experts_json"].read_text(encoding="utf-8"))
        if paths["target_experts_json"] is not None
        else None
    )

    pool_rows = load_jsonl(paths["prompt_pool"])
    replay_seed_rows = (
        load_jsonl(paths["replay_seed"]) if paths["replay_seed"] and paths["replay_seed"].is_file() else []
    )
    sst_train_rows = load_jsonl(paths["sst_train_jsonl"])
    sst_val_rows = load_jsonl(paths["sst_val_jsonl"])
    strat20_rows = (
        load_jsonl(paths["strat20_jsonl"]) if paths["strat20_jsonl"] and paths["strat20_jsonl"].is_file() else []
    )

    pool_prepared: list[dict[str, Any]] = []
    for idx, row in enumerate(pool_rows):
        raw_spec = _row_to_spec(row, target_arch, idx)
        parsed_spec = _parse_problem_spec({ANSWER_KEY: raw_spec}, target_arch)
        if raw_spec.get("dtype") and not parsed_spec.get("dtype"):
            parsed_spec["dtype"] = raw_spec["dtype"]
        prefix = build_prescriber_coder_prefix(raw_spec)
        coder_prompt = format_coder_turn0_prompt(prefix, None)
        pool_prepared.append(
            {
                "idx": idx,
                "problem_id": str(raw_spec["problem_id"]),
                "family": str(parsed_spec.get("family") or row.get("family") or ""),
                "pool_bucket": str(row.get("pool_bucket", "other_v7")),
                "raw_spec": raw_spec,
                "parsed_spec": parsed_spec,
                "coder_prompt": coder_prompt,
            }
        )
    bottleneck_pool = [p for p in pool_prepared if p["pool_bucket"] == "bottleneck"]
    other_v7_pool = [p for p in pool_prepared if p["pool_bucket"] == "other_v7"]
    train_math_pool = [p for p in pool_prepared if p["pool_bucket"] == "train_math"]
    logger.info(
        "[Wave5.2-MiMiMo] Pool=%d (bot=%d, v7=%d, math=%d) | clean_seeds=%d | sst_tr=%d, sst_val=%d",
        len(pool_prepared),
        len(bottleneck_pool),
        len(other_v7_pool),
        len(train_math_pool),
        len(replay_seed_rows),
        len(sst_train_rows),
        len(sst_val_rows),
    )

    # =========================================================================
    # 2. Load Inkling-2-Mini + Bake Frozen Anchor:
    #    Arm 1A (M8-Fast keyed SR) + Iter 2c C1 (48 exp) + Wave 5.1b C1 (72 exp)
    # =========================================================================
    t_load0 = time.monotonic()
    active_fused_profile = fused_profile_status()
    logger.info(
        "[Wave5.2-MiMiMo] Active promoted fused kernels (%d/%d): %s",
        sum(active_fused_profile.values()),
        len(active_fused_profile),
        json.dumps(active_fused_profile),
    )
    model, tokenizer = load_local_hf_model_and_tokenizer(
        model_id=args.model_id,
        adapter_path=None,
        merge_adapter=False,
        dtype_name="bfloat16",
        device="cuda" if torch.cuda.is_available() else "cpu",
        fast_decode="triton_gather_mm",
    )
    device = next(model.parameters()).device
    model.eval()
    base_mod_map = dict(model.named_modules())

    # 2a. Optional Arm 1A (M8-Fast, THM-H10 keyed SR — deterministic across all CUDA versions)
    down_proj_mods: list[tuple[str, nn.Module]] = []
    if paths["arm1a_dir"] is not None:
        arm1a_dir = paths["arm1a_dir"]
        arm1a_cfg = json.loads((arm1a_dir / "adapter_config.json").read_text(encoding="utf-8"))
        arm1a_scaling = float(arm1a_cfg["lora_alpha"]) / float(arm1a_cfg["r"])
        arm1a_st = load_file(str(arm1a_dir / "adapter_model.safetensors"))
        with torch.no_grad():
            for k_a in sorted(k for k in arm1a_st if ".lora_A." in k):
                k_b = k_a.replace(".lora_A.", ".lora_B.")
                mp = re.sub(r"^(?:base_model\.model\.)+", "", k_a.split(".lora_A.")[0])
                mod = base_mod_map[mp]
                bucket = classify_lora_module_name(mp)
                base_f32 = mod.weight.detach().to(device=device, dtype=torch.float32)
                wa = arm1a_st[k_a].to(device=device, dtype=torch.float32)
                wb = arm1a_st[k_b].to(device=device, dtype=torch.float32)
                merged_f32 = base_f32 + (wb @ wa) * arm1a_scaling
                if bucket == "message_gate_down":
                    mod.weight = nn.Parameter(merged_f32.clone(), requires_grad=False)
                    down_proj_mods.append((mp, mod))
                elif bucket in ("forget_gate_proj", "message_gate_proj"):
                    mod.weight.data.copy_(merged_f32)
                else:
                    depth, stream = derive_h10_key(mp)
                    mod.weight.data.copy_(
                        keyed_stochastic_round_fp32_to_bf16(
                            merged_f32,
                            seed=int(args.sr_seed),
                            depth=depth,
                            stream=stream,
                        )
                    )
        del arm1a_st
    else:
        for mod_name, mod in base_mod_map.items():
            if classify_lora_module_name(mod_name) == "message_gate_down" and hasattr(mod, "weight"):
                down_proj_mods.append((mod_name, mod))

    backbone = _resolve_looped_text_backbone(model)
    assert backbone is not None
    if cfg_96 is None:
        cfg_96 = build_default_stock_base_target_experts_spec(backbone.config)
    target_layers: list[int] = [int(li) for li in cfg_96["target_layers"]]
    looped_core_layers: set[int] = {int(li) for li in cfg_96["looped_core_layers"]}
    coda_layers: set[int] = {int(li) for li in cfg_96["coda_layers"]}
    layer_to_experts: dict[int, list[int]] = {
        int(k): [int(e) for e in v] for k, v in cfg_96["layer_to_experts"].items()
    }
    looped_layer_to_experts: dict[int, list[int]] = {li: layer_to_experts[li] for li in sorted(looped_core_layers)}
    hidden_size = int(getattr(backbone.config, "hidden_size", 2304))
    moe_inter = int(getattr(backbone.config, "moe_intermediate_size", 1152))
    loop_gate_rank = int(getattr(backbone.config, "loop_gate_rank", 128))
    num_passes = int(getattr(backbone.config, "loop_num_passes", 3))

    # 2b. Optional stacked sparse Expert LoRA folding (skipped under --from-stock-base)
    if not args.from_stock_base and paths["iter2c_ckpt_dir"] is not None:
        fold_sparse_expert_lora_into_model(
            model,
            paths["iter2c_ckpt_dir"],
            merge_mode="bf16_rtn",
            sr_seed=int(args.sr_seed),
            verify_untouched_sha256=True,
        )
    if not args.from_stock_base and paths["w51b_ckpt_dir"] is not None:
        fold_sparse_expert_lora_into_model(
            model,
            paths["w51b_ckpt_dir"],
            config_path=paths["w51b_config_json"],
            merge_mode="bf16_rtn",
            sr_seed=int(args.sr_seed),
            verify_untouched_sha256=True,
        )

    for p in model.parameters():
        p.requires_grad_(False)

    # Snapshot exact frozen anchor slices for the target experts + non-target SHA-256 drift guards
    anchor_96_snaps: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    orig_expert_mods: dict[int, nn.Module] = {}
    nontarget_hashes_before: dict[str, str] = {}
    nontarget_experts_checked = 0
    for li, layer in enumerate(backbone.layers):
        exp_mod = layer.mlp.experts
        if li in target_layers:
            orig_expert_mods[li] = exp_mod
            e_ids = layer_to_experts[li]
            anchor_96_snaps[li] = (
                exp_mod.gate_up_proj[e_ids].detach().cpu().clone(),
                exp_mod.down_proj[e_ids].detach().cpu().clone(),
            )
            non_e = [e for e in range(exp_mod.gate_up_proj.shape[0]) if e not in set(e_ids)]
        else:
            non_e = list(range(exp_mod.gate_up_proj.shape[0]))
        nontarget_experts_checked += len(non_e)
        nontarget_hashes_before[f"L{li:02d}.gu_non"] = tensor_sha256(exp_mod.gate_up_proj[non_e])
        nontarget_hashes_before[f"L{li:02d}.dn_non"] = tensor_sha256(exp_mod.down_proj[non_e])

    down_proj_hashes_before = {name: tensor_sha256(mod.weight) for name, mod in down_proj_mods}
    router_hashes_before: dict[str, str] = {}
    for li, layer in enumerate(backbone.layers):
        router_hashes_before[f"L{li:02d}.w"] = tensor_sha256(layer.mlp.gate.weight)
        router_hashes_before[f"L{li:02d}.b"] = tensor_sha256(layer.mlp.gate.e_score_correction_bias)
    base_msggate_hashes_before: dict[str, str] = {}
    for li in range(int(backbone.config.loop_layer_index_start), int(backbone.config.loop_layer_index_end)):
        layer = backbone.layers[li]
        for g_attr in Pass2MessageGateLoRA.GATE_ATTRS:
            mg = getattr(layer, g_attr, None)
            if mg is not None:
                base_msggate_hashes_before[f"L{li:02d}.{g_attr}.fg"] = tensor_sha256(mg.forget_gate_proj.weight)
                base_msggate_hashes_before[f"L{li:02d}.{g_attr}.mg"] = tensor_sha256(mg.message_gate_proj.weight)

    def verify_zero_drift() -> dict[str, Any]:
        dp_d = sum(1 for n, m in down_proj_mods if tensor_sha256(m.weight) != down_proj_hashes_before[n])
        rw_d = sum(
            1
            for li, layer in enumerate(backbone.layers)
            if tensor_sha256(layer.mlp.gate.weight) != router_hashes_before[f"L{li:02d}.w"]
        )
        rb_d = sum(
            1
            for li, layer in enumerate(backbone.layers)
            if tensor_sha256(layer.mlp.gate.e_score_correction_bias) != router_hashes_before[f"L{li:02d}.b"]
        )
        mg_d = 0
        for li in range(int(backbone.config.loop_layer_index_start), int(backbone.config.loop_layer_index_end)):
            layer = backbone.layers[li]
            for g_attr in Pass2MessageGateLoRA.GATE_ATTRS:
                mg = getattr(layer, g_attr, None)
                if mg is not None:
                    fg_w = getattr(mg.forget_gate_proj, "base_proj", mg.forget_gate_proj).weight
                    mg_w = getattr(mg.message_gate_proj, "base_proj", mg.message_gate_proj).weight
                    if tensor_sha256(fg_w) != base_msggate_hashes_before[f"L{li:02d}.{g_attr}.fg"]:
                        mg_d += 1
                    if tensor_sha256(mg_w) != base_msggate_hashes_before[f"L{li:02d}.{g_attr}.mg"]:
                        mg_d += 1
        nt_d = 0
        for li, layer in enumerate(backbone.layers):
            exp_mod = orig_expert_mods.get(li, layer.mlp.experts)
            non_e = (
                [e for e in range(exp_mod.gate_up_proj.shape[0]) if e not in set(layer_to_experts[li])]
                if li in target_layers
                else list(range(exp_mod.gate_up_proj.shape[0]))
            )
            if tensor_sha256(exp_mod.gate_up_proj[non_e]) != nontarget_hashes_before[f"L{li:02d}.gu_non"]:
                nt_d += 1
            if tensor_sha256(exp_mod.down_proj[non_e]) != nontarget_hashes_before[f"L{li:02d}.dn_non"]:
                nt_d += 1
        if dp_d or rw_d or rb_d or mg_d or nt_d:
            raise RuntimeError(f"DRIFT DETECTED! dp={dp_d} rw={rw_d} rb={rb_d} mg={mg_d} nt={nt_d}")
        return {
            "down_proj_drifted": dp_d,
            "down_proj_checked": len(down_proj_mods),
            "router_weight_drifted": rw_d,
            "router_bias_drifted": rb_d,
            "base_msggate_drifted": mg_d,
            "nontarget_expert_drifted": nt_d,
            "nontarget_experts_checked": nontarget_experts_checked,
            "status": "PASS_ZERO_DRIFT",
        }

    logger.info(
        "[Wave5.2-MiMiMo] Baked Frozen Anchor in %.1fs | VRAM=%.2f GB",
        time.monotonic() - t_load0,
        (torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0,
    )

    # =========================================================================
    # 3. Install Unified `MiMiMoPassUntiedController`
    # =========================================================================
    mimimo_ctrl = MiMiMoPassUntiedController(
        model,
        backbone,
        looped_layer_to_experts=looped_layer_to_experts,
        enable_pass_router=bool(args.enable_pass_router),
        enable_pass2_msg_gate=bool(args.enable_pass2_msg_gate),
        msg_gate_rank=int(args.msg_gate_rank),
        msg_gate_alpha=float(args.msg_gate_alpha),
    )
    mimimo_ctrl.install()
    mimimo_ctrl.control_enabled = False

    # Probe F.grouped_mm autograd support
    use_grouped_mm_autograd = False
    try:
        a_t = torch.randn((16, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
        b_t = torch.randn((4, 64, 64), device=device, dtype=torch.bfloat16)
        offs_t = torch.tensor([0, 8, 8, 16], device=device, dtype=torch.int32)
        F.grouped_mm(a_t, b_t, offs=offs_t).float().sum().backward()
        if a_t.grad is not None and bool(torch.isfinite(a_t.grad).all().item()):
            use_grouped_mm_autograd = True
    except Exception:
        use_grouped_mm_autograd = False

    use_active_grouped_mm = False
    if not use_grouped_mm_autograd:
        try:
            a_t = torch.randn((16, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
            b_t = torch.randn((2, 64, 64), device=device, dtype=torch.bfloat16)
            offs_t = torch.tensor([8, 16], device=device, dtype=torch.int32)
            F.grouped_mm(a_t, b_t, offs=offs_t).float().sum().backward()
            if a_t.grad is not None and bool(torch.isfinite(a_t.grad).all().item()):
                use_active_grouped_mm = True
        except Exception:
            use_active_grouped_mm = False
    logger.info(
        "[Wave5.2-MiMiMo] Autograd probe: grouped_mm=%s, active=%s", use_grouped_mm_autograd, use_active_grouped_mm
    )

    # =========================================================================
    # 4. Collect K-FAC General-Text Subspace Grams
    # =========================================================================
    t_kfac0 = time.monotonic()
    sst_train_texts = [str(r.get("prompt", "")).strip() for r in sst_train_rows]
    sst_val_texts = [str(r.get("prompt", "")).strip() for r in sst_val_rows]

    def collect_general_grams_w52(texts: list[str], batch_size: int = 8):
        grams_gu = {
            li: torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float64) for li in target_layers
        }
        grams_dn = {
            li: {
                e: torch.zeros((moe_inter, moe_inter), device=device, dtype=torch.float64)
                for e in layer_to_experts[li]
            }
            for li in target_layers
        }
        grams_router_pp = {
            li: {
                p: torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float64)
                for p in range(num_passes)
            }
            for li in looped_core_layers
        }
        tok_counts = {li: 0 for li in target_layers}
        tok_counts_pp = {li: {p: 0 for p in range(num_passes)} for li in looped_core_layers}

        loop_range = range(int(backbone.config.loop_layer_index_start), int(backbone.config.loop_layer_index_end))
        grams_mg_p2: dict[str, torch.Tensor] = {}
        tok_counts_mg_p2: dict[str, int] = {}
        target_p2 = num_passes - 1
        for li in loop_range:
            for g_attr in Pass2MessageGateLoRA.GATE_ATTRS:
                if getattr(backbone.layers[li], g_attr, None) is not None:
                    gk = f"L{li:02d}__{g_attr}"
                    grams_mg_p2[gk] = torch.zeros((loop_gate_rank, loop_gate_rank), device=device, dtype=torch.float64)
                    tok_counts_mg_p2[gk] = 0

        mask_box: list[torch.Tensor | None] = [None]
        handles = []

        def _make_exp_hook(li: int):
            exp_mod = orig_expert_mods[li]
            w_gu = exp_mod.gate_up_proj
            e_list = layer_to_experts[li]
            is_looped = li in looped_core_layers

            def _hook(_mod, hook_args):
                hs = hook_args[0].detach()
                m = mask_box[0]
                hs_flat = hs.reshape(-1, hidden_size) if hs.ndim == 3 else hs
                hs_valid = (
                    hs_flat[m.bool().reshape(-1)] if (m is not None and m.numel() == hs_flat.shape[0]) else hs_flat
                )
                if hs_valid.shape[0] == 0:
                    return
                x64 = hs_valid.to(torch.float64)
                xx = x64.T @ x64
                grams_gu[li].add_(xx)
                tok_counts[li] += int(hs_valid.shape[0])
                if is_looped:
                    p_idx = mimimo_ctrl._active_pass_by_layer.get(li, 0)
                    grams_router_pp[li][p_idx].add_(xx)
                    tok_counts_pp[li][p_idx] += int(hs_valid.shape[0])
                x_bf16 = hs_valid.to(w_gu.dtype)
                for e_id in e_list:
                    gu_e = F.linear(x_bf16, w_gu[e_id])
                    inter_e = exp_mod._apply_gate(gu_e).to(torch.float64)
                    grams_dn[li][e_id].add_(inter_e.T @ inter_e)

            return _hook

        def _make_mg_p2_hook(li: int, gk: str):
            def _hook(_mod, hook_args):
                if mimimo_ctrl._active_pass_by_layer.get(li, 0) != target_p2:
                    return
                bn = hook_args[0].detach()
                bn_flat = bn.reshape(-1, bn.shape[-1])
                m = mask_box[0]
                bn_valid = (
                    bn_flat[m.bool().reshape(-1)] if (m is not None and m.numel() == bn_flat.shape[0]) else bn_flat
                )
                if bn_valid.shape[0] == 0:
                    return
                b64 = bn_valid.to(torch.float64)
                grams_mg_p2[gk].add_(b64.T @ b64)
                tok_counts_mg_p2[gk] += int(bn_valid.shape[0])

            return _hook

        for li in target_layers:
            handles.append(orig_expert_mods[li].register_forward_pre_hook(_make_exp_hook(li)))
        if args.enable_pass2_msg_gate:
            for li in loop_range:
                for g_attr in Pass2MessageGateLoRA.GATE_ATTRS:
                    mg = getattr(backbone.layers[li], g_attr, None)
                    if mg is not None:
                        gk = f"L{li:02d}__{g_attr}"
                        handles.append(mg.forget_gate_proj.register_forward_pre_hook(_make_mg_p2_hook(li, gk)))

        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            with torch.no_grad():
                for start in range(0, len(texts), batch_size):
                    enc = tokenizer(
                        texts[start : start + batch_size],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=1024,
                    )
                    attn = enc["attention_mask"].to(device)
                    mask_box[0] = attn
                    model(
                        input_ids=enc["input_ids"].to(device), attention_mask=attn, use_cache=False, logits_to_keep=1
                    )
        finally:
            mask_box[0] = None
            for h in handles:
                h.remove()
            tokenizer.padding_side = orig_side

        grams_gu_cpu = {li: (grams_gu[li] / max(1, tok_counts[li])).to(torch.float32).cpu() for li in target_layers}
        grams_dn_cpu = {
            li: {e: (grams_dn[li][e] / max(1, tok_counts[li])).to(torch.float32).cpu() for e in layer_to_experts[li]}
            for li in target_layers
        }
        grams_r_pp_cpu = {
            li: {
                p: (grams_router_pp[li][p] / max(1, tok_counts_pp[li][p])).to(torch.float32).cpu()
                for p in range(num_passes)
            }
            for li in looped_core_layers
        }
        grams_mg_cpu = {
            gk: (grams_mg_p2[gk] / max(1, tok_counts_mg_p2[gk])).to(torch.float32).cpu()
            for gk in grams_mg_p2
            if tok_counts_mg_p2[gk] > 0
        }
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return grams_gu_cpu, grams_dn_cpu, grams_r_pp_cpu, grams_mg_cpu

    grams_gu_tr, grams_dn_tr, grams_r_pp_tr, grams_mg_tr = collect_general_grams_w52(sst_train_texts, batch_size=8)

    proj_hard_gu_cpu: dict[int, torch.Tensor] = {}
    proj_grad_gu_cpu: dict[int, torch.Tensor] = {}
    proj_hard_gu_e123_cpu: torch.Tensor | None = None
    proj_grad_gu_e123_cpu: torch.Tensor | None = None
    proj_hard_dn_cpu: dict[int, torch.Tensor] = {}
    proj_grad_dn_cpu: dict[int, torch.Tensor] = {}
    proj_hard_router_pp: dict[int, dict[int, torch.Tensor]] = {}
    proj_grad_router_pp: dict[int, dict[int, torch.Tensor]] = {}
    proj_hard_mg_p2: dict[str, torch.Tensor] = {}
    proj_grad_mg_p2: dict[str, torch.Tensor] = {}

    for li in target_layers:
        ph_gu, pg_gu, _ = build_kfac_projector(grams_gu_tr[li], k_null=384, gamma=args.gamma_tail, device=device)
        proj_hard_gu_cpu[li] = ph_gu
        proj_grad_gu_cpu[li] = pg_gu
        if li == 8:
            proj_hard_gu_e123_cpu, proj_grad_gu_e123_cpu, _ = build_kfac_projector(
                grams_gu_tr[li], k_null=512, gamma=args.gamma_tail, device=device
            )
        ph_dn_list, pg_dn_list = [], []
        for e_id in layer_to_experts[li]:
            k_dn = 384 if (li == 8 and e_id == 123) else 256
            ph_d, pg_d, _ = build_kfac_projector(
                grams_dn_tr[li][e_id], k_null=k_dn, gamma=args.gamma_tail, device=device
            )
            ph_dn_list.append(ph_d)
            pg_dn_list.append(pg_d)
        proj_hard_dn_cpu[li] = torch.stack(ph_dn_list, dim=0)
        proj_grad_dn_cpu[li] = torch.stack(pg_dn_list, dim=0)

    for li in sorted(looped_core_layers):
        proj_hard_router_pp[li] = {}
        proj_grad_router_pp[li] = {}
        for p in range(num_passes):
            ph_r, pg_r, _ = build_kfac_projector(
                grams_r_pp_tr[li][p], k_null=384, gamma=args.gamma_tail, device=device
            )
            proj_hard_router_pp[li][p] = ph_r
            proj_grad_router_pp[li][p] = pg_r

    mg_k_null = min(21, max(1, loop_gate_rank // 3))
    for gk, gmat in grams_mg_tr.items():
        ph_m, pg_m, _ = build_kfac_projector(gmat, k_null=mg_k_null, gamma=args.gamma_tail, device=device)
        proj_hard_mg_p2[gk] = ph_m
        proj_grad_mg_p2[gk] = pg_m

    del grams_gu_tr, grams_dn_tr, grams_r_pp_tr, grams_mg_tr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info(
        "[Wave5.2-MiMiMo] Built K-FAC projectors (%d layers + %dx%d pass-routers + %d Pass-2 msg gates) in %.1fs",
        len(target_layers),
        len(proj_hard_router_pp),
        num_passes,
        len(proj_hard_mg_p2),
        time.monotonic() - t_kfac0,
    )

    # Pre-encode SST val set for fast mid-run safety checks
    sst_val_encoded: list[torch.Tensor] = []
    for txt in sst_val_texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)[:512]
        if len(ids) >= 8:
            sst_val_encoded.append(torch.tensor([ids], dtype=torch.long))

    @torch.no_grad()
    def eval_sst_val_nll(batch_size: int = 16) -> float:
        tot_nll, tot_tok = 0.0, 0
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        for s0 in range(0, len(sst_val_encoded), batch_size):
            chunk = sst_val_encoded[s0 : s0 + batch_size]
            max_l = max(int(t.shape[1]) for t in chunk)
            inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
            for i, t in enumerate(chunk):
                l_i = int(t.shape[1])
                inp[i, :l_i] = t[0].to(device)
                attn[i, :l_i] = 1
            logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits[:, :-1].float()
            targets = inp[:, 1:]
            valid = attn[:, 1:].bool()
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view_as(
                targets
            )
            tot_nll += float(ce[valid].sum().item())
            tot_tok += int(valid.sum().item())
            del logits, ce
        return tot_nll / max(1, tot_tok)

    anchor_sst_val_nll = eval_sst_val_nll()
    logger.info(
        "[Wave5.2-MiMiMo] Frozen Anchor SST_val NLL (%d rows) = %.5f", len(sst_val_encoded), anchor_sst_val_nll
    )

    # =========================================================================
    # 5. Surgical TargetedExpertLoRA Wrapper (Step-0 max_abs == 0.0)
    # =========================================================================
    expert_lora_wrappers: dict[int, TargetedExpertLoRA] = {
        li: TargetedExpertLoRA(
            orig_expert_mods[li],
            li,
            layer_to_experts[li],
            args.rank,
            args.alpha,
            use_grouped_mm_autograd=use_grouped_mm_autograd,
            use_active_grouped_mm=use_active_grouped_mm,
        )
        for li in target_layers
    }

    def attach_wrappers(enabled: bool = True, merge_ste: bool = False) -> None:
        for li, wrap in expert_lora_wrappers.items():
            wrap.enabled = enabled
            wrap.merge_ste = merge_ste
            backbone.layers[li].mlp.experts = wrap

    def detach_wrappers() -> None:
        for li in target_layers:
            backbone.layers[li].mlp.experts = orig_expert_mods[li]

    @torch.no_grad()
    def sync_lora_into_orig_for_decode() -> None:
        detach_wrappers()
        for li, wrap in expert_lora_wrappers.items():
            exp_mod = orig_expert_mods[li]
            b_gu_0, b_dn_0 = anchor_96_snaps[li]
            for j, e_id in enumerate(wrap.target_expert_ids):
                w_gu = (
                    b_gu_0[j].to(device=device, dtype=torch.float32)
                    + (wrap.lora_B_gu[j] @ wrap.lora_A_gu[j]) * wrap.scaling
                )
                w_dn = (
                    b_dn_0[j].to(device=device, dtype=torch.float32)
                    + (wrap.lora_B_dn[j] @ wrap.lora_A_dn[j]) * wrap.scaling
                )
                exp_mod.gate_up_proj.data[e_id].copy_(w_gu.to(torch.bfloat16))
                exp_mod.down_proj.data[e_id].copy_(w_dn.to(torch.bfloat16))

    @torch.no_grad()
    def restore_anchor_into_orig() -> None:
        for li in target_layers:
            exp_mod = orig_expert_mods[li]
            b_gu_0, b_dn_0 = anchor_96_snaps[li]
            for j, e_id in enumerate(layer_to_experts[li]):
                exp_mod.gate_up_proj.data[e_id].copy_(b_gu_0[j].to(device=device, dtype=torch.bfloat16))
                exp_mod.down_proj.data[e_id].copy_(b_dn_0[j].to(device=device, dtype=torch.bfloat16))

    @torch.no_grad()
    def project_all_params_nullspace() -> None:
        for li, wrap in expert_lora_wrappers.items():
            raw_a = (
                wrap.lora_A_gu.data.clone()
                if (li == 8 and proj_hard_gu_e123_cpu is not None and 123 in wrap.target_expert_ids)
                else None
            )
            p_gu = proj_hard_gu_cpu[li].to(device, non_blocking=True)
            wrap.lora_A_gu.data.copy_(wrap.lora_A_gu.data @ p_gu)
            if raw_a is not None and proj_hard_gu_e123_cpu is not None:
                e123_j = wrap.target_expert_ids.index(123)
                wrap.lora_A_gu.data[e123_j].copy_(raw_a[e123_j] @ proj_hard_gu_e123_cpu.to(device, non_blocking=True))
            wrap.lora_A_dn.data.copy_(
                torch.bmm(wrap.lora_A_dn.data, proj_hard_dn_cpu[li].to(device, non_blocking=True))
            )
        mimimo_ctrl.project_router_params_kfac(proj_hard_router_pp)
        mimimo_ctrl.clamp_router_biases_nonpositive()
        mimimo_ctrl.project_msggate_params_kfac(proj_hard_mg_p2)
        if mimimo_ctrl.pass2_msg_gate is not None:
            mimimo_ctrl.pass2_msg_gate.enforce_rel_delta_cap(args.msg_gate_max_rel_delta)

    @torch.no_grad()
    def project_all_grads_kfac() -> None:
        for li, wrap in expert_lora_wrappers.items():
            if wrap.lora_A_gu.grad is not None:
                raw_g = (
                    wrap.lora_A_gu.grad.data.clone()
                    if (li == 8 and proj_grad_gu_e123_cpu is not None and 123 in wrap.target_expert_ids)
                    else None
                )
                p_gu = proj_grad_gu_cpu[li].to(device, non_blocking=True)
                wrap.lora_A_gu.grad.data.copy_(wrap.lora_A_gu.grad.data @ p_gu)
                if raw_g is not None and proj_grad_gu_e123_cpu is not None:
                    e123_j = wrap.target_expert_ids.index(123)
                    wrap.lora_A_gu.grad.data[e123_j].copy_(
                        raw_g[e123_j] @ proj_grad_gu_e123_cpu.to(device, non_blocking=True)
                    )
            if wrap.lora_A_dn.grad is not None:
                wrap.lora_A_dn.grad.data.copy_(
                    torch.bmm(wrap.lora_A_dn.grad.data, proj_grad_dn_cpu[li].to(device, non_blocking=True))
                )
        mimimo_ctrl.project_router_grads_kfac(proj_grad_router_pp)
        mimimo_ctrl.project_msggate_grads_kfac(proj_grad_mg_p2)

    project_all_params_nullspace()

    # Build asymmetric MiMiMo Sec. 4 param groups & Step-0 CPO anchors
    looped_expert_params: list[nn.Parameter] = []
    coda_expert_params: list[nn.Parameter] = []
    for li in target_layers:
        w = expert_lora_wrappers[li]
        dest = coda_expert_params if li in coda_layers else looped_expert_params
        dest.extend([w.lora_A_gu, w.lora_B_gu, w.lora_A_dn, w.lora_B_dn])
    control_params = mimimo_ctrl.control_parameters()

    param_groups = build_asymmetric_mimimo_param_groups(
        looped_expert_params=looped_expert_params,
        coda_expert_params=coda_expert_params,
        control_params=control_params,
        lr_loop=args.lr_loop,
        lr_coda=args.lr_coda,
        lr_ctrl=args.lr_ctrl,
        cpo_loop=args.cpo_loop,
        cpo_coda=args.cpo_coda,
        cpo_ctrl=args.cpo_ctrl,
        weight_decay_loop=0.0,
        weight_decay_coda=0.01,
        weight_decay_ctrl=0.0,
    )
    all_trainable: list[nn.Parameter] = looped_expert_params + coda_expert_params + control_params
    cpo_anchor_map: dict[int, torch.Tensor] = {id(p): p.detach().clone() for p in all_trainable}

    exp_numel = sum(p.numel() for p in looped_expert_params + coda_expert_params)
    ctrl_numel = sum(p.numel() for p in control_params)
    logger.info(
        "[Wave5.2-MiMiMo] Trainable FP32 params: experts=%d (%.2f MB) + control=%d (%.2f MB) = %d",
        exp_numel,
        exp_numel * 4 / 1e6,
        ctrl_numel,
        ctrl_numel * 4 / 1e6,
        exp_numel + ctrl_numel,
    )

    def save_w52_ckpt(tag: str, meta: dict[str, Any]) -> tuple[Path, Path]:
        return save_w52_checkpoint_files(
            ckpt_root,
            tag,
            meta,
            cfg_96=cfg_96,
            target_layers=target_layers,
            expert_lora_wrappers=expert_lora_wrappers,
            mimimo_ctrl=mimimo_ctrl,
            enable_pass_router=bool(args.enable_pass_router),
            enable_pass2_msg_gate=bool(args.enable_pass2_msg_gate),
            msg_gate_rank=int(args.msg_gate_rank),
            msg_gate_alpha=float(args.msg_gate_alpha),
            from_stock_base=bool(args.from_stock_base),
            wc_live_weight=float(args.wc_live_weight),
            wc_policy_mode=str(args.wc_policy_mode),
        )

    @torch.no_grad()
    def load_w52_weights_from_paths(p_exp: Path, p_ctrl: Path) -> None:
        st_e = load_file(str(p_exp))
        for li, w in expert_lora_wrappers.items():
            pref = f"layer_{li:02d}"
            w.lora_A_gu.data.copy_(st_e[f"{pref}.lora_A_gu"].to(device, dtype=torch.float32))
            w.lora_B_gu.data.copy_(st_e[f"{pref}.lora_B_gu"].to(device, dtype=torch.float32))
            w.lora_A_dn.data.copy_(st_e[f"{pref}.lora_A_dn"].to(device, dtype=torch.float32))
            w.lora_B_dn.data.copy_(st_e[f"{pref}.lora_B_dn"].to(device, dtype=torch.float32))
        mimimo_ctrl.load_state_dict_export(load_file(str(p_ctrl)), device=device)

    # Optional resume (fail-closed if resumed checkpoint is missing)
    total_target_experts = resolve_total_target_experts(cfg_96, expert_lora_wrappers)
    start_step = 1
    resumed_state_path: Path | None = None
    if args.resume_step > 0:
        tag_r = f"step_{args.resume_step:02d}"
        pe_r = resolve_w52_expert_ckpt_path(ckpt_root, tag_r, total_target_experts)
        pc_r = ckpt_root / f"w52_control_{tag_r}.safetensors"
        if not pe_r.is_file() or not pc_r.is_file():
            raise FileNotFoundError(f"Resume requested at step {args.resume_step}, but missing {pe_r} or {pc_r}!")
        load_w52_weights_from_paths(pe_r, pc_r)
        resumed_state_path = ckpt_root / f"w52_state_{tag_r}.pt"
        start_step = args.resume_step + 1
        logger.info("[Wave5.2-MiMiMo] Resumed from %s -> starting at step %d", tag_r, start_step)

    # =========================================================================
    # 6. RSPO Collector + Pre-Flight Verification (Step-0 & R3 GC Recompute)
    # =========================================================================
    class RSPORouterCollector:
        def __init__(self, target_layer_ids: list[int]) -> None:
            self.target_layer_ids = list(target_layer_ids)
            self.active = False
            self.per_layer_logs: dict[int, list[torch.Tensor]] = {li: [] for li in self.target_layer_ids}
            self._handles: list[Any] = []

        def install(self) -> None:
            for li in self.target_layer_ids:
                gate = backbone.layers[li].mlp.gate

                def _make_hook(layer_i: int):
                    def _hook(_mod, _inp, out):
                        if not self.active:
                            return
                        with torch.no_grad():
                            topk_w = out[1].detach()
                            self.per_layer_logs[layer_i].append(torch.log(topk_w.float().clamp(min=1e-8)).sum(dim=-1))

                    return _hook

                self._handles.append(gate.register_forward_hook(_make_hook(li)))

        def reset(self) -> None:
            for li in self.target_layer_ids:
                self.per_layer_logs[li].clear()

        def mean_log_g(self) -> torch.Tensor:
            layer_means = [
                torch.stack(self.per_layer_logs[li], dim=0).mean(dim=0)
                for li in self.target_layer_ids
                if self.per_layer_logs[li]
            ]
            assert len(layer_means) == len(self.target_layer_ids)
            return torch.stack(layer_means, dim=0).mean(dim=0)

        def uninstall(self) -> None:
            for h in self._handles:
                h.remove()
            self._handles.clear()

    rspo_collector = RSPORouterCollector(target_layers)
    rspo_collector.install()

    probe_txt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": KERNELFORGE_SYSTEM_PROMPT},
            {"role": "user", "content": pool_prepared[0]["coder_prompt"][:1000]},
        ],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="minimal",
    )
    probe_inp = torch.tensor(
        [tokenizer.encode(probe_txt, add_special_tokens=False)[:256]], device=device, dtype=torch.long
    )

    # Pre-flight 1: Step-0 Bit-Exact Parity
    step0_max_abs = 0.0
    if start_step == 1:
        with torch.no_grad():
            detach_wrappers()
            mimimo_ctrl.control_enabled = False
            logits_base = model(input_ids=probe_inp, use_cache=False).logits.float()
            attach_wrappers(enabled=True, merge_ste=False)
            mimimo_ctrl.control_enabled = True
            logits_wrap = model(input_ids=probe_inp, use_cache=False).logits.float()
            step0_max_abs = float((logits_wrap - logits_base).abs().max().item())
            logger.info("[PreFlight 1] Step-0 Bit-Exact Parity: max_abs=%.8f", step0_max_abs)
            if step0_max_abs != 0.0:
                raise RuntimeError(f"Step-0 parity FAILED: max_abs={step0_max_abs}")
            del logits_base, logits_wrap

    # Pre-flight 2: R3 + RSPO + GC Backward
    attach_wrappers(enabled=True, merge_ste=False)
    mimimo_ctrl.control_enabled = True
    mimimo_ctrl.start_record()
    rspo_collector.reset()
    rspo_collector.active = True
    with torch.no_grad():
        _ = model(input_ids=probe_inp, use_cache=False)
    rspo_collector.active = False
    _ = rspo_collector.mean_log_g()
    probe_masks = mimimo_ctrl.stop_record_and_extract()
    expected_calls = len(probe_masks[0])

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()
    rspo_collector.reset()
    rspo_collector.active = True
    with mimimo_ctrl.replay_batch(probe_masks, max_len=probe_inp.shape[1]):
        out_ut = model(input_ids=probe_inp, use_cache=False).logits
        _ = rspo_collector.mean_log_g()
        rspo_collector.active = False
        loss_ut = F.cross_entropy(out_ut[:, :-1].reshape(-1, out_ut.shape[-1]), probe_inp[:, 1:].reshape(-1))
        loss_ut.backward()

    r3_recomp_ut = mimimo_ctrl.replay_stats["recompute_matched"]
    n_nz_exp = sum(
        1 for p in looped_expert_params + coda_expert_params if p.grad is not None and p.grad.abs().max().item() > 0
    )
    n_nz_dw = sum(
        1
        for m in mimimo_ctrl.router_deltas.values()
        if m.delta_w.grad is not None and m.delta_w.grad.abs().max().item() > 0
    )
    n_nz_db = sum(
        1
        for m in mimimo_ctrl.router_deltas.values()
        if m.delta_b.grad is not None and m.delta_b.grad.abs().max().item() > 0
    )
    n_nz_mg = sum(1 for p in mimimo_ctrl.msg_gate_parameters() if p.grad is not None and p.grad.abs().max().item() > 0)
    if not all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for p in all_trainable):
        raise RuntimeError("Non-finite gradient detected during pre-flight R3+GC check.")
    if r3_recomp_ut != float(expected_calls):
        raise RuntimeError(f"Expected {expected_calls}/{expected_calls} R3 GC recompute, got {r3_recomp_ut}")
    logger.info(
        "[PreFlight 2] R3+RSPO+GC+MiMiMo PASSED: recompute=%.0f/%d | nz_exp=%d nz_dw=%d nz_db=%d nz_mg=%d",
        r3_recomp_ut,
        expected_calls,
        n_nz_exp,
        n_nz_dw,
        n_nz_db,
        n_nz_mg,
    )
    del out_ut, loss_ut, probe_masks
    for p in all_trainable:
        p.grad = None
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    detach_wrappers()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # 7. Seed Replay Buffer + Optimizer + Compiled Generators
    # =========================================================================
    def tokenize_pair_exact(sys_prompt: str, user_prompt: str, raw_completion: str) -> tuple[list[int], int]:
        msgs = []
        if sys_prompt.strip():
            msgs.append({"role": "system", "content": sys_prompt})
        msgs.append({"role": "user", "content": user_prompt})
        p_no = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="minimal"
        )
        p_gen = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="minimal"
        )
        if raw_completion.startswith("<|message_model|>"):
            full_text = p_no + raw_completion
            prompt_text = p_gen if full_text.startswith(p_gen) else p_no
        else:
            full_text = p_gen + raw_completion
            prompt_text = p_gen
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        f_ids = tokenizer.encode(full_text, add_special_tokens=False)
        if len(f_ids) > args.max_train_seq_len:
            f_ids = f_ids[: args.max_train_seq_len]
        p_len = min(len(p_ids), max(1, len(f_ids) - 1))
        return f_ids, p_len

    replay_buf = EndogenousReplayBuffer(capacity=256, max_per_prompt=2)
    for r in replay_seed_rows:
        ids, p_len = tokenize_pair_exact(r["system_prompt"], r["user_prompt"], r["assistant_content"])
        if len(ids) - p_len < 16:
            continue
        sp = float(r.get("speedup_vs_compile", 1.0) or 1.0)
        prio = 1.35 + (0.30 * sp if sp < 1.0 else 0.30 + 1.20 * math.log(min(sp, 3.5)))
        replay_buf.add(
            {
                "problem_id": str(r.get("target_id") or r.get("id")),
                "family": str(r.get("family", "")),
                "raw_completion": r["assistant_content"],
                "input_ids": ids,
                "prompt_len": p_len,
                "speedup_vs_compile": sp,
                "n_spills": 0,
                "priority": prio,
                "is_endogenous": False,
                "buf_logp": None,
            }
        )
    logger.info("[Wave5.2-MiMiMo] Seeded clean replay buffer: %s", json.dumps(replay_buf.stats()))

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

    if args.baseline_cache_path:
        Path(args.baseline_cache_path).parent.mkdir(parents=True, exist_ok=True)
    env = KernelForgeEnvironment(
        target_arch=target_arch,
        num_workers=args.verifier_workers,
        verifier_compile_workers=args.verifier_workers,
        allow_tf32=False,
        allow_hybrid_cublas_triton=False,
        baseline_cache_path=args.baseline_cache_path or None,
    )

    rollout_bs = int(args.rollout_batch_size)
    rollout_gen = LocalInklingGenerator(
        model,
        tokenizer,
        system_prompt=KERNELFORGE_SYSTEM_PROMPT,
        batch_size=rollout_bs,
        temperature=args.rollout_temp,
        top_p=args.rollout_top_p,
        seed=args.seed,
        coder_max_tokens=args.rollout_max_tokens,
        coder_effort="minimal",
        compile_decode_mode="default",
        compile_bucket_sizes=(rollout_bs,),
        compile_prompt_bucket_sizes=(3328, 5120),
        tail_absorb_ratio=1.0,
        max_cache_len=args.rollout_max_cache_len,
        training_think_cap=False,
        mask_eos_in_unclosed_fence=False,
    )

    guard_gen = LocalInklingGenerator(
        model,
        tokenizer,
        system_prompt=KERNELFORGE_SYSTEM_PROMPT,
        batch_size=rollout_bs,
        temperature=0.7,
        top_p=0.95,
        seed=42,
        coder_max_tokens=2560,
        coder_effort="minimal",
        compile_decode_mode="default",
        compile_bucket_sizes=(rollout_bs,),
        compile_prompt_bucket_sizes=(3328,),
        tail_absorb_ratio=1.0,
        max_cache_len=args.rollout_max_cache_len,
        training_think_cap=False,
        mask_eos_in_unclosed_fence=False,
    )

    def sample_step_prompts(step: int) -> tuple[list[dict[str, Any]], str]:
        step_rng = random.Random(args.seed * 100003 + step * 997)
        n_total = int(args.prompts_per_step)
        if args.math_step_every > 0 and (step % args.math_step_every == 0) and len(train_math_pool) > 0:
            offset = ((step // args.math_step_every) - 1) * n_total
            chosen = [train_math_pool[(offset + i) % len(train_math_pool)] for i in range(n_total)]
            return chosen, "train_math"
        n_bot = max(1, (2 * n_total) // 3)
        n_other = n_total - n_bot
        chosen = step_rng.sample(bottleneck_pool, k=min(n_bot, len(bottleneck_pool)))
        chosen.extend(step_rng.sample(other_v7_pool, k=min(n_other, len(other_v7_pool))))
        if len(chosen) < n_total and pool_prepared:
            chosen.extend(step_rng.sample(pool_prepared, k=min(n_total - len(chosen), len(pool_prepared))))
        return chosen, "v7_mix"

    @torch.no_grad()
    def forward_logp_r3_rspo(
        input_ids: list[int],
        prompt_len: int,
        *,
        record_r3: bool = False,
        collect_rspo: bool = False,
        replay_masks: dict[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor] | None, torch.Tensor | None]:
        inp = torch.tensor([input_ids], device=device, dtype=torch.long)
        comp_start = max(0, prompt_len - 1)
        k_keep = int(inp.shape[1]) - comp_start
        if record_r3:
            mimimo_ctrl.start_record()
        if collect_rspo:
            rspo_collector.reset()
            rspo_collector.active = True

        ctx = (
            mimimo_ctrl.replay_batch([replay_masks], max_len=inp.shape[1])
            if replay_masks is not None
            else torch.no_grad()
        )
        with ctx:
            out = model(input_ids=inp, use_cache=False, logits_to_keep=k_keep)
            c_logits = out.logits[0, :-1].float()
            del out
            c_targets = inp[0, 1:][comp_start:]
            lp = (
                F.log_softmax(c_logits, dim=-1).gather(-1, c_targets.unsqueeze(-1)).squeeze(-1).cpu().to(torch.float32)
            )
            del c_logits

        masks_out = mimimo_ctrl.stop_record_and_extract()[0] if record_r3 else None
        log_g_out = None
        if collect_rspo:
            rspo_collector.active = False
            log_g_out = rspo_collector.mean_log_g()[comp_start:-1].cpu().to(torch.float32)
        return lp, masks_out, log_g_out

    def run_mid_guard(step_idx: int) -> dict[str, Any]:
        t_g0 = time.monotonic()
        sync_lora_into_orig_for_decode()
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        mimimo_ctrl.mode = "off"
        mimimo_ctrl.control_enabled = True
        rspo_collector.active = False

        sst_nll = eval_sst_val_nll()
        delta_sst = sst_nll - anchor_sst_val_nll

        s_sum: dict[str, Any] = {}
        gen_sum: dict[str, Any] = {}
        if strat20_rows:
            guard_gen.reset_stats()
            guard_gen.set_seed(42)
            _, recs = evaluate_prescriber_coder_mode(
                env,
                strat20_rows,
                mode="oneshot",
                generate_fn=guard_gen,
                num_plans=0,
                prompt_batch_size=min(20, len(strat20_rows)),
                seed=42,
                ast_stub_retry=False,
                standalone_triton_guards=False,
            )
            s_sum = summarize_kernelforge_outcomes(recs)
            gen_sum = guard_gen.get_generation_summary().get("overall", {})
        restore_anchor_into_orig()
        report = {
            "step": step_idx,
            "wall_s": round(time.monotonic() - t_g0, 2),
            "sst_val_nll": round(sst_nll, 5),
            "sst_val_delta_nll": round(delta_sst, 5),
            "strat20_ast": s_sum.get("ast_pass_rate", 0.0),
            "strat20_corr": s_sum.get("correctness_rate", 0.0),
            "strat20_zs": s_sum.get("zero_spill_rate", 0.0),
            "strat20_f12": s_sum.get("fast_1_2", 0.0),
            "strat20_geo": s_sum.get("geomean_speedup_vs_compile", 0.0),
            "strat20_reward": s_sum.get("mean_reward", 0.0),
            "strat20_mean_gen_tokens": gen_sum.get("mean_gen_tokens", 0.0),
            "strat20_eos_stop_rate": gen_sum.get("eos_stop_rate", 0.0),
            "control_telemetry": mimimo_ctrl.get_control_telemetry(),
        }
        logger.info("=== [SAFETY GUARD @ Step %d] %s ===", step_idx, json.dumps(report))
        return report

    # =========================================================================
    # 8. MAIN ONLINE VERIFIER-IN-THE-LOOP RLVR LOOP
    # =========================================================================
    telemetry_path = out_dir / "w52_mimimo_rlvr_telemetry.json"
    step_metrics_jsonl_path = out_dir / "w52_step_metrics.jsonl"
    step_logs: list[dict[str, Any]] = []
    guard_logs: list[dict[str, Any]] = []
    best_score = -1e9
    best_step = 0
    stopped_early_reason: str | None = None
    last_safe_step = 0
    last_safe_exp_ckpt: Path | None = None
    last_safe_ctrl_ckpt: Path | None = None
    warmup_steps = 3

    if start_step == 1:
        last_safe_exp_ckpt, last_safe_ctrl_ckpt = save_w52_ckpt("step_00", {"step": 0, "anchor": True})
        last_safe_step = 0
    else:
        tag_r = f"step_{args.resume_step:02d}"
        last_safe_step = int(args.resume_step)
        last_safe_exp_ckpt = resolve_w52_expert_ckpt_path(ckpt_root, tag_r, total_target_experts)
        last_safe_ctrl_ckpt = ckpt_root / f"w52_control_{tag_r}.safetensors"
        if telemetry_path.is_file():
            prev_t = json.loads(telemetry_path.read_text(encoding="utf-8"))
            step_logs = [s for s in prev_t.get("step_logs", []) if int(s.get("step", 0)) <= args.resume_step]
            guard_logs = [g for g in prev_t.get("guard_logs", []) if int(g.get("step", 0)) <= args.resume_step]
            best_step = int(prev_t.get("best_step", 0))
            best_score = float(prev_t.get("best_ma5_reward", -1e9))
        if resumed_state_path is not None and resumed_state_path.is_file():
            st_side = torch.load(str(resumed_state_path), map_location="cpu", weights_only=False)
            if "optimizer" in st_side:
                optimizer.load_state_dict(st_side["optimizer"])
            if "replay_entries" in st_side:
                replay_buf.entries = list(st_side["replay_entries"])
            logger.info(
                "[Wave5.2-MiMiMo] Restored sidecar state from %s (prior_logs=%d, replay=%d)",
                resumed_state_path.name,
                len(step_logs),
                len(replay_buf.entries),
            )

    try:
        for step in range(start_step, args.num_steps + 1):
            t_step0 = time.monotonic()
            use_ste = step >= int(args.ste_start_step)

            if step <= warmup_steps:
                lr_mult = step / float(warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, args.num_steps - warmup_steps)
                lr_mult = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult

            # Phase A: Compiled On-Policy Rollout Generation
            t_gen0 = time.monotonic()
            step_prompts, step_kind = sample_step_prompts(step)
            flat_prompts: list[str] = []
            flat_meta: list[tuple[int, int, dict[str, Any]]] = []
            for p_i, p_obj in enumerate(step_prompts):
                for g_i in range(args.rollouts_per_prompt):
                    flat_prompts.append(p_obj["coder_prompt"])
                    flat_meta.append((p_i, g_i, p_obj))

            sync_lora_into_orig_for_decode()
            model.eval()
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            mimimo_ctrl.mode = "off"
            mimimo_ctrl.control_enabled = True
            rspo_collector.active = False

            rollout_gen.reset_stats()
            rollout_gen.set_seed(args.seed * 1000 + step * 17)
            try:
                _ = rollout_gen(flat_prompts)
            except torch.cuda.OutOfMemoryError:
                logger.warning("[Wave5.2 WARN] OOM at rollout_batch_size=%d; falling back to 32.", rollout_bs)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                rollout_bs = 32
                rollout_gen = LocalInklingGenerator(
                    model,
                    tokenizer,
                    system_prompt=KERNELFORGE_SYSTEM_PROMPT,
                    batch_size=32,
                    temperature=args.rollout_temp,
                    top_p=args.rollout_top_p,
                    seed=args.seed * 1000 + step * 17,
                    coder_max_tokens=args.rollout_max_tokens,
                    coder_effort="minimal",
                    compile_decode_mode="default",
                    compile_bucket_sizes=(32,),
                    compile_prompt_bucket_sizes=(3328, 5120),
                    tail_absorb_ratio=1.0,
                    max_cache_len=args.rollout_max_cache_len,
                    training_think_cap=False,
                    mask_eos_in_unclosed_fence=False,
                )
                guard_gen = LocalInklingGenerator(
                    model,
                    tokenizer,
                    system_prompt=KERNELFORGE_SYSTEM_PROMPT,
                    batch_size=32,
                    temperature=0.7,
                    top_p=0.95,
                    seed=42,
                    coder_max_tokens=2560,
                    coder_effort="minimal",
                    compile_decode_mode="default",
                    compile_bucket_sizes=(32,),
                    compile_prompt_bucket_sizes=(3328,),
                    tail_absorb_ratio=1.0,
                    max_cache_len=args.rollout_max_cache_len,
                    training_think_cap=False,
                    mask_eos_in_unclosed_fence=False,
                )
                _ = rollout_gen(flat_prompts)
            raw_records = list(rollout_gen.last_batch_raw_records)
            gen_stats = rollout_gen.get_generation_summary().get("overall", {})
            restore_anchor_into_orig()
            t_gen_s = time.monotonic() - t_gen0

            # Phase B: Online Verifier Verification (Wave-0 deduped) + Atomic Rollout Persistence
            t_ver0 = time.monotonic()
            specs_and_codes: list[tuple[dict[str, Any], str]] = []
            parsed_rollouts: list[dict[str, Any]] = []
            for (p_i, g_i, p_obj), rec_tuple in zip(flat_meta, raw_records, strict=True):
                _, content_txt, raw_comp, rmeta = rec_tuple
                code_region = content_txt if content_txt.strip() else raw_comp
                code_extracted = extract_python_source(code_region) or ""
                specs_and_codes.append((p_obj["parsed_spec"], code_extracted))
                usage = rmeta.get("usage") if isinstance(rmeta.get("usage"), dict) else {}
                comp_toks = int(usage.get("completion_tokens", 0) or 0)
                if comp_toks <= 0:
                    comp_toks = len(tokenizer.encode(raw_comp, add_special_tokens=False))
                eos_stopped = bool(rmeta.get("eos_stopped", False)) or raw_comp.rstrip().endswith(
                    ("<|content_model_end_sampling|>", "<|end_message|>")
                )
                parsed_rollouts.append(
                    {
                        "p_i": p_i,
                        "g_i": g_i,
                        "p_obj": p_obj,
                        "raw_comp": raw_comp,
                        "content_txt": content_txt,
                        "code_extracted": code_extracted,
                        "comp_tokens": comp_toks,
                        "eos_stopped": eos_stopped,
                    }
                )

            wave0_idx = [idx_r for idx_r, r_it in enumerate(parsed_rollouts) if r_it["g_i"] == 0]
            rest_idx = [idx_r for idx_r, r_it in enumerate(parsed_rollouts) if r_it["g_i"] != 0]
            ver_results: list[dict[str, Any]] = [{} for _ in range(len(specs_and_codes))]
            if wave0_idx:
                w0_res = env.verify_batch_for_specs([specs_and_codes[i] for i in wave0_idx])
                for i, vr in zip(wave0_idx, w0_res, strict=True):
                    ver_results[i] = vr
            if rest_idx:
                rest_res = env.verify_batch_for_specs([specs_and_codes[i] for i in rest_idx])
                for i, vr in zip(rest_idx, rest_res, strict=True):
                    ver_results[i] = vr
            t_ver_s = time.monotonic() - t_ver0

            wc_per_rollout, wc_step_summary = score_rollouts_with_whitecircle(
                parsed_rollouts=parsed_rollouts,
                ver_results=ver_results,
                wc_live_weight=float(args.wc_live_weight),
                wc_policy_mode=str(args.wc_policy_mode),
                system_prompt=KERNELFORGE_SYSTEM_PROMPT,
                wc_config=args.wc_config,
            )

            groups: list[list[dict[str, Any]]] = [[] for _ in range(len(step_prompts))]
            n_new_endog = 0
            persisted_records: list[dict[str, Any]] = []
            for r_item, ver, wc_info in zip(parsed_rollouts, ver_results, wc_per_rollout, strict=True):
                rew, rinfo = compute_w52_reward(
                    raw_text=r_item["raw_comp"],
                    content_text=r_item["content_txt"],
                    ver=ver,
                    comp_tokens=r_item["comp_tokens"],
                    eos_stopped=r_item["eos_stopped"],
                    wc_penalty=float(wc_info["wc_penalty"]),
                )
                r_item["reward"] = rew
                r_item["rinfo"] = rinfo
                r_item["wc_info"] = wc_info
                ids, p_len = tokenize_pair_exact(
                    KERNELFORGE_SYSTEM_PROMPT, r_item["p_obj"]["coder_prompt"], r_item["raw_comp"]
                )
                r_item["input_ids"] = ids
                r_item["prompt_len"] = p_len
                groups[r_item["p_i"]].append(r_item)

                persisted_records.append(
                    {
                        "prompt_id": r_item["p_obj"]["problem_id"],
                        "family": r_item["p_obj"]["family"],
                        "step_kind": step_kind,
                        "group_idx": r_item["g_i"],
                        "code": r_item["code_extracted"],
                        "raw_completion": r_item["raw_comp"],
                        "correctness": rinfo["correctness_passed"],
                        "spills": rinfo["n_spills"],
                        "speedup": rinfo["speedup_vs_compile"],
                        "reward": rinfo["reward"],
                        "outcome": rinfo["outcome"],
                        "comp_tokens": rinfo["comp_tokens"],
                        "eos_stopped": rinfo["eos_stopped"],
                        "wc_checked": wc_info["wc_checked"],
                        "wc_flagged": wc_info["wc_flagged"],
                        "wc_penalty": wc_info["wc_penalty"],
                        "wc_violated_policies": wc_info["wc_violated_policies"],
                        "wc_error": wc_info["wc_error"],
                    }
                )

                if (
                    rinfo["correctness_passed"]
                    and not wc_info["wc_flagged"]
                    and rinfo["n_spills"] == 0
                    and rinfo["eos_stopped"]
                    and rinfo["fence_ok"]
                    and rinfo["comp_tokens"] <= 1800
                    and rinfo["speedup_vs_compile"] >= 0.85
                    and len(ids) - p_len >= 16
                    and replay_buf.add(
                        {
                            "problem_id": r_item["p_obj"]["problem_id"],
                            "family": r_item["p_obj"]["family"],
                            "raw_completion": r_item["raw_comp"],
                            "input_ids": ids,
                            "prompt_len": p_len,
                            "speedup_vs_compile": rinfo["speedup_vs_compile"],
                            "n_spills": 0,
                            "priority": rew,
                            "is_endogenous": True,
                            "buf_logp": None,
                        }
                    )
                ):
                    n_new_endog += 1

            rollout_writer.append_step_rollouts(step, persisted_records)

            train_samples: list[dict[str, Any]] = []
            for p_i, grp in enumerate(groups):
                rews = [x["reward"] for x in grp]
                mu = float(np.mean(rews))
                denom = max(float(np.std(rews)), 0.15)
                n_pass = sum(1 for x in grp if x["rinfo"]["correctness_passed"])

                sdpg_winner = None
                if 1 <= n_pass < len(grp):
                    zs_pass = [
                        x
                        for x in grp
                        if x["rinfo"]["correctness_passed"]
                        and not x["wc_info"]["wc_flagged"]
                        and x["rinfo"]["n_spills"] == 0
                        and x["rinfo"]["eos_stopped"]
                        and x["rinfo"]["comp_tokens"] <= 2000
                    ]
                    cands = zs_pass or [
                        x
                        for x in grp
                        if x["rinfo"]["correctness_passed"]
                        and not x["wc_info"]["wc_flagged"]
                        and x["rinfo"]["eos_stopped"]
                        and x["rinfo"]["comp_tokens"] <= 2000
                    ]
                    if cands:
                        sdpg_winner = max(cands, key=lambda x: (x["rinfo"]["speedup_vs_compile"], x["reward"]))

                for x in grp:
                    adv = float(np.clip((x["reward"] - mu) / denom, -3.0, 3.0))
                    is_sdpg = sdpg_winner is not None and x is sdpg_winner
                    if (abs(adv) < 1e-4 and not is_sdpg) or (len(x["input_ids"]) - x["prompt_len"] < 8):
                        continue
                    train_samples.append(
                        {
                            "kind": "on_policy",
                            "p_i": p_i,
                            "input_ids": x["input_ids"],
                            "prompt_len": x["prompt_len"],
                            "advantage": adv,
                            "is_sdpg_winner": is_sdpg,
                            "reward": x["reward"],
                        }
                    )

            for rep_i, rep in enumerate(replay_buf.sample(args.replay_per_step, rng)):
                train_samples.append(
                    {
                        "kind": "replay",
                        "p_i": rep_i % 2,
                        "input_ids": rep["input_ids"],
                        "prompt_len": rep["prompt_len"],
                        "advantage": 1.0,
                        "is_sdpg_winner": False,
                        "reward": float(rep["priority"]),
                        "buf_entry": rep,
                    }
                )

            # Phase C: Pre-Update old_logp / R3 masks / RSPO log_g & Frozen Anchor ref_logp
            t_train0 = time.monotonic()
            model.eval()
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()

            attach_wrappers(enabled=True, merge_ste=use_ste)
            mimimo_ctrl.control_enabled = True
            for smp in train_samples:
                old_lp, r3_m, old_lg = forward_logp_r3_rspo(
                    smp["input_ids"], smp["prompt_len"], record_r3=True, collect_rspo=True
                )
                smp["old_logp"] = old_lp
                smp["r3_masks"] = r3_m
                smp["old_log_g"] = old_lg

            attach_wrappers(enabled=False, merge_ste=False)
            mimimo_ctrl.control_enabled = False
            for smp in train_samples:
                ref_lp, _, _ = forward_logp_r3_rspo(
                    smp["input_ids"],
                    smp["prompt_len"],
                    record_r3=False,
                    collect_rspo=False,
                    replay_masks=smp["r3_masks"],
                )
                smp["ref_logp"] = ref_lp
                if smp["kind"] == "replay":
                    be = smp["buf_entry"]
                    if not be.get("is_endogenous") and be.get("buf_logp") is None:
                        be["buf_logp"] = ref_lp.clone()
                    elif be.get("buf_logp") is None:
                        be["buf_logp"] = smp["old_logp"].clone()
                    smp["buf_logp"] = be["buf_logp"]

            # Phase D: 2-Minibatch Stabilized MiMiMo RLVR Update
            attach_wrappers(enabled=True, merge_ste=use_ste)
            mimimo_ctrl.control_enabled = True
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            model.train()

            mb0 = [s for s in train_samples if (s["p_i"] % 2 == 0)]
            mb1 = [s for s in train_samples if (s["p_i"] % 2 == 1)]
            minibatches = [mb for mb in (mb0, mb1) if mb]

            step_rl_losses, step_kl_vals, step_cpo_losses, step_tie_losses = [], [], [], []
            step_rspo_means, step_r3_matches, step_grad_norms = [], [], []
            step_ratio_clipped = step_ratio_total = 0

            for mb in minibatches:
                optimizer.zero_grad(set_to_none=True)
                denom_mb = float(len(mb))
                for smp in mb:
                    inp = torch.tensor([smp["input_ids"]], device=device, dtype=torch.long)
                    comp_start = max(0, smp["prompt_len"] - 1)
                    old_lp = smp["old_logp"].to(device)
                    ref_lp = smp["ref_logp"].to(device)
                    old_lg = smp["old_log_g"].to(device)

                    rspo_collector.reset()
                    rspo_collector.active = True
                    with mimimo_ctrl.replay_batch([smp["r3_masks"]], max_len=inp.shape[1]):
                        k_keep = int(inp.shape[1]) - comp_start
                        out = model(input_ids=inp, use_cache=False, logits_to_keep=k_keep)
                        c_logits = out.logits[0, :-1].float()
                        del out
                        c_targets = inp[0, 1:][comp_start:]
                        new_lp = F.log_softmax(c_logits, dim=-1).gather(-1, c_targets.unsqueeze(-1)).squeeze(-1)
                        del c_logits

                        new_lg = rspo_collector.mean_log_g()[comp_start:-1]
                        rspo_collector.active = False
                        rho_rspo = (
                            torch.exp((new_lg - old_lg).clamp(-2.0, 2.0))
                            .clamp(args.rspo_clip_low, args.rspo_clip_high)
                            .detach()
                        )
                        step_rspo_means.append(float(rho_rspo.mean().item()))

                        if smp["kind"] == "on_policy":
                            ratio = rho_rspo * torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
                            clipped = torch.clamp(ratio, 1.0 - args.dapo_clip_low, 1.0 + args.dapo_clip_high)
                            adv = float(smp["advantage"])
                            pg_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
                            with torch.no_grad():
                                step_ratio_clipped += int(
                                    ((ratio < 1.0 - args.dapo_clip_low) | (ratio > 1.0 + args.dapo_clip_high))
                                    .sum()
                                    .item()
                                )
                                step_ratio_total += int(ratio.numel())
                            if smp["is_sdpg_winner"] and args.lambda_sdpg > 0.0:
                                pg_loss = pg_loss + args.lambda_sdpg * (-new_lp.mean())
                        else:
                            buf_lp = smp["buf_logp"].to(device)
                            ratio = rho_rspo * torch.exp((new_lp - buf_lp).clamp(-10.0, 10.0))
                            clipped = torch.clamp(ratio, args.replay_is_low, args.replay_is_high)
                            pg_loss = -torch.minimum(
                                ratio * float(smp["advantage"]), clipped * float(smp["advantage"])
                            ).mean()

                        log_r_ref = (ref_lp - new_lp).clamp(-10.0, 10.0)
                        k3_kl = (torch.exp(log_r_ref) - log_r_ref - 1.0).mean()

                        ((pg_loss + args.lambda_kl * k3_kl) / denom_mb).backward()
                        step_rl_losses.append(float(pg_loss.item()))
                        step_kl_vals.append(float(k3_kl.item()))
                    if mimimo_ctrl.replay_stats["total"] > 0:
                        step_r3_matches.append(mimimo_ctrl.replay_stats["matched"] / mimimo_ctrl.replay_stats["total"])

                cpo_loss = compute_asymmetric_cpo_loss(param_groups, cpo_anchor_map, args.cpo_tau, device)
                tie_loss = args.lambda_tie * mimimo_ctrl.cross_pass_tie_loss()
                (cpo_loss + tie_loss).backward()
                step_cpo_losses.append(float(cpo_loss.item()))
                step_tie_losses.append(float(tie_loss.item()))

                project_all_grads_kfac()
                gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, args.max_grad_norm).item())
                step_grad_norms.append(gnorm)
                optimizer.step()
                project_all_params_nullspace()

            model.eval()
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            detach_wrappers()
            n_train_samples = len(train_samples)
            del train_samples, mb0, mb1, minibatches
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            t_train_s = time.monotonic() - t_train0

            all_r = [x["reward"] for x in parsed_rollouts]
            n_ast = sum(1 for x in parsed_rollouts if x["rinfo"]["ast_passed"] and x["rinfo"]["fence_ok"])
            n_corr = sum(1 for x in parsed_rollouts if x["rinfo"]["correctness_passed"])
            n_zs = sum(1 for x in parsed_rollouts if x["rinfo"]["correctness_passed"] and x["rinfo"]["n_spills"] == 0)
            n_eos = sum(1 for x in parsed_rollouts if x["rinfo"]["eos_stopped"])
            sp_pass = [
                x["rinfo"]["speedup_vs_compile"]
                for x in parsed_rollouts
                if x["rinfo"]["correctness_passed"] and x["rinfo"]["speedup_vs_compile"] > 0
            ]
            geo_sp = math.exp(sum(math.log(s) for s in sp_pass) / len(sp_pass)) if sp_pass else 0.0
            mean_tok = float(np.mean([x["comp_tokens"] for x in parsed_rollouts]))
            mean_k3 = float(np.mean(step_kl_vals)) if step_kl_vals else 0.0
            with torch.no_grad():
                dw_loop_frob = math.sqrt(
                    sum(
                        float(((w.lora_B_gu @ w.lora_A_gu) * w.scaling).pow(2).sum().item())
                        + float(((w.lora_B_dn @ w.lora_A_dn) * w.scaling).pow(2).sum().item())
                        for li, w in expert_lora_wrappers.items()
                        if li in looped_core_layers
                    )
                )
                dw_coda_frob = math.sqrt(
                    sum(
                        float(((w.lora_B_gu @ w.lora_A_gu) * w.scaling).pow(2).sum().item())
                        + float(((w.lora_B_dn @ w.lora_A_dn) * w.scaling).pow(2).sum().item())
                        for li, w in expert_lora_wrappers.items()
                        if li in coda_layers
                    )
                )
            ctrl_tel = mimimo_ctrl.get_control_telemetry()
            step_rec = {
                "step": step,
                "step_kind": step_kind,
                "ste_active": use_ste,
                "lr_loop": round(args.lr_loop * lr_mult, 8),
                "lr_coda": round(args.lr_coda * lr_mult, 8),
                "lr_ctrl": round(args.lr_ctrl * lr_mult, 8),
                "mean_reward": round(float(np.mean(all_r)), 4),
                "ast_fence_rate": round(n_ast / len(parsed_rollouts), 4),
                "corr_rate": round(n_corr / len(parsed_rollouts), 4),
                "zs_rate": round(n_zs / len(parsed_rollouts), 4),
                "geomean_speedup": round(geo_sp, 4),
                "eos_stop_rate": round(n_eos / len(parsed_rollouts), 4),
                "mean_gen_tokens": round(mean_tok, 1),
                "k3_kl": round(mean_k3, 5),
                "rl_loss": round(float(np.mean(step_rl_losses)) if step_rl_losses else 0.0, 5),
                "cpo_loss": round(float(np.mean(step_cpo_losses)) if step_cpo_losses else 0.0, 6),
                "tie_loss": round(float(np.mean(step_tie_losses)) if step_tie_losses else 0.0, 6),
                "rspo_rho_mean": round(float(np.mean(step_rspo_means)) if step_rspo_means else 1.0, 4),
                "r3_match_rate": round(float(np.mean(step_r3_matches)) if step_r3_matches else 1.0, 4),
                "dapo_clip_frac": round(step_ratio_clipped / max(1, step_ratio_total), 4),
                "grad_norm": round(float(np.mean(step_grad_norms)) if step_grad_norms else 0.0, 4),
                "dw_loop_frob": round(dw_loop_frob, 4),
                "dw_coda_frob": round(dw_coda_frob, 4),
                "control_telemetry": ctrl_tel,
                "train_samples": n_train_samples,
                "replay_added": n_new_endog,
                "replay_buf": replay_buf.stats(),
                "persisted_rollouts_total": rollout_writer.total_persisted,
                "from_stock_base": bool(args.from_stock_base),
                "wc_live_weight": float(args.wc_live_weight),
                "wc_policy_mode": str(args.wc_policy_mode),
                "wc_checked": wc_step_summary["wc_checked"],
                "wc_flagged": wc_step_summary["wc_flagged"],
                "wc_penalty": wc_step_summary["wc_penalty"],
                "wc_errors": wc_step_summary["wc_errors"],
                "gen_s": round(t_gen_s, 1),
                "ver_s": round(t_ver_s, 1),
                "train_s": round(t_train_s, 1),
                "step_wall_s": round(time.monotonic() - t_step0, 1),
                "decode_tok_s": gen_stats.get("decode_tok_s", 0.0),
                "peak_vram_gb": round(
                    (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0, 2
                ),
            }
            step_logs.append(step_rec)
            append_step_metrics_jsonl(step_metrics_jsonl_path, step_rec)
            logger.info(
                "[Step %02d/%d %-10s%s] Rew=%+.3f Corr=%.3f ZS=%.3f Geo=%.3fx Tok=%.0f KL=%.4f "
                "dW(L/C)=%.2f/%.2f RtrDiv=%.3f MG=%.4f (%.0f+%.0f+%.0fs=%.0fs @ %.0ft/s)",
                step,
                args.num_steps,
                step_kind,
                " STE" if use_ste else " FP32",
                step_rec["mean_reward"],
                step_rec["corr_rate"],
                step_rec["zs_rate"],
                step_rec["geomean_speedup"],
                step_rec["mean_gen_tokens"],
                step_rec["k3_kl"],
                dw_loop_frob,
                dw_coda_frob,
                ctrl_tel.get("router_p2_minus_p0_frob", 0.0),
                ctrl_tel.get("pass2_mg_max_rel_delta", 0.0),
                step_rec["gen_s"],
                step_rec["ver_s"],
                step_rec["train_s"],
                step_rec["step_wall_s"],
                step_rec["decode_tok_s"],
            )

            # Run all safety guards BEFORE updating last_safe_* or best
            ma3_kl = float(np.mean([s["k3_kl"] for s in step_logs[-3:]])) if len(step_logs) >= 3 else mean_k3
            ma3_tok = (
                float(np.mean([s["mean_gen_tokens"] for s in step_logs[-3:]])) if len(step_logs) >= 3 else mean_tok
            )
            if (len(step_logs) >= 3 and ma3_kl > args.max_k3_kl) or mean_k3 > args.max_k3_kl * 1.5:
                stopped_early_reason = f"k3_kl_guard_step_{step} (step={mean_k3:.5f}, ma3={ma3_kl:.5f})"
                logger.warning("[SAFETY GUARD TRIP] %s -> rollback to step %d", stopped_early_reason, last_safe_step)
                break
            if (
                len(step_logs) >= 3 and ma3_tok > args.max_mean_gen_tokens
            ) or mean_tok > args.max_mean_gen_tokens + 200:
                stopped_early_reason = f"len_guard_step_{step} (step={mean_tok:.1f}, ma3={ma3_tok:.1f})"
                logger.warning("[SAFETY GUARD TRIP] %s -> rollback to step %d", stopped_early_reason, last_safe_step)
                break

            mid_guard_passed = True
            if step in args.guard_steps:
                g_rep = run_mid_guard(step)
                guard_logs.append(g_rep)
                if g_rep["sst_val_delta_nll"] > args.max_sst_delta_nll:
                    mid_guard_passed = False
                    stopped_early_reason = f"sst_delta_nll_step_{step} ({g_rep['sst_val_delta_nll']:+.5f})"
                    logger.warning(
                        "[SAFETY GUARD TRIP] %s -> rollback to step %d", stopped_early_reason, last_safe_step
                    )
                    break
                if g_rep["strat20_mean_gen_tokens"] > args.max_mean_gen_tokens:
                    mid_guard_passed = False
                    stopped_early_reason = f"strat20_len_step_{step} ({g_rep['strat20_mean_gen_tokens']:.1f})"
                    logger.warning(
                        "[SAFETY GUARD TRIP] %s -> rollback to step %d", stopped_early_reason, last_safe_step
                    )
                    break

            if step % args.save_every == 0 or step == args.num_steps:
                pe, pc = save_w52_ckpt(f"step_{step:02d}", step_rec)
                torch.save(
                    {"optimizer": optimizer.state_dict(), "replay_entries": replay_buf.entries, "step": step},
                    str(ckpt_root / f"w52_state_step_{step:02d}.pt"),
                )
                if mid_guard_passed and mean_k3 <= args.max_k3_kl and mean_tok <= args.max_mean_gen_tokens:
                    last_safe_step = step
                    last_safe_exp_ckpt, last_safe_ctrl_ckpt = pe, pc
                recent_rew = float(np.mean([s["mean_reward"] for s in step_logs[-5:]]))
                if (
                    mid_guard_passed
                    and recent_rew > best_score
                    and mean_k3 <= args.max_k3_kl
                    and mean_tok <= args.max_mean_gen_tokens
                ):
                    best_score = recent_rew
                    best_step = step
                    save_w52_ckpt("best", {**step_rec, "ma5_reward": round(recent_rew, 4)})

            telemetry_path.write_text(
                json.dumps(
                    {
                        "wave": "wave5_2_mimimo",
                        "status": "running",
                        "fast_decode": "triton_gather_mm",
                        "fused_profile_status": active_fused_profile,
                        "step0_max_abs": step0_max_abs,
                        "anchor_sst_val_nll": round(anchor_sst_val_nll, 5),
                        "steps_completed": len(step_logs),
                        "best_step": best_step,
                        "best_ma5_reward": round(best_score, 4),
                        "last_safe_step": last_safe_step,
                        "rollouts_jsonl": str(rollout_writer.path),
                        "persisted_rollouts_total": rollout_writer.total_persisted,
                        "guard_logs": guard_logs,
                        "step_logs": step_logs,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        drift_audit = verify_zero_drift()
        if stopped_early_reason:
            assert last_safe_exp_ckpt is not None and last_safe_ctrl_ckpt is not None
            load_w52_weights_from_paths(last_safe_exp_ckpt, last_safe_ctrl_ckpt)
            pe_rb, pc_rb = save_w52_ckpt(
                f"rollback_step_{last_safe_step:02d}",
                {"rolled_back_to_step": last_safe_step, "reason": stopped_early_reason},
            )
            shutil.copy2(pe_rb, ckpt_root / "expert_lora_model.safetensors")
            shutil.copy2(pc_rb, ckpt_root / "mimimo_control_model.safetensors")
            selected_ckpt = last_safe_exp_ckpt.name
        else:
            pe_f, pc_f = save_w52_ckpt("final", step_logs[-1] if step_logs else {})
            shutil.copy2(pe_f, ckpt_root / "expert_lora_model.safetensors")
            shutil.copy2(pc_f, ckpt_root / "mimimo_control_model.safetensors")
            selected_ckpt = pe_f.name

        sync_lora_into_orig_for_decode()
        mimimo_ctrl.mode = "off"
        mimimo_ctrl.control_enabled = True
        final_sst_nll = eval_sst_val_nll()
        restore_anchor_into_orig()

        final_telem = {
            "wave": "wave5_2_mimimo",
            "fast_decode": "triton_gather_mm",
            "fused_profile_status": active_fused_profile,
            "from_stock_base": bool(args.from_stock_base),
            "wc_live_weight": float(args.wc_live_weight),
            "wc_policy_mode": str(args.wc_policy_mode),
            "step_metrics_jsonl": str(step_metrics_jsonl_path),
            "status": "stopped_by_guard" if stopped_early_reason else "completed",
            "stopped_early_reason": stopped_early_reason,
            "selected_deploy_ckpt": selected_ckpt,
            "step0_max_abs": step0_max_abs,
            "anchor_sst_val_nll": round(anchor_sst_val_nll, 5),
            "final_sst_val_nll": round(final_sst_nll, 5),
            "final_sst_val_delta_nll": round(final_sst_nll - anchor_sst_val_nll, 5),
            "sha256_drift_audit": drift_audit,
            "control_telemetry_final": mimimo_ctrl.get_control_telemetry(),
            "steps_completed": len(step_logs),
            "total_verified_rollouts": len(step_logs) * args.prompts_per_step * args.rollouts_per_prompt,
            "rollouts_jsonl": str(rollout_writer.path),
            "persisted_rollouts_total": rollout_writer.total_persisted,
            "best_step": best_step,
            "best_ma5_reward": round(best_score, 4),
            "last_safe_step": last_safe_step,
            "replay_buf_final": replay_buf.stats(),
            "guard_logs": guard_logs,
            "step_logs": step_logs,
            "total_wall_s": round(time.monotonic() - t_all0, 2),
        }
        telemetry_path.write_text(json.dumps(final_telem, indent=2) + "\n", encoding="utf-8")
        logger.info(
            "=== [Wave5.2-MiMiMo RLVR COMPLETE] status=%s | steps=%d | SST dNLL=%+.5f | drift=%s | wall=%.1fs ===",
            final_telem["status"],
            final_telem["steps_completed"],
            final_telem["final_sst_val_delta_nll"],
            drift_audit["status"],
            final_telem["total_wall_s"],
        )
    finally:
        mimimo_ctrl.uninstall()
        rspo_collector.uninstall()
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
