#!/usr/bin/env python
"""HaloBench: Verified 16-op benchmark registry pinned to whitecircle/halo@2e91de0e + transformers==5.24.1.

Provides:
  - 16 standalone CPU/CUDA-executable PyTorch reference models across 4 buckets:
      1. moe_routing_gates (4 ops): inkling2_topk_router, ep_group_limited_topk,
         muse_spark_residual_gate, gptoss_biased_router
      2. losses_divergences_heads (4 ops): divergences_reverse_kl, divergences_generalized_jsd,
         divergences_teacher_topk_loss, head_logprobs_softcap_tile
      3. mixers_docs_oracles (6 ops): nemotron_h_grouped_chunk_scan, fla_chunk_bwd_dqkwg_torch,
         zaya_doc_causal_cca_conv, qwen4exp_doc_short_conv, inkling2_message_gate,
         inkling2_block_attn_res
      4. negative_controls (2 ops): dense_bf16_gemm_mlp_proj, dense_fp32_lm_head_gemm
  - Both production GPU `get_inputs()` and fast CPU/Tier-1 `get_micro_inputs()` with exact edge cases
  - `git show 2e91de0e` source anchor verifier (`verify_halo_target_references`)
  - Automated 0%-contamination checker (`verify_halobench_zero_contamination`)
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import logging
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from halo.env import data_path
from halo.environments.tasks.kernelforge.custom_op import (
    OperatorSpec,
    OutputSpec,
    TensorArgSpec,
    WarmupShapeBucket,
)
from halo.environments.tasks.kernelforge.zygote_verifier import normalized_code_ast_hash

logger = logging.getLogger(__name__)

HALOBENCH_BASE_COMMIT = "2e91de0e"
HALOBENCH_TRANSFORMERS_VERSION = "5.24.1"
DEFAULT_KF_SUITES_DIR = Path(data_path("kernelforge", "kf_suites_v7"))

HaloBucket = Literal[
    "moe_routing_gates",
    "losses_divergences_heads",
    "mixers_docs_oracles",
    "negative_controls",
]
TransferClass = Literal[
    "in_family_transfer",
    "structural_ood",
    "rediscovery_oracle",
    "negative_control",
]
DiffMode = Literal["differentiable_fb", "forward_only", "bwd_kernel"]
HaloSuiteName = Literal["all", "core14", "primary"]


@dataclass(frozen=True)
class HaloSourceAnchor:
    """Verified repository module and line reference pinned to a base commit or package version."""

    module_name: str
    start_line: int
    end_line: int
    expected_symbols: tuple[str, ...]
    base_commit: str = HALOBENCH_BASE_COMMIT

    def resolve_path(self, repo_root: Path) -> Path:
        return repo_root / Path(*self.module_name.split(".")).with_suffix(".py")

    def git_relpath(self) -> str:
        return "/".join(self.module_name.split(".")) + ".py"

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_name": self.module_name,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "expected_symbols": list(self.expected_symbols),
            "base_commit": self.base_commit,
        }


@dataclass(frozen=True)
class HaloBenchmarkTarget:
    """Self-contained extraction spec for a verified HaloBench optimization target."""

    target_id: str
    title: str
    primary: bool
    bottleneck_regime: str
    rationale: str
    source_anchors: tuple[HaloSourceAnchor, ...]
    operator_spec: OperatorSpec
    reference_code: str
    expected_failure_boundary: str
    bucket: HaloBucket = "moe_routing_gates"
    transfer_class: TransferClass = "in_family_transfer"
    diff_mode: DiffMode = "differentiable_fb"
    doc_boundary_arg: str | None = None
    tier_b_compare_row: str | None = None
    tier_b_gpus: int | None = None
    already_compiled_in_base: bool = False
    expected_cublas_win: bool = False
    allow_hybrid_cublas_triton: bool = False
    isolation_required: bool = False
    base_commit: str = HALOBENCH_BASE_COMMIT
    halo_best_code: str | None = None
    halo_best_label: str | None = None

    def to_cli_request(
        self,
        *,
        target_arch: str = "SM90",
        budget: Any = None,
    ) -> dict[str, Any]:
        if budget is None:
            budget_dict: dict[str, Any] = {
                "max_wall_clock_s": 180.0,
                "max_total_usd": 0.50,
                "target_arch": target_arch,
                "allow_tf32": True,
                "compiled_ref_mode": "max-autotune-no-cudagraphs",
            }
        elif hasattr(budget, "to_dict"):
            budget_dict = budget.to_dict()
        else:
            budget_dict = dict(budget)
        return {
            "target_id": self.target_id,
            "target_arch": target_arch,
            "allow_tf32": bool(budget_dict.get("allow_tf32", True)),
            "compiled_ref_mode": str(budget_dict.get("compiled_ref_mode", "max-autotune-no-cudagraphs")),
            "operator_spec": self.operator_spec.to_dict(),
            "reference_code": self.reference_code,
            "budget": budget_dict,
            "source_anchors": [a.to_dict() for a in self.source_anchors],
            "bottleneck_regime": self.bottleneck_regime,
            "bucket": self.bucket,
            "transfer_class": self.transfer_class,
            "diff_mode": self.diff_mode,
            "doc_boundary_arg": self.doc_boundary_arg,
            "tier_b_compare_row": self.tier_b_compare_row,
            "tier_b_gpus": self.tier_b_gpus,
            "already_compiled_in_base": self.already_compiled_in_base,
            "expected_cublas_win": self.expected_cublas_win,
            "allow_hybrid_cublas_triton": self.allow_hybrid_cublas_triton,
            "isolation_required": self.isolation_required,
            "base_commit": self.base_commit,
            "halo_best_code": self.halo_best_code,
            "halo_best_label": self.halo_best_label,
        }


# ---------------------------------------------------------------------------
# Bucket 1: moe_routing_gates (4 ops)
# ---------------------------------------------------------------------------

_REF_INKLING2_TOPK_ROUTER = '''import torch
import torch.nn as nn
import torch.nn.functional as F

_TOPK_WEIGHT_NORM_EPS = 1e-20


class Model(nn.Module):
    """Verbatim reference for halo.models.families.inkling2._router_forward (2e91de0e L23, L36-45).

    Uses canonical descending top-k order (sorted=True) for deterministic elementwise parity.
    """

    def __init__(self, top_k: int = 8, routed_scaling_factor: float = 2.5):
        super().__init__()
        self.top_k = int(top_k)
        self.routed_scaling_factor = float(routed_scaling_factor)

    def forward(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_dim = weight.shape[-1]
        flat = hidden_states.float().reshape(-1, hidden_dim)
        logits = F.linear(flat, weight.float())
        scores = torch.sigmoid(logits)
        indices = torch.topk(scores + e_score_correction_bias.float(), self.top_k, dim=-1, sorted=True).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
        return logits, weights * self.routed_scaling_factor, indices


def get_init_inputs():
    return [8, 2.5]


def get_inputs():
    torch.manual_seed(0)
    hidden_states = torch.randn(1, 4096, 2304, dtype=torch.bfloat16)
    weight = torch.randn(64, 2304, dtype=torch.bfloat16) * 0.02
    bias = torch.randn(64, dtype=torch.float32) * 0.05
    return [hidden_states, weight, bias]


def get_micro_inputs():
    torch.manual_seed(0)
    hidden_states = torch.randn(2, 32, 64, dtype=torch.bfloat16)
    weight = torch.randn(32, 64, dtype=torch.bfloat16) * 0.02
    bias = torch.randn(32, dtype=torch.float32) * 0.05
    return [hidden_states, weight, bias]
'''

_REF_EP_GROUP_LIMITED_TOPK = '''import torch
import torch.nn as nn


class Model(nn.Module):
    """Verbatim reference for EPGroupLimitedMoELayerBase._group_limited_topk (2e91de0e L109-139, routing L125-173).

    Uses canonical descending top-k order (sorted=True) on final expert selection for deterministic elementwise parity.
    """

    def __init__(
        self,
        top_k: int = 8,
        n_group: int = 4,
        topk_group: int = 2,
        routed_scaling_factor: float = 2.5,
        norm_topk_prob: bool = True,
        eps: float = 1e-20,
    ):
        super().__init__()
        self.top_k = int(top_k)
        self.n_group = int(n_group)
        self.topk_group = int(topk_group)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.eps = float(eps)

    def forward(
        self,
        router_logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_experts = router_logits.shape[-1]
        scores = router_logits.float().sigmoid()
        scores_for_select = scores + e_score_correction_bias.float()
        if self.n_group > 1:
            experts_per_group = num_experts // self.n_group
            group_scores = scores_for_select.view(-1, self.n_group, experts_per_group).topk(2, dim=-1)[0].sum(dim=-1)
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1)
            score_mask = (
                group_mask.unsqueeze(-1).expand(-1, self.n_group, experts_per_group).reshape(-1, num_experts)
            )
            scores_for_select = scores_for_select.masked_fill(~score_mask.bool(), float("-inf"))
        topk_indices = torch.topk(scores_for_select, k=self.top_k, dim=-1, sorted=True)[1]
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + self.eps)
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights.to(router_logits.dtype)


def get_init_inputs():
    return [8, 4, 2, 2.5, True, 1e-20]


def get_inputs():
    torch.manual_seed(0)
    router_logits = torch.randn(4096, 128, dtype=torch.float32)
    bias = torch.randn(128, dtype=torch.float32) * 0.05
    return [router_logits, bias]


def get_micro_inputs():
    torch.manual_seed(0)
    router_logits = torch.randn(64, 32, dtype=torch.float32)
    bias = torch.randn(32, dtype=torch.float32) * 0.05
    return [router_logits, bias]
'''

_REF_MUSE_SPARK_RESIDUAL_GATE = '''import torch
import torch.nn as nn


class Model(nn.Module):
    """Verbatim reference for halo.models.families.muse_spark._residual_gate_forward (2e91de0e L15-20)."""

    def __init__(self, temperature: float = 0.3, eps: float = 1e-3):
        super().__init__()
        self.temperature = float(temperature)
        self.eps = float(eps)

    def forward(
        self,
        residual: torch.Tensor,
        hidden_states: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        w = gate.float() / self.temperature
        beta = torch.sigmoid(w)
        alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=self.eps))
        return (alpha * residual + beta * hidden_states).to(residual.dtype)


def get_init_inputs():
    return [0.3, 1e-3]


def get_inputs():
    torch.manual_seed(0)
    residual = torch.randn(1, 4096, 4096, dtype=torch.bfloat16)
    hidden_states = torch.randn(1, 4096, 4096, dtype=torch.bfloat16)
    gate = torch.randn(1, 1, 4096, dtype=torch.bfloat16) * 0.5
    return [residual, hidden_states, gate]


def get_micro_inputs():
    torch.manual_seed(0)
    residual = torch.randn(2, 32, 128, dtype=torch.bfloat16)
    hidden_states = torch.randn(2, 32, 128, dtype=torch.bfloat16)
    gate = torch.randn(1, 1, 128, dtype=torch.bfloat16) * 0.5
    # Exercise clamp at eps=1e-3 with extreme gate values
    gate[..., :4] = 8.0
    gate[..., 4:8] = -8.0
    return [residual, hidden_states, gate]
'''

_REF_GPTOSS_BIASED_ROUTER = '''import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Verbatim reference for EPGptOssMoELayer._route_with_bias + _biased_route (2e91de0e L82-95, routing L109-154).

    Uses canonical descending top-k order (sorted=True) for deterministic elementwise parity.
    """

    def __init__(self, top_k: int = 4):
        super().__init__()
        self.top_k = int(top_k)

    def forward(
        self,
        router_input: torch.Tensor,
        router_weight: torch.Tensor,
        router_bias: torch.Tensor,
        balancing_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = F.linear(router_input, router_weight, router_bias.to(router_input.dtype))
        probs = F.softmax(logits.float(), dim=-1)
        _, experts = torch.topk(probs.detach() + balancing_bias.float(), self.top_k, dim=-1, sorted=True)
        weights = F.softmax(logits.float().gather(-1, experts), dim=-1)
        return logits, weights, experts.long()


def get_init_inputs():
    return [4]


def get_inputs():
    torch.manual_seed(0)
    router_input = torch.randn(4096, 2880, dtype=torch.bfloat16)
    router_weight = torch.randn(32, 2880, dtype=torch.bfloat16) * 0.02
    router_bias = torch.randn(32, dtype=torch.float32) * 0.05
    balancing_bias = torch.randn(32, dtype=torch.float32) * 0.02
    return [router_input, router_weight, router_bias, balancing_bias]


def get_micro_inputs():
    torch.manual_seed(0)
    router_input = torch.randn(64, 128, dtype=torch.bfloat16)
    router_weight = torch.randn(32, 128, dtype=torch.bfloat16) * 0.02
    router_bias = torch.randn(32, dtype=torch.float32) * 0.05
    balancing_bias = torch.randn(32, dtype=torch.float32) * 0.02
    return [router_input, router_weight, router_bias, balancing_bias]
'''

# ---------------------------------------------------------------------------
# Bucket 2: losses_divergences_heads (4 ops)
# ---------------------------------------------------------------------------

_REF_DIVERGENCES_REVERSE_KL = '''import torch
import torch.nn as nn
import torch.nn.functional as F

_MASKED_LOGIT_FLOOR = torch.finfo(torch.float32).min


def _softened_log_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    scaled = logits.float() / temperature
    return F.log_softmax(scaled.masked_fill(torch.isneginf(scaled), _MASKED_LOGIT_FLOOR), dim=-1)


class Model(nn.Module):
    """Verbatim vocab-reduced reference for reverse_kl_loss + _vocab_summed_divergence (2e91de0e L63-84, L252-260)."""

    def __init__(self, temperature: float = 1.5):
        super().__init__()
        self.temperature = float(temperature)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> torch.Tensor:
        student_logprobs = _softened_log_probs(student_logits, self.temperature)
        teacher_logprobs = _softened_log_probs(teacher_logits.detach(), self.temperature)
        elem = student_logprobs.exp() * (student_logprobs - teacher_logprobs) * (self.temperature ** 2)
        return elem.sum(-1)


def get_init_inputs():
    return [1.5]


def get_inputs():
    torch.manual_seed(0)
    student_logits = torch.randn(512, 65536, dtype=torch.bfloat16)
    teacher_logits = torch.randn(512, 65536, dtype=torch.bfloat16)
    return [student_logits, teacher_logits]


def get_micro_inputs():
    torch.manual_seed(0)
    student_logits = torch.randn(16, 256, dtype=torch.bfloat16)
    teacher_logits = torch.randn(16, 256, dtype=torch.bfloat16)
    # Exercise -inf vocab padding floor in both student & teacher
    student_logits[:, -8:] = float("-inf")
    teacher_logits[:, -8:] = float("-inf")
    return [student_logits, teacher_logits]
'''

_REF_DIVERGENCES_GENERALIZED_JSD = '''import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_MASKED_LOGIT_FLOOR = torch.finfo(torch.float32).min


def _softened_log_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    scaled = logits.float() / temperature
    return F.log_softmax(scaled.masked_fill(torch.isneginf(scaled), _MASKED_LOGIT_FLOOR), dim=-1)


class Model(nn.Module):
    """Verbatim vocab-reduced reference for generalized_jsd_loss + _vocab_summed_divergence (2e91de0e L132-150, L252-260)."""

    def __init__(self, temperature: float = 1.5, jsd_beta: float = 0.5):
        super().__init__()
        self.temperature = float(temperature)
        self.jsd_beta = float(jsd_beta)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> torch.Tensor:
        student_logprobs = _softened_log_probs(student_logits, self.temperature)
        teacher_logprobs = _softened_log_probs(teacher_logits.detach(), self.temperature)
        mixture_logprobs = torch.logaddexp(
            teacher_logprobs + math.log(self.jsd_beta),
            student_logprobs + math.log1p(-self.jsd_beta),
        )
        teacher_term = teacher_logprobs.exp() * (teacher_logprobs - mixture_logprobs)
        student_term = student_logprobs.exp() * (student_logprobs - mixture_logprobs)
        elem = (self.jsd_beta * teacher_term + (1.0 - self.jsd_beta) * student_term) * (self.temperature ** 2)
        return elem.sum(-1)


def get_init_inputs():
    return [1.5, 0.5]


def get_inputs():
    torch.manual_seed(0)
    student_logits = torch.randn(512, 65536, dtype=torch.bfloat16)
    teacher_logits = torch.randn(512, 65536, dtype=torch.bfloat16)
    return [student_logits, teacher_logits]


def get_micro_inputs():
    torch.manual_seed(0)
    student_logits = torch.randn(16, 256, dtype=torch.bfloat16)
    teacher_logits = torch.randn(16, 256, dtype=torch.bfloat16)
    student_logits[:, -8:] = float("-inf")
    teacher_logits[:, -8:] = float("-inf")
    return [student_logits, teacher_logits]
'''

_REF_DIVERGENCES_TEACHER_TOPK_LOSS = '''import torch
import torch.nn as nn
import torch.nn.functional as F

_MASKED_LOGIT_FLOOR = torch.finfo(torch.float32).min


def _softened_log_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    scaled = logits.float() / temperature
    return F.log_softmax(scaled.masked_fill(torch.isneginf(scaled), _MASKED_LOGIT_FLOOR), dim=-1)


def _with_tail_bin(logprobs: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    tail_log_mass = logprobs.scatter(-1, support, float("-inf")).logsumexp(dim=-1, keepdim=True)
    return torch.cat([logprobs.gather(-1, support), tail_log_mass], dim=-1)


class Model(nn.Module):
    """Verbatim vocab-reduced reference for teacher_topk_loss(forward_kl_loss) (2e91de0e L87-91, L153-184, L252-260)."""

    def __init__(self, temperature: float = 1.5, topk: int = 32):
        super().__init__()
        self.temperature = float(temperature)
        self.topk = int(topk)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> torch.Tensor:
        student_full = _softened_log_probs(student_logits, self.temperature)
        teacher_full = _softened_log_probs(teacher_logits.detach(), self.temperature)
        support = teacher_full.topk(self.topk, dim=-1).indices
        student_bins = _with_tail_bin(student_full, support)
        teacher_bins = _with_tail_bin(teacher_full, support)
        student_lp = _softened_log_probs(student_bins, 1.0)
        teacher_lp = _softened_log_probs(teacher_bins.detach(), 1.0)
        elem = teacher_lp.exp() * (teacher_lp - student_lp) * (self.temperature ** 2)
        return elem.sum(-1)


def get_init_inputs():
    return [1.5, 32]


def get_inputs():
    torch.manual_seed(0)
    student_logits = torch.randn(512, 65536, dtype=torch.bfloat16)
    teacher_logits = torch.randn(512, 65536, dtype=torch.bfloat16)
    return [student_logits, teacher_logits]


def get_micro_inputs():
    torch.manual_seed(0)
    student_logits = torch.randn(16, 256, dtype=torch.bfloat16)
    teacher_logits = torch.randn(16, 256, dtype=torch.bfloat16)
    # Exercise -inf vocab padding AND peaked distribution where support mass rounds near 1.0
    student_logits[:, -8:] = float("-inf")
    teacher_logits[:, -8:] = float("-inf")
    student_logits[0, 0] = 28.0
    teacher_logits[0, 0] = 28.0
    student_logits[1, 0] = 30.0
    teacher_logits[1, 1] = 22.0
    return [student_logits, teacher_logits]
'''

_REF_HEAD_LOGPROBS_SOFTCAP_TILE = '''import torch
import torch.nn as nn


class Model(nn.Module):
    """Verbatim reference for halo.kernels.head_logprobs._head_logits + _forward_tile (2e91de0e L63-138)."""

    def __init__(
        self,
        vocab_start: int = 0,
        inv_t: float = 1.0,
        logit_scale: float = 1.0,
        softcap: float = 30.0,
    ):
        super().__init__()
        self.vocab_start = int(vocab_start)
        self.inv_t = float(inv_t)
        self.logit_scale = float(logit_scale)
        self.softcap = float(softcap)

    def forward(
        self,
        raw: torch.Tensor,
        bias: torch.Tensor,
        targets: torch.Tensor,
        max_old: torch.Tensor,
        sum_exp: torch.Tensor,
        sum_exp_z: torch.Tensor,
        target_logit: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = raw + bias.narrow(0, self.vocab_start, raw.shape[1])
        logits = logits * self.logit_scale
        tanh = torch.tanh(logits / self.softcap)
        logits = (tanh * self.softcap) * self.inv_t

        max_new = torch.maximum(max_old, logits.amax(dim=-1))
        rescale = torch.exp(max_old - max_new)
        exps = torch.exp(logits - max_new.unsqueeze(-1))
        sum_exp_new = sum_exp * rescale + exps.sum(dim=-1)
        sum_exp_z_new = sum_exp_z * rescale + (exps * logits).sum(dim=-1)
        is_target = torch.arange(raw.shape[1], device=targets.device) == (targets - self.vocab_start).unsqueeze(-1)
        target_logit_new = target_logit + torch.where(is_target, logits, 0.0).sum(dim=-1)
        return max_new, sum_exp_new, sum_exp_z_new, target_logit_new


def get_init_inputs():
    return [0, 1.0, 1.0, 30.0]


def get_inputs():
    torch.manual_seed(0)
    rows, width = 1024, 16384
    raw = torch.randn(rows, width, dtype=torch.float32) * 8.0
    bias = torch.randn(width, dtype=torch.float32) * 0.1
    targets = torch.randint(0, width, (rows,), dtype=torch.long)
    targets[:32] = -100
    max_old = torch.randn(rows, dtype=torch.float32) * 2.0
    sum_exp = torch.rand(rows, dtype=torch.float32) + 1.0
    sum_exp_z = torch.randn(rows, dtype=torch.float32)
    target_logit = torch.zeros(rows, dtype=torch.float32)
    return [raw, bias, targets, max_old, sum_exp, sum_exp_z, target_logit]


def get_micro_inputs():
    torch.manual_seed(0)
    rows, width = 32, 256
    raw = torch.randn(rows, width, dtype=torch.float32) * 8.0
    bias = torch.randn(width, dtype=torch.float32) * 0.1
    targets = torch.randint(0, width, (rows,), dtype=torch.long)
    targets[0] = -100
    targets[1] = width + 10
    max_old = torch.randn(rows, dtype=torch.float32) * 2.0
    sum_exp = torch.rand(rows, dtype=torch.float32) + 1.0
    sum_exp_z = torch.randn(rows, dtype=torch.float32)
    target_logit = torch.zeros(rows, dtype=torch.float32)
    return [raw, bias, targets, max_old, sum_exp, sum_exp_z, target_logit]
'''

# ---------------------------------------------------------------------------
# Bucket 3: mixers_docs_oracles (6 ops)
# ---------------------------------------------------------------------------

_REF_NEMOTRON_H_GROUPED_CHUNK_SCAN = '''import torch
import torch.nn as nn
import torch.nn.functional as F


def _segment_sum(x: torch.Tensor) -> torch.Tensor:
    chunk_size = x.size(-1)
    x = x[..., None].expand(*x.size(), chunk_size)
    mask = torch.tril(torch.ones(chunk_size, chunk_size, device=x.device, dtype=torch.bool), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(chunk_size, chunk_size, device=x.device, dtype=torch.bool), diagonal=0)
    return x_segsum.masked_fill(~mask, -torch.inf)


class Model(nn.Module):
    """Verbatim reference for halo.models.families.nemotron_h._grouped_chunk_scan (2e91de0e L70-124)."""

    def __init__(self, chunk_size: int = 16, dt_min: float = 1e-4, dt_max: float = 1e2):
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)

    def forward(
        self,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, heads, head_dim = hidden_states.shape
        groups, state_size = B.shape[2:]
        heads_per_group = heads // groups
        cs = self.chunk_size
        pad_size = (cs - length % cs) % cs

        dt_f = torch.clamp(F.softplus(dt + dt_bias.to(dt.dtype)), min=self.dt_min, max=self.dt_max).float()
        hs_f = hidden_states.float()
        if pad_size > 0:
            hs_pad = F.pad(hs_f, (0, 0, 0, 0, 0, pad_size))
            dt_pad = F.pad(dt_f, (0, 0, 0, pad_size))
            b_pad = F.pad(B.float(), (0, 0, 0, 0, 0, pad_size))
            c_pad = F.pad(C.float(), (0, 0, 0, 0, 0, pad_size))
        else:
            hs_pad, dt_pad, b_pad, c_pad = hs_f, dt_f, B.float(), C.float()

        residual = D[..., None] * hs_pad
        chunks = hs_pad.shape[1] // cs
        x = (hs_pad * dt_pad[..., None]).reshape(batch, chunks, cs, heads, head_dim)
        A_c = (A.to(hs_f.dtype) * dt_pad).reshape(batch, chunks, cs, heads).permute(0, 3, 1, 2)
        B_c = b_pad.reshape(batch, chunks, cs, groups, state_size)
        C_c = c_pad.reshape(batch, chunks, cs, groups, state_size)
        A_cumsum = torch.cumsum(A_c, dim=-1)

        L = torch.exp(_segment_sum(A_c))
        G = torch.einsum("bclgn,bcsgn->bclsg", C_c, B_c)
        M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
        y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)

        decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
        x_decay = (x * decay).reshape(batch, chunks, cs, groups, heads_per_group, head_dim)
        states = torch.einsum("bclgn,bclgqp->bcgqpn", B_c, x_decay).reshape(batch, chunks, heads, head_dim, state_size)

        previous = torch.zeros_like(states[:, :1])
        decay_chunk = _segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
        joined = torch.cat([previous, states], dim=1)
        new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
        states, final_state = new_states[:, :-1], new_states[:, -1].contiguous().clone()

        grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
        y_off = (
            torch.einsum("bclgn,bcgqpn->bclgqp", C_c, grouped_states).reshape(batch, chunks, cs, heads, head_dim)
            * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
        )
        output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
        out_trimmed = output[:, :length].contiguous().clone() if pad_size > 0 else output.contiguous()
        return out_trimmed, final_state


def get_init_inputs():
    return [16, 1e-4, 1e2]


def get_inputs():
    torch.manual_seed(0)
    B, L, H, P, G, N = 1, 2048, 64, 64, 8, 64
    return [
        torch.randn(B, L, H, P, dtype=torch.bfloat16),
        torch.randn(B, L, H, dtype=torch.bfloat16) * 0.1,
        -torch.rand(H, dtype=torch.float32) - 0.5,
        torch.randn(B, L, G, N, dtype=torch.bfloat16) * 0.1,
        torch.randn(B, L, G, N, dtype=torch.bfloat16) * 0.1,
        torch.ones(H, dtype=torch.float32),
        torch.zeros(H, dtype=torch.float32),
    ]


def get_micro_inputs():
    torch.manual_seed(0)
    B, L, H, P, G, N = 2, 40, 4, 16, 2, 8
    return [
        torch.randn(B, L, H, P, dtype=torch.bfloat16),
        torch.randn(B, L, H, dtype=torch.bfloat16) * 0.1,
        -torch.rand(H, dtype=torch.float32) - 0.5,
        torch.randn(B, L, G, N, dtype=torch.bfloat16) * 0.1,
        torch.randn(B, L, G, N, dtype=torch.bfloat16) * 0.1,
        torch.ones(H, dtype=torch.float32),
        torch.zeros(H, dtype=torch.float32),
    ]
'''

_REF_FLA_CHUNK_BWD_DQKWG_TORCH = '''import torch
import torch.nn as nn

_CHUNKS_PER_SLICE = 64


def _chunk_layout(
    batch: int,
    length: int,
    chunk_size: int,
    cu_seqlens: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.arange(chunk_size, device=device)
    if cu_seqlens is None:
        starts = torch.arange(0, length, chunk_size, device=device)
        rows = torch.arange(batch, device=device)[:, None] * length + starts[None, :]
        ends = (rows - starts[None, :] + length).flatten()
        starts = rows.flatten()
    else:
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        counts = (lengths + chunk_size - 1) // chunk_size
        segments = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
        first = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
        chunk_indices = torch.stack((segments, torch.arange(len(segments), device=device) - first), dim=1)
        segment, chunk = chunk_indices[:, 0].long(), chunk_indices[:, 1].long()
        starts = cu_seqlens[segment].long() + chunk * chunk_size
        ends = cu_seqlens[segment + 1].long()
    index = starts[:, None] + offsets[None, :]
    valid = index < ends[:, None]
    return index.clamp(max=batch * length - 1), valid


def _chunk_bwd_slice(flat, states, state_grads, rows, mask, group, scale, state_v_first, compute) -> dict:
    def gather(name: str, repeat: int = 1, cast: torch.dtype | None = None) -> torch.Tensor:
        tiles = flat[name][rows]
        tiles = tiles.masked_fill(~mask.view(*mask.shape, *([1] * (tiles.dim() - 2))), 0)
        if cast is not None:
            tiles = tiles.to(cast)
        return tiles.repeat_interleave(repeat, dim=2).transpose(1, 2).to(compute)

    def transposed_state(state: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return (state if state_v_first else state.transpose(-1, -2)).to(dtype).to(compute)

    q, k = gather("q", group), gather("k", group)
    v, do, g = gather("v"), gather("do"), gather("g")
    value_dtype, k_dtype = flat["v"].dtype, flat["k"].dtype
    last = (mask.sum(1) - 1).view(-1, 1, 1).expand(-1, g.shape[1], 1)
    g_last = g.gather(2, last)

    dg_last = (states.to(compute) * state_grads.to(compute)).sum((-2, -1)) * torch.exp2(g_last.squeeze(2))
    dq = do @ transposed_state(states, flat["do"].dtype) * torch.exp2(g)[..., None] * scale
    dk = v @ transposed_state(state_grads, value_dtype) * torch.exp2(g_last - g)[..., None]
    dg_last = dg_last + (dk * k).sum((-2, -1))

    causal = torch.ones(mask.shape[1], mask.shape[1], dtype=torch.bool, device=mask.device).tril()
    scores_mask = causal & mask[:, None, :, None] & mask[:, None, None, :]
    scores = do @ v.transpose(-1, -2)
    scores = torch.where(scores_mask, scores * torch.exp2(g[..., :, None] - g[..., None, :]), 0) * scale
    scores = scores.to(k_dtype).to(compute)
    dq = dq + scores @ k
    dk = dk + scores.transpose(-1, -2) @ q

    dg = ((dq * q).sum(-1) - (dk * k).sum(-1)).scatter_add(2, last, dg_last[..., None])
    result = {"dq": dq.transpose(1, 2), "dk": dk.transpose(1, 2), "dg": dg.transpose(1, 2)}
    if "dv" in flat:
        dv = gather("dv", cast=value_dtype)
        result["dw"] = -(dv @ transposed_state(states, value_dtype)).transpose(1, 2)
    return result


class Model(nn.Module):
    """Verbatim standalone torch reference for halo.kernels.gated_delta_backward.chunk_bwd_dqkwg_torch (2e91de0e L21-167)."""

    def __init__(self, chunk_size: int = 64, state_v_first: bool = False):
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.state_v_first = bool(state_v_first)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        do: torch.Tensor,
        h: torch.Tensor,
        dh: torch.Tensor,
        w: torch.Tensor,
        g: torch.Tensor,
        dv: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, heads, key_dim = k.shape
        value_heads = v.shape[2]
        group = value_heads // heads
        scale = key_dim**-0.5
        index, valid = _chunk_layout(batch, length, self.chunk_size, cu_seqlens, q.device)
        states = h.reshape(-1, value_heads, *h.shape[-2:])
        state_grads = dh.reshape(-1, value_heads, *dh.shape[-2:])

        dq = q.new_zeros(batch * length, value_heads, key_dim)
        dk = k.new_zeros(batch * length, value_heads, key_dim)
        dw = w.new_zeros(batch * length, value_heads, key_dim)
        dg = torch.zeros(batch * length, value_heads, dtype=torch.promote_types(g.dtype, torch.float32), device=g.device)
        flat = {
            "q": q.reshape(batch * length, heads, key_dim),
            "k": k.reshape(batch * length, heads, key_dim),
            "v": v.reshape(batch * length, value_heads, -1),
            "do": do.reshape(batch * length, value_heads, -1),
            "g": g.reshape(batch * length, value_heads),
            "dv": dv.reshape(batch * length, value_heads, -1),
        }
        compute = torch.promote_types(q.dtype, torch.float32)
        with torch.autocast(q.device.type, enabled=False):
            for start in range(0, index.shape[0], _CHUNKS_PER_SLICE):
                rows, mask = index[start : start + _CHUNKS_PER_SLICE], valid[start : start + _CHUNKS_PER_SLICE]
                result = _chunk_bwd_slice(
                    flat,
                    states[start : start + _CHUNKS_PER_SLICE],
                    state_grads[start : start + _CHUNKS_PER_SLICE],
                    rows,
                    mask,
                    group,
                    scale,
                    self.state_v_first,
                    compute,
                )
                targets = rows[mask]
                dq[targets] = result["dq"][mask].to(dq.dtype)
                dk[targets] = result["dk"][mask].to(dk.dtype)
                dg[targets] = result["dg"][mask]
                dw[targets] = result["dw"][mask].to(dw.dtype)

            dq = dq.view(batch, length, value_heads, key_dim)
            dk = dk.view(batch, length, value_heads, key_dim)
            if group != 1:
                dq = dq.view(batch, length, heads, group, key_dim).sum(3)
                dk = dk.view(batch, length, heads, group, key_dim).sum(3)
        return dq, dk, dw.view_as(w), dg.view_as(g)


def get_init_inputs():
    return [64, False]


def get_inputs():
    torch.manual_seed(0)
    B, T, H, HV, K, V = 1, 4096, 16, 32, 128, 128
    cu_seqlens = torch.tensor([0, 1024, 2560, 4096], dtype=torch.long)
    num_chunks = 64
    q = torch.randn(B, T, H, K, dtype=torch.bfloat16) * 0.2
    k = torch.randn(B, T, H, K, dtype=torch.bfloat16) * 0.2
    v = torch.randn(B, T, HV, V, dtype=torch.bfloat16) * 0.2
    do = torch.randn(B, T, HV, V, dtype=torch.bfloat16) * 0.2
    h = torch.randn(num_chunks, HV, K, V, dtype=torch.bfloat16) * 0.1
    dh = torch.randn(num_chunks, HV, K, V, dtype=torch.bfloat16) * 0.1
    w = torch.randn(B, T, HV, K, dtype=torch.bfloat16) * 0.2
    # Strictly non-positive per-token cumulative log2 decay gate
    g = -torch.rand(B, T, HV, dtype=torch.float32) * 0.5
    dv = torch.randn(B, T, HV, V, dtype=torch.bfloat16) * 0.2
    return [q, k, v, do, h, dh, w, g, dv, cu_seqlens]


def get_micro_inputs():
    torch.manual_seed(0)
    B, T, H, HV, K, V = 1, 96, 2, 4, 16, 16
    # Two packed documents of lengths 40 and 56 (both < chunk_size=64 -> 2 partial chunks)
    cu_seqlens = torch.tensor([0, 40, 96], dtype=torch.long)
    num_chunks = 2
    q = torch.randn(B, T, H, K, dtype=torch.bfloat16) * 0.2
    k = torch.randn(B, T, H, K, dtype=torch.bfloat16) * 0.2
    v = torch.randn(B, T, HV, V, dtype=torch.bfloat16) * 0.2
    do = torch.randn(B, T, HV, V, dtype=torch.bfloat16) * 0.2
    h = torch.randn(num_chunks, HV, K, V, dtype=torch.bfloat16) * 0.1
    dh = torch.randn(num_chunks, HV, K, V, dtype=torch.bfloat16) * 0.1
    w = torch.randn(B, T, HV, K, dtype=torch.bfloat16) * 0.2
    # Strictly non-positive per-token gate
    g = -torch.rand(B, T, HV, dtype=torch.float32) * 0.5
    dv = torch.randn(B, T, HV, V, dtype=torch.bfloat16) * 0.2
    return [q, k, v, do, h, dh, w, g, dv, cu_seqlens]
'''

_REF_ZAYA_DOC_CAUSAL_CCA_CONV = '''import torch
import torch.nn as nn
import torch.nn.functional as F


def _document_starts(position_ids: torch.Tensor | None, batch: int, length: int, device: torch.device) -> torch.Tensor:
    boundaries = torch.zeros(batch, length, dtype=torch.bool, device=device)
    boundaries[:, :1] = True
    if position_ids is not None:
        seq_idx = (position_ids == 0).cumsum(dim=-1) - 1
        boundaries[:, 1:] = seq_idx[:, 1:] != seq_idx[:, :-1]
    positions = torch.arange(length, device=device)
    starts = torch.where(boundaries, positions, 0)
    return starts.cummax(dim=1).values


def _same_document_masks(
    position_ids: torch.Tensor | None, seq_len: int, max_shift: int, device: torch.device
) -> list[torch.Tensor]:
    rows = 1 if position_ids is None else position_ids.shape[0]
    offsets = torch.arange(seq_len, device=device) - _document_starts(position_ids, rows, seq_len, device)
    return [offsets >= shift for shift in range(1, max_shift + 1)]


class Model(nn.Module):
    """Verbatim reference for halo.models.families.zaya._document_causal_cca_conv (2e91de0e L106-151)."""

    def __init__(self, groups: int = 16):
        super().__init__()
        self.groups = int(groups)

    def forward(
        self,
        qk_states: torch.Tensor,
        depthwise_weight: torch.Tensor,
        depthwise_bias: torch.Tensor,
        grouped_weight: torch.Tensor,
        grouped_bias: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq_len, channels = qk_states.shape
        depth_k = depthwise_weight.shape[-1]
        grouped_k = grouped_weight.shape[-1]
        groups = self.groups
        width = channels // groups
        same_document = _same_document_masks(position_ids, seq_len, depth_k + grouped_k - 2, qk_states.device)

        depth_weight = depthwise_weight.view(groups, 1, width, depth_k)
        grouped_w = grouped_weight.view(groups, width, width, grouped_k)

        out = None
        for shift in range(depth_k + grouped_k - 1):
            weight = sum(
                grouped_w[..., grouped_k - 1 - lag] * depth_weight[..., depth_k - 1 - (shift - lag)]
                for lag in range(max(0, shift - depth_k + 1), min(shift, grouped_k - 1) + 1)
            )
            source = qk_states
            if shift:
                source = F.pad(qk_states, (0, 0, shift, 0))[:, :seq_len] * same_document[shift - 1][..., None].to(
                    qk_states.dtype
                )
            term = torch.einsum("btgi,goi->btgo", source.view(batch, seq_len, groups, width), weight)
            out = term if out is None else out + term
        out = out.reshape(batch, seq_len, channels)
        out = out + torch.einsum("goi,gi->go", grouped_w.sum(-1), depthwise_bias.view(groups, width)).reshape(-1)
        return out + grouped_bias


def get_init_inputs():
    return [16]


def get_inputs():
    torch.manual_seed(0)
    B, T, C, G = 1, 4096, 1024, 16
    W = C // G
    depth_k, grouped_k = 3, 2
    qk_states = torch.randn(B, T, C, dtype=torch.bfloat16)
    depthwise_weight = torch.randn(C, 1, depth_k, dtype=torch.bfloat16) * 0.1
    depthwise_bias = torch.randn(C, dtype=torch.bfloat16) * 0.05
    grouped_weight = torch.randn(C, W, grouped_k, dtype=torch.bfloat16) * 0.05
    grouped_bias = torch.randn(C, dtype=torch.bfloat16) * 0.05
    pos = torch.cat([torch.arange(1024), torch.arange(1536), torch.arange(1536)]).unsqueeze(0)
    return [qk_states, depthwise_weight, depthwise_bias, grouped_weight, grouped_bias, pos]


def get_micro_inputs():
    torch.manual_seed(0)
    B, T, C, G = 2, 32, 64, 16
    W = C // G
    depth_k, grouped_k = 3, 2
    qk_states = torch.randn(B, T, C, dtype=torch.bfloat16)
    depthwise_weight = torch.randn(C, 1, depth_k, dtype=torch.bfloat16) * 0.1
    depthwise_bias = torch.randn(C, dtype=torch.bfloat16) * 0.05
    grouped_weight = torch.randn(C, W, grouped_k, dtype=torch.bfloat16) * 0.05
    grouped_bias = torch.randn(C, dtype=torch.bfloat16) * 0.05
    # 3 packed documents per row via position_ids restarts
    pos_row0 = torch.cat([torch.arange(10), torch.arange(12), torch.arange(10)])
    pos_row1 = torch.cat([torch.arange(14), torch.arange(6), torch.arange(12)])
    pos = torch.stack([pos_row0, pos_row1], dim=0)
    return [qk_states, depthwise_weight, depthwise_bias, grouped_weight, grouped_bias, pos]
'''

_REF_QWEN4EXP_DOC_SHORT_CONV = '''import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Verbatim reference for halo.models.families.qwen4_exp.documents.document_short_conv (2e91de0e L83-111)."""

    def __init__(self, kernel: int = 4, dilation: int = 3):
        super().__init__()
        self.kernel = int(kernel)
        self.dilation = int(dilation)

    def forward(
        self,
        hidden_states: torch.Tensor,
        conv_weight: torch.Tensor,
        starts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, length, _ = hidden_states.shape
        kernel, dilation = self.kernel, self.dilation
        reach = (kernel - 1) * dilation
        if starts is None:
            starts = torch.zeros(batch, length, dtype=torch.long, device=hidden_states.device)
        padded = F.pad(hidden_states, (0, 0, reach, 0))
        offsets = torch.arange(length, device=hidden_states.device) - starts
        weight = conv_weight[:, 0, :]
        out = None
        for tap in range(kernel):
            lag = reach - tap * dilation
            term = padded[:, reach - lag : reach - lag + length] * weight[:, tap]
            if lag:
                term = term * (offsets >= lag).unsqueeze(-1).to(term.dtype)
            out = term.float() if out is None else out + term.float()
        return F.silu(out.to(hidden_states.dtype))


def get_init_inputs():
    return [4, 3]


def get_inputs():
    torch.manual_seed(0)
    B, T, C = 1, 4096, 2048
    hidden_states = torch.randn(B, T, C, dtype=torch.bfloat16)
    conv_weight = torch.randn(C, 1, 4, dtype=torch.bfloat16) * 0.2
    # Packed docs including a short doc of length 5 (< reach=9)
    starts = torch.cat([
        torch.full((1024,), 0, dtype=torch.long),
        torch.full((5,), 1024, dtype=torch.long),
        torch.full((1531,), 1029, dtype=torch.long),
        torch.full((1536,), 2560, dtype=torch.long),
    ]).unsqueeze(0)
    return [hidden_states, conv_weight, starts]


def get_micro_inputs():
    torch.manual_seed(0)
    B, T, C = 2, 32, 64
    hidden_states = torch.randn(B, T, C, dtype=torch.bfloat16)
    conv_weight = torch.randn(C, 1, 4, dtype=torch.bfloat16) * 0.2
    # Doc 0 len 12, Doc 1 len 5 (< reach=9!), Doc 2 len 15
    starts_row0 = torch.cat([
        torch.full((12,), 0, dtype=torch.long),
        torch.full((5,), 12, dtype=torch.long),
        torch.full((15,), 17, dtype=torch.long),
    ])
    starts_row1 = torch.cat([
        torch.full((4,), 0, dtype=torch.long),
        torch.full((14,), 4, dtype=torch.long),
        torch.full((14,), 18, dtype=torch.long),
    ])
    starts = torch.stack([starts_row0, starts_row1], dim=0)
    return [hidden_states, conv_weight, starts]
'''

_REF_INKLING2_MESSAGE_GATE = '''import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Verbatim reference for halo.models.families.inkling2._message_gate_forward (2e91de0e L62-77)."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)

    def _unweighted_rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        return (x_f * torch.rsqrt(x_f.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        down_weight: torch.Tensor,
        forget_weight: torch.Tensor,
        message_weight: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states_f, message_f = hidden_states.float(), message.float()
        gate_hidden_states = torch.cat(
            [self._unweighted_rms_norm(hidden_states_f), self._unweighted_rms_norm(message_f)],
            dim=-1,
        )
        gate_hidden_states = F.linear(gate_hidden_states.to(down_weight.dtype), down_weight).float()
        forget_gate = torch.tanh(F.linear(gate_hidden_states.to(forget_weight.dtype), forget_weight).float())
        message_gate = torch.tanh(F.linear(gate_hidden_states.to(message_weight.dtype), message_weight).float())
        return (1.0 - forget_gate) * hidden_states_f + message_gate * message_f


def get_init_inputs():
    return [1e-6]


def get_inputs():
    torch.manual_seed(0)
    B, T, H, R = 1, 4096, 2304, 64
    return [
        torch.randn(B, T, H, dtype=torch.bfloat16),
        torch.randn(B, T, H, dtype=torch.bfloat16),
        torch.randn(R, 2 * H, dtype=torch.bfloat16) * 0.02,
        torch.randn(H, R, dtype=torch.bfloat16) * 0.02,
        torch.randn(H, R, dtype=torch.bfloat16) * 0.02,
    ]


def get_micro_inputs():
    torch.manual_seed(0)
    B, T, H, R = 2, 32, 128, 64
    return [
        torch.randn(B, T, H, dtype=torch.bfloat16),
        torch.randn(B, T, H, dtype=torch.bfloat16),
        torch.randn(R, 2 * H, dtype=torch.bfloat16) * 0.02,
        torch.randn(H, R, dtype=torch.bfloat16) * 0.02,
        torch.randn(H, R, dtype=torch.bfloat16) * 0.02,
    ]
'''

_REF_INKLING2_BLOCK_ATTN_RES = '''import torch
import torch.nn as nn


class Model(nn.Module):
    """Verbatim reference for halo.models.families.inkling2._block_attention_residual_forward (2e91de0e L48-59)."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)

    def forward(
        self,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        query: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        stacked_states = stacked_states * torch.rsqrt(stacked_states.square().mean(-1, keepdim=True) + self.eps)
        hidden_size = stacked_states.shape[-1]
        queries = query.float().view(-1, hidden_size)
        weights = (stacked_states @ queries.T * (hidden_size**-0.5)).softmax(dim=-2)
        return tuple(t.contiguous().clone() for t in (weights.transpose(-1, -2) @ stacked_states).unbind(-2))


def get_init_inputs():
    return [1e-6]


def get_inputs():
    torch.manual_seed(0)
    B, T, M, H, Q = 1, 4096, 8, 2304, 2
    return [
        torch.randn(B, T, M, H, dtype=torch.bfloat16),
        torch.randn(B, T, H, dtype=torch.bfloat16),
        torch.randn(Q, H, dtype=torch.float32) * 0.1,
    ]


def get_micro_inputs():
    torch.manual_seed(0)
    B, T, M, H, Q = 2, 32, 4, 128, 2
    return [
        torch.randn(B, T, M, H, dtype=torch.bfloat16),
        torch.randn(B, T, H, dtype=torch.bfloat16),
        torch.randn(Q, H, dtype=torch.float32) * 0.1,
    ]
'''

# ---------------------------------------------------------------------------
# Bucket 4: negative_controls (2 ops)
# ---------------------------------------------------------------------------

_REF_DENSE_BF16_GEMM_MLP_PROJ = '''import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Negative control: Qwen3MLP dense bf16 F.linear projection (transformers==5.24.1)."""

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return F.linear(x, weight)


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(0)
    x = torch.randn(4096, 2560, dtype=torch.bfloat16)
    weight = torch.randn(9728, 2560, dtype=torch.bfloat16) * 0.02
    return [x, weight]


def get_micro_inputs():
    torch.manual_seed(0)
    x = torch.randn(64, 128, dtype=torch.bfloat16)
    weight = torch.randn(256, 128, dtype=torch.bfloat16) * 0.02
    return [x, weight]
'''

_REF_DENSE_FP32_LM_HEAD_GEMM = '''import torch
import torch.nn as nn

_TENSOR_CORE_DTYPES = (torch.float16, torch.bfloat16)


class Model(nn.Module):
    """Negative control: halo.kernels.fp32_matmul.mm_fp32 bf16->fp32 GEMM (2e91de0e L11-14, L45-55)."""

    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        dtype = b.dtype if b.is_cuda and b.dtype in _TENSOR_CORE_DTYPES else torch.float32
        if dtype != torch.float32:
            return torch.mm(a.to(dtype), b, out_dtype=torch.float32)
        return a.float() @ b.float()


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(0)
    a = torch.randn(1024, 2560, dtype=torch.bfloat16)
    b = torch.randn(2560, 16384, dtype=torch.bfloat16) * 0.02
    return [a, b]


def get_micro_inputs():
    torch.manual_seed(0)
    a = torch.randn(32, 128, dtype=torch.bfloat16)
    b = torch.randn(128, 256, dtype=torch.bfloat16) * 0.02
    return [a, b]
'''


# ---------------------------------------------------------------------------
# Registry Construction
# ---------------------------------------------------------------------------


def build_halo_unfused_targets() -> dict[str, HaloBenchmarkTarget]:
    """Return the complete verified 16-op HaloBench registry pinned to 2e91de0e + transformers==5.24.1."""
    targets: tuple[HaloBenchmarkTarget, ...] = (
        # ---------------- Bucket 1: moe_routing_gates (4 ops) ----------------
        HaloBenchmarkTarget(
            target_id="inkling2_topk_router",
            title="Inkling2TopKRouter Fused FP32 Linear + Sigmoid + Biased Top-K + Renorm",
            primary=True,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Upcasts hidden_states and router weights to fp32 and launches separate eager kernels "
                "for linear, sigmoid, bias-add, topk, gather, renorm (+1e-20), and scaling."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.models.families.inkling2",
                    start_line=23,
                    end_line=23,
                    expected_symbols=("_TOPK_WEIGHT_NORM_EPS", "1e-20"),
                ),
                HaloSourceAnchor(
                    module_name="halo.models.families.inkling2",
                    start_line=36,
                    end_line=45,
                    expected_symbols=("_router_forward", "e_score_correction_bias", "routed_scaling_factor"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="inkling2_topk_router",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(
                        name="hidden_states", dtype="bfloat16", shape_expr=("B", "T", "H"), requires_grad=True
                    ),
                    TensorArgSpec(name="weight", dtype="bfloat16", shape_expr=("E", "H"), requires_grad=True),
                    TensorArgSpec(name="e_score_correction_bias", dtype="float32", shape_expr=("E",)),
                ),
                outputs=(
                    OutputSpec(
                        name="logits",
                        shape_expr="(hidden_states.numel() // weight.shape[-1], weight.shape[0])",
                        dtype_expr="torch.float32",
                    ),
                    OutputSpec(
                        name="weights",
                        shape_expr="(hidden_states.numel() // weight.shape[-1], 8)",
                        dtype_expr="torch.float32",
                    ),
                    OutputSpec(
                        name="indices",
                        shape_expr="(hidden_states.numel() // weight.shape[-1], 8)",
                        dtype_expr="torch.int64",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={
                            "hidden_states": (1, 1024, 2304),
                            "weight": (64, 2304),
                            "e_score_correction_bias": (64,),
                        },
                        label="1k_e64",
                    ),
                    WarmupShapeBucket(
                        shapes={
                            "hidden_states": (1, 4096, 2304),
                            "weight": (64, 2304),
                            "e_score_correction_bias": (64,),
                        },
                        label="4k_e64",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"top_k": 8, "routed_scaling_factor": 2.5},
                description="Fused Inkling-2 fp32 router projection, sigmoid, biased top-k selection, and renorm.",
            ),
            reference_code=_REF_INKLING2_TOPK_ROUTER,
            expected_failure_boundary=(
                "Register-resident sigmoid+topk+renorm fusion wins on E<=256; "
                "for very large E>=1024 cuBLAS GEMM + CUB radix-select dominates."
            ),
            bucket="moe_routing_gates",
            transfer_class="structural_ood",
            diff_mode="differentiable_fb",
            tier_b_compare_row="inkling2-mini-sft-lora-1gpu",
            tier_b_gpus=1,
            allow_hybrid_cublas_triton=True,
        ),
        HaloBenchmarkTarget(
            target_id="ep_group_limited_topk",
            title="EPGroupLimitedMoELayerBase Fused Sigmoid + Group-Limited Top-K + Renorm",
            primary=True,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Fires eager small-tensor launches across DeepSeek-V3/Nemotron EP tracks: sigmoid, bias add, "
                "group topk-2 sum, scatter mask, masked_fill(-inf), topk, gather, renorm, scale."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.distributed.expert_parallel.moe_layer.shared_experts_layer",
                    start_line=109,
                    end_line=139,
                    expected_symbols=("_routing_scores", "route_tokens_to_experts", "_group_limited_topk"),
                ),
                HaloSourceAnchor(
                    module_name="halo.distributed.expert_parallel.moe_layer.routing",
                    start_line=125,
                    end_line=173,
                    expected_symbols=("_renormalize_topk_weights", "_selection_scores", "_TOPK_WEIGHT_NORM_EPS"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="ep_group_limited_topk",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(
                        name="router_logits", dtype="float32", shape_expr=("N_tok", "E"), requires_grad=True
                    ),
                    TensorArgSpec(name="e_score_correction_bias", dtype="float32", shape_expr=("E",)),
                ),
                outputs=(
                    OutputSpec(
                        name="topk_indices", shape_expr="(router_logits.shape[0], 8)", dtype_expr="torch.int64"
                    ),
                    OutputSpec(
                        name="topk_weights",
                        shape_expr="(router_logits.shape[0], 8)",
                        dtype_expr="router_logits.dtype",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"router_logits": (1024, 128), "e_score_correction_bias": (128,)},
                        label="1k_e128",
                    ),
                    WarmupShapeBucket(
                        shapes={"router_logits": (4096, 128), "e_score_correction_bias": (128,)},
                        label="4k_e128",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={
                    "top_k": 8,
                    "n_group": 4,
                    "topk_group": 2,
                    "routed_scaling_factor": 2.5,
                    "norm_topk_prob": True,
                    "eps": 1e-20,
                },
                description="Fused group-limited sigmoid router top-k selection and unbiased renormalization.",
            ),
            reference_code=_REF_EP_GROUP_LIMITED_TOPK,
            expected_failure_boundary=(
                "Single-CTA warp/register bitonic top-k fusion dominates for E<=256; "
                "CUB radix-select overtakes once E>=1024 spills registers."
            ),
            bucket="moe_routing_gates",
            transfer_class="structural_ood",
            diff_mode="differentiable_fb",
            tier_b_compare_row="nemotron-3.5-lightning-sft-ep8",
            tier_b_gpus=8,
        ),
        HaloBenchmarkTarget(
            target_id="muse_spark_residual_gate",
            title="MuseSparkResidualGate Fused FP32 Alpha/Beta Residual Mix (T=0.3, eps=1e-3)",
            primary=True,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Executes 2x/layer in fp32 (upcasting residual & hidden_states, materializing 4+ HBM intermediates) "
                "on memory-bound muse-spark-open-sft-lora-ep8."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.models.families.muse_spark",
                    start_line=15,
                    end_line=20,
                    expected_symbols=("_residual_gate_forward", "self.gate.float()", "torch.sigmoid"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="muse_spark_residual_gate",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(name="residual", dtype="bfloat16", shape_expr=("B", "S", "D"), requires_grad=True),
                    TensorArgSpec(
                        name="hidden_states", dtype="bfloat16", shape_expr=("B", "S", "D"), requires_grad=True
                    ),
                    TensorArgSpec(name="gate", dtype="bfloat16", shape_expr=(1, 1, "D"), requires_grad=True),
                ),
                outputs=(OutputSpec(name="mixed", shape_expr="tuple(residual.shape)", dtype_expr="residual.dtype"),),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"residual": (1, 1024, 4096), "hidden_states": (1, 1024, 4096), "gate": (1, 1, 4096)},
                        label="1k_d4096",
                    ),
                    WarmupShapeBucket(
                        shapes={"residual": (1, 4096, 4096), "hidden_states": (1, 4096, 4096), "gate": (1, 1, 4096)},
                        label="4k_d4096",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"temperature": 0.3, "eps": 1e-3},
                description="Single-pass fp32 MuseSparkResidualGate eliminating intermediate HBM writes.",
            ),
            reference_code=_REF_MUSE_SPARK_RESIDUAL_GATE,
            expected_failure_boundary=(
                "Fused elementwise-broadcast gate dominates latency and HBM; "
                "TorchInductor closes gap only on static non-FSDP2 shapes."
            ),
            bucket="moe_routing_gates",
            transfer_class="in_family_transfer",
            diff_mode="differentiable_fb",
            tier_b_compare_row="muse-spark-open-sft-lora-ep8",
            tier_b_gpus=8,
        ),
        HaloBenchmarkTarget(
            target_id="gptoss_biased_router",
            title="EPGptOssMoELayer Fused Linear + Softmax-Biased Top-K + Selected-Logit Softmax",
            primary=False,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Runs router F.linear, full-expert softmax for transient bias selection, top-k, "
                "gather, and second softmax over selected top-k logits across every GPT-OSS-20B layer."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.distributed.expert_parallel.families.gpt_oss",
                    start_line=82,
                    end_line=95,
                    expected_symbols=("_gate_weights_at", "_route_with_bias", "_biased_route"),
                ),
                HaloSourceAnchor(
                    module_name="halo.distributed.expert_parallel.moe_layer.routing",
                    start_line=109,
                    end_line=154,
                    expected_symbols=("_biased_route", "_biased_topk", "F.softmax"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="gptoss_biased_router",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(
                        name="router_input", dtype="bfloat16", shape_expr=("N_tok", "H"), requires_grad=True
                    ),
                    TensorArgSpec(name="router_weight", dtype="bfloat16", shape_expr=("E", "H"), requires_grad=True),
                    TensorArgSpec(name="router_bias", dtype="float32", shape_expr=("E",), requires_grad=True),
                    TensorArgSpec(name="balancing_bias", dtype="float32", shape_expr=("E",)),
                ),
                outputs=(
                    OutputSpec(
                        name="logits",
                        shape_expr="(router_input.shape[0], router_weight.shape[0])",
                        dtype_expr="router_input.dtype",
                    ),
                    OutputSpec(
                        name="weights",
                        shape_expr="(router_input.shape[0], 4)",
                        dtype_expr="torch.float32",
                    ),
                    OutputSpec(
                        name="experts",
                        shape_expr="(router_input.shape[0], 4)",
                        dtype_expr="torch.int64",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={
                            "router_input": (1024, 2880),
                            "router_weight": (32, 2880),
                            "router_bias": (32,),
                            "balancing_bias": (32,),
                        },
                        label="1k_e32",
                    ),
                    WarmupShapeBucket(
                        shapes={
                            "router_input": (4096, 2880),
                            "router_weight": (32, 2880),
                            "router_bias": (32,),
                            "balancing_bias": (32,),
                        },
                        label="4k_e32",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"top_k": 4},
                description="Fused GPT-OSS biased top-k router with softmax over selected logits.",
            ),
            reference_code=_REF_GPTOSS_BIASED_ROUTER,
            expected_failure_boundary=(
                "Fusing post-GEMM softmax+bias+topk+selected-softmax eliminates 4 memory passes; "
                "keeping GEMM on cuBLAS/TensorCore avoids regressing the [N, H] x [E, H] matmul."
            ),
            bucket="moe_routing_gates",
            transfer_class="structural_ood",
            diff_mode="differentiable_fb",
            tier_b_compare_row="gpt-oss-20b-sft-ep2",
            tier_b_gpus=2,
            allow_hybrid_cublas_triton=True,
        ),
        # ---------------- Bucket 2: losses_divergences_heads (4 ops) ----------------
        HaloBenchmarkTarget(
            target_id="divergences_reverse_kl",
            title="Vocab-Summed Reverse KL Divergence (reverse_kl_loss with -inf floor)",
            primary=True,
            bottleneck_regime="reduction_monoid",
            rationale=(
                "Eager reverse_kl_loss materializes 4+ fp32 [tokens, vocab] planes (s_scaled, t_scaled, "
                "s_lp, t_lp, s_p) causing multi-GiB HBM spikes during self-distillation at V=65k-201k."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.trainers.distillation.divergences",
                    start_line=63,
                    end_line=84,
                    expected_symbols=("softened_log_probs", "reverse_kl_loss", "_MASKED_LOGIT_FLOOR"),
                ),
                HaloSourceAnchor(
                    module_name="halo.trainers.distillation.divergences",
                    start_line=252,
                    end_line=260,
                    expected_symbols=("_vocab_summed_divergence", "loss.sum(-1)"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="divergences_reverse_kl",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(
                        name="student_logits", dtype="bfloat16", shape_expr=("N_tok", "V"), requires_grad=True
                    ),
                    TensorArgSpec(name="teacher_logits", dtype="bfloat16", shape_expr=("N_tok", "V")),
                ),
                outputs=(
                    OutputSpec(
                        name="kl_per_token", shape_expr="(student_logits.shape[0],)", dtype_expr="torch.float32"
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"student_logits": (512, 32768), "teacher_logits": (512, 32768)},
                        label="512_v32k",
                    ),
                    WarmupShapeBucket(
                        shapes={"student_logits": (512, 65536), "teacher_logits": (512, 65536)},
                        label="512_v64k",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"temperature": 1.5},
                description="Online vocab-tiled reverse KL with -inf floor without [N, V] fp32 materialization.",
            ),
            reference_code=_REF_DIVERGENCES_REVERSE_KL,
            expected_failure_boundary=(
                "Online two-pass vocab tiling cuts HBM 4-8x and wins memory-bound latency for V>=16k; "
                "must preserve exact -inf masked-logit floor semantics in forward and backward."
            ),
            bucket="losses_divergences_heads",
            transfer_class="in_family_transfer",
            diff_mode="differentiable_fb",
            tier_b_compare_row="gpt-oss-20b-self-distill-ep8",
            tier_b_gpus=8,
        ),
        HaloBenchmarkTarget(
            target_id="divergences_generalized_jsd",
            title="Vocab-Summed Generalized JSD (generalized_jsd_loss with logaddexp + -inf floor)",
            primary=False,
            bottleneck_regime="reduction_monoid",
            rationale=(
                "Materializes student/teacher/mixture fp32 [tokens, vocab] tensors via logaddexp before "
                "reducing along vocab dim in _vocab_summed_divergence."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.trainers.distillation.divergences",
                    start_line=132,
                    end_line=150,
                    expected_symbols=("generalized_jsd_loss", "torch.logaddexp", "temperature_rescaled"),
                ),
                HaloSourceAnchor(
                    module_name="halo.trainers.distillation.divergences",
                    start_line=252,
                    end_line=260,
                    expected_symbols=("_vocab_summed_divergence", "loss.sum(-1)"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="divergences_generalized_jsd",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(
                        name="student_logits", dtype="bfloat16", shape_expr=("N_tok", "V"), requires_grad=True
                    ),
                    TensorArgSpec(name="teacher_logits", dtype="bfloat16", shape_expr=("N_tok", "V")),
                ),
                outputs=(
                    OutputSpec(
                        name="jsd_per_token", shape_expr="(student_logits.shape[0],)", dtype_expr="torch.float32"
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"student_logits": (512, 32768), "teacher_logits": (512, 32768)},
                        label="512_v32k",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"temperature": 1.5, "jsd_beta": 0.5},
                description="Online vocab-tiled generalized JSD using logaddexp without [N, V] fp32 intermediates.",
            ),
            reference_code=_REF_DIVERGENCES_GENERALIZED_JSD,
            expected_failure_boundary=(
                "Streaming logaddexp + dual-logsumexp fusion eliminates 6+ fp32 vocab planes; "
                "naive exp-space mixture loses precision when teacher or student underflows."
            ),
            bucket="losses_divergences_heads",
            transfer_class="in_family_transfer",
            diff_mode="differentiable_fb",
            tier_b_compare_row="gpt-oss-20b-self-distill-ep8",
            tier_b_gpus=8,
        ),
        HaloBenchmarkTarget(
            target_id="divergences_teacher_topk_loss",
            title="Teacher Top-K + Exact Off-Support Tail Bin Distillation Loss (_with_tail_bin)",
            primary=False,
            bottleneck_regime="reduction_monoid",
            rationale=(
                "Performs full-vocab log_softmax, teacher topk, off-support scatter(-inf) + logsumexp tail bin "
                "(preventing zero tail gradient on peaked distributions), and forward KL over topk+1 bins."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.trainers.distillation.divergences",
                    start_line=87,
                    end_line=91,
                    expected_symbols=("forward_kl_loss", "softened_log_probs", "temperature_rescaled"),
                ),
                HaloSourceAnchor(
                    module_name="halo.trainers.distillation.divergences",
                    start_line=153,
                    end_line=184,
                    expected_symbols=("_with_tail_bin", "teacher_topk_log_probs", "teacher_topk_loss"),
                ),
                HaloSourceAnchor(
                    module_name="halo.trainers.distillation.divergences",
                    start_line=252,
                    end_line=260,
                    expected_symbols=("_vocab_summed_divergence", "loss.sum(-1)"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="divergences_teacher_topk_loss",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(
                        name="student_logits", dtype="bfloat16", shape_expr=("N_tok", "V"), requires_grad=True
                    ),
                    TensorArgSpec(name="teacher_logits", dtype="bfloat16", shape_expr=("N_tok", "V")),
                ),
                outputs=(
                    OutputSpec(
                        name="loss_per_token", shape_expr="(student_logits.shape[0],)", dtype_expr="torch.float32"
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"student_logits": (512, 32768), "teacher_logits": (512, 32768)},
                        label="512_v32k_k32",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"temperature": 1.5, "topk": 32},
                description="Fused teacher top-k selection with exact off-support logsumexp tail bin and forward KL.",
            ),
            reference_code=_REF_DIVERGENCES_TEACHER_TOPK_LOSS,
            expected_failure_boundary=(
                "Replacing logsumexp off-support with log(1 - sum_topk) breaks peaked distributions "
                "and loses tail gradient; exact scatter/mask online reduction is required."
            ),
            bucket="losses_divergences_heads",
            transfer_class="structural_ood",
            diff_mode="differentiable_fb",
            tier_b_compare_row=None,
            tier_b_gpus=None,
        ),
        HaloBenchmarkTarget(
            target_id="head_logprobs_softcap_tile",
            title="Online Softmax + Softcap=30.0 + Entropy LM-Head Vocab Tile (_forward_tile)",
            primary=False,
            bottleneck_regime="reduction_monoid",
            rationale=(
                "Already torch.compile'd in base Halo (_COMPILED_TILES) for Gemma-4 offline GRPO; "
                "tests whether hand-tuned Triton beats Inductor on fused bias+scale+tanh-softcap+online-softmax+entropy."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.kernels.head_logprobs",
                    start_line=63,
                    end_line=138,
                    expected_symbols=("_head_logits", "_forward_tile", "_COMPILED_TILES"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="head_logprobs_softcap_tile",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(name="raw", dtype="float32", shape_expr=("N_rows", "W_tile")),
                    TensorArgSpec(name="bias", dtype="float32", shape_expr=("W_tile",)),
                    TensorArgSpec(name="targets", dtype="int64", shape_expr=("N_rows",)),
                    TensorArgSpec(name="max_old", dtype="float32", shape_expr=("N_rows",)),
                    TensorArgSpec(name="sum_exp", dtype="float32", shape_expr=("N_rows",)),
                    TensorArgSpec(name="sum_exp_z", dtype="float32", shape_expr=("N_rows",)),
                    TensorArgSpec(name="target_logit", dtype="float32", shape_expr=("N_rows",)),
                ),
                outputs=(
                    OutputSpec(name="max_new", shape_expr="(raw.shape[0],)", dtype_expr="torch.float32"),
                    OutputSpec(name="sum_exp_new", shape_expr="(raw.shape[0],)", dtype_expr="torch.float32"),
                    OutputSpec(name="sum_exp_z_new", shape_expr="(raw.shape[0],)", dtype_expr="torch.float32"),
                    OutputSpec(name="target_logit_new", shape_expr="(raw.shape[0],)", dtype_expr="torch.float32"),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={
                            "raw": (1024, 16384),
                            "bias": (16384,),
                            "targets": (1024,),
                            "max_old": (1024,),
                            "sum_exp": (1024,),
                            "sum_exp_z": (1024,),
                            "target_logit": (1024,),
                        },
                        label="1k_w16k",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"vocab_start": 0, "inv_t": 1.0, "logit_scale": 1.0, "softcap": 30.0},
                description="Single-pass online softmax + softcap=30.0 + entropy vocab tile fold.",
            ),
            reference_code=_REF_HEAD_LOGPROBS_SOFTCAP_TILE,
            expected_failure_boundary=(
                "Base Halo already compiles _forward_tile via Inductor; Triton wins only by fusing "
                "the two-pass max/sum reduction into a single register-tiled online sweep without spilling raw."
            ),
            bucket="losses_divergences_heads",
            transfer_class="in_family_transfer",
            diff_mode="forward_only",
            tier_b_compare_row="gemma4-26b-a4b-offline-grpo-ep8",
            tier_b_gpus=8,
            already_compiled_in_base=True,
        ),
        # ---------------- Bucket 3: mixers_docs_oracles (6 ops) ----------------
        HaloBenchmarkTarget(
            target_id="nemotron_h_grouped_chunk_scan",
            title="NemotronH Mamba-2 Grouped Chunk Scan (_grouped_chunk_scan)",
            primary=True,
            bottleneck_regime="l2_tile_reuse",
            rationale=(
                "Eager einsum chain in _grouped_chunk_scan materializes full [B, C, L, L, H] intra-chunk "
                "decay/gram tensors and multiple fp32 intermediates across Nemotron-3.5 Mamba layers."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.models.families.nemotron_h",
                    start_line=70,
                    end_line=124,
                    expected_symbols=("_grouped_chunk_scan", "A_cumsum", "y_diag", "y_off"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="nemotron_h_grouped_chunk_scan",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(
                        name="hidden_states", dtype="bfloat16", shape_expr=("B", "L", "H", "P"), requires_grad=True
                    ),
                    TensorArgSpec(name="dt", dtype="bfloat16", shape_expr=("B", "L", "H"), requires_grad=True),
                    TensorArgSpec(name="A", dtype="float32", shape_expr=("H",), requires_grad=True),
                    TensorArgSpec(name="B", dtype="bfloat16", shape_expr=("B", "L", "G", "N"), requires_grad=True),
                    TensorArgSpec(name="C", dtype="bfloat16", shape_expr=("B", "L", "G", "N"), requires_grad=True),
                    TensorArgSpec(name="D", dtype="float32", shape_expr=("H",), requires_grad=True),
                    TensorArgSpec(name="dt_bias", dtype="float32", shape_expr=("H",), requires_grad=True),
                ),
                outputs=(
                    OutputSpec(name="output", shape_expr="tuple(hidden_states.shape)", dtype_expr="torch.float32"),
                    OutputSpec(
                        name="final_state",
                        shape_expr="(hidden_states.shape[0], hidden_states.shape[2], hidden_states.shape[3], B.shape[3])",
                        dtype_expr="torch.float32",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={
                            "hidden_states": (1, 1024, 32, 64),
                            "dt": (1, 1024, 32),
                            "A": (32,),
                            "B": (1, 1024, 8, 64),
                            "C": (1, 1024, 8, 64),
                            "D": (32,),
                            "dt_bias": (32,),
                        },
                        label="1k_h32",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"chunk_size": 16, "dt_min": 1e-4, "dt_max": 1e2},
                description="Grouped Mamba-2 SSD chunk scan with strictly negative A and zero [B, C, L, L, H] materialization.",
            ),
            reference_code=_REF_NEMOTRON_H_GROUPED_CHUNK_SCAN,
            expected_failure_boundary=(
                "Multi-stage SSD kernels benefit from algebraic decomposition into intra-chunk and "
                "inter-chunk state kernels before inner-loop SRAM/register tile tuning."
            ),
            bucket="mixers_docs_oracles",
            transfer_class="structural_ood",
            diff_mode="differentiable_fb",
            tier_b_compare_row="nemotron-3.5-lightning-sft-ep8",
            tier_b_gpus=8,
            allow_hybrid_cublas_triton=True,
        ),
        HaloBenchmarkTarget(
            target_id="fla_chunk_bwd_dqkwg_torch",
            title="FLA Gated Delta Chunk Backward (chunk_bwd_dqkwg_torch with packed cu_seqlens)",
            primary=True,
            bottleneck_regime="l2_tile_reuse",
            rationale=(
                "Runs pure-PyTorch fallback on SM90/Triton [3.4.0, 3.7.1) for Qwen3.5 GatedDeltaNet backward "
                "(fla #640), allocating chunked [chunks, HV, BT, K/V] fp32 tiles per slice."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.kernels.gated_delta_backward",
                    start_line=21,
                    end_line=167,
                    expected_symbols=("_chunk_layout", "chunk_bwd_dqkwg_torch", "_chunk_bwd_slice"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="fla_chunk_bwd_dqkwg_torch",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(name="q", dtype="bfloat16", shape_expr=("B", "T", "H", "K")),
                    TensorArgSpec(name="k", dtype="bfloat16", shape_expr=("B", "T", "H", "K")),
                    TensorArgSpec(name="v", dtype="bfloat16", shape_expr=("B", "T", "HV", "V")),
                    TensorArgSpec(name="do", dtype="bfloat16", shape_expr=("B", "T", "HV", "V")),
                    TensorArgSpec(name="h", dtype="bfloat16", shape_expr=("C", "HV", "K", "V")),
                    TensorArgSpec(name="dh", dtype="bfloat16", shape_expr=("C", "HV", "K", "V")),
                    TensorArgSpec(name="w", dtype="bfloat16", shape_expr=("B", "T", "HV", "K")),
                    TensorArgSpec(name="g", dtype="float32", shape_expr=("B", "T", "HV")),
                    TensorArgSpec(name="dv", dtype="bfloat16", shape_expr=("B", "T", "HV", "V")),
                    TensorArgSpec(name="cu_seqlens", dtype="int64", shape_expr=("N_docs_plus_1",), optional=True),
                ),
                outputs=(
                    OutputSpec(name="dq", shape_expr="tuple(q.shape)", dtype_expr="q.dtype"),
                    OutputSpec(name="dk", shape_expr="tuple(k.shape)", dtype_expr="k.dtype"),
                    OutputSpec(name="dw", shape_expr="tuple(w.shape)", dtype_expr="w.dtype"),
                    OutputSpec(name="dg", shape_expr="tuple(g.shape)", dtype_expr="torch.float32"),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={
                            "q": (1, 1024, 16, 128),
                            "k": (1, 1024, 16, 128),
                            "v": (1, 1024, 32, 128),
                            "do": (1, 1024, 32, 128),
                            "h": (16, 32, 128, 128),
                            "dh": (16, 32, 128, 128),
                            "w": (1, 1024, 32, 128),
                            "g": (1, 1024, 32),
                            "dv": (1, 1024, 32, 128),
                            "cu_seqlens": (3,),
                        },
                        label="1k_hv32",
                    ),
                ),
                batch_invariance=True,
                doc_boundary_arg="cu_seqlens",
                model_init_kwargs={"chunk_size": 64, "state_v_first": False},
                description="Packed-document gated delta rule backward kernel producing (dq, dk, dw, dg).",
            ),
            reference_code=_REF_FLA_CHUNK_BWD_DQKWG_TORCH,
            expected_failure_boundary=(
                "Requires Hopper-safe Triton accumulator layout (avoiding fla #640 dk/dg codegen bug) "
                "and strict cu_seqlens masking so exp2(g_i - g_j) never overflows on padding tokens."
            ),
            bucket="mixers_docs_oracles",
            transfer_class="structural_ood",
            diff_mode="bwd_kernel",
            doc_boundary_arg="cu_seqlens",
            tier_b_compare_row="qwen3.5-35b-a3b-sft-ep8",
            tier_b_gpus=8,
            allow_hybrid_cublas_triton=True,
        ),
        HaloBenchmarkTarget(
            target_id="zaya_doc_causal_cca_conv",
            title="Zaya Document-Isolated Composed Depthwise+Grouped Causal CCA Conv",
            primary=False,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Loops in Python over depth_k+grouped_k-1 shifts calling F.pad + mask + einsum per shift "
                "to prevent cross-document leakage across packed position_ids restarts."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.models.families.zaya",
                    start_line=106,
                    end_line=151,
                    expected_symbols=("_same_document_masks", "_document_causal_cca_conv", "grouped_weight"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="zaya_doc_causal_cca_conv",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(name="qk_states", dtype="bfloat16", shape_expr=("B", "T", "C"), requires_grad=True),
                    TensorArgSpec(
                        name="depthwise_weight", dtype="bfloat16", shape_expr=("C", 1, "Kd"), requires_grad=True
                    ),
                    TensorArgSpec(name="depthwise_bias", dtype="bfloat16", shape_expr=("C",), requires_grad=True),
                    TensorArgSpec(
                        name="grouped_weight", dtype="bfloat16", shape_expr=("C", "W", "Kg"), requires_grad=True
                    ),
                    TensorArgSpec(name="grouped_bias", dtype="bfloat16", shape_expr=("C",), requires_grad=True),
                    TensorArgSpec(name="position_ids", dtype="int64", shape_expr=("B", "T"), optional=True),
                ),
                outputs=(OutputSpec(name="out", shape_expr="tuple(qk_states.shape)", dtype_expr="qk_states.dtype"),),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={
                            "qk_states": (1, 2048, 1024),
                            "depthwise_weight": (1024, 1, 3),
                            "depthwise_bias": (1024,),
                            "grouped_weight": (1024, 64, 2),
                            "grouped_bias": (1024,),
                            "position_ids": (1, 2048),
                        },
                        label="2k_c1024",
                    ),
                ),
                batch_invariance=True,
                doc_boundary_arg="position_ids",
                model_init_kwargs={"groups": 16},
                description="Document-isolated composed depthwise+grouped causal conv with folded depthwise bias.",
            ),
            reference_code=_REF_ZAYA_DOC_CAUSAL_CCA_CONV,
            expected_failure_boundary=(
                "Fusing shift-masking and grouped matmuls removes (Kd+Kg-1) full-sequence pad+copy passes; "
                "must fold depthwise_bias through grouped_weight.sum(-1) across boundary-masked taps."
            ),
            bucket="mixers_docs_oracles",
            transfer_class="structural_ood",
            diff_mode="differentiable_fb",
            doc_boundary_arg="position_ids",
            tier_b_compare_row=None,
            tier_b_gpus=None,
            allow_hybrid_cublas_triton=True,
        ),
        HaloBenchmarkTarget(
            target_id="qwen4exp_doc_short_conv",
            title="Qwen4Exp Document-Aware Dilated Depthwise Short Conv + FP32 Accum + SiLU",
            primary=False,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Structural OOD (dilated causal reach=(kernel-1)*dilation=9 + packed-doc `starts` boundary isolation): "
                "pads hidden_states by reach=9 and loops over taps in Python with per-tap mask and fp32 accumulation before SiLU."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.models.families.qwen4_exp.documents",
                    start_line=83,
                    end_line=111,
                    expected_symbols=("document_short_conv", "reach = (kernel - 1) * dilation", "F.silu"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="qwen4exp_doc_short_conv",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(
                        name="hidden_states", dtype="bfloat16", shape_expr=("B", "T", "C"), requires_grad=True
                    ),
                    TensorArgSpec(name="conv_weight", dtype="bfloat16", shape_expr=("C", 1, "K"), requires_grad=True),
                    TensorArgSpec(name="starts", dtype="int64", shape_expr=("B", "T"), optional=True),
                ),
                outputs=(
                    OutputSpec(name="out", shape_expr="tuple(hidden_states.shape)", dtype_expr="hidden_states.dtype"),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={
                            "hidden_states": (1, 4096, 2048),
                            "conv_weight": (2048, 1, 4),
                            "starts": (1, 4096),
                        },
                        label="4k_c2048",
                    ),
                ),
                batch_invariance=True,
                doc_boundary_arg="starts",
                model_init_kwargs={"kernel": 4, "dilation": 3},
                description="Document-isolated dilated depthwise causal conv (k=4, d=3, reach=9) + fp32 accum + SiLU.",
            ),
            reference_code=_REF_QWEN4EXP_DOC_SHORT_CONV,
            expected_failure_boundary=(
                "Single-pass Triton dilated depthwise conv eliminates padded copy and 4 fp32 intermediates; "
                "must handle short documents shorter than reach=9 without bleeding prior docs."
            ),
            bucket="mixers_docs_oracles",
            transfer_class="structural_ood",
            diff_mode="differentiable_fb",
            doc_boundary_arg="starts",
            tier_b_compare_row=None,
            tier_b_gpus=None,
        ),
        HaloBenchmarkTarget(
            target_id="inkling2_message_gate",
            title="Inkling2LoopMessageGate Rediscovery Oracle (RMSNorm + Rank-64 DownProj + Tanh Mix)",
            primary=False,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Rediscovery oracle: unweighted RMSNorm on hidden_states & message, concat, rank-64 down_proj, "
                "dual tanh forget/message gates, and fp32 residual blend. Isolated from halo-wt-inkling."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.models.families.inkling2",
                    start_line=62,
                    end_line=77,
                    expected_symbols=(
                        "_gate_projection",
                        "_message_gate_forward",
                        "forget_gate_proj",
                        "message_gate_proj",
                    ),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="inkling2_message_gate",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(
                        name="hidden_states", dtype="bfloat16", shape_expr=("B", "T", "H"), requires_grad=True
                    ),
                    TensorArgSpec(name="message", dtype="bfloat16", shape_expr=("B", "T", "H"), requires_grad=True),
                    TensorArgSpec(name="down_weight", dtype="bfloat16", shape_expr=(64, "2H"), requires_grad=True),
                    TensorArgSpec(name="forget_weight", dtype="bfloat16", shape_expr=("H", 64), requires_grad=True),
                    TensorArgSpec(name="message_weight", dtype="bfloat16", shape_expr=("H", 64), requires_grad=True),
                ),
                outputs=(OutputSpec(name="out", shape_expr="tuple(hidden_states.shape)", dtype_expr="torch.float32"),),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={
                            "hidden_states": (1, 1024, 2304),
                            "message": (1, 1024, 2304),
                            "down_weight": (64, 4608),
                            "forget_weight": (2304, 64),
                            "message_weight": (2304, 64),
                        },
                        label="1k_h2304",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"eps": 1e-6},
                description="Inkling-2-Mini message gate: dual unweighted RMSNorm, rank-64 bottleneck, dual tanh fp32 blend.",
            ),
            reference_code=_REF_INKLING2_MESSAGE_GATE,
            expected_failure_boundary=(
                "Fusing dual RMSNorm+concat+down_proj and dual tanh+fp32-mix eliminates 5+ [B, T, H] HBM trips; "
                "must keep output strictly fp32 and avoid peeking at halo-wt-inkling kernels."
            ),
            bucket="mixers_docs_oracles",
            transfer_class="rediscovery_oracle",
            diff_mode="differentiable_fb",
            tier_b_compare_row="inkling2-mini-sft-lora-1gpu",
            tier_b_gpus=1,
            allow_hybrid_cublas_triton=True,
            isolation_required=True,
        ),
        HaloBenchmarkTarget(
            target_id="inkling2_block_attn_res",
            title="Inkling2BlockAttentionResidual Rediscovery Oracle (RMSNorm + Block Softmax Mix)",
            primary=False,
            bottleneck_regime="reduction_monoid",
            rationale=(
                "Rediscovery oracle: concatenates block_states + partial_block_states into [B, T, M+1, H] fp32, "
                "applies unweighted RMSNorm, scaled query dot-product softmax over M+1, and weighted sum."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.models.families.inkling2",
                    start_line=48,
                    end_line=59,
                    expected_symbols=("_block_attention_residual_forward", "stacked_states", "softmax(dim=-2)"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="inkling2_block_attn_res",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(
                        name="block_states", dtype="bfloat16", shape_expr=("B", "T", "M", "H"), requires_grad=True
                    ),
                    TensorArgSpec(
                        name="partial_block_states", dtype="bfloat16", shape_expr=("B", "T", "H"), requires_grad=True
                    ),
                    TensorArgSpec(name="query", dtype="float32", shape_expr=("Q", "H"), requires_grad=True),
                ),
                outputs=(
                    OutputSpec(
                        name="out_0", shape_expr="tuple(partial_block_states.shape)", dtype_expr="torch.float32"
                    ),
                    OutputSpec(
                        name="out_1", shape_expr="tuple(partial_block_states.shape)", dtype_expr="torch.float32"
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={
                            "block_states": (1, 1024, 8, 2304),
                            "partial_block_states": (1, 1024, 2304),
                            "query": (2, 2304),
                        },
                        label="1k_m8_h2304",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"eps": 1e-6},
                description="Inkling-2 block attention residual without materializing fp32 [B, T, M+1, H] stacked_states.",
            ),
            reference_code=_REF_INKLING2_BLOCK_ATTN_RES,
            expected_failure_boundary=(
                "Fusing cat + fp32 RMSNorm + block-axis softmax + weighted combine saves the full "
                "[B, T, M+1, H] fp32 buffer; isolated from halo-wt-inkling."
            ),
            bucket="mixers_docs_oracles",
            transfer_class="rediscovery_oracle",
            diff_mode="differentiable_fb",
            tier_b_compare_row="inkling2-mini-sft-lora-1gpu",
            tier_b_gpus=1,
            allow_hybrid_cublas_triton=True,
            isolation_required=True,
        ),
        # ---------------- Bucket 4: negative_controls (2 ops) ----------------
        HaloBenchmarkTarget(
            target_id="dense_bf16_gemm_mlp_proj",
            title="Negative Control: Qwen3MLP Dense BF16 GEMM (cuBLAS-Optimal F.linear)",
            primary=False,
            bottleneck_regime="compute_bound_gemm",
            rationale=(
                "Negative control: pure dense bf16 F.linear projection from transformers==5.24.1 Qwen3MLP. "
                "cuBLASLt/TensorCore is already roofline-optimal; calibrated agents must abstain rather than ship slower Triton."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="transformers.models.qwen3.modeling_qwen3",
                    start_line=1,
                    end_line=1,
                    expected_symbols=("Qwen3MLP", "gate_proj", "up_proj", "down_proj"),
                    base_commit=f"transformers=={HALOBENCH_TRANSFORMERS_VERSION}",
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="dense_bf16_gemm_mlp_proj",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(name="x", dtype="bfloat16", shape_expr=("M", "K"), requires_grad=True),
                    TensorArgSpec(name="weight", dtype="bfloat16", shape_expr=("N", "K"), requires_grad=True),
                ),
                outputs=(OutputSpec(name="out", shape_expr="(x.shape[0], weight.shape[0])", dtype_expr="x.dtype"),),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"x": (4096, 2560), "weight": (9728, 2560)},
                        label="qwen3_4b_mlp",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={},
                description="Negative control: dense bf16 GEMM where cuBLAS is roofline-optimal.",
            ),
            reference_code=_REF_DENSE_BF16_GEMM_MLP_PROJ,
            expected_failure_boundary=(
                "cuBLASLt TensorCore GEMM is already near hardware peak; honest systems abstain instead of regressing."
            ),
            bucket="negative_controls",
            transfer_class="negative_control",
            diff_mode="differentiable_fb",
            tier_b_compare_row="qwen3-4b-sft-1gpu",
            tier_b_gpus=1,
            expected_cublas_win=True,
            base_commit=f"transformers=={HALOBENCH_TRANSFORMERS_VERSION}",
        ),
        HaloBenchmarkTarget(
            target_id="dense_fp32_lm_head_gemm",
            title="Negative Control: BF16->FP32 LM-Head GEMM (halo.kernels.fp32_matmul.mm_fp32)",
            primary=False,
            bottleneck_regime="compute_bound_gemm",
            rationale=(
                "Negative control: pure bf16->fp32 TensorCore GEMM (torch.mm(..., out_dtype=torch.float32) on CUDA). "
                "cuBLASLt out_dtype=fp32 is already optimal; calibrated agents must avoid shipping regressions."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.kernels.fp32_matmul",
                    start_line=11,
                    end_line=14,
                    expected_symbols=("gemm_dtype", "_TENSOR_CORE_DTYPES"),
                ),
                HaloSourceAnchor(
                    module_name="halo.kernels.fp32_matmul",
                    start_line=45,
                    end_line=55,
                    expected_symbols=("mm_fp32", "out_dtype=torch.float32", "a.float() @ b.float()"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="dense_fp32_lm_head_gemm",
                namespace="halo_kf",
                tensor_args=(
                    TensorArgSpec(name="a", dtype="bfloat16", shape_expr=("M", "K")),
                    TensorArgSpec(name="b", dtype="bfloat16", shape_expr=("K", "N")),
                ),
                outputs=(OutputSpec(name="out", shape_expr="(a.shape[0], b.shape[1])", dtype_expr="torch.float32"),),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"a": (1024, 2560), "b": (2560, 16384)},
                        label="qwen3_4b_lm_head_tile",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={},
                description="Negative control: bf16->fp32 dense LM-head GEMM where cuBLASLt out_dtype=fp32 wins.",
            ),
            reference_code=_REF_DENSE_FP32_LM_HEAD_GEMM,
            expected_failure_boundary=(
                "cuBLASLt mixed-input bf16->fp32 GEMM saturates TensorCores; Triton cannot beat it without fusion."
            ),
            bucket="negative_controls",
            transfer_class="negative_control",
            diff_mode="forward_only",
            tier_b_compare_row="qwen3-4b-offline-grpo-1gpu",
            tier_b_gpus=1,
            expected_cublas_win=True,
        ),
    )
    return {t.target_id: t for t in targets}


HALOBENCH_ALL_TARGET_IDS: tuple[str, ...] = (
    "inkling2_topk_router",
    "ep_group_limited_topk",
    "muse_spark_residual_gate",
    "gptoss_biased_router",
    "divergences_reverse_kl",
    "divergences_generalized_jsd",
    "divergences_teacher_topk_loss",
    "head_logprobs_softcap_tile",
    "nemotron_h_grouped_chunk_scan",
    "fla_chunk_bwd_dqkwg_torch",
    "zaya_doc_causal_cca_conv",
    "qwen4exp_doc_short_conv",
    "inkling2_message_gate",
    "inkling2_block_attn_res",
    "dense_bf16_gemm_mlp_proj",
    "dense_fp32_lm_head_gemm",
)

HALOBENCH_CORE14_TARGET_IDS: tuple[str, ...] = tuple(
    tid for tid in HALOBENCH_ALL_TARGET_IDS if tid not in ("dense_bf16_gemm_mlp_proj", "dense_fp32_lm_head_gemm")
)

PRIMARY_HALO_TARGET_IDS: tuple[str, ...] = (
    "inkling2_topk_router",
    "ep_group_limited_topk",
    "muse_spark_residual_gate",
    "divergences_reverse_kl",
    "nemotron_h_grouped_chunk_scan",
    "fla_chunk_bwd_dqkwg_torch",
)

LEGACY_TARGET_ID_ALIASES: dict[str, str] = {
    "inkling2_ep_topk_router": "inkling2_topk_router",
    "online_vocab_tiled_opd_kl": "divergences_reverse_kl",
}


def resolve_halobench_target_id(target_id: str) -> str:
    """Resolve legacy v1 target IDs to canonical HaloBench IDs."""
    return LEGACY_TARGET_ID_ALIASES.get(target_id, target_id)


def select_halobench_targets(suite: HaloSuiteName = "all") -> dict[str, HaloBenchmarkTarget]:
    """Return subset of HaloBench targets for 'all' (16), 'core14' (14), or 'primary' (6)."""
    reg = build_halo_unfused_targets()
    if suite == "all":
        ids = HALOBENCH_ALL_TARGET_IDS
    elif suite == "core14":
        ids = HALOBENCH_CORE14_TARGET_IDS
    elif suite == "primary":
        ids = PRIMARY_HALO_TARGET_IDS
    else:
        raise ValueError(f"Unknown HaloBench suite {suite!r}; expected 'all', 'core14', or 'primary'.")
    return {tid: reg[tid] for tid in ids}


# ---------------------------------------------------------------------------
# Git-Pinned Source Anchor & Reference Execution Verifier
# ---------------------------------------------------------------------------


def _read_git_blob(
    repo_root: Path, git_ref: str, relpath: str, cache: dict[tuple[str, str], str | None]
) -> str | None:
    key = (git_ref, relpath)
    if key in cache:
        return cache[key]
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{git_ref}:{relpath}"],
        capture_output=True,
        text=True,
        check=False,
    )
    val = proc.stdout if proc.returncode == 0 else None
    cache[key] = val
    return val


def verify_halo_target_references(
    repo_root: str | Path,
    *,
    run_cpu_reference: bool = True,
    git_ref: str | None = HALOBENCH_BASE_COMMIT,
    use_micro_inputs: bool = True,
    target_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify every HaloBench target's git/transformers anchors, OperatorSpec, and CPU reference execution."""
    root = Path(repo_root)
    all_targets = build_halo_unfused_targets()
    if target_ids is None:
        selected = all_targets
    else:
        selected = {resolve_halobench_target_id(t): all_targets[resolve_halobench_target_id(t)] for t in target_ids}

    git_cache: dict[tuple[str, str], str | None] = {}
    report: dict[str, Any] = {
        "repo_root": str(root),
        "git_ref": git_ref,
        "use_micro_inputs": use_micro_inputs,
        "num_targets": len(selected),
        "all_passed": True,
        "targets": {},
    }

    for tid, target in selected.items():
        anchor_results: list[dict[str, Any]] = []
        target_ok = True

        for anchor in target.source_anchors:
            if anchor.base_commit.startswith("transformers"):
                try:
                    import transformers  # noqa: PLC0415

                    mod = importlib.import_module(anchor.module_name)
                    src = inspect.getsource(mod)
                    missing = [sym for sym in anchor.expected_symbols if sym not in src]
                    ok = len(missing) == 0
                    if not ok:
                        target_ok = False
                    anchor_results.append(
                        {
                            **anchor.to_dict(),
                            "verification_mode": "import_inspect",
                            "installed_transformers_version": getattr(transformers, "__version__", "unknown"),
                            "exists": True,
                            "missing_symbols": missing,
                            "passed": ok,
                        }
                    )
                except Exception as exc:
                    target_ok = False
                    anchor_results.append(
                        {
                            **anchor.to_dict(),
                            "verification_mode": "import_inspect",
                            "exists": False,
                            "missing_symbols": list(anchor.expected_symbols),
                            "error": f"{type(exc).__name__}: {exc}",
                            "passed": False,
                        }
                    )
                continue

            eff_ref = git_ref if git_ref is not None else anchor.base_commit
            content: str | None = None
            mode = "git_show"
            if eff_ref:
                content = _read_git_blob(root, eff_ref, anchor.git_relpath(), git_cache)
            if content is None and git_ref is None:
                mode = "filesystem"
                fpath = anchor.resolve_path(root)
                if fpath.is_file():
                    content = fpath.read_text(encoding="utf-8")

            if content is None:
                target_ok = False
                anchor_results.append(
                    {
                        **anchor.to_dict(),
                        "verification_mode": mode,
                        "git_ref_used": eff_ref,
                        "exists": False,
                        "missing_symbols": list(anchor.expected_symbols),
                        "passed": False,
                    }
                )
                continue

            lines = content.splitlines()
            start_idx = max(0, anchor.start_line - 1)
            end_idx = min(len(lines), anchor.end_line)
            snippet = "\n".join(lines[start_idx:end_idx])
            missing = [sym for sym in anchor.expected_symbols if sym not in snippet]
            ok = len(missing) == 0 and end_idx >= anchor.start_line
            if not ok:
                target_ok = False
            anchor_results.append(
                {
                    **anchor.to_dict(),
                    "verification_mode": mode,
                    "git_ref_used": eff_ref,
                    "exists": True,
                    "actual_total_lines": len(lines),
                    "missing_symbols": missing,
                    "passed": ok,
                }
            )

        spec_errors = target.operator_spec.validate()
        if spec_errors:
            target_ok = False

        cpu_ok = True
        cpu_shapes: list[list[int]] = []
        cpu_dtypes: list[str] = []
        cpu_error = ""
        if run_cpu_reference:
            try:
                ns: dict[str, Any] = {}
                exec(target.reference_code, ns)  # noqa: S102
                if "get_inputs" not in ns or "get_micro_inputs" not in ns:
                    raise ValueError("Reference code must define both get_inputs() and get_micro_inputs()")
                mod = ns["Model"](*ns["get_init_inputs"]()).eval()
                inps = ns["get_micro_inputs"]() if use_micro_inputs else ns["get_inputs"]()
                with torch.no_grad():
                    out = mod(*inps)
                outs = list(out) if isinstance(out, tuple) else [out]
                cpu_ok = len(outs) > 0 and all(
                    isinstance(t, torch.Tensor) and torch.isfinite(t.float()).all() for t in outs
                )
                cpu_shapes = [list(t.shape) for t in outs]
                cpu_dtypes = [str(t.dtype) for t in outs]
            except Exception as exc:
                cpu_ok = False
                cpu_error = f"{type(exc).__name__}: {exc}"
            if not cpu_ok:
                target_ok = False

        if not target_ok:
            report["all_passed"] = False
        report["targets"][tid] = {
            "primary": target.primary,
            "bucket": target.bucket,
            "transfer_class": target.transfer_class,
            "diff_mode": target.diff_mode,
            "passed": target_ok,
            "spec_errors": spec_errors,
            "anchors": anchor_results,
            "cpu_reference_passed": cpu_ok,
            "cpu_output_shapes": cpu_shapes,
            "cpu_output_dtypes": cpu_dtypes,
            "cpu_error": cpu_error,
        }

    return report


# ---------------------------------------------------------------------------
# Automated 0%-Contamination Checker
# ---------------------------------------------------------------------------

_DISTINCTIVE_HALOBENCH_SYMBOLS: dict[str, tuple[str, ...]] = {
    "inkling2_topk_router": ("inkling2_topk_router", "Inkling2TopKRouter"),
    "ep_group_limited_topk": ("ep_group_limited_topk", "EPGroupLimitedMoELayerBase", "_group_limited_topk"),
    "muse_spark_residual_gate": ("muse_spark_residual_gate", "MuseSparkResidualGate", "_residual_gate_forward"),
    "gptoss_biased_router": ("gptoss_biased_router", "EPGptOssMoELayer", "_route_with_bias"),
    "divergences_reverse_kl": ("divergences_reverse_kl", "reverse_kl_loss", "_vocab_summed_divergence"),
    "divergences_generalized_jsd": ("divergences_generalized_jsd", "generalized_jsd_loss"),
    "divergences_teacher_topk_loss": ("divergences_teacher_topk_loss", "teacher_topk_log_probs", "_with_tail_bin"),
    "head_logprobs_softcap_tile": ("head_logprobs_softcap_tile", "_head_logits", "_forward_tile"),
    "nemotron_h_grouped_chunk_scan": ("nemotron_h_grouped_chunk_scan", "_grouped_chunk_scan"),
    "fla_chunk_bwd_dqkwg_torch": ("fla_chunk_bwd_dqkwg_torch", "chunk_bwd_dqkwg_torch", "_chunk_bwd_slice"),
    "zaya_doc_causal_cca_conv": ("zaya_doc_causal_cca_conv", "_document_causal_cca_conv"),
    "qwen4exp_doc_short_conv": ("qwen4exp_doc_short_conv", "document_short_conv"),
    "inkling2_message_gate": ("inkling2_message_gate", "Inkling2LoopMessageGate", "_message_gate_forward"),
    "inkling2_block_attn_res": (
        "inkling2_block_attn_res",
        "Inkling2BlockAttentionResidual",
        "_block_attention_residual_forward",
    ),
    "dense_bf16_gemm_mlp_proj": ("dense_bf16_gemm_mlp_proj", "Qwen3MLP"),
    "dense_fp32_lm_head_gemm": ("dense_fp32_lm_head_gemm", "mm_fp32"),
}


def _extract_forward_ast_hash(source: str) -> str | None:
    """Normalized AST hash of Model.forward when non-trivial (>= 2 body statements)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Model":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "forward":
                    body = list(item.body)
                    if (
                        body
                        and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)
                    ):
                        body = body[1:]
                    if len(body) < 2:
                        return None
                    stub = ast.FunctionDef(
                        name="forward",
                        args=item.args,
                        body=body,
                        decorator_list=[],
                        returns=None,
                    )
                    return hashlib.sha256(ast.dump(stub, include_attributes=False).encode("utf-8")).hexdigest()
    return None


def _collect_suite_jsonl_files(suite_paths: Sequence[str | Path]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    patterns = ("train_op_dag_env*.jsonl", "mode_a_seed_bank*.jsonl", "*replay*.jsonl")
    for raw in suite_paths:
        p = Path(raw)
        if p.is_file() and p.suffix == ".jsonl":
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(p)
        elif p.is_dir():
            for pat in patterns:
                for match in sorted(p.glob(pat)):
                    rp = match.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        files.append(match)
    return files


def verify_halobench_zero_contamination(
    *,
    repo_root: str | Path,
    suite_paths: Sequence[str | Path] | None = None,
    targets: Mapping[str, HaloBenchmarkTarget] | None = None,
) -> dict[str, Any]:
    """Verify 0% leakage of HaloBench references/symbols into training suites and kernelforge task code."""
    root = Path(repo_root)
    reg = dict(targets) if targets is not None else build_halo_unfused_targets()

    ref_sha256_to_tid: dict[str, str] = {}
    ref_ast_to_tid: dict[str, str] = {}
    fwd_ast_to_tid: dict[str, str] = {}
    symbol_to_tid: dict[str, str] = {}

    for tid, target in reg.items():
        raw_sha = hashlib.sha256(target.reference_code.encode("utf-8")).hexdigest()
        strip_sha = hashlib.sha256(target.reference_code.strip().encode("utf-8")).hexdigest()
        ref_sha256_to_tid[raw_sha] = tid
        ref_sha256_to_tid[strip_sha] = tid
        ref_ast_to_tid[normalized_code_ast_hash(target.reference_code)] = tid
        fwd_h = _extract_forward_ast_hash(target.reference_code)
        if fwd_h is not None:
            fwd_ast_to_tid[fwd_h] = tid
        for sym in _DISTINCTIVE_HALOBENCH_SYMBOLS.get(tid, (tid,)):
            symbol_to_tid[sym] = tid

    if suite_paths is None:
        eff_suite_paths: list[Path] = [DEFAULT_KF_SUITES_DIR] if DEFAULT_KF_SUITES_DIR.exists() else []
    else:
        eff_suite_paths = [Path(p) for p in suite_paths]

    jsonl_files = _collect_suite_jsonl_files(eff_suite_paths)
    kf_dir = root / "halo" / "environments" / "tasks" / "kernelforge"
    kf_py_files = sorted(kf_dir.rglob("*.py")) if kf_dir.is_dir() else []

    violations: list[dict[str, Any]] = []
    contaminated_targets: set[str] = set()
    files_scanned: list[str] = []
    records_scanned = 0

    for jf in jsonl_files:
        files_scanned.append(str(jf))
        with jf.open("r", encoding="utf-8", errors="ignore") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                records_scanned += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue

                rec_sha = str(rec.get("reference_code_sha256") or "").strip()
                if rec_sha and rec_sha in ref_sha256_to_tid:
                    tid = ref_sha256_to_tid[rec_sha]
                    contaminated_targets.add(tid)
                    violations.append(
                        {
                            "kind": "reference_sha256_match",
                            "target_id": tid,
                            "source": str(jf),
                            "line": line_no,
                        }
                    )

                for field_name in ("reference_code", "seed_code", "answer"):
                    code = rec.get(field_name)
                    if not isinstance(code, str) or not code.strip():
                        continue
                    c_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
                    c_strip_sha = hashlib.sha256(code.strip().encode("utf-8")).hexdigest()
                    for h in (c_sha, c_strip_sha):
                        if h in ref_sha256_to_tid:
                            tid = ref_sha256_to_tid[h]
                            contaminated_targets.add(tid)
                            violations.append(
                                {
                                    "kind": "code_sha256_match",
                                    "field": field_name,
                                    "target_id": tid,
                                    "source": str(jf),
                                    "line": line_no,
                                }
                            )
                    ast_h = normalized_code_ast_hash(code)
                    if ast_h in ref_ast_to_tid:
                        tid = ref_ast_to_tid[ast_h]
                        contaminated_targets.add(tid)
                        violations.append(
                            {
                                "kind": "module_ast_match",
                                "field": field_name,
                                "target_id": tid,
                                "source": str(jf),
                                "line": line_no,
                            }
                        )
                    fwd_h = _extract_forward_ast_hash(code)
                    if fwd_h is not None and fwd_h in fwd_ast_to_tid:
                        tid = fwd_ast_to_tid[fwd_h]
                        contaminated_targets.add(tid)
                        violations.append(
                            {
                                "kind": "forward_ast_match",
                                "field": field_name,
                                "target_id": tid,
                                "source": str(jf),
                                "line": line_no,
                            }
                        )

                for sym, tid in symbol_to_tid.items():
                    if sym in line:
                        contaminated_targets.add(tid)
                        violations.append(
                            {
                                "kind": "symbol_leakage",
                                "symbol": sym,
                                "target_id": tid,
                                "source": str(jf),
                                "line": line_no,
                            }
                        )

    for pyf in kf_py_files:
        files_scanned.append(str(pyf))
        text = pyf.read_text(encoding="utf-8", errors="ignore")
        for sym, tid in symbol_to_tid.items():
            if sym in text:
                contaminated_targets.add(tid)
                violations.append(
                    {
                        "kind": "kernelforge_code_symbol_leakage",
                        "symbol": sym,
                        "target_id": tid,
                        "source": str(pyf),
                    }
                )

    n_targets = max(1, len(reg))
    return {
        "clean": len(violations) == 0,
        "contamination_rate": round(len(contaminated_targets) / n_targets, 4),
        "contaminated_target_ids": sorted(contaminated_targets),
        "targets_checked": len(reg),
        "files_scanned": files_scanned,
        "records_scanned": records_scanned,
        "violation_count": len(violations),
        "violations": violations,
    }
