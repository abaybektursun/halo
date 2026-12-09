#!/usr/bin/env python
"""HaloTrain: Verified 16-op training benchmark registry (`dataset_split="prod_rl_train"`)
pinned verbatim to whitecircle/halo@2e91de0e with 0% overlap against HaloBench.

Provides:
  - 16 standalone CPU/CUDA-executable PyTorch reference models across 4 buckets (4 ops each):
      1. halotrain_moe (moe_routing_gates): halotrain_moe_weighted_unpermute,
         halotrain_moe_route_sort, halotrain_fused_clamped_swiglu,
         halotrain_cohere2_topk_sigmoid_router
      2. halotrain_losses (losses_divergences_heads): halotrain_distill_unnormalized_kl,
         halotrain_distill_slim_loss, halotrain_grpo_score_centering_tis,
         halotrain_grpo_offline_k3_loss
      3. halotrain_mixers (mixers_docs_oracles): halotrain_qsa_block_scores_select,
         halotrain_mhc_sinkhorn_knopp, halotrain_qwen4exp_ple_stream_gate,
         halotrain_qwen4exp_gated_residual_mix
      4. halotrain_lowp (lowp_quantization): halotrain_lowp_block_fp8_quant,
         halotrain_lowp_mxfp8_fake_quant, halotrain_lowp_nvfp4_fake_quant,
         halotrain_lowp_mxfp4_dequant
  - Realistic GPU `get_inputs()` AND fast CPU `get_micro_inputs()` covering all edge cases
  - `git show 2e91de0e` source-anchor & CPU reference verifier (`verify_halotrain_targets`)
  - Automated 0%-overlap disjointness verifier (`verify_halotrain_disjoint_from_halobench`)
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch

from halo.environments.tasks.kernelforge.custom_op import (
    OperatorSpec,
    OutputSpec,
    TensorArgSpec,
    WarmupShapeBucket,
)
from halo.environments.tasks.kernelforge.zygote_verifier import normalized_code_ast_hash
from scripts.environments.evaluation.halobench_targets import (
    _DISTINCTIVE_HALOBENCH_SYMBOLS,
    HALOBENCH_ALL_TARGET_IDS,
    HALOBENCH_BASE_COMMIT,
    LEGACY_TARGET_ID_ALIASES,
    HaloBenchmarkTarget,
    HaloBucket,
    HaloSourceAnchor,
    _extract_forward_ast_hash,
    build_halo_unfused_targets,
)

logger = logging.getLogger(__name__)

__all__ = [
    "HALOTRAIN_ALL_TARGET_IDS",
    "HALOTRAIN_BUCKET_IDS",
    "build_halotrain_targets",
    "verify_halotrain_disjoint_from_halobench",
    "verify_halotrain_targets",
]

HALOTRAIN_BASE_COMMIT = HALOBENCH_BASE_COMMIT
HALOTRAIN_DATASET_SPLIT = "prod_rl_train"


# ---------------------------------------------------------------------------
# Bucket 1: halotrain_moe (4 ops, bucket="moe_routing_gates")
# ---------------------------------------------------------------------------

_REF_HALOTRAIN_MOE_WEIGHTED_UNPERMUTE = '''import torch
import torch.nn as nn


class Model(nn.Module):
    """Verbatim reference for halo.kernels.moe_permute weighted gather-reduce unpermute (2e91de0e L115-120, L144-168).

    Accumulates `out[r] = sum_k weights[j] * expert_out[j]` in fp32 over `j = inv_map[r, k]` with
    an appended zero sentinel row at index `N_sorted` (eliminating atomic bf16 index_add_ contention).
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        expert_out: torch.Tensor,
        weights: torch.Tensor,
        inv_map: torch.Tensor,
    ) -> torch.Tensor:
        weighted = expert_out.float() * weights.float().unsqueeze(-1)
        pad = weighted.new_zeros(1, weighted.shape[1])
        out = torch.cat([weighted, pad], dim=0)[inv_map].sum(dim=1)
        return out.to(expert_out.dtype)


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(0)
    n_out, top_k, hidden = 4096, 8, 2048
    n_sorted = n_out * top_k - 512
    expert_out = torch.randn(n_sorted, hidden, dtype=torch.bfloat16)
    weights = torch.rand(n_sorted, dtype=torch.float32) * 0.5 + 0.05
    inv_map = torch.randint(0, n_sorted, (n_out, top_k), dtype=torch.int64)
    # Mark dropped / non-local slots with sentinel n_sorted
    inv_map[:64, -2:] = n_sorted
    inv_map[0, :] = n_sorted
    return [expert_out, weights, inv_map]


def get_micro_inputs():
    torch.manual_seed(0)
    n_out, top_k, hidden = 32, 4, 64
    n_sorted = 96
    expert_out = torch.randn(n_sorted, hidden, dtype=torch.bfloat16)
    weights = torch.rand(n_sorted, dtype=torch.float32) * 0.5 + 0.05
    inv_map = torch.randint(0, n_sorted, (n_out, top_k), dtype=torch.int64)
    # Exercise sentinel zero row: partial sentinel slots AND a fully sentinel output token row
    inv_map[0, :] = n_sorted
    inv_map[1:8, -1] = n_sorted
    inv_map[2, 1:3] = n_sorted
    return [expert_out, weights, inv_map]
'''

_REF_HALOTRAIN_MOE_ROUTE_SORT = '''import torch
import torch.nn as nn


def _sync_free_bincount(indices: torch.Tensor, size: int) -> torch.Tensor:
    flat = indices.flatten().long()
    counts = torch.zeros(size, dtype=torch.long, device=flat.device)
    counts.scatter_add_(0, flat, torch.ones_like(flat))
    return counts


class Model(nn.Module):
    """Verbatim reference for halo.kernels.moe_route_sort._argsort_routing + build_inv_map + sync_free_bincount
    (2e91de0e moe_route_sort L201-227, moe_permute L75-89, histogram L9-18).
    """

    def __init__(self, num_local_experts: int = 8):
        super().__init__()
        self.num_local_experts = int(num_local_experts)

    def forward(
        self,
        experts: torch.Tensor,
        weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_rows, top_k = experts.shape
        flat_experts = experts.reshape(-1).long()
        flat_weights = weights.reshape(-1)
        flat_token_idx = torch.arange(n_rows, device=experts.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
        order = torch.argsort(flat_experts, stable=True)
        sorted_expert_ids = flat_experts.index_select(0, order)
        sorted_token_idx = flat_token_idx.index_select(0, order)
        sorted_weights = flat_weights.index_select(0, order)
        offs = torch.cumsum(_sync_free_bincount(sorted_expert_ids, self.num_local_experts), dim=0).to(torch.int32)

        n_sorted = sorted_token_idx.shape[0]
        inv_map = torch.full((n_rows, top_k), n_sorted, dtype=torch.long, device=experts.device)
        if n_sorted > 0:
            tok_order = torch.argsort(sorted_token_idx, stable=True)
            rp = sorted_token_idx.index_select(0, tok_order)
            tok_counts = _sync_free_bincount(sorted_token_idx, n_rows)
            starts = torch.cumsum(tok_counts, dim=0) - tok_counts
            slot = torch.arange(n_sorted, device=experts.device) - starts.index_select(0, rp)
            inv_map[rp, slot] = tok_order
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map


def get_init_inputs():
    return [8]


def get_inputs():
    torch.manual_seed(0)
    n_rows, top_k, n_exp = 4096, 8, 8
    experts = torch.randint(0, n_exp, (n_rows, top_k), dtype=torch.int64)
    # Leave expert 7 empty to exercise zero-count prefix sums
    experts = torch.where(experts == 7, torch.zeros_like(experts), experts)
    weights = torch.rand(n_rows, top_k, dtype=torch.float32) + 0.05
    return [experts, weights]


def get_micro_inputs():
    torch.manual_seed(0)
    n_rows, top_k = 32, 4
    # Leave experts 3 and 7 completely empty to exercise empty-expert prefix-sum edges
    active_experts = torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.int64)
    idx = torch.randint(0, len(active_experts), (n_rows, top_k))
    experts = active_experts[idx]
    weights = torch.rand(n_rows, top_k, dtype=torch.float32) + 0.05
    return [experts, weights]
'''

_REF_HALOTRAIN_FUSED_CLAMPED_SWIGLU = '''import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Verbatim reference for packed [gate|up] clamped SwiGLU (halo.kernels.fused_glu L80-82, L279-300;
    halo.distributed.expert_parallel.families.deepseek_v4 L41-45).

    Gate is upper-clamped at `limit` before SiLU; up is symmetrically clamped to `[-limit, limit]`.
    """

    def __init__(self, limit: float = 7.0):
        super().__init__()
        self.limit = float(limit)

    def forward(self, gate_up: torch.Tensor) -> torch.Tensor:
        width = gate_up.shape[-1] // 2
        gate = gate_up[..., :width].float().clamp(max=self.limit)
        up = gate_up[..., width:].float().clamp(min=-self.limit, max=self.limit)
        return (F.silu(gate) * up).to(gate_up.dtype)


def get_init_inputs():
    return [7.0]


def get_inputs():
    torch.manual_seed(0)
    gate_up = torch.randn(4096, 4096, dtype=torch.bfloat16) * 4.0
    return [gate_up]


def get_micro_inputs():
    torch.manual_seed(0)
    gate_up = torch.randn(32, 128, dtype=torch.bfloat16) * 4.0
    # Exercise clamp boundaries: > +limit, < -limit, and exact +/-7.0 on both gate and up halves
    gate_up[0, :8] = 12.0
    gate_up[0, 8:16] = -12.0
    gate_up[0, 16:24] = 7.0
    gate_up[0, 64:72] = 12.0
    gate_up[0, 72:80] = -12.0
    gate_up[0, 80:88] = -7.0
    return [gate_up]
'''

_REF_HALOTRAIN_COHERE2_TOPK_SIGMOID_ROUTER = '''import torch
import torch.nn as nn


class Model(nn.Module):
    """Verbatim reference for Cohere2 raw-logit biased top-k + post-selection sigmoid routing
    (halo.distributed.expert_parallel.families.cohere2_moe L57-68, norm_topk_prob=False).

    Uses canonical descending top-k order (sorted=True) for deterministic elementwise parity.
    """

    def __init__(self, top_k: int = 8, norm_topk_prob: bool = False, eps: float = 1e-20):
        super().__init__()
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.eps = float(eps)

    def forward(
        self,
        router_logits: torch.Tensor,
        balancing_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        selection_scores = router_logits.detach().float() + balancing_bias.float()
        topk_indices = torch.topk(selection_scores, k=self.top_k, dim=-1, sorted=True).indices
        selected_logits = router_logits.float().gather(-1, topk_indices)
        weights = torch.sigmoid(selected_logits)
        if self.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + self.eps)
        return topk_indices, weights.to(router_logits.dtype)


def get_init_inputs():
    return [8, False, 1e-20]


def get_inputs():
    torch.manual_seed(0)
    router_logits = torch.randn(4096, 64, dtype=torch.float32) * 2.0
    balancing_bias = torch.randn(64, dtype=torch.float32) * 0.2
    return [router_logits, balancing_bias]


def get_micro_inputs():
    torch.manual_seed(0)
    router_logits = torch.randn(64, 32, dtype=torch.float32) * 2.0
    balancing_bias = torch.randn(32, dtype=torch.float32) * 0.2
    # Exercise extreme logit magnitudes where sigmoid saturates near 0 and 1
    router_logits[0, :4] = 15.0
    router_logits[1, :4] = -15.0
    return [router_logits, balancing_bias]
'''


# ---------------------------------------------------------------------------
# Bucket 2: halotrain_losses (4 ops, bucket="losses_divergences_heads")
# ---------------------------------------------------------------------------

_REF_HALOTRAIN_DISTILL_UNNORMALIZED_KL = '''import torch
import torch.nn as nn
import torch.nn.functional as F

_LOGIT_NEG_INF_FLOOR = torch.finfo(torch.float32).min


def _masked_log_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    scaled = logits.float() / temperature
    return F.log_softmax(scaled.masked_fill(torch.isneginf(scaled), _LOGIT_NEG_INF_FLOOR), dim=-1)


class Model(nn.Module):
    """Verbatim reference for vocab-reduced unnormalized_kl_loss (Schulman k3 mass-corrected KL)
    from halo.trainers.distillation.divergences (2e91de0e L94-103).
    """

    def __init__(self, temperature: float = 1.5):
        super().__init__()
        self.temperature = float(temperature)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> torch.Tensor:
        student_lp = _masked_log_probs(student_logits, self.temperature)
        teacher_lp = _masked_log_probs(teacher_logits.detach(), self.temperature)
        student_probs = student_lp.exp()
        log_ratio = student_lp - teacher_lp
        elem = (student_probs * log_ratio + (teacher_lp.exp() - student_probs)) * (self.temperature ** 2)
        return elem.sum(dim=-1)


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
    # Exercise -inf vocab padding floor in both student and teacher
    student_logits[:, -8:] = float("-inf")
    teacher_logits[:, -8:] = float("-inf")
    return [student_logits, teacher_logits]
'''

_REF_HALOTRAIN_DISTILL_SLIM_LOSS = '''import torch
import torch.nn as nn
import torch.nn.functional as F

_LOGIT_NEG_INF_FLOOR = torch.finfo(torch.float32).min


def _masked_log_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    scaled = logits.float() / temperature
    return F.log_softmax(scaled.masked_fill(torch.isneginf(scaled), _LOGIT_NEG_INF_FLOOR), dim=-1)


class Model(nn.Module):
    """Verbatim reference for vocab-reduced slim_loss (dual-temperature T=1 gold-token gate x T=1.5 softened KL)
    from halo.trainers.distillation.divergences (2e91de0e L117-124).
    """

    def __init__(self, temperature: float = 1.5, prob_floor: float = 1e-9):
        super().__init__()
        self.temperature = float(temperature)
        self.prob_floor = float(prob_floor)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        hard_labels: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            safe_labels = hard_labels.clamp_min(0).unsqueeze(-1)
            s_raw = student_logits.detach().float()
            t_raw = teacher_logits.detach().float()
            s_clean = s_raw.masked_fill(torch.isneginf(s_raw), _LOGIT_NEG_INF_FLOOR)
            t_clean = t_raw.masked_fill(torch.isneginf(t_raw), _LOGIT_NEG_INF_FLOOR)
            student_gold = (s_clean.gather(-1, safe_labels).squeeze(-1) - s_clean.logsumexp(dim=-1)).exp()
            teacher_gold = (t_clean.gather(-1, safe_labels).squeeze(-1) - t_clean.logsumexp(dim=-1)).exp()
            gate_weight = 1.0 - torch.exp(-teacher_gold / student_gold.clamp(min=self.prob_floor))

        student_lp = _masked_log_probs(student_logits, self.temperature)
        teacher_lp = _masked_log_probs(teacher_logits.detach(), self.temperature)
        per_token_kl = (teacher_lp.exp() * (teacher_lp - student_lp) * (self.temperature ** 2)).sum(dim=-1)
        return gate_weight * per_token_kl


def get_init_inputs():
    return [1.5, 1e-9]


def get_inputs():
    torch.manual_seed(0)
    student_logits = torch.randn(512, 65536, dtype=torch.bfloat16)
    teacher_logits = torch.randn(512, 65536, dtype=torch.bfloat16)
    hard_labels = torch.randint(0, 65536, (512,), dtype=torch.int64)
    hard_labels[:16] = -100
    return [student_logits, teacher_logits, hard_labels]


def get_micro_inputs():
    torch.manual_seed(0)
    student_logits = torch.randn(16, 256, dtype=torch.bfloat16)
    teacher_logits = torch.randn(16, 256, dtype=torch.bfloat16)
    # Exercise -inf vocab padding, -100 ignore labels, and near-zero student gold prob hitting prob_floor=1e-9
    student_logits[:, -8:] = float("-inf")
    teacher_logits[:, -8:] = float("-inf")
    hard_labels = torch.randint(0, 248, (16,), dtype=torch.int64)
    hard_labels[0] = -100
    hard_labels[1] = 3
    student_logits[1, 3] = -30.0
    teacher_logits[1, 3] = 8.0
    return [student_logits, teacher_logits, hard_labels]
'''

_REF_HALOTRAIN_GRPO_SCORE_CENTERING_TIS = '''import math
import torch
import torch.nn as nn


class Model(nn.Module):
    """Verbatim reference for TIS score-centered GRPO log-prob estimator
    (halo.trainers.grpo.objective.score_centering 2e91de0e L34-55, L69-124).
    """

    def __init__(self, tis_clip: float = 2.0, eps: float = 1e-6):
        super().__init__()
        self.tis_clip = float(tis_clip)
        self.eps = float(eps)

    def forward(
        self,
        lp_y: torch.Tensor,
        lp_head: torch.Tensor,
        q_y: torch.Tensor,
        q_head: torch.Tensor,
        head_mask: torch.Tensor,
        active: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        usable = active & torch.isfinite(q_y)
        slot = head_mask & usable.unsqueeze(-1) & torch.isfinite(lp_head.detach())
        with torch.no_grad():
            p_head = lp_head.detach().masked_fill(~slot, -math.inf).exp()
            q_log = q_head.masked_fill(~slot, -math.inf)
            q_prob = q_log.exp()
            mass_p = p_head.sum(dim=-1)
            mass_q = q_prob.sum(dim=-1)
            rho = (1.0 - mass_q).clamp_min(self.eps) / (1.0 - mass_p).clamp_min(self.eps)
            log_ratio_y = torch.where(usable, lp_y.detach() - q_y, 0.0)
            weight = log_ratio_y.exp().clamp_max(self.tis_clip)
            head_mass = torch.minimum(p_head, self.tis_clip * q_prob)
            alpha = (self.tis_clip * rho).clamp_max(1.0)
            residual = head_mass - alpha.unsqueeze(-1) * p_head
        correction = (residual * torch.where(slot, lp_head, 0.0)).sum(dim=-1)
        centered = torch.where(usable, weight * lp_y - correction, lp_y)
        return centered, correction.detach(), weight


def get_init_inputs():
    return [2.0, 1e-6]


def get_inputs():
    torch.manual_seed(0)
    n_tok, k_head = 4096, 32
    lp_head = torch.log_softmax(torch.randn(n_tok, k_head + 16, dtype=torch.float32), dim=-1)[:, :k_head].contiguous()
    q_head = torch.log_softmax(torch.randn(n_tok, k_head + 16, dtype=torch.float32), dim=-1)[:, :k_head].contiguous()
    lp_y = lp_head[:, 0].clone()
    q_y = q_head[:, 0].clone()
    head_mask = torch.ones(n_tok, k_head, dtype=torch.bool)
    head_mask[:128, -8:] = False
    q_head = q_head.masked_fill(~head_mask, float("-inf"))
    active = torch.ones(n_tok, dtype=torch.bool)
    active[:64] = False
    return [lp_y, lp_head, q_y, q_head, head_mask, active]


def get_micro_inputs():
    torch.manual_seed(0)
    n_tok, k_head = 32, 16
    lp_head = torch.log_softmax(torch.randn(n_tok, k_head + 8, dtype=torch.float32), dim=-1)[:, :k_head].contiguous()
    q_head = torch.log_softmax(torch.randn(n_tok, k_head + 8, dtype=torch.float32), dim=-1)[:, :k_head].contiguous()
    lp_y = lp_head[:, 0].clone()
    q_y = q_head[:, 0].clone()
    # Exercise TIS clip boundary, inactive rows, non-finite q_y, and masked unused top-k slots
    lp_y[6] = -0.1
    q_y[6] = -3.0
    head_mask = torch.ones(n_tok, k_head, dtype=torch.bool)
    head_mask[:, -4:] = False
    head_mask[2, 4:] = False
    q_head = q_head.masked_fill(~head_mask, float("-inf"))
    active = torch.ones(n_tok, dtype=torch.bool)
    active[:4] = False
    q_y[4] = float("-inf")
    return [lp_y, lp_head, q_y, q_head, head_mask, active]
'''

_REF_HALOTRAIN_GRPO_OFFLINE_K3_LOSS = '''import torch
import torch.nn as nn


class Model(nn.Module):
    """Verbatim reference for offline GRPO negative-advantage log-prob clamp + detached-ceiling k3 KL
    (halo.trainers.grpo.objective.offline_loss 2e91de0e L20-57, logratio L13-14, L84-88).
    """

    def __init__(self, min_log_prob: float = -8.0, beta: float = 0.04, kl_logratio_clamp: float = 5.0):
        super().__init__()
        self.min_log_prob = float(min_log_prob)
        self.beta = float(beta)
        self.kl_logratio_clamp = float(kl_logratio_clamp)

    def forward(
        self,
        token_logps: torch.Tensor,
        ref_logps: torch.Tensor,
        advantages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        clamped_logps = torch.where(
            (advantages < 0).unsqueeze(1),
            token_logps.clamp(min=self.min_log_prob),
            token_logps,
        )
        per_token_loss = -(clamped_logps * advantages.unsqueeze(1))
        ceiling = clamped_logps.detach() + self.kl_logratio_clamp
        clamped_ref = torch.minimum(ref_logps, ceiling)
        log_diff = clamped_ref - clamped_logps
        per_token_kl = torch.exp(log_diff) - log_diff - 1.0
        total_loss = per_token_loss + self.beta * per_token_kl
        return total_loss, per_token_kl


def get_init_inputs():
    return [-8.0, 0.04, 5.0]


def get_inputs():
    torch.manual_seed(0)
    batch, seq_len = 32, 2048
    token_logps = -torch.rand(batch, seq_len, dtype=torch.float32) * 10.0 - 0.05
    ref_logps = -torch.rand(batch, seq_len, dtype=torch.float32) * 10.0 - 0.05
    advantages = torch.randn(batch, dtype=torch.float32)
    return [token_logps, ref_logps, advantages]


def get_micro_inputs():
    torch.manual_seed(0)
    batch, seq_len = 16, 64
    token_logps = -torch.rand(batch, seq_len, dtype=torch.float32) * 10.0 - 0.05
    ref_logps = -torch.rand(batch, seq_len, dtype=torch.float32) * 10.0 - 0.05
    advantages = torch.randn(batch, dtype=torch.float32)
    # Exercise negative-advantage floor, unclamped positive-advantage rows, zero advantage, and k3 KL ceiling (+5.0)
    advantages[0] = -1.5
    advantages[1] = 1.5
    advantages[2] = 0.0
    token_logps[0, :8] = -12.0
    token_logps[1, :8] = -12.0
    token_logps[3, :8] = -9.0
    ref_logps[3, :8] = -0.5
    return [token_logps, ref_logps, advantages]
'''


# ---------------------------------------------------------------------------
# Bucket 3: halotrain_mixers (4 ops, bucket="mixers_docs_oracles")
# ---------------------------------------------------------------------------

_REF_HALOTRAIN_QSA_BLOCK_SCORES_SELECT = '''import math
import torch
import torch.nn as nn


class Model(nn.Module):
    """Verbatim reference for Qwen4Exp QSA ReLU block scoring + causal top-k block selection
    (halo.models.families.qwen4_exp.sparse_attention 2e91de0e L55-58, L74-88).
    """

    def __init__(self, block_topk: int = 8):
        super().__init__()
        self.block_topk = int(block_topk)

    def forward(
        self,
        queries: torch.Tensor,
        pooled: torch.Tensor,
        complete: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        blocks = pooled.shape[0]
        columns = torch.arange(self.block_topk, device=queries.device)
        every_block = torch.where(columns < complete.unsqueeze(-1), columns, -1)
        if blocks <= self.block_topk:
            return every_block, torch.zeros(complete.shape, dtype=torch.bool, device=queries.device)
        raw_scores = torch.matmul(queries.float(), pooled.float().transpose(-1, -2)).transpose(-1, -2)
        block_scores = torch.relu(raw_scores).sum(dim=-1) / math.sqrt(pooled.shape[-1])
        scores = block_scores.masked_fill(
            torch.arange(blocks, device=queries.device) >= complete.unsqueeze(-1), -torch.inf
        )
        values, top = scores.topk(self.block_topk + 1, dim=-1, sorted=True)
        sparse = complete > self.block_topk
        selected = torch.where(sparse.unsqueeze(-1), top[:, : self.block_topk], every_block)
        tied = sparse & (values[:, self.block_topk - 1] == values[:, self.block_topk])
        return selected, tied


def get_init_inputs():
    return [8]


def get_inputs():
    torch.manual_seed(0)
    n_queries, index_heads, head_dim, n_blocks = 1024, 32, 64, 512
    queries = torch.randn(n_queries, index_heads, head_dim, dtype=torch.bfloat16)
    pooled = torch.randn(n_blocks, head_dim, dtype=torch.bfloat16)
    complete = torch.linspace(0, n_blocks, n_queries, dtype=torch.int64).clamp(0, n_blocks)
    return [queries, pooled, complete]


def get_micro_inputs():
    torch.manual_seed(0)
    n_queries, index_heads, head_dim, n_blocks = 32, 8, 32, 24
    queries = torch.randn(n_queries, index_heads, head_dim, dtype=torch.bfloat16)
    pooled = torch.randn(n_blocks, head_dim, dtype=torch.bfloat16)
    complete = torch.randint(9, n_blocks + 1, (n_queries,), dtype=torch.int64)
    # Exercise complete == 0 (all -1), dense complete <= block_topk, and sparse complete > block_topk
    complete[0] = 0
    complete[1] = 1
    complete[2] = 4
    complete[3] = 8
    return [queries, pooled, complete]
'''

_REF_HALOTRAIN_MHC_SINKHORN_KNOPP = '''import torch
import torch.nn as nn


class Model(nn.Module):
    """Verbatim reference for 20-iter Sinkhorn-Knopp doubly-stochastic projection
    (halo.kernels.hyper_connection 2e91de0e L226-258, L312-341).
    """

    def __init__(self, iters: int = 20, eps: float = 1e-6):
        super().__init__()
        self.iters = int(iters)
        self.eps = float(eps)

    def forward(self, comb: torch.Tensor) -> torch.Tensor:
        m = comb.float()
        m = m / (m.sum(dim=-2, keepdim=True) + self.eps)
        for _ in range(self.iters - 1):
            m = m / (m.sum(dim=-1, keepdim=True) + self.eps)
            m = m / (m.sum(dim=-2, keepdim=True) + self.eps)
        return m


def get_init_inputs():
    return [20, 1e-6]


def get_inputs():
    torch.manual_seed(0)
    logits = torch.randn(1, 4096, 4, 4, dtype=torch.float32)
    comb = torch.softmax(logits, dim=-1) + 1e-6
    return [comb]


def get_micro_inputs():
    torch.manual_seed(0)
    logits = torch.randn(2, 32, 4, 4, dtype=torch.float32)
    # Exercise peaked matrices and near-zero eps floor
    logits[0, 0] = logits[0, 0] * 6.0
    comb = torch.softmax(logits, dim=-1) + 1e-6
    comb[0, 1] = 1e-6
    return [comb]
'''

_REF_HALOTRAIN_QWEN4EXP_PLE_STREAM_GATE = '''import math
import torch
import torch.nn as nn


class Model(nn.Module):
    """Verbatim reference for Qwen4Exp PLE multi-stream signed-sqrt dot-product gating
    (halo.models.families.qwen4_exp.documents 2e91de0e L114-133).
    """

    def __init__(self, hc_count: int = 4, eps: float = 1e-6):
        super().__init__()
        self.hc_count = int(hc_count)
        self.eps = float(eps)

    def forward(
        self,
        key_normed: torch.Tensor,
        query_normed: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        hidden_size = key_normed.shape[-1]
        gate = (key_normed.float() * query_normed.float()).sum(dim=-1, keepdim=True) / math.sqrt(hidden_size)
        gate = gate.abs().clamp_min(self.eps).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.float().unsqueeze(-2)
        return gated_value.flatten(-2).to(value.dtype)


def get_init_inputs():
    return [4, 1e-6]


def get_inputs():
    torch.manual_seed(0)
    b, t, s, h = 1, 4096, 4, 2048
    return [
        torch.randn(b, t, s, h, dtype=torch.bfloat16),
        torch.randn(b, t, s, h, dtype=torch.bfloat16),
        torch.randn(b, t, h, dtype=torch.bfloat16),
    ]


def get_micro_inputs():
    torch.manual_seed(0)
    b, t, s, h = 2, 32, 4, 64
    key_normed = torch.randn(b, t, s, h, dtype=torch.bfloat16)
    query_normed = torch.randn(b, t, s, h, dtype=torch.bfloat16)
    value = torch.randn(b, t, h, dtype=torch.bfloat16)
    # Exercise exact zero dot-product (clamp_min(eps) before sqrt), negative sign, and large positive sign
    key_normed[0, 0] = 0.0
    query_normed[0, 1] = -key_normed[0, 1]
    query_normed[0, 2] = key_normed[0, 2] * 3.0
    return [key_normed, query_normed, value]
'''

_REF_HALOTRAIN_QWEN4EXP_GATED_RESIDUAL_MIX = '''import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Verbatim reference for Qwen4Exp gated residual low-rank SiLU + F.linear + sigmoid stream collapse
    (halo.kernels.gated_residual 2e91de0e L147-200, halo.models.families.qwen4_exp.gated_residual L105-114).
    """

    def __init__(self, streams: int = 4):
        super().__init__()
        self.streams = int(streams)

    def forward(
        self,
        normed: torch.Tensor,
        down: torch.Tensor,
        w_up: torch.Tensor,
    ) -> torch.Tensor:
        rows = normed.shape[0]
        hidden = w_up.shape[0] // self.streams
        up = F.linear(F.silu(down / self.streams), w_up)
        mixed = (torch.sigmoid(up) * normed).view(rows, self.streams, hidden).mean(dim=-2)
        return mixed


def get_init_inputs():
    return [4]


def get_inputs():
    torch.manual_seed(0)
    rows, streams, hidden, rank = 4096, 4, 2048, 128
    normed = torch.randn(rows, streams * hidden, dtype=torch.bfloat16)
    down = torch.randn(rows, rank, dtype=torch.bfloat16)
    w_up = torch.randn(streams * hidden, rank, dtype=torch.bfloat16) * 0.05
    return [normed, down, w_up]


def get_micro_inputs():
    torch.manual_seed(0)
    rows, streams, hidden, rank = 32, 4, 64, 16
    normed = torch.randn(rows, streams * hidden, dtype=torch.bfloat16)
    down = torch.randn(rows, rank, dtype=torch.bfloat16)
    w_up = torch.randn(streams * hidden, rank, dtype=torch.bfloat16) * 0.05
    return [normed, down, w_up]
'''


# ---------------------------------------------------------------------------
# Bucket 4: halotrain_lowp (4 ops, bucket="lowp_quantization")
# ---------------------------------------------------------------------------

_REF_HALOTRAIN_LOWP_BLOCK_FP8_QUANT = '''import torch
import torch.nn as nn
import torch.nn.functional as F

_E4M3_MAX = 448.0
_AMAX_FLOOR = 1e-12


def _pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    mantissa, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - (mantissa == 0.5).to(exponent.dtype))


class Model(nn.Module):
    """Verbatim reference for 128x128 block-FP8 weight quantization with pow2-ceil scale
    (halo.kernels.lowp.block_fp8 2e91de0e L10-34).

    Returns `(q_fp8_bits, scale_inv)` where `q_fp8_bits = quantized.view(torch.uint8)` carries the
    exact float8_e4m3fn bit pattern (ensuring full CPU parity/opcheck compatibility alongside fp32 scale_inv).
    """

    def __init__(self, block_size: int = 128):
        super().__init__()
        self.block_size = int(block_size)

    def forward(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        blk = self.block_size
        n, k = weight.shape[-2:]
        padded = F.pad(weight.float(), (0, -k % blk, 0, -n % blk))
        blocks = padded.reshape(
            *padded.shape[:-2], padded.shape[-2] // blk, blk, padded.shape[-1] // blk, blk
        )
        amax = blocks.abs().amax(dim=(-3, -1), keepdim=True).clamp_min(_AMAX_FLOOR)
        scale = _pow2_ceil(amax / _E4M3_MAX)
        quantized = (blocks / scale).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
        quantized = quantized.reshape(padded.shape)[..., :n, :k].contiguous()
        return quantized.view(torch.uint8), scale[..., 0, :, 0].contiguous()


def get_init_inputs():
    return [128]


def get_inputs():
    torch.manual_seed(0)
    weight = torch.randn(2048, 4096, dtype=torch.bfloat16) * 0.5
    return [weight]


def get_micro_inputs():
    torch.manual_seed(0)
    # Non-multiple of 128 exercises zero-padding along both axes, plus an all-zero block and exact pow2 boundary
    weight = torch.randn(160, 192, dtype=torch.bfloat16) * 0.5
    weight[:128, 128:] = 0.0
    weight[0, 0] = 448.0 * 0.25  # exact pow2 ratio -> mantissa == 0.5 in _pow2_ceil
    return [weight]
'''

_REF_HALOTRAIN_LOWP_MXFP8_FAKE_QUANT = '''import torch
import torch.nn as nn

_E4M3_MAX = 448.0
_E8M0_BIAS = 127
_E8M0_NAN = 255
_AMAX_FLOOR = torch.finfo(torch.float32).tiny


class Model(nn.Module):
    """Verbatim reference for OCP MXFP8 1x32 E8M0 quantize-dequantize round-trip
    (halo.kernels.lowp.quantization 2e91de0e L171-176, L183-202, L257-265).
    """

    def __init__(self, block_size: int = 32):
        super().__init__()
        self.block_size = int(block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead, k = x.shape[:-1], x.shape[-1]
        blocks = x.float().reshape(*lead, k // self.block_size, self.block_size)
        amax = blocks.abs().amax(dim=-1, keepdim=True)
        scale_exp = torch.ceil(torch.log2(amax.clamp(min=_AMAX_FLOOR) / _E4M3_MAX)).clamp(-_E8M0_BIAS, _E8M0_BIAS)
        biased = (scale_exp + _E8M0_BIAS).to(torch.uint8).masked_fill(amax.isnan(), _E8M0_NAN)
        inf_block = scale_exp == _E8M0_BIAS
        scaled = blocks * torch.where(inf_block, 0.5, 1.0) * torch.exp2(inf_block.float() - scale_exp)
        quant = scaled.clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
        scale_f = torch.exp2(biased.float() - _E8M0_BIAS).masked_fill(biased == _E8M0_NAN, float("nan"))
        out = (quant.float() * scale_f).reshape(*lead, k)
        return out.to(x.dtype)


def get_init_inputs():
    return [32]


def get_inputs():
    torch.manual_seed(0)
    x = torch.randn(4096, 4096, dtype=torch.bfloat16)
    return [x]


def get_micro_inputs():
    torch.manual_seed(0)
    x = torch.randn(16, 128, dtype=torch.bfloat16)
    # Exercise all-zero block, tiny subnormal-range block, and large magnitude block
    x[0, :32] = 0.0
    x[1, :32] = 1e-6
    x[2, :32] = x[2, :32] * 120.0
    return [x]
'''

_REF_HALOTRAIN_LOWP_NVFP4_FAKE_QUANT = '''import torch
import torch.nn as nn

_E4M3_MAX = 448.0
_E2M1_MAX = 6.0
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_BOUNDARIES = tuple((a + b) / 2.0 for a, b in zip(_E2M1_LEVELS[:-1], _E2M1_LEVELS[1:], strict=True))
_E2M1_TIES_UP = _E2M1_BOUNDARIES[1::2]
_AMAX_FLOOR = torch.finfo(torch.float32).tiny
_NVFP4_GLOBAL_SCALE_DIVISOR = _E4M3_MAX * _E2M1_MAX


class Model(nn.Module):
    """Verbatim reference for NVFP4 two-level global + 1x16 E4M3 + E2M1 RNE fake-quant round-trip
    (halo.kernels.lowp.quantization 2e91de0e L205-246, L290-291).
    """

    def __init__(self, block_size: int = 16):
        super().__init__()
        self.block_size = int(block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead, k = x.shape[:-1], x.shape[-1]
        blocks = x.float().reshape(*lead, k // self.block_size, self.block_size)
        tensor_amax = blocks.abs().amax() if blocks.numel() else blocks.new_zeros(())
        global_scale = torch.exp2(
            torch.ceil(torch.log2(tensor_amax.clamp(min=_AMAX_FLOOR) / _NVFP4_GLOBAL_SCALE_DIVISOR))
        )
        amax = blocks.abs().amax(dim=-1, keepdim=True)
        global_divisor = global_scale.masked_fill(global_scale == 0, 1.0)
        scale = (amax / _E2M1_MAX / global_divisor).clamp(max=_E4M3_MAX).to(torch.float8_e4m3fn)
        divisor = scale.float() * global_scale
        scaled = blocks / divisor.masked_fill(divisor == 0, 1.0)

        sign = (scaled < 0).to(torch.uint8)
        mag = scaled.abs().clamp(max=_E2M1_MAX)
        boundaries = torch.tensor(_E2M1_BOUNDARIES, device=blocks.device, dtype=mag.dtype)
        ties_up_vals = torch.tensor(_E2M1_TIES_UP, device=blocks.device, dtype=mag.dtype)
        levels = torch.tensor(_E2M1_LEVELS, device=blocks.device, dtype=torch.float32)
        codes = torch.bucketize(mag, boundaries).to(torch.uint8)
        ties_up = torch.isin(mag, ties_up_vals)
        q_idx = (codes + ties_up.to(torch.uint8)).to(torch.long)
        deq = levels[q_idx] * (1.0 - 2.0 * sign.float()) * divisor
        return deq.reshape(*lead, k).to(x.dtype)


def get_init_inputs():
    return [16]


def get_inputs():
    torch.manual_seed(0)
    x = torch.randn(4096, 4096, dtype=torch.bfloat16)
    return [x]


def get_micro_inputs():
    torch.manual_seed(0)
    x = torch.randn(16, 64, dtype=torch.bfloat16).clamp(-3.0, 3.0)
    # Row 0 block 0: all-zero block
    x[0, :16] = 0.0
    # Row 1 block 0: exact E2M1 midpoints with tensor amax == 6.0 so global_scale=1/256, scale=256.0, divisor=1.0
    x[1, :16] = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 6.0, -6.0],
        dtype=torch.bfloat16,
    )
    return [x]
'''

_REF_HALOTRAIN_LOWP_MXFP4_DEQUANT = '''import torch
import torch.nn as nn

_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E8M0_BIAS = 127
_E8M0_NAN = 255


class Model(nn.Module):
    """Verbatim reference for packed 4-bit MXFP4 nibble unpack + E8M0 dequantization
    (halo.kernels.lowp.quantization 2e91de0e L179-180, L294-311).
    """

    def __init__(self, block_size: int = 32):
        super().__init__()
        self.block_size = int(block_size)

    def forward(self, packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        low = (packed & 0x0F).to(torch.long)
        high = (packed >> 4).to(torch.long)
        levels = torch.tensor(_E2M1_LEVELS, device=packed.device, dtype=torch.float32)
        mag = torch.stack([levels[low & 0x7], levels[high & 0x7]], dim=-1)
        sgn = torch.stack([1.0 - 2.0 * (low >> 3).float(), 1.0 - 2.0 * (high >> 3).float()], dim=-1)
        elems = (mag * sgn).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
        scale_f = torch.exp2(scales.float() - _E8M0_BIAS).masked_fill(scales == _E8M0_NAN, float("nan"))
        lead, k = elems.shape[:-1], elems.shape[-1]
        out = (elems.reshape(*lead, k // self.block_size, self.block_size) * scale_f.unsqueeze(-1)).reshape(*lead, k)
        return out.to(torch.bfloat16)


def get_init_inputs():
    return [32]


def get_inputs():
    torch.manual_seed(0)
    m, k = 4096, 4096
    packed = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8)
    scales = torch.randint(115, 140, (m, k // 32), dtype=torch.uint8)
    return [packed, scales]


def get_micro_inputs():
    torch.manual_seed(0)
    m, k = 16, 128
    packed = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8)
    # Row 0 covers every 4-bit E2M1 nibble 0x0..0xF in both low and high nibble lanes
    nibbles = torch.arange(16, dtype=torch.uint8)
    packed[0, :16] = nibbles | (((nibbles + 7) & 0x0F) << 4)
    # Row 1: all-zero nibbles
    packed[1, :] = 0
    # Finite E8M0 scale codes strictly inside [115, 139]
    scales = torch.randint(115, 140, (m, k // 32), dtype=torch.uint8)
    scales[0, 0] = 115
    scales[0, 1] = 127
    scales[0, 2] = 139
    return [packed, scales]
'''


# ---------------------------------------------------------------------------
# Public Target IDs & Bucket Registry
# ---------------------------------------------------------------------------

HALOTRAIN_BUCKET_IDS: dict[str, tuple[str, ...]] = {
    "halotrain_moe": (
        "halotrain_moe_weighted_unpermute",
        "halotrain_moe_route_sort",
        "halotrain_fused_clamped_swiglu",
        "halotrain_cohere2_topk_sigmoid_router",
    ),
    "halotrain_losses": (
        "halotrain_distill_unnormalized_kl",
        "halotrain_distill_slim_loss",
        "halotrain_grpo_score_centering_tis",
        "halotrain_grpo_offline_k3_loss",
    ),
    "halotrain_mixers": (
        "halotrain_qsa_block_scores_select",
        "halotrain_mhc_sinkhorn_knopp",
        "halotrain_qwen4exp_ple_stream_gate",
        "halotrain_qwen4exp_gated_residual_mix",
    ),
    "halotrain_lowp": (
        "halotrain_lowp_block_fp8_quant",
        "halotrain_lowp_mxfp8_fake_quant",
        "halotrain_lowp_nvfp4_fake_quant",
        "halotrain_lowp_mxfp4_dequant",
    ),
}

HALOTRAIN_ALL_TARGET_IDS: tuple[str, ...] = tuple(
    tid for bucket_ids in HALOTRAIN_BUCKET_IDS.values() for tid in bucket_ids
)


def build_halotrain_targets() -> dict[str, HaloBenchmarkTarget]:
    """Return the complete verified 16-op HaloTrain (`prod_rl_train`) registry pinned to 2e91de0e."""
    lowp_bucket = cast(HaloBucket, "lowp_quantization")
    targets: tuple[HaloBenchmarkTarget, ...] = (
        # ---------------- Bucket 1: halotrain_moe (4 ops) ----------------
        HaloBenchmarkTarget(
            target_id="halotrain_moe_weighted_unpermute",
            title="MoE Atomic-Free Weighted Gather-Reduce Unpermute (inv_map + N_sorted Sentinel)",
            primary=True,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Replaces bf16 CAS-loop index_add_ scatter contention with an atomic-free fp32 "
                "gather-reduce over inv_map with a zero sentinel row at index N_sorted."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.kernels.moe_permute",
                    start_line=115,
                    end_line=120,
                    expected_symbols=("padded_gather_reduce", "weight.unsqueeze(-1)", "inv_map"),
                ),
                HaloSourceAnchor(
                    module_name="halo.kernels.moe_permute",
                    start_line=144,
                    end_line=168,
                    expected_symbols=("MoEWeightedUnpermute", "gather_reduce_rows", "sorted_token_idx"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_moe_weighted_unpermute",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(
                        name="expert_out", dtype="bfloat16", shape_expr=("N_sorted", "H"), requires_grad=True
                    ),
                    TensorArgSpec(name="weights", dtype="float32", shape_expr=("N_sorted",), requires_grad=True),
                    TensorArgSpec(name="inv_map", dtype="int64", shape_expr=("N_out", "K")),
                ),
                outputs=(
                    OutputSpec(
                        name="out",
                        shape_expr="(inv_map.shape[0], expert_out.shape[1])",
                        dtype_expr="expert_out.dtype",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"expert_out": (128, 128), "weights": (128,), "inv_map": (32, 4)},
                        label="m32_k4_h128",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={},
                description="Atomic-free MoE weighted gather-reduce unpermute over inv_map with N_sorted sentinel.",
            ),
            reference_code=_REF_HALOTRAIN_MOE_WEIGHTED_UNPERMUTE,
            expected_failure_boundary=(
                "Single-pass Triton gather-reduce in fp32 avoids padded cat materialization and "
                "intermediate bf16 rounding; must guard sentinel inv_map == N_sorted."
            ),
            bucket="moe_routing_gates",
            transfer_class="in_family_transfer",
            diff_mode="differentiable_fb",
            allow_hybrid_cublas_triton=False,
        ),
        HaloBenchmarkTarget(
            target_id="halotrain_moe_route_sort",
            title="MoE Sync-Free Stable Route Sort + Prefix Offsets + Inverse Gather Map",
            primary=True,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Fuses stable expert sorting, sync-free scatter_add_ histogram prefix sums (offs), "
                "and inverse gather map (inv_map) construction without host-syncing torch.bincount."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.kernels.moe_route_sort",
                    start_line=201,
                    end_line=227,
                    expected_symbols=("_argsort_routing", "torch.argsort", "build_inv_map"),
                ),
                HaloSourceAnchor(
                    module_name="halo.kernels.moe_permute",
                    start_line=75,
                    end_line=89,
                    expected_symbols=("build_inv_map", "sync_free_bincount", "torch.argsort"),
                ),
                HaloSourceAnchor(
                    module_name="halo.kernels.histogram",
                    start_line=9,
                    end_line=18,
                    expected_symbols=("sync_free_bincount", "scatter_add_"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_moe_route_sort",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(name="experts", dtype="int64", shape_expr=("N_rows", "K")),
                    TensorArgSpec(name="weights", dtype="float32", shape_expr=("N_rows", "K"), requires_grad=True),
                ),
                outputs=(
                    OutputSpec(name="sorted_token_idx", shape_expr="(experts.numel(),)", dtype_expr="torch.int64"),
                    OutputSpec(name="sorted_weights", shape_expr="(experts.numel(),)", dtype_expr="weights.dtype"),
                    OutputSpec(name="sorted_expert_ids", shape_expr="(experts.numel(),)", dtype_expr="torch.int64"),
                    OutputSpec(name="offs", shape_expr="(8,)", dtype_expr="torch.int32"),
                    OutputSpec(name="inv_map", shape_expr="tuple(experts.shape)", dtype_expr="torch.int64"),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"experts": (32, 4), "weights": (32, 4)},
                        label="n32_k4_e8",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"num_local_experts": 8},
                description="Sync-free MoE stable routing sort producing sorted indices, weights, int32 offs, and inv_map.",
            ),
            reference_code=_REF_HALOTRAIN_MOE_ROUTE_SORT,
            expected_failure_boundary=(
                "Counting-sort Triton pass eliminates two full argsorts and host syncs; "
                "must preserve stable token ordering and empty-expert prefix-sum offsets."
            ),
            bucket="moe_routing_gates",
            transfer_class="in_family_transfer",
            diff_mode="differentiable_fb",
            allow_hybrid_cublas_triton=False,
        ),
        HaloBenchmarkTarget(
            target_id="halotrain_fused_clamped_swiglu",
            title="Packed [gate|up] Clamped SwiGLU (limit=7.0, DeepSeek-V4 / GLM-5 Next)",
            primary=True,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Reads packed [..., 2M] gate|up projections in place without contiguous chunk copies, "
                "upper-clamping gate at limit=7.0 before SiLU and clamping up to [-7.0, 7.0]."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.kernels.fused_glu",
                    start_line=80,
                    end_line=82,
                    expected_symbols=(
                        "clamped_silu_mul_eager",
                        "gate.clamp(max=limit)",
                        "up.clamp(min=-limit, max=limit)",
                    ),
                ),
                HaloSourceAnchor(
                    module_name="halo.kernels.fused_glu",
                    start_line=279,
                    end_line=300,
                    expected_symbols=("_FusedPackedGLU", "_glu_forward", "_glu_backward"),
                ),
                HaloSourceAnchor(
                    module_name="halo.distributed.expert_parallel.families.deepseek_v4",
                    start_line=41,
                    end_line=45,
                    expected_symbols=("_adopt_expert_compute", "resolve_clamped_glu_mul", "self.limit"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_fused_clamped_swiglu",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(name="gate_up", dtype="bfloat16", shape_expr=("N", "2M"), requires_grad=True),
                ),
                outputs=(
                    OutputSpec(
                        name="out",
                        shape_expr="(*gate_up.shape[:-1], gate_up.shape[-1] // 2)",
                        dtype_expr="gate_up.dtype",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"gate_up": (64, 256)},
                        label="n64_2m256",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"limit": 7.0},
                description="Packed [gate|up] clamped SwiGLU (gate <= 7.0, |up| <= 7.0) with single-pass read.",
            ),
            reference_code=_REF_HALOTRAIN_FUSED_CLAMPED_SWIGLU,
            expected_failure_boundary=(
                "Strided in-place Triton kernel eliminates 2 contiguous half-copies in forward and cat in backward; "
                "must clamp gate only from above (max=limit) and up symmetrically ([-limit, limit])."
            ),
            bucket="moe_routing_gates",
            transfer_class="in_family_transfer",
            diff_mode="differentiable_fb",
            allow_hybrid_cublas_triton=False,
        ),
        HaloBenchmarkTarget(
            target_id="halotrain_cohere2_topk_sigmoid_router",
            title="Cohere2 Raw-Logit Biased Top-K + Unnormalized Post-Selection Sigmoid Router",
            primary=False,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Selects top-k experts on detached raw logits + balancing_bias, then gathers unbiased "
                "logits and applies sigmoid without renormalization (norm_topk_prob=False)."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.distributed.expert_parallel.families.cohere2_moe",
                    start_line=57,
                    end_line=68,
                    expected_symbols=(
                        "route_tokens_to_experts",
                        "_gate_weights_at",
                        "torch.sigmoid",
                        "norm_topk_prob",
                    ),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_cohere2_topk_sigmoid_router",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(
                        name="router_logits", dtype="float32", shape_expr=("N_tok", "E"), requires_grad=True
                    ),
                    TensorArgSpec(name="balancing_bias", dtype="float32", shape_expr=("E",)),
                ),
                outputs=(
                    OutputSpec(
                        name="topk_indices",
                        shape_expr="(router_logits.shape[0], 8)",
                        dtype_expr="torch.int64",
                    ),
                    OutputSpec(
                        name="topk_weights",
                        shape_expr="(router_logits.shape[0], 8)",
                        dtype_expr="router_logits.dtype",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"router_logits": (64, 32), "balancing_bias": (32,)},
                        label="n64_e32",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"top_k": 8, "norm_topk_prob": False, "eps": 1e-20},
                description="Fused Cohere2 raw biased top-k router with unnormalized post-selection sigmoid.",
            ),
            reference_code=_REF_HALOTRAIN_COHERE2_TOPK_SIGMOID_ROUTER,
            expected_failure_boundary=(
                "Single-CTA register top-k + gather + sigmoid fuses 4 small launches for E<=256; "
                "must keep balancing_bias detached from weight gradients."
            ),
            bucket="moe_routing_gates",
            transfer_class="in_family_transfer",
            diff_mode="differentiable_fb",
            allow_hybrid_cublas_triton=False,
        ),
        # ---------------- Bucket 2: halotrain_losses (4 ops) ----------------
        HaloBenchmarkTarget(
            target_id="halotrain_distill_unnormalized_kl",
            title="Vocab-Reduced Unnormalized KL (Schulman k3 Mass-Corrected Distillation Loss)",
            primary=True,
            bottleneck_regime="reduction_monoid",
            rationale=(
                "Eager unnormalized_kl_loss materializes multiple fp32 [tokens, vocab] planes for "
                "P log(P/Q) + (Q - P) with -inf vocab-padding floor; online vocab tiling cuts HBM 4-8x."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.trainers.distillation.divergences",
                    start_line=94,
                    end_line=103,
                    expected_symbols=(
                        "unnormalized_kl_loss",
                        "student_probs * log_ratio",
                        "teacher_logprobs.exp() - student_probs",
                    ),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_distill_unnormalized_kl",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(
                        name="student_logits", dtype="bfloat16", shape_expr=("N_tok", "V"), requires_grad=True
                    ),
                    TensorArgSpec(name="teacher_logits", dtype="bfloat16", shape_expr=("N_tok", "V")),
                ),
                outputs=(
                    OutputSpec(
                        name="k3_kl_per_token",
                        shape_expr="(student_logits.shape[0],)",
                        dtype_expr="torch.float32",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"student_logits": (16, 256), "teacher_logits": (16, 256)},
                        label="n16_v256",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"temperature": 1.5},
                description="Online vocab-tiled Schulman k3 mass-corrected KL divergence with -inf floor.",
            ),
            reference_code=_REF_HALOTRAIN_DISTILL_UNNORMALIZED_KL,
            expected_failure_boundary=(
                "Streaming two-pass vocab tiling avoids multi-GiB fp32 [N, V] temporaries; "
                "must preserve non-negative mass correction and -inf padding floor."
            ),
            bucket="losses_divergences_heads",
            transfer_class="in_family_transfer",
            diff_mode="differentiable_fb",
            allow_hybrid_cublas_triton=False,
        ),
        HaloBenchmarkTarget(
            target_id="halotrain_distill_slim_loss",
            title="Dual-Temperature SLIM Distillation Loss (T=1 Gold-Token Gate x T=1.5 Forward KL)",
            primary=True,
            bottleneck_regime="reduction_monoid",
            rationale=(
                "Computes both T=1 gold-token softmax probabilities (for detached 1 - exp(-q[y]/p[y]) gate) "
                "and T=1.5 softened forward KL in two separate full-vocab passes over [tokens, vocab]."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.trainers.distillation.divergences",
                    start_line=117,
                    end_line=124,
                    expected_symbols=("slim_loss", "gold_token_probs", "clamp(min=1e-9)"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_distill_slim_loss",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(
                        name="student_logits", dtype="bfloat16", shape_expr=("N_tok", "V"), requires_grad=True
                    ),
                    TensorArgSpec(name="teacher_logits", dtype="bfloat16", shape_expr=("N_tok", "V")),
                    TensorArgSpec(name="hard_labels", dtype="int64", shape_expr=("N_tok",)),
                ),
                outputs=(
                    OutputSpec(
                        name="slim_per_token",
                        shape_expr="(student_logits.shape[0],)",
                        dtype_expr="torch.float32",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"student_logits": (16, 256), "teacher_logits": (16, 256), "hard_labels": (16,)},
                        label="n16_v256",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"temperature": 1.5, "prob_floor": 1e-9},
                description="Fused dual-temperature SLIM loss combining T=1 gold-token gate and T=1.5 forward KL.",
            ),
            reference_code=_REF_HALOTRAIN_DISTILL_SLIM_LOSS,
            expected_failure_boundary=(
                "Joint online logsumexp at T=1 and T=1.5 halves logit HBM reads; "
                "must clamp ignore labels (-100) safely and detach the T=1 gate weight."
            ),
            bucket="losses_divergences_heads",
            transfer_class="in_family_transfer",
            diff_mode="differentiable_fb",
            allow_hybrid_cublas_triton=False,
        ),
        HaloBenchmarkTarget(
            target_id="halotrain_grpo_score_centering_tis",
            title="GRPO TIS Score-Centered Log-Prob Estimator (head_mask + active + Tail Ratio)",
            primary=False,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Launches 15+ eager elementwise/reduction ops across [N, K] candidate log-probs for "
                "truncated importance sampling (TIS) score centering with detached weights and masks."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.trainers.grpo.objective.score_centering",
                    start_line=34,
                    end_line=55,
                    expected_symbols=("_importance_terms", "tis_clip", "torch.minimum"),
                ),
                HaloSourceAnchor(
                    module_name="halo.trainers.grpo.objective.score_centering",
                    start_line=69,
                    end_line=124,
                    expected_symbols=("centered_logps", "head_mask", "ScoreCenteringMetrics"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_grpo_score_centering_tis",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(name="lp_y", dtype="float32", shape_expr=("N",), requires_grad=True),
                    TensorArgSpec(name="lp_head", dtype="float32", shape_expr=("N", "K"), requires_grad=True),
                    TensorArgSpec(name="q_y", dtype="float32", shape_expr=("N",)),
                    TensorArgSpec(name="q_head", dtype="float32", shape_expr=("N", "K")),
                    TensorArgSpec(name="head_mask", dtype="bool", shape_expr=("N", "K")),
                    TensorArgSpec(name="active", dtype="bool", shape_expr=("N",)),
                ),
                outputs=(
                    OutputSpec(name="centered", shape_expr="tuple(lp_y.shape)", dtype_expr="torch.float32"),
                    OutputSpec(name="correction", shape_expr="tuple(lp_y.shape)", dtype_expr="torch.float32"),
                    OutputSpec(name="weight", shape_expr="tuple(lp_y.shape)", dtype_expr="torch.float32"),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={
                            "lp_y": (32,),
                            "lp_head": (32, 16),
                            "q_y": (32,),
                            "q_head": (32, 16),
                            "head_mask": (32, 16),
                            "active": (32,),
                        },
                        label="n32_k16",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"tis_clip": 2.0, "eps": 1e-6},
                description="Fused GRPO TIS score-centering estimator over masked top-K sampler candidates.",
            ),
            reference_code=_REF_HALOTRAIN_GRPO_SCORE_CENTERING_TIS,
            expected_failure_boundary=(
                "Single-row Triton reduction eliminates all [N, K] intermediate tensors; "
                "must keep importance weights detached and return plain lp_y on inactive/non-finite rows."
            ),
            bucket="losses_divergences_heads",
            transfer_class="structural_ood",
            diff_mode="differentiable_fb",
            allow_hybrid_cublas_triton=False,
        ),
        HaloBenchmarkTarget(
            target_id="halotrain_grpo_offline_k3_loss",
            title="Offline GRPO Negative-Advantage Log-Prob Clamp + Detached-Ceiling k3 KL",
            primary=False,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Fuses negative-advantage log-prob flooring, policy gradient term, and detached-ceiling "
                "k3 KL penalty (KL_LOGRATIO_CLAMP=5.0) into a single pass over [B, S] token log-probs."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.trainers.grpo.objective.offline_loss",
                    start_line=20,
                    end_line=57,
                    expected_symbols=("clamp_negative_advantage_logps", "offline_token_objective", "clamp_ref_logps"),
                ),
                HaloSourceAnchor(
                    module_name="halo.trainers.grpo.objective.logratio",
                    start_line=13,
                    end_line=14,
                    expected_symbols=("KL_LOGRATIO_CLAMP", "5.0"),
                ),
                HaloSourceAnchor(
                    module_name="halo.trainers.grpo.objective.logratio",
                    start_line=84,
                    end_line=88,
                    expected_symbols=("clamp_ref_logps", "torch.minimum"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_grpo_offline_k3_loss",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(name="token_logps", dtype="float32", shape_expr=("B", "S"), requires_grad=True),
                    TensorArgSpec(name="ref_logps", dtype="float32", shape_expr=("B", "S")),
                    TensorArgSpec(name="advantages", dtype="float32", shape_expr=("B",)),
                ),
                outputs=(
                    OutputSpec(
                        name="per_token_loss", shape_expr="tuple(token_logps.shape)", dtype_expr="torch.float32"
                    ),
                    OutputSpec(name="per_token_kl", shape_expr="tuple(token_logps.shape)", dtype_expr="torch.float32"),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"token_logps": (16, 64), "ref_logps": (16, 64), "advantages": (16,)},
                        label="b16_s64",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"min_log_prob": -8.0, "beta": 0.04, "kl_logratio_clamp": 5.0},
                description="Fused offline GRPO token objective with negative-advantage floor and detached-ceiling k3 KL.",
            ),
            reference_code=_REF_HALOTRAIN_GRPO_OFFLINE_K3_LOSS,
            expected_failure_boundary=(
                "Fusing clamp + pg + k3 KL saves 6+ fp32 [B, S] passes; "
                "ceiling must remain detached so clamped tokens retain exact KL gradient."
            ),
            bucket="losses_divergences_heads",
            transfer_class="in_family_transfer",
            diff_mode="differentiable_fb",
            allow_hybrid_cublas_triton=False,
        ),
        # ---------------- Bucket 3: halotrain_mixers (4 ops) ----------------
        HaloBenchmarkTarget(
            target_id="halotrain_qsa_block_scores_select",
            title="Qwen4Exp QSA ReLU Block Scoring + Causal Top-K Selection (_block_scores + _select_tile)",
            primary=True,
            bottleneck_regime="l2_tile_reuse",
            rationale=(
                "Materializes full fp32 [Q, H_idx, B_blocks] query-block dot products before ReLU, "
                "head-sum, causal masking over complete blocks, and top-(k+1) tie detection."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.models.families.qwen4_exp.sparse_attention",
                    start_line=55,
                    end_line=58,
                    expected_symbols=("_block_scores", "torch.relu"),
                ),
                HaloSourceAnchor(
                    module_name="halo.models.families.qwen4_exp.sparse_attention",
                    start_line=74,
                    end_line=88,
                    expected_symbols=("_select_tile", "every_block", "block_topk"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_qsa_block_scores_select",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(name="queries", dtype="bfloat16", shape_expr=("Q", "H", "D")),
                    TensorArgSpec(name="pooled", dtype="bfloat16", shape_expr=("B_blk", "D")),
                    TensorArgSpec(name="complete", dtype="int64", shape_expr=("Q",)),
                ),
                outputs=(
                    OutputSpec(name="selected", shape_expr="(queries.shape[0], 8)", dtype_expr="torch.int64"),
                    OutputSpec(name="tied", shape_expr="(queries.shape[0],)", dtype_expr="torch.bool"),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"queries": (32, 8, 32), "pooled": (24, 32), "complete": (32,)},
                        label="q32_h8_b24",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"block_topk": 8},
                description="Fused QSA ReLU head-summed block scorer and causal top-k block selector with tie flag.",
            ),
            reference_code=_REF_HALOTRAIN_QSA_BLOCK_SCORES_SELECT,
            expected_failure_boundary=(
                "Fusing matmul + ReLU + head-sum eliminates the [Q, H_idx, B_blocks] fp32 buffer; "
                "must handle complete==0 and dense complete<=block_topk rows with -1 padding."
            ),
            bucket="mixers_docs_oracles",
            transfer_class="structural_ood",
            diff_mode="forward_only",
            allow_hybrid_cublas_triton=True,
        ),
        HaloBenchmarkTarget(
            target_id="halotrain_mhc_sinkhorn_knopp",
            title="mHC 20-Iteration Sinkhorn-Knopp Doubly-Stochastic Projection (sinkhorn_knopp)",
            primary=True,
            bottleneck_regime="l2_tile_reuse",
            rationale=(
                "Eager Sinkhorn-Knopp launches 39+ tiny normalization kernels over [B, T, 4, 4] matrices; "
                "keeping the N x N matrix in registers across all 20 iterations eliminates all intermediate HBM traffic."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.kernels.hyper_connection",
                    start_line=226,
                    end_line=258,
                    expected_symbols=("_normalize_step", "_sinkhorn_fwd_kernel"),
                ),
                HaloSourceAnchor(
                    module_name="halo.kernels.hyper_connection",
                    start_line=312,
                    end_line=341,
                    expected_symbols=("_SinkhornKnopp", "sinkhorn_knopp"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_mhc_sinkhorn_knopp",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(name="comb", dtype="float32", shape_expr=("B", "T", "N", "N"), requires_grad=True),
                ),
                outputs=(
                    OutputSpec(name="doubly_stochastic", shape_expr="tuple(comb.shape)", dtype_expr="torch.float32"),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"comb": (2, 32, 4, 4)},
                        label="b2_t32_n4",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"iters": 20, "eps": 1e-6},
                description="Register-resident 20-iteration Sinkhorn-Knopp doubly-stochastic projection.",
            ),
            reference_code=_REF_HALOTRAIN_MHC_SINKHORN_KNOPP,
            expected_failure_boundary=(
                "Register-resident forward + scale-reversing backward avoids 39+ kernel launches; "
                "must start with column norm followed by (iters-1) row+column alternating passes."
            ),
            bucket="mixers_docs_oracles",
            transfer_class="structural_ood",
            diff_mode="differentiable_fb",
            allow_hybrid_cublas_triton=False,
        ),
        HaloBenchmarkTarget(
            target_id="halotrain_qwen4exp_ple_stream_gate",
            title="Qwen4Exp PLE Multi-Stream Signed-Sqrt Dot-Product Gating",
            primary=False,
            bottleneck_regime="reduction_monoid",
            rationale=(
                "Computes per-stream scaled dot product between key_normed and query_normed, "
                "applies signed-sqrt with eps=1e-6 clamp, and gates broadcast value streams in fp32."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.models.families.qwen4_exp.documents",
                    start_line=114,
                    end_line=133,
                    expected_symbols=("document_ple_forward", "key_normed", "query_normed", "gated_value"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_qwen4exp_ple_stream_gate",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(
                        name="key_normed", dtype="bfloat16", shape_expr=("B", "T", "S", "H"), requires_grad=True
                    ),
                    TensorArgSpec(
                        name="query_normed", dtype="bfloat16", shape_expr=("B", "T", "S", "H"), requires_grad=True
                    ),
                    TensorArgSpec(name="value", dtype="bfloat16", shape_expr=("B", "T", "H"), requires_grad=True),
                ),
                outputs=(
                    OutputSpec(
                        name="gated_value",
                        shape_expr="(*value.shape[:-1], key_normed.shape[-2] * value.shape[-1])",
                        dtype_expr="value.dtype",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={
                            "key_normed": (2, 32, 4, 64),
                            "query_normed": (2, 32, 4, 64),
                            "value": (2, 32, 64),
                        },
                        label="b2_t32_s4_h64",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"hc_count": 4, "eps": 1e-6},
                description="Fused PLE multi-stream signed-sqrt dot-product gating and flatten.",
            ),
            reference_code=_REF_HALOTRAIN_QWEN4EXP_PLE_STREAM_GATE,
            expected_failure_boundary=(
                "Single-pass reduction + broadcast gating eliminates intermediate [B, T, S, H] fp32 copies; "
                "must clamp abs(gate) at eps=1e-6 before sqrt to keep zero-dot gradients finite."
            ),
            bucket="mixers_docs_oracles",
            transfer_class="in_family_transfer",
            diff_mode="differentiable_fb",
            allow_hybrid_cublas_triton=False,
        ),
        HaloBenchmarkTarget(
            target_id="halotrain_qwen4exp_gated_residual_mix",
            title="Qwen4Exp Gated Residual Mix (Low-Rank SiLU + F.linear + Sigmoid Stream Collapse)",
            primary=False,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Projects low-rank SiLU(down / streams) through w_up, applies sigmoid gating against "
                "normed multi-stream states, and collapses across streams via mean(-2)."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.kernels.gated_residual",
                    start_line=147,
                    end_line=200,
                    expected_symbols=("_GateMix", "gate_mix", "F.silu"),
                ),
                HaloSourceAnchor(
                    module_name="halo.models.families.qwen4_exp.gated_residual",
                    start_line=105,
                    end_line=114,
                    expected_symbols=("grouped_rms_norm", "gate_mix", "input_mix_weight_up"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_qwen4exp_gated_residual_mix",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(name="normed", dtype="bfloat16", shape_expr=("N_rows", "SH"), requires_grad=True),
                    TensorArgSpec(name="down", dtype="bfloat16", shape_expr=("N_rows", "R"), requires_grad=True),
                    TensorArgSpec(name="w_up", dtype="bfloat16", shape_expr=("SH", "R"), requires_grad=True),
                ),
                outputs=(
                    OutputSpec(
                        name="mixed",
                        shape_expr="(normed.shape[0], w_up.shape[0] // 4)",
                        dtype_expr="normed.dtype",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"normed": (32, 256), "down": (32, 16), "w_up": (256, 16)},
                        label="n32_s4_h64_r16",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"streams": 4},
                description="Fused Qwen4Exp low-rank SiLU + F.linear + sigmoid multi-stream residual collapse.",
            ),
            reference_code=_REF_HALOTRAIN_QWEN4EXP_GATED_RESIDUAL_MIX,
            expected_failure_boundary=(
                "Keeping F.linear on cuBLAS while fusing sigmoid*normed+stream-mean removes [N, S*H] intermediates; "
                "recomputing up in backward cuts activation memory."
            ),
            bucket="mixers_docs_oracles",
            transfer_class="in_family_transfer",
            diff_mode="differentiable_fb",
            allow_hybrid_cublas_triton=True,
        ),
        # ---------------- Bucket 4: halotrain_lowp (4 ops) ----------------
        HaloBenchmarkTarget(
            target_id="halotrain_lowp_block_fp8_quant",
            title="128x128 Block-FP8 Weight Quantizer with Pow2-Ceil Scale (quantize_block_fp8)",
            primary=True,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Pads [..., N, K] weights to 128x128 blocks, finds block amax with 1e-12 floor, "
                "computes exact pow2-ceil scale via frexp/ldexp, and quantizes to float8_e4m3fn."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.kernels.lowp.block_fp8",
                    start_line=10,
                    end_line=34,
                    expected_symbols=("BLOCK", "_pow2_ceil", "quantize_block_fp8"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_lowp_block_fp8_quant",
                namespace="halo_kf_train",
                tensor_args=(TensorArgSpec(name="weight", dtype="bfloat16", shape_expr=("N", "K")),),
                outputs=(
                    OutputSpec(name="q_fp8_bits", shape_expr="tuple(weight.shape)", dtype_expr="torch.uint8"),
                    OutputSpec(
                        name="scale_inv",
                        shape_expr="(*weight.shape[:-2], (weight.shape[-2] + 127) // 128, (weight.shape[-1] + 127) // 128)",
                        dtype_expr="torch.float32",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"weight": (160, 192)},
                        label="n160_k192",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"block_size": 128},
                description="128x128 block-FP8 quantization with exact pow2-ceil scales and raw e4m3fn bit output.",
            ),
            reference_code=_REF_HALOTRAIN_LOWP_BLOCK_FP8_QUANT,
            expected_failure_boundary=(
                "2D 128x128 tiled Triton kernel avoids padded fp32 copy and 4 full-matrix passes; "
                "must match exact frexp/ldexp pow2-ceil on exact power-of-two ratios and all-zero blocks."
            ),
            bucket=lowp_bucket,
            transfer_class="structural_ood",
            diff_mode="forward_only",
            allow_hybrid_cublas_triton=False,
        ),
        HaloBenchmarkTarget(
            target_id="halotrain_lowp_mxfp8_fake_quant",
            title="OCP MXFP8 1x32 E8M0 Quantize-Dequantize Round-Trip (_mxfp8_core)",
            primary=True,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Blocks activations/weights into 1x32 lanes, computes E8M0 pow2 exponent scales with "
                "subnormal-safe scale-down, rounds through float8_e4m3fn, and dequantizes back to bf16."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.kernels.lowp.quantization",
                    start_line=171,
                    end_line=176,
                    expected_symbols=("_e8m0_scale", "E8M0_BIAS", "E8M0_NAN"),
                ),
                HaloSourceAnchor(
                    module_name="halo.kernels.lowp.quantization",
                    start_line=183,
                    end_line=202,
                    expected_symbols=("_e8m0_scale_down", "_mxfp8_core", "torch.float8_e4m3fn"),
                ),
                HaloSourceAnchor(
                    module_name="halo.kernels.lowp.quantization",
                    start_line=257,
                    end_line=265,
                    expected_symbols=("quantize_mxfp8", "_mxfp8_core", "BlockScaledTensor"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_lowp_mxfp8_fake_quant",
                namespace="halo_kf_train",
                tensor_args=(TensorArgSpec(name="x", dtype="bfloat16", shape_expr=("M", "K")),),
                outputs=(OutputSpec(name="out", shape_expr="tuple(x.shape)", dtype_expr="x.dtype"),),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"x": (32, 128)},
                        label="m32_k128",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"block_size": 32},
                description="Single-pass OCP MXFP8 1x32 E8M0 quantize-dequantize fake quantization.",
            ),
            reference_code=_REF_HALOTRAIN_LOWP_MXFP8_FAKE_QUANT,
            expected_failure_boundary=(
                "Single-pass 1x32 Triton kernel eliminates 6+ eager intermediates; "
                "must use exp2(-scale_exp) multiply rather than divide to stay FTZ-safe on all-zero blocks."
            ),
            bucket=lowp_bucket,
            transfer_class="structural_ood",
            diff_mode="forward_only",
            allow_hybrid_cublas_triton=False,
        ),
        HaloBenchmarkTarget(
            target_id="halotrain_lowp_nvfp4_fake_quant",
            title="NVFP4 Two-Level Global + 1x16 E4M3 + E2M1 RNE Fake-Quant Round-Trip (_nvfp4_core)",
            primary=False,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Computes per-tensor pow2 global scale, per-1x16 block float8_e4m3fn scale, and exact "
                "IEEE round-to-nearest-even (RNE) E2M1 quantization and dequantization."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.kernels.lowp.quantization",
                    start_line=205,
                    end_line=246,
                    expected_symbols=("_e2m1_round", "_e2m1_codes", "nvfp4_global_scale", "_nvfp4_core"),
                ),
                HaloSourceAnchor(
                    module_name="halo.kernels.lowp.quantization",
                    start_line=290,
                    end_line=291,
                    expected_symbols=("quantize_nvfp4", "_nvfp4_core"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_lowp_nvfp4_fake_quant",
                namespace="halo_kf_train",
                tensor_args=(TensorArgSpec(name="x", dtype="bfloat16", shape_expr=("M", "K")),),
                outputs=(OutputSpec(name="out", shape_expr="tuple(x.shape)", dtype_expr="x.dtype"),),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"x": (32, 64)},
                        label="m32_k64",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"block_size": 16},
                description="Two-level NVFP4 (global + 1x16 E4M3 + E2M1 RNE) fake-quant round-trip.",
            ),
            reference_code=_REF_HALOTRAIN_LOWP_NVFP4_FAKE_QUANT,
            expected_failure_boundary=(
                "Fused 1x16 Triton kernel avoids bucketize+isin allocations; "
                "must resolve exact E2M1 odd-mantissa midpoints (0.75, 1.75, 3.5) round-to-even."
            ),
            bucket=lowp_bucket,
            transfer_class="structural_ood",
            diff_mode="forward_only",
            allow_hybrid_cublas_triton=False,
        ),
        HaloBenchmarkTarget(
            target_id="halotrain_lowp_mxfp4_dequant",
            title="Packed 4-Bit MXFP4 Nibble Unpack + E8M0 Dequantization (dequantize)",
            primary=False,
            bottleneck_regime="memory_bound_fusion",
            rationale=(
                "Unpacks two signed 4-bit E2M1 nibbles per uint8 byte, maps magnitudes via 8-entry LUT, "
                "and multiplies each 32-element block by its decoded E8M0 uint8 exponent into bf16."
            ),
            source_anchors=(
                HaloSourceAnchor(
                    module_name="halo.kernels.lowp.quantization",
                    start_line=179,
                    end_line=180,
                    expected_symbols=("_e8m0_to_float", "E8M0_BIAS", "E8M0_NAN"),
                ),
                HaloSourceAnchor(
                    module_name="halo.kernels.lowp.quantization",
                    start_line=294,
                    end_line=311,
                    expected_symbols=("dequantize", "_E2M1_LEVELS", "_e8m0_to_float"),
                ),
            ),
            operator_spec=OperatorSpec(
                op_name="halotrain_lowp_mxfp4_dequant",
                namespace="halo_kf_train",
                tensor_args=(
                    TensorArgSpec(name="packed", dtype="torch.uint8", shape_expr=("M", "K_half")),
                    TensorArgSpec(name="scales", dtype="torch.uint8", shape_expr=("M", "K_blocks")),
                ),
                outputs=(
                    OutputSpec(
                        name="out",
                        shape_expr="(*packed.shape[:-1], packed.shape[-1] * 2)",
                        dtype_expr="torch.bfloat16",
                    ),
                ),
                warmup_buckets=(
                    WarmupShapeBucket(
                        shapes={"packed": (32, 64), "scales": (32, 4)},
                        label="m32_k128",
                    ),
                ),
                batch_invariance=True,
                model_init_kwargs={"block_size": 32},
                description="Fused packed uint8 MXFP4 nibble unpack and E8M0 block dequantization to bf16.",
            ),
            reference_code=_REF_HALOTRAIN_LOWP_MXFP4_DEQUANT,
            expected_failure_boundary=(
                "Register-LUT Triton unpack eliminates int64 index expansion and fp32 intermediate buffers; "
                "must preserve exact sign bit on -0.0 and NaN propagation for E8M0 code 0xFF."
            ),
            bucket=lowp_bucket,
            transfer_class="structural_ood",
            diff_mode="forward_only",
            allow_hybrid_cublas_triton=False,
        ),
    )
    return {t.target_id: t for t in targets}


# ---------------------------------------------------------------------------
# Git-Pinned Source Anchor & CPU Reference Verifier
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


def verify_halotrain_targets(
    repo_root: str | Path,
    *,
    git_ref: str = HALOTRAIN_BASE_COMMIT,
    run_cpu_reference: bool = True,
    use_micro_inputs: bool = True,
    target_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify every HaloTrain target's git anchors at `git_ref`, OperatorSpec, and CPU reference execution."""
    root = Path(repo_root)
    all_targets = build_halotrain_targets()
    selected = all_targets if target_ids is None else {tid: all_targets[tid] for tid in target_ids}

    git_cache: dict[tuple[str, str], str | None] = {}
    report: dict[str, Any] = {
        "dataset_split": HALOTRAIN_DATASET_SPLIT,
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
            eff_ref = git_ref or anchor.base_commit
            content = _read_git_blob(root, eff_ref, anchor.git_relpath(), git_cache)
            if content is None:
                target_ok = False
                anchor_results.append(
                    {
                        **anchor.to_dict(),
                        "verification_mode": "git_show",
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
                    "verification_mode": "git_show",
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
                if "get_inputs" not in ns or "get_micro_inputs" not in ns or "get_init_inputs" not in ns:
                    raise ValueError(
                        "Reference code must define get_init_inputs(), get_inputs(), and get_micro_inputs()"
                    )
                init_vals = ns["get_init_inputs"]()
                spec_init_vals = list(target.operator_spec.model_init_kwargs.values())
                if len(init_vals) != len(spec_init_vals) or any(
                    a != b for a, b in zip(init_vals, spec_init_vals, strict=True)
                ):
                    raise ValueError(
                        f"model_init_kwargs values {spec_init_vals!r} do not match get_init_inputs() {init_vals!r}"
                    )
                mod = ns["Model"](*init_vals).eval()
                inps = ns["get_micro_inputs"]() if use_micro_inputs else ns["get_inputs"]()
                with torch.no_grad():
                    out = mod(*inps)
                outs = list(out) if isinstance(out, tuple) else [out]
                cpu_ok = len(outs) == len(target.operator_spec.outputs) and all(
                    isinstance(t, torch.Tensor)
                    and (not t.is_floating_point() or bool(torch.isfinite(t.float()).all().item()))
                    for t in outs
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
# 0%-Overlap Disjointness Verifier Against Locked HaloBench
# ---------------------------------------------------------------------------


def _anchors_overlap(a: HaloSourceAnchor, b: HaloSourceAnchor) -> bool:
    if a.module_name != b.module_name:
        return False
    return not (a.end_line < b.start_line or b.end_line < a.start_line)


def verify_halotrain_disjoint_from_halobench() -> dict[str, Any]:
    """Verify 0% overlap between all 16 HaloTrain ops and all 16 locked HaloBench ops.

    Checks:
      1. 0 shared target IDs (including HaloBench canonical IDs and legacy aliases)
      2. 0 overlapping (module_name, line_range) source anchors
      3. 0 shared normalized reference AST hashes (full module AND Model.forward)
      4. 0 shared raw / stripped reference code SHA-256 digests
      5. 0 occurrences of any distinctive HaloBench symbol in HaloTrain code/title/rationale/description
    """
    train_targets = build_halotrain_targets()
    bench_targets = build_halo_unfused_targets()

    bench_id_universe = (
        set(HALOBENCH_ALL_TARGET_IDS)
        | set(bench_targets)
        | set(LEGACY_TARGET_ID_ALIASES)
        | set(LEGACY_TARGET_ID_ALIASES.values())
    )
    shared_target_ids = sorted(set(train_targets) & bench_id_universe)

    overlapping_anchors: list[dict[str, Any]] = []
    for train_tid, train_t in train_targets.items():
        for bench_tid, bench_t in bench_targets.items():
            for ta in train_t.source_anchors:
                for ba in bench_t.source_anchors:
                    if _anchors_overlap(ta, ba):
                        overlapping_anchors.append(
                            {
                                "halotrain_id": train_tid,
                                "halobench_id": bench_tid,
                                "module_name": ta.module_name,
                                "halotrain_lines": [ta.start_line, ta.end_line],
                                "halobench_lines": [ba.start_line, ba.end_line],
                            }
                        )

    bench_sha_map: dict[str, str] = {}
    bench_mod_ast_map: dict[str, str] = {}
    bench_fwd_ast_map: dict[str, str] = {}
    for bench_tid, bench_t in bench_targets.items():
        bench_sha_map[hashlib.sha256(bench_t.reference_code.encode("utf-8")).hexdigest()] = bench_tid
        bench_sha_map[hashlib.sha256(bench_t.reference_code.strip().encode("utf-8")).hexdigest()] = bench_tid
        bench_mod_ast_map[normalized_code_ast_hash(bench_t.reference_code)] = bench_tid
        fwd_h = _extract_forward_ast_hash(bench_t.reference_code)
        if fwd_h is not None:
            bench_fwd_ast_map[fwd_h] = bench_tid

    shared_raw_sha256: list[dict[str, Any]] = []
    shared_ast_hashes: list[dict[str, Any]] = []
    halobench_symbol_leaks: list[dict[str, Any]] = []

    symbol_to_bench_tid: dict[str, str] = {}
    for bench_tid, syms in _DISTINCTIVE_HALOBENCH_SYMBOLS.items():
        for sym in syms:
            symbol_to_bench_tid[sym] = bench_tid

    for train_tid, train_t in train_targets.items():
        raw_sha = hashlib.sha256(train_t.reference_code.encode("utf-8")).hexdigest()
        strip_sha = hashlib.sha256(train_t.reference_code.strip().encode("utf-8")).hexdigest()
        for digest in {raw_sha, strip_sha}:
            if digest in bench_sha_map:
                shared_raw_sha256.append(
                    {
                        "halotrain_id": train_tid,
                        "halobench_id": bench_sha_map[digest],
                        "sha256": digest,
                    }
                )

        mod_ast = normalized_code_ast_hash(train_t.reference_code)
        if mod_ast in bench_mod_ast_map:
            shared_ast_hashes.append(
                {
                    "kind": "module_ast",
                    "halotrain_id": train_tid,
                    "halobench_id": bench_mod_ast_map[mod_ast],
                    "ast_hash": mod_ast,
                }
            )
        fwd_ast = _extract_forward_ast_hash(train_t.reference_code)
        if fwd_ast is not None and fwd_ast in bench_fwd_ast_map:
            shared_ast_hashes.append(
                {
                    "kind": "forward_ast",
                    "halotrain_id": train_tid,
                    "halobench_id": bench_fwd_ast_map[fwd_ast],
                    "ast_hash": fwd_ast,
                }
            )

        inspected_fields = {
            "reference_code": train_t.reference_code,
            "title": train_t.title,
            "rationale": train_t.rationale,
            "expected_failure_boundary": train_t.expected_failure_boundary,
            "operator_description": train_t.operator_spec.description,
        }
        for field_name, text in inspected_fields.items():
            for sym, bench_tid in symbol_to_bench_tid.items():
                if sym in text:
                    halobench_symbol_leaks.append(
                        {
                            "halotrain_id": train_tid,
                            "halobench_id": bench_tid,
                            "field": field_name,
                            "symbol": sym,
                        }
                    )

    violation_count = (
        len(shared_target_ids)
        + len(overlapping_anchors)
        + len(shared_raw_sha256)
        + len(shared_ast_hashes)
        + len(halobench_symbol_leaks)
    )
    return {
        "disjoint": violation_count == 0,
        "num_halotrain_targets": len(train_targets),
        "num_halobench_targets": len(bench_targets),
        "shared_target_ids": shared_target_ids,
        "overlapping_anchors": overlapping_anchors,
        "shared_raw_sha256": shared_raw_sha256,
        "shared_ast_hashes": shared_ast_hashes,
        "halobench_symbol_leaks": halobench_symbol_leaks,
        "violation_count": violation_count,
    }
