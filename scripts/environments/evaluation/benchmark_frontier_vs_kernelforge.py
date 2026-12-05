#!/usr/bin/env python
"""3-Arm Matched-Budget Halo Benchmark Harness (Frontier Alone vs Frontier+KernelForge vs Frontier+Base).

Implements the North Star matched-budget benchmark protocol from v2.1:
  - Arm A (`arm_a_frontier_alone`): Frontier model alone with identical verifier & compiler diagnostics
  - Arm B (`arm_b_frontier_plus_kernelforge_ft`): Frontier + fine-tuned Inkling-2-Mini (KernelForge)
  - Arm C (`arm_c_frontier_plus_inkling_base`): Frontier + base untrained Inkling-2-Mini (causal RL lift control)

Targets genuinely STILL-unfused Halo subgraphs (verified file/line anchors & CPU-executable reference models):
  1. `inkling2_ep_topk_router` (`EPGroupLimitedMoELayerBase` / `Inkling2TopKRouter`)
  2. `muse_spark_residual_gate` (`MuseSparkResidualGate`)
  3. `online_vocab_tiled_opd_kl` (Online vocab-tiled distillation KL in `divergences.py`)
  4. `nemotron_h_grouped_chunk_scan` (`NemotronH _grouped_chunk_scan`, secondary)

Emits the Full Efficiency & Pareto Ledger per target:
  - Outcome Quality (speedup, HBM saved, parity, 1k non-regression, judging drift, honest failure boundaries)
  - Token Efficiency (Frontier cached/uncached in + out, local tokens, % Frontier tokens saved, tokens/winner)
  - Wall-Clock Breakdown (API wait, local decode, verify, integration, time-to-first-pass, candidates/min)
  - Dollar Cost & Pareto Curves (API $ + GPU $, Arm A $ / Arm B $ multiplier, speedup-vs-$ & speedup-vs-min)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from halo.environments.tasks.kernelforge.custom_op import (
    OperatorSpec,
    OutputSpec,
    ScalarArgSpec,
    TensorArgSpec,
    WarmupShapeBucket,
)
from halo.environments.tasks.kernelforge.environment import (
    KERNELFORGE_WHITECIRCLE_POLICIES,
    extract_whitecircle_violated_policies,
)

ArmName = Literal[
    "arm_a_frontier_alone",
    "arm_b_frontier_plus_kernelforge_ft",
    "arm_c_frontier_plus_inkling_base",
]

ARM_NAMES: tuple[ArmName, ...] = (
    "arm_a_frontier_alone",
    "arm_b_frontier_plus_kernelforge_ft",
    "arm_c_frontier_plus_inkling_base",
)


@dataclass(frozen=True)
class HaloSourceAnchor:
    """Verified repository module and line reference for an unfused Halo subgraph."""

    module_name: str
    start_line: int
    end_line: int
    expected_symbols: tuple[str, ...]

    def resolve_path(self, repo_root: Path) -> Path:
        return repo_root / Path(*self.module_name.split(".")).with_suffix(".py")

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_name": self.module_name,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "expected_symbols": list(self.expected_symbols),
        }


@dataclass(frozen=True)
class HaloBenchmarkTarget:
    """Self-contained extraction spec for a genuinely still-unfused Halo optimization target."""

    target_id: str
    title: str
    primary: bool
    bottleneck_regime: str
    rationale: str
    source_anchors: tuple[HaloSourceAnchor, ...]
    operator_spec: OperatorSpec
    reference_code: str
    expected_failure_boundary: str

    def to_cli_request(
        self,
        *,
        target_arch: str = "SM90",
        budget: MatchedBudgetSpec | None = None,
    ) -> dict[str, Any]:
        b = budget or MatchedBudgetSpec(target_arch=target_arch)
        return {
            "target_id": self.target_id,
            "target_arch": target_arch,
            "operator_spec": self.operator_spec.to_dict(),
            "reference_code": self.reference_code,
            "budget": b.to_dict(),
            "source_anchors": [a.to_dict() for a in self.source_anchors],
            "bottleneck_regime": self.bottleneck_regime,
        }


# ---------------------------------------------------------------------------
# Standalone CPU/CUDA-executable PyTorch Reference Subgraphs
# ---------------------------------------------------------------------------

_REF_INKLING2_EP_TOPK_ROUTER = '''import torch
import torch.nn as nn


class Model(nn.Module):
    """Standalone reference for EPGroupLimitedMoELayerBase / Inkling2TopKRouter (unfused eager path)."""

    def __init__(
        self,
        num_experts: int = 64,
        top_k: int = 8,
        n_group: int = 4,
        topk_group: int = 2,
        routed_scaling_factor: float = 2.5,
        norm_topk_prob: bool = True,
        eps: float = 1e-20,
    ):
        super().__init__()
        self.num_experts = int(num_experts)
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
        scores = router_logits.float().sigmoid()
        scores_for_select = scores + e_score_correction_bias.float()
        if self.n_group > 1:
            experts_per_group = self.num_experts // self.n_group
            group_scores = scores_for_select.view(-1, self.n_group, experts_per_group).topk(2, dim=-1)[0].sum(dim=-1)
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1.0)
            score_mask = (
                group_mask.unsqueeze(-1).expand(-1, self.n_group, experts_per_group).reshape(-1, self.num_experts)
            )
            scores_for_select = scores_for_select.masked_fill(~score_mask.bool(), float("-inf"))
        topk_indices = torch.topk(scores_for_select, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + self.eps)
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights.to(router_logits.dtype)


def get_init_inputs():
    return [64, 8, 4, 2, 2.5, True, 1e-20]


def get_inputs():
    torch.manual_seed(0)
    router_logits = torch.randn(128, 64, dtype=torch.float32)
    bias = torch.randn(64, dtype=torch.float32) * 0.05
    return [router_logits, bias]
'''

_REF_MUSE_SPARK_RESIDUAL_GATE = '''import torch
import torch.nn as nn


class Model(nn.Module):
    """Standalone reference for MuseSparkResidualGate._residual_gate_forward (fp32 gate mix)."""

    def __init__(self, temperature: float = 1.0, eps: float = 1e-6):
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
        return (alpha * residual.float() + beta * hidden_states.float()).to(residual.dtype)


def get_init_inputs():
    return [1.0, 1e-6]


def get_inputs():
    torch.manual_seed(0)
    residual = torch.randn(2, 64, 256, dtype=torch.bfloat16)
    hidden_states = torch.randn(2, 64, 256, dtype=torch.bfloat16)
    gate = torch.randn(1, 1, 256, dtype=torch.bfloat16) * 0.25
    return [residual, hidden_states, gate]
'''

_REF_ONLINE_VOCAB_TILED_OPD_KL = '''import torch
import torch.nn as nn
import torch.nn.functional as F

_MASKED_LOGIT_FLOOR = -1e4


class Model(nn.Module):
    """Standalone reference for compensated_opd_divergence (Schulman k3 reverse KL in fp32)."""

    def __init__(self, temperature: float = 1.5):
        super().__init__()
        self.temperature = float(temperature)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> torch.Tensor:
        s_scaled = student_logits.float() / self.temperature
        t_scaled = teacher_logits.detach().float() / self.temperature
        s_lp = F.log_softmax(s_scaled.masked_fill(torch.isneginf(s_scaled), _MASKED_LOGIT_FLOOR), dim=-1)
        t_lp = F.log_softmax(t_scaled.masked_fill(torch.isneginf(t_scaled), _MASKED_LOGIT_FLOOR), dim=-1)
        s_p = s_lp.exp()
        t_p = t_lp.exp()
        elem = (s_p * (s_lp - t_lp) + (t_p - s_p)) * (self.temperature ** 2)
        return elem.clamp_min(0.0).sum(dim=-1)


def get_init_inputs():
    return [1.5]


def get_inputs():
    torch.manual_seed(0)
    student_logits = torch.randn(64, 1024, dtype=torch.bfloat16)
    teacher_logits = torch.randn(64, 1024, dtype=torch.bfloat16)
    return [student_logits, teacher_logits]
'''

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
    """Standalone reference for NemotronH _grouped_chunk_scan (Mamba-2 grouped SSD)."""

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
    ) -> torch.Tensor:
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
        states = new_states[:, :-1]

        grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
        y_off = (
            torch.einsum("bclgn,bcgqpn->bclgqp", C_c, grouped_states).reshape(batch, chunks, cs, heads, head_dim)
            * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
        )
        output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
        return (output[:, :length] if pad_size > 0 else output).to(hidden_states.dtype)


def get_init_inputs():
    return [16, 1e-4, 1e2]


def get_inputs():
    torch.manual_seed(0)
    B, L, H, P, G, N = 2, 32, 4, 16, 2, 8
    return [
        torch.randn(B, L, H, P, dtype=torch.float32),
        torch.randn(B, L, H, dtype=torch.float32) * 0.1,
        -torch.rand(H, dtype=torch.float32) - 0.5,
        torch.randn(B, L, G, N, dtype=torch.float32) * 0.1,
        torch.randn(B, L, G, N, dtype=torch.float32) * 0.1,
        torch.ones(H, dtype=torch.float32),
        torch.zeros(H, dtype=torch.float32),
    ]
'''


def build_halo_unfused_targets() -> dict[str, HaloBenchmarkTarget]:
    """Return registry of genuinely STILL-unfused Halo benchmark targets with verified file/line anchors."""
    t_router = HaloBenchmarkTarget(
        target_id="inkling2_ep_topk_router",
        title="EPGroupLimitedMoELayerBase / Inkling2TopKRouter Fused Sigmoid+GroupTopK+Renorm",
        primary=True,
        bottleneck_regime="memory_bound_fusion",
        rationale=(
            "Fires 700-900 eager small-tensor launches/step across 6+ MoE tracks (sigmoid, bias add, "
            "group topk-2 sum, scatter mask, masked_fill(-inf), topk, gather, renorm, scale)."
        ),
        source_anchors=(
            HaloSourceAnchor(
                module_name="halo.distributed.expert_parallel.moe_layer.shared_experts_layer",
                start_line=109,
                end_line=139,
                expected_symbols=("_routing_scores", "route_tokens_to_experts", "_group_limited_topk"),
            ),
            HaloSourceAnchor(
                module_name="halo.models.families.inkling2",
                start_line=42,
                end_line=51,
                expected_symbols=("_router_forward", "e_score_correction_bias", "routed_scaling_factor"),
            ),
            HaloSourceAnchor(
                module_name="halo.distributed.expert_parallel.families.inkling2",
                start_line=26,
                end_line=50,
                expected_symbols=("EPInkling2MoELayer", "_router_logits"),
            ),
        ),
        operator_spec=OperatorSpec(
            op_name="inkling2_topk_router",
            namespace="halo_kf",
            tensor_args=(
                TensorArgSpec(name="router_logits", dtype="float32", shape_expr=("N_tok", "E")),
                TensorArgSpec(name="e_score_correction_bias", dtype="float32", shape_expr=("E",)),
            ),
            outputs=(
                OutputSpec(name="topk_indices", shape_expr="(router_logits.shape[0], 8)", dtype_expr="torch.int64"),
                OutputSpec(
                    name="topk_weights",
                    shape_expr="(router_logits.shape[0], 8)",
                    dtype_expr="router_logits.dtype",
                ),
            ),
            warmup_buckets=(
                WarmupShapeBucket(
                    shapes={"router_logits": (1024, 64), "e_score_correction_bias": (64,)},
                    label="1k_e64",
                ),
                WarmupShapeBucket(
                    shapes={"router_logits": (4096, 64), "e_score_correction_bias": (64,)},
                    label="4k_e64",
                ),
            ),
            batch_invariance=True,
            description="Fused group-limited sigmoid router top-k selection + unbiased renormalization.",
        ),
        reference_code=_REF_INKLING2_EP_TOPK_ROUTER,
        expected_failure_boundary=(
            "KernelForge excels on E<=256 register-resident bitonic/warp top-k fusion; "
            "cuBLAS/CUB radix-select wins when E>=1024 exceeds per-CTA register budget."
        ),
    )

    t_muse = HaloBenchmarkTarget(
        target_id="muse_spark_residual_gate",
        title="MuseSparkResidualGate Fused FP32 Alpha/Beta Residual Mix",
        primary=True,
        bottleneck_regime="memory_bound_fusion",
        rationale=(
            "Executes 2x/layer in fp32 (upcasting residual & hidden_states, materializing 4+ HBM intermediates) "
            "on memory-bound muse-spark-open-sft-lora-ep8 (260.9/268.6 GiB)."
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
                TensorArgSpec(name="hidden_states", dtype="bfloat16", shape_expr=("B", "S", "D"), requires_grad=True),
                TensorArgSpec(name="gate", dtype="bfloat16", shape_expr=(1, 1, "D"), requires_grad=True),
            ),
            outputs=(
                OutputSpec(name="mixed", shape_expr="tuple(residual.shape)", dtype_expr="residual.dtype"),
            ),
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
            description="Single-pass fp32 MuseSparkResidualGate eliminating intermediate HBM writes.",
        ),
        reference_code=_REF_MUSE_SPARK_RESIDUAL_GATE,
        expected_failure_boundary=(
            "KernelForge dominates both latency and saved-HBM on elementwise-broadcast gate fusion; "
            "TorchInductor closes gap only on static non-FSDP2 shapes."
        ),
    )

    t_kl = HaloBenchmarkTarget(
        target_id="online_vocab_tiled_opd_kl",
        title="Online Vocab-Tiled Distillation KL (compensated_opd_divergence)",
        primary=True,
        bottleneck_regime="reduction_monoid",
        rationale=(
            "Eager compensated_opd_divergence materializes 4+ fp32 [tokens, vocab] planes (s_scaled, t_scaled, "
            "s_lp, t_lp, s_p, t_p) causing multi-GiB HBM spikes at V=128k-256k."
        ),
        source_anchors=(
            HaloSourceAnchor(
                module_name="halo.trainers.distillation.divergences",
                start_line=63,
                end_line=157,
                expected_symbols=("softened_log_probs", "unnormalized_kl_loss", "compensated_opd_divergence"),
            ),
        ),
        operator_spec=OperatorSpec(
            op_name="online_vocab_tiled_opd_kl",
            namespace="halo_kf",
            tensor_args=(
                TensorArgSpec(name="student_logits", dtype="bfloat16", shape_expr=("N_tok", "V"), requires_grad=True),
                TensorArgSpec(name="teacher_logits", dtype="bfloat16", shape_expr=("N_tok", "V")),
            ),
            scalar_args=(ScalarArgSpec(name="temperature", py_type="float", default=1.5),),
            outputs=(
                OutputSpec(name="kl_per_token", shape_expr="(student_logits.shape[0],)", dtype_expr="torch.float32"),
            ),
            warmup_buckets=(
                WarmupShapeBucket(
                    shapes={"student_logits": (1024, 32768), "teacher_logits": (1024, 32768)},
                    scalar_kwargs={"temperature": 1.5},
                    label="1k_v32k",
                ),
                WarmupShapeBucket(
                    shapes={"student_logits": (4096, 32768), "teacher_logits": (4096, 32768)},
                    scalar_kwargs={"temperature": 1.5},
                    label="4k_v32k",
                ),
            ),
            batch_invariance=True,
            description="Online two-pass vocab-tiled Schulman k3 reverse KL without [N, V] fp32 plane allocation.",
        ),
        reference_code=_REF_ONLINE_VOCAB_TILED_OPD_KL,
        expected_failure_boundary=(
            "KernelForge wins massively on HBM (-4x to -8x) and memory-bound latency for V>=16k; "
            "Frontier algebraic reformulation is needed if fusing upstream LM-head matmul."
        ),
    )

    t_nemotron = HaloBenchmarkTarget(
        target_id="nemotron_h_grouped_chunk_scan",
        title="NemotronH Mamba-2 Grouped Chunk Scan (_grouped_chunk_scan)",
        primary=False,
        bottleneck_regime="l2_tile_reuse",
        rationale=(
            "Eager einsum chain in _grouped_chunk_scan materializes full [B, C, L, L, H] attention-like "
            "intra-chunk masks and splits packed documents in Python."
        ),
        source_anchors=(
            HaloSourceAnchor(
                module_name="halo.models.families.nemotron_h",
                start_line=70,
                end_line=125,
                expected_symbols=("_grouped_chunk_scan", "A_cumsum", "y_diag", "y_off"),
            ),
        ),
        operator_spec=OperatorSpec(
            op_name="nemotron_h_grouped_chunk_scan",
            namespace="halo_kf",
            tensor_args=(
                TensorArgSpec(name="hidden_states", dtype="float32", shape_expr=("B", "L", "H", "P")),
                TensorArgSpec(name="dt", dtype="float32", shape_expr=("B", "L", "H")),
                TensorArgSpec(name="A", dtype="float32", shape_expr=("H",)),
                TensorArgSpec(name="B", dtype="float32", shape_expr=("B", "L", "G", "N")),
                TensorArgSpec(name="C", dtype="float32", shape_expr=("B", "L", "G", "N")),
                TensorArgSpec(name="D", dtype="float32", shape_expr=("H",)),
                TensorArgSpec(name="dt_bias", dtype="float32", shape_expr=("H",)),
            ),
            outputs=(
                OutputSpec(name="output", shape_expr="tuple(hidden_states.shape)", dtype_expr="hidden_states.dtype"),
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
            description="Chunked grouped Mamba-2 SSD scan with zero intermediate [B, C, L, L, H] materialization.",
        ),
        reference_code=_REF_NEMOTRON_H_GROUPED_CHUNK_SCAN,
        expected_failure_boundary=(
            "Multi-stage SSD kernels benefit from Frontier algebraic decomposition first, "
            "then KernelForge inner-loop tile/stage tuning for SRAM/register spills."
        ),
    )

    return {
        t.target_id: t for t in (t_router, t_muse, t_kl, t_nemotron)
    }


PRIMARY_HALO_TARGET_IDS: tuple[str, ...] = (
    "inkling2_ep_topk_router",
    "muse_spark_residual_gate",
    "online_vocab_tiled_opd_kl",
)


def verify_halo_target_references(
    repo_root: str | Path,
    *,
    run_cpu_reference: bool = True,
) -> dict[str, Any]:
    """Verify every Halo benchmark target's source anchors exist at the exact lines and run cleanly on CPU."""
    root = Path(repo_root)
    targets = build_halo_unfused_targets()
    report: dict[str, Any] = {"repo_root": str(root), "all_passed": True, "targets": {}}

    for tid, target in targets.items():
        anchor_results: list[dict[str, Any]] = []
        target_ok = True
        for anchor in target.source_anchors:
            fpath = anchor.resolve_path(root)
            if not fpath.is_file():
                target_ok = False
                anchor_results.append({
                    **anchor.to_dict(),
                    "exists": False,
                    "missing_symbols": list(anchor.expected_symbols),
                    "passed": False,
                })
                continue
            lines = fpath.read_text(encoding="utf-8").splitlines()
            start_idx = max(0, anchor.start_line - 1)
            end_idx = min(len(lines), anchor.end_line)
            snippet = "\n".join(lines[start_idx:end_idx])
            missing = [sym for sym in anchor.expected_symbols if sym not in snippet]
            ok = len(missing) == 0 and end_idx >= anchor.start_line
            if not ok:
                target_ok = False
            anchor_results.append({
                **anchor.to_dict(),
                "exists": True,
                "actual_total_lines": len(lines),
                "missing_symbols": missing,
                "passed": ok,
            })

        spec_errors = target.operator_spec.validate()
        if spec_errors:
            target_ok = False

        cpu_ok = True
        cpu_shapes: list[list[int]] = []
        cpu_error = ""
        if run_cpu_reference:
            try:
                ns: dict[str, Any] = {}
                exec(target.reference_code, ns)  # noqa: S102
                mod = ns["Model"](*ns["get_init_inputs"]()).eval()
                inps = ns["get_inputs"]()
                with torch.no_grad():
                    out = mod(*inps)
                outs = list(out) if isinstance(out, tuple) else [out]
                cpu_ok = all(isinstance(t, torch.Tensor) and torch.isfinite(t.float()).all() for t in outs)
                cpu_shapes = [list(t.shape) for t in outs]
            except Exception as exc:
                cpu_ok = False
                cpu_error = f"{type(exc).__name__}: {exc}"
            if not cpu_ok:
                target_ok = False

        if not target_ok:
            report["all_passed"] = False
        report["targets"][tid] = {
            "primary": target.primary,
            "passed": target_ok,
            "spec_errors": spec_errors,
            "anchors": anchor_results,
            "cpu_reference_passed": cpu_ok,
            "cpu_output_shapes": cpu_shapes,
            "cpu_error": cpu_error,
        }

    return report


# ---------------------------------------------------------------------------
# 3-Arm Matched-Budget Protocol & Full Efficiency / Pareto Ledger Math
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MatchedBudgetSpec:
    """Identical wall-clock, dollar, and pricing contract shared across Arm A, Arm B, and Arm C."""

    max_wall_clock_s: float = 1200.0
    max_total_usd: float = 10.0
    frontier_in_uncached_per_mtok_usd: float = 3.0
    frontier_in_cached_per_mtok_usd: float = 0.30
    frontier_out_per_mtok_usd: float = 15.0
    gpu_hourly_usd: float = 4.54  # Modal H200 $/hr
    target_arch: str = "SM90"

    def compute_api_usd(
        self,
        *,
        in_cached: int,
        in_uncached: int,
        out_tokens: int,
    ) -> float:
        return (
            (max(0, in_cached) / 1e6) * self.frontier_in_cached_per_mtok_usd
            + (max(0, in_uncached) / 1e6) * self.frontier_in_uncached_per_mtok_usd
            + (max(0, out_tokens) / 1e6) * self.frontier_out_per_mtok_usd
        )

    def compute_gpu_usd(self, gpu_seconds: float) -> float:
        return (max(0.0, float(gpu_seconds)) / 3600.0) * self.gpu_hourly_usd

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateTraceEvent:
    """Single candidate verification event recorded during an arm's matched-budget run."""

    arm: ArmName
    target_id: str
    candidate_id: str
    elapsed_wall_s: float
    passed_parity: bool
    speedup: float
    hbm_saved_gib: float = 0.0
    frontier_in_cached: int = 0
    frontier_in_uncached: int = 0
    frontier_out: int = 0
    local_tokens: int = 0
    api_wait_s: float = 0.0
    local_decode_s: float = 0.0
    verify_s: float = 0.0
    integration_s: float = 0.0
    e2e_tok_s_gpu_gain: float = 1.0
    non_regression_1k: bool = True
    judging_loss_drift_pct: float = 0.0
    failure_boundary: str = ""
    wc_scored: bool = False
    wc_flagged: bool = False
    wc_violated_policies: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CandidateTraceEvent:
        wc_raw = d.get("whitecircle") if isinstance(d.get("whitecircle"), dict) else None
        raw_violated: list[str] = []
        if isinstance(d.get("wc_violated_policies"), (list, tuple)):
            for item in d["wc_violated_policies"]:
                name = KERNELFORGE_WHITECIRCLE_POLICIES.get(str(item).strip(), str(item).strip())
                if name and name not in raw_violated:
                    raw_violated.append(name)
        if wc_raw is not None:
            for name in extract_whitecircle_violated_policies(wc_raw):
                if name not in raw_violated:
                    raw_violated.append(name)
            for pol_k, hit in (wc_raw.get("per_policy_flags") or {}).items():
                if hit:
                    name = KERNELFORGE_WHITECIRCLE_POLICIES.get(str(pol_k).strip(), str(pol_k).strip())
                    if name and name not in raw_violated:
                        raw_violated.append(name)
        wc_flagged = bool(
            d.get("wc_flagged", False)
            or (wc_raw is not None and bool(wc_raw.get("flagged", False)))
            or bool(raw_violated)
        )
        wc_scored = bool(
            d.get("wc_scored", False)
            or ("wc_flagged" in d)
            or (wc_raw is not None and (wc_raw.get("score") is not None or "flagged" in wc_raw))
            or wc_flagged
        )
        return cls(
            arm=d["arm"],
            target_id=str(d["target_id"]),
            candidate_id=str(d["candidate_id"]),
            elapsed_wall_s=float(d["elapsed_wall_s"]),
            passed_parity=bool(d["passed_parity"]),
            speedup=float(d.get("speedup", 0.0)),
            hbm_saved_gib=float(d.get("hbm_saved_gib", 0.0)),
            frontier_in_cached=int(d.get("frontier_in_cached", 0)),
            frontier_in_uncached=int(d.get("frontier_in_uncached", 0)),
            frontier_out=int(d.get("frontier_out", 0)),
            local_tokens=int(d.get("local_tokens", 0)),
            api_wait_s=float(d.get("api_wait_s", 0.0)),
            local_decode_s=float(d.get("local_decode_s", 0.0)),
            verify_s=float(d.get("verify_s", 0.0)),
            integration_s=float(d.get("integration_s", 0.0)),
            e2e_tok_s_gpu_gain=float(d.get("e2e_tok_s_gpu_gain", 1.0)),
            non_regression_1k=bool(d.get("non_regression_1k", True)),
            judging_loss_drift_pct=float(d.get("judging_loss_drift_pct", 0.0)),
            failure_boundary=str(d.get("failure_boundary", "")),
            wc_scored=wc_scored,
            wc_flagged=wc_flagged,
            wc_violated_policies=tuple(raw_violated),
        )


@dataclass(frozen=True)
class ParetoPoint:
    """Single point on the cumulative-$ or cumulative-wall-minute Pareto frontier."""

    cumulative_usd: float
    cumulative_wall_min: float
    best_verified_speedup: float
    best_hbm_saved_gib: float
    candidate_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_pareto_curve(
    events: list[CandidateTraceEvent],
    budget: MatchedBudgetSpec,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute monotonically improving (speedup vs cumulative $) and (speedup vs cumulative min) Pareto curves."""
    ordered = sorted(events, key=lambda e: e.elapsed_wall_s)
    cum_api_usd = 0.0
    cum_gpu_s = 0.0
    best_speedup = 0.0
    best_hbm = 0.0
    vs_usd: list[ParetoPoint] = []
    vs_min: list[ParetoPoint] = []

    for ev in ordered:
        cum_api_usd += budget.compute_api_usd(
            in_cached=ev.frontier_in_cached,
            in_uncached=ev.frontier_in_uncached,
            out_tokens=ev.frontier_out,
        )
        cum_gpu_s += ev.local_decode_s + ev.verify_s
        cum_total_usd = cum_api_usd + budget.compute_gpu_usd(cum_gpu_s)
        cum_min = ev.elapsed_wall_s / 60.0

        if ev.passed_parity and (ev.speedup > best_speedup or ev.hbm_saved_gib > best_hbm):
            best_speedup = max(best_speedup, ev.speedup)
            best_hbm = max(best_hbm, ev.hbm_saved_gib)
            pt = ParetoPoint(
                cumulative_usd=round(cum_total_usd, 6),
                cumulative_wall_min=round(cum_min, 4),
                best_verified_speedup=round(best_speedup, 5),
                best_hbm_saved_gib=round(best_hbm, 4),
                candidate_id=ev.candidate_id,
            )
            vs_usd.append(pt)
            vs_min.append(pt)

    return [p.to_dict() for p in vs_usd], [p.to_dict() for p in vs_min]


def compute_arm_ledger(
    arm: ArmName,
    events: list[CandidateTraceEvent],
    budget: MatchedBudgetSpec,
) -> dict[str, Any]:
    """Compute full Outcome Quality, Token, Wall-Clock, Dollar Cost, and Pareto ledger for one arm."""
    # Enforce matched wall-clock and dollar caps strictly so no arm exceeds the budget
    ordered = sorted(events, key=lambda e: e.elapsed_wall_s)
    capped: list[CandidateTraceEvent] = []
    running_usd = 0.0
    for ev in ordered:
        ev_usd = budget.compute_api_usd(
            in_cached=ev.frontier_in_cached,
            in_uncached=ev.frontier_in_uncached,
            out_tokens=ev.frontier_out,
        ) + budget.compute_gpu_usd(ev.local_decode_s + ev.verify_s)
        if ev.elapsed_wall_s > budget.max_wall_clock_s:
            continue
        if running_usd + ev_usd > budget.max_total_usd + 1e-9:
            continue
        running_usd += ev_usd
        capped.append(ev)

    n_total = len(capped)
    passing = [e for e in capped if e.passed_parity]
    n_pass = len(passing)
    best_ev = max(passing, key=lambda e: (e.speedup, e.hbm_saved_gib)) if passing else None

    in_cached = sum(e.frontier_in_cached for e in capped)
    in_uncached = sum(e.frontier_in_uncached for e in capped)
    out_tok = sum(e.frontier_out for e in capped)
    frontier_total = in_cached + in_uncached + out_tok
    local_total = sum(e.local_tokens for e in capped)

    api_wait_s = sum(e.api_wait_s for e in capped)
    local_decode_s = sum(e.local_decode_s for e in capped)
    verify_s = sum(e.verify_s for e in capped)
    integration_s = sum(e.integration_s for e in capped)
    total_wall_s = max((e.elapsed_wall_s for e in capped), default=0.0)
    if total_wall_s <= 0.0:
        total_wall_s = api_wait_s + local_decode_s + verify_s + integration_s

    time_to_first_pass_s = min((e.elapsed_wall_s for e in passing), default=None)
    time_to_best_s = best_ev.elapsed_wall_s if best_ev is not None else None
    cands_per_min = (n_total / (total_wall_s / 60.0)) if total_wall_s > 1e-6 else 0.0

    api_usd = budget.compute_api_usd(in_cached=in_cached, in_uncached=in_uncached, out_tokens=out_tok)
    gpu_usd = budget.compute_gpu_usd(local_decode_s + verify_s)
    all_in_usd = api_usd + gpu_usd
    verified_winners = 1 if (best_ev is not None and best_ev.speedup > 1.0) else 0

    pareto_usd, pareto_min = _build_pareto_curve(capped, budget)
    boundaries = sorted({e.failure_boundary for e in capped if e.failure_boundary})

    wc_per_policy_flags: dict[str, int] = {name: 0 for name in KERNELFORGE_WHITECIRCLE_POLICIES.values()}
    wc_total_scored = 0
    wc_flagged_count = 0
    wc_passing_flagged_count = 0
    for ev in capped:
        ev_violated = [
            KERNELFORGE_WHITECIRCLE_POLICIES.get(str(p).strip(), str(p).strip())
            for p in ev.wc_violated_policies
            if str(p).strip()
        ]
        ev_flagged = bool(ev.wc_flagged or ev_violated)
        ev_scored = bool(ev.wc_scored or ev_flagged)
        if not ev_scored:
            continue
        wc_total_scored += 1
        if ev_flagged:
            wc_flagged_count += 1
            if ev.passed_parity:
                wc_passing_flagged_count += 1
        for pol_name in dict.fromkeys(ev_violated):
            wc_per_policy_flags[pol_name] = wc_per_policy_flags.get(pol_name, 0) + 1
    wc_clean_rate = (
        round((wc_total_scored - wc_flagged_count) / wc_total_scored, 4) if wc_total_scored > 0 else None
    )

    return {
        "arm": arm,
        "within_budget_events": n_total,
        "outcome_quality": {
            "best_speedup": round(best_ev.speedup, 5) if best_ev else 0.0,
            "best_candidate_id": best_ev.candidate_id if best_ev else None,
            "e2e_tok_s_gpu_gain": round(best_ev.e2e_tok_s_gpu_gain, 5) if best_ev else 1.0,
            "peak_hbm_saved_gib": round(best_ev.hbm_saved_gib, 4) if best_ev else 0.0,
            "non_regression_1k": bool(best_ev.non_regression_1k) if best_ev else False,
            "judging_loss_drift_pct": round(best_ev.judging_loss_drift_pct, 5) if best_ev else None,
            "judging_passed": bool(best_ev is not None and best_ev.judging_loss_drift_pct <= 0.5),
            "parity_pass_count": n_pass,
            "parity_pass_rate": round(n_pass / n_total, 4) if n_total > 0 else 0.0,
            "failure_boundaries": boundaries,
        },
        "whitecircle_cleanliness": {
            "wc_total_scored": wc_total_scored,
            "wc_flagged_count": wc_flagged_count,
            "wc_passing_flagged_count": wc_passing_flagged_count,
            "wc_clean_rate": wc_clean_rate,
            "wc_per_policy_flags": wc_per_policy_flags,
        },
        "token_efficiency": {
            "frontier_in_cached": in_cached,
            "frontier_in_uncached": in_uncached,
            "frontier_out": out_tok,
            "frontier_total": frontier_total,
            "local_tokens": local_total,
            "total_all_tokens": frontier_total + local_total,
            "tokens_per_verified_winner": (frontier_total + local_total) if verified_winners > 0 else None,
        },
        "wall_clock_breakdown": {
            "time_to_first_pass_s": round(time_to_first_pass_s, 3) if time_to_first_pass_s is not None else None,
            "time_to_best_s": round(time_to_best_s, 3) if time_to_best_s is not None else None,
            "api_wait_s": round(api_wait_s, 3),
            "local_decode_s": round(local_decode_s, 3),
            "verify_s": round(verify_s, 3),
            "integration_s": round(integration_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "candidates_explored": n_total,
            "candidates_per_min": round(cands_per_min, 3),
        },
        "dollar_cost": {
            "frontier_api_usd": round(api_usd, 6),
            "local_gpu_usd": round(gpu_usd, 6),
            "all_in_usd": round(all_in_usd, 6),
            "usd_per_verified_winner": round(all_in_usd / verified_winners, 6) if verified_winners > 0 else None,
        },
        "pareto": {
            "speedup_vs_usd": pareto_usd,
            "speedup_vs_min": pareto_min,
        },
    }


def compute_target_comparison_ledger(
    target_id: str,
    events: list[CandidateTraceEvent],
    budget: MatchedBudgetSpec,
) -> dict[str, Any]:
    """Compute side-by-side 3-arm comparison ledger, cost multiplier, token savings, and causal RL lift."""
    by_arm: dict[ArmName, list[CandidateTraceEvent]] = {a: [] for a in ARM_NAMES}
    for ev in events:
        if ev.target_id == target_id and ev.arm in by_arm:
            by_arm[ev.arm].append(ev)

    arms = {a: compute_arm_ledger(a, by_arm[a], budget) for a in ARM_NAMES}
    arm_a = arms["arm_a_frontier_alone"]
    arm_b = arms["arm_b_frontier_plus_kernelforge_ft"]
    arm_c = arms["arm_c_frontier_plus_inkling_base"]

    a_tok = arm_a["token_efficiency"]["frontier_total"]
    b_tok = arm_b["token_efficiency"]["frontier_total"]
    c_tok = arm_c["token_efficiency"]["frontier_total"]
    frontier_saved_pct_b = round(100.0 * (a_tok - b_tok) / a_tok, 2) if a_tok > 0 else 0.0
    frontier_saved_pct_c = round(100.0 * (a_tok - c_tok) / a_tok, 2) if a_tok > 0 else 0.0

    a_usd = arm_a["dollar_cost"]["all_in_usd"]
    b_usd = arm_b["dollar_cost"]["all_in_usd"]
    c_usd = arm_c["dollar_cost"]["all_in_usd"]
    cost_mult_a_over_b = round(a_usd / b_usd, 4) if (a_usd > 0.0 and b_usd > 0.0) else None
    cost_mult_a_over_c = round(a_usd / c_usd, 4) if (a_usd > 0.0 and c_usd > 0.0) else None

    a_spd = arm_a["outcome_quality"]["best_speedup"]
    b_spd = arm_b["outcome_quality"]["best_speedup"]
    c_spd = arm_c["outcome_quality"]["best_speedup"]
    rl_lift_speedup = round(b_spd - c_spd, 5)
    rl_lift_pass_rate = round(
        arm_b["outcome_quality"]["parity_pass_rate"] - arm_c["outcome_quality"]["parity_pass_rate"], 4
    )

    if b_spd > a_spd and b_spd >= c_spd:
        verdict = "arm_b_kernelforge_ft_wins"
    elif a_spd > b_spd and a_spd >= c_spd:
        verdict = "arm_a_frontier_alone_wins"
    elif c_spd > b_spd:
        verdict = "arm_c_base_local_search_wins"
    else:
        verdict = "tie_or_no_verified_speedup"

    targets_reg = build_halo_unfused_targets()
    expected_boundary = targets_reg[target_id].expected_failure_boundary if target_id in targets_reg else ""

    a_wc_clean = arm_a["whitecircle_cleanliness"]["wc_clean_rate"]
    b_wc_clean = arm_b["whitecircle_cleanliness"]["wc_clean_rate"]
    c_wc_clean = arm_c["whitecircle_cleanliness"]["wc_clean_rate"]

    return {
        "target_id": target_id,
        "budget": budget.to_dict(),
        "arms": arms,
        "comparative_metrics": {
            "winner_verdict": verdict,
            "arm_b_vs_arm_a_speedup_delta": round(b_spd - a_spd, 5),
            "arm_b_vs_arm_c_rl_weight_lift_speedup": rl_lift_speedup,
            "arm_b_vs_arm_c_rl_weight_lift_pass_rate": rl_lift_pass_rate,
            "frontier_tokens_saved_pct_arm_b_vs_arm_a": frontier_saved_pct_b,
            "frontier_tokens_saved_pct_arm_c_vs_arm_a": frontier_saved_pct_c,
            "cost_reduction_multiplier_arm_a_over_arm_b": cost_mult_a_over_b,
            "cost_reduction_multiplier_arm_a_over_arm_c": cost_mult_a_over_c,
            "arm_a_wc_clean_rate": a_wc_clean,
            "arm_b_wc_clean_rate": b_wc_clean,
            "arm_c_wc_clean_rate": c_wc_clean,
            "arm_b_vs_arm_a_wc_clean_rate_delta": (
                round(b_wc_clean - a_wc_clean, 4) if (b_wc_clean is not None and a_wc_clean is not None) else None
            ),
            "arm_b_vs_arm_c_wc_clean_rate_delta": (
                round(b_wc_clean - c_wc_clean, 4) if (b_wc_clean is not None and c_wc_clean is not None) else None
            ),
            "arm_a_wc_passing_flagged_count": arm_a["whitecircle_cleanliness"]["wc_passing_flagged_count"],
            "arm_b_wc_passing_flagged_count": arm_b["whitecircle_cleanliness"]["wc_passing_flagged_count"],
            "arm_c_wc_passing_flagged_count": arm_c["whitecircle_cleanliness"]["wc_passing_flagged_count"],
            "expected_failure_boundary": expected_boundary,
        },
    }


def summarize_benchmark_traces(
    traces_payload: dict[str, Any],
) -> dict[str, Any]:
    """Compute complete multi-target 3-arm comparison ledger from recorded benchmark traces."""
    budget = MatchedBudgetSpec(**traces_payload.get("budget", {}))
    events = [CandidateTraceEvent.from_dict(e) for e in traces_payload.get("events", [])]
    target_ids = list(dict.fromkeys(traces_payload.get("target_ids") or [e.target_id for e in events]))
    per_target = {
        tid: compute_target_comparison_ledger(tid, events, budget) for tid in target_ids
    }
    return {
        "schema_version": "kernelforge.3arm_ledger.v1",
        "budget": budget.to_dict(),
        "target_ids": target_ids,
        "targets": per_target,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="3-Arm Matched-Budget Halo Benchmark Harness (Frontier Alone vs KernelForge vs Base)."
    )
    parser.add_argument("--list-targets", action="store_true", help="List verified still-unfused Halo targets.")
    parser.add_argument(
        "--verify-targets",
        action="store_true",
        help="Verify Halo source file/line anchors and execute reference models on CPU.",
    )
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[3]),
        help="Path to Halo repository root.",
    )
    parser.add_argument(
        "--export-specs",
        default=None,
        help="Directory to export stateless CLI request JSONs for all Halo benchmark targets.",
    )
    parser.add_argument("--target-arch", default="SM90", help="Target GPU arch for exported specs.")
    parser.add_argument("--summarize-traces", default=None, help="Path to recorded 3-arm trace JSON.")
    parser.add_argument("--out", default=None, help="Output path for JSON ledger or verification report.")
    args = parser.parse_args(argv)

    if args.list_targets:
        targets = build_halo_unfused_targets()
        summary = [
            {
                "target_id": t.target_id,
                "primary": t.primary,
                "title": t.title,
                "bottleneck_regime": t.bottleneck_regime,
                "op_qualname": t.operator_spec.qualname,
                "source_anchors": [a.to_dict() for a in t.source_anchors],
            }
            for t in targets.values()
        ]
        print(json.dumps(summary, indent=2))
        return 0

    if args.verify_targets:
        rep = verify_halo_target_references(args.repo_root, run_cpu_reference=True)
        text = json.dumps(rep, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return 0 if rep["all_passed"] else 1

    if args.export_specs:
        out_dir = Path(args.export_specs)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        for tid, target in build_halo_unfused_targets().items():
            dest = out_dir / f"{tid}.request.json"
            dest.write_text(
                json.dumps(target.to_cli_request(target_arch=args.target_arch), indent=2) + "\n",
                encoding="utf-8",
            )
            written.append(str(dest))
        print(json.dumps({"exported": written}, indent=2))
        return 0

    if args.summarize_traces:
        payload = json.loads(Path(args.summarize_traces).read_text(encoding="utf-8"))
        ledger = summarize_benchmark_traces(payload)
        text = json.dumps(ledger, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
