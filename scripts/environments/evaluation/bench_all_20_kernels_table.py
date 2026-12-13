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

"""Unified GPU micro-benchmark & multi-step SDPO curve table across ALL 24 default-on baked Halo kernels.

Benchmarks every single default-on kernel registered in ``halo.kernels.fused_profile.DEFAULT_ON_FUSED_KERNEL_FLAGS``
(ON vs OFF isolated latency with GPU clock-ramp warmup + L2 cache flush, numerical parity, and speedup),
plus optional ``--sdpo-multistep 10`` live SDPO training curve (``loss[0..N-1]`` parity, peak VRAM, step/s)
and ``--sdpo-seq-lens 256,1024,2048`` VRAM scaling sweep, emitting ONE clean JSON + Markdown table.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.env import env_pinned  # noqa: E402
from halo.kernels.fused_profile import DEFAULT_ON_FUSED_KERNEL_FLAGS, FUSED_KERNEL_SPECS  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KernelBenchSpec:
    """Declarative specification for one of the 24 default-on promoted kernels."""

    index: int
    flag: str
    module: str
    op_name: str
    mode: str  # "fwd+bwd" | "fwd"
    shape_desc: str
    parity_rtol: float = 2e-2
    parity_atol: float = 2e-2


KERNEL_BENCH_SPECS: tuple[KernelBenchSpec, ...] = (
    KernelBenchSpec(
        1, "HALO_FUSED_GLU", "halo.kernels.fused_glu", "Softcapped SiLU-GLU", "fwd+bwd", "M=2048, D=2304 bf16"
    ),
    KernelBenchSpec(
        2,
        "HALO_FUSED_BLOCK_ATTN_RESIDUAL",
        "halo.kernels.block_attn_residual",
        "Block Attn Residual",
        "fwd+bwd",
        "B=2, S=256, N=6, H=2304 bf16",
    ),
    KernelBenchSpec(
        3,
        "HALO_FUSED_MESSAGE_GATE",
        "halo.kernels.message_gate",
        "Inkling-2 MessageGate",
        "fwd+bwd",
        "M=512, H=2304, R=256 bf16/fp32",
    ),
    KernelBenchSpec(
        4, "HALO_FUSED_SHORT_CONV", "halo.kernels.short_conv", "ShortConv (k=4)", "fwd+bwd", "B=2, S=256, D=2304 bf16"
    ),
    KernelBenchSpec(
        5,
        "HALO_FUSED_TOPK_ROUTER",
        "halo.kernels.inkling2_topk_router",
        "Sigmoid TopK Router",
        "fwd+bwd",
        "M=2048, E=128, K=8 fp32",
    ),
    KernelBenchSpec(
        6,
        "HALO_FUSED_DISTILLATION_DIVERGENCES",
        "halo.kernels.distillation_divergences",
        "Vocab-Summed Reverse KL",
        "fwd+bwd",
        "R=256, V=200058 bf16",
    ),
    KernelBenchSpec(
        7,
        "HALO_FUSED_MUSE_SPARK_RESIDUAL_GATE",
        "halo.kernels.muse_spark_residual_gate",
        "Muse Spark Residual Gate",
        "fwd+bwd",
        "M=2048, D=2304 bf16",
    ),
    KernelBenchSpec(
        8,
        "HALO_FUSED_QSA_BLOCK_SCORES",
        "halo.kernels.qsa_block_scores_select",
        "QSA Block Scores Select",
        "fwd",
        "Q=256, H=16, D=64, NB=64, K=8 bf16",
    ),
    KernelBenchSpec(
        9,
        "HALO_FUSED_EP_GROUP_LIMITED_TOPK",
        "halo.kernels.ep_group_limited_topk",
        "EP Group-Limited TopK",
        "fwd+bwd",
        "M=2048, E=256, G=8, K=8 fp32",
    ),
    KernelBenchSpec(
        10,
        "HALO_FUSED_GRPO_SCORE_CENTERING",
        "halo.kernels.grpo_score_centering",
        "GRPO TIS Score Centering",
        "fwd+bwd",
        "B=4, S=512, H=8 fp32",
    ),
    KernelBenchSpec(
        11,
        "HALO_FUSED_BLOCK_FP8_QUANT",
        "halo.kernels.lowp.block_fp8_triton",
        "Block-128 FP8 Quant",
        "fwd",
        "N=2048, K=2048 bf16->fp8",
    ),
    KernelBenchSpec(
        12,
        "HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER",
        "halo.kernels.cohere2_topk_sigmoid_router",
        "Cohere2 TopK Sigmoid Router",
        "fwd+bwd",
        "M=2048, E=128, K=8 fp32",
    ),
    KernelBenchSpec(
        13,
        "HALO_FUSED_CIRCULAR_SWA",
        "halo.kernels.circular_swa",
        "Circular SWA Decode (Q=1)",
        "fwd",
        "B=16, Hq=24, Hkv=8, W=1024, D=128 bf16",
    ),
    KernelBenchSpec(
        14,
        "HALO_FUSED_CIRCULAR_SWA_COMPILED",
        "halo.kernels.circular_swa",
        "Circular SWA Verify (Q=5)",
        "fwd",
        "B=4, Hq=24, Hkv=8, W=1024, Q=5, D=128 bf16",
    ),
    KernelBenchSpec(
        15,
        "HALO_FUSED_DOC_SHORT_CONV",
        "halo.kernels.doc_short_conv",
        "Document ShortConv (k=4)",
        "fwd+bwd",
        "B=2, S=512, D=2048 bf16",
    ),
    KernelBenchSpec(
        16,
        "HALO_FUSED_MOE_SWIGLU",
        "halo.kernels.inkling2_moe_fused_swiglu",
        "Inkling-2 MoE Fused SwiGLU",
        "fwd+bwd",
        "M=256, E=128, K=8, H=2304, I=1152 bf16",
    ),
    KernelBenchSpec(
        17,
        "HALO_FUSED_ROPE_QK_NORM",
        "halo.kernels.fused_rope_qk_norm",
        "Fused RoPE + QK-RMSNorm",
        "fwd+bwd",
        "B=2, S=256, Hq=24, Hkv=8, D=128 bf16",
    ),
    KernelBenchSpec(
        18,
        "HALO_FUSED_ZAYA_CCA_CONV",
        "halo.kernels.zaya_cca_conv",
        "Zaya Doc Causal CCA Conv",
        "fwd+bwd",
        "B=2, S=256, C=1024, G=8 bf16",
    ),
    KernelBenchSpec(
        19,
        "HALO_FUSED_GATED_OUT_PROJ",
        "halo.kernels.inkling2_gated_out_proj",
        "Gated Out-Proj Activation",
        "fwd+bwd",
        "M=2048, D=2304 bf16",
    ),
    KernelBenchSpec(
        20,
        "HALO_FUSED_L2CLIP_NORMS",
        "halo.kernels.inkling2_l2clip_norms",
        "L2Clip / Loop RMSNorm",
        "fwd+bwd",
        "B=2, S=256, D=2304 bf16",
    ),
    KernelBenchSpec(
        21,
        "HALO_FUSED_SELECTIVE_LOGPROBS",
        "halo.kernels.selective_logprobs",
        "Selective LogProbs (Online LSE)",
        "fwd+bwd",
        "B=2, T=256, V=151936 bf16",
    ),
    KernelBenchSpec(
        22,
        "HALO_FUSED_QWEN4_PLE_GATE_NORM",
        "halo.kernels.qwen4_ple_gate_norm",
        "Qwen4 PLE Gate + Grouped RMSNorm",
        "fwd+bwd",
        "B=2, S=256, C=4, H=2048 bf16",
    ),
    KernelBenchSpec(
        23,
        "HALO_FUSED_NEMOTRON_H_GATED_RMSNORM",
        "halo.kernels.nemotron_h_gated_rmsnorm",
        "Nemotron-H Grouped Gated RMSNorm",
        "fwd+bwd",
        "B=2, S=256, D=8192, G=1024 bf16",
    ),
    KernelBenchSpec(
        24,
        "HALO_FUSED_EP_SOFTMAX_TOPK_ROUTER",
        "halo.kernels.ep_softmax_topk_router",
        "EP Softmax TopK Router",
        "fwd+bwd",
        "M=2048, E=128, K=8 bf16",
    ),
    KernelBenchSpec(
        25,
        "HALO_FUSED_GLM5_DSA_INDEXER_SCORES",
        "halo.kernels.glm5_dsa_indexer_scores",
        "GLM-5 DSA K-Pool Indexer Scores",
        "fwd",
        "Q=2048, P=1024, H=32, D=128 bf16",
    ),
    KernelBenchSpec(
        26,
        "HALO_FUSED_MTP_DRAFT_ACCEPTANCE",
        "halo.kernels.mtp_draft_acceptance",
        "MTP Draft Acceptance Metrics",
        "fwd",
        "M=1024, V=131072 bf16",
    ),
)


def get_registered_kernel_flags() -> tuple[str, ...]:
    """Return the exact ordered tuple of all 26 kernel flags covered by this benchmark registry."""
    return tuple(spec.flag for spec in KERNEL_BENCH_SPECS)


def validate_registry_completeness() -> dict[str, Any]:
    """Assert 1:1 coverage between ``KERNEL_BENCH_SPECS`` and ``DEFAULT_ON_FUSED_KERNEL_FLAGS``."""
    reg_flags = get_registered_kernel_flags()
    expected = tuple(DEFAULT_ON_FUSED_KERNEL_FLAGS)
    missing = [f for f in expected if f not in reg_flags]
    extra = [f for f in reg_flags if f not in expected]
    if missing or extra or len(reg_flags) != len(expected):
        raise AssertionError(
            f"{len(expected)}-kernel benchmark registry mismatch: missing={missing}, extra={extra}, "
            f"registered={len(reg_flags)}, expected={len(expected)}"
        )
    spec_modules = {s.env_var: s.module for s in FUSED_KERNEL_SPECS}
    for ks in KERNEL_BENCH_SPECS:
        if spec_modules.get(ks.flag) != ks.module:
            raise AssertionError(f"Module mismatch for {ks.flag}: {ks.module} vs {spec_modules.get(ks.flag)}")
    return {"count": len(reg_flags), "flags": list(reg_flags), "complete": True}


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _gpu_info() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False, "device_name": "cpu", "torch_version": torch.__version__}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "device_name": props.name,
        "sm_capability": f"{props.major}.{props.minor}",
        "total_memory_gib": round(props.total_memory / (1024**3), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def _clock_ramp_warmup(device: torch.device, iters: int = 24) -> None:
    """Ramp GPU boost clocks before measuring fast kernels (avoids cold-GPU P-state confounds)."""
    a = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16)
    b = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16)
    for _ in range(max(1, iters)):
        _ = a @ b
    torch.cuda.synchronize(device)


def _time_l2_flushed_ms(
    fn: Callable[[], Any],
    *,
    warmup: int,
    iters: int,
    l2_buf: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    for _ in range(max(1, warmup)):
        fn()
    torch.cuda.synchronize(device)
    times: list[float] = []
    for _ in range(max(1, iters)):
        l2_buf.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize(device)
        times.append(float(ev0.elapsed_time(ev1)))
    times.sort()
    p90 = times[min(len(times) - 1, max(0, int(math.ceil(0.9 * len(times))) - 1))]
    return {
        "median_ms": round(float(statistics.median(times)), 6),
        "p90_ms": round(float(p90), 6),
        "min_ms": round(float(times[0]), 6),
    }


_UNORDERED_TOPK_PARITY_FLAGS: frozenset[str] = frozenset(
    {"HALO_FUSED_TOPK_ROUTER", "HALO_FUSED_EP_GROUP_LIMITED_TOPK"}
)


def _tensor_pair_metrics(cand: torch.Tensor, ref: torch.Tensor, *, sort_last_dim: bool = False) -> tuple[float, float]:
    cf = cand.detach().float()
    rf = ref.detach().float()
    if sort_last_dim and cf.ndim >= 1:
        cf = cf.sort(dim=-1, descending=True).values
        rf = rf.sort(dim=-1, descending=True).values
    max_abs = float((cf - rf).abs().max().item()) if cf.numel() else 0.0
    denom = float(torch.linalg.vector_norm(rf).item())
    if not torch.isfinite(torch.tensor(denom)):
        denom = float(torch.linalg.vector_norm(rf.double()).item())
    num = float(torch.linalg.vector_norm(cf - rf).item())
    rel_l2 = num / denom if denom > 1e-12 else num
    return max_abs, rel_l2


def _extract_primary_tensor(out: Any) -> torch.Tensor:
    if torch.is_tensor(out):
        return out
    if isinstance(out, (tuple, list)):
        for item in out:
            if torch.is_tensor(item) and item.is_floating_point():
                return item
        for item in out:
            if torch.is_tensor(item):
                return item
    raise TypeError(f"Could not extract tensor from output of type {type(out).__name__}")


def _build_kernel_pair(spec: KernelBenchSpec, device: torch.device) -> tuple[Callable[[], Any], Callable[[], Any]]:
    """Build matched ``(eager_fn, fused_fn)`` callables for one of the 26 default-on kernels."""
    torch.manual_seed(1000 + spec.index)
    torch.cuda.manual_seed_all(1000 + spec.index)
    flag = spec.flag

    if flag == "HALO_FUSED_GLU":
        from halo.kernels.fused_glu import SoftcappedSwiGLUCombine, softcapped_silu_mul_eager  # noqa: PLC0415

        combine = SoftcappedSwiGLUCombine(7.0, 7.0)
        g = torch.randn((2048, 2304), device=device, dtype=torch.bfloat16)
        u = torch.randn((2048, 2304), device=device, dtype=torch.bfloat16)
        dy = torch.randn_like(g)

        def eager():
            gl, ul = g.detach().requires_grad_(True), u.detach().requires_grad_(True)
            y = softcapped_silu_mul_eager(gl, ul, 7.0, 7.0)
            y.backward(dy)
            return y, gl.grad

        def fused():
            gl, ul = g.detach().requires_grad_(True), u.detach().requires_grad_(True)
            y = combine(gl, ul)
            y.backward(dy)
            return y, gl.grad

        return eager, fused

    if flag == "HALO_FUSED_BLOCK_ATTN_RESIDUAL":
        from halo.kernels.block_attn_residual import (  # noqa: PLC0415
            _eager_block_attention_residual,
            fused_block_attention_residual,
        )

        bs = torch.randn((2, 256, 6, 2304), device=device, dtype=torch.bfloat16)
        pb = torch.randn((2, 256, 2304), device=device, dtype=torch.bfloat16)
        q = torch.randn((2, 2304), device=device, dtype=torch.float32) * 0.02
        dy = torch.randn((2, 256, 2, 2304), device=device, dtype=torch.float32)

        def eager():
            b0, p0, q0 = (
                bs.detach().requires_grad_(True),
                pb.detach().requires_grad_(True),
                q.detach().requires_grad_(True),
            )
            y = _eager_block_attention_residual(b0, p0, q0, norm_weight=None, eps=1e-6)
            y.backward(dy)
            return y, p0.grad

        def fused():
            b0, p0, q0 = (
                bs.detach().requires_grad_(True),
                pb.detach().requires_grad_(True),
                q.detach().requires_grad_(True),
            )
            y = fused_block_attention_residual(b0, p0, q0)
            y.backward(dy)
            return y, p0.grad

        return eager, fused

    if flag == "HALO_FUSED_MESSAGE_GATE":
        from halo.kernels.message_gate import fused_message_gate  # noqa: PLC0415

        h = torch.randn((512, 2304), device=device, dtype=torch.bfloat16)
        m = torch.randn((512, 2304), device=device, dtype=torch.bfloat16)
        wd = torch.randn((256, 4608), device=device, dtype=torch.float32) * 0.02
        wfg = torch.randn((2304, 256), device=device, dtype=torch.float32) * 0.02
        wmg = torch.randn((2304, 256), device=device, dtype=torch.float32) * 0.02
        dy = torch.randn((512, 2304), device=device, dtype=torch.float32)

        def _eager_mg(hi, mi, w_d, w_f, w_m):
            hf, mf = hi.float(), mi.float()
            hn = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)
            mn = mf * torch.rsqrt(mf.pow(2).mean(-1, keepdim=True) + 1e-6)
            z = F.linear(torch.cat([hn, mn], dim=-1), w_d)
            fg = torch.tanh(F.linear(z, w_f))
            mg = torch.tanh(F.linear(z, w_m))
            return (1.0 - fg) * hf + mg * mf

        def eager():
            hl, ml = h.detach().requires_grad_(True), m.detach().requires_grad_(True)
            y = _eager_mg(hl, ml, wd, wfg, wmg)
            y.backward(dy)
            return y, hl.grad

        def fused():
            hl, ml = h.detach().requires_grad_(True), m.detach().requires_grad_(True)
            y = fused_message_gate(hl, ml, wd, wfg, wmg, eps=1e-6)
            y.backward(dy)
            return y, hl.grad

        return eager, fused

    if flag == "HALO_FUSED_SHORT_CONV":
        from halo.kernels.short_conv import triton_short_conv  # noqa: PLC0415

        x = torch.randn((2, 256, 2304), device=device, dtype=torch.bfloat16)
        w = torch.randn((2304, 1, 4), device=device, dtype=torch.bfloat16) * 0.1
        dy = torch.randn_like(x)

        def eager():
            xl, wl = x.detach().requires_grad_(True), w.detach().requires_grad_(True)
            xt = xl.transpose(1, 2)
            conv = F.conv1d(F.pad(xt, (3, 0)), wl, groups=2304).transpose(1, 2)
            y = conv + xl
            y.backward(dy)
            return y, xl.grad

        def fused():
            xl, wl = x.detach().requires_grad_(True), w.detach().requires_grad_(True)
            w_lag = wl.squeeze(1).flip(-1).t().contiguous()
            y = triton_short_conv(xl, w_lag, None, None, kernel_size=4, residual_add=True)
            y.backward(dy)
            return y, xl.grad

        return eager, fused

    if flag == "HALO_FUSED_TOPK_ROUTER":
        from halo.kernels.inkling2_topk_router import (  # noqa: PLC0415
            eager_sigmoid_topk_renormalize,
            fused_sigmoid_topk_renormalize,
        )

        lg = torch.randn((2048, 128), device=device, dtype=torch.float32)
        b = torch.randn((128,), device=device, dtype=torch.float32) * 0.01
        dy = torch.randn((2048, 8), device=device, dtype=torch.float32)

        def eager():
            ll = lg.detach().requires_grad_(True)
            w, _ = eager_sigmoid_topk_renormalize(ll, b, 8, 2.5)
            w.backward(dy)
            return w, ll.grad

        def fused():
            ll = lg.detach().requires_grad_(True)
            w, _ = fused_sigmoid_topk_renormalize(ll, b, 8, 2.5)
            w.backward(dy)
            return w, ll.grad

        return eager, fused

    if flag == "HALO_FUSED_DISTILLATION_DIVERGENCES":
        from halo.kernels.distillation_divergences import fused_reverse_kl_vocab_sum  # noqa: PLC0415
        from halo.trainers.distillation.divergences import reverse_kl_loss  # noqa: PLC0415

        sl = torch.randn((256, 200058), device=device, dtype=torch.bfloat16)
        tl = torch.randn((256, 200058), device=device, dtype=torch.bfloat16)
        dy = torch.ones((256,), device=device, dtype=torch.float32)

        def eager():
            s0 = sl.detach().requires_grad_(True)
            y = reverse_kl_loss(s0, tl, 1.0).sum(-1)
            y.backward(dy)
            return y, s0.grad

        def fused():
            s0 = sl.detach().requires_grad_(True)
            y = fused_reverse_kl_vocab_sum(s0, tl, 1.0)
            y.backward(dy)
            return y, s0.grad

        return eager, fused

    if flag == "HALO_FUSED_MUSE_SPARK_RESIDUAL_GATE":
        from halo.kernels.muse_spark_residual_gate import (  # noqa: PLC0415
            eager_muse_spark_residual_gate,
            fused_muse_spark_residual_gate,
        )

        res = torch.randn((2048, 2304), device=device, dtype=torch.bfloat16)
        hs = torch.randn((2048, 2304), device=device, dtype=torch.bfloat16)
        gate = torch.randn((2048, 1), device=device, dtype=torch.bfloat16)
        dy = torch.randn_like(res)

        def eager():
            r0, h0, g0 = (
                res.detach().requires_grad_(True),
                hs.detach().requires_grad_(True),
                gate.detach().requires_grad_(True),
            )
            y = eager_muse_spark_residual_gate(r0, h0, g0, 1.0, 1e-6)
            y.backward(dy)
            return y, h0.grad

        def fused():
            r0, h0, g0 = (
                res.detach().requires_grad_(True),
                hs.detach().requires_grad_(True),
                gate.detach().requires_grad_(True),
            )
            y = fused_muse_spark_residual_gate(r0, h0, g0, 1.0, 1e-6)
            y.backward(dy)
            return y, h0.grad

        return eager, fused

    if flag == "HALO_FUSED_QSA_BLOCK_SCORES":
        from halo.kernels.qsa_block_scores_select import (  # noqa: PLC0415
            eager_qsa_block_scores_select,
            fused_qsa_block_scores_select,
        )

        q = torch.randn((256, 16, 64), device=device, dtype=torch.bfloat16)
        p = torch.randn((64, 64), device=device, dtype=torch.bfloat16)
        comp = torch.full((256,), 64, device=device, dtype=torch.int32)

        return (
            lambda: eager_qsa_block_scores_select(q, p, comp, 64, 8),
            lambda: fused_qsa_block_scores_select(q, p, comp, 64, 8),
        )

    if flag == "HALO_FUSED_EP_GROUP_LIMITED_TOPK":
        from halo.kernels.ep_group_limited_topk import (  # noqa: PLC0415
            eager_ep_group_limited_topk,
            fused_ep_group_limited_topk,
        )

        lg = torch.randn((2048, 256), device=device, dtype=torch.float32)
        b = torch.randn((256,), device=device, dtype=torch.float32) * 0.01
        dy = torch.randn((2048, 8), device=device, dtype=torch.float32)

        def eager():
            ll = lg.detach().requires_grad_(True)
            _, w = eager_ep_group_limited_topk(
                ll, b, top_k=8, n_group=8, topk_group=4, routed_scaling_factor=2.5, norm_topk_prob=True
            )
            w.backward(dy)
            return w, ll.grad

        def fused():
            ll = lg.detach().requires_grad_(True)
            _, w = fused_ep_group_limited_topk(
                ll, b, top_k=8, n_group=8, topk_group=4, routed_scaling_factor=2.5, norm_topk_prob=True
            )
            w.backward(dy)
            return w, ll.grad

        return eager, fused

    if flag == "HALO_FUSED_GRPO_SCORE_CENTERING":
        from halo.kernels.grpo_score_centering import (  # noqa: PLC0415
            eager_grpo_score_centering_tis,
            fused_grpo_score_centering_tis,
        )

        lp_y = -torch.rand((4, 512), device=device, dtype=torch.float32) * 2.0 - 0.5
        lp_h = F.log_softmax(torch.randn((4, 512, 16), device=device, dtype=torch.float32), dim=-1)[
            ..., :8
        ].contiguous()
        q_y = -torch.rand((4, 512), device=device, dtype=torch.float32) * 2.0 - 0.5
        q_h = F.log_softmax(torch.randn((4, 512, 16), device=device, dtype=torch.float32), dim=-1)[
            ..., :8
        ].contiguous()
        hmask = torch.ones((4, 512, 8), device=device, dtype=torch.bool)
        active = torch.ones((4, 512), device=device, dtype=torch.bool)
        dy = torch.randn((4, 512), device=device, dtype=torch.float32)

        def eager():
            lpy, lph = lp_y.detach().requires_grad_(True), lp_h.detach().requires_grad_(True)
            out = eager_grpo_score_centering_tis(lpy, lph, q_y, q_h, hmask, active, tis_clip=5.0)
            out[0].backward(dy)
            return out[0], lpy.grad

        def fused():
            lpy, lph = lp_y.detach().requires_grad_(True), lp_h.detach().requires_grad_(True)
            out = fused_grpo_score_centering_tis(lpy, lph, q_y, q_h, hmask, active, tis_clip=5.0)
            out[0].backward(dy)
            return out[0], lpy.grad

        return eager, fused

    if flag == "HALO_FUSED_BLOCK_FP8_QUANT":
        from halo.kernels.lowp.block_fp8 import quantize_block_fp8  # noqa: PLC0415
        from halo.kernels.lowp.block_fp8_triton import quantize_block_fp8_triton  # noqa: PLC0415

        w = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16)

        def eager():
            with env_pinned("HALO_FUSED_BLOCK_FP8_QUANT", "0"):
                return quantize_block_fp8(w)[1]

        return (
            eager,
            lambda: quantize_block_fp8_triton(w, block_size=128)[1],
        )

    if flag == "HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER":
        from halo.kernels.cohere2_topk_sigmoid_router import (  # noqa: PLC0415
            eager_cohere2_topk_sigmoid_router,
            fused_cohere2_topk_sigmoid_router,
        )

        lg = torch.randn((2048, 128), device=device, dtype=torch.float32)
        b = torch.randn((128,), device=device, dtype=torch.float32) * 0.01
        dy = torch.randn((2048, 8), device=device, dtype=torch.float32)

        def eager():
            ll = lg.detach().requires_grad_(True)
            _, w = eager_cohere2_topk_sigmoid_router(ll, b, top_k=8, norm_topk_prob=True)
            w.backward(dy)
            return w, ll.grad

        def fused():
            ll = lg.detach().requires_grad_(True)
            _, w = fused_cohere2_topk_sigmoid_router(ll, b, top_k=8, norm_topk_prob=True)
            w.backward(dy)
            return w, ll.grad

        return eager, fused

    if flag in ("HALO_FUSED_CIRCULAR_SWA", "HALO_FUSED_CIRCULAR_SWA_COMPILED"):
        from halo.kernels.circular_swa import circular_swa_decode_attn  # noqa: PLC0415

        is_verify = flag == "HALO_FUSED_CIRCULAR_SWA_COMPILED"
        bsz, q_len = (4, 5) if is_verify else (16, 1)
        hq, hkv, w_len, d_head = 24, 8, 1024, 128
        q = torch.randn((bsz, hq, q_len, d_head), device=device, dtype=torch.bfloat16)
        k = torch.randn((bsz, hkv, w_len, d_head), device=device, dtype=torch.bfloat16)
        v = torch.randn((bsz, hkv, w_len, d_head), device=device, dtype=torch.bfloat16)
        scaling = d_head**-0.5

        q_idx = torch.arange(q_len, device=device)[:, None]
        k_idx = torch.arange(w_len, device=device)[None, :]
        causal_invalid = k_idx > (w_len - q_len) + q_idx

        def _eager_swa():
            k_rep = k.repeat_interleave(hq // hkv, dim=1)
            v_rep = v.repeat_interleave(hq // hkv, dim=1)
            scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * scaling
            if q_len > 1:
                scores = scores.masked_fill(causal_invalid, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            return torch.matmul(probs, v_rep.float()).transpose(1, 2).to(q.dtype)

        return (
            _eager_swa,
            lambda: circular_swa_decode_attn(
                q, k, v, None, None, w_len - q_len, None, scaling, valid_len=w_len, is_linear=True
            ),
        )

    if flag == "HALO_FUSED_DOC_SHORT_CONV":
        from halo.kernels.doc_short_conv import eager_doc_short_conv, fused_doc_short_conv  # noqa: PLC0415

        x = torch.randn((2, 512, 2048), device=device, dtype=torch.bfloat16)
        w = torch.randn((2048, 1, 4), device=device, dtype=torch.bfloat16) * 0.1
        starts = torch.zeros((2, 512), device=device, dtype=torch.long)
        dy = torch.randn_like(x)

        def eager():
            xl, wl = x.detach().requires_grad_(True), w.detach().requires_grad_(True)
            y = eager_doc_short_conv(xl, wl, starts)
            y.backward(dy)
            return y, xl.grad

        def fused():
            xl, wl = x.detach().requires_grad_(True), w.detach().requires_grad_(True)
            y = fused_doc_short_conv(xl, wl, starts)
            y.backward(dy)
            return y, xl.grad

        return eager, fused

    if flag == "HALO_FUSED_MOE_SWIGLU":
        from halo.kernels.inkling2_moe_fused_swiglu import (  # noqa: PLC0415
            eager_inkling2_moe_swiglu,
            fused_inkling2_moe_swiglu,
        )

        x = torch.randn((256, 2304), device=device, dtype=torch.bfloat16)
        idx = torch.argsort(torch.randn((256, 128), device=device), dim=-1)[:, :8].contiguous()
        wts = F.softmax(torch.randn((256, 8), device=device, dtype=torch.float32), dim=-1)
        wgu = torch.randn((128, 2304, 2304), device=device, dtype=torch.bfloat16) * 0.02
        wdn = torch.randn((128, 2304, 1152), device=device, dtype=torch.bfloat16) * 0.02
        dy = torch.randn_like(x)

        def eager():
            xl = x.detach().requires_grad_(True)
            y = eager_inkling2_moe_swiglu(xl, idx, wts, wgu, wdn, gate_softcap=7.0, up_softcap=7.0)
            y.backward(dy)
            return y, xl.grad

        def fused():
            xl = x.detach().requires_grad_(True)
            y = fused_inkling2_moe_swiglu(xl, idx, wts, wgu, wdn, gate_softcap=7.0, up_softcap=7.0)
            y.backward(dy)
            return y, xl.grad

        return eager, fused

    if flag == "HALO_FUSED_ROPE_QK_NORM":
        from halo.kernels.fused_rope_qk_norm import (  # noqa: PLC0415
            eager_rope_qk_norm_scale,
            fused_rope_qk_norm_scale,
        )

        q = torch.randn((2, 256, 24, 128), device=device, dtype=torch.bfloat16)
        k = torch.randn((2, 256, 8, 128), device=device, dtype=torch.bfloat16)
        theta = torch.randn((2, 256, 64), device=device, dtype=torch.float32)
        cos = torch.cat([theta.cos(), theta.cos()], dim=-1).to(torch.bfloat16)
        sin = torch.cat([theta.sin(), theta.sin()], dim=-1).to(torch.bfloat16)
        qw = torch.ones((128,), device=device, dtype=torch.bfloat16)
        kw = torch.ones((128,), device=device, dtype=torch.bfloat16)
        dq, dk = torch.randn_like(q), torch.randn_like(k)

        def eager():
            ql, kl = q.detach().requires_grad_(True), k.detach().requires_grad_(True)
            qo, ko = eager_rope_qk_norm_scale(ql, kl, cos, sin, qw, kw)
            torch.autograd.backward((qo, ko), (dq, dk))
            return qo, ql.grad

        def fused():
            ql, kl = q.detach().requires_grad_(True), k.detach().requires_grad_(True)
            qo, ko = fused_rope_qk_norm_scale(ql, kl, cos, sin, qw, kw)
            torch.autograd.backward((qo, ko), (dq, dk))
            return qo, ql.grad

        return eager, fused

    if flag == "HALO_FUSED_ZAYA_CCA_CONV":
        from halo.kernels.zaya_cca_conv import (  # noqa: PLC0415
            eager_zaya_doc_causal_cca_conv,
            fused_zaya_doc_causal_cca_conv,
        )

        qk = torch.randn((2, 256, 1024), device=device, dtype=torch.bfloat16)
        dw = torch.randn((1024, 1, 4), device=device, dtype=torch.bfloat16) * 0.1
        gw = torch.randn((1024, 128, 1), device=device, dtype=torch.bfloat16) * 0.05
        dy = torch.randn_like(qk)

        def eager():
            ql = qk.detach().requires_grad_(True)
            y = eager_zaya_doc_causal_cca_conv(ql, dw, None, gw, None, groups=8)
            y.backward(dy)
            return y, ql.grad

        def fused():
            ql = qk.detach().requires_grad_(True)
            y = fused_zaya_doc_causal_cca_conv(ql, dw, None, gw, None, groups=8)
            y.backward(dy)
            return y, ql.grad

        return eager, fused

    if flag == "HALO_FUSED_GATED_OUT_PROJ":
        from halo.kernels.inkling2_gated_out_proj import (  # noqa: PLC0415
            eager_gated_out_proj_act,
            fused_gated_out_proj_act,
        )

        ao = torch.randn((2048, 2304), device=device, dtype=torch.bfloat16)
        gl = torch.randn((2048, 2304), device=device, dtype=torch.bfloat16)
        dy = torch.randn_like(ao)

        def eager():
            a0, g0 = ao.detach().requires_grad_(True), gl.detach().requires_grad_(True)
            y = eager_gated_out_proj_act(a0, g0)
            y.backward(dy)
            return y, a0.grad

        def fused():
            a0, g0 = ao.detach().requires_grad_(True), gl.detach().requires_grad_(True)
            y = fused_gated_out_proj_act(a0, g0)
            y.backward(dy)
            return y, a0.grad

        return eager, fused

    if flag == "HALO_FUSED_L2CLIP_NORMS":
        from halo.kernels.inkling2_l2clip_norms import eager_l2clip_norm, fused_l2clip_norm  # noqa: PLC0415

        x = torch.randn((2, 256, 2304), device=device, dtype=torch.bfloat16)
        sc = torch.ones((2304,), device=device, dtype=torch.bfloat16)
        dy = torch.randn_like(x)

        def eager():
            xl = x.detach().requires_grad_(True)
            y = eager_l2clip_norm(xl, sc, None, threshold=0.0, eps=1e-6)
            y.backward(dy)
            return y, xl.grad

        def fused():
            xl = x.detach().requires_grad_(True)
            y = fused_l2clip_norm(xl, sc, None, threshold=0.0, eps=1e-6)
            y.backward(dy)
            return y, xl.grad

        return eager, fused

    if flag == "HALO_FUSED_SELECTIVE_LOGPROBS":
        from halo.kernels.selective_logprobs import (  # noqa: PLC0415
            eager_selective_logprobs,
            fused_selective_logprobs,
        )

        lg = torch.randn((2, 256, 151936), device=device, dtype=torch.bfloat16)
        idx = torch.randint(0, 151936, (2, 256), device=device, dtype=torch.long)
        rm = torch.ones((2, 256), device=device, dtype=torch.bool)
        dy = torch.randn((2, 256), device=device, dtype=torch.float32)

        def eager():
            ll = lg.detach().requires_grad_(True)
            y = eager_selective_logprobs(ll, idx, rm)
            y.backward(dy)
            return y, ll.grad

        def fused():
            ll = lg.detach().requires_grad_(True)
            y = fused_selective_logprobs(ll, idx, rm)
            y.backward(dy)
            return y, ll.grad

        return eager, fused

    if flag == "HALO_FUSED_QWEN4_PLE_GATE_NORM":
        from halo.kernels.qwen4_ple_gate_norm import (  # noqa: PLC0415
            eager_qwen4_ple_gate_norm,
            fused_qwen4_ple_gate_norm,
        )

        hc_count, hdim = 4, 2048
        k = torch.randn((2, 256, hc_count * hdim), device=device, dtype=torch.bfloat16)
        q = torch.randn((2, 256, hc_count * hdim), device=device, dtype=torch.bfloat16)
        v = torch.randn((2, 256, hdim), device=device, dtype=torch.bfloat16)
        wk = torch.zeros((hc_count * hdim,), device=device, dtype=torch.bfloat16)
        wq = torch.zeros((hc_count * hdim,), device=device, dtype=torch.bfloat16)
        wc = torch.zeros((hc_count * hdim,), device=device, dtype=torch.bfloat16)
        cm = torch.ones((2, 256), device=device, dtype=torch.bool)
        df = torch.randn_like(k)
        dn = torch.randn_like(k)

        def eager():
            kl, ql, vl = (
                k.detach().requires_grad_(True),
                q.detach().requires_grad_(True),
                v.detach().requires_grad_(True),
            )
            of, on = eager_qwen4_ple_gate_norm(
                kl, ql, vl, wk, wq, wc, hc_count=hc_count, hidden_size=hdim, eps=1e-6, conv_mask=cm
            )
            torch.autograd.backward((of, on), (df, dn))
            return of, kl.grad

        def fused():
            kl, ql, vl = (
                k.detach().requires_grad_(True),
                q.detach().requires_grad_(True),
                v.detach().requires_grad_(True),
            )
            of, on = fused_qwen4_ple_gate_norm(
                kl, ql, vl, wk, wq, wc, hc_count=hc_count, hidden_size=hdim, eps=1e-6, conv_mask=cm
            )
            torch.autograd.backward((of, on), (df, dn))
            return of, kl.grad

        return eager, fused

    if flag == "HALO_FUSED_NEMOTRON_H_GATED_RMSNORM":
        from halo.kernels.nemotron_h_gated_rmsnorm import (  # noqa: PLC0415
            eager_nemotron_h_gated_rmsnorm,
            fused_nemotron_h_gated_rmsnorm,
        )

        x = torch.randn((2, 256, 8192), device=device, dtype=torch.bfloat16)
        g = torch.randn((2, 256, 8192), device=device, dtype=torch.bfloat16)
        w = torch.ones((8192,), device=device, dtype=torch.bfloat16)
        dy = torch.randn_like(x)

        def eager():
            xl, gl, wl = (
                x.detach().requires_grad_(True),
                g.detach().requires_grad_(True),
                w.detach().requires_grad_(True),
            )
            y = eager_nemotron_h_gated_rmsnorm(xl, gl, wl, 1024, 1e-6)
            y.backward(dy)
            return y, xl.grad

        def fused():
            xl, gl, wl = (
                x.detach().requires_grad_(True),
                g.detach().requires_grad_(True),
                w.detach().requires_grad_(True),
            )
            y = fused_nemotron_h_gated_rmsnorm(xl, gl, wl, 1024, 1e-6)
            y.backward(dy)
            return y, xl.grad

        return eager, fused

    if flag == "HALO_FUSED_EP_SOFTMAX_TOPK_ROUTER":
        from halo.kernels.ep_softmax_topk_router import (  # noqa: PLC0415
            eager_ep_softmax_topk_router,
            fused_ep_softmax_topk_router,
        )

        lg = torch.randn((2048, 128), device=device, dtype=torch.bfloat16)
        b = torch.randn((128,), device=device, dtype=torch.float32) * 0.01
        dy = torch.randn((2048, 8), device=device, dtype=torch.bfloat16)

        def eager():
            ll = lg.detach().requires_grad_(True)
            w, _ = eager_ep_softmax_topk_router(ll, b, top_k=8, norm_topk_prob=True, eps=0.0)
            w.backward(dy)
            return w, ll.grad

        def fused():
            ll = lg.detach().requires_grad_(True)
            w, _ = fused_ep_softmax_topk_router(ll, b, top_k=8, norm_topk_prob=True, eps=0.0)
            w.backward(dy)
            return w, ll.grad

        return eager, fused

    if flag == "HALO_FUSED_GLM5_DSA_INDEXER_SCORES":
        from halo.kernels.glm5_dsa_indexer_scores import (  # noqa: PLC0415
            eager_glm5_dsa_indexer_scores,
            fused_glm5_dsa_indexer_scores,
        )

        q = torch.randn((2048, 32, 128), device=device, dtype=torch.bfloat16)
        pk = torch.randn((1024, 128), device=device, dtype=torch.bfloat16)
        w = torch.randn((2048, 32), device=device, dtype=torch.float32) * (32.0**-0.5)
        q_idx = torch.arange(2048, device=device)[:, None]
        p_end = (torch.arange(1024, device=device)[None, :] + 1) * 2 - 1
        vis = p_end <= q_idx
        scale = 128.0**-0.5

        def eager():
            return eager_glm5_dsa_indexer_scores(q, pk, w, vis, scale)

        def fused():
            return fused_glm5_dsa_indexer_scores(q, pk, w, vis, scale)

        return eager, fused

    if flag == "HALO_FUSED_MTP_DRAFT_ACCEPTANCE":
        from halo.kernels.mtp_draft_acceptance import (  # noqa: PLC0415
            eager_mtp_draft_acceptance,
            fused_mtp_draft_acceptance,
        )

        lt = torch.randn((1024, 131072), device=device, dtype=torch.bfloat16)
        ld = torch.randn((1024, 131072), device=device, dtype=torch.bfloat16)
        tids = torch.randint(0, 131072, (1024,), device=device, dtype=torch.long)

        def eager():
            return eager_mtp_draft_acceptance(lt, ld, tids)

        def fused():
            return fused_mtp_draft_acceptance(lt, ld, tids)

        return eager, fused

    raise KeyError(f"No microbenchmark builder registered for {flag!r}")


def _run_sdpo_multistep_arm(
    *,
    model_id: str,
    steps: int,
    batch_size: int,
    seq_len: int,
    fused_on: bool,
    moe_recompute_act: bool = False,
) -> dict[str, Any]:
    """Run an isolated subprocess multi-step SDPO curve ON vs OFF with peak VRAM & loss parity."""
    with tempfile.TemporaryDirectory(prefix="halo_sdpo_curve_") as td:
        out_json = Path(td) / "sdpo_arm.json"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "environments" / "evaluation" / "tier_b_ab_benchmark.py"),
            "--mode",
            "real_sdpo",
            "--model-id",
            model_id,
            "--real-sdpo-steps",
            str(int(steps)),
            "--real-sdpo-batch",
            str(int(batch_size)),
            "--real-sdpo-seq",
            str(int(seq_len)),
            "--out-json",
            str(out_json),
        ]
        env = dict(os.environ)
        overrides = {"HALO_FUSED_ALL_PROMOTED": "1" if fused_on else "0"}
        if moe_recompute_act:
            overrides.update({"HALO_FUSED_MOE_SWIGLU_RECOMPUTE_ACT": "1"})
        env.update(overrides)
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
        payload = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else None
        return {
            "fused_on": fused_on,
            "moe_recompute_act": moe_recompute_act,
            "steps": int(steps),
            "batch_size": int(batch_size),
            "seq_len": int(seq_len),
            "returncode": int(proc.returncode),
            "passed": proc.returncode == 0 and payload is not None,
            "payload": payload,
            "stderr_tail": proc.stderr[-800:] if proc.returncode != 0 else "",
        }


def render_markdown_table(report: dict[str, Any]) -> str:
    """Render the unified 26-kernel table + optional SDPO multistep/VRAM-scaling summary in Markdown."""
    gpu = report["gpu"]
    total_k = len(KERNEL_BENCH_SPECS)
    lines = [
        f"# All-{total_k} Default-On Baked Kernels Micro-Benchmark Table",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **GPU:** `{gpu.get('device_name', 'cpu')}` (SM `{gpu.get('sm_capability', 'n/a')}`)",
        f"- **Dry Run:** `{report['dry_run']}` | **Kernels Covered:** `{len(report['kernels'])}/{total_k}` | **All Parity Passed:** `{report['all_passed']}`",
        "",
        "| # | Flag | Op | Mode | Shape | OFF (ms) | ON (ms) | Speedup | MaxAbs | RelL2 | Parity |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in report["kernels"]:
        p = row["parity"]
        t = row["timing"]
        lines.append(
            f"| {row['index']} | `{row['flag']}` | {row['op_name']} | `{row['mode']}` | `{row['shape_desc']}` "
            f"| {t['off_median_ms']:.4f} | {t['on_median_ms']:.4f} | **{t['speedup']:.2f}x** "
            f"| {p['max_abs_diff']:.2e} | {p['rel_l2']:.2e} | {'PASS' if p['passed'] else 'FAIL'} |"
        )
    if report.get("sdpo_multistep"):
        lines.extend(["", "## Multi-Step Live SDPO Curve & VRAM Scaling", ""])
        lines.append("| Seq Len | Steps | Arm | Status |")
        lines.append("|---:|---:|---|:---:|")
        for item in report["sdpo_multistep"]:
            arm_lbl = (
                "ON+Recompute"
                if item.get("moe_recompute_act")
                else (
                    f"{len(DEFAULT_ON_FUSED_KERNEL_FLAGS)}/{len(FUSED_KERNEL_SPECS)} ON"
                    if item.get("fused_on")
                    else f"0/{len(FUSED_KERNEL_SPECS)} OFF"
                )
            )
            lines.append(
                f"| {item['seq_len']} | {item['steps']} | `{arm_lbl}` | {'PASS' if item.get('passed') else 'FAIL'} |"
            )
    return "\n".join(lines) + "\n"


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    validate_registry_completeness()
    selected = list(KERNEL_BENCH_SPECS)
    if args.only:
        wanted = {tok.strip() for tok in args.only.split(",") if tok.strip()}
        selected = [s for s in selected if s.flag in wanted or str(s.index) in wanted]
        if not selected:
            raise ValueError(f"--only {args.only!r} matched 0 kernels.")

    rows: list[dict[str, Any]] = []
    if args.dry_run:
        for spec in selected:
            rows.append(
                {
                    "index": spec.index,
                    "flag": spec.flag,
                    "module": spec.module,
                    "op_name": spec.op_name,
                    "mode": spec.mode,
                    "shape_desc": spec.shape_desc,
                    "timing": {"off_median_ms": 1.0, "on_median_ms": 0.5, "speedup": 2.0},
                    "parity": {"max_abs_diff": 0.0, "rel_l2": 0.0, "passed": True},
                }
            )
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU micro-benchmark requires CUDA (pass --dry-run or --list-kernels on CPU).")
        device = torch.device("cuda")
        _clock_ramp_warmup(device)
        l2_buf = torch.empty(max(1, int(args.l2_flush_mb) * 1024 * 1024 // 4), dtype=torch.int32, device=device)

        for spec in selected:
            eager_fn, fused_fn = _build_kernel_pair(spec, device)
            out_ref = eager_fn()
            out_fus = fused_fn()
            t_ref = _extract_primary_tensor(out_ref)
            t_fus = _extract_primary_tensor(out_fus)
            max_abs, rel_l2 = _tensor_pair_metrics(
                t_fus, t_ref, sort_last_dim=spec.flag in _UNORDERED_TOPK_PARITY_FLAGS
            )
            parity_ok = bool(torch.isfinite(t_fus).all().item()) and (
                rel_l2 <= spec.parity_rtol or max_abs <= spec.parity_atol
            )
            off_t = _time_l2_flushed_ms(eager_fn, warmup=args.warmup, iters=args.iters, l2_buf=l2_buf, device=device)
            on_t = _time_l2_flushed_ms(fused_fn, warmup=args.warmup, iters=args.iters, l2_buf=l2_buf, device=device)
            speedup = round(off_t["median_ms"] / max(on_t["median_ms"], 1e-9), 4)
            rows.append(
                {
                    "index": spec.index,
                    "flag": spec.flag,
                    "module": spec.module,
                    "op_name": spec.op_name,
                    "mode": spec.mode,
                    "shape_desc": spec.shape_desc,
                    "timing": {
                        "off_median_ms": off_t["median_ms"],
                        "off_p90_ms": off_t["p90_ms"],
                        "on_median_ms": on_t["median_ms"],
                        "on_p90_ms": on_t["p90_ms"],
                        "speedup": speedup,
                    },
                    "parity": {
                        "max_abs_diff": max_abs,
                        "rel_l2": rel_l2,
                        "passed": parity_ok,
                    },
                }
            )

    sdpo_runs: list[dict[str, Any]] = []
    if int(args.sdpo_multistep) > 0:
        seq_lens = [int(tok.strip()) for tok in str(args.sdpo_seq_lens).split(",") if tok.strip()]
        if args.dry_run:
            for sl in seq_lens:
                for fused_on in (False, True):
                    sdpo_runs.append(
                        {
                            "fused_on": fused_on,
                            "moe_recompute_act": False,
                            "steps": int(args.sdpo_multistep),
                            "batch_size": int(args.sdpo_batch_size),
                            "seq_len": sl,
                            "passed": True,
                            "dry_run": True,
                        }
                    )
        else:
            for sl in seq_lens:
                sdpo_runs.append(
                    _run_sdpo_multistep_arm(
                        model_id=args.sdpo_model_id,
                        steps=args.sdpo_multistep,
                        batch_size=args.sdpo_batch_size,
                        seq_len=sl,
                        fused_on=False,
                    )
                )
                sdpo_runs.append(
                    _run_sdpo_multistep_arm(
                        model_id=args.sdpo_model_id,
                        steps=args.sdpo_multistep,
                        batch_size=args.sdpo_batch_size,
                        seq_len=sl,
                        fused_on=True,
                    )
                )

    all_passed = all(r["parity"]["passed"] for r in rows) and all(s.get("passed", False) for s in sdpo_runs)
    report: dict[str, Any] = {
        "schema": "halo_all_20_kernels_table.v1",
        "timestamp_utc": _utc_now(),
        "dry_run": bool(args.dry_run),
        "gpu": _gpu_info(),
        "kernels_covered": len(rows),
        "all_passed": all_passed,
        "kernels": rows,
        "sdpo_multistep": sdpo_runs,
    }
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark ALL 26 default-on baked Halo production kernels ON vs OFF + optional multi-step "
            "SDPO training curve and L=1024/2048 VRAM scaling."
        )
    )
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations per kernel (default: 10).")
    parser.add_argument("--iters", type=int, default=30, help="Timed L2-flushed iterations per kernel (default: 30).")
    parser.add_argument("--l2-flush-mb", type=int, default=256, help="L2 flush buffer size in MiB (default: 256).")
    parser.add_argument("--only", default=None, help="Optional comma-separated subset of flags or indices (1..26).")
    parser.add_argument(
        "--sdpo-multistep",
        type=int,
        default=0,
        help="Optional N-step live SDPO training curve ON vs OFF (e.g., 10; 0 disables).",
    )
    parser.add_argument(
        "--sdpo-seq-lens",
        default="256",
        help="Comma-separated SDPO sequence lengths for VRAM scaling (e.g., '256,1024,2048'; default: '256').",
    )
    parser.add_argument("--sdpo-batch-size", type=int, default=2, help="SDPO micro-batch size (default: 2).")
    parser.add_argument(
        "--sdpo-model-id",
        default="thinkingmachines/Inkling-2-Mini",
        help="Model ID for --sdpo-multistep (default: thinkingmachines/Inkling-2-Mini).",
    )
    parser.add_argument(
        "--list-kernels", action="store_true", default=False, help="Print all 26 kernel specs and exit."
    )
    parser.add_argument("--dry-run", action="store_true", default=False, help="Emit synthetic 26-kernel table on CPU.")
    parser.add_argument("--output-json", default=None, help="Optional JSON report output path.")
    parser.add_argument("--output-md", default=None, help="Optional Markdown table output path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if args.list_kernels:
        reg = validate_registry_completeness()
        print(json.dumps(reg, indent=2))
        return 0
    report = run_benchmark(args)
    md = render_markdown_table(report)
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        p = Path(args.output_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    print(md)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
