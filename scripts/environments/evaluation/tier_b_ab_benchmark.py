#!/usr/bin/env python
"""Reproducible Tier-B end-to-end A/B benchmark harness (`flag=0` vs `flag=1`) for promoted Inkling-2 Triton kernels.

Covers four verification tiers:
1. ``micro``: CUDA kernel parity, autograd gradient parity, heavy-tail ``seed=42017`` zero-flip verification,
   peak HBM delta, and L2-flushed speedup vs eager and ``torch.compile`` for both Inkling-2 Top-K Router
   (``HALO_FUSED_TOPK_ROUTER``) and Vocab-Summed Distillation Divergences (``HALO_FUSED_DISTILLATION_DIVERGENCES``).
2. ``sdpo``: Real Halo ``token_divergence`` chunked forward+backward A/B (``HALO_FUSED_DISTILLATION_DIVERGENCES=0``
   vs ``1``) at Inkling-2-Mini shapes (``[1, 1024, 200058]`` bf16).
3. ``decode``: Isolated subprocess Inkling-2-Mini greedy decode throughput and bitwise token-ID parity A/B
   (``HALO_FUSED_TOPK_ROUTER=0`` vs ``1``) via ``load_local_hf_model_and_tokenizer(..., fast_decode="triton_gather_mm")``.
4. ``sft``: Interleaved Tier-B 1-GPU training A/B via ``scripts/benchmarks/reference/compare.py measure``
   evaluating throughput, peak VRAM, and official judging gates (``batch_digests``, ``step1_loss < 1.0%``,
   ``loss_mean < 0.5%``).
"""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import logging
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger(__name__)

# Environment flags under test (catalogued in agent-docs/reference/configuration-reference.md).
ENV_FUSED_TOPK_ROUTER = "HALO_FUSED_TOPK_ROUTER"
ENV_FUSED_DISTILLATION_DIVERGENCES = "HALO_FUSED_DISTILLATION_DIVERGENCES"

# Official Tier-B SFT judging gate thresholds (matching scripts/benchmarks/reference/judging.py).
STEP1_LOSS_DRIFT_LIMIT_PCT = 1.0
LOSS_MEAN_DRIFT_LIMIT_PCT = 0.5
LOSS_BAND_FROM_STEP = 2

# Default deterministic prompts for Inkling-2-Mini decode A/B parity & throughput.
DEFAULT_DECODE_PROMPTS: tuple[str, ...] = (
    "Explain why online two-pass log-sum-exp tiling avoids materializing full vocabulary planes in fp32.",
    "Write a concise Python function that computes top-k expert routing weights with sigmoid activation and renormalization.",
    "Summarize the difference between reverse KL divergence and generalized Jensen-Shannon divergence for distillation.",
    "List three concrete checks required to prove numerical parity between a fused Triton kernel and an eager PyTorch reference.",
)

MODES: tuple[str, ...] = ("micro", "sdpo", "real_sdpo", "decode", "sft", "all")


# ---------------------------------------------------------------------------
# Generic Helpers (Timing, Signature Binding, Stats, Report Formatting)
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected at least one positive integer, got {raw!r}")
    return vals


def _require_cuda(mode: str) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"Mode {mode!r} requires a CUDA GPU (pass --dry-run to validate CLI and report generation on CPU)."
        )


def _gpu_metadata() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False, "device_name": "cpu", "torch_version": torch.__version__}
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    return {
        "cuda_available": True,
        "device_name": props.name,
        "total_memory_gib": round(props.total_memory / (1024**3), 2),
        "sm_capability": f"{props.major}.{props.minor}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def _relative_l2(cand: torch.Tensor, ref: torch.Tensor) -> float:
    cf = cand.detach().float()
    rf = ref.detach().float()
    denom = float(torch.linalg.vector_norm(rf).item())
    num = float(torch.linalg.vector_norm(cf - rf).item())
    if denom <= 1e-12:
        return num
    return num / denom


def _max_abs_diff(cand: torch.Tensor, ref: torch.Tensor) -> float:
    return float((cand.detach().float() - ref.detach().float()).abs().max().item())


def _safe_ratio(numer: float, denom: float) -> float:
    if denom <= 0.0:
        return 0.0
    return numer / denom


def _rel_drift_pct(head: float, base: float) -> float:
    denom = max(abs(base), 1e-12)
    return 100.0 * abs(head - base) / denom


def _benchmark_l2_flushed_ms(
    fn: Callable[[], Any],
    *,
    warmup: int,
    iters: int,
    l2_flush_buf: torch.Tensor,
) -> dict[str, float]:
    """Measure median & p90 GPU latency (ms) with explicit L2 cache flush before every timed iteration."""
    for _ in range(max(1, warmup)):
        fn()
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(max(1, iters)):
        l2_flush_buf.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(float(start.elapsed_time(end)))

    times_ms.sort()
    p90_idx = min(len(times_ms) - 1, max(0, int(math.ceil(0.9 * len(times_ms))) - 1))
    return {
        "median_ms": round(float(statistics.median(times_ms)), 6),
        "p90_ms": round(float(times_ms[p90_idx]), 6),
        "min_ms": round(float(times_ms[0]), 6),
    }


def _call_fused_router(
    fused_fn: Callable[..., Any],
    logits: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int,
    routed_scaling_factor: float,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invoke ``fused_sigmoid_topk_renormalize`` cleanly across minor parameter-name variations."""
    sig = inspect.signature(fused_fn)
    params = list(sig.parameters.values())
    param_names = {p.name for p in params}
    kwargs: dict[str, Any] = {}
    if "top_k" in param_names:
        kwargs["top_k"] = top_k
    elif "k" in param_names:
        kwargs["k"] = top_k
    if "routed_scaling_factor" in param_names:
        kwargs["routed_scaling_factor"] = routed_scaling_factor
    elif "scaling_factor" in param_names:
        kwargs["scaling_factor"] = routed_scaling_factor
    elif "scale" in param_names:
        kwargs["scale"] = routed_scaling_factor
    if "eps" in param_names:
        kwargs["eps"] = eps
    elif "norm_eps" in param_names:
        kwargs["norm_eps"] = eps

    out = fused_fn(logits, bias, **kwargs) if kwargs else fused_fn(logits, bias, top_k, routed_scaling_factor, eps)
    if isinstance(out, tuple) and len(out) == 3:
        _, weights, indices = out
        return weights, indices
    if isinstance(out, tuple) and len(out) == 2:
        weights, indices = out
        return weights, indices
    raise RuntimeError(f"Unexpected return structure from fused_sigmoid_topk_renormalize: {type(out).__name__}")


def _call_fused_jsd(
    fused_fn: Callable[..., torch.Tensor],
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
    jsd_beta: float,
) -> torch.Tensor:
    """Invoke ``fused_generalized_jsd_vocab_sum`` cleanly whether beta kwarg is ``jsd_beta`` or ``beta``."""
    params = inspect.signature(fused_fn).parameters
    if "jsd_beta" in params:
        return fused_fn(student_logits, teacher_logits, temperature, jsd_beta=jsd_beta)
    if "beta" in params:
        return fused_fn(student_logits, teacher_logits, temperature, beta=jsd_beta)
    return fused_fn(student_logits, teacher_logits, temperature, jsd_beta)


def _count_router_index_flips(cand_indices: torch.Tensor, ref_indices: torch.Tensor) -> dict[str, int]:
    """Compare selected top-k expert sets per row (order-invariant since ``sorted=False``) and exact slots."""
    c_sorted = torch.sort(cand_indices.detach().to(torch.int64), dim=-1).values
    r_sorted = torch.sort(ref_indices.detach().to(torch.int64), dim=-1).values
    set_mismatch_elems = int((c_sorted != r_sorted).sum().item())
    set_mismatch_rows = int((c_sorted != r_sorted).any(dim=-1).sum().item())
    exact_slot_mismatch = int(
        (cand_indices.detach().to(torch.int64) != ref_indices.detach().to(torch.int64)).sum().item()
    )
    return {
        "index_set_flips": set_mismatch_elems,
        "rows_with_index_flip": set_mismatch_rows,
        "exact_slot_diffs": exact_slot_mismatch,
    }


def _eager_router_post_linear(
    logits: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int,
    routed_scaling_factor: float,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = torch.sigmoid(logits)
    indices = torch.topk(scores + bias, top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + eps)
    return weights * routed_scaling_factor, indices


def _eager_full_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int,
    routed_scaling_factor: float,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = hidden_states.float().reshape(-1, weight.shape[-1])
    logits = F.linear(flat, weight.float())
    weights, indices = _eager_router_post_linear(
        logits, bias, top_k=top_k, routed_scaling_factor=routed_scaling_factor, eps=eps
    )
    return logits, weights, indices


# ---------------------------------------------------------------------------
# Mode 1: Microbenchmark (CUDA Kernel Parity + Autograd + Heavy-Tail + L2 Speedup)
# ---------------------------------------------------------------------------


def run_micro_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run CUDA kernel parity, autograd parity, heavy-tail ``seed=42017``, and L2-flushed speedups."""
    if args.dry_run:
        return _dry_run_micro_payload(args)

    _require_cuda("micro")
    from halo.environments.tasks.kernelforge.zygote_verifier import _perturb_tensor_for_case  # noqa: PLC0415
    from halo.kernels.distillation_divergences import (  # noqa: PLC0415
        fused_generalized_jsd_vocab_sum,
        fused_reverse_kl_vocab_sum,
    )
    from halo.kernels.inkling2_topk_router import fused_sigmoid_topk_renormalize  # noqa: PLC0415
    from halo.trainers.distillation.divergences import generalized_jsd_loss, reverse_kl_loss  # noqa: PLC0415

    device = torch.device("cuda")
    l2_elems = max(1, int(args.l2_flush_mb) * 1024 * 1024 // 4)
    l2_flush_buf = torch.empty(l2_elems, dtype=torch.int32, device=device)

    m_values = _parse_int_list(args.router_m_list)
    e_dim = int(args.router_e)
    k_val = int(args.router_k)
    h_dim = int(args.router_h)
    scale = float(args.router_scale)
    eps = 1e-20

    router_rows: list[dict[str, Any]] = []
    for m_val in m_values:
        gen = torch.Generator(device=device).manual_seed(1000 + m_val)
        x_base = torch.randn((m_val, h_dim), device=device, dtype=torch.bfloat16, generator=gen)
        w_base = torch.randn((e_dim, h_dim), device=device, dtype=torch.bfloat16, generator=gen) * 0.02
        b_base = torch.randn((e_dim,), device=device, dtype=torch.float32, generator=gen) * 0.01

        # Forward + backward parity on full F.linear + router
        x_ref = x_base.detach().clone().requires_grad_(True)
        w_ref = w_base.detach().clone().requires_grad_(True)
        logits_ref, weights_ref, indices_ref = _eager_full_router(
            x_ref, w_ref, b_base, top_k=k_val, routed_scaling_factor=scale, eps=eps
        )
        grad_w_out = torch.randn_like(weights_ref)
        grad_l_out = torch.randn_like(logits_ref)
        (weights_ref * grad_w_out).sum().add((logits_ref * grad_l_out).sum()).backward()

        x_fus = x_base.detach().clone().requires_grad_(True)
        w_fus = w_base.detach().clone().requires_grad_(True)
        logits_fus = F.linear(x_fus.float(), w_fus.float())
        weights_fus, indices_fus = _call_fused_router(
            fused_sigmoid_topk_renormalize,
            logits_fus,
            b_base,
            top_k=k_val,
            routed_scaling_factor=scale,
            eps=eps,
        )
        # Align weights by sorted expert index for order-independent comparison if unsorted slots differ.
        order_ref = torch.argsort(indices_ref, dim=-1)
        order_fus = torch.argsort(indices_fus, dim=-1)
        w_ref_sorted = weights_ref.gather(1, order_ref)
        w_fus_sorted = weights_fus.gather(1, order_fus)
        # Backprop using matching per-expert upstream gradient so dx/dw compare apples-to-apples.
        inv_order_fus = torch.argsort(order_fus, dim=-1)
        grad_w_sorted = grad_w_out.gather(1, order_ref)
        grad_w_fus = grad_w_sorted.gather(1, inv_order_fus)
        (weights_fus * grad_w_fus).sum().add((logits_fus * grad_l_out).sum()).backward()

        flips = _count_router_index_flips(indices_fus, indices_ref)
        fwd_w_max_abs = _max_abs_diff(w_fus_sorted, w_ref_sorted)
        fwd_w_rel_l2 = _relative_l2(w_fus_sorted, w_ref_sorted)
        dx_max_abs = _max_abs_diff(x_fus.grad, x_ref.grad)
        dx_rel_l2 = _relative_l2(x_fus.grad, x_ref.grad)
        dw_max_abs = _max_abs_diff(w_fus.grad, w_ref.grad)
        dw_rel_l2 = _relative_l2(w_fus.grad, w_ref.grad)

        # Timing: forward-only and forward+backward (full F.linear + router)
        def _eager_fwd(x=x_base, w=w_base, b=b_base):
            with torch.no_grad():
                return _eager_full_router(x, w, b, top_k=k_val, routed_scaling_factor=scale, eps=eps)

        def _fused_fwd(x=x_base, w=w_base, b=b_base):
            with torch.no_grad():
                lg = F.linear(x.float(), w.float())
                return _call_fused_router(
                    fused_sigmoid_topk_renormalize, lg, b, top_k=k_val, routed_scaling_factor=scale, eps=eps
                )

        def _eager_fb(x=x_base, w=w_base, b=b_base, gw=grad_w_out):
            xl = x.detach().requires_grad_(True)
            wl = w.detach().requires_grad_(True)
            _, wt, _ = _eager_full_router(xl, wl, b, top_k=k_val, routed_scaling_factor=scale, eps=eps)
            wt.backward(gw)

        def _fused_fb(x=x_base, w=w_base, b=b_base, gw=grad_w_out):
            xl = x.detach().requires_grad_(True)
            wl = w.detach().requires_grad_(True)
            lg = F.linear(xl.float(), wl.float())
            wt, _ = _call_fused_router(
                fused_sigmoid_topk_renormalize, lg, b, top_k=k_val, routed_scaling_factor=scale, eps=eps
            )
            wt.backward(gw)

        eager_fwd_t = _benchmark_l2_flushed_ms(
            _eager_fwd, warmup=args.micro_warmup, iters=args.micro_iters, l2_flush_buf=l2_flush_buf
        )
        fused_fwd_t = _benchmark_l2_flushed_ms(
            _fused_fwd, warmup=args.micro_warmup, iters=args.micro_iters, l2_flush_buf=l2_flush_buf
        )
        eager_fb_t = _benchmark_l2_flushed_ms(
            _eager_fb, warmup=args.micro_warmup, iters=args.micro_iters, l2_flush_buf=l2_flush_buf
        )
        fused_fb_t = _benchmark_l2_flushed_ms(
            _fused_fb, warmup=args.micro_warmup, iters=args.micro_iters, l2_flush_buf=l2_flush_buf
        )

        compile_fwd_ms: float | None = None
        compile_fb_ms: float | None = None
        if not args.skip_compile:
            compiled_router = torch.compile(
                functools.partial(_eager_full_router, top_k=k_val, routed_scaling_factor=scale, eps=eps),
                mode="max-autotune-no-cudagraphs",
            )

            def _compile_fwd(x=x_base, w=w_base, b=b_base, cr=compiled_router):
                with torch.no_grad():
                    return cr(x, w, b)

            def _compile_fb(x=x_base, w=w_base, b=b_base, gw=grad_w_out, cr=compiled_router):
                xl = x.detach().requires_grad_(True)
                wl = w.detach().requires_grad_(True)
                _, wt, _ = cr(xl, wl, b)
                wt.backward(gw)

            compile_fwd_ms = _benchmark_l2_flushed_ms(
                _compile_fwd, warmup=args.micro_warmup, iters=args.micro_iters, l2_flush_buf=l2_flush_buf
            )["median_ms"]
            compile_fb_ms = _benchmark_l2_flushed_ms(
                _compile_fb, warmup=args.micro_warmup, iters=args.micro_iters, l2_flush_buf=l2_flush_buf
            )["median_ms"]

        router_rows.append(
            {
                "M": m_val,
                "E": e_dim,
                "K": k_val,
                "H": h_dim,
                "parity": {
                    **flips,
                    "weights_max_abs_diff": fwd_w_max_abs,
                    "weights_rel_l2": fwd_w_rel_l2,
                    "dx_max_abs_diff": dx_max_abs,
                    "dx_rel_l2": dx_rel_l2,
                    "dw_max_abs_diff": dw_max_abs,
                    "dw_rel_l2": dw_rel_l2,
                    "passed": bool(flips["index_set_flips"] == 0 and fwd_w_rel_l2 < 1e-4 and dx_rel_l2 < 1e-3),
                },
                "timing_fwd_ms": {
                    "eager": eager_fwd_t["median_ms"],
                    "compile": compile_fwd_ms,
                    "fused": fused_fwd_t["median_ms"],
                    "speedup_vs_eager": round(_safe_ratio(eager_fwd_t["median_ms"], fused_fwd_t["median_ms"]), 4),
                    "speedup_vs_compile": (
                        round(_safe_ratio(compile_fwd_ms, fused_fwd_t["median_ms"]), 4)
                        if compile_fwd_ms is not None
                        else None
                    ),
                },
                "timing_fwd_bwd_ms": {
                    "eager": eager_fb_t["median_ms"],
                    "compile": compile_fb_ms,
                    "fused": fused_fb_t["median_ms"],
                    "speedup_vs_eager": round(_safe_ratio(eager_fb_t["median_ms"], fused_fb_t["median_ms"]), 4),
                    "speedup_vs_compile": (
                        round(_safe_ratio(compile_fb_ms, fused_fb_t["median_ms"]), 4)
                        if compile_fb_ms is not None
                        else None
                    ),
                },
            }
        )

    # Heavy-tail outlier stress test at seed=42017 (exact perturbation used by CUDAZygotePool verifier)
    ht_seed = int(args.heavy_tail_seed)
    ht_m = max(m_values)
    g_ht = torch.Generator(device=device).manual_seed(ht_seed)
    ht_x_raw = torch.randn((ht_m, h_dim), device=device, dtype=torch.bfloat16, generator=g_ht)
    ht_w_raw = torch.randn((e_dim, h_dim), device=device, dtype=torch.bfloat16, generator=g_ht) * 0.02
    ht_b_raw = torch.randn((e_dim,), device=device, dtype=torch.float32, generator=g_ht) * 0.01
    ht_x = _perturb_tensor_for_case(ht_x_raw, 2, ht_seed)
    ht_w = _perturb_tensor_for_case(ht_w_raw, 2, ht_seed)
    ht_b = _perturb_tensor_for_case(ht_b_raw, 2, ht_seed)

    with torch.no_grad():
        _, ht_w_ref, ht_idx_ref = _eager_full_router(
            ht_x, ht_w, ht_b, top_k=k_val, routed_scaling_factor=scale, eps=eps
        )
        ht_lg_fus = F.linear(ht_x.float(), ht_w.float())
        ht_w_fus, ht_idx_fus = _call_fused_router(
            fused_sigmoid_topk_renormalize, ht_lg_fus, ht_b, top_k=k_val, routed_scaling_factor=scale, eps=eps
        )
    ht_flips = _count_router_index_flips(ht_idx_fus, ht_idx_ref)
    ht_ord_ref = torch.argsort(ht_idx_ref, dim=-1)
    ht_ord_fus = torch.argsort(ht_idx_fus, dim=-1)
    ht_w_max_abs = _max_abs_diff(ht_w_fus.gather(1, ht_ord_fus), ht_w_ref.gather(1, ht_ord_ref))
    heavy_tail_report = {
        "seed": ht_seed,
        "M": ht_m,
        "E": e_dim,
        "K": k_val,
        "H": h_dim,
        **ht_flips,
        "weights_max_abs_diff": ht_w_max_abs,
        "all_finite": bool(torch.isfinite(ht_w_fus).all().item()),
        "passed": bool(ht_flips["index_set_flips"] == 0 and torch.isfinite(ht_w_fus).all().item()),
    }

    # Distillation divergences microbenchmark at Inkling-2-Mini real vocab size (V=200058, R=256, bf16)
    div_r = int(args.div_rows)
    div_v = int(args.div_vocab)
    div_temp = float(args.div_temperature)
    div_beta = float(args.div_jsd_beta)

    g_div = torch.Generator(device=device).manual_seed(2026)
    s_logits_base = torch.randn((div_r, div_v), device=device, dtype=torch.bfloat16, generator=g_div)
    t_logits_base = torch.randn((div_r, div_v), device=device, dtype=torch.bfloat16, generator=g_div)

    divergence_specs: list[
        tuple[
            str,
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        ]
    ] = [
        (
            "reverse_kl",
            lambda s, t: reverse_kl_loss(s, t, div_temp).sum(-1),
            lambda s, t: fused_reverse_kl_vocab_sum(s, t, div_temp),
        ),
        (
            "generalized_jsd",
            lambda s, t: generalized_jsd_loss(s, t, div_temp, jsd_beta=div_beta).sum(-1),
            lambda s, t: _call_fused_jsd(fused_generalized_jsd_vocab_sum, s, t, div_temp, div_beta),
        ),
    ]

    div_rows: list[dict[str, Any]] = []
    for div_name, eager_fn, fused_fn in divergence_specs:
        # Forward + backward parity + peak HBM allocated measurement
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        base_alloc_eager = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        s_ref = s_logits_base.detach().clone().requires_grad_(True)
        out_ref = eager_fn(s_ref, t_logits_base)
        grad_out = torch.randn_like(out_ref)
        out_ref.backward(grad_out)
        torch.cuda.synchronize()
        eager_peak_delta_mib = (torch.cuda.max_memory_allocated(device) - base_alloc_eager) / (1024**2)
        ref_out_snap = out_ref.detach().clone()
        ref_grad_snap = s_ref.grad.detach().clone()
        del s_ref, out_ref

        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        base_alloc_fused = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        s_fus = s_logits_base.detach().clone().requires_grad_(True)
        out_fus = fused_fn(s_fus, t_logits_base)
        out_fus.backward(grad_out)
        torch.cuda.synchronize()
        fused_peak_delta_mib = (torch.cuda.max_memory_allocated(device) - base_alloc_fused) / (1024**2)
        fus_out_snap = out_fus.detach().clone()
        fus_grad_snap = s_fus.grad.detach().clone()
        del s_fus, out_fus

        loss_max_abs = _max_abs_diff(fus_out_snap, ref_out_snap)
        loss_rel_l2 = _relative_l2(fus_out_snap, ref_out_snap)
        grad_max_abs = _max_abs_diff(fus_grad_snap, ref_grad_snap)
        grad_rel_l2 = _relative_l2(fus_grad_snap, ref_grad_snap)
        del ref_out_snap, ref_grad_snap, fus_out_snap, fus_grad_snap

        def _div_eager_fb(ef=eager_fn, go=grad_out):
            sl = s_logits_base.detach().requires_grad_(True)
            ef(sl, t_logits_base).backward(go)

        def _div_fused_fb(ff=fused_fn, go=grad_out):
            sl = s_logits_base.detach().requires_grad_(True)
            ff(sl, t_logits_base).backward(go)

        eager_fb_t = _benchmark_l2_flushed_ms(
            _div_eager_fb, warmup=args.micro_warmup, iters=args.micro_iters, l2_flush_buf=l2_flush_buf
        )
        fused_fb_t = _benchmark_l2_flushed_ms(
            _div_fused_fb, warmup=args.micro_warmup, iters=args.micro_iters, l2_flush_buf=l2_flush_buf
        )

        compile_fb_ms = None
        if not args.skip_compile:
            compiled_div = torch.compile(eager_fn, mode="max-autotune-no-cudagraphs")

            def _div_compile_fb(cf=compiled_div, go=grad_out):
                sl = s_logits_base.detach().requires_grad_(True)
                cf(sl, t_logits_base).backward(go)

            compile_fb_ms = _benchmark_l2_flushed_ms(
                _div_compile_fb, warmup=args.micro_warmup, iters=args.micro_iters, l2_flush_buf=l2_flush_buf
            )["median_ms"]

        div_rows.append(
            {
                "divergence": div_name,
                "R": div_r,
                "V": div_v,
                "dtype": "bfloat16",
                "temperature": div_temp,
                "jsd_beta": div_beta if div_name == "generalized_jsd" else None,
                "parity": {
                    "loss_max_abs_diff": loss_max_abs,
                    "loss_rel_l2": loss_rel_l2,
                    "grad_max_abs_diff": grad_max_abs,
                    "grad_rel_l2": grad_rel_l2,
                    "passed": bool(loss_rel_l2 < 1e-3 and grad_rel_l2 < 5e-3),
                },
                "hbm_mib": {
                    "eager_delta_mib": round(eager_peak_delta_mib, 2),
                    "fused_delta_mib": round(fused_peak_delta_mib, 2),
                    "saved_mib": round(eager_peak_delta_mib - fused_peak_delta_mib, 2),
                },
                "timing_fwd_bwd_ms": {
                    "eager": eager_fb_t["median_ms"],
                    "compile": compile_fb_ms,
                    "fused": fused_fb_t["median_ms"],
                    "speedup_vs_eager": round(_safe_ratio(eager_fb_t["median_ms"], fused_fb_t["median_ms"]), 4),
                    "speedup_vs_compile": (
                        round(_safe_ratio(compile_fb_ms, fused_fb_t["median_ms"]), 4)
                        if compile_fb_ms is not None
                        else None
                    ),
                },
            }
        )

    all_passed = (
        all(r["parity"]["passed"] for r in router_rows)
        and heavy_tail_report["passed"]
        and all(d["parity"]["passed"] for d in div_rows)
    )
    return {
        "dry_run": False,
        "passed": all_passed,
        "router": router_rows,
        "router_heavy_tail_42017": heavy_tail_report,
        "distillation_divergences": div_rows,
    }


def _dry_run_micro_payload(args: argparse.Namespace) -> dict[str, Any]:
    m_values = _parse_int_list(args.router_m_list)
    router_rows = [
        {
            "M": m_val,
            "E": int(args.router_e),
            "K": int(args.router_k),
            "H": int(args.router_h),
            "parity": {
                "index_set_flips": 0,
                "rows_with_index_flip": 0,
                "exact_slot_diffs": 0,
                "weights_max_abs_diff": 0.0,
                "weights_rel_l2": 0.0,
                "dx_max_abs_diff": 0.0,
                "dx_rel_l2": 0.0,
                "dw_max_abs_diff": 0.0,
                "dw_rel_l2": 0.0,
                "passed": True,
            },
            "timing_fwd_ms": {
                "eager": 0.25,
                "compile": None if args.skip_compile else 0.14,
                "fused": 0.10,
                "speedup_vs_eager": 2.5,
                "speedup_vs_compile": None if args.skip_compile else 1.4,
            },
            "timing_fwd_bwd_ms": {
                "eager": 0.50,
                "compile": None if args.skip_compile else 0.28,
                "fused": 0.20,
                "speedup_vs_eager": 2.5,
                "speedup_vs_compile": None if args.skip_compile else 1.4,
            },
        }
        for m_val in m_values
    ]
    heavy_tail_report = {
        "seed": int(args.heavy_tail_seed),
        "M": max(m_values),
        "E": int(args.router_e),
        "K": int(args.router_k),
        "H": int(args.router_h),
        "index_set_flips": 0,
        "rows_with_index_flip": 0,
        "exact_slot_diffs": 0,
        "weights_max_abs_diff": 0.0,
        "all_finite": True,
        "passed": True,
    }
    div_rows = [
        {
            "divergence": name,
            "R": int(args.div_rows),
            "V": int(args.div_vocab),
            "dtype": "bfloat16",
            "temperature": float(args.div_temperature),
            "jsd_beta": float(args.div_jsd_beta) if name == "generalized_jsd" else None,
            "parity": {
                "loss_max_abs_diff": 1.2e-5,
                "loss_rel_l2": 2.0e-6,
                "grad_max_abs_diff": 3.5e-5,
                "grad_rel_l2": 4.0e-5,
                "passed": True,
            },
            "hbm_mib": {"eager_delta_mib": 1220.0, "fused_delta_mib": 196.0, "saved_mib": 1024.0},
            "timing_fwd_bwd_ms": {
                "eager": 8.4,
                "compile": None if args.skip_compile else 5.1,
                "fused": 2.1,
                "speedup_vs_eager": 4.0,
                "speedup_vs_compile": None if args.skip_compile else 2.4286,
            },
        }
        for name in ("reverse_kl", "generalized_jsd")
    ]
    return {
        "dry_run": True,
        "passed": True,
        "router": router_rows,
        "router_heavy_tail_42017": heavy_tail_report,
        "distillation_divergences": div_rows,
    }


# ---------------------------------------------------------------------------
# Mode 2: SDPO (Real Halo token_divergence / _vocab_summed_divergence A/B)
# ---------------------------------------------------------------------------


def _sdpo_worker(payload_path: Path) -> int:
    """Isolated worker measuring Halo ``token_divergence`` with the inherited env flag."""
    cfg = json.loads(payload_path.read_text(encoding="utf-8"))
    out_json = Path(cfg["out_json"])
    tensors_pt = Path(cfg["tensors_pt"])

    from halo.trainers.distillation.divergences import (  # noqa: PLC0415
        generalized_jsd_loss,
        reverse_kl_loss,
        token_divergence,
    )

    device = torch.device("cuda")
    batch = int(cfg["batch"])
    seq = int(cfg["seq"])
    vocab = int(cfg["vocab"])
    temp = float(cfg["temperature"])
    jsd_beta = float(cfg["jsd_beta"])
    warmup = int(cfg["warmup"])
    iters = int(cfg["iters"])

    gen = torch.Generator(device=device).manual_seed(int(cfg["seed"]))
    student_base = torch.randn((batch, seq, vocab), device=device, dtype=torch.bfloat16, generator=gen)
    teacher_base = torch.randn((batch, seq, vocab), device=device, dtype=torch.bfloat16, generator=gen)
    grad_out = torch.ones((batch, seq), device=device, dtype=torch.float32)

    loss_specs: list[tuple[str, Callable[..., torch.Tensor]]] = [
        ("reverse_kl_loss", reverse_kl_loss),
        ("generalized_jsd_loss", functools.partial(generalized_jsd_loss, jsd_beta=jsd_beta)),
    ]

    results: dict[str, Any] = {}
    saved_tensors: dict[str, torch.Tensor] = {}
    for name, fn in loss_specs:
        # Warmup
        for _ in range(max(1, warmup)):
            sl = student_base.detach().clone().requires_grad_(True)
            loss = token_divergence(fn, sl, teacher_base, temp)
            loss.backward(grad_out)
            del sl, loss
        torch.cuda.synchronize()

        # Peak VRAM + parity snapshot
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        sl = student_base.detach().clone().requires_grad_(True)
        loss = token_divergence(fn, sl, teacher_base, temp)
        loss.backward(grad_out)
        torch.cuda.synchronize()
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
        saved_tensors[f"{name}_loss"] = loss.detach().float().cpu()
        # Keep a deterministic strided slice + full norm stats to stay compact in /tmp while verifying exact grad diff.
        saved_tensors[f"{name}_grad"] = sl.grad.detach().float().cpu()
        del sl, loss

        # Timed iterations
        times_ms: list[float] = []
        for _ in range(max(1, iters)):
            sl = student_base.detach().clone().requires_grad_(True)
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            loss = token_divergence(fn, sl, teacher_base, temp)
            loss.backward(grad_out)
            e_ev.record()
            torch.cuda.synchronize()
            times_ms.append(float(s_ev.elapsed_time(e_ev)))
            del sl, loss

        results[name] = {
            "median_ms": round(float(statistics.median(times_ms)), 4),
            "peak_vram_mib": round(float(peak_mib), 2),
        }

    torch.save(saved_tensors, tensors_pt)
    out_json.write_text(
        json.dumps(
            {
                "env_flag": os.environ.get(ENV_FUSED_DISTILLATION_DIVERGENCES, "1"),
                "shape": [batch, seq, vocab],
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


def _spawn_internal_worker(
    worker_kind: str, payload: Mapping[str, Any], env_overrides: Mapping[str, str]
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"tier_b_{worker_kind}_") as tmp:
        tmp_dir = Path(tmp)
        payload_path = tmp_dir / "payload.json"
        out_json = tmp_dir / "out.json"
        full_payload = {**payload, "out_json": str(out_json)}
        payload_path.write_text(json.dumps(full_payload, indent=2) + "\n", encoding="utf-8")
        env = {**os.environ, **env_overrides, "PYTHONPATH": str(REPO_ROOT)}
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_worker",
            worker_kind,
            "--_worker-payload-json",
            str(payload_path),
        ]
        proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Worker {worker_kind!r} failed (rc={proc.returncode}, env={dict(env_overrides)}):\n"
                f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )
        return json.loads(out_json.read_text(encoding="utf-8"))


def run_sdpo_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run real Halo ``token_divergence`` A/B (``HALO_FUSED_DISTILLATION_DIVERGENCES=0`` vs ``1``)."""
    if args.dry_run:
        return _dry_run_sdpo_payload(args)

    _require_cuda("sdpo")
    with tempfile.TemporaryDirectory(prefix="tier_b_sdpo_ab_") as tmp:
        tmp_dir = Path(tmp)
        base_pt = tmp_dir / "base.pt"
        fused_pt = tmp_dir / "fused.pt"
        common = {
            "batch": int(args.sdpo_batch),
            "seq": int(args.sdpo_seq),
            "vocab": int(args.sdpo_vocab),
            "temperature": float(args.sdpo_temperature),
            "jsd_beta": float(args.sdpo_jsd_beta),
            "warmup": int(args.sdpo_warmup),
            "iters": int(args.sdpo_iters),
            "seed": 42,
        }
        base_res = _spawn_internal_worker(
            "sdpo", {**common, "tensors_pt": str(base_pt)}, {ENV_FUSED_DISTILLATION_DIVERGENCES: "0"}
        )
        fused_res = _spawn_internal_worker(
            "sdpo", {**common, "tensors_pt": str(fused_pt)}, {ENV_FUSED_DISTILLATION_DIVERGENCES: "1"}
        )
        t_base = torch.load(base_pt, map_location="cpu", weights_only=True)
        t_fused = torch.load(fused_pt, map_location="cpu", weights_only=True)

    rows: list[dict[str, Any]] = []
    for name in ("reverse_kl_loss", "generalized_jsd_loss"):
        b_m = base_res["results"][name]
        f_m = fused_res["results"][name]
        max_loss_diff = _max_abs_diff(t_fused[f"{name}_loss"], t_base[f"{name}_loss"])
        loss_rel_l2 = _relative_l2(t_fused[f"{name}_loss"], t_base[f"{name}_loss"])
        max_grad_diff = _max_abs_diff(t_fused[f"{name}_grad"], t_base[f"{name}_grad"])
        grad_rel_l2 = _relative_l2(t_fused[f"{name}_grad"], t_base[f"{name}_grad"])
        rows.append(
            {
                "loss_fn": name,
                "shape": [int(args.sdpo_batch), int(args.sdpo_seq), int(args.sdpo_vocab)],
                "eager_ms": b_m["median_ms"],
                "fused_ms": f_m["median_ms"],
                "speedup": round(_safe_ratio(b_m["median_ms"], f_m["median_ms"]), 4),
                "eager_peak_vram_mib": b_m["peak_vram_mib"],
                "fused_peak_vram_mib": f_m["peak_vram_mib"],
                "peak_vram_saved_mib": round(b_m["peak_vram_mib"] - f_m["peak_vram_mib"], 2),
                "max_loss_diff": max_loss_diff,
                "loss_rel_l2": loss_rel_l2,
                "max_grad_diff": max_grad_diff,
                "grad_rel_l2": grad_rel_l2,
                "passed": bool(loss_rel_l2 < 1e-3 and grad_rel_l2 < 5e-3),
            }
        )
    return {
        "dry_run": False,
        "env_var": ENV_FUSED_DISTILLATION_DIVERGENCES,
        "passed": all(r["passed"] for r in rows),
        "divergences": rows,
    }


def _dry_run_sdpo_payload(args: argparse.Namespace) -> dict[str, Any]:
    shape = [int(args.sdpo_batch), int(args.sdpo_seq), int(args.sdpo_vocab)]
    rows = [
        {
            "loss_fn": "reverse_kl_loss",
            "shape": shape,
            "eager_ms": 34.2,
            "fused_ms": 9.5,
            "speedup": 3.6,
            "eager_peak_vram_mib": 2410.0,
            "fused_peak_vram_mib": 980.0,
            "peak_vram_saved_mib": 1430.0,
            "max_loss_diff": 2.1e-5,
            "loss_rel_l2": 3.0e-6,
            "max_grad_diff": 4.2e-5,
            "grad_rel_l2": 5.0e-5,
            "passed": True,
        },
        {
            "loss_fn": "generalized_jsd_loss",
            "shape": shape,
            "eager_ms": 48.6,
            "fused_ms": 12.1,
            "speedup": 4.0165,
            "eager_peak_vram_mib": 3180.0,
            "fused_peak_vram_mib": 990.0,
            "peak_vram_saved_mib": 2190.0,
            "max_loss_diff": 1.8e-5,
            "loss_rel_l2": 2.4e-6,
            "max_grad_diff": 3.9e-5,
            "grad_rel_l2": 4.5e-5,
            "passed": True,
        },
    ]
    return {
        "dry_run": True,
        "env_var": ENV_FUSED_DISTILLATION_DIVERGENCES,
        "passed": True,
        "divergences": rows,
    }


# ---------------------------------------------------------------------------
# Mode 2b: Real End-to-End 1-GPU Inkling-2-Mini SDPO Training A/B
# ---------------------------------------------------------------------------

_REAL_SDPO_LORA_REGEX = (
    r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)


def _resolve_real_sdpo_loss_fn(
    loss_name: str,
    *,
    opd_mode: str,
    jsd_beta: float,
    exclude_token_ids: Sequence[int],
) -> Callable[..., torch.Tensor]:
    from halo.trainers.distillation.divergences import (  # noqa: PLC0415
        compensated_opd_divergence,
        forward_kl_loss,
        generalized_jsd_loss,
        reverse_kl_loss,
        unnormalized_kl_loss,
    )

    if loss_name == "reverse_kl":
        return reverse_kl_loss
    if loss_name == "unnormalized_kl":
        return unnormalized_kl_loss
    if loss_name == "forward_kl":
        return forward_kl_loss
    if loss_name == "jensen_shannon":
        return functools.partial(generalized_jsd_loss, jsd_beta=jsd_beta)
    if loss_name == "compensated_opd":
        return functools.partial(
            compensated_opd_divergence,
            mode=opd_mode,
            beta=jsd_beta,
            exclude_token_ids=tuple(int(t) for t in exclude_token_ids),
        )
    raise ValueError(f"Unsupported --real-sdpo-loss {loss_name!r}")


def _real_sdpo_worker(payload_path: Path) -> int:
    """Isolated 1-GPU worker running real Inkling-2-Mini LoRA SDPO forward+distill+backward+AdamW steps."""
    cfg = json.loads(payload_path.read_text(encoding="utf-8"))
    out_json = Path(cfg["out_json"])

    from peft import LoraConfig, get_peft_model  # noqa: PLC0415

    from halo.environments.tasks.kernelforge.option_a_loader import (  # noqa: PLC0415
        load_inkling2_option_a,
        restore_option_a_fp32_down_proj,
    )
    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415
    from halo.model_loading.model_preparation import (  # noqa: PLC0415
        resolve_and_patch_attn_implementation,
        resolve_auto_model_class,
        resolve_build_config,
    )
    from halo.models.attention.backend_setup import ensure_cudnn_sdpa_off_on_affected_hopper  # noqa: PLC0415
    from halo.models.attention.gpt_oss_sinks import SinksPolicy  # noqa: PLC0415
    from halo.trainers.distillation.divergences import (  # noqa: PLC0415
        token_divergence,
        unnormalized_kl_loss,
    )

    device = torch.device("cuda")
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    ensure_cudnn_sdpa_off_on_affected_hopper()
    build_cfg = resolve_build_config(cfg["model_id"], revision=cfg.get("model_revision"), trust_remote_code=False)
    build_attn = resolve_and_patch_attn_implementation(build_cfg, None, torch.bfloat16, sinks_policy=SinksPolicy.LIVE)
    model_cls = resolve_auto_model_class(build_cfg)

    if bool(cfg.get("use_option_a_loader", False)):
        model = load_inkling2_option_a(
            cfg["model_id"],
            dtype=torch.bfloat16,
            device_map=str(device),
            revision=cfg.get("model_revision"),
            attn_implementation=build_attn,
            attach_control_plane=bool(cfg.get("attach_control_plane", False)),
            verify_option_a_counts=False,
        )
    else:
        load_kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "attn_implementation": build_attn,
            "device_map": str(device),
        }
        if cfg.get("model_revision"):
            load_kwargs["revision"] = cfg["model_revision"]
        model = model_cls.from_pretrained(cfg["model_id"], **load_kwargs)
        import contextlib  # noqa: PLC0415

        with contextlib.suppress(FileNotFoundError):
            restore_option_a_fp32_down_proj(model, cfg["model_id"], revision=cfg.get("model_revision"))
    finalize_loaded_model(model)
    model.config.use_cache = False

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=0.0,
        target_modules=_REAL_SDPO_LORA_REGEX,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if bool(cfg.get("grad_checkpointing", True)):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=float(cfg["lr"]))

    text_cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    vocab_size = int(getattr(text_cfg, "vocab_size", 200058))
    eos_raw = getattr(text_cfg, "eos_token_id", None)
    if isinstance(eos_raw, int):
        exclude_ids = (eos_raw,)
    elif isinstance(eos_raw, (list, tuple)):
        exclude_ids = tuple(int(x) for x in eos_raw if isinstance(x, int))
    else:
        exclude_ids = ()

    opd_loss_fn = _resolve_real_sdpo_loss_fn(
        str(cfg["loss_name"]),
        opd_mode=str(cfg["opd_mode"]),
        jsd_beta=float(cfg["jsd_beta"]),
        exclude_token_ids=exclude_ids,
    )

    batch = int(cfg["batch"])
    seq = int(cfg["seq"])
    resp_frac = min(0.95, max(0.1, float(cfg["response_frac"])))
    prompt_len = max(1, min(seq - 2, int(round(seq * (1.0 - resp_frac)))))
    temperature = float(cfg["temperature"])
    ref_kl_coef = float(cfg["ref_kl_coef"])
    warmup = max(0, int(cfg["warmup"]))
    steps = max(1, int(cfg["steps"]))

    resp_mask = torch.zeros((batch, seq - 1), dtype=torch.bool, device=device)
    resp_mask[:, prompt_len - 1 :] = True
    response_tokens_per_step = int(resp_mask.sum().item())
    total_tokens_per_step = batch * seq

    def _make_step_batch(step_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device=device).manual_seed(seed + 1000 + step_idx)
        student_ids = torch.randint(10, max(11, vocab_size - 10), (batch, seq), device=device, generator=gen)
        # Privileged teacher shares the exact response suffix while seeing a distinct prefix (as in SDPO).
        teacher_ids = student_ids.clone()
        teacher_ids[:, :prompt_len] = torch.randint(
            10, max(11, vocab_size - 10), (batch, prompt_len), device=device, generator=gen
        )
        return student_ids, teacher_ids

    def _run_step(step_idx: int) -> float:
        student_ids, teacher_ids = _make_step_batch(step_idx)
        with torch.no_grad(), model.disable_adapter():
            teacher_logits = model(input_ids=teacher_ids, use_cache=False).logits
        student_logits = model(input_ids=student_ids, use_cache=False).logits
        student_rows = student_logits[:, :-1][resp_mask]
        teacher_rows = teacher_logits[:, :-1][resp_mask]
        opd_loss = token_divergence(opd_loss_fn, student_rows, teacher_rows, temperature).mean()
        loss = opd_loss
        if ref_kl_coef > 0.0:
            with torch.no_grad(), model.disable_adapter():
                ref_logits = model(input_ids=student_ids, use_cache=False).logits
            ref_rows = ref_logits[:, :-1][resp_mask]
            ref_kl = token_divergence(unnormalized_kl_loss, student_rows, ref_rows, temperature).mean()
            loss = loss + ref_kl_coef * ref_kl
        loss_val = float(loss.detach().float().item())
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return loss_val

    for w_idx in range(warmup):
        _run_step(w_idx)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    step_losses: list[float] = []
    t0 = time.perf_counter()
    for s_idx in range(steps):
        step_losses.append(round(_run_step(warmup + s_idx), 6))
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

    total_tokens = total_tokens_per_step * steps
    total_resp_tokens = response_tokens_per_step * steps
    out_json.write_text(
        json.dumps(
            {
                "env_distill_flag": os.environ.get(ENV_FUSED_DISTILLATION_DIVERGENCES, "1"),
                "env_router_flag": os.environ.get(ENV_FUSED_TOPK_ROUTER, "1"),
                "model_id": cfg["model_id"],
                "loss_name": cfg["loss_name"],
                "opd_mode": cfg["opd_mode"],
                "ref_kl_coef": ref_kl_coef,
                "batch": batch,
                "seq": seq,
                "vocab_size": vocab_size,
                "response_tokens_per_step": response_tokens_per_step,
                "warmup_steps": warmup,
                "timed_steps": steps,
                "wall_s": round(wall_s, 4),
                "rate_tok_s_gpu": round(_safe_ratio(float(total_tokens), wall_s), 2),
                "response_tok_s_gpu": round(_safe_ratio(float(total_resp_tokens), wall_s), 2),
                "peak_vram_gib": round(peak_vram_gib, 3),
                "step_losses": step_losses,
                "step1_loss": step_losses[0],
                "loss_mean": round(float(statistics.fmean(step_losses)), 6),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


def evaluate_real_sdpo_gates(
    base_launches: Sequence[Mapping[str, Any]],
    fused_launches: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare real 1-GPU SDPO A/B launches on throughput, peak VRAM, and per-step loss drift."""
    base_rate = float(statistics.median(float(x["rate_tok_s_gpu"]) for x in base_launches))
    fused_rate = float(statistics.median(float(x["rate_tok_s_gpu"]) for x in fused_launches))
    base_resp_rate = float(statistics.median(float(x["response_tok_s_gpu"]) for x in base_launches))
    fused_resp_rate = float(statistics.median(float(x["response_tok_s_gpu"]) for x in fused_launches))
    base_vram = float(statistics.median(float(x["peak_vram_gib"]) for x in base_launches))
    fused_vram = float(statistics.median(float(x["peak_vram_gib"]) for x in fused_launches))

    n_steps = min(
        min(len(x["step_losses"]) for x in base_launches),
        min(len(x["step_losses"]) for x in fused_launches),
    )
    base_med_losses = [
        float(statistics.median(float(x["step_losses"][i]) for x in base_launches)) for i in range(n_steps)
    ]
    fused_med_losses = [
        float(statistics.median(float(x["step_losses"][i]) for x in fused_launches)) for i in range(n_steps)
    ]
    step_drifts = [
        round(_rel_drift_pct(f_l, b_l), 6) for b_l, f_l in zip(base_med_losses, fused_med_losses, strict=True)
    ]
    step1_drift_pct = step_drifts[0] if step_drifts else 0.0
    max_step_drift_pct = max(step_drifts) if step_drifts else 0.0
    base_mean = float(statistics.fmean(base_med_losses))
    fused_mean = float(statistics.fmean(fused_med_losses))
    loss_mean_drift_pct = round(_rel_drift_pct(fused_mean, base_mean), 6)

    s1_ok = step1_drift_pct < STEP1_LOSS_DRIFT_LIMIT_PCT
    lm_ok = loss_mean_drift_pct < LOSS_MEAN_DRIFT_LIMIT_PCT
    all_finite = all(math.isfinite(v) for v in (*base_med_losses, *fused_med_losses))

    return {
        "eager_median_rate_tok_s_gpu": round(base_rate, 2),
        "fused_median_rate_tok_s_gpu": round(fused_rate, 2),
        "speedup": round(_safe_ratio(fused_rate, base_rate), 4),
        "eager_median_response_tok_s_gpu": round(base_resp_rate, 2),
        "fused_median_response_tok_s_gpu": round(fused_resp_rate, 2),
        "eager_median_peak_vram_gib": round(base_vram, 3),
        "fused_median_peak_vram_gib": round(fused_vram, 3),
        "peak_vram_saved_gib": round(base_vram - fused_vram, 3),
        "max_step_loss_drift_pct": max_step_drift_pct,
        "step_loss_drifts_pct": step_drifts,
        "gates": {
            "all_losses_finite": {"passed": all_finite},
            "step1_loss_drift": {
                "passed": s1_ok,
                "eager_median": round(base_med_losses[0], 6) if base_med_losses else None,
                "fused_median": round(fused_med_losses[0], 6) if fused_med_losses else None,
                "drift_pct": step1_drift_pct,
                "limit_pct": STEP1_LOSS_DRIFT_LIMIT_PCT,
            },
            "loss_mean_drift": {
                "passed": lm_ok,
                "eager_mean": round(base_mean, 6),
                "fused_mean": round(fused_mean, 6),
                "drift_pct": loss_mean_drift_pct,
                "limit_pct": LOSS_MEAN_DRIFT_LIMIT_PCT,
            },
        },
        "judging_gates_passed": bool(all_finite and s1_ok and lm_ok),
    }


def run_real_sdpo_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run real 1-GPU Inkling-2-Mini LoRA SDPO forward+distill+backward+AdamW A/B benchmark."""
    if args.dry_run:
        return _dry_run_real_sdpo_payload(args)

    _require_cuda("real_sdpo")
    repeats = max(1, int(args.real_sdpo_repeats))
    payload = {
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "loss_name": args.real_sdpo_loss,
        "opd_mode": args.real_sdpo_opd_mode,
        "ref_kl_coef": float(args.real_sdpo_ref_kl_coef),
        "batch": int(args.real_sdpo_batch),
        "seq": int(args.real_sdpo_seq),
        "response_frac": float(args.real_sdpo_response_frac),
        "temperature": float(args.real_sdpo_temperature),
        "jsd_beta": float(args.real_sdpo_jsd_beta),
        "lr": float(args.real_sdpo_lr),
        "lora_r": int(args.real_sdpo_lora_r),
        "lora_alpha": int(args.real_sdpo_lora_alpha),
        "grad_checkpointing": bool(args.real_sdpo_grad_checkpointing),
        "warmup": int(args.real_sdpo_warmup),
        "steps": int(args.real_sdpo_steps),
        "seed": int(args.real_sdpo_seed),
    }

    base_launches: list[dict[str, Any]] = []
    fused_launches: list[dict[str, Any]] = []
    launch_order: list[str] = []
    with_router = bool(args.real_sdpo_with_router)
    fixed_router = str(args.real_sdpo_router_flag)

    for rep in range(repeats):
        sides = (("eager", "0"), ("fused", "1")) if rep % 2 == 0 else (("fused", "1"), ("eager", "0"))
        for side_name, flag_val in sides:
            env_overrides = {
                ENV_FUSED_DISTILLATION_DIVERGENCES: flag_val,
                ENV_FUSED_TOPK_ROUTER: flag_val if with_router else fixed_router,
            }
            logger.info(
                "Running real_sdpo repeat %d/%d (%s, %s=%s, %s=%s)...",
                rep + 1,
                repeats,
                side_name,
                ENV_FUSED_DISTILLATION_DIVERGENCES,
                env_overrides[ENV_FUSED_DISTILLATION_DIVERGENCES],
                ENV_FUSED_TOPK_ROUTER,
                env_overrides[ENV_FUSED_TOPK_ROUTER],
            )
            res = _spawn_internal_worker("real_sdpo", payload, env_overrides)
            res["repeat"] = rep + 1
            launch_order.append(f"r{rep + 1}:{side_name}")
            if side_name == "eager":
                base_launches.append(res)
            else:
                fused_launches.append(res)

    summary = evaluate_real_sdpo_gates(base_launches, fused_launches)
    env_vars = (
        [ENV_FUSED_DISTILLATION_DIVERGENCES, ENV_FUSED_TOPK_ROUTER]
        if with_router
        else [ENV_FUSED_DISTILLATION_DIVERGENCES]
    )
    return {
        "dry_run": False,
        "env_vars": env_vars,
        "with_router": with_router,
        "fixed_router_flag": None if with_router else fixed_router,
        "model_id": args.model_id,
        "loss_name": args.real_sdpo_loss,
        "opd_mode": args.real_sdpo_opd_mode,
        "ref_kl_coef": float(args.real_sdpo_ref_kl_coef),
        "batch": int(args.real_sdpo_batch),
        "seq": int(args.real_sdpo_seq),
        "repeats": repeats,
        "warmup_steps": int(args.real_sdpo_warmup),
        "timed_steps": int(args.real_sdpo_steps),
        "interleaved_order": launch_order,
        "eager_launches": base_launches,
        "fused_launches": fused_launches,
        **summary,
        "passed": summary["judging_gates_passed"],
    }


def _dry_run_real_sdpo_payload(args: argparse.Namespace) -> dict[str, Any]:
    repeats = max(1, int(args.real_sdpo_repeats))
    n_steps = max(1, int(args.real_sdpo_steps))
    with_router = bool(args.real_sdpo_with_router)
    fixed_router = str(args.real_sdpo_router_flag)
    base_losses = [round(2.45 - 0.06 * i, 6) for i in range(n_steps)]
    fused_losses = [round(v + 0.00001, 6) for v in base_losses]

    base_launches = [
        {
            "repeat": rep + 1,
            "env_distill_flag": "0",
            "env_router_flag": "0" if with_router else fixed_router,
            "rate_tok_s_gpu": 610.0 + rep * 2.0,
            "response_tok_s_gpu": 305.0 + rep * 1.0,
            "peak_vram_gib": 62.4,
            "wall_s": round(int(args.real_sdpo_batch) * int(args.real_sdpo_seq) * n_steps / 610.0, 4),
            "step_losses": base_losses,
            "step1_loss": base_losses[0],
            "loss_mean": round(float(statistics.fmean(base_losses)), 6),
        }
        for rep in range(repeats)
    ]
    fused_launches = [
        {
            "repeat": rep + 1,
            "env_distill_flag": "1",
            "env_router_flag": "1" if with_router else fixed_router,
            "rate_tok_s_gpu": 745.0 + rep * 2.0,
            "response_tok_s_gpu": 372.5 + rep * 1.0,
            "peak_vram_gib": 58.1,
            "wall_s": round(int(args.real_sdpo_batch) * int(args.real_sdpo_seq) * n_steps / 745.0, 4),
            "step_losses": fused_losses,
            "step1_loss": fused_losses[0],
            "loss_mean": round(float(statistics.fmean(fused_losses)), 6),
        }
        for rep in range(repeats)
    ]
    summary = evaluate_real_sdpo_gates(base_launches, fused_launches)
    order = [
        f"r{rep + 1}:{side}"
        for rep in range(repeats)
        for side in (("eager", "fused") if rep % 2 == 0 else ("fused", "eager"))
    ]
    env_vars = (
        [ENV_FUSED_DISTILLATION_DIVERGENCES, ENV_FUSED_TOPK_ROUTER]
        if with_router
        else [ENV_FUSED_DISTILLATION_DIVERGENCES]
    )
    return {
        "dry_run": True,
        "env_vars": env_vars,
        "with_router": with_router,
        "fixed_router_flag": None if with_router else fixed_router,
        "model_id": args.model_id,
        "loss_name": args.real_sdpo_loss,
        "opd_mode": args.real_sdpo_opd_mode,
        "ref_kl_coef": float(args.real_sdpo_ref_kl_coef),
        "batch": int(args.real_sdpo_batch),
        "seq": int(args.real_sdpo_seq),
        "repeats": repeats,
        "warmup_steps": int(args.real_sdpo_warmup),
        "timed_steps": n_steps,
        "interleaved_order": order,
        "eager_launches": base_launches,
        "fused_launches": fused_launches,
        **summary,
        "passed": summary["judging_gates_passed"],
    }


# ---------------------------------------------------------------------------
# Mode 3: Real Inkling-2-Mini Decode Throughput & Bitwise Token Parity A/B
# ---------------------------------------------------------------------------


def _decode_worker(payload_path: Path) -> int:
    """Isolated worker loading Inkling-2-Mini and running deterministic greedy decode."""
    cfg = json.loads(payload_path.read_text(encoding="utf-8"))
    out_json = Path(cfg["out_json"])

    from scripts.environments.inference.local_hf_generator import (  # noqa: PLC0415
        load_local_hf_model_and_tokenizer,
    )

    device = torch.device("cuda")
    model, tokenizer = load_local_hf_model_and_tokenizer(
        cfg["model_id"],
        revision=cfg.get("model_revision"),
        adapter_path=cfg.get("adapter_path"),
        merge_adapter=bool(cfg.get("merge_adapter", True)),
        fast_decode=cfg.get("fast_decode", "triton_gather_mm"),
    )

    prompts: list[str] = list(cfg["prompts"])
    max_new_tokens = int(cfg["max_new_tokens"])

    # Warmup single short decode so Triton JIT & CUDA graphs / kernels are warm before timing.
    warm_inputs = tokenizer(prompts[0], return_tensors="pt").to(device)
    with torch.inference_mode():
        _ = model.generate(
            **warm_inputs,
            do_sample=False,
            max_new_tokens=min(8, max_new_tokens),
            pad_token_id=tokenizer.pad_token_id,
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    per_prompt_ids: list[list[int]] = []
    total_new_tokens = 0
    t0 = time.perf_counter()
    with torch.inference_mode():
        for prompt in prompts:
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            prompt_len = int(enc["input_ids"].shape[-1])
            gen_ids = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_ids = gen_ids[0, prompt_len:].detach().cpu().tolist()
            per_prompt_ids.append([int(x) for x in new_ids])
            total_new_tokens += len(new_ids)
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

    out_json.write_text(
        json.dumps(
            {
                "env_flag": os.environ.get(ENV_FUSED_TOPK_ROUTER, "1"),
                "model_id": cfg["model_id"],
                "adapter_path": cfg.get("adapter_path"),
                "fast_decode": cfg.get("fast_decode"),
                "num_prompts": len(prompts),
                "total_new_tokens": total_new_tokens,
                "wall_s": round(wall_s, 4),
                "tok_per_s": round(_safe_ratio(float(total_new_tokens), wall_s), 3),
                "peak_vram_gib": round(peak_vram_gib, 3),
                "token_ids": per_prompt_ids,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


def compare_decode_token_sequences(
    base_seqs: Sequence[Sequence[int]], fused_seqs: Sequence[Sequence[int]]
) -> dict[str, Any]:
    """Compute exact token-ID match rate across greedy decode prompts."""
    if len(base_seqs) != len(fused_seqs):
        return {
            "exact_prompt_matches": 0,
            "total_prompts": max(len(base_seqs), len(fused_seqs)),
            "exact_token_matches": 0,
            "total_compared_tokens": 0,
            "token_match_rate_pct": 0.0,
            "passed": False,
        }
    exact_prompts = 0
    matched_tokens = 0
    total_tokens = 0
    for b_seq, f_seq in zip(base_seqs, fused_seqs, strict=True):
        if list(b_seq) == list(f_seq):
            exact_prompts += 1
        max_len = max(len(b_seq), len(f_seq))
        total_tokens += max_len
        for idx in range(min(len(b_seq), len(f_seq))):
            if b_seq[idx] == f_seq[idx]:
                matched_tokens += 1
    rate = 100.0 * matched_tokens / total_tokens if total_tokens > 0 else 100.0
    return {
        "exact_prompt_matches": exact_prompts,
        "total_prompts": len(base_seqs),
        "exact_token_matches": matched_tokens,
        "total_compared_tokens": total_tokens,
        "token_match_rate_pct": round(rate, 4),
        "passed": bool(exact_prompts == len(base_seqs) and matched_tokens == total_tokens),
    }


def run_decode_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run isolated subprocess Inkling-2-Mini decode throughput & bitwise token parity A/B."""
    if args.dry_run:
        return _dry_run_decode_payload(args)

    _require_cuda("decode")
    prompts = list(DEFAULT_DECODE_PROMPTS[: max(1, int(args.decode_num_prompts))])
    payload = {
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "adapter_path": args.adapter_path,
        "merge_adapter": not bool(args.no_merge_adapter),
        "fast_decode": args.fast_decode,
        "max_new_tokens": int(args.decode_max_new_tokens),
        "prompts": prompts,
    }
    base_res = _spawn_internal_worker("decode", payload, {ENV_FUSED_TOPK_ROUTER: "0"})
    fused_res = _spawn_internal_worker("decode", payload, {ENV_FUSED_TOPK_ROUTER: "1"})
    parity = compare_decode_token_sequences(base_res["token_ids"], fused_res["token_ids"])

    return {
        "dry_run": False,
        "env_var": ENV_FUSED_TOPK_ROUTER,
        "model_id": args.model_id,
        "adapter_path": args.adapter_path,
        "merge_adapter": not bool(args.no_merge_adapter),
        "fast_decode": args.fast_decode,
        "eager": {k: v for k, v in base_res.items() if k != "token_ids"},
        "fused": {k: v for k, v in fused_res.items() if k != "token_ids"},
        "speedup": round(_safe_ratio(fused_res["tok_per_s"], base_res["tok_per_s"]), 4),
        "peak_vram_delta_gib": round(fused_res["peak_vram_gib"] - base_res["peak_vram_gib"], 3),
        "parity": parity,
        "passed": parity["passed"],
    }


def _dry_run_decode_payload(args: argparse.Namespace) -> dict[str, Any]:
    n_prompts = max(1, int(args.decode_num_prompts))
    total_toks = n_prompts * int(args.decode_max_new_tokens)
    sample_seqs = [[100 + i + j for j in range(int(args.decode_max_new_tokens))] for i in range(n_prompts)]
    parity = compare_decode_token_sequences(sample_seqs, sample_seqs)
    return {
        "dry_run": True,
        "env_var": ENV_FUSED_TOPK_ROUTER,
        "model_id": args.model_id,
        "adapter_path": args.adapter_path,
        "merge_adapter": not bool(args.no_merge_adapter),
        "fast_decode": args.fast_decode,
        "eager": {
            "env_flag": "0",
            "num_prompts": n_prompts,
            "total_new_tokens": total_toks,
            "wall_s": 12.8,
            "tok_per_s": round(total_toks / 12.8, 3),
            "peak_vram_gib": 54.2,
        },
        "fused": {
            "env_flag": "1",
            "num_prompts": n_prompts,
            "total_new_tokens": total_toks,
            "wall_s": 11.9,
            "tok_per_s": round(total_toks / 11.9, 3),
            "peak_vram_gib": 54.1,
        },
        "speedup": round(12.8 / 11.9, 4),
        "peak_vram_delta_gib": -0.1,
        "parity": parity,
        "passed": parity["passed"],
    }


# ---------------------------------------------------------------------------
# Mode 4: Official Halo Tier-B 1-GPU SFT Training A/B via compare.py measure
# ---------------------------------------------------------------------------


def _extract_sft_launch_metrics(
    measure_data: Mapping[str, Any], recording_data: Mapping[str, Any] | None
) -> dict[str, Any]:
    losses: list[float] = []
    if recording_data and isinstance(recording_data.get("losses"), list):
        losses = [float(x) for x in recording_data["losses"] if x is not None and math.isfinite(float(x))]

    step1_loss = (
        float(measure_data["step1_loss"])
        if measure_data.get("step1_loss") is not None
        else (losses[0] if losses else None)
    )
    if len(losses) >= LOSS_BAND_FROM_STEP:
        loss_mean: float | None = float(statistics.fmean(losses[LOSS_BAND_FROM_STEP - 1 :]))
    elif losses:
        loss_mean = float(statistics.fmean(losses))
    elif measure_data.get("last_loss") is not None:
        loss_mean = float(measure_data["last_loss"])
    else:
        loss_mean = step1_loss

    return {
        "rate_tok_s_gpu": float(measure_data["rate"]),
        "peak_mem_allocated_gib": (
            float(measure_data["peak_mem_allocated_gib"])
            if measure_data.get("peak_mem_allocated_gib") is not None
            else None
        ),
        "seconds": float(measure_data.get("seconds", 0.0)),
        "step1_loss": step1_loss,
        "loss_mean": loss_mean,
        "last_loss": float(measure_data["last_loss"]) if measure_data.get("last_loss") is not None else None,
        "num_steps": int(measure_data["last_step"]) if measure_data.get("last_step") is not None else len(losses),
        "losses": losses,
        "batch_digests_sha256": str(measure_data.get("batch_digests_sha256") or ""),
    }


def evaluate_sft_tier_b_gates(
    base_launches: Sequence[Mapping[str, Any]],
    fused_launches: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate official Tier-B judging gates across interleaved ``flag=0`` vs ``flag=1`` SFT launches."""
    base_rates = [float(r["rate_tok_s_gpu"]) for r in base_launches]
    fused_rates = [float(r["rate_tok_s_gpu"]) for r in fused_launches]
    base_rate_med = float(statistics.median(base_rates))
    fused_rate_med = float(statistics.median(fused_rates))

    base_mem = [
        float(r["peak_mem_allocated_gib"]) for r in base_launches if r.get("peak_mem_allocated_gib") is not None
    ]
    fused_mem = [
        float(r["peak_mem_allocated_gib"]) for r in fused_launches if r.get("peak_mem_allocated_gib") is not None
    ]
    base_mem_med = round(float(statistics.median(base_mem)), 3) if base_mem else None
    fused_mem_med = round(float(statistics.median(fused_mem)), 3) if fused_mem else None

    all_digests = [str(r.get("batch_digests_sha256") or "") for r in (*base_launches, *fused_launches)]
    digests_nonempty = all(bool(d) for d in all_digests)
    digests_match = digests_nonempty and len(set(all_digests)) == 1

    base_s1 = [float(r["step1_loss"]) for r in base_launches if r.get("step1_loss") is not None]
    fused_s1 = [float(r["step1_loss"]) for r in fused_launches if r.get("step1_loss") is not None]
    s1_base_med = float(statistics.median(base_s1)) if base_s1 else None
    s1_fused_med = float(statistics.median(fused_s1)) if fused_s1 else None
    s1_drift_pct = (
        round(_rel_drift_pct(s1_fused_med, s1_base_med), 5)
        if (s1_base_med is not None and s1_fused_med is not None)
        else None
    )
    s1_ok = bool(s1_drift_pct is not None and s1_drift_pct < STEP1_LOSS_DRIFT_LIMIT_PCT)

    base_lm = [float(r["loss_mean"]) for r in base_launches if r.get("loss_mean") is not None]
    fused_lm = [float(r["loss_mean"]) for r in fused_launches if r.get("loss_mean") is not None]
    lm_base_mean = float(statistics.fmean(base_lm)) if base_lm else None
    lm_fused_mean = float(statistics.fmean(fused_lm)) if fused_lm else None
    lm_drift_pct = (
        round(_rel_drift_pct(lm_fused_mean, lm_base_mean), 5)
        if (lm_base_mean is not None and lm_fused_mean is not None)
        else None
    )
    lm_ok = bool(lm_drift_pct is not None and lm_drift_pct < LOSS_MEAN_DRIFT_LIMIT_PCT)

    return {
        "eager_median_rate_tok_s_gpu": round(base_rate_med, 2),
        "fused_median_rate_tok_s_gpu": round(fused_rate_med, 2),
        "speedup": round(_safe_ratio(fused_rate_med, base_rate_med), 4),
        "eager_median_peak_mem_gib": base_mem_med,
        "fused_median_peak_mem_gib": fused_mem_med,
        "peak_mem_delta_gib": (
            round(fused_mem_med - base_mem_med, 3)
            if (base_mem_med is not None and fused_mem_med is not None)
            else None
        ),
        "gates": {
            "batch_digests_exact_match": {
                "passed": digests_match,
                "sha256": all_digests[0] if digests_match else None,
                "unique_count": len(set(all_digests)),
            },
            "step1_loss_drift": {
                "passed": s1_ok,
                "eager_median": round(s1_base_med, 6) if s1_base_med is not None else None,
                "fused_median": round(s1_fused_med, 6) if s1_fused_med is not None else None,
                "drift_pct": s1_drift_pct,
                "limit_pct": STEP1_LOSS_DRIFT_LIMIT_PCT,
            },
            "loss_mean_drift": {
                "passed": lm_ok,
                "eager_mean": round(lm_base_mean, 6) if lm_base_mean is not None else None,
                "fused_mean": round(lm_fused_mean, 6) if lm_fused_mean is not None else None,
                "drift_pct": lm_drift_pct,
                "limit_pct": LOSS_MEAN_DRIFT_LIMIT_PCT,
            },
        },
        "judging_gates_passed": bool(digests_match and s1_ok and lm_ok),
    }


def run_sft_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run interleaved ``scripts/benchmarks/reference/compare.py measure`` A/B for Inkling-2-Mini SFT."""
    if args.dry_run:
        return _dry_run_sft_payload(args)

    _require_cuda("sft")
    compare_script = REPO_ROOT / "scripts/benchmarks/reference/compare.py"
    if not compare_script.is_file():
        raise FileNotFoundError(f"Missing reference benchmark driver: {compare_script}")

    repeats = max(1, int(args.repeats))
    if args.sft_steps is not None:
        logger.info(
            "Note: --sft-steps=%d recorded in metadata; compare.py measure executes the pinned step count of row %s.",
            int(args.sft_steps),
            args.sft_row,
        )

    base_launches: list[dict[str, Any]] = []
    fused_launches: list[dict[str, Any]] = []
    launch_order: list[str] = []

    with tempfile.TemporaryDirectory(prefix="tier_b_sft_ab_") as tmp:
        work_root = Path(tmp)
        for rep in range(repeats):
            sides = (("eager", "0"), ("fused", "1")) if rep % 2 == 0 else (("fused", "1"), ("eager", "0"))
            for side_name, flag_val in sides:
                launch_dir = work_root / f"r{rep + 1}_{side_name}"
                cmd = [
                    sys.executable,
                    str(compare_script),
                    "measure",
                    args.sft_row,
                    "--point",
                    args.point,
                    "--out",
                    str(launch_dir),
                    "--timeout",
                    str(float(args.sft_timeout)),
                ]
                if args.sft_root:
                    cmd += ["--root", str(args.sft_root)]
                env = {**os.environ, ENV_FUSED_TOPK_ROUTER: flag_val}
                logger.info(
                    "Running SFT measure repeat %d/%d (%s, %s=%s)...",
                    rep + 1,
                    repeats,
                    side_name,
                    ENV_FUSED_TOPK_ROUTER,
                    flag_val,
                )
                proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"compare.py measure failed for {side_name} repeat {rep + 1} (rc={proc.returncode}):\n"
                        f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
                    )
                measure_path = launch_dir / "measure.json"
                if not measure_path.is_file():
                    raise RuntimeError(f"Expected {measure_path} after compare.py measure, but file is missing.")
                measure_data = json.loads(measure_path.read_text(encoding="utf-8"))
                rec_path = launch_dir / "recording.json"
                recording_data = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else None
                metrics = _extract_sft_launch_metrics(measure_data, recording_data)
                metrics["repeat"] = rep + 1
                metrics["env_flag"] = flag_val
                launch_order.append(f"r{rep + 1}:{side_name}")
                if side_name == "eager":
                    base_launches.append(metrics)
                else:
                    fused_launches.append(metrics)

    summary = evaluate_sft_tier_b_gates(base_launches, fused_launches)
    return {
        "dry_run": False,
        "env_var": ENV_FUSED_TOPK_ROUTER,
        "row": args.sft_row,
        "point": args.point,
        "repeats": repeats,
        "requested_sft_steps": args.sft_steps,
        "interleaved_order": launch_order,
        "eager_launches": base_launches,
        "fused_launches": fused_launches,
        **summary,
        "passed": summary["judging_gates_passed"],
    }


def _dry_run_sft_payload(args: argparse.Namespace) -> dict[str, Any]:
    repeats = max(1, int(args.repeats))
    digest = "0123456789abcdef" * 4
    n_steps = int(args.sft_steps) if args.sft_steps is not None else 10
    base_losses = [round(1.85 - 0.04 * i, 5) for i in range(max(2, n_steps))]
    fused_losses = [round(v + 0.0002, 5) for v in base_losses]

    base_launches = [
        {
            "repeat": rep + 1,
            "env_flag": "0",
            "rate_tok_s_gpu": 5240.0 + rep * 5.0,
            "peak_mem_allocated_gib": 58.4,
            "seconds": 42.0,
            "step1_loss": base_losses[0],
            "loss_mean": round(float(statistics.fmean(base_losses[1:])), 6),
            "last_loss": base_losses[-1],
            "num_steps": len(base_losses),
            "losses": base_losses,
            "batch_digests_sha256": digest,
        }
        for rep in range(repeats)
    ]
    fused_launches = [
        {
            "repeat": rep + 1,
            "env_flag": "1",
            "rate_tok_s_gpu": 5385.0 + rep * 5.0,
            "peak_mem_allocated_gib": 58.1,
            "seconds": 40.9,
            "step1_loss": fused_losses[0],
            "loss_mean": round(float(statistics.fmean(fused_losses[1:])), 6),
            "last_loss": fused_losses[-1],
            "num_steps": len(fused_losses),
            "losses": fused_losses,
            "batch_digests_sha256": digest,
        }
        for rep in range(repeats)
    ]
    summary = evaluate_sft_tier_b_gates(base_launches, fused_launches)
    order = [
        f"r{rep + 1}:{side}"
        for rep in range(repeats)
        for side in (("eager", "fused") if rep % 2 == 0 else ("fused", "eager"))
    ]
    return {
        "dry_run": True,
        "env_var": ENV_FUSED_TOPK_ROUTER,
        "row": args.sft_row,
        "point": args.point,
        "repeats": repeats,
        "requested_sft_steps": args.sft_steps,
        "interleaved_order": order,
        "eager_launches": base_launches,
        "fused_launches": fused_launches,
        **summary,
        "passed": summary["judging_gates_passed"],
    }


# ---------------------------------------------------------------------------
# Markdown Report Formatter
# ---------------------------------------------------------------------------


def _fmt_opt(val: float | None, fmt: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:{fmt}}{suffix}"


def format_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a crisp, self-contained Markdown summary of the Tier-B A/B benchmark results."""
    lines: list[str] = []
    meta = report.get("metadata", {})
    status = "PASS" if report.get("all_passed") else "FAIL"
    dry_tag = " (DRY-RUN)" if report.get("dry_run") else ""
    lines.append(f"# Tier-B End-to-End A/B Benchmark Report{dry_tag}")
    lines.append("")
    lines.append(
        f"- **Overall Verdict**: `{status}` | **Mode**: `{report.get('mode')}` | "
        f"**Device**: `{meta.get('device_name', 'unknown')}` | **Timestamp**: `{report.get('timestamp_utc', '')}`"
    )
    lines.append("")

    sections = report.get("sections", {})

    if "micro" in sections:
        m = sections["micro"]
        lines.append(
            "## 1. Microbenchmark (CUDA Kernel Parity, Autograd, Heavy-Tail `seed=42017`, L2-Flushed Speedup)"
        )
        lines.append("")
        lines.append("### Inkling-2 Top-K Router (`HALO_FUSED_TOPK_ROUTER`: `F.linear` + fused sigmoid/top-k/renorm)")
        lines.append("")
        lines.append(
            "| M | E | K | H | Index Flips | `max|Δw|` | `relL2(dx)` | Fwd Eager (ms) | Fwd Fused (ms) | "
            "Fwd vs Eager | Fwd vs Compile | F+B vs Eager | Parity |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
        for r in m.get("router", []):
            p = r["parity"]
            tf = r["timing_fwd_ms"]
            tfb = r["timing_fwd_bwd_ms"]
            lines.append(
                f"| {r['M']} | {r['E']} | {r['K']} | {r['H']} | {p['index_set_flips']} | "
                f"{p['weights_max_abs_diff']:.2e} | {p['dx_rel_l2']:.2e} | "
                f"{tf['eager']:.4f} | {tf['fused']:.4f} | {tf['speedup_vs_eager']:.2f}x | "
                f"{_fmt_opt(tf.get('speedup_vs_compile'), '.2f', 'x')} | "
                f"{tfb['speedup_vs_eager']:.2f}x | {'PASS' if p['passed'] else 'FAIL'} |"
            )
        ht = m.get("router_heavy_tail_42017", {})
        if ht:
            lines.append("")
            lines.append(
                f"- **Heavy-Tail Outlier Gate (`seed={ht.get('seed')}`, M={ht.get('M')})**: "
                f"`index_set_flips={ht.get('index_set_flips')}`, `max|Δw|={ht.get('weights_max_abs_diff', 0.0):.2e}`, "
                f"`all_finite={ht.get('all_finite')}` -> **{'PASS' if ht.get('passed') else 'FAIL'}**"
            )
        lines.append("")
        lines.append("### Distillation Divergences (`HALO_FUSED_DISTILLATION_DIVERGENCES`, `V=200058`, bf16)")
        lines.append("")
        lines.append(
            "| Divergence | R | V | `max|Δloss|` | `relL2(grad)` | HBM Saved (MiB) | "
            "F+B Eager (ms) | F+B Fused (ms) | vs Eager | vs Compile | Parity |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
        for d in m.get("distillation_divergences", []):
            p = d["parity"]
            h = d["hbm_mib"]
            t = d["timing_fwd_bwd_ms"]
            lines.append(
                f"| `{d['divergence']}` | {d['R']} | {d['V']} | {p['loss_max_abs_diff']:.2e} | "
                f"{p['grad_rel_l2']:.2e} | {h['saved_mib']:+.1f} | {t['eager']:.3f} | {t['fused']:.3f} | "
                f"{t['speedup_vs_eager']:.2f}x | {_fmt_opt(t.get('speedup_vs_compile'), '.2f', 'x')} | "
                f"{'PASS' if p['passed'] else 'FAIL'} |"
            )
        lines.append("")

    if "sdpo" in sections:
        s = sections["sdpo"]
        lines.append("## 2. SDPO Chunked `token_divergence` A/B (`HALO_FUSED_DISTILLATION_DIVERGENCES=0` vs `1`)")
        lines.append("")
        lines.append(
            "| Loss Fn | Shape | Eager (ms) | Fused (ms) | Speedup | Peak VRAM Saved (MiB) | "
            "`max|Δloss|` | `max|Δgrad|` | Parity |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|:---:|")
        for d in s.get("divergences", []):
            shape_str = "x".join(str(x) for x in d["shape"])
            lines.append(
                f"| `{d['loss_fn']}` | `{shape_str}` | {d['eager_ms']:.2f} | {d['fused_ms']:.2f} | "
                f"{d['speedup']:.2f}x | {d['peak_vram_saved_mib']:+.1f} | {d['max_loss_diff']:.2e} | "
                f"{d['max_grad_diff']:.2e} | {'PASS' if d['passed'] else 'FAIL'} |"
            )
        lines.append("")

    if "real_sdpo" in sections:
        rs = sections["real_sdpo"]
        g = rs["gates"]
        flags_label = " + ".join(f"`{v}`" for v in rs.get("env_vars", [ENV_FUSED_DISTILLATION_DIVERGENCES]))
        lines.append(f"## 2b. Real End-to-End 1-GPU Inkling-2-Mini SDPO Training A/B ({flags_label}=0 vs 1)")
        lines.append("")
        lines.append(
            "| Model | Loss | Shape | Repeats | Eager tok/s/GPU | Fused tok/s/GPU | Speedup | "
            "Peak VRAM Eager/Fused (GiB) | VRAM Saved (GiB) | Max Step-Loss Drift | `loss_mean` Drift | Gates |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
        lines.append(
            f"| `{rs['model_id']}` | `{rs['loss_name']}` | `{rs['batch']}x{rs['seq']}` | {rs['repeats']} | "
            f"{rs['eager_median_rate_tok_s_gpu']:.1f} | {rs['fused_median_rate_tok_s_gpu']:.1f} | "
            f"{rs['speedup']:.4f}x | "
            f"{rs['eager_median_peak_vram_gib']:.2f} / {rs['fused_median_peak_vram_gib']:.2f} | "
            f"{rs['peak_vram_saved_gib']:+.2f} | "
            f"{rs['max_step_loss_drift_pct']:.4f}% | "
            f"{g['loss_mean_drift']['drift_pct']:.4f}% (<{LOSS_MEAN_DRIFT_LIMIT_PCT:.1f}%) | "
            f"{'PASS' if rs['judging_gates_passed'] else 'FAIL'} |"
        )
        lines.append("")

    if "decode" in sections:
        dec = sections["decode"]
        e_d = dec["eager"]
        f_d = dec["fused"]
        p = dec["parity"]
        lines.append(
            "## 3. Inkling-2-Mini Decode Throughput & Bitwise Token Parity A/B (`HALO_FUSED_TOPK_ROUTER=0` vs `1`)"
        )
        lines.append("")
        lines.append(
            "| Model | Fast Decode | Eager tok/s | Fused tok/s | Speedup | Wall Eager/Fused (s) | "
            "Peak VRAM Eager/Fused (GiB) | Exact Token Match | Verdict |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|:---:|")
        lines.append(
            f"| `{dec['model_id']}` | `{dec['fast_decode']}` | {e_d['tok_per_s']:.2f} | {f_d['tok_per_s']:.2f} | "
            f"{dec['speedup']:.3f}x | {e_d['wall_s']:.2f} / {f_d['wall_s']:.2f} | "
            f"{e_d['peak_vram_gib']:.2f} / {f_d['peak_vram_gib']:.2f} | "
            f"{p['token_match_rate_pct']:.2f}% ({p['exact_token_matches']}/{p['total_compared_tokens']} tok, "
            f"{p['exact_prompt_matches']}/{p['total_prompts']} prompts) | "
            f"{'PASS' if dec['passed'] else 'FAIL'} |"
        )
        lines.append("")
        lines.append(
            "> Note: `Exact Token Match` (`exact_token_matches`) is a strict bitwise greedy-token gate; "
            "`torch.topk(..., sorted=False)` can return the same top-k expert set in a different slot order "
            "than Triton max-first selection, which may cause 1-ULP BF16 MoE accumulation cascades over deep "
            "layers even when `index_set_flips=0`."
        )
        lines.append("")

    if "sft" in sections:
        sft = sections["sft"]
        g = sft["gates"]
        lines.append("## 4. Official Halo Tier-B 1-GPU SFT Training A/B (`HALO_FUSED_TOPK_ROUTER=0` vs `1`)")
        lines.append("")
        lines.append(
            "| Row | Point | Repeats | Eager tok/s/GPU | Fused tok/s/GPU | Speedup | "
            "Peak VRAM Eager/Fused (GiB) | Digests Match | `step1_loss` Drift | `loss_mean` Drift | Tier-B Gates |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|")
        s1_d = g["step1_loss_drift"]["drift_pct"]
        lm_d = g["loss_mean_drift"]["drift_pct"]
        lines.append(
            f"| `{sft['row']}` | `{sft['point']}` | {sft['repeats']} | "
            f"{sft['eager_median_rate_tok_s_gpu']:.1f} | {sft['fused_median_rate_tok_s_gpu']:.1f} | "
            f"{sft['speedup']:.4f}x | "
            f"{_fmt_opt(sft.get('eager_median_peak_mem_gib'), '.2f')} / {_fmt_opt(sft.get('fused_median_peak_mem_gib'), '.2f')} | "
            f"{'PASS' if g['batch_digests_exact_match']['passed'] else 'FAIL'} | "
            f"{_fmt_opt(s1_d, '.4f', '%')} (<{STEP1_LOSS_DRIFT_LIMIT_PCT:.1f}%) | "
            f"{_fmt_opt(lm_d, '.4f', '%')} (<{LOSS_MEAN_DRIFT_LIMIT_PCT:.1f}%) | "
            f"{'PASS' if sft['judging_gates_passed'] else 'FAIL'} |"
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tier-B end-to-end A/B benchmark (flag=0 vs flag=1) for promoted Inkling-2 Triton kernels."
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="all",
        help="Benchmark tier(s) to execute: micro, sdpo, real_sdpo, decode, sft, or all (default: all).",
    )
    parser.add_argument("--out-json", default=None, help="Optional output path for structured JSON report.")
    parser.add_argument("--out-md", default=None, help="Optional output path for Markdown summary table.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate CLI parsing, gate checks, and JSON/Markdown serialization on CPU without requiring CUDA.",
    )

    # Microbenchmark flags
    parser.add_argument("--micro-warmup", type=int, default=10, help="Warmup iterations for microbenchmarks.")
    parser.add_argument("--micro-iters", type=int, default=50, help="Timed L2-flushed iterations for microbenchmarks.")
    parser.add_argument("--l2-flush-mb", type=int, default=256, help="L2 flush buffer size in MiB (default: 256).")
    parser.add_argument(
        "--router-m-list",
        default="1,16,4096",
        help="Comma-separated token batch sizes M for Inkling-2 router microbenchmark (default: 1,16,4096).",
    )
    parser.add_argument("--router-e", type=int, default=128, help="Number of experts E (default: 128).")
    parser.add_argument("--router-k", type=int, default=8, help="Active top-k experts K (default: 8).")
    parser.add_argument("--router-h", type=int, default=2304, help="Router hidden size H (default: 2304).")
    parser.add_argument("--router-scale", type=float, default=2.5, help="Routed scaling factor (default: 2.5).")
    parser.add_argument("--heavy-tail-seed", type=int, default=42017, help="Heavy-tail outlier seed (default: 42017).")
    parser.add_argument("--div-rows", type=int, default=256, help="Token rows R for divergence microbenchmark.")
    parser.add_argument("--div-vocab", type=int, default=200058, help="Vocab size V (default: 200058).")
    parser.add_argument("--div-temperature", type=float, default=1.5, help="Distillation temperature (default: 1.5).")
    parser.add_argument("--div-jsd-beta", type=float, default=0.5, help="Generalized JSD beta (default: 0.5).")
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        default=False,
        help="Skip torch.compile(mode='max-autotune-no-cudagraphs') baseline in micro mode.",
    )

    # SDPO chunked token_divergence flags
    parser.add_argument("--sdpo-batch", type=int, default=1, help="Batch size for sdpo mode (default: 1).")
    parser.add_argument("--sdpo-seq", type=int, default=1024, help="Sequence length for sdpo mode (default: 1024).")
    parser.add_argument("--sdpo-vocab", type=int, default=200058, help="Vocab size for sdpo mode (default: 200058).")
    parser.add_argument(
        "--sdpo-temperature", type=float, default=1.5, help="Temperature for sdpo mode (default: 1.5)."
    )
    parser.add_argument("--sdpo-jsd-beta", type=float, default=0.5, help="JSD beta for sdpo mode (default: 0.5).")
    parser.add_argument("--sdpo-warmup", type=int, default=3, help="Warmup iterations for sdpo mode (default: 3).")
    parser.add_argument("--sdpo-iters", type=int, default=10, help="Timed iterations for sdpo mode (default: 10).")

    # Real 1-GPU Inkling-2-Mini SDPO training A/B flags
    parser.add_argument(
        "--real-sdpo-batch", type=int, default=1, help="Micro-batch size for real_sdpo mode (default: 1)."
    )
    parser.add_argument(
        "--real-sdpo-seq", type=int, default=1024, help="Sequence length for real_sdpo mode (default: 1024)."
    )
    parser.add_argument(
        "--real-sdpo-response-frac",
        type=float,
        default=0.5,
        help="Fraction of sequence tokens scored as response tokens in real_sdpo mode (default: 0.5).",
    )
    parser.add_argument(
        "--real-sdpo-loss",
        choices=("reverse_kl", "unnormalized_kl", "forward_kl", "jensen_shannon", "compensated_opd"),
        default="compensated_opd",
        help="Primary OPD divergence for real_sdpo mode (default: compensated_opd).",
    )
    parser.add_argument(
        "--real-sdpo-opd-mode",
        choices=("reverse_kl", "forward_kl", "jensen_shannon"),
        default="reverse_kl",
        help="Inner divergence mode when --real-sdpo-loss=compensated_opd (default: reverse_kl).",
    )
    parser.add_argument(
        "--real-sdpo-ref-kl-coef",
        type=float,
        default=0.05,
        help="Weight of Halo default reference_kl_loss (unnormalized_kl) in real_sdpo mode (default: 0.05).",
    )
    parser.add_argument(
        "--real-sdpo-temperature",
        type=float,
        default=1.5,
        help="Distillation temperature for real_sdpo mode (default: 1.5).",
    )
    parser.add_argument(
        "--real-sdpo-jsd-beta", type=float, default=0.5, help="JSD beta for real_sdpo mode (default: 0.5)."
    )
    parser.add_argument(
        "--real-sdpo-lr", type=float, default=1e-4, help="AdamW LR for real_sdpo mode (default: 1e-4)."
    )
    parser.add_argument("--real-sdpo-lora-r", type=int, default=16, help="LoRA rank for real_sdpo mode (default: 16).")
    parser.add_argument(
        "--real-sdpo-lora-alpha", type=int, default=32, help="LoRA alpha for real_sdpo mode (default: 32)."
    )
    parser.add_argument(
        "--real-sdpo-warmup", type=int, default=2, help="Warmup optimizer steps for real_sdpo mode (default: 2)."
    )
    parser.add_argument(
        "--real-sdpo-steps", type=int, default=6, help="Timed optimizer steps for real_sdpo mode (default: 6)."
    )
    parser.add_argument(
        "--real-sdpo-repeats", type=int, default=1, help="Interleaved A/B repeats for real_sdpo mode (default: 1)."
    )
    parser.add_argument(
        "--real-sdpo-with-router",
        action="store_true",
        default=False,
        help="Toggle HALO_FUSED_TOPK_ROUTER together with HALO_FUSED_DISTILLATION_DIVERGENCES in real_sdpo mode.",
    )
    parser.add_argument(
        "--real-sdpo-router-flag",
        choices=("0", "1"),
        default="1",
        help="Fixed HALO_FUSED_TOPK_ROUTER value when --real-sdpo-with-router is off (default: 1).",
    )
    parser.add_argument(
        "--real-sdpo-grad-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable gradient checkpointing in real_sdpo mode (default: enabled).",
    )
    parser.add_argument(
        "--real-sdpo-seed", type=int, default=42, help="Deterministic seed for real_sdpo mode (default: 42)."
    )

    # Decode A/B flags
    parser.add_argument(
        "--model-id",
        default="thinkingmachines/Inkling-2-Mini",
        help="HF model ID or local path for decode A/B (default: thinkingmachines/Inkling-2-Mini).",
    )
    parser.add_argument("--model-revision", default=None, help="Optional HF model revision for decode mode.")
    parser.add_argument("--adapter-path", default=None, help="Optional LoRA adapter path for decode mode.")
    parser.add_argument(
        "--no-merge-adapter",
        action="store_true",
        default=False,
        help="Keep LoRA adapter unmerged in decode mode (default merges adapter when --adapter-path is provided).",
    )
    parser.add_argument(
        "--fast-decode",
        default="triton_gather_mm",
        help="fast_decode backend passed to load_local_hf_model_and_tokenizer (default: triton_gather_mm).",
    )
    parser.add_argument(
        "--decode-max-new-tokens",
        type=int,
        default=128,
        help="Greedy decode max_new_tokens per prompt (default: 128).",
    )
    parser.add_argument(
        "--decode-num-prompts",
        type=int,
        default=len(DEFAULT_DECODE_PROMPTS),
        help="Number of fixed greedy prompts to run in decode mode (default: 4).",
    )

    # Official Tier-B SFT A/B flags
    parser.add_argument(
        "--sft-row",
        default="inkling2-mini-sft-lora-1gpu",
        help="Reference benchmark row for sft mode (default: inkling2-mini-sft-lora-1gpu).",
    )
    parser.add_argument("--point", default="4096x1", help="Reference benchmark point <seq>x<batch> (default: 4096x1).")
    parser.add_argument(
        "--repeats", type=int, default=3, help="Interleaved A/B repeats per side in sft mode (default: 3)."
    )
    parser.add_argument(
        "--sft-steps",
        type=int,
        default=None,
        help="Optional step count recorded for sft mode metadata (compare.py measure runs the row's pinned steps).",
    )
    parser.add_argument(
        "--sft-root", default=None, help="Optional --root scratch directory passed to compare.py measure."
    )
    parser.add_argument(
        "--sft-timeout", type=float, default=1800.0, help="Per-launch timeout in seconds for sft mode."
    )

    # Hidden internal subprocess dispatch flags
    parser.add_argument("--_worker", choices=("sdpo", "real_sdpo", "decode"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-payload-json", default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args._worker is not None:
        if not args._worker_payload_json:
            raise SystemExit("Internal --_worker requires --_worker-payload-json")
        payload_path = Path(args._worker_payload_json)
        if args._worker == "sdpo":
            return _sdpo_worker(payload_path)
        if args._worker == "real_sdpo":
            return _real_sdpo_worker(payload_path)
        return _decode_worker(payload_path)

    selected_modes = ("micro", "sdpo", "decode", "sft") if args.mode == "all" else (args.mode,)
    sections: dict[str, Any] = {}
    if "micro" in selected_modes:
        sections["micro"] = run_micro_benchmark(args)
    if "sdpo" in selected_modes:
        sections["sdpo"] = run_sdpo_benchmark(args)
    if "real_sdpo" in selected_modes:
        sections["real_sdpo"] = run_real_sdpo_benchmark(args)
    if "decode" in selected_modes:
        sections["decode"] = run_decode_benchmark(args)
    if "sft" in selected_modes:
        sections["sft"] = run_sft_benchmark(args)

    all_passed = all(bool(sec.get("passed", False)) for sec in sections.values())
    report: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": _utc_now_iso(),
        "mode": args.mode,
        "dry_run": bool(args.dry_run),
        "all_passed": all_passed,
        "metadata": _gpu_metadata(),
        "sections": sections,
    }
    md_text = format_markdown_report(report)

    if args.out_json:
        out_json_path = Path(args.out_json)
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        logger.info("Wrote JSON report to %s", out_json_path)

    if args.out_md:
        out_md_path = Path(args.out_md)
        out_md_path.parent.mkdir(parents=True, exist_ok=True)
        out_md_path.write_text(md_text, encoding="utf-8")
        logger.info("Wrote Markdown report to %s", out_md_path)

    if not args.out_json and not args.out_md:
        print(md_text)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
