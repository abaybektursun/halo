"""THM-G3 weight-sync scheduling primitives: variable-size ``k``-slot arena makespan, exact quiescence barrier
decomposition (``C_max(pi, theta) = max(C_0(pi), theta + D(pi))``), and VRAM-aware vLLM chunk budgeting.

Matches the verified Lean 4.36 theorems in ``HaloUnified.Wave1.Statements.G3`` (Claims 1, 3, 5, and 7).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from halo.env import fast_weight_sync_enabled
from halo.weight_sync.transport.packed_broadcast import PACKED_BUFFER_BYTES

# High-VRAM accelerators (H200 141 GiB, B200 192 GiB, B300 268 GiB) comfortably stage 3 GiB chunks (2 full
# gpt-oss-20b MoE layers per /update_weights RPC, cutting MoE RPCs 4x and activating vLLM's 2-stream overlap).
_HIGH_VRAM_BYTES = 100 * (1024**3)
_HIGH_VRAM_MULTIPLIER = 3
_STANDARD_VRAM_MULTIPLIER = 2


@dataclass(frozen=True)
class G3Params:
    """Throughput and staging parameters for THM-G3 makespan evaluation."""

    alpha_g: float
    beta_g: float
    alpha_w: float
    beta_w: float
    theta: float
    mem_cap: int
    k_slots: int


def barrier_makespan(no_barrier_makespan: float, theta: float, barrier_tail_d: float) -> float:
    """THM-G3 Claim 3: exact barrier decomposition ``C_max(pi, theta) = max(C_0(pi), theta + D(pi))``."""
    return max(no_barrier_makespan, theta + barrier_tail_d)


def optimal_quiescence_delay(target_makespan: float, quiesce_latency_tau: float, barrier_tail_d: float) -> float:
    """THM-G3 Claim 3: largest non-negative quiescence delay ``t_q*(eta) = max(0, C* - tau - D)`` preserving
    ``C_max(pi, t_q + tau) <= C*``."""
    return max(0.0, target_makespan - quiesce_latency_tau - barrier_tail_d)


def arena_eviction_indices(chunk_sizes: Sequence[int], mem_cap: int, k_slots: int) -> list[int]:
    """For Variant V (variable-size ``k``-slot arena with byte cap ``mem_cap``), compute ``l[i] <= i``: the oldest
    chunk that must have finished wire transmission before chunk ``i`` can enter the arena."""
    if k_slots < 1:
        raise ValueError(f"k_slots must be >= 1, got {k_slots}")
    evict: list[int] = []
    for i, size_i in enumerate(chunk_sizes):
        if size_i > mem_cap:
            raise ValueError(f"Chunk {i} size {size_i} exceeds arena memory cap {mem_cap}")
        # Slot multiplicity bound: at most k_slots chunks alive simultaneously -> chunk i - k_slots must retire.
        slot_bound = max(0, i - k_slots + 1)
        # Byte cap bound: sum_{j=l}^{i} size[j] <= mem_cap.
        running = 0
        byte_bound = i
        for j in range(i, -1, -1):
            if running + chunk_sizes[j] <= mem_cap:
                running += chunk_sizes[j]
                byte_bound = j
            else:
                break
        evict.append(max(slot_bound, byte_bound))
    return evict


def evaluate_fifo_schedule_v(
    chunk_sizes: Sequence[int],
    params: G3Params,
) -> tuple[float, float, float]:
    """Evaluate a FIFO Variant-V schedule on ``chunk_sizes``, returning ``(makespan, no_barrier_c0, barrier_tail_d)``.

    Exact match to ``HaloUnified.Wave1.Core.G3``:
    - ``gamma_i = alpha_g + beta_g * s_i`` (gather duration)
    - ``omega_i = alpha_w + beta_w * s_i`` (wire duration)
    - ``g_end[i] = max(g_end[i-1], w_end[l[i]-1]) + gamma_i``
    - ``w_end[i] = max(theta, w_end[i-1], g_end[i]) + omega_i``
    """
    n = len(chunk_sizes)
    if n == 0:
        return 0.0, 0.0, 0.0
    evict = arena_eviction_indices(chunk_sizes, params.mem_cap, params.k_slots)
    gammas = [params.alpha_g + params.beta_g * s for s in chunk_sizes]
    omegas = [params.alpha_w + params.beta_w * s for s in chunk_sizes]

    def _run(theta: float) -> float:
        g_end = [0.0] * n
        w_end = [0.0] * n
        for i in range(n):
            prev_g = g_end[i - 1] if i > 0 else 0.0
            evict_w = w_end[evict[i] - 1] if evict[i] > 0 else 0.0
            g_end[i] = max(prev_g, evict_w) + gammas[i]
            prev_w = w_end[i - 1] if i > 0 else theta
            w_end[i] = max(theta, prev_w, g_end[i]) + omegas[i]
        return w_end[-1]

    # Exact barrier path D(pi): longest path from the barrier node theta to w_end[n-1].
    neg_inf = float("-inf")
    dg = [neg_inf] * n
    dw = [neg_inf] * n
    for i in range(n):
        from_prev_g = dg[i - 1] if i > 0 else neg_inf
        from_evict = dw[evict[i] - 1] if evict[i] > 0 else neg_inf
        best_g = max(from_prev_g, from_evict)
        dg[i] = best_g + gammas[i] if best_g != neg_inf else neg_inf
        from_prev_w = dw[i - 1] if i > 0 else 0.0
        dw[i] = max(0.0, from_prev_w, dg[i]) + omegas[i]

    c0 = _run(0.0)
    d_tail = dw[-1]
    c_max = barrier_makespan(c0, params.theta, d_tail)
    return c_max, c0, d_tail


def vllm_pack_groups(
    tensors: Sequence[torch.Tensor],
    buffer_size_bytes: int = PACKED_BUFFER_BYTES,
) -> list[list[torch.Tensor]]:
    """Group ``tensors`` identically to vLLM's packed-broadcast receiver: each group closes once its cumulative byte
    size strictly exceeds ``buffer_size_bytes``."""
    groups: list[list[torch.Tensor]] = [[]]
    size = 0
    for tensor in tensors:
        groups[-1].append(tensor)
        size += tensor.nbytes
        if size > buffer_size_bytes:
            groups.append([])
            size = 0
    return [group for group in groups if group]


def recommended_vllm_chunk_bytes(device: torch.device | None, default_budget: int) -> int:
    """VRAM-aware multi-buffer chunk budget for vLLM on CUDA when ``HALO_FAST_WEIGHT_SYNC`` is enabled and the caller
    neither set ``HALO_WEIGHT_SYNC_CHUNK_MB`` nor monkeypatched ``WEIGHT_SYNC_CHUNK_BYTES``.

    Keeping CPU / overridden budgets untouched preserves every transcript and chunk-boundary test verbatim.
    """
    if (
        not fast_weight_sync_enabled()
        or device is None
        or device.type != "cuda"
        or default_budget != PACKED_BUFFER_BYTES
        or "HALO_WEIGHT_SYNC_CHUNK_MB" in os.environ
    ):
        return default_budget
    try:
        total_vram = torch.cuda.get_device_properties(device).total_memory
    except Exception:
        return default_budget
    multiplier = _HIGH_VRAM_MULTIPLIER if total_vram >= _HIGH_VRAM_BYTES else _STANDARD_VRAM_MULTIPLIER
    return default_budget * multiplier
