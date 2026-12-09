"""Batched Triton GPU packing and layout conversion for native expert and attention LoRA adapters.

Fuses `[E, K, r] -> [E, r, K]` transpose, `[E, r, N] -> [E, N, r]` fp32 scaling + gate/up interleaving,
and checkpoint gather copies into a single GPU wire arena for one pinned async D2H DMA transfer."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl


@triton.jit
def _batched_expert_lora_a_transpose_kernel(
    rank_src_ptrs,
    dst_ptrs,
    e_local_arr,
    k_arr,
    r_arr,
    EP_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Batched transpose ``[E, K, r] -> [E, r, K]`` across layers, projections, and any ``EP_SIZE``."""
    pid_k = tl.program_id(0)
    pid_e = tl.program_id(1)
    pid_t = tl.program_id(2)

    e_loc = tl.load(e_local_arr + pid_t)
    if pid_e >= e_loc * EP_SIZE:
        return

    K = tl.load(k_arr + pid_t)
    r = tl.load(r_arr + pid_t)
    k0 = pid_k * BLOCK_K
    if k0 >= K:
        return

    rank_idx = pid_e // e_loc
    e_src = pid_e - rank_idx * e_loc
    base_src = tl.load(rank_src_ptrs + pid_t * EP_SIZE + rank_idx).to(tl.pointer_type(tl.bfloat16))
    base_dst = tl.load(dst_ptrs + pid_t).to(tl.pointer_type(tl.bfloat16))

    k_offs = k0 + tl.arange(0, BLOCK_K)
    r_offs = tl.arange(0, BLOCK_R)
    mask = (k_offs[:, None] < K) & (r_offs[None, :] < r)
    tile = tl.load(
        base_src + (e_src.to(tl.int64) * K + k_offs[:, None].to(tl.int64)) * r + r_offs[None, :], mask=mask, other=0.0
    )
    tile_t = tl.trans(tile)

    dst_mask = (r_offs[:, None] < r) & (k_offs[None, :] < K)
    tl.store(
        base_dst + (pid_e.to(tl.int64) * r + r_offs[:, None].to(tl.int64)) * K + k_offs[None, :], tile_t, mask=dst_mask
    )


@triton.jit
def _batched_expert_lora_b_scale_interleave_transpose_kernel(
    rank_src_ptrs,
    dst_ptrs,
    e_local_arr,
    n_arr,
    r_arr,
    interleave_arr,
    scaling,
    EP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Batched ``(B.float() * scaling).to(bf16)`` + optional gate/up interleave + transpose ``[E, r, N] -> [E, N, r]``."""
    pid_n = tl.program_id(0)
    pid_e = tl.program_id(1)
    pid_t = tl.program_id(2)

    e_loc = tl.load(e_local_arr + pid_t)
    if pid_e >= e_loc * EP_SIZE:
        return

    N = tl.load(n_arr + pid_t)
    r = tl.load(r_arr + pid_t)
    is_interleave = tl.load(interleave_arr + pid_t)
    rank_idx = pid_e // e_loc
    e_src = pid_e - rank_idx * e_loc

    base_src = tl.load(rank_src_ptrs + pid_t * EP_SIZE + rank_idx).to(tl.pointer_type(tl.bfloat16))
    base_dst = tl.load(dst_ptrs + pid_t).to(tl.pointer_type(tl.bfloat16))
    r_offs = tl.arange(0, BLOCK_R)

    if is_interleave != 0:
        M = N // 2
        m0 = pid_n * BLOCK_N
        if m0 >= M:
            return
        m_offs = m0 + tl.arange(0, BLOCK_N)
        mask_inter = (r_offs[:, None] < r) & (m_offs[None, :] < M)
        row_base = base_src + (e_src.to(tl.int64) * r + r_offs[:, None].to(tl.int64)) * N
        g = tl.load(row_base + m_offs[None, :], mask=mask_inter, other=0.0).to(tl.float32)
        u = tl.load(row_base + M + m_offs[None, :], mask=mask_inter, other=0.0).to(tl.float32)

        joined = tl.reshape(
            tl.join((g * scaling).to(tl.bfloat16), (u * scaling).to(tl.bfloat16)), [BLOCK_R, 2 * BLOCK_N]
        )
        out_rows = (2 * m0) + tl.arange(0, 2 * BLOCK_N)
        inter_out_mask = (out_rows[:, None] < N) & (r_offs[None, :] < r)
        tl.store(
            base_dst + (pid_e.to(tl.int64) * N + out_rows[:, None].to(tl.int64)) * r + r_offs[None, :],
            tl.trans(joined),
            mask=inter_out_mask,
        )
    else:
        n0 = pid_n * BLOCK_N
        if n0 >= N:
            return
        n_offs = n0 + tl.arange(0, BLOCK_N)
        mask_plain = (r_offs[:, None] < r) & (n_offs[None, :] < N)
        val = tl.load(
            base_src + (e_src.to(tl.int64) * r + r_offs[:, None].to(tl.int64)) * N + n_offs[None, :],
            mask=mask_plain,
            other=0.0,
        ).to(tl.float32)
        out_t = tl.trans((val * scaling).to(tl.bfloat16))
        plain_out_mask = (n_offs[:, None] < N) & (r_offs[None, :] < r)
        tl.store(
            base_dst + (pid_e.to(tl.int64) * N + n_offs[:, None].to(tl.int64)) * r + r_offs[None, :],
            out_t,
            mask=plain_out_mask,
        )


@triton.jit
def _batched_2d_attn_scale_copy_kernel(src_ptrs, dst_ptrs, numel_arr, scale_arr, BLOCK_SIZE: tl.constexpr):
    """Batched copy and optional fp32 scaling for contiguous 2-D attention LoRA tensors."""
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
    n = tl.load(numel_arr + pid_t)
    off0 = pid_b * BLOCK_SIZE
    if off0 >= n:
        return
    offs = off0 + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    s_ptr = tl.load(src_ptrs + pid_t).to(tl.pointer_type(tl.bfloat16))
    d_ptr = tl.load(dst_ptrs + pid_t).to(tl.pointer_type(tl.bfloat16))
    x = tl.load(s_ptr + offs, mask=mask, other=0.0)
    sc = tl.load(scale_arr + pid_t).to(tl.float32)
    x_sc = (x.to(tl.float32) * sc).to(tl.bfloat16)
    tl.store(d_ptr + offs, tl.where(sc != 1.0, x_sc, x), mask=mask)


@triton.jit
def _batched_expert_gather_copy_kernel(
    rank_src_ptrs,
    dst_ptrs,
    local_elems_arr,
    ELEM_BYTES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Copy ``rank_src[rank_idx][tensor]`` directly into concatenated ``dst[tensor][rank_idx]`` for checkpoints."""
    pid_blk = tl.program_id(0)
    pid_rank = tl.program_id(1)
    pid_t = tl.program_id(2)
    n = tl.load(local_elems_arr + pid_t)
    off0 = pid_blk * BLOCK_SIZE
    if off0 >= n:
        return
    offs = off0 + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    ep_size = tl.num_programs(1)
    dtype_ptr = tl.pointer_type(tl.uint16 if ELEM_BYTES == 2 else tl.uint32)
    s_ptr = tl.load(rank_src_ptrs + pid_t * ep_size + pid_rank).to(dtype_ptr)
    d_ptr = tl.load(dst_ptrs + pid_t).to(dtype_ptr) + pid_rank.to(tl.int64) * n
    vals = tl.load(s_ptr + offs, mask=mask, other=0)
    tl.store(d_ptr + offs, vals, mask=mask)


def pack_expert_wire_adapters_gpu(
    expert_specs: Sequence[tuple[str, str, str, tuple[int, ...], Sequence[torch.Tensor]]],
    scaling: float,
    *,
    ep_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Transform and coalesce expert LoRA shards into wire layout on GPU, then copy in one pinned async DMA.

    Each entry in ``expert_specs`` is ``(wire_key, attr, side, local_shape, per_rank_gpu_tensors)`` where ``side`` is
    ``"A"`` or ``"B"`` and ``len(per_rank_gpu_tensors) == ep_size``. Returns a dict mapping ``wire_key`` to pinned CPU
    bf16 tensors ready for directory publish or HTTP serialization.
    """
    if not expert_specs:
        return {}

    entries: list[tuple[str, tuple[int, ...], int, int]] = []
    total_elems = 0
    for wire_key, _, _, local_shape, rank_tensors in expert_specs:
        if len(rank_tensors) != ep_size:
            raise ValueError(f"{wire_key}: expected {ep_size} per-rank tensors, got {len(rank_tensors)}")
        e_tot = local_shape[0] * ep_size
        wire_shape = (e_tot, local_shape[2], local_shape[1])
        n = e_tot * local_shape[1] * local_shape[2]
        entries.append((wire_key, wire_shape, total_elems, n))
        total_elems += n

    gpu_wire_arena = torch.empty(total_elems, dtype=torch.bfloat16, device=device)
    pinned_host_arena = torch.empty(total_elems, dtype=torch.bfloat16, pin_memory=True)

    a_src_ptrs: list[int] = []
    a_dst_ptrs: list[int] = []
    a_eloc: list[int] = []
    a_k: list[int] = []
    a_r: list[int] = []

    b_src_ptrs: list[int] = []
    b_dst_ptrs: list[int] = []
    b_eloc: list[int] = []
    b_n: list[int] = []
    b_r: list[int] = []
    b_inter: list[int] = []

    keep_alive: list[torch.Tensor] = []
    max_k = max_n = max_e_loc = max_r = 0
    for (wire_key, attr, side, local_shape, rank_tensors), (_, _, off, _) in zip(expert_specs, entries, strict=True):
        bf16_ranks = [
            t if t.dtype == torch.bfloat16 and t.is_contiguous() else t.to(torch.bfloat16).contiguous()
            for t in rank_tensors
        ]
        keep_alive.extend(bf16_ranks)
        dst_ptr = gpu_wire_arena[off:].data_ptr()
        e_loc = local_shape[0]
        max_e_loc = max(max_e_loc, e_loc)
        if side == "A":
            k_dim, r_dim = local_shape[1], local_shape[2]
            a_src_ptrs.extend(t.data_ptr() for t in bf16_ranks)
            a_dst_ptrs.append(dst_ptr)
            a_eloc.append(e_loc)
            a_k.append(k_dim)
            a_r.append(r_dim)
            max_k = max(max_k, k_dim)
            max_r = max(max_r, r_dim)
        elif side == "B":
            r_dim, n_dim = local_shape[1], local_shape[2]
            inter = 1 if attr == "gate_up_proj" else 0
            b_src_ptrs.extend(t.data_ptr() for t in bf16_ranks)
            b_dst_ptrs.append(dst_ptr)
            b_eloc.append(e_loc)
            b_n.append(n_dim)
            b_r.append(r_dim)
            b_inter.append(inter)
            max_n = max(max_n, n_dim // 2 if inter else n_dim)
            max_r = max(max_r, r_dim)
        else:
            raise ValueError(f"Expected expert LoRA side 'A' or 'B', got {side!r} for {wire_key!r}")

    block_r = max(16, triton.next_power_of_2(max_r))
    e_tot_max = max_e_loc * ep_size
    if a_dst_ptrs:
        block_k = 64
        _batched_expert_lora_a_transpose_kernel[(triton.cdiv(max_k, block_k), e_tot_max, len(a_dst_ptrs))](
            torch.tensor(a_src_ptrs, dtype=torch.int64, device=device),
            torch.tensor(a_dst_ptrs, dtype=torch.int64, device=device),
            torch.tensor(a_eloc, dtype=torch.int32, device=device),
            torch.tensor(a_k, dtype=torch.int32, device=device),
            torch.tensor(a_r, dtype=torch.int32, device=device),
            EP_SIZE=ep_size,
            BLOCK_K=block_k,
            BLOCK_R=block_r,
            num_warps=4,
        )

    if b_dst_ptrs:
        block_n = 64
        _batched_expert_lora_b_scale_interleave_transpose_kernel[
            (triton.cdiv(max_n, block_n), e_tot_max, len(b_dst_ptrs))
        ](
            torch.tensor(b_src_ptrs, dtype=torch.int64, device=device),
            torch.tensor(b_dst_ptrs, dtype=torch.int64, device=device),
            torch.tensor(b_eloc, dtype=torch.int32, device=device),
            torch.tensor(b_n, dtype=torch.int32, device=device),
            torch.tensor(b_r, dtype=torch.int32, device=device),
            torch.tensor(b_inter, dtype=torch.int32, device=device),
            float(scaling),
            EP_SIZE=ep_size,
            BLOCK_N=block_n,
            BLOCK_R=block_r,
            num_warps=4,
        )

    pinned_host_arena.copy_(gpu_wire_arena, non_blocking=True)
    torch.cuda.current_stream(device).synchronize()
    keep_alive.clear()
    return {wire_key: pinned_host_arena[off : off + n].view(wire_shape) for wire_key, wire_shape, off, n in entries}


def pack_expert_checkpoint_adapters_gpu(
    ckpt_specs: Sequence[tuple[str, tuple[int, ...], Sequence[torch.Tensor]]],
    *,
    ep_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Gather per-rank expert LoRAs into contiguous ``[E, ...]`` CPU checkpoint views in one pinned DMA."""
    if not ckpt_specs:
        return {}
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"Unsupported adapter dtype for coalesced GPU copy: {dtype}")

    entries: list[tuple[str, tuple[int, ...], int, int]] = []
    src_ptrs: list[int] = []
    local_elems: list[int] = []
    total_elems = 0
    max_local = 0
    for key, local_shape, rank_tensors in ckpt_specs:
        n_loc = 1
        for dim in local_shape:
            n_loc *= dim
        n_tot = n_loc * ep_size
        global_shape = (local_shape[0] * ep_size, *local_shape[1:])
        entries.append((key, global_shape, total_elems, n_tot))
        src_ptrs.extend(t.data_ptr() for t in rank_tensors)
        local_elems.append(n_loc)
        max_local = max(max_local, n_loc)
        total_elems += n_tot

    gpu_arena = torch.empty(total_elems, dtype=dtype, device=device)
    pinned_host_arena = torch.empty(total_elems, dtype=dtype, pin_memory=True)
    dst_ptrs = [gpu_arena[off:].data_ptr() for _, _, off, _ in entries]
    if max_local > 0:
        block_size = 1024
        _batched_expert_gather_copy_kernel[(triton.cdiv(max_local, block_size), ep_size, len(ckpt_specs))](
            torch.tensor(src_ptrs, dtype=torch.int64, device=device),
            torch.tensor(dst_ptrs, dtype=torch.int64, device=device),
            torch.tensor(local_elems, dtype=torch.int32, device=device),
            ELEM_BYTES=gpu_arena.element_size(),
            BLOCK_SIZE=block_size,
            num_warps=4,
        )

    pinned_host_arena.copy_(gpu_arena, non_blocking=True)
    torch.cuda.current_stream(device).synchronize()
    return {key: pinned_host_arena[off : off + n].view(shape) for key, shape, off, n in entries}


def pack_attn_wire_adapters_gpu(
    attn_tensors: Sequence[tuple[str, torch.Tensor]],
    scaling: float,
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Scale and copy 2-D GPU attention LoRA tensors into wire layout via one pinned DMA."""
    if not attn_tensors:
        return {}
    entries: list[tuple[str, tuple[int, ...], int, int]] = []
    src_ptrs: list[int] = []
    numel_list: list[int] = []
    scale_list: list[float] = []
    keep_alive: list[torch.Tensor] = []
    total_elems = 0
    max_n = 0
    for wire_key, tensor in attn_tensors:
        t = tensor.detach()
        if t.dtype != torch.bfloat16 or not t.is_contiguous():
            t = t.to(torch.bfloat16).contiguous()
        keep_alive.append(t)
        n = int(t.numel())
        entries.append((wire_key, tuple(t.shape), total_elems, n))
        src_ptrs.append(t.data_ptr())
        numel_list.append(n)
        scale_list.append(float(scaling) if ".lora_B." in wire_key else 1.0)
        total_elems += n
        max_n = max(max_n, n)

    gpu_arena = torch.empty(total_elems, dtype=torch.bfloat16, device=device)
    pinned_host_arena = torch.empty(total_elems, dtype=torch.bfloat16, pin_memory=True)
    dst_ptrs = [gpu_arena[off:].data_ptr() for _, _, off, _ in entries]
    if max_n > 0:
        block_size = 1024
        _batched_2d_attn_scale_copy_kernel[(triton.cdiv(max_n, block_size), len(entries))](
            torch.tensor(src_ptrs, dtype=torch.int64, device=device),
            torch.tensor(dst_ptrs, dtype=torch.int64, device=device),
            torch.tensor(numel_list, dtype=torch.int32, device=device),
            torch.tensor(scale_list, dtype=torch.float32, device=device),
            BLOCK_SIZE=block_size,
            num_warps=4,
        )

    pinned_host_arena.copy_(gpu_arena, non_blocking=True)
    torch.cuda.current_stream(device).synchronize()
    keep_alive.clear()
    return {wire_key: pinned_host_arena[off : off + n].view(shape) for wire_key, shape, off, n in entries}
