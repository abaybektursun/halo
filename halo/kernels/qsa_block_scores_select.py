"""Fused forward-only Triton kernel for Qwen Sparse Attention (QSA) indexer block
scoring and top-k selection with tie detection, default-on via
``HALO_FUSED_QSA_BLOCK_SCORES`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

from __future__ import annotations

import math

import torch

from halo.kernels.fused_profile import fused_kernel_enabled

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_INT_DTYPES = (torch.int16, torch.int32, torch.int64)


def fused_qsa_block_scores_enabled() -> bool:
    """Return whether the fused Triton QSA block-scoring and selection kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_QSA_BLOCK_SCORES", True)


def _next_pow2(x: int) -> int:
    return 1 << max(0, (int(x) - 1).bit_length())


@torch.no_grad()
def eager_qsa_block_scores_select(
    queries: torch.Tensor,
    pooled: torch.Tensor,
    complete: torch.Tensor,
    blocks: int,
    block_topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact eager reference matching ``halo.models.families.qwen4_exp.sparse_attention._select_tile``."""
    columns = torch.arange(block_topk, device=queries.device)
    every_block = torch.where(columns < complete.unsqueeze(-1), columns, -1)
    if blocks <= block_topk:
        return every_block, torch.zeros_like(complete, dtype=torch.bool)
    raw = torch.matmul(queries.float(), pooled[:blocks].float().transpose(-1, -2)).transpose(-1, -2)
    scores = torch.relu(raw).sum(dim=-1) / math.sqrt(pooled.shape[-1])
    scores = scores.masked_fill(torch.arange(blocks, device=queries.device) >= complete.unsqueeze(-1), -torch.inf)
    values, top = scores.topk(block_topk + 1, dim=-1)
    sparse = complete > block_topk
    selected = torch.where(sparse.unsqueeze(-1), top[:, :block_topk], every_block)
    return selected, sparse & (values[:, block_topk - 1] == values[:, block_topk])


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _can_use_triton_qsa_block_scores(
    queries: torch.Tensor,
    pooled: torch.Tensor,
    complete: torch.Tensor,
    blocks: int,
    block_topk: int,
) -> bool:
    return (
        _HAS_TRITON
        and fused_qsa_block_scores_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(queries)
        and _is_plain_cuda_tensor(pooled)
        and _is_plain_cuda_tensor(complete)
        and queries.device == pooled.device == complete.device
        and queries.dim() >= 2
        and pooled.dim() == 2
        and queries.shape[-1] == pooled.shape[-1]
        and blocks >= 0
        and blocks <= pooled.shape[0]
        and block_topk >= 1
        and queries.dtype in _TRITON_DTYPES
        and pooled.dtype in _TRITON_DTYPES
        and complete.dtype in _INT_DTYPES
        and not queries.requires_grad
        and not pooled.requires_grad
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["B", "stride_qn", "stride_on"])
    def _qsa_fused_kernel(
        q_ptr,
        p_ptr,
        c_ptr,
        sel_ptr,
        tied_ptr,
        out_ptr,
        H,
        D,
        B,
        stride_qn,
        stride_qh,
        stride_qd,
        stride_pb,
        stride_pd,
        stride_on,
        sqrt_d,
        TOPK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
        CAND: tl.constexpr,
        FUSED: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        qi = tl.program_id(0).to(tl.int64)
        q_base = q_ptr + qi * stride_qn

        cpos = tl.arange(0, CAND)
        cand = tl.full((CAND,), -1, dtype=tl.int64)

        if FUSED:
            c = tl.load(c_ptr + qi)
            sparse = c > TOPK
            c_eff = tl.where(sparse, tl.minimum(c, B), 0)
            t_lo = 0
            t_hi = ((c_eff + (BLOCK_B - 1)) // BLOCK_B).to(tl.int32)
        else:
            t_lo = tl.program_id(1)
            t_hi = t_lo + 1

        for t in range(t_lo, t_hi):
            offs_b = t * BLOCK_B + tl.arange(0, BLOCK_B)
            b_mask = offs_b < B
            offs_b64 = offs_b.to(tl.int64)

            s = tl.zeros((BLOCK_B,), dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                offs_h = h0 + tl.arange(0, BLOCK_H)
                h_mask = offs_h < H
                acc = tl.zeros((BLOCK_H, BLOCK_B), dtype=tl.float32)
                for k0 in range(0, D, BLOCK_K):
                    offs_k = k0 + tl.arange(0, BLOCK_K)
                    k_mask = offs_k < D
                    a = tl.load(
                        q_base + offs_h[:, None].to(tl.int64) * stride_qh + offs_k[None, :].to(tl.int64) * stride_qd,
                        mask=h_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    )
                    b = tl.load(
                        p_ptr + offs_k[:, None].to(tl.int64) * stride_pd + offs_b64[None, :] * stride_pb,
                        mask=k_mask[:, None] & b_mask[None, :],
                        other=0.0,
                    )
                    if USE_IEEE:  # noqa: SIM108 - Triton constexpr branch
                        acc = tl.dot(a, b, acc, input_precision="ieee")
                    else:
                        acc = tl.dot(a, b, acc)
                s += tl.sum(tl.maximum(acc, 0.0), axis=0)

            s = s / sqrt_d

            if FUSED:
                # Non-negative fp32 scores have order-preserving int32 bit patterns; pack (score, -index).
                s = tl.where(s > 0.0, s, 0.0)
                bits = s.to(tl.int32, bitcast=True).to(tl.int64)
                keys = (bits << 32) | (0x7FFFFFFF - offs_b64)
                valid = b_mask & (offs_b64 < c)
                keys = tl.where(valid, keys, -1)
                for j in range(0, TOPK + 1):
                    m = tl.max(keys, axis=0)
                    pos = t * (TOPK + 1) + j
                    cand = tl.where(cpos == pos, m, cand)
                    keys = tl.where(keys == m, -1, keys)
            else:
                tl.store(out_ptr + qi * stride_on + offs_b64, s, mask=b_mask)

        if FUSED:
            last = c * 0 - 1
            for j in range(0, TOPK):
                m = tl.max(cand, axis=0)
                idx = 0x7FFFFFFF - (m & 0xFFFFFFFF)
                j64 = c * 0 + j
                dense = tl.where(c > j64, j64, -1)
                out = tl.where(sparse, idx, dense)
                tl.store(sel_ptr + qi * TOPK + j, out)
                last = m
                cand = tl.where(cand == m, -1, cand)
            nxt = tl.max(cand, axis=0)
            tied = sparse & ((last >> 32) == (nxt >> 32))
            tl.store(tied_ptr + qi, tied.to(tl.uint8))

    @triton.jit(do_not_specialize=["N"])
    def _qsa_dense_kernel(complete_ptr, sel_ptr, tied_ptr, N, TOPK: tl.constexpr):
        q = tl.program_id(0).to(tl.int64)
        if q >= N:
            return
        c = tl.load(complete_ptr + q)
        for j in range(0, TOPK):
            j64 = c * 0 + j
            dense = tl.where(c > j64, j64, -1)
            tl.store(sel_ptr + q * TOPK + j, dense)
        tl.store(tied_ptr + q, (c * 0).to(tl.uint8))


def _launch_triton_qsa_block_scores_select(
    queries: torch.Tensor,
    pooled: torch.Tensor,
    complete: torch.Tensor,
    blocks: int,
    block_topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    k = int(block_topk)
    b_count = int(blocks)
    device = queries.device
    out_shape = tuple(complete.shape)
    comp = complete.reshape(-1)
    if comp.dtype != torch.int64:
        comp = comp.to(torch.int64)
    comp = comp.contiguous()
    n_queries = comp.numel()

    selected = torch.empty((n_queries, k), dtype=torch.int64, device=device)
    tied_u8 = torch.empty((n_queries,), dtype=torch.uint8, device=device)

    if n_queries == 0:
        return selected.reshape(out_shape + (k,)), tied_u8.view(torch.bool).reshape(out_shape)

    if b_count <= k:
        _qsa_dense_kernel[(n_queries,)](comp, selected, tied_u8, n_queries, TOPK=k)
        return selected.reshape(out_shape + (k,)), tied_u8.view(torch.bool).reshape(out_shape)

    heads, head_dim = queries.shape[-2], queries.shape[-1]
    q = queries.reshape(-1, heads, head_dim)
    p = pooled[:b_count]
    if q.dtype != p.dtype or q.dtype not in _TRITON_DTYPES:
        q = q.to(torch.float32)
        p = p.to(torch.float32)
    use_ieee = q.dtype == torch.float32

    block_h = min(64, max(16, _next_pow2(heads)))
    block_k = min(64, max(16, _next_pow2(head_dim)))
    block_b = min(128, max(16, _next_pow2(b_count)))
    ntiles = triton.cdiv(b_count, block_b)
    ncand = ntiles * (k + 1)
    sqrt_d = float(math.sqrt(head_dim))

    if ncand <= 1024:
        cand = max(16, _next_pow2(ncand))
        _qsa_fused_kernel[(n_queries,)](
            q,
            p,
            comp,
            selected,
            tied_u8,
            tied_u8,
            heads,
            head_dim,
            b_count,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            p.stride(0),
            p.stride(1),
            0,
            sqrt_d,
            TOPK=k,
            BLOCK_H=block_h,
            BLOCK_B=block_b,
            BLOCK_K=block_k,
            CAND=cand,
            FUSED=True,
            USE_IEEE=use_ieee,
            num_warps=4,
            num_stages=1,
        )
        return selected.reshape(out_shape + (k,)), tied_u8.view(torch.bool).reshape(out_shape)

    # Very large block counts: fused scoring kernel + torch.topk selection.
    scores = torch.empty((n_queries, b_count), dtype=torch.float32, device=device)
    _qsa_fused_kernel[(n_queries, ntiles)](
        q,
        p,
        comp,
        selected,
        tied_u8,
        scores,
        heads,
        head_dim,
        b_count,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        p.stride(0),
        p.stride(1),
        scores.stride(0),
        sqrt_d,
        TOPK=k,
        BLOCK_H=block_h,
        BLOCK_B=block_b,
        BLOCK_K=block_k,
        CAND=16,
        FUSED=False,
        USE_IEEE=use_ieee,
        num_warps=4,
        num_stages=1,
    )
    columns = torch.arange(k, device=device)
    every_block = torch.where(columns < comp.unsqueeze(-1), columns, -1)
    masked = scores.masked_fill(torch.arange(b_count, device=device) >= comp.unsqueeze(-1), -torch.inf)
    values, top = masked.topk(k + 1, dim=-1, sorted=True)
    sparse = comp > k
    sel = torch.where(sparse.unsqueeze(-1), top[:, :k], every_block)
    tied = sparse & (values[:, k - 1] == values[:, k])
    return sel.reshape(out_shape + (k,)), tied.reshape(out_shape)


@torch.no_grad()
def fused_qsa_block_scores_select(
    queries: torch.Tensor,
    pooled: torch.Tensor,
    complete: torch.Tensor,
    blocks: int,
    block_topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-``block_topk`` QSA blocks and tie flags using the fused Triton kernel on CUDA when enabled."""
    if not _can_use_triton_qsa_block_scores(queries, pooled, complete, int(blocks), int(block_topk)):
        return eager_qsa_block_scores_select(queries, pooled, complete, int(blocks), int(block_topk))
    with torch.autocast(device_type=queries.device.type, enabled=False):
        return _launch_triton_qsa_block_scores_select(queries, pooled, complete, int(blocks), int(block_topk))
