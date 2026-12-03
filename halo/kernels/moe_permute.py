"""Atomic-free token permute/unpermute and deterministic CSR per-expert bias kernels for grouped-GEMM MoE compute.
Both permute directions reduce through ``inv_map`` in fp32, and expert bias forward/backward stream over CSR ``offs``
in fp32 registers without materializing dense one-hot matrices."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount

_BLOCK_H = 1024
_CSR_MAX_SPLITS = 64
# Saturates 8 waves across H100's 132 SMs while keeping per-split segment loops long enough to hide latency.
_CSR_TARGET_BLOCKS = 1056
_CSR_BLOCK_R = 8
_CSR_MIN_ROWS_PER_SPLIT = 32
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16


def _choose_s_split(n_rows: int, n_experts: int, n_col_tiles: int) -> int:
    """Power-of-two per-expert split count that balances SM occupancy against partial reduction overhead."""
    if n_rows == 0 or n_experts == 0:
        return 1
    need_row_blocks = max(1, triton.cdiv(_CSR_TARGET_BLOCKS, max(1, n_col_tiles)))
    raw_split = triton.cdiv(need_row_blocks, n_experts)
    avg_rows = max(1, n_rows // n_experts)
    limit = max(1, min(_CSR_MAX_SPLITS, raw_split, avg_rows // _CSR_MIN_ROWS_PER_SPLIT))
    splits = 1
    while splits * 2 <= limit:
        splits *= 2
    return splits


@triton.jit
def _segment_bounds(e, split, offs_ptr, S_SPLIT: tl.constexpr):
    start_e = tl.load(offs_ptr + e - 1, mask=(e > 0), other=0).to(tl.int64)
    end_e = tl.load(offs_ptr + e).to(tl.int64)
    seg_len = end_e - start_e
    rows_per_split = (seg_len + S_SPLIT - 1) // S_SPLIT
    r_start = start_e + split.to(tl.int64) * rows_per_split
    r_end = tl.minimum(end_e, r_start + rows_per_split)
    return start_e, end_e, r_start, r_end


@triton.jit
def _reduce_partials_kernel(
    partials_ptr,
    out_ptr,
    width,
    stride_p_e,
    stride_p_s,
    stride_o_e,
    S_SPLIT: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < width
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    base = e * stride_p_e + cols
    for s in tl.static_range(S_SPLIT):
        acc += tl.load(partials_ptr + base + s * stride_p_s, mask=col_mask, other=0.0)
    tl.store(out_ptr + e * stride_o_e + cols, acc, mask=col_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _segmented_csr_sum_stage1_kernel(
    grad_ptr,
    offs_ptr,
    out_ptr,
    n_rows,
    width,
    stride_g,
    stride_o_e,
    stride_o_s,
    S_SPLIT: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid0 = tl.program_id(0)
    e = pid0 // S_SPLIT
    split = pid0 % S_SPLIT
    cols = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < width

    _, _, r_start, r_end = _segment_bounds(e, split, offs_ptr, S_SPLIT)
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)

    if r_start < r_end:
        for r0 in range(r_start, r_end, BLOCK_R):
            r_idx = (r0 + tl.arange(0, BLOCK_R)).to(tl.int64)
            mask = (r_idx < r_end)[:, None] & col_mask[None, :]
            vals = tl.load(grad_ptr + r_idx[:, None] * stride_g + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(vals, axis=0)

    if DIRECT_OUT:
        tl.store(out_ptr + e.to(tl.int64) * stride_o_e + cols, acc, mask=col_mask)
    else:
        off = e.to(tl.int64) * stride_o_e + split.to(tl.int64) * stride_o_s + cols
        tl.store(out_ptr + off, acc, mask=col_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _segmented_bias_add_kernel(
    x_ptr,
    bias_ptr,
    offs_ptr,
    out_ptr,
    n_rows,
    width,
    stride_x,
    stride_b,
    stride_o,
    S_SPLIT: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid0 = tl.program_id(0)
    e = pid0 // S_SPLIT
    split = pid0 % S_SPLIT
    cols = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < width

    _, _, r_start, r_end = _segment_bounds(e, split, offs_ptr, S_SPLIT)
    if r_start >= r_end:
        return

    bias = tl.load(bias_ptr + e.to(tl.int64) * stride_b + cols, mask=col_mask, other=0.0).to(tl.float32)
    for r0 in range(r_start, r_end, BLOCK_R):
        r_idx = (r0 + tl.arange(0, BLOCK_R)).to(tl.int64)
        mask = (r_idx < r_end)[:, None] & col_mask[None, :]
        vals = tl.load(x_ptr + r_idx[:, None] * stride_x + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + r_idx[:, None] * stride_o + cols[None, :], vals + bias[None, :], mask=mask)


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    BLOCK_H: tl.constexpr,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    grid = (n_out, triton.cdiv(hidden, _BLOCK_H))
    _gather_reduce_kernel[grid](
        src,
        weight.contiguous() if weight is not None else src,
        inv_map.contiguous(),
        out,
        src.shape[0],
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        BLOCK_H=_BLOCK_H,
    )
    return out


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight)
    return padded_gather_reduce(src, inv_map, weight)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return grad_expert, None, None, None
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            _weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                expert_out if ctx.weight_grad else grad_expert,
                weights,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                hidden,
                grad_out.stride(0),
                int(ctx.weight_grad),
                BLOCK_H=_BLOCK_H,
            )
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None


def segmented_csr_sum(grad_out: torch.Tensor, offs: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Deterministic, atomic-free segmented CSR sum over expert groups ``offs`` in fp32 registers."""
    n_experts = offs.shape[0]
    n_rows, width = grad_out.shape
    dtype = out_dtype or grad_out.dtype
    if n_rows == 0 or width == 0 or n_experts == 0:
        return torch.zeros((n_experts, width), device=grad_out.device, dtype=dtype)
    if grad_out.stride(-1) != 1 or any(s == 0 for s in grad_out.stride()):
        grad_out = grad_out.contiguous()
    offs_i32 = offs.to(torch.int32) if offs.dtype != torch.int32 else offs
    if not offs_i32.is_contiguous():
        offs_i32 = offs_i32.contiguous()

    block_w = 512 if width > 1024 else 256
    n_col_tiles = triton.cdiv(width, block_w)
    s_split = _choose_s_split(n_rows, n_experts, n_col_tiles)

    if s_split == 1:
        out = torch.empty((n_experts, width), device=grad_out.device, dtype=dtype)
        _segmented_csr_sum_stage1_kernel[(n_experts, n_col_tiles)](
            grad_out,
            offs_i32,
            out,
            n_rows,
            width,
            grad_out.stride(0),
            out.stride(0),
            0,
            S_SPLIT=1,
            DIRECT_OUT=True,
            BLOCK_R=_CSR_BLOCK_R,
            BLOCK_W=block_w,
            num_warps=8,
        )
        return out

    partials = torch.empty((n_experts, s_split, width), device=grad_out.device, dtype=torch.float32)
    _segmented_csr_sum_stage1_kernel[(n_experts * s_split, n_col_tiles)](
        grad_out,
        offs_i32,
        partials,
        n_rows,
        width,
        grad_out.stride(0),
        partials.stride(0),
        partials.stride(1),
        S_SPLIT=s_split,
        DIRECT_OUT=False,
        BLOCK_R=_CSR_BLOCK_R,
        BLOCK_W=block_w,
        num_warps=8,
    )
    out = torch.empty((n_experts, width), device=grad_out.device, dtype=dtype)
    stage2_bw = 64 if n_experts <= 8 else (128 if n_experts <= 32 else 256)
    _reduce_partials_kernel[(n_experts, triton.cdiv(width, stage2_bw))](
        partials,
        out,
        width,
        partials.stride(0),
        partials.stride(1),
        out.stride(0),
        S_SPLIT=s_split,
        BLOCK_W=stage2_bw,
        num_warps=4,
    )
    return out


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. Backward uses deterministic CSR reduction when ``offs`` is supplied on
    CUDA and falls back to one-hot cuBLAS GEMM otherwise so unsorted or CPU callers keep full parity."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor, offs: torch.Tensor | None = None):
        ctx.uses_csr = offs is not None and bias.is_cuda
        ctx.bias_dtype = bias.dtype
        ctx.num_experts = bias.shape[0]
        if ctx.uses_csr:
            ctx.save_for_backward(offs)
        else:
            ctx.save_for_backward(eids)
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        if ctx.uses_csr:
            (offs,) = ctx.saved_tensors
            return segmented_csr_sum(grad_out, offs, out_dtype=ctx.bias_dtype), None, None
        (eids,) = ctx.saved_tensors
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None, None


class _MoEExpertBiasAdd(torch.autograd.Function):
    """Fused ``x + bias[eids]`` over CSR expert offsets ``offs`` with zero ``[N_sorted, dim]`` broadcast allocation."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, bias: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        n_rows, width = x.shape
        out_dtype = torch.promote_types(x.dtype, bias.dtype)
        ctx.save_for_backward(offs if ctx.needs_input_grad[1] else None)
        ctx.bias_dtype = bias.dtype
        if n_rows == 0 or width == 0:
            return torch.empty((n_rows, width), device=x.device, dtype=out_dtype)
        if x.stride(-1) != 1 or not x.is_contiguous():
            x = x.contiguous()
        if bias.stride(-1) != 1:
            bias = bias.contiguous()
        offs_i32 = offs.to(torch.int32) if offs.dtype != torch.int32 else offs
        if not offs_i32.is_contiguous():
            offs_i32 = offs_i32.contiguous()

        out = torch.empty((n_rows, width), device=x.device, dtype=out_dtype)
        n_experts = offs_i32.shape[0]
        block_w = 512 if width > 1024 else 256
        n_col_tiles = triton.cdiv(width, block_w)
        s_split = _choose_s_split(n_rows, n_experts, n_col_tiles)
        _segmented_bias_add_kernel[(n_experts * s_split, n_col_tiles)](
            x,
            bias,
            offs_i32,
            out,
            n_rows,
            width,
            x.stride(0),
            bias.stride(0),
            out.stride(0),
            S_SPLIT=s_split,
            BLOCK_R=_CSR_BLOCK_R,
            BLOCK_W=block_w,
            num_warps=8,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (offs,) = ctx.saved_tensors
        grad_x = grad_out if ctx.needs_input_grad[0] else None
        grad_bias = segmented_csr_sum(grad_out, offs, out_dtype=ctx.bias_dtype) if ctx.needs_input_grad[1] else None
        return grad_x, grad_bias, None


def add_expert_bias(x: torch.Tensor, bias: torch.Tensor, eids: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Add per-expert ``bias`` to CSR-sorted rows ``x``: fused CSR forward/backward on CUDA, eager fallback off CUDA."""
    if x.is_cuda:
        return _MoEExpertBiasAdd.apply(x, bias, offs)
    return x + MoEExpertBiasGather.apply(bias, eids, offs)


def warm_permute_kernels(num_tokens: int, hidden: int, top_k: int, device: torch.device, dtype: torch.dtype) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
        if device.type == "cuda":
            offs = torch.tensor([1], dtype=torch.int32, device=device)
            bias = torch.zeros((1, width), device=device, dtype=value_dtype, requires_grad=True)
            out = _MoEExpertBiasAdd.apply(rows, bias, offs)
            torch.autograd.grad(out.sum(), bias)
