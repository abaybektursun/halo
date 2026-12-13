"""``torch.nn.functional.grouped_mm`` with conditional backward saves, broadcast-grad materialization, and a zero-sync
Triton grouped-GEMM fallback for SM89 GPUs where PyTorch's CUTLASS kernel is unsupported."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function

from halo.hardware import supports_grouped_mm

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


@triton.jit
def _grouped_mm_tile_plan_kernel(offs_ptr, tile_offs_ptr, E, E_PAD: tl.constexpr, BM: tl.constexpr):
    """Inclusive prefix sum of per-expert row-tile counts so CTAs map dynamically with zero host sync."""
    e = tl.arange(0, E_PAD)
    valid = e < E
    prev_end = tl.load(offs_ptr + e - 1, mask=(e > 0) & valid, other=0)
    end = tl.load(offs_ptr + e, mask=valid, other=0)
    counts = tl.maximum(end - prev_end, 0)
    tiles = tl.where(valid, (counts + BM - 1) // BM, 0)
    tl.store(tile_offs_ptr + e, tl.cumsum(tiles, axis=0), mask=valid)


@triton.jit(do_not_specialize=["M"])
def _triton_grouped_mm_nt_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    offs_ptr,
    tile_offs_ptr,
    M,
    E: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Grouped ``A[M, K] @ B[E, K, N] -> C[M, N]`` over packed groups defined by ``offs_ptr``."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    total_tiles = tl.load(tile_offs_ptr + E - 1)
    if pid_m >= total_tiles:
        return

    lo = 0
    hi = E - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        t_mid = tl.load(tile_offs_ptr + mid)
        lo = tl.where(t_mid <= pid_m, mid + 1, lo)
        hi = tl.where(t_mid <= pid_m, hi, mid)
    e = lo

    prev_tiles = tl.load(tile_offs_ptr + e - 1, mask=e > 0, other=0)
    start_e = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
    end_e = tl.load(offs_ptr + e)
    row0 = start_e + (pid_m - prev_tiles) * BM
    col0 = pid_n * BN
    if row0 >= end_e or col0 >= N:
        return

    offs_m = row0 + tl.arange(0, BM)
    offs_n = col0 + tl.arange(0, BN)
    mask_m = offs_m < end_e
    mask_n = offs_n < N
    b_base = b_ptr + e.to(tl.int64) * stride_be

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        if EVEN_K:
            a_mask = mask_m[:, None]
            b_mask = mask_n[None, :] if not EVEN_N else None
        else:
            mask_k = offs_k < K
            a_mask = mask_m[:, None] & mask_k[None, :]
            b_mask = mask_k[:, None] & mask_n[None, :] if not EVEN_N else mask_k[:, None]
        a_tile = tl.load(
            a_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_k[None, :] * stride_ak, mask=a_mask, other=0.0
        )
        b_ptrs = b_base + offs_k[:, None].to(tl.int64) * stride_bk + offs_n[None, :] * stride_bn
        b_tile = tl.load(b_ptrs) if b_mask is None else tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a_tile, b_tile.to(a_tile.dtype), acc)

    c_ptrs = c_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_n[None, :] * stride_cn
    c_mask = mask_m[:, None] if EVEN_N else (mask_m[:, None] & mask_n[None, :])
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


@triton.jit(do_not_specialize=["M"])
def _triton_grouped_mm_wgrad_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    offs_ptr,
    M,
    E: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bm,
    stride_bn,
    stride_ce,
    stride_ck,
    stride_cn,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    """Grouped weight gradient ``A[M, K].T @ B[M, N] -> C[E, K, N]`` without host syncs or atomics."""
    e = tl.program_id(0)
    tile_id = tl.program_id(1)
    num_n = tl.cdiv(N, BN)
    k0 = (tile_id // num_n) * BK
    n0 = (tile_id % num_n) * BN
    if k0 >= K or n0 >= N:
        return

    offs_k = k0 + tl.arange(0, BK)
    offs_n = n0 + tl.arange(0, BN)
    mask_k = offs_k < K
    mask_n = offs_n < N
    c_mask = (
        None
        if (EVEN_K and EVEN_N)
        else ((mask_k[:, None] if not EVEN_K else True) & (mask_n[None, :] if not EVEN_N else True))
    )
    c_ptrs = (
        c_ptr + e.to(tl.int64) * stride_ce + offs_k[:, None].to(tl.int64) * stride_ck + offs_n[None, :] * stride_cn
    )

    start_e = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
    end_e = tl.load(offs_ptr + e)
    count = end_e - start_e
    if count <= 0:
        zeros = tl.zeros((BK, BN), dtype=c_ptr.dtype.element_ty)
        if c_mask is None:
            tl.store(c_ptrs, zeros)
        else:
            tl.store(c_ptrs, zeros, mask=c_mask)
        return

    acc = tl.zeros((BK, BN), dtype=tl.float32)
    for m_off in range(0, count, BM):
        offs_m = start_e + m_off + tl.arange(0, BM)
        mask_m = offs_m < end_e
        a_mask = mask_m[:, None] if EVEN_K else (mask_m[:, None] & mask_k[None, :])
        b_mask = mask_m[:, None] if EVEN_N else (mask_m[:, None] & mask_n[None, :])
        a_tile = tl.load(
            a_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_k[None, :] * stride_ak, mask=a_mask, other=0.0
        )
        b_tile = tl.load(
            b_ptr + offs_m[:, None].to(tl.int64) * stride_bm + offs_n[None, :] * stride_bn, mask=b_mask, other=0.0
        )
        # THM-B9: promote tensor-core partial products to FP32 CUDA-core accumulator every BM<=128 steps.
        acc += tl.dot(tl.trans(a_tile), b_tile.to(a_tile.dtype), out_dtype=tl.float32)

    if c_mask is None:
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty))
    else:
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


def _nt_tile_config(k: int, n: int) -> tuple[int, int, int, int, int]:
    """SMEM-safe tile sizes for SM89/SM90+, supporting small LoRA ranks down to r=8 via tl.dot minimum 16."""
    if n <= 32:
        return 64, max(16, triton.next_power_of_2(n)), 64, 4, 2
    if k <= 32:
        return 64, 128, max(16, triton.next_power_of_2(k)), 4, 2
    return 64, 128, 32, 4, 3


def _wgrad_tile_config(k: int, n: int) -> tuple[int, int, int, int, int]:
    bk = max(16, triton.next_power_of_2(k)) if k <= 32 else 64
    bn = max(16, triton.next_power_of_2(n)) if n <= 32 else 64
    return 64, bk, bn, 8, 2


def _triton_grouped_mm_nt(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    m, k = mat_a.shape
    experts, k_b, n = mat_b.shape
    if k != k_b:
        raise ValueError(f"grouped_mm K mismatch: mat_a {list(mat_a.shape)} vs mat_b {list(mat_b.shape)}")
    out = torch.empty((m, n), dtype=mat_a.dtype, device=mat_a.device)
    if m == 0 or experts == 0:
        return out
    bm, bn, bk, nw, ns = _nt_tile_config(k, n)
    e_pad = max(16, triton.next_power_of_2(experts))
    tile_offs = torch.empty((experts,), dtype=torch.int32, device=offs.device)
    _grouped_mm_tile_plan_kernel[(1,)](offs, tile_offs, experts, E_PAD=e_pad, BM=bm, num_warps=4)
    grid = (triton.cdiv(m, bm) + experts, triton.cdiv(n, bn))
    _triton_grouped_mm_nt_kernel[grid](
        mat_a,
        mat_b,
        out,
        offs,
        tile_offs,
        m,
        E=experts,
        K=k,
        N=n,
        stride_am=mat_a.stride(0),
        stride_ak=mat_a.stride(1),
        stride_be=mat_b.stride(0),
        stride_bk=mat_b.stride(1),
        stride_bn=mat_b.stride(2),
        stride_cm=out.stride(0),
        stride_cn=out.stride(1),
        EVEN_K=(k % bk == 0),
        EVEN_N=(n % bn == 0),
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=nw,
        num_stages=ns,
    )
    return out


def _triton_grouped_mm_wgrad(mat_a: torch.Tensor, grad_output: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    m, k = mat_a.shape
    m_g, n = grad_output.shape
    if m != m_g:
        raise ValueError(f"grouped_mm M mismatch: mat_a {list(mat_a.shape)} vs grad_output {list(grad_output.shape)}")
    experts = offs.shape[0]
    if m == 0 or experts == 0:
        return torch.zeros((experts, k, n), dtype=grad_output.dtype, device=grad_output.device)
    bm, bk, bn, nw, ns = _wgrad_tile_config(k, n)
    out = torch.empty((experts, k, n), dtype=grad_output.dtype, device=grad_output.device)
    grid = (experts, triton.cdiv(k, bk) * triton.cdiv(n, bn))
    _triton_grouped_mm_wgrad_kernel[grid](
        mat_a,
        grad_output,
        out,
        offs,
        m,
        E=experts,
        K=k,
        N=n,
        stride_am=mat_a.stride(0),
        stride_ak=mat_a.stride(1),
        stride_bm=grad_output.stride(0),
        stride_bn=grad_output.stride(1),
        stride_ce=out.stride(0),
        stride_ck=out.stride(1),
        stride_cn=out.stride(2),
        EVEN_K=(k % bk == 0),
        EVEN_N=(n % bn == 0),
        BM=bm,
        BK=bk,
        BN=bn,
        num_warps=nw,
        num_stages=ns,
    )
    return out


def _use_triton_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    return (
        offs is not None
        and mat_a.is_cuda
        and not supports_grouped_mm()
        and mat_a.dtype in (torch.bfloat16, torch.float16)
        and mat_b.dtype == mat_a.dtype
    )


def dispatch_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    """Grouped GEMM routing to Triton on CUDA GPUs below SM90 (e.g. L40S) and ``F.grouped_mm`` elsewhere."""
    if _use_triton_grouped_mm(mat_a, mat_b, offs) and mat_a.ndim == 2 and mat_b.ndim == 3:
        return _triton_grouped_mm_nt(mat_a, mat_b, offs)
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    if needs_a:
        mat_b_t = mat_b.transpose(-2, -1)
        if _use_triton_grouped_mm(grad_output, mat_b_t, offs):
            grad_a = _triton_grouped_mm_nt(grad_output, mat_b_t, offs)
        else:
            grad_a = F.grouped_mm(grad_output, mat_b_t, offs=offs)
    else:
        grad_a = None
    if needs_b:
        if _use_triton_grouped_mm(mat_a, grad_output, offs):
            grad_b = _triton_grouped_mm_wgrad(mat_a, grad_output, offs)
        else:
            grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs)
    else:
        grad_b = None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(
            mat_a if ctx.needs_input_grad[1] else None,
            mat_b if ctx.needs_input_grad[0] else None,
            offs,
        )
        return dispatch_grouped_mm(mat_a, mat_b, offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
