"""Zero-copy BF16/FP16/FP32 -> FP32-accumulated Triton Router GEMM (forward + backward),
default-on via ``HALO_FUSED_NEMOTRON_H_ROUTER_GEMM`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out).

Eliminates the full-activation ``flat.float()`` and ``weight.float()`` HBM copies (and saved fp32 activation)
in ``EPNemotronHMoELayer._router_logits`` while preserving exact fp32 accumulation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.fused_profile import fused_kernel_enabled

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

__all__ = [
    "can_use_triton_nemotron_h_router_gemm",
    "eager_nemotron_h_router_gemm",
    "fused_nemotron_h_router_gemm",
    "fused_nemotron_h_router_gemm_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fused_nemotron_h_router_gemm_enabled() -> bool:
    """Return whether the zero-copy Triton Nemotron-H router GEMM kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_NEMOTRON_H_ROUTER_GEMM", True)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def eager_nemotron_h_router_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Exact eager reference matching ``EPNemotronHMoELayer._router_logits``."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.linear(x.float(), weight.float())


def can_use_triton_nemotron_h_router_gemm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Return True when the zero-copy Triton router GEMM kernel can handle ``(x, weight)``."""
    if not (
        _HAS_TRITON
        and fused_nemotron_h_router_gemm_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(x)
        and _is_plain_cuda_tensor(weight)
    ):
        return False
    return (
        x.device == weight.device
        and x.dtype in _TRITON_DTYPES
        and weight.dtype in _TRITON_DTYPES
        and x.ndim == 2
        and weight.ndim == 2
        and x.shape[1] == weight.shape[1]
        and x.numel() > 0
        and weight.numel() > 0
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "stride_xm", "stride_om"])
    def _router_gemm_fwd_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        BOTH_LOWP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        k_base = tl.arange(0, BLOCK_K).to(tl.int64)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + k_base
            mask_k = offs_k < K
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w_tile = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            if BOTH_LOWP:
                acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, out_dtype=tl.float32)
            else:
                acc = tl.dot(
                    x_tile.to(tl.float32),
                    tl.trans(w_tile.to(tl.float32)),
                    acc=acc,
                    input_precision="ieee",
                    out_dtype=tl.float32,
                )

        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit(do_not_specialize=["M", "stride_dym", "stride_dxm"])
    def _router_gemm_bwd_dx_kernel(
        dy_ptr,
        w_ptr,
        dx_ptr,
        M,
        N,
        K,
        stride_dym,
        stride_dyn,
        stride_wn,
        stride_wk,
        stride_dxm,
        stride_dxk,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        mask_m = offs_m < M
        mask_k = offs_k < K

        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        n_base = tl.arange(0, BLOCK_N).to(tl.int64)
        for n0 in range(0, N, BLOCK_N):
            offs_n = n0 + n_base
            mask_n = offs_n < N
            dy_tile = tl.load(
                dy_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn,
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            w_tile = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(dy_tile, w_tile, acc=acc, input_precision="ieee", out_dtype=tl.float32)

        tl.store(
            dx_ptr + offs_m[:, None] * stride_dxm + offs_k[None, :] * stride_dxk,
            acc.to(dx_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_k[None, :],
        )

    @triton.jit(do_not_specialize=["M", "stride_dym", "stride_xm"])
    def _router_gemm_bwd_dw_kernel(
        dy_ptr,
        x_ptr,
        dw_ptr,
        M,
        N,
        K,
        stride_dym,
        stride_dyn,
        stride_xm,
        stride_xk,
        stride_dwn,
        stride_dwk,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        mask_n = offs_n < N
        mask_k = offs_k < K

        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        m_base = tl.arange(0, BLOCK_M).to(tl.int64)
        for m0 in range(0, M, BLOCK_M):
            offs_m = m0 + m_base
            mask_m = offs_m < M
            dy_tile = tl.load(
                dy_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn,
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(tl.trans(dy_tile), x_tile, acc=acc, input_precision="ieee", out_dtype=tl.float32)

        tl.store(
            dw_ptr + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk,
            acc.to(dw_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_k[None, :],
        )


class _NemotronRouterGemmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        m, k = x.shape
        n = weight.shape[0]
        both_lowp = x.dtype == weight.dtype and x.dtype in (torch.bfloat16, torch.float16)
        out = torch.empty((m, n), device=x.device, dtype=torch.float32)

        if m > 0 and n > 0 and k > 0:
            block_m = 64
            block_n = 64 if n >= 64 else 32
            block_k = 64 if both_lowp else 32
            grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
            with torch.autocast(device_type=x.device.type, enabled=False):
                _router_gemm_fwd_kernel[grid](
                    x,
                    weight,
                    out,
                    m,
                    n,
                    k,
                    x.stride(0),
                    x.stride(1),
                    weight.stride(0),
                    weight.stride(1),
                    out.stride(0),
                    out.stride(1),
                    BOTH_LOWP=both_lowp,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    num_warps=8 if both_lowp else 4,
                    num_stages=2 if both_lowp else 1,
                )

        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x, weight)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        needs_dx, needs_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (needs_dx or needs_dw):
            return None, None
        x, weight = ctx.saved_tensors
        m, k = x.shape
        n = weight.shape[0]
        dy_c = dy if dy.is_contiguous() else dy.contiguous()

        dx = None
        dw = None
        if m == 0 or n == 0 or k == 0:
            if needs_dx:
                dx = torch.zeros_like(x)
            if needs_dw:
                dw = torch.zeros_like(weight)
            return dx, dw

        with torch.autocast(device_type=x.device.type, enabled=False):
            if needs_dx:
                dx = torch.empty((m, k), device=x.device, dtype=x.dtype)
                bm, bk, bn = 64, 64, 32
                _router_gemm_bwd_dx_kernel[(triton.cdiv(m, bm), triton.cdiv(k, bk))](
                    dy_c,
                    weight,
                    dx,
                    m,
                    n,
                    k,
                    dy_c.stride(0),
                    dy_c.stride(1),
                    weight.stride(0),
                    weight.stride(1),
                    dx.stride(0),
                    dx.stride(1),
                    BLOCK_M=bm,
                    BLOCK_K=bk,
                    BLOCK_N=bn,
                    num_warps=4,
                    num_stages=1,
                )
            if needs_dw:
                dw = torch.empty((n, k), device=weight.device, dtype=weight.dtype)
                bn, bk, bm = 32, 64, 64
                _router_gemm_bwd_dw_kernel[(triton.cdiv(n, bn), triton.cdiv(k, bk))](
                    dy_c,
                    x,
                    dw,
                    m,
                    n,
                    k,
                    dy_c.stride(0),
                    dy_c.stride(1),
                    x.stride(0),
                    x.stride(1),
                    dw.stride(0),
                    dw.stride(1),
                    BLOCK_N=bn,
                    BLOCK_K=bk,
                    BLOCK_M=bm,
                    num_warps=4,
                    num_stages=1,
                )

        return dx, dw


def _run_triton_nemotron_h_router_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Direct Triton entry point (used by CUDA dispatch and CPU ``TRITON_INTERPRET=1`` tests)."""
    return _NemotronRouterGemmFn.apply(x, weight)


def fused_nemotron_h_router_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``x.float() @ weight.float().T`` without fp32 input copies on CUDA when enabled."""
    if not can_use_triton_nemotron_h_router_gemm(x, weight):
        return eager_nemotron_h_router_gemm(x, weight)
    return _run_triton_nemotron_h_router_gemm(x, weight)
