"""Fused zero-spill Triton ReLU-squared (``max(x, 0)^2``) kernel (forward + backward),
default-on via ``HALO_FUSED_NEMOTRON_H_RELU2`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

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
    "can_use_triton_nemotron_h_relu2",
    "eager_nemotron_h_relu2",
    "fused_nemotron_h_relu2",
    "fused_nemotron_h_relu2_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_BLOCK_SIZE = 1024


def fused_nemotron_h_relu2_enabled() -> bool:
    """Return whether the fused Triton Nemotron-H ``relu2`` kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_NEMOTRON_H_RELU2", True)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def eager_nemotron_h_relu2(x: torch.Tensor) -> torch.Tensor:
    """Exact eager reference matching ``ReLUSquaredActivation`` (``F.relu(x).pow(2)`` in input dtype)."""
    out = F.relu(x.float()).square()
    return out.to(x.dtype)


def can_use_triton_nemotron_h_relu2(x: torch.Tensor) -> bool:
    """Return True when the fused Triton ``relu2`` kernel can handle ``x``."""
    return (
        _HAS_TRITON
        and fused_nemotron_h_relu2_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(x)
        and x.dtype in _TRITON_DTYPES
        and x.numel() > 0
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["N"])
    def _nemotron_relu2_fwd_kernel(
        x_ptr,
        y_ptr,
        N,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        y = r * r
        tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["N"])
    def _nemotron_relu2_bwd_kernel(
        x_ptr,
        dy_ptr,
        dx_ptr,
        N,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _NemotronRelu2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        n = x_c.numel()
        y = torch.empty_like(x_c)
        if n > 0:
            grid = (triton.cdiv(n, _BLOCK_SIZE),)
            with torch.autocast(device_type=x_c.device.type, enabled=False):
                _nemotron_relu2_fwd_kernel[grid](
                    x_c,
                    y,
                    n,
                    BLOCK_SIZE=_BLOCK_SIZE,
                    num_warps=4,
                    num_stages=2,
                )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(x_c)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None
        (x_c,) = ctx.saved_tensors
        dy_c = dy if dy.is_contiguous() else dy.contiguous()
        n = x_c.numel()
        dx = torch.empty_like(x_c)
        if n > 0:
            grid = (triton.cdiv(n, _BLOCK_SIZE),)
            with torch.autocast(device_type=x_c.device.type, enabled=False):
                _nemotron_relu2_bwd_kernel[grid](
                    x_c,
                    dy_c,
                    dx,
                    n,
                    BLOCK_SIZE=_BLOCK_SIZE,
                    num_warps=4,
                    num_stages=2,
                )
        return dx


def _run_triton_nemotron_h_relu2(x: torch.Tensor) -> torch.Tensor:
    """Direct Triton entry point (used by CUDA dispatch and CPU ``TRITON_INTERPRET=1`` tests)."""
    return _NemotronRelu2Fn.apply(x)


def fused_nemotron_h_relu2(x: torch.Tensor) -> torch.Tensor:
    """Compute ``relu2(x)`` via Triton on CUDA when enabled, else exact eager."""
    if not can_use_triton_nemotron_h_relu2(x):
        return eager_nemotron_h_relu2(x)
    return _run_triton_nemotron_h_relu2(x)
