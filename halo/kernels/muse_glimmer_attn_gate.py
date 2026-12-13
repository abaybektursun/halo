"""Fused zero-spill, atomic-free Triton kernel for Muse Glimmer's attention output gate (``attn_out * sigmoid(gate)``).

Eliminates the eager ``sigmoid(gate)`` materialization and second elementwise read/write across all 52 layers in
forward and backward, accepting contiguous or row-strided inputs directly.
Default-on via ``HALO_FUSED_MUSE_GLIMMER_ATTN_GATE`` (set ``=0`` to opt out).
"""

from __future__ import annotations

import os

import torch
from torch.autograd.function import once_differentiable

from halo.env import env_flag

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

__all__ = [
    "eager_sigmoid_gate_mul",
    "fused_muse_glimmer_attn_gate_enabled",
    "fused_sigmoid_gate_mul",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_BLOCK_N = 1024


def fused_muse_glimmer_attn_gate_enabled() -> bool:
    """Return whether the fused Triton Muse Glimmer attention output gate kernel is enabled."""
    return env_flag("HALO_FUSED_MUSE_GLIMMER_ATTN_GATE", True)


_TRITON_INTERPRET_ACTIVE = bool(_HAS_TRITON and os.environ.get("TRITON_INTERPRET") == "1")


def _triton_interpret_enabled() -> bool:
    return _TRITON_INTERPRET_ACTIVE and os.environ.get("TRITON_INTERPRET") == "1"


def _is_plain_tensor(t: torch.Tensor) -> bool:
    return type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor)


def eager_sigmoid_gate_mul(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Exact reference matching ``attn_out * torch.sigmoid(gate)``."""
    return attn_out * torch.sigmoid(gate)


def _can_use_triton_attn_gate(attn_out: torch.Tensor, gate: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and fused_muse_glimmer_attn_gate_enabled()
        and (attn_out.is_cuda or _triton_interpret_enabled())
        and not torch.compiler.is_compiling()
        and _is_plain_tensor(attn_out)
        and _is_plain_tensor(gate)
        and attn_out.device == gate.device
        and attn_out.shape == gate.shape
        and attn_out.dtype in _TRITON_DTYPES
        and gate.dtype in _TRITON_DTYPES
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["N"])
    def _sigmoid_gate_fwd_kernel(
        a_ptr,
        g_ptr,
        out_ptr,
        N,
        BLOCK_N: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N
        a = tl.load(a_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        out = a * tl.sigmoid(g)
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["N"])
    def _sigmoid_gate_bwd_kernel(
        dout_ptr,
        a_ptr,
        g_ptr,
        da_ptr,
        dg_ptr,
        N,
        BLOCK_N: tl.constexpr,
        NEED_A: tl.constexpr,
        NEED_G: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        sig = tl.sigmoid(g)
        if NEED_A:
            da = dout * sig
            tl.store(da_ptr + offs, da.to(da_ptr.dtype.element_ty), mask=mask)
        if NEED_G:
            a = tl.load(a_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dg = dout * a * sig * (1.0 - sig)
            tl.store(dg_ptr + offs, dg.to(dg_ptr.dtype.element_ty), mask=mask)


class _FusedSigmoidGateMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        orig_shape = attn_out.shape
        need_a = bool(ctx.needs_input_grad[0])
        need_g = bool(ctx.needs_input_grad[1])
        with torch.autocast(device_type=attn_out.device.type, enabled=False):
            a_c = attn_out.contiguous()
            g_c = gate.contiguous()
            out = torch.empty(orig_shape, device=a_c.device, dtype=a_c.dtype)
            N = a_c.numel()
            if N > 0:
                _sigmoid_gate_fwd_kernel[(triton.cdiv(N, _BLOCK_N),)](
                    a_c,
                    g_c,
                    out,
                    N,
                    BLOCK_N=_BLOCK_N,
                    num_warps=4,
                    num_stages=1,
                )
        if need_a or need_g:
            ctx.save_for_backward(a_c if need_g else a_c.new_empty(0), g_c)
        else:
            ctx.save_for_backward()
        ctx.orig_shape = orig_shape
        ctx.a_dtype = attn_out.dtype
        ctx.g_dtype = gate.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        need_a = bool(ctx.needs_input_grad[0])
        need_g = bool(ctx.needs_input_grad[1])
        if not (need_a or need_g):
            return None, None
        a_c, g_c = ctx.saved_tensors
        with torch.autocast(device_type=g_c.device.type, enabled=False):
            dout_c = grad_output.contiguous()
            N = g_c.numel()
            da = torch.empty(ctx.orig_shape, device=g_c.device, dtype=ctx.a_dtype) if need_a else g_c
            dg = torch.empty(ctx.orig_shape, device=g_c.device, dtype=ctx.g_dtype) if need_g else g_c
            if N > 0:
                _sigmoid_gate_bwd_kernel[(triton.cdiv(N, _BLOCK_N),)](
                    dout_c,
                    a_c if need_g else g_c,
                    g_c,
                    da,
                    dg,
                    N,
                    BLOCK_N=_BLOCK_N,
                    NEED_A=need_a,
                    NEED_G=need_g,
                    num_warps=4,
                    num_stages=1,
                )
        return (da if need_a else None), (dg if need_g else None)


def fused_sigmoid_gate_mul(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Compute ``attn_out * torch.sigmoid(gate)`` via fused Triton F+B kernel on CUDA when enabled."""
    if not _can_use_triton_attn_gate(attn_out, gate):
        return eager_sigmoid_gate_mul(attn_out, gate)
    return _FusedSigmoidGateMulFn.apply(attn_out, gate)
