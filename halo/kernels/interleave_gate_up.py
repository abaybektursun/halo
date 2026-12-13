"""Fused zero-spill Triton ``gate + up`` interleave kernel for GPT-OSS MoE expert packing.

Interleaves ``gate`` and ``up`` along the last dimension (``[g0, u0, g1, u1, ...]``) using raw unsigned-integer bit
views so signed zeros, subnormals, and NaN payloads are preserved bit-for-bit, with optional direct write into a
caller-provided destination buffer.
"""

from __future__ import annotations

import torch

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
    "can_use_triton_interleave_gate_up",
    "eager_interleave_gate_up",
    "fused_interleave_gate_up",
    "fused_interleave_gate_up_enabled",
]

_BIT_VIEW_DTYPE: dict[int, torch.dtype] = {
    1: torch.uint8,
    2: torch.uint16,
    4: torch.uint32,
}

_BLOCK_N = 1024


def fused_interleave_gate_up_enabled() -> bool:
    """Return whether the fused Triton ``interleave_gate_up`` kernel is enabled."""
    return env_flag("HALO_FUSED_INTERLEAVE_GATE_UP", True)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def eager_interleave_gate_up(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference for ``[g0, u0, g1, u1, ...]`` along the last axis."""
    interleaved = torch.stack((gate, up), dim=-1).flatten(-2)
    if out is None:
        return interleaved
    out.copy_(interleaved)
    return out


def can_use_triton_interleave_gate_up(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> bool:
    """Whether ``gate``, ``up`` (and optional ``out``) can run on the zero-spill Triton interleave kernel."""
    if not (
        _HAS_TRITON
        and fused_interleave_gate_up_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(gate)
        and _is_plain_cuda_tensor(up)
        and gate.device == up.device
        and gate.shape == up.shape
        and gate.dtype == up.dtype
        and gate.ndim >= 1
        and gate.numel() > 0
        and gate.element_size() in _BIT_VIEW_DTYPE
    ):
        return False
    if out is None:
        return True
    expected_shape = (*gate.shape[:-1], 2 * gate.shape[-1])
    return (
        _is_plain_cuda_tensor(out)
        and out.device == gate.device
        and out.dtype == gate.dtype
        and tuple(out.shape) == expected_shape
        and out.is_contiguous()
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["n_elements"])
    def _interleave_gate_up_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_N: tl.constexpr,
    ):
        # int64 element indexing avoids int32 overflow on large MoE expert banks.
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0)
        u = tl.load(up_ptr + offs, mask=mask, other=0)
        interleaved = tl.interleave(g, u)
        out_offs = pid * (2 * BLOCK_N) + tl.arange(0, 2 * BLOCK_N).to(tl.int64)
        out_mask = out_offs < (2 * n_elements)
        tl.store(out_ptr + out_offs, interleaved, mask=out_mask)


def _launch_triton_interleave(
    gate: torch.Tensor,
    up: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact Triton interleave over flattened contiguous ``gate`` and ``up`` into contiguous ``out``."""
    bit_dtype = _BIT_VIEW_DTYPE[gate.element_size()]
    gate_flat = gate.contiguous().reshape(-1).view(bit_dtype)
    up_flat = up.contiguous().reshape(-1).view(bit_dtype)
    out_flat = out.reshape(-1).view(bit_dtype)
    n_elements = gate_flat.numel()
    grid = (triton.cdiv(n_elements, _BLOCK_N),)
    _interleave_gate_up_kernel[grid](
        gate_flat,
        up_flat,
        out_flat,
        n_elements,
        BLOCK_N=_BLOCK_N,
        num_warps=4,
        num_stages=1,
    )
    return out


def fused_interleave_gate_up(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Interleave ``gate`` and ``up`` along the last axis; dispatches to Triton on CUDA and eager fallback elsewhere."""
    if can_use_triton_interleave_gate_up(gate, up, out=out):
        target = (
            out
            if out is not None
            else torch.empty((*gate.shape[:-1], 2 * gate.shape[-1]), device=gate.device, dtype=gate.dtype)
        )
        return _launch_triton_interleave(gate, up, target)
    return eager_interleave_gate_up(gate, up, out=out)
