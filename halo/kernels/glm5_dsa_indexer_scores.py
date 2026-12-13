"""Fused zero-spill Triton GLM-5 DSA K-Pool weighted-head indexer scorer,
default-on via ``HALO_FUSED_GLM5_DSA_INDEXER_SCORES`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

from __future__ import annotations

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

__all__ = [
    "can_use_triton_glm5_dsa_indexer_scores",
    "eager_glm5_dsa_indexer_scores",
    "fused_glm5_dsa_indexer_scores",
    "fused_glm5_dsa_indexer_scores_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_VISIBLE_DTYPES = (torch.bool, torch.uint8, torch.int8, torch.int32, torch.int64)
_MAX_SINGLE_PASS_HEAD_DIM = 128


def fused_glm5_dsa_indexer_scores_enabled() -> bool:
    """Return whether the fused Triton GLM-5 DSA indexer scorer kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_GLM5_DSA_INDEXER_SCORES", True)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def eager_glm5_dsa_indexer_scores(
    query: torch.Tensor,
    pool_keys: torch.Tensor,
    weights: torch.Tensor,
    visible: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact fp32-promoted reference for GLM-5 DSA weighted-head indexer scoring with visibility mask.

    Args:
        query: ``[Q, H, D]`` query tensor.
        pool_keys: ``[P, D]`` pooled key tensor.
        weights: ``[Q, H]`` per-head weighting tensor.
        visible: ``[Q, P]`` boolean (or nonzero-truthy) visibility mask.
        scale: Scalar attention softmax scale applied before ReLU.

    Returns:
        ``[Q, P]`` float32 scores with invisible entries filled with ``torch.finfo(torch.float32).min``.
    """
    scores = torch.matmul(query.float(), pool_keys.float().transpose(-1, -2)).mul_(float(scale)).relu_()
    scores = torch.matmul(weights.float().unsqueeze(-2), scores).squeeze(-2)
    return scores.masked_fill(~visible.bool(), torch.finfo(scores.dtype).min)


def can_use_triton_glm5_dsa_indexer_scores(
    query: torch.Tensor,
    pool_keys: torch.Tensor,
    weights: torch.Tensor,
    visible: torch.Tensor,
) -> bool:
    """Return True when the single-pass fused Triton GLM-5 DSA indexer scorer can handle the inputs."""
    if not (
        _HAS_TRITON
        and fused_glm5_dsa_indexer_scores_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(query)
        and _is_plain_cuda_tensor(pool_keys)
        and _is_plain_cuda_tensor(weights)
        and _is_plain_cuda_tensor(visible)
    ):
        return False
    if not (query.device == pool_keys.device == weights.device == visible.device):
        return False
    if not (
        query.dtype in _TRITON_DTYPES
        and pool_keys.dtype in _TRITON_DTYPES
        and weights.dtype in _TRITON_DTYPES
        and visible.dtype in _VISIBLE_DTYPES
    ):
        return False
    if not (query.dim() == 3 and pool_keys.dim() == 2 and weights.dim() == 2 and visible.dim() == 2):
        return False
    q_len, n_heads, head_dim = query.shape
    n_pools, key_dim = pool_keys.shape
    if not (
        key_dim == head_dim
        and weights.shape == (q_len, n_heads)
        and visible.shape == (q_len, n_pools)
        and q_len > 0
        and n_pools > 0
        and n_heads > 0
        and 0 < head_dim <= _MAX_SINGLE_PASS_HEAD_DIM
    ):
        return False
    return not (torch.is_grad_enabled() and (query.requires_grad or pool_keys.requires_grad or weights.requires_grad))


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["Q", "P", "scale", "fmin_val"])
    def _dsa_indexer_scores_kernel(
        query_ptr,
        pool_keys_ptr,
        weights_ptr,
        visible_ptr,
        out_ptr,
        Q,
        P,
        H,
        D,
        stride_qq,
        stride_qh,
        stride_qd,
        stride_kp,
        stride_kd,
        stride_wq,
        stride_wh,
        stride_vq,
        stride_vp,
        stride_oq,
        stride_op,
        scale,
        fmin_val,
        BLOCK_P: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_q = tl.program_id(0).to(tl.int64)
        pid_p = tl.program_id(1).to(tl.int64)

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < P

        out_p = tl.zeros((BLOCK_P,), dtype=tl.float32)

        q_base = query_ptr + pid_q * stride_qq
        w_base = weights_ptr + pid_q * stride_wq

        vis = tl.load(
            visible_ptr + pid_q * stride_vq + p_offs * stride_vp,
            mask=p_mask,
            other=0,
        )
        if tl.max(vis, axis=0) == 0:
            fmin = tl.full((BLOCK_P,), fmin_val, dtype=tl.float32)
            tl.store(
                out_ptr + pid_q * stride_oq + p_offs * stride_op,
                fmin,
                mask=p_mask,
            )
            return

        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H).to(tl.int64)
            h_mask = h_offs < H

            acc = tl.zeros((BLOCK_P, BLOCK_H), dtype=tl.float32)

            d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
            d_mask = d_offs < D

            k_ptrs = pool_keys_ptr + p_offs[:, None] * stride_kp + d_offs[None, :] * stride_kd
            k_tile = tl.load(k_ptrs, mask=p_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first")

            q_ptrs = q_base + h_offs[:, None] * stride_qh + d_offs[None, :] * stride_qd
            q_tile = tl.load(q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0.0)

            acc += tl.dot(k_tile, tl.trans(q_tile), input_precision="ieee", out_dtype=tl.float32)

            acc = tl.maximum(acc * scale, 0.0).to(tl.float32)

            w_h = tl.load(w_base + h_offs * stride_wh, mask=h_mask, other=0.0).to(tl.float32)
            out_p += tl.sum(acc * w_h[None, :], axis=1)

        fmin = tl.full((BLOCK_P,), fmin_val, dtype=tl.float32)
        out_p = tl.where(vis != 0, out_p, fmin)

        tl.store(
            out_ptr + pid_q * stride_oq + p_offs * stride_op,
            out_p,
            mask=p_mask,
        )


def _launch_triton_glm5_dsa_indexer_scores(
    query: torch.Tensor,
    pool_keys: torch.Tensor,
    weights: torch.Tensor,
    visible: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    q_len, n_heads, head_dim = query.shape
    n_pools = pool_keys.shape[0]

    out = torch.empty((q_len, n_pools), device=query.device, dtype=torch.float32)
    if q_len == 0 or n_pools == 0:
        return out

    if pool_keys.dtype != query.dtype:
        pool_keys = pool_keys.to(query.dtype)

    vis_bool = visible if visible.dtype == torch.bool else visible.bool()
    vis_u8 = vis_bool.view(torch.uint8) if vis_bool.is_contiguous() else vis_bool.to(torch.uint8)
    fmin_val = float(torch.finfo(torch.float32).min)

    block_p = 64 if query.dtype == torch.float32 else 128
    block_h = 32
    block_d = 128
    grid = (q_len, triton.cdiv(n_pools, block_p))

    _dsa_indexer_scores_kernel[grid](
        query,
        pool_keys,
        weights,
        vis_u8,
        out,
        q_len,
        n_pools,
        n_heads,
        head_dim,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        pool_keys.stride(0),
        pool_keys.stride(1),
        weights.stride(0),
        weights.stride(1),
        vis_u8.stride(0),
        vis_u8.stride(1),
        out.stride(0),
        out.stride(1),
        float(scale),
        fmin_val,
        BLOCK_P=block_p,
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2,
    )
    return out


def fused_glm5_dsa_indexer_scores(
    query: torch.Tensor,
    pool_keys: torch.Tensor,
    weights: torch.Tensor,
    visible: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Compute visibility-masked GLM-5 DSA weighted-head indexer scores with Triton fast-path and eager fallback."""
    if not can_use_triton_glm5_dsa_indexer_scores(query, pool_keys, weights, visible):
        return eager_glm5_dsa_indexer_scores(query, pool_keys, weights, visible, scale)
    with torch.no_grad():
        return _launch_triton_glm5_dsa_indexer_scores(query, pool_keys, weights, visible, scale)
