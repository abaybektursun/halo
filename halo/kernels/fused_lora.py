"""Fused Philox-dropout LoRA Triton kernels with zero saved dropout activations.

Provides three atomic-free, zero-sync Triton kernels for frozen-base LoRA projections:
1. ``_philox_dropout_lora_a_fwd_kernel``: ``h[M, R] = (M_philox(seed) * x[M, K]) @ A[R, K].T``
2. ``_philox_dropout_lora_da_kernel``: ``dA[R, K] = dh[M, R].T @ (M_philox(seed) * x[M, K])``
3. ``_philox_dropout_lora_dx_add_kernel``: in-place ``dx[M, K] += M_philox(seed) * (dh[M, R] @ A[R, K])``

Default-on via ``HALO_FUSED_LORA`` (set ``=0`` to opt out).
"""

from __future__ import annotations

import functools
import os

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
    "fused_lora_enabled",
    "philox_dropout_lora_a_fwd",
    "philox_dropout_lora_da",
    "philox_dropout_lora_dx_add_",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_LARGE_SMEM_CCS = ((9, 0), (10, 0), (10, 3))
_TRITON_INTERPRET_ACTIVE = bool(_HAS_TRITON and os.environ.get("TRITON_INTERPRET") == "1")


def fused_lora_enabled() -> bool:
    """Return whether the fused Philox-dropout LoRA Triton kernels are enabled (default-on, opt-out via env=0)."""
    return env_flag("HALO_FUSED_LORA", True)


@functools.lru_cache(maxsize=16)
def _device_cc(device_index: int) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    return props.major, props.minor


def _resolve_cc(device: torch.device) -> tuple[int, int]:
    if device.type != "cuda":
        return (8, 0)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return _device_cc(dev_idx)


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "seed"])
    def _philox_dropout_lora_a_fwd_kernel(
        x_ptr,
        a_ptr,
        h_ptr,
        M,
        seed,
        p_drop,
        K: tl.constexpr,
        R: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_ar,
        stride_ak,
        stride_hm,
        stride_hr,
        HAS_DROPOUT: tl.constexpr,
        EVEN_K: tl.constexpr,
        USE_IEEE: tl.constexpr,
        BM: tl.constexpr,
        BR: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Compute ``h[M, R] = (M_philox(seed, m, k) * x[M, K]) @ A[R, K].T`` reading ``x`` once."""
        pid_m = tl.program_id(0)
        pid_r = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_r = pid_r * BR + tl.arange(0, BR)
        mask_m = offs_m < M
        mask_r = offs_r < R
        offs_k_init = tl.arange(0, BK)

        x_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k_init[None, :] * stride_xk
        a_ptrs = a_ptr + offs_r[None, :].to(tl.int64) * stride_ar + offs_k_init[:, None] * stride_ak
        acc = tl.zeros([BM, BR], dtype=tl.float32)

        row_base_i64 = offs_m[:, None].to(tl.int64) * K
        for k0 in range(0, K, BK):
            offs_k = k0 + offs_k_init
            if EVEN_K:
                x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
                a_tile = tl.load(a_ptrs, mask=mask_r[None, :], other=0.0)
            else:
                mask_k = offs_k < K
                x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                a_tile = tl.load(a_ptrs, mask=mask_k[:, None] & mask_r[None, :], other=0.0)

            if HAS_DROPOUT:
                philox_off = (row_base_i64 + offs_k[None, :].to(tl.int64)).to(tl.int32)
                keep = tl.rand(seed, philox_off) >= p_drop
                x_drop = tl.where(keep, x_tile, 0.0).to(x_tile.dtype)
            else:
                x_drop = x_tile

            if USE_IEEE:
                acc = tl.dot(x_drop, a_tile.to(x_drop.dtype), acc, input_precision="ieee")
            else:
                acc = tl.dot(x_drop, a_tile.to(x_drop.dtype), acc)
            x_ptrs += BK * stride_xk
            a_ptrs += BK * stride_ak

        h_ptrs = h_ptr + offs_m[:, None].to(tl.int64) * stride_hm + offs_r[None, :] * stride_hr
        tl.store(h_ptrs, acc.to(h_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_r[None, :])

    @triton.jit(do_not_specialize=["M", "seed"])
    def _philox_dropout_lora_da_kernel(
        dh_ptr,
        x_ptr,
        da_ptr,
        M,
        seed,
        p_drop,
        K: tl.constexpr,
        R: tl.constexpr,
        stride_dhm,
        stride_dhr,
        stride_xm,
        stride_xk,
        stride_dar,
        stride_dak,
        HAS_DROPOUT: tl.constexpr,
        USE_IEEE: tl.constexpr,
        BR: tl.constexpr,
        BK: tl.constexpr,
        BM: tl.constexpr,
    ):
        """Atomic-free ``dA[R, K] = dh[M, R].T @ (M_philox(seed, m, k) * x[M, K])``."""
        pid_r = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_r = pid_r * BR + tl.arange(0, BR)
        offs_k = pid_k * BK + tl.arange(0, BK)
        mask_r = offs_r < R
        mask_k = offs_k < K
        offs_m_init = tl.arange(0, BM)

        dh_ptrs = dh_ptr + offs_m_init[None, :].to(tl.int64) * stride_dhm + offs_r[:, None] * stride_dhr
        x_ptrs = x_ptr + offs_m_init[:, None].to(tl.int64) * stride_xm + offs_k[None, :] * stride_xk
        acc = tl.zeros([BR, BK], dtype=tl.float32)

        col_i64 = offs_k[None, :].to(tl.int64)
        for m0 in range(0, M, BM):
            offs_m = m0 + offs_m_init
            mask_m = offs_m < M
            dh_tile = tl.load(dh_ptrs, mask=mask_r[:, None] & mask_m[None, :], other=0.0)
            x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)

            if HAS_DROPOUT:
                philox_off = (offs_m[:, None].to(tl.int64) * K + col_i64).to(tl.int32)
                keep = tl.rand(seed, philox_off) >= p_drop
                x_drop = tl.where(keep, x_tile, 0.0).to(x_tile.dtype)
            else:
                x_drop = x_tile

            if USE_IEEE:
                acc = tl.dot(dh_tile, x_drop.to(dh_tile.dtype), acc, input_precision="ieee")
            else:
                acc = tl.dot(dh_tile, x_drop.to(dh_tile.dtype), acc)
            dh_ptrs += BM * stride_dhm
            x_ptrs += BM * stride_xm

        da_ptrs = da_ptr + offs_r[:, None].to(tl.int64) * stride_dar + offs_k[None, :] * stride_dak
        tl.store(da_ptrs, acc.to(da_ptr.dtype.element_ty), mask=mask_r[:, None] & mask_k[None, :])

    @triton.jit(do_not_specialize=["M", "seed"])
    def _philox_dropout_lora_dx_add_kernel(
        dx_ptr,
        dh_ptr,
        a_ptr,
        M,
        seed,
        p_drop,
        K: tl.constexpr,
        R: tl.constexpr,
        stride_dxm,
        stride_dxk,
        stride_dhm,
        stride_dhr,
        stride_ar,
        stride_ak,
        HAS_DROPOUT: tl.constexpr,
        USE_IEEE: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        BR: tl.constexpr,
    ):
        """In-place ``dx[M, K] += M_philox(seed, m, k) * (dh[M, R] @ A[R, K])`` (fuses GEMM + mask + add)."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_k = pid_k * BK + tl.arange(0, BK)
        mask_m = offs_m < M
        mask_k = offs_k < K
        offs_r_init = tl.arange(0, BR)

        dh_ptrs = dh_ptr + offs_m[:, None].to(tl.int64) * stride_dhm + offs_r_init[None, :] * stride_dhr
        a_ptrs = a_ptr + offs_r_init[:, None].to(tl.int64) * stride_ar + offs_k[None, :] * stride_ak
        acc = tl.zeros([BM, BK], dtype=tl.float32)

        for r0 in range(0, R, BR):
            mask_r = (r0 + offs_r_init) < R
            dh_tile = tl.load(dh_ptrs, mask=mask_m[:, None] & mask_r[None, :], other=0.0)
            a_tile = tl.load(a_ptrs, mask=mask_r[:, None] & mask_k[None, :], other=0.0)
            if USE_IEEE:
                acc = tl.dot(dh_tile, a_tile.to(dh_tile.dtype), acc, input_precision="ieee")
            else:
                acc = tl.dot(dh_tile, a_tile.to(dh_tile.dtype), acc)
            dh_ptrs += BR * stride_dhr
            a_ptrs += BR * stride_ar

        dx_ptrs = dx_ptr + offs_m[:, None].to(tl.int64) * stride_dxm + offs_k[None, :] * stride_dxk
        mask_mk = mask_m[:, None] & mask_k[None, :]
        dx_raw = tl.load(dx_ptrs, mask=mask_mk, other=0.0)
        updated = (dx_raw.to(tl.float32) + acc).to(dx_raw.dtype)
        if HAS_DROPOUT:
            philox_off = (offs_m[:, None].to(tl.int64) * K + offs_k[None, :].to(tl.int64)).to(tl.int32)
            keep = tl.rand(seed, philox_off) >= p_drop
            tl.store(dx_ptrs, tl.where(keep, updated, dx_raw), mask=mask_mk)
        else:
            tl.store(dx_ptrs, updated, mask=mask_mk)


    @triton.jit(do_not_specialize=["n_elements", "seed"])
    def _philox_dropout_4x_kernel(
        x_ptr, out_ptr, n_elements, seed, p_drop, BLOCK: tl.constexpr, USE_INT64: tl.constexpr
    ):
        """Vectorized 4x-Philox elementwise dropout (reads x once, writes zeroed x_drop to transient scratch)."""
        pid = tl.program_id(0)
        if USE_INT64:
            base = pid.to(tl.int64) * (4 * BLOCK)
            o0 = base + tl.arange(0, BLOCK).to(tl.int64)
            r0, r1, r2, r3 = tl.rand4x(seed, o0.to(tl.int32), n_rounds=7)
        else:
            base = pid * (4 * BLOCK)
            o0 = base + tl.arange(0, BLOCK)
            r0, r1, r2, r3 = tl.rand4x(seed, o0, n_rounds=7)
        o1 = o0 + BLOCK
        o2 = o0 + 2 * BLOCK
        o3 = o0 + 3 * BLOCK

        m0 = o0 < n_elements
        x0 = tl.load(x_ptr + o0, mask=m0, other=0.0)
        tl.store(out_ptr + o0, tl.where(r0 >= p_drop, x0, 0.0).to(x0.dtype), mask=m0)

        m1 = o1 < n_elements
        x1 = tl.load(x_ptr + o1, mask=m1, other=0.0)
        tl.store(out_ptr + o1, tl.where(r1 >= p_drop, x1, 0.0).to(x1.dtype), mask=m1)

        m2 = o2 < n_elements
        x2 = tl.load(x_ptr + o2, mask=m2, other=0.0)
        tl.store(out_ptr + o2, tl.where(r2 >= p_drop, x2, 0.0).to(x2.dtype), mask=m2)

        m3 = o3 < n_elements
        x3 = tl.load(x_ptr + o3, mask=m3, other=0.0)
        tl.store(out_ptr + o3, tl.where(r3 >= p_drop, x3, 0.0).to(x3.dtype), mask=m3)

    @triton.jit(do_not_specialize=["n_elements", "seed"])
    def _philox_masked_add_4x_kernel(
        dx_ptr, src_ptr, n_elements, seed, p_drop, BLOCK: tl.constexpr, USE_INT64: tl.constexpr
    ):
        """Vectorized 4x-Philox in-place ``dx += M_philox(seed) * src`` using the exact same mask as forward."""
        pid = tl.program_id(0)
        if USE_INT64:
            base = pid.to(tl.int64) * (4 * BLOCK)
            o0 = base + tl.arange(0, BLOCK).to(tl.int64)
            r0, r1, r2, r3 = tl.rand4x(seed, o0.to(tl.int32), n_rounds=7)
        else:
            base = pid * (4 * BLOCK)
            o0 = base + tl.arange(0, BLOCK)
            r0, r1, r2, r3 = tl.rand4x(seed, o0, n_rounds=7)
        o1 = o0 + BLOCK
        o2 = o0 + 2 * BLOCK
        o3 = o0 + 3 * BLOCK

        m0 = o0 < n_elements
        dx0 = tl.load(dx_ptr + o0, mask=m0, other=0.0)
        s0 = tl.load(src_ptr + o0, mask=m0, other=0.0)
        tl.store(
            dx_ptr + o0,
            tl.where(r0 >= p_drop, (dx0.to(tl.float32) + s0.to(tl.float32)).to(dx0.dtype), dx0),
            mask=m0,
        )

        m1 = o1 < n_elements
        dx1 = tl.load(dx_ptr + o1, mask=m1, other=0.0)
        s1 = tl.load(src_ptr + o1, mask=m1, other=0.0)
        tl.store(
            dx_ptr + o1,
            tl.where(r1 >= p_drop, (dx1.to(tl.float32) + s1.to(tl.float32)).to(dx1.dtype), dx1),
            mask=m1,
        )

        m2 = o2 < n_elements
        dx2 = tl.load(dx_ptr + o2, mask=m2, other=0.0)
        s2 = tl.load(src_ptr + o2, mask=m2, other=0.0)
        tl.store(
            dx_ptr + o2,
            tl.where(r2 >= p_drop, (dx2.to(tl.float32) + s2.to(tl.float32)).to(dx2.dtype), dx2),
            mask=m2,
        )

        m3 = o3 < n_elements
        dx3 = tl.load(dx_ptr + o3, mask=m3, other=0.0)
        s3 = tl.load(src_ptr + o3, mask=m3, other=0.0)
        tl.store(
            dx_ptr + o3,
            tl.where(r3 >= p_drop, (dx3.to(tl.float32) + s3.to(tl.float32)).to(dx3.dtype), dx3),
            mask=m3,
        )


def _use_cublas_rand4x_fastpath(t: torch.Tensor) -> bool:
    return bool(t.is_cuda and not _TRITON_INTERPRET_ACTIVE and os.environ.get("TRITON_INTERPRET") != "1")


def _launch_philox_dropout_4x(x_2d: torch.Tensor, out_2d: torch.Tensor, seed: int, p_drop: float) -> None:
    n_el = x_2d.numel()
    block = 512
    grid = (triton.cdiv(n_el, 4 * block),)
    use_i64 = n_el >= (1 << 31) - 4 * block
    _philox_dropout_4x_kernel[grid](
        x_2d, out_2d, n_el, seed, float(p_drop), BLOCK=block, USE_INT64=use_i64, num_warps=4
    )


def _launch_philox_masked_add_4x(dx_2d: torch.Tensor, src_2d: torch.Tensor, seed: int, p_drop: float) -> None:
    n_el = dx_2d.numel()
    block = 512
    grid = (triton.cdiv(n_el, 4 * block),)
    use_i64 = n_el >= (1 << 31) - 4 * block
    _philox_masked_add_4x_kernel[grid](
        dx_2d, src_2d, n_el, seed, float(p_drop), BLOCK=block, USE_INT64=use_i64, num_warps=4
    )


def philox_dropout_lora_a_fwd(
    x_2d: torch.Tensor,
    a_weight: torch.Tensor,
    seed: int,
    p_drop: float,
    *,
    scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch fused Philox-dropout LoRA-A forward kernel (cuBLAS + 4x-Philox on CUDA, Triton GEMM under interpret)."""
    if _use_cublas_rand4x_fastpath(x_2d):
        if p_drop <= 0.0:
            return torch.mm(x_2d, a_weight.t())
        buf = scratch if (scratch is not None and scratch.shape == x_2d.shape) else torch.empty_like(x_2d)
        _launch_philox_dropout_4x(x_2d, buf, seed, p_drop)
        return torch.mm(buf, a_weight.t())

    m_rows, k_dim = x_2d.shape
    r_dim = a_weight.shape[0]
    h = torch.empty((m_rows, r_dim), device=x_2d.device, dtype=x_2d.dtype)
    use_ieee = x_2d.dtype == torch.float32
    cc = _resolve_cc(x_2d.device)
    br = min(64, max(16, triton.next_power_of_2(r_dim)))
    if use_ieee:
        bm, bk, nw, ns = 32, 32, 4, 2
    elif cc in _LARGE_SMEM_CCS:
        bm = 32 if m_rows <= 4096 else 64
        bk, nw, ns = 64, 4, 3
    else:
        bm, bk, nw, ns = 32, 64, 4, 2
    grid = (triton.cdiv(m_rows, bm), triton.cdiv(r_dim, br))
    _philox_dropout_lora_a_fwd_kernel[grid](
        x_2d,
        a_weight,
        h,
        m_rows,
        seed,
        float(p_drop),
        K=k_dim,
        R=r_dim,
        stride_xm=x_2d.stride(0),
        stride_xk=x_2d.stride(1),
        stride_ar=a_weight.stride(0),
        stride_ak=a_weight.stride(1),
        stride_hm=h.stride(0),
        stride_hr=h.stride(1),
        HAS_DROPOUT=(p_drop > 0.0),
        EVEN_K=(k_dim % bk == 0),
        USE_IEEE=use_ieee,
        BM=bm,
        BR=br,
        BK=bk,
        num_warps=nw,
        num_stages=ns,
    )
    return h


def philox_dropout_lora_da(
    dh_2d: torch.Tensor,
    x_2d: torch.Tensor,
    seed: int,
    p_drop: float,
    *,
    scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch atomic-free fused Philox-dropout LoRA-A weight-gradient kernel."""
    if _use_cublas_rand4x_fastpath(x_2d):
        if p_drop <= 0.0:
            return torch.mm(dh_2d.t(), x_2d)
        buf = scratch if (scratch is not None and scratch.shape == x_2d.shape) else torch.empty_like(x_2d)
        _launch_philox_dropout_4x(x_2d, buf, seed, p_drop)
        return torch.mm(dh_2d.t(), buf)

    m_rows, r_dim = dh_2d.shape
    k_dim = x_2d.shape[1]
    da = torch.empty((r_dim, k_dim), device=x_2d.device, dtype=x_2d.dtype)
    use_ieee = x_2d.dtype == torch.float32
    cc = _resolve_cc(x_2d.device)
    br = min(64, max(16, triton.next_power_of_2(r_dim)))
    if use_ieee:
        bk, bm, nw, ns = 32, 32, 4, 2
    elif cc in _LARGE_SMEM_CCS:
        bk = 32 if k_dim <= 4096 else 64
        bm, nw, ns = 64, 4, 3
    else:
        bk, bm, nw, ns = 64, 32, 4, 2
    grid = (triton.cdiv(r_dim, br), triton.cdiv(k_dim, bk))
    _philox_dropout_lora_da_kernel[grid](
        dh_2d,
        x_2d,
        da,
        m_rows,
        seed,
        float(p_drop),
        K=k_dim,
        R=r_dim,
        stride_dhm=dh_2d.stride(0),
        stride_dhr=dh_2d.stride(1),
        stride_xm=x_2d.stride(0),
        stride_xk=x_2d.stride(1),
        stride_dar=da.stride(0),
        stride_dak=da.stride(1),
        HAS_DROPOUT=(p_drop > 0.0),
        USE_IEEE=use_ieee,
        BR=br,
        BK=bk,
        BM=bm,
        num_warps=nw,
        num_stages=ns,
    )
    return da


def philox_dropout_lora_dx_add_(
    dx_2d: torch.Tensor,
    dh_2d: torch.Tensor,
    a_weight: torch.Tensor,
    seed: int,
    p_drop: float,
    *,
    scratch: torch.Tensor | None = None,
) -> None:
    """Launch in-place fused ``dx += M_philox(seed) * (dh @ A)`` backward kernel."""
    if _use_cublas_rand4x_fastpath(dx_2d):
        if p_drop <= 0.0:
            dx_2d.addmm_(dh_2d, a_weight, beta=1.0, alpha=1.0)
            return
        buf = scratch if (scratch is not None and scratch.shape == dx_2d.shape) else torch.empty_like(dx_2d)
        torch.mm(dh_2d, a_weight, out=buf)
        _launch_philox_masked_add_4x(dx_2d, buf, seed, p_drop)
        return

    m_rows, k_dim = dx_2d.shape
    r_dim = a_weight.shape[0]
    use_ieee = dx_2d.dtype == torch.float32
    br = min(64, max(16, triton.next_power_of_2(r_dim)))
    if use_ieee:
        bm, bk, nw, ns = 32, 32, 4, 2
    else:
        bm, bk, nw, ns = 64, 64, 4, 2
    grid = (triton.cdiv(m_rows, bm), triton.cdiv(k_dim, bk))
    _philox_dropout_lora_dx_add_kernel[grid](
        dx_2d,
        dh_2d,
        a_weight,
        m_rows,
        seed,
        float(p_drop),
        K=k_dim,
        R=r_dim,
        stride_dxm=dx_2d.stride(0),
        stride_dxk=dx_2d.stride(1),
        stride_dhm=dh_2d.stride(0),
        stride_dhr=dh_2d.stride(1),
        stride_ar=a_weight.stride(0),
        stride_ak=a_weight.stride(1),
        HAS_DROPOUT=(p_drop > 0.0),
        USE_IEEE=use_ieee,
        BM=bm,
        BK=bk,
        BR=br,
        num_warps=nw,
        num_stages=ns,
    )
