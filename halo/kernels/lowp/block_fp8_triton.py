"""Fused Triton kernel for DeepSeek-style 128x128 block FP8 (float8_e4m3fn) weight quantization
with exact power-of-two scales, default-on via ``HALO_FUSED_BLOCK_FP8_QUANT``."""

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

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fused_block_fp8_quant_enabled() -> bool:
    """Return whether the fused Triton block-FP8 weight quantizer is enabled."""
    return fused_kernel_enabled("HALO_FUSED_BLOCK_FP8_QUANT", True)


def _pow2_ge(x: int) -> int:
    p = 1
    while p < x:
        p *= 2
    return p


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def can_use_triton_block_fp8(weight: torch.Tensor, block_size: int = 128) -> bool:
    """Whether ``weight`` qualifies for the fused Triton block-FP8 quantizer."""
    return (
        _HAS_TRITON
        and fused_block_fp8_quant_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(weight)
        and weight.dim() >= 2
        and weight.dtype in _TRITON_DTYPES
        and block_size >= 1
        and not (torch.is_grad_enabled() and weight.requires_grad)
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["N", "K", "NBN", "NBK"])
    def _block_fp8_quant_kernel(
        w_ptr,
        q_ptr,
        s_ptr,
        N,
        K,
        NBN,
        NBK,
        stride_b,
        stride_n,
        stride_k,
        BLK: tl.constexpr,
        ROWS: tl.constexpr,
        COLS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bj = pid % NBK
        t = pid // NBK
        bi = t % NBN
        b = t // NBN

        b64 = b.to(tl.int64)
        n64 = tl.full([], N, tl.int64)
        k64 = tl.full([], K, tl.int64)
        r_base = bi * BLK
        c_base = bj * BLK
        w_base = w_ptr + b64 * stride_b
        q_base = q_ptr + b64 * n64 * k64

        ar = tl.arange(0, ROWS)
        ac = tl.arange(0, COLS)

        # Pass 1: block amax (fp32), preserving NaN propagation identically to torch.amax.
        m = tl.zeros([COLS], dtype=tl.float32)
        has_nan = tl.zeros([], dtype=tl.int32)
        for r0 in range(0, BLK, ROWS):
            lr = r0 + ar
            rows = r_base + lr
            rmask = (lr < BLK) & (rows < N)
            roff = rows.to(tl.int64) * stride_n
            for c0 in range(0, BLK, COLS):
                lc = c0 + ac
                cols = c_base + lc
                cmask = (lc < BLK) & (cols < K)
                coff = cols.to(tl.int64) * stride_k
                mask = rmask[:, None] & cmask[None, :]
                x = tl.load(w_base + roff[:, None] + coff[None, :], mask=mask, other=0.0).to(tl.float32)
                has_nan = has_nan | (tl.sum((x != x).to(tl.int32)) > 0).to(tl.int32)
                m = tl.maximum(m, tl.max(tl.abs(x), axis=0))

        amax = tl.max(m, axis=0)
        amax = tl.maximum(amax, 1e-12)

        # Exact pow2_ceil(amax / 448.0) via IEEE-754 exponent/mantissa bits (448 = 1.75 * 2^8, 0.75 -> 0x600000).
        ab = amax.to(tl.int32, bitcast=True)
        e = (ab >> 23) & 0xFF
        mant = ab & 0x7FFFFF
        se = e - 8 + (mant > 0x600000).to(tl.int32)
        scale = (se << 23).to(tl.float32, bitcast=True)
        inv = ((254 - se) << 23).to(tl.float32, bitcast=True)
        # Match eager _pow2_ceil(NaN | +inf) == ldexp(1.0, 0) == 1.0 bit-for-bit when amax is non-finite.
        nonfinite = (has_nan != 0) | (e == 255)
        scale = tl.where(nonfinite, 1.0, scale)
        inv = tl.where(nonfinite, 1.0, inv)
        tl.store(s_ptr + pid, scale)

        # Pass 2: quantize to IEEE float8_e4m3fn bit pattern (RNE, saturating at +-448).
        for r0 in range(0, BLK, ROWS):
            lr = r0 + ar
            rows = r_base + lr
            rmask = (lr < BLK) & (rows < N)
            rows64 = rows.to(tl.int64)
            roff = rows64 * stride_n
            qroff = rows64 * k64
            for c0 in range(0, BLK, COLS):
                lc = c0 + ac
                cols = c_base + lc
                cmask = (lc < BLK) & (cols < K)
                cols64 = cols.to(tl.int64)
                coff = cols64 * stride_k
                mask = rmask[:, None] & cmask[None, :]
                x = tl.load(w_base + roff[:, None] + coff[None, :], mask=mask, other=0.0)
                q = x.to(tl.float32) * inv

                fb = q.to(tl.int32, bitcast=True)
                abits = fb & 0x7FFFFFFF
                sign = (fb >> 24) & 0x80
                absq = tl.abs(q)

                den = (absq + 16384.0).to(tl.int32, bitcast=True) - (141 << 23)
                nrm = (abits - (120 << 23) + 0x7FFFF + ((abits >> 20) & 1)) >> 20
                res = tl.where(abits < (121 << 23), den, nrm)
                res = tl.where(abits >= (1086 << 20), 0x7E, res)
                res = tl.where(abits > 0x7F800000, 0x7F, res)
                out = (res | sign).to(tl.uint8)

                tl.store(q_base + qroff[:, None] + cols64[None, :], out, mask=mask)


def quantize_block_fp8_triton(weight: torch.Tensor, block_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct Triton block-FP8 quantizer returning ``(float8_e4m3fn, fp32 scale_inv)`` bit-identical to eager."""
    blk = int(block_size)
    n, k = weight.shape[-2:]
    lead = tuple(weight.shape[:-2])
    nbn = (n + blk - 1) // blk
    nbk = (k + blk - 1) // blk

    q_u8 = torch.empty(lead + (n, k), dtype=torch.uint8, device=weight.device)
    scale = torch.empty(lead + (nbn, nbk), dtype=torch.float32, device=weight.device)

    if weight.numel() == 0 or scale.numel() == 0:
        return q_u8.view(torch.float8_e4m3fn), scale

    w3 = weight.unsqueeze(0) if weight.dim() == 2 else weight.reshape(-1, n, k)
    batch = w3.shape[0]

    p2 = _pow2_ge(blk)
    rows = min(16, p2)
    cols = min(128, p2)

    grid = (batch * nbn * nbk,)
    _block_fp8_quant_kernel[grid](
        w3,
        q_u8,
        scale,
        n,
        k,
        nbn,
        nbk,
        w3.stride(0),
        w3.stride(1),
        w3.stride(2),
        BLK=blk,
        ROWS=rows,
        COLS=cols,
        num_warps=4,
    )
    return q_u8.view(torch.float8_e4m3fn), scale
