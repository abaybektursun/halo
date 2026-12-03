"""Fused Triton dequantization of a block-scaled expert bank (NVFP4 or MXFP8) to bf16: one kernel reads the packed
weights and their block scales once and writes the bf16 weights, bit-identical to the eager
:func:`~halo.kernels.lowp.quantization.dequantize`."""

import os

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN

# Output elements per program: a multiple of both formats' block sizes (16, 32) that divides K=1152, 2304, and 4608.
FUSED_DEQUANT_BLOCK = 128
_BANK_BLOCK_R = 8
# A kernel reads a module-level value only as a constexpr.
_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)


@triton.jit
def _e2m1(code):
    """fp32 value of each e2m1 code (bit 3 the sign): 0, 0.5, 1, 1.5, 2, 3, 4, 6."""
    magnitude = code & 7
    exponent = magnitude >> 1
    mantissa = (magnitude & 1).to(tl.float32)
    value = tl.where(exponent == 0, mantissa * 0.5, (1.0 + mantissa * 0.5) * pow2(exponent - 1))
    # A multiply by the sign, as eager applies it: code 8 is -0.
    return value * tl.where(code >= 8, -1.0, 1.0)


@triton.jit
def _ptx_e2m1_pair_f32(b_u32):
    """PTX byte-permute decoder for a uint8 nibble pair -> bit-exact (lo_f32, hi_f32), preserving -0.0."""
    return tl.inline_asm_elementwise(
        """
        {
            .reg .u32 s_lo, s_hi, sel, h32, sgn;
            .reg .b16 b16_0, b16_1;
            and.b32 s_lo, $2, 0x07;
            shl.b32 s_lo, s_lo, 4;
            and.b32 s_hi, $2, 0x70;
            shl.b32 s_hi, s_hi, 8;
            or.b32 sel, s_lo, s_hi;
            prmt.b32 h32, 0x3E3C3800, 0x46444240, sel;
            and.b32 sgn, $2, 0x08;
            shl.b32 sgn, sgn, 12;
            or.b32 h32, h32, sgn;
            and.b32 sgn, $2, 0x80;
            shl.b32 sgn, sgn, 24;
            or.b32 h32, h32, sgn;
            mov.b32 {b16_0, b16_1}, h32;
            cvt.f32.f16 $0, b16_0;
            cvt.f32.f16 $1, b16_1;
        }
        """,
        "=f,=f,r",
        [b_u32],
        dtype=(tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


# One binary per (K): rows_per_expert/rows_per_scale/scale_groups and pointers stay unspecialized so warm-up covers
# every slice and odd row count in one compiled binary.
@triton.jit(
    do_not_specialize=["rows_per_expert", "rows_per_scale", "scale_groups"],
    do_not_specialize_on_alignment=["data_ptr", "scales_ptr", "global_ptr", "out_ptr"],
)
def _nvfp4_bank_kernel(
    data_ptr,
    scales_ptr,
    global_ptr,
    out_ptr,
    rows_per_expert,
    rows_per_scale,
    scale_groups,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_PTX: tl.constexpr,
):
    """Vectorized BLOCK_R-row NVFP4 bank decode: nibble pairs -> fp32 * (e4m3_scale * global_scale) -> bf16."""
    n_tiles = tl.cdiv(rows_per_expert, BLOCK_R)
    pid_en = tl.program_id(0)
    e = (pid_en // n_tiles).to(tl.int64)
    n0 = (pid_en % n_tiles) * BLOCK_R
    n_offs = n0 + tl.arange(0, BLOCK_R)
    n_mask = n_offs < rows_per_expert
    row_offs = e * rows_per_expert + n_offs
    col0 = tl.program_id(1) * BLOCK_K

    kh = (col0 // 2) + tl.arange(0, BLOCK_K // 2)
    kb = (col0 // 16) + tl.arange(0, BLOCK_K // 16)
    packed = tl.load(
        data_ptr + row_offs[:, None] * (K // 2) + kh[None, :],
        mask=n_mask[:, None],
        other=0,
    ).to(tl.int32)
    if USE_PTX:
        lo, hi = _ptx_e2m1_pair_f32(packed.to(tl.uint32))
    else:
        lo, hi = _e2m1(packed & 0x0F), _e2m1(packed >> 4)
    elements = tl.reshape(tl.join(lo, hi), [BLOCK_R, BLOCK_K // 16, 16])

    scales = tl.load(
        scales_ptr + row_offs[:, None] * (K // 16) + kb[None, :],
        mask=n_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    g_idx = tl.minimum(n_offs // rows_per_scale, scale_groups - 1)
    g_scale = tl.load(global_ptr + e * scale_groups + g_idx, mask=n_mask, other=1.0).to(tl.float32)
    scales = mul_rn(scales, g_scale[:, None])
    out = tl.reshape(mul_rn(elements, scales[:, :, None]), [BLOCK_R, BLOCK_K])
    tl.store(
        out_ptr + row_offs[:, None] * K + col0 + tl.arange(0, BLOCK_K)[None, :],
        out.to(tl.bfloat16),
        mask=n_mask[:, None],
    )


# A one-expert slice's scales start at a multiple of 8 bytes, off 16-byte alignment at an odd row count.
@triton.jit(
    do_not_specialize=["rows_per_expert"],
    do_not_specialize_on_alignment=["data_ptr", "scales_ptr", "out_ptr"],
)
def _mxfp8_bank_kernel(
    data_ptr,
    scales_ptr,
    out_ptr,
    rows_per_expert,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Vectorized BLOCK_R-row MXFP8 bank decode: e4m3 elements * e8m0 scale per 32, NaN for code 255."""
    n_tiles = tl.cdiv(rows_per_expert, BLOCK_R)
    pid_en = tl.program_id(0)
    e = (pid_en // n_tiles).to(tl.int64)
    n0 = (pid_en % n_tiles) * BLOCK_R
    n_offs = n0 + tl.arange(0, BLOCK_R)
    n_mask = n_offs < rows_per_expert
    row_offs = e * rows_per_expert + n_offs
    col0 = tl.program_id(1) * BLOCK_K

    kc = col0 + tl.arange(0, BLOCK_K)
    kb = (col0 // 32) + tl.arange(0, BLOCK_K // 32)
    elements = tl.load(
        data_ptr + row_offs[:, None] * K + kc[None, :],
        mask=n_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    codes = tl.load(
        scales_ptr + row_offs[:, None] * (K // 32) + kb[None, :],
        mask=n_mask[:, None],
        other=0,
    ).to(tl.int32)
    scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
    out = tl.reshape(
        mul_rn(tl.reshape(elements, [BLOCK_R, BLOCK_K // 32, 32]), scales[:, :, None]), [BLOCK_R, BLOCK_K]
    )
    tl.store(
        out_ptr + row_offs[:, None] * K + kc[None, :],
        out.to(tl.bfloat16),
        mask=n_mask[:, None],
    )


def supports_fused_dequant(data: torch.Tensor, in_features: int) -> bool:
    """Whether :func:`dequantize_bank_triton` takes a bank of packed ``data`` and ``in_features`` (``K``) columns:
    on CUDA, at ``K`` a multiple of :data:`FUSED_DEQUANT_BLOCK`."""
    return data.is_cuda and in_features % FUSED_DEQUANT_BLOCK == 0


def dequantize_bank_triton(
    data: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor | None, quant_format: str
) -> torch.Tensor:
    """bf16 ``[E, N, K]`` of a bank's contiguous CUDA ``data`` (``[E, N, K/2]`` nibbles or ``[E, N, K]`` e4m3) and
    ``scales`` (one per block along ``K``); NVFP4 takes its ``global_scale``, ``[E]`` or ``[E, G]`` over ``G`` equal
    row groups. Raises off :func:`supports_fused_dequant`."""
    num_experts, rows_per_expert = data.shape[:2]
    in_features = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if not supports_fused_dequant(data, in_features):
        raise ValueError(
            f"the fused dequant takes a CUDA bank at K a multiple of {FUSED_DEQUANT_BLOCK}, got K={in_features} on "
            f"{data.device}"
        )
    out = torch.empty((num_experts, rows_per_expert, in_features), dtype=torch.bfloat16, device=data.device)
    if num_experts == 0 or rows_per_expert == 0:
        return out
    block_k = 256 if in_features % 256 == 0 else FUSED_DEQUANT_BLOCK
    grid = (num_experts * triton.cdiv(rows_per_expert, _BANK_BLOCK_R), in_features // block_k)
    if quant_format == "nvfp4":
        scale_groups = global_scale.shape[1] if global_scale.dim() == 2 else 1
        use_ptx = bool(data.is_cuda) and os.environ.get("TRITON_INTERPRET") != "1"
        _nvfp4_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            global_scale.float().contiguous(),
            out,
            rows_per_expert,
            rows_per_expert // scale_groups,
            scale_groups,
            K=in_features,
            BLOCK_K=block_k,
            BLOCK_R=_BANK_BLOCK_R,
            USE_PTX=use_ptx,
            num_warps=4,
        )
    else:
        _mxfp8_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            out,
            rows_per_expert,
            K=in_features,
            BLOCK_K=block_k,
            BLOCK_R=_BANK_BLOCK_R,
            num_warps=4,
        )
    return out
