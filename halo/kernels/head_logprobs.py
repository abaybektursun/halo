"""Log-probs (and entropy) of target tokens straight from hidden states, never materializing the logits: a dual-chunked
(sequence × vocab) matmul with online softmax and a recompute backward. A row may carry several targets that share its
one ``log Z`` (a sampled token and its candidates). A LoRA adapter's delta joins each tile as its low-rank pair.

On CUDA, the per-tile forward online softmax + scalar target gather and backward ``dlogits`` kernels dispatch to fused
zero-spill, atomic-free Triton kernels (default-on via ``HALO_FUSED_CHUNKED_HEAD_LOGPROBS=1``, opt-out ``=0``)."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from halo.kernels.fp32_matmul import gemm_dtype, mm_fp32
from halo.kernels.fused_profile import fused_kernel_enabled

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

# The working set is a few [seq, vocab] fp32 tiles (4096 × 16384 × 4 B = 256 MiB each); tiles sized well below this
# leave the sweep launch-bound on large-vocabulary models.
SEQ_TILE = 4096
VOCAB_TILE = 16384

# A CPU compile costs seconds per graph on a path only tests take, so there the same functions run eagerly.
_COMPILED_DEVICE_TYPES = frozenset({"cuda"})

# ``deterministic`` skips on-device benchmarking, so ranks seeing the same tiles (TP, ETP replicas) and reruns compile
# the same kernels. One thread builds a graph's few small kernels in-process, sparing a pool of up to 32 workers per
# rank.
_TILE_COMPILE_OPTIONS = {"deterministic": True, "compile_threads": 1}

# Upper bound on candidate count per row served by the fused Triton multi-target loop; larger candidate sets fall back.
_MAX_TRITON_MULTI_TARGETS = 64
# Test-only override to exercise the exact Triton tile kernels on CPU under TRITON_INTERPRET=1 without perturbing CPU
# inductor tests that monkeypatch _COMPILED_DEVICE_TYPES.
_ALLOW_TRITON_ON_CPU_FOR_TESTS = False
_TRITON_TARGET_DTYPES = (torch.int64, torch.int32)
_LOG2E = tl.constexpr(1.4426950408889634) if _HAS_TRITON else 1.4426950408889634


def fused_chunked_head_logprobs_enabled() -> bool:
    """Return whether the fused Triton tile kernels inside ``chunked_head_logprobs`` are enabled."""
    return fused_kernel_enabled("HALO_FUSED_CHUNKED_HEAD_LOGPROBS", True)


def _next_pow2(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def can_use_triton_head_logprobs(raw: torch.Tensor, targets: torch.Tensor) -> bool:
    """Return True when the fused zero-spill Triton tile kernels can serve ``raw`` and ``targets``."""
    if not (_HAS_TRITON and fused_chunked_head_logprobs_enabled() and not torch.compiler.is_compiling()):
        return False
    if not (raw.is_cuda or _ALLOW_TRITON_ON_CPU_FOR_TESTS):
        return False
    if raw.dim() != 2 or raw.numel() == 0 or raw.stride(1) != 1:
        return False
    if targets.dtype not in _TRITON_TARGET_DTYPES:
        return False
    return not (targets.dim() == 2 and targets.shape[1] > _MAX_TRITON_MULTI_TARGETS)


if _HAS_TRITON:

    @triton.jit
    def _triton_tanh(x):
        """Overflow-free odd fp32 tanh(x) with 5th-order Taylor near zero and SFU exp2."""
        ax = tl.abs(x)
        e = tl.math.exp2((-2.8853900817779268) * ax)
        x2 = x * x
        poly = x * (1.0 - x2 * (1.0 / 3.0 - x2 * (2.0 / 15.0)))
        t_far = tl.where(x >= 0.0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
        return tl.where(ax < 0.05, poly, t_far)

    @triton.jit
    def _triton_softcap_fwd_jac(u, softcap, inv_softcap):
        """Returns ``(softcap * tanh(u / softcap), sech^2(u / softcap))`` from pre-cap ``u``."""
        x = u * inv_softcap
        ax = tl.abs(x)
        e = tl.math.exp2((-2.8853900817779268) * ax)
        x2 = x * x
        poly = x * (1.0 - x2 * (1.0 / 3.0 - x2 * (2.0 / 15.0)))
        t_far = tl.where(x >= 0.0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
        tanh_x = tl.where(ax < 0.05, poly, t_far)
        denom = 1.0 + e
        sech2 = 4.0 * e / (denom * denom)
        return softcap * tanh_x, sech2

    @triton.jit
    def _triton_expm1(x):
        """Cancellation-free fp32 expm1(x) for confident-target gradients ``exp(e) - 1``."""
        ax = tl.abs(x)
        poly = x * (1.0 + x * (0.5 + x * ((1.0 / 6.0) + x * (1.0 / 24.0))))
        return tl.where(ax < 1e-3, poly, tl.math.exp2(x * _LOG2E) - 1.0)

    @triton.jit(
        do_not_specialize=[
            "R",
            "W",
            "vocab_start",
            "M_tgt",
            "inv_t",
            "logit_scale",
            "softcap",
            "inv_softcap",
            "stride_rm",
            "stride_tm",
            "stride_tlm",
        ]
    )
    def _head_logprobs_fwd_tile_kernel(
        raw_ptr,
        bias_ptr,
        targets_ptr,
        max_old_ptr,
        sum_exp_ptr,
        sum_exp_z_ptr,
        target_logit_ptr,
        R,
        W,
        vocab_start,
        M_tgt,
        inv_t,
        logit_scale,
        softcap,
        inv_softcap,
        stride_rm,
        stride_tm,
        stride_tlm,
        HAS_BIAS: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        COMPUTE_ENTROPY: tl.constexpr,
        MULTI_TARGET: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Single-pass streaming online softmax + direct scalar target gather over one ``[R, W]`` vocab tile."""
        r = tl.program_id(0)
        if r >= R:
            return
        r_i64 = r.to(tl.int64)
        vocab_start_i64 = vocab_start.to(tl.int64)
        row_base = r_i64 * stride_rm.to(tl.int64)

        m_i = tl.load(max_old_ptr + r_i64).to(tl.float32)
        l_i = tl.load(sum_exp_ptr + r_i64).to(tl.float32)
        lz_i = tl.load(sum_exp_z_ptr + r_i64).to(tl.float32) if COMPUTE_ENTROPY else tl.full((), 0.0, dtype=tl.float32)

        for w_off in range(0, W, BLOCK_W):
            cols = w_off + tl.arange(0, BLOCK_W)
            mask = cols < W
            cols_i64 = cols.to(tl.int64)
            x = tl.load(raw_ptr + row_base + cols_i64, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            if HAS_BIAS:
                x = x + tl.load(bias_ptr + vocab_start_i64 + cols_i64, mask=mask, other=0.0).to(tl.float32)
            if HAS_SCALE:
                x = x * logit_scale
            if HAS_SOFTCAP:
                x = softcap * _triton_tanh(x * inv_softcap)
            z = x * inv_t
            z_masked = tl.where(mask, z, -float("inf"))
            blk_max = tl.max(z_masked, axis=0)
            m_new = tl.maximum(m_i, blk_max)
            m_diff = tl.where(m_i == -float("inf"), -1.0e30, m_i - m_new)
            rescale = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_diff * _LOG2E))
            z_diff = tl.where(mask, z - m_new, -1.0e30)
            exps = tl.where(mask, tl.math.exp2(z_diff * _LOG2E), 0.0)
            l_i = l_i * rescale + tl.sum(exps, axis=0)
            if COMPUTE_ENTROPY:
                lz_i = lz_i * rescale + tl.sum(exps * tl.where(mask, z, 0.0), axis=0)
            m_i = m_new

        tl.store(max_old_ptr + r_i64, m_i)
        tl.store(sum_exp_ptr + r_i64, l_i)
        if COMPUTE_ENTROPY:
            tl.store(sum_exp_z_ptr + r_i64, lz_i)

        if MULTI_TARGET:
            t_row = r_i64 * stride_tm.to(tl.int64)
            tl_row = r_i64 * stride_tlm.to(tl.int64)
            for j in range(0, M_tgt):
                tgt = tl.load(targets_ptr + t_row + j).to(tl.int64)
                col = tgt - vocab_start_i64
                if (tgt >= 0) & (col >= 0) & (col < W):
                    tx = tl.load(raw_ptr + row_base + col).to(tl.float32)
                    if HAS_BIAS:
                        tx = tx + tl.load(bias_ptr + vocab_start_i64 + col).to(tl.float32)
                    if HAS_SCALE:
                        tx = tx * logit_scale
                    if HAS_SOFTCAP:
                        tx = softcap * _triton_tanh(tx * inv_softcap)
                    tl.store(target_logit_ptr + tl_row + j, tx * inv_t)
        else:
            tgt = tl.load(targets_ptr + r_i64).to(tl.int64)
            col = tgt - vocab_start_i64
            if (tgt >= 0) & (col >= 0) & (col < W):
                tx = tl.load(raw_ptr + row_base + col).to(tl.float32)
                if HAS_BIAS:
                    tx = tx + tl.load(bias_ptr + vocab_start_i64 + col).to(tl.float32)
                if HAS_SCALE:
                    tx = tx * logit_scale
                if HAS_SOFTCAP:
                    tx = softcap * _triton_tanh(tx * inv_softcap)
                tl.store(target_logit_ptr + r_i64, tx * inv_t)

    @triton.jit(
        do_not_specialize=[
            "R",
            "W",
            "vocab_start",
            "M_tgt",
            "inv_t",
            "logit_scale",
            "softcap",
            "inv_softcap",
            "stride_rm",
            "stride_dm",
            "stride_tm",
            "stride_gm",
        ]
    )
    def _head_logprobs_bwd_tile_kernel(
        raw_ptr,
        bias_ptr,
        targets_ptr,
        log_z_ptr,
        grad_ptr,
        grad_sum_ptr,
        grad_logits_ptr,
        R,
        W,
        vocab_start,
        M_tgt,
        inv_t,
        logit_scale,
        softcap,
        inv_softcap,
        stride_rm,
        stride_dm,
        stride_tm,
        stride_gm,
        HAS_BIAS: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        MULTI_TARGET: tl.constexpr,
        STORE_FP32_RAW: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Fused single-pass ``dlogits`` backward kernel for one ``[R, W]`` vocab tile (0 B spill, 0 atomics)."""
        r = tl.program_id(0)
        pid_w = tl.program_id(1)
        if r >= R:
            return
        r_i64 = r.to(tl.int64)
        vocab_start_i64 = vocab_start.to(tl.int64)
        col_lo = pid_w.to(tl.int64) * BLOCK_W
        cols = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        mask = cols < W
        cols_i64 = cols.to(tl.int64)
        row_base = r_i64 * stride_rm.to(tl.int64)

        x = tl.load(raw_ptr + row_base + cols_i64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_BIAS:
            x = x + tl.load(bias_ptr + vocab_start_i64 + cols_i64, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            x = x * logit_scale
        if HAS_SOFTCAP:
            logits, sech2 = _triton_softcap_fwd_jac(x, softcap, inv_softcap)
        else:
            logits = x
            sech2 = 1.0

        lz = tl.load(log_z_ptr + r_i64).to(tl.float32)
        e = logits * inv_t - lz

        if MULTI_TARGET:
            g_sum = tl.load(grad_sum_ptr + r_i64).to(tl.float32)
            p = tl.math.exp2(e * _LOG2E)
            dl = -g_sum * p
            col_hi = col_lo + BLOCK_W
            t_row = r_i64 * stride_tm.to(tl.int64)
            g_row = r_i64 * stride_gm.to(tl.int64)
            for j in range(0, M_tgt):
                tgt = tl.load(targets_ptr + t_row + j).to(tl.int64)
                tgt_col = tgt - vocab_start_i64
                if (tgt >= 0) & (tgt_col >= col_lo) & (tgt_col < col_hi):
                    g_j = tl.load(grad_ptr + g_row + j).to(tl.float32)
                    dl = dl + tl.where(cols_i64 == tgt_col, g_j, 0.0)
            dl = dl * inv_t
        else:
            g = tl.load(grad_ptr + r_i64).to(tl.float32)
            tgt = tl.load(targets_ptr + r_i64).to(tl.int64)
            tgt_col = tgt - vocab_start_i64
            is_tgt = (tgt >= 0) & (cols_i64 == tgt_col) & mask
            p = tl.math.exp2(e * _LOG2E)
            dl = tl.where(is_tgt, -g * _triton_expm1(e), -g * p) * inv_t

        if HAS_SOFTCAP:
            dl = dl * sech2
        if HAS_SCALE:
            dl = dl * logit_scale

        tl.store(
            grad_logits_ptr + r_i64 * stride_dm.to(tl.int64) + cols_i64,
            dl.to(grad_logits_ptr.dtype.element_ty),
            mask=mask,
        )
        if STORE_FP32_RAW:
            tl.store(raw_ptr + row_base + cols_i64, dl, mask=mask)

    @triton.jit(do_not_specialize=["R", "W", "stride_m"])
    def _head_logprobs_bias_colsum_kernel(
        src_ptr,
        db_ptr,
        R,
        W,
        stride_m,
        BLOCK_W: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Atomic-free fp32 column sum accumulating into ``grad_bias[vocab_start:vocab_end]``."""
        w0 = tl.program_id(0) * BLOCK_W
        if w0 >= W:
            return
        offs_w = w0 + tl.arange(0, BLOCK_W)
        mask_w = offs_w < W
        offs_w_i64 = offs_w.to(tl.int64)
        acc = tl.zeros([BLOCK_W], dtype=tl.float32)
        for r0 in range(0, R, BLOCK_R):
            offs_r = r0 + tl.arange(0, BLOCK_R)
            mask_r = offs_r < R
            vals = tl.load(
                src_ptr + offs_r[:, None].to(tl.int64) * stride_m.to(tl.int64) + offs_w_i64[None, :],
                mask=mask_r[:, None] & mask_w[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            acc += tl.sum(vals, axis=0)
        prev = tl.load(db_ptr + offs_w_i64, mask=mask_w, other=0.0).to(tl.float32)
        tl.store(db_ptr + offs_w_i64, prev + acc, mask=mask_w)


def _triton_forward_tile(
    raw: torch.Tensor,
    bias: torch.Tensor | None,
    targets: torch.Tensor,
    vocab_start: int,
    max_old: torch.Tensor,
    sum_exp: torch.Tensor,
    sum_exp_z: torch.Tensor | None,
    target_logit: torch.Tensor,
    inv_t: float,
    logit_scale: float | None,
    softcap: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Launch the fused single-pass Triton forward tile kernel (in-place updates of running accumulators)."""
    n_rows, width = int(raw.shape[0]), int(raw.shape[1])
    multi = targets.dim() == 2
    m_tgt = int(targets.shape[1]) if multi else 1
    has_bias = bias is not None
    has_scale = logit_scale is not None
    has_softcap = softcap is not None
    compute_entropy = sum_exp_z is not None
    cap_val = float(softcap) if has_softcap else 1.0
    inv_cap = (1.0 / cap_val) if has_softcap else 1.0
    scale_val = float(logit_scale) if has_scale else 1.0
    block_w = max(64, min(2048, _next_pow2(width)))

    _head_logprobs_fwd_tile_kernel[(n_rows,)](
        raw,
        bias if has_bias else raw,
        targets,
        max_old,
        sum_exp,
        sum_exp_z if compute_entropy else sum_exp,
        target_logit,
        n_rows,
        width,
        int(vocab_start),
        m_tgt,
        float(inv_t),
        scale_val,
        cap_val,
        inv_cap,
        int(raw.stride(0)),
        int(targets.stride(0)) if multi else 1,
        int(target_logit.stride(0)) if multi else 1,
        HAS_BIAS=has_bias,
        HAS_SCALE=has_scale,
        HAS_SOFTCAP=has_softcap,
        COMPUTE_ENTROPY=compute_entropy,
        MULTI_TARGET=multi,
        BLOCK_W=block_w,
        num_warps=8,
        num_stages=2,
    )
    return max_old, sum_exp, sum_exp_z, target_logit


def _triton_backward_tile(
    raw: torch.Tensor,
    bias: torch.Tensor | None,
    targets: torch.Tensor,
    vocab_start: int,
    log_z: torch.Tensor,
    grad: torch.Tensor,
    grad_sum: torch.Tensor | None,
    inv_t: float,
    logit_scale: float | None,
    softcap: float | None,
    grad_logits_out: torch.Tensor,
    grad_bias_slice: torch.Tensor | None,
) -> torch.Tensor:
    """Launch the fused Triton backward ``dlogits`` kernel (+ optional atomic-free fp32 bias column sum)."""
    n_rows, width = int(raw.shape[0]), int(raw.shape[1])
    multi = targets.dim() == 2
    m_tgt = int(targets.shape[1]) if multi else 1
    has_bias = bias is not None
    has_scale = logit_scale is not None
    has_softcap = softcap is not None
    needs_bias_grad = grad_bias_slice is not None
    store_fp32_raw = needs_bias_grad and grad_logits_out.dtype != torch.float32
    cap_val = float(softcap) if has_softcap else 1.0
    inv_cap = (1.0 / cap_val) if has_softcap else 1.0
    scale_val = float(logit_scale) if has_scale else 1.0
    block_w = max(64, min(1024, _next_pow2(width)))

    _head_logprobs_bwd_tile_kernel[(n_rows, triton.cdiv(width, block_w))](
        raw,
        bias if has_bias else raw,
        targets,
        log_z,
        grad,
        grad_sum if multi and grad_sum is not None else grad,
        grad_logits_out,
        n_rows,
        width,
        int(vocab_start),
        m_tgt,
        float(inv_t),
        scale_val,
        cap_val,
        inv_cap,
        int(raw.stride(0)),
        int(grad_logits_out.stride(0)),
        int(targets.stride(0)) if multi else 1,
        int(grad.stride(0)) if multi else 1,
        HAS_BIAS=has_bias,
        HAS_SCALE=has_scale,
        HAS_SOFTCAP=has_softcap,
        MULTI_TARGET=multi,
        STORE_FP32_RAW=store_fp32_raw,
        BLOCK_W=block_w,
        num_warps=8,
        num_stages=2,
    )
    if needs_bias_grad:
        src = raw if store_fp32_raw else grad_logits_out
        bias_bw = 128
        _head_logprobs_bias_colsum_kernel[(triton.cdiv(width, bias_bw),)](
            src,
            grad_bias_slice,
            n_rows,
            width,
            int(src.stride(0)),
            BLOCK_W=bias_bw,
            BLOCK_R=32,
            num_warps=4,
            num_stages=2,
        )
    return grad_logits_out


def warm_head_logprobs_kernels(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Compile the fused ``chunked_head_logprobs`` Triton kernels (fwd + bwd) at load time to avoid Step-1 JIT."""
    if not (_HAS_TRITON and fused_chunked_head_logprobs_enabled() and device.type == "cuda"):
        return
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        dtype = torch.bfloat16
    raw = torch.zeros((4, 2048), device=device, dtype=torch.float32)
    targets = torch.zeros((4,), device=device, dtype=torch.int64)
    max_old = torch.full((4,), float("-inf"), device=device, dtype=torch.float32)
    sum_exp = torch.zeros((4,), device=device, dtype=torch.float32)
    target_logit = torch.zeros((4,), device=device, dtype=torch.float32)
    _triton_forward_tile(raw, None, targets, 0, max_old, sum_exp, None, target_logit, 1.0, None, None)
    log_z = max_old + torch.log(sum_exp)
    grad = torch.ones((4,), device=device, dtype=torch.float32)
    grad_logits = torch.empty((4, 2048), device=device, dtype=dtype)
    _triton_backward_tile(raw, None, targets, 0, log_z, grad, None, 1.0, None, None, grad_logits, None)


@dataclass(frozen=True, eq=False)
class LowRankDelta:
    """``scaling · inputs @ down.T @ up.T`` added to the head's logits: a LoRA adapter's ``lora_A`` (``down``,
    ``[r, H]``) and ``lora_B`` (``up``, ``[V, r]``) weights, ``inputs`` its own ``(..., H)`` input (the head's input
    after the adapter's dropout)."""

    inputs: torch.Tensor
    down: torch.Tensor
    up: torch.Tensor
    scaling: float


def _low_rank_deltas(scalings: tuple[float, ...], tensors: Sequence[torch.Tensor]) -> list[LowRankDelta]:
    return [
        LowRankDelta(inputs, down, up, scaling)
        for scaling, (inputs, down, up) in zip(
            scalings, (tensors[i : i + 3] for i in range(0, len(tensors), 3)), strict=True
        )
    ]


def _low_rank_factors(low_rank: Sequence[LowRankDelta], start: int, end: int) -> list[torch.Tensor]:
    """Each delta's ``scaling · inputs @ down.T`` over rows ``[start, end)``: ``[rows, r]`` fp32, once per sequence
    tile, so a vocab tile pays one ``[rows, r] @ [r, width]`` GEMM per adapter."""
    return [mm_fp32(delta.inputs[start:end], delta.down.t()) * delta.scaling for delta in low_rank]


def _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end) -> torch.Tensor:
    """The tile's fp32 logits before the bias: the base GEMM plus each low-rank delta, never ``W + B·A``. The delta's
    product runs in fp32: its inner dimension is the rank, so it costs what a bf16 one does (the tile's read and write
    bound both), while rounding the factor and ``B`` to bf16 moved log-probs by up to 4e-2 nats."""
    raw = mm_fp32(hidden_chunk, weight_chunk.t())
    for delta, factor in zip(low_rank, factors, strict=True):
        raw.addmm_(factor, delta.up[vocab_start:vocab_end].t().float())
    return raw


def _head_logits(raw, bias, vocab_start, logit_scale, softcap) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Before the temperature: the fp32 bias, the logit scale, then the softcap, as the model's forward orders them.
    Also returns the cap's ``tanh``, which its derivative reuses."""
    logits = raw
    if bias is not None:
        logits = logits + bias.narrow(0, vocab_start, raw.shape[1])
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is None:
        return logits, None
    tanh = torch.tanh(logits / softcap)
    return tanh * softcap, tanh


def _is_target(targets, vocab_start, width) -> torch.Tensor:
    """An iota compare rather than an index write, so a compiled tile keeps the one-hot inside its one kernel."""
    return torch.arange(width, device=targets.device) == (targets - vocab_start).unsqueeze(-1)


def _target_slots(targets, vocab_start, width) -> tuple[torch.Tensor, torch.Tensor]:
    """``(column, in_tile)`` of each ``[rows, m]`` target in this vocab tile; an id below 0 is in no tile."""
    column = targets - vocab_start
    in_tile = (targets >= 0) & (column >= 0) & (column < width)
    return column.clamp(0, width - 1), in_tile


def _forward_tile(
    raw, bias, targets, vocab_start, max_old, sum_exp, sum_exp_z, target_logit, inv_t, logit_scale, softcap
):
    """One vocab tile folded into ``(max, Σ exp(z − max), Σ exp(z − max)·z or None, target logit)`` over
    temperature-scaled logits ``z``. The entropy rides the same sweep (``log Z − Σ exp(z − max)·z / Σ exp(z − max)``),
    sparing a second full-vocab matmul."""
    logits = _head_logits(raw, bias, vocab_start, logit_scale, softcap)[0] * inv_t
    max_new = torch.maximum(max_old, logits.amax(dim=-1))
    rescale = torch.exp(max_old - max_new)
    exps = torch.exp(logits - max_new.unsqueeze(-1))
    sum_exp = sum_exp * rescale + exps.sum(dim=-1)
    if sum_exp_z is not None:
        sum_exp_z = sum_exp_z * rescale + (exps * logits).sum(dim=-1)
    if targets.dim() == 2:
        column, in_tile = _target_slots(targets, vocab_start, raw.shape[1])
        return max_new, sum_exp, sum_exp_z, target_logit + torch.where(in_tile, logits.gather(1, column), 0.0)
    is_target = _is_target(targets, vocab_start, raw.shape[1])
    target_logit = target_logit + torch.where(is_target, logits, 0.0).sum(dim=-1)
    return max_new, sum_exp, sum_exp_z, target_logit


def _backward_tile(raw, bias, targets, vocab_start, log_z, grad, inv_t, logit_scale, softcap, grad_dtype):
    """``grad · (onehot − softmax)`` carried through the temperature, the cap's ``1 − tanh²`` and the logit scale, in
    the dtype the gradient GEMMs take. The column sum, the bias's gradient, is taken before that cast. With ``m``
    targets per row it is ``Σ_j grad_j · onehot_j − (Σ_j grad_j) · softmax`` over the unmasked ones, the one-hots
    scatter-added so no ``[rows, m, width]`` plane exists."""
    logits, tanh = _head_logits(raw, bias, vocab_start, logit_scale, softcap)
    probs = torch.exp(logits * inv_t - log_z.unsqueeze(-1))
    if targets.dim() == 2:
        column, in_tile = _target_slots(targets, vocab_start, raw.shape[1])
        grad = torch.where(targets >= 0, grad, 0.0)
        picked = torch.zeros_like(probs).scatter_add(1, column, torch.where(in_tile, grad, 0.0))
        grad_logits = (picked - grad.sum(dim=-1, keepdim=True) * probs) * inv_t
    else:
        grad = grad.unsqueeze(-1)
        is_target = _is_target(targets, vocab_start, raw.shape[1])
        grad_logits = (torch.where(is_target, grad, 0.0) - grad * probs) * inv_t
    if tanh is not None:
        grad_logits = grad_logits * (1.0 - tanh.square())
    if logit_scale is not None:
        grad_logits = grad_logits * logit_scale
    return grad_logits.to(grad_dtype), grad_logits.sum(dim=0) if bias is not None else None


def _compile_tile(fn):
    """Compiled whole (a graph break raises): rows, tile width and vocab offset are symbolic, head scalars inputs."""
    return torch.compile(fn, dynamic=True, fullgraph=True, options=_TILE_COMPILE_OPTIONS)


_COMPILED_TILES = (_compile_tile(_forward_tile), _compile_tile(_backward_tile))


def _tile_functions(raw: torch.Tensor):
    """Eager on a tile one row or column wide. Dynamo specializes a size of 1, so such a tile, which a ragged batch can
    end on at any step, would compile a graph of its own mid-run, on that rank alone."""
    if raw.device.type in _COMPILED_DEVICE_TYPES and min(raw.shape) > 1:
        return _COMPILED_TILES
    return _forward_tile, _backward_tile


def _rows(t: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """A contiguous copy, as a compiled tile's guards would key on a view's base sizes, which change from step to step,
    or the stride 0 of an expanded upstream gradient (``logps.sum()``)."""
    return t[start:end].clone(memory_format=torch.contiguous_format)


def _tile_bias(bias: torch.Tensor | None) -> torch.Tensor | None:
    """fp32 and detached, so neither its dtype nor whether it trains gives a compiled tile a graph of its own."""
    return None if bias is None else bias.detach().float().contiguous()


def _autocast_off(device: torch.device):
    """A caller's bf16 autocast would round an fp32 GEMM's logits to bf16 and give compiled tiles a graph per state."""
    return torch.autocast(device.type, enabled=False)


def _online_softmax_tile(
    hidden_chunk, weight, targets_chunk, bias, inv_t, logit_scale, softcap, compute_entropy, low_rank, factors
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """One sequence tile swept over every vocab tile: ``(target logit, log Z, entropy or None)``."""
    device = hidden_chunk.device
    n_chunk = hidden_chunk.shape[0]
    max_old = torch.full((n_chunk,), float("-inf"), device=device, dtype=torch.float32)
    sum_exp = torch.zeros((n_chunk,), device=device, dtype=torch.float32)
    sum_exp_z = torch.zeros((n_chunk,), device=device, dtype=torch.float32) if compute_entropy else None
    target_logit = torch.zeros(targets_chunk.shape, device=device, dtype=torch.float32)

    for vocab_start in range(0, weight.shape[0], VOCAB_TILE):
        vocab_end = min(vocab_start + VOCAB_TILE, weight.shape[0])
        weight_chunk = weight[vocab_start:vocab_end].to(hidden_chunk.dtype)
        raw = _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end)
        if can_use_triton_head_logprobs(raw, targets_chunk):
            max_old, sum_exp, sum_exp_z, target_logit = _triton_forward_tile(
                raw,
                bias,
                targets_chunk,
                vocab_start,
                max_old,
                sum_exp,
                sum_exp_z,
                target_logit,
                inv_t,
                logit_scale,
                softcap,
            )
            continue
        forward_tile, _ = _tile_functions(raw)
        max_old, sum_exp, sum_exp_z, target_logit = forward_tile(
            raw,
            bias,
            targets_chunk,
            vocab_start,
            max_old,
            sum_exp,
            sum_exp_z,
            target_logit,
            inv_t,
            logit_scale,
            softcap,
        )

    log_z = max_old + torch.log(sum_exp)
    return target_logit, log_z, log_z - sum_exp_z / sum_exp if compute_entropy else None


@torch.no_grad()
def _logprobs_forward(
    hidden, weight, targets, bias, temperature, logit_scale, softcap, compute_entropy, low_rank
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows = hidden.shape[0]
    inv_t = 1.0 / temperature
    bias = _tile_bias(bias)
    logprobs = torch.empty(targets.shape, device=hidden.device, dtype=torch.float32)
    log_z = torch.empty((n_rows,), device=hidden.device, dtype=torch.float32)
    entropy = torch.zeros((n_rows,), device=hidden.device, dtype=torch.float32)

    for seq_start in range(0, n_rows, SEQ_TILE):
        seq_end = min(seq_start + SEQ_TILE, n_rows)
        target_logit, log_z_chunk, entropy_chunk = _online_softmax_tile(
            hidden[seq_start:seq_end],
            weight,
            _rows(targets, seq_start, seq_end),
            bias,
            inv_t,
            logit_scale,
            softcap,
            compute_entropy,
            low_rank,
            _low_rank_factors(low_rank, seq_start, seq_end),
        )
        log_z[seq_start:seq_end] = log_z_chunk
        logprobs[seq_start:seq_end] = target_logit - (log_z_chunk if targets.dim() == 1 else log_z_chunk.unsqueeze(-1))
        if compute_entropy:
            entropy[seq_start:seq_end] = entropy_chunk
    if targets.dim() == 2:
        logprobs = logprobs.masked_fill(targets < 0, float("-inf"))
    return logprobs, log_z, entropy


def _logprobs_backward(
    hidden, weight, targets, bias, log_z, grad_logprobs, temperature, logit_scale, softcap, needs_grad, low_rank
):
    """``(grad_hidden, grad_weight, grad_bias, per delta (grad_inputs, grad_down, grad_up))``, ``None`` where
    ``needs_grad`` is false, so a frozen head builds no ``[V, H]`` buffer and runs no weight-gradient GEMM. Each logits
    tile is recomputed from the saved ``log_z`` instead of a stored ``[T, V]`` plane."""
    inv_t = 1.0 / temperature
    bias = _tile_bias(bias)
    n_rows, _ = hidden.shape
    vocab_size = weight.shape[0]
    grad_dtype = gemm_dtype(hidden)
    needs_hidden, needs_weight, needs_bias, needs_low_rank = needs_grad

    grad_hidden = torch.zeros(hidden.shape, device=hidden.device, dtype=torch.float32) if needs_hidden else None
    grad_weight = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32) if needs_weight else None
    grad_bias = (
        torch.zeros((vocab_size,), device=weight.device, dtype=torch.float32)
        if bias is not None and needs_bias
        else None
    )
    grad_low_rank = [
        tuple(
            torch.zeros(t.shape, device=t.device, dtype=torch.float32) if needs else None
            for t, needs in zip((delta.inputs, delta.down, delta.up), flags, strict=True)
        )
        for delta, flags in zip(low_rank, needs_low_rank, strict=True)
    ]
    grad_logprobs = grad_logprobs.to(torch.float32)

    for seq_start in range(0, n_rows, SEQ_TILE):
        seq_end = min(seq_start + SEQ_TILE, n_rows)
        n_chunk = seq_end - seq_start
        hidden_chunk = hidden[seq_start:seq_end]
        targets_chunk, log_z_chunk, grad_chunk = (
            _rows(t, seq_start, seq_end) for t in (targets, log_z, grad_logprobs)
        )
        factors = _low_rank_factors(low_rank, seq_start, seq_end)
        # A delta whose input and A are both frozen needs no gradient through its factor.
        grad_factors = [
            torch.zeros_like(factor) if grad_inputs is not None or grad_down is not None else None
            for factor, (grad_inputs, grad_down, _) in zip(factors, grad_low_rank, strict=True)
        ]
        # Reuse a single grad_logits tile buffer across vocab tiles on the fused Triton path.
        grad_logits_buf: torch.Tensor | None = None
        grad_chunk_masked: torch.Tensor | None = None
        grad_sum_chunk: torch.Tensor | None = None

        for vocab_start in range(0, vocab_size, VOCAB_TILE):
            vocab_end = min(vocab_start + VOCAB_TILE, vocab_size)
            width = vocab_end - vocab_start
            weight_chunk = weight[vocab_start:vocab_end].to(hidden_chunk.dtype)
            raw = _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end)
            if can_use_triton_head_logprobs(raw, targets_chunk):
                if grad_logits_buf is None:
                    grad_logits_buf = torch.empty(
                        (n_chunk, min(vocab_size, VOCAB_TILE)), device=hidden.device, dtype=grad_dtype
                    )
                if targets_chunk.dim() == 2 and grad_sum_chunk is None:
                    grad_chunk_masked = torch.where(targets_chunk >= 0, grad_chunk, 0.0).contiguous()
                    grad_sum_chunk = grad_chunk_masked.sum(dim=-1).contiguous()
                grad_logits = grad_logits_buf[:, :width]
                grad_bias_slice = grad_bias[vocab_start:vocab_end] if grad_bias is not None else None
                _triton_backward_tile(
                    raw,
                    bias,
                    targets_chunk,
                    vocab_start,
                    log_z_chunk,
                    grad_chunk_masked if grad_chunk_masked is not None else grad_chunk,
                    grad_sum_chunk,
                    inv_t,
                    logit_scale,
                    softcap,
                    grad_logits,
                    grad_bias_slice,
                )
            else:
                _, backward_tile = _tile_functions(raw)
                grad_logits, grad_bias_tile = backward_tile(
                    raw,
                    bias,
                    targets_chunk,
                    vocab_start,
                    log_z_chunk,
                    grad_chunk,
                    inv_t,
                    logit_scale,
                    softcap,
                    grad_dtype,
                )
                if grad_bias is not None:
                    grad_bias[vocab_start:vocab_end].add_(grad_bias_tile)
            if grad_hidden is not None:
                mm_fp32(grad_logits, weight_chunk, out=grad_hidden[seq_start:seq_end])
            if grad_weight is not None:
                mm_fp32(grad_logits.t(), hidden_chunk, out=grad_weight[vocab_start:vocab_end])
            for delta, factor, grad_factor, (_, _, grad_up) in zip(
                low_rank, factors, grad_factors, grad_low_rank, strict=True
            ):
                if grad_factor is not None:
                    mm_fp32(grad_logits, delta.up[vocab_start:vocab_end].to(grad_logits.dtype), out=grad_factor)
                if grad_up is not None:
                    mm_fp32(grad_logits.t(), factor.to(grad_logits.dtype), out=grad_up[vocab_start:vocab_end])
        for delta, grad_factor, (grad_inputs, grad_down, _) in zip(low_rank, grad_factors, grad_low_rank, strict=True):
            if grad_factor is None:
                continue
            # The factor is ``scaling · x @ A.T``, so the gradient reaching ``x`` and ``A`` takes the scaling.
            grad_factor = grad_factor * delta.scaling
            inputs_chunk = delta.inputs[seq_start:seq_end]
            if grad_inputs is not None:
                mm_fp32(grad_factor, delta.down, out=grad_inputs[seq_start:seq_end])
            if grad_down is not None:
                mm_fp32(grad_factor.t(), inputs_chunk, out=grad_down)

    return grad_hidden, grad_weight, grad_bias, grad_low_rank


class _HeadLogprobFunction(torch.autograd.Function):
    """Only the log-probs carry gradient; the entropy is a detached diagnostic. Each low-rank delta rides as its
    ``scaling`` in ``scalings`` and its three tensors, in order, in ``low_rank_tensors``."""

    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        targets,
        bias,
        temperature,
        logit_scale,
        softcap,
        compute_entropy,
        scalings,
        *low_rank_tensors,
    ):
        low_rank = _low_rank_deltas(scalings, low_rank_tensors)
        with _autocast_off(hidden.device):
            logprobs, log_z, entropy = _logprobs_forward(
                hidden, weight, targets, bias, temperature, logit_scale, softcap, compute_entropy, low_rank
            )
        if bias is None:
            bias = hidden.new_empty((0,))
        ctx.save_for_backward(hidden, weight, targets, bias, log_z, *low_rank_tensors)
        ctx.has_bias = bias.numel() > 0
        ctx.temperature = temperature
        ctx.logit_scale = logit_scale
        ctx.softcap = softcap
        ctx.scalings = scalings
        ctx.mark_non_differentiable(entropy)
        return logprobs, entropy

    @staticmethod
    def backward(ctx, grad_logprobs, _grad_entropy):
        hidden, weight, targets, bias, log_z, *low_rank_tensors = ctx.saved_tensors
        bias = bias if ctx.has_bias else None
        needs_hidden, needs_weight, _, needs_bias = ctx.needs_input_grad[:4]
        needs_low_rank = ctx.needs_input_grad[9:]
        with _autocast_off(hidden.device):
            grad_hidden, grad_weight, grad_bias, grad_low_rank = _logprobs_backward(
                hidden,
                weight,
                targets,
                bias,
                log_z,
                grad_logprobs,
                ctx.temperature,
                ctx.logit_scale,
                ctx.softcap,
                (
                    needs_hidden,
                    needs_weight,
                    needs_bias,
                    [needs_low_rank[i : i + 3] for i in range(0, len(needs_low_rank), 3)],
                ),
                _low_rank_deltas(ctx.scalings, low_rank_tensors),
            )
        grad_low_rank_tensors = [
            None if grad is None else grad.to(tensor.dtype)
            for grad, tensor in zip((grad for grads in grad_low_rank for grad in grads), low_rank_tensors, strict=True)
        ]
        return (
            None if grad_hidden is None else grad_hidden.to(hidden.dtype),
            None if grad_weight is None else grad_weight.to(weight.dtype),
            None,
            None if grad_bias is None else grad_bias.to(bias.dtype),
            None,
            None,
            None,
            None,
            None,
            *grad_low_rank_tensors,
        )


def _validate_low_rank(hidden: torch.Tensor, weight: torch.Tensor, low_rank: Sequence[LowRankDelta]) -> None:
    """Raises on a delta whose shapes do not match the head: the sweep slices ``inputs`` by row and ``up`` by vocab
    tile, so extra rows would otherwise be dropped without a word."""
    for index, delta in enumerate(low_rank):
        rank = delta.down.shape[0]
        expected = {
            "inputs": (tuple(delta.inputs.shape), tuple(hidden.shape)),
            "down": (tuple(delta.down.shape), (rank, hidden.shape[-1])),
            "up": (tuple(delta.up.shape), (weight.shape[0], rank)),
        }
        wrong = {name: shapes for name, shapes in expected.items() if shapes[0] != shapes[1]}
        if wrong:
            detail = ", ".join(f"{name} {got}, expected {want}" for name, (got, want) in wrong.items())
            raise ValueError(
                f"low_rank[{index}] does not match the head (hidden {tuple(hidden.shape)}, weight "
                f"{tuple(weight.shape)}): {detail}. Pass each adapter's input shaped like hidden, lora_A as [r, H] and "
                f"lora_B as [V, r], cut to the same vocabulary as weight."
            )


def chunked_head_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    temperature: float,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    compute_entropy: bool = False,
    low_rank: Sequence[LowRankDelta] = (),
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(logps, entropy)`` of ``targets`` under ``softcap(logit_scale · (hidden @ weight.T + Σ delta + bias)) /
    temperature``, each ``low_rank`` delta's ``inputs`` shaped like ``hidden``. ``hidden`` ``(..., H)`` and ``weight``
    ``(V, H)``. ``targets`` is ``(...)``, one per position, or ``(..., m)`` (``hidden``'s leading shape plus ``m``),
    ``m`` per position sharing its one ``log Z``: column 0 the sampled token, the rest candidate ids; an id below 0 is
    masked, its log-prob ``-inf`` and its gradient zero. ``logps`` is shaped like ``targets``, ``entropy`` like one
    target per position. The ``(..., m)`` form compiles a pair of tile graphs of its own, so a run's first call in each
    form is its warm-up. Raises ``ValueError`` on a ``low_rank`` delta whose shapes do not match the head."""
    _validate_low_rank(hidden, weight, low_rank)
    multi = targets.dim() > 1 and targets.shape[:-1] == hidden.shape[:-1]
    flat_targets = targets.reshape(-1, targets.shape[-1]) if multi else targets.reshape(-1)
    low_rank_tensors = [
        tensor
        for delta in low_rank
        for tensor in (delta.inputs.reshape(-1, delta.inputs.shape[-1]), delta.down, delta.up)
    ]
    logps, entropy = _HeadLogprobFunction.apply(
        hidden.reshape(-1, hidden.shape[-1]),
        weight,
        flat_targets,
        bias,
        temperature,
        logit_scale,
        softcap,
        compute_entropy,
        tuple(delta.scaling for delta in low_rank),
        *low_rank_tensors,
    )
    entropy_shape = targets.shape[:-1] if multi else targets.shape
    return logps.reshape(targets.shape), entropy.reshape(entropy_shape) if compute_entropy else None
