#!/usr/bin/env python
"""Fast inference-only decode kernels for Inkling-2-Mini (eliminating transformers batched_mm HBM weight copies)."""

from __future__ import annotations

import contextlib
import logging
import math
from collections.abc import Sequence
from functools import wraps
from typing import Any

import torch
import torch.nn.functional as F
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers import CompileConfig, LogitsProcessor
from transformers.integrations.moe import (
    ALL_EXPERTS_FUNCTIONS,
    batched_mm_experts_forward,
    grouped_mm_experts_forward,
)

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    tanh = None  # type: ignore[assignment]
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

FAST_DECODE_MODES = ("triton_gather_mm", "grouped_mm", "batched_mm")
COMPILE_DECODE_MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
# Empirical H200 SM90 crossover: triton_gather wins T<=8 (0.080 vs 0.319 ms), F.grouped_mm wins T>8 (0.745 vs 1.145 ms @32).
_TRITON_MAX_DECODE_TOKENS = 8
_GROUPED_MM_SUPPORT_CACHE: dict[str, tuple[bool, str]] = {}


def validate_compile_decode_mode(mode: str | None) -> str | None:
    """Validate optional ``torch.compile`` decode mode (including ``reduce-overhead`` for Tandem v3)."""
    if mode is None:
        return None
    norm = str(mode).strip()
    if not norm:
        return None
    if norm not in COMPILE_DECODE_MODES:
        raise ValueError(f"Unsupported compile decode mode {mode!r}; expected one of {COMPILE_DECODE_MODES}")
    return norm


def build_compile_decode_config(mode: str | None, *, fullgraph: bool = False) -> CompileConfig | None:
    """Build a HuggingFace ``CompileConfig`` for compiled StaticCache decode (supports ``reduce-overhead``)."""
    valid_mode = validate_compile_decode_mode(mode)
    if valid_mode is None:
        return None
    return CompileConfig(mode=valid_mode, fullgraph=bool(fullgraph))


def check_grouped_mm_available(device: torch.device | str = "cuda") -> tuple[bool, str]:
    """Probe whether ``torch.nn.functional.grouped_mm`` executes cleanly on ``device`` (cached)."""
    dev_key = str(device)
    if dev_key in _GROUPED_MM_SUPPORT_CACHE:
        return _GROUPED_MM_SUPPORT_CACHE[dev_key]
    if not hasattr(F, "grouped_mm"):
        res = (False, "torch.nn.functional.grouped_mm attribute missing")
        _GROUPED_MM_SUPPORT_CACHE[dev_key] = res
        return res
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        res = (False, "CUDA unavailable")
        _GROUPED_MM_SUPPORT_CACHE[dev_key] = res
        return res
    try:
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        a = torch.zeros((16, 32), device=dev, dtype=dtype)
        b = torch.zeros((2, 32, 32), device=dev, dtype=dtype)
        offs = torch.tensor([8, 16], device=dev, dtype=torch.int32)
        with torch.inference_mode():
            out = F.grouped_mm(a, b, offs=offs)
        ok = tuple(out.shape) == (16, 32)
        res = (ok, "ok" if ok else f"unexpected shape {tuple(out.shape)}")
    except Exception as exc:
        res = (False, f"{type(exc).__name__}: {exc}")
    _GROUPED_MM_SUPPORT_CACHE[dev_key] = res
    return res


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["num_slots", "stride_xt", "stride_os", "stride_we", "stride_wn"])
    def _gather_gate_up_swiglu_kernel(
        x_ptr,
        expert_ids_ptr,
        w_ptr,
        out_ptr,
        num_slots,
        stride_xt,
        stride_xk,
        stride_we,
        stride_wn,
        stride_wk,
        stride_os,
        stride_on,
        gate_softcap,
        up_softcap,
        K_TOP: tl.constexpr,
        H: tl.constexpr,
        M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
    ):
        slot = tl.program_id(0).to(tl.int64)
        if slot >= num_slots:
            return
        nb = tl.program_id(1)
        n_offs = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < M

        tok_id = slot // K_TOP
        e_id = tl.load(expert_ids_ptr + slot).to(tl.int64)

        x_base = x_ptr + tok_id * stride_xt
        gate_base = w_ptr + e_id * stride_we + n_offs[:, None] * stride_wn
        up_base = gate_base + M * stride_wn

        acc_g = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)

        for k0 in range(0, H, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            if EVEN_K:
                x_tile = tl.load(x_base + k_offs * stride_xk).to(tl.float32)
                if EVEN_N:
                    wg = tl.load(gate_base + k_offs[None, :] * stride_wk).to(tl.float32)
                    wu = tl.load(up_base + k_offs[None, :] * stride_wk).to(tl.float32)
                else:
                    wg = tl.load(gate_base + k_offs[None, :] * stride_wk, mask=n_mask[:, None], other=0.0).to(
                        tl.float32
                    )
                    wu = tl.load(up_base + k_offs[None, :] * stride_wk, mask=n_mask[:, None], other=0.0).to(tl.float32)
            else:
                k_mask = k_offs < H
                nk_mask = n_mask[:, None] & k_mask[None, :]
                x_tile = tl.load(x_base + k_offs * stride_xk, mask=k_mask, other=0.0).to(tl.float32)
                wg = tl.load(gate_base + k_offs[None, :] * stride_wk, mask=nk_mask, other=0.0).to(tl.float32)
                wu = tl.load(up_base + k_offs[None, :] * stride_wk, mask=nk_mask, other=0.0).to(tl.float32)
            acc_g += wg * x_tile[None, :]
            acc_u += wu * x_tile[None, :]

        gate = tl.sum(acc_g, axis=1)
        up = tl.sum(acc_u, axis=1)

        gate_cap = tanh(gate / gate_softcap) * gate_softcap
        up_cap = tanh(up / up_softcap) * up_softcap
        act = gate_cap * tl.sigmoid(gate) * up_cap

        out_ptrs = out_ptr + slot * stride_os + n_offs * stride_on
        if EVEN_N:
            tl.store(out_ptrs, act.to(out_ptr.dtype.element_ty))
        else:
            tl.store(out_ptrs, act.to(out_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit(do_not_specialize=["num_slots", "stride_is", "stride_os", "stride_we", "stride_wn"])
    def _gather_down_weighted_kernel(
        interm_ptr,
        expert_ids_ptr,
        weights_ptr,
        w_ptr,
        out_ptr,
        num_slots,
        stride_is,
        stride_ik,
        stride_we,
        stride_wn,
        stride_wk,
        stride_os,
        stride_on,
        H: tl.constexpr,
        M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
    ):
        slot = tl.program_id(0).to(tl.int64)
        if slot >= num_slots:
            return
        nb = tl.program_id(1)
        n_offs = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < H

        e_id = tl.load(expert_ids_ptr + slot).to(tl.int64)
        scale = tl.load(weights_ptr + slot).to(tl.float32)

        i_base = interm_ptr + slot * stride_is
        w_base = w_ptr + e_id * stride_we + n_offs[:, None] * stride_wn

        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        for k0 in range(0, M, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            if EVEN_K:
                x_tile = tl.load(i_base + k_offs * stride_ik).to(tl.float32)
                if EVEN_N:
                    wd = tl.load(w_base + k_offs[None, :] * stride_wk).to(tl.float32)
                else:
                    wd = tl.load(w_base + k_offs[None, :] * stride_wk, mask=n_mask[:, None], other=0.0).to(tl.float32)
            else:
                k_mask = k_offs < M
                nk_mask = n_mask[:, None] & k_mask[None, :]
                x_tile = tl.load(i_base + k_offs * stride_ik, mask=k_mask, other=0.0).to(tl.float32)
                wd = tl.load(w_base + k_offs[None, :] * stride_wk, mask=nk_mask, other=0.0).to(tl.float32)
            acc += wd * x_tile[None, :]

        y = tl.sum(acc, axis=1) * scale
        out_ptrs = out_ptr + slot * stride_os + n_offs * stride_on
        if EVEN_N:
            tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty))
        else:
            tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty), mask=n_mask)
else:  # pragma: no cover
    _gather_gate_up_swiglu_kernel = None
    _gather_down_weighted_kernel = None


def triton_gather_experts_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Zero-copy Triton Indexed Gather-GEMM + fused SoftcappedSwiGLU for decode; grouped_mm fallback for large T."""
    num_tokens, hidden_dim = hidden_states.shape
    is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
    if (
        not _HAS_TRITON
        or is_compiling
        or torch.is_grad_enabled()
        or not hidden_states.is_cuda
        or num_tokens == 0
        or num_tokens > _TRITON_MAX_DECODE_TOKENS
        or getattr(self, "_is_expert_parallel", False)
        or getattr(self, "has_bias", False)
        or getattr(self, "has_post_expert_norm", False)
        or not getattr(self, "has_gate", True)
        or getattr(self, "is_transposed", False)
        or not hasattr(self.act_fn, "gate_softcap")
        or not hasattr(self.act_fn, "up_softcap")
    ):
        if hidden_states.is_cuda:
            gmm_ok = _GROUPED_MM_SUPPORT_CACHE.get(str(hidden_states.device), (True, "assumed"))[0]
            if gmm_ok:
                return grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
        return batched_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)

    if hidden_states.stride(-1) != 1:
        hidden_states = hidden_states.contiguous()
    w_gu = self.gate_up_proj
    w_dn = self.down_proj
    intermediate_dim = int(self.intermediate_dim)
    num_top_k = int(top_k_index.size(-1))
    num_slots = num_tokens * num_top_k

    expert_ids = top_k_index.reshape(-1).contiguous()
    sample_weights = top_k_weights.reshape(-1).contiguous()

    gate_cap = float(self.act_fn.gate_softcap.softcap)
    up_cap = float(self.act_fn.up_softcap.softcap)

    interm = torch.empty((num_slots, intermediate_dim), device=hidden_states.device, dtype=hidden_states.dtype)
    block_n = 16
    block_k_up = 256 if hidden_dim >= 256 else 64
    _gather_gate_up_swiglu_kernel[(num_slots, triton.cdiv(intermediate_dim, block_n))](
        hidden_states,
        expert_ids,
        w_gu,
        interm,
        num_slots,
        hidden_states.stride(0),
        hidden_states.stride(1),
        w_gu.stride(0),
        w_gu.stride(1),
        w_gu.stride(2),
        interm.stride(0),
        interm.stride(1),
        gate_cap,
        up_cap,
        K_TOP=num_top_k,
        H=hidden_dim,
        M=intermediate_dim,
        BLOCK_N=block_n,
        BLOCK_K=block_k_up,
        EVEN_K=(hidden_dim % block_k_up == 0),
        EVEN_N=(intermediate_dim % block_n == 0),
        num_warps=4,
    )

    weighted_out = torch.empty((num_slots, hidden_dim), device=hidden_states.device, dtype=torch.float32)
    block_k_dn = 128 if intermediate_dim >= 128 else 64
    _gather_down_weighted_kernel[(num_slots, triton.cdiv(hidden_dim, block_n))](
        interm,
        expert_ids,
        sample_weights,
        w_dn,
        weighted_out,
        num_slots,
        interm.stride(0),
        interm.stride(1),
        w_dn.stride(0),
        w_dn.stride(1),
        w_dn.stride(2),
        weighted_out.stride(0),
        weighted_out.stride(1),
        H=hidden_dim,
        M=intermediate_dim,
        BLOCK_N=block_n,
        BLOCK_K=block_k_dn,
        EVEN_K=(intermediate_dim % block_k_dn == 0),
        EVEN_N=(hidden_dim % block_n == 0),
        num_warps=4,
    )

    return weighted_out.view(num_tokens, num_top_k, hidden_dim).sum(dim=1).to(hidden_states.dtype)


def register_triton_gather_experts() -> None:
    """Register ``triton_gather_mm`` in transformers' global ExpertsInterface if missing."""
    if "triton_gather_mm" not in ALL_EXPERTS_FUNCTIONS._global_mapping:
        ALL_EXPERTS_FUNCTIONS._global_mapping["triton_gather_mm"] = triton_gather_experts_forward
    if "triton_gather_mm" not in ALL_EXPERTS_FUNCTIONS:
        ALL_EXPERTS_FUNCTIONS["triton_gather_mm"] = triton_gather_experts_forward


def _patch_dynamic_short_conv_decode() -> None:
    """Avoid unfold/pad overhead in Inkling2LoopDynamicShortConvolution when decoding a single cached step."""
    cls = inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution
    if getattr(cls.forward, "_fast_decode_patched", False):
        return
    orig_forward = cls.forward

    @wraps(orig_forward)
    def fast_forward(
        self,
        hidden_states: torch.Tensor,
        dynamic_input: torch.Tensor,
        cache: Any = None,
        conv_mask: torch.Tensor | None = None,
        cache_offset: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        if seq_len != 1 or cache is None or kwargs.get("seq_idx") is not None:
            return orig_forward(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        dynamic_weights = (
            self.weight_proj(dynamic_input).float().view(batch_size, 1, self.num_heads, 1, self.conv_kernel_size)
        )
        weights = self.static_weight.float().T.view(self.num_heads, -1, self.conv_kernel_size) + dynamic_weights
        hs_f32 = hidden_states.float()
        masked_f32 = hs_f32 * conv_mask[:, :, None].float() if conv_mask is not None else hs_f32
        context = cache.update_conv_state(
            masked_f32.transpose(1, 2),
            self.layer_idx + cache_offset,
            state_idx=self.conv_idx,
            conv_kernel_size=self.conv_kernel_size,
        )
        # context holds oldest->newest tokens (typically conv_kernel_size + 1 during decode); slice last K and reverse.
        tail = context[..., -self.conv_kernel_size :]
        if tail.shape[-1] < self.conv_kernel_size:
            tail = F.pad(tail, (self.conv_kernel_size - tail.shape[-1], 0))
        windows = tail.flip(-1).unsqueeze(1).reshape(batch_size, 1, self.num_heads, -1, self.conv_kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, 1, hidden_size)
        return ((out + hs_f32) / math.sqrt(2 * self.conv_kernel_size + 1)).to(input_dtype)

    fast_forward._fast_decode_patched = True  # type: ignore[attr-defined]
    cls.forward = fast_forward


def enable_fast_inkling2_decode(model: Any, *, mode: str = "triton_gather_mm") -> str:
    """Configure an Inkling-2-Mini model for fast inference decode without breaking LoRA training gradients."""
    if mode not in FAST_DECODE_MODES:
        raise ValueError(f"Unsupported fast decode mode {mode!r}; expected one of {FAST_DECODE_MODES}")

    effective_mode = mode
    try:
        dev = next(model.parameters()).device
    except StopIteration:
        dev = torch.device("cpu")
    if dev.type == "cuda":
        gmm_ok, gmm_reason = check_grouped_mm_available(dev)
        if not gmm_ok and effective_mode == "grouped_mm":
            logger.warning(
                "F.grouped_mm unavailable on %s (%s); falling back from grouped_mm to batched_mm",
                dev,
                gmm_reason,
            )
            effective_mode = "batched_mm"

    if effective_mode in ("triton_gather_mm", "grouped_mm"):
        if effective_mode == "triton_gather_mm":
            register_triton_gather_experts()
        _patch_dynamic_short_conv_decode()
        if hasattr(model, "set_experts_implementation"):
            model.set_experts_implementation(effective_mode)
        # Prevent HF generate() from silently overriding grouped_mm/triton_gather_mm back to batched_mm.
        if not getattr(model, "_preserve_fast_experts", False):

            @contextlib.contextmanager
            def _noop_optimize_decode():
                yield

            model._optimize_model_for_decode = _noop_optimize_decode
            model._preserve_fast_experts = True
    else:
        if hasattr(model, "set_experts_implementation"):
            model.set_experts_implementation("batched_mm" if dev.type == "cuda" else "grouped_mm")
    logger.info("Configured Inkling-2-Mini decode mode: %s", effective_mode)
    return effective_mode


def _resolve_looped_text_backbone(model: Any) -> Any | None:
    """Locate the inner text backbone carrying ``layers`` and ``loop_num_passes``."""
    candidates: list[Any] = [model]
    seen: set[int] = set()
    while candidates:
        cur = candidates.pop(0)
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        cfg = getattr(cur, "config", None)
        if (
            cfg is not None
            and hasattr(cur, "layers")
            and getattr(cfg, "loop_num_passes", 1)
            and int(getattr(cfg, "loop_num_passes", 1) or 1) > 1
            and getattr(cfg, "loop_layer_index_start", None) is not None
            and getattr(cfg, "loop_layer_index_end", None) is not None
        ):
            return cur
        for attr in ("base_model", "model", "language_model", "module"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and id(nxt) not in seen:
                candidates.append(nxt)
    return None


def disable_loop_cd_hidden(model: Any) -> bool:
    """Restore original ``layers[loop_end - 1].forward`` if LoopCD-Hidden was installed."""
    backbone = _resolve_looped_text_backbone(model)
    if backbone is None:
        return False
    loop_end = int(backbone.config.loop_layer_index_end)
    if loop_end <= 0 or loop_end > len(backbone.layers):
        return False
    exit_layer = backbone.layers[loop_end - 1]
    orig = getattr(exit_layer, "_loop_cd_orig_forward", None)
    if orig is None:
        return False
    slot = getattr(exit_layer, "_loop_cd_pass0_slot", None)
    if isinstance(slot, list) and slot:
        slot[0] = None
    exit_layer.forward = orig
    delattr(exit_layer, "_loop_cd_orig_forward")
    if hasattr(exit_layer, "_loop_cd_alpha"):
        delattr(exit_layer, "_loop_cd_alpha")
    if hasattr(exit_layer, "_loop_cd_pass0_slot"):
        delattr(exit_layer, "_loop_cd_pass0_slot")
    return True


def enable_loop_cd_hidden(model: Any, *, alpha: float = 0.0) -> bool:
    """Enable zero-extra-FLOP inference-only LoopCD-Hidden at the looped-core exit.

    At the exit of ``layers[loop_end - 1]``, captures Pass-0 hidden state ``h_pass0``
    (``cache_offset == 0``) and extrapolates the final loop pass before the post-loop coda:
    ``h_cd = h_final + alpha * (h_final - h_pass0)``.

    When ``alpha == 0.0``, disables any prior wrapper and leaves the model bit-exact.
    """
    alpha_val = float(alpha)
    if alpha_val == 0.0:
        disable_loop_cd_hidden(model)
        return False
    if not math.isfinite(alpha_val):
        raise ValueError(f"loop_cd_alpha must be finite, got {alpha!r}")

    backbone = _resolve_looped_text_backbone(model)
    if backbone is None:
        logger.warning("enable_loop_cd_hidden(alpha=%.3f) skipped: no looped backbone found.", alpha_val)
        return False

    cfg = backbone.config
    loop_start = int(cfg.loop_layer_index_start)
    loop_end = int(cfg.loop_layer_index_end)
    loop_passes = int(cfg.loop_num_passes)
    num_hidden_layers = int(getattr(cfg, "num_hidden_layers", len(backbone.layers)))
    if loop_passes <= 1 or not (0 <= loop_start < loop_end <= len(backbone.layers)):
        return False

    num_loop_layers = loop_end - loop_start
    final_cache_offset = num_hidden_layers + (loop_passes - 2) * num_loop_layers - loop_start

    # Restore first so repeated calls with a new alpha never stack wrappers.
    disable_loop_cd_hidden(model)
    exit_layer = backbone.layers[loop_end - 1]
    orig_forward = exit_layer.forward
    pass0_slot: list[torch.Tensor | None] = [None]

    @wraps(orig_forward)
    def _loop_cd_exit_forward(*args: Any, **kwargs: Any) -> Any:
        cache_offset = int(kwargs.get("cache_offset", 0) or 0)
        if cache_offset == final_cache_offset:
            try:
                out = orig_forward(*args, **kwargs)
                is_tuple = isinstance(out, tuple)
                hidden = out[0] if is_tuple else out
                h0 = pass0_slot[0]
                if isinstance(hidden, torch.Tensor) and h0 is not None and h0.shape == hidden.shape:
                    extrap = (hidden.float() + alpha_val * (hidden.float() - h0.float())).to(hidden.dtype)
                    return (extrap, *out[1:]) if is_tuple else extrap
                return out
            finally:
                pass0_slot[0] = None

        out = orig_forward(*args, **kwargs)
        is_tuple = isinstance(out, tuple)
        hidden = out[0] if is_tuple else out
        if cache_offset == 0 and isinstance(hidden, torch.Tensor):
            pass0_slot[0] = hidden
        return out

    exit_layer._loop_cd_orig_forward = orig_forward
    exit_layer._loop_cd_alpha = alpha_val
    exit_layer._loop_cd_pass0_slot = pass0_slot
    exit_layer.forward = _loop_cd_exit_forward
    logger.info(
        "Enabled LoopCD-Hidden on looped exit layer %d (passes=%d, final_cache_offset=%d, alpha=%.3f)",
        loop_end - 1,
        loop_passes,
        final_cache_offset,
        alpha_val,
    )
    return True


def _resolve_single_special_token_id(tokenizer: Any, tok_str: str) -> int | None:
    """Resolve a single special token string to its integer ID if present as a single token."""
    if tokenizer is None:
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    added_enc = getattr(tokenizer, "added_tokens_encoder", None)
    if isinstance(added_enc, dict) and tok_str in added_enc:
        with contextlib.suppress(Exception):
            tid = int(added_enc[tok_str])
            if tid >= 0 and tid != unk_id:
                return tid
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        with contextlib.suppress(Exception):
            raw_id = conv(tok_str)
            if isinstance(raw_id, int) and raw_id >= 0 and raw_id != unk_id:
                return int(raw_id)
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        with contextlib.suppress(Exception):
            ids = encode_fn(tok_str, add_special_tokens=False)
            if isinstance(ids, (list, tuple)) and len(ids) == 1:
                cand = int(ids[0])
                if cand >= 0 and cand != unk_id:
                    return cand
    return None


def resolve_fence_and_eos_token_ids(
    tokenizer: Any,
    *,
    eos_token_id: int | Sequence[int] | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...], int | None]:
    """Resolve markdown triple-backtick fence IDs, partial-backtick IDs, EOS/end-message IDs, and content_text ID."""
    fence_ids: set[int] = set()
    single_bt_ids: set[int] = set()
    double_bt_ids: set[int] = set()
    eos_ids: set[int] = set()
    content_text_id: int | None = None

    if eos_token_id is not None:
        if isinstance(eos_token_id, int):
            if eos_token_id >= 0:
                eos_ids.add(int(eos_token_id))
        else:
            for eid in eos_token_id:
                if eid is not None and int(eid) >= 0:
                    eos_ids.add(int(eid))

    if tokenizer is not None:
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(tok_eos, int) and tok_eos >= 0:
            eos_ids.add(int(tok_eos))
        elif isinstance(tok_eos, (list, tuple, set)):
            for eid in tok_eos:
                if eid is not None and int(eid) >= 0:
                    eos_ids.add(int(eid))

        for special in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
            tid = _resolve_single_special_token_id(tokenizer, special)
            if tid is not None:
                eos_ids.add(tid)

        content_text_id = _resolve_single_special_token_id(tokenizer, "<|content_text|>")

        get_vocab = getattr(tokenizer, "get_vocab", None)
        decode_fn = getattr(tokenizer, "decode", None)
        if callable(get_vocab):
            with contextlib.suppress(Exception):
                vocab = get_vocab()
                if isinstance(vocab, dict):
                    for raw_tok, raw_tid in vocab.items():
                        if not isinstance(raw_tok, str) or "`" not in raw_tok:
                            continue
                        tid = int(raw_tid)
                        if tid < 0:
                            continue
                        piece = raw_tok
                        if callable(decode_fn):
                            with contextlib.suppress(Exception):
                                piece = str(decode_fn([tid], skip_special_tokens=False))
                        n_triple = piece.count("```")
                        if n_triple % 2 == 1:
                            fence_ids.add(tid)
                        elif n_triple == 0:
                            stripped = piece.lstrip(" \t\r\n")
                            if stripped == "`":
                                single_bt_ids.add(tid)
                            elif stripped == "``":
                                double_bt_ids.add(tid)

        if not fence_ids:
            encode_fn = getattr(tokenizer, "encode", None)
            if callable(encode_fn):
                for probe in ("```", " ```", "\n```"):
                    with contextlib.suppress(Exception):
                        ids = encode_fn(probe, add_special_tokens=False)
                        if isinstance(ids, (list, tuple)):
                            if len(ids) == 1 and int(ids[0]) >= 0:
                                fence_ids.add(int(ids[0]))
                            elif len(ids) == 3 and ids[0] == ids[1] == ids[2] and int(ids[0]) >= 0:
                                single_bt_ids.add(int(ids[0]))

    return (
        tuple(sorted(fence_ids)),
        tuple(sorted(single_bt_ids)),
        tuple(sorted(double_bt_ids)),
        tuple(sorted(eos_ids)),
        content_text_id,
    )


class UnclosedFenceEOSMaskProcessor(LogitsProcessor):
    """Zero-FLOPs logits processor masking EOS / ``<|end_message|>`` while inside an unclosed ```` ``` ```` code fence.

    Tracks markdown code-fence parity (``fence_depth % 2 == 1``) across generated tokens after ``prompt_len``
    using branchless device-side tensor ops (zero CUDA->CPU syncs, StaticCache & ``torch.compile`` safe).
    Resets fence parity if ``<|content_text|>`` is emitted so any unclosed fence inside thinking never bleeds
    into the final answer, and releases the mask within ``release_margin_tokens`` of ``max_new_tokens``.
    """

    def __init__(
        self,
        *,
        prompt_len: int,
        fence_token_ids: Sequence[int] | None = None,
        eos_token_ids: Sequence[int] | None = None,
        single_backtick_ids: Sequence[int] | None = None,
        double_backtick_ids: Sequence[int] | None = None,
        content_text_id: int | None = None,
        max_new_tokens: int | None = None,
        release_margin_tokens: int = 16,
        tokenizer: Any = None,
    ) -> None:
        self.prompt_len = max(0, int(prompt_len))
        self.max_new_tokens = int(max_new_tokens) if max_new_tokens is not None else None
        self.release_margin_tokens = max(0, int(release_margin_tokens))

        if tokenizer is not None and (fence_token_ids is None or eos_token_ids is None):
            r_fence, r_single, r_double, r_eos, r_ct = resolve_fence_and_eos_token_ids(
                tokenizer, eos_token_id=eos_token_ids
            )
            if fence_token_ids is None:
                fence_token_ids = r_fence
            if single_backtick_ids is None:
                single_backtick_ids = r_single
            if double_backtick_ids is None:
                double_backtick_ids = r_double
            if eos_token_ids is None:
                eos_token_ids = r_eos
            if content_text_id is None:
                content_text_id = r_ct

        self.fence_token_ids: tuple[int, ...] = tuple(sorted({int(t) for t in (fence_token_ids or ()) if int(t) >= 0}))
        self.single_backtick_ids: tuple[int, ...] = tuple(
            sorted({int(t) for t in (single_backtick_ids or ()) if int(t) >= 0})
        )
        self.double_backtick_ids: tuple[int, ...] = tuple(
            sorted({int(t) for t in (double_backtick_ids or ()) if int(t) >= 0})
        )
        self.eos_token_ids: tuple[int, ...] = tuple(sorted({int(t) for t in (eos_token_ids or ()) if int(t) >= 0}))
        self.content_text_id: int | None = int(content_text_id) if content_text_id is not None else None

        self.steps_called: int = 0
        self._in_fence: torch.Tensor | None = None
        self._bt_run: torch.Tensor | None = None
        self._last_gen_len: int = -1
        self._tensor_cache: dict[tuple[str, torch.device], torch.Tensor] = {}

    def _cached_id_tensor(self, key: str, ids: tuple[int, ...], device: torch.device) -> torch.Tensor:
        cache_key = (key, device)
        t = self._tensor_cache.get(cache_key)
        if t is None:
            t = torch.tensor(ids, dtype=torch.long, device=device)
            self._tensor_cache[cache_key] = t
        return t

    @property
    def in_fence(self) -> torch.Tensor | None:
        return self._in_fence

    def select_rows(self, keep_indices: torch.Tensor) -> None:
        """Compact internal per-row fence state after mid-decode finished-row pruning."""
        if self._in_fence is not None:
            self._in_fence = self._in_fence.index_select(0, keep_indices.to(self._in_fence.device))
        if self._bt_run is not None:
            self._bt_run = self._bt_run.index_select(0, keep_indices.to(self._bt_run.device))

    def _advance_token(self, tok: torch.Tensor) -> None:
        assert self._in_fence is not None and self._bt_run is not None
        device = tok.device

        if self.content_text_id is not None:
            is_ct = tok == self.content_text_id
            self._in_fence = torch.where(is_ct, torch.zeros_like(self._in_fence), self._in_fence)
            self._bt_run = torch.where(is_ct, torch.zeros_like(self._bt_run), self._bt_run)

        is_fence = torch.zeros_like(self._in_fence)
        if self.fence_token_ids:
            f_ids = self._cached_id_tensor("fence", self.fence_token_ids, device)
            is_fence = (tok.unsqueeze(-1) == f_ids).any(dim=-1)
            self._in_fence = self._in_fence ^ is_fence

        if self.single_backtick_ids or self.double_backtick_ids:
            add_bt = torch.zeros_like(self._bt_run)
            if self.single_backtick_ids:
                s_ids = self._cached_id_tensor("single_bt", self.single_backtick_ids, device)
                add_bt = add_bt + (tok.unsqueeze(-1) == s_ids).any(dim=-1).to(self._bt_run.dtype)
            if self.double_backtick_ids:
                d_ids = self._cached_id_tensor("double_bt", self.double_backtick_ids, device)
                add_bt = add_bt + 2 * (tok.unsqueeze(-1) == d_ids).any(dim=-1).to(self._bt_run.dtype)
            has_bt = (add_bt > 0) & (~is_fence)
            new_run = torch.where(has_bt, self._bt_run + add_bt, torch.zeros_like(self._bt_run))
            completed_triple = new_run >= 3
            self._in_fence = self._in_fence ^ completed_triple
            self._bt_run = torch.where(completed_triple, new_run - 3, new_run)
        elif self.fence_token_ids:
            self._bt_run = torch.zeros_like(self._bt_run)

    def _sync_state(self, input_ids: torch.LongTensor, device: torch.device) -> int:
        batch_size = int(input_ids.shape[0])
        gen_len = max(0, int(input_ids.shape[1]) - self.prompt_len)

        if (
            self._in_fence is not None
            and self._bt_run is not None
            and int(self._in_fence.shape[0]) == batch_size
            and self._in_fence.device == device
            and gen_len == self._last_gen_len + 1
            and gen_len > 0
        ):
            self._advance_token(input_ids[:, -1].to(device=device))
            self._last_gen_len = gen_len
            return gen_len

        self._in_fence = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self._bt_run = torch.zeros(batch_size, dtype=torch.int32, device=device)
        if gen_len > 0:
            generated = input_ids[:, self.prompt_len :].to(device=device)
            for col in range(gen_len):
                self._advance_token(generated[:, col])
        self._last_gen_len = gen_len
        return gen_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor:
        self.steps_called += 1
        if not self.eos_token_ids or (
            not self.fence_token_ids and not self.single_backtick_ids and not self.double_backtick_ids
        ):
            return scores

        device = scores.device
        gen_len = self._sync_state(input_ids, device)
        if self.max_new_tokens is not None and gen_len >= max(0, self.max_new_tokens - self.release_margin_tokens):
            return scores

        assert self._in_fence is not None
        eos_idx = self._cached_id_tensor("eos", self.eos_token_ids, device)
        vocab_size = int(scores.shape[-1])
        if self.eos_token_ids[-1] >= vocab_size:
            eos_idx = eos_idx[eos_idx < vocab_size]
            if eos_idx.numel() == 0:
                return scores

        masked = scores.index_fill(1, eos_idx, -math.inf)
        safe_mask = self._in_fence & torch.isfinite(masked).any(dim=-1)
        return torch.where(safe_mask.unsqueeze(1), masked, scores)


def build_unclosed_fence_eos_processor(
    *,
    prompt_len: int,
    mask_eos_in_unclosed_fence: bool = False,
    tokenizer: Any = None,
    eos_token_ids: Sequence[int] | None = None,
    fence_token_ids: Sequence[int] | None = None,
    content_text_id: int | None = None,
    max_new_tokens: int | None = None,
    release_margin_tokens: int = 16,
) -> UnclosedFenceEOSMaskProcessor | None:
    """Opt-in factory for ``UnclosedFenceEOSMaskProcessor`` (returns ``None`` when disabled)."""
    if not mask_eos_in_unclosed_fence:
        return None
    return UnclosedFenceEOSMaskProcessor(
        prompt_len=prompt_len,
        fence_token_ids=fence_token_ids,
        eos_token_ids=eos_token_ids,
        content_text_id=content_text_id,
        max_new_tokens=max_new_tokens,
        release_margin_tokens=release_margin_tokens,
        tokenizer=tokenizer,
    )
