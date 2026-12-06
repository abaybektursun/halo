#!/usr/bin/env python
"""Fast inference-only decode kernels for Inkling-2-Mini (eliminating transformers batched_mm HBM weight copies)."""

from __future__ import annotations

import contextlib
import logging
import math
from functools import wraps
from typing import Any

import torch
import torch.nn.functional as F
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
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
# Empirical H200 SM90 crossover: triton_gather wins T<=8 (0.080 vs 0.319 ms), F.grouped_mm wins T>8 (0.745 vs 1.145 ms @32).
_TRITON_MAX_DECODE_TOKENS = 8
_GROUPED_MM_SUPPORT_CACHE: dict[str, tuple[bool, str]] = {}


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
                    wg = tl.load(gate_base + k_offs[None, :] * stride_wk, mask=n_mask[:, None], other=0.0).to(tl.float32)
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
        dynamic_weights = self.weight_proj(dynamic_input).float().view(
            batch_size, 1, self.num_heads, 1, self.conv_kernel_size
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
