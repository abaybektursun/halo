"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.masking_utils as masking_utils
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.block_attn_residual import fused_block_attention_residual
from halo.kernels.fused_glu import SoftcappedSwiGLUCombine, fused_glu_enabled
from halo.kernels.inkling2_topk_router import fused_sigmoid_topk_renormalize
from halo.kernels.message_gate import fused_dual_rmsnorm_cat, fused_message_gate_enabled, fused_tanh_gate_mix
from halo.kernels.short_conv import fused_short_conv_enabled, triton_short_conv
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.families.inkling2_selective_gc import selective_gc_text_model_forward
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: crossing taps, row restarts, and cached GPU segment indices.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
_SEQ_IDX_ATTR = "_inkling2_seq_idx"


def _is_sigmoid_score_fn(score_fn: object) -> bool:
    """True for ``torch.sigmoid``, ``F.sigmoid``, and ``ACT2FN["sigmoid"]`` (``nn.Sigmoid``)."""
    return score_fn is torch.sigmoid or score_fn is F.sigmoid or type(score_fn) is nn.Sigmoid


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    if _is_sigmoid_score_fn(self.score_fn) and logits.is_cuda:
        weights, indices = fused_sigmoid_topk_renormalize(
            logits,
            self.e_score_correction_bias,
            self.top_k,
            self.routed_scaling_factor,
            eps=_TOPK_WEIGHT_NORM_EPS,
        )
        return logits, weights, indices
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states: zero-stack Triton on CUDA, plain matmuls on CPU."""
    hidden_size = partial_block_states.shape[-1]
    queries = self.query.view(-1, hidden_size)
    if partial_block_states.is_cuda and not torch.compiler.is_compiling():
        eps = getattr(self.norm, "eps", getattr(self.norm, "variance_epsilon", 1e-6))
        norm_weight = getattr(self.norm, "weight", None)
        return fused_block_attention_residual(
            block_states, partial_block_states, queries, norm_weight=norm_weight, eps=eps
        ).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.float().T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _is_positive_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _softcapped_swiglu_forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused Triton softcapped SwiGLU on CUDA for non-EP expert paths; exact eager fp32 on CPU."""
    gate_cap = getattr(self.gate_softcap, "softcap", self.gate_softcap)
    up_cap = getattr(self.up_softcap, "softcap", self.up_softcap)
    if (
        gate.is_cuda
        and not torch.compiler.is_compiling()
        and fused_glu_enabled()
        and _is_positive_number(gate_cap)
        and _is_positive_number(up_cap)
    ):
        return SoftcappedSwiGLUCombine(gate_cap, up_cap)(gate, up)
    input_dtype = gate.dtype
    g, u = gate.float(), up.float()
    return (self.gate_softcap(g) * torch.sigmoid(g) * self.up_softcap(u)).to(input_dtype)


_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_CONCAT_GATE_CACHE_ATTR = "_halo_concat_gate_cache"
_SHORT_CONV_WLAG_CACHE_ATTR = "_halo_short_conv_w_lag_cache"


def _static_conv_w_lag(module: nn.Module, weight: torch.Tensor) -> torch.Tensor:
    """Lag-ordered ``[K, D]`` layout of ``conv1d.weight`` (``[D, 1, K]``), cached while frozen so LoRA avoids
    redundant per-call ``.flip(-1).t().contiguous()`` copies."""
    if torch.compiler.is_compiling():
        return weight.squeeze(1).flip(-1).t().contiguous()
    if weight.requires_grad:
        if hasattr(module, _SHORT_CONV_WLAG_CACHE_ATTR):
            delattr(module, _SHORT_CONV_WLAG_CACHE_ATTR)
        return weight.squeeze(1).flip(-1).t().contiguous()
    key = (weight._version, weight.data_ptr(), weight.dtype, weight.device, weight.shape)
    cached = getattr(module, _SHORT_CONV_WLAG_CACHE_ATTR, None)
    if cached is not None and cached[0] == key:
        return cached[1]
    w_lag = weight.squeeze(1).flip(-1).t().contiguous().detach()
    setattr(module, _SHORT_CONV_WLAG_CACHE_ATTR, (key, w_lag))
    return w_lag


def _unweighted_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused ATen RMSNorm for Inkling 2's weightless ``UnweightedRMSNorm`` (``v_norm`` in every attention layer)."""
    eps = getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6))
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, eps)


def _is_plain_unhooked_linear(module: nn.Module) -> bool:
    return (
        type(module) is nn.Linear
        and module.bias is None
        and not hasattr(module, "_fsdp_state")
        and not type(module).__name__.startswith("FSDP")
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not module._backward_hooks
        and not getattr(module, "_backward_pre_hooks", None)
        and type(module.weight.data) is torch.Tensor
    )


def _can_concat_gate_linears(fg: nn.Module, mg: nn.Module) -> bool:
    """True when ``fg`` and ``mg`` are plain unsharded, unhooked ``nn.Linear`` layers with identical weight dtype."""
    return (
        _is_plain_unhooked_linear(fg)
        and _is_plain_unhooked_linear(mg)
        and fg.weight.dtype == mg.weight.dtype
        and fg.weight.device == mg.weight.device
    )


def _linear_weight_dtype(linear: nn.Module, fallback: torch.dtype) -> torch.dtype:
    """Resolve a linear layer's weight dtype, supporting PEFT LoRA wrappers exposing ``base_layer``."""
    weight = getattr(linear, "weight", None)
    if weight is None and hasattr(linear, "base_layer"):
        weight = getattr(linear.base_layer, "weight", None)
    return weight.dtype if weight is not None else fallback


def _concat_gate_weights(module: nn.Module, fg: nn.Linear, mg: nn.Linear) -> torch.Tensor:
    """Concatenate ``[W_fg; W_mg]``, caching a non-inference packed tensor on ``module`` while both stay frozen."""
    fw, mw = fg.weight, mg.weight
    if torch.compiler.is_compiling():
        return torch.cat([fw, mw], dim=0)
    if fw.requires_grad or mw.requires_grad:
        if hasattr(module, _CONCAT_GATE_CACHE_ATTR):
            delattr(module, _CONCAT_GATE_CACHE_ATTR)
        return torch.cat([fw, mw], dim=0)
    if fw.is_inference() or mw.is_inference():
        if not torch.is_inference_mode_enabled():
            with torch.inference_mode(False), torch.no_grad():
                fw_norm = fw.clone() if fw.is_inference() else fw.detach()
                mw_norm = mw.clone() if mw.is_inference() else mw.detach()
                return torch.cat([fw_norm, mw_norm], dim=0)
        return torch.cat([fw, mw], dim=0)
    key = (fw._version, mw._version, fw.data_ptr(), mw.data_ptr(), fw.dtype, fw.device)
    cached = getattr(module, _CONCAT_GATE_CACHE_ATTR, None)
    if cached is not None and cached[0] == key and (torch.is_inference_mode_enabled() or not cached[1].is_inference()):
        return cached[1]
    # Build outside inference_mode so a cache entry populated during rollout generation is never an inference tensor
    # when reused later by autograd backward in training.
    with torch.inference_mode(False), torch.no_grad():
        packed = torch.cat([fw.detach(), mw.detach()], dim=0)
    setattr(module, _CONCAT_GATE_CACHE_ATTR, (key, packed))
    return packed


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    target_dtype = _linear_weight_dtype(linear, inputs.dtype)
    return linear(inputs if inputs.dtype == target_dtype else inputs.to(target_dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. On CUDA when enabled, fuses dual unweighted
    RMSNorm + concat, runs one GEMM over concatenated ``[W_fg; W_mg]`` when plain ``nn.Linear``s, and computes the
    fp32 tanh gate mix in one Triton kernel."""
    if (
        not torch.compiler.is_compiling()
        and fused_message_gate_enabled()
        and getattr(self.norm, "weight", None) is None
        and hidden_states.is_cuda
        and message.is_cuda
        and hidden_states.device == message.device
        and hidden_states.dtype in _TRITON_DTYPES
        and message.dtype in _TRITON_DTYPES
    ):
        eps = getattr(self.norm, "eps", getattr(self.norm, "variance_epsilon", 1e-6))
        down_dtype = _linear_weight_dtype(self.down_proj, hidden_states.dtype)
        gate_hidden_states = fused_dual_rmsnorm_cat(hidden_states, message, eps=eps, out_dtype=down_dtype)
        down_out = self.down_proj(gate_hidden_states)
        fg, mg = self.forget_gate_proj, self.message_gate_proj
        if _can_concat_gate_linears(fg, mg):
            gate_in = down_out if down_out.dtype == fg.weight.dtype else down_out.to(fg.weight.dtype)
            gates_2h = F.linear(gate_in, _concat_gate_weights(self, fg, mg))
            return fused_tanh_gate_mix(hidden_states, message, gates_2h=gates_2h)
        fg_raw = _gate_projection(fg, down_out)
        mg_raw = _gate_projection(mg, down_out)
        return fused_tanh_gate_mix(hidden_states, message, fg_raw=fg_raw, mg_raw=mg_raw)

    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    down_dtype = _linear_weight_dtype(self.down_proj, gate_hidden_states.dtype)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(down_dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: zero-stack Triton on CUDA, plain matmuls on CPU."""
    queries = self.query[loop_layer_idx]
    if partial_block_states.is_cuda and not torch.compiler.is_compiling():
        eps = getattr(self.norm, "eps", getattr(self.norm, "variance_epsilon", 1e-6))
        norm_weight = getattr(self.norm, "weight", None)
        return fused_block_attention_residual(
            block_states, partial_block_states, queries, norm_weight=norm_weight, eps=eps
        )
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.float().T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, emit compact ``[batch, heads, q_len, rel_extent]`` logits; on eager and
    KV-cache decode paths, gather with ``torch.where`` rather than ``.clamp()`` to avoid PyTorch 2.11 Inductor's
    SymPy ``Max(0, q_off - Identity(0))`` non-comparable crash when ``pointwise_cat`` fuses ``torch.cat([attn, sinks])``."""
    del upstream  # replaced identically using torch.where so Inductor never forms sympy.Max(..., c - Identity(i0))

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        rel_logits = (relative_states @ self.proj).transpose(1, 2)
        if getattr(self, "emits_compact_logits", False) and q_len == kv_len:
            return rel_logits
        if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
            positions = torch.arange(q_len, device=relative_distance.device)
            relative_distance = positions[:, None] - positions[None, :]
        in_range = (relative_distance >= 0) & (relative_distance < self.rel_extent)
        gather_index = torch.where(in_range, relative_distance, 0).expand(*rel_logits.shape[:2], -1, -1)
        position_bias = rel_logits.gather(-1, gather_index)
        return position_bias.masked_fill(~in_range, 0.0)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    cached_taps = cache.get(kernel_size)
    if cached_taps is None or (
        not torch.is_inference_mode_enabled() and any(tokens.is_inference() for _, tokens in cached_taps)
    ):
        with torch.inference_mode(False), torch.no_grad():
            positions = position_ids[0]
            if positions.is_inference():
                positions = positions.clone()
            index = torch.arange(positions.shape[0], device=positions.device)
            taps = []
            for lag in range(1, kernel_size):
                tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
                if tokens.numel():
                    taps.append((lag, tokens))
            cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _document_seq_idx(position_ids: torch.Tensor) -> torch.Tensor:
    """Zero-sync non-decreasing GPU document IDs ``[1, S]`` derived from restarting ``position_ids``."""
    seq_idx = getattr(position_ids, _SEQ_IDX_ATTR, None)
    if seq_idx is None or (not torch.is_inference_mode_enabled() and seq_idx.is_inference()):
        with torch.inference_mode(False), torch.no_grad():
            pos = position_ids.clone() if position_ids.is_inference() else position_ids
            seq_len = pos.shape[1]
            restarts = torch.zeros(1, seq_len, dtype=torch.int32, device=pos.device)
            if seq_len > 1:
                restarts[:, 1:] = (pos[:, 1:] == 0).to(torch.int32)
            seq_idx = torch.cumsum(restarts, dim=-1, dtype=torch.int32)
            setattr(position_ids, _SEQ_IDX_ATTR, seq_idx)
    return seq_idx


def _resolve_triton_conv_seq_idx(convolution, hidden_states: torch.Tensor, kwargs: dict) -> torch.Tensor | None:
    """Validate batch packing rules and return zero-sync ``seq_idx`` for packed rows, else None."""
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return kwargs.get("seq_idx")
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return kwargs.get("seq_idx")
    if hidden_states.shape[0] == 1:
        return _document_seq_idx(positions)
    if crossing_taps(positions, convolution.conv_kernel_size):
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return kwargs.get("seq_idx")


def _can_use_triton_short_conv(convolution, hidden_states: torch.Tensor, cache) -> bool:
    return (
        not torch.compiler.is_compiling()
        and fused_short_conv_enabled()
        and cache is None
        and hidden_states.is_cuda
        and hidden_states.dtype in _TRITON_DTYPES
        and convolution.conv_kernel_size in (3, 4, 5)
    )


def _short_convolution_forward(upstream):
    """On CUDA without cache: zero-sync Triton short convolution (eliminating eager fp32 intermediates and packed-row
    host syncs). CPU / cache paths preserve upstream and crossing-tap subtraction."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        conv = self.conv1d
        if (
            _can_use_triton_short_conv(self, hidden_states, cache)
            and type(conv) is nn.Conv1d
            and not hasattr(conv, "_fsdp_state")
            and type(conv.weight.data) is torch.Tensor
            and not conv._forward_hooks
            and not conv._forward_pre_hooks
            and not conv._backward_hooks
        ):
            seq_idx = _resolve_triton_conv_seq_idx(self, hidden_states, kwargs)
            kernel_size = self.conv_kernel_size
            w_lag = _static_conv_w_lag(self, conv.weight)
            scale = 1.0 / math.sqrt(kernel_size + 1)
            if conv_mask is None:
                return triton_short_conv(
                    hidden_states,
                    w_static=w_lag,
                    bias=conv.bias,
                    seq_idx=seq_idx,
                    kernel_size=kernel_size,
                    residual_add=True,
                    out_scale=scale,
                )
            masked_x = inkling2_modeling.apply_mask_to_padding_states(hidden_states, conv_mask)
            conv_out = triton_short_conv(
                masked_x,
                w_static=w_lag,
                bias=conv.bias,
                seq_idx=seq_idx,
                kernel_size=kernel_size,
                residual_add=False,
                out_scale=1.0,
            )
            return ((conv_out.float() + hidden_states.float()) * scale).to(hidden_states.dtype)

        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = conv.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, conv.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On CUDA without cache: zero-sync Triton dynamic short convolution (eliminating `[B, S, D, K]` window copies);
    on CPU/cache keeps upstream and packed-row crossing tap masks."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if _can_use_triton_short_conv(self, hidden_states, cache) and type(self.static_weight.data) is torch.Tensor:
            seq_idx = _resolve_triton_conv_seq_idx(self, hidden_states, kwargs)
            batch_size, seq_len, hidden_size = hidden_states.shape
            kernel_size = self.conv_kernel_size
            dyn_w = self.weight_proj(dynamic_input).view(batch_size, seq_len, self.num_heads, kernel_size)
            scale = 1.0 / math.sqrt(2 * kernel_size + 1)
            if conv_mask is None:
                return triton_short_conv(
                    hidden_states,
                    w_static=self.static_weight,
                    dyn_weight=dyn_w,
                    seq_idx=seq_idx,
                    kernel_size=kernel_size,
                    residual_add=True,
                    out_scale=scale,
                )
            masked_x = inkling2_modeling.apply_mask_to_padding_states(hidden_states, conv_mask)
            conv_out = triton_short_conv(
                masked_x,
                w_static=self.static_weight,
                dyn_weight=dyn_w,
                seq_idx=seq_idx,
                kernel_size=kernel_size,
                residual_add=False,
                out_scale=1.0,
            )
            return ((conv_out.float() + hidden_states.float()) * scale).to(hidden_states.dtype)

        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(
        cls("SoftcappedSwiGLU").forward,
        ("self", "gate", "up"),
        "_softcapped_swiglu_forward",
    )
    verify_upstream_parameters(
        cls("UnweightedRMSNorm").forward,
        ("self", "hidden_states"),
        "_unweighted_rms_norm_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(cls("SoftcappedSwiGLU"), _softcapped_swiglu_forward)
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    loop_text_model = inkling2_loop_modeling.Inkling2LoopTextModel
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    if not getattr(loop_text_model.forward, "_inkling2_selective_gc_patched", False):
        verify_upstream_parameters(
            loop_text_model.forward,
            ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
            "selective_gc_text_model_forward",
        )
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    if not getattr(loop_text_model.forward, "_inkling2_selective_gc_patched", False):
        wrapped_text_forward = selective_gc_text_model_forward(loop_text_model.forward)
        wrapped_text_forward._inkling2_selective_gc_patched = True
        patch_layer_forward(loop_text_model, wrapped_text_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
    # Transformers 5.24.1 maps `hybrid_sliding -> sliding_attention` to `create_causal_mask` instead of
    # `create_sliding_window_causal_mask`, which causes StaticCache shape mismatches whenever `max_cache_len > sliding_window`.
    mask_map = getattr(masking_utils, "LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING", None)
    if isinstance(mask_map, dict):
        hybrid_sliding = mask_map.get("hybrid_sliding")
        if (
            isinstance(hybrid_sliding, dict)
            and hybrid_sliding.get("sliding_attention") is masking_utils.create_causal_mask
        ):
            hybrid_sliding["sliding_attention"] = masking_utils.create_sliding_window_causal_mask
