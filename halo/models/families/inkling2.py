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

import halo.kernels.inkling2_gated_out_proj as _gated_out_proj_mod
import halo.kernels.inkling2_l2clip_norms as _l2clip_norms_mod
import halo.kernels.inkling2_moe_fused_swiglu as _moe_swiglu_mod
from halo.kernels.block_attn_residual import fused_block_attention_residual
from halo.kernels.circular_swa import install_circular_swa_patches, wrap_circular_sliding_attention_forward
from halo.kernels.fused_glu import SoftcappedSwiGLUCombine, fused_glu_enabled
from halo.kernels.inkling2_gated_out_proj import fused_gated_out_proj_act, fused_gated_out_proj_enabled
from halo.kernels.inkling2_l2clip_norms import (
    fused_inkling2_rmsnorm,
    fused_l2clip,
    fused_l2clip_norms_enabled,
    fused_log_scaled_l2clip,
    fused_scaled_l2clip,
)
from halo.kernels.inkling2_moe_fused_swiglu import (
    _MOE_SWIGLU_MAX_DECODE_TOKENS,
    fused_inkling2_moe_swiglu,
    fused_moe_swiglu_compiled_enabled,
    fused_moe_swiglu_enabled,
)
from halo.kernels.inkling2_topk_router import (
    FusedElasticGGLRTopKRouter,
    build_elastic_gglr_router_methods,
    fused_elastic_gglr_router_enabled,
    fused_sigmoid_topk_renormalize,
)
from halo.kernels.message_gate import (
    _K11_COMPILED_MAX_NATIVE_ROWS,
    fused_dual_rmsnorm_cat,
    fused_message_gate,
    fused_message_gate_enabled,
    fused_tanh_gate_mix,
)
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
_Q_OFFSET_ATTR = "_inkling2_q_offset"


def _is_sigmoid_score_fn(score_fn: object) -> bool:
    """True for ``torch.sigmoid``, ``F.sigmoid``, and ``ACT2FN["sigmoid"]`` (``nn.Sigmoid``)."""
    return score_fn is torch.sigmoid or score_fn is F.sigmoid or type(score_fn) is nn.Sigmoid


_FUSED_ELASTIC_ROUTER_CACHE_ATTR = "_halo_fused_elastic_router_cache"


def _get_or_build_fused_elastic_router(router: nn.Module) -> FusedElasticGGLRTopKRouter:
    """Build or reuse a version-validated :class:`FusedElasticGGLRTopKRouter` without polluting ``state_dict``."""
    weight = router.weight
    bias = router.e_score_correction_bias
    cache_key = (
        id(weight),
        int(weight._version),
        weight.device,
        tuple(weight.shape),
        id(bias),
        int(bias._version),
        bias.device,
        int(router.top_k),
        float(router.routed_scaling_factor),
    )
    cached = router.__dict__.get(_FUSED_ELASTIC_ROUTER_CACHE_ATTR)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    fused_router = FusedElasticGGLRTopKRouter.from_topk_router(router, eps=_TOPK_WEIGHT_NORM_EPS).eval()
    router.__dict__[_FUSED_ELASTIC_ROUTER_CACHE_ATTR] = (cache_key, fused_router)
    return fused_router


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    if (
        not torch.compiler.is_compiling()
        and not self.training
        and not torch.is_grad_enabled()
        and _is_sigmoid_score_fn(self.score_fn)
        and fused_elastic_gglr_router_enabled()
        and type(hidden_states) is torch.Tensor
        and not hasattr(self, "_fsdp_state")
        and not type(self).__name__.startswith("FSDP")
        and not self._forward_hooks
        and not self._forward_pre_hooks
        and not self._backward_hooks
        and not getattr(self, "_backward_pre_hooks", None)
        and type(self.weight.data) is torch.Tensor
        and type(self.e_score_correction_bias.data) is torch.Tensor
    ):
        return _get_or_build_fused_elastic_router(self)(hidden_states)
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    if (
        _is_sigmoid_score_fn(self.score_fn)
        and logits.is_cuda
        and type(logits) is torch.Tensor
        and type(self.e_score_correction_bias.data) is torch.Tensor
    ):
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
    """Each position's queries attend over its block states: zero-stack Triton v2 on CUDA (including
    ``torch.compile(fullgraph=True)`` via custom_op), plain matmuls on CPU."""
    hidden_size = partial_block_states.shape[-1]
    queries = self.query.view(-1, hidden_size)
    norm_weight = getattr(self.norm, "weight", None)
    if (
        partial_block_states.is_cuda
        and type(block_states) is torch.Tensor
        and type(partial_block_states) is torch.Tensor
        and type(self.query.data) is torch.Tensor
        and (norm_weight is None or type(norm_weight.data) is torch.Tensor)
        and not hasattr(self.norm, "_fsdp_state")
        and not type(self.norm).__name__.startswith("FSDP")
        and not getattr(self.norm, "_forward_hooks", None)
        and not getattr(self.norm, "_forward_pre_hooks", None)
        and not getattr(self.norm, "_backward_hooks", None)
        and not getattr(self.norm, "_backward_pre_hooks", None)
    ):
        eps = getattr(self.norm, "eps", getattr(self.norm, "variance_epsilon", 1e-6))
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
        and type(gate) is torch.Tensor
        and type(up) is torch.Tensor
        and not torch.compiler.is_compiling()
        and fused_glu_enabled()
        and _is_positive_number(gate_cap)
        and _is_positive_number(up_cap)
        and not getattr(self.gate_softcap, "_forward_hooks", None)
        and not getattr(self.gate_softcap, "_forward_pre_hooks", None)
        and not getattr(self.gate_softcap, "_backward_hooks", None)
        and not getattr(self.gate_softcap, "_backward_pre_hooks", None)
        and not getattr(self.up_softcap, "_forward_hooks", None)
        and not getattr(self.up_softcap, "_forward_pre_hooks", None)
        and not getattr(self.up_softcap, "_backward_hooks", None)
        and not getattr(self.up_softcap, "_backward_pre_hooks", None)
    ):
        return SoftcappedSwiGLUCombine(gate_cap, up_cap)(gate, up)
    input_dtype = gate.dtype
    g, u = gate.float(), up.float()
    return (self.gate_softcap(g) * torch.sigmoid(g) * self.up_softcap(u)).to(input_dtype)


_MOE_SWIGLU_MIN_INFER_TOKENS = 1


def _experts_forward(upstream):
    """Fused Triton softcapped SwiGLU + zero-sort/grouped GEMM MoE FFN on CUDA (``HALO_FUSED_MOE_SWIGLU=1``)
    for eager decode (``1 <= M <= 32``), prefill (``M > 32``), and training (``torch.is_grad_enabled()``);
    ``HALO_FUSED_MOE_SWIGLU_COMPILED`` (auto-enabled on Blackwell ``major >= 10`` and off on Hopper/older
    unless explicitly overridden) dispatches ``torch.compile`` no-grad decode (``1 <= M <= 32``, BF16/FP16)
    through ``halo_moe::inkling2_moe_swiglu_decode``; delegates transparently under Hopper default
    ``torch.compile`` (``K11``), EP, FSDP2/DTensor, LoRA/hooked wrappers, mixed-dtype weights, or CPU."""

    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if (
            not torch.compiler.is_compiling()
            and fused_moe_swiglu_enabled()
            and hidden_states.is_cuda
            and (hidden_states.shape[0] >= _MOE_SWIGLU_MIN_INFER_TOKENS or torch.is_grad_enabled())
            and not getattr(self, "_is_expert_parallel", False)
            and not hasattr(self, "_fsdp_state")
            and not type(self).__name__.startswith("FSDP")
            and not hasattr(self, "base_layer")
            and not hasattr(self, "lora_A")
            and not self._forward_hooks
            and not self._forward_pre_hooks
            and not self._backward_hooks
            and not getattr(self, "_backward_pre_hooks", None)
            and hasattr(self, "gate_up_proj")
            and hasattr(self, "down_proj")
            and isinstance(self.gate_up_proj, torch.Tensor)
            and isinstance(self.down_proj, torch.Tensor)
            and type(self.gate_up_proj.data) is torch.Tensor
            and type(self.down_proj.data) is torch.Tensor
            and type(hidden_states) is torch.Tensor
            and type(top_k_index) is torch.Tensor
            and type(top_k_weights) is torch.Tensor
            and hidden_states.dtype == self.gate_up_proj.dtype == self.down_proj.dtype
            and hasattr(self, "act_fn")
            and not getattr(self.act_fn, "_forward_hooks", None)
            and not getattr(self.act_fn, "_forward_pre_hooks", None)
            and not getattr(self.act_fn, "_backward_hooks", None)
            and not getattr(self.act_fn, "_backward_pre_hooks", None)
        ):
            gate_sc = getattr(self.act_fn, "gate_softcap", None)
            up_sc = getattr(self.act_fn, "up_softcap", None)
            gate_cap = getattr(gate_sc, "softcap", gate_sc)
            up_cap = getattr(up_sc, "softcap", up_sc)
            if _is_positive_number(gate_cap) and _is_positive_number(up_cap):
                return fused_inkling2_moe_swiglu(
                    hidden_states,
                    top_k_index,
                    top_k_weights,
                    self.gate_up_proj,
                    self.down_proj,
                    gate_softcap=float(gate_cap),
                    up_softcap=float(up_cap),
                )
        if (
            torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and fused_moe_swiglu_enabled()
            and _moe_swiglu_mod._is_cuda_tensor(hidden_states)
            and fused_moe_swiglu_compiled_enabled(device=hidden_states.device)
            and _moe_swiglu_mod._is_cuda_tensor(top_k_index)
            and _moe_swiglu_mod._is_cuda_tensor(top_k_weights)
            and hidden_states.ndim == 2
            and 1 <= hidden_states.shape[0] <= _MOE_SWIGLU_MAX_DECODE_TOKENS
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and top_k_weights.dtype in _TRITON_DTYPES
            and not getattr(self, "_is_expert_parallel", False)
            and not hasattr(self, "_fsdp_state")
            and not type(self).__name__.startswith("FSDP")
            and not hasattr(self, "base_layer")
            and not hasattr(self, "lora_A")
            and not self._forward_hooks
            and not self._forward_pre_hooks
            and not self._backward_hooks
            and not getattr(self, "_backward_pre_hooks", None)
            and hasattr(self, "gate_up_proj")
            and hasattr(self, "down_proj")
            and isinstance(self.gate_up_proj, torch.Tensor)
            and isinstance(self.down_proj, torch.Tensor)
            and _moe_swiglu_mod._is_cuda_tensor(self.gate_up_proj)
            and _moe_swiglu_mod._is_cuda_tensor(self.down_proj)
            and type(self.gate_up_proj.data) is torch.Tensor
            and type(self.down_proj.data) is torch.Tensor
            and type(hidden_states) is torch.Tensor
            and type(top_k_index) is torch.Tensor
            and type(top_k_weights) is torch.Tensor
            and hidden_states.device
            == top_k_index.device
            == top_k_weights.device
            == self.gate_up_proj.device
            == self.down_proj.device
            and hidden_states.dtype == self.gate_up_proj.dtype == self.down_proj.dtype
            and hasattr(self, "act_fn")
            and not getattr(self.act_fn, "_forward_hooks", None)
            and not getattr(self.act_fn, "_forward_pre_hooks", None)
            and not getattr(self.act_fn, "_backward_hooks", None)
            and not getattr(self.act_fn, "_backward_pre_hooks", None)
        ):
            gate_sc = getattr(self.act_fn, "gate_softcap", None)
            up_sc = getattr(self.act_fn, "up_softcap", None)
            gate_cap = getattr(gate_sc, "softcap", gate_sc)
            up_cap = getattr(up_sc, "softcap", up_sc)
            if _is_positive_number(gate_cap) and _is_positive_number(up_cap):
                return fused_inkling2_moe_swiglu(
                    hidden_states,
                    top_k_index,
                    top_k_weights,
                    self.gate_up_proj,
                    self.down_proj,
                    gate_softcap=float(gate_cap),
                    up_softcap=float(up_cap),
                )
        return upstream(self, hidden_states, top_k_index, top_k_weights)

    return forward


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
    if cached is not None and cached[0] == key and (torch.is_inference_mode_enabled() or not cached[1].is_inference()):
        return cached[1]
    with torch.inference_mode(False), torch.no_grad():
        src_w = weight.clone() if weight.is_inference() else weight
        w_lag = src_w.squeeze(1).flip(-1).t().contiguous().detach()
    setattr(module, _SHORT_CONV_WLAG_CACHE_ATTR, (key, w_lag))
    return w_lag


def _unweighted_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused ATen RMSNorm for Inkling 2's weightless ``UnweightedRMSNorm`` (``v_norm`` in every attention layer)."""
    eps = getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6))
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, eps)


def _gated_output_projection_forward(upstream):
    """Fused zero-spill Triton gated output projection activation on CUDA (``HALO_FUSED_GATED_OUT_PROJ=1``)
    for eager decode and SDPO training; bypassed under ``torch.compile`` (``K11``) so TorchInductor keeps
    vertical fusion with zero custom-op boundaries. Calls ``self.gate_proj`` and ``self.linear`` directly so
    FSDP2, PEFT LoRA, and module hooks are preserved."""

    @functools.wraps(upstream)
    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            not torch.compiler.is_compiling()
            and fused_gated_out_proj_enabled()
            and _gated_out_proj_mod._is_cuda_tensor(attn_output)
            and type(attn_output) is torch.Tensor
            and attn_output.dtype in _TRITON_DTYPES
            and attn_output.numel() > 0
        ):
            gate_logits = self.gate_proj(hidden_states)
            if (
                _gated_out_proj_mod._is_cuda_tensor(gate_logits)
                and type(gate_logits) is torch.Tensor
                and gate_logits.device == attn_output.device
                and gate_logits.shape == attn_output.shape
                and gate_logits.dtype in _TRITON_DTYPES
            ):
                attn_output = fused_gated_out_proj_act(attn_output, gate_logits)
            else:
                gate = torch.sigmoid(gate_logits.float())
                attn_output = (attn_output.float() * gate).to(attn_output.dtype)
            return self.linear(attn_output)
        return upstream(self, attn_output, hidden_states)

    return forward


def _l2_clip_forward(upstream):
    """Fused zero-spill Triton ``L2Clip`` on CUDA (``HALO_FUSED_L2CLIP_NORMS=1``); bypassed under
    ``torch.compile`` (``K11``) and CPU."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            not torch.compiler.is_compiling()
            and fused_l2clip_norms_enabled()
            and _l2clip_norms_mod._is_cuda_tensor(hidden_states)
            and type(hidden_states) is torch.Tensor
            and hidden_states.ndim >= 2
            and hidden_states.numel() > 0
            and hidden_states.dtype in _TRITON_DTYPES
            and _is_positive_number(self.threshold)
        ):
            return fused_l2clip(hidden_states, float(self.threshold), eps=1e-6)
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    """Fused zero-spill Triton ``ScaledL2Clip`` on CUDA (``HALO_FUSED_L2CLIP_NORMS=1``); bypassed under
    ``torch.compile`` (``K11``), FSDP2/DTensor, or CPU."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if (
            not torch.compiler.is_compiling()
            and fused_l2clip_norms_enabled()
            and _l2clip_norms_mod._is_cuda_tensor(hidden_states)
            and type(hidden_states) is torch.Tensor
            and hidden_states.ndim >= 3
            and hidden_states.numel() > 0
            and hidden_states.dtype in _TRITON_DTYPES
            and not hasattr(self, "_fsdp_state")
            and not type(self).__name__.startswith("FSDP")
            and isinstance(self.scale, torch.Tensor)
            and _l2clip_norms_mod._is_cuda_tensor(self.scale)
            and type(self.scale.data) is torch.Tensor
            and self.scale.device == hidden_states.device
            and self.scale.dtype in _TRITON_DTYPES
            and tuple(self.scale.shape) == tuple(hidden_states.shape[-2:])
            and _is_positive_number(self.threshold)
        ):
            return fused_scaled_l2clip(hidden_states, self.scale, float(self.threshold), eps=1e-6)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    """Fused zero-spill Triton ``LogScaledL2Clip`` on CUDA (``HALO_FUSED_L2CLIP_NORMS=1``); bypassed under
    ``torch.compile`` (``K11``), FSDP2/DTensor, hooked submodules, or CPU."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if (
            not torch.compiler.is_compiling()
            and fused_l2clip_norms_enabled()
            and _l2clip_norms_mod._is_cuda_tensor(hidden_states)
            and _l2clip_norms_mod._is_cuda_tensor(position_ids)
            and type(hidden_states) is torch.Tensor
            and type(position_ids) is torch.Tensor
            and hidden_states.ndim >= 3
            and hidden_states.numel() > 0
            and hidden_states.dtype in _TRITON_DTYPES
            and position_ids.device == hidden_states.device
            and not hasattr(self, "_fsdp_state")
            and not type(self).__name__.startswith("FSDP")
            and isinstance(self.scale, torch.Tensor)
            and _l2clip_norms_mod._is_cuda_tensor(self.scale)
            and type(self.scale.data) is torch.Tensor
            and self.scale.device == hidden_states.device
            and self.scale.dtype in _TRITON_DTYPES
            and tuple(self.scale.shape) == tuple(hidden_states.shape[-2:])
            and not self.l2_clip._forward_hooks
            and not self.l2_clip._forward_pre_hooks
            and not self.l2_clip._backward_hooks
            and not getattr(self.l2_clip, "_backward_pre_hooks", None)
            and not self.log_scale._forward_hooks
            and not self.log_scale._forward_pre_hooks
            and not self.log_scale._backward_hooks
            and not getattr(self.log_scale, "_backward_pre_hooks", None)
            and _is_positive_number(self.l2_clip.threshold)
            and _is_positive_number(self.log_scale.log_scaling_n_floor)
        ):
            return fused_log_scaled_l2clip(
                hidden_states,
                self.scale,
                position_ids,
                float(self.l2_clip.threshold),
                float(self.log_scale.log_scaling_alpha),
                float(self.log_scale.log_scaling_n_floor),
                eps=1e-6,
            )
        return upstream(self, hidden_states, position_ids)

    return forward


def _rms_norm_forward(upstream):
    """Fused zero-spill Triton ``RMSNorm`` on CUDA (``HALO_FUSED_L2CLIP_NORMS=1``) with Gemma fp32 weight
    multiply; bypassed under ``torch.compile`` (``K11``), FSDP2/DTensor, or CPU."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            not torch.compiler.is_compiling()
            and fused_l2clip_norms_enabled()
            and _l2clip_norms_mod._is_cuda_tensor(hidden_states)
            and type(hidden_states) is torch.Tensor
            and hidden_states.ndim >= 2
            and hidden_states.numel() > 0
            and hidden_states.dtype in _TRITON_DTYPES
            and not hasattr(self, "_fsdp_state")
            and not type(self).__name__.startswith("FSDP")
            and isinstance(self.weight, torch.Tensor)
            and _l2clip_norms_mod._is_cuda_tensor(self.weight)
            and type(self.weight.data) is torch.Tensor
            and self.weight.device == hidden_states.device
            and self.weight.dtype in _TRITON_DTYPES
            and self.weight.ndim == 1
            and self.weight.shape[0] == hidden_states.shape[-1]
        ):
            eps = float(getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6)))
            return fused_inkling2_rmsnorm(hidden_states, self.weight, eps=eps)
        return upstream(self, hidden_states)

    return forward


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
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. On CUDA when enabled, uses Kernel #11's
    2-kernel super-fused Triton forward+backward (and ``torch.compile(fullgraph=True)`` custom_op for inference
    at ``M > 16``; ``M <= 16`` falls through to native PyTorch so TorchInductor fuses ``F.linear`` + ``tanh``),
    falling back to fused norm+mix for LoRA/FSDP2 wrappers."""
    if (
        fused_message_gate_enabled()
        and getattr(self.norm, "weight", None) is None
        and not hasattr(self.norm, "_fsdp_state")
        and not type(self.norm).__name__.startswith("FSDP")
        and not getattr(self.norm, "_forward_hooks", None)
        and not getattr(self.norm, "_forward_pre_hooks", None)
        and not getattr(self.norm, "_backward_hooks", None)
        and not getattr(self.norm, "_backward_pre_hooks", None)
        and hidden_states.is_cuda
        and message.is_cuda
        and type(hidden_states) is torch.Tensor
        and type(message) is torch.Tensor
        and hidden_states.device == message.device
        and hidden_states.dtype in _TRITON_DTYPES
        and message.dtype in _TRITON_DTYPES
    ):
        eps = getattr(self.norm, "eps", getattr(self.norm, "variance_epsilon", 1e-6))
        down, fg, mg = self.down_proj, self.forget_gate_proj, self.message_gate_proj
        if (
            _is_plain_unhooked_linear(down)
            and _can_concat_gate_linears(fg, mg)
            and down.weight.device == hidden_states.device
            and fg.weight.device == hidden_states.device
            and down.weight.dtype in (torch.float32, torch.bfloat16)
            and fg.weight.dtype in (torch.float32, torch.bfloat16)
            and (
                not torch.compiler.is_compiling()
                or (
                    not torch.is_grad_enabled()
                    and hidden_states.shape[-1] > 0
                    and hidden_states.numel() // hidden_states.shape[-1] > _K11_COMPILED_MAX_NATIVE_ROWS
                )
            )
        ):
            return fused_message_gate(
                hidden_states,
                message,
                down.weight,
                fg.weight,
                mg.weight,
                eps=eps,
            )
        if not torch.compiler.is_compiling():
            down_dtype = _linear_weight_dtype(down, hidden_states.dtype)
            gate_hidden_states = fused_dual_rmsnorm_cat(hidden_states, message, eps=eps, out_dtype=down_dtype)
            down_out = down(gate_hidden_states)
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
    """Inkling-2-Mini's messages: zero-stack Triton v2 on CUDA (including ``torch.compile(fullgraph=True)``
    via custom_op), plain matmuls on CPU."""
    queries = self.query[loop_layer_idx]
    norm_weight = getattr(self.norm, "weight", None)
    if (
        partial_block_states.is_cuda
        and type(block_states) is torch.Tensor
        and type(partial_block_states) is torch.Tensor
        and type(self.query.data) is torch.Tensor
        and (norm_weight is None or type(norm_weight.data) is torch.Tensor)
        and not hasattr(self.norm, "_fsdp_state")
        and not type(self.norm).__name__.startswith("FSDP")
        and not getattr(self.norm, "_forward_hooks", None)
        and not getattr(self.norm, "_forward_pre_hooks", None)
        and not getattr(self.norm, "_backward_hooks", None)
        and not getattr(self.norm, "_backward_pre_hooks", None)
    ):
        eps = getattr(self.norm, "eps", getattr(self.norm, "variance_epsilon", 1e-6))
        return fused_block_attention_residual(
            block_states, partial_block_states, queries, norm_weight=norm_weight, eps=eps
        )
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.float().T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _find_first_full_attention_index(cache) -> int:
    for idx, is_sliding in enumerate(cache.is_sliding):
        if not is_sliding:
            return idx
    return 0


def _relative_distance_forward(upstream):
    """Without a cache, or on multi-query cached continuation (``q_len > 1``), return a zero-stride stand-in
    carrying ``(q_len, kv_len)`` and exact ``q_offset - kv_offset`` as a 1-element int32 GPU tensor so neither
    square prefill nor rectangular KV-graft continuation allocates dense ``[q_len, kv_len]`` int64 matrices."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        q_len = inputs_embeds.shape[1]
        if cache is None:
            return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)
        if q_len <= 1:
            return upstream(inputs_embeds, cache, is_sliding)
        if not is_sliding:
            layer_idx = _find_first_full_attention_index(cache)
        elif True in cache.is_sliding:
            layer_idx = cache.is_sliding.index(True)
        else:
            layer_idx = 0
        kv_len, kv_offset = cache.get_mask_sizes(q_len, layer_idx)
        q_offset = cache.get_query_offset(layer_idx)
        eff_offset = q_offset - kv_offset
        if torch.is_tensor(eff_offset):
            q_offset_t = eff_offset.reshape(1).to(dtype=torch.int32, device=inputs_embeds.device)
        else:
            q_offset_t = torch.tensor([int(eff_offset)], dtype=torch.int32, device=inputs_embeds.device)
        standin = torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, kv_len)
        setattr(standin, _Q_OFFSET_ATTR, q_offset_t)
        return standin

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
        if getattr(self, "emits_compact_logits", False) and q_len > 1 and kv_len >= q_len:
            q_off = getattr(relative_distance, _Q_OFFSET_ATTR, None)
            if q_off is None and relative_distance.stride() != (0, 0):
                q_off = relative_distance[0:1, 0].to(dtype=torch.int32)
            self._compact_q_offset = q_off
            return rel_logits
        self._compact_q_offset = None
        if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for uncached / cached prefill
            q_off = getattr(relative_distance, _Q_OFFSET_ATTR, None)
            q_pos = torch.arange(q_len, device=relative_distance.device)
            if q_off is not None:
                q_pos = q_pos + q_off.to(dtype=torch.long)
            kv_pos = torch.arange(kv_len, device=relative_distance.device)
            relative_distance = q_pos[:, None] - kv_pos[None, :]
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
            attention.relative_position_bias._compact_q_offset = None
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
        and type(hidden_states) is torch.Tensor
        and hidden_states.dtype in _TRITON_DTYPES
        and convolution.conv_kernel_size in (3, 4, 5)
    )


def _cached_triton_short_conv_state_update(
    hidden_states: torch.Tensor,
    cache,
    cache_layer_idx: int,
    conv_idx: int,
    kernel_size: int,
) -> torch.Tensor | None:
    """Zero-cat in-place conv_state update for multi-token cached prefill/continuation (``seq_len > 1``).
    Returns ``prev_k_minus_1`` ``[B, K-1, D]`` in ``hidden_states.dtype`` if a prefix state existed, else ``None``."""
    layer = cache.layers[cache_layer_idx]
    seq_len = hidden_states.shape[1]
    if not layer.is_conv_states_initialized[conv_idx]:
        tail_f32 = hidden_states[:, -kernel_size:, :].float().transpose(1, 2).contiguous()
        layer.lazy_initialization(conv_states=tail_f32, state_idx=conv_idx, conv_kernel_size=kernel_size)
    if not layer.has_previous_state[conv_idx]:
        layer.has_previous_state[conv_idx] = True
        tail = hidden_states[:, -kernel_size:, :].transpose(1, 2).to(layer.conv_states[conv_idx].dtype)
        if tail.shape[-1] < kernel_size:
            tail = F.pad(tail, (kernel_size - tail.shape[-1], 0), value=0)
        layer.conv_states[conv_idx].copy_(tail)
        return None
    prev_state = layer.conv_states[conv_idx]
    prev_k_minus_1 = prev_state[..., -(kernel_size - 1) :].transpose(1, 2).to(hidden_states.dtype).contiguous()
    if seq_len >= kernel_size:
        new_tail = hidden_states[:, -kernel_size:, :].transpose(1, 2).to(prev_state.dtype)
    else:
        new_tail = torch.cat([prev_state, hidden_states.transpose(1, 2).to(prev_state.dtype)], dim=-1)[
            ..., -kernel_size:
        ]
    layer.conv_states[conv_idx].copy_(new_tail)
    return prev_k_minus_1


_COMPILED_SHORT_CONV_MAX_Q_LEN = 8


def _compiled_short_conv_small_q_step(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    kernel_size: int,
    verify_conv_ring: torch.Tensor | None = None,
) -> torch.Tensor:
    """Inductor-fusable unrolled depthwise conv for compiled ``1 <= q_len <= 8`` cached decode/verify.

    Replaces ``F.conv1d`` (``conv_depthwise2d``) with explicit left-to-right ``K``-tap pointwise
    multiply-adds across every position ``t in range(q_len)``. Running the identical arithmetic
    sequence for ``q_len == 1`` decode, ``q_len == 2`` draft, and ``q_len == 5`` Theseus verify
    eliminates ``conv_depthwise2d`` 1-ULP BF16 divergence so ``q_len × (step 1)`` and ``1 × (step q_len)``
    are bit-exact (``max_abs == 0.0``), while preserving static-address in-place ``conv_state.copy_``
    and optional ``CompiledTheseusSpecDecoder`` verify-ring recording.
    """
    input_dtype = hidden_states.dtype
    residual = hidden_states.float()
    masked = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask)
    w = weight.squeeze(1)
    w_dtype = w.dtype
    q_len = hidden_states.shape[1]

    masked_for_state = masked if conv_state.dtype == masked.dtype else masked.to(conv_state.dtype)
    all_taps = [conv_state[:, :, i].to(w_dtype) for i in range(kernel_size)]
    all_taps.extend(masked_for_state[:, t, :].to(w_dtype) for t in range(q_len))

    w_f = [w[:, i].float() for i in range(kernel_size)]
    bias_f = bias.float() if bias is not None else None
    scale = math.sqrt(kernel_size + 1)

    outs: list[torch.Tensor] = []
    for t in range(q_len):
        acc = all_taps[t + 1].float() * w_f[0]
        for i in range(1, kernel_size):
            acc = acc + all_taps[t + 1 + i].float() * w_f[i]
        if bias_f is not None:
            acc = acc + bias_f
        outs.append(((acc.to(w_dtype).float() + residual[:, t, :]) / scale).to(input_dtype))

    if verify_conv_ring is not None and verify_conv_ring.shape[-1] == kernel_size + q_len:
        full_state = torch.stack(all_taps, dim=-1)
        verify_conv_ring.copy_(full_state)
        conv_state.copy_(full_state[..., q_len:])
    else:
        conv_state.copy_(torch.stack(all_taps[q_len:], dim=-1))

    if q_len == 1:
        return outs[0].unsqueeze(1)
    return torch.stack(outs, dim=1)


_compiled_short_conv_q1_step = _compiled_short_conv_small_q_step


def _short_convolution_forward(upstream):
    """On CUDA without cache: zero-sync Triton short convolution (eliminating eager fp32 intermediates and packed-row
    host syncs). Under ``torch.compile`` inference with ``1 <= q_len <= 8`` cached decode/verify: Inductor-fusable
    unrolled K-tap multiply-add avoiding ``conv_depthwise2d`` with bit-exact ``q_len=1`` vs ``q_len=5`` parity.
    Eager CPU / other cache paths preserve upstream and crossing-tap subtraction."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        conv = self.conv1d
        q_len = hidden_states.shape[1]
        if (
            torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and fused_short_conv_enabled()
            and cache is not None
            and isinstance(q_len, int)
            and 1 <= q_len <= _COMPILED_SHORT_CONV_MAX_Q_LEN
            and kwargs.get("seq_idx") is None
            and type(conv) is nn.Conv1d
            and not hasattr(conv, "_fsdp_state")
            and type(conv.weight.data) is torch.Tensor
            and conv.groups == conv.in_channels == conv.out_channels == hidden_states.shape[-1]
            and conv.dilation == (1,)
            and conv.weight.shape[-1] == self.conv_kernel_size
            and not conv._forward_hooks
            and not conv._forward_pre_hooks
            and not conv._backward_hooks
        ):
            cache_layer_idx = self.layer_idx + cache_offset
            conv_state = cache.get_conv_state(cache_layer_idx, state_idx=self.conv_idx)
            kernel_size = self.conv_kernel_size
            if (
                conv_state is not None
                and not cache.is_recording_past(cache_layer_idx)
                and conv_state.shape[0] == hidden_states.shape[0]
                and conv_state.shape[1] == hidden_states.shape[-1]
                and conv_state.shape[-1] == kernel_size
                and 1 <= kernel_size <= 8
            ):
                verify_conv_ring = None
                if hasattr(cache, "layers"):
                    ring_map = getattr(cache.layers[cache_layer_idx], "_verify_conv_ring", None)
                    if ring_map is not None:
                        verify_conv_ring = ring_map.get(self.conv_idx)
                return _compiled_short_conv_small_q_step(
                    hidden_states,
                    conv_state,
                    conv.weight,
                    conv.bias,
                    conv_mask,
                    kernel_size,
                    verify_conv_ring=verify_conv_ring,
                )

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

        if (
            cache is not None
            and conv_mask is None
            and hidden_states.shape[1] > 1
            and hidden_states.is_cuda
            and type(hidden_states) is torch.Tensor
            and not torch.compiler.is_compiling()
            and fused_short_conv_enabled()
            and hidden_states.dtype in _TRITON_DTYPES
            and self.conv_kernel_size in (3, 4, 5)
            and kwargs.get("seq_idx") is None
            and type(conv) is nn.Conv1d
            and not hasattr(conv, "_fsdp_state")
            and type(conv.weight.data) is torch.Tensor
            and not conv._forward_hooks
            and not conv._forward_pre_hooks
            and not conv._backward_hooks
            and not getattr(conv, "_backward_pre_hooks", None)
            and hasattr(cache, "layers")
            and not getattr(cache.layers[self.layer_idx + cache_offset], "record_past", False)
            and not getattr(cache.layers[self.layer_idx + cache_offset], "_verify_conv_patched", False)
        ):
            k = self.conv_kernel_size
            km1 = k - 1
            prev_km1 = _cached_triton_short_conv_state_update(
                hidden_states, cache, self.layer_idx + cache_offset, self.conv_idx, k
            )
            w_lag = _static_conv_w_lag(self, conv.weight)
            scale = 1.0 / math.sqrt(k + 1)
            if prev_km1 is None or hidden_states.shape[1] <= km1:
                x_in = hidden_states if prev_km1 is None else torch.cat([prev_km1, hidden_states], dim=1)
                out = triton_short_conv(
                    x_in, w_static=w_lag, bias=conv.bias, kernel_size=k, residual_add=True, out_scale=scale
                )
                return out[:, km1:, :] if prev_km1 is not None else out
            out = triton_short_conv(
                hidden_states, w_static=w_lag, bias=conv.bias, kernel_size=k, residual_add=True, out_scale=scale
            )
            x_bnd = torch.cat([prev_km1, hidden_states[:, :km1, :]], dim=1)
            bnd_out = triton_short_conv(
                x_bnd, w_static=w_lag, bias=conv.bias, kernel_size=k, residual_add=True, out_scale=scale
            )
            out[:, :km1, :].copy_(bnd_out[:, km1:, :])
            return out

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

        if (
            cache is not None
            and conv_mask is None
            and hidden_states.shape[1] > 1
            and hidden_states.is_cuda
            and type(hidden_states) is torch.Tensor
            and not torch.compiler.is_compiling()
            and fused_short_conv_enabled()
            and hidden_states.dtype in _TRITON_DTYPES
            and self.conv_kernel_size in (3, 4, 5)
            and kwargs.get("seq_idx") is None
            and type(self.static_weight.data) is torch.Tensor
            and hasattr(cache, "layers")
            and not getattr(cache.layers[self.layer_idx + cache_offset], "record_past", False)
            and not getattr(cache.layers[self.layer_idx + cache_offset], "_verify_conv_patched", False)
        ):
            b, s, _ = hidden_states.shape
            k = self.conv_kernel_size
            km1 = k - 1
            prev_km1 = _cached_triton_short_conv_state_update(
                hidden_states, cache, self.layer_idx + cache_offset, self.conv_idx, k
            )
            dyn_w = self.weight_proj(dynamic_input).view(b, s, self.num_heads, k)
            scale = 1.0 / math.sqrt(2 * k + 1)
            if prev_km1 is None or s <= km1:
                x_in = hidden_states if prev_km1 is None else torch.cat([prev_km1, hidden_states], dim=1)
                dw_in = dyn_w if prev_km1 is None else F.pad(dyn_w, (0, 0, 0, 0, km1, 0))
                out = triton_short_conv(
                    x_in,
                    w_static=self.static_weight,
                    dyn_weight=dw_in,
                    kernel_size=k,
                    residual_add=True,
                    out_scale=scale,
                )
                return out[:, km1:, :] if prev_km1 is not None else out
            out = triton_short_conv(
                hidden_states,
                w_static=self.static_weight,
                dyn_weight=dyn_w,
                kernel_size=k,
                residual_add=True,
                out_scale=scale,
            )
            x_bnd = torch.cat([prev_km1, hidden_states[:, :km1, :]], dim=1)
            dw_bnd = F.pad(dyn_w[:, :km1, :, :], (0, 0, 0, 0, km1, 0))
            bnd_out = triton_short_conv(
                x_bnd,
                w_static=self.static_weight,
                dyn_weight=dw_bnd,
                kernel_size=k,
                residual_add=True,
                out_scale=scale,
            )
            out[:, :km1, :].copy_(bnd_out[:, km1:, :])
            return out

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
    experts_cls = cls("Experts")
    verify_upstream_parameters(
        experts_cls.forward,
        ("self", "hidden_states", "top_k_index", "top_k_weights"),
        "_experts_forward",
    )
    verify_upstream_parameters(
        cls("UnweightedRMSNorm").forward,
        ("self", "hidden_states"),
        "_unweighted_rms_norm_forward",
    )
    gated_out_proj_cls = cls("GatedOutputProjection")
    verify_upstream_parameters(
        gated_out_proj_cls.forward,
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    l2_clip_cls = cls("L2Clip")
    verify_upstream_parameters(
        l2_clip_cls.forward,
        ("self", "hidden_states"),
        "_l2_clip_forward",
    )
    scaled_l2_clip_cls = cls("ScaledL2Clip")
    verify_upstream_parameters(
        scaled_l2_clip_cls.forward,
        ("self", "hidden_states", "position_ids"),
        "_scaled_l2_clip_forward",
    )
    log_scaled_l2_clip_cls = cls("LogScaledL2Clip")
    verify_upstream_parameters(
        log_scaled_l2_clip_cls.forward,
        ("self", "hidden_states", "position_ids"),
        "_log_scaled_l2_clip_forward",
    )
    rms_norm_cls = cls("RMSNorm")
    verify_upstream_parameters(
        rms_norm_cls.forward,
        ("self", "hidden_states"),
        "_rms_norm_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(cls("SoftcappedSwiGLU"), _softcapped_swiglu_forward)
    patch_layer_forward(experts_cls, _experts_forward(experts_cls.forward))
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward)
    patch_layer_forward(gated_out_proj_cls, _gated_output_projection_forward(gated_out_proj_cls.forward))
    patch_layer_forward(l2_clip_cls, _l2_clip_forward(l2_clip_cls.forward))
    patch_layer_forward(scaled_l2_clip_cls, _scaled_l2_clip_forward(scaled_l2_clip_cls.forward))
    patch_layer_forward(log_scaled_l2_clip_cls, _log_scaled_l2_clip_forward(log_scaled_l2_clip_cls.forward))
    patch_layer_forward(rms_norm_cls, _rms_norm_forward(rms_norm_cls.forward))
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
    if hasattr(modeling, f"{prefix}SlidingAttention"):
        sliding_attn = cls("SlidingAttention")
        patch_layer_forward(
            sliding_attn,
            takes_legacy_cache_names(wrap_circular_sliding_attention_forward(sliding_attn.forward)),
        )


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
    install_circular_swa_patches()


def patch_elastic_gglr_router_class(router_cls: type) -> None:
    """Upgrade ``ElasticGGLRTopKRouter`` in-place to use the 3-op fused Triton path when ``use_fused_triton=True``."""
    if getattr(router_cls, "_w51c_fused_patched", False):
        return
    patched_invalidate, patched_prepare, patched_forward = build_elastic_gglr_router_methods(router_cls)
    router_cls.invalidate_eval_cache = patched_invalidate
    router_cls.prepare_eval_cache = patched_prepare
    patch_layer_forward(router_cls, patched_forward)
    router_cls._w51c_fused_patched = True
