"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: fused Triton router (K05),
MoE softcapped SwiGLU (K16), gated output projection (K19), L2Clip/RMSNorm family (K20), zero-stack atomic-free
Block/Message Attention Residual (v2), super-fused MessageGate (K11-v3), document-isolated ShortConv, compact
relative logits for ``inkling2_relative_flex``, and default-on CUDA ``ZeroSyncSoftcapLinearCE`` head."""

from __future__ import annotations

import functools
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

import halo.kernels.inkling2_gated_out_proj as _gated_out_proj_mod
import halo.kernels.inkling2_l2clip_norms as _l2clip_norms_mod
import halo.kernels.inkling2_moe_fused_swiglu as _moe_swiglu_mod
from halo.kernels.block_attn_residual import fused_block_attention_residual
from halo.kernels.ep_group_limited_topk import fused_ep_group_limited_topk
from halo.kernels.fused_glu import SoftcappedSwiGLUCombine, fused_glu_enabled
from halo.kernels.fused_profile import fused_kernel_enabled
from halo.kernels.inkling2_gated_out_proj import fused_gated_out_proj_act, fused_gated_out_proj_enabled
from halo.kernels.inkling2_l2clip_norms import (
    fused_inkling2_rmsnorm,
    fused_l2clip,
    fused_l2clip_norms_enabled,
    fused_log_scaled_l2clip,
    fused_scaled_l2clip,
    fused_unweighted_rmsnorm,
)
from halo.kernels.inkling2_moe_fused_swiglu import (
    _MOE_SWIGLU_MAX_DECODE_TOKENS,
    fused_inkling2_moe_swiglu,
    fused_moe_swiglu_compiled_enabled,
    fused_moe_swiglu_enabled,
)
from halo.kernels.inkling2_sink_transpose import fused_sink_scale_transpose
from halo.kernels.inkling2_topk_router import fused_sigmoid_topk_renormalize
from halo.kernels.message_gate import (
    _K11_COMPILED_MAX_NATIVE_ROWS,
    fused_dual_rmsnorm_cat,
    fused_message_gate,
    fused_message_gate_enabled,
    fused_tanh_gate_mix,
)
from halo.kernels.short_conv import fused_short_conv_enabled, triton_short_conv
from halo.kernels.softcap_linear_ce import zero_sync_softcap_linear_ce
from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.families.inkling2_selective_gc import selective_gc_text_model_forward
from halo.models.families.peft_lora_addmm import patch_peft_lora_linear
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

logger = logging.getLogger(__name__)

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, whether
# a row restarts, and cached GPU segment indices.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
_SEQ_IDX_ATTR = "_inkling2_seq_idx"

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_CONCAT_GATE_CACHE_ATTR = "_halo_concat_gate_cache"
_SHORT_CONV_WLAG_CACHE_ATTR = "_halo_short_conv_w_lag_cache"
_MOE_SWIGLU_MIN_INFER_TOKENS = 1

_INKLING2_LCE_FORWARD = build_lce_forward(router_aux_loss_in_head=False, fp32_logits=True)


def fused_softcap_lce_enabled() -> bool:
    """``HALO_FUSED_SOFTCAP_LCE=0`` disables the default-on CUDA ZeroSyncSoftcapLinearCE head wrapper."""
    return fused_kernel_enabled("HALO_FUSED_SOFTCAP_LCE", True)


def _is_sigmoid_score_fn(score_fn: object) -> bool:
    """True for ``torch.sigmoid``, ``F.sigmoid``, and ``ACT2FN["sigmoid"]`` (``nn.Sigmoid``)."""
    return score_fn is torch.sigmoid or score_fn is F.sigmoid or type(score_fn) is nn.Sigmoid


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use. On CUDA, fuses the
    post-GEMM sigmoid + bias top-k + renormalization tail into K05 ``fused_sigmoid_topk_renormalize``."""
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
    """Each position's queries attend over its block states: zero-stack atomic-free Triton v2 on CUDA, plain matmuls
    on CPU."""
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


def _experts_forward(upstream):
    """Fused Triton softcapped SwiGLU + grouped GEMM MoE FFN (K16, ``HALO_FUSED_MOE_SWIGLU=1``) for non-EP experts;
    delegates transparently under EP, FSDP2/DTensor, LoRA/hooked wrappers, mixed-dtype weights, or CPU."""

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


def _static_conv_w_lag(module: nn.Module, weight: torch.Tensor) -> torch.Tensor:
    """Lag-ordered ``[K, D]`` layout of ``conv1d.weight`` (``[D, 1, K]``), cached while the weight stays frozen so
    LoRA SFT avoids redundant per-call ``.flip(-1).t().contiguous()`` GPU copies."""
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
    """Fused zero-spill Triton gated output projection activation (K19, ``HALO_FUSED_GATED_OUT_PROJ=1``); calls
    ``self.gate_proj`` and ``self.linear`` directly so FSDP2, PEFT LoRA, and module hooks are preserved."""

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
    """Fused zero-spill atomic-free Triton ``L2Clip`` (K20, ``HALO_FUSED_L2CLIP_NORMS=1``)."""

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
    """Fused zero-spill atomic-free Triton ``ScaledL2Clip`` (K20, ``HALO_FUSED_L2CLIP_NORMS=1``)."""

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
    """Fused zero-spill atomic-free Triton ``LogScaledL2Clip`` (K20, ``HALO_FUSED_L2CLIP_NORMS=1``)."""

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
    """Fused zero-spill atomic-free Triton ``RMSNorm`` (K20, ``HALO_FUSED_L2CLIP_NORMS=1``) with Gemma fp32 weight
    multiply (serves runs with ``use_liger_kernel: false``; Liger native ``F.rms_norm`` overrides when enabled)."""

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
    """Concatenate ``[W_fg; W_mg]``, caching the packed tensor on ``module`` while both gate weights stay frozen."""
    fw, mw = fg.weight, mg.weight
    if torch.compiler.is_compiling():
        return torch.cat([fw, mw], dim=0)
    if fw.requires_grad or mw.requires_grad:
        if hasattr(module, _CONCAT_GATE_CACHE_ATTR):
            delattr(module, _CONCAT_GATE_CACHE_ATTR)
        return torch.cat([fw, mw], dim=0)
    key = (fw._version, mw._version, fw.data_ptr(), mw.data_ptr(), fw.dtype, fw.device)
    cached = getattr(module, _CONCAT_GATE_CACHE_ATTR, None)
    if cached is not None and cached[0] == key and (torch.is_inference_mode_enabled() or not cached[1].is_inference()):
        return cached[1]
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
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. On CUDA when enabled, uses K11-v3 zero-intermediate
    super-fused Triton forward+backward (saving only compact ``[M, R]`` bottleneck activations), falling back to fused
    dual-RMSNorm + tanh-mix for LoRA/FSDP2 wrappers."""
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
            w_gates_2h = (
                _concat_gate_weights(self, fg, mg)
                if not torch.compiler.is_compiling() and not fg.weight.requires_grad and not mg.weight.requires_grad
                else None
            )
            return fused_message_gate(
                hidden_states,
                message,
                down.weight,
                fg.weight,
                mg.weight,
                eps=eps,
                w_gates_2h=w_gates_2h,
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
    """Inkling-2-Mini's messages: zero-stack atomic-free Triton v2 on CUDA, plain matmuls on CPU."""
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


def _is_cuda_head_call(model: nn.Module, input_ids, inputs_embeds) -> bool:
    for tensor in (input_ids, inputs_embeds):
        if isinstance(tensor, torch.Tensor):
            return tensor.is_cuda
    head = getattr(model, "lm_head", None)
    weight = getattr(head, "weight", None)
    return isinstance(weight, torch.Tensor) and weight.is_cuda


def _inkling2_fused_head_forward(upstream):
    """Routes CUDA labelled training forwards of Inkling 2 / Inkling-2-Mini through ``ZeroSyncSoftcapLinearCE``
    without altering ``LIGER_FAMILY_SPECS`` or ``tests/common/goldens/registry_order.json``."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ):
        has_labels = labels is not None or kwargs.get("shift_labels") is not None
        use_fused = (
            fused_softcap_lce_enabled()
            and has_labels
            and skip_logits is not False
            and (skip_logits is True or (self.training and _is_cuda_head_call(self, input_ids, inputs_embeds)))
        )
        if not use_fused:
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        if "return_token_accuracy" not in kwargs:
            kwargs["return_token_accuracy"] = True
        return _INKLING2_LCE_FORWARD(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            skip_logits=True,
            **kwargs,
        )

    forward._inkling2_softcap_lce_patched = True
    return forward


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


_SCALED_L2CLIP_CLASSES = (
    inkling2_modeling.Inkling2ScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopScaledL2Clip,
)
_LOG_SCALED_L2CLIP_CLASSES = (
    inkling2_modeling.Inkling2LogScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,
)
_L2CLIP_CLASSES = (
    inkling2_modeling.Inkling2L2Clip,
    inkling2_loop_modeling.Inkling2LoopL2Clip,
)
_UNWEIGHTED_RMSNORM_CLASSES = (
    inkling2_modeling.Inkling2UnweightedRMSNorm,
    inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm,
)


def _has_hooks_or_fsdp(mod: nn.Module) -> bool:
    return bool(
        hasattr(mod, "_fsdp_state")
        or type(mod).__name__.startswith("FSDP")
        or mod._forward_hooks
        or mod._forward_pre_hooks
        or mod._backward_hooks
        or getattr(mod, "_backward_pre_hooks", None)
    )


def _try_fused_norm_bhsd(
    norm_mod: nn.Module, states: torch.Tensor, position_ids: torch.Tensor | None = None
) -> torch.Tensor | None:
    """Apply ``norm_mod`` and fuse ``.transpose(1, 2)`` directly into contiguous ``[B, H, S, D]`` on CUDA."""
    if (
        torch.compiler.is_compiling()
        or not fused_l2clip_norms_enabled()
        or not _l2clip_norms_mod._is_cuda_tensor(states)
        or type(states) is not torch.Tensor
        or states.ndim != 4
        or states.numel() == 0
        or states.shape[-1] > _l2clip_norms_mod._SMALL_D_THRESHOLD
        or states.dtype not in _TRITON_DTYPES
        or _has_hooks_or_fsdp(norm_mod)
    ):
        return None
    if isinstance(norm_mod, _LOG_SCALED_L2CLIP_CLASSES):
        if (
            position_ids is None
            or not _l2clip_norms_mod._is_cuda_tensor(position_ids)
            or type(position_ids) is not torch.Tensor
            or position_ids.device != states.device
            or not isinstance(norm_mod.scale, torch.Tensor)
            or not _l2clip_norms_mod._is_cuda_tensor(norm_mod.scale)
            or type(norm_mod.scale.data) is not torch.Tensor
            or norm_mod.scale.device != states.device
            or norm_mod.scale.dtype not in _TRITON_DTYPES
            or tuple(norm_mod.scale.shape) != tuple(states.shape[-2:])
            or _has_hooks_or_fsdp(norm_mod.l2_clip)
            or _has_hooks_or_fsdp(norm_mod.log_scale)
            or not _is_positive_number(norm_mod.l2_clip.threshold)
            or not _is_positive_number(norm_mod.log_scale.log_scaling_n_floor)
        ):
            return None
        return fused_log_scaled_l2clip(
            states,
            norm_mod.scale,
            position_ids,
            float(norm_mod.l2_clip.threshold),
            float(norm_mod.log_scale.log_scaling_alpha),
            float(norm_mod.log_scale.log_scaling_n_floor),
            eps=1e-6,
            transpose_out=True,
        )
    if isinstance(norm_mod, _SCALED_L2CLIP_CLASSES):
        if (
            not isinstance(norm_mod.scale, torch.Tensor)
            or not _l2clip_norms_mod._is_cuda_tensor(norm_mod.scale)
            or type(norm_mod.scale.data) is not torch.Tensor
            or norm_mod.scale.device != states.device
            or norm_mod.scale.dtype not in _TRITON_DTYPES
            or tuple(norm_mod.scale.shape) != tuple(states.shape[-2:])
            or not _is_positive_number(norm_mod.threshold)
        ):
            return None
        return fused_scaled_l2clip(states, norm_mod.scale, float(norm_mod.threshold), eps=1e-6, transpose_out=True)
    if isinstance(norm_mod, _L2CLIP_CLASSES):
        if not _is_positive_number(norm_mod.threshold):
            return None
        return fused_l2clip(states, float(norm_mod.threshold), eps=1e-6, transpose_out=True)
    if isinstance(norm_mod, _UNWEIGHTED_RMSNORM_CLASSES):
        eps = float(getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-6)))
        return fused_unweighted_rmsnorm(states, eps=eps, transpose_out=True)
    return None


def _query_projection_forward(upstream):
    """Fuses K20 L2Clip norm with ``transpose(1, 2)`` so ``query_states`` arrives contiguous ``[B, H, S, D]``."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        states = self.linear(hidden_states)
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        fused = _try_fused_norm_bhsd(self.norm, states, position_ids)
        if fused is not None:
            return fused
        return self.norm(states, position_ids).transpose(1, 2)

    return forward


def _key_value_projection_forward(upstream):
    """Fuses K20 L2Clip/RMSNorm with ``transpose(1, 2)`` so ``key_states``/``value_states`` arrive contiguous."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        cache=None,
        conv_mask: torch.Tensor | None = None,
        cache_offset: int = 0,
        **kwargs,
    ) -> torch.Tensor:
        states = self.linear(hidden_states)
        states = self.sconv(
            states, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        fused = _try_fused_norm_bhsd(self.norm, states)
        if fused is not None:
            return fused
        return self.norm(states).transpose(1, 2)

    return forward


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, emits contiguous ``[batch, heads, q_len, rel_extent]`` logits directly
    (eliminating 48 KiB strided ``q_idx`` jumps across the 201 MB bias plane inside FlexAttention)."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        rel_bhsd = _try_fused_norm_bhsd(self.norm, relative_states, position_ids)
        if rel_bhsd is None:
            rel_bhsd = self.norm(relative_states, position_ids).transpose(1, 2).contiguous()
        # rel_bhsd: contiguous [batch, num_heads, q_len, d_rel] -> contiguous [batch, num_heads, q_len, rel_extent]
        return rel_bhsd @ self.proj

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
    if kernel_size not in cache:
        positions = position_ids[0]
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
    if seq_idx is None:
        seq_len = position_ids.shape[1]
        restarts = torch.zeros(1, seq_len, dtype=torch.int32, device=position_ids.device)
        if seq_len > 1:
            restarts[:, 1:] = (position_ids[:, 1:] == 0).to(torch.int32)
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
_INKLING2_MODEL_TYPES = frozenset({"inkling2", "inkling2_text", "inkling2_loop", "inkling2_loop_text"})


def warm_inkling2_triton_kernels(model: nn.Module) -> None:
    """Rank-local load-time warm-up of Inkling-2 Triton kernels (F+B) to eliminate the step-1 JIT spike."""
    config = getattr(model, "config", None)
    text_cfg = getattr(config, "text_config", config)
    model_type = getattr(text_cfg, "model_type", getattr(config, "model_type", None))
    if model_type not in _INKLING2_MODEL_TYPES:
        return
    first_param = next((p for p in model.parameters() if p.is_cuda), None)
    if first_param is None:
        return
    device = first_param.device
    dtype = first_param.dtype if first_param.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    hidden = int(getattr(text_cfg, "hidden_size", 0))
    if hidden <= 0:
        return
    num_heads = int(getattr(text_cfg, "num_attention_heads", 16))
    head_dim = int(getattr(text_cfg, "head_dim", max(16, hidden // max(1, num_heads))))
    num_experts = int(getattr(text_cfg, "num_experts", 0))
    top_k = int(getattr(text_cfg, "num_experts_per_tok", 0))
    vocab_size = int(getattr(text_cfg, "vocab_size", 0))
    softcap = getattr(text_cfg, "final_logit_softcapping", None)

    try:
        with torch.random.fork_rng(devices=[device]), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
            t_len = 16
            # K02 BlockAttnRes + MessageAttnRes (unweighted F+B)
            bs = torch.zeros((1, t_len, 2, hidden), device=device, dtype=dtype, requires_grad=True)
            pbs = torch.zeros((1, t_len, hidden), device=device, dtype=dtype, requires_grad=True)
            q1 = torch.zeros((1, hidden), device=device, dtype=torch.float32, requires_grad=True)
            out = fused_block_attention_residual(bs, pbs, q1)
            torch.autograd.grad(out.sum(), (bs, pbs, q1))

            # K19 GatedOutputProjection (F+B)
            a_out = torch.zeros((1, t_len, hidden), device=device, dtype=dtype, requires_grad=True)
            g_log = torch.zeros((1, t_len, hidden), device=device, dtype=dtype, requires_grad=True)
            out = fused_gated_out_proj_act(a_out, g_log)
            torch.autograd.grad(out.sum(), (a_out, g_log))

            # K20 L2Clip + LogScaledL2Clip + UnweightedRMSNorm (F+B, both normal and fused BHSD transpose)
            x_h = torch.zeros((1, t_len, num_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
            sc = torch.ones((num_heads, head_dim), device=device, dtype=dtype)
            pos = torch.arange(t_len, device=device, dtype=torch.int64).unsqueeze(0)
            for tr in (False, True):
                out = fused_log_scaled_l2clip(x_h, sc, pos, 1.0, 0.1, 8192.0, transpose_out=tr)
                torch.autograd.grad(out.sum(), (x_h,))
                out = fused_scaled_l2clip(x_h, sc, 1.0, transpose_out=tr)
                torch.autograd.grad(out.sum(), (x_h,))
                out = fused_l2clip(x_h, 1.0, transpose_out=tr)
                torch.autograd.grad(out.sum(), (x_h,))
                out = fused_unweighted_rmsnorm(x_h, transpose_out=tr)
                torch.autograd.grad(out.sum(), (x_h,))
            x_c = torch.zeros((1, t_len, hidden), device=device, dtype=dtype, requires_grad=True)
            out = fused_l2clip(x_c, 1.0)
            torch.autograd.grad(out.sum(), (x_c,))

            # Fused FlexAttention sink-scale + transpose(1, 2) (F+B)
            o_sink = torch.zeros((1, num_heads, t_len, head_dim), device=device, dtype=dtype, requires_grad=True)
            lse_sink = torch.zeros((1, num_heads, t_len), device=device, dtype=torch.float32, requires_grad=True)
            s_sink = torch.zeros((1, num_heads, t_len, 1), device=device, dtype=dtype, requires_grad=True)
            out = fused_sink_scale_transpose(o_sink, lse_sink, s_sink)
            torch.autograd.grad(out.sum(), (o_sink, lse_sink, s_sink))

            # K04 ShortConv (static F+B)
            w_lag = torch.zeros((4, hidden), device=device, dtype=dtype)
            out = triton_short_conv(x_c, w_static=w_lag, kernel_size=4, residual_add=True, out_scale=0.5)
            torch.autograd.grad(out.sum(), (x_c,))

            # K05 / K09 Routers (F+B)
            if 0 < num_experts <= 512 and 0 < top_k <= num_experts:
                r_log = torch.zeros((t_len, num_experts), device=device, dtype=torch.float32, requires_grad=True)
                r_bias = torch.zeros((num_experts,), device=device, dtype=torch.float32)
                w_out, _ = fused_sigmoid_topk_renormalize(r_log, r_bias, top_k, 1.0)
                torch.autograd.grad(w_out.sum(), (r_log,))
                _, w_ep = fused_ep_group_limited_topk(r_log, r_bias, top_k=top_k)
                torch.autograd.grad(w_ep.sum(), (r_log,))

            # K03 MessageGate (if Inkling2Loop)
            if model_type in ("inkling2_loop", "inkling2_loop_text"):
                rank = int(getattr(text_cfg, "message_gate_rank", 128))
                h_mg = torch.zeros((1, t_len, hidden), device=device, dtype=dtype, requires_grad=True)
                m_mg = torch.zeros((1, t_len, hidden), device=device, dtype=dtype, requires_grad=True)
                wd = torch.zeros((rank, 2 * hidden), device=device, dtype=dtype)
                wf = torch.zeros((hidden, rank), device=device, dtype=dtype)
                wm = torch.zeros((hidden, rank), device=device, dtype=dtype)
                out = fused_message_gate(h_mg, m_mg, wd, wf, wm)
                torch.autograd.grad(out.sum(), (h_mg, m_mg))

            # ZeroSyncSoftcapLinearCE head warmup (small chunk using actual lm_head if present)
            head = getattr(model, "lm_head", None)
            head_w = getattr(head, "weight", None)
            if isinstance(head_w, torch.Tensor) and head_w.is_cuda and type(head_w.data) is torch.Tensor:
                h_ce = torch.zeros((t_len, head_w.shape[1]), device=device, dtype=dtype, requires_grad=True)
                y_ce = torch.zeros((t_len,), device=device, dtype=torch.int64)
                eff_v = vocab_size if 0 < vocab_size <= head_w.shape[0] else None
                loss_ce = zero_sync_softcap_linear_ce(
                    h_ce,
                    head_w,
                    y_ce,
                    softcap=float(softcap) if _is_positive_number(softcap) else None,
                    vocab_size=eff_v,
                )
                torch.autograd.grad(loss_ce, (h_ce,))
    except Exception:
        logger.debug("Inkling-2 load-time Triton kernel warm-up skipped after error", exc_info=True)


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
    q_proj_cls = cls("QueryProjection")
    verify_upstream_parameters(
        q_proj_cls.forward,
        ("self", "hidden_states", "position_ids"),
        "_query_projection_forward",
    )
    kv_proj_cls = cls("KeyValueProjection")
    verify_upstream_parameters(
        kv_proj_cls.forward,
        ("self", "hidden_states", "cache", "conv_mask", "cache_offset", "kwargs"),
        "_key_value_projection_forward",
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
    patch_layer_forward(q_proj_cls, _query_projection_forward(q_proj_cls.forward))
    patch_layer_forward(kv_proj_cls, _key_value_projection_forward(kv_proj_cls.forward))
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
    for head_name in ("ForCausalLM", "ForConditionalGeneration"):
        head_cls = getattr(modeling, f"{prefix}{head_name}", None)
        if head_cls is not None and not getattr(head_cls.forward, "_inkling2_softcap_lce_patched", False):
            patch_layer_forward(head_cls, _inkling2_fused_head_forward(head_cls.forward))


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
    patch_peft_lora_linear()
    register_kernel_warmup(warm_inkling2_triton_kernels)
