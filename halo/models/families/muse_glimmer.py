"""Muse Glimmer default-on loss-preserving optimizations (independent of ``use_liger_kernel: false``).

Wires:
1. Unconditional default-on hardened ``ZeroSyncSoftcapLinearCE`` on ``MuseGlimmerForConditionalGeneration.forward``
   (opt-out via ``HALO_FUSED_SOFTCAP_LINEAR_CE=0``).
2. Fused Triton ``(1 + w)`` centered sandwich RMSNorm + fused residual add and ``MuseGlimmerRMSNorm``
   (opt-out via ``HALO_FUSED_MUSE_GLIMMER_RMSNORM=0``).
3. Fused Triton weightless Q/K RMSNorm + query ``qk_scale_factor`` + optional RoPE + transpose
   (opt-out via ``HALO_FUSED_MUSE_GLIMMER_QK_ROPE=0``).
4. Fused Triton attention output gate ``attn_out * sigmoid(gate)`` (opt-out via ``HALO_FUSED_MUSE_GLIMMER_ATTN_GATE=0``)
   and K01 fused SwiGLU MLP (opt-out via ``HALO_FUSED_GLU=0``).
5. Step-1-probed HBM-aware selective activation checkpointing (``THM-G1``) on ``MuseGlimmerTextModel``
   (opt-out via ``HALO_MUSE_GLIMMER_SELECTIVE_GC=0``).
6. Load-time Triton kernel warm-up via :func:`register_kernel_warmup`.
"""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_glimmer_modeling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep

from halo.kernels.fused_glu import fused_glu_enabled, resolve_fused_glu_mul
from halo.kernels.fused_lora import (
    fused_lora_enabled,
    philox_dropout_lora_a_fwd,
    philox_dropout_lora_da,
    philox_dropout_lora_dx_add_,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer_attn_gate import fused_sigmoid_gate_mul
from halo.kernels.muse_glimmer_qk_norm_rope import (
    fused_muse_glimmer_qk_norm_rope,
    fused_muse_glimmer_qk_norm_rope_enabled,
)
from halo.kernels.muse_glimmer_rmsnorm import (
    fused_muse_glimmer_rmsnorm,
    fused_muse_glimmer_rmsnorm_enabled,
)
from halo.kernels.softcap_linear_ce import (
    _triton_interpret_enabled,
    softcap_linear_ce_enabled,
    zero_sync_softcap_linear_ce,
)
from halo.models.families.muse_glimmer_lora import fused_lora_linear, fused_multi_lora_linear
from halo.models.families.muse_glimmer_selective_gc import selective_gc_text_model_forward
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

logger = logging.getLogger(__name__)

# Saved originals for parity tests and fallback.
UPSTREAM_RMS_NORM_FORWARD = muse_glimmer_modeling.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MLP_FORWARD = muse_glimmer_modeling.MuseGlimmerTextMLP.forward
UPSTREAM_ATTENTION_FORWARD = muse_glimmer_modeling.MuseGlimmerTextAttention.forward
UPSTREAM_DECODER_LAYER_FORWARD = muse_glimmer_modeling.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_TEXT_MODEL_FORWARD = muse_glimmer_modeling.MuseGlimmerTextModel.forward
UPSTREAM_CONDITIONAL_GEN_FORWARD = muse_glimmer_modeling.MuseGlimmerForConditionalGeneration.forward

_GLU_COMBINE_ATTR = "_halo_muse_glimmer_glu_combine"
_UNRESOLVED = object()
_UNSUPPORTED_FUSED_CE_KWARGS = ("use_token_scaling", "label_smoothing", "lse_square_scale", "ce_weight", "return_z_loss")


def _is_plain_tensor(t: torch.Tensor) -> bool:
    return type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor)


def _is_unhooked_module(module: nn.Module) -> bool:
    return (
        not hasattr(module, "_fsdp_state")
        and not type(module).__name__.startswith("FSDP")
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not module._backward_hooks
        and not getattr(module, "_backward_pre_hooks", None)
    )


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    weight = self.weight if getattr(self, "with_scale", True) else None
    if (hidden_states.is_cuda or _triton_interpret_enabled()) and fused_muse_glimmer_rmsnorm_enabled():
        return fused_muse_glimmer_rmsnorm(hidden_states, weight, self.eps, offset=0.0)
    return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if (x.is_cuda or _triton_interpret_enabled()) and fused_muse_glimmer_rmsnorm_enabled():
        return fused_muse_glimmer_rmsnorm(x, self.weight, self.eps, offset=1.0)
    return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, x)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    gate, up = fused_multi_lora_linear((self.gate_proj, self.up_proj), x)
    if gate.is_cuda and fused_glu_enabled() and _is_plain_tensor(gate) and _is_plain_tensor(up):
        combine = getattr(self, _GLU_COMBINE_ATTR, _UNRESOLVED)
        if combine is _UNRESOLVED:
            combine = resolve_fused_glu_mul(getattr(self, "act_fn", None))
            setattr(self, _GLU_COMBINE_ATTR, combine)
        if combine is not None:
            return fused_lora_linear(self.down_proj, combine(gate, up))
    return fused_lora_linear(self.down_proj, self.act_fn(gate) * up)


@takes_legacy_cache_names
def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q_lin, k_lin, v_lin = fused_multi_lora_linear((self.q_proj, self.k_proj, self.v_proj), hidden_states)
    q_raw = q_lin.view(hidden_shape)
    k_raw = k_lin.view(hidden_shape)
    value_states = v_lin.view(hidden_shape).transpose(1, 2)

    can_fuse_qk = (
        fused_muse_glimmer_qk_norm_rope_enabled()
        and (q_raw.is_cuda or _triton_interpret_enabled())
        and type(self.qk_norm) is muse_glimmer_modeling.MuseGlimmerRMSNorm
        and not getattr(self.qk_norm, "with_scale", True)
        and _is_unhooked_module(self.qk_norm)
    )
    if can_fuse_qk:
        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        query_states, key_states = fused_muse_glimmer_qk_norm_rope(
            q_raw,
            k_raw,
            cos,
            sin,
            eps=self.qk_norm.eps,
            q_scale=self.qk_scale_factor,
        )
    else:
        query_states = self.qk_norm(q_raw.transpose(1, 2)) * self.qk_scale_factor
        key_states = self.qk_norm(k_raw.transpose(1, 2))
        if position_embeddings is not None:
            cos, sin = position_embeddings
            query_states, key_states = muse_glimmer_modeling.apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, muse_glimmer_modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    gate = self.gate_proj(hidden_states)
    attn_output = fused_sigmoid_gate_mul(attn_output, gate)
    attn_output = fused_lora_linear(self.o_proj, attn_output)
    return attn_output, attn_weights


def _post_norm_residual_add(norm_module: nn.Module, hidden_states: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    if (
        (hidden_states.is_cuda or _triton_interpret_enabled())
        and fused_muse_glimmer_rmsnorm_enabled()
        and type(norm_module) is muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm
        and _is_unhooked_module(norm_module)
        and _is_plain_tensor(norm_module.weight)
    ):
        return fused_muse_glimmer_rmsnorm(
            hidden_states, norm_module.weight, norm_module.eps, offset=1.0, residual=residual
        )
    return residual + norm_module(hidden_states)


@takes_legacy_cache_names
def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    hidden_states = _post_norm_residual_add(self.post_attention_layernorm, hidden_states, residual)

    residual = hidden_states
    hidden_states = self.pre_feedforward_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = _post_norm_residual_add(self.post_feedforward_layernorm, hidden_states, residual)
    return hidden_states


def _can_use_fused_lm_head(model: nn.Module, hidden_states: torch.Tensor, kwargs: dict) -> bool:
    head = getattr(model, "lm_head", None)
    if (
        not isinstance(head, nn.Linear)
        or type(head).forward is not nn.Linear.forward
        or hasattr(head, "base_layer")
        or hasattr(head, "modules_to_save")
        or not _is_unhooked_module(head)
        or not _is_plain_tensor(head.weight)
        or (head.bias is not None and not _is_plain_tensor(head.bias))
        or not _is_plain_tensor(hidden_states)
    ):
        return False
    for flag in _UNSUPPORTED_FUSED_CE_KWARGS:
        val = kwargs.get(flag)
        if val not in (None, False, 0, 0.0):
            return False
    return True


def _build_conditional_gen_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        skip_logits = kwargs.get("skip_logits")
        has_labels = labels is not None or shift_labels is not None

        # Only engage unconditional fused SoftcapLinearCE when enabled, labels are present, and caller hasn't
        # explicitly asked for materialized logits (skip_logits=False) or tuple return. On CPU without explicit
        # skip_logits=True, preserve stock logits so CPU equivalence tests inspecting outputs.logits stay unaffected.
        want_fused = (
            softcap_linear_ce_enabled()
            and has_labels
            and skip_logits is not False
            and kwargs.get("return_dict") is not False
            and (skip_logits is True or self.training)
        )
        if not want_fused:
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        # Pop fused-only kwargs before forwarding into self.model.
        backbone_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in ("shift_labels", "skip_logits", "return_token_accuracy", "num_items_in_batch", "ignore_index")
        }
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **backbone_kwargs,
        )

        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        use_fused_now = (
            (hidden_states.is_cuda or _triton_interpret_enabled() or skip_logits is True)
            and _can_use_fused_lm_head(self, hidden_states, kwargs)
        )
        if use_fused_now:
            text_cfg = self.config.text_config
            loss, token_accuracy = zero_sync_softcap_linear_ce(
                hidden_states=hidden_states,
                lm_head_weight=self.lm_head.weight,
                labels=labels,
                shift_labels=shift_labels,
                bias=self.lm_head.bias,
                logit_scale=getattr(text_cfg, "output_multiplier", None),
                softcap=getattr(text_cfg, "final_logit_softcapping", None),
                ignore_index=kwargs.get("ignore_index", LABEL_IGNORE_INDEX),
                num_items_in_batch=kwargs.get("num_items_in_batch"),
                return_token_accuracy=True,
            )
            result = muse_glimmer_modeling.MuseGlimmerCausalLMOutputWithPast(
                loss=loss,
                logits=None,
                cache=outputs.cache,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_outputs=outputs.image_outputs,
                video_outputs=outputs.video_outputs,
            )
            result["token_accuracy"] = token_accuracy
            return result

        # Fallback: compute stock softcapped logits and loss without re-running the backbone.
        text_cfg = self.config.text_config
        logits = self.lm_head(hidden_states)
        logits = logits * text_cfg.output_multiplier
        logits = logits / text_cfg.final_logit_softcapping
        logits = torch.tanh(logits)
        logits = logits * text_cfg.final_logit_softcapping

        loss = None
        if labels is not None or shift_labels is not None:
            loss_kwargs = {k: v for k, v in kwargs.items() if k not in ("skip_logits", "return_token_accuracy")}
            loss = self.loss_function(logits, labels, text_cfg.vocab_size, **loss_kwargs)

        return muse_glimmer_modeling.MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )

    forward._muse_glimmer_fused_lce_patched = True
    return forward


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Rank-local load-time warmup of Muse Glimmer Triton kernels (forward + backward) so step 1 has zero JIT spike."""
    base = base_transformers_model(model)
    cfg = getattr(base, "config", None)
    if cfg is None:
        return
    text_cfg = getattr(cfg, "text_config", cfg)
    if getattr(text_cfg, "model_type", None) not in ("muse_glimmer", "muse_glimmer_text"):
        return

    param = next(base.parameters(), None)
    if param is None or not param.is_cuda:
        return
    device = param.device
    dtype = param.dtype if param.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    hidden_size = int(getattr(text_cfg, "hidden_size", 6656))
    num_heads = int(getattr(text_cfg, "num_attention_heads", 32))
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", 2))
    head_dim = int(getattr(text_cfg, "head_dim", hidden_size // max(num_heads, 1)))
    intermediate_size = int(getattr(text_cfg, "intermediate_size", hidden_size * 3))
    eps = float(getattr(text_cfg, "rms_norm_eps", 1e-5))
    q_scale = float(getattr(text_cfg, "qk_scale_factor", 3.87))

    try:
        # 1. Warm centered RMSNorm (+ residual) and plain RMSNorm (F+B) at exact hidden_size.
        if fused_muse_glimmer_rmsnorm_enabled():
            x = torch.randn(2, 16, hidden_size, device=device, dtype=dtype, requires_grad=True)
            w = torch.zeros(hidden_size, device=device, dtype=dtype)
            res = torch.randn_like(x, requires_grad=True)
            y1 = fused_muse_glimmer_rmsnorm(x, w, eps, offset=1.0)
            y2 = fused_muse_glimmer_rmsnorm(y1, w, eps, offset=1.0, residual=res)
            y3 = fused_muse_glimmer_rmsnorm(y2, w, eps, offset=0.0)
            y3.sum().backward()

        # 2. Warm QK-Norm + q_scale + RoPE & NoPE (F+B) at exact head geometry.
        if fused_muse_glimmer_qk_norm_rope_enabled():
            q = torch.randn(1, 16, num_heads, head_dim, device=device, dtype=dtype, requires_grad=True)
            k = torch.randn(1, 16, num_kv_heads, head_dim, device=device, dtype=dtype, requires_grad=True)
            cos = torch.ones(1, 16, head_dim, device=device, dtype=dtype)
            sin = torch.zeros(1, 16, head_dim, device=device, dtype=dtype)
            oq, ok = fused_muse_glimmer_qk_norm_rope(q, k, cos, sin, eps=eps, q_scale=q_scale)
            (oq.sum() + ok.sum()).backward()
            q2 = q.detach().requires_grad_(True)
            k2 = k.detach().requires_grad_(True)
            oq2, ok2 = fused_muse_glimmer_qk_norm_rope(q2, k2, None, None, eps=eps, q_scale=q_scale)
            (oq2.sum() + ok2.sum()).backward()

        # 3. Warm attention output gate (F+B).
        a = torch.randn(1, 16, num_heads * head_dim, device=device, dtype=dtype, requires_grad=True)
        g = torch.randn(1, 16, num_heads * head_dim, device=device, dtype=dtype, requires_grad=True)
        fused_sigmoid_gate_mul(a, g).sum().backward()

        # 4. Warm K01 SwiGLU MLP (F+B) at exact intermediate_size.
        if fused_glu_enabled():
            combine = resolve_fused_glu_mul(nn.SiLU())
            if combine is not None:
                mg = torch.randn(1, 16, intermediate_size, device=device, dtype=dtype, requires_grad=True)
                mu = torch.randn(1, 16, intermediate_size, device=device, dtype=dtype, requires_grad=True)
                combine(mg, mu).sum().backward()

        # 5. Warm fused Philox-dropout LoRA kernels for the model's LoRA rank & projection input widths.
        if fused_lora_enabled():
            lora_ranks: set[int] = set()
            for mod in base.modules():
                lora_a_dict = getattr(mod, "lora_A", None)
                if lora_a_dict:
                    for adapter_mod in lora_a_dict.values():
                        if isinstance(adapter_mod, nn.Linear) and adapter_mod.weight.ndim == 2:
                            lora_ranks.add(int(adapter_mod.weight.shape[0]))
                            break
            for r_dim in lora_ranks:
                for k_dim in sorted({hidden_size, num_heads * head_dim, intermediate_size}):
                    lx = torch.randn(32, k_dim, device=device, dtype=dtype)
                    la = torch.randn(r_dim, k_dim, device=device, dtype=dtype)
                    ldh = torch.randn(32, r_dim, device=device, dtype=dtype)
                    philox_dropout_lora_a_fwd(lx, la, 1, 0.05)
                    philox_dropout_lora_da(ldh, lx, 1, 0.05)
                    philox_dropout_lora_dx_add_(lx, ldh, la, 1, 0.05)

        # 6. Warm SoftcapLinearCE (F+B, small V to keep warmup HBM negligible; kernels keep V unspecialized).
        if softcap_linear_ce_enabled():
            hx = torch.randn(1, 32, hidden_size, device=device, dtype=dtype, requires_grad=True)
            hw = torch.randn(256, hidden_size, device=device, dtype=dtype)
            lbl = torch.randint(0, 256, (1, 32), device=device, dtype=torch.long)
            loss, _ = zero_sync_softcap_linear_ce(
                hx,
                hw,
                labels=lbl,
                logit_scale=getattr(text_cfg, "output_multiplier", None),
                softcap=getattr(text_cfg, "final_logit_softcapping", None),
                return_token_accuracy=True,
            )
            loss.backward()
    except Exception:
        logger.debug("Muse Glimmer kernel warmup skipped", exc_info=True)


def apply_muse_glimmer_patches() -> None:
    """Install all default-on Muse Glimmer fused kernels and selective GC. Idempotent."""
    rms_norm = muse_glimmer_modeling.MuseGlimmerRMSNorm
    centered_norm = muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm
    mlp = muse_glimmer_modeling.MuseGlimmerTextMLP
    attn = muse_glimmer_modeling.MuseGlimmerTextAttention
    decoder_layer = muse_glimmer_modeling.MuseGlimmerTextDecoderLayer
    text_model = muse_glimmer_modeling.MuseGlimmerTextModel
    cond_gen = muse_glimmer_modeling.MuseGlimmerForConditionalGeneration

    if rms_norm.forward is not _rms_norm_forward:
        verify_upstream_parameters(rms_norm.forward, ("self", "hidden_states"), "_rms_norm_forward")
        patch_layer_forward(rms_norm, _rms_norm_forward)

    if centered_norm.forward is not _centered_rms_norm_forward:
        verify_upstream_parameters(centered_norm.forward, ("self", "x"), "_centered_rms_norm_forward")
        patch_layer_forward(centered_norm, _centered_rms_norm_forward)

    if mlp.forward is not _mlp_forward:
        verify_upstream_parameters(mlp.forward, ("self", "x"), "_mlp_forward")
        patch_layer_forward(mlp, _mlp_forward)

    if attn.forward is not _attention_forward:
        verify_upstream_parameters(
            attn.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
            "_attention_forward",
        )
        patch_layer_forward(attn, _attention_forward)

    if decoder_layer.forward is not _decoder_layer_forward:
        verify_upstream_parameters(
            decoder_layer.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
            "_decoder_layer_forward",
        )
        patch_layer_forward(decoder_layer, _decoder_layer_forward)

    if not getattr(text_model.forward, "_muse_glimmer_selective_gc_patched", False):
        verify_upstream_parameters(
            text_model.forward,
            ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
            "selective_gc_text_model_forward",
        )
        wrapped_text_forward = selective_gc_text_model_forward(text_model.forward)
        wrapped_text_forward._muse_glimmer_selective_gc_patched = True
        patch_layer_forward(text_model, wrapped_text_forward)

    if not getattr(cond_gen.forward, "_muse_glimmer_fused_lce_patched", False):
        wrapped_cond_forward = _build_conditional_gen_forward(cond_gen.forward)
        patch_layer_forward(cond_gen, wrapped_cond_forward)

    register_kernel_warmup(warm_muse_glimmer_kernels)
