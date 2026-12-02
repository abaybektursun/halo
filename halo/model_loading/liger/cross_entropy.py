"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import dataclasses
import functools
import inspect
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model import output_classes as liger_output_classes
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.kernels.softcap_linear_ce import zero_sync_softcap_linear_ce
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


_LOSS_KWARG_NAMES = frozenset({"num_items_in_batch", "ignore_index"})


def _loss_function_kwargs(loss_fn: Callable, kwargs: dict) -> dict:
    """Strip backbone and Liger-only flags so only loss kwargs reach ``self.loss_function``."""
    try:
        params = inspect.signature(loss_fn).parameters
    except (TypeError, ValueError):
        return {k: v for k, v in kwargs.items() if k in _LOSS_KWARG_NAMES}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        allowed = {name for name, p in params.items() if p.kind != inspect.Parameter.VAR_KEYWORD} | _LOSS_KWARG_NAMES
    else:
        allowed = set(params)
    allowed -= {"logits", "labels", "shift_labels", "vocab_size"}
    return {k: v for k, v in kwargs.items() if k in allowed}


def _fused_causal_lm_loss(
    model: nn.Module, transform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, folding any logit scale inside the kernel."""
    head = model.lm_head
    if (
        not isinstance(head, nn.Linear)
        or type(head).forward is not nn.Linear.forward
        or hasattr(head, "base_layer")
        or hasattr(head, "modules_to_save")
    ):
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__}.lm_head is a {type(head).__name__} (e.g. a PEFT-wrapped or custom "
            f"output head), whose adapter delta or custom forward the fused kernel would silently drop. "
            f"Set fused_linear_cross_entropy: false."
        )
    if getattr(head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.softcap is not None or transform.vocab_size is not None:
        if kwargs.get("use_token_scaling"):
            raise NotImplementedError(
                f"Softcap/truncated fused linear cross-entropy on {type(model).__name__} does not support "
                "use_token_scaling (DFT loss). Set loss_type: nll or fused_linear_cross_entropy: false."
            )
        if kwargs.get("label_smoothing", 0.0):
            raise NotImplementedError(
                f"Softcap/truncated fused linear cross-entropy on {type(model).__name__} does not support "
                f"label_smoothing={kwargs['label_smoothing']!r}. Set label_smoothing_factor: 0 or "
                "fused_linear_cross_entropy: false."
            )
        if kwargs.get("lse_square_scale", 0.0):
            raise NotImplementedError(
                f"Softcap/truncated fused linear cross-entropy on {type(model).__name__} does not support "
                f"lse_square_scale={kwargs['lse_square_scale']!r}. Set fused_linear_cross_entropy: false."
            )
        if kwargs.get("ce_weight") is not None or kwargs.get("return_z_loss"):
            raise NotImplementedError(
                f"Softcap/truncated fused linear cross-entropy on {type(model).__name__} does not support "
                "ce_weight or return_z_loss. Set fused_linear_cross_entropy: false."
            )
        return zero_sync_softcap_linear_ce(
            hidden_states=fused_hidden_states,
            lm_head_weight=head.weight,
            labels=labels,
            shift_labels=shift_labels,
            logit_scale=transform.logit_scale,
            softcap=transform.softcap,
            vocab_size=transform.vocab_size,
            ignore_index=kwargs.get("ignore_index", LABEL_IGNORE_INDEX),
            num_items_in_batch=kwargs.get("num_items_in_batch"),
            return_token_accuracy=bool(kwargs.get("return_token_accuracy", False)),
        )
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def _score_kept_hidden_states(
    model: nn.Module,
    transform: HeadTransform,
    kept_hidden_states: torch.Tensor,
    labels,
    shift_labels,
    *,
    skip_logits: bool,
    fp32_logits: bool,
    kwargs: dict,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    logits = loss = token_accuracy = None
    if skip_logits:
        loss, token_accuracy = _fused_causal_lm_loss(
            model, transform, kept_hidden_states, labels, shift_labels, kwargs
        )
    else:
        logits = transform.project(model.lm_head, kept_hidden_states)
        if fp32_logits:
            logits = logits.float()
        if labels is not None or shift_labels is not None:
            loss = model.loss_function(
                logits=logits,
                labels=labels,
                shift_labels=shift_labels,
                vocab_size=logits.shape[-1],
                **_loss_function_kwargs(model.loss_function, kwargs),
            )
    return logits, loss, token_accuracy


def _build_muse_glimmer_output(
    outputs,
    cache_name: str,
    *,
    loss: torch.Tensor | None,
    logits: torch.Tensor | None,
    token_accuracy: torch.Tensor | None,
):
    """Build ``LigerMuseGlimmerCausalLMOutputWithPast``, preserving multimodal encoder outputs and ``token_accuracy``."""
    output_cls = getattr(liger_output_classes, "LigerMuseGlimmerCausalLMOutputWithPast", None)
    if output_cls is None:
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )
    image_outputs = getattr(outputs, "image_outputs", None)
    video_outputs = getattr(outputs, "video_outputs", None)
    output_fields = {f.name for f in dataclasses.fields(output_cls)}
    cache_field = "cache" if "cache" in output_fields else "past_key_values"
    out_kwargs: dict[str, Any] = {
        "loss": loss,
        "logits": logits,
        cache_field: getattr(outputs, cache_name),
        "hidden_states": outputs.hidden_states,
        "attentions": outputs.attentions,
        "token_accuracy": token_accuracy,
    }
    if "image_outputs" in output_fields:
        out_kwargs["image_outputs"] = image_outputs
    if "video_outputs" in output_fields:
        out_kwargs["video_outputs"] = video_outputs
    if "image_hidden_states" in output_fields:
        if image_outputs is not None:
            image_hidden_states = getattr(image_outputs, "pooler_output", None)
        elif isinstance(getattr(type(outputs), "image_hidden_states", None), property):
            image_hidden_states = None
        else:
            image_hidden_states = getattr(outputs, "image_hidden_states", None)
        out_kwargs["image_hidden_states"] = image_hidden_states
    return output_cls(**out_kwargs)


def build_lce_forward(
    router_aux_loss_in_head: bool = False,
    fp32_logits: bool = False,
    *,
    causal_lm_class: str | None = None,
) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``); a softcap or vocabulary cut routes through :func:`zero_sync_softcap_linear_ce`.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one."""
    if causal_lm_class == "MuseGlimmerForConditionalGeneration":

        @takes_legacy_cache_names
        def muse_glimmer_lce_forward(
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
            skip_logits: bool | None = None,
            **kwargs,
        ):
            shift_labels = kwargs.pop("shift_labels", None)
            explicit_router_logits = kwargs.pop("output_router_logits", None)
            skip_logits, transform = _resolve_fused_scoring(
                self, skip_logits, labels is not None or shift_labels is not None
            )
            router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
            if router_logits_flag is not None:
                kwargs["output_router_logits"] = router_logits_flag

            cache_name = resolve_cache_name(self.model.forward)
            outputs = self.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                mm_encoder_outputs=mm_encoder_outputs,
                **{cache_name: cache},
                **kwargs,
            )

            slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
            logits, loss, token_accuracy = _score_kept_hidden_states(
                self,
                transform,
                kept_hidden_states,
                labels,
                shift_labels,
                skip_logits=skip_logits,
                fp32_logits=fp32_logits,
                kwargs=kwargs,
            )
            return _build_muse_glimmer_output(
                outputs, cache_name, loss=loss, logits=logits, token_accuracy=token_accuracy
            )

        return muse_glimmer_lce_forward

    @takes_legacy_cache_names
    def lce_forward(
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
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits, loss, token_accuracy = _score_kept_hidden_states(
            self,
            transform,
            kept_hidden_states,
            labels,
            shift_labels,
            skip_logits=skip_logits,
            fp32_logits=fp32_logits,
            kwargs=kwargs,
        )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
