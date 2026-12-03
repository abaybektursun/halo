"""Native grouped LoRA on EP expert weights: adapters, their checkpoint gather and load, and disabling them."""

from __future__ import annotations

import contextlib
import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.checkpoint.adapters import adapter_layout_mismatch, expert_lora_checkpoint_keys
from halo.distributed.expert_parallel.config import EPConfig
from halo.kernels.adapter_pack import pack_expert_checkpoint_adapters_gpu, pack_expert_wire_adapters_gpu
from halo.kernels.grouped_mm import GROUPED_MM_STRIDE_ALIGNMENT_BYTES
from halo.models.moe.expert_lora_spec import EXPERT_LORA_SUFFIXES
from halo.runtime.collectives import all_gather_cat
from halo.runtime.consensus import reject_across_ranks
from halo.runtime.dtensor import copy_full_tensor, materialize_dtensor
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The adapter GEMMs run at the activation dtype (``_expert_proj`` casts lora_A/B to ``out_dtype``), bf16 at
# the narrowest whatever the experts are stored in, so the rank has to span the stride at bf16.
EXPERT_LORA_RANK_MULTIPLE = GROUPED_MM_STRIDE_ALIGNMENT_BYTES // torch.bfloat16.itemsize


@dataclass(frozen=True)
class ExpertLoraTarget:
    """An adaptable expert weight: its name, ``[E, K, N]`` shape, the dtype and device its adapters take, and the base
    parameter the adapters freeze (None for a base that is no parameter)."""

    name: str
    shape: tuple[int, int, int]
    dtype: torch.dtype
    device: torch.device
    base: nn.Parameter | None = None


class EPExpertLoraMixin:
    """Native grouped LoRA: ``W [E,K,N]`` gains ``_lora_A [E,K,r]`` and ``_lora_B [E,r,N]`` and its base freezes."""

    ep_config: EPConfig
    expert_start: int
    expert_end: int
    _expert_lora_attrs: frozenset[str]

    def _init_expert_lora(self) -> None:
        """Register ``{attr}_lora_A``/``_lora_B`` (kaiming A, zero B: initial delta 0) on each 3-D expert
        weight the spec adapts, read off the live layout, and freeze those bases."""
        spec = self.ep_config.expert_lora
        if spec is None:
            return

        self.expert_lora_scaling = spec.scaling
        self.expert_lora_dropout = nn.Dropout(spec.dropout) if spec.dropout > 0 else nn.Identity()

        adapted: list[str] = []
        for target in self._expert_lora_targets():
            if not spec.adapts(target.name):
                continue
            if spec.r % EXPERT_LORA_RANK_MULTIPLE:
                raise ValueError(
                    f"lora_r={spec.r} cannot adapt the expert weight {target.name!r}: the grouped GEMM contracts over "
                    f"the adapter's rank dimension and reads it as a stride spanning a multiple of "
                    f"{GROUPED_MM_STRIDE_ALIGNMENT_BYTES} bytes at the bf16 the adapters run in at the narrowest — "
                    f"use a multiple of {EXPERT_LORA_RANK_MULTIPLE}."
                )
            num_local, k, n = target.shape
            lora_a = nn.Parameter(torch.empty(num_local, k, spec.r, dtype=target.dtype, device=target.device))
            lora_b = nn.Parameter(torch.zeros(num_local, spec.r, n, dtype=target.dtype, device=target.device))
            # 1/sqrt(K) reproduces PEFT's 2-D kaiming_uniform_(a=sqrt(5)); handing torch the 3-D [E, K, r]
            # tensor would fold r into fan_in, warming expert adapters at a different scale than attention.
            bound = 1.0 / math.sqrt(k)
            nn.init.uniform_(lora_a, -bound, bound)
            setattr(self, f"{target.name}_lora_A", lora_a)
            setattr(self, f"{target.name}_lora_B", lora_b)
            if target.base is not None:
                target.base.requires_grad_(False)
            adapted.append(target.name)

        self._expert_lora_attrs = frozenset(adapted)
        if adapted and is_global_main_process():
            logger.info(
                f"{type(self).__name__}: native grouped-LoRA on experts "
                f"(r={spec.r}, alpha={spec.alpha}, dropout={spec.dropout}, rslora={spec.use_rslora}, "
                f"scaling={spec.scaling:.4g}, projections={sorted(adapted)})"
            )

    def _expert_lora_targets(self) -> Iterator[ExpertLoraTarget]:
        """The 3-D matmul-convention ``[E, K, N]`` expert weights an adapter can sit on, by default the expert
        parameters; a layer whose frozen base is no parameter (a quantized bank) names its own."""
        for name, param in self.expert_named_params():
            if param.dim() == 3:
                yield ExpertLoraTarget(name, tuple(param.shape), param.dtype, param.device, base=param)

    @property
    def has_expert_lora(self) -> bool:
        """Whether adapters were built: the config can request projections the live layout lacks."""
        return bool(self._expert_lora_attrs)

    def _expert_lora_slots(self) -> Iterator[tuple[str, str]]:
        """``(attribute, checkpoint key)`` of each adapter. Sorted: the gathers and DTensor copies over them are
        collectives, and frozenset order varies per process."""
        for attr in sorted(self._expert_lora_attrs):
            for suffix, key in zip(EXPERT_LORA_SUFFIXES, expert_lora_checkpoint_keys(attr), strict=True):
                yield f"{attr}{suffix}", key

    def expert_lora_named_params(self) -> list:
        return [(name, getattr(self, name)) for name, _ in self._expert_lora_slots()]

    def gather_expert_lora_state_dict(self, *, retain: bool = True) -> dict:
        """COLLECTIVE over the dispatch-EP group: this layer's adapters at the full expert count, keyed
        ``experts.<attr>.lora_{A,B}``; ``{}`` without adapters or ``retain``. Never ETP-sharded, since
        ``ParallelismConfig`` rejects expert LoRA under expert TP."""
        state: dict[str, torch.Tensor] = {}
        for name, key in self._expert_lora_slots():
            adapter = materialize_dtensor(getattr(self, name).data)
            adapter = all_gather_cat(adapter, 0, self.ep_config.dispatch_ep_group, self.ep_config.ep_size)
            if retain:
                state[key] = adapter.contiguous().cpu()
        return state

    def expert_lora_checkpoint_shapes(self) -> dict[str, tuple[int, ...]]:
        """The key and shape :meth:`gather_expert_lora_state_dict` saves each adapter under: the live (global, for an
        FSDP2 DTensor) shape, its expert dim concatenated across the dispatch-EP group."""
        shapes = {}
        for name, key in self._expert_lora_slots():
            experts, *rest = getattr(self, name).shape
            shapes[key] = (experts * self.ep_config.ep_size, *rest)
        return shapes

    def load_expert_lora_state_dict(self, layer_state: dict) -> None:
        """Load :meth:`gather_expert_lora_state_dict`'s output into the live adapters, slicing this rank's experts.
        COLLECTIVE where the adapters are FSDP2 DTensors (ep1 with ``fsdp_shard_ep1_experts``)."""
        for name, key in self._expert_lora_slots():
            copy_full_tensor(getattr(self, name), layer_state[key][self.expert_start : self.expert_end])


def expert_lora_layers(model: nn.Module) -> list[tuple[str, EPExpertLoraMixin]]:
    return [(name, m) for name, m in model.named_modules() if isinstance(m, EPExpertLoraMixin) and m.has_expert_lora]


def model_has_expert_lora(model: nn.Module) -> bool:
    return bool(expert_lora_layers(model))


def _coalesce_local_expert_loras(model: nn.Module):
    """Collect materialized local expert LoRA tensors on every rank in layer/slot order for batched EP gather."""
    collected: list[tuple[str, str, torch.Tensor, object, int]] = []
    for layer_name, layer in expert_lora_layers(model):
        ep_group, ep_size = layer.ep_config.dispatch_ep_group, layer.ep_config.ep_size
        for attr_name, ckpt_key in layer._expert_lora_slots():
            local = materialize_dtensor(getattr(layer, attr_name).data).detach()
            collected.append((f"{layer_name}.{ckpt_key}", local, ep_group, ep_size))
    return collected


def _gather_coalesced_expert_ranks(
    collected: list[tuple[str, torch.Tensor, object, int]],
) -> tuple[list[tuple[str, tuple[int, ...], list[torch.Tensor]]], int, torch.dtype, torch.device] | None:
    """Perform a single ``all_gather_into_tensor`` over contiguous CUDA expert LoRA buffers when uniform."""
    if not collected:
        return None
    _, first, ep_group, ep_size = collected[0]
    device, dtype = first.device, first.dtype
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    if any(
        t.device != device or t.dtype != dtype or grp is not ep_group or sz != ep_size for _, t, grp, sz in collected
    ):
        return None
    contiguous = [t if t.is_contiguous() else t.contiguous() for _, t, _, _ in collected]
    if ep_size > 1:
        if not dist.is_initialized():
            return None
        local_flat = (
            torch.cat([t.reshape(-1) for t in contiguous]) if len(contiguous) > 1 else contiguous[0].reshape(-1)
        )
        gathered = torch.empty((ep_size, local_flat.numel()), dtype=dtype, device=device)
        dist.all_gather_into_tensor(gathered, local_flat, group=ep_group)
        per_tensor: list[tuple[str, tuple[int, ...], list[torch.Tensor]]] = []
        off = 0
        for (full_key, _, _, _), t in zip(collected, contiguous, strict=True):
            n = t.numel()
            shape = tuple(t.shape)
            per_tensor.append((full_key, shape, [gathered[r, off : off + n].view(shape) for r in range(ep_size)]))
            off += n
        return per_tensor, ep_size, dtype, device
    per_tensor = [(k, tuple(t.shape), [t]) for (k, _, _, _), t in zip(collected, contiguous, strict=True)]
    return per_tensor, 1, dtype, device


def gather_expert_lora_adapters(model: nn.Module, *, retain: bool = True) -> dict[str, torch.Tensor]:
    """COLLECTIVE. Every EP layer's expert adapters on CPU via coalesced GPU gather + one pinned DMA on CUDA;
    ``retain=False`` joins every gather and keeps nothing."""
    collected = _coalesce_local_expert_loras(model)
    if not collected:
        return {}
    # Note: _coalesce_local_expert_loras has already run materialize_dtensor collectives for every slot.
    first_key, first_t, ep_group, ep_size = collected[0]
    if (
        first_t.device.type == "cuda"
        and first_t.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and all(
            t.device == first_t.device and t.dtype == first_t.dtype and grp is ep_group and sz == ep_size
            for _, t, grp, sz in collected
        )
        and (ep_size == 1 or dist.is_initialized())
    ):
        coalesced = _gather_coalesced_expert_ranks(collected)
        if not retain or coalesced is None:
            return {}
        per_tensor, ep_sz, dt, dev = coalesced
        return pack_expert_checkpoint_adapters_gpu(per_tensor, ep_size=ep_sz, dtype=dt, device=dev)

    adapters: dict[str, torch.Tensor] = {}
    for full_key, local, ep_group_i, ep_size_i in collected:
        gathered = all_gather_cat(local, 0, ep_group_i, ep_size_i)
        if retain:
            adapters[full_key] = gathered.contiguous().cpu()
    return adapters


def gather_and_pack_expert_wire_adapters(
    model: nn.Module,
    *,
    scaling: float,
    respell,
    retain: bool = True,
) -> dict[str, torch.Tensor] | None:
    """COLLECTIVE. Gather and directly transform CUDA expert LoRA adapters into wire layout on GPU + 1 pinned DMA.

    Returns ``None`` on CPU or unsupported layouts so callers take the generic CPU wire fallback cleanly.
    """
    collected = _coalesce_local_expert_loras(model)
    if not collected:
        return {}
    if collected[0][1].device.type != "cuda":
        return None
    # Check projection symmetry before collectives/retain so every rank takes or skips the fallback together.
    if any(
        k.partition(".experts.")[2].split(".lora_")[0] not in ("gate_up_proj", "down_proj") for k, _, _, _ in collected
    ):
        return None
    coalesced = _gather_coalesced_expert_ranks(collected)
    if coalesced is None:
        return None
    if not retain:
        return {}
    per_tensor, ep_sz, _, dev = coalesced
    wire_specs: list[tuple[str, str, str, tuple[int, ...], list[torch.Tensor]]] = []
    for full_key, local_shape, rank_tensors in per_tensor:
        layer_path, _, rest = full_key.partition(".experts.")
        attr, side = rest.split(".lora_")
        hub_layer = respell(layer_path)
        if hub_layer is None:
            raise ValueError(
                f"The expert layer {layer_path!r} has no hub spelling the engine could load its adapters under."
            )
        weight = "w13_weight" if attr == "gate_up_proj" else "w2_weight"
        wire_key = f"base_model.model.{hub_layer}.experts.{weight}.lora_{side}.weight"
        wire_specs.append((wire_key, attr, side, local_shape, rank_tensors))
    return pack_expert_wire_adapters_gpu(wire_specs, scaling, ep_size=ep_sz, device=dev)


def expert_lora_checkpoint_shapes(model: nn.Module) -> dict[str, tuple[int, ...]]:
    return {
        f"{layer_name}.{key}": shape
        for layer_name, layer in expert_lora_layers(model)
        for key, shape in layer.expert_lora_checkpoint_shapes().items()
    }


def load_expert_lora_adapters(model: nn.Module, adapter_state: dict[str, torch.Tensor]) -> None:
    """COLLECTIVE. Load :func:`gather_expert_lora_adapters`' output. Every rank first matches ``adapter_state`` to the
    live adapters and the verdicts are joined, so a mismatched tensor raises on every rank before any copy: a short
    read would resume adapters from zero-init, and a saved delta no layer takes would be discarded."""
    mismatch = adapter_layout_mismatch(adapter_state, expert_lora_checkpoint_shapes(model))
    reject_across_ranks(
        mismatch
        and (
            f"The expert-LoRA adapters saved do not match the ones this model builds: {mismatch}. Resume with the "
            f"run's expert configuration (EP / grouped GEMM on, the same expert projections in lora_target_modules, "
            f"the same lora_r, use_grouped_gemm, expert_tensor_parallel_size and GPU architecture) and a complete "
            f"checkpoint."
        ),
        "Expert-LoRA adapter resume",
    )
    for layer_name, layer in expert_lora_layers(model):
        prefix = f"{layer_name}."
        layer.load_expert_lora_state_dict(
            {key.removeprefix(prefix): tensor for key, tensor in adapter_state.items() if key.startswith(prefix)}
        )


@contextlib.contextmanager
def disable_expert_adapters(model: nn.Module):
    """Disable the native expert-LoRA deltas of every EP layer in ``model`` for the block, the EP half of
    ``PeftModel.disable_adapter()``: peft does not manage these adapters."""
    layers = [layer for _, layer in expert_lora_layers(model)]
    previous = [m._expert_adapters_enabled for m in layers]
    for layer in layers:
        layer._expert_adapters_enabled = False
    try:
        yield
    finally:
        for layer, prev in zip(layers, previous, strict=True):
            layer._expert_adapters_enabled = prev


def install_ep_aware_disable_adapter(peft_model) -> None:
    """Make ``peft_model.disable_adapter`` also disable the native expert adapters, so a KL reference pass
    scores the true frozen base. Idempotent."""
    if getattr(peft_model, "_ep_disable_adapter_patched", False):
        return
    original_disable_adapter = peft_model.disable_adapter

    @contextlib.contextmanager
    def _ep_aware_disable_adapter():
        with original_disable_adapter(), disable_expert_adapters(peft_model):
            yield

    peft_model.disable_adapter = _ep_aware_disable_adapter
    peft_model._ep_disable_adapter_patched = True
