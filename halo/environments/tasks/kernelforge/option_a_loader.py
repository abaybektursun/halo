# Copyright 2026 Halo Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unified Option-A loader for Inkling-2-Mini / Wave 5.2-MiMiMo / 192E merged checkpoints.

Upstream ``Inkling2LoopPreTrainedModel._keep_in_fp32_modules_strict`` preserves
``forget_gate_proj`` and ``message_gate_proj`` in FP32, but casts ``*_message_gate.down_proj``
to BF16 whenever loaded via ``AutoModelForImageTextToText.from_pretrained(..., dtype=torch.bfloat16)``.
This module provides a single canonical loader (:func:`load_inkling2_option_a`) and restoration
helper (:func:`restore_option_a_fp32_down_proj`) that handle both local directories and HuggingFace
Hub repo IDs, both HF-style and raw ThinkingMachines ``model.llm.layers.*.controllers.*.down_weight``
safetensors keys, optional ``m8_fast_merge_meta.json`` count verification, and optional
``MiMiMoPassUntiedController`` control-plane attachment.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open

from halo.environments.tasks.kernelforge.mimimo_control_plane import (
    DEFAULT_CONTROL_WEIGHTS_FILENAME,
    load_mimimo_control_plane,
)

logger = logging.getLogger(__name__)

_PEFT_PREFIX_RE = re.compile(r"^(?:base_model\.model\.)+")
_LAYER_RE = re.compile(r"layers\.(\d+)\.(.+)$")

_CONTROLLER_KIND_TO_RAW: dict[str, str] = {
    "q_message_gate": "attn",
    "k_message_gate": "k",
    "v_message_gate": "v",
    "mlp_message_gate": "mlp",
}
_GATE_PROJ_TO_RAW: dict[str, str] = {
    "down_proj": "down_weight",
    "forget_gate_proj": "forget_weight",
    "message_gate_proj": "gain_weight",
}


def resolve_option_a_checkpoint_dir(
    checkpoint_dir: str | Path,
    *,
    revision: str | None = None,
) -> Path:
    """Resolve a local checkpoint directory or HuggingFace Hub repo ID to a local directory path."""
    local = Path(checkpoint_dir)
    if local.is_dir():
        return local
    raw = str(checkpoint_dir).strip()
    if not raw:
        raise FileNotFoundError("checkpoint_dir cannot be empty.")
    try:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        try:
            return Path(snapshot_download(repo_id=raw, revision=revision, local_files_only=True))
        except Exception:
            return Path(snapshot_download(repo_id=raw, revision=revision))
    except Exception as exc:
        raise FileNotFoundError(
            f"Checkpoint directory {checkpoint_dir!r} does not exist locally and could not be resolved from HF Hub."
        ) from exc


def iter_checkpoint_weight_map(checkpoint_dir: Path) -> tuple[dict[str, Path], list[Path]]:
    """Return ``(tensor_key -> shard_path, sorted_shards)`` for a safetensors checkpoint directory."""
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = {k: checkpoint_dir / v for k, v in index_data["weight_map"].items()}
        shards = sorted({checkpoint_dir / v for v in index_data["weight_map"].values()})
        return weight_map, shards
    single = checkpoint_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt") as reader:
            return {k: single for k in reader.keys()}, [single]  # noqa: SIM118
    shards = sorted(checkpoint_dir.glob("model-*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No model*.safetensors found in {checkpoint_dir}")
    weight_map: dict[str, Path] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt") as reader:
            for k in reader.keys():  # noqa: SIM118
                weight_map[k] = shard
    return weight_map, shards


def classify_option_a_module_name(name: str) -> str:
    """Classify an Inkling-2-Mini module or tensor key into its Option-A precision bucket."""
    if "sconv" in name:
        return "sconv"
    if "forget_gate_proj" in name or name.endswith(".forget_weight"):
        return "forget_gate_proj"
    if "message_gate_proj" in name or name.endswith(".gain_weight"):
        return "message_gate_proj"
    if ("_message_gate" in name and "down_proj" in name) or (
        ".controllers." in name and name.endswith(".down_weight")
    ):
        return "message_gate_down"
    return "self_attn"


def map_option_a_module_to_tensor_key(module_name: str, base_keys: set[str]) -> str:
    """Map an HF/PEFT module name to its safetensors key in either HF or raw ThinkingMachines format."""
    stripped = _PEFT_PREFIX_RE.sub("", module_name)
    for cand in (f"{stripped}.weight", stripped):
        if cand in base_keys:
            return cand

    m = _LAYER_RE.search(stripped)
    if m is not None:
        layer_idx = m.group(1)
        tail = m.group(2)
        parts = tail.split(".")
        if len(parts) == 2 and parts[0] in _CONTROLLER_KIND_TO_RAW and parts[1] in _GATE_PROJ_TO_RAW:
            raw_key = (
                f"model.llm.layers.{layer_idx}.controllers."
                f"{_CONTROLLER_KIND_TO_RAW[parts[0]]}.{_GATE_PROJ_TO_RAW[parts[1]]}"
            )
            if raw_key in base_keys:
                return raw_key
        for prefix in ("model.language_model.", "model.", ""):
            cand = f"{prefix}layers.{layer_idx}.{tail}.weight"
            if cand in base_keys:
                return cand

    if stripped.startswith("model."):
        alt = f"{stripped[len('model.') :]}.weight"
        if alt in base_keys:
            return alt
    else:
        alt = f"model.{stripped}.weight"
        if alt in base_keys:
            return alt

    raise KeyError(f"Could not map Option-A module {module_name!r} to any checkpoint tensor key.")


@torch.no_grad()
def restore_option_a_fp32_down_proj(
    model: nn.Module,
    checkpoint_dir: str | Path,
    *,
    revision: str | None = None,
    expected_count: int | None = None,
) -> dict[str, Any]:
    """Restore any FP32 ``*_message_gate.down_proj`` weights from an Option-A checkpoint after ``from_pretrained``.

    Resolves both local checkpoint directories and HuggingFace Hub repo IDs, handles both HF-style
    ``*_message_gate.down_proj.weight`` and raw ThinkingMachines ``model.llm.layers.*.controllers.*.down_weight``
    keys, skips any non-FP32 tensors without silently upcasting BF16 checkpoints, and preserves
    each parameter's device and ``requires_grad`` flag.
    """
    ckpt_dir = resolve_option_a_checkpoint_dir(checkpoint_dir, revision=revision)
    weight_map, _ = iter_checkpoint_weight_map(ckpt_dir)
    target_keys = sorted(k for k in weight_map if classify_option_a_module_name(k) == "message_gate_down")
    if not target_keys:
        if expected_count is not None and int(expected_count) > 0:
            raise RuntimeError(
                f"Expected {expected_count} FP32 *_message_gate.down_proj tensors restored from {ckpt_dir}, "
                "but checkpoint contains 0 matching down_proj keys."
            )
        return {"restored": 0, "skipped_non_fp32": 0, "missing_modules": []}

    target_key_set = set(target_keys)
    mod_map = dict(model.named_modules())
    key_to_mod: dict[str, nn.Module] = {}
    for mod_name, mod in mod_map.items():
        if classify_option_a_module_name(mod_name) != "message_gate_down":
            continue
        if not hasattr(mod, "weight") or not isinstance(mod.weight, nn.Parameter):
            continue
        try:
            src_key = map_option_a_module_to_tensor_key(mod_name, target_key_set)
        except KeyError:
            continue
        key_to_mod[src_key] = mod

    by_shard: dict[Path, list[str]] = {}
    for k in target_keys:
        by_shard.setdefault(weight_map[k], []).append(k)

    restored = 0
    skipped_non_fp32 = 0
    missing_modules: list[str] = []
    for shard_path, keys in by_shard.items():
        with safe_open(str(shard_path), framework="pt") as reader:
            for k in keys:
                t = reader.get_tensor(k)
                if t.dtype != torch.float32:
                    skipped_non_fp32 += 1
                    continue
                mod = key_to_mod.get(k)
                if mod is None:
                    mod_name = k[: -len(".weight")] if k.endswith(".weight") else k
                    mod = mod_map.get(mod_name)
                    if mod is None and mod_name.startswith("model."):
                        mod = mod_map.get(mod_name[len("model.") :])
                if mod is None or not hasattr(mod, "weight"):
                    missing_modules.append(k)
                    continue
                dev = mod.weight.device
                req_grad = bool(mod.weight.requires_grad)
                mod.weight = nn.Parameter(t.to(device=dev, dtype=torch.float32), requires_grad=req_grad)
                restored += 1

    if expected_count is not None and restored != int(expected_count):
        raise RuntimeError(
            f"Expected {expected_count} FP32 *_message_gate.down_proj tensors restored from {ckpt_dir}, "
            f"got {restored} (skipped_non_fp32={skipped_non_fp32}, missing_modules={missing_modules})."
        )
    return {
        "restored": restored,
        "skipped_non_fp32": skipped_non_fp32,
        "missing_modules": missing_modules,
    }


def inspect_option_a_fp32_counts(model: nn.Module) -> dict[str, Any]:
    """Audit live FP32 ``*_message_gate.down_proj`` and native loop-gate counts on an instantiated model."""
    down_proj_fp32 = 0
    down_proj_total = 0
    loop_gates_fp32 = 0
    loop_gates_total = 0
    fp32_down_proj_modules: list[str] = []
    seen_param_ids: set[int] = set()

    for mod_name, mod in model.named_modules():
        if not hasattr(mod, "weight") or not isinstance(mod.weight, nn.Parameter):
            continue
        if hasattr(mod, "base_layer") and isinstance(mod.base_layer, nn.Module):
            continue
        pid = id(mod.weight)
        if pid in seen_param_ids:
            continue
        seen_param_ids.add(pid)
        bucket = classify_option_a_module_name(mod_name)
        if bucket == "message_gate_down":
            down_proj_total += 1
            if mod.weight.dtype == torch.float32:
                down_proj_fp32 += 1
                fp32_down_proj_modules.append(mod_name)
        elif bucket in ("forget_gate_proj", "message_gate_proj"):
            loop_gates_total += 1
            if mod.weight.dtype == torch.float32:
                loop_gates_fp32 += 1

    return {
        "down_proj_fp32_count": down_proj_fp32,
        "down_proj_total_count": down_proj_total,
        "native_loop_gates_fp32_count": loop_gates_fp32,
        "native_loop_gates_total_count": loop_gates_total,
        "total_loop_gates_fp32_count": down_proj_fp32 + loop_gates_fp32,
        "fp32_down_proj_modules": sorted(fp32_down_proj_modules),
    }


def _read_option_a_meta(ckpt_dir: Path) -> dict[str, Any] | None:
    meta_path = ckpt_dir / "m8_fast_merge_meta.json"
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


@torch.no_grad()
def load_inkling2_option_a(
    checkpoint_dir: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device_map: Any = "auto",
    revision: str | None = None,
    attn_implementation: str | None = None,
    attach_control_plane: bool = True,
    control_plane_path: str | Path | None = None,
    verify_option_a_counts: bool = False,
    expected_down_proj: int | None = None,
    expected_loop_gates: int | None = None,
    load_tokenizer: bool = False,
    trust_remote_code: bool = False,
    **from_pretrained_kwargs: Any,
) -> Any:
    """Unified Option-A loader for Inkling-2-Mini / Wave 5.2-MiMiMo / 192E checkpoints.

    Steps:
    1. Resolves ``checkpoint_dir`` (local path or HF Hub repo ID).
    2. Loads the model with ``AutoModelForImageTextToText.from_pretrained(..., dtype=dtype)``
       (with ``AutoModelForCausalLM`` fallback for text-only configs).
    3. Calls :func:`restore_option_a_fp32_down_proj` to restore any FP32 ``*_message_gate.down_proj``
       weights that ``from_pretrained(..., dtype=torch.bfloat16)`` downcast.
    4. Optionally verifies FP32 ``down_proj`` and native loop-gate counts (auto-inferred from
       ``m8_fast_merge_meta.json`` when present and ``verify_option_a_counts=True``).
    5. Optionally attaches the MiMiMo pass-untied control plane sidecar when present or explicitly passed.
    6. Stores structured telemetry on ``model._option_a_load_report`` and returns ``model``
       (or ``(model, tokenizer)`` when ``load_tokenizer=True``).
    """
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    ckpt_dir = resolve_option_a_checkpoint_dir(checkpoint_dir, revision=revision)
    meta = _read_option_a_meta(ckpt_dir)

    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "trust_remote_code": trust_remote_code,
        **from_pretrained_kwargs,
    }
    if device_map is not None:
        load_kwargs["device_map"] = device_map
    if attn_implementation is not None:
        load_kwargs["attn_implementation"] = attn_implementation

    try:
        model = AutoModelForImageTextToText.from_pretrained(str(ckpt_dir), **load_kwargs)
    except ValueError:
        model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), **load_kwargs)

    inferred_down_proj = expected_down_proj
    inferred_loop_gates = expected_loop_gates
    if verify_option_a_counts and meta is not None:
        if inferred_down_proj is None and "down_proj_fp32_count" in meta:
            inferred_down_proj = int(meta["down_proj_fp32_count"])
        elif inferred_down_proj is None and isinstance(meta.get("fp32_down_proj_keys"), list):
            inferred_down_proj = len(meta["fp32_down_proj_keys"])
        if inferred_loop_gates is None and "native_loop_gates_fp32_count" in meta:
            inferred_loop_gates = int(meta["native_loop_gates_fp32_count"])

    restore_report = restore_option_a_fp32_down_proj(
        model,
        ckpt_dir,
        expected_count=inferred_down_proj if (verify_option_a_counts or expected_down_proj is not None) else None,
    )
    fp32_counts = inspect_option_a_fp32_counts(model)

    if (
        (verify_option_a_counts or expected_down_proj is not None)
        and inferred_down_proj is not None
        and fp32_counts["down_proj_fp32_count"] != int(inferred_down_proj)
    ):
        raise RuntimeError(
            f"Option-A FP32 down_proj count mismatch on {ckpt_dir}: "
            f"expected {inferred_down_proj}, got {fp32_counts['down_proj_fp32_count']}"
        )
    if (
        (verify_option_a_counts or expected_loop_gates is not None)
        and inferred_loop_gates is not None
        and fp32_counts["native_loop_gates_fp32_count"] != int(inferred_loop_gates)
    ):
        raise RuntimeError(
            f"Option-A FP32 native loop-gate count mismatch on {ckpt_dir}: "
            f"expected {inferred_loop_gates}, got {fp32_counts['native_loop_gates_fp32_count']}"
        )

    control_plane_attached = False
    ctrl_source: str | Path | None = control_plane_path
    if attach_control_plane and ctrl_source is None:
        default_ctrl = ckpt_dir / DEFAULT_CONTROL_WEIGHTS_FILENAME
        if default_ctrl.is_file():
            ctrl_source = ckpt_dir
    if attach_control_plane and ctrl_source is not None:
        load_mimimo_control_plane(model, ctrl_source, attach_to_model=True)
        control_plane_attached = True

    load_report = {
        "checkpoint_dir": str(ckpt_dir),
        "restore_down_proj": restore_report,
        "fp32_counts": fp32_counts,
        "control_plane_attached": control_plane_attached,
        "control_plane_source": str(ctrl_source) if ctrl_source is not None else None,
        "meta_present": meta is not None,
    }
    model._option_a_load_report = load_report
    logger.info(
        "Loaded Inkling-2 Option-A checkpoint %s (down_proj_fp32=%d/%d, loop_gates_fp32=%d/%d, control_plane=%s)",
        ckpt_dir,
        fp32_counts["down_proj_fp32_count"],
        fp32_counts["down_proj_total_count"],
        fp32_counts["native_loop_gates_fp32_count"],
        fp32_counts["native_loop_gates_total_count"],
        control_plane_attached,
    )

    if load_tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=trust_remote_code)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = "<|endoftext|>" if "<|endoftext|>" in tokenizer.get_vocab() else tokenizer.eos_token
        return model, tokenizer
    return model
