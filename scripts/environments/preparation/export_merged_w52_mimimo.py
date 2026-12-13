#!/usr/bin/env python3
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

"""Option-A full merged checkpoint exporter for Wave 5.2-MiMiMo / 192E on Inkling-2-Mini.

Streams base Inkling-2-Mini shards on CPU (low peak RAM, zero GPU required), folds:
  1. Optional Arm 1A looped-core PEFT LoRA via M8-Fast (FP32 loop gates + FP32 ``down_proj`` +
     keyed SR BF16 ``self_attn``),
  2. Optional stacked sparse MoE Expert LoRA checkpoints (e.g. ``Iter 2c C1`` + ``Wave 5.1b`` +
     ``Wave 5.2-MiMiMo`` 96E / ``192E`` LoRA) with SHA-256 zero-drift verification on non-target experts,
and writes a stock ``AutoModelForImageTextToText.from_pretrained``-compatible checkpoint directory
(``config.json``, ``model*.safetensors``, tokenizer, ``m8_fast_merge_meta.json``) plus optional
root-directory sidecars (``mimimo_control_model.safetensors``, ``w52_config.json``,
``theseus2_*.safetensors``) so both raw ``from_pretrained`` (followed by
``restore_option_a_fp32_down_proj``) and ``load_w52_mimimo`` / ``load_inkling2_option_a`` load
seamlessly from the exact same directory or HuggingFace repo ID.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from halo.environments.tasks.kernelforge.mimimo_control_plane import (
    DEFAULT_CONTROL_WEIGHTS_FILENAME,
    resolve_mimimo_control_files,
)
from halo.environments.tasks.kernelforge.option_a_loader import (
    inspect_option_a_fp32_counts,
    load_inkling2_option_a,
    restore_option_a_fp32_down_proj,
)
from halo.environments.tasks.kernelforge.sparse_expert_lora import (
    VALID_EXPERT_MERGE_MODES,
    SparseExpertLoRAConfig,
    _normalize_expert_lora_paths,
    _stochastic_round_fp32_to_bf16,
    parse_expert_lora_safetensors_layers,
    parse_target_experts_spec,
    resolve_expert_lora_files,
    tensor_sha256,
)
from halo.environments.tasks.kernelforge.theseus_spec_decode import _resolve_checkpoint_file
from scripts.environments.preparation.merge_m8_fast import (
    M8_FAST_MODES,
    _iter_checkpoint_weight_map,
    _load_adapter_lora_pairs,
    _resolve_base_model_dir,
    _update_hf_quant_config_for_fp32_keys,
    classify_lora_module_name,
    derive_h10_key,
    keyed_stochastic_round_fp32_to_bf16,
    map_adapter_module_to_base_tensor_key,
    stochastic_round_fp32_to_bf16,
    verify_m8_fast_checkpoint_dir,
)

logger = logging.getLogger(__name__)

VALID_SR_RNG_MODES = ("cpu", "cuda_philox")
_OPTION_A_LOAD_HELPER_NOTE = (
    "Upstream Inkling2LoopPreTrainedModel._keep_in_fp32_modules_strict preserves message_gate_proj and "
    "forget_gate_proj in FP32, but casts *_message_gate.down_proj to BF16 when loaded with "
    "AutoModelForImageTextToText.from_pretrained(..., dtype=torch.bfloat16). Call "
    "restore_option_a_fp32_down_proj(model, checkpoint_dir) after from_pretrained to preserve "
    "bit-exact FP32 down_proj tensors."
)

_EXPERT_WEIGHT_KEY_RE = re.compile(r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj|w13_weight|w2_weight)$")


def _parse_expert_weight_key(key: str) -> tuple[int, str, bool] | None:
    """Parse ``(layer_idx, canonical_kind, is_interleaved_w13)`` for both HF and Inkling2 raw expert weight keys."""
    m = _EXPERT_WEIGHT_KEY_RE.search(key)
    if m is None:
        return None
    li = int(m.group(1))
    raw_kind = m.group(2)
    if raw_kind == "w13_weight":
        return li, "gate_up_proj", True
    if raw_kind == "w2_weight":
        return li, "down_proj", False
    return li, raw_kind, False


def _deinterleave_w13_to_gate_up(t: torch.Tensor) -> torch.Tensor:
    """Inverse of Inkling2Loop ``Interleave(dim=1, inverse=True)``: ``w13_weight`` -> ``gate_up_proj``."""
    e, two_m, h = t.shape
    return t.reshape(e, two_m // 2, 2, h).transpose(1, 2).reshape(e, two_m, h).contiguous()


def _interleave_gate_up_to_w13(t: torch.Tensor) -> torch.Tensor:
    """Exact Inkling2Loop ``Interleave(dim=1, inverse=True)``: ``gate_up_proj`` -> ``w13_weight``."""
    e, two_m, h = t.shape
    return t.reshape(e, 2, two_m // 2, h).transpose(1, 2).reshape(e, two_m, h).contiguous()


def _flatten_expert_paths(raw_paths: Sequence[str | Path] | str | Path | None) -> list[str | Path]:
    if raw_paths is None:
        return []
    if isinstance(raw_paths, (str, Path)):
        return _normalize_expert_lora_paths(raw_paths)
    out: list[str | Path] = []
    for item in raw_paths:
        out.extend(_normalize_expert_lora_paths(item))
    return out


def _copy_writable_file(src: Path, dst: Path) -> None:
    if src.resolve() == dst.resolve():
        return
    if dst.exists():
        dst.unlink()
    shutil.copyfile(src, dst)


def _validate_sr_rng(sr_rng: str) -> str:
    if sr_rng not in VALID_SR_RNG_MODES:
        raise ValueError(f"Unsupported sr_rng={sr_rng!r}; expected one of {VALID_SR_RNG_MODES}")
    if sr_rng == "cuda_philox" and not torch.cuda.is_available():
        raise RuntimeError(
            "--sr-rng cuda_philox requires a CUDA GPU to reproduce Philox RNG; "
            "pass --sr-rng cpu for deterministic CPU/cross-CUDA THM-H10 splitmix1 rounding."
        )
    return sr_rng


def _adapter_declares_cuda_philox(ad_dir: Path | None) -> bool:
    """Return True if an adapter directory's metadata explicitly declares ``cuda_philox`` provenance."""
    if ad_dir is None or not ad_dir.is_dir():
        return False
    for fname in ("m8_fast_merge_meta.json", "adapter_config.json", "merge_meta.json"):
        cand = ad_dir / fname
        if not cand.is_file():
            continue
        try:
            payload = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict) and (
            payload.get("sr_rng") == "cuda_philox" or payload.get("sr_backend") == "cuda_philox"
        ):
            return True
    return False


def _guard_splitmix1_on_arm1a(
    *,
    arm1a_adapter: str | Path | None,
    mode: str,
    sr_rng: str,
    allow_splitmix1_on_philox: bool,
    fail_on_cuda: bool = False,
) -> bool:
    """Guard against ``CAV-SPLITMIX1-POSTHOC`` (-10 pp drift) when folding Arm 1A with ``--sr-rng cpu``.

    Returns True when a loud warning was emitted.
    """
    if arm1a_adapter is None or mode not in ("m8_fast", "sr") or sr_rng != "cpu":
        return False
    ad_path = Path(arm1a_adapter)
    philox_marked = _adapter_declares_cuda_philox(ad_path)
    msg = (
        "CAV-SPLITMIX1-POSTHOC WARNING: folding an Arm 1A adapter with --sr-rng cpu (THM-H10 splitmix1) "
        "diverges by 1 BF16 ULP across ~28% of self_attn weights vs legacy CUDA Philox and can cause up to "
        "-10 pp downstream drift on Philox-trained Arm 1A adapters. Pass --sr-rng cuda_philox on CUDA GPUs, "
        "or pass --allow-splitmix1-on-philox to explicitly acknowledge splitmix1."
    )
    if (philox_marked or (fail_on_cuda and torch.cuda.is_available())) and not allow_splitmix1_on_philox:
        raise RuntimeError(msg)
    logger.warning("%s", msg)
    return True


def _has_checkpoint_safetensors(ckpt_dir: Path) -> bool:
    return (
        (ckpt_dir / "model.safetensors.index.json").is_file()
        or (ckpt_dir / "model.safetensors").is_file()
        or any(ckpt_dir.glob("model-*.safetensors"))
    )


def _audit_saved_fp32_keys(
    out_dir: Path,
    model: Any,
) -> tuple[list[str], list[str], int, int]:
    """Return ``(down_proj_fp32_keys, loop_gate_fp32_keys, down_proj_fp32_params, loop_gate_fp32_params)``."""
    down_keys: list[str] = []
    loop_keys: list[str] = []
    down_params = 0
    loop_params = 0
    if _has_checkpoint_safetensors(out_dir):
        weight_map, _ = _iter_checkpoint_weight_map(out_dir)
        by_shard: dict[Path, list[str]] = {}
        for k in sorted(weight_map):
            by_shard.setdefault(weight_map[k], []).append(k)
        for shard_path, keys in by_shard.items():
            with safe_open(str(shard_path), framework="pt") as reader:
                for k in keys:
                    bucket = classify_lora_module_name(k)
                    if bucket not in ("message_gate_down", "forget_gate_proj", "message_gate_proj"):
                        continue
                    sl = reader.get_slice(k)
                    if sl.get_dtype() != "F32":
                        continue
                    numel = 1
                    for dim in sl.get_shape():
                        numel *= int(dim)
                    if bucket == "message_gate_down":
                        down_keys.append(k)
                        down_params += numel
                    else:
                        loop_keys.append(k)
                        loop_params += numel
        return down_keys, loop_keys, down_params, loop_params

    if hasattr(model, "named_modules"):
        for mod_name, mod in model.named_modules():
            if not hasattr(mod, "weight") or not isinstance(mod.weight, torch.nn.Parameter):
                continue
            if mod.weight.dtype != torch.float32:
                continue
            bucket = classify_lora_module_name(mod_name)
            if bucket == "message_gate_down":
                down_keys.append(f"{mod_name}.weight")
                down_params += int(mod.weight.numel())
            elif bucket in ("forget_gate_proj", "message_gate_proj"):
                loop_keys.append(f"{mod_name}.weight")
                loop_params += int(mod.weight.numel())
    return sorted(down_keys), sorted(loop_keys), down_params, loop_params


@torch.no_grad()
def load_w52_mimimo(
    checkpoint_dir: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device_map: Any = "auto",
    revision: str | None = None,
    attn_implementation: str | None = None,
    attach_control_plane: bool = True,
    control_plane_path: str | Path | None = None,
    verify_option_a_counts: bool = True,
    expected_down_proj: int | None = None,
    expected_loop_gates: int | None = None,
    load_tokenizer: bool = False,
    trust_remote_code: bool = False,
    **from_pretrained_kwargs: Any,
) -> Any:
    """Unified Option-A Wave 5.2-MiMiMo / 192E loader bundling ``from_pretrained`` + FP32 restore + control plane."""
    return load_inkling2_option_a(
        checkpoint_dir,
        dtype=dtype,
        device_map=device_map,
        revision=revision,
        attn_implementation=attn_implementation,
        attach_control_plane=attach_control_plane,
        control_plane_path=control_plane_path,
        verify_option_a_counts=verify_option_a_counts,
        expected_down_proj=expected_down_proj,
        expected_loop_gates=expected_loop_gates,
        load_tokenizer=load_tokenizer,
        trust_remote_code=trust_remote_code,
        **from_pretrained_kwargs,
    )


@torch.no_grad()
def export_merged_w52_mimimo_streaming(
    base_model: str | Path,
    output_dir: str | Path,
    *,
    arm1a_adapter: str | Path | None = None,
    expert_lora_paths: Sequence[str | Path] | str | Path | None = None,
    mimimo_control_plane_path: str | Path | None = None,
    theseus_draft_path: str | Path | None = None,
    mode: str = "m8_fast",
    expert_lora_merge_mode: str = "bf16_rtn",
    sr_seed: int = 42,
    sr_rng: str = "cpu",
    allow_splitmix1_on_philox: bool = False,
    max_shard_bytes: int = 4_500_000_000,
) -> dict[str, Any]:
    """Stream-export a stock ``from_pretrained``-compatible Wave 5.2-MiMiMo / 192E checkpoint with sidecars."""
    if mode not in M8_FAST_MODES:
        raise ValueError(f"Unsupported merge mode {mode!r}; expected one of {M8_FAST_MODES}")
    if expert_lora_merge_mode not in VALID_EXPERT_MERGE_MODES:
        raise ValueError(
            f"Unsupported expert_lora_merge_mode={expert_lora_merge_mode!r}; expected one of {VALID_EXPERT_MERGE_MODES}"
        )
    sr_rng = _validate_sr_rng(sr_rng)
    splitmix1_warning = _guard_splitmix1_on_arm1a(
        arm1a_adapter=arm1a_adapter,
        mode=mode,
        sr_rng=sr_rng,
        allow_splitmix1_on_philox=allow_splitmix1_on_philox,
        fail_on_cuda=False,
    )

    base_dir = _resolve_base_model_dir(str(base_model))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weight_map, _shards = _iter_checkpoint_weight_map(base_dir)
    base_keys = set(weight_map.keys())
    has_quantized_experts = any(
        k.endswith(("w13_weight_scale", "w2_weight_scale", "w13_weight_amax", "w2_weight_amax")) for k in base_keys
    )
    if has_quantized_experts and expert_lora_paths:
        return _export_quantized_base_via_transformers(
            base_dir=base_dir,
            base_model_label=str(base_model),
            out_dir=out_dir,
            arm1a_adapter=arm1a_adapter,
            expert_lora_paths=expert_lora_paths,
            mimimo_control_plane_path=mimimo_control_plane_path,
            theseus_draft_path=theseus_draft_path,
            mode=mode,
            expert_lora_merge_mode=expert_lora_merge_mode,
            sr_seed=sr_seed,
            sr_rng=sr_rng,
            max_shard_bytes=max_shard_bytes,
        )

    # 1. Optional Arm 1A looped-core LoRA merge plan
    merge_plan: dict[str, tuple[str, str, torch.Tensor, torch.Tensor]] = {}
    bucket_counts = {"forget_gate_proj": 0, "message_gate_proj": 0, "message_gate_down": 0, "self_attn": 0, "sconv": 0}
    arm1a_scaling = 1.0
    arm1a_fan_in_fan_out = False
    adapter_key_count = 0
    ad_dir: Path | None = Path(arm1a_adapter) if arm1a_adapter else None
    if ad_dir is not None:
        lora_pairs, arm1a_scaling, arm1a_fan_in_fan_out, adapter_key_count = _load_adapter_lora_pairs(ad_dir)
        for mod_name, (w_a, w_b) in lora_pairs.items():
            bucket = classify_lora_module_name(mod_name)
            bucket_counts[bucket] += 1
            if bucket == "sconv":
                raise ValueError(f"Refusing to merge sconv adapter key: {mod_name!r}")
            base_key = map_adapter_module_to_base_tensor_key(mod_name, base_keys)
            if base_key in merge_plan:
                raise ValueError(f"Duplicate base tensor target {base_key!r} from {mod_name!r}")
            merge_plan[base_key] = (mod_name, bucket, w_a, w_b)

    # 2. Optional stacked sparse MoE Expert LoRA checkpoints (Iter 2c C1 + Wave 5.1b + Wave 5.2-MiMiMo)
    flat_expert_paths = _flatten_expert_paths(expert_lora_paths)
    expert_specs: list[tuple[Path, Path, SparseExpertLoRAConfig, dict[int, dict[str, torch.Tensor]]]] = []
    union_expert_targets: dict[int, set[int]] = {}
    for raw_ep in flat_expert_paths:
        w_path, c_path = resolve_expert_lora_files(raw_ep)
        ecfg = parse_target_experts_spec(json.loads(c_path.read_text(encoding="utf-8")))
        raw_st = load_file(str(w_path), device="cpu")
        by_layer = parse_expert_lora_safetensors_layers(raw_st)
        if set(ecfg.target_layers) != set(by_layer.keys()):
            raise ValueError(
                f"Layer key mismatch between config ({sorted(ecfg.target_layers)}) and "
                f"{w_path.name} ({sorted(by_layer.keys())})."
            )
        expert_specs.append((w_path, c_path, ecfg, by_layer))
        for li, e_ids in ecfg.layer_to_experts.items():
            union_expert_targets.setdefault(li, set()).update(e_ids)

    use_sr_on_bf16 = mode in ("m8_fast", "sr")
    upcast_down_proj = mode in ("m8_fast", "m8_fast_rtn")
    cuda_philox_gen = (
        torch.Generator(device="cuda").manual_seed(int(sr_seed))
        if (sr_rng == "cuda_philox" and use_sr_on_bf16)
        else None
    )

    keys_by_shard: dict[Path, list[str]] = {}
    for k in sorted(weight_map.keys()):
        keys_by_shard.setdefault(weight_map[k], []).append(k)

    pending_tensors: dict[str, torch.Tensor] = {}
    pending_bytes = 0
    written_temp_shards: list[tuple[Path, list[str]]] = []

    def _flush_shard() -> None:
        nonlocal pending_tensors, pending_bytes
        if not pending_tensors:
            return
        shard_idx = len(written_temp_shards) + 1
        tmp_path = out_dir / f".tmp_shard_{shard_idx:05d}.safetensors"
        save_file(pending_tensors, str(tmp_path), metadata={"format": "pt"})
        written_temp_shards.append((tmp_path, sorted(pending_tensors.keys())))
        pending_tensors = {}
        pending_bytes = 0
        gc.collect()

    total_base_bytes = 0
    total_out_bytes = 0
    down_proj_fp32_keys: list[str] = []
    loop_gate_fp32_keys: list[str] = []
    down_proj_fp32_params = 0
    loop_gate_fp32_params = 0
    self_attn_sr_count = 0
    self_attn_rtn_count = 0
    down_proj_sr_count = 0
    expert_tensors_folded = 0
    expert_slices_folded = 0
    nontarget_experts_checked = 0

    for shard_path, shard_keys in keys_by_shard.items():
        with safe_open(str(shard_path), framework="pt") as reader:
            for key in shard_keys:
                tensor = reader.get_tensor(key)
                total_base_bytes += tensor.numel() * tensor.element_size()

                if key in merge_plan:
                    mod_name, bucket, w_a, w_b = merge_plan[key]
                    delta_f32 = (w_b.float() @ w_a.float()) * arm1a_scaling
                    if arm1a_fan_in_fan_out:
                        delta_f32 = delta_f32.T
                    if tuple(delta_f32.shape) != tuple(tensor.shape):
                        raise ValueError(
                            f"Shape mismatch merging {mod_name!r} into {key!r}: "
                            f"base={tuple(tensor.shape)} vs delta={tuple(delta_f32.shape)}"
                        )
                    merged_f32 = tensor.float() + delta_f32
                    if not bool(torch.isfinite(merged_f32).all().item()):
                        raise ValueError(f"Non-finite merged tensor for {key!r}")

                    keep_fp32 = tensor.dtype == torch.float32 or (
                        upcast_down_proj and bucket in ("message_gate_down", "forget_gate_proj", "message_gate_proj")
                    )
                    if keep_fp32:
                        out_t = merged_f32.to(torch.float32)
                        if bucket == "message_gate_down":
                            down_proj_fp32_keys.append(key)
                            down_proj_fp32_params += int(out_t.numel())
                        elif bucket in ("forget_gate_proj", "message_gate_proj"):
                            loop_gate_fp32_keys.append(key)
                            loop_gate_fp32_params += int(out_t.numel())
                    elif use_sr_on_bf16:
                        if sr_rng == "cuda_philox":
                            assert cuda_philox_gen is not None
                            out_t = stochastic_round_fp32_to_bf16(
                                merged_f32.to(device="cuda"),
                                generator=cuda_philox_gen,
                            ).cpu()
                        else:
                            depth, stream = derive_h10_key(key)
                            out_t = keyed_stochastic_round_fp32_to_bf16(
                                merged_f32,
                                seed=int(sr_seed),
                                depth=depth,
                                stream=stream,
                            )
                        if bucket == "message_gate_down":
                            down_proj_sr_count += 1
                        else:
                            self_attn_sr_count += 1
                    else:
                        out_t = merged_f32.to(torch.bfloat16)
                        if bucket == "self_attn":
                            self_attn_rtn_count += 1
                    tensor = out_t
                else:
                    bucket = classify_lora_module_name(key)
                    if bucket == "message_gate_down" and tensor.dtype == torch.float32:
                        down_proj_fp32_keys.append(key)
                        down_proj_fp32_params += int(tensor.numel())
                    elif bucket in ("forget_gate_proj", "message_gate_proj") and tensor.dtype == torch.float32:
                        loop_gate_fp32_keys.append(key)
                        loop_gate_fp32_params += int(tensor.numel())

                exp_info = _parse_expert_weight_key(key) if expert_specs else None
                if exp_info is not None:
                    li, proj_kind, is_interleaved_w13 = exp_info
                    target_set = union_expert_targets.get(li, set())
                    if target_set:
                        orig_dtype = tensor.dtype
                        work = _deinterleave_w13_to_gate_up(tensor) if is_interleaved_w13 else tensor.clone()
                        n_experts = int(work.shape[0])
                        non_target = [e for e in range(n_experts) if e not in target_set]
                        before_non_hash = tensor_sha256(work[non_target]) if non_target else None
                        for ckpt_idx, (_wp, _cp, ecfg, by_layer) in enumerate(expert_specs):
                            if li not in ecfg.layer_to_experts:
                                continue
                            e_ids = ecfg.layer_to_experts[li]
                            slots = by_layer[li]
                            a_key = "lora_A_gu" if proj_kind == "gate_up_proj" else "lora_A_dn"
                            b_key = "lora_B_gu" if proj_kind == "gate_up_proj" else "lora_B_dn"
                            a_t = slots[a_key].float()
                            b_t = slots[b_key].float()
                            sr_dev = "cuda" if sr_rng == "cuda_philox" else "cpu"
                            gen_sr = (
                                torch.Generator(device=sr_dev).manual_seed(
                                    int(sr_seed)
                                    + li * 1009
                                    + ckpt_idx * 100003
                                    + (0 if proj_kind == "gate_up_proj" else 50021)
                                )
                                if expert_lora_merge_mode == "bf16_sr"
                                else None
                            )
                            for j, e_id in enumerate(e_ids):
                                merged_e = work[e_id].float() + (b_t[j] @ a_t[j]) * ecfg.scaling
                                if not bool(torch.isfinite(merged_e).all().item()):
                                    raise ValueError(
                                        f"Non-finite merged expert weight at layer {li}, expert {e_id}, {proj_kind}."
                                    )
                                if expert_lora_merge_mode == "bf16_rtn":
                                    out_e = merged_e.to(torch.bfloat16).to(orig_dtype)
                                elif expert_lora_merge_mode == "bf16_sr":
                                    if sr_rng == "cuda_philox":
                                        out_e = (
                                            _stochastic_round_fp32_to_bf16(merged_e.cuda(), generator=gen_sr)
                                            .cpu()
                                            .to(orig_dtype)
                                        )
                                    else:
                                        out_e = _stochastic_round_fp32_to_bf16(merged_e, generator=gen_sr).to(
                                            orig_dtype
                                        )
                                else:
                                    out_e = merged_e.to(orig_dtype)
                                work[e_id].copy_(out_e)
                                if proj_kind == "gate_up_proj":
                                    expert_slices_folded += 1
                        if before_non_hash is not None:
                            after_non_hash = tensor_sha256(work[non_target])
                            if after_non_hash != before_non_hash:
                                raise RuntimeError(
                                    f"Non-target expert SHA-256 drift detected on layer {li} {proj_kind}!"
                                )
                            if proj_kind == "gate_up_proj":
                                nontarget_experts_checked += len(non_target)
                        tensor = _interleave_gate_up_to_w13(work) if is_interleaved_w13 else work
                        expert_tensors_folded += 1

                t_bytes_out = tensor.numel() * tensor.element_size()
                total_out_bytes += t_bytes_out
                if pending_tensors and pending_bytes + t_bytes_out > max_shard_bytes:
                    _flush_shard()
                pending_tensors[key] = tensor.contiguous()
                pending_bytes += t_bytes_out

    _flush_shard()

    # Rename temporary shards to standard HF sharded naming and write index.
    num_shards = len(written_temp_shards)
    out_weight_map: dict[str, str] = {}
    for old_shard in out_dir.glob("model-*.safetensors"):
        old_shard.unlink()
    if (out_dir / "model.safetensors").is_file():
        (out_dir / "model.safetensors").unlink()
    for idx, (tmp_path, shard_keys) in enumerate(written_temp_shards, start=1):
        final_name = "model.safetensors" if num_shards == 1 else f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
        tmp_path.replace(out_dir / final_name)
        for k in shard_keys:
            out_weight_map[k] = final_name

    if num_shards > 1 or (base_dir / "model.safetensors.index.json").is_file():
        index_payload = {
            "metadata": {"total_size": int(total_out_bytes)},
            "weight_map": out_weight_map,
        }
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_payload, indent=2) + "\n", encoding="utf-8"
        )

    # Copy config/tokenizer/aux files from base model (preferring adapter tokenizer files if present).
    skip_files = {
        "model.safetensors",
        "model.safetensors.index.json",
        "hf_quant_config.json",
        "adapter_config.json",
        "adapter_model.safetensors",
    }
    for item in sorted(base_dir.iterdir()):
        if item.name in skip_files or item.name.endswith(".safetensors") or item.name.startswith("."):
            continue
        dst = out_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst, copy_function=shutil.copyfile)
        elif item.is_file():
            _copy_writable_file(item, dst)

    if ad_dir is not None:
        for tok_name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            ad_tok = ad_dir / tok_name
            if ad_tok.is_file():
                _copy_writable_file(ad_tok, out_dir / tok_name)

    _update_hf_quant_config_for_fp32_keys(
        base_dir / "hf_quant_config.json",
        out_dir / "hf_quant_config.json",
        [*down_proj_fp32_keys, *loop_gate_fp32_keys],
    )

    # 3. Copy optional sidecar artifacts right into the output root directory
    sidecars: dict[str, str] = {}
    if mimimo_control_plane_path is not None:
        ctrl_weights, ctrl_cfg = resolve_mimimo_control_files(mimimo_control_plane_path)
        dst_ctrl_w = out_dir / DEFAULT_CONTROL_WEIGHTS_FILENAME
        _copy_writable_file(ctrl_weights, dst_ctrl_w)
        sidecars["mimimo_control_weights"] = dst_ctrl_w.name
        if ctrl_cfg is not None:
            dst_cfg_name = ctrl_cfg.name
            _copy_writable_file(ctrl_cfg, out_dir / dst_cfg_name)
            sidecars["mimimo_control_config"] = dst_cfg_name
            if dst_cfg_name != "w52_config.json" and not (out_dir / "w52_config.json").is_file():
                _copy_writable_file(ctrl_cfg, out_dir / "w52_config.json")
                sidecars["w52_config"] = "w52_config.json"

    if theseus_draft_path is not None:
        theseus_src = _resolve_checkpoint_file(theseus_draft_path)
        dst_theseus = out_dir / theseus_src.name
        _copy_writable_file(theseus_src, dst_theseus)
        sidecars["theseus_draft_weights"] = dst_theseus.name

    down_proj_delta_bytes = down_proj_fp32_params * 2
    meta: dict[str, Any] = {
        "export_recipe": "Option-A-W52-MiMiMo",
        "merge_recipe": "M8-Fast-H10" if sr_rng == "cpu" else "M8-Fast-CUDA-Philox",
        "sr_rng": sr_rng,
        "sr_backend": "h10_splitmix1" if sr_rng == "cpu" else "cuda_philox",
        "splitmix1_on_arm1a_warning": bool(splitmix1_warning),
        "mode": mode,
        "expert_lora_merge_mode": expert_lora_merge_mode,
        "sr_seed": int(sr_seed),
        "fp32_down_proj_keys": list(down_proj_fp32_keys),
        "option_a_load_helper_note": _OPTION_A_LOAD_HELPER_NOTE,
        "base_model": str(base_model),
        "arm1a_adapter": str(ad_dir) if ad_dir is not None else None,
        "expert_lora_checkpoints": [
            {
                "weights_file": wp.name,
                "config_file": cp.name,
                "target_layers": list(ecfg.target_layers),
                "total_target_experts": ecfg.total_target_experts,
                "rank": ecfg.rank,
                "scaling": ecfg.scaling,
            }
            for wp, cp, ecfg, _ in expert_specs
        ],
        "expert_tensors_folded": int(expert_tensors_folded),
        "expert_slices_folded": int(expert_slices_folded),
        "nontarget_experts_checked": int(nontarget_experts_checked),
        "expert_nontarget_sha256_status": "PASS_ZERO_DRIFT",
        "adapter_key_count": int(adapter_key_count),
        "adapter_sconv_count": int(bucket_counts["sconv"]),
        "bucket_counts": bucket_counts,
        "base_state_dict_key_count": len(out_weight_map),
        "num_output_shards": num_shards,
        "down_proj_fp32_count": len(down_proj_fp32_keys),
        "down_proj_fp32_params": int(down_proj_fp32_params),
        "down_proj_delta_bytes_vs_bf16": int(down_proj_delta_bytes),
        "down_proj_delta_mb_vs_bf16": round(down_proj_delta_bytes / 1e6, 3),
        "native_loop_gates_fp32_count": len(loop_gate_fp32_keys),
        "native_loop_gates_fp32_params": int(loop_gate_fp32_params),
        "total_loop_gates_fp32_count": len(down_proj_fp32_keys) + len(loop_gate_fp32_keys),
        "self_attn_sr_count": int(self_attn_sr_count),
        "down_proj_sr_count": int(down_proj_sr_count),
        "self_attn_rtn_count": int(self_attn_rtn_count),
        "sidecars": sidecars,
        "total_base_tensor_bytes": int(total_base_bytes),
        "total_output_tensor_bytes": int(total_out_bytes),
        "total_delta_bytes_vs_raw_base": int(total_out_bytes - total_base_bytes),
    }
    (out_dir / "m8_fast_merge_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


@torch.no_grad()
def _export_quantized_base_via_transformers(
    *,
    base_dir: Path,
    base_model_label: str,
    out_dir: Path,
    arm1a_adapter: str | Path | None,
    expert_lora_paths: Sequence[str | Path] | str | Path | None,
    mimimo_control_plane_path: str | Path | None,
    theseus_draft_path: str | Path | None,
    mode: str,
    expert_lora_merge_mode: str,
    sr_seed: int,
    sr_rng: str,
    max_shard_bytes: int,
) -> dict[str, Any]:
    """Dequantize packed NVFP4/MXFP8 Inkling-2-Mini experts via Transformers, fold Arm 1A + Expert LoRAs, and save."""
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    from halo.environments.tasks.kernelforge.sparse_expert_lora import (  # noqa: PLC0415
        fold_sparse_expert_lora_into_model,
    )
    from scripts.environments.preparation.merge_m8_fast import merge_peft_model_m8_fast  # noqa: PLC0415

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            str(base_dir), dtype=torch.bfloat16, trust_remote_code=False
        )
    except ValueError:
        model = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.bfloat16, trust_remote_code=False)
    arm1a_stats: dict[str, Any] = {}
    down_proj_restore_stats: dict[str, Any] | None = None
    if arm1a_adapter is not None:
        peft_model = PeftModel.from_pretrained(model, str(arm1a_adapter))
        model, arm1a_stats = merge_peft_model_m8_fast(peft_model, mode=mode, sr_seed=sr_seed, sr_rng=sr_rng)
    elif hasattr(model, "named_modules") and _has_checkpoint_safetensors(base_dir):
        down_proj_restore_stats = restore_option_a_fp32_down_proj(model, base_dir)

    flat_expert_paths = _flatten_expert_paths(expert_lora_paths)
    expert_stats: dict[str, Any] = {}
    if flat_expert_paths:
        expert_stats = fold_sparse_expert_lora_into_model(
            model,
            flat_expert_paths,
            merge_mode=expert_lora_merge_mode,
            sr_seed=sr_seed,
            sr_rng=sr_rng,
            verify_untouched_sha256=True,
        )

    from halo.checkpoint.config_export import finalize_exported_config  # noqa: PLC0415

    max_shard_str = f"{max(1, int(max_shard_bytes // 1_000_000))}MB"
    model.save_pretrained(str(out_dir), max_shard_size=max_shard_str, safe_serialization=True)
    if (out_dir / "config.json").is_file() and hasattr(model, "config"):
        finalize_exported_config(model.config, str(out_dir), source=str(base_dir))
    down_proj_fp32_keys, loop_gate_fp32_keys, down_proj_fp32_params, loop_gate_fp32_params = _audit_saved_fp32_keys(
        out_dir, model
    )
    _update_hf_quant_config_for_fp32_keys(
        base_dir / "hf_quant_config.json",
        out_dir / "hf_quant_config.json",
        [*down_proj_fp32_keys, *loop_gate_fp32_keys],
    )
    tok_src = (
        Path(arm1a_adapter) if (arm1a_adapter and (Path(arm1a_adapter) / "tokenizer.json").is_file()) else base_dir
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(tok_src), trust_remote_code=False)
        tokenizer.save_pretrained(str(out_dir))
    except Exception:
        for tok_name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            cand = tok_src / tok_name
            if cand.is_file():
                _copy_writable_file(cand, out_dir / tok_name)

    sidecars: dict[str, str] = {}
    if mimimo_control_plane_path is not None:
        ctrl_weights, ctrl_cfg = resolve_mimimo_control_files(mimimo_control_plane_path)
        dst_ctrl_w = out_dir / DEFAULT_CONTROL_WEIGHTS_FILENAME
        _copy_writable_file(ctrl_weights, dst_ctrl_w)
        sidecars["mimimo_control_weights"] = dst_ctrl_w.name
        if ctrl_cfg is not None:
            _copy_writable_file(ctrl_cfg, out_dir / ctrl_cfg.name)
            sidecars["mimimo_control_config"] = ctrl_cfg.name
            if ctrl_cfg.name != "w52_config.json" and not (out_dir / "w52_config.json").is_file():
                _copy_writable_file(ctrl_cfg, out_dir / "w52_config.json")
                sidecars["w52_config"] = "w52_config.json"

    if theseus_draft_path is not None:
        theseus_src = _resolve_checkpoint_file(theseus_draft_path)
        dst_theseus = out_dir / theseus_src.name
        _copy_writable_file(theseus_src, dst_theseus)
        sidecars["theseus_draft_weights"] = dst_theseus.name

    live_fp32_counts = inspect_option_a_fp32_counts(model) if hasattr(model, "named_modules") else None
    down_proj_delta_bytes = down_proj_fp32_params * 2
    meta: dict[str, Any] = {
        "export_recipe": "Option-A-W52-MiMiMo-Dequantized",
        "merge_recipe": "M8-Fast-H10" if sr_rng == "cpu" else "M8-Fast-CUDA-Philox",
        "sr_rng": sr_rng,
        "sr_backend": "h10_splitmix1" if sr_rng == "cpu" else "cuda_philox",
        "mode": mode,
        "expert_lora_merge_mode": expert_lora_merge_mode,
        "sr_seed": int(sr_seed),
        "fp32_down_proj_keys": list(down_proj_fp32_keys),
        "down_proj_fp32_count": len(down_proj_fp32_keys),
        "down_proj_fp32_params": int(down_proj_fp32_params),
        "down_proj_delta_bytes_vs_bf16": int(down_proj_delta_bytes),
        "down_proj_delta_mb_vs_bf16": round(down_proj_delta_bytes / 1e6, 3),
        "native_loop_gates_fp32_count": len(loop_gate_fp32_keys),
        "native_loop_gates_fp32_params": int(loop_gate_fp32_params),
        "total_loop_gates_fp32_count": len(down_proj_fp32_keys) + len(loop_gate_fp32_keys),
        "down_proj_restore_stats": down_proj_restore_stats,
        "live_fp32_counts": live_fp32_counts,
        "option_a_load_helper_note": _OPTION_A_LOAD_HELPER_NOTE,
        "base_model": base_model_label,
        "arm1a_adapter": str(arm1a_adapter) if arm1a_adapter is not None else None,
        "arm1a_merge_stats": arm1a_stats,
        "expert_lora_fold_stats": expert_stats,
        "expert_nontarget_sha256_status": "PASS_ZERO_DRIFT",
        "sidecars": sidecars,
    }
    (out_dir / "m8_fast_merge_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a stock from_pretrained-compatible Wave 5.2-MiMiMo full BF16 + FP32-down_proj "
            "checkpoint directory with MiMiMo control plane and optional Theseus 2.0 draft sidecars."
        )
    )
    parser.add_argument(
        "--base-model",
        "--base_model",
        dest="base_model",
        required=True,
        help="Base Inkling-2-Mini local directory or HuggingFace repo ID (e.g. thinkingmachines/Inkling-2-Mini).",
    )
    parser.add_argument(
        "--arm1a-adapter",
        "--arm1a_adapter",
        "--adapter-dir",
        "--adapter_dir",
        dest="arm1a_adapter",
        default=None,
        help="Optional Arm 1A looped-core PEFT LoRA adapter directory.",
    )
    parser.add_argument(
        "--expert-lora-paths",
        "--expert_lora_paths",
        "--expert-lora-path",
        "--expert_lora_path",
        dest="expert_lora_paths",
        action="append",
        default=None,
        help=(
            "Optional sparse MoE Expert LoRA checkpoint path(s) (comma-separated or repeatable, "
            "e.g. iter2c_c1,wave5_1b,wave5_2_mimimo)."
        ),
    )
    parser.add_argument(
        "--mimimo-control-plane-path",
        "--mimimo_control_plane_path",
        dest="mimimo_control_plane_path",
        default=None,
        help="Optional MiMiMo control-plane dir/.safetensors/HF repo ID to copy as root-dir sidecar.",
    )
    parser.add_argument(
        "--theseus-draft-path",
        "--theseus_draft_path",
        dest="theseus_draft_path",
        default=None,
        help="Optional Theseus 2.0 draft dir/.safetensors/HF repo ID to copy as root-dir sidecar.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        required=True,
        help="Output directory for the Option-A merged checkpoint and sidecars.",
    )
    parser.add_argument(
        "--mode",
        default="m8_fast",
        choices=list(M8_FAST_MODES),
        help="Arm 1A merge precision mode (default: m8_fast).",
    )
    parser.add_argument(
        "--expert-lora-merge-mode",
        "--expert_lora_merge_mode",
        dest="expert_lora_merge_mode",
        default="bf16_rtn",
        choices=list(VALID_EXPERT_MERGE_MODES),
        help="Expert LoRA folding precision mode (default: bf16_rtn).",
    )
    parser.add_argument(
        "--sr-seed",
        "--sr_seed",
        dest="sr_seed",
        type=int,
        default=42,
        help="Deterministic SR seed (default: 42).",
    )
    parser.add_argument(
        "--sr-rng",
        "--sr_rng",
        dest="sr_rng",
        default="cpu",
        choices=list(VALID_SR_RNG_MODES),
        help=(
            "Stochastic rounding RNG backend: 'cpu' (default, deterministic cross-CUDA THM-H10 splitmix1) "
            "or 'cuda_philox' (requires CUDA GPU; reproduces legacy CUDA Philox 537de81f rounding)."
        ),
    )
    parser.add_argument(
        "--allow-splitmix1-on-philox",
        "--allow_splitmix1_on_philox",
        dest="allow_splitmix1_on_philox",
        action="store_true",
        default=False,
        help=(
            "Explicitly permit --sr-rng cpu (THM-H10 splitmix1) when folding an Arm 1A adapter on CUDA "
            "or Philox-marked adapters (otherwise guarded against CAV-SPLITMIX1-POSTHOC -10 pp drift)."
        ),
    )
    parser.add_argument(
        "--max-shard-gb",
        "--max_shard_gb",
        dest="max_shard_gb",
        type=float,
        default=4.5,
        help="Maximum safetensors shard size in GB (default: 4.5).",
    )
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify exported safetensors headers and finiteness after saving (default: True).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    _guard_splitmix1_on_arm1a(
        arm1a_adapter=args.arm1a_adapter,
        mode=args.mode,
        sr_rng=args.sr_rng,
        allow_splitmix1_on_philox=bool(args.allow_splitmix1_on_philox),
        fail_on_cuda=True,
    )
    meta = export_merged_w52_mimimo_streaming(
        base_model=args.base_model,
        output_dir=args.output_dir,
        arm1a_adapter=args.arm1a_adapter,
        expert_lora_paths=args.expert_lora_paths,
        mimimo_control_plane_path=args.mimimo_control_plane_path,
        theseus_draft_path=args.theseus_draft_path,
        mode=args.mode,
        expert_lora_merge_mode=args.expert_lora_merge_mode,
        sr_seed=args.sr_seed,
        sr_rng=args.sr_rng,
        allow_splitmix1_on_philox=bool(args.allow_splitmix1_on_philox),
        max_shard_bytes=int(float(args.max_shard_gb) * 1e9),
    )
    logger.info("Option-A Wave 5.2-MiMiMo export complete: %s", json.dumps(meta, indent=2))
    if args.verify:
        ver = verify_m8_fast_checkpoint_dir(Path(args.output_dir), check_tensor_finite=True)
        logger.info("Option-A checkpoint verification: %s", json.dumps(ver, indent=2))
        if ver["nan_inf_tensors"]:
            raise RuntimeError(f"Non-finite tensors detected in output checkpoint: {ver['nan_inf_tensors']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
