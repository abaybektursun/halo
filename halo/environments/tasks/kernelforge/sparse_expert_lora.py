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

"""Sparse MoE Expert LoRA wrapper, BF16 RTN folder, SHA-256 drift guard, and K-FAC nullspace utilities.

Supports 48-expert (``Iter 2c C1``), 72-expert (``Wave 5.1a/b``), and 96-expert (``Wave 5.2-MiMiMo``)
checkpoints in the ``TargetedExpertLoRA`` format (``expert_lora_model.safetensors`` + config JSON).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

_LAYER_KEY_RE = re.compile(r"^layer_(\d+)\.lora_(A|B)_(gu|dn)$")
_MAX_BF16_MAG_U32 = 0x7F7F0000
VALID_EXPERT_MERGE_MODES: tuple[str, ...] = ("bf16_rtn", "bf16_sr", "native_rtn")
VALID_EXPERT_SR_RNG_MODES: tuple[str, ...] = ("cpu", "cuda_philox")
_IGNORED_SIDECAR_PREFIXES: tuple[str, ...] = ("mimimo_control", "w52_control", "theseus")


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Return exact byte-level SHA-256 hex digest for any PyTorch tensor."""
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


@torch.no_grad()
def _stochastic_round_fp32_to_bf16(
    x: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Bit-exact IEEE-754 Fair Cast FP32 -> BF16 Stochastic Rounding."""
    x_f32 = x.to(torch.float32).contiguous()
    finite_mask = torch.isfinite(x_f32)
    u32 = x_f32.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = u32 & 0x80000000
    mag = u32 & 0x7FFFFFFF
    gen_device = getattr(generator, "device", torch.device("cpu")) if generator is not None else torch.device("cpu")
    r = torch.randint(0, 65536, x_f32.shape, generator=generator, device=gen_device, dtype=torch.int64)
    if r.device != x_f32.device:
        r = r.to(device=x_f32.device)
    rounded_mag = torch.clamp((mag + r) & 0x7FFF0000, max=_MAX_BF16_MAG_U32)
    out_u32 = sign | rounded_mag
    out_i32 = torch.where(out_u32 >= 0x80000000, out_u32 - 0x100000000, out_u32).to(torch.int32)
    sr_bf16 = out_i32.view(torch.float32).to(torch.bfloat16)
    return torch.where(finite_mask, sr_bf16, x_f32.to(torch.bfloat16))


@dataclass(frozen=True)
class SparseExpertLoRAConfig:
    """Parsed metadata describing a sparse MoE Expert LoRA checkpoint."""

    target_layers: tuple[int, ...]
    layer_to_experts: dict[int, tuple[int, ...]]
    rank: int
    lora_alpha: float
    scaling: float
    raw: dict[str, Any]

    @property
    def total_target_experts(self) -> int:
        return sum(len(v) for v in self.layer_to_experts.values())


def parse_target_experts_spec(raw: Mapping[str, Any]) -> SparseExpertLoRAConfig:
    """Parse target expert selection from ``expert_lora_config.json`` or ``target_experts_*.json``."""
    layer_to_experts: dict[int, tuple[int, ...]] = {}

    if isinstance(raw.get("layer_to_experts"), Mapping):
        for k, v in raw["layer_to_experts"].items():
            layer_to_experts[int(k)] = tuple(int(e) for e in v)
    elif isinstance(raw.get("per_layer"), Mapping):
        for k, entry in raw["per_layer"].items():
            if isinstance(entry, Mapping) and "expert_ids" in entry:
                layer_to_experts[int(k)] = tuple(int(e) for e in entry["expert_ids"])
            elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
                layer_to_experts[int(k)] = tuple(int(e) for e in entry)
    else:
        raise ValueError("Expert LoRA config must contain either 'layer_to_experts' or 'per_layer[layer].expert_ids'.")

    if "target_layers" in raw and raw["target_layers"]:
        target_layers = tuple(int(li) for li in raw["target_layers"])
    else:
        target_layers = tuple(sorted(layer_to_experts.keys()))

    for li in target_layers:
        if li not in layer_to_experts:
            raise ValueError(f"Target layer {li} missing from layer_to_experts mapping.")

    rank = int(raw.get("rank", raw.get("r", 16)))
    lora_alpha = float(raw.get("lora_alpha", raw.get("alpha", 2.0 * rank)))
    if "scaling" in raw and raw["scaling"] is not None:
        scaling = float(raw["scaling"])
    else:
        scaling = lora_alpha / float(max(1, rank))

    return SparseExpertLoRAConfig(
        target_layers=target_layers,
        layer_to_experts=layer_to_experts,
        rank=rank,
        lora_alpha=lora_alpha,
        scaling=scaling,
        raw=dict(raw),
    )


def parse_expert_lora_safetensors_layers(state_dict: Mapping[str, torch.Tensor]) -> dict[int, dict[str, torch.Tensor]]:
    """Parse and validate ``layer_XX.lora_{A,B}_{gu,dn}`` keys from a sparse expert LoRA state dict."""
    by_layer: dict[int, dict[str, torch.Tensor]] = {}
    for key, tensor in state_dict.items():
        m = _LAYER_KEY_RE.match(key)
        if m is None:
            continue
        li = int(m.group(1))
        slot = f"lora_{m.group(2)}_{m.group(3)}"
        by_layer.setdefault(li, {})[slot] = tensor

    required_slots = ("lora_A_gu", "lora_B_gu", "lora_A_dn", "lora_B_dn")
    for li, slots in sorted(by_layer.items()):
        missing = [s for s in required_slots if s not in slots]
        if missing:
            raise ValueError(f"Layer {li:02d} in sparse expert LoRA safetensors is missing keys: {missing}")
    return by_layer


def resolve_expert_lora_files(
    expert_lora_path: str | Path,
    *,
    weights_filename: str | None = None,
    config_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve ``(weights_safetensors_path, config_json_path)`` from a local dir, file, or HF Hub repo ID."""
    p = Path(expert_lora_path)
    if not p.exists():
        try:
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            p = Path(snapshot_download(repo_id=str(expert_lora_path)))
        except Exception as exc:
            raise FileNotFoundError(
                f"Sparse expert LoRA path {expert_lora_path!r} does not exist locally and could not be fetched from HF Hub."
            ) from exc

    if p.is_file():
        weights_path = p.resolve()
        parent_dir = weights_path.parent
    elif p.is_dir():
        parent_dir = p.resolve()
        if weights_filename is not None:
            weights_path = parent_dir / weights_filename
        elif (parent_dir / "expert_lora_model.safetensors").is_file():
            weights_path = parent_dir / "expert_lora_model.safetensors"
        else:
            all_st = sorted(parent_dir.glob("*.safetensors"))
            candidates = [c for c in all_st if not c.name.lower().startswith(_IGNORED_SIDECAR_PREFIXES)]
            if len(candidates) > 1:
                exp_named = [c for c in candidates if ("exp" in c.name.lower() or "expert_lora" in c.name.lower())]
                if len(exp_named) == 1:
                    candidates = exp_named
            if len(candidates) == 1:
                weights_path = candidates[0]
            else:
                raise FileNotFoundError(
                    f"Could not locate expert_lora_model.safetensors in {parent_dir} (found {[c.name for c in all_st]})."
                )
    else:
        raise FileNotFoundError(f"Invalid sparse expert LoRA path: {expert_lora_path!r}")

    if not weights_path.is_file():
        raise FileNotFoundError(f"Expert LoRA weights file not found: {weights_path}")

    if config_path is not None:
        cfg_path = Path(config_path).resolve()
    else:
        cfg_path = parent_dir / "expert_lora_config.json"
        if not cfg_path.is_file() and (parent_dir / "w52_config.json").is_file():
            cfg_path = parent_dir / "w52_config.json"
        if not cfg_path.is_file():
            alt_configs = sorted(parent_dir.glob("target_experts*.json"))
            if len(alt_configs) == 1:
                cfg_path = alt_configs[0]
        if not cfg_path.is_file():
            for cand in sorted(parent_dir.glob("*config*.json")):
                try:
                    raw_cand = json.loads(cand.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(raw_cand, Mapping) and ("layer_to_experts" in raw_cand or "per_layer" in raw_cand):
                    cfg_path = cand
                    break

    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Expected expert_lora_config.json (or w52_config.json) alongside {weights_path} "
            "(or pass explicit config_path)."
        )
    return weights_path, cfg_path


def resolve_moe_backbone(model: nn.Module) -> Any:
    """Resolve the decoder backbone holding ``.layers`` across Inkling-2-Mini, PEFT, and HF CausalLMs."""
    candidate_paths: tuple[tuple[str, ...], ...] = (
        ("base_model", "model", "model", "language_model"),
        ("base_model", "model", "language_model"),
        ("model", "language_model"),
        ("language_model",),
        ("base_model", "model", "model"),
        ("base_model", "model"),
        ("model",),
        (),
    )
    for path in candidate_paths:
        cur: Any = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None:
            layers = getattr(cur, "layers", None)
            if isinstance(layers, (nn.ModuleList, list, tuple)) and len(layers) > 0:
                return cur
    raise ValueError(f"Could not resolve MoE decoder backbone with .layers on {type(model).__name__}.")


def _unwrap_experts_module(layer: nn.Module) -> Any | None:
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return None
    exp_mod = getattr(mlp, "experts", None)
    if exp_mod is None:
        return None
    return getattr(exp_mod, "base_experts", exp_mod)


def snapshot_non_target_expert_hashes(
    model_or_backbone: nn.Module,
    target_layer_to_experts: Mapping[int, Sequence[int]],
    *,
    include_routers: bool = True,
) -> dict[str, Any]:
    """Snapshot byte-exact SHA-256 hashes of all untouched MoE experts (and optional routers) across all layers."""
    backbone = (
        model_or_backbone
        if isinstance(getattr(model_or_backbone, "layers", None), (nn.ModuleList, list, tuple))
        else resolve_moe_backbone(model_or_backbone)
    )
    router_hashes: dict[str, str] = {}
    nontarget_hashes: dict[str, str] = {}
    n_nontarget_experts = 0
    n_routers = 0

    for li, layer in enumerate(backbone.layers):
        if include_routers:
            gate = getattr(getattr(layer, "mlp", None), "gate", None)
            if gate is not None and hasattr(gate, "weight"):
                router_hashes[f"L{li:02d}.w"] = tensor_sha256(gate.weight)
                n_routers += 1
                if hasattr(gate, "e_score_correction_bias") and isinstance(gate.e_score_correction_bias, torch.Tensor):
                    router_hashes[f"L{li:02d}.b"] = tensor_sha256(gate.e_score_correction_bias)

        exp_mod = _unwrap_experts_module(layer)
        if exp_mod is None or not (hasattr(exp_mod, "gate_up_proj") and hasattr(exp_mod, "down_proj")):
            continue
        n_e = int(exp_mod.gate_up_proj.shape[0])
        t_set = {int(e) for e in target_layer_to_experts.get(li, ())}
        non_e = [e for e in range(n_e) if e not in t_set]
        n_nontarget_experts += len(non_e)
        if non_e:
            nontarget_hashes[f"L{li:02d}.gu"] = tensor_sha256(exp_mod.gate_up_proj[non_e])
            nontarget_hashes[f"L{li:02d}.dn"] = tensor_sha256(exp_mod.down_proj[non_e])

    return {
        "routers": router_hashes,
        "nontarget": nontarget_hashes,
        "n_routers": n_routers,
        "n_nontarget_experts": n_nontarget_experts,
    }


def verify_non_target_expert_hashes(
    model_or_backbone: nn.Module,
    target_layer_to_experts: Mapping[int, Sequence[int]],
    before: Mapping[str, Any],
    *,
    include_routers: bool = True,
) -> dict[str, Any]:
    """Verify exact 0.0% byte-level SHA-256 drift on all untouched experts and routers."""
    backbone = (
        model_or_backbone
        if isinstance(getattr(model_or_backbone, "layers", None), (nn.ModuleList, list, tuple))
        else resolve_moe_backbone(model_or_backbone)
    )
    rw_drifts: list[str] = []
    rb_drifts: list[str] = []
    nt_drifts: list[str] = []

    for li, layer in enumerate(backbone.layers):
        if include_routers:
            gate = getattr(getattr(layer, "mlp", None), "gate", None)
            if (
                gate is not None
                and f"L{li:02d}.w" in before["routers"]
                and tensor_sha256(gate.weight) != before["routers"][f"L{li:02d}.w"]
            ):
                rw_drifts.append(f"L{li:02d}.w")
            if (
                gate is not None
                and f"L{li:02d}.b" in before["routers"]
                and tensor_sha256(gate.e_score_correction_bias) != before["routers"][f"L{li:02d}.b"]
            ):
                rb_drifts.append(f"L{li:02d}.b")

        exp_mod = _unwrap_experts_module(layer)
        if exp_mod is None or not (hasattr(exp_mod, "gate_up_proj") and hasattr(exp_mod, "down_proj")):
            continue
        n_e = int(exp_mod.gate_up_proj.shape[0])
        t_set = {int(e) for e in target_layer_to_experts.get(li, ())}
        non_e = [e for e in range(n_e) if e not in t_set]
        if non_e:
            if tensor_sha256(exp_mod.gate_up_proj[non_e]) != before["nontarget"][f"L{li:02d}.gu"]:
                nt_drifts.append(f"L{li:02d}.gu")
            if tensor_sha256(exp_mod.down_proj[non_e]) != before["nontarget"][f"L{li:02d}.dn"]:
                nt_drifts.append(f"L{li:02d}.dn")

    ok = not (rw_drifts or rb_drifts or nt_drifts)
    res = {
        "router_weight_drifted": len(rw_drifts),
        "router_bias_drifted": len(rb_drifts),
        "routers_checked": int(before["n_routers"]),
        "nontarget_layer_tensors_drifted": len(nt_drifts),
        "nontarget_experts_checked": int(before["n_nontarget_experts"]),
        "drifted_keys": rw_drifts + rb_drifts + nt_drifts,
        "status": "PASS_ZERO_DRIFT" if ok else "FAIL_DRIFT_DETECTED",
    }
    if not ok:
        raise RuntimeError(f"Non-target expert/router SHA-256 drift detected: {json.dumps(res)}")
    return res


def _normalize_expert_lora_paths(
    expert_lora_path: str | Path | Sequence[str | Path],
) -> list[str | Path]:
    if isinstance(expert_lora_path, (str, Path)):
        s = str(expert_lora_path).strip()
        if "," in s and not Path(s).exists():
            return [part.strip() for part in s.split(",") if part.strip()]
        return [expert_lora_path]
    return list(expert_lora_path)


@torch.no_grad()
def fold_sparse_expert_lora_into_model(
    model: nn.Module,
    expert_lora_path: str | Path | Sequence[str | Path],
    *,
    weights_filename: str | None = None,
    config_path: str | Path | None = None,
    merge_mode: str = "bf16_rtn",
    sr_seed: int = 42,
    sr_rng: str = "cpu",
    verify_untouched_sha256: bool = True,
    include_routers_in_sha256: bool = True,
    strict_layer_keys: bool = True,
) -> dict[str, Any]:
    """Load and fold one or more sparse MoE Expert LoRA checkpoints in-place into ``model``.

    Supports 48-expert (``Iter 2c C1``), 72-expert (``Wave 5.1a/b``), 96-expert (``Wave 5.2-MiMiMo``),
    and 192-expert (``Stage 3/4/5``) checkpoints as well as sequential stacked folding.
    When ``verify_untouched_sha256=True``, snapshots and verifies byte-exact SHA-256 invariance
    of every non-target expert slice (and every MoE router) across all decoder layers.
    """
    if merge_mode not in VALID_EXPERT_MERGE_MODES:
        raise ValueError(f"Unsupported merge_mode={merge_mode!r}; expected one of {VALID_EXPERT_MERGE_MODES}")
    if sr_rng not in VALID_EXPERT_SR_RNG_MODES:
        raise ValueError(f"Unsupported sr_rng={sr_rng!r}; expected one of {VALID_EXPERT_SR_RNG_MODES}")
    if merge_mode == "bf16_sr" and sr_rng == "cuda_philox" and not torch.cuda.is_available():
        raise RuntimeError(
            "sr_rng='cuda_philox' requires a CUDA GPU to reproduce Philox RNG; pass sr_rng='cpu' on CPU hosts."
        )

    backbone = resolve_moe_backbone(model)
    paths = _normalize_expert_lora_paths(expert_lora_path)
    if not paths:
        raise ValueError("expert_lora_path must contain at least one checkpoint path.")

    # Resolve and parse all checkpoints first so we know the union of target experts for SHA-256 guard.
    resolved_specs: list[tuple[Path, Path, SparseExpertLoRAConfig]] = []
    union_targets: dict[int, set[int]] = {}
    for idx, raw_p in enumerate(paths):
        w_path, c_path = resolve_expert_lora_files(
            raw_p,
            weights_filename=weights_filename if idx == 0 else None,
            config_path=config_path if idx == 0 else None,
        )
        cfg = parse_target_experts_spec(json.loads(c_path.read_text(encoding="utf-8")))
        resolved_specs.append((w_path, c_path, cfg))
        for li, e_ids in cfg.layer_to_experts.items():
            union_targets.setdefault(li, set()).update(e_ids)

    union_target_lists = {li: sorted(e_set) for li, e_set in union_targets.items()}
    before_hashes = (
        snapshot_non_target_expert_hashes(backbone, union_target_lists, include_routers=include_routers_in_sha256)
        if verify_untouched_sha256
        else None
    )

    per_ckpt_reports: list[dict[str, Any]] = []
    total_experts_folded = 0

    for w_path, c_path, cfg in resolved_specs:
        raw_st = load_file(str(w_path), device="cpu")
        by_layer = parse_expert_lora_safetensors_layers(raw_st)

        if strict_layer_keys:
            expected_layers = set(cfg.target_layers)
            found_layers = set(by_layer.keys())
            if expected_layers != found_layers:
                raise ValueError(
                    f"Layer key mismatch between config ({sorted(expected_layers)}) and "
                    f"{w_path.name} ({sorted(found_layers)})."
                )

        tot_diff_sq = 0.0
        tot_base_sq = 0.0
        n_folded = 0

        for li in cfg.target_layers:
            if li < 0 or li >= len(backbone.layers):
                raise IndexError(f"Target layer {li} out of range for model with {len(backbone.layers)} layers.")
            exp_mod = _unwrap_experts_module(backbone.layers[li])
            if exp_mod is None or not (hasattr(exp_mod, "gate_up_proj") and hasattr(exp_mod, "down_proj")):
                raise ValueError(f"Layer {li} does not expose MoE experts with gate_up_proj/down_proj.")

            dev = exp_mod.gate_up_proj.device
            gu_dtype = exp_mod.gate_up_proj.dtype
            dn_dtype = exp_mod.down_proj.dtype
            e_ids = cfg.layer_to_experts[li]
            slots = by_layer[li]

            a_gu = slots["lora_A_gu"].to(device=dev, dtype=torch.float32)
            b_gu = slots["lora_B_gu"].to(device=dev, dtype=torch.float32)
            a_dn = slots["lora_A_dn"].to(device=dev, dtype=torch.float32)
            b_dn = slots["lora_B_dn"].to(device=dev, dtype=torch.float32)

            if int(a_gu.shape[0]) != len(e_ids) or int(b_gu.shape[0]) != len(e_ids):
                raise ValueError(
                    f"Layer {li:02d} expert count mismatch: config lists {len(e_ids)} experts, "
                    f"weights have {int(a_gu.shape[0])}."
                )

            sr_dev = "cuda" if sr_rng == "cuda_philox" else "cpu"
            gen_sr = (
                torch.Generator(device=sr_dev).manual_seed(int(sr_seed) + li * 1009)
                if merge_mode == "bf16_sr"
                else None
            )

            for j, e_id in enumerate(e_ids):
                w_gu_0 = exp_mod.gate_up_proj.data[e_id].float()
                w_dn_0 = exp_mod.down_proj.data[e_id].float()

                merged_gu_f32 = w_gu_0 + (b_gu[j] @ a_gu[j]) * cfg.scaling
                merged_dn_f32 = w_dn_0 + (b_dn[j] @ a_dn[j]) * cfg.scaling
                if not (
                    bool(torch.isfinite(merged_gu_f32).all().item())
                    and bool(torch.isfinite(merged_dn_f32).all().item())
                ):
                    raise ValueError(f"Non-finite merged weight detected at layer {li}, expert {e_id}.")

                if merge_mode == "bf16_rtn":
                    new_gu = merged_gu_f32.to(torch.bfloat16).to(gu_dtype)
                    new_dn = merged_dn_f32.to(torch.bfloat16).to(dn_dtype)
                elif merge_mode == "bf16_sr":
                    if sr_rng == "cuda_philox":
                        new_gu = _stochastic_round_fp32_to_bf16(merged_gu_f32.to(device="cuda"), generator=gen_sr).to(
                            device=dev, dtype=gu_dtype
                        )
                        new_dn = _stochastic_round_fp32_to_bf16(merged_dn_f32.to(device="cuda"), generator=gen_sr).to(
                            device=dev, dtype=dn_dtype
                        )
                    else:
                        new_gu = _stochastic_round_fp32_to_bf16(merged_gu_f32, generator=gen_sr).to(gu_dtype)
                        new_dn = _stochastic_round_fp32_to_bf16(merged_dn_f32, generator=gen_sr).to(dn_dtype)
                else:
                    new_gu = merged_gu_f32.to(gu_dtype)
                    new_dn = merged_dn_f32.to(dn_dtype)

                exp_mod.gate_up_proj.data[e_id].copy_(new_gu)
                exp_mod.down_proj.data[e_id].copy_(new_dn)

                tot_diff_sq += float(((new_gu.float() - w_gu_0) ** 2).sum().item())
                tot_diff_sq += float(((new_dn.float() - w_dn_0) ** 2).sum().item())
                tot_base_sq += float((w_gu_0**2).sum().item() + (w_dn_0**2).sum().item())
                n_folded += 1

        total_experts_folded += n_folded
        per_ckpt_reports.append(
            {
                "weights_path": str(w_path),
                "config_path": str(c_path),
                "target_layers": list(cfg.target_layers),
                "n_experts_folded": n_folded,
                "scaling": cfg.scaling,
                "rank": cfg.rank,
                "merge_mode": merge_mode,
                "merged_delta_frobenius": round(math.sqrt(max(tot_diff_sq, 0.0)), 6),
                "relative_delta": round(math.sqrt(tot_diff_sq / max(tot_base_sq, 1e-12)), 6),
            }
        )

    sha256_audit = (
        verify_non_target_expert_hashes(
            backbone, union_target_lists, before_hashes, include_routers=include_routers_in_sha256
        )
        if before_hashes is not None
        else None
    )

    return {
        "num_checkpoints": len(per_ckpt_reports),
        "total_experts_folded": total_experts_folded,
        "unique_target_experts": sum(len(v) for v in union_target_lists.values()),
        "target_layers": sorted(union_target_lists.keys()),
        "merge_mode": merge_mode,
        "sr_rng": sr_rng,
        "checkpoints": per_ckpt_reports,
        "sha256_drift_audit": sha256_audit,
    }


# =============================================================================
# TargetedExpertLoRA Module & K-FAC General-Text Nullspace Projector
# =============================================================================


class TargetedExpertLoRA(nn.Module):
    """Surgical sparse MoE Expert LoRA wrapper targeting an explicit subset of experts in one layer.

    Supports both exact FP32 low-rank forward (``merge_ste=False``) and Merge-Aware BF16 RTN
    Straight-Through Estimator (``merge_ste=True``) so training matches zero-overhead folded BF16
    serving. Initializes ``lora_B_* = 0`` for exact step-0 bit-parity.
    """

    def __init__(
        self,
        base_experts: nn.Module,
        layer_idx: int,
        target_expert_ids: Sequence[int],
        *,
        r: int = 16,
        lora_alpha: float = 32.0,
        use_grouped_mm: bool = False,
        use_active_grouped_mm: bool = False,
    ) -> None:
        super().__init__()
        self.base_experts = base_experts
        self.layer_idx = int(layer_idx)
        self.target_expert_ids = [int(e) for e in target_expert_ids]
        self.n_target = len(self.target_expert_ids)
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = float(lora_alpha) / float(max(1, r))
        self.enabled = True
        self.merge_ste = False
        self.track_activations = False
        self.total_slots_seen = 0
        self.target_slots_seen = 0
        self.use_grouped_mm = bool(use_grouped_mm)
        self.use_active_grouped_mm = bool(use_active_grouped_mm)

        w_gu = base_experts.gate_up_proj
        w_dn = base_experts.down_proj
        self.num_experts = int(w_gu.shape[0])
        self.gu_out_dim = int(w_gu.shape[1])
        self.h_dim = int(w_gu.shape[2])
        self.dn_out_dim = int(w_dn.shape[1])
        self.m_dim = int(w_dn.shape[2])
        dev = w_gu.device

        self.lora_A_gu = nn.Parameter(
            torch.empty((self.n_target, self.r, self.h_dim), device=dev, dtype=torch.float32)
        )
        self.lora_B_gu = nn.Parameter(
            torch.zeros((self.n_target, self.gu_out_dim, self.r), device=dev, dtype=torch.float32)
        )
        self.lora_A_dn = nn.Parameter(
            torch.empty((self.n_target, self.r, self.m_dim), device=dev, dtype=torch.float32)
        )
        self.lora_B_dn = nn.Parameter(
            torch.zeros((self.n_target, self.dn_out_dim, self.r), device=dev, dtype=torch.float32)
        )

        for j in range(self.n_target):
            nn.init.kaiming_uniform_(self.lora_A_gu[j], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.lora_A_dn[j], a=math.sqrt(5))

        self.intermediate_dim = getattr(base_experts, "intermediate_dim", self.m_dim)
        self.act_fn = getattr(base_experts, "act_fn", F.silu)

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        if hasattr(self.base_experts, "_apply_gate"):
            return self.base_experts._apply_gate(gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.act_fn(gate) * up

    def _base_grouped_gemm(
        self,
        x_sorted: torch.Tensor,
        w: torch.Tensor,
        counts: torch.Tensor,
        offs: torch.Tensor,
        offs_cpu: list[int],
        counts_cpu: list[int],
    ) -> torch.Tensor:
        if self.use_grouped_mm and x_sorted.is_cuda:
            return F.grouped_mm(x_sorted.to(w.dtype), w.transpose(1, 2), offs=offs)
        if self.use_active_grouped_mm and x_sorted.is_cuda:
            active_mask = counts > 0
            active_counts = counts[active_mask]
            active_offs = active_counts.cumsum(0, dtype=torch.int32)
            w_act = w[active_mask].transpose(1, 2)
            return F.grouped_mm(x_sorted.to(w.dtype), w_act, offs=active_offs)
        chunks = []
        for e_id, (c, en) in enumerate(zip(counts_cpu, offs_cpu, strict=True)):
            if c == 0:
                continue
            st = en - c
            chunks.append(F.linear(x_sorted[st:en].to(w.dtype), w[e_id]))
        return torch.cat(chunks, dim=0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if not self.enabled:
            return self.base_experts(hidden_states, top_k_index, top_k_weights)

        orig_shape = hidden_states.shape
        hs = hidden_states.reshape(-1, orig_shape[-1]) if hidden_states.dim() == 3 else hidden_states
        num_toks, h_dim = hs.shape
        k_top = top_k_index.shape[-1]

        expert_ids = top_k_index.reshape(-1).to(torch.long)
        weights = top_k_weights.reshape(-1)
        tok_ids = torch.arange(num_toks, device=hs.device, dtype=torch.long).repeat_interleave(k_top)

        perm = torch.argsort(expert_ids, stable=True)
        sorted_e = expert_ids[perm]
        sorted_t = tok_ids[perm]
        sorted_w = weights[perm]

        counts = torch.bincount(sorted_e, minlength=self.num_experts)
        offs = counts.cumsum(0, dtype=torch.int32)
        counts_cpu = counts.tolist()
        offs_cpu = offs.tolist()
        x_sorted = hs[sorted_t].contiguous()

        w_gu = self.base_experts.gate_up_proj
        w_dn = self.base_experts.down_proj

        gate_up_base = self._base_grouped_gemm(x_sorted, w_gu, counts, offs, offs_cpu, counts_cpu)

        active_slices: list[tuple[int, int, int, int]] = []
        t_slots = 0
        for j, e_id in enumerate(self.target_expert_ids):
            c = counts_cpu[e_id]
            if c > 0:
                en = offs_cpu[e_id]
                st = en - c
                active_slices.append((j, e_id, st, en))
                t_slots += c

        if self.track_activations:
            self.total_slots_seen += int(sorted_e.numel())
            self.target_slots_seen += int(t_slots)

        if active_slices:
            idx_parts = []
            val_parts = []
            for j, e_id, st, en in active_slices:
                x_j = x_sorted[st:en]
                idx_parts.append(torch.arange(st, en, device=hs.device, dtype=torch.long))
                if not self.merge_ste:
                    d_gu = (F.linear(F.linear(x_j.float(), self.lora_A_gu[j]), self.lora_B_gu[j]) * self.scaling).to(
                        gate_up_base.dtype
                    )
                    val_parts.append(d_gu)
                else:
                    dw_f32 = (self.lora_B_gu[j] @ self.lora_A_gu[j]) * self.scaling
                    wb_f32 = w_gu[e_id].float()
                    wm_bf16 = (wb_f32 + dw_f32).to(torch.bfloat16)
                    w_eff = (wb_f32 + dw_f32 + (wm_bf16.float() - wb_f32 - dw_f32).detach()).to(w_gu.dtype)
                    val_parts.append(F.linear(x_j.to(w_gu.dtype), w_eff))
            cat_idx = torch.cat(idx_parts, dim=0)
            cat_val = torch.cat(val_parts, dim=0)
            gate_up = (
                gate_up_base.index_add(0, cat_idx, cat_val)
                if not self.merge_ste
                else gate_up_base.index_copy(0, cat_idx, cat_val)
            )
        else:
            gate_up = gate_up_base

        interm = self._apply_gate(gate_up)
        y_base = self._base_grouped_gemm(interm, w_dn, counts, offs, offs_cpu, counts_cpu)

        if active_slices:
            val_dn_parts = []
            for j, e_id, st, en in active_slices:
                z_j = interm[st:en]
                if not self.merge_ste:
                    d_dn = (F.linear(F.linear(z_j.float(), self.lora_A_dn[j]), self.lora_B_dn[j]) * self.scaling).to(
                        y_base.dtype
                    )
                    val_dn_parts.append(d_dn)
                else:
                    dw_f32 = (self.lora_B_dn[j] @ self.lora_A_dn[j]) * self.scaling
                    wb_f32 = w_dn[e_id].float()
                    wm_bf16 = (wb_f32 + dw_f32).to(torch.bfloat16)
                    w_eff = (wb_f32 + dw_f32 + (wm_bf16.float() - wb_f32 - dw_f32).detach()).to(w_dn.dtype)
                    val_dn_parts.append(F.linear(z_j.to(w_dn.dtype), w_eff))
            cat_dn_val = torch.cat(val_dn_parts, dim=0)
            y_sorted = (
                y_base.index_add(0, cat_idx, cat_dn_val)
                if not self.merge_ste
                else y_base.index_copy(0, cat_idx, cat_dn_val)
            )
        else:
            y_sorted = y_base

        weighted_y = y_sorted.float() * sorted_w.float().unsqueeze(-1)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.size(0), device=hs.device)
        out = weighted_y[inv_perm].view(num_toks, k_top, h_dim).sum(dim=1).to(hs.dtype)
        return out.view(*orig_shape) if hidden_states.dim() == 3 else out


@torch.no_grad()
def build_kfac_nullspace_projector(
    gram: torch.Tensor,
    k_null: int,
    gamma_tail: float = 8.0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Build hard top-k general-text nullspace projector and damped K-FAC gradient projector.

    Returns ``(P_hard_f32_cpu, P_kfac_grad_f32_cpu, energy_covered)``.
    """
    g64 = gram.detach().to(dtype=torch.float64)
    g64 = 0.5 * (g64 + g64.T)
    evals, evecs = torch.linalg.eigh(g64)
    evals = evals.clamp(min=0.0)
    evals_desc = torch.flip(evals, dims=[0])
    evecs_desc = torch.flip(evecs, dims=[1])

    tot = float(evals_desc.sum().item()) + 1e-18
    k_sel = max(0, min(int(k_null), int(g64.shape[0]) // 3))
    energy_covered = float(evals_desc[:k_sel].sum().item() / tot) if k_sel > 0 else 0.0

    tail_evals = evals_desc[k_sel:]
    med_tail = float(torch.median(tail_evals).item()) + 1e-12 if tail_evals.numel() > 0 else 1.0
    gains = torch.zeros_like(evals_desc)
    if tail_evals.numel() > 0:
        gains[k_sel:] = 1.0 / (1.0 + float(gamma_tail) * (tail_evals / med_tail) ** 2)

    eye = torch.eye(g64.shape[0], device=g64.device, dtype=torch.float64)
    p_hard = eye - (evecs_desc[:, :k_sel] @ evecs_desc[:, :k_sel].T) if k_sel > 0 else eye
    p_kfac_grad = (evecs_desc * gains.unsqueeze(0)) @ evecs_desc.T
    return (
        p_hard.to(torch.float32).cpu().contiguous(),
        p_kfac_grad.to(torch.float32).cpu().contiguous(),
        energy_covered,
    )


@torch.no_grad()
def export_sparse_expert_lora_checkpoint(
    wrappers: Mapping[int, TargetedExpertLoRA],
    out_dir: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
    weights_filename: str = "expert_lora_model.safetensors",
) -> Path:
    """Export ``TargetedExpertLoRA`` wrappers into canonical ``safetensors`` + ``expert_lora_config.json``."""
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    state: dict[str, torch.Tensor] = {}
    target_layers: list[int] = []
    layer_to_experts: dict[str, list[int]] = {}
    rank = 16
    lora_alpha = 32.0
    scaling = 2.0
    trainable_params = 0

    for li in sorted(wrappers.keys()):
        w = wrappers[li]
        prefix = f"layer_{li:02d}"
        state[f"{prefix}.lora_A_gu"] = w.lora_A_gu.detach().cpu().to(torch.float32).contiguous()
        state[f"{prefix}.lora_B_gu"] = w.lora_B_gu.detach().cpu().to(torch.float32).contiguous()
        state[f"{prefix}.lora_A_dn"] = w.lora_A_dn.detach().cpu().to(torch.float32).contiguous()
        state[f"{prefix}.lora_B_dn"] = w.lora_B_dn.detach().cpu().to(torch.float32).contiguous()
        target_layers.append(int(li))
        layer_to_experts[str(li)] = [int(e) for e in w.target_expert_ids]
        rank = int(w.r)
        lora_alpha = float(w.lora_alpha)
        scaling = float(w.scaling)
        trainable_params += w.lora_A_gu.numel() + w.lora_B_gu.numel() + w.lora_A_dn.numel() + w.lora_B_dn.numel()

    save_file(state, str(dst / weights_filename))
    cfg: dict[str, Any] = {
        "architecture": "TargetedExpertLoRA",
        "target_layers": target_layers,
        "layer_to_experts": layer_to_experts,
        "total_target_experts": sum(len(v) for v in layer_to_experts.values()),
        "rank": rank,
        "lora_alpha": lora_alpha,
        "scaling": scaling,
        "trainable_params": trainable_params,
        "recommended_deploy_mode": "merged_bf16_rtn",
    }
    if metadata:
        cfg.update(dict(metadata))
    (dst / "expert_lora_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return dst
