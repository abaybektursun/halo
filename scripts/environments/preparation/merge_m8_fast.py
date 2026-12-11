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

"""M8-Fast LoRA merger: FP32 loop gates (96 native + 48 upcast down_proj) + THM-H10 keyed Fair Cast SR BF16 self_attn."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import re
import shutil
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

logger = logging.getLogger(__name__)

# Maximum finite BF16 magnitude in IEEE-754 float32 bit representation (0x7F7F0000 = ~3.38953139e38).
MAX_BF16_MAG_U32 = 0x7F7F0000
MAX_BF16_MAG_I32 = 0x7F7F0000

M8_FAST_MODES = ("m8_fast", "m8_fast_rtn", "sr", "rtn")
VALID_SR_RNG_MODES = ("cpu", "cuda_philox")

# THM-H10 SplitMix64 constants in two's-complement signed int64 (mod 2^64 exact).
_MASK64 = 0xFFFFFFFFFFFFFFFF
_GOLDEN_U64 = 0x9E3779B97F4A7C15
_FMIX_M1_U64 = 0xBF58476D1CE4E5B9
_FMIX_M2_U64 = 0x94D049BB133111EB


def _u64_to_i64(val: int) -> int:
    val &= _MASK64
    return val - (1 << 64) if val >= (1 << 63) else val


_GOLDEN_I64 = _u64_to_i64(_GOLDEN_U64)
_FMIX_M1_I64 = _u64_to_i64(_FMIX_M1_U64)
_FMIX_M2_I64 = _u64_to_i64(_FMIX_M2_U64)

# THM-H10 splitmix1 injective domain limits: (row, depth, stream, col_block).
H10_SPLITMIX1_LIMITS = (1 << 32, 1 << 13, 8, 1 << 16)

_LORA_PREFIX_RE = re.compile(r"^(?:base_model\.model\.)+")
_LAYER_RE = re.compile(r"layers\.(\d+)\.(.+)$")

_CONTROLLER_KIND_TO_RAW = {
    "q_message_gate": "attn",
    "k_message_gate": "k",
    "v_message_gate": "v",
    "mlp_message_gate": "mlp",
}
_RAW_TO_CONTROLLER_IDX = {
    "attn": 0,
    "k": 1,
    "v": 2,
    "mlp": 3,
}
_GATE_PROJ_TO_RAW = {
    "down_proj": "down_weight",
    "forget_gate_proj": "forget_weight",
    "message_gate_proj": "gain_weight",
}
_ATTN_PROJ_TO_RAW = {
    "self_attn.q_proj.linear": "attn.wq_du.weight",
    "self_attn.k_proj.linear": "attn.wk_dv.weight",
    "self_attn.v_proj.linear": "attn.wv_dv.weight",
    "self_attn.relative_position_bias.linear": "attn.wr_du.weight",
    "self_attn.o_proj.linear": "attn.wo_ud.weight",
    "self_attn.o_proj.gate_proj": "attn.gate_attn.weight",
}
# Canonical injective stream IDs in [0, 5] for Inkling-2-Mini's 6 self_attn projections per layer.
_ATTN_CANONICAL_STREAM = {
    "self_attn.q_proj.linear": 0,
    "attn.wq_du": 0,
    "self_attn.k_proj.linear": 1,
    "attn.wk_dv": 1,
    "self_attn.v_proj.linear": 2,
    "attn.wv_dv": 2,
    "self_attn.relative_position_bias.linear": 3,
    "attn.wr_du": 3,
    "self_attn.o_proj.linear": 4,
    "attn.wo_ud": 4,
    "self_attn.o_proj.gate_proj": 5,
    "attn.gate_attn": 5,
}


def _fmix64_py(z: int) -> int:
    """Exact scalar uint64 SplitMix64 / Stafford Mix13 finalizer."""
    z &= _MASK64
    z = ((z ^ (z >> 30)) * _FMIX_M1_U64) & _MASK64
    z = ((z ^ (z >> 27)) * _FMIX_M2_U64) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _lshr64(z: torch.Tensor, shift: int) -> torch.Tensor:
    """Exact unsigned (logical) 64-bit right shift using signed ``torch.int64`` (CPU & CUDA safe)."""
    return (z >> shift) & ((1 << (64 - shift)) - 1)


def _fmix64_torch(z: torch.Tensor) -> torch.Tensor:
    """Vectorized pure-PyTorch SplitMix64 finalizer (mod 2^64 exact on CPU & CUDA)."""
    z = (z ^ _lshr64(z, 30)) * _FMIX_M1_I64
    z = (z ^ _lshr64(z, 27)) * _FMIX_M2_I64
    return z ^ _lshr64(z, 31)


def validate_h10_splitmix1_keys(
    row_max: int,
    row_min: int,
    depth: int,
    stream: int,
    col_hi: int,
) -> None:
    """Host-side injectivity check for THM-H10 ``splitmix1`` (16-bit counter-keyed SR)."""
    lim_row, lim_depth, lim_stream, lim_blk = H10_SPLITMIX1_LIMITS
    if row_min < 0 or row_max >= lim_row:
        raise ValueError(f"row outside [0, {lim_row}) for splitmix1: key map would not be injective")
    if not (0 <= depth < lim_depth):
        raise ValueError(f"depth={depth} outside [0, {lim_depth}) for splitmix1")
    if not (0 <= stream < lim_stream):
        raise ValueError(f"stream={stream} outside [0, {lim_stream}) for splitmix1")
    if col_hi < 0 or (col_hi // 4) >= lim_blk:
        raise ValueError(f"column {col_hi} outside [0, {lim_blk * 4}) for splitmix1")


def derive_h10_key(module_or_tensor_name: str) -> tuple[int, int]:
    """Derive a canonical injective ``(depth, stream)`` key for THM-H10 ``splitmix1``.

    Maps HF PEFT module paths (``base_model.model.model.layers.6.self_attn.q_proj.linear``),
    HF state-dict keys (``model.layers.6.self_attn.q_proj.linear.weight``), and raw ThinkingMachines
    keys (``model.llm.layers.6.attn.wq_du.weight``) to the exact same ``(depth, stream)`` pair.
    """
    stripped = _strip_peft_prefix(module_or_tensor_name)
    if stripped.endswith(".weight"):
        stripped = stripped[: -len(".weight")]

    m = _LAYER_RE.search(stripped)
    if m is not None:
        layer_idx = int(m.group(1))
        tail = m.group(2)
        if tail in _ATTN_CANONICAL_STREAM and 0 <= layer_idx < 1024:
            return layer_idx, _ATTN_CANONICAL_STREAM[tail]
        parts = tail.split(".")
        if len(parts) == 2 and parts[0] in _CONTROLLER_KIND_TO_RAW and parts[1] in _GATE_PROJ_TO_RAW:
            ctrl_idx = _RAW_TO_CONTROLLER_IDX[_CONTROLLER_KIND_TO_RAW[parts[0]]]
            proj_base = {"down_proj": 1024, "forget_gate_proj": 2048, "message_gate_proj": 3072}[parts[1]]
            depth = proj_base + layer_idx * 4 + ctrl_idx
            if depth < 4096:
                return depth, 6
        if len(parts) == 3 and parts[0] == "controllers" and parts[1] in _RAW_TO_CONTROLLER_IDX:
            ctrl_idx = _RAW_TO_CONTROLLER_IDX[parts[1]]
            raw_base = {"down_weight": 1024, "forget_weight": 2048, "gain_weight": 3072}.get(parts[2])
            if raw_base is not None:
                depth = raw_base + layer_idx * 4 + ctrl_idx
                if depth < 4096:
                    return depth, 6

    # Deterministic fallback for arbitrary non-Inkling modules inside disjoint depth range [4096, 8192), stream=7.
    digest = hashlib.sha256(stripped.encode("utf-8")).digest()
    depth = 4096 + (int.from_bytes(digest[:2], "little") & 0x0FFF)
    return depth, 7


@torch.no_grad()
def splitmix1_keyed_noise_u16(
    seed: int,
    row_ids: torch.Tensor,
    depth: int,
    col_offset: int,
    width: int,
    stream: int = 0,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Generate exact THM-H10 ``splitmix1`` 16-bit uniform noise ``[m, width]`` as ``torch.int32`` in ``[0, 65535]``.

    Pure-PyTorch vectorized implementation producing bit-identical noise on CPU and CUDA across
    any TP row/column sharding or tensor iteration order.
    """
    if width == 0 or row_ids.numel() == 0:
        return torch.empty((row_ids.numel(), width), device=row_ids.device, dtype=torch.int32)

    rid = row_ids.to(dtype=torch.int64).reshape(-1)
    if validate:
        validate_h10_splitmix1_keys(
            row_max=int(rid.max().item()),
            row_min=int(rid.min().item()),
            depth=int(depth),
            stream=int(stream),
            col_hi=int(col_offset + width - 1),
        )

    b0 = int(col_offset) // 4
    b1 = int(col_offset + width - 1) // 4
    nb = b1 - b0 + 1
    off = int(col_offset) - b0 * 4

    seed_u64 = int(seed) & _MASK64
    seed_mix_i64 = _u64_to_i64(_fmix64_py((seed_u64 * _GOLDEN_U64 + _GOLDEN_U64) & _MASK64))
    ds_shifted = ((int(depth) << 3) | int(stream)) << 16

    blk = torch.arange(b0, b0 + nb, device=rid.device, dtype=torch.int64).unsqueeze(0)  # [1, nb]
    row_hi = (rid.unsqueeze(1) << 32) | ds_shifted  # [m, 1]
    pack = row_hi | blk  # [m, nb]

    words = _fmix64_torch(pack * _GOLDEN_I64 + seed_mix_i64)  # [m, nb] int64

    if sys.byteorder == "little":
        # Zero-shift 4-lane little-endian unpack: 1 int64 -> 4 x 16-bit lanes in order [j=0, 1, 2, 3].
        lanes_i16 = words.contiguous().view(torch.int16).reshape(rid.numel(), nb * 4)
        if off != 0 or nb * 4 != width:
            lanes_i16 = lanes_i16[:, off : off + width]
        return lanes_i16.to(torch.int32) & 0xFFFF

    shifts = torch.tensor([0, 16, 32, 48], device=rid.device, dtype=torch.int64)
    lanes = ((words.unsqueeze(-1) >> shifts) & 0xFFFF).reshape(rid.numel(), nb * 4)
    if off != 0 or nb * 4 != width:
        lanes = lanes[:, off : off + width]
    return lanes.to(torch.int32)


@torch.no_grad()
def _round_fp32_tile_with_noise_bf16(
    x_f32: torch.Tensor,
    r_i32: torch.Tensor,
    *,
    clamp_max_bf16: bool = True,
) -> torch.Tensor:
    """Bit-exact FP32 -> BF16 stochastic rounding given 16-bit integer noise ``r_i32 in [0, 65535]``.

    - Strictly unbiased (``E[SR(x)] == x``) for all finite ``|x| <= max_bf16`` (normal and subnormal).
    - Preserves ``±0.0`` bit-identically.
    - When ``clamp_max_bf16=True`` (M8-Fast default): clamps finite ``|x| > max_bf16`` to ``±max_bf16``
      so merged weights never overflow to ``±Inf``.
    - Non-finite inputs: ``±Inf`` preserved bit-identically, ``NaN`` -> quiet BF16 NaN.
    """
    b_i32 = x_f32.view(torch.int32)
    exp_mask = 0x7F800000
    is_finite = (b_i32 & exp_mask) != exp_mask
    is_nan = (~is_finite) & ((b_i32 & 0x007FFFFF) != 0)

    # Signed int32 addition `b_i32 + r_i32` never overflows signed int32 for any finite float32;
    # masking off low 16 bits via `-65536` (`0xFFFF0000`) equals exact uint32 `(b + r) & 0xFFFF0000`.
    rounded_i32 = (b_i32 + r_i32) & -65536

    if clamp_max_bf16:
        # Only finite inputs whose rounded magnitude hit 0x7F800000 (+Inf/-Inf) need clamping to 0x7F7F0000.
        rounded_mag = rounded_i32 & 0x7FFFFFFF
        overflowed = is_finite & (rounded_mag > MAX_BF16_MAG_I32)
        if bool(overflowed.any().item()):
            sign_bit = b_i32 & -2147483648  # 0x80000000
            rounded_i32 = torch.where(overflowed, sign_bit | MAX_BF16_MAG_I32, rounded_i32)

    nonfin_i32 = (b_i32 & -65536) | torch.where(is_nan, 0x00400000, 0)
    out_i32 = torch.where(is_finite, rounded_i32, nonfin_i32)
    # Zero-rounding bitcast of upper 16 bits directly into torch.bfloat16.
    return (out_i32 >> 16).to(torch.int16).view(torch.bfloat16)


@torch.no_grad()
def keyed_stochastic_round_fp32_to_bf16(
    x: torch.Tensor,
    *,
    seed: int,
    depth: int = 0,
    stream: int = 0,
    row_ids: torch.Tensor | None = None,
    row_offset: int = 0,
    col_offset: int = 0,
    clamp_max_bf16: bool = True,
    row_tile: int = 512,
) -> torch.Tensor:
    """Sharding-invariant, device-invariant THM-H10 ``splitmix1`` Fair Cast FP32 -> BF16 SR.

    Every element ``(global_row, global_col)`` at ``(depth, stream)`` is rounded using pure-function
    noise ``splitmix1(seed, global_row, depth, global_col, stream)``, guaranteeing 0-bit mismatch
    across TP=1/2/4 row/col sharding, row compaction/permutation, CPU vs CUDA, and shard ordering.
    """
    orig_shape = x.shape
    if x.numel() == 0:
        return torch.empty(orig_shape, device=x.device, dtype=torch.bfloat16)

    x_f32 = x.to(torch.float32).contiguous()
    if x_f32.ndim == 0:
        x2 = x_f32.reshape(1, 1)
    elif x_f32.ndim == 1:
        x2 = x_f32.unsqueeze(1)
    else:
        x2 = x_f32.reshape(orig_shape[0], -1)
    n_rows, width = x2.shape

    if row_ids is None:
        rid_all = torch.arange(row_offset, row_offset + n_rows, device=x2.device, dtype=torch.int64)
        row_min = int(row_offset)
        row_max = int(row_offset + n_rows - 1)
    else:
        rid_all = row_ids.to(device=x2.device, dtype=torch.int64).reshape(n_rows)
        row_min = int(rid_all.min().item())
        row_max = int(rid_all.max().item())

    validate_h10_splitmix1_keys(
        row_max=row_max,
        row_min=row_min,
        depth=int(depth),
        stream=int(stream),
        col_hi=int(col_offset + width - 1),
    )

    out = torch.empty((n_rows, width), device=x2.device, dtype=torch.bfloat16)
    step = max(1, int(row_tile))
    for r0 in range(0, n_rows, step):
        r1 = min(r0 + step, n_rows)
        r_noise = splitmix1_keyed_noise_u16(
            seed=seed,
            row_ids=rid_all[r0:r1],
            depth=depth,
            col_offset=col_offset,
            width=width,
            stream=stream,
            validate=False,
        )
        out[r0:r1] = _round_fp32_tile_with_noise_bf16(x2[r0:r1], r_noise, clamp_max_bf16=clamp_max_bf16)

    return out.reshape(orig_shape)


def make_cpu_sr_generator(seed: int) -> torch.Generator:
    """Return a deterministic CPU ``torch.Generator`` for cross-CUDA bit-exact stochastic rounding."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return gen


@torch.no_grad()
def stochastic_round_fp32_to_bf16(
    x: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    seed: int | None = None,
    depth: int = 0,
    stream: int = 0,
    row_ids: torch.Tensor | None = None,
    row_offset: int = 0,
    col_offset: int = 0,
    clamp_max_bf16: bool = True,
) -> torch.Tensor:
    """Bit-exact IEEE-754 Fair Cast (arXiv:2610.41073) FP32 -> BF16 Stochastic Rounding.

    - When ``seed`` is provided (or ``generator is None``): uses THM-H10 ``splitmix1`` keyed SR
      (sharding-invariant, CPU/CUDA bit-exact).
    - When a ``torch.Generator`` is explicitly passed without ``seed``: draws the 16-bit uniform
      noise on ``generator.device`` (e.g. deterministic CPU ``torch.Generator(device="cpu")`` to avoid
      cross-CUDA Philox divergence between Hopper CUDA 12.x and Blackwell CUDA 13.0) and moves it
      to ``x.device`` before rounding.
    """
    if seed is not None or generator is None:
        return keyed_stochastic_round_fp32_to_bf16(
            x,
            seed=42 if seed is None else int(seed),
            depth=depth,
            stream=stream,
            row_ids=row_ids,
            row_offset=row_offset,
            col_offset=col_offset,
            clamp_max_bf16=clamp_max_bf16,
        )

    x_f32 = x.to(torch.float32).contiguous()
    gen_device = getattr(generator, "device", torch.device("cpu"))
    r = torch.randint(0, 65536, x_f32.shape, generator=generator, device=gen_device, dtype=torch.int32)
    if r.device != x_f32.device:
        r = r.to(device=x_f32.device)
    return _round_fp32_tile_with_noise_bf16(x_f32, r, clamp_max_bf16=clamp_max_bf16)


def classify_lora_module_name(name: str) -> str:
    """Classify an Inkling-2-Mini LoRA module into its M8-Fast precision bucket."""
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


def _strip_peft_prefix(name: str) -> str:
    return _LORA_PREFIX_RE.sub("", name)


def map_adapter_module_to_base_tensor_key(adapter_module_name: str, base_keys: set[str]) -> str:
    """Map a PEFT LoRA module path to its exact weight tensor key in either HF or raw ThinkingMachines format."""
    stripped = _strip_peft_prefix(adapter_module_name)
    for cand in (f"{stripped}.weight", stripped):
        if cand in base_keys:
            return cand

    # Raw ThinkingMachines Inkling-2-Mini key format (`model.llm.layers.{L}...`)
    m = _LAYER_RE.search(stripped)
    if m is not None:
        layer_idx = m.group(1)
        tail = m.group(2)
        if tail in _ATTN_PROJ_TO_RAW:
            raw_key = f"model.llm.layers.{layer_idx}.{_ATTN_PROJ_TO_RAW[tail]}"
            if raw_key in base_keys:
                return raw_key
        parts = tail.split(".")
        if len(parts) == 2 and parts[0] in _CONTROLLER_KIND_TO_RAW and parts[1] in _GATE_PROJ_TO_RAW:
            raw_key = (
                f"model.llm.layers.{layer_idx}.controllers."
                f"{_CONTROLLER_KIND_TO_RAW[parts[0]]}.{_GATE_PROJ_TO_RAW[parts[1]]}"
            )
            if raw_key in base_keys:
                return raw_key
        for prefix in ("model.language_model.", "model.", "language_model.", ""):
            hf_cand = f"{prefix}layers.{layer_idx}.{tail}.weight"
            if hf_cand in base_keys:
                return hf_cand

    raise KeyError(f"Could not map LoRA module {adapter_module_name!r} to any base checkpoint weight key.")


def _assert_finite(tensor: torch.Tensor, label: str) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"Non-finite (NaN/Inf) value detected while merging {label!r}")


@torch.no_grad()
def _compute_peft_module_delta_fp32(mod: nn.Module) -> torch.Tensor:
    base_w = mod.get_base_layer().weight
    delta = torch.zeros(base_w.shape, device=base_w.device, dtype=torch.float32)
    fan_in_fan_out = bool(getattr(mod, "fan_in_fan_out", False))
    for active_adapter in mod.active_adapters:
        if active_adapter not in mod.lora_A:
            continue
        w_a = mod.lora_A[active_adapter].weight.detach().float()
        w_b = mod.lora_B[active_adapter].weight.detach().float()
        scale = float(mod.scaling[active_adapter])
        d = (w_b @ w_a) * scale
        if fan_in_fan_out:
            d = d.T
        delta.add_(d)
    return delta


@torch.no_grad()
def merge_peft_model_m8_fast(
    model: nn.Module,
    *,
    mode: str = "m8_fast",
    sr_seed: int = 42,
    sr_rng: str = "cpu",
    require_full_inkling_counts: bool = False,
    row_offsets: dict[str, int] | None = None,
    col_offsets: dict[str, int] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Apply M8-Fast (THM-H10 keyed SR on BF16 self_attn + lossless FP32 loop gates & down_proj) in-place.

    Leaves ZERO PEFT LoRA wrappers behind (``~1.00x`` compiled decode speed):
      - ``m8_fast``: 96 native-fp32 loop gates + 48 upcast-fp32 ``*_message_gate.down_proj`` merged in exact
        ``float32``; 144 ``self_attn`` projections merged in ``float32`` and cast to ``bfloat16`` via keyed SR.
      - ``m8_fast_rtn``: same FP32 loop gates & upcast ``down_proj``, but RTN ``FP32 -> BF16`` on ``self_attn``.
      - ``sr``: keeps existing base dtypes (96 native fp32 gates stay fp32; 48 ``down_proj`` + 144 ``self_attn``
        cast via keyed Fair Cast SR to ``bfloat16``).
      - ``rtn``: exact FP32 merge then RTN into each module's existing base dtype.
    """
    if mode not in M8_FAST_MODES:
        raise ValueError(f"Unsupported merge mode {mode!r}; expected one of {M8_FAST_MODES}")
    if sr_rng not in VALID_SR_RNG_MODES:
        raise ValueError(f"Unsupported sr_rng={sr_rng!r}; expected one of {VALID_SR_RNG_MODES}")
    if sr_rng == "cuda_philox" and not torch.cuda.is_available():
        raise RuntimeError(
            "--sr-rng cuda_philox requires a CUDA GPU to reproduce Philox RNG; "
            "pass --sr-rng cpu for deterministic CPU/cross-CUDA THM-H10 splitmix1 rounding."
        )

    entries: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if (
            hasattr(mod, "get_base_layer")
            and callable(mod.get_base_layer)
            and hasattr(mod, "lora_A")
            and hasattr(mod, "lora_B")
            and hasattr(mod, "active_adapters")
            and len(mod.lora_A) > 0
        ):
            if getattr(mod, "merged", False):
                raise RuntimeError(f"PEFT module {name!r} is already merged; load with merge_adapter=False first.")
            entries.append((name, mod))
    entries.sort(key=lambda pair: pair[0])
    if not entries:
        raise RuntimeError("No PEFT LoRA modules found on model for M8-Fast merge.")

    counts: dict[str, Any] = {
        "total_adapted": len(entries),
        "sconv": 0,
        "forget_gate_proj": 0,
        "message_gate_proj": 0,
        "message_gate_down": 0,
        "self_attn": 0,
        "native_fp32_loop_gates": 0,
        "upcast_down_proj_fp32": 0,
        "down_proj_fp32_params": 0,
        "sr_bf16_modules": 0,
        "rtn_bf16_modules": 0,
        "fp32_modules": 0,
    }

    use_sr_on_bf16 = mode in ("m8_fast", "sr")
    upcast_down_proj = mode in ("m8_fast", "m8_fast_rtn")
    row_off_map = row_offsets or {}
    col_off_map = col_offsets or {}
    cuda_philox_gen = (
        torch.Generator(device="cuda").manual_seed(int(sr_seed))
        if (sr_rng == "cuda_philox" and use_sr_on_bf16)
        else None
    )

    for name, mod in entries:
        bucket = classify_lora_module_name(name)
        counts[bucket] += 1
        if bucket == "sconv":
            raise ValueError(f"Unexpected sconv LoRA module {name!r}; sconv must remain frozen/unadapted.")

        base_layer = mod.get_base_layer()
        base_w = base_layer.weight
        if not isinstance(base_w, nn.Parameter):
            raise TypeError(f"Expected nn.Parameter weight on {name!r}, got {type(base_w).__name__}")

        if bucket in ("forget_gate_proj", "message_gate_proj") and base_w.dtype == torch.float32:
            counts["native_fp32_loop_gates"] += 1

        delta_f32 = _compute_peft_module_delta_fp32(mod)
        merged_f32 = base_w.detach().float() + delta_f32
        _assert_finite(merged_f32, name)

        keep_fp32 = base_w.dtype == torch.float32 or (
            upcast_down_proj and bucket in ("message_gate_down", "forget_gate_proj", "message_gate_proj")
        )
        if keep_fp32:
            if bucket == "message_gate_down":
                counts["down_proj_fp32_params"] += int(merged_f32.numel())
                if base_w.dtype != torch.float32:
                    counts["upcast_down_proj_fp32"] += 1
            if base_w.dtype != torch.float32:
                base_layer.weight = nn.Parameter(
                    merged_f32.to(device=base_w.device, dtype=torch.float32), requires_grad=False
                )
            else:
                base_w.data.copy_(merged_f32)
            counts["fp32_modules"] += 1
        else:
            if use_sr_on_bf16:
                if sr_rng == "cuda_philox":
                    assert cuda_philox_gen is not None
                    merged_on_cuda = merged_f32 if merged_f32.is_cuda else merged_f32.to(device="cuda")
                    out_bf16 = stochastic_round_fp32_to_bf16(
                        merged_on_cuda,
                        generator=cuda_philox_gen,
                    ).to(device=base_w.device)
                else:
                    depth, stream = derive_h10_key(name)
                    r_off = int(row_off_map.get(name, row_off_map.get(_strip_peft_prefix(name), 0)))
                    c_off = int(col_off_map.get(name, col_off_map.get(_strip_peft_prefix(name), 0)))
                    out_bf16 = keyed_stochastic_round_fp32_to_bf16(
                        merged_f32,
                        seed=int(sr_seed),
                        depth=depth,
                        stream=stream,
                        row_offset=r_off,
                        col_offset=c_off,
                    )
                counts["sr_bf16_modules"] += 1
            else:
                out_bf16 = merged_f32.to(torch.bfloat16)
                counts["rtn_bf16_modules"] += 1
            base_w.data.copy_(out_bf16)

    if require_full_inkling_counts:
        if counts["native_fp32_loop_gates"] != 96:
            raise RuntimeError(
                f"Expected 96 native float32 loop gates (48 forget + 48 message), found {counts['native_fp32_loop_gates']}"
            )
        if counts["message_gate_down"] != 48:
            raise RuntimeError(f"Expected 48 *_message_gate.down_proj modules, found {counts['message_gate_down']}")
        if counts["self_attn"] != 144:
            raise RuntimeError(f"Expected 144 self_attn adapted modules, found {counts['self_attn']}")

    # Strip all PEFT LoRA wrappers cleanly WITHOUT re-applying merge().
    unload_fn = getattr(model, "unload", None)
    unwrapped = unload_fn() if callable(unload_fn) else model

    counts["down_proj_vram_delta_bytes"] = counts["down_proj_fp32_params"] * 2
    counts["mode"] = mode
    counts["sr_seed"] = int(sr_seed)
    counts["sr_rng"] = sr_rng
    counts["sr_backend"] = "h10_splitmix1" if sr_rng == "cpu" else "cuda_philox"
    return unwrapped, counts


def _iter_checkpoint_weight_map(checkpoint_dir: Path) -> tuple[dict[str, Path], list[Path]]:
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


@torch.no_grad()
def restore_m8_fast_fp32_down_proj_from_checkpoint(model: nn.Module, checkpoint_dir: Path) -> int:
    """Restore exact ``float32`` ``*_message_gate.down_proj`` weights from an M8-Fast checkpoint onto ``model``.

    ``transformers``'s ``Inkling2LoopPreTrainedModel._keep_in_fp32_modules_strict`` preserves ``forget_gate_proj``
    and ``message_gate_proj`` in ``float32``, but would downcast ``down_proj`` when ``dtype=torch.bfloat16`` is
    requested during ``from_pretrained``. This reloads the exact ``F32`` ``down_proj`` weights onto ``model``.
    """
    weight_map, _ = _iter_checkpoint_weight_map(checkpoint_dir)
    base_keys = set(weight_map.keys())
    by_shard: dict[Path, list[tuple[str, nn.Module, str]]] = {}

    for mod_name, mod in model.named_modules():
        if classify_lora_module_name(mod_name) != "message_gate_down":
            continue
        if not hasattr(mod, "weight") or not isinstance(mod.weight, nn.Parameter):
            continue
        src_key = map_adapter_module_to_base_tensor_key(mod_name, base_keys)
        shard_path = weight_map[src_key]
        by_shard.setdefault(shard_path, []).append((mod_name, mod, src_key))

    restored = 0
    for shard_path, items in by_shard.items():
        with safe_open(str(shard_path), framework="pt") as reader:
            for _mod_name, mod, src_key in items:
                t = reader.get_tensor(src_key).to(device=mod.weight.device, dtype=torch.float32)
                mod.weight = nn.Parameter(t, requires_grad=False)
                restored += 1
    return restored


def _load_adapter_lora_pairs(
    adapter_dir: Path,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float, bool, int]:
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {adapter_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    fan_in_fan_out = bool(cfg.get("fan_in_fan_out", False))
    scaling = alpha / (rank**0.5) if use_rslora else alpha / rank

    a_tensors: dict[str, torch.Tensor] = {}
    b_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(weights_path), framework="pt") as reader:
        keys = sorted(reader.keys())
        key_count = len(keys)
        for k in keys:
            if "sconv" in k:
                raise ValueError(f"Adapter contains unexpected sconv key: {k!r}")
            if k.endswith(".lora_A.weight"):
                a_tensors[k[: -len(".lora_A.weight")]] = reader.get_tensor(k)
            elif k.endswith(".lora_B.weight"):
                b_tensors[k[: -len(".lora_B.weight")]] = reader.get_tensor(k)
            else:
                raise ValueError(f"Unexpected non-LoRA tensor key in adapter: {k!r}")

    if set(a_tensors.keys()) != set(b_tensors.keys()):
        raise ValueError("Mismatched lora_A and lora_B module sets in adapter.")

    pairs = {m: (a_tensors[m], b_tensors[m]) for m in sorted(a_tensors.keys())}
    return pairs, scaling, fan_in_fan_out, key_count


def _update_hf_quant_config_for_fp32_keys(src_path: Path, dst_path: Path, fp32_keys: Iterable[str]) -> None:
    if not src_path.is_file():
        return
    fp32_set = set(fp32_keys)
    qcfg = json.loads(src_path.read_text(encoding="utf-8"))
    groups = qcfg.get("model", {}).get("parameter_groups", [])
    fp32_group: dict[str, Any] | None = None
    for grp in groups:
        tensors = grp.get("tensors")
        if not isinstance(tensors, list):
            continue
        if grp.get("compute_dtype") == "float32" and grp.get("output_dtype") == "float32":
            if fp32_group is None:
                fp32_group = grp
        else:
            grp["tensors"] = [t for t in tensors if t not in fp32_set]
    if fp32_group is None:
        fp32_group = {
            "compute_dtype": "float32",
            "output_dtype": "float32",
            "required_activation_quantization": None,
            "tensors": [],
        }
        groups.insert(0, fp32_group)
    existing = set(fp32_group["tensors"])
    fp32_group["tensors"] = sorted(existing | fp32_set)
    dst_path.write_text(json.dumps(qcfg, indent=2) + "\n", encoding="utf-8")


@torch.no_grad()
def build_m8_fast_checkpoint_streaming(
    base_model_dir: Path,
    adapter_dir: Path,
    output_dir: Path,
    *,
    mode: str = "m8_fast",
    sr_seed: int = 42,
    max_shard_bytes: int = 4_500_000_000,
) -> dict[str, Any]:
    """Stream-merge an Inkling-2-Mini base checkpoint + PEFT LoRA adapter using THM-H10 ``splitmix1`` keyed SR.

    Produces bit-identical weights to :func:`merge_peft_model_m8_fast` regardless of safetensors shard layout,
    key ordering, CPU vs CUDA execution, or TP row/column sharding while keeping peak CPU RAM low.
    """
    if mode not in M8_FAST_MODES:
        raise ValueError(f"Unsupported merge mode {mode!r}; expected one of {M8_FAST_MODES}")

    base_dir = Path(base_model_dir)
    ad_dir = Path(adapter_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lora_pairs, scaling, fan_in_fan_out, adapter_key_count = _load_adapter_lora_pairs(ad_dir)
    weight_map, _shards = _iter_checkpoint_weight_map(base_dir)
    base_keys = set(weight_map.keys())

    # Build deterministic base_key -> (adapter_module_name, bucket, A, B) lookup.
    merge_plan: dict[str, tuple[str, str, torch.Tensor, torch.Tensor]] = {}
    bucket_counts = {"forget_gate_proj": 0, "message_gate_proj": 0, "message_gate_down": 0, "self_attn": 0, "sconv": 0}
    for mod_name, (w_a, w_b) in lora_pairs.items():
        bucket = classify_lora_module_name(mod_name)
        bucket_counts[bucket] += 1
        if bucket == "sconv":
            raise ValueError(f"Refusing to merge sconv adapter key: {mod_name!r}")
        base_key = map_adapter_module_to_base_tensor_key(mod_name, base_keys)
        if base_key in merge_plan:
            raise ValueError(f"Duplicate base tensor target {base_key!r} from {mod_name!r}")
        merge_plan[base_key] = (mod_name, bucket, w_a, w_b)

    use_sr_on_bf16 = mode in ("m8_fast", "sr")
    upcast_down_proj = mode in ("m8_fast", "m8_fast_rtn")

    # Group base keys by source shard and deterministic key order.
    keys_by_shard: dict[Path, list[str]] = {}
    for k in sorted(weight_map.keys()):
        keys_by_shard.setdefault(weight_map[k], []).append(k)

    # Flush merged shards incrementally to stay well below CPU RAM limits.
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
    nan_inf_count = 0

    for shard_path, shard_keys in keys_by_shard.items():
        with safe_open(str(shard_path), framework="pt") as reader:
            for key in shard_keys:
                tensor = reader.get_tensor(key)
                t_bytes_in = tensor.numel() * tensor.element_size()
                total_base_bytes += t_bytes_in

                if key in merge_plan:
                    mod_name, bucket, w_a, w_b = merge_plan[key]
                    delta_f32 = (w_b.float() @ w_a.float()) * scaling
                    if fan_in_fan_out:
                        delta_f32 = delta_f32.T
                    if tuple(delta_f32.shape) != tuple(tensor.shape):
                        raise ValueError(
                            f"Shape mismatch merging {mod_name!r} into {key!r}: "
                            f"base={tuple(tensor.shape)} vs delta={tuple(delta_f32.shape)}"
                        )
                    merged_f32 = tensor.float() + delta_f32
                    if not bool(torch.isfinite(merged_f32).all().item()):
                        nan_inf_count += int((~torch.isfinite(merged_f32)).sum().item())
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
    for idx, (tmp_path, shard_keys) in enumerate(written_temp_shards, start=1):
        final_name = "model.safetensors" if num_shards == 1 else f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
        final_path = out_dir / final_name
        tmp_path.replace(final_path)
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

    def _copy_writable_file(src: Path, dst: Path) -> None:
        if dst.exists():
            dst.unlink()
        shutil.copyfile(src, dst)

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

    for tok_name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        ad_tok = ad_dir / tok_name
        if ad_tok.is_file():
            _copy_writable_file(ad_tok, out_dir / tok_name)

    _update_hf_quant_config_for_fp32_keys(
        base_dir / "hf_quant_config.json",
        out_dir / "hf_quant_config.json",
        [*down_proj_fp32_keys, *loop_gate_fp32_keys],
    )

    down_proj_delta_bytes = down_proj_fp32_params * 2
    meta: dict[str, Any] = {
        "merge_recipe": "M8-Fast-H10",
        "sr_backend": "h10_splitmix1",
        "mode": mode,
        "sr_seed": int(sr_seed),
        "base_model_dir": str(base_dir),
        "adapter_dir": str(ad_dir),
        "adapter_key_count": int(adapter_key_count),
        "adapter_module_count": len(lora_pairs),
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
        "nan_inf_count": int(nan_inf_count),
        "total_base_tensor_bytes": int(total_base_bytes),
        "total_output_tensor_bytes": int(total_out_bytes),
        "total_delta_bytes_vs_raw_base": int(total_out_bytes - total_base_bytes),
    }
    (out_dir / "m8_fast_merge_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def verify_m8_fast_checkpoint_dir(checkpoint_dir: Path, *, check_tensor_finite: bool = True) -> dict[str, Any]:
    """Verify an M8-Fast merged checkpoint directory via safetensors headers, finite check, and HF config/tokenizer."""
    ckpt = Path(checkpoint_dir)
    meta_path = ckpt / "m8_fast_merge_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    weight_map, shards = _iter_checkpoint_weight_map(ckpt)

    down_proj_f32: list[str] = []
    loop_gate_f32: list[str] = []
    nan_inf_tensors: list[str] = []
    total_bytes = 0
    down_proj_params = 0

    for shard in shards:
        with safe_open(str(shard), framework="pt") as reader:
            for key in reader.keys():  # noqa: SIM118
                sl = reader.get_slice(key)
                dt = str(sl.get_dtype())
                shape = sl.get_shape()
                numel = 1
                for dim in shape:
                    numel *= int(dim)
                elem_sz = 4 if dt == "F32" else (2 if dt in ("BF16", "F16") else 1)
                total_bytes += numel * elem_sz
                bucket = classify_lora_module_name(key)
                if bucket == "message_gate_down" and dt == "F32":
                    down_proj_f32.append(key)
                    down_proj_params += numel
                elif bucket in ("forget_gate_proj", "message_gate_proj") and dt == "F32":
                    loop_gate_f32.append(key)
                if check_tensor_finite and dt in ("F32", "BF16", "F16", "F64"):
                    t = reader.get_tensor(key)
                    if not bool(torch.isfinite(t).all().item()):
                        nan_inf_tensors.append(key)

    return {
        "checkpoint_dir": str(ckpt),
        "total_keys": len(weight_map),
        "num_shards": len(shards),
        "total_bytes": int(total_bytes),
        "down_proj_fp32_count": len(down_proj_f32),
        "down_proj_fp32_params": int(down_proj_params),
        "down_proj_delta_bytes_vs_bf16": int(down_proj_params * 2),
        "native_loop_gates_fp32_count": len(loop_gate_f32),
        "total_loop_gates_fp32_count": len(down_proj_f32) + len(loop_gate_f32),
        "nan_inf_tensors": nan_inf_tensors,
        "adapter_key_count": meta.get("adapter_key_count"),
        "adapter_sconv_count": meta.get("adapter_sconv_count"),
    }


def _resolve_base_model_dir(base_model: str) -> Path:
    p = Path(base_model)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return Path(snapshot_download(base_model))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge an Inkling-2-Mini LoRA adapter via M8-Fast (FP32 loop gates + Fair Cast SR self_attn)."
    )
    parser.add_argument(
        "--base-model",
        required=True,
        help="Local base model directory or HuggingFace repo ID (e.g. thinkingmachines/Inkling-2-Mini).",
    )
    parser.add_argument(
        "--adapter-dir",
        required=True,
        help="PEFT LoRA adapter directory (e.g. V7.5-Soup adapter_model.safetensors).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for the standalone merged M8-Fast checkpoint.",
    )
    parser.add_argument(
        "--mode",
        default="m8_fast",
        choices=list(M8_FAST_MODES),
        help="Merge precision mode (default: m8_fast).",
    )
    parser.add_argument(
        "--sr-seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for Fair Cast Stochastic Rounding (default: 42).",
    )
    parser.add_argument(
        "--max-shard-gb",
        type=float,
        default=4.5,
        help="Maximum safetensors shard size in GB for streaming low-RAM CPU merge (default: 4.5).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Verify merged safetensors headers and finiteness after saving (default: True).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    base_dir = _resolve_base_model_dir(args.base_model)
    meta = build_m8_fast_checkpoint_streaming(
        base_dir,
        Path(args.adapter_dir),
        Path(args.output_dir),
        mode=args.mode,
        sr_seed=args.sr_seed,
        max_shard_bytes=int(float(args.max_shard_gb) * 1e9),
    )
    logger.info("M8-Fast merge complete: %s", json.dumps(meta, indent=2))
    if args.verify:
        ver = verify_m8_fast_checkpoint_dir(Path(args.output_dir), check_tensor_finite=True)
        logger.info("M8-Fast verification: %s", json.dumps(ver, indent=2))
        if ver["nan_inf_tensors"]:
            raise RuntimeError(f"Non-finite tensors detected in output checkpoint: {ver['nan_inf_tensors']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
