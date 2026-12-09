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

"""Deterministic SVHT / soft-tail spectral denoising and optional FP32 souping for PEFT LoRA adapters.

Reproduces ``arm2_sigreg_soup_fp32_svht`` via exact compact ``r x r`` QR-SVD shrinkage on
``self_attn`` pairs while preserving loop gates bit-identically untouched.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

VALID_TRANSFORM_MODES: tuple[str, ...] = (
    "tail_drop",
    "svht",
    "svht_spectral",
    "svht_soft_tail",
    "svht_gavish_donoho",
    "identity_fp32",
    "svd_rebalance_fp32",
    "svd_rebalance_bf16",
    "gauge_fp32",
    "gauge_bf16",
)

DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}

_LORA_PAIR_RE = re.compile(r"^(.+)\.lora_(A|B)(?:\.([^.]+))?\.weight$")


# =============================================================================
# 1. Module Classification (Exact Parity with merge_m8_fast.py)
# =============================================================================


def classify_lora_module_name(name: str) -> str:
    """Classify an Inkling-2-Mini LoRA module into its exact M8-Fast precision bucket.

    Bit-for-bit identical bucket logic to
    ``scripts/environments/preparation/merge_m8_fast.py:classify_lora_module_name``.
    """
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


def classify_nonlooped_lora_module_name(name: str) -> str:
    """Classify a standard non-looped Transformer LoRA module (``self_attn`` vs ``mlp_down_proj``)."""
    if "down_proj" in name and ("mlp" in name or "ffn" in name or "feed_forward" in name):
        return "mlp_down_proj"
    return "self_attn"


def _resolve_local_adapter_dir(path_or_repo: str | Path) -> Path:
    """Resolve a local adapter directory or download a HuggingFace Hub repo snapshot."""
    p = Path(path_or_repo)
    if p.is_dir():
        return p.resolve()
    if p.exists():
        raise NotADirectoryError(f"Expected PEFT adapter directory, got file: {p}")
    try:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        downloaded = snapshot_download(repo_id=str(path_or_repo))
        return Path(downloaded).resolve()
    except Exception as exc:
        raise FileNotFoundError(
            f"Adapter directory {path_or_repo!r} does not exist locally and could not be downloaded from HF Hub."
        ) from exc


# =============================================================================
# 2. Exact Compact QR-SVD for Rank-r LoRA Updates (Tiny r x r SVD)
# =============================================================================


@dataclass
class CompactQRSVD:
    """Exact compact QR-SVD factorization of ``ΔW = scale * (B @ A)`` with ``O((D_out + D_in) r^2 + r^3)`` cost."""

    Q_B: torch.Tensor  # [D_out, r_b]
    Q_A: torch.Tensor  # [D_in, r_a]
    U_r: torch.Tensor  # [r_b, k]
    S: torch.Tensor  # [k], non-negative descending singular values of ``|scale| * B @ A``
    Vh_r: torch.Tensor  # [k, r_a]
    scale: float
    out_features: int
    in_features: int
    rank: int

    @torch.no_grad()
    def reconstruct_factors(self, S_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct FP32 ``(B_new, A_new)`` of exact shapes ``(D_out, r)`` and ``(r, D_in)``.

        Satisfies ``scale * (B_new @ A_new) == (Q_B @ U_r) @ diag(S_new) @ (Vh_r @ Q_A^T)``
        to FP32 machine precision (``< 1e-6`` relative error).
        """
        S_clean = S_new.detach().to(device=self.S.device, dtype=torch.float32).clamp_min(0.0)
        if S_clean.shape != self.S.shape:
            raise ValueError(f"Expected S_new shape {tuple(self.S.shape)}, got {tuple(S_clean.shape)}")

        abs_scale = abs(float(self.scale))
        if abs_scale == 0.0:
            B_zero = torch.zeros((self.out_features, self.rank), device=self.Q_B.device, dtype=torch.float32)
            A_zero = torch.zeros((self.rank, self.in_features), device=self.Q_A.device, dtype=torch.float32)
            return B_zero, A_zero

        s_unscaled = S_clean / abs_scale
        sqrt_s = torch.sqrt(s_unscaled)

        B_core = (self.Q_B @ self.U_r) * sqrt_s.unsqueeze(0)
        A_core = sqrt_s.unsqueeze(1) * (self.Vh_r @ self.Q_A.T)

        k = int(S_clean.numel())
        if k == self.rank:
            return B_core.contiguous(), A_core.contiguous()

        # Preserve exact PEFT adapter rank shapes when min(D_out, D_in) < rank.
        B_out = torch.zeros((self.out_features, self.rank), device=self.Q_B.device, dtype=torch.float32)
        A_out = torch.zeros((self.rank, self.in_features), device=self.Q_A.device, dtype=torch.float32)
        B_out[:, :k] = B_core
        A_out[:k, :] = A_core
        return B_out.contiguous(), A_out.contiguous()


@torch.no_grad()
def compact_lora_qr_svd(
    B: torch.Tensor,
    A: torch.Tensor,
    scale: float = 1.0,
) -> CompactQRSVD:
    """Compute exact compact QR-SVD of ``ΔW = scale * B @ A`` via a tiny ``r x r`` SVD."""
    if B.dim() != 2 or A.dim() != 2:
        raise ValueError(
            f"Expected 2D tensors B (D_out, r) and A (r, D_in), got {tuple(B.shape)} and {tuple(A.shape)}"
        )
    out_features, r_b = int(B.shape[0]), int(B.shape[1])
    r_a, in_features = int(A.shape[0]), int(A.shape[1])
    if r_b != r_a:
        raise ValueError(f"LoRA rank mismatch: B has rank {r_b}, A has rank {r_a}")

    B_f32 = B.detach().to(torch.float32).contiguous()
    A_f32 = A.detach().to(device=B_f32.device, dtype=torch.float32).contiguous()

    Q_B, R_B = torch.linalg.qr(B_f32, mode="reduced")
    Q_A, R_A = torch.linalg.qr(A_f32.T, mode="reduced")

    core = (R_B @ R_A.T) * float(abs(scale))
    U_r, S, Vh_r = torch.linalg.svd(core, full_matrices=False)

    return CompactQRSVD(
        Q_B=Q_B,
        Q_A=Q_A,
        U_r=U_r,
        S=S,
        Vh_r=Vh_r,
        scale=float(scale),
        out_features=out_features,
        in_features=in_features,
        rank=r_b,
    )


def gavish_donoho_omega(beta: float) -> float:
    """Gavish & Donoho (2014) asymptotic optimal hard-threshold coefficient ``omega(beta)`` for unknown noise."""
    b = max(1e-6, min(1.0, float(beta)))
    return float(0.56 * (b**3) - 0.95 * (b**2) + 1.82 * b + 1.43)


@torch.no_grad()
def compute_spectral_stats(S_before: torch.Tensor, S_after: torch.Tensor) -> dict[str, Any]:
    """Compute exact Roy-Vetterli Shannon effective rank, stable rank, and energy retention."""
    sb = S_before.detach().float().clamp_min(0.0)
    sa = S_after.detach().float().clamp_min(0.0)

    def _eff_rank(s: torch.Tensor) -> float:
        tot = float(s.sum().item())
        if tot <= 1e-30:
            return 0.0
        p = s / tot
        p_pos = p[p > 0.0]
        ent = float(-(p_pos * torch.log(p_pos)).sum().item())
        return float(math.exp(ent))

    def _stable_rank(s: torch.Tensor) -> float:
        smax = float(s.max().item()) if s.numel() > 0 else 0.0
        if smax <= 1e-30:
            return 0.0
        return float((s * s).sum().item() / (smax * smax))

    e_before = float((sb * sb).sum().item())
    e_after = float((sa * sa).sum().item())
    energy_retained = (e_after / e_before) if e_before > 1e-30 else 1.0
    energy_retained = max(0.0, min(1.0, energy_retained))
    kept_rank = int((sa > 0.0).sum().item())

    return {
        "total_rank": int(sb.numel()),
        "kept_rank": kept_rank,
        "eff_rank_before": round(_eff_rank(sb), 6),
        "eff_rank_after": round(_eff_rank(sa), 6),
        "stable_rank_before": round(_stable_rank(sb), 6),
        "stable_rank_after": round(_stable_rank(sa), 6),
        "energy_retained": round(energy_retained, 6),
        "tail_removed_frac": round(1.0 - energy_retained, 6),
        "s_max_before": float(sb.max().item()) if sb.numel() > 0 else 0.0,
        "s_med_before": float(torch.median(sb).item()) if sb.numel() > 0 else 0.0,
        "s_min_before": float(sb.min().item()) if sb.numel() > 0 else 0.0,
        "s_max_after": float(sa.max().item()) if sa.numel() > 0 else 0.0,
    }


# =============================================================================
# 3. Deterministic Spectral Denoising & SVD Gauge Controls
# =============================================================================


@torch.no_grad()
def svht_spectral_shrink(
    B: torch.Tensor,
    A: torch.Tensor,
    scale: float = 1.0,
    *,
    mode: str = "soft_tail",
    tail_drop_frac: float = 0.35,
    min_keep_rank: int = 4,
    gd_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Principled deterministic singular-value denoising for a rank-r LoRA pair ``(B, A)``.

    Modes:
      - ``gavish_donoho`` (alias ``svht``): Gavish-Donoho (2014) hard threshold
        ``tau = gd_scale * omega(beta) * median(S)`` with aspect ratio ``beta = min(m, n) / max(m, n)``,
        guarded so at least ``min_keep_rank`` top singular modes are always preserved.
      - ``soft_tail`` (alias ``tail_drop``): Deterministic soft-shrinkage of singular values
        ``s_i -> max(s_i - tau, 0)`` where ``tau = tail_drop_frac * median(S)``, guarded so
        ``tau_eff <= 0.5 * S[min_keep_rank - 1]`` whenever ``tau`` would zero out top modes.
    """
    norm_mode = {
        "svht": "gavish_donoho",
        "gavish_donoho": "gavish_donoho",
        "tail_drop": "soft_tail",
        "soft_tail": "soft_tail",
    }.get(mode)
    if norm_mode is None:
        raise ValueError(
            f"Unsupported svht_spectral_shrink mode {mode!r}; expected 'gavish_donoho'/'svht' or 'soft_tail'/'tail_drop'"
        )

    qr_svd = compact_lora_qr_svd(B, A, scale=scale)
    S = qr_svd.S
    k = int(S.numel())
    min_k = max(1, min(int(min_keep_rank), k)) if k > 0 else 0

    m, n = qr_svd.out_features, qr_svd.in_features
    beta = float(min(m, n)) / float(max(m, n, 1))
    omega = gavish_donoho_omega(beta)
    s_med = float(torch.median(S).item()) if k > 0 else 0.0

    guard_triggered = False
    if k == 0 or float(S.max().item()) <= 1e-30:
        S_new = S.clone()
        tau = 0.0
        tau_eff = 0.0
    elif norm_mode == "gavish_donoho":
        tau = float(gd_scale) * omega * s_med
        tau_eff = tau
        S_new = torch.where(tau <= S, S, torch.zeros_like(S))
        if int((S_new > 0.0).sum().item()) < min_k:
            guard_triggered = True
            S_new = S_new.clone()
            S_new[:min_k] = S[:min_k]
    else:
        c = max(0.0, float(tail_drop_frac))
        tau = c * s_med
        tau_eff = tau
        if min_k > 0:
            s_floor = float(S[min_k - 1].item())
            if s_floor > 0.0 and tau >= s_floor:
                tau_eff = 0.5 * s_floor
                guard_triggered = True
        S_new = torch.clamp(S - tau_eff, min=0.0)

    B_new, A_new = qr_svd.reconstruct_factors(S_new)
    stats = compute_spectral_stats(S, S_new)
    stats.update(
        {
            "mode": norm_mode,
            "beta": round(beta, 6),
            "omega_beta": round(omega, 6),
            "tail_drop_frac_param": float(tail_drop_frac),
            "min_keep_rank": int(min_keep_rank),
            "tau": float(tau),
            "tau_eff": float(tau_eff),
            "guard_triggered": bool(guard_triggered),
        }
    )
    return B_new, A_new, stats


def _deterministic_haar_orthogonal(r: int, generator: torch.Generator) -> torch.Tensor:
    """Deterministic ``r x r`` Haar-distributed orthogonal matrix in FP64 (CPU-seeded)."""
    z = torch.randn((r, r), generator=generator, dtype=torch.float64)
    q, r_mat = torch.linalg.qr(z, mode="complete")
    diag_sign = torch.sign(torch.diag(r_mat))
    diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
    return q * diag_sign.unsqueeze(0)


@torch.no_grad()
def apply_svd_gauge_rotation(
    B: torch.Tensor,
    A: torch.Tensor,
    *,
    cond_number: float = 10.0,
    seed: int = 42,
    cast_bf16: bool = False,
    verify_fp32_tol: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Apply exact zero-delta gauge transform ``(B, A) -> (B @ G, G^{-1} @ A)`` with ``G = Q1 @ diag(s) @ Q2^T``."""
    if B.dim() != 2 or A.dim() != 2:
        raise ValueError(f"Expected 2D B and A, got {tuple(B.shape)} and {tuple(A.shape)}")
    r = int(B.shape[1])
    if int(A.shape[0]) != r:
        raise ValueError(f"LoRA rank mismatch: B has rank {r}, A has rank {A.shape[0]}")
    cond = float(cond_number)
    if cond < 1.0:
        raise ValueError(f"cond_number must be >= 1.0, got {cond}")

    B_f32 = B.detach().to(torch.float32).contiguous()
    A_f32 = A.detach().to(device=B_f32.device, dtype=torch.float32).contiguous()

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    Q1 = _deterministic_haar_orthogonal(r, gen)
    Q2 = _deterministic_haar_orthogonal(r, gen)

    if r == 1 or cond == 1.0:
        s_vec = torch.ones((r,), dtype=torch.float64)
    else:
        s_vec = torch.linspace(1.0, cond, r, dtype=torch.float64)

    G_f32 = ((Q1 * s_vec.unsqueeze(0)) @ Q2.T).to(device=B_f32.device, dtype=torch.float32)
    G_inv_f32 = ((Q2 * (1.0 / s_vec).unsqueeze(0)) @ Q1.T).to(device=B_f32.device, dtype=torch.float32)

    B_rot_f32 = (B_f32 @ G_f32).contiguous()
    A_rot_f32 = (G_inv_f32 @ A_f32).contiguous()

    dW_orig = B_f32 @ A_f32
    dW_rot_f32 = B_rot_f32 @ A_rot_f32
    orig_norm = max(float(dW_orig.norm().item()), 1e-8)
    fp32_max_abs_rel = float((dW_rot_f32 - dW_orig).abs().max().item()) / orig_norm
    fp32_rel_l2 = float((dW_rot_f32 - dW_orig).norm().item()) / orig_norm

    if fp32_max_abs_rel >= float(verify_fp32_tol):
        raise RuntimeError(
            f"SVD gauge rotation FP32 zero-delta verification failed: "
            f"max_abs/norm={fp32_max_abs_rel:.3e} >= tol={verify_fp32_tol:.3e} (cond={cond})"
        )

    B_rot_bf16 = B_rot_f32.to(torch.bfloat16)
    A_rot_bf16 = A_rot_f32.to(torch.bfloat16)
    dW_rot_bf16 = B_rot_bf16.float() @ A_rot_bf16.float()
    bf16_rot_rel_l2 = float((dW_rot_bf16 - dW_orig).norm().item()) / orig_norm

    dW_orig_bf16 = B_f32.to(torch.bfloat16).float() @ A_f32.to(torch.bfloat16).float()
    bf16_orig_rel_l2 = float((dW_orig_bf16 - dW_orig).norm().item()) / orig_norm

    telemetry: dict[str, Any] = {
        "cond_number": cond,
        "seed": int(seed),
        "cast_bf16": bool(cast_bf16),
        "fp32_delta_max_abs_rel": fp32_max_abs_rel,
        "fp32_delta_rel_l2": fp32_rel_l2,
        "bf16_roundtrip_delta_rel_l2": bf16_rot_rel_l2,
        "orig_bf16_roundtrip_delta_rel_l2": bf16_orig_rel_l2,
        "bf16_gauge_amplification_ratio": (bf16_rot_rel_l2 / max(bf16_orig_rel_l2, 1e-12)),
    }
    if cast_bf16:
        return B_rot_bf16, A_rot_bf16, telemetry
    return B_rot_f32, A_rot_f32, telemetry


@torch.no_grad()
def rebalance_svd_gauge(
    B: torch.Tensor,
    A: torch.Tensor,
    *,
    cast_bf16: bool = False,
    verify_fp32_tol: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Rebalance LoRA ``(B, A)`` into canonical balanced SVD gauge ``(U sqrt(S), sqrt(S) V^T)``."""
    B_f32 = B.detach().to(torch.float32).contiguous()
    A_f32 = A.detach().to(device=B_f32.device, dtype=torch.float32).contiguous()

    qr_svd = compact_lora_qr_svd(B_f32, A_f32, scale=1.0)
    B_bal_f32, A_bal_f32 = qr_svd.reconstruct_factors(qr_svd.S)

    dW_orig = B_f32 @ A_f32
    dW_bal_f32 = B_bal_f32 @ A_bal_f32
    orig_norm = max(float(dW_orig.norm().item()), 1e-8)
    fp32_max_abs_rel = float((dW_bal_f32 - dW_orig).abs().max().item()) / orig_norm
    fp32_rel_l2 = float((dW_bal_f32 - dW_orig).norm().item()) / orig_norm

    if fp32_max_abs_rel >= float(verify_fp32_tol):
        raise RuntimeError(f"SVD gauge rebalance FP32 zero-delta check failed: max_abs/norm={fp32_max_abs_rel:.3e}")

    B_bal_bf16 = B_bal_f32.to(torch.bfloat16)
    A_bal_bf16 = A_bal_f32.to(torch.bfloat16)
    dW_bal_bf16 = B_bal_bf16.float() @ A_bal_bf16.float()
    bf16_bal_rel_l2 = float((dW_bal_bf16 - dW_orig).norm().item()) / orig_norm

    dW_orig_bf16 = B_f32.to(torch.bfloat16).float() @ A_f32.to(torch.bfloat16).float()
    bf16_orig_rel_l2 = float((dW_orig_bf16 - dW_orig).norm().item()) / orig_norm

    stats = compute_spectral_stats(qr_svd.S, qr_svd.S)
    stats.update(
        {
            "cast_bf16": bool(cast_bf16),
            "fp32_delta_max_abs_rel": fp32_max_abs_rel,
            "fp32_delta_rel_l2": fp32_rel_l2,
            "bf16_roundtrip_delta_rel_l2": bf16_bal_rel_l2,
            "orig_bf16_roundtrip_delta_rel_l2": bf16_orig_rel_l2,
        }
    )
    if cast_bf16:
        return B_bal_bf16, A_bal_bf16, stats
    return B_bal_f32, A_bal_f32, stats


# =============================================================================
# 4. PEFT Adapter Directory Souping + Spectral Denoising
# =============================================================================


def _read_adapter_scale(adapter_dir: Path) -> tuple[float, dict[str, Any]]:
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        return 1.0, {}
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = float(cfg.get("r", 16) or 16)
    alpha = float(cfg.get("lora_alpha", r) or r)
    use_rslora = bool(cfg.get("use_rslora", False))
    scale = (alpha / math.sqrt(r)) if use_rslora else (alpha / r)
    return float(scale), cfg


def _load_adapter_state_and_meta(adapter_dir: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    st_path = adapter_dir / "adapter_model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Expected PEFT adapter weights at {st_path}")
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as reader:
        metadata = dict(reader.metadata() or {})
        for k in reader.keys():  # noqa: SIM118
            tensors[k] = reader.get_tensor(k)
    return tensors, metadata


@torch.no_grad()
def soup_state_dicts_fp32(
    state_a: Mapping[str, torch.Tensor],
    state_b: Mapping[str, torch.Tensor],
    *,
    weight_a: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Compute exact FP32 linear soup ``weight_a * state_a + (1 - weight_a) * state_b``.

    Interoperable with ``kernelforge_sdpg_bakeoff.soup_lora_adapters_fp32``.
    """
    wa = float(weight_a)
    wb = 1.0 - wa
    if set(state_a.keys()) != set(state_b.keys()):
        missing_b = sorted(set(state_a.keys()) - set(state_b.keys()))
        missing_a = sorted(set(state_b.keys()) - set(state_a.keys()))
        raise ValueError(
            f"Adapter key mismatch during FP32 soup: missing_in_b={missing_b[:4]}, missing_in_a={missing_a[:4]}"
        )
    souped: dict[str, torch.Tensor] = {}
    for k in sorted(state_a.keys()):
        ta = state_a[k]
        tb = state_b[k]
        if ta.shape != tb.shape:
            raise ValueError(f"Shape mismatch souping key {k!r}: {tuple(ta.shape)} vs {tuple(tb.shape)}")
        if ta.is_floating_point() or tb.is_floating_point():
            souped[k] = (wa * ta.detach().float() + wb * tb.detach().float()).to(torch.float32).contiguous()
        else:
            souped[k] = ta.detach().clone()
    return souped


@torch.no_grad()
def transform_peft_adapter_dir(
    src_dir: str | Path,
    dst_dir: str | Path,
    transform_mode: str = "tail_drop",
    *,
    tail_drop_frac: float = 0.35,
    min_keep_rank: int = 4,
    gd_scale: float = 1.0,
    cond_number: float = 10.0,
    seed: int = 42,
    classifier: Callable[[str], str] = classify_lora_module_name,
    target_bucket: str = "self_attn",
    output_dtype: str = "float32",
    soup_with: str | Path | None = None,
    soup_weight: float = 0.5,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Transform ``target_bucket`` LoRA pairs in a PEFT adapter directory via exact QR-SVD denoising.

    Leaves ``message_gate_down``, ``forget_gate_proj``, ``message_gate_proj``, and all non-target
    tensors 100% bit-identically untouched (verified before writing!). Never modifies ``src_dir``.
    When ``soup_with`` is provided, first computes an exact FP32 soup
    ``soup_weight * src + (1 - soup_weight) * soup_with`` before spectral denoising.
    """
    if transform_mode not in VALID_TRANSFORM_MODES:
        raise ValueError(f"Unsupported transform_mode {transform_mode!r}; expected one of {VALID_TRANSFORM_MODES}")
    dtype_key = str(output_dtype).strip().lower()
    if dtype_key not in DTYPE_BY_NAME:
        raise ValueError(f"Unsupported output_dtype {output_dtype!r}; expected one of {sorted(DTYPE_BY_NAME)}")
    target_torch_dtype = DTYPE_BY_NAME[dtype_key]

    src = _resolve_local_adapter_dir(src_dir)
    dst = Path(dst_dir).resolve()
    if src == dst:
        raise ValueError(f"dst_dir must differ from src_dir (refusing in-place overwrite of {src})")

    raw_tensors, metadata = _load_adapter_state_and_meta(src)
    scale, adapter_cfg = _read_adapter_scale(src)

    soup_dir_resolved: Path | None = None
    if soup_with is not None:
        soup_dir_resolved = _resolve_local_adapter_dir(soup_with)
        if soup_dir_resolved == dst:
            raise ValueError(f"dst_dir must differ from soup_with ({soup_dir_resolved})")
        soup_tensors, _ = _load_adapter_state_and_meta(soup_dir_resolved)
        raw_tensors = soup_state_dicts_fp32(raw_tensors, soup_tensors, weight_a=soup_weight)

    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"Destination directory already exists: {dst}")
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    pairs: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    non_pair_keys: list[str] = []
    for k in sorted(raw_tensors.keys()):
        m = _LORA_PAIR_RE.match(k)
        if m is None:
            non_pair_keys.append(k)
            continue
        mod_prefix, ab, adapter_suffix = m.group(1), m.group(2), m.group(3) or ""
        pairs[(mod_prefix, adapter_suffix)][ab] = k

    out_tensors: dict[str, torch.Tensor] = {k: raw_tensors[k].clone() for k in non_pair_keys}

    counts_by_bucket: dict[str, int] = defaultdict(int)
    untouched_keys: list[str] = list(non_pair_keys)
    transformed_modules = 0

    eff_ranks_before: list[float] = []
    eff_ranks_after: list[float] = []
    kept_ranks: list[int] = []
    energy_retaineds: list[float] = []
    tail_removeds: list[float] = []
    fp32_delta_rel_errs: list[float] = []
    bf16_roundtrip_rel_errs: list[float] = []

    for pair_idx, ((mod_prefix, _adapter_suffix), ab_map) in enumerate(sorted(pairs.items())):
        bucket = classifier(mod_prefix)
        counts_by_bucket[bucket] += 1

        if "A" not in ab_map or "B" not in ab_map:
            for k in ab_map.values():
                out_tensors[k] = raw_tensors[k].clone()
                untouched_keys.append(k)
            continue

        k_a, k_b = ab_map["A"], ab_map["B"]
        if target_bucket != "all" and bucket != target_bucket:
            out_tensors[k_a] = raw_tensors[k_a].clone()
            out_tensors[k_b] = raw_tensors[k_b].clone()
            untouched_keys.extend([k_a, k_b])
            continue

        A_orig = raw_tensors[k_a]
        B_orig = raw_tensors[k_b]
        A_f32 = A_orig.float()
        B_f32 = B_orig.float()
        dW_orig = (B_f32 @ A_f32) * scale
        orig_norm = max(float(dW_orig.norm().item()), 1e-8)

        if transform_mode == "identity_fp32":
            B_new, A_new = B_f32.contiguous(), A_f32.contiguous()
            qr0 = compact_lora_qr_svd(B_f32, A_f32, scale=scale)
            st = compute_spectral_stats(qr0.S, qr0.S)
            B_new, A_new = B_new.to(target_torch_dtype), A_new.to(target_torch_dtype)
        elif transform_mode in ("tail_drop", "svht_soft_tail", "svht_spectral"):
            B_new, A_new, st = svht_spectral_shrink(
                B_f32,
                A_f32,
                scale=scale,
                mode="soft_tail",
                tail_drop_frac=tail_drop_frac,
                min_keep_rank=min_keep_rank,
            )
            B_new, A_new = B_new.to(target_torch_dtype), A_new.to(target_torch_dtype)
        elif transform_mode in ("svht", "svht_gavish_donoho"):
            B_new, A_new, st = svht_spectral_shrink(
                B_f32,
                A_f32,
                scale=scale,
                mode="gavish_donoho",
                min_keep_rank=min_keep_rank,
                gd_scale=gd_scale,
            )
            B_new, A_new = B_new.to(target_torch_dtype), A_new.to(target_torch_dtype)
        elif transform_mode in ("svd_rebalance_fp32", "svd_rebalance_bf16"):
            B_new, A_new, st = rebalance_svd_gauge(
                B_f32,
                A_f32,
                cast_bf16=(transform_mode == "svd_rebalance_bf16"),
            )
        elif transform_mode in ("gauge_fp32", "gauge_bf16"):
            layer_seed = int(seed) + pair_idx * 1009
            B_new, A_new, st = apply_svd_gauge_rotation(
                B_f32,
                A_f32,
                cond_number=cond_number,
                seed=layer_seed,
                cast_bf16=(transform_mode == "gauge_bf16"),
            )
            qr0 = compact_lora_qr_svd(B_f32, A_f32, scale=scale)
            qr1 = compact_lora_qr_svd(B_new.float(), A_new.float(), scale=scale)
            st.update(compute_spectral_stats(qr0.S, qr1.S))
        else:
            raise RuntimeError(f"Unhandled transform_mode {transform_mode!r}")

        dW_new_f32 = (B_new.float() @ A_new.float()) * scale
        fp32_rel_err = float((dW_new_f32 - dW_orig).norm().item()) / orig_norm

        dW_new_bf16_rt = (B_new.to(torch.bfloat16).float() @ A_new.to(torch.bfloat16).float()) * scale
        bf16_rt_rel_err = float((dW_new_bf16_rt - dW_orig).norm().item()) / orig_norm

        out_tensors[k_a] = A_new.contiguous()
        out_tensors[k_b] = B_new.contiguous()
        transformed_modules += 1

        eff_ranks_before.append(float(st.get("eff_rank_before", 0.0)))
        eff_ranks_after.append(float(st.get("eff_rank_after", 0.0)))
        kept_ranks.append(int(st.get("kept_rank", int(B_orig.shape[1]))))
        energy_retaineds.append(float(st.get("energy_retained", 1.0)))
        tail_removeds.append(float(st.get("tail_removed_frac", 0.0)))
        fp32_delta_rel_errs.append(fp32_rel_err)
        bf16_roundtrip_rel_errs.append(bf16_rt_rel_err)

    for k in untouched_keys:
        t_src = raw_tensors[k]
        t_dst = out_tensors[k]
        if t_src.dtype != t_dst.dtype or t_src.shape != t_dst.shape or not torch.equal(t_src, t_dst):
            raise RuntimeError(f"Untouched tensor {k!r} was unexpectedly modified during transform!")

    for child in src.iterdir():
        if child.name in ("adapter_model.safetensors", "spectral_transform_telemetry.json"):
            continue
        if child.is_file():
            shutil.copy2(child, dst / child.name)

    save_metadata = dict(metadata)
    save_metadata["format"] = save_metadata.get("format", "pt")
    save_metadata["svht_transform_mode"] = str(transform_mode)
    save_file(out_tensors, str(dst / "adapter_model.safetensors"), metadata=save_metadata)

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 6) if vals else 0.0

    def _max(vals: list[float]) -> float:
        return round(max(vals), 6) if vals else 0.0

    telemetry: dict[str, Any] = {
        "src_dir": str(src),
        "dst_dir": str(dst),
        "soup_with": str(soup_dir_resolved) if soup_dir_resolved is not None else None,
        "soup_weight": float(soup_weight) if soup_dir_resolved is not None else None,
        "transform_mode": transform_mode,
        "target_bucket": target_bucket,
        "output_dtype": str(target_torch_dtype).replace("torch.", ""),
        "adapter_scale": scale,
        "adapter_r": adapter_cfg.get("r"),
        "adapter_lora_alpha": adapter_cfg.get("lora_alpha"),
        "counts_by_bucket": dict(counts_by_bucket),
        "transformed_modules": transformed_modules,
        "untouched_tensors": len(untouched_keys),
        "untouched_bit_exact_verified": True,
        "params": {
            "tail_drop_frac": float(tail_drop_frac),
            "min_keep_rank": int(min_keep_rank),
            "gd_scale": float(gd_scale),
            "cond_number": float(cond_number),
            "seed": int(seed),
        },
        "mean_eff_rank_before": _mean(eff_ranks_before),
        "mean_eff_rank_after": _mean(eff_ranks_after),
        "mean_kept_rank": round(sum(kept_ranks) / len(kept_ranks), 4) if kept_ranks else 0.0,
        "energy_retained": _mean(energy_retaineds),
        "tail_removed_frac": _mean(tail_removeds),
        "fp32_delta_rel_err": _mean(fp32_delta_rel_errs),
        "fp32_delta_rel_err_max": _max(fp32_delta_rel_errs),
        "bf16_roundtrip_delta_rel_err": _mean(bf16_roundtrip_rel_errs),
        "bf16_roundtrip_delta_rel_err_max": _max(bf16_roundtrip_rel_errs),
    }
    (dst / "spectral_transform_telemetry.json").write_text(
        json.dumps(telemetry, indent=2) + "\n",
        encoding="utf-8",
    )
    return telemetry


# =============================================================================
# 5. Standalone CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Deterministic SVHT / soft-tail spectral denoiser for PEFT LoRA adapters "
            "(reproduces arm2_sigreg_soup_fp32_svht)."
        )
    )
    parser.add_argument(
        "--adapter-dir",
        "--adapter_dir",
        "--src-dir",
        "--src_dir",
        dest="adapter_dir",
        required=True,
        help="Input PEFT LoRA adapter directory (or HF Hub repo ID).",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "--dst-dir",
        "--dst_dir",
        dest="output_dir",
        required=True,
        help="Destination directory for denoised PEFT LoRA adapter.",
    )
    parser.add_argument(
        "--mode",
        default="tail_drop",
        choices=list(VALID_TRANSFORM_MODES),
        help=(
            "Denoising mode: 'tail_drop' (default; soft-tail shrinkage used for arm2_sigreg_soup_fp32_svht), "
            "'svht' (Gavish-Donoho hard threshold), or diagnostic gauge modes."
        ),
    )
    parser.add_argument(
        "--tail-drop-frac",
        "--tail_drop_frac",
        dest="tail_drop_frac",
        type=float,
        default=0.35,
        help="Soft-tail shrinkage fraction of median singular value (default: 0.35).",
    )
    parser.add_argument(
        "--min-keep-rank",
        "--min_keep_rank",
        dest="min_keep_rank",
        type=int,
        default=4,
        help="Minimum number of leading singular modes guaranteed to be preserved (default: 4).",
    )
    parser.add_argument(
        "--gd-scale",
        "--gd_scale",
        dest="gd_scale",
        type=float,
        default=1.0,
        help="Multiplier on Gavish-Donoho threshold omega(beta) * median(S) for --mode svht (default: 1.0).",
    )
    parser.add_argument(
        "--target-bucket",
        "--target_bucket",
        dest="target_bucket",
        default="self_attn",
        help="M8-Fast LoRA bucket to denoise ('self_attn' default, or 'all').",
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16", "float16"],
        help="Output tensor dtype for denoised LoRA pairs (default: float32).",
    )
    parser.add_argument(
        "--soup-with",
        "--soup_with",
        dest="soup_with",
        default=None,
        help="Optional second PEFT adapter directory to FP32-soup with before denoising.",
    )
    parser.add_argument(
        "--soup-weight",
        "--soup_weight",
        dest="soup_weight",
        type=float,
        default=0.5,
        help="Weight on --adapter-dir during optional FP32 souping (default: 0.5; --soup-with gets 1 - weight).",
    )
    parser.add_argument(
        "--cond-number",
        "--cond_number",
        dest="cond_number",
        type=float,
        default=10.0,
        help="Condition number for diagnostic gauge_fp32 / gauge_bf16 modes (default: 10.0).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for gauge modes (default: 42).")
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overwrite --output-dir if it already exists (default: True).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    telemetry = transform_peft_adapter_dir(
        args.adapter_dir,
        args.output_dir,
        transform_mode=args.mode,
        tail_drop_frac=args.tail_drop_frac,
        min_keep_rank=args.min_keep_rank,
        gd_scale=args.gd_scale,
        cond_number=args.cond_number,
        seed=args.seed,
        target_bucket=args.target_bucket,
        output_dtype=args.dtype,
        soup_with=args.soup_with,
        soup_weight=args.soup_weight,
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(telemetry, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
