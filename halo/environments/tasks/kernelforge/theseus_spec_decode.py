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

"""Theseus 2.0 lossless 1-pass self-speculative decoder and Quiet-9 SWA bypass for Inkling-2-Mini.

Implements closed-form FP64 DUME ridge bridging, Song-2012 UCKA + D-MNN + SIGReg losses,
toggleable draft-only adapters with zero-drift frozen target parity, and exact rejection sampling.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopUnweightedRMSNorm,
    get_relative_distance,
)

from halo.kernels.circular_swa import disable_circular_swa_on_cache, is_circular_cache

logger = logging.getLogger(__name__)

# Tier-1 Quiet-9 non-boundary SWA bypass layers (respects all 4 AttnRes boundaries L00, L06, L12, L18
# and all 4 Full-Attention anchors L05, L11, L17, L23; keeps mid-loop SWA L07, L09-10, L13-15 & L16 intact).
QUIET9_PRE_CODA_SWA_LAYERS: tuple[int, ...] = (1, 2, 3, 4, 8)
QUIET9_CODA_SWA_LAYERS: tuple[int, ...] = (19, 20, 21, 22)
QUIET9_SWA_LAYERS: tuple[int, ...] = QUIET9_PRE_CODA_SWA_LAYERS + QUIET9_CODA_SWA_LAYERS

# Extended 15-layer non-boundary Quiet-SWA set (for ablation / backward compatibility).
QUIET15_PRE_CODA_SWA_LAYERS: tuple[int, ...] = (1, 2, 3, 4, 7, 8, 9, 10, 13, 14, 15)
QUIET15_SWA_LAYERS: tuple[int, ...] = QUIET15_PRE_CODA_SWA_LAYERS + QUIET9_CODA_SWA_LAYERS

CODA_LAYERS: tuple[int, ...] = (18, 19, 20, 21, 22, 23)
ATTNRES_BLOCK_BOUNDARY_MODULO: int = 6
FULL_ATTENTION_ANCHOR_MODULO: int = 5
VALID_DRAFT_MODES: tuple[str, ...] = ("target", "draft_zero_shot", "draft_varA", "draft_varB")
DEFAULT_THESEUS_DRAFT_K: int = 5


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Return exact byte-level SHA-256 hex digest for a PyTorch tensor."""
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def validate_quiet_swa_layers(
    layers: Sequence[int],
    *,
    num_hidden_layers: int = 24,
    block_stride: int = ATTNRES_BLOCK_BOUNDARY_MODULO,
) -> tuple[int, ...]:
    """Validate that every Quiet-SWA bypass layer avoids AttnRes boundaries and Full-Attention anchors."""
    validated: list[int] = []
    seen: set[int] = set()
    for raw_li in layers:
        li = int(raw_li)
        if li < 0 or li >= int(num_hidden_layers):
            raise ValueError(f"Quiet-SWA layer index L{li:02d} out of range [0, {num_hidden_layers}).")
        if li % block_stride == 0:
            raise ValueError(
                f"Cannot bypass AttnRes block-boundary layer L{li:02d} (layer_idx % {block_stride} == 0)."
            )
        if li % block_stride == block_stride - 1:
            raise ValueError(
                f"Cannot bypass Full-Attention anchor layer L{li:02d} (layer_idx % {block_stride} == {block_stride - 1})."
            )
        if li not in seen:
            seen.add(li)
            validated.append(li)
    return tuple(sorted(validated))


def snapshot_frozen_target_hashes(
    model: nn.Module,
    *,
    exclude_substrings: Sequence[str] = ("lora_A", "lora_B"),
) -> dict[str, str]:
    """Compute byte-exact SHA-256 hashes for every frozen base parameter on ``model``."""
    hashes: dict[str, str] = {}
    for name, param in model.named_parameters():
        if any(tok in name for tok in exclude_substrings):
            continue
        hashes[name] = tensor_sha256(param)
    return hashes


def verify_frozen_target_hashes(
    model: nn.Module,
    expected_hashes: Mapping[str, str],
    *,
    exclude_substrings: Sequence[str] = ("lora_A", "lora_B"),
) -> dict[str, Any]:
    """Verify zero byte-level drift on all snapshotted frozen target weights."""
    current = snapshot_frozen_target_hashes(model, exclude_substrings=exclude_substrings)
    drifted: list[str] = []
    missing: list[str] = []
    for name, exp_hash in expected_hashes.items():
        # ToggleableLoRALinear wraps ``attr`` as ``attr.base`` while keeping the exact same base Parameter.
        cur_hash = current.get(name)
        if cur_hash is None:
            alt_name = name.replace(".weight", ".base.weight").replace(".bias", ".base.bias")
            cur_hash = current.get(alt_name)
        if cur_hash is None:
            missing.append(name)
        elif cur_hash != exp_hash:
            drifted.append(name)
    if drifted or missing:
        raise RuntimeError(
            f"Frozen target SHA-256 verification failed: {len(drifted)} drifted ({drifted[:5]}), "
            f"{len(missing)} missing ({missing[:5]})."
        )
    return {"checked": len(expected_hashes), "drifted": 0, "missing": 0}


# =============================================================================
# 1. Closed-Form FP64 DUME Ridge Warm-Start (Diagonal + Exact Reduced-Rank SVD)
# =============================================================================


@torch.no_grad()
def fit_diag_plus_lowrank_ridge_fp64(
    x: torch.Tensor,
    y: torch.Tensor,
    rank: int,
    *,
    ridge_lambda_diag: float = 1e-2,
    ridge_lambda_lr: float = 1.0,
    diag_clip: float = 20.0,
    x_val: torch.Tensor | None = None,
    y_val: torch.Tensor | None = None,
    lambda_grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Closed-form FP64 DUME solver for ``Y ~= X * diag(s) + (X @ W_down^T) @ W_up^T + b``.

    Performs a single eigendecomposition of the centered Gram matrix ``Xc^T Xc`` and runs
    alternating whitened Eckart-Young rank-``r`` SVD + closed-form per-channel diagonal updates.
    """
    x2 = x.detach().reshape(-1, x.shape[-1]).to(torch.float64)
    y2 = y.detach().reshape(-1, y.shape[-1]).to(torch.float64)
    n, d = x2.shape
    if y2.shape != (n, d):
        raise ValueError(f"Shape mismatch: X={tuple(x2.shape)}, Y={tuple(y2.shape)}")
    r_eff = min(max(1, int(rank)), d)

    x_mean = x2.mean(dim=0, keepdim=True)
    y_mean = y2.mean(dim=0, keepdim=True)
    xc = x2 - x_mean
    yc = y2 - y_mean

    gram = xc.T @ xc
    gram = 0.5 * (gram + gram.T)
    rhs_full = xc.T @ yc
    x_var = gram.diagonal().clamp_min(1e-12)
    mean_var = float(x_var.mean().item())
    lam_d_abs = float(ridge_lambda_diag) * max(mean_var, 1e-6)
    eigvals_base, eigvecs = torch.linalg.eigh(gram)
    eigvals_base = eigvals_base.clamp_min(0.0)
    qt_rhs_full = eigvecs.T @ rhs_full

    if x_val is not None and y_val is not None:
        xv = x_val.detach().reshape(-1, d).to(device=x2.device, dtype=torch.float64)
        yv = y_val.detach().reshape(-1, d).to(device=x2.device, dtype=torch.float64)
        yv_var = float((yv - yv.mean(dim=0, keepdim=True)).pow(2).sum().clamp_min(1e-12).item())
    else:
        xv, yv, yv_var = None, None, 1.0

    candidates = (
        [float(v) for v in lambda_grid]
        if (lambda_grid is not None and len(lambda_grid) > 0)
        else [float(ridge_lambda_lr)]
    )
    best_sol: dict[str, Any] | None = None
    best_score = float("inf")
    ss_tot = float(yc.pow(2).sum().clamp_min(1e-12).item())
    r2_raw_tr = float(1.0 - (y2 - x2).pow(2).sum().item() / ss_tot)
    s_marginal = ((xc * yc).sum(dim=0) / (x_var + lam_d_abs)).clamp(-diag_clip, diag_clip)
    pred_diag_marg = x2 * s_marginal.unsqueeze(0) + (y_mean.squeeze(0) - x_mean.squeeze(0) * s_marginal).unsqueeze(0)
    r2_diag_tr = float(1.0 - (y2 - pred_diag_marg).pow(2).sum().item() / ss_tot)

    for lam_rel in candidates:
        lam_abs = max(float(lam_rel) * max(mean_var, 1e-6), 1e-8)
        sqrt_eig = (eigvals_base + lam_abs).sqrt()
        inv_sqrt = (eigvals_base + lam_abs).rsqrt()
        inv_eig = inv_sqrt * inv_sqrt

        m_full = eigvecs @ (inv_eig.unsqueeze(1) * qt_rhs_full)
        s = m_full.diagonal().clamp(-diag_clip, diag_clip).clone()
        n_alt = 4 if d <= 256 else 2
        w_down = torch.zeros((r_eff, d), device=x2.device, dtype=torch.float64)
        w_up = torch.zeros((d, r_eff), device=x2.device, dtype=torch.float64)

        for _ in range(n_alt):
            m_res = m_full - torch.diag(s)
            whitened = sqrt_eig.unsqueeze(1) * (eigvecs.T @ m_res)
            u_q, sv, vh = torch.linalg.svd(whitened, full_matrices=False)
            u_qr = u_q[:, :r_eff]
            sv_r = sv[:r_eff].clamp_min(0.0)
            vh_r = vh[:r_eff, :]
            sqrt_sv = sv_r.sqrt()

            w_down_t = (eigvecs @ (inv_sqrt.unsqueeze(1) * u_qr)) * sqrt_sv.unsqueeze(0)
            w_down = w_down_t.T.contiguous()
            w_up = (vh_r.T * sqrt_sv.unsqueeze(0)).contiguous()

            gram_mr_diag = ((gram @ w_down_t) * w_up).sum(dim=1)
            s = ((rhs_full.diagonal() - gram_mr_diag) / (x_var + lam_d_abs)).clamp(-diag_clip, diag_clip)

        b = (y_mean.squeeze(0) - x_mean.squeeze(0) * s - (x_mean.squeeze(0) @ w_down.T) @ w_up.T).contiguous()

        if xv is not None and yv is not None:
            pred_v = xv * s.unsqueeze(0) + (xv @ w_down.T) @ w_up.T + b.unsqueeze(0)
            score = float((yv - pred_v).pow(2).mean().item())
            r2_v: float | None = float(1.0 - (yv - pred_v).pow(2).sum().item() / yv_var)
        else:
            pred_tr = x2 * s.unsqueeze(0) + (x2 @ w_down.T) @ w_up.T + b.unsqueeze(0)
            score = float((y2 - pred_tr).pow(2).mean().item())
            r2_v = None

        if score < best_score:
            best_score = score
            pred_tr = x2 * s.unsqueeze(0) + (x2 @ w_down.T) @ w_up.T + b.unsqueeze(0)
            r2_tr = float(1.0 - (y2 - pred_tr).pow(2).sum().item() / ss_tot)
            b_full = y_mean.squeeze(0) - x_mean.squeeze(0) @ m_full
            pred_full_tr = x2 @ m_full + b_full.unsqueeze(0)
            r2_full_tr = float(1.0 - (y2 - pred_full_tr).pow(2).sum().item() / ss_tot)
            r2_full_v: float | None = None
            if xv is not None and yv is not None:
                pred_full_v = xv @ m_full + b_full.unsqueeze(0)
                r2_full_v = float(1.0 - (yv - pred_full_v).pow(2).sum().item() / yv_var)
            best_sol = {
                "diag_scale": s,
                "lr_down": w_down,
                "lr_up": w_up,
                "bias": b,
                "best_lambda_rel": float(lam_rel),
                "train_r2_raw_identity": round(r2_raw_tr, 6),
                "train_r2_diag_only": round(r2_diag_tr, 6),
                "train_r2_diag_plus_lr": round(r2_tr, 6),
                "train_r2_full_ridge_ref": round(r2_full_tr, 6),
                "val_r2_diag_plus_lr": round(r2_v, 6) if r2_v is not None else None,
                "val_r2_full_ridge_ref": round(r2_full_v, 6) if r2_full_v is not None else None,
            }

    assert best_sol is not None
    return best_sol


# =============================================================================
# 2. Theseus 2.0 Representational Alignment Losses & SIGReg Manifold Shield
# =============================================================================


class SIGRegManifoldShield(nn.Module):
    """O(D) Sketched Isotropic Gaussian Regularizer (LeJEPA SIGReg, arXiv:2511.08544).

    Centers and RMS-normalizes activations per token so isotropic covariance (high RankMe)
    is preserved without fighting Inkling-2-Mini's late-layer residual stream norms.
    """

    def __init__(
        self,
        num_slices: int = 64,
        num_knots: int = 17,
        t_max: float = 3.0,
        weight: float = 0.02,
        max_tokens: int = 2048,
    ) -> None:
        super().__init__()
        self.num_slices = int(num_slices)
        self.weight = float(weight)
        self.max_tokens = int(max_tokens)

        knots = torch.linspace(-t_max, t_max, num_knots, dtype=torch.float32)
        dt = float((2.0 * t_max) / max(1, num_knots - 1))
        gauss_w = torch.exp(-0.5 * knots.pow(2)) * dt
        gauss_w[0] *= 0.5
        gauss_w[-1] *= 0.5
        target_cf = torch.exp(-0.5 * knots.pow(2))

        self.register_buffer("knots", knots, persistent=False)
        self.register_buffer("gauss_weights", gauss_w, persistent=False)
        self.register_buffer("target_cf", target_cf, persistent=False)

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        x = activations.reshape(-1, activations.shape[-1]).float()
        n, d = x.shape
        if n < 4:
            return x.sum() * 0.0
        if self.max_tokens > 0 and n > self.max_tokens:
            stride = max(1, n // self.max_tokens)
            x = x[::stride][: self.max_tokens]

        x = x - x.mean(dim=0, keepdim=True)
        rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        x = x / rms

        dirs = torch.randn(d, self.num_slices, device=x.device, dtype=torch.float32)
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)

        proj = x @ dirs
        angles = proj.unsqueeze(-1) * self.knots.view(1, 1, -1)
        cos_mean = angles.cos().mean(dim=0)
        sin_mean = angles.sin().mean(dim=0)

        diff_sq = (cos_mean - self.target_cf.view(1, -1)).pow(2) + sin_mean.pow(2)
        epps_pulley = (diff_sq * self.gauss_weights.view(1, -1)).sum(dim=-1).mean()
        return self.weight * epps_pulley


def _hsic_unbiased_torch(k: torch.Tensor, l_mat: torch.Tensor) -> torch.Tensor:
    m = k.shape[0]
    if m < 4:
        raise ValueError(f"Song et al. (2012) unbiased HSIC requires m >= 4, got {m}.")
    off_diag = ~torch.eye(m, dtype=torch.bool, device=k.device)
    kt = k * off_diag
    lt = l_mat * off_diag
    term_trace = (kt * lt).sum()
    kt_rs = kt.sum(dim=1)
    lt_rs = lt.sum(dim=1)
    term_prod = (kt_rs.sum() * lt_rs.sum()) / float((m - 1) * (m - 2))
    term_cross = (2.0 / float(m - 2)) * (kt_rs * lt_rs).sum()
    return (term_trace + term_prod - term_cross) / float(m * (m - 3))


def precentered_ucka_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    *,
    row_normalize: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Pre-centered Song et al. (2012) Unbiased Linear CKA dissimilarity loss (``1 - UCKA``) in FP32."""
    a = student.reshape(-1, student.shape[-1]).float()
    b = teacher.detach().reshape(-1, teacher.shape[-1]).float()
    if row_normalize:
        a = F.normalize(a, p=2, dim=-1, eps=eps)
        b = F.normalize(b, p=2, dim=-1, eps=eps)
    ac = a - a.mean(dim=0, keepdim=True)
    bc = b - b.mean(dim=0, keepdim=True)
    k_mat = ac @ ac.T
    l_mat = bc @ bc.T
    h_kl = _hsic_unbiased_torch(k_mat, l_mat)
    h_kk = _hsic_unbiased_torch(k_mat, k_mat)
    h_ll = _hsic_unbiased_torch(l_mat, l_mat)
    denom = torch.sqrt(h_kk.clamp_min(eps) * h_ll.clamp_min(eps)).clamp_min(eps)
    return 1.0 - (h_kl / denom).clamp(-1.0, 1.0)


def dmnn_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    *,
    k: int = 16,
    tau: float = 0.35,
    center: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Support-finite Differentiable Mutual Nearest Neighbors loss ``E_i[KL(P_teacher_topk || Q_student_full)]``."""
    a = student.reshape(-1, student.shape[-1]).float()
    b = teacher.detach().reshape(-1, teacher.shape[-1]).float()
    n = a.shape[0]
    if n < 2:
        return a.sum() * 0.0
    k_eff = min(int(k), n - 1)
    if center:
        a = a - a.mean(dim=0, keepdim=True)
        b = b - b.mean(dim=0, keepdim=True)
    an = F.normalize(a, p=2, dim=-1, eps=eps)
    bn = F.normalize(b, p=2, dim=-1, eps=eps)

    eye = torch.eye(n, dtype=torch.bool, device=a.device)
    st = (an @ an.T).masked_fill(eye, float("-inf"))
    sg = (bn @ bn.T).masked_fill(eye, float("-inf"))

    topk_vals, topk_idx = torch.topk(sg, k=k_eff, dim=-1)
    log_p_topk = F.log_softmax(topk_vals / float(tau), dim=-1)
    p_topk = log_p_topk.exp()

    log_q_all = F.log_softmax(st / float(tau), dim=-1)
    log_q_topk = log_q_all.gather(-1, topk_idx)
    return (p_topk * (log_p_topk - log_q_topk)).sum(dim=-1).mean()


def rep_norm_mse_loss(student: torch.Tensor, teacher: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Scale-normalized MSE aligning both representation direction and L2 norm."""
    s = student.reshape(-1, student.shape[-1]).float()
    t = teacher.detach().reshape(-1, teacher.shape[-1]).float()
    denom = t.pow(2).mean().clamp_min(eps)
    return (s - t).pow(2).mean() / denom


def forward_kl_mixture_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    w_t10: float = 0.4,
    w_t07: float = 0.6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Forward KL mixture ``w_t10 * KL(p_T(1.0) || p_S(1.0)) + w_t07 * KL(p_T(0.7) || p_S(0.7))``."""
    from halo.kernels.distillation_divergences import (  # noqa: PLC0415
        fused_distillation_divergences_enabled,
        fused_forward_kl_vocab_sum,
    )

    zs_raw = student_logits.reshape(-1, student_logits.shape[-1])
    zt_raw = teacher_logits.detach().reshape(-1, teacher_logits.shape[-1])

    if zs_raw.is_cuda and zt_raw.is_cuda and fused_distillation_divergences_enabled():
        # fused_forward_kl_vocab_sum scales by T**2; divide by 0.7**2 to match unscaled KL(p_T(0.7) || p_S(0.7)).
        kl_10 = fused_forward_kl_vocab_sum(zs_raw, zt_raw, temperature=1.0).mean()
        kl_07 = (fused_forward_kl_vocab_sum(zs_raw, zt_raw, temperature=0.7) / (0.7 * 0.7)).mean()
        loss = float(w_t10) * kl_10 + float(w_t07) * kl_07
        with torch.no_grad():
            zs_f = zs_raw.detach().float()
            zt_f = zt_raw.float()
            top1 = float((zs_f.argmax(dim=-1) == zt_f.argmax(dim=-1)).float().mean().item())
            p_t07 = F.softmax(zt_f / 0.7, dim=-1)
            p_s07 = F.softmax(zs_f / 0.7, dim=-1)
            alpha07 = float(torch.minimum(p_t07, p_s07).sum(dim=-1).clamp(0.0, 1.0).mean().item())
    else:
        zs = zs_raw.float()
        zt = zt_raw.float()
        lp_t10 = F.log_softmax(zt, dim=-1)
        lp_s10 = F.log_softmax(zs, dim=-1)
        kl_10 = (lp_t10.exp() * (lp_t10 - lp_s10)).sum(dim=-1).mean()

        lp_t07 = F.log_softmax(zt / 0.7, dim=-1)
        lp_s07 = F.log_softmax(zs / 0.7, dim=-1)
        kl_07 = (lp_t07.exp() * (lp_t07 - lp_s07)).sum(dim=-1).mean()

        loss = float(w_t10) * kl_10 + float(w_t07) * kl_07
        with torch.no_grad():
            top1 = float((zs.argmax(dim=-1) == zt.argmax(dim=-1)).float().mean().item())
            alpha07 = float(torch.minimum(lp_t07.exp(), lp_s07.exp()).sum(dim=-1).clamp(0.0, 1.0).mean().item())
    return loss, {
        "kl_t10": float(kl_10.detach().item()),
        "kl_t07": float(kl_07.detach().item()),
        "top1": top1,
        "alpha_t07": alpha07,
    }


def theseus2_multi_layer_rep_loss(
    student_layers: Sequence[torch.Tensor],
    teacher_layers: Sequence[torch.Tensor],
    *,
    sigreg_shield: SIGRegManifoldShield | None = None,
    ucka_weight: float = 1.0,
    dmnn_weight: float = 0.25,
    dmnn_k: int = 16,
    dmnn_tau: float = 0.35,
    sigreg_weight: float = 0.02,
    use_dual_ucka: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute Theseus 2.0 multi-layer representation alignment (UCKA + D-MNN) and SIGReg shield."""
    if len(student_layers) != len(teacher_layers) or len(student_layers) == 0:
        raise ValueError("student_layers and teacher_layers must be non-empty sequences of equal length.")
    rep_terms: list[torch.Tensor] = []
    sig_terms: list[torch.Tensor] = []
    ucka_vals: list[float] = []
    dmnn_vals: list[float] = []
    sig_vals: list[float] = []

    if sigreg_weight > 0.0 and sigreg_shield is None:
        sigreg_shield = SIGRegManifoldShield(weight=sigreg_weight).to(student_layers[0].device)

    for s_l, t_l in zip(student_layers, teacher_layers, strict=True):
        if use_dual_ucka:
            u_loss = 0.5 * precentered_ucka_loss(s_l, t_l, row_normalize=False) + 0.5 * precentered_ucka_loss(
                s_l, t_l, row_normalize=True
            )
        else:
            u_loss = precentered_ucka_loss(s_l, t_l, row_normalize=True)
        d_loss = dmnn_loss(s_l, t_l, k=dmnn_k, tau=dmnn_tau, center=True)
        rep_terms.append(float(ucka_weight) * u_loss + float(dmnn_weight) * d_loss)
        ucka_vals.append(float(u_loss.detach().item()))
        dmnn_vals.append(float(d_loss.detach().item()))

        if sigreg_weight > 0.0 and sigreg_shield is not None:
            if sigreg_shield.knots.device != s_l.device:
                sigreg_shield = sigreg_shield.to(s_l.device)
            s_pen = sigreg_shield(s_l)
            if sigreg_shield.weight > 0.0 and abs(sigreg_shield.weight - sigreg_weight) > 1e-12:
                s_pen = s_pen * (float(sigreg_weight) / sigreg_shield.weight)
            sig_terms.append(s_pen)
            sig_vals.append(float(s_pen.detach().item()))

    rep_loss = torch.stack(rep_terms).mean()
    sig_loss = torch.stack(sig_terms).mean() if sig_terms else rep_loss.new_tensor(0.0)
    stats = {
        "ucka_loss": float(sum(ucka_vals) / len(ucka_vals)),
        "dmnn_loss": float(sum(dmnn_vals) / len(dmnn_vals)),
        "sigreg_loss": float(sum(sig_vals) / len(sig_vals)) if sig_vals else 0.0,
    }
    return rep_loss, sig_loss, stats


def compute_rankme(x: np.ndarray | torch.Tensor, eps: float = 1e-12) -> float:
    """Compute RankMe effective spectral rank ``exp(-sum p_i log p_i)`` on a centered ``[N, D]`` matrix."""
    arr = x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float64)
    x2 = np.asarray(arr, dtype=np.float64)
    if x2.ndim != 2 or x2.shape[0] < 2:
        return 1.0
    xc = x2 - x2.mean(axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    s_sum = float(s.sum())
    if s_sum <= eps:
        return 1.0
    p = s / s_sum
    p = p[p > eps]
    ent = float(-(p * np.log(p)).sum())
    return round(float(math.exp(ent)), 3)


# =============================================================================
# 3. Compact Draft-Only Modules (< 25 MiB BF16, Zero Frozen Target Edits)
# =============================================================================


class DiagonalLowRankBridge(nn.Module):
    """FP64 Ridge-warmstarted diagonal + low-rank bridge with zero-initialized SwiGLU residual."""

    def __init__(
        self,
        hidden_size: int,
        rank: int = 256,
        mlp_rank: int = 256,
        num_cross_inputs: int = 0,
        rms_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.mlp_rank = int(mlp_rank)
        self.num_cross_inputs = int(num_cross_inputs)

        self.diag_scale = nn.Parameter(torch.ones(self.hidden_size))
        self.lr_down = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.lr_up = nn.Linear(self.rank, self.hidden_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(self.hidden_size))

        nn.init.normal_(self.lr_down.weight, std=0.02 / math.sqrt(self.hidden_size))
        nn.init.zeros_(self.lr_up.weight)

        self.in_norm = Inkling2LoopUnweightedRMSNorm(eps=rms_eps)
        self.mlp_gate_up = nn.Linear(self.hidden_size, 2 * self.mlp_rank, bias=False)
        self.mlp_down = nn.Linear(self.mlp_rank, self.hidden_size, bias=False)
        nn.init.kaiming_uniform_(self.mlp_gate_up.weight, a=math.sqrt(5))
        nn.init.zeros_(self.mlp_down.weight)

        self.cross_projs = nn.ModuleList(
            [nn.Linear(self.hidden_size, 2 * self.mlp_rank, bias=False) for _ in range(self.num_cross_inputs)]
        )
        for cp in self.cross_projs:
            nn.init.zeros_(cp.weight)

    @torch.no_grad()
    def warmstart_ridge(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        ridge_lambda_diag: float = 1e-2,
        ridge_lambda_lr: float = 1.0,
        x_val: torch.Tensor | None = None,
        y_val: torch.Tensor | None = None,
        lambda_grid: Sequence[float] | None = (0.05, 0.25, 1.0, 4.0),
    ) -> dict[str, Any]:
        sol = fit_diag_plus_lowrank_ridge_fp64(
            x,
            y,
            rank=self.rank,
            ridge_lambda_diag=ridge_lambda_diag,
            ridge_lambda_lr=ridge_lambda_lr,
            x_val=x_val,
            y_val=y_val,
            lambda_grid=lambda_grid,
        )
        dev = self.diag_scale.device
        dt = self.diag_scale.dtype
        self.diag_scale.copy_(sol["diag_scale"].to(device=dev, dtype=dt))
        self.lr_down.weight.copy_(sol["lr_down"].to(device=dev, dtype=dt))
        self.lr_up.weight.copy_(sol["lr_up"].to(device=dev, dtype=dt))
        self.bias.copy_(sol["bias"].to(device=dev, dtype=dt))
        self.mlp_down.weight.zero_()
        for cp in self.cross_projs:
            cp.weight.zero_()
        return {k: v for k, v in sol.items() if k not in ("diag_scale", "lr_down", "lr_up", "bias")}

    def forward(self, x: torch.Tensor, cross_inputs: tuple[torch.Tensor, ...] = ()) -> torch.Tensor:
        out_dtype = x.dtype
        w_dtype = self.diag_scale.dtype
        xf = x.to(w_dtype)

        y_lin = xf * self.diag_scale + self.lr_up(self.lr_down(xf)) + self.bias

        xn = self.in_norm(xf)
        gu = self.mlp_gate_up(xn)
        if self.num_cross_inputs > 0 and cross_inputs:
            for cp, cx in zip(self.cross_projs, cross_inputs, strict=False):
                gu = gu + cp(self.in_norm(cx.to(w_dtype)))
        gate, up = gu.chunk(2, dim=-1)
        y_nl = self.mlp_down(F.silu(gate) * up)
        return (y_lin + y_nl).to(out_dtype)


class ToggleableLoRALinear(nn.Module):
    """Wraps a frozen ``nn.Linear`` with a draft-only LoRA adapter (bit-exact ``self.base(x)`` when inactive)."""

    def __init__(self, base_linear: nn.Linear, r: int = 32, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base_linear
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.active: bool = False

        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @property
    def weight(self) -> nn.Parameter:
        return self.base.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.active:
            return self.base(x)
        base_out = self.base(x)
        xa = x.to(self.lora_A.dtype)
        delta = F.linear(F.linear(xa, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(base_out.dtype)


class QuietSWATokenMixer(nn.Module):
    """Zero-KV tokenwise gated SwiGLU mixer replacing bypassed Quiet-SWA attention in ``L19..L22``."""

    def __init__(self, hidden_size: int, rank: int = 96, rms_eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = Inkling2LoopUnweightedRMSNorm(eps=rms_eps)
        self.gate_up = nn.Linear(hidden_size, 2 * rank, bias=False)
        self.down = nn.Linear(rank, hidden_size, bias=False)
        nn.init.kaiming_uniform_(self.gate_up.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dtype = self.gate_up.weight.dtype
        xn = self.norm(x.to(w_dtype))
        gate, up = self.gate_up(xn).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up).to(x.dtype)


class FinalExitAdapter(nn.Module):
    """Zero-init low-rank residual adapter applied to post-norm ``h_final`` right before ``lm_head``."""

    def __init__(self, hidden_size: int, rank: int = 64) -> None:
        super().__init__()
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dtype = self.down.weight.dtype
        delta = self.up(self.down(x.to(w_dtype)))
        return x + delta.to(x.dtype)


def resolve_backbone_and_head(model: nn.Module) -> tuple[nn.Module, nn.Linear, nn.Module]:
    """Return ``(text_backbone, lm_head, logit_softcap)`` for Inkling2Loop CausalLM or VLM wrappers."""
    inner = model
    if hasattr(inner, "get_base_model") and callable(inner.get_base_model) and not hasattr(inner, "lm_head"):
        inner = inner.get_base_model()
    if hasattr(inner, "model") and hasattr(inner.model, "language_model"):
        backbone = inner.model.language_model
    elif hasattr(inner, "model") and hasattr(inner.model, "layers"):
        backbone = inner.model
    else:
        raise ValueError(f"Unsupported Inkling2Loop model wrapper: {type(model).__name__}")
    return backbone, inner.lm_head, inner.logit_softcap


def _run_quiet_swa_bypassed_layer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    *,
    mixer: QuietSWATokenMixer | None = None,
    conv_mask: torch.Tensor | None = None,
    cache: DynamicCache | None = None,
    cache_offset: int = 0,
    **kwargs: Any,
) -> torch.Tensor:
    """Fast forward for a non-boundary Quiet-SWA layer bypassing attention, KV updates, and ``post_attn_conv``."""
    if getattr(layer, "is_block_boundary", False):
        raise ValueError("Quiet-SWA bypass must never be applied to an AttnRes block-boundary layer.")
    dtype = hidden_states.dtype
    residual = hidden_states.float() + mixer(hidden_states).float() if mixer is not None else hidden_states.float()

    mlp_in = layer.mlp_input(block_states, residual)[0]
    mlp_out = layer.mlp(layer.post_attention_layernorm(mlp_in).to(dtype))
    mlp_out = layer.post_mlp_convolution(
        mlp_out, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )
    return (residual + mlp_out).to(dtype)


@dataclass(frozen=True)
class TheseusDraftConfig:
    """Architecture and Quiet-SWA bypass specification for a Theseus 2.0 draft checkpoint."""

    variant: str
    quiet_pre_coda_layers: tuple[int, ...] = ()
    quiet_coda_layers: tuple[int, ...] = ()
    bridge_h_rank: int = 256
    bridge_h_mlp_rank: int = 256
    bridge_b12_rank: int = 128
    bridge_b12_mlp_rank: int = 128
    coda_lora_r: int = 32
    coda_lora_alpha: float = 32.0
    quiet_mixer_rank: int = 96
    exit_adapter_rank: int = 64
    attach_coda_lora: bool = True

    @property
    def quiet_swa_layers(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.quiet_pre_coda_layers) | set(self.quiet_coda_layers)))

    @property
    def default_draft_mode(self) -> str:
        return "draft_varB" if (self.quiet_pre_coda_layers or self.quiet_coda_layers) else "draft_varA"


def infer_theseus_draft_config(
    state_dict: Mapping[str, torch.Tensor],
    *,
    metadata: Mapping[str, str] | None = None,
    checkpoint_path: str | Path | None = None,
) -> TheseusDraftConfig:
    """Infer ``TheseusDraftConfig`` directly from checkpoint tensor shapes and optional safetensors metadata."""
    meta = dict(metadata or {})
    required = (
        "bridge_h.lr_down.weight",
        "bridge_h.mlp_down.weight",
        "bridge_b12.lr_down.weight",
        "bridge_b12.mlp_down.weight",
        "final_exit_adapter.down.weight",
    )
    missing = [k for k in required if k not in state_dict]
    if missing:
        raise ValueError(f"Invalid Theseus draft checkpoint; missing required tensor keys: {missing}")

    bridge_h_rank = int(state_dict["bridge_h.lr_down.weight"].shape[0])
    bridge_h_mlp_rank = int(state_dict["bridge_h.mlp_down.weight"].shape[1])
    bridge_b12_rank = int(state_dict["bridge_b12.lr_down.weight"].shape[0])
    bridge_b12_mlp_rank = int(state_dict["bridge_b12.mlp_down.weight"].shape[1])
    exit_adapter_rank = int(state_dict["final_exit_adapter.down.weight"].shape[0])

    lora_a_keys = sorted(k for k in state_dict if k.startswith("lora.") and k.endswith(".lora_A"))
    attach_coda_lora = len(lora_a_keys) > 0
    coda_lora_r = int(state_dict[lora_a_keys[0]].shape[0]) if attach_coda_lora else 32
    coda_lora_alpha = float(meta["coda_lora_alpha"]) if "coda_lora_alpha" in meta else float(coda_lora_r)

    mixer_down_keys = sorted(
        k for k in state_dict if k.startswith("quiet_coda_mixers.") and k.endswith(".down.weight")
    )
    if mixer_down_keys:
        quiet_coda_layers = tuple(sorted(int(k.split(".")[1]) for k in mixer_down_keys))
        quiet_mixer_rank = int(state_dict[mixer_down_keys[0]].shape[1])
        if "quiet_pre_coda_layers" in meta:
            parsed_pre = json.loads(meta["quiet_pre_coda_layers"])
            quiet_pre_coda_layers = tuple(int(x) for x in parsed_pre)
        else:
            fname = Path(checkpoint_path).name.lower() if checkpoint_path is not None else ""
            if "quiet15" in fname or "turbo_draft" in fname:
                quiet_pre_coda_layers = QUIET15_PRE_CODA_SWA_LAYERS
            else:
                quiet_pre_coda_layers = QUIET9_PRE_CODA_SWA_LAYERS
        variant = meta.get("variant", "quiet9_turbo" if len(quiet_pre_coda_layers) == 5 else "quiet_swa_turbo")
    else:
        quiet_coda_layers = ()
        quiet_pre_coda_layers = ()
        quiet_mixer_rank = int(meta.get("quiet_mixer_rank", 96))
        variant = meta.get("variant", "fullswa")

    return TheseusDraftConfig(
        variant=variant,
        quiet_pre_coda_layers=validate_quiet_swa_layers(quiet_pre_coda_layers),
        quiet_coda_layers=validate_quiet_swa_layers(quiet_coda_layers),
        bridge_h_rank=bridge_h_rank,
        bridge_h_mlp_rank=bridge_h_mlp_rank,
        bridge_b12_rank=bridge_b12_rank,
        bridge_b12_mlp_rank=bridge_b12_mlp_rank,
        coda_lora_r=coda_lora_r,
        coda_lora_alpha=coda_lora_alpha,
        quiet_mixer_rank=quiet_mixer_rank,
        exit_adapter_rank=exit_adapter_rank,
        attach_coda_lora=attach_coda_lora,
    )


class Quiet9SWABypassContext:
    """Scoped context manager validating and activating non-boundary Quiet-9 SWA bypass layers.

    Guarantees all 4 AttnRes block boundaries (``layer_idx % 6 == 0``) and all 4 Full-Attention
    anchors (``layer_idx % 6 == 5``) stay unbypassed, and restores prior adapter state on exit.
    """

    def __init__(
        self,
        adapter: TheseusDraftAdapter | None = None,
        *,
        pre_coda_layers: Sequence[int] | None = None,
        coda_layers: Sequence[int] | None = None,
        num_hidden_layers: int = 24,
        activate_draft_mode: bool = True,
    ) -> None:
        self.adapter = adapter
        n_layers = int(adapter.num_hidden_layers) if adapter is not None else int(num_hidden_layers)
        raw_pre = (
            pre_coda_layers
            if pre_coda_layers is not None
            else (
                adapter.quiet_pre_coda_layers
                if (adapter is not None and adapter.quiet_pre_coda_layers)
                else QUIET9_PRE_CODA_SWA_LAYERS
            )
        )
        raw_coda = (
            coda_layers
            if coda_layers is not None
            else (
                adapter.quiet_coda_layers
                if (adapter is not None and adapter.quiet_coda_layers)
                else QUIET9_CODA_SWA_LAYERS
            )
        )
        self.pre_coda_layers: tuple[int, ...] = validate_quiet_swa_layers(raw_pre, num_hidden_layers=n_layers)
        self.coda_layers: tuple[int, ...] = validate_quiet_swa_layers(raw_coda, num_hidden_layers=n_layers)
        self.bypassed_layers: frozenset[int] = frozenset(self.pre_coda_layers) | frozenset(self.coda_layers)
        self.activate_draft_mode = bool(activate_draft_mode)
        self._prev_state: tuple[tuple[int, ...], tuple[int, ...], str] | None = None

    def is_layer_bypassed(self, layer_idx: int) -> bool:
        """Return ``True`` iff ``layer_idx`` is in the validated non-boundary Quiet-SWA bypass set."""
        return int(layer_idx) in self.bypassed_layers

    def __enter__(self) -> Quiet9SWABypassContext:
        if self.adapter is not None:
            backbone = self.adapter.backbone
            for li in self.bypassed_layers:
                if getattr(backbone.layers[li], "is_block_boundary", False):
                    raise ValueError(f"Backbone layer L{li:02d} is an AttnRes block boundary and cannot be bypassed.")
            self._prev_state = (
                self.adapter.quiet_pre_coda_layers,
                self.adapter.quiet_coda_layers,
                self.adapter.mode,
            )
            self.adapter.quiet_pre_coda_layers = self.pre_coda_layers
            self.adapter.quiet_coda_layers = self.coda_layers
            self.adapter.quiet_pre_coda_set = frozenset(self.pre_coda_layers)
            self.adapter.quiet_coda_set = frozenset(self.coda_layers)
            if self.activate_draft_mode:
                self.adapter.set_mode("draft_varB")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.adapter is not None and self._prev_state is not None:
            prev_pre, prev_coda, prev_mode = self._prev_state
            self.adapter.quiet_pre_coda_layers = prev_pre
            self.adapter.quiet_coda_layers = prev_coda
            self.adapter.quiet_pre_coda_set = frozenset(prev_pre)
            self.adapter.quiet_coda_set = frozenset(prev_coda)
            self.adapter.set_mode(prev_mode)
            self._prev_state = None


class TheseusDraftAdapter(nn.Module):
    """Compact draft-only controller for Theseus 2.0 lossless 1-pass self-speculative decoding.

    Supports both ``VarA2_Theseus2_FullSWA`` (``quiet_*_layers=()``, Coda LoRA on ``L18..L23``)
    and ``VarB2_Quiet9_Turbo`` (bypassing non-boundary ``L01..04, L08, L19..22`` with tokenwise
    SwiGLU mixers on ``L19..L22`` and Coda LoRA on ``L18, L23``). In ``target`` mode, all LoRA
    wrappers short-circuit directly to the frozen base weights with ``max_abs == 0.0`` parity.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        quiet_pre_coda_layers: Sequence[int] = (),
        quiet_coda_layers: Sequence[int] = (),
        bridge_h_rank: int = 256,
        bridge_h_mlp_rank: int = 256,
        bridge_b12_rank: int = 128,
        bridge_b12_mlp_rank: int = 128,
        coda_lora_r: int = 32,
        coda_lora_alpha: float = 32.0,
        quiet_mixer_rank: int = 96,
        exit_adapter_rank: int = 64,
        attach_coda_lora: bool = True,
    ) -> None:
        super().__init__()
        backbone, lm_head, logit_softcap = resolve_backbone_and_head(model)
        # Store backbone/model as non-module attributes so ``parameters()`` holds ONLY draft weights.
        object.__setattr__(self, "_model_ref", model)
        object.__setattr__(self, "_backbone_ref", backbone)
        object.__setattr__(self, "_lm_head_ref", lm_head)
        object.__setattr__(self, "_logit_softcap_ref", logit_softcap)

        cfg = backbone.config
        self.hidden_size = int(cfg.hidden_size)
        self.loop_start = int(cfg.loop_layer_index_start)
        self.loop_end = int(cfg.loop_layer_index_end)
        self.num_hidden_layers = int(cfg.num_hidden_layers)
        self.base_loop_passes = int(cfg.loop_num_passes)

        self.quiet_pre_coda_layers: tuple[int, ...] = validate_quiet_swa_layers(
            quiet_pre_coda_layers, num_hidden_layers=self.num_hidden_layers
        )
        self.quiet_coda_layers: tuple[int, ...] = validate_quiet_swa_layers(
            quiet_coda_layers, num_hidden_layers=self.num_hidden_layers
        )
        self.quiet_pre_coda_set: frozenset[int] = frozenset(self.quiet_pre_coda_layers)
        self.quiet_coda_set: frozenset[int] = frozenset(self.quiet_coda_layers)
        self.quiet_coda_mixers_enabled: bool = len(self.quiet_coda_layers) > 0
        self.coda_lora_r = int(coda_lora_r)
        self.coda_lora_alpha = float(coda_lora_alpha)
        self.quiet_mixer_rank = int(quiet_mixer_rank)

        dev = next(backbone.parameters()).device
        rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))

        self.bridge_h = DiagonalLowRankBridge(
            self.hidden_size,
            rank=bridge_h_rank,
            mlp_rank=bridge_h_mlp_rank,
            num_cross_inputs=2,
            rms_eps=rms_eps,
        ).to(dev)
        self.bridge_b12 = DiagonalLowRankBridge(
            self.hidden_size,
            rank=bridge_b12_rank,
            mlp_rank=bridge_b12_mlp_rank,
            num_cross_inputs=0,
            rms_eps=rms_eps,
        ).to(dev)

        self.quiet_coda_mixers = nn.ModuleDict()
        if self.quiet_coda_mixers_enabled:
            for li in self.quiet_coda_layers:
                self.quiet_coda_mixers[str(li)] = QuietSWATokenMixer(
                    self.hidden_size, rank=quiet_mixer_rank, rms_eps=rms_eps
                ).to(dev)

        self.final_exit_adapter = FinalExitAdapter(self.hidden_size, rank=exit_adapter_rank).to(dev)

        self.lora_modules = nn.ModuleDict()
        coda_lora_layers = (18, 23) if self.quiet_coda_mixers_enabled else CODA_LAYERS
        if attach_coda_lora:
            for li in coda_lora_layers:
                attn = backbone.layers[li].self_attn
                targets = (
                    ("q_proj", attn.q_proj, "linear"),
                    ("k_proj", attn.k_proj, "linear"),
                    ("v_proj", attn.v_proj, "linear"),
                    ("o_proj", attn.o_proj, "linear"),
                    ("o_gate", attn.o_proj, "gate_proj"),
                )
                for tag, parent, attr_name in targets:
                    orig_lin = getattr(parent, attr_name)
                    if isinstance(orig_lin, ToggleableLoRALinear):
                        orig_lin = orig_lin.base
                    wrapped = ToggleableLoRALinear(orig_lin, r=coda_lora_r, alpha=coda_lora_alpha)
                    setattr(parent, attr_name, wrapped)
                    self.lora_modules[f"L{li:02d}_{tag}"] = wrapped

        self._rel_dist_desc = torch.arange(8192, -1, -1, device=dev, dtype=torch.long)
        self._mode: str = "target"
        self.set_mode("target")

    @property
    def backbone(self) -> nn.Module:
        return object.__getattribute__(self, "_backbone_ref")

    @property
    def model(self) -> nn.Module:
        return object.__getattribute__(self, "_model_ref")

    @property
    def lm_head(self) -> nn.Linear:
        return object.__getattribute__(self, "_lm_head_ref")

    @property
    def logit_softcap(self) -> nn.Module:
        return object.__getattribute__(self, "_logit_softcap_ref")

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def default_draft_mode(self) -> str:
        return "draft_varB" if (self.quiet_pre_coda_layers or self.quiet_coda_layers) else "draft_varA"

    @property
    def variant(self) -> str:
        if not (self.quiet_pre_coda_layers or self.quiet_coda_layers):
            return "fullswa"
        if (
            self.quiet_pre_coda_layers == QUIET9_PRE_CODA_SWA_LAYERS
            and self.quiet_coda_layers == QUIET9_CODA_SWA_LAYERS
        ):
            return "quiet9_turbo"
        return "quiet_swa_turbo"

    def _get_quiet_mixer(self, layer_idx: int) -> QuietSWATokenMixer | None:
        key = str(layer_idx)
        if key in self.quiet_coda_mixers:
            return self.quiet_coda_mixers[key]
        return None

    def quiet_swa_bypass_context(
        self,
        *,
        pre_coda_layers: Sequence[int] | None = None,
        coda_layers: Sequence[int] | None = None,
        activate_draft_mode: bool = True,
    ) -> Quiet9SWABypassContext:
        """Return a scoped :class:`Quiet9SWABypassContext` bound to this adapter."""
        return Quiet9SWABypassContext(
            self,
            pre_coda_layers=pre_coda_layers,
            coda_layers=coda_layers,
            activate_draft_mode=activate_draft_mode,
        )

    def detach_lora_from_model(self) -> None:
        """Restore original unwrapped ``nn.Linear`` modules onto the backbone cleanly."""
        self.set_mode("target")
        backbone = self.backbone
        for key, wrap in self.lora_modules.items():
            li = int(key[1:3])
            tag = key[4:]
            attn = backbone.layers[li].self_attn
            if tag == "q_proj":
                attn.q_proj.linear = wrap.base
            elif tag == "k_proj":
                attn.k_proj.linear = wrap.base
            elif tag == "v_proj":
                attn.v_proj.linear = wrap.base
            elif tag == "o_proj":
                attn.o_proj.linear = wrap.base
            elif tag == "o_gate":
                attn.o_proj.gate_proj = wrap.base

    def draft_parameters(self) -> list[nn.Parameter]:
        """Return ONLY trainable draft parameters (excluding wrapped frozen ``base.weight``)."""
        params: list[nn.Parameter] = []
        params.extend(self.bridge_h.parameters())
        params.extend(self.bridge_b12.parameters())
        params.extend(self.quiet_coda_mixers.parameters())
        params.extend(self.final_exit_adapter.parameters())
        for wrap in self.lora_modules.values():
            params.append(wrap.lora_A)
            params.append(wrap.lora_B)
        return params

    def draft_parameter_count(self) -> int:
        return sum(p.numel() for p in self.draft_parameters())

    def bridge_parameters(self) -> list[nn.Parameter]:
        return list(self.bridge_h.parameters()) + list(self.bridge_b12.parameters())

    def cast_draft_weights(self, dtype: torch.dtype) -> None:
        """Cast ONLY draft parameters (never frozen base weights) to ``dtype``."""
        self.bridge_h.to(dtype=dtype)
        self.bridge_b12.to(dtype=dtype)
        self.quiet_coda_mixers.to(dtype=dtype)
        self.final_exit_adapter.to(dtype=dtype)
        for wrap in self.lora_modules.values():
            wrap.lora_A.data = wrap.lora_A.data.to(dtype=dtype)
            wrap.lora_B.data = wrap.lora_B.data.to(dtype=dtype)

    def set_mode(self, mode: str) -> None:
        if mode not in VALID_DRAFT_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_DRAFT_MODES}.")
        self._mode = mode
        backbone = self.backbone
        lora_active = mode in ("draft_varA", "draft_varB")
        for wrap in self.lora_modules.values():
            wrap.active = lora_active
        lp = self.base_loop_passes if mode == "target" else 1
        backbone.config.loop_num_passes = lp
        if hasattr(self.model.config, "loop_num_passes"):
            self.model.config.loop_num_passes = lp
        if hasattr(self.model.config, "text_config") and self.model.config.text_config is not None:
            self.model.config.text_config.loop_num_passes = lp

    @contextmanager
    def mode_context(self, mode: str) -> Iterator[None]:
        prev = self._mode
        self.set_mode(mode)
        try:
            yield
        finally:
            self.set_mode(prev)

    def export_metadata(self, extra: Mapping[str, Any] | None = None) -> dict[str, str]:
        """Build string metadata dictionary for safetensors checkpoint provenance."""
        meta = {
            "format": "theseus2_1p_draft_v1",
            "variant": self.variant,
            "quiet_pre_coda_layers": json.dumps(list(self.quiet_pre_coda_layers)),
            "quiet_coda_layers": json.dumps(list(self.quiet_coda_layers)),
            "coda_lora_r": str(self.coda_lora_r),
            "coda_lora_alpha": str(self.coda_lora_alpha),
            "quiet_mixer_rank": str(self.quiet_mixer_rank),
            "draft_parameter_count": str(self.draft_parameter_count()),
        }
        if extra:
            for k, v in extra.items():
                meta[str(k)] = v if isinstance(v, str) else json.dumps(v)
        return meta

    def export_draft_tensors(self, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
        """Export all draft-only tensors (excluding frozen base weights) for compact ``.safetensors`` saving."""
        out: dict[str, torch.Tensor] = {}
        for k, v in self.bridge_h.state_dict().items():
            out[f"bridge_h.{k}"] = v.detach().to(device="cpu", dtype=dtype).contiguous()
        for k, v in self.bridge_b12.state_dict().items():
            out[f"bridge_b12.{k}"] = v.detach().to(device="cpu", dtype=dtype).contiguous()
        for k, v in self.quiet_coda_mixers.state_dict().items():
            out[f"quiet_coda_mixers.{k}"] = v.detach().to(device="cpu", dtype=dtype).contiguous()
        for k, v in self.final_exit_adapter.state_dict().items():
            out[f"final_exit_adapter.{k}"] = v.detach().to(device="cpu", dtype=dtype).contiguous()
        for k, wrap in self.lora_modules.items():
            out[f"lora.{k}.lora_A"] = wrap.lora_A.detach().to(device="cpu", dtype=dtype).contiguous()
            out[f"lora.{k}.lora_B"] = wrap.lora_B.detach().to(device="cpu", dtype=dtype).contiguous()
        return out

    @torch.no_grad()
    def load_draft_tensors(self, state: Mapping[str, torch.Tensor]) -> None:
        dev = next(self.bridge_h.parameters()).device
        dt = next(self.bridge_h.parameters()).dtype

        def _sub(prefix: str) -> dict[str, torch.Tensor]:
            return {k[len(prefix) :]: v.to(device=dev, dtype=dt) for k, v in state.items() if k.startswith(prefix)}

        self.bridge_h.load_state_dict(_sub("bridge_h."), strict=True)
        self.bridge_b12.load_state_dict(_sub("bridge_b12."), strict=True)
        if self.quiet_coda_mixers_enabled:
            self.quiet_coda_mixers.load_state_dict(_sub("quiet_coda_mixers."), strict=True)
        self.final_exit_adapter.load_state_dict(_sub("final_exit_adapter."), strict=True)
        for k, wrap in self.lora_modules.items():
            wrap.lora_A.data.copy_(state[f"lora.{k}.lora_A"].to(device=dev, dtype=wrap.lora_A.dtype))
            wrap.lora_B.data.copy_(state[f"lora.{k}.lora_B"].to(device=dev, dtype=wrap.lora_B.dtype))

    def _fast_masks_and_rel_dist_q1(
        self,
        cache: DynamicCache,
        device: torch.device,
    ) -> tuple[torch.LongTensor, dict[str, torch.Tensor | None], dict[str, torch.Tensor]]:
        """Zero-alloc mask and relative-distance builder for ``q_len == 1`` unmasked decode."""
        past_seen = int(cache.get_seq_length())
        sw = int(self.backbone.config.sliding_window_size)
        kv_len_f = past_seen + 1
        kv_len_s = min(past_seen, sw - 1) + 1
        if kv_len_f >= self._rel_dist_desc.shape[0] or self._rel_dist_desc.device != device:
            new_max = max(kv_len_f + 2048, 8192)
            self._rel_dist_desc = torch.arange(new_max, -1, -1, device=device, dtype=torch.long)
        pos_ids = torch.tensor([[past_seen]], dtype=torch.long, device=device)
        masks: dict[str, torch.Tensor | None] = {
            "full_attention": None,
            "sliding_attention": None,
            "linear_attention": None,
        }
        rel = {
            "full_attention": self._rel_dist_desc[-kv_len_f:].unsqueeze(0),
            "sliding_attention": self._rel_dist_desc[-kv_len_s:].unsqueeze(0),
        }
        return pos_ids, masks, rel

    def _build_masks_and_rel_dist(
        self,
        inputs_embeds: torch.Tensor,
        cache: DynamicCache | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
    ) -> tuple[torch.LongTensor, dict[str, torch.Tensor | None], dict[str, torch.Tensor]]:
        backbone = self.backbone
        q_len = int(inputs_embeds.shape[1])
        device = inputs_embeds.device

        if (
            q_len == 1
            and cache is not None
            and attention_mask is None
            and position_ids is None
            and not is_circular_cache(cache)
        ):
            return self._fast_masks_and_rel_dist_q1(cache, device)

        if position_ids is None:
            past_seen = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(q_len, device=device, dtype=torch.long) + past_seen).unsqueeze(0)
        mask_kwargs = {
            "config": backbone.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        relative_distance_mapping = {
            "full_attention": get_relative_distance(inputs_embeds, cache, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, cache, is_sliding=True),
        }
        return position_ids, causal_mask_mapping, relative_distance_mapping

    @torch.no_grad()
    def extract_prefix_l0_l17(
        self,
        input_ids: torch.LongTensor,
        *,
        quiet_pre_layers: Sequence[int] | frozenset[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run frozen ``L0..L17`` (Pass 0 only, no cache) bypassing ``quiet_pre_layers``."""
        backbone = self.backbone
        inputs_embeds = backbone.embed_tokens(input_ids)
        position_ids, causal_mask_mapping, relative_distance_mapping = self._build_masks_and_rel_dist(
            inputs_embeds, cache=None
        )
        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
        qset = (
            frozenset(validate_quiet_swa_layers(quiet_pre_layers, num_hidden_layers=self.num_hidden_layers))
            if quiet_pre_layers is not None
            else self.quiet_pre_coda_set
        )

        for li in range(self.loop_end):
            decoder_layer = backbone.layers[li]
            if li in qset:
                new_hidden_states = _run_quiet_swa_bypassed_layer(
                    decoder_layer,
                    hidden_states,
                    block_states,
                    mixer=None,
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=None,
                )
            else:
                new_hidden_states = decoder_layer(
                    hidden_states,
                    block_states,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=None,
                    position_ids=position_ids,
                )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states
        return hidden_states, block_states

    @torch.no_grad()
    def extract_teacher_3pass_states(self, input_ids: torch.LongTensor) -> dict[str, torch.Tensor]:
        """Run frozen 3-pass target backbone (no cache) capturing exact Pass-0 and Pass-2 alignment targets."""
        backbone = self.backbone
        with self.mode_context("target"):
            inputs_embeds = backbone.embed_tokens(input_ids)
            position_ids, causal_mask_mapping, relative_distance_mapping = self._build_masks_and_rel_dist(
                inputs_embeds, cache=None
            )
            hidden_states = inputs_embeds
            block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

            for decoder_layer in backbone.layers[: self.loop_start]:
                new_hidden_states = decoder_layer(
                    hidden_states,
                    block_states,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=None,
                    position_ids=position_ids,
                )
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
                hidden_states = new_hidden_states

            pre_loop_h, pre_loop_bs = hidden_states, block_states
            num_pre_loop_blocks = pre_loop_bs.shape[-2]

            for decoder_layer in backbone.layers[self.loop_start : self.loop_end]:
                new_hidden_states = decoder_layer(
                    hidden_states,
                    block_states,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=None,
                    position_ids=position_ids,
                )
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
                hidden_states = new_hidden_states

            h_l17_p0 = hidden_states
            bs_p0 = block_states

            num_loop_layers = self.loop_end - self.loop_start
            for loop_idx in range(1, self.base_loop_passes):
                prev_bs = block_states[..., num_pre_loop_blocks + 1 :, :]
                prev_h = hidden_states
                hidden_states, block_states = pre_loop_h, pre_loop_bs
                cache_offset = self.num_hidden_layers + (loop_idx - 1) * num_loop_layers - self.loop_start
                for loop_layer_idx, decoder_layer in enumerate(backbone.layers[self.loop_start : self.loop_end]):
                    messages = backbone.message_input(prev_bs, prev_h, loop_layer_idx)
                    new_hidden_states = decoder_layer(
                        hidden_states,
                        block_states,
                        messages,
                        attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                        relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                        conv_mask=causal_mask_mapping["linear_attention"],
                        cache=None,
                        cache_offset=cache_offset,
                        position_ids=position_ids,
                    )
                    if decoder_layer.is_block_boundary:
                        block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
                    hidden_states = new_hidden_states

            h_l17_p2 = hidden_states
            pre_l12_p2 = block_states[..., -1, :]

            h_l20_p2 = hidden_states
            h_l23_p2 = hidden_states
            for li in range(self.loop_end, self.num_hidden_layers):
                decoder_layer = backbone.layers[li]
                new_hidden_states = decoder_layer(
                    hidden_states,
                    block_states,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=None,
                    position_ids=position_ids,
                )
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
                hidden_states = new_hidden_states
                if li == 20:
                    h_l20_p2 = hidden_states
                elif li == 23:
                    h_l23_p2 = hidden_states

            h_final_p2 = backbone.norm(backbone.final_input(block_states, hidden_states)[0]).to(inputs_embeds.dtype)
            return {
                "h_L17_p0": h_l17_p0,
                "block_states_p0": bs_p0,
                "h_L17_p2": h_l17_p2,
                "pre_L12_p2": pre_l12_p2,
                "h_L20_p2": h_l20_p2,
                "h_L23_p2": h_l23_p2,
                "h_final_p2": h_final_p2,
            }

    def apply_bridges(
        self,
        h_l17_p0: torch.Tensor,
        block_states_p0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply ``bridge_h`` and ``bridge_b12`` to Pass-0 loop-exit states entering Coda ``L18..L23``."""
        pre_l06 = block_states_p0[..., 1, :]
        pre_l12_p0 = block_states_p0[..., -1, :]
        h_bridged = self.bridge_h(h_l17_p0, cross_inputs=(pre_l12_p0, pre_l06))
        b12_bridged = self.bridge_b12(pre_l12_p0)
        bs_bridged = torch.cat([block_states_p0[..., :-1, :], b12_bridged.unsqueeze(-2)], dim=-2)
        return h_bridged, bs_bridged

    def run_coda_from_cached(
        self,
        h_l17_p0: torch.Tensor,
        block_states_p0: torch.Tensor,
        *,
        use_bridge: bool = True,
        use_exit_adapter: bool = True,
        quiet_coda_swa: bool = False,
        eval_pos: torch.LongTensor | None = None,
        compute_logits: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run Bridge + Coda ``L18..L23`` + norm (+ ``lm_head``) from cached Pass-0 prefix states."""
        backbone = self.backbone
        position_ids, causal_mask_mapping, relative_distance_mapping = self._build_masks_and_rel_dist(
            h_l17_p0, cache=None
        )
        if use_bridge:
            hidden_states, block_states = self.apply_bridges(h_l17_p0, block_states_p0)
        else:
            hidden_states, block_states = h_l17_p0, block_states_p0
        h_l17_out = hidden_states
        b12_out = block_states[..., -1, :]

        q_coda = self.quiet_coda_set if quiet_coda_swa else frozenset()
        h_l20 = hidden_states
        h_l23 = hidden_states
        for li in range(self.loop_end, self.num_hidden_layers):
            decoder_layer = backbone.layers[li]
            if li in q_coda:
                mixer = self._get_quiet_mixer(li)
                new_hidden_states = _run_quiet_swa_bypassed_layer(
                    decoder_layer,
                    hidden_states,
                    block_states,
                    mixer=mixer,
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=None,
                )
            else:
                new_hidden_states = decoder_layer(
                    hidden_states,
                    block_states,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=None,
                    position_ids=position_ids,
                )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states
            if li == 20:
                h_l20 = hidden_states
            elif li == 23:
                h_l23 = hidden_states

        h_final = backbone.norm(backbone.final_input(block_states, hidden_states)[0]).to(h_l17_p0.dtype)
        if use_exit_adapter:
            h_final = self.final_exit_adapter(h_final)

        out: dict[str, torch.Tensor] = {
            "h_L17": h_l17_out,
            "pre_L12": b12_out,
            "h_L20": h_l20,
            "h_L23": h_l23,
            "h_final": h_final,
        }
        if compute_logits:
            h_for_head = h_final[:, eval_pos, :] if eval_pos is not None else h_final
            out["logits"] = self.logit_softcap(self.lm_head(h_for_head).float())
        return out

    @torch.inference_mode()
    def _forward_draft_inner(
        self,
        input_ids: torch.LongTensor,
        *,
        cache: DynamicCache | None,
        use_bridge: bool,
        quiet_swa: bool,
        logits_to_keep: int = 0,
        return_l0_l17_states: bool = False,
    ) -> tuple[torch.Tensor, DynamicCache, dict[str, torch.Tensor] | None]:
        """Inner 1-pass draft forward assuming caller already invoked ``set_mode(...)``."""
        backbone = self.backbone
        inputs_embeds = backbone.embed_tokens(input_ids)
        if cache is None:
            cache = DynamicCache(config=backbone.config)
            disable_circular_swa_on_cache(cache)
        if inputs_embeds.shape[1] == 1 and not is_circular_cache(cache):
            position_ids, causal_mask_mapping, relative_distance_mapping = self._fast_masks_and_rel_dist_q1(
                cache, inputs_embeds.device
            )
        else:
            position_ids, causal_mask_mapping, relative_distance_mapping = self._build_masks_and_rel_dist(
                inputs_embeds, cache=cache
            )

        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
        quiet_pre = self.quiet_pre_coda_set if quiet_swa else frozenset()
        quiet_coda = self.quiet_coda_set if quiet_swa else frozenset()

        for li in range(self.loop_start):
            decoder_layer = backbone.layers[li]
            if li in quiet_pre:
                new_hidden_states = _run_quiet_swa_bypassed_layer(
                    decoder_layer,
                    hidden_states,
                    block_states,
                    mixer=None,
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=cache,
                )
            else:
                new_hidden_states = decoder_layer(
                    hidden_states,
                    block_states,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=cache,
                    position_ids=position_ids,
                )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        pre_loop_h, pre_loop_bs = hidden_states, block_states

        for li in range(self.loop_start, self.loop_end):
            decoder_layer = backbone.layers[li]
            if li in quiet_pre:
                new_hidden_states = _run_quiet_swa_bypassed_layer(
                    decoder_layer,
                    hidden_states,
                    block_states,
                    mixer=None,
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=cache,
                )
            else:
                new_hidden_states = decoder_layer(
                    hidden_states,
                    block_states,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=cache,
                    position_ids=position_ids,
                )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        l0_l17_states = None
        if return_l0_l17_states:
            l0_l17_states = {
                "pre_loop_h": pre_loop_h,
                "pre_loop_bs": pre_loop_bs,
                "pass0_h": hidden_states,
                "pass0_bs": block_states,
            }

        if use_bridge:
            hidden_states, block_states = self.apply_bridges(hidden_states, block_states)

        for li in range(self.loop_end, self.num_hidden_layers):
            decoder_layer = backbone.layers[li]
            if li in quiet_coda:
                mixer = self._get_quiet_mixer(li)
                new_hidden_states = _run_quiet_swa_bypassed_layer(
                    decoder_layer,
                    hidden_states,
                    block_states,
                    mixer=mixer,
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=cache,
                )
            else:
                new_hidden_states = decoder_layer(
                    hidden_states,
                    block_states,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=cache,
                    position_ids=position_ids,
                )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        h_final = backbone.norm(backbone.final_input(block_states, hidden_states)[0]).to(inputs_embeds.dtype)
        if use_bridge:
            h_final = self.final_exit_adapter(h_final)
        if logits_to_keep > 0:
            h_final = h_final[:, -logits_to_keep:, :]
        logits = self.logit_softcap(self.lm_head(h_final).float())
        return logits, cache, l0_l17_states

    @torch.inference_mode()
    def forward_draft(
        self,
        input_ids: torch.LongTensor,
        *,
        cache: DynamicCache | None = None,
        mode: str | None = None,
        logits_to_keep: int = 0,
        return_l0_l17_states: bool = False,
    ) -> tuple[torch.Tensor, DynamicCache, dict[str, torch.Tensor] | None]:
        """Run 1-pass draft forward with ``DynamicCache`` and automatic target-mode restoration."""
        eff_mode = mode or self.default_draft_mode
        if eff_mode not in ("draft_zero_shot", "draft_varA", "draft_varB"):
            raise ValueError(f"Unsupported draft mode={eff_mode!r}.")
        use_bridge = eff_mode in ("draft_varA", "draft_varB")
        quiet_swa = eff_mode == "draft_varB"
        with self.mode_context(eff_mode):
            return self._forward_draft_inner(
                input_ids,
                cache=cache,
                use_bridge=use_bridge,
                quiet_swa=quiet_swa,
                logits_to_keep=logits_to_keep,
                return_l0_l17_states=return_l0_l17_states,
            )

    @torch.inference_mode()
    def forward_draft_coda_only(
        self,
        pass0_h: torch.Tensor,
        pass0_bs: torch.Tensor,
        *,
        draft_coda_cache: DynamicCache,
        mode: str = "draft_varA",
        position_ids: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        """Advance Draft Coda ``L18..L23`` on cached Pass-0 states for shared-prefix 1-token catch-up."""
        use_bridge = mode in ("draft_varA", "draft_varB")
        backbone = self.backbone
        with self.mode_context(mode):
            q_len = pass0_h.shape[1]
            l18_cache = draft_coda_cache.layers[18]
            l23_cache = draft_coda_cache.layers[23]
            past_seen = l23_cache.get_seq_length()
            if position_ids is None:
                position_ids = (torch.arange(q_len, device=pass0_h.device, dtype=torch.long) + past_seen).unsqueeze(0)

            def _make_mask(kv_len: int, kv_off: int, is_sliding: bool) -> torch.Tensor | None:
                if q_len == 1 and not is_sliding:
                    return None
                q_pos = torch.arange(q_len, device=pass0_h.device) + past_seen
                kv_pos = torch.arange(kv_len, device=pass0_h.device) + kv_off
                allowed = kv_pos[None, :] <= q_pos[:, None]
                if is_sliding:
                    sw = int(backbone.config.sliding_window_size)
                    allowed = allowed & ((q_pos[:, None] - kv_pos[None, :]) < sw)
                m = torch.zeros((1, 1, q_len, kv_len), device=pass0_h.device, dtype=pass0_h.dtype)
                m.masked_fill_(~allowed[None, None, :, :], torch.finfo(pass0_h.dtype).min)
                return m

            kv_len_f, kv_off_f = l23_cache.get_mask_sizes(q_len)
            kv_len_s, kv_off_s = l18_cache.get_mask_sizes(q_len)
            q_pos_1d = torch.arange(q_len, device=pass0_h.device) + past_seen
            rel_full = q_pos_1d[:, None] - (torch.arange(kv_len_f, device=pass0_h.device) + kv_off_f)[None, :]
            rel_slid = q_pos_1d[:, None] - (torch.arange(kv_len_s, device=pass0_h.device) + kv_off_s)[None, :]

            causal_mask_mapping = {
                "full_attention": _make_mask(kv_len_f, kv_off_f, is_sliding=False),
                "sliding_attention": _make_mask(kv_len_s, kv_off_s, is_sliding=True),
                "linear_attention": None,
            }
            relative_distance_mapping = {
                "full_attention": rel_full,
                "sliding_attention": rel_slid,
            }

            if use_bridge:
                hidden_states, block_states = self.apply_bridges(pass0_h, pass0_bs)
            else:
                hidden_states, block_states = pass0_h, pass0_bs

            for li in range(self.loop_end, self.num_hidden_layers):
                decoder_layer = backbone.layers[li]
                new_hidden_states = decoder_layer(
                    hidden_states,
                    block_states,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=None,
                    cache=draft_coda_cache,
                    position_ids=position_ids,
                )
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
                hidden_states = new_hidden_states

            h_final = backbone.norm(backbone.final_input(block_states, hidden_states)[0]).to(pass0_h.dtype)
            if use_bridge:
                h_final = self.final_exit_adapter(h_final)
            return self.logit_softcap(self.lm_head(h_final).float())

    @torch.inference_mode()
    def forward_target_shared_prefix_verify(
        self,
        last_draft_token: torch.LongTensor,
        cached_l0_l17_list: list[dict[str, torch.Tensor]],
        *,
        shared_prefix_cache: DynamicCache,
        target_tail_cache: DynamicCache,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Shared-prefix ``L0..L17`` target verification reusing Draft's Pass-0 hidden states."""
        backbone = self.backbone
        num_loop_layers = self.loop_end - self.loop_start

        with self.mode_context("target"):
            emb_last = backbone.embed_tokens(last_draft_token)
            pos_last, mask_last, rel_last = self._build_masks_and_rel_dist(emb_last, cache=shared_prefix_cache)
            h = emb_last
            bs = emb_last.new_zeros(*emb_last.shape[:-1], 0, emb_last.shape[-1])

            for li in range(self.loop_start):
                dl = backbone.layers[li]
                nh = dl(
                    h,
                    bs,
                    attention_mask=mask_last[dl.attention_type],
                    relative_distance=rel_last[dl.attention_type],
                    conv_mask=mask_last["linear_attention"],
                    cache=shared_prefix_cache,
                    position_ids=pos_last,
                )
                if dl.is_block_boundary:
                    bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                h = nh
            pre_loop_h_last, pre_loop_bs_last = h, bs

            for li in range(self.loop_start, self.loop_end):
                dl = backbone.layers[li]
                nh = dl(
                    h,
                    bs,
                    attention_mask=mask_last[dl.attention_type],
                    relative_distance=rel_last[dl.attention_type],
                    conv_mask=mask_last["linear_attention"],
                    cache=shared_prefix_cache,
                    position_ids=pos_last,
                )
                if dl.is_block_boundary:
                    bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                h = nh

            last_state = {
                "pre_loop_h": pre_loop_h_last,
                "pre_loop_bs": pre_loop_bs_last,
                "pass0_h": h,
                "pass0_bs": bs,
            }

            all_states = cached_l0_l17_list + [last_state]
            pre_loop_h = torch.cat([s["pre_loop_h"] for s in all_states], dim=1)
            pre_loop_bs = torch.cat([s["pre_loop_bs"] for s in all_states], dim=1)
            hidden_states = torch.cat([s["pass0_h"] for s in all_states], dim=1)
            block_states = torch.cat([s["pass0_bs"] for s in all_states], dim=1)
            num_pre_loop_blocks = pre_loop_bs.shape[-2]

            q_len = hidden_states.shape[1]
            l18_c = target_tail_cache.layers[18]
            l23_c = target_tail_cache.layers[23]
            past_seen = l23_c.get_seq_length()
            position_ids = (torch.arange(q_len, device=hidden_states.device, dtype=torch.long) + past_seen).unsqueeze(
                0
            )

            def _make_mask(kv_len: int, kv_off: int, is_sliding: bool) -> torch.Tensor:
                q_pos = torch.arange(q_len, device=hidden_states.device) + past_seen
                kv_pos = torch.arange(kv_len, device=hidden_states.device) + kv_off
                allowed = kv_pos[None, :] <= q_pos[:, None]
                if is_sliding:
                    sw = int(backbone.config.sliding_window_size)
                    allowed = allowed & ((q_pos[:, None] - kv_pos[None, :]) < sw)
                m = torch.zeros((1, 1, q_len, kv_len), device=hidden_states.device, dtype=hidden_states.dtype)
                m.masked_fill_(~allowed[None, None, :, :], torch.finfo(hidden_states.dtype).min)
                return m

            kv_len_f, kv_off_f = l23_c.get_mask_sizes(q_len)
            kv_len_s, kv_off_s = l18_c.get_mask_sizes(q_len)
            q_pos_1d = torch.arange(q_len, device=hidden_states.device) + past_seen
            rel_full = q_pos_1d[:, None] - (torch.arange(kv_len_f, device=hidden_states.device) + kv_off_f)[None, :]
            rel_slid = q_pos_1d[:, None] - (torch.arange(kv_len_s, device=hidden_states.device) + kv_off_s)[None, :]
            causal_mask_mapping = {
                "full_attention": _make_mask(kv_len_f, kv_off_f, is_sliding=False),
                "sliding_attention": _make_mask(kv_len_s, kv_off_s, is_sliding=True),
                "linear_attention": None,
            }
            relative_distance_mapping = {
                "full_attention": rel_full,
                "sliding_attention": rel_slid,
            }

            for loop_idx in range(1, self.base_loop_passes):
                prev_bs = block_states[..., num_pre_loop_blocks + 1 :, :]
                prev_h = hidden_states
                hidden_states, block_states = pre_loop_h, pre_loop_bs
                cache_offset = self.num_hidden_layers + (loop_idx - 1) * num_loop_layers - self.loop_start
                for loop_layer_idx, dl in enumerate(backbone.layers[self.loop_start : self.loop_end]):
                    messages = backbone.message_input(prev_bs, prev_h, loop_layer_idx)
                    nh = dl(
                        hidden_states,
                        block_states,
                        messages,
                        attention_mask=causal_mask_mapping[dl.attention_type],
                        relative_distance=relative_distance_mapping[dl.attention_type],
                        conv_mask=None,
                        cache=target_tail_cache,
                        cache_offset=cache_offset,
                        position_ids=position_ids,
                    )
                    if dl.is_block_boundary:
                        block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
                    hidden_states = nh

            for dl in backbone.layers[self.loop_end :]:
                nh = dl(
                    hidden_states,
                    block_states,
                    attention_mask=causal_mask_mapping[dl.attention_type],
                    relative_distance=relative_distance_mapping[dl.attention_type],
                    conv_mask=None,
                    cache=target_tail_cache,
                    position_ids=position_ids,
                )
                if dl.is_block_boundary:
                    block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
                hidden_states = nh

            h_final = backbone.norm(backbone.final_input(block_states, hidden_states)[0]).to(emb_last.dtype)
            logits = self.logit_softcap(self.lm_head(h_final).float())
            return logits, last_state


def _resolve_checkpoint_in_dir(directory: Path) -> Path:
    for name in (
        "theseus2_w52_mimimo_quiet9_turbo.safetensors",
        "theseus2_1p_quiet9_turbo.safetensors",
        "theseus2_1p_fullswa.safetensors",
        "theseus_draft.safetensors",
    ):
        cand = directory / name
        if cand.is_file():
            return cand
    t2_files = sorted(directory.glob("theseus2_*.safetensors"))
    if len(t2_files) == 1:
        return t2_files[0]
    if len(t2_files) > 1:
        quiet_files = [p for p in t2_files if "quiet9" in p.name]
        if len(quiet_files) == 1:
            return quiet_files[0]
    named_files = sorted(directory.glob("*theseus*.safetensors"))
    if len(named_files) == 1:
        return named_files[0]
    st_files = sorted(directory.glob("*.safetensors"))
    if len(st_files) == 1:
        return st_files[0]
    raise FileNotFoundError(
        f"Could not unambiguously resolve a Theseus draft .safetensors file inside directory {directory}."
    )


def _is_probable_hf_hub_ref(raw: str) -> bool:
    if not raw or raw.startswith(("/", "./", "../", "~")):
        return False
    if ":" in raw:
        repo_part, file_part = raw.split(":", 1)
        repo_segs = [s for s in repo_part.split("/") if s]
        return len(repo_segs) == 2 and bool(file_part.strip())
    segs = [s for s in raw.split("/") if s]
    return len(segs) == 2 or (len(segs) >= 3 and raw.endswith(".safetensors"))


def _resolve_checkpoint_file(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    if path.is_file():
        return path
    if path.is_dir():
        return _resolve_checkpoint_in_dir(path)

    raw = str(checkpoint_path).strip()
    if _is_probable_hf_hub_ref(raw):
        try:
            from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415

            if ":" in raw:
                repo_id, filename = raw.split(":", 1)
                return Path(hf_hub_download(repo_id=repo_id.strip(), filename=filename.strip()))

            parts = [p for p in raw.split("/") if p]
            if len(parts) >= 3 and raw.endswith(".safetensors"):
                repo_id = f"{parts[0]}/{parts[1]}"
                filename = "/".join(parts[2:])
                return Path(hf_hub_download(repo_id=repo_id, filename=filename))

            repo_id = f"{parts[0]}/{parts[1]}"
            snap_dir = Path(
                snapshot_download(
                    repo_id=repo_id,
                    allow_patterns=["theseus*.safetensors", "*theseus*.safetensors"],
                )
            )
            try:
                return _resolve_checkpoint_in_dir(snap_dir)
            except FileNotFoundError:
                full_snap = Path(snapshot_download(repo_id=repo_id))
                return _resolve_checkpoint_in_dir(full_snap)
        except Exception as exc:
            raise FileNotFoundError(
                f"Theseus draft checkpoint not found locally or on HuggingFace Hub: {checkpoint_path!r}"
            ) from exc

    raise FileNotFoundError(f"Theseus draft checkpoint not found: {path}")


def save_theseus_draft_adapter(
    adapter: TheseusDraftAdapter,
    output_path: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save a compact BF16/FP32 ``.safetensors`` Theseus draft checkpoint with provenance metadata."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tensors = adapter.export_draft_tensors(dtype=dtype)
    meta = adapter.export_metadata(extra=extra_metadata)
    save_file(tensors, str(out), metadata=meta)
    return out


def load_theseus_draft_adapter(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    dtype: torch.dtype | None = torch.bfloat16,
    quiet_pre_coda_layers: Sequence[int] | None = None,
    quiet_coda_layers: Sequence[int] | None = None,
    coda_lora_alpha: float | None = None,
) -> TheseusDraftAdapter:
    """Load ``theseus2_1p_quiet9_turbo.safetensors`` or ``theseus2_1p_fullswa.safetensors`` onto ``model``.

    Auto-detects variant, Quiet-9 bypass layers, bridge ranks, Coda LoRA rank, and token-mixer
    dimensions directly from tensor shapes and optional safetensors metadata, leaving ``model``
    in bit-exact ``target`` mode (``max_abs == 0.0``) on return.
    """
    ckpt_file = _resolve_checkpoint_file(checkpoint_path)
    with safe_open(str(ckpt_file), framework="pt") as handle:
        metadata = handle.metadata() or {}
    state = load_file(str(ckpt_file))
    cfg = infer_theseus_draft_config(state, metadata=metadata, checkpoint_path=ckpt_file)

    eff_pre = (
        cfg.quiet_pre_coda_layers if quiet_pre_coda_layers is None else tuple(int(x) for x in quiet_pre_coda_layers)
    )
    eff_coda = cfg.quiet_coda_layers if quiet_coda_layers is None else tuple(int(x) for x in quiet_coda_layers)
    eff_alpha = cfg.coda_lora_alpha if coda_lora_alpha is None else float(coda_lora_alpha)

    adapter = TheseusDraftAdapter(
        model,
        quiet_pre_coda_layers=eff_pre,
        quiet_coda_layers=eff_coda,
        bridge_h_rank=cfg.bridge_h_rank,
        bridge_h_mlp_rank=cfg.bridge_h_mlp_rank,
        bridge_b12_rank=cfg.bridge_b12_rank,
        bridge_b12_mlp_rank=cfg.bridge_b12_mlp_rank,
        coda_lora_r=cfg.coda_lora_r,
        coda_lora_alpha=eff_alpha,
        quiet_mixer_rank=cfg.quiet_mixer_rank,
        exit_adapter_rank=cfg.exit_adapter_rank,
        attach_coda_lora=cfg.attach_coda_lora,
    )
    if dtype is not None:
        adapter.cast_draft_weights(dtype)
    adapter.load_draft_tensors(state)
    adapter.set_mode("target")
    logger.info(
        "Loaded Theseus 2.0 draft adapter %s (variant=%s, params=%d, quiet_layers=%s)",
        ckpt_file.name,
        adapter.variant,
        adapter.draft_parameter_count(),
        adapter.quiet_pre_coda_layers + adapter.quiet_coda_layers,
    )
    return adapter


# =============================================================================
# 4. Exact Inkling2Loop Cache Rollback & Lossless Self-Speculative Decoding
# =============================================================================


def crop_inkling_cache(
    cache: DynamicCache,
    tokens_to_remove: int,
    layer_indices: Sequence[int] | range | None = None,
) -> None:
    """Rollback/trim an Inkling2Loop ``DynamicCache`` (Full KV, SlidingWindow KV, and all short-conv states)."""
    if tokens_to_remove > 0:
        raise ValueError(f"tokens_to_remove must be <= 0, got {tokens_to_remove}.")
    n_rem = abs(int(tokens_to_remove))
    indices = range(len(cache.layers)) if layer_indices is None else layer_indices

    for li in indices:
        layer = cache.layers[li]

        if hasattr(layer, "conv_states") and hasattr(layer, "is_conv_states_initialized"):
            if getattr(layer, "is_conv_states_initialized", {}).get(0, False) and hasattr(
                layer, "cumulative_length_linear"
            ):
                layer.cumulative_length_linear.sub_(n_rem)
                layer.cumulative_length_linear.clamp_(min=0)
            for si in range(getattr(layer, "number_of_states", 0)):
                if not layer.is_conv_states_initialized.get(si, False):
                    continue
                cs = layer.conv_states[si]
                k_sz = int(layer.conv_kernel_size[si])
                if cs is None:
                    continue
                if n_rem == 0:
                    if cs.shape[-1] > k_sz:
                        layer.conv_states[si] = cs[..., -k_sz:].contiguous()
                else:
                    end_idx = cs.shape[-1] - n_rem
                    start_idx = max(0, end_idx - k_sz)
                    layer.conv_states[si] = cs[..., start_idx:end_idx].contiguous()

        if not getattr(layer, "is_initialized", False):
            continue
        if getattr(layer, "is_sliding", False):
            sw = int(layer.sliding_window)
            if layer.cumulative_length >= sw:
                if n_rem == 0:
                    if layer.keys.shape[-2] > sw - 1:
                        layer.keys = layer.keys[:, :, -(sw - 1) :, :].contiguous()
                        layer.values = layer.values[:, :, -(sw - 1) :, :].contiguous()
                else:
                    end_idx = layer.keys.shape[-2] - n_rem
                    start_idx = max(0, end_idx - (sw - 1))
                    layer.keys = layer.keys[:, :, start_idx:end_idx, :].contiguous()
                    layer.values = layer.values[:, :, start_idx:end_idx, :].contiguous()
                    layer.cumulative_length -= n_rem
            else:
                if n_rem > 0:
                    layer.keys = layer.keys[..., :-n_rem, :].contiguous()
                    layer.values = layer.values[..., :-n_rem, :].contiguous()
                layer.cumulative_length = int(layer.keys.shape[-2])
        else:
            if n_rem > 0:
                layer.keys = layer.keys[..., :-n_rem, :].contiguous()
                layer.values = layer.values[..., :-n_rem, :].contiguous()


def _normalize_eos_ids(eos_token_id: int | Sequence[int] | None) -> frozenset[int]:
    if eos_token_id is None:
        return frozenset()
    if isinstance(eos_token_id, int):
        return frozenset({int(eos_token_id)})
    return frozenset(int(x) for x in eos_token_id if x is not None)


def _logits_to_probs(logits_1d: torch.Tensor, temperature: float, top_p: float = 1.0) -> torch.Tensor:
    probs = F.softmax(logits_1d.float() / float(temperature), dim=-1)
    if 0.0 < float(top_p) < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cum_probs - sorted_probs) > float(top_p)
        remove_mask[0] = False
        filtered_sorted = sorted_probs.masked_fill(remove_mask, 0.0)
        denom = filtered_sorted.sum().clamp_min(1e-12)
        filtered = torch.zeros_like(probs)
        filtered.scatter_(0, sorted_idx, filtered_sorted / denom)
        return filtered
    return probs


def _sample_from_logits(
    logits_1d: torch.Tensor,
    temperature: float,
    generator: torch.Generator | None = None,
    *,
    top_p: float = 1.0,
) -> int:
    if temperature <= 0.0:
        return int(logits_1d.argmax(dim=-1).item())
    probs = _logits_to_probs(logits_1d, temperature=temperature, top_p=top_p)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def verify_draft_tokens_exact(
    draft_tokens: Sequence[int],
    draft_logits_list: Sequence[torch.Tensor],
    target_logits_seq: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[list[int], int]:
    """Mathematically lossless speculative verification (exact greedy or Leviathan et al. rejection sampling)."""
    gamma = len(draft_tokens)
    if target_logits_seq.shape[0] != gamma + 1:
        raise ValueError(f"Expected target_logits_seq.shape[0] == {gamma + 1}, got {target_logits_seq.shape[0]}.")
    committed: list[int] = []
    n_accepted = 0

    if temperature <= 0.0:
        for i in range(gamma):
            tgt_tok = int(target_logits_seq[i].argmax(dim=-1).item())
            if int(draft_tokens[i]) == tgt_tok:
                committed.append(int(draft_tokens[i]))
                n_accepted += 1
            else:
                committed.append(tgt_tok)
                return committed, n_accepted
        bonus_tok = int(target_logits_seq[gamma].argmax(dim=-1).item())
        committed.append(bonus_tok)
        return committed, n_accepted

    for i in range(gamma):
        d_tok = int(draft_tokens[i])
        p = _logits_to_probs(draft_logits_list[i], temperature=temperature, top_p=top_p)
        q = _logits_to_probs(target_logits_seq[i], temperature=temperature, top_p=top_p)
        p_d = float(p[d_tok].item())
        q_d = float(q[d_tok].item())
        accept_prob = 1.0 if p_d <= 0.0 else min(1.0, q_d / p_d)
        u = float(torch.rand((), device=q.device, generator=generator).item())
        if u < accept_prob:
            committed.append(d_tok)
            n_accepted += 1
        else:
            residual = (q - p).clamp(min=0.0)
            r_sum = float(residual.sum().item())
            if r_sum > 1e-12:
                residual = residual / r_sum
                corr_tok = int(torch.multinomial(residual, num_samples=1, generator=generator).item())
            else:
                corr_tok = int(torch.multinomial(q, num_samples=1, generator=generator).item())
            committed.append(corr_tok)
            return committed, n_accepted

    q_bonus = _logits_to_probs(target_logits_seq[gamma], temperature=temperature, top_p=top_p)
    bonus_tok = int(torch.multinomial(q_bonus, num_samples=1, generator=generator).item())
    committed.append(bonus_tok)
    return committed, n_accepted


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class SpeculativeGenerationResult:
    """Output token IDs and wall-clock / acceptance telemetry from speculative decoding."""

    tokens: list[int]
    n_generated: int
    n_rounds: int
    total_draft_proposed: int
    total_draft_accepted: int
    total_draft_tested: int
    mean_accepted_per_round: float
    mean_tokens_per_round: float
    realized_alpha: float
    accept_over_gamma: float
    prefill_ms: float
    decode_ms: float
    draft_ms: float
    verify_ms: float
    decode_tok_s: float
    total_tok_s: float


def _empty_result(
    prefill_ms: float = 0.0, tokens: list[int] | None = None, n_rounds: int = 0
) -> SpeculativeGenerationResult:
    toks = list(tokens or [])
    n_gen = len(toks)
    return SpeculativeGenerationResult(
        tokens=toks,
        n_generated=n_gen,
        n_rounds=n_rounds,
        total_draft_proposed=0,
        total_draft_accepted=0,
        total_draft_tested=0,
        mean_accepted_per_round=0.0,
        mean_tokens_per_round=1.0 if n_gen else 0.0,
        realized_alpha=1.0,
        accept_over_gamma=0.0,
        prefill_ms=round(prefill_ms, 2),
        decode_ms=0.0,
        draft_ms=0.0,
        verify_ms=0.0,
        decode_tok_s=0.0,
        total_tok_s=round(n_gen * 1000.0 / max(prefill_ms, 1e-6), 3) if n_gen else 0.0,
    )


@torch.inference_mode()
def baseline_generate_3pass(
    adapter: TheseusDraftAdapter,
    prompt_ids: torch.LongTensor,
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    eos_token_id: int | Sequence[int] | None = None,
    seed: int = 42,
) -> SpeculativeGenerationResult:
    """Sequential 3-pass target generation with the draft adapter strictly OFF."""
    if max_new_tokens <= 0:
        return _empty_result()
    device = prompt_ids.device
    eos_set = _normalize_eos_ids(eos_token_id)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    model = adapter.model
    backbone = adapter.backbone

    with adapter.mode_context("target"):
        cache = DynamicCache(config=backbone.config)
        _sync_cuda(device)
        t_pf0 = time.perf_counter()
        out = model(input_ids=prompt_ids, cache=cache, use_cache=True, logits_to_keep=1)
        _sync_cuda(device)
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        first_tok = _sample_from_logits(out.logits[0, -1], temperature, gen, top_p=top_p)
        generated = [first_tok]
        if first_tok in eos_set or max_new_tokens == 1:
            return _empty_result(prefill_ms=prefill_ms, tokens=generated, n_rounds=0)

        _sync_cuda(device)
        t_dec0 = time.perf_counter()
        cur_tok = first_tok
        for _ in range(max_new_tokens - 1):
            step_in = torch.tensor([[cur_tok]], dtype=torch.long, device=device)
            out = model(input_ids=step_in, cache=cache, use_cache=True, logits_to_keep=1)
            cur_tok = _sample_from_logits(out.logits[0, -1], temperature, gen, top_p=top_p)
            generated.append(cur_tok)
            if cur_tok in eos_set:
                break
        _sync_cuda(device)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0

    n_gen = len(generated)
    n_dec_toks = max(0, n_gen - 1)
    decode_tok_s = (n_dec_toks / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
    total_tok_s = n_gen / ((prefill_ms + decode_ms) / 1000.0)
    return SpeculativeGenerationResult(
        tokens=generated,
        n_generated=n_gen,
        n_rounds=n_dec_toks,
        total_draft_proposed=0,
        total_draft_accepted=0,
        total_draft_tested=0,
        mean_accepted_per_round=0.0,
        mean_tokens_per_round=1.0,
        realized_alpha=1.0,
        accept_over_gamma=0.0,
        prefill_ms=round(prefill_ms, 2),
        decode_ms=round(decode_ms, 2),
        draft_ms=0.0,
        verify_ms=round(decode_ms, 2),
        decode_tok_s=round(decode_tok_s, 3),
        total_tok_s=round(total_tok_s, 3),
    )


@torch.inference_mode()
def theseus_speculative_generate(
    adapter: TheseusDraftAdapter,
    prompt_ids: torch.LongTensor,
    *,
    draft_mode: str | None = None,
    draft_k: int | None = None,
    gamma: int | None = None,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    eos_token_id: int | Sequence[int] | None = None,
    seed: int = 42,
    shared_l0_l17: bool = False,
) -> SpeculativeGenerationResult:
    """Zero-intermediate-sync mathematically lossless Theseus 2.0 self-speculative decoder.

    Preserves exact target output distribution (bit-exact greedy at ``temperature=0.0`` and
    Leviathan et al. exact rejection sampling at ``temperature > 0.0``) and always restores
    ``adapter.set_mode("target")`` on exit so frozen target invariance holds with ``max_abs == 0.0``.
    """
    if max_new_tokens <= 0:
        return _empty_result()
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError(
            f"theseus_speculative_generate expects prompt_ids shape [1, T], got {tuple(prompt_ids.shape)}."
        )

    eff_mode = draft_mode or adapter.default_draft_mode
    if eff_mode not in ("draft_zero_shot", "draft_varA", "draft_varB"):
        raise ValueError(f"Unsupported draft_mode={eff_mode!r}.")
    k_val = int(gamma if gamma is not None else (draft_k if draft_k is not None else DEFAULT_THESEUS_DRAFT_K))
    if k_val < 1:
        raise ValueError(f"Speculative draft lookahead k must be >= 1, got {k_val}.")

    if shared_l0_l17:
        if eff_mode not in ("draft_varA", "draft_zero_shot"):
            raise ValueError("shared_l0_l17=True requires identical L0..L17 weights (draft_varA or draft_zero_shot).")
        return _speculative_generate_shared_prefix(
            adapter,
            prompt_ids,
            draft_mode=eff_mode,
            gamma=k_val,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_token_id,
            seed=seed,
        )

    use_bridge = eff_mode in ("draft_varA", "draft_varB")
    quiet_swa = eff_mode == "draft_varB"
    eos_set = _normalize_eos_ids(eos_token_id)

    device = prompt_ids.device
    is_cuda = device.type == "cuda"
    gen_draft = torch.Generator(device=device)
    gen_draft.manual_seed(int(seed) + 10007)
    gen_verify = torch.Generator(device=device)
    gen_verify.manual_seed(int(seed))

    model = adapter.model
    backbone = adapter.backbone

    _sync_cuda(device)
    t_pf0 = time.perf_counter()

    try:
        adapter.set_mode("target")
        target_cache = DynamicCache(config=backbone.config)
        target_cache.activate_past_recording()
        out_t = model(input_ids=prompt_ids, cache=target_cache, use_cache=True, logits_to_keep=1)
        crop_inkling_cache(target_cache, 0)
        first_tok = _sample_from_logits(out_t.logits[0, -1], temperature, gen_verify, top_p=top_p)

        adapter.set_mode(eff_mode)
        draft_cache = DynamicCache(config=backbone.config)
        draft_cache.activate_past_recording()
        _, draft_cache, _ = adapter._forward_draft_inner(
            prompt_ids, cache=draft_cache, use_bridge=use_bridge, quiet_swa=quiet_swa, logits_to_keep=1
        )
        crop_inkling_cache(draft_cache, 0)

        _sync_cuda(device)
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        generated = [first_tok]
        if first_tok in eos_set or max_new_tokens == 1:
            return _empty_result(prefill_ms=prefill_ms, tokens=generated, n_rounds=0)

        cur_tok = first_tok
        draft_pending: list[int] = [cur_tok]
        n_rounds = 0
        tot_proposed = 0
        tot_accepted = 0
        tot_tested = 0

        draft_events: list[tuple[Any, Any]] = []
        verify_events: list[tuple[Any, Any]] = []
        cpu_draft_ms = 0.0
        cpu_verify_ms = 0.0

        _sync_cuda(device)
        t_dec0 = time.perf_counter()

        while len(generated) < max_new_tokens:
            remaining = max_new_tokens - len(generated)
            g_eff = min(k_val, remaining)
            if g_eff <= 0:
                break

            adapter.set_mode(eff_mode)
            if is_cuda:
                ed0 = torch.cuda.Event(enable_timing=True)
                ed1 = torch.cuda.Event(enable_timing=True)
                ed0.record()
            else:
                td0 = time.perf_counter()

            draft_tokens: list[int] = []
            draft_logits_list: list[torch.Tensor] = []

            d_in = torch.tensor([draft_pending], dtype=torch.long, device=device)
            d_logits, draft_cache, _ = adapter._forward_draft_inner(
                d_in, cache=draft_cache, use_bridge=use_bridge, quiet_swa=quiet_swa, logits_to_keep=1
            )
            d_logit_1d = d_logits[0, -1]
            d_tok = _sample_from_logits(d_logit_1d, temperature, gen_draft, top_p=top_p)
            draft_tokens.append(d_tok)
            draft_logits_list.append(d_logit_1d)

            for _ in range(1, g_eff):
                d_in = torch.tensor([[d_tok]], dtype=torch.long, device=device)
                d_logits, draft_cache, _ = adapter._forward_draft_inner(
                    d_in, cache=draft_cache, use_bridge=use_bridge, quiet_swa=quiet_swa, logits_to_keep=1
                )
                d_logit_1d = d_logits[0, -1]
                d_tok = _sample_from_logits(d_logit_1d, temperature, gen_draft, top_p=top_p)
                draft_tokens.append(d_tok)
                draft_logits_list.append(d_logit_1d)

            if is_cuda:
                ed1.record()
                draft_events.append((ed0, ed1))
            else:
                cpu_draft_ms += (time.perf_counter() - td0) * 1000.0

            adapter.set_mode("target")
            if is_cuda:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
            else:
                tv0 = time.perf_counter()

            verify_in = torch.tensor([[cur_tok] + draft_tokens], dtype=torch.long, device=device)
            out_v = model(input_ids=verify_in, cache=target_cache, use_cache=True)
            target_logits_seq = out_v.logits[0]

            if is_cuda:
                ev1.record()
                verify_events.append((ev0, ev1))
            else:
                cpu_verify_ms += (time.perf_counter() - tv0) * 1000.0

            committed, n_acc = verify_draft_tokens_exact(
                draft_tokens,
                draft_logits_list,
                target_logits_seq,
                temperature=temperature,
                top_p=top_p,
                generator=gen_verify,
            )
            n_rounds += 1
            tot_proposed += g_eff
            tot_accepted += n_acc
            tot_tested += min(n_acc + 1, g_eff)

            hit_stop = False
            for tok in committed:
                generated.append(tok)
                if tok in eos_set or len(generated) >= max_new_tokens:
                    hit_stop = True
                    break
            if hit_stop:
                break

            crop_inkling_cache(target_cache, -(g_eff - n_acc))
            if n_acc < g_eff:
                crop_inkling_cache(draft_cache, -(g_eff - 1 - n_acc))
                cur_tok = committed[-1]
                draft_pending = [cur_tok]
            else:
                crop_inkling_cache(draft_cache, 0)
                cur_tok = committed[-1]
                draft_pending = [draft_tokens[-1], cur_tok]
    finally:
        adapter.set_mode("target")

    _sync_cuda(device)
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0

    if is_cuda:
        draft_ms = sum(e0.elapsed_time(e1) for e0, e1 in draft_events)
        verify_ms = sum(e0.elapsed_time(e1) for e0, e1 in verify_events)
    else:
        draft_ms = cpu_draft_ms
        verify_ms = cpu_verify_ms

    n_gen = len(generated)
    n_dec_toks = max(0, n_gen - 1)
    decode_tok_s = (n_dec_toks / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
    total_tok_s = n_gen / ((prefill_ms + decode_ms) / 1000.0)
    return SpeculativeGenerationResult(
        tokens=generated,
        n_generated=n_gen,
        n_rounds=n_rounds,
        total_draft_proposed=tot_proposed,
        total_draft_accepted=tot_accepted,
        total_draft_tested=tot_tested,
        mean_accepted_per_round=round(tot_accepted / max(n_rounds, 1), 4),
        mean_tokens_per_round=round((tot_accepted + n_rounds) / max(n_rounds, 1), 4),
        realized_alpha=round(tot_accepted / max(tot_tested, 1), 5),
        accept_over_gamma=round(tot_accepted / max(tot_proposed, 1), 5),
        prefill_ms=round(prefill_ms, 2),
        decode_ms=round(decode_ms, 2),
        draft_ms=round(draft_ms, 2),
        verify_ms=round(verify_ms, 2),
        decode_tok_s=round(decode_tok_s, 3),
        total_tok_s=round(total_tok_s, 3),
    )


@torch.inference_mode()
def _speculative_generate_shared_prefix(
    adapter: TheseusDraftAdapter,
    prompt_ids: torch.LongTensor,
    *,
    draft_mode: str = "draft_varA",
    gamma: int = 5,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    eos_token_id: int | Sequence[int] | None = None,
    seed: int = 42,
) -> SpeculativeGenerationResult:
    """Shared-prefix ``L0..L17`` self-speculative decoding for ``FullSWA`` adapters."""
    device = prompt_ids.device
    eos_set = _normalize_eos_ids(eos_token_id)
    gen_draft = torch.Generator(device=device)
    gen_draft.manual_seed(int(seed) + 10007)
    gen_verify = torch.Generator(device=device)
    gen_verify.manual_seed(int(seed))

    model = adapter.model
    backbone = adapter.backbone

    _sync_cuda(device)
    t_pf0 = time.perf_counter()

    try:
        with adapter.mode_context("target"):
            target_tail_cache = DynamicCache(config=backbone.config)
            target_tail_cache.activate_past_recording()
            out_t = model(input_ids=prompt_ids, cache=target_tail_cache, use_cache=True, logits_to_keep=1)
            crop_inkling_cache(target_tail_cache, 0)
            first_tok = _sample_from_logits(out_t.logits[0, -1], temperature, gen_verify, top_p=top_p)

        draft_cache = DynamicCache(config=backbone.config)
        draft_cache.activate_past_recording()
        for li in range(adapter.loop_end):
            draft_cache.layers[li] = target_tail_cache.layers[li]
        tmp_draft_cache = DynamicCache(config=backbone.config)
        tmp_draft_cache.activate_past_recording()
        _, tmp_draft_cache, _ = adapter.forward_draft(
            prompt_ids, cache=tmp_draft_cache, mode=draft_mode, logits_to_keep=1
        )
        crop_inkling_cache(tmp_draft_cache, 0)
        for li in range(adapter.loop_end, adapter.num_hidden_layers):
            draft_cache.layers[li] = tmp_draft_cache.layers[li]
        del tmp_draft_cache

        _sync_cuda(device)
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        generated = [first_tok]
        if first_tok in eos_set or max_new_tokens == 1:
            return _empty_result(prefill_ms=prefill_ms, tokens=generated, n_rounds=0)

        cur_tok = first_tok
        pending_coda_catchup_state: dict[str, torch.Tensor] | None = None
        n_rounds = 0
        tot_proposed = 0
        tot_accepted = 0
        tot_tested = 0
        draft_ms = 0.0
        verify_ms = 0.0

        _sync_cuda(device)
        t_dec0 = time.perf_counter()

        while len(generated) < max_new_tokens:
            remaining = max_new_tokens - len(generated)
            g_eff = min(int(gamma), remaining)
            if g_eff <= 0:
                break

            _sync_cuda(device)
            t_d0 = time.perf_counter()
            if pending_coda_catchup_state is not None:
                _ = adapter.forward_draft_coda_only(
                    pending_coda_catchup_state["pass0_h"],
                    pending_coda_catchup_state["pass0_bs"],
                    draft_coda_cache=draft_cache,
                    mode=draft_mode,
                )
                pending_coda_catchup_state = None

            draft_tokens: list[int] = []
            draft_logits_list: list[torch.Tensor] = []
            cached_l0_l17_list: list[dict[str, torch.Tensor]] = []

            step_tok = cur_tok
            for _ in range(g_eff):
                d_in = torch.tensor([[step_tok]], dtype=torch.long, device=device)
                d_logits, draft_cache, l0_l17_st = adapter.forward_draft(
                    d_in, cache=draft_cache, mode=draft_mode, logits_to_keep=1, return_l0_l17_states=True
                )
                assert l0_l17_st is not None
                cached_l0_l17_list.append(l0_l17_st)
                d_logit_1d = d_logits[0, -1]
                step_tok = _sample_from_logits(d_logit_1d, temperature, gen_draft, top_p=top_p)
                draft_tokens.append(step_tok)
                draft_logits_list.append(d_logit_1d)

            _sync_cuda(device)
            draft_ms += (time.perf_counter() - t_d0) * 1000.0

            _sync_cuda(device)
            t_v0 = time.perf_counter()
            last_d_in = torch.tensor([[draft_tokens[-1]]], dtype=torch.long, device=device)
            target_logits_seq, last_l0_l17_st = adapter.forward_target_shared_prefix_verify(
                last_d_in,
                cached_l0_l17_list,
                shared_prefix_cache=draft_cache,
                target_tail_cache=target_tail_cache,
            )
            target_logits_seq = target_logits_seq[0]
            _sync_cuda(device)
            verify_ms += (time.perf_counter() - t_v0) * 1000.0

            committed, n_acc = verify_draft_tokens_exact(
                draft_tokens,
                draft_logits_list,
                target_logits_seq,
                temperature=temperature,
                top_p=top_p,
                generator=gen_verify,
            )
            n_rounds += 1
            tot_proposed += g_eff
            tot_accepted += n_acc
            tot_tested += min(n_acc + 1, g_eff)

            hit_stop = False
            for tok in committed:
                generated.append(tok)
                if tok in eos_set or len(generated) >= max_new_tokens:
                    hit_stop = True
                    break
            if hit_stop:
                break

            n_rem_target = g_eff - n_acc
            crop_inkling_cache(draft_cache, -n_rem_target, layer_indices=range(0, adapter.loop_end))
            crop_inkling_cache(
                target_tail_cache, -n_rem_target, layer_indices=range(adapter.loop_end, len(target_tail_cache.layers))
            )

            if n_acc < g_eff:
                crop_inkling_cache(
                    draft_cache, -(g_eff - 1 - n_acc), layer_indices=range(adapter.loop_end, adapter.num_hidden_layers)
                )
                pending_coda_catchup_state = None
            else:
                crop_inkling_cache(draft_cache, 0, layer_indices=range(adapter.loop_end, adapter.num_hidden_layers))
                pending_coda_catchup_state = last_l0_l17_st

            cur_tok = committed[-1]
    finally:
        adapter.set_mode("target")

    _sync_cuda(device)
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    n_gen = len(generated)
    n_dec_toks = max(0, n_gen - 1)
    decode_tok_s = (n_dec_toks / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
    total_tok_s = n_gen / ((prefill_ms + decode_ms) / 1000.0)
    return SpeculativeGenerationResult(
        tokens=generated,
        n_generated=n_gen,
        n_rounds=n_rounds,
        total_draft_proposed=tot_proposed,
        total_draft_accepted=tot_accepted,
        total_draft_tested=tot_tested,
        mean_accepted_per_round=round(tot_accepted / max(n_rounds, 1), 4),
        mean_tokens_per_round=round((tot_accepted + n_rounds) / max(n_rounds, 1), 4),
        realized_alpha=round(tot_accepted / max(tot_tested, 1), 5),
        accept_over_gamma=round(tot_accepted / max(tot_proposed, 1), 5),
        prefill_ms=round(prefill_ms, 2),
        decode_ms=round(decode_ms, 2),
        draft_ms=round(draft_ms, 2),
        verify_ms=round(verify_ms, 2),
        decode_tok_s=round(decode_tok_s, 3),
        total_tok_s=round(total_tok_s, 3),
    )


@torch.inference_mode()
def generate_onpolicy_batched_3pass(
    adapter: TheseusDraftAdapter,
    prompt_id_lists: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 112,
    temperature: float = 0.7,
    eos_token_id: int = 200006,
    pad_token_id: int | None = None,
    seed: int = 42,
) -> list[list[int]]:
    """Generate on-policy 3-pass target completions in one left-padded batched pass."""
    if not prompt_id_lists:
        return []
    model = adapter.model
    backbone = adapter.backbone
    device = next(backbone.parameters()).device
    pad_id = int(eos_token_id if pad_token_id is None else pad_token_id)

    bs = len(prompt_id_lists)
    max_p = max(len(p) for p in prompt_id_lists)
    ids = torch.full((bs, max_p), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((bs, max_p), dtype=torch.long, device=device)
    for i, p in enumerate(prompt_id_lists):
        plen = len(p)
        ids[i, max_p - plen :] = torch.tensor(p, dtype=torch.long, device=device)
        mask[i, max_p - plen :] = 1
    pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    def _sample_batch(logits_2d: torch.Tensor) -> torch.LongTensor:
        if temperature <= 0.0:
            return logits_2d.argmax(dim=-1, keepdim=True)
        probs = F.softmax(logits_2d.float() / float(temperature), dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=gen)

    generated: list[list[int]] = [[] for _ in range(bs)]
    finished = [False] * bs

    with adapter.mode_context("target"):
        cache = DynamicCache(config=backbone.config)
        out = model(
            input_ids=ids, attention_mask=mask, position_ids=pos, cache=cache, use_cache=True, logits_to_keep=1
        )
        next_toks = _sample_batch(out.logits[:, -1])
        cur_pos = pos[:, -1:] + 1

        for step in range(max_new_tokens):
            toks_cpu = next_toks.squeeze(-1).tolist()
            all_done = True
            for i, t in enumerate(toks_cpu):
                if not finished[i]:
                    generated[i].append(int(t))
                    if int(t) == int(eos_token_id):
                        finished[i] = True
                if not finished[i]:
                    all_done = False
            if all_done or step + 1 >= max_new_tokens:
                break

            mask = torch.cat([mask, torch.ones((bs, 1), dtype=torch.long, device=device)], dim=1)
            out = model(
                input_ids=next_toks,
                attention_mask=mask,
                position_ids=cur_pos,
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            next_toks = _sample_batch(out.logits[:, -1])
            cur_pos = cur_pos + 1

    return generated
