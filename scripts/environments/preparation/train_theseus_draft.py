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

"""Reproducible Theseus 2.0 1-pass (+ Quiet-9 SWA) draft adapter trainer for Inkling-2-Mini.

Implements the ~2.5-minute closed-form FP64 DUME ridge warm-start followed by cached-prefix
progressive alignment: Forward KL + 0.20*(Song-2012 UCKA + 0.25*D-MNN) + SIGReg(0.02),
producing compact (~21 MiB BF16) draft-only safetensors checkpoints with zero frozen target drift.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.environments.tasks.kernelforge.theseus_spec_decode import (
    QUIET9_CODA_SWA_LAYERS,
    QUIET9_PRE_CODA_SWA_LAYERS,
    SIGRegManifoldShield,
    TheseusDraftAdapter,
    compute_rankme,
    dmnn_loss,
    forward_kl_mixture_loss,
    generate_onpolicy_batched_3pass,
    precentered_ucka_loss,
    rep_norm_mse_loss,
    save_theseus_draft_adapter,
    snapshot_frozen_target_hashes,
    theseus2_multi_layer_rep_loss,
    verify_frozen_target_hashes,
)
from halo.kernels.fused_profile import fused_profile_status

logger = logging.getLogger(__name__)

DEFAULT_RIDGE_LAMBDAS: tuple[float, ...] = (0.02, 0.1, 0.5, 2.0)
DEFAULT_DOMAIN_WEIGHTS: dict[str, tuple[int, float]] = {
    "kernel_comp": (2, 0.24),
    "math_all": (1, 0.20),
    "general_raw": (1, 0.14),
    "general_chat_cot": (1, 0.18),
}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def evenly_spaced_indices(start: int, end: int, count: int) -> list[int]:
    length = max(0, int(end) - int(start))
    if length == 0 or count <= 0:
        return []
    if length <= count:
        return list(range(int(start), int(end)))
    if count == 1:
        return [int(start) + length // 2]
    return sorted({int(start) + int(round(i * (length - 1) / (count - 1))) for i in range(count)})


def _extract_row_text(row: dict[str, Any]) -> str:
    for key in ("formatted_text", "text", "prompt"):
        val = row.get(key)
        if isinstance(val, str) and val:
            return val
    raise ValueError(f"Training row {row.get('id', '<unknown>')} missing 'formatted_text'/'text'/'prompt'.")


def prepare_tokenized_items(
    rows: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    is_train: bool,
    onpolicy_map: dict[int, tuple[list[int], int]] | None = None,
    max_seq_len: int = 3840,
    max_train_positions: int = 448,
) -> list[dict[str, Any]]:
    """Tokenize alignment JSONL rows into structured items with logit and representation positions."""
    items: list[dict[str, Any]] = []
    onpol = onpolicy_map or {}
    for idx, row in enumerate(rows):
        if is_train and idx in onpol:
            ids, es = onpol[idx]
        elif isinstance(row.get("input_ids"), list) and row["input_ids"]:
            ids = [int(t) for t in row["input_ids"]]
            es = int(row.get("eval_start_token", max(1, len(ids) // 4)))
        else:
            ids = [int(t) for t in tokenizer.encode(_extract_row_text(row), add_special_tokens=False)]
            es = int(row.get("eval_start_token", max(1, len(ids) // 4)))

        if len(ids) < 4:
            continue
        if is_train:
            cap = min(len(ids), max(es + 640, 768), int(max_seq_len))
            ids = ids[:cap]
        else:
            ids = ids[: max(int(max_seq_len), 4608)]

        es = min(max(1, es), len(ids) - 1)
        eval_len = len(ids) - es
        domain = str(row.get("domain", "general"))
        sub_bucket = str(row.get("sub_bucket", domain))
        if is_train:
            logit_pos = evenly_spaced_indices(es - 1, len(ids) - 1, min(eval_len, int(max_train_positions)))
            rep_pos = [p + 1 for p in logit_pos]
        else:
            logit_pos = list(range(es - 1, len(ids) - 1))
            n_rep = 32 if domain in ("kernel", "math") else 16
            rep_pos = evenly_spaced_indices(es, len(ids), n_rep)
        if not logit_pos:
            continue
        items.append(
            {
                "id": str(row.get("id", f"row_{idx:04d}")),
                "domain": domain,
                "sub_bucket": sub_bucket,
                "family": str(row.get("family", "")),
                "ids": ids,
                "seq_len": len(ids),
                "eval_start": es,
                "logit_pos": logit_pos,
                "rep_pos": rep_pos,
            }
        )
    return items


@torch.no_grad()
def harvest_cached_prefix_states(
    adapter: TheseusDraftAdapter,
    items: Sequence[dict[str, Any]],
    *,
    include_fullswa: bool = True,
    include_quiet9: bool = True,
    cache_dtype: torch.dtype = torch.bfloat16,
    label: str = "train",
) -> list[dict[str, Any]]:
    """Harvest frozen 3-pass teacher targets and Pass-0 prefix states (FullSWA and/or Quiet-9)."""
    t0 = time.monotonic()
    device = next(adapter.backbone.parameters()).device
    cached: list[dict[str, Any] | None] = [None] * len(items)

    math_prompt_idx_by_id = {it["id"]: i for i, it in enumerate(items) if it["sub_bucket"] == "math_prompt"}
    skip_indices: set[int] = set()
    visit_order = [i for i, it in enumerate(items) if it["sub_bucket"] != "math_prompt"] + [
        i for i, it in enumerate(items) if it["sub_bucket"] == "math_prompt"
    ]
    n_done = 0

    def _pack(
        target_it: dict[str, Any],
        teacher_states: dict[str, torch.Tensor],
        quiet_h: torch.Tensor | None,
        quiet_bs: torch.Tensor | None,
        plen: int | None = None,
    ) -> dict[str, Any]:
        lpos = torch.tensor(target_it["logit_pos"], dtype=torch.long, device=device)
        rpos = torch.tensor(target_it["rep_pos"], dtype=torch.long, device=device)
        t_ids = torch.tensor(target_it["ids"], dtype=torch.long)
        targets = t_ids[lpos.cpu() + 1]
        sl = slice(None, plen) if plen is not None else slice(None)
        entry: dict[str, Any] = {
            "id": target_it["id"],
            "domain": target_it["domain"],
            "sub_bucket": target_it["sub_bucket"],
            "seq_len": target_it["seq_len"],
            "logit_pos": lpos.cpu(),
            "rep_pos": rpos.cpu(),
            "targets": targets,
            "t_h_L17_p2_rep": teacher_states["h_L17_p2"][0, rpos].to(cache_dtype).cpu(),
            "t_pre_L12_p2_rep": teacher_states["pre_L12_p2"][0, rpos].to(cache_dtype).cpu(),
            "t_h_L20_p2_rep": teacher_states["h_L20_p2"][0, rpos].to(cache_dtype).cpu(),
            "t_h_L23_p2_rep": teacher_states["h_L23_p2"][0, rpos].to(cache_dtype).cpu(),
            "t_h_final_p2_logit": teacher_states["h_final_p2"][0, lpos].to(cache_dtype).cpu(),
        }
        if include_fullswa:
            entry["fullswa_h_L17_p0"] = teacher_states["h_L17_p0"][:, sl, :].to(cache_dtype).cpu()
            entry["fullswa_bs_p0"] = teacher_states["block_states_p0"][:, sl, :, :].to(cache_dtype).cpu()
        if include_quiet9 and quiet_h is not None and quiet_bs is not None:
            entry["quiet9_turbo_h_L17_p0"] = quiet_h[:, sl, :].to(cache_dtype).cpu()
            entry["quiet9_turbo_bs_p0"] = quiet_bs[:, sl, :, :].to(cache_dtype).cpu()
        return entry

    for idx in visit_order:
        if idx in skip_indices:
            continue
        it = items[idx]
        inp = torch.tensor([it["ids"]], dtype=torch.long, device=device)
        ts = adapter.extract_teacher_3pass_states(inp)
        h_q9: torch.Tensor | None = None
        bs_q9: torch.Tensor | None = None
        if include_quiet9:
            h_q9, bs_q9 = adapter.extract_prefix_l0_l17(inp, quiet_pre_layers=QUIET9_PRE_CODA_SWA_LAYERS)

        cached[idx] = _pack(it, ts, h_q9, bs_q9)
        n_done += 1

        if it["sub_bucket"] == "math_comp" and it["id"] in math_prompt_idx_by_id:
            p_idx = math_prompt_idx_by_id[it["id"]]
            p_it = items[p_idx]
            p_len = len(p_it["ids"])
            if p_len <= len(it["ids"]) and it["ids"][:p_len] == p_it["ids"]:
                cached[p_idx] = _pack(p_it, ts, h_q9, bs_q9, plen=p_len)
                skip_indices.add(p_idx)
                n_done += 1

        if n_done % 40 == 0 or n_done >= len(items):
            logger.info(
                "[Stage 0B %s] %d/%d sequences harvested (%.1fs)", label, n_done, len(items), time.monotonic() - t0
            )

    return [c for c in cached if c is not None]


def _gather_ridge_pairs(
    cache_list: Sequence[dict[str, Any]],
    *,
    variant: str,
    device: torch.device,
    max_per_bucket: dict[str, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hk = f"{variant}_h_L17_p0"
    bk = f"{variant}_bs_p0"
    caps = max_per_bucket or {
        "kernel_comp": 12000,
        "math_prompt": 2500,
        "math_comp": 2500,
        "general_raw": 3500,
        "general_chat_cot": 3500,
    }
    by_b: dict[str, list[dict[str, Any]]] = {}
    for c in cache_list:
        key = c["sub_bucket"] if c["sub_bucket"] in caps else c["domain"]
        by_b.setdefault(key, []).append(c)

    xs_h, ys_h, xs_b, ys_b = [], [], [], []
    for bname, rows_b in by_b.items():
        if not rows_b:
            continue
        cap = caps.get(bname, 4000)
        d_xh, d_yh, d_xb, d_yb = [], [], [], []
        for c in rows_b:
            rp = c["rep_pos"]
            d_xh.append(c[hk][0, rp])
            d_yh.append(c["t_h_L17_p2_rep"])
            d_xb.append(c[bk][0, rp, -1, :])
            d_yb.append(c["t_pre_L12_p2_rep"])
        x_h = torch.cat(d_xh, dim=0)
        y_h = torch.cat(d_yh, dim=0)
        x_b = torch.cat(d_xb, dim=0)
        y_b = torch.cat(d_yb, dim=0)
        if x_h.shape[0] > cap:
            sel = torch.linspace(0, x_h.shape[0] - 1, cap).long()
            x_h, y_h, x_b, y_b = x_h[sel], y_h[sel], x_b[sel], y_b[sel]
        elif bname in ("general_raw", "general_chat_cot", "general") and x_h.shape[0] < cap and len(by_b) > 1:
            reps = min(3, max(1, cap // max(1, x_h.shape[0])))
            x_h, y_h, x_b, y_b = (
                x_h.repeat(reps, 1),
                y_h.repeat(reps, 1),
                x_b.repeat(reps, 1),
                y_b.repeat(reps, 1),
            )
        xs_h.append(x_h)
        ys_h.append(y_h)
        xs_b.append(x_b)
        ys_b.append(y_b)

    return (
        torch.cat(xs_h, dim=0).to(device),
        torch.cat(ys_h, dim=0).to(device),
        torch.cat(xs_b, dim=0).to(device),
        torch.cat(ys_b, dim=0).to(device),
    )


def fit_stage0_dume_ridge(
    adapter: TheseusDraftAdapter,
    train_cache: Sequence[dict[str, Any]],
    *,
    variant: str,
    val_cache: Sequence[dict[str, Any]] | None = None,
    lambda_grid: Sequence[float] = DEFAULT_RIDGE_LAMBDAS,
) -> dict[str, Any]:
    """Fit closed-form FP64 DUME Ridge warm-starts for ``bridge_h`` and ``bridge_b12``."""
    t0 = time.monotonic()
    device = next(adapter.bridge_h.parameters()).device
    tr_xh, tr_yh, tr_xb, tr_yb = _gather_ridge_pairs(train_cache, variant=variant, device=device)
    va_xh = va_yh = va_xb = va_yb = None
    if val_cache:
        va_xh, va_yh, va_xb, va_yb = _gather_ridge_pairs(
            val_cache,
            variant=variant,
            device=device,
            max_per_bucket={"kernel": 512, "math": 256, "general": 256},
        )
    ridge_h = adapter.bridge_h.warmstart_ridge(tr_xh, tr_yh, x_val=va_xh, y_val=va_yh, lambda_grid=lambda_grid)
    ridge_b12 = adapter.bridge_b12.warmstart_ridge(tr_xb, tr_yb, x_val=va_xb, y_val=va_yb, lambda_grid=lambda_grid)
    solve_s = round(time.monotonic() - t0, 2)
    logger.info(
        "[Stage 0 Ridge %s] solved in %.2fs | bridge_h train_R2=%s val_R2=%s | bridge_b12 train_R2=%s val_R2=%s",
        variant,
        solve_s,
        ridge_h.get("train_r2_diag_plus_lr"),
        ridge_h.get("val_r2_diag_plus_lr"),
        ridge_b12.get("train_r2_diag_plus_lr"),
        ridge_b12.get("val_r2_diag_plus_lr"),
    )
    return {"solve_s": solve_s, "bridge_h": ridge_h, "bridge_b12": ridge_b12}


def _build_balanced_pools(
    train_cache: Sequence[dict[str, Any]],
) -> tuple[dict[str, list[int]], list[tuple[str, float]]]:
    canonical = {
        "kernel_comp": [i for i, c in enumerate(train_cache) if c["sub_bucket"] == "kernel_comp"],
        "math_all": [i for i, c in enumerate(train_cache) if c["domain"] == "math"],
        "general_raw": [i for i, c in enumerate(train_cache) if c["sub_bucket"] == "general_raw"],
        "general_chat_cot": [i for i, c in enumerate(train_cache) if c["sub_bucket"] == "general_chat_cot"],
    }
    if all(canonical.values()):
        schedule = [
            ("kernel_comp", 0.24),
            ("kernel_comp", 0.24),
            ("math_all", 0.20),
            ("general_raw", 0.14),
            ("general_chat_cot", 0.18),
        ]
        return canonical, schedule

    # General fallback for arbitrary custom datasets: stratify evenly across present domains.
    by_dom: dict[str, list[int]] = {}
    for i, c in enumerate(train_cache):
        by_dom.setdefault(str(c["domain"]), []).append(i)
    dom_names = sorted(by_dom.keys())
    w = 1.0 / float(len(dom_names))
    return by_dom, [(d, w) for d in dom_names]


def run_stage1_theseus2_alignment(
    adapter: TheseusDraftAdapter,
    train_cache: Sequence[dict[str, Any]],
    *,
    variant: str,
    stage1a_steps: int = 80,
    stage1b_steps: int = 220,
    stage1a_batch_tokens: int = 384,
    max_logit_tokens: int = 320,
    max_rep_tokens: int = 192,
    lr_bridge_linear: float = 1.5e-4,
    lr_fast: float = 5.0e-4,
    lr_stage1a_nl: float = 8.0e-4,
    weight_decay: float = 0.01,
    lam_rep_start: float = 0.20,
    lam_rep_end: float = 0.08,
    dmnn_weight: float = 0.25,
    dmnn_k: int = 16,
    dmnn_tau: float = 0.35,
    sigreg_weight: float = 0.02,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Stage 1A bridge warmup + Stage 1B progressive KL + UCKA + D-MNN + SIGReg alignment."""
    t_tr0 = time.monotonic()
    device = next(adapter.bridge_h.parameters()).device
    rng = random.Random(int(seed))
    torch.manual_seed(int(seed))

    adapter.cast_draft_weights(torch.float32)
    mode = "draft_varB" if variant == "quiet9_turbo" else "draft_varA"
    quiet_coda = variant == "quiet9_turbo"
    hk = f"{variant}_h_L17_p0"
    bk = f"{variant}_bs_p0"

    sigreg_shield = SIGRegManifoldShield(
        num_slices=64, num_knots=17, t_max=3.0, weight=float(sigreg_weight), max_tokens=2048
    ).to(device)
    pools, batch_template = _build_balanced_pools(train_cache)
    train_log: list[dict[str, Any]] = []

    # --- Stage 1A: Fast Bridge-Only Representational Warmup ---
    if int(stage1a_steps) > 0:
        pool_xh, pool_p12, pool_p06, pool_yh, pool_yb = [], [], [], [], []
        for rows_idx in pools.values():
            for idx in rows_idx:
                c = train_cache[idx]
                rp = c["rep_pos"]
                pool_xh.append(c[hk][0, rp])
                pool_p12.append(c[bk][0, rp, -1, :])
                pool_p06.append(c[bk][0, rp, 1, :])
                pool_yh.append(c["t_h_L17_p2_rep"])
                pool_yb.append(c["t_pre_L12_p2_rep"])
        p_xh = torch.cat(pool_xh, dim=0).to(device)
        p_p12 = torch.cat(pool_p12, dim=0).to(device)
        p_p06 = torch.cat(pool_p06, dim=0).to(device)
        p_yh = torch.cat(pool_yh, dim=0).to(device)
        p_yb = torch.cat(pool_yb, dim=0).to(device)
        n_pool = int(p_xh.shape[0])

        lin_names = {"diag_scale", "lr_down.weight", "lr_up.weight", "bias"}
        g_lin = [p for n, p in adapter.bridge_h.named_parameters() if n in lin_names] + [
            p for n, p in adapter.bridge_b12.named_parameters() if n in lin_names
        ]
        g_nl = [p for n, p in adapter.bridge_h.named_parameters() if n not in lin_names] + [
            p for n, p in adapter.bridge_b12.named_parameters() if n not in lin_names
        ]
        opt1a = torch.optim.AdamW(
            [{"params": g_lin, "lr": float(lr_bridge_linear)}, {"params": g_nl, "lr": float(lr_stage1a_nl)}],
            weight_decay=float(weight_decay),
        )
        eff_bs = min(int(stage1a_batch_tokens), n_pool)
        loss_1a_val = 0.0
        for _ in range(int(stage1a_steps)):
            opt1a.zero_grad(set_to_none=True)
            idx_b = torch.randint(0, n_pool, (max(4, eff_bs),), device=device)
            pred_h = adapter.bridge_h(p_xh[idx_b], cross_inputs=(p_p12[idx_b], p_p06[idx_b]))
            pred_b = adapter.bridge_b12(p_p12[idx_b])
            rep_h, sig_h, _ = theseus2_multi_layer_rep_loss(
                [pred_h],
                [p_yh[idx_b]],
                sigreg_shield=sigreg_shield,
                ucka_weight=1.0,
                dmnn_weight=float(dmnn_weight),
                dmnn_k=int(dmnn_k),
                dmnn_tau=float(dmnn_tau),
                sigreg_weight=float(sigreg_weight),
            )
            loss_1a = (
                rep_h
                + sig_h
                + 0.8 * rep_norm_mse_loss(pred_h, p_yh[idx_b])
                + 0.35 * precentered_ucka_loss(pred_b, p_yb[idx_b], row_normalize=True)
                + 0.5 * rep_norm_mse_loss(pred_b, p_yb[idx_b])
            )
            loss_1a.backward()
            torch.nn.utils.clip_grad_norm_(adapter.bridge_parameters(), 1.0)
            opt1a.step()
            loss_1a_val = float(loss_1a.detach().item())
        logger.info(
            "[%s] Stage 1A (%d steps) done in %.1fs | final_loss=%.4f",
            variant,
            stage1a_steps,
            time.monotonic() - t_tr0,
            loss_1a_val,
        )

    # --- Stage 1B: Joint Bridge + Coda LoRA (+ Quiet-9 Mixers) + FinalExitAdapter ---
    lin_names = {"diag_scale", "lr_down.weight", "lr_up.weight", "bias"}
    bridge_lin_ids = {
        id(p) for mod in (adapter.bridge_h, adapter.bridge_b12) for n, p in mod.named_parameters() if n in lin_names
    }
    all_draft = adapter.draft_parameters()
    params_slow = [p for p in all_draft if id(p) in bridge_lin_ids]
    params_fast = [p for p in all_draft if id(p) not in bridge_lin_ids]

    opt1b = torch.optim.AdamW(
        [{"params": params_slow, "lr": float(lr_bridge_linear)}, {"params": params_fast, "lr": float(lr_fast)}],
        weight_decay=float(weight_decay),
    )

    shuffled_pools = {k: list(v) for k, v in pools.items()}
    ptrs = {k: 0 for k in shuffled_pools}
    for p in shuffled_pools.values():
        rng.shuffle(p)

    def _draw(bname: str) -> int:
        if ptrs[bname] >= len(shuffled_pools[bname]):
            rng.shuffle(shuffled_pools[bname])
            ptrs[bname] = 0
        out_i = shuffled_pools[bname][ptrs[bname]]
        ptrs[bname] += 1
        return out_i

    total_steps = max(0, int(stage1b_steps))
    warmup_steps = min(14, max(1, total_steps // 10))
    anneal_start = int(0.70 * total_steps)
    log_steps = {1, max(1, total_steps // 4), max(1, total_steps // 2), max(1, (3 * total_steps) // 4), total_steps}

    with adapter.mode_context(mode):
        for step in range(1, total_steps + 1):
            if step <= warmup_steps:
                lr_mult = step / float(warmup_steps)
            else:
                prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt1b.param_groups[0]["lr"] = float(lr_bridge_linear) * lr_mult
            opt1b.param_groups[1]["lr"] = float(lr_fast) * lr_mult

            if step <= anneal_start:
                lam_rep = float(lam_rep_start)
            else:
                p_ann = (step - anneal_start) / float(max(1, total_steps - anneal_start))
                lam_rep = float(lam_rep_end) + (float(lam_rep_start) - float(lam_rep_end)) * 0.5 * (
                    1.0 + math.cos(math.pi * p_ann)
                )

            opt1b.zero_grad(set_to_none=True)
            batch_specs = [(_draw(bname), weight) for bname, weight in batch_template]

            step_kl = 0.0
            step_rep = 0.0
            step_sig = 0.0
            step_a07 = 0.0
            step_top1 = 0.0

            for seq_idx, weight in batch_specs:
                c = train_cache[seq_idx]
                h_p0 = c[hk].to(device, non_blocking=True)
                bs_p0 = c[bk].to(device, non_blocking=True)
                lpos_full = c["logit_pos"]
                rpos_full = c["rep_pos"]
                n_sup = int(lpos_full.numel())

                if n_sup > int(max_logit_tokens):
                    sub = torch.randperm(n_sup)[: int(max_logit_tokens)].sort().values
                else:
                    sub = torch.arange(n_sup)

                lpos = lpos_full[sub].to(device)
                rpos = rpos_full[sub].to(device)
                t_h_final = c["t_h_final_p2_logit"][sub].to(device)
                with torch.no_grad():
                    t_logits = adapter.logit_softcap(adapter.lm_head(t_h_final).float())

                out = adapter.run_coda_from_cached(
                    h_p0,
                    bs_p0,
                    use_bridge=True,
                    use_exit_adapter=True,
                    quiet_coda_swa=quiet_coda,
                    eval_pos=lpos,
                    compute_logits=True,
                )
                loss_kl, kl_st = forward_kl_mixture_loss(out["logits"][0], t_logits, w_t10=0.4, w_t07=0.6)

                loss_rep = loss_kl.new_tensor(0.0)
                loss_sig = loss_kl.new_tensor(0.0)
                if int(rpos.numel()) >= 4:
                    if int(rpos.numel()) > int(max_rep_tokens):
                        r_sub = torch.randperm(int(rpos.numel()))[: int(max_rep_tokens)]
                    else:
                        r_sub = torch.arange(int(rpos.numel()))
                    rp_g = rpos[r_sub]
                    sub_cpu = sub[r_sub]

                    t_17 = c["t_h_L17_p2_rep"][sub_cpu].to(device)
                    t_b12 = c["t_pre_L12_p2_rep"][sub_cpu].to(device)
                    t_20 = c["t_h_L20_p2_rep"][sub_cpu].to(device)
                    t_23 = c["t_h_L23_p2_rep"][sub_cpu].to(device)

                    s_17 = out["h_L17"][0, rp_g]
                    s_b12 = out["pre_L12"][0, rp_g]
                    s_20 = out["h_L20"][0, rp_g]
                    s_23 = out["h_L23"][0, rp_g]

                    loss_rep, loss_sig, _ = theseus2_multi_layer_rep_loss(
                        [s_17, s_20, s_23],
                        [t_17, t_20, t_23],
                        sigreg_shield=sigreg_shield,
                        ucka_weight=1.0,
                        dmnn_weight=float(dmnn_weight),
                        dmnn_k=int(dmnn_k),
                        dmnn_tau=float(dmnn_tau),
                        sigreg_weight=float(sigreg_weight),
                        use_dual_ucka=True,
                    )
                    loss_rep = loss_rep + 0.10 * rep_norm_mse_loss(s_b12, t_b12)

                seq_loss = (loss_kl + lam_rep * loss_rep + loss_sig) * float(weight)
                seq_loss.backward()

                step_kl += float(loss_kl.detach().item()) * float(weight)
                step_rep += float(loss_rep.detach().item()) * float(weight)
                step_sig += float(loss_sig.detach().item()) * float(weight)
                step_a07 += kl_st["alpha_t07"] * float(weight)
                step_top1 += kl_st["top1"] * float(weight)

            torch.nn.utils.clip_grad_norm_(all_draft, 1.0)
            opt1b.step()

            if step in log_steps:
                rec = {
                    "step": step,
                    "wall_s": round(time.monotonic() - t_tr0, 2),
                    "lam_rep": round(lam_rep, 4),
                    "kl_loss": round(step_kl, 4),
                    "rep_loss": round(step_rep, 4),
                    "sigreg_loss": round(step_sig, 5),
                    "train_alpha_T07": round(step_a07, 4),
                    "train_top1": round(step_top1, 4),
                }
                train_log.append(rec)
                logger.info(
                    "[%s step %d/%d] kl=%.4f rep=%.4f sig=%.5f a07=%.4f top1=%.4f (%.1fs)",
                    variant,
                    step,
                    total_steps,
                    step_kl,
                    step_rep,
                    step_sig,
                    step_a07,
                    step_top1,
                    rec["wall_s"],
                )

    return {"wall_s": round(time.monotonic() - t_tr0, 2), "train_log": train_log}


@torch.no_grad()
def evaluate_draft_probes(
    adapter: TheseusDraftAdapter,
    val_cache: Sequence[dict[str, Any]],
    *,
    variant: str,
    use_bridge: bool = True,
    use_exit_adapter: bool = True,
) -> dict[str, Any]:
    """Evaluate functional acceptance (``alpha_T07``, ``top1``, ``forward_kl``) and representation RankMe/UCKA."""
    t0 = time.monotonic()
    device = next(adapter.bridge_h.parameters()).device
    hk = f"{variant}_h_L17_p0"
    bk = f"{variant}_bs_p0"
    quiet_coda = variant == "quiet9_turbo"
    mode = "draft_varB" if quiet_coda else "draft_varA"

    domains = sorted({str(c["domain"]) for c in val_cache})
    acc = {d: {"n": 0, "nll_t": 0.0, "nll_s": 0.0, "fkl": 0.0, "top1": 0.0, "a10": 0.0, "a07": 0.0} for d in domains}
    reps_s: dict[str, dict[str, list[torch.Tensor]]] = {pt: {d: [] for d in domains} for pt in ("L17", "L23")}
    reps_t: dict[str, dict[str, list[torch.Tensor]]] = {pt: {d: [] for d in domains} for pt in ("L17", "L23")}

    with adapter.mode_context(mode):
        for c in val_cache:
            dom = str(c["domain"])
            h_p0 = c[hk].to(device, non_blocking=True)
            bs_p0 = c[bk].to(device, non_blocking=True)
            lpos = c["logit_pos"].to(device)
            rpos = c["rep_pos"].to(device)
            targets = c["targets"].to(device)

            out = adapter.run_coda_from_cached(
                h_p0,
                bs_p0,
                use_bridge=use_bridge,
                use_exit_adapter=use_exit_adapter,
                quiet_coda_swa=quiet_coda,
                eval_pos=lpos,
                compute_logits=True,
            )
            zs = out["logits"][0].float()
            zt = adapter.logit_softcap(adapter.lm_head(c["t_h_final_p2_logit"].to(device)).float())

            lpt = F.log_softmax(zt, dim=-1)
            lps = F.log_softmax(zs, dim=-1)
            pt_10 = lpt.exp()
            ps_10 = lps.exp()
            pt_07 = F.softmax(zt / 0.7, dim=-1)
            ps_07 = F.softmax(zs / 0.7, dim=-1)

            a = acc[dom]
            a["n"] += int(targets.numel())
            a["nll_t"] += float((-lpt.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).sum().item())
            a["nll_s"] += float((-lps.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).sum().item())
            a["fkl"] += float((pt_10 * (lpt - lps)).sum(dim=-1).clamp(min=0.0).sum().item())
            a["top1"] += float((zt.argmax(dim=-1) == zs.argmax(dim=-1)).float().sum().item())
            a["a10"] += float(torch.minimum(pt_10, ps_10).sum(dim=-1).clamp(0.0, 1.0).sum().item())
            a["a07"] += float(torch.minimum(pt_07, ps_07).sum(dim=-1).clamp(0.0, 1.0).sum().item())

            reps_s["L17"][dom].append(out["h_L17"][0, rpos].float().cpu())
            reps_t["L17"][dom].append(c["t_h_L17_p2_rep"].float())
            reps_s["L23"][dom].append(out["h_L23"][0, rpos].float().cpu())
            reps_t["L23"][dom].append(c["t_h_L23_p2_rep"].float())

    summary: dict[str, Any] = {"functional": {}, "rep_alignment": {}, "wall_s": round(time.monotonic() - t0, 2)}
    for dom in domains:
        a = acc[dom]
        n = max(1, a["n"])
        summary["functional"][dom] = {
            "n_tokens": a["n"],
            "teacher_nll": round(a["nll_t"] / n, 5),
            "draft_nll": round(a["nll_s"] / n, 5),
            "forward_kl": round(a["fkl"] / n, 5),
            "top1_agree": round(a["top1"] / n, 5),
            "alpha_T10": round(a["a10"] / n, 5),
            "alpha_T07": round(a["a07"] / n, 5),
        }
    for pt in ("L17", "L23"):
        summary["rep_alignment"][pt] = {}
        for dom in domains:
            x_mat = torch.cat(reps_s[pt][dom], dim=0)
            y_mat = torch.cat(reps_t[pt][dom], dim=0)
            ucka_val = (
                round(1.0 - float(precentered_ucka_loss(x_mat, y_mat, row_normalize=True).item()), 5)
                if x_mat.shape[0] >= 4
                else 1.0
            )
            dmnn_val = (
                round(float(dmnn_loss(x_mat, y_mat, k=16, tau=0.35, center=True).item()), 5)
                if x_mat.shape[0] >= 2
                else 0.0
            )
            summary["rep_alignment"][pt][dom] = {
                "ucka": ucka_val,
                "dmnn_loss": dmnn_val,
                "rankme_student": compute_rankme(x_mat),
                "rankme_teacher": compute_rankme(y_mat),
            }
    return summary


def train_theseus_draft_from_model(
    model: nn.Module,
    tokenizer: Any,
    *,
    train_rows: Sequence[dict[str, Any]],
    output_dir: str | Path,
    val_rows: Sequence[dict[str, Any]] | None = None,
    variant: str = "quiet9_turbo",
    bridge_h_rank: int = 256,
    bridge_h_mlp_rank: int = 256,
    bridge_b12_rank: int = 128,
    bridge_b12_mlp_rank: int = 128,
    coda_lora_r: int = 32,
    coda_lora_alpha: float = 32.0,
    quiet_mixer_rank: int = 96,
    exit_adapter_rank: int = 64,
    stage1a_steps: int = 80,
    stage1b_steps: int = 220,
    onpolicy_max_new_tokens: int = 112,
    ridge_lambdas: Sequence[float] = DEFAULT_RIDGE_LAMBDAS,
    save_dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
) -> dict[str, Any]:
    """Train and export one or both Theseus 2.0 draft checkpoints with frozen-target SHA-256 verification."""
    if variant not in ("quiet9_turbo", "fullswa", "both"):
        raise ValueError(f"Unsupported variant={variant!r}; expected 'quiet9_turbo', 'fullswa', or 'both'.")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all0 = time.monotonic()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    target_hashes = snapshot_frozen_target_hashes(model)

    variants = ("fullswa", "quiet9_turbo") if variant == "both" else (variant,)
    include_fullswa = "fullswa" in variants
    include_quiet9 = "quiet9_turbo" in variants

    probe_adapter = TheseusDraftAdapter(model, attach_coda_lora=False)
    onpol_indices = [i for i, r in enumerate(train_rows) if r.get("needs_onpolicy_gen")]
    onpolicy_map: dict[int, tuple[list[int], int]] = {}
    if onpol_indices:
        eos_id = int(getattr(tokenizer, "eos_token_id", None) or 200006)
        onpol_prompt_ids = [
            [int(t) for t in tokenizer.encode(_extract_row_text(train_rows[i]), add_special_tokens=False)]
            for i in onpol_indices
        ]
        onpol_gens = generate_onpolicy_batched_3pass(
            probe_adapter,
            onpol_prompt_ids,
            max_new_tokens=int(onpolicy_max_new_tokens),
            temperature=0.7,
            eos_token_id=eos_id,
            seed=int(seed),
        )
        for p_ids, g_ids, row_idx in zip(onpol_prompt_ids, onpol_gens, onpol_indices, strict=True):
            es = len(p_ids) if len(g_ids) >= 8 else max(1, len(p_ids) - 16)
            onpolicy_map[row_idx] = (p_ids + g_ids, es)

    train_items = prepare_tokenized_items(train_rows, tokenizer, is_train=True, onpolicy_map=onpolicy_map)
    val_items = prepare_tokenized_items(val_rows, tokenizer, is_train=False) if val_rows else []
    cache_dtype = next(model.parameters()).dtype
    train_cache = harvest_cached_prefix_states(
        probe_adapter,
        train_items,
        include_fullswa=include_fullswa,
        include_quiet9=include_quiet9,
        cache_dtype=cache_dtype,
        label="train",
    )
    val_cache = (
        harvest_cached_prefix_states(
            probe_adapter,
            val_items,
            include_fullswa=include_fullswa,
            include_quiet9=include_quiet9,
            cache_dtype=cache_dtype,
            label="val",
        )
        if val_items
        else []
    )
    del probe_adapter

    active_fused_profile = fused_profile_status()
    logger.info(
        "[Theseus 2.0] Active promoted fused kernels (%d/%d): %s",
        sum(active_fused_profile.values()),
        len(active_fused_profile),
        json.dumps(active_fused_profile),
    )
    summary: dict[str, Any] = {
        "variants": list(variants),
        "n_train": len(train_cache),
        "n_val": len(val_cache),
        "fused_profile_status": active_fused_profile,
        "results": {},
    }

    for vname in variants:
        qpre = QUIET9_PRE_CODA_SWA_LAYERS if vname == "quiet9_turbo" else ()
        qcoda = QUIET9_CODA_SWA_LAYERS if vname == "quiet9_turbo" else ()
        adapter = TheseusDraftAdapter(
            model,
            quiet_pre_coda_layers=qpre,
            quiet_coda_layers=qcoda,
            bridge_h_rank=bridge_h_rank,
            bridge_h_mlp_rank=bridge_h_mlp_rank,
            bridge_b12_rank=bridge_b12_rank,
            bridge_b12_mlp_rank=bridge_b12_mlp_rank,
            coda_lora_r=coda_lora_r,
            coda_lora_alpha=coda_lora_alpha,
            quiet_mixer_rank=quiet_mixer_rank,
            exit_adapter_rank=exit_adapter_rank,
            attach_coda_lora=True,
        )
        ridge_stats = fit_stage0_dume_ridge(
            adapter, train_cache, variant=vname, val_cache=val_cache or None, lambda_grid=ridge_lambdas
        )
        stage1_stats = run_stage1_theseus2_alignment(
            adapter,
            train_cache,
            variant=vname,
            stage1a_steps=stage1a_steps,
            stage1b_steps=stage1b_steps,
            seed=seed,
        )
        val_stats = evaluate_draft_probes(adapter, val_cache, variant=vname) if val_cache else None

        ckpt_name = (
            "theseus2_1p_quiet9_turbo.safetensors" if vname == "quiet9_turbo" else "theseus2_1p_fullswa.safetensors"
        )
        ckpt_path = save_theseus_draft_adapter(adapter, out_dir / ckpt_name, dtype=save_dtype)
        sha_check = verify_frozen_target_hashes(model, target_hashes)
        adapter.detach_lora_from_model()
        summary["results"][vname] = {
            "checkpoint_path": str(ckpt_path),
            "checkpoint_mib": round(ckpt_path.stat().st_size / (1024 * 1024), 3),
            "draft_parameter_count": adapter.draft_parameter_count(),
            "stage0_ridge": ridge_stats,
            "stage1_alignment": stage1_stats,
            "val_probes": val_stats,
            "frozen_target_sha256": sha_check,
        }
        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary["total_wall_s"] = round(time.monotonic() - t_all0, 2)
    (out_dir / "train_theseus_draft_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train Theseus 2.0 lossless 1-pass (+ Quiet-9 SWA) draft checkpoints on Inkling-2-Mini."
    )
    p.add_argument(
        "--model",
        "--model-id",
        "--model_id",
        dest="model",
        required=True,
        help="Local directory or HF model ID for the frozen 3-pass target model.",
    )
    p.add_argument("--revision", default=None, help="Optional HF model revision.")
    p.add_argument(
        "--adapter-path", "--adapter_path", dest="adapter_path", default=None, help="Optional PEFT LoRA adapter."
    )
    p.add_argument(
        "--expert-lora-path",
        "--expert_lora_path",
        dest="expert_lora_path",
        default=None,
        help=(
            "Optional sparse MoE Expert LoRA checkpoint(s) (single path or comma-separated stack, "
            "e.g. iter2c_c1,wave5_1b,wave5_2_mimimo) to fold onto the frozen target."
        ),
    )
    p.add_argument(
        "--expert-lora-merge-mode",
        "--expert_lora_merge_mode",
        dest="expert_lora_merge_mode",
        default="bf16_rtn",
        choices=["bf16_rtn", "bf16_sr", "native_rtn"],
        help="Precision mode when folding --expert-lora-path checkpoints (default: bf16_rtn).",
    )
    p.add_argument(
        "--mimimo-control-plane-path",
        "--mimimo_control_plane_path",
        dest="mimimo_control_plane_path",
        default=None,
        help=(
            "Optional Wave 5.2-MiMiMo pass-untied control-plane checkpoint directory, .safetensors file, "
            "or HF repo ID to attach cleanly onto the frozen target model."
        ),
    )
    p.add_argument(
        "--merge-mode",
        "--merge_mode",
        dest="merge_mode",
        default="m8_fast",
        choices=["rtn", "sr", "m8_fast", "m8_fast_rtn"],
        help="PEFT adapter merge precision mode when --adapter-path is set (default: m8_fast).",
    )
    p.add_argument(
        "--train-jsonl",
        "--train_jsonl",
        dest="train_jsonl",
        required=True,
        help="Zero-contamination alignment train JSONL.",
    )
    p.add_argument(
        "--val-jsonl", "--val_jsonl", dest="val_jsonl", default=None, help="Optional disjoint validation probes JSONL."
    )
    p.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        required=True,
        help="Output directory for safetensors and telemetry.",
    )
    p.add_argument(
        "--variant",
        default="quiet9_turbo",
        choices=["quiet9_turbo", "fullswa", "both"],
        help="Draft variant to train: quiet9_turbo (VarB2), fullswa (VarA2), or both (default: quiet9_turbo).",
    )
    p.add_argument("--bridge-h-rank", type=int, default=256, help="Low-rank dimension for h_L17 DUME bridge.")
    p.add_argument("--bridge-h-mlp-rank", type=int, default=256, help="SwiGLU rank for h_L17 residual branch.")
    p.add_argument("--bridge-b12-rank", type=int, default=128, help="Low-rank dimension for pre_L12 DUME bridge.")
    p.add_argument("--bridge-b12-mlp-rank", type=int, default=128, help="SwiGLU rank for pre_L12 residual branch.")
    p.add_argument("--coda-lora-r", type=int, default=32, help="Draft-only Coda LoRA rank.")
    p.add_argument("--coda-lora-alpha", type=float, default=32.0, help="Draft-only Coda LoRA alpha.")
    p.add_argument(
        "--quiet-mixer-rank", type=int, default=96, help="Tokenwise SwiGLU mixer rank on bypassed L19..L22."
    )
    p.add_argument("--exit-adapter-rank", type=int, default=64, help="Final post-norm residual exit adapter rank.")
    p.add_argument("--stage1a-steps", type=int, default=80, help="Stage 1A bridge-only warmup steps (default: 80).")
    p.add_argument(
        "--stage1b-steps", type=int, default=220, help="Stage 1B joint cached-prefix alignment steps (default: 220)."
    )
    p.add_argument(
        "--onpolicy-max-new-tokens", type=int, default=112, help="Tokens per on-policy 3-pass CoT harvest prompt."
    )
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"], help="Model load & export dtype.")
    p.add_argument("--device", default="cuda", help="Target device ('cuda' or 'cpu').")
    p.add_argument("--fast-decode", default="triton_gather_mm", help="Inkling-2-Mini decode kernel mode.")
    p.add_argument(
        "--allow-tf32",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow TF32 tensor cores (default: False for strict IEEE FP32 matmul parity).",
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    return p.parse_args(argv)


def _load_target_model_and_tokenizer(**kwargs: Any) -> tuple[Any, Any]:
    from scripts.environments.inference.local_hf_generator import load_local_hf_model_and_tokenizer  # noqa: PLC0415

    return load_local_hf_model_and_tokenizer(**kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    if not args.allow_tf32:
        torch.set_float32_matmul_precision("highest")

    model, tokenizer = _load_target_model_and_tokenizer(
        model_id=args.model,
        revision=args.revision,
        adapter_path=args.adapter_path,
        expert_lora_path=args.expert_lora_path,
        expert_lora_merge_mode=args.expert_lora_merge_mode,
        merge_adapter=bool(args.adapter_path),
        merge_mode=args.merge_mode,
        sr_seed=args.seed,
        dtype_name=args.dtype,
        device=args.device,
        fast_decode=args.fast_decode,
        mimimo_control_plane_path=args.mimimo_control_plane_path,
    )
    save_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    train_rows = load_jsonl(args.train_jsonl)
    val_rows = load_jsonl(args.val_jsonl) if args.val_jsonl else None

    summary = train_theseus_draft_from_model(
        model,
        tokenizer,
        train_rows=train_rows,
        val_rows=val_rows,
        output_dir=args.output_dir,
        variant=args.variant,
        bridge_h_rank=args.bridge_h_rank,
        bridge_h_mlp_rank=args.bridge_h_mlp_rank,
        bridge_b12_rank=args.bridge_b12_rank,
        bridge_b12_mlp_rank=args.bridge_b12_mlp_rank,
        coda_lora_r=args.coda_lora_r,
        coda_lora_alpha=args.coda_lora_alpha,
        quiet_mixer_rank=args.quiet_mixer_rank,
        exit_adapter_rank=args.exit_adapter_rank,
        stage1a_steps=args.stage1a_steps,
        stage1b_steps=args.stage1b_steps,
        onpolicy_max_new_tokens=args.onpolicy_max_new_tokens,
        save_dtype=save_dtype,
        seed=args.seed,
    )
    logger.info("Theseus 2.0 training complete in %.2fs -> %s", summary["total_wall_s"], args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
