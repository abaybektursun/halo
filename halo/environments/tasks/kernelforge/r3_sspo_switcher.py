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

"""R3 Rollout Routing Replay, SSPO sequence loss, FastAdapterSwitcher, and orthogonal LoRA fusion."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import statistics
import time
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_TOPK_WEIGHT_NORM_EPS = 1e-20
MAX_BF16_MAG_U32 = 0x7F7F0000
SWITCHER_MERGE_MODES: tuple[str, ...] = ("m8_fast", "faircast_sr", "rtn")
_CONCAT_GATE_CACHE_ATTR = "_halo_concat_gate_cache"
_SHORT_CONV_WLAG_CACHE_ATTR = "_halo_short_conv_w_lag_cache"


class R3RoutingController:
    """Records exact uint8 TopKRouter expert indices during rollout decode and replays them in training.

    During replay, discrete expert selection matches rollout 100%, while continuous gating scores
    (``scores.gather(1, indices)``) remain differentiable so router gradients stay intact.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.mode: str = "off"  # "off" | "record" | "replay"
        self.call_idx: int = 0
        self.cur_bsz: int = 1
        self.recorded_steps: dict[int, list[torch.Tensor]] = {}
        self.replay_masks: dict[int, torch.Tensor] = {}  # call_idx -> [B, T, top_k] uint8
        self.replay_stats: dict[str, float] = {"matched": 0.0, "total": 0.0, "recompute_matched": 0.0}
        self._recompute_stacks: dict[int, list[torch.Tensor]] = {}
        self._expected_replay_calls: int = 0
        self._router_modules: list[nn.Module] = []
        self._router_ids: dict[int, int] = {}
        self._orig_forwards: dict[int, tuple[nn.Module, Any, bool]] = {}
        self._pre_hook: Any = None
        self._installed: bool = False

    def install(self) -> None:
        """Install instance-level TopKRouter hooks and outer forward pre-hook."""
        if self._installed:
            return
        ctrl = self
        router_mods = [mod for mod in self.model.modules() if type(mod).__name__.endswith("TopKRouter")]
        if not router_mods:
            raise RuntimeError("No TopKRouter modules found on model")
        self._router_modules = router_mods
        self._router_ids = {id(mod): idx for idx, mod in enumerate(router_mods)}
        self._orig_forwards = {}

        def _r3_router_forward(router_self: Any, hidden_states: torch.Tensor):
            flat = hidden_states.float().reshape(-1, router_self.hidden_dim)
            logits = F.linear(flat, router_self.weight.float())
            scores = router_self.score_fn(logits)
            computed_indices = torch.topk(
                scores + router_self.e_score_correction_bias,
                router_self.top_k,
                dim=-1,
                sorted=False,
            ).indices

            if ctrl.mode == "off":
                weights = scores.gather(1, computed_indices)
                weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
                return logits, weights * router_self.routed_scaling_factor, computed_indices

            rid = ctrl._router_ids.get(id(router_self), -1)

            # Activation-checkpointing backward recomputation fires in reverse LIFO order after all
            # forward router calls have completed without re-triggering the outer model pre-hook.
            if (
                ctrl.mode == "replay"
                and ctrl._expected_replay_calls > 0
                and ctrl.call_idx >= ctrl._expected_replay_calls
                and rid in ctrl._recompute_stacks
                and ctrl._recompute_stacks[rid]
            ):
                indices = ctrl._recompute_stacks[rid].pop().to(device=flat.device, dtype=torch.long)
                ctrl.replay_stats["recompute_matched"] += 1.0
                weights = scores.gather(1, indices)
                weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
                return logits, weights * router_self.routed_scaling_factor, indices

            cidx = ctrl.call_idx
            ctrl.call_idx += 1

            if ctrl.mode == "record":
                bsz = max(1, ctrl.cur_bsz)
                seq_len = flat.shape[0] // bsz
                idx_3d = computed_indices.detach().view(bsz, seq_len, router_self.top_k).to(torch.uint8).cpu()
                ctrl.recorded_steps.setdefault(cidx, []).append(idx_3d)
                indices = computed_indices
            elif ctrl.mode == "replay" and cidx in ctrl.replay_masks:
                bsz = max(1, ctrl.cur_bsz)
                seq_len = flat.shape[0] // bsz
                rec = ctrl.replay_masks[cidx][:bsz, :seq_len, :].to(device=flat.device, dtype=torch.long)
                rec_flat = rec.reshape(-1, router_self.top_k)
                with torch.no_grad():
                    c_sorted = torch.sort(computed_indices, dim=-1).values
                    r_sorted = torch.sort(rec_flat, dim=-1).values
                    ctrl.replay_stats["matched"] += float((c_sorted == r_sorted).all(dim=-1).sum().item())
                    ctrl.replay_stats["total"] += float(c_sorted.shape[0])
                indices = rec_flat
                if rid >= 0:
                    ctrl._recompute_stacks.setdefault(rid, []).append(rec_flat.detach().to(torch.uint8).cpu())
            else:
                indices = computed_indices

            weights = scores.gather(1, indices)
            weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
            return logits, weights * router_self.routed_scaling_factor, indices

        for mod in self._router_modules:
            had_inst = "forward" in mod.__dict__
            self._orig_forwards[id(mod)] = (mod, mod.__dict__.get("forward"), had_inst)
            mod.__dict__["forward"] = types.MethodType(_r3_router_forward, mod)

        def _reset_call_idx(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any] | None = None) -> None:
            ctrl.call_idx = 0
            ctrl._recompute_stacks.clear()
            inp = None
            if kwargs and "input_ids" in kwargs and torch.is_tensor(kwargs["input_ids"]):
                inp = kwargs["input_ids"]
            elif kwargs and "inputs_embeds" in kwargs and torch.is_tensor(kwargs["inputs_embeds"]):
                inp = kwargs["inputs_embeds"]
            elif args and torch.is_tensor(args[0]):
                inp = args[0]
            if inp is not None and inp.ndim >= 2:
                ctrl.cur_bsz = int(inp.shape[0])

        self._pre_hook = self.model.register_forward_pre_hook(_reset_call_idx, with_kwargs=True)
        self._installed = True

    def uninstall(self) -> None:
        """Restore original TopKRouter forward methods and remove forward pre-hook."""
        if not self._installed:
            return
        for mod, orig_fn, had_inst in self._orig_forwards.values():
            if had_inst:
                mod.__dict__["forward"] = orig_fn
            else:
                mod.__dict__.pop("forward", None)
        self._orig_forwards.clear()
        if self._pre_hook is not None:
            self._pre_hook.remove()
            self._pre_hook = None
        self._installed = False

    def start_record(self) -> None:
        """Begin recording uint8 top-k routing indices across forward calls."""
        self.call_idx = 0
        self.recorded_steps.clear()
        self.mode = "record"

    def stop_record_and_extract(
        self,
        left_pad_lens: list[int] | None = None,
        seq_lens: list[int] | None = None,
    ) -> list[dict[int, torch.Tensor]]:
        """Concatenate recorded steps into per-sample unpadded ``[T_i, top_k]`` uint8 dicts."""
        self.mode = "off"
        if not self.recorded_steps:
            return []
        first_cidx = next(iter(self.recorded_steps))
        full_first = torch.cat(self.recorded_steps[first_cidx], dim=1)
        bsz = int(full_first.shape[0])
        per_sample: list[dict[int, torch.Tensor]] = [{} for _ in range(bsz)]
        for cidx, chunks in self.recorded_steps.items():
            cat = torch.cat(chunks, dim=1)  # [B, total_t, top_k] uint8
            for b in range(bsz):
                lp = int(left_pad_lens[b]) if left_pad_lens is not None else 0
                sl = int(seq_lens[b]) if seq_lens is not None else (int(cat.shape[1]) - lp)
                per_sample[b][cidx] = cat[b, lp : lp + sl, :].contiguous()
        self.recorded_steps.clear()
        return per_sample

    @contextlib.contextmanager
    def replay_batch(self, sample_masks: list[dict[int, torch.Tensor]], max_len: int):
        """Context manager replaying right-padded uint8 masks across forward and GC backward recompute.

        Keep ``loss.backward()`` inside this context when gradient checkpointing is enabled so
        reverse-order activation recomputation pops the exact LIFO per-router forward masks.
        """
        prev_mode = self.mode
        self.replay_masks.clear()
        self._recompute_stacks.clear()
        self._expected_replay_calls = 0
        self.replay_stats = {"matched": 0.0, "total": 0.0, "recompute_matched": 0.0}
        if sample_masks and sample_masks[0]:
            bsz = len(sample_masks)
            cidxs = list(sample_masks[0].keys())
            top_k = int(sample_masks[0][cidxs[0]].shape[-1])
            for cidx in cidxs:
                buf = torch.zeros((bsz, max_len, top_k), dtype=torch.uint8)
                for b, sm in enumerate(sample_masks):
                    t = min(max_len, int(sm[cidx].shape[0]))
                    buf[b, :t, :] = sm[cidx][:t, :]
                self.replay_masks[cidx] = buf
            self._expected_replay_calls = len(self.replay_masks)
            self.mode = "replay"
        else:
            self.mode = "off"
        try:
            yield self
        finally:
            self.mode = prev_mode
            self.replay_masks.clear()
            self._recompute_stacks.clear()
            self._expected_replay_calls = 0


def compute_loo_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Exact unbiased THM-E2 Leave-One-Out (LOO) group-relative advantages."""
    n = len(rewards)
    if n <= 1:
        return [0.0] * n
    total = sum(rewards)
    advs = [r - (total - r) / (n - 1) for r in rewards]
    var = sum(a * a for a in advs) / n
    std = math.sqrt(var)
    if std < eps:
        return [0.0] * n
    return [a / (std + eps) for a in advs]


def compute_pkpo_advantages(rewards: list[float], k: int = 3) -> list[float]:
    """Unbiased Pass@k / Max@k Policy Optimization (PKPO, arXiv:2505.21557) set-level advantages."""
    n = len(rewards)
    if n <= 1:
        return [0.0] * n
    k = max(1, min(k, n))
    order = sorted(range(n), key=lambda i: rewards[i])
    comb_nk = math.comb(n, k)
    e_full = sum(rewards[order[r]] * math.comb(r, k - 1) for r in range(k - 1, n)) / comb_nk
    comb_n1_k1 = math.comb(n - 1, k - 1)
    u = [0.0] * n
    for pos, idx in enumerate(order):
        ri = rewards[idx]
        others = [rewards[order[j]] for j in range(n) if j != pos]
        if k == 1:
            e_with_i = ri
        else:
            e_with_i = 0.0
            for r in range(k - 2, n - 1):
                prob = math.comb(r, k - 2) / comb_n1_k1
                e_with_i += prob * max(ri, others[r])
        u[idx] = e_with_i - e_full
    std = math.sqrt(sum(x * x for x in u) / n)
    if std < 1e-6:
        return [0.0] * n
    return [x / (std + 1e-6) for x in u]


def sspo_sequence_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    mask: torch.Tensor,
    advantages: torch.Tensor,
    *,
    tau_pos: float = 1.0,
    tau_neg: float = 1.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """GSPO sequence-level ratio + SAPO smooth asymmetric soft gate (SSPO) + THM-E3 telemetry."""
    delta = (new_logp.float() - old_logp.float()) * mask.float()
    tok_counts = mask.float().sum(dim=-1).clamp(min=1.0)
    seq_mean_delta = delta.sum(dim=-1) / tok_counts
    seq_sum_delta = delta.sum(dim=-1)

    r_seq = torch.exp(seq_mean_delta.clamp(-4.0, 4.0))
    tau = torch.where(advantages > 0, torch.full_like(r_seq, tau_pos), torch.full_like(r_seq, tau_neg))
    gated = (4.0 / tau) * torch.sigmoid(tau * (r_seq - 1.0))
    loss = -(gated * advantages.float()).mean()

    with torch.no_grad():
        var_ell = (
            float(seq_sum_delta.var(unbiased=False).item())
            if seq_sum_delta.numel() > 1
            else float((seq_sum_delta**2).mean().item())
        )
        mean_abs_tok_dlp = float(delta.abs().sum().item() / tok_counts.sum().item())
        max_abs_tok_dlp = float(delta.abs().max().item())
        mean_r = float(r_seq.mean().item())
    stats: dict[str, Any] = {
        "var_ell": var_ell,
        "thm_e3_pass": bool(var_ell <= 0.3574),
        "mean_abs_tok_dlp": mean_abs_tok_dlp,
        "max_abs_tok_dlp": max_abs_tok_dlp,
        "mean_r_seq": mean_r,
    }
    return loss, stats


class FastAdapterSwitcher:
    """Snapshots exact untouched base weights on CPU and swaps LoRA/Base in-place without Dynamo resets."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._base_snaps: list[tuple[nn.Parameter, torch.Tensor]] = []
        self._merged: bool = False
        self._snapshot_base()

    def _snapshot_base(self) -> None:
        has_merged = any(
            bool(getattr(mod, "merged_adapters", None))
            for mod in self.model.modules()
            if hasattr(mod, "get_base_layer") and callable(mod.get_base_layer)
        )
        if has_merged:
            if hasattr(self.model, "unmerge_adapter"):
                self.model.unmerge_adapter()
            else:
                raise RuntimeError("FastAdapterSwitcher requires unmerged PEFT base weights before snapshotting")
        for mod in self.model.modules():
            if hasattr(mod, "get_base_layer") and callable(mod.get_base_layer) and hasattr(mod, "merge"):
                base = mod.get_base_layer()
                w = getattr(base, "weight", None)
                if isinstance(w, nn.Parameter):
                    self._base_snaps.append((w, w.detach().to(device="cpu", copy=True)))

    @property
    def num_snapped_layers(self) -> int:
        return len(self._base_snaps)

    @torch.no_grad()
    def restore_base_exact(self) -> None:
        """Unmerge if needed and restore bit-exact base weights from CPU snapshot."""
        if self._merged:
            if hasattr(self.model, "unmerge_adapter"):
                self.model.unmerge_adapter()
            self._merged = False
        for p, snap in self._base_snaps:
            p.data.copy_(snap.to(device=p.device, dtype=p.dtype))
        refresh_concat_gate_caches_inplace(self.model)

    @torch.no_grad()
    def activate_base_for_compiled_decode(self) -> None:
        """Run pure Base weights with PEFT LoRA branch bypassed (zero Dynamo recompile)."""
        self.restore_base_exact()
        for mod in self.model.modules():
            if hasattr(mod, "get_base_layer") and hasattr(mod, "merged_adapters"):
                mod.merged_adapters = list(getattr(mod, "active_adapters", []))
        self._merged = True
        refresh_concat_gate_caches_inplace(self.model)

    @torch.no_grad()
    def activate_current_lora_for_compiled_decode(self) -> None:
        """Merge active LoRA bit-cleanly into the exact CPU base snapshot for compiled decode."""
        for mod in self.model.modules():
            if hasattr(mod, "get_base_layer") and hasattr(mod, "merged_adapters"):
                mod.merged_adapters = []
        self._merged = False
        for p, snap in self._base_snaps:
            p.data.copy_(snap.to(device=p.device, dtype=p.dtype))
        if hasattr(self.model, "merge_adapter"):
            self.model.merge_adapter()
        self._merged = True
        refresh_concat_gate_caches_inplace(self.model)

    @torch.no_grad()
    def restore_trainable_lora(self) -> None:
        """Restore exact base weights and unmerged LoRA state ready for backward()."""
        for mod in self.model.modules():
            if hasattr(mod, "get_base_layer") and hasattr(mod, "merged_adapters"):
                mod.merged_adapters = []
        self._merged = False
        for p, snap in self._base_snaps:
            p.data.copy_(snap.to(device=p.device, dtype=p.dtype))
        refresh_concat_gate_caches_inplace(self.model)

    @torch.no_grad()
    def get_lora_state_cpu(self) -> dict[str, torch.Tensor]:
        """Snapshot all trainable LoRA tensors on CPU."""
        return {
            name: p.detach().to(device="cpu", copy=True)
            for name, p in self.model.named_parameters()
            if "lora_" in name
        }

    @torch.no_grad()
    def load_lora_state(self, state_cpu: Mapping[str, torch.Tensor]) -> None:
        """Load a LoRA state dict in-place (preserving compiled graph compatibility)."""
        self.restore_trainable_lora()
        for name, p in self.model.named_parameters():
            if name in state_cpu:
                p.data.copy_(state_cpu[name].to(device=p.device, dtype=p.dtype))


def merge_lora_orthogonal_soup(
    ancestor_state: Mapping[str, torch.Tensor],
    branch_a_state: Mapping[str, torch.Tensor],
    branch_b_state: Mapping[str, torch.Tensor],
    *,
    weight_a: float = 0.5,
    weight_b: float = 1.0,
    rank: int | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Exact reduced-QR + SVD rank-r orthogonal task-vector fusion of two LoRA branches.

    Computes ``W_soup = W_0 + weight_a * (W_a - W_0) + weight_b * (W_b - W_0)`` in the effective
    ``B @ A`` weight space and projects back to rank ``r`` via exact reduced QR + SVD in the
    ``3r``-dimensional subspace, avoiding naive parameter-averaging cross-term shrinkage.
    """
    keys_0 = set(ancestor_state.keys())
    if keys_0 != set(branch_a_state.keys()) or keys_0 != set(branch_b_state.keys()):
        raise ValueError("Ancestor, branch_a, and branch_b LoRA state dicts must have identical keys")

    merged: dict[str, torch.Tensor] = {}
    dot_ab = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    tot_norm_sq = 0.0
    tot_err_sq = 0.0
    n_pairs = 0

    w0_coeff = 1.0 - float(weight_a) - float(weight_b)

    for k_a in sorted(keys_0):
        if ".lora_A." not in k_a:
            continue
        k_b = k_a.replace(".lora_A.", ".lora_B.")
        if k_b not in keys_0:
            raise ValueError(f"Missing matching lora_B key for {k_a}")
        n_pairs += 1

        a0, b0 = ancestor_state[k_a].float(), ancestor_state[k_b].float()
        aa, ba = branch_a_state[k_a].float(), branch_a_state[k_b].float()
        ab, bb = branch_b_state[k_a].float(), branch_b_state[k_b].float()

        r = int(rank) if rank is not None else int(a0.shape[0])
        if a0.shape != aa.shape or a0.shape != ab.shape or b0.shape != ba.shape or b0.shape != bb.shape:
            raise ValueError(f"Shape mismatch for LoRA pair {k_a}")

        # Exact task-vector cosine similarity in effective B @ A space
        dw_a = ba @ aa - b0 @ a0
        dw_b = bb @ ab - b0 @ a0
        dot_ab += float((dw_a * dw_b).sum().item())
        norm_a_sq += float((dw_a * dw_a).sum().item())
        norm_b_sq += float((dw_b * dw_b).sum().item())

        # Stack scaled factors for reduced-QR + SVD projection back to rank r.
        b_cat = torch.cat([float(weight_a) * ba, float(weight_b) * bb, w0_coeff * b0], dim=1)
        a_cat = torch.cat([aa, ab, a0], dim=0)
        q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
        q_a, r_a = torch.linalg.qr(a_cat.T, mode="reduced")
        core = r_b @ r_a.T
        u, s, vh = torch.linalg.svd(core, full_matrices=False)
        tot_norm_sq += float((s * s).sum().item())
        if s.numel() > r:
            tot_err_sq += float((s[r:] * s[r:]).sum().item())

        k_eff = min(r, int(s.numel()))
        sq = s[:k_eff].clamp(min=0.0).sqrt()
        b_new = (q_b @ u[:, :k_eff]) * sq.unsqueeze(0)
        a_new = sq.unsqueeze(1) * (vh[:k_eff, :] @ q_a.T)
        if k_eff < r:
            b_new = F.pad(b_new, (0, r - k_eff))
            a_new = F.pad(a_new, (0, 0, 0, r - k_eff))

        merged[k_a] = a_new.to(dtype=branch_a_state[k_a].dtype).contiguous()
        merged[k_b] = b_new.to(dtype=branch_a_state[k_b].dtype).contiguous()

    # Preserve any non-LoRA keys verbatim if present
    for k in sorted(keys_0):
        if k not in merged:
            merged[k] = branch_a_state[k].clone()

    norm_a = math.sqrt(max(norm_a_sq, 0.0))
    norm_b = math.sqrt(max(norm_b_sq, 0.0))
    cos_ab = dot_ab / (norm_a * norm_b + 1e-12)
    rel_err = math.sqrt(max(tot_err_sq, 0.0) / max(tot_norm_sq, 1e-12))
    metrics = {
        "num_lora_pairs": float(n_pairs),
        "delta_a_frobenius": round(norm_a, 6),
        "delta_b_frobenius": round(norm_b, 6),
        "task_vector_cosine": round(cos_ab, 6),
        "relative_frobenius_truncation_error": round(rel_err, 6),
        "frobenius_fidelity_pct": round(100.0 * (1.0 - rel_err), 4),
    }
    return merged, metrics


@torch.no_grad()
def stochastic_round_fp32_to_bf16(
    x: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Bit-exact IEEE-754 Stochastic Rounding from FP32 to BF16 (Fair Cast).

    Unbiased for finite normal/subnormal values with ``|x| <= max_bf16``; preserves signed zero,
    clamps finite overflow to ``+-max_bf16``, and preserves ``+-inf``/``NaN``.
    """
    x_f32 = x.to(torch.float32).contiguous()
    finite_mask = torch.isfinite(x_f32)

    u32 = x_f32.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = u32 & 0x80000000
    mag = u32 & 0x7FFFFFFF

    r = torch.randint(
        0,
        65536,
        x_f32.shape,
        generator=generator,
        device=x_f32.device,
        dtype=torch.int64,
    )
    rounded_mag = (mag + r) & 0x7FFF0000
    rounded_mag = torch.clamp(rounded_mag, max=MAX_BF16_MAG_U32)

    out_u32 = sign | rounded_mag
    out_i32 = torch.where(
        out_u32 >= 0x80000000,
        out_u32 - 0x100000000,
        out_u32,
    ).to(torch.int32)
    sr_bf16 = out_i32.view(torch.float32).to(torch.bfloat16)
    return torch.where(finite_mask, sr_bf16, x_f32.to(torch.bfloat16))


@torch.no_grad()
def compute_module_lora_delta_fp32(mod: nn.Module) -> torch.Tensor:
    """Compute exact FP32 active LoRA delta ``sum_a scaling[a] * (B_a @ A_a)``."""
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


def discover_peft_lora_entries(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Discover all PEFT LoRA wrapper modules sorted deterministically by module name."""
    entries: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if (
            hasattr(mod, "get_base_layer")
            and callable(mod.get_base_layer)
            and hasattr(mod, "lora_A")
            and hasattr(mod, "lora_B")
            and hasattr(mod, "merged_adapters")
            and hasattr(mod, "active_adapters")
            and len(mod.lora_A) > 0
        ):
            entries.append((name, mod))
    entries.sort(key=lambda t: t[0])
    return entries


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


def refresh_concat_gate_caches_inplace(model: nn.Module) -> int:
    """In-place refresh (or invalidation) of ``_halo_concat_gate_cache`` and ``_halo_short_conv_w_lag_cache``.

    Updates already-allocated packed gate weight buffers in place so captured CUDA Graphs see switched
    policy weights immediately without recompilation or address changes.
    """
    n_refreshed = 0
    with torch.inference_mode(False), torch.no_grad():
        for mod in model.modules():
            cached = getattr(mod, _CONCAT_GATE_CACHE_ATTR, None)
            if cached is not None:
                fg = getattr(mod, "forget_gate_proj", None)
                mg = getattr(mod, "message_gate_proj", None)
                if (
                    isinstance(cached, tuple)
                    and len(cached) == 2
                    and isinstance(fg, nn.Linear)
                    and isinstance(mg, nn.Linear)
                    and torch.is_tensor(cached[1])
                ):
                    fw, mw = fg.weight, mg.weight
                    packed = cached[1]
                    if (
                        packed.ndim == 2
                        and packed.shape[0] == fw.shape[0] + mw.shape[0]
                        and packed.shape[1] == fw.shape[1]
                        and packed.dtype == fw.dtype
                        and packed.device == fw.device
                    ):
                        packed[: fw.shape[0]].copy_(fw.detach())
                        packed[fw.shape[0] :].copy_(mw.detach())
                        new_key = (fw._version, mw._version, fw.data_ptr(), mw.data_ptr(), fw.dtype, fw.device)
                        setattr(mod, _CONCAT_GATE_CACHE_ATTR, (new_key, packed))
                        n_refreshed += 1
                    else:
                        delattr(mod, _CONCAT_GATE_CACHE_ATTR)
                else:
                    delattr(mod, _CONCAT_GATE_CACHE_ATTR)

            wlag_cached = getattr(mod, _SHORT_CONV_WLAG_CACHE_ATTR, None)
            if wlag_cached is not None:
                conv1d = getattr(mod, "conv1d", None)
                weight = getattr(conv1d, "weight", None)
                if (
                    isinstance(wlag_cached, tuple)
                    and len(wlag_cached) == 2
                    and torch.is_tensor(weight)
                    and torch.is_tensor(wlag_cached[1])
                ):
                    w_lag_new = weight.detach().squeeze(1).flip(-1).t().contiguous()
                    w_lag_buf = wlag_cached[1]
                    if (
                        w_lag_buf.shape == w_lag_new.shape
                        and w_lag_buf.dtype == w_lag_new.dtype
                        and w_lag_buf.device == w_lag_new.device
                    ):
                        w_lag_buf.copy_(w_lag_new)
                        new_key = (weight._version, weight.data_ptr(), weight.dtype, weight.device, weight.shape)
                        setattr(mod, _SHORT_CONV_WLAG_CACHE_ATTR, (new_key, w_lag_buf))
                    else:
                        delattr(mod, _SHORT_CONV_WLAG_CACHE_ATTR)
                else:
                    delattr(mod, _SHORT_CONV_WLAG_CACHE_ATTR)
    return n_refreshed


def _normalize_param_key(name: str) -> str:
    return re.sub(r"^(?:base_model\.model\.)+", "", str(name))


def _load_state_dict_from_checkpoint_path(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    """Load tensors on CPU from a safetensors file, sharded safetensors directory, or PyTorch checkpoint."""
    if checkpoint_path.is_file():
        if checkpoint_path.suffix == ".safetensors":
            from safetensors.torch import load_file as safetensors_load_file  # noqa: PLC0415

            return dict(safetensors_load_file(str(checkpoint_path), device="cpu"))
        loaded = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
        if isinstance(loaded, Mapping):
            return {str(k): v for k, v in loaded.items() if torch.is_tensor(v)}
        raise ValueError(f"Unsupported checkpoint payload type in {checkpoint_path}: {type(loaded).__name__}")

    if not checkpoint_path.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")

    index_path = checkpoint_path / "model.safetensors.index.json"
    if index_path.is_file():
        from safetensors.torch import load_file as safetensors_load_file  # noqa: PLC0415

        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map") or {}
        shard_names = sorted(set(weight_map.values()))
        state: dict[str, torch.Tensor] = {}
        for shard in shard_names:
            state.update(safetensors_load_file(str(checkpoint_path / shard), device="cpu"))
        return state

    for candidate in ("model.safetensors", "weights.safetensors"):
        cand_path = checkpoint_path / candidate
        if cand_path.is_file():
            from safetensors.torch import load_file as safetensors_load_file  # noqa: PLC0415

            return dict(safetensors_load_file(str(cand_path), device="cpu"))

    st_files = sorted(p for p in checkpoint_path.glob("*.safetensors") if p.name != "adapter_model.safetensors")
    if st_files:
        from safetensors.torch import load_file as safetensors_load_file  # noqa: PLC0415

        state = {}
        for st_file in st_files:
            state.update(safetensors_load_file(str(st_file), device="cpu"))
        return state

    for candidate in ("pytorch_model.bin", "model.pt"):
        cand_path = checkpoint_path / candidate
        if cand_path.is_file():
            loaded = torch.load(str(cand_path), map_location="cpu", weights_only=True)
            if isinstance(loaded, Mapping):
                return {str(k): v for k, v in loaded.items() if torch.is_tensor(v)}

    raise FileNotFoundError(f"No supported weight files found in checkpoint directory: {checkpoint_path}")


def _load_peft_adapter_from_dir(adapter_dir: Path) -> tuple[dict[str, torch.Tensor], float]:
    """Load PEFT LoRA weights and scaling factor from an adapter directory."""
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rank = float(cfg.get("r", 1))
    alpha = float(cfg.get("lora_alpha", rank))
    scaling = alpha / max(rank, 1.0)

    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.is_file():
        from safetensors.torch import load_file as safetensors_load_file  # noqa: PLC0415

        return dict(safetensors_load_file(str(st_path), device="cpu")), scaling

    bin_path = adapter_dir / "adapter_model.bin"
    if bin_path.is_file():
        loaded = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        if isinstance(loaded, Mapping):
            return {str(k): v for k, v in loaded.items() if torch.is_tensor(v)}, scaling
    raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin in {adapter_dir}")


class UnloadedFastWeightSwitcher:
    """In-place weight switcher for unloaded models with zero extra GPU VRAM and zero CUDA Graph invalidations.

    Supports both:
    - PEFT model initialization (computes exact Base + M8-Fast Fair Cast SR snapshots, calls ``.unload()`` to strip
      all PEFT wrappers while keeping every ``data_ptr()`` invariant).
    - Arbitrary unloaded/merged model policies (``from_model`` + ``register_policy`` / ``register_checkpoint_policy``
      / ``register_lora_policy``) stored in CPU-pinned memory (or optional device memory) and copied in-place via
      ``torch._foreach_copy_`` (same device) or non-blocking pinned H2D copies, followed by in-place
      ``_halo_concat_gate_cache`` refresh.
    """

    MODE_BASE = "base"
    MODE_M8_FAST = "m8_fast"
    _MERGED_ALIASES = frozenset({"m8_fast", "v75_soup_sr", "v80_soup_sr", "adapted", "merged", "faircast_sr"})

    @torch.no_grad()
    def __init__(
        self,
        peft_model: nn.Module,
        *,
        sr_seed: int = 42,
        merge_mode: str = "m8_fast",
        initial_mode: str = "m8_fast",
        verify_bit_exact: bool = False,
        snap_device: torch.device | str | None = "cpu",
        pin_memory: bool = True,
        strict_no_sconv: bool = True,
        _skip_peft_init: bool = False,
    ) -> None:
        self.sr_seed = int(sr_seed)
        self.merge_mode = str(merge_mode)
        self.verify_bit_exact = bool(verify_bit_exact)
        self.strict_no_sconv = bool(strict_no_sconv)
        self.snap_device: torch.device | None = torch.device(snap_device) if snap_device is not None else None
        self.pin_memory: bool = bool(pin_memory)

        self.module_names: list[str] = []
        self.buckets: list[str] = []
        self.orig_dtypes: list[torch.dtype] = []
        self.live_weights: list[nn.Parameter] = []
        self.expected_data_ptrs: list[int] = []
        self._param_index: dict[str, int] = {}
        self._policy_snaps: dict[str, list[torch.Tensor]] = {}
        self._foreach_groups_by_policy: dict[str, list[tuple[list[torch.Tensor], list[torch.Tensor]]]] = {}
        self.current_mode: str = "uninitialized"
        self.switch_history: list[dict[str, Any]] = []
        self.build_stats: dict[str, Any] = {}
        self.model: nn.Module = peft_model

        if _skip_peft_init:
            return

        if merge_mode not in SWITCHER_MERGE_MODES:
            raise ValueError(f"Unsupported merge_mode {merge_mode!r}; expected one of {SWITCHER_MERGE_MODES}")
        if not hasattr(peft_model, "unload") or not callable(peft_model.unload):
            raise TypeError(
                "UnloadedFastWeightSwitcher(peft_model, ...) requires a PEFT-wrapped model providing `.unload()`. "
                "For already-unloaded/merged checkpoints, use UnloadedFastWeightSwitcher.from_model(model, ...)."
            )

        t0 = time.perf_counter()
        raw_entries = discover_peft_lora_entries(peft_model)
        if not raw_entries:
            raise RuntimeError("UnloadedFastWeightSwitcher: No unmerged PEFT LoRA modules found on model!")

        upcast_down_proj = self.merge_mode == "m8_fast"
        base_snaps: list[torch.Tensor] = []
        m8fast_snaps: list[torch.Tensor] = []

        self._bucket_counts: dict[str, int] = {
            "forget_gate_proj": 0,
            "message_gate_proj": 0,
            "message_gate_down": 0,
            "self_attn": 0,
            "sconv": 0,
            "native_fp32_loop_gates": 0,
            "upcast_down_proj_fp32": 0,
            "down_proj_fp32_params": 0,
            "sr_bf16_modules": 0,
            "fp32_modules": 0,
        }

        gen_by_dev: dict[torch.device, torch.Generator] = {}
        total_elems = 0
        changed_elems = 0

        for name, mod in raw_entries:
            if getattr(mod, "merged", False):
                raise RuntimeError(f"PEFT module {name!r} is already merged! Load with merge_adapter=False.")
            bucket = classify_lora_module_name(name)
            self._bucket_counts[bucket] += 1
            if bucket == "sconv" and self.strict_no_sconv:
                raise ValueError(f"Unexpected sconv LoRA module {name!r}; sconv must remain frozen/unadapted.")

            base_layer = mod.get_base_layer()
            base_w = base_layer.weight
            if not isinstance(base_w, nn.Parameter):
                raise RuntimeError(f"Base weight Parameter missing on {name!r}")

            dev = base_w.device
            target_snap_dev = dev if self.snap_device is None else self.snap_device

            for active_adapter in mod.active_adapters:
                if active_adapter in mod.lora_A:
                    if mod.lora_A[active_adapter].weight.dtype != torch.float32:
                        mod.lora_A[active_adapter].to(dtype=torch.float32)
                    if mod.lora_B[active_adapter].weight.dtype != torch.float32:
                        mod.lora_B[active_adapter].to(dtype=torch.float32)

            w_clean_orig = base_w.detach().clone().contiguous()
            orig_dtype = w_clean_orig.dtype
            if bucket in ("forget_gate_proj", "message_gate_proj") and orig_dtype == torch.float32:
                self._bucket_counts["native_fp32_loop_gates"] += 1

            keep_fp32 = orig_dtype == torch.float32 or (
                upcast_down_proj and bucket in ("message_gate_down", "forget_gate_proj", "message_gate_proj")
            )
            target_dtype = torch.float32 if keep_fp32 else orig_dtype

            if keep_fp32:
                self._bucket_counts["fp32_modules"] += 1
                if bucket == "message_gate_down":
                    self._bucket_counts["down_proj_fp32_params"] += int(w_clean_orig.numel())
                    if orig_dtype != torch.float32:
                        self._bucket_counts["upcast_down_proj_fp32"] += 1
                        base_layer.weight = nn.Parameter(
                            w_clean_orig.to(device=dev, dtype=torch.float32).contiguous(),
                            requires_grad=False,
                        )
                        base_w = base_layer.weight
            else:
                self._bucket_counts["sr_bf16_modules"] += 1

            if not base_w.is_contiguous():
                base_layer.weight = nn.Parameter(base_w.detach().contiguous(), requires_grad=False)
                base_w = base_layer.weight

            w_base_snap = self._materialize_snapshot(w_clean_orig, dtype=target_dtype, target_device=target_snap_dev)

            w_clean_f32 = w_clean_orig.to(device=dev, dtype=torch.float32)
            delta_f32 = compute_module_lora_delta_fp32(mod)
            w_sum_f32 = w_clean_f32 + delta_f32
            if not bool(torch.isfinite(w_sum_f32).all().item()):
                raise ValueError(f"Non-finite (NaN/Inf) merged tensor detected on {name!r}")

            if target_dtype == torch.float32:
                w_merged = w_sum_f32.to(dtype=torch.float32)
            elif target_dtype == torch.bfloat16 and self.merge_mode in ("m8_fast", "faircast_sr"):
                gen = gen_by_dev.get(dev)
                if gen is None:
                    gen = torch.Generator(device=dev)
                    gen.manual_seed(self.sr_seed)
                    gen_by_dev[dev] = gen
                w_merged = stochastic_round_fp32_to_bf16(w_sum_f32, generator=gen)
            else:
                w_merged = w_sum_f32.to(dtype=target_dtype)

            w_m8fast_snap = self._materialize_snapshot(w_merged, dtype=target_dtype, target_device=target_snap_dev)

            total_elems += int(w_merged.numel())
            changed_elems += int((w_merged != w_clean_orig.to(device=dev, dtype=target_dtype)).sum().item())

            idx = len(self.live_weights)
            self._param_index[_normalize_param_key(name)] = idx
            self.module_names.append(name)
            self.buckets.append(bucket)
            self.orig_dtypes.append(orig_dtype)
            self.live_weights.append(base_w)
            self.expected_data_ptrs.append(int(base_w.data_ptr()))
            base_snaps.append(w_base_snap)
            m8fast_snaps.append(w_m8fast_snap)

        unloaded_model = peft_model.unload()
        self.model = unloaded_model

        remaining_peft = discover_peft_lora_entries(self.model)
        if remaining_peft:
            raise RuntimeError(
                f"Expected 0 PEFT LoRA modules after unload(), found {len(remaining_peft)} "
                f"(e.g. {remaining_peft[0][0]!r})"
            )
        live_param_ids = {id(p) for p in self.model.parameters()}
        for name, live_w, exp_ptr in zip(self.module_names, self.live_weights, self.expected_data_ptrs, strict=True):
            if id(live_w) not in live_param_ids:
                raise RuntimeError(f"Live weight for {name!r} is no longer attached to unloaded model!")
            if int(live_w.data_ptr()) != exp_ptr:
                raise RuntimeError(f"data_ptr() changed during unload() on {name!r}!")

        self._policy_snaps[self.MODE_BASE] = base_snaps
        self._policy_snaps[self.MODE_M8_FAST] = m8fast_snaps
        self._rebuild_foreach_groups()

        if torch.cuda.is_available() and any(w.is_cuda for w in self.live_weights):
            torch.cuda.synchronize()

        self.build_stats = {
            "merge_mode": self.merge_mode,
            "sr_seed": self.sr_seed,
            "snap_device": str(self.snap_device) if self.snap_device is not None else "live_device",
            "n_adapted_modules": len(self.live_weights),
            "n_foreach_groups": len(self._foreach_groups_by_policy.get(self.MODE_BASE, ())),
            "total_elems": total_elems,
            "changed_elems": changed_elems,
            "changed_frac": round(changed_elems / max(total_elems, 1), 6),
            "snapshot_bytes_total": self.snapshot_nbytes,
            "gpu_snapshot_bytes_total": self.gpu_snapshot_nbytes,
            "snapshot_gib_total": round(self.snapshot_nbytes / (1024**3), 4),
            "native_fp32_loop_gates": self._bucket_counts["native_fp32_loop_gates"],
            "upcast_down_proj_fp32": self._bucket_counts["upcast_down_proj_fp32"],
            "down_proj_fp32_params": self._bucket_counts["down_proj_fp32_params"],
            "down_proj_vram_delta_bytes": self._bucket_counts["down_proj_fp32_params"] * 2,
            "sr_bf16_modules": self._bucket_counts["sr_bf16_modules"],
            "fp32_modules": self._bucket_counts["fp32_modules"],
            "bucket_counts": {
                k: self._bucket_counts[k]
                for k in ("forget_gate_proj", "message_gate_proj", "message_gate_down", "self_attn", "sconv")
            },
            "build_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

        self.switch_to(initial_mode, verify_bit_exact=True, record_history=False)

    @classmethod
    @torch.no_grad()
    def from_model(
        cls,
        model: nn.Module,
        *,
        initial_policy: str = "base",
        param_names: Sequence[str] | None = None,
        snap_device: torch.device | str | None = "cpu",
        pin_memory: bool = True,
        verify_bit_exact: bool = False,
    ) -> UnloadedFastWeightSwitcher:
        """Create an in-place multi-policy switcher for an already-unloaded/merged model."""
        t0 = time.perf_counter()
        inst = cls(
            model,
            snap_device=snap_device,
            pin_memory=pin_memory,
            verify_bit_exact=verify_bit_exact,
            _skip_peft_init=True,
        )
        policy_key = str(initial_policy).strip() or cls.MODE_BASE
        inst._policy_snaps[policy_key] = []
        inst.current_mode = policy_key

        if param_names is not None:
            named_params = dict(model.named_parameters())
            for pname in param_names:
                norm_key = _normalize_param_key(pname)
                param = named_params.get(pname) or named_params.get(norm_key)
                if param is None:
                    raise KeyError(f"Parameter {pname!r} not found on model")
                inst._track_parameter(norm_key, param)
            inst._rebuild_foreach_groups()

        inst.build_stats = {
            "mode": "unloaded_multi_policy",
            "initial_policy": policy_key,
            "snap_device": str(inst.snap_device) if inst.snap_device is not None else "live_device",
            "n_adapted_modules": len(inst.live_weights),
            "snapshot_bytes_total": inst.snapshot_nbytes,
            "gpu_snapshot_bytes_total": inst.gpu_snapshot_nbytes,
            "build_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        return inst

    def _materialize_snapshot(
        self,
        tensor: torch.Tensor,
        *,
        dtype: torch.dtype,
        target_device: torch.device,
    ) -> torch.Tensor:
        snap = tensor.detach().to(device=target_device, dtype=dtype, copy=True).contiguous()
        if (
            self.pin_memory
            and target_device.type == "cpu"
            and torch.cuda.is_available()
            and hasattr(snap, "pin_memory")
        ):
            with contextlib.suppress(RuntimeError):
                snap = snap.pin_memory()
        return snap

    def _track_parameter(self, norm_name: str, param: nn.Parameter) -> int:
        if norm_name in self._param_index:
            return self._param_index[norm_name]
        if not param.is_contiguous():
            param.data = param.data.contiguous()
        idx = len(self.live_weights)
        self._param_index[norm_name] = idx
        self.module_names.append(norm_name)
        self.buckets.append(classify_lora_module_name(norm_name))
        self.orig_dtypes.append(param.dtype)
        self.live_weights.append(param)
        self.expected_data_ptrs.append(int(param.data_ptr()))

        target_snap_dev = param.device if self.snap_device is None else self.snap_device
        # Backfill every already-registered policy with the current untouched parameter tensor.
        for snaps in self._policy_snaps.values():
            snaps.append(self._materialize_snapshot(param.data, dtype=param.dtype, target_device=target_snap_dev))
        return idx

    def _rebuild_foreach_groups(self) -> None:
        self._foreach_groups_by_policy.clear()
        for policy_name, snaps in self._policy_snaps.items():
            groups: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
            group_map: dict[
                tuple[torch.device, torch.dtype, torch.device], tuple[list[torch.Tensor], list[torch.Tensor]]
            ] = {}
            for live_w, snap in zip(self.live_weights, snaps, strict=True):
                key = (live_w.device, live_w.dtype, snap.device)
                grp = group_map.get(key)
                if grp is None:
                    grp = ([], [])
                    group_map[key] = grp
                    groups.append(grp)
                grp[0].append(live_w.data)
                grp[1].append(snap)
            self._foreach_groups_by_policy[policy_name] = groups

    @torch.no_grad()
    def register_policy(
        self,
        policy_name: str,
        state_dict: Mapping[str, torch.Tensor],
        *,
        only_changed: bool = False,
    ) -> dict[str, Any]:
        """Register an arbitrary policy snapshot from a state dict without increasing GPU VRAM."""
        pkey = str(policy_name).strip()
        if not pkey:
            raise ValueError("policy_name must be non-empty")

        named_params = {_normalize_param_key(k): p for k, p in self.model.named_parameters()}
        matched: list[tuple[str, nn.Parameter, torch.Tensor]] = []
        for raw_key, raw_tensor in state_dict.items():
            if not torch.is_tensor(raw_tensor):
                continue
            norm_key = _normalize_param_key(raw_key)
            param = named_params.get(norm_key)
            if param is None:
                continue
            if tuple(raw_tensor.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch registering policy {pkey!r} for {norm_key!r}: "
                    f"got {tuple(raw_tensor.shape)}, expected {tuple(param.shape)}"
                )
            if only_changed:
                cand_cmp = raw_tensor.detach().to(device=param.device, dtype=param.dtype)
                if torch.equal(cand_cmp.view(torch.uint8), param.detach().view(torch.uint8)):
                    continue
            matched.append((norm_key, param, raw_tensor))

        if not matched:
            raise ValueError(f"Policy {pkey!r} matched 0 parameters on model")

        # Ensure every matched parameter is tracked across all existing policies first.
        for norm_key, param, _ in matched:
            self._track_parameter(norm_key, param)

        # Initialize new policy snapshots from current active policy (so unspecified tracked params stay consistent).
        active_snaps = self._policy_snaps.get(self.current_mode)
        if active_snaps is not None and len(active_snaps) == len(self.live_weights):
            new_snaps = [s.clone() for s in active_snaps]
        else:
            new_snaps = [
                self._materialize_snapshot(
                    w.data, dtype=w.dtype, target_device=w.device if self.snap_device is None else self.snap_device
                )
                for w in self.live_weights
            ]

        for norm_key, param, raw_tensor in matched:
            idx = self._param_index[norm_key]
            target_snap_dev = param.device if self.snap_device is None else self.snap_device
            new_snaps[idx] = self._materialize_snapshot(raw_tensor, dtype=param.dtype, target_device=target_snap_dev)

        self._policy_snaps[pkey] = new_snaps
        self._rebuild_foreach_groups()
        return {
            "policy_name": pkey,
            "matched_params": len(matched),
            "tracked_params": len(self.live_weights),
            "snapshot_bytes_total": self.snapshot_nbytes,
            "gpu_snapshot_bytes_total": self.gpu_snapshot_nbytes,
        }

    @torch.no_grad()
    def register_checkpoint_policy(
        self,
        policy_name: str,
        checkpoint_path: str | Path,
        *,
        only_changed: bool = True,
    ) -> dict[str, Any]:
        """Load a merged BF16/FP32 checkpoint from disk into CPU-pinned snapshots for fast in-place switching."""
        state = _load_state_dict_from_checkpoint_path(Path(checkpoint_path))
        return self.register_policy(policy_name, state, only_changed=only_changed)

    @torch.no_grad()
    def register_lora_policy(
        self,
        policy_name: str,
        adapter_dir_or_state: str | Path | Mapping[str, torch.Tensor],
        *,
        base_policy: str | None = None,
        merge_mode: str = "m8_fast",
        sr_seed: int = 42,
        scaling: float | None = None,
    ) -> dict[str, Any]:
        """Fold a LoRA adapter onto ``base_policy`` weights into CPU-pinned snapshots (no PEFT wrappers needed)."""
        if merge_mode not in SWITCHER_MERGE_MODES:
            raise ValueError(f"Unsupported merge_mode {merge_mode!r}; expected one of {SWITCHER_MERGE_MODES}")

        if isinstance(adapter_dir_or_state, (str, Path)):
            lora_state, dir_scaling = _load_peft_adapter_from_dir(Path(adapter_dir_or_state))
            eff_scaling = dir_scaling if scaling is None else float(scaling)
        else:
            lora_state = dict(adapter_dir_or_state)
            eff_scaling = 1.0 if scaling is None else float(scaling)

        named_params = {_normalize_param_key(k): p for k, p in self.model.named_parameters()}
        base_key = base_policy if base_policy is not None else self.current_mode
        base_snaps = self._policy_snaps.get(base_key)

        merged_state: dict[str, torch.Tensor] = {}
        gen_cpu = torch.Generator(device="cpu").manual_seed(int(sr_seed))

        for k_a in sorted(k for k in lora_state if ".lora_A." in k):
            k_b = k_a.replace(".lora_A.", ".lora_B.")
            if k_b not in lora_state:
                continue
            mod_path = _normalize_param_key(k_a.split(".lora_A.")[0])
            weight_key = f"{mod_path}.weight"
            param = named_params.get(weight_key)
            if param is None:
                continue

            if base_snaps is not None and weight_key in self._param_index:
                w_base_f32 = base_snaps[self._param_index[weight_key]].detach().to(device="cpu", dtype=torch.float32)
            else:
                w_base_f32 = param.detach().to(device="cpu", dtype=torch.float32)

            wa = lora_state[k_a].detach().to(device="cpu", dtype=torch.float32)
            wb = lora_state[k_b].detach().to(device="cpu", dtype=torch.float32)
            w_sum_f32 = w_base_f32 + (wb @ wa) * eff_scaling
            if not bool(torch.isfinite(w_sum_f32).all().item()):
                raise ValueError(f"Non-finite merged weight detected for {weight_key!r}")

            if param.dtype == torch.bfloat16 and merge_mode in ("m8_fast", "faircast_sr"):
                w_out = stochastic_round_fp32_to_bf16(w_sum_f32, generator=gen_cpu)
            else:
                w_out = w_sum_f32.to(dtype=param.dtype)
            merged_state[weight_key] = w_out

        return self.register_policy(policy_name, merged_state, only_changed=False)

    @property
    def policy_names(self) -> tuple[str, ...]:
        return tuple(self._policy_snaps.keys())

    @property
    def base_snaps(self) -> list[torch.Tensor]:
        return self._policy_snaps.get(self.MODE_BASE, [])

    @property
    def m8fast_snaps(self) -> list[torch.Tensor]:
        return self._policy_snaps.get(self.MODE_M8_FAST, [])

    @property
    def n_adapted_modules(self) -> int:
        return len(self.live_weights)

    @property
    def snapshot_nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for snaps in self._policy_snaps.values() for t in snaps)

    @property
    def gpu_snapshot_nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for snaps in self._policy_snaps.values() for t in snaps if t.is_cuda)

    def _resolve_policy_name(self, mode: str) -> str:
        raw = str(mode).strip()
        if raw in self._policy_snaps:
            return raw
        lowered = raw.lower()
        if lowered in self._policy_snaps:
            return lowered
        if lowered == self.MODE_BASE and self.MODE_BASE in self._policy_snaps:
            return self.MODE_BASE
        if lowered in self._MERGED_ALIASES and self.MODE_M8_FAST in self._policy_snaps:
            return self.MODE_M8_FAST
        raise ValueError(f"Unknown switch policy {mode!r}; registered policies: {sorted(self._policy_snaps.keys())}.")

    def verify_pointers_invariant(self) -> bool:
        """Pure-Python O(N) check (<0.01 ms, zero CUDA sync) that every live weight kept its exact ``data_ptr()``."""
        for live_w, exp_ptr in zip(self.live_weights, self.expected_data_ptrs, strict=True):
            if int(live_w.data_ptr()) != exp_ptr:
                return False
        return True

    @torch.no_grad()
    def verify_current_weights_bit_exact(self) -> bool:
        """Raw ``uint8`` bit-exact verification against the active policy snapshot."""
        target_snaps = self._policy_snaps.get(self.current_mode)
        if target_snaps is None:
            return False
        for live_w, snap in zip(self.live_weights, target_snaps, strict=True):
            live_u8 = live_w.detach().view(torch.uint8)
            snap_u8 = snap.view(torch.uint8)
            if live_u8.device != snap_u8.device:
                snap_u8 = snap_u8.to(device=live_u8.device)
            if not torch.equal(live_u8, snap_u8):
                return False
        return True

    @torch.no_grad()
    def switch_to(
        self,
        target_mode: str,
        *,
        verify_bit_exact: bool | None = None,
        record_history: bool = True,
        sync_for_timing: bool = False,
        refresh_gate_caches: bool = True,
    ) -> dict[str, Any]:
        """Swap all tracked weights in-place via ``torch._foreach_copy_`` / pinned H2D and refresh gate caches.

        Preserves every live weight's exact ``data_ptr()`` so zero CUDA Graphs are invalidated.
        """
        norm_mode = self._resolve_policy_name(target_mode)
        do_verify = self.verify_bit_exact if verify_bit_exact is None else bool(verify_bit_exact)

        from_mode = self.current_mode
        if from_mode == norm_mode:
            return {
                "from_mode": from_mode,
                "to_mode": norm_mode,
                "merge_mode": self.merge_mode,
                "wall_ms": 0.0,
                "noop": True,
                "pointers_invariant": self.verify_pointers_invariant(),
                "bit_exact_verified": True if not do_verify else self.verify_current_weights_bit_exact(),
                "gate_caches_refreshed": 0,
            }

        is_cuda = any(w.is_cuda for w in self.live_weights)
        if sync_for_timing and is_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        for live_grp, src_grp in self._foreach_groups_by_policy.get(norm_mode, ()):
            if not live_grp:
                continue
            if live_grp[0].device == src_grp[0].device:
                torch._foreach_copy_(live_grp, src_grp)
            else:
                for dst_t, src_t in zip(live_grp, src_grp, strict=True):
                    dst_t.copy_(src_t, non_blocking=is_cuda)

        gate_caches_refreshed = refresh_concat_gate_caches_inplace(self.model) if refresh_gate_caches else 0

        ptrs_ok = self.verify_pointers_invariant()
        if not ptrs_ok:
            raise AssertionError("UnloadedFastWeightSwitcher: live weight data_ptr() changed during swap!")

        self.current_mode = norm_mode

        bit_ok = True
        if do_verify:
            bit_ok = self.verify_current_weights_bit_exact()
            if not bit_ok:
                raise AssertionError(
                    f"UnloadedFastWeightSwitcher: bit-exact uint8 verification failed for policy={norm_mode!r}!"
                )

        if sync_for_timing and is_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        rec = {
            "from_mode": from_mode,
            "to_mode": norm_mode,
            "merge_mode": self.merge_mode,
            "wall_ms": wall_ms,
            "noop": False,
            "pointers_invariant": ptrs_ok,
            "bit_exact_verified": bit_ok,
            "gate_caches_refreshed": gate_caches_refreshed,
        }
        if record_history:
            self.switch_history.append(rec)
        return rec

    def switch_to_base(
        self,
        *,
        verify_bit_exact: bool | None = None,
        record_history: bool = True,
        sync_for_timing: bool = False,
    ) -> dict[str, Any]:
        return self.switch_to(
            self.MODE_BASE,
            verify_bit_exact=verify_bit_exact,
            record_history=record_history,
            sync_for_timing=sync_for_timing,
        )

    def switch_to_m8fast(
        self,
        *,
        verify_bit_exact: bool | None = None,
        record_history: bool = True,
        sync_for_timing: bool = False,
    ) -> dict[str, Any]:
        return self.switch_to(
            self.MODE_M8_FAST,
            verify_bit_exact=verify_bit_exact,
            record_history=record_history,
            sync_for_timing=sync_for_timing,
        )

    def summary(self) -> dict[str, Any]:
        times = [float(r["wall_ms"]) for r in self.switch_history if not r.get("noop")]
        return {
            "merge_mode": self.merge_mode,
            "current_mode": self.current_mode,
            "policies": list(self.policy_names),
            "n_adapted_modules": self.n_adapted_modules,
            "n_switches": len(times),
            "total_switch_ms": round(sum(times), 3),
            "mean_switch_ms": round(statistics.mean(times), 3) if times else 0.0,
            "median_switch_ms": round(statistics.median(times), 3) if times else 0.0,
            "max_switch_ms": round(max(times), 3) if times else 0.0,
            "gpu_snapshot_bytes_total": self.gpu_snapshot_nbytes,
            "all_pointers_invariant": all(bool(r.get("pointers_invariant")) for r in self.switch_history),
            "all_bit_exact_verified": all(bool(r.get("bit_exact_verified")) for r in self.switch_history),
            "build_stats": self.build_stats,
        }
