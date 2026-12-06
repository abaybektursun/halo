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
import math
import types
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_TOPK_WEIGHT_NORM_EPS = 1e-20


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

    @torch.no_grad()
    def activate_base_for_compiled_decode(self) -> None:
        """Run pure Base weights with PEFT LoRA branch bypassed (zero Dynamo recompile)."""
        self.restore_base_exact()
        for mod in self.model.modules():
            if hasattr(mod, "get_base_layer") and hasattr(mod, "merged_adapters"):
                mod.merged_adapters = list(getattr(mod, "active_adapters", []))
        self._merged = True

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

    @torch.no_grad()
    def restore_trainable_lora(self) -> None:
        """Restore exact base weights and unmerged LoRA state ready for backward()."""
        for mod in self.model.modules():
            if hasattr(mod, "get_base_layer") and hasattr(mod, "merged_adapters"):
                mod.merged_adapters = []
        self._merged = False
        for p, snap in self._base_snaps:
            p.data.copy_(snap.to(device=p.device, dtype=p.dtype))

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
