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

"""CPU unit tests for R3RoutingController, SSPO/LOO/PKPO, FastAdapterSwitcher, and orthogonal LoRA soup."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from halo.environments.tasks.kernelforge.r3_sspo_switcher import (
    FastAdapterSwitcher,
    R3RoutingController,
    compute_loo_advantages,
    compute_pkpo_advantages,
    merge_lora_orthogonal_soup,
    sspo_sequence_loss,
)


class _DummyTopKRouter(nn.Module):
    def __init__(self, hidden_dim: int = 16, num_experts: int = 8, top_k: int = 2) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.top_k = top_k
        self.routed_scaling_factor = 2.0
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_dim) * 0.1)
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts))

    def score_fn(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(logits)

    def forward(self, hidden_states: torch.Tensor):
        flat = hidden_states.float().reshape(-1, self.hidden_dim)
        logits = nn.functional.linear(flat, self.weight.float())
        scores = self.score_fn(logits)
        indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, indices


class _DummyMoEModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(32, 16)
        self.router_a = _DummyTopKRouter(16, 8, 2)
        self.router_b = _DummyTopKRouter(16, 8, 2)

    def forward(self, input_ids: torch.Tensor, noise: float = 0.0):
        h = self.embed(input_ids)
        if noise != 0.0:
            h = h + noise * torch.randn_like(h)
        _, wa, ia = self.router_a(h)
        _, wb, ib = self.router_b(h)
        return (wa.sum() + wb.sum()), (ia, ib)


class _FakePeftLinear(nn.Module):
    def __init__(self, in_dim: int = 8, out_dim: int = 6, r: int = 2) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_dim, out_dim, bias=False)
        self.lora_A = nn.Parameter(torch.randn(r, in_dim) * 0.2)
        self.lora_B = nn.Parameter(torch.randn(out_dim, r) * 0.2)
        self.active_adapters = ["default"]
        self.merged_adapters: list[str] = []

    def get_base_layer(self) -> nn.Linear:
        return self.base_layer

    def merge(self) -> None:
        if "default" not in self.merged_adapters:
            with torch.no_grad():
                self.base_layer.weight.add_(self.lora_B @ self.lora_A)
            self.merged_adapters.append("default")

    def unmerge(self) -> None:
        if "default" in self.merged_adapters:
            with torch.no_grad():
                self.base_layer.weight.sub_(self.lora_B @ self.lora_A)
            self.merged_adapters.remove("default")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if not self.merged_adapters:
            out = out + (x @ self.lora_A.T) @ self.lora_B.T
        return out


class _FakePeftModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = _FakePeftLinear(8, 6, r=2)

    def merge_adapter(self) -> None:
        self.proj.merge()

    def unmerge_adapter(self) -> None:
        self.proj.unmerge()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def test_r3_routing_controller_record_replay_and_grad() -> None:
    torch.manual_seed(0)
    model = _DummyMoEModel()
    ctrl = R3RoutingController(model)
    ctrl.install()
    try:
        ids = torch.randint(0, 32, (2, 5))
        ctrl.start_record()
        with torch.no_grad():
            _, (rec_ia, rec_ib) = model(ids)
        per_sample = ctrl.stop_record_and_extract(left_pad_lens=[0, 0], seq_lens=[5, 5])
        assert len(per_sample) == 2
        assert set(per_sample[0].keys()) == {0, 1}
        assert per_sample[0][0].dtype == torch.uint8
        assert per_sample[0][0].shape == (5, 2)

        # Replay under strong perturbation: discrete indices MUST match recorded rollout 100%,
        # while continuous weights stay differentiable into router weights!
        with ctrl.replay_batch(per_sample, max_len=5):
            loss, (rep_ia, rep_ib) = model(ids, noise=2.5)
            loss.backward()
        assert torch.equal(rep_ia, rec_ia)
        assert torch.equal(rep_ib, rec_ib)
        assert model.router_a.weight.grad is not None and torch.isfinite(model.router_a.weight.grad).all()
        assert model.router_b.weight.grad is not None and torch.isfinite(model.router_b.weight.grad).all()
    finally:
        ctrl.uninstall()


def test_loo_pkpo_and_sspo_sequence_loss() -> None:
    rewards = [0.0, 1.0, 1.5, 2.0]
    loo = compute_loo_advantages(rewards)
    assert abs(sum(loo)) < 1e-6
    assert loo[0] < loo[1] < loo[2] < loo[3]

    pkpo = compute_pkpo_advantages(rewards, k=2)
    assert len(pkpo) == 4
    assert pkpo[3] > pkpo[0]

    old_lp = torch.tensor([[-1.0, -0.5, -0.2], [-0.8, -0.6, -0.4]])
    new_lp = old_lp.clone().requires_grad_(True)
    mask = torch.ones_like(old_lp)
    adv = torch.tensor([1.0, -1.0])
    loss, stats = sspo_sequence_loss(new_lp, old_lp, mask, adv)
    assert stats["var_ell"] == pytest.approx(0.0, abs=1e-8)
    assert stats["thm_e3_pass"] is True
    assert stats["mean_r_seq"] == pytest.approx(1.0, abs=1e-6)
    loss.backward()
    assert new_lp.grad is not None and torch.isfinite(new_lp.grad).all()


def test_fast_adapter_switcher_bit_exact_roundtrip() -> None:
    torch.manual_seed(42)
    model = _FakePeftModel()
    x = torch.randn(3, 8)
    w_base_orig = model.proj.base_layer.weight.detach().clone()
    y_base_ref = x @ w_base_orig.T
    y_lora_ref = model(x).detach()

    switcher = FastAdapterSwitcher(model)
    assert switcher.num_snapped_layers == 1

    # Switch to compiled Base -> bit-exact match to untouched base weights!
    switcher.activate_base_for_compiled_decode()
    assert model.proj.merged_adapters == ["default"]
    assert torch.max(torch.abs(model(x) - y_base_ref)).item() == 0.0

    # Switch to compiled LoRA -> exact match to unmerged LoRA!
    switcher.activate_current_lora_for_compiled_decode()
    assert model.proj.merged_adapters == ["default"]
    assert torch.max(torch.abs(model(x) - y_lora_ref)).item() < 1e-6

    # Repeated toggles preserve bit-exact base weights!
    for _ in range(5):
        switcher.activate_base_for_compiled_decode()
        assert torch.equal(model.proj.base_layer.weight, w_base_orig)
        switcher.activate_current_lora_for_compiled_decode()

    switcher.restore_trainable_lora()
    assert model.proj.merged_adapters == []
    assert torch.equal(model.proj.base_layer.weight, w_base_orig)


def test_merge_lora_orthogonal_soup_exact_fidelity() -> None:
    torch.manual_seed(7)
    out_dim, in_dim, r = 48, 32, 8
    a0 = torch.randn(r, in_dim) * 0.1
    b0 = torch.randn(out_dim, r) * 0.1

    # Construct two low-rank task vectors on top of ancestor (total rank <= r when using rank-4 deltas!)
    da_a = torch.randn(4, in_dim) * 0.05
    da_b = torch.randn(out_dim, 4) * 0.05
    db_a = torch.randn(4, in_dim) * 0.05
    db_b = torch.randn(out_dim, 4) * 0.05

    # Exact rank-r factorizations of branch A and branch B
    def _factor(mat: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
        u, s, vh = torch.linalg.svd(mat, full_matrices=False)
        sq = s[:rank].sqrt()
        return (sq.unsqueeze(1) * vh[:rank, :]), (u[:, :rank] * sq.unsqueeze(0))

    w0 = b0 @ a0
    wa = w0 + da_b @ da_a
    wb = w0 + db_b @ db_a
    aa, ba = _factor(wa, r)
    ab, bb = _factor(wb, r)

    anc = {"layer.lora_A.weight": a0, "layer.lora_B.weight": b0}
    bra = {"layer.lora_A.weight": aa, "layer.lora_B.weight": ba}
    brb = {"layer.lora_A.weight": ab, "layer.lora_B.weight": bb}

    merged, metrics = merge_lora_orthogonal_soup(anc, bra, brb, weight_a=0.5, weight_b=1.0, rank=r)
    wa_r = ba @ aa
    wb_r = bb @ ab
    w_target = w0 + 0.5 * (wa_r - w0) + 1.0 * (wb_r - w0)
    w_got = merged["layer.lora_B.weight"] @ merged["layer.lora_A.weight"]

    # Best rank-r approximation error matches reported truncation error!
    _, s_t, _ = torch.linalg.svd(w_target, full_matrices=False)
    expected_err = math.sqrt(float((s_t[r:] ** 2).sum() / (s_t**2).sum()))
    actual_err = float(torch.linalg.norm(w_got - w_target) / torch.linalg.norm(w_target))
    assert actual_err == pytest.approx(expected_err, abs=1e-4)
    assert metrics["relative_frobenius_truncation_error"] == pytest.approx(expected_err, abs=1e-4)
    assert metrics["num_lora_pairs"] == 1.0


def test_r3_routing_controller_gradient_checkpointing_looped_core() -> None:
    from torch.utils.checkpoint import checkpoint  # noqa: PLC0415

    class _LoopedMoEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 16)
            self.router_a = _DummyTopKRouter(16, 8, 2)
            self.router_b = _DummyTopKRouter(16, 8, 2)

        def _loop_block(self, h: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
            _, wa, _ = self.router_a(h + shift)
            _, wb, _ = self.router_b(h - shift)
            return h + 0.05 * (wa.sum() + wb.sum())

        def forward(self, input_ids: torch.Tensor, shifts: list[torch.Tensor], use_gc: bool = False) -> torch.Tensor:
            h = self.embed(input_ids)
            for s in shifts:
                h = checkpoint(self._loop_block, h, s, use_reentrant=False) if use_gc else self._loop_block(h, s)
            return h.sum()

    torch.manual_seed(11)
    model = _LoopedMoEModel()
    ids = torch.randint(0, 32, (2, 4))
    rec_shifts = [torch.zeros(2, 4, 16), torch.ones(2, 4, 16) * 0.5]
    rep_shifts = [torch.randn(2, 4, 16) * 2.0, torch.randn(2, 4, 16) * 2.0]

    ctrl = R3RoutingController(model)
    ctrl.install()
    try:
        ctrl.start_record()
        with torch.no_grad():
            model(ids, rec_shifts, use_gc=False)
        per_sample = ctrl.stop_record_and_extract(left_pad_lens=[0, 0], seq_lens=[4, 4])
        assert set(per_sample[0].keys()) == {0, 1, 2, 3}

        # Reference gradients without gradient checkpointing
        model.zero_grad(set_to_none=True)
        with ctrl.replay_batch(per_sample, max_len=4):
            loss_ref = model(ids, rep_shifts, use_gc=False)
            loss_ref.backward()
        grad_a_ref = model.router_a.weight.grad.detach().clone()
        grad_b_ref = model.router_b.weight.grad.detach().clone()

        # Gradients WITH gradient checkpointing (use_reentrant=False) MUST match bit-closely!
        model.zero_grad(set_to_none=True)
        with ctrl.replay_batch(per_sample, max_len=4):
            loss_gc = model(ids, rep_shifts, use_gc=True)
            loss_gc.backward()
            recompute_hits = ctrl.replay_stats["recompute_matched"]
        assert recompute_hits == 4.0
        assert torch.allclose(model.router_a.weight.grad, grad_a_ref, atol=1e-6)
        assert torch.allclose(model.router_b.weight.grad, grad_b_ref, atol=1e-6)
    finally:
        ctrl.uninstall()


def test_fast_adapter_switcher_unmerges_premerged_model() -> None:
    torch.manual_seed(5)
    model = _FakePeftModel()
    w_base_orig = model.proj.base_layer.weight.detach().clone()
    model.merge_adapter()
    assert not torch.equal(model.proj.base_layer.weight, w_base_orig)

    switcher = FastAdapterSwitcher(model)
    assert switcher.num_snapped_layers == 1
    switcher.activate_base_for_compiled_decode()
    assert torch.allclose(model.proj.base_layer.weight, w_base_orig, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
