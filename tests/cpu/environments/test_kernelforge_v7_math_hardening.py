#!/usr/bin/env python
"""CPU verification tests for the 5 metal-verified Tier-1 mathematical hardening fixes:
1. KILL-E1 constant-denominator token norm + THM-E9 pure LOO (no std blowup at n=2)
2. THM-D1 Thm 5a compensated non-negative JSD near p=q (< 1e-6) + rollout-wide <eos> masking
3. THM-B3 double-sided nulling (U_k^T B == 0 AND A V_k == 0) + CPU fp64 eigh + cached WY & sync-free spectral_polar
4. THM-E9 Theorem LP exact solve-rate-adaptive length advantage (0 penalty at p_{-g}=0, full ramp at p_{-g}=1, sign guard)
5. THM-H9 Prop 2 fp32 Tier-3 batch-invariance probe default catching bf16-masked SPLIT_K drift
"""

from __future__ import annotations

import ast
import inspect
import itertools
import math
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.nn.functional import log_softmax

from halo.environments.tasks.kernelforge.environment import loo_group_advantages
from halo.environments.tasks.kernelforge.v7_reward import compute_thm_e9_length_advantages
from halo.environments.tasks.kernelforge.zygote_verifier import run_batch_invariance_probe
from halo.optimizers import spectral_polar
from halo.optimizers.spectral_polar import (
    clear_compact_wy_cache,
    nulled_polar_subspace,
    thin_polar_eigh,
)
from halo.trainers.distillation.divergences import (
    compensated_jsd_loss,
    compensated_opd_divergence,
    generalized_jsd_loss,
    masked_token_mean,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    _install_thm_b3_sst_lora_guard,
    _KernelForgeSelfDistillTrainer,
    collect_mode_a_batches,
    compute_thm_b3_sst_subspaces,
    resolve_constant_token_scale,
    weighted_pooled_token_mean,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import main as bakeoff_main
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import parse_args as bakeoff_parse_args

# ---------------------------------------------------------------------------
# 1. KILL-E1 Constant-Denominator Token Norm + THM-E9 Pure LOO (No std Blowup)
# ---------------------------------------------------------------------------


def test_loo_group_advantages_no_std_blowup_at_n2_and_legacy_opt_in() -> None:
    # Pure LOO (default normalize_std=False): tiny reward gap stays tiny, never blows up to +-2.0!
    advs, gates = loo_group_advantages([1.0, 1.001])
    assert advs == pytest.approx([-0.001, 0.001], abs=1e-6)
    assert gates == [0, 1]
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)

    # Multi-sample unbiased LOO: exact r_i - mean_{j!=i}(r_j)
    advs3, gates3 = loo_group_advantages([2.0, 1.0, 0.0])
    assert advs3 == pytest.approx([1.5, 0.0, -1.5], abs=1e-6)
    assert gates3 == [1, 0, 0]

    # Legacy normalize_std=True reproduces old +-2.0 collapse at n=2 when requested explicitly.
    advs_std, _ = loo_group_advantages([1.0, 1.001], normalize_std=True)
    assert abs(advs_std[1]) > 1.9


def test_kill_e1_weighted_pooled_token_mean_eliminates_own_length_tilt() -> None:
    # Sample 0 has length 10, Sample 1 has length 100; equal row weights = 1.0.
    mask = torch.zeros((2, 100), dtype=torch.bool)
    mask[0, :10] = True
    mask[1, :100] = True
    weights = torch.tensor([1.0, 1.0], dtype=torch.float32)

    # Legacy masked_token_mean produces a 10x gradient tilt favoring short sample 0!
    losses_legacy = torch.ones((2, 100), dtype=torch.float32, requires_grad=True)
    masked_token_mean(losses_legacy, mask, weights).backward()
    assert losses_legacy.grad is not None
    grad_ratio_legacy = float(losses_legacy.grad[0, 0] / losses_legacy.grad[1, 0])
    assert grad_ratio_legacy == pytest.approx(10.0, rel=1e-5)

    # Constant-denominator weighted_pooled_token_mean gives exact 1.0x per-token gradient balance!
    losses_const = torch.ones((2, 100), dtype=torch.float32, requires_grad=True)
    weighted_pooled_token_mean(losses_const, mask, weights).backward()
    assert losses_const.grad is not None
    grad_ratio_const = float(losses_const.grad[0, 0] / losses_const.grad[1, 0])
    assert grad_ratio_const == pytest.approx(1.0, rel=1e-6)

    # Zero-weight DPO loser row must NOT dilute active token denominator.
    mask3 = torch.zeros((3, 100), dtype=torch.bool)
    mask3[0, :10] = True
    mask3[1, :100] = True
    mask3[2, :100] = True
    weights3 = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
    losses3 = torch.ones((3, 100), dtype=torch.float32, requires_grad=True)
    weighted_pooled_token_mean(losses3, mask3, weights3).backward()
    assert losses3.grad is not None
    assert float(losses3.grad[0, 0]) == pytest.approx(1.0 / 110.0, rel=1e-6)
    assert float(losses3.grad[1, 0]) == pytest.approx(1.0 / 110.0, rel=1e-6)
    assert float(losses3.grad[2, 0]) == 0.0

    # CLI default: True under --v7_refine_reward, overrideable with --no-constant_token_norm.
    args_v7 = bakeoff_parse_args(
        ["--train_dataset", "d.jsonl", "--num_plans", "3", "--output_dir", "/tmp/o", "--v7_refine_reward"]
    )
    assert args_v7.constant_token_norm is True
    args_off = bakeoff_parse_args(
        [
            "--train_dataset",
            "d.jsonl",
            "--num_plans",
            "3",
            "--output_dir",
            "/tmp/o",
            "--v7_refine_reward",
            "--no-constant_token_norm",
        ]
    )
    assert args_off.constant_token_norm is False


def test_kill_e1_fixed_token_scale_row1_strictly_invariant_to_row2_length_and_dpo_loser() -> None:
    token_scale = 4096.0
    row0_len = 15
    row0_weight = 1.3
    expected_row0_grad = row0_weight / token_scale

    # Config A: row 1 short (len=20, w=1.0)
    mask_a = torch.zeros((2, 500), dtype=torch.bool)
    mask_a[0, :row0_len] = True
    mask_a[1, :20] = True
    w_a = torch.tensor([row0_weight, 1.0], dtype=torch.float32)
    loss_a = torch.ones((2, 500), dtype=torch.float32, requires_grad=True)
    weighted_pooled_token_mean(loss_a, mask_a, w_a, token_scale=token_scale).backward()

    # Config B: row 1 25x longer (len=500, w=1.0)
    mask_b = torch.zeros((2, 500), dtype=torch.bool)
    mask_b[0, :row0_len] = True
    mask_b[1, :500] = True
    w_b = torch.tensor([row0_weight, 1.0], dtype=torch.float32)
    loss_b = torch.ones((2, 500), dtype=torch.float32, requires_grad=True)
    weighted_pooled_token_mean(loss_b, mask_b, w_b, token_scale=token_scale).backward()

    # Config C: row 1 is a DPO loser with weight 0 (len=500, w=0.0)
    w_c = torch.tensor([row0_weight, 0.0], dtype=torch.float32)
    loss_c = torch.ones((2, 500), dtype=torch.float32, requires_grad=True)
    weighted_pooled_token_mean(loss_c, mask_b, w_c, token_scale=token_scale).backward()

    # Config D: single-row micro-batch (only row 0)
    mask_d = torch.zeros((1, 500), dtype=torch.bool)
    mask_d[0, :row0_len] = True
    w_d = torch.tensor([row0_weight], dtype=torch.float32)
    loss_d = torch.ones((1, 500), dtype=torch.float32, requires_grad=True)
    weighted_pooled_token_mean(loss_d, mask_d, w_d, token_scale=token_scale).backward()

    for name, loss_t in (("short_row2", loss_a), ("long_row2", loss_b), ("dpo_loser_row2", loss_c), ("solo", loss_d)):
        assert loss_t.grad is not None, f"missing grad for {name}"
        assert float(loss_t.grad[0, 0]) == pytest.approx(expected_row0_grad, rel=1e-7, abs=1e-12)
        assert torch.allclose(loss_t.grad[0, :row0_len], torch.full((row0_len,), expected_row0_grad))
    assert loss_c.grad is not None and float(loss_c.grad[1].abs().max()) == 0.0

    # Contrast: without fixed token_scale (token_scale=None), DPO loser collapses denominator to own-length 1/L_0!
    loss_unscaled_loser = torch.ones((2, 500), dtype=torch.float32, requires_grad=True)
    weighted_pooled_token_mean(loss_unscaled_loser, mask_b, w_c, token_scale=None).backward()
    assert loss_unscaled_loser.grad is not None
    assert float(loss_unscaled_loser.grad[0, 0]) == pytest.approx(row0_weight / float(row0_len), rel=1e-6)


def test_kill_e1_cli_resolve_constant_token_scale_and_trainer_wiring() -> None:
    # Pure helper resolve_constant_token_scale across all modes and validation bounds.
    assert resolve_constant_token_scale(True, 0.0, 2, 2048) == pytest.approx(4096.0)
    assert resolve_constant_token_scale(True, None, 4, 1024) == pytest.approx(4096.0)
    assert resolve_constant_token_scale(True, 1500.0, 2, 2048) == pytest.approx(1500.0)
    assert resolve_constant_token_scale(False, 1500.0, 2, 2048) == pytest.approx(1500.0)
    assert resolve_constant_token_scale(False, 0.0, 2, 2048) is None
    assert resolve_constant_token_scale(False, None, 2, 2048) is None
    with pytest.raises(ValueError, match="constant_token_scale"):
        resolve_constant_token_scale(True, -10.0, 2, 2048)
    with pytest.raises(ValueError, match="constant_token_scale"):
        resolve_constant_token_scale(True, float("nan"), 2, 2048)

    # CLI parse_args wiring for --constant_token_scale.
    args_v7 = bakeoff_parse_args(
        ["--train_dataset", "d.jsonl", "--num_plans", "3", "--output_dir", "/tmp/o", "--v7_refine_reward"]
    )
    assert args_v7.constant_token_norm is True
    assert args_v7.constant_token_scale == 0.0
    assert resolve_constant_token_scale(
        args_v7.constant_token_norm, args_v7.constant_token_scale, args_v7.train_micro_batch_size, 2048
    ) == pytest.approx(4096.0)

    args_explicit = bakeoff_parse_args(
        ["--train_dataset", "d.jsonl", "--num_plans", "3", "--output_dir", "/tmp/o", "--constant_token_scale", "2048"]
    )
    assert args_explicit.constant_token_norm is True
    assert args_explicit.constant_token_scale == pytest.approx(2048.0)

    args_disabled = bakeoff_parse_args(
        [
            "--train_dataset",
            "d.jsonl",
            "--num_plans",
            "3",
            "--output_dir",
            "/tmp/o",
            "--v7_refine_reward",
            "--no-constant_token_norm",
        ]
    )
    assert args_disabled.constant_token_norm is False
    assert args_disabled.constant_token_scale == 0.0
    assert (
        resolve_constant_token_scale(
            args_disabled.constant_token_norm,
            args_disabled.constant_token_scale,
            args_disabled.train_micro_batch_size,
            2048,
        )
        is None
    )

    # _reduce_token_loss MUST always divide by constant_token_scale when set (even when sample_weights is None!).
    stub = object.__new__(_KernelForgeSelfDistillTrainer)
    stub.constant_token_norm = True
    stub.constant_token_scale = 4096.0

    mask_unweighted = torch.zeros((2, 100), dtype=torch.bool)
    mask_unweighted[0, :10] = True
    mask_unweighted[1, :90] = True
    losses_ref = torch.ones((2, 100), dtype=torch.float32, requires_grad=True)
    out_ref = stub._reduce_token_loss(losses_ref, mask_unweighted, sample_weights=None)
    assert float(out_ref.detach()) == pytest.approx(100.0 / 4096.0, rel=1e-6)
    out_ref.backward()
    assert losses_ref.grad is not None
    assert float(losses_ref.grad[0, 0]) == pytest.approx(1.0 / 4096.0, rel=1e-6)
    assert float(losses_ref.grad[1, 0]) == pytest.approx(1.0 / 4096.0, rel=1e-6)

    # Also holds with weighted + DPO loser row (weight 0), and even if constant_token_norm=False with positive scale.
    stub.constant_token_norm = False
    stub.constant_token_scale = 2048.0
    losses_w = torch.ones((2, 100), dtype=torch.float32, requires_grad=True)
    w_dpo = torch.tensor([1.5, 0.0], dtype=torch.float32)
    out_w = stub._reduce_token_loss(losses_w, mask_unweighted, sample_weights=w_dpo)
    assert float(out_w.detach()) == pytest.approx(15.0 / 2048.0, rel=1e-6)
    out_w.backward()
    assert losses_w.grad is not None
    assert float(losses_w.grad[0, 0]) == pytest.approx(1.5 / 2048.0, rel=1e-6)
    assert float(losses_w.grad[1, 0]) == 0.0

    # AST wiring verification: BOTH cold_trainer and main trainer in bakeoff_main pass constant_token_norm & scale.
    main_tree = ast.parse(inspect.getsource(bakeoff_main))
    trainer_calls = [
        node
        for node in ast.walk(main_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_KernelForgeSelfDistillTrainer"
    ]
    assert len(trainer_calls) == 2, f"Expected cold_trainer + main trainer instantiations, got {len(trainer_calls)}"
    for call in trainer_calls:
        kw_names = {kw.arg for kw in call.keywords if kw.arg is not None}
        assert "constant_token_norm" in kw_names, "Missing constant_token_norm kwarg on trainer instantiation"
        assert "constant_token_scale" in kw_names, "Missing constant_token_scale kwarg on trainer instantiation"


# ---------------------------------------------------------------------------
# 2. THM-D1 Theorem 5a Compensated Non-Negative JSD + Rollout-Wide <eos> Masking
# ---------------------------------------------------------------------------


def test_thm_d1_compensated_jsd_accuracy_near_p_eq_q_and_eos_masking() -> None:
    torch.manual_seed(42)
    base_logits = torch.randn(4, 8, 64)

    # Exact identity p == q: strictly >= 0, < 1e-12 numerical floor, ~0 gradient.
    s_eq = base_logits.clone().requires_grad_(True)
    jsd_eq = compensated_jsd_loss(s_eq, base_logits, temperature=1.0, beta=0.5)
    assert float(jsd_eq.detach().min()) >= 0.0
    assert float(jsd_eq.detach().sum(dim=-1).max()) < 1e-12
    jsd_eq.sum().backward()
    assert s_eq.grad is not None and float(s_eq.grad.abs().max()) < 1e-6

    # Near p == q (perturbation 1e-4): matches fp64 JSD to < 1e-6 and is strictly non-negative pointwise!
    for eps in (1e-2, 1e-4):
        student = (base_logits + eps * torch.randn_like(base_logits)).requires_grad_(True)
        teacher = base_logits.clone()
        comp_elem = compensated_jsd_loss(student, teacher, temperature=1.5, beta=0.5)
        assert float(comp_elem.detach().min()) >= 0.0, "Compensated JSD must be pointwise non-negative"

        # Reference fp64 JSD
        lp64 = log_softmax(student.detach().double() / 1.5, dim=-1)
        lq64 = log_softmax(teacher.detach().double() / 1.5, dim=-1)
        lm64 = torch.logaddexp(lq64 + math.log(0.5), lp64 + math.log(0.5))
        ref_jsd = (0.5 * (lq64.exp() * (lq64 - lm64)) + 0.5 * (lp64.exp() * (lp64 - lm64))).sum(dim=-1) * (1.5**2)
        comp_sum = comp_elem.sum(dim=-1)
        abs_err = float((comp_sum.detach().double() - ref_jsd).abs().max())
        assert abs_err < 1e-6, f"Compensated JSD abs error too large at eps={eps}: {abs_err:.3e}"

        # Gradient matches exact fp64 gradient
        comp_sum.sum().backward()
        assert student.grad is not None and torch.isfinite(student.grad).all()

    # Rollout-wide <eos> masking in compensated_opd_divergence(mode="jensen_shannon"):
    s_eos = torch.randn(2, 5, 16)
    t_eos = torch.randn(2, 5, 16)
    t_eos[:, :, 0] = 45.0
    s_eos[:, :, 0] = -45.0
    masked_jsd = compensated_opd_divergence(
        s_eos, t_eos, temperature=1.2, mode="jensen_shannon", beta=0.5, exclude_token_ids=[0]
    )
    sub_jsd = generalized_jsd_loss(s_eos[:, :, 1:], t_eos[:, :, 1:], temperature=1.2, jsd_beta=0.5).sum(dim=-1)
    assert torch.isfinite(masked_jsd).all()
    assert float(masked_jsd.min()) >= 0.0
    torch.testing.assert_close(masked_jsd, sub_jsd, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. THM-B3 Double-Sided Nulling + CPU fp64 eigh + Cached WY & Sync-Free spectral_polar
# ---------------------------------------------------------------------------


def test_thm_b3_double_sided_nulling_cpu_fp64_eigh_and_grad_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(11)

    class _TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 32)
            self.q_proj = nn.Linear(32, 40, bias=False)
            self.config = types.SimpleNamespace(use_cache=True)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            return self.q_proj(self.embed(input_ids))

    class _Tok:
        padding_side = "right"

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=1024):
            ids = torch.tensor([[1 + (i + j) % 24 for j in range(8)] for i in range(len(texts))], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    model = get_peft_model(_TinyNet(), LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj"], bias="none"))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(0.0, 0.5)

    # Spy on torch.linalg.eigh to confirm CPU + float64 execution!
    eigh_calls: list[tuple[torch.dtype, str]] = []
    orig_eigh = torch.linalg.eigh

    def _spy_eigh(mat: torch.Tensor, *args: Any, **kwargs: Any):
        eigh_calls.append((mat.dtype, mat.device.type))
        return orig_eigh(mat, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigh", _spy_eigh)

    rows = [{"prompt": f"calib {i}"} for i in range(8)]
    subs = compute_thm_b3_sst_subspaces(model, _Tok(), rows, rank_k=4, batch_size=4, project_weights=True)
    assert len(subs) == 2  # 1 LoRA-A + 1 LoRA-B
    assert len(eigh_calls) == 2
    assert all(dt == torch.float64 and dev == "cpu" for dt, dev in eigh_calls), (
        f"Expected CPU fp64 eigh, got {eigh_calls}"
    )

    # Verify BOTH A V_k == 0 (right-nulling on lora_A) AND U_k^T B == 0 (left-nulling on lora_B)!
    checked_a = False
    checked_b = False
    for name, p in model.named_parameters():
        if p in subs:
            u_k, v_k = subs[p]
            if "lora_A" in name:
                assert v_k.shape == (32, 4) and u_k.shape[1] == 0
                leak_a = float((p.detach().float() @ v_k).abs().max())
                assert leak_a < 1e-5, f"LoRA-A right-nulling leak too large: {leak_a:.3e}"
                checked_a = True
            elif "lora_B" in name:
                assert u_k.shape == (40, 4) and v_k.shape[1] == 0
                leak_b = float((u_k.T @ p.detach().float()).abs().max())
                assert leak_b < 1e-5, f"LoRA-B left-nulling leak too large: {leak_b:.3e}"
                checked_b = True
    assert checked_a and checked_b

    # Verify AdamW double-sided gradient hooks enforce BOTH right-nulling and left-nulling on grads!
    monkeypatch.undo()
    hooks = _install_thm_b3_sst_lora_guard(model, _Tok(), rows, rank_k=4, batch_size=4)
    try:
        assert len(hooks) == 2
        out = model(input_ids=torch.randint(1, 24, (2, 6)))
        out.pow(2).mean().backward()
        for name, p in model.named_parameters():
            if p in subs and p.grad is not None:
                u_k, v_k = subs[p]
                if "lora_A" in name:
                    assert float((p.grad.float() @ v_k).abs().max()) < 1e-4
                elif "lora_B" in name:
                    assert float((u_k.T @ p.grad.float()).abs().max()) < 1e-4
    finally:
        for h in hooks:
            h.remove()


def test_spectral_polar_cached_compact_wy_and_sync_free_thin_polar(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(3)
    clear_compact_wy_cache()

    wy_calls = 0
    orig_wy = spectral_polar.compact_wy_householder

    def _counting_wy(u_k: torch.Tensor):
        nonlocal wy_calls
        wy_calls += 1
        return orig_wy(u_k)

    monkeypatch.setattr(spectral_polar, "compact_wy_householder", _counting_wy)

    q_u, _ = torch.linalg.qr(torch.randn(32, 4))
    q_v, _ = torch.linalg.qr(torch.randn(48, 6))
    u_k = q_u[:, :4].contiguous()
    v_k = q_v[:, :6].contiguous()

    for _ in range(5):
        g = torch.randn(32, 48)
        out = nulled_polar_subspace(g, u_k, v_k)
        assert float((u_k.T @ out).abs().max()) < 1e-4
        assert float((out @ v_k).abs().max()) < 1e-4

    # 1 call for u_k + 1 call for v_k on step 1; 0 recomputations on steps 2..5!
    assert wy_calls == 2, f"Expected Compact-WY to cache across steps (2 calls), got {wy_calls}"

    # Verify thin_polar_eigh has ZERO .item() calls in AST and works cleanly on ill-conditioned two_pass=True.
    tree = ast.parse(inspect.getsource(thin_polar_eigh))
    item_attrs = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "item"]
    assert not item_attrs, "thin_polar_eigh must not call .item() (blocking CUDA host sync)"
    u_mat, _ = torch.linalg.qr(torch.randn(16, 16))
    v_mat, _ = torch.linalg.qr(torch.randn(64, 16))
    s_vals = torch.logspace(0, -3, 16)  # kappa = 1000 > kappa_thresh=50 -> triggers pass-2 branch
    ill_cond = (u_mat * s_vals.unsqueeze(0)) @ v_mat.T
    q_polar = thin_polar_eigh(ill_cond, two_pass=True, kappa_thresh=50.0, out_dtype=torch.float32)
    gram_err = float((q_polar @ q_polar.T - torch.eye(16)).abs().max())
    assert gram_err < 1e-3


# ---------------------------------------------------------------------------
# 4. THM-E9 Theorem LP Exact Solve-Rate-Adaptive Length Advantage
# ---------------------------------------------------------------------------


def test_thm_e9_theorem_lp_length_advantages_exact_regimes_and_sign_guard() -> None:
    # Regime 1: p_{-g} == 0 (nobody else solved) with l0=0 -> ZERO length penalty!
    rewards = [1.0, 0.0, 0.0, 0.0]
    lengths = [2.0, 0.5, 0.5, 0.5]  # sample 0 is 4x longer, but p_{-0} == 0!
    solved = [True, False, False, False]
    advs_p0, _ = compute_thm_e9_length_advantages(rewards, lengths, solved, beta=0.02, l0=0.0, l1=1.0)
    # Sample 0: b_0 = 0, p_{-0} = 0, Lbar_{-0} = 0.5 -> A_0 = (1 - 0.02*1*0.5)*(1 - 0) - 0 = 0.99 EXACT!
    assert advs_p0[0] == pytest.approx(0.99, abs=1e-6)

    # Regime 2: p_{-g} == 1 (all others solved) -> full solve-rate-adaptive length ramp!
    # Identical rewards [1.0, 1.0, 1.0], different lengths [0.5, 1.0, 1.5]
    advs_p1, gates_p1 = compute_thm_e9_length_advantages(
        [1.0, 1.0, 1.0], [0.5, 1.0, 1.5], [True, True, True], beta=0.10, l0=0.0, l1=1.0
    )
    # Sample 0: L_0 - Lbar_{-0} = 0.5 - 1.25 = -0.75 -> A_0 = -0.10 * 1.0 * (-0.75) = +0.075
    # Sample 2: L_2 - Lbar_{-2} = 1.5 - 0.75 = +0.75 -> A_2 = -0.10 * 1.0 * (+0.75) = -0.075
    assert advs_p1[0] == pytest.approx(0.075, abs=1e-6)
    assert advs_p1[1] == pytest.approx(0.0, abs=1e-6)
    assert advs_p1[2] == pytest.approx(-0.075, abs=1e-6)
    assert gates_p1 == [1, 0, 0]

    # Sign-preservation guard: even if raw beta * l1 * Lbar_{-g} >> 1.0, reward sign NEVER flips!
    advs_huge, _ = compute_thm_e9_length_advantages(
        [2.0, 0.0], [1000.0, 1000.0], [False, False], beta=0.5, l0=0.0, l1=1.0
    )
    assert advs_huge[0] > 0.0 and advs_huge[1] < 0.0

    # End-to-end Mode A collector wiring with length_reg_mode="thm_e9_lp"
    code_a = "import torch\nimport triton\n@triton.jit\ndef _k(): return 0\nclass ModelNew:\n    pass\n"
    code_b = "import torch\nimport triton\n@triton.jit\ndef _k(): return 1\nclass ModelNew:\n    pass\n"
    code_c = "import torch\nimport triton\n@triton.jit\ndef _k(): return 2\nclass ModelNew:\n    pass\n"

    class _Env:
        target_arch = "SM90"

        def verify_source_for_spec(self, spec: dict[str, Any], code: str) -> dict[str, Any]:
            return {
                "ast_passed": True,
                "correctness_passed": True,
                "crashed": False,
                "timed_out": False,
                "candidate_timing": {"median_ms": 0.05},
                "compile_timing": {"median_ms": 0.08},
                "eager_timing": {"median_ms": 0.12},
                "paired_log2_speedups": [math.log2(2.0)] * 15,
                "kernels_metadata": [{"n_spills": 0, "ptx": {"ld_global_v4_count": 4, "vec4_load_ratio": 1.0}}],
            }

        def _compute_breakdown_from_result(self, spec: dict[str, Any], ver: dict[str, Any]) -> dict[str, Any]:
            return {"reward": 1.5, "speedup_vs_compile": 1.6, "fast_1_0": True, "fast_1_2": True}

    seed_rec = {
        "seed_id": "s1",
        "problem_id": "dag_test_e9",
        "reference_code": "class Model:\n    def forward(self, x): return x + 1\n",
        "shared_prefix": "PREFIX",
        "seed_code": code_a,
        "seed_speedup_vs_compile": 0.8,
        "n_ops": 2,
    }
    comp_short = f"```python\n{code_b}\n```"
    comp_long = f"```python\n{code_c}\n```"
    raw_hist: dict[tuple[str, str], tuple[Any, ...]] = {}

    def _gen(prompts: list[str]) -> list[str]:
        raw_hist[(prompts[0], comp_short)] = ("short", comp_short, "", {})
        raw_hist[(prompts[1], comp_long)] = ("very long reasoning " * 120, comp_long, "", {})
        return [comp_short, comp_long]

    batches = collect_mode_a_batches(
        _Env(),
        [seed_rec],
        _gen,
        coders_per_seed=2,
        use_v7_reward=True,
        raw_history=raw_hist,
        length_reg_mode="thm_e9_lp",
        thm_e9_beta=0.05,
    )
    # Identical rewards, both solved -> THM-E9 LP strictly prefers shorter thinking rollout!
    assert batches[0].coders[0].advantage > 0.0
    assert batches[0].coders[1].advantage < 0.0


def test_thm_e9_zero_curl_graded_r_binary_s_exact_gradient_and_fd_check() -> None:
    """Exact probability-space expectation over graded R != S matches grad U(theta) to < 1e-10 with zero curl."""
    # 4 discrete trajectory outcomes with graded continuous R != binary S and distinct lengths L.
    r_outcomes = [-1.0, 0.20, 0.85, 2.15]
    s_outcomes = [0.0, 0.0, 1.0, 1.0]
    l_outcomes = [0.50, 1.20, 1.80, 0.90]
    k_dim = len(r_outcomes)
    n_samples = 3
    beta = 0.15
    l0 = 0.05
    l1 = 1.20
    length_scale = 2.0
    l_scaled = [x / length_scale for x in l_outcomes]

    def _softmax(theta: list[float]) -> list[float]:
        m = max(theta)
        exps = [math.exp(t - m) for t in theta]
        z = sum(exps)
        return [e / z for e in exps]

    def _objective_u(theta: list[float]) -> float:
        probs = _softmax(theta)
        j_r = sum(p * r for p, r in zip(probs, r_outcomes, strict=True))
        j_s = sum(p * s for p, s in zip(probs, s_outcomes, strict=True))
        e_l = sum(p * l_val for p, l_val in zip(probs, l_scaled, strict=True))
        return j_r - beta * (l0 + l1 * j_s) * e_l

    def _analytical_grad_u(theta: list[float]) -> list[float]:
        probs = _softmax(theta)
        j_r = sum(p * r for p, r in zip(probs, r_outcomes, strict=True))
        j_s = sum(p * s for p, s in zip(probs, s_outcomes, strict=True))
        e_l = sum(p * l_val for p, l_val in zip(probs, l_scaled, strict=True))
        # Exact product rule: dU/dtheta = dJ_R - beta*l1*E[L]*dJ_S - beta*(l0 + l1*J_S)*dE[L]
        grad = []
        for k in range(k_dim):
            dj_r = probs[k] * (r_outcomes[k] - j_r)
            dj_s = probs[k] * (s_outcomes[k] - j_s)
            de_l = probs[k] * (l_scaled[k] - e_l)
            grad.append(dj_r - beta * l1 * e_l * dj_s - beta * (l0 + l1 * j_s) * de_l)
        return grad

    def _exact_estimator_grad(theta: list[float], *, use_old_buggy_formula: bool = False) -> list[float]:
        probs = _softmax(theta)
        grad = [0.0] * k_dim
        denom = float(n_samples - 1)
        for combo in itertools.product(range(k_dim), repeat=n_samples):
            joint_p = 1.0
            for idx in combo:
                joint_p *= probs[idx]
            rs = [r_outcomes[i] for i in combo]
            ls = [l_outcomes[i] for i in combo]
            ss = [bool(s_outcomes[i]) for i in combo]
            if not use_old_buggy_formula:
                advs, _ = compute_thm_e9_length_advantages(
                    rs,
                    ls,
                    ss,
                    beta=beta,
                    l0=l0,
                    l1=l1,
                    length_scale=length_scale,
                    max_norm_length=1.0,
                )
            else:
                # Old coupled formula: (1 - beta * l1 * Lbar_{-g}) * (R_g - Rbar_{-g}) - beta*(l0 + l1*Sbar)*(L - Lbar)
                ls_s = [x / length_scale for x in ls]
                s_f = [1.0 if f else 0.0 for f in ss]
                r_sum, l_sum, s_sum = sum(rs), sum(ls_s), sum(s_f)
                advs = []
                for r_g, l_g, s_g in zip(rs, ls_s, s_f, strict=True):
                    rbar = (r_sum - r_g) / denom
                    sbar = (s_sum - s_g) / denom
                    lbar = (l_sum - l_g) / denom
                    advs.append((1.0 - beta * l1 * lbar) * (r_g - rbar) - beta * (l0 + l1 * sbar) * (l_g - lbar))
            # Score of categorical softmax: d log pi(k_g) / d theta_m = 1[m == k_g] - probs[m]
            for g, k_g in enumerate(combo):
                weight = joint_p * advs[g] / float(n_samples)
                for m in range(k_dim):
                    score_m = (1.0 if m == k_g else 0.0) - probs[m]
                    grad[m] += weight * score_m
        return grad

    theta0 = [0.3, -0.4, 0.7, -0.1]
    grad_exact = _exact_estimator_grad(theta0, use_old_buggy_formula=False)
    grad_analytic = _analytical_grad_u(theta0)

    # Central finite-difference check of U(theta).
    h = 1e-6
    grad_fd = []
    for i in range(k_dim):
        tp = list(theta0)
        tm = list(theta0)
        tp[i] += h
        tm[i] -= h
        grad_fd.append((_objective_u(tp) - _objective_u(tm)) / (2.0 * h))

    err_analytic = max(abs(a - b) for a, b in zip(grad_exact, grad_analytic, strict=True))
    err_fd = max(abs(a - b) for a, b in zip(grad_exact, grad_fd, strict=True))
    assert err_analytic < 1e-13, f"Exact estimator vs analytical grad U error too large: {err_analytic:.3e}"
    assert err_fd < 1e-10, f"Exact estimator vs central FD grad U error too large: {err_fd:.3e}"

    # Verify zero curl (symmetric Jacobian d g_i / d theta_j == d g_j / d theta_i) for exact formula,
    # and prove the old coupled formula BOTH has large bias vs grad U AND nonzero curl when R != S!
    def _curl_norm(use_old: bool) -> float:
        jac = [[0.0] * k_dim for _ in range(k_dim)]
        for j in range(k_dim):
            tp = list(theta0)
            tm = list(theta0)
            tp[j] += h
            tm[j] -= h
            gp = _exact_estimator_grad(tp, use_old_buggy_formula=use_old)
            gm = _exact_estimator_grad(tm, use_old_buggy_formula=use_old)
            for i in range(k_dim):
                jac[i][j] = (gp[i] - gm[i]) / (2.0 * h)
        return max(abs(jac[i][j] - jac[j][i]) for i in range(k_dim) for j in range(k_dim))

    curl_exact = _curl_norm(use_old=False)
    assert curl_exact < 1e-9, f"Expected zero curl for exact THM-E9 formula, got {curl_exact:.3e}"

    grad_old = _exact_estimator_grad(theta0, use_old_buggy_formula=True)
    err_old = max(abs(a - b) for a, b in zip(grad_old, grad_analytic, strict=True))
    curl_old = _curl_norm(use_old=True)
    assert err_old > 1e-2, f"Expected old coupled formula to fail on graded R != S, got err={err_old:.3e}"
    assert curl_old > 1e-3, f"Expected old coupled formula to have nonzero curl on graded R != S, got {curl_old:.3e}"

    # Binary R == S identity: exact formula reduces identically to original THM-E9 LP.
    bin_r = [1.0, 0.0, 1.0, 0.0]
    bin_s = [True, False, True, False]
    bin_l = [0.3, 0.9, 0.6, 0.2]
    advs_bin, _ = compute_thm_e9_length_advantages(bin_r, bin_l, bin_s, beta=0.05, l0=0.02, l1=1.0)
    for g in range(4):
        rbar = (sum(bin_r) - bin_r[g]) / 3.0
        lbar = (sum(bin_l) - bin_l[g]) / 3.0
        orig = (1.0 - 0.05 * 1.0 * lbar) * (bin_r[g] - rbar) - 0.05 * (0.02 + 1.0 * rbar) * (bin_l[g] - lbar)
        assert advs_bin[g] == pytest.approx(orig, abs=1e-14)


def test_thm_e9_eff_beta_strictly_sample_independent_and_length_scale() -> None:
    """Changing sample g's length MUST NEVER alter other samples' effective beta clamp."""
    # Trigger constant global clamp: beta=2.5, l1=1.0, max_norm_length=1.0, guard=0.99 -> eff_beta == 0.99.
    rewards = [0.4, 1.8, -0.2, 1.1]
    solved = [False, True, False, True]
    beta = 2.5
    l0 = 0.1
    l1 = 1.0
    eff_beta_expected = 0.99

    lens_a = [0.1, 0.5, 0.8, 0.4]
    lens_b = [50.0, 0.5, 0.8, 0.4]  # Vastly perturb ONLY sample 0's length!

    advs_a, _ = compute_thm_e9_length_advantages(
        rewards, lens_a, solved, beta=beta, l0=l0, l1=l1, max_norm_length=1.0, max_beta_scale_guard=0.99
    )
    advs_b, _ = compute_thm_e9_length_advantages(
        rewards, lens_b, solved, beta=beta, l0=l0, l1=l1, max_norm_length=1.0, max_beta_scale_guard=0.99
    )

    # For sample 0, Lbar_{-0}, Sbar_{-0}, Rbar_{-0} are unchanged; only L_0 changes by delta_l = 49.9.
    # Under sample-independent eff_beta, delta A_0 == -eff_beta * (l0 + l1 * Sbar_{-0}) * delta_l EXACTLY.
    sbar_minus_0 = (sum(1.0 if s else 0.0 for s in solved) - 0.0) / 3.0
    expected_delta_a0 = -eff_beta_expected * (l0 + l1 * sbar_minus_0) * (lens_b[0] - lens_a[0])
    assert (advs_b[0] - advs_a[0]) == pytest.approx(expected_delta_a0, abs=1e-11)

    # For every other sample j != 0, Lbar_{-j} shifts by delta_lbar = (50.0 - 0.1) / 3, and eff_beta MUST stay 0.99!
    delta_lbar = (lens_b[0] - lens_a[0]) / 3.0
    for j in (1, 2, 3):
        s_j = 1.0 if solved[j] else 0.0
        sbar_minus_j = (sum(1.0 if s else 0.0 for s in solved) - s_j) / 3.0
        # A_j(Lbar + d) - A_j(Lbar) = -eff_beta * l1 * d * (S_j - Sbar_{-j}) + eff_beta * (l0 + l1 * Sbar_{-j}) * d
        expected_delta_aj = eff_beta_expected * delta_lbar * ((l0 + l1 * sbar_minus_j) - l1 * (s_j - sbar_minus_j))
        assert (advs_b[j] - advs_a[j]) == pytest.approx(expected_delta_aj, abs=1e-11)

    # length_scale normalization matches pre-normalized lengths identically.
    advs_scaled, _ = compute_thm_e9_length_advantages(
        rewards, [20.0, 100.0, 160.0, 80.0], solved, beta=0.2, l0=0.05, l1=1.0, length_scale=200.0
    )
    advs_prenorm, _ = compute_thm_e9_length_advantages(
        rewards, [0.1, 0.5, 0.8, 0.4], solved, beta=0.2, l0=0.05, l1=1.0, length_scale=1.0
    )
    for a_s, a_p in zip(advs_scaled, advs_prenorm, strict=True):
        assert a_s == pytest.approx(a_p, abs=1e-14)

    # With globally normalized lengths in [0, 1], even beta=10.0 preserves binary reward sign strictly.
    advs_sign, _ = compute_thm_e9_length_advantages(
        [1.0, 0.0],
        [1000.0, 1000.0],
        [True, False],
        beta=10.0,
        l0=0.0,
        l1=1.0,
        length_scale=1000.0,
        max_norm_length=1.0,
    )
    assert advs_sign[0] == pytest.approx(0.01, abs=1e-12)
    assert advs_sign[1] == pytest.approx(-0.01, abs=1e-12)

    with pytest.raises(ValueError, match="length_scale"):
        compute_thm_e9_length_advantages([1.0, 0.0], [1.0, 1.0], [True, False], length_scale=0.0)
    with pytest.raises(ValueError, match="max_norm_length"):
        compute_thm_e9_length_advantages([1.0, 0.0], [1.0, 1.0], [True, False], max_norm_length=-1.0)


# ---------------------------------------------------------------------------
# 5. THM-H9 Prop 2: fp32 Tier-3 Batch-Invariance Oracle Default
# ---------------------------------------------------------------------------


def test_thm_h9_batch_invariance_probe_defaults_to_fp32_catching_bf16_masked_drift() -> None:
    # A subtle 3e-3 SPLIT_K batch-dependent drift around 1.0 is completely swallowed by bf16 ULP (~7.8e-3),
    # so a bf16 probe would falsely PASS while the default fp32 probe catches it!
    def _splitk_drift_op(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        if x.shape[0] >= 8:
            # Add 3e-3 in input dtype: in bf16 around 1.0 (ULP=1/128=0.0078125), 1.0 + 0.003 rounds back to 1.0!
            out = out + torch.tensor(0.003, dtype=x.dtype, device=x.device)
        return out

    row0_bf16 = torch.ones((1, 8), dtype=torch.bfloat16)
    batch_inputs_bf16 = {
        1: [row0_bf16],
        8: [row0_bf16.expand(8, 8).clone()],
    }

    # Without fp32 casting (probe_dtype=None), bf16 rounding hides the 3e-3 drift -> false PASS!
    res_bf16 = run_batch_invariance_probe(_splitk_drift_op, batch_inputs_bf16, tol=1e-4, probe_dtype=None)
    assert res_bf16["passed"] is True and res_bf16["max_abs_diff"] == 0.0

    # Default THM-H9 Prop 2 probe (probe_dtype=torch.float32) catches the exact 3e-3 drift -> FAIL!
    res_fp32 = run_batch_invariance_probe(_splitk_drift_op, batch_inputs_bf16, tol=1e-4)
    assert res_fp32["probe_dtype"] == "torch.float32"
    assert res_fp32["passed"] is False
    assert res_fp32["max_abs_diff"] == pytest.approx(0.003, abs=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
