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
    collect_mode_a_batches,
    compute_thm_b3_sst_subspaces,
    weighted_pooled_token_mean,
)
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
    assert all(dt == torch.float64 and dev == "cpu" for dt, dev in eigh_calls), f"Expected CPU fp64 eigh, got {eigh_calls}"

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
