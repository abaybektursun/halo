#!/usr/bin/env python
"""CPU verification tests for KernelForge V3 SDPG credit, Muon-SST (KILL-B3-K7), leak-free calibration,
eval Turn-1 prompt parity, over-epoching guard, BRPO think-cap jitter, and LocalInklingGenerator padding."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from halo.environments.tasks.kernelforge.environment import (
    KernelForgeEnvironment,
    PrescriberCoderCollector,
)
from halo.environments.tasks.kernelforge.search_space import (
    NULL_PLAN_ID,
    LayoutFamily,
    StrategistPlan,
    StrategistPortfolio,
    TileBudget,
    build_op_dag,
)
from halo.optimizers.muon import Muon
from halo.optimizers.spectral_polar import nulled_polar_subspace
from scripts.environments.inference.eval_kernelforge import evaluate_prescriber_coder_mode
from scripts.environments.inference.local_hf_generator import (
    LocalInklingGenerator,
    sample_jittered_think_cap,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    _extract_sst_calib_text,
    batches_to_self_distill_rows,
    build_bakeoff_optimizer,
    compute_round_max_steps,
    compute_thm_b3_sst_subspaces,
    validate_sst_calib_path,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import parse_args as bakeoff_parse_args

CLEAN_TRITON_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit(do_not_specialize=["B", "V"])
def _clean_row_kernel(p_ptr, q_ptr, out_ptr, B, V, stride_pb: tl.constexpr, BLOCK_V: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= B:
        return
    offs = tl.arange(0, BLOCK_V)
    mask = offs < V
    x = tl.load(p_ptr + pid * stride_pb + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(q_ptr + pid * stride_pb + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid + offs, x + y, mask=mask)

class ModelNew(nn.Module):
    def forward(self, p, q):
        B, V = p.shape
        out = torch.empty((B,), device=p.device, dtype=torch.float32)
        _clean_row_kernel[(B,)](p, q, out, B, V, p.stride(0), BLOCK_V=1024)
        return out
"""


def _make_three_orthogonal_plans(prob: Any) -> tuple[StrategistPlan, StrategistPlan, StrategistPlan]:
    bp = prob.recommended_plan
    p0 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=512, num_warps=4, num_stages=2),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.PERSISTENT_ROWSWEEP.value,
        }
    )
    p1 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=1024, num_warps=8, num_stages=2),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.SPLIT_K_REDUCTION.value,
        }
    )
    p2 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=256, num_warps=4, num_stages=3),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.BLOCK_2D_TILED.value,
        }
    )
    return p0, p1, p2


# ---------------------------------------------------------------------------
# 1. SST Leakage Guard + Padding Mask + KILL-B3-K7 Muon Spectral-Polar Wiring
# ---------------------------------------------------------------------------


def test_sst_leakage_guard_refuses_eval_paths_and_ignores_gold_answers() -> None:
    """SST calibration rejects general_check_eval / eval filenames and never reads gold answer fields."""
    with pytest.raises(ValueError, match="held-out eval"):
        validate_sst_calib_path("data/general_check_eval.jsonl")
    with pytest.raises(ValueError, match="held-out eval"):
        validate_sst_calib_path("/tmp/benchmarks/general_check_eval/prompts.jsonl")
    with pytest.raises(ValueError, match="held-out eval"):
        validate_sst_calib_path("data/my_eval_split.jsonl")

    # Explicit test override works; disjoint public/train paths pass cleanly.
    assert validate_sst_calib_path("data/general_check_eval.jsonl", allow_eval_path_for_test=True).name == (
        "general_check_eval.jsonl"
    )
    assert validate_sst_calib_path("data/public_train_calib.jsonl").name == "public_train_calib.jsonl"

    # Gold answers / labels MUST NEVER be read into calibration text!
    arc_row = {
        "task": "arc_challenge",
        "context": "Which planet is closest to the Sun?",
        "choices": ["SECRET_GOLD_MERCURY", "Venus", "Earth"],
        "label_index": 0,
    }
    gsm_row = {
        "task": "gsm8k",
        "question": "If a train travels 60 mph for 2 hours, how far does it go?",
        "answer_text": "SECRET_GOLD_120_MILES",
    }
    arc_txt = _extract_sst_calib_text(arc_row)
    gsm_txt = _extract_sst_calib_text(gsm_row)
    assert arc_txt is not None and "closest to the Sun" in arc_txt and "SECRET_GOLD_MERCURY" not in arc_txt
    assert gsm_txt is not None and "60 mph" in gsm_txt and "SECRET_GOLD_120_MILES" not in gsm_txt


def test_sst_padding_mask_gives_identical_subspace_as_unpadded() -> None:
    """Padding tokens (attention_mask == 0) contribute strictly 0.0 to SST activation covariance."""

    class _VarLenPadTok:
        padding_side = "right"

        def __call__(
            self,
            texts: list[str],
            return_tensors: str = "pt",
            padding: bool = True,
            truncation: bool = True,
            max_length: int = 1024,
        ) -> dict[str, torch.Tensor]:
            seqs = [[int(tok) for tok in t.split()] for t in texts]
            max_w = max(len(s) for s in seqs)
            ids = torch.zeros((len(seqs), max_w), dtype=torch.long)  # pad token id = 0
            mask = torch.zeros((len(seqs), max_w), dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                mask[i, : len(s)] = 1
            return {"input_ids": ids, "attention_mask": mask}

    torch.manual_seed(11)
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    base_a = LlamaForCausalLM(cfg)
    # Give pad token id=0 a huge embedding vector so any unmasked pad token would violently corrupt covariance!
    with torch.no_grad():
        base_a.model.embed_tokens.weight[0].fill_(50.0)
    peft_model = get_peft_model(
        base_a, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM")
    )

    rows = [
        {"prompt": "3 4"},
        {"prompt": "5 6 7 8 9 10 11 12 13 14 15 16"},
    ]
    tok = _VarLenPadTok()
    # batch_size=1 (zero padding) vs batch_size=2 (heavy right-padding with pad_id=0 embed=50.0).
    sub_unpadded = compute_thm_b3_sst_subspaces(
        peft_model, tok, rows, rank_k=4, batch_size=1, project_weights=False
    )
    sub_padded = compute_thm_b3_sst_subspaces(
        peft_model, tok, rows, rank_k=4, batch_size=2, project_weights=False
    )
    assert len(sub_unpadded) == len(sub_padded) == 4
    for (_, (u_unpad, v_unpad)), (_, (u_pad, v_pad)) in zip(sub_unpadded.items(), sub_padded.items(), strict=True):
        # Compare invariant subspace projectors P = U_k U_k^T / V_k V_k^T (sign-flip invariant).
        if v_unpad.shape[1] > 0:
            proj_diff = (v_unpad @ v_unpad.T - v_pad @ v_pad.T).abs().max().item()
            assert proj_diff < 1e-5, f"Padded tokens leaked into SST V_k Gram matrix! projector diff={proj_diff:.3e}"
        if u_unpad.shape[1] > 0:
            proj_diff_u = (u_unpad @ u_unpad.T - u_pad @ u_pad.T).abs().max().item()
            assert proj_diff_u < 1e-5, f"Padded tokens leaked into SST U_k Gram matrix! projector diff={proj_diff_u:.3e}"


def test_kill_b3_k7_muon_spectral_polar_wires_nulled_subspaces_with_tiny_leak() -> None:
    """Muon + SST wires use_spectral_polar=True + nulled_subspaces directly with leak < 1e-4 vs ambient NS repulsion."""
    torch.manual_seed(0)
    r_dim, d_in, k_rank = 16, 128, 8
    acts = torch.randn(64, d_in)
    _, eigvecs = torch.linalg.eigh(acts.T @ acts)
    v_k = eigvecs[:, -k_rank:].contiguous()
    u_k = torch.zeros((r_dim, 0), dtype=torch.float32)

    # Low-rank gradient projected orthogonal to V_k (as old LoRA-A gradient hook did) -> ambient NS still repels!
    g_low = torch.randn(r_dim, 2) @ torch.randn(2, d_in)
    g_proj_bf16 = (g_low - (g_low @ v_k) @ v_k.T).to(torch.bfloat16)

    from gram_newton_schulz import GramNewtonSchulz  # noqa: PLC0415

    ns = GramNewtonSchulz(ns_use_kernels=False)
    u_ambient = ns(g_proj_bf16.unsqueeze(0)).squeeze(0).float()
    ambient_leak = ((u_ambient @ v_k).norm() / u_ambient.norm()).item()

    u_nulled_fp32 = nulled_polar_subspace(g_low.to(torch.bfloat16), u_k, v_k, out_dtype=torch.float32)
    nulled_leak = ((u_nulled_fp32 @ v_k).norm() / u_nulled_fp32.norm()).item()
    assert ambient_leak > 0.02, f"Expected ambient NS repulsion > 2%, got {ambient_leak:.4e}"
    assert nulled_leak < 1e-4, f"Expected nulled_polar_subspace leak < 1e-4, got {nulled_leak:.4e}"

    # Verify build_bakeoff_optimizer wires use_spectral_polar=True and nulled_subspaces onto Muon param groups.
    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 64)
            self.q_proj = nn.Linear(64, 64, bias=False)
            self.v_proj = nn.Linear(64, 64, bias=False)
            self.config = types.SimpleNamespace(use_cache=True)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            h = self.embed(input_ids)
            return self.q_proj(h) + self.v_proj(h)

    class _Tok:
        padding_side = "right"

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=1024):
            ids = torch.randint(1, 30, (len(texts), 8), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    model = get_peft_model(_TinyLM(), LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], bias="none"))
    rows = [{"prompt": f"calib prompt {i}"} for i in range(6)]
    subs = compute_thm_b3_sst_subspaces(model, _Tok(), rows, rank_k=4, batch_size=3, project_weights=True)
    assert len(subs) == 4

    opt = build_bakeoff_optimizer(
        model,
        optimizer_name="muon",
        lr=1e-2,
        weight_decay=0.0,
        ns_use_kernels=False,
        use_spectral_polar=True,
        nulled_subspaces=subs,
    )
    assert isinstance(opt, Muon)
    assert opt.use_spectral_polar is True
    muon_groups = getattr(opt, "_muon_param_groups", opt.param_groups)
    wired_params = {p for g in muon_groups for p in (g.get("nulled_subspaces") or {})}
    assert wired_params == set(subs.keys())

    # Subprocess live CPU Muon step (TRITON_INTERPRET=1) proving Spectral-Polar Muon eliminates ambient NS repulsion.
    probe = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch, torch.nn as nn
from peft import LoraConfig, get_peft_model
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    _install_thm_b3_sst_lora_guard,
    build_bakeoff_optimizer,
    compute_thm_b3_sst_subspaces,
)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 64)
        self.q_proj = nn.Linear(64, 64, bias=False)
    def forward(self, input_ids, attention_mask=None):
        return self.q_proj(self.embed(input_ids))

class Tok:
    padding_side = "right"
    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=1024):
        torch.manual_seed(99)
        ids = torch.randint(1, 30, (len(texts), 8), dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

def run_step(use_spectral: bool) -> float:
    torch.manual_seed(7)
    m = get_peft_model(Net(), LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj"], bias="none"))
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.25)
    rows = [{"prompt": f"p{i}"} for i in range(6)]
    subs = compute_thm_b3_sst_subspaces(m, Tok(), rows, rank_k=8, batch_size=3, project_weights=True)
    hooks = []
    if use_spectral:
        opt = build_bakeoff_optimizer(
            m, optimizer_name="muon", lr=5e-2, weight_decay=0.0, ns_use_kernels=False,
            use_spectral_polar=True, nulled_subspaces=subs,
        )
    else:
        opt = build_bakeoff_optimizer(
            m, optimizer_name="muon", lr=5e-2, weight_decay=0.0, ns_use_kernels=False,
        )
        hooks = _install_thm_b3_sst_lora_guard(m, Tok(), rows, rank_k=8, batch_size=3)
    lora_a_p = next(iter(subs.keys()))
    _, v_k = subs[lora_a_p]
    before = lora_a_p.detach().float().clone()
    # Low-rank micro-batch (2 tokens for r=16 LoRA): ambient NS repels bf16 noise back into V_k!
    torch.manual_seed(123)
    x = torch.randint(1, 30, (1, 2))
    loss = m(x).float().pow(2).mean()
    loss.backward()
    opt.step()
    for h in hooks:
        h.remove()
    delta_w = lora_a_p.detach().float() - before
    assert delta_w.norm().item() > 0.0
    return ((delta_w @ v_k).norm() / delta_w.norm()).item()

leak_spectral = run_step(use_spectral=True)
leak_ambient = run_step(use_spectral=False)
assert leak_spectral < 0.01, f"Expected bf16 Spectral-Polar Muon step leak < 0.01, got {leak_spectral:.4e}"
assert leak_ambient > 10.0 * leak_spectral, (
    f"Expected ambient NS repulsion > 10x Spectral-Polar Muon (ambient={leak_ambient:.4e}, spectral={leak_spectral:.4e})"
)
print(f"MUON_SST_STEP_LEAK spectral={leak_spectral:.6e} ambient={leak_ambient:.6e}")
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, check=False)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "MUON_SST_STEP_LEAK " in res.stdout


# ---------------------------------------------------------------------------
# 2. Turn-0 Prescriber Single-Portfolio Row & Turn-1 Coder Within-Parent LOO
# ---------------------------------------------------------------------------


def test_turn0_prescriber_single_portfolio_no_duplication_and_no_zero_cancellation() -> None:
    """Turn-0 Prescriber emits ONE portfolio row and does NOT cancel to 0 when all 3 plans beat NULL_PLAN."""
    prob = build_op_dag(seed=1001, target_arch="SM90", family="online_softcap_kl_reduction", scale_profile="small")
    p0, p1, p2 = _make_three_orthogonal_plans(prob)
    portfolio_json = json.dumps([p0.to_dict(), p1.to_dict(), p2.to_dict()], separators=(",", ":"))
    raw_port_comp = f"```json\n{portfolio_json}\n```"

    code_fast = CLEAN_TRITON_KERNEL  # 0.07 ms -> high reward
    code_null = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=512")  # 0.20 ms -> lower reward

    def _verifier(payload: dict) -> dict:
        is_fast = "BLOCK_V=1024" in payload["raw_candidate_code"]
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "candidate_timing": {"median_ms": 0.07 if is_fast else 0.20},
            "compile_timing": {"median_ms": 0.15},
            "eager_timing": {"median_ms": 1.00},
            "kernels_metadata": [{"kernel_name": "_k", "n_regs": 40, "n_spills": 0, "ptx": {"vec4_load_ratio": 1.0}}],
            "privileged_feedback": "<privileged_compiler_feedback arch='SM90'>ok</privileged_compiler_feedback>",
        }

    env = KernelForgeEnvironment(target_arch="SM90", verifier_fn=_verifier)
    try:
        collector = PrescriberCoderCollector(env, num_plans=3, coders_per_slot=1, enable_turn1=False)
        # ALL 3 plans beat NULL_PLAN with IDENTICAL reward -> previously LOO returned [0, 0, 0]!
        batch = collector.collect(
            prob,
            prescriber_generate_fn=lambda prompts: [raw_port_comp for _ in prompts],
            coder_generate_fn=lambda prompts: [
                f"```python\n{code_null if NULL_PLAN_ID in p else code_fast}\n```" for p in prompts
            ],
        )
        t0_p = [p for p in batch.prescribers if p.turn == 0]
        assert len(t0_p) == 1, f"Expected 1 Turn-0 portfolio row, got {len(t0_p)}"
        po = t0_p[0]
        assert po.completion == raw_port_comp
        assert len(json.loads(po.plan_json)) == 3
        assert po.raw_reward > float(batch.null_plan_mean_reward or 0.0)
        assert po.advantage == pytest.approx(po.raw_reward - float(batch.null_plan_mean_reward or 0.0), abs=1e-5)
        assert po.advantage > 0.0
        assert po.sdpg_gate == 1

        # Verify zero duplicate (prompt, completion) rows emitted into SDPG self-distillation dataset!
        sd_rows, _, _ = batches_to_self_distill_rows([batch], {}, num_plans=3)
        pr_rows = [r for r in sd_rows if r["role"] == "prescriber"]
        assert len(pr_rows) == 1

        # Duplicate layout families (only 1 distinct layout) MUST be blocked (sdpg_gate=0).
        dup_json = json.dumps([p0.to_dict(), p0.to_dict(), p0.to_dict()], separators=(",", ":"))
        batch_dup = collector.collect(
            prob,
            prescriber_generate_fn=lambda prompts: [f"```json\n{dup_json}\n```" for _ in prompts],
            coder_generate_fn=lambda prompts: [
                f"```python\n{code_null if NULL_PLAN_ID in p else code_fast}\n```" for p in prompts
            ],
        )
        assert len(batch_dup.prescribers) == 1
        assert batch_dup.prescribers[0].sdpg_gate == 0
    finally:
        env.close()


def test_turn1_coder_within_parent_loo_prevents_delta_r_inversion() -> None:
    """Improving a strong parent (+2.50 -> +2.65, dR=+0.15) gets adv > 0 (gate=1) even when weak parent jumps -1.0 -> -0.5."""
    prob = build_op_dag(seed=1002, target_arch="SM90", family="online_softcap_kl_reduction", scale_profile="small")

    code_parent_strong = CLEAN_TRITON_KERNEL                                             # +2.50
    code_child_strong_win = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=2048")  # +2.65 (dR = +0.15)
    code_child_strong_lose = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=512")  # +2.40 (dR = -0.10)
    code_parent_weak_ast = "def broken(:"                                                # -1.00
    code_child_weak_crash = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=256")   # -0.50 (dR = +0.50)
    code_child_weak_crash2 = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=128")  # -0.50 (dR = +0.50)

    def _verifier(payload: dict) -> dict:
        cand = payload["raw_candidate_code"]
        if "BLOCK_V=2048" in cand:
            cand_ms, corr, crashed = 0.055, True, False
        elif "BLOCK_V=1024" in cand:
            cand_ms, corr, crashed = 0.065, True, False
        elif "BLOCK_V=512" in cand:
            cand_ms, corr, crashed = 0.075, True, False
        else:
            cand_ms, corr, crashed = None, False, True
        return {
            "ast_passed": True,
            "correctness_passed": corr,
            "crashed": crashed,
            "candidate_timing": {"median_ms": cand_ms} if cand_ms is not None else None,
            "compile_timing": {"median_ms": 0.15},
            "eager_timing": {"median_ms": 1.00},
            "kernels_metadata": [{"kernel_name": "_k", "n_regs": 40, "n_spills": 0, "ptx": {"vec4_load_ratio": 1.0}}],
            "privileged_feedback": "<privileged_compiler_feedback arch='SM90'>ok</privileged_compiler_feedback>",
        }

    env = KernelForgeEnvironment(target_arch="SM90", verifier_fn=_verifier)
    try:
        # Case A: n_1 = 2 children per parent
        col2 = PrescriberCoderCollector(
            env, num_plans=0, coders_per_slot=2, enable_turn1=True, turn1_branches=2, turn1_coders_per_parent=2
        )
        t0_out = [code_parent_strong, code_parent_weak_ast]
        t1_out = [code_child_strong_win, code_child_strong_lose, code_child_weak_crash, code_child_weak_crash2]

        def _gen2(prompts: list[str]) -> list[str]:
            seq = t0_out if "[TURN: 0]" in prompts[0] else t1_out
            return [f"```python\n{c}\n```" for c in seq]

        b2 = col2.collect(prob, prescriber_generate_fn=None, coder_generate_fn=_gen2)
        t1_c2 = [c for c in b2.coders if c.turn == 1]
        assert len(t1_c2) == 4
        strong_win, strong_lose, weak_0, weak_1 = t1_c2
        # Confirm this exact scenario WOULD have inverted under cross-parent LOO (weak jump > strong improvement)!
        assert 0.0 < float(strong_win.delta_reward or 0.0) < float(weak_0.delta_reward or 0.0)
        # Under within-parent LOO, strong_win beats its sibling strong_lose -> adv > 0 & sdpg_gate == 1!
        assert strong_win.advantage > 0.0 and strong_win.sdpg_gate == 1
        assert strong_lose.advantage < 0.0 and strong_lose.sdpg_gate == 0
        assert weak_0.sdpg_gate == 0 and weak_1.sdpg_gate == 0

        # Case B: n_1 = 1 child per parent -> adv = delta_r directly!
        col1 = PrescriberCoderCollector(
            env, num_plans=0, coders_per_slot=2, enable_turn1=True, turn1_branches=2, turn1_coders_per_parent=1
        )

        def _gen1(prompts: list[str]) -> list[str]:
            seq = t0_out if "[TURN: 0]" in prompts[0] else [code_child_strong_win, code_child_weak_crash]
            return [f"```python\n{c}\n```" for c in seq]

        b1 = col1.collect(prob, prescriber_generate_fn=None, coder_generate_fn=_gen1)
        t1_c1 = [c for c in b1.coders if c.turn == 1]
        assert len(t1_c1) == 2
        assert t1_c1[0].advantage == pytest.approx(float(t1_c1[0].delta_reward or 0.0), abs=1e-6)
        assert t1_c1[0].advantage > 0.0 and t1_c1[0].sdpg_gate == 1
        assert t1_c1[1].sdpg_gate == 0
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 3. Eval Turn-1 Prompt Parity + Over-Epoching Cap + Think-Cap Jitter + Padding
# ---------------------------------------------------------------------------


def test_eval_swarm_turn1_passes_diag0_alongside_plan1() -> None:
    """eval_kernelforge.py passes diag_0 alongside parsed plan_1 into format_coder_turn1_prompt."""
    prob = build_op_dag(seed=1003, target_arch="SM90", family="online_softcap_kl_reduction", scale_profile="small")
    p0, p1, p2 = _make_three_orthogonal_plans(prob)
    portfolio = StrategistPortfolio(problem_id=prob.problem_id, target_hardware="SM90", plans=[p0, p1, p2])
    code_repaired = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=2048")

    def _verifier(payload: dict) -> dict:
        is_fixed = "BLOCK_V=2048" in payload["raw_candidate_code"]
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "candidate_timing": {"median_ms": 0.08 if is_fixed else 0.14},
            "compile_timing": {"median_ms": 0.15},
            "eager_timing": {"median_ms": 1.00},
            "kernels_metadata": [{"kernel_name": "_k", "n_regs": 64, "n_spills": 0 if is_fixed else 4}],
        }

    captured_t1_coder_prompts: list[str] = []

    def _gen(prompts: list[str]) -> list[str]:
        outs: list[str] = []
        for p in prompts:
            if "[ROLE: PRESCRIBER]" in p:
                outs.append(f"```json\n{portfolio.to_json() if '[TURN: 0]' in p else p0.to_json()}\n```")
            elif "[TURN: 0]" in p:
                outs.append(f"```python\n{CLEAN_TRITON_KERNEL}\n```")
            else:
                captured_t1_coder_prompts.append(p)
                outs.append(f"```python\n{code_repaired}\n```")
        return outs

    env = KernelForgeEnvironment(target_arch="SM90", verifier_fn=_verifier)
    try:
        rows = [{"id": prob.problem_id, "answer": prob.to_dict()}]
        summary, _ = evaluate_prescriber_coder_mode(
            env, rows, mode="swarm", generate_fn=_gen, num_plans=3, swarm_refine_turn1=True
        )
        assert summary["turn1_refine_attempted"] == 1
        assert len(captured_t1_coder_prompts) == 1
        t1_prompt = captured_t1_coder_prompts[0]
        # BOTH parsed plan_1 AND diag_0 must be present (matching environment.py:1647)!
        assert "persistent_rowsweep" in t1_prompt
        assert "<zygote_diag_60tok>" in t1_prompt
    finally:
        env.close()


def test_over_epoching_cap_and_cli_flags_and_brpo_think_cap_jitter() -> None:
    """Over-epoching cap prevents 8-row pools from training 24 steps; CLI & BRPO think-cap jitter work cleanly."""
    # Exact spec check: 8 rows, eff_batch=8, max_epochs_per_round=3 -> max_steps=3 (NOT 24!)
    assert (
        compute_round_max_steps(
            steps_per_round=24, num_train_rows=8, micro_batch_size=2, grad_accum_steps=4, max_epochs_per_round=3.0
        )
        == 3
    )
    # Tiny pool floor is 2 steps.
    assert (
        compute_round_max_steps(
            steps_per_round=24, num_train_rows=2, micro_batch_size=2, grad_accum_steps=8, max_epochs_per_round=3.0
        )
        == 2
    )
    # Large pool still respects steps_per_round ceiling.
    assert (
        compute_round_max_steps(
            steps_per_round=24, num_train_rows=200, micro_batch_size=2, grad_accum_steps=8, max_epochs_per_round=3.0
        )
        == 24
    )

    # CLI flags: --max_epochs_per_round (V4 default 2.0), --sst_calib_jsonl, --sst_general_jsonl alias, --think_cap_jitter
    args_def = bakeoff_parse_args(
        ["--train_dataset", "train.jsonl", "--num_plans", "3", "--training_think_cap", "--output_dir", "/tmp/o"]
    )
    assert args_def.max_epochs_per_round == pytest.approx(2.0)
    assert args_def.sst_calib_jsonl is None
    assert args_def.think_cap_jitter is None  # resolves to True when --training_think_cap is set

    args_custom = bakeoff_parse_args(
        [
            "--train_dataset",
            "train.jsonl",
            "--num_plans",
            "3",
            "--max_epochs_per_round",
            "2.5",
            "--sst_calib_jsonl",
            "calib_train.jsonl",
            "--no-think_cap_jitter",
            "--output_dir",
            "/tmp/o",
        ]
    )
    assert args_custom.max_epochs_per_round == pytest.approx(2.5)
    assert args_custom.sst_calib_jsonl == "calib_train.jsonl"
    assert args_custom.think_cap_jitter is False

    # BRPO think-cap jitter samples from [int(cap*0.8), cap, int(cap*1.25)] capped within max_tok - 128.
    seen = {sample_jittered_think_cap(288, 2048, random.Random(s)) for s in range(50)}
    assert seen == {int(288 * 0.8), 288, int(288 * 1.25)}
    # Tight max_tok clamps cleanly to max_tok - 128.
    seen_tight = {sample_jittered_think_cap(288, 400, random.Random(s)) for s in range(50)}
    assert all(v <= 400 - 128 for v in seen_tight)


def test_local_hf_generator_checks_max_cache_len_before_compile_padding_and_preserves_rich_history() -> None:
    """Oversized prompts skip compile-bucket padding cleanly, and raw_history never clobbers rich reasoning."""

    class _SpyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))
            self.config = types.SimpleNamespace(use_cache=True)
            self.calls: list[dict[str, Any]] = []
            self._turn = 0

        def generate(self, input_ids: torch.LongTensor, attention_mask: torch.LongTensor | None = None, **kwargs):
            self.calls.append(
                {
                    "batch_size": int(input_ids.size(0)),
                    "prompt_len": int(input_ids.size(1)),
                    "max_new_tokens": int(kwargs["max_new_tokens"]),
                    "cache_implementation": kwargs.get("cache_implementation"),
                    "compile_config": kwargs.get("compile_config"),
                }
            )
            bsz = input_ids.size(0)
            # Row 0 has rich thinking + text; Row 1 has empty thinking + identical text!
            tails = []
            for r in range(bsz):
                if (self._turn + r) % 2 == 0:
                    tails.append([30, 31, 31, 92, 93, 91, 32, 2])
                else:
                    tails.append([91, 32, 2, 0, 0, 0, 0, 0])
            self._turn += bsz
            return torch.cat([input_ids, torch.tensor(tails, dtype=torch.long)], dim=1)

    class _Tok:
        eos_token_id = 2
        pad_token_id = 0
        padding_side = "left"
        chat_template = None

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return {
                "<|content_text|>": [91],
                "<|end_message|>": [92],
                "<|message_model|>": [93],
            }.get(text, [10, 11])

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=8192):
            # Prompt width depends on whether prompt contains "OVERSIZED"
            width = 50 if any("OVERSIZED" in t for t in texts) else 10
            ids = torch.full((len(texts), width), 11, dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(self, ids, skip_special_tokens=False) -> str:
            toks = ids.tolist() if hasattr(ids, "tolist") else list(ids)
            rev = {
                91: "<|content_text|>",
                92: "<|end_message|>",
                93: "<|message_model|>",
                2: "<|content_model_end_sampling|>",
                30: "<|content_thinking|>",
                31: "deep_plan ",
                32: "same_code",
            }
            return "".join(rev.get(int(t), "") for t in toks)

    model = _SpyModel()
    gen = LocalInklingGenerator(
        model,
        _Tok(),
        batch_size=4,
        temperature=0.0,
        max_tokens_override=20,
        compile_decode_mode="default",
        compile_bucket_sizes=(4,),
        compile_prompt_bucket_sizes=(32,),
        max_cache_len=60,  # 50 + 20 = 70 > 60 (oversized -> eager), 10 + 20 = 30 <= 60 (fits -> static compile)
        compact_finished=False,
    )

    # 1. Oversized prompt (width 50 + 20 = 70 > max_cache_len=60): MUST NOT pad batch_size to 4 or prompt_len to 32!
    outs_over = gen(["OVERSIZED prompt", "OVERSIZED prompt"])
    assert outs_over == ["same_code", "same_code"]
    call_over = model.calls[-1]
    assert call_over["batch_size"] == 2
    assert call_over["prompt_len"] == 50
    assert call_over["cache_implementation"] is None
    assert call_over["compile_config"] is None

    # raw_history preserved the rich non-empty reasoning from row 0 instead of clobbering with row 1's empty reasoning!
    hist_reasoning, hist_content, _, hist_meta = gen.raw_history[("OVERSIZED prompt", "same_code")]
    assert "deep_plan" in hist_reasoning
    assert hist_content == "same_code"
    assert hist_meta == {"forced_think_cap": False}

    # 2. Normal prompt (width 10 + 20 = 30 <= max_cache_len=60): pads cleanly to prompt bucket 32 and batch bucket 4!
    gen(["normal prompt", "normal prompt"])
    call_fit = model.calls[-1]
    assert call_fit["batch_size"] == 4
    assert call_fit["prompt_len"] == 32
    assert call_fit["cache_implementation"] == "static"
    assert call_fit["compile_config"] is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
