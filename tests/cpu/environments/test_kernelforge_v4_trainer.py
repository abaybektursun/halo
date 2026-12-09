#!/usr/bin/env python
"""CPU verification tests for KernelForge V4 algorithmic upgrades:
1. Plan-to-1Shot context distillation + 2 NULL_PLAN slots + thinking-trace hygiene + natural-EOS bonus
2. I-SDPO instance-level OPD routing + symmetric JSD (beta=0.5) + single-GPU teacher forward skip
3. Zero-extra-forward reference-anchored length-normalized DPO margin loss & gradient direction
4. Speed-filtered stratified VerifiedReplayBuffer (zero-spill, >=1.0x bootstrap eviction, <=30% cap)
5. build_v4_cold_start.py verified output & 0% overlap with Ring-1 & Ring-2 eval suites.
"""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import datasets
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizer
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.tasks.kernelforge.environment import (
    _CONCISE_CODER_DIRECTIVE,
    CODER_LOSS_WEIGHT,
    CoderOutcome,
    KernelForgeEnvironment,
    PrescriberCoderCollector,
    PrescriberCoderRolloutBatch,
    PrescriberOutcome,
    format_coder_turn0_prompt,
)
from halo.environments.tasks.kernelforge.search_space import (
    NULL_PLAN_ID,
    LayoutFamily,
    StrategistPlan,
    TileBudget,
    build_op_dag,
)
from scripts.environments.preparation.build_v4_cold_start import (
    DEFAULT_EVAL_FILES,
    DEFAULT_OUTPUT_JSONL,
    build_cold_start_rows,
    load_eval_exclusion_sets,
    synthesize_hardware_physics_reasoning,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    _P2S_HYGIENE_RE,
    VerifiedReplayBuffer,
    _KernelForgeSelfDistillCollator,
    _KernelForgeSelfDistillTrainer,
    batches_to_self_distill_rows,
    order_rows_problem_grouped,
    role_stratified_energy_is_subsample,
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


def _make_three_plans(prob: Any) -> tuple[StrategistPlan, StrategistPlan, StrategistPlan]:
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


class _TinyTok(PreTrainedTokenizer):
    def __init__(self) -> None:
        super().__init__(eos_token="<eos>", pad_token="<pad>", padding_side="right")

    @property
    def vocab_size(self) -> int:
        return 32

    def get_vocab(self) -> dict[str, int]:
        return {"<pad>": 0, "<unk>": 1, "<eos>": 2}

    def _tokenize(self, text: str, **kwargs) -> list[str]:
        return text.split()

    def _convert_token_to_id(self, token: str) -> int:
        return self.get_vocab().get(token, 1)

    def _convert_id_to_token(self, index: int) -> str:
        return {0: "<pad>", 1: "<unk>", 2: "<eos>"}.get(index, f"t{index}")

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None):
        return ()


def _build_tiny_peft_llama(seed: int = 0) -> Any:
    torch.manual_seed(seed)
    base_lm = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
    )
    peft_model = get_peft_model(
        base_lm,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM"),
    )
    # Perturb lora_B away from zero so student != frozen reference at step 0!
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.25)
    return peft_model


def _make_coder(
    *,
    prefix: str = "SHARED_PREFIX_P0",
    coder_id: str,
    slot_id: str,
    turn: int = 0,
    reward: float = 1.8,
    advantage: float = 0.8,
    sdpg_gate: int = 1,
    ast_passed: bool = True,
    correctness_passed: bool = True,
    speedup_vs_compile: float = 1.35,
    n_spills: int = 0,
    plan_json: str = '{"layout_family":"persistent_rowsweep","tile_budget":{"BLOCK_N":512,"num_warps":4}}',
    code: str = CLEAN_TRITON_KERNEL,
) -> CoderOutcome:
    is_null = slot_id == NULL_PLAN_ID
    student_prompt = (
        format_coder_turn0_prompt(prefix, None if is_null else plan_json)
        if turn == 0
        else f"{prefix}\n\n[ROLE: CODER]\n[TURN: 1]\nTurn-1 Prescription (`Plan_1`):\n```json\n{plan_json}\n```\n"
    )
    kms = [{"kernel_name": "_k", "n_spills": int(n_spills)}] if ast_passed else []
    flags = {"n_spills": int(n_spills)}
    if not is_null and plan_json:
        flags["plan_json"] = plan_json
    return CoderOutcome(
        coder_id=coder_id,
        slot_id=slot_id,
        turn=turn,
        layout_family=NULL_PLAN_ID if is_null else "persistent_rowsweep",
        norm_group=("dag_online_softcap_kl_reduction_s2001", "coder", turn),
        loss_weight=CODER_LOSS_WEIGHT,
        student_prompt=student_prompt,
        teacher_prompt=f"{prefix}\n\n<privileged_compiler_feedback arch='SM90'>speedup={speedup_vs_compile:.2f}x spills={n_spills}</privileged_compiler_feedback>\n\n[ROLE: CODER]",
        completion=f"```python\n{code}\n```",
        code=code,
        reward=reward,
        advantage=advantage,
        sdpg_gate=sdpg_gate,
        is_null_plan=is_null,
        verification={"ast_passed": ast_passed, "correctness_passed": correctness_passed, "kernels_metadata": kms},
        reward_breakdown={
            "speedup_vs_compile": speedup_vs_compile,
            "fast_1_0": correctness_passed and speedup_vs_compile >= 1.0,
            "fast_1_2": correctness_passed and speedup_vs_compile >= 1.2,
        },
        summary_flags=flags,
    )


def _make_batch(
    problem_id: str,
    coders: list[CoderOutcome],
    prescribers: list[PrescriberOutcome] | None = None,
    *,
    prefix: str = "SHARED_PREFIX_P0",
    null_best: float | None = 1.0,
) -> PrescriberCoderRolloutBatch:
    return PrescriberCoderRolloutBatch(
        problem_id=problem_id,
        shared_prefix=prefix,
        mode="prescriber_coder_sdpg",
        null_plan_mean_reward=null_best,
        null_plan_best_reward=null_best,
        compile_baseline_reward=1.2,
        best_turn0_code=coders[0].code if coders else "",
        best_turn0_reward=max((c.reward for c in coders), default=-1.0),
        diag_0="<zygote_diag_60tok>ok</zygote_diag_60tok>",
        turn1_parent_codes=[c.code for c in coders if c.turn == 0][:2],
        turn1_parent_rewards=[c.reward for c in coders if c.turn == 0][:2],
        turn0_swarm_table_xml="<privileged_swarm_table>ok</privileged_swarm_table>",
        turn1_swarm_table_xml=None,
        prescribers=prescribers or [],
        coders=coders,
        metrics={},
    )


# ---------------------------------------------------------------------------
# 1. 2 NULL_PLAN Slots + Directive + V4 CLI Defaults
# ---------------------------------------------------------------------------


def test_null_plan_coders_two_spawns_five_turn0_coders_and_cli_defaults() -> None:
    """null_plan_coders=2 spawns 5 Turn-0 coders (3 plans + 2 NULL_PLAN = 40% 1Shot) with backwards-compatible None."""
    assert "reason from hardware physics without quoting prescription tags" in _CONCISE_CODER_DIRECTIVE

    prob = build_op_dag(seed=2001, target_arch="SM90", family="online_softcap_kl_reduction", scale_profile="small")
    p0, p1, p2 = _make_three_plans(prob)
    port_comp = f"```json\n{json.dumps([p0.to_dict(), p1.to_dict(), p2.to_dict()], separators=(',', ':'))}\n```"

    def _verifier(_payload: dict) -> dict:
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "candidate_timing": {"median_ms": 0.10},
            "compile_timing": {"median_ms": 0.15},
            "eager_timing": {"median_ms": 1.00},
            "kernels_metadata": [{"kernel_name": "_k", "n_regs": 40, "n_spills": 0, "ptx": {"vec4_load_ratio": 1.0}}],
        }

    env = KernelForgeEnvironment(target_arch="SM90", verifier_fn=_verifier)
    try:
        col_v4 = PrescriberCoderCollector(env, num_plans=3, coders_per_slot=1, null_plan_coders=2, enable_turn1=False)
        batch_v4 = col_v4.collect(
            prob,
            prescriber_generate_fn=lambda prompts: [port_comp for _ in prompts],
            coder_generate_fn=lambda prompts: [f"```python\n{CLEAN_TRITON_KERNEL}\n```" for _ in prompts],
        )
        t0_coders = [c for c in batch_v4.coders if c.turn == 0]
        assert len(t0_coders) == 5
        assert [c.slot_id for c in t0_coders] == ["plan_0", "plan_1", "plan_2", NULL_PLAN_ID, NULL_PLAN_ID]
        assert sum(1 for c in t0_coders if c.is_null_plan) == 2

        # Backwards compatibility: default null_plan_coders=None spawns 3 + 1 = 4 Turn-0 coders.
        col_compat = PrescriberCoderCollector(env, num_plans=3, coders_per_slot=1, enable_turn1=False)
        batch_compat = col_compat.collect(
            prob,
            prescriber_generate_fn=lambda prompts: [port_comp for _ in prompts],
            coder_generate_fn=lambda prompts: [f"```python\n{CLEAN_TRITON_KERNEL}\n```" for _ in prompts],
        )
        assert len([c for c in batch_compat.coders if c.turn == 0]) == 4
    finally:
        env.close()

    # V4 CLI defaults
    args_k3 = bakeoff_parse_args(["--train_dataset", "t.jsonl", "--num_plans", "3", "--output_dir", "/tmp/o"])
    assert args_k3.null_plan_coders == 2
    assert args_k3.plan_to_1shot is True
    assert args_k3.isdpo_routing is True
    assert args_k3.sdpg_loss == "jensen_shannon"
    assert args_k3.sdpg_jsd_beta == pytest.approx(0.5)
    assert args_k3.dpo_margin_coef == pytest.approx(0.25)
    assert args_k3.dpo_beta == pytest.approx(2.0)
    assert args_k3.dpo_gamma == pytest.approx(0.10)
    assert args_k3.max_epochs_per_round == pytest.approx(2.0)

    args_k0 = bakeoff_parse_args(["--train_dataset", "t.jsonl", "--num_plans", "0", "--output_dir", "/tmp/o"])
    assert args_k0.null_plan_coders is None
    assert args_k0.plan_to_1shot is False

    args_off = bakeoff_parse_args(
        [
            "--train_dataset",
            "t.jsonl",
            "--num_plans",
            "3",
            "--no-plan_to_1shot",
            "--no-isdpo_routing",
            "--sdpg_loss",
            "reverse_kl",
            "--dpo_margin_coef",
            "0.0",
            "--output_dir",
            "/tmp/o",
        ]
    )
    assert args_off.plan_to_1shot is False
    assert args_off.isdpo_routing is False
    assert args_off.sdpg_loss == "reverse_kl"
    assert args_off.dpo_margin_coef == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 2. Plan-to-1Shot Context Distillation + Hygiene Branches + Natural-EOS Bonus
# ---------------------------------------------------------------------------


def test_plan_to_1shot_hygiene_branches_weights_and_natural_eos_bonus() -> None:
    """Plan-to-1Shot emits NULL_PLAN twins with Plan_j in solution, opd_weight=1.0, Branch 1 vs 2 hygiene, and +15% EOS bonus."""
    prefix = "SHARED_PREFIX_HYGIENE"
    p0_json = '{"layout_family":"persistent_rowsweep","tile_budget":{"BLOCK_N":512,"num_warps":4}}'
    p1_json = '{"layout_family":"split_k_reduction","tile_budget":{"BLOCK_N":1024,"num_warps":8}}'

    c_null = _make_coder(
        prefix=prefix,
        coder_id="t0_null",
        slot_id=NULL_PLAN_ID,
        turn=0,
        reward=1.40,
        advantage=-0.2,
        sdpg_gate=0,
        speedup_vs_compile=1.05,
    )
    # Branch 1: Turn-0 plan_0 win with clean hardware-physics reasoning + natural EOS
    c_p0_clean = _make_coder(
        prefix=prefix,
        coder_id="t0_p0_clean",
        slot_id="plan_0",
        turn=0,
        reward=2.10,
        advantage=0.9,
        sdpg_gate=1,
        speedup_vs_compile=1.45,
        plan_json=p0_json,
    )
    # Branch 2a: Turn-0 plan_1 win whose reasoning quotes "prescription"
    c_p1_dirty = _make_coder(
        prefix=prefix,
        coder_id="t0_p1_dirty",
        slot_id="plan_1",
        turn=0,
        reward=1.90,
        advantage=0.7,
        sdpg_gate=1,
        speedup_vs_compile=1.25,
        plan_json=p1_json,
        code=CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=512"),
    )
    # Branch 2b: Turn-1 rescue win -> always effort="none", reasoning=""
    c_t1_rescue = _make_coder(
        prefix=prefix,
        coder_id="t1_p0_rescue",
        slot_id="turn1_plan_0",
        turn=1,
        reward=2.05,
        advantage=0.8,
        sdpg_gate=1,
        speedup_vs_compile=1.30,
        plan_json=p0_json,
        code=CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=2048"),
    )
    # Close tie: does NOT beat null_best + 0.05 (1.42 < 1.40 + 0.05) -> NO _p2s twin!
    c_p2_tie = _make_coder(
        prefix=prefix,
        coder_id="t0_p2_tie",
        slot_id="plan_2",
        turn=0,
        reward=1.42,
        advantage=0.1,
        sdpg_gate=1,
        speedup_vs_compile=1.06,
        plan_json=p1_json,
        code=CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=256"),
    )

    raw_hist = {
        (c_p0_clean.student_prompt, c_p0_clean.completion): (
            "Coalesce unit inner stride with BLOCK_V=1024 in fp32 registers for zero spills.",
            c_p0_clean.completion,
            "<|content_thinking|>Coalesce<|end_message|><|content_text|>code<|content_model_end_sampling|>",
        ),
        (c_p1_dirty.student_prompt, c_p1_dirty.completion): (
            "Following the prescription from plan_1 with BLOCK_V=512.",
            c_p1_dirty.completion,
            "<|content_thinking|>Following<|end_message|><|content_text|>code",  # no EOS -> 1.0x bonus
        ),
        (c_t1_rescue.student_prompt, c_t1_rescue.completion): (
            "Pure hardware physics reasoning without tags, yet turn=1.",
            c_t1_rescue.completion,
            "<|content_thinking|>Pure<|end_message|><|content_text|>code<|content_model_end_sampling|>",
        ),
    }

    batch = _make_batch(
        "dag_online_softcap_kl_reduction_s2001",
        [c_null, c_p0_clean, c_p1_dirty, c_t1_rescue, c_p2_tie],
        prefix=prefix,
    )
    rows, _, stats = batches_to_self_distill_rows(
        [batch],
        raw_hist,
        num_plans=3,
        coder_effort="medium",
        plan_to_1shot=True,
        isdpo_routing=True,
    )
    by_id = {r["id"]: r for r in rows}
    assert stats["plan_to_1shot_rows"] == 3

    # Branch 1: clean Turn-0 plan_0 twin
    orig_0 = by_id["dag_online_softcap_kl_reduction_s2001_t0_p0_clean"]
    twin_0 = by_id["dag_online_softcap_kl_reduction_s2001_t0_p0_clean_p2s"]
    assert orig_0["opd_weight"] == pytest.approx(0.0)  # I-SDPO: fast zero-spill Turn-0 native
    assert twin_0["is_plan_to_1shot"] is True
    assert twin_0["opd_weight"] == pytest.approx(1.0)
    assert twin_0["messages"][1]["content"] == format_coder_turn0_prompt(prefix, plan=None)
    assert p0_json in twin_0["solution"] and "<privileged_compiler_feedback" in twin_0["solution"]
    assert twin_0["reasoning_effort"] == "medium"
    assert "Coalesce unit inner stride" in twin_0["messages"][-1]["reasoning_content"]
    # Natural-EOS bonus (+15%) applied on c_p0_clean, and twin:orig weight ratio == 0.75 / 0.50 == 1.50!
    assert orig_0["natural_eos_bonus"] == pytest.approx(1.15)
    assert twin_0["natural_eos_bonus"] == pytest.approx(1.15)
    assert (twin_0["confidence"] / orig_0["confidence"]) == pytest.approx(0.75 / 0.50, rel=1e-4)

    # Branch 2a: Turn-0 citing "prescription" / "plan_1" -> effort="none", reasoning=""
    orig_1 = by_id["dag_online_softcap_kl_reduction_s2001_t0_p1_dirty"]
    twin_1 = by_id["dag_online_softcap_kl_reduction_s2001_t0_p1_dirty_p2s"]
    assert orig_1["natural_eos_bonus"] == pytest.approx(1.0)
    assert twin_1["reasoning_effort"] == "none"
    assert "reasoning_content" not in twin_1["messages"][-1]
    assert p1_json in twin_1["solution"]
    assert twin_1["opd_weight"] == pytest.approx(1.0)

    # Branch 2b: Turn-1 rescue -> effort="none", reasoning="", native Turn-1 has opd_weight=1.0
    orig_t1 = by_id["dag_online_softcap_kl_reduction_s2001_t1_p0_rescue"]
    twin_t1 = by_id["dag_online_softcap_kl_reduction_s2001_t1_p0_rescue_p2s"]
    assert orig_t1["opd_weight"] == pytest.approx(1.0)
    assert twin_t1["reasoning_effort"] == "none"
    assert "reasoning_content" not in twin_t1["messages"][-1]

    # Close tie does NOT emit a _p2s twin
    assert "dag_online_softcap_kl_reduction_s2001_t0_p2_tie_p2s" not in by_id


# ---------------------------------------------------------------------------
# 3. I-SDPO Teacher Forward Skip + Symmetric JSD + Zero-Extra-Forward DPO Margin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_chunked", [True, False])
def test_isdpo_skips_teacher_forward_and_dpo_margin_zero_extra_forwards_and_gradient_direction(
    tmp_path: Path, use_chunked: bool
) -> None:
    """I-SDPO skips teacher backbone when opd_weights.max()==0; DPO uses 0 extra forwards & pushes winner up, loser down."""
    peft_model = _build_tiny_peft_llama(seed=17)
    tok = _TinyTok()

    # Verify _KernelForgeSelfDistillCollator carries opd_weights, sft_weights, pair_roles tensors.
    collator_stub = _KernelForgeSelfDistillCollator.__new__(_KernelForgeSelfDistillCollator)
    collator_stub.tokenizer = tok
    collator_stub.hint_template = "{solution}"
    collator_stub.confidence_field = "confidence"
    collator_stub.confidence_power = 1.0
    collator_stub.confidence_normalizer = 1.0
    ex_w = {
        "input_ids": [3, 4, 5, 6, 7],
        "labels": [-100, -100, 5, 6, 7],
        "teacher_input_ids": [8, 9, 3, 4, 5, 6, 7],
        "teacher_labels": [-100, -100, -100, -100, 5, 6, 7],
        "confidence": 1.0,
        "opd_weight": 0.0,
        "sft_weight": 1.0,
        "pair_role": 1,
    }
    ex_l = {
        "input_ids": [3, 4, 10, 11, 12],
        "labels": [-100, -100, 10, 11, 12],
        "teacher_input_ids": [8, 9, 3, 4, 10, 11, 12],
        "teacher_labels": [-100, -100, -100, -100, 10, 11, 12],
        "confidence": 0.0,
        "opd_weight": 0.0,
        "sft_weight": 0.0,
        "pair_role": -1,
    }
    collated = collator_stub([ex_w, ex_l])
    assert torch.equal(collated["opd_weights"], torch.tensor([0.0, 0.0]))
    assert torch.equal(collated["sft_weights"], torch.tensor([1.0, 0.0]))
    assert torch.equal(collated["pair_roles"], torch.tensor([1, -1], dtype=torch.long))

    # Count backbone forward calls via pre-hook on base LlamaModel.
    backbone_calls = [0]
    hook = peft_model.base_model.model.model.register_forward_pre_hook(
        lambda _mod, _inp: backbone_calls.__setitem__(0, backbone_calls[0] + 1)
    )

    dummy_collator = types.SimpleNamespace(builds_teacher_branch=True)
    dummy_ds = datasets.Dataset.from_list([{"input_ids": [3, 4, 5, 6]}])

    def _make_trainer(
        *, dpo_coef: float, ref_kl: float = 0.02, sdpg_beta: float = 1.0
    ) -> _KernelForgeSelfDistillTrainer:
        sft_cfg = SFTConfig(
            output_dir=str(tmp_path / f"t_{int(use_chunked)}_{dpo_coef}_{ref_kl}"),
            per_device_train_batch_size=2,
            max_steps=1,
            report_to="none",
            use_cpu=True,
            bf16=False,
            gradient_checkpointing=False,
            remove_unused_columns=False,
            dataset_kwargs={"skip_prepare_dataset": True},
        )
        p_cfg = ParallelismConfig(
            ep_size=1, tp_size=1, cp_size=1, pp_size=1, expert_tp_size=1, use_grouped_gemm=False, bf16_optimizer=False
        )
        return _KernelForgeSelfDistillTrainer(
            model=peft_model,
            args=sft_cfg,
            train_dataset=dummy_ds,
            processing_class=tok,
            peft_config=None,
            data_collator=dummy_collator,
            parallelism_config=p_cfg,
            moe_balancing="none",
            sdpg_loss="jensen_shannon",
            sdpg_jsd_beta=0.5,
            sdpg_temperature=1.0,
            sdpg_beta_base=sdpg_beta,
            reference_kl_coef=ref_kl,
            reference_kl_loss="unnormalized_kl",
            confidence_weight_opd=True,
            opd_exclude_eos=True,
            use_chunked_distillation_loss=use_chunked,
            dpo_margin_coef=dpo_coef,
            dpo_beta=2.0,
            dpo_gamma=0.10,
        )

    try:
        # (A) I-SDPO single-GPU skip: opd_weights=[0.0, 0.0] -> ONLY 2 backbone forwards (student + ref), 0 teacher forwards!
        trainer_nodpo = _make_trainer(dpo_coef=0.0, ref_kl=0.02, sdpg_beta=1.0)
        peft_model.train()
        backbone_calls[0] = 0
        loss_skip = trainer_nodpo.compute_loss(peft_model, {k: v.clone() for k, v in collated.items()})
        calls_nodpo_skip = backbone_calls[0]
        assert torch.isfinite(loss_skip) and loss_skip.item() > 0.0
        assert trainer_nodpo._teacher_forwards_skipped == 1
        assert trainer_nodpo._teacher_forwards_executed == 0
        assert calls_nodpo_skip == 2  # student + ref ONLY (teacher skipped!)

        # (B) Zero-extra-forward DPO proof: turning dpo_margin_coef=0.25 uses IDENTICAL backbone forward count (2)!
        trainer_dpo = _make_trainer(dpo_coef=0.25, ref_kl=0.02, sdpg_beta=1.0)
        backbone_calls[0] = 0
        loss_dpo = trainer_dpo.compute_loss(peft_model, {k: v.clone() for k, v in collated.items()})
        calls_with_dpo = backbone_calls[0]
        assert calls_with_dpo == calls_nodpo_skip == 2, (
            f"DPO added extra backbone forwards: {calls_with_dpo} vs {calls_nodpo_skip}"
        )
        assert torch.isfinite(loss_dpo) and loss_dpo.item() > 0.0
        flushed_dpo = trainer_dpo._stored_metrics["train"].flush()
        assert "dpo_loss" in flushed_dpo and flushed_dpo["dpo_loss"] > 0.0
        assert "dpo_margin_acc" in flushed_dpo and 0.0 <= flushed_dpo["dpo_margin_acc"] <= 1.0

        # (C) Active JSD OPD path: opd_weights=[1.0, 0.0] runs teacher forward (chunked reuses cached ref_rows -> 2;
        # full-logits runs student + teacher + ref -> 3).
        collated_opd = {k: v.clone() for k, v in collated.items()}
        collated_opd["opd_weights"] = torch.tensor([1.0, 0.0])
        backbone_calls[0] = 0
        loss_opd = trainer_dpo.compute_loss(peft_model, collated_opd)
        assert backbone_calls[0] == (2 if use_chunked else 3)
        assert trainer_dpo._teacher_forwards_executed == 1
        assert torch.isfinite(loss_opd) and loss_opd.item() > 0.0

        # (D) Loser row (sft_weight=0.0) NEVER receives positive SFT!
        trainer_sft_only = _make_trainer(dpo_coef=0.0, ref_kl=0.0, sdpg_beta=0.0)
        loser_only = {
            "input_ids": collated["input_ids"][1:2].clone(),
            "attention_mask": collated["attention_mask"][1:2].clone(),
            "labels": collated["labels"][1:2].clone(),
            "teacher_input_ids": collated["teacher_input_ids"][1:2].clone(),
            "teacher_attention_mask": collated["teacher_attention_mask"][1:2].clone(),
            "teacher_labels": collated["teacher_labels"][1:2].clone(),
            "confidence_weights": torch.tensor([1.0]),
            "opd_weights": torch.tensor([0.0]),
            "sft_weights": torch.tensor([0.0]),
            "pair_roles": torch.tensor([-1], dtype=torch.long),
        }
        loss_zero_sft = trainer_sft_only.compute_loss(peft_model, loser_only)
        assert loss_zero_sft.item() == pytest.approx(0.0, abs=1e-7)

        # (E) Pure DPO gradient direction check: pushes winner CE DOWN (prob UP) and loser CE UP (prob DOWN)!
        peft_grad = _build_tiny_peft_llama(seed=29)
        sft_cfg_g = SFTConfig(
            output_dir=str(tmp_path / f"grad_{int(use_chunked)}"),
            per_device_train_batch_size=2,
            max_steps=1,
            report_to="none",
            use_cpu=True,
            bf16=False,
            gradient_checkpointing=False,
            remove_unused_columns=False,
            dataset_kwargs={"skip_prepare_dataset": True},
        )
        p_cfg_g = ParallelismConfig(
            ep_size=1, tp_size=1, cp_size=1, pp_size=1, expert_tp_size=1, use_grouped_gemm=False, bf16_optimizer=False
        )
        trainer_pure_dpo = _KernelForgeSelfDistillTrainer(
            model=peft_grad,
            args=sft_cfg_g,
            train_dataset=dummy_ds,
            processing_class=tok,
            peft_config=None,
            data_collator=dummy_collator,
            parallelism_config=p_cfg_g,
            moe_balancing="none",
            sdpg_loss="jensen_shannon",
            sdpg_jsd_beta=0.5,
            sdpg_temperature=1.0,
            sdpg_beta_base=0.0,
            reference_kl_coef=0.0,
            reference_kl_loss="unnormalized_kl",
            confidence_weight_opd=True,
            opd_exclude_eos=True,
            use_chunked_distillation_loss=use_chunked,
            dpo_margin_coef=1.0,
            dpo_beta=2.0,
            dpo_gamma=0.10,
        )

        def _seq_ce(m: Any, ids: torch.Tensor, lbls: torch.Tensor) -> float:
            with torch.no_grad():
                logits = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
                shift_l = logits[:, :-1, :].float()
                shift_y = lbls[:, 1:]
                ce = torch.nn.functional.cross_entropy(
                    shift_l.reshape(-1, shift_l.size(-1)), shift_y.reshape(-1), ignore_index=-100, reduction="mean"
                )
                return float(ce.item())

        ce_w_before = _seq_ce(peft_grad, collated["input_ids"][0:1], collated["labels"][0:1])
        ce_l_before = _seq_ce(peft_grad, collated["input_ids"][1:2], collated["labels"][1:2])

        pure_dpo_batch = {k: v.clone() for k, v in collated.items()}
        pure_dpo_batch["sft_weights"] = torch.tensor([0.0, 0.0])  # isolate pure DPO gradient!
        peft_grad.train()
        peft_grad.zero_grad()
        loss_pure = trainer_pure_dpo.compute_loss(peft_grad, pure_dpo_batch)
        assert torch.isfinite(loss_pure) and loss_pure.item() > 0.0
        loss_pure.backward()
        with torch.no_grad():
            for p in peft_grad.parameters():
                if p.requires_grad and p.grad is not None:
                    p.add_(p.grad, alpha=-0.2)

        ce_w_after = _seq_ce(peft_grad, collated["input_ids"][0:1], collated["labels"][0:1])
        ce_l_after = _seq_ce(peft_grad, collated["input_ids"][1:2], collated["labels"][1:2])
        assert ce_w_after < ce_w_before, f"Expected DPO to push winner CE down: {ce_w_before} -> {ce_w_after}"
        assert ce_l_after > ce_l_before, f"Expected DPO to push loser CE up: {ce_l_before} -> {ce_l_after}"
    finally:
        hook.remove()


def test_dpo_pairing_and_problem_grouped_ordering() -> None:
    """Fast zero-spill winner + slow/spilling loser pair consecutively as size-2 block with sft_weight=0, opd_weight=0 on loser."""
    c_win = _make_coder(
        coder_id="t0_win",
        slot_id="plan_0",
        reward=2.0,
        advantage=1.0,
        sdpg_gate=1,
        speedup_vs_compile=1.35,
        n_spills=0,
    )
    c_slow = _make_coder(
        coder_id="t0_slow",
        slot_id="plan_1",
        reward=0.6,
        advantage=-0.8,
        sdpg_gate=0,
        speedup_vs_compile=0.72,
        n_spills=0,
        code=CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=256"),
    )
    c_spill = _make_coder(
        coder_id="t0_spill",
        slot_id="plan_2",
        reward=1.1,
        advantage=-0.2,
        sdpg_gate=0,
        speedup_vs_compile=0.90,
        n_spills=4,
        code=CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=512"),
    )
    batch = _make_batch("dag_online_softcap_kl_reduction_s2010", [c_win, c_slow, c_spill])
    rows, _, stats = batches_to_self_distill_rows(
        [batch], {}, num_plans=3, plan_to_1shot=False, isdpo_routing=True, enable_dpo_pairs=True
    )
    assert stats["dpo_pairs_created"] == 1
    winners = [r for r in rows if r.get("pair_role") == 1]
    losers = [r for r in rows if r.get("pair_role") == -1]
    assert len(winners) == 1 and len(losers) == 1
    assert losers[0]["sft_weight"] == 0.0
    assert losers[0]["opd_weight"] == 0.0
    assert losers[0]["confidence"] == 0.0

    # order_rows_problem_grouped places [row_w, row_l] consecutively in the same size-2 micro-batch!
    extra = [
        {
            "id": f"e_{i}",
            "problem_id": f"p_{i}",
            "role": "coder",
            "turn": 0,
            "pair_role": 0,
            "advantage": 0.5,
            "confidence": 0.5,
        }
        for i in range(6)
    ]
    ordered = order_rows_problem_grouped(extra + rows, micro_batch_size=2, seed=42)
    w_pos = next(i for i, r in enumerate(ordered) if r.get("pair_role") == 1)
    assert w_pos % 2 == 0
    assert ordered[w_pos + 1]["pair_role"] == -1
    assert ordered[w_pos]["dpo_pair_id"] == ordered[w_pos + 1]["dpo_pair_id"]

    # Energy-IS subsampling keeps the paired loser attached whenever its winner survives (never orphans a loser).
    many = [
        {
            "id": f"m_{i}",
            "problem_id": f"pm_{i}",
            "role": "coder",
            "turn": 0,
            "pair_role": 0,
            "advantage": 0.01,
            "confidence": 0.5,
        }
        for i in range(20)
    ]
    kept, _ = role_stratified_energy_is_subsample(many + rows, keep_frac=0.5, seed=7)
    kept_w = [r for r in kept if r.get("pair_role") == 1]
    kept_l = [r for r in kept if r.get("pair_role") == -1]
    assert len(kept_w) == len(kept_l) == 1


# ---------------------------------------------------------------------------
# 4. VerifiedReplayBuffer
# ---------------------------------------------------------------------------


def test_verified_replay_buffer_gating_eviction_dedup_and_stratified_cap() -> None:
    """VerifiedReplayBuffer enforces n_spills==0, >=1.0x bootstrap eviction, dedup, <=30% cap, and inverse-family priority."""
    buf = VerifiedReplayBuffer()

    def _row(
        pid: str,
        speedup: float,
        *,
        spills: int = 0,
        corr: bool = True,
        wc: bool = False,
        p2s: bool = False,
        turn: int = 0,
        pair_role: int = 0,
    ) -> dict[str, Any]:
        return {
            "id": f"{pid}_{speedup:.2f}_{int(p2s)}",
            "problem_id": pid,
            "role": "coder",
            "turn": turn,
            "is_plan_to_1shot": p2s,
            "correctness_passed": corr,
            "ast_passed": True,
            "whitecircle_flagged": wc,
            "n_spills": spills,
            "speedup_vs_compile": speedup,
            "pair_role": pair_role,
            "sft_weight": 0.0 if pair_role == -1 else 1.0,
            "opd_weight": 1.0,
        }

    # Strict admission rejects spills > 0, failed correctness, WC-flagged, <0.85x, and DPO losers.
    assert buf.add(_row("dag_online_softcap_kl_reduction_s1", 1.5, spills=1)) is False
    assert buf.add(_row("dag_online_softcap_kl_reduction_s1", 1.5, corr=False)) is False
    assert buf.add(_row("dag_online_softcap_kl_reduction_s1", 1.5, wc=True)) is False
    assert buf.add(_row("dag_online_softcap_kl_reduction_s1", 0.80)) is False
    assert buf.add(_row("dag_online_softcap_kl_reduction_s1", 1.5, pair_role=-1)) is False
    assert len(buf) == 0

    # Per-family bootstrap (>=0.85x) admitted while family has 0 entries >=1.0x, then auto-evicted once >=1.0x arrives!
    assert buf.add(_row("dag_dynamic_shortconv_gated_fuse_s1", 0.90)) is True
    assert len(buf) == 1
    assert buf.add(_row("dag_dynamic_shortconv_gated_fuse_s2", 1.15)) is True
    assert len(buf) == 1  # bootstrap entry s1 auto-evicted!
    assert buf.entries()[0]["problem_id"] == "dag_dynamic_shortconv_gated_fuse_s2"
    # Subsequent sub-1.0x entry for same family is now rejected!
    assert buf.add(_row("dag_dynamic_shortconv_gated_fuse_s3", 0.92)) is False

    # Deduplication by (problem_id, role, turn, is_plan_to_1shot) keeps highest speedup.
    assert buf.add(_row("dag_dynamic_shortconv_gated_fuse_s2", 1.10)) is False  # lower speedup ignored
    assert buf.add(_row("dag_dynamic_shortconv_gated_fuse_s2", 1.45)) is True  # higher speedup replaces
    assert len(buf) == 1 and buf.entries()[0]["speedup_vs_compile"] == pytest.approx(1.45)
    # Different is_plan_to_1shot flag gets its own slot!
    assert buf.add(_row("dag_dynamic_shortconv_gated_fuse_s2", 1.45, p2s=True)) is True
    assert len(buf) == 2

    # Populate two families: 6 entries in crowded family A, 6 entries in rare family B (same speedup 1.20x).
    for i in range(6):
        buf.add(_row(f"dag_grouped_segmented_reduction_s{10 + i}", 1.20))
        buf.add(_row(f"dag_fused_rope_qk_norm_scale_s{10 + i}", 1.20))

    # Current round has 10 rows ALL from family A (grouped_segmented_reduction):
    # cap = floor(0.30 * 10) = 3, and rare family B / shortconv should be sampled much more often than crowded family A!
    curr_rows = [_row(f"dag_grouped_segmented_reduction_s{100 + i}", 1.10) for i in range(10)]
    rare_hits = 0
    crowded_hits = 0
    for s in range(30):
        sampled = buf.sample(curr_rows, max_fraction=0.30, seed=s)
        assert len(sampled) <= 3
        for r in sampled:
            if r["is_plan_to_1shot"]:
                assert r["opd_weight"] == pytest.approx(1.0)
            else:
                assert r["opd_weight"] == pytest.approx(0.0)
            if "grouped_segmented_reduction" in r["problem_id"]:
                crowded_hits += 1
            else:
                rare_hits += 1
    assert rare_hits > 3 * crowded_hits


# ---------------------------------------------------------------------------
# 5. build_v4_cold_start.py Output Verification (0% Ring-1 & Ring-2 Overlap)
# ---------------------------------------------------------------------------


def test_build_v4_cold_start_synthetic_zero_overlap_and_clean_physics_reasoning(tmp_path: Path) -> None:
    """build_cold_start_rows enforces 0% Ring-1/Ring-2 overlap, strict filtering, NULL_PLAN prompts, and <120-tok physics reasoning."""
    # Deterministic hardware-physics synthesizer check (always runs with zero external cache).
    syn = synthesize_hardware_physics_reasoning(CLEAN_TRITON_KERNEL, family="online_softcap_kl_reduction", arch="SM90")
    assert len(syn) <= 420 and _P2S_HYGIENE_RE.search(syn) is None and "SM90" in syn

    eval_path = tmp_path / "ring2_op_dag_eval.jsonl"
    eval_path.write_text(
        json.dumps(
            {
                "id": "dag_online_softcap_kl_reduction_s9901",
                "problem_id": "dag_online_softcap_kl_reduction_s9901",
                "answer": {"problem_id": "dag_online_softcap_kl_reduction_s9901", "seed": 9901},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def _raw_row(
        pid: str,
        *,
        speedup: float = 1.35,
        n_spills: int = 0,
        corr: bool = True,
        wc: bool = False,
        pair_role: int = 0,
        sft_weight: float = 1.0,
    ) -> dict[str, Any]:
        return {
            "id": f"{pid}_t0_p0",
            "problem_id": pid,
            "role": "coder",
            "correctness_passed": corr,
            "ast_passed": True,
            "whitecircle_flagged": wc,
            "n_spills": n_spills,
            "speedup_vs_compile": speedup,
            "pair_role": pair_role,
            "sft_weight": sft_weight,
            "messages": [
                {"role": "system", "content": "sys"},
                {
                    "role": "user",
                    "content": f"SHARED_PREFIX_{pid}\n\n[ROLE: CODER]\n[PRESCRIPTION: plan_0]\nWrite kernel.",
                },
                {"role": "assistant", "content": f"```python\n{CLEAN_TRITON_KERNEL}\n```"},
            ],
        }

    in_path = tmp_path / "round_0_train.jsonl"
    raw_rows = [
        _raw_row("dag_online_softcap_kl_reduction_s9901", speedup=1.80),  # leaked eval ID/seed -> MUST drop
        _raw_row("dag_online_softcap_kl_reduction_s3001", speedup=1.40, n_spills=2),  # spills -> MUST drop
        _raw_row("dag_online_softcap_kl_reduction_s3002", speedup=0.95),  # < 1.0x -> MUST drop
        _raw_row("dag_online_softcap_kl_reduction_s3003", speedup=1.40, wc=True),  # WC flagged -> MUST drop
        _raw_row("dag_online_softcap_kl_reduction_s3004", speedup=1.40, pair_role=-1, sft_weight=0.0),  # loser -> drop
        _raw_row("dag_online_softcap_kl_reduction_s3010", speedup=1.35),  # clean keep
        _raw_row("dag_grouped_segmented_reduction_s3011", speedup=1.25),  # clean keep
    ]
    in_path.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")

    rows, stats = build_cold_start_rows([in_path], eval_paths=[eval_path], default_arch="SM90")
    assert stats["output_rows"] == 2
    assert stats["eval_overlap_ids"] == 0
    assert stats["eval_overlap_seeds"] == 0
    assert {r["problem_id"] for r in rows} == {
        "dag_online_softcap_kl_reduction_s3010",
        "dag_grouped_segmented_reduction_s3011",
    }

    eval_ids, eval_seeds, _ = load_eval_exclusion_sets([eval_path])
    for r in rows:
        assert r["role"] == "coder"
        assert r["correctness_passed"] is True
        assert r["ast_passed"] is True
        assert r["whitecircle_flagged"] is False
        assert int(r["n_spills"]) == 0
        assert float(r["speedup_vs_compile"]) >= 1.0
        assert float(r["opd_weight"]) == pytest.approx(0.0)
        assert float(r["sft_weight"]) == pytest.approx(1.0)
        assert int(r["pair_role"]) == 0
        assert f"[PRESCRIPTION: {NULL_PLAN_ID}]" in r["messages"][1]["content"]
        reasoning = r["messages"][-1]["reasoning_content"]
        assert 20 < len(reasoning) <= 420
        assert _P2S_HYGIENE_RE.search(reasoning) is None
        assert r["problem_id"] not in eval_ids
        seed_str = r["problem_id"].rsplit("_s", 1)[-1]
        if seed_str.isdigit():
            assert int(seed_str) not in eval_seeds
        assert r["reasoning_effort"] == "minimal"


def test_build_v4_cold_start_verified_jsonl_zero_overlap_and_clean_physics_reasoning() -> None:
    """When optional local cache v4_cold_start_verified.jsonl is present, verify 0% eval overlap and clean physics reasoning."""
    out_path = Path(DEFAULT_OUTPUT_JSONL)
    if not out_path.is_file():
        pytest.skip(f"Optional local cold-start cache JSONL not present at {out_path}")
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 60

    eval_ids, eval_seeds, _ = load_eval_exclusion_sets(list(DEFAULT_EVAL_FILES))
    if not eval_ids:
        pytest.skip("Optional local Ring-1/Ring-2 eval suites not present under HALO_DATA_ROOT")

    families: set[str] = set()
    for r in rows:
        assert r["role"] == "coder"
        assert r["correctness_passed"] is True
        assert r["ast_passed"] is True
        assert r["whitecircle_flagged"] is False
        assert int(r["n_spills"]) == 0
        assert float(r["speedup_vs_compile"]) >= 1.0
        assert float(r["opd_weight"]) == pytest.approx(0.0)
        assert float(r["sft_weight"]) == pytest.approx(1.0)
        assert int(r["pair_role"]) == 0
        assert f"[PRESCRIPTION: {NULL_PLAN_ID}]" in r["messages"][1]["content"]

        reasoning = r["messages"][-1]["reasoning_content"]
        assert 20 < len(reasoning) <= 420  # strictly < 120 tokens
        assert _P2S_HYGIENE_RE.search(reasoning) is None

        # Strict 0% overlap with Ring-1 & Ring-2 eval suites!
        assert r["problem_id"] not in eval_ids
        seed_str = r["problem_id"].rsplit("_s", 1)[-1]
        if seed_str.isdigit():
            assert int(seed_str) not in eval_seeds
        assert r["reasoning_effort"] == "minimal"
        families.add(r["family"])

    assert len(families) >= 6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
