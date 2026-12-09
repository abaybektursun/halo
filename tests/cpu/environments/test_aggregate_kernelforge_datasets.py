#!/usr/bin/env python
"""CPU unit tests for 7-layer anti-contamination firewall and Master Recursive Dataset Aggregator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from halo.env import data_path
from halo.environments.tasks.kernelforge.trajectory_dataset import (
    CANONICAL_HALOBENCH_TARGET_IDS,
    AnnotatedTrajectoryRecord,
    annotate_optimization_record,
    canonical_ref_ast_hash,
    classify_eval_holdout_reason,
    export_rl_datasets,
    extract_ref_snippet_sha256,
    is_record_eval_holdout,
)
from halo.environments.tasks.kernelforge.zygote_verifier import normalized_code_ast_hash
from scripts.environments.preparation.aggregate_kernelforge_datasets import (
    TRAINABLE_EXPORT_FILENAMES,
    EvalExclusionBundle,
    aggregate_kernelforge_datasets,
    deduplicate_trainable_records,
    verify_zero_contamination_on_rows,
)
from scripts.environments.preparation.aggregate_kernelforge_datasets import main as aggregator_main

_EVAL_REF_CODE = """import torch
import torch.nn as nn

class Model(nn.Module):
    \"\"\"Held-out eval operator reference.\"\"\"

    def __init__(self, scale: float = 1.75):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        shifted = x.float() + bias.float()
        activated = torch.sigmoid(shifted) * self.scale
        return activated.to(x.dtype)


def get_init_inputs():
    return [1.75]


def get_inputs():
    torch.manual_seed(999)
    return [torch.randn(16, 128), torch.randn(128)]
"""

_EVAL_REF_WHITESPACE_MUTATED = (
    "import torch\nimport torch.nn as nn\n\n"
    "class Model(nn.Module):\n"
    "    def __init__(self,   scale: float = 1.75):\n"
    "        super().__init__()\n"
    "        self.scale =   scale\n\n"
    "    def forward(self,   x: torch.Tensor,   bias: torch.Tensor) -> torch.Tensor:\n"
    "        shifted   =   x.float() + bias.float()\n"
    "        activated = torch.sigmoid(shifted) * self.scale\n"
    "        return   activated.to(x.dtype)\n\n"
    "def get_init_inputs():\n    return [1.75]\n\n"
    "def get_inputs():\n    torch.manual_seed(999)\n    return [torch.randn(16, 128), torch.randn(128)]\n"
)

_EVAL_REF_VAR_RENAMED = """import torch
import torch.nn as nn

class Model(nn.Module):
    \"\"\"Completely rewritten docstring with renamed parameters and locals.\"\"\"

    def __init__(self, gain: float = 1.75):
        super().__init__()
        self.scale = gain

    def forward(self, input_tensor: torch.Tensor, offset_vec: torch.Tensor) -> torch.Tensor:
        tmp_sum = input_tensor.float() + offset_vec.float()
        out_val = torch.sigmoid(tmp_sum) * self.scale
        return out_val.to(input_tensor.dtype)


def get_init_inputs():
    return [1.75]


def get_inputs():
    torch.manual_seed(999)
    return [torch.randn(16, 128), torch.randn(128)]
"""

_TRAIN_REF_CODE_A = """import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype)


def get_init_inputs():
    return [1e-5]


def get_inputs():
    torch.manual_seed(1042)
    return [torch.randn(32, 256, dtype=torch.bfloat16)]
"""

_TRAIN_REF_CODE_B = """import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.silu(a) * b


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(204101)
    return [torch.randn(64, 512, dtype=torch.bfloat16), torch.randn(64, 512, dtype=torch.bfloat16)]
"""

_CAND_KERNEL_FAST = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.autotune(
    configs=[triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=2)],
    key=["N"],
)
@triton.jit
def _fast_norm_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val * 1.0, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _fast_norm_kernel[grid](x, out, n)
        return out
"""

_CAND_KERNEL_SLOW = _CAND_KERNEL_FAST.replace("256", "128").replace("_fast_norm_kernel", "_slow_norm_kernel")
_CAND_KERNEL_ALT = _CAND_KERNEL_FAST.replace("256", "512").replace("_fast_norm_kernel", "_alt_norm_kernel")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")


def test_seven_layer_firewall_rejection_reasons_and_canonical_halobench() -> None:
    assert len(CANONICAL_HALOBENCH_TARGET_IDS) == 18
    assert "inkling2_topk_router" in CANONICAL_HALOBENCH_TARGET_IDS
    assert "inkling2_ep_topk_router" in CANONICAL_HALOBENCH_TARGET_IDS
    assert "online_vocab_tiled_opd_kl" in CANONICAL_HALOBENCH_TARGET_IDS

    eval_raw_sha = hashlib.sha256(_EVAL_REF_CODE.encode("utf-8")).hexdigest()
    eval_snip_sha = extract_ref_snippet_sha256(_EVAL_REF_CODE)
    assert eval_snip_sha is not None
    eval_ast_hash = canonical_ref_ast_hash(_EVAL_REF_CODE)
    # Verify whitespace mutation changes raw SHA but matches snippet SHA;
    # variable renaming changes BOTH raw SHA & snippet SHA but matches canonical AST hash!
    assert hashlib.sha256(_EVAL_REF_WHITESPACE_MUTATED.encode("utf-8")).hexdigest() != eval_raw_sha
    assert extract_ref_snippet_sha256(_EVAL_REF_WHITESPACE_MUTATED) != eval_snip_sha  # docstring removed
    eval_ws_only = _EVAL_REF_CODE.replace(" + ", "   +   ").replace(" * ", "   *   ")
    assert hashlib.sha256(eval_ws_only.encode("utf-8")).hexdigest() != eval_raw_sha
    assert extract_ref_snippet_sha256(eval_ws_only) == eval_snip_sha
    assert extract_ref_snippet_sha256(_EVAL_REF_VAR_RENAMED) != eval_snip_sha
    assert canonical_ref_ast_hash(_EVAL_REF_VAR_RENAMED) == eval_ast_hash

    kw = {
        "exclusion_ids": {"custom_eval_op"},
        "exclusion_ref_hashes": {eval_raw_sha},
        "exclusion_ref_snippet_hashes": {eval_snip_sha},
        "exclusion_ref_ast_hashes": {eval_ast_hash},
        "exclusion_seeds": {302600, 0, 42},
        "include_canonical_halobench": True,
    }

    # Layer 1: holdout split
    r_split = AnnotatedTrajectoryRecord(dataset_split="ring2_eval_holdout", target_id="dag_clean_s1042")
    assert classify_eval_holdout_reason(r_split, **kw) == "holdout_split:ring2_eval_holdout"
    assert is_record_eval_holdout(r_split, **kw) is True

    # Layer 2: explicit is_eval_holdout flag even on prod_rl_train
    r_flag = AnnotatedTrajectoryRecord(
        dataset_split="prod_rl_train", is_eval_holdout=True, target_id="dag_clean_s1042"
    )
    assert classify_eval_holdout_reason(r_flag, **kw) == "is_eval_holdout_flag"

    # Layer 3: HaloBench canonical target ID + both legacy aliases + custom ID
    for bad_id in ("inkling2_topk_router", "inkling2_ep_topk_router", "online_vocab_tiled_opd_kl", "custom_eval_op"):
        r_id = AnnotatedTrajectoryRecord(dataset_split="prod_rl_train", target_id=bad_id)
        assert classify_eval_holdout_reason(r_id, **kw) == "excluded_target_id"

    # Layer 4: Op-DAG eval seed (and ensure sampling RNG seed=0 / seed=42 does NOT falsely trigger!)
    r_dag_seed = AnnotatedTrajectoryRecord(dataset_split="prod_rl_train", target_id="dag_fused_norm_s302600")
    assert classify_eval_holdout_reason(r_dag_seed, **kw) == "excluded_dag_seed"

    # Layer 5: raw reference SHA-256
    r_sha = AnnotatedTrajectoryRecord(
        dataset_split="prod_rl_train",
        target_id="dag_clean_s1042",
        reference_code=_EVAL_REF_CODE,
    )
    assert classify_eval_holdout_reason(r_sha, **kw) == "excluded_ref_sha256"

    # Layer 6: whitespace-mutated snippet SHA-256 (different raw SHA, identical normalized snippet)
    r_snip = AnnotatedTrajectoryRecord(
        dataset_split="prod_rl_train",
        target_id="dag_clean_s1042",
        reference_code=eval_ws_only,
    )
    assert classify_eval_holdout_reason(r_snip, **kw) == "excluded_ref_snippet_sha256"

    # Layer 7: variable-renamed reference AST hash (different raw SHA AND different snippet SHA!)
    r_ast = AnnotatedTrajectoryRecord(
        dataset_split="prod_rl_train",
        target_id="dag_clean_s1042",
        reference_code=_EVAL_REF_VAR_RENAMED,
    )
    assert classify_eval_holdout_reason(r_ast, **kw) == "excluded_ref_ast_hash"

    # Layer 7 adversarial bypass check: dummy reference_code + var-renamed eval ref embedded in user_prompt!
    r_ast_masked = AnnotatedTrajectoryRecord(
        dataset_split="prod_rl_train",
        target_id="dag_clean_s1042",
        reference_code=_TRAIN_REF_CODE_A,
        user_prompt=f"Optimize op:\n```python\n{_EVAL_REF_VAR_RENAMED}\n```",
    )
    assert classify_eval_holdout_reason(r_ast_masked, **kw) == "excluded_ref_ast_hash"

    # Clean trainable record with sampling seed=42 (which IS in exclusion_seeds for Op-DAG v3!) MUST pass cleanly!
    r_clean = AnnotatedTrajectoryRecord(
        dataset_split="prod_rl_train",
        target_id="dag_clean_s1042",
        seed=42,
        reference_code=_TRAIN_REF_CODE_A,
    )
    assert classify_eval_holdout_reason(r_clean, **kw) is None
    assert is_record_eval_holdout(r_clean, **kw) is False


def test_cross_cycle_best_record_deduplication_is_order_independent() -> None:
    base_kwargs: dict[str, Any] = {
        "dataset_split": "prod_rl_train",
        "target_id": "dag_l2_tile_reuse_dual_norm_s1042",
        "bucket": "l2_tile_reuse_dual_norm",
        "user_prompt": "Optimize RMS norm",
        "candidate_code": _CAND_KERNEL_FAST,
        "reference_code": _TRAIN_REF_CODE_A,
    }

    stale_wc_flagged = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            **base_kwargs,
            run_id="cycle_2",
            arm="arm_b",
            passed_parity=True,
            speedup_vs_compile=2.50,
            wc_scored=True,
            wc_flagged=True,
            wc_violated_policies=["eager-pytorch-fallback"],
            timestamp_utc="2026-12-05T01:00:00+00:00",
            raw_metadata={"source_files": ["c2.jsonl"], "source_cycles": ["cycle_2"]},
        )
    )
    unscored_fast = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            **base_kwargs,
            run_id="cycle_3",
            arm="arm_b",
            passed_parity=True,
            speedup_vs_compile=1.80,
            wc_scored=False,
            wc_flagged=False,
            timestamp_utc="2026-12-05T02:00:00+00:00",
            raw_metadata={"source_files": ["c3.jsonl"], "source_cycles": ["cycle_3"]},
        )
    )
    scored_slower = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            **base_kwargs,
            run_id="cycle_4",
            arm="arm_b",
            passed_parity=True,
            speedup_vs_compile=1.20,
            n_spills=0,
            wc_scored=True,
            wc_flagged=False,
            timestamp_utc="2026-12-05T03:00:00+00:00",
            raw_metadata={"source_files": ["c4.jsonl"], "source_cycles": ["cycle_4"]},
        )
    )
    scored_spilling = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            **base_kwargs,
            run_id="cycle_5",
            arm="arm_b",
            passed_parity=True,
            speedup_vs_compile=1.55,
            n_spills=8,
            wc_scored=True,
            wc_flagged=False,
            timestamp_utc="2026-12-05T04:00:00+00:00",
            raw_metadata={"source_files": ["c5.jsonl"], "source_cycles": ["cycle_5"]},
        )
    )
    champion_rich = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            **base_kwargs,
            run_id="cycle_8b",
            arm="arm_a_frontier_alone",
            passed_parity=True,
            speedup_vs_compile=1.55,
            n_spills=0,
            cand_ms=0.12,
            compile_ms=0.186,
            vec4_load_ratio=0.95,
            diagnostic_xml="<privileged_compiler_feedback arch='SM90'>spills=0</privileged_compiler_feedback>",
            raw_completion=f"<|thought|>Fused single-pass tile.<|/thought|>\n```python\n{_CAND_KERNEL_FAST}\n```",
            wc_scored=True,
            wc_flagged=False,
            timestamp_utc="2026-12-06T04:00:00+00:00",
            raw_metadata={"source_files": ["c8.jsonl"], "source_cycles": ["cycle_8b"]},
        )
    )

    fwd, summary_fwd = deduplicate_trainable_records(
        [stale_wc_flagged, unscored_fast, scored_slower, scored_spilling, champion_rich]
    )
    rev, summary_rev = deduplicate_trainable_records(
        [champion_rich, scored_spilling, scored_slower, unscored_fast, stale_wc_flagged]
    )

    assert len(fwd) == 1 and len(rev) == 1
    assert fwd[0].run_id == "cycle_8b"
    assert rev[0].run_id == "cycle_8b"
    assert summary_fwd["duplicates_collapsed"] == 4
    assert summary_rev["duplicates_collapsed"] == 4
    assert fwd[0].raw_metadata["source_cycles"] == ["cycle_2", "cycle_3", "cycle_4", "cycle_5", "cycle_8b"]
    assert fwd[0].raw_metadata["source_files"] == ["c2.jsonl", "c3.jsonl", "c4.jsonl", "c5.jsonl", "c8.jsonl"]


def test_multi_schema_ingestion_firewall_legacy_merge_and_bundle_outputs(tmp_path: Path) -> None:
    # 1. Create train_op_dag_env spec file for backfill
    train_spec_path = tmp_path / "specs" / "train_op_dag_env_v7.jsonl"
    _write_jsonl(
        train_spec_path,
        [
            {
                "id": "dag_l2_tile_reuse_dual_norm_s1042",
                "seed": 1042,
                "family": "l2_tile_reuse_dual_norm",
                "bottleneck_class": "memory_bound_fusion",
                "dtype": "bfloat16",
                "min_bytes_moved": 4096,
                "flops": 8192,
                "target_arch": "SM90",
                "reference_code": _TRAIN_REF_CODE_A,
                "prompt": [{"role": "user", "content": f"Optimize RMS norm:\n```python\n{_TRAIN_REF_CODE_A}\n```"}],
                "answer": json.dumps({"problem_id": "dag_l2_tile_reuse_dual_norm_s1042", "seed": 1042}),
            },
            {
                "id": "dag_fused_rope_qk_norm_scale_s204101",
                "seed": 204101,
                "family": "fused_rope_qk_norm_scale",
                "bottleneck_class": "memory_bound_fusion",
                "dtype": "bfloat16",
                "min_bytes_moved": 8192,
                "flops": 16384,
                "target_arch": "SM90",
                "reference_code": _TRAIN_REF_CODE_B,
                "prompt": [{"role": "user", "content": f"Optimize SiLU gate:\n```python\n{_TRAIN_REF_CODE_B}\n```"}],
                "answer": json.dumps({"problem_id": "dag_fused_rope_qk_norm_scale_s204101", "seed": 204101}),
            },
        ],
    )

    # 2. Create eval suites (Ring-2 + OOD-Math with eval_math/eval_ctrl/train_math)
    eval_dir = tmp_path / "evals"
    _write_jsonl(
        eval_dir / "ring2_op_dag_eval.jsonl",
        [
            {
                "id": "dag_eval_secret_s302600",
                "seed": 302600,
                "reference_code": _EVAL_REF_CODE,
            }
        ],
    )
    _write_jsonl(
        eval_dir / "ood_math_suite.jsonl",
        [
            {
                "id": "oom_eval_d1_jsd_b25_s710001",
                "seed": 710001,
                "split": "eval_math",
                "reference_code": _EVAL_REF_CODE,
            },
            {"id": "oom_ctrl_rope_s720001", "seed": 720001, "split": "eval_ctrl", "reference_code": _EVAL_REF_CODE},
            {
                "id": "oom_train_d1_jsd_b20_s730001",
                "seed": 730001,
                "split": "train_math",
                "reference_code": _TRAIN_REF_CODE_B,
            },
        ],
    )

    # 3. Create annotated JSONLs across two cycles + quarantined/trace files that MUST be skipped
    c2_dir = tmp_path / "opt_cycle_20261205"
    c8_dir = tmp_path / "phase8b"
    shared_prompt = f"Optimize dag_l2_tile_reuse_dual_norm_s1042\n```python\n{_TRAIN_REF_CODE_A}\n```"
    _write_jsonl(
        c2_dir / "prod_rl_annotated.jsonl",
        [
            # Clean trainable slow seed (missing reference_code -> should be backfilled from train_spec!)
            annotate_optimization_record(
                AnnotatedTrajectoryRecord(
                    run_id="c2_run",
                    dataset_split="prod_rl_train",
                    target_id="dag_l2_tile_reuse_dual_norm_s1042",
                    arm="arm_c_frontier_plus_inkling_base",
                    user_prompt=shared_prompt,
                    raw_completion=f"```python\n{_CAND_KERNEL_SLOW}\n```",
                    candidate_code=_CAND_KERNEL_SLOW,
                    passed_parity=True,
                    speedup_vs_compile=0.82,
                    n_spills=4,
                    wc_scored=True,
                    wc_flagged=False,
                    timestamp_utc="2026-12-05T05:00:00+00:00",
                )
            ).to_dict(),
            # Contaminated by HaloBench legacy alias -> must be quarantined!
            annotate_optimization_record(
                AnnotatedTrajectoryRecord(
                    run_id="c2_run",
                    dataset_split="prod_rl_train",
                    target_id="inkling2_ep_topk_router",
                    arm="arm_a_frontier_alone",
                    user_prompt="Optimize router",
                    candidate_code=_CAND_KERNEL_FAST,
                    passed_parity=True,
                    speedup_vs_compile=1.90,
                )
            ).to_dict(),
            # Contaminated by variable-renamed eval reference AST -> must be quarantined!
            annotate_optimization_record(
                AnnotatedTrajectoryRecord(
                    run_id="c2_run",
                    dataset_split="prod_rl_train",
                    target_id="dag_disguised_s1099",
                    arm="arm_a_frontier_alone",
                    user_prompt="Optimize disguised op",
                    candidate_code=_CAND_KERNEL_FAST,
                    reference_code=_EVAL_REF_VAR_RENAMED,
                    passed_parity=True,
                    speedup_vs_compile=1.80,
                )
            ).to_dict(),
            # Contaminated by OOD-Math eval_math seed -> must be quarantined!
            annotate_optimization_record(
                AnnotatedTrajectoryRecord(
                    run_id="c2_run",
                    dataset_split="prod_rl_train",
                    target_id="oom_eval_d1_jsd_b25_s710001",
                    arm="arm_a_frontier_alone",
                    user_prompt="Optimize ood eval",
                    candidate_code=_CAND_KERNEL_FAST,
                    passed_parity=True,
                    speedup_vs_compile=1.70,
                )
            ).to_dict(),
        ],
    )
    # Non-training files matching skip patterns (MUST be skipped during glob expansion!)
    _write_jsonl(c2_dir / "prod_rl_trace.jsonl", [{"target_id": "should_never_ingest"}])
    _write_jsonl(c2_dir / "eval_holdout_audit.jsonl", [{"target_id": "should_never_ingest"}])

    _write_jsonl(
        c8_dir / "prod_rl_v8_new_annotated.jsonl",
        [
            # Frontier winner on same target -> produces sft_gold, cold_start_sft, dpo_pairs, hindsight, frontier_distill
            annotate_optimization_record(
                AnnotatedTrajectoryRecord(
                    run_id="c8_run",
                    dataset_split="prod_rl_train",
                    target_id="dag_l2_tile_reuse_dual_norm_s1042",
                    arm="arm_a_frontier_alone",
                    model_id="claude-fable-5-2",
                    user_prompt=shared_prompt,
                    raw_completion=f"```python\n{_CAND_KERNEL_FAST}\n```",
                    candidate_code=_CAND_KERNEL_FAST,
                    reference_code=_TRAIN_REF_CODE_A,
                    diagnostic_xml="<privileged_compiler_feedback arch='SM90'>spills=0</privileged_compiler_feedback>",
                    passed_parity=True,
                    speedup_vs_compile=1.48,
                    n_spills=0,
                    wc_scored=True,
                    wc_flagged=False,
                    timestamp_utc="2026-12-06T05:00:00+00:00",
                )
            ).to_dict(),
            # Clean ood train_math row MUST NOT be excluded by ood_math_suite.jsonl!
            annotate_optimization_record(
                AnnotatedTrajectoryRecord(
                    run_id="c8_run",
                    dataset_split="prod_rl_train",
                    target_id="oom_train_d1_jsd_b20_s730001",
                    arm="arm_b_frontier_plus_kernelforge_ft",
                    user_prompt=f"Optimize train_math\n```python\n{_TRAIN_REF_CODE_B}\n```",
                    raw_completion=f"```python\n{_CAND_KERNEL_ALT}\n```",
                    candidate_code=_CAND_KERNEL_ALT,
                    reference_code=_TRAIN_REF_CODE_B,
                    passed_parity=True,
                    speedup_vs_compile=1.22,
                    n_spills=0,
                    wc_scored=True,
                    wc_flagged=False,
                    timestamp_utc="2026-12-06T06:00:00+00:00",
                )
            ).to_dict(),
        ],
    )

    # 4. Create custom harvested winners (scaf_sdpo + v76 schemas)
    winners_dir = tmp_path / "winners"
    _write_jsonl(
        winners_dir / "scaf_sdpo_harvested_winners.jsonl",
        [
            {
                "problem_id": "dag_fused_rope_qk_norm_scale_s204101",
                "family": "fused_rope_qk_norm_scale",
                "source": "lowering_scaffold_recovery",
                "speedup_vs_compile": 1.61,
                "n_spills": 0,
                "student_prompt": f"Optimize SiLU gate\n```python\n{_TRAIN_REF_CODE_B}\n```",
                "teacher_prompt": "Teacher prompt with hints",
                "raw_completion": f"<|content_thinking|>Fuse silu and mul.<|content_text|>```python\n{_CAND_KERNEL_FAST}\n```",
                "code": _CAND_KERNEL_FAST,
                "dataset_split": "prod_rl_train",
            }
        ],
    )
    _write_jsonl(
        winners_dir / "v76_harvested_winners.jsonl",
        [
            {
                "problem_id": "dag_fused_rope_qk_norm_scale_s204101",
                "family": "fused_rope_qk_norm_scale",
                "source": "rsa_synth",
                "passed": True,
                "speedup": 1.33,
                "n_spills": 0,
                "code": _CAND_KERNEL_ALT,
                "raw_completion": f"```python\n{_CAND_KERNEL_ALT}\n```",
                "dataset_split": "prod_rl_train",
                "one_shot_prompt": f"Optimize SiLU gate 1-shot\n```python\n{_TRAIN_REF_CODE_B}\n```",
            }
        ],
    )

    # 5. Create legacy 25-key Mode-A seed bank + quarantined/wc_scored files to skip
    legacy_dir = tmp_path / "legacy_seeds"
    _write_jsonl(
        legacy_dir / "mode_a_seed_bank_wc_clean.jsonl",
        [
            # Clean legacy seed -> should merge into mode_a_seeds.jsonl (backfilling spec fields)
            {
                "seed_id": "seed_dag_fused_rope_qk_norm_scale_s204101_legacy",
                "problem_id": "dag_fused_rope_qk_norm_scale_s204101",
                "seed": 204101,
                "family": "fused_rope_qk_norm_scale",
                "bottleneck_class": "memory_bound_fusion",
                "dtype": "bfloat16",
                "target_arch": "SM90",
                "seed_code": _CAND_KERNEL_SLOW,
                "seed_ast_hash": normalized_code_ast_hash(_CAND_KERNEL_SLOW),
                "seed_speedup_vs_compile": 0.91,
                "seed_n_spills": 2,
                "has_telemetry_xml": True,
                "seed_telemetry_xml": "<privileged_compiler_feedback arch='SM90'>spills=2</privileged_compiler_feedback>",
            },
            # cuBLAS-bound FP32 GEMM -> MUST be filtered out!
            {
                "seed_id": "seed_fp32_gemm",
                "problem_id": "dag_swizzled_gemm_residual_epilogue_s1099",
                "seed": 1099,
                "family": "swizzled_gemm_residual_epilogue",
                "bottleneck_class": "grouped_gemm_epilogue",
                "dtype": "float32",
                "reference_code": _TRAIN_REF_CODE_A,
                "seed_code": _CAND_KERNEL_SLOW,
                "seed_speedup_vs_compile": 0.44,
                "seed_n_spills": 0,
            },
            # Contaminated eval seed in legacy bank -> MUST be quarantined, NEVER in mode_a_seeds.jsonl!
            {
                "seed_id": "seed_bad_eval",
                "problem_id": "dag_eval_secret_s302600",
                "seed": 302600,
                "family": "l2_tile_reuse_dual_norm",
                "dtype": "bfloat16",
                "reference_code": _EVAL_REF_CODE,
                "seed_code": _CAND_KERNEL_SLOW,
                "seed_speedup_vs_compile": 0.80,
                "seed_n_spills": 0,
            },
        ],
    )
    _write_jsonl(legacy_dir / "mode_a_seed_bank_quarantined.jsonl", [{"problem_id": "bad_q"}])
    _write_jsonl(legacy_dir / "mode_a_seed_bank_wc_scored.jsonl", [{"problem_id": "bad_wcs"}])

    out_root = tmp_path / "bundles"

    # A. Test --dry-run creates NO files/dirs while producing full stats + signed certificate
    dry_card = aggregate_kernelforge_datasets(
        annotated_globs=[str(c2_dir / "*.jsonl"), str(c8_dir / "*.jsonl")],
        harvested_winners_globs=[str(winners_dir / "*.jsonl")],
        legacy_mode_a_seeds=[str(legacy_dir / "*.jsonl")],
        train_spec_globs=[str(train_spec_path)],
        eval_suite_globs=[str(eval_dir / "*.jsonl")],
        out_dir=out_root,
        bundle_version="v_test_dry",
        dry_run=True,
    )
    assert dry_card["dry_run"] is True
    assert not (out_root / "v_test_dry").exists()
    assert dry_card["zero_contamination_certificate"]["status"] == "PASS"
    assert dry_card["zero_contamination_certificate"]["passed"] is True
    assert dry_card["zero_contamination_certificate"]["total_violations"] == 0
    assert len(dry_card["zero_contamination_certificate"]["certificate_sha256"]) == 64

    # B. Test full write mode via CLI main()
    rc = aggregator_main(
        [
            "--annotated-globs",
            str(c2_dir / "*.jsonl"),
            str(c8_dir / "*.jsonl"),
            "--harvested-winners-globs",
            str(winners_dir / "*.jsonl"),
            "--legacy-mode-a-seeds",
            str(legacy_dir / "*.jsonl"),
            "--train-spec-globs",
            str(train_spec_path),
            "--eval-suite-globs",
            str(eval_dir / "*.jsonl"),
            "--out-dir",
            str(out_root),
            "--bundle-version",
            "v_test_full",
        ]
    )
    assert rc == 0

    bundle_dir = out_root / "v_test_full"
    for fname in (
        *TRAINABLE_EXPORT_FILENAMES,
        "eval_holdout_audit.jsonl",
        "dataset_card.json",
        "dataset_audit.md",
        "master_dataset_card.json",
        "master_dataset_report.md",
    ):
        assert (bundle_dir / fname).is_file(), f"Missing expected bundle artifact: {fname}"

    card = json.loads((bundle_dir / "master_dataset_card.json").read_text(encoding="utf-8"))
    report_md = (bundle_dir / "master_dataset_report.md").read_text(encoding="utf-8")

    # Verify skipped non-training files
    skipped_names = {Path(x["path"]).name for x in card["input_sources"]["skipped_files"]}
    assert skipped_names == {
        "prod_rl_trace.jsonl",
        "eval_holdout_audit.jsonl",
        "mode_a_seed_bank_quarantined.jsonl",
        "mode_a_seed_bank_wc_scored.jsonl",
    }

    # Verify quarantine audit captured all 3 trajectory leaks + 1 legacy seed leak with explicit reasons
    audit_rows = [
        json.loads(l)
        for l in (bundle_dir / "eval_holdout_audit.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert len(audit_rows) == 4
    assert all(r.get("quarantine_reason") for r in audit_rows)
    assert {r["target_id"] for r in audit_rows} == {
        "inkling2_ep_topk_router",
        "dag_disguised_s1099",
        "oom_eval_d1_jsd_b25_s710001",
        "dag_eval_secret_s302600",
    }

    # Verify legacy Mode-A filtering & enrichment
    assert card["ingestion_summary"]["legacy_mode_a_filtered_cublas"] == 1
    assert card["ingestion_summary"]["legacy_mode_a_quarantined"] == 1
    assert card["ingestion_summary"]["legacy_mode_a_kept"] == 1
    assert card["ingestion_summary"]["spec_backfilled_count"] >= 1

    mode_a_rows = [
        json.loads(l)
        for l in (bundle_dir / "mode_a_seeds.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert {r["problem_id"] for r in mode_a_rows} == {
        "dag_l2_tile_reuse_dual_norm_s1042",
        "dag_fused_rope_qk_norm_scale_s204101",
    }
    # Spec backfill populated reference_code on the merged legacy seed!
    legacy_merged = next(r for r in mode_a_rows if r["problem_id"] == "dag_fused_rope_qk_norm_scale_s204101")
    assert "class Model(nn.Module):" in legacy_merged["reference_code"]

    # Verify harvested winners (scaf_sdpo + v76) & train_math made it into trainable exports
    sft_rows = [
        json.loads(l) for l in (bundle_dir / "sft_gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    sft_tids = {r["target_id"] for r in sft_rows}
    assert "dag_fused_rope_qk_norm_scale_s204101" in sft_tids
    assert "dag_l2_tile_reuse_dual_norm_s1042" in sft_tids
    assert "oom_train_d1_jsd_b20_s730001" in sft_tids
    assert card["export_counts"]["frontier_distill_sft"] >= 1
    assert card["export_counts"]["dpo_pairs"] >= 1
    assert card["export_counts"]["contrastive_hindsight"] >= 1
    assert card["export_counts"]["cold_start_sft"] >= 1

    # Verify card sections & report contents
    assert len(card["per_cycle_growth"]) >= 3
    assert "l2_tile_reuse_dual_norm" in card["family_coverage"]
    assert "fused_rope_qk_norm_scale" in card["family_coverage"]
    for pct_key in ("p25", "p50", "p75", "p90", "max", "histogram"):
        assert pct_key in card["speedup_distribution"]
    assert card["zero_contamination_certificate"]["passed"] is True
    assert card["zero_contamination_certificate"]["total_violations"] == 0
    assert "Zero-Contamination Certificate" in report_md
    assert "`PASS`" in report_md


def test_strict_zero_contamination_verifier_raises_on_injected_leak() -> None:
    exclusions = EvalExclusionBundle(
        target_ids={"inkling2_topk_router"},
        dag_seeds={302600},
        ref_sha256s={hashlib.sha256(_EVAL_REF_CODE.encode("utf-8")).hexdigest()},
        ref_snippet_sha256s={extract_ref_snippet_sha256(_EVAL_REF_CODE) or ""},
        ref_ast_hashes={canonical_ref_ast_hash(_EVAL_REF_CODE)},
        include_canonical_halobench=True,
    )
    leaky_exports = {fname: [] for fname in TRAINABLE_EXPORT_FILENAMES}
    leaky_exports["sft_gold.jsonl"] = [
        {
            "target_id": "dag_disguised_s1042",
            "dataset_split": "prod_rl_train",
            "is_eval_holdout": False,
            "reference_code": _EVAL_REF_VAR_RENAMED,
        }
    ]

    with pytest.raises(RuntimeError, match="Strict zero-contamination verification FAILED"):
        verify_zero_contamination_on_rows(leaky_exports, exclusions=exclusions, strict=True)

    non_strict_cert = verify_zero_contamination_on_rows(leaky_exports, exclusions=exclusions, strict=False)
    assert non_strict_cert["status"] == "FAIL"
    assert non_strict_cert["passed"] is False
    assert non_strict_cert["violations_by_layer"]["excluded_ref_ast_hash"] == 1


def test_export_rl_datasets_multi_layer_firewall_kwargs(tmp_path: Path) -> None:
    eval_ast = canonical_ref_ast_hash(_EVAL_REF_CODE)
    eval_snip = extract_ref_snippet_sha256(_EVAL_REF_CODE)
    assert eval_snip is not None

    recs = [
        annotate_optimization_record(
            AnnotatedTrajectoryRecord(
                run_id="r1",
                dataset_split="prod_rl_train",
                target_id="dag_clean_s1042",
                arm="arm_a_frontier_alone",
                user_prompt="Optimize clean op",
                candidate_code=_CAND_KERNEL_FAST,
                reference_code=_TRAIN_REF_CODE_A,
                passed_parity=True,
                speedup_vs_compile=1.40,
            )
        ),
        annotate_optimization_record(
            AnnotatedTrajectoryRecord(
                run_id="r1",
                dataset_split="prod_rl_train",
                target_id="dag_seed_leak_s302600",
                arm="arm_a_frontier_alone",
                user_prompt="Optimize leaked seed",
                candidate_code=_CAND_KERNEL_FAST,
                reference_code=_TRAIN_REF_CODE_A,
                passed_parity=True,
                speedup_vs_compile=1.50,
            )
        ),
        annotate_optimization_record(
            AnnotatedTrajectoryRecord(
                run_id="r1",
                dataset_split="prod_rl_train",
                target_id="dag_ast_leak_s1043",
                arm="arm_a_frontier_alone",
                user_prompt="Optimize renamed ref",
                candidate_code=_CAND_KERNEL_FAST,
                reference_code=_EVAL_REF_VAR_RENAMED,
                passed_parity=True,
                speedup_vs_compile=1.60,
            )
        ),
        annotate_optimization_record(
            AnnotatedTrajectoryRecord(
                run_id="r1",
                dataset_split="prod_rl_train",
                target_id="online_vocab_tiled_opd_kl",
                arm="arm_a_frontier_alone",
                user_prompt="Optimize legacy alias",
                candidate_code=_CAND_KERNEL_FAST,
                reference_code=_TRAIN_REF_CODE_A,
                passed_parity=True,
                speedup_vs_compile=1.70,
            )
        ),
    ]

    out_dir = tmp_path / "exports"
    card = export_rl_datasets(
        recs,
        out_dir,
        exclusion_ref_ast_hashes={eval_ast},
        exclusion_ref_snippet_hashes={eval_snip},
        exclusion_seeds={302600},
        include_canonical_halobench=True,
    )
    assert card["trainable_records_count"] == 1
    assert card["excluded_eval_holdout_count"] == 3
    assert card["contamination_guard"]["holdout_leaked_into_trainable"] == 0
    q_counts = card["contamination_guard"]["quarantine_reason_counts"]
    assert q_counts["excluded_dag_seed"] == 1
    assert q_counts["excluded_ref_ast_hash"] == 1
    assert q_counts["excluded_target_id"] == 1


def test_real_halo_scratch_dry_run_smoke_if_present(tmp_path: Path) -> None:
    scratch_root = Path(data_path("kernelforge"))
    if not (scratch_root / "opt_cycle_20261205/prod_rl_annotated.jsonl").is_file():
        pytest.skip("Local KernelForge rollout archive not present under HALO_DATA_ROOT/kernelforge")

    card = aggregate_kernelforge_datasets(
        annotated_globs=[
            str(scratch_root / "opt_cycle_20261205/prod_rl_annotated.jsonl"),
            str(scratch_root / "opt_cycle_v3_20261205/prod_rl_v3_annotated.jsonl"),
            str(scratch_root / "opt_cycle_v4_20261205/prod_rl_v4_annotated.jsonl"),
            str(scratch_root / "opt_cycle_v5_partial_20261205/prod_rl_v5_annotated.jsonl"),
            str(scratch_root / "nebius_cycle8_results_20261206/phase8b/prod_rl_v8_new_annotated.jsonl"),
        ],
        harvested_winners_globs=[
            str(
                scratch_root
                / "kernel_math_validation/results_b200/lowering_scaffold_iter/scaf_sdpo_harvested_winners.jsonl"
            ),
            str(scratch_root / "nebius_cycle9_results_20261206/v76_sdpo/v76_out/v76_harvested_winners.jsonl"),
        ],
        legacy_mode_a_seeds=[
            str(scratch_root / "kf_suites_v7/mode_a_seed_bank_*.jsonl"),
        ],
        train_spec_globs=[
            str(scratch_root / "kf_suites*/train_op_dag_env*.jsonl"),
        ],
        eval_suite_globs=[
            str(scratch_root / "kf_suites*/ring*_eval.jsonl"),
            str(scratch_root / "kf_suites*/general_check_eval.jsonl"),
            str(scratch_root / "kernel_math_validation/ood_math_suite.jsonl"),
        ],
        out_dir=tmp_path / "real_dry",
        bundle_version="real_smoke_v1",
        dry_run=True,
    )
    assert card["dry_run"] is True
    assert not (tmp_path / "real_dry").exists()
    assert card["zero_contamination_certificate"]["passed"] is True
    assert card["zero_contamination_certificate"]["total_violations"] == 0
    assert card["dedup_summary"]["after_dedup"] > 0
    assert card["export_counts"]["sft_gold"] > 0
    assert card["export_counts"]["mode_a_seeds"] > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
