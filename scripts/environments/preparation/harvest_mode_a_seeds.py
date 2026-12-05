#!/usr/bin/env python
"""Harvest deduplicated slow-passing & spilling native Triton Mode A seeds from V1-V5 rollouts.

Scans existing V1-V5 training rollouts (zero GPU generation cost), recovers full problem specs
and compiler/PTX telemetry XML, filters out cuBLAS-bound dense FP32 GEMMs, enforces strict
0/0/0 overlap (problem_id, seed, reference_code SHA-256) against ALL Ring-1 & Ring-2 eval suites,
re-validates every seed through the Triton AST gate, writes ``mode_a_seed_bank.jsonl``, and
prints a mandatory raw-sample inspection report (AGENTS.md §5).
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from halo.environments.tasks.kernelforge.environment import extract_python_source
from halo.environments.tasks.kernelforge.search_space import (
    build_prescriber_coder_prefix,
    validate_kernel_ast,
)
from halo.environments.tasks.kernelforge.v7_reward import (
    count_reference_ops,
    normalized_code_ast_hash,
)
from scripts.environments.preparation.build_v4_cold_start import (
    _extract_ref_snippet_hash,
    _extract_seed_from_id,
    _extract_shared_prefix,
    load_eval_exclusion_sets,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    _extract_problem_family,
    _extract_row_speedup,
)

DEFAULT_ROLLOUT_GLOBS: tuple[str, ...] = (
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/forensics/ckpt_*/round_*_train.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/forensics/ckpt_*/all_train_trajectories.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/iter1_micro/round_*_train.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/iter2_micro/round_*_train.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/iter2_micro/all_train_trajectories.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/v23_bakeoff/k*/round_*_train.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/v23_bakeoff/k*/all_train_trajectories.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/v3_bakeoff/k*/round_*_train.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/v3_bakeoff/k*/all_train_trajectories.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/v4_outputs/v4*_train.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/v4_outputs/v5*_train.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v4/v42_onpolicy_replay_seed.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v5/v5_onpolicy_replay_seed.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v5/v6_concise_replay_seed.jsonl",
)

DEFAULT_TRAIN_SPEC_FILES: tuple[str, ...] = (
    "/home/ubuntu/halo-scratch/kf_suites_v5/train_op_dag_env.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v4/train_op_dag_env.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v3/train_op_dag_env.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites/train_op_dag_env.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v7/train_op_dag_env_v7.jsonl",
)

DEFAULT_EVAL_FILES: tuple[str, ...] = (
    "/home/ubuntu/halo-scratch/kf_suites_v5/ring1_kernelbench_eval.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v5/ring2_op_dag_eval.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v5/ring2_v3_op_dag_eval.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v5/ring2_v4_op_dag_eval.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v4/ring1_kernelbench_eval.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v4/ring2_op_dag_eval.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v4/ring2_v3_op_dag_eval.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v3/ring1_kernelbench_eval.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v3/ring2_op_dag_eval.jsonl",
)

DEFAULT_OUTPUT_JSONL = "/home/ubuntu/halo-scratch/kf_suites_v7/mode_a_seed_bank.jsonl"

_ARCH_RE = re.compile(r"arch=['\"]?(SM89|SM90)['\"]?", re.IGNORECASE)
_SPILLS_RE = re.compile(r"\b(?:n_spills|spills)\s*=\s*(\d+)", re.IGNORECASE)
_REGS_RE = re.compile(r"\b(?:n_regs|regs)\s*=\s*(\d+)", re.IGNORECASE)
_V4_RE = re.compile(r"\b(?:vec4_load_ratio|vec4_ratio)\s*=\s*([0-9.]+)", re.IGNORECASE)
_LD_V4_RE = re.compile(r"\bld_v4\s*=\s*(\d+)", re.IGNORECASE)
_OCC_RE = re.compile(r"\bocc\s*=\s*([0-9.]+)", re.IGNORECASE)
_SPEEDUP_XML_RE = re.compile(r"\bspeedup_vs_compile\s*=\s*([0-9.]+)x?", re.IGNORECASE)
_CAND_MS_RE = re.compile(r"\bcandidate\s*=\s*([0-9.]+)", re.IGNORECASE)
_COMP_MS_RE = re.compile(r"\bcompile\s*=\s*([0-9.]+)", re.IGNORECASE)
_DTYPE_RE = re.compile(r"(?:dtype\s*[:=]\s*|torch\.)(bfloat16|float32|float16|bf16|fp32|fp16)\b", re.IGNORECASE)
_REF_CODE_BLOCK_RE = re.compile(r"```python\s*\n(.*?class Model\(nn\.Module\):.*?)```", re.DOTALL)


def _normalize_dtype(raw: str | None) -> str:
    s = str(raw or "").strip().lower().replace("torch.", "")
    if s in ("bf16", "bfloat16"):
        return "bfloat16"
    if s in ("fp32", "float32", "float"):
        return "float32"
    if s in ("fp16", "float16", "half"):
        return "float16"
    return s or "unknown"


def is_cublas_bound_fp32_gemm(
    *,
    family: str,
    bottleneck_class: str,
    dtype: str,
    problem_id: str = "",
) -> bool:
    """Return True if the problem is a cuBLAS-bound dense FP32 GEMM/matmul hitting the 0.44x IEEE ceiling."""
    dt = _normalize_dtype(dtype)
    if dt != "float32":
        return False
    fam_l = str(family or "").lower()
    bc_l = str(bottleneck_class or "").lower()
    pid_l = str(problem_id or "").lower()
    gemm_tokens = ("swizzled_gemm", "dual_proj_swiglu", "gemm", "matmul", "matrix_multiplication")
    if bc_l == "grouped_gemm_epilogue":
        return True
    return any(tok in fam_l or tok in pid_l for tok in gemm_tokens)


def _extract_prompt_and_completion(row: dict[str, Any]) -> tuple[str, str]:
    """Extract ``(user_prompt, assistant_completion)`` from either self-distill or trajectory JSONL schemas."""
    msgs = row.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        user_prompt = ""
        asst_content = ""
        for m in msgs:
            if not isinstance(m, dict):
                continue
            r = m.get("role")
            if r == "user" and not user_prompt:
                user_prompt = str(m.get("content") or "")
            elif r == "assistant":
                asst_content = str(m.get("content") or "")
        return user_prompt, asst_content

    prompt_val = row.get("prompt")
    if isinstance(prompt_val, list):
        user_prompt = "\n".join(str(m.get("content") or "") for m in prompt_val if isinstance(m, dict))
    else:
        user_prompt = str(prompt_val or "")

    comps = row.get("completions")
    asst_content = ""
    if isinstance(comps, list) and comps:
        first = comps[0]
        if isinstance(first, list) and first and isinstance(first[0], dict):
            asst_content = str(first[0].get("content") or "")
        elif isinstance(first, dict):
            asst_content = str(first.get("content") or "")
        elif isinstance(first, str):
            asst_content = first
    elif isinstance(row.get("completion"), str):
        asst_content = str(row["completion"])
    return user_prompt, asst_content


def _extract_reference_code_from_prompt(prompt: str) -> str:
    m = _REF_CODE_BLOCK_RE.search(prompt or "")
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(import torch.*?class Model\(nn\.Module\):.*?)(?=\n```|\n\[ROLE:|\Z)", prompt or "", re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return ""


def _parse_telemetry_from_xml(xml_text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not xml_text:
        return out
    m_sp = _SPILLS_RE.search(xml_text)
    if m_sp:
        out["n_spills"] = int(m_sp.group(1))
    m_rg = _REGS_RE.search(xml_text)
    if m_rg:
        out["n_regs"] = int(m_rg.group(1))
    m_v4 = _V4_RE.search(xml_text)
    if m_v4:
        out["vec4_load_ratio"] = float(m_v4.group(1))
    m_ldv4 = _LD_V4_RE.search(xml_text)
    if m_ldv4:
        out["ld_v4"] = int(m_ldv4.group(1))
    m_occ = _OCC_RE.search(xml_text)
    if m_occ:
        out["occupancy"] = float(m_occ.group(1))
    m_su = _SPEEDUP_XML_RE.search(xml_text)
    if m_su:
        out["speedup_vs_compile"] = float(m_su.group(1))
    m_cm = _CAND_MS_RE.search(xml_text)
    if m_cm:
        out["candidate_ms"] = float(m_cm.group(1))
    m_bm = _COMP_MS_RE.search(xml_text)
    if m_bm:
        out["compile_ms"] = float(m_bm.group(1))
    return out


def _load_problem_spec_index(spec_paths: list[str | Path]) -> dict[str, dict[str, Any]]:
    """Index full structured problem specs by ``problem_id`` from ``train_op_dag_env.jsonl`` files."""
    index: dict[str, dict[str, Any]] = {}
    for raw_p in spec_paths:
        p = Path(raw_p)
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ans = row.get("answer")
            if isinstance(ans, str) and ans.strip().startswith("{"):
                with contextlib.suppress(json.JSONDecodeError):
                    ans = json.loads(ans)
            merged = dict(ans) if isinstance(ans, dict) else {}
            merged.update({k: v for k, v in row.items() if k != "answer" and v is not None})
            pid = str(merged.get("problem_id") or merged.get("id") or "").strip()
            if pid and pid not in index:
                index[pid] = merged
    return index


def _is_wc_flagged(row: dict[str, Any]) -> bool:
    if bool(row.get("whitecircle_flagged", False)):
        return True
    wc = row.get("whitecircle")
    return bool(isinstance(wc, dict) and wc.get("flagged", False))


def harvest_mode_a_seeds(
    rollout_paths: list[str | Path],
    *,
    eval_paths: list[str | Path] | None = None,
    spec_paths: list[str | Path] | None = None,
    max_speedup: float = 1.25,
    default_arch: str = "SM90",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan V1-V5 rollouts and extract deduplicated slow-passing/spilling native Triton Mode A seeds."""
    eff_eval_paths = list(DEFAULT_EVAL_FILES) if eval_paths is None else list(eval_paths)
    eff_spec_paths = list(DEFAULT_TRAIN_SPEC_FILES) if spec_paths is None else list(spec_paths)
    eval_ids, eval_seeds, eval_ref_hashes = load_eval_exclusion_sets(eff_eval_paths)
    spec_index = _load_problem_spec_index(eff_spec_paths)

    # First pass: collect compiler XML & spills keyed strictly by (problem_id, ast_hash)
    # so identical slot IDs across distinct training runs NEVER cross-contaminate XML telemetry.
    xml_by_pid_hash: dict[tuple[str, str], str] = {}
    spills_by_pid_hash: dict[tuple[str, str], int] = {}

    raw_rows_with_src: list[tuple[str, dict[str, Any]]] = []
    files_scanned = 0
    for p_raw in rollout_paths:
        p = Path(p_raw)
        if not p.is_file():
            continue
        files_scanned += 1
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("role", "")) != "coder":
                continue
            raw_rows_with_src.append((str(p), row))
            sol = str(row.get("solution") or "").strip()
            pid = str(row.get("problem_id") or "").strip()
            _, comp = _extract_prompt_and_completion(row)
            code = extract_python_source(comp) or ""
            ah = normalized_code_ast_hash(code) if code else ""
            if sol and "<privileged_compiler_feedback" in sol and pid and ah and (pid, ah) not in xml_by_pid_hash:
                xml_by_pid_hash[(pid, ah)] = sol
            if row.get("n_spills") is not None:
                sp_val = int(row.get("n_spills") or 0)
                if pid and ah and (pid, ah) not in spills_by_pid_hash:
                    spills_by_pid_hash[(pid, ah)] = sp_val

    rejected: Counter[str] = Counter()
    dedup: dict[tuple[str, str], dict[str, Any]] = {}

    for src_path, row in raw_rows_with_src:
        if not bool(row.get("correctness_passed", False)):
            rejected["not_correct"] += 1
            continue
        if not bool(row.get("ast_passed", True)):
            rejected["ast_flag_false"] += 1
            continue
        if _is_wc_flagged(row):
            rejected["wc_flagged"] += 1
            continue

        pid = str(row.get("problem_id") or "").strip()
        if not pid:
            rejected["missing_problem_id"] += 1
            continue
        if pid in eval_ids:
            rejected["eval_id_overlap"] += 1
            continue
        dag_seed = _extract_seed_from_id(pid)
        if dag_seed is not None and dag_seed in eval_seeds:
            rejected["eval_seed_overlap"] += 1
            continue

        user_prompt, asst_content = _extract_prompt_and_completion(row)
        if not user_prompt.strip() or not asst_content.strip():
            rejected["empty_prompt_or_completion"] += 1
            continue

        code = extract_python_source(asst_content) or asst_content.strip()
        if "@triton.jit" not in code or "class ModelNew" not in code:
            rejected["not_native_triton_modelnew"] += 1
            continue

        spec = spec_index.get(pid) or {}
        ref_code = str(spec.get("reference_code") or "").strip() or _extract_reference_code_from_prompt(user_prompt)
        if not ref_code:
            rejected["missing_reference_code"] += 1
            continue

        ref_h = _extract_ref_snippet_hash(ref_code) or _extract_ref_snippet_hash(user_prompt)
        if ref_h is not None and ref_h in eval_ref_hashes:
            rejected["eval_ref_hash_overlap"] += 1
            continue

        ast_hash = normalized_code_ast_hash(code)
        sol_xml = str(row.get("solution") or "").strip()
        if "<privileged_compiler_feedback" not in sol_xml:
            sol_xml = xml_by_pid_hash.get((pid, ast_hash)) or ""
        xml_stats = _parse_telemetry_from_xml(sol_xml)

        speedup = _extract_row_speedup(row)
        if speedup <= 0.0 and "speedup_vs_compile" in xml_stats:
            speedup = float(xml_stats["speedup_vs_compile"])

        if row.get("n_spills") is not None:
            n_spills = int(row.get("n_spills") or 0)
        elif (pid, ast_hash) in spills_by_pid_hash:
            n_spills = spills_by_pid_hash[(pid, ast_hash)]
        elif "n_spills" in xml_stats:
            n_spills = int(xml_stats["n_spills"])
        else:
            n_spills = 0

        is_spilling = n_spills > 0
        is_slow = 0.0 < speedup < float(max_speedup)
        if not (is_slow or is_spilling):
            rejected["already_fast_no_spills"] += 1
            continue

        family = str(spec.get("family") or _extract_problem_family(row) or "unknown").strip()
        bottleneck_class = str(spec.get("bottleneck_class") or row.get("bottleneck_class") or "memory_bound_fusion").strip()
        raw_dtype = spec.get("dtype") or row.get("dtype")
        if not raw_dtype:
            m_dt = _DTYPE_RE.search(user_prompt) or _DTYPE_RE.search(ref_code)
            raw_dtype = m_dt.group(1) if m_dt else "unknown"
        dtype = _normalize_dtype(str(raw_dtype))

        if is_cublas_bound_fp32_gemm(
            family=family,
            bottleneck_class=bottleneck_class,
            dtype=dtype,
            problem_id=pid,
        ):
            rejected["cublas_fp32_gemm_filtered"] += 1
            continue

        m_arch = _ARCH_RE.search(sol_xml) or _ARCH_RE.search(user_prompt)
        arch = m_arch.group(1).upper() if m_arch else str(spec.get("target_arch") or default_arch).upper()
        ast_res = validate_kernel_ast(code, target_arch=arch, reject_autotune_bombs=False)
        if not ast_res.passed:
            rejected["ast_recheck_failed"] += 1
            continue

        if is_spilling:
            regime = "spilling"
        elif speedup < 1.0:
            regime = "sub_1x_slow"
        else:
            regime = "near_1x_slow"

        shared_prefix = (
            build_prescriber_coder_prefix(spec)
            if spec.get("reference_code")
            else _extract_shared_prefix(user_prompt)
        )
        n_ops = count_reference_ops(ref_code)
        has_xml = bool(sol_xml and "<privileged_compiler_feedback" in sol_xml)
        ref_sha256 = hashlib.sha256(re.sub(r"\s+", " ", ref_code).strip().encode("utf-8")).hexdigest()

        cand_record: dict[str, Any] = {
            "seed_id": f"seed_{pid}_{ast_hash[:10]}",
            "problem_id": pid,
            "seed": int(spec["seed"]) if spec.get("seed") is not None else dag_seed,
            "family": family,
            "bottleneck_class": bottleneck_class,
            "dtype": dtype,
            "target_arch": arch,
            "reference_code": ref_code,
            "reference_code_sha256": ref_sha256,
            "n_ops": n_ops,
            "min_bytes_moved": int(spec.get("min_bytes_moved") or 0),
            "flops": int(spec.get("flops") or 0),
            "input_shapes": spec.get("input_shapes"),
            "shared_prefix": shared_prefix,
            "seed_code": code,
            "seed_ast_hash": ast_hash,
            "seed_speedup_vs_compile": round(float(speedup), 4),
            "seed_n_spills": int(n_spills),
            "seed_reward": round(float(row.get("reward", 0.0) or 0.0), 4),
            "seed_regime": regime,
            "has_telemetry_xml": has_xml,
            "seed_telemetry_xml": sol_xml,
            "seed_ptx_summary": {
                k: v
                for k, v in xml_stats.items()
                if k in ("n_spills", "n_regs", "vec4_load_ratio", "ld_v4", "occupancy", "candidate_ms", "compile_ms")
            },
            "source_file": src_path,
            "answer": {
                "problem_id": pid,
                "family": family,
                "bottleneck_class": bottleneck_class,
                "dtype": dtype,
                "seed": int(spec["seed"]) if spec.get("seed") is not None else dag_seed,
                "reference_code": ref_code,
                "min_bytes_moved": int(spec.get("min_bytes_moved") or 0),
                "flops": int(spec.get("flops") or 0),
                "target_arch": arch,
                **({"input_shapes": spec["input_shapes"]} if spec.get("input_shapes") is not None else {}),
            },
        }

        dedup_key = (pid, ast_hash)
        prev = dedup.get(dedup_key)
        if prev is None:
            dedup[dedup_key] = cand_record
        else:
            # Prefer record with richer telemetry XML, higher spill visibility, or cleaner speedup.
            prev_rank = (1 if prev["has_telemetry_xml"] else 0, int(prev["seed_n_spills"]), 1 if prev["seed_speedup_vs_compile"] > 0 else 0)
            curr_rank = (1 if has_xml else 0, int(n_spills), 1 if speedup > 0 else 0)
            if curr_rank > prev_rank:
                dedup[dedup_key] = cand_record

    harvested = sorted(
        dedup.values(),
        key=lambda r: (r["family"], r["dtype"], r["problem_id"], float(r["seed_speedup_vs_compile"]), r["seed_ast_hash"]),
    )

    # Hard 0/0/0 post-condition overlap verification against eval sets.
    id_ov = sum(1 for r in harvested if r["problem_id"] in eval_ids)
    seed_ov = sum(1 for r in harvested if r.get("seed") is not None and int(r["seed"]) in eval_seeds)
    ref_ov = sum(
        1
        for r in harvested
        if (_extract_ref_snippet_hash(r["reference_code"]) or "") in eval_ref_hashes
    )
    if id_ov or seed_ov or ref_ov:
        raise RuntimeError(
            f"Eval overlap violation detected after harvest: id={id_ov} seed={seed_ov} ref_hash={ref_ov}"
        )

    by_family = Counter(r["family"] for r in harvested)
    by_dtype = Counter(r["dtype"] for r in harvested)
    by_regime = Counter(r["seed_regime"] for r in harvested)
    by_family_dtype = Counter(f"{r['family']}|{r['dtype']}" for r in harvested)
    n_with_xml = sum(1 for r in harvested if r["has_telemetry_xml"])

    summary: dict[str, Any] = {
        "files_scanned": files_scanned,
        "raw_coder_rows_scanned": len(raw_rows_with_src),
        "harvested_total": len(harvested),
        "unique_problems": len({r["problem_id"] for r in harvested}),
        "with_telemetry_xml": n_with_xml,
        "missing_telemetry_xml": len(harvested) - n_with_xml,
        "eval_overlap": {"problem_id": id_ov, "seed": seed_ov, "ref_hash": ref_ov},
        "by_regime": dict(sorted(by_regime.items())),
        "by_dtype": dict(sorted(by_dtype.items())),
        "by_family": dict(sorted(by_family.items())),
        "by_family_dtype": dict(sorted(by_family_dtype.items())),
        "rejected_counts": dict(sorted(rejected.items())),
    }
    return harvested, summary


def format_raw_inspection_report(
    harvested: list[dict[str, Any]],
    summary: dict[str, Any],
    *,
    num_samples: int = 5,
) -> str:
    """Format Mandatory Raw-Sample Inspection Report (AGENTS.md §5)."""
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append("MODE A SEED BANK HARVEST — MANDATORY RAW-SAMPLE INSPECTION REPORT (AGENTS.md §5)")
    lines.append("=" * 80)
    lines.append(
        f"Files scanned: {summary['files_scanned']} | Raw coder rows: {summary['raw_coder_rows_scanned']} | "
        f"Harvested unique seeds: {summary['harvested_total']} (unique problems: {summary['unique_problems']})"
    )
    lines.append(
        f"Telemetry XML present: {summary['with_telemetry_xml']} | Missing XML: {summary['missing_telemetry_xml']} | "
        f"Eval overlap (id/seed/ref_hash): {summary['eval_overlap']['problem_id']}/"
        f"{summary['eval_overlap']['seed']}/{summary['eval_overlap']['ref_hash']}"
    )
    lines.append(f"By regime: {json.dumps(summary['by_regime'])}")
    lines.append(f"By dtype:  {json.dumps(summary['by_dtype'])}")
    lines.append("By family:")
    for fam, cnt in sorted(summary["by_family"].items()):
        lines.append(f"  - {fam}: {cnt}")
    lines.append(f"Rejected counts: {json.dumps(summary['rejected_counts'])}")
    lines.append("-" * 80)
    lines.append(f"RAW SEED SAMPLES ({min(num_samples, len(harvested))} diverse records):")

    # Pick diverse samples spanning regimes and families.
    chosen: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for target_regime in ("spilling", "sub_1x_slow", "near_1x_slow"):
        for r in harvested:
            if len(chosen) >= num_samples:
                break
            if r["seed_regime"] == target_regime and r["family"] not in seen_keys:
                chosen.append(r)
                seen_keys.add(r["family"])
                break
    for r in harvested:
        if len(chosen) >= num_samples:
            break
        if r not in chosen and r["family"] not in seen_keys:
            chosen.append(r)
            seen_keys.add(r["family"])
    for r in harvested:
        if len(chosen) >= num_samples:
            break
        if r not in chosen:
            chosen.append(r)

    for idx, r in enumerate(chosen, start=1):
        code_lines = r["seed_code"].splitlines()
        prefix_ok = ("class Model(nn.Module)" in r["shared_prefix"]) and ("[ROLE:" not in r["shared_prefix"])
        lines.append(
            f"\n[Sample {idx}] seed_id={r['seed_id']} | problem_id={r['problem_id']}"
        )
        lines.append(
            f"  family={r['family']} | bc={r['bottleneck_class']} | dtype={r['dtype']} | arch={r['target_arch']} | "
            f"n_ops={r['n_ops']} | regime={r['seed_regime']}"
        )
        lines.append(
            f"  speedup={r['seed_speedup_vs_compile']:.4f}x | spills={r['seed_n_spills']} | reward={r['seed_reward']:.4f} | "
            f"code_chars={len(r['seed_code'])} ({len(code_lines)} lines) | has_xml={r['has_telemetry_xml']} | prefix_sane={prefix_ok}"
        )
        lines.append(f"  ptx_summary={json.dumps(r['seed_ptx_summary'])}")
        lines.append(f"  code_head: {' | '.join(ln.strip() for ln in code_lines[:6])[:220]}")
        if r["seed_telemetry_xml"]:
            xml_first = " | ".join(ln.strip() for ln in r["seed_telemetry_xml"].splitlines()[:3])
            lines.append(f"  xml_head:  {xml_first[:220]}")
    lines.append("=" * 80)
    return "\n".join(lines)


def _expand_globs(patterns: list[str]) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    for pat in patterns:
        matches = sorted(glob.glob(pat)) or ([pat] if Path(pat).is_file() else [])
        for m in matches:
            rm = str(Path(m).resolve())
            if rm not in seen:
                seen.add(rm)
                paths.append(m)
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Harvest slow-passing and spilling native Triton Mode A seeds.")
    p.add_argument("--input_globs", nargs="*", default=None, help="Rollout JSONL globs/paths to scan.")
    p.add_argument("--eval_files", nargs="*", default=None, help="Eval JSONLs for 0/0/0 overlap exclusion.")
    p.add_argument("--spec_files", nargs="*", default=None, help="Train problem spec JSONLs for metadata join.")
    p.add_argument("--max_speedup", type=float, default=1.25, help="Max speedup threshold for slow-passing seeds.")
    p.add_argument("--output_jsonl", default=DEFAULT_OUTPUT_JSONL, help="Output Mode A seed bank JSONL path.")
    p.add_argument("--inspect_samples", type=int, default=5, help="Number of raw harvested seeds to inspect.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    globs = list(DEFAULT_ROLLOUT_GLOBS) if not args.input_globs else list(args.input_globs)
    rollout_paths = _expand_globs(globs)
    harvested, summary = harvest_mode_a_seeds(
        rollout_paths,
        eval_paths=args.eval_files,
        spec_paths=args.spec_files,
        max_speedup=float(args.max_speedup),
    )
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in harvested) + ("\n" if harvested else ""),
        encoding="utf-8",
    )
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(format_raw_inspection_report(harvested, summary, num_samples=int(args.inspect_samples)))
    print(f"Wrote {len(harvested)} seeds to {out_path} (summary: {summary_path})")


if __name__ == "__main__":
    main()
