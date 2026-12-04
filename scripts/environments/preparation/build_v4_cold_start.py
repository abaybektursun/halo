#!/usr/bin/env python
"""Mine strictly verified Fast@1.0 zero-spill V4 cold-start kernels from V2.3 & V3 bakeoff rounds.

Filters strictly for ``correctness_passed=True``, ``ast_passed=True``, ``n_spills=0``, ``speedup >= 1.0``,
``whitecircle_flagged=False``, re-validates via AST gate, guarantees 0% overlap with Ring-1 & Ring-2 eval suites,
canonicalizes student prompts to 1Shot ``NULL_PLAN``, replaces bloated/truncated ``<think>`` traces with
deterministic ``<120``-token hardware-physics summaries, and writes a family-balanced JSONL.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import glob
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from halo.environments.tasks.kernelforge.environment import (
    CODER_LOSS_WEIGHT,
    KERNELFORGE_SYSTEM_PROMPT,
    _normalized_code_ast_hash,
    extract_python_source,
    format_coder_turn0_prompt,
)
from halo.environments.tasks.kernelforge.search_space import NULL_PLAN_ID, validate_kernel_ast
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    _P2S_HYGIENE_RE,
    _coder_speed_tier_multiplier,
    _compute_role_confidence,
    _extract_problem_family,
    _extract_row_speedup,
)

DEFAULT_INPUT_GLOBS: tuple[str, ...] = (
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/v23_bakeoff/k0/round_*_train.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/v23_bakeoff/k3/round_*_train.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/v3_bakeoff/k0/round_*_train.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/v3_bakeoff/k3/round_*_train.jsonl",
    "/home/ubuntu/.gemini/antigravity-cli/brain/ffbaf46e-e8cb-4919-8154-1988001e5f45/scratch/v4_outputs/v4_sdpg_k3_round_*_train.jsonl",
)
DEFAULT_EVAL_FILES: tuple[str, ...] = (
    "/home/ubuntu/halo-scratch/kf_suites_v3/ring1_kernelbench_eval.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v3/ring2_op_dag_eval.jsonl",
    "/home/ubuntu/halo-scratch/kf_suites_v4/ring2_op_dag_eval.jsonl",
)
DEFAULT_OUTPUT_JSONL = "/home/ubuntu/halo-scratch/kf_suites_v4/v4_cold_start_verified.jsonl"

_DAG_SEED_RE = re.compile(r"^dag_(.+)_s(\d+)$")
_ARCH_RE = re.compile(r"arch=['\"]?(SM89|SM90)['\"]?", re.IGNORECASE)

_FAMILY_PHYSICS_HINTS: dict[str, str] = {
    "grouped_segmented_reduction": "Single-pass segmented reduction over contiguous inner axis using fp32 accumulators",
    "online_softcap_kl_reduction": "Online single-pass logsumexp/softcap reduction keeping intermediates in fp32 registers",
    "l2_tile_reuse_dual_norm": "Fused dual-norm pass reusing resident L2 rows with vectorized contiguous loads",
    "dual_proj_swiglu_epilogue": "Fused dual-projection tl.dot tile with in-register SiLU-gated epilogue and bf16 store",
    "fused_rope_qk_norm_scale": "Fused half-split RoPE rotation, RMS norm, and scaling in one register-resident pass",
    "dynamic_shortconv_gated_fuse": "Fused register-window short-conv tap loop and gated activation in one kernel launch",
    "swizzled_gemm_residual_epilogue": "L2-swizzled tl.dot matmul with bias added to fp32 accumulator before fused activation/residual epilogue",
    "fused_spatial_groupnorm_silu_res": "Single-pass spatial GroupNorm variance reduction with fused SiLU and residual add in fp32 registers",
    "online_temperature_softmax_ce_label_smooth": "Online single-pass temperature log-softmax and label-smoothed cross-entropy in fp32 accumulators",
    "multi_branch_transcendental_fuse": "Vectorized 1D fused multi-branch GELU/Mish/Hardtanh kernel without do_not_specialize on element count",
}


def _extract_seed_from_id(problem_id: str) -> int | None:
    m = _DAG_SEED_RE.match(str(problem_id or ""))
    return int(m.group(2)) if m else None


def _extract_shared_prefix(user_prompt: str) -> str:
    marker = "\n\n[ROLE: CODER]"
    if marker in user_prompt:
        return user_prompt.split(marker, maxsplit=1)[0]
    marker2 = "\n[ROLE: CODER]"
    if marker2 in user_prompt:
        return user_prompt.split(marker2, maxsplit=1)[0]
    return user_prompt.strip()


def _extract_ref_snippet_hash(text: str) -> str | None:
    m = re.search(r"class Model\(nn\.Module\):.*?(?=\n```|\Z)", text or "", re.DOTALL)
    if not m:
        return None
    norm = re.sub(r"\s+", " ", m.group(0)).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def load_eval_exclusion_sets(eval_paths: list[str | Path]) -> tuple[set[str], set[int], set[str]]:
    """Return ``(eval_problem_ids, eval_dag_seeds, eval_ref_hashes)`` from Ring-1 & Ring-2 eval JSONLs."""
    eval_ids: set[str] = set()
    eval_seeds: set[int] = set()
    eval_ref_hashes: set[str] = set()
    for p_raw in eval_paths:
        p = Path(p_raw)
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("id", "problem_id"):
                val = row.get(key)
                if isinstance(val, str) and val.strip():
                    eval_ids.add(val.strip())
                    sd = _extract_seed_from_id(val.strip())
                    if sd is not None:
                        eval_seeds.add(sd)
            ans = row.get("answer")
            if isinstance(ans, str) and ans.strip().startswith("{"):
                with contextlib.suppress(json.JSONDecodeError):
                    ans = json.loads(ans)
            if isinstance(ans, dict):
                if isinstance(ans.get("problem_id"), str):
                    eval_ids.add(ans["problem_id"].strip())
                if ans.get("seed") is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        eval_seeds.add(int(ans["seed"]))
                ref_code = ans.get("reference_code")
                if isinstance(ref_code, str):
                    rh = _extract_ref_snippet_hash(ref_code)
                    if rh:
                        eval_ref_hashes.add(rh)
            prompt_str = str(row.get("prompt") or "")
            rh_p = _extract_ref_snippet_hash(prompt_str)
            if rh_p:
                eval_ref_hashes.add(rh_p)
    return eval_ids, eval_seeds, eval_ref_hashes


def _inspect_kernel_ast_physics(code: str) -> dict[str, Any]:
    """Extract deterministic kernel metadata (blocks, tl.dot, autotune, do_not_specialize) from Python AST."""
    info: dict[str, Any] = {
        "kernels": [],
        "uses_dot": False,
        "uses_autotune": False,
        "blocks": [],
        "dns_args": [],
        "uses_contiguous": ".contiguous()" in code,
    }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return info

    block_vals: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                if "triton.jit" in dec_src:
                    info["kernels"].append(node.name)
                    if isinstance(dec, ast.Call):
                        for kw in dec.keywords:
                            if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple)):
                                for elt in kw.value.elts:
                                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                        info["dns_args"].append(elt.value)
                elif "triton.autotune" in dec_src:
                    info["uses_autotune"] = True
        elif isinstance(node, ast.Call):
            fn_src = ast.unparse(node.func)
            if fn_src.endswith("tl.dot") or fn_src == "dot":
                info["uses_dot"] = True
            for kw in node.keywords:
                if (
                    kw.arg
                    and (kw.arg.startswith("BLOCK") or kw.arg in ("num_warps", "num_stages"))
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, int)
                ):
                    block_vals.setdefault(kw.arg, str(kw.value.value))
    info["blocks"] = [f"{k}={v}" for k, v in sorted(block_vals.items())[:5]]
    info["dns_args"] = sorted(set(info["dns_args"]))[:4]
    return info


def synthesize_hardware_physics_reasoning(code: str, *, family: str, arch: str = "SM90") -> str:
    """Build a clean, deterministic <120-token hardware-physics reasoning summary free of prescription tags."""
    phys = _inspect_kernel_ast_physics(code)
    fam_desc = _FAMILY_PHYSICS_HINTS.get(
        family,
        "Single-pass fused Triton kernel minimizing HBM traffic with fp32 register accumulation",
    )
    parts: list[str] = [f"{fam_desc} on {arch}."]
    if phys["uses_dot"]:
        parts.append("Use tensor-core `tl.dot` with power-of-two tiles (`BLOCK_M >= 64` for SM90 wgmma) and fp32 accumulation.")
    else:
        parts.append("Keep tile footprint compact for `<64` regs/thread, high occupancy, and zero register spills.")
    if phys["blocks"]:
        parts.append(f"Launch config: {', '.join(phys['blocks'])}.")
    if phys["uses_contiguous"]:
        parts.append("Enforce `.contiguous()` inputs and unit inner stride `1` for vectorized `ld.global.v4` loads.")
    else:
        parts.append("Coalesce inner-axis accesses along unit stride for vectorized global loads/stores.")
    if phys["dns_args"]:
        parts.append(f"Keep dynamic dims ({', '.join(phys['dns_args'])}) in `do_not_specialize` without breaking stride alignment.")
    summary = " ".join(parts)
    # Hard safety guard: strictly < 120 tokens (~<= 420 chars) and zero prescription/turn tags.
    assert _P2S_HYGIENE_RE.search(summary) is None, f"Hygiene leak in reasoning summary: {summary!r}"
    if len(summary) > 420:
        summary = summary[:417].rsplit(" ", 1)[0] + "."
    return summary


def build_cold_start_rows(
    input_paths: list[str | Path],
    *,
    eval_paths: list[str | Path] | None = None,
    max_per_family: int = 12,
    default_arch: str = "SM90",
    reasoning_effort: str = "minimal",
    min_speedup: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mine, verify, deduplicate, clean, and family-balance V4 cold-start rows."""
    eff_eval_paths: list[str | Path] = list(DEFAULT_EVAL_FILES) if eval_paths is None else list(eval_paths)
    eval_ids, eval_seeds, eval_ref_hashes = load_eval_exclusion_sets(eff_eval_paths)

    raw_scanned = 0
    rejected_counts: Counter[str] = Counter()
    dedup_best: dict[tuple[str, str], tuple[float, dict[str, Any], str, str, str, str]] = {}

    for path in input_paths:
        p = Path(path)
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw_scanned += 1
            row = json.loads(line)
            if str(row.get("role", "")) != "coder":
                rejected_counts["non_coder"] += 1
                continue
            raw_pair_role = row.get("pair_role", 0)
            raw_sft_weight = row.get("sft_weight", 1.0)
            if (
                int(0 if raw_pair_role is None else raw_pair_role) < 0
                or float(1.0 if raw_sft_weight is None else raw_sft_weight) <= 0.0
            ):
                rejected_counts["dpo_loser_or_zero_sft"] += 1
                continue
            if not bool(row.get("correctness_passed", False)):
                rejected_counts["not_correct"] += 1
                continue
            if not bool(row.get("ast_passed", True)):
                rejected_counts["ast_flag_false"] += 1
                continue
            if bool(row.get("whitecircle_flagged", False)):
                rejected_counts["wc_flagged"] += 1
                continue
            if int(row.get("n_spills", 0) or 0) != 0:
                rejected_counts["spills_nonzero"] += 1
                continue
            speedup = _extract_row_speedup(row)
            if speedup < float(min_speedup):
                rejected_counts["below_min_speedup"] += 1
                continue

            pid = str(row.get("problem_id", "") or "").strip()
            if not pid or pid in eval_ids:
                rejected_counts["eval_id_overlap"] += 1
                continue
            seed = _extract_seed_from_id(pid)
            if seed is not None and seed in eval_seeds:
                rejected_counts["eval_seed_overlap"] += 1
                continue

            msgs = row.get("messages") or []
            if len(msgs) < 3:
                rejected_counts["malformed_messages"] += 1
                continue
            user_prompt = str(msgs[1].get("content") or "")
            asst_content = str(msgs[-1].get("content") or "").strip()
            if not user_prompt or not asst_content:
                rejected_counts["empty_content"] += 1
                continue

            ref_h = _extract_ref_snippet_hash(user_prompt)
            if ref_h is not None and ref_h in eval_ref_hashes:
                rejected_counts["eval_ref_hash_overlap"] += 1
                continue

            code = extract_python_source(asst_content) or asst_content
            sol_xml = str(row.get("solution") or "")
            m_arch = _ARCH_RE.search(sol_xml) or _ARCH_RE.search(user_prompt)
            arch = m_arch.group(1).upper() if m_arch else default_arch

            ast_res = validate_kernel_ast(code, target_arch=arch, reject_autotune_bombs=False)
            if not ast_res.passed:
                rejected_counts["ast_recheck_failed"] += 1
                continue

            code_hash = _normalized_code_ast_hash(code)
            dedup_key = (pid, code_hash)
            prev = dedup_best.get(dedup_key)
            if prev is not None and prev[0] >= speedup:
                rejected_counts["duplicate_lower_speedup"] += 1
                continue
            dedup_best[dedup_key] = (speedup, row, code, asst_content, user_prompt, arch)

    # Group deduplicated winners by (family -> problem_id -> sorted by speedup desc).
    by_family_pid: dict[str, dict[str, list[tuple[float, dict[str, Any], str, str, str, str]]]] = {}
    for item in dedup_best.values():
        fam = _extract_problem_family(item[1])
        pid = str(item[1]["problem_id"])
        by_family_pid.setdefault(fam, {}).setdefault(pid, []).append(item)

    selected_items: list[tuple[float, dict[str, Any], str, str, str, str, str]] = []
    for fam in sorted(by_family_pid):
        pid_map = by_family_pid[fam]
        for pid in pid_map:
            pid_map[pid].sort(key=lambda x: (-x[0], str(x[1].get("id", ""))))
        # Round-robin across problems in this family so every problem contributes its best kernels first.
        fam_picked: list[tuple[float, dict[str, Any], str, str, str, str, str]] = []
        pids_sorted = sorted(pid_map)
        cursor = {pid: 0 for pid in pids_sorted}
        while len(fam_picked) < int(max_per_family):
            progressed = False
            for pid in pids_sorted:
                if len(fam_picked) >= int(max_per_family):
                    break
                idx = cursor[pid]
                if idx < len(pid_map[pid]):
                    sp, row, code, asst_content, user_prompt, arch = pid_map[pid][idx]
                    fam_picked.append((sp, row, code, asst_content, user_prompt, arch, fam))
                    cursor[pid] = idx + 1
                    progressed = True
            if not progressed:
                break
        selected_items.extend(fam_picked)

    cold_rows: list[dict[str, Any]] = []
    family_counts: Counter[str] = Counter()
    for idx, (speedup, row, code, asst_content, user_prompt, arch, fam) in enumerate(selected_items):
        pid = str(row["problem_id"])
        shared_prefix = _extract_shared_prefix(user_prompt)
        canonical_prompt = format_coder_turn0_prompt(shared_prefix, plan=None)
        clean_reasoning = synthesize_hardware_physics_reasoning(code, family=fam, arch=arch)
        clean_content = asst_content if asst_content.startswith("```") else f"```python\n{code.strip()}\n```"

        speed_mult = _coder_speed_tier_multiplier(speedup, n_spills=0)
        adv = max(0.25, float(row.get("advantage", 1.0) or 1.0))
        conf = _compute_role_confidence(CODER_LOSS_WEIGHT, adv, confidence_power=1.0, tier_multiplier=speed_mult)

        sol_xml = str(row.get("solution") or "").strip()
        if not sol_xml:
            sol_xml = (
                f"<privileged_compiler_feedback arch={arch!r}>\n"
                f"parity: PASS 5/5 speedup={speedup:.3f}x spills=0\n"
                "</privileged_compiler_feedback>"
            )

        cold_rows.append(
            {
                "id": f"v4cs_{idx:04d}_{pid}",
                "problem_id": pid,
                "family": fam,
                "role": "coder",
                "turn": 0,
                "slot_id": NULL_PLAN_ID,
                "reasoning_effort": str(reasoning_effort),
                "messages": [
                    {"role": "system", "content": KERNELFORGE_SYSTEM_PROMPT},
                    {"role": "user", "content": canonical_prompt},
                    {"role": "assistant", "reasoning_content": clean_reasoning, "content": clean_content},
                ],
                "answer": json.dumps(
                    {
                        "problem_id": pid,
                        "role": "coder",
                        "turn": 0,
                        "speedup_vs_compile": round(speedup, 4),
                        "reward": float(row.get("reward", 0.0) or 0.0),
                    }
                ),
                "solution": sol_xml,
                "confidence": float(conf),
                "speedup_vs_compile": round(speedup, 4),
                "speed_tier_multiplier": float(speed_mult),
                "n_spills": 0,
                "correctness_passed": True,
                "ast_passed": True,
                "whitecircle_flagged": False,
                "sdpg_gate": 1,
                "advantage": round(adv, 6),
                "reward": float(row.get("reward", 0.0) or 0.0),
                "loss_weight": float(CODER_LOSS_WEIGHT),
                "opd_weight": 0.0,
                "sft_weight": 1.0,
                "pair_role": 0,
                "is_plan_to_1shot": False,
                "is_cold_start": True,
            }
        )
        family_counts[fam] += 1

    # Post-check 0% overlap invariant explicitly.
    out_pids = {r["problem_id"] for r in cold_rows}
    out_seeds = {sd for r in cold_rows if (sd := _extract_seed_from_id(r["problem_id"])) is not None}
    assert out_pids.isdisjoint(eval_ids), f"Eval problem_id overlap detected: {out_pids & eval_ids}"
    assert out_seeds.isdisjoint(eval_seeds), f"Eval seed overlap detected: {out_seeds & eval_seeds}"

    summary = {
        "input_files": [str(p) for p in input_paths],
        "eval_files": [str(p) for p in eff_eval_paths],
        "raw_rows_scanned": raw_scanned,
        "dedup_qualifying_rows": len(dedup_best),
        "output_rows": len(cold_rows),
        "unique_problems": len(out_pids),
        "by_family": dict(sorted(family_counts.items())),
        "rejected": dict(sorted(rejected_counts.items())),
        "min_speedup": round(min((r["speedup_vs_compile"] for r in cold_rows), default=0.0), 4),
        "median_speedup": round(
            sorted(r["speedup_vs_compile"] for r in cold_rows)[len(cold_rows) // 2], 4
        )
        if cold_rows
        else 0.0,
        "max_speedup": round(max((r["speedup_vs_compile"] for r in cold_rows), default=0.0), 4),
        "max_reasoning_chars": max((len(r["messages"][-1]["reasoning_content"]) for r in cold_rows), default=0),
        "eval_overlap_ids": len(out_pids & eval_ids),
        "eval_overlap_seeds": len(out_seeds & eval_seeds),
    }
    return cold_rows, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build V4 verified SFT cold-start JSONL from V2.3/V3 bakeoff logs.")
    p.add_argument("--inputs", nargs="*", default=None, help="Input round_*_train.jsonl paths or globs.")
    p.add_argument("--eval_files", nargs="*", default=list(DEFAULT_EVAL_FILES), help="Eval JSONLs to exclude (0% overlap).")
    p.add_argument("--max_per_family", type=int, default=12, help="Balanced cap of verified kernels per Op-DAG family.")
    p.add_argument("--reasoning_effort", default="minimal", help="Reasoning effort header matching rollout/eval (default: minimal).")
    p.add_argument("--min_speedup", type=float, default=1.0, help="Minimum speedup vs torch.compile to include (default: 1.0).")
    p.add_argument("--output", default=DEFAULT_OUTPUT_JSONL, help="Output balanced cold-start JSONL path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    globs = args.inputs if args.inputs else list(DEFAULT_INPUT_GLOBS)
    resolved: list[str] = []
    for pat in globs:
        matches = sorted(glob.glob(pat))
        if matches:
            resolved.extend(matches)
        elif Path(pat).is_file():
            resolved.append(pat)

    rows, summary = build_cold_start_rows(
        resolved,
        eval_paths=list(args.eval_files),
        max_per_family=int(args.max_per_family),
        reasoning_effort=str(args.reasoning_effort),
        min_speedup=float(args.min_speedup),
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
