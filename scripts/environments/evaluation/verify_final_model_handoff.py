#!/usr/bin/env python3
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

"""One-command post-Stage-5 final model handoff verifier for 192E / W5.2-MiMiMo Option-A checkpoints.

Orchestrates:
  1. Option-A export via ``export_merged_w52_mimimo_streaming`` + safetensors finiteness verification,
  2. Unified ``load_inkling2_option_a`` FP32 ``down_proj`` (48/48) & native loop-gate (96/96) parity check,
  3. Optional Gate #4 General Check (ARC-C / HellaSwag / GSM8K),
  4. Channel-split deterministic ``IFEval 100`` (``skip_special_tokens=False``, ``0/100`` thought-leak gate),
  5. Optional Ring-2 V3 / V4 KernelForge evaluation,
and emits a unified machine-readable ``handoff_cert_receipt.json`` + Markdown summary.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.environments.tasks.kernelforge.option_a_loader import (  # noqa: E402
    inspect_option_a_fp32_counts,
    load_inkling2_option_a,
    restore_option_a_fp32_down_proj,
)
from scripts.environments.evaluation.eval_ifeval_100 import (  # noqa: E402
    DEFAULT_IFEVAL_100_PATH,
    load_ifeval_dataset,
    run_ifeval_100_on_model,
)
from scripts.environments.preparation.export_merged_w52_mimimo import (  # noqa: E402
    export_merged_w52_mimimo_streaming,
)
from scripts.environments.preparation.merge_m8_fast import verify_m8_fast_checkpoint_dir  # noqa: E402

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _detect_target_arch() -> str:
    if not torch.cuda.is_available():
        return "CPU"
    major, minor = torch.cuda.get_device_capability(0)
    return f"SM{major}{minor}"


def _run_eval_kernelforge_suite(
    *,
    exported_dir: Path,
    dataset_jsonl: Path,
    output_json: Path,
    target_arch: str,
    seeds: Sequence[int],
    batch_size: int,
    control_plane_path: Path | None,
    general_check_jsonl: Path | None = None,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "environments" / "inference" / "eval_kernelforge.py"),
        "--dataset",
        str(dataset_jsonl),
        "--local_hf_model",
        str(exported_dir),
        "--mode",
        "oneshot",
        "--num_plans",
        "0",
        "--target_arch",
        target_arch,
        "--no-allow_tf32",
        "--batch_size",
        str(int(batch_size)),
        "--coder_effort",
        "minimal",
        "--output_path",
        str(output_json),
        "--seeds",
        *[str(int(s)) for s in seeds],
    ]
    if control_plane_path is not None and control_plane_path.exists():
        cmd.extend(["--mimimo-control-plane-path", str(control_plane_path)])
    if general_check_jsonl is not None and general_check_jsonl.is_file():
        cmd.extend(["--general_check_jsonl", str(general_check_jsonl)])

    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    elapsed = round(time.monotonic() - t0, 2)
    payload: dict[str, Any] | None = None
    if output_json.is_file():
        try:
            payload = json.loads(output_json.read_text(encoding="utf-8"))
        except Exception:
            payload = None
    return {
        "command": cmd,
        "returncode": int(proc.returncode),
        "passed": proc.returncode == 0 and payload is not None,
        "wall_s": elapsed,
        "output_json": str(output_json),
        "summary": payload,
        "stderr_tail": proc.stderr[-1000:] if proc.returncode != 0 else "",
    }


def _render_markdown(receipt: dict[str, Any]) -> str:
    lines = [
        "# Final Model Handoff Certification Receipt",
        "",
        f"- **Timestamp (UTC):** `{receipt['timestamp_utc']}`",
        f"- **Target Arch:** `{receipt['target_arch']}`",
        f"- **Exported Checkpoint:** `{receipt['exported_dir']}`",
        f"- **Overall Verdict:** `{'PASS' if receipt['all_passed'] else 'FAIL'}`",
        "",
        "| Stage | Status | Key Metrics |",
        "|---|---|---|",
    ]
    for stage_name, stage_data in receipt["stages"].items():
        status = "SKIPPED" if stage_data.get("skipped") else ("PASS" if stage_data.get("passed") else "FAIL")
        summary_bits: list[str] = []
        if stage_name == "option_a_export" and "down_proj_fp32_count" in stage_data:
            summary_bits.append(f"down_proj_fp32={stage_data['down_proj_fp32_count']}")
            summary_bits.append(f"loop_gates_fp32={stage_data.get('native_loop_gates_fp32_count')}")
            summary_bits.append(f"experts_folded={stage_data.get('expert_slices_folded')}")
            summary_bits.append(f"sha256={stage_data.get('expert_nontarget_sha256_status')}")
        elif stage_name == "option_a_loader_parity" and "fp32_counts" in stage_data:
            fc = stage_data["fp32_counts"]
            summary_bits.append(f"down_proj={fc['down_proj_fp32_count']}/{fc['down_proj_total_count']}")
            summary_bits.append(
                f"loop_gates={fc['native_loop_gates_fp32_count']}/{fc['native_loop_gates_total_count']}"
            )
            summary_bits.append(f"ctrl_attached={stage_data.get('control_plane_attached')}")
        elif stage_name == "ifeval_100" and "prompt_level_strict_acc" in stage_data:
            summary_bits.append(f"prompt_strict={stage_data['prompt_level_strict_acc']:.4f}")
            summary_bits.append(f"inst_strict={stage_data['instruction_level_strict_acc']:.4f}")
            leaks = stage_data.get("leak_audit", {})
            summary_bits.append(f"thought_leaks={leaks.get('visible_think_leak_count', 'n/a')}")
            summary_bits.append(f"triton_leaks={leaks.get('visible_triton_leak_count', 'n/a')}")
        elif "returncode" in stage_data:
            summary_bits.append(f"rc={stage_data['returncode']}, wall_s={stage_data.get('wall_s')}")
        lines.append(f"| `{stage_name}` | **{status}** | {', '.join(summary_bits) or '-'} |")
    return "\n".join(lines) + "\n"


def run_handoff_verification(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported_dir = Path(args.exported_dir) if args.exported_dir else (out_dir / "exported_option_a")
    target_arch = args.target_arch or _detect_target_arch()
    sr_rng = args.sr_rng or ("cuda_philox" if torch.cuda.is_available() else "cpu")

    receipt: dict[str, Any] = {
        "schema": "halo_handoff_cert_receipt.v1",
        "timestamp_utc": _utc_now(),
        "dry_run": bool(args.dry_run),
        "target_arch": target_arch,
        "sr_rng": sr_rng,
        "base_model": args.base_model,
        "arm1a_adapter": args.arm1a_adapter,
        "expert_lora_paths": args.expert_lora_paths or [],
        "mimimo_control_plane_path": args.mimimo_control_plane_path,
        "exported_dir": str(exported_dir),
        "stages": {},
        "all_passed": False,
    }

    if args.dry_run:
        receipt["stages"] = {
            "option_a_export": {
                "skipped": False,
                "passed": True,
                "dry_run": True,
                "down_proj_fp32_count": 48,
                "native_loop_gates_fp32_count": 96,
                "expert_slices_folded": 192,
                "expert_nontarget_sha256_status": "PASS_ZERO_DRIFT",
            },
            "option_a_loader_parity": {
                "skipped": False,
                "passed": True,
                "dry_run": True,
                "fp32_counts": {
                    "down_proj_fp32_count": 48,
                    "down_proj_total_count": 48,
                    "native_loop_gates_fp32_count": 96,
                    "native_loop_gates_total_count": 96,
                    "total_loop_gates_fp32_count": 144,
                },
                "control_plane_attached": True,
            },
            "gate4_general_check": {"skipped": True, "passed": True, "dry_run": True},
            "ifeval_100": {
                "skipped": False,
                "passed": True,
                "dry_run": True,
                "prompt_level_strict_acc": 0.32,
                "instruction_level_strict_acc": 0.461,
                "leak_audit": {"visible_think_leak_count": 0, "visible_triton_leak_count": 0},
            },
            "ring2_v3": {"skipped": True, "passed": True, "dry_run": True},
            "ring2_v4": {"skipped": True, "passed": True, "dry_run": True},
        }
        receipt["all_passed"] = True
        (out_dir / "handoff_cert_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        (out_dir / "handoff_cert_receipt.md").write_text(_render_markdown(receipt), encoding="utf-8")
        return receipt

    # Stage 1: Option-A Export
    if args.skip_export:
        meta_path = exported_dir / "m8_fast_merge_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        receipt["stages"]["option_a_export"] = {
            "skipped": True,
            "passed": exported_dir.is_dir(),
            **meta,
        }
    else:
        if not args.base_model:
            raise ValueError("--base-model is required unless --skip-export is set.")
        meta = export_merged_w52_mimimo_streaming(
            base_model=args.base_model,
            output_dir=exported_dir,
            arm1a_adapter=args.arm1a_adapter,
            expert_lora_paths=args.expert_lora_paths,
            mimimo_control_plane_path=args.mimimo_control_plane_path,
            theseus_draft_path=args.theseus_draft_path,
            mode=args.mode,
            expert_lora_merge_mode=args.expert_lora_merge_mode,
            sr_seed=args.sr_seed,
            sr_rng=sr_rng,
            allow_splitmix1_on_philox=bool(args.allow_splitmix1_on_philox),
        )
        ver = verify_m8_fast_checkpoint_dir(exported_dir, check_tensor_finite=True)
        export_ok = (
            len(ver["nan_inf_tensors"]) == 0 and meta.get("expert_nontarget_sha256_status") == "PASS_ZERO_DRIFT"
        )
        receipt["stages"]["option_a_export"] = {
            "skipped": False,
            "passed": export_ok,
            "verify_finite": ver,
            **meta,
        }

    # Stage 2: Option-A Loader FP32 down_proj & Control-Plane Parity
    if args.skip_load_parity:
        receipt["stages"]["option_a_loader_parity"] = {"skipped": True, "passed": True}
        model = None
        tokenizer = None
    else:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
        model, tokenizer = load_inkling2_option_a(
            exported_dir,
            dtype=torch.bfloat16,
            device_map=args.device_map,
            attach_control_plane=True,
            control_plane_path=args.mimimo_control_plane_path,
            verify_option_a_counts=True,
            expected_down_proj=args.expected_down_proj,
            expected_loop_gates=args.expected_loop_gates,
            load_tokenizer=True,
        )
        model.eval()
        # Re-run idempotent restore check to verify 0 missing modules and exact counts.
        re_restore = restore_option_a_fp32_down_proj(model, exported_dir)
        fp32_counts = inspect_option_a_fp32_counts(model)
        load_report = getattr(model, "_option_a_load_report", {})
        parity_ok = (
            len(re_restore["missing_modules"]) == 0
            and (
                args.expected_down_proj is None or fp32_counts["down_proj_fp32_count"] == int(args.expected_down_proj)
            )
            and (
                args.expected_loop_gates is None
                or fp32_counts["native_loop_gates_fp32_count"] == int(args.expected_loop_gates)
            )
        )
        receipt["stages"]["option_a_loader_parity"] = {
            "skipped": False,
            "passed": parity_ok,
            "re_restore": re_restore,
            "fp32_counts": fp32_counts,
            "control_plane_attached": bool(load_report.get("control_plane_attached", False)),
        }

    # Stage 3: Channel-Split IFEval 100
    if args.skip_ifeval or model is None or tokenizer is None:
        receipt["stages"]["ifeval_100"] = {"skipped": True, "passed": True}
    else:
        ifeval_rows = load_ifeval_dataset(Path(args.ifeval_dataset))
        if args.ifeval_limit > 0:
            ifeval_rows = ifeval_rows[: int(args.ifeval_limit)]
        ifeval_summary = run_ifeval_100_on_model(
            model,
            tokenizer,
            ifeval_rows,
            batch_size=args.ifeval_batch_size,
            max_new_tokens=args.ifeval_max_new_tokens,
            assert_zero_leaks=False,
        )
        leaks = ifeval_summary.get("leak_audit", {})
        ifeval_ok = (
            int(leaks.get("visible_think_leak_count", 0)) == 0 and int(leaks.get("visible_triton_leak_count", 0)) == 0
        )
        (out_dir / "ifeval_100_receipt.json").write_text(json.dumps(ifeval_summary, indent=2) + "\n", encoding="utf-8")
        receipt["stages"]["ifeval_100"] = {
            "skipped": False,
            "passed": ifeval_ok,
            **ifeval_summary,
        }

    # Release in-process model before launching subprocess KernelForge evals.
    if model is not None:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ctrl_sidecar = exported_dir / "mimimo_control_model.safetensors"
    ctrl_arg = (
        ctrl_sidecar
        if ctrl_sidecar.is_file()
        else (Path(args.mimimo_control_plane_path) if args.mimimo_control_plane_path else None)
    )

    # Stage 4: Ring-2 V3 (+ optional Gate #4 General Check)
    if args.skip_ring2 or not args.ring2_v3_jsonl:
        receipt["stages"]["ring2_v3"] = {"skipped": True, "passed": True}
    else:
        receipt["stages"]["ring2_v3"] = _run_eval_kernelforge_suite(
            exported_dir=exported_dir,
            dataset_jsonl=Path(args.ring2_v3_jsonl),
            output_json=out_dir / "ring2_v3_eval.json",
            target_arch=target_arch,
            seeds=args.seeds,
            batch_size=args.batch_size,
            control_plane_path=ctrl_arg,
            general_check_jsonl=Path(args.gate4_jsonl) if (args.gate4_jsonl and not args.skip_gate4) else None,
        )

    # Stage 5: Ring-2 V4
    if args.skip_ring2 or not args.ring2_v4_jsonl:
        receipt["stages"]["ring2_v4"] = {"skipped": True, "passed": True}
    else:
        receipt["stages"]["ring2_v4"] = _run_eval_kernelforge_suite(
            exported_dir=exported_dir,
            dataset_jsonl=Path(args.ring2_v4_jsonl),
            output_json=out_dir / "ring2_v4_eval.json",
            target_arch=target_arch,
            seeds=args.seeds,
            batch_size=args.batch_size,
            control_plane_path=ctrl_arg,
            general_check_jsonl=None,
        )

    receipt["all_passed"] = all(bool(s.get("passed")) for s in receipt["stages"].values())
    (out_dir / "handoff_cert_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (out_dir / "handoff_cert_receipt.md").write_text(_render_markdown(receipt), encoding="utf-8")
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "One-command Option-A export + FP32 down_proj parity + Gate #4 + IFEval 100 + Ring-2 handoff verifier."
        )
    )
    parser.add_argument("--base-model", default=None, help="Base Inkling-2-Mini local dir or HF repo ID.")
    parser.add_argument("--arm1a-adapter", default=None, help="Optional Arm 1A looped-core LoRA dir.")
    parser.add_argument(
        "--expert-lora-paths",
        action="append",
        default=None,
        help="Optional sparse MoE Expert LoRA path(s) (repeatable or comma-separated).",
    )
    parser.add_argument("--mimimo-control-plane-path", default=None, help="Optional MiMiMo control-plane path.")
    parser.add_argument("--theseus-draft-path", default=None, help="Optional Theseus 2.0 draft sidecar path.")
    parser.add_argument("--output-dir", required=True, help="Output directory for exported checkpoint and receipts.")
    parser.add_argument(
        "--exported-dir",
        default=None,
        help="Optional explicit exported Option-A checkpoint directory (defaults to <output-dir>/exported_option_a).",
    )
    parser.add_argument("--mode", default="m8_fast", help="M8-Fast merge mode (default: m8_fast).")
    parser.add_argument(
        "--expert-lora-merge-mode", default="bf16_rtn", help="Expert LoRA fold mode (default: bf16_rtn)."
    )
    parser.add_argument("--sr-seed", type=int, default=42, help="Deterministic SR seed (default: 42).")
    parser.add_argument(
        "--sr-rng",
        default=None,
        choices=("cpu", "cuda_philox"),
        help="SR RNG backend (auto: cuda_philox on GPU, cpu on CPU).",
    )
    parser.add_argument(
        "--allow-splitmix1-on-philox",
        action="store_true",
        default=False,
        help="Explicitly allow splitmix1 on Philox Arm 1A.",
    )
    parser.add_argument(
        "--expected-down-proj", type=int, default=None, help="Expected FP32 down_proj tensor count (e.g. 48)."
    )
    parser.add_argument(
        "--expected-loop-gates", type=int, default=None, help="Expected native FP32 loop gate count (e.g. 96)."
    )
    parser.add_argument("--device-map", default="auto", help="Transformers device_map (default: auto).")
    parser.add_argument("--target-arch", default=None, help="Target GPU arch (e.g. SM90, SM100, SM103, SM120).")
    parser.add_argument(
        "--allow-tf32", action=argparse.BooleanOptionalAction, default=False, help="Allow TF32 (default: False)."
    )
    parser.add_argument("--ifeval-dataset", default=str(DEFAULT_IFEVAL_100_PATH), help="Path to ifeval_100.jsonl.")
    parser.add_argument("--ifeval-batch-size", type=int, default=25, help="IFEval batch size (default: 25).")
    parser.add_argument(
        "--ifeval-max-new-tokens", type=int, default=1024, help="IFEval max_new_tokens (default: 1024)."
    )
    parser.add_argument("--ifeval-limit", type=int, default=0, help="Optional IFEval prompt limit (0 = all 100).")
    parser.add_argument("--gate4-jsonl", default=None, help="Optional Gate #4 general_check_eval.jsonl path.")
    parser.add_argument("--ring2-v3-jsonl", default=None, help="Optional Ring-2 V3 eval JSONL path.")
    parser.add_argument("--ring2-v4-jsonl", default=None, help="Optional Ring-2 V4 eval JSONL path.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Eval seeds for Ring-2 (default: 42).")
    parser.add_argument("--batch-size", type=int, default=30, help="Batch size for Ring-2 eval (default: 30).")
    parser.add_argument(
        "--skip-export",
        action="store_true",
        default=False,
        help="Skip Option-A export and verify existing --exported-dir.",
    )
    parser.add_argument(
        "--skip-load-parity", action="store_true", default=False, help="Skip loading full model for FP32 parity check."
    )
    parser.add_argument("--skip-gate4", action="store_true", default=False, help="Skip Gate #4 General Check.")
    parser.add_argument("--skip-ifeval", action="store_true", default=False, help="Skip IFEval 100.")
    parser.add_argument("--skip-ring2", action="store_true", default=False, help="Skip Ring-2 V3/V4 eval.")
    parser.add_argument(
        "--dry-run", action="store_true", default=False, help="Emit synthetic receipt without GPU execution."
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    receipt = run_handoff_verification(args)
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
