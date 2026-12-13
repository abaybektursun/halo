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

"""Turnkey single-command judge verification harness for Halo Inkling-2-Mini submission (`--mode cpu|gpu|full`).

Modes:
  - ``cpu``: Verifies 26/27 ``fused_profile_status()`` defaults & ``HALO_FUSED_ALL_PROMOTED=0/1`` toggles,
    26/26 kernel benchmark registry bijection, core CPU tests (Option-A loader + 192E export + IFEval 100 +
    Theseus), Lean 4.36 ``competition/formal_spine/scripts/verify_all.sh`` (49/49), and
    ``scripts/verify_submission_integrity.py``.
  - ``gpu``: Verifies arch-aware auto-dispatch (SM90 vs SM100/SM103/SM120), benchmarks ALL 26 default-on
    baked kernels ON vs OFF via ``bench_all_20_kernels_table.py``, and optionally runs live SDPO & decode A/B.
  - ``full``: Runs both ``cpu`` and ``gpu`` verification suites and emits ONE unified JSON + Markdown receipt.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.env import env_pinned  # noqa: E402
from halo.kernels.fused_profile import (  # noqa: E402
    ALL_PROMOTED_ENV_VAR,
    DEFAULT_ON_FUSED_KERNEL_FLAGS,
    FUSED_KERNEL_SPECS,
    OPT_IN_FUSED_KERNEL_FLAGS,
    fused_profile_status,
)
from scripts.environments.evaluation.bench_all_20_kernels_table import (  # noqa: E402
    validate_registry_completeness,
)
from scripts.verify_submission_integrity import verify_submission_integrity  # noqa: E402

logger = logging.getLogger(__name__)

CORE_CPU_TEST_PATHS: tuple[str, ...] = (
    "tests/cpu/environments/test_w52_mimimo_rlvr_hooks_and_export.py",
    "tests/cpu/environments/test_option_a_and_submission_harness.py",
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_fused_profile_contract() -> dict[str, Any]:
    """Verify 26/27 default-on fused kernel profile, 0/1 global toggle, and 26-kernel bench registry."""
    all_flags = [ALL_PROMOTED_ENV_VAR, *(s.env_var for s in FUSED_KERNEL_SPECS)]
    saved = {var: os.environ.get(var) for var in all_flags}
    try:
        for var in all_flags:
            os.environ.pop(var, None)
        default_status = fused_profile_status()
        with env_pinned(ALL_PROMOTED_ENV_VAR, "0"):
            off_status = fused_profile_status()
        with env_pinned(ALL_PROMOTED_ENV_VAR, "1"):
            on_status = fused_profile_status()
    finally:
        for var, prev in saved.items():
            if prev is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = prev

    default_on_count = sum(1 for v in default_status.values() if v)
    off_on_count = sum(1 for v in off_status.values() if v)
    on_on_count = sum(1 for v in on_status.values() if v)
    reg = validate_registry_completeness()
    expected_total = len(FUSED_KERNEL_SPECS)
    expected_default_on = len(DEFAULT_ON_FUSED_KERNEL_FLAGS)
    expected_opt_in = len(OPT_IN_FUSED_KERNEL_FLAGS)
    passed = (
        expected_total == 27
        and expected_default_on == 26
        and expected_opt_in == 1
        and default_on_count == expected_default_on
        and off_on_count == 0
        and on_on_count == expected_total
        and reg["complete"] is True
        and reg["count"] == expected_default_on
    )
    return {
        "passed": passed,
        "total_promoted_flags": len(FUSED_KERNEL_SPECS),
        "default_on_count": default_on_count,
        "opt_in_flags": list(OPT_IN_FUSED_KERNEL_FLAGS),
        "all_promoted_0_enabled_count": off_on_count,
        "all_promoted_1_enabled_count": on_on_count,
        "bench_registry_count": reg["count"],
    }


def _run_subprocess_gate(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> dict[str, Any]:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, check=False)
    return {
        "command": cmd,
        "returncode": int(proc.returncode),
        "passed": proc.returncode == 0,
        "wall_s": round(time.monotonic() - t0, 2),
        "stdout_tail": proc.stdout[-1200:],
        "stderr_tail": proc.stderr[-1200:] if proc.returncode != 0 else "",
    }


def run_cpu_checks(args: argparse.Namespace) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    checks["fused_profile_26_of_27"] = check_fused_profile_contract()

    if args.skip_pytest:
        checks["cpu_unit_tests"] = {"skipped": True, "passed": True}
    else:
        existing_tests = [p for p in CORE_CPU_TEST_PATHS if (REPO_ROOT / p).is_file()]
        if not existing_tests:
            checks["cpu_unit_tests"] = {"skipped": True, "passed": True}
        else:
            checks["cpu_unit_tests"] = _run_subprocess_gate(
                [sys.executable, "-m", "pytest", *existing_tests, "-q"],
                cwd=REPO_ROOT,
            )

    if args.skip_lean:
        checks["formal_spine_lean_49"] = {"skipped": True, "passed": True}
    else:
        verify_sh = REPO_ROOT / "competition" / "formal_spine" / "scripts" / "verify_all.sh"
        if verify_sh.is_file():
            res = _run_subprocess_gate(["bash", str(verify_sh)], cwd=REPO_ROOT)
            res["spec_49_confirmed"] = "SPEC PASS = 49/49" in res["stdout_tail"]
            res["audit_49_confirmed"] = "AUDIT PASS = 49/49" in res["stdout_tail"]
            res["passed"] = bool(res["passed"] and res["spec_49_confirmed"] and res["audit_49_confirmed"])
            checks["formal_spine_lean_49"] = res
        else:
            checks["formal_spine_lean_49"] = {"passed": False, "error": f"Missing {verify_sh}"}

    if args.skip_integrity:
        checks["submission_integrity"] = {"skipped": True, "passed": True}
    else:
        sub_yaml = Path(args.submission_yaml)
        sub_md = Path(args.submission_md) if args.submission_md else None
        integ = verify_submission_integrity(
            submission_yaml_path=sub_yaml,
            submission_md_path=sub_md if (sub_md is not None and sub_md.is_file()) else None,
            repo_root=REPO_ROOT,
            fail_on_stale_v75=not bool(args.allow_stale_v75),
            require_final_review_false=bool(args.require_final_review_false),
            check_sizes=True,
        )
        checks["submission_integrity"] = {
            "passed": bool(integ["all_passed"]),
            **integ,
        }

    return checks


def run_gpu_checks(args: argparse.Namespace) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    if not torch.cuda.is_available():
        checks["cuda_available"] = {"passed": False, "error": "CUDA GPU is required for --mode gpu|full."}
        return checks

    major, minor = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    from halo.environments.tasks.kernelforge.compiled_theseus_static import (  # noqa: PLC0415
        theseus_circular_swa_enabled,
    )
    from halo.kernels.inkling2_moe_fused_swiglu import fused_moe_swiglu_compiled_enabled  # noqa: PLC0415

    expected_blackwell = major >= 10
    moe_compiled = fused_moe_swiglu_compiled_enabled(torch.device("cuda:0"))
    theseus_cswa = theseus_circular_swa_enabled(torch.device("cuda:0"))
    checks["arch_auto_dispatch"] = {
        "passed": (moe_compiled == expected_blackwell) and (theseus_cswa == expected_blackwell),
        "device_name": props.name,
        "sm_capability": f"{major}.{minor}",
        "is_blackwell": expected_blackwell,
        "moe_swiglu_compiled_default": moe_compiled,
        "theseus_circular_swa_default": theseus_cswa,
    }

    with tempfile.TemporaryDirectory(prefix="halo_verify_gpu_") as td:
        bench_json = Path(td) / "all_20_kernels.json"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "environments" / "evaluation" / "bench_all_20_kernels_table.py"),
            "--warmup",
            str(int(args.gpu_warmup)),
            "--iters",
            str(int(args.gpu_iters)),
            "--output-json",
            str(bench_json),
        ]
        if int(args.sdpo_multistep) > 0:
            cmd.extend(
                [
                    "--sdpo-multistep",
                    str(int(args.sdpo_multistep)),
                    "--sdpo-seq-lens",
                    str(args.sdpo_seq_lens),
                    "--sdpo-model-id",
                    str(args.model_id),
                ]
            )
        res = _run_subprocess_gate(cmd, cwd=REPO_ROOT, env=dict(os.environ))
        if bench_json.is_file():
            res["report"] = json.loads(bench_json.read_text(encoding="utf-8"))
        checks["all_20_kernels_gpu_bench"] = res

    return checks


def render_markdown_receipt(receipt: dict[str, Any]) -> str:
    lines = [
        "# Halo Turnkey Submission Verification Receipt",
        "",
        f"- **Timestamp (UTC):** `{receipt['timestamp_utc']}`",
        f"- **Mode:** `{receipt['mode']}`",
        f"- **Overall Verdict:** `{'PASS' if receipt['all_passed'] else 'FAIL'}`",
        "",
        "| Gate | Status |",
        "|---|:---:|",
    ]
    for name, data in receipt["checks"].items():
        status = "SKIPPED" if data.get("skipped") else ("PASS" if data.get("passed") else "FAIL")
        lines.append(f"| `{name}` | **{status}** |")
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Turnkey Halo submission verifier (--mode cpu|gpu|full).")
    parser.add_argument(
        "--mode", choices=("cpu", "gpu", "full"), default="cpu", help="Verification mode (default: cpu)."
    )
    parser.add_argument(
        "--submission-yaml",
        default=str(REPO_ROOT / "competition" / "submission.yaml"),
        help="Path to competition/submission.yaml.",
    )
    parser.add_argument(
        "--submission-md",
        default=str(REPO_ROOT / "competition" / "SUBMISSION.md"),
        help="Path to competition/SUBMISSION.md.",
    )
    parser.add_argument("--skip-pytest", action="store_true", default=False, help="Skip CPU pytest gate.")
    parser.add_argument("--skip-lean", action="store_true", default=False, help="Skip Lean formal_spine gate.")
    parser.add_argument("--skip-integrity", action="store_true", default=False, help="Skip submission integrity gate.")
    parser.add_argument(
        "--allow-stale-v75",
        action="store_true",
        default=False,
        help="Allow pre-v12 V7.5-Soup references in submission.yaml during staging checks.",
    )
    parser.add_argument(
        "--require-final-review-false",
        action="store_true",
        default=False,
        help="Require final_review: false in submission.yaml.",
    )
    parser.add_argument("--gpu-warmup", type=int, default=5, help="GPU kernel benchmark warmup iters (default: 5).")
    parser.add_argument("--gpu-iters", type=int, default=15, help="GPU kernel benchmark timed iters (default: 15).")
    parser.add_argument("--sdpo-multistep", type=int, default=0, help="Optional N-step live SDPO curve in GPU mode.")
    parser.add_argument("--sdpo-seq-lens", default="256", help="SDPO sequence lengths for GPU mode (default: 256).")
    parser.add_argument(
        "--model-id",
        default="thinkingmachines/Inkling-2-Mini",
        help="Model ID for live GPU SDPO checks.",
    )
    parser.add_argument("--output-json", default=None, help="Optional JSON receipt output path.")
    parser.add_argument("--output-md", default=None, help="Optional Markdown receipt output path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    checks: dict[str, Any] = {}
    if args.mode in ("cpu", "full"):
        checks.update(run_cpu_checks(args))
    if args.mode in ("gpu", "full"):
        checks.update(run_gpu_checks(args))

    receipt: dict[str, Any] = {
        "schema": "halo_verify_submission_receipt.v1",
        "timestamp_utc": _utc_now(),
        "mode": args.mode,
        "checks": checks,
        "all_passed": all(bool(c.get("passed")) for c in checks.values()),
    }
    md = render_markdown_receipt(receipt)
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        p = Path(args.output_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
