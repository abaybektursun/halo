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

"""Modal H200 runner for KernelForge evaluation and candidate kernel promotion benchmarking.

Uses ``public.ecr.aws/whitecircle/halo:hopper-1.3.0`` with a persistent Modal Volume for
HuggingFace weights and TorchInductor/Triton caches, with zero hardcoded host paths or
embedded credentials. Supports two sub-workflows:

1. ``eval``: runs ``scripts/environments/inference/eval_kernelforge.py`` on Modal H200 with
   optional stacked sparse expert LoRA, MiMiMo pass-untied control plane, Theseus 2.0
   draft weights, and ``HALO_FUSED_ALL_PROMOTED=1``.
2. ``bench_candidates``: runs ``scripts/environments/preparation/bench_candidate_kernel_promotions.py``
   on Modal H200 to verify forward+backward parity and SM90 speedup vs ``torch.compile``.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from halo.env import data_path
from halo.kernels.fused_profile import ALL_PROMOTED_ENV_VAR

try:
    import modal
except ImportError:  # pragma: no cover - optional dependency unless running on Modal
    modal = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

APP_NAME = "halo-kernelforge-eval-h200"
VOL_NAME = "halo-v3-cache"
HALO_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEFAULT_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DEFAULT_OUT_DIR = data_path("modal_kernelforge_eval")
SECRET_ENV_KEYS: tuple[str, ...] = ("HF_TOKEN", "WHITECIRCLE_API_KEY")


@dataclass(frozen=True)
class ModalKernelForgeEvalSpec:
    """Typed invocation specification for Modal H200 KernelForge evaluation."""

    model_id: str = DEFAULT_MODEL_ID
    dataset_split: str = "halobench"
    targets: str = ""
    adapter_path: str = ""
    expert_lora_paths: str = ""
    mimimo_control_plane_path: str = ""
    theseus_draft_path: str = ""
    max_tokens: int = 2560
    seed: int = 42
    allow_tf32: bool = False
    all_promoted_kernels: bool = True
    output_json: str = "/tmp/modal_kernelforge_eval_result.json"

    def build_eval_command(self, python_bin: str = sys.executable) -> list[str]:
        """Construct the ``eval_kernelforge.py`` CLI command for this spec."""
        cmd = [
            python_bin,
            "scripts/environments/inference/eval_kernelforge.py",
            "--model_id",
            self.model_id,
            "--dataset_split",
            self.dataset_split,
            "--max_tokens",
            str(int(self.max_tokens)),
            "--seed",
            str(int(self.seed)),
            "--output_json",
            self.output_json,
        ]
        if self.targets:
            cmd.extend(["--targets", self.targets])
        if self.adapter_path:
            cmd.extend(["--adapter_path", self.adapter_path])
        if self.expert_lora_paths:
            cmd.extend(["--expert_lora_paths", self.expert_lora_paths])
        if self.mimimo_control_plane_path:
            cmd.extend(["--mimimo_control_plane_path", self.mimimo_control_plane_path])
        if self.theseus_draft_path:
            cmd.extend(["--theseus_draft_path", self.theseus_draft_path])
        if not self.allow_tf32:
            cmd.append("--no-allow_tf32")
        return cmd

    def build_runtime_env(self, base_env: dict[str, str] | None = None) -> dict[str, str]:
        """Return container environment overrides with persistent caches and promoted-kernel switch."""
        env = dict(base_env if base_env is not None else os.environ)
        env.setdefault("HF_HOME", "/vol/hf")
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", "/vol/inductor_sm90")
        env.setdefault("TRITON_CACHE_DIR", "/vol/triton_sm90")
        if self.all_promoted_kernels:
            env[ALL_PROMOTED_ENV_VAR] = "1"
        return env


def build_candidate_bench_command(
    candidates: list[str],
    *,
    output_json: str = "/tmp/modal_candidate_bench_result.json",
    allow_tf32: bool = False,
    warmup_iters: int = 10,
    bench_iters: int = 50,
    python_bin: str = sys.executable,
) -> list[str]:
    """Build the ``bench_candidate_kernel_promotions.py`` CLI command."""
    if not candidates:
        raise ValueError("At least one candidate spec ('target_id=path[:selector]') is required.")
    cmd = [
        python_bin,
        "scripts/environments/preparation/bench_candidate_kernel_promotions.py",
        "--warmup-iters",
        str(int(warmup_iters)),
        "--bench-iters",
        str(int(bench_iters)),
        "--output-json",
        output_json,
    ]
    if allow_tf32:
        cmd.append("--allow-tf32")
    for cand in candidates:
        cmd.extend(["--candidate", cand])
    return cmd


def collect_modal_secret_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """Forward only non-empty allowlisted API credentials from the local environment."""
    src = environ if environ is not None else os.environ
    return {k: v for k in SECRET_ENV_KEYS if (v := src.get(k, "").strip())}


if modal is not None:  # pragma: no cover - exercised via Modal CLI on GPU hosts
    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
    halo_image = modal.Image.from_registry(HALO_IMAGE_URI)
    _secret_env = collect_modal_secret_env()
    _secrets = [modal.Secret.from_dict(_secret_env)] if _secret_env else []

    @app.function(gpu="H200", image=halo_image, volumes={"/vol": vol}, secrets=_secrets, timeout=3600)
    def run_eval_remote(repo_root_in_vol: str, spec_dict: dict[str, Any]) -> dict[str, Any]:
        vol.reload()
        spec = ModalKernelForgeEvalSpec(**spec_dict)
        cmd = spec.build_eval_command(python_bin=sys.executable)
        env = spec.build_runtime_env()
        logger.info("Executing Modal H200 eval: %s", shlex.join(cmd))
        proc = subprocess.run(cmd, cwd=repo_root_in_vol, env=env, capture_output=True, text=True, check=False)
        result: dict[str, Any] = {
            "returncode": proc.returncode,
            "cmd": cmd,
            "stdout_tail": proc.stdout[-4000:],
            "stderr_tail": proc.stderr[-4000:],
            "spec": asdict(spec),
        }
        out_path = Path(spec.output_json)
        if out_path.is_file():
            result["payload"] = json.loads(out_path.read_text(encoding="utf-8"))
        vol.commit()
        return result

    @app.function(gpu="H200", image=halo_image, volumes={"/vol": vol}, secrets=_secrets, timeout=1800)
    def run_candidate_bench_remote(
        repo_root_in_vol: str,
        candidates: list[str],
        allow_tf32: bool = False,
        warmup_iters: int = 10,
        bench_iters: int = 50,
    ) -> dict[str, Any]:
        vol.reload()
        out_json = "/tmp/modal_candidate_bench_result.json"
        cmd = build_candidate_bench_command(
            candidates,
            output_json=out_json,
            allow_tf32=allow_tf32,
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
            python_bin=sys.executable,
        )
        env = ModalKernelForgeEvalSpec().build_runtime_env()
        proc = subprocess.run(cmd, cwd=repo_root_in_vol, env=env, capture_output=True, text=True, check=False)
        result: dict[str, Any] = {
            "returncode": proc.returncode,
            "cmd": cmd,
            "stdout_tail": proc.stdout[-4000:],
            "stderr_tail": proc.stderr[-4000:],
        }
        out_path = Path(out_json)
        if out_path.is_file():
            result["payload"] = json.loads(out_path.read_text(encoding="utf-8"))
        vol.commit()
        return result

    @app.local_entrypoint()
    def main(
        mode: str = "eval",
        repo_root_in_vol: str = "/vol/halo",
        model_id: str = DEFAULT_MODEL_ID,
        dataset_split: str = "halobench",
        targets: str = "",
        adapter_path: str = "",
        expert_lora_paths: str = "",
        mimimo_control_plane_path: str = "",
        theseus_draft_path: str = "",
        candidates_csv: str = "",
        allow_tf32: bool = False,
        all_promoted_kernels: bool = True,
        out_dir: str = DEFAULT_OUT_DIR,
    ) -> None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        if mode == "bench_candidates":
            candidates = [c.strip() for c in candidates_csv.split(",") if c.strip()]
            res = run_candidate_bench_remote.remote(
                repo_root_in_vol=repo_root_in_vol,
                candidates=candidates,
                allow_tf32=allow_tf32,
            )
            dest = out_path / "modal_candidate_bench_result.json"
        else:
            spec = ModalKernelForgeEvalSpec(
                model_id=model_id,
                dataset_split=dataset_split,
                targets=targets,
                adapter_path=adapter_path,
                expert_lora_paths=expert_lora_paths,
                mimimo_control_plane_path=mimimo_control_plane_path,
                theseus_draft_path=theseus_draft_path,
                allow_tf32=allow_tf32,
                all_promoted_kernels=all_promoted_kernels,
            )
            res = run_eval_remote.remote(repo_root_in_vol=repo_root_in_vol, spec_dict=asdict(spec))
            dest = out_path / "modal_kernelforge_eval_result.json"
        dest.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        logger.info("Wrote Modal run receipt to %s (rc=%s)", dest, res.get("returncode"))
