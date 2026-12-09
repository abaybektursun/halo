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
"""Zero-tunnel Modal H200 Split-Plane Worker for KernelForge Tandem v2 HaloBench evaluation.

Architecture:
  - Remote GPU plane (Modal H200, ``public.ecr.aws/whitecircle/halo:hopper-1.3.0``):
    Hosts ``Inkling-2-Mini`` + the ``V7.5-Soup`` looped-core LoRA adapter (serving both fine-tuned
    and base arms from a single resident model via ``disable_adapter``), a persistent
    ``CUDAZygotePool`` verifier, optional live White Circle policy gating, and persistent
    ``/vol`` TorchInductor + Triton FX graph cache archives (cutting warm container boot +
    ``torch.compile`` decode graph warmup from ~304 s cold to ~24.9 s warm).
  - Local CPU plane (Modal ``local_entrypoint``):
    Starts a loopback HTTP RPC proxy forwarding ``/warmup``, ``/prewarm_target``,
    ``/generate_batch``, and ``/evaluate`` to the warm Modal H200 container, then drives the
    6-arm 2x3 HaloBench Tandem orchestrator locally so frontier architect calls run on the caller
    host with zero SSH tunnels.

Usage:
    modal run scripts/environments/evaluation/modal_tandem_worker.py \\
        --run-tag tandem_v22_h200 \\
        --repo-tar /vol/tandem_v2_staging/repo.tar.gz \\
        --adapter-dir /vol/tandem_v2_staging/v75_soup_champion_looped_core \\
        --targets divergences_generalized_jsd,muse_spark_residual_gate \\
        --arms 2x3 \\
        --seeds 42
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from halo.env import data_path

try:
    import modal
except ImportError:  # pragma: no cover - optional dependency unless running on Modal
    modal = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]

APP_NAME = "halo-tandem-v2-h200"
VOL_NAME = "halo-v3-cache"
HALO_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEFAULT_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DEFAULT_VOLUME_MODEL_PATH = "/vol/models/Inkling-2-Mini"
DEFAULT_REPO_TAR = "/vol/tandem_v2_staging/repo.tar.gz"
DEFAULT_ADAPTER_DIR = "/vol/tandem_v2_staging/v75_soup_champion_looped_core"
DEFAULT_OUT_DIR = data_path("tandem_v2_modal")

LOCAL_INDUCTOR_DIR = "/tmp/inductor_sm90"
LOCAL_TRITON_DIR = "/tmp/triton_sm90"
SECRET_ENV_KEYS: tuple[str, ...] = ("HF_TOKEN", "WHITECIRCLE_API_KEY")
H200_MODAL_HOURLY_USD = 4.54


@dataclass(frozen=True)
class ModalTandemConfig:
    """Configuration for the Modal H200 split-plane Tandem worker and compile cache layout."""

    app_name: str = APP_NAME
    volume_name: str = VOL_NAME
    image_uri: str = HALO_IMAGE_URI
    model_id: str = DEFAULT_MODEL_ID
    repo_tar: str = DEFAULT_REPO_TAR
    adapter_dir: str = DEFAULT_ADAPTER_DIR
    batch_size: int = 2
    max_tokens: int = 3072
    max_cache_len: int = 12288
    compile_decode_mode: str = "default"
    eval_timeout_s: int = 180
    whitecircle_gate: bool = True

    def cache_tag(self) -> str:
        """Deterministic TorchInductor/Triton cache key matching decode compile geometry."""
        return f"bs{int(self.batch_size)}_mcl{int(self.max_cache_len)}_mt{int(self.max_tokens)}"

    def compile_cache_paths(self, staging_root: str = "/vol/tandem_v2_staging") -> dict[str, str]:
        """Return persistent Modal Volume paths for Inductor and Triton cache archives."""
        cache_dir = f"{staging_root.rstrip('/')}/compile_cache_{self.cache_tag()}"
        return {
            "cache_dir": cache_dir,
            "inductor_tar": f"{cache_dir}/inductor.tar.gz",
            "triton_tar": f"{cache_dir}/triton.tar.gz",
        }


def parse_dotenv_secrets(
    keys: tuple[str, ...] = SECRET_ENV_KEYS,
    *,
    environ: dict[str, str] | None = None,
    candidate_env_files: tuple[Path, ...] | None = None,
) -> dict[str, str]:
    """Read non-empty secret values from the process environment or local ``.env`` files."""
    env_map = os.environ if environ is None else environ
    env_files = (Path.cwd() / ".env", REPO_ROOT / ".env") if candidate_env_files is None else candidate_env_files
    resolved: dict[str, str] = {}
    for key in keys:
        val = str(env_map.get(key, "")).strip()
        if not val:
            for env_path in env_files:
                if not env_path.is_file():
                    continue
                for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if line.startswith(f"{key}="):
                        val = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
                if val:
                    break
        if val:
            resolved[key] = val
    return resolved


def _load_local_secrets() -> list[Any]:
    if modal is None:
        return []
    env_vals = parse_dotenv_secrets() if modal.is_local() else parse_dotenv_secrets(candidate_env_files=())
    return [modal.Secret.from_dict(env_vals)] if env_vals else []


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _rpc_post(rpc_url: str, path: str, payload: dict[str, Any], timeout_s: float = 1800.0) -> Any:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{rpc_url.rstrip('/')}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        out = json.loads(resp.read().decode("utf-8"))
    if not out.get("ok"):
        raise RuntimeError(f"Modal RPC {path} failed: {out.get('error')}")
    return out["result"]


class RemoteModalLocalGenerator:
    """Client adapter exposing a warm Modal H200 worker behind ``LocalInklingCandidateGenerator``'s interface."""

    def __init__(self, rpc_url: str, *, use_ft: bool, label: str, adapter_path: str | None = None) -> None:
        self._rpc_url = rpc_url
        self._use_ft = use_ft
        self.model_id = label
        self.adapter_path = adapter_path
        self.shared_from: Any = None

    def warmup(self, *, batch_size: int | None = None) -> float:
        res = _rpc_post(self._rpc_url, "/warmup", {"batch_size": int(batch_size or 2)})
        logger.info("[ModalTandem] Remote H200 warmup completed in %ss", res["warmup_s"])
        return float(res["warmup_s"])

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        arm: str,
        target: Any,
    ) -> Any:
        return self.generate_batch(
            system_prompt=system_prompt,
            user_prompts=[user_prompt],
            seeds=[seed],
            arm=arm,
            target=target,
        )[0]

    def generate_batch(
        self,
        *,
        system_prompt: str,
        user_prompts: list[str],
        seeds: list[int],
        arm: str,
        target: Any,
    ) -> list[Any]:
        from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (  # noqa: PLC0415
            GenerationResult,
        )

        t0 = time.monotonic()
        raw_list = _rpc_post(
            self._rpc_url,
            "/generate_batch",
            {
                "use_ft": self._use_ft,
                "system_prompt": system_prompt,
                "user_prompts": list(user_prompts),
                "seeds": [int(s) for s in seeds],
                "arm": arm,
                "target_id": target.target_id,
            },
        )
        logger.info(
            "[ModalTandem] generate_batch(ft=%s, arm=%s, target=%s, K=%d) -> %.1fs",
            self._use_ft,
            arm,
            target.target_id,
            len(user_prompts),
            time.monotonic() - t0,
        )
        return [GenerationResult(**item) for item in raw_list]


class RemoteModalEvaluator:
    """Client adapter forwarding target prewarm and Zygote verification to the Modal H200 worker."""

    def __init__(self, rpc_url: str) -> None:
        self._rpc_url = rpc_url

    def prewarm_target(self, target: Any, budget: Any) -> None:
        res = _rpc_post(
            self._rpc_url,
            "/prewarm_target",
            {"target_id": target.target_id, "budget_dict": budget.to_dict()},
        )
        logger.info("[ModalTandem] Prewarmed target=%s in %ss", target.target_id, res["prewarm_s"])

    def evaluate(
        self,
        *,
        target: Any,
        candidate_code: str,
        seed_code: str | None,
        seed: int,
        budget: Any,
        prompt_text: str = "",
        completion_text: str = "",
    ) -> Any:
        from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (  # noqa: PLC0415
            EvaluationResult,
        )

        raw = _rpc_post(
            self._rpc_url,
            "/evaluate",
            {
                "target_id": target.target_id,
                "candidate_code": candidate_code,
                "seed_code": seed_code,
                "seed": int(seed),
                "budget_dict": budget.to_dict(),
                "prompt_text": prompt_text,
                "completion_text": completion_text,
            },
        )
        raw["wc_violated_policies"] = tuple(raw.get("wc_violated_policies") or ())
        ev = EvaluationResult(**raw)
        logger.info(
            "[ModalTandem] eval(target=%s, pass=%s, spd=%.3fx, boundary=%s)",
            target.target_id,
            ev.passed_parity,
            ev.speedup,
            ev.failure_boundary or "ok",
        )
        return ev


def build_rpc_handler_class(worker: Any, *, default_batch_size: int = 2) -> type[BaseHTTPRequestHandler]:
    """Create a loopback HTTP RPC handler dispatching JSON POSTs to a Modal worker handle."""

    class _RpcHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            try:
                if self.path == "/warmup":
                    res: Any = worker.warmup.remote(int(body.get("batch_size", default_batch_size)))
                elif self.path == "/prewarm_target":
                    res = worker.prewarm_target.remote(str(body["target_id"]), dict(body["budget_dict"]))
                elif self.path == "/generate_batch":
                    res = worker.generate_batch.remote(
                        bool(body["use_ft"]),
                        str(body["system_prompt"]),
                        list(body["user_prompts"]),
                        list(body["seeds"]),
                        str(body["arm"]),
                        str(body["target_id"]),
                    )
                elif self.path == "/evaluate":
                    res = worker.evaluate.remote(
                        str(body["target_id"]),
                        str(body["candidate_code"]),
                        body.get("seed_code"),
                        int(body["seed"]),
                        dict(body["budget_dict"]),
                        str(body.get("prompt_text", "")),
                        str(body.get("completion_text", "")),
                    )
                else:
                    raise ValueError(f"Unknown RPC path: {self.path}")
                payload = json.dumps({"ok": True, "result": res}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except Exception as exc:
                err_payload = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_payload)))
                self.end_headers()
                self.wfile.write(err_payload)

    return _RpcHandler


def run_tandem_orchestration(
    *,
    rpc_url: str,
    run_tag: str,
    out_dir: str,
    targets: str,
    arms: str = "2x3",
    seeds: str = "42",
    max_rounds: int = 6,
    max_wall_clock_s: float = 420.0,
    max_total_usd: float = 1.20,
    local_candidates_per_round: int = 2,
    pregate_triton_repair: bool = True,
    surgical_patch_threshold_chars: int = 2500,
    frontier_escalate_after_stalls: int = 2,
    frontier_escalate_max_calls: int = 1,
    frontier_escalate_mode: str = "architect_plan",
    frontier_escalate_min_rel_gain: float = 0.03,
    tandem_architect_r0: bool = True,
    share_round0_seed: bool = True,
    resume: bool = True,
    adapter_label: str = "v75_soup_champion_looped_core",
    gpu_hourly_usd: float = H200_MODAL_HOURLY_USD,
) -> dict[str, Any]:
    """Run the local CPU 6-arm 2x3 Tandem orchestrator against the Modal H200 RPC endpoint."""
    from scripts.environments.evaluation import halobench_factorial  # noqa: PLC0415
    from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (  # noqa: PLC0415
        AgyFrontierGenerator,
        ClaudeCodeFrontierGenerator,
        MatchedBudgetSpec,
        resolve_arm_selection,
        resolve_suite_targets,
        run_halobench_3arm,
    )

    out_root = Path(out_dir) / run_tag
    out_root.mkdir(parents=True, exist_ok=True)
    trace_path = out_root / f"{run_tag}_trace.jsonl"
    annotated_path = out_root / f"{run_tag}_annotated.jsonl"
    ledger_path = out_root / f"{run_tag}_ledger.json"
    md_path = out_root / f"{run_tag}_factorial.md"

    req_tids = [s.strip() for s in targets.split(",") if s.strip()]
    resolved_targets, _ = resolve_suite_targets("all", req_tids)
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    selected_arms = resolve_arm_selection(
        arms,
        has_compare_frontier=True,
        has_local_ft=True,
        has_local_base=True,
    )

    budget = MatchedBudgetSpec.for_frontier_model(
        "claude-code:fable",
        max_wall_clock_s=max_wall_clock_s,
        max_total_usd=max_total_usd,
        gpu_hourly_usd=gpu_hourly_usd,
        target_arch="SM90",
    )
    compare_budget = MatchedBudgetSpec.for_frontier_model(
        "agy:gemini-4-neon-medium",
        max_wall_clock_s=max_wall_clock_s,
        max_total_usd=max_total_usd,
        gpu_hourly_usd=gpu_hourly_usd,
        target_arch="SM90",
    )

    frontier_gen = ClaudeCodeFrontierGenerator(model="claude-code:fable", request_timeout=300.0)
    compare_gen = AgyFrontierGenerator(model="agy:gemini-4-neon-medium", request_timeout=300.0)
    ft_gen = RemoteModalLocalGenerator(
        rpc_url,
        use_ft=True,
        label=adapter_label,
        adapter_path=adapter_label,
    )
    base_gen = RemoteModalLocalGenerator(
        rpc_url,
        use_ft=False,
        label=DEFAULT_MODEL_ID,
        adapter_path=None,
    )
    base_gen.shared_from = ft_gen
    evaluator = RemoteModalEvaluator(rpc_url)

    t0 = time.monotonic()
    ledger = run_halobench_3arm(
        targets=resolved_targets,
        budget=budget,
        compare_budget=compare_budget,
        seeds=seed_list,
        arms=selected_arms,
        frontier_generator=frontier_gen,
        compare_frontier_generator=compare_gen,
        local_ft_generator=ft_gen,
        local_base_generator=base_gen,
        evaluator=evaluator,
        max_rounds=max_rounds,
        trace_jsonl_path=trace_path,
        resume=resume,
        annotated_jsonl_path=annotated_path,
        dataset_split="halobench_eval_holdout",
        eval_suite="halobench",
        run_id=run_tag,
        frontier_model_id="Fable 5.2 (Claude Code)",
        compare_frontier_model_id="Neon (agy:gemini-4-neon-medium)",
        local_ft_label="KernelForge V7.5-Soup",
        local_base_label="Inkling-2-Mini Base",
        local_candidates_per_round=local_candidates_per_round,
        share_round0_seed=share_round0_seed,
        pregate_triton_repair=pregate_triton_repair,
        surgical_patch_threshold_chars=surgical_patch_threshold_chars,
        frontier_escalate_after_stalls=frontier_escalate_after_stalls,
        frontier_escalate_max_calls=frontier_escalate_max_calls,
        frontier_escalate_mode=frontier_escalate_mode,
        frontier_escalate_min_rel_gain=frontier_escalate_min_rel_gain,
        tandem_architect_r0=tandem_architect_r0,
    )
    elapsed_s = time.monotonic() - t0
    ledger["wall_clock_total_s"] = round(elapsed_s, 2)
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

    ms = ledger.get("multiseed_summary") or {}
    fac = ms.get("factorial_2x3")
    if isinstance(fac, dict):
        md_txt = halobench_factorial.format_factorial_2x3_markdown(fac)
        md_path.write_text(md_txt.rstrip() + "\n", encoding="utf-8")

    logger.info("[ModalTandem] Completed %s in %.1fs -> %s", run_tag, elapsed_s, ledger_path)
    return ledger


if modal is not None:  # pragma: no cover - requires live Modal SDK runtime
    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
    halo_image = modal.Image.from_registry(HALO_IMAGE_URI).env(
        {
            "HF_HOME": "/tmp/hf",
            "TORCHINDUCTOR_CACHE_DIR": LOCAL_INDUCTOR_DIR,
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
            "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
            "TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE": "1",
            "TRITON_CACHE_DIR": LOCAL_TRITON_DIR,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )

    @app.cls(
        gpu="H200",
        image=halo_image,
        volumes={"/vol": vol},
        secrets=_load_local_secrets(),
        timeout=5400,
        scaledown_window=900,
    )
    class TandemH200Worker:
        """Warm Modal H200 worker serving Inkling-2-Mini generation and Zygote verification."""

        repo_tar: str = modal.parameter(default=DEFAULT_REPO_TAR)
        adapter_dir: str = modal.parameter(default=DEFAULT_ADAPTER_DIR)
        model_id: str = modal.parameter(default=DEFAULT_MODEL_ID)
        batch_size: int = modal.parameter(default=2)
        max_tokens: int = modal.parameter(default=3072)
        max_cache_len: int = modal.parameter(default=12288)
        compile_decode_mode: str = modal.parameter(default="default")
        eval_timeout_s: int = modal.parameter(default=180)
        whitecircle_gate: int = modal.parameter(default=1)

        @modal.enter()
        def boot(self) -> None:
            t0 = time.monotonic()
            vol.reload()
            for directory in ("/tmp/wt", "/tmp/hf", LOCAL_INDUCTOR_DIR, LOCAL_TRITON_DIR, "/models", "/workspace"):
                os.makedirs(directory, exist_ok=True)

            cfg = ModalTandemConfig(
                repo_tar=self.repo_tar,
                adapter_dir=self.adapter_dir,
                model_id=self.model_id,
                batch_size=int(self.batch_size),
                max_tokens=int(self.max_tokens),
                max_cache_len=int(self.max_cache_len),
                compile_decode_mode=self.compile_decode_mode,
                eval_timeout_s=int(self.eval_timeout_s),
                whitecircle_gate=bool(int(self.whitecircle_gate)),
            )
            cache_paths = cfg.compile_cache_paths()
            self._cache_tag = cfg.cache_tag()
            self._vol_cache_dir = cache_paths["cache_dir"]
            self._ind_tar = cache_paths["inductor_tar"]
            self._tri_tar = cache_paths["triton_tar"]
            self._cache_hit = False
            if os.path.exists(self._ind_tar) and os.path.getsize(self._ind_tar) > 0:
                subprocess.run(["tar", "-xzf", self._ind_tar, "-C", LOCAL_INDUCTOR_DIR], check=False)
                if os.path.exists(self._tri_tar) and os.path.getsize(self._tri_tar) > 0:
                    subprocess.run(["tar", "-xzf", self._tri_tar, "-C", LOCAL_TRITON_DIR], check=False)
                self._cache_hit = True
                logger.info("[ModalTandem H200] Restored compile cache %s from /vol", self._cache_tag)

            resolved_model_id = self.model_id
            if os.path.isdir(DEFAULT_VOLUME_MODEL_PATH):
                if not os.path.exists("/models/Inkling-2-Mini"):
                    os.symlink(DEFAULT_VOLUME_MODEL_PATH, "/models/Inkling-2-Mini")
                resolved_model_id = "/models/Inkling-2-Mini"

            if self.repo_tar and os.path.isfile(self.repo_tar):
                shutil.rmtree("/tmp/wt", ignore_errors=True)
                os.makedirs("/tmp/wt", exist_ok=True)
                subprocess.run(["tar", "-xzf", self.repo_tar, "-C", "/tmp/wt"], check=True)
                for sub in ("halo", "scripts", "examples", "tests"):
                    src = os.path.join("/tmp/wt", sub)
                    dst = os.path.join("/workspace", sub)
                    if os.path.exists(src):
                        shutil.copytree(src, dst, dirs_exist_ok=True)

            resolved_adapter = self.adapter_dir
            if os.path.isdir(self.adapter_dir):
                local_adapter = "/tmp/adapter_v75_soup"
                shutil.rmtree(local_adapter, ignore_errors=True)
                shutil.copytree(self.adapter_dir, local_adapter)
                resolved_adapter = local_adapter

            if "/workspace" not in sys.path:
                sys.path.insert(0, "/workspace")
            import halo  # noqa: PLC0415

            halo_pkg_dir = os.path.dirname(halo.__file__)
            if os.path.isdir("/tmp/wt/halo") and os.path.realpath(halo_pkg_dir) != os.path.realpath("/workspace/halo"):
                shutil.copytree("/tmp/wt/halo", halo_pkg_dir, dirs_exist_ok=True)

            from halo.environments.tasks.kernelforge.zygote_verifier import CUDAZygotePool  # noqa: PLC0415
            from scripts.environments.evaluation import benchmark_frontier_vs_kernelforge as bf  # noqa: PLC0415

            self._bf = bf
            self._targets = bf._build_all_target_registry()
            self._ft_gen = bf.LocalInklingCandidateGenerator(
                model_id=resolved_model_id,
                adapter_path=resolved_adapter,
                merge_adapter=False,
                max_tokens=int(self.max_tokens),
                max_cache_len=int(self.max_cache_len),
                batch_size=max(1, int(self.batch_size)),
                compile_decode_mode=(self.compile_decode_mode or None),
                force_python_code_fence=False,
            )
            self._base_gen = bf.LocalInklingCandidateGenerator(
                model_id=resolved_model_id,
                shared_from=self._ft_gen,
                use_base_via_disable_adapter=True,
                max_tokens=int(self.max_tokens),
                max_cache_len=int(self.max_cache_len),
                batch_size=max(1, int(self.batch_size)),
                compile_decode_mode=(self.compile_decode_mode or None),
                force_python_code_fence=False,
            )
            wc_scorer = None
            if int(self.whitecircle_gate) != 0 and os.environ.get("WHITECIRCLE_API_KEY"):
                wc_scorer = bf._build_live_whitecircle_scorer(None, repo_root=Path("/workspace"))
            self._pool = CUDAZygotePool(
                num_workers=1,
                allow_tf32=False,
                eval_timeout_s=float(self.eval_timeout_s),
            )
            self._pool.__enter__()
            self._evaluator = bf.ZygoteCandidateEvaluator(
                self._pool,
                whitecircle_scorer=wc_scorer,
                eval_timeout_s=float(self.eval_timeout_s),
            )
            logger.info(
                "[ModalTandem H200] Booted in %.1fs (bs=%d, mt=%d, cache_hit=%s)",
                time.monotonic() - t0,
                int(self.batch_size),
                int(self.max_tokens),
                self._cache_hit,
            )

        @modal.exit()
        def teardown(self) -> None:
            if hasattr(self, "_pool") and self._pool is not None:
                with contextlib.suppress(Exception):
                    self._pool.__exit__(None, None, None)

        @modal.method()
        def warmup(self, batch_size: int) -> dict[str, Any]:
            dt = float(self._ft_gen.warmup(batch_size=max(1, int(batch_size))))
            if not self._cache_hit and self.compile_decode_mode:
                try:
                    os.makedirs(self._vol_cache_dir, exist_ok=True)
                    subprocess.run(["tar", "-czf", self._ind_tar, "-C", LOCAL_INDUCTOR_DIR, "."], check=False)
                    subprocess.run(["tar", "-czf", self._tri_tar, "-C", LOCAL_TRITON_DIR, "."], check=False)
                    vol.commit()
                    self._cache_hit = True
                    logger.info("[ModalTandem H200] Saved compile cache %s to /vol", self._cache_tag)
                except Exception as exc:
                    logger.warning("[ModalTandem H200] Failed to persist compile cache: %s", exc)
            return {"warmup_s": round(dt, 3)}

        @modal.method()
        def prewarm_target(self, target_id: str, budget_dict: dict[str, Any]) -> dict[str, Any]:
            target = self._targets[target_id]
            budget = self._bf.MatchedBudgetSpec(**budget_dict)
            t0 = time.monotonic()
            self._evaluator.prewarm_target(target, budget)
            return {"prewarm_s": round(time.monotonic() - t0, 3)}

        @modal.method()
        def generate_batch(
            self,
            use_ft: bool,
            system_prompt: str,
            user_prompts: list[str],
            seeds: list[int],
            arm: str,
            target_id: str,
        ) -> list[dict[str, Any]]:
            target = self._targets[target_id]
            gen = self._ft_gen if use_ft else self._base_gen
            if len(user_prompts) == 1:
                res_list = [
                    gen.generate(
                        system_prompt=system_prompt,
                        user_prompt=user_prompts[0],
                        seed=int(seeds[0]),
                        arm=arm,
                        target=target,
                    )
                ]
            else:
                res_list = list(
                    gen.generate_batch(
                        system_prompt=system_prompt,
                        user_prompts=user_prompts,
                        seeds=[int(s) for s in seeds],
                        arm=arm,
                        target=target,
                    )
                )
            return [asdict(r) for r in res_list]

        @modal.method()
        def evaluate(
            self,
            target_id: str,
            candidate_code: str,
            seed_code: str | None,
            seed: int,
            budget_dict: dict[str, Any],
            prompt_text: str,
            completion_text: str,
        ) -> dict[str, Any]:
            target = self._targets[target_id]
            budget = self._bf.MatchedBudgetSpec(**budget_dict)
            ev = self._evaluator.evaluate(
                target=target,
                candidate_code=candidate_code,
                seed_code=seed_code,
                seed=int(seed),
                budget=budget,
                prompt_text=prompt_text,
                completion_text=completion_text,
            )
            payload = asdict(ev)
            payload["wc_violated_policies"] = list(payload.get("wc_violated_policies") or ())
            return payload

    @app.local_entrypoint()
    def main(
        run_tag: str = "tandem_v22_h200",
        repo_tar: str = DEFAULT_REPO_TAR,
        adapter_dir: str = DEFAULT_ADAPTER_DIR,
        model_id: str = DEFAULT_MODEL_ID,
        targets: str = "divergences_generalized_jsd,muse_spark_residual_gate",
        arms: str = "2x3",
        seeds: str = "42",
        max_rounds: int = 6,
        max_wall_clock_s: float = 420.0,
        max_total_usd: float = 1.20,
        local_candidates_per_round: int = 2,
        local_max_tokens: int = 3072,
        pregate_triton_repair: bool = True,
        surgical_patch_threshold_chars: int = 2500,
        frontier_escalate_after_stalls: int = 2,
        frontier_escalate_max_calls: int = 1,
        frontier_escalate_mode: str = "architect_plan",
        frontier_escalate_min_rel_gain: float = 0.03,
        tandem_architect_r0: bool = True,
        share_round0_seed: bool = True,
        resume: bool = True,
        out_dir: str = DEFAULT_OUT_DIR,
    ) -> None:
        worker = TandemH200Worker(
            repo_tar=repo_tar,
            adapter_dir=adapter_dir,
            model_id=model_id,
            batch_size=max(1, int(local_candidates_per_round)),
            max_tokens=int(local_max_tokens),
            max_cache_len=12288,
            compile_decode_mode="default",
            eval_timeout_s=180,
            whitecircle_gate=1,
        )

        port = _pick_free_port()
        handler_cls = build_rpc_handler_class(worker, default_batch_size=max(1, int(local_candidates_per_round)))
        srv = ThreadingHTTPServer(("127.0.0.1", port), handler_cls)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        rpc_url = f"http://127.0.0.1:{port}"
        logger.info("[ModalTandem] Loopback RPC proxy listening on %s", rpc_url)
        try:
            run_tandem_orchestration(
                rpc_url=rpc_url,
                run_tag=run_tag,
                out_dir=out_dir,
                targets=targets,
                arms=arms,
                seeds=seeds,
                max_rounds=max_rounds,
                max_wall_clock_s=max_wall_clock_s,
                max_total_usd=max_total_usd,
                local_candidates_per_round=local_candidates_per_round,
                pregate_triton_repair=pregate_triton_repair,
                surgical_patch_threshold_chars=surgical_patch_threshold_chars,
                frontier_escalate_after_stalls=frontier_escalate_after_stalls,
                frontier_escalate_max_calls=frontier_escalate_max_calls,
                frontier_escalate_mode=frontier_escalate_mode,
                frontier_escalate_min_rel_gain=frontier_escalate_min_rel_gain,
                tandem_architect_r0=tandem_architect_r0,
                share_round0_seed=share_round0_seed,
                resume=resume,
                adapter_label=Path(adapter_dir).name or "v75_soup_champion_looped_core",
            )
        finally:
            srv.shutdown()
            srv.server_close()
