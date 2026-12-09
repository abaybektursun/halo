#!/usr/bin/env python
"""Fast-fail (<20s) Colab GPU preflight & decode micro-benchmark for KernelForge Inkling-2-Mini runs.

Designed to run on a Colab ``H100 --high-mem`` or ``G4`` session (via ``cb session``)
BEFORE committing to any long SDPG/GRPO training or evaluation run:
  - Phase 1 (<5s): checks GPU name, SM capability, VRAM, host RAM, free disk,
    CUDA / PyTorch / transformers / peft / trl / triton versions, ``F.grouped_mm``
    execution, and HF token / local model cache availability.
  - Phase 2 (optional ``--bench_decode``): runs an 8-prompt x 128-token micro-benchmark
    comparing eager decode vs ``StaticCache + torch.compile(mode="default")`` with
    ``ThinkCapTransitionProcessor`` and prints exact ``ms/step``, ``tok/s``, peak VRAM,
    and transition PASS/FAIL.
  - Supports ``--cpu_check`` dry-run mode for fast CPU verification.
  - Exits non-zero immediately on any incompatibility so zero GPU seconds are wasted.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# Ensure repo root is importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.environments.inference.fast_inkling2_decode import check_grouped_mm_available  # noqa: E402
from scripts.environments.inference.local_hf_generator import (  # noqa: E402
    ThinkCapTransitionProcessor,
    _GenerationTimingProcessor,
    load_local_hf_model_and_tokenizer,
)

DEFAULT_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
REQUIRED_GPU_PACKAGES = ("torch", "transformers", "peft", "trl", "triton")
REQUIRED_CPU_PACKAGES = ("torch", "transformers")


def _probe_package_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            mod = importlib.import_module(name)
            versions[name] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            versions[name] = None
    return versions


def _probe_host_ram_gb() -> tuple[float, float]:
    """Return ``(total_gb, available_gb)`` on Linux without requiring psutil."""
    total_kb = 0
    avail_kb = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
        if total_kb > 0:
            return round(total_kb / (1024 * 1024), 2), round(avail_kb / (1024 * 1024), 2)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        total_gb = round((pages * page_size) / (1024**3), 2)
        return total_gb, total_gb
    except Exception:
        return 0.0, 0.0


def _probe_disk_free_gb(path: str | Path) -> float:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    usage = shutil.disk_usage(p)
    return round(usage.free / (1024**3), 2)


def _probe_hf_token_and_cache(model_id: str) -> dict[str, Any]:
    env_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    token_file = hf_home / "token"
    file_token = token_file.is_file() and bool(token_file.read_text(encoding="utf-8", errors="replace").strip())

    model_path = Path(model_id)
    local_dir_exists = model_path.is_dir()
    hub_dir = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub")))
    repo_slug = f"models--{model_id.replace('/', '--')}"
    hub_cache_dir = hub_dir / repo_slug
    snapshots_dir = hub_cache_dir / "snapshots"
    hub_cached = snapshots_dir.is_dir() and any(snapshots_dir.iterdir())
    return {
        "hf_token_present": env_token or file_token,
        "hf_token_source": "env" if env_token else ("file" if file_token else "none"),
        "model_id": model_id,
        "local_model_dir_exists": local_dir_exists,
        "hf_hub_cache_present": hub_cached,
        "hf_hub_cache_dir": str(hub_cache_dir),
    }


def _probe_gpu() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "cuda_version": getattr(torch.version, "cuda", None),
            "device_count": 0,
            "gpu_name": None,
            "sm_capability": None,
            "vram_total_gb": 0.0,
            "vram_free_gb": 0.0,
        }
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    free_b, total_b = torch.cuda.mem_get_info(idx)
    return {
        "cuda_available": True,
        "cuda_version": getattr(torch.version, "cuda", None),
        "device_count": torch.cuda.device_count(),
        "gpu_name": props.name,
        "sm_capability": f"SM {props.major}.{props.minor}",
        "sm_tuple": [int(props.major), int(props.minor)],
        "vram_total_gb": round(total_b / (1024**3), 2),
        "vram_free_gb": round(free_b / (1024**3), 2),
    }


def run_env_preflight(
    *,
    cpu_check: bool = False,
    model_id: str = DEFAULT_MODEL_ID,
    min_vram_gb: float = 70.0,
    min_ram_gb: float | None = None,
    min_disk_gb: float | None = None,
    require_hf_token: bool = False,
    require_grouped_mm: bool = False,
) -> dict[str, Any]:
    """Run <5s hardware, package, grouped_mm, and HF cache preflight checks."""
    t0 = time.perf_counter()
    failures: list[str] = []
    warnings: list[str] = []

    gpu = _probe_gpu()
    ram_total_gb, ram_avail_gb = _probe_host_ram_gb()
    disk_cwd_gb = _probe_disk_free_gb(Path.cwd())
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    disk_cache_gb = _probe_disk_free_gb(hf_home)
    packages = _probe_package_versions(REQUIRED_GPU_PACKAGES)
    hf_status = _probe_hf_token_and_cache(model_id)

    has_grouped_mm_attr = hasattr(F, "grouped_mm")
    if gpu["cuda_available"] and not cpu_check:
        gmm_ok, gmm_detail = check_grouped_mm_available("cuda")
    else:
        gmm_ok, gmm_detail = has_grouped_mm_attr, ("symbol_present_cpu_mode" if has_grouped_mm_attr else "missing")

    req_pkgs = REQUIRED_CPU_PACKAGES if cpu_check else REQUIRED_GPU_PACKAGES
    for pkg in req_pkgs:
        if packages.get(pkg) is None:
            failures.append(f"Missing required package: {pkg}")
    if cpu_check:
        for pkg in REQUIRED_GPU_PACKAGES:
            if pkg not in req_pkgs and packages.get(pkg) is None:
                warnings.append(f"Optional GPU-mode package absent on CPU host: {pkg}")

    if not cpu_check:
        if not gpu["cuda_available"]:
            failures.append("CUDA GPU not available (pass --cpu_check for CPU dry-run)")
        elif gpu["vram_total_gb"] < min_vram_gb:
            failures.append(
                f"GPU VRAM {gpu['vram_total_gb']:.2f} GB < required {min_vram_gb:.1f} GB ({gpu['gpu_name']})"
            )

    eff_min_ram = (8.0 if cpu_check else 32.0) if min_ram_gb is None else float(min_ram_gb)
    if ram_total_gb > 0 and ram_total_gb < eff_min_ram:
        failures.append(f"Host RAM {ram_total_gb:.2f} GB < required {eff_min_ram:.1f} GB")

    eff_min_disk = (2.0 if cpu_check else 30.0) if min_disk_gb is None else float(min_disk_gb)
    if min(disk_cwd_gb, disk_cache_gb) < eff_min_disk:
        failures.append(
            f"Free disk too low: cwd={disk_cwd_gb:.2f} GB, hf_cache={disk_cache_gb:.2f} GB < {eff_min_disk:.1f} GB"
        )

    if not has_grouped_mm_attr:
        failures.append("torch.nn.functional.grouped_mm missing in this PyTorch build")
    elif not cpu_check and not gmm_ok:
        msg = f"F.grouped_mm CUDA bf16 probe failed: {gmm_detail}"
        if require_grouped_mm:
            failures.append(msg)
        else:
            warnings.append(msg + " (will fall back to batched_mm)")

    if require_hf_token and not (
        hf_status["hf_token_present"] or hf_status["local_model_dir_exists"] or hf_status["hf_hub_cache_present"]
    ):
        failures.append(f"No HF token and model {model_id!r} not found in local dir or HF cache")
    elif not (
        hf_status["hf_token_present"] or hf_status["local_model_dir_exists"] or hf_status["hf_hub_cache_present"]
    ):
        warnings.append(f"HF token absent and model {model_id!r} not cached locally yet")

    elapsed_s = round(time.perf_counter() - t0, 3)
    return {
        "ok": len(failures) == 0,
        "mode": "cpu_check" if cpu_check else "gpu_preflight",
        "elapsed_s": elapsed_s,
        "gpu": gpu,
        "host_ram_total_gb": ram_total_gb,
        "host_ram_avail_gb": ram_avail_gb,
        "disk_free_cwd_gb": disk_cwd_gb,
        "disk_free_cache_gb": disk_cache_gb,
        "packages": packages,
        "grouped_mm": {
            "symbol_present": has_grouped_mm_attr,
            "runtime_ok": bool(gmm_ok),
            "detail": gmm_detail,
        },
        "hf": hf_status,
        "warnings": warnings,
        "failures": failures,
    }


def _build_synthetic_inkling_model(device: str) -> tuple[Any, dict[str, int]]:
    """Construct a tiny real Inkling2LoopForCausalLM for fast decode & ThinkCapTransitionProcessor verification."""
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig  # noqa: PLC0415

    try:
        from halo.models.families.inkling2 import apply_inkling2_patches  # noqa: PLC0415

        apply_inkling2_patches()
    except Exception:  # pragma: no cover - standalone CPU venv fallback
        pass

    cfg = Inkling2LoopTextConfig(
        vocab_size=256,
        unpadded_vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=1,
        loop_layer_index_start=1,
        loop_layer_index_end=3,
        loop_num_passes=2,
        loop_gate_rank=16,
        sliding_window_size=64,
        rel_extent=64,
        eos_token_id=2,
        pad_token_id=0,
        bos_token_id=1,
        layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
    )
    dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_available() else torch.float32
    model = Inkling2LoopForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    specials = {
        "pad_id": 0,
        "eos_id": 2,
        "end_msg_id": 92,
        "msg_model_id": 93,
        "content_text_id": 91,
    }
    return model, specials


def run_decode_microbenchmark(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    device: str = "cuda",
    num_prompts: int = 8,
    max_new_tokens: int = 128,
    think_cap: int = 48,
    compile_mode: str = "default",
    max_cache_len: int = 1024,
    synthetic_model: bool = False,
) -> dict[str, Any]:
    """Compare eager vs StaticCache+torch.compile decode with ThinkCapTransitionProcessor."""
    from transformers import CompileConfig, LogitsProcessorList  # noqa: PLC0415

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    eff_device = device if use_cuda else "cpu"

    if synthetic_model:
        model, sp = _build_synthetic_inkling_model(eff_device)
        pad_id = sp["pad_id"]
        eos_id = sp["eos_id"]
        end_msg_id = sp["end_msg_id"]
        msg_model_id = sp["msg_model_id"]
        ct_id = sp["content_text_id"]
        prompt_len = 37
        torch.manual_seed(42)
        input_ids = torch.randint(10, 80, (num_prompts, prompt_len), dtype=torch.long, device=eff_device)
        attention_mask = torch.ones_like(input_ids)
    else:
        model, tokenizer = load_local_hf_model_and_tokenizer(model_id, device=eff_device)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        eos_id = tokenizer.eos_token_id
        ct_ids = tokenizer.encode("<|content_text|>", add_special_tokens=False)
        em_ids = tokenizer.encode("<|end_message|>", add_special_tokens=False)
        mm_ids = tokenizer.encode("<|message_model|>", add_special_tokens=False)
        if len(ct_ids) != 1 or len(mm_ids) != 1:
            return {
                "ok": False,
                "error": f"Expected single-token special IDs, got ct={ct_ids} mm={mm_ids}",
            }
        ct_id = int(ct_ids[0])
        end_msg_id = int(em_ids[0]) if len(em_ids) == 1 else None
        msg_model_id = int(mm_ids[0])

        tokenizer.padding_side = "left"
        prompts = [
            f"Write a Triton kernel for problem #{i}: fused RMSNorm + residual add in BF16."
            for i in range(num_prompts)
        ]
        rendered = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="medium",
            )
            if getattr(tokenizer, "chat_template", None)
            else p
            for p in prompts
        ]
        enc = tokenizer(rendered, return_tensors="pt", padding=True, truncation=True, max_length=512)
        input_ids = enc["input_ids"].to(eff_device)
        attention_mask = enc["attention_mask"].to(eff_device)
        prompt_len = int(input_ids.size(1))

    transition_ids = [t for t in (end_msg_id, msg_model_id, ct_id) if t is not None]
    eff_think_cap = min(max(4, int(think_cap)), max(4, int(max_new_tokens) - len(transition_ids) - 4))
    eff_cache_len = max(int(max_cache_len), prompt_len + int(max_new_tokens) + 32)

    def _run_variant(label: str, *, use_compile: bool, warmup: bool = False) -> dict[str, Any]:
        timer = _GenerationTimingProcessor(sync_cuda=use_cuda)
        proc = ThinkCapTransitionProcessor(
            prompt_len=prompt_len,
            think_cap=eff_think_cap,
            content_text_id=ct_id,
            transition_ids=transition_ids,
            end_msg_id=end_msg_id,
            eos_token_id=eos_id,
        )
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "use_cache": True,
            "eos_token_id": eos_id,
            "pad_token_id": pad_id,
            "logits_processor": LogitsProcessorList([timer, proc]),
        }
        if use_compile:
            gen_kwargs["cache_implementation"] = "static"
            gen_kwargs["max_cache_len"] = eff_cache_len
            gen_kwargs["compile_config"] = CompileConfig(mode=compile_mode, fullgraph=False)

        compile_warmup_s = 0.0
        if warmup:
            warm_kw = dict(gen_kwargs)
            # Prefill (token 1) + 2 compiled decode steps trigger both initial compile and dynamic cache-len guard.
            warm_kw["max_new_tokens"] = 3
            warm_kw["logits_processor"] = LogitsProcessorList([])
            if use_cuda:
                torch.cuda.synchronize()
            t_warm0 = time.perf_counter()
            with torch.inference_mode():
                model.generate(**warm_kw)
            if use_cuda:
                torch.cuda.synchronize()
            compile_warmup_s = time.perf_counter() - t_warm0

        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            seq = model.generate(**gen_kwargs)
        if use_cuda:
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        prefill_s = max(0.0, min(wall_s, timer.t_first_token - t0)) if timer.t_first_token is not None else 0.0
        decode_s = max(1e-9, wall_s - prefill_s)
        steps = max(1, int(seq.size(1)) - prompt_len)
        total_gen_tokens = int(num_prompts) * steps
        ms_per_step = 1000.0 * decode_s / steps
        tok_s = total_gen_tokens / decode_s
        peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if use_cuda else 0.0

        # Verify ThinkCapTransitionProcessor invariants on every row.
        forced_flags = proc.forced_rows(valid_rows=num_prompts)
        transition_ok = True
        for r_i in range(num_prompts):
            gen_row = seq[r_i, prompt_len:].tolist()
            if forced_flags and forced_flags[r_i]:
                if ct_id not in gen_row:
                    transition_ok = False
                tail_slice = gen_row[eff_think_cap : eff_think_cap + len(transition_ids)]
                if tail_slice != transition_ids and tail_slice[: len(transition_ids) - 1] != transition_ids[1:]:
                    transition_ok = False

        return {
            "label": label,
            "ok": bool(transition_ok and proc.steps_called > 0),
            "compile_warmup_s": round(compile_warmup_s, 4),
            "wall_s": round(wall_s, 4),
            "prefill_s": round(prefill_s, 4),
            "decode_s": round(decode_s, 4),
            "steps": steps,
            "total_gen_tokens": total_gen_tokens,
            "ms_per_step": round(ms_per_step, 3),
            "tok_s": round(tok_s, 1),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "forced_rows": proc.forced_count(valid_rows=num_prompts),
            "think_cap_pass": transition_ok and proc.steps_called > 0,
        }

    eager_res = _run_variant("eager_dynamic_cache", use_compile=False, warmup=False)
    compiled_label = f"static_cache_compile_{compile_mode}"
    compiled_error: str | None = None
    try:
        compiled_res = _run_variant(compiled_label, use_compile=True, warmup=True)
    except Exception as exc:
        compiled_error = f"{type(exc).__name__}: {exc}"
        compiled_res = {
            "label": compiled_label,
            "ok": False,
            "error": compiled_error,
            "traceback": traceback.format_exc(),
            "compile_warmup_s": None,
            "think_cap_pass": False,
        }

    speedup: float | None = (
        round(eager_res["ms_per_step"] / max(1e-6, compiled_res["ms_per_step"]), 2) if compiled_error is None else None
    )
    return {
        "ok": bool(eager_res["think_cap_pass"] and compiled_error is None and compiled_res["think_cap_pass"]),
        "device": eff_device,
        "synthetic_model": synthetic_model,
        "num_prompts": num_prompts,
        "prompt_len": prompt_len,
        "max_new_tokens": max_new_tokens,
        "think_cap": eff_think_cap,
        "eager": eager_res,
        "compiled": compiled_res,
        "compiled_error": compiled_error,
        "compile_warmup_s": compiled_res.get("compile_warmup_s"),
        "decode_speedup_x": speedup,
    }


def _print_human_report(env_rep: dict[str, Any], bench_rep: dict[str, Any] | None) -> None:
    gpu = env_rep["gpu"]
    gmm = env_rep["grouped_mm"]
    hf = env_rep["hf"]
    status = "PASS" if env_rep["ok"] and (bench_rep is None or bench_rep["ok"]) else "FAIL"
    print(f"=== KernelForge Colab Preflight [{env_rep['mode']}]: {status} ({env_rep['elapsed_s']:.2f}s) ===")
    if gpu["cuda_available"]:
        print(
            f"GPU:        {gpu['gpu_name']} ({gpu['sm_capability']}) | "
            f"VRAM {gpu['vram_free_gb']:.1f}/{gpu['vram_total_gb']:.1f} GB free | CUDA {gpu['cuda_version']}"
        )
    else:
        print(f"GPU:        none (CUDA available=False, cuda_build={gpu['cuda_version']})")
    print(
        f"Host:       RAM {env_rep['host_ram_avail_gb']:.1f}/{env_rep['host_ram_total_gb']:.1f} GB avail | "
        f"Disk free cwd={env_rep['disk_free_cwd_gb']:.1f} GB cache={env_rep['disk_free_cache_gb']:.1f} GB"
    )
    pkg_str = " ".join(f"{k}={v or 'MISSING'}" for k, v in env_rep["packages"].items())
    print(f"Packages:   {pkg_str}")
    print(f"grouped_mm: symbol={gmm['symbol_present']} runtime_ok={gmm['runtime_ok']} ({gmm['detail']})")
    print(
        f"HF/Model:   token={hf['hf_token_present']}({hf['hf_token_source']}) | "
        f"local_dir={hf['local_model_dir_exists']} | hub_cache={hf['hf_hub_cache_present']} ({hf['model_id']})"
    )
    for w in env_rep["warnings"]:
        print(f"  [WARN] {w}")
    for f in env_rep["failures"]:
        print(f"  [FAIL] {f}")

    if bench_rep is not None:
        print()
        print(
            f"--- Decode Micro-Benchmark ({bench_rep['num_prompts']} prompts x {bench_rep['max_new_tokens']} tok, "
            f"think_cap={bench_rep['think_cap']}, device={bench_rep['device']}) ---"
        )
        for key in ("eager", "compiled"):
            r = bench_rep[key]
            if r.get("error"):
                print(f"  {r['label']:28s} | FAILED: {r['error']}")
                continue
            t_tag = "PASS" if r["think_cap_pass"] else "FAIL"
            warm_str = f" | warmup={r['compile_warmup_s']:.2f}s" if r.get("compile_warmup_s") else ""
            print(
                f"  {r['label']:28s} | {r['ms_per_step']:7.2f} ms/step | {r['tok_s']:7.1f} tok/s | "
                f"prefill={r['prefill_s']:.2f}s{warm_str} | vram={r['peak_vram_gb']:.2f} GB | "
                f"forced={r['forced_rows']}/{bench_rep['num_prompts']} | think_cap={t_tag}"
            )
        if bench_rep.get("decode_speedup_x") is not None:
            warm_s = bench_rep.get("compile_warmup_s")
            warm_note = f" (compile warmup={warm_s:.2f}s)" if warm_s is not None else ""
            print(f"  StaticCache+compile speedup: {bench_rep['decode_speedup_x']:.2f}x{warm_note}")
        else:
            print(
                f"  StaticCache+compile speedup: N/A ({bench_rep.get('compiled_error') or 'compiled variant failed'})"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fast-fail (<20s) Colab preflight & decode benchmark for KernelForge.")
    p.add_argument("--cpu_check", action="store_true", help="Run CPU-safe dry-run preflight without requiring CUDA.")
    p.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID, help="HF model ID or local model directory.")
    p.add_argument("--min_vram_gb", type=float, default=70.0, help="Minimum required GPU VRAM in GB (GPU mode).")
    p.add_argument("--min_ram_gb", type=float, default=None, help="Minimum required host RAM in GB.")
    p.add_argument("--min_disk_gb", type=float, default=None, help="Minimum required free disk space in GB.")
    p.add_argument("--require_hf_token", action="store_true", help="Fail if HF token and local cache are both absent.")
    p.add_argument("--require_grouped_mm", action="store_true", help="Fail if F.grouped_mm CUDA bf16 probe fails.")
    p.add_argument(
        "--bench_decode", action="store_true", help="Run 8-prompt x 128-token eager vs StaticCache+compile benchmark."
    )
    p.add_argument("--bench_prompts", type=int, default=8, help="Number of prompts in --bench_decode.")
    p.add_argument("--bench_max_new_tokens", type=int, default=128, help="Decode steps in --bench_decode.")
    p.add_argument("--bench_think_cap", type=int, default=48, help="Think-cap step in --bench_decode.")
    p.add_argument("--bench_compile_mode", type=str, default="default", help="torch.compile mode in --bench_decode.")
    p.add_argument(
        "--synthetic_model", action="store_true", help="Use tiny synthetic Inkling2Loop model in --bench_decode."
    )
    p.add_argument("--json", action="store_true", help="Print JSON report to stdout.")
    p.add_argument("--json_out", type=str, default=None, help="Optional file path to write JSON report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    env_rep = run_env_preflight(
        cpu_check=args.cpu_check,
        model_id=args.model_id,
        min_vram_gb=args.min_vram_gb,
        min_ram_gb=args.min_ram_gb,
        min_disk_gb=args.min_disk_gb,
        require_hf_token=args.require_hf_token,
        require_grouped_mm=args.require_grouped_mm,
    )

    bench_rep: dict[str, Any] | None = None
    if env_rep["ok"] and args.bench_decode:
        bench_rep = run_decode_microbenchmark(
            model_id=args.model_id,
            device="cpu" if args.cpu_check else "cuda",
            num_prompts=args.bench_prompts,
            max_new_tokens=args.bench_max_new_tokens,
            think_cap=args.bench_think_cap,
            compile_mode=args.bench_compile_mode,
            synthetic_model=args.synthetic_model,
        )

    payload = {"preflight": env_rep, "bench_decode": bench_rep}
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        _print_human_report(env_rep, bench_rep)

    ok = bool(env_rep["ok"]) and (bench_rep is None or bool(bench_rep["ok"]))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
