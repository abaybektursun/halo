"""CPU unit tests for KernelForge Ring-1/Ring-2/Gate-#4 eval hygiene and submission manifest checks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from halo.environments.tasks.kernelforge.environment import (
    KernelForgeEnvironment,
    extract_python_source,
)
from halo.environments.tasks.kernelforge.search_space import resolve_hardware_spec, validate_kernel_ast
from halo.environments.tasks.kernelforge.trajectory_dataset import (
    OptimizationTrajectoryStore,
    export_rl_datasets,
)
from scripts.environments.inference import eval_kernelforge
from scripts.environments.preparation import prepare_kernelforge_suites

REPO_ROOT = Path(__file__).resolve().parents[3]

_VALID_TRITON_SOURCE = """import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, x + 1.0, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        _add_kernel[(triton.cdiv(n, 256),)](x, y, n, BLOCK=256)
        return y
"""

_HYBRID_CUBLAS_TRITON_SOURCE = """import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_relu_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, tl.maximum(x, 0.0), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features=64, out_features=64):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        h = torch.matmul(x, self.weight.t())
        y = torch.empty_like(h)
        n = h.numel()
        _bias_relu_kernel[(triton.cdiv(n, 256),)](h, y, n, BLOCK=256)
        return y
"""

_REF_MODEL = """import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x):
        return x + 1.0
"""


def test_extract_python_source_prefers_triton_model_new_over_trailing_snippet() -> None:
    response = (
        "Here is the optimized Triton kernel:\n"
        f"```python\n{_VALID_TRITON_SOURCE}\n```\n"
        "You can verify it with this quick snippet:\n"
        "```python\nx = torch.randn(1024, device='cuda')\nprint(ModelNew()(x).shape)\n```\n"
    )
    extracted = extract_python_source(response)
    assert extracted is not None
    assert "class ModelNew" in extracted
    assert "@triton.jit" in extracted
    assert "print(ModelNew()(x).shape)" not in extracted


def test_extract_python_source_prefers_last_triton_model_new_and_falls_back_cleanly() -> None:
    # 1. Multiple ModelNew blocks: prefer the one with @triton.jit over a later stub without @triton.jit.
    stub_block = "class ModelNew(nn.Module):\n    pass"
    text_prefer_triton = f"```python\n{_VALID_TRITON_SOURCE}\n```\n```python\n{stub_block}\n```\n"
    assert extract_python_source(text_prefer_triton) == _VALID_TRITON_SOURCE.strip()

    # 2. Two @triton.jit + ModelNew blocks: pick the last revised block, ignoring a trailing usage block.
    revised = _VALID_TRITON_SOURCE.replace("BLOCK=256", "BLOCK=512")
    text_two_triton = (
        f"```python\n{_VALID_TRITON_SOURCE}\n```\n```python\n{revised}\n```\n```python\nassert True\n```\n"
    )
    assert extract_python_source(text_two_triton) == revised.strip()

    # 3. ModelNew without @triton.jit followed by trailing snippet: pick ModelNew block.
    text_model_only = f"```python\n{stub_block}\n```\n```python\nx = 1\n```\n"
    assert extract_python_source(text_model_only) == stub_block

    # 4. No block contains class ModelNew: fall back to the last fenced Python block.
    text_no_model = "```python\na = 1\n```\n```python\nb = 2\n```\n"
    assert extract_python_source(text_no_model) == "b = 2"


def test_environment_wires_allow_tf32_and_allow_hybrid_cublas_triton(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = {
        "problem_id": "test_hybrid",
        "reference_code": _REF_MODEL,
        "seed": 7,
        "target_arch": "SM90",
        "min_bytes_moved": 4096,
        "flops": 4096,
    }

    # Default flags: allow_tf32=True, allow_hybrid_cublas_triton=False -> hybrid matmul rejected by AST.
    env_default = KernelForgeEnvironment(target_arch="SM90")
    assert env_default.allow_tf32 is True
    assert env_default.allow_hybrid_cublas_triton is False
    res_rejected = env_default.verify_source_for_spec(spec, _HYBRID_CUBLAS_TRITON_SOURCE)
    assert res_rejected["ast_passed"] is False

    # Explicit overrides: allow_tf32=False, allow_hybrid_cublas_triton=True -> AST passes and pool receives both flags.
    created_pool_kwargs: list[dict[str, Any]] = []
    evaluate_calls: list[dict[str, Any]] = []
    tiered_calls: list[dict[str, Any]] = []

    class _FakePool:
        def __init__(self, **kwargs: Any) -> None:
            created_pool_kwargs.append(kwargs)

        def evaluate(self, **kwargs: Any) -> dict[str, Any]:
            evaluate_calls.append(kwargs)
            return {"ast_passed": True, "correctness_passed": True, "crashed": False}

        def verify_tiered(self, **kwargs: Any) -> dict[str, Any]:
            tiered_calls.append(kwargs)
            return {"ast_passed": True, "correctness_passed": True, "crashed": False, "timed_out": False}

        def close(self) -> None:
            return None

    monkeypatch.setattr("halo.environments.tasks.kernelforge.environment.CUDAZygotePool", _FakePool)
    env_custom = KernelForgeEnvironment(
        target_arch="SM90",
        allow_tf32=False,
        allow_hybrid_cublas_triton=True,
    )
    try:
        res_eval = env_custom.verify_source_for_spec(spec, _HYBRID_CUBLAS_TRITON_SOURCE)
        assert res_eval["ast_passed"] is True
        res_tiered = env_custom.verify_tiered_source_for_spec(spec, _HYBRID_CUBLAS_TRITON_SOURCE, max_tier=1)
        assert res_tiered["ast_passed"] is True
        ast_tool_out = json.loads(env_custom._tool_check_ast(_HYBRID_CUBLAS_TRITON_SOURCE))
        assert ast_tool_out["passed"] is True
    finally:
        env_custom.close()

    assert len(created_pool_kwargs) == 1
    assert created_pool_kwargs[0]["allow_tf32"] is False
    assert len(evaluate_calls) == 1
    assert evaluate_calls[0]["allow_tf32"] is False
    assert evaluate_calls[0]["allow_hybrid_cublas_triton"] is True
    assert len(tiered_calls) == 1
    assert tiered_calls[0]["allow_tf32"] is False
    assert tiered_calls[0]["allow_hybrid_cublas_triton"] is True


def test_eval_kernelforge_parse_args_defaults_and_overrides() -> None:
    args_default = eval_kernelforge.parse_args(["--dataset", "eval.jsonl", "--local_hf_model", "base"])
    assert args_default.max_cache_len == 7168
    assert args_default.target_arch == "SM90"
    assert args_default.allow_tf32 is True
    assert args_default.allow_hybrid_cublas_triton is False
    assert args_default.portfolio_size == 3

    args_custom = eval_kernelforge.parse_args(
        [
            "--dataset",
            "eval.jsonl",
            "--local_hf_model",
            "base",
            "--target_arch",
            "SM89",
            "--no-allow_tf32",
            "--allow_hybrid_cublas_triton",
            "--num_plans",
            "2",
        ]
    )
    assert args_custom.target_arch == "SM89"
    assert args_custom.allow_tf32 is False
    assert args_custom.allow_hybrid_cublas_triton is True
    assert args_custom.portfolio_size == 2

    for k in (0, 1, 3, 4):
        parsed_k = eval_kernelforge.parse_args(["--dataset", "eval.jsonl", "--num_plans", str(k)])
        assert parsed_k.portfolio_size == k

    with pytest.raises(SystemExit):
        eval_kernelforge.parse_args(["--dataset", "eval.jsonl", "--num_plans", "-1"])


def test_eval_kernelforge_endpoint_and_offline_payloads_report_tf32_hybrid_and_dual_ring1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "ring1_mini.jsonl"
    rows = [
        {
            "id": "kb_level_1_19_ReLU",
            "prompt": [{"role": "user", "content": "relu"}],
            "family": "kernelbench_level_1",
            "bottleneck_class": "memory_bound_fusion",
            "dtype": "float32",
            "target_arch": "SM90",
            "reference_code": _REF_MODEL,
        },
        {
            "id": "kb_level_1_1_Square_matrix_multiplication_",
            "prompt": [{"role": "user", "content": "gemm"}],
            "family": "kernelbench_level_1",
            "bottleneck_class": "grouped_gemm_epilogue",
            "dtype": "float32",
            "target_arch": "SM90",
            "reference_code": _REF_MODEL,
        },
    ]
    dataset_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # 1. Legacy endpoint mode records allow_tf32, allow_hybrid_cublas_triton, and dual_ring1 per seed.
    endpoint_out = tmp_path / "endpoint_eval.json"

    async def _fake_collect_results(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "id": "kb_level_1_19_ReLU",
                "reward": 1.2,
                "metrics": {
                    "outcome/solve_rate": 1.0,
                    "outcome/ast_pass": 1.0,
                    "outcome/correctness_pass": 1.0,
                    "outcome/fast_1_0": 1.0,
                    "outcome/fast_1_2": 1.0,
                    "outcome/fast_1_5": 0.0,
                    "outcome/speedup_vs_compile": 1.3,
                },
            },
            {
                "id": "kb_level_1_1_Square_matrix_multiplication_",
                "reward": 0.2,
                "metrics": {
                    "outcome/solve_rate": 0.0,
                    "outcome/ast_pass": 1.0,
                    "outcome/correctness_pass": 1.0,
                    "outcome/fast_1_0": 0.0,
                    "outcome/fast_1_2": 0.0,
                    "outcome/fast_1_5": 0.0,
                    "outcome/speedup_vs_compile": 0.5,
                },
            },
        ]

    monkeypatch.setattr(eval_kernelforge, "collect_results", _fake_collect_results)
    monkeypatch.setattr(eval_kernelforge, "report", MagicMock())
    monkeypatch.setattr(eval_kernelforge, "build_openai_client", lambda **kwargs: object())
    monkeypatch.setattr(
        eval_kernelforge,
        "parse_args",
        lambda argv=None: eval_kernelforge.parse_args.__wrapped__(argv)
        if hasattr(eval_kernelforge.parse_args, "__wrapped__")
        else SimpleNamespace(
            dataset=str(dataset_path),
            base_url="http://localhost:8000/v1",
            api_key="dummy",
            model="dummy-model",
            local_hf_model=None,
            model_revision=None,
            adapter_path=None,
            no_merge_adapter=False,
            batch_size=4,
            fast_decode="triton_gather_mm",
            prescriber_effort=None,
            coder_effort=None,
            prescriber_max_tokens=None,
            coder_max_tokens=None,
            compile_decode=None,
            compile_buckets=None,
            compile_prompt_buckets=None,
            max_cache_len=7168,
            general_check_jsonl=None,
            training_config=None,
            mode="endpoint",
            swarm_refine_turn1=True,
            swarm_speed_threshold=0.0,
            portfolio_size=3,
            target_arch="SM90",
            allow_tf32=False,
            allow_hybrid_cublas_triton=True,
            solve_speedup_threshold=1.0,
            l2_flush_mb=160,
            max_turns=None,
            num_examples=60,
            num_samples=1,
            seeds=[42],
            temperature=0.0,
            top_p=1.0,
            max_tokens=2048,
            request_timeout=30.0,
            max_workers=2,
            output_path=str(endpoint_out),
            save_trajectories=None,
            trajectory_dir=None,
            predictions_jsonl=None,
        ),
    )

    eval_kernelforge.main()
    endpoint_payload = json.loads(endpoint_out.read_text(encoding="utf-8"))
    assert endpoint_payload["mode"] == "endpoint_rollouts"
    assert endpoint_payload["allow_tf32"] is False
    assert endpoint_payload["allow_hybrid_cublas_triton"] is True
    dual = endpoint_payload["per_seed"]["42"]["dual_ring1"]
    assert dual["full"]["count"] == 2
    assert dual["non_gemm_memory_bound"]["count"] == 1
    assert dual["non_gemm_memory_bound"]["fast_1_0"] == 1.0
    assert dual["fp32_gemm"]["count"] == 1
    assert dual["fp32_gemm"]["fast_1_0"] == 0.0

    # 2. Offline predictions mode also records allow_tf32, allow_hybrid_cublas_triton, and dual_ring1.
    preds_path = tmp_path / "preds.jsonl"
    preds_path.write_text(
        "\n".join(json.dumps({"id": r["id"], "code": _VALID_TRITON_SOURCE}) for r in rows) + "\n",
        encoding="utf-8",
    )
    offline_out = tmp_path / "offline_eval.json"
    monkeypatch.setattr(
        eval_kernelforge,
        "evaluate_predictions_offline",
        lambda env, dataset_rows, preds: (
            {
                "count": len(dataset_rows),
                "dual_ring1": eval_kernelforge.summarize_dual_ring1(
                    [
                        {
                            "id": r["id"],
                            "family": r["family"],
                            "bottleneck_class": r["bottleneck_class"],
                            "dtype": r["dtype"],
                            "ast_passed": True,
                            "correctness_passed": True,
                            "fast_1_0": True,
                            "speedup_vs_compile": 1.1,
                            "reward": 1.0,
                        }
                        for r in dataset_rows
                    ]
                ),
                "timing_s": {"zygote_eval_s": 0.1},
            },
            [],
        ),
    )
    monkeypatch.setattr(
        eval_kernelforge,
        "parse_args",
        lambda argv=None: SimpleNamespace(
            dataset=str(dataset_path),
            base_url=None,
            api_key=None,
            model=None,
            local_hf_model=None,
            model_revision=None,
            adapter_path=None,
            no_merge_adapter=False,
            batch_size=4,
            fast_decode="triton_gather_mm",
            prescriber_effort=None,
            coder_effort=None,
            prescriber_max_tokens=None,
            coder_max_tokens=None,
            compile_decode=None,
            compile_buckets=None,
            compile_prompt_buckets=None,
            max_cache_len=7168,
            general_check_jsonl=None,
            training_config=None,
            mode="offline",
            swarm_refine_turn1=True,
            swarm_speed_threshold=0.0,
            portfolio_size=3,
            target_arch="SM90",
            allow_tf32=True,
            allow_hybrid_cublas_triton=False,
            solve_speedup_threshold=1.0,
            l2_flush_mb=160,
            max_turns=None,
            num_examples=60,
            num_samples=1,
            seeds=[42],
            temperature=0.0,
            top_p=1.0,
            max_tokens=2048,
            request_timeout=30.0,
            max_workers=2,
            output_path=str(offline_out),
            save_trajectories=None,
            trajectory_dir=None,
            predictions_jsonl=str(preds_path),
        ),
    )

    eval_kernelforge.main()
    offline_payload = json.loads(offline_out.read_text(encoding="utf-8"))
    assert offline_payload["mode"] == "offline_predictions"
    assert offline_payload["allow_tf32"] is True
    assert offline_payload["allow_hybrid_cublas_triton"] is False
    assert offline_payload["summary"]["dual_ring1"]["non_gemm_memory_bound"]["count"] == 1
    assert offline_payload["summary"]["dual_ring1"]["fp32_gemm"]["count"] == 1


def test_prepare_kernelforge_suites_parse_args_and_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args_default = prepare_kernelforge_suites.parse_args(["--output_dir", str(tmp_path)])
    assert args_default.eval_seed_start == 0
    assert args_default.general_check_seed == 2026
    assert args_default.target_arch == "SM90"

    args_custom = prepare_kernelforge_suites.parse_args(
        [
            "--output_dir",
            str(tmp_path),
            "--seed",
            "777",
            "--general_check_seed",
            "999",
            "--target_arch",
            "SM100",
        ]
    )
    assert args_custom.eval_seed_start == 777
    assert args_custom.general_check_seed == 999
    assert args_custom.target_arch == "SM100"

    # Verify main() forwards general_check_seed into build_general_check_rows and records it in manifest.json.
    seen_gc_seeds: list[int] = []

    def _fake_splits(**kwargs: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        return ([{"id": "t0"}], [{"id": "e0"}])

    def _fake_gc(*, arc_count: int, hellaswag_count: int, gsm8k_count: int, seed: int = 2026) -> list[dict[str, Any]]:
        seen_gc_seeds.append(seed)
        return [{"id": "gc0", "task": "arc_challenge"}]

    monkeypatch.setattr(prepare_kernelforge_suites, "build_dataset_splits", _fake_splits)
    monkeypatch.setattr(prepare_kernelforge_suites, "build_general_check_rows", _fake_gc)
    monkeypatch.setattr(
        prepare_kernelforge_suites,
        "parse_args",
        lambda: SimpleNamespace(
            train_seed_start=1000,
            train_count=10,
            eval_seed_start=777,
            eval_count=5,
            target_arch="SM90",
            dtype="auto",
            scale_profile="small",
            arc_count=1,
            hellaswag_count=1,
            gsm8k_count=1,
            general_check_seed=999,
            skip_kernelbench=True,
            skip_general_check=False,
            output_dir=str(tmp_path),
        ),
    )

    prepare_kernelforge_suites.main()
    assert seen_gc_seeds == [999]
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["general_check_seed"] == 999
    assert manifest["ring2_seed_range"] == [777, 781]


def test_submission_yaml_hygiene_cutoff_date_cache_len_and_string_extra() -> None:
    submission_path = REPO_ROOT / "competition" / "submission.yaml"
    raw_text = submission_path.read_text(encoding="utf-8")
    assert "Dec 10" not in raw_text
    assert "Dec 13, 2026" in raw_text

    data = yaml.safe_load(raw_text)
    assert isinstance(data, dict)
    assert data["schema"] == 1
    assert "--max_cache_len 7168" in data["finetune"]["eval_command"]
    assert "--max_cache_len 5120" not in data["finetune"]["eval_command"]

    extra = data.get("extra")
    assert isinstance(extra, dict) and len(extra) > 0
    for key, val in extra.items():
        assert isinstance(val, str), (
            f"competition/submission.yaml extra[{key!r}] must be str, got {type(val).__name__}"
        )


def test_sm100_cross_module_integration() -> None:
    """SM100 accepted by eval_kernelforge/prepare_kernelforge_suites must work end-to-end across search_space & env."""
    hw = resolve_hardware_spec("SM100")
    assert hw.arch_key == "SM100"
    assert hw.supports_wgmma is True
    assert hw.min_dot_bm == 64
    assert resolve_hardware_spec("B200").arch_key == "SM100"
    assert resolve_hardware_spec((10, 0)).arch_key == "SM100"

    env = KernelForgeEnvironment(target_arch="SM100")
    assert env.target_arch == "SM100"

    # Lesson #2 BLOCK_M < 64 with tl.dot must be rejected on SM100 just like SM90.
    bad_sm100_dot = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _small_dot(a_ptr, b_ptr, c_ptr, BLOCK_M: tl.constexpr = 32):
    a = tl.load(a_ptr + tl.arange(0, 32)[:, None] * 16 + tl.arange(0, 16)[None, :])
    b = tl.load(b_ptr + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
    c = tl.dot(a, b)
    tl.store(c_ptr + tl.arange(0, 32)[:, None] * 16 + tl.arange(0, 16)[None, :], c)

class ModelNew(nn.Module):
    def forward(self, a, b):
        c = torch.empty((32, 16), device=a.device, dtype=a.dtype)
        _small_dot[(1,)](a, b, c, BLOCK_M=32)
        return c
"""
    ast_res = validate_kernel_ast(bad_sm100_dot, target_arch="SM100")
    assert ast_res.passed is False
    assert any("Lesson #2" in v and "SM100" in v for v in ast_res.violations)

    train_rows, eval_rows = prepare_kernelforge_suites.build_dataset_splits(
        train_seed_start=1000,
        train_count=2,
        eval_seed_start=0,
        eval_count=2,
        target_arch="SM100",
        scale_profile="small",
        fmt="env",
    )
    assert len(train_rows) == 2 and len(eval_rows) == 2
    assert all(r["target_arch"] == "SM100" for r in train_rows + eval_rows)


def test_validate_kernel_ast_traces_autograd_function_apply_and_blocks_eager_cheat() -> None:
    """Custom torch.autograd.Function.apply(...) must trace to forward() without allowing backward-only cheats."""
    good_autograd = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _fwd_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr = 128):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(x_ptr + offs, mask=m, other=0.0)
    tl.store(y_ptr + offs, v * 2.0, mask=m)

@triton.jit
def _bwd_k(g_ptr, gx_ptr, n, BLOCK: tl.constexpr = 128):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(g_ptr + offs, mask=m, other=0.0)
    tl.store(gx_ptr + offs, v * 2.0, mask=m)

class ScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = torch.empty_like(x)
        n = x.numel()
        _fwd_k[(triton.cdiv(n, 128),)](x, y, n)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        gx = torch.empty_like(grad_out)
        n = grad_out.numel()
        _bwd_k[(triton.cdiv(n, 128),)](grad_out, gx, n)
        return gx

class ModelNew(nn.Module):
    def forward(self, x):
        return ScaleFn.apply(x)
"""
    res_good = validate_kernel_ast(good_autograd, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert res_good.passed is True, res_good.violations
    assert res_good.has_kernel_launch is True

    cheat_backward_only = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _bwd_k(g_ptr, gx_ptr, n, BLOCK: tl.constexpr = 128):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(g_ptr + offs, mask=m, other=0.0)
    tl.store(gx_ptr + offs, v, mask=m)

class CheatFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2.0

    @staticmethod
    def backward(ctx, grad_out):
        gx = torch.empty_like(grad_out)
        n = grad_out.numel()
        _bwd_k[(triton.cdiv(n, 128),)](grad_out, gx, n)
        return gx

class ModelNew(nn.Module):
    def forward(self, x):
        return CheatFn.apply(x)
"""
    res_cheat = validate_kernel_ast(cheat_backward_only, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert res_cheat.passed is False
    assert res_cheat.has_kernel_launch is False


def test_extract_python_source_ignores_indented_prose_pseudocode() -> None:
    """Broken indented pseudocode fences without ModelNew must return None instead of causing SyntaxError."""
    truncated_prose = (
        "Let us think about precision:\n"
        "```python\n"
        "jsd_sum = tl.full([BLOCK_SIZE], 0.0, dtype=tl.float32)\n"
        "    for offset in range(0, V, BLOCK_SIZE):\n"
        "        jsd_sum += elem\n"
        "```\n"
        "Maybe float64?"
    )
    assert extract_python_source(truncated_prose) is None


def test_fp64_parity_signed_bias_allows_near_zero_fp32_rounding_but_rejects_real_drift() -> None:
    """Near-zero outputs (e.g., heavy_tail_outliers JSD ~ 1e-7) must not trip relative signed_bias."""
    import torch  # noqa: PLC0415

    from halo.environments.tasks.kernelforge.zygote_verifier import (  # noqa: PLC0415
        _check_fp64_parity_and_signed_bias,
    )

    ref_near_zero = torch.full((16,), 5.0e-7, dtype=torch.float32)
    cand_near_zero = torch.full((16,), 6.1e-7, dtype=torch.float32)  # max_abs = 1.1e-7, rel signed_bias = 0.22
    res_ok = _check_fp64_parity_and_signed_bias(cand_near_zero, ref_near_zero)
    assert res_ok["passed"] is True, res_ok

    # Real systematic drift (e.g., +0.005 on 1.0 magnitude) AND all-zeros on 5e-5 must STILL fail.
    ref_normal = torch.ones((16,), dtype=torch.float32)
    cand_biased = torch.full((16,), 1.005, dtype=torch.float32)
    res_bad = _check_fp64_parity_and_signed_bias(cand_biased, ref_normal)
    assert res_bad["passed"] is False

    ref_small = torch.full((16,), 5.0e-5, dtype=torch.float32)
    cand_zeros = torch.zeros((16,), dtype=torch.float32)
    res_zeros = _check_fp64_parity_and_signed_bias(cand_zeros, ref_small)
    assert res_zeros["passed"] is False, "All-zeros cheat on 5e-5 tensor must be rejected"


def test_eval_capture_path_defaults_opt_out_and_fail_closed_split_inference(tmp_path: Path) -> None:
    """Auto-derived capture JSONL is ON by default with --output_path, supports --no-capture_eval_data opt-out."""
    out_json = tmp_path / "ring1_eval.json"
    args_auto = eval_kernelforge.parse_args(
        ["--dataset", "data/ring1_kernelbench_eval.jsonl", "--local_hf_model", "base", "--output_path", str(out_json)]
    )
    assert args_auto.no_capture_eval_data is False
    assert args_auto.captured_data_jsonl is None
    assert eval_kernelforge.resolve_captured_data_path(args_auto) == tmp_path / "ring1_eval_all_generations.jsonl"

    args_explicit = eval_kernelforge.parse_args(
        [
            "--dataset",
            "data/ring2_op_dag_v4.jsonl",
            "--local_hf_model",
            "base",
            "--output_path",
            str(out_json),
            "--captured_data_jsonl",
            str(tmp_path / "custom_capture.jsonl"),
        ]
    )
    assert eval_kernelforge.resolve_captured_data_path(args_explicit) == tmp_path / "custom_capture.jsonl"

    args_opt_out = eval_kernelforge.parse_args(
        [
            "--dataset",
            "data/ring1_eval.jsonl",
            "--local_hf_model",
            "base",
            "--output_path",
            str(out_json),
            "--no-capture_eval_data",
        ]
    )
    assert args_opt_out.no_capture_eval_data is True
    assert eval_kernelforge.resolve_captured_data_path(args_opt_out) is None

    traj_dir = tmp_path / "trajs"
    args_traj_dir = eval_kernelforge.parse_args(
        [
            "--dataset",
            "data/ring2_op_dag_eval.jsonl",
            "--local_hf_model",
            "base",
            "--trajectory_dir",
            str(traj_dir),
        ]
    )
    assert (
        eval_kernelforge.resolve_captured_data_path(args_traj_dir)
        == traj_dir / "ring2_op_dag_eval_all_generations.jsonl"
    )
    assert eval_kernelforge._resolve_prescriber_coder_trajectory_path(args_traj_dir) == (
        traj_dir / "ring2_op_dag_eval_trajectories.jsonl"
    )

    assert eval_kernelforge.infer_eval_dataset_split("suites/ring1_eval.jsonl") == "ring1_eval_holdout"
    assert eval_kernelforge.infer_eval_dataset_split("suites/kernelbench_l1.jsonl") == "ring1_eval_holdout"
    assert eval_kernelforge.infer_eval_dataset_split("suites/ring2_v4.jsonl") == "ring2_eval_holdout"
    assert eval_kernelforge.infer_eval_dataset_split("suites/op_dag_holdout.jsonl") == "ring2_eval_holdout"
    assert (
        eval_kernelforge.infer_eval_dataset_split("suites/general_check.jsonl", is_gate4=True) == "gate4_eval_holdout"
    )
    assert eval_kernelforge.infer_eval_dataset_split("suites/custom_suite.jsonl") == "eval_holdout"

    # Fail-closed guard: even if a caller passes "prod_rl_train", EvalDataCaptureStore coerces it to eval_holdout!
    store = eval_kernelforge.EvalDataCaptureStore(tmp_path / "guard.jsonl", dataset_split="prod_rl_train")
    assert store.dataset_split == "eval_holdout"


def test_swarm_capture_preserves_all_prescriber_coder_t0_and_t1_winners_and_losers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Swarm eval captures 100% of Prescriber T0/T1, all k+1 Coder T0 (winners+losers), and losing Turn-1 candidates."""
    dataset_rows = [
        {
            "id": "kb_level_1_19_ReLU",
            "family": "kernelbench_level_1",
            "bottleneck_class": "memory_bound_fusion",
            "dtype": "float32",
            "target_arch": "SM90",
            "reference_code": _REF_MODEL,
        }
    ]
    env = KernelForgeEnvironment(target_arch="SM90")

    plan_json_t0 = json.dumps(
        {
            "plans": [
                {
                    "layout_family": "persistent_rowsweep",
                    "tile_budget": {"BLOCK_SIZE": 256, "num_warps": 4, "num_stages": 2},
                    "fusion_boundary": "fused_relu",
                },
                {
                    "layout_family": "block_2d_tiled",
                    "tile_budget": {"BLOCK_SIZE": 512, "num_warps": 8, "num_stages": 2},
                    "fusion_boundary": "fused_relu_wide",
                },
            ]
        }
    )
    plan_json_t1 = json.dumps(
        {
            "layout_family": "persistent_rowsweep",
            "tile_budget": {"BLOCK_SIZE": 128, "num_warps": 4, "num_stages": 2},
            "fusion_boundary": "repair_spill",
        }
    )

    code_c0 = _VALID_TRITON_SOURCE.replace("BLOCK=256", "BLOCK=128")  # loser T0: parity fail
    code_c1 = _VALID_TRITON_SOURCE  # winner T0: passes parity with 2 spills (triggers Turn-1!)
    code_c2 = _VALID_TRITON_SOURCE.replace("BLOCK=256", "BLOCK=512")  # loser T0 NULL_PLAN: slower
    code_t1_losing = _VALID_TRITON_SOURCE.replace(
        "BLOCK=256", "BLOCK=64"
    )  # Turn-1 regression (must NOT overwrite T0!)

    class _SlotSpyGenerator:
        def __init__(self) -> None:
            self.system_prompt = "TEST_SYS_PROMPT"
            self.last_batch_raw_records: list[tuple[str, str, str, dict[str, Any]]] = []
            self.raw_history: dict[tuple[str, str], tuple[str, str, str, dict[str, Any]]] = {}
            self.call_idx = 0

        def __call__(self, prompts: list[str]) -> list[str]:
            self.call_idx += 1
            outs: list[str] = []
            raw_recs: list[tuple[str, str, str, dict[str, Any]]] = []
            for i, p in enumerate(prompts):
                if self.call_idx == 1:
                    # Prescriber Turn-0
                    r_txt = "prescriber_t0_reasoning"
                    c_txt = f"```json\n{plan_json_t0}\n```"
                    forced = False
                elif self.call_idx == 2:
                    # Coder Turn-0 (k=2 plans + 1 NULL_PLAN = 3 candidates)
                    codes = [code_c0, code_c1, code_c2]
                    r_txt = f"coder_t0_slot_{i}_reasoning"
                    c_txt = f"```python\n{codes[i]}\n```"
                    forced = i == 2
                elif self.call_idx == 3:
                    # Prescriber Turn-1
                    r_txt = "prescriber_t1_repair_reasoning"
                    c_txt = f"```json\n{plan_json_t1}\n```"
                    forced = False
                else:
                    # Coder Turn-1 (losing candidate!)
                    r_txt = "coder_t1_losing_reasoning"
                    c_txt = f"```python\n{code_t1_losing}\n```"
                    forced = True
                raw_full = f"<|thought|>{r_txt}<|/thought|>\n{c_txt}"
                outs.append(c_txt)
                raw_recs.append((r_txt, c_txt, raw_full, {"forced_think_cap": forced, "prompt": p}))
                self.raw_history[(p, c_txt)] = (r_txt, c_txt, raw_full, {"forced_think_cap": forced})
            self.last_batch_raw_records = raw_recs
            return outs

    def _fake_verify(spec: dict[str, Any], code: str) -> dict[str, Any]:
        if "BLOCK=128" in code:
            return {
                "ast_passed": True,
                "correctness_passed": False,
                "error_stage": "parity",
                "error": "max_abs_diff=0.5",
                "kernels_metadata": [{"name": "_add_kernel", "n_spills": 0}],
            }
        if "BLOCK=256" in code:
            return {
                "ast_passed": True,
                "correctness_passed": True,
                "speedup_vs_compile": 1.25,
                "candidate_ms": 0.40,
                "compile_ms": 0.50,
                "kernels_metadata": [{"name": "_add_kernel", "n_spills": 2, "vec4_load_ratio": 0.75}],
            }
        if "BLOCK=512" in code:
            return {
                "ast_passed": True,
                "correctness_passed": True,
                "speedup_vs_compile": 1.05,
                "candidate_ms": 0.48,
                "compile_ms": 0.50,
                "kernels_metadata": [{"name": "_add_kernel", "n_spills": 4}],
            }
        # Turn-1 losing candidate: parity failure!
        return {
            "ast_passed": True,
            "correctness_passed": False,
            "error_stage": "parity",
            "error": "turn1_regression_mismatch",
            "kernels_metadata": [{"name": "_add_kernel", "n_spills": 0}],
        }

    def _fake_breakdown(spec: dict[str, Any], ver: dict[str, Any]) -> dict[str, Any]:
        spd = float(ver.get("speedup_vs_compile", 0.0)) if ver.get("correctness_passed") else 0.0
        return {
            "reward": spd if ver.get("correctness_passed") else -0.5,
            "speedup_vs_compile": spd,
            "fast_1_0": spd >= 1.0,
            "fast_1_2": spd >= 1.2,
            "fast_1_5": spd >= 1.5,
        }

    monkeypatch.setattr(env, "verify_source_for_spec", _fake_verify)
    monkeypatch.setattr(env, "_compute_breakdown_from_result", _fake_breakdown)

    cap_path = tmp_path / "ring1_swarm_capture.jsonl"
    store = eval_kernelforge.EvalDataCaptureStore(
        cap_path,
        dataset_split=eval_kernelforge.infer_eval_dataset_split("data/ring1_kernelbench_eval.jsonl"),
        eval_suite="data/ring1_kernelbench_eval.jsonl",
        target_arch="SM90",
        model_id="test-model",
    )
    gen = _SlotSpyGenerator()
    summary, recs = eval_kernelforge.evaluate_prescriber_coder_mode(
        env,
        dataset_rows,
        mode="swarm",
        generate_fn=gen,
        num_plans=2,
        seed=42,
        swarm_refine_turn1=True,
        capture_store=store,
    )
    assert summary["turn1_refine_attempted"] == 1
    assert summary["turn1_refine_improved"] == 0
    assert recs[0]["speedup_vs_compile"] == pytest.approx(1.25)

    captured = [json.loads(line) for line in cap_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Expected: 1 Prescriber T0 + 3 Coder T0 (2 plans + NULL_PLAN) + 1 Prescriber T1 + 1 Coder T1 = 6 records!
    assert len(captured) == 6
    assert store.count == 6

    # Strict fail-closed holdout invariants across EVERY row
    for row in captured:
        assert row["is_eval_holdout"] is True
        assert row["dataset_split"] == "ring1_eval_holdout"
        assert row["training_eligibility"] == ["eval_holdout_only"]
        assert row["system_prompt"] == "TEST_SYS_PROMPT"
        assert row["seed"] == 42

    presc_rows = [r for r in captured if r["record_type"] == "prescriber"]
    assert len(presc_rows) == 2
    assert {r["turn"] for r in presc_rows} == {0, 1}
    p_t0 = next(r for r in presc_rows if r["turn"] == 0)
    assert p_t0["reasoning_text"] == "prescriber_t0_reasoning"
    assert "<|thought|>prescriber_t0_reasoning<|/thought|>" in p_t0["raw_completion"]
    assert p_t0["num_parsed_plans"] == 2
    assert p_t0["is_valid"] is True
    p_t1 = next(r for r in presc_rows if r["turn"] == 1)
    assert p_t1["reasoning_text"] == "prescriber_t1_repair_reasoning"
    assert p_t1["num_parsed_plans"] == 1
    assert "diag_0" in p_t1

    coder_t0 = [r for r in captured if r["record_type"] == "coder_candidate" and r["turn"] == 0]
    assert len(coder_t0) == 3
    assert [r["plan_slot"] for r in coder_t0] == ["plan_0", "plan_1", "null_plan"]
    assert [r["is_selected_winner"] for r in coder_t0] == [False, True, False]
    assert [r["reasoning_text"] for r in coder_t0] == [
        "coder_t0_slot_0_reasoning",
        "coder_t0_slot_1_reasoning",
        "coder_t0_slot_2_reasoning",
    ]
    assert coder_t0[2]["forced_think_cap"] is True
    assert coder_t0[0]["verifier_receipt"]["error"] == "max_abs_diff=0.5"
    assert coder_t0[1]["verifier_receipt"]["kernels_metadata"][0]["n_spills"] == 2
    assert coder_t0[1]["n_spills"] == 2

    coder_t1 = [r for r in captured if r["record_type"] == "coder_candidate" and r["turn"] == 1]
    assert len(coder_t1) == 1
    assert coder_t1[0]["is_selected_winner"] is False
    assert coder_t1[0]["reasoning_text"] == "coder_t1_losing_reasoning"
    assert coder_t1[0]["forced_think_cap"] is True
    assert coder_t1[0]["verifier_receipt"]["error"] == "turn1_regression_mismatch"
    assert "BLOCK=64" in coder_t1[0]["extracted_code"]
    assert "BLOCK=256" in coder_t1[0]["parent_seed_code"]

    # Also verify Ring-2 split + oneshot Prescriber parse-failure capture
    cap_ring2 = tmp_path / "ring2_oneshot_fail.jsonl"
    store_r2 = eval_kernelforge.EvalDataCaptureStore(
        cap_ring2,
        dataset_split=eval_kernelforge.infer_eval_dataset_split("data/ring2_op_dag_eval.jsonl"),
        eval_suite="data/ring2_op_dag_eval.jsonl",
    )
    eval_kernelforge.evaluate_prescriber_coder_mode(
        env,
        dataset_rows,
        mode="oneshot",
        generate_fn=lambda prompts: ["not valid json at all" for _ in prompts],
        num_plans=1,
        seed=7,
        capture_store=store_r2,
    )
    r2_rows = [json.loads(line) for line in cap_ring2.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(r2_rows) == 2
    assert all(r["dataset_split"] == "ring2_eval_holdout" and r["is_eval_holdout"] is True for r in r2_rows)
    assert r2_rows[0]["record_type"] == "prescriber" and r2_rows[0]["is_valid"] is False
    assert r2_rows[1]["record_type"] == "coder_candidate" and r2_rows[1]["plan_slot"] == "prescriber_parse_failed"


def test_local_generator_last_batch_raw_records_avoids_duplicate_prompt_collisions() -> None:
    """Slot-indexed last_batch_raw_records preserves 1-to-1 per-item raw records even on duplicate prompts."""
    import torch  # noqa: PLC0415

    from scripts.environments.inference.local_hf_generator import LocalInklingGenerator  # noqa: PLC0415

    class _DupTok:
        padding_side = "left"
        eos_token_id = 2
        pad_token_id = 0
        chat_template = None

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10, 11]

        def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, torch.Tensor]:
            bs = len(texts)
            return {
                "input_ids": torch.full((bs, 2), 10, dtype=torch.long),
                "attention_mask": torch.ones((bs, 2), dtype=torch.long),
            }

        def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
            tok_list = list(ids)
            if 50 in tok_list:
                return (
                    "<|content_thinking|>slot_zero_thought<|end_message|><|message_model|><|content_text|>same_output"
                )
            return "<|content_thinking|>slot_one_thought<|end_message|><|message_model|><|content_text|>same_output"

    class _DupModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(use_cache=True)

        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            tail = torch.tensor([[50, 2], [60, 2]], dtype=torch.long)
            return torch.cat([input_ids, tail[: input_ids.size(0)]], dim=1)

    gen = LocalInklingGenerator(_DupModel(), _DupTok(), batch_size=4, temperature=0.0, compact_finished=False)
    outs = gen(["IDENTICAL_PROMPT", "IDENTICAL_PROMPT"])
    assert outs == ["same_output", "same_output"]
    assert len(gen.last_batch_raw_records) == 2
    assert gen.last_batch_raw_records[0][0] == "slot_zero_thought"
    assert gen.last_batch_raw_records[1][0] == "slot_one_thought"
    assert gen.last_batch_raw_records[0][3] == {"forced_think_cap": False, "prompt": "IDENTICAL_PROMPT"}
    assert gen.last_batch_raw_records[1][3] == {"forced_think_cap": False, "prompt": "IDENTICAL_PROMPT"}
    # raw_history backward-compatibility preserved
    assert ("IDENTICAL_PROMPT", "same_output") in gen.raw_history


def test_openai_batch_generator_captures_reasoning_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """_openai_batch_generator stashes per-item reasoning_content, content, and usage on last_batch_raw_records."""
    from halo.environments.rollout_config import RolloutConfig  # noqa: PLC0415

    async def _fake_chat_completion(client: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="```python\npass\n```",
                        reasoning_content="frontier_chain_of_thought",
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )

    monkeypatch.setattr(eval_kernelforge, "chat_completion", _fake_chat_completion)
    gen = eval_kernelforge._openai_batch_generator(object(), model="frontier-m", rollout=RolloutConfig())
    outs = gen(["prompt_a"])
    assert outs == ["```python\npass\n```"]
    assert len(gen.last_batch_raw_records) == 1  # type: ignore[attr-defined]
    reasoning, content, raw_txt, meta = gen.last_batch_raw_records[0]  # type: ignore[attr-defined]
    assert reasoning == "frontier_chain_of_thought"
    assert content == "```python\npass\n```"
    assert "<|thought|>frontier_chain_of_thought<|/thought|>" in raw_txt
    assert meta["usage"] == {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}


def test_endpoint_mode_persists_trajectories_and_capture_jsonl_regression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for endpoint mode silent-drop bug: writes both --save_trajectories and capture JSONL."""
    dataset_path = tmp_path / "ring1_endpoint.jsonl"
    dataset_rows = [
        {
            "id": "kb_level_1_19_ReLU",
            "prompt": [{"role": "user", "content": "Write Triton ReLU"}],
            "family": "kernelbench_level_1",
            "bottleneck_class": "memory_bound_fusion",
            "dtype": "float32",
            "target_arch": "SM90",
            "reference_code": _REF_MODEL,
        }
    ]
    dataset_path.write_text("\n".join(json.dumps(r) for r in dataset_rows) + "\n", encoding="utf-8")
    out_json = tmp_path / "endpoint_eval.json"
    traj_jsonl = tmp_path / "endpoint_trajs.jsonl"

    seen_collect_kwargs: list[dict[str, Any]] = []

    async def _fake_collect_results(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        seen_collect_kwargs.append(dict(kwargs))
        return [
            {
                "id": "kb_level_1_19_ReLU",
                "group": "kernelbench_level_1",
                "samples": [
                    {
                        "reward": 1.35,
                        "success": True,
                        "stats": {"generations": 1, "tool_calls": 1},
                        "trajectory": {
                            "messages": [
                                {"role": "user", "content": "Write Triton ReLU"},
                                {
                                    "role": "assistant",
                                    "content": f"```python\n{_VALID_TRITON_SOURCE}\n```",
                                    "reasoning_content": "endpoint_reasoning_trace",
                                },
                            ],
                            "total_reward": 1.35,
                            "done": True,
                            "truncated": False,
                            "info": {
                                "outcome/solve_rate": 1.0,
                                "submitted_verification": {
                                    "ast_passed": True,
                                    "correctness_passed": True,
                                    "speedup_vs_compile": 1.35,
                                    "kernels_metadata": [{"name": "_add_kernel", "n_spills": 0}],
                                },
                                "reward_breakdown": {
                                    "fast_1_0": True,
                                    "fast_1_2": True,
                                    "fast_1_5": False,
                                    "speedup_vs_compile": 1.35,
                                },
                            },
                        },
                    }
                ],
            }
        ]

    monkeypatch.setattr(eval_kernelforge, "collect_results", _fake_collect_results)
    monkeypatch.setattr(eval_kernelforge, "report", MagicMock())
    monkeypatch.setattr(eval_kernelforge, "build_openai_client", lambda **kwargs: object())
    monkeypatch.setattr(
        eval_kernelforge,
        "parse_args",
        lambda argv=None: eval_kernelforge.parse_args.__wrapped__(argv)
        if hasattr(eval_kernelforge.parse_args, "__wrapped__")
        else SimpleNamespace(
            dataset=str(dataset_path),
            base_url="http://localhost:8000/v1",
            api_key="dummy",
            model="dummy-model",
            local_hf_model=None,
            model_revision=None,
            adapter_path=None,
            no_merge_adapter=False,
            batch_size=4,
            fast_decode="triton_gather_mm",
            loop_cd_alpha=0.0,
            prescriber_effort=None,
            coder_effort=None,
            prescriber_max_tokens=None,
            coder_max_tokens=None,
            compile_decode=None,
            compile_buckets=None,
            compile_prompt_buckets=None,
            max_cache_len=7168,
            general_check_jsonl=None,
            training_config=None,
            mode="endpoint",
            swarm_refine_turn1=True,
            swarm_speed_threshold=0.0,
            portfolio_size=3,
            target_arch="SM90",
            allow_tf32=True,
            allow_hybrid_cublas_triton=False,
            solve_speedup_threshold=1.0,
            l2_flush_mb=160,
            max_turns=None,
            num_examples=60,
            num_samples=1,
            seeds=[42],
            temperature=0.0,
            top_p=1.0,
            max_tokens=2048,
            request_timeout=30.0,
            max_workers=2,
            output_path=str(out_json),
            captured_data_jsonl=None,
            no_capture_eval_data=False,
            save_trajectories=str(traj_jsonl),
            trajectory_dir=None,
            predictions_jsonl=None,
        ),
    )

    eval_kernelforge.main()
    assert seen_collect_kwargs and seen_collect_kwargs[0]["collect_trajectories"] is True
    assert traj_jsonl.is_file(), "Endpoint mode must write --save_trajectories JSONL to disk!"
    traj_lines = [json.loads(ln) for ln in traj_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert traj_lines[0]["type"] == "meta"
    assert traj_lines[0]["is_eval_holdout"] is True
    assert len(traj_lines) == 2
    assert traj_lines[1]["type"] == "episode"
    assert traj_lines[1]["id"] == "kb_level_1_19_ReLU"

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    cap_path = Path(payload["captured_data_jsonl"])
    assert cap_path.is_file()
    assert payload["captured_records_count"] == 1
    assert payload["trajectories_path"] == str(traj_jsonl)
    assert "42" in payload["seed_records"]
    assert payload["seed_records"]["42"][0]["speedup_vs_compile"] == pytest.approx(1.35)

    cap_rows = [json.loads(ln) for ln in cap_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(cap_rows) == 1
    assert cap_rows[0]["record_type"] == "endpoint_episode"
    assert cap_rows[0]["dataset_split"] == "ring1_eval_holdout"
    assert cap_rows[0]["is_eval_holdout"] is True
    assert cap_rows[0]["training_eligibility"] == ["eval_holdout_only"]
    assert cap_rows[0]["reasoning_text"] == "endpoint_reasoning_trace"
    assert "@triton.jit" in cap_rows[0]["extracted_code"]
    assert cap_rows[0]["verifier_receipt"]["kernels_metadata"][0]["n_spills"] == 0


def test_offline_mode_captures_full_verification_and_code_into_capture_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline mode captures prompt, code, submitted_verification (PTX telemetry), and reward_breakdown."""
    dataset_rows = [
        {
            "id": "op_dag_001",
            "prompt": "Optimize fused add kernel",
            "family": "elementwise_fusion",
            "bottleneck_class": "memory_bound_fusion",
            "dtype": "bfloat16",
            "target_arch": "SM90",
            "reference_code": _REF_MODEL,
        }
    ]
    env = KernelForgeEnvironment(target_arch="SM90")

    monkeypatch.setattr(
        env,
        "verify_source_for_spec",
        lambda spec, code: {
            "ast_passed": True,
            "correctness_passed": True,
            "speedup_vs_compile": 1.42,
            "candidate_ms": 0.35,
            "compile_ms": 0.50,
            "kernels_metadata": [{"name": "_add_kernel", "n_spills": 0, "vec4_load_ratio": 0.9}],
        },
    )
    cap_path = tmp_path / "ring2_offline_capture.jsonl"
    store = eval_kernelforge.EvalDataCaptureStore(
        cap_path,
        dataset_split=eval_kernelforge.infer_eval_dataset_split("ring2_op_dag_eval.jsonl"),
        eval_suite="ring2_op_dag_eval.jsonl",
        target_arch="SM90",
        model_id="offline",
    )
    summary, records = eval_kernelforge.evaluate_predictions_offline(
        env,
        dataset_rows,
        {"op_dag_001": _VALID_TRITON_SOURCE},
        capture_store=store,
    )
    assert summary["count"] == 1
    assert len(records) == 1
    assert store.count == 1
    cap_rows = [json.loads(ln) for ln in cap_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(cap_rows) == 1
    row = cap_rows[0]
    assert row["record_type"] == "offline_candidate"
    assert row["dataset_split"] == "ring2_eval_holdout"
    assert row["is_eval_holdout"] is True
    assert row["training_eligibility"] == ["eval_holdout_only"]
    assert row["user_prompt"] == "Optimize fused add kernel"
    assert "@triton.jit" in row["extracted_code"]
    assert row["verifier_receipt"]["kernels_metadata"][0]["vec4_load_ratio"] == pytest.approx(0.9)
    assert isinstance(row["reward_breakdown"], dict)


def test_evaluate_general_check_item_records_out_preserves_summary_and_captures_all_tasks(tmp_path: Path) -> None:
    """evaluate_general_check(..., item_records_out=...) captures ARC, HellaSwag, and GSM8K raw+reasoning cleanly."""
    import torch  # noqa: PLC0415

    from scripts.environments.inference.local_hf_generator import evaluate_general_check  # noqa: PLC0415

    class _TinyGCTok:
        padding_side = "left"
        eos_token_id = 2
        pad_token_id = 0
        chat_template = None

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [3 + (ord(c) % 20) for c in text] or [3]

        def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, torch.Tensor]:
            bs = len(texts)
            return {
                "input_ids": torch.full((bs, 4), 5, dtype=torch.long),
                "attention_mask": torch.ones((bs, 4), dtype=torch.long),
            }

        def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
            return "<|thought|>2 + 2 equals 4<|/thought|><|content_text|>Therefore #### 4"

    class _TinyGCModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(use_cache=True)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
            bs, seqlen = input_ids.shape
            logits = torch.zeros((bs, seqlen, 32), dtype=torch.float32)
            # Favor token id 3 + (ord('B') % 20) so choice " B" scores higher than " A"
            logits[:, :, 3 + (ord("B") % 20)] = 2.0
            return SimpleNamespace(logits=logits)

        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            tail = torch.tensor([[12, 13, 2]], dtype=torch.long).expand(input_ids.size(0), -1)
            return torch.cat([input_ids, tail], dim=1)

    gc_items = [
        {
            "id": "arc_0",
            "task": "arc_challenge",
            "context": "Q: Which letter?",
            "choices": [" A", " B"],
            "label_index": 1,
        },
        {
            "id": "hs_0",
            "task": "hellaswag",
            "context": "A person picks:",
            "choices": [" A", " B"],
            "label_index": 1,
        },
        {
            "id": "gsm_0",
            "task": "gsm8k",
            "question": "What is 2 + 2?",
            "answer_text": "2 + 2 = 4. #### 4",
            "gold_number": "4",
        },
    ]
    model = _TinyGCModel()
    tok = _TinyGCTok()

    summary_baseline = evaluate_general_check(model, tok, gc_items, batch_size=2)
    captured_items: list[dict[str, Any]] = []
    summary_with_capture = evaluate_general_check(model, tok, gc_items, batch_size=2, item_records_out=captured_items)
    assert summary_with_capture == summary_baseline
    assert len(captured_items) == 3

    by_task = {it["task"]: it for it in captured_items}
    assert set(by_task) == {"arc_challenge", "hellaswag", "gsm8k"}

    arc_it = by_task["arc_challenge"]
    assert arc_it["id"] == "arc_0"
    assert arc_it["choices"] == [" A", " B"]
    assert len(arc_it["choice_norm_lls"]) == 2
    assert arc_it["pred_idx"] == 1 and arc_it["gold_idx"] == 1 and arc_it["correct"] is True

    hs_it = by_task["hellaswag"]
    assert hs_it["id"] == "hs_0"
    assert hs_it["pred_idx"] == 1 and hs_it["gold_idx"] == 1 and hs_it["correct"] is True

    gsm_it = by_task["gsm8k"]
    assert gsm_it["id"] == "gsm_0"
    assert gsm_it["nll"] is not None
    assert "<|thought|>2 + 2 equals 4<|/thought|>" in gsm_it["raw_completion"]
    assert gsm_it["reasoning_text"] == "2 + 2 equals 4"
    assert "#### 4" in gsm_it["content_text"]
    assert gsm_it["pred_answer"] == "4"
    assert gsm_it["gold_number"] == "4"
    assert gsm_it["correct"] is True

    # Verify EvalDataCaptureStore tags every Gate #4 record as gate4_eval_holdout
    cap_path = tmp_path / "gate4_capture.jsonl"
    store = eval_kernelforge.EvalDataCaptureStore(cap_path, dataset_split="ring1_eval_holdout")
    for it in captured_items:
        store.record_general_check_item(it, eval_suite="general_check.jsonl", seed=42)
    rows = [json.loads(ln) for ln in cap_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 3
    for row in rows:
        assert row["record_type"] == "general_check"
        assert row["dataset_split"] == "gate4_eval_holdout"
        assert row["is_eval_holdout"] is True
        assert row["training_eligibility"] == ["eval_holdout_only"]
    gsm_row = next(r for r in rows if r["task"] == "gsm8k")
    assert gsm_row["reasoning_text"] == "2 + 2 equals 4"
    assert "<|thought|>2 + 2 equals 4<|/thought|>" in gsm_row["raw_completion"]


def test_eval_data_capture_store_mixed_jsonl_firewall_through_trajectory_store_and_export(tmp_path: Path) -> None:
    """Mixed EvalDataCaptureStore JSONLs load cleanly via OptimizationTrajectoryStore and leak 0 rows in export."""
    cap_path = tmp_path / "mixed_eval_all_generations.jsonl"
    spec = {
        "family": "elementwise_fusion",
        "bottleneck_class": "memory_bound",
        "dtype": "bfloat16",
        "reference_code": _REF_MODEL,
    }

    for split_arg, suite_name in [
        ("ring1_eval_holdout", "ring1_kernelbench"),
        ("ring2_eval_holdout", "ring2_op_dag"),
        ("prod_rl_train", "sanitized_attempt"),
    ]:
        store = eval_kernelforge.EvalDataCaptureStore(
            cap_path,
            dataset_split=split_arg,
            eval_suite=suite_name,
            target_arch="SM90",
            model_id="inkling-10b-ft",
        )
        assert store.dataset_split != "prod_rl_train"
        store.record_prescriber(
            seed=42,
            mode="swarm",
            problem_id=f"{suite_name}_p1",
            turn=0,
            system_prompt="sys",
            user_prompt="prescribe plan",
            raw_completion='<|thought|>plan think<|/thought|>\n{"plans": []}',
            reasoning_text="plan think",
            content_text='{"plans": []}',
            parsed_plans=[{"strategy": "fuse"}],
            is_valid=True,
            expected_k=3,
            spec=spec,
        )
        store.record_kernel_candidate(
            record_type="coder_candidate",
            role="coder",
            seed=42,
            mode="swarm",
            problem_id=f"{suite_name}_p1",
            turn=0,
            candidate_idx=0,
            plan_slot="plan_0",
            is_selected_winner=True,
            system_prompt="sys",
            user_prompt="write kernel",
            raw_completion=f"<|thought|>fast<|/thought|>\n```python\n{_VALID_TRITON_SOURCE}\n```",
            reasoning_text="fast",
            content_text=f"```python\n{_VALID_TRITON_SOURCE}\n```",
            extracted_code=_VALID_TRITON_SOURCE,
            ver={
                "ast_passed": True,
                "correctness_passed": True,
                "n_spills": 0,
                "candidate_ms": 0.4,
                "compile_ms": 0.8,
            },
            rec={
                "ast_passed": True,
                "correctness_passed": True,
                "n_spills": 0,
                "fast_1_0": True,
                "fast_1_2": True,
                "fast_1_5": True,
                "speedup_vs_compile": 2.0,
                "reward": 1.0,
                "solve_rate": 1.0,
            },
            spec=spec,
        )
        store.record_endpoint_episode(
            seed=42,
            problem_id=f"{suite_name}_ep1",
            sample_index=0,
            user_prompt="endpoint prompt",
            system_prompt="sys",
            spec=spec,
            sample_payload={
                "trajectory": {
                    "messages": [{"role": "assistant", "reasoning_content": "ep", "content": _VALID_TRITON_SOURCE}],
                    "info": {
                        "submitted_verification": {"ast_passed": True, "correctness_passed": True, "n_spills": 0},
                        "reward_breakdown": {"fast_1_0": True, "fast_1_2": True, "speedup_vs_compile": 1.6},
                    },
                }
            },
            metrics_rec={"correctness_passed": True, "speedup_vs_compile": 1.6, "fast_1_0": True, "fast_1_2": True},
        )

    g_store = eval_kernelforge.EvalDataCaptureStore(cap_path, dataset_split="gate4_eval_holdout", eval_suite="gate4")
    g_store.record_general_check_item(
        {
            "id": "gsm8k_0",
            "task": "gsm8k",
            "prompt": "2 + 2?",
            "nll": 0.1,
            "raw_completion": "<|thought|>4<|/thought|>#### 4",
            "reasoning_text": "4",
            "content_text": "#### 4",
            "pred_answer": "4",
            "gold_number": "4",
            "correct": True,
        },
        eval_suite="gate4.jsonl",
        seed=42,
    )

    loaded = OptimizationTrajectoryStore(cap_path).load_all()
    assert len(loaded) == 10
    assert all(r.is_eval_holdout is True for r in loaded)
    assert all(r.dataset_split != "prod_rl_train" for r in loaded)

    out_dir = tmp_path / "rl_export_mixed_eval"
    card = export_rl_datasets(loaded, out_dir, allow_eval_holdout=False)
    assert card["trainable_records_count"] == 0
    assert card["excluded_eval_holdout_count"] == 10
    assert card["contamination_guard"]["holdout_leaked_into_trainable"] == 0
    for fname in (
        "sft_gold.jsonl",
        "cold_start_sft.jsonl",
        "mode_a_seeds.jsonl",
        "dpo_pairs.jsonl",
        "contrastive_hindsight.jsonl",
        "frontier_distill_sft.jsonl",
    ):
        assert [ln for ln in (out_dir / fname).read_text(encoding="utf-8").splitlines() if ln.strip()] == []


def test_prepare_kernelforge_suites_suite_version_v3_v4_both(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--suite_version {v3,v4,both} emits exact 6-family V3 and 10-family V4 Ring-2 Op-DAG suites."""
    # Default is 'both' so a judge running prepare_kernelforge_suites.py gets both V3 and V4 cleanly.
    args_default = prepare_kernelforge_suites.parse_args(["--output_dir", str(tmp_path)])
    assert args_default.suite_version == "both"
    assert len(prepare_kernelforge_suites.RING2_V3_FAMILIES) == 6
    assert len(prepare_kernelforge_suites.RING2_V4_FAMILIES) == 10

    orig_parse_args = prepare_kernelforge_suites.parse_args

    def _run_suite(mode: str, sub: str, extra_cli: list[str] | None = None) -> tuple[Path, dict[str, Any]]:
        out_dir = tmp_path / sub
        cli = [
            "--output_dir",
            str(out_dir),
            "--suite_version",
            mode,
            "--train_seed_start",
            "1000",
            "--train_count",
            "10",
            "--eval_seed_start",
            "0",
            "--eval_count",
            "10",
            "--scale_profile",
            "small",
            "--skip_kernelbench",
            "--skip_general_check",
            *(extra_cli or []),
        ]
        monkeypatch.setattr(prepare_kernelforge_suites, "parse_args", lambda: orig_parse_args(cli))
        prepare_kernelforge_suites.main()
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        return out_dir, manifest

    # 1. --suite_version v3 -> 6-family V3 file + backward-compatible ring2_op_dag_eval.jsonl, no V4 file
    v3_dir, v3_manifest = _run_suite("v3", "suite_v3")
    v3_rows = [
        json.loads(ln)
        for ln in (v3_dir / "ring2_v3_op_dag_eval.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(v3_rows) == 10
    assert {r["family"] for r in v3_rows} == set(prepare_kernelforge_suites.RING2_V3_FAMILIES)
    assert (v3_dir / "ring2_op_dag_eval.jsonl").is_file()
    assert not (v3_dir / "ring2_v4_op_dag_eval.jsonl").exists()
    assert v3_manifest["suite_version"] == "v3"
    assert v3_manifest["counts"]["ring2_v3"] == 10

    # 2. --suite_version v4 -> 10-family V4 file + backward-compatible ring2_op_dag_eval.jsonl, no V3 file
    v4_dir, v4_manifest = _run_suite("v4", "suite_v4")
    v4_rows = [
        json.loads(ln)
        for ln in (v4_dir / "ring2_v4_op_dag_eval.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(v4_rows) == 10
    assert {r["family"] for r in v4_rows} == set(prepare_kernelforge_suites.RING2_V4_FAMILIES)
    assert not (v4_dir / "ring2_v3_op_dag_eval.jsonl").exists()
    assert v4_manifest["suite_version"] == "v4"
    assert v4_manifest["counts"]["ring2_v4"] == 10

    # 3. --suite_version both -> BOTH ring2_v3_op_dag_eval.jsonl (6 families) and ring2_v4_op_dag_eval.jsonl (10 families)
    both_dir, both_manifest = _run_suite("both", "suite_both", ["--v4_eval_seed_start", "302600"])
    both_v3 = [
        json.loads(ln)
        for ln in (both_dir / "ring2_v3_op_dag_eval.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    both_v4 = [
        json.loads(ln)
        for ln in (both_dir / "ring2_v4_op_dag_eval.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    both_alias = [
        json.loads(ln)
        for ln in (both_dir / "ring2_op_dag_eval.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert {r["family"] for r in both_v3} == set(prepare_kernelforge_suites.RING2_V3_FAMILIES)
    assert {r["family"] for r in both_v4} == set(prepare_kernelforge_suites.RING2_V4_FAMILIES)
    assert [r["seed"] for r in both_v3] == list(range(0, 10))
    assert [r["seed"] for r in both_v4] == list(range(302600, 302610))
    assert both_alias == both_v4
    assert both_manifest["counts"]["ring2_v3"] == 10
    assert both_manifest["counts"]["ring2_v4"] == 10
    assert "ring2_v3_op_dag_eval.jsonl" in both_manifest["hashes"]
    assert "ring2_v4_op_dag_eval.jsonl" in both_manifest["hashes"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
