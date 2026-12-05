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
        f"```python\n{_VALID_TRITON_SOURCE}\n```\n"
        f"```python\n{revised}\n```\n"
        "```python\nassert True\n```\n"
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
        assert isinstance(val, str), f"competition/submission.yaml extra[{key!r}] must be str, got {type(val).__name__}"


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
