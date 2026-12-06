"""Unit tests for zero-extra-FLOP LoopCD-Hidden extrapolation on Inkling-2-Mini looped blocks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from scripts.environments.inference import eval_kernelforge
from scripts.environments.inference.fast_inkling2_decode import (
    disable_loop_cd_hidden,
    enable_loop_cd_hidden,
)


class _DummyLayer(nn.Module):
    def __init__(self, idx: int) -> None:
        super().__init__()
        self.idx = idx
        self.scale = 1.0 + 0.1 * idx

    def forward(self, hidden_states: torch.Tensor, *, cache_offset: int = 0) -> torch.Tensor:
        return hidden_states * self.scale + float(self.idx + 1) + 0.01 * float(cache_offset)


class _DummyLoopedBackbone(nn.Module):
    """Minimal replica of Inkling2LoopTextModel's pre -> K loop passes -> post execution."""

    def __init__(self, *, num_layers: int = 8, loop_start: int = 2, loop_end: int = 6, loop_passes: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=num_layers,
            loop_layer_index_start=loop_start,
            loop_layer_index_end=loop_end,
            loop_num_passes=loop_passes,
        )
        self.layers = nn.ModuleList([_DummyLayer(i) for i in range(num_layers)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        cfg = self.config
        ls, le, lp = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
        num_loop = le - ls
        h = x
        for layer in self.layers[:ls]:
            h = layer(h)
        pre_loop = h

        pass_exits: list[torch.Tensor] = []
        # Pass 0
        for layer in self.layers[ls:le]:
            h = layer(h)
        pass_exits.append(h)

        # Passes 1..lp-1
        for loop_idx in range(1, lp):
            prev_h = h
            h = pre_loop + 0.25 * prev_h
            cache_offset = cfg.num_hidden_layers + (loop_idx - 1) * num_loop - ls
            for layer in self.layers[ls:le]:
                h = layer(h, cache_offset=cache_offset)
            pass_exits.append(h)

        for layer in self.layers[le:]:
            h = layer(h)
        return h, pass_exits


class _DummyWrapper(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = SimpleNamespace(language_model=_DummyLoopedBackbone())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return self.model.language_model(x)


def test_loop_cd_hidden_exact_math_and_disable_restore() -> None:
    wrapper = _DummyWrapper()
    x = torch.randn(2, 4, 8, dtype=torch.bfloat16)

    base_out, base_exits = wrapper(x)
    assert len(base_exits) == 3

    alpha = 0.4
    assert enable_loop_cd_hidden(wrapper, alpha=alpha) is True
    cd_out, cd_exits = wrapper(x)

    # Pass 0 and Pass 1 exits must be bit-identical; only Pass 2 exit is extrapolated.
    assert torch.equal(cd_exits[0], base_exits[0])
    assert torch.equal(cd_exits[1], base_exits[1])
    expected_exit2 = (
        base_exits[2].float() + alpha * (base_exits[2].float() - base_exits[0].float())
    ).to(x.dtype)
    assert torch.equal(cd_exits[2], expected_exit2)

    # Post-loop layers run on expected_exit2.
    expected_final = expected_exit2
    for layer in wrapper.model.language_model.layers[6:]:
        expected_final = layer(expected_final)
    assert torch.equal(cd_out, expected_final)

    # Repeated enable with alpha=0.0 disables cleanly and restores exact baseline.
    assert enable_loop_cd_hidden(wrapper, alpha=0.0) is False
    restored_out, _ = wrapper(x)
    assert torch.equal(restored_out, base_out)
    assert disable_loop_cd_hidden(wrapper) is False


def test_loop_cd_hidden_rejects_non_finite_alpha() -> None:
    wrapper = _DummyWrapper()
    with pytest.raises(ValueError, match="finite"):
        enable_loop_cd_hidden(wrapper, alpha=float("nan"))


def test_loop_cd_hidden_torch_compile_eager_parity() -> None:
    backbone = _DummyLoopedBackbone()
    x = torch.randn(2, 3, 8, dtype=torch.float32)

    enable_loop_cd_hidden(backbone, alpha=0.35)
    eager_out, eager_exits = backbone(x)

    compiled = torch.compile(backbone, backend="eager")
    comp_out, comp_exits = compiled(x)

    assert torch.allclose(comp_out, eager_out, atol=1e-6, rtol=0.0)
    assert torch.allclose(comp_exits[2], eager_exits[2], atol=1e-6, rtol=0.0)


def test_loop_cd_hidden_clears_pass0_slot_after_forward_exception_and_disable() -> None:
    backbone = _DummyLoopedBackbone()
    exit_layer = backbone.layers[5]
    x = torch.randn(2, 3, 8, dtype=torch.float32)

    assert enable_loop_cd_hidden(backbone, alpha=0.3) is True
    slot = exit_layer._loop_cd_pass0_slot
    assert isinstance(slot, list) and slot[0] is None

    # 1. Normal full pass clears pass0_slot upon final exit.
    _ = backbone(x)
    assert slot[0] is None

    # 2. Exception during final pass still clears pass0_slot via try/finally.
    orig_wrapped = exit_layer._loop_cd_orig_forward

    def _boom_on_final(hidden_states: torch.Tensor, *, cache_offset: int = 0) -> torch.Tensor:
        if cache_offset > 0:
            raise RuntimeError("simulated final-pass OOM")
        return orig_wrapped(hidden_states, cache_offset=cache_offset)

    # Re-install LoopCD-Hidden around the failing layer forward.
    disable_loop_cd_hidden(backbone)
    exit_layer.forward = _boom_on_final
    assert enable_loop_cd_hidden(backbone, alpha=0.3) is True
    slot_boom = exit_layer._loop_cd_pass0_slot
    final_offset = 8 + (3 - 2) * (6 - 2) - 2  # num_hidden_layers + (passes-2)*num_loop - loop_start = 10

    _ = exit_layer(x, cache_offset=0)
    assert slot_boom[0] is not None
    with pytest.raises(RuntimeError, match="simulated final-pass OOM"):
        _ = exit_layer(x, cache_offset=final_offset)
    assert slot_boom[0] is None

    # 3. Exception during extrapolation (e.g. device/dtype failure) also clears pass0_slot.
    disable_loop_cd_hidden(backbone)
    exit_layer.forward = orig_wrapped
    assert enable_loop_cd_hidden(backbone, alpha=0.3) is True
    slot_extrap = exit_layer._loop_cd_pass0_slot
    _ = exit_layer(x, cache_offset=0)
    assert slot_extrap[0] is not None

    class _BadTensor(torch.Tensor):
        def float(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise RuntimeError("simulated extrapolation error")

    slot_extrap[0] = torch.zeros_like(x).as_subclass(_BadTensor)
    with pytest.raises(RuntimeError, match="simulated extrapolation error"):
        _ = exit_layer(x, cache_offset=final_offset)
    assert slot_extrap[0] is None

    # 4. disable_loop_cd_hidden clears an in-flight pass0_slot tensor reference.
    _ = exit_layer(x, cache_offset=0)
    assert slot_extrap[0] is not None
    assert disable_loop_cd_hidden(backbone) is True
    assert slot_extrap[0] is None
    assert not hasattr(exit_layer, "_loop_cd_pass0_slot")


def test_eval_kernelforge_records_loop_cd_alpha_in_all_output_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "mini.jsonl"
    row = {
        "id": "kb_level_1_19_ReLU",
        "prompt": [{"role": "user", "content": "relu"}],
        "family": "kernelbench_level_1",
        "bottleneck_class": "memory_bound_fusion",
        "dtype": "float32",
        "target_arch": "SM90",
        "reference_code": "import torch\nimport torch.nn as nn\nclass Model(nn.Module):\n    def forward(self, x): return x\n",
    }
    dataset_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    preds_path = tmp_path / "preds.jsonl"
    preds_path.write_text(json.dumps({"id": row["id"], "code": "pass"}) + "\n", encoding="utf-8")

    def _base_ns(**overrides: Any) -> SimpleNamespace:
        cfg: dict[str, Any] = {
            "dataset": str(dataset_path),
            "base_url": "http://127.0.0.1:8000/v1",
            "api_key": "dummy",
            "model": "dummy-model",
            "local_hf_model": None,
            "model_revision": None,
            "adapter_path": None,
            "no_merge_adapter": False,
            "batch_size": 4,
            "fast_decode": "triton_gather_mm",
            "loop_cd_alpha": 0.25,
            "prescriber_effort": None,
            "coder_effort": None,
            "prescriber_max_tokens": None,
            "coder_max_tokens": None,
            "compile_decode": None,
            "compile_buckets": None,
            "compile_prompt_buckets": None,
            "max_cache_len": 7168,
            "general_check_jsonl": None,
            "training_config": None,
            "mode": "offline",
            "swarm_refine_turn1": True,
            "swarm_speed_threshold": 0.0,
            "portfolio_size": 1,
            "target_arch": "SM90",
            "allow_tf32": True,
            "allow_hybrid_cublas_triton": False,
            "solve_speedup_threshold": 1.0,
            "l2_flush_mb": 160,
            "max_turns": None,
            "num_examples": 10,
            "num_samples": 1,
            "seeds": [42],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 256,
            "request_timeout": 30.0,
            "max_workers": 2,
            "output_path": None,
            "save_trajectories": None,
            "trajectory_dir": None,
            "predictions_jsonl": None,
        }
        cfg.update(overrides)
        return SimpleNamespace(**cfg)

    # 1. Offline mode
    offline_out = tmp_path / "offline.json"
    monkeypatch.setattr(
        eval_kernelforge,
        "evaluate_predictions_offline",
        lambda env, dataset_rows, preds: ({"count": 1, "timing_s": {"zygote_eval_s": 0.0}}, []),
    )
    monkeypatch.setattr(
        eval_kernelforge,
        "parse_args",
        lambda argv=None: _base_ns(
            mode="offline",
            predictions_jsonl=str(preds_path),
            output_path=str(offline_out),
            loop_cd_alpha=0.25,
        ),
    )
    eval_kernelforge.main()
    offline_payload = json.loads(offline_out.read_text(encoding="utf-8"))
    assert offline_payload["loop_cd_alpha"] == pytest.approx(0.25)

    # 2. Prescriber-Coder (oneshot) mode
    oneshot_out = tmp_path / "oneshot.json"
    monkeypatch.setattr(eval_kernelforge, "build_openai_client", lambda **kwargs: object())
    monkeypatch.setattr(
        eval_kernelforge,
        "_openai_batch_generator",
        lambda *args, **kwargs: (lambda prompts: ["" for _ in prompts]),
    )
    monkeypatch.setattr(
        eval_kernelforge,
        "evaluate_prescriber_coder_mode",
        lambda *args, **kwargs: ({"count": 1, "timing_s": {}}, []),
    )
    monkeypatch.setattr(
        eval_kernelforge,
        "parse_args",
        lambda argv=None: _base_ns(
            mode="oneshot",
            output_path=str(oneshot_out),
            loop_cd_alpha=0.35,
        ),
    )
    eval_kernelforge.main()
    oneshot_payload = json.loads(oneshot_out.read_text(encoding="utf-8"))
    assert oneshot_payload["loop_cd_alpha"] == pytest.approx(0.35)

    # 3. Legacy endpoint mode
    endpoint_out = tmp_path / "endpoint.json"

    async def _fake_collect_results(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [{"id": row["id"], "reward": 0.0, "metrics": {}}]

    monkeypatch.setattr(eval_kernelforge, "collect_results", _fake_collect_results)
    monkeypatch.setattr(eval_kernelforge, "report", MagicMock())
    monkeypatch.setattr(
        eval_kernelforge,
        "parse_args",
        lambda argv=None: _base_ns(
            mode="endpoint",
            output_path=str(endpoint_out),
            loop_cd_alpha=0.15,
        ),
    )
    eval_kernelforge.main()
    endpoint_payload = json.loads(endpoint_out.read_text(encoding="utf-8"))
    assert endpoint_payload["loop_cd_alpha"] == pytest.approx(0.15)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
