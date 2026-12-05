"""Unit tests for zero-extra-FLOP LoopCD-Hidden extrapolation on Inkling-2-Mini looped blocks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
