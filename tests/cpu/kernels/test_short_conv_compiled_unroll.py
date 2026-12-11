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

"""CPU tests for compiled ``q_len == 1`` unrolled ShortConvolution in ``halo.models.families.inkling2``."""

from __future__ import annotations

import pytest
import torch
import torch._dynamo
import torch.nn as nn
from transformers.cache_utils import DynamicCache, StaticCache
from transformers.models.inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2ShortConvolution
from transformers.models.inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopShortConvolution

import halo.models.families.inkling2 as inkling2_mod
from halo.models.families.inkling2 import _compiled_short_conv_q1_step, apply_inkling2_patches


def _make_loop_cfg(hidden_size: int = 32, *, num_hidden_layers: int = 6) -> Inkling2LoopTextConfig:
    return Inkling2LoopTextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=hidden_size,
        moe_intermediate_size=16,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=16,
        rel_extent=16,
        d_rel=4,
        n_routed_experts=2,
        num_experts_per_tok=1,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=2,
        loop_gate_rank=4,
        n_layers_per_attn_res_block=2,
        eos_token_id=2,
    )


def _make_inkling2_cfg(hidden_size: int = 32) -> Inkling2TextConfig:
    return Inkling2TextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=hidden_size,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=16,
        rel_extent=16,
        d_rel=4,
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_layers_per_attn_res_block=2,
        eos_token_id=2,
    )


def _capture_conv_ops(conv_ops_out: list[str]):
    def _backend(gm: torch.fx.GraphModule, _example_inputs):
        for node in gm.graph.nodes:
            if node.op in ("call_function", "call_method", "call_module"):
                name = str(node.target).lower()
                if "conv1d" in name or "convolution" in name:
                    conv_ops_out.append(str(node.target))
        return gm.forward

    return _backend


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("kernel_size", [3, 4, 5])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("use_mask", [False, True])
def test_compiled_q1_unroll_exact_parity_and_static_address(
    dtype: torch.dtype,
    batch_size: int,
    kernel_size: int,
    has_bias: bool,
    use_mask: bool,
) -> None:
    apply_inkling2_patches()
    torch._dynamo.reset()
    torch.manual_seed(101 + batch_size * 17 + kernel_size)

    hidden_size = 32
    cfg = _make_loop_cfg(hidden_size)
    mod = Inkling2LoopShortConvolution(hidden_size, kernel_size, layer_idx=0, conv_idx=0).to(dtype).eval()
    nn.init.normal_(mod.conv1d.weight, std=0.25)
    if has_bias:
        mod.conv1d.bias = nn.Parameter(torch.randn(hidden_size, dtype=dtype) * 0.1)

    c_eager = StaticCache(config=cfg, max_cache_len=32)
    c_comp = StaticCache(config=cfg, max_cache_len=32)
    prefill = torch.randn(batch_size, 6, hidden_size, dtype=dtype)
    with torch.no_grad():
        assert torch.equal(mod(prefill, cache=c_eager), mod(prefill, cache=c_comp))

    conv_ops: list[str] = []

    @torch.compile(fullgraph=True, backend=_capture_conv_ops(conv_ops))
    def _step(x: torch.Tensor, cache: StaticCache, cm: torch.Tensor | None) -> torch.Tensor:
        return mod(x, cache=cache, conv_mask=cm)

    ptr_before = c_comp.get_conv_state(0, state_idx=0).data_ptr()
    tol = 1e-6 if dtype == torch.float32 else 1e-3
    with torch.no_grad():
        for _ in range(5):
            x = torch.randn(batch_size, 1, hidden_size, dtype=dtype)
            cm = torch.randint(0, 2, (batch_size, 1), dtype=torch.bool) if use_mask else None
            y_eager = mod(x, cache=c_eager, conv_mask=cm)
            y_comp = _step(x, c_comp, cm)
            max_abs = float((y_comp.float() - y_eager.float()).abs().max().item())
            assert max_abs <= tol, f"max_abs={max_abs} > {tol}"
            assert torch.equal(c_comp.get_conv_state(0, state_idx=0), c_eager.get_conv_state(0, state_idx=0))

    assert c_comp.get_conv_state(0, state_idx=0).data_ptr() == ptr_before
    assert conv_ops == [], f"Expected 0 conv1d ops in compiled q=1 graph, got {conv_ops}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compiled_q1_unroll_inductor_fullgraph_and_inkling2_base_class(dtype: torch.dtype) -> None:
    apply_inkling2_patches()
    torch._dynamo.reset()
    torch.manual_seed(77)

    hidden_size = 32
    cfg = _make_inkling2_cfg(hidden_size)
    mod = Inkling2ShortConvolution(hidden_size, 4, layer_idx=0, conv_idx=0).to(dtype).eval()
    nn.init.normal_(mod.conv1d.weight, std=0.2)

    c_eager = StaticCache(config=cfg, max_cache_len=32)
    c_ind = StaticCache(config=cfg, max_cache_len=32)
    prefill = torch.randn(1, 5, hidden_size, dtype=dtype) * 0.5
    with torch.no_grad():
        mod(prefill, cache=c_eager)
        mod(prefill, cache=c_ind)

    @torch.compile(fullgraph=True, backend="inductor")
    def _step_ind(x: torch.Tensor, cache: StaticCache) -> torch.Tensor:
        return mod(x, cache=cache, cache_offset=1)

    # Also prefill layer_idx + cache_offset == 1.
    with torch.no_grad():
        mod(prefill, cache=c_eager, cache_offset=1)
        mod(prefill, cache=c_ind, cache_offset=1)

    ptr_before = c_ind.get_conv_state(1, state_idx=0).data_ptr()
    with torch.no_grad():
        for _ in range(4):
            x = torch.randn(1, 1, hidden_size, dtype=dtype) * 0.5
            y_eager = mod(x, cache=c_eager, cache_offset=1)
            y_ind = _step_ind(x, c_ind)
            if dtype == torch.float32:
                torch.testing.assert_close(y_ind, y_eager, atol=1e-6, rtol=1e-6)
            else:
                # Hardware FMA in Inductor can differ by at most 1 bf16 ULP.
                torch.testing.assert_close(y_ind.float(), y_eager.float(), atol=5e-3, rtol=1e-2)
            assert torch.equal(c_ind.get_conv_state(1, state_idx=0), c_eager.get_conv_state(1, state_idx=0))
    assert c_ind.get_conv_state(1, state_idx=0).data_ptr() == ptr_before


def test_compiled_q1_unroll_bypassed_for_eager_grad_verify_record_past_and_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    apply_inkling2_patches()
    torch._dynamo.reset()
    torch.manual_seed(19)

    hidden_size = 32
    cfg = _make_loop_cfg(hidden_size)
    mod = Inkling2LoopShortConvolution(hidden_size, 4, layer_idx=0, conv_idx=0).eval()
    nn.init.normal_(mod.conv1d.weight, std=0.25)

    unroll_calls = 0

    def _spy_unroll(*args, **kwargs):
        nonlocal unroll_calls
        unroll_calls += 1
        return _compiled_short_conv_q1_step(*args, **kwargs)

    monkeypatch.setattr(inkling2_mod, "_compiled_short_conv_q1_step", _spy_unroll)

    # 1. Eager q=1 must NOT invoke the compiled unroll helper.
    c_static = StaticCache(config=cfg, max_cache_len=32)
    with torch.no_grad():
        mod(torch.randn(1, 5, hidden_size), cache=c_static)
        _ = mod(torch.randn(1, 1, hidden_size), cache=c_static)
    assert unroll_calls == 0

    # 2. Compiled q=5 (Theseus 2.0 gamma=4 verify) must stay on upstream conv1d.
    verify_ops: list[str] = []

    @torch.compile(fullgraph=True, backend=_capture_conv_ops(verify_ops))
    def _verify_q5(x: torch.Tensor, cache: StaticCache) -> torch.Tensor:
        return mod(x, cache=cache)

    with torch.no_grad():
        _ = _verify_q5(torch.randn(1, 5, hidden_size), c_static)
    assert unroll_calls == 0
    assert len(verify_ops) == 1

    # 3. Compiled training (grad_enabled) must stay on upstream conv1d with exact gradients.
    grad_ops: list[str] = []

    @torch.compile(fullgraph=True, backend=_capture_conv_ops(grad_ops))
    def _train_q1(x: torch.Tensor, cache: StaticCache) -> torch.Tensor:
        return mod(x, cache=cache)

    c_grad = StaticCache(config=cfg, max_cache_len=32)
    with torch.no_grad():
        mod(torch.randn(1, 5, hidden_size), cache=c_grad)
    with torch.enable_grad():
        x_g = torch.randn(1, 1, hidden_size, requires_grad=True)
        y_g = _train_q1(x_g, c_grad)
        y_g.sum().backward()
        assert x_g.grad is not None and torch.isfinite(x_g.grad).all()
    assert unroll_calls == 0
    assert len(grad_ops) == 1

    # 4. Compiled q=1 with DynamicCache past-recording enabled must stay on upstream.
    rec_ops: list[str] = []

    @torch.compile(fullgraph=True, backend=_capture_conv_ops(rec_ops))
    def _rec_q1(x: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        return mod(x, cache=cache)

    c_dyn = DynamicCache(config=cfg)
    c_dyn.activate_past_recording()
    with torch.no_grad():
        mod(torch.randn(1, 5, hidden_size), cache=c_dyn)
        _ = _rec_q1(torch.randn(1, 1, hidden_size), c_dyn)
    assert unroll_calls == 0
    assert len(rec_ops) == 1

    # 5. Explicit opt-out via fused_short_conv_enabled() -> False stays on upstream conv1d.
    monkeypatch.setattr(inkling2_mod, "fused_short_conv_enabled", lambda: False)
    opt_out_ops: list[str] = []

    @torch.compile(fullgraph=True, backend=_capture_conv_ops(opt_out_ops))
    def _opt_out_q1(x: torch.Tensor, cache: StaticCache) -> torch.Tensor:
        return mod(x, cache=cache)

    with torch.no_grad():
        _ = _opt_out_q1(torch.randn(1, 1, hidden_size), c_static)
    assert unroll_calls == 0
    assert len(opt_out_ops) == 1


def test_full_tiny_inkling2_loop_compiled_decode_has_zero_conv1d_ops() -> None:
    apply_inkling2_patches()
    torch._dynamo.reset()
    torch.manual_seed(55)

    cfg = _make_loop_cfg(hidden_size=32, num_hidden_layers=6)
    model = Inkling2LoopForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    prompt = torch.randint(3, 60, (1, 6), dtype=torch.long)
    tok = torch.tensor([[11]], dtype=torch.long)

    c_eager = StaticCache(config=cfg, max_cache_len=32)
    c_comp = StaticCache(config=cfg, max_cache_len=32)
    with torch.no_grad():
        _ = model(input_ids=prompt, cache=c_eager, use_cache=True, logits_to_keep=1)
        _ = model(input_ids=prompt, cache=c_comp, use_cache=True, logits_to_keep=1)

    conv_ops: list[str] = []

    @torch.compile(fullgraph=True, backend=_capture_conv_ops(conv_ops))
    def _decode_step(inp: torch.Tensor, cache: StaticCache) -> torch.Tensor:
        return model(input_ids=inp, cache=cache, use_cache=True, logits_to_keep=1).logits

    with torch.no_grad():
        logits_eager = model(input_ids=tok, cache=c_eager, use_cache=True, logits_to_keep=1).logits
        logits_comp = _decode_step(tok, c_comp)

    assert conv_ops == [], f"Expected 0 conv1d ops across full Inkling2Loop decode graph, got {conv_ops}"
    torch.testing.assert_close(logits_comp, logits_eager, atol=1e-5, rtol=1e-5)
