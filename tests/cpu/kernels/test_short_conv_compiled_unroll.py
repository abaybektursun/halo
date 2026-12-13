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

"""CPU tests for compiled ``1 <= q_len <= 8`` unrolled ShortConvolution in ``halo.models.families.inkling2``."""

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
from halo.environments.tasks.kernelforge.compiled_theseus_static import (
    CompiledStaticBaseline3Pass,
    CompiledTheseusSpecDecoder,
    install_static_verify_conv_recorder,
)
from halo.environments.tasks.kernelforge.theseus_spec_decode import TheseusDraftAdapter
from halo.models.families.inkling2 import _compiled_short_conv_small_q_step, apply_inkling2_patches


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


def test_compiled_small_q_unroll_bypassed_for_eager_grad_large_q_record_past_and_opt_out(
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
        return _compiled_short_conv_small_q_step(*args, **kwargs)

    monkeypatch.setattr(inkling2_mod, "_compiled_short_conv_small_q_step", _spy_unroll)

    # 1. Eager q=1 and q=5 must NOT invoke the compiled unroll helper.
    c_static = StaticCache(config=cfg, max_cache_len=64)
    with torch.no_grad():
        mod(torch.randn(1, 5, hidden_size), cache=c_static)
        _ = mod(torch.randn(1, 1, hidden_size), cache=c_static)
        _ = mod(torch.randn(1, 5, hidden_size), cache=c_static)
    assert unroll_calls == 0

    # 2. Compiled q in (1, 2, 5, 8) MUST use the compiled unroll with 0 conv1d ops.
    for q_len in (1, 2, 5, 8):
        q_ops: list[str] = []

        @torch.compile(fullgraph=True, backend=_capture_conv_ops(q_ops))
        def _step_q(x: torch.Tensor, cache: StaticCache) -> torch.Tensor:
            return mod(x, cache=cache)

        calls_before = unroll_calls
        with torch.no_grad():
            _ = _step_q(torch.randn(1, q_len, hidden_size), c_static)
        assert unroll_calls == calls_before + 1, f"Expected unroll call for q_len={q_len}"
        assert q_ops == [], f"Expected 0 conv1d ops for q_len={q_len}, got {q_ops}"

    # 3. Compiled q=9 (> 8) must stay on upstream conv1d.
    unroll_calls = 0
    large_q_ops: list[str] = []

    @torch.compile(fullgraph=True, backend=_capture_conv_ops(large_q_ops))
    def _step_q9(x: torch.Tensor, cache: StaticCache) -> torch.Tensor:
        return mod(x, cache=cache)

    with torch.no_grad():
        _ = _step_q9(torch.randn(1, 9, hidden_size), c_static)
    assert unroll_calls == 0
    assert len(large_q_ops) == 1

    # 4. Compiled training (grad_enabled) must stay on upstream conv1d with exact gradients.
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

    # 5. Compiled q=1 / q=5 with DynamicCache past-recording enabled must stay on upstream.
    rec_ops: list[str] = []

    @torch.compile(fullgraph=True, backend=_capture_conv_ops(rec_ops))
    def _rec_q5(x: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        return mod(x, cache=cache)

    c_dyn = DynamicCache(config=cfg)
    c_dyn.activate_past_recording()
    with torch.no_grad():
        mod(torch.randn(1, 5, hidden_size), cache=c_dyn)
        _ = _rec_q5(torch.randn(1, 5, hidden_size), c_dyn)
    assert unroll_calls == 0
    assert len(rec_ops) == 1

    # 6. Explicit opt-out via fused_short_conv_enabled() -> False stays on upstream conv1d.
    monkeypatch.setattr(inkling2_mod, "fused_short_conv_enabled", lambda: False)
    opt_out_ops: list[str] = []

    @torch.compile(fullgraph=True, backend=_capture_conv_ops(opt_out_ops))
    def _opt_out_q5(x: torch.Tensor, cache: StaticCache) -> torch.Tensor:
        return mod(x, cache=cache)

    with torch.no_grad():
        _ = _opt_out_q5(torch.randn(1, 5, hidden_size), c_static)
    assert unroll_calls == 0
    assert len(opt_out_ops) == 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("use_mask", [False, True])
def test_compiled_5x_q1_vs_1x_q5_bit_exact_eager_and_inductor(
    dtype: torch.dtype,
    has_bias: bool,
    use_mask: bool,
) -> None:
    """Bit-exact ``5 × (q_len=1)`` vs ``1 × (q_len=5)`` parity (``max_abs == 0.0``, ``torch.equal == True``)
    in both BF16 and FP32 under eager helper execution and ``torch.compile(fullgraph=True, backend='inductor')``,
    including static-address ``conv_state`` and Theseus ``_verify_conv_ring`` rollback snapshots."""
    apply_inkling2_patches()
    torch._dynamo.reset()
    torch.manual_seed(313 + (1 if dtype == torch.bfloat16 else 0) + (2 if has_bias else 0) + (4 if use_mask else 0))

    hidden_size = 64
    kernel_size = 4
    cfg = _make_loop_cfg(hidden_size)
    mod = Inkling2LoopShortConvolution(hidden_size, kernel_size, layer_idx=0, conv_idx=0).to(dtype).eval()
    nn.init.normal_(mod.conv1d.weight, std=0.25)
    if has_bias:
        mod.conv1d.bias = nn.Parameter(torch.randn(hidden_size, dtype=dtype) * 0.1)

    prefill = torch.randn(1, 6, hidden_size, dtype=dtype)
    xs = torch.randn(1, 5, hidden_size, dtype=dtype)
    cm = torch.tensor([[True, False, True, True, False]]) if use_mask else None

    # --- A. Direct eager helper: 5 × (q_len=1) vs 1 × (q_len=5) ---
    ce1 = StaticCache(config=cfg, max_cache_len=32)
    ce5 = StaticCache(config=cfg, max_cache_len=32)
    with torch.no_grad():
        mod(prefill, cache=ce1)
        mod(prefill, cache=ce5)
        install_static_verify_conv_recorder(ce5, q_verify=5)
        cs_e1 = ce1.get_conv_state(0, state_idx=0)
        cs_e5 = ce5.get_conv_state(0, state_idx=0)
        ring_e5 = ce5.layers[0]._verify_conv_ring[0]

        snaps_e1 = [cs_e1.clone()]
        ye1_list = []
        for t in range(5):
            ye1_list.append(
                _compiled_short_conv_small_q_step(
                    xs[:, t : t + 1, :],
                    cs_e1,
                    mod.conv1d.weight,
                    mod.conv1d.bias,
                    None if cm is None else cm[:, t : t + 1],
                    kernel_size,
                )
            )
            snaps_e1.append(cs_e1.clone())
        ye1 = torch.cat(ye1_list, dim=1)
        ye5 = _compiled_short_conv_small_q_step(
            xs,
            cs_e5,
            mod.conv1d.weight,
            mod.conv1d.bias,
            cm,
            kernel_size,
            verify_conv_ring=ring_e5,
        )
        assert torch.equal(ye1, ye5), f"Eager helper 5x1 vs 1x5 max_abs={(ye1.float() - ye5.float()).abs().max()}"
        assert float((ye1.float() - ye5.float()).abs().max().item()) == 0.0
        assert torch.equal(cs_e1, cs_e5)
        for k_keep in range(6):
            assert torch.equal(ring_e5[..., k_keep : k_keep + kernel_size], snaps_e1[k_keep])

    # --- B. Compiled Inductor fullgraph: 5 × (q_len=1) vs 1 × (q_len=5), 0 breaks, 0 steady recompiles ---
    c1 = StaticCache(config=cfg, max_cache_len=32)
    c5 = StaticCache(config=cfg, max_cache_len=32)
    with torch.no_grad():
        mod(prefill, cache=c1)
        mod(prefill, cache=c5)
        install_static_verify_conv_recorder(c5, q_verify=5)
        ptr_cs1 = c1.get_conv_state(0, state_idx=0).data_ptr()
        ptr_cs5 = c5.get_conv_state(0, state_idx=0).data_ptr()
        ptr_ring5 = c5.layers[0]._verify_conv_ring[0].data_ptr()

        @torch.compile(fullgraph=True, backend="inductor")
        def _step_q1(x: torch.Tensor, cache: StaticCache, mask: torch.Tensor | None) -> torch.Tensor:
            return mod(x, cache=cache, conv_mask=mask)

        @torch.compile(fullgraph=True, backend="inductor")
        def _step_q5(x: torch.Tensor, cache: StaticCache, mask: torch.Tensor | None) -> torch.Tensor:
            return mod(x, cache=cache, conv_mask=mask)

        # Warmup compilation on a separate scratch cache first so steady-state counters are cleanly measurable.
        c_warm1 = StaticCache(config=cfg, max_cache_len=32)
        c_warm5 = StaticCache(config=cfg, max_cache_len=32)
        mod(prefill, cache=c_warm1)
        mod(prefill, cache=c_warm5)
        install_static_verify_conv_recorder(c_warm5, q_verify=5)
        _ = _step_q1(xs[:, 0:1, :], c_warm1, None if cm is None else cm[:, 0:1])
        _ = _step_q5(xs, c_warm5, cm)

        recompiles_before = sum(torch._dynamo.utils.counters.get("recompiles", {}).values())
        breaks_before = sum(torch._dynamo.utils.counters.get("graph_break", {}).values())

        snaps_c1 = [c1.get_conv_state(0, state_idx=0).clone()]
        y1_list = []
        for t in range(5):
            y1_list.append(_step_q1(xs[:, t : t + 1, :], c1, None if cm is None else cm[:, t : t + 1]))
            snaps_c1.append(c1.get_conv_state(0, state_idx=0).clone())
        y1 = torch.cat(y1_list, dim=1)
        y5 = _step_q5(xs, c5, cm)

        recompiles_after = sum(torch._dynamo.utils.counters.get("recompiles", {}).values())
        breaks_after = sum(torch._dynamo.utils.counters.get("graph_break", {}).values())

    assert breaks_after == breaks_before, f"Unexpected graph breaks: {breaks_after - breaks_before}"
    assert recompiles_after == recompiles_before, (
        f"Unexpected steady recompiles: {recompiles_after - recompiles_before}"
    )
    assert torch.equal(y1, y5), f"Inductor 5x1 vs 1x5 max_abs={(y1.float() - y5.float()).abs().max()}"
    assert float((y1.float() - y5.float()).abs().max().item()) == 0.0
    if dtype == torch.float32:
        torch.testing.assert_close(y1, ye1, atol=1e-6, rtol=1e-6)
    else:
        torch.testing.assert_close(y1.float(), ye1.float(), atol=5e-3, rtol=1e-2)
    assert torch.equal(c1.get_conv_state(0, state_idx=0), c5.get_conv_state(0, state_idx=0))
    assert c1.get_conv_state(0, state_idx=0).data_ptr() == ptr_cs1
    assert c5.get_conv_state(0, state_idx=0).data_ptr() == ptr_cs5
    assert c5.layers[0]._verify_conv_ring[0].data_ptr() == ptr_ring5
    ring_c5 = c5.layers[0]._verify_conv_ring[0]
    for k_keep in range(6):
        assert torch.equal(ring_c5[..., k_keep : k_keep + kernel_size], snaps_c1[k_keep])


def test_full_tiny_inkling2_loop_compiled_decode_and_verify_zero_conv1d_ops() -> None:
    apply_inkling2_patches()
    torch._dynamo.reset()
    torch.manual_seed(55)

    cfg = _make_loop_cfg(hidden_size=32, num_hidden_layers=6)
    model = Inkling2LoopForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    prompt = torch.randint(3, 60, (1, 6), dtype=torch.long)

    for q_len in (1, 2, 5):
        toks = torch.randint(3, 60, (1, q_len), dtype=torch.long)
        c_eager = StaticCache(config=cfg, max_cache_len=32)
        c_comp = StaticCache(config=cfg, max_cache_len=32)
        with torch.no_grad():
            _ = model(input_ids=prompt, cache=c_eager, use_cache=True, logits_to_keep=1)
            _ = model(input_ids=prompt, cache=c_comp, use_cache=True, logits_to_keep=1)

        conv_ops: list[str] = []

        @torch.compile(fullgraph=True, backend=_capture_conv_ops(conv_ops))
        def _step(inp: torch.Tensor, cache: StaticCache) -> torch.Tensor:
            return model(input_ids=inp, cache=cache, use_cache=True, logits_to_keep=q_len).logits

        with torch.no_grad():
            logits_eager = model(input_ids=toks, cache=c_eager, use_cache=True, logits_to_keep=q_len).logits
            logits_comp = _step(toks, c_comp)

        assert conv_ops == [], f"Expected 0 conv1d ops for q_len={q_len}, got {conv_ops}"
        torch.testing.assert_close(logits_comp, logits_eager, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_patched_compiled_theseus_spec_decoder_bit_exact_and_zero_breaks(dtype: torch.dtype) -> None:
    """End-to-end patched ``apply_inkling2_patches()`` ``CompiledTheseusSpecDecoder`` fullgraph probe
    with ``HALO_FUSED_SHORT_CONV=1``: verifies 100% token-exact parity vs compiled ``q_len=1`` baseline,
    0 graph breaks, and 0 steady-state recompiles in both BF16 and FP32."""
    apply_inkling2_patches()
    assert inkling2_mod.fused_short_conv_enabled(), "Test requires HALO_FUSED_SHORT_CONV=1"
    torch._dynamo.reset()
    torch.manual_seed(909)

    cfg = Inkling2LoopTextConfig(
        vocab_size=128,
        unpadded_vocab_size=128,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=6,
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
        loop_num_passes=3,
        loop_gate_rank=8,
        n_layers_per_attn_res_block=2,
        eos_token_id=2,
    )
    model = Inkling2LoopForCausalLM(cfg).to(dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    adapter = TheseusDraftAdapter(
        model,
        quiet_pre_coda_layers=(),
        quiet_coda_layers=(),
        bridge_h_rank=8,
        bridge_h_mlp_rank=8,
        bridge_b12_rank=8,
        bridge_b12_mlp_rank=8,
        coda_lora_r=4,
        coda_lora_alpha=4.0,
        quiet_mixer_rank=8,
        exit_adapter_rank=8,
        attach_coda_lora=False,
    )
    adapter.to(dtype)

    dec = CompiledTheseusSpecDecoder(
        adapter,
        gamma=4,
        draft_mode="draft_varB",
        cache_type="static",
        max_cache_len=64,
        compile_mode="default",
        compile_backend="eager",
        fullgraph=True,
    )
    base = CompiledStaticBaseline3Pass(
        adapter,
        max_cache_len=64,
        compile_mode="default",
        compile_backend="eager",
        fullgraph=True,
    )

    p_warm_long = torch.randint(3, 120, (1, 20), dtype=torch.long)
    p_warm_short = torch.randint(3, 120, (1, 6), dtype=torch.long)
    warm_dec = dec.warmup([p_warm_long, p_warm_short], rounds_per_prompt=2)
    assert warm_dec["dynamo_delta"]["graph_breaks_total"] == 0, f"Unexpected breaks: {warm_dec}"
    _ = base.warmup([p_warm_long, p_warm_short], steps_per_prompt=2)

    for plen in (22, 7):
        torch.manual_seed(1200 + plen)
        prompt = torch.randint(3, 120, (1, plen), dtype=torch.long)
        ref = base.generate(prompt, max_new_tokens=16, temperature=0.0, eos_token_id=2)
        spec = dec.generate(prompt, max_new_tokens=16, temperature=0.0, eos_token_id=2)
        assert spec.result.tokens == ref.result.tokens, (
            f"Compiled Theseus parity failed ({dtype}, plen={plen}):\n"
            f"spec={spec.result.tokens}\nref ={ref.result.tokens}"
        )
        assert spec.dynamo_delta["graph_breaks_total"] == 0, f"Steady breaks: {spec.dynamo_delta}"
        assert spec.dynamo_delta["recompiles_total"] == 0, f"Steady recompiles: {spec.dynamo_delta}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
