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

"""CPU unit tests for Compiled StaticCache Theseus 2.0 lossless self-speculative decoding."""

from __future__ import annotations

import types

import pytest
import torch
import torch._dynamo
from transformers.cache_utils import StaticCache
from transformers.models.inkling2_loop import (
    Inkling2LoopConfig,
    Inkling2LoopForCausalLM,
    Inkling2LoopTextConfig,
)

from halo.environments.tasks.kernelforge.compiled_theseus_static import (
    CompiledStaticBaseline3Pass,
    CompiledTheseusSpecDecoder,
    StaticCacheRollbackManager,
    _eager_attn_context,
    forward_draft_any_cache,
    install_static_verify_conv_recorder,
)
from halo.environments.tasks.kernelforge.theseus_spec_decode import (
    QUIET9_CODA_SWA_LAYERS,
    QUIET9_PRE_CODA_SWA_LAYERS,
    TheseusDraftAdapter,
    baseline_generate_3pass,
)


def _build_tiny_24l_model(seed: int = 123) -> Inkling2LoopForCausalLM:
    torch.manual_seed(seed)
    cfg = Inkling2LoopTextConfig(
        vocab_size=128,
        unpadded_vocab_size=128,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=24,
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
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        loop_num_passes=3,
        loop_gate_rank=8,
        n_layers_per_attn_res_block=6,
        eos_token_id=2,
    )
    model = Inkling2LoopForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _build_tiny_adapter(model: Inkling2LoopForCausalLM, *, quiet9: bool) -> TheseusDraftAdapter:
    return TheseusDraftAdapter(
        model,
        quiet_pre_coda_layers=QUIET9_PRE_CODA_SWA_LAYERS if quiet9 else (),
        quiet_coda_layers=QUIET9_CODA_SWA_LAYERS if quiet9 else (),
        bridge_h_rank=8,
        bridge_h_mlp_rank=8,
        bridge_b12_rank=8,
        bridge_b12_mlp_rank=8,
        coda_lora_r=4,
        coda_lora_alpha=4.0,
        quiet_mixer_rank=8,
        exit_adapter_rank=8,
        attach_coda_lora=True,
    )


def _linear_swa_kv(layer, sw: int) -> tuple[torch.Tensor, torch.Tensor]:
    cur = int(layer.cumulative_length_int)
    k, v = layer.keys, layer.values
    if getattr(layer, "_circular_layout_active", False) and cur > sw:
        shift = cur % sw
        if shift != 0:
            k = k.roll(-shift, dims=-2)
            v = v.roll(-shift, dims=-2)
    return k, v


def _assert_static_caches_bit_exact(c_rb: StaticCache, c_ref: StaticCache, *, atol: float = 1e-5) -> None:
    assert len(c_rb.layers) == len(c_ref.layers)
    for li, (l_rb, l_ref) in enumerate(zip(c_rb.layers, c_ref.layers, strict=True)):
        assert getattr(l_rb, "is_initialized", False) == getattr(l_ref, "is_initialized", False), (
            f"L{li} init mismatch"
        )
        if getattr(l_rb, "is_initialized", False):
            if getattr(l_rb, "is_sliding", False):
                assert int(l_rb.cumulative_length_int) == int(l_ref.cumulative_length_int), f"L{li} SWA int mismatch"
                sw = int(l_rb.max_cache_len)
                valid = min(int(l_rb.cumulative_length_int), sw)
                k_rb, v_rb = _linear_swa_kv(l_rb, sw)
                k_ref, v_ref = _linear_swa_kv(l_ref, sw)
                diff_k = float((k_rb[:, :, :valid, :] - k_ref[:, :, :valid, :]).abs().max().item())
                diff_v = float((v_rb[:, :, :valid, :] - v_ref[:, :, :valid, :]).abs().max().item())
                assert diff_k <= atol, f"L{li} SWA keys diff={diff_k}"
                assert diff_v <= atol, f"L{li} SWA values diff={diff_v}"
                if int(l_rb.cumulative_length_int) < sw:
                    assert int(l_rb.cumulative_length.item()) == int(l_ref.cumulative_length.item()), (
                        f"L{li} SWA tensor len mismatch"
                    )
            else:
                n_valid = int(l_ref.cumulative_length.item())
                assert int(l_rb.cumulative_length.item()) == n_valid, f"L{li} Full len mismatch"
                diff_k = float((l_rb.keys[:, :, :n_valid, :] - l_ref.keys[:, :, :n_valid, :]).abs().max().item())
                diff_v = float((l_rb.values[:, :, :n_valid, :] - l_ref.values[:, :, :n_valid, :]).abs().max().item())
                assert diff_k <= atol, f"L{li} Full keys diff={diff_k}"
                assert diff_v <= atol, f"L{li} Full values diff={diff_v}"

        if hasattr(l_rb, "conv_states"):
            for si in range(getattr(l_rb, "number_of_states", 0)):
                init_rb = l_rb.is_conv_states_initialized.get(si, False)
                init_ref = l_ref.is_conv_states_initialized.get(si, False)
                assert init_rb == init_ref, f"L{li} conv[{si}] init mismatch"
                if init_rb:
                    diff_c = float((l_rb.conv_states[si] - l_ref.conv_states[si]).abs().max().item())
                    assert diff_c <= atol, f"L{li} conv[{si}] diff={diff_c}"
            if hasattr(l_rb, "cumulative_length_linear") and l_rb.is_conv_states_initialized.get(0, False):
                assert int(l_rb.cumulative_length_linear.item()) == int(l_ref.cumulative_length_linear.item()), (
                    f"L{li} cum_lin mismatch"
                )


@pytest.mark.parametrize("prompt_len", [6, 13, 22])
@pytest.mark.parametrize("k_keep", [0, 1, 2, 3, 4, 5, 6])
def test_verify_static_rollback_exact_all_regimes(prompt_len: int, k_keep: int) -> None:
    """Verify 3-pass (48L) StaticCacheRollbackManager matches fresh replay in all 3 SWA regimes."""
    model = _build_tiny_24l_model(seed=7)
    torch.manual_seed(100 + prompt_len * 10 + k_keep)
    q_verify = 6
    prompt = torch.randint(3, 120, (1, prompt_len))
    verify_toks = torch.randint(3, 120, (1, q_verify))
    next_tok = torch.randint(3, 120, (1, 1))

    with torch.inference_mode():
        # Path A: prefill + verify(6) + rollback to k_keep + next_tok
        c_rb = StaticCache(config=model.config, max_cache_len=64)
        _ = model(input_ids=prompt, cache=c_rb, use_cache=True, logits_to_keep=1)
        install_static_verify_conv_recorder(c_rb, q_verify)
        rb = StaticCacheRollbackManager(c_rb, max_round_tokens=q_verify, mode="verify_ring")
        rb.ensure_allocated()

        # Verify pointer stability across rollback
        ptr_k0 = c_rb.layers[0].keys.data_ptr()
        ptr_k5 = c_rb.layers[5].keys.data_ptr()
        ptr_c0 = c_rb.layers[0].conv_states[0].data_ptr()

        rb.begin_round()
        _ = model(input_ids=verify_toks, cache=c_rb, use_cache=True)
        rb.rollback(k_written=q_verify, k_keep=k_keep)

        assert c_rb.layers[0].keys.data_ptr() == ptr_k0
        assert c_rb.layers[5].keys.data_ptr() == ptr_k5
        assert c_rb.layers[0].conv_states[0].data_ptr() == ptr_c0

        # Path B: fresh prefill on prompt + verify_toks[:, :k_keep]
        c_ref = StaticCache(config=model.config, max_cache_len=64)
        full_prefix = torch.cat([prompt, verify_toks[:, :k_keep]], dim=1) if k_keep > 0 else prompt
        _ = model(input_ids=full_prefix, cache=c_ref, use_cache=True, logits_to_keep=1)

        _assert_static_caches_bit_exact(c_rb, c_ref, atol=1e-5)

        # Next token logits must match
        logits_rb = model(input_ids=next_tok, cache=c_rb, use_cache=True, logits_to_keep=1).logits
        logits_ref = model(input_ids=next_tok, cache=c_ref, use_cache=True, logits_to_keep=1).logits
        max_diff = float((logits_rb - logits_ref).abs().max().item())
        assert max_diff < 2e-5, f"prompt={prompt_len} k_keep={k_keep} logits max_diff={max_diff}"


@pytest.mark.parametrize("quiet9", [True, False])
@pytest.mark.parametrize("prompt_len", [6, 13, 22])
@pytest.mark.parametrize("k_keep", [0, 1, 3, 5, 6])
def test_draft_static_rollback_exact_all_regimes(quiet9: bool, prompt_len: int, k_keep: int) -> None:
    """Verify Draft (Quiet-9 and FullSWA) StaticCacheRollbackManager matches fresh replay in all 3 regimes."""
    model = _build_tiny_24l_model(seed=11)
    adapter = _build_tiny_adapter(model, quiet9=quiet9)
    mode = "draft_varB" if quiet9 else "draft_varA"
    torch.manual_seed(200 + prompt_len * 10 + k_keep)
    k_written = 6
    prompt = torch.randint(3, 120, (1, prompt_len))
    draft_seq = torch.randint(3, 120, (1, k_written))
    next_tok = torch.randint(3, 120, (1, 1))

    with torch.inference_mode(), adapter.mode_context(mode):
        c_rb = StaticCache(config=model.config, max_cache_len=64)
        _ = forward_draft_any_cache(adapter, prompt, cache=c_rb, use_bridge=True, quiet_swa=quiet9)
        rb = StaticCacheRollbackManager(c_rb, max_round_tokens=k_written, mode="draft_stepwise")
        rb.ensure_allocated()

        ptr_k0 = c_rb.layers[0].keys.data_ptr()
        ptr_c1 = (
            c_rb.layers[1].conv_states[3].data_ptr()
            if c_rb.layers[1].is_conv_states_initialized.get(3, False)
            else None
        )

        rb.begin_round()
        for s in range(k_written):
            _ = forward_draft_any_cache(
                adapter, draft_seq[:, s : s + 1], cache=c_rb, use_bridge=True, quiet_swa=quiet9
            )
            rb.record_draft_step(s + 1)
        rb.rollback(k_written=k_written, k_keep=k_keep)

        assert c_rb.layers[0].keys.data_ptr() == ptr_k0
        if ptr_c1 is not None:
            assert c_rb.layers[1].conv_states[3].data_ptr() == ptr_c1

        # Reference fresh prefill
        c_ref = StaticCache(config=model.config, max_cache_len=64)
        full_prefix = torch.cat([prompt, draft_seq[:, :k_keep]], dim=1) if k_keep > 0 else prompt
        _ = forward_draft_any_cache(adapter, full_prefix, cache=c_ref, use_bridge=True, quiet_swa=quiet9)

        _assert_static_caches_bit_exact(c_rb, c_ref, atol=1e-5)

        logits_rb = forward_draft_any_cache(adapter, next_tok, cache=c_rb, use_bridge=True, quiet_swa=quiet9)
        logits_ref = forward_draft_any_cache(adapter, next_tok, cache=c_ref, use_bridge=True, quiet_swa=quiet9)
        max_diff = float((logits_rb - logits_ref).abs().max().item())
        assert max_diff < 2e-5, f"quiet9={quiet9} prompt={prompt_len} k_keep={k_keep} logits max_diff={max_diff}"

    adapter.detach_lora_from_model()


@pytest.mark.parametrize("quiet9", [True, False])
@pytest.mark.parametrize("gamma", [4, 5])
def test_eager_static_speculative_greedy_exact_parity_all_regimes(quiet9: bool, gamma: int) -> None:
    """Eager StaticCache speculative decoder matches 3-pass greedy tokens 100% across <sw, crossing, >=sw."""
    model = _build_tiny_24l_model(seed=19)
    adapter = _build_tiny_adapter(model, quiet9=quiet9)

    parity_ids = torch.randint(3, 120, (1, 10))
    with torch.inference_mode():
        pristine_logits = model(input_ids=parity_ids, use_cache=False).logits.clone()

    dec = CompiledTheseusSpecDecoder(
        adapter,
        gamma=gamma,
        draft_mode="draft_varB" if quiet9 else "draft_varA",
        cache_type="static",
        max_cache_len=64,
        compile_mode=None,
    )
    base_static = CompiledStaticBaseline3Pass(adapter, max_cache_len=64, compile_mode=None)

    for prompt_len in (6, 13, 22):
        torch.manual_seed(500 + prompt_len)
        prompt = torch.randint(3, 120, (1, prompt_len))
        ref_dyn = baseline_generate_3pass(adapter, prompt, max_new_tokens=28, temperature=0.0, eos_token_id=2)
        ref_stat = base_static.generate(prompt, max_new_tokens=28, temperature=0.0, eos_token_id=2)
        spec_stat = dec.generate(prompt, max_new_tokens=28, temperature=0.0, eos_token_id=2)

        assert ref_stat.result.tokens == ref_dyn.tokens, f"Static baseline mismatch for prompt_len={prompt_len}"
        assert spec_stat.result.tokens == ref_stat.result.tokens, (
            f"Greedy parity failed! quiet9={quiet9} gamma={gamma} prompt_len={prompt_len}\n"
            f"spec={spec_stat.result.tokens}\nref ={ref_stat.result.tokens}"
        )

    assert adapter.mode == "target"
    with torch.inference_mode():
        after_logits = model(input_ids=parity_ids, use_cache=False).logits
        assert float((after_logits - pristine_logits).abs().max().item()) == 0.0
    adapter.detach_lora_from_model()


def test_compiled_static_speculative_zero_recompiles_and_exact_greedy() -> None:
    """Compiled StaticCache draft+verify has ZERO steady-state recompiles, 0 graph breaks, 100% greedy match."""
    torch._dynamo.reset()
    model = _build_tiny_24l_model(seed=31)
    adapter = _build_tiny_adapter(model, quiet9=True)

    # Use backend="eager" on CPU to exercise 100% of TorchDynamo tracing, guards, graph breaks & recompiles fast.
    dec = CompiledTheseusSpecDecoder(
        adapter,
        gamma=4,
        draft_mode="draft_varB",
        cache_type="static",
        max_cache_len=64,
        compile_mode="default",
        compile_backend="eager",
        fullgraph=False,
    )
    base_static = CompiledStaticBaseline3Pass(adapter, max_cache_len=64, compile_mode=None)

    # Warm up both regimes (>= sw and < sw)
    p_long_warm = torch.randint(3, 120, (1, 20))
    p_short_warm = torch.randint(3, 120, (1, 6))
    warm = dec.warmup([p_long_warm, p_short_warm], rounds_per_prompt=2)
    assert warm["dynamo_delta"]["graph_breaks_total"] == 0, f"Unexpected graph breaks: {warm}"

    # Steady-state across DIFFERENT prompt lengths (all >= sw and < sw)
    for plen in (22, 25, 7):
        torch.manual_seed(700 + plen)
        prompt = torch.randint(3, 120, (1, plen))
        ref = base_static.generate(prompt, max_new_tokens=20, temperature=0.0, eos_token_id=2)
        spec = dec.generate(prompt, max_new_tokens=20, temperature=0.0, eos_token_id=2)
        assert spec.result.tokens == ref.result.tokens, f"Compiled greedy mismatch on plen={plen}"
        # Zero new frames, zero graph breaks, zero recompiles in steady state
        assert spec.dynamo_delta["recompiles_total"] == 0, f"Recompiled on plen={plen}: {spec.dynamo_delta}"
        assert spec.dynamo_delta["graph_breaks_total"] == 0, f"Graph break on plen={plen}: {spec.dynamo_delta}"
        if plen in (22, 25):
            assert spec.dynamo_delta["frames_total"] == 0, f"New frames on plen={plen}: {spec.dynamo_delta}"

    # Also test micro_benchmark steady-state zero recompiles
    mb = dec.micro_benchmark(torch.randint(3, 120, (1, 22)), n_draft_steps=8, n_verify_steps=4)
    assert mb["dynamo_delta_draft"]["recompiles_total"] == 0
    assert mb["dynamo_delta_verify"]["recompiles_total"] == 0
    assert mb["dynamo_delta_draft"]["frames_total"] == 0
    assert mb["dynamo_delta_verify"]["frames_total"] == 0

    adapter.detach_lora_from_model()


def test_compiled_dynamic_cache_fallback_parity() -> None:
    """Compiled DynamicCache fallback also achieves exact greedy parity and 0 steady-state recompiles."""
    torch._dynamo.reset()
    model = _build_tiny_24l_model(seed=41)
    adapter = _build_tiny_adapter(model, quiet9=True)
    dec = CompiledTheseusSpecDecoder(
        adapter,
        gamma=4,
        draft_mode="draft_varB",
        cache_type="dynamic",
        compile_mode="default",
        compile_backend="eager",
        fullgraph=False,
    )
    prompt = torch.randint(3, 120, (1, 20))
    _ = dec.warmup([prompt], rounds_per_prompt=2)
    ref = baseline_generate_3pass(adapter, prompt, max_new_tokens=18, temperature=0.0, eos_token_id=2)
    spec = dec.generate(prompt, max_new_tokens=18, temperature=0.0, eos_token_id=2)
    assert spec.result.tokens == ref.tokens
    assert spec.dynamo_delta["recompiles_total"] == 0
    adapter.detach_lora_from_model()


def test_real_inductor_tiny_looped_static_spec() -> None:
    """Smoke-test real TorchInductor compilation (mode='default') on a tiny 8L looped Inkling2Loop."""
    torch._dynamo.reset()
    torch.manual_seed(77)
    cfg = Inkling2LoopTextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=12,
        rel_extent=12,
        d_rel=4,
        n_routed_experts=2,
        num_experts_per_tok=1,
        loop_layer_index_start=2,
        loop_layer_index_end=6,
        loop_num_passes=3,
        loop_gate_rank=8,
        n_layers_per_attn_res_block=2,
        layer_types=[
            "hybrid_sliding",
            "hybrid",
            "hybrid_sliding",
            "hybrid",
            "hybrid_sliding",
            "hybrid",
            "hybrid_sliding",
            "hybrid",
        ],
        eos_token_id=2,
    )
    model = Inkling2LoopForCausalLM(cfg).eval()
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
        exit_adapter_rank=8,
        attach_coda_lora=False,
    )
    dec = CompiledTheseusSpecDecoder(
        adapter,
        gamma=3,
        draft_mode="draft_varA",
        cache_type="static",
        max_cache_len=48,
        compile_mode="default",
        compile_backend="inductor",
        fullgraph=False,
    )
    base = CompiledStaticBaseline3Pass(adapter, max_cache_len=48, compile_mode=None)
    p_long = torch.randint(3, 60, (1, 14))
    p_short = torch.randint(3, 60, (1, 5))
    _ = dec.warmup([p_long, p_short], rounds_per_prompt=2)

    # Steady-state across >= sw, another >= sw, and < sw (even crossing sw=12)
    for plen in (16, 19, 6):
        p = torch.randint(3, 60, (1, plen))
        ref = base.generate(p, max_new_tokens=16, temperature=0.0, eos_token_id=2)
        spec = dec.generate(p, max_new_tokens=16, temperature=0.0, eos_token_id=2)
        assert spec.result.tokens == ref.result.tokens
        assert spec.dynamo_delta["recompiles_total"] == 0, f"Recompiled on plen={plen}: {spec.dynamo_delta}"
        assert spec.dynamo_delta["graph_breaks_total"] == 0, f"Graph break on plen={plen}: {spec.dynamo_delta}"
        assert spec.dynamo_delta["frames_total"] == 0, f"New frames on plen={plen}: {spec.dynamo_delta}"

    mb = dec.micro_benchmark(torch.randint(3, 60, (1, 16)), n_draft_steps=8, n_verify_steps=4)
    assert mb["dynamo_delta_draft"]["recompiles_total"] == 0
    assert mb["dynamo_delta_verify"]["recompiles_total"] == 0
    assert mb["dynamo_delta_draft"]["frames_total"] == 0
    assert mb["dynamo_delta_verify"]["frames_total"] == 0


def test_eager_attn_context_multimodal_cascading_restore() -> None:
    """Verify _eager_attn_context restores composite multimodal Inkling2LoopConfig cleanly.

    PretrainedConfig._attn_implementation is a cascading property on Inkling2LoopConfig that
    mutates text_config._attn_implementation when assigned; snapshotting in Pass 1 before
    mutating in Pass 2 ensures text_config is never left stuck at 'eager' on exit.
    """
    cfg = Inkling2LoopConfig()
    cfg._attn_implementation = "inkling2_relative_flex"
    assert cfg._attn_implementation == "inkling2_relative_flex"
    assert cfg.text_config._attn_implementation == "inkling2_relative_flex"

    layer = types.SimpleNamespace(self_attn=types.SimpleNamespace(config=cfg.text_config))
    backbone = types.SimpleNamespace(config=cfg.text_config, layers=[layer])
    model = types.SimpleNamespace(config=cfg)

    with _eager_attn_context(model, backbone):
        assert cfg._attn_implementation == "eager"
        assert cfg.text_config._attn_implementation == "eager"
        assert layer.self_attn.config._attn_implementation == "eager"

    assert cfg._attn_implementation == "inkling2_relative_flex"
    assert cfg.text_config._attn_implementation == "inkling2_relative_flex"
    assert layer.self_attn.config._attn_implementation == "inkling2_relative_flex"

    with pytest.raises(RuntimeError, match="boom"):
        with _eager_attn_context(model, backbone):
            assert cfg.text_config._attn_implementation == "eager"
            raise RuntimeError("boom")

    assert cfg._attn_implementation == "inkling2_relative_flex"
    assert cfg.text_config._attn_implementation == "inkling2_relative_flex"
    assert layer.self_attn.config._attn_implementation == "inkling2_relative_flex"


@pytest.mark.parametrize("quiet9", [True, False])
@pytest.mark.parametrize("prompt_len", [6, 13, 22])
def test_draft_q2_fused_catchup_bit_exact_all_regimes(quiet9: bool, prompt_len: int) -> None:
    """Verify fused compiled draft_q2 catch-up + rollback matches 2x draft_q1 bit-exactly across all 3 SWA regimes."""
    model = _build_tiny_24l_model(seed=123)
    adapter = _build_tiny_adapter(model, quiet9=quiet9)
    torch.manual_seed(99)
    for p in adapter.draft_parameters():
        p.data.normal_(0, 0.05)

    mode = "draft_varB" if quiet9 else "draft_varA"
    prompt = torch.randint(3, 120, (1, prompt_len))
    seq = torch.randint(3, 120, (1, 7))

    with torch.inference_mode():
        adapter.set_mode(mode)
        for k_keep in (2, 3, 4, 5):
            c1 = StaticCache(config=model.config, max_cache_len=64)
            c2 = StaticCache(config=model.config, max_cache_len=64)
            _ = forward_draft_any_cache(adapter, prompt, cache=c1, use_bridge=True, quiet_swa=quiet9, logits_to_keep=1)
            _ = forward_draft_any_cache(adapter, prompt, cache=c2, use_bridge=True, quiet_swa=quiet9, logits_to_keep=1)
            rb1 = StaticCacheRollbackManager(c1, max_round_tokens=5, mode="draft_stepwise")
            rb2 = StaticCacheRollbackManager(c2, max_round_tokens=5, mode="draft_stepwise")
            rb1.begin_round()
            rb2.begin_round()

            _ = forward_draft_any_cache(
                adapter, seq[:, 0:1], cache=c1, use_bridge=True, quiet_swa=quiet9, logits_to_keep=1
            )
            rb1.record_draft_step(1)
            l1_0 = forward_draft_any_cache(
                adapter, seq[:, 1:2], cache=c1, use_bridge=True, quiet_swa=quiet9, logits_to_keep=1
            )
            rb1.record_draft_step(2)

            l2_0 = forward_draft_any_cache(
                adapter, seq[:, 0:2], cache=c2, use_bridge=True, quiet_swa=quiet9, logits_to_keep=1
            )
            rb2.record_draft_step(2)
            assert float((l1_0 - l2_0).abs().max().item()) < 1e-5

            for s in range(3):
                l1 = forward_draft_any_cache(
                    adapter, seq[:, 2 + s : 3 + s], cache=c1, use_bridge=True, quiet_swa=quiet9, logits_to_keep=1
                )
                rb1.record_draft_step(3 + s)
                l2 = forward_draft_any_cache(
                    adapter, seq[:, 2 + s : 3 + s], cache=c2, use_bridge=True, quiet_swa=quiet9, logits_to_keep=1
                )
                rb2.record_draft_step(3 + s)
                assert float((l1 - l2).abs().max().item()) < 1e-5

            rb1.rollback(k_written=5, k_keep=k_keep)
            rb2.rollback(k_written=5, k_keep=k_keep)
            ln1 = forward_draft_any_cache(
                adapter, seq[:, 6:7], cache=c1, use_bridge=True, quiet_swa=quiet9, logits_to_keep=1
            )
            ln2 = forward_draft_any_cache(
                adapter, seq[:, 6:7], cache=c2, use_bridge=True, quiet_swa=quiet9, logits_to_keep=1
            )
            assert float((ln1 - ln2).abs().max().item()) < 1e-5
    adapter.detach_lora_from_model()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
