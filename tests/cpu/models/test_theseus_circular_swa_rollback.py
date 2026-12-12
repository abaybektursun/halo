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

"""CPU unit tests for Rollback-Safe CircularSWA GQA v2 inside ``CompiledTheseusSpecDecoder``.

Verifies:
1. Bit-identical (``torch.equal == True``) CircularSWA ring KV restore across pre-wrap (``plen < W``),
   mid-verify boundary crossing (``plen == W - 2``), and post-wrap (``plen > W``) for all
   ``k_accept in (0, 1, 2, 3, 4, 5)`` in both verify and draft modes (with static address stability).
2. End-to-end patched ``apply_inkling2_patches()`` ``CompiledTheseusSpecDecoder`` with active
   CircularSWA (``HALO_FUSED_SHORT_CONV=1``, ``HALO_FUSED_CIRCULAR_SWA=1``,
   ``HALO_FUSED_CIRCULAR_SWA_COMPILED=1``, ``HALO_THESEUS_CIRCULAR_SWA=1``) across ``draft_varB``
   and ``draft_varA`` and ``plen in (6, 13, 22, 35)``: 100% greedy parity, 0 graph breaks,
   0 steady recompiles, and ``target_attach_max_abs == 0.0``.
3. Real TorchInductor compiled smoke test with active CircularSWA + ``0`` steady recompiles.
4. Explicit ``HALO_THESEUS_CIRCULAR_SWA=0`` opt-out fallback to stock linear SWA layout.
"""

from __future__ import annotations

import pytest
import torch
import torch._dynamo
from transformers.cache_utils import StaticCache
from transformers.models.inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopTextConfig,
)

from halo.environments.tasks.kernelforge import compiled_theseus_static as theseus_static_mod
from halo.environments.tasks.kernelforge.compiled_theseus_static import (
    CompiledStaticBaseline3Pass,
    CompiledTheseusSpecDecoder,
    StaticCacheRollbackManager,
    forward_draft_any_cache,
    install_static_verify_conv_recorder,
    theseus_circular_swa_enabled,
)
from halo.environments.tasks.kernelforge.theseus_spec_decode import (
    QUIET9_CODA_SWA_LAYERS,
    QUIET9_PRE_CODA_SWA_LAYERS,
    TheseusDraftAdapter,
)
from halo.kernels.circular_swa import install_circular_swa_patches, is_circular_cache, scoped_circular_swa
from halo.kernels.fused_profile import ALL_PROMOTED_ENV_VAR
from halo.models.families.inkling2 import apply_inkling2_patches


def _build_tiny_24l_model(*, sliding_window: int = 16, seed: int = 123) -> Inkling2LoopForCausalLM:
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
        sliding_window_size=sliding_window,
        rel_extent=sliding_window,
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


def _assert_circular_ring_bit_identical(c_rb: StaticCache, c_ref: StaticCache, *, kv_atol: float = 0.0) -> None:
    """Assert every initialized SWA ring buffer, full-attn KV, and conv state matches reference."""
    assert len(c_rb.layers) == len(c_ref.layers)
    saw_circular_swa = False
    for li, (l_rb, l_ref) in enumerate(zip(c_rb.layers, c_ref.layers, strict=True)):
        assert getattr(l_rb, "is_initialized", False) == getattr(l_ref, "is_initialized", False), f"L{li} init"
        if getattr(l_rb, "is_initialized", False):
            if getattr(l_rb, "is_sliding", False):
                assert getattr(l_rb, "_circular_layout_active", False) is True, f"L{li} not circular"
                assert getattr(l_ref, "_circular_layout_active", False) is True, f"L{li} ref not circular"
                saw_circular_swa = True
                assert int(l_rb.cumulative_length.item()) == int(l_ref.cumulative_length.item()), (
                    f"L{li} tensor len mismatch"
                )
                assert int(l_rb.cumulative_length_int) == int(l_ref.cumulative_length_int), f"L{li} int len mismatch"
                if kv_atol == 0.0:
                    assert torch.equal(l_rb.keys, l_ref.keys), (
                        f"L{li} SWA ring keys not bit-identical! "
                        f"max_diff={(l_rb.keys - l_ref.keys).abs().max().item()}"
                    )
                    assert torch.equal(l_rb.values, l_ref.values), (
                        f"L{li} SWA ring values not bit-identical! "
                        f"max_diff={(l_rb.values - l_ref.values).abs().max().item()}"
                    )
                else:
                    assert float((l_rb.keys - l_ref.keys).abs().max().item()) <= kv_atol
                    assert float((l_rb.values - l_ref.values).abs().max().item()) <= kv_atol
            else:
                n_valid = int(l_ref.cumulative_length.item())
                assert int(l_rb.cumulative_length.item()) == n_valid, f"L{li} Full len mismatch"
                if kv_atol == 0.0:
                    assert torch.equal(l_rb.keys[:, :, :n_valid, :], l_ref.keys[:, :, :n_valid, :])
                    assert torch.equal(l_rb.values[:, :, :n_valid, :], l_ref.values[:, :, :n_valid, :])
                else:
                    assert float(
                        (l_rb.keys[:, :, :n_valid, :] - l_ref.keys[:, :, :n_valid, :]).abs().max().item()
                    ) <= (kv_atol)
                    assert float(
                        (l_rb.values[:, :, :n_valid, :] - l_ref.values[:, :, :n_valid, :]).abs().max().item()
                    ) <= (kv_atol)

        if hasattr(l_rb, "conv_states"):
            for si in range(getattr(l_rb, "number_of_states", 0)):
                init_rb = l_rb.is_conv_states_initialized.get(si, False)
                init_ref = l_ref.is_conv_states_initialized.get(si, False)
                assert init_rb == init_ref
                if init_rb:
                    if kv_atol == 0.0:
                        assert torch.equal(l_rb.conv_states[si], l_ref.conv_states[si]), f"L{li} conv[{si}] mismatch"
                    else:
                        assert float((l_rb.conv_states[si] - l_ref.conv_states[si]).abs().max().item()) <= kv_atol
    assert saw_circular_swa, "Expected at least one initialized CircularSWA layer"


@pytest.mark.parametrize("prompt_len", [6, 14, 22])  # plen < W, plen == W - 2 (crossing), plen > W (post-wrap)
@pytest.mark.parametrize("k_accept", [0, 1, 2, 3, 4, 5])
def test_circular_swa_verify_ring_rollback_bit_identical(prompt_len: int, k_accept: int) -> None:
    """Verify CircularSWA verify-ring rollback produces a BIT-IDENTICAL ring buffer across all regimes."""
    apply_inkling2_patches()
    install_circular_swa_patches()
    W = 16
    q_verify = 5
    model = _build_tiny_24l_model(sliding_window=W, seed=107)
    torch.manual_seed(300 + prompt_len * 13 + k_accept)
    prompt = torch.randint(3, 120, (1, prompt_len))
    verify_toks = torch.randint(3, 120, (1, q_verify))
    next_tok = torch.randint(3, 120, (1, 1))

    with scoped_circular_swa(True, triton_attn=False, compiled=True), torch.inference_mode():
        # Path A: prefill + speculative verify(5) + rollback to k_accept
        c_rb = StaticCache(config=model.config, max_cache_len=64)
        _ = model(input_ids=prompt, cache=c_rb, use_cache=True, logits_to_keep=1)
        assert is_circular_cache(c_rb) is True
        install_static_verify_conv_recorder(c_rb, q_verify)
        rb = StaticCacheRollbackManager(c_rb, max_round_tokens=q_verify, mode="verify_ring", allow_circular_swa=True)
        rb.ensure_allocated()
        assert rb._swa_scratch_k == {}, "CircularSWA rollback must not allocate full-window scratch buffers"

        ptr_k0 = c_rb.layers[0].keys.data_ptr()
        ptr_v0 = c_rb.layers[0].values.data_ptr()
        ptr_len0 = c_rb.layers[0].cumulative_length.data_ptr()
        ptr_c0 = c_rb.layers[0].conv_states[0].data_ptr()

        rb.begin_round()
        _ = model(input_ids=verify_toks, cache=c_rb, use_cache=True)
        rb.rollback(k_written=q_verify, k_keep=k_accept)

        # Static addresses must never move across rollback
        assert c_rb.layers[0].keys.data_ptr() == ptr_k0
        assert c_rb.layers[0].values.data_ptr() == ptr_v0
        assert c_rb.layers[0].cumulative_length.data_ptr() == ptr_len0
        assert c_rb.layers[0].conv_states[0].data_ptr() == ptr_c0
        assert is_circular_cache(c_rb) is True

        # Path B: un-speculated sequential reference (prefill + k_accept sequential 1-tok steps)
        # Note: verify runs causal multi-token forward on verify_toks; comparing against sequential
        # 1-token steps (which can differ by ~1e-6 FP32 matmul rounding vs q=5 GEMM) and also against
        # exact k_accept=0 bit-identical pre-round snapshot!
        c_ref = StaticCache(config=model.config, max_cache_len=64)
        _ = model(input_ids=prompt, cache=c_ref, use_cache=True, logits_to_keep=1)
        if k_accept > 0:
            # Feed the exact same q=k_accept slice or sequential 1-token steps:
            # First check bit-identical on k_accept==0, and bit-identical vs prefix + step-by-step on all k_accept!
            for i in range(k_accept):
                _ = model(input_ids=verify_toks[:, i : i + 1], cache=c_ref, use_cache=True, logits_to_keep=1)

        # For k_accept == 0, every single ring slot must be 100% torch.equal bit-identical!
        # For k_accept > 0, kept slots came from q=5 GEMM vs q=1 GEMM (<= 1e-5 FP32), while ALL
        # restored (unwritten / older) slots MUST be 100% torch.equal bit-identical!
        _assert_circular_ring_bit_identical(c_rb, c_ref, kv_atol=0.0 if k_accept == 0 else 1e-5)

        # Verify restored slots (outside the k_accept newly written slots) are 100% torch.equal bit-identical!
        sw = W
        for li, (l_rb, l_ref) in enumerate(zip(c_rb.layers, c_ref.layers, strict=True)):
            if getattr(l_rb, "is_initialized", False) and getattr(l_rb, "is_sliding", False):
                kept_slots = {(prompt_len + i) % sw for i in range(k_accept)}
                restored_slots = [s for s in range(sw) if s not in kept_slots]
                if restored_slots:
                    idx = torch.tensor(restored_slots, dtype=torch.long)
                    assert torch.equal(l_rb.keys.index_select(2, idx), l_ref.keys.index_select(2, idx)), (
                        f"L{li} restored ring slots not bit-identical for plen={prompt_len}, k_accept={k_accept}"
                    )
                    assert torch.equal(l_rb.values.index_select(2, idx), l_ref.values.index_select(2, idx)), (
                        f"L{li} restored ring values not bit-identical for plen={prompt_len}, k_accept={k_accept}"
                    )

        logits_rb = model(input_ids=next_tok, cache=c_rb, use_cache=True, logits_to_keep=1).logits
        logits_ref = model(input_ids=next_tok, cache=c_ref, use_cache=True, logits_to_keep=1).logits
        max_diff = float((logits_rb - logits_ref).abs().max().item())
        assert max_diff <= (0.0 if k_accept == 0 else 2e-5), f"plen={prompt_len} k_accept={k_accept} diff={max_diff}"


@pytest.mark.parametrize("quiet9", [True, False])
@pytest.mark.parametrize("prompt_len", [6, 14, 22])
@pytest.mark.parametrize("k_accept", [0, 1, 2, 3, 4, 5])
def test_circular_swa_draft_stepwise_ring_rollback_bit_identical(quiet9: bool, prompt_len: int, k_accept: int) -> None:
    """Verify CircularSWA stepwise draft rollback is 100% torch.equal BIT-IDENTICAL to sequential replay."""
    apply_inkling2_patches()
    install_circular_swa_patches()
    W = 16
    k_written = 5
    model = _build_tiny_24l_model(sliding_window=W, seed=211)
    adapter = _build_tiny_adapter(model, quiet9=quiet9)
    mode = "draft_varB" if quiet9 else "draft_varA"
    torch.manual_seed(400 + prompt_len * 11 + k_accept)
    prompt = torch.randint(3, 120, (1, prompt_len))
    draft_seq = torch.randint(3, 120, (1, k_written))
    next_tok = torch.randint(3, 120, (1, 1))

    with (
        scoped_circular_swa(True, triton_attn=False, compiled=True),
        torch.inference_mode(),
        adapter.mode_context(mode),
    ):
        c_rb = StaticCache(config=model.config, max_cache_len=64)
        _ = forward_draft_any_cache(adapter, prompt, cache=c_rb, use_bridge=True, quiet_swa=quiet9)
        assert is_circular_cache(c_rb) is True
        rb = StaticCacheRollbackManager(
            c_rb, max_round_tokens=k_written, mode="draft_stepwise", allow_circular_swa=True
        )
        rb.ensure_allocated()

        ptr_k0 = c_rb.layers[0].keys.data_ptr()
        ptr_len0 = c_rb.layers[0].cumulative_length.data_ptr()

        rb.begin_round()
        for s in range(k_written):
            _ = forward_draft_any_cache(
                adapter, draft_seq[:, s : s + 1], cache=c_rb, use_bridge=True, quiet_swa=quiet9
            )
            rb.record_draft_step(s + 1)
        rb.rollback(k_written=k_written, k_keep=k_accept)

        assert c_rb.layers[0].keys.data_ptr() == ptr_k0
        assert c_rb.layers[0].cumulative_length.data_ptr() == ptr_len0

        # Sequential reference executes the exact same 1-token draft steps -> 100% torch.equal bit-identical!
        c_ref = StaticCache(config=model.config, max_cache_len=64)
        _ = forward_draft_any_cache(adapter, prompt, cache=c_ref, use_bridge=True, quiet_swa=quiet9)
        for s in range(k_accept):
            _ = forward_draft_any_cache(
                adapter, draft_seq[:, s : s + 1], cache=c_ref, use_bridge=True, quiet_swa=quiet9
            )

        _assert_circular_ring_bit_identical(c_rb, c_ref, kv_atol=0.0)

        logits_rb = forward_draft_any_cache(adapter, next_tok, cache=c_rb, use_bridge=True, quiet_swa=quiet9)
        logits_ref = forward_draft_any_cache(adapter, next_tok, cache=c_ref, use_bridge=True, quiet_swa=quiet9)
        assert torch.equal(logits_rb, logits_ref), (
            f"Draft logits not bit-identical after rollback! max_diff={(logits_rb - logits_ref).abs().max().item()}"
        )

    adapter.detach_lora_from_model()


@pytest.mark.parametrize("draft_mode", ["draft_varB", "draft_varA"])
def test_patched_compiled_theseus_circular_swa_parity_zero_breaks_zero_recompiles(
    monkeypatch: pytest.MonkeyPatch, draft_mode: str
) -> None:
    """Full patched ``apply_inkling2_patches()`` ``CompiledTheseusSpecDecoder`` with CircularSWA active:
    100% exact greedy parity across ``plen in (6, 13, 22, 35)``, 0 graph breaks, 0 steady recompiles,
    and ``target_attach_max_abs == 0.0``."""
    for var in (
        ALL_PROMOTED_ENV_VAR,
        "HALO_FUSED_SHORT_CONV",
        "HALO_FUSED_CIRCULAR_SWA",
        "HALO_FUSED_CIRCULAR_SWA_COMPILED",
        "HALO_THESEUS_CIRCULAR_SWA",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HALO_FUSED_SHORT_CONV", "1")
    monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA", "1")
    monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA_COMPILED", "1")
    monkeypatch.setenv("HALO_THESEUS_CIRCULAR_SWA", "1")

    apply_inkling2_patches()
    install_circular_swa_patches()
    torch._dynamo.reset()

    quiet9 = draft_mode == "draft_varB"
    model = _build_tiny_24l_model(sliding_window=16, seed=313)
    parity_ids = torch.randint(3, 120, (1, 10))
    with torch.inference_mode():
        pristine_logits = model(input_ids=parity_ids, use_cache=False).logits.clone()

    adapter = _build_tiny_adapter(model, quiet9=quiet9)
    with scoped_circular_swa(None):
        assert theseus_circular_swa_enabled() is True
        dec = CompiledTheseusSpecDecoder(
            adapter,
            gamma=4,
            draft_mode=draft_mode,
            cache_type="static",
            max_cache_len=80,
            compile_mode="default",
            compile_backend="eager",
            fullgraph=False,
        )
        base_static = CompiledStaticBaseline3Pass(adapter, max_cache_len=80, compile_mode=None)

        # Warm up both regimes (>= W=16 and < W=16)
        p_long_warm = torch.randint(3, 120, (1, 20))
        p_short_warm = torch.randint(3, 120, (1, 6))
        warm = dec.warmup([p_long_warm, p_short_warm], rounds_per_prompt=2)
        assert warm["dynamo_delta"]["graph_breaks_total"] == 0, f"Warmup graph breaks: {warm}"
        assert dec._t_cache is not None and is_circular_cache(dec._t_cache) is True
        assert dec._d_cache is not None and is_circular_cache(dec._d_cache) is True

        for plen in (6, 13, 22, 35):
            torch.manual_seed(900 + plen)
            prompt = torch.randint(3, 120, (1, plen))
            ref = base_static.generate(prompt, max_new_tokens=24, temperature=0.0, eos_token_id=2)
            spec = dec.generate(prompt, max_new_tokens=24, temperature=0.0, eos_token_id=2)

            assert is_circular_cache(dec._t_cache) is True
            assert is_circular_cache(dec._d_cache) is True
            assert spec.result.tokens == ref.result.tokens, (
                f"Greedy mismatch! draft_mode={draft_mode} plen={plen}\n"
                f"spec={spec.result.tokens}\nref ={ref.result.tokens}"
            )
            assert spec.dynamo_delta["graph_breaks_total"] == 0, f"Graph break plen={plen}: {spec.dynamo_delta}"
            assert spec.dynamo_delta["recompiles_total"] == 0, f"Recompile plen={plen}: {spec.dynamo_delta}"
            if plen in (22, 35):
                assert spec.dynamo_delta["frames_total"] == 0, f"New frames plen={plen}: {spec.dynamo_delta}"

        mb = dec.micro_benchmark(torch.randint(3, 120, (1, 22)), n_draft_steps=8, n_verify_steps=4)
        assert mb["dynamo_delta_draft"]["recompiles_total"] == 0
        assert mb["dynamo_delta_verify"]["recompiles_total"] == 0
        assert mb["dynamo_delta_draft"]["frames_total"] == 0
        assert mb["dynamo_delta_verify"]["frames_total"] == 0

    assert adapter.mode == "target"
    with torch.inference_mode():
        after_logits = model(input_ids=parity_ids, use_cache=False).logits
        target_attach_max_abs = float((after_logits - pristine_logits).abs().max().item())
        assert target_attach_max_abs == 0.0, f"target_attach_max_abs={target_attach_max_abs}"
    adapter.detach_lora_from_model()


def test_patched_inductor_theseus_circular_swa_zero_recompiles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real TorchInductor smoke test with active CircularSWA + ShortConv unroll + 0 steady recompiles."""
    monkeypatch.setenv("HALO_FUSED_SHORT_CONV", "1")
    monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA", "1")
    monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA_COMPILED", "1")
    monkeypatch.setenv("HALO_THESEUS_CIRCULAR_SWA", "1")

    apply_inkling2_patches()
    install_circular_swa_patches()
    torch._dynamo.reset()
    torch.manual_seed(777)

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

    with scoped_circular_swa(None):
        dec = CompiledTheseusSpecDecoder(
            adapter,
            gamma=4,
            draft_mode="draft_varA",
            cache_type="static",
            max_cache_len=64,
            compile_mode="default",
            compile_backend="inductor",
            fullgraph=False,
        )
        base = CompiledStaticBaseline3Pass(adapter, max_cache_len=64, compile_mode=None)

        warm = dec.warmup([torch.randint(3, 60, (1, 14)), torch.randint(3, 60, (1, 5))], rounds_per_prompt=2)
        assert warm["dynamo_delta"]["graph_breaks_total"] == 0
        assert dec._t_cache is not None and is_circular_cache(dec._t_cache) is True
        assert dec._d_cache is not None and is_circular_cache(dec._d_cache) is True

        for plen in (6, 10, 16, 22):
            p = torch.randint(3, 60, (1, plen))
            ref = base.generate(p, max_new_tokens=16, temperature=0.0, eos_token_id=2)
            spec = dec.generate(p, max_new_tokens=16, temperature=0.0, eos_token_id=2)
            assert spec.result.tokens == ref.result.tokens, f"Inductor CircularSWA mismatch on plen={plen}"
            assert spec.dynamo_delta["recompiles_total"] == 0, f"Recompiled on plen={plen}: {spec.dynamo_delta}"
            assert spec.dynamo_delta["graph_breaks_total"] == 0, f"Graph break on plen={plen}: {spec.dynamo_delta}"
            assert spec.dynamo_delta["frames_total"] == 0, f"New frames on plen={plen}: {spec.dynamo_delta}"


def test_theseus_circular_swa_opt_out_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``HALO_THESEUS_CIRCULAR_SWA=0`` cleanly falls back to stock linear SWA with exact greedy parity."""
    apply_inkling2_patches()
    install_circular_swa_patches()
    monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA", "1")
    monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA_COMPILED", "1")
    monkeypatch.setenv("HALO_THESEUS_CIRCULAR_SWA", "0")

    model = _build_tiny_24l_model(sliding_window=16, seed=515)
    adapter = _build_tiny_adapter(model, quiet9=True)

    with scoped_circular_swa(None):
        assert theseus_circular_swa_enabled() is False
        dec = CompiledTheseusSpecDecoder(
            adapter,
            gamma=4,
            draft_mode="draft_varB",
            cache_type="static",
            max_cache_len=64,
            compile_mode=None,
        )
        base = CompiledStaticBaseline3Pass(adapter, max_cache_len=64, compile_mode=None)
        prompt = torch.randint(3, 120, (1, 22))
        ref = base.generate(prompt, max_new_tokens=18, temperature=0.0, eos_token_id=2)
        spec = dec.generate(prompt, max_new_tokens=18, temperature=0.0, eos_token_id=2)

        assert dec._t_cache is not None and is_circular_cache(dec._t_cache) is False
        assert dec._d_cache is not None and is_circular_cache(dec._d_cache) is False
        assert spec.result.tokens == ref.result.tokens

    adapter.detach_lora_from_model()


def test_theseus_circular_swa_arch_aware_blackwell_vs_hopper_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset ``HALO_THESEUS_CIRCULAR_SWA`` auto-enables on Blackwell (``major >= 10``) and stays off on Hopper/older."""
    for var in (
        ALL_PROMOTED_ENV_VAR,
        "HALO_FUSED_CIRCULAR_SWA",
        "HALO_FUSED_CIRCULAR_SWA_COMPILED",
        "HALO_THESEUS_CIRCULAR_SWA",
    ):
        monkeypatch.delenv(var, raising=False)

    with scoped_circular_swa(None):
        # CUDA unavailable -> safe False.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert theseus_circular_swa_enabled() is False
        assert theseus_circular_swa_enabled(device=torch.device("cpu")) is False

        # Hopper (9, 0) & Ampere (8, 0) with unset env -> False (zero Hopper +7 ms verify regression).
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        for cap in ((8, 0), (9, 0)):
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None, c=cap: c)
            assert theseus_circular_swa_enabled() is False
            assert theseus_circular_swa_enabled(device=torch.device("cuda", 0)) is False
            assert theseus_circular_swa_enabled(device="cuda:0") is False
            assert theseus_circular_swa_enabled(device=0) is False

        # Blackwell (10, 0) and (12, 0) with unset or blank env -> True on CUDA devices, False on CPU.
        for cap in ((10, 0), (12, 0)):
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None, c=cap: c)
            monkeypatch.delenv("HALO_THESEUS_CIRCULAR_SWA", raising=False)
            assert theseus_circular_swa_enabled() is True
            assert theseus_circular_swa_enabled(device=torch.device("cuda", 0)) is True
            assert theseus_circular_swa_enabled(device="cuda:0") is True
            assert theseus_circular_swa_enabled(device=0) is True
            assert theseus_circular_swa_enabled(device=torch.device("cpu")) is False

            monkeypatch.setenv("HALO_THESEUS_CIRCULAR_SWA", "")
            assert theseus_circular_swa_enabled() is True
            assert theseus_circular_swa_enabled(device=torch.device("cuda", 0)) is True

        # Explicit override =0 on Blackwell (12, 0) -> False.
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
        monkeypatch.setenv("HALO_THESEUS_CIRCULAR_SWA", "0")
        assert theseus_circular_swa_enabled() is False
        assert theseus_circular_swa_enabled(device=torch.device("cuda", 0)) is False

        # Explicit override =1 on Hopper (9, 0) and CPU -> True.
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (9, 0))
        monkeypatch.setenv("HALO_THESEUS_CIRCULAR_SWA", "1")
        assert theseus_circular_swa_enabled() is True
        assert theseus_circular_swa_enabled(device=torch.device("cuda", 0)) is True
        assert theseus_circular_swa_enabled(device=torch.device("cpu")) is True

        # HALO_FUSED_ALL_PROMOTED=1 on Hopper (9, 0) with unset HALO_THESEUS_CIRCULAR_SWA stays False.
        monkeypatch.delenv("HALO_THESEUS_CIRCULAR_SWA", raising=False)
        monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "1")
        assert theseus_circular_swa_enabled() is False
        assert theseus_circular_swa_enabled(device=torch.device("cuda", 0)) is False

        # Disabling upstream CircularSWA compiled flag overrides Blackwell (12, 0) auto-default and explicit =1.
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
        monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
        for disable_var in ("HALO_FUSED_CIRCULAR_SWA_COMPILED", "HALO_FUSED_CIRCULAR_SWA", ALL_PROMOTED_ENV_VAR):
            monkeypatch.delenv("HALO_THESEUS_CIRCULAR_SWA", raising=False)
            monkeypatch.setenv(disable_var, "0")
            assert theseus_circular_swa_enabled() is False
            assert theseus_circular_swa_enabled(device=torch.device("cuda", 0)) is False
            monkeypatch.setenv("HALO_THESEUS_CIRCULAR_SWA", "1")
            assert theseus_circular_swa_enabled() is False
            monkeypatch.delenv(disable_var, raising=False)


def test_compiled_theseus_decoder_arch_aware_auto_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``CompiledTheseusSpecDecoder`` auto-enables CircularSWA on mocked Blackwell and stays linear on Hopper."""
    apply_inkling2_patches()
    install_circular_swa_patches()
    for var in (
        ALL_PROMOTED_ENV_VAR,
        "HALO_FUSED_CIRCULAR_SWA",
        "HALO_FUSED_CIRCULAR_SWA_COMPILED",
        "HALO_THESEUS_CIRCULAR_SWA",
    ):
        monkeypatch.delenv(var, raising=False)

    model = _build_tiny_24l_model(sliding_window=16, seed=617)
    adapter = _build_tiny_adapter(model, quiet9=True)
    prompt = torch.randint(3, 120, (1, 22))
    base = CompiledStaticBaseline3Pass(adapter, max_cache_len=64, compile_mode=None)

    with scoped_circular_swa(None):
        ref = base.generate(prompt, max_new_tokens=14, temperature=0.0, eos_token_id=2)

        # Mocked Hopper (major=9) with unset env -> stock linear StaticCache, exact greedy parity.
        hopper_devices: list[object] = []

        def _mock_hopper_major(device=None) -> int:
            hopper_devices.append(device)
            return 9

        monkeypatch.setattr(theseus_static_mod, "_cuda_device_major", _mock_hopper_major)
        dec_hopper = CompiledTheseusSpecDecoder(
            adapter,
            gamma=4,
            draft_mode="draft_varB",
            cache_type="static",
            max_cache_len=64,
            compile_mode=None,
        )
        spec_hopper = dec_hopper.generate(prompt, max_new_tokens=14, temperature=0.0, eos_token_id=2)
        assert hopper_devices and all(isinstance(d, torch.device) for d in hopper_devices)
        assert dec_hopper._t_cache is not None and is_circular_cache(dec_hopper._t_cache) is False
        assert dec_hopper._d_cache is not None and is_circular_cache(dec_hopper._d_cache) is False
        assert spec_hopper.result.tokens == ref.result.tokens

        # Mocked Blackwell (major=12) with unset env -> CircularSWA ring StaticCache active, exact greedy parity.
        blackwell_devices: list[object] = []

        def _mock_blackwell_major(device=None) -> int:
            blackwell_devices.append(device)
            return 12

        monkeypatch.setattr(theseus_static_mod, "_cuda_device_major", _mock_blackwell_major)
        dec_blackwell = CompiledTheseusSpecDecoder(
            adapter,
            gamma=4,
            draft_mode="draft_varB",
            cache_type="static",
            max_cache_len=64,
            compile_mode=None,
        )
        spec_blackwell = dec_blackwell.generate(prompt, max_new_tokens=14, temperature=0.0, eos_token_id=2)
        assert blackwell_devices and all(isinstance(d, torch.device) for d in blackwell_devices)
        assert dec_blackwell._t_cache is not None and is_circular_cache(dec_blackwell._t_cache) is True
        assert dec_blackwell._d_cache is not None and is_circular_cache(dec_blackwell._d_cache) is True
        assert spec_blackwell.result.tokens == ref.result.tokens

    adapter.detach_lora_from_model()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
