#!/usr/bin/env python
"""CPU regression tests for Inkling-2-Mini autograd cache safety, torch.compile decode, Triton fp32 invariants,
and resilient Colab preflight reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.nn.attention.flex_attention import flex_attention
from transformers import CompileConfig, Inkling2LoopForCausalLM, Inkling2LoopTextConfig, LogitsProcessorList

from halo.kernels.block_attn_residual import (
    _block_attn_res_bwd_fused_kernel,
    _block_attn_res_fwd_reg_kernel,
    fused_block_attention_residual,
)
from halo.kernels.fused_glu import SoftcappedSwiGLUCombine
from halo.kernels.message_gate import fused_dual_rmsnorm_cat, fused_tanh_gate_mix
from halo.models.attention import inkling2_relative_flex as relative_flex_kernel
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families.inkling2 import (
    _CONCAT_GATE_CACHE_ATTR,
    _can_use_triton_short_conv,
    _concat_gate_weights,
    _document_seq_idx,
    apply_inkling2_patches,
    crossing_taps,
)
from scripts.environments.inference.local_hf_generator import ThinkCapTransitionProcessor
from scripts.environments.preparation import colab_kernelforge_preflight as preflight

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
CT_ID = 91
END_MSG_ID = 92
MSG_MODEL_ID = 93
TRANSITION_IDS = [END_MSG_ID, MSG_MODEL_ID, CT_ID]


def _make_tiny_inkling2_loop(*, seed: int = 7) -> Inkling2LoopForCausalLM:
    default_cfg = Inkling2LoopTextConfig()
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
        num_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=1,
        loop_layer_index_start=1,
        loop_layer_index_end=3,
        loop_num_passes=2,
        loop_gate_rank=16,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        layer_types=default_cfg.layer_types[:4],
    )
    torch.manual_seed(seed)
    return Inkling2LoopForCausalLM(cfg)


def test_inference_mode_does_not_poison_concat_gate_cache_or_training_backward() -> None:
    """Bug 1 regression: inference_mode() rollout forward must never poison training autograd backward."""
    apply_inkling2_patches()
    base_model = _make_tiny_inkling2_loop(seed=11)

    # Target down_proj + attention projections with LoRA while leaving forget_gate_proj / message_gate_proj frozen,
    # matching the exact H200 LoRA configuration where _concat_gate_weights caches [W_fg; W_mg].
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["linear", "down_proj"],
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.eval()

    gates = [m for m in model.modules() if type(m).__name__ == "Inkling2LoopMessageGate"]
    assert gates, "Expected at least one Inkling2LoopMessageGate in Inkling2LoopForCausalLM"

    input_ids = torch.randint(10, 80, (2, 12), dtype=torch.long)
    position_ids = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]], dtype=torch.long)

    # 1. Simulate rollout phase under torch.inference_mode(), populating _halo_concat_gate_cache and position_ids caches.
    with torch.inference_mode():
        _ = model(input_ids=input_ids, use_cache=False)
        for gate in gates:
            packed = _concat_gate_weights(gate, gate.forget_gate_proj, gate.message_gate_proj)
            assert not packed.is_inference(), "Cached concat gate weight must not be an inference tensor"
        taps = crossing_taps(position_ids, 4)
        assert taps and all(not tok.is_inference() for _, tok in taps)
        seq_idx = _document_seq_idx(position_ids)
        assert not seq_idx.is_inference()

    # 2. Switch to train() and exercise BOTH full-model backward AND direct F.linear(_concat_gate_weights) backward.
    model.train()
    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
    out.loss.backward()

    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grad_norms, "Expected gradients on trainable LoRA parameters"
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)
    assert any(g > 0.0 for g in grad_norms), "Expected non-zero LoRA gradients"

    # Directly exercise the exact CUDA line from the live H200 crash: F.linear(gate_in, _concat_gate_weights(...)).
    gate0 = gates[0]
    gate_in = torch.randn(2, 12, gate0.forget_gate_proj.in_features, requires_grad=True)
    gates_2h = F.linear(gate_in, _concat_gate_weights(gate0, gate0.forget_gate_proj, gate0.message_gate_proj))
    gates_2h.sum().backward()
    assert gate_in.grad is not None and torch.isfinite(gate_in.grad).all() and gate_in.grad.abs().sum() > 0

    # 3. Defense-in-depth: even if a stale inference tensor is planted directly in _halo_concat_gate_cache,
    # calling _concat_gate_weights outside inference_mode() must refresh it and allow autograd backward.
    cached_key, _ = getattr(gate0, _CONCAT_GATE_CACHE_ATTR)
    with torch.inference_mode():
        poisoned = torch.cat([gate0.forget_gate_proj.weight, gate0.message_gate_proj.weight], dim=0).detach()
    assert poisoned.is_inference()
    setattr(gate0, _CONCAT_GATE_CACHE_ATTR, (cached_key, poisoned))

    gate_in2 = torch.randn(2, 6, gate0.forget_gate_proj.in_features, requires_grad=True)
    refreshed = _concat_gate_weights(gate0, gate0.forget_gate_proj, gate0.message_gate_proj)
    assert not refreshed.is_inference()
    F.linear(gate_in2, refreshed).sum().backward()
    assert gate_in2.grad is not None and torch.isfinite(gate_in2.grad).all() and gate_in2.grad.abs().sum() > 0


def test_torch_compile_default_decode_parity_and_think_cap_pass() -> None:
    """Bug 2B regression: StaticCache + CompileConfig(mode='default') + ThinkCapTransitionProcessor matches eager."""
    apply_inkling2_patches()
    torch._dynamo.reset()

    model = _make_tiny_inkling2_loop(seed=17).eval()
    prompt_len = 16
    think_cap = 4
    max_new_tokens = 10
    inp = torch.randint(10, 80, (2, prompt_len), dtype=torch.long)
    mask = torch.ones_like(inp)
    mask[0, :3] = 0

    proc_eager = ThinkCapTransitionProcessor(
        prompt_len=prompt_len,
        think_cap=think_cap,
        content_text_id=CT_ID,
        transition_ids=TRANSITION_IDS,
        end_msg_id=END_MSG_ID,
        eos_token_id=EOS_ID,
    )
    proc_compiled = ThinkCapTransitionProcessor(
        prompt_len=prompt_len,
        think_cap=think_cap,
        content_text_id=CT_ID,
        transition_ids=TRANSITION_IDS,
        end_msg_id=END_MSG_ID,
        eos_token_id=EOS_ID,
    )

    compile_cfg = CompileConfig(mode="default", fullgraph=False)
    # Force transformers auto-compile to run on CPU too so TorchInductor actually compiles the decode graph.
    compile_cfg._compile_all_devices = True

    with torch.inference_mode():
        out_eager = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=EOS_ID,
            pad_token_id=PAD_ID,
            logits_processor=LogitsProcessorList([proc_eager]),
        )
        out_compiled = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            cache_implementation="static",
            max_cache_len=64,
            compile_config=compile_cfg,
            eos_token_id=EOS_ID,
            pad_token_id=PAD_ID,
            logits_processor=LogitsProcessorList([proc_compiled]),
        )

    assert hasattr(model, "_compiled_call"), "Expected transformers to actually compile the decode forward"
    assert torch.equal(out_eager, out_compiled), "Compiled StaticCache decode must match eager greedy output exactly"
    assert proc_compiled.steps_called == max_new_tokens
    for r in range(2):
        gen_row = out_compiled[r, prompt_len:].tolist()
        assert CT_ID in gen_row
        if proc_compiled.forced_rows()[r]:
            assert gen_row[think_cap : think_cap + len(TRANSITION_IDS)] == TRANSITION_IDS


def test_inkling2_relative_flex_decode_fullgraph_zero_graph_breaks() -> None:
    """Verify inkling2_relative_flex falls through to pure-ATen eager attention during StaticCache decode with 0 breaks."""
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    torch._dynamo.reset()

    model = _make_tiny_inkling2_loop(seed=23).eval()
    inp = torch.randint(10, 80, (2, 16), dtype=torch.long)
    mask = torch.ones_like(inp)

    with torch.inference_mode():
        out_eager = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=5,
            do_sample=False,
            use_cache=True,
            eos_token_id=EOS_ID,
            pad_token_id=PAD_ID,
        )

    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    for m in model.modules():
        if hasattr(m, "config") and hasattr(m.config, "_attn_implementation"):
            m.config._attn_implementation = INKLING2_RELATIVE_FLEX

    compile_cfg = CompileConfig(backend="eager", fullgraph=True)
    compile_cfg._compile_all_devices = True

    # Rectangular StaticCache prefill (1 < Q <= KV) dispatches to inkling2_relative_flex, whose
    # AuxRequest(lse=True) is rejected by Inductor on CPU; route _compiled_flex through aot_eager off CUDA.
    cpu_flex = torch.compile(flex_attention, dynamic=True, backend="aot_eager")
    with mock.patch.object(relative_flex_kernel, "_compiled_flex", cpu_flex), torch.inference_mode():
        out_flex_compiled = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=5,
            do_sample=False,
            use_cache=True,
            cache_implementation="static",
            max_cache_len=64,
            compile_config=compile_cfg,
            eos_token_id=EOS_ID,
            pad_token_id=PAD_ID,
        )

    assert hasattr(model, "_compiled_call")
    assert torch.equal(out_eager, out_flex_compiled)


def test_block_attn_res_triton_kernels_compile_with_fp64_scalars() -> None:
    """Bug 2A regression: _block_attn_res_{fwd_reg,bwd_fused}_kernel must stay fp32 even with fp64 scalar args."""
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    target = GPUTarget("cuda", 90, 32)
    sig_fwd = {
        "b_ptr": "*bf16",
        "p_ptr": "*bf16",
        "nw_ptr": "*bf16",
        "q_ptr": "*bf16",
        "out_ptr": "*fp32",
        "w_ptr": "*fp32",
        "rstd_ptr": "*fp32",
        "n_tokens": "i32",
        "K_blocks": "i32",
        "H": "i32",
        "stride_bn": "i32",
        "stride_bk": "i32",
        "stride_pn": "i32",
        "stride_on": "i32",
        "stride_oq": "i32",
        "stride_qq": "i32",
        "eps": "fp64",
        "inv_sqrt_h": "fp64",
    }
    sig_bwd = {
        "b_ptr": "*bf16",
        "p_ptr": "*bf16",
        "nw_ptr": "*bf16",
        "q_ptr": "*bf16",
        "w_ptr": "*fp32",
        "rstd_ptr": "*fp32",
        "dout_ptr": "*fp32",
        "db_ptr": "*bf16",
        "dp_ptr": "*bf16",
        "dnw_ptr": "*fp32",
        "dq_ptr": "*fp32",
        "n_tokens": "i32",
        "K_blocks": "i32",
        "H": "i32",
        "stride_bn": "i32",
        "stride_bk": "i32",
        "stride_pn": "i32",
        "stride_on": "i32",
        "stride_oq": "i32",
        "stride_qq": "i32",
        "stride_dbn": "i32",
        "stride_dbk": "i32",
        "stride_dpn": "i32",
        "inv_sqrt_h": "fp64",
    }

    for has_weight in (False, True):
        fwd_consts = {
            "Q_NUM": 4,
            "K_PAD": 4,
            "Q_PAD": 4,
            "HAS_WEIGHT": has_weight,
            "SAVE_FOR_BWD": True,
            "BLOCK_H": 512,
        }
        triton.compile(
            ASTSource(fn=_block_attn_res_fwd_reg_kernel, signature=sig_fwd, constexprs=fwd_consts),
            target=target,
        )
        bwd_consts = {
            "Q_NUM": 4,
            "K_PAD": 4,
            "Q_PAD": 4,
            "HAS_WEIGHT": has_weight,
            "NEEDS_DB": True,
            "NEEDS_DP": True,
            "NEEDS_DNW": has_weight,
            "NEEDS_DQ": True,
            "BLOCK_H": 512,
        }
        triton.compile(
            ASTSource(fn=_block_attn_res_bwd_fused_kernel, signature=sig_bwd, constexprs=bwd_consts),
            target=target,
        )


def test_is_compiling_dispatches_to_pure_aten_reference_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify kernel wrappers bypass custom Triton autograd functions when torch.compiler.is_compiling() is True."""
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    b = torch.randn(2, 3, 16)
    p = torch.randn(2, 16)
    q = torch.randn(4, 16)
    out_bar = fused_block_attention_residual(b, p, q)
    assert out_bar.shape == (2, 4, 16)

    h = torch.randn(2, 16)
    m = torch.randn(2, 16)
    cat_out = fused_dual_rmsnorm_cat(h, m)
    assert cat_out.shape == (2, 32)
    mix_out = fused_tanh_gate_mix(h, m, gates_2h=torch.randn(2, 32))
    assert mix_out.shape == (2, 16)

    glu = SoftcappedSwiGLUCombine(10.0, 10.0)
    assert glu(h, m).shape == (2, 16)
    assert glu.packed(torch.cat([h, m], dim=-1)).shape == (2, 16)

    class _DummyConv:
        conv_kernel_size = 4

    assert _can_use_triton_short_conv(_DummyConv(), h, cache=None) is False


def test_colab_preflight_writes_json_even_when_compiled_variant_crashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug 2C regression: preflight.json is still written with eager metrics and compiled error on compile crash."""
    json_out = tmp_path / "preflight.json"

    orig_build = preflight._build_synthetic_inkling_model

    def _build_crashing_compile_model(device: str) -> tuple[Any, dict[str, int]]:
        model, specials = orig_build(device)
        orig_generate = model.generate

        def _generate_wrapper(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("compile_config") is not None:
                raise RuntimeError("simulated InductorError during compiled decode")
            return orig_generate(*args, **kwargs)

        model.generate = _generate_wrapper  # type: ignore[method-assign]
        return model, specials

    monkeypatch.setattr(preflight, "_build_synthetic_inkling_model", _build_crashing_compile_model)

    rc = preflight.main(
        [
            "--cpu_check",
            "--bench_decode",
            "--synthetic_model",
            "--bench_prompts",
            "2",
            "--bench_max_new_tokens",
            "12",
            "--bench_think_cap",
            "4",
            "--json_out",
            str(json_out),
        ]
    )
    assert rc == 1, "Preflight should exit non-zero when compiled decode fails"
    assert json_out.is_file(), "preflight.json must still be written when compiled variant raises"

    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["preflight"]["ok"] is True
    bench = data["bench_decode"]
    assert bench["ok"] is False
    assert bench["eager"]["ok"] is True
    assert bench["eager"]["think_cap_pass"] is True
    assert bench["eager"]["ms_per_step"] > 0
    assert bench["eager"]["tok_s"] > 0
    assert bench["compiled"]["ok"] is False
    assert "simulated InductorError" in bench["compiled"]["error"]
    assert bench["compiled_error"] == bench["compiled"]["error"]
    assert bench["decode_speedup_x"] is None

    stdout = capsys.readouterr().out
    assert "FAILED: RuntimeError: simulated InductorError" in stdout
    assert "StaticCache+compile speedup: N/A" in stdout


def test_colab_preflight_synthetic_decode_records_warmup_and_speedup(tmp_path: Path) -> None:
    """Verify --bench_decode --synthetic_model separates compile_warmup_s from steady-state ms/step."""
    json_out = tmp_path / "preflight_ok.json"
    rc = preflight.main(
        [
            "--cpu_check",
            "--bench_decode",
            "--synthetic_model",
            "--bench_prompts",
            "2",
            "--bench_max_new_tokens",
            "12",
            "--bench_think_cap",
            "4",
            "--json_out",
            str(json_out),
        ]
    )
    assert rc == 0
    data = json.loads(json_out.read_text(encoding="utf-8"))
    bench = data["bench_decode"]
    assert bench["ok"] is True
    assert bench["compiled_error"] is None
    assert bench["eager"]["compile_warmup_s"] == 0.0
    assert bench["compiled"]["compile_warmup_s"] > 0.0
    assert bench["compile_warmup_s"] == bench["compiled"]["compile_warmup_s"]
    assert bench["decode_speedup_x"] is not None and bench["decode_speedup_x"] > 0


def test_torch_compile_prompt_len_37_pointwise_cat_sympy_regression() -> None:
    """Stage 2A regression: StaticCache + CompileConfig(mode='default') with prompt_len=37, hybrid_sliding+hybrid,
    max_cache_len > sliding_window_size, and CUDA pointwise_cat lowering must never hit SymPy '37 - ((0))' crash."""
    apply_inkling2_patches()
    torch._dynamo.reset()

    cfg = Inkling2LoopTextConfig(
        vocab_size=256,
        unpadded_vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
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
        loop_layer_index_end=2,
        loop_num_passes=2,
        loop_gate_rank=16,
        sliding_window_size=40,
        rel_extent=40,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        layer_types=["hybrid_sliding", "hybrid"],
    )
    torch.manual_seed(37)
    model = Inkling2LoopForCausalLM(cfg).eval()
    prompt_len = 37
    max_new_tokens = 8  # crosses sliding_window_size=40 mid-decode (37 -> 45)
    inp = torch.randint(10, 80, (2, prompt_len), dtype=torch.long)
    mask = torch.ones_like(inp)
    mask[0, :3] = 0

    with torch.inference_mode():
        out_eager = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=EOS_ID,
            pad_token_id=PAD_ID,
        )

    compile_cfg = CompileConfig(mode="default", fullgraph=False)
    compile_cfg._compile_all_devices = True
    # Force Inductor's pointwise_cat lowering on CPU to exercise the exact CUDA Identity() SymPy path.
    with torch.inference_mode(), torch._inductor.config.patch(force_pointwise_cat=True):
        out_compiled = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            cache_implementation="static",
            max_cache_len=128,
            compile_config=compile_cfg,
            eos_token_id=EOS_ID,
            pad_token_id=PAD_ID,
        )

    assert hasattr(model, "_compiled_call"), "Expected TorchInductor to compile the decode graph"
    assert torch.equal(out_eager, out_compiled), "Compiled StaticCache output must match eager bit-for-bit"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
