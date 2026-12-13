"""CPU unit tests for UnloadedFastWeightSwitcher, ZeroCopyPrefixStaticCache, fused_profile, and sparse expert KL."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import DynamicCache, GPT2Config, GPT2LMHeadModel, StaticCache

from halo.environments.tasks.kernelforge.r3_sspo_switcher import (
    UnloadedFastWeightSwitcher,
    refresh_concat_gate_caches_inplace,
)
from halo.kernels.cohere2_topk_sigmoid_router import fused_cohere2_topk_sigmoid_router_enabled
from halo.kernels.ep_group_limited_topk import fused_ep_group_limited_topk_enabled
from halo.kernels.ep_softmax_topk_router import fused_ep_softmax_topk_router_enabled
from halo.kernels.fused_profile import (
    ALL_PROMOTED_ENV_VAR,
    DEFAULT_ON_FUSED_KERNEL_FLAGS,
    FUSED_KERNEL_SPECS,
    OPT_IN_FUSED_KERNEL_FLAGS,
    PROMOTED_FUSED_KERNEL_FLAGS,
    all_promoted_fused_kernels_enabled,
    apply_all_promoted_fused_profile,
    fused_profile_status,
    get_fused_kernel_spec,
    scoped_all_promoted_fused_profile,
)
from halo.kernels.grpo_score_centering import fused_grpo_score_centering_enabled
from halo.kernels.inkling2_gated_out_proj import fused_gated_out_proj_enabled
from halo.kernels.inkling2_l2clip_norms import fused_l2clip_norms_enabled
from halo.kernels.lowp.block_fp8_triton import fused_block_fp8_quant_enabled
from halo.kernels.muse_spark_residual_gate import fused_muse_spark_residual_gate_enabled
from halo.kernels.nemotron_h_gated_rmsnorm import fused_nemotron_h_gated_rmsnorm_enabled
from halo.kernels.qsa_block_scores_select import fused_qsa_block_scores_enabled
from halo.kernels.qwen4_ple_gate_norm import fused_qwen4_ple_gate_norm_enabled
from halo.kernels.selective_logprobs import fused_selective_logprobs_enabled
from halo.kernels.zaya_cca_conv import fused_zaya_cca_conv_enabled
from halo.models.inkling2_prefix_cache import (
    ZeroCopyPrefixStaticCache,
    get_static_cache_full_capacity,
    load_prefix_cache_artifact,
    serialize_prefix_cache,
)
from scripts.environments.inference.fast_inkling2_decode import UnclosedFenceEOSMaskProcessor
from scripts.environments.inference.serve_inkling2_openai import (
    INKLING2_EOS_TOKEN_IDS,
    InProcessInkling2ToolBackend,
    SessionPrefixCache,
    _parse_args,
)
from scripts.environments.preparation.train_sparse_expert_lora import (
    build_arg_parser as build_sparse_lora_arg_parser,
)
from scripts.environments.preparation.train_sparse_expert_lora import (
    compute_target_logprobs,
    compute_target_logprobs_and_entropy,
    compute_vocab_kl_divergence,
)

# ---------------------------------------------------------------------------
# Helpers for UnloadedFastWeightSwitcher tests
# ---------------------------------------------------------------------------


class _FakeMessageGate(nn.Module):
    """Minimal Inkling2LoopMessageGate replica carrying ``_halo_concat_gate_cache``."""

    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.forget_gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.message_gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, hidden, bias=False)

    def populate_concat_cache(self) -> torch.Tensor:
        fw, mw = self.forget_gate_proj.weight, self.message_gate_proj.weight
        packed = torch.cat([fw.detach(), mw.detach()], dim=0).contiguous()
        key = (fw._version, mw._version, fw.data_ptr(), mw.data_ptr(), fw.dtype, fw.device)
        self._halo_concat_gate_cache = (key, packed)
        return packed


class _FakeUnloadedBackbone(nn.Module):
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.self_attn_q_proj = nn.Linear(hidden, hidden, bias=False).to(torch.bfloat16)
        self.loop_message_gate = _FakeMessageGate(hidden)
        self.conv1d = nn.Conv1d(hidden, hidden, kernel_size=4, groups=hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.self_attn_q_proj(x.to(torch.bfloat16)).float()
        fg = self.loop_message_gate.forget_gate_proj(y)
        mg = self.loop_message_gate.message_gate_proj(y)
        return self.loop_message_gate.down_proj(fg + mg)


class _FakePeftLoraLinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = 2, alpha: float = 4.0) -> None:
        super().__init__()
        self.base_layer = base_layer
        out_dim, in_dim = base_layer.weight.shape
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_dim, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, out_dim, bias=False)})
        with torch.no_grad():
            self.lora_A["default"].weight.normal_(std=0.1)
            self.lora_B["default"].weight.normal_(std=0.1)
        self.scaling = {"default": alpha / float(r)}
        self.active_adapters = ["default"]
        self.merged_adapters: list[str] = []
        self.merged = False
        self.fan_in_fan_out = False

    def get_base_layer(self) -> nn.Linear:
        return self.base_layer


class _FakePeftWrapperModel(nn.Module):
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.base_model = nn.Module()
        self.base_model.self_attn_q_proj = _FakePeftLoraLinear(
            nn.Linear(hidden, hidden, bias=False).to(torch.bfloat16)
        )
        msg_gate = nn.Module()
        msg_gate.forget_gate_proj = _FakePeftLoraLinear(nn.Linear(hidden, hidden, bias=False))
        msg_gate.message_gate_proj = _FakePeftLoraLinear(nn.Linear(hidden, hidden, bias=False))
        msg_gate.down_proj = _FakePeftLoraLinear(nn.Linear(hidden, hidden, bias=False).to(torch.bfloat16))
        self.base_model.loop_message_gate = msg_gate

    def unload(self) -> nn.Module:
        unloaded = nn.Module()
        unloaded.self_attn_q_proj = self.base_model.self_attn_q_proj.get_base_layer()
        msg_gate = _FakeMessageGate.__new__(_FakeMessageGate)
        nn.Module.__init__(msg_gate)
        msg_gate.forget_gate_proj = self.base_model.loop_message_gate.forget_gate_proj.get_base_layer()
        msg_gate.message_gate_proj = self.base_model.loop_message_gate.message_gate_proj.get_base_layer()
        msg_gate.down_proj = self.base_model.loop_message_gate.down_proj.get_base_layer()
        unloaded.loop_message_gate = msg_gate
        return unloaded


# ---------------------------------------------------------------------------
# 1. UnloadedFastWeightSwitcher tests
# ---------------------------------------------------------------------------


def test_unloaded_fast_weight_switcher_exact_roundtrip_and_gate_cache_refresh() -> None:
    torch.manual_seed(123)
    model = _FakeUnloadedBackbone(hidden=8)
    packed_buf = model.loop_message_gate.populate_concat_cache()
    orig_packed_ptr = int(packed_buf.data_ptr())

    # Snapshot exact Policy A (initial) weights in raw uint8 bits.
    policy_a_bits = {name: p.detach().clone().view(torch.uint8) for name, p in model.named_parameters()}
    orig_ptrs = {name: int(p.data_ptr()) for name, p in model.named_parameters()}

    # Build distinct Policy B (e.g., Wave-5.1b) and Policy C (e.g., arm2_sigreg_soup) states.
    policy_b_state = {
        "self_attn_q_proj.weight": (torch.randn_like(model.self_attn_q_proj.weight.float()) * 0.2).to(torch.bfloat16),
        "loop_message_gate.forget_gate_proj.weight": torch.randn_like(model.loop_message_gate.forget_gate_proj.weight),
        "loop_message_gate.message_gate_proj.weight": torch.randn_like(
            model.loop_message_gate.message_gate_proj.weight
        ),
    }
    policy_c_state = {
        "self_attn_q_proj.weight": (torch.randn_like(model.self_attn_q_proj.weight.float()) * 0.3).to(torch.bfloat16),
        "loop_message_gate.forget_gate_proj.weight": torch.randn_like(model.loop_message_gate.forget_gate_proj.weight),
        "loop_message_gate.message_gate_proj.weight": torch.randn_like(
            model.loop_message_gate.message_gate_proj.weight
        ),
    }

    switcher = UnloadedFastWeightSwitcher.from_model(
        model,
        initial_policy="policy_a",
        snap_device="cpu",
        pin_memory=True,
        verify_bit_exact=True,
    )
    reg_b = switcher.register_policy("policy_b", policy_b_state)
    reg_c = switcher.register_policy("policy_c", policy_c_state)
    assert reg_b["matched_params"] == 3
    assert reg_c["matched_params"] == 3
    assert switcher.gpu_snapshot_nbytes == 0
    assert set(switcher.policy_names) == {"policy_a", "policy_b", "policy_c"}

    # Policy A -> Policy B -> Policy C -> Policy A round-trip!
    rec_b = switcher.switch_to("policy_b")
    assert rec_b["noop"] is False
    assert rec_b["pointers_invariant"] is True
    assert rec_b["bit_exact_verified"] is True
    assert rec_b["gate_caches_refreshed"] == 1
    assert torch.equal(
        model.self_attn_q_proj.weight.view(torch.uint8), policy_b_state["self_attn_q_proj.weight"].view(torch.uint8)
    )

    # Gate cache updated IN-PLACE at exact same data_ptr!
    key_b, packed_b = model.loop_message_gate._halo_concat_gate_cache
    assert int(packed_b.data_ptr()) == orig_packed_ptr
    expected_packed_b = torch.cat(
        [
            policy_b_state["loop_message_gate.forget_gate_proj.weight"],
            policy_b_state["loop_message_gate.message_gate_proj.weight"],
        ],
        dim=0,
    )
    assert torch.equal(packed_b, expected_packed_b)
    assert key_b[0] == model.loop_message_gate.forget_gate_proj.weight._version

    rec_c = switcher.switch_to("policy_c")
    assert rec_c["pointers_invariant"] is True
    assert rec_c["bit_exact_verified"] is True
    assert rec_c["gate_caches_refreshed"] == 1

    rec_a = switcher.switch_to("policy_a")
    assert rec_a["pointers_invariant"] is True
    assert rec_a["bit_exact_verified"] is True
    assert rec_a["gate_caches_refreshed"] == 1

    # Verify EXACT bitwise equality back to Policy A AND zero data_ptr changes across every param!
    for name, p in model.named_parameters():
        assert int(p.data_ptr()) == orig_ptrs[name]
        assert torch.equal(p.detach().view(torch.uint8), policy_a_bits[name])

    _, packed_a = model.loop_message_gate._halo_concat_gate_cache
    assert int(packed_a.data_ptr()) == orig_packed_ptr
    expected_packed_a = torch.cat(
        [
            model.loop_message_gate.forget_gate_proj.weight,
            model.loop_message_gate.message_gate_proj.weight,
        ],
        dim=0,
    )
    assert torch.equal(packed_a, expected_packed_a)
    summary = switcher.summary()
    assert summary["n_switches"] == 3
    assert summary["all_pointers_invariant"] is True
    assert summary["all_bit_exact_verified"] is True


def test_unloaded_fast_weight_switcher_peft_unload_m8fast_and_faircast_sr() -> None:
    torch.manual_seed(77)
    peft_model = _FakePeftWrapperModel(hidden=8)
    w_base_q_bits = peft_model.base_model.self_attn_q_proj.get_base_layer().weight.detach().clone().view(torch.uint8)

    switcher = UnloadedFastWeightSwitcher(
        peft_model,
        sr_seed=42,
        merge_mode="m8_fast",
        initial_mode="m8_fast",
        snap_device="cpu",
        verify_bit_exact=True,
    )
    unloaded = switcher.model
    assert switcher.n_adapted_modules == 4
    assert switcher.gpu_snapshot_nbytes == 0
    # M8-Fast upcasts message_gate.down_proj to FP32 while keeping self_attn in BF16!
    assert unloaded.loop_message_gate.down_proj.weight.dtype == torch.float32
    assert unloaded.self_attn_q_proj.weight.dtype == torch.bfloat16
    assert switcher.build_stats["upcast_down_proj_fp32"] == 1
    assert switcher.build_stats["sr_bf16_modules"] == 1

    # Populate gate cache on unloaded model and toggle base <-> m8_fast 4 times!
    packed = unloaded.loop_message_gate.populate_concat_cache()
    packed_ptr = int(packed.data_ptr())
    m8_q_bits = unloaded.self_attn_q_proj.weight.detach().clone().view(torch.uint8)
    assert not torch.equal(m8_q_bits, w_base_q_bits)

    for _ in range(4):
        r_base = switcher.switch_to_base()
        assert r_base["pointers_invariant"] is True
        assert r_base["bit_exact_verified"] is True
        assert r_base["gate_caches_refreshed"] == 1
        assert torch.equal(unloaded.self_attn_q_proj.weight.view(torch.uint8), w_base_q_bits)
        assert int(unloaded.loop_message_gate._halo_concat_gate_cache[1].data_ptr()) == packed_ptr

        r_m8 = switcher.switch_to_m8fast()
        assert r_m8["pointers_invariant"] is True
        assert r_m8["bit_exact_verified"] is True
        assert r_m8["gate_caches_refreshed"] == 1
        assert torch.equal(unloaded.self_attn_q_proj.weight.view(torch.uint8), m8_q_bits)
        assert int(unloaded.loop_message_gate._halo_concat_gate_cache[1].data_ptr()) == packed_ptr


def test_serve_backend_switches_merged_checkpoints_via_unloaded_fast_weight_switcher(tmp_path: Path) -> None:
    torch.manual_seed(9)
    model = _FakeUnloadedBackbone(hidden=8)
    w_base_bits = model.self_attn_q_proj.weight.detach().clone().view(torch.uint8)
    w_base_ptr = int(model.self_attn_q_proj.weight.data_ptr())

    # Save a merged BF16 checkpoint on disk (e.g., Wave-5.1b) and a LoRA adapter dir on disk.
    ckpt_dir = tmp_path / "wave5_1b_merged"
    ckpt_dir.mkdir()
    w_wave = (torch.randn_like(model.self_attn_q_proj.weight.float()) * 0.25).to(torch.bfloat16)
    save_file({"self_attn_q_proj.weight": w_wave}, str(ckpt_dir / "model.safetensors"))

    lora_dir = tmp_path / "arm2_lora"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4.0}), encoding="utf-8")
    save_file(
        {
            "base_model.model.self_attn_q_proj.lora_A.weight": torch.randn(2, 8, dtype=torch.float32) * 0.1,
            "base_model.model.self_attn_q_proj.lora_B.weight": torch.randn(8, 2, dtype=torch.float32) * 0.1,
        },
        str(lora_dir / "adapter_model.safetensors"),
    )

    dummy_tok = SimpleNamespace(decode=lambda ids, **_kw: "")
    backend = InProcessInkling2ToolBackend(
        model_id="dummy-should-never-reload",
        model=model,
        tokenizer=dummy_tok,
        device="cpu",
        merge_mode="m8_fast",
    )

    # Switch to merged checkpoint dir -> MUST use UnloadedFastWeightSwitcher, NOT reload_adapter!
    r1 = backend.switch_adapter(str(ckpt_dir))
    assert r1["method"] == "unloaded_fast_weight_switcher"
    assert int(model.self_attn_q_proj.weight.data_ptr()) == w_base_ptr
    assert torch.equal(model.self_attn_q_proj.weight.view(torch.uint8), w_wave.view(torch.uint8))

    # Switch to LoRA dir on top of unloaded model -> folds via M8-Fast SR into CPU-pinned snapshot!
    r2 = backend.switch_adapter(str(lora_dir))
    assert r2["method"] == "unloaded_fast_weight_switcher"
    assert int(model.self_attn_q_proj.weight.data_ptr()) == w_base_ptr
    assert not torch.equal(model.self_attn_q_proj.weight.view(torch.uint8), w_wave.view(torch.uint8))

    # Switch back to base (None) -> bit-exact base restoration!
    r3 = backend.switch_adapter(None)
    assert r3["method"] == "unloaded_fast_weight_switcher_base"
    assert int(model.self_attn_q_proj.weight.data_ptr()) == w_base_ptr
    assert torch.equal(model.self_attn_q_proj.weight.view(torch.uint8), w_base_bits)
    assert set(backend.get_stats()["weight_switcher_policies"]) == {"base", str(ckpt_dir), str(lora_dir)}

    # Verify standalone refresh_concat_gate_caches_inplace also handles stale/mismatched cache cleanly.
    model.loop_message_gate._halo_concat_gate_cache = ("bad", torch.zeros(1))
    assert refresh_concat_gate_caches_inplace(model) == 0
    assert not hasattr(model.loop_message_gate, "_halo_concat_gate_cache")


# ---------------------------------------------------------------------------
# 2. ZeroCopyPrefixStaticCache & serve_inkling2_openai.py tests
# ---------------------------------------------------------------------------


def test_zero_copy_prefix_static_cache_exact_parity_and_serialization(tmp_path: Path) -> None:
    torch.manual_seed(19)
    cfg = GPT2Config(vocab_size=64, n_positions=64, n_embd=32, n_layer=2, n_head=4)
    model = GPT2LMHeadModel(cfg).eval()

    prefix = torch.tensor([[3, 7, 11, 15]], dtype=torch.long)
    suffix_a = torch.tensor([[20, 21, 22]], dtype=torch.long)
    suffix_b = torch.tensor([[30, 31]], dtype=torch.long)
    full_a = torch.cat([prefix, suffix_a], dim=1)
    full_b = torch.cat([prefix, suffix_b], dim=1)

    with torch.no_grad():
        # Ground truth fresh generation for two distinct suffixes sharing the same prefix.
        ref_a = model.generate(full_a, max_new_tokens=5, do_sample=False, pad_token_id=0)
        ref_b = model.generate(full_b, max_new_tokens=5, do_sample=False, pad_token_id=0)

        # Compute prefix KV once in a DynamicCache, then build ZeroCopyPrefixStaticCache!
        pref_cache = DynamicCache(config=cfg)
        _ = model(input_ids=prefix, cache=pref_cache, use_cache=True)

        zcp = ZeroCopyPrefixStaticCache.from_cache(
            cfg,
            pref_cache,
            prefix_len=prefix.shape[1],
            prefix_ids=prefix[0].tolist(),
            batch_size=1,
            max_cache_len=32,
            device="cpu",
            decode_compatible=True,
        )
        assert zcp.verify_static_addresses_invariant() is True

        # Suffix A reuse under StaticCache
        sc_a = zcp.seed_in_place(active_batch_size=1)
        assert isinstance(sc_a, StaticCache)
        assert sc_a.is_compileable is True
        gen_a = model.generate(full_a, max_new_tokens=5, do_sample=False, pad_token_id=0, cache=sc_a)
        assert torch.equal(gen_a, ref_a)

        # Re-seed in-place (0 bytes copied on full-attention layers!) for Suffix B -> bit-exact match!
        sc_b = zcp.seed_in_place(active_batch_size=1)
        assert zcp.verify_static_addresses_invariant() is True
        gen_b = model.generate(full_b, max_new_tokens=5, do_sample=False, pad_token_id=0, cache=sc_b)
        assert torch.equal(gen_b, ref_b)

        # Also test disk serialization + SHA-256 verification + batched prefill_suffix_batch parity!
        meta = serialize_prefix_cache(
            pref_cache, prefix_ids=prefix[0].tolist(), out_dir=tmp_path, artifact_name="pref"
        )
        assert meta["prefix_len"] == 4
        loaded_meta, loaded_tensors = load_prefix_cache_artifact(tmp_path, "pref")
        zcp_batch = ZeroCopyPrefixStaticCache(
            cfg,
            loaded_meta,
            loaded_tensors,
            batch_size=2,
            max_cache_len=32,
            device="cpu",
            decode_compatible=False,
        )
        logits_batch = zcp_batch.prefill_suffix_batch(
            model,
            [suffix_a[0].tolist(), suffix_b[0].tolist()],
            pad_id=0,
            cache_kw="cache",
            use_ltk=False,
        )
        ref_logits_a = model(input_ids=full_a, use_cache=False).logits[0, -1, :].float()
        ref_logits_b = model(input_ids=full_b, use_cache=False).logits[0, -1, :].float()
        assert torch.allclose(logits_batch[0], ref_logits_a, atol=1e-5)
        assert torch.allclose(logits_batch[1], ref_logits_b, atol=1e-5)


def test_static_cache_capacity_ignores_sliding_window_and_coexists_with_compile_decode() -> None:
    # 1. Regression test for the 0.0% hit-rate bug on hybrid sliding+full StaticCache:
    #    sliding layers have max_cache_len=1024 while full layers have max_cache_len=8192.
    hybrid_cache = SimpleNamespace(
        is_compileable=True,
        layers=[
            SimpleNamespace(
                is_sliding=True, max_cache_len=1024, keys=torch.zeros(1, 2, 1024, 4), values=torch.zeros(1, 2, 1024, 4)
            ),
            SimpleNamespace(
                is_sliding=False,
                max_cache_len=8192,
                keys=torch.zeros(1, 2, 8192, 4),
                values=torch.zeros(1, 2, 8192, 4),
            ),
        ],
    )
    assert get_static_cache_full_capacity(hybrid_cache) == 8192

    sess_cache = SessionPrefixCache(max_sessions=4)
    prefix_ids = list(range(1, 2049))  # 2048 > 1024 sliding window!
    sess_cache.put("hybrid-sess", prefix_ids, hybrid_cache)
    hit = sess_cache.get_matching_prefix("hybrid-sess", prefix_ids + [9999], max_new_tokens=1024)
    assert hit is not None
    assert hit[1] == 2048

    # 2. Verify enable_prefix_cache=True + compile_decode_mode="default" work TOGETHER in InProcessInkling2ToolBackend!
    torch.manual_seed(3)
    cfg = GPT2Config(vocab_size=64, n_positions=64, n_embd=32, n_layer=2, n_head=4)
    hf_model = GPT2LMHeadModel(cfg).eval()
    recorded_calls: list[dict[str, Any]] = []
    orig_generate = hf_model.generate

    def _recording_generate(*args: Any, **kwargs: Any) -> Any:
        recorded_calls.append(dict(kwargs))
        # On CPU, strip compile_config after recording so eager execution completes cleanly.
        run_kw = dict(kwargs)
        run_kw.pop("compile_config", None)
        return orig_generate(*args, **run_kw)

    hf_model.generate = _recording_generate  # type: ignore[method-assign]

    class _IntTok:
        eos_token_id = 0
        pad_token_id = 0
        unk_token_id = 0

        def apply_chat_template(self, messages: list[dict[str, Any]], **_kw: Any) -> str:
            return " ".join(str(m.get("content", "")) for m in messages).strip()

        def __call__(self, text: str, return_tensors: str = "pt", **_kw: Any) -> dict[str, torch.Tensor]:
            ids = [int(tok) for tok in text.split() if tok.isdigit()]
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}

        def decode(self, ids: list[int], **_kw: Any) -> str:
            return " ".join(str(int(i)) for i in ids)

    tok = _IntTok()
    backend = InProcessInkling2ToolBackend(
        model=hf_model,
        tokenizer=tok,
        device="cpu",
        enable_prefix_cache=True,
        compile_decode_mode="default",
        max_cache_len=48,
    )
    backend._can_use_compiled_decode = lambda *_a, **_kw: True  # type: ignore[method-assign]

    _, m0 = backend.generate_turn([{"role": "user", "content": "5 6 7 8"}], max_tokens=3, session_id="s-static")
    assert m0["metrics"]["prefix_cache_hit"] is False
    assert m0["metrics"]["compile_decode_mode"] == "default"
    assert recorded_calls[0]["cache_implementation"] == "static"
    assert "compile_config" in recorded_calls[0]

    turn0_gen = " ".join(str(t) for t in m0["generated_token_ids"])
    turn1_msgs = [
        {"role": "user", "content": "5 6 7 8"},
        {"role": "assistant", "content": turn0_gen},
        {"role": "user", "content": "12 13"},
    ]
    _, m1 = backend.generate_turn(turn1_msgs, max_tokens=4, session_id="s-static")
    assert m1["metrics"]["prefix_cache_hit"] is True
    assert m1["metrics"]["compile_decode_mode"] == "default"
    assert "compile_config" in recorded_calls[1]
    assert "cache_implementation" not in recorded_calls[1]
    assert isinstance(recorded_calls[1].get("cache"), StaticCache)

    # Verify exact generation parity against fresh uncached backend!
    fresh_model = GPT2LMHeadModel(cfg).eval()
    fresh_model.load_state_dict(hf_model.state_dict())
    fresh_backend = InProcessInkling2ToolBackend(
        model=fresh_model,
        tokenizer=tok,
        device="cpu",
        enable_prefix_cache=False,
    )
    _, m1_fresh = fresh_backend.generate_turn(turn1_msgs, max_tokens=4)
    assert m1["generated_token_ids"] == m1_fresh["generated_token_ids"]


def test_serve_guard_unclosed_fence_opt_in_cli_and_wiring() -> None:
    defaults = _parse_args([])
    assert defaults.guard_unclosed_fence is False
    enabled = _parse_args(["--guard-unclosed-fence"])
    assert enabled.guard_unclosed_fence is True

    class _FenceTok:
        eos_token_id = INKLING2_EOS_TOKEN_IDS[0]
        pad_token_id = INKLING2_EOS_TOKEN_IDS[1]
        unk_token_id = 0

        def get_vocab(self) -> dict[str, int]:
            return {"```": 10, "```python": 11, "<|content_text|>": 12}

        def apply_chat_template(self, messages: list[dict[str, Any]], **_kw: Any) -> str:
            return str(messages[-1]["content"])

        def __call__(self, _text: str, **_kw: Any) -> dict[str, torch.Tensor]:
            t = torch.tensor([[1, 2, 3]], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}

        def decode(self, _ids: list[int], **_kw: Any) -> str:
            return "<|message_model|><|content_text|>ok<|end_message|>"

    class _CaptureModel:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.last_processors: list[Any] = []

        def generate(self, **kwargs: Any) -> torch.Tensor:
            self.last_processors = list(kwargs.get("logits_processor") or [])
            inp = kwargs["input_ids"]
            return torch.cat([inp, torch.tensor([[INKLING2_EOS_TOKEN_IDS[0]]], dtype=torch.long)], dim=1)

    tok = _FenceTok()
    m_off = _CaptureModel()
    b_off = InProcessInkling2ToolBackend(model=m_off, tokenizer=tok, device="cpu", guard_unclosed_fence=False)
    b_off.generate_turn([{"role": "user", "content": "hi"}], max_tokens=16)
    assert not any(isinstance(p, UnclosedFenceEOSMaskProcessor) for p in m_off.last_processors)
    assert b_off.get_stats()["guard_unclosed_fence"] is False

    m_on = _CaptureModel()
    b_on = InProcessInkling2ToolBackend(model=m_on, tokenizer=tok, device="cpu", guard_unclosed_fence=True)
    b_on.generate_turn([{"role": "user", "content": "hi"}], max_tokens=16)
    assert any(isinstance(p, UnclosedFenceEOSMaskProcessor) for p in m_on.last_processors)
    assert b_on.get_stats()["guard_unclosed_fence"] is True


# ---------------------------------------------------------------------------
# 3. halo.kernels.fused_profile tests
# ---------------------------------------------------------------------------


def test_fused_profile_registry_and_all_promoted_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(FUSED_KERNEL_SPECS) >= 10
    assert len(PROMOTED_FUSED_KERNEL_FLAGS) == len(FUSED_KERNEL_SPECS)
    assert len(DEFAULT_ON_FUSED_KERNEL_FLAGS) + len(OPT_IN_FUSED_KERNEL_FLAGS) == len(FUSED_KERNEL_SPECS)
    assert len(DEFAULT_ON_FUSED_KERNEL_FLAGS) == 26
    assert OPT_IN_FUSED_KERNEL_FLAGS == ("HALO_FUSED_ELASTIC_GGLR_ROUTER",)
    assert get_fused_kernel_spec("HALO_FUSED_DISTILLATION_DIVERGENCES").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_BLOCK_FP8_QUANT").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_EP_GROUP_LIMITED_TOPK").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_CIRCULAR_SWA").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_CIRCULAR_SWA_COMPILED").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_DOC_SHORT_CONV").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_MOE_SWIGLU").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_ROPE_QK_NORM").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_ZAYA_CCA_CONV").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_ZAYA_CCA_CONV").read_at_import is False
    assert get_fused_kernel_spec("HALO_FUSED_GATED_OUT_PROJ").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_GATED_OUT_PROJ").read_at_import is False
    assert get_fused_kernel_spec("HALO_FUSED_L2CLIP_NORMS").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_L2CLIP_NORMS").read_at_import is False
    assert get_fused_kernel_spec("HALO_FUSED_SELECTIVE_LOGPROBS").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_SELECTIVE_LOGPROBS").read_at_import is False
    assert get_fused_kernel_spec("HALO_FUSED_QWEN4_PLE_GATE_NORM").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_QWEN4_PLE_GATE_NORM").read_at_import is False
    assert get_fused_kernel_spec("HALO_FUSED_NEMOTRON_H_GATED_RMSNORM").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_NEMOTRON_H_GATED_RMSNORM").read_at_import is False
    assert get_fused_kernel_spec("HALO_FUSED_EP_SOFTMAX_TOPK_ROUTER").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_EP_SOFTMAX_TOPK_ROUTER").read_at_import is False
    assert get_fused_kernel_spec("HALO_FUSED_GLM5_DSA_INDEXER_SCORES").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_GLM5_DSA_INDEXER_SCORES").read_at_import is False
    assert get_fused_kernel_spec("HALO_FUSED_MTP_DRAFT_ACCEPTANCE").default_on is True
    assert get_fused_kernel_spec("HALO_FUSED_MTP_DRAFT_ACCEPTANCE").read_at_import is False
    assert get_fused_kernel_spec("HALO_FUSED_ELASTIC_GGLR_ROUTER").default_on is False

    for flag in (ALL_PROMOTED_ENV_VAR, *PROMOTED_FUSED_KERNEL_FLAGS):
        monkeypatch.delenv(flag, raising=False)

    # All 20 core H200-verified promoted kernels are default-on when unset; HALO_FUSED_ELASTIC_GGLR_ROUTER is opt-in.
    assert all_promoted_fused_kernels_enabled() is False
    status_default = fused_profile_status()
    assert all(status_default[f] is True for f in DEFAULT_ON_FUSED_KERNEL_FLAGS)
    assert all(status_default[f] is False for f in OPT_IN_FUSED_KERNEL_FLAGS)
    assert fused_muse_spark_residual_gate_enabled() is True
    assert fused_qsa_block_scores_enabled() is True
    assert fused_ep_group_limited_topk_enabled() is True
    assert fused_grpo_score_centering_enabled() is True
    assert fused_block_fp8_quant_enabled() is True
    assert fused_cohere2_topk_sigmoid_router_enabled() is True
    assert fused_zaya_cca_conv_enabled() is True
    assert fused_gated_out_proj_enabled() is True
    assert fused_l2clip_norms_enabled() is True
    assert fused_selective_logprobs_enabled() is True
    assert fused_qwen4_ple_gate_norm_enabled() is True
    assert fused_nemotron_h_gated_rmsnorm_enabled() is True
    assert fused_ep_softmax_topk_router_enabled() is True

    # HALO_FUSED_ALL_PROMOTED=0 provides a 1-flag global stock opt-out, while explicit 1 re-enables one kernel!
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    assert all_promoted_fused_kernels_enabled() is False
    assert all(v is False for v in fused_profile_status().values())
    assert fused_muse_spark_residual_gate_enabled() is False
    assert fused_qsa_block_scores_enabled() is False
    assert fused_ep_group_limited_topk_enabled() is False
    assert fused_grpo_score_centering_enabled() is False
    assert fused_block_fp8_quant_enabled() is False
    assert fused_cohere2_topk_sigmoid_router_enabled() is False
    assert fused_zaya_cca_conv_enabled() is False
    assert fused_gated_out_proj_enabled() is False
    assert fused_l2clip_norms_enabled() is False

    monkeypatch.setenv("HALO_FUSED_EP_GROUP_LIMITED_TOPK", "1")
    assert fused_ep_group_limited_topk_enabled() is True
    assert fused_profile_status()["HALO_FUSED_EP_GROUP_LIMITED_TOPK"] is True
    assert fused_grpo_score_centering_enabled() is False
    monkeypatch.delenv("HALO_FUSED_EP_GROUP_LIMITED_TOPK", raising=False)

    # HALO_FUSED_ALL_PROMOTED=1 keeps all kernels on, while explicit 0 overrides a single kernel!
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "1")
    assert all_promoted_fused_kernels_enabled() is True
    assert all(fused_profile_status().values())

    monkeypatch.setenv("HALO_FUSED_BLOCK_FP8_QUANT", "0")
    assert fused_block_fp8_quant_enabled() is False
    assert fused_profile_status()["HALO_FUSED_BLOCK_FP8_QUANT"] is False
    assert fused_grpo_score_centering_enabled() is True

    # Scoped profile cleanly enables all promoted flags (even from HALO_FUSED_ALL_PROMOTED=0) and restores on exit.
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    monkeypatch.delenv("HALO_FUSED_BLOCK_FP8_QUANT", raising=False)
    with scoped_all_promoted_fused_profile(overwrite=True) as active:
        assert all(active.values())
        assert os.environ.get(ALL_PROMOTED_ENV_VAR) == "1"
    assert os.environ.get(ALL_PROMOTED_ENV_VAR) == "0"
    assert fused_block_fp8_quant_enabled() is False

    # apply_all_promoted_fused_profile respects explicit 0 unless overwrite=True.
    # Pin keys via monkeypatch first so direct os.environ writes are restored cleanly on test teardown.
    for flag in (ALL_PROMOTED_ENV_VAR, *PROMOTED_FUSED_KERNEL_FLAGS):
        monkeypatch.setenv(flag, "")
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setenv("HALO_FUSED_QSA_BLOCK_SCORES", "0")
    applied = apply_all_promoted_fused_profile(overwrite=False)
    assert applied["HALO_FUSED_QSA_BLOCK_SCORES"] is False
    assert applied["HALO_FUSED_GRPO_SCORE_CENTERING"] is True
    applied_ow = apply_all_promoted_fused_profile(overwrite=True)
    assert all(applied_ow.values())


# ---------------------------------------------------------------------------
# 4. train_sparse_expert_lora.py vocab-KL & chunked logprobs parity tests
# ---------------------------------------------------------------------------


def test_sparse_expert_lora_chunked_logprobs_and_fused_kl_divergence_parity() -> None:
    torch.manual_seed(31)
    seq_len, vocab = 11, 257
    student_bf16 = (torch.randn(seq_len, vocab) * 0.8).to(torch.bfloat16)
    teacher_bf16 = (torch.randn(seq_len, vocab) * 0.8).to(torch.bfloat16)
    targets = torch.randint(0, vocab, (seq_len,), dtype=torch.long)

    # 1. Target logprobs + entropy chunked vs eager parity
    ref_lp_chunked, ref_ent_chunked = compute_target_logprobs_and_entropy(
        student_bf16, targets, use_chunked=True, chunk_rows=3
    )
    ref_lp_eager, ref_ent_eager = compute_target_logprobs_and_entropy(student_bf16, targets, use_chunked=False)
    assert torch.allclose(ref_lp_chunked, ref_lp_eager, atol=1e-6)
    assert torch.allclose(ref_ent_chunked, ref_ent_eager, atol=1e-6)

    # 2. Differentiable target logprobs parity (forward + backward)
    s_a = student_bf16.float().clone().requires_grad_(True)
    s_b = student_bf16.float().clone().requires_grad_(True)
    lp_chunked = compute_target_logprobs(s_a, targets, use_chunked=True)
    lp_eager = compute_target_logprobs(s_b, targets, use_chunked=False)
    assert torch.allclose(lp_chunked, lp_eager, atol=1e-6)
    lp_chunked.sum().backward()
    lp_eager.sum().backward()
    assert s_a.grad is not None and s_b.grad is not None
    assert torch.allclose(s_a.grad, s_b.grad, atol=1e-5)

    # 3. K3 KL + full-vocab Reverse-KL, Forward-KL, Generalized JSD parity (forward + backward)
    s_k3_f = student_bf16.float().clone().requires_grad_(True)
    s_k3_e = student_bf16.float().clone().requires_grad_(True)
    k3_fused = compute_vocab_kl_divergence(
        s_k3_f, ref_logprobs=ref_lp_eager - 0.1, targets=targets, mode="k3", use_fused=True
    )
    k3_eager = compute_vocab_kl_divergence(
        s_k3_e, ref_logprobs=ref_lp_eager - 0.1, targets=targets, mode="k3", use_fused=False
    )
    assert torch.allclose(k3_fused, k3_eager, atol=1e-6)
    k3_fused.backward()
    k3_eager.backward()
    assert torch.allclose(s_k3_f.grad, s_k3_e.grad, atol=1e-5)

    for mode in ("reverse_kl", "forward_kl", "jsd"):
        s_f = student_bf16.float().clone().requires_grad_(True)
        s_e = student_bf16.float().clone().requires_grad_(True)
        val_f = compute_vocab_kl_divergence(
            s_f, teacher_logits=teacher_bf16, mode=mode, temperature=1.5, jsd_beta=0.3, use_fused=True
        )
        val_e = compute_vocab_kl_divergence(
            s_e, teacher_logits=teacher_bf16, mode=mode, temperature=1.5, jsd_beta=0.3, use_fused=False
        )
        assert torch.allclose(val_f, val_e, atol=1e-5), f"Forward mismatch for mode={mode}"
        val_f.backward()
        val_e.backward()
        assert s_f.grad is not None and s_e.grad is not None
        assert torch.allclose(s_f.grad, s_e.grad, atol=1e-5), f"Backward mismatch for mode={mode}"

    # 4. CLI flag defaults to True and supports --no-use-fused-kl
    parser = build_sparse_lora_arg_parser()
    a_def = parser.parse_args(["--target-experts-json", "x.json", "--output-dir", "out"])
    assert a_def.use_fused_kl is True
    a_off = parser.parse_args(["--target-experts-json", "x.json", "--output-dir", "out", "--no-use-fused-kl"])
    assert a_off.use_fused_kl is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
