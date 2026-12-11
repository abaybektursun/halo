#!/usr/bin/env python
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

"""Deterministic CPU unit tests for Kernel #12 (``halo.kernels.circular_swa``):
- Exact wrap-around parity (``W + 64`` steps) for both ``StaticCache`` and ``DynamicCache``
- Heterogeneous left-padded ``B=4`` parity across the sliding window boundary
- Default-on compiled circular SWA with strict ``triton_attn=True`` enforcement under ``torch.compile``
  and opt-out via ``HALO_FUSED_CIRCULAR_SWA_COMPILED=0`` / ``HALO_FUSED_CIRCULAR_SWA=0`` / ``HALO_FUSED_ALL_PROMOTED=0``
- ``TRITON_INTERPRET=1`` parity for the fused Triton circular SWA decode attention kernel
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch
import transformers.masking_utils as mu
from transformers.cache_utils import DynamicCache, StaticCache
from transformers.models.inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopTextConfig,
)

from halo.kernels.circular_swa import (
    _can_skip_4d_mask_for_triton,
    _find_first_sliding_layer,
    circular_swa_compiled_enabled,
    circular_swa_enabled,
    circular_swa_triton_attn_enabled,
    install_circular_swa_patches,
    is_circular_cache,
    scoped_circular_swa,
)
from halo.kernels.fused_profile import ALL_PROMOTED_ENV_VAR, fused_profile_status
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.inkling2_prefix_cache import ZeroCopyPrefixStaticCache


def _build_tiny_inkling2_loop(*, sliding_window: int = 16, seed: int = 42) -> Inkling2LoopForCausalLM:
    torch.manual_seed(seed)
    cfg = Inkling2LoopTextConfig(
        vocab_size=96,
        unpadded_vocab_size=96,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=sliding_window,
        rel_extent=sliding_window,
        d_rel=4,
        n_routed_experts=2,
        num_experts_per_tok=1,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=2,
        loop_gate_rank=8,
        n_layers_per_attn_res_block=2,
        eos_token_id=2,
    )
    model = Inkling2LoopForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _make_cache(cache_kind: str, config: Inkling2LoopTextConfig, max_cache_len: int):
    if cache_kind == "static":
        return StaticCache(config=config, max_cache_len=max_cache_len)
    if cache_kind == "dynamic":
        return DynamicCache(config=config)
    raise ValueError(cache_kind)


@torch.no_grad()
def _greedy_decode_steps(
    model: Inkling2LoopForCausalLM,
    input_ids: torch.LongTensor,
    *,
    attention_mask: torch.LongTensor | None,
    cache_kind: str,
    n_steps: int,
) -> tuple[list[torch.LongTensor], list[torch.Tensor]]:
    B, prompt_len = input_ids.shape
    cache = _make_cache(cache_kind, model.config, max_cache_len=prompt_len + n_steps + 4)

    if attention_mask is not None:
        pos_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
        cur_mask = attention_mask.clone()
    else:
        pos_ids = torch.arange(prompt_len, dtype=torch.long).unsqueeze(0).expand(B, -1)
        cur_mask = None

    out = model(
        input_ids=input_ids,
        attention_mask=cur_mask,
        position_ids=pos_ids,
        cache=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    tokens: list[torch.LongTensor] = [next_tok]
    logits_list: list[torch.Tensor] = [out.logits[:, -1, :].clone()]

    for step in range(1, n_steps):
        if cur_mask is not None:
            cur_mask = torch.cat([cur_mask, torch.ones((B, 1), dtype=cur_mask.dtype)], dim=1)
            next_pos = pos_ids[:, -1:] + 1
            pos_ids = next_pos
        else:
            next_pos = torch.full((B, 1), prompt_len + step - 1, dtype=torch.long)
        out = model(
            input_ids=next_tok,
            attention_mask=cur_mask,
            position_ids=next_pos,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tokens.append(next_tok)
        logits_list.append(out.logits[:, -1, :].clone())

    return tokens, logits_list


@pytest.mark.parametrize("cache_kind", ["static", "dynamic"])
@pytest.mark.parametrize("prompt_len", [12, 22])
def test_circular_swa_wrap_around_w_plus_64_parity(cache_kind: str, prompt_len: int) -> None:
    """Verify 100% lossless parity across ``W + 64`` decode steps (both pre-wrap and post-wrap prompts)."""
    apply_inkling2_patches()
    install_circular_swa_patches()
    W = 16
    n_steps = W + 64 - prompt_len + 16  # always reaches well past W + 64 total sequence positions
    model = _build_tiny_inkling2_loop(sliding_window=W, seed=123)
    gen = torch.Generator().manual_seed(77)
    prompt_ids = torch.randint(3, 96, (1, prompt_len), generator=gen)

    with scoped_circular_swa(False):
        ref_toks, ref_logits = _greedy_decode_steps(
            model, prompt_ids, attention_mask=None, cache_kind=cache_kind, n_steps=n_steps
        )
    with scoped_circular_swa(True, triton_attn=False):
        circ_toks, circ_logits = _greedy_decode_steps(
            model, prompt_ids, attention_mask=None, cache_kind=cache_kind, n_steps=n_steps
        )

    assert len(circ_toks) == len(ref_toks) == n_steps
    for step, (ct, rt, cl, rl) in enumerate(zip(circ_toks, ref_toks, circ_logits, ref_logits, strict=True)):
        assert torch.equal(ct, rt), f"token mismatch at step={step} (cache={cache_kind}, prompt_len={prompt_len})"
        max_abs = float((cl - rl).abs().max().item())
        assert max_abs < 1e-5, f"logit drift {max_abs:.3e} at step={step} (cache={cache_kind})"


@pytest.mark.parametrize("cache_kind", ["static", "dynamic"])
def test_circular_swa_heterogeneous_left_padded_batch4_parity(cache_kind: str) -> None:
    """Verify exact 100% parity for left-padded heterogeneous ``B=4`` crossing ``W=16``."""
    apply_inkling2_patches()
    install_circular_swa_patches()
    W = 16
    lengths = [10, 14, 16, 22]
    max_len = max(lengths)
    n_steps = 32
    model = _build_tiny_inkling2_loop(sliding_window=W, seed=55)

    gen = torch.Generator().manual_seed(99)
    input_ids = torch.zeros((4, max_len), dtype=torch.long)
    attn_mask = torch.zeros((4, max_len), dtype=torch.long)
    for b, ln in enumerate(lengths):
        pad = max_len - ln
        input_ids[b, pad:] = torch.randint(3, 96, (ln,), generator=gen)
        attn_mask[b, pad:] = 1

    with scoped_circular_swa(False):
        ref_toks, ref_logits = _greedy_decode_steps(
            model, input_ids, attention_mask=attn_mask, cache_kind=cache_kind, n_steps=n_steps
        )
    with scoped_circular_swa(True, triton_attn=False):
        circ_toks, circ_logits = _greedy_decode_steps(
            model, input_ids, attention_mask=attn_mask, cache_kind=cache_kind, n_steps=n_steps
        )

    for step, (ct, rt, cl, rl) in enumerate(zip(circ_toks, ref_toks, circ_logits, ref_logits, strict=True)):
        assert torch.equal(ct, rt), f"B=4 left-padded mismatch at step={step} (cache={cache_kind})"
        max_abs = float((cl - rl).abs().max().item())
        assert max_abs < 1e-5, f"B=4 logit drift {max_abs:.3e} at step={step} (cache={cache_kind})"


def test_circular_swa_flags_default_on_compiled_and_triton_enforcement(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default-on eager & compiled circular SWA, strict compiled ``triton_attn=True``, and opt-outs."""
    for var in (ALL_PROMOTED_ENV_VAR, "HALO_FUSED_CIRCULAR_SWA", "HALO_FUSED_CIRCULAR_SWA_COMPILED"):
        monkeypatch.delenv(var, raising=False)

    with scoped_circular_swa(None):
        # Default: ON in BOTH eager and compiled!
        assert circular_swa_enabled() is True
        assert circular_swa_triton_attn_enabled() is True
        assert circular_swa_compiled_enabled() is True
        assert fused_profile_status()["HALO_FUSED_CIRCULAR_SWA"] is True
        assert fused_profile_status()["HALO_FUSED_CIRCULAR_SWA_COMPILED"] is True

        # Under mocked torch.compiler.is_compiling() -> True: ON by default with triton_attn=True strictly enforced!
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert circular_swa_enabled() is True
        assert circular_swa_triton_attn_enabled() is True

        # Even if caller attempts scoped_circular_swa(True, triton_attn=False), compiled mode enforces triton_attn=True!
        with scoped_circular_swa(True, triton_attn=False):
            assert circular_swa_enabled() is True
            assert circular_swa_triton_attn_enabled() is True

        # Explicit HALO_FUSED_CIRCULAR_SWA_COMPILED=0 disables compiled mode while leaving eager enabled!
        monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA_COMPILED", "0")
        assert circular_swa_compiled_enabled() is False
        assert circular_swa_enabled() is False
        assert circular_swa_triton_attn_enabled() is False
        assert fused_profile_status()["HALO_FUSED_CIRCULAR_SWA_COMPILED"] is False
        assert fused_profile_status()["HALO_FUSED_CIRCULAR_SWA"] is True

        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
        assert circular_swa_enabled() is True
        with scoped_circular_swa(True, triton_attn=False):
            assert circular_swa_triton_attn_enabled() is False

        # HALO_FUSED_ALL_PROMOTED=0 cleanly disables BOTH eager and compiled circular SWA!
        monkeypatch.delenv("HALO_FUSED_CIRCULAR_SWA_COMPILED", raising=False)
        monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
        assert circular_swa_enabled() is False
        assert circular_swa_compiled_enabled() is False
        assert fused_profile_status()["HALO_FUSED_CIRCULAR_SWA"] is False
        assert fused_profile_status()["HALO_FUSED_CIRCULAR_SWA_COMPILED"] is False
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert circular_swa_enabled() is False
        assert circular_swa_triton_attn_enabled() is False

        # Explicit HALO_FUSED_CIRCULAR_SWA=1 re-enables eager; compiled also needs HALO_FUSED_CIRCULAR_SWA_COMPILED=1 under ALL_PROMOTED=0.
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
        monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA", "1")
        assert circular_swa_enabled() is True
        assert circular_swa_compiled_enabled() is False
        assert fused_profile_status()["HALO_FUSED_CIRCULAR_SWA"] is True
        monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA_COMPILED", "1")
        assert circular_swa_compiled_enabled() is True
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert circular_swa_enabled() is True
        assert circular_swa_triton_attn_enabled() is True

        # Explicit HALO_FUSED_CIRCULAR_SWA=0 disables BOTH eager and compiled even when HALO_FUSED_CIRCULAR_SWA_COMPILED=1!
        monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
        monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA", "0")
        assert circular_swa_compiled_enabled() is False
        assert circular_swa_enabled() is False
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
        assert circular_swa_enabled() is False
        assert fused_profile_status()["HALO_FUSED_CIRCULAR_SWA"] is False


def test_circular_swa_zero_copy_prefix_post_wrap_parity() -> None:
    """Verify ``ZeroCopyPrefixStaticCache(decode_compatible=True)`` with ``prefix_len > W`` stays exact with circular SWA compiled default-on."""
    apply_inkling2_patches()
    install_circular_swa_patches()
    W = 16
    prefix_len = W + 7
    suffix_len = 5
    model = _build_tiny_inkling2_loop(sliding_window=W, seed=314)
    gen = torch.Generator().manual_seed(271)
    prefix_ids = torch.randint(3, 96, (1, prefix_len), generator=gen)
    suffix_ids = torch.randint(3, 96, (1, suffix_len), generator=gen)
    full_ids = torch.cat([prefix_ids, suffix_ids], dim=1)

    with torch.no_grad():
        with scoped_circular_swa(False):
            ref_toks, ref_logits = _greedy_decode_steps(
                model, full_ids, attention_mask=None, cache_kind="static", n_steps=12
            )

        with scoped_circular_swa(True, triton_attn=False, compiled=True):
            src_cache = StaticCache(config=model.config, max_cache_len=prefix_len + suffix_len + 16)
            _ = model(input_ids=prefix_ids, cache=src_cache, use_cache=True, logits_to_keep=1)
            zcp = ZeroCopyPrefixStaticCache.from_cache(
                model.config,
                src_cache,
                prefix_len=prefix_len,
                prefix_ids=prefix_ids[0].tolist(),
                batch_size=1,
                max_cache_len=prefix_len + suffix_len + 16,
                device="cpu",
                decode_compatible=True,
            )
            cache = zcp.seed_in_place(active_batch_size=1)
            pos_suf = torch.arange(prefix_len, prefix_len + suffix_len, dtype=torch.long).unsqueeze(0)
            out = model(
                input_ids=suffix_ids,
                position_ids=pos_suf,
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            assert torch.equal(tok, ref_toks[0])
            assert float((out.logits[:, -1, :] - ref_logits[0]).abs().max().item()) < 1e-5
            for step in range(1, 12):
                next_pos = torch.full((1, 1), prefix_len + suffix_len + step - 1, dtype=torch.long)
                out = model(
                    input_ids=tok,
                    position_ids=next_pos,
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                assert torch.equal(tok, ref_toks[step]), f"ZCP decode mismatch at step={step}"
                assert float((out.logits[:, -1, :] - ref_logits[step]).abs().max().item()) < 1e-5


_TRITON_SWA_INTERPRET_SCRIPT = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import math
import torch
from halo.kernels.circular_swa import circular_swa_decode_attn

def ref_circular_swa_attn(q, k_ring, v_ring, rel_logits, sinks, q_pos, pad_mask, scaling):
    B, H_q, _, D = q.shape
    _, H_kv, W, _ = k_ring.shape
    G = H_q // H_kv
    E = rel_logits.shape[-1]
    k_rep = k_ring.repeat_interleave(G, dim=1).float()
    v_rep = v_ring.repeat_interleave(G, dim=1).float()
    qf = q.float() * scaling
    scores = torch.matmul(qf, k_rep.transpose(-2, -1))  # [B, H_q, 1, W]

    slots = torch.arange(W, dtype=torch.long)
    dist = torch.remainder(int(q_pos.item()) - slots, W)
    kv_pos = int(q_pos.item()) - dist
    valid = (kv_pos >= 0).unsqueeze(0).expand(B, -1)
    if pad_mask is not None:
        ml = pad_mask.shape[1]
        safe = kv_pos.clamp(min=0, max=ml - 1)
        valid = valid & (kv_pos < ml).unsqueeze(0) & (pad_mask[:, safe] != 0)

    in_rel = (dist < E)
    safe_dist = torch.where(in_rel, dist, torch.zeros_like(dist))
    rb = rel_logits.float().gather(-1, safe_dist.view(1, 1, 1, W).expand(B, H_q, 1, W))
    rb = rb.masked_fill(~in_rel.view(1, 1, 1, W), 0.0)
    scores = scores + rb
    scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
    comb = torch.cat([scores, sinks.float()], dim=-1)
    probs = torch.softmax(comb, dim=-1)[..., :W]
    out = torch.matmul(probs, v_rep)  # [B, H_q, 1, D]
    return out.transpose(1, 2).to(q.dtype)

W, D, H_q, H_kv, E = 32, 16, 4, 2, 16
scaling = 1.0 / math.sqrt(D)

# Case 1: B=1 (exercises SPLIT_KV=4 + splitk reduce kernel) pre-wrap and post-wrap
for qpos_val in (11, W + 37):
    torch.manual_seed(100 + qpos_val)
    q = torch.randn(1, H_q, 1, D)
    k = torch.randn(1, H_kv, W, D)
    v = torch.randn(1, H_kv, W, D)
    rel = torch.randn(1, H_q, 1, E) * 0.2
    sinks = torch.randn(1, H_q, 1, 1) * 0.5
    qpos = torch.tensor([qpos_val], dtype=torch.long)
    out = circular_swa_decode_attn(q, k, v, rel, sinks, qpos, None, scaling)
    ref = ref_circular_swa_attn(q, k, v, rel, sinks, qpos, None, scaling)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

# Case 2: B=4 (exercises SPLIT_KV=1 + heterogeneous left-padded 2D pad_mask + post-wrap)
torch.manual_seed(202)
B = 4
qpos_val = W + 23
q = torch.randn(B, H_q, 1, D)
k = torch.randn(B, H_kv, W, D)
v = torch.randn(B, H_kv, W, D)
rel = torch.randn(B, H_q, 1, E) * 0.2
sinks = torch.randn(B, H_q, 1, 1) * 0.5
qpos = torch.tensor([qpos_val], dtype=torch.long)
pad_mask = torch.ones((B, qpos_val + 1), dtype=torch.long)
pad_mask[0, :15] = 0
pad_mask[1, :5] = 0
pad_mask[2, :28] = 0
out = circular_swa_decode_attn(q, k, v, rel, sinks, qpos, pad_mask, scaling)
ref = ref_circular_swa_attn(q, k, v, rel, sinks, qpos, pad_mask, scaling)
torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

print("K12_TRITON_INTERPRET_OK")
"""


def test_k12_triton_decode_attn_interpret_parity() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _TRITON_SWA_INTERPRET_SCRIPT],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"TRITON_INTERPRET=1 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "K12_TRITON_INTERPRET_OK" in proc.stdout


class _FakeCudaEmbeds(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data.detach(), require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True


def test_cav_k12_compile_splitbrain_regression(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test for CAV-K12-COMPILE-SPLITBRAIN: when ``HALO_FUSED_CIRCULAR_SWA=1`` is paired
    with ``HALO_FUSED_CIRCULAR_SWA_COMPILED=0``, eager mask creation (``is_compiling()=False``) MUST NOT
    skip 4D causal mask creation for a ``StaticCache`` that compiled attention (``is_compiling()=True``)
    consumes on the stock linear path."""
    apply_inkling2_patches()
    install_circular_swa_patches()
    W = 16
    model = _build_tiny_inkling2_loop(sliding_window=W, seed=404)
    gen = torch.Generator().manual_seed(808)
    prompt_len = W + 5
    prompt_ids = torch.randint(3, 96, (2, prompt_len), generator=gen)
    attn_mask = torch.ones((2, prompt_len), dtype=torch.long)
    attn_mask[0, :4] = 0

    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA", "1")
    monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA_COMPILED", "0")

    with scoped_circular_swa(None), torch.no_grad():
        # 1. StaticCache must NEVER skip 4D mask creation under HALO_FUSED_CIRCULAR_SWA=1 + COMPILED=0,
        #    even when inputs_embeds.is_cuda is True and create_sliding_window_causal_mask runs eagerly!
        static_cache = StaticCache(config=model.config, max_cache_len=prompt_len + 16)
        _ = model(input_ids=prompt_ids, attention_mask=attn_mask, cache=static_cache, use_cache=True, logits_to_keep=1)
        assert is_circular_cache(static_cache) is False
        sliding_layer = _find_first_sliding_layer(static_cache)
        fake_embeds = _FakeCudaEmbeds(torch.randn(2, 1, model.config.hidden_size))
        decode_mask_2d = torch.cat([attn_mask, torch.ones((2, 1), dtype=torch.long)], dim=1)
        pos_ids = torch.full((2, 1), prompt_len, dtype=torch.long)

        assert _can_skip_4d_mask_for_triton(model.config, fake_embeds, {}, layer=sliding_layer) is False
        built_mask = mu.create_sliding_window_causal_mask(
            config=model.config,
            inputs_embeds=fake_embeds.as_subclass(torch.Tensor),
            attention_mask=decode_mask_2d,
            cache=static_cache,
            position_ids=pos_ids,
        )
        assert built_mask is not None and built_mask.ndim == 4

        # Verify default-on (HALO_FUSED_CIRCULAR_SWA_COMPILED=1) still enables 4D mask skip on CUDA StaticCache!
        monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA_COMPILED", "1")
        assert _can_skip_4d_mask_for_triton(model.config, fake_embeds, {}, layer=sliding_layer) is True
        monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA_COMPILED", "0")

        # 2. End-to-end compiled decode (eager prefill + compiled step) under HALO_FUSED_CIRCULAR_SWA=1 + COMPILED=0
        #    must produce 0 crashes and exact parity with stock (circular SWA off).
        with scoped_circular_swa(False):
            ref_toks, ref_logits = _greedy_decode_steps(
                model, prompt_ids, attention_mask=attn_mask, cache_kind="static", n_steps=12
            )

        compiled_step = torch.compile(model.forward, backend="eager")
        comp_cache = StaticCache(config=model.config, max_cache_len=prompt_len + 16)
        cur_mask = attn_mask.clone()
        pos_prefill = (cur_mask.cumsum(dim=-1) - 1).clamp(min=0)
        out = model(
            input_ids=prompt_ids,
            attention_mask=cur_mask,
            position_ids=pos_prefill,
            cache=comp_cache,
            use_cache=True,
            logits_to_keep=1,
        )
        tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        assert torch.equal(tok, ref_toks[0])
        assert float((out.logits[:, -1, :] - ref_logits[0]).abs().max().item()) < 1e-5

        pos_cur = pos_prefill[:, -1:]
        for step in range(1, 12):
            cur_mask = torch.cat([cur_mask, torch.ones((2, 1), dtype=cur_mask.dtype)], dim=1)
            pos_cur = pos_cur + 1
            out = compiled_step(
                input_ids=tok,
                attention_mask=cur_mask,
                position_ids=pos_cur,
                cache=comp_cache,
                use_cache=True,
                logits_to_keep=1,
            )
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            assert torch.equal(tok, ref_toks[step]), f"Split-brain compiled mismatch at step={step}"
            assert float((out.logits[:, -1, :] - ref_logits[step]).abs().max().item()) < 1e-5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
