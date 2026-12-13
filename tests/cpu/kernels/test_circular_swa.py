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

"""Deterministic CPU + ``TRITON_INTERPRET=1`` + offline SM90 ``ptxas-blackwell`` unit tests for
Kernel #12 (``halo.kernels.circular_swa`` — CircularSWA GQA v2):
- Exact wrap-around parity (``W + 64`` steps) for both ``StaticCache`` and ``DynamicCache``
- End-to-end multi-token ``q_len=5`` verify parity across pre-fill, boundary-wrap, and post-wrap
- Heterogeneous left-padded ``B=4`` parity across the sliding window boundary
- Default-on compiled circular SWA with strict ``triton_attn=True`` enforcement under ``torch.compile``
  and opt-out via ``HALO_FUSED_CIRCULAR_SWA_COMPILED=0`` / ``HALO_FUSED_CIRCULAR_SWA=0`` / ``HALO_FUSED_ALL_PROMOTED=0``
- Offline SM90 ``ptxas-blackwell -arch=sm_90a`` zero-spill check across all 3 Triton kernels
- ``TRITON_INTERPRET=1`` numerical parity (``G=3`` & ``G!=3``, ``q_len in (1, 5)``, pre-fill /
  boundary-wrap / post-wrap, rel_bias ON/OFF, pad_mask ON/OFF, sinks ON/OFF, ring & linear window,
  ``M=1`` vs ``M=5[0]`` bit-exact ``max_abs == 0.0``, and ``torch.compile(fullgraph=True, dynamic=True)``)
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import transformers.masking_utils as mu
import triton
from transformers.cache_utils import DynamicCache, StaticCache
from transformers.models.inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopTextConfig,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import halo.kernels.circular_swa as swa_mod
from halo.kernels.circular_swa import (
    _can_skip_4d_mask_for_triton,
    _find_first_sliding_layer,
    circular_swa_compiled_enabled,
    circular_swa_enabled,
    circular_swa_triton_attn_enabled,
    disable_circular_swa_on_cache,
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
import torch._dynamo
from halo.kernels.circular_swa import circular_swa_decode_attn


def ref_circular_swa_attn(
    q, k_ring, v_ring, rel_logits, sinks, ring_pos, pad_mask, scaling, *, valid_len=None, is_linear=False
):
    B, H_q, Q, D = q.shape
    _, H_kv, W, _ = k_ring.shape
    G = H_q // H_kv
    r_pos = int(ring_pos.item()) if torch.is_tensor(ring_pos) else int(ring_pos)
    q_last = r_pos + Q - 1
    v_len = (W if is_linear else min(W, r_pos + Q)) if valid_len is None else int(valid_len)

    slots = torch.arange(W, dtype=torch.int64)
    if is_linear:
        dist_last = (W - 1) - slots
        kv_pos = q_last - dist_last
        slot_valid = kv_pos >= 0
    else:
        dist_last = torch.remainder(q_last - slots, W)
        kv_pos = q_last - dist_last
        slot_valid = (kv_pos >= 0) & (dist_last < v_len)

    if pad_mask is not None:
        ml = pad_mask.shape[1]
        safe = kv_pos.clamp(min=0, max=max(ml - 1, 0))
        slot_valid_b = slot_valid.unsqueeze(0) & (kv_pos < ml).unsqueeze(0) & (pad_mask[:, safe] != 0)
    else:
        slot_valid_b = slot_valid.unsqueeze(0).expand(B, W)

    q_offs = torch.arange(Q, dtype=torch.int64)
    dist = dist_last.unsqueeze(0) - (Q - 1 - q_offs).unsqueeze(1)  # [Q, W]
    valid = slot_valid_b[:, None, None, :] & (dist[None, None, :, :] >= 0)
    if is_linear:
        valid = valid & (dist[None, None, :, :] < v_len)

    k_rep = k_ring.repeat_interleave(G, dim=1).float()
    v_rep = v_ring.repeat_interleave(G, dim=1).float()
    qf = q.float() * scaling
    scores = torch.matmul(qf, k_rep.transpose(-2, -1))  # [B, H_q, Q, W]

    if rel_logits is not None and rel_logits.shape[-1] > 0:
        E = rel_logits.shape[-1]
        in_rel = valid & (dist[None, None, :, :] < E)
        safe_dist = torch.where(in_rel, dist[None, None, :, :], 0).expand(B, H_q, Q, W)
        rb = torch.where(in_rel, rel_logits.float().gather(-1, safe_dist), 0.0)
        scores = scores + rb

    scores = scores.masked_fill(~valid, -1e38)
    if sinks is not None:
        sinks_f = sinks.float().reshape(B, H_q, Q, 1)
        m_all = torch.maximum(scores.max(dim=-1, keepdim=True).values, sinks_f)
        p_keys = torch.where(valid, torch.exp(scores - m_all), 0.0)
        p_sink = torch.exp(sinks_f - m_all)
        denom = p_keys.sum(dim=-1, keepdim=True) + p_sink
        out = torch.matmul(p_keys, v_rep) / denom
    else:
        m_all = scores.max(dim=-1, keepdim=True).values
        p_keys = torch.where(valid, torch.exp(scores - m_all), 0.0)
        denom = p_keys.sum(dim=-1, keepdim=True)
        out = torch.where(denom > 0.0, torch.matmul(p_keys, v_rep) / torch.where(denom > 0.0, denom, 1.0), 0.0)
    return out.transpose(1, 2).contiguous().to(q.dtype)


D = 16
scaling = 1.0 / math.sqrt(D)

# 1. G=3 (GQA-3 shared K/V kernel) & G!=3 (G=2, G=1 general kernel) across Q in (1, 5),
#    pre-fill (ring_pos < W), boundary-wrap (ring_pos < W <= ring_pos + Q), post-wrap (ring_pos >= W),
#    rel_bias ON/OFF, pad_mask ON/OFF, sinks ON/OFF (3D & 4D), q_pos tensor vs int.
W, E = 32, 16
for H_q, H_kv in ((6, 2), (4, 2), (2, 2)):  # G=3, G=2, G=1
    for Q in (1, 5):
        for rpos in (11, W - 3, W + 37):  # pre-fill, boundary-wrap (29 < 32 <= 34), post-wrap
            torch.manual_seed(1000 + H_q * 31 + Q * 17 + rpos)
            B = 1
            q = torch.randn(B, H_q, Q, D) * 0.5
            k = torch.randn(B, H_kv, W, D) * 0.5
            v = torch.randn(B, H_kv, W, D) * 0.5
            rel = torch.randn(B, H_q, Q, E) * 0.2
            sinks = torch.randn(B, H_q, Q, 1) * 0.4
            qpos = torch.tensor(rpos, dtype=torch.long)
            out = circular_swa_decode_attn(q, k, v, rel, sinks, qpos, None, scaling)
            ref = ref_circular_swa_attn(q, k, v, rel, sinks, qpos, None, scaling)
            assert out.shape == (B, Q, H_q, D)
            torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

# Toggle optional rel_bias / sinks (None, 3D, 4D) / int-vs-tensor qpos on both G=3 and general kernels
for H_q, H_kv in ((6, 2), (4, 2)):
    for Q in (1, 5):
        rpos = W + 37
        for has_rel, has_sinks, use_tensor_pos in (
            (False, True, False),
            (True, False, True),
            (False, False, False),
        ):
            torch.manual_seed(1500 + H_q * 31 + Q * 17 + int(has_rel) * 3 + int(has_sinks))
            B = 2
            q = torch.randn(B, H_q, Q, D) * 0.5
            k = torch.randn(B, H_kv, W, D) * 0.5
            v = torch.randn(B, H_kv, W, D) * 0.5
            rel = (torch.randn(B, H_q, Q, E) * 0.2) if has_rel else None
            sinks = (torch.randn(B, H_q, Q, 1) * 0.4) if has_sinks else None
            if has_sinks and not use_tensor_pos:
                sinks = sinks.squeeze(-1)  # verify 3D [B, H_q, Q] sinks too
            qpos = torch.tensor(rpos, dtype=torch.long) if use_tensor_pos else rpos
            out = circular_swa_decode_attn(q, k, v, rel, sinks, qpos, None, scaling)
            ref = ref_circular_swa_attn(q, k, v, rel, sinks, qpos, None, scaling)
            assert out.shape == (B, Q, H_q, D)
            torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

# 2. Split-K reduction path (W=128 > BLOCK_KV=64 -> SPLIT_KV in {16, 8, 4}) for BOTH G=3 and G=2,
#    with heterogeneous left-padded 2D pad_mask (including kv_pos >= mask_len out-of-bounds safety),
#    all-masked + sinks=None safety (finite 0.0, zero NaNs), and non-contiguous K/V stride handling.
W_sp = 128
for H_q, H_kv, B, Q in ((6, 2, 1, 1), (6, 2, 1, 5), (4, 2, 2, 1), (4, 2, 2, 5)):
    torch.manual_seed(2020 + H_q * 7 + Q)
    rpos = W_sp + 23
    q = torch.randn(B, H_q, Q, D) * 0.5
    k = torch.randn(B, H_kv, W_sp, D) * 0.5
    v = torch.randn(B, H_kv, W_sp, D) * 0.5
    rel = torch.randn(B, H_q, Q, 32) * 0.2
    sinks = torch.randn(B, H_q, Q, 1) * 0.3
    pad_mask = torch.ones((B, rpos + Q - 1), dtype=torch.long)  # intentionally 1 shorter than q_last+1!
    pad_mask[0, :40] = 0
    if B >= 2:
        pad_mask[1, :10] = 0
    out = circular_swa_decode_attn(q, k, v, rel, sinks, torch.tensor([rpos], dtype=torch.long), pad_mask, scaling)
    ref = ref_circular_swa_attn(q, k, v, rel, sinks, rpos, pad_mask, scaling)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

# All-masked row + sinks=None must return finite 0.0 (zero NaNs) for both split_kv=1 and split_kv>1
for W_am in (32, 128):
    torch.manual_seed(3030 + W_am)
    q = torch.randn(1, 6, 1, D) * 0.5
    k = torch.randn(1, 2, W_am, D) * 0.5
    v = torch.randn(1, 2, W_am, D) * 0.5
    pm_zero = torch.zeros((1, W_am + 20), dtype=torch.long)
    out = circular_swa_decode_attn(q, k, v, None, None, W_am + 5, pm_zero, scaling)
    assert torch.isfinite(out).all() and float(out.abs().max().item()) == 0.0

# 3. Linear-window multi-token verify (is_linear=True, L = W_win - 1 + Q post-wrap and L = start + Q boundary-wrap)
W_win = 32
for H_q, H_kv in ((6, 2), (4, 2)):
    for rpos, L in ((29, 34), (50, W_win - 1 + 5)):  # boundary-wrap & post-wrap
        torch.manual_seed(4040 + H_q + rpos)
        B, Q = 1, 5
        q = torch.randn(B, H_q, Q, D) * 0.5
        k_lin = torch.randn(B, H_kv, L, D) * 0.5
        v_lin = torch.randn(B, H_kv, L, D) * 0.5
        rel = torch.randn(B, H_q, Q, 16) * 0.2
        sinks = torch.randn(B, H_q, Q, 1) * 0.3
        pm = torch.ones((B, rpos + Q + 4), dtype=torch.long)
        pm[0, : rpos - 10] = 0
        out = circular_swa_decode_attn(
            q, k_lin, v_lin, rel, sinks, torch.tensor(rpos, dtype=torch.long), pm, scaling,
            valid_len=W_win, is_linear=True,
        )
        ref = ref_circular_swa_attn(
            q, k_lin, v_lin, rel, sinks, rpos, pm, scaling, valid_len=W_win, is_linear=True
        )
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

# 4. CRITICAL Theseus 2.0 Parity Guard: M=1 vs M=5[0] bit-exact max_abs == 0.0!
#    Across pre-fill, boundary-wrap, and post-wrap for BOTH G=3 and G=2.
for H_q, H_kv in ((6, 2), (4, 2)):
    torch.manual_seed(5050 + H_q)
    B = 1
    k_ring = torch.randn(B, H_kv, W, D) * 0.5
    v_ring = torch.randn(B, H_kv, W, D) * 0.5
    q5 = torch.randn(B, H_q, 5, D) * 0.5
    rel5 = torch.randn(B, H_q, 5, E) * 0.25
    sinks5 = torch.randn(B, H_q, 5, 1) * 0.3
    for rpos, v1, v5 in ((12, 13, 17), (W - 3, W - 4, W), (W + 18, W - 4, W)):
        y1 = circular_swa_decode_attn(
            q5[:, :, :1, :], k_ring, v_ring, rel5[:, :, :1, :], sinks5[:, :, :1, :],
            rpos, None, scaling, valid_len=v1,
        )
        y5 = circular_swa_decode_attn(
            q5, k_ring, v_ring, rel5, sinks5,
            rpos, None, scaling, valid_len=v5,
        )
        max_abs = float((y1[:, 0] - y5[:, 0]).abs().max().item())
        assert max_abs == 0.0, f"M=1 vs M=5[0] drift {max_abs} for H_q={H_q} rpos={rpos}"

# 4b. Split-K W=128 > BLOCK_KV=64 BF16 Parity Guard (split_kv=16 for BOTH Q=1 and Q=5!):
#     Guards against Q-dependent split_kv or eff_W causing 1-ULP BF16 reduction tree mismatch on row 0.
W_bf16 = 128
torch.manual_seed(5555)
k_bf16 = (torch.randn(1, 2, W_bf16, D) * 0.5).to(torch.bfloat16)
v_bf16 = (torch.randn(1, 2, W_bf16, D) * 0.5).to(torch.bfloat16)
q5_bf16 = (torch.randn(1, 6, 5, D) * 0.5).to(torch.bfloat16)
rel5_bf16 = (torch.randn(1, 6, 5, 32) * 0.25).to(torch.bfloat16)
sinks5_bf16 = (torch.randn(1, 6, 5, 1) * 0.3).to(torch.bfloat16)
for rpos, v1, v5, use_t in (
    (62, 63, 67, True),
    (W_bf16 - 3, W_bf16 - 4, W_bf16, True),
    (W_bf16 + 25, W_bf16 - 4, W_bf16, False),
    (W_bf16 + 25, W_bf16 - 4, W_bf16, True),
):
    qp = torch.tensor([rpos], dtype=torch.long) if use_t else rpos
    y1 = circular_swa_decode_attn(
        q5_bf16[:, :, :1, :], k_bf16, v_bf16, rel5_bf16[:, :, :1, :], sinks5_bf16[:, :, :1, :],
        qp, None, scaling, valid_len=v1,
    )
    y5 = circular_swa_decode_attn(
        q5_bf16, k_bf16, v_bf16, rel5_bf16, sinks5_bf16,
        qp, None, scaling, valid_len=v5,
    )
    max_abs = float((y1[:, 0] - y5[:, 0]).abs().max().item())
    assert max_abs == 0.0, f"W=128 BF16 M=1 vs M=5[0] drift {max_abs} at rpos={rpos} tensor={use_t}"

# Also verify n_base=8 GQA-3 boundary (B=1, H_q=24, H_kv=8 -> n_base=8 -> split_kv=16 for Q=1 & Q=2)
k_prod = (torch.randn(1, 8, W_bf16, D) * 0.5).to(torch.bfloat16)
v_prod = (torch.randn(1, 8, W_bf16, D) * 0.5).to(torch.bfloat16)
q2_prod = (torch.randn(1, 24, 2, D) * 0.5).to(torch.bfloat16)
rel2_prod = (torch.randn(1, 24, 2, 32) * 0.25).to(torch.bfloat16)
sinks2_prod = (torch.randn(1, 24, 2, 1) * 0.3).to(torch.bfloat16)
rpos = W_bf16 + 25
qp = torch.tensor([rpos], dtype=torch.long)
y1 = circular_swa_decode_attn(
    q2_prod[:, :, :1, :], k_prod, v_prod, rel2_prod[:, :, :1, :], sinks2_prod[:, :, :1, :],
    qp, None, scaling, valid_len=W_bf16 - 1,
)
y2 = circular_swa_decode_attn(
    q2_prod, k_prod, v_prod, rel2_prod, sinks2_prod,
    qp, None, scaling, valid_len=W_bf16,
)
max_abs = float((y1[:, 0] - y2[:, 0]).abs().max().item())
assert max_abs == 0.0, f"W=128 H_q=24 BF16 M=1 vs M=2[0] drift {max_abs} at rpos={rpos}"

# 5. torch.compile(fullgraph=True, dynamic=True) — 0 graph breaks, 0 steady recompiles across dynamic B, ring_pos, valid_len!
torch._dynamo.reset()

@torch.compile(fullgraph=True, dynamic=True, backend="eager")
def _compiled_int_pos(q, k, v, rel, sinks, ring_pos, valid_len):
    return circular_swa_decode_attn(q, k, v, rel, sinks, ring_pos, None, scaling, valid_len=valid_len)

@torch.compile(fullgraph=True, dynamic=True, backend="eager")
def _compiled_tensor_pos(q, k, v, rel, sinks, qpos_t):
    return circular_swa_decode_attn(q, k, v, rel, sinks, qpos_t, None, scaling)

for Q_c in (1, 5):
    # Warm 2 distinct shapes/values so SymInt dynamic compilation settles, then assert 0 steady recompiles!
    for idx, (B_c, rpos_c, vlen_c) in enumerate([(1, 10, 10 + Q_c), (2, 29, W), (3, 55, W), (4, 80, W)]):
        torch.manual_seed(6000 + Q_c * 100 + idx)
        q_c = torch.randn(B_c, 6, Q_c, D) * 0.5
        k_c = torch.randn(B_c, 2, W, D) * 0.5
        v_c = torch.randn(B_c, 2, W, D) * 0.5
        rel_c = torch.randn(B_c, 6, Q_c, E) * 0.2
        sinks_c = torch.randn(B_c, 6, Q_c, 1) * 0.3
        if idx == 2:
            g_before = int(torch._dynamo.utils.counters["stats"]["unique_graphs"])
        out_i = _compiled_int_pos(q_c, k_c, v_c, rel_c, sinks_c, rpos_c, vlen_c)
        out_t = _compiled_tensor_pos(q_c, k_c, v_c, rel_c, sinks_c, torch.tensor([rpos_c], dtype=torch.long))
        ref_i = ref_circular_swa_attn(q_c, k_c, v_c, rel_c, sinks_c, rpos_c, None, scaling, valid_len=vlen_c)
        ref_t = ref_circular_swa_attn(q_c, k_c, v_c, rel_c, sinks_c, rpos_c, None, scaling)
        torch.testing.assert_close(out_i, ref_i, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(out_t, ref_t, rtol=1e-4, atol=1e-5)
    g_after = int(torch._dynamo.utils.counters["stats"]["unique_graphs"])
    assert g_after == g_before, f"Unexpected steady recompile for Q={Q_c}: {g_before} -> {g_after}"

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
        fake_embeds = torch.randn(2, 1, model.config.hidden_size)
        decode_mask_2d = torch.cat([attn_mask, torch.ones((2, 1), dtype=torch.long)], dim=1)
        pos_ids = torch.full((2, 1), prompt_len, dtype=torch.long)

        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
            assert _can_skip_4d_mask_for_triton(model.config, fake_embeds, {}, layer=sliding_layer) is False
        built_mask = mu.create_sliding_window_causal_mask(
            config=model.config,
            inputs_embeds=fake_embeds,
            attention_mask=decode_mask_2d,
            cache=static_cache,
            position_ids=pos_ids,
        )
        assert built_mask is not None and built_mask.ndim == 4

        # Verify default-on (HALO_FUSED_CIRCULAR_SWA_COMPILED=1) still enables 4D mask skip on CUDA StaticCache!
        monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA_COMPILED", "1")
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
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


def test_circular_swa_do_not_specialize_metadata() -> None:
    """Verify dynamic dims are marked ``do_not_specialize`` on all 3 Triton kernels."""
    expected_dyn = {"B", "valid_len", "ring_pos", "W", "E", "mask_len", "scaling"}
    for kernel in (swa_mod._circular_swa_gqa3_splitk_kernel, swa_mod._circular_swa_general_splitk_kernel):
        dns_names = {p.name for p in kernel.params if p.do_not_specialize}
        assert expected_dyn.issubset(dns_names), (
            f"{kernel.__name__} missing do_not_specialize: {expected_dyn - dns_names}"
        )
    reduce_dns = {p.name for p in swa_mod._circular_swa_splitk_reduce_kernel.params if p.do_not_specialize}
    assert "N_ROWS" in reduce_dns


def test_circular_swa_sm90_ptxas_zero_spill() -> None:
    """Offline SM90 ``ptxas-blackwell -arch=sm_90a`` check across GQA-3, general G, and Split-K reduce."""
    target = GPUTarget("cuda", 90, 32)
    ptxas_bin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas-blackwell"
    assert ptxas_bin.is_file(), f"ptxas-blackwell not found at {ptxas_bin}"

    def _make_attrs(fn, q_eq1: bool) -> dict[tuple[int, ...], list[list[object]]]:
        attrs: dict[tuple[int, ...], list[list[object]]] = {}
        for i, name in enumerate(fn.arg_names):
            if name.endswith("_ptr") or name in (
                "stride_qb",
                "stride_qh",
                "stride_qq",
                "stride_kb",
                "stride_kh",
                "stride_kw",
                "stride_vb",
                "stride_vh",
                "stride_vw",
                "stride_rb",
                "stride_rh",
                "stride_rq",
                "stride_ob",
                "stride_oq",
                "stride_oh",
            ):
                attrs[(i,)] = [["tt.divisibility", 16]]
        if q_eq1:
            for i, name in enumerate(fn.arg_names):
                if name in ("Q", "stride_sq"):
                    attrs[(i,)] = [["tt.equal_to", 1]]
        return attrs

    def _compile_and_check(fn, sig, consts, num_warps: int, attrs) -> tuple[int, int, int, int]:
        compiled = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs),
            target=target,
            options={"num_warps": num_warps, "num_stages": 2},
        )
        ptx = compiled.asm.get("ptx")
        assert ptx
        with (
            tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as ptx_f,
            tempfile.NamedTemporaryFile(suffix=".cubin") as cubin_f,
        ):
            ptx_f.write(ptx)
            ptx_f.flush()
            proc = subprocess.run(
                [str(ptxas_bin), "-arch=sm_90a", "-v", ptx_f.name, "-o", cubin_f.name],
                capture_output=True,
                text=True,
                check=True,
            )
        out = proc.stderr + proc.stdout
        m_reg = re.search(r"Used\s+(\d+)\s+registers", out)
        m_spill = re.search(
            r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads",
            out,
        )
        regs = int(m_reg.group(1)) if m_reg else -1
        stack, sstore, sload = (
            (int(m_spill.group(1)), int(m_spill.group(2)), int(m_spill.group(3))) if m_spill else (0, 0, 0)
        )
        return regs, stack, sstore, sload

    base_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "rel_ptr": "*bf16",
        "sink_ptr": "*bf16",
        "qpos_ptr": "*i64",
        "pad_mask_ptr": "*i64",
        "out_ptr": "*bf16",
        "part_out_ptr": "*fp32",
        "part_m_ptr": "*fp32",
        "part_l_ptr": "*fp32",
        "B": "i32",
        "H_kv": "i32",
        "Q": "i32",
        "W": "i32",
        "E": "i32",
        "mask_len": "i32",
        "ring_pos": "i32",
        "valid_len": "i32",
        "scaling": "fp32",
        "stride_qb": "i32",
        "stride_qh": "i32",
        "stride_qq": "i32",
        "stride_kb": "i32",
        "stride_kh": "i32",
        "stride_kw": "i32",
        "stride_vb": "i32",
        "stride_vh": "i32",
        "stride_vw": "i32",
        "stride_rb": "i32",
        "stride_rh": "i32",
        "stride_rq": "i32",
        "stride_sb": "i32",
        "stride_sh": "i32",
        "stride_sq": "i32",
        "stride_pmb": "i32",
        "stride_ob": "i32",
        "stride_oq": "i32",
        "stride_oh": "i32",
    }

    # G=3 matrix: sp=1, 4, 8, 16, rel ON/OFF, pad ON/OFF, Q=1 & Q=5, ring & linear
    g3_cases = [
        (64, 4, 1, True, True, False, True, True, False),
        (64, 4, 1, True, False, True, False, False, False),
        (64, 4, 8, True, True, False, True, True, False),
        (64, 4, 8, True, True, True, True, True, False),
        (64, 4, 16, True, True, False, True, True, False),
        (64, 4, 16, False, True, False, True, True, False),
        (64, 4, 16, False, True, True, True, True, True),
        (64, 4, 4, False, True, False, True, True, False),
        (64, 4, 4, False, True, True, True, True, True),
        (128, 8, 1, True, True, False, True, True, False),
        (128, 8, 1, False, True, True, True, True, True),
    ]
    for bkv, nw, sp, q1, rel, pad, snk, fp, lin in g3_cases:
        s = dict(base_sig)
        if sp == 1:
            s["part_out_ptr"] = "*bf16"
            s["part_m_ptr"] = "*bf16"
            s["part_l_ptr"] = "*bf16"
        consts = {
            "D": 128,
            "stride_qd": 1,
            "stride_kd": 1,
            "stride_vd": 1,
            "stride_rd": 1,
            "stride_od": 1,
            "H_q": 24,
            "BLOCK_KV": bkv,
            "SPLIT_KV": sp,
            "HAS_REL_BIAS": rel,
            "HAS_PAD_MASK": pad,
            "HAS_SINKS": snk,
            "PIN_KV_L2": not q1,
            "RING_POS_FROM_PTR": fp,
            "IS_LINEAR": lin,
        }
        regs, stack, sstore, sload = _compile_and_check(
            swa_mod._circular_swa_gqa3_splitk_kernel,
            s,
            consts,
            nw,
            _make_attrs(swa_mod._circular_swa_gqa3_splitk_kernel, q1),
        )
        assert (stack, sstore, sload) == (0, 0, 0), f"GQA-3 spill ({consts}): regs={regs} {(stack, sstore, sload)}"

    # General G != 3 matrix: sp=1 & sp=8, rel ON/OFF, pad ON/OFF, Q=1 & Q=5
    for bkv, sp, q1, rel, pad, lin in (
        (64, 1, True, True, False, False),
        (64, 8, True, True, True, False),
        (64, 8, False, False, True, True),
        (128, 1, False, True, False, True),
    ):
        s = dict(base_sig)
        if sp == 1:
            s["part_out_ptr"] = "*bf16"
            s["part_m_ptr"] = "*bf16"
            s["part_l_ptr"] = "*bf16"
        consts = {
            "H_q": 16,
            "G": 2,
            "D": 128,
            "stride_qd": 1,
            "stride_kd": 1,
            "stride_vd": 1,
            "stride_rd": 1,
            "stride_od": 1,
            "BLOCK_KV": bkv,
            "SPLIT_KV": sp,
            "HAS_REL_BIAS": rel,
            "HAS_PAD_MASK": pad,
            "HAS_SINKS": True,
            "PIN_KV_L2": not q1,
            "RING_POS_FROM_PTR": True,
            "IS_LINEAR": lin,
        }
        regs, stack, sstore, sload = _compile_and_check(
            swa_mod._circular_swa_general_splitk_kernel,
            s,
            consts,
            4,
            _make_attrs(swa_mod._circular_swa_general_splitk_kernel, q1),
        )
        assert (stack, sstore, sload) == (0, 0, 0), f"General spill ({consts}): regs={regs} {(stack, sstore, sload)}"

    # Split-K reduce kernel: sp=4, 8, 16
    red_sig = {
        "part_out_ptr": "*fp32",
        "part_m_ptr": "*fp32",
        "part_l_ptr": "*fp32",
        "out_ptr": "*bf16",
        "N_ROWS": "i32",
    }
    red_attrs = {(i,): [["tt.divisibility", 16]] for i in range(4)}
    for sp in (4, 8, 16):
        regs, stack, sstore, sload = _compile_and_check(
            swa_mod._circular_swa_splitk_reduce_kernel, red_sig, {"D": 128, "SPLIT_KV": sp}, 4, red_attrs
        )
        assert (stack, sstore, sload) == (0, 0, 0), f"Reduce sp={sp} spill: regs={regs} {(stack, sstore, sload)}"


@pytest.mark.parametrize("cache_kind", ["static", "dynamic"])
@pytest.mark.parametrize("prompt_len", [6, 13, 22])
def test_circular_swa_multi_token_q5_verify_parity(cache_kind: str, prompt_len: int) -> None:
    """Verify end-to-end ``q_len=5`` multi-token verify + subsequent ``q_len=1`` decode matches stock linear SWA
    across pre-fill (6), boundary-wrap (13 crossing W=16), and post-wrap (22)."""
    apply_inkling2_patches()
    install_circular_swa_patches()
    W = 16
    model = _build_tiny_inkling2_loop(sliding_window=W, seed=606)
    gen = torch.Generator().manual_seed(707 + prompt_len)
    prompt_ids = torch.randint(3, 96, (1, prompt_len), generator=gen)
    verify_ids = torch.randint(3, 96, (1, 5), generator=gen)
    next_id = torch.randint(3, 96, (1, 1), generator=gen)

    with torch.no_grad():
        with scoped_circular_swa(False):
            c_ref = _make_cache(cache_kind, model.config, max_cache_len=prompt_len + 16)
            _ = model(input_ids=prompt_ids, cache=c_ref, use_cache=True, logits_to_keep=1)
            v_ref = model(input_ids=verify_ids, cache=c_ref, use_cache=True).logits
            n_ref = model(input_ids=next_id, cache=c_ref, use_cache=True, logits_to_keep=1).logits

        with scoped_circular_swa(True, triton_attn=False, compiled=True):
            c_circ = _make_cache(cache_kind, model.config, max_cache_len=prompt_len + 16)
            _ = model(input_ids=prompt_ids, cache=c_circ, use_cache=True, logits_to_keep=1)
            v_circ = model(input_ids=verify_ids, cache=c_circ, use_cache=True).logits
            n_circ = model(input_ids=next_id, cache=c_circ, use_cache=True, logits_to_keep=1).logits

    assert float((v_circ - v_ref).abs().max().item()) < 1e-5
    assert float((n_circ - n_ref).abs().max().item()) < 1e-5


def test_circular_swa_q5_mask_skip_and_disable_on_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``q_len=5`` skips 4D mask on CUDA circular cache, and respects ``disable_circular_swa_on_cache``."""
    apply_inkling2_patches()
    install_circular_swa_patches()
    W = 16
    model = _build_tiny_inkling2_loop(sliding_window=W, seed=909)
    prompt_ids = torch.randint(3, 96, (1, W + 4))

    for var in (ALL_PROMOTED_ENV_VAR, "HALO_FUSED_CIRCULAR_SWA", "HALO_FUSED_CIRCULAR_SWA_COMPILED"):
        monkeypatch.delenv(var, raising=False)

    with scoped_circular_swa(None), torch.no_grad():
        cache = StaticCache(config=model.config, max_cache_len=W + 24)
        _ = model(input_ids=prompt_ids, cache=cache, use_cache=True, logits_to_keep=1)
        assert is_circular_cache(cache) is True

        fake_q5 = torch.randn(1, 5, model.config.hidden_size)
        pos5 = torch.arange(W + 4, W + 9, dtype=torch.long).unsqueeze(0)
        # Active circular cache + CUDA -> returns attention_mask (None) without allocating 4D mask!
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
            m_skip = mu.create_sliding_window_causal_mask(
                config=model.config, inputs_embeds=fake_q5, attention_mask=None, cache=cache, position_ids=pos5
            )
        assert m_skip is None

        # After disable_circular_swa_on_cache (e.g. Theseus StaticCacheRollbackManager), must build 4D mask!
        disable_circular_swa_on_cache(cache)
        assert is_circular_cache(cache) is False
        m_lin = mu.create_sliding_window_causal_mask(
            config=model.config,
            inputs_embeds=fake_q5,
            attention_mask=None,
            cache=cache,
            position_ids=pos5,
        )
        assert m_lin is not None and m_lin.ndim == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
