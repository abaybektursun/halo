#!/usr/bin/env python
"""Exact forward + backward numerical parity tests for the fused Triton ``chunked_head_logprobs`` kernels
under ``TRITON_INTERPRET=1`` on CPU (1D/2D targets, temperature, logit_scale, softcap, bias, entropy, low_rank,
non-pow2 & degenerate shapes, bf16/fp16/fp32)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from halo.kernels import head_logprobs

_TRITON_PARITY_SCRIPT = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import torch
import halo.kernels.head_logprobs as hl

hl.SEQ_TILE = 8
hl.VOCAB_TILE = 32
hl._COMPILED_DEVICE_TYPES = frozenset()


def run_case(
    rows,
    vocab,
    hidden_dim,
    dtype,
    *,
    temperature=1.0,
    logit_scale=None,
    softcap=None,
    has_bias=False,
    trainable_bias=True,
    compute_entropy=False,
    multi_m=0,
    with_low_rank=False,
    extreme_logits=False,
    seed=0,
):
    g = torch.Generator().manual_seed(seed)
    scale_h = 8.0 if extreme_logits else 0.5
    h0 = (torch.randn(rows, hidden_dim, generator=g) * scale_h).to(dtype)
    w0 = (torch.randn(vocab, hidden_dim, generator=g) * 0.4).to(dtype)
    b0 = (torch.randn(vocab, generator=g) * 0.2).to(dtype) if has_bias else None

    if multi_m > 0:
        targets = torch.randint(0, vocab, (rows, multi_m), generator=g, dtype=torch.int64)
        if rows >= 2 and multi_m >= 2:
            targets[0, 1] = targets[0, 0]  # duplicate target in same row
            targets[-1, -1] = -1  # masked candidate
        if rows >= 3:
            targets[rows // 2, :] = -1  # fully masked row
        upstream = torch.randn(rows, multi_m, generator=g, dtype=torch.float32)
        upstream_masked = upstream.clone()
        upstream_masked[targets < 0] = float("nan")  # NaN on masked slots must never leak
    else:
        targets = torch.randint(0, vocab, (rows,), generator=g, dtype=torch.int64)
        if rows >= 3:
            targets[::3] = -100  # ignore_index
        upstream = torch.randn(rows, generator=g, dtype=torch.float32)
        upstream_masked = upstream

    if with_low_rank:
        rank = 4
        lr_in0 = (torch.randn(rows, hidden_dim, generator=g) * 0.3).to(dtype)
        lr_down0 = (torch.randn(rank, hidden_dim, generator=g) * 0.2).to(dtype)
        lr_up0 = (torch.randn(vocab, rank, generator=g) * 0.2).to(dtype)

    def exec_path(use_triton):
        hl._ALLOW_TRITON_ON_CPU_FOR_TESTS = use_triton
        h = h0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        b = None
        if b0 is not None:
            b = b0.clone().requires_grad_(trainable_bias)
        low_rank = ()
        lr_leaves = []
        if with_low_rank:
            li = lr_in0.clone().requires_grad_(True)
            ld = lr_down0.clone().requires_grad_(True)
            lu = lr_up0.clone().requires_grad_(True)
            low_rank = (hl.LowRankDelta(li, ld, lu, 0.5),)
            lr_leaves = [li, ld, lu]

        logps, ent = hl.chunked_head_logprobs(
            h,
            w,
            targets,
            b,
            temperature,
            logit_scale=logit_scale,
            softcap=softcap,
            compute_entropy=compute_entropy,
            low_rank=low_rank,
        )
        if multi_m > 0:
            loss = (torch.where(targets >= 0, logps, 0.0) * upstream_masked).sum()
        else:
            loss = (logps * upstream_masked).sum()
        loss.backward()
        grads = [h.grad, w.grad, (b.grad if (b is not None and trainable_bias) else None), *[x.grad for x in lr_leaves]]
        return logps.detach(), (None if ent is None else ent.detach()), grads

    ref_logps, ref_ent, ref_grads = exec_path(False)
    got_logps, got_ent, got_grads = exec_path(True)

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2

    if multi_m > 0:
        assert torch.equal(got_logps == float("-inf"), targets < 0), "masked candidates must be -inf"
        valid = targets >= 0
        torch.testing.assert_close(got_logps[valid], ref_logps[valid], atol=atol, rtol=rtol)
    else:
        torch.testing.assert_close(got_logps, ref_logps, atol=atol, rtol=rtol)

    if compute_entropy:
        torch.testing.assert_close(got_ent, ref_ent, atol=atol, rtol=rtol)
    else:
        assert got_ent is None

    for idx, (g_t, r_t) in enumerate(zip(got_grads, ref_grads, strict=True)):
        if r_t is None:
            assert g_t is None
            continue
        assert torch.isfinite(g_t).all(), f"non-finite grad at index {idx}"
        torch.testing.assert_close(g_t.float(), r_t.float(), atol=atol, rtol=rtol)


# 1. Plain fp32 / bf16 / fp16 with non-pow2 shapes and degenerate R=1 / W=1 trailing tiles
run_case(19, 101, 16, torch.float32, seed=1)
run_case(17, 97, 16, torch.bfloat16, seed=2)
run_case(13, 65, 16, torch.float16, seed=3)
run_case(1, 33, 8, torch.float32, seed=4)
run_case(9, 1, 8, torch.float32, seed=5)

# 2. Temperature + logit_scale + softcap + bias (trainable & frozen) + entropy
run_case(15, 79, 16, torch.float32, temperature=0.7, logit_scale=2.5, softcap=2.0, has_bias=True, compute_entropy=True, seed=6)
run_case(15, 79, 16, torch.bfloat16, temperature=0.8, logit_scale=1.5, softcap=3.0, has_bias=True, compute_entropy=True, seed=7)
run_case(11, 70, 16, torch.bfloat16, temperature=1.2, has_bias=True, trainable_bias=False, compute_entropy=True, seed=8)

# 3. Extreme logits under softcap (tests overflow-free tanh and sech^2)
run_case(10, 67, 16, torch.float32, temperature=0.9, softcap=30.0, extreme_logits=True, compute_entropy=True, seed=9)

# 4. 2D multi-target candidates with duplicate IDs, masked slots, and NaN upstream on masked slots
run_case(11, 75, 16, torch.float32, temperature=0.7, logit_scale=2.0, softcap=3.0, has_bias=True, compute_entropy=True, multi_m=5, seed=10)
run_case(11, 75, 16, torch.bfloat16, temperature=1.0, has_bias=False, compute_entropy=False, multi_m=4, seed=11)

# 5. Low-rank LoRA delta path
run_case(13, 71, 16, torch.float32, temperature=0.85, has_bias=True, compute_entropy=True, with_low_rank=True, seed=12)

print("HEAD_LOGPROBS_TRITON_PARITY_OK")
"""


def test_triton_head_logprobs_exact_parity_interpreted():
    """Run all fused Triton ``chunked_head_logprobs`` F+B parity cases under ``TRITON_INTERPRET=1``."""
    env = {**os.environ, "TRITON_INTERPRET": "1", "OMP_NUM_THREADS": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _TRITON_PARITY_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"TRITON_INTERPRET parity failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "HEAD_LOGPROBS_TRITON_PARITY_OK" in proc.stdout


def test_fused_chunked_head_logprobs_env_opt_out(monkeypatch):
    raw = torch.zeros((4, 32), dtype=torch.float32)
    targets = torch.zeros((4,), dtype=torch.int64)
    monkeypatch.setattr(head_logprobs, "_ALLOW_TRITON_ON_CPU_FOR_TESTS", True)
    monkeypatch.setenv("HALO_FUSED_CHUNKED_HEAD_LOGPROBS", "1")
    assert head_logprobs.can_use_triton_head_logprobs(raw, targets)
    monkeypatch.setenv("HALO_FUSED_CHUNKED_HEAD_LOGPROBS", "0")
    assert not head_logprobs.can_use_triton_head_logprobs(raw, targets)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
