#!/usr/bin/env python
"""CPU parity, opt-in env toggle, dispatch, and Triton-interpreter tests for
``halo.kernels.qsa_block_scores_select`` and its wiring in
``halo.models.families.qwen4_exp.sparse_attention``."""

import os
import subprocess
import sys

import pytest
import torch

import halo.models.families.qwen4_exp.sparse_attention as qsa_mod
from halo.kernels.qsa_block_scores_select import (
    _can_use_triton_qsa_block_scores,
    eager_qsa_block_scores_select,
    fused_qsa_block_scores_enabled,
    fused_qsa_block_scores_select,
)
from halo.models.families.qwen4_exp.sparse_attention import _select_tile


@pytest.mark.parametrize("blocks,block_topk", [(4, 8), (8, 8), (24, 8), (40, 4)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_fallback_parity_with_select_tile(blocks, block_topk, dtype):
    torch.manual_seed(blocks * 17 + block_topk)
    tile, heads, head_dim = 12, 8, 32
    queries = torch.randn(tile, heads, head_dim, dtype=dtype)
    pooled = torch.randn(blocks + 5, head_dim, dtype=dtype)
    complete = torch.linspace(0, blocks, steps=tile).to(torch.int64)

    ref_sel, ref_tied = _select_tile(queries, pooled, complete, blocks, block_topk)
    got_sel, got_tied = fused_qsa_block_scores_select(queries, pooled, complete, blocks, block_topk)

    assert torch.equal(got_sel, ref_sel)
    assert torch.equal(got_tied, ref_tied)


def test_env_flag_defaults_on_and_opt_out(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_QSA_BLOCK_SCORES", raising=False)
    assert fused_qsa_block_scores_enabled() is True
    monkeypatch.setenv("HALO_FUSED_QSA_BLOCK_SCORES", "0")
    assert fused_qsa_block_scores_enabled() is False
    monkeypatch.delenv("HALO_FUSED_QSA_BLOCK_SCORES", raising=False)
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "0")
    assert fused_qsa_block_scores_enabled() is False
    monkeypatch.setenv("HALO_FUSED_QSA_BLOCK_SCORES", "1")
    assert fused_qsa_block_scores_enabled() is True


def test_empty_queries_and_requires_grad_guard():
    q = torch.empty((0, 4, 16), dtype=torch.bfloat16)
    p = torch.randn((16, 16), dtype=torch.bfloat16)
    c = torch.empty((0,), dtype=torch.int64)
    sel, tied = fused_qsa_block_scores_select(q, p, c, blocks=16, block_topk=4)
    assert sel.shape == (0, 4) and tied.shape == (0,)
    assert not _can_use_triton_qsa_block_scores(q, p, c, blocks=16, block_topk=4)


class _FakeCudaProxy:
    is_cuda = True

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor


def test_select_tile_dispatch_and_opt_in(monkeypatch):
    torch.manual_seed(13)
    queries = torch.randn(6, 4, 16, dtype=torch.bfloat16)
    pooled = torch.randn(20, 16, dtype=torch.bfloat16)
    complete = torch.tensor([0, 2, 4, 8, 12, 16], dtype=torch.int64)
    q_cuda = _FakeCudaProxy(queries)

    calls = []

    def spy_fused(q, p, c, blocks, block_topk):
        calls.append((blocks, block_topk))
        return eager_qsa_block_scores_select(q.tensor, p, c, blocks, block_topk)

    monkeypatch.setattr(qsa_mod, "fused_qsa_block_scores_select", spy_fused)

    # Explicit opt-out stays eager.
    monkeypatch.setenv("HALO_FUSED_QSA_BLOCK_SCORES", "0")
    sel_off, tied_off = _select_tile(queries, pooled, complete, blocks=16, block_topk=4)
    ref_sel, ref_tied = eager_qsa_block_scores_select(queries, pooled, complete, blocks=16, block_topk=4)
    assert torch.equal(sel_off, ref_sel) and torch.equal(tied_off, ref_tied)
    assert calls == []

    # Default on routes CUDA queries to fused_qsa_block_scores_select.
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_QSA_BLOCK_SCORES", raising=False)
    sel_on, tied_on = _select_tile(q_cuda, pooled, complete, blocks=16, block_topk=4)
    assert torch.equal(sel_on, ref_sel) and torch.equal(tied_on, ref_tied)
    assert calls == [(16, 4)]


_INTERP_PROBE = """
import torch
from halo.kernels import qsa_block_scores_select as qsa

torch.manual_seed(99)

# 1. Dense path (blocks <= block_topk).
q_dense = torch.randn(6, 4, 16, dtype=torch.float32)
p_dense = torch.randn(10, 16, dtype=torch.float32)
c_dense = torch.tensor([0, 1, 3, 5, 6, 6], dtype=torch.int64)
ref_s, ref_t = qsa.eager_qsa_block_scores_select(q_dense, p_dense, c_dense, blocks=6, block_topk=8)
tri_s, tri_t = qsa._launch_triton_qsa_block_scores_select(q_dense, p_dense, c_dense, blocks=6, block_topk=8)
assert torch.equal(tri_s, ref_s), f"Dense mismatch: {tri_s} vs {ref_s}"
assert torch.equal(tri_t, ref_t), f"Dense tie mismatch: {tri_t} vs {ref_t}"

# 2. Fused path across fp32 and fp16, non-pow2 shapes, pooled.shape[0] > blocks, and mixed complete counts.
# (Triton's CPU interpreter mis-handles bf16 tl.dot as raw uint16 ints; bf16 is verified on CPU eager + CUDA GPU.)
for dtype in (torch.float32, torch.float16):
    for heads, dim, blocks, topk in [(6, 20, 22, 4), (8, 32, 40, 8)]:
        q = torch.randn(7, heads, dim, dtype=dtype)
        p = torch.randn(blocks + 7, dim, dtype=dtype)
        c = torch.tensor([0, 1, topk, topk + 1, blocks // 2, blocks - 1, blocks], dtype=torch.int64)
        ref_s, ref_t = qsa.eager_qsa_block_scores_select(q, p, c, blocks=blocks, block_topk=topk)
        tri_s, tri_t = qsa._launch_triton_qsa_block_scores_select(q, p, c, blocks=blocks, block_topk=topk)
        assert torch.equal(tri_s, ref_s), f"Fused sel mismatch ({dtype}, {heads},{dim},{blocks},{topk})"
        assert torch.equal(tri_t, ref_t), f"Fused tie mismatch ({dtype}, {heads},{dim},{blocks},{topk})"

# 3. Exact tie detection at cutoff (identical pooled rows produce exact score ties -> tied=True).
# For tied rows, _compute_selection rescores via _rescore_like_transformers; Triton breaks ties deterministically
# by smallest block index (0..k-1) while flagging tied=True identically to eager.
q_tie = torch.ones(3, 4, 16, dtype=torch.float32)
p_tie = torch.ones(20, 16, dtype=torch.float32)
c_tie = torch.tensor([2, 4, 12], dtype=torch.int64)
ref_s, ref_t = qsa.eager_qsa_block_scores_select(q_tie, p_tie, c_tie, blocks=18, block_topk=4)
tri_s, tri_t = qsa._launch_triton_qsa_block_scores_select(q_tie, p_tie, c_tie, blocks=18, block_topk=4)
assert torch.equal(tri_s[:2], ref_s[:2])
assert tri_s[2].tolist() == [0, 1, 2, 3]
assert torch.equal(tri_t, ref_t)
assert tri_t.tolist() == [False, False, True]

# 4. Empty queries path.
q_e = torch.empty((0, 4, 16), dtype=torch.float32)
c_e = torch.empty((0,), dtype=torch.int64)
tri_s, tri_t = qsa._launch_triton_qsa_block_scores_select(q_e, p_tie, c_e, blocks=18, block_topk=4)
assert tri_s.shape == (0, 4) and tri_t.shape == (0,)

print("QSA_INTERP_OK")
"""


def test_triton_kernel_matches_reference_under_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "QSA_INTERP_OK" in proc.stdout, (
        f"Triton interpreter check failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
