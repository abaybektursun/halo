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

"""CPU + ``TRITON_INTERPRET=1`` + offline SM90 ptxas tests for cross-model Halo Kernels #25–#26:
- K25: ``HALO_FUSED_GLM5_DSA_INDEXER_SCORES`` (``halo.kernels.glm5_dsa_indexer_scores``)
- K26: ``HALO_FUSED_MTP_DRAFT_ACCEPTANCE`` (``halo.kernels.mtp_draft_acceptance``)
"""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import triton
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextIndexer
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import (
    fused_profile,
)
from halo.kernels import (
    glm5_dsa_indexer_scores as k25_mod,
)
from halo.kernels import (
    mtp_draft_acceptance as k26_mod,
)
from halo.kernels.fused_profile import ALL_PROMOTED_ENV_VAR
from halo.models.attention import dsa_indexer, tree_sparse
from halo.models.mtp.acceptance import score_drafts
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.common.trees import randomize_indexer_pools

_K25_K26_FLAGS = (
    "HALO_FUSED_GLM5_DSA_INDEXER_SCORES",
    "HALO_FUSED_MTP_DRAFT_ACCEPTANCE",
)


class _FakeDTensor(torch.Tensor):
    """Minimal torch.Tensor subclass mimicking DTensor for plain-CUDA fallback guard tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data.detach(), require_grad=data.requires_grad)


def test_k25_k26_registry_and_runtime_all_promoted_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    for flag in _K25_K26_FLAGS:
        monkeypatch.delenv(flag, raising=False)

    assert len(fused_profile.FUSED_KERNEL_SPECS) == 27
    assert len(fused_profile.DEFAULT_ON_FUSED_KERNEL_FLAGS) == 26
    assert len(fused_profile.OPT_IN_FUSED_KERNEL_FLAGS) == 1
    for flag in _K25_K26_FLAGS:
        spec = fused_profile.get_fused_kernel_spec(flag)
        assert spec.default_on is True
        assert spec.read_at_import is False

    enabled_fns = {
        "HALO_FUSED_GLM5_DSA_INDEXER_SCORES": k25_mod.fused_glm5_dsa_indexer_scores_enabled,
        "HALO_FUSED_MTP_DRAFT_ACCEPTANCE": k26_mod.fused_mtp_draft_acceptance_enabled,
    }
    for flag, fn in enabled_fns.items():
        assert fn() is True, f"{flag} should default to enabled"

    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    status_off = fused_profile.fused_profile_status()
    assert sum(1 for v in status_off.values() if v) == 0
    for flag, fn in enabled_fns.items():
        assert fn() is False, f"{flag} should disable at runtime when HALO_FUSED_ALL_PROMOTED=0"

    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "1")
    status_on = fused_profile.fused_profile_status()
    assert sum(1 for v in status_on.values() if v) == 27
    for flag, fn in enabled_fns.items():
        assert fn() is True

    monkeypatch.setenv("HALO_FUSED_GLM5_DSA_INDEXER_SCORES", "0")
    assert k25_mod.fused_glm5_dsa_indexer_scores_enabled() is False
    assert k26_mod.fused_mtp_draft_acceptance_enabled() is True


def test_k25_k26_ast_zero_atomics_and_do_not_specialize() -> None:
    for mod in (k25_mod, k26_mod):
        src = inspect.getsource(mod)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("atomic_"):
                raise AssertionError(f"{mod.__name__} uses forbidden atomic op: tl.{node.attr}")

    for fn in (k25_mod._dsa_indexer_scores_kernel, k26_mod._mtp_acceptance_kernel):
        dns = set(fn.do_not_specialize)
        assert dns, f"{fn.__name__} missing do_not_specialize"
        constexpr_names = {p.name for p in fn.params if p.is_constexpr}
        assert not (dns & constexpr_names), f"{fn.__name__} overlaps constexpr in do_not_specialize"


def test_k25_k26_sm90_ptxas_zero_spill() -> None:
    """Offline SM90 ptxas-blackwell check: 0 B stack frame, 0 B spill stores, 0 B spill loads across K25 & K26."""
    target = GPUTarget("cuda", 90, 32)
    ptxas_bin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas-blackwell"
    assert ptxas_bin.is_file(), f"ptxas-blackwell not found at {ptxas_bin}"

    configs = []
    for ptr_ty in ("*bf16", "*fp16", "*fp32"):
        block_p = 64 if ptr_ty == "*fp32" else 128
        configs.append(
            (
                k25_mod._dsa_indexer_scores_kernel,
                {
                    "query_ptr": ptr_ty,
                    "pool_keys_ptr": ptr_ty,
                    "weights_ptr": "*fp32",
                    "visible_ptr": "*u8",
                    "out_ptr": "*fp32",
                    "Q": "i32",
                    "P": "i32",
                    "H": "i32",
                    "D": "i32",
                    "stride_qq": "i64",
                    "stride_qh": "i64",
                    "stride_qd": "i64",
                    "stride_kp": "i64",
                    "stride_kd": "i64",
                    "stride_wq": "i64",
                    "stride_wh": "i64",
                    "stride_vq": "i64",
                    "stride_vp": "i64",
                    "stride_oq": "i64",
                    "stride_op": "i64",
                    "scale": "fp32",
                    "fmin_val": "fp32",
                },
                {"BLOCK_P": block_p, "BLOCK_H": 32, "BLOCK_D": 128},
                {"num_warps": 4, "num_stages": 2},
            )
        )
        configs.append(
            (
                k26_mod._mtp_acceptance_kernel,
                {
                    "lt_ptr": ptr_ty,
                    "ld_ptr": ptr_ty,
                    "target_ids_ptr": "*i64",
                    "out_accepted_ptr": "*fp32",
                    "out_top1_prob_ptr": "*fp32",
                    "out_top1_exact_ptr": "*u8",
                    "M": "i32",
                    "V": "i32",
                    "stride_tm": "i64",
                    "stride_tv": "i64",
                    "stride_dm": "i64",
                    "stride_dv": "i64",
                    "stride_tid": "i64",
                },
                {"BLOCK_V": 4096},
                {"num_warps": 8, "num_stages": 3},
            )
        )

    for fn, sig, consts, opts in configs:
        compiled = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts),
            target=target,
            options=opts,
        )
        assert compiled.asm.get("ptx")
        with (
            tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as ptx_f,
            tempfile.NamedTemporaryFile(suffix=".cubin") as cubin_f,
        ):
            ptx_f.write(compiled.asm["ptx"])
            ptx_f.flush()
            proc = subprocess.run(
                [str(ptxas_bin), "-arch=sm_90a", "-v", ptx_f.name, "-o", cubin_f.name],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            assert Path(cubin_f.name).stat().st_size > 0
            assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in proc.stderr, (
                f"{fn.__name__} ({sig}, {consts}) spilled:\n{proc.stderr}"
            )


def test_k25_k26_dtensor_empty_d_gt_128_and_compile_fallback_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    for flag in _K25_K26_FLAGS:
        monkeypatch.delenv(flag, raising=False)

    fake_dt = _FakeDTensor(torch.randn(2, 4, 16))
    assert k25_mod._is_plain_cuda_tensor(fake_dt) is False
    assert k26_mod._is_plain_cuda_tensor(fake_dt) is False

    def _plain_only(t: torch.Tensor) -> bool:
        return type(t) is torch.Tensor or (type(t) is nn.Parameter and type(t.data) is torch.Tensor)

    monkeypatch.setattr(k25_mod, "_is_plain_cuda_tensor", _plain_only)
    monkeypatch.setattr(k26_mod, "_is_plain_cuda_tensor", _plain_only)

    # K25: plain, DTensor, empty Q/P, D > 128, requires_grad under grad_enabled
    q = torch.randn(4, 8, 64)
    pk = torch.randn(10, 64)
    w = torch.randn(4, 8)
    vis = torch.ones(4, 10, dtype=torch.bool)
    assert k25_mod.can_use_triton_glm5_dsa_indexer_scores(q, pk, w, vis) is True
    assert k25_mod.can_use_triton_glm5_dsa_indexer_scores(_FakeDTensor(q), pk, w, vis) is False
    assert k25_mod.can_use_triton_glm5_dsa_indexer_scores(q, _FakeDTensor(pk), w, vis) is False
    assert k25_mod.can_use_triton_glm5_dsa_indexer_scores(q, pk, _FakeDTensor(w), vis) is False
    assert k25_mod.can_use_triton_glm5_dsa_indexer_scores(q, pk, w, _FakeDTensor(vis)) is False

    # Empty Q or P falls back cleanly
    assert (
        k25_mod.can_use_triton_glm5_dsa_indexer_scores(
            torch.empty(0, 8, 64), pk, torch.empty(0, 8), torch.empty(0, 10, dtype=torch.bool)
        )
        is False
    )
    assert (
        k25_mod.can_use_triton_glm5_dsa_indexer_scores(q, torch.empty(0, 64), w, torch.empty(4, 0, dtype=torch.bool))
        is False
    )
    out_empty_q = k25_mod.fused_glm5_dsa_indexer_scores(
        torch.empty(0, 8, 64), pk, torch.empty(0, 8), torch.empty(0, 10, dtype=torch.bool), 0.125
    )
    assert out_empty_q.shape == (0, 10) and out_empty_q.dtype == torch.float32
    out_empty_p = k25_mod.fused_glm5_dsa_indexer_scores(
        q, torch.empty(0, 64), w, torch.empty(4, 0, dtype=torch.bool), 0.125
    )
    assert out_empty_p.shape == (4, 0) and out_empty_p.dtype == torch.float32

    # D > 128 single-pass fast-path guard falls back cleanly to exact eager
    q_wide = torch.randn(4, 8, 192)
    pk_wide = torch.randn(10, 192)
    assert k25_mod.can_use_triton_glm5_dsa_indexer_scores(q_wide, pk_wide, w, vis) is False
    ref_wide = k25_mod.eager_glm5_dsa_indexer_scores(q_wide, pk_wide, w, vis, 192.0**-0.5)
    got_wide = k25_mod.fused_glm5_dsa_indexer_scores(q_wide, pk_wide, w, vis, 192.0**-0.5)
    assert torch.equal(got_wide, ref_wide)

    # Grad-enabled input falls back to eager so autograd is preserved
    q_grad = q.clone().requires_grad_(True)
    with torch.enable_grad():
        assert k25_mod.can_use_triton_glm5_dsa_indexer_scores(q_grad, pk, w, vis) is False
        out_grad = k25_mod.fused_glm5_dsa_indexer_scores(q_grad, pk, w, vis, 0.125)
        assert out_grad.requires_grad is True

    # K26: plain, DTensor, empty M/V, float64, grad-enabled
    lt = torch.randn(6, 32)
    ld = torch.randn(6, 32)
    tids = torch.randint(0, 32, (6,))
    assert k26_mod.can_use_triton_mtp_draft_acceptance(lt, ld, tids) is True
    assert k26_mod.can_use_triton_mtp_draft_acceptance(_FakeDTensor(lt), ld, tids) is False
    assert k26_mod.can_use_triton_mtp_draft_acceptance(lt, _FakeDTensor(ld), tids) is False
    assert k26_mod.can_use_triton_mtp_draft_acceptance(lt, ld, _FakeDTensor(tids)) is False
    assert (
        k26_mod.can_use_triton_mtp_draft_acceptance(
            torch.empty(0, 32), torch.empty(0, 32), torch.empty(0, dtype=torch.long)
        )
        is False
    )
    assert k26_mod.can_use_triton_mtp_draft_acceptance(lt.double(), ld.double(), tids) is False
    a0, g0, e0 = k26_mod.fused_mtp_draft_acceptance(
        torch.empty(0, 32), torch.empty(0, 32), torch.empty(0, dtype=torch.long)
    )
    assert a0.shape == (0,) and g0.shape == (0,) and e0.shape == (0,) and e0.dtype == torch.bool

    lt_grad = lt.clone().requires_grad_(True)
    with torch.enable_grad():
        assert k26_mod.can_use_triton_mtp_draft_acceptance(lt_grad, ld, tids) is False

    # torch.compiler.is_compiling() disables both
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert k25_mod.can_use_triton_glm5_dsa_indexer_scores(q, pk, w, vis) is False
    assert k26_mod.can_use_triton_mtp_draft_acceptance(lt, ld, tids) is False


def test_drop_in_production_caller_wiring_and_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    def _plain_only(t: torch.Tensor) -> bool:
        return type(t) is torch.Tensor or (type(t) is nn.Parameter and type(t.data) is torch.Tensor)

    monkeypatch.setattr(k25_mod, "_is_plain_cuda_tensor", _plain_only)
    monkeypatch.setattr(k26_mod, "_is_plain_cuda_tensor", _plain_only)
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    for flag in _K25_K26_FLAGS:
        monkeypatch.delenv(flag, raising=False)

    # 1. K25 -> halo.models.attention.dsa_indexer & halo.models.attention.tree_sparse
    torch.manual_seed(0)
    overrides = {"index_n_heads": 8, "index_topk": 8, "index_kpool": 4, "index_kpool_always_select_tail": True}
    model = tiny_family_model(TINY_MOE_FAMILIES["glm5_next"], overrides=overrides).eval()
    randomize_indexer_pools(model)
    attn = next(m for m in model.modules() if isinstance(getattr(m, "indexer", None), Glm5NextTextIndexer))
    indexer = attn.indexer

    seq_len = 41
    hidden = torch.randn(2, seq_len, attn.hidden_size)
    mask = torch.arange(seq_len)[None, :] < torch.tensor([[seq_len], [23]])
    with torch.no_grad():
        q_resid = attn.q_a_layernorm(attn.q_a_proj(hidden))

    # Eager baseline with flag=0
    monkeypatch.setenv("HALO_FUSED_GLM5_DSA_INDEXER_SCORES", "0")
    ref_dsa = dsa_indexer.select_keys_in_query_chunks(indexer, hidden, q_resid, mask)

    # Fused spy enabled on dsa_indexer
    dsa_hits: list[tuple[int, int, int, int]] = []

    def _spy_k25(query, pool_keys, weights, visible, scale):
        dsa_hits.append((*query.shape, pool_keys.shape[0]))
        return k25_mod.eager_glm5_dsa_indexer_scores(query, pool_keys, weights, visible, scale)

    monkeypatch.delenv("HALO_FUSED_GLM5_DSA_INDEXER_SCORES", raising=False)
    monkeypatch.setattr(dsa_indexer, "fused_glm5_dsa_indexer_scores", _spy_k25)
    got_dsa = dsa_indexer.select_keys_in_query_chunks(indexer, hidden, q_resid, mask)
    assert len(dsa_hits) >= 2
    assert torch.equal(got_dsa, ref_dsa)

    # Fused spy enabled on tree_sparse.tree_key_selection
    pos = torch.arange(seq_len)
    links = {
        "predecessor": torch.cat([torch.tensor([-1]), torch.arange(seq_len - 1)]),
        "position": pos,
        "tree_start": torch.zeros(seq_len, dtype=torch.long),
        "subtree_end": torch.full((seq_len,), seq_len, dtype=torch.long),
    }
    monkeypatch.setenv("HALO_FUSED_GLM5_DSA_INDEXER_SCORES", "0")
    ref_tree = tree_sparse.tree_key_selection(indexer, hidden[:1], q_resid[:1], dict(links))

    tree_hits: list[tuple[int, int, int, int]] = []

    def _spy_tree_k25(query, pool_keys, weights, visible, scale):
        tree_hits.append((*query.shape, pool_keys.shape[0]))
        return k25_mod.eager_glm5_dsa_indexer_scores(query, pool_keys, weights, visible, scale)

    monkeypatch.delenv("HALO_FUSED_GLM5_DSA_INDEXER_SCORES", raising=False)
    monkeypatch.setattr(tree_sparse, "fused_glm5_dsa_indexer_scores", _spy_tree_k25)
    got_tree = tree_sparse.tree_key_selection(indexer, hidden[:1], q_resid[:1], dict(links))
    assert len(tree_hits) >= 1
    assert torch.equal(got_tree, ref_tree)

    # 2. K26 -> halo.models.mtp.acceptance.score_drafts
    import halo.models.mtp.acceptance as mtp_acc  # noqa: PLC0415

    gen = torch.Generator().manual_seed(7)
    lt = torch.randn(11, 29, generator=gen)
    ld = torch.randn(11, 29, generator=gen)
    targets = torch.randint(0, 29, (11,), generator=gen)

    monkeypatch.setenv("HALO_FUSED_MTP_DRAFT_ACCEPTANCE", "0")
    ref_mtp = score_drafts(lambda rows: rows, lt, ld, targets, chunk_rows=4)

    mtp_hits: list[tuple[int, int]] = []

    def _spy_k26(logits_target, logits_draft, target_ids):
        mtp_hits.append(tuple(logits_target.shape))
        return k26_mod.eager_mtp_draft_acceptance(logits_target, logits_draft, target_ids)

    monkeypatch.delenv("HALO_FUSED_MTP_DRAFT_ACCEPTANCE", raising=False)
    monkeypatch.setattr(mtp_acc, "fused_mtp_draft_acceptance", _spy_k26)
    got_mtp = score_drafts(lambda rows: rows, lt, ld, targets, chunk_rows=4)
    assert mtp_hits == [(4, 29), (4, 29), (3, 29)]
    for a, b in zip(got_mtp, ref_mtp, strict=True):
        assert float(a) == pytest.approx(float(b), abs=1e-6)


_INTERP_PROBE = """
import torch
from halo.kernels import glm5_dsa_indexer_scores as k25
from halo.kernels import mtp_draft_acceptance as k26

torch.manual_seed(1234)

# ---- Kernel #25: GLM-5 DSA Indexer Scores (FP32 & FP16 under CPU TRITON_INTERPRET) ----
# Note: Triton 3.9 CPU-interpret create_dot supports fp32/fp16 (bf16 verified via SM90 ptxas + GPU).
for dtype, atol in ((torch.float32, 1e-4), (torch.float16, 2e-2)):
    for Q, P, H, D in ((7, 19, 8, 32), (11, 149, 37, 73), (5, 256, 32, 128)):
        q = torch.randn(Q, H, D, dtype=dtype) * 0.5
        pk = torch.randn(P, D, dtype=dtype) * 0.5
        w = torch.randn(Q, H, dtype=torch.float32) * (H ** -0.5)
        # Include an all-False row (exercises hoisted tl.max(vis) == 0 fast-exit) and partial rows
        vis = torch.rand(Q, P) > 0.45
        vis[0, :] = False
        if P > 128:
            vis[1, :128] = False  # first tile fully masked, second tile partially visible
        scale = float(D ** -0.5)

        ref = k25.eager_glm5_dsa_indexer_scores(q, pk, w, vis, scale)
        got = k25._launch_triton_glm5_dsa_indexer_scores(q, pk, w, vis, scale)
        assert got.shape == ref.shape == (Q, P)
        assert got.dtype == torch.float32
        fmin = float(torch.finfo(torch.float32).min)
        assert torch.all(got[~vis] == fmin), f"Invisible entry mismatch for {(dtype, Q, P, H, D)}"
        if vis.any():
            torch.testing.assert_close(got[vis], ref[vis], rtol=atol, atol=atol)

    # Non-contiguous visible & query views
    q_nc = torch.randn(6, 16, 48, dtype=dtype)[::2, ::2, :]
    pk_nc = torch.randn(20, 48, dtype=dtype)
    w_nc = torch.randn(6, 16, dtype=torch.float32)[::2, ::2]
    vis_nc = (torch.rand(20, 3) > 0.3).T  # transposed non-contiguous bool
    ref_nc = k25.eager_glm5_dsa_indexer_scores(q_nc, pk_nc, w_nc, vis_nc, 48.0**-0.5)
    got_nc = k25._launch_triton_glm5_dsa_indexer_scores(q_nc, pk_nc, w_nc, vis_nc, 48.0**-0.5)
    assert torch.all(got_nc[~vis_nc] == float(torch.finfo(torch.float32).min))
    torch.testing.assert_close(got_nc[vis_nc], ref_nc[vis_nc], rtol=atol, atol=atol)

# ---- Kernel #26: MTP Draft Acceptance (FP32, FP16, BF16; small V & multi-tile V > 4096) ----
for dtype, atol in ((torch.float32, 1e-5), (torch.float16, 2e-3), (torch.bfloat16, 5e-3)):
    for M, V in ((5, 17), (4, 5003)):
        lt = torch.randn(M, V, dtype=dtype)
        ld = torch.randn(M, V, dtype=dtype)
        # Force a tie on row 0 across early/late positions to check tie-break-left semantics
        ld[0, :] = -1.0
        ld[0, 3] = 2.0
        ld[0, V - 1] = 2.0
        tids = torch.randint(0, V, (M,), dtype=torch.long)
        tids[0] = 3

        ref_acc, ref_top1, ref_exact = k26.eager_mtp_draft_acceptance(lt, ld, tids)
        got_acc, got_top1, got_exact = k26._launch_triton_mtp_draft_acceptance(lt, ld, tids)
        assert got_acc.shape == (M,) and got_acc.dtype == torch.float32
        assert got_top1.shape == (M,) and got_top1.dtype == torch.float32
        assert got_exact.shape == (M,) and got_exact.dtype == torch.bool
        torch.testing.assert_close(got_acc, ref_acc, rtol=atol, atol=atol)
        torch.testing.assert_close(got_top1, ref_top1, rtol=atol, atol=atol)
        assert torch.equal(got_exact, ref_exact)

# Non-contiguous row slice check for K26
lt_nc = torch.randn(6, 128, dtype=torch.float32)[::2]
ld_nc = torch.randn(6, 128, dtype=torch.float32)[::2]
tids_nc = torch.randint(0, 128, (6,), dtype=torch.long)[::2]
ra, rt, re = k26.eager_mtp_draft_acceptance(lt_nc, ld_nc, tids_nc)
ga, gt, ge = k26._launch_triton_mtp_draft_acceptance(lt_nc, ld_nc, tids_nc)
torch.testing.assert_close(ga, ra, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(gt, rt, rtol=1e-5, atol=1e-5)
assert torch.equal(ge, re)

print("CROSS_MODEL_K25_K26_INTERP_OK")
"""


def test_k25_k26_triton_interpreter_parity() -> None:
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "CROSS_MODEL_K25_K26_INTERP_OK" in proc.stdout, (
        f"K25–K26 interpreter parity failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
