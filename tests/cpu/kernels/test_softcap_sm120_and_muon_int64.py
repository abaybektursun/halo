#!/usr/bin/env python
"""Verify SM120 shared-memory tile guards in ``softcap_linear_ce`` and int64 indexing / non-contiguous grads in Muon."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.softcap_linear_ce import (
    _dh_tile_config,
    _dw_tile_config,
    _fwd_tile_config,
    _pred_gemm_dh_kernel,
    _pred_gemm_dw_kernel,
    _pred_gemm_fwd_u_kernel,
)
from halo.optimizers import muon
from halo.optimizers.muon import _momentum_nesterov_kernel, _weight_decay_update_kernel, build_muon_optimizer
from tests.common.repo import probe_findings

_SM120_SMEM_CEILING_BYTES = 99 * 1024
_MUON_INTERP_MARKER = "MUON_INT64_INTERP_FINDINGS:"
_MUON_INTERP_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.optimizers.muon import _momentum_nesterov_kernel, _weight_decay_update_kernel

findings = []
n = 135
block_size = 64
grid = ((n + block_size - 1) // block_size,)
torch.manual_seed(7)
m = torch.randn(n, dtype=torch.bfloat16)
g = torch.randn(n, dtype=torch.bfloat16)
u = torch.empty_like(m)
skip_zero = torch.zeros((), dtype=torch.bool)

m_ref = (0.95 * m.float() + g.float()).to(torch.bfloat16)
u_ref = (0.95 * m_ref.float() + g.float()).to(torch.bfloat16)
_momentum_nesterov_kernel[grid](
    m, g, u, 0.95, n, skip_zero, HAS_SKIP=False, NESTEROV=True, BLOCK_SIZE=block_size
)
if not torch.allclose(m.float(), m_ref.float(), atol=1e-2, rtol=1e-2):
    findings.append("momentum update diverged from reference")
if not torch.allclose(u.float(), u_ref.float(), atol=1e-2, rtol=1e-2):
    findings.append("nesterov update diverged from reference")

m_nonest = m.clone()
u_nonest = torch.empty_like(m)
m_nonest_ref = (0.95 * m_nonest.float() + g.float()).to(torch.bfloat16)
_momentum_nesterov_kernel[grid](
    m_nonest, g, u_nonest, 0.95, n, skip_zero, HAS_SKIP=False, NESTEROV=False, BLOCK_SIZE=block_size
)
if not torch.equal(u_nonest, m_nonest) or not torch.allclose(m_nonest.float(), m_nonest_ref.float(), atol=1e-2, rtol=1e-2):
    findings.append("non-nesterov momentum update diverged from reference")

p = torch.randn(n, dtype=torch.bfloat16)
p_copy = p.clone()
p_ref = (p.float() * 0.99 - u.float()).to(torch.bfloat16)
_weight_decay_update_kernel[grid](
    p, u, 0.99, n, 12345, skip_zero, HAS_SKIP=False, BLOCK_SIZE=block_size
)
_weight_decay_update_kernel[grid](
    p_copy, u, 0.99, n, 12345, skip_zero, HAS_SKIP=False, BLOCK_SIZE=block_size
)
if not torch.equal(p, p_copy):
    findings.append("weight decay SR kernel was non-deterministic for identical seed")
if not torch.allclose(p.float(), p_ref.float(), atol=5e-2, rtol=5e-2):
    findings.append("weight decay update diverged from reference")

print({_MUON_INTERP_MARKER!r} + "|".join(findings))
"""


def _estimated_tile_smem_bytes(bm: int, bn: int, bk: int, ns: int, use_ieee: bool) -> int:
    elem_bytes = 4 if use_ieee else 2
    return ns * (bm + bn) * bk * elem_bytes


@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize(
    ("n_rows", "vocab_size", "hidden_dim", "use_ieee"),
    [
        (2048, 131072, 4096, False),
        (1024, 32768, 1024, False),
        (2048, 128, 256, False),
        (512, 64, 64, False),
        (2048, 131072, 4096, True),
    ],
)
def test_softcap_sm120_tile_configs_fit_within_99kib_smem(
    cc: tuple[int, int], n_rows: int, vocab_size: int, hidden_dim: int, use_ieee: bool
) -> None:
    fwd_cfg = _fwd_tile_config(n_rows, vocab_size, hidden_dim, cc, use_ieee)
    dh_cfg = _dh_tile_config(n_rows, vocab_size, hidden_dim, cc, use_ieee)
    dw_cfg = _dw_tile_config(vocab_size, hidden_dim, cc, use_ieee)

    for label, (bm, bn, bk, _nw, ns) in (
        ("fwd", fwd_cfg),
        ("dh", dh_cfg[:5]),
        ("dw", dw_cfg),
    ):
        est = _estimated_tile_smem_bytes(bm, bn, bk, ns, use_ieee)
        assert est <= _SM120_SMEM_CEILING_BYTES, (
            f"{label} config {(bm, bn, bk, ns)} on cc={cc} needs ~{est} B > {_SM120_SMEM_CEILING_BYTES} B"
        )

    if not use_ieee and hidden_dim >= 256 and vocab_size >= 128:
        assert fwd_cfg == (64, 128, 64, 4, 2)
        assert dh_cfg[:5] == (64, 128, 64, 8, 2)
        assert dw_cfg == (64, 64, 64, 8, 2)


@pytest.mark.parametrize("cc", [(9, 0), (10, 0), (10, 3)])
def test_softcap_datacenter_hopper_blackwell_configs_preserved(cc: tuple[int, int]) -> None:
    assert _fwd_tile_config(2048, 131072, 4096, cc, False) == (128, 128, 64, 8, 3)
    assert _fwd_tile_config(1024, 131072, 4096, cc, False) == (64, 256, 64, 8, 3)
    assert _fwd_tile_config(2048, 4096, 512, cc, False) == (64, 128, 64, 4, 3)
    assert _dh_tile_config(2048, 131072, 4096, cc, False)[:5] == (64, 128, 64, 8, 3)
    assert _dh_tile_config(1024, 131072, 4096, cc, False)[:5] == (64, 128, 64, 8, 3)
    assert _dw_tile_config(131072, 4096, cc, False) == (64, 128, 64, 8, 3)


@pytest.mark.parametrize("cc", [(8, 0), (8, 9)])
def test_softcap_ampere_ada_configs_preserved(cc: tuple[int, int]) -> None:
    assert _fwd_tile_config(2048, 131072, 4096, cc, False) == (64, 128, 32, 4, 3)
    assert _dh_tile_config(2048, 131072, 4096, cc, False)[:5] == (64, 128, 32, 4, 2)
    assert _dw_tile_config(131072, 4096, cc, False) == (64, 128, 32, 4, 3)


def test_softcap_sm120_triton_compile_stays_under_99kib_smem() -> None:
    target = GPUTarget("cuda", 120, 32)

    bm_f, bn_f, bk_f, nw_f, ns_f = _fwd_tile_config(2048, 131072, 4096, (12, 0), False)
    c_fwd = triton.compile(
        ASTSource(
            fn=_pred_gemm_fwd_u_kernel,
            signature={
                "h_ptr": "*bf16",
                "w_ptr": "*bf16",
                "b_ptr": "*fp32",
                "u_ptr": "*bf16",
                "n_act_ptr": "*i32",
                "m_offset": "i32",
                "M_chunk": "i32",
                "V": "i32",
                "stride_hm": "i64",
                "stride_hh": "i64",
                "stride_wv": "i64",
                "stride_wh": "i64",
                "stride_um": "i64",
                "stride_un": "i64",
            },
            constexprs={
                "H": 4096,
                "HAS_BIAS": False,
                "EVEN_K": True,
                "USE_IEEE": False,
                "BM": bm_f,
                "BN": bn_f,
                "BK": bk_f,
                "GROUP_M": 8,
            },
        ),
        target=target,
        options={"num_warps": nw_f, "num_stages": ns_f},
    )
    assert c_fwd.metadata.shared <= _SM120_SMEM_CEILING_BYTES

    bm_h, bn_h, bk_h, nw_h, ns_h, split_k = _dh_tile_config(2048, 131072, 4096, (12, 0), False)
    c_dh = triton.compile(
        ASTSource(
            fn=_pred_gemm_dh_kernel,
            signature={
                "a_ptr": "*bf16",
                "b_ptr": "*bf16",
                "c_ptr": "*fp32",
                "n_act_ptr": "*i32",
                "m_offset": "i32",
                "M_chunk": "i32",
                "K_in": "i32",
                "stride_am": "i64",
                "stride_ak": "i64",
                "stride_bk": "i64",
                "stride_bn": "i64",
                "stride_ck": "i64",
                "stride_cm": "i64",
                "stride_cn": "i64",
            },
            constexprs={
                "N_out": 4096,
                "USE_IEEE": False,
                "SPLIT_K": split_k,
                "BM": bm_h,
                "BN": bn_h,
                "BK": bk_h,
                "GROUP_M": 8,
            },
        ),
        target=target,
        options={"num_warps": nw_h, "num_stages": ns_h},
    )
    assert c_dh.metadata.shared <= _SM120_SMEM_CEILING_BYTES

    bv_w, bh_w, bk_w, nw_w, ns_w = _dw_tile_config(131072, 4096, (12, 0), False)
    c_dw = triton.compile(
        ASTSource(
            fn=_pred_gemm_dw_kernel,
            signature={
                "a_ptr": "*bf16",
                "b_ptr": "*bf16",
                "c_ptr": "*fp32",
                "n_act_ptr": "*i32",
                "m_offset": "i32",
                "M_chunk": "i32",
                "V_out": "i32",
                "stride_am": "i64",
                "stride_av": "i64",
                "stride_bm": "i64",
                "stride_bh": "i64",
                "stride_cv": "i64",
                "stride_ch": "i64",
            },
            constexprs={
                "H_out": 4096,
                "ACCUMULATE": False,
                "USE_IEEE": False,
                "BV": bv_w,
                "BH": bh_w,
                "BK": bk_w,
                "GROUP_V": 8,
            },
        ),
        target=target,
        options={"num_warps": nw_w, "num_stages": ns_w},
    )
    assert c_dw.metadata.shared <= _SM120_SMEM_CEILING_BYTES


def test_muon_kernels_use_int64_offsets_in_ttir_and_interpreter() -> None:
    target = GPUTarget("cuda", 120, 32)
    for has_skip in (False, True):
        c_mom = triton.compile(
            ASTSource(
                fn=_momentum_nesterov_kernel,
                signature={
                    "m_ptr": "*bf16",
                    "g_ptr": "*bf16",
                    "u_ptr": "*bf16",
                    "momentum_val": "fp32",
                    "n_elements": "i64",
                    "skip_ptr": "*i1",
                },
                constexprs={"HAS_SKIP": has_skip, "NESTEROV": True, "BLOCK_SIZE": 1024},
            ),
            target=target,
        )
        assert "tensor<1024xi64>" in c_mom.asm["ttir"]

        c_wd = triton.compile(
            ASTSource(
                fn=_weight_decay_update_kernel,
                signature={
                    "p_ptr": "*bf16",
                    "u_ptr": "*bf16",
                    "decay_factor": "fp32",
                    "n_elements": "i64",
                    "seed": "i32",
                    "skip_ptr": "*i1",
                },
                constexprs={"HAS_SKIP": has_skip, "BLOCK_SIZE": 1024},
            ),
            target=target,
        )
        assert "tensor<1024xi64>" in c_wd.asm["ttir"]

    findings = probe_findings(_MUON_INTERP_PROBE, _MUON_INTERP_MARKER)
    assert not findings, "\n".join(findings)


def test_muon_nesterov_updates_accepts_non_contiguous_grad(monkeypatch) -> None:
    model = nn.Linear(16, 8, bias=False, dtype=torch.bfloat16)
    opt = build_muon_optimizer(model, ns_use_kernels=False)
    p = model.weight
    opt.state[p]["momentum"] = torch.zeros_like(p)

    captured_grads: list[torch.Tensor] = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            def _launch(m_flat, g_flat, u_flat, momentum_val, _n, _skip, *, HAS_SKIP, NESTEROV, BLOCK_SIZE):
                assert g_flat.is_contiguous() and g_flat.ndim == 1
                captured_grads.append(g_flat.clone())
                m_new = momentum_val * m_flat.float() + g_flat.float()
                m_flat.copy_(m_new.to(torch.bfloat16))
                u_val = (momentum_val * m_new + g_flat.float()) if NESTEROV else m_new
                u_flat.copy_(u_val.to(torch.bfloat16))

            return _launch

    monkeypatch.setattr(muon, "_momentum_nesterov_kernel", _FakeKernel())

    torch.manual_seed(0)
    non_contig_grad = torch.randn(16, 8, dtype=torch.bfloat16).t()
    assert non_contig_grad.shape == p.shape
    assert not non_contig_grad.is_contiguous()

    p.grad = non_contig_grad
    updates_non_contig = opt._nesterov_updates([p], momentum=0.95, nesterov=True, skip=None)
    m_non_contig = opt.state[p]["momentum"].clone()

    opt.state[p]["momentum"].zero_()
    p.grad = non_contig_grad.contiguous()
    updates_contig = opt._nesterov_updates([p], momentum=0.95, nesterov=True, skip=None)
    m_contig = opt.state[p]["momentum"].clone()

    assert len(captured_grads) == 2
    assert torch.equal(captured_grads[0], captured_grads[1])
    assert torch.equal(updates_non_contig[0], updates_contig[0])
    assert torch.equal(m_non_contig, m_contig)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
