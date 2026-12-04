#!/usr/bin/env python
"""CPU contract, warmup, specialization-invariance, and Ozaki math tests for ``triton_mamba2_ssd`` and Nemotron-H
dispatch: support guards, packed ``seq_idx`` mapping, ``D.dtype`` mixed-precision warmup, ``do_not_specialize`` cache
invariance, and extreme-range two-slice prescaling."""

from __future__ import annotations

import math

import pytest
import torch
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

import halo.env as halo_env
import halo.kernels.triton_mamba2_ssd as ssd_mod
import halo.models.families.nemotron_h as nemotron_h
from halo.kernels.triton_mamba2_ssd import (
    _normalize_seq_idx,
    mamba2_ssd_enabled,
    mamba2_ssd_supported,
    position_ids_to_seq_idx,
)
from halo.models.families.nemotron_h import (
    _document_chunk_scan,
    _grouped_chunk_scan,
    apply_nemotron_h_patches,
    nemotron_ssd_layouts,
    warm_nemotron_ssd,
)
from tests.common.models import TINY_NEMOTRON_H_CONFIG

try:
    from triton.backends.compiler import GPUTarget
    from triton.compiler import make_backend
    from triton.runtime.jit import create_function_from_signature
except ImportError:
    GPUTarget = None
    make_backend = None
    create_function_from_signature = None


def test_position_ids_to_seq_idx_tracks_document_resets():
    position_ids = torch.tensor(
        [
            [0, 1, 2, 0, 1, 0, 1, 2],
            [0, 1, 2, 3, 4, 0, 1, 2],
        ],
        dtype=torch.long,
    )
    seq_idx = position_ids_to_seq_idx(position_ids)
    assert seq_idx.dtype == torch.int32
    assert seq_idx.tolist() == [
        [0, 0, 0, 1, 1, 2, 2, 2],
        [0, 0, 0, 0, 0, 1, 1, 1],
    ]


def test_normalize_seq_idx_maps_arbitrary_and_single_token_segments():
    raw = torch.tensor([[5, 5, 2, 2, 5, 5], [7, 7, 7, 1, 1, 0]], dtype=torch.int64)
    norm = _normalize_seq_idx(raw)
    assert norm.dtype == torch.int32
    assert norm.is_contiguous()
    assert norm.tolist() == [[0, 0, 1, 1, 2, 2], [0, 0, 0, 1, 1, 2]]
    single = _normalize_seq_idx(torch.tensor([[9]], dtype=torch.int32))
    assert single.tolist() == [[0]]


def test_mamba2_ssd_supported_validates_device_dtype_and_geometry():
    batch, seq_len, heads, groups, head_dim, state_size, chunk_size = 2, 128, 8, 2, 64, 64, 128
    x = torch.randn(batch, seq_len, heads, head_dim, dtype=torch.bfloat16)
    dt = torch.randn(batch, seq_len, heads, dtype=torch.bfloat16)
    A = -torch.ones(heads, dtype=torch.float32)
    B = torch.randn(batch, seq_len, groups, state_size, dtype=torch.bfloat16)
    C = torch.randn(batch, seq_len, groups, state_size, dtype=torch.bfloat16)

    # CPU tensors cleanly fall back rather than claiming Triton support.
    assert mamba2_ssd_supported(x, dt, A, B, C, chunk_size) is False

    # Unsupported dtypes (fp64) are also rejected even if device checks were satisfied.
    class _FakeCudaTensor:
        def __init__(self, shape, dtype, device="cuda:0"):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = device
            self.is_cuda = True

    fx = _FakeCudaTensor((batch, seq_len, heads, head_dim), torch.bfloat16)
    fdt = _FakeCudaTensor((batch, seq_len, heads), torch.bfloat16)
    fA = _FakeCudaTensor((heads,), torch.float32)
    fB = _FakeCudaTensor((batch, seq_len, groups, state_size), torch.bfloat16)
    fC = _FakeCudaTensor((batch, seq_len, groups, state_size), torch.bfloat16)
    fD = _FakeCudaTensor((heads,), torch.float32)
    assert mamba2_ssd_supported(fx, fdt, fA, fB, fC, chunk_size, D=fD) is True
    assert mamba2_ssd_supported(fx, fdt, _FakeCudaTensor((heads,), torch.float64), fB, fC, chunk_size) is False
    assert mamba2_ssd_supported(fx, fdt, fA, fB, fC, chunk_size, D=_FakeCudaTensor((heads,), torch.float64)) is False
    assert (
        mamba2_ssd_supported(fx, fdt, fA, fB, fC, chunk_size, D=_FakeCudaTensor((heads,), torch.bfloat16, "cuda:1"))
        is False
    )


def test_mamba2_ssd_enabled_reads_env_flag():
    assert mamba2_ssd_enabled() is True
    with halo_env.env_pinned("HALO_MAMBA2_SSD", "0"):
        assert mamba2_ssd_enabled() is False
    with halo_env.env_pinned("HALO_MAMBA2_SSD", "1"):
        assert mamba2_ssd_enabled() is True


def test_document_chunk_scan_falls_back_on_cpu_and_refuses_packed_states():
    apply_nemotron_h_patches()
    torch.manual_seed(0)
    batch, seq_len, heads, groups, head_dim, state_size, chunk_size = 1, 24, 8, 2, 16, 16, 8
    x = torch.randn(batch, seq_len, heads, head_dim, dtype=torch.bfloat16, requires_grad=True)
    dt = torch.randn(batch, seq_len, heads, dtype=torch.bfloat16, requires_grad=True)
    A = -0.2 * torch.ones(heads, dtype=torch.float32, requires_grad=True)
    B = torch.randn(batch, seq_len, groups, state_size, dtype=torch.bfloat16, requires_grad=True)
    C = torch.randn(batch, seq_len, groups, state_size, dtype=torch.bfloat16, requires_grad=True)
    D = torch.ones(heads, dtype=torch.bfloat16, requires_grad=True)
    dt_bias = torch.zeros(heads, dtype=torch.bfloat16, requires_grad=True)

    ref, _ = _grouped_chunk_scan(x, dt, A, B, C, chunk_size, D, dt_bias, None, True, (0.0, float("inf")))
    with halo_env.env_pinned("HALO_MAMBA2_SSD", "0"):
        out_off = _document_chunk_scan(
            x, dt, A, B, C, chunk_size, D, dt_bias, None, True, (0.0, float("inf")), False
        )
    out_on = _document_chunk_scan(
        x, dt, A, B, C, chunk_size, D, dt_bias, None, True, (0.0, float("inf")), False
    )
    assert torch.equal(out_off, ref)
    assert torch.equal(out_on, ref)

    seq_idx = torch.tensor([[0] * 10 + [1] * 14], dtype=torch.int32)
    h0 = torch.zeros(batch, heads, head_dim, state_size)
    with pytest.raises(ValueError, match="several documents"):
        _document_chunk_scan(
            x, dt, A, B, C, chunk_size, D, dt_bias, h0, True, (0.0, float("inf")), False, seq_idx=seq_idx
        )


def test_warm_nemotron_ssd_is_safe_on_cpu_mixer():
    mixer = nemotron_modeling.NemotronHMamba2Mixer(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG), layer_idx=0)
    warm_nemotron_ssd(mixer)


def test_warm_nemotron_ssd_uses_conv1d_dtype_not_d_dtype_and_propagates_param_dtypes(monkeypatch):
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    mixer_a = nemotron_modeling.NemotronHMamba2Mixer(cfg, layer_idx=0).to(torch.bfloat16)
    mixer_b = nemotron_modeling.NemotronHMamba2Mixer(cfg, layer_idx=0).to(torch.bfloat16)
    # Mixed precision: D and dt_bias remain fp32 while conv1d/in_proj activations run in bf16.
    for mixer in (mixer_a, mixer_b):
        mixer.D.data = mixer.D.data.float()
        mixer.dt_bias.data = mixer.dt_bias.data.float()
    model = torch.nn.ModuleList([mixer_a, mixer_b])

    layouts = nemotron_ssd_layouts(model)
    assert layouts == {
        (
            torch.device("cpu"),
            torch.bfloat16,
            torch.float32,
            torch.float32,
            mixer_a.num_heads,
            mixer_a.n_groups,
            mixer_a.head_dim,
            mixer_a.ssm_state_size,
            mixer_a.chunk_size,
        )
    }

    cuda0 = torch.device("cuda", 0)
    calls: list[tuple] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        nemotron_h, "nemotron_ssd_layouts", lambda _m: {(cuda0, *layout[1:]) for layout in layouts}
    )
    monkeypatch.setattr(
        nemotron_h,
        "warm_mamba2_ssd_kernels",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    warm_nemotron_ssd(model)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (
        cuda0,
        torch.bfloat16,
        mixer_a.num_heads,
        mixer_a.n_groups,
        mixer_a.head_dim,
        mixer_a.ssm_state_size,
        mixer_a.chunk_size,
    )
    assert kwargs == {
        "has_d": True,
        "has_dt_bias": True,
        "d_dtype": torch.float32,
        "dt_bias_dtype": torch.float32,
    }

    with halo_env.env_pinned("HALO_MAMBA2_SSD", "0"):
        warm_nemotron_ssd(model)
    assert len(calls) == 1


def test_triton_ssd_kernels_keep_identical_specialization_across_seq_lens():
    if ssd_mod.triton is None or GPUTarget is None:
        pytest.skip("Triton is not installed in this environment")

    backend = make_backend(GPUTarget("cuda", 90, 32))

    class _FakeCudaBuf:
        def __init__(self, shape, dtype, strides=None, ptr=0x10000):
            self.shape = shape
            self.dtype = dtype
            self._ptr = ptr
            if strides is None:
                acc = 1
                rev = []
                for dim in reversed(shape):
                    rev.append(acc)
                    acc *= dim
                strides = tuple(reversed(rev))
            self._strides = strides

        def data_ptr(self):
            return self._ptr

        def stride(self, dim):
            return self._strides[dim]

    for name in (
        "_k1_chunk_state",
        "_k2_state_passing",
        "_k3_chunk_scan",
        "_k4_bwd_local",
        "_k5_costate_passing",
        "_k6a_chunk_bwd_dx_da",
        "_k6c_chunk_bwd_db",
        "_k6b_chunk_bwd_dc",
    ):
        obj = getattr(ssd_mod, name)
        jit_fn = obj.fn if isinstance(obj, ssd_mod.triton.runtime.Autotuner) else obj
        dns = {p.name for p in jit_fn.params if p.do_not_specialize}
        assert "Q" in dns, f"{name} must not specialize Q"
        if any(p.name == "S" for p in jit_fn.params):
            assert "S" in dns, f"{name} must not specialize S"

    H, G, P, N, C, conv_dim, proj_dim = 64, 8, 64, 128, 128, 6144, 10304
    Hg, NH, two_halves, PN = H // G, N // 2, True, P * N

    def _bind_all(batch: int, S: int, use_mixer_strides: bool, has_seq: bool):
        Q = math.ceil(S / C)
        xt = conv_dim if use_mixer_strides else H * P
        bt = conv_dim if use_mixer_strides else G * N
        dtt = proj_dim if use_mixer_strides else H
        x = _FakeCudaBuf((batch, S, H, P), torch.bfloat16, (S * xt, xt, P, 1))
        dt = _FakeCudaBuf((batch, S, H), torch.bfloat16, (S * dtt, dtt, 1))
        B = _FakeCudaBuf((batch, S, G, N), torch.bfloat16, (S * bt, bt, N, 1))
        Ct = _FakeCudaBuf((batch, S, G, N), torch.bfloat16, (S * bt, bt, N, 1))
        A = _FakeCudaBuf((H,), torch.float32)
        D = _FakeCudaBuf((H,), torch.bfloat16)
        dt_bias = _FakeCudaBuf((H,), torch.bfloat16)
        hb = _FakeCudaBuf((batch, Q, H, P, N), torch.float32)
        lin = _FakeCudaBuf((batch, Q, H, P, N), torch.float32)
        ws = _FakeCudaBuf((3, batch, Q, H, C), torch.float32)
        deltas = _FakeCudaBuf((batch, Q, H), torch.float32)
        y = _FakeCudaBuf((batch, S, H, P), torch.float32)
        ybar = _FakeCudaBuf((batch, S, H, P), torch.float32)
        dx = _FakeCudaBuf((batch, S, H, P), torch.bfloat16)
        ddt = _FakeCudaBuf((batch, S, H), torch.bfloat16)
        dB = _FakeCudaBuf((batch, S, G, N), torch.bfloat16)
        dC = _FakeCudaBuf((batch, S, G, N), torch.bfloat16)
        dA_p = _FakeCudaBuf((batch, Q, H), torch.float32)
        seq = _FakeCudaBuf((batch, S), torch.int32) if has_seq else deltas
        sb, st = (seq.stride(0), seq.stride(1)) if has_seq else (0, 0)
        dummy4 = _FakeCudaBuf((1, 1, 1, 1), torch.float32)

        def _spec(kname, *args, **kwargs):
            obj = getattr(ssd_mod, kname)
            jit_fn = obj.fn if isinstance(obj, ssd_mod.triton.runtime.Autotuner) else obj
            binder = create_function_from_signature(jit_fn.signature, jit_fn.params, backend)
            _, spec, _ = binder(*args, **kwargs)
            return tuple(spec)

        return {
            "_k1": _spec(
                "_k1_chunk_state",
                x, dt, dt_bias, A, B, seq, hb, ws, deltas, S, Q, Hg,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                dt.stride(0), dt.stride(1), dt.stride(2),
                B.stride(0), B.stride(1), B.stride(2), B.stride(3),
                sb, st,
                hb.stride(0), hb.stride(1), hb.stride(2), hb.stride(3), hb.stride(4),
                ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
                deltas.stride(0), deltas.stride(1), deltas.stride(2),
                0.0, float("inf"),
                HAS_DT_BIAS=True, DT_SOFTPLUS=True, HAS_SEQ_IDX=has_seq, H0_IS_NONE=True,
                SLICE_MODE=2, XBC_2SLICE=False, SEG_GUARD=True, C=C, P=P, N=N, BK=64,
            ),
            "_k2": _spec(
                "_k2_state_passing",
                hb, deltas, dummy4, dummy4, Q, H, PN,
                hb.stride(0), hb.stride(1), hb.stride(2), 1,
                deltas.stride(0), deltas.stride(1), deltas.stride(2),
                0, 0, 1, 0, 0, 1,
                HAS_H0=False, WRITE_HFIN=False, BLOCK_PN=1024,
            ),
            "_k3": _spec(
                "_k3_chunk_scan",
                x, B, Ct, D, seq, hb, ws, y, S, Q, Hg,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                B.stride(0), B.stride(1), B.stride(2), B.stride(3),
                Ct.stride(0), Ct.stride(1), Ct.stride(2), Ct.stride(3),
                sb, st,
                hb.stride(0), hb.stride(1), hb.stride(2), hb.stride(3), hb.stride(4),
                ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
                y.stride(0), y.stride(1), y.stride(2), y.stride(3),
                HAS_D=True, HAS_SEQ_IDX=has_seq, H0_IS_NONE=True, SLICE_MODE=2,
                XBC_2SLICE=False, SEG_GUARD=True, C=C, HALF_C=C // 2, P=P, N=N,
            ),
            "_k4": _spec(
                "_k4_bwd_local",
                ybar, dt, dt_bias, A, Ct, seq, lin, ws, deltas, S, Q, Hg,
                ybar.stride(0), ybar.stride(1), ybar.stride(2), ybar.stride(3),
                dt.stride(0), dt.stride(1), dt.stride(2),
                Ct.stride(0), Ct.stride(1), Ct.stride(2), Ct.stride(3),
                sb, st,
                lin.stride(0), lin.stride(1), lin.stride(2), lin.stride(3), lin.stride(4),
                ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
                deltas.stride(0), deltas.stride(1), deltas.stride(2),
                0.0, float("inf"),
                HAS_DT_BIAS=True, DT_SOFTPLUS=True, HAS_SEQ_IDX=has_seq, H0_IS_NONE=True,
                SLICE_MODE=2, XBC_2SLICE=False, SEG_GUARD=True, C=C, P=P, N=N, BK=64,
            ),
            "_k5": _spec(
                "_k5_costate_passing",
                lin, deltas, dummy4, dummy4, Q, H, PN,
                lin.stride(0), lin.stride(1), lin.stride(2), 1,
                deltas.stride(0), deltas.stride(1), deltas.stride(2),
                0, 0, 1, 0, 0, 1,
                HAS_HFIN_BAR=False, WRITE_DH0=False, BLOCK_PN=1024,
            ),
            "_k6a": _spec(
                "_k6a_chunk_bwd_dx_da",
                x, dt, dt_bias, A, B, Ct, D, seq, ybar, hb, lin, ws, deltas,
                dx, ddt, dA_p, dA_p, dA_p, S, Q, Hg,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                dt.stride(0), dt.stride(1), dt.stride(2),
                B.stride(0), B.stride(1), B.stride(2), B.stride(3),
                Ct.stride(0), Ct.stride(1), Ct.stride(2), Ct.stride(3),
                sb, st,
                ybar.stride(0), ybar.stride(1), ybar.stride(2), ybar.stride(3),
                hb.stride(0), hb.stride(1), hb.stride(2), hb.stride(3), hb.stride(4),
                lin.stride(0), lin.stride(1), lin.stride(2), lin.stride(3), lin.stride(4),
                ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
                deltas.stride(0), deltas.stride(1), deltas.stride(2),
                dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3),
                ddt.stride(0), ddt.stride(1), ddt.stride(2),
                dA_p.stride(0), dA_p.stride(1), dA_p.stride(2),
                0.0, float("inf"),
                HAS_D=True, HAS_DT_BIAS=True, DT_SOFTPLUS=True, HAS_SEQ_IDX=has_seq, H0_IS_NONE=True,
                SLICE_MODE=2, YBAR_2SLICE=True, XBC_2SLICE=False, C=C, P=P, N=N, NH=NH, TWO_HALVES=two_halves,
                BN_BWD=32,
            ),
            "_k6c": _spec(
                "_k6c_chunk_bwd_db",
                x, Ct, seq, ybar, lin, ws, dB, S, Q, Hg,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                Ct.stride(0), Ct.stride(1), Ct.stride(2), Ct.stride(3),
                sb, st,
                ybar.stride(0), ybar.stride(1), ybar.stride(2), ybar.stride(3),
                lin.stride(0), lin.stride(1), lin.stride(2), lin.stride(3), lin.stride(4),
                ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
                dB.stride(0), dB.stride(1), dB.stride(2), dB.stride(3),
                HAS_SEQ_IDX=has_seq, SLICE_MODE=2, YBAR_2SLICE=True, XBC_2SLICE=False,
                C=C, P=P, N=N, NH=NH, TWO_HALVES=two_halves, BN_BWD=32,
            ),
            "_k6b": _spec(
                "_k6b_chunk_bwd_dc",
                x, B, seq, ybar, hb, ws, dC, S, Q, Hg,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                B.stride(0), B.stride(1), B.stride(2), B.stride(3),
                sb, st,
                ybar.stride(0), ybar.stride(1), ybar.stride(2), ybar.stride(3),
                hb.stride(0), hb.stride(1), hb.stride(2), hb.stride(3), hb.stride(4),
                ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
                dC.stride(0), dC.stride(1), dC.stride(2), dC.stride(3),
                HAS_SEQ_IDX=has_seq, H0_IS_NONE=True, SLICE_MODE=2, YBAR_2SLICE=True, XBC_2SLICE=False,
                SEG_GUARD=True, C=C, HALF_C=C // 2, P=P, N=N, NH=NH, TWO_HALVES=two_halves,
            ),
        }

    for has_seq in (False, True):
        warm_specs = _bind_all(1, 2 * C, False, has_seq)
        for batch, S in ((1, 1), (1, 1000), (1, 1024), (1, 8192), (6, 8192), (1, 32768)):
            assert _bind_all(batch, S, True, has_seq) == warm_specs


def test_ozaki_two_slice_prescaling_handles_extreme_dynamic_ranges():
    def _prescale(mat: torch.Tensor):
        mx = mat.abs().max(dim=1).values
        need_shift = (mx > 0.0) & (mx < 8.673617379884035e-19)
        s1_inv = torch.where(need_shift, 18446744073709551616.0, 1.0)
        s1_fwd = torch.where(need_shift, 5.421010862427522e-20, 1.0)
        mx1 = mx * s1_inv
        bexp = (mx1.view(torch.int32) >> 23) & 0xFF
        s2_inv = torch.where(mx1 > 0.0, (293 - bexp) << 23, 0x3F800000).to(torch.int32).view(torch.float32)
        s2_fwd = torch.where(mx1 > 0.0, (bexp - 39) << 23, 0x3F800000).to(torch.int32).view(torch.float32)
        scaled = (mat * s1_inv[:, None]) * s2_inv[:, None]
        hi = scaled.to(torch.bfloat16)
        lo = (scaled - hi.float()).to(torch.bfloat16)
        return hi, lo, s1_fwd, s2_fwd

    torch.manual_seed(0)
    base_a = torch.randn(16, 64) / 4.0
    base_b = torch.randn(64, 16) / 4.0
    for scale_a, scale_b in (
        (1.0, 1.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (2.0**-149, 2.0**125),
        (2.0**125, 2.0**-149),
        (2.0**90, 2.0**-90),
        (2.0**-90, 2.0**90),
        (2.0**-60, 2.0**-60),
        (2.0**60, 2.0**60),
    ):
        a = (base_a * scale_a).float()
        b = (base_b * scale_b).float()
        ref = (a.double() @ b.double()).float()
        ah, al, sa1, sa2 = _prescale(a)
        bh_t, bl_t, sb1, sb2 = _prescale(b.T)
        dot = ah.float() @ bl_t.T.float() + al.float() @ bh_t.T.float() + ah.float() @ bh_t.T.float()
        s_lo = torch.minimum(sa2[:, None], sb2[None, :])
        s_hi = torch.maximum(sa2[:, None], sb2[None, :])
        out = (((dot * s_lo) * s_hi) * sa1[:, None]) * sb1[None, :]
        assert torch.isfinite(out).all()
        rel = ((out - ref).abs().max() / ref.abs().max().clamp_min(1e-45)).item()
        assert rel < 1e-5


def test_triton_ssd_backward_materializes_none_ybar_for_final_state_only(monkeypatch):
    seen: dict[str, torch.Tensor | None] = {}

    def _fake_fwd(x, *_args, **_kwargs):
        return (
            torch.zeros(x.shape, dtype=torch.float32),
            torch.zeros(x.shape[0], x.shape[2], x.shape[3], 16, dtype=torch.float32),
            torch.zeros(x.shape[0], 1, x.shape[2], x.shape[3], 16, dtype=torch.float32),
        )

    def _fake_bwd(ybar, hfin_bar, x, dt, A, B, C, D, dt_bias, *_args, **_kwargs):
        seen["ybar"] = ybar
        seen["hfin_bar"] = hfin_bar
        return (
            torch.zeros_like(x),
            torch.zeros_like(dt),
            torch.zeros_like(A),
            torch.zeros_like(B),
            torch.zeros_like(C),
            None,
            None,
            None,
        )

    monkeypatch.setattr(ssd_mod, "_run_ssd_forward", _fake_fwd)
    monkeypatch.setattr(ssd_mod, "_run_ssd_backward", _fake_bwd)
    x = torch.zeros(1, 8, 4, 16, requires_grad=True)
    dt = torch.zeros(1, 8, 4, requires_grad=True)
    A = -torch.ones(4, requires_grad=True)
    B = torch.zeros(1, 8, 2, 16, requires_grad=True)
    C = torch.zeros(1, 8, 2, 16, requires_grad=True)
    _, hfin = ssd_mod._TritonSegSSDFn.apply(
        x, dt, A, B, C, None, None, None, None, 64, True, (0.0, float("inf")), 2, True, True, True
    )
    hfin.sum().backward()
    assert seen["ybar"] is not None
    assert seen["ybar"].shape == x.shape and seen["ybar"].dtype == torch.float32
    assert torch.equal(seen["ybar"], torch.zeros_like(x))
    assert seen["hfin_bar"] is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
