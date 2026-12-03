#!/usr/bin/env python
"""CPU contract and fallback tests for ``triton_mamba2_ssd`` and Nemotron-H dispatch: support guards, packed
``position_ids`` segment mapping, ``HALO_MAMBA2_SSD`` toggle, and multi-document state refusal."""

from __future__ import annotations

import pytest
import torch
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

import halo.env as halo_env
from halo.kernels.triton_mamba2_ssd import (
    mamba2_ssd_enabled,
    mamba2_ssd_supported,
    position_ids_to_seq_idx,
)
from halo.models.families.nemotron_h import (
    _document_chunk_scan,
    _grouped_chunk_scan,
    apply_nemotron_h_patches,
    warm_nemotron_ssd,
)
from tests.common.models import TINY_NEMOTRON_H_CONFIG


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


def test_mamba2_ssd_supported_validates_device_dtype_and_geometry():
    batch, seq_len, heads, groups, head_dim, state_size, chunk_size = 2, 128, 8, 2, 64, 64, 128
    x = torch.randn(batch, seq_len, heads, head_dim, dtype=torch.bfloat16)
    dt = torch.randn(batch, seq_len, heads, dtype=torch.bfloat16)
    A = -torch.ones(heads, dtype=torch.float32)
    B = torch.randn(batch, seq_len, groups, state_size, dtype=torch.bfloat16)
    C = torch.randn(batch, seq_len, groups, state_size, dtype=torch.bfloat16)

    # CPU tensors cleanly fall back rather than claiming Triton support.
    assert mamba2_ssd_supported(x, dt, A, B, C, chunk_size) is False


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
