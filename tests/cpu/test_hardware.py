#!/usr/bin/env python
"""``device_total_bytes``, which the lazy loaders' size check compares a rank's share with: a CUDA device's total
memory, never its free memory, at the index this process gives it; None off CUDA."""

from types import SimpleNamespace

import pytest
import torch

from halo import hardware
from halo.models.attention import sdpa_flex_sliding, selection


@pytest.fixture
def fake_cuda(monkeypatch) -> list[int]:
    """Two visible devices of 80 and 140 GiB, 1 GiB free on each; records the indices asked for."""
    asked: list[int] = []
    totals = {0: 80 * 2**30, 1: 140 * 2**30}

    def properties(device):
        asked.append(torch.device(device).index)
        return SimpleNamespace(total_memory=totals[torch.device(device).index])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (2**30, totals[torch.device(device).index]))
    return asked


def test_a_cuda_device_reports_its_total_memory_not_its_free_memory(fake_cuda):
    assert hardware.device_total_bytes("cuda:1") == 140 * 2**30


def test_the_index_is_the_one_this_process_sees(fake_cuda, monkeypatch):
    """Under ``CUDA_VISIBLE_DEVICES`` remapping ``cuda:1`` is this process's second visible device, physical 5 here."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    assert hardware.device_total_bytes("cuda:1") == 140 * 2**30
    assert fake_cuda == [1]


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_a_device_off_cuda_has_no_total(fake_cuda, device):
    assert hardware.device_total_bytes(device) is None
    assert not fake_cuda


def test_no_cuda_has_no_total(fake_cuda, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert hardware.device_total_bytes("cuda:0") is None
    assert not fake_cuda


@pytest.mark.parametrize(
    ("capability", "is_blackwell", "is_datacenter", "is_consumer", "has_tcgen05", "preferred_fa"),
    [
        ((8, 0), False, False, False, False, "flash_attention_2"),
        ((9, 0), False, False, False, False, "flash_attention_3"),
        ((10, 0), True, True, False, True, "flash_attention_4"),
        ((10, 3), True, True, False, True, "flash_attention_4"),
        ((11, 0), True, False, False, True, "flash_attention_4"),
        ((12, 0), True, False, True, False, "flash_attention_2"),
        ((12, 1), True, False, True, False, "flash_attention_2"),
    ],
    ids=["sm80", "sm90_hopper", "sm100_b200", "sm103_b300", "sm110_thor", "sm120_rtx5090", "sm121_gb10"],
)
def test_blackwell_datacenter_vs_consumer_predicates(
    monkeypatch,
    capability: tuple[int, int],
    is_blackwell: bool,
    is_datacenter: bool,
    is_consumer: bool,
    has_tcgen05: bool,
    preferred_fa: str,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)

    assert hardware.is_blackwell_gpu() is is_blackwell
    assert hardware.is_datacenter_blackwell_gpu() is is_datacenter
    assert hardware.is_consumer_blackwell_gpu() is is_consumer
    assert hardware.has_tcgen05_gpu() is has_tcgen05
    assert selection.preferred_flash_impl(allow_fa4=True) == preferred_fa


def test_blackwell_predicates_false_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert hardware.is_blackwell_gpu() is False
    assert hardware.is_datacenter_blackwell_gpu() is False
    assert hardware.is_consumer_blackwell_gpu() is False
    assert hardware.has_tcgen05_gpu() is False


@pytest.mark.parametrize(
    ("capability", "expect_sm100_tiles"),
    [
        ((9, 0), False),
        ((10, 0), True),
        ((10, 3), True),
        ((12, 0), False),
        ((12, 1), False),
    ],
)
def test_sdpa_flex_sliding_excludes_consumer_blackwell_from_sm100_smem_tiles(
    monkeypatch,
    capability: tuple[int, int],
    expect_sm100_tiles: bool,
):
    """SM100-tuned 256-dim flex tiles require 227 KiB SMEM and must NOT be selected on SM120/SM121 (99 KiB SMEM)."""
    seen_options: list[dict | None] = []

    def fake_compiled_flex(q, k, v, *, kernel_options, **kwargs):
        seen_options.append(kernel_options)
        return q.clone()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(sdpa_flex_sliding, "_compiled_flex", fake_compiled_flex)

    q = torch.randn(1, 4, 128, 256, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 128, 256, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 128, 256, dtype=torch.bfloat16)
    sdpa_flex_sliding._block_sparse_attention(q, k, v, [None], scaling=1.0)

    expected = sdpa_flex_sliding._SM100_SLIDING_KERNEL_OPTIONS if expect_sm100_tiles else None
    assert seen_options == [expected]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
