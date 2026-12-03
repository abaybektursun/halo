#!/usr/bin/env python
"""Coalesced FSDP2 unit unsharding during weight sync: bit-exact toggle parity, mixed-dtype fallback, reverse-converter
cloning, and clean resharding under rank failures."""

from __future__ import annotations

import datetime
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, init_device_mesh
from transformers.core_model_loading import Chunk, WeightConverter

import halo.env as halo_env
from halo.distributed.fsdp import fsdp2_param_groups
from halo.trainers.grpo.rollout import weight_push as weight_push_module
from halo.trainers.grpo.rollout.weight_push import _coalescable_fsdp2_plan, sync_weights_to_client
from tests.common.adapters import randomize_adapters
from tests.common.gloo import run_gloo_ranks
from tests.common.weight_sync import RecordingSender

WORLD_SIZE = 2
PG_TIMEOUT = datetime.timedelta(seconds=90)


class _MixedBlock(nn.Module):
    def __init__(self, fp32_bias: bool = False):
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=fp32_bias)
        self.gate = nn.Linear(16, 16, bias=False)
        if fp32_bias:
            self.proj.bias.data = self.proj.bias.data.float()

    def forward(self, x):
        return self.gate(self.proj(x))


class _MixedPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="dummy")
        self.blocks = nn.ModuleList([_MixedBlock(fp32_bias=False), _MixedBlock(fp32_bias=True), _MixedBlock(False)])
        self.head = nn.Linear(16, 8, bias=False)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def _wrap_policy(model: _MixedPolicy, mesh) -> None:
    bf16_mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    plain_mp = MixedPrecisionPolicy()
    for idx, block in enumerate(model.blocks):
        fully_shard(block, mesh=mesh, mp_policy=bf16_mp if idx != 0 else plain_mp, reshard_after_forward=False)
    fully_shard(model, mesh=mesh, reshard_after_forward=False)


def _toggle_worker(rank: int, tmp_dir: str) -> None:
    torch.manual_seed(0)
    model = _MixedPolicy().to(torch.bfloat16)
    # Keep block 1's proj.bias as fp32 under bf16 MixedPrecisionPolicy so param_dtype != None on block 1!
    model.blocks[1].proj.bias.data = model.blocks[1].proj.bias.data.float()
    mesh = init_device_mesh("cpu", (WORLD_SIZE,))
    _wrap_policy(model, mesh)

    with halo_env.env_pinned("HALO_FAST_WEIGHT_SYNC", "1"):
        _, _, coalesced = _coalescable_fsdp2_plan(model, {})
    assert len(coalesced) == 3  # block 0, block 2, and root (block 1 has fp32 param -> skipped)
    with halo_env.env_pinned("HALO_FAST_WEIGHT_SYNC", "0"):
        _, _, disabled = _coalescable_fsdp2_plan(model, {})
    assert disabled == set()

    results = {}
    for flag in ("0", "1"):
        sender = RecordingSender(keep_values=True) if rank == 0 else None
        materialize_calls = 0
        orig_materialize = weight_push_module.materialize_dtensor

        def counted_materialize(tensor):
            nonlocal materialize_calls
            if isinstance(tensor, DTensor):
                materialize_calls += 1
            return orig_materialize(tensor)

        with (
            halo_env.env_pinned("HALO_FAST_WEIGHT_SYNC", flag),
            mock.patch.object(weight_push_module, "materialize_dtensor", side_effect=counted_materialize),
        ):
            sync_weights_to_client(model, sender, is_main=(rank == 0), is_tp_main=True)
        groups = fsdp2_param_groups(model)
        assert groups and all(not group.is_unsharded for group in groups), f"unsharded group left under flag={flag}"
        if rank == 0:
            results[flag] = ([(p.name, p.value.clone()) for p in sender.params], materialize_calls)

    if rank == 0:
        torch.save(results, os.path.join(tmp_dir, "toggle_results.pt"))


def test_coalesced_fsdp2_matches_uncoalesced_and_honors_toggle(tmp_path):
    run_gloo_ranks(_toggle_worker, WORLD_SIZE, str(tmp_path), pg_timeout=PG_TIMEOUT)
    results = torch.load(tmp_path / "toggle_results.pt", weights_only=False)
    off_params, off_calls = results["0"]
    on_params, on_calls = results["1"]
    assert [n for n, _ in on_params] == [n for n, _ in off_params]
    for (n0, v0), (n1, v1) in zip(off_params, on_params, strict=True):
        assert n0 == n1 and v0.dtype == v1.dtype and torch.equal(v0, v1), f"mismatch on {n0}"
    # Only block 1's 3 cast-guarded params use per-param DTensor full_tensor() when coalescing is active.
    assert on_calls == 3 and off_calls == 8, f"expected coalescing to drop DTensor gathers from 8 to 3: on={on_calls}, off={off_calls}"


class _FailingClient:
    def __init__(self, fail_at: int):
        self._fail_at = fail_at
        self.sent: list[str] = []
        self.aborts = 0

    def scope_co_load_groups(self, module_names) -> None:
        pass

    def update_named_param(self, name: str, weights: torch.Tensor) -> None:
        self.sent.append(name)
        if len(self.sent) == self._fail_at:
            raise RuntimeError("boom during coalesced push")

    def finish_weight_update(self) -> None:
        pass

    def abort_weight_update(self) -> None:
        self.aborts += 1


def _failure_worker(rank: int, tmp_dir: str) -> None:
    torch.manual_seed(0)
    model = get_peft_model(
        _MixedPolicy().to(torch.bfloat16),
        LoraConfig(r=4, lora_alpha=8, target_modules=["proj", "gate"]),
    )
    randomize_adapters(model, std=0.05, lora_b_only=True)
    mesh = init_device_mesh("cpu", (WORLD_SIZE,))
    for block in model.base_model.model.blocks:
        fully_shard(block, mesh=mesh, reshard_after_forward=False)
    fully_shard(model, mesh=mesh, reshard_after_forward=False)

    client = _FailingClient(fail_at=3)
    try:
        sync_weights_to_client(model, client, is_main=(rank == 0), is_tp_main=True)
        outcome = "NO_RAISE"
    except Exception as exc:
        outcome = f"{type(exc).__name__}: {exc}"
    groups = fsdp2_param_groups(model)
    unsharded = sum(1 for g in groups if g.is_unsharded)
    with open(os.path.join(tmp_dir, f"rank_{rank}.txt"), "w") as fh:
        fh.write(f"{unsharded}|{client.aborts}|{outcome}")

    # Subsequent healthy sync still succeeds on every rank after recovery.
    sender = RecordingSender(keep_values=True) if rank == 0 else None
    sync_weights_to_client(model, sender, is_main=(rank == 0), is_tp_main=True)
    if rank == 0:
        assert len(sender.params) > 0


def test_coalesced_fsdp2_failure_reshards_every_group_and_recovers(tmp_path):
    run_gloo_ranks(_failure_worker, WORLD_SIZE, str(tmp_path), pg_timeout=PG_TIMEOUT)
    for rank in range(WORLD_SIZE):
        unsharded, aborts, outcome = (tmp_path / f"rank_{rank}.txt").read_text().split("|", 2)
        assert int(unsharded) == 0, f"rank {rank} left {unsharded} groups unsharded"
        assert "boom during coalesced push" in outcome
        assert int(aborts) == (1 if rank == 0 else 0)


def _clone_held_worker(rank: int, tmp_dir: str) -> None:
    torch.manual_seed(0)
    model = _MixedPolicy().to(torch.bfloat16)
    mesh = init_device_mesh("cpu", (WORLD_SIZE,))
    _wrap_policy(model, mesh)
    conv = WeightConverter(
        source_patterns=["blocks.0.fused.weight"],
        target_patterns=["blocks.0.proj.weight", "blocks.0.gate.weight"],
        operations=[Chunk(dim=0)],
    )
    results = {}
    with mock.patch.object(weight_push_module, "export_conversions", return_value=[conv]):
        for flag in ("0", "1"):
            sender = RecordingSender(keep_values=True) if rank == 0 else None
            with halo_env.env_pinned("HALO_FAST_WEIGHT_SYNC", flag):
                sync_weights_to_client(model, sender, is_main=(rank == 0), is_tp_main=True)
            assert all(not g.is_unsharded for g in fsdp2_param_groups(model))
            if rank == 0:
                results[flag] = {p.name: p.value.clone() for p in sender.params}
    if rank == 0:
        torch.save(results, os.path.join(tmp_dir, "clone_held_results.pt"))


def test_coalesced_fsdp2_clones_held_converter_tensors_across_reshard(tmp_path):
    run_gloo_ranks(_clone_held_worker, WORLD_SIZE, str(tmp_path), pg_timeout=PG_TIMEOUT)
    results = torch.load(tmp_path / "clone_held_results.pt", weights_only=False)
    off, on = results["0"], results["1"]
    assert "blocks.0.fused.weight" in on
    assert set(on) == set(off)
    for name in off:
        assert torch.equal(on[name], off[name]), f"clone_held mismatch on {name}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
