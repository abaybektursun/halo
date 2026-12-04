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
import torch.distributed as dist
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, init_device_mesh
from transformers.core_model_loading import Chunk, WeightConverter

import halo.env as halo_env
from halo.distributed.expert_parallel.moe_layer import gather as gather_module
from halo.distributed.fsdp import fsdp2_param_groups
from halo.models.moe.expert_layout import ExpertLayout, ExpertLayoutKind, interleave_gate_up
from halo.models.moe.family_specs import MoEFamilySpec
from halo.runtime import collectives
from halo.runtime.consensus import DeferredRankFailure
from halo.trainers.grpo.rollout import weight_push as weight_push_module
from halo.trainers.grpo.rollout.weight_push import (
    _coalescable_fsdp2_plan,
    _HubForwarder,
    _send_ep_expert_weights,
    sync_weights_to_client,
)
from tests.common.adapters import randomize_adapters
from tests.common.ep_stubs import GatherStubLayer, signed_zero_nan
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
    assert on_calls == 3 and off_calls == 8, (
        f"expected coalescing to drop DTensor gathers from 8 to 3: on={on_calls}, off={off_calls}"
    )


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


class _OwnedRecordingSender(RecordingSender):
    def __init__(self) -> None:
        super().__init__(keep_values=True)
        self.owned_flags: list[bool] = []

    def update_named_param(self, name: str, data: torch.Tensor, *, owned: bool = False) -> None:
        super().update_named_param(name, data, owned=owned)
        self.owned_flags.append(owned)


class _BackboneSplitModel(nn.Module):
    """Mirrors causal LMs where a large embedding and a tiny final norm share the root FSDP2 group across layers."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="dummy")
        self.embed = nn.Embedding(256, 32)
        self.blocks = nn.ModuleList([_MixedBlock(fp32_bias=False), _MixedBlock(fp32_bias=False)])
        self.norm = nn.LayerNorm(32)

    def forward(self, x):
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        return self.norm(h)


def _split_backbone_worker(rank: int, tmp_dir: str) -> None:
    torch.manual_seed(0)
    model = _BackboneSplitModel().to(torch.bfloat16)
    mesh = init_device_mesh("cpu", (WORLD_SIZE,))
    for block in model.blocks:
        fully_shard(block, mesh=mesh, reshard_after_forward=False)
    fully_shard(model, mesh=mesh, reshard_after_forward=False)

    root_group = model._get_fsdp_state()._fsdp_param_group
    root_unshards = 0
    orig_unshard = root_group.unshard

    def counted_unshard(*args, **kwargs):
        nonlocal root_unshards
        root_unshards += 1
        return orig_unshard(*args, **kwargs)

    root_group.unshard = counted_unshard
    results = {}
    for flag in ("0", "1"):
        root_unshards = 0
        sender = _OwnedRecordingSender() if rank == 0 else None
        with halo_env.env_pinned("HALO_FAST_WEIGHT_SYNC", flag):
            sync_weights_to_client(model, sender, is_main=(rank == 0), is_tp_main=True)
        if rank == 0:
            results[flag] = (
                [(p.name, p.value.clone(), owned) for p, owned in zip(sender.params, sender.owned_flags, strict=True)],
                root_unshards,
            )
    if rank == 0:
        torch.save(results, os.path.join(tmp_dir, "split_backbone.pt"))


def test_split_backbone_group_avoids_redundant_re_unshard_and_tracks_owned(tmp_path):
    run_gloo_ranks(_split_backbone_worker, WORLD_SIZE, str(tmp_path), pg_timeout=PG_TIMEOUT)
    results = torch.load(tmp_path / "split_backbone.pt", weights_only=False)
    off_params, off_unshards = results["0"]
    on_params, on_unshards = results["1"]
    assert off_unshards == 0
    # Root group (embed + norm) unshards once for embed; tiny trailing norm uses per-param full_tensor instead.
    assert on_unshards == 1, f"expected 1 root unshard, got {on_unshards}"
    assert [n for n, _, _ in on_params] == [n for n, _, _ in off_params]
    for (n0, v0, _), (n1, v1, owned) in zip(off_params, on_params, strict=True):
        assert n0 == n1 and torch.equal(v0, v1), f"mismatch on {n0}"
        # Trailing norm fell back to DTensor full_tensor() (owned=True); unsharded params alias group storage (False).
        if n1.startswith("norm."):
            assert owned is True, f"{n1} materialized a fresh full_tensor and should pass owned=True"
        else:
            assert owned is False, f"{n1} aliases unsharded_param storage and must pass owned=False"


def _ep_fast_gather_worker(rank: int, tmp_dir: str, dst: int) -> None:
    collectives._GATHER_WINDOW_BYTES = 32
    real_hub = gather_module.to_hub_expert_tensors
    gather_module.to_hub_expert_tensors = lambda layout, tensors, *, device: real_hub(layout, tensors, device="cpu")
    spec = MoEFamilySpec(model_types=("fast_ep_test",), expert_layout=ExpertLayout(ExpertLayoutKind.FUSED))
    gate_up = signed_zero_nan(torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4) + 100 * rank)
    down = signed_zero_nan(torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3) + 200 * rank)
    group = dist.group.WORLD
    layer = GatherStubLayer(spec, gate_up, down, process_group=group, dispatch_ep_group=group, ep_size=WORLD_SIZE)
    model = nn.Module()
    model.config = SimpleNamespace(model_type="dummy")

    real_reduce = dist.reduce
    out = {}
    for flag in ("0", "1"):
        reduce_bytes = 0

        def traced_reduce(tensor, dst, group=None, **kwargs):
            nonlocal reduce_bytes
            reduce_bytes += tensor.numel()
            return real_reduce(tensor, dst=dst, group=group, **kwargs)

        dist.reduce = traced_reduce
        sender = _OwnedRecordingSender() if rank == dst else None
        guard = DeferredRankFailure("fast-ep-test")
        forwarder = _HubForwarder(sender, model, {"layers.0": layer}, None, guard) if rank == dst else None
        with halo_env.env_pinned("HALO_FAST_WEIGHT_SYNC", flag):
            _send_ep_expert_weights({"layers.0": layer}, forwarder, guard, forwarding_rank=dst)
        guard.reject()
        if rank == dst:
            out[flag] = (
                [(p.name, p.value.clone(), owned) for p, owned in zip(sender.params, sender.owned_flags, strict=True)],
                reduce_bytes,
            )
    dist.reduce = real_reduce
    gather_module.to_hub_expert_tensors = real_hub
    if rank == dst:
        torch.save(out, os.path.join(tmp_dir, f"ep_dst_{dst}.pt"))


@pytest.mark.parametrize("dst", [0, 1])
def test_fast_ep_gather_halves_reduce_traffic_is_bit_exact_and_marks_owned(tmp_path, dst):
    run_gloo_ranks(_ep_fast_gather_worker, WORLD_SIZE, str(tmp_path), dst, pg_timeout=PG_TIMEOUT)
    out = torch.load(tmp_path / f"ep_dst_{dst}.pt", weights_only=False)
    off_params, off_bytes = out["0"]
    on_params, on_bytes = out["1"]
    assert on_bytes * 2 == off_bytes, f"expected 50% reduce bytes at EP=2: on={on_bytes}, off={off_bytes}"
    assert [n for n, _, _ in on_params] == [n for n, _, _ in off_params]
    for (n0, v0, o0), (n1, v1, o1) in zip(off_params, on_params, strict=True):
        assert n0 == n1 and v0.view(torch.int16).equal(v1.view(torch.int16)), f"bit mismatch on {n0}"
        assert o0 is False and o1 is True, f"owned mismatch on {n0}: off={o0}, on={o1}"


def test_interleave_gate_up_is_bit_exact_and_contiguous():
    for shape in ((4, 8, 16), (4, 16)):
        gate = signed_zero_nan(torch.randn(shape, dtype=torch.float32))
        up = signed_zero_nan(torch.randn(shape, dtype=torch.float32))
        expected = torch.empty(*shape[:-1], 2 * shape[-1], dtype=gate.dtype)
        expected[..., ::2] = gate
        expected[..., 1::2] = up
        actual = interleave_gate_up(gate, up)
        assert actual.is_contiguous()
        assert actual.shape == expected.shape
        assert actual.view(torch.int16).equal(expected.view(torch.int16))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
