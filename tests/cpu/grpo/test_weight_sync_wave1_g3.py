#!/usr/bin/env python
"""Wave-1 weight-sync & GPT-OSS kernel verification: THM-G3 variable k-slot ring + barrier math, VRAM-aware chunk
budgeting, pre-gather local interleave_gate_up, EP=2 peer broadcast, depth-1 async chunk pipelining, Triton
interleave bit-exact parity, fused GPT-OSS GLU expert bias, K21 selective_logprobs, and K10 grpo_score_centering."""

from __future__ import annotations

import datetime
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

import halo.env as halo_env
from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.models.moe.family_specs import GPT_OSS
from halo.runtime import collectives
from halo.runtime.collectives import _gather_ep2_peer_broadcast
from halo.weight_sync.g3_schedule import (
    G3Params,
    barrier_makespan,
    evaluate_fifo_schedule_v,
    optimal_quiescence_delay,
    recommended_vllm_chunk_bytes,
    vllm_pack_groups,
)
from halo.weight_sync.transport.packed_broadcast import PACKED_BUFFER_BYTES, pack_tensors
from halo.weight_sync.update_stream import UpdateStream
from tests.common.ep_stubs import signed_zero_nan
from tests.common.gloo import run_gloo_ranks

PG_TIMEOUT = datetime.timedelta(seconds=90)


def test_thm_g3_claim5_double_buffering_refutation_and_claim7_unimodality():
    # Claim 5: shards [2, 1, 2], M=6, (0,1,0,1,0): k=3 achieves makespan 7 vs k=2 >= 8.
    p3 = G3Params(alpha_g=0, beta_g=1, alpha_w=0, beta_w=1, theta=0, mem_cap=6, k_slots=3)
    p2 = G3Params(alpha_g=0, beta_g=1, alpha_w=0, beta_w=1, theta=0, mem_cap=6, k_slots=2)
    c3, _, _ = evaluate_fifo_schedule_v([2, 1, 2], p3)
    assert c3 == 7.0
    for partition in ([2, 1, 2], [3, 2], [2, 3], [5]):
        c2, _, _ = evaluate_fifo_schedule_v(partition, p2)
        assert c2 >= 8.0

    # Claim 7: non-unimodal [2, 1, 2] achieves 28 vs unimodal partitions >= 29 under M=3, k=2.
    p7 = G3Params(alpha_g=0, beta_g=2, alpha_w=3, beta_w=3, theta=0, mem_cap=3, k_slots=2)
    c_non_unimodal, _, _ = evaluate_fifo_schedule_v([2, 1, 2], p7)
    assert c_non_unimodal == 28.0
    for unimodal in ([1, 2, 2], [2, 2, 1], [1, 3, 1], [3, 2], [2, 3]):
        c_uni, _, _ = evaluate_fifo_schedule_v(unimodal, p7)
        assert c_uni >= 29.0


def test_thm_g3_claim3_exact_barrier_decomposition_and_quiescence_delay():
    for theta in (0.0, 2.5, 5.0, 12.0, 25.0):
        p = G3Params(alpha_g=0.5, beta_g=1.0, alpha_w=0.25, beta_w=0.8, theta=theta, mem_cap=6, k_slots=3)
        c_max, c0, d_tail = evaluate_fifo_schedule_v([2, 1, 2, 1], p)
        assert c_max == pytest.approx(barrier_makespan(c0, theta, d_tail))
        # Optimal quiescence delay t_q* satisfies C_max(t_q* + tau) <= C_star whenever C_star >= c0.
        tau = 1.25
        c_star = c0 + 1.5
        t_q_star = optimal_quiescence_delay(c_star, tau, d_tail)
        assert barrier_makespan(c0, t_q_star + tau, d_tail) <= c_star + 1e-12


def test_vllm_pack_groups_matches_pack_tensors_and_budget_guards(monkeypatch):
    tensors = [torch.arange(n, dtype=torch.uint8) for n in (40, 30, 50, 20, 70)]
    groups = vllm_pack_groups(tensors, buffer_size_bytes=64)
    packed = pack_tensors(tensors, buffer_size_bytes=64)
    assert len(groups) == len(packed)
    for grp, buf in zip(groups, packed, strict=True):
        assert torch.equal(torch.cat(grp, dim=0), buf)

    # CPU, overridden budget, or explicit env var must keep exact default_budget.
    assert recommended_vllm_chunk_bytes(torch.device("cpu"), PACKED_BUFFER_BYTES) == PACKED_BUFFER_BYTES
    assert recommended_vllm_chunk_bytes(torch.device("cuda", 0), 4096) == 4096
    with halo_env.env_pinned("HALO_WEIGHT_SYNC_CHUNK_MB", "1024"):
        assert recommended_vllm_chunk_bytes(torch.device("cuda", 0), PACKED_BUFFER_BYTES) == PACKED_BUFFER_BYTES
    with halo_env.env_pinned("HALO_FAST_WEIGHT_SYNC", "0"):
        assert recommended_vllm_chunk_bytes(torch.device("cuda", 0), PACKED_BUFFER_BYTES) == PACKED_BUFFER_BYTES

    monkeypatch.delenv("HALO_WEIGHT_SYNC_CHUNK_MB", raising=False)
    with mock.patch.object(
        torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=141 * (1024**3))
    ):
        assert recommended_vllm_chunk_bytes(torch.device("cuda", 0), PACKED_BUFFER_BYTES) == 3 * PACKED_BUFFER_BYTES
    with mock.patch.object(
        torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=80 * (1024**3))
    ):
        assert recommended_vllm_chunk_bytes(torch.device("cuda", 0), PACKED_BUFFER_BYTES) == 2 * PACKED_BUFFER_BYTES


def _run_interpret_script(script: str) -> None:
    """Run Triton interpreter parity in a subprocess with ``TRITON_INTERPRET=1`` set before ``import triton``."""
    env = {**os.environ, "TRITON_INTERPRET": "1", "OMP_NUM_THREADS": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_triton_interleave_gate_up_bit_exact_under_interpret():
    _run_interpret_script(
        """
import torch
from halo.kernels.interleave_gate_up import _launch_triton_interleave, eager_interleave_gate_up
from tests.common.ep_stubs import signed_zero_nan

for dtype in (torch.bfloat16, torch.float16, torch.float32):
    for shape in ((3, 7, 13), (5, 19)):
        gate = signed_zero_nan(torch.randn(shape, dtype=torch.float32)).to(dtype)
        up = signed_zero_nan(torch.randn(shape, dtype=torch.float32)).to(dtype)
        expected = eager_interleave_gate_up(gate, up)
        out = torch.empty_like(expected)
        actual = _launch_triton_interleave(gate, up, out)
        assert actual is out and actual.is_contiguous()
        bit_dt = torch.uint16 if gate.element_size() == 2 else torch.uint32
        assert actual.view(bit_dt).equal(expected.view(bit_dt)), f"bit mismatch for {dtype} {shape}"
"""
    )


class _GptOssStubLayer(EPGatherMixin, nn.Module):
    FAMILY = GPT_OSS

    def __init__(self, rank: int, group, ep_size: int):
        super().__init__()
        self.ep_config = SimpleNamespace(process_group=group, dispatch_ep_group=group, ep_size=ep_size)
        self.expert_tp_size = 1
        self.expert_tp_group = None
        self.expert_lora_scaling = 1.0
        self.has_expert_lora = False
        self._expert_lora_attrs = frozenset()
        base = 100.0 * rank
        self.gate_proj_gmm = nn.Parameter(signed_zero_nan(torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2, 3, 5) + base))
        self.up_proj_gmm = nn.Parameter(signed_zero_nan(torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2, 3, 5) + base + 1000))
        self.gate_proj_gmm_bias = nn.Parameter(signed_zero_nan(torch.arange(2 * 5, dtype=torch.float32).reshape(2, 5) + base))
        self.up_proj_gmm_bias = nn.Parameter(signed_zero_nan(torch.arange(2 * 5, dtype=torch.float32).reshape(2, 5) + base + 500))
        self.down_proj = nn.Parameter(signed_zero_nan(torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3) + base + 2000))
        self.down_proj_bias = nn.Parameter(signed_zero_nan(torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3) + base + 3000))

    def _base_expert_named_params(self):
        return [
            ("gate_proj_gmm", self.gate_proj_gmm),
            ("up_proj_gmm", self.up_proj_gmm),
            ("gate_proj_gmm_bias", self.gate_proj_gmm_bias),
            ("up_proj_gmm_bias", self.up_proj_gmm_bias),
            ("down_proj", self.down_proj),
            ("down_proj_bias", self.down_proj_bias),
        ]

    def expert_named_params(self):
        return self._base_expert_named_params()


def _pre_interleave_worker(rank: int, tmp_dir: str) -> None:
    collectives._GATHER_WINDOW_BYTES = 1024 * 1024
    group = dist.group.WORLD
    layer = _GptOssStubLayer(rank, group, ep_size=2)
    real_reduce = dist.reduce
    out = {}
    for flag in ("0", "1"):
        reduce_calls = 0

        def counted_reduce(tensor, dst, group=None, **kwargs):
            nonlocal reduce_calls
            reduce_calls += 1
            return real_reduce(tensor, dst=dst, group=group, **kwargs)

        dist.reduce = counted_reduce
        with halo_env.env_pinned("HALO_FAST_WEIGHT_SYNC", flag):
            res = layer.start_gather_expert_state_dict(device="cpu", retain=(rank == 0), dst=0).finish()
        if rank == 0:
            out[flag] = ({k: v.clone() for k, v in res.items()}, reduce_calls)
    dist.reduce = real_reduce
    if rank == 0:
        torch.save(out, os.path.join(tmp_dir, "pre_interleave.pt"))


def test_pre_gather_local_interleave_is_bit_exact_and_reduces_collectives(tmp_path):
    run_gloo_ranks(_pre_interleave_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    out = torch.load(tmp_path / "pre_interleave.pt", weights_only=False)
    off_dict, off_calls = out["0"]
    on_dict, on_calls = out["1"]
    assert set(on_dict) == set(off_dict)
    for name in off_dict:
        assert on_dict[name].view(torch.int16).equal(off_dict[name].view(torch.int16)), f"bit mismatch on {name}"
    # Baseline: 6 tensors * 1 window = 6 reduces; fast: 4 tensors (pre-interleaved gate_up + bias) = 4 reduces.
    assert on_calls == 4 and off_calls == 6


def _ep2_broadcast_worker(rank: int, tmp_dir: str, dst: int, receive: bool) -> None:
    tensor = signed_zero_nan(torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2, 3, 5) + 100 * rank)
    sends = tensor.contiguous().view(-1).view(torch.uint8)
    result = (
        torch.empty((tensor.shape[0] * 2, *tensor.shape[1:]), dtype=tensor.dtype)
        if (receive and rank == dst)
        else None
    )
    wire = result.view(-1).view(torch.uint8) if result is not None else None
    bcast_calls = 0
    real_bcast = dist.broadcast

    def counted_bcast(buf, src, group=None, **kwargs):
        nonlocal bcast_calls
        bcast_calls += 1
        return real_bcast(buf, src=src, group=group, **kwargs)

    dist.broadcast = counted_bcast
    _gather_ep2_peer_broadcast(sends, rank, dst, dst, dist.group.WORLD, wire, window_bytes=48)
    dist.broadcast = real_bcast
    if rank == dst:
        torch.save((result, bcast_calls), os.path.join(tmp_dir, f"ep2_bcast_{dst}_{receive}.pt"))


@pytest.mark.parametrize("dst", [0, 1])
@pytest.mark.parametrize("receive", [True, False])
def test_ep2_peer_broadcast_bit_exact_and_oom_recovery_safe(tmp_path, dst: int, receive: bool):
    run_gloo_ranks(_ep2_broadcast_worker, 2, str(tmp_path), dst, receive, pg_timeout=PG_TIMEOUT)
    result, bcast_calls = torch.load(tmp_path / f"ep2_bcast_{dst}_{receive}.pt", weights_only=False)
    # signed_zero_nan returns bfloat16: 2*3*5*2 = 60 bytes / 48-byte window = 2 broadcasts.
    assert bcast_calls == 2
    if not receive:
        assert result is None
    else:
        r0 = signed_zero_nan(torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2, 3, 5))
        r1 = signed_zero_nan(torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2, 3, 5) + 100)
        expected = torch.cat([r0, r1], dim=0)
        assert result.view(torch.int16).equal(expected.view(torch.int16))


class _PipelinedFakeStream(UpdateStream):
    BACKEND_NAME = "fake"

    def __init__(self, *, fail_on_chunk: int | None = None, delay_s: float = 0.01):
        super().__init__()
        self.fail_on_chunk = fail_on_chunk
        self.delay_s = delay_s
        self.sent: list[tuple[list[str], bool, int]] = []
        self.unusable_calls = 0
        self.resumed = 0
        self._lock = threading.Lock()
        self._call_idx = 0

    def _can_pipeline_chunks(self) -> bool:
        return True

    def _start_engine_update(self) -> None:
        pass

    def _broadcast_chunk(self, chunk: list[tuple[str, torch.Tensor]], final: bool) -> None:
        self._record(chunk, final)

    def _broadcast_pipelined_chunk(
        self, chunk: list[tuple[str, torch.Tensor]], source_ready: torch.cuda.Event | None
    ) -> None:
        time.sleep(self.delay_s)
        self._record(chunk, False)

    def _record(self, chunk: list[tuple[str, torch.Tensor]], final: bool) -> None:
        with self._lock:
            idx = self._call_idx
            self._call_idx += 1
        if self.fail_on_chunk is not None and idx == self.fail_on_chunk:
            raise RuntimeError(f"boom on chunk {idx}")
        with self._lock:
            self.sent.append(([name for name, _ in chunk], final, threading.get_ident()))

    def _finish_engine_update(self, tail: list[tuple[str, torch.Tensor]]) -> None:
        self._transmit_chunk(tail, final=True)

    def _mark_unusable(self) -> None:
        self.unusable_calls += 1
        self._unusable_reason = "unusable"

    def resume_engine(self) -> None:
        self.resumed += 1

    def require_resumed(self) -> None:
        pass

    def abort_weight_update(self) -> None:
        self._drain_pending_transmit(suppress_error=True)
        self.drain_param_buffer()

    def close_communicator(self, *, at_exit: bool = False) -> None:
        self._shutdown_pipeline_executor()


def test_depth1_async_chunk_pipeline_preserves_order_and_failure_semantics():
    main_tid = threading.get_ident()
    stream = _PipelinedFakeStream(delay_s=0.01)
    try:
        for i in range(4):
            stream.buffer_param(f"w{i}", torch.zeros(4))
            if i < 3:
                stream.flush_chunk()
        stream.finish_weight_update()
    finally:
        stream.close_communicator()

    assert [names for names, _, _ in stream.sent] == [["w0"], ["w1"], ["w2"], ["w3"]]
    # Chunk 0 runs synchronously on main thread; Chunks 1 & 2 run on the single background worker thread; tail on main.
    assert stream.sent[0][2] == main_tid
    assert stream.sent[1][2] != main_tid and stream.sent[1][2] == stream.sent[2][2]
    assert stream.sent[3][2] == main_tid and stream.sent[3][1] is True
    assert stream.resumed == 1

    # Mid-stream failure on pipelined Chunk 1 surfaces cleanly and marks engine unusable.
    failing = _PipelinedFakeStream(fail_on_chunk=1, delay_s=0.005)
    try:
        failing.buffer_param("w0", torch.zeros(4))
        failing.flush_chunk()
        failing.buffer_param("w1", torch.zeros(4))
        failing.flush_chunk()
        failing.buffer_param("w2", torch.zeros(4))
        with pytest.raises(RuntimeError, match="boom on chunk 1"):
            failing.flush_chunk()
        assert failing.unusable_calls == 1
        assert failing.can_replay_sync is False
    finally:
        failing.close_communicator()


def test_fused_gptoss_glu_with_expert_bias_and_k21_k10_under_interpret():
    _run_interpret_script(
        """
import torch
from halo.kernels.fused_glu import GluCombine, _FusedGLUWithExpertBias
from halo.kernels.grpo_score_centering import _run_triton_grpo_score_centering_tis, eager_grpo_score_centering_tis
from halo.kernels.selective_logprobs import _run_triton_selective_logprobs, eager_selective_logprobs

torch.manual_seed(0)

# 1. Fused GPT-OSS GLU with expert bias (forward + backward parity vs eager).
n_rows, width, n_exp = 11, 19, 4
gate = torch.randn(n_rows, width, dtype=torch.float32, requires_grad=True)
up = torch.randn(n_rows, width, dtype=torch.float32, requires_grad=True)
gb = torch.randn(n_exp, width, dtype=torch.float32, requires_grad=True)
ub = torch.randn(n_exp, width, dtype=torch.float32, requires_grad=True)
eids = torch.randint(0, n_exp, (n_rows,), dtype=torch.int64)
combine = GluCombine.gptoss(alpha=1.702, limit=7.0)

gate_ref = gate.detach().clone().requires_grad_(True)
up_ref = up.detach().clone().requires_grad_(True)
gb_ref = gb.detach().clone().requires_grad_(True)
ub_ref = ub.detach().clone().requires_grad_(True)
out_ref = combine._eager(gate_ref + gb_ref.index_select(0, eids), up_ref + ub_ref.index_select(0, eids))
dout = torch.randn_like(out_ref)
out_ref.backward(dout)

out_tri = _FusedGLUWithExpertBias.apply(gate, up, gb, ub, eids, combine)
out_tri.backward(dout)
torch.testing.assert_close(out_tri, out_ref, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(gate.grad, gate_ref.grad, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(up.grad, up_ref.grad, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(gb.grad, gb_ref.grad, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(ub.grad, ub_ref.grad, rtol=1e-5, atol=1e-5)

# 2. K21 selective_logprobs forward + backward parity.
logits = torch.randn(2, 5, 73, dtype=torch.float32, requires_grad=True)
logits_ref = logits.detach().clone().requires_grad_(True)
idx = torch.randint(0, 73, (2, 5), dtype=torch.int64)
rmask = torch.tensor([[1, 1, 0, 1, 0], [1, 0, 1, 1, 1]], dtype=torch.bool)
lp_ref = eager_selective_logprobs(logits_ref, idx, rmask)
lp_tri = _run_triton_selective_logprobs(logits, idx, rmask)
g_lp = torch.randn_like(lp_ref)
lp_ref.backward(g_lp)
lp_tri.backward(g_lp)
torch.testing.assert_close(lp_tri, lp_ref, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(logits.grad, logits_ref.grad, rtol=1e-5, atol=1e-5)

# 3. K10 grpo_score_centering forward + backward parity.
lp_y = torch.randn(2, 7, dtype=torch.float32, requires_grad=True)
lp_h = torch.randn(2, 7, 13, dtype=torch.float32, requires_grad=True)
q_y = torch.randn(2, 7, dtype=torch.float32)
q_h = torch.randn(2, 7, 13, dtype=torch.float32)
hm = torch.rand(2, 7, 13) > 0.2
act = torch.rand(2, 7) > 0.2
lp_y_ref = lp_y.detach().clone().requires_grad_(True)
lp_h_ref = lp_h.detach().clone().requires_grad_(True)
res_ref = eager_grpo_score_centering_tis(lp_y_ref, lp_h_ref, q_y, q_h, hm, act, tis_clip=2.0)
res_tri = _run_triton_grpo_score_centering_tis(lp_y, lp_h, q_y, q_h, hm, act, tis_clip=2.0)
g_cen = torch.randn_like(res_ref[0])
res_ref[0].backward(g_cen)
res_tri[0].backward(g_cen)
for got, want in zip(res_tri, res_ref, strict=True):
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(lp_y.grad, lp_y_ref.grad, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(lp_h.grad, lp_h_ref.grad, rtol=1e-5, atol=1e-5)
"""
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
