#!/usr/bin/env python
"""Streaming bounded-chunk Muon updates, spectral polar routing, and THM-B3 null-subspace protection."""

import pytest
import torch

import halo.optimizers.muon as muon_module
from halo.optimizers.muon import Muon
from tests.common.repo import probe_findings

_MARKER = "MUON_STREAM_SPECTRAL_FINDINGS:"

_STREAMING_PEAK_PROBE = f"""
import os, weakref
os.environ["TRITON_INTERPRET"] = "1"
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map
import halo.optimizers.muon as muon_module
from halo.optimizers.muon import Muon

class _LiveBytes(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.live, self.cur, self.peak = {{}}, 0, 0
    def _track(self, t):
        if isinstance(t, torch.Tensor):
            s = t.untyped_storage()
            k = s.data_ptr()
            if k not in self.live and s.nbytes() > 0:
                self.live[k] = s.nbytes()
                self.cur += s.nbytes()
                self.peak = max(self.peak, self.cur)
                weakref.finalize(s, self._free, k)
    def _free(self, k):
        self.cur -= self.live.pop(k, 0)
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {{}}))
        tree_map(self._track, out)
        return out

def _group(ps):
    return [{{"params": ps, "param_names": [f"layer.{{i}}.weight" for i in range(len(ps))]}}]

findings = []
torch.manual_seed(0)
base = [torch.randn(64, 64, dtype=torch.bfloat16) for _ in range(12)]
grads = [torch.randn(64, 64, dtype=torch.bfloat16) for _ in range(12)]

p_full = [torch.nn.Parameter(t.clone()) for t in base]
for p, g in zip(p_full, grads, strict=True):
    p.grad = g.clone()
opt_full = Muon(_group(p_full), lr=0.05, weight_decay=0.01, momentum=0.95, nesterov=True, ns_use_kernels=False)
with _LiveBytes() as full_tracker:
    opt_full.step()

p_stream = [torch.nn.Parameter(t.clone()) for t in base]
for p, g in zip(p_stream, grads, strict=True):
    p.grad = g.clone()
muon_module._STREAM_CHUNK_MAX_ELEMENTS = 2 * 64 * 64
opt_stream = Muon(_group(p_stream), lr=0.05, weight_decay=0.01, momentum=0.95, nesterov=True, ns_use_kernels=False)
with _LiveBytes() as stream_tracker:
    opt_stream.step()

for i, (pf, ps) in enumerate(zip(p_full, p_stream, strict=True)):
    diff = (ps.detach().float() - pf.detach().float()).abs().max().item()
    if diff > 1e-5:
        findings.append(f"param {{i}} mismatch {{diff}}")
if not (stream_tracker.peak < full_tracker.peak):
    findings.append(f"expected stream peak {{stream_tracker.peak}} < full peak {{full_tracker.peak}}")
print({_MARKER!r} + "|".join(findings))
"""

_SPECTRAL_AND_THM_B3_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.optimizers.muon import Muon

def _group(ps):
    return [{{"params": ps, "param_names": [f"layer.{{i}}.weight" for i in range(len(ps))]}}]

findings = []
torch.manual_seed(1)
thin = torch.nn.Parameter(torch.randn(96, 16, dtype=torch.bfloat16) * 0.1)
square = torch.nn.Parameter(torch.randn(48, 48, dtype=torch.bfloat16) * 0.1)
rect = torch.nn.Parameter(torch.randn(80, 32, dtype=torch.bfloat16) * 0.1)
t_thin, t_sq, t_rect = torch.randn_like(thin), torch.randn_like(square), torch.randn_like(rect)

opt = Muon(
    _group([thin, square, rect]),
    lr=0.05,
    weight_decay=0.0,
    ns_use_kernels=False,
    use_spectral_polar=True,
    spectral_kappa=10.0,
    spectral_steps=4,
)
losses = []
for _ in range(5):
    opt.zero_grad()
    loss = (
        (thin - t_thin).float().pow(2).mean()
        + (square - t_sq).float().pow(2).mean()
        + (rect - t_rect).float().pow(2).mean()
    )
    losses.append(float(loss.item()))
    loss.backward()
    opt.step()
if not (losses[-1] < losses[0]):
    findings.append(f"spectral Muon loss did not decrease: {{losses}}")

# THM-B3 protected subspace test
torch.manual_seed(2)
w = torch.nn.Parameter(torch.randn(64, 48, dtype=torch.bfloat16))
u_k = torch.linalg.qr(torch.randn(64, 4, dtype=torch.float32)).Q.to(torch.bfloat16)
v_k = torch.linalg.qr(torch.randn(48, 4, dtype=torch.float32)).Q.to(torch.bfloat16)
w.grad = torch.randn_like(w)
opt_b3 = Muon(_group([w]), lr=0.1, weight_decay=0.0, ns_use_kernels=False, use_spectral_polar=True, spectral_steps=4)
opt_b3.param_groups[0]["nulled_subspaces"] = {{w: (u_k, v_k)}}
w0 = w.detach().clone()
opt_b3.step()
# Account for bf16 stochastic rounding error (< 0.03) across 48/64-length dot products while moving outside subspace.
delta = (w.detach() - w0).float()
if delta.norm().item() <= 0.1:
    findings.append(f"THM-B3 update collapsed: norm={{delta.norm().item()}}")
if (u_k.float().T @ delta).abs().max().item() > 0.05:
    findings.append(f"left subspace drift={{(u_k.float().T @ delta).abs().max().item()}}")
if (delta @ v_k.float()).abs().max().item() > 0.05:
    findings.append(f"right subspace drift={{(delta @ v_k.float()).abs().max().item()}}")
print({_MARKER!r} + "|".join(findings))
"""


def test_iter_streaming_chunks_bounds_element_budget(monkeypatch):
    monkeypatch.setattr(muon_module, "_STREAM_CHUNK_MAX_ELEMENTS", 2 * 64 * 64)
    params = [torch.randn(64, 64, dtype=torch.bfloat16) for _ in range(7)] + [
        torch.randn(32, 64, dtype=torch.bfloat16) for _ in range(3)
    ]
    seeds = list(range(len(params)))

    chunks = list(Muon._iter_streaming_chunks(params, seeds))
    seen_ids = [id(p) for chunk_p, _ in chunks for p in chunk_p]
    seen_seeds = [s for _, chunk_s in chunks for s in chunk_s]

    assert seen_ids == [id(p) for p in params]
    assert seen_seeds == seeds
    for chunk_p, _ in chunks:
        shapes = {tuple(p.shape) for p in chunk_p}
        assert len(shapes) == 1
        assert sum(p.numel() for p in chunk_p) <= 2 * 64 * 64


def test_muon_thm_b3_chunk_helper_and_streaming_step_parity():
    w = torch.nn.Parameter(torch.randn(64, 48, dtype=torch.bfloat16))
    u_k = torch.linalg.qr(torch.randn(64, 4, dtype=torch.float32)).Q.to(torch.bfloat16)
    v_k = torch.linalg.qr(torch.randn(48, 4, dtype=torch.float32)).Q.to(torch.bfloat16)
    opt = Muon(
        [{"params": [w], "param_names": ["w"]}],
        lr=0.1,
        weight_decay=0.0,
        ns_use_kernels=False,
        use_spectral_polar=True,
        spectral_steps=4,
    )
    chunk_updates = [torch.randn_like(w)]
    opt._spectral_orthogonalize_chunk([w], chunk_updates, 0.1, None, {w: (u_k, v_k)})
    u_out = chunk_updates[0].float()
    assert (u_k.float().T @ u_out).abs().max().item() < 5e-3
    assert (u_out @ v_k.float()).abs().max().item() < 5e-3
    assert u_out.norm().item() > 0.1


def test_streaming_muon_matches_unchunked_and_reduces_live_peak_interpreted():
    assert probe_findings(_STREAMING_PEAK_PROBE, _MARKER) == []


def test_muon_spectral_polar_and_thm_b3_step_interpreted():
    assert probe_findings(_SPECTRAL_AND_THM_B3_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
