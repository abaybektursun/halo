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

"""Deterministic CPU + ``TRITON_INTERPRET=1`` + offline SM90 ptxas tests for
``halo.kernels.inkling2_gated_out_proj`` (Kernel #19) and its wiring into ``halo.models.families.inkling2``."""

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
import triton
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2GatedOutputProjection
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopGatedOutputProjection
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import halo.kernels.inkling2_gated_out_proj as k19_mod
import halo.models.families.inkling2 as inkling2_mod
from halo.kernels.fused_profile import (
    ALL_PROMOTED_ENV_VAR,
    DEFAULT_ON_FUSED_KERNEL_FLAGS,
    get_fused_kernel_spec,
)
from halo.kernels.inkling2_gated_out_proj import (
    eager_gated_out_proj_act,
    fused_gated_out_proj_act,
    fused_gated_out_proj_enabled,
)
from halo.models.families.inkling2 import apply_inkling2_patches


def test_env_flag_registry_and_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = get_fused_kernel_spec("HALO_FUSED_GATED_OUT_PROJ")
    assert spec.module == "halo.kernels.inkling2_gated_out_proj"
    assert spec.default_on is True
    assert spec.read_at_import is False
    assert "HALO_FUSED_GATED_OUT_PROJ" in DEFAULT_ON_FUSED_KERNEL_FLAGS

    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    monkeypatch.delenv("HALO_FUSED_GATED_OUT_PROJ", raising=False)
    assert fused_gated_out_proj_enabled() is True

    monkeypatch.setenv("HALO_FUSED_GATED_OUT_PROJ", "0")
    assert fused_gated_out_proj_enabled() is False

    monkeypatch.delenv("HALO_FUSED_GATED_OUT_PROJ", raising=False)
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    assert fused_gated_out_proj_enabled() is False

    monkeypatch.setenv("HALO_FUSED_GATED_OUT_PROJ", "1")
    assert fused_gated_out_proj_enabled() is True


def test_do_not_specialize_ast() -> None:
    """AST check: both K19 kernels must set do_not_specialize=['N'] to prevent Triton JIT thrashing."""
    src = inspect.getsource(k19_mod)
    tree = ast.parse(src)
    expected = {
        "_gated_out_proj_act_fwd_k": {"N"},
        "_gated_out_proj_act_bwd_k": {"N"},
    }
    found: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected:
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple)):
                            found[node.name] = {
                                elt.value
                                for elt in kw.value.elts
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                            }
    assert found == expected


def test_sm90_ptxas_zero_spill() -> None:
    """Offline SM90 ptxas-blackwell check: 0 B stack frame, 0 B spill stores, 0 B spill loads."""
    target = GPUTarget("cuda", 90, 32)
    ptxas_bin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas-blackwell"
    assert ptxas_bin.is_file(), f"ptxas-blackwell not found at {ptxas_bin}"

    configs = [
        (
            "_gated_out_proj_act_fwd_k",
            {"attn_ptr": "*bf16", "gate_ptr": "*bf16", "out_ptr": "*bf16", "N": "i32"},
            {"BLOCK": 2048, "EVEN_N": True},
            8,
        ),
        (
            "_gated_out_proj_act_fwd_k",
            {"attn_ptr": "*bf16", "gate_ptr": "*bf16", "out_ptr": "*bf16", "N": "i32"},
            {"BLOCK": 512, "EVEN_N": False},
            4,
        ),
        (
            "_gated_out_proj_act_bwd_k",
            {
                "dy_ptr": "*bf16",
                "attn_ptr": "*bf16",
                "gate_ptr": "*bf16",
                "da_ptr": "*bf16",
                "dg_ptr": "*bf16",
                "N": "i32",
            },
            {"BLOCK": 2048, "EVEN_N": True},
            8,
        ),
        (
            "_gated_out_proj_act_bwd_k",
            {
                "dy_ptr": "*fp32",
                "attn_ptr": "*fp32",
                "gate_ptr": "*fp32",
                "da_ptr": "*fp32",
                "dg_ptr": "*fp32",
                "N": "i32",
            },
            {"BLOCK": 1024, "EVEN_N": False},
            8,
        ),
    ]
    for name, sig, consts, nw in configs:
        compiled = triton.compile(
            ASTSource(fn=getattr(k19_mod, name), signature=sig, constexprs=consts),
            target=target,
            options={"num_warps": nw, "num_stages": 3},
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
                f"{name} ({consts}) spilled:\n{proc.stderr}"
            )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_fallback_parity(dtype: torch.dtype) -> None:
    torch.manual_seed(17)
    a = torch.randn(2, 13, 64, dtype=dtype, requires_grad=True)
    g = torch.randn(2, 13, 64, dtype=dtype, requires_grad=True)
    dy = torch.randn_like(a)

    y_ref = eager_gated_out_proj_act(a, g)
    da_ref, dg_ref = torch.autograd.grad(y_ref, (a, g), dy)

    a2 = a.detach().clone().requires_grad_(True)
    g2 = g.detach().clone().requires_grad_(True)
    y_out = fused_gated_out_proj_act(a2, g2)
    da_out, dg_out = torch.autograd.grad(y_out, (a2, g2), dy)

    assert torch.equal(y_out, y_ref)
    assert torch.equal(da_out, da_ref)
    assert torch.equal(dg_out, dg_ref)


@pytest.mark.parametrize("is_loop", [False, True])
def test_inkling2_gated_out_proj_wiring_k11_and_opt_out(monkeypatch: pytest.MonkeyPatch, is_loop: bool) -> None:
    apply_inkling2_patches()
    torch.manual_seed(19)
    if is_loop:
        cfg = Inkling2LoopTextConfig(
            vocab_size=64,
            unpadded_vocab_size=64,
            hidden_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=8,
            sliding_window_size=16,
            rel_extent=16,
            d_rel=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            loop_layer_index_start=2,
            loop_layer_index_end=4,
            loop_num_passes=2,
            loop_gate_rank=8,
            n_layers_per_attn_res_block=2,
        )
        mod = Inkling2LoopGatedOutputProjection(cfg, 4, 8).eval()
    else:
        cfg = Inkling2TextConfig(
            vocab_size=64,
            unpadded_vocab_size=64,
            hidden_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=8,
            sliding_window_size=16,
            rel_extent=16,
            d_rel=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_layers_per_attn_res_block=2,
        )
        mod = Inkling2GatedOutputProjection(cfg, 4, 8).eval()

    attn_out = torch.randn(2, 7, 32)
    hidden = torch.randn(2, 7, 32)
    with torch.no_grad():
        gate_ref = torch.sigmoid(mod.gate_proj(hidden).float())
        ref = mod.linear((attn_out.float() * gate_ref).to(attn_out.dtype))

    calls: list[tuple[int, ...]] = []

    def spy_fused(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        calls.append(tuple(a.shape))
        return eager_gated_out_proj_act(a, g)

    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    monkeypatch.delenv("HALO_FUSED_GATED_OUT_PROJ", raising=False)
    monkeypatch.setattr(inkling2_mod, "fused_gated_out_proj_act", spy_fused)

    # 1. CPU stays on upstream path.
    out_cpu = mod(attn_out, hidden)
    torch.testing.assert_close(out_cpu, ref, rtol=0.0, atol=0.0)
    assert calls == []

    # 2. Fake CUDA dispatches in BOTH no_grad eager decode AND enable_grad training.
    monkeypatch.setattr(k19_mod, "_is_cuda_tensor", lambda _t: True)
    with torch.no_grad():
        out_dec = mod(attn_out, hidden)
    torch.testing.assert_close(out_dec, ref, rtol=0.0, atol=0.0)
    assert len(calls) == 1

    with torch.enable_grad():
        a_g = attn_out.clone().requires_grad_(True)
        h_g = hidden.clone().requires_grad_(True)
        out_tr = mod(a_g, h_g)
        out_tr.sum().backward()
        assert a_g.grad is not None and h_g.grad is not None
    assert len(calls) == 2

    # 3. Hooks on gate_proj & linear still fire when fused activation runs.
    hook_hits: list[str] = []
    h1 = mod.gate_proj.register_forward_hook(lambda _m, _i, o: (hook_hits.append("gate"), o)[1])
    h2 = mod.linear.register_forward_hook(lambda _m, _i, o: (hook_hits.append("linear"), o)[1])
    try:
        with torch.no_grad():
            _ = mod(attn_out, hidden)
    finally:
        h1.remove()
        h2.remove()
    assert hook_hits == ["gate", "linear"]
    assert len(calls) == 3

    # 4. Opt-out via HALO_FUSED_GATED_OUT_PROJ=0 and HALO_FUSED_ALL_PROMOTED=0.
    monkeypatch.setenv("HALO_FUSED_GATED_OUT_PROJ", "0")
    with torch.no_grad():
        _ = mod(attn_out, hidden)
    assert len(calls) == 3

    monkeypatch.delenv("HALO_FUSED_GATED_OUT_PROJ", raising=False)
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    with torch.no_grad():
        _ = mod(attn_out, hidden)
    assert len(calls) == 3

    # 5. K11: torch.compile(fullgraph=True) MUST bypass Triton with 0 custom_op boundaries!
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    torch._dynamo.reset()
    captured: list[torch.fx.GraphModule] = []

    def _cap(gm: torch.fx.GraphModule, _ex):
        captured.append(gm)
        return gm.forward

    compiled = torch.compile(mod, fullgraph=True, backend=_cap)
    with torch.no_grad():
        out_comp = compiled(attn_out, hidden)
    torch.testing.assert_close(out_comp, ref, rtol=1e-5, atol=1e-5)
    assert len(calls) == 3
    for gm in captured:
        for node in gm.graph.nodes:
            assert "gated_out_proj" not in str(node.target)


_INTERP_PROBE = r"""
import torch
import halo.kernels.inkling2_gated_out_proj as k19

torch.manual_seed(42)
k19._is_cuda_tensor = lambda _t: True

# 1. Exact F+B parity across dtypes, even/odd N, misaligned slices, mixed dtypes, and partial requires_grad.
for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2), (torch.float16, 1e-2)):
    for shape in ((1, 1, 17), (2, 16, 16), (4, 32, 32), (1, 64, 65)):
        a = torch.randn(shape, dtype=dtype)
        g = torch.randn(shape, dtype=dtype)
        dy = torch.randn(shape, dtype=dtype)

        # no_grad inference
        with torch.no_grad():
            y_ref = k19.eager_gated_out_proj_act(a, g)
            y_tri = k19.fused_gated_out_proj_act(a, g)
            torch.testing.assert_close(y_tri.float(), y_ref.float(), rtol=tol, atol=tol)

        # full F+B
        a_r, g_r = a.clone().requires_grad_(True), g.clone().requires_grad_(True)
        da_r, dg_r = torch.autograd.grad(k19.eager_gated_out_proj_act(a_r, g_r), (a_r, g_r), dy)

        a_t, g_t = a.clone().requires_grad_(True), g.clone().requires_grad_(True)
        y_t = k19.fused_gated_out_proj_act(a_t, g_t)
        da_t, dg_t = torch.autograd.grad(y_t, (a_t, g_t), dy)

        torch.testing.assert_close(y_t.float(), y_ref.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(da_t.float(), da_r.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(dg_t.float(), dg_r.float(), rtol=tol, atol=tol)

# 2. Mixed dtype (bf16 attn_output, fp32 gate_logits) + misaligned odd slice (N == 512, offset 1) + partial grad.
base_a = torch.randn(513, dtype=torch.bfloat16)
base_g = torch.randn(513, dtype=torch.float32)
a_slice = base_a[1:].clone().requires_grad_(True)
g_slice = base_g[1:].clone().requires_grad_(True)
dy_slice = torch.randn(512, dtype=torch.bfloat16)
y_t = k19.fused_gated_out_proj_act(a_slice, g_slice)
da_t, dg_t = torch.autograd.grad(y_t, (a_slice, g_slice), dy_slice)
a_r = base_a[1:].clone().requires_grad_(True)
g_r = base_g[1:].clone().requires_grad_(True)
y_r = k19.eager_gated_out_proj_act(a_r, g_r)
da_r, dg_r = torch.autograd.grad(y_r, (a_r, g_r), dy_slice)
assert y_t.dtype == torch.bfloat16 and da_t.dtype == torch.bfloat16 and dg_t.dtype == torch.float32
torch.testing.assert_close(y_t.float(), y_r.float(), rtol=2e-2, atol=2e-2)
torch.testing.assert_close(da_t.float(), da_r.float(), rtol=2e-2, atol=2e-2)
torch.testing.assert_close(dg_t.float(), dg_r.float(), rtol=2e-2, atol=2e-2)

# Partial requires_grad
a_only = torch.randn(32, requires_grad=True)
g_const = torch.randn(32, requires_grad=False)
y_p = k19.fused_gated_out_proj_act(a_only, g_const)
(da_p,) = torch.autograd.grad(y_p, (a_only,), torch.ones_like(y_p))
torch.testing.assert_close(da_p, torch.sigmoid(g_const), rtol=1e-5, atol=1e-5)

# 3. Central finite-difference gradient verification (FP32).
a_fd = torch.randn(2, 5, 7, dtype=torch.float32)
g_fd = torch.randn(2, 5, 7, dtype=torch.float32)
w_fd = torch.randn_like(a_fd)
a_t = a_fd.clone().requires_grad_(True)
g_t = g_fd.clone().requires_grad_(True)
loss = (k19.fused_gated_out_proj_act(a_t, g_t) * w_fd).sum()
da_an, dg_an = torch.autograd.grad(loss, (a_t, g_t))

eps = 1e-3
da_num = torch.zeros_like(a_fd)
dg_num = torch.zeros_like(g_fd)
with torch.no_grad():
    for idx in range(a_fd.numel()):
        ap = a_fd.clone(); ap.view(-1)[idx] += eps
        am = a_fd.clone(); am.view(-1)[idx] -= eps
        da_num.view(-1)[idx] = ((k19.fused_gated_out_proj_act(ap, g_fd) - k19.fused_gated_out_proj_act(am, g_fd)) * w_fd).sum() / (2 * eps)
        gp = g_fd.clone(); gp.view(-1)[idx] += eps
        gm = g_fd.clone(); gm.view(-1)[idx] -= eps
        dg_num.view(-1)[idx] = ((k19.fused_gated_out_proj_act(a_fd, gp) - k19.fused_gated_out_proj_act(a_fd, gm)) * w_fd).sum() / (2 * eps)

torch.testing.assert_close(da_an, da_num, rtol=2e-3, atol=2e-3)
torch.testing.assert_close(dg_an, dg_num, rtol=2e-3, atol=2e-3)
print("K19_GATED_OUT_PROJ_INTERP_OK")
"""


def test_triton_interpreter_parity_and_finite_diff() -> None:
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "K19_GATED_OUT_PROJ_INTERP_OK" in proc.stdout, (
        f"K19 interpreter check failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
