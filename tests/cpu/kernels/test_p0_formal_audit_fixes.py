#!/usr/bin/env python
"""CPU regression tests for the seven formal-audit P0/P1 kernel, optimizer, and merger fixes."""

from __future__ import annotations

import ast
import gc
import inspect
import json
import os
import subprocess
import sys
import weakref
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from safetensors.torch import save_file

import halo.kernels.adapter_pack as adapter_pack_mod
import halo.kernels.grpo_score_centering as grpo_sc_mod
import halo.kernels.muse_spark_residual_gate as muse_rg_mod
import halo.kernels.softcap_linear_ce as softcap_mod
import halo.optimizers.muon as muon_mod
from scripts.environments.preparation.merge_m8_fast import (
    build_m8_fast_checkpoint_streaming,
    derive_h10_key,
    keyed_stochastic_round_fp32_to_bf16,
    merge_peft_model_m8_fast,
    stochastic_round_fp32_to_bf16,
    validate_h10_splitmix1_keys,
)


def _run_triton_interp(code: str, sentinel: str) -> None:
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and sentinel in proc.stdout, (
        f"Triton interpreter probe failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


# ---------------------------------------------------------------------------
# 1. halo/kernels/softcap_linear_ce.py: M_chunk clamp + SM120 99 KiB guard
# ---------------------------------------------------------------------------


def test_softcap_linear_ce_sm120_smem_guard_and_datacenter_tiers() -> None:
    # Datacenter Hopper / Blackwell (228 KiB SMEM) keeps aggressive ns=3 tiles.
    for cc in ((9, 0), (10, 0), (10, 3)):
        assert softcap_mod._fwd_tile_config(2048, 65536, 2048, cc, False) == (128, 256, 64, 8, 3)
        assert softcap_mod._fwd_tile_config(1024, 65536, 2048, cc, False) == (64, 256, 64, 8, 3)
        assert softcap_mod._dh_tile_config(2048, 65536, 2048, cc, False)[:5] == (128, 128, 64, 8, 3)
        assert softcap_mod._dw_tile_config(65536, 2048, cc, False) == (128, 256, 64, 8, 3)

    # SM120 workstation Blackwell (99 KiB SMEM limit) falls back to safe 64x128x64, nw=4, ns=2.
    sm120_limit_bytes = 99 * 1024
    for cc in ((12, 0), (12, 1)):
        fwd = softcap_mod._fwd_tile_config(2048, 65536, 2048, cc, False)
        dh = softcap_mod._dh_tile_config(2048, 65536, 2048, cc, False)
        dw = softcap_mod._dw_tile_config(65536, 2048, cc, False)
        assert fwd == (64, 128, 64, 4, 2)
        assert dh[:5] == (64, 128, 64, 4, 2)
        assert dw == (64, 128, 64, 4, 2)
        for bm, bn, bk, _nw, ns in (fwd, dh[:5], dw):
            assert (bm * bk + bn * bk) * 2 * ns <= sm120_limit_bytes

    # Pre-Hopper SM80/SM89 fallback remains unchanged.
    assert softcap_mod._fwd_tile_config(2048, 65536, 2048, (8, 0), False) == (64, 128, 32, 4, 3)
    assert softcap_mod._dw_tile_config(65536, 2048, (8, 9), False) == (64, 128, 32, 4, 3)


_SOFTCAP_M_CHUNK_PROBE = """
import torch
import triton
from halo.kernels.softcap_linear_ce import _pred_gemm_dh_kernel, _pred_gemm_fwd_u_kernel

torch.manual_seed(17)
N_ACT, M_CHUNK, V, H = 24, 10, 32, 16
BM, BN, BK = 16, 16, 16  # M_CHUNK (10) is NOT divisible by BM (16), mirroring chunk_size=1088 with BM=128.

h_act = torch.randn(N_ACT, H, dtype=torch.float32)
w = torch.randn(V, H, dtype=torch.float32)
bias = torch.randn(V, dtype=torch.float32)
n_act_dev = torch.tensor([N_ACT], dtype=torch.int32)

# Canary rows [M_CHUNK : M_CHUNK + BM] catch any OOB write past l_view = u_full[:M_CHUNK].
u_full = torch.full((M_CHUNK + BM, V), 999.0, dtype=torch.float32)
l_view = u_full[:M_CHUNK]

_pred_gemm_fwd_u_kernel[(triton.cdiv(M_CHUNK, BM), triton.cdiv(V, BN))](
    h_act,
    w,
    bias,
    l_view,
    n_act_dev,
    0,
    M_CHUNK,
    V,
    H=H,
    stride_hm=h_act.stride(0),
    stride_hh=h_act.stride(1),
    stride_wv=w.stride(0),
    stride_wh=w.stride(1),
    stride_um=l_view.stride(0),
    stride_un=l_view.stride(1),
    HAS_BIAS=True,
    EVEN_K=True,
    USE_IEEE=True,
    BM=BM,
    BN=BN,
    BK=BK,
    GROUP_M=8,
)
ref_u = h_act[:M_CHUNK] @ w.t() + bias
torch.testing.assert_close(l_view, ref_u, atol=1e-4, rtol=1e-4)
assert torch.equal(u_full[M_CHUNK:], torch.full((BM, V), 999.0)), "OOB write past M_chunk in _pred_gemm_fwd_u_kernel!"

# Verify _pred_gemm_dh_kernel clamps to M_chunk for both SPLIT_K=1 and SPLIT_K=2 (atomic_add path).
du_full = torch.randn(M_CHUNK + BM, V, dtype=torch.float32)
du_view = du_full[:M_CHUNK]
ref_dh = du_view @ w
for split_k in (1, 2):
    dh_act = torch.zeros(N_ACT, H, dtype=torch.float32)
    dh_act[M_CHUNK:] = -77.0
    _pred_gemm_dh_kernel[(triton.cdiv(M_CHUNK, BM), triton.cdiv(H, BN), split_k)](
        du_view,
        w,
        dh_act,
        n_act_dev,
        0,
        M_CHUNK,
        V,
        N_out=H,
        stride_am=du_view.stride(0),
        stride_ak=du_view.stride(1),
        stride_bk=w.stride(0),
        stride_bn=w.stride(1),
        stride_cm=dh_act.stride(0),
        stride_cn=dh_act.stride(1),
        USE_IEEE=True,
        SPLIT_K=split_k,
        BM=BM,
        BN=BN,
        BK=BK,
        GROUP_M=8,
    )
    torch.testing.assert_close(dh_act[:M_CHUNK], ref_dh, atol=1e-4, rtol=1e-4)
    assert torch.equal(dh_act[M_CHUNK:], torch.full((N_ACT - M_CHUNK, H), -77.0)), (
        f"Cross-chunk corruption in _pred_gemm_dh_kernel (SPLIT_K={split_k})!"
    )

# Also verify m_offset >= n_active exits cleanly without touching output buffers.
u_idle = torch.full((M_CHUNK, V), -13.0, dtype=torch.float32)
_pred_gemm_fwd_u_kernel[(triton.cdiv(M_CHUNK, BM), triton.cdiv(V, BN))](
    h_act, w, bias, u_idle, n_act_dev, N_ACT, M_CHUNK, V,
    H=H, stride_hm=h_act.stride(0), stride_hh=h_act.stride(1),
    stride_wv=w.stride(0), stride_wh=w.stride(1), stride_um=u_idle.stride(0), stride_un=u_idle.stride(1),
    HAS_BIAS=True, EVEN_K=True, USE_IEEE=True, BM=BM, BN=BN, BK=BK, GROUP_M=8,
)
assert torch.equal(u_idle, torch.full((M_CHUNK, V), -13.0))

print("SOFTCAP_M_CHUNK_OK")
"""


def test_softcap_linear_ce_m_chunk_clamp_prevents_oob_and_cross_chunk_corruption() -> None:
    _run_triton_interp(_SOFTCAP_M_CHUNK_PROBE, "SOFTCAP_M_CHUNK_OK")


# ---------------------------------------------------------------------------
# 2. halo/kernels/adapter_pack.py: keep_alive retention across kernel launches
# ---------------------------------------------------------------------------


def test_adapter_pack_retains_converted_tensors_across_triton_launches(monkeypatch) -> None:
    created_refs: list[tuple[int, weakref.ReferenceType[torch.Tensor]]] = []
    orig_to = torch.Tensor.to

    def tracking_to(self, *args, **kwargs):
        res = orig_to(self, *args, **kwargs)
        if res is not self and res.dtype == torch.bfloat16:
            created_refs.append((res.data_ptr(), weakref.ref(res)))
        return res

    # Simulate pinned CPU empty + stream sync without requiring a CUDA GPU.
    orig_empty = torch.empty

    def cpu_empty(*size, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_empty(*size, **kwargs)

    class _FakeStream:
        def synchronize(self) -> None:
            pass

    seen_live_at_launch: list[dict[int, bool]] = []

    def make_fake_kernel():
        class _FakeKernel:
            def __getitem__(self, _grid):
                def _launch(src_ptrs_tensor, *_args, **_kwargs):
                    gc.collect()
                    ptrs = [int(p) for p in src_ptrs_tensor.tolist()]
                    ref_by_ptr = dict(created_refs)
                    seen_live_at_launch.append({p: (ref_by_ptr[p]() is not None) for p in ptrs if p in ref_by_ptr})

                return _launch

        return _FakeKernel()

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: _FakeStream())
    monkeypatch.setattr(adapter_pack_mod, "_batched_expert_lora_a_transpose_kernel", make_fake_kernel())
    monkeypatch.setattr(
        adapter_pack_mod, "_batched_expert_lora_b_scale_interleave_transpose_kernel", make_fake_kernel()
    )
    monkeypatch.setattr(adapter_pack_mod, "_batched_2d_attn_scale_copy_kernel", make_fake_kernel())
    monkeypatch.setattr(torch.Tensor, "to", tracking_to)

    # 1. pack_expert_wire_adapters_gpu with fp32 tensors (forcing .to(bfloat16).contiguous() temporaries).
    expert_specs = [
        ("layer0.gate_up.lora_A", "gate_up_proj", "A", (2, 8, 4), [torch.randn(2, 8, 4, dtype=torch.float32)]),
        ("layer0.gate_up.lora_B", "gate_up_proj", "B", (2, 4, 8), [torch.randn(2, 4, 8, dtype=torch.float32)]),
        ("layer1.down.lora_A", "down_proj", "A", (2, 8, 4), [torch.randn(2, 8, 4, dtype=torch.float32)]),
    ]
    out_exp = adapter_pack_mod.pack_expert_wire_adapters_gpu(expert_specs, 2.0, ep_size=1, device=torch.device("cpu"))
    assert set(out_exp.keys()) == {"layer0.gate_up.lora_A", "layer0.gate_up.lora_B", "layer1.down.lora_A"}
    assert len(seen_live_at_launch) == 2  # A kernel + B kernel
    assert all(seen_live_at_launch[0].values()) and len(seen_live_at_launch[0]) == 2
    assert all(seen_live_at_launch[1].values()) and len(seen_live_at_launch[1]) == 1

    # 2. pack_attn_wire_adapters_gpu with fp32 + non-contiguous bf16 tensors.
    created_refs.clear()
    seen_live_at_launch.clear()
    attn_tensors = [
        ("layers.0.q_proj.lora_A.weight", torch.randn(4, 8, dtype=torch.float32)),
        ("layers.0.q_proj.lora_B.weight", torch.randn(8, 4, dtype=torch.float32)),
        ("layers.0.k_proj.lora_A.weight", torch.randn(8, 4, dtype=torch.bfloat16).t()),
    ]
    out_attn = adapter_pack_mod.pack_attn_wire_adapters_gpu(attn_tensors, 2.0, device=torch.device("cpu"))
    assert len(out_attn) == 3
    assert len(seen_live_at_launch) == 1
    assert all(seen_live_at_launch[0].values()) and len(seen_live_at_launch[0]) >= 2


# ---------------------------------------------------------------------------
# 3. scripts/environments/preparation/merge_m8_fast.py: THM-H10 keyed SR
# ---------------------------------------------------------------------------


class _MiniGate(nn.Module):
    def __init__(self, hidden: int = 16, rank: int = 8, *, fp32_gates: bool = True) -> None:
        super().__init__()
        gate_dt = torch.float32 if fp32_gates else torch.bfloat16
        self.down_proj = nn.Linear(2 * hidden, rank, bias=False, dtype=torch.bfloat16)
        self.forget_gate_proj = nn.Linear(rank, hidden, bias=False, dtype=gate_dt)
        self.message_gate_proj = nn.Linear(rank, hidden, bias=False, dtype=gate_dt)


class _MiniAttn(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Module()
        self.q_proj.linear = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Module()
        self.k_proj.linear = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)


class _MiniLayer(nn.Module):
    def __init__(self, hidden: int = 16, rank: int = 8, *, fp32_gates: bool = True) -> None:
        super().__init__()
        self.self_attn = _MiniAttn(hidden)
        self.q_message_gate = _MiniGate(hidden, rank, fp32_gates=fp32_gates)


class _MiniModel(nn.Module):
    def __init__(self, *, fp32_gates: bool = True) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MiniLayer(fp32_gates=fp32_gates), _MiniLayer(fp32_gates=fp32_gates)])


def test_m8_fast_h10_keyed_sr_tp_sharding_invariance_and_inmem_streaming_parity(tmp_path: Path) -> None:
    # 1. Canonical injective key derivation matches across HF PEFT, HF state_dict, and raw ThinkingMachines paths.
    k_peft = derive_h10_key("base_model.model.model.layers.6.self_attn.q_proj.linear")
    k_hf = derive_h10_key("model.layers.6.self_attn.q_proj.linear.weight")
    k_raw = derive_h10_key("model.llm.layers.6.attn.wq_du.weight")
    assert k_peft == k_hf == k_raw == (6, 0)
    assert derive_h10_key("model.layers.6.q_message_gate.down_proj.weight") == derive_h10_key(
        "model.llm.layers.6.controllers.attn.down_weight"
    )
    assert derive_h10_key("model.layers.0.self_attn.q_proj.linear") != derive_h10_key(
        "model.layers.0.self_attn.k_proj.linear"
    )

    with pytest.raises(ValueError, match="depth"):
        validate_h10_splitmix1_keys(row_max=0, row_min=0, depth=1 << 13, stream=0, col_hi=0)
    with pytest.raises(ValueError, match="stream"):
        validate_h10_splitmix1_keys(row_max=0, row_min=0, depth=0, stream=8, col_hi=0)

    # 2. TP=2 and TP=4 row + column sharding invariance (including unaligned column offsets).
    torch.manual_seed(99)
    w = torch.randn(16, 27, dtype=torch.float32)
    full_sr = keyed_stochastic_round_fp32_to_bf16(w, seed=42, depth=6, stream=0)
    row_shards = [
        keyed_stochastic_round_fp32_to_bf16(w[r0 : r0 + 4], seed=42, depth=6, stream=0, row_offset=r0)
        for r0 in range(0, 16, 4)
    ]
    assert torch.equal(torch.cat(row_shards, dim=0), full_sr)

    col_splits = [(0, 5), (5, 11), (11, 20), (20, 27)]
    col_shards = [
        keyed_stochastic_round_fp32_to_bf16(w[:, c0:c1], seed=42, depth=6, stream=0, col_offset=c0)
        for c0, c1 in col_splits
    ]
    assert torch.equal(torch.cat(col_shards, dim=1), full_sr)

    # 0-D scalar + empty tensor + default seed path work cleanly.
    s0 = stochastic_round_fp32_to_bf16(torch.tensor(1.001, dtype=torch.float32), seed=7)
    assert s0.shape == () and s0.dtype == torch.bfloat16
    assert keyed_stochastic_round_fp32_to_bf16(torch.empty((0, 4)), seed=7).shape == (0, 4)

    # 3. Bit-exact parity between in-memory merge_peft_model_m8_fast and streaming build_m8_fast_checkpoint_streaming
    #    across BOTH mode="m8_fast" and mode="sr" (even with non-native bf16 loop gates and reversed shard splits).
    for mode, fp32_gates in (("m8_fast", True), ("sr", False)):
        torch.manual_seed(77)
        base_inmem = _MiniModel(fp32_gates=fp32_gates)
        base_sd = {k: v.clone() for k, v in base_inmem.state_dict().items()}

        cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["linear", "down_proj", "forget_gate_proj", "message_gate_proj"],
        )
        peft_model = get_peft_model(base_inmem, cfg)
        adapter_sd: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, mod in peft_model.named_modules():
                if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and len(mod.lora_A) > 0:
                    nn.init.normal_(mod.lora_A["default"].weight, std=0.05)
                    nn.init.normal_(mod.lora_B["default"].weight, std=0.05)
                    adapter_sd[f"{name}.lora_A.weight"] = mod.lora_A["default"].weight.detach().clone()
                    adapter_sd[f"{name}.lora_B.weight"] = mod.lora_B["default"].weight.detach().clone()

        merged_inmem, inmem_stats = merge_peft_model_m8_fast(peft_model, mode=mode, sr_seed=1234)
        assert inmem_stats["sr_backend"] == "h10_splitmix1"

        # Save base across two intentionally non-alphabetical shards to test shard-order invariance.
        run_dir = tmp_path / f"run_{mode}"
        base_dir, ad_dir, out_dir = run_dir / "base", run_dir / "adapter", run_dir / "out"
        base_dir.mkdir(parents=True)
        ad_dir.mkdir(parents=True)
        keys_rev = sorted(base_sd.keys(), reverse=True)
        mid = len(keys_rev) // 2
        save_file({k: base_sd[k] for k in keys_rev[:mid]}, str(base_dir / "model-00001-of-00002.safetensors"))
        save_file({k: base_sd[k] for k in keys_rev[mid:]}, str(base_dir / "model-00002-of-00002.safetensors"))
        wmap = {
            **{k: "model-00001-of-00002.safetensors" for k in keys_rev[:mid]},
            **{k: "model-00002-of-00002.safetensors" for k in keys_rev[mid:]},
        }
        (base_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
        save_file(adapter_sd, str(ad_dir / "adapter_model.safetensors"))
        (ad_dir / "adapter_config.json").write_text(
            json.dumps({"r": 4, "lora_alpha": 8, "fan_in_fan_out": False, "use_rslora": False}),
            encoding="utf-8",
        )

        meta = build_m8_fast_checkpoint_streaming(base_dir, ad_dir, out_dir, mode=mode, sr_seed=1234)
        assert meta["sr_backend"] == "h10_splitmix1"
        if mode == "sr":
            assert meta["down_proj_sr_count"] == 2

        streamed_sd: dict[str, torch.Tensor] = {}
        for shard in sorted(out_dir.glob("model*.safetensors")):
            with safe_open(str(shard), framework="pt") as reader:
                for k in reader.keys():  # noqa: SIM118
                    streamed_sd[k] = reader.get_tensor(k)

        inmem_sd = merged_inmem.state_dict()
        assert set(streamed_sd.keys()) == set(inmem_sd.keys())
        for k, v_inmem in inmem_sd.items():
            v_stream = streamed_sd[k]
            assert v_stream.dtype == v_inmem.dtype, f"dtype mismatch for {k} in mode={mode}"
            assert torch.equal(v_stream, v_inmem), f"0-bit parity broken for {k} in mode={mode}"


# ---------------------------------------------------------------------------
# 4. halo/optimizers/muon.py: int64 offsets + non-contiguous grad reshape
# ---------------------------------------------------------------------------


_MUON_INTERP_PROBE = """
import torch
import triton
from halo.optimizers.muon import Muon, _momentum_nesterov_kernel, _weight_decay_update_kernel

torch.manual_seed(11)
# 1. Direct Triton interpreter check of both kernels with int64 offsets.
n = 300
m = torch.randn(n, dtype=torch.bfloat16)
g = torch.randn(n, dtype=torch.bfloat16)
u = torch.empty_like(m)
m_ref = (0.9 * m.float() + g.float()).to(torch.bfloat16)
u_ref = (0.9 * m_ref.float() + g.float()).to(torch.bfloat16)
_momentum_nesterov_kernel[(triton.cdiv(n, 128),)](
    m, g, u, 0.9, n, m, HAS_SKIP=False, NESTEROV=True, BLOCK_SIZE=128
)
torch.testing.assert_close(m.float(), m_ref.float(), atol=2e-2, rtol=2e-2)
torch.testing.assert_close(u.float(), u_ref.float(), atol=2e-2, rtol=2e-2)

p = torch.ones(n, dtype=torch.bfloat16)
u_small = torch.full((n,), 0.01, dtype=torch.bfloat16)
_weight_decay_update_kernel[(triton.cdiv(n, 128),)](
    p, u_small, 0.99, n, 42, p, HAS_SKIP=False, BLOCK_SIZE=128
)
assert torch.isfinite(p).all()
assert abs(float(p.float().mean().item()) - 0.98) < 5e-3

# 2. _nesterov_updates handles non-contiguous transposed 2D grad and strided (1, 32) grad without crashing.
p_t = torch.nn.Parameter(torch.randn(8, 16, dtype=torch.bfloat16))
p_t.grad = torch.randn(16, 8, dtype=torch.bfloat16).t()
assert not p_t.grad.is_contiguous()

p_s = torch.nn.Parameter(torch.randn(1, 32, dtype=torch.bfloat16))
p_s.grad = torch.randn(1, 64, dtype=torch.bfloat16)[:, ::2]
assert not p_s.grad.is_contiguous()

opt = Muon(
    params=[{"params": [p_t, p_s], "param_names": ["p_t", "p_s"]}],
    lr=1e-3,
    weight_decay=0.0,
    momentum=0.9,
    nesterov=True,
    ns_use_kernels=False,
)
opt.state[p_t]["momentum"] = torch.zeros_like(p_t)
opt.state[p_s]["momentum"] = torch.zeros_like(p_s)
updates = opt._nesterov_updates([p_t, p_s], momentum=0.9, nesterov=True, skip=None)
torch.testing.assert_close(updates[0].float(), p_t.grad.float() * 1.9, atol=2e-2, rtol=2e-2)
torch.testing.assert_close(updates[1].float(), p_s.grad.float() * 1.9, atol=2e-2, rtol=2e-2)

print("MUON_INT64_RESHAPE_OK")
"""


def test_muon_int64_offsets_and_non_contiguous_grad_reshape() -> None:
    src = inspect.getsource(muon_mod)
    tree = ast.parse(src)
    fn_by_name = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for kname in ("_momentum_nesterov_kernel", "_weight_decay_update_kernel"):
        ksrc = ast.get_source_segment(src, fn_by_name[kname]) or ""
        assert "pid.to(tl.int64)" in ksrc and "tl.arange(0, BLOCK_SIZE).to(tl.int64)" in ksrc
    _run_triton_interp(_MUON_INTERP_PROBE, "MUON_INT64_RESHAPE_OK")


# ---------------------------------------------------------------------------
# 5. halo/kernels/muse_spark_residual_gate.py: specialize static inner dim D
# ---------------------------------------------------------------------------


def test_muse_spark_residual_gate_specializes_inner_dim_d() -> None:
    src = inspect.getsource(muse_rg_mod)
    tree = ast.parse(src)
    found: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_rg_fwd_kernel",
            "_rg_bwd_kernel",
            "_rg_reduce_kernel",
        ):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple)):
                            found[node.name] = [elt.value for elt in kw.value.elts if isinstance(elt, ast.Constant)]
    assert found == {
        "_rg_fwd_kernel": ["M"],
        "_rg_bwd_kernel": ["M"],
        "_rg_reduce_kernel": ["NB"],
    }
    if muse_rg_mod._HAS_TRITON:
        for kname in ("_rg_fwd_kernel", "_rg_bwd_kernel", "_rg_reduce_kernel"):
            kern = getattr(muse_rg_mod, kname)
            d_param = next(p for p in kern.params if p.name == "D")
            assert not d_param.do_not_specialize, f"{kname} must specialize inner dim D"
    for aligned_d in (512, 1024, 4096):
        block_d, _nw, _n_d, _rows, _n_m, col_mask = muse_rg_mod._tile_cfg(256, aligned_d)
        assert block_d == 512 and col_mask is False
    for unaligned_d in (70, 133, 600):
        _block_d, _nw, _n_d, _rows, _n_m, col_mask = muse_rg_mod._tile_cfg(256, unaligned_d)
        assert col_mask is True


# ---------------------------------------------------------------------------
# 6. halo/kernels/lowp/block_fp8_triton.py: +-inf guard matches eager frexp
# ---------------------------------------------------------------------------


_BLOCK_FP8_INF_PROBE = """
import torch
from halo.kernels.lowp.block_fp8 import BLOCK, quantize_block_fp8
from halo.kernels.lowp.block_fp8_triton import quantize_block_fp8_triton

for dtype in (torch.float32, torch.float16, torch.bfloat16):
    w = torch.randn(130, 140, dtype=dtype)
    # Block (0, 0): +inf alongside finite values must keep scale=1.0 (not 2^120 wiping out finite weights).
    w[0, 0] = float("inf")
    w[0, 1] = 1.0
    w[0, 2] = -2.5
    w[0, 3] = 448.0
    w[0, 4] = -500.0
    # Block (0, 1): -inf alongside finite values.
    w[0, 128] = float("-inf")
    w[0, 129] = 3.5
    # Block (1, 0): both +inf and NaN.
    w[128, 0] = float("inf")
    w[128, 1] = float("nan")
    w[128, 2] = -1.25

    ref_q, ref_s = quantize_block_fp8(w)
    tri_q, tri_s = quantize_block_fp8_triton(w, BLOCK)
    assert torch.equal(tri_s, ref_s), f"scale mismatch for {dtype}: {tri_s} vs {ref_s}"
    assert float(tri_s[0, 0].item()) == 1.0 and float(tri_s[0, 1].item()) == 1.0 and float(tri_s[1, 0].item()) == 1.0
    assert torch.equal(tri_q.view(torch.uint8), ref_q.view(torch.uint8)), f"bit mismatch for {dtype}"
    # Finite weights inside the +inf block must NOT be wiped out to 0.0!
    assert float(tri_q[0, 1].float().item()) == 1.0
    assert float(tri_q[0, 2].float().item()) == -2.5
    assert float(tri_q[0, 129].float().item()) == 3.5

print("BLOCK_FP8_INF_OK")
"""


def test_block_fp8_triton_inf_matches_eager_without_wiping_block() -> None:
    _run_triton_interp(_BLOCK_FP8_INF_PROBE, "BLOCK_FP8_INF_OK")


# ---------------------------------------------------------------------------
# 7. halo/kernels/grpo_score_centering.py: mixed-dtype guard + promotion
# ---------------------------------------------------------------------------


class _FakeCudaTensorProxy:
    """Minimal proxy matching ``_can_use_triton_grpo_score_centering`` attribute checks without a GPU."""

    is_cuda = True

    def __init__(self, dtype: torch.dtype, shape: tuple[int, ...], device: str = "cuda:0") -> None:
        self.dtype = dtype
        self.shape = shape
        self.device = device

    def dim(self) -> int:
        return len(self.shape)


def test_grpo_score_centering_mixed_dtype_dispatch_guard(monkeypatch) -> None:
    monkeypatch.setenv("HALO_FUSED_GRPO_SCORE_CENTERING", "1")
    hm = _FakeCudaTensorProxy(torch.bool, (4, 8))
    act = _FakeCudaTensorProxy(torch.bool, (4,))

    # Homogeneous dtypes qualify for Triton dispatch.
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        assert grpo_sc_mod._can_use_triton_grpo_score_centering(
            _FakeCudaTensorProxy(dt, (4,)),
            _FakeCudaTensorProxy(dt, (4, 8)),
            _FakeCudaTensorProxy(dt, (4,)),
            _FakeCudaTensorProxy(dt, (4, 8)),
            hm,
            act,
            tis_clip=2.0,
            eps=1e-6,
        )

    # Mixed bf16/fp32 inputs must fall back to eager so all 6 outputs keep exact PyTorch dtype promotion.
    mixed_cases = [
        (torch.bfloat16, torch.bfloat16, torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16, torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.float32),
        (torch.float32, torch.float32, torch.bfloat16, torch.float32),
        (torch.float32, torch.float32, torch.float32, torch.bfloat16),
    ]
    for d_lpy, d_lph, d_qy, d_qh in mixed_cases:
        assert not grpo_sc_mod._can_use_triton_grpo_score_centering(
            _FakeCudaTensorProxy(d_lpy, (4,)),
            _FakeCudaTensorProxy(d_lph, (4, 8)),
            _FakeCudaTensorProxy(d_qy, (4,)),
            _FakeCudaTensorProxy(d_qh, (4, 8)),
            hm,
            act,
            tis_clip=2.0,
            eps=1e-6,
        )


_GRPO_MIXED_DTYPE_PROBE = """
import torch
from halo.kernels import grpo_score_centering as sc

torch.manual_seed(55)
shape, K = (12,), 8
lp_y_r = (-torch.rand(*shape, dtype=torch.bfloat16) * 2.0 - 0.1).requires_grad_(True)
lp_h_r = (torch.log_softmax(torch.randn(*shape, K), dim=-1).to(torch.bfloat16) - 0.15).requires_grad_(True)
# Sub-bf16-ULP precision in fp32 sampler logps (would silently truncate if Triton wrote bf16!).
q_y = lp_y_r.detach().float() + 0.00137
q_h = torch.log_softmax(torch.randn(*shape, K, dtype=torch.float32), dim=-1) - 0.15
hm = torch.ones(*shape, K, dtype=torch.bool)
act = torch.ones(*shape, dtype=torch.bool)

lp_y_t = lp_y_r.detach().clone().requires_grad_(True)
lp_h_t = lp_h_r.detach().clone().requires_grad_(True)

r_out = sc.eager_grpo_score_centering_tis(lp_y_r, lp_h_r, q_y, q_h, hm, act, tis_clip=2.0, eps=1e-6)
t_out = sc._run_triton_grpo_score_centering_tis(lp_y_t, lp_h_t, q_y, q_h, hm, act, tis_clip=2.0, eps=1e-6)

# Promoted Triton outputs must be float32 (never truncated to bfloat16) and match eager values.
assert all(t.dtype == torch.float32 for t in t_out)
assert r_out[0].dtype == torch.float32
torch.testing.assert_close(t_out[0], r_out[0], atol=1e-3, rtol=1e-3)
torch.testing.assert_close(t_out[5], r_out[5], atol=1e-5, rtol=1e-5)

g = torch.randn_like(r_out[0])
(r_out[0] * g).sum().backward()
(t_out[0] * g).sum().backward()
assert lp_y_t.grad.dtype == torch.bfloat16 and lp_h_t.grad.dtype == torch.bfloat16
torch.testing.assert_close(lp_y_t.grad.float(), lp_y_r.grad.float(), atol=2e-2, rtol=2e-2)
torch.testing.assert_close(lp_h_t.grad.float(), lp_h_r.grad.float(), atol=2e-2, rtol=2e-2)

print("GRPO_MIXED_DTYPE_OK")
"""


def test_grpo_score_centering_direct_triton_promotes_mixed_dtype() -> None:
    _run_triton_interp(_GRPO_MIXED_DTYPE_PROBE, "GRPO_MIXED_DTYPE_OK")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
