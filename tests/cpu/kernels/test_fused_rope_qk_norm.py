#!/usr/bin/env python
"""CPU unit and TRITON_INTERPRET=1 tests for Kernel #17 (``halo.kernels.fused_rope_qk_norm``)."""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import transformers.models.qwen4_exp.modeling_qwen4_exp as qwen4_exp_modeling

import halo.kernels.fused_rope_qk_norm as rope_mod
from halo.distributed.context_parallel.families import (
    Qwen3_5MoeUlyssesAttention,
    Qwen3MoeUlyssesAttention,
    _can_fuse_ulysses_rope_qk_norm,
    _resolve_fusable_qk_rms_norms,
)
from halo.kernels.fused_profile import (
    ALL_PROMOTED_ENV_VAR,
    DEFAULT_ON_FUSED_KERNEL_FLAGS,
    get_fused_kernel_spec,
)
from halo.kernels.fused_rope_qk_norm import (
    eager_rope_qk_norm_scale,
    fused_rope_qk_norm_enabled,
    fused_rope_qk_norm_scale,
)
from halo.models.families.qwen4_exp.sparse_attention import _can_fuse_qsa_rope_qk_norm


def _canonical_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    eps: float = 1e-6,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent reference matching KernelForge's canonical ``fused_rope_qk_norm_scale``."""
    scale_f = 1.0 if scale is None else float(scale)
    half = q.shape[-1] // 2
    c = cos[..., :half].float()
    s = sin[..., :half].float()
    if c.ndim == 2:
        c = c.unsqueeze(0).unsqueeze(2)
        s = s.unsqueeze(0).unsqueeze(2)
    else:
        c = c.unsqueeze(2)
        s = s.unsqueeze(2)

    def _apply(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        n = tf * torch.rsqrt((tf * tf).mean(dim=-1, keepdim=True) + eps) * w.float()
        x1, x2 = n[..., :half], n[..., half:]
        r1 = x1 * c - x2 * s
        r2 = x2 * c + x1 * s
        return (torch.cat([r1, r2], dim=-1) * scale_f).to(t.dtype)

    return _apply(q, q_norm), _apply(k, k_norm)


def test_fused_rope_qk_norm_flag_defaults_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = get_fused_kernel_spec("HALO_FUSED_ROPE_QK_NORM")
    assert spec.default_on is True
    assert spec.module == "halo.kernels.fused_rope_qk_norm"
    assert "HALO_FUSED_ROPE_QK_NORM" in DEFAULT_ON_FUSED_KERNEL_FLAGS

    monkeypatch.delenv("HALO_FUSED_ROPE_QK_NORM", raising=False)
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    assert fused_rope_qk_norm_enabled() is True

    monkeypatch.setenv("HALO_FUSED_ROPE_QK_NORM", "0")
    assert fused_rope_qk_norm_enabled() is False

    monkeypatch.delenv("HALO_FUSED_ROPE_QK_NORM", raising=False)
    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    assert fused_rope_qk_norm_enabled() is False

    # Explicit per-kernel opt-in overrides global HALO_FUSED_ALL_PROMOTED=0.
    monkeypatch.setenv("HALO_FUSED_ROPE_QK_NORM", "1")
    assert fused_rope_qk_norm_enabled() is True


def test_do_not_specialize_ast_and_triton_metadata() -> None:
    src = inspect.getsource(rope_mod)
    tree = ast.parse(src)
    found: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("_fwd_kernel", "_bwd_kernel", "_reduce_kernel"):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple)):
                            found[node.name] = [elt.value for elt in kw.value.elts if isinstance(elt, ast.Constant)]

    expected = {
        "_fwd_kernel": ["S"],
        "_bwd_kernel": ["N", "S"],
        "_reduce_kernel": ["NB"],
    }
    assert found == expected
    if rope_mod._HAS_TRITON:
        assert rope_mod._fwd_kernel_autotuned.fn is rope_mod._fwd_kernel
        assert rope_mod._bwd_kernel_autotuned.fn is rope_mod._bwd_kernel
        for kname, expected_dns in found.items():
            kern = getattr(rope_mod, kname)
            dns_params = [p.name for p in kern.params if p.do_not_specialize]
            assert dns_params == expected_dns, f"{kname} mismatch: {dns_params} vs {expected_dns}"
            for static_name in ("D", "HALF", "BLOCK_HALF", "BLOCK_H", "BLOCK_D", "BLOCK_C"):
                matches = [p for p in kern.params if p.name == static_name]
                if matches:
                    assert matches[0].is_constexpr and not matches[0].do_not_specialize


@pytest.mark.parametrize("head_dim", [48, 64, 96, 128, 192, 256])
@pytest.mark.parametrize("heads", [(4, 4), (6, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale", [None, 0.0613])
def test_eager_and_public_api_cpu_parity(
    head_dim: int,
    heads: tuple[int, int],
    dtype: torch.dtype,
    scale: float | None,
) -> None:
    torch.manual_seed(17 + head_dim)
    B, S = 2, 7
    hq, hk = heads
    q = torch.randn(B, S, hq, head_dim, dtype=dtype, requires_grad=True)
    k = torch.randn(B, S, hk, head_dim, dtype=dtype, requires_grad=True)
    cos = torch.randn(S, head_dim // 2, dtype=dtype)
    sin = torch.randn(S, head_dim // 2, dtype=dtype)
    qw = torch.randn(head_dim, dtype=dtype, requires_grad=True)
    kw = torch.randn(head_dim, dtype=dtype, requires_grad=True)

    q2, k2, qw2, kw2 = [t.detach().clone().requires_grad_(True) for t in (q, k, qw, kw)]
    oq_ref, ok_ref = _canonical_reference(q, k, cos, sin, qw, kw, eps=2e-6, scale=scale)
    oq_out, ok_out = fused_rope_qk_norm_scale(q2, k2, cos, sin, qw2, kw2, eps=2e-6, scale=scale)

    assert oq_out.dtype == dtype and ok_out.dtype == dtype
    tol = 1e-6 if dtype == torch.float32 else 1e-5
    torch.testing.assert_close(oq_out, oq_ref, atol=tol, rtol=tol)
    torch.testing.assert_close(ok_out, ok_ref, atol=tol, rtol=tol)

    gq, gk = torch.randn_like(oq_ref), torch.randn_like(ok_ref)
    ((oq_ref * gq).sum() + (ok_ref * gk).sum()).backward()
    ((oq_out * gq).sum() + (ok_out * gk).sum()).backward()
    for got, exp in ((q2.grad, q.grad), (k2.grad, k.grad), (qw2.grad, qw.grad), (kw2.grad, kw.grad)):
        assert got is not None and exp is not None
        assert got.dtype == exp.dtype
        torch.testing.assert_close(got, exp, atol=tol, rtol=tol)


def test_finite_difference_gradcheck_eager_fp32() -> None:
    torch.manual_seed(101)
    B, S, hq, hk, D = 2, 3, 3, 2, 12
    q = torch.randn(B, S, hq, D, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, S, hk, D, dtype=torch.float64, requires_grad=True)
    cos = torch.randn(B, S, D // 2, dtype=torch.float64)
    sin = torch.randn(B, S, D // 2, dtype=torch.float64)
    qw = torch.randn(D, dtype=torch.float64, requires_grad=True)
    kw = torch.randn(D, dtype=torch.float64, requires_grad=True)

    # Check exact analytical gradients of eager_rope_qk_norm_scale against central finite differences.
    # (eager computes in float32 internally, so use float32-scale eps/atol.)
    def fn(q_in, k_in, qw_in, kw_in):
        oq, ok = eager_rope_qk_norm_scale(
            q_in.float(), k_in.float(), cos.float(), sin.float(), qw_in.float(), kw_in.float(), eps=1e-5, scale=0.125
        )
        return oq.double(), ok.double()

    assert torch.autograd.gradcheck(fn, (q, k, qw, kw), eps=1e-3, atol=1e-2, rtol=1e-2)


_TRITON_INTERP_PROBE = """
import torch
from halo.kernels.fused_rope_qk_norm import (
    _run_triton_rope_qk_norm_scale,
    eager_rope_qk_norm_scale,
)

torch.manual_seed(2026)

# 1. Full forward + backward parity across non-pow2 D, MHA + GQA, BF16 + FP32, scale=None and scale!=1.0,
#    2D half cos/sin and 3D duplicated HF cos/sin.
cases = [
    (48, 4, 4, torch.float32, 0.0613, "2d_half"),
    (48, 6, 2, torch.bfloat16, 0.0613, "2d_half"),
    (64, 4, 4, torch.float16, None, "3d_full"),
    (96, 5, 3, torch.float32, 0.125, "3d_half"),
    (96, 6, 2, torch.bfloat16, 0.125, "2d_full"),
    (128, 4, 2, torch.bfloat16, None, "3d_full"),
    (192, 4, 4, torch.float32, 0.0613, "2d_half"),
    (192, 6, 2, torch.bfloat16, 0.0613, "3d_full"),
    (256, 4, 2, torch.float16, 0.0613, "2d_half"),
]

for D, hq, hk, dt, scale, cs_mode in cases:
    B, S = 2, 5
    q_r = torch.randn(B, S, hq, D, dtype=dt, requires_grad=True)
    k_r = torch.randn(B, S, hk, D, dtype=dt, requires_grad=True)
    qw_r = torch.randn(D, dtype=dt, requires_grad=True)
    kw_r = torch.randn(D, dtype=dt, requires_grad=True)
    if cs_mode == "2d_half":
        cos = torch.randn(S, D // 2, dtype=dt)
        sin = torch.randn(S, D // 2, dtype=dt)
    elif cs_mode == "2d_full":
        ch = torch.randn(S, D // 2, dtype=dt)
        sh = torch.randn(S, D // 2, dtype=dt)
        cos = torch.cat([ch, ch], dim=-1)
        sin = torch.cat([sh, sh], dim=-1)
    elif cs_mode == "3d_half":
        cos = torch.randn(B, S, D // 2, dtype=dt)
        sin = torch.randn(B, S, D // 2, dtype=dt)
    else:
        ch = torch.randn(B, S, D // 2, dtype=dt)
        sh = torch.randn(B, S, D // 2, dtype=dt)
        cos = torch.cat([ch, ch], dim=-1)
        sin = torch.cat([sh, sh], dim=-1)

    q_t, k_t, qw_t, kw_t = [t.detach().clone().requires_grad_(True) for t in (q_r, k_r, qw_r, kw_r)]
    oq_r, ok_r = eager_rope_qk_norm_scale(q_r, k_r, cos, sin, qw_r, kw_r, eps=2e-6, scale=scale)
    oq_t, ok_t = _run_triton_rope_qk_norm_scale(q_t, k_t, cos, sin, qw_t, kw_t, eps=2e-6, scale=scale)

    assert oq_t.dtype == dt and ok_t.dtype == dt
    tol = 1e-4 if dt == torch.float32 else (5e-3 if dt == torch.float16 else 2e-2)
    torch.testing.assert_close(oq_t.float(), oq_r.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(ok_t.float(), ok_r.float(), atol=tol, rtol=tol)

    gq = torch.randn_like(oq_r)
    gk = torch.randn_like(ok_r)
    ((oq_r * gq).sum() + (ok_r * gk).sum()).backward()
    ((oq_t * gq).sum() + (ok_t * gk).sum()).backward()

    for name, got, exp in (
        ("dq", q_t.grad, q_r.grad),
        ("dk", k_t.grad, k_r.grad),
        ("dqw", qw_t.grad, qw_r.grad),
        ("dkw", kw_t.grad, kw_r.grad),
    ):
        assert got is not None and exp is not None, f"missing {name}"
        assert got.dtype == exp.dtype, f"dtype mismatch for {name}"
        torch.testing.assert_close(got.float(), exp.float(), atol=tol, rtol=tol)

# 2. Central finite-difference verification of the actual Triton backward on non-pow2 GQA (D=48, hq=3, hk=2).
B, S, hq, hk, D = 1, 3, 3, 2, 48
q = torch.randn(B, S, hq, D, dtype=torch.float32, requires_grad=True)
k = torch.randn(B, S, hk, D, dtype=torch.float32, requires_grad=True)
qw = torch.randn(D, dtype=torch.float32, requires_grad=True)
kw = torch.randn(D, dtype=torch.float32, requires_grad=True)
cos = torch.randn(S, D // 2, dtype=torch.float32)
sin = torch.randn(S, D // 2, dtype=torch.float32)
oq, ok = _run_triton_rope_qk_norm_scale(q, k, cos, sin, qw, kw, eps=1e-5, scale=0.25)
gq, gk = torch.randn_like(oq), torch.randn_like(ok)
((oq * gq).sum() + (ok * gk).sum()).backward()

fd_eps = 1e-3
for tensor, grad in ((q, q.grad), (k, k.grad), (qw, qw.grad), (kw, kw.grad)):
    flat = tensor.detach().clone().reshape(-1)
    g_flat = grad.detach().reshape(-1)
    for idx in (0, flat.numel() // 2, flat.numel() - 1):
        with torch.no_grad():
            p = flat.clone()
            p[idx] += fd_eps
            m = flat.clone()
            m[idx] -= fd_eps
            args_p = [q.detach(), k.detach(), qw.detach(), kw.detach()]
            args_m = [q.detach(), k.detach(), qw.detach(), kw.detach()]
            pos = 0 if tensor is q else (1 if tensor is k else (2 if tensor is qw else 3))
            args_p[pos] = p.view_as(tensor)
            args_m[pos] = m.view_as(tensor)
            oqp, okp = _run_triton_rope_qk_norm_scale(args_p[0], args_p[1], cos, sin, args_p[2], args_p[3], eps=1e-5, scale=0.25)
            oqm, okm = _run_triton_rope_qk_norm_scale(args_m[0], args_m[1], cos, sin, args_m[2], args_m[3], eps=1e-5, scale=0.25)
            lp = ((oqp * gq).sum() + (okp * gk).sum()).item()
            lm = ((oqm * gq).sum() + (okm * gk).sum()).item()
            fd = (lp - lm) / (2.0 * fd_eps)
            assert abs(fd - g_flat[idx].item()) < 5e-3, f"FD mismatch at idx={idx}: fd={fd} vs {g_flat[idx].item()}"

# 3. Inference no_grad path (SAVE_IRM=False), one-sided grad (grad_ok=None), and empty sequence S=0.
with torch.no_grad():
    oq_ng, ok_ng = _run_triton_rope_qk_norm_scale(q.detach(), k.detach(), cos, sin, qw.detach(), kw.detach(), eps=1e-5, scale=0.25)
    oq_ng_r, ok_ng_r = eager_rope_qk_norm_scale(q.detach(), k.detach(), cos, sin, qw.detach(), kw.detach(), eps=1e-5, scale=0.25)
    torch.testing.assert_close(oq_ng, oq_ng_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ok_ng, ok_ng_r, atol=1e-4, rtol=1e-4)

q_one = q.detach().clone().requires_grad_(True)
k_one = k.detach().clone().requires_grad_(True)
qw_one = qw.detach().clone().requires_grad_(True)
kw_one = kw.detach().clone().requires_grad_(True)
oq_one, _ok_one = _run_triton_rope_qk_norm_scale(q_one, k_one, cos, sin, qw_one, kw_one, eps=1e-5, scale=0.25)
(oq_one * gq).sum().backward()
assert torch.all(k_one.grad == 0.0) and torch.all(kw_one.grad == 0.0)
torch.testing.assert_close(q_one.grad, q.grad, atol=1e-4, rtol=1e-4)

q_e = torch.empty(2, 0, 4, 64, dtype=torch.bfloat16, requires_grad=True)
k_e = torch.empty(2, 0, 2, 64, dtype=torch.bfloat16, requires_grad=True)
cos_e = torch.empty(0, 32, dtype=torch.bfloat16)
sin_e = torch.empty(0, 32, dtype=torch.bfloat16)
qw_e = torch.ones(64, dtype=torch.bfloat16, requires_grad=True)
kw_e = torch.ones(64, dtype=torch.bfloat16, requires_grad=True)
oq_e, ok_e = _run_triton_rope_qk_norm_scale(q_e, k_e, cos_e, sin_e, qw_e, kw_e)
assert oq_e.shape == q_e.shape and ok_e.shape == k_e.shape
(oq_e.sum() + ok_e.sum()).backward()
assert torch.all(qw_e.grad == 0.0) and torch.all(kw_e.grad == 0.0)

# 4. Zero-copy strided last-dim-contiguous Q/K (exact Qwen3.5 / QSA chunked Q+gate layout, ALL_CONTIG=False)
#    plus mixed-dtype BF16 Q/K with FP32 norm weights and non-last-dim-contiguous fallback.
from halo.kernels.fused_rope_qk_norm import _ensure_last_dim_contiguous

B_s, S_s, hq_s, hk_s, D_s = 2, 5, 6, 2, 96
q_packed_r = torch.randn(B_s, S_s, hq_s, D_s * 2, dtype=torch.bfloat16, requires_grad=True)
q_packed_t = q_packed_r.detach().clone().requires_grad_(True)
q_strided_r, _ = torch.chunk(q_packed_r, 2, dim=-1)
q_strided_t, _ = torch.chunk(q_packed_t, 2, dim=-1)
assert not q_strided_t.is_contiguous() and q_strided_t.stride(-1) == 1
assert _ensure_last_dim_contiguous(q_strided_t) is q_strided_t

k_strided_r = torch.randn(B_s, S_s, hk_s, D_s, dtype=torch.bfloat16, requires_grad=True)
k_strided_t = k_strided_r.detach().clone().requires_grad_(True)
qw_fp32_r = torch.randn(D_s, dtype=torch.float32, requires_grad=True)
kw_fp32_r = torch.randn(D_s, dtype=torch.float32, requires_grad=True)
qw_fp32_t = qw_fp32_r.detach().clone().requires_grad_(True)
kw_fp32_t = kw_fp32_r.detach().clone().requires_grad_(True)
ch_s = torch.randn(B_s, S_s, D_s // 2, dtype=torch.bfloat16)
sh_s = torch.randn(B_s, S_s, D_s // 2, dtype=torch.bfloat16)
cos_s = torch.cat([ch_s, ch_s], dim=-1)
sin_s = torch.cat([sh_s, sh_s], dim=-1)

oq_sr, ok_sr = eager_rope_qk_norm_scale(q_strided_r, k_strided_r, cos_s, sin_s, qw_fp32_r, kw_fp32_r, eps=2e-6, scale=0.0613)
oq_st, ok_st = _run_triton_rope_qk_norm_scale(q_strided_t, k_strided_t, cos_s, sin_s, qw_fp32_t, kw_fp32_t, eps=2e-6, scale=0.0613)
torch.testing.assert_close(oq_st.float(), oq_sr.float(), atol=2e-2, rtol=2e-2)
torch.testing.assert_close(ok_st.float(), ok_sr.float(), atol=2e-2, rtol=2e-2)

# Non-contiguous grad_oq (stride(-1) == 1) in backward as well
gq_packed = torch.randn(B_s, S_s, hq_s, D_s * 2, dtype=torch.bfloat16)
gq_strided = gq_packed[..., :D_s]
gk_strided = torch.randn_like(ok_sr)
((oq_sr * gq_strided).sum() + (ok_sr * gk_strided).sum()).backward()
((oq_st * gq_strided).sum() + (ok_st * gk_strided).sum()).backward()
torch.testing.assert_close(q_packed_t.grad.float(), q_packed_r.grad.float(), atol=2e-2, rtol=2e-2)
torch.testing.assert_close(k_strided_t.grad.float(), k_strided_r.grad.float(), atol=2e-2, rtol=2e-2)
torch.testing.assert_close(qw_fp32_t.grad.float(), qw_fp32_r.grad.float(), atol=2e-2, rtol=2e-2)
torch.testing.assert_close(kw_fp32_t.grad.float(), kw_fp32_r.grad.float(), atol=2e-2, rtol=2e-2)

# Non-last-dim-contiguous tensor (stride(-1) != 1)
q_tlast_r = torch.randn(B_s, S_s, D_s, hq_s, dtype=torch.float32).transpose(2, 3).requires_grad_(True)
q_tlast_t = q_tlast_r.detach().clone().requires_grad_(True)
assert q_tlast_t.stride(-1) != 1
oq_tr, ok_tr = eager_rope_qk_norm_scale(q_tlast_r, k_strided_r.detach().float(), cos_s.float(), sin_s.float(), qw_fp32_r.detach(), kw_fp32_r.detach())
oq_tt, ok_tt = _run_triton_rope_qk_norm_scale(q_tlast_t, k_strided_r.detach().float(), cos_s.float(), sin_s.float(), qw_fp32_r.detach(), kw_fp32_r.detach())
torch.testing.assert_close(oq_tt, oq_tr, atol=1e-4, rtol=1e-4)
torch.testing.assert_close(ok_tt, ok_tr, atol=1e-4, rtol=1e-4)

print("FUSED_ROPE_QK_NORM_INTERP_OK")
"""


def test_triton_interpreter_full_fb_parity_and_edge_cases() -> None:
    if not rope_mod._HAS_TRITON:
        pytest.skip("Triton not installed")
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _TRITON_INTERP_PROBE], capture_output=True, text=True, env=env)
    assert proc.returncode == 0 and "FUSED_ROPE_QK_NORM_INTERP_OK" in proc.stdout, (
        f"Triton interpreter probe failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


def test_qwen4_exp_qsa_wiring_guards_and_numerical_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify QSA's QK-RMSNorm (1 + weight) + full RoPE matches ``fused_rope_qk_norm_scale`` and guards cleanly."""
    torch.manual_seed(7)
    B, S, hq, hk, D = 2, 6, 4, 2, 64

    class _MockQSAModule(nn.Module):
        def __init__(self, *, group_size: int | None = None) -> None:
            super().__init__()
            self.head_dim = D
            self.q_norm = qwen4_exp_modeling.Qwen4ExpTextRMSNorm(D, group_size=group_size, eps=1e-6)
            self.k_norm = qwen4_exp_modeling.Qwen4ExpTextRMSNorm(D, group_size=group_size, eps=1e-6)
            with torch.no_grad():
                self.q_norm.weight.normal_(std=0.25)
                self.k_norm.weight.normal_(std=0.25)

    mod = _MockQSAModule()
    q_raw = torch.randn(B, S, hq, D, dtype=torch.float32, requires_grad=True)
    k_raw = torch.randn(B, S, hk, D, dtype=torch.float32, requires_grad=True)
    half_c = torch.randn(B, S, D // 2, dtype=torch.float32)
    half_s = torch.randn(B, S, D // 2, dtype=torch.float32)
    cos = torch.cat([half_c, half_c], dim=-1)
    sin = torch.cat([half_s, half_s], dim=-1)

    # Stock QSA path
    q_stock, k_stock = qwen4_exp_modeling.apply_rotary_pos_emb(
        mod.q_norm(q_raw).transpose(1, 2),
        mod.k_norm(k_raw).transpose(1, 2),
        cos,
        sin,
    )
    gq, gk = torch.randn_like(q_stock), torch.randn_like(k_stock)
    ((q_stock * gq).sum() + (k_stock * gk).sum()).backward()
    stock_grads = (
        q_raw.grad.clone(),
        k_raw.grad.clone(),
        mod.q_norm.weight.grad.clone(),
        mod.k_norm.weight.grad.clone(),
    )

    # Fused path (eager fallback on CPU exercises the exact 1+weight calling contract)
    q_raw.grad = k_raw.grad = mod.q_norm.weight.grad = mod.k_norm.weight.grad = None
    q_fused, k_fused = fused_rope_qk_norm_scale(
        q_raw,
        k_raw,
        cos,
        sin,
        1.0 + mod.q_norm.weight.float(),
        1.0 + mod.k_norm.weight.float(),
        eps=mod.q_norm.eps,
    )
    q_fused, k_fused = q_fused.transpose(1, 2), k_fused.transpose(1, 2)
    torch.testing.assert_close(q_fused, q_stock, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_fused, k_stock, atol=1e-5, rtol=1e-5)
    ((q_fused * gq).sum() + (k_fused * gk).sum()).backward()
    for got, exp in zip(
        (q_raw.grad, k_raw.grad, mod.q_norm.weight.grad, mod.k_norm.weight.grad),
        stock_grads,
        strict=True,
    ):
        torch.testing.assert_close(got, exp, atol=1e-5, rtol=1e-5)

    # Guard checks with CUDA-mocked plain tensors
    monkeypatch.delenv("HALO_FUSED_ROPE_QK_NORM", raising=False)
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    q_p = torch.empty((B, S, hq, D), dtype=torch.bfloat16)
    k_p = torch.empty((B, S, hk, D), dtype=torch.bfloat16)
    cos_full = torch.empty((B, S, D), dtype=torch.bfloat16)
    cos_partial = torch.empty((B, S, D // 2), dtype=torch.bfloat16)
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
        assert _can_fuse_qsa_rope_qk_norm(mod, q_p, k_p, cos_full, cos_full) is True
        assert _can_fuse_qsa_rope_qk_norm(mod, q_p, k_p, cos_partial, cos_partial) is False
        assert _can_fuse_qsa_rope_qk_norm(_MockQSAModule(group_size=16), q_p, k_p, cos_full, cos_full) is False

        hook = mod.q_norm.register_forward_hook(lambda _m, _i, o: o)
        try:
            assert _can_fuse_qsa_rope_qk_norm(mod, q_p, k_p, cos_full, cos_full) is False
        finally:
            hook.remove()

        mp.setenv("HALO_FUSED_ROPE_QK_NORM", "0")
        assert _can_fuse_qsa_rope_qk_norm(mod, q_p, k_p, cos_full, cos_full) is False


def test_ulysses_qwen3_wiring_guards_and_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Qwen3 & Qwen3.5 Ulysses QK-norm + RoPE guards and parity without forking ``_apply_rotary``."""
    B, S, hq, hk, D = 2, 5, 4, 2, 32

    class _Cfg:
        model_type = "qwen3"
        hidden_size = 64
        num_attention_heads = hq
        num_key_value_heads = hk

    class _Attn(nn.Module):
        def __init__(self, *, zero_centered: bool = False) -> None:
            super().__init__()
            self.config = _Cfg()
            self.layer_idx = 0
            self.head_dim = D
            self.scaling = D**-0.5
            self.attention_dropout = 0.0
            self.is_causal = True
            self.q_proj = nn.Linear(64, hq * (D * 2 if zero_centered else D), bias=False)
            self.k_proj = nn.Linear(64, hk * D, bias=False)
            self.v_proj = nn.Linear(64, hk * D, bias=False)
            self.o_proj = nn.Linear(hq * D, 64, bias=False)
            if zero_centered:
                self.q_norm = qwen4_exp_modeling.Qwen4ExpTextRMSNorm(D, eps=1e-6)
                self.k_norm = qwen4_exp_modeling.Qwen4ExpTextRMSNorm(D, eps=1e-6)
            else:
                self.q_norm = nn.RMSNorm(D, eps=1e-6)
                self.k_norm = nn.RMSNorm(D, eps=1e-6)

    attn_q3 = _Attn(zero_centered=False)
    attn_q35 = _Attn(zero_centered=True)
    res_q3 = _resolve_fusable_qk_rms_norms(attn_q3, D)
    res_q35 = _resolve_fusable_qk_rms_norms(attn_q35, D)
    assert res_q3 is not None and res_q3[0] is attn_q3.q_norm.weight and res_q3[2] == pytest.approx(1e-6)
    assert res_q35 is not None and torch.allclose(res_q35[0], 1.0 + attn_q35.q_norm.weight.float())

    monkeypatch.delenv("HALO_FUSED_ROPE_QK_NORM", raising=False)
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    h_p = torch.empty((B, S, 64), dtype=torch.bfloat16)
    cos_full = torch.empty((B, S, D), dtype=torch.bfloat16)
    cos_partial = torch.empty((B, S, D // 2), dtype=torch.bfloat16)
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
        assert _can_fuse_ulysses_rope_qk_norm(h_p, (cos_full, cos_full), B, S, D) is True
        assert _can_fuse_ulysses_rope_qk_norm(h_p, (cos_partial, cos_partial), B, S, D) is False
        assert _can_fuse_ulysses_rope_qk_norm(h_p, None, B, S, D) is False
        mp.setenv(ALL_PROMOTED_ENV_VAR, "0")
        assert _can_fuse_ulysses_rope_qk_norm(h_p, (cos_full, cos_full), B, S, D) is False

    # Stock CPU parity on both wrappers
    torch.manual_seed(9)
    h = torch.randn(B, S, 64)
    ch = torch.randn(B, S, D // 2)
    sh = torch.randn(B, S, D // 2)
    cos = torch.cat([ch, ch], dim=-1)
    sin = torch.cat([sh, sh], dim=-1)
    w3 = Qwen3MoeUlyssesAttention(attn_q3, cp_group=None, cp_size=2)
    q_s, k_s, _v = w3._project_qkv_and_rotary(h, B, S, (cos, sin))
    q_f, k_f = fused_rope_qk_norm_scale(
        attn_q3.q_proj(h).view(B, S, hq, D),
        attn_q3.k_proj(h).view(B, S, hk, D),
        cos,
        sin,
        attn_q3.q_norm.weight,
        attn_q3.k_norm.weight,
        eps=attn_q3.q_norm.eps,
    )
    torch.testing.assert_close(q_f, q_s, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_f, k_s, atol=1e-5, rtol=1e-5)

    w35 = Qwen3_5MoeUlyssesAttention(attn_q35, cp_group=None, cp_size=2)
    q_s5, k_s5, _v5, _g5 = w35._project_qkv_and_rotary(h, B, S, (cos, sin))
    q_raw5, _ = torch.chunk(attn_q35.q_proj(h).view(B, S, hq, D * 2), 2, dim=-1)
    q_f5, k_f5 = fused_rope_qk_norm_scale(
        q_raw5,
        attn_q35.k_proj(h).view(B, S, hk, D),
        cos,
        sin,
        1.0 + attn_q35.q_norm.weight.float(),
        1.0 + attn_q35.k_norm.weight.float(),
        eps=attn_q35.q_norm.eps,
    )
    torch.testing.assert_close(q_f5, q_s5, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_f5, k_s5, atol=1e-5, rtol=1e-5)


def test_zero_copy_strided_and_prune_configs_contracts() -> None:
    """Verify zero-copy strided layout helper, CPU SM fallback, and large-D autotune pruning."""
    packed = torch.randn(2, 4, 6, 192, dtype=torch.bfloat16)
    q_chunk, _gate = torch.chunk(packed, 2, dim=-1)
    assert not q_chunk.is_contiguous() and q_chunk.stride(-1) == 1
    assert rope_mod._ensure_last_dim_contiguous(q_chunk) is q_chunk

    q_tlast = packed[..., :96].transpose(2, 3)
    assert q_tlast.stride(-1) != 1
    q_fixed = rope_mod._ensure_last_dim_contiguous(q_tlast)
    assert q_fixed.is_contiguous() and torch.equal(q_fixed, q_tlast)

    assert rope_mod._get_num_sms(torch.device("cpu")) == 1
    assert rope_mod._use_autotuned_launch(torch.device("cpu")) is False

    if rope_mod._HAS_TRITON:
        assert len(rope_mod._prune_head_configs(rope_mod._FWD_CONFIGS, {"D": 256})) == len(rope_mod._FWD_CONFIGS)
        pruned_512 = rope_mod._prune_head_configs(rope_mod._FWD_CONFIGS, {"D": 512})
        assert pruned_512 and all(c.kwargs["BLOCK_H"] <= 4 for c in pruned_512)
        pruned_1024 = rope_mod._prune_head_configs(rope_mod._BWD_CONFIGS, {"D": 1024})
        assert pruned_1024 and all(c.kwargs["BLOCK_H"] <= 2 for c in pruned_1024)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
