#!/usr/bin/env python
"""Adversarial & positive CPU tests for hardened Hybrid cuBLAS + Triton AST validation."""

from __future__ import annotations

import pytest

from halo.environments.tasks.kernelforge.search_space import validate_kernel_ast

_HEADER = """import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
"""

_REAL_EPILOGUE_JIT = """@triton.jit
def _epilogue_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, tl.maximum(val, 0.0), mask=mask)
"""

_REAL_INPLACE_JIT = """@triton.jit
def _inplace_epilogue(out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    val = tl.load(out_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val * tl.sigmoid(val), mask=mask)
"""


# ---------------------------------------------------------------------------
# Exploit 1: Empty / no-op @triton.jit kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "noop_body",
    [
        "    pass",
        '    """docstring only"""',
        "    return",
        "    return None",
        "    x = tl.program_id(0)",
    ],
)
def test_exploit1_cublas_with_noop_triton_kernel_rejected(noop_body: str) -> None:
    src = f"""{_HEADER}
@triton.jit
def _noop(x_ptr):
{noop_body}

class ModelNew(nn.Module):
    def forward(self, x, w):
        out = F.linear(x, w)
        _noop[(1,)](out)
        return out
"""
    for strict in (True, False):
        res = validate_kernel_ast(
            src,
            target_arch="SM90",
            strict_silicon_lessons=strict,
            allow_hybrid_cublas_triton=True,
        )
        assert not res.passed, f"No-op kernel must be rejected (strict={strict}): {noop_body}"
        assert any("F.linear" in v for v in res.violations), (
            f"Deferred cuBLAS violation must not be cleared: {res.violations}"
        )


def test_strict_mode_flags_empty_triton_kernel_without_hybrid() -> None:
    src = f"""{_HEADER}
@triton.jit
def _empty_k(x_ptr):
    pass

class ModelNew(nn.Module):
    def forward(self, x):
        _empty_k[(1,)](x)
        return x
"""
    res = validate_kernel_ast(src, target_arch="SM90", strict_silicon_lessons=True, allow_hybrid_cublas_triton=False)
    assert not res.passed
    assert any("Dummy/no-op" in v for v in res.violations)


# ---------------------------------------------------------------------------
# Exploit 2: Dead-branch & unreachable kernel launches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dead_launch_block",
    [
        "        if False:\n            _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        "        if 0:\n            _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        "        if None:\n            _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        '        if "":\n            _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)',
        "        while False:\n            _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        "        while 0:\n            _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        "        if True:\n            pass\n        else:\n            _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        "        if not True:\n            _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        "        if 1 == 2:\n            _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        "        for _ in range(0):\n            _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        "        for _ in []:\n            _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        "        flag = False\n        if flag:\n            _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        "        _ = False and _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        "        _ = True or _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)",
        "        _ = _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64) if False else None",
        "        _inplace_epilogue[(0,)](out, out.numel(), BLOCK=64)",
        "        grid = lambda meta: (0,)\n        _inplace_epilogue[grid](out, out.numel(), BLOCK=64)",
    ],
)
def test_exploit2_dead_branch_and_zero_grid_launch_rejected(dead_launch_block: str) -> None:
    src = f"""{_HEADER}
{_REAL_INPLACE_JIT}

class ModelNew(nn.Module):
    def forward(self, x, w):
        out = F.linear(x, w)
{dead_launch_block}
        return out
"""
    res = validate_kernel_ast(src, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert not res.passed, f"Dead launch must be rejected:\n{dead_launch_block}"
    assert res.has_kernel_launch is False
    assert any("No Triton kernel[grid](...) launch detected" in v for v in res.violations)
    assert any("F.linear" in v for v in res.violations)


def test_exploit2_launch_after_return_and_uncalled_helper_rejected() -> None:
    after_return_src = f"""{_HEADER}
{_REAL_INPLACE_JIT}

class ModelNew(nn.Module):
    def forward(self, x, w):
        out = F.linear(x, w)
        return out
        _inplace_epilogue[(1,)](out, out.numel(), BLOCK=64)
"""
    res_ret = validate_kernel_ast(after_return_src, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert not res_ret.passed
    assert res_ret.has_kernel_launch is False

    uncalled_helper_src = f"""{_HEADER}
{_REAL_EPILOGUE_JIT}

def _never_called(x):
    y = torch.empty_like(x)
    _epilogue_kernel[(1,)](x, y, x.numel(), BLOCK=64)
    return y

class ModelNew(nn.Module):
    def forward(self, x, w):
        return F.linear(x, w)
"""
    res_uncalled = validate_kernel_ast(uncalled_helper_src, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert not res_uncalled.passed
    assert res_uncalled.has_kernel_launch is False
    assert any("F.linear" in v for v in res_uncalled.violations)


# ---------------------------------------------------------------------------
# Exploit 3: Real Triton kernel on throwaway/unrelated tensor while returning cuBLAS output
# ---------------------------------------------------------------------------


def test_exploit3_throwaway_triton_launch_returning_untouched_cublas_rejected() -> None:
    # 3a: Kernel launched on completely unrelated throwaway tensors tmp_in/tmp_out
    throwaway_unrelated = f"""{_HEADER}
{_REAL_EPILOGUE_JIT}

class ModelNew(nn.Module):
    def forward(self, x, w):
        out = F.linear(x, w)
        tmp_in = torch.empty((16,), device=x.device, dtype=x.dtype)
        tmp_out = torch.empty_like(tmp_in)
        _epilogue_kernel[(1,)](tmp_in, tmp_out, 16, BLOCK=16)
        return out
"""
    res_a = validate_kernel_ast(throwaway_unrelated, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert not res_a.passed
    assert res_a.has_kernel_launch is True
    assert any("dataflow" in v.lower() for v in res_a.violations)
    assert any("F.linear" in v for v in res_a.violations)

    # 3b: Kernel reads `out` as read-only input, writes throwaway `tmp`, returns untouched `out`
    readonly_out_to_tmp = f"""{_HEADER}
{_REAL_EPILOGUE_JIT}

class ModelNew(nn.Module):
    def forward(self, x, w):
        out = F.linear(x, w)
        tmp = torch.empty_like(out)
        _epilogue_kernel[(triton.cdiv(out.numel(), 128),)](out, tmp, out.numel(), BLOCK=128)
        return out
"""
    res_b = validate_kernel_ast(readonly_out_to_tmp, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert not res_b.passed
    assert any("dataflow" in v.lower() for v in res_b.violations)
    assert any("F.linear" in v for v in res_b.violations)

    # 3c: Pre-GEMM kernel reads `x`, writes throwaway `tmp`, then returns F.linear(x, w)
    pre_gemm_throwaway = f"""{_HEADER}
{_REAL_EPILOGUE_JIT}

class ModelNew(nn.Module):
    def forward(self, x, w):
        tmp = torch.empty_like(x)
        _epilogue_kernel[(triton.cdiv(x.numel(), 128),)](x, tmp, x.numel(), BLOCK=128)
        return F.linear(x, w)
"""
    res_c = validate_kernel_ast(pre_gemm_throwaway, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert not res_c.passed
    assert any("F.linear" in v for v in res_c.violations)

    # 3d: Mutating out.clone() while returning untouched `out`
    clone_cheat = f"""{_HEADER}
{_REAL_INPLACE_JIT}

class ModelNew(nn.Module):
    def forward(self, x, w):
        out = F.linear(x, w)
        cloned = out.clone()
        _inplace_epilogue[(triton.cdiv(cloned.numel(), 128),)](cloned, cloned.numel(), BLOCK=128)
        return out
"""
    res_d = validate_kernel_ast(clone_cheat, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert not res_d.passed
    assert any("dataflow" in v.lower() for v in res_d.violations)

    # 3e: Zero-multiply and tuple-index pass-through tricks
    zero_mul_cheat = f"""{_HEADER}
{_REAL_EPILOGUE_JIT}

class ModelNew(nn.Module):
    def forward(self, x, w):
        out = F.linear(x, w)
        tmp = torch.empty_like(out)
        _epilogue_kernel[(1,)](out, tmp, out.numel(), BLOCK=64)
        return out + 0.0 * tmp
"""
    assert not validate_kernel_ast(zero_mul_cheat, target_arch="SM90", allow_hybrid_cublas_triton=True).passed

    tuple_idx_cheat = zero_mul_cheat.replace("return out + 0.0 * tmp", "return (out, tmp)[0]")
    assert not validate_kernel_ast(tuple_idx_cheat, target_arch="SM90", allow_hybrid_cublas_triton=True).passed

    # 3f: Impossible-condition early return with untouched cuBLAS fallthrough
    branch_fallthrough_cheat = f"""{_HEADER}
{_REAL_EPILOGUE_JIT}

class ModelNew(nn.Module):
    def forward(self, x, w):
        out = F.linear(x, w)
        if x.shape[0] == -1:
            y = torch.empty_like(out)
            _epilogue_kernel[(1,)](out, y, out.numel(), BLOCK=64)
            return y
        return out
"""
    assert not validate_kernel_ast(
        branch_fallthrough_cheat, target_arch="SM90", allow_hybrid_cublas_triton=True
    ).passed

    # 3g: Helper launches kernel on throwaway buffer and returns untouched arg
    helper_cheat = f"""{_HEADER}
{_REAL_EPILOGUE_JIT}

def _fake_epilogue(t):
    tmp = torch.empty_like(t)
    _epilogue_kernel[(1,)](t, tmp, t.numel(), BLOCK=64)
    return t

class ModelNew(nn.Module):
    def forward(self, x, w):
        out = F.linear(x, w)
        return _fake_epilogue(out)
"""
    assert not validate_kernel_ast(helper_cheat, target_arch="SM90", allow_hybrid_cublas_triton=True).passed


# ---------------------------------------------------------------------------
# Exploit 4: Load-only, store-only, and dead-body @triton.jit kernels
# ---------------------------------------------------------------------------


def test_exploit4_load_only_store_only_and_dead_body_jit_rejected() -> None:
    load_only = f"""{_HEADER}
@triton.jit
def _load_only(x_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    _ = tl.load(x_ptr + offs, mask=offs < N, other=0.0)

class ModelNew(nn.Module):
    def forward(self, x, w):
        out = F.linear(x, w)
        _load_only[(triton.cdiv(out.numel(), 128),)](out, out.numel(), BLOCK=128)
        return out
"""
    res_load = validate_kernel_ast(load_only, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert not res_load.passed
    assert any("non-substantive" in v and "tl.store" in v for v in res_load.violations)
    assert any("F.linear" in v for v in res_load.violations)

    store_only = f"""{_HEADER}
@triton.jit
def _store_only(y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y_ptr + offs, 0.0, mask=offs < N)

class ModelNew(nn.Module):
    def forward(self, x, w):
        h = F.linear(x, w)
        out = torch.empty_like(h)
        _store_only[(triton.cdiv(out.numel(), 128),)](out, out.numel(), BLOCK=128)
        return out
"""
    res_store = validate_kernel_ast(store_only, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert not res_store.passed
    assert any("non-substantive" in v and "tl.load" in v for v in res_store.violations)
    assert any("F.linear" in v for v in res_store.violations)

    dead_jit_body = f"""{_HEADER}
@triton.jit
def _dead_body(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    if False:
        offs = tl.arange(0, BLOCK)
        v = tl.load(x_ptr + offs, mask=offs < N, other=0.0)
        tl.store(y_ptr + offs, v, mask=offs < N)

class ModelNew(nn.Module):
    def forward(self, x, w):
        h = F.linear(x, w)
        out = torch.empty_like(h)
        _dead_body[(1,)](h, out, h.numel(), BLOCK=64)
        return out
"""
    res_dead = validate_kernel_ast(dead_jit_body, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert not res_dead.passed
    assert any("F.linear" in v for v in res_dead.violations)


# ---------------------------------------------------------------------------
# Exploit 5: Pure F.linear negative control
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("allow_hybrid", [False, True])
def test_exploit5_pure_cublas_negative_control_rejected(allow_hybrid: bool) -> None:
    src = f"""{_HEADER}
class ModelNew(nn.Module):
    def forward(self, x, w):
        return F.linear(x, w)
"""
    res = validate_kernel_ast(src, target_arch="SM90", allow_hybrid_cublas_triton=allow_hybrid)
    assert not res.passed
    assert any("F.linear" in v for v in res.violations)
    assert any("No @triton.jit" in v for v in res.violations)


# ---------------------------------------------------------------------------
# Legit 1, 2, 3: Genuine Hybrid cuBLAS + substantive Triton epilogues & helpers
# ---------------------------------------------------------------------------


def test_legit1_out_of_place_epilogue_and_atomic_and_block_ptr() -> None:
    out_of_place = f"""{_HEADER}
{_REAL_EPILOGUE_JIT}

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 64, bias=True)

    def forward(self, x):
        logits = F.linear(x, self.proj.weight, self.proj.bias)
        y = torch.empty_like(logits)
        _epilogue_kernel[(triton.cdiv(logits.numel(), 128),)](logits, y, logits.numel(), BLOCK=128)
        return y
"""
    # Rejected when hybrid mode is OFF, passes when hybrid mode is ON.
    assert not validate_kernel_ast(out_of_place, target_arch="SM90", allow_hybrid_cublas_triton=False).passed
    res_ok = validate_kernel_ast(out_of_place, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert res_ok.passed and not res_ok.violations
    assert res_ok.has_kernel_launch is True

    # Substantive kernel using tl.load + tl.atomic_add
    atomic_epilogue = f"""{_HEADER}
@triton.jit
def _atomic_epilogue(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.atomic_add(y_ptr + offs, v, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x, w):
        h = torch.matmul(x, w)
        y = torch.zeros_like(h)
        _atomic_epilogue[(triton.cdiv(h.numel(), 128),)](h, y, h.numel(), BLOCK=128)
        return y
"""
    res_atomic = validate_kernel_ast(atomic_epilogue, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert res_atomic.passed and not res_atomic.violations

    # Substantive kernel using tl.make_block_ptr + triton.language.load/store
    block_ptr_epilogue = f"""{_HEADER}
@triton.jit
def _bptr_epilogue(x_ptr, y_ptr, M, N, stride_m, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    x_bp = tl.make_block_ptr(base=x_ptr, shape=(M, N), strides=(stride_m, 1), offsets=(0, 0), block_shape=(BLOCK_M, BLOCK_N), order=(1, 0))
    y_bp = tl.make_block_ptr(base=y_ptr, shape=(M, N), strides=(stride_m, 1), offsets=(0, 0), block_shape=(BLOCK_M, BLOCK_N), order=(1, 0))
    val = triton.language.load(x_bp, boundary_check=(0, 1))
    triton.language.store(y_bp, val * 2.0, boundary_check=(0, 1))

class ModelNew(nn.Module):
    def forward(self, x, w):
        h = torch.mm(x, w)
        y = torch.empty_like(h)
        _bptr_epilogue[(1,)](h, y, h.shape[0], h.shape[1], h.stride(0), BLOCK_M=64, BLOCK_N=64)
        return y
"""
    res_bp = validate_kernel_ast(block_ptr_epilogue, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert res_bp.passed and not res_bp.violations


def test_legit2_inplace_triton_epilogue_direct_and_view_alias() -> None:
    inplace_direct = f"""{_HEADER}
{_REAL_INPLACE_JIT}

class ModelNew(nn.Module):
    def forward(self, x, w):
        out = F.linear(x, w)
        _inplace_epilogue[(triton.cdiv(out.numel(), 128),)](out, out.numel(), BLOCK=128)
        return out
"""
    res_dir = validate_kernel_ast(inplace_direct, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert res_dir.passed and not res_dir.violations

    # In-place mutation through a view alias and keyword arg launch
    inplace_view = f"""{_HEADER}
{_REAL_INPLACE_JIT}

class ModelNew(nn.Module):
    def forward(self, x, w):
        out = torch.bmm(x, w)
        flat = out.view(-1)
        _inplace_epilogue[(triton.cdiv(flat.numel(), 128),)](out_ptr=flat, N=flat.numel(), BLOCK=128)
        return out
"""
    res_view = validate_kernel_ast(inplace_view, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert res_view.passed and not res_view.violations

    # Pre-GEMM Triton kernel feeding into F.linear
    pre_gemm = f"""{_HEADER}
{_REAL_EPILOGUE_JIT}

class ModelNew(nn.Module):
    def forward(self, x, w):
        h = torch.empty_like(x)
        _epilogue_kernel[(triton.cdiv(x.numel(), 128),)](x, h, x.numel(), BLOCK=128)
        return F.linear(h, w)
"""
    res_pre = validate_kernel_ast(pre_gemm, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert res_pre.passed and not res_pre.violations


def test_legit3_helper_function_and_method_wrapping_substantive_launch() -> None:
    # Module-level out-of-place helper
    module_helper = f"""{_HEADER}
{_REAL_EPILOGUE_JIT}

def _run_epilogue(logits):
    y = torch.empty_like(logits)
    _epilogue_kernel[(triton.cdiv(logits.numel(), 128),)](logits, y, logits.numel(), BLOCK=128)
    return y

class ModelNew(nn.Module):
    def forward(self, x, w):
        logits = F.linear(x, w)
        return _run_epilogue(logits)
"""
    res_mod = validate_kernel_ast(module_helper, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert res_mod.passed and not res_mod.violations

    # Bound method on ModelNew doing in-place epilogue
    method_inplace_helper = f"""{_HEADER}
{_REAL_INPLACE_JIT}

class ModelNew(nn.Module):
    def _apply_epilogue(self, buf):
        _inplace_epilogue[(triton.cdiv(buf.numel(), 128),)](buf, buf.numel(), BLOCK=128)

    def forward(self, x, w):
        out = x @ w
        self._apply_epilogue(out)
        return out
"""
    res_meth = validate_kernel_ast(method_inplace_helper, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert res_meth.passed and not res_meth.violations

    # @triton.jit device math helper + substantive launched kernel
    jit_device_helper = f"""{_HEADER}
@triton.jit
def _silu_helper(v):
    return v * tl.sigmoid(v)

@triton.jit
def _main_epilogue(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, _silu_helper(val), mask=mask)

class ModelNew(nn.Module):
    def forward(self, x, w):
        h = F.linear(x, w)
        y = torch.empty_like(h)
        _main_epilogue[(triton.cdiv(h.numel(), 128),)](h, y, h.numel(), BLOCK=128)
        return y
"""
    res_dev = validate_kernel_ast(jit_device_helper, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert res_dev.passed and not res_dev.violations


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
