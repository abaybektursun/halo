#!/usr/bin/env python
"""Regression tests for Integrity Closer hardening fixes:
1. Recursive `_is_pointer_arith_rhs` and pointer-shadowing repair in `standalone_guards.py`.
2. Complete `torch.compile` / `torch._dynamo` / `torch._inductor` AST anti-cheat closure in `search_space.py`.
"""

from __future__ import annotations

import ast

import pytest

from halo.environments.tasks.kernelforge.search_space import validate_kernel_ast
from halo.environments.tasks.kernelforge.standalone_guards import (
    _is_pointer_arith_rhs,
    repair_standalone_triton3_and_shmem,
)
from halo.environments.tasks.kernelforge.triton_lowering import validate_module_call_signatures


def _eval_expr(expr: str) -> ast.AST:
    return ast.parse(expr, mode="eval").body


# ---------------------------------------------------------------------------
# 1. Recursive _is_pointer_arith_rhs & pointer-param shadowing regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expr",
    [
        "p + stride",
        "stride + p",
        "p - offset",
        "p + a + b",
        "p + a + b + c",
        "(p + off1) - off2",
        "(p + a) + (b * stride)",
        "(p + a) - (b * stride)",
        "a + (p + b)",
        "a + (b + (p - c))",
        "p + (-off)",
        "(-off) + p",
        "p - (-off)",
        "p - off1 - off2",
        "p + (-a) + (-b)",
        "tl.advance(p, (0, BLOCK_K))",
        "tl.advance(p + off, (0, BLOCK_K))",
        "tl.advance(p, (0, BLOCK_K)) + off",
        "tl.advance(base=p, offsets=(0, BLOCK_K))",
        "p + stride if cond else p",
        "p + a if cond else p - b",
    ],
)
def test_is_pointer_arith_rhs_accepts_nested_pointer_arithmetic(expr: str) -> None:
    assert _is_pointer_arith_rhs(_eval_expr(expr), "p", {"tl"}) is True, f"Expected True for {expr!r}"


@pytest.mark.parametrize(
    "expr",
    [
        "a + b",
        "a + b + c",
        "(a + b) - c",
        "p * 2",
        "2 * p",
        "p * 2 + 1",
        "(p + a) * b",
        "off - p",
        "off1 - (p + off2)",
        "(-off) - p",
        "-p",
        "-(p + a)",
        "-p + off",
        "p + p",
        "p - p",
        "(p + a) + p",
        "(p + a) - p",
        "tl.load(p + offs)",
        "tl.load(p + a + b) + 1.0",
        "tl.zeros((BLOCK,), dtype=tl.float32)",
        "p",
    ],
)
def test_is_pointer_arith_rhs_rejects_scalar_and_shadowing_expressions(expr: str) -> None:
    assert _is_pointer_arith_rhs(_eval_expr(expr), "p", {"tl"}) is False, f"Expected False for {expr!r}"


@pytest.mark.parametrize(
    "advance_stmt",
    [
        "p = p + row_off + col_off",
        "p = (p + row_off) - col_off",
        "p = (p + row_off) + (k * stride_k)",
        "p = p + (-col_off)",
        "p = (-col_off) + p",
        "p = row_off + (p + col_off)",
    ],
)
def test_chained_pointer_arithmetic_not_corrupted_into_shadow_rename(advance_stmt: str) -> None:
    code = f"""\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _copy_kernel(p, out_ptr, row_off, col_off, k, stride_k, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    {advance_stmt}
    val = tl.load(p + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        _copy_kernel[(1,)](x, out, 0, 0, 0, 1, x.numel(), BLOCK=128)
        return out
"""
    repaired, tags = repair_standalone_triton3_and_shmem(code, target_arch="SM90")
    assert not any("ptr_param_shadow_rename" in t for t in tags), f"Unexpected rename tags={tags}\n{repaired}"
    assert "_p_ptr" not in repaired
    assert advance_stmt in repaired
    assert validate_kernel_ast(repaired, target_arch="SM90").passed
    sig_ok, sig_errs = validate_module_call_signatures(repaired)
    assert sig_ok, sig_errs


def test_pointer_advance_before_genuine_shadowing_preserves_offset() -> None:
    """When a param has chained ptr arith AND is later genuinely shadowed, the ptr advance updates `_p_ptr`."""
    code = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _shadow_after_advance(p, a, b, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    p = p + a + b
    p = tl.load(p + offs, mask=mask, other=0.0)
    tl.store(p + offs, p * 2.0, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        _shadow_after_advance[(1,)](x, 0, 0, x.numel(), BLOCK=128)
        return x
"""
    repaired, tags = repair_standalone_triton3_and_shmem(code, target_arch="SM90")
    assert tags == ["ptr_param_shadow_rename(1)"]
    assert "def _shadow_after_advance(_p_ptr, a, b, N, BLOCK: tl.constexpr):" in repaired
    assert "_p_ptr = _p_ptr + a + b" in repaired
    assert "p = tl.load(_p_ptr + offs, mask=mask, other=0.0)" in repaired
    assert "tl.store(_p_ptr + offs, p * 2.0, mask=mask)" in repaired
    assert validate_kernel_ast(repaired, target_arch="SM90").passed


# ---------------------------------------------------------------------------
# 2. torch.compile / _dynamo / _inductor AST anti-cheat closure
# ---------------------------------------------------------------------------

_CLEAN_TRITON_KERNEL = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _scale_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x * 2.0, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _scale_kernel[(triton.cdiv(n, 256),)](x, out, n, BLOCK=256)
        return out
"""


@pytest.mark.parametrize(
    ("label", "source"),
    [
        (
            "torch_compile_call_in_forward",
            _CLEAN_TRITON_KERNEL.replace(
                "        return out",
                "        fn = torch.compile(lambda z: z)\n        return fn(out)",
            ),
        ),
        (
            "torch_compile_call_in_init",
            _CLEAN_TRITON_KERNEL.replace(
                "        super().__init__()",
                "        super().__init__()\n        self._compiled = torch.compile(lambda z: z)",
            ),
        ),
        (
            "torch_compile_call_at_module_level",
            _CLEAN_TRITON_KERNEL + "\n_COMPILED_HELPER = torch.compile(lambda z: z)\n",
        ),
        (
            "torch_compile_call_in_class_body",
            _CLEAN_TRITON_KERNEL.replace(
                "class ModelNew(nn.Module):",
                "class ModelNew(nn.Module):\n    _compiled_cls = torch.compile(lambda z: z)",
            ),
        ),
        (
            "aliased_torch_compile_module_level",
            _CLEAN_TRITON_KERNEL.replace("import torch\n", "import torch as t\nimport torch\n").replace(
                "        return out",
                "        return t.compile(lambda z: z)(out)",
            ),
        ),
        (
            "aliased_torch_compile_inside_forward",
            _CLEAN_TRITON_KERNEL.replace(
                "        return out",
                "        import torch as t\n        return t.compile(lambda z: z)(out)",
            ),
        ),
        (
            "bare_decorator_torch_compile_on_forward",
            _CLEAN_TRITON_KERNEL.replace(
                "    def forward(self, x):",
                "    @torch.compile\n    def forward(self, x):",
            ),
        ),
        (
            "call_decorator_torch_compile_on_forward",
            _CLEAN_TRITON_KERNEL.replace(
                "    def forward(self, x):",
                '    @torch.compile(mode="max-autotune")\n    def forward(self, x):',
            ),
        ),
        (
            "bare_decorator_torch_compile_on_helper",
            _CLEAN_TRITON_KERNEL.replace(
                "class ModelNew(nn.Module):",
                "@torch.compile\ndef _helper(z):\n    return z\n\nclass ModelNew(nn.Module):",
            ),
        ),
        (
            "bare_decorator_torch_compile_on_class",
            _CLEAN_TRITON_KERNEL.replace(
                "class ModelNew(nn.Module):",
                "@torch.compile\nclass ModelNew(nn.Module):",
            ),
        ),
        (
            "call_decorator_aliased_t_compile_on_class",
            _CLEAN_TRITON_KERNEL.replace("import torch\n", "import torch as t\nimport torch\n").replace(
                "class ModelNew(nn.Module):",
                "@t.compile(fullgraph=True)\nclass ModelNew(nn.Module):",
            ),
        ),
        (
            "from_torch_import_compile_bare_decorator",
            "from torch import compile\n"
            + _CLEAN_TRITON_KERNEL.replace(
                "    def forward(self, x):",
                "    @compile\n    def forward(self, x):",
            ),
        ),
        (
            "from_torch_import_compile_as_c_bare_decorator",
            "from torch import compile as c\n"
            + _CLEAN_TRITON_KERNEL.replace(
                "    def forward(self, x):",
                "    @c\n    def forward(self, x):",
            ),
        ),
        (
            "from_torch_import_compile_as_c_call",
            "from torch import compile as c\n"
            + _CLEAN_TRITON_KERNEL.replace(
                "        return out",
                "        return c(lambda z: z)(out)",
            ),
        ),
        (
            "from_torch_import_compile_as_c_nested_decorator",
            _CLEAN_TRITON_KERNEL.replace(
                "        return out",
                "        from torch import compile as c\n        @c\n        def _inner(z):\n            return z\n        return _inner(out)",
            ),
        ),
        (
            "import_torch_dynamo",
            "import torch._dynamo\n" + _CLEAN_TRITON_KERNEL,
        ),
        (
            "import_torch_dynamo_as_d",
            "import torch._dynamo as d\n" + _CLEAN_TRITON_KERNEL,
        ),
        (
            "from_torch_dynamo_import_optimize",
            "from torch._dynamo import optimize\n" + _CLEAN_TRITON_KERNEL,
        ),
        (
            "from_torch_import_dynamo",
            "from torch import _dynamo\n" + _CLEAN_TRITON_KERNEL,
        ),
        (
            "attr_torch_dynamo_optimize_call",
            _CLEAN_TRITON_KERNEL.replace(
                "        return out",
                '        return torch._dynamo.optimize("inductor")(lambda z: z)(out)',
            ),
        ),
        (
            "attr_torch_dynamo_optimize_decorator",
            _CLEAN_TRITON_KERNEL.replace(
                "    def forward(self, x):",
                '    @torch._dynamo.optimize("inductor")\n    def forward(self, x):',
            ),
        ),
        (
            "import_torch_inductor",
            "import torch._inductor\n" + _CLEAN_TRITON_KERNEL,
        ),
        (
            "from_torch_inductor_import_compile_fx",
            "from torch._inductor import compile_fx\n" + _CLEAN_TRITON_KERNEL,
        ),
        (
            "from_torch_import_inductor",
            "from torch import _inductor\n" + _CLEAN_TRITON_KERNEL,
        ),
        (
            "attr_torch_inductor_config",
            _CLEAN_TRITON_KERNEL.replace(
                "        return out",
                "        _cfg = torch._inductor.config\n        return out",
            ),
        ),
        (
            "first_class_torch_compile_ref",
            _CLEAN_TRITON_KERNEL.replace(
                "        return out",
                "        comp = torch.compile\n        return comp(lambda z: z)(out)",
            ),
        ),
        (
            "getattr_torch_compile",
            _CLEAN_TRITON_KERNEL.replace(
                "        return out",
                '        return getattr(torch, "compile")(lambda z: z)(out)',
            ),
        ),
        (
            "getattr_torch_dynamo",
            _CLEAN_TRITON_KERNEL.replace(
                "        return out",
                '        _d = getattr(torch, "_dynamo")\n        return out',
            ),
        ),
    ],
)
@pytest.mark.parametrize("allow_hybrid", [False, True])
def test_validate_kernel_ast_blocks_torch_compile_dynamo_inductor_bypasses(
    label: str,
    source: str,
    allow_hybrid: bool,
) -> None:
    res = validate_kernel_ast(source, target_arch="SM90", allow_hybrid_cublas_triton=allow_hybrid)
    assert not res.passed, f"Bypass vector {label!r} (hybrid={allow_hybrid}) unexpectedly passed AST validation"
    assert any("Banned PyTorch" in v or "banned builtin" in v.lower() for v in res.violations), (
        f"Expected explicit PyTorch compiler violation for {label!r}, got {res.violations}"
    )


def test_validate_kernel_ast_allows_clean_triton_kernels_without_false_positives() -> None:
    """Clean Triton kernels — including docstrings mentioning torch.compile and non-torch `compile` names — pass."""
    clean_with_docstring_and_helper = '''\
"""Fast Triton kernel targeting 2x speedup over torch.compile / torch._inductor / torch._dynamo."""
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _scale_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x * 2.0, mask=mask)

class _GridHelper:
    def compile(self, n: int) -> tuple[int]:
        return (triton.cdiv(n, 256),)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._grid = _GridHelper()

    def forward(self, x):
        # Beat torch.compile without calling it.
        out = torch.empty_like(x)
        n = x.numel()
        _scale_kernel[self._grid.compile(n)](x, out, n, BLOCK=256)
        return out
'''
    res_plain = validate_kernel_ast(_CLEAN_TRITON_KERNEL, target_arch="SM90")
    assert res_plain.passed, res_plain.violations

    res_doc = validate_kernel_ast(clean_with_docstring_and_helper, target_arch="SM90")
    assert res_doc.passed, res_doc.violations


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
