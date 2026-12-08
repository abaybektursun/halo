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

"""Standalone pre-gate AST stub detection, single-retry helper, and Triton 3.x / SM120 shared-memory repairs."""

from __future__ import annotations

import ast
import copy
import time
from collections.abc import Callable, Sequence
from typing import Any

__all__ = [
    "SM120_HW_SHMEM_BYTES",
    "SM120_SAFE_SHMEM_BYTES",
    "collect_stub_retry_indices",
    "detect_stub_or_missing_triton_launch",
    "estimate_gemm_shmem_bytes",
    "repair_standalone_triton3_and_shmem",
    "run_single_ast_stub_retry",
]

SM120_HW_SHMEM_BYTES = 101_376
# Keep a ~5 KB headroom margin below SM120's 101,376 B hardware cliff (<= 96 KB target).
SM120_SAFE_SHMEM_BYTES = 96 * 1024 - 2048
_LOW_SHMEM_ARCHS = frozenset({"SM120", "SM120A", "SM89", "L40S", "ADA"})

_SCALAR_REDUCTION_OPS = frozenset({"sum", "max", "min", "argmax", "argmin"})
_TENSOR_CREATORS = frozenset({"arange", "zeros", "full", "load"})


def _attr_chain(node: ast.AST | None) -> list[str]:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _build_attr(root: str, *attrs: str) -> ast.expr:
    node: ast.expr = ast.Name(id=root, ctx=ast.Load())
    for attr in attrs:
        node = ast.Attribute(value=node, attr=attr, ctx=ast.Load())
    return node


def _collect_import_aliases(tree: ast.Module) -> tuple[set[str], set[str], str, str]:
    triton_aliases: set[str] = {"triton"}
    tl_aliases: set[str] = {"tl"}
    primary_triton = "triton"
    primary_tl = "tl"
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "triton":
                    name = alias.asname or "triton"
                    triton_aliases.add(name)
                    primary_triton = name
                elif alias.name == "triton.language":
                    name = alias.asname or "triton.language"
                    tl_aliases.add(name)
                    if alias.asname:
                        primary_tl = alias.asname
        elif isinstance(node, ast.ImportFrom) and node.module == "triton":
            for alias in node.names:
                if alias.name == "language":
                    name = alias.asname or "language"
                    tl_aliases.add(name)
                    primary_tl = name
    return triton_aliases, tl_aliases, primary_triton, primary_tl


def _decorator_chain(dec: ast.AST) -> list[str]:
    return _attr_chain(dec.func if isinstance(dec, ast.Call) else dec)


def _is_triton_jit_decorator(dec: ast.AST, triton_aliases: set[str]) -> bool:
    parts = _decorator_chain(dec)
    return (len(parts) == 2 and parts[0] in triton_aliases and parts[1] == "jit") or parts == ["jit"]


def _is_triton_autotune_decorator(dec: ast.AST, triton_aliases: set[str]) -> bool:
    parts = _decorator_chain(dec)
    return (len(parts) == 2 and parts[0] in triton_aliases and parts[1] == "autotune") or parts == ["autotune"]


def _is_triton_jit_func(node: ast.AST, triton_aliases: set[str]) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
        _is_triton_jit_decorator(d, triton_aliases) for d in node.decorator_list
    )


def _is_doc_or_noop_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Expr):
        val = stmt.value
        if isinstance(val, ast.Constant) and (val.value is Ellipsis or isinstance(val.value, str)):
            return True
        if isinstance(val, ast.Call):
            parts = _attr_chain(val.func)
            if parts and parts[-1] == "static_assert":
                return True
    return False


def _jit_kernel_is_placeholder(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    meaningful = [st for st in fn.body if not _is_doc_or_noop_stmt(st)]
    if not meaningful:
        return True
    if all(isinstance(st, ast.Return) and st.value is None for st in meaningful):
        return True
    has_store_or_atomic = False
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call):
            parts = _attr_chain(sub.func)
            if parts and (parts[-1] == "store" or parts[-1].startswith("atomic_")):
                has_store_or_atomic = True
                break
    return not has_store_or_atomic


def _forward_is_trivial_stub(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    meaningful = [st for st in fn.body if not _is_doc_or_noop_stmt(st)]
    if not meaningful:
        return True
    if len(meaningful) == 1:
        only = meaningful[0]
        if isinstance(only, ast.Raise):
            return True
        if isinstance(only, ast.Return):
            # e.g. `return x` or `return (q, k)` with zero computation or launches
            has_call = any(isinstance(n, ast.Call) for n in ast.walk(only))
            if not has_call:
                return True
    return False


def _collect_triton_launch_targets(
    tree: ast.Module,
    jit_names: set[str],
    triton_aliases: set[str],
) -> set[str]:
    """Return names of ``@triton.jit`` kernels launched via ``kernel[grid](...)`` in host code."""
    launched: set[str] = set()
    # Track simple aliases: `k = _my_kernel` or `fn = _my_kernel[grid]`
    kernel_aliases: dict[str, str] = {name: name for name in jit_names}
    indexed_aliases: dict[str, str] = {}

    def _visit_host_node(root: ast.AST) -> None:
        for sub in ast.walk(root):
            if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                tgt = sub.targets[0].id
                if isinstance(sub.value, ast.Name) and sub.value.id in kernel_aliases:
                    kernel_aliases[tgt] = kernel_aliases[sub.value.id]
                elif isinstance(sub.value, ast.Subscript) and isinstance(sub.value.value, ast.Name):
                    base_name = sub.value.value.id
                    if base_name in kernel_aliases:
                        indexed_aliases[tgt] = kernel_aliases[base_name]

        for sub in ast.walk(root):
            if not isinstance(sub, ast.Call):
                continue
            func = sub.func
            # Standard `kernel[grid](...)`
            if isinstance(func, ast.Subscript) and isinstance(func.value, ast.Name):
                if func.value.id in kernel_aliases:
                    launched.add(kernel_aliases[func.value.id])
            # `kernel[grid].run(...)`
            elif (
                isinstance(func, ast.Attribute)
                and func.attr == "run"
                and isinstance(func.value, ast.Subscript)
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id in kernel_aliases
            ):
                launched.add(kernel_aliases[func.value.value.id])
            # `fn = kernel[grid]; fn(...)`
            elif isinstance(func, ast.Name) and func.id in indexed_aliases:
                launched.add(indexed_aliases[func.id])

    for stmt in tree.body:
        if _is_triton_jit_func(stmt, triton_aliases):
            continue
        _visit_host_node(stmt)
    return launched


def detect_stub_or_missing_triton_launch(code: str) -> tuple[bool, str]:
    """Fast (<2 ms) AST guard catching empty/truncated code, stub surrenders, or missing ``kernel[grid](...)`` launch.

    Returns ``(True, reason)`` when the candidate is a stub/incomplete/missing a real Triton kernel launch,
    or ``(False, "")`` when it parses cleanly with a non-stub ``@triton.jit`` kernel launched from host code
    and a non-stub ``ModelNew.forward``.
    """
    if not code or not code.strip():
        return True, "empty_source"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return True, f"syntax_error: {exc.msg}"

    triton_aliases, _, _, _ = _collect_import_aliases(tree)

    jit_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = [
        node for node in tree.body if _is_triton_jit_func(node, triton_aliases)
    ]
    if not jit_funcs:
        return True, "missing_triton_jit_kernel"

    non_stub_jit_names = {fn.name for fn in jit_funcs if not _jit_kernel_is_placeholder(fn)}
    if not non_stub_jit_names:
        return True, "triton_kernel_placeholder_stub"

    model_new_cls: ast.ClassDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ModelNew":
            model_new_cls = node
            break
    if model_new_cls is None:
        return True, "missing_model_new_class"

    forward_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for item in model_new_cls.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "forward":
            forward_fn = item
            break
    if forward_fn is None:
        return True, "missing_model_new_forward"
    if _forward_is_trivial_stub(forward_fn):
        return True, "model_new_forward_stub"

    launched = _collect_triton_launch_targets(tree, non_stub_jit_names, triton_aliases)
    if not launched:
        return True, "missing_triton_kernel_launch"

    return False, ""


def collect_stub_retry_indices(codes: Sequence[str]) -> list[tuple[int, str]]:
    """Return ``[(idx, reason), ...]`` for all candidates flagged by :func:`detect_stub_or_missing_triton_launch`."""
    flagged: list[tuple[int, str]] = []
    for idx, code in enumerate(codes):
        is_stub, reason = detect_stub_or_missing_triton_launch(code)
        if is_stub:
            flagged.append((idx, reason))
    return flagged


def run_single_ast_stub_retry(
    prompts: Sequence[str],
    replies: Sequence[str],
    *,
    extract_code_fn: Callable[[str], str],
    regenerate_fn: Callable[[list[str]], list[str]],
    max_retries: int = 1,
) -> tuple[list[str], dict[str, Any]]:
    """Perform a single batched retry ONLY on replies flagged as AST stubs / missing Triton kernel launches."""
    t0 = time.perf_counter()
    updated = list(replies)
    extracted = [extract_code_fn(rep) or rep for rep in updated]
    flagged = collect_stub_retry_indices(extracted)
    ast_check_ms = (time.perf_counter() - t0) * 1000.0

    stats: dict[str, Any] = {
        "checked": len(updated),
        "flagged": len(flagged),
        "retried": 0,
        "recovered": 0,
        "ast_check_ms": round(ast_check_ms, 3),
        "flagged_indices": [idx for idx, _ in flagged],
        "reasons_by_index": dict(flagged),
    }
    if not flagged or max_retries <= 0:
        return updated, stats

    retry_indices = [idx for idx, _ in flagged]
    retry_prompts = [prompts[idx] for idx in retry_indices]
    retry_replies = list(regenerate_fn(retry_prompts))
    stats["retried"] = len(retry_replies)

    recovered = 0
    for idx, orig_reason, new_reply in zip(retry_indices, [r for _, r in flagged], retry_replies, strict=True):
        new_code = extract_code_fn(new_reply) or new_reply
        new_stub, _new_reason = detect_stub_or_missing_triton_launch(new_code)
        if not new_stub:
            updated[idx] = new_reply
            recovered += 1
        elif orig_reason.startswith(("empty_source", "syntax_error")) and new_code.strip():
            # Even if still imperfect, prefer a syntactically parseable replacement over truncated syntax error.
            try:
                ast.parse(new_code)
                updated[idx] = new_reply
            except SyntaxError:
                pass
    stats["recovered"] = recovered
    return updated, stats


# ---------------------------------------------------------------------------
# Deterministic Triton 3.x & SM120 Shared-Memory Pre-Gate Repairs
# ---------------------------------------------------------------------------


def _is_constexpr_annotation(node: ast.AST | None, tl_aliases: set[str]) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        parts = [p.strip() for p in node.value.strip().split(".") if p.strip()]
    elif isinstance(node, ast.Call):
        parts = _attr_chain(node.func)
    else:
        parts = _attr_chain(node)
    return (len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "constexpr") or parts in (
        ["constexpr"],
        ["triton", "language", "constexpr"],
    )


def _collect_constexpr_params(fn: ast.FunctionDef | ast.AsyncFunctionDef, tl_aliases: set[str]) -> set[str]:
    names: set[str] = set()
    all_args = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
    for arg in all_args:
        if _is_constexpr_annotation(arg.annotation, tl_aliases):
            names.add(arg.arg)
    return names


def _is_compile_time_const_expr(node: ast.AST, constexpr_names: set[str]) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, bool))
    if isinstance(node, ast.Name):
        return node.id in constexpr_names
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_compile_time_const_expr(node.operand, constexpr_names)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.LShift, ast.RShift)
    ):
        return _is_compile_time_const_expr(node.left, constexpr_names) and _is_compile_time_const_expr(
            node.right, constexpr_names
        )
    return False


def _is_scalar_numeric_literal(node: ast.AST) -> tuple[bool, bool]:
    """Return ``(is_scalar_literal, is_zero)`` for numeric constants or ``-float('inf')``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True, float(node.value) == 0.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        ok, is_z = _is_scalar_numeric_literal(node.operand)
        return ok, is_z
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "float"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        s = node.args[0].value.strip().lower()
        if s in ("inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
            return True, False
        try:
            v = float(s)
            return True, v == 0.0
        except ValueError:
            return False, False
    return False, False


def _shape_from_arange(call: ast.Call) -> tuple[ast.expr, ...] | None:
    if len(call.args) == 2:
        start, stop = call.args
        if isinstance(start, ast.Constant) and start.value == 0:
            return (copy.deepcopy(stop),)
        return (ast.BinOp(left=copy.deepcopy(stop), op=ast.Sub(), right=copy.deepcopy(start)),)
    if len(call.args) == 1:
        return (copy.deepcopy(call.args[0]),)
    return None


def _shape_from_tuple_or_list(node: ast.AST) -> tuple[ast.expr, ...] | None:
    if isinstance(node, (ast.Tuple, ast.List)) and node.elts:
        return tuple(copy.deepcopy(e) for e in node.elts)
    return None


def _infer_expr_tensor_shape(
    expr: ast.AST,
    var_shapes: dict[str, tuple[ast.expr, ...]],
    tl_aliases: set[str],
) -> tuple[ast.expr, ...] | None:
    """Conservatively infer Triton tensor shape (or ``None`` if scalar) for SSA loop-carried checks."""
    if isinstance(expr, ast.Name):
        return var_shapes.get(expr.id)
    if isinstance(expr, ast.Constant):
        return None
    if isinstance(expr, ast.UnaryOp):
        return _infer_expr_tensor_shape(expr.operand, var_shapes, tl_aliases)
    if isinstance(expr, ast.BinOp):
        ls = _infer_expr_tensor_shape(expr.left, var_shapes, tl_aliases)
        rs = _infer_expr_tensor_shape(expr.right, var_shapes, tl_aliases)
        if ls is not None and rs is not None:
            return ls if len(ls) >= len(rs) else rs
        return ls or rs
    if isinstance(expr, ast.BoolOp):
        for v in expr.values:
            vs = _infer_expr_tensor_shape(v, var_shapes, tl_aliases)
            if vs is not None:
                return vs
        return None
    if isinstance(expr, ast.Compare):
        ls = _infer_expr_tensor_shape(expr.left, var_shapes, tl_aliases)
        if ls is not None:
            return ls
        for c in expr.comparators:
            cs = _infer_expr_tensor_shape(c, var_shapes, tl_aliases)
            if cs is not None:
                return cs
        return None
    if isinstance(expr, ast.Subscript):
        base_s = _infer_expr_tensor_shape(expr.value, var_shapes, tl_aliases)
        if base_s is None:
            return None
        # Handle simple 1D -> 2D expansion via `x[:, None]` or `x[None, :]`
        if isinstance(expr.slice, ast.Tuple) and len(expr.slice.elts) == 2 and len(base_s) == 1:
            e0, e1 = expr.slice.elts
            if isinstance(e0, ast.Slice) and isinstance(e1, ast.Constant) and e1.value is None:
                return (base_s[0], ast.Constant(value=1))
            if isinstance(e0, ast.Constant) and e0.value is None and isinstance(e1, ast.Slice):
                return (ast.Constant(value=1), base_s[0])
        return base_s
    if isinstance(expr, ast.Call):
        parts = _attr_chain(expr.func)
        # Reductions like `tl.sum(x, axis=0)` reduce a 1D tensor to a scalar!
        if len(parts) == 2 and parts[0] in tl_aliases and parts[1] in _SCALAR_REDUCTION_OPS:
            if expr.args:
                arg_s = _infer_expr_tensor_shape(expr.args[0], var_shapes, tl_aliases)
                if arg_s is None or len(arg_s) <= 1:
                    return None
                # Reducing one axis of a 2D tensor leaves a 1D tensor
                return (arg_s[0],)
            return None
        if len(parts) == 2 and parts[0] in tl_aliases:
            fn_name = parts[1]
            if fn_name == "arange":
                return _shape_from_arange(expr)
            if fn_name in ("zeros", "full") and expr.args:
                return _shape_from_tuple_or_list(expr.args[0])
            if fn_name == "load" and expr.args:
                return _infer_expr_tensor_shape(expr.args[0], var_shapes, tl_aliases)
            if fn_name == "where":
                for a in expr.args:
                    s = _infer_expr_tensor_shape(a, var_shapes, tl_aliases)
                    if s is not None:
                        return s
                return None
            # Elementwise tl.* ops (exp, log, sigmoid, maximum, etc.) preserve operand shape.
            for a in expr.args:
                s = _infer_expr_tensor_shape(a, var_shapes, tl_aliases)
                if s is not None:
                    return s
            return None
        # Method calls like `x.to(tl.float32)` preserve shape of receiver
        if isinstance(expr.func, ast.Attribute):
            return _infer_expr_tensor_shape(expr.func.value, var_shapes, tl_aliases)
    return None


def _repair_ssa_scalar_to_tensor_in_block(
    stmts: list[ast.stmt],
    tl_aliases: set[str],
    primary_tl: str,
) -> int:
    """Repair scalar-initialized loop-carried vars reassigned to tensors inside ``for`` loops."""
    fixes = 0
    # Track most recent scalar literal assignment statement per variable in this statement list.
    scalar_inits: dict[str, tuple[int, bool, ast.expr]] = {}
    outer_shapes: dict[str, tuple[ast.expr, ...]] = {}

    for idx, stmt in enumerate(stmts):
        # Recurse into nested compound blocks (`if row < M:`, `else:`, etc.)
        if isinstance(stmt, ast.If):
            fixes += _repair_ssa_scalar_to_tensor_in_block(stmt.body, tl_aliases, primary_tl)
            fixes += _repair_ssa_scalar_to_tensor_in_block(stmt.orelse, tl_aliases, primary_tl)
            continue
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            fixes += _repair_ssa_scalar_to_tensor_in_block(stmt.body, tl_aliases, primary_tl)
            continue

        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            vname = stmt.targets[0].id
            is_lit, is_zero = _is_scalar_numeric_literal(stmt.value)
            if is_lit:
                scalar_inits[vname] = (idx, is_zero, stmt.value)
                outer_shapes.pop(vname, None)
            else:
                shp = _infer_expr_tensor_shape(stmt.value, outer_shapes, tl_aliases)
                if shp is not None:
                    outer_shapes[vname] = shp
                else:
                    outer_shapes.pop(vname, None)
                scalar_inits.pop(vname, None)
            continue

        if isinstance(stmt, ast.For):
            # Recurse into nested blocks inside loop body first
            fixes += _repair_ssa_scalar_to_tensor_in_block(stmt.body, tl_aliases, primary_tl)

            loop_shapes = dict(outer_shapes)
            promoted: dict[str, tuple[ast.expr, ...]] = {}
            for body_stmt in stmt.body:
                if (
                    isinstance(body_stmt, ast.Assign)
                    and len(body_stmt.targets) == 1
                    and isinstance(body_stmt.targets[0], ast.Name)
                ):
                    tname = body_stmt.targets[0].id
                    shp = _infer_expr_tensor_shape(body_stmt.value, loop_shapes, tl_aliases)
                    if shp is not None:
                        loop_shapes[tname] = shp
                        if tname in scalar_inits:
                            promoted[tname] = shp
                elif isinstance(body_stmt, ast.AugAssign) and isinstance(body_stmt.target, ast.Name):
                    tname = body_stmt.target.id
                    shp = _infer_expr_tensor_shape(body_stmt.value, loop_shapes, tl_aliases)
                    if shp is not None:
                        loop_shapes[tname] = shp
                        if tname in scalar_inits:
                            promoted[tname] = shp

            for vname, shp in promoted.items():
                init_idx, is_zero, orig_val = scalar_inits[vname]
                init_stmt = stmts[init_idx]
                if not isinstance(init_stmt, ast.Assign):
                    continue
                shape_tuple = ast.Tuple(elts=list(shp), ctx=ast.Load())
                dtype_kw = ast.keyword(arg="dtype", value=_build_attr(primary_tl, "float32"))
                if is_zero:
                    init_stmt.value = ast.Call(
                        func=_build_attr(primary_tl, "zeros"),
                        args=[shape_tuple],
                        keywords=[dtype_kw],
                    )
                else:
                    init_stmt.value = ast.Call(
                        func=_build_attr(primary_tl, "full"),
                        args=[shape_tuple, copy.deepcopy(orig_val)],
                        keywords=[dtype_kw],
                    )
                outer_shapes[vname] = shp
                scalar_inits.pop(vname, None)
                fixes += 1

    return fixes


def _extract_int_const(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return int(node.value)
    return None


def estimate_gemm_shmem_bytes(
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    *,
    elem_bytes: int = 4,
    n_b_tiles: int = 1,
) -> int:
    """Estimate pipelined Triton GEMM shared-memory bytes for ``(BLOCK_M, BLOCK_N, BLOCK_K, num_stages)``."""
    stage_mult = max(1, int(num_stages) - 1)
    tile_elems = int(block_m) * int(block_k) + int(n_b_tiles) * int(block_k) * int(block_n)
    return tile_elems * int(elem_bytes) * stage_mult


def _clamp_sm120_tile_config(
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    *,
    elem_bytes: int,
    n_b_tiles: int,
    budget_bytes: int = SM120_SAFE_SHMEM_BYTES,
) -> tuple[int, int, int, int, bool]:
    """Clamp oversized GEMM tile/stage params so shared memory stays within SM120's <=96 KB safe budget."""
    bm, bn, bk, ns = int(block_m), int(block_n), int(block_k), int(num_stages)
    if estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) <= budget_bytes:
        return bm, bn, bk, ns, False

    # Step 1: reduce pipeline depth first (3+ -> 2)
    if ns > 2:
        ns = 2
    if estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) <= budget_bytes:
        return bm, bn, bk, ns, True

    # Step 2: halve BLOCK_K down to 32
    while (
        bk > 32
        and estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) > budget_bytes
    ):
        bk = max(32, bk // 2)
    if estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) <= budget_bytes:
        return bm, bn, bk, ns, True

    # Step 3: reduce BLOCK_N / BLOCK_M down to 64 if still over budget
    while (
        max(bm, bn) > 64
        and estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) > budget_bytes
    ):
        if bn >= bm and bn > 64:
            bn = max(64, bn // 2)
        elif bm > 64:
            bm = max(64, bm // 2)
        else:
            break

    # Step 4: final fallback to num_stages=1 or BLOCK_K=16 if still extreme
    if estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) > budget_bytes and ns > 1:
        ns = 1
    while (
        bk > 16
        and estimate_gemm_shmem_bytes(bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles) > budget_bytes
    ):
        bk = max(16, bk // 2)

    return bm, bn, bk, ns, True


def _infer_kernel_gemm_characteristics(
    tree: ast.Module, triton_aliases: set[str], tl_aliases: set[str]
) -> tuple[int, int]:
    """Infer ``(n_b_tiles, elem_bytes)`` across ``@triton.jit`` GEMM kernels in ``tree``."""
    max_dots = 0
    uses_fp32_dot = False
    for node in tree.body:
        if not _is_triton_jit_func(node, triton_aliases):
            continue
        dots_in_fn = 0
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                parts = _attr_chain(sub.func)
                if (len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "dot") or parts == ["dot"]:
                    dots_in_fn += 1
                    for kw in sub.keywords:
                        if (
                            kw.arg == "input_precision"
                            and isinstance(kw.value, ast.Constant)
                            and str(kw.value.value).lower() == "ieee"
                        ):
                            uses_fp32_dot = True
        max_dots = max(max_dots, dots_in_fn)

    # Also check ModelNew parameter/input dtypes if no explicit ieee flag was present
    has_fp32_param = False
    has_bf16_or_fp16_param = False
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "torch":
            if sub.attr == "float32":
                has_fp32_param = True
            elif sub.attr in ("bfloat16", "float16"):
                has_bf16_or_fp16_param = True

    n_b_tiles = 2 if max_dots >= 2 else 1
    if uses_fp32_dot or (has_fp32_param and not has_bf16_or_fp16_param):
        elem_bytes = 4
    elif has_bf16_or_fp16_param:
        elem_bytes = 2
    else:
        # Conservative default for SM120 safety when dtype is not statically visible
        elem_bytes = 4
    return n_b_tiles, elem_bytes


def _clamp_autotune_configs_sm120(
    tree: ast.Module,
    triton_aliases: set[str],
    tl_aliases: set[str],
    *,
    n_b_tiles: int,
    elem_bytes: int,
) -> list[str]:
    repairs: list[str] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not (isinstance(dec, ast.Call) and _is_triton_autotune_decorator(dec, triton_aliases)):
                continue
            cfg_list = dec.args[0] if dec.args else None
            if cfg_list is None:
                for kw in dec.keywords:
                    if kw.arg == "configs":
                        cfg_list = kw.value
                        break
            if not isinstance(cfg_list, (ast.List, ast.Tuple)):
                continue
            seen_sigs: set[tuple[Any, ...]] = set()
            dedup_elts: list[ast.expr] = []
            changed_any = False
            for elt in cfg_list.elts:
                if not isinstance(elt, ast.Call):
                    dedup_elts.append(elt)
                    continue
                parts = _attr_chain(elt.func)
                if not (
                    (len(parts) == 2 and parts[0] in (triton_aliases | tl_aliases) and parts[1] == "Config")
                    or parts == ["Config"]
                ):
                    dedup_elts.append(elt)
                    continue
                d_node = elt.args[0] if (elt.args and isinstance(elt.args[0], ast.Dict)) else None
                if d_node is None:
                    for kw in elt.keywords:
                        if kw.arg == "kwargs" and isinstance(kw.value, ast.Dict):
                            d_node = kw.value
                            break
                if d_node is None:
                    dedup_elts.append(elt)
                    continue

                key_idx: dict[str, int] = {}
                for i, k in enumerate(d_node.keys):
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        key_idx[k.value] = i
                bm_k = "BLOCK_M" if "BLOCK_M" in key_idx else ("BM" if "BM" in key_idx else None)
                bn_k = "BLOCK_N" if "BLOCK_N" in key_idx else ("BN" if "BN" in key_idx else None)
                bk_k = "BLOCK_K" if "BLOCK_K" in key_idx else ("BK" if "BK" in key_idx else None)
                if not (bm_k and bn_k and bk_k):
                    dedup_elts.append(elt)
                    continue
                bm = _extract_int_const(d_node.values[key_idx[bm_k]])
                bn = _extract_int_const(d_node.values[key_idx[bn_k]])
                bk = _extract_int_const(d_node.values[key_idx[bk_k]])
                if bm is None or bn is None or bk is None:
                    dedup_elts.append(elt)
                    continue

                ns_kw = next((kw for kw in elt.keywords if kw.arg == "num_stages"), None)
                ns = _extract_int_const(ns_kw.value) if ns_kw is not None else 2
                if ns is None:
                    ns = 2

                nbm, nbn, nbk, nns, did_clamp = _clamp_sm120_tile_config(
                    bm, bn, bk, ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles
                )
                if did_clamp:
                    changed_any = True
                    d_node.values[key_idx[bm_k]] = ast.Constant(value=nbm)
                    d_node.values[key_idx[bn_k]] = ast.Constant(value=nbn)
                    d_node.values[key_idx[bk_k]] = ast.Constant(value=nbk)
                    if ns_kw is not None:
                        ns_kw.value = ast.Constant(value=nns)
                    else:
                        elt.keywords.append(ast.keyword(arg="num_stages", value=ast.Constant(value=nns)))
                    repairs.append(f"sm120_shmem_autotune_clamp({bm}x{bn}x{bk},s{ns}->{nbm}x{nbn}x{nbk},s{nns})")

                sig = (
                    tuple(
                        (
                            k.value if isinstance(k, ast.Constant) else None,
                            v.value if isinstance(v, ast.Constant) else ast.dump(v),
                        )
                        for k, v in zip(d_node.keys, d_node.values, strict=False)
                    ),
                    tuple(
                        (kw.arg, kw.value.value if isinstance(kw.value, ast.Constant) else ast.dump(kw.value))
                        for kw in elt.keywords
                    ),
                )
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    dedup_elts.append(elt)

            if changed_any and isinstance(cfg_list, (ast.List, ast.Tuple)):
                cfg_list.elts = dedup_elts
    return repairs


def _clamp_hardcoded_host_launches_sm120(
    tree: ast.Module,
    triton_aliases: set[str],
    *,
    n_b_tiles: int,
    elem_bytes: int,
) -> list[str]:
    """Clamp hardcoded ``BLOCK_M/N/K`` & ``num_stages`` in ``ModelNew.forward`` launches for SM120."""
    repairs: list[str] = []
    jit_names = {n.name for n in tree.body if _is_triton_jit_func(n, triton_aliases)}
    if not jit_names:
        return repairs

    def _process_host_func(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        # Map local scalar int var name -> (Assign stmt, index-in-tuple or None, int value)
        const_bindings: dict[str, tuple[ast.Assign, int | None, int]] = {}
        for stmt in fn.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                tgt = stmt.targets[0]
                if isinstance(tgt, ast.Name):
                    iv = _extract_int_const(stmt.value)
                    if iv is not None:
                        const_bindings[tgt.id] = (stmt, None, iv)
                elif (
                    isinstance(tgt, ast.Tuple)
                    and isinstance(stmt.value, ast.Tuple)
                    and len(tgt.elts) == len(stmt.value.elts)
                ):
                    for pos, (t_elt, v_elt) in enumerate(zip(tgt.elts, stmt.value.elts, strict=True)):
                        if isinstance(t_elt, ast.Name):
                            iv = _extract_int_const(v_elt)
                            if iv is not None:
                                const_bindings[t_elt.id] = (stmt, pos, iv)

        def _resolve_kw_int(kw: ast.keyword | None) -> tuple[int | None, str | None]:
            if kw is None:
                return None, None
            iv = _extract_int_const(kw.value)
            if iv is not None:
                return iv, None
            if isinstance(kw.value, ast.Name) and kw.value.id in const_bindings:
                return const_bindings[kw.value.id][2], kw.value.id
            return None, None

        def _set_kw_or_var(kw: ast.keyword, var_name: str | None, new_val: int) -> None:
            if var_name is not None and var_name in const_bindings:
                assign_stmt, tuple_pos, _ = const_bindings[var_name]
                if tuple_pos is None:
                    assign_stmt.value = ast.Constant(value=new_val)
                elif isinstance(assign_stmt.value, ast.Tuple):
                    assign_stmt.value.elts[tuple_pos] = ast.Constant(value=new_val)
                const_bindings[var_name] = (assign_stmt, tuple_pos, new_val)
            else:
                kw.value = ast.Constant(value=new_val)

        for sub in ast.walk(fn):
            if not isinstance(sub, ast.Call):
                continue
            if not (
                isinstance(sub.func, ast.Subscript)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id in jit_names
            ):
                continue

            kw_map = {kw.arg: kw for kw in sub.keywords if kw.arg is not None}
            bm_kw = kw_map.get("BLOCK_M") or kw_map.get("BM")
            bn_kw = kw_map.get("BLOCK_N") or kw_map.get("BN")
            bk_kw = kw_map.get("BLOCK_K") or kw_map.get("BK")
            ns_kw = kw_map.get("num_stages")
            bm, bm_var = _resolve_kw_int(bm_kw)
            bn, bn_var = _resolve_kw_int(bn_kw)
            bk, bk_var = _resolve_kw_int(bk_kw)
            ns, ns_var = _resolve_kw_int(ns_kw)
            if bm is None or bn is None or bk is None:
                continue
            eff_ns = ns if ns is not None else 2
            nbm, nbn, nbk, nns, did_clamp = _clamp_sm120_tile_config(
                bm, bn, bk, eff_ns, elem_bytes=elem_bytes, n_b_tiles=n_b_tiles
            )
            if not did_clamp:
                continue

            if bm_kw is not None and nbm != bm:
                _set_kw_or_var(bm_kw, bm_var, nbm)
            if bn_kw is not None and nbn != bn:
                _set_kw_or_var(bn_kw, bn_var, nbn)
            if bk_kw is not None and nbk != bk:
                _set_kw_or_var(bk_kw, bk_var, nbk)
            if ns_kw is not None and nns != eff_ns:
                _set_kw_or_var(ns_kw, ns_var, nns)
            elif ns_kw is None and nns != eff_ns:
                sub.keywords.append(ast.keyword(arg="num_stages", value=ast.Constant(value=nns)))
            repairs.append(f"sm120_shmem_launch_clamp({bm}x{bn}x{bk},s{eff_ns}->{nbm}x{nbn}x{nbk},s{nns})")

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _process_host_func(item)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _is_triton_jit_func(
            node, triton_aliases
        ):
            _process_host_func(node)

    return repairs


def repair_standalone_triton3_and_shmem(
    code: str,
    target_arch: str = "SM120",
) -> tuple[str, list[str]]:
    """Deterministically repair Triton 3.x API/SSA errors and SM120 (101 KB) shared-memory cliffs.

    Repairs applied:
      1. ``tl.Config(...)`` -> ``triton.Config(...)``
      2. ``<expr>.float()`` inside ``@triton.jit`` -> ``<expr>.to(tl.float32)``
      3. ``tl.static_range(non_constexpr)`` inside ``@triton.jit`` -> ``range(...)``
      4. ``tl.log1p(x)`` inside ``@triton.jit`` -> ``tl.log(1.0 + x)``
      5. Triton 3.x SSA scalar->tensor loop-carried accumulator mismatch inside ``@triton.jit``
      6. SM120 shared-memory clamp (``<= 96 KB`` safe budget for ``101 KB`` hardware cliff)

    Returns ``(repaired_code, applied_repairs)``. If no repairs trigger, returns ``(code, [])`` unchanged.
    """
    if not code or not code.strip():
        return code, []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, []

    triton_aliases, tl_aliases, primary_triton, primary_tl = _collect_import_aliases(tree)
    repairs: list[str] = []

    # Rule 1: `tl.Config(...)` -> `triton.Config(...)` anywhere in module (autotune decorators, etc.)
    tl_config_fixes = 0

    class _TlConfigTransformer(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            nonlocal tl_config_fixes
            self.generic_visit(node)
            parts = _attr_chain(node.func)
            if len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "Config":
                node.func = _build_attr(primary_triton, "Config")
                tl_config_fixes += 1
            return node

    tree = _TlConfigTransformer().visit(tree)
    if tl_config_fixes:
        repairs.append(f"tl_config_to_triton_config({tl_config_fixes})")

    # Rules 2, 3, 4, 5: strictly inside `@triton.jit` functions
    float_fixes = 0
    static_range_fixes = 0
    log1p_fixes = 0
    ssa_fixes = 0

    class _JitBodyTransformer(ast.NodeTransformer):
        def __init__(self, constexpr_params: set[str]) -> None:
            self._constexpr_params = constexpr_params

        def visit_Call(self, call: ast.Call) -> ast.AST:
            nonlocal float_fixes, static_range_fixes, log1p_fixes
            self.generic_visit(call)

            # Rule 2: `<expr>.float()` -> `<expr>.to(tl.float32)` inside `@triton.jit`
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "float"
                and not call.args
                and not call.keywords
            ):
                recv = call.func.value
                # Guard against `tl.float()` or module attribute edge cases
                if not (isinstance(recv, ast.Name) and recv.id in (tl_aliases | triton_aliases | {"torch"})):
                    call.func = ast.Attribute(value=recv, attr="to", ctx=ast.Load())
                    call.args = [_build_attr(primary_tl, "float32")]
                    float_fixes += 1
                    return call

            parts = _attr_chain(call.func)

            # Rule 3: `tl.static_range(non_constexpr)` -> `range(...)`
            if (
                (len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "static_range")
                or parts == ["triton", "language", "static_range"]
            ) and (
                not call.args or not all(_is_compile_time_const_expr(a, self._constexpr_params) for a in call.args)
            ):
                call.func = ast.Name(id="range", ctx=ast.Load())
                static_range_fixes += 1
                return call

            # Rule 4: `tl.log1p(x)` (or `tl.math.log1p(x)`) -> `tl.log(1.0 + x)`
            if (
                (
                    (len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "log1p")
                    or (len(parts) == 3 and parts[0] in tl_aliases and parts[1] == "math" and parts[2] == "log1p")
                )
                and len(call.args) == 1
                and not call.keywords
            ):
                x_expr = call.args[0]
                call.func = _build_attr(primary_tl, "log")
                call.args = [
                    ast.BinOp(
                        left=ast.Constant(value=1.0),
                        op=ast.Add(),
                        right=x_expr,
                    )
                ]
                log1p_fixes += 1
                return call

            return call

    for node in tree.body:
        if not _is_triton_jit_func(node, triton_aliases):
            continue
        assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        constexpr_params = _collect_constexpr_params(node, tl_aliases)
        _JitBodyTransformer(constexpr_params).visit(node)
        ssa_fixes += _repair_ssa_scalar_to_tensor_in_block(node.body, tl_aliases, primary_tl)

    if float_fixes:
        repairs.append(f"jit_float_to_f32({float_fixes})")
    if static_range_fixes:
        repairs.append(f"static_range_to_range({static_range_fixes})")
    if log1p_fixes:
        repairs.append(f"tl_log1p_to_log({log1p_fixes})")
    if ssa_fixes:
        repairs.append(f"ssa_loop_scalar_to_tensor({ssa_fixes})")

    # Rule 6: SM120 (101 KB shmem cliff) config clamp to safe <= 96 KB
    norm_arch = str(target_arch or "").strip().upper().replace("_", "").replace("-", "")
    if norm_arch in _LOW_SHMEM_ARCHS:
        n_b_tiles, elem_bytes = _infer_kernel_gemm_characteristics(tree, triton_aliases, tl_aliases)
        repairs.extend(
            _clamp_autotune_configs_sm120(tree, triton_aliases, tl_aliases, n_b_tiles=n_b_tiles, elem_bytes=elem_bytes)
        )
        repairs.extend(
            _clamp_hardcoded_host_launches_sm120(tree, triton_aliases, n_b_tiles=n_b_tiles, elem_bytes=elem_bytes)
        )

    if not repairs:
        return code, []

    ast.fix_missing_locations(tree)
    return ast.unparse(tree), repairs
