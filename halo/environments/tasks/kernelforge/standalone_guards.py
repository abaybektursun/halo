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
_CONFIG_HOIST_KEYS = frozenset({"num_warps", "num_stages", "num_ctas", "maxnreg"})
_CONFIG_INVALID_KWARGS = frozenset({"prune_configs_by"})

_SCALAR_REDUCTION_OPS = frozenset({"sum", "max", "min", "argmax", "argmin"})
_TENSOR_CREATORS = frozenset({"arange", "zeros", "full", "load"})
_HALF_PARAM_NAMES = frozenset({"HALF", "HALF_D", "HALF_DIM", "D_HALF", "HD_HALF", "HALF_HEAD_DIM"})
_DIM_PARAM_NAMES = frozenset({"D", "HEAD_DIM", "HD", "DIM"})
_BLOCK_PREFIXES = ("BLOCK", "BM", "BN", "BK", "TILE_")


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


def _collect_triton_config_aliases(tree: ast.Module) -> set[str]:
    """Collect bare names referring to ``triton.Config`` (explicit imports plus non-shadowed ``Config``)."""
    defined_locally = {
        node.name for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }
    aliases: set[str] = set()
    if "Config" not in defined_locally:
        aliases.add("Config")
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in (
            "triton",
            "triton.runtime",
            "triton.runtime.autotuner",
            "triton.autotuner",
        ):
            for alias in node.names:
                if alias.name == "Config":
                    name = alias.asname or "Config"
                    if name not in defined_locally:
                        aliases.add(name)
    return aliases


def _ast_pos_to_char_offset(lines: list[str], line_starts: list[int], lineno: int, col_byte_offset: int) -> int:
    """Convert 1-indexed ``lineno`` and UTF-8 byte ``col_offset`` to an exact character index in ``code``."""
    line = lines[lineno - 1]
    char_col = len(line.encode("utf-8")[:col_byte_offset].decode("utf-8"))
    return line_starts[lineno - 1] + char_col


def _strip_kwarg_nodes_preserving_format(
    code: str,
    kw_nodes: Sequence[ast.keyword],
    expected_tree: ast.Module,
) -> str | None:
    """Surgically remove ``ast.keyword`` spans from ``code`` while preserving surrounding formatting/comments.

    Verifies exact AST equivalence against ``expected_tree``; returns ``None`` to fall back to ``ast.unparse``
    if any unexpected lexical edge case prevents a verified formatting-preserving edit.
    """
    lines = code.splitlines(keepends=True)
    if not lines:
        return None
    line_starts: list[int] = []
    pos = 0
    for ln in lines:
        line_starts.append(pos)
        pos += len(ln)

    spans: list[tuple[int, int, int, int]] = []
    for kw in kw_nodes:
        if kw.lineno is None or kw.end_lineno is None or kw.col_offset is None or kw.end_col_offset is None:
            return None
        start_idx = _ast_pos_to_char_offset(lines, line_starts, kw.lineno, kw.col_offset)
        end_idx = _ast_pos_to_char_offset(lines, line_starts, kw.end_lineno, kw.end_col_offset)
        spans.append((start_idx, end_idx, kw.lineno, kw.end_lineno))

    # Apply edits from end to start so earlier character indices remain valid.
    spans.sort(key=lambda item: item[0], reverse=True)
    out = code
    for start_idx, end_idx, start_lineno, end_lineno in spans:
        line_start = line_starts[start_lineno - 1]
        line_end = line_starts[end_lineno - 1] + len(lines[end_lineno - 1])
        prefix_on_line = code[line_start:start_idx]
        suffix_raw = code[end_idx:line_end].rstrip("\r\n")
        suffix_trim = suffix_raw.lstrip(" \t")
        suffix_after_comma = suffix_trim[1:].lstrip(" \t") if suffix_trim.startswith(",") else suffix_trim
        suffix_own_line_ok = suffix_after_comma == "" or suffix_after_comma.startswith("#")

        if prefix_on_line.strip(" \t") == "" and suffix_own_line_ok:
            # Kwarg occupies its own line(s) exclusively: remove whole line(s) cleanly.
            del_start, del_end = line_start, line_end
        else:
            # Inline kwarg inside single-line or compact call.
            j = end_idx
            while j < len(out) and out[j] in " \t":
                j += 1
            if j < len(out) and out[j] == ",":
                after_comma = j + 1
                while after_comma < len(out) and out[after_comma] in " \t":
                    after_comma += 1
                # Check if this is the last argument with a trailing comma (`..., prune_configs_by=x,)`).
                k = start_idx - 1
                while k >= 0 and out[k] in " \t\r\n":
                    k -= 1
                if after_comma < len(out) and out[after_comma] == ")" and k >= 0 and out[k] == ",":
                    del_start, del_end = k, end_idx
                else:
                    del_start, del_end = start_idx, after_comma
            else:
                k = start_idx - 1
                while k >= 0 and out[k] in " \t\r\n":
                    k -= 1
                if k >= 0 and out[k] == ",":
                    del_start, del_end = k, end_idx
                else:
                    del_start, del_end = start_idx, end_idx
        out = out[:del_start] + out[del_end:]

    try:
        reparsed = ast.parse(out)
    except SyntaxError:
        return None
    if ast.dump(reparsed) != ast.dump(expected_tree):
        return None
    return out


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


def _match_1d_tensor_init(
    node: ast.AST,
    tl_aliases: set[str],
) -> tuple[bool, ast.expr | None]:
    """Return ``(is_1d_init, fill_val_expr_or_none)`` for ``tl.zeros((BLOCK,), ...)`` / ``tl.full((BLOCK,), v, ...)``."""
    if not isinstance(node, ast.Call):
        return False, None
    parts = _attr_chain(node.func)
    if not (len(parts) == 2 and parts[0] in tl_aliases and parts[1] in ("zeros", "full")):
        return False, None
    if not node.args:
        return False, None
    shp = _shape_from_tuple_or_list(node.args[0])
    if shp is None or len(shp) != 1:
        return False, None
    if parts[1] == "full" and len(node.args) >= 2:
        return True, node.args[1]
    return True, None


def _extract_scalar_reduction_op(
    node: ast.AST,
    var_shapes: dict[str, tuple[ast.expr, ...]],
    tl_aliases: set[str],
) -> str | None:
    """Return reduction op name (``max``/``min``/``sum``) if ``node`` reduces a 1D tensor to a scalar."""
    if not isinstance(node, ast.Call):
        return None
    parts = _attr_chain(node.func)
    if not (len(parts) == 2 and parts[0] in tl_aliases and parts[1] in ("max", "min", "sum")):
        return None
    if not node.args:
        return None
    arg_s = _infer_expr_tensor_shape(node.args[0], var_shapes, tl_aliases)
    if arg_s is None or len(arg_s) <= 1:
        return parts[1]
    return None


def _make_neg_inf_expr() -> ast.expr:
    return ast.UnaryOp(
        op=ast.USub(),
        operand=ast.Call(func=ast.Name(id="float", ctx=ast.Load()), args=[ast.Constant(value="inf")], keywords=[]),
    )


def _make_pos_inf_expr() -> ast.expr:
    return ast.Call(func=ast.Name(id="float", ctx=ast.Load()), args=[ast.Constant(value="inf")], keywords=[])


def _repair_ssa_loop_in_block(
    stmts: list[ast.stmt],
    tl_aliases: set[str],
    primary_tl: str,
) -> tuple[int, int]:
    """Repair both scalar->tensor and tensor->scalar loop-carried SSA mismatches inside ``for`` loops."""
    s2t_fixes = 0
    t2s_fixes = 0
    # Track most recent scalar literal assignment or 1D tensor init statement per variable in this statement list.
    scalar_inits: dict[str, tuple[int, bool, ast.expr]] = {}
    tensor_inits: dict[str, tuple[int, ast.expr | None]] = {}
    outer_shapes: dict[str, tuple[ast.expr, ...]] = {}

    for idx, stmt in enumerate(stmts):
        # Recurse into nested compound blocks (`if row < M:`, `else:`, etc.)
        if isinstance(stmt, ast.If):
            s1, t1 = _repair_ssa_loop_in_block(stmt.body, tl_aliases, primary_tl)
            s2, t2 = _repair_ssa_loop_in_block(stmt.orelse, tl_aliases, primary_tl)
            s2t_fixes += s1 + s2
            t2s_fixes += t1 + t2
            continue
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            s1, t1 = _repair_ssa_loop_in_block(stmt.body, tl_aliases, primary_tl)
            s2t_fixes += s1
            t2s_fixes += t1
            continue

        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            vname = stmt.targets[0].id
            is_lit, is_zero = _is_scalar_numeric_literal(stmt.value)
            if is_lit:
                scalar_inits[vname] = (idx, is_zero, stmt.value)
                tensor_inits.pop(vname, None)
                outer_shapes.pop(vname, None)
            else:
                is_1d_init, fill_expr = _match_1d_tensor_init(stmt.value, tl_aliases)
                shp = _infer_expr_tensor_shape(stmt.value, outer_shapes, tl_aliases)
                if shp is not None:
                    outer_shapes[vname] = shp
                else:
                    outer_shapes.pop(vname, None)
                scalar_inits.pop(vname, None)
                if is_1d_init:
                    tensor_inits[vname] = (idx, fill_expr)
                else:
                    tensor_inits.pop(vname, None)
            continue

        if isinstance(stmt, ast.For):
            # Recurse into nested blocks inside loop body first
            s1, t1 = _repair_ssa_loop_in_block(stmt.body, tl_aliases, primary_tl)
            s2t_fixes += s1
            t2s_fixes += t1

            loop_shapes = dict(outer_shapes)
            final_assigned_shape: dict[str, tuple[ast.expr, ...] | None] = {}
            loop_scalar_red_op: dict[str, str] = {}
            for body_stmt in stmt.body:
                if (
                    isinstance(body_stmt, ast.Assign)
                    and len(body_stmt.targets) == 1
                    and isinstance(body_stmt.targets[0], ast.Name)
                ):
                    tname = body_stmt.targets[0].id
                    red_op = _extract_scalar_reduction_op(body_stmt.value, loop_shapes, tl_aliases)
                    shp = _infer_expr_tensor_shape(body_stmt.value, loop_shapes, tl_aliases)
                    if shp is not None:
                        loop_shapes[tname] = shp
                        final_assigned_shape[tname] = shp
                        loop_scalar_red_op.pop(tname, None)
                    else:
                        loop_shapes.pop(tname, None)
                        final_assigned_shape[tname] = None
                        if red_op is not None:
                            loop_scalar_red_op[tname] = red_op
                elif isinstance(body_stmt, ast.AugAssign) and isinstance(body_stmt.target, ast.Name):
                    tname = body_stmt.target.id
                    shp = _infer_expr_tensor_shape(body_stmt.value, loop_shapes, tl_aliases)
                    if shp is not None:
                        loop_shapes[tname] = shp
                        final_assigned_shape[tname] = shp
                        loop_scalar_red_op.pop(tname, None)

            # Case 1: Scalar init -> Tensor at loop backedge
            for vname, shp in list(final_assigned_shape.items()):
                if shp is None or vname not in scalar_inits:
                    continue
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
                s2t_fixes += 1

            # Case 2 (dual): 1D Tensor init -> Scalar reduction at loop backedge
            for vname, shp in list(final_assigned_shape.items()):
                if shp is not None or vname not in tensor_inits or vname not in loop_scalar_red_op:
                    continue
                init_idx, fill_expr = tensor_inits[vname]
                init_stmt = stmts[init_idx]
                if not isinstance(init_stmt, ast.Assign):
                    continue
                red_op = loop_scalar_red_op[vname]
                if fill_expr is not None:
                    init_stmt.value = copy.deepcopy(fill_expr)
                elif red_op == "max":
                    init_stmt.value = _make_neg_inf_expr()
                elif red_op == "min":
                    init_stmt.value = _make_pos_inf_expr()
                else:
                    init_stmt.value = ast.Constant(value=0.0)
                outer_shapes.pop(vname, None)
                tensor_inits.pop(vname, None)
                t2s_fixes += 1

    return s2t_fixes, t2s_fixes


def _repair_ssa_scalar_to_tensor_in_block(
    stmts: list[ast.stmt],
    tl_aliases: set[str],
    primary_tl: str,
) -> int:
    """Repair scalar-initialized loop-carried vars reassigned to tensors inside ``for`` loops."""
    s2t, _t2s = _repair_ssa_loop_in_block(stmts, tl_aliases, primary_tl)
    return s2t


# ---------------------------------------------------------------------------
# v2 Deterministic AST Repairs (Pointer Shadowing, Broadcast, Unused Ptr, OOB)
# ---------------------------------------------------------------------------


def _contains_name(node: ast.AST, var_name: str) -> bool:
    """Return True if ``var_name`` appears anywhere as an ``ast.Name`` inside ``node``."""
    return any(isinstance(sub, ast.Name) and sub.id == var_name for sub in ast.walk(node))


def _is_pointer_arith_rhs(rhs: ast.AST, var_name: str, tl_aliases: set[str]) -> bool:
    """Return True if ``rhs`` is pointer arithmetic on ``var_name``.

    Handles arbitrary nested/chained ``Add``/``Sub`` pointer offsets (e.g. ``p + a + b``,
    ``(p + off1) - off2``, ``(p + a) + (b * stride)``, ``p + (-off)``, ``a + (b + p)``),
    ``tl.advance(p, ...)`` (including nested pointer arithmetic), and conditional pointer
    advances (``p + stride if cond else p``), while rejecting scalar expressions (``a + b``,
    ``p * 2 + 1``, ``off - p``, ``-p``, ``p + p``, ``tl.load(p) + 1``).
    """

    def _is_ptr_term(node: ast.AST) -> bool:
        if isinstance(node, ast.Name) and node.id == var_name:
            return True
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return _is_ptr_term(node.operand)
        return _is_ptr_arith(node)

    def _is_ptr_arith(node: ast.AST) -> bool:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return _is_ptr_arith(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            if _is_ptr_term(node.left) and not _contains_name(node.right, var_name):
                return True
            return (
                isinstance(node.op, ast.Add) and _is_ptr_term(node.right) and not _contains_name(node.left, var_name)
            )
        if isinstance(node, ast.Call):
            parts = _attr_chain(node.func)
            if len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "advance":
                ptr_arg: ast.AST | None = None
                if node.args:
                    ptr_arg = node.args[0]
                else:
                    for kw in node.keywords:
                        if kw.arg == "base":
                            ptr_arg = kw.value
                            break
                if ptr_arg is not None and _is_ptr_term(ptr_arg):
                    return True
        if isinstance(node, ast.IfExp):
            return (
                _is_ptr_term(node.body)
                and _is_ptr_term(node.orelse)
                and (_is_ptr_arith(node.body) or _is_ptr_arith(node.orelse))
            )
        return False

    return _is_ptr_arith(rhs)


def _is_tl_ptr_call(node: ast.Call, tl_aliases: set[str]) -> bool:
    parts = _attr_chain(node.func)
    if len(parts) == 2 and parts[0] in tl_aliases:
        return parts[1] in ("load", "store") or parts[1].startswith("atomic_")
    return False


def _node_uses_name_as_ptr_or_elemty(node: ast.AST, name: str, tl_aliases: set[str]) -> bool:
    """Return True if ``node`` uses ``name`` inside a ``tl.load/store/atomic`` pointer arg or ``name.dtype.element_ty``."""
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Attribute)
            and sub.attr == "element_ty"
            and isinstance(sub.value, ast.Attribute)
            and sub.value.attr == "dtype"
            and isinstance(sub.value.value, ast.Name)
            and sub.value.value.id == name
        ):
            return True
        if isinstance(sub, ast.Call) and _is_tl_ptr_call(sub, tl_aliases):
            ptr_args: list[ast.AST] = []
            if sub.args:
                ptr_args.append(sub.args[0])
            for kw in sub.keywords:
                if kw.arg == "pointer":
                    ptr_args.append(kw.value)
            for pa in ptr_args:
                for pn in ast.walk(pa):
                    if isinstance(pn, ast.Name) and pn.id == name:
                        return True
    return False


def _collect_all_names_in_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names: set[str] = set()
    for arg in (
        list(fn.args.posonlyargs)
        + list(fn.args.args)
        + list(fn.args.kwonlyargs)
        + ([fn.args.vararg] if fn.args.vararg else [])
        + ([fn.args.kwarg] if fn.args.kwarg else [])
    ):
        names.add(arg.arg)
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
    return names


def _repair_pointer_param_shadowing(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    tree: ast.Module,
    triton_aliases: set[str],
    tl_aliases: set[str],
) -> int:
    """Rename shadowed pointer params ``p`` -> ``_p_ptr`` when ``p`` is reassigned and later used as pointer/element_ty."""
    constexpr_params = _collect_constexpr_params(fn, tl_aliases)
    all_params = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
    cand_params = [a for a in all_params if a.arg not in constexpr_params]
    if not cand_params:
        return 0

    cand_name_set = {a.arg for a in cand_params}
    reassigned_params: set[str] = set()
    for sub in ast.walk(fn):
        if (
            isinstance(sub, ast.Assign)
            and len(sub.targets) == 1
            and isinstance(sub.targets[0], ast.Name)
            and sub.targets[0].id in cand_name_set
            and not _is_pointer_arith_rhs(sub.value, sub.targets[0].id, tl_aliases)
        ):
            reassigned_params.add(sub.targets[0].id)
    if not reassigned_params:
        return 0
    cand_params = [a for a in cand_params if a.arg in reassigned_params]

    def _find_shadowed_with_post_ptr_use(param_name: str, stmts: list[ast.stmt], already_shadowed: bool) -> bool:
        shadowed = already_shadowed
        for st in stmts:
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == param_name
                and not _is_pointer_arith_rhs(st.value, param_name, tl_aliases)
            ):
                if shadowed and _node_uses_name_as_ptr_or_elemty(st.value, param_name, tl_aliases):
                    return True
                shadowed = True
                continue
            if shadowed and _node_uses_name_as_ptr_or_elemty(st, param_name, tl_aliases):
                return True
            if isinstance(st, ast.For):
                # Inside a loop, if param_name is shadowed inside the loop body AND used as a pointer anywhere in the loop
                # (even earlier in the loop body, which hits on iteration >= 2!), it is a shadowing bug.
                loop_has_shadow = any(
                    isinstance(bs, ast.Assign)
                    and len(bs.targets) == 1
                    and isinstance(bs.targets[0], ast.Name)
                    and bs.targets[0].id == param_name
                    and not _is_pointer_arith_rhs(bs.value, param_name, tl_aliases)
                    for bs in ast.walk(st)
                )
                if loop_has_shadow and _node_uses_name_as_ptr_or_elemty(st, param_name, tl_aliases):
                    return True
                if _find_shadowed_with_post_ptr_use(param_name, st.body, shadowed):
                    return True
                if loop_has_shadow:
                    shadowed = True
            elif isinstance(st, ast.If):
                if _find_shadowed_with_post_ptr_use(param_name, st.body, shadowed):
                    return True
                if _find_shadowed_with_post_ptr_use(param_name, st.orelse, shadowed):
                    return True
            elif isinstance(st, (ast.With, ast.AsyncWith)) and _find_shadowed_with_post_ptr_use(
                param_name, st.body, shadowed
            ):
                return True
        return False

    existing_names = _collect_all_names_in_fn(fn)
    renames: dict[str, str] = {}
    for arg in cand_params:
        pname = arg.arg
        if _find_shadowed_with_post_ptr_use(pname, fn.body, False):
            new_name = f"_{pname}_ptr"
            suffix = 0
            while new_name in existing_names:
                new_name = f"_{pname}_ptr_{suffix}"
                suffix += 1
            existing_names.add(new_name)
            renames[pname] = new_name
            arg.arg = new_name

    if not renames:
        return 0

    # Update `do_not_specialize=[...]` strings on @triton.jit if any renamed param appears there.
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Call) and _is_triton_jit_decorator(dec, triton_aliases):
            for kw in dec.keywords:
                if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                    for elt in kw.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value in renames:
                            elt.value = renames[elt.value]

    # Update keyword args in host launch sites `fn_name[grid](..., p=...)` if any renamed param is passed by keyword.
    for stmt in tree.body:
        if _is_triton_jit_func(stmt, triton_aliases):
            continue
        for sub in ast.walk(stmt):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Subscript)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == fn.name
            ):
                for kw in sub.keywords:
                    if kw.arg in renames:
                        kw.arg = renames[kw.arg]

    class _ReplaceAllLoads(ast.NodeTransformer):
        def __init__(self, old: str, new: str) -> None:
            self.old = old
            self.new = new

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id == self.old and isinstance(node.ctx, ast.Load):
                return ast.Name(id=self.new, ctx=ast.Load())
            return node

    class _ReplacePtrContextsOnly(ast.NodeTransformer):
        def __init__(self, old: str, new: str) -> None:
            self.old = old
            self.new = new

        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            if (
                node.attr == "element_ty"
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "dtype"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == self.old
            ):
                node.value.value = ast.Name(id=self.new, ctx=ast.Load())
                return node
            return self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> ast.AST:
            if _is_tl_ptr_call(node, tl_aliases):
                if node.args:
                    node.args[0] = _ReplaceAllLoads(self.old, self.new).visit(node.args[0])
                    node.args[1:] = [self.visit(a) for a in node.args[1:]]
                for kw in node.keywords:
                    if kw.arg == "pointer":
                        kw.value = _ReplaceAllLoads(self.old, self.new).visit(kw.value)
                    else:
                        kw.value = self.visit(kw.value)
                return node
            return self.generic_visit(node)

    def _rewrite_block_for_param(stmts: list[ast.stmt], old: str, new: str, shadowed: bool) -> bool:
        for st in stmts:
            if (
                not shadowed
                and isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == old
                and _is_pointer_arith_rhs(st.value, old, tl_aliases)
            ):
                st.targets[0].id = new
                st.value = _ReplaceAllLoads(old, new).visit(st.value)
                continue
            if (
                not shadowed
                and isinstance(st, ast.AugAssign)
                and isinstance(st.target, ast.Name)
                and st.target.id == old
                and isinstance(st.op, (ast.Add, ast.Sub))
            ):
                st.target.id = new
                st.value = _ReplaceAllLoads(old, new).visit(st.value)
                continue
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == old
                and not _is_pointer_arith_rhs(st.value, old, tl_aliases)
            ):
                if not shadowed:
                    st.value = _ReplaceAllLoads(old, new).visit(st.value)
                else:
                    st.value = _ReplacePtrContextsOnly(old, new).visit(st.value)
                shadowed = True
                continue
            if isinstance(st, ast.For):
                loop_has_shadow = any(
                    isinstance(bs, ast.Assign)
                    and len(bs.targets) == 1
                    and isinstance(bs.targets[0], ast.Name)
                    and bs.targets[0].id == old
                    and not _is_pointer_arith_rhs(bs.value, old, tl_aliases)
                    for bs in ast.walk(st)
                )
                if not shadowed:
                    st.iter = _ReplaceAllLoads(old, new).visit(st.iter)
                else:
                    st.iter = _ReplacePtrContextsOnly(old, new).visit(st.iter)
                _rewrite_block_for_param(st.body, old, new, shadowed or loop_has_shadow)
                if loop_has_shadow:
                    shadowed = True
            elif isinstance(st, ast.If):
                if not shadowed:
                    st.test = _ReplaceAllLoads(old, new).visit(st.test)
                else:
                    st.test = _ReplacePtrContextsOnly(old, new).visit(st.test)
                _rewrite_block_for_param(st.body, old, new, shadowed)
                _rewrite_block_for_param(st.orelse, old, new, shadowed)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                _rewrite_block_for_param(st.body, old, new, shadowed)
            else:
                if not shadowed:
                    _ReplaceAllLoads(old, new).visit(st)
                else:
                    _ReplacePtrContextsOnly(old, new).visit(st)
        return shadowed

    for old_name, new_name in renames.items():
        _rewrite_block_for_param(fn.body, old_name, new_name, False)

    return len(renames)


def _contains_any_none_subscript(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript):
            sl = sub.slice
            if isinstance(sl, ast.Constant) and sl.value is None:
                return True
            if isinstance(sl, ast.Tuple) and any(isinstance(e, ast.Constant) and e.value is None for e in sl.elts):
                return True
    return False


def _contains_col_broadcast_subscript(node: ast.AST) -> bool:
    """Return True if ``node`` explicitly contains ``[None, :]`` and does NOT contain ``[:, None]``."""
    has_col = False
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Tuple) and len(sub.slice.elts) == 2:
            e0, e1 = sub.slice.elts
            if isinstance(e0, ast.Constant) and e0.value is None and isinstance(e1, ast.Slice):
                has_col = True
            elif isinstance(e0, ast.Slice) and isinstance(e1, ast.Constant) and e1.value is None:
                return False
    return has_col


def _wrap_row_col_none(expr: ast.expr) -> ast.Subscript:
    return ast.Subscript(
        value=expr,
        slice=ast.Tuple(elts=[ast.Slice(), ast.Constant(value=None)], ctx=ast.Load()),
        ctx=ast.Load(),
    )


def _repair_2d_broadcast_missing_col_axis(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    tl_aliases: set[str],
) -> int:
    """Wrap 1D row operands in ``(:, None)`` when combined with an explicit ``[None, :]`` col broadcast."""
    fixes = 0

    def _visit_expr(expr: ast.expr, var_shapes: dict[str, tuple[ast.expr, ...]]) -> ast.expr:
        nonlocal fixes
        if isinstance(expr, ast.BinOp):
            expr.left = _visit_expr(expr.left, var_shapes)
            expr.right = _visit_expr(expr.right, var_shapes)
            if isinstance(expr.op, (ast.Add, ast.Sub, ast.BitAnd, ast.BitOr)):
                ls = _infer_expr_tensor_shape(expr.left, var_shapes, tl_aliases)
                rs = _infer_expr_tensor_shape(expr.right, var_shapes, tl_aliases)
                # Left is 1D row, right is explicit (1, BLOCK_D) col broadcast on a different axis
                if (
                    ls is not None
                    and len(ls) == 1
                    and not _contains_any_none_subscript(expr.left)
                    and rs is not None
                    and len(rs) == 2
                    and isinstance(rs[0], ast.Constant)
                    and rs[0].value == 1
                    and _contains_col_broadcast_subscript(expr.right)
                    and ast.unparse(ls[0]) != ast.unparse(rs[1])
                ):
                    # Preserve flat `ptr + (row_expr)[:, None] + col[None, :]` when left is `scalar_ptr + row_1d`.
                    if (
                        isinstance(expr.op, ast.Add)
                        and isinstance(expr.left, ast.BinOp)
                        and isinstance(expr.left.op, ast.Add)
                        and _infer_expr_tensor_shape(expr.left.left, var_shapes, tl_aliases) is None
                        and _infer_expr_tensor_shape(expr.left.right, var_shapes, tl_aliases) is not None
                    ):
                        expr.left.right = _wrap_row_col_none(expr.left.right)
                    else:
                        expr.left = _wrap_row_col_none(expr.left)
                    fixes += 1
                # Symmetric: left is explicit (1, BLOCK_D), right is 1D row on a different axis
                elif (
                    rs is not None
                    and len(rs) == 1
                    and not _contains_any_none_subscript(expr.right)
                    and ls is not None
                    and len(ls) == 2
                    and isinstance(ls[0], ast.Constant)
                    and ls[0].value == 1
                    and _contains_col_broadcast_subscript(expr.left)
                    and ast.unparse(rs[0]) != ast.unparse(ls[1])
                ):
                    expr.right = _wrap_row_col_none(expr.right)
                    fixes += 1
            return expr
        if isinstance(expr, ast.UnaryOp):
            expr.operand = _visit_expr(expr.operand, var_shapes)
            return expr
        if isinstance(expr, ast.Call):
            expr.func = _visit_expr(expr.func, var_shapes)
            expr.args = [_visit_expr(a, var_shapes) for a in expr.args]
            for kw in expr.keywords:
                kw.value = _visit_expr(kw.value, var_shapes)
            return expr
        if isinstance(expr, ast.Attribute):
            expr.value = _visit_expr(expr.value, var_shapes)
            return expr
        if isinstance(expr, ast.Subscript):
            expr.value = _visit_expr(expr.value, var_shapes)
            return expr
        if isinstance(expr, ast.Compare):
            expr.left = _visit_expr(expr.left, var_shapes)
            expr.comparators = [_visit_expr(c, var_shapes) for c in expr.comparators]
            return expr
        if isinstance(expr, ast.BoolOp):
            expr.values = [_visit_expr(v, var_shapes) for v in expr.values]
            return expr
        return expr

    def _walk_stmts(stmts: list[ast.stmt], var_shapes: dict[str, tuple[ast.expr, ...]]) -> None:
        for st in stmts:
            if isinstance(st, ast.Assign):
                st.value = _visit_expr(st.value, var_shapes)
                if len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    vname = st.targets[0].id
                    shp = _infer_expr_tensor_shape(st.value, var_shapes, tl_aliases)
                    if shp is not None:
                        var_shapes[vname] = shp
                    else:
                        var_shapes.pop(vname, None)
            elif isinstance(st, (ast.AugAssign, ast.Expr)) or (isinstance(st, ast.Return) and st.value is not None):
                st.value = _visit_expr(st.value, var_shapes)
            elif isinstance(st, ast.For):
                _walk_stmts(st.body, dict(var_shapes))
                _walk_stmts(st.orelse, dict(var_shapes))
            elif isinstance(st, ast.If):
                st.test = _visit_expr(st.test, var_shapes)
                _walk_stmts(st.body, dict(var_shapes))
                _walk_stmts(st.orelse, dict(var_shapes))
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                _walk_stmts(st.body, dict(var_shapes))

    _walk_stmts(fn.body, {})
    return fixes


def _collect_autotune_or_heuristics_keys_for_fn(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    triton_aliases: set[str],
    tl_aliases: set[str],
) -> tuple[set[str], bool]:
    """Return ``(injected_keys, has_opaque_injector)`` from ``@triton.autotune`` / ``@triton.heuristics``."""
    keys: set[str] = set()
    opaque = False
    for dec in fn.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        parts = _decorator_chain(dec)
        is_auto = _is_triton_autotune_decorator(dec, triton_aliases)
        is_heur = (len(parts) == 2 and parts[0] in triton_aliases and parts[1] == "heuristics") or parts == [
            "heuristics"
        ]
        if is_auto:
            cfg_list = (
                dec.args[0] if dec.args else next((kw.value for kw in dec.keywords if kw.arg == "configs"), None)
            )
            if isinstance(cfg_list, (ast.List, ast.Tuple)):
                for elt in cfg_list.elts:
                    if not isinstance(elt, ast.Call):
                        continue
                    d_node = elt.args[0] if (elt.args and isinstance(elt.args[0], ast.Dict)) else None
                    if d_node is None:
                        d_node = next(
                            (kw.value for kw in elt.keywords if kw.arg == "kwargs" and isinstance(kw.value, ast.Dict)),
                            None,
                        )
                    if d_node is not None:
                        for k in d_node.keys:
                            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                keys.add(k.value)
            else:
                opaque = True
        elif is_heur:
            h_arg = dec.args[0] if dec.args else next((kw.value for kw in dec.keywords if kw.arg == "values"), None)
            if isinstance(h_arg, ast.Dict):
                for k in h_arg.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        keys.add(k.value)
            else:
                opaque = True
    return keys, opaque


def _prune_unused_ptr_params(
    tree: ast.Module,
    triton_aliases: set[str],
    tl_aliases: set[str],
) -> list[str]:
    """Drop a single unused ``*_ptr`` param from ``@triton.jit`` when every launch passes ``len(pos) - 1`` args."""
    repairs: list[str] = []
    jit_fns: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in tree.body:
        if _is_triton_jit_func(node, triton_aliases):
            assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            jit_fns[node.name] = node
    if not jit_fns:
        return repairs

    launches_by_name: dict[str, list[ast.Call]] = {name: [] for name in jit_fns}
    for stmt in tree.body:
        if _is_triton_jit_func(stmt, triton_aliases):
            continue
        for sub in ast.walk(stmt):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Subscript)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id in launches_by_name
            ):
                launches_by_name[sub.func.value.id].append(sub)

    for fn_name, fn in jit_fns.items():
        calls = launches_by_name.get(fn_name) or []
        if not calls or fn.args.vararg is not None or fn.args.kwarg is not None:
            continue
        if any(
            any(isinstance(a, ast.Starred) for a in c.args) or any(kw.arg is None for kw in c.keywords) for c in calls
        ):
            continue

        injected_keys, has_opaque = _collect_autotune_or_heuristics_keys_for_fn(fn, triton_aliases, tl_aliases)
        if has_opaque:
            continue

        all_pos = list(fn.args.posonlyargs) + list(fn.args.args)
        n_req = max(0, len(all_pos) - len(fn.args.defaults))
        req_pos = all_pos[:n_req]

        # Verify EVERY launch site is short by exactly 1 positional argument!
        all_short_by_one = True
        all_call_kw_names: set[str] = set()
        for c in calls:
            kw_names = {kw.arg for kw in c.keywords if kw.arg is not None} | injected_keys
            all_call_kw_names.update(kw_names)
            eff_req_pos = [a for a in req_pos if a.arg not in kw_names]
            if len(c.args) != len(eff_req_pos) - 1:
                all_short_by_one = False
                break
        if not all_short_by_one:
            continue

        body_names: set[str] = set()
        for st in fn.body:
            for sub in ast.walk(st):
                if isinstance(sub, ast.Name):
                    body_names.add(sub.id)

        unused_ptr_args = [
            a for a in req_pos if a.arg.endswith("_ptr") and a.arg not in body_names and a.arg not in all_call_kw_names
        ]
        if len(unused_ptr_args) != 1:
            continue

        drop_arg = unused_ptr_args[0]
        if drop_arg in fn.args.args:
            fn.args.args.remove(drop_arg)
        elif drop_arg in fn.args.posonlyargs:
            fn.args.posonlyargs.remove(drop_arg)
        else:
            continue

        # Also clean `do_not_specialize` if the dropped param was listed there.
        for dec in fn.decorator_list:
            if isinstance(dec, ast.Call) and _is_triton_jit_decorator(dec, triton_aliases):
                for kw in dec.keywords:
                    if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                        kw.value.elts = [
                            e for e in kw.value.elts if not (isinstance(e, ast.Constant) and e.value == drop_arg.arg)
                        ]

        repairs.append(f"prune_unused_ptr_param({fn_name}:{drop_arg.arg})")

    return repairs


def _is_neg_inf_or_large_neg(node: ast.AST | None) -> bool:
    """Return True for ``-float('inf')``, ``float('-inf')``, or numeric constants ``<= -1e9``."""
    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) <= -1e9
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = node.operand
        if (
            isinstance(inner, ast.Constant)
            and isinstance(inner.value, (int, float))
            and not isinstance(inner.value, bool)
        ):
            return float(inner.value) >= 1e9
        if (
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Name)
            and inner.func.id == "float"
            and len(inner.args) == 1
            and isinstance(inner.args[0], ast.Constant)
            and isinstance(inner.args[0].value, str)
            and inner.args[0].value.strip().lower() in ("inf", "+inf", "infinity", "+infinity")
        ):
            return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "float"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and node.args[0].value.strip().lower() in ("-inf", "-infinity")
    )


def _expr_references_name(node: ast.AST | None, name: str) -> bool:
    if node is None:
        return False
    return any(isinstance(sub, ast.Name) and sub.id == name for sub in ast.walk(node))


def _expr_preserves_neginf_mask(node: ast.AST, neginf_vars: set[str], mask_var: str, tl_aliases: set[str]) -> bool:
    """Return True if ``node`` is already ``-inf``-masked for OOB lanes under ``mask_var``."""
    if isinstance(node, ast.Name):
        return node.id in neginf_vars
    if isinstance(node, ast.Call):
        parts = _attr_chain(node.func)
        # `tl.where(mask, ..., -inf)`
        if (
            len(parts) == 2
            and parts[0] in tl_aliases
            and parts[1] == "where"
            and len(node.args) >= 3
            and _expr_references_name(node.args[0], mask_var)
            and _is_neg_inf_or_large_neg(node.args[2])
        ):
            return True
        # `tl.load(..., mask=mask, other=-inf)`
        if len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "load":
            mask_arg = next((kw.value for kw in node.keywords if kw.arg == "mask"), None)
            other_arg = next((kw.value for kw in node.keywords if kw.arg == "other"), None)
            if mask_arg is None and len(node.args) >= 2:
                mask_arg = node.args[1]
            if other_arg is None and len(node.args) >= 3:
                other_arg = node.args[2]
            if _expr_references_name(mask_arg, mask_var) and _is_neg_inf_or_large_neg(other_arg):
                return True
        # `.to(...)` preserves `-inf`
        if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            return _expr_preserves_neginf_mask(node.func.value, neginf_vars, mask_var, tl_aliases)
        return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        return _expr_preserves_neginf_mask(node.left, neginf_vars, mask_var, tl_aliases) or (
            isinstance(node.op, (ast.Add, ast.Mult))
            and _expr_preserves_neginf_mask(node.right, neginf_vars, mask_var, tl_aliases)
        )
    return False


def _repair_loop_unmasked_sum_exp(
    stmts: list[ast.stmt],
    tl_aliases: set[str],
    primary_tl: str,
) -> int:
    """Inside ``@triton.jit`` loops defining ``mask = ... < ...``, guard unmasked ``tl.sum(tl.exp(expr), ...)``."""
    fixes = 0

    for st in stmts:
        if isinstance(st, ast.If):
            fixes += _repair_loop_unmasked_sum_exp(st.body, tl_aliases, primary_tl)
            fixes += _repair_loop_unmasked_sum_exp(st.orelse, tl_aliases, primary_tl)
            continue
        if isinstance(st, (ast.With, ast.AsyncWith)):
            fixes += _repair_loop_unmasked_sum_exp(st.body, tl_aliases, primary_tl)
            continue
        if not isinstance(st, ast.For):
            continue

        # Recurse into nested loops/ifs first
        fixes += _repair_loop_unmasked_sum_exp(st.body, tl_aliases, primary_tl)

        mask_var: str | None = None
        neginf_masked: set[str] = set()

        class _SumExpMasker(ast.NodeTransformer):
            def __init__(self, mvar: str, masked_set: set[str]) -> None:
                self.mvar = mvar
                self.masked_set = masked_set

            def visit_Call(self, call: ast.Call) -> ast.AST:
                nonlocal fixes
                self.generic_visit(call)
                parts = _attr_chain(call.func)
                if not (len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "sum"):
                    return call
                if not call.args:
                    return call
                arg0 = call.args[0]
                if not isinstance(arg0, ast.Call):
                    return call
                exp_parts = _attr_chain(arg0.func)
                if not (
                    len(exp_parts) == 2
                    and exp_parts[0] in tl_aliases
                    and exp_parts[1] == "exp"
                    and len(arg0.args) == 1
                    and not arg0.keywords
                ):
                    return call
                inner_expr = arg0.args[0]
                if _expr_preserves_neginf_mask(inner_expr, self.masked_set, self.mvar, tl_aliases):
                    return call
                call.args[0] = ast.Call(
                    func=_build_attr(primary_tl, "where"),
                    args=[
                        ast.Name(id=self.mvar, ctx=ast.Load()),
                        arg0,
                        ast.Constant(value=0.0),
                    ],
                    keywords=[],
                )
                fixes += 1
                return call

        for body_st in st.body:
            if (
                isinstance(body_st, ast.Assign)
                and len(body_st.targets) == 1
                and isinstance(body_st.targets[0], ast.Name)
            ):
                tname = body_st.targets[0].id
                val = body_st.value
                # Detect `mask = offs < N` (or similar `<` comparison)
                if isinstance(val, ast.Compare) and any(isinstance(op, (ast.Lt, ast.LtE)) for op in val.ops):
                    if mask_var is None or tname == "mask" or "mask" in tname.lower():
                        mask_var = tname
                    neginf_masked.discard(tname)
                    continue
                if mask_var is not None:
                    if _expr_preserves_neginf_mask(val, neginf_masked, mask_var, tl_aliases):
                        neginf_masked.add(tname)
                    else:
                        neginf_masked.discard(tname)
                    body_st.value = _SumExpMasker(mask_var, neginf_masked).visit(val)
            elif mask_var is not None:
                _SumExpMasker(mask_var, neginf_masked).visit(body_st)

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
      1. ``tl.Config(...)`` -> ``triton.Config(...)``, hoist meta-dict config keys, and strip invalid
         ``prune_configs_by=...`` kwargs from ``triton.Config(...)`` calls (belongs on ``@triton.autotune(...)``)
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
    config_aliases = _collect_triton_config_aliases(tree)
    repairs: list[str] = []

    # Rule 1: `tl.Config(...)` -> `triton.Config(...)`, hoist `num_warps`/`num_stages`/`num_ctas`/`maxnreg`
    # out of the Config meta-dict into top-level kwargs, and strip invalid `prune_configs_by=...` kwargs
    # passed directly to `triton.Config(...)` (belongs on `@triton.autotune(...)`, not `triton.Config(...)`).
    tl_config_fixes = 0
    config_hoist_fixes = 0
    config_invalid_kw_fixes = 0
    removed_config_kw_nodes: list[ast.keyword] = []

    class _TlConfigTransformer(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            nonlocal tl_config_fixes, config_hoist_fixes, config_invalid_kw_fixes
            self.generic_visit(node)
            parts = _attr_chain(node.func)
            is_cfg = (len(parts) >= 2 and parts[0] in (triton_aliases | tl_aliases) and parts[-1] == "Config") or (
                len(parts) == 1 and parts[0] in config_aliases
            )
            if not is_cfg:
                return node
            if len(parts) == 2 and parts[0] in tl_aliases and parts[0] not in triton_aliases and parts[1] == "Config":
                node.func = _build_attr(primary_triton, "Config")
                tl_config_fixes += 1

            if node.keywords:
                kept_kws: list[ast.keyword] = []
                for kw in node.keywords:
                    if kw.arg in _CONFIG_INVALID_KWARGS:
                        removed_config_kw_nodes.append(kw)
                        config_invalid_kw_fixes += 1
                        continue
                    kept_kws.append(kw)
                if len(kept_kws) != len(node.keywords):
                    node.keywords = kept_kws

            d_node = node.args[0] if (node.args and isinstance(node.args[0], ast.Dict)) else None
            if d_node is None:
                d_node = next(
                    (kw.value for kw in node.keywords if kw.arg == "kwargs" and isinstance(kw.value, ast.Dict)),
                    None,
                )
            if d_node is not None:
                existing_kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                new_keys: list[ast.expr | None] = []
                new_vals: list[ast.expr] = []
                hoisted_any = False
                for k, v in zip(d_node.keys, d_node.values, strict=False):
                    if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value in _CONFIG_HOIST_KEYS:
                        if k.value not in existing_kw_names:
                            node.keywords.append(ast.keyword(arg=k.value, value=v))
                            existing_kw_names.add(k.value)
                        hoisted_any = True
                        config_hoist_fixes += 1
                        continue
                    new_keys.append(k)
                    new_vals.append(v)
                if hoisted_any:
                    d_node.keys = new_keys
                    d_node.values = new_vals
            return node

    if "Config" in code or any(alias in code for alias in config_aliases):
        tree = _TlConfigTransformer().visit(tree)
    if tl_config_fixes:
        repairs.append(f"tl_config_to_triton_config({tl_config_fixes})")
    if config_hoist_fixes:
        repairs.append(f"hoist_triton_config_kwargs({config_hoist_fixes})")
    if config_invalid_kw_fixes:
        repairs.append(f"strip_triton_config_prune_configs_by({config_invalid_kw_fixes})")

    # Rules 2..10: strictly inside `@triton.jit` functions
    float_fixes = 0
    static_range_fixes = 0
    log1p_fixes = 0
    arange_pow2_fixes = 0
    ptr_shadow_fixes = 0
    broadcast_2d_fixes = 0
    ssa_s2t_fixes = 0
    ssa_t2s_fixes = 0
    oob_sum_exp_fixes = 0

    class _JitBodyTransformer(ast.NodeTransformer):
        def __init__(
            self,
            constexpr_params: set[str],
            all_param_names: set[str],
            lt_compared_names: set[str],
        ) -> None:
            self._constexpr_params = constexpr_params
            self._all_param_names = all_param_names
            self._lt_compared_names = lt_compared_names

        def _resolve_non_pow2_arange_arg(self, arg: ast.expr) -> ast.expr | None:
            # Handle `tl.arange(0, D // 2)` when `BLOCK_D` is a constexpr param.
            if (
                isinstance(arg, ast.BinOp)
                and isinstance(arg.op, ast.FloorDiv)
                and isinstance(arg.left, ast.Name)
                and isinstance(arg.right, ast.Constant)
                and arg.right.value == 2
                and arg.left.id in self._all_param_names
                and not arg.left.id.upper().startswith(_BLOCK_PREFIXES)
            ):
                xname = arg.left.id
                if f"BLOCK_{xname}" in self._constexpr_params:
                    return ast.BinOp(
                        left=ast.Name(id=f"BLOCK_{xname}", ctx=ast.Load()),
                        op=ast.FloorDiv(),
                        right=ast.Constant(value=2),
                    )
                if "BLOCK_D" in self._constexpr_params and xname.upper() in _DIM_PARAM_NAMES:
                    return ast.BinOp(
                        left=ast.Name(id="BLOCK_D", ctx=ast.Load()),
                        op=ast.FloorDiv(),
                        right=ast.Constant(value=2),
                    )
                return None

            if not isinstance(arg, ast.Name):
                return None
            xname = arg.id
            xup = xname.upper()
            if xname not in self._all_param_names or xup.startswith(_BLOCK_PREFIXES):
                return None

            if xup in _HALF_PARAM_NAMES:
                if f"BLOCK_{xname}" in self._constexpr_params:
                    return ast.Name(id=f"BLOCK_{xname}", ctx=ast.Load())
                if "BLOCK_HALF" in self._constexpr_params:
                    return ast.Name(id="BLOCK_HALF", ctx=ast.Load())
                if "BLOCK_D" in self._constexpr_params:
                    return ast.BinOp(
                        left=ast.Name(id="BLOCK_D", ctx=ast.Load()),
                        op=ast.FloorDiv(),
                        right=ast.Constant(value=2),
                    )
                if "BLOCK" in self._constexpr_params:
                    return ast.BinOp(
                        left=ast.Name(id="BLOCK", ctx=ast.Load()),
                        op=ast.FloorDiv(),
                        right=ast.Constant(value=2),
                    )
                if "BLOCK_SIZE" in self._constexpr_params:
                    return ast.BinOp(
                        left=ast.Name(id="BLOCK_SIZE", ctx=ast.Load()),
                        op=ast.FloorDiv(),
                        right=ast.Constant(value=2),
                    )
                return None

            if xup in _DIM_PARAM_NAMES and xname in self._lt_compared_names:
                if f"BLOCK_{xname}" in self._constexpr_params:
                    return ast.Name(id=f"BLOCK_{xname}", ctx=ast.Load())
                if "BLOCK_D" in self._constexpr_params:
                    return ast.Name(id="BLOCK_D", ctx=ast.Load())
            return None

        def visit_Call(self, call: ast.Call) -> ast.AST:
            nonlocal float_fixes, static_range_fixes, log1p_fixes, arange_pow2_fixes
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

            # Rule 5 (v2): `tl.arange(0, HALF)` / non-pow2 dim param -> `BLOCK_HALF` or `BLOCK_D // 2`
            if (
                len(parts) == 2
                and parts[0] in tl_aliases
                and parts[1] == "arange"
                and len(call.args) == 2
                and not call.keywords
                and isinstance(call.args[0], ast.Constant)
                and call.args[0].value == 0
            ):
                repl_stop = self._resolve_non_pow2_arange_arg(call.args[1])
                if repl_stop is not None:
                    call.args[1] = repl_stop
                    arange_pow2_fixes += 1
                    return call

            return call

    has_none_kw = "None" in code
    has_loop_exp = ("exp" in code) and ("for " in code)
    for node in tree.body:
        if not _is_triton_jit_func(node, triton_aliases):
            continue
        assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        constexpr_params = _collect_constexpr_params(node, tl_aliases)
        all_param_names = {
            a.arg for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
        }
        lt_compared_names: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Compare) and any(isinstance(op, (ast.Lt, ast.LtE)) for op in sub.ops):
                for cmp_rhs in sub.comparators:
                    if isinstance(cmp_rhs, ast.Name):
                        lt_compared_names.add(cmp_rhs.id)
        _JitBodyTransformer(constexpr_params, all_param_names, lt_compared_names).visit(node)
        ptr_shadow_fixes += _repair_pointer_param_shadowing(node, tree, triton_aliases, tl_aliases)
        if has_none_kw:
            broadcast_2d_fixes += _repair_2d_broadcast_missing_col_axis(node, tl_aliases)
        s2t, t2s = _repair_ssa_loop_in_block(node.body, tl_aliases, primary_tl)
        ssa_s2t_fixes += s2t
        ssa_t2s_fixes += t2s
        if has_loop_exp:
            oob_sum_exp_fixes += _repair_loop_unmasked_sum_exp(node.body, tl_aliases, primary_tl)

    if float_fixes:
        repairs.append(f"jit_float_to_f32({float_fixes})")
    if static_range_fixes:
        repairs.append(f"static_range_to_range({static_range_fixes})")
    if log1p_fixes:
        repairs.append(f"tl_log1p_to_log({log1p_fixes})")
    if arange_pow2_fixes:
        repairs.append(f"arange_non_pow2_to_block({arange_pow2_fixes})")
    if ptr_shadow_fixes:
        repairs.append(f"ptr_param_shadow_rename({ptr_shadow_fixes})")
    if broadcast_2d_fixes:
        repairs.append(f"broadcast_2d_row_expand({broadcast_2d_fixes})")
    if ssa_s2t_fixes:
        repairs.append(f"ssa_loop_scalar_to_tensor({ssa_s2t_fixes})")
    if ssa_t2s_fixes:
        repairs.append(f"ssa_loop_tensor_to_scalar({ssa_t2s_fixes})")
    if oob_sum_exp_fixes:
        repairs.append(f"loop_oob_sum_exp_mask({oob_sum_exp_fixes})")

    # Rule 11 (v2): Unused pointer param auto-prune when every launch passes `len(pos) - 1` args
    repairs.extend(_prune_unused_ptr_params(tree, triton_aliases, tl_aliases))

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
    if (
        len(repairs) == 1
        and repairs[0].startswith("strip_triton_config_prune_configs_by(")
        and removed_config_kw_nodes
    ):
        surgical = _strip_kwarg_nodes_preserving_format(code, removed_config_kw_nodes, tree)
        if surgical is not None:
            return surgical, repairs

    repaired = ast.unparse(tree)
    try:
        ast.parse(repaired)
    except SyntaxError:
        return code, []
    return repaired, repairs
