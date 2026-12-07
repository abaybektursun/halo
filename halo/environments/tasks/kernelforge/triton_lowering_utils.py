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

"""Zero-dependency static Triton 3.x pre-gate auto-repair, AST function patching, and NaN OOB probe utilities."""

from __future__ import annotations

import ast
import copy
import math
import re
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

__all__ = [
    "NaNPlantedProbeSpec",
    "TensorProbeSpec",
    "apply_function_patch",
    "build_nan_planted_probe_spec",
    "check_nan_planted_output",
    "lint_and_repair_triton3",
    "plant_nan_padding",
]

_CONFIG_HOIST_KEYS = frozenset({"num_warps", "num_stages", "num_ctas", "maxnreg"})
_BM_KEYS = frozenset({"BLOCK_M", "BM"})
_WGMMA_ARCHS = frozenset({"SM90", "SM100"})

_EDIT_FUNC_BLOCK_RE = re.compile(
    r"<<<\s*EDIT_FUNC\s*:\s*([A-Za-z_][A-Za-z0-9_.]*)\s*>>>(.*?)<<<\s*END_EDIT\s*>>>",
    re.DOTALL,
)
_FENCE_START_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n")
_FENCE_END_RE = re.compile(r"\n\s*```\s*$")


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


def _decorator_chain(dec: ast.AST) -> list[str]:
    return _attr_chain(dec.func if isinstance(dec, ast.Call) else dec)


def _is_triton_jit_dec(dec: ast.AST, triton_aliases: set[str]) -> bool:
    parts = _decorator_chain(dec)
    return (
        (len(parts) == 2 and parts[0] in triton_aliases and parts[1] == "jit")
        or parts == ["jit"]
    )


def _is_triton_autotune_dec(dec: ast.AST, triton_aliases: set[str]) -> bool:
    parts = _decorator_chain(dec)
    return (
        (len(parts) == 2 and parts[0] in triton_aliases and parts[1] == "autotune")
        or parts == ["autotune"]
    )


def _is_triton_config_call(call: ast.Call, triton_aliases: set[str], tl_aliases: set[str]) -> bool:
    parts = _attr_chain(call.func)
    return (
        (len(parts) == 2 and parts[0] in (triton_aliases | tl_aliases) and parts[1] == "Config")
        or parts == ["Config"]
    )


def _get_config_dict_arg(call: ast.Call) -> ast.Dict | None:
    if call.args and isinstance(call.args[0], ast.Dict):
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "kwargs" and isinstance(kw.value, ast.Dict):
            return kw.value
    return None


def _extract_config_list_expr(dec: ast.Call) -> ast.expr | None:
    if dec.args:
        return dec.args[0]
    for kw in dec.keywords:
        if kw.arg == "configs":
            return kw.value
    return None


def _extract_int_const(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return int(node.value)
    return None


def _extract_bm_from_config(cfg_node: ast.AST, triton_aliases: set[str], tl_aliases: set[str]) -> int | None:
    if not isinstance(cfg_node, ast.Call) or not _is_triton_config_call(cfg_node, triton_aliases, tl_aliases):
        return None
    d = _get_config_dict_arg(cfg_node)
    if d is None:
        return None
    for k, v in zip(d.keys, d.values, strict=False):
        if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value in _BM_KEYS:
            return _extract_int_const(v)
    return None


def _extract_keys_from_config_list(
    cfg_list: ast.List | ast.Tuple,
    triton_aliases: set[str],
    tl_aliases: set[str],
) -> set[str]:
    keys: set[str] = set()
    for elt in cfg_list.elts:
        if not isinstance(elt, ast.Call) or not _is_triton_config_call(elt, triton_aliases, tl_aliases):
            continue
        d = _get_config_dict_arg(elt)
        if d is not None:
            for k in d.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    keys.add(k.value)
        for kw in elt.keywords:
            if kw.arg in _CONFIG_HOIST_KEYS:
                keys.add(kw.arg)
    return keys


def _jit_uses_tl_dot(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, tl_aliases: set[str]) -> bool:
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Call):
            parts = _attr_chain(sub.func)
            if (len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "dot") or parts in (
                ["triton", "language", "dot"],
                ["dot"],
            ):
                return True
    return False


def _is_none_const(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


class _Triton3PreGateTransformer(ast.NodeTransformer):
    """AST-safe deterministic pre-gate transformer for common Triton 3.x lowering errors."""

    def __init__(
        self,
        *,
        triton_aliases: set[str],
        tl_aliases: set[str],
        tl_math_aliases: set[str],
        primary_tl: str,
        primary_triton: str,
        autotuned_keys_by_kernel: Mapping[str, set[str]],
        repairs: list[str],
    ) -> None:
        self.triton_aliases = triton_aliases
        self.tl_aliases = tl_aliases
        self.tl_math_aliases = tl_math_aliases
        self.primary_tl = primary_tl
        self.primary_triton = primary_triton
        self.autotuned_keys_by_kernel = autotuned_keys_by_kernel
        self.repairs = repairs
        self._in_jit_depth = 0

    def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        is_jit = any(_is_triton_jit_dec(d, self.triton_aliases) for d in node.decorator_list)
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        node.args = self.visit(node.args)
        if node.returns is not None:
            node.returns = self.visit(node.returns)
        if is_jit:
            self._in_jit_depth += 1
        try:
            node.body = [self.visit(stmt) for stmt in node.body]
        finally:
            if is_jit:
                self._in_jit_depth -= 1
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._visit_fn(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._visit_fn(node)

    def _rewrite_triton_config(self, node: ast.Call) -> ast.Call:
        parts = _attr_chain(node.func)
        if len(parts) == 2 and parts[0] in self.tl_aliases and parts[0] not in self.triton_aliases and parts[1] == "Config":
            node.func = _build_attr(self.primary_triton, "Config")
            self.repairs.append("rewrite_tl_config_to_triton_config")
        d = _get_config_dict_arg(node)
        if d is None:
            return node
        existing_kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
        new_keys: list[ast.expr | None] = []
        new_vals: list[ast.expr] = []
        hoisted: list[str] = []
        for k, v in zip(d.keys, d.values, strict=False):
            if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value in _CONFIG_HOIST_KEYS:
                if k.value not in existing_kw_names:
                    node.keywords.append(ast.keyword(arg=k.value, value=v))
                    existing_kw_names.add(k.value)
                    hoisted.append(k.value)
                else:
                    hoisted.append(f"dedup:{k.value}")
                continue
            new_keys.append(k)
            new_vals.append(v)
        if hoisted:
            d.keys = new_keys
            d.values = new_vals
            self.repairs.append(f"hoist_config_kwargs:{','.join(hoisted)}")
        return node

    def _rewrite_jit_call(self, node: ast.Call) -> ast.AST:
        parts = _attr_chain(node.func)
        if not parts:
            return node

        # Determine whether the call targets tl.math or top-level tl.
        is_tl_math = (
            (len(parts) == 3 and parts[0] in self.tl_aliases and parts[1] == "math")
            or (len(parts) == 2 and parts[0] in self.tl_math_aliases)
            or (len(parts) == 4 and parts[:3] == ["triton", "language", "math"])
        )
        is_tl_root = (
            (len(parts) == 2 and parts[0] in self.tl_aliases)
            or (len(parts) == 3 and parts[:2] == ["triton", "language"])
        )
        op_name = parts[-1]
        tl_root = parts[0] if (parts[0] in self.tl_aliases) else self.primary_tl

        if is_tl_math and op_name in ("expm1", "log1p"):
            node.func = _build_attr(tl_root, "extra", "cuda", "libdevice", op_name)
            self.repairs.append(f"rewrite_tl_math_{op_name}_to_libdevice")
            return node

        if is_tl_math and op_name in ("exp2", "rsqrt"):
            node.func = _build_attr(tl_root, op_name)
            self.repairs.append(f"rewrite_tl_math_{op_name}_to_tl_{op_name}")
            return node

        if (is_tl_root or is_tl_math) and op_name == "logaddexp":
            a_expr: ast.expr | None = None
            b_expr: ast.expr | None = None
            if len(node.args) >= 2 and not node.keywords:
                a_expr, b_expr = node.args[0], node.args[1]
            elif len(node.args) == 1 and len(node.keywords) == 1:
                a_expr, b_expr = node.args[0], node.keywords[0].value
            elif len(node.args) == 0 and len(node.keywords) == 2:
                kw_map = {kw.arg: kw.value for kw in node.keywords}
                if "x" in kw_map and "y" in kw_map:
                    a_expr, b_expr = kw_map["x"], kw_map["y"]
                elif "a" in kw_map and "b" in kw_map:
                    a_expr, b_expr = kw_map["a"], kw_map["b"]
            if a_expr is not None and b_expr is not None:
                # Numerically stable: tl.maximum(a, b) + tl.extra.cuda.libdevice.log1p(tl.exp(-tl.abs(a - b)))
                max_call = ast.Call(
                    func=_build_attr(tl_root, "maximum"),
                    args=[copy.deepcopy(a_expr), copy.deepcopy(b_expr)],
                    keywords=[],
                )
                diff = ast.BinOp(left=copy.deepcopy(a_expr), op=ast.Sub(), right=copy.deepcopy(b_expr))
                abs_call = ast.Call(func=_build_attr(tl_root, "abs"), args=[diff], keywords=[])
                neg_abs = ast.UnaryOp(op=ast.USub(), operand=abs_call)
                exp_call = ast.Call(func=_build_attr(tl_root, "exp"), args=[neg_abs], keywords=[])
                log1p_call = ast.Call(
                    func=_build_attr(tl_root, "extra", "cuda", "libdevice", "log1p"),
                    args=[exp_call],
                    keywords=[],
                )
                self.repairs.append("rewrite_tl_logaddexp_to_stable_log1p")
                return ast.BinOp(left=max_call, op=ast.Add(), right=log1p_call)

        if is_tl_root and op_name == "clamp":
            has_star = any(isinstance(a, ast.Starred) for a in node.args) or any(
                kw.arg is None for kw in node.keywords
            )
            if not has_star:
                x_arg: ast.expr | None = None
                min_arg: ast.expr | None = None
                max_arg: ast.expr | None = None
                kw_map = {kw.arg: kw.value for kw in node.keywords}
                if len(node.args) >= 1:
                    x_arg = node.args[0]
                elif "x" in kw_map:
                    x_arg = kw_map["x"]
                elif "input" in kw_map:
                    x_arg = kw_map["input"]
                if len(node.args) >= 2:
                    min_arg = node.args[1]
                elif "min" in kw_map:
                    min_arg = kw_map["min"]
                if len(node.args) >= 3:
                    max_arg = node.args[2]
                elif "max" in kw_map:
                    max_arg = kw_map["max"]

                if x_arg is not None:
                    has_min = min_arg is not None and not _is_none_const(min_arg)
                    has_max = max_arg is not None and not _is_none_const(max_arg)
                    if has_min and not has_max:
                        self.repairs.append("rewrite_2arg_tl_clamp_min_to_maximum")
                        return ast.Call(
                            func=_build_attr(tl_root, "maximum"),
                            args=[x_arg, min_arg],  # type: ignore[list-item]
                            keywords=[],
                        )
                    if has_max and not has_min:
                        self.repairs.append("rewrite_2arg_tl_clamp_max_to_minimum")
                        return ast.Call(
                            func=_build_attr(tl_root, "minimum"),
                            args=[x_arg, max_arg],  # type: ignore[list-item]
                            keywords=[],
                        )
        return node

    def _strip_autotune_launch_kwargs(self, node: ast.Call) -> ast.Call:
        if not isinstance(node.func, ast.Subscript):
            return node
        target_parts = _attr_chain(node.func.value)
        if not target_parts:
            return node
        kname = target_parts[-1]
        banned_keys = self.autotuned_keys_by_kernel.get(kname)
        if not banned_keys:
            return node
        kept: list[ast.keyword] = []
        removed: list[str] = []
        for kw in node.keywords:
            if kw.arg is not None and kw.arg in banned_keys:
                removed.append(kw.arg)
            else:
                kept.append(kw)
        if removed:
            node.keywords = kept
            self.repairs.append(f"strip_autotune_launch_kwargs:{kname}:{','.join(removed)}")
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if _is_triton_config_call(node, self.triton_aliases, self.tl_aliases):
            node = self._rewrite_triton_config(node)
        if self._in_jit_depth > 0:
            return self._rewrite_jit_call(node)
        return self._strip_autotune_launch_kwargs(node)


def lint_and_repair_triton3(
    code: str,
    target_arch: str = "SM100",
    *,
    prune_small_dot_bm: bool = True,
) -> tuple[str, list[str]]:
    """Deterministic, AST-safe static pre-gate auto-repair for Triton 3.x candidate kernels.

    Repairs applied (when present):
      1. ``tl.math.expm1`` / ``tl.math.log1p`` -> ``tl.extra.cuda.libdevice.{expm1,log1p}``
      2. ``tl.math.exp2`` / ``tl.math.rsqrt`` -> ``tl.exp2`` / ``tl.rsqrt``
      3. ``tl.logaddexp(a, b)`` -> ``tl.maximum(a, b) + tl.extra.cuda.libdevice.log1p(tl.exp(-tl.abs(a - b)))``
      4. 2-arg ``tl.clamp(x, min=a)`` / ``tl.clamp(x, max=b)`` -> ``tl.maximum(x, a)`` / ``tl.minimum(x, b)``
      5. ``tl.Config(...)`` -> ``triton.Config(...)`` and hoisting ``num_warps``/``num_stages``/``num_ctas``/``maxnreg``
         out of the ``triton.Config({...})`` meta-dict into top-level kwargs
      6. Stripping duplicate ``@triton.autotune`` config meta-parameter keys from ``kernel[grid](...)`` launch kwargs
      7. Optionally pruning ``BLOCK_M < 64`` / ``BM < 64`` autotune configs on ``tl.dot`` kernels targeting SM90/SM100
         when at least one valid config remains.

    Returns ``(repaired_code, repair_tags)``. If no repairs are required (or the input is not valid Python syntax),
    returns ``(code, [])`` unchanged.
    """
    if not code or not code.strip():
        return code, []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, []

    triton_aliases: set[str] = {"triton"}
    tl_aliases: set[str] = {"tl"}
    tl_math_aliases: set[str] = set()
    primary_tl = "tl"
    primary_triton = "triton"
    top_level_lists: dict[str, ast.List] = {}

    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name == "triton" and alias.asname:
                    triton_aliases.add(alias.asname)
                    primary_triton = alias.asname
                elif alias.name == "triton.language" and alias.asname:
                    tl_aliases.add(alias.asname)
                    primary_tl = alias.asname
                elif alias.name == "triton.language.math" and alias.asname:
                    tl_math_aliases.add(alias.asname)
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.module == "triton":
                for alias in stmt.names:
                    if alias.name == "language":
                        name = alias.asname or "language"
                        tl_aliases.add(name)
                        primary_tl = name
            elif stmt.module == "triton.language":
                for alias in stmt.names:
                    if alias.name == "math":
                        tl_math_aliases.add(alias.asname or "math")
        elif (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.List)
        ):
            top_level_lists[stmt.targets[0].id] = stmt.value

    repairs: list[str] = []
    autotuned_keys_by_kernel: dict[str, set[str]] = {}
    arch_upper = (target_arch or "").upper()
    do_prune_bm = bool(prune_small_dot_bm and arch_upper in _WGMMA_ARCHS)

    # First pass over decorated kernels: collect autotune keys and optionally prune BLOCK_M < 64 on tl.dot kernels.
    dot_list_refs: dict[str, list[str]] = {}
    non_dot_list_refs: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        is_jit = any(_is_triton_jit_dec(d, triton_aliases) for d in node.decorator_list)
        if not is_jit:
            continue
        uses_dot = _jit_uses_tl_dot(node, tl_aliases)
        for dec in node.decorator_list:
            if not (isinstance(dec, ast.Call) and _is_triton_autotune_dec(dec, triton_aliases)):
                continue
            cfg_expr = _extract_config_list_expr(dec)
            if isinstance(cfg_expr, (ast.List, ast.Tuple)):
                autotuned_keys_by_kernel.setdefault(node.name, set()).update(
                    _extract_keys_from_config_list(cfg_expr, triton_aliases, tl_aliases)
                )
                if do_prune_bm and uses_dot and isinstance(cfg_expr, ast.List):
                    kept_cfgs = []
                    dropped = 0
                    for elt in cfg_expr.elts:
                        bm = _extract_bm_from_config(elt, triton_aliases, tl_aliases)
                        if bm is not None and bm < 64:
                            dropped += 1
                        else:
                            kept_cfgs.append(elt)
                    if dropped > 0 and len(kept_cfgs) >= 1:
                        cfg_expr.elts = kept_cfgs
                        repairs.append(f"prune_small_block_m:{node.name}:{dropped}")
            elif isinstance(cfg_expr, ast.Name) and cfg_expr.id in top_level_lists:
                lst = top_level_lists[cfg_expr.id]
                autotuned_keys_by_kernel.setdefault(node.name, set()).update(
                    _extract_keys_from_config_list(lst, triton_aliases, tl_aliases)
                )
                if uses_dot:
                    dot_list_refs.setdefault(cfg_expr.id, []).append(node.name)
                else:
                    non_dot_list_refs.add(cfg_expr.id)

    if do_prune_bm:
        for list_name, kernel_names in dot_list_refs.items():
            if list_name in non_dot_list_refs:
                continue
            lst = top_level_lists[list_name]
            kept_cfgs = []
            dropped = 0
            for elt in lst.elts:
                bm = _extract_bm_from_config(elt, triton_aliases, tl_aliases)
                if bm is not None and bm < 64:
                    dropped += 1
                else:
                    kept_cfgs.append(elt)
            if dropped > 0 and len(kept_cfgs) >= 1:
                lst.elts = kept_cfgs
                repairs.append(f"prune_small_block_m:{kernel_names[0]}:{dropped}")

    transformer = _Triton3PreGateTransformer(
        triton_aliases=triton_aliases,
        tl_aliases=tl_aliases,
        tl_math_aliases=tl_math_aliases,
        primary_tl=primary_tl,
        primary_triton=primary_triton,
        autotuned_keys_by_kernel=autotuned_keys_by_kernel,
        repairs=repairs,
    )
    tree = transformer.visit(tree)

    if not repairs:
        return code, []

    ast.fix_missing_locations(tree)
    repaired = ast.unparse(tree)
    try:
        ast.parse(repaired)
    except SyntaxError:
        return code, []
    return repaired, repairs


def _strip_optional_fences(snippet: str) -> str:
    body = snippet.strip("\r\n")
    body = _FENCE_START_RE.sub("", body)
    body = _FENCE_END_RE.sub("", body)
    return textwrap.dedent(body).strip("\r\n")


def _index_patch_targets(
    tree: ast.Module,
) -> tuple[dict[str, ast.AST], dict[str, list[tuple[str, ast.AST]]]]:
    """Index top-level defs/classes and qualified class methods for deterministic AST patching."""
    exact: dict[str, ast.AST] = {}
    methods_by_short: dict[str, list[tuple[str, ast.AST]]] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            exact[stmt.name] = stmt
        if isinstance(stmt, ast.ClassDef):
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{stmt.name}.{item.name}"
                    exact[qname] = item
                    methods_by_short.setdefault(item.name, []).append((qname, item))
    return exact, methods_by_short


def _resolve_patch_target(
    name: str,
    exact: Mapping[str, ast.AST],
    methods_by_short: Mapping[str, list[tuple[str, ast.AST]]],
) -> tuple[str, ast.AST] | None:
    if name in exact:
        return name, exact[name]
    cands = methods_by_short.get(name)
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    for qname, node in cands:
        if qname.startswith("ModelNew."):
            return qname, node
    return None


def apply_function_patch(
    parent_code: str,
    patch_text: str,
    *,
    strict: bool = True,
) -> tuple[str, list[str]]:
    """Deterministic AST-based function-scoped splicer for ``<<<EDIT_FUNC: name>>> ... <<<END_EDIT>>>`` blocks.

    Preserves all untouched functions, imports, comments, and formatting byte-for-byte.
    Supports top-level functions (with or without decorators), ``ClassName.method`` targets,
    unambiguous class methods (preferring ``ModelNew.<method>``), and top-level classes.

    If a replacement snippet for a decorated function includes ``@`` decorators, the entire
    decorated span is replaced; if it starts directly with ``def``/``async def``, the existing
    decorator stack on the target is preserved automatically.

    Returns ``(patched_code, applied_targets)``.
    """
    matches = list(_EDIT_FUNC_BLOCK_RE.finditer(patch_text or ""))
    if not matches:
        return parent_code, []

    try:
        tree = ast.parse(parent_code)
    except SyntaxError as exc:
        if strict:
            raise ValueError(f"Parent code has SyntaxError: {exc}") from exc
        return parent_code, []

    exact, methods_by_short = _index_patch_targets(tree)
    lines = parent_code.splitlines(keepends=True)
    had_trailing_nl = parent_code.endswith("\n")

    # Resolve spans first so we can check overlaps and apply bottom-to-top.
    splices: list[tuple[int, int, str, str]] = []  # (start_idx_0, end_idx_excl_0, replacement_text, label)
    applied: list[str] = []

    for m in matches:
        raw_name = m.group(1).strip()
        replacement_body = _strip_optional_fences(m.group(2))
        if not replacement_body:
            if strict:
                raise ValueError(f"Empty replacement body for EDIT_FUNC target '{raw_name}'")
            continue

        try:
            repl_tree = ast.parse(replacement_body)
        except SyntaxError as exc:
            if strict:
                raise ValueError(f"Replacement for '{raw_name}' has SyntaxError: {exc}") from exc
            continue

        resolved = _resolve_patch_target(raw_name, exact, methods_by_short)
        if resolved is None:
            if strict:
                raise ValueError(f"EDIT_FUNC target '{raw_name}' not found in parent code")
            continue
        resolved_name, target_node = resolved

        if not isinstance(target_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if strict:
                raise ValueError(f"Unsupported AST target type for '{raw_name}'")
            continue

        repl_has_decorator = replacement_body.lstrip().startswith("@")
        if not repl_has_decorator and repl_tree.body:
            first_stmt = repl_tree.body[0]
            if isinstance(first_stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and first_stmt.decorator_list:
                repl_has_decorator = True

        target_decs = getattr(target_node, "decorator_list", ())
        start_lineno = min(d.lineno for d in target_decs) if repl_has_decorator and target_decs else target_node.lineno
        end_lineno = target_node.end_lineno
        if end_lineno is None:
            if strict:
                raise ValueError(f"Could not determine end line for '{resolved_name}'")
            continue

        indent_str = " " * int(getattr(target_node, "col_offset", 0))
        indented_lines: list[str] = []
        for ln in replacement_body.splitlines():
            indented_lines.append((indent_str + ln) if ln.strip() else "")
        repl_block = "\n".join(indented_lines) + "\n"

        splices.append((start_lineno - 1, end_lineno, repl_block, resolved_name))
        applied.append(resolved_name)

    if not splices:
        return parent_code, []

    # Check for overlapping target ranges (e.g. patching both a class and its method in one call).
    ordered_asc = sorted(splices, key=lambda s: (s[0], s[1]))
    for prev, cur in zip(ordered_asc, ordered_asc[1:], strict=False):
        if cur[0] < prev[1]:
            if strict:
                raise ValueError(f"Overlapping EDIT_FUNC targets: '{prev[3]}' and '{cur[3]}'")
            return parent_code, []

    out_lines = list(lines)
    for start_idx, end_idx, repl_block, _label in sorted(splices, key=lambda s: s[0], reverse=True):
        out_lines[start_idx:end_idx] = [repl_block]

    patched_code = "".join(out_lines)
    if not had_trailing_nl and patched_code.endswith("\n"):
        patched_code = patched_code[:-1]

    try:
        ast.parse(patched_code)
    except SyntaxError as exc:
        if strict:
            raise ValueError(f"Spliced code failed syntax validation: {exc}") from exc
        return parent_code, []

    return patched_code, applied


@dataclass(frozen=True)
class TensorProbeSpec:
    """NaN-planting memory guard layout specification for one input tensor."""

    name: str
    logical_shape: tuple[int, ...]
    allocated_shape: tuple[int, ...]
    mode: Literal["contiguous_tail", "strided_dim_pad"]
    pad_elements: int
    valid_slices: tuple[tuple[int, int], ...]
    poison_regions: tuple[str, ...]
    sentinel_value: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NaNPlantedProbeSpec:
    """Specification for NaN-planting OOB read verification on padded/masked/unused tensor regions."""

    mode: Literal["contiguous_tail", "strided_dim_pad"]
    pad_elements: int
    inner_dim_align: int
    sentinel_value: str
    floating_dtypes: tuple[str, ...]
    check_nonfinite_output: bool
    tensors: tuple[TensorProbeSpec, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "pad_elements": self.pad_elements,
            "inner_dim_align": self.inner_dim_align,
            "sentinel_value": self.sentinel_value,
            "floating_dtypes": list(self.floating_dtypes),
            "check_nonfinite_output": self.check_nonfinite_output,
            "tensors": [t.to_dict() for t in self.tensors],
        }


def build_nan_planted_probe_spec(
    tensor_shapes: Mapping[str, Sequence[int]],
    *,
    pad_elements: int = 64,
    inner_dim_align: int = 16,
    mode: Literal["contiguous_tail", "strided_dim_pad"] = "contiguous_tail",
    pad_dims: Sequence[int] = (-1,),
    floating_dtypes: Sequence[str] = ("float16", "bfloat16", "float32"),
    sentinel_value: str = "nan",
    check_nonfinite_output: bool = True,
) -> NaNPlantedProbeSpec:
    """Build a NaN-planting OOB read probe specification for padded/masked/unused tensor regions.

    Complementary to THM-A3: zero-padded buffers silently hide unmasked OOB loads (``0.0 * 0.0 == 0.0``),
    whereas NaN-poisoned tail/padding lanes immediately propagate ``NaN`` into outputs on any unmasked read.
    """
    eff_pad = max(1, int(pad_elements))
    eff_align = max(1, int(inner_dim_align))
    specs: list[TensorProbeSpec] = []

    for name, raw_shape in tensor_shapes.items():
        logical = tuple(int(d) for d in raw_shape)
        if any(d < 0 for d in logical):
            raise ValueError(f"Negative dimension in shape for '{name}': {logical}")
        ndim = len(logical)
        valid_slices = tuple((0, d) for d in logical)

        if mode == "contiguous_tail":
            numel = math.prod(logical) if logical else 1
            alloc_numel = ((numel + eff_pad + eff_align - 1) // eff_align) * eff_align
            allocated = (alloc_numel,)
            poison_regions = (f"flat[{numel}:{alloc_numel}]={sentinel_value}",)
        elif mode == "strided_dim_pad":
            if ndim == 0:
                allocated = (eff_pad,)
                poison_regions = (f"flat[1:{eff_pad}]={sentinel_value}",)
            else:
                norm_dims = {d % ndim for d in pad_dims}
                alloc_list = list(logical)
                poisons: list[str] = []
                for ax in sorted(norm_dims):
                    padded_len = logical[ax] + eff_pad
                    if ax == ndim - 1:
                        padded_len = ((padded_len + eff_align - 1) // eff_align) * eff_align
                    alloc_list[ax] = padded_len
                    poisons.append(f"axis{ax}[{logical[ax]}:{padded_len}]={sentinel_value}")
                allocated = tuple(alloc_list)
                poison_regions = tuple(poisons)
        else:
            raise ValueError(f"Unsupported mode: {mode!r}; expected 'contiguous_tail' or 'strided_dim_pad'")

        specs.append(
            TensorProbeSpec(
                name=str(name),
                logical_shape=logical,
                allocated_shape=allocated,
                mode=mode,
                pad_elements=eff_pad,
                valid_slices=valid_slices,
                poison_regions=poison_regions,
                sentinel_value=str(sentinel_value),
            )
        )

    return NaNPlantedProbeSpec(
        mode=mode,
        pad_elements=eff_pad,
        inner_dim_align=eff_align,
        sentinel_value=str(sentinel_value),
        floating_dtypes=tuple(str(dt) for dt in floating_dtypes),
        check_nonfinite_output=bool(check_nonfinite_output),
        tensors=tuple(specs),
    )


def plant_nan_padding(
    tensor: Any,
    *,
    pad_elements: int = 64,
    inner_dim_align: int = 16,
    mode: Literal["contiguous_tail", "strided_dim_pad"] = "contiguous_tail",
    pad_dims: Sequence[int] = (-1,),
    sentinel: float = float("nan"),
) -> Any:
    """Return a view of ``tensor`` with identical logical shape backed by NaN-poisoned padding memory.

    - ``mode='contiguous_tail'``: allocates a flat 1D buffer of length ``align(numel + pad_elements)`` filled with
      ``sentinel`` (default ``NaN``), copies ``tensor`` into the prefix, and returns a contiguous view of
      ``tensor.shape``. Any OOB read past the end of the tensor hits ``NaN``.
    - ``mode='strided_dim_pad'``: allocates a padded ND buffer along ``pad_dims`` filled with ``sentinel``, copies
      ``tensor`` into the valid slice, and returns a narrowed strided view of ``tensor.shape``. Any unmasked OOB
      lane read along the padded dimension(s) hits ``NaN``.

    Non-floating tensors are returned cloned unchanged.
    """
    import torch  # noqa: PLC0415

    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
        return tensor.clone() if isinstance(tensor, torch.Tensor) else tensor

    eff_pad = max(1, int(pad_elements))
    eff_align = max(1, int(inner_dim_align))
    logical = tuple(tensor.shape)

    if mode == "contiguous_tail":
        numel = int(tensor.numel())
        alloc_numel = ((numel + eff_pad + eff_align - 1) // eff_align) * eff_align
        buf = torch.full((alloc_numel,), sentinel, dtype=tensor.dtype, device=tensor.device)
        buf[:numel].copy_(tensor.reshape(-1))
        return buf[:numel].view(logical)

    if mode == "strided_dim_pad":
        if tensor.ndim == 0:
            buf = torch.full((1 + eff_pad,), sentinel, dtype=tensor.dtype, device=tensor.device)
            buf[0].copy_(tensor)
            return buf[0]
        norm_dims = {d % tensor.ndim for d in pad_dims}
        alloc_shape = list(logical)
        for ax in sorted(norm_dims):
            padded_len = logical[ax] + eff_pad
            if ax == tensor.ndim - 1:
                padded_len = ((padded_len + eff_align - 1) // eff_align) * eff_align
            alloc_shape[ax] = padded_len
        buf = torch.full(tuple(alloc_shape), sentinel, dtype=tensor.dtype, device=tensor.device)
        slices = tuple(slice(0, d) for d in logical)
        buf[slices].copy_(tensor)
        return buf[slices]

    raise ValueError(f"Unsupported mode: {mode!r}; expected 'contiguous_tail' or 'strided_dim_pad'")


def check_nan_planted_output(
    output: Any,
    *,
    reference: Any | None = None,
) -> tuple[bool, str]:
    """Check whether a kernel output remained free of unexpected NaNs/Infs under NaN-planted inputs."""
    import torch  # noqa: PLC0415

    def _flatten_tensors(obj: Any) -> list[torch.Tensor]:
        if isinstance(obj, torch.Tensor):
            return [obj]
        if isinstance(obj, (list, tuple)):
            out: list[torch.Tensor] = []
            for item in obj:
                out.extend(_flatten_tensors(item))
            return out
        if isinstance(obj, Mapping):
            out = []
            for item in obj.values():
                out.extend(_flatten_tensors(item))
            return out
        return []

    out_tensors = _flatten_tensors(output)
    ref_tensors = _flatten_tensors(reference) if reference is not None else []
    for idx, t in enumerate(out_tensors):
        if not t.is_floating_point():
            continue
        nonfinite_mask = ~torch.isfinite(t)
        if not bool(nonfinite_mask.any().item()):
            continue
        if idx < len(ref_tensors) and ref_tensors[idx].shape == t.shape and ref_tensors[idx].is_floating_point():
            ref_nonfinite = ~torch.isfinite(ref_tensors[idx].to(device=t.device))
            leaked = nonfinite_mask & (~ref_nonfinite)
            if not bool(leaked.any().item()):
                continue
            n_bad = int(leaked.sum().item())
        else:
            n_bad = int(nonfinite_mask.sum().item())
        return False, f"nan_planted_oob_leak: output[{idx}] has {n_bad} unexpected non-finite element(s)"
    return True, ""
