#!/usr/bin/env python3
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

"""Mandatory $0 Tier-0 local pre-flight validator CLI before booting any remote GPU VM.

Checks target Python entry scripts (syntax, imports, and known Halo backend method calls),
checkpoint/dataset paths and contamination certificates, scientific zero-downgrade flags,
and cloud spot/teardown/multi-agent budget safety invariants.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import py_compile
import re
import shlex
import stat
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MAX_SPOT_PRICE = 2.50
DEFAULT_MAX_AUTO_RESUMES = 2
DEFAULT_EST_USD_PER_ISLAND_TURN = 0.05
DEFAULT_EST_WALL_S_PER_TURN = 30.0
DEFAULT_MAX_WALK_FILES = 500

KNOWN_BACKEND_CLASS_MODULES: dict[str, str] = {
    "InProcessInkling2ToolBackend": "scripts.environments.inference.serve_inkling2_openai",
    "LocalInklingGenerator": "scripts.environments.inference.local_hf_generator",
    "UnloadedFastWeightSwitcher": "halo.environments.tasks.kernelforge.r3_sspo_switcher",
}

DEFAULT_OPTIONAL_GPU_PACKAGES = frozenset(
    {
        "bitsandbytes",
        "causal_conv1d",
        "cuda",
        "cupy",
        "cutlass",
        "deep_ep",
        "fla",
        "flash_attn",
        "flashoptim",
        "gigatoken",
        "liger_kernel",
        "modal",
        "pynvml",
        "quack",
        "sglang",
        "triton",
        "vllm",
        "whitecircle",
    }
)

_EVAL_SCRIPT_MARKERS = (
    "run_agentic_eval",
    "halobench",
    "eval_kernelforge",
    "kernelforge_long_horizon",
    "tier_b_ab_benchmark",
    "benchmark_frontier_vs_kernelforge",
)

_VM_ID_VAR_RE = re.compile(r"\$\{?(?:[A-Z0-9_]*?(?:VM|INSTANCE|POD|NODE|SERVER|DROPLET|MACHINE|WORKER)_ID)\b\}?")
_TEARDOWN_VERB_RE = re.compile(r"\b(?:delete|terminate|destroy|stop|rm|cancel|deallocate)\b", re.IGNORECASE)
_DANGEROUS_BULK_TEARDOWN_RE = re.compile(
    r"(?:--all\b|--force-all\b|\bdelete-all\b|\bterminate-all\b|\bdestroy-all\b|\bkill-all\b|xargs\b[^\n]*\b(?:delete|terminate|destroy)\b)",
    re.IGNORECASE,
)
_TRAP_EXIT_RE = re.compile(
    r"^\s*trap\s+(?P<handler>'[^']*'|\"[^\"]*\"|\S+)\s+(?P<signals>[^\n#]+)$",
    re.MULTILINE,
)
_OBJECT_METHODS = frozenset(dir(object))


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single named pre-flight validation check."""

    name: str
    passed: bool
    failures: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "failures": list(self.failures),
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class PreflightConfig:
    """Structured inputs for the Tier-0 local pre-flight validator."""

    repo_root: Path
    scripts: tuple[Path, ...] = ()
    checkpoint_paths: tuple[Path, ...] = ()
    dataset_paths: tuple[Path, ...] = ()
    contamination_cert: Path | None = None
    launch_cmd: str | None = None
    launcher_script: Path | None = None
    require_no_tf32: bool | None = None
    allow_uncompiled_debug: bool = False
    allow_gpu_only_imports: bool = True
    max_spot_price: float | None = None
    allow_high_spot: bool = False
    high_spot_reason: str | None = None
    max_auto_resumes: int | None = None
    multi_agent: bool = False
    sync_interval_turns: int | None = None
    num_islands: int | None = None
    usd_cap: float | None = None
    wall_cap_s: float | None = None
    est_usd_per_island_turn: float = DEFAULT_EST_USD_PER_ISLAND_TURN
    est_wall_s_per_turn: float = DEFAULT_EST_WALL_S_PER_TURN
    env: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PreflightReport:
    """Aggregated Tier-0 pre-flight validation report."""

    passed: bool
    checks: tuple[CheckResult, ...]
    failures: tuple[str, ...]
    duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
            "failures": list(self.failures),
            "duration_s": round(self.duration_s, 4),
        }


def _find_repo_root(start: Path | None = None) -> Path:
    cur = (start or Path(__file__)).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "halo").is_dir() and (candidate / "scripts").is_dir():
            return candidate
    return Path.cwd().resolve()


def _extract_class_members_from_ast(
    tree: ast.Module,
    class_name: str,
    *,
    repo_root: Path | None = None,
    _depth: int = 0,
    _tree_cache: dict[Path, ast.Module] | None = None,
) -> set[str] | None:
    """Collect methods, properties, and ``self.<attr>`` members for ``class_name`` from an AST."""
    if _depth > 8:
        return set(_OBJECT_METHODS)
    classes: dict[str, ast.ClassDef] = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    if class_name not in classes:
        return None

    imported_symbols: dict[str, tuple[str, str]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module and stmt.level == 0:
            for alias in stmt.names:
                if alias.name != "*":
                    imported_symbols[alias.asname or alias.name] = (stmt.module, alias.name)

    visited: set[str] = set()
    members: set[str] = set(_OBJECT_METHODS)
    cache = _tree_cache if _tree_cache is not None else {}

    def _collect(cls_name: str) -> None:
        if cls_name in visited or cls_name not in classes:
            return
        visited.add(cls_name)
        cls_node = classes[cls_name]
        for base in cls_node.bases:
            base_name = (
                base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else None)
            )
            if not base_name:
                continue
            if base_name in classes:
                _collect(base_name)
            elif repo_root is not None and base_name in imported_symbols:
                src_mod, orig_name = imported_symbols[base_name]
                if src_mod.split(".")[0] in {"halo", "scripts"}:
                    src_path = _resolve_repo_module_path(repo_root, src_mod)
                    if src_path is not None:
                        if src_path not in cache:
                            cache[src_path] = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
                        parent_members = _extract_class_members_from_ast(
                            cache[src_path],
                            orig_name,
                            repo_root=repo_root,
                            _depth=_depth + 1,
                            _tree_cache=cache,
                        )
                        if parent_members is not None:
                            members.update(parent_members)
        for stmt in cls_node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                members.add(stmt.name)
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Assign):
                        for target in sub.targets:
                            if (
                                isinstance(target, ast.Attribute)
                                and isinstance(target.value, ast.Name)
                                and target.value.id == "self"
                            ):
                                members.add(target.attr)
                    elif (
                        isinstance(sub, ast.AnnAssign)
                        and isinstance(sub.target, ast.Attribute)
                        and isinstance(sub.target.value, ast.Name)
                        and sub.target.value.id == "self"
                    ):
                        members.add(sub.target.attr)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        members.add(target.id)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                members.add(stmt.target.id)

    _collect(class_name)
    return members


def _module_exported_names(tree: ast.Module) -> set[str]:
    """Collect module-level symbols defined or imported in an AST."""
    names: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
                    if target.id == "__all__" and isinstance(stmt.value, (ast.List, ast.Tuple, ast.Set)):
                        for elt in stmt.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                names.add(elt.value)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
    return names


def _resolve_repo_module_path(repo_root: Path, dotted_module: str) -> Path | None:
    rel_parts = dotted_module.split(".")
    file_candidate = repo_root.joinpath(*rel_parts).with_suffix(".py")
    if file_candidate.is_file():
        return file_candidate
    pkg_candidate = repo_root.joinpath(*rel_parts, "__init__.py")
    if pkg_candidate.is_file():
        return pkg_candidate
    return None


def load_known_backend_members(repo_root: Path) -> dict[str, set[str]]:
    """Build method/attribute tables for known Halo backend classes directly from repo ASTs."""
    catalog: dict[str, set[str]] = {}
    tree_cache: dict[Path, ast.Module] = {}
    for cls_name, dotted_module in KNOWN_BACKEND_CLASS_MODULES.items():
        abs_path = _resolve_repo_module_path(repo_root, dotted_module)
        if abs_path is None:
            continue
        tree = ast.parse(abs_path.read_text(encoding="utf-8"), filename=str(abs_path))
        tree_cache[abs_path] = tree
        members = _extract_class_members_from_ast(tree, cls_name, repo_root=repo_root, _tree_cache=tree_cache)
        if members is not None:
            catalog[cls_name] = members
    return catalog


def _is_type_checking_if(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    )


def _handles_import_error(node: ast.Try) -> bool:
    for handler in node.handlers:
        if handler.type is None:
            return True
        if isinstance(handler.type, ast.Name) and handler.type.id in {
            "ImportError",
            "ModuleNotFoundError",
            "Exception",
            "BaseException",
        }:
            return True
        if isinstance(handler.type, ast.Tuple):
            for elt in handler.type.elts:
                if isinstance(elt, ast.Name) and elt.id in {
                    "ImportError",
                    "ModuleNotFoundError",
                    "Exception",
                    "BaseException",
                }:
                    return True
    return False


def _collect_required_imports(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    """Collect import nodes outside ``TYPE_CHECKING`` and ``try/except ImportError`` guards."""
    imports: list[ast.Import | ast.ImportFrom] = []

    def _visit(stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                imports.append(stmt)
            elif isinstance(stmt, ast.If):
                if _is_type_checking_if(stmt):
                    continue
                _visit(stmt.body)
                _visit(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                if not _handles_import_error(stmt):
                    _visit(stmt.body)
                for handler in stmt.handlers:
                    _visit(handler.body)
                _visit(stmt.orelse)
                _visit(stmt.finalbody)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.With, ast.AsyncWith)):
                _visit(stmt.body)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                _visit(stmt.body)
                _visit(stmt.orelse)

    _visit(tree.body)
    return imports


def _annotation_to_class_name(ann: ast.expr | None, alias_to_class: Mapping[str, str]) -> str | None:
    if ann is None:
        return None
    if isinstance(ann, ast.Name):
        return alias_to_class.get(ann.id)
    if isinstance(ann, ast.Attribute):
        return alias_to_class.get(ann.attr)
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        raw = ann.value.strip()
        if "[" in raw:
            return None
        token = raw.split("|")[0].strip().split(".")[-1]
        return alias_to_class.get(token)
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return _annotation_to_class_name(ann.left, alias_to_class) or _annotation_to_class_name(
            ann.right, alias_to_class
        )
    if isinstance(ann, ast.Subscript):
        wrapper = (
            ann.value.id
            if isinstance(ann.value, ast.Name)
            else (ann.value.attr if isinstance(ann.value, ast.Attribute) else None)
        )
        if wrapper in {"Optional", "Annotated"}:
            if isinstance(ann.slice, ast.Tuple) and ann.slice.elts:
                return _annotation_to_class_name(ann.slice.elts[0], alias_to_class)
            return _annotation_to_class_name(ann.slice, alias_to_class)
    return None


def _expr_to_class_name(
    expr: ast.expr | None,
    alias_to_class: Mapping[str, str],
    var_types: Mapping[str, str],
    func_return_types: Mapping[str, str],
) -> str | None:
    if expr is None:
        return None
    if isinstance(expr, ast.Name):
        return var_types.get(expr.id)
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == "self":
        return var_types.get(f"self.{expr.attr}")
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Name):
            if func.id in alias_to_class:
                return alias_to_class[func.id]
            if func.id in func_return_types:
                return func_return_types[func.id]
        elif isinstance(func, ast.Attribute):
            if func.attr in alias_to_class:
                return alias_to_class[func.attr]
            if isinstance(func.value, ast.Name) and func.value.id in alias_to_class and func.attr.startswith("from_"):
                # Classmethod constructors such as UnloadedFastWeightSwitcher.from_model(...)
                return alias_to_class[func.value.id]
    return None


def _check_backend_method_calls(
    script_path: Path,
    tree: ast.Module,
    class_members: Mapping[str, set[str]],
    alias_to_class: Mapping[str, str],
) -> list[str]:
    """Statically flag invalid method calls on known Halo backend instances or classes."""
    failures: list[str] = []

    func_return_types: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ret_cls = _annotation_to_class_name(node.returns, alias_to_class)
            if ret_cls:
                func_return_types[node.name] = ret_cls

    def _check_call(call_node: ast.Call, var_types: Mapping[str, str]) -> None:
        func = call_node.func
        if not isinstance(func, ast.Attribute):
            return
        target_cls: str | None = None
        receiver_label = ast.unparse(func.value)
        if isinstance(func.value, ast.Name):
            if func.value.id in var_types:
                target_cls = var_types[func.value.id]
            elif func.value.id in alias_to_class:
                target_cls = alias_to_class[func.value.id]
        elif (
            isinstance(func.value, ast.Attribute)
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "self"
        ):
            target_cls = var_types.get(f"self.{func.value.attr}")

        if target_cls is None:
            return
        members = class_members.get(target_cls)
        if members is None or "__getattr__" in members:
            return
        if func.attr not in members:
            public_methods = sorted(m for m in members if not m.startswith("_"))[:8]
            failures.append(
                f"{script_path}:{call_node.lineno}: AttributeError trap — "
                f"`{receiver_label}.{func.attr}(...)` is not defined on `{target_cls}` "
                f"(known public members include: {', '.join(public_methods)})"
            )

    def _scan_block(stmts: Sequence[ast.stmt], inherited_types: Mapping[str, str]) -> dict[str, str]:
        scope_types = dict(inherited_types)
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                for sub in ast.walk(stmt.value):
                    if isinstance(sub, ast.Call):
                        _check_call(sub, scope_types)
                inferred = _expr_to_class_name(stmt.value, alias_to_class, scope_types, func_return_types)
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        if inferred:
                            scope_types[target.id] = inferred
                        else:
                            scope_types.pop(target.id, None)
                    elif (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                        and inferred
                    ):
                        scope_types[f"self.{target.attr}"] = inferred
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    for sub in ast.walk(stmt.value):
                        if isinstance(sub, ast.Call):
                            _check_call(sub, scope_types)
                inferred = _annotation_to_class_name(stmt.annotation, alias_to_class) or _expr_to_class_name(
                    stmt.value, alias_to_class, scope_types, func_return_types
                )
                if isinstance(stmt.target, ast.Name) and inferred:
                    scope_types[stmt.target.id] = inferred
                elif (
                    isinstance(stmt.target, ast.Attribute)
                    and isinstance(stmt.target.value, ast.Name)
                    and stmt.target.value.id == "self"
                    and inferred
                ):
                    scope_types[f"self.{stmt.target.attr}"] = inferred
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                with_types = dict(scope_types)
                for item in stmt.items:
                    for sub in ast.walk(item.context_expr):
                        if isinstance(sub, ast.Call):
                            _check_call(sub, with_types)
                    inferred = _expr_to_class_name(item.context_expr, alias_to_class, with_types, func_return_types)
                    if isinstance(item.optional_vars, ast.Name) and inferred:
                        with_types[item.optional_vars.id] = inferred
                _scan_block(stmt.body, with_types)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_types = dict(scope_types)
                all_args = [
                    *stmt.args.posonlyargs,
                    *stmt.args.args,
                    *stmt.args.kwonlyargs,
                ]
                if stmt.args.vararg:
                    all_args.append(stmt.args.vararg)
                if stmt.args.kwarg:
                    all_args.append(stmt.args.kwarg)
                for arg in all_args:
                    inferred = _annotation_to_class_name(arg.annotation, alias_to_class)
                    if inferred:
                        fn_types[arg.arg] = inferred
                updated_fn = _scan_block(stmt.body, fn_types)
                # Preserve self.<attr> bindings discovered in __init__ for sibling methods.
                if stmt.name == "__init__":
                    for key, val in updated_fn.items():
                        if key.startswith("self."):
                            scope_types[key] = val
            elif isinstance(stmt, ast.ClassDef):
                cls_types = dict(scope_types)
                _scan_block(stmt.body, cls_types)
            elif isinstance(stmt, ast.If):
                for sub in ast.walk(stmt.test):
                    if isinstance(sub, ast.Call):
                        _check_call(sub, scope_types)
                _scan_block(stmt.body, scope_types)
                _scan_block(stmt.orelse, scope_types)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                iter_expr = stmt.iter if isinstance(stmt, (ast.For, ast.AsyncFor)) else stmt.test
                for sub in ast.walk(iter_expr):
                    if isinstance(sub, ast.Call):
                        _check_call(sub, scope_types)
                _scan_block(stmt.body, scope_types)
                _scan_block(stmt.orelse, scope_types)
            elif isinstance(stmt, ast.Try):
                _scan_block(stmt.body, scope_types)
                for handler in stmt.handlers:
                    _scan_block(handler.body, scope_types)
                _scan_block(stmt.orelse, scope_types)
                _scan_block(stmt.finalbody, scope_types)
            else:
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Call):
                        _check_call(sub, scope_types)
        return scope_types

    _scan_block(tree.body, {})
    return failures


def check_script_static(
    script_path: Path,
    repo_root: Path,
    *,
    allow_gpu_only_imports: bool = True,
    optional_gpu_packages: frozenset[str] = DEFAULT_OPTIONAL_GPU_PACKAGES,
) -> CheckResult:
    """Run py_compile + AST import resolution + Halo backend method-call verification."""
    failures: list[str] = []
    if not script_path.is_file():
        return CheckResult(
            name=f"script_static:{script_path.name}",
            passed=False,
            failures=(f"Target script does not exist: {script_path}",),
        )

    # 1. Bytecode compilation check (syntax verification without polluting __pycache__).
    with tempfile.NamedTemporaryFile(suffix=".pyc", delete=True) as tmp_pyc:
        try:
            py_compile.compile(str(script_path), cfile=tmp_pyc.name, doraise=True)
        except py_compile.PyCompileError as exc:
            return CheckResult(
                name=f"script_static:{script_path.name}",
                passed=False,
                failures=(f"SyntaxError in {script_path}: {exc.msg}",),
            )

    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))

    # 2. Load known Halo backend class method tables and augment with any imported repo classes.
    class_members = load_known_backend_members(repo_root)
    alias_to_class: dict[str, str] = {name: name for name in class_members}

    # 3. Verify all required imports resolve cleanly.
    parsed_repo_trees: dict[Path, ast.Module] = {}

    def _get_repo_tree(path: Path) -> ast.Module:
        if path not in parsed_repo_trees:
            parsed_repo_trees[path] = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        return parsed_repo_trees[path]

    required_imports = _collect_required_imports(tree)
    for node in required_imports:
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod_name = alias.name
                top_pkg = mod_name.split(".")[0]
                if top_pkg in {"halo", "scripts"}:
                    if _resolve_repo_module_path(repo_root, mod_name) is None:
                        failures.append(
                            f"{script_path}:{node.lineno}: ImportError — repo module `{mod_name}` not found"
                        )
                elif allow_gpu_only_imports and top_pkg in optional_gpu_packages:
                    continue
                else:
                    try:
                        spec = importlib.util.find_spec(top_pkg)
                    except (ImportError, ValueError):
                        spec = None
                    if spec is None:
                        failures.append(
                            f"{script_path}:{node.lineno}: ImportError — module `{mod_name}` is not installed/resolvable"
                        )
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                continue
            mod_name = node.module or ""
            top_pkg = mod_name.split(".")[0]
            if top_pkg in {"halo", "scripts"}:
                mod_path = _resolve_repo_module_path(repo_root, mod_name)
                if mod_path is None:
                    failures.append(f"{script_path}:{node.lineno}: ImportError — repo module `{mod_name}` not found")
                    continue
                mod_tree = _get_repo_tree(mod_path)
                exported = _module_exported_names(mod_tree)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    local_name = alias.asname or alias.name
                    if alias.name in class_members:
                        alias_to_class[local_name] = alias.name
                    else:
                        cls_members = _extract_class_members_from_ast(
                            mod_tree,
                            alias.name,
                            repo_root=repo_root,
                            _tree_cache=parsed_repo_trees,
                        )
                        if cls_members is not None:
                            class_members[alias.name] = cls_members
                            alias_to_class[local_name] = alias.name
                    submod_path = _resolve_repo_module_path(repo_root, f"{mod_name}.{alias.name}")
                    if alias.name not in exported and submod_path is None:
                        failures.append(
                            f"{script_path}:{node.lineno}: ImportError — `{alias.name}` not found in `{mod_name}`"
                        )
            elif allow_gpu_only_imports and top_pkg in optional_gpu_packages:
                continue
            else:
                try:
                    spec = importlib.util.find_spec(top_pkg)
                except (ImportError, ValueError):
                    spec = None
                if spec is None:
                    failures.append(
                        f"{script_path}:{node.lineno}: ImportError — module `{mod_name}` is not installed/resolvable"
                    )

    # 4. Static AST method call verification against known Halo backend classes.
    failures.extend(_check_backend_method_calls(script_path, tree, class_members, alias_to_class))

    return CheckResult(
        name=f"script_static:{script_path.name}",
        passed=len(failures) == 0,
        failures=tuple(failures),
        details={
            "script": str(script_path),
            "checked_imports": len(required_imports),
            "known_backend_classes": sorted(class_members),
        },
    )


def check_artifact_paths(
    checkpoint_paths: Sequence[Path],
    dataset_paths: Sequence[Path],
    *,
    max_walk_files: int = DEFAULT_MAX_WALK_FILES,
) -> CheckResult:
    """Verify checkpoint & dataset paths exist, are non-zero size, and are world-readable."""
    failures: list[str] = []
    checked: list[dict[str, Any]] = []

    labeled_paths = [
        *(("checkpoint", p) for p in checkpoint_paths),
        *(("dataset", p) for p in dataset_paths),
    ]
    for kind, path in labeled_paths:
        if not path.exists():
            failures.append(f"{kind} path does not exist: {path}")
            continue
        st = path.stat()
        mode = stat.S_IMODE(st.st_mode)
        if path.is_file():
            if st.st_size <= 0:
                failures.append(f"{kind} file is empty (0 bytes): {path}")
            if not (mode & stat.S_IROTH):
                failures.append(f"{kind} file is not world-readable (mode {oct(mode)}): {path}")
            checked.append({"kind": kind, "path": str(path), "size_bytes": st.st_size, "mode": oct(mode)})
        elif path.is_dir():
            if not (mode & stat.S_IROTH) or not (mode & stat.S_IXOTH):
                failures.append(f"{kind} directory is not world-readable/traversable (mode {oct(mode)}): {path}")
            total_bytes = 0
            file_count = 0
            unreadable_children: list[str] = []
            for root, _dirs, files in os.walk(path):
                for fname in sorted(files):
                    if file_count >= max_walk_files:
                        break
                    child = Path(root) / fname
                    if not child.exists():
                        continue
                    child_st = child.stat()
                    total_bytes += child_st.st_size
                    file_count += 1
                    child_mode = stat.S_IMODE(child_st.st_mode)
                    if not (child_mode & stat.S_IROTH):
                        unreadable_children.append(f"{child} ({oct(child_mode)})")
                if file_count >= max_walk_files:
                    break
            if file_count == 0 or total_bytes <= 0:
                failures.append(f"{kind} directory has zero total content bytes: {path}")
            if unreadable_children:
                preview = ", ".join(unreadable_children[:3])
                failures.append(f"{kind} directory contains non-world-readable files: {preview}")
            checked.append(
                {
                    "kind": kind,
                    "path": str(path),
                    "size_bytes": total_bytes,
                    "files_scanned": file_count,
                    "mode": oct(mode),
                }
            )
        else:
            failures.append(f"{kind} path is neither regular file nor directory: {path}")

    return CheckResult(
        name="artifact_paths",
        passed=len(failures) == 0,
        failures=tuple(failures),
        details={"checked": checked},
    )


def check_contamination_certificate(cert_path: Path) -> CheckResult:
    """Assert contamination certificate exists and ``holdout_leaked_into_trainable == 0``."""
    if not cert_path.is_file():
        return CheckResult(
            name="contamination_certificate",
            passed=False,
            failures=(f"Contamination certificate does not exist: {cert_path}",),
        )
    try:
        data = json.loads(cert_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return CheckResult(
            name="contamination_certificate",
            passed=False,
            failures=(f"Invalid JSON in contamination certificate {cert_path}: {exc}",),
        )
    if not isinstance(data, dict):
        return CheckResult(
            name="contamination_certificate",
            passed=False,
            failures=(f"Contamination certificate must be a JSON object: {cert_path}",),
        )

    leaked: Any = None
    found = False
    if "holdout_leaked_into_trainable" in data:
        leaked = data["holdout_leaked_into_trainable"]
        found = True
    else:
        for container_key in ("summary", "contamination"):
            sub = data.get(container_key)
            if isinstance(sub, dict) and "holdout_leaked_into_trainable" in sub:
                leaked = sub["holdout_leaked_into_trainable"]
                found = True
                break

    if not found:
        return CheckResult(
            name="contamination_certificate",
            passed=False,
            failures=(f"Contamination certificate missing key `holdout_leaked_into_trainable`: {cert_path}",),
        )
    if isinstance(leaked, bool) or not isinstance(leaked, int) or leaked != 0:
        return CheckResult(
            name="contamination_certificate",
            passed=False,
            failures=(
                f"Contamination leak detected: holdout_leaked_into_trainable={leaked!r} (must be exact integer 0)",
            ),
            details={"holdout_leaked_into_trainable": leaked},
        )
    return CheckResult(
        name="contamination_certificate",
        passed=True,
        details={"path": str(cert_path), "holdout_leaked_into_trainable": 0},
    )


def _strip_shell_comments(text: str) -> str:
    lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.lstrip()
        if stripped.startswith("#"):
            continue
        lines.append(raw_line)
    return "\n".join(lines)


def _command_looks_like_eval(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _EVAL_SCRIPT_MARKERS)


def _has_python_unbuffered(text: str, env: Mapping[str, str]) -> bool:
    if env.get("PYTHONUNBUFFERED") == "1":
        return True
    if re.search(r"\bPYTHONUNBUFFERED\s*=\s*['\"]?1['\"]?\b", text):
        return True
    # Match `python -u`, `python3 -u`, `/venv/bin/python -u`, `python3.12 -u`, etc.
    return bool(re.search(r"(?:^|[\s;|&])(?:\S*/)?python(?:\d+(?:\.\d+)?)?\s+(?:-[a-zA-Z]*u\b)", text, re.MULTILINE))


def check_scientific_flags(
    *,
    launch_cmd: str | None = None,
    launcher_script_text: str | None = None,
    require_no_tf32: bool | None = None,
    allow_uncompiled_debug: bool = False,
    env: Mapping[str, str] | None = None,
) -> CheckResult:
    """Enforce scientific zero-downgrade flags (no TF32 on eval, unbuffered Python, compiled decode)."""
    combined_parts = []
    if launch_cmd:
        combined_parts.append(launch_cmd)
    if launcher_script_text:
        combined_parts.append(_strip_shell_comments(launcher_script_text))
    combined = "\n".join(combined_parts).strip()
    if not combined:
        return CheckResult(name="scientific_flags", passed=True, details={"skipped": "no launch command provided"})

    failures: list[str] = []
    is_eval_cmd = _command_looks_like_eval(combined) if require_no_tf32 is None else require_no_tf32

    # 1. TF32 zero-downgrade check.
    explicit_tf32_enable = bool(
        re.search(r"(?<!no-)--allow[-_]tf32(?:\s*=?\s*(?:true|1)\b|(?=\s|$))", combined, re.IGNORECASE)
        or re.search(r"\ballow_tf32\s*=\s*(?:True|true|1)\b", combined)
    )
    explicit_no_tf32 = bool(
        re.search(r"--no-allow[-_]tf32\b", combined, re.IGNORECASE)
        or re.search(r"--allow[-_]tf32\s*=\s*(?:false|0)\b", combined, re.IGNORECASE)
        or re.search(r"\ballow_tf32\s*=\s*(?:False|false|0)\b", combined)
    )
    if explicit_tf32_enable:
        failures.append("Scientific downgrade rejected: TF32 enabled (--allow_tf32 / allow_tf32=True is forbidden)")
    elif is_eval_cmd and not explicit_no_tf32:
        failures.append(
            "Scientific downgrade rejected: Ring-2/HaloBench eval command is missing mandatory `--no-allow_tf32`"
        )

    # 2. Unbuffered Python stdout/stderr check.
    invokes_python = bool(re.search(r"(?:^|[\s;|&])(?:\S*/)?python(?:\d+(?:\.\d+)?)?\b", combined, re.MULTILINE))
    if invokes_python and not _has_python_unbuffered(combined, env or {}):
        failures.append(
            "Buffered Python launch rejected: set `PYTHONUNBUFFERED=1` or invoke Python with `-u` so crash logs flush"
        )

    # 3. Compiled decode mode check.
    uncompiled_match = re.search(
        r"(?:--compile[-_]decode[-_]mode(?:=|\s+)|compile_decode_mode\s*=\s*)['\"]?none['\"]?(?=\s|,|\)|$)",
        combined,
        re.IGNORECASE,
    )
    if uncompiled_match and not allow_uncompiled_debug:
        failures.append(
            'Performance downgrade rejected: `compile_decode_mode="none"` is forbidden unless '
            "`--allow-uncompiled-debug` is explicitly passed"
        )

    return CheckResult(
        name="scientific_flags",
        passed=len(failures) == 0,
        failures=tuple(failures),
        details={
            "is_eval_cmd": is_eval_cmd,
            "explicit_no_tf32": explicit_no_tf32,
            "invokes_python": invokes_python,
            "allow_uncompiled_debug": allow_uncompiled_debug,
        },
    )


def _extract_shell_function_body(script_text: str, func_name: str) -> str | None:
    pattern = re.compile(
        rf"^\s*(?:function\s+)?{re.escape(func_name)}\s*\(\s*\)\s*\{{",
        re.MULTILINE,
    )
    match = pattern.search(script_text)
    if not match:
        return None
    start = match.end()
    depth = 1
    idx = start
    while idx < len(script_text) and depth > 0:
        ch = script_text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        idx += 1
    return script_text[start : idx - 1]


def _extract_flag_float(text: str, *flag_names: str) -> float | None:
    for name in flag_names:
        match = re.search(rf"(?:--{re.escape(name)}|\b{re.escape(name)})(?:\s+|=)([0-9]+(?:\.[0-9]+)?)", text)
        if match:
            return float(match.group(1))
    return None


def _extract_flag_int(text: str, *flag_names: str) -> int | None:
    for name in flag_names:
        match = re.search(rf"(?:--{re.escape(name)}|\b{re.escape(name)})(?:\s+|=)([0-9]+)", text)
        if match:
            return int(match.group(1))
    return None


def check_cloud_and_budget_safety(
    *,
    max_spot_price: float | None = None,
    allow_high_spot: bool = False,
    high_spot_reason: str | None = None,
    max_auto_resumes: int | None = None,
    launcher_script_text: str | None = None,
    launch_cmd: str | None = None,
    multi_agent: bool = False,
    sync_interval_turns: int | None = None,
    num_islands: int | None = None,
    usd_cap: float | None = None,
    wall_cap_s: float | None = None,
    est_usd_per_island_turn: float = DEFAULT_EST_USD_PER_ISLAND_TURN,
    est_wall_s_per_turn: float = DEFAULT_EST_WALL_S_PER_TURN,
) -> CheckResult:
    """Verify cloud spot cap, auto-resume cap, scoped EXIT trap teardown, and island budget math."""
    failures: list[str] = []
    cleaned_script = _strip_shell_comments(launcher_script_text) if launcher_script_text else ""
    combined = "\n".join(part for part in (launch_cmd or "", cleaned_script) if part)

    # 1. Spot price ceiling (<= $2.50 unless --allow-high-spot explicitly justified).
    resolved_spot = max_spot_price
    if resolved_spot is None and combined:
        resolved_spot = _extract_flag_float(combined, "max-spot-price", "max_spot_price", "MAX_SPOT_PRICE")
    if resolved_spot is not None:
        if resolved_spot <= 0:
            failures.append(f"Invalid max_spot_price={resolved_spot}: must be > 0")
        elif resolved_spot > DEFAULT_MAX_SPOT_PRICE:
            if not allow_high_spot:
                failures.append(
                    f"Cloud budget violation: max_spot_price=${resolved_spot:.2f}/hr exceeds "
                    f"limit ${DEFAULT_MAX_SPOT_PRICE:.2f}/hr (pass --allow-high-spot with justification to override)"
                )
            elif high_spot_reason is not None and not high_spot_reason.strip():
                failures.append("--allow-high-spot passed with empty --high-spot-reason justification")

    # 2. Auto-resume ceiling (<= 2).
    resolved_resumes = max_auto_resumes
    if resolved_resumes is None and combined:
        resolved_resumes = _extract_flag_int(combined, "max-auto-resumes", "max_auto_resumes", "MAX_AUTO_RESUMES")
    if resolved_resumes is not None and (resolved_resumes < 0 or resolved_resumes > DEFAULT_MAX_AUTO_RESUMES):
        failures.append(
            f"Auto-resume cap violation: max_auto_resumes={resolved_resumes} must be in [0, {DEFAULT_MAX_AUTO_RESUMES}]"
        )

    # 3. Shell launcher EXIT trap teardown safety (must exist and delete ONLY its own VM ID).
    trap_found = False
    if launcher_script_text is not None:
        trap_bodies: list[str] = []
        for match in _TRAP_EXIT_RE.finditer(cleaned_script):
            signals = match.group("signals").split()
            if "EXIT" not in signals and "0" not in signals:
                continue
            trap_found = True
            raw_handler = match.group("handler").strip()
            if (raw_handler.startswith("'") and raw_handler.endswith("'")) or (
                raw_handler.startswith('"') and raw_handler.endswith('"')
            ):
                handler_body = raw_handler[1:-1].strip()
            else:
                handler_body = raw_handler
            if not handler_body:
                failures.append("Shell launcher defines an empty `trap '' EXIT` handler; VM teardown will not run")
                continue
            # If handler invokes a shell function, inspect that function's body as well.
            fn_token = shlex.split(handler_body)[0] if handler_body else ""
            fn_body = _extract_shell_function_body(cleaned_script, fn_token) if fn_token else None
            trap_bodies.append(fn_body if fn_body is not None else handler_body)

        if not trap_found:
            failures.append(
                "Shell launcher missing mandatory `trap ... EXIT` teardown handler to prevent orphaned GPU VMs"
            )
        else:
            joined_teardown = "\n".join(trap_bodies)
            if _DANGEROUS_BULK_TEARDOWN_RE.search(joined_teardown):
                failures.append(
                    "Unsafe shell launcher teardown: EXIT trap contains bulk/wildcard deletion "
                    "(--all / delete-all / xargs); teardown MUST delete ONLY its own VM ID"
                )
            elif not (_TEARDOWN_VERB_RE.search(joined_teardown) and _VM_ID_VAR_RE.search(joined_teardown)):
                failures.append(
                    "Incomplete shell launcher teardown: EXIT trap must invoke a VM delete/terminate command "
                    'scoped strictly to its own VM ID variable (e.g. "$VM_ID" or "$INSTANCE_ID")'
                )

    # 4. Multi-agent island budget sufficiency for at least sync_interval_turns turns.
    inferred_sync = (
        sync_interval_turns
        if sync_interval_turns is not None
        else _extract_flag_int(combined, "sync-interval-turns", "sync_interval_turns")
    )
    is_multi_agent = multi_agent or (inferred_sync is not None) or ("multi_agent_kernel_orchestrator" in combined)
    resolved_usd_cap = usd_cap if usd_cap is not None else _extract_flag_float(combined, "usd-cap", "usd_cap")
    resolved_wall_cap = (
        wall_cap_s
        if wall_cap_s is not None
        else _extract_flag_float(combined, "wall-cap-s", "wall_cap_s", "wall_clock_cap_s")
    )
    resolved_islands = (
        num_islands
        if num_islands is not None
        else (_extract_flag_int(combined, "num-islands", "num_islands", "islands") or 1)
    )

    budget_details: dict[str, Any] = {}
    if is_multi_agent:
        turns_needed = inferred_sync if inferred_sync is not None else 3
        if turns_needed < 1:
            failures.append(f"Invalid sync_interval_turns={turns_needed}: must be >= 1")
        if resolved_islands < 1:
            failures.append(f"Invalid num_islands={resolved_islands}: must be >= 1")
        min_required_usd = turns_needed * max(1, resolved_islands) * est_usd_per_island_turn
        min_required_wall_s = turns_needed * est_wall_s_per_turn
        budget_details = {
            "sync_interval_turns": turns_needed,
            "num_islands": resolved_islands,
            "usd_cap": resolved_usd_cap,
            "min_required_usd": round(min_required_usd, 4),
            "wall_cap_s": resolved_wall_cap,
            "min_required_wall_s": round(min_required_wall_s, 2),
        }
        if resolved_usd_cap is None:
            failures.append(
                f"Multi-agent island run missing explicit `usd_cap` "
                f"(need >= ${min_required_usd:.2f} for {turns_needed} sync turns x {resolved_islands} island(s))"
            )
        elif resolved_usd_cap < min_required_usd:
            failures.append(
                f"Insufficient multi-agent usd_cap=${resolved_usd_cap:.2f} < minimum ${min_required_usd:.2f} "
                f"required to reach sync_interval_turns={turns_needed} across {resolved_islands} island(s) "
                f"(at ${est_usd_per_island_turn:.3f}/island-turn)"
            )
        if resolved_wall_cap is None:
            failures.append(
                f"Multi-agent island run missing explicit `wall_cap_s` "
                f"(need >= {min_required_wall_s:.1f}s for {turns_needed} sync turns)"
            )
        elif resolved_wall_cap < min_required_wall_s:
            failures.append(
                f"Insufficient multi-agent wall_cap_s={resolved_wall_cap:.1f}s < minimum "
                f"{min_required_wall_s:.1f}s required to reach sync_interval_turns={turns_needed} "
                f"(at {est_wall_s_per_turn:.1f}s/turn)"
            )

    return CheckResult(
        name="cloud_and_budget_safety",
        passed=len(failures) == 0,
        failures=tuple(failures),
        details={
            "max_spot_price": resolved_spot,
            "max_auto_resumes": resolved_resumes,
            "trap_exit_found": trap_found if launcher_script_text is not None else None,
            "multi_agent_budget": budget_details,
        },
    )


def run_preflight_guard(config: PreflightConfig) -> PreflightReport:
    """Execute all Tier-0 pre-flight checks and return a structured report."""
    t0 = time.monotonic()
    checks: list[CheckResult] = []

    for script_path in config.scripts:
        checks.append(
            check_script_static(
                script_path,
                config.repo_root,
                allow_gpu_only_imports=config.allow_gpu_only_imports,
            )
        )

    if config.checkpoint_paths or config.dataset_paths:
        checks.append(check_artifact_paths(config.checkpoint_paths, config.dataset_paths))

    if config.contamination_cert is not None:
        checks.append(check_contamination_certificate(config.contamination_cert))

    launcher_text: str | None = None
    if config.launcher_script is not None:
        if not config.launcher_script.is_file():
            checks.append(
                CheckResult(
                    name="launcher_script_exists",
                    passed=False,
                    failures=(f"Shell launcher script does not exist: {config.launcher_script}",),
                )
            )
        else:
            launcher_text = config.launcher_script.read_text(encoding="utf-8")

    if config.launch_cmd is not None or launcher_text is not None:
        checks.append(
            check_scientific_flags(
                launch_cmd=config.launch_cmd,
                launcher_script_text=launcher_text,
                require_no_tf32=config.require_no_tf32,
                allow_uncompiled_debug=config.allow_uncompiled_debug,
                env=config.env,
            )
        )

    if (
        any(
            val is not None
            for val in (
                config.max_spot_price,
                config.max_auto_resumes,
                launcher_text,
                config.sync_interval_turns,
                config.usd_cap,
                config.wall_cap_s,
            )
        )
        or config.multi_agent
    ):
        checks.append(
            check_cloud_and_budget_safety(
                max_spot_price=config.max_spot_price,
                allow_high_spot=config.allow_high_spot,
                high_spot_reason=config.high_spot_reason,
                max_auto_resumes=config.max_auto_resumes,
                launcher_script_text=launcher_text,
                launch_cmd=config.launch_cmd,
                multi_agent=config.multi_agent,
                sync_interval_turns=config.sync_interval_turns,
                num_islands=config.num_islands,
                usd_cap=config.usd_cap,
                wall_cap_s=config.wall_cap_s,
                est_usd_per_island_turn=config.est_usd_per_island_turn,
                est_wall_s_per_turn=config.est_wall_s_per_turn,
            )
        )

    all_failures = tuple(failure for chk in checks for failure in chk.failures)
    duration_s = time.monotonic() - t0
    return PreflightReport(
        passed=len(all_failures) == 0,
        checks=tuple(checks),
        failures=all_failures,
        duration_s=duration_s,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tier-0 $0 Local Pre-Flight Run Guard — validate scripts, artifacts, flags, and cloud budgets before GPU boot."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root for resolving halo.*/scripts.* imports and backend ASTs (default: auto-detected).",
    )
    parser.add_argument(
        "--script",
        dest="scripts",
        action="append",
        type=Path,
        default=[],
        help="Target Python entry script to syntax/import/AST-validate (repeatable).",
    )
    parser.add_argument(
        "--checkpoint-path",
        dest="checkpoint_paths",
        action="append",
        type=Path,
        default=[],
        help="Checkpoint file or directory to verify existence, non-zero size, and world-readable perms.",
    )
    parser.add_argument(
        "--dataset-path",
        dest="dataset_paths",
        action="append",
        type=Path,
        default=[],
        help="Dataset file or directory to verify existence, non-zero size, and world-readable perms.",
    )
    parser.add_argument(
        "--contamination-cert",
        type=Path,
        default=None,
        help="Optional contamination certificate JSON asserting holdout_leaked_into_trainable == 0.",
    )
    parser.add_argument(
        "--launch-cmd",
        type=str,
        default=None,
        help="Exact launch command string to validate for --no-allow_tf32, unbuffered Python, and compiled decode.",
    )
    parser.add_argument(
        "--launcher-script",
        type=Path,
        default=None,
        help="Shell launcher script to validate for EXIT trap teardown and scientific/budget flags.",
    )
    parser.add_argument(
        "--require-no-tf32",
        action="store_true",
        default=None,
        help="Explicitly require --no-allow_tf32 even if the command name is not an auto-detected eval script.",
    )
    parser.add_argument(
        "--allow-uncompiled-debug",
        action="store_true",
        default=False,
        help='Explicitly permit compile_decode_mode="none" for debugging.',
    )
    parser.add_argument(
        "--strict-gpu-imports",
        action="store_true",
        default=False,
        help="Do not exempt optional GPU-only third-party packages during static import resolution.",
    )
    parser.add_argument("--max-spot-price", type=float, default=None, help="Spot price cap in USD/hr (limit <= 2.50).")
    parser.add_argument(
        "--allow-high-spot",
        action="store_true",
        default=False,
        help="Explicitly override the $2.50/hr spot cap.",
    )
    parser.add_argument(
        "--high-spot-reason",
        type=str,
        default=None,
        help="Justification text when --allow-high-spot is passed.",
    )
    parser.add_argument(
        "--max-auto-resumes",
        type=int,
        default=None,
        help="Maximum auto-resumes permitted (limit <= 2).",
    )
    parser.add_argument(
        "--multi-agent",
        action="store_true",
        default=False,
        help="Enable multi-agent island budget sufficiency verification.",
    )
    parser.add_argument(
        "--sync-interval-turns", type=int, default=None, help="Island crossover sync interval in turns."
    )
    parser.add_argument("--num-islands", type=int, default=None, help="Number of parallel multi-agent islands.")
    parser.add_argument("--usd-cap", type=float, default=None, help="Hard USD budget cap for the run.")
    parser.add_argument("--wall-cap-s", type=float, default=None, help="Hard wall-clock budget cap in seconds.")
    parser.add_argument(
        "--est-usd-per-island-turn",
        type=float,
        default=DEFAULT_EST_USD_PER_ISLAND_TURN,
        help="Minimum estimated USD per island-turn for budget sufficiency math.",
    )
    parser.add_argument(
        "--est-wall-s-per-turn",
        type=float,
        default=DEFAULT_EST_WALL_S_PER_TURN,
        help="Minimum estimated wall-clock seconds per turn for budget sufficiency math.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = PreflightConfig(
        repo_root=(args.repo_root.resolve() if args.repo_root else _find_repo_root()),
        scripts=tuple(args.scripts),
        checkpoint_paths=tuple(args.checkpoint_paths),
        dataset_paths=tuple(args.dataset_paths),
        contamination_cert=args.contamination_cert,
        launch_cmd=args.launch_cmd,
        launcher_script=args.launcher_script,
        require_no_tf32=args.require_no_tf32,
        allow_uncompiled_debug=args.allow_uncompiled_debug,
        allow_gpu_only_imports=not args.strict_gpu_imports,
        max_spot_price=args.max_spot_price,
        allow_high_spot=args.allow_high_spot,
        high_spot_reason=args.high_spot_reason,
        max_auto_resumes=args.max_auto_resumes,
        multi_agent=args.multi_agent,
        sync_interval_turns=args.sync_interval_turns,
        num_islands=args.num_islands,
        usd_cap=args.usd_cap,
        wall_cap_s=args.wall_cap_s,
        est_usd_per_island_turn=args.est_usd_per_island_turn,
        est_wall_s_per_turn=args.est_wall_s_per_turn,
        env=dict(os.environ),
    )
    report = run_preflight_guard(config)
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
