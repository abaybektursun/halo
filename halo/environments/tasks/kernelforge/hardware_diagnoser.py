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

"""Zero-LLM deterministic AST and PTX hardware diagnoser for Triton kernel refinement."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from typing import Any

_DO_NOT_SPEC_RE = re.compile(r"do_not_specialize\s*=\s*[\[\(\{]([^\]\)\}]+)[\]\)\}]")
_BAD_TRITON3_API_RE = re.compile(r"\btl\.(?:math\.(?:expm1|log1p|exp2|rsqrt|round|tanh)|tanh|relu|logaddexp|sign)\b")
_INNER_DIM_NAMES = frozenset({"n", "v", "d", "h", "k", "c", "dim", "cols", "vocab", "hidden", "n_cols", "d_model"})
_BLOCK_REDUCTION_OPS = frozenset({"max", "sum", "min", "reduce", "argmax", "argmin"})
_SFU_TRANSCENDENTAL_OPS = frozenset(
    {"sigmoid", "exp", "exp2", "log", "log2", "sqrt", "rsqrt", "sin", "cos", "expm1", "log1p", "erf"}
)
_BROADCAST_PTR_HINTS = ("gate", "bias", "weight", "gamma", "beta", "scale", "alpha", "w_ptr", "g_ptr")
_ROW_INDEX_HINTS = (
    "stride_m",
    "stride_r",
    "stride_row",
    "stride_xm",
    "stride_ym",
    "row",
    "pid_m",
    "pid_r",
    "base_row",
)
_FASTPATH_CONSTEXPR_NAMES = frozenset(
    {"need_aux", "masked", "has_tail", "exact", "is_contiguous", "save_aux", "return_aux", "use_mask"}
)
_HOST_OVERHEAD_CALL_NAMES = frozenset({"broadcast_shapes", "broadcast_to", "next_power_of_2", "contiguous"})
_SCALAR_INV_DENOM_HINTS = ("temp", "temperature", "tau", "eps", "scale", "denom", "sigma", "std")
_XML_SPILLS_RE = re.compile(r"(?:n_?spills|register_spills)\s*=\s*['\"]?(\d+)['\"]?", re.IGNORECASE)
_XML_VEC4_RE = re.compile(r"vec4(?:_load)?_ratio\s*=\s*['\"]?([0-9]+(?:\.[0-9]+)?)['\"]?", re.IGNORECASE)
_XML_REGS_RE = re.compile(r"(?:n_?regs|registers)\s*=\s*['\"]?(\d+)['\"]?", re.IGNORECASE)
_XML_OCC_RE = re.compile(r"(?:theoretical_)?occupancy\s*=\s*['\"]?([0-9]+(?:\.[0-9]+)?)['\"]?", re.IGNORECASE)
_XML_SMEM_RE = re.compile(r"shared_bytes\s*=\s*['\"]?(\d+)['\"]?", re.IGNORECASE)
_XML_WGMMA_RE = re.compile(r"\bwgmma(?:_count)?\s*=\s*['\"]?(\d+)['\"]?", re.IGNORECASE)
_XML_MMA_SYNC_RE = re.compile(r"\bmma(?:_sync)?(?:_count)?\s*=\s*['\"]?(\d+)['\"]?", re.IGNORECASE)
_XML_CAND_MS_RE = re.compile(r"(?:cand|candidate)_ms\s*=\s*['\"]?([0-9]+(?:\.[0-9]+)?)['\"]?", re.IGNORECASE)
_XML_COMP_MS_RE = re.compile(r"(?:comp|compile|baseline)_ms\s*=\s*['\"]?([0-9]+(?:\.[0-9]+)?)['\"]?", re.IGNORECASE)


def _extract_attr_or_key(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj and obj[name] is not None:
                return obj[name]
        else:
            val = getattr(obj, name, None)
            if val is not None:
                return val
    return default


def _extract_occupancy_float(val: Any) -> float | None:
    if isinstance(val, Mapping):
        for k in ("theoretical_occupancy", "occupancy", "achieved_occupancy"):
            sub = val.get(k)
            if isinstance(sub, (int, float)):
                return float(sub)
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            return None
    return None


def _normalize_eval_info(eval_dict_or_obj: Any) -> dict[str, Any]:
    """Normalize dict (CUDAZygotePool) or EvaluationResult into a uniform telemetry dict."""
    if eval_dict_or_obj is None:
        return {
            "passed": False,
            "speedup": 0.0,
            "cand_ms": None,
            "comp_ms": None,
            "n_spills": 0,
            "vec4_load_ratio": None,
            "has_vec4_metric": False,
            "n_regs_max": 0,
            "min_occupancy": None,
            "max_shared_bytes": 0,
            "wgmma_count": 0,
            "mma_sync_count": 0,
            "has_wgmma_metric": False,
            "n_compiled_kernels": 0,
            "triton_executed": True,
            "ast_passed": True,
            "error": "missing_eval_result",
        }

    is_map = isinstance(eval_dict_or_obj, Mapping)
    if is_map:
        raw = eval_dict_or_obj
        if "passed" in raw:
            passed = bool(raw["passed"])
        elif "passed_parity" in raw:
            passed = bool(raw["passed_parity"])
        else:
            passed = bool(
                raw.get("ast_passed")
                and raw.get("correctness_passed")
                and raw.get("triton_executed", True)
                and not raw.get("crashed")
            )
    else:
        raw = {}
        passed = bool(_extract_attr_or_key(eval_dict_or_obj, "passed_parity", "passed", default=False))

    cand_ms = _extract_attr_or_key(eval_dict_or_obj, "cand_ms", "candidate_ms", default=None)
    comp_ms = _extract_attr_or_key(eval_dict_or_obj, "comp_ms", "compile_ms", default=None)
    if is_map:
        ct = raw.get("candidate_timing") if isinstance(raw.get("candidate_timing"), Mapping) else {}
        bt = raw.get("compile_timing") if isinstance(raw.get("compile_timing"), Mapping) else {}
        t2 = raw.get("tier2") if isinstance(raw.get("tier2"), Mapping) else {}
        if cand_ms is None:
            cand_ms = ct.get("median_ms", t2.get("cand_median_ms"))
        if comp_ms is None:
            comp_ms = bt.get("median_ms", t2.get("baseline_median_ms"))
    cand_ms_f = float(cand_ms) if (cand_ms is not None and float(cand_ms) > 0.0) else None
    comp_ms_f = float(comp_ms) if (comp_ms is not None and float(comp_ms) > 0.0) else None

    speedup = float(_extract_attr_or_key(eval_dict_or_obj, "speedup", "speedup_vs_compile", default=0.0) or 0.0)
    if speedup <= 0.0 and passed and cand_ms_f and comp_ms_f:
        speedup = comp_ms_f / cand_ms_f

    kms = _extract_attr_or_key(eval_dict_or_obj, "kernels_metadata", default=None)
    if not isinstance(kms, Sequence) or isinstance(kms, (str, bytes)):
        kms = []
    if is_map and not kms and isinstance(raw.get("tier2"), Mapping):
        t2_kms = raw["tier2"].get("kernels_metadata")
        if isinstance(t2_kms, Sequence) and not isinstance(t2_kms, (str, bytes)):
            kms = t2_kms
    if not kms:
        rvs = _extract_attr_or_key(eval_dict_or_obj, "raw_verify_summary", default=None)
        if isinstance(rvs, Mapping):
            rvs_kms = rvs.get("kernels_metadata")
            if isinstance(rvs_kms, Sequence) and not isinstance(rvs_kms, (str, bytes)):
                kms = rvs_kms

    n_compiled_kernels = len(kms)
    n_regs_max = int(_extract_attr_or_key(eval_dict_or_obj, "n_regs_max", default=0) or 0)
    min_occupancy: float | None = None
    max_shared_bytes = int(_extract_attr_or_key(eval_dict_or_obj, "max_shared_bytes", "shared_bytes", default=0) or 0)
    raw_occ = _extract_attr_or_key(
        eval_dict_or_obj, "min_occupancy", "theoretical_occupancy", "occupancy", default=None
    )
    min_occupancy = _extract_occupancy_float(raw_occ)
    raw_wgmma = _extract_attr_or_key(eval_dict_or_obj, "wgmma_count", default=None)
    raw_mma = _extract_attr_or_key(eval_dict_or_obj, "mma_sync_count", default=None)
    wgmma_count = int(raw_wgmma) if raw_wgmma is not None else 0
    mma_sync_count = int(raw_mma) if raw_mma is not None else 0
    has_wgmma_metric = (raw_wgmma is not None) or (raw_mma is not None)
    if kms:
        n_spills = sum(int(km.get("n_spills", 0) or 0) for km in kms if isinstance(km, Mapping))
        regs_list = [int(km.get("n_regs", 0) or 0) for km in kms if isinstance(km, Mapping)]
        if regs_list:
            n_regs_max = max(n_regs_max, max(regs_list))
        smem_list = [int(km.get("shared_bytes", km.get("shared", 0)) or 0) for km in kms if isinstance(km, Mapping)]
        if smem_list:
            max_shared_bytes = max(max_shared_bytes, max(smem_list))
        occ_list = [
            occ_v
            for km in kms
            if isinstance(km, Mapping)
            for occ_v in (_extract_occupancy_float(km.get("theoretical_occupancy", km.get("occupancy"))),)
            if occ_v is not None
        ]
        if occ_list:
            min_occupancy = min(occ_list) if min_occupancy is None else min(min_occupancy, min(occ_list))
        wgmma_vals = [
            int((km.get("ptx") or {}).get("wgmma_count", km.get("wgmma_count", 0)) or 0)
            for km in kms
            if isinstance(km, Mapping)
            and ((isinstance(km.get("ptx"), Mapping) and "wgmma_count" in km["ptx"]) or "wgmma_count" in km)
        ]
        if wgmma_vals:
            wgmma_count = max(wgmma_count, sum(wgmma_vals))
            has_wgmma_metric = True
        mma_vals = [
            int((km.get("ptx") or {}).get("mma_sync_count", km.get("mma_sync_count", 0)) or 0)
            for km in kms
            if isinstance(km, Mapping)
            and ((isinstance(km.get("ptx"), Mapping) and "mma_sync_count" in km["ptx"]) or "mma_sync_count" in km)
        ]
        if mma_vals:
            mma_sync_count = max(mma_sync_count, sum(mma_vals))
            has_wgmma_metric = True
        vec_vals = [
            float((km.get("ptx") or {}).get("vec4_load_ratio", 0.0) or 0.0)
            for km in kms
            if isinstance(km, Mapping) and isinstance(km.get("ptx"), Mapping)
        ]
        if vec_vals:
            vec4_ratio: float | None = min(vec_vals)
            has_vec4 = True
        else:
            raw_v4 = _extract_attr_or_key(eval_dict_or_obj, "vec4_load_ratio", default=None)
            vec4_ratio = float(raw_v4) if raw_v4 is not None else None
            has_vec4 = raw_v4 is not None
    else:
        n_spills = int(_extract_attr_or_key(eval_dict_or_obj, "n_spills", "spills", default=0) or 0)
        raw_v4 = _extract_attr_or_key(eval_dict_or_obj, "vec4_load_ratio", default=None)
        if raw_v4 is not None and (is_map or float(raw_v4) > 0.0 or (passed and cand_ms_f is not None)):
            vec4_ratio = float(raw_v4)
            has_vec4 = True
        else:
            vec4_ratio = None
            has_vec4 = False

    diag_xml_raw = str(_extract_attr_or_key(eval_dict_or_obj, "diagnostic_xml", default="") or "")
    if diag_xml_raw:
        if n_spills == 0:
            m_sp = _XML_SPILLS_RE.findall(diag_xml_raw)
            if m_sp:
                n_spills = max(int(x) for x in m_sp)
        if not has_vec4:
            m_v4 = _XML_VEC4_RE.findall(diag_xml_raw)
            if m_v4:
                vec4_ratio = min(float(x) for x in m_v4)
                has_vec4 = True
        if n_regs_max == 0:
            m_rg = _XML_REGS_RE.findall(diag_xml_raw)
            if m_rg:
                n_regs_max = max(int(x) for x in m_rg)
        if min_occupancy is None:
            m_oc = _XML_OCC_RE.findall(diag_xml_raw)
            if m_oc:
                min_occupancy = min(float(x) for x in m_oc)
        if max_shared_bytes == 0:
            m_sm = _XML_SMEM_RE.findall(diag_xml_raw)
            if m_sm:
                max_shared_bytes = max(int(x) for x in m_sm)
        if not has_wgmma_metric:
            m_wg = _XML_WGMMA_RE.findall(diag_xml_raw)
            if m_wg:
                wgmma_count = sum(int(x) for x in m_wg)
                has_wgmma_metric = True
            m_mm = _XML_MMA_SYNC_RE.findall(diag_xml_raw)
            if m_mm:
                mma_sync_count = sum(int(x) for x in m_mm)
                has_wgmma_metric = True
        if cand_ms_f is None:
            m_cm = _XML_CAND_MS_RE.search(diag_xml_raw)
            if m_cm and float(m_cm.group(1)) > 0.0:
                cand_ms_f = float(m_cm.group(1))
        if comp_ms_f is None:
            m_bm = _XML_COMP_MS_RE.search(diag_xml_raw)
            if m_bm and float(m_bm.group(1)) > 0.0:
                comp_ms_f = float(m_bm.group(1))

    no_triton = bool(_extract_attr_or_key(eval_dict_or_obj, "no_triton_kernel_executed", default=False))
    triton_exec_raw = _extract_attr_or_key(eval_dict_or_obj, "triton_executed", default=None)
    triton_executed = (not no_triton) and (True if triton_exec_raw is None else bool(triton_exec_raw))

    ast_passed_raw = _extract_attr_or_key(eval_dict_or_obj, "ast_passed", default=None)
    failed_tier = _extract_attr_or_key(eval_dict_or_obj, "failed_tier", default=None)
    ast_passed = (failed_tier != 0) and (True if ast_passed_raw is None else bool(ast_passed_raw))

    err = str(_extract_attr_or_key(eval_dict_or_obj, "error", "failure_boundary", default="") or "").strip()
    if not err and not passed:
        diag_xml = str(_extract_attr_or_key(eval_dict_or_obj, "diagnostic_xml", default="") or "")
        if not ast_passed:
            viols = []
            if is_map:
                ast_res = raw.get("ast_result") or raw.get("tier0") or {}
                if isinstance(ast_res, Mapping):
                    viols = list(ast_res.get("violations") or [])[:2]
            err = f"ast_violation: {viols}" if viols else "ast_violation"
        elif not triton_executed:
            err = "no_triton_kernel_executed"
        elif is_map and raw.get("case_reports"):
            fails = [
                c.get("error") or f"max_abs={c.get('max_abs')}"
                for c in (raw.get("case_reports") or [])
                if isinstance(c, Mapping) and not c.get("passed")
            ]
            err = "parity_fail: " + "; ".join(str(x) for x in fails[:2])
        elif diag_xml:
            clean_xml = re.sub(r"<[^>]+>", " ", diag_xml)
            err = " ".join(clean_xml.split())[:180]
        else:
            err = "verification_failed"

    return {
        "passed": passed,
        "speedup": speedup,
        "cand_ms": cand_ms_f,
        "comp_ms": comp_ms_f,
        "n_spills": n_spills,
        "vec4_load_ratio": vec4_ratio,
        "has_vec4_metric": has_vec4,
        "n_regs_max": n_regs_max,
        "min_occupancy": min_occupancy,
        "max_shared_bytes": max_shared_bytes,
        "wgmma_count": wgmma_count,
        "mma_sync_count": mma_sync_count,
        "has_wgmma_metric": has_wgmma_metric,
        "n_compiled_kernels": n_compiled_kernels,
        "triton_executed": triton_executed,
        "ast_passed": ast_passed,
        "error": err[:220],
    }


def _decorator_name(dec: ast.AST) -> str:
    node = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(node, ast.Attribute):
        return f"{_decorator_name(node.value)}.{node.attr}".lstrip(".")
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _attr_chain(node: ast.AST) -> list[str]:
    parts: list[str] = []
    cur: ast.AST | None = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _is_constexpr_annotation(ann: ast.AST | None, tl_aliases: set[str]) -> bool:
    if ann is None:
        return False
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        parts = [p.strip() for p in ann.value.strip().split(".") if p.strip()]
    else:
        parts = _attr_chain(ann)
    return (len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "constexpr") or parts in (
        ["constexpr"],
        ["triton", "language", "constexpr"],
    )


def _is_constexpr_call(val: ast.AST | None, tl_aliases: set[str]) -> bool:
    if not isinstance(val, ast.Call):
        return False
    parts = _attr_chain(val.func)
    return (len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "constexpr") or parts in (
        ["constexpr"],
        ["triton", "language", "constexpr"],
    )


def _collect_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _collect_target_names(target.value, out)


def _collect_local_bindings(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    locals_set: set[str] = set()
    for arg in (
        list(fn_node.args.posonlyargs)
        + list(fn_node.args.args)
        + list(fn_node.args.kwonlyargs)
        + ([fn_node.args.vararg] if fn_node.args.vararg else [])
        + ([fn_node.args.kwarg] if fn_node.args.kwarg else [])
    ):
        locals_set.add(arg.arg)
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Assign):
            for tgt in sub.targets:
                _collect_target_names(tgt, locals_set)
        elif isinstance(sub, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
            _collect_target_names(sub.target, locals_set)
        elif isinstance(sub, (ast.With, ast.AsyncWith)):
            for item in sub.items:
                if item.optional_vars is not None:
                    _collect_target_names(item.optional_vars, locals_set)
        elif isinstance(sub, ast.ExceptHandler) and sub.name:
            locals_set.add(sub.name)
        elif isinstance(sub, ast.comprehension):
            _collect_target_names(sub.target, locals_set)
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            for alias in sub.names:
                locals_set.add(alias.asname or alias.name.split(".")[0])
    return locals_set


def inspect_triton_ast(code: str) -> dict[str, Any]:
    """Static AST inspection of candidate Triton kernel source."""
    info: dict[str, Any] = {
        "empty": not bool(code and code.strip()),
        "syntax_ok": False,
        "syntax_error": "",
        "likely_truncated": False,
        "has_model_new": False,
        "jit_funcs": [],
        "n_jit_funcs": 0,
        "n_launches": 0,
        "has_autotune": False,
        "has_multiple_of": False,
        "do_not_specialize_args": [],
        "has_python_collapse_loop": False,
        "fwd_reduction_loops": 0,
        "uses_tl_dot": False,
        "bad_triton3_apis": [],
        "bad_tl_clamp_calls": [],
        "non_constexpr_jit_globals": [],
        "in_loop_reduction_ops": [],
        "has_unamortized_broadcast_sfu": False,
        "broadcast_sfu_ops": [],
        "host_wrapper_overhead_ops": [],
        "has_scalar_inv_recompute": False,
        "has_fastpath_constexpr": False,
    }
    if info["empty"]:
        info["likely_truncated"] = True
        return info

    info["has_multiple_of"] = ("multiple_of" in code) or ("max_contiguous" in code)
    info["has_autotune"] = ("triton.autotune" in code) or ("@autotune" in code)
    info["uses_tl_dot"] = "tl.dot(" in code
    info["bad_triton3_apis"] = sorted(set(_BAD_TRITON3_API_RE.findall(code)))

    dns_args: list[str] = []
    for m in _DO_NOT_SPEC_RE.finditer(code):
        for tok in re.findall(r"['\"]([A-Za-z0-9_]+)['\"]", m.group(1)):
            if tok not in dns_args:
                dns_args.append(tok)

    lines = code.splitlines()
    try:
        tree = ast.parse(code)
        info["syntax_ok"] = True
    except SyntaxError as exc:
        info["syntax_error"] = f"SyntaxError at line {exc.lineno}: {exc.msg}"
        msg_l = (exc.msg or "").lower()
        near_eof = (exc.lineno or 0) >= max(1, len(lines) - 2)
        if near_eof or any(k in msg_l for k in ("eof", "never closed", "unterminated", "expected an indented")):
            info["likely_truncated"] = True
        info["do_not_specialize_args"] = dns_args
        return info

    tl_aliases: set[str] = {"tl"}
    non_constexpr_globals: set[str] = set()
    constexpr_globals: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name == "triton.language" and alias.asname:
                    tl_aliases.add(alias.asname)
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.module == "triton":
                for alias in stmt.names:
                    if alias.name == "language":
                        tl_aliases.add(alias.asname or "language")
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            gname = stmt.target.id
            if not gname.startswith("__"):
                if _is_constexpr_annotation(stmt.annotation, tl_aliases) or _is_constexpr_call(stmt.value, tl_aliases):
                    constexpr_globals.add(gname)
                    non_constexpr_globals.discard(gname)
                else:
                    non_constexpr_globals.add(gname)
        elif isinstance(stmt, ast.Assign):
            is_ce = _is_constexpr_call(stmt.value, tl_aliases)
            names: set[str] = set()
            for tgt in stmt.targets:
                _collect_target_names(tgt, names)
            for gname in names:
                if gname.startswith("__"):
                    continue
                if is_ce:
                    constexpr_globals.add(gname)
                    non_constexpr_globals.discard(gname)
                elif gname not in constexpr_globals:
                    non_constexpr_globals.add(gname)

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ModelNew":
            info["has_model_new"] = True

    jit_func_names: list[str] = []
    fwd_red_loops = 0
    n_launches = 0
    has_collapse_loop = False
    bad_tl_clamp_calls: list[str] = []
    non_constexpr_jit_globals: list[str] = []
    in_loop_reduction_ops: set[str] = set()
    broadcast_sfu_ops: set[str] = set()
    has_unamortized_broadcast_sfu = False
    host_wrapper_overhead_ops: set[str] = set()
    has_scalar_inv_recompute = False
    has_fastpath_constexpr = False
    single_row_launched_kernels: set[str] = set()
    jit_nodes: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

    def _is_tl_op_call(call: ast.Call, names: frozenset[str]) -> str | None:
        parts = _attr_chain(call.func)
        if len(parts) == 2 and parts[0] in tl_aliases and parts[1] in names:
            return f"tl.{parts[1]}"
        if len(parts) == 3 and parts[0] == "triton" and parts[1] == "language" and parts[2] in names:
            return f"tl.{parts[2]}"
        if len(parts) >= 3 and parts[-2] == "libdevice" and parts[-1] in names:
            return f"libdevice.{parts[-1]}"
        return None

    def _expr_has_scalar_inv_denom(expr: ast.AST) -> bool:
        txt = ast.unparse(expr).lower()
        return any(h in txt for h in _SCALAR_INV_DENOM_HINTS)

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        dec_names = [_decorator_name(d) for d in node.decorator_list]
        is_jit = any(dn.endswith("jit") or dn == "triton.jit" for dn in dec_names)

        if is_jit:
            jit_nodes.append(node)
            jit_func_names.append(node.name)
            for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                if arg.arg.lower() in _FASTPATH_CONSTEXPR_NAMES and _is_constexpr_annotation(
                    arg.annotation, tl_aliases
                ):
                    has_fastpath_constexpr = True
            for d in node.decorator_list:
                if isinstance(d, ast.Call):
                    for kw in d.keywords:
                        if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                            for elt in kw.value.elts:
                                if (
                                    isinstance(elt, ast.Constant)
                                    and isinstance(elt.value, str)
                                    and elt.value not in dns_args
                                ):
                                    dns_args.append(elt.value)
            local_bindings = _collect_local_bindings(node)
            for body_stmt in node.body:
                for sub in ast.walk(body_stmt):
                    if isinstance(sub, ast.Call):
                        parts = _attr_chain(sub.func)
                        is_tl_clamp = (
                            len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "clamp"
                        ) or parts == ["triton", "language", "clamp"]
                        if is_tl_clamp:
                            has_star = any(isinstance(a, ast.Starred) for a in sub.args) or any(
                                kw.arg is None for kw in sub.keywords
                            )
                            if not has_star and (len(sub.args) + len(sub.keywords)) < 3:
                                call_s = ast.unparse(sub)
                                if call_s not in bad_tl_clamp_calls:
                                    bad_tl_clamp_calls.append(call_s)
                    elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
                        if _expr_has_scalar_inv_denom(sub.right):
                            has_scalar_inv_recompute = True
                    elif (
                        isinstance(sub, ast.Name)
                        and isinstance(sub.ctx, ast.Load)
                        and sub.id in non_constexpr_globals
                        and sub.id not in local_bindings
                        and sub.id not in non_constexpr_jit_globals
                    ):
                        non_constexpr_jit_globals.append(sub.id)
            for_nodes = [sub for sub in ast.walk(node) if isinstance(sub, ast.For)]
            for fn_loop in for_nodes:
                if "range(" in ast.unparse(fn_loop.iter):
                    for loop_sub in ast.walk(fn_loop):
                        if isinstance(loop_sub, ast.Call):
                            red_op = _is_tl_op_call(loop_sub, _BLOCK_REDUCTION_OPS)
                            if red_op is not None:
                                in_loop_reduction_ops.add(red_op)
            is_bwd = ("bwd" in node.name.lower()) or ("backward" in node.name.lower())
            if not is_bwd:
                loop_cnt = sum(1 for fn in for_nodes if "range(" in ast.unparse(fn.iter))
                fwd_red_loops = max(fwd_red_loops, loop_cnt)
        else:
            is_init = node.name == "__init__"
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Subscript):
                    n_launches += 1
                    k_name = sub.func.value.id if isinstance(sub.func.value, ast.Name) else ""
                    for kw in sub.keywords:
                        if (
                            kw.arg in ("BLOCK_M", "BM", "ROWS")
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value == 1
                            and k_name
                        ):
                            single_row_launched_kernels.add(k_name)
                elif isinstance(sub, ast.Call) and not is_init:
                    c_parts = _attr_chain(sub.func)
                    if c_parts and c_parts[-1] in _HOST_OVERHEAD_CALL_NAMES:
                        host_wrapper_overhead_ops.add(c_parts[-1])
                elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div) and not is_init:
                    if _expr_has_scalar_inv_denom(sub.right):
                        has_scalar_inv_recompute = True
            fname_l = node.name.lower()
            if any(k in fname_l for k in ("collapse_dim", "flatten_dim", "merge_dim", "broadcast_stride")):
                has_collapse_loop = True
            else:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.For) and any(
                        k in ast.unparse(sub.iter).lower() for k in ("shape", "stride", "ndim")
                    ):
                        has_collapse_loop = True
                        break

    # Detect unamortized 1D broadcast/gate SFU recomputation per row (e.g. BLOCK_M=1 without ROWS=16 strip loop).
    for jnode in jit_nodes:
        j_uses_dot = any(
            isinstance(sub, ast.Call) and _is_tl_op_call(sub, frozenset({"dot"})) is not None
            for sub in ast.walk(jnode)
        )
        if j_uses_dot:
            continue
        kernel_sfu: set[str] = set()
        has_row_store_loop = False
        has_row_strided_load = False
        has_1d_broadcast_load = False
        for sub in ast.walk(jnode):
            if isinstance(sub, ast.Call):
                sfu_op = _is_tl_op_call(sub, _SFU_TRANSCENDENTAL_OPS)
                if sfu_op is not None:
                    kernel_sfu.add(sfu_op)
                if _is_tl_op_call(sub, frozenset({"load"})) is not None:
                    ptr_node = (
                        sub.args[0]
                        if sub.args
                        else next((kw.value for kw in sub.keywords if kw.arg == "pointer"), None)
                    )
                    if ptr_node is not None:
                        ptr_txt = ast.unparse(ptr_node).lower()
                        looks_row_strided = ("*" in ptr_txt) or any(h in ptr_txt for h in _ROW_INDEX_HINTS)
                        looks_bcast_ptr = any(h in ptr_txt for h in _BROADCAST_PTR_HINTS)
                        if looks_row_strided:
                            has_row_strided_load = True
                        if (not looks_row_strided) or (
                            looks_bcast_ptr and not any(h in ptr_txt for h in ("stride_m", "stride_r", "stride_row"))
                        ):
                            has_1d_broadcast_load = True
            elif isinstance(sub, ast.For):
                for loop_sub in ast.walk(sub):
                    if isinstance(loop_sub, ast.Call) and _is_tl_op_call(loop_sub, frozenset({"store"})) is not None:
                        has_row_store_loop = True
                        break
        if (
            kernel_sfu
            and not has_row_store_loop
            and ((has_row_strided_load and has_1d_broadcast_load) or (jnode.name in single_row_launched_kernels))
        ):
            has_unamortized_broadcast_sfu = True
            broadcast_sfu_ops.update(kernel_sfu)

    info["jit_funcs"] = jit_func_names
    info["n_jit_funcs"] = len(jit_func_names)
    info["n_launches"] = n_launches
    info["do_not_specialize_args"] = dns_args
    info["has_python_collapse_loop"] = has_collapse_loop
    info["fwd_reduction_loops"] = fwd_red_loops
    info["bad_tl_clamp_calls"] = bad_tl_clamp_calls
    info["non_constexpr_jit_globals"] = sorted(non_constexpr_jit_globals)
    info["in_loop_reduction_ops"] = sorted(in_loop_reduction_ops)
    info["has_unamortized_broadcast_sfu"] = has_unamortized_broadcast_sfu
    info["broadcast_sfu_ops"] = sorted(broadcast_sfu_ops)
    info["host_wrapper_overhead_ops"] = sorted(host_wrapper_overhead_ops)
    info["has_scalar_inv_recompute"] = has_scalar_inv_recompute
    info["has_fastpath_constexpr"] = has_fastpath_constexpr
    return info


def diagnose_kernel_deterministic(
    code: str,
    eval_dict_or_obj: Any,
    *,
    target_arch: str = "SM90",
) -> str:
    """Pure deterministic ($0 LLM) hardware + AST diagnosis returning 1-4 actionable bullets."""
    ev = _normalize_eval_info(eval_dict_or_obj)
    ast_info = inspect_triton_ast(code or "")
    vec4_val = ev["vec4_load_ratio"]
    vec4_str = f"{vec4_val:.2f}" if vec4_val is not None else "N/A"
    timing_str = (
        f" (cand={ev['cand_ms']:.4f}ms vs compile={ev['comp_ms']:.4f}ms)"
        if (ev["cand_ms"] is not None and ev["comp_ms"] is not None)
        else ""
    )
    regs_str = f" | max_regs={ev['n_regs_max']}" if ev["n_regs_max"] > 0 else ""
    occ_str = f" | occ={ev['min_occupancy']:.2f}" if ev["min_occupancy"] is not None else ""
    smem_str = f" | smem={ev['max_shared_bytes']}B" if ev["max_shared_bytes"] > 0 else ""
    wgmma_str = f" | wgmma={ev['wgmma_count']}" if (ast_info["uses_tl_dot"] and ev["has_wgmma_metric"]) else ""

    bullets: list[str] = []
    if not ev["passed"]:
        header = f"STATUS: FAILED | speedup=0.0000x | spills={ev['n_spills']} | error={ev['error']}"
        if ast_info["empty"]:
            bullets.append(
                "- EMPTY/MISSING CODE: No Python kernel block extracted. Emit a complete standalone "
                "`class ModelNew(nn.Module)` backed by `@triton.jit` inside a single ```python ... ``` fence."
            )
        elif not ast_info["syntax_ok"]:
            if ast_info["likely_truncated"]:
                bullets.append(
                    f"- TRUNCATED / SYNTAX ERROR ({ast_info['syntax_error']}): Generation cut off before closing "
                    "the module. Keep reasoning concise (<220 tokens) and emit a complete `class ModelNew`."
                )
            else:
                bullets.append(
                    f"- SYNTAX ERROR ({ast_info['syntax_error']}): Fix the Python/Triton syntax error so "
                    "`class ModelNew` compiles cleanly."
                )
        elif not ast_info["has_model_new"]:
            bullets.append(
                "- MISSING `class ModelNew`: Define `class ModelNew(nn.Module)` matching the reference signature."
            )
        elif not ev["ast_passed"] or "ast_" in ev["error"].lower() or "failed_tier=0" in ev["error"].lower():
            bullets.append(
                f"- AST GATE VIOLATION ({ev['error']}): Remove forbidden eager PyTorch fallbacks, ensure "
                "`BLOCK_M >= 64` for `tl.dot` autotune configs on Hopper/Blackwell, and launch `@triton.jit` directly."
            )
        elif not ev["triton_executed"] or "no_triton" in ev["error"].lower():
            bullets.append(
                "- NO TRITON KERNEL EXECUTED: `ModelNew.forward` fell back to PyTorch eager ops. Launch your "
                "`@triton.jit` kernel via `kernel[grid](...)` for the core computation."
            )
        else:
            bullets.append(
                f"- PARITY / RUNTIME FAILURE ({ev['error']}): Verify fp32 accumulation, out-of-bounds masking "
                "(`other=0.0` or `-float('inf')` for max), exact broadcasting/strides, and output dtype."
            )
        if "conflicting meta-parameter" in ev["error"].lower():
            bullets.append(
                "- CONFLICTING `@triton.autotune` META-PARAMETER: Remove autotuned `BLOCK_*` kwargs from the "
                "kernel launch call `kernel[grid](...)`; `@triton.autotune` injects those kwargs automatically."
            )
        if ast_info["bad_triton3_apis"]:
            bullets.append(
                f"- INVALID TRITON 3.x API ({ast_info['bad_triton3_apis']}): Replace `tl.math.expm1`/`tl.math.log1p` "
                "with `tl.extra.cuda.libdevice.expm1`/`log1p`, `tl.math.exp2` with `tl.exp2`, `tl.math.rsqrt` with "
                "`tl.rsqrt`, `tl.math.round` with `tl.extra.cuda.libdevice.rint` (or `tl.where(x>=0, tl.floor(x+0.5), "
                "-tl.floor(-x+0.5))`), `tl.sign(x)` with `tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))`, "
                "`tl.logaddexp(a, b)` with `m = tl.maximum(a, b); m + tl.extra.cuda.libdevice.log1p("
                "tl.exp(-tl.abs(a - b)))`, `tl.tanh` with `2.0 * tl.sigmoid(2.0 * x) - 1.0`, and `tl.relu` with "
                "`tl.maximum(x, 0.0)`."
            )
        if ast_info["bad_tl_clamp_calls"]:
            bullets.append(
                f"- INVALID 2-ARG `tl.clamp` ({ast_info['bad_tl_clamp_calls'][:2]}): Triton 3.x `tl.clamp(x, min, max)` "
                "requires all 3 arguments; use `tl.maximum(x, a)` for lower-bound clamping or `tl.minimum(x, b)` for "
                "upper-bound clamping."
            )
        if ast_info["non_constexpr_jit_globals"]:
            bullets.append(
                f"- NON-CONSTEXPR MODULE GLOBAL IN `@triton.jit` ({ast_info['non_constexpr_jit_globals']}): "
                "Pass constants as `: tl.constexpr` kernel parameters or define them with `tl.constexpr(...)` "
                "instead of referencing plain module globals inside `@triton.jit`."
            )
        if ast_info["do_not_specialize_args"]:
            bullets.append(
                f"- VECTORIZATION HINT: Remove `do_not_specialize={ast_info['do_not_specialize_args']}` on the "
                "contiguous inner dim and use `tl.multiple_of` / power-of-2 BLOCK sizes for 128-bit vectorized loads."
            )
        return header + "\n" + "\n".join(bullets[:4])

    header = (
        f"STATUS: PASS | speedup={ev['speedup']:.4f}x vs torch.compile{timing_str} "
        f"| spills={ev['n_spills']} | vec4_load_ratio={vec4_str}{regs_str}{occ_str}{smem_str}{wgmma_str}"
    )

    if ev["n_spills"] > 0:
        bullets.append(
            f"- REGISTER SPILLS (n_spills={ev['n_spills']}{regs_str}): Reduce tile sizes (BLOCK_N/BLOCK_M/BLOCK_V), "
            "lower `num_stages` to 2, adjust `num_warps` (4/8), or split live fp32 accumulators to hit 0 spills."
        )
    elif ev["n_regs_max"] >= 240:
        bullets.append(
            f"- HIGH REGISTER PRESSURE (max_regs={ev['n_regs_max']}{occ_str}): Shrink BLOCK tile size or `num_stages` "
            f"to cut register pressure and raise SM occupancy on {target_arch}."
        )
    elif (
        (not ast_info["uses_tl_dot"])
        and ev["speedup"] < 1.05
        and ((ev["min_occupancy"] is not None and ev["min_occupancy"] < 0.60) or ev["n_regs_max"] >= 64)
    ):
        bullets.append(
            f"- LOW OCCUPANCY / 2D TILE PRESSURE (max_regs={ev['n_regs_max']}{occ_str}{smem_str}): For memory-bound "
            "row/reduction/gating kernels, replace 2D `[BLOCK_R, BLOCK_D]` tiles with a 1D `BLOCK_D` row-loop "
            f"targeting `n_regs <= 32`, `smem = 0B`, and `occupancy -> 1.00` on {target_arch}."
        )

    if (
        ast_info["uses_tl_dot"]
        and target_arch.upper() in ("SM90", "SM100")
        and ev["has_wgmma_metric"]
        and ev["wgmma_count"] == 0
    ):
        bullets.append(
            f"- MISSING TENSOR CORE WGMMA (wgmma=0, mma_sync={ev['mma_sync_count']} on {target_arch}): "
            "`tl.dot` fell back to slow `mma.sync`; enforce `BLOCK_M >= 64`, `BLOCK_N >= 64`, `BLOCK_K >= 32`, "
            "and `num_warps >= 4` so Hopper/Blackwell emits `wgmma.mma_async` / `tcgen05`."
        )

    dns_args = ast_info["do_not_specialize_args"]
    dns_inner = [a for a in dns_args if a.lower() in _INNER_DIM_NAMES or len(a) == 1]
    low_vec4 = ev["has_vec4_metric"] and (vec4_val is not None) and (vec4_val < 0.25)
    if dns_inner or dns_args or low_vec4:
        parts = []
        if low_vec4:
            parts.append(f"vec4_load_ratio={vec4_val:.2f} < 0.25")
        if dns_args:
            parts.append(f"do_not_specialize={dns_args}")
        bullets.append(
            f"- VECTORIZATION BOTTLENECK ({', '.join(parts)}): Remove `do_not_specialize` on the contiguous "
            "inner dim and add `tl.multiple_of` / aligned power-of-2 BLOCK sizes for 128-bit vectorized loads."
        )

    if ast_info["in_loop_reduction_ops"]:
        bullets.append(
            f"- PER-LANE VECTOR REDUCTION AMORTIZATION (in-loop cross-warp {ast_info['in_loop_reduction_ops']}): "
            "Replace per-tile scalar `tl.max`/`tl.sum` cross-warp barriers inside the inner reduction loop with "
            "per-lane `[BLOCK]` vector accumulators (zero-sync elementwise `tl.maximum`/`tl.exp` updates inside the "
            "loop) plus a single cross-warp merge after the loop, paired with `eviction_policy='evict_last'` (Pass 1) "
            "/ `'evict_first'` (Pass 2)."
        )

    if ast_info["has_unamortized_broadcast_sfu"]:
        sfu_list = ", ".join(ast_info["broadcast_sfu_ops"][:3])
        bullets.append(
            f"- COLUMN-STRIP / MULTI-ROW CTA AMORTIZATION (1D broadcast SFU [{sfu_list}] recomputed per row): "
            "Assign each CTA a column strip that loads the 1D gate/broadcast tensor and computes transcendentals "
            "ONCE, then loops over `ROWS=16` rows per CTA (pure `ld -> fma -> st`) with `MASKED: tl.constexpr`."
        )

    if ev["cand_ms"] is not None and ev["cand_ms"] < 0.15:
        micro_findings: list[str] = []
        if ast_info["host_wrapper_overhead_ops"]:
            micro_findings.append(f"wrapper_ops={ast_info['host_wrapper_overhead_ops']}")
        if ast_info["has_scalar_inv_recompute"]:
            micro_findings.append("recomputed_scalar_inv")
        if not ast_info["has_fastpath_constexpr"]:
            micro_findings.append("missing_NEED_AUX_or_MASKED_constexpr")
        if micro_findings:
            bullets.append(
                f"- MICRO-KERNEL HOST OVERHEAD & ZERO-ALLOC FAST PATH "
                f"(cand={ev['cand_ms'] * 1000.0:.1f}us < 150us; {', '.join(micro_findings)}): "
                "Add a zero-alloc contiguous fast path in `ModelNew.forward` (bypassing `broadcast_shapes`/"
                "`broadcast_to`/`next_power_of_2` and aux buffer allocations during inference), precompute scalar "
                "inverses (e.g. `inv_temp = 1.0 / temp`) in `__init__`, and specialize `NEED_AUX: tl.constexpr` / "
                "`MASKED: tl.constexpr` fast paths."
            )

    if ast_info["fwd_reduction_loops"] >= 2:
        bullets.append(
            f"- MULTI-PASS REDUCTION DETECTED ({ast_info['fwd_reduction_loops']} inner range loops): Check if "
            "online rescaling (single-pass online softmax/moments or collapsed 2-pass LSE) can eliminate a full "
            "HBM read pass while preserving exact fp32 stability."
        )

    many_kernels = ast_info["n_jit_funcs"] >= 3 or ast_info["n_launches"] >= 3 or ev["n_compiled_kernels"] >= 3
    if many_kernels or ast_info["has_python_collapse_loop"]:
        detail = f"jit_defs={ast_info['n_jit_funcs']}, launches={ast_info['n_launches']}" + (
            ", python_dim_collapse_loop=True" if ast_info["has_python_collapse_loop"] else ""
        )
        bullets.append(
            f"- HOST LAUNCH / DIM-COLLAPSE OVERHEAD ({detail}): Fuse into 1-2 Triton kernels and add a fast "
            "contiguous path (avoiding Python shape/stride loops) to cut launch overhead and unlock vec4 loads."
        )

    if len(bullets) < 3 and not ast_info["has_autotune"]:
        dot_note = " (with BLOCK_M >= 64 for tl.dot Tensor Cores)" if ast_info["uses_tl_dot"] else ""
        bullets.append(
            f"- AUTOTUNE MISSING: Add a focused 3-4 config `@triton.autotune` over power-of-2 BLOCK sizes, "
            f"`num_warps` (4/8), and `num_stages` (2/3) targeting {target_arch}{dot_note} with 0 spills."
        )
    if len(bullets) < 3:
        if ev["speedup"] < 1.15:
            bullets.append(
                f"- MICROARCH GAP ({ev['speedup']:.3f}x vs torch.compile): Hoist scalar reciprocals/invariants "
                "outside inner loops, use `tl.multiple_of` for coalesced loads, and keep reductions in fp32."
            )
        else:
            bullets.append(
                f"- PUSH FURTHER ({ev['speedup']:.3f}x vs torch.compile): Explore multi-row CTA tiling, wider "
                "BLOCK_N/BLOCK_V, or removing remaining intermediate HBM writes while maintaining 0 spills."
            )

    return header + "\n" + "\n".join(bullets[:5])
