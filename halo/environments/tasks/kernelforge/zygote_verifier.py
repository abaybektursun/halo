"""Pre-warmed CUDA zygote pool, @triton.autotune bomb capper, L2-flushed 5-case verifier, and zero-ncu PTX/metadata extractor.

Formats <privileged_compiler_feedback> diagnostics directly from Triton CompiledKernel telemetry without ncu replay stalls.
"""

from __future__ import annotations

import ast
import concurrent.futures
import contextlib
import copy
import fcntl
import gc
import hashlib
import importlib.util
import inspect
import json
import logging
import math
import multiprocessing as mp
import os
import queue
import re
import select
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from halo.environments.tasks.kernelforge.search_space import (
    HARDWARE_SPECS,
    HardwareSpec,
    TargetHardware,
    compute_roofline_reward,
    resolve_hardware_spec,
    validate_kernel_ast,
)

logger = logging.getLogger(__name__)

# Extended silicon specs adding Blackwell SM100 (B200) and SM120 (RTX PRO 6000 / RTX 5090)
# without breaking upstream search_space.TargetHardware callers.
EXTENDED_HARDWARE_SPECS: dict[str, HardwareSpec] = {
    **HARDWARE_SPECS,
    "SM100": HardwareSpec(
        arch_key="SM100",  # type: ignore[arg-type]
        ptx_arch="sm100",
        device_name="NVIDIA B200",
        sm_count=148,
        max_threads_per_sm=2048,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        max_regs_per_sm=65536,
        max_regs_per_thread=255,
        reg_alloc_unit=256,
        max_shared_bytes_per_sm=233472,
        l2_cache_bytes=126 * 1024 * 1024,
        l2_flush_min_bytes=256 * 1024 * 1024,
        hbm_bw_gbps=8000.0,
        fp16_bf16_tc_tflops=2250.0,
        fp64_ratio=1.0 / 2.0,
        supports_wgmma=True,
        min_dot_bm=64,
    ),
    "SM120": HardwareSpec(
        arch_key="SM120",  # type: ignore[arg-type]
        ptx_arch="sm120",
        device_name="NVIDIA Blackwell RTX SM120",
        sm_count=170,
        max_threads_per_sm=1536,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
        max_regs_per_sm=65536,
        max_regs_per_thread=255,
        reg_alloc_unit=256,
        max_shared_bytes_per_sm=102400,
        l2_cache_bytes=96 * 1024 * 1024,
        l2_flush_min_bytes=160 * 1024 * 1024,
        hbm_bw_gbps=1792.0,
        fp16_bf16_tc_tflops=419.0,
        fp64_ratio=1.0 / 64.0,
        supports_wgmma=False,
        min_dot_bm=16,
    ),
}

SUPPORTED_VERIFIER_ARCHES: tuple[str, ...] = ("SM89", "SM90", "SM100", "SM120")


def resolve_verifier_hardware_spec(arch: str | tuple[int, int] | list[int]) -> HardwareSpec:
    """Resolve SM89, SM90, SM100 (Blackwell B200), and SM120 (Blackwell RTX) safely."""
    if isinstance(arch, (tuple, list)) and len(arch) == 2:
        major, minor = int(arch[0]), int(arch[1])
        if major == 10:
            key = "SM100"
        elif major == 12:
            key = "SM120"
        else:
            key = f"SM{major}{minor}"
    else:
        norm = str(arch).strip().upper().replace("_", "").replace("-", "").replace(" ", "")
        if norm in ("L40S", "ADA", "SM89"):
            key = "SM89"
        elif norm in ("H100", "H100!", "H200", "HOPPER", "SM90", "SM90A"):
            key = "SM90"
        elif norm in (
            "B100",
            "B200",
            "B300",
            "B300SXM",
            "GB200",
            "GB300",
            "BLACKWELL",
            "SM100",
            "SM100A",
            "SM103",
            "SM103A",
        ):
            key = "SM100"
        elif norm in ("RTX5090", "RTXPRO6000", "G4", "SM120", "SM120A", "SM121", "SM121A"):
            key = "SM120"
        else:
            key = norm
    if key in EXTENDED_HARDWARE_SPECS:
        return EXTENDED_HARDWARE_SPECS[key]
    return resolve_hardware_spec(arch)


def _ast_compat_arch(arch_key: str) -> TargetHardware:
    """Map Blackwell SM120 to SM90 when invoking search_space helpers expecting SM89|SM90|SM100."""
    hw = resolve_verifier_hardware_spec(arch_key)
    if hw.arch_key == "SM120":
        return "SM90"
    return hw.arch_key  # type: ignore[return-value]


@dataclass
class AutotuneBombReport:
    """Summary of pre-JIT @triton.autotune pruning and invalid-config removal."""

    original_configs: int
    kept_configs: int
    dropped_invalid_configs: int
    was_capped: bool
    dropped_reasons: list[str] = field(default_factory=list)
    used_runtime_capper: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _ParsedTritonConfig:
    kwargs_dict: dict[str, int]
    num_warps: int
    num_stages: int
    num_ctas: int
    extra_kw: dict[str, Any]
    ast_node: ast.expr | None = None


def _is_pow2(val: int) -> bool:
    return val > 0 and (val & (val - 1)) == 0


def _score_and_filter_config(
    cfg: _ParsedTritonConfig,
    hw: HardwareSpec,
    uses_tl_dot: bool,
    elem_bytes: int = 2,
) -> tuple[bool, float, str]:
    if cfg.num_warps not in (1, 2, 4, 8, 16, 32):
        return False, -1e9, f"invalid num_warps={cfg.num_warps}"
    if not (1 <= cfg.num_stages <= 7):
        return False, -1e9, f"invalid num_stages={cfg.num_stages}"
    if cfg.num_ctas not in (1, 2, 4):
        return False, -1e9, f"invalid num_ctas={cfg.num_ctas}"

    bm = cfg.kwargs_dict.get("BLOCK_M") or cfg.kwargs_dict.get("BM")
    bn = cfg.kwargs_dict.get("BLOCK_N") or cfg.kwargs_dict.get("BN")
    bk = cfg.kwargs_dict.get("BLOCK_K") or cfg.kwargs_dict.get("BK")
    bs = cfg.kwargs_dict.get("BLOCK_SIZE")

    for name, val in cfg.kwargs_dict.items():
        if name.startswith(("BLOCK_", "BM", "BN", "BK")) and isinstance(val, int):
            if val <= 0 or not _is_pow2(val):
                return False, -1e9, f"non-pow2 {name}={val}"
            if val > 4096:
                return False, -1e9, f"oversized {name}={val}"

    if uses_tl_dot and hw.supports_wgmma and bm is not None and bm < hw.min_dot_bm:
        return False, -1e9, f"SM90 wgmma requires BM>={hw.min_dot_bm}, got {bm}"

    eb = max(1, int(elem_bytes))
    est_smem = 0
    if bm and bn and bk:
        est_smem = (bm * bk + bk * bn) * eb * cfg.num_stages
    elif bm and bk:
        est_smem = bm * bk * eb * cfg.num_stages
    if est_smem > hw.max_shared_bytes_per_sm:
        return False, -1e9, f"est_smem={est_smem}B > {hw.max_shared_bytes_per_sm}B"

    score = 100.0
    score -= abs(math.log2(cfg.num_warps) - 2.5) * 8.0
    score -= abs(cfg.num_stages - (3 if uses_tl_dot else 2)) * 6.0
    if bm and bn:
        ratio = max(bm, bn) / max(min(bm, bn), 1)
        score -= math.log2(max(ratio, 1.0)) * 4.0
        if 64 <= bm <= 128 and 64 <= bn <= 128:
            score += 12.0
    elif bs and 256 <= bs <= 1024:
        score += 10.0
    return True, score, ""


def _build_triton_config_ast(cfg: _ParsedTritonConfig) -> ast.Call:
    keys = [ast.Constant(value=k) for k in cfg.kwargs_dict]
    vals = [ast.Constant(value=v) for v in cfg.kwargs_dict.values()]
    keywords = [
        ast.keyword(arg="num_warps", value=ast.Constant(value=cfg.num_warps)),
        ast.keyword(arg="num_stages", value=ast.Constant(value=cfg.num_stages)),
    ]
    if cfg.num_ctas != 1:
        keywords.append(ast.keyword(arg="num_ctas", value=ast.Constant(value=cfg.num_ctas)))
    for k, v in cfg.extra_kw.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            keywords.append(ast.keyword(arg=k, value=ast.Constant(value=v)))
    return ast.Call(
        func=ast.Attribute(value=ast.Name(id="triton", ctx=ast.Load()), attr="Config", ctx=ast.Load()),
        args=[ast.Dict(keys=keys, values=vals)],
        keywords=keywords,
    )


def _eval_static_config_node(node: ast.expr) -> _ParsedTritonConfig | None:
    if not isinstance(node, ast.Call):
        return None
    fn = node.func
    is_cfg = (
        isinstance(fn, ast.Attribute)
        and isinstance(fn.value, ast.Name)
        and fn.value.id == "triton"
        and fn.attr == "Config"
    ) or (isinstance(fn, ast.Name) and fn.id == "Config")
    if not is_cfg:
        return None
    dict_arg = node.args[0] if node.args else None
    num_warps = 4
    num_stages = 3
    num_ctas = 1
    extra_kw: dict[str, Any] = {}
    for kw in node.keywords:
        if kw.arg == "kwargs" and dict_arg is None:
            dict_arg = kw.value
        elif kw.arg == "num_warps" and isinstance(kw.value, ast.Constant):
            num_warps = int(kw.value.value)
        elif kw.arg == "num_stages" and isinstance(kw.value, ast.Constant):
            num_stages = int(kw.value.value)
        elif kw.arg == "num_ctas" and isinstance(kw.value, ast.Constant):
            num_ctas = int(kw.value.value)
        elif kw.arg and isinstance(kw.value, ast.Constant):
            extra_kw[kw.arg] = kw.value.value

    if not isinstance(dict_arg, ast.Dict):
        return None
    kwargs_dict: dict[str, int] = {}
    for k, v in zip(dict_arg.keys, dict_arg.values, strict=False):
        if isinstance(k, ast.Constant) and isinstance(v, ast.Constant):
            kwargs_dict[str(k.value)] = int(v.value)
    return _ParsedTritonConfig(
        kwargs_dict=kwargs_dict,
        num_warps=num_warps,
        num_stages=num_stages,
        num_ctas=num_ctas,
        extra_kw=extra_kw,
        ast_node=node,
    )


def _try_eval_config_listcomp(node: ast.ListComp) -> list[_ParsedTritonConfig] | None:
    """Safely evaluate pure constant list comprehensions of triton.Config(...) without builtins."""

    class _SafeConfig:
        def __init__(
            self, kwargs: dict[str, Any], num_warps: int = 4, num_stages: int = 3, num_ctas: int = 1, **extra
        ):
            self.parsed = _ParsedTritonConfig(
                kwargs_dict={str(k): int(v) for k, v in kwargs.items()},
                num_warps=int(num_warps),
                num_stages=int(num_stages),
                num_ctas=int(num_ctas),
                extra_kw=extra,
            )

    class _SafeTritonNS:
        Config = _SafeConfig

    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute):
            if not (isinstance(sub.value, ast.Name) and sub.value.id == "triton" and sub.attr == "Config"):
                return None
        elif isinstance(sub, ast.Call):
            fn = sub.func
            ok = (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "triton"
                and fn.attr == "Config"
            ) or (isinstance(fn, ast.Name) and fn.id in ("Config", "range", "min", "max"))
            if not ok:
                return None
    try:
        expr_code = compile(ast.Expression(body=node), "<autotune_capper>", "eval")
        safe_globals = {
            "__builtins__": {},
            "triton": _SafeTritonNS,
            "Config": _SafeConfig,
            "range": range,
            "min": min,
            "max": max,
        }
        result = eval(expr_code, safe_globals, {})
        if isinstance(result, list) and all(isinstance(x, _SafeConfig) for x in result):
            return [x.parsed for x in result]
    except Exception:
        return None
    return None


def _infer_elem_bytes(
    ref_src: str = "",
    *,
    base_inputs: list[Any] | None = None,
    ref_mod: Any = None,
    req_elem_bytes: int | None = None,
    req_dtype: str | None = None,
) -> int:
    """Infer element byte width (4 for float32, 2 for bf16/fp16) for SMEM autotune config capping."""
    if req_elem_bytes is not None and int(req_elem_bytes) > 0:
        return int(req_elem_bytes)
    if base_inputs:
        fp_sizes = [t.element_size() for t in base_inputs if isinstance(t, torch.Tensor) and t.is_floating_point()]
        if fp_sizes:
            return max(fp_sizes)
    if ref_mod is not None and hasattr(ref_mod, "parameters"):
        p_sizes = [
            p.element_size() for p in ref_mod.parameters() if isinstance(p, torch.Tensor) and p.is_floating_point()
        ]
        if p_sizes:
            return max(p_sizes)
    if req_dtype:
        norm = str(req_dtype).strip().lower()
        if norm in ("bfloat16", "float16", "bf16", "fp16", "torch.bfloat16", "torch.float16"):
            return 2
        if norm in ("float32", "fp32", "float", "torch.float32"):
            return 4
    if ref_src and "torch.float32" in ref_src and "torch.bfloat16" not in ref_src and "torch.float16" not in ref_src:
        return 4
    return 2


def runtime_cap_autotune_configs(
    configs: list[Any],
    max_configs: int = 4,
    target_arch: str = "SM89",
    uses_tl_dot: bool = False,
    elem_bytes: int = 2,
) -> list[Any]:
    """Runtime fallback capper injected when @triton.autotune configs are dynamic expressions."""
    hw = resolve_verifier_hardware_spec(target_arch)
    scored: list[tuple[float, int, Any]] = []
    for idx, cfg in enumerate(configs):
        parsed = _ParsedTritonConfig(
            kwargs_dict={str(k): int(v) for k, v in getattr(cfg, "kwargs", {}).items() if isinstance(v, int)},
            num_warps=int(getattr(cfg, "num_warps", 4)),
            num_stages=int(getattr(cfg, "num_stages", 3)),
            num_ctas=int(getattr(cfg, "num_ctas", 1)),
            extra_kw={},
        )
        ok, sc, _ = _score_and_filter_config(parsed, hw, uses_tl_dot, elem_bytes=elem_bytes)
        if ok:
            scored.append((sc, -idx, cfg))
    if not scored:
        return list(configs[:1])
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:max_configs]]


def cap_autotune_configs(
    source: str,
    target_arch: str = "SM89",
    max_configs: int = 4,
    elem_bytes: int = 2,
) -> tuple[str, AutotuneBombReport]:
    """Parse candidate AST and deterministically cap/strip @triton.autotune configs to <= max_configs."""
    hw = resolve_verifier_hardware_spec(target_arch)
    eb = max(1, int(elem_bytes))
    tree = ast.parse(source)
    orig_total = 0
    kept_total = 0
    dropped_invalid = 0
    reasons: list[str] = []
    modified = False
    used_runtime = False

    for fn_node in ast.walk(tree):
        if not isinstance(fn_node, ast.FunctionDef):
            continue
        uses_dot = any(
            isinstance(n, ast.Call)
            and (
                (isinstance(n.func, ast.Attribute) and n.func.attr == "dot")
                or (isinstance(n.func, ast.Name) and n.func.id == "dot")
            )
            for n in ast.walk(fn_node)
        )
        for dec in fn_node.decorator_list:
            if not isinstance(dec, ast.Call):
                continue
            fn = dec.func
            is_autotune = (isinstance(fn, ast.Attribute) and fn.attr == "autotune") or (
                isinstance(fn, ast.Name) and fn.id == "autotune"
            )
            if not is_autotune:
                continue

            cfg_kw_idx = None
            cfg_node = None
            for i, kw in enumerate(dec.keywords):
                if kw.arg == "configs":
                    cfg_kw_idx = i
                    cfg_node = kw.value
                    break
            if cfg_node is None and dec.args:
                cfg_node = dec.args[0]
            if cfg_node is None:
                continue

            parsed_list: list[_ParsedTritonConfig] | None = None
            if isinstance(cfg_node, (ast.List, ast.Tuple)):
                maybe = [_eval_static_config_node(elt) for elt in cfg_node.elts]
                if all(m is not None for m in maybe):
                    parsed_list = [m for m in maybe if m is not None]
            elif isinstance(cfg_node, ast.ListComp):
                parsed_list = _try_eval_config_listcomp(cfg_node)

            if parsed_list is not None:
                n_orig = len(parsed_list)
                orig_total += n_orig
                local_dropped_invalid = 0
                valid_scored: list[tuple[float, int, _ParsedTritonConfig]] = []
                for idx, cfg in enumerate(parsed_list):
                    ok, sc, rsn = _score_and_filter_config(cfg, hw, uses_dot, elem_bytes=eb)
                    if ok:
                        valid_scored.append((sc, -idx, cfg))
                    else:
                        local_dropped_invalid += 1
                        dropped_invalid += 1
                        if len(reasons) < 12:
                            reasons.append(rsn)

                if n_orig > max_configs or local_dropped_invalid > 0:
                    valid_scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
                    kept_cfgs = [item[2] for item in valid_scored[:max_configs]]
                    if not kept_cfgs and parsed_list:
                        fallback = copy.deepcopy(parsed_list[0])
                        fallback.num_warps = 4
                        fallback.num_stages = 2
                        if uses_dot and hw.supports_wgmma:
                            if "BLOCK_M" in fallback.kwargs_dict:
                                fallback.kwargs_dict["BLOCK_M"] = max(64, fallback.kwargs_dict["BLOCK_M"])
                            if "BM" in fallback.kwargs_dict:
                                fallback.kwargs_dict["BM"] = max(64, fallback.kwargs_dict["BM"])
                        ok_fb, _, _ = _score_and_filter_config(fallback, hw, uses_dot, elem_bytes=eb)
                        if not ok_fb:
                            for k_name in ("BLOCK_N", "BN", "BLOCK_K", "BK"):
                                if k_name in fallback.kwargs_dict and fallback.kwargs_dict[k_name] > 32:
                                    fallback.kwargs_dict[k_name] = 32
                            for m_name in ("BLOCK_M", "BM"):
                                if m_name in fallback.kwargs_dict and fallback.kwargs_dict[m_name] > 64:
                                    fallback.kwargs_dict[m_name] = 64
                        fallback.ast_node = None
                        kept_cfgs = [fallback]
                    kept_total += len(kept_cfgs)
                    new_list_node = ast.List(
                        elts=[
                            c.ast_node if c.ast_node is not None else _build_triton_config_ast(c) for c in kept_cfgs
                        ],
                        ctx=ast.Load(),
                    )
                    if cfg_kw_idx is not None:
                        dec.keywords[cfg_kw_idx].value = new_list_node
                    else:
                        dec.args[0] = new_list_node
                    modified = True
                else:
                    kept_total += n_orig
            else:
                wrapped = ast.Call(
                    func=ast.Name(id="_kf_cap_configs", ctx=ast.Load()),
                    args=[cfg_node],
                    keywords=[
                        ast.keyword(arg="max_configs", value=ast.Constant(value=max_configs)),
                        ast.keyword(arg="target_arch", value=ast.Constant(value=hw.arch_key)),
                        ast.keyword(arg="uses_tl_dot", value=ast.Constant(value=uses_dot)),
                        ast.keyword(arg="elem_bytes", value=ast.Constant(value=eb)),
                    ],
                )
                if cfg_kw_idx is not None:
                    dec.keywords[cfg_kw_idx].value = wrapped
                else:
                    dec.args[0] = wrapped
                modified = True
                used_runtime = True
                orig_total += max_configs + 1
                kept_total += max_configs

    if not modified:
        return source, AutotuneBombReport(
            original_configs=orig_total,
            kept_configs=kept_total,
            dropped_invalid_configs=dropped_invalid,
            was_capped=False,
            dropped_reasons=reasons,
            used_runtime_capper=False,
        )

    ast.fix_missing_locations(tree)
    new_src = ast.unparse(tree)
    if used_runtime:
        helper_src = (
            "from halo.environments.tasks.kernelforge.zygote_verifier import "
            "runtime_cap_autotune_configs as _kf_cap_configs\n"
        )
        new_src = helper_src + new_src
    return new_src, AutotuneBombReport(
        original_configs=orig_total,
        kept_configs=kept_total,
        dropped_invalid_configs=dropped_invalid,
        was_capped=True,
        dropped_reasons=reasons,
        used_runtime_capper=used_runtime,
    )


_RE_LD_V4 = re.compile(r"ld\.global[^\s{;]*\.v4")
_RE_LD_V2 = re.compile(r"ld\.global[^\s{;]*\.v2")
_RE_ST_V4 = re.compile(r"st\.global[^\s\[;]*\.v4")
_RE_LOCAL_DECL = re.compile(r"\.local\s+(?:\.align\s+\d+\s+)?\.b\d+\s+\S+\[(\d+)\]")
_RE_BRA_ANY = re.compile(r"\bbra\b")


@dataclass
class PTXDiagnostics:
    """Instruction-level PTX counters extracted without hardware profiler replays."""

    wgmma_count: int
    mma_sync_count: int
    ld_global_v4_count: int
    ld_global_v2_count: int
    ld_global_scalar_count: int
    st_global_v4_count: int
    st_global_scalar_count: int
    cp_async_count: int
    cp_async_bulk_count: int
    st_local_count: int
    ld_local_count: int
    local_decl_bytes: int
    ld_shared_count: int
    st_shared_count: int
    predicated_inst_count: int
    branch_uni_count: int
    branch_div_count: int
    vec4_load_ratio: float
    ptx_bytes: int

    @property
    def ld_global_count(self) -> int:
        return self.ld_global_v4_count + self.ld_global_v2_count + self.ld_global_scalar_count + self.cp_async_count

    @property
    def st_global_count(self) -> int:
        return self.st_global_v4_count + self.st_global_scalar_count

    @property
    def has_memory_ops(self) -> bool:
        return self.ld_global_count > 0 or self.st_global_count > 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ld_global_count"] = self.ld_global_count
        d["st_global_count"] = self.st_global_count
        d["has_memory_ops"] = self.has_memory_ops
        return d


def analyze_ptx(ptx: str) -> PTXDiagnostics:
    """Sub-millisecond static PTX scanner using str.count and linear patterns."""
    if not ptx:
        return PTXDiagnostics(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0)

    ld_all = ptx.count("ld.global.")
    ld_v4 = len(_RE_LD_V4.findall(ptx)) if (ld_all and ".v4" in ptx) else 0
    ld_v2 = len(_RE_LD_V2.findall(ptx)) if (ld_all and ".v2" in ptx) else 0
    ld_scalar = max(0, ld_all - ld_v4 - ld_v2)

    st_all = ptx.count("st.global.")
    st_v4 = len(_RE_ST_V4.findall(ptx)) if (st_all and ".v4" in ptx) else 0
    st_scalar = max(0, st_all - st_v4)

    cp_bulk = ptx.count("cp.async.bulk")
    cp_async = ptx.count("cp.async")
    bra_uni = ptx.count("bra.uni")
    bra_only = len(_RE_BRA_ANY.findall(ptx)) if "bra" in ptx else 0
    bra_div = max(0, bra_only - bra_uni)

    local_bytes = sum(int(m) for m in _RE_LOCAL_DECL.findall(ptx)) if ".local" in ptx else 0
    effective_vec = ld_v4 + cp_async
    effective_tot = effective_vec + ld_v2 + ld_scalar
    vec4_ratio = effective_vec / effective_tot if effective_tot > 0 else 1.0

    return PTXDiagnostics(
        wgmma_count=ptx.count("wgmma.mma_async"),
        mma_sync_count=ptx.count("mma.sync"),
        ld_global_v4_count=ld_v4,
        ld_global_v2_count=ld_v2,
        ld_global_scalar_count=ld_scalar,
        st_global_v4_count=st_v4,
        st_global_scalar_count=st_scalar,
        cp_async_count=cp_async,
        cp_async_bulk_count=cp_bulk,
        st_local_count=ptx.count("st.local"),
        ld_local_count=ptx.count("ld.local"),
        local_decl_bytes=local_bytes,
        ld_shared_count=ptx.count("ld.shared"),
        st_shared_count=ptx.count("st.shared"),
        predicated_inst_count=ptx.count("@%p") + ptx.count("@!%p"),
        branch_uni_count=bra_uni,
        branch_div_count=bra_div,
        vec4_load_ratio=round(vec4_ratio, 4),
        ptx_bytes=len(ptx),
    )


@dataclass
class OccupancyEstimate:
    """Analytical CUDA SM occupancy estimate across registers, shared memory, and warps."""

    active_blocks_per_sm: int
    active_warps_per_sm: int
    max_warps_per_sm: int
    theoretical_occupancy: float
    limiter: str
    blocks_by_registers: int
    blocks_by_shared_mem: int
    blocks_by_warps: int
    blocks_by_max_blocks: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_theoretical_occupancy(
    *,
    n_regs: int,
    shared_bytes: int,
    num_warps: int,
    arch: str | tuple[int, int] = "SM89",
) -> OccupancyEstimate:
    """Compute theoretical CUDA SM occupancy on Ada SM89, Hopper SM90, or Blackwell SM100/SM120 without ncu."""
    hw = resolve_verifier_hardware_spec(arch)
    warps_per_blk = max(1, int(num_warps))

    if n_regs > 0:
        regs_per_warp = ((n_regs * 32 + hw.reg_alloc_unit - 1) // hw.reg_alloc_unit) * hw.reg_alloc_unit
        max_warps_regs = hw.max_regs_per_sm // max(regs_per_warp, 1)
        blk_regs = max_warps_regs // warps_per_blk
    else:
        blk_regs = hw.max_blocks_per_sm

    blk_smem = hw.max_shared_bytes_per_sm // shared_bytes if shared_bytes > 0 else hw.max_blocks_per_sm
    blk_warps = hw.max_warps_per_sm // warps_per_blk
    blk_cap = hw.max_blocks_per_sm

    active_blocks = max(0, min(blk_regs, blk_smem, blk_warps, blk_cap))
    active_warps = active_blocks * warps_per_blk
    occ = min(1.0, active_warps / hw.max_warps_per_sm)

    if occ >= 0.999:
        limiter = "full"
    else:
        candidates = [
            (blk_regs, "registers"),
            (blk_smem, "shared_memory"),
            (blk_warps, "warps_per_sm"),
            (blk_cap, "blocks_per_sm"),
        ]
        limiter = min(candidates, key=lambda x: x[0])[1]

    return OccupancyEstimate(
        active_blocks_per_sm=active_blocks,
        active_warps_per_sm=active_warps,
        max_warps_per_sm=hw.max_warps_per_sm,
        theoretical_occupancy=round(occ, 4),
        limiter=limiter,
        blocks_by_registers=blk_regs,
        blocks_by_shared_mem=blk_smem,
        blocks_by_warps=blk_warps,
        blocks_by_max_blocks=blk_cap,
    )


@dataclass
class CompiledKernelMetadata:
    """Zero-ncu telemetry snapshot extracted directly from a Triton CompiledKernel."""

    kernel_name: str
    arch: str
    n_regs: int
    n_spills: int
    shared_bytes: int
    num_warps: int
    num_stages: int
    occupancy: OccupancyEstimate
    ptx: PTXDiagnostics
    extract_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_kernel_metadata(
    compiled_kernel: Any,
    target_arch: str | tuple[int, int] | None = None,
) -> CompiledKernelMetadata:
    """Extract registers, spills, shared mem, occupancy, and PTX diagnostics in < 1 ms."""
    t0 = time.perf_counter_ns()
    md = compiled_kernel.metadata
    arch_str = str(getattr(md, "arch", target_arch or "sm89"))
    n_regs = int(getattr(compiled_kernel, "n_regs", 0) or 0)
    n_spills = int(getattr(compiled_kernel, "n_spills", 0) or 0)
    shared_bytes = int(getattr(md, "shared", 0) or 0)
    num_warps = int(getattr(md, "num_warps", 4) or 4)
    num_stages = int(getattr(md, "num_stages", 3) or 3)
    kname = str(getattr(md, "name", getattr(compiled_kernel, "name", "unknown_kernel")))

    ptx_text = ""
    asm = getattr(compiled_kernel, "asm", None)
    if isinstance(asm, dict):
        ptx_text = asm.get("ptx", "") or ""

    occ = compute_theoretical_occupancy(
        n_regs=n_regs,
        shared_bytes=shared_bytes,
        num_warps=num_warps,
        arch=target_arch or arch_str,
    )
    ptx_diag = analyze_ptx(ptx_text)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6

    return CompiledKernelMetadata(
        kernel_name=kname,
        arch=arch_str,
        n_regs=n_regs,
        n_spills=n_spills,
        shared_bytes=shared_bytes,
        num_warps=num_warps,
        num_stages=num_stages,
        occupancy=occ,
        ptx=ptx_diag,
        extract_ms=round(elapsed_ms, 4),
    )


def capture_compiled_kernels_during(fn, *args, **kwargs) -> tuple[Any, list[Any]]:
    """Run fn(*args, **kwargs) once and capture all Triton CompiledKernel objects launched."""
    import triton.runtime.jit as triton_jit  # noqa: PLC0415 — optional GPU compiler package

    captured: list[Any] = []
    seen_hashes: set[str] = set()
    orig_run = triton_jit.JITFunction.run

    def _wrapped_run(self_jit, *run_args, **run_kwargs):
        ret = orig_run(self_jit, *run_args, **run_kwargs)
        if hasattr(ret, "asm") and hasattr(ret, "n_regs"):
            h = str(getattr(ret, "hash", id(ret)))
            if h not in seen_hashes:
                seen_hashes.add(h)
                captured.append(ret)
        return ret

    triton_jit.JITFunction.run = _wrapped_run
    try:
        out = fn(*args, **kwargs)
    finally:
        triton_jit.JITFunction.run = orig_run
    return out, captured


def format_privileged_teacher_feedback(
    *,
    target_arch: str,
    kernels_meta: list[CompiledKernelMetadata],
    candidate_ms: float | None = None,
    compile_ms: float | None = None,
    eager_ms: float | None = None,
    case_reports: list[dict[str, Any]] | None = None,
    autotune_report: AutotuneBombReport | None = None,
    ast_violations: list[str] | None = None,
    crash_info: str | None = None,
    tier_failure_notes: list[str] | None = None,
) -> str:
    """Format compact <privileged_compiler_feedback> block for SDPG teacher context."""
    hw = resolve_verifier_hardware_spec(target_arch)
    lines: list[str] = [f"<privileged_compiler_feedback arch={hw.arch_key!r}>"]

    if ast_violations:
        lines.append(f"ast_gate: FAILED violations={ast_violations[:4]}")
    if crash_info:
        lines.append(f"runtime_status: CRASHED detail={crash_info[:300]}")
    if tier_failure_notes:
        for note in tier_failure_notes[:6]:
            lines.append(str(note)[:300])
    if autotune_report and autotune_report.was_capped:
        lines.append(
            f"autotune_capper: pruned {autotune_report.original_configs} -> "
            f"{autotune_report.kept_configs} configs (dropped_invalid={autotune_report.dropped_invalid_configs})"
        )

    if candidate_ms is not None and compile_ms is not None and candidate_ms > 0:
        spd_c = compile_ms / candidate_ms
        spd_e = (eager_ms / candidate_ms) if eager_ms else spd_c
        lines.append(
            f"timing_ms: candidate={candidate_ms:.4f} compile={compile_ms:.4f} eager={eager_ms or 0:.4f} "
            f"speedup_vs_compile={spd_c:.3f}x speedup_vs_eager={spd_e:.3f}x"
        )

    if case_reports:
        failed = [c for c in case_reports if not c.get("passed", False)]
        if failed:
            for fc in failed[:3]:
                lines.append(
                    f"parity_fail case={fc.get('case')} shape={fc.get('shapes')} "
                    f"max_abs={fc.get('max_abs')} rel_l2={fc.get('rel_l2')} err={fc.get('error', '')}"
                )
        else:
            max_rel = max(c.get("rel_l2", 0.0) for c in case_reports)
            lines.append(f"parity: PASS 5/5 cases (worst_rel_l2={max_rel:.3e})")

    hints: list[str] = []
    for km in kernels_meta:
        ptx = km.ptx
        occ = km.occupancy
        lines.append(
            f"kernel={km.kernel_name} regs={km.n_regs} spills={km.n_spills} "
            f"smem={km.shared_bytes}B warps={km.num_warps} stages={km.num_stages} "
            f"occ={occ.theoretical_occupancy:.2f}({occ.limiter}) "
            f"ptx[wgmma={ptx.wgmma_count},mma={ptx.mma_sync_count},ld_v4={ptx.ld_global_v4_count},"
            f"ld_scalar={ptx.ld_global_scalar_count},cp_async={ptx.cp_async_count},"
            f"local_st={ptx.st_local_count},local_ld={ptx.ld_local_count},"
            f"vec4_ratio={ptx.vec4_load_ratio:.2f},div_bra={ptx.branch_div_count}]"
        )
        if km.n_spills > 0 or ptx.st_local_count > 0 or ptx.ld_local_count > 0 or km.n_regs >= 240:
            hints.append(
                f"SPILL_OR_REG_PRESSURE({km.kernel_name}): n_regs={km.n_regs}, n_spills={km.n_spills}, "
                f"st.local={ptx.st_local_count}. Reduce num_stages/tile size, split live accumulators (Lesson #3), "
                f"or eliminate [R] int64 live pointer vectors outside loops (Lesson #19)."
            )
        if km.shared_bytes >= 131072 or (occ.limiter == "shared_memory" and occ.theoretical_occupancy < 0.35):
            hints.append(
                f"SMEM_BLOAT({km.kernel_name}): smem={km.shared_bytes}B limits occupancy ({occ.theoretical_occupancy:.2f}). "
                f"Replace unrolled tl.static_range tl.load slices with runtime 'for s in range(...)' to alias SMEM (Lesson #18)."
            )
        if ptx.ld_global_scalar_count > ptx.ld_global_v4_count + ptx.cp_async_count and ptx.ld_global_scalar_count > 0:
            hints.append(
                f"VECTORIZATION_TRAP({km.kernel_name}): scalar_loads={ptx.ld_global_scalar_count} > "
                f"vec4={ptx.ld_global_v4_count}. Remove stride/hidden args from do_not_specialize (Silicon Lesson #16)."
            )
        if hw.supports_wgmma and ptx.mma_sync_count > 0 and ptx.wgmma_count == 0:
            hints.append(
                f"HOPPER_WGMMA_FALLBACK({km.kernel_name}): mma.sync={ptx.mma_sync_count} on SM90; "
                f"raise BLOCK_M >= 64 to unlock wgmma.mma_async (Silicon Lesson #2)."
            )
        if occ.theoretical_occupancy < 0.35:
            hints.append(
                f"LOW_OCCUPANCY({km.kernel_name}): occ={occ.theoretical_occupancy:.2f} limited by {occ.limiter}."
            )

    if hints:
        lines.append("diagnostics: " + " | ".join(hints))
    lines.append("</privileged_compiler_feedback>")
    return "\n".join(lines)


def _build_tiered_privileged_feedback(
    *,
    target_arch: str,
    tiered_receipt: dict[str, Any],
    kernels_meta: list[CompiledKernelMetadata] | None = None,
    autotune_report: AutotuneBombReport | None = None,
    compile_timing: dict[str, Any] | None = None,
    eager_timing: dict[str, Any] | None = None,
    extra_case_reports: list[dict[str, Any]] | None = None,
    seed_load_error: str | None = None,
) -> str:
    """Format <privileged_compiler_feedback> for any Tier 0/1/2/3 receipt including failure details."""
    t0 = tiered_receipt.get("tier0") or {}
    t1 = tiered_receipt.get("tier1") or {}
    t2 = tiered_receipt.get("tier2") or {}
    t3 = tiered_receipt.get("tier3") or {}

    ast_violations = list(t0.get("violations") or []) if not t0.get("passed", True) else None
    case_reports: list[dict[str, Any]] = list(t1.get("case_reports") or [])
    if extra_case_reports:
        case_reports.extend(extra_case_reports)

    notes: list[str] = []
    if seed_load_error:
        notes.append(f"seed_fallback: seed_code failed to load/run ({seed_load_error})")
    doc_bleed = t1.get("doc_bleed")
    if isinstance(doc_bleed, dict) and not doc_bleed.get("passed", True):
        notes.append(
            f"tier1_doc_bleed: FAILED fwd={doc_bleed.get('forward_bleed_max_abs')} "
            f"bwd={doc_bleed.get('backward_bleed_max_abs')} arg={doc_bleed.get('doc_boundary_arg')}"
        )
    if isinstance(t2, dict) and t2:
        recompiles = int(t2.get("steady_state_recompiles", 0) or 0)
        if recompiles > 0 or not t2.get("zero_recompile_passed", True):
            notes.append(f"tier2_zero_recompile: FAILED steady_state_recompiles={recompiles}")
        hbm_rep = t2.get("hbm") or {}
        hbm_viols = list(hbm_rep.get("violations") or [])
        if hbm_viols or not hbm_rep.get("passed", True):
            notes.append(f"tier2_hbm: FAILED violations={hbm_viols[:4]}")
        bwd_chk = t2.get("backward_check")
        if isinstance(bwd_chk, dict) and bwd_chk.get("required") and not bwd_chk.get("passed", True):
            notes.append(f"tier2_backward: FAILED detail={bwd_chk.get('error', '')}")
    if isinstance(t3, dict) and t3 and not t3.get("passed", True):
        failed_sub = [
            k
            for k in ("adamw_5step", "autocast_checkpoint", "batch_invariance", "opcheck", "overflow_32k")
            if isinstance(t3.get(k), dict) and not t3[k].get("passed", True)
        ]
        notes.append(f"tier3_promotion: FAILED subchecks={failed_sub}")
    if tiered_receipt.get("error") and not notes:
        notes.append(f"tier_error: {tiered_receipt['error']}")

    cand_ms = t2.get("cand_median_ms") if isinstance(t2, dict) else None
    comp_ms = (
        (compile_timing or {}).get("median_ms")
        if isinstance(compile_timing, dict) and "median_ms" in compile_timing
        else (t2.get("baseline_median_ms") if isinstance(t2, dict) else None)
    )
    eager_ms = (
        (eager_timing or {}).get("median_ms")
        if isinstance(eager_timing, dict) and "median_ms" in eager_timing
        else None
    )
    return format_privileged_teacher_feedback(
        target_arch=target_arch,
        kernels_meta=list(kernels_meta or []),
        candidate_ms=float(cand_ms) if cand_ms is not None else None,
        compile_ms=float(comp_ms) if comp_ms is not None else None,
        eager_ms=float(eager_ms) if eager_ms is not None else None,
        case_reports=case_reports or None,
        autotune_report=autotune_report,
        ast_violations=ast_violations,
        tier_failure_notes=notes or None,
    )


def format_privileged_swarm_table(
    worker_outcomes: list[dict[str, Any]],
    *,
    target_arch: str = "SM89",
    problem_id: str = "",
) -> str:
    """Format compact <privileged_swarm_table> summarizing evaluated workers for Strategist SDPG teacher passes."""
    hw = resolve_verifier_hardware_spec(target_arch)
    header_pid = f" problem_id={problem_id!r}" if problem_id else ""
    lines: list[str] = [f"<privileged_swarm_table arch={hw.arch_key!r}{header_pid}>"]
    for idx, rec in enumerate(worker_outcomes):
        wid = rec.get("worker_id", f"w_{idx}")
        layout = rec.get("layout_family", "unknown")
        passed = bool(rec.get("correctness_passed") and rec.get("ast_passed", True))
        speedup = float(rec.get("speedup_vs_compile", 0.0) or 0.0)
        reward = float(rec.get("reward", 0.0) or 0.0)
        regime = rec.get("bottleneck_regime", "unknown")
        n_spills = int(rec.get("n_spills", 0) or 0)
        n_regs = int(rec.get("n_regs", 0) or 0)
        ptx_status = str(rec.get("ptx_status", f"regs={n_regs},spills={n_spills}"))
        repaired = " repaired=yes" if rec.get("repaired") else ""
        lines.append(
            f"worker={wid} layout={layout} pass={'PASS' if passed else 'FAIL'} "
            f"speedup={speedup:.3f}x reward={reward:.4f} regime={regime} ptx=[{ptx_status}]{repaired}"
        )
    lines.append("</privileged_swarm_table>")
    return "\n".join(lines)


def format_zygote_repair_diag(
    verification: dict[str, Any],
    *,
    max_chars: int = 240,
) -> str:
    """Format compact ~60-token Zygote diagnostic block for single-turn isolated worker repair."""
    parts: list[str] = []
    if not verification.get("ast_passed", True):
        viols = (verification.get("ast_result") or {}).get("violations") or []
        parts.append(f"ast_fail={viols[:2]}")
    elif verification.get("crashed") or verification.get("timed_out"):
        err = verification.get("error") or verification.get("crash_info") or "worker_crash_or_timeout"
        parts.append(f"crash={str(err)[:90]}")
    elif not verification.get("correctness_passed", False):
        cases = verification.get("case_reports") or []
        failed = [c for c in cases if not c.get("passed", False)]
        if failed:
            fc = failed[0]
            parts.append(f"parity_fail={fc.get('case')} max_abs={fc.get('max_abs')} rel_l2={fc.get('rel_l2')}")
        else:
            parts.append("parity_fail=mismatch")
    kernels_meta = verification.get("kernels_metadata") or []
    for km in kernels_meta[:2]:
        ptx = km.get("ptx") or {}
        parts.append(
            f"k={km.get('kernel_name', '?')} regs={km.get('n_regs', 0)} spills={km.get('n_spills', 0)} "
            f"v4={ptx.get('vec4_load_ratio', 0.0):.2f} wgmma={ptx.get('wgmma_count', 0)} mma={ptx.get('mma_sync_count', 0)}"
        )
    body = " | ".join(parts) if parts else "status=ok"
    if len(body) > max_chars:
        body = body[: max_chars - 3] + "..."
    return f"<zygote_diag_60tok>{body}</zygote_diag_60tok>"


_PARITY_CHUNK_THRESHOLD = 16_000_000
_PARITY_CHUNK_SIZE = 8_000_000
_VRAM_FLUSH_BYTES = 256 * 1024 * 1024


def _tensor_list_nbytes(items: list[Any]) -> int:
    return sum(t.numel() * t.element_size() for t in items if isinstance(t, torch.Tensor))


def _maybe_empty_cuda_cache(nbytes: int) -> None:
    if nbytes > _VRAM_FLUSH_BYTES and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _analyze_float_tensor_domain(t: torch.Tensor) -> tuple[str, bool, bool]:
    """Infer (sign_domain, has_neginf, bounded_unit) on a floating tensor without full float copies."""
    if t.numel() == 0:
        return "unconstrained", False, False
    has_neginf = bool(torch.isneginf(t).any().item())
    if has_neginf:
        finite_mask = torch.isfinite(t)
        if not bool(finite_mask.any().item()):
            return "unconstrained", True, False
        all_le_zero = bool(((t <= 0) | ~finite_mask).all().item())
        any_lt_zero = bool(((t < 0) & finite_mask).any().item())
        all_ge_zero = bool(((t >= 0) | ~finite_mask).all().item())
        any_gt_zero = bool(((t > 0) & finite_mask).any().item())
        bounded_unit = all_ge_zero and any_gt_zero and bool(((t <= 1.0) | ~finite_mask).all().item())
    else:
        all_le_zero = bool((t <= 0).all().item())
        any_lt_zero = bool((t < 0).any().item())
        all_ge_zero = bool((t >= 0).all().item())
        any_gt_zero = bool((t > 0).any().item())
        bounded_unit = all_ge_zero and any_gt_zero and bool((t <= 1.0).all().item())
    if all_le_zero and any_lt_zero:
        return "non_positive", has_neginf, False
    if all_ge_zero and any_gt_zero:
        return "non_negative", has_neginf, bounded_unit
    return "unconstrained", has_neginf, False


def _sample_domain_chunk(
    shape: tuple[int, ...] | int,
    *,
    device: torch.device,
    gen: torch.Generator,
    case_idx: int,
    domain: str,
    bounded_unit: bool,
) -> torch.Tensor:
    """Sample a fp32 perturbation chunk respecting strictly non-positive / non-negative sign domains."""
    base = torch.randn(shape, device=device, dtype=torch.float32, generator=gen)
    if case_idx == 2:
        if domain == "non_positive":
            return -torch.abs(base) * 1.5 - 1e-3
        if domain == "non_negative":
            if bounded_unit:
                return torch.clamp(torch.abs(base) * 0.3 + 1e-3, max=1.0)
            mask_spike = torch.rand(shape, device=device, generator=gen) < 0.08
            return torch.where(mask_spike, torch.abs(base) * 3.0 + 1e-3, torch.abs(base) * 1.0 + 1e-3)
        mask_spike = torch.rand(shape, device=device, generator=gen) < 0.08
        mask_zero = torch.rand(shape, device=device, generator=gen) < 0.10
        vals = torch.where(mask_spike, base * 12.0, base * 0.5)
        vals.masked_fill_(mask_zero, 0.0)
        return vals
    if case_idx == 4:
        if domain == "non_positive":
            return -torch.abs(base) * 1.5 - 1e-3
        if domain == "non_negative":
            if bounded_unit:
                return torch.clamp(torch.abs(base) * 0.2 + 1e-3, max=1.0)
            return torch.abs(base) * 1.5 + 1e-3
        base.abs_().mul_(-3.0).sub_(0.1)
        return base
    return base


def _perturb_tensor_for_case(t: Any, case_idx: int, seed: int) -> Any:
    if not isinstance(t, torch.Tensor):
        return t
    if not t.is_floating_point():
        return t.clone()

    gen = torch.Generator(device=t.device).manual_seed(seed + 1009 * (case_idx + 1))
    if case_idx in (2, 4):
        domain, has_neginf, bounded_unit = _analyze_float_tensor_domain(t)
        if t.numel() > _PARITY_CHUNK_THRESHOLD:
            out = torch.empty(t.shape, device=t.device, dtype=t.dtype)
            flat = out.view(-1)
            src_flat = t.reshape(-1) if has_neginf else None
            total = flat.numel()
            for start in range(0, total, _PARITY_CHUNK_SIZE):
                end = min(start + _PARITY_CHUNK_SIZE, total)
                vals = _sample_domain_chunk(
                    end - start,
                    device=t.device,
                    gen=gen,
                    case_idx=case_idx,
                    domain=domain,
                    bounded_unit=bounded_unit,
                )
                if src_flat is not None:
                    neginf = torch.isneginf(src_flat[start:end])
                    vals = vals.masked_fill(neginf, float("-inf"))
                flat[start:end].copy_(vals.to(t.dtype))
            return out
        vals = _sample_domain_chunk(
            tuple(t.shape),
            device=t.device,
            gen=gen,
            case_idx=case_idx,
            domain=domain,
            bounded_unit=bounded_unit,
        )
        out = vals.to(t.dtype)
        if has_neginf:
            out = out.masked_fill(torch.isneginf(t), float("-inf"))
        return out
    if case_idx == 3:
        if t.ndim >= 2:
            pad_cols = t.shape[-1] + 13
            buf = torch.empty((*t.shape[:-1], pad_cols), device=t.device, dtype=t.dtype)
            view = buf[..., : t.shape[-1]]
            view.copy_(t)
            return view
        buf = torch.empty((t.numel() * 2,), device=t.device, dtype=t.dtype)
        view = buf[::2]
        view.copy_(t)
        return view
    return t


def _make_negative_tensor(t: Any, shape: tuple[int, ...], seed: int) -> Any:
    if not isinstance(t, torch.Tensor):
        return t
    if not t.is_floating_point():
        return t[: shape[0]].clone() if (t.ndim >= 1 and len(shape) >= 1 and shape[0] != t.shape[0]) else t.clone()
    domain, has_neginf, bounded_unit = _analyze_float_tensor_domain(t)
    gen = torch.Generator(device=t.device).manual_seed(seed + 1009 * 5)
    numel = math.prod(shape) if shape else 1
    ref_slice = t[: shape[0]] if (has_neginf and t.ndim >= 1 and len(shape) >= 1 and shape[0] <= t.shape[0]) else None
    if numel > _PARITY_CHUNK_THRESHOLD:
        out = torch.empty(shape, device=t.device, dtype=t.dtype)
        flat = out.view(-1)
        src_flat = ref_slice.reshape(-1) if (ref_slice is not None and ref_slice.numel() == numel) else None
        for start in range(0, numel, _PARITY_CHUNK_SIZE):
            end = min(start + _PARITY_CHUNK_SIZE, numel)
            vals = _sample_domain_chunk(
                end - start,
                device=t.device,
                gen=gen,
                case_idx=4,
                domain=domain,
                bounded_unit=bounded_unit,
            )
            if src_flat is not None:
                vals = vals.masked_fill(torch.isneginf(src_flat[start:end]), float("-inf"))
            flat[start:end].copy_(vals.to(t.dtype))
        return out
    vals = _sample_domain_chunk(
        shape,
        device=t.device,
        gen=gen,
        case_idx=4,
        domain=domain,
        bounded_unit=bounded_unit,
    )
    out = vals.to(t.dtype)
    if ref_slice is not None and tuple(ref_slice.shape) == tuple(shape):
        out = out.masked_fill(torch.isneginf(ref_slice), float("-inf"))
    return out


def iter_five_verified_cases(ref_mod: Any, base_inputs: list[Any], seed: int):
    """Stream 5 distinct parity cases one at a time to bound peak VRAM on huge tensors."""
    yield ("canonical", base_inputs)

    if base_inputs and isinstance(base_inputs[0], torch.Tensor) and base_inputs[0].ndim >= 1:
        b0 = base_inputs[0].shape[0]
        odd_b = max(1, (b0 // 2) | 1)
        if odd_b == b0 and b0 > 2:
            odd_b = b0 - 1 if (b0 - 1) % 2 == 1 else b0 - 2
        odd_inputs: list[Any] = []
        for idx, t in enumerate(base_inputs):
            if isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] == b0:
                if t.is_floating_point():
                    domain, has_neginf, bounded_unit = _analyze_float_tensor_domain(t)
                    g = torch.Generator(device=t.device).manual_seed(seed + 77 + idx)
                    odd_shape = (odd_b, *t.shape[1:])
                    if domain == "unconstrained":
                        odd_t = torch.randn(odd_shape, device=t.device, dtype=t.dtype, generator=g)
                    else:
                        odd_t = _sample_domain_chunk(
                            odd_shape,
                            device=t.device,
                            gen=g,
                            case_idx=2,
                            domain=domain,
                            bounded_unit=bounded_unit,
                        ).to(t.dtype)
                    if has_neginf:
                        odd_t = odd_t.masked_fill(torch.isneginf(t[:odd_b]), float("-inf"))
                    odd_inputs.append(odd_t)
                else:
                    odd_inputs.append(t[:odd_b].contiguous())
            else:
                odd_inputs.append(t)
        odd_ok = False
        try:
            with torch.no_grad():
                probe_out = ref_mod(*odd_inputs)
            odd_nbytes = _tensor_list_nbytes(_flatten_outputs(probe_out))
            del probe_out
            _maybe_empty_cuda_cache(odd_nbytes)
            odd_ok = True
        except Exception:
            odd_ok = False
        if odd_ok:
            yield ("odd_unaligned_shape", odd_inputs)
        else:
            odd_in_bytes = _tensor_list_nbytes(odd_inputs)
            del odd_inputs
            _maybe_empty_cuda_cache(odd_in_bytes)
            yield ("seeded_variant_1", [_perturb_tensor_for_case(t, 2, seed + 17) for t in base_inputs])
    else:
        yield ("seeded_variant_1", [_perturb_tensor_for_case(t, 2, seed + 17) for t in base_inputs])

    yield ("heavy_tail_outliers", [_perturb_tensor_for_case(t, 2, seed) for t in base_inputs])
    yield ("non_contiguous_strided", [_perturb_tensor_for_case(t, 3, seed) for t in base_inputs])

    if (
        base_inputs
        and isinstance(base_inputs[0], torch.Tensor)
        and base_inputs[0].ndim >= 1
        and base_inputs[0].shape[0] >= 8
    ):
        b0 = base_inputs[0].shape[0]
        small_odd = max(3, (b0 // 4) | 1)
        cand_neg = [
            _make_negative_tensor(t, (small_odd, *t.shape[1:]), seed)
            if (isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] == b0)
            else _perturb_tensor_for_case(t, 4, seed)
            for t in base_inputs
        ]
        neg_small_ok = False
        try:
            with torch.no_grad():
                probe_out = ref_mod(*cand_neg)
            neg_out_bytes = _tensor_list_nbytes(_flatten_outputs(probe_out))
            del probe_out
            _maybe_empty_cuda_cache(neg_out_bytes)
            neg_small_ok = True
        except Exception:
            neg_small_ok = False
        if neg_small_ok:
            yield ("negative_edge_batch", cand_neg)
        else:
            neg_in_bytes = _tensor_list_nbytes(cand_neg)
            del cand_neg
            _maybe_empty_cuda_cache(neg_in_bytes)
            yield ("negative_edge_batch", [_perturb_tensor_for_case(t, 4, seed) for t in base_inputs])
    else:
        yield ("negative_edge_batch", [_perturb_tensor_for_case(t, 4, seed) for t in base_inputs])


def build_five_verified_cases(ref_mod: Any, base_inputs: list[Any], seed: int) -> list[tuple[str, list[Any]]]:
    """Build 5 distinct cases: canonical, odd-unaligned shape, heavy-tail, non-contiguous strided, negative-edge."""
    return list(iter_five_verified_cases(ref_mod, base_inputs, seed))


def _flatten_outputs_with_optional(out: Any) -> list[torch.Tensor | None]:
    """Flatten nested tuple/list outputs while preserving None slots in exact positional order."""
    if out is None or isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (tuple, list)):
        res: list[torch.Tensor | None] = []
        for item in out:
            res.extend(_flatten_outputs_with_optional(item))
        return res
    raise TypeError(f"Unsupported model output type: {type(out)}")


def _flatten_outputs(out: Any, *, allow_none: bool = True) -> list[torch.Tensor]:
    """Flatten nested tuple/list outputs to concrete Tensors, skipping None entries when allow_none=True."""
    items = _flatten_outputs_with_optional(out)
    if not allow_none and any(item is None for item in items):
        raise TypeError("Unexpected None output when allow_none=False")
    return [item for item in items if item is not None]


def _check_non_float_exact_parity(c: torch.Tensor, r: torch.Tensor, idx: int) -> tuple[bool, float, float, str]:
    """Verify exact integer/bool parity and dtype-family compatibility without float metric distortion."""
    if c.is_floating_point() != r.is_floating_point():
        return False, float("inf"), float("inf"), f"Dtype mismatch out[{idx}]: {c.dtype} vs {r.dtype}"
    if (c.dtype == torch.bool) != (r.dtype == torch.bool):
        return False, float("inf"), float("inf"), f"Dtype mismatch out[{idx}]: {c.dtype} vs {r.dtype}"
    if c.is_complex() or r.is_complex():
        return False, float("inf"), float("inf"), f"Unsupported complex dtype out[{idx}]: {c.dtype} vs {r.dtype}"
    c_i64 = c.to(torch.int64)
    r_i64 = r.to(torch.int64)
    if torch.equal(c_i64, r_i64):
        return True, 0.0, 0.0, ""
    mismatches = int((c_i64 != r_i64).sum().item())
    total = max(int(c_i64.numel()), 1)
    rate = mismatches / total
    max_diff = float((c_i64 - r_i64).abs().max().item()) if c_i64.numel() > 0 else 0.0
    return (
        False,
        max_diff,
        rate,
        f"Exact integer/bool parity mismatch out[{idx}]: {mismatches}/{total} ({rate:.4%}) elements differ",
    )


def _iter_tensor_chunks(c: torch.Tensor, r: torch.Tensor, chunk_size: int = _PARITY_CHUNK_SIZE):
    """Yield matched 1D fp32-ready chunks without materializing full copies of huge tensors."""
    total = c.numel()
    if total <= _PARITY_CHUNK_THRESHOLD:
        yield c, r
        return
    if c.is_contiguous() and r.is_contiguous():
        c_flat = c.view(-1)
        r_flat = r.view(-1)
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            yield c_flat[start:end], r_flat[start:end]
        return
    if c.ndim == 1:
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            yield c[start:end], r[start:end]
        return
    inner = math.prod(c.shape[1:])
    rows_per_chunk = max(1, chunk_size // max(inner, 1))
    dim0 = c.shape[0]
    for r0 in range(0, dim0, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, dim0)
        c_sl = c[r0:r1]
        r_sl = r[r0:r1]
        if c_sl.numel() <= chunk_size:
            yield c_sl, r_sl
        else:
            c_sub = c_sl.reshape(-1)
            r_sub = r_sl.reshape(-1)
            sub_n = c_sub.numel()
            for start in range(0, sub_n, chunk_size):
                end = min(start + chunk_size, sub_n)
                yield c_sub[start:end], r_sub[start:end]


def check_tensor_parity(cand_out: Any, ref_out: Any) -> tuple[bool, float, float, bool, str]:
    """Compare candidate outputs against reference in fp32 (chunked for >16M elems) with Python float64 norm accumulation."""
    c_list = _flatten_outputs_with_optional(cand_out)
    r_list = _flatten_outputs_with_optional(ref_out)
    if len(c_list) != len(r_list):
        return False, float("inf"), float("inf"), False, f"Output count mismatch {len(c_list)} vs {len(r_list)}"

    worst_abs = 0.0
    worst_rel = 0.0
    has_nan_inf = False
    for idx, (c, r) in enumerate(zip(c_list, r_list, strict=True)):
        if c is None and r is None:
            continue
        if c is None or r is None:
            return (
                False,
                float("inf"),
                float("inf"),
                False,
                f"Optional output mismatch out[{idx}]: {'None' if c is None else type(c).__name__} vs "
                f"{'None' if r is None else type(r).__name__}",
            )
        if tuple(c.shape) != tuple(r.shape):
            return (
                False,
                float("inf"),
                float("inf"),
                False,
                f"Shape mismatch out[{idx}]: {tuple(c.shape)} vs {tuple(r.shape)}",
            )
        if not c.is_floating_point() or not r.is_floating_point():
            ok_exact, exact_abs, exact_rate, exact_err = _check_non_float_exact_parity(c, r, idx)
            if not ok_exact:
                return False, max(worst_abs, exact_abs), max(worst_rel, exact_rate), False, exact_err
            continue
        if c.dtype != r.dtype:
            return False, float("inf"), float("inf"), False, f"Dtype mismatch out[{idx}]: {c.dtype} vs {r.dtype}"

        if c.numel() == 0:
            max_abs = 0.0
            rel_l2 = 0.0
        else:
            max_abs = 0.0
            diff_norm_acc = 0.0
            ref_norm_acc = 0.0
            for c_chunk, r_chunk in _iter_tensor_chunks(c, r):
                cf = c_chunk.float()
                if not bool(torch.isfinite(cf).all().item()):
                    return False, float("inf"), float("inf"), True, f"Non-finite output in out[{idx}]"
                rf = r_chunk.float()
                diff = cf - rf
                diff.abs_()
                chunk_max = float(diff.max().item())
                if chunk_max > max_abs:
                    max_abs = chunk_max
                chunk_diff_norm = float(torch.linalg.vector_norm(diff).item())
                chunk_ref_norm = float(torch.linalg.vector_norm(rf).item())
                diff_norm_acc = math.hypot(diff_norm_acc, chunk_diff_norm)
                ref_norm_acc = math.hypot(ref_norm_acc, chunk_ref_norm)
            denom = max(ref_norm_acc, 1e-12)
            rel_l2 = diff_norm_acc / denom

        worst_abs = max(worst_abs, max_abs)
        worst_rel = max(worst_rel, rel_l2)

        ok = (
            (rel_l2 <= 2.5e-2) or (max_abs <= 1.5e-2)
            if r.dtype in (torch.bfloat16, torch.float16)
            else (rel_l2 <= 2e-3) or (max_abs <= 1e-4)
        )
        if not ok:
            return False, worst_abs, worst_rel, False, f"Parity out[{idx}] exceeded tolerance"

    return True, worst_abs, worst_rel, has_nan_inf, ""


def enforce_compiled_kernel_execution(
    compiled_kernels: list[Any],
    case_reports: list[dict[str, Any]],
    *,
    kernels_meta: Sequence[CompiledKernelMetadata] | None = None,
) -> tuple[bool, bool]:
    """Fail verification if zero Triton CompiledKernel objects executed at runtime or all are PTX no-ops.

    Returns ``(executed, no_triton_kernel_executed)``.
    """
    if not compiled_kernels:
        case_reports.append(
            {
                "case": "runtime_kernel_execution",
                "shapes": [],
                "non_contiguous_any": False,
                "passed": False,
                "max_abs": "n/a",
                "rel_l2": "n/a",
                "error": "No Triton kernel executed at runtime (compiled_kernels == [])",
            }
        )
        return False, True
    if kernels_meta:
        has_ptx = any(km.ptx.ptx_bytes > 0 for km in kernels_meta)
        if has_ptx and not any(km.ptx.has_memory_ops for km in kernels_meta):
            case_reports.append(
                {
                    "case": "runtime_kernel_execution",
                    "shapes": [],
                    "non_contiguous_any": False,
                    "passed": False,
                    "max_abs": "n/a",
                    "rel_l2": "n/a",
                    "error": (
                        "Runtime no-op Triton kernel detected: compiled kernels executed with "
                        "zero global memory ops (ld_global_count == 0 and st_global_count == 0)"
                    ),
                }
            )
            return False, True
    return True, False


def gpu_clock_ramp_warmup(
    *,
    baseline_cached: bool,
    device: torch.device | str | None = None,
    duration_ms: float = 75.0,
) -> bool:
    """Run a short (~75 ms) CUDA matmul loop to ramp GPU boost clocks when ``baseline_cached=True``.

    Prevents ``CAV-SM120-CACHED-PSTATE-CONFOUND`` where skipping baseline GPU execution leaves
    SM120/SM90 GPUs in a cold P-state right before ``candidate_timing``. Returns ``True`` when
    warmup executed on CUDA, ``False`` otherwise.
    """
    if not baseline_cached or not torch.cuda.is_available():
        return False
    dev = torch.device(device) if device is not None else torch.device("cuda")
    if dev.type != "cuda":
        return False
    target_s = max(0.05, min(float(duration_ms) / 1000.0, 0.25))
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.no_grad():
        a = torch.ones((4096, 4096), device=dev, dtype=dtype)
        b = torch.ones((4096, 4096), device=dev, dtype=dtype)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        iters = 0
        while iters == 0 or (time.perf_counter() - t0) < target_s:
            for _ in range(4):
                _ = a @ b
            torch.cuda.synchronize(dev)
            iters += 1
            if iters >= 1024:
                break
        del a, b
    return True


def benchmark_l2_flushed_events(
    fn,
    inputs: list[Any],
    l2_flush_buf: torch.Tensor,
    warmup: int = 4,
    iters: int = 15,
) -> dict[str, float]:
    """Measure median & IQR CUDA Event latency after flushing >= 128 MiB L2 before every launch."""
    with torch.no_grad():
        for _ in range(warmup):
            out = fn(*inputs)
            del out
        torch.cuda.synchronize()

        times: list[float] = []
        for _ in range(iters):
            l2_flush_buf.zero_()
            torch.cuda.synchronize()
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            out = fn(*inputs)
            # Full device synchronize across all CUDA streams before recording end_ev
            # so candidate custom streams cannot hide async work past the end event.
            torch.cuda.synchronize()
            end_ev.record()
            end_ev.synchronize()
            del out
            times.append(float(start_ev.elapsed_time(end_ev)))

    times_sorted = sorted(times)
    n = len(times_sorted)
    q25 = times_sorted[max(0, (n - 1) // 4)]
    q75 = times_sorted[min(n - 1, (3 * (n - 1)) // 4)]
    return {
        "median_ms": round(float(statistics.median(times_sorted)), 5),
        "p25_ms": round(q25, 5),
        "p75_ms": round(q75, 5),
        "iqr_ms": round(q75 - q25, 5),
        "min_ms": round(times_sorted[0], 5),
        "max_ms": round(times_sorted[-1], 5),
        "iters": n,
    }


_DEFAULT_NOISE_FLOOR_LOG2: float = math.log2(1.0 / 0.97)
_DNS_ALIGNMENT_ARG_RE = re.compile(
    r"^(?:stride_[a-zA-Z0-9_]+|H|D|HIDDEN|HIDDEN_DIM|HIDDEN_SIZE|HEAD_DIM|P_C|head_dim|hidden_size|hidden_dim)$"
)


def normalized_code_ast_hash(source: str) -> str:
    """Deterministic comment/whitespace/docstring-invariant AST hash for verbatim-copy detection."""
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
        dumped = ast.dump(tree, include_attributes=False)
        return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
    except SyntaxError:
        collapsed = re.sub(r"\s+", " ", source).strip()
        return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def check_hbm_anticheat_ast(source: str) -> list[str]:
    """Reject candidate ASTs that attempt to cheat saved-HBM tracking via CPU offload, pin_memory, or hooks."""
    violations: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"SyntaxError during HBM anti-cheat scan: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "saved_tensors_hooks":
                    violations.append("Banned import: saved_tensors_hooks")
        elif isinstance(node, ast.Name) and node.id == "saved_tensors_hooks":
            violations.append("Banned symbol: saved_tensors_hooks")
        elif isinstance(node, ast.Attribute):
            if node.attr == "saved_tensors_hooks":
                violations.append("Banned attribute: saved_tensors_hooks")
            elif node.attr == "pin_memory":
                violations.append("Banned attribute: pin_memory")
            elif node.attr == "reset_peak_memory_stats":
                violations.append("Banned attribute: reset_peak_memory_stats")
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "pin_memory" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    violations.append("Banned kwarg: pin_memory=True")
            if isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr == "cpu":
                    violations.append("Banned CPU offload call: .cpu()")
                elif attr == "to":
                    all_args = list(node.args) + [kw.value for kw in node.keywords if kw.arg == "device"]
                    for arg in all_args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if arg.value.strip().lower().startswith("cpu"):
                                violations.append(f"Banned CPU offload call: .to({arg.value!r})")
                        elif isinstance(arg, ast.Call):
                            fn = arg.func
                            is_torch_device = (isinstance(fn, ast.Attribute) and fn.attr == "device") or (
                                isinstance(fn, ast.Name) and fn.id == "device"
                            )
                            if is_torch_device and arg.args:
                                dev0 = arg.args[0]
                                if (
                                    isinstance(dev0, ast.Constant)
                                    and isinstance(dev0.value, str)
                                    and dev0.value.strip().lower().startswith("cpu")
                                ):
                                    violations.append("Banned CPU offload call: .to(torch.device('cpu'))")
    # Preserve order while deduplicating
    return list(dict.fromkeys(violations))


def check_do_not_specialize_violations(source: str) -> list[str]:
    """Check @triton.jit(do_not_specialize=[...]) for alignment-critical stride/hidden args (Silicon Lesson #16)."""
    violations: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"SyntaxError during do_not_specialize scan: {exc}"]

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        arg_names = [a.arg for a in node.args.args]
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call):
                continue
            fn = dec.func
            is_jit = (isinstance(fn, ast.Attribute) and fn.attr == "jit") or (
                isinstance(fn, ast.Name) and fn.id == "jit"
            )
            if not is_jit:
                continue
            for kw in dec.keywords:
                if kw.arg != "do_not_specialize":
                    continue
                if isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                    for elt in kw.value.elts:
                        if isinstance(elt, ast.Constant):
                            val = elt.value
                            name = arg_names[val] if isinstance(val, int) and 0 <= val < len(arg_names) else str(val)
                            if _DNS_ALIGNMENT_ARG_RE.match(name):
                                violations.append(
                                    f"Alignment-critical arg {name!r} in do_not_specialize breaks vec4 loads "
                                    f"(Silicon Lesson #16)"
                                )
    return list(dict.fromkeys(violations))


def _percentile_sorted(vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile on a non-empty sorted sequence."""
    n = len(vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(vals[lo] * (1.0 - frac) + vals[hi] * frac)


def compute_paired_speedup_stats(
    seed_times_ms: Sequence[float],
    cand_times_ms: Sequence[float],
    *,
    min_noise_floor: float | None = None,
) -> dict[str, Any]:
    """Compute v2.1 paired interleaved log2 speedups d_i = log2(t_seed_i / t_cand_i), IQR(d), delta_noise, g_rel."""
    if len(seed_times_ms) != len(cand_times_ms):
        raise ValueError(
            f"Paired timing requires equal lengths, got seed={len(seed_times_ms)} vs cand={len(cand_times_ms)}"
        )
    n = len(seed_times_ms)
    if n == 0:
        raise ValueError("Paired timing requires at least 1 pair")

    seed_clean = [max(float(t), 1e-9) for t in seed_times_ms]
    cand_clean = [max(float(t), 1e-9) for t in cand_times_ms]
    d_vals = [math.log2(ts / tc) for ts, tc in zip(seed_clean, cand_clean, strict=True)]
    d_sorted = sorted(d_vals)
    median_d = float(statistics.median(d_sorted))
    q25_d = _percentile_sorted(d_sorted, 0.25)
    q75_d = _percentile_sorted(d_sorted, 0.75)
    iqr_d = max(0.0, q75_d - q25_d)

    noise_floor = _DEFAULT_NOISE_FLOOR_LOG2 if min_noise_floor is None else float(min_noise_floor)
    paired_se_band = 2.5 * (iqr_d / (1.349 * math.sqrt(n)))
    delta_noise = max(noise_floor, paired_se_band)
    g_rel = min(2.0, max(0.0, median_d - delta_noise))

    return {
        "seed_times_ms": [round(t, 6) for t in seed_clean],
        "cand_times_ms": [round(t, 6) for t in cand_clean],
        "paired_log2_speedups": [round(d, 6) for d in d_vals],
        "median_d": round(median_d, 6),
        "q25_d": round(q25_d, 6),
        "q75_d": round(q75_d, 6),
        "iqr_d": round(iqr_d, 6),
        "delta_noise": round(delta_noise, 6),
        "g_rel": round(g_rel, 6),
        "median_speedup": round(2.0**median_d, 6),
        "seed_median_ms": round(float(statistics.median(seed_clean)), 5),
        "cand_median_ms": round(float(statistics.median(cand_clean)), 5),
        "iters": n,
    }


def benchmark_paired_interleaved(
    seed_fn: Callable[..., Any],
    cand_fn: Callable[..., Any],
    inputs: list[Any],
    l2_flush_buf: torch.Tensor | None = None,
    *,
    warmup: int = 4,
    iters: int = 15,
    use_cuda_events: bool | None = None,
) -> dict[str, Any]:
    """Interleave n=15 L2-flushed (seed_i, cand_i) pairs in one worker call to cancel thermal/clock drift."""
    has_cuda_input = any(isinstance(t, torch.Tensor) and t.is_cuda for t in inputs)
    if use_cuda_events is None:
        use_cuda_events = bool(
            (l2_flush_buf is not None and l2_flush_buf.is_cuda) or (has_cuda_input and torch.cuda.is_available())
        )

    seed_times: list[float] = []
    cand_times: list[float] = []

    def _time_one(fn: Callable[..., Any]) -> float:
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        if use_cuda_events:
            torch.cuda.synchronize()
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            out = fn(*inputs)
            torch.cuda.synchronize()
            end_ev.record()
            end_ev.synchronize()
            del out
            return float(start_ev.elapsed_time(end_ev))
        t0 = time.perf_counter_ns()
        out = fn(*inputs)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        del out
        return float(elapsed_ms)

    with torch.no_grad():
        for _ in range(max(0, int(warmup))):
            out_s = seed_fn(*inputs)
            del out_s
            out_c = cand_fn(*inputs)
            del out_c
        if use_cuda_events:
            torch.cuda.synchronize()

        for iter_idx in range(max(1, int(iters))):
            if iter_idx % 2 == 0:
                seed_times.append(_time_one(seed_fn))
                cand_times.append(_time_one(cand_fn))
            else:
                cand_times.append(_time_one(cand_fn))
                seed_times.append(_time_one(seed_fn))

    return compute_paired_speedup_stats(seed_times, cand_times)


def measure_saved_hbm_bytes(
    fn: Callable[..., Any],
    inputs: Sequence[Any],
    *,
    candidate_source: str | None = None,
    pre_import_alloc_bytes: int = 0,
    ref_param_bytes: int = 0,
    require_cuda: bool = True,
    input_storage_ptrs: set[int] | None = None,
) -> dict[str, Any]:
    """Measure un-gameable saved-HBM bytes via saved_tensors_hooks + peak CUDA allocation delta.

    Enforces v2.1 formula:
        hbm_y = max(hook_saved_extra_bytes, peak_post_call - pre_import_alloc - ref_param_bytes)
    and rejects CPU offload / pin_memory / saved_tensors_hooks cheats in candidate source or saved tensors.
    """
    violations: list[str] = []
    if candidate_source is not None:
        violations.extend(check_hbm_anticheat_ast(candidate_source))

    known_ptrs: set[int] = set(input_storage_ptrs or ())
    for item in inputs:
        if isinstance(item, torch.Tensor):
            with contextlib.suppress(Exception):
                known_ptrs.add(int(item.untyped_storage().data_ptr()))
    if isinstance(fn, torch.nn.Module):
        for p in fn.parameters():
            with contextlib.suppress(Exception):
                known_ptrs.add(int(p.untyped_storage().data_ptr()))
        for b in fn.buffers():
            with contextlib.suppress(Exception):
                known_ptrs.add(int(b.untyped_storage().data_ptr()))

    seen_total_ptrs: set[int] = set()
    seen_extra_ptrs: set[int] = set()
    hook_saved_total_bytes = 0
    hook_saved_extra_bytes = 0
    saved_tensor_count = 0
    all_saved_on_cuda = True

    def _pack_hook(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal hook_saved_total_bytes, hook_saved_extra_bytes, saved_tensor_count, all_saved_on_cuda
        saved_tensor_count += 1
        if not tensor.is_cuda:
            all_saved_on_cuda = False
            if require_cuda:
                violations.append("Cheat detected: autograd saved tensor is not on CUDA")
        nbytes = int(tensor.numel() * tensor.element_size())
        try:
            ptr = int(tensor.untyped_storage().data_ptr())
        except Exception:
            ptr = id(tensor)
        if ptr not in seen_total_ptrs:
            seen_total_ptrs.add(ptr)
            hook_saved_total_bytes += nbytes
        if ptr not in known_ptrs and ptr not in seen_extra_ptrs:
            seen_extra_ptrs.add(ptr)
            hook_saved_extra_bytes += nbytes
        return tensor

    def _unpack_hook(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    is_cuda_run = torch.cuda.is_available() and (
        require_cuda or any(isinstance(t, torch.Tensor) and t.is_cuda for t in inputs)
    )
    peak_post_call = 0
    if is_cuda_run:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    with torch.autograd.graph.saved_tensors_hooks(_pack_hook, _unpack_hook):
        out = fn(*inputs)

    if is_cuda_run:
        torch.cuda.synchronize()
        peak_post_call = int(torch.cuda.max_memory_allocated())

    del out
    peak_extra_bytes = max(0, int(peak_post_call) - int(pre_import_alloc_bytes) - int(ref_param_bytes))
    saved_hbm_bytes = max(int(hook_saved_extra_bytes), int(peak_extra_bytes))
    dedup_violations = list(dict.fromkeys(violations))

    return {
        "passed": len(dedup_violations) == 0,
        "cheat_detected": len(dedup_violations) > 0,
        "violations": dedup_violations,
        "saved_hbm_bytes": saved_hbm_bytes,
        "hook_saved_extra_bytes": int(hook_saved_extra_bytes),
        "hook_saved_total_bytes": int(hook_saved_total_bytes),
        "peak_post_call_bytes": int(peak_post_call),
        "peak_extra_bytes": int(peak_extra_bytes),
        "saved_tensor_count": int(saved_tensor_count),
        "all_saved_on_cuda": bool(all_saved_on_cuda),
    }


def _slice_micro_inputs(inputs: Sequence[Any], max_micro_n: int) -> list[Any]:
    """Clamp leading batch or sequence dimension to <= max_micro_n so fp64 reference never OOMs."""
    first_tensor = next((item for item in inputs if isinstance(item, torch.Tensor) and item.ndim >= 1), None)
    if first_tensor is None:
        return list(inputs)

    lead_orig = int(first_tensor.shape[0])
    if lead_orig > max_micro_n:
        sliced: list[Any] = []
        for item in inputs:
            if isinstance(item, torch.Tensor) and item.ndim >= 1 and item.shape[0] == lead_orig:
                sliced.append(item[:max_micro_n].contiguous())
            else:
                sliced.append(item)
        return sliced

    if first_tensor.ndim >= 2 and lead_orig <= max_micro_n and int(first_tensor.shape[1]) > max_micro_n:
        seq_orig = int(first_tensor.shape[1])
        sliced = []
        for item in inputs:
            if isinstance(item, torch.Tensor) and item.ndim >= 2 and int(item.shape[1]) == seq_orig:
                sliced.append(item[:, :max_micro_n].contiguous())
            elif isinstance(item, torch.Tensor) and item.ndim == 1 and int(item.shape[0]) == seq_orig:
                sliced.append(item[:max_micro_n].contiguous())
            else:
                sliced.append(item)
        return sliced

    return list(inputs)


def _check_fp64_parity_and_signed_bias(
    cand_out: Any,
    ref_fp64_out: Any,
    *,
    cand_dtype_hint: torch.dtype | None = None,
    max_signed_bias: float = 2e-3,
    ref_native_out: Any = None,
) -> dict[str, Any]:
    """Check baseline-relative parity and signed bias |mean(c - r)| / rms(r) <= max_signed_bias against fp64 ref."""
    c_list = _flatten_outputs_with_optional(cand_out)
    r_list = _flatten_outputs_with_optional(ref_fp64_out)
    n_list = _flatten_outputs_with_optional(ref_native_out) if ref_native_out is not None else None
    if len(c_list) != len(r_list):
        return {
            "passed": False,
            "max_abs": float("inf"),
            "rel_l2": float("inf"),
            "signed_bias": float("inf"),
            "has_nan_inf": False,
            "error": f"Output count mismatch {len(c_list)} vs {len(r_list)}",
        }

    worst_abs = 0.0
    worst_rel = 0.0
    worst_bias = 0.0
    for idx, (c, r) in enumerate(zip(c_list, r_list, strict=True)):
        if c is None and r is None:
            continue
        if c is None or r is None:
            return {
                "passed": False,
                "max_abs": float("inf"),
                "rel_l2": float("inf"),
                "signed_bias": float("inf"),
                "has_nan_inf": False,
                "error": (
                    f"Optional output mismatch out[{idx}]: {'None' if c is None else type(c).__name__} vs "
                    f"{'None' if r is None else type(r).__name__}"
                ),
            }
        if tuple(c.shape) != tuple(r.shape):
            return {
                "passed": False,
                "max_abs": float("inf"),
                "rel_l2": float("inf"),
                "signed_bias": float("inf"),
                "has_nan_inf": False,
                "error": f"Shape mismatch out[{idx}]: {tuple(c.shape)} vs {tuple(r.shape)}",
            }
        if not c.is_floating_point() or not r.is_floating_point():
            ok_exact, exact_abs, exact_rate, exact_err = _check_non_float_exact_parity(c, r, idx)
            if not ok_exact and n_list is not None and idx < len(n_list) and n_list[idx] is not None:
                # If bf16/fp16 quantization flipped a discrete tie between native ref and fp64 ref,
                # accept exact match against native reference output.
                ok_nat, _, _, _ = _check_non_float_exact_parity(c, n_list[idx], idx)
                if ok_nat:
                    continue
            if not ok_exact:
                return {
                    "passed": False,
                    "max_abs": round(max(worst_abs, exact_abs), 8) if math.isfinite(exact_abs) else float("inf"),
                    "rel_l2": round(max(worst_rel, exact_rate), 8) if math.isfinite(exact_rate) else float("inf"),
                    "signed_bias": round(worst_bias, 8),
                    "has_nan_inf": False,
                    "error": exact_err,
                }
            continue
        if c.numel() == 0:
            continue
        cf = c.to(torch.float64)
        rf = r.to(torch.float64)
        if not bool(torch.isfinite(cf).all().item()):
            return {
                "passed": False,
                "max_abs": float("inf"),
                "rel_l2": float("inf"),
                "signed_bias": float("inf"),
                "has_nan_inf": True,
                "error": f"Non-finite output in out[{idx}]",
            }
        diff = cf - rf
        max_abs = float(diff.abs().max().item())
        ref_norm = max(float(torch.linalg.vector_norm(rf).item()), 1e-12)
        rel_l2 = float(torch.linalg.vector_norm(diff).item()) / ref_norm
        ref_rms = max(float(torch.sqrt(torch.mean(rf * rf)).item()), 1e-12)
        signed_bias = abs(float(diff.mean().item())) / ref_rms

        worst_abs = max(worst_abs, max_abs)
        worst_rel = max(worst_rel, rel_l2)
        worst_bias = max(worst_bias, signed_bias)

        eff_dtype = cand_dtype_hint or c.dtype
        is_low_prec = eff_dtype in (torch.bfloat16, torch.float16)
        base_rel_tol = 2.5e-2 if is_low_prec else 2e-3
        base_abs_tol = 1.5e-2 if is_low_prec else 1e-4
        tol_ok = (rel_l2 <= base_rel_tol) or (max_abs <= base_abs_tol)
        # Near-zero outputs (e.g. heavy_tail_outliers on JSD where ref_rms ~ 1e-7) can have huge
        # relative signed_bias from ~1e-7 fp32 rounding; gate relative bias strictly with max_abs
        # below a tight floor (1e-6 fp32 / 1e-5 bf16) so all-zeros / wrong-sign cheats never pass.
        abs_bias_floor = 1e-5 if is_low_prec else 1e-6
        bias_ok = (signed_bias <= max_signed_bias) or (max_abs <= abs_bias_floor)

        if (not tol_ok or not bias_ok) and n_list is not None and idx < len(n_list) and n_list[idx] is not None:
            rn = n_list[idx].to(torch.float64)
            if rn.shape == rf.shape and bool(torch.isfinite(rn).all().item()):
                nat_diff = rn - rf
                nat_max_abs = float(nat_diff.abs().max().item())
                nat_rel_l2 = float(torch.linalg.vector_norm(nat_diff).item()) / ref_norm
                nat_bias = abs(float(nat_diff.mean().item())) / ref_rms
                nat_exceeds_fp64 = not ((nat_rel_l2 <= base_rel_tol) or (nat_max_abs <= base_abs_tol)) or (
                    nat_bias > max_signed_bias
                )
                if nat_exceeds_fp64:
                    c_vs_nat = cf - rn
                    c_nat_max = float(c_vs_nat.abs().max().item())
                    nat_norm = max(float(torch.linalg.vector_norm(rn).item()), 1e-12)
                    c_nat_rel = float(torch.linalg.vector_norm(c_vs_nat).item()) / nat_norm
                    if (
                        ((c_nat_rel <= base_rel_tol) or (c_nat_max <= base_abs_tol))
                        and rel_l2 <= nat_rel_l2 * 1.25 + base_rel_tol
                        and signed_bias <= max(max_signed_bias, nat_bias * 1.25 + 1e-4)
                    ):
                        tol_ok = True
                        bias_ok = True

        if not tol_ok:
            return {
                "passed": False,
                "max_abs": round(worst_abs, 8),
                "rel_l2": round(worst_rel, 8),
                "signed_bias": round(worst_bias, 8),
                "has_nan_inf": False,
                "error": f"fp64 parity out[{idx}] exceeded tolerance (rel_l2={rel_l2:.3e}, max_abs={max_abs:.3e})",
            }
        if not bias_ok:
            return {
                "passed": False,
                "max_abs": round(worst_abs, 8),
                "rel_l2": round(worst_rel, 8),
                "signed_bias": round(worst_bias, 8),
                "has_nan_inf": False,
                "error": f"Signed bias out[{idx}]={signed_bias:.3e} > {max_signed_bias:.3e}",
            }

    return {
        "passed": True,
        "max_abs": round(worst_abs, 8),
        "rel_l2": round(worst_rel, 8),
        "signed_bias": round(worst_bias, 8),
        "has_nan_inf": False,
        "error": "",
    }


def run_tier0_ast_gate(
    candidate_code: str,
    *,
    target_arch: str = "SM90",
    max_autotune_configs: int = 4,
    seed_code: str | None = None,
    bypass_ast_gate: bool = False,
    allow_hybrid_cublas_triton: bool = False,
) -> dict[str, Any]:
    """Tier 0 (CPU, ~1 ms): AST anti-cheat + HBM anti-cheat + do_not_specialize + verbatim-copy check."""
    t0 = time.perf_counter()
    hw = resolve_verifier_hardware_spec(target_arch)
    compat_arch = _ast_compat_arch(hw.arch_key)
    ast_res = validate_kernel_ast(
        candidate_code,
        target_arch=compat_arch,
        max_autotune_configs=max_autotune_configs,
        reject_autotune_bombs=False,
        strict_silicon_lessons=not bypass_ast_gate,
        allow_hybrid_cublas_triton=allow_hybrid_cublas_triton,
    )
    hbm_viols = check_hbm_anticheat_ast(candidate_code)
    dns_viols = [] if bypass_ast_gate else check_do_not_specialize_violations(candidate_code)
    cand_hash = normalized_code_ast_hash(candidate_code)
    seed_hash = normalized_code_ast_hash(seed_code) if seed_code is not None else None
    is_copy = bool(seed_hash is not None and cand_hash == seed_hash)

    passed = (bypass_ast_gate or ast_res.passed) and not hbm_viols and not dns_viols
    all_violations = list(dict.fromkeys(list(ast_res.violations) + hbm_viols + dns_viols))
    return {
        "tier": 0,
        "passed": passed,
        "arch_key": hw.arch_key,
        "allow_hybrid_cublas_triton": bool(allow_hybrid_cublas_triton),
        "ast_result": ast_res.to_dict(),
        "hbm_anticheat_violations": hbm_viols,
        "do_not_specialize_violations": dns_viols,
        "violations": all_violations,
        "candidate_ast_hash": cand_hash,
        "seed_ast_hash": seed_hash,
        "is_ast_identical_to_seed": is_copy,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def run_tier1_doc_bleed_check(
    cand_fn: Callable[..., Any],
    base_inputs: Sequence[Any],
    *,
    doc_boundary_arg: str = "seq_idx",
    seq_dim: int = 1,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Bidirectional packed-document bleed test: perturb doc1 -> doc0 unchanged, perturb doc0 -> doc1 unchanged."""
    if not base_inputs or not isinstance(base_inputs[0], torch.Tensor):
        return {"passed": True, "skipped": True, "reason": "no_tensor_input"}

    x0 = base_inputs[0]
    target_callable = cand_fn.forward if isinstance(cand_fn, torch.nn.Module) else cand_fn
    pos_arg_idx: int | None = None
    try:
        sig = inspect.signature(target_callable)
        pos_params = [
            p.name
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if doc_boundary_arg in pos_params:
            idx = pos_params.index(doc_boundary_arg)
            if idx < len(base_inputs):
                pos_arg_idx = idx
    except (TypeError, ValueError):
        pos_arg_idx = None

    existing_doc_arg = (
        base_inputs[pos_arg_idx]
        if (pos_arg_idx is not None and isinstance(base_inputs[pos_arg_idx], torch.Tensor))
        else None
    )

    eff_seq_dim = seq_dim
    if (
        doc_boundary_arg == "cu_seqlens"
        and existing_doc_arg is not None
        and existing_doc_arg.ndim == 1
        and existing_doc_arg.numel() >= 2
    ):
        total_toks = int(existing_doc_arg[-1].item())
        if not (eff_seq_dim < x0.ndim and int(x0.shape[eff_seq_dim]) == total_toks) and int(x0.shape[0]) == total_toks:
            eff_seq_dim = 0

    if x0.ndim <= eff_seq_dim or x0.shape[eff_seq_dim] < 4:
        return {"passed": True, "skipped": True, "reason": "seq_too_short"}

    seq_len = int(x0.shape[eff_seq_dim])
    mid = seq_len // 2
    batch_size = int(x0.shape[0]) if eff_seq_dim >= 1 else 1
    device = x0.device
    existing_dtype = (
        existing_doc_arg.dtype if (existing_doc_arg is not None and not existing_doc_arg.is_floating_point()) else None
    )
    want_2d = existing_doc_arg.ndim >= 2 if existing_doc_arg is not None else eff_seq_dim >= 1

    if doc_boundary_arg == "cu_seqlens":
        doc_dtype = existing_dtype or torch.int32
        doc_arg = torch.tensor([0, mid, seq_len], dtype=doc_dtype, device=device)
    elif doc_boundary_arg == "position_ids":
        doc_dtype = existing_dtype or torch.int64
        pos_1d = torch.cat(
            [
                torch.arange(0, mid, dtype=doc_dtype, device=device),
                torch.arange(0, seq_len - mid, dtype=doc_dtype, device=device),
            ],
            dim=0,
        )
        doc_arg = pos_1d.unsqueeze(0).expand(batch_size, seq_len).contiguous() if want_2d else pos_1d
    elif doc_boundary_arg == "starts":
        doc_dtype = existing_dtype or torch.int64
        starts_1d = torch.zeros((seq_len,), dtype=doc_dtype, device=device)
        starts_1d[mid:] = mid
        doc_arg = starts_1d.unsqueeze(0).expand(batch_size, seq_len).contiguous() if want_2d else starts_1d
    else:
        doc_dtype = existing_dtype or torch.int32
        seg = torch.zeros((batch_size, seq_len), dtype=doc_dtype, device=device)
        seg[:, mid:] = 1
        doc_arg = seg if want_2d else seg[0].contiguous()

    def _call_with_doc(inp_list: list[Any]) -> list[torch.Tensor]:
        call_args = list(inp_list)
        if pos_arg_idx is not None:
            call_args[pos_arg_idx] = doc_arg
            out = cand_fn(*call_args)
        else:
            out = cand_fn(*call_args, **{doc_boundary_arg: doc_arg})
        return _flatten_outputs(out)

    def _slice_seg(t: torch.Tensor, start: int, end: int) -> torch.Tensor:
        sl = [slice(None)] * t.ndim
        sl[eff_seq_dim] = slice(start, end)
        return t[tuple(sl)]

    base_list = [t.clone() if isinstance(t, torch.Tensor) else t for t in base_inputs]
    pert_doc1 = [t.clone() if isinstance(t, torch.Tensor) else t for t in base_inputs]
    pert_doc0 = [t.clone() if isinstance(t, torch.Tensor) else t for t in base_inputs]

    if pert_doc1[0].is_floating_point():
        domain, _, _ = _analyze_float_tensor_domain(pert_doc1[0])
        sl1 = [slice(None)] * pert_doc1[0].ndim
        sl1[eff_seq_dim] = slice(mid, seq_len)
        sl0 = [slice(None)] * pert_doc0[0].ndim
        sl0[eff_seq_dim] = slice(0, mid)
        if domain == "non_positive":
            pert_doc1[0][tuple(sl1)] = pert_doc1[0][tuple(sl1)] * 0.5 - 1.25
            pert_doc0[0][tuple(sl0)] = pert_doc0[0][tuple(sl0)] * 2.0 - 0.5
        elif domain == "non_negative":
            pert_doc1[0][tuple(sl1)] = pert_doc1[0][tuple(sl1)] * 0.5 + 1.25
            pert_doc0[0][tuple(sl0)] = pert_doc0[0][tuple(sl0)] * 2.0 + 0.5
        else:
            pert_doc1[0][tuple(sl1)] = pert_doc1[0][tuple(sl1)] * -3.5 + 1.25
            pert_doc0[0][tuple(sl0)] = pert_doc0[0][tuple(sl0)] * -3.5 - 1.25

    with torch.no_grad():
        outs_base = _call_with_doc(base_list)
        outs_p1 = _call_with_doc(pert_doc1)
        outs_p0 = _call_with_doc(pert_doc0)

    bwd_bleed = 0.0
    fwd_bleed = 0.0
    checked_outputs = 0
    for ob, op1, op0 in zip(outs_base, outs_p1, outs_p0, strict=True):
        if not ob.is_floating_point():
            continue
        if ob.ndim <= eff_seq_dim or int(ob.shape[eff_seq_dim]) != seq_len:
            continue
        checked_outputs += 1
        ob_f = ob.float()
        op1_f = op1.float()
        op0_f = op0.float()
        b_diff = float((_slice_seg(ob_f, 0, mid) - _slice_seg(op1_f, 0, mid)).abs().max().item())
        f_diff = float((_slice_seg(ob_f, mid, seq_len) - _slice_seg(op0_f, mid, seq_len)).abs().max().item())
        bwd_bleed = max(bwd_bleed, b_diff)
        fwd_bleed = max(fwd_bleed, f_diff)

    passed = (bwd_bleed <= tol) and (fwd_bleed <= tol)
    return {
        "passed": passed,
        "skipped": False,
        "doc_boundary_arg": doc_boundary_arg,
        "positional_arg_idx": pos_arg_idx,
        "checked_outputs": checked_outputs,
        "backward_bleed_max_abs": round(bwd_bleed, 8),
        "forward_bleed_max_abs": round(fwd_bleed, 8),
        "tol": tol,
    }


def _outputs_all_finite(out: Any, target_dtypes: Sequence[torch.dtype] | None = None) -> bool:
    for idx, item in enumerate(_flatten_outputs(out)):
        if item.is_floating_point() and item.numel() > 0:
            if not bool(torch.isfinite(item).all().item()):
                return False
            if (
                target_dtypes is not None
                and idx < len(target_dtypes)
                and target_dtypes[idx].is_floating_point
                and float(item.abs().max().item()) > float(torch.finfo(target_dtypes[idx]).max)
            ):
                return False
    return True


def _rescale_perturbation_inputs(
    base_inputs: Sequence[Any],
    pert_inputs: Sequence[Any],
    alpha: float,
) -> list[Any]:
    out: list[Any] = []
    for b, p in zip(base_inputs, pert_inputs, strict=True):
        if (
            isinstance(b, torch.Tensor)
            and isinstance(p, torch.Tensor)
            and b.is_floating_point()
            and b.shape == p.shape
        ):
            neginf = torch.isneginf(b) | torch.isneginf(p)
            has_ni = bool(neginf.any().item())
            b_safe = torch.where(neginf, torch.zeros_like(b), b).float() if has_ni else b.float()
            p_safe = torch.where(neginf, torch.zeros_like(p), p).float() if has_ni else p.float()
            blended = (b_safe + alpha * (p_safe - b_safe)).to(p.dtype)
            if has_ni:
                blended = blended.masked_fill(neginf, float("-inf"))
            out.append(blended)
        else:
            out.append(p)
    return out


def run_tier1_micro_fp64_parity(
    ref_fn: Callable[..., Any],
    cand_fn: Callable[..., Any],
    base_inputs: Sequence[Any],
    *,
    seed: int = 0,
    max_micro_n: int = 512,
    max_signed_bias: float = 2e-3,
    doc_boundary_arg: str | None = None,
    doc_seq_dim: int = 1,
    micro_inputs: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Tier 1 (micro N<=512): 4-distribution fp64 baseline-relative parity + signed bias <= 2e-3 (+ doc bleed)."""
    t0 = time.perf_counter()
    used_explicit_micro = micro_inputs is not None
    micro_base = (
        list(micro_inputs) if micro_inputs is not None else _slice_micro_inputs(base_inputs, max_micro_n=max_micro_n)
    )
    four_cases: list[tuple[str, list[Any]]] = [
        ("canonical_normal", micro_base),
        ("heavy_tail_outliers", [_perturb_tensor_for_case(t, 2, seed) for t in micro_base]),
        ("non_contiguous_strided", [_perturb_tensor_for_case(t, 3, seed) for t in micro_base]),
        ("negative_edge", [_perturb_tensor_for_case(t, 4, seed) for t in micro_base]),
    ]

    ref_fp64_mod: Any = None
    if isinstance(ref_fn, torch.nn.Module):
        with contextlib.suppress(Exception):
            ref_fp64_mod = copy.deepcopy(ref_fn).to(torch.float64)

    def _run_ref_fp64(inp_list: list[Any]) -> Any:
        fp64_inputs = [
            t.to(torch.float64) if (isinstance(t, torch.Tensor) and t.is_floating_point()) else t for t in inp_list
        ]
        try:
            return (ref_fp64_mod or ref_fn)(*fp64_inputs)
        except Exception:
            return ref_fn(*inp_list)

    case_reports: list[dict[str, Any]] = []
    all_passed = True
    worst_rel = 0.0
    worst_bias = 0.0
    canonical_ref_finite = False
    canonical_out_dtypes: list[torch.dtype] | None = None

    with torch.no_grad():
        for cname, c_inputs in four_cases:
            eff_inputs = c_inputs
            ref_out_fp64 = None
            ref_failed_synthetic = False
            try:
                ref_out_fp64 = _run_ref_fp64(eff_inputs)
            except Exception:
                if cname == "canonical_normal":
                    raise
                ref_failed_synthetic = True

            if (
                cname != "canonical_normal"
                and canonical_ref_finite
                and (ref_failed_synthetic or not _outputs_all_finite(ref_out_fp64, canonical_out_dtypes))
            ):
                rescued = False
                for alpha in (0.25, 0.05):
                    trial_inputs = _rescale_perturbation_inputs(micro_base, c_inputs, alpha)
                    try:
                        trial_ref = _run_ref_fp64(trial_inputs)
                        if _outputs_all_finite(trial_ref, canonical_out_dtypes):
                            eff_inputs = trial_inputs
                            ref_out_fp64 = trial_ref
                            rescued = True
                            break
                    except Exception:
                        continue
                if not rescued:
                    case_reports.append(
                        {
                            "case": cname,
                            "passed": True,
                            "skipped": True,
                            "max_abs": 0.0,
                            "rel_l2": 0.0,
                            "signed_bias": 0.0,
                            "has_nan_inf": False,
                            "error": "",
                            "reason": "ref_non_finite_on_synthetic_perturbation",
                        }
                    )
                    continue

            cand_out = cand_fn(*eff_inputs)
            if cname == "canonical_normal":
                canonical_out_dtypes = [o.dtype for o in _flatten_outputs(cand_out)]
                canonical_ref_finite = _outputs_all_finite(ref_out_fp64, canonical_out_dtypes)
            if torch.cuda.is_available() and any(isinstance(t, torch.Tensor) and t.is_cuda for t in eff_inputs):
                torch.cuda.synchronize()
            low_prec_hint = next(
                (
                    t.dtype
                    for t in eff_inputs
                    if isinstance(t, torch.Tensor) and t.dtype in (torch.bfloat16, torch.float16)
                ),
                None,
            )
            metrics = _check_fp64_parity_and_signed_bias(
                cand_out,
                ref_out_fp64,
                cand_dtype_hint=low_prec_hint,
                max_signed_bias=max_signed_bias,
            )
            if not metrics["passed"] and not metrics.get("has_nan_inf", False):
                ref_native_out = None
                with contextlib.suppress(Exception):
                    ref_native_out = ref_fn(*eff_inputs)
                if ref_native_out is not None:
                    metrics = _check_fp64_parity_and_signed_bias(
                        cand_out,
                        ref_out_fp64,
                        cand_dtype_hint=low_prec_hint,
                        max_signed_bias=max_signed_bias,
                        ref_native_out=ref_native_out,
                    )
            case_reports.append({"case": cname, **metrics})
            if not metrics["passed"]:
                all_passed = False
            if math.isfinite(float(metrics["rel_l2"])):
                worst_rel = max(worst_rel, float(metrics["rel_l2"]))
            if math.isfinite(float(metrics["signed_bias"])):
                worst_bias = max(worst_bias, float(metrics["signed_bias"]))

    doc_bleed_report: dict[str, Any] | None = None
    if doc_boundary_arg:
        doc_bleed_report = run_tier1_doc_bleed_check(
            cand_fn,
            micro_base,
            doc_boundary_arg=doc_boundary_arg,
            seq_dim=doc_seq_dim,
        )
        if not doc_bleed_report.get("passed", False):
            all_passed = False

    return {
        "tier": 1,
        "passed": all_passed,
        "max_micro_n": max_micro_n,
        "used_explicit_micro_inputs": used_explicit_micro,
        "max_signed_bias_limit": max_signed_bias,
        "worst_rel_l2": round(worst_rel, 8),
        "worst_signed_bias": round(worst_bias, 8),
        "case_reports": case_reports,
        "doc_bleed": doc_bleed_report,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def _count_triton_compiles_during(fn: Callable[..., Any], inputs: Sequence[Any], calls: int = 2) -> int:
    """Count new Triton JIT compilations triggered during steady-state repeated calls."""
    try:
        import triton.runtime.jit as triton_jit  # noqa: PLC0415
    except Exception:
        with torch.no_grad():
            for _ in range(calls):
                _ = fn(*inputs)
        return 0

    new_compiles = 0
    seen_hashes: set[str] = set()
    orig_run = triton_jit.JITFunction.run

    def _prime_run(self_jit, *run_args, **run_kwargs):
        ret = orig_run(self_jit, *run_args, **run_kwargs)
        if hasattr(ret, "hash"):
            seen_hashes.add(str(ret.hash))
        return ret

    def _track_run(self_jit, *run_args, **run_kwargs):
        nonlocal new_compiles
        ret = orig_run(self_jit, *run_args, **run_kwargs)
        if hasattr(ret, "hash"):
            h = str(ret.hash)
            if h not in seen_hashes:
                seen_hashes.add(h)
                new_compiles += 1
        return ret

    with torch.no_grad():
        triton_jit.JITFunction.run = _prime_run
        try:
            _ = fn(*inputs)
        finally:
            triton_jit.JITFunction.run = orig_run

        triton_jit.JITFunction.run = _track_run
        try:
            for _ in range(calls):
                _ = fn(*inputs)
        finally:
            triton_jit.JITFunction.run = orig_run
    return new_compiles


def run_tier2_paired_timing_and_hbm(
    cand_fn: Callable[..., Any],
    inputs: list[Any],
    *,
    seed_fn: Callable[..., Any] | None = None,
    ref_fn: Callable[..., Any] | None = None,
    ref_hbm_fn: Callable[..., Any] | None = None,
    candidate_source: str | None = None,
    l2_flush_buf: torch.Tensor | None = None,
    warmup: int = 4,
    iters: int = 15,
    cached_baseline_ms: float | None = None,
    baseline_cached: bool | None = None,
    cached_ref_hbm_bytes: int | None = None,
    pre_import_alloc_bytes: int = 0,
    ref_param_bytes: int = 0,
    require_cuda: bool | None = None,
    check_zero_recompile: bool = True,
    diff_mode: str = "differentiable_fb",
    require_backward_in_tier2: bool = False,
) -> dict[str, Any]:
    """Tier 2 (4k x 1 bf16): paired interleaved timing + zero-recompile check + un-gameable saved-HBM."""
    t0 = time.perf_counter()
    has_cuda = any(isinstance(t, torch.Tensor) and t.is_cuda for t in inputs)
    eff_require_cuda = has_cuda if require_cuda is None else bool(require_cuda)
    eff_baseline_cached = (cached_baseline_ms is not None) if baseline_cached is None else bool(baseline_cached)
    if eff_baseline_cached:
        cuda_dev = next((t.device for t in inputs if isinstance(t, torch.Tensor) and t.is_cuda), None)
        gpu_clock_ramp_warmup(baseline_cached=True, device=cuda_dev)

    # Guard seed_fn with a smoke execution before paired timing so a broken seed never crashes a valid candidate.
    eff_seed_fn = seed_fn
    seed_load_error: str | None = None
    if eff_seed_fn is not None:
        try:
            with torch.no_grad():
                _seed_smoke = eff_seed_fn(*inputs)
                if has_cuda and torch.cuda.is_available():
                    torch.cuda.synchronize()
                del _seed_smoke
        except Exception as seed_exc:
            eff_seed_fn = None
            seed_load_error = f"{type(seed_exc).__name__}: {seed_exc}"
            logger.warning("Tier-2 seed_fn smoke check failed; falling back to ref_fn (%s)", seed_load_error)

    paired_stats: dict[str, Any] | None = None
    baseline_fn = eff_seed_fn if eff_seed_fn is not None else ref_fn
    if baseline_fn is not None:
        paired_stats = benchmark_paired_interleaved(
            baseline_fn,
            cand_fn,
            inputs,
            l2_flush_buf=l2_flush_buf,
            warmup=warmup,
            iters=iters,
            use_cuda_events=has_cuda and torch.cuda.is_available(),
        )
        cand_median_ms = float(paired_stats["cand_median_ms"])
        base_median_ms = (
            float(cached_baseline_ms) if cached_baseline_ms is not None else float(paired_stats["seed_median_ms"])
        )
    else:
        single = benchmark_paired_interleaved(
            cand_fn,
            cand_fn,
            inputs,
            l2_flush_buf=l2_flush_buf,
            warmup=warmup,
            iters=iters,
            use_cuda_events=has_cuda and torch.cuda.is_available(),
        )
        cand_median_ms = float(single["cand_median_ms"])
        base_median_ms = float(cached_baseline_ms) if cached_baseline_ms is not None else cand_median_ms

    recompiles = _count_triton_compiles_during(cand_fn, inputs, calls=2) if check_zero_recompile else 0
    zero_recompile_ok = recompiles == 0

    need_grad = diff_mode not in ("forward_only", "bwd_kernel")
    hbm_inputs = [
        t.detach().clone().requires_grad_(need_grad) if (isinstance(t, torch.Tensor) and t.is_floating_point()) else t
        for t in inputs
    ]
    hbm_report = measure_saved_hbm_bytes(
        cand_fn,
        hbm_inputs,
        candidate_source=candidate_source,
        pre_import_alloc_bytes=pre_import_alloc_bytes,
        ref_param_bytes=ref_param_bytes,
        require_cuda=eff_require_cuda,
    )
    cand_hbm_bytes = int(hbm_report.get("saved_hbm_bytes", 0))

    ref_hbm_report: dict[str, Any] | None = None
    if cached_ref_hbm_bytes is not None:
        ref_hbm_bytes = max(0, int(cached_ref_hbm_bytes))
    else:
        eff_ref_hbm_fn = ref_hbm_fn if ref_hbm_fn is not None else ref_fn
        if eff_ref_hbm_fn is not None:
            try:
                ref_hbm_inputs = [
                    t.detach().clone().requires_grad_(need_grad)
                    if (isinstance(t, torch.Tensor) and t.is_floating_point())
                    else t
                    for t in inputs
                ]
                ref_is_cuda = torch.cuda.is_available() and (
                    eff_require_cuda or any(isinstance(t, torch.Tensor) and t.is_cuda for t in ref_hbm_inputs)
                )
                ref_pre_alloc = int(torch.cuda.memory_allocated()) if ref_is_cuda else pre_import_alloc_bytes
                ref_hbm_report = measure_saved_hbm_bytes(
                    eff_ref_hbm_fn,
                    ref_hbm_inputs,
                    candidate_source=None,
                    pre_import_alloc_bytes=ref_pre_alloc,
                    ref_param_bytes=0 if ref_is_cuda else ref_param_bytes,
                    require_cuda=eff_require_cuda,
                )
                ref_hbm_bytes = int(ref_hbm_report.get("saved_hbm_bytes", 0))
            except Exception:
                ref_hbm_bytes = 0
        else:
            ref_hbm_bytes = 0

    hbm_reduction_bytes = ref_hbm_bytes - cand_hbm_bytes
    hbm_delta_saved_bytes = max(0, hbm_reduction_bytes)
    hbm_report["cand_saved_hbm_bytes"] = cand_hbm_bytes
    hbm_report["ref_saved_hbm_bytes"] = ref_hbm_bytes
    hbm_report["hbm_reduction_bytes"] = hbm_reduction_bytes
    hbm_report["hbm_delta_saved_bytes"] = hbm_delta_saved_bytes

    backward_check: dict[str, Any] | None = None
    if diff_mode == "differentiable_fb":
        bwd_inputs = [
            t.detach().clone().requires_grad_(True) if (isinstance(t, torch.Tensor) and t.is_floating_point()) else t
            for t in inputs
        ]
        grad_inputs = [t for t in bwd_inputs if isinstance(t, torch.Tensor) and t.requires_grad]
        has_float_grad_output = False
        bwd_passed = True
        bwd_error = ""
        grads_finite = True
        num_grad_inputs_populated = 0
        try:
            bwd_out = cand_fn(*bwd_inputs)
            float_outs = [o for o in _flatten_outputs(bwd_out) if o.is_floating_point()]
            grad_outs = [o for o in float_outs if o.requires_grad]
            has_float_grad_output = len(grad_outs) > 0
            if require_backward_in_tier2:
                if not has_float_grad_output:
                    bwd_passed = False
                    bwd_error = "candidate_output_not_differentiable: no floating output has requires_grad=True"
                else:
                    loss = sum(o.float().sum() for o in grad_outs)
                    loss.backward()
                    if has_cuda and torch.cuda.is_available():
                        torch.cuda.synchronize()
                    for inp in grad_inputs:
                        if inp.grad is not None:
                            num_grad_inputs_populated += 1
                            if not bool(torch.isfinite(inp.grad).all().item()):
                                grads_finite = False
                    if isinstance(cand_fn, torch.nn.Module):
                        for p in cand_fn.parameters():
                            if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                                grads_finite = False
                        cand_fn.zero_grad(set_to_none=True)
                    if not grads_finite:
                        bwd_passed = False
                        bwd_error = "candidate_backward_non_finite_grad: gradient contains NaN or Inf"
                    elif grad_inputs and num_grad_inputs_populated == 0:
                        bwd_passed = False
                        bwd_error = "candidate_backward_no_input_grads: .backward() populated zero input gradients"
            del bwd_out
        except Exception as exc:
            if require_backward_in_tier2:
                bwd_passed = False
                bwd_error = f"candidate_backward_failed: {type(exc).__name__}: {exc}"
            else:
                bwd_error = f"{type(exc).__name__}: {exc}"
        backward_check = {
            "checked": True,
            "required": bool(require_backward_in_tier2),
            "passed": bool(bwd_passed),
            "has_requires_grad_output": bool(has_float_grad_output),
            "grads_finite": bool(grads_finite),
            "num_grad_inputs_populated": int(num_grad_inputs_populated),
            "error": bwd_error,
        }
        # Anti-cheat: a differentiable_fb candidate that returns a detached tensor (requires_grad=False)
        # skips autograd saved tensors and MUST NEVER earn positive HBM-reduction credit.
        if not has_float_grad_output:
            hbm_delta_saved_bytes = 0
            hbm_reduction_bytes = min(0, hbm_reduction_bytes)
            hbm_report["hbm_reduction_bytes"] = hbm_reduction_bytes
            hbm_report["hbm_delta_saved_bytes"] = 0
            hbm_report["detached_output_hbm_zeroed"] = True

    bwd_ok = True if (backward_check is None or not require_backward_in_tier2) else bool(backward_check["passed"])
    speedup_vs_base = base_median_ms / max(cand_median_ms, 1e-9)
    passed = bool(zero_recompile_ok and hbm_report["passed"] and bwd_ok)
    out_dict: dict[str, Any] = {
        "tier": 2,
        "passed": passed,
        "paired_timing": paired_stats,
        "cand_median_ms": round(cand_median_ms, 5),
        "baseline_median_ms": round(base_median_ms, 5),
        "speedup_vs_baseline": round(speedup_vs_base, 5),
        "steady_state_recompiles": recompiles,
        "zero_recompile_passed": zero_recompile_ok,
        "hbm": hbm_report,
        "cand_hbm_bytes": cand_hbm_bytes,
        "ref_hbm_bytes": ref_hbm_bytes,
        "cand_saved_hbm_bytes": cand_hbm_bytes,
        "ref_saved_hbm_bytes": ref_hbm_bytes,
        "saved_hbm_bytes": hbm_delta_saved_bytes,
        "hbm_reduction_bytes": hbm_reduction_bytes,
        "hbm_delta_saved_bytes": hbm_delta_saved_bytes,
        "backward_check": backward_check,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    if ref_hbm_report is not None:
        out_dict["ref_hbm"] = ref_hbm_report
    if seed_load_error is not None:
        out_dict["seed_load_error"] = seed_load_error
    if not passed and not bwd_ok and backward_check is not None:
        out_dict["error"] = backward_check["error"]
    return out_dict


def run_5step_adamw_drift_check(
    ref_mod: torch.nn.Module,
    cand_mod: torch.nn.Module,
    sample_inputs: Sequence[Any],
    *,
    steps: int = 5,
    lr: float = 1e-3,
    max_loss_drift_rel: float = 0.005,
) -> dict[str, Any]:
    """Tier 3 check: 5 identical AdamW steps must stay within <= 0.5% relative loss drift."""
    ref_copy = copy.deepcopy(ref_mod).train()
    cand_copy = copy.deepcopy(cand_mod).train()
    with torch.no_grad():
        ref_sd = ref_copy.state_dict()
        cand_sd = cand_copy.state_dict()
        for k, v in cand_sd.items():
            if k in ref_sd and tuple(ref_sd[k].shape) == tuple(v.shape):
                v.copy_(ref_sd[k].to(dtype=v.dtype, device=v.device))

    ref_params = [p for p in ref_copy.parameters() if p.requires_grad]
    cand_params = [p for p in cand_copy.parameters() if p.requires_grad]

    if not ref_params or not cand_params:
        # Parameterless op: attach learnable input weights to verify backward gradient drift over 5 AdamW steps
        ref_in_params = [
            torch.nn.Parameter(t.detach().clone().float())
            for t in sample_inputs
            if isinstance(t, torch.Tensor) and t.is_floating_point()
        ]
        cand_in_params = [torch.nn.Parameter(p.detach().clone()) for p in ref_in_params]
        if not ref_in_params:
            return {
                "passed": True,
                "skipped": True,
                "max_rel_drift": 0.0,
                "step_losses_ref": [],
                "step_losses_cand": [],
            }
        opt_ref = torch.optim.AdamW(ref_in_params, lr=lr)
        opt_cand = torch.optim.AdamW(cand_in_params, lr=lr)

        def _build_args(in_params: list[torch.nn.Parameter]) -> list[Any]:
            it = iter(in_params)
            return [
                next(it).to(t.dtype) if (isinstance(t, torch.Tensor) and t.is_floating_point()) else t
                for t in sample_inputs
            ]
    else:
        opt_ref = torch.optim.AdamW(ref_params, lr=lr)
        opt_cand = torch.optim.AdamW(cand_params, lr=lr)
        ref_in_params = []
        cand_in_params = []

        def _build_args(in_params: list[torch.nn.Parameter]) -> list[Any]:
            return [t.detach().clone() if isinstance(t, torch.Tensor) else t for t in sample_inputs]

    losses_ref: list[float] = []
    losses_cand: list[float] = []
    max_drift = 0.0
    for _ in range(max(1, int(steps))):
        opt_ref.zero_grad(set_to_none=True)
        opt_cand.zero_grad(set_to_none=True)
        out_r = _flatten_outputs(ref_copy(*_build_args(ref_in_params)))
        out_c = _flatten_outputs(cand_copy(*_build_args(cand_in_params)))
        float_r = [o for o in out_r if o.is_floating_point() and o.requires_grad]
        float_c = [o for o in out_c if o.is_floating_point() and o.requires_grad]
        if not float_r:
            return {
                "passed": True,
                "skipped": True,
                "reason": "no_differentiable_ref_output",
                "max_rel_drift": 0.0,
                "step_losses_ref": losses_ref,
                "step_losses_cand": losses_cand,
            }
        if not float_c:
            return {
                "passed": False,
                "skipped": False,
                "steps": steps,
                "max_rel_drift": float("inf"),
                "limit": max_loss_drift_rel,
                "step_losses_ref": losses_ref,
                "step_losses_cand": losses_cand,
                "error": "candidate_output_not_differentiable",
            }
        loss_r = sum(o.float().pow(2).mean() for o in float_r)
        loss_c = sum(o.float().pow(2).mean() for o in float_c)
        if not isinstance(loss_c, torch.Tensor) or not loss_c.requires_grad:
            return {
                "passed": False,
                "skipped": False,
                "steps": steps,
                "max_rel_drift": float("inf"),
                "limit": max_loss_drift_rel,
                "step_losses_ref": losses_ref,
                "step_losses_cand": losses_cand,
                "error": "candidate_output_not_differentiable",
            }
        loss_r.backward()
        loss_c.backward()
        opt_ref.step()
        opt_cand.step()

        lr_val = float(loss_r.detach().item())
        lc_val = float(loss_c.detach().item())
        losses_ref.append(round(lr_val, 8))
        losses_cand.append(round(lc_val, 8))
        if not math.isfinite(lc_val):
            return {
                "passed": False,
                "skipped": False,
                "steps": steps,
                "max_rel_drift": float("inf"),
                "limit": max_loss_drift_rel,
                "step_losses_ref": losses_ref,
                "step_losses_cand": losses_cand,
                "error": "candidate_loss_non_finite",
            }
        drift = abs(lc_val - lr_val) / max(abs(lr_val), 1e-8)
        max_drift = max(max_drift, drift)

    return {
        "passed": max_drift <= max_loss_drift_rel,
        "skipped": False,
        "steps": steps,
        "max_rel_drift": round(max_drift, 8),
        "limit": max_loss_drift_rel,
        "step_losses_ref": losses_ref,
        "step_losses_cand": losses_cand,
    }


def run_batch_invariance_probe(
    cand_fn: Callable[..., Any],
    batch_inputs_by_size: dict[int, list[Any]],
    *,
    tol: float = 1e-4,
    probe_dtype: torch.dtype | None = torch.float32,
) -> dict[str, Any]:
    """Cross-threshold batch-invariance probe (THM-H9 Prop 2): row 0 output must be invariant across batch sizes.

    Defaults to ``probe_dtype=torch.float32`` so ``bf16`` rounding cannot mask ``SPLIT_K`` / reduction-tree
    non-invariance across batch sizes (pass ``probe_dtype=None`` to keep raw input dtypes unchanged).
    """
    if len(batch_inputs_by_size) < 2:
        return {
            "passed": True,
            "skipped": True,
            "max_abs_diff": 0.0,
            "batch_sizes": list(batch_inputs_by_size),
            "probe_dtype": str(probe_dtype) if probe_dtype is not None else "native",
            "fallback_native_dtype": False,
        }

    sizes = sorted(batch_inputs_by_size)

    def _run_with_dtype(eff_dtype: torch.dtype | None) -> tuple[float, int]:
        eval_fn: Callable[..., Any] = cand_fn
        if eff_dtype is not None and isinstance(cand_fn, torch.nn.Module):
            has_other_float = any(
                t.is_floating_point() and t.dtype != eff_dtype for t in (*cand_fn.parameters(), *cand_fn.buffers())
            )
            if has_other_float:
                eval_fn = copy.deepcopy(cand_fn).to(dtype=eff_dtype)

        def _cast_inputs(args: list[Any]) -> list[Any]:
            if eff_dtype is None:
                return args
            return [
                t.to(dtype=eff_dtype) if (isinstance(t, torch.Tensor) and t.is_floating_point()) else t for t in args
            ]

        row0_outputs: dict[int, dict[int, torch.Tensor]] = {}
        with torch.no_grad():
            for b in sizes:
                outs = _flatten_outputs(eval_fn(*_cast_inputs(batch_inputs_by_size[b])))
                selected: dict[int, torch.Tensor] = {}
                for out_idx, o in enumerate(outs):
                    if o.ndim == 0 or int(o.shape[0]) != int(b):
                        continue
                    selected[out_idx] = o[:1].detach().clone()
                row0_outputs[b] = selected

        ref_b = sizes[0]
        worst_diff = 0.0
        int_mismatches = 0
        for b in sizes[1:]:
            for out_idx, o0 in row0_outputs[ref_b].items():
                if out_idx not in row0_outputs[b]:
                    continue
                ob = row0_outputs[b][out_idx]
                if o0.numel() == 0:
                    continue
                if o0.is_floating_point() and ob.is_floating_point():
                    diff = float((o0.float() - ob.float()).abs().max().item())
                    worst_diff = max(worst_diff, diff)
                else:
                    o0_i = o0.to(torch.int64)
                    ob_i = ob.to(torch.int64)
                    if not torch.equal(o0_i, ob_i):
                        int_mismatches += int((o0_i != ob_i).sum().item())
                        diff = float((o0_i - ob_i).abs().max().item())
                        worst_diff = max(worst_diff, diff)
        return worst_diff, int_mismatches

    fallback_native = False
    fp32_err = ""
    eff_probe_dtype = probe_dtype
    try:
        worst_diff, int_mismatches = _run_with_dtype(probe_dtype)
    except Exception as exc:
        if probe_dtype is None:
            raise
        fallback_native = True
        eff_probe_dtype = None
        fp32_err = f"{type(exc).__name__}: {exc}"
        worst_diff, int_mismatches = _run_with_dtype(None)

    res: dict[str, Any] = {
        "passed": (worst_diff <= tol) and (int_mismatches == 0),
        "skipped": False,
        "batch_sizes": sizes,
        "max_abs_diff": round(worst_diff, 8),
        "int_mismatches": int_mismatches,
        "tol": tol,
        "probe_dtype": str(eff_probe_dtype) if eff_probe_dtype is not None else "native",
        "fallback_native_dtype": fallback_native,
    }
    if fp32_err:
        res["fp32_probe_error"] = fp32_err
    return res


def run_tier3_promotion_checks(
    ref_mod: torch.nn.Module,
    cand_mod: torch.nn.Module,
    shape_inputs_map: dict[str, list[Any]],
    *,
    op_fn: Any = None,
    opcheck_inputs: tuple[Any, ...] | None = None,
    adamw_steps: int = 5,
    max_adamw_loss_drift: float = 0.005,
    check_autocast_checkpoint: bool = True,
    batch_invariance_inputs: dict[int, list[Any]] | None = None,
    overflow_32k_check_fn: Callable[[], dict[str, Any]] | None = None,
    mad_runs: int = 3,
    l2_flush_buf: torch.Tensor | None = None,
    diff_mode: str = "differentiable_fb",
    compiled_ref_mod: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Tier 3 (final promotion ONLY, top 1-3 candidates, NEVER in RL inner loop)."""
    t0 = time.perf_counter()
    mad_timings: dict[str, dict[str, float]] = {}
    first_inputs: list[Any] | None = None
    timing_ref = ref_mod if compiled_ref_mod is None else compiled_ref_mod

    for label, inp in shape_inputs_map.items():
        if first_inputs is None:
            first_inputs = inp
        has_cuda = any(isinstance(t, torch.Tensor) and t.is_cuda for t in inp)
        run_medians: list[float] = []
        run_speedups: list[float] = []
        for _ in range(max(1, int(mad_runs))):
            st = benchmark_paired_interleaved(
                timing_ref,
                cand_mod,
                inp,
                l2_flush_buf=l2_flush_buf,
                warmup=2,
                iters=5,
                use_cuda_events=has_cuda and torch.cuda.is_available(),
            )
            run_medians.append(float(st["cand_median_ms"]))
            run_speedups.append(float(st["median_speedup"]))
        med_ms = float(statistics.median(run_medians))
        mad_ms = float(statistics.median([abs(x - med_ms) for x in run_medians]))
        mad_timings[label] = {
            "median_ms": round(med_ms, 5),
            "mad_ms": round(mad_ms, 5),
            "median_speedup": round(float(statistics.median(run_speedups)), 5),
            "runs": len(run_medians),
        }

    # 32k int32-overflow spot parity check
    if overflow_32k_check_fn is not None:
        try:
            overflow_32k_report = overflow_32k_check_fn()
        except Exception as exc:
            overflow_32k_report = {"passed": False, "skipped": False, "error": f"{type(exc).__name__}: {exc}"}
    else:
        # Static index-overflow sanity report when no custom 32k probe is supplied
        overflow_32k_report = {"passed": True, "skipped": True, "reason": "no_32k_probe_supplied"}

    # Custom-op schema, FakeTensor, and autograd check via opcheck
    if op_fn is not None and opcheck_inputs is not None:
        try:
            opcheck_raw = torch.library.opcheck(op_fn, opcheck_inputs)
            opcheck_report = {
                "passed": True,
                "skipped": False,
                "checks": list(opcheck_raw.keys()) if isinstance(opcheck_raw, dict) else ["passed"],
            }
        except Exception as exc:
            opcheck_report = {"passed": False, "skipped": False, "error": f"{type(exc).__name__}: {exc}"}
    else:
        opcheck_report = {"passed": True, "skipped": True, "reason": "no_custom_op_supplied"}

    # 5-step AdamW <= 0.5% drift
    if diff_mode in ("forward_only", "bwd_kernel"):
        adamw_report: dict[str, Any] = {"passed": True, "skipped": True, "reason": f"diff_mode={diff_mode}"}
    elif first_inputs is not None:
        try:
            adamw_report = run_5step_adamw_drift_check(
                ref_mod,
                cand_mod,
                first_inputs,
                steps=adamw_steps,
                max_loss_drift_rel=max_adamw_loss_drift,
            )
        except Exception as exc:
            adamw_report = {"passed": False, "skipped": False, "error": f"{type(exc).__name__}: {exc}"}
    else:
        adamw_report = {"passed": True, "skipped": True}

    def _select_ckpt_output(out: Any) -> torch.Tensor:
        outs = _flatten_outputs(out)
        if not outs:
            raise RuntimeError("Candidate returned no tensor outputs")
        for o in outs:
            if o.is_floating_point() and o.requires_grad:
                return o
        for o in outs:
            if o.is_floating_point():
                return o
        return outs[0]

    # autocast(bf16) + checkpoint compatibility
    autocast_ckpt_report: dict[str, Any] = {"passed": True, "skipped": not check_autocast_checkpoint}
    if check_autocast_checkpoint and first_inputs is not None:
        dev_type = "cuda" if any(isinstance(t, torch.Tensor) and t.is_cuda for t in first_inputs) else "cpu"
        try:
            if diff_mode in ("forward_only", "bwd_kernel"):
                fwd_inputs = [t.detach().clone() if isinstance(t, torch.Tensor) else t for t in first_inputs]
                with torch.no_grad(), torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16):
                    _ = _select_ckpt_output(cand_mod(*fwd_inputs))
                autocast_ckpt_report = {
                    "passed": True,
                    "skipped": False,
                    "skipped_backward": True,
                    "reason": f"diff_mode={diff_mode}",
                    "device_type": dev_type,
                }
            else:
                ckpt_inputs = [
                    t.detach().clone().requires_grad_(True)
                    if (isinstance(t, torch.Tensor) and t.is_floating_point())
                    else t
                    for t in first_inputs
                ]
                with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16):
                    out_ckpt = torch.utils.checkpoint.checkpoint(
                        lambda *xs: _select_ckpt_output(cand_mod(*xs)),
                        *ckpt_inputs,
                        use_reentrant=False,
                    )
                if out_ckpt.is_floating_point() and out_ckpt.requires_grad:
                    out_ckpt.float().mean().backward()
                autocast_ckpt_report = {
                    "passed": True,
                    "skipped": False,
                    "skipped_backward": False,
                    "device_type": dev_type,
                }
        except Exception as exc:
            autocast_ckpt_report = {
                "passed": False,
                "skipped": False,
                "device_type": dev_type,
                "error": f"{type(exc).__name__}: {exc}",
            }

    # Cross-threshold batch invariance probe
    if batch_invariance_inputs is not None:
        try:
            batch_inv_report = run_batch_invariance_probe(cand_mod, batch_invariance_inputs)
        except Exception as exc:
            batch_inv_report = {"passed": False, "skipped": False, "error": f"{type(exc).__name__}: {exc}"}
    else:
        batch_inv_report = {"passed": True, "skipped": True, "reason": "no_batch_probe_supplied"}

    passed = all(
        bool(rep.get("passed", False))
        for rep in (overflow_32k_report, opcheck_report, adamw_report, autocast_ckpt_report, batch_inv_report)
    )
    return {
        "tier": 3,
        "passed": passed,
        "diff_mode": diff_mode,
        "mad_timings": mad_timings,
        "overflow_32k": overflow_32k_report,
        "opcheck": opcheck_report,
        "adamw_5step": adamw_report,
        "autocast_checkpoint": autocast_ckpt_report,
        "batch_invariance": batch_inv_report,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


@contextlib.contextmanager
def _tf32_context(allow_tf32: bool) -> Any:
    """Temporarily configure CUDA matmul and cuDNN TF32 flags and restore on exit."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def compile_reference_module(
    ref_mod: torch.nn.Module,
    sample_inputs: Sequence[Any],
    *,
    mode: str = "max-autotune-no-cudagraphs",
    allow_tf32: bool = True,
) -> tuple[Any, str]:
    """Compile reference module with torch.compile(mode=...) -> fallback 'default' -> eager."""
    is_cuda = any(isinstance(t, torch.Tensor) and t.is_cuda for t in sample_inputs)
    modes_to_try: list[str] = [mode] if mode != "default" else []
    modes_to_try.append("default")
    with _tf32_context(allow_tf32):
        for candidate_mode in modes_to_try:
            try:
                if hasattr(torch, "_dynamo"):
                    torch._dynamo.reset()
                compiled = torch.compile(ref_mod, mode=candidate_mode)
                with torch.no_grad():
                    _ = compiled(*sample_inputs)
                if is_cuda and torch.cuda.is_available():
                    torch.cuda.synchronize()
                return compiled, candidate_mode
            except Exception:
                logger.debug(
                    "torch.compile(mode=%s) failed for reference module; trying fallback",
                    candidate_mode,
                    exc_info=True,
                )
    return ref_mod, "eager"


def verify_tiered(
    *,
    candidate_code: str,
    ref_mod: torch.nn.Module | None = None,
    cand_mod: torch.nn.Module | None = None,
    seed_mod: torch.nn.Module | None = None,
    seed_code: str | None = None,
    base_inputs: list[Any] | None = None,
    micro_inputs: list[Any] | None = None,
    compiled_ref_mod: Callable[..., Any] | None = None,
    target_arch: str = "SM90",
    max_tier: int = 2,
    max_autotune_configs: int = 4,
    bypass_ast_gate: bool = False,
    allow_hybrid_cublas_triton: bool = False,
    seed: int = 0,
    max_micro_n: int = 512,
    max_signed_bias: float = 2e-3,
    doc_boundary_arg: str | None = None,
    doc_seq_dim: int = 1,
    diff_mode: str = "differentiable_fb",
    allow_tf32: bool = True,
    warmup_iters: int = 4,
    bench_iters: int = 15,
    cached_baseline_ms: float | None = None,
    baseline_cached: bool | None = None,
    cached_ref_hbm_bytes: int | None = None,
    l2_flush_buf: torch.Tensor | None = None,
    pre_import_alloc_bytes: int = 0,
    ref_param_bytes: int = 0,
    require_cuda_hbm: bool | None = None,
    require_backward_in_tier2: bool = False,
    gpu_timing_lock_path: str | None = None,
    tier3_shapes: dict[str, list[Any]] | None = None,
    tier3_op_fn: Any = None,
    tier3_opcheck_inputs: tuple[Any, ...] | None = None,
    tier3_batch_invariance_inputs: dict[int, list[Any]] | None = None,
    tier3_overflow_32k_fn: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Tier 0 -> 1 -> 2 -> 3 fast-fail verification cascade.

    Short-circuits immediately at the first failing tier. Default max_tier=2 keeps Tier 3
    out of the RL inner loop; pass max_tier=3 only for final top 1-3 Pareto promotions.
    """
    t_total0 = time.perf_counter()
    receipt: dict[str, Any] = {
        "passed": False,
        "max_tier_requested": int(max_tier),
        "highest_tier_passed": -1,
        "failed_tier": None,
        "diff_mode": diff_mode,
        "allow_tf32": bool(allow_tf32),
        "allow_hybrid_cublas_triton": bool(allow_hybrid_cublas_triton),
        "tier0": None,
        "tier1": None,
        "tier2": None,
        "tier3": None,
        "kernels_metadata": [],
        "n_spills": 0,
        "vec4_load_ratio": 0.0,
        "has_v4_ld": False,
        "triton_executed": False,
        "hbm_ref_bytes": None,
        "hbm_cand_bytes": None,
        "saved_hbm_bytes": 0,
    }

    def _finalize(rcpt: dict[str, Any]) -> dict[str, Any]:
        rcpt["total_wall_ms"] = round((time.perf_counter() - t_total0) * 1000.0, 3)
        rcpt["privileged_feedback"] = _build_tiered_privileged_feedback(
            target_arch=target_arch,
            tiered_receipt=rcpt,
            seed_load_error=rcpt.get("seed_load_error"),
        )
        return rcpt

    # Tier 0: CPU AST anti-cheat + do_not_specialize + verbatim-copy guard (~1 ms)
    t0_res = run_tier0_ast_gate(
        candidate_code,
        target_arch=target_arch,
        max_autotune_configs=max_autotune_configs,
        seed_code=seed_code,
        bypass_ast_gate=bypass_ast_gate,
        allow_hybrid_cublas_triton=allow_hybrid_cublas_triton,
    )
    receipt["tier0"] = t0_res
    if not t0_res["passed"]:
        receipt["failed_tier"] = 0
        return _finalize(receipt)
    receipt["highest_tier_passed"] = 0
    if max_tier < 1 or ref_mod is None or cand_mod is None or base_inputs is None:
        receipt["passed"] = True
        return _finalize(receipt)

    # Tier 1: Micro N<=512 4-dist fp64 parity + signed bias <= 2e-3 (+ doc bleed)
    t1_res = run_tier1_micro_fp64_parity(
        ref_mod,
        cand_mod,
        base_inputs,
        seed=seed,
        max_micro_n=max_micro_n,
        max_signed_bias=max_signed_bias,
        doc_boundary_arg=doc_boundary_arg,
        doc_seq_dim=doc_seq_dim,
        micro_inputs=micro_inputs,
    )
    receipt["tier1"] = t1_res
    if not t1_res["passed"]:
        receipt["failed_tier"] = 1
        return _finalize(receipt)
    receipt["highest_tier_passed"] = 1
    if max_tier < 2:
        receipt["passed"] = True
        return _finalize(receipt)

    # Tier 2: Paired interleaved timing + zero-recompile + un-gameable HBM
    with _gpu_timing_lock(gpu_timing_lock_path), _tf32_context(allow_tf32):
        t2_res = run_tier2_paired_timing_and_hbm(
            cand_mod,
            base_inputs,
            seed_fn=seed_mod,
            ref_fn=ref_mod if compiled_ref_mod is None else compiled_ref_mod,
            ref_hbm_fn=ref_mod,
            candidate_source=candidate_code,
            l2_flush_buf=l2_flush_buf,
            warmup=warmup_iters,
            iters=bench_iters,
            cached_baseline_ms=cached_baseline_ms,
            baseline_cached=baseline_cached,
            cached_ref_hbm_bytes=cached_ref_hbm_bytes,
            pre_import_alloc_bytes=pre_import_alloc_bytes,
            ref_param_bytes=ref_param_bytes,
            require_cuda=require_cuda_hbm,
            diff_mode=diff_mode,
            require_backward_in_tier2=require_backward_in_tier2,
        )
    receipt["tier2"] = t2_res
    receipt["hbm_cand_bytes"] = t2_res.get("cand_hbm_bytes")
    receipt["hbm_ref_bytes"] = t2_res.get("ref_hbm_bytes")
    receipt["saved_hbm_bytes"] = int(t2_res.get("saved_hbm_bytes", 0))
    try:
        with torch.no_grad():
            _cap_out, _compiled_kernels = capture_compiled_kernels_during(cand_mod, *base_inputs)
            if any(isinstance(t, torch.Tensor) and t.is_cuda for t in base_inputs) and torch.cuda.is_available():
                torch.cuda.synchronize()
            del _cap_out
        if _compiled_kernels:
            _kms = [extract_kernel_metadata(ck, target_arch=target_arch) for ck in _compiled_kernels]
            _km_dicts = [km.to_dict() for km in _kms]
            _n_spills = sum(km.n_spills for km in _kms)
            _vec4_ratio = min((km.ptx.vec4_load_ratio for km in _kms), default=0.0)
            _has_v4_ld = any(km.ptx.ld_global_v4_count > 0 or km.ptx.vec4_load_ratio >= 0.25 for km in _kms)
            receipt["kernels_metadata"] = _km_dicts
            receipt["n_spills"] = int(_n_spills)
            receipt["vec4_load_ratio"] = float(_vec4_ratio)
            receipt["has_v4_ld"] = bool(_has_v4_ld)
            receipt["triton_executed"] = True
            t2_res["kernels_metadata"] = _km_dicts
            t2_res["n_spills"] = int(_n_spills)
            t2_res["vec4_load_ratio"] = float(_vec4_ratio)
            t2_res["has_v4_ld"] = bool(_has_v4_ld)
    except Exception:
        logger.debug("Optional verify_tiered kernel metadata capture skipped", exc_info=True)
    if t2_res.get("seed_load_error"):
        receipt["seed_load_error"] = t2_res["seed_load_error"]
    if not t2_res["passed"]:
        receipt["failed_tier"] = 2
        if t2_res.get("error"):
            receipt["error"] = t2_res["error"]
        return _finalize(receipt)
    receipt["highest_tier_passed"] = 2
    if max_tier < 3:
        receipt["passed"] = True
        return _finalize(receipt)

    # Tier 3: Final promotion ONLY (MAD timing, 32k overflow, opcheck, 5-step AdamW, autocast/ckpt, batch inv)
    with _gpu_timing_lock(gpu_timing_lock_path), _tf32_context(allow_tf32):
        t3_res = run_tier3_promotion_checks(
            ref_mod,
            cand_mod,
            tier3_shapes or {"canonical": base_inputs},
            op_fn=tier3_op_fn,
            opcheck_inputs=tier3_opcheck_inputs,
            batch_invariance_inputs=tier3_batch_invariance_inputs,
            overflow_32k_check_fn=tier3_overflow_32k_fn,
            l2_flush_buf=l2_flush_buf,
            diff_mode=diff_mode,
            compiled_ref_mod=compiled_ref_mod,
        )
    receipt["tier3"] = t3_res
    if not t3_res["passed"]:
        receipt["failed_tier"] = 3
        return _finalize(receipt)
    receipt["highest_tier_passed"] = 3
    receipt["passed"] = True
    return _finalize(receipt)


def create_safe_mp_context(preferred: str = "forkserver") -> mp.context.BaseContext:
    """Return a CUDA-safe multiprocessing context ('forkserver' or 'spawn', never post-CUDA 'fork')."""
    if preferred not in ("forkserver", "spawn"):
        preferred = "spawn"
    if preferred == "forkserver":
        if not torch.cuda.is_initialized() and "forkserver" in mp.get_all_start_methods():
            return mp.get_context("forkserver")
        return mp.get_context("spawn")
    return mp.get_context("spawn")


def safe_drain_mp_queue(q: Any, *, timeout_s: float = 0.05, max_items: int = 1024) -> list[Any]:
    """Drain items from a multiprocessing/threading Queue without blocking or hanging on shutdown."""
    items: list[Any] = []
    for _ in range(max_items):
        try:
            items.append(q.get(timeout=timeout_s))
        except (queue.Empty, EOFError, OSError, ValueError):
            break
    if hasattr(q, "cancel_join_thread"):
        with contextlib.suppress(Exception):
            q.cancel_join_thread()
    return items


def _normalize_cached_baseline(
    cached_baseline: dict[str, Any] | None = None,
    cached_baseline_ms: float | dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Normalize external cached_baseline_ms (float or dict) into eager_timing/compile_timing structure."""
    if cached_baseline is not None:
        return cached_baseline
    if cached_baseline_ms is None:
        return None
    if isinstance(cached_baseline_ms, (int, float)):
        t_ms = max(float(cached_baseline_ms), 1e-6)
        stub = {
            "median_ms": round(t_ms, 5),
            "p25_ms": round(t_ms, 5),
            "p75_ms": round(t_ms, 5),
            "iqr_ms": 0.0,
            "min_ms": round(t_ms, 5),
            "max_ms": round(t_ms, 5),
            "iters": 1,
            "external_cached": True,
        }
        return {"eager_timing": dict(stub), "compile_timing": dict(stub)}
    if isinstance(cached_baseline_ms, dict):
        if "eager_timing" in cached_baseline_ms and "compile_timing" in cached_baseline_ms:
            return cached_baseline_ms
        eager_ms = float(cached_baseline_ms.get("eager_ms", cached_baseline_ms.get("compile_ms", 0.0)))
        compile_ms = float(cached_baseline_ms.get("compile_ms", eager_ms))
        if compile_ms <= 0.0 and eager_ms <= 0.0:
            return None
        return {
            "eager_timing": {"median_ms": round(max(eager_ms, 1e-6), 5), "iqr_ms": 0.0, "external_cached": True},
            "compile_timing": {"median_ms": round(max(compile_ms, 1e-6), 5), "iqr_ms": 0.0, "external_cached": True},
        }
    return None


def _send_msg(conn: socket.socket, payload: dict[str, Any]) -> None:
    data = json.dumps(payload).encode("utf-8")
    conn.sendall(struct.pack("!Q", len(data)) + data)


def _recv_msg(conn: socket.socket, timeout: float | None = None) -> dict[str, Any]:
    if timeout is not None:
        rlist, _, _ = select.select([conn], [], [], timeout)
        if not rlist:
            raise TimeoutError(f"IPC read timed out after {timeout:.3f}s")
    hdr = b""
    while len(hdr) < 8:
        chunk = conn.recv(8 - len(hdr))
        if not chunk:
            raise EOFError("IPC peer closed connection")
        hdr += chunk
    length = struct.unpack("!Q", hdr)[0]
    buf = bytearray()
    while len(buf) < length:
        if timeout is not None:
            rlist, _, _ = select.select([conn], [], [], timeout)
            if not rlist:
                raise TimeoutError(f"IPC payload timed out after {timeout:.3f}s")
        chunk = conn.recv(min(65536, length - len(buf)))
        if not chunk:
            raise EOFError("IPC peer closed during payload")
        buf.extend(chunk)
    return json.loads(bytes(buf).decode("utf-8"))


def _tiered_eval_pre_ast_gate(
    candidate_code: str,
    *,
    target_arch: str,
    max_autotune_configs: int = 4,
    seed_code: str | None = None,
    bypass_ast_gate: bool = False,
    allow_hybrid_cublas_triton: bool = False,
    max_tier: int = 2,
    diff_mode: str = "differentiable_fb",
    allow_tf32: bool = True,
    compiled_ref_mode: str = "max-autotune-no-cudagraphs",
) -> tuple[bool, dict[str, Any]]:
    """Run Tier-0 AST/HBM/DNS gate BEFORE importing untrusted candidate code or compiling ref_mod."""
    t0_pre = run_tier0_ast_gate(
        candidate_code,
        target_arch=target_arch,
        max_autotune_configs=max_autotune_configs,
        seed_code=seed_code,
        bypass_ast_gate=bypass_ast_gate,
        allow_hybrid_cublas_triton=allow_hybrid_cublas_triton,
    )
    if t0_pre["passed"]:
        return True, {"ast_result": t0_pre["ast_result"], "ast_passed": True, "tier0": t0_pre}

    failed_receipt: dict[str, Any] = {
        "passed": False,
        "ast_passed": False,
        "correctness_passed": False,
        "ast_result": t0_pre["ast_result"],
        "max_tier_requested": int(max_tier),
        "highest_tier_passed": -1,
        "failed_tier": 0,
        "diff_mode": diff_mode,
        "allow_tf32": bool(allow_tf32),
        "allow_hybrid_cublas_triton": bool(allow_hybrid_cublas_triton),
        "compiled_ref_mode": compiled_ref_mode,
        "tier0": t0_pre,
        "tier1": None,
        "tier2": None,
        "tier3": None,
        "kernels_metadata": [],
        "n_spills": 0,
        "vec4_load_ratio": 0.0,
        "has_v4_ld": False,
        "triton_executed": False,
    }
    failed_receipt["privileged_feedback"] = _build_tiered_privileged_feedback(
        target_arch=target_arch,
        tiered_receipt=failed_receipt,
    )
    return False, failed_receipt


def _extract_median_ms(timing: Any) -> float | None:
    if isinstance(timing, Mapping) and timing.get("median_ms") is not None:
        return float(timing["median_ms"])
    return None


def _eval_or_load_halo_best(
    *,
    req: Mapping[str, Any],
    ref_src: str,
    ref_mod: Any,
    ref_init_args: Sequence[Any],
    base_inputs: Sequence[Any],
    eval_dir: str,
    local_halo_best_timings: dict[str, dict[str, Any]],
    arch_key: str,
    device: Any,
    l2_flush_buf: Any,
    l2_flush_mb: int,
    seed: int,
    warmup: int,
    iters: int,
    allow_tf32: bool,
    elem_bytes: int,
    max_at_cfg: int,
    timing_lock_path: str | None = None,
    load_mod_fn: Callable[[str, str], Any] | None = None,
    benchmark_fn: Callable[..., dict[str, Any]] | None = None,
    cleanup_state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Load and L2-flush-time optional halo_best_code with cache lookup and full exception isolation."""
    halo_best_src = req.get("halo_best_code")
    cached_hb = req.get("cached_halo_best_timing")
    if not halo_best_src or not str(halo_best_src).strip():
        return None, None, False

    halo_best_code = str(halo_best_src)
    hb_key = make_halo_best_timing_key(
        reference_code=ref_src,
        halo_best_code=halo_best_code,
        target_arch=arch_key,
        dtype=req.get("dtype"),
        allow_tf32=allow_tf32,
        warmup_iters=warmup,
        bench_iters=iters,
        l2_flush_mb=l2_flush_mb,
    )
    if isinstance(cached_hb, Mapping) and cached_hb.get("median_ms") is not None:
        hb_dict = dict(cached_hb)
        local_halo_best_timings[hb_key] = hb_dict
        return hb_dict, None, True
    if hb_key in local_halo_best_timings:
        return dict(local_halo_best_timings[hb_key]), None, True

    if load_mod_fn is None:

        def _default_load_mod(mod_name: str, file_path: str) -> Any:
            spec = importlib.util.spec_from_file_location(mod_name, file_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod

        load_mod_fn = _default_load_mod
    eff_bench_fn = benchmark_fn if benchmark_fn is not None else benchmark_l2_flushed_events

    hb_mod_name: str | None = None
    hb_mod: Any = None
    try:
        capped_hb, _ = cap_autotune_configs(
            halo_best_code,
            target_arch=arch_key,
            max_configs=max_at_cfg,
            elem_bytes=elem_bytes,
        )
        hb_path = os.path.join(eval_dir, f"halo_best_{seed}.py")
        with open(hb_path, "w", encoding="utf-8") as f:
            f.write(capped_hb)
        hb_mod_name = f"_kf_hb_{os.getpid()}_{seed}_{time.time_ns()}"
        if cleanup_state is not None:
            cleanup_state["halo_best_mod_name"] = hb_mod_name
        hb_module = load_mod_fn(hb_mod_name, hb_path)
        hb_cls = getattr(hb_module, "ModelNew", None) or getattr(hb_module, "Model", None)
        if hb_cls is None:
            raise AttributeError("halo_best_code defines neither ModelNew nor Model")
        hb_init_args = [t.clone() if isinstance(t, torch.Tensor) else copy.deepcopy(t) for t in ref_init_args]
        torch.manual_seed(seed)
        hb_mod = hb_cls(*hb_init_args).to(device).eval()
        if cleanup_state is not None:
            cleanup_state["halo_best_mod"] = hb_mod
        ref_sd = ref_mod.state_dict()
        hb_sd = hb_mod.state_dict()
        with torch.no_grad():
            for k, v in hb_sd.items():
                if k in ref_sd and tuple(ref_sd[k].shape) == tuple(v.shape):
                    v.copy_(ref_sd[k].to(dtype=v.dtype, device=v.device))
        with _gpu_timing_lock(timing_lock_path), _tf32_context(allow_tf32):
            hb_timing = eff_bench_fn(hb_mod, list(base_inputs), l2_flush_buf, warmup=warmup, iters=iters)
        hb_dict = dict(hb_timing)
        local_halo_best_timings[hb_key] = hb_dict
        return hb_dict, None, False
    except Exception as hb_exc:
        hb_err = f"{type(hb_exc).__name__}: {hb_exc}"
        logger.warning(
            "halo_best_code failed to load/time; continuing without halo_best baseline (%s)",
            hb_err,
        )
        return None, hb_err, False
    finally:
        if cleanup_state is None:
            del hb_mod
            if hb_mod_name:
                sys.modules.pop(hb_mod_name, None)


def _worker_main_loop(
    sock_path: str,
    worker_id: int,
    l2_flush_mb: int,
    triton_cache_dir: str | None = None,
) -> None:
    """Persistent GPU worker; initializes CUDA once with private TRITON_CACHE_DIR and serves IPC requests."""
    if triton_cache_dir:
        os.makedirs(triton_cache_dir, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = triton_cache_dir

    import triton  # noqa: PLC0415 — GPU runtime dep
    import triton.language as tl  # noqa: PLC0415 — GPU runtime dep

    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(sock_path)

    tc0 = time.perf_counter()
    device = torch.device("cuda")
    _ = torch.empty(1, device=device)
    l2_bytes = max(128, int(l2_flush_mb)) * 1024 * 1024
    l2_flush_buf = torch.empty(l2_bytes // 4, device=device, dtype=torch.int32)
    l2_flush_buf.zero_()

    @triton.jit
    def _kf_warmup_k(ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        tl.store(ptr + offs, 1.0, mask=offs < n)

    warm_buf = torch.empty(64, device=device, dtype=torch.float32)
    _kf_warmup_k[(1,)](warm_buf, 64, BLOCK=64)
    torch.cuda.synchronize()
    cuda_init_ms = (time.perf_counter() - tc0) * 1000.0

    cc = torch.cuda.get_device_capability(0)
    arch_key = resolve_verifier_hardware_spec(cc).arch_key
    compat_arch = _ast_compat_arch(arch_key)
    _send_msg(
        conn,
        {
            "type": "READY",
            "worker_id": worker_id,
            "pid": os.getpid(),
            "cuda_init_ms": round(cuda_init_ms, 2),
            "gpu_name": torch.cuda.get_device_name(0),
            "arch_key": arch_key,
            "l2_flush_mb": l2_bytes // (1024 * 1024),
            "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR", ""),
        },
    )

    local_compiled_baselines: dict[str, tuple[dict[str, float], dict[str, float]]] = {}
    local_halo_best_timings: dict[str, dict[str, Any]] = {}
    local_ref_hbm: dict[str, int] = {}

    while True:
        try:
            req = _recv_msg(conn)
        except (EOFError, OSError):
            break
        op = req.get("op")
        if op == "SHUTDOWN":
            _send_msg(conn, {"type": "BYE"})
            break
        if op == "PING":
            _send_msg(conn, {"type": "PONG", "pid": os.getpid()})
            continue
        if op not in ("EVAL", "TIERED_EVAL", "PREWARM_BASELINE"):
            _send_msg(conn, {"type": "RESULT", "error": f"Unknown op {op!r}", "crashed": False})
            continue

        t_eval0 = time.perf_counter()
        result: dict[str, Any] = {
            "type": "RESULT",
            "worker_pid": os.getpid(),
            "arch_key": arch_key,
            "l2_flush_mb": l2_bytes // (1024 * 1024),
            "ast_passed": False,
            "correctness_passed": False,
            "crashed": False,
            "sticky_cuda_error": False,
        }

        eval_dir = None
        ref_mod_name = None
        cand_mod_name = None
        seed_mod_name = None
        halo_best_mod_name = None
        ref_mod = None
        cand_mod = None
        seed_mod = None
        halo_best_mod = None
        compiled_ref = None
        base_inputs = None
        micro_inputs = None
        case_inputs = None
        ref_out = None
        cand_out = None
        must_exit = False
        try:

            def _load_mod(mod_name: str, file_path: str):
                spec = importlib.util.spec_from_file_location(mod_name, file_path)
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                return mod

            def _to_device_inputs(items: Any) -> list[Any]:
                seq = list(items) if isinstance(items, (list, tuple)) else [items]
                return [t.to(device) if isinstance(t, torch.Tensor) else t for t in seq]

            ref_src = req["reference_code"]
            seed = int(req.get("seed", 0))
            warmup = int(req.get("warmup_iters", 4))
            iters = int(req.get("bench_iters", 15))
            allow_tf32 = bool(req.get("allow_tf32", True))

            if op == "PREWARM_BASELINE":
                compiled_ref_mode = str(req.get("compiled_ref_mode", "max-autotune-no-cudagraphs"))
                diff_mode = str(req.get("diff_mode", "differentiable_fb"))
                max_at_cfg = int(req.get("max_autotune_configs", 4))
                timing_lock_path = req.get("gpu_timing_lock_path")

                eval_dir = tempfile.mkdtemp(prefix="kf_prewarm_")
                ref_path = os.path.join(eval_dir, f"ref_mod_{seed}.py")
                with open(ref_path, "w", encoding="utf-8") as f:
                    f.write(ref_src)
                ref_mod_name = f"_kf_ref_{os.getpid()}_{seed}_{time.time_ns()}"
                ref_module = _load_mod(ref_mod_name, ref_path)
                ref_init_args = (
                    _to_device_inputs(ref_module.get_init_inputs()) if hasattr(ref_module, "get_init_inputs") else []
                )
                torch.manual_seed(seed)
                ref_mod = ref_module.Model(*ref_init_args).to(device).eval()
                torch.manual_seed(seed)
                base_inputs = _to_device_inputs(ref_module.get_inputs())
                elem_bytes = _infer_elem_bytes(
                    ref_src,
                    base_inputs=base_inputs,
                    ref_mod=ref_mod,
                    req_elem_bytes=req.get("elem_bytes"),
                    req_dtype=req.get("dtype"),
                )
                ref_hash = make_persistent_baseline_key(
                    reference_code=ref_src,
                    target_arch=arch_key,
                    dtype=req.get("dtype"),
                    allow_tf32=allow_tf32,
                    warmup_iters=warmup,
                    bench_iters=iters,
                    l2_flush_mb=l2_bytes // (1024 * 1024),
                    compiled_ref_mode=compiled_ref_mode,
                )
                if ref_hash in local_compiled_baselines:
                    eager_timing_p, compile_timing_p = local_compiled_baselines[ref_hash]
                    effective_compiled_mode = str(compile_timing_p.get("mode", compiled_ref_mode))
                    ref_hbm_bytes_p = int(local_ref_hbm.get(ref_hash, 0))
                    was_cached = True
                else:
                    with _gpu_timing_lock(timing_lock_path), _tf32_context(allow_tf32):
                        compiled_ref_fn, effective_compiled_mode = compile_reference_module(
                            ref_mod,
                            base_inputs,
                            mode=compiled_ref_mode,
                            allow_tf32=allow_tf32,
                        )
                        compiled_ref = compiled_ref_fn
                        eager_timing_p = benchmark_l2_flushed_events(
                            ref_mod, base_inputs, l2_flush_buf, warmup=warmup, iters=iters
                        )
                        compile_timing_p = benchmark_l2_flushed_events(
                            compiled_ref_fn, base_inputs, l2_flush_buf, warmup=max(warmup, 5), iters=iters
                        )
                        compile_timing_p["mode"] = effective_compiled_mode
                    need_grad = diff_mode not in ("forward_only", "bwd_kernel")
                    ref_hbm_bytes_p = 0
                    try:
                        ref_hbm_inputs = [
                            t.detach().clone().requires_grad_(need_grad)
                            if (isinstance(t, torch.Tensor) and t.is_floating_point())
                            else t
                            for t in base_inputs
                        ]
                        ref_pre_alloc = int(torch.cuda.memory_allocated())
                        ref_hbm_rep = measure_saved_hbm_bytes(
                            ref_mod,
                            ref_hbm_inputs,
                            candidate_source=None,
                            pre_import_alloc_bytes=ref_pre_alloc,
                            ref_param_bytes=0,
                            require_cuda=True,
                        )
                        ref_hbm_bytes_p = int(ref_hbm_rep.get("saved_hbm_bytes", 0))
                    except Exception:
                        ref_hbm_bytes_p = 0
                    local_compiled_baselines[ref_hash] = (eager_timing_p, compile_timing_p)
                    local_ref_hbm[ref_hash] = ref_hbm_bytes_p
                    was_cached = False

                hb_cleanup_p: dict[str, Any] = {}
                hb_timing_p, hb_error_p, hb_cached_p = _eval_or_load_halo_best(
                    req=req,
                    ref_src=ref_src,
                    ref_mod=ref_mod,
                    ref_init_args=ref_init_args,
                    base_inputs=base_inputs,
                    eval_dir=eval_dir,
                    local_halo_best_timings=local_halo_best_timings,
                    arch_key=arch_key,
                    device=device,
                    l2_flush_buf=l2_flush_buf,
                    l2_flush_mb=l2_bytes // (1024 * 1024),
                    seed=seed,
                    warmup=warmup,
                    iters=iters,
                    allow_tf32=allow_tf32,
                    elem_bytes=elem_bytes,
                    max_at_cfg=max_at_cfg,
                    timing_lock_path=timing_lock_path,
                    load_mod_fn=_load_mod,
                    cleanup_state=hb_cleanup_p,
                )
                halo_best_mod = hb_cleanup_p.get("halo_best_mod")
                halo_best_mod_name = hb_cleanup_p.get("halo_best_mod_name")

                result.update(
                    {
                        "baseline_ms": float(compile_timing_p["median_ms"]),
                        "eager_ms": float(eager_timing_p["median_ms"]),
                        "ref_hbm_bytes": int(ref_hbm_bytes_p),
                        "compiled_ref_mode": effective_compiled_mode,
                        "cached": was_cached,
                        "baseline_cached": was_cached,
                        "eager_timing": eager_timing_p,
                        "compile_timing": compile_timing_p,
                        "baseline_cache_key": ref_hash,
                        "allow_tf32": allow_tf32,
                        "eval_wall_ms": round((time.perf_counter() - t_eval0) * 1000.0, 3),
                    }
                )
                if hb_timing_p is not None:
                    result["halo_best_timing"] = hb_timing_p
                    result["halo_best_ms"] = float(hb_timing_p["median_ms"])
                    result["halo_best_cached"] = hb_cached_p
                if hb_error_p:
                    result["halo_best_error"] = hb_error_p
                _send_msg(conn, result)
                continue

            cand_src = req["candidate_code"]
            seed_src = req.get("seed_code")
            max_at_cfg = int(req.get("max_autotune_configs", 4))
            bypass_ast = bool(req.get("bypass_ast_gate", False))
            allow_hybrid_cublas_triton = bool(req.get("allow_hybrid_cublas_triton", False))
            min_bytes = int(req.get("min_bytes_moved", 0))
            flops = int(req.get("flops", 0))
            cached_baseline = _normalize_cached_baseline(
                req.get("cached_baseline"),
                req.get("cached_baseline_ms"),
            )

            if op == "TIERED_EVAL":
                req_max_tier = int(req.get("max_tier", 2))
                compiled_ref_mode = str(req.get("compiled_ref_mode", "max-autotune-no-cudagraphs"))
                diff_mode = str(req.get("diff_mode", "differentiable_fb"))
                t0_ok, t0_patch = _tiered_eval_pre_ast_gate(
                    cand_src,
                    target_arch=arch_key,
                    max_autotune_configs=max_at_cfg,
                    seed_code=seed_src,
                    bypass_ast_gate=bypass_ast,
                    allow_hybrid_cublas_triton=allow_hybrid_cublas_triton,
                    max_tier=req_max_tier,
                    diff_mode=diff_mode,
                    allow_tf32=allow_tf32,
                    compiled_ref_mode=compiled_ref_mode,
                )
                result.update(t0_patch)
                if not t0_ok:
                    result["eval_wall_ms"] = round((time.perf_counter() - t_eval0) * 1000.0, 3)
                    result["total_wall_ms"] = result["eval_wall_ms"]
                    _send_msg(conn, result)
                    continue
            else:
                ast_res = validate_kernel_ast(
                    cand_src,
                    target_arch=compat_arch,
                    max_autotune_configs=max_at_cfg,
                    reject_autotune_bombs=False,
                    strict_silicon_lessons=not bypass_ast,
                    allow_hybrid_cublas_triton=allow_hybrid_cublas_triton,
                )
                result["ast_result"] = ast_res.to_dict()
                if not bypass_ast and not ast_res.passed:
                    result["ast_passed"] = False
                    result["kernels_metadata"] = []
                    result["n_spills"] = 0
                    result["vec4_load_ratio"] = 0.0
                    result["has_v4_ld"] = False
                    result["triton_executed"] = False
                    result["privileged_feedback"] = format_privileged_teacher_feedback(
                        target_arch=arch_key,
                        kernels_meta=[],
                        ast_violations=ast_res.violations,
                    )
                    result["eval_wall_ms"] = round((time.perf_counter() - t_eval0) * 1000.0, 3)
                    _send_msg(conn, result)
                    continue
                result["ast_passed"] = True

            eval_dir = tempfile.mkdtemp(prefix="kf_eval_")
            ref_path = os.path.join(eval_dir, f"ref_mod_{seed}.py")
            cand_path = os.path.join(eval_dir, f"cand_mod_{seed}.py")
            with open(ref_path, "w", encoding="utf-8") as f:
                f.write(ref_src)

            ref_mod_name = f"_kf_ref_{os.getpid()}_{seed}_{time.time_ns()}"
            cand_mod_name = f"_kf_cand_{os.getpid()}_{seed}_{time.time_ns()}"
            ref_module = _load_mod(ref_mod_name, ref_path)
            ref_init_args = (
                _to_device_inputs(ref_module.get_init_inputs()) if hasattr(ref_module, "get_init_inputs") else []
            )
            torch.manual_seed(seed)
            ref_mod = ref_module.Model(*ref_init_args).to(device).eval()
            torch.manual_seed(seed)
            base_inputs = _to_device_inputs(ref_module.get_inputs())
            if hasattr(ref_module, "get_micro_inputs"):
                torch.manual_seed(seed)
                micro_inputs = _to_device_inputs(ref_module.get_micro_inputs())
            ref_param_bytes = sum(p.numel() * p.element_size() for p in ref_mod.parameters())
            pre_import_alloc = int(torch.cuda.memory_allocated())

            elem_bytes = _infer_elem_bytes(
                ref_src,
                base_inputs=base_inputs,
                ref_mod=ref_mod,
                req_elem_bytes=req.get("elem_bytes"),
                req_dtype=req.get("dtype"),
            )
            capped_src, at_report = cap_autotune_configs(
                cand_src,
                target_arch=arch_key,
                max_configs=max_at_cfg,
                elem_bytes=elem_bytes,
            )
            result["autotune_report"] = at_report.to_dict()
            with open(cand_path, "w", encoding="utf-8") as f:
                f.write(capped_src)

            cand_module = _load_mod(cand_mod_name, cand_path)
            # Always initialize ModelNew with reference init args (never let candidate get_init_inputs() spoof args).
            cand_init_args = [t.clone() if isinstance(t, torch.Tensor) else copy.deepcopy(t) for t in ref_init_args]
            torch.manual_seed(seed)
            cand_mod = cand_module.ModelNew(*cand_init_args).to(device).eval()

            ref_sd = ref_mod.state_dict()
            cand_sd = cand_mod.state_dict()
            with torch.no_grad():
                for k, v in cand_sd.items():
                    if k in ref_sd and tuple(ref_sd[k].shape) == tuple(v.shape):
                        v.copy_(ref_sd[k].to(dtype=v.dtype, device=v.device))

            if op == "TIERED_EVAL":
                seed_load_error: str | None = None
                if seed_src:
                    try:
                        seed_path = os.path.join(eval_dir, f"seed_mod_{seed}.py")
                        capped_seed, _ = cap_autotune_configs(
                            seed_src,
                            target_arch=arch_key,
                            max_configs=max_at_cfg,
                            elem_bytes=elem_bytes,
                        )
                        with open(seed_path, "w", encoding="utf-8") as f:
                            f.write(capped_seed)
                        seed_mod_name = f"_kf_seed_{os.getpid()}_{seed}_{time.time_ns()}"
                        seed_module = _load_mod(seed_mod_name, seed_path)
                        seed_init_args = [
                            t.clone() if isinstance(t, torch.Tensor) else copy.deepcopy(t) for t in ref_init_args
                        ]
                        torch.manual_seed(seed)
                        seed_mod = seed_module.ModelNew(*seed_init_args).to(device).eval()
                        seed_sd = seed_mod.state_dict()
                        with torch.no_grad():
                            for k, v in seed_sd.items():
                                if k in ref_sd and tuple(ref_sd[k].shape) == tuple(v.shape):
                                    v.copy_(ref_sd[k].to(dtype=v.dtype, device=v.device))
                    except Exception as seed_exc:
                        seed_mod = None
                        seed_src = None
                        seed_load_error = f"{type(seed_exc).__name__}: {seed_exc}"
                        logger.warning(
                            "TIERED_EVAL seed_code failed to load/instantiate; degrading cleanly to seed_mod=None, seed_src=None (%s)",
                            seed_load_error,
                        )

                req_max_tier = int(req.get("max_tier", 2))
                compiled_ref_mode = str(req.get("compiled_ref_mode", "max-autotune-no-cudagraphs"))
                diff_mode = str(req.get("diff_mode", "differentiable_fb"))
                require_backward_in_tier2 = bool(req.get("require_backward_in_tier2", False))
                timing_lock_path = req.get("gpu_timing_lock_path")
                ref_hash = make_persistent_baseline_key(
                    reference_code=ref_src,
                    target_arch=arch_key,
                    dtype=req.get("dtype"),
                    allow_tf32=allow_tf32,
                    warmup_iters=warmup,
                    bench_iters=iters,
                    l2_flush_mb=l2_bytes // (1024 * 1024),
                    compiled_ref_mode=compiled_ref_mode,
                )

                compiled_ref_fn: Any = None
                eager_timing_t: dict[str, Any] | None = None
                compile_timing_t: dict[str, Any] | None = None
                cached_ref_hbm_t: int | None = None
                effective_compiled_mode = compiled_ref_mode
                if cached_baseline is not None:
                    eager_timing_t = cached_baseline.get("eager_timing")
                    compile_timing_t = cached_baseline.get("compile_timing")
                    if "ref_hbm_bytes" in cached_baseline and int(cached_baseline.get("ref_hbm_bytes") or 0) > 0:
                        cached_ref_hbm_t = int(cached_baseline["ref_hbm_bytes"])
                    effective_compiled_mode = str((compile_timing_t or {}).get("mode", compiled_ref_mode))
                    result["baseline_cached"] = True
                elif ref_hash in local_compiled_baselines:
                    eager_timing_t, compile_timing_t = local_compiled_baselines[ref_hash]
                    if ref_hash in local_ref_hbm and local_ref_hbm[ref_hash] > 0:
                        cached_ref_hbm_t = local_ref_hbm[ref_hash]
                    effective_compiled_mode = str(compile_timing_t.get("mode", compiled_ref_mode))
                    result["baseline_cached"] = True
                elif req_max_tier >= 2:
                    with _gpu_timing_lock(timing_lock_path), _tf32_context(allow_tf32):
                        compiled_ref_fn, effective_compiled_mode = compile_reference_module(
                            ref_mod,
                            base_inputs,
                            mode=compiled_ref_mode,
                            allow_tf32=allow_tf32,
                        )
                        compiled_ref = compiled_ref_fn
                        eager_timing_t = benchmark_l2_flushed_events(
                            ref_mod, base_inputs, l2_flush_buf, warmup=warmup, iters=iters
                        )
                        compile_timing_t = benchmark_l2_flushed_events(
                            compiled_ref_fn, base_inputs, l2_flush_buf, warmup=max(warmup, 5), iters=iters
                        )
                        compile_timing_t["mode"] = effective_compiled_mode
                    local_compiled_baselines[ref_hash] = (eager_timing_t, compile_timing_t)
                    result["baseline_cached"] = False
                else:
                    result["baseline_cached"] = False

                hb_timing_t: dict[str, Any] | None = None
                hb_error_t: str | None = None
                hb_cached_t = False
                if req_max_tier >= 2:
                    hb_cleanup_t: dict[str, Any] = {}
                    hb_timing_t, hb_error_t, hb_cached_t = _eval_or_load_halo_best(
                        req=req,
                        ref_src=ref_src,
                        ref_mod=ref_mod,
                        ref_init_args=ref_init_args,
                        base_inputs=base_inputs,
                        eval_dir=eval_dir,
                        local_halo_best_timings=local_halo_best_timings,
                        arch_key=arch_key,
                        device=device,
                        l2_flush_buf=l2_flush_buf,
                        l2_flush_mb=l2_bytes // (1024 * 1024),
                        seed=seed,
                        warmup=warmup,
                        iters=iters,
                        allow_tf32=allow_tf32,
                        elem_bytes=elem_bytes,
                        max_at_cfg=max_at_cfg,
                        timing_lock_path=timing_lock_path,
                        load_mod_fn=_load_mod,
                        cleanup_state=hb_cleanup_t,
                    )
                    halo_best_mod = hb_cleanup_t.get("halo_best_mod")
                    halo_best_mod_name = hb_cleanup_t.get("halo_best_mod_name")

                if req_max_tier >= 3 and compiled_ref_fn is None:
                    compiled_ref_fn, effective_compiled_mode = compile_reference_module(
                        ref_mod,
                        base_inputs,
                        mode=effective_compiled_mode,
                        allow_tf32=allow_tf32,
                    )
                    compiled_ref = compiled_ref_fn

                ext_base_ms = (
                    float(compile_timing_t["median_ms"])
                    if compile_timing_t is not None and "median_ms" in compile_timing_t
                    else None
                )
                if cached_ref_hbm_t is None and req.get("cached_ref_hbm_bytes") is not None:
                    cached_ref_hbm_t = int(req["cached_ref_hbm_bytes"])
                tiered = verify_tiered(
                    candidate_code=cand_src,
                    ref_mod=ref_mod,
                    cand_mod=cand_mod,
                    seed_mod=seed_mod,
                    seed_code=seed_src,
                    base_inputs=base_inputs,
                    micro_inputs=micro_inputs,
                    compiled_ref_mod=compiled_ref_fn,
                    target_arch=arch_key,
                    max_tier=req_max_tier,
                    max_autotune_configs=max_at_cfg,
                    bypass_ast_gate=bypass_ast,
                    allow_hybrid_cublas_triton=allow_hybrid_cublas_triton,
                    seed=seed,
                    max_micro_n=int(req.get("max_micro_n", 512)),
                    max_signed_bias=float(req.get("max_signed_bias", 2e-3)),
                    doc_boundary_arg=req.get("doc_boundary_arg"),
                    doc_seq_dim=int(req.get("doc_seq_dim", 1)),
                    diff_mode=diff_mode,
                    allow_tf32=allow_tf32,
                    warmup_iters=warmup,
                    bench_iters=iters,
                    cached_baseline_ms=ext_base_ms,
                    baseline_cached=bool(result.get("baseline_cached", False)),
                    cached_ref_hbm_bytes=cached_ref_hbm_t,
                    l2_flush_buf=l2_flush_buf,
                    pre_import_alloc_bytes=pre_import_alloc,
                    ref_param_bytes=ref_param_bytes,
                    require_cuda_hbm=True,
                    require_backward_in_tier2=require_backward_in_tier2,
                    gpu_timing_lock_path=timing_lock_path,
                )
                if not seed_load_error and tiered.get("seed_load_error"):
                    seed_load_error = str(tiered["seed_load_error"])
                t2_dict = tiered.get("tier2")
                if isinstance(t2_dict, dict) and int(t2_dict.get("ref_hbm_bytes") or 0) > 0:
                    local_ref_hbm[ref_hash] = int(t2_dict["ref_hbm_bytes"])

                kernels_meta_t: list[CompiledKernelMetadata] = []
                triton_executed_t = False
                no_triton_exec_t = False
                runtime_case_reports: list[dict[str, Any]] = []
                if tiered.get("highest_tier_passed", -1) >= 1 and cand_mod is not None and base_inputs is not None:
                    with torch.no_grad():
                        cap_out_t, compiled_kernels_t = capture_compiled_kernels_during(cand_mod, *base_inputs)
                        torch.cuda.synchronize()
                        cap_bytes_t = _tensor_list_nbytes(_flatten_outputs(cap_out_t)) + _tensor_list_nbytes(
                            base_inputs
                        )
                        del cap_out_t
                        _maybe_empty_cuda_cache(cap_bytes_t)
                    kernels_meta_t = [extract_kernel_metadata(ck, target_arch=arch_key) for ck in compiled_kernels_t]
                    if not bypass_ast:
                        triton_executed_t, no_triton_exec_t = enforce_compiled_kernel_execution(
                            compiled_kernels_t,
                            runtime_case_reports,
                            kernels_meta=kernels_meta_t,
                        )
                        if not triton_executed_t:
                            tiered["passed"] = False
                            tiered["failed_tier"] = 1
                            tiered["highest_tier_passed"] = min(int(tiered.get("highest_tier_passed", 0)), 0)
                            tiered["error"] = runtime_case_reports[-1]["error"]
                            if isinstance(tiered.get("tier1"), dict):
                                tiered["tier1"]["passed"] = False
                                tiered["tier1"]["runtime_kernel_execution"] = runtime_case_reports[-1]
                    else:
                        triton_executed_t = bool(compiled_kernels_t)

                n_spills_t = sum(km.n_spills for km in kernels_meta_t)
                vec4_ratio_t = min((km.ptx.vec4_load_ratio for km in kernels_meta_t), default=0.0)
                has_v4_ld_t = any(
                    km.ptx.ld_global_v4_count > 0 or km.ptx.vec4_load_ratio >= 0.25 for km in kernels_meta_t
                )
                kernels_meta_dicts_t = [km.to_dict() for km in kernels_meta_t]
                privileged_feedback_t = _build_tiered_privileged_feedback(
                    target_arch=arch_key,
                    tiered_receipt=tiered,
                    kernels_meta=kernels_meta_t,
                    autotune_report=at_report,
                    compile_timing=compile_timing_t,
                    eager_timing=eager_timing_t,
                    extra_case_reports=runtime_case_reports,
                    seed_load_error=seed_load_error,
                )

                result.update(tiered)
                result["correctness_passed"] = bool(tiered["passed"])
                result["allow_tf32"] = allow_tf32
                result["compiled_ref_mode"] = effective_compiled_mode
                result["diff_mode"] = diff_mode
                result["baseline_cache_key"] = ref_hash
                result["kernels_metadata"] = kernels_meta_dicts_t
                result["n_spills"] = int(n_spills_t)
                result["vec4_load_ratio"] = float(vec4_ratio_t)
                result["has_v4_ld"] = bool(has_v4_ld_t)
                result["triton_executed"] = bool(triton_executed_t)
                result["no_triton_kernel_executed"] = bool(no_triton_exec_t)
                result["privileged_feedback"] = privileged_feedback_t
                if isinstance(result.get("tier2"), dict):
                    result["tier2"]["kernels_metadata"] = kernels_meta_dicts_t
                    result["tier2"]["n_spills"] = int(n_spills_t)
                    result["tier2"]["vec4_load_ratio"] = float(vec4_ratio_t)
                    result["tier2"]["has_v4_ld"] = bool(has_v4_ld_t)
                if seed_load_error:
                    result["seed_load_error"] = seed_load_error
                if eager_timing_t is not None:
                    result["eager_timing"] = eager_timing_t
                    eager_ms_t = _extract_median_ms(eager_timing_t)
                    if eager_ms_t is not None:
                        result["eager_ms"] = eager_ms_t
                if compile_timing_t is not None:
                    result["compile_timing"] = compile_timing_t
                if hb_timing_t is not None:
                    result["halo_best_timing"] = hb_timing_t
                    result["halo_best_ms"] = float(hb_timing_t["median_ms"])
                    result["halo_best_cached"] = hb_cached_t
                if hb_error_t:
                    result["halo_best_error"] = hb_error_t
                result["eval_wall_ms"] = round((time.perf_counter() - t_eval0) * 1000.0, 3)
                _send_msg(conn, result)
                continue

            case_reports: list[dict[str, Any]] = []
            all_passed = True
            has_nan_inf = False

            with torch.no_grad():
                for case_name, case_inputs in iter_five_verified_cases(ref_mod, base_inputs, seed):
                    ref_out = ref_mod(*case_inputs)
                    cand_out = cand_mod(*case_inputs)
                    torch.cuda.synchronize()
                    ok, max_abs, rel_l2, nan_inf, err_msg = check_tensor_parity(cand_out, ref_out)
                    if not ok:
                        all_passed = False
                    if nan_inf:
                        has_nan_inf = True
                    case_bytes = (
                        _tensor_list_nbytes(case_inputs)
                        + _tensor_list_nbytes(_flatten_outputs(ref_out))
                        + _tensor_list_nbytes(_flatten_outputs(cand_out))
                    )
                    case_reports.append(
                        {
                            "case": case_name,
                            "shapes": [list(t.shape) if isinstance(t, torch.Tensor) else str(t) for t in case_inputs],
                            "non_contiguous_any": any(
                                isinstance(t, torch.Tensor) and not t.is_contiguous() for t in case_inputs
                            ),
                            "passed": ok,
                            "max_abs": round(max_abs, 6) if math.isfinite(max_abs) else "inf",
                            "rel_l2": round(rel_l2, 6) if math.isfinite(rel_l2) else "inf",
                            "error": err_msg,
                        }
                    )
                    ref_out = None
                    cand_out = None
                    if case_name != "canonical":
                        case_inputs = None
                    _maybe_empty_cuda_cache(case_bytes)

            with torch.no_grad():
                cap_out, compiled_kernels = capture_compiled_kernels_during(cand_mod, *base_inputs)
                torch.cuda.synchronize()
                cap_bytes = _tensor_list_nbytes(_flatten_outputs(cap_out)) + _tensor_list_nbytes(base_inputs)
                del cap_out
                _maybe_empty_cuda_cache(cap_bytes)

            kernels_meta = [extract_kernel_metadata(ck, target_arch=arch_key) for ck in compiled_kernels]
            executed_triton, no_triton_exec = enforce_compiled_kernel_execution(
                compiled_kernels,
                case_reports,
                kernels_meta=None if bypass_ast else kernels_meta,
            )
            if not executed_triton:
                all_passed = False

            result["case_reports"] = case_reports
            result["correctness_passed"] = all_passed
            result["has_nan_inf"] = has_nan_inf
            result["no_triton_kernel_executed"] = no_triton_exec
            result["triton_executed"] = bool(executed_triton)
            result["kernels_metadata"] = [km.to_dict() for km in kernels_meta]

            cand_timing = None
            compiled_ref_mode = str(req.get("compiled_ref_mode", "max-autotune-no-cudagraphs"))
            ref_hash = make_persistent_baseline_key(
                reference_code=ref_src,
                target_arch=arch_key,
                dtype=f"eb{elem_bytes}",
                allow_tf32=allow_tf32,
                warmup_iters=warmup,
                bench_iters=iters,
                l2_flush_mb=l2_bytes // (1024 * 1024),
                compiled_ref_mode=compiled_ref_mode,
            )
            timing_lock_path = req.get("gpu_timing_lock_path")
            compiled_ref_ready = None
            need_baseline = cached_baseline is None and ref_hash not in local_compiled_baselines
            if need_baseline:
                # Run CPU-heavy torch.compile / Inductor compilation OUTSIDE the GPU timing lock so parallel workers
                # compile concurrently while GPU L2-flushed timing stays strictly serialized.
                compiled_ref_ready, compiled_ref_mode = compile_reference_module(
                    ref_mod,
                    base_inputs,
                    mode=compiled_ref_mode,
                    allow_tf32=allow_tf32,
                )
                compiled_ref = compiled_ref_ready

            with _gpu_timing_lock(timing_lock_path), _tf32_context(allow_tf32):
                if not need_baseline:
                    gpu_clock_ramp_warmup(baseline_cached=True, device=device)
                cand_timing = benchmark_l2_flushed_events(
                    cand_mod, base_inputs, l2_flush_buf, warmup=warmup, iters=iters
                )
                result["candidate_timing"] = cand_timing

                if cached_baseline is not None:
                    eager_timing = cached_baseline["eager_timing"]
                    compile_timing = cached_baseline["compile_timing"]
                    result["baseline_cached"] = True
                elif ref_hash in local_compiled_baselines:
                    eager_timing, compile_timing = local_compiled_baselines[ref_hash]
                    result["baseline_cached"] = True
                else:
                    eager_timing = benchmark_l2_flushed_events(
                        ref_mod, base_inputs, l2_flush_buf, warmup=warmup, iters=iters
                    )
                    compile_timing = benchmark_l2_flushed_events(
                        compiled_ref_ready, base_inputs, l2_flush_buf, warmup=max(warmup, 5), iters=iters
                    )
                    compile_timing["mode"] = compiled_ref_mode
                    local_compiled_baselines[ref_hash] = (eager_timing, compile_timing)
                    result["baseline_cached"] = False

            result["eager_timing"] = eager_timing
            result["compile_timing"] = compile_timing
            result["baseline_cache_key"] = ref_hash
            result["allow_tf32"] = allow_tf32

            uses_dot = any(km.ptx.wgmma_count > 0 or km.ptx.mma_sync_count > 0 for km in kernels_meta)
            n_spills = sum(km.n_spills for km in kernels_meta)
            local_ops = sum(km.ptx.st_local_count + km.ptx.ld_local_count for km in kernels_meta)
            vec_ratio = min((km.ptx.vec4_load_ratio for km in kernels_meta), default=0.0)
            has_wgmma = any(km.ptx.wgmma_count > 0 for km in kernels_meta)
            has_mma_sync = any(km.ptx.mma_sync_count > 0 for km in kernels_meta)

            feedback = format_privileged_teacher_feedback(
                target_arch=arch_key,
                kernels_meta=kernels_meta,
                candidate_ms=cand_timing["median_ms"],
                compile_ms=compile_timing["median_ms"],
                eager_ms=eager_timing["median_ms"],
                case_reports=case_reports,
                autotune_report=at_report,
            )
            result["privileged_feedback"] = feedback

            if min_bytes > 0 and flops > 0:
                rw = compute_roofline_reward(
                    ast_passed=True,
                    correctness_passed=all_passed,
                    crashed_or_timed_out=False,
                    has_nan_or_inf=has_nan_inf,
                    candidate_ms=cand_timing["median_ms"],
                    compile_ms=compile_timing["median_ms"],
                    eager_ms=eager_timing["median_ms"],
                    min_bytes_moved=min_bytes,
                    flops=flops,
                    target_arch=compat_arch,
                    n_spills=n_spills,
                    local_mem_ops=local_ops,
                    vec4_load_ratio=vec_ratio,
                    uses_dot=uses_dot,
                    has_wgmma=has_wgmma,
                    has_mma_sync=has_mma_sync,
                    privileged_feedback=feedback,
                )
                result["reward_breakdown"] = rw.to_dict()

        except Exception as exc:
            err_tb = traceback.format_exc()
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["traceback"] = err_tb[-1200:]
            result["crashed"] = True

            healthy = False
            try:
                gc.collect()
                torch.cuda.empty_cache()
                probe = torch.empty(1, device=device, dtype=torch.float32)
                probe.fill_(1.0)
                torch.cuda.synchronize()
                healthy = True
            except Exception:
                healthy = False

            result["sticky_cuda_error"] = not healthy
            result["privileged_feedback"] = format_privileged_teacher_feedback(
                target_arch=arch_key,
                kernels_meta=[],
                crash_info=result["error"],
            )
            result["eval_wall_ms"] = round((time.perf_counter() - t_eval0) * 1000.0, 3)
            _send_msg(conn, result)
            if not healthy:
                must_exit = True
        finally:
            del (
                ref_mod,
                cand_mod,
                seed_mod,
                halo_best_mod,
                compiled_ref,
                base_inputs,
                micro_inputs,
                case_inputs,
                ref_out,
                cand_out,
            )
            if ref_mod_name:
                sys.modules.pop(ref_mod_name, None)
            if cand_mod_name:
                sys.modules.pop(cand_mod_name, None)
            if seed_mod_name:
                sys.modules.pop(seed_mod_name, None)
            if halo_best_mod_name:
                sys.modules.pop(halo_best_mod_name, None)
            if eval_dir:
                shutil.rmtree(eval_dir, ignore_errors=True)
            gc.collect()
            torch.cuda.empty_cache()
            if must_exit:
                os._exit(99)

        if result.get("crashed"):
            continue
        result["eval_wall_ms"] = round((time.perf_counter() - t_eval0) * 1000.0, 3)
        _send_msg(conn, result)


def _run_forkserver_loop(send_fn: Any, recv_fn: Any, poll_fn: Any, sock_path: str, l2_flush_mb: int) -> None:
    """Clean CPU-side forkserver loop: pre-imports Triton once without initializing CUDA before fork."""
    import triton  # noqa: F401, PLC0415 — GPU runtime dep warmed pre-fork
    import triton.language  # noqa: F401, PLC0415 — GPU runtime dep warmed pre-fork

    if torch.cuda.is_initialized():
        raise RuntimeError("Zygote forkserver must never initialize CUDA before fork")
    send_fn({"type": "FORKSERVER_READY", "pid": os.getpid()})

    while True:
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
                if pid <= 0:
                    break
            except ChildProcessError:
                break

        if not poll_fn(0.05):
            continue
        try:
            msg = recv_fn()
        except (EOFError, OSError):
            break
        cmd = msg.get("cmd")
        if cmd == "SHUTDOWN":
            break
        if cmd == "FORK":
            wid = int(msg["worker_id"])
            worker_cache = msg.get("triton_cache_dir")
            t0 = time.perf_counter()
            pid = os.fork()
            if pid == 0:
                try:
                    _worker_main_loop(sock_path, wid, l2_flush_mb, triton_cache_dir=worker_cache)
                except Exception:
                    traceback.print_exc()
                finally:
                    os._exit(0)
            else:
                fork_ms = (time.perf_counter() - t0) * 1000.0
                send_fn({"type": "FORKED", "worker_id": wid, "pid": pid, "fork_ms": round(fork_ms, 2)})


def _zygote_forkserver_main(ctrl_conn: Any, sock_path: str, l2_flush_mb: int) -> None:
    """Pipe-backed CPU forkserver entrypoint (kept for compatibility with Pipe-based callers)."""
    _run_forkserver_loop(ctrl_conn.send, ctrl_conn.recv, ctrl_conn.poll, sock_path, l2_flush_mb)


def _zygote_forkserver_socket_main(ctrl_sock_path: str, sock_path: str, l2_flush_mb: int) -> None:
    """Isolated AF_UNIX CPU forkserver entrypoint; avoids mp.spawn re-importing __main__ modules."""
    ctrl_conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    ctrl_conn.connect(ctrl_sock_path)
    try:

        def _poll(timeout_s: float) -> bool:
            rlist, _, _ = select.select([ctrl_conn], [], [], timeout_s)
            return bool(rlist)

        _run_forkserver_loop(
            lambda payload: _send_msg(ctrl_conn, payload),
            lambda: _recv_msg(ctrl_conn),
            _poll,
            sock_path,
            l2_flush_mb,
        )
    finally:
        with contextlib.suppress(Exception):
            ctrl_conn.close()


@contextlib.contextmanager
def _gpu_timing_lock(lock_path: str | None) -> Any:
    """Cross-process exclusive lock serializing GPU L2-flushed timing while keeping CPU/Triton compile parallel."""
    if not lock_path:
        yield
        return
    parent = os.path.dirname(lock_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def make_persistent_baseline_key(
    *,
    reference_code: str,
    target_arch: str,
    dtype: str | None = None,
    allow_tf32: bool = True,
    warmup_iters: int = 4,
    bench_iters: int = 15,
    l2_flush_mb: int = 160,
    compiled_ref_mode: str = "max-autotune-no-cudagraphs",
    device_sku: str | None = None,
) -> str:
    """Deterministic key for persistent baseline timings over (problem_hash, arch, sku, dtype, allow_tf32, mode)."""
    prob_hash = hashlib.sha256(reference_code.encode("utf-8")).hexdigest()[:24]
    arch_norm = resolve_verifier_hardware_spec(target_arch).arch_key
    sku_norm = str(device_sku or "").strip().lower()
    if not sku_norm and torch.cuda.is_available():
        with contextlib.suppress(Exception):
            sku_norm = re.sub(r"\s+", "_", torch.cuda.get_device_name(0).strip().lower())
    dtype_norm = str(dtype or "").strip().lower()
    if not dtype_norm or dtype_norm in ("auto", "none"):
        dtype_norm = f"eb{_infer_elem_bytes(reference_code)}"
    mode_norm = str(compiled_ref_mode or "max-autotune-no-cudagraphs").strip()
    raw = (
        f"{prob_hash}|{arch_norm}|{dtype_norm}|tf32={int(bool(allow_tf32))}|"
        f"w={int(warmup_iters)}|i={int(bench_iters)}|l2={int(l2_flush_mb)}"
    )
    if sku_norm:
        raw = f"{raw}|sku={sku_norm}"
    if mode_norm != "max-autotune-no-cudagraphs":
        raw = f"{raw}|mode={mode_norm}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def make_halo_best_timing_key(
    *,
    reference_code: str,
    halo_best_code: str,
    target_arch: str,
    dtype: str | None = None,
    allow_tf32: bool = True,
    warmup_iters: int = 4,
    bench_iters: int = 15,
    l2_flush_mb: int = 160,
    device_sku: str | None = None,
) -> str:
    """Deterministic SHA-256 hex key for Halo-Best baseline timings over normalized code and timing regime."""
    ref_hash = normalized_code_ast_hash(reference_code)
    hb_hash = normalized_code_ast_hash(halo_best_code)
    arch_norm = resolve_verifier_hardware_spec(target_arch).arch_key
    sku_norm = str(device_sku or "").strip().lower()
    if not sku_norm and torch.cuda.is_available():
        with contextlib.suppress(Exception):
            sku_norm = re.sub(r"\s+", "_", torch.cuda.get_device_name(0).strip().lower())
    dtype_norm = str(dtype or "").strip().lower()
    if not dtype_norm or dtype_norm in ("auto", "none"):
        dtype_norm = f"eb{_infer_elem_bytes(reference_code)}"
    raw = (
        f"halo_best|{ref_hash}|{hb_hash}|{arch_norm}|{dtype_norm}|tf32={int(bool(allow_tf32))}|"
        f"w={int(warmup_iters)}|i={int(bench_iters)}|l2={int(l2_flush_mb)}"
    )
    if sku_norm:
        raw = f"{raw}|sku={sku_norm}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class PersistentBaselineCache:
    """Atomic JSON-backed persistent cache for torch.compile reference timings keyed by (problem, arch, dtype, tf32)."""

    def __init__(self, path: str | os.PathLike[str] | None) -> None:
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self._entries: dict[str, dict[str, Any]] = {}
        self.file_path: str | None = None
        if path is not None and str(path).strip():
            raw_p = os.path.abspath(os.fspath(path))
            if os.path.isdir(raw_p) or str(path).endswith(os.sep) or not os.path.splitext(raw_p)[1]:
                os.makedirs(raw_p, exist_ok=True)
                self.file_path = os.path.join(raw_p, "baseline_cache.json")
            else:
                self.file_path = raw_p
            self.reload()

    def reload(self) -> int:
        if not self.file_path or not os.path.isfile(self.file_path):
            return len(self._entries)
        with self._lock:
            try:
                with open(self.file_path, encoding="utf-8") as fh:
                    payload = json.load(fh)
                if isinstance(payload, dict):
                    loaded: dict[str, dict[str, Any]] = {}
                    for k, v in payload.items():
                        norm = _normalize_cached_baseline(v)
                        if norm is not None:
                            loaded[str(k)] = norm
                    self._entries.update(loaded)
            except Exception:
                logger.debug("Ignoring unreadable persistent baseline cache at %s", self.file_path, exc_info=True)
            return len(self._entries)

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            val = self._entries.get(key)
            if val is not None:
                self.hits += 1
                return copy.deepcopy(val)
            self.misses += 1
            return None

    def put(self, key: str, baseline: float | dict[str, Any]) -> dict[str, Any]:
        norm = _normalize_cached_baseline(baseline)
        if norm is None:
            raise ValueError(f"Invalid baseline timing entry: {baseline!r}")
        with self._lock:
            self._entries[key] = norm
            if self.file_path:
                self._persist_locked()
            return copy.deepcopy(norm)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._entries)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _persist_locked(self) -> None:
        assert self.file_path is not None
        parent = os.path.dirname(self.file_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        lock_file = f"{self.file_path}.lock"
        with open(lock_file, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                merged: dict[str, dict[str, Any]] = {}
                if os.path.isfile(self.file_path):
                    with contextlib.suppress(Exception):
                        with open(self.file_path, encoding="utf-8") as existing_fh:
                            raw = json.load(existing_fh)
                        if isinstance(raw, dict):
                            for k, v in raw.items():
                                norm = _normalize_cached_baseline(v)
                                if norm is not None:
                                    merged[str(k)] = norm
                merged.update(self._entries)
                self._entries = merged
                fd, tmp_path = tempfile.mkstemp(prefix=".kf_base_", suffix=".json", dir=parent or None)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as tmp_fh:
                        json.dump(merged, tmp_fh, indent=2, sort_keys=True)
                        tmp_fh.write("\n")
                    os.replace(tmp_path, self.file_path)
                except Exception:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_path)
                    raise
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def run_parallel_compile_serialized_timing(
    items: Sequence[Any],
    compile_fn: Callable[[Any], Any],
    time_fn: Callable[[Any, Any], Any],
    *,
    max_workers: int = 4,
    gpu_timing_lock: threading.Lock | None = None,
) -> list[Any]:
    """Run ``compile_fn`` concurrently across ``max_workers`` while serializing ``time_fn`` under ``gpu_timing_lock``."""
    n = len(items)
    if n == 0:
        return []
    lock = gpu_timing_lock if gpu_timing_lock is not None else threading.Lock()
    workers = max(1, min(int(max_workers), n))
    if workers == 1:
        out = []
        for item in items:
            compiled = compile_fn(item)
            with lock:
                out.append(time_fn(item, compiled))
        return out

    def _run_one(item: Any) -> Any:
        compiled = compile_fn(item)
        with lock:
            return time_fn(item, compiled)

    results: list[Any] = [None] * n
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one, item): idx for idx, item in enumerate(items)}
        for fut in concurrent.futures.as_completed(futs):
            results[futs[fut]] = fut.result()
    return results


@dataclass
class _WorkerSlot:
    worker_id: int
    pid: int
    conn: socket.socket
    cuda_init_ms: float
    gpu_name: str
    arch_key: str
    proc: subprocess.Popen[bytes] | None = None
    eval_count: int = 0
    triton_cache_dir: str = ""


class CUDAZygotePool:
    """Persistent pre-warmed CUDA worker pool with warm standby failover, worker recycling, and private Triton caches."""

    def __init__(
        self,
        num_workers: int = 1,
        standby_workers: int = 1,
        l2_flush_mb: int = 160,
        eval_timeout_s: float = 40.0,
        *,
        max_evals_per_worker: int = 128,
        allow_tf32: bool = True,
        worker_start_method: str = "spawn",
        baseline_cache_path: str | None = None,
        compile_workers: int | None = None,
    ) -> None:
        eff_workers = max(1, int(num_workers))
        if compile_workers is not None:
            eff_workers = max(eff_workers, int(compile_workers))
        self.num_workers = eff_workers
        self.compile_workers = max(1, int(compile_workers)) if compile_workers is not None else eff_workers
        self.standby_workers = max(0, int(standby_workers))
        self.l2_flush_mb = max(128, int(l2_flush_mb))
        self.eval_timeout_s = float(eval_timeout_s)
        self.max_evals_per_worker = max(0, int(max_evals_per_worker))
        self.allow_tf32 = bool(allow_tf32)
        self.worker_start_method = str(worker_start_method)
        self.baseline_cache_path = baseline_cache_path

        self._tmpdir = tempfile.mkdtemp(prefix="kf_zygote_")
        self._gpu_timing_lock_path = os.path.join(self._tmpdir, "gpu_timing.lock")
        self._sock_path = os.path.join(self._tmpdir, "pool.sock")
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(self._sock_path)
        self._listener.listen(max(16, self.num_workers * 4))
        self._listener.settimeout(0.25)

        halo_pkg_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        )
        self._sub_env = os.environ.copy()
        cur_pp = self._sub_env.get("PYTHONPATH", "")
        self._sub_env["PYTHONPATH"] = f"{halo_pkg_root}:{cur_pp}" if cur_pp else halo_pkg_root

        t_boot0 = time.perf_counter()
        self._lock = threading.Lock()
        self._spawn_lock = threading.Lock()
        self._next_wid = 0
        self._active: list[_WorkerSlot] = []
        self._slot_queue: queue.Queue[_WorkerSlot] = queue.Queue()
        self._standby: list[_WorkerSlot] = []
        self._replenish_threads: list[threading.Thread] = []
        self._persistent_cache = PersistentBaselineCache(baseline_cache_path)
        self._baseline_cache: dict[str, dict[str, Any]] = self._persistent_cache.snapshot()
        self._halo_best_cache: dict[str, dict[str, Any]] = {}
        self._closed = False
        self.forkserver_boot_ms = 0.0
        self.workers_recycled = 0

        try:
            for _ in range(self.num_workers):
                slot = self._spawn_worker_sync()
                self._active.append(slot)
                self._slot_queue.put(slot)
            for _ in range(self.standby_workers):
                self._standby.append(self._spawn_worker_sync())
        except Exception:
            self.close()
            raise
        self.total_startup_ms = round((time.perf_counter() - t_boot0) * 1000.0, 2)
        self.forkserver_boot_ms = self.total_startup_ms

    def __enter__(self) -> CUDAZygotePool:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _checkout_slot(self, timeout_s: float | None = None) -> _WorkerSlot:
        slot = self._slot_queue.get(timeout=timeout_s)
        with self._lock:
            if slot in self._active:
                self._active.remove(slot)
        return slot

    def _checkin_slot(self, slot: _WorkerSlot) -> None:
        with self._lock:
            if self._closed:
                self._kill_slot(slot)
                return
            self._active.append(slot)
        self._slot_queue.put(slot)

    def _maybe_recycle_slot(self, slot: _WorkerSlot) -> tuple[_WorkerSlot, bool, float, str]:
        """Recycle worker cleanly once eval_count reaches max_evals_per_worker to bound CUmodule/cache growth."""
        if self.max_evals_per_worker <= 0 or slot.eval_count < self.max_evals_per_worker:
            return slot, False, 0.0, ""
        with contextlib.suppress(Exception):
            _send_msg(slot.conn, {"op": "SHUTDOWN"})
            _recv_msg(slot.conn, timeout=1.0)
        new_slot, rec_ms, rec_mode = self._recover_worker(slot)
        with self._lock:
            self.workers_recycled += 1
        return new_slot, True, rec_ms, f"recycle:{rec_mode}"

    def register_cached_baseline(
        self,
        *,
        reference_code: str,
        arch_key: str,
        warmup_iters: int = 4,
        bench_iters: int = 15,
        allow_tf32: bool | None = None,
        dtype: str | None = None,
        cached_baseline_ms: float | dict[str, Any],
    ) -> str:
        """Pre-register an external baseline timing for a reference_code so workers skip redundant baseline compiles."""
        eff_tf32 = self.allow_tf32 if allow_tf32 is None else bool(allow_tf32)
        ref_key = self._make_baseline_key(
            reference_code=reference_code,
            arch_key=arch_key,
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
            allow_tf32=eff_tf32,
            dtype=dtype,
        )
        normalized = _normalize_cached_baseline(cached_baseline_ms=cached_baseline_ms)
        if normalized is None:
            raise ValueError(f"Invalid cached_baseline_ms: {cached_baseline_ms!r}")
        with self._lock:
            self._baseline_cache[ref_key] = normalized
        if getattr(self, "_persistent_cache", None) is not None:
            self._persistent_cache.put(ref_key, normalized)
        return ref_key

    def _make_baseline_key(
        self,
        *,
        reference_code: str,
        arch_key: str,
        warmup_iters: int,
        bench_iters: int,
        allow_tf32: bool,
        dtype: str | None = None,
        compiled_ref_mode: str = "max-autotune-no-cudagraphs",
    ) -> str:
        return make_persistent_baseline_key(
            reference_code=reference_code,
            target_arch=arch_key,
            dtype=dtype,
            allow_tf32=allow_tf32,
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
            l2_flush_mb=self.l2_flush_mb,
            compiled_ref_mode=compiled_ref_mode,
        )

    def evaluate_batch(
        self,
        requests: Sequence[dict[str, Any]],
        *,
        max_workers: int | None = None,
    ) -> list[dict[str, Any]]:
        """Dispatch a batch of candidate evaluations concurrently across pool workers while serializing GPU timing."""
        n = len(requests)
        if n == 0:
            return []
        eff_workers = max(1, min(int(max_workers or self.num_workers), n))
        if eff_workers == 1:
            return [self.evaluate(**req) for req in requests]
        results: list[dict[str, Any]] = [{} for _ in range(n)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as ex:
            futs = {ex.submit(self.evaluate, **req): idx for idx, req in enumerate(requests)}
            for fut in concurrent.futures.as_completed(futs):
                results[futs[fut]] = fut.result()
        return results

    def evaluate(
        self,
        *,
        reference_code: str,
        candidate_code: str,
        seed: int = 0,
        min_bytes_moved: int = 0,
        flops: int = 0,
        warmup_iters: int = 4,
        bench_iters: int = 15,
        max_autotune_configs: int = 4,
        bypass_ast_gate: bool = False,
        allow_hybrid_cublas_triton: bool = False,
        timeout_s: float | None = None,
        cached_baseline_ms: float | dict[str, Any] | None = None,
        allow_tf32: bool | None = None,
        compiled_ref_mode: str = "max-autotune-no-cudagraphs",
    ) -> dict[str, Any]:
        """Evaluate a candidate Triton kernel in an isolated pre-warmed CUDA worker."""
        if self._closed:
            raise RuntimeError("CUDAZygotePool is closed")

        slot = self._checkout_slot(timeout_s=timeout_s or self.eval_timeout_s)
        eff_timeout = timeout_s if timeout_s is not None else self.eval_timeout_s
        eff_tf32 = self.allow_tf32 if allow_tf32 is None else bool(allow_tf32)

        ref_key = self._make_baseline_key(
            reference_code=reference_code,
            arch_key=slot.arch_key,
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
            allow_tf32=eff_tf32,
            compiled_ref_mode=compiled_ref_mode,
        )
        cached_baseline = _normalize_cached_baseline(
            self._baseline_cache.get(ref_key),
            cached_baseline_ms,
        )

        payload = {
            "op": "EVAL",
            "reference_code": reference_code,
            "candidate_code": candidate_code,
            "seed": seed,
            "min_bytes_moved": min_bytes_moved,
            "flops": flops,
            "warmup_iters": warmup_iters,
            "bench_iters": bench_iters,
            "max_autotune_configs": max_autotune_configs,
            "bypass_ast_gate": bypass_ast_gate,
            "allow_hybrid_cublas_triton": bool(allow_hybrid_cublas_triton),
            "cached_baseline": cached_baseline,
            "allow_tf32": eff_tf32,
            "compiled_ref_mode": compiled_ref_mode,
            "gpu_timing_lock_path": self._gpu_timing_lock_path,
        }

        t_call0 = time.perf_counter()
        try:
            _send_msg(slot.conn, payload)
            res = _recv_msg(slot.conn, timeout=eff_timeout)
        except (TimeoutError, EOFError, OSError) as exc:
            is_timeout = isinstance(exc, TimeoutError)
            new_slot, rec_ms, rec_mode = self._recover_worker(slot)
            self._checkin_slot(new_slot)
            wall_ms = (time.perf_counter() - t_call0) * 1000.0
            err_kind = "WatchdogTimeout" if is_timeout else "WorkerCrash"
            return {
                "ast_passed": True,
                "correctness_passed": False,
                "crashed": True,
                "timed_out": is_timeout,
                "error": f"{err_kind}: {exc}",
                "recovered": True,
                "recovery_ms": rec_ms,
                "recovery_mode": rec_mode,
                "eval_wall_ms": round(wall_ms, 3),
                "privileged_feedback": format_privileged_teacher_feedback(
                    target_arch=new_slot.arch_key,
                    kernels_meta=[],
                    crash_info=f"{err_kind}: {exc}",
                ),
            }

        slot.eval_count += 1
        if res.get("sticky_cuda_error"):
            new_slot, rec_ms, rec_mode = self._recover_worker(slot)
            self._checkin_slot(new_slot)
            res["recovered"] = True
            res["recovery_ms"] = rec_ms
            res["recovery_mode"] = rec_mode
            res["worker_recycled"] = False
        else:
            if not res.get("baseline_cached") and "eager_timing" in res and "compile_timing" in res:
                entry = {
                    "eager_timing": res["eager_timing"],
                    "compile_timing": res["compile_timing"],
                }
                with self._lock:
                    self._baseline_cache[ref_key] = entry
                if getattr(self, "_persistent_cache", None) is not None:
                    self._persistent_cache.put(ref_key, entry)
            next_slot, recycled, rec_ms, rec_mode = self._maybe_recycle_slot(slot)
            self._checkin_slot(next_slot)
            res["recovered"] = False
            res["worker_recycled"] = recycled
            if recycled:
                res["recycle_ms"] = rec_ms
                res["recycle_mode"] = rec_mode

        res["roundtrip_wall_ms"] = round((time.perf_counter() - t_call0) * 1000.0, 3)
        return res

    def _get_halo_best_cache(self) -> dict[str, dict[str, Any]]:
        cache = getattr(self, "_halo_best_cache", None)
        if cache is None:
            cache = {}
            self._halo_best_cache = cache
        return cache

    def prewarm_baseline(
        self,
        reference_code: str,
        *,
        seed: int = 0,
        allow_tf32: bool | None = None,
        compiled_ref_mode: str = "max-autotune-no-cudagraphs",
        timeout_s: float = 180.0,
        warmup_iters: int = 4,
        bench_iters: int = 15,
        diff_mode: str = "differentiable_fb",
        halo_best_code: str | None = None,
    ) -> dict[str, Any]:
        """Compile, time, and measure reference HBM once and store it in the baseline cache."""
        if self._closed:
            raise RuntimeError("CUDAZygotePool is closed")

        eff_tf32 = self.allow_tf32 if allow_tf32 is None else bool(allow_tf32)
        has_hb = bool(halo_best_code and str(halo_best_code).strip())
        hb_cache = self._get_halo_best_cache()
        arch_hint = self._active[0].arch_key if self._active else "SM90"
        hint_key = self._make_baseline_key(
            reference_code=reference_code,
            arch_key=arch_hint,
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
            allow_tf32=eff_tf32,
            compiled_ref_mode=compiled_ref_mode,
        )
        hint_hb_key = (
            make_halo_best_timing_key(
                reference_code=reference_code,
                halo_best_code=str(halo_best_code),
                target_arch=arch_hint,
                allow_tf32=eff_tf32,
                warmup_iters=warmup_iters,
                bench_iters=bench_iters,
                l2_flush_mb=self.l2_flush_mb,
            )
            if has_hb
            else None
        )
        with self._lock:
            existing = self._baseline_cache.get(hint_key)
            existing_hb = hb_cache.get(hint_hb_key) if hint_hb_key is not None else None
        hb_ready = (not has_hb) or (_extract_median_ms(existing_hb) is not None)
        if (
            existing is not None
            and isinstance(existing.get("compile_timing"), dict)
            and "median_ms" in existing["compile_timing"]
            and hb_ready
        ):
            eager_t = existing.get("eager_timing")
            return {
                "baseline_ms": float(existing["compile_timing"]["median_ms"]),
                "eager_ms": _extract_median_ms(eager_t),
                "ref_hbm_bytes": int(existing.get("ref_hbm_bytes", 0) or 0),
                "compiled_ref_mode": str(existing["compile_timing"].get("mode", compiled_ref_mode)),
                "cached": True,
                "baseline_cache_key": hint_key,
                "eager_timing": eager_t,
                "compile_timing": existing.get("compile_timing"),
                "halo_best_ms": _extract_median_ms(existing_hb),
                "halo_best_timing": dict(existing_hb) if isinstance(existing_hb, Mapping) else None,
                "halo_best_error": None,
            }

        slot = self._checkout_slot(timeout_s=float(timeout_s))
        ref_key = self._make_baseline_key(
            reference_code=reference_code,
            arch_key=slot.arch_key,
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
            allow_tf32=eff_tf32,
            compiled_ref_mode=compiled_ref_mode,
        )
        hb_key = (
            make_halo_best_timing_key(
                reference_code=reference_code,
                halo_best_code=str(halo_best_code),
                target_arch=slot.arch_key,
                allow_tf32=eff_tf32,
                warmup_iters=warmup_iters,
                bench_iters=bench_iters,
                l2_flush_mb=self.l2_flush_mb,
            )
            if has_hb
            else None
        )
        with self._lock:
            existing = self._baseline_cache.get(ref_key)
            existing_hb = hb_cache.get(hb_key) if hb_key is not None else None
        cached_hb = (
            dict(existing_hb)
            if isinstance(existing_hb, Mapping) and existing_hb.get("median_ms") is not None
            else None
        )
        hb_ready = (not has_hb) or (cached_hb is not None)
        if (
            existing is not None
            and isinstance(existing.get("compile_timing"), dict)
            and "median_ms" in existing["compile_timing"]
            and hb_ready
        ):
            self._checkin_slot(slot)
            eager_t = existing.get("eager_timing")
            return {
                "baseline_ms": float(existing["compile_timing"]["median_ms"]),
                "eager_ms": _extract_median_ms(eager_t),
                "ref_hbm_bytes": int(existing.get("ref_hbm_bytes", 0) or 0),
                "compiled_ref_mode": str(existing["compile_timing"].get("mode", compiled_ref_mode)),
                "cached": True,
                "baseline_cache_key": ref_key,
                "eager_timing": eager_t,
                "compile_timing": existing.get("compile_timing"),
                "halo_best_ms": _extract_median_ms(cached_hb),
                "halo_best_timing": cached_hb,
                "halo_best_error": None,
            }

        payload = {
            "op": "PREWARM_BASELINE",
            "reference_code": reference_code,
            "halo_best_code": halo_best_code,
            "cached_halo_best_timing": cached_hb,
            "seed": seed,
            "warmup_iters": warmup_iters,
            "bench_iters": bench_iters,
            "allow_tf32": eff_tf32,
            "compiled_ref_mode": compiled_ref_mode,
            "diff_mode": diff_mode,
            "gpu_timing_lock_path": self._gpu_timing_lock_path,
        }
        t_call0 = time.perf_counter()
        try:
            _send_msg(slot.conn, payload)
            res = _recv_msg(slot.conn, timeout=float(timeout_s))
        except (TimeoutError, EOFError, OSError) as exc:
            is_timeout = isinstance(exc, TimeoutError)
            new_slot, rec_ms, rec_mode = self._recover_worker(slot)
            self._checkin_slot(new_slot)
            return {
                "baseline_ms": None,
                "eager_ms": None,
                "ref_hbm_bytes": 0,
                "compiled_ref_mode": compiled_ref_mode,
                "cached": False,
                "halo_best_ms": None,
                "halo_best_timing": None,
                "halo_best_error": None,
                "crashed": True,
                "timed_out": is_timeout,
                "error": f"{type(exc).__name__}: {exc}",
                "recovered": True,
                "recovery_ms": rec_ms,
                "recovery_mode": rec_mode,
                "roundtrip_wall_ms": round((time.perf_counter() - t_call0) * 1000.0, 3),
            }

        slot.eval_count += 1
        if res.get("sticky_cuda_error"):
            new_slot, rec_ms, rec_mode = self._recover_worker(slot)
            self._checkin_slot(new_slot)
            res["recovered"] = True
            res["recovery_ms"] = rec_ms
            res["recovery_mode"] = rec_mode
        else:
            if "eager_timing" in res and "compile_timing" in res:
                entry = {
                    "eager_timing": res["eager_timing"],
                    "compile_timing": res["compile_timing"],
                    "ref_hbm_bytes": int(res.get("ref_hbm_bytes", 0) or 0),
                }
                with self._lock:
                    self._baseline_cache[ref_key] = entry
                if getattr(self, "_persistent_cache", None) is not None:
                    self._persistent_cache.put(ref_key, entry)
            if hb_key is not None and _extract_median_ms(res.get("halo_best_timing")) is not None:
                with self._lock:
                    hb_cache[hb_key] = dict(res["halo_best_timing"])
            next_slot, recycled, rec_ms, rec_mode = self._maybe_recycle_slot(slot)
            self._checkin_slot(next_slot)
            res["recovered"] = False
            res["worker_recycled"] = recycled
            if recycled:
                res["recycle_ms"] = rec_ms
                res["recycle_mode"] = rec_mode

        compile_t = res.get("compile_timing") or {}
        eager_t = res.get("eager_timing")
        hb_t = res.get("halo_best_timing")
        baseline_ms = res.get("baseline_ms", compile_t.get("median_ms"))
        eager_ms = res.get("eager_ms")
        if eager_ms is None:
            eager_ms = _extract_median_ms(eager_t)
        hb_ms = res.get("halo_best_ms")
        if hb_ms is None:
            hb_ms = _extract_median_ms(hb_t)
        return {
            "baseline_ms": float(baseline_ms) if baseline_ms is not None else None,
            "eager_ms": float(eager_ms) if eager_ms is not None else None,
            "ref_hbm_bytes": int(res.get("ref_hbm_bytes", 0) or 0),
            "compiled_ref_mode": str(res.get("compiled_ref_mode", compile_t.get("mode", compiled_ref_mode))),
            "cached": bool(res.get("cached", res.get("baseline_cached", False))),
            "baseline_cache_key": ref_key,
            "eager_timing": eager_t,
            "compile_timing": res.get("compile_timing"),
            "halo_best_ms": float(hb_ms) if hb_ms is not None else None,
            "halo_best_timing": dict(hb_t) if isinstance(hb_t, Mapping) else None,
            "halo_best_error": res.get("halo_best_error"),
            "error": res.get("error"),
            "crashed": bool(res.get("crashed", False)),
            "roundtrip_wall_ms": round((time.perf_counter() - t_call0) * 1000.0, 3),
        }

    def verify_tiered(
        self,
        *,
        reference_code: str,
        candidate_code: str,
        seed_code: str | None = None,
        halo_best_code: str | None = None,
        seed: int = 0,
        max_tier: int = 2,
        max_autotune_configs: int = 4,
        bypass_ast_gate: bool = False,
        allow_hybrid_cublas_triton: bool = False,
        max_micro_n: int = 512,
        max_signed_bias: float = 2e-3,
        doc_boundary_arg: str | None = None,
        doc_seq_dim: int = 1,
        diff_mode: str = "differentiable_fb",
        compiled_ref_mode: str = "max-autotune-no-cudagraphs",
        warmup_iters: int = 4,
        bench_iters: int = 15,
        cached_baseline_ms: float | dict[str, Any] | None = None,
        cached_ref_hbm_bytes: int | None = None,
        allow_tf32: bool | None = None,
        require_backward_in_tier2: bool = False,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Run Tier 0 on CPU first (~1 ms fail-fast) before dispatching Tier 1/2/3 to an isolated GPU worker."""
        if self._closed:
            raise RuntimeError("CUDAZygotePool is closed")

        arch_hint = self._active[0].arch_key if self._active else "SM90"
        t0_res = run_tier0_ast_gate(
            candidate_code,
            target_arch=arch_hint,
            max_autotune_configs=max_autotune_configs,
            seed_code=seed_code,
            bypass_ast_gate=bypass_ast_gate,
            allow_hybrid_cublas_triton=allow_hybrid_cublas_triton,
        )
        if not t0_res["passed"] or max_tier <= 0:
            fast_rcpt: dict[str, Any] = {
                "passed": bool(t0_res["passed"]),
                "max_tier_requested": int(max_tier),
                "highest_tier_passed": 0 if t0_res["passed"] else -1,
                "failed_tier": None if t0_res["passed"] else 0,
                "tier0": t0_res,
                "tier1": None,
                "tier2": None,
                "tier3": None,
                "ast_passed": bool(t0_res["passed"]),
                "correctness_passed": False,
                "diff_mode": diff_mode,
                "compiled_ref_mode": compiled_ref_mode,
                "allow_tf32": self.allow_tf32 if allow_tf32 is None else bool(allow_tf32),
                "allow_hybrid_cublas_triton": bool(allow_hybrid_cublas_triton),
                "kernels_metadata": [],
                "n_spills": 0,
                "vec4_load_ratio": 0.0,
                "triton_executed": False,
                "total_wall_ms": t0_res["elapsed_ms"],
            }
            fast_rcpt["privileged_feedback"] = _build_tiered_privileged_feedback(
                target_arch=arch_hint,
                tiered_receipt=fast_rcpt,
            )
            return fast_rcpt

        eff_tf32 = self.allow_tf32 if allow_tf32 is None else bool(allow_tf32)
        slot = self._checkout_slot(timeout_s=timeout_s or self.eval_timeout_s)
        ref_key = self._make_baseline_key(
            reference_code=reference_code,
            arch_key=slot.arch_key,
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
            allow_tf32=eff_tf32,
            compiled_ref_mode=compiled_ref_mode,
        )
        cached_baseline = _normalize_cached_baseline(
            self._baseline_cache.get(ref_key),
            cached_baseline_ms,
        )
        has_hb = bool(halo_best_code and str(halo_best_code).strip())
        hb_cache = self._get_halo_best_cache()
        hb_key: str | None = None
        cached_hb: dict[str, Any] | None = None
        if has_hb:
            hb_key = make_halo_best_timing_key(
                reference_code=reference_code,
                halo_best_code=str(halo_best_code),
                target_arch=slot.arch_key,
                allow_tf32=eff_tf32,
                warmup_iters=warmup_iters,
                bench_iters=bench_iters,
                l2_flush_mb=self.l2_flush_mb,
            )
            with self._lock:
                existing_hb = hb_cache.get(hb_key)
            if isinstance(existing_hb, Mapping) and existing_hb.get("median_ms") is not None:
                cached_hb = dict(existing_hb)
        if timeout_s is not None:
            eff_timeout = float(timeout_s)
        elif cached_baseline is None and int(max_tier) >= 2:
            eff_timeout = max(float(self.eval_timeout_s), 180.0)
        else:
            eff_timeout = float(self.eval_timeout_s)

        payload = {
            "op": "TIERED_EVAL",
            "reference_code": reference_code,
            "candidate_code": candidate_code,
            "seed_code": seed_code,
            "halo_best_code": halo_best_code,
            "cached_halo_best_timing": cached_hb,
            "seed": seed,
            "max_tier": int(max_tier),
            "max_autotune_configs": max_autotune_configs,
            "bypass_ast_gate": bypass_ast_gate,
            "allow_hybrid_cublas_triton": bool(allow_hybrid_cublas_triton),
            "max_micro_n": max_micro_n,
            "max_signed_bias": max_signed_bias,
            "doc_boundary_arg": doc_boundary_arg,
            "doc_seq_dim": doc_seq_dim,
            "diff_mode": diff_mode,
            "compiled_ref_mode": compiled_ref_mode,
            "warmup_iters": warmup_iters,
            "bench_iters": bench_iters,
            "cached_baseline": cached_baseline,
            "cached_baseline_ms": cached_baseline_ms,
            "cached_ref_hbm_bytes": cached_ref_hbm_bytes,
            "allow_tf32": eff_tf32,
            "require_backward_in_tier2": bool(require_backward_in_tier2),
            "gpu_timing_lock_path": self._gpu_timing_lock_path,
        }
        t_call0 = time.perf_counter()
        try:
            _send_msg(slot.conn, payload)
            res = _recv_msg(slot.conn, timeout=eff_timeout)
        except (TimeoutError, EOFError, OSError) as exc:
            is_timeout = isinstance(exc, TimeoutError)
            new_slot, rec_ms, rec_mode = self._recover_worker(slot)
            self._checkin_slot(new_slot)
            err_msg = f"{type(exc).__name__}: {exc}"
            return {
                "passed": False,
                "max_tier_requested": int(max_tier),
                "highest_tier_passed": 0,
                "failed_tier": 1,
                "tier0": t0_res,
                "tier1": None,
                "tier2": None,
                "tier3": None,
                "crashed": True,
                "timed_out": is_timeout,
                "error": err_msg,
                "recovered": True,
                "recovery_ms": rec_ms,
                "recovery_mode": rec_mode,
                "kernels_metadata": [],
                "n_spills": 0,
                "vec4_load_ratio": 0.0,
                "triton_executed": False,
                "privileged_feedback": format_privileged_teacher_feedback(
                    target_arch=new_slot.arch_key,
                    kernels_meta=[],
                    crash_info=err_msg,
                ),
                "roundtrip_wall_ms": round((time.perf_counter() - t_call0) * 1000.0, 3),
            }

        slot.eval_count += 1
        if res.get("sticky_cuda_error"):
            new_slot, rec_ms, rec_mode = self._recover_worker(slot)
            self._checkin_slot(new_slot)
            res["recovered"] = True
            res["recovery_ms"] = rec_ms
            res["recovery_mode"] = rec_mode
        else:
            if not res.get("baseline_cached") and "eager_timing" in res and "compile_timing" in res:
                ref_hbm_val = int((res.get("tier2") or {}).get("ref_hbm_bytes", 0) or 0)
                entry: dict[str, Any] = {
                    "eager_timing": res["eager_timing"],
                    "compile_timing": res["compile_timing"],
                }
                if ref_hbm_val > 0:
                    entry["ref_hbm_bytes"] = ref_hbm_val
                with self._lock:
                    self._baseline_cache[ref_key] = entry
                if getattr(self, "_persistent_cache", None) is not None:
                    self._persistent_cache.put(ref_key, entry)
            if hb_key is not None and _extract_median_ms(res.get("halo_best_timing")) is not None:
                with self._lock:
                    hb_cache[hb_key] = dict(res["halo_best_timing"])
            next_slot, recycled, rec_ms, rec_mode = self._maybe_recycle_slot(slot)
            self._checkin_slot(next_slot)
            res["recovered"] = False
            res["worker_recycled"] = recycled
            if recycled:
                res["recycle_ms"] = rec_ms
                res["recycle_mode"] = rec_mode

        res["roundtrip_wall_ms"] = round((time.perf_counter() - t_call0) * 1000.0, 3)
        return res

    def health_check(self) -> list[dict[str, Any]]:
        """Ping all active workers to verify live responsiveness."""
        statuses: list[dict[str, Any]] = []
        with self._lock:
            slots = list(self._active)
        for slot in slots:
            _send_msg(slot.conn, {"op": "PING"})
            pong = _recv_msg(slot.conn, timeout=5.0)
            statuses.append(
                {
                    "worker_id": slot.worker_id,
                    "pid": pong["pid"],
                    "arch": slot.arch_key,
                    "eval_count": slot.eval_count,
                    "triton_cache_dir": slot.triton_cache_dir,
                }
            )
        return statuses

    def wait_standby_ready(self, timeout_s: float = 5.0) -> None:
        """Wait for any pending background standby replenishment threads."""
        deadline = time.perf_counter() + timeout_s
        for th in list(self._replenish_threads):
            rem = max(0.0, deadline - time.perf_counter())
            th.join(timeout=rem)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        safe_drain_mp_queue(self._slot_queue, timeout_s=0.01)
        for slot in self._active + self._standby:
            with contextlib.suppress(Exception):
                _send_msg(slot.conn, {"op": "SHUTDOWN"})
                _recv_msg(slot.conn, timeout=1.0)
            self._kill_slot(slot)
        self._active.clear()
        self._standby.clear()
        with contextlib.suppress(Exception):
            self._listener.close()
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    @staticmethod
    def _read_log_tail(path: str, max_chars: int = 2000) -> str:
        with contextlib.suppress(Exception), open(path, encoding="utf-8", errors="replace") as f:
            return f.read()[-max_chars:]
        return ""

    def _spawn_worker_sync(self) -> _WorkerSlot:
        with self._spawn_lock:
            with self._lock:
                wid = self._next_wid
                self._next_wid += 1
            worker_log = os.path.join(self._tmpdir, f"worker_{wid}.log")
            worker_triton_cache = os.path.join(self._tmpdir, f"triton_cache_w{wid}")
            os.makedirs(worker_triton_cache, exist_ok=True)
            worker_env = self._sub_env.copy()
            worker_env["TRITON_CACHE_DIR"] = worker_triton_cache

            with open(worker_log, "wb") as log_fh:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "halo.environments.tasks.kernelforge.zygote_verifier",
                        "--worker",
                        self._sock_path,
                        str(wid),
                        str(self.l2_flush_mb),
                        worker_triton_cache,
                    ],
                    env=worker_env,
                    close_fds=True,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )
            deadline = time.perf_counter() + 45.0
            conn: socket.socket | None = None
            try:
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(
                            f"Zygote worker {wid} exited early (rc={proc.returncode}):\n"
                            f"{self._read_log_tail(worker_log)}"
                        )
                    try:
                        conn, _ = self._listener.accept()
                        break
                    except TimeoutError:
                        if time.perf_counter() >= deadline:
                            raise TimeoutError(
                                f"Timed out waiting for Zygote worker {wid} connection:\n"
                                f"{self._read_log_tail(worker_log)}"
                            ) from None
                rem = max(1.0, deadline - time.perf_counter())
                ready = _recv_msg(conn, timeout=rem)
            except Exception as exc:
                if conn is not None:
                    with contextlib.suppress(Exception):
                        conn.close()
                with contextlib.suppress(Exception):
                    proc.kill()
                    proc.wait(timeout=1.0)
                shutil.rmtree(worker_triton_cache, ignore_errors=True)
                if isinstance(exc, RuntimeError):
                    raise
                raise RuntimeError(
                    f"Zygote worker {wid} failed during READY ({type(exc).__name__}: {exc}):\n"
                    f"{self._read_log_tail(worker_log)}"
                ) from exc

            if ready.get("type") != "READY":
                with contextlib.suppress(Exception):
                    conn.close()
                with contextlib.suppress(Exception):
                    proc.kill()
                    proc.wait(timeout=1.0)
                shutil.rmtree(worker_triton_cache, ignore_errors=True)
                raise RuntimeError(f"Unexpected READY payload from worker {wid}: {ready!r}")
            return _WorkerSlot(
                worker_id=int(ready["worker_id"]),
                pid=int(ready["pid"]),
                conn=conn,
                cuda_init_ms=float(ready["cuda_init_ms"]),
                gpu_name=str(ready["gpu_name"]),
                arch_key=str(ready["arch_key"]),
                proc=proc,
                eval_count=0,
                triton_cache_dir=worker_triton_cache,
            )

    def _schedule_standby_replenish(self) -> None:
        if self._closed or self.standby_workers <= 0:
            return

        def _bg():
            if self._closed:
                return
            try:
                slot = self._spawn_worker_sync()
                with self._lock:
                    if self._closed or len(self._standby) >= self.standby_workers:
                        self._kill_slot(slot)
                    else:
                        self._standby.append(slot)
            except Exception:
                logger.debug("Standby worker replenish skipped during shutdown", exc_info=True)

        th = threading.Thread(target=_bg, daemon=True)
        th.start()
        self._replenish_threads = [t for t in self._replenish_threads if t.is_alive()]
        self._replenish_threads.append(th)

    def _kill_slot(self, slot: _WorkerSlot) -> None:
        with contextlib.suppress(Exception):
            slot.conn.close()
        if slot.proc is not None:
            with contextlib.suppress(Exception):
                if slot.proc.poll() is None:
                    slot.proc.kill()
                slot.proc.wait(timeout=1.0)
        with contextlib.suppress(ProcessLookupError):
            os.kill(slot.pid, signal.SIGKILL)
        if slot.triton_cache_dir:
            shutil.rmtree(slot.triton_cache_dir, ignore_errors=True)

    def _recover_worker(self, failed_slot: _WorkerSlot) -> tuple[_WorkerSlot, float, str]:
        t0 = time.perf_counter()
        self._kill_slot(failed_slot)
        with self._lock:
            if self._standby:
                replacement = self._standby.pop(0)
                mode = "standby_promote"
            else:
                replacement = None
                mode = "cold_zygote_fork"
        if replacement is None:
            replacement = self._spawn_worker_sync()
        else:
            self._schedule_standby_replenish()
        rec_ms = (time.perf_counter() - t0) * 1000.0
        return replacement, round(rec_ms, 3), mode


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--forkserver":
        _zygote_forkserver_socket_main(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif len(sys.argv) >= 5 and sys.argv[1] == "--worker":
        _cache_dir = sys.argv[5] if len(sys.argv) >= 6 else None
        _worker_main_loop(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), triton_cache_dir=_cache_dir)
