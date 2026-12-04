"""Pre-warmed CUDA zygote pool, @triton.autotune bomb capper, L2-flushed 5-case verifier, and zero-ncu PTX/metadata extractor.

Formats <privileged_compiler_feedback> diagnostics directly from Triton CompiledKernel telemetry without ncu replay stalls.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import gc
import hashlib
import importlib.util
import json
import logging
import math
import os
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
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from halo.environments.tasks.kernelforge.search_space import (
    HardwareSpec,
    TargetHardware,
    compute_roofline_reward,
    resolve_hardware_spec,
    validate_kernel_ast,
)

logger = logging.getLogger(__name__)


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
        p_sizes = [p.element_size() for p in ref_mod.parameters() if isinstance(p, torch.Tensor) and p.is_floating_point()]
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
    hw = resolve_hardware_spec(target_arch)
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
    target_arch: TargetHardware = "SM89",
    max_configs: int = 4,
    elem_bytes: int = 2,
) -> tuple[str, AutotuneBombReport]:
    """Parse candidate AST and deterministically cap/strip @triton.autotune configs to <= max_configs."""
    hw = resolve_hardware_spec(target_arch)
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
            and ((isinstance(n.func, ast.Attribute) and n.func.attr == "dot") or (isinstance(n.func, ast.Name) and n.func.id == "dot"))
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
                        elts=[c.ast_node if c.ast_node is not None else _build_triton_config_ast(c) for c in kept_cfgs],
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    """Compute theoretical CUDA SM occupancy on Ada SM89 or Hopper SM90 without ncu."""
    hw = resolve_hardware_spec(arch)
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
) -> str:
    """Format compact <privileged_compiler_feedback> block for SDPG teacher context."""
    hw = resolve_hardware_spec(target_arch)
    lines: list[str] = [f"<privileged_compiler_feedback arch={hw.arch_key!r}>"]

    if ast_violations:
        lines.append(f"ast_gate: FAILED violations={ast_violations[:4]}")
    if crash_info:
        lines.append(f"runtime_status: CRASHED detail={crash_info[:300]}")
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


def format_privileged_swarm_table(
    worker_outcomes: list[dict[str, Any]],
    *,
    target_arch: str = "SM89",
    problem_id: str = "",
) -> str:
    """Format compact <privileged_swarm_table> summarizing evaluated workers for Strategist SDPG teacher passes."""
    hw = resolve_hardware_spec(target_arch)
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


def _perturb_tensor_for_case(t: Any, case_idx: int, seed: int) -> Any:
    if not isinstance(t, torch.Tensor):
        return t
    if not t.is_floating_point():
        return t.clone()

    gen = torch.Generator(device=t.device).manual_seed(seed + 1009 * (case_idx + 1))
    if case_idx == 2:
        if t.numel() > _PARITY_CHUNK_THRESHOLD:
            out = torch.empty(t.shape, device=t.device, dtype=t.dtype)
            flat = out.view(-1)
            total = flat.numel()
            for start in range(0, total, _PARITY_CHUNK_SIZE):
                end = min(start + _PARITY_CHUNK_SIZE, total)
                n = end - start
                base = torch.randn(n, device=t.device, dtype=torch.float32, generator=gen)
                mask_spike = torch.rand(n, device=t.device, generator=gen) < 0.08
                mask_zero = torch.rand(n, device=t.device, generator=gen) < 0.10
                vals = torch.where(mask_spike, base * 12.0, base * 0.5)
                vals.masked_fill_(mask_zero, 0.0)
                flat[start:end].copy_(vals.to(t.dtype))
            return out
        base = torch.randn(t.shape, device=t.device, dtype=torch.float32, generator=gen)
        mask_spike = torch.rand(t.shape, device=t.device, generator=gen) < 0.08
        mask_zero = torch.rand(t.shape, device=t.device, generator=gen) < 0.10
        vals = torch.where(mask_spike, base * 12.0, base * 0.5)
        vals.masked_fill_(mask_zero, 0.0)
        return vals.to(t.dtype)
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
    if case_idx == 4:
        if t.numel() > _PARITY_CHUNK_THRESHOLD:
            out = torch.empty(t.shape, device=t.device, dtype=t.dtype)
            flat = out.view(-1)
            total = flat.numel()
            for start in range(0, total, _PARITY_CHUNK_SIZE):
                end = min(start + _PARITY_CHUNK_SIZE, total)
                n = end - start
                vals = torch.randn(n, device=t.device, dtype=torch.float32, generator=gen)
                vals.abs_().mul_(-3.0).sub_(0.1)
                flat[start:end].copy_(vals.to(t.dtype))
            return out
        vals = torch.randn(t.shape, device=t.device, dtype=torch.float32, generator=gen)
        vals.abs_().mul_(-3.0).sub_(0.1)
        return vals.to(t.dtype)
    return t


def _make_negative_tensor(t: Any, shape: tuple[int, ...], seed: int) -> Any:
    if not isinstance(t, torch.Tensor):
        return t
    if not t.is_floating_point():
        return t[: shape[0]].clone() if (t.ndim >= 1 and len(shape) >= 1 and shape[0] != t.shape[0]) else t.clone()
    gen = torch.Generator(device=t.device).manual_seed(seed + 1009 * 5)
    numel = math.prod(shape) if shape else 1
    if numel > _PARITY_CHUNK_THRESHOLD:
        out = torch.empty(shape, device=t.device, dtype=t.dtype)
        flat = out.view(-1)
        for start in range(0, numel, _PARITY_CHUNK_SIZE):
            end = min(start + _PARITY_CHUNK_SIZE, numel)
            vals = torch.randn(end - start, device=t.device, dtype=torch.float32, generator=gen)
            vals.abs_().mul_(-3.0).sub_(0.1)
            flat[start:end].copy_(vals.to(t.dtype))
        return out
    vals = torch.randn(shape, device=t.device, dtype=torch.float32, generator=gen)
    vals.abs_().mul_(-3.0).sub_(0.1)
    return vals.to(t.dtype)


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
                    g = torch.Generator(device=t.device).manual_seed(seed + 77 + idx)
                    odd_inputs.append(torch.randn((odd_b, *t.shape[1:]), device=t.device, dtype=t.dtype, generator=g))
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

    if base_inputs and isinstance(base_inputs[0], torch.Tensor) and base_inputs[0].ndim >= 1 and base_inputs[0].shape[0] >= 8:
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


def _flatten_outputs(out: Any) -> list[torch.Tensor]:
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (tuple, list)):
        res: list[torch.Tensor] = []
        for item in out:
            res.extend(_flatten_outputs(item))
        return res
    raise TypeError(f"Unsupported model output type: {type(out)}")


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
    c_list = _flatten_outputs(cand_out)
    r_list = _flatten_outputs(ref_out)
    if len(c_list) != len(r_list):
        return False, float("inf"), float("inf"), False, f"Output count mismatch {len(c_list)} vs {len(r_list)}"

    worst_abs = 0.0
    worst_rel = 0.0
    has_nan_inf = False
    for idx, (c, r) in enumerate(zip(c_list, r_list, strict=True)):
        if tuple(c.shape) != tuple(r.shape):
            return False, float("inf"), float("inf"), False, f"Shape mismatch out[{idx}]: {tuple(c.shape)} vs {tuple(r.shape)}"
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
) -> tuple[bool, bool]:
    """Fail verification if zero Triton CompiledKernel objects executed at runtime.

    Returns ``(executed, no_triton_kernel_executed)``.
    """
    if compiled_kernels:
        return True, False
    case_reports.append({
        "case": "runtime_kernel_execution",
        "shapes": [],
        "non_contiguous_any": False,
        "passed": False,
        "max_abs": "n/a",
        "rel_l2": "n/a",
        "error": "No Triton kernel executed at runtime (compiled_kernels == [])",
    })
    return False, True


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


def _worker_main_loop(sock_path: str, worker_id: int, l2_flush_mb: int) -> None:
    """Persistent GPU worker forked after CPU imports; initializes CUDA once and serves IPC EVAL requests."""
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
    arch_key = resolve_hardware_spec(cc).arch_key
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
        },
    )

    local_compiled_baselines: dict[str, tuple[dict[str, float], dict[str, float]]] = {}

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
        if op != "EVAL":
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
        ref_mod = None
        cand_mod = None
        compiled_ref = None
        base_inputs = None
        case_inputs = None
        ref_out = None
        cand_out = None
        must_exit = False
        try:
            ref_src = req["reference_code"]
            cand_src = req["candidate_code"]
            seed = int(req.get("seed", 0))
            max_at_cfg = int(req.get("max_autotune_configs", 4))
            warmup = int(req.get("warmup_iters", 4))
            iters = int(req.get("bench_iters", 15))
            bypass_ast = bool(req.get("bypass_ast_gate", False))
            min_bytes = int(req.get("min_bytes_moved", 0))
            flops = int(req.get("flops", 0))
            cached_baseline = req.get("cached_baseline")

            ast_res = validate_kernel_ast(
                cand_src,
                target_arch=arch_key,
                max_autotune_configs=max_at_cfg,
                reject_autotune_bombs=False,
                strict_silicon_lessons=not bypass_ast,
            )
            result["ast_result"] = ast_res.to_dict()
            if not bypass_ast and not ast_res.passed:
                result["ast_passed"] = False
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

            ref_mod_name = f"_kf_ref_{os.getpid()}_{seed}_{time.time_ns()}"
            cand_mod_name = f"_kf_cand_{os.getpid()}_{seed}_{time.time_ns()}"
            ref_module = _load_mod(ref_mod_name, ref_path)
            ref_init_args = _to_device_inputs(ref_module.get_init_inputs()) if hasattr(ref_module, "get_init_inputs") else []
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
            cand_init_args = [
                t.clone() if isinstance(t, torch.Tensor) else copy.deepcopy(t) for t in ref_init_args
            ]
            torch.manual_seed(seed)
            cand_mod = cand_module.ModelNew(*cand_init_args).to(device).eval()

            ref_sd = ref_mod.state_dict()
            cand_sd = cand_mod.state_dict()
            with torch.no_grad():
                for k, v in cand_sd.items():
                    if k in ref_sd and tuple(ref_sd[k].shape) == tuple(v.shape):
                        v.copy_(ref_sd[k].to(dtype=v.dtype, device=v.device))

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
                    case_reports.append({
                        "case": case_name,
                        "shapes": [list(t.shape) if isinstance(t, torch.Tensor) else str(t) for t in case_inputs],
                        "non_contiguous_any": any(isinstance(t, torch.Tensor) and not t.is_contiguous() for t in case_inputs),
                        "passed": ok,
                        "max_abs": round(max_abs, 6) if math.isfinite(max_abs) else "inf",
                        "rel_l2": round(rel_l2, 6) if math.isfinite(rel_l2) else "inf",
                        "error": err_msg,
                    })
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

            executed_triton, no_triton_exec = enforce_compiled_kernel_execution(compiled_kernels, case_reports)
            if not executed_triton:
                all_passed = False

            result["case_reports"] = case_reports
            result["correctness_passed"] = all_passed
            result["has_nan_inf"] = has_nan_inf
            result["no_triton_kernel_executed"] = no_triton_exec

            kernels_meta = [extract_kernel_metadata(ck, target_arch=arch_key) for ck in compiled_kernels]
            result["kernels_metadata"] = [km.to_dict() for km in kernels_meta]

            cand_timing = benchmark_l2_flushed_events(cand_mod, base_inputs, l2_flush_buf, warmup=warmup, iters=iters)
            result["candidate_timing"] = cand_timing

            ref_hash = hashlib.sha256(f"{ref_src}|{arch_key}|{warmup}|{iters}|{l2_bytes}".encode()).hexdigest()[:16]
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
                compile_mode = "max-autotune-no-cudagraphs"
                try:
                    torch._dynamo.reset()
                    compiled_ref = torch.compile(ref_mod, mode=compile_mode)
                    compile_timing = benchmark_l2_flushed_events(
                        compiled_ref, base_inputs, l2_flush_buf, warmup=max(warmup, 5), iters=iters
                    )
                    compile_timing["mode"] = compile_mode
                except Exception:
                    compile_mode = "default"
                    torch._dynamo.reset()
                    compiled_ref = torch.compile(ref_mod, mode=compile_mode)
                    compile_timing = benchmark_l2_flushed_events(
                        compiled_ref, base_inputs, l2_flush_buf, warmup=max(warmup, 5), iters=iters
                    )
                    compile_timing["mode"] = compile_mode
                local_compiled_baselines[ref_hash] = (eager_timing, compile_timing)
                result["baseline_cached"] = False

            result["eager_timing"] = eager_timing
            result["compile_timing"] = compile_timing
            result["baseline_cache_key"] = ref_hash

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
                    target_arch=arch_key,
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
            del ref_mod, cand_mod, compiled_ref, base_inputs, case_inputs, ref_out, cand_out
            if ref_mod_name:
                sys.modules.pop(ref_mod_name, None)
            if cand_mod_name:
                sys.modules.pop(cand_mod_name, None)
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
            t0 = time.perf_counter()
            pid = os.fork()
            if pid == 0:
                try:
                    _worker_main_loop(sock_path, wid, l2_flush_mb)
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


@dataclass
class _WorkerSlot:
    worker_id: int
    pid: int
    conn: socket.socket
    cuda_init_ms: float
    gpu_name: str
    arch_key: str
    proc: subprocess.Popen[bytes] | None = None


class CUDAZygotePool:
    """Persistent pre-warmed CUDA worker pool with warm standby failover over AF_UNIX IPC."""

    def __init__(
        self,
        num_workers: int = 1,
        standby_workers: int = 1,
        l2_flush_mb: int = 160,
        eval_timeout_s: float = 40.0,
    ) -> None:
        self.num_workers = max(1, int(num_workers))
        self.standby_workers = max(0, int(standby_workers))
        self.l2_flush_mb = max(128, int(l2_flush_mb))
        self.eval_timeout_s = float(eval_timeout_s)

        self._tmpdir = tempfile.mkdtemp(prefix="kf_zygote_")
        self._sock_path = os.path.join(self._tmpdir, "pool.sock")
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(self._sock_path)
        self._listener.listen(16)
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
        self._standby: list[_WorkerSlot] = []
        self._replenish_threads: list[threading.Thread] = []
        self._baseline_cache: dict[str, dict[str, Any]] = {}
        self._closed = False
        self.forkserver_boot_ms = 0.0

        try:
            for _ in range(self.num_workers):
                self._active.append(self._spawn_worker_sync())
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
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate a candidate Triton kernel in an isolated pre-warmed CUDA worker."""
        if self._closed:
            raise RuntimeError("CUDAZygotePool is closed")

        slot = self._active.pop(0)
        eff_timeout = timeout_s if timeout_s is not None else self.eval_timeout_s

        ref_key = hashlib.sha256(
            f"{reference_code}|{slot.arch_key}|{warmup_iters}|{bench_iters}|{self.l2_flush_mb}".encode()
        ).hexdigest()[:16]
        cached_baseline = self._baseline_cache.get(ref_key)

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
            "cached_baseline": cached_baseline,
        }

        t_call0 = time.perf_counter()
        try:
            _send_msg(slot.conn, payload)
            res = _recv_msg(slot.conn, timeout=eff_timeout)
        except (TimeoutError, EOFError, OSError) as exc:
            is_timeout = isinstance(exc, TimeoutError)
            new_slot, rec_ms, rec_mode = self._recover_worker(slot)
            self._active.append(new_slot)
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

        if res.get("sticky_cuda_error"):
            new_slot, rec_ms, rec_mode = self._recover_worker(slot)
            self._active.append(new_slot)
            res["recovered"] = True
            res["recovery_ms"] = rec_ms
            res["recovery_mode"] = rec_mode
        else:
            self._active.append(slot)
            res["recovered"] = False
            if not res.get("baseline_cached") and "eager_timing" in res and "compile_timing" in res:
                self._baseline_cache[ref_key] = {
                    "eager_timing": res["eager_timing"],
                    "compile_timing": res["compile_timing"],
                }

        res["roundtrip_wall_ms"] = round((time.perf_counter() - t_call0) * 1000.0, 3)
        return res

    def health_check(self) -> list[dict[str, Any]]:
        """Ping all active workers to verify live responsiveness."""
        statuses: list[dict[str, Any]] = []
        for slot in self._active:
            _send_msg(slot.conn, {"op": "PING"})
            pong = _recv_msg(slot.conn, timeout=5.0)
            statuses.append({"worker_id": slot.worker_id, "pid": pong["pid"], "arch": slot.arch_key})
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
                    ],
                    env=self._sub_env,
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
                raise RuntimeError(f"Unexpected READY payload from worker {wid}: {ready!r}")
            return _WorkerSlot(
                worker_id=int(ready["worker_id"]),
                pid=int(ready["pid"]),
                conn=conn,
                cuda_init_ms=float(ready["cuda_init_ms"]),
                gpu_name=str(ready["gpu_name"]),
                arch_key=str(ready["arch_key"]),
                proc=proc,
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
        _worker_main_loop(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
