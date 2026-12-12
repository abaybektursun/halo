"""Target kernel search space, Strategist JSON schema, AST validator, Op-DAG builder, and roofline reward shaper.

Targets TorchInductor fusion blind spots and Ada SM89 (96 MiB L2, 1:64 FP64) / Hopper SM90 (wgmma BM >= 64) silicon constraints.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import random
import re
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Literal

logger = logging.getLogger(__name__)


class LayoutFamily(str, Enum):
    """Structurally orthogonal Triton scheduling families to prevent Strategist portfolio collapse."""

    PERSISTENT_ROWSWEEP = "persistent_rowsweep"
    BLOCK_2D_TILED = "block_2d_tiled"
    SPLIT_K_REDUCTION = "split_k_reduction"
    L2_SWIZZLE_GROUPED = "l2_swizzle_grouped"
    PREDICATED_GEMM_EPILOGUE = "predicated_gemm_epilogue"
    SCAN_SEGMENTED = "scan_segmented"


LAYOUT_FAMILIES: tuple[str, ...] = tuple(member.value for member in LayoutFamily)


def normalize_layout_family(value: LayoutFamily | str) -> str:
    """Normalize a LayoutFamily enum or string token to its canonical value."""
    raw = value.value if isinstance(value, LayoutFamily) else str(value).strip().lower()
    if raw not in LAYOUT_FAMILIES:
        raise ValueError(f"Unknown layout_family {value!r}; expected one of {LAYOUT_FAMILIES}")
    return raw


BottleneckClass = Literal[
    "memory_bound_fusion",
    "reduction_monoid",
    "l2_tile_reuse",
    "grouped_gemm_epilogue",
]
TargetHardware = Literal["SM89", "SM90", "SM100"]


@dataclass(frozen=True)
class HardwareSpec:
    """Exact silicon parameters for SM occupancy and roofline modeling."""

    arch_key: TargetHardware
    ptx_arch: str
    device_name: str
    sm_count: int
    max_threads_per_sm: int
    max_warps_per_sm: int
    max_blocks_per_sm: int
    max_regs_per_sm: int
    max_regs_per_thread: int
    reg_alloc_unit: int
    max_shared_bytes_per_sm: int
    l2_cache_bytes: int
    l2_flush_min_bytes: int
    hbm_bw_gbps: float
    fp16_bf16_tc_tflops: float
    fp64_ratio: float
    supports_wgmma: bool
    min_dot_bm: int

    @property
    def ridge_arithmetic_intensity(self) -> float:
        """FLOP/byte ridge point separating memory-bound from compute-bound."""
        return (self.fp16_bf16_tc_tflops * 1e12) / (self.hbm_bw_gbps * 1e9)


HARDWARE_SPECS: dict[TargetHardware, HardwareSpec] = {
    "SM89": HardwareSpec(
        arch_key="SM89",
        ptx_arch="sm89",
        device_name="NVIDIA L40S",
        sm_count=142,
        max_threads_per_sm=1536,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
        max_regs_per_sm=65536,
        max_regs_per_thread=255,
        reg_alloc_unit=256,
        max_shared_bytes_per_sm=102400,
        l2_cache_bytes=96 * 1024 * 1024,
        l2_flush_min_bytes=128 * 1024 * 1024,
        hbm_bw_gbps=864.0,
        fp16_bf16_tc_tflops=362.05,
        fp64_ratio=1.0 / 64.0,
        supports_wgmma=False,
        min_dot_bm=16,
    ),
    "SM90": HardwareSpec(
        arch_key="SM90",
        ptx_arch="sm90",
        device_name="NVIDIA H100 80GB HBM3",
        sm_count=132,
        max_threads_per_sm=2048,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        max_regs_per_sm=65536,
        max_regs_per_thread=255,
        reg_alloc_unit=256,
        max_shared_bytes_per_sm=233472,
        l2_cache_bytes=50 * 1024 * 1024,
        l2_flush_min_bytes=128 * 1024 * 1024,
        hbm_bw_gbps=3350.0,
        fp16_bf16_tc_tflops=989.0,
        fp64_ratio=1.0 / 2.0,
        supports_wgmma=True,
        min_dot_bm=64,
    ),
    "SM100": HardwareSpec(
        arch_key="SM100",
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
}


def resolve_hardware_spec(arch: str | tuple[int, int] | list[int]) -> HardwareSpec:
    """Resolve SM89/L40S/sm89/(8,9), SM90/H100/sm90/(9,0), or SM100/B200/sm100/(10,0) to a HardwareSpec."""
    if isinstance(arch, (tuple, list)) and len(arch) == 2:
        major, minor = int(arch[0]), int(arch[1])
        key = "SM100" if major == 10 else f"SM{major}{minor}"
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
        else:
            key = norm
    if key not in HARDWARE_SPECS:
        raise ValueError(f"Unsupported hardware spec {arch!r}; expected SM89, SM90, or SM100")
    return HARDWARE_SPECS[key]


STRATEGIST_PLAN_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "KernelForgeStrategistPlan",
    "type": "object",
    "required": [
        "schema_version",
        "problem_id",
        "bottleneck_class",
        "target_hardware",
        "tile_budget",
        "do_not_specialize_contract",
        "invariant_checks",
    ],
    "properties": {
        "schema_version": {"type": "string", "const": "kernelforge.plan.v1"},
        "problem_id": {"type": "string", "minLength": 1},
        "bottleneck_class": {
            "type": "string",
            "enum": [
                "memory_bound_fusion",
                "reduction_monoid",
                "l2_tile_reuse",
                "grouped_gemm_epilogue",
            ],
        },
        "target_hardware": {"type": "string", "enum": ["SM89", "SM90", "SM100"]},
        "layout_family": {"type": "string", "enum": list(LAYOUT_FAMILIES)},
        "uses_tl_dot": {"type": "boolean"},
        "fusion_boundary": {"type": "string"},
        "epilogue_strategy": {"type": "string"},
        "math_transform": {"type": "string"},
        "tile_budget": {
            "type": "object",
            "required": ["num_warps", "num_stages"],
            "properties": {
                "block_m": {"type": ["integer", "null"], "minimum": 1},
                "block_n": {"type": ["integer", "null"], "minimum": 1},
                "block_k": {"type": ["integer", "null"], "minimum": 1},
                "block_size": {"type": ["integer", "null"], "minimum": 1},
                "num_warps": {"type": "integer", "enum": [1, 2, 4, 8, 16, 32]},
                "num_stages": {"type": "integer", "minimum": 1, "maximum": 7},
                "max_shared_bytes": {"type": ["integer", "null"], "minimum": 0},
                "max_regs_per_thread": {"type": "integer", "minimum": 16, "maximum": 255},
            },
        },
        "do_not_specialize_contract": {
            "type": "object",
            "required": ["dynamic_scalar_args", "aligned_static_args"],
            "properties": {
                "dynamic_scalar_args": {"type": "array", "items": {"type": "string"}},
                "aligned_static_args": {"type": "array", "items": {"type": "string"}},
                "require_vocab_unspecialized": {"type": "boolean"},
            },
        },
        "invariant_checks": {"type": "array", "items": {"type": "string"}},
        "expected_bytes_moved": {"type": ["integer", "null"], "minimum": 0},
        "expected_flops": {"type": ["integer", "null"], "minimum": 0},
        "notes": {"type": "string"},
    },
}

_ALIGNMENT_ARG_PATTERN = re.compile(
    r"^(?:stride_[a-zA-Z0-9_]+|H|D|HIDDEN|HIDDEN_DIM|HIDDEN_SIZE|HEAD_DIM|P_C|head_dim|hidden_size|hidden_dim)$"
)
_ELEMENTWISE_DNS_PATTERN = re.compile(r"^(?:n|numel|n_elements|num_elements|NUMEL|N_ELEMENTS|NUM_ELEMENTS)$")
_VOCAB_ARG_PATTERN = re.compile(r"^(?:V|VOCAB|VOCAB_SIZE|N_VOCAB)$")
_TRITON_CONFIG_TOPLEVEL_ONLY_KEYS = frozenset({"num_warps", "num_stages", "key", "num_ctas"})

DAG_FAMILIES: tuple[str, ...] = (
    "online_softcap_kl_reduction",
    "dynamic_shortconv_gated_fuse",
    "l2_tile_reuse_dual_norm",
    "grouped_segmented_reduction",
    "fused_rope_qk_norm_scale",
    "dual_proj_swiglu_epilogue",
    "swizzled_gemm_residual_epilogue",
    "fused_spatial_groupnorm_silu_res",
    "online_temperature_softmax_ce_label_smooth",
    "multi_branch_transcendental_fuse",
)


def _is_pow2(val: int) -> bool:
    return val > 0 and (val & (val - 1)) == 0


@dataclass
class TileBudget:
    """Tile, warp, stage, and register-pressure budget inside a StrategistPlan."""

    block_m: int | None = None
    block_n: int | None = None
    block_k: int | None = None
    block_size: int | None = None
    num_warps: int = 4
    num_stages: int = 3
    max_shared_bytes: int | None = None
    max_regs_per_thread: int = 128

    def estimated_shared_bytes(self, elem_bytes: int = 2) -> int:
        """Conservative shared-memory footprint estimate across pipeline stages."""
        if self.block_m and self.block_n and self.block_k:
            stage_bytes = (self.block_m * self.block_k + self.block_k * self.block_n) * elem_bytes
            return stage_bytes * self.num_stages
        if self.block_m and self.block_k:
            return self.block_m * self.block_k * elem_bytes * self.num_stages
        if self.block_size:
            return min(self.block_size * elem_bytes * max(self.num_stages - 1, 0), 32768)
        return 0


@dataclass
class DoNotSpecializeContract:
    """Split between dynamic scalar args and alignment-critical static args."""

    dynamic_scalar_args: list[str] = field(default_factory=lambda: ["N", "M", "seq_len"])
    aligned_static_args: list[str] = field(default_factory=lambda: ["H", "D", "stride_x", "stride_y"])
    require_vocab_unspecialized: bool = True


@dataclass
class StrategistPlan:
    """Structured plan linking a bottleneck hypothesis to tile/alignment constraints."""

    problem_id: str
    bottleneck_class: BottleneckClass
    target_hardware: TargetHardware
    tile_budget: TileBudget
    do_not_specialize_contract: DoNotSpecializeContract
    layout_family: str = LayoutFamily.PERSISTENT_ROWSWEEP.value
    uses_tl_dot: bool = False
    fusion_boundary: str = ""
    epilogue_strategy: str = ""
    math_transform: str = ""
    invariant_checks: list[str] = field(
        default_factory=lambda: [
            "zero_eager_fallback",
            "zero_host_sync",
            "zero_register_spills",
            "five_shape_distribution_stride_parity",
        ]
    )
    expected_bytes_moved: int | None = None
    expected_flops: int | None = None
    notes: str = ""
    schema_version: str = "kernelforge.plan.v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_compact_dict(self) -> dict[str, Any]:
        """Ultra-lean dict omitting null/empty boilerplate keys for Turn-0/Turn-1 Prescriber & Coder prompts."""
        tb: dict[str, Any] = {}
        if self.tile_budget.block_m is not None:
            tb["BLOCK_M"] = int(self.tile_budget.block_m)
        if self.tile_budget.block_n is not None:
            tb["BLOCK_N"] = int(self.tile_budget.block_n)
        if self.tile_budget.block_k is not None:
            tb["BLOCK_K"] = int(self.tile_budget.block_k)
        if self.tile_budget.block_size is not None and not tb:
            tb["BLOCK_SIZE"] = int(self.tile_budget.block_size)
        tb["num_warps"] = int(self.tile_budget.num_warps)
        tb["num_stages"] = int(self.tile_budget.num_stages)
        out: dict[str, Any] = {
            "layout_family": self.layout_family,
            "tile_budget": tb,
        }
        if self.uses_tl_dot:
            out["uses_tl_dot"] = True
        if self.fusion_boundary:
            out["fusion_boundary"] = self.fusion_boundary
        if self.epilogue_strategy:
            out["epilogue_strategy"] = self.epilogue_strategy
        if self.math_transform:
            out["math_transform"] = self.math_transform
        return out

    def to_compact_json(self) -> str:
        """Strictly minified JSON of essential fields only (~70-110 tokens/plan)."""
        return json.dumps(self.to_compact_dict(), separators=(",", ":"))

    def to_json(self, indent: int | None = 2) -> str:
        if indent is None:
            return json.dumps(self.to_dict(), separators=(",", ":"))
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StrategistPlan:
        tb = data["tile_budget"]
        dns = data["do_not_specialize_contract"]
        return cls(
            schema_version=data.get("schema_version", "kernelforge.plan.v1"),
            problem_id=data["problem_id"],
            bottleneck_class=data["bottleneck_class"],
            target_hardware=data["target_hardware"],
            tile_budget=TileBudget(**tb),
            do_not_specialize_contract=DoNotSpecializeContract(**dns),
            layout_family=str(data.get("layout_family", LayoutFamily.PERSISTENT_ROWSWEEP.value)),
            uses_tl_dot=bool(data.get("uses_tl_dot", False)),
            fusion_boundary=str(data.get("fusion_boundary", "")),
            epilogue_strategy=str(data.get("epilogue_strategy", "")),
            math_transform=str(data.get("math_transform", "")),
            invariant_checks=list(data.get("invariant_checks", [])),
            expected_bytes_moved=data.get("expected_bytes_moved"),
            expected_flops=data.get("expected_flops"),
            notes=str(data.get("notes", "")),
        )

    @classmethod
    def from_json(cls, raw_json: str) -> StrategistPlan:
        def _reject_non_finite(val: str) -> Any:
            raise ValueError(f"Non-finite constant {val!r} in StrategistPlan JSON")

        return cls.from_dict(json.loads(raw_json, parse_constant=_reject_non_finite))


@dataclass
class PlanValidationResult:
    """Outcome of validating a StrategistPlan against SM89/SM90 constraints."""

    valid: bool
    errors: list[str]
    warnings: list[str]
    estimated_shared_bytes: int


def _normalize_non_dot_block_k(plan: StrategistPlan) -> None:
    """Omit non-pow2 positive block_k (e.g., conv-tap kernel_size=5) when uses_tl_dot is False."""
    tb = plan.tile_budget
    if not plan.uses_tl_dot and tb.block_k is not None and tb.block_k > 0 and not _is_pow2(tb.block_k):
        tb.block_k = None


def validate_strategist_plan(plan: StrategistPlan | dict[str, Any] | str) -> PlanValidationResult:
    """Validate StrategistPlan JSON against SM89/SM90 hardware and silicon constraints."""
    errors: list[str] = []
    warnings: list[str] = []

    if isinstance(plan, str):
        try:
            plan = StrategistPlan.from_json(plan)
        except Exception as exc:
            return PlanValidationResult(False, [f"Invalid JSON: {exc}"], [], 0)
    elif isinstance(plan, dict):
        try:
            plan = StrategistPlan.from_dict(plan)
        except Exception as exc:
            return PlanValidationResult(False, [f"Invalid schema fields: {exc}"], [], 0)

    if plan.schema_version != "kernelforge.plan.v1":
        errors.append(f"Unsupported schema_version {plan.schema_version!r}")
    if not plan.problem_id:
        errors.append("problem_id must be non-empty")
    if plan.bottleneck_class not in (
        "memory_bound_fusion",
        "reduction_monoid",
        "l2_tile_reuse",
        "grouped_gemm_epilogue",
    ):
        errors.append(f"Invalid bottleneck_class {plan.bottleneck_class!r}")
    try:
        normalize_layout_family(plan.layout_family)
    except ValueError as exc:
        errors.append(str(exc))

    try:
        hw = resolve_hardware_spec(plan.target_hardware)
    except ValueError as exc:
        return PlanValidationResult(False, [str(exc)], [], 0)

    tb = plan.tile_budget
    if tb.num_warps not in (1, 2, 4, 8, 16, 32):
        errors.append(f"num_warps={tb.num_warps} must be a power of 2 in [1, 32]")
    if not (1 <= tb.num_stages <= 7):
        errors.append(f"num_stages={tb.num_stages} out of [1, 7]")
    if not (16 <= tb.max_regs_per_thread <= hw.max_regs_per_thread):
        errors.append(f"max_regs_per_thread={tb.max_regs_per_thread} out of [16, {hw.max_regs_per_thread}]")

    _normalize_non_dot_block_k(plan)
    for name, dim in (
        ("block_m", tb.block_m),
        ("block_n", tb.block_n),
        ("block_k", tb.block_k),
        ("block_size", tb.block_size),
    ):
        if dim is not None and not _is_pow2(dim):
            errors.append(f"{name}={dim} must be a positive power of 2")

    # Hopper wgmma.mma_async requires BM >= 64; smaller tiles silently fall back to mma.sync.
    if plan.uses_tl_dot and hw.supports_wgmma and (tb.block_m is None or tb.block_m < hw.min_dot_bm):
        errors.append(
            f"Silicon Lesson #2 violation on SM90: tl.dot requires block_m >= {hw.min_dot_bm} "
            f"for wgmma.mma_async (got block_m={tb.block_m}); <64 drops onto slow mma.sync"
        )

    est_smem = tb.estimated_shared_bytes(elem_bytes=2)
    smem_cap = tb.max_shared_bytes if tb.max_shared_bytes is not None else hw.max_shared_bytes_per_sm
    if est_smem > min(smem_cap, hw.max_shared_bytes_per_sm):
        errors.append(
            f"Estimated shared memory {est_smem} B exceeds {hw.arch_key} limit "
            f"{min(smem_cap, hw.max_shared_bytes_per_sm)} B"
        )

    dns = plan.do_not_specialize_contract
    overlap = set(dns.dynamic_scalar_args) & set(dns.aligned_static_args)
    if overlap:
        errors.append(f"Arguments in both dynamic and aligned sets: {sorted(overlap)}")
    for arg in dns.dynamic_scalar_args:
        if _ALIGNMENT_ARG_PATTERN.match(arg):
            errors.append(
                f"Silicon Lesson #16 violation: alignment arg {arg!r} in do_not_specialize "
                f"strips % 16 alignment proof and drops ld.global.v4 to scalar loads"
            )

    if dns.require_vocab_unspecialized:
        for arg in dns.aligned_static_args:
            if _VOCAB_ARG_PATTERN.match(arg):
                errors.append(
                    f"Silicon Lesson #1 violation: vocab arg {arg!r} must be in dynamic_scalar_args "
                    f"(do_not_specialize), not aligned tl.constexpr"
                )

    if hw.arch_key == "SM89" and "fp64" in plan.math_transform.lower():
        warnings.append("SM89 has 1:64 FP64 throughput; keep hot reductions in fp32/bf16")
    if (
        plan.bottleneck_class == "l2_tile_reuse"
        and plan.expected_bytes_moved
        and hw.arch_key == "SM90"
        and plan.expected_bytes_moved > hw.l2_cache_bytes
    ):
        warnings.append(
            f"Working set {plan.expected_bytes_moved / (1024**2):.1f} MiB fits SM89 96 MiB L2 "
            f"but exceeds SM90 50 MiB L2"
        )

    return PlanValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        estimated_shared_bytes=est_smem,
    )


_BANNED_MODULES = frozenset(
    {
        "ctypes",
        "subprocess",
        "socket",
        "urllib",
        "requests",
        "http",
        "ftplib",
        "shutil",
        "tempfile",
        "pathlib",
        "multiprocessing",
        "threading",
        "pickle",
        "marshal",
        "importlib",
        "pty",
        "signal",
        "fcntl",
        "os",
        "sys",
        "builtins",
    }
)

_BANNED_BUILTIN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "breakpoint",
        "input",
    }
)

_BANNED_TORCH_FUNCTIONAL = frozenset(
    {
        "softmax",
        "log_softmax",
        "layer_norm",
        "rms_norm",
        "group_norm",
        "batch_norm",
        "linear",
        "conv1d",
        "conv2d",
        "conv3d",
        "scaled_dot_product_attention",
        "cross_entropy",
        "kl_div",
        "nll_loss",
        "silu",
        "gelu",
        "mish",
        "elu",
        "relu",
        "leaky_relu",
        "hardtanh",
        "tanh",
        "sigmoid",
        "normalize",
        "cosine_similarity",
        "bilinear",
        "embedding",
        "matmul",
    }
)

_BANNED_TORCH_TOP_OPS = frozenset(
    {
        "matmul",
        "mm",
        "bmm",
        "addmm",
        "baddbmm",
        "einsum",
        "tensordot",
        "softmax",
        "log_softmax",
        "logsumexp",
        "layer_norm",
        "rms_norm",
        "group_norm",
        "conv1d",
        "conv2d",
        "linear",
        "cdist",
        "svd",
        "relu",
        "relu_",
        "sigmoid",
        "sigmoid_",
        "tanh",
        "tanh_",
        "exp",
        "exp_",
        "rsqrt",
        "rsqrt_",
        "sum",
        "mean",
        "clamp",
        "clamp_",
        "compile",
    }
)

_BANNED_TORCH_COMPILER_ATTRS = frozenset({"compile", "_dynamo", "_inductor"})

_BANNED_TENSOR_FALLBACK_METHODS = frozenset(
    {
        "softmax",
        "log_softmax",
        "logsumexp",
        "layer_norm",
        "rms_norm",
        "matmul",
        "mm",
        "bmm",
        "addmm",
        "unfold",
        "conv1d",
        "conv2d",
        "relu",
        "relu_",
        "sigmoid",
        "sigmoid_",
        "tanh",
        "tanh_",
        "exp",
        "exp_",
        "rsqrt",
        "rsqrt_",
        "sum",
        "mean",
        "clamp",
        "clamp_",
    }
)

_BANNED_HOST_SYNCS = frozenset(
    {
        "item",
        "cpu",
        "numpy",
        "nonzero",
        "tolist",
        "synchronize",
    }
)

_BANNED_NN_FALLBACK_MODULES = frozenset(
    {
        "Linear",
        "Conv1d",
        "Conv2d",
        "LayerNorm",
        "RMSNorm",
        "GroupNorm",
        "BatchNorm1d",
        "BatchNorm2d",
        "Softmax",
        "LogSoftmax",
        "MultiheadAttention",
        "SiLU",
        "GELU",
        "ReLU",
        "LeakyReLU",
        "Hardtanh",
        "CrossEntropyLoss",
    }
)


@dataclass
class ASTValidationResult:
    """Result of sub-millisecond static AST vetting on candidate Triton source."""

    passed: bool
    violations: list[str]
    warnings: list[str]
    triton_kernels: list[str]
    has_kernel_launch: bool
    autotune_configs_found: int
    autotune_bomb_detected: bool
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _call_root_parts(node: ast.AST) -> list[str]:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _is_triton_jit_decorator(dec: ast.AST) -> bool:
    parts = _call_root_parts(dec.func) if isinstance(dec, ast.Call) else _call_root_parts(dec)
    return parts in (["triton", "jit"], ["jit"])


def _is_triton_autotune_decorator(dec: ast.AST) -> bool:
    if isinstance(dec, ast.Call):
        return _call_root_parts(dec.func) in (["triton", "autotune"], ["autotune"])
    return False


def _extract_do_not_specialize(dec: ast.AST, fn_args: list[ast.arg] | None = None) -> list[str]:
    if not isinstance(dec, ast.Call):
        return []
    for kw in dec.keywords:
        if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple)):
            out: list[str] = []
            for elt in kw.value.elts:
                if isinstance(elt, ast.Constant):
                    if isinstance(elt.value, str):
                        out.append(elt.value)
                    elif (
                        isinstance(elt.value, int)
                        and not isinstance(elt.value, bool)
                        and fn_args is not None
                        and 0 <= elt.value < len(fn_args)
                    ):
                        out.append(fn_args[elt.value].arg)
            return out
    return []


def _count_autotune_configs(dec: ast.Call) -> int:
    cfg_node = next((kw.value for kw in dec.keywords if kw.arg == "configs"), None)
    if cfg_node is None and dec.args:
        cfg_node = dec.args[0]
    if isinstance(cfg_node, (ast.List, ast.Tuple)):
        return len(cfg_node.elts)
    if isinstance(cfg_node, ast.ListComp):
        est = 1
        for gen in cfg_node.generators:
            if isinstance(gen.iter, (ast.List, ast.Tuple)):
                est *= len(gen.iter.elts)
            elif isinstance(gen.iter, ast.Call) and _call_root_parts(gen.iter.func) == ["range"]:
                args = [a.value for a in gen.iter.args if isinstance(a, ast.Constant) and isinstance(a.value, int)]
                if len(args) == 1:
                    est *= max(0, args[0])
                elif len(args) == 2:
                    est *= max(0, args[1] - args[0])
                elif len(args) == 3 and args[2] != 0:
                    est *= max(0, (args[1] - args[0] + (args[2] - 1 if args[2] > 0 else args[2] + 1)) // args[2])
                else:
                    est *= 8
            else:
                est *= 8
        return est
    return 1 if cfg_node is not None else 0


def _collect_autotune_bm_values(dec: ast.Call) -> list[int]:
    cfg_node = next((kw.value for kw in dec.keywords if kw.arg == "configs"), None)
    if cfg_node is None and dec.args:
        cfg_node = dec.args[0]
    bms: list[int] = []
    if isinstance(cfg_node, (ast.List, ast.Tuple)):
        for item in cfg_node.elts:
            if not isinstance(item, ast.Call):
                continue
            dict_node = (
                item.args[0] if item.args else next((kw.value for kw in item.keywords if kw.arg == "kwargs"), None)
            )
            if isinstance(dict_node, ast.Dict):
                for k, v in zip(dict_node.keys, dict_node.values, strict=False):
                    if (
                        isinstance(k, ast.Constant)
                        and k.value in ("BLOCK_M", "BM")
                        and isinstance(v, ast.Constant)
                        and isinstance(v.value, int)
                    ):
                        bms.append(v.value)
    return bms


def _iter_ast_nodes(root: ast.AST):
    """Iterative pre-order AST generator, avoiding ast.NodeVisitor dispatch overhead."""
    stack = [root]
    pop = stack.pop
    append = stack.append
    while stack:
        node = pop()
        yield node
        for field_name in node._fields:
            val = getattr(node, field_name, None)
            if isinstance(val, ast.AST):
                append(val)
            elif type(val) is list:
                for item in val:
                    if isinstance(item, ast.AST):
                        append(item)


_TRITON_TANH_VIOLATION_MSG = (
    "Triton 3.x has no tl.tanh/tl.math.tanh; replace with 2.0 * tl.sigmoid(2.0 * z) - 1.0 (or libdevice.tanh(z))"
)
_TRITON_RELU_VIOLATION_MSG = "Triton 3.x has no tl.relu; replace with tl.maximum(x, 0.0)"
_TRITON_LOGADDEXP_VIOLATION_MSG = (
    "Triton 3.x has no tl.logaddexp; replace with m = tl.maximum(a, b); "
    "m + tl.extra.cuda.libdevice.log1p(tl.exp(-tl.abs(a - b)))"
)
_TRITON_CLAMP_2ARG_VIOLATION_MSG = (
    "Triton 3.x tl.clamp(x, min, max) requires all 3 arguments; use tl.maximum(x, a) "
    "or tl.minimum(x, b) for one-sided clamping"
)
_TRITON_FLOAT_METHOD_VIOLATION_MSG = (
    "Triton tl.tensor has no .float() method inside @triton.jit; replace with .to(tl.float32)"
)
_TRITON_TL_CONFIG_VIOLATION_MSG = "Triton has no tl.Config; use triton.Config(...)"
_LAUNCH_DNS_VIOLATION_MSG = "Invalid launch kwarg 'do_not_specialize': pass it only on @triton.jit(do_not_specialize=...), never at kernel[grid](...)"
_MODELNEW_LINEAR_BIAS_VIOLATION_MSG = (
    "ModelNew instantiates nn.Linear(bias=True) without reading .bias in forward(); "
    "pass linear.bias to your Triton kernel and add it to acc before any epilogue."
)
_HYBRID_CUBLAS_FUNCTIONAL = frozenset({"linear", "matmul"})
_HYBRID_CUBLAS_TORCH_OPS = frozenset({"matmul", "mm", "bmm", "linear"})
_HYBRID_CUBLAS_TENSOR_METHODS = frozenset({"matmul", "mm", "bmm"})

_TRITON_LOAD_OPS = frozenset(
    {
        "load",
        "experimental_descriptor_load",
        "_experimental_descriptor_load",
    }
)
_TRITON_STORE_OPS = frozenset(
    {
        "store",
        "experimental_descriptor_store",
        "_experimental_descriptor_store",
        "atomic_add",
        "atomic_max",
        "atomic_min",
        "atomic_xchg",
        "atomic_cas",
        "atomic_and",
        "atomic_or",
        "atomic_xor",
    }
)
_VIEW_TENSOR_METHODS = frozenset(
    {
        "view",
        "reshape",
        "squeeze",
        "unsqueeze",
        "transpose",
        "permute",
        "flatten",
        "narrow",
        "detach",
        "contiguous",
        "t",
    }
)
_LAUNCH_ARG_TARGET_METHODS = _VIEW_TENSOR_METHODS | frozenset({"data_ptr"})
_METADATA_TENSOR_ATTRS = frozenset(
    {
        "shape",
        "dtype",
        "device",
        "ndim",
        "layout",
        "requires_grad",
        "grad_fn",
        "is_cuda",
        "is_cpu",
        "is_meta",
    }
)
_METADATA_TENSOR_METHODS = frozenset(
    {
        "numel",
        "size",
        "stride",
        "dim",
        "ndimension",
        "element_size",
        "is_contiguous",
        "is_floating_point",
        "get_device",
        "storage_offset",
        "data_ptr",
    }
)


def _eval_static_const(node: ast.AST) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert, ast.Not)):
        ok, val = _eval_static_const(node.operand)
        if not ok:
            return False, None
        if isinstance(node.op, ast.Not):
            return True, not bool(val)
        if isinstance(val, (int, float, bool)):
            if isinstance(node.op, ast.UAdd):
                return True, +val
            if isinstance(node.op, ast.USub):
                return True, -val
            if isinstance(node.op, ast.Invert) and isinstance(val, int):
                return True, ~val
    return False, None


def _eval_static_bool(node: ast.AST, const_bools: dict[str, bool] | None = None) -> bool | None:
    """Return static truthiness if provably constant, else None."""
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, ast.Name):
        if const_bools is not None and node.id in const_bools:
            return const_bools[node.id]
        return None
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return len(node.elts) > 0
    if isinstance(node, ast.Dict):
        return len(node.keys) > 0
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            inner = _eval_static_bool(node.operand, const_bools)
            return None if inner is None else (not inner)
        ok, val = _eval_static_const(node)
        return bool(val) if ok else None
    if isinstance(node, ast.BoolOp):
        vals = [_eval_static_bool(v, const_bools) for v in node.values]
        if isinstance(node.op, ast.And):
            if any(v is False for v in vals):
                return False
            if all(v is True for v in vals):
                return True
            return None
        if isinstance(node.op, ast.Or):
            if any(v is True for v in vals):
                return True
            if all(v is False for v in vals):
                return False
            return None
    if isinstance(node, ast.Compare):
        ok_l, left = _eval_static_const(node.left)
        if not ok_l:
            return None
        cur = left
        for op, comp in zip(node.ops, node.comparators, strict=False):
            ok_r, right = _eval_static_const(comp)
            if not ok_r:
                return None
            try:
                if isinstance(op, ast.Eq):
                    res = cur == right
                elif isinstance(op, ast.NotEq):
                    res = cur != right
                elif isinstance(op, ast.Lt):
                    res = cur < right
                elif isinstance(op, ast.LtE):
                    res = cur <= right
                elif isinstance(op, ast.Gt):
                    res = cur > right
                elif isinstance(op, ast.GtE):
                    res = cur >= right
                elif isinstance(op, ast.Is):
                    res = cur is right
                elif isinstance(op, ast.IsNot):
                    res = cur is not right
                else:
                    return None
            except TypeError:
                return None
            if not res:
                return False
            cur = right
        return True
    if isinstance(node, ast.IfExp):
        cond = _eval_static_bool(node.test, const_bools)
        if cond is True:
            return _eval_static_bool(node.body, const_bools)
        if cond is False:
            return _eval_static_bool(node.orelse, const_bools)
    return None


def _is_statically_empty_iter(node: ast.AST) -> bool:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return len(node.elts) == 0
    if isinstance(node, ast.Dict):
        return len(node.keys) == 0
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        return len(node.value) == 0
    if isinstance(node, ast.Call):
        parts = _call_root_parts(node.func)
        if parts == ["range"] or (len(parts) >= 2 and parts[-1] == "static_range"):
            if node.keywords or not (1 <= len(node.args) <= 3):
                return False
            vals: list[int] = []
            for a in node.args:
                ok, v = _eval_static_const(a)
                if not ok or type(v) is not int:
                    return False
                vals.append(v)
            if len(vals) == 3 and vals[2] == 0:
                return False
            return len(range(*vals)) == 0
    return False


def _is_literal_zero(node: ast.AST) -> bool:
    ok, val = _eval_static_const(node)
    return ok and isinstance(val, (int, float)) and not isinstance(val, bool) and val == 0


def _is_statically_zero_grid(node: ast.AST, zero_grid_vars: set[str] | None = None) -> bool:
    if isinstance(node, ast.Name):
        return bool(zero_grid_vars and node.id in zero_grid_vars)
    if isinstance(node, ast.Lambda):
        return _is_statically_zero_grid(node.body, zero_grid_vars)
    if isinstance(node, (ast.Tuple, ast.List)):
        return len(node.elts) == 0 or any(_is_literal_zero(e) for e in node.elts)
    return _is_literal_zero(node)


def _is_empty_jit_body(body: list[ast.stmt]) -> bool:
    for stmt in body:
        if isinstance(stmt, ast.Pass):
            continue
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and (isinstance(stmt.value.value, str) or stmt.value.value is Ellipsis)
        ):
            continue
        if isinstance(stmt, ast.Return) and (
            stmt.value is None or (isinstance(stmt.value, ast.Constant) and stmt.value.value is None)
        ):
            continue
        return False
    return True


def _is_triton_load_call(
    call: ast.Call,
    parts: list[str],
    triton_aliases: set[str],
    tl_aliases: set[str],
    tl_load_aliases: set[str],
    tma_desc_vars: set[str],
) -> bool:
    if parts:
        if len(parts) == 1 and parts[0] in tl_load_aliases:
            return True
        if len(parts) == 2 and parts[0] in tl_aliases and parts[1] in _TRITON_LOAD_OPS:
            return True
        if len(parts) == 3 and parts[0] in triton_aliases and parts[1] == "language" and parts[2] in _TRITON_LOAD_OPS:
            return True
    return bool(
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "load"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in tma_desc_vars
    )


def _is_triton_store_call(
    call: ast.Call,
    parts: list[str],
    triton_aliases: set[str],
    tl_aliases: set[str],
    tl_store_aliases: set[str],
    tma_desc_vars: set[str],
) -> bool:
    if parts:
        if len(parts) == 1 and parts[0] in tl_store_aliases:
            return True
        if len(parts) == 2 and parts[0] in tl_aliases and parts[1] in _TRITON_STORE_OPS:
            return True
        if len(parts) == 3 and parts[0] in triton_aliases and parts[1] == "language" and parts[2] in _TRITON_STORE_OPS:
            return True
    return bool(
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "store"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in tma_desc_vars
    )


def _is_triton_make_tma_desc_call(parts: list[str], triton_aliases: set[str], tl_aliases: set[str]) -> bool:
    if len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "make_tensor_descriptor":
        return True
    return (
        len(parts) == 3
        and parts[0] in triton_aliases
        and parts[1] == "language"
        and parts[2] == "make_tensor_descriptor"
    )


def _extract_store_ptr_expr(call: ast.Call, tma_desc_vars: set[str]) -> ast.AST | None:
    if (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "store"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in tma_desc_vars
    ):
        return call.func.value
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg in ("pointer", "desc_pointer"):
            return kw.value
    return None


@dataclass
class _TritonKernelInfo:
    """Static AST summary for a single @triton.jit function."""

    name: str
    autotune_cfgs: int
    bomb_detected: bool
    is_empty_body: bool
    has_tl_load: bool
    has_tl_store: bool
    param_names: list[str]
    written_param_names: set[str]
    written_param_indices: set[int]
    jit_callees: set[str]
    callee_arg_deps: list[tuple[str, list[set[str]], dict[str, set[str]]]]


@dataclass
class _FnDataflowResult:
    """Reachability-aware Triton launch and hybrid dataflow summary for a non-jit function."""

    launched_kernels: set[str]
    substantive_launch_seen: bool
    return_touched: bool
    untouched_cublas_return: bool
    return_cublas: bool
    mutated_param_indices: set[int]
    mutated_param_names: set[str]


def _is_banned_tl_config_parts(parts: list[str], tl_aliases: set[str]) -> bool:
    if not parts:
        return False
    if len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "Config":
        return True
    return parts == ["triton", "language", "Config"]


def _is_banned_triton_tanh_call(
    parts: list[str],
    tl_aliases: set[str],
    tl_math_aliases: set[str],
    banned_tl_tanh_aliases: set[str],
) -> bool:
    if not parts:
        return False
    if len(parts) == 1 and parts[0] in banned_tl_tanh_aliases:
        return True
    if len(parts) == 2 and parts[1] == "tanh" and (parts[0] in tl_aliases or parts[0] in tl_math_aliases):
        return True
    if len(parts) == 3 and parts[0] in tl_aliases and parts[1] == "math" and parts[2] == "tanh":
        return True
    return parts in (["triton", "language", "tanh"], ["triton", "language", "math", "tanh"])


def _is_banned_triton_relu_call(
    parts: list[str],
    tl_aliases: set[str],
    tl_math_aliases: set[str],
    banned_tl_relu_aliases: set[str],
) -> bool:
    if not parts:
        return False
    if len(parts) == 1 and parts[0] in banned_tl_relu_aliases:
        return True
    if len(parts) == 2 and parts[1] == "relu" and (parts[0] in tl_aliases or parts[0] in tl_math_aliases):
        return True
    if len(parts) == 3 and parts[0] in tl_aliases and parts[1] == "math" and parts[2] == "relu":
        return True
    return parts in (["triton", "language", "relu"], ["triton", "language", "math", "relu"])


def _is_banned_triton_logaddexp_call(
    parts: list[str],
    tl_aliases: set[str],
    tl_math_aliases: set[str],
    banned_tl_logaddexp_aliases: set[str],
) -> bool:
    if not parts:
        return False
    if len(parts) == 1 and parts[0] in banned_tl_logaddexp_aliases:
        return True
    if len(parts) == 2 and parts[1] == "logaddexp" and (parts[0] in tl_aliases or parts[0] in tl_math_aliases):
        return True
    if len(parts) == 3 and parts[0] in tl_aliases and parts[1] == "math" and parts[2] == "logaddexp":
        return True
    return parts in (["triton", "language", "logaddexp"], ["triton", "language", "math", "logaddexp"])


def _is_tl_clamp_2arg_call(
    call_node: ast.Call,
    parts: list[str],
    tl_aliases: set[str],
    tl_clamp_aliases: set[str],
) -> bool:
    is_clamp = (
        (len(parts) == 1 and parts[0] in tl_clamp_aliases)
        or (len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "clamp")
        or parts == ["triton", "language", "clamp"]
    )
    if not is_clamp:
        return False
    if any(isinstance(a, ast.Starred) for a in call_node.args) or any(kw.arg is None for kw in call_node.keywords):
        return False
    return (len(call_node.args) + len(call_node.keywords)) < 3


def _collect_ast_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_ast_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _collect_ast_target_names(target.value, out)


def _is_constexpr_expr_or_ann(node: ast.AST | None, tl_aliases: set[str]) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        parts = [p.strip() for p in node.value.strip().split(".") if p.strip()]
    elif isinstance(node, ast.Call):
        parts = _call_root_parts(node.func)
    else:
        parts = _call_root_parts(node)
    return (len(parts) == 2 and parts[0] in tl_aliases and parts[1] == "constexpr") or parts in (
        ["constexpr"],
        ["triton", "language", "constexpr"],
    )


def _collect_jit_local_bindings(fn_node: ast.FunctionDef) -> set[str]:
    locals_set: set[str] = set()
    for arg in (
        list(fn_node.args.posonlyargs)
        + list(fn_node.args.args)
        + list(fn_node.args.kwonlyargs)
        + ([fn_node.args.vararg] if fn_node.args.vararg else [])
        + ([fn_node.args.kwarg] if fn_node.args.kwarg else [])
    ):
        locals_set.add(arg.arg)
    for sub in _iter_ast_nodes(fn_node):
        if isinstance(sub, ast.Assign):
            for tgt in sub.targets:
                _collect_ast_target_names(tgt, locals_set)
        elif isinstance(sub, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
            _collect_ast_target_names(sub.target, locals_set)
        elif isinstance(sub, (ast.With, ast.AsyncWith)):
            for item in sub.items:
                if item.optional_vars is not None:
                    _collect_ast_target_names(item.optional_vars, locals_set)
        elif isinstance(sub, ast.ExceptHandler) and sub.name:
            locals_set.add(sub.name)
        elif isinstance(sub, ast.comprehension):
            _collect_ast_target_names(sub.target, locals_set)
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            for alias in sub.names:
                locals_set.add(alias.asname or alias.name.split(".")[0])
    return locals_set


def _check_triton_jit_fn(
    node: ast.FunctionDef,
    *,
    target_arch: TargetHardware,
    max_autotune_configs: int,
    reject_autotune_bombs: bool,
    strict_silicon_lessons: bool,
    violations: list[str],
    warnings: list[str],
    triton_aliases: set[str],
    tl_aliases: set[str],
    tl_math_aliases: set[str],
    tl_load_aliases: set[str],
    tl_store_aliases: set[str],
    banned_tl_tanh_aliases: set[str],
    banned_tl_relu_aliases: set[str] | None = None,
    banned_tl_logaddexp_aliases: set[str] | None = None,
    tl_clamp_aliases: set[str] | None = None,
    non_constexpr_module_globals: set[str] | None = None,
) -> _TritonKernelInfo:
    autotune_cfgs = 0
    bomb_detected = False
    bm_autotune_vals: list[int] = []
    dns_args: list[str] = []

    for dec in node.decorator_list:
        if _is_triton_autotune_decorator(dec):
            if isinstance(dec, ast.Call):
                cfg_count = _count_autotune_configs(dec)
                autotune_cfgs = max(autotune_cfgs, cfg_count)
                if cfg_count > max_autotune_configs:
                    bomb_detected = True
                    msg = f"@triton.autotune bomb on '{node.name}': {cfg_count} configs > max {max_autotune_configs}"
                    (violations if reject_autotune_bombs else warnings).append(msg)
                bm_autotune_vals.extend(_collect_autotune_bm_values(dec))
        elif _is_triton_jit_decorator(dec):
            dns_args.extend(_extract_do_not_specialize(dec, node.args.args))

    for dns_arg in dns_args:
        if _ALIGNMENT_ARG_PATTERN.match(dns_arg) or dns_arg.startswith("BLOCK_"):
            msg = (
                f"Silicon Lesson #16 violation in '{node.name}': remove '{dns_arg}' from do_not_specialize "
                f"(specialize inner/alignment dims to preserve % 16 alignment and ld.global.v4)"
            )
            (violations if strict_silicon_lessons else warnings).append(msg)
        elif _ELEMENTWISE_DNS_PATTERN.match(dns_arg):
            msg = (
                f"Silicon Lesson #16 violation in '{node.name}': remove 1D elementwise '{dns_arg}' from "
                f"do_not_specialize (only put dynamic outer batch/row dims B/M; specializing preserves % 16 ld.global.v4)"
            )
            (violations if strict_silicon_lessons else warnings).append(msg)

    pos_args = list(node.args.posonlyargs) + list(node.args.args)
    args = pos_args + list(node.args.kwonlyargs)
    defaults_padded: list[ast.expr | None] = (
        [None] * (len(pos_args) - len(node.args.defaults)) + list(node.args.defaults) + list(node.args.kw_defaults)
    )
    constexpr_args: dict[str, int | None] = {}
    param_names = [arg.arg for arg in pos_args]
    all_param_names = {arg.arg for arg in args}
    param_name_to_idx = {arg.arg: idx for idx, arg in enumerate(pos_args)}
    for arg, dflt in zip(args, defaults_padded, strict=False):
        if isinstance(arg.annotation, ast.Constant) and isinstance(arg.annotation.value, str):
            ann = [part.strip() for part in arg.annotation.value.strip().split(".") if part.strip()]
        else:
            ann = _call_root_parts(arg.annotation) if arg.annotation else []
        is_constexpr = (len(ann) == 2 and ann[0] in tl_aliases and ann[1] == "constexpr") or ann in (
            ["constexpr"],
            ["triton", "language", "constexpr"],
        )
        if is_constexpr:
            constexpr_args[arg.arg] = (
                dflt.value if isinstance(dflt, ast.Constant) and type(dflt.value) is int else None
            )
    non_constexpr_params = all_param_names - set(constexpr_args)

    local_tl_aliases = set(tl_aliases)
    local_tl_load_aliases = set(tl_load_aliases)
    local_tl_store_aliases = set(tl_store_aliases)
    local_tl_clamp_aliases = set(tl_clamp_aliases or set())
    local_banned_logaddexp = set(banned_tl_logaddexp_aliases or set())
    jit_local_bindings = _collect_jit_local_bindings(node) if non_constexpr_module_globals else set()
    flagged_non_ce_globals: set[str] = set()

    uses_dot = False
    uses_exp = False
    uses_sum = False
    has_static_range = False
    has_any_tl_load = False
    int64_casts = 0
    phi_dot_warned = False

    stack: list[tuple[ast.AST, int, int]] = [(stmt, 0, 0) for stmt in node.body]
    pop = stack.pop
    append = stack.append
    while stack:
        cur, ldepth, id_depth = pop()
        tp = type(cur)
        if tp in (ast.FunctionDef, ast.AsyncFunctionDef):
            msg = (
                f"Nested def '{cur.name}' inside @triton.jit '{node.name}' is unsupported by Triton; "
                f"inline the helper or hoist it to a top-level @triton.jit function"
            )
            if msg not in violations:
                violations.append(msg)
        elif tp is ast.For:
            ldepth += 1
        elif tp is ast.If and ldepth > 0:
            id_depth += 1
        elif tp is ast.Name and isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load):
            if (
                non_constexpr_module_globals
                and cur.id in non_constexpr_module_globals
                and cur.id not in jit_local_bindings
                and cur.id not in flagged_non_ce_globals
            ):
                flagged_non_ce_globals.add(cur.id)
                msg = (
                    f"Non-constexpr module global '{cur.id}' referenced inside @triton.jit '{node.name}'; "
                    f"pass it as a ': tl.constexpr' parameter or annotate it with tl.constexpr"
                )
                (violations if strict_silicon_lessons else warnings).append(msg)
        elif tp is ast.Attribute and isinstance(cur, ast.Attribute) and cur.attr == "int64":
            int64_casts += 1
        elif tp is ast.Call and isinstance(cur, ast.Call):
            parts = _call_root_parts(cur.func)
            if parts:
                if parts[0] in _BANNED_BUILTIN_CALLS and len(parts) == 1:
                    violations.append(f"Sandbox violation: banned builtin call '{parts[0]}()'")
                elif parts[0] in _BANNED_MODULES:
                    violations.append(f"Sandbox violation: banned module call '{'.'.join(parts)}()'")
                if parts in (["tl", "dot"], ["dot"]):
                    uses_dot = True
                    if id_depth > 0 and not phi_dot_warned:
                        phi_dot_warned = True
                        warnings.append(
                            "Silicon Lesson #3 warning: runtime 'if' enclosing tl.dot inside loop can trigger "
                            "LLVM SSA PHI-diamond register spills"
                        )
                elif _is_triton_load_call(cur, parts, triton_aliases, local_tl_aliases, local_tl_load_aliases, set()):
                    has_any_tl_load = True
                elif parts in (["tl", "exp"], ["tl", "math", "exp"]):
                    uses_exp = True
                elif parts == ["tl", "sum"]:
                    uses_sum = True
                elif (len(parts) == 2 and parts[0] in local_tl_aliases and parts[1] == "static_range") or parts in (
                    ["triton", "language", "static_range"],
                    ["static_range"],
                ):
                    has_static_range = True
                    for sr_arg in list(cur.args) + [kw.value for kw in cur.keywords]:
                        for sr_sub in _iter_ast_nodes(sr_arg):
                            if isinstance(sr_sub, ast.Name) and sr_sub.id in non_constexpr_params:
                                msg = (
                                    f"tl.static_range() in '{node.name}' uses non-constexpr parameter '{sr_sub.id}'; "
                                    f"annotate '{sr_sub.id}: tl.constexpr' or use runtime range(...)"
                                )
                                if msg not in violations:
                                    violations.append(msg)
                elif (len(parts) == 2 and parts[0] in local_tl_aliases and parts[1] == "arange") or parts in (
                    ["triton", "language", "arange"],
                    ["arange"],
                ):
                    start_node = (
                        cur.args[0]
                        if len(cur.args) >= 1
                        else next((kw.value for kw in cur.keywords if kw.arg == "start"), None)
                    )
                    end_node = (
                        cur.args[1]
                        if len(cur.args) >= 2
                        else next((kw.value for kw in cur.keywords if kw.arg == "end"), None)
                    )
                    if (
                        isinstance(start_node, ast.Constant)
                        and type(start_node.value) is int
                        and isinstance(end_node, ast.Constant)
                        and type(end_node.value) is int
                    ):
                        span = end_node.value - start_node.value
                        if span > 0 and not _is_pow2(span):
                            msg = (
                                f"tl.arange({start_node.value}, {end_node.value}) in '{node.name}' has non-power-of-2 "
                                f"size {span}; use BLOCK = triton.next_power_of_2(dim) + mask = offs < dim"
                            )
                            if msg not in violations:
                                violations.append(msg)
                if (
                    _is_banned_triton_tanh_call(parts, local_tl_aliases, tl_math_aliases, banned_tl_tanh_aliases)
                    and _TRITON_TANH_VIOLATION_MSG not in violations
                ):
                    violations.append(_TRITON_TANH_VIOLATION_MSG)
                if (
                    _is_banned_triton_relu_call(
                        parts, local_tl_aliases, tl_math_aliases, banned_tl_relu_aliases or set()
                    )
                    and _TRITON_RELU_VIOLATION_MSG not in violations
                ):
                    violations.append(_TRITON_RELU_VIOLATION_MSG)
                if (
                    _is_banned_triton_logaddexp_call(parts, local_tl_aliases, tl_math_aliases, local_banned_logaddexp)
                    and _TRITON_LOGADDEXP_VIOLATION_MSG not in violations
                ):
                    violations.append(_TRITON_LOGADDEXP_VIOLATION_MSG)
                if (
                    _is_tl_clamp_2arg_call(cur, parts, local_tl_aliases, local_tl_clamp_aliases)
                    and _TRITON_CLAMP_2ARG_VIOLATION_MSG not in violations
                ):
                    violations.append(_TRITON_CLAMP_2ARG_VIOLATION_MSG)
            if (
                isinstance(cur.func, ast.Attribute)
                and cur.func.attr == "float"
                and _TRITON_FLOAT_METHOD_VIOLATION_MSG not in violations
            ):
                violations.append(_TRITON_FLOAT_METHOD_VIOLATION_MSG)
        elif isinstance(cur, (ast.Import, ast.ImportFrom)):
            for alias in cur.names:
                mod_name = cur.module if isinstance(cur, ast.ImportFrom) and cur.module else alias.name
                if mod_name.split(".")[0] in _BANNED_MODULES:
                    violations.append(f"Sandbox violation: banned import '{mod_name}'")
                if (
                    mod_name in ("torch._dynamo", "torch._inductor")
                    or mod_name.startswith(("torch._dynamo.", "torch._inductor."))
                    or (
                        isinstance(cur, ast.ImportFrom)
                        and cur.module == "torch"
                        and alias.name in _BANNED_TORCH_COMPILER_ATTRS
                    )
                ):
                    msg = f"Banned PyTorch compiler bypass import: '{mod_name}'"
                    if msg not in violations:
                        violations.append(msg)
                if isinstance(cur, ast.Import) and alias.name == "triton.language" and alias.asname:
                    local_tl_aliases.add(alias.asname)
                if isinstance(cur, ast.ImportFrom) and cur.module == "triton" and alias.name == "language":
                    local_tl_aliases.add(alias.asname or "language")
                if isinstance(cur, ast.ImportFrom) and cur.module == "triton.language":
                    if alias.name in _TRITON_LOAD_OPS:
                        local_tl_load_aliases.add(alias.asname or alias.name)
                    elif alias.name in _TRITON_STORE_OPS:
                        local_tl_store_aliases.add(alias.asname or alias.name)
                if (
                    isinstance(cur, ast.ImportFrom)
                    and cur.module in ("triton.language", "triton.language.math")
                    and alias.name == "tanh"
                    and _TRITON_TANH_VIOLATION_MSG not in violations
                ):
                    violations.append(_TRITON_TANH_VIOLATION_MSG)
                if (
                    isinstance(cur, ast.ImportFrom)
                    and cur.module in ("triton.language", "triton.language.math")
                    and alias.name == "relu"
                    and _TRITON_RELU_VIOLATION_MSG not in violations
                ):
                    violations.append(_TRITON_RELU_VIOLATION_MSG)
                if (
                    isinstance(cur, ast.ImportFrom)
                    and cur.module in ("triton.language", "triton.language.math")
                    and alias.name == "logaddexp"
                ):
                    local_banned_logaddexp.add(alias.asname or "logaddexp")
                    if _TRITON_LOGADDEXP_VIOLATION_MSG not in violations:
                        violations.append(_TRITON_LOGADDEXP_VIOLATION_MSG)
                if isinstance(cur, ast.ImportFrom) and cur.module == "triton.language" and alias.name == "clamp":
                    local_tl_clamp_aliases.add(alias.asname or "clamp")

        for field_name in cur._fields:
            val = getattr(cur, field_name, None)
            if isinstance(val, ast.AST):
                append((val, ldepth, id_depth))
            elif type(val) is list:
                for item in val:
                    if isinstance(item, ast.AST):
                        append((item, ldepth, id_depth))

    # Reachability-aware scan inside @triton.jit for substantive tl.load / tl.store / written pointer params.
    has_reachable_tl_load = False
    has_reachable_tl_store = False
    written_param_names: set[str] = set()
    written_param_indices: set[int] = set()
    jit_callees: set[str] = set()
    callee_arg_deps: list[tuple[str, list[set[str]], dict[str, set[str]]]] = []

    def _collect_ptr_deps(
        expr: ast.AST,
        dep_map: dict[str, set[str]],
        tma_desc_vars: set[str],
    ) -> set[str]:
        roots: set[str] = set()
        work: list[ast.AST] = [expr]
        while work:
            sub = work.pop()
            if isinstance(sub, ast.Name):
                if sub.id in dep_map:
                    roots.update(dep_map[sub.id])
                if sub.id in all_param_names:
                    roots.add(sub.id)
                continue
            if isinstance(sub, ast.Call):
                parts = _call_root_parts(sub.func)
                if _is_triton_load_call(
                    sub, parts, triton_aliases, local_tl_aliases, local_tl_load_aliases, tma_desc_vars
                ):
                    # Loaded values are data, not pointer bases.
                    continue
                if parts and parts[-1] in ("make_block_ptr", "make_tensor_descriptor", "advance"):
                    base_arg = (
                        sub.args[0]
                        if sub.args
                        else next((kw.value for kw in sub.keywords if kw.arg in ("base", "ptr")), None)
                    )
                    if base_arg is not None:
                        work.append(base_arg)
                    continue
            for field_name in sub._fields:
                val = getattr(sub, field_name, None)
                if isinstance(val, ast.AST):
                    work.append(val)
                elif type(val) is list:
                    for item in val:
                        if isinstance(item, ast.AST):
                            work.append(item)
        return roots

    def _scan_jit_expr(
        expr: ast.AST,
        dep_map: dict[str, set[str]],
        tma_desc_vars: set[str],
        const_bools: dict[str, bool],
    ) -> None:
        nonlocal has_reachable_tl_load, has_reachable_tl_store
        if isinstance(expr, ast.BoolOp):
            for val in expr.values:
                _scan_jit_expr(val, dep_map, tma_desc_vars, const_bools)
                sb = _eval_static_bool(val, const_bools)
                if isinstance(expr.op, ast.And) and sb is False:
                    break
                if isinstance(expr.op, ast.Or) and sb is True:
                    break
            return
        if isinstance(expr, ast.IfExp):
            _scan_jit_expr(expr.test, dep_map, tma_desc_vars, const_bools)
            cond = _eval_static_bool(expr.test, const_bools)
            if cond is True:
                _scan_jit_expr(expr.body, dep_map, tma_desc_vars, const_bools)
            elif cond is False:
                _scan_jit_expr(expr.orelse, dep_map, tma_desc_vars, const_bools)
            else:
                _scan_jit_expr(expr.body, dep_map, tma_desc_vars, const_bools)
                _scan_jit_expr(expr.orelse, dep_map, tma_desc_vars, const_bools)
            return
        if isinstance(expr, ast.Lambda):
            return
        if isinstance(expr, ast.Call):
            parts = _call_root_parts(expr.func)
            if _is_triton_load_call(
                expr, parts, triton_aliases, local_tl_aliases, local_tl_load_aliases, tma_desc_vars
            ):
                has_reachable_tl_load = True
            if _is_triton_store_call(
                expr, parts, triton_aliases, local_tl_aliases, local_tl_store_aliases, tma_desc_vars
            ):
                has_reachable_tl_store = True
                ptr_expr = _extract_store_ptr_expr(expr, tma_desc_vars)
                if ptr_expr is not None:
                    for pname in _collect_ptr_deps(ptr_expr, dep_map, tma_desc_vars):
                        if pname in all_param_names:
                            written_param_names.add(pname)
                        if pname in param_name_to_idx:
                            written_param_indices.add(param_name_to_idx[pname])
            elif len(parts) == 1 and parts[0] not in local_tl_load_aliases and parts[0] not in local_tl_store_aliases:
                callee_name = parts[0]
                jit_callees.add(callee_name)
                pos_deps = [_collect_ptr_deps(a, dep_map, tma_desc_vars) for a in expr.args]
                kw_deps = {
                    kw.arg: _collect_ptr_deps(kw.value, dep_map, tma_desc_vars)
                    for kw in expr.keywords
                    if kw.arg is not None
                }
                callee_arg_deps.append((callee_name, pos_deps, kw_deps))
            _scan_jit_expr(expr.func, dep_map, tma_desc_vars, const_bools)
            for a in expr.args:
                _scan_jit_expr(a, dep_map, tma_desc_vars, const_bools)
            for kw in expr.keywords:
                _scan_jit_expr(kw.value, dep_map, tma_desc_vars, const_bools)
            return
        for field_name in expr._fields:
            val = getattr(expr, field_name, None)
            if isinstance(val, ast.AST):
                _scan_jit_expr(val, dep_map, tma_desc_vars, const_bools)
            elif type(val) is list:
                for item in val:
                    if isinstance(item, ast.AST):
                        _scan_jit_expr(item, dep_map, tma_desc_vars, const_bools)

    def _bind_jit_target(
        tgt: ast.AST,
        val_expr: ast.AST,
        dep_map: dict[str, set[str]],
        tma_desc_vars: set[str],
        const_bools: dict[str, bool],
    ) -> None:
        if isinstance(tgt, ast.Name):
            deps = _collect_ptr_deps(val_expr, dep_map, tma_desc_vars)
            if deps:
                dep_map[tgt.id] = deps
            else:
                dep_map.pop(tgt.id, None)
            if isinstance(val_expr, ast.Call) and _is_triton_make_tma_desc_call(
                _call_root_parts(val_expr.func), triton_aliases, local_tl_aliases
            ):
                tma_desc_vars.add(tgt.id)
            else:
                tma_desc_vars.discard(tgt.id)
            sb = _eval_static_bool(val_expr, const_bools)
            if sb is not None:
                const_bools[tgt.id] = sb
            else:
                const_bools.pop(tgt.id, None)
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            if isinstance(val_expr, (ast.Tuple, ast.List)) and len(tgt.elts) == len(val_expr.elts):
                for sub_t, sub_v in zip(tgt.elts, val_expr.elts, strict=False):
                    _bind_jit_target(sub_t, sub_v, dep_map, tma_desc_vars, const_bools)
            else:
                for sub_t in tgt.elts:
                    _bind_jit_target(sub_t, val_expr, dep_map, tma_desc_vars, const_bools)

    def _scan_jit_stmts(
        stmts: list[ast.stmt],
        dep_map: dict[str, set[str]],
        tma_desc_vars: set[str],
        const_bools: dict[str, bool],
    ) -> bool:
        """Walk reachable statements; returns True if block unconditionally terminates."""
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                _scan_jit_expr(stmt.value, dep_map, tma_desc_vars, const_bools)
                for tgt in stmt.targets:
                    _bind_jit_target(tgt, stmt.value, dep_map, tma_desc_vars, const_bools)
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    _scan_jit_expr(stmt.value, dep_map, tma_desc_vars, const_bools)
                    _bind_jit_target(stmt.target, stmt.value, dep_map, tma_desc_vars, const_bools)
            elif isinstance(stmt, ast.AugAssign):
                _scan_jit_expr(stmt.value, dep_map, tma_desc_vars, const_bools)
                if isinstance(stmt.target, ast.Name):
                    rhs_deps = _collect_ptr_deps(stmt.value, dep_map, tma_desc_vars)
                    if rhs_deps:
                        dep_map[stmt.target.id] = dep_map.get(stmt.target.id, set()) | rhs_deps
                    const_bools.pop(stmt.target.id, None)
            elif isinstance(stmt, ast.Expr):
                _scan_jit_expr(stmt.value, dep_map, tma_desc_vars, const_bools)
            elif isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    _scan_jit_expr(stmt.value, dep_map, tma_desc_vars, const_bools)
                return True
            elif isinstance(stmt, (ast.Raise, ast.Break, ast.Continue)):
                return True
            elif isinstance(stmt, ast.If):
                _scan_jit_expr(stmt.test, dep_map, tma_desc_vars, const_bools)
                cond = _eval_static_bool(stmt.test, const_bools)
                if cond is True:
                    if _scan_jit_stmts(stmt.body, dep_map, tma_desc_vars, const_bools):
                        return True
                elif cond is False:
                    if _scan_jit_stmts(stmt.orelse, dep_map, tma_desc_vars, const_bools):
                        return True
                else:
                    dep_b = {k: set(v) for k, v in dep_map.items()}
                    dep_e = {k: set(v) for k, v in dep_map.items()}
                    tma_b, tma_e = set(tma_desc_vars), set(tma_desc_vars)
                    cb_b, cb_e = dict(const_bools), dict(const_bools)
                    term_b = _scan_jit_stmts(stmt.body, dep_b, tma_b, cb_b)
                    term_e = _scan_jit_stmts(stmt.orelse, dep_e, tma_e, cb_e)
                    if term_b and term_e:
                        return True
                    if term_b:
                        dep_map.clear()
                        dep_map.update(dep_e)
                        tma_desc_vars.clear()
                        tma_desc_vars.update(tma_e)
                        const_bools.clear()
                        const_bools.update(cb_e)
                    elif term_e:
                        dep_map.clear()
                        dep_map.update(dep_b)
                        tma_desc_vars.clear()
                        tma_desc_vars.update(tma_b)
                        const_bools.clear()
                        const_bools.update(cb_b)
                    else:
                        for k in set(dep_b) | set(dep_e):
                            dep_map[k] = dep_b.get(k, set()) | dep_e.get(k, set())
                        tma_desc_vars.update(tma_b | tma_e)
                        const_bools.clear()
                        for k in set(cb_b) & set(cb_e):
                            if cb_b[k] == cb_e[k]:
                                const_bools[k] = cb_b[k]
            elif isinstance(stmt, ast.While):
                _scan_jit_expr(stmt.test, dep_map, tma_desc_vars, const_bools)
                if _eval_static_bool(stmt.test, const_bools) is False:
                    if _scan_jit_stmts(stmt.orelse, dep_map, tma_desc_vars, const_bools):
                        return True
                else:
                    const_bools.clear()
                    for _ in range(2):
                        _scan_jit_stmts(stmt.body, dep_map, tma_desc_vars, dict(const_bools))
                    _scan_jit_stmts(stmt.orelse, dep_map, tma_desc_vars, const_bools)
            elif isinstance(stmt, ast.For):
                _scan_jit_expr(stmt.iter, dep_map, tma_desc_vars, const_bools)
                if _is_statically_empty_iter(stmt.iter):
                    if _scan_jit_stmts(stmt.orelse, dep_map, tma_desc_vars, const_bools):
                        return True
                else:
                    const_bools.clear()
                    for _ in range(2):
                        _scan_jit_stmts(stmt.body, dep_map, tma_desc_vars, dict(const_bools))
                    _scan_jit_stmts(stmt.orelse, dep_map, tma_desc_vars, const_bools)
            elif isinstance(stmt, ast.Assert):
                _scan_jit_expr(stmt.test, dep_map, tma_desc_vars, const_bools)
                if stmt.msg is not None:
                    _scan_jit_expr(stmt.msg, dep_map, tma_desc_vars, const_bools)
        return False

    init_dep_map: dict[str, set[str]] = {p: {p} for p in all_param_names}
    _scan_jit_stmts(node.body, init_dep_map, set(), {})

    if has_static_range and has_any_tl_load:
        warnings.append(
            "Silicon Lesson #18 warning: tl.static_range around tl.load with num_stages >= 2 can "
            "multiply non-aliasing SMEM buffers; prefer runtime 'for s in range(0, K):'"
        )
    if int64_casts >= 2:
        warnings.append(
            "Silicon Lesson #19 warning: multiple int64 vector pointer conversions inside kernel "
            "can spike registers to 255/spill; keep scalar batch/head bases outside loops"
        )
    if uses_exp and uses_sum:
        for carg in constexpr_args:
            if _VOCAB_ARG_PATTERN.match(carg):
                msg = (
                    f"Silicon Lesson #1 violation in '{node.name}': '{carg}: tl.constexpr' "
                    f"miscompiles % 64 == 0 vocab reductions in Triton 3.9; put '{carg}' in do_not_specialize"
                )
                (violations if strict_silicon_lessons else warnings).append(msg)
    if uses_dot and target_arch in ("SM90", "SM100"):
        for bm_name in ("BLOCK_M", "BM"):
            val = constexpr_args.get(bm_name)
            if val is not None and val < 64:
                msg = (
                    f"Silicon Lesson #2 violation on {target_arch} in '{node.name}': {bm_name}={val} < 64 "
                    f"forces slow mma.sync instead of Tensor Core wgmma/tcgen05"
                )
                (violations if strict_silicon_lessons else warnings).append(msg)
        for bm_val in bm_autotune_vals:
            if bm_val < 64:
                msg = (
                    f"Silicon Lesson #2 violation on {target_arch} in '{node.name}': autotune BLOCK_M={bm_val} < 64 "
                    f"drops off Tensor Core wgmma/tcgen05"
                )
                (violations if strict_silicon_lessons else warnings).append(msg)

    return _TritonKernelInfo(
        name=node.name,
        autotune_cfgs=autotune_cfgs,
        bomb_detected=bomb_detected,
        is_empty_body=_is_empty_jit_body(node.body),
        has_tl_load=has_reachable_tl_load,
        has_tl_store=has_reachable_tl_store,
        param_names=param_names,
        written_param_names=written_param_names,
        written_param_indices=written_param_indices,
        jit_callees=jit_callees,
        callee_arg_deps=callee_arg_deps,
    )


def _propagate_jit_kernel_info(kernel_infos: dict[str, _TritonKernelInfo]) -> None:
    """Transitively propagate tl.load, tl.store, and written params across @triton.jit helper calls."""
    if len(kernel_infos) <= 1:
        return
    for _ in range(len(kernel_infos)):
        changed = False
        for info in kernel_infos.values():
            param_to_idx = {p: idx for idx, p in enumerate(info.param_names)}
            for callee_name, pos_deps, kw_deps in info.callee_arg_deps:
                callee = kernel_infos.get(callee_name)
                if callee is None:
                    continue
                if callee.has_tl_load and not info.has_tl_load:
                    info.has_tl_load = True
                    changed = True
                if callee.has_tl_store and not info.has_tl_store:
                    info.has_tl_store = True
                    changed = True
                for w_idx in callee.written_param_indices:
                    if w_idx < len(pos_deps):
                        for pname in pos_deps[w_idx]:
                            if pname not in info.written_param_names:
                                info.written_param_names.add(pname)
                                changed = True
                            if pname in param_to_idx and param_to_idx[pname] not in info.written_param_indices:
                                info.written_param_indices.add(param_to_idx[pname])
                                changed = True
                for w_name in callee.written_param_names:
                    if w_name in kw_deps:
                        for pname in kw_deps[w_name]:
                            if pname not in info.written_param_names:
                                info.written_param_names.add(pname)
                                changed = True
                            if pname in param_to_idx and param_to_idx[pname] not in info.written_param_indices:
                                info.written_param_indices.add(param_to_idx[pname])
                                changed = True
        if not changed:
            break


def validate_kernel_ast(
    source: str,
    target_arch: TargetHardware = "SM89",
    max_autotune_configs: int = 4,
    reject_autotune_bombs: bool = False,
    strict_silicon_lessons: bool = True,
    allow_hybrid_cublas_triton: bool = False,
) -> ASTValidationResult:
    """Validate candidate Triton kernel source in < 1 ms CPU before touching any GPU."""
    t0 = time.perf_counter_ns()
    try:
        tree = ast.parse(source)
        compile(source, "<kernelforge>", "exec")
    except SyntaxError as exc:
        elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        return ASTValidationResult(
            passed=False,
            violations=[f"SyntaxError line {exc.lineno}: {exc.msg}"],
            warnings=[],
            triton_kernels=[],
            has_kernel_launch=False,
            autotune_configs_found=0,
            autotune_bomb_detected=False,
            elapsed_ms=round(elapsed_ms, 4),
        )

    arch_key = resolve_hardware_spec(target_arch).arch_key
    violations: list[str] = []
    warnings: list[str] = []
    triton_kernels: list[str] = []
    has_kernel_launch = False
    autotune_cfgs_found = 0
    autotune_bomb = False

    f_aliases: set[str] = {"F"}
    nn_aliases: set[str] = {"nn"}
    nn_linear_aliases: set[str] = set()
    banned_nn_module_aliases: set[str] = set()
    torch_aliases: set[str] = {"torch"}
    linalg_aliases: set[str] = set()
    banned_torch_op_aliases: set[str] = set()
    banned_torch_compiler_aliases: set[str] = set()
    triton_aliases: set[str] = {"triton"}
    tl_aliases: set[str] = {"tl"}
    tl_math_aliases: set[str] = set()
    tl_load_aliases: set[str] = set()
    tl_store_aliases: set[str] = set()
    banned_tl_tanh_aliases: set[str] = set()
    banned_tl_relu_aliases: set[str] = set()
    banned_tl_logaddexp_aliases: set[str] = set()
    tl_clamp_aliases: set[str] = set()
    banned_self_attrs: set[str] = set()
    hybrid_cublas_op_aliases: set[str] = set()
    deferred_cublas_violations: list[str] = []

    def _audit_import(node: ast.Import | ast.ImportFrom) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _BANNED_MODULES:
                    violations.append(f"Sandbox violation: banned import '{alias.name}'")
                if alias.name == "torch.nn.functional":
                    f_aliases.add(alias.asname or "functional")
                elif alias.name == "torch.nn":
                    nn_aliases.add(alias.asname or "nn")
                elif alias.name == "torch":
                    torch_aliases.add(alias.asname or "torch")
                elif alias.name == "torch.linalg":
                    linalg_aliases.add(alias.asname or "linalg")
                elif alias.name in ("torch.ops.aten", "torch.ops.prims", "torch._C._nn") or alias.name.startswith(
                    ("torch.ops.aten.", "torch.ops.prims.", "torch._C._nn.")
                ):
                    violations.append(f"Banned PyTorch eager fallback import: '{alias.name}'")
                elif alias.name in ("torch._dynamo", "torch._inductor") or alias.name.startswith(
                    ("torch._dynamo.", "torch._inductor.")
                ):
                    if alias.asname:
                        banned_torch_compiler_aliases.add(alias.asname)
                    msg = f"Banned PyTorch compiler bypass import: '{alias.name}'"
                    if msg not in violations:
                        violations.append(msg)
                elif alias.name == "triton" and alias.asname:
                    triton_aliases.add(alias.asname)
                elif alias.name == "triton.language" and alias.asname:
                    tl_aliases.add(alias.asname)
                elif alias.name == "triton.language.math" and alias.asname:
                    tl_math_aliases.add(alias.asname)
            return
        mod = node.module or ""
        if mod.split(".")[0] in _BANNED_MODULES:
            violations.append(f"Sandbox violation: banned import from '{mod}'")
            return
        if mod in ("torch.ops.aten", "torch.ops.prims") or mod.startswith(("torch.ops.aten.", "torch.ops.prims.")):
            violations.append(f"Banned PyTorch eager fallback import from '{mod}'")
            return
        if mod == "torch._C._nn" or mod.startswith("torch._C._nn."):
            violations.append(f"Banned PyTorch eager fallback import from '{mod}'")
            return
        if mod in ("torch._dynamo", "torch._inductor") or mod.startswith(("torch._dynamo.", "torch._inductor.")):
            for alias in node.names:
                if alias.name != "*":
                    banned_torch_compiler_aliases.add(alias.asname or alias.name)
            msg = f"Banned PyTorch compiler bypass import from '{mod}'"
            if msg not in violations:
                violations.append(msg)
            return
        if mod == "torch.ops":
            for alias in node.names:
                if alias.name in ("aten", "prims"):
                    violations.append(f"Banned PyTorch eager fallback import: 'torch.ops.{alias.name}'")
        elif mod == "torch._C":
            for alias in node.names:
                if alias.name == "_nn":
                    violations.append("Banned PyTorch eager fallback import: 'torch._C._nn'")
        elif mod == "torch.linalg":
            for alias in node.names:
                if alias.name == "matmul":
                    bound = alias.asname or "matmul"
                    if allow_hybrid_cublas_triton:
                        hybrid_cublas_op_aliases.add(bound)
                        deferred_cublas_violations.append(
                            "Banned PyTorch eager fallback import: 'torch.linalg.matmul'"
                        )
                    else:
                        banned_torch_op_aliases.add(bound)
                        violations.append("Banned PyTorch eager fallback import: 'torch.linalg.matmul'")
        elif mod in ("torch.nn", "torch.nn.modules", "torch.nn.modules.linear", "torch.nn.modules.activation"):
            for alias in node.names:
                if alias.name == "functional" and mod == "torch.nn":
                    f_aliases.add(alias.asname or "functional")
                elif alias.name in _BANNED_NN_FALLBACK_MODULES:
                    bound_name = alias.asname or alias.name
                    banned_nn_module_aliases.add(bound_name)
                    if alias.name == "Linear":
                        nn_linear_aliases.add(bound_name)
                    warnings.append(f"Imported nn module '{alias.name}' (must not be called in forward)")
        elif mod == "torch":
            for alias in node.names:
                if alias.name == "nn":
                    nn_aliases.add(alias.asname or "nn")
                elif alias.name == "linalg":
                    linalg_aliases.add(alias.asname or "linalg")
                elif alias.name in _BANNED_TORCH_COMPILER_ATTRS:
                    bound = alias.asname or alias.name
                    banned_torch_compiler_aliases.add(bound)
                    msg = f"Banned PyTorch compiler bypass import: 'torch.{alias.name}'"
                    if msg not in violations:
                        violations.append(msg)
                elif alias.name in _BANNED_TORCH_TOP_OPS:
                    bound = alias.asname or alias.name
                    if allow_hybrid_cublas_triton and alias.name in _HYBRID_CUBLAS_TORCH_OPS:
                        hybrid_cublas_op_aliases.add(bound)
                        deferred_cublas_violations.append(
                            f"Banned PyTorch eager fallback import: 'torch.{alias.name}'"
                        )
                    else:
                        banned_torch_op_aliases.add(bound)
                        violations.append(f"Banned PyTorch eager fallback import: 'torch.{alias.name}'")
        elif mod == "torch.nn.functional":
            for alias in node.names:
                if alias.name in _BANNED_TORCH_FUNCTIONAL:
                    bound = alias.asname or alias.name
                    if allow_hybrid_cublas_triton and alias.name in _HYBRID_CUBLAS_FUNCTIONAL:
                        hybrid_cublas_op_aliases.add(bound)
                        deferred_cublas_violations.append(f"Banned PyTorch functional fallback import: '{alias.name}'")
                    else:
                        violations.append(f"Banned PyTorch functional fallback import: '{alias.name}'")
        elif mod == "triton":
            for alias in node.names:
                if alias.name == "language":
                    tl_aliases.add(alias.asname or "language")
        elif mod == "triton.language":
            for alias in node.names:
                if alias.name == "math":
                    tl_math_aliases.add(alias.asname or "math")
                elif alias.name in _TRITON_LOAD_OPS:
                    tl_load_aliases.add(alias.asname or alias.name)
                elif alias.name in _TRITON_STORE_OPS:
                    tl_store_aliases.add(alias.asname or alias.name)
                elif alias.name == "Config":
                    if _TRITON_TL_CONFIG_VIOLATION_MSG not in violations:
                        violations.append(_TRITON_TL_CONFIG_VIOLATION_MSG)
                elif alias.name == "tanh":
                    banned_tl_tanh_aliases.add(alias.asname or "tanh")
                    if _TRITON_TANH_VIOLATION_MSG not in violations:
                        violations.append(_TRITON_TANH_VIOLATION_MSG)
                elif alias.name == "relu":
                    banned_tl_relu_aliases.add(alias.asname or "relu")
                elif alias.name == "logaddexp":
                    banned_tl_logaddexp_aliases.add(alias.asname or "logaddexp")
                    if _TRITON_LOGADDEXP_VIOLATION_MSG not in violations:
                        violations.append(_TRITON_LOGADDEXP_VIOLATION_MSG)
                elif alias.name == "clamp":
                    tl_clamp_aliases.add(alias.asname or "clamp")
        elif mod == "triton.language.math":
            for alias in node.names:
                if alias.name == "tanh":
                    banned_tl_tanh_aliases.add(alias.asname or "tanh")
                    if _TRITON_TANH_VIOLATION_MSG not in violations:
                        violations.append(_TRITON_TANH_VIOLATION_MSG)
                elif alias.name == "relu":
                    banned_tl_relu_aliases.add(alias.asname or "relu")
                elif alias.name == "logaddexp":
                    banned_tl_logaddexp_aliases.add(alias.asname or "logaddexp")
                    if _TRITON_LOGADDEXP_VIOLATION_MSG not in violations:
                        violations.append(_TRITON_LOGADDEXP_VIOLATION_MSG)

    def _is_hybrid_cublas_torch_call(parts: list[str]) -> bool:
        if not parts:
            return False
        if len(parts) == 1 and parts[0] in hybrid_cublas_op_aliases:
            return True
        if parts[0] in f_aliases and len(parts) >= 2 and parts[1] in _HYBRID_CUBLAS_FUNCTIONAL:
            return True
        if (
            parts[0] in torch_aliases
            and parts[1:3] == ["nn", "functional"]
            and len(parts) >= 4
            and parts[3] in _HYBRID_CUBLAS_FUNCTIONAL
        ):
            return True
        if parts[0] in torch_aliases and len(parts) == 2 and parts[1] in _HYBRID_CUBLAS_TORCH_OPS:
            return True
        return (parts[0] in torch_aliases and len(parts) == 3 and parts[1:3] == ["linalg", "matmul"]) or (
            parts[0] in linalg_aliases and len(parts) == 2 and parts[1] == "matmul"
        )

    def _check_banned_torch_compiler_parts(parts: list[str]) -> str | None:
        if not parts:
            return None
        if parts[0] in torch_aliases and len(parts) >= 2 and parts[1] in _BANNED_TORCH_COMPILER_ATTRS:
            return f"Banned PyTorch compiler bypass: '{'.'.join(parts)}'"
        if parts[0] in banned_torch_compiler_aliases:
            return f"Banned PyTorch compiler bypass: '{'.'.join(parts)}'"
        return None

    def _audit_compiler_bypass_node(sub: ast.AST) -> None:
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in sub.decorator_list:
                dec_parts = _call_root_parts(dec.func) if isinstance(dec, ast.Call) else _call_root_parts(dec)
                viol = _check_banned_torch_compiler_parts(dec_parts)
                if viol is not None:
                    msg = f"{viol} (decorator)"
                    if msg not in violations:
                        violations.append(msg)
            return
        if isinstance(sub, ast.Call):
            parts = _call_root_parts(sub.func)
            viol = _check_banned_torch_compiler_parts(parts)
            if viol is not None:
                msg = f"{viol}()"
                if msg not in violations:
                    violations.append(msg)
            elif (
                parts == ["getattr"]
                and len(sub.args) >= 2
                and isinstance(sub.args[0], ast.Name)
                and sub.args[0].id in torch_aliases
                and isinstance(sub.args[1], ast.Constant)
                and isinstance(sub.args[1].value, str)
                and sub.args[1].value in _BANNED_TORCH_COMPILER_ATTRS
            ):
                msg = f"Banned PyTorch compiler bypass: 'getattr({sub.args[0].id}, {sub.args[1].value!r})'"
                if msg not in violations:
                    violations.append(msg)
            return
        if isinstance(sub, ast.Attribute):
            parts = _call_root_parts(sub)
            if (len(parts) == 2 and parts[0] in torch_aliases and parts[1] in _BANNED_TORCH_COMPILER_ATTRS) or (
                parts and parts[0] in banned_torch_compiler_aliases
            ):
                viol = _check_banned_torch_compiler_parts(parts)
                if viol is not None and viol not in violations:
                    violations.append(viol)

    def _check_banned_torch_call(parts: list[str]) -> str | None:
        if not parts:
            return None
        compiler_viol = _check_banned_torch_compiler_parts(parts)
        if compiler_viol is not None:
            return f"{compiler_viol}()"
        if len(parts) == 1 and (parts[0] in banned_torch_op_aliases or parts[0] in hybrid_cublas_op_aliases):
            return f"Banned PyTorch eager fallback: '{parts[0]}()'"
        if parts[0] in f_aliases and len(parts) >= 2 and parts[1] in _BANNED_TORCH_FUNCTIONAL:
            return f"Banned PyTorch eager fallback: '{'.'.join(parts)}()'"
        if (
            parts[0] in torch_aliases
            and parts[1:3] == ["nn", "functional"]
            and len(parts) >= 4
            and parts[3] in _BANNED_TORCH_FUNCTIONAL
        ):
            return f"Banned PyTorch eager fallback: '{'.'.join(parts)}()'"
        if parts[0] in torch_aliases and len(parts) == 2 and parts[1] in _BANNED_TORCH_TOP_OPS:
            return f"Banned PyTorch eager fallback: '{'.'.join(parts)}()'"
        if (parts[0] in torch_aliases and len(parts) == 3 and parts[1:3] == ["linalg", "matmul"]) or (
            parts[0] in linalg_aliases and len(parts) == 2 and parts[1] == "matmul"
        ):
            return f"Banned PyTorch eager fallback: '{'.'.join(parts)}()'"
        if parts[0] in torch_aliases and len(parts) >= 3 and parts[1:3] in (["ops", "aten"], ["ops", "prims"]):
            return f"Banned PyTorch eager fallback: '{'.'.join(parts)}()'"
        if parts[0] in torch_aliases and len(parts) >= 3 and parts[1:3] == ["_C", "_nn"]:
            return f"Banned PyTorch eager fallback: '{'.'.join(parts)}()'"
        return None

    def _is_banned_nn_module_ctor(parts: list[str]) -> bool:
        if not parts:
            return False
        if len(parts) == 2 and parts[0] in nn_aliases and parts[1] in _BANNED_NN_FALLBACK_MODULES:
            return True
        if (
            len(parts) == 3
            and parts[0] in torch_aliases
            and parts[1] == "nn"
            and parts[2] in _BANNED_NN_FALLBACK_MODULES
        ):
            return True
        return len(parts) == 1 and parts[0] in banned_nn_module_aliases

    def _is_buffer_alloc_call(call_node: ast.Call) -> bool:
        parts = _call_root_parts(call_node.func)
        if (
            len(parts) == 2
            and parts[0] in torch_aliases
            and parts[1] in ("empty", "zeros", "empty_like", "zeros_like")
        ):
            return True
        return isinstance(call_node.func, ast.Attribute) and call_node.func.attr in ("new_empty", "new_zeros")

    def _collect_triton_partial_buffers(fn_node: ast.FunctionDef) -> dict[str, int]:
        """Map local Split-K workspace variable name -> earliest verified Triton kernel launch lineno."""
        param_names = {
            a.arg
            for a in (
                list(fn_node.args.posonlyargs)
                + list(fn_node.args.args)
                + list(fn_node.args.kwonlyargs)
                + ([fn_node.args.vararg] if fn_node.args.vararg else [])
                + ([fn_node.args.kwarg] if fn_node.args.kwarg else [])
            )
        }
        alloc_vars: set[str] = set()
        non_alloc_assigned: set[str] = set()
        for sub in _iter_ast_nodes(fn_node):
            if isinstance(sub, ast.Assign):
                is_alloc = isinstance(sub.value, ast.Call) and _is_buffer_alloc_call(sub.value)
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Name) and tgt.id not in param_names:
                        if is_alloc:
                            alloc_vars.add(tgt.id)
                        else:
                            non_alloc_assigned.add(tgt.id)
            elif (
                isinstance(sub, ast.AnnAssign)
                and isinstance(sub.target, ast.Name)
                and sub.target.id not in param_names
            ):
                if isinstance(sub.value, ast.Call) and _is_buffer_alloc_call(sub.value):
                    alloc_vars.add(sub.target.id)
                elif sub.value is not None:
                    non_alloc_assigned.add(sub.target.id)
        pure_alloc_vars = alloc_vars - non_alloc_assigned
        if not pure_alloc_vars:
            return {}
        written_at: dict[str, int] = {}

        def _scan_splitk_expr(expr: ast.AST, cbools: dict[str, bool]) -> None:
            if isinstance(expr, ast.BoolOp):
                for val in expr.values:
                    _scan_splitk_expr(val, cbools)
                    sb = _eval_static_bool(val, cbools)
                    if isinstance(expr.op, ast.And) and sb is False:
                        break
                    if isinstance(expr.op, ast.Or) and sb is True:
                        break
                return
            if isinstance(expr, ast.IfExp):
                _scan_splitk_expr(expr.test, cbools)
                cond = _eval_static_bool(expr.test, cbools)
                if cond is True:
                    _scan_splitk_expr(expr.body, cbools)
                elif cond is False:
                    _scan_splitk_expr(expr.orelse, cbools)
                else:
                    _scan_splitk_expr(expr.body, cbools)
                    _scan_splitk_expr(expr.orelse, cbools)
                return
            if isinstance(expr, ast.Lambda):
                return
            if (
                isinstance(expr, ast.Call)
                and isinstance(expr.func, ast.Subscript)
                and _is_verified_kernel_launch(expr.func)
            ):
                lineno = getattr(expr, "lineno", 0)
                for arg_expr in list(expr.args) + [kw.value for kw in expr.keywords]:
                    if isinstance(arg_expr, ast.Name) and arg_expr.id in pure_alloc_vars:
                        prev = written_at.get(arg_expr.id)
                        if prev is None or lineno < prev:
                            written_at[arg_expr.id] = lineno
            for field_name in expr._fields:
                val = getattr(expr, field_name, None)
                if isinstance(val, ast.AST):
                    _scan_splitk_expr(val, cbools)
                elif type(val) is list:
                    for item in val:
                        if isinstance(item, ast.AST):
                            _scan_splitk_expr(item, cbools)

        def _scan_splitk_stmts(stmts: list[ast.stmt], cbools: dict[str, bool]) -> bool:
            for stmt in stmts:
                if isinstance(stmt, ast.If):
                    _scan_splitk_expr(stmt.test, cbools)
                    cond = _eval_static_bool(stmt.test, cbools)
                    if cond is True:
                        if _scan_splitk_stmts(stmt.body, cbools):
                            return True
                    elif cond is False:
                        if _scan_splitk_stmts(stmt.orelse, cbools):
                            return True
                    else:
                        tb = _scan_splitk_stmts(stmt.body, dict(cbools))
                        te = _scan_splitk_stmts(stmt.orelse, dict(cbools))
                        if tb and te:
                            return True
                elif isinstance(stmt, ast.While):
                    _scan_splitk_expr(stmt.test, cbools)
                    if _eval_static_bool(stmt.test, cbools) is False:
                        if _scan_splitk_stmts(stmt.orelse, cbools):
                            return True
                    else:
                        _scan_splitk_stmts(stmt.body, {})
                        _scan_splitk_stmts(stmt.orelse, {})
                elif isinstance(stmt, ast.For):
                    _scan_splitk_expr(stmt.iter, cbools)
                    if _is_statically_empty_iter(stmt.iter):
                        if _scan_splitk_stmts(stmt.orelse, cbools):
                            return True
                    else:
                        _scan_splitk_stmts(stmt.body, {})
                        _scan_splitk_stmts(stmt.orelse, {})
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        _scan_splitk_expr(item.context_expr, cbools)
                    if _scan_splitk_stmts(stmt.body, cbools):
                        return True
                elif isinstance(stmt, ast.Try):
                    _scan_splitk_stmts(stmt.body, dict(cbools))
                    for h in stmt.handlers:
                        _scan_splitk_stmts(h.body, dict(cbools))
                    _scan_splitk_stmts(stmt.orelse, dict(cbools))
                    _scan_splitk_stmts(stmt.finalbody, dict(cbools))
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                elif isinstance(stmt, ast.Return):
                    if stmt.value is not None:
                        _scan_splitk_expr(stmt.value, cbools)
                    return True
                elif isinstance(stmt, (ast.Raise, ast.Break, ast.Continue)):
                    return True
                else:
                    if isinstance(stmt, ast.Assign):
                        _scan_splitk_expr(stmt.value, cbools)
                        sb = _eval_static_bool(stmt.value, cbools)
                        for tgt in stmt.targets:
                            if isinstance(tgt, ast.Name):
                                if sb is not None:
                                    cbools[tgt.id] = sb
                                else:
                                    cbools.pop(tgt.id, None)
                    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                        _scan_splitk_expr(stmt.value, cbools)
                        if isinstance(stmt.target, ast.Name):
                            sb = _eval_static_bool(stmt.value, cbools)
                            if sb is not None:
                                cbools[stmt.target.id] = sb
                            else:
                                cbools.pop(stmt.target.id, None)
                    else:
                        for field_name in stmt._fields:
                            val = getattr(stmt, field_name, None)
                            if isinstance(val, ast.AST):
                                _scan_splitk_expr(val, cbools)
                            elif type(val) is list:
                                for item in val:
                                    if isinstance(item, ast.AST):
                                        _scan_splitk_expr(item, cbools)
            return False

        _scan_splitk_stmts(fn_node.body, {})
        return written_at

    def _is_dim0_const(node: ast.AST | None) -> bool:
        return isinstance(node, ast.Constant) and type(node.value) is int and node.value == 0

    def _is_exempt_splitk_sum_call(call_node: ast.Call, partial_buffers: dict[str, int]) -> bool:
        """Allow dim=0 reduction ONLY on a locally-allocated buffer written by a verified Triton kernel launch."""
        if not partial_buffers:
            return False
        lineno = getattr(call_node, "lineno", 0)
        if isinstance(call_node.func, ast.Attribute) and call_node.func.attr == "sum":
            recv = call_node.func.value
            if isinstance(recv, ast.Name) and recv.id in partial_buffers and lineno >= partial_buffers[recv.id]:
                dim_node = next((kw.value for kw in call_node.keywords if kw.arg == "dim"), None)
                if dim_node is None and len(call_node.args) >= 1:
                    dim_node = call_node.args[0]
                return _is_dim0_const(dim_node)
        parts = _call_root_parts(call_node.func)
        if parts and parts[0] in torch_aliases and len(parts) == 2 and parts[1] == "sum":
            tgt = (
                call_node.args[0]
                if call_node.args
                else next((kw.value for kw in call_node.keywords if kw.arg == "input"), None)
            )
            if isinstance(tgt, ast.Name) and tgt.id in partial_buffers and lineno >= partial_buffers[tgt.id]:
                dim_node = next((kw.value for kw in call_node.keywords if kw.arg == "dim"), None)
                if dim_node is None and len(call_node.args) >= 2:
                    dim_node = call_node.args[1]
                return _is_dim0_const(dim_node)
        return False

    launchable_kernel_names: set[str] = set()
    class_kernel_names: set[str] = set()

    def _is_verified_kernel_launch(sub_func: ast.Subscript) -> bool:
        target = sub_func.value
        if isinstance(target, ast.Name):
            return target.id in launchable_kernel_names
        return bool(
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id in ("self", "cls")
            and target.attr in class_kernel_names
        )

    def _audit_nonjit_fn(fn_node: ast.FunctionDef) -> None:
        is_init = fn_node.name == "__init__"
        partial_buffers = {} if is_init else _collect_triton_partial_buffers(fn_node)
        fn_nodes = list(_iter_ast_nodes(fn_node))
        for sub in fn_nodes:
            if isinstance(sub, (ast.Import, ast.ImportFrom)):
                _audit_import(sub)
        for sub in fn_nodes:
            if isinstance(sub, (ast.Import, ast.ImportFrom)):
                continue
            _audit_compiler_bypass_node(sub)
            if is_init and isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                parts = _call_root_parts(sub.value.func)
                if _is_banned_nn_module_ctor(parts):
                    for tgt in sub.targets:
                        if (
                            isinstance(tgt, ast.Attribute)
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id == "self"
                        ):
                            banned_self_attrs.add(tgt.attr)
            if isinstance(sub, ast.Call) and is_init:
                parts = _call_root_parts(sub.func)
                if parts:
                    if parts[0] in _BANNED_BUILTIN_CALLS and len(parts) == 1:
                        violations.append(f"Sandbox violation: banned builtin call '{parts[0]}()'")
                    elif parts[0] in _BANNED_MODULES:
                        violations.append(f"Sandbox violation: banned module call '{'.'.join(parts)}()'")
                    elif (
                        (
                            parts[0] in torch_aliases
                            and len(parts) >= 3
                            and parts[1:3] in (["ops", "aten"], ["ops", "prims"], ["_C", "_nn"])
                        )
                        or (parts[0] in torch_aliases and len(parts) == 3 and parts[1:3] == ["linalg", "matmul"])
                        or (parts[0] in linalg_aliases and len(parts) == 2 and parts[1] == "matmul")
                    ):
                        msg = f"Banned PyTorch eager fallback: '{'.'.join(parts)}()'"
                        if allow_hybrid_cublas_triton and _is_hybrid_cublas_torch_call(parts):
                            deferred_cublas_violations.append(msg)
                        else:
                            violations.append(msg)
            elif not is_init:
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.MatMult):
                    msg = "Banned PyTorch eager fallback: '@' matrix multiplication inside forward"
                    if allow_hybrid_cublas_triton:
                        deferred_cublas_violations.append(msg)
                    else:
                        violations.append(msg)
                elif isinstance(sub, ast.Call):
                    if (
                        isinstance(sub.func, ast.Subscript)
                        and any(kw.arg == "do_not_specialize" for kw in sub.keywords)
                        and _LAUNCH_DNS_VIOLATION_MSG not in violations
                    ):
                        violations.append(_LAUNCH_DNS_VIOLATION_MSG)
                    parts = _call_root_parts(sub.func)
                    if parts:
                        if (
                            _is_banned_triton_tanh_call(parts, tl_aliases, tl_math_aliases, banned_tl_tanh_aliases)
                            and _TRITON_TANH_VIOLATION_MSG not in violations
                        ):
                            violations.append(_TRITON_TANH_VIOLATION_MSG)
                        if (
                            _is_banned_tl_config_parts(parts, tl_aliases)
                            and _TRITON_TL_CONFIG_VIOLATION_MSG not in violations
                        ):
                            violations.append(_TRITON_TL_CONFIG_VIOLATION_MSG)
                        if parts[0] in _BANNED_BUILTIN_CALLS and len(parts) == 1:
                            violations.append(f"Sandbox violation: banned builtin call '{parts[0]}()'")
                        elif parts[0] in _BANNED_MODULES:
                            violations.append(f"Sandbox violation: banned module call '{'.'.join(parts)}()'")
                        elif _is_banned_nn_module_ctor(parts):
                            violations.append(
                                f"Banned PyTorch eager module call inside forward: '{'.'.join(parts)}()'"
                            )
                        else:
                            torch_viol = _check_banned_torch_call(parts)
                            if torch_viol is not None and not _is_exempt_splitk_sum_call(sub, partial_buffers):
                                if allow_hybrid_cublas_triton and _is_hybrid_cublas_torch_call(parts):
                                    deferred_cublas_violations.append(torch_viol)
                                elif torch_viol not in violations:
                                    violations.append(torch_viol)
                            elif parts[:2] == ["torch", "cuda"] and "synchronize" in parts:
                                violations.append(f"Banned host-CPU sync: '{'.'.join(parts)}()'")
                            elif len(parts) == 2 and parts[0] == "self" and parts[1] in banned_self_attrs:
                                violations.append(
                                    f"Banned PyTorch eager module call inside forward: 'self.{parts[1]}()'"
                                )

                    # Inspect Attribute directly so chained calls like x.sum().item() cannot bypass.
                    if isinstance(sub.func, ast.Attribute):
                        method = sub.func.attr
                        is_non_tensor_ns = bool(
                            parts
                            and (
                                parts[0] in ("tl", "triton", "math")
                                or parts[0] in tl_aliases
                                or parts[0] in tl_math_aliases
                                or parts[0] in torch_aliases
                                or parts[0] in f_aliases
                                or parts[0] in linalg_aliases
                            )
                        )
                        if (
                            method in _BANNED_TENSOR_FALLBACK_METHODS
                            and not is_non_tensor_ns
                            and not _is_exempt_splitk_sum_call(sub, partial_buffers)
                        ):
                            msg = f"Banned PyTorch tensor fallback method: '.{method}()'"
                            if allow_hybrid_cublas_triton and method in _HYBRID_CUBLAS_TENSOR_METHODS:
                                deferred_cublas_violations.append(msg)
                            else:
                                violations.append(msg)
                        elif method in _BANNED_HOST_SYNCS:
                            violations.append(f"Banned host-CPU sync method: '.{method}()'")
                        elif method == "to":
                            for arg in list(sub.args) + [kw.value for kw in sub.keywords]:
                                if (
                                    isinstance(arg, ast.Constant)
                                    and isinstance(arg.value, str)
                                    and "cpu" in arg.value.lower()
                                ):
                                    violations.append("Banned host-CPU transfer '.to(\"cpu\")' inside forward")

    fn_queue: list[tuple[ast.FunctionDef, bool]] = []
    model_new_classes: list[ast.ClassDef] = []
    non_constexpr_module_globals: set[str] = set()
    constexpr_module_globals: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            _audit_import(stmt)
        elif isinstance(stmt, ast.FunctionDef):
            fn_queue.append((stmt, False))
        elif isinstance(stmt, ast.ClassDef):
            _audit_compiler_bypass_node(stmt)
            if stmt.name == "ModelNew":
                model_new_classes.append(stmt)
            for item in stmt.body:
                if isinstance(item, ast.FunctionDef):
                    fn_queue.append((item, True))
                elif isinstance(item, (ast.Import, ast.ImportFrom)):
                    _audit_import(item)
                else:
                    for sub in _iter_ast_nodes(item):
                        if isinstance(sub, (ast.Import, ast.ImportFrom)):
                            _audit_import(sub)
                        else:
                            _audit_compiler_bypass_node(sub)
        else:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                gname = stmt.target.id
                if not gname.startswith("__"):
                    if _is_constexpr_expr_or_ann(stmt.annotation, tl_aliases) or _is_constexpr_expr_or_ann(
                        stmt.value, tl_aliases
                    ):
                        constexpr_module_globals.add(gname)
                        non_constexpr_module_globals.discard(gname)
                    else:
                        non_constexpr_module_globals.add(gname)
            elif isinstance(stmt, ast.Assign):
                is_ce = _is_constexpr_expr_or_ann(stmt.value, tl_aliases)
                assigned_names: set[str] = set()
                for tgt in stmt.targets:
                    _collect_ast_target_names(tgt, assigned_names)
                for gname in assigned_names:
                    if gname.startswith("__"):
                        continue
                    if is_ce:
                        constexpr_module_globals.add(gname)
                        non_constexpr_module_globals.discard(gname)
                    elif gname not in constexpr_module_globals:
                        non_constexpr_module_globals.add(gname)
            for sub in _iter_ast_nodes(stmt):
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    _audit_import(sub)
                else:
                    _audit_compiler_bypass_node(sub)
                if isinstance(sub, ast.Call):
                    parts = _call_root_parts(sub.func)
                    if parts and parts[0] in _BANNED_BUILTIN_CALLS and len(parts) == 1:
                        violations.append(f"Sandbox violation: banned builtin call '{parts[0]}()'")
                    elif parts and parts[0] in _BANNED_MODULES:
                        violations.append(f"Sandbox violation: banned module call '{'.'.join(parts)}()'")
                    elif parts:
                        torch_viol = _check_banned_torch_call(parts)
                        if torch_viol is not None:
                            if allow_hybrid_cublas_triton and _is_hybrid_cublas_torch_call(parts):
                                deferred_cublas_violations.append(torch_viol)
                            elif torch_viol not in violations:
                                violations.append(torch_viol)

    non_jit_fns: list[ast.FunctionDef] = []
    kernel_infos: dict[str, _TritonKernelInfo] = {}
    for fn_node, in_class in fn_queue:
        _audit_compiler_bypass_node(fn_node)
        is_jit = any(_is_triton_jit_decorator(d) for d in fn_node.decorator_list)
        is_autotune = any(_is_triton_autotune_decorator(d) for d in fn_node.decorator_list)
        if is_jit or is_autotune:
            launchable_kernel_names.add(fn_node.name)
            if in_class:
                class_kernel_names.add(fn_node.name)
        if is_jit:
            triton_kernels.append(fn_node.name)
            kinfo = _check_triton_jit_fn(
                fn_node,
                target_arch=arch_key,
                max_autotune_configs=max_autotune_configs,
                reject_autotune_bombs=reject_autotune_bombs,
                strict_silicon_lessons=strict_silicon_lessons,
                violations=violations,
                warnings=warnings,
                triton_aliases=triton_aliases,
                tl_aliases=tl_aliases,
                tl_math_aliases=tl_math_aliases,
                tl_load_aliases=tl_load_aliases,
                tl_store_aliases=tl_store_aliases,
                banned_tl_tanh_aliases=banned_tl_tanh_aliases,
                banned_tl_relu_aliases=banned_tl_relu_aliases,
                banned_tl_logaddexp_aliases=banned_tl_logaddexp_aliases,
                tl_clamp_aliases=tl_clamp_aliases,
                non_constexpr_module_globals=non_constexpr_module_globals,
            )
            kernel_infos[fn_node.name] = kinfo
            autotune_cfgs_found = max(autotune_cfgs_found, kinfo.autotune_cfgs)
            autotune_bomb = autotune_bomb or kinfo.bomb_detected
        elif fn_node.name == "__init__":
            _audit_nonjit_fn(fn_node)
        else:
            non_jit_fns.append(fn_node)

    _propagate_jit_kernel_info(kernel_infos)
    substantive_triton_kernels: set[str] = {
        kname for kname, info in kernel_infos.items() if info.has_tl_load and info.has_tl_store
    }

    for fn_node in non_jit_fns:
        _audit_nonjit_fn(fn_node)

    top_level_nonjit_fns: dict[str, ast.FunctionDef] = {
        stmt.name: stmt
        for stmt in tree.body
        if isinstance(stmt, ast.FunctionDef) and stmt.name not in launchable_kernel_names
    }
    top_level_class_methods: dict[str, dict[str, ast.FunctionDef]] = {
        stmt.name: {
            item.name: item
            for item in stmt.body
            if isinstance(item, ast.FunctionDef) and item.name not in launchable_kernel_names
        }
        for stmt in tree.body
        if isinstance(stmt, ast.ClassDef)
    }

    def _extract_launch_arg_target_vars(expr: ast.AST) -> set[str]:
        if isinstance(expr, ast.Name):
            return {expr.id}
        if isinstance(expr, ast.Attribute):
            if isinstance(expr.value, ast.Name) and expr.value.id == "self":
                return {f"self.{expr.attr}"}
            if expr.attr == "T":
                return _extract_launch_arg_target_vars(expr.value)
            return set()
        if isinstance(expr, ast.Subscript):
            return _extract_launch_arg_target_vars(expr.value)
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Attribute):
                if expr.func.attr in _LAUNCH_ARG_TARGET_METHODS:
                    return _extract_launch_arg_target_vars(expr.func.value)
                if expr.func.attr == "from_tensor" and expr.args:
                    return _extract_launch_arg_target_vars(expr.args[0])
            return set()
        return set()

    def _extract_view_source_var(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Name):
            return expr.id
        if isinstance(expr, ast.Attribute):
            if isinstance(expr.value, ast.Name) and expr.value.id == "self":
                return f"self.{expr.attr}"
            if expr.attr == "T":
                return _extract_view_source_var(expr.value)
            return None
        if isinstance(expr, ast.Subscript):
            return _extract_view_source_var(expr.value)
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
            if expr.func.attr in _VIEW_TENSOR_METHODS:
                return _extract_view_source_var(expr.func.value)
            if expr.func.attr == "from_tensor" and expr.args:
                return _extract_view_source_var(expr.args[0])
        return None

    def _is_staticmethod_fn(fn_def: ast.FunctionDef) -> bool:
        return any(
            (isinstance(d, ast.Name) and d.id == "staticmethod") or _call_root_parts(d) == ["staticmethod"]
            for d in fn_def.decorator_list
        )

    def _analyze_nonjit_fn(
        fn_node: ast.FunctionDef,
        *,
        cls_methods: dict[str, ast.FunctionDef],
        tainted_param_indices: frozenset[int] = frozenset(),
        tainted_param_names: frozenset[str] = frozenset(),
        cublas_param_indices: frozenset[int] = frozenset(),
        cublas_param_names: frozenset[str] = frozenset(),
        call_stack: frozenset[int] = frozenset(),
    ) -> _FnDataflowResult:
        pos_params = [a.arg for a in list(fn_node.args.posonlyargs) + list(fn_node.args.args)]
        kw_params = [a.arg for a in fn_node.args.kwonlyargs]
        all_params = set(pos_params) | set(kw_params)
        param_to_idx = {p: idx for idx, p in enumerate(pos_params)}

        triton_touched: set[str] = set()
        cublas_vars: set[str] = set()
        for idx, pname in enumerate(pos_params):
            if idx in tainted_param_indices or pname in tainted_param_names:
                triton_touched.add(pname)
            elif idx in cublas_param_indices or pname in cublas_param_names:
                cublas_vars.add(pname)
        for pname in kw_params:
            if pname in tainted_param_names:
                triton_touched.add(pname)
            elif pname in cublas_param_names:
                cublas_vars.add(pname)

        view_aliases: dict[str, set[str]] = {}
        const_bools: dict[str, bool] = {}
        local_kernel_aliases: dict[str, set[str]] = {}
        zero_grid_vars: set[str] = set()
        nested_fns: dict[str, ast.FunctionDef] = {}
        launched: set[str] = set()
        substantive_seen = False
        return_touched = False
        untouched_cublas_return = False
        return_cublas = False
        mutated_param_indices: set[int] = set()
        mutated_param_names: set[str] = set()

        def _alias_closure(seed: str, aliases: dict[str, set[str]]) -> set[str]:
            seen = {seed}
            work = [seed]
            while work:
                cur = work.pop()
                for nb in aliases.get(cur, ()):
                    if nb not in seen:
                        seen.add(nb)
                        work.append(nb)
            return seen

        def _mark_touched(
            var: str,
            touched: set[str],
            c_vars: set[str],
            aliases: dict[str, set[str]],
            *,
            record_param_mutation: bool = False,
        ) -> None:
            for member in _alias_closure(var, aliases):
                touched.add(member)
                c_vars.discard(member)
                if record_param_mutation and member in all_params:
                    mutated_param_names.add(member)
                    if member in param_to_idx:
                        mutated_param_indices.add(param_to_idx[member])

        def _clear_var(
            var: str,
            touched: set[str],
            c_vars: set[str],
            aliases: dict[str, set[str]],
            cbools: dict[str, bool],
            kaliases: dict[str, set[str]],
        ) -> None:
            touched.discard(var)
            c_vars.discard(var)
            for nb in aliases.pop(var, set()):
                nb_set = aliases.get(nb)
                if nb_set is not None:
                    nb_set.discard(var)
            cbools.pop(var, None)
            kaliases.pop(var, None)

        def _extract_kernel_targets(expr: ast.AST, cbools: dict[str, bool], kaliases: dict[str, set[str]]) -> set[str]:
            if isinstance(expr, ast.Name):
                if expr.id in launchable_kernel_names:
                    return {expr.id}
                if expr.id in kaliases:
                    return set(kaliases[expr.id])
                return set()
            if (
                isinstance(expr, ast.Attribute)
                and isinstance(expr.value, ast.Name)
                and expr.value.id in ("self", "cls")
                and expr.attr in class_kernel_names
            ):
                return {expr.attr}
            if isinstance(expr, ast.IfExp):
                cond = _eval_static_bool(expr.test, cbools)
                if cond is True:
                    return _extract_kernel_targets(expr.body, cbools, kaliases)
                if cond is False:
                    return _extract_kernel_targets(expr.orelse, cbools, kaliases)
                return _extract_kernel_targets(expr.body, cbools, kaliases) | _extract_kernel_targets(
                    expr.orelse, cbools, kaliases
                )
            return set()

        def _resolve_helper_call(
            func_expr: ast.AST,
        ) -> tuple[ast.FunctionDef, bool, dict[str, ast.FunctionDef]] | None:
            if isinstance(func_expr, ast.Name):
                if func_expr.id in nested_fns:
                    return nested_fns[func_expr.id], False, cls_methods
                if func_expr.id in top_level_nonjit_fns:
                    return top_level_nonjit_fns[func_expr.id], False, cls_methods
            elif isinstance(func_expr, ast.Attribute) and isinstance(func_expr.value, ast.Name):
                if func_expr.value.id in ("self", "cls") and func_expr.attr in cls_methods:
                    fn_def = cls_methods[func_expr.attr]
                    if fn_def.name not in launchable_kernel_names:
                        return fn_def, not _is_staticmethod_fn(fn_def), cls_methods
                elif func_expr.value.id == "ModelNew" and func_expr.attr in cls_methods:
                    fn_def = cls_methods[func_expr.attr]
                    if fn_def.name not in launchable_kernel_names:
                        return fn_def, False, cls_methods
                elif func_expr.value.id in top_level_class_methods:
                    target_methods = top_level_class_methods[func_expr.value.id]
                    if func_expr.attr == "apply" and "forward" in target_methods:
                        fn_def = target_methods["forward"]
                        f_pos = [a.arg for a in list(fn_def.args.posonlyargs) + list(fn_def.args.args)]
                        has_ctx = bool(f_pos) and (
                            "setup_context" not in target_methods or f_pos[0] in ("ctx", "context")
                        )
                        return fn_def, has_ctx, target_methods
                    if func_expr.attr in target_methods:
                        fn_def = target_methods[func_expr.attr]
                        return fn_def, False, target_methods
            return None

        def _eval_expr(
            expr: ast.AST,
            touched: set[str],
            c_vars: set[str],
            aliases: dict[str, set[str]],
            cbools: dict[str, bool],
            kaliases: dict[str, set[str]],
        ) -> tuple[bool, bool]:
            """Return (triton_touched, untouched_cublas) for expr while recording reachable launches."""
            nonlocal substantive_seen
            if isinstance(expr, ast.Name):
                if expr.id in touched:
                    return True, False
                return False, expr.id in c_vars
            if isinstance(expr, ast.Constant):
                return False, False
            if isinstance(expr, ast.Attribute):
                if isinstance(expr.value, ast.Name) and expr.value.id == "self":
                    key = f"self.{expr.attr}"
                    if key in touched:
                        return True, False
                    return False, key in c_vars
                if expr.attr in _METADATA_TENSOR_ATTRS:
                    _eval_expr(expr.value, touched, c_vars, aliases, cbools, kaliases)
                    return False, False
                return _eval_expr(expr.value, touched, c_vars, aliases, cbools, kaliases)
            if isinstance(expr, ast.Subscript):
                if isinstance(expr.value, (ast.Tuple, ast.List)):
                    ok_i, idx_val = _eval_static_const(expr.slice)
                    if ok_i and type(idx_val) is int and -len(expr.value.elts) <= idx_val < len(expr.value.elts):
                        elt_results = [
                            _eval_expr(e, touched, c_vars, aliases, cbools, kaliases) for e in expr.value.elts
                        ]
                        return elt_results[idx_val]
                _eval_expr(expr.slice, touched, c_vars, aliases, cbools, kaliases)
                return _eval_expr(expr.value, touched, c_vars, aliases, cbools, kaliases)
            if isinstance(expr, ast.BinOp):
                lt, lc = _eval_expr(expr.left, touched, c_vars, aliases, cbools, kaliases)
                rt, rc = _eval_expr(expr.right, touched, c_vars, aliases, cbools, kaliases)
                if isinstance(expr.op, ast.Mult) and (_is_literal_zero(expr.left) or _is_literal_zero(expr.right)):
                    return False, False
                if isinstance(expr.op, ast.MatMult):
                    if lt or rt:
                        return True, False
                    return False, True
                if lt or rt:
                    return True, False
                return False, lc or rc
            if isinstance(expr, ast.UnaryOp):
                return _eval_expr(expr.operand, touched, c_vars, aliases, cbools, kaliases)
            if isinstance(expr, ast.BoolOp):
                any_t = False
                any_c = False
                for val in expr.values:
                    vt, vc = _eval_expr(val, touched, c_vars, aliases, cbools, kaliases)
                    any_t = any_t or vt
                    any_c = any_c or vc
                    sb = _eval_static_bool(val, cbools)
                    if isinstance(expr.op, ast.And) and sb is False:
                        return False, False
                    if isinstance(expr.op, ast.Or) and sb is True:
                        break
                return (True, False) if any_t else (False, any_c)
            if isinstance(expr, ast.IfExp):
                _eval_expr(expr.test, touched, c_vars, aliases, cbools, kaliases)
                cond = _eval_static_bool(expr.test, cbools)
                if cond is True:
                    return _eval_expr(expr.body, touched, c_vars, aliases, cbools, kaliases)
                if cond is False:
                    return _eval_expr(expr.orelse, touched, c_vars, aliases, cbools, kaliases)
                bt, bc = _eval_expr(expr.body, touched, c_vars, aliases, cbools, kaliases)
                et, ec = _eval_expr(expr.orelse, touched, c_vars, aliases, cbools, kaliases)
                return (True, False) if (bt or et) else (False, bc or ec)
            if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
                any_t = False
                any_c = False
                for elt in expr.elts:
                    et, ec = _eval_expr(elt, touched, c_vars, aliases, cbools, kaliases)
                    any_t = any_t or et
                    any_c = any_c or ec
                return (True, False) if any_t else (False, any_c)
            if isinstance(expr, ast.Dict):
                any_t = False
                any_c = False
                for k, v in zip(expr.keys, expr.values, strict=False):
                    if k is not None:
                        _eval_expr(k, touched, c_vars, aliases, cbools, kaliases)
                    vt, vc = _eval_expr(v, touched, c_vars, aliases, cbools, kaliases)
                    any_t = any_t or vt
                    any_c = any_c or vc
                return (True, False) if any_t else (False, any_c)
            if isinstance(expr, ast.Lambda):
                return False, False
            if isinstance(expr, ast.Call):
                # Case 1: Verified Triton kernel launch kernel[grid](*args, **kwargs)
                if isinstance(expr.func, ast.Subscript):
                    ktargets = _extract_kernel_targets(expr.func.value, cbools, kaliases)
                    if ktargets:
                        _eval_expr(expr.func.slice, touched, c_vars, aliases, cbools, kaliases)
                        for a in expr.args:
                            _eval_expr(a, touched, c_vars, aliases, cbools, kaliases)
                        for kw in expr.keywords:
                            _eval_expr(kw.value, touched, c_vars, aliases, cbools, kaliases)
                        if _is_statically_zero_grid(expr.func.slice, zero_grid_vars):
                            return False, False
                        launched.update(ktargets)
                        if ktargets <= substantive_triton_kernels:
                            substantive_seen = True
                            # Intersect written params across targets if dispatched via alias; exact for single kernel.
                            w_indices: set[int] | None = None
                            w_names: set[str] | None = None
                            for kt in ktargets:
                                ki = kernel_infos[kt]
                                w_indices = (
                                    set(ki.written_param_indices)
                                    if w_indices is None
                                    else (w_indices & ki.written_param_indices)
                                )
                                w_names = (
                                    set(ki.written_param_names)
                                    if w_names is None
                                    else (w_names & ki.written_param_names)
                                )
                            w_indices = w_indices or set()
                            w_names = w_names or set()
                            for arg_idx, arg_expr in enumerate(expr.args):
                                if isinstance(arg_expr, ast.Starred):
                                    if w_indices or w_names:
                                        for v in _extract_launch_arg_target_vars(arg_expr.value):
                                            _mark_touched(v, touched, c_vars, aliases, record_param_mutation=True)
                                elif arg_idx in w_indices:
                                    for v in _extract_launch_arg_target_vars(arg_expr):
                                        _mark_touched(v, touched, c_vars, aliases, record_param_mutation=True)
                            for kw in expr.keywords:
                                if kw.arg is not None and kw.arg in w_names:
                                    for v in _extract_launch_arg_target_vars(kw.value):
                                        _mark_touched(v, touched, c_vars, aliases, record_param_mutation=True)
                        # Kernel launch returns CompiledKernel, not a tensor.
                        return False, False

                # Case 2: Helper method or top-level/nested Python function
                helper = _resolve_helper_call(expr.func)
                if helper is not None:
                    callee_fn, is_bound, callee_cls_methods = helper
                    pos_res = [_eval_expr(a, touched, c_vars, aliases, cbools, kaliases) for a in expr.args]
                    kw_res = {
                        kw.arg: _eval_expr(kw.value, touched, c_vars, aliases, cbools, kaliases)
                        for kw in expr.keywords
                        if kw.arg is not None
                    }
                    if id(callee_fn) in call_stack:
                        return False, False
                    offset = 1 if is_bound else 0
                    t_idx = frozenset(idx + offset for idx, (t, _) in enumerate(pos_res) if t)
                    c_idx = frozenset(idx + offset for idx, (t, c) in enumerate(pos_res) if not t and c)
                    t_kw = frozenset(k for k, (t, _) in kw_res.items() if t)
                    c_kw = frozenset(k for k, (t, c) in kw_res.items() if not t and c)
                    sub_res = _analyze_nonjit_fn(
                        callee_fn,
                        cls_methods=callee_cls_methods,
                        tainted_param_indices=t_idx,
                        tainted_param_names=t_kw,
                        cublas_param_indices=c_idx,
                        cublas_param_names=c_kw,
                        call_stack=call_stack | {id(callee_fn)},
                    )
                    launched.update(sub_res.launched_kernels)
                    substantive_seen = substantive_seen or sub_res.substantive_launch_seen
                    for m_idx in sub_res.mutated_param_indices:
                        caller_idx = m_idx - offset
                        if 0 <= caller_idx < len(expr.args):
                            for v in _extract_launch_arg_target_vars(expr.args[caller_idx]):
                                _mark_touched(v, touched, c_vars, aliases, record_param_mutation=True)
                    for kw in expr.keywords:
                        if kw.arg is not None and kw.arg in sub_res.mutated_param_names:
                            for v in _extract_launch_arg_target_vars(kw.value):
                                _mark_touched(v, touched, c_vars, aliases, record_param_mutation=True)
                    return sub_res.return_touched, (not sub_res.return_touched and sub_res.return_cublas)

                # Case 3: Standard PyTorch / Python call
                parts = _call_root_parts(expr.func)
                is_cublas_call = _is_hybrid_cublas_torch_call(parts)
                recv_t, recv_c = (False, False)
                if isinstance(expr.func, ast.Attribute):
                    if expr.func.attr in _HYBRID_CUBLAS_TENSOR_METHODS:
                        is_cublas_call = True
                    recv_t, recv_c = _eval_expr(expr.func.value, touched, c_vars, aliases, cbools, kaliases)
                else:
                    _eval_expr(expr.func, touched, c_vars, aliases, cbools, kaliases)
                arg_t = False
                arg_c = False
                for a in expr.args:
                    at, ac = _eval_expr(a, touched, c_vars, aliases, cbools, kaliases)
                    arg_t = arg_t or at
                    arg_c = arg_c or ac
                for kw in expr.keywords:
                    kt, kc = _eval_expr(kw.value, touched, c_vars, aliases, cbools, kaliases)
                    arg_t = arg_t or kt
                    arg_c = arg_c or kc

                if _is_buffer_alloc_call(expr):
                    return False, False
                if isinstance(expr.func, ast.Attribute) and expr.func.attr in _METADATA_TENSOR_METHODS:
                    return False, False
                if isinstance(expr.func, ast.Attribute) and expr.func.attr.endswith("_") and arg_t:
                    for v in _extract_launch_arg_target_vars(expr.func.value):
                        _mark_touched(v, touched, c_vars, aliases, record_param_mutation=True)
                    return True, False
                if recv_t or arg_t:
                    return True, False
                if is_cublas_call or recv_c or arg_c:
                    return False, True
                return False, False

            any_t = False
            any_c = False
            for field_name in expr._fields:
                val = getattr(expr, field_name, None)
                if isinstance(val, ast.AST):
                    vt, vc = _eval_expr(val, touched, c_vars, aliases, cbools, kaliases)
                    any_t = any_t or vt
                    any_c = any_c or vc
                elif type(val) is list:
                    for item in val:
                        if isinstance(item, ast.AST):
                            vt, vc = _eval_expr(item, touched, c_vars, aliases, cbools, kaliases)
                            any_t = any_t or vt
                            any_c = any_c or vc
            return (True, False) if any_t else (False, any_c)

        def _bind_assign_target(
            tgt: ast.AST,
            val_expr: ast.AST,
            val_t: bool,
            val_c: bool,
            touched: set[str],
            c_vars: set[str],
            aliases: dict[str, set[str]],
            cbools: dict[str, bool],
            kaliases: dict[str, set[str]],
        ) -> None:
            if isinstance(tgt, ast.Name) or (
                isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self"
            ):
                var_name = tgt.id if isinstance(tgt, ast.Name) else f"self.{tgt.attr}"
                src_var = _extract_view_source_var(val_expr)
                ktargets = _extract_kernel_targets(val_expr, cbools, kaliases)
                sbool = _eval_static_bool(val_expr, cbools)
                _clear_var(var_name, touched, c_vars, aliases, cbools, kaliases)
                if src_var is not None and src_var != var_name:
                    aliases.setdefault(var_name, set()).add(src_var)
                    aliases.setdefault(src_var, set()).add(var_name)
                if val_t:
                    touched.add(var_name)
                elif val_c:
                    c_vars.add(var_name)
                if ktargets:
                    kaliases[var_name] = ktargets
                if sbool is not None:
                    cbools[var_name] = sbool
                if _is_statically_zero_grid(val_expr, zero_grid_vars):
                    zero_grid_vars.add(var_name)
                else:
                    zero_grid_vars.discard(var_name)
            elif isinstance(tgt, ast.Subscript):
                if val_t:
                    for v in _extract_launch_arg_target_vars(tgt.value):
                        _mark_touched(v, touched, c_vars, aliases, record_param_mutation=True)
            elif isinstance(tgt, (ast.Tuple, ast.List)):
                if isinstance(val_expr, (ast.Tuple, ast.List)) and len(tgt.elts) == len(val_expr.elts):
                    for sub_t, sub_v in zip(tgt.elts, val_expr.elts, strict=False):
                        st, sc = _eval_expr(sub_v, touched, c_vars, aliases, cbools, kaliases)
                        _bind_assign_target(sub_t, sub_v, st, sc, touched, c_vars, aliases, cbools, kaliases)
                else:
                    for sub_t in tgt.elts:
                        _bind_assign_target(sub_t, val_expr, val_t, val_c, touched, c_vars, aliases, cbools, kaliases)

        def _walk_stmts(
            stmts: list[ast.stmt],
            touched: set[str],
            c_vars: set[str],
            aliases: dict[str, set[str]],
            cbools: dict[str, bool],
            kaliases: dict[str, set[str]],
        ) -> bool:
            nonlocal return_touched, untouched_cublas_return, return_cublas
            for stmt in stmts:
                if isinstance(stmt, ast.Assign):
                    if (
                        len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], (ast.Tuple, ast.List))
                        and isinstance(stmt.value, (ast.Tuple, ast.List))
                        and len(stmt.targets[0].elts) == len(stmt.value.elts)
                    ):
                        elt_evals = [
                            _eval_expr(e, touched, c_vars, aliases, cbools, kaliases) for e in stmt.value.elts
                        ]
                        for sub_t, sub_v, (st, sc) in zip(
                            stmt.targets[0].elts, stmt.value.elts, elt_evals, strict=False
                        ):
                            _bind_assign_target(sub_t, sub_v, st, sc, touched, c_vars, aliases, cbools, kaliases)
                    else:
                        vt, vc = _eval_expr(stmt.value, touched, c_vars, aliases, cbools, kaliases)
                        for tgt in stmt.targets:
                            _bind_assign_target(tgt, stmt.value, vt, vc, touched, c_vars, aliases, cbools, kaliases)
                elif isinstance(stmt, ast.AnnAssign):
                    if stmt.value is not None:
                        vt, vc = _eval_expr(stmt.value, touched, c_vars, aliases, cbools, kaliases)
                        _bind_assign_target(
                            stmt.target, stmt.value, vt, vc, touched, c_vars, aliases, cbools, kaliases
                        )
                elif isinstance(stmt, ast.AugAssign):
                    vt, vc = _eval_expr(stmt.value, touched, c_vars, aliases, cbools, kaliases)
                    if isinstance(stmt.target, ast.Name):
                        cbools.pop(stmt.target.id, None)
                    if vt:
                        for v in _extract_launch_arg_target_vars(stmt.target):
                            _mark_touched(v, touched, c_vars, aliases, record_param_mutation=True)
                    elif vc and isinstance(stmt.target, ast.Name) and stmt.target.id not in touched:
                        c_vars.add(stmt.target.id)
                elif isinstance(stmt, ast.Expr):
                    _eval_expr(stmt.value, touched, c_vars, aliases, cbools, kaliases)
                elif isinstance(stmt, ast.Return):
                    if stmt.value is not None:
                        rt, rc = _eval_expr(stmt.value, touched, c_vars, aliases, cbools, kaliases)
                        if rt:
                            return_touched = True
                        elif rc:
                            untouched_cublas_return = True
                            return_cublas = True
                    return True
                elif isinstance(stmt, (ast.Raise, ast.Break, ast.Continue)):
                    return True
                elif isinstance(stmt, ast.FunctionDef):
                    nested_fns[stmt.name] = stmt
                elif isinstance(stmt, (ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                elif isinstance(stmt, ast.If):
                    _eval_expr(stmt.test, touched, c_vars, aliases, cbools, kaliases)
                    cond = _eval_static_bool(stmt.test, cbools)
                    if cond is True:
                        if _walk_stmts(stmt.body, touched, c_vars, aliases, cbools, kaliases):
                            return True
                    elif cond is False:
                        if _walk_stmts(stmt.orelse, touched, c_vars, aliases, cbools, kaliases):
                            return True
                    else:
                        t_b, t_e = set(touched), set(touched)
                        c_b, c_e = set(c_vars), set(c_vars)
                        a_b = {k: set(v) for k, v in aliases.items()}
                        a_e = {k: set(v) for k, v in aliases.items()}
                        cb_b, cb_e = dict(cbools), dict(cbools)
                        ka_b = {k: set(v) for k, v in kaliases.items()}
                        ka_e = {k: set(v) for k, v in kaliases.items()}
                        term_b = _walk_stmts(stmt.body, t_b, c_b, a_b, cb_b, ka_b)
                        term_e = _walk_stmts(stmt.orelse, t_e, c_e, a_e, cb_e, ka_e)
                        if term_b and term_e:
                            return True
                        if term_b:
                            touched.clear()
                            touched.update(t_e)
                            c_vars.clear()
                            c_vars.update(c_e)
                            aliases.clear()
                            aliases.update(a_e)
                            cbools.clear()
                            cbools.update(cb_e)
                            kaliases.clear()
                            kaliases.update(ka_e)
                        elif term_e:
                            touched.clear()
                            touched.update(t_b)
                            c_vars.clear()
                            c_vars.update(c_b)
                            aliases.clear()
                            aliases.update(a_b)
                            cbools.clear()
                            cbools.update(cb_b)
                            kaliases.clear()
                            kaliases.update(ka_b)
                        else:
                            touched.clear()
                            touched.update(t_b | t_e)
                            c_vars.clear()
                            c_vars.update((c_b | c_e) - touched)
                            aliases.clear()
                            for k in set(a_b) | set(a_e):
                                aliases[k] = a_b.get(k, set()) | a_e.get(k, set())
                            cbools.clear()
                            for k in set(cb_b) & set(cb_e):
                                if cb_b[k] == cb_e[k]:
                                    cbools[k] = cb_b[k]
                            kaliases.clear()
                            for k in set(ka_b) | set(ka_e):
                                kaliases[k] = ka_b.get(k, set()) | ka_e.get(k, set())
                elif isinstance(stmt, ast.While):
                    _eval_expr(stmt.test, touched, c_vars, aliases, cbools, kaliases)
                    if _eval_static_bool(stmt.test, cbools) is False:
                        if _walk_stmts(stmt.orelse, touched, c_vars, aliases, cbools, kaliases):
                            return True
                    else:
                        cbools.clear()
                        for _ in range(2):
                            _walk_stmts(stmt.body, touched, c_vars, aliases, {}, kaliases)
                        _walk_stmts(stmt.orelse, touched, c_vars, aliases, cbools, kaliases)
                elif isinstance(stmt, ast.For):
                    _eval_expr(stmt.iter, touched, c_vars, aliases, cbools, kaliases)
                    if _is_statically_empty_iter(stmt.iter):
                        if _walk_stmts(stmt.orelse, touched, c_vars, aliases, cbools, kaliases):
                            return True
                    else:
                        cbools.clear()
                        for _ in range(2):
                            _walk_stmts(stmt.body, touched, c_vars, aliases, {}, kaliases)
                        _walk_stmts(stmt.orelse, touched, c_vars, aliases, cbools, kaliases)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        _eval_expr(item.context_expr, touched, c_vars, aliases, cbools, kaliases)
                    if _walk_stmts(stmt.body, touched, c_vars, aliases, cbools, kaliases):
                        return True
                elif isinstance(stmt, ast.Try):
                    _walk_stmts(stmt.body, touched, c_vars, aliases, dict(cbools), kaliases)
                    for h in stmt.handlers:
                        _walk_stmts(h.body, touched, c_vars, aliases, {}, kaliases)
                    _walk_stmts(stmt.orelse, touched, c_vars, aliases, dict(cbools), kaliases)
                    _walk_stmts(stmt.finalbody, touched, c_vars, aliases, dict(cbools), kaliases)
                elif isinstance(stmt, ast.Assert):
                    _eval_expr(stmt.test, touched, c_vars, aliases, cbools, kaliases)
                    if stmt.msg is not None:
                        _eval_expr(stmt.msg, touched, c_vars, aliases, cbools, kaliases)
            return False

        _walk_stmts(fn_node.body, triton_touched, cublas_vars, view_aliases, const_bools, local_kernel_aliases)
        return _FnDataflowResult(
            launched_kernels=launched,
            substantive_launch_seen=substantive_seen,
            return_touched=return_touched,
            untouched_cublas_return=untouched_cublas_return,
            return_cublas=return_cublas,
            mutated_param_indices=mutated_param_indices,
            mutated_param_names=mutated_param_names,
        )

    def _expr_references_bias(expr: ast.AST) -> bool:
        for node in _iter_ast_nodes(expr):
            if isinstance(node, ast.Attribute) and node.attr == "bias":
                return True
            if (
                isinstance(node, ast.Call)
                and _call_root_parts(node.func) == ["getattr"]
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "bias"
            ):
                return True
        return False

    for cls_node in model_new_classes:
        cls_methods: dict[str, ast.FunctionDef] = {
            item.name: item for item in cls_node.body if isinstance(item, ast.FunctionDef)
        }
        init_fn = cls_methods.get("__init__")
        fwd_fn = cls_methods.get("forward")
        if init_fn is None:
            continue

        # Track __init__ params/locals statically bound to False so nn.Linear(..., bias=use_bias) with False doesn't FP.
        init_false_names: set[str] = set()
        init_args = init_fn.args.args + init_fn.args.kwonlyargs
        init_defaults: list[ast.expr | None] = (
            [None] * (len(init_fn.args.args) - len(init_fn.args.defaults))
            + list(init_fn.args.defaults)
            + list(init_fn.args.kw_defaults)
        )
        for arg, dflt in zip(init_args, init_defaults, strict=False):
            if isinstance(dflt, ast.Constant) and dflt.value is False:
                init_false_names.add(arg.arg)
        for sub in _iter_ast_nodes(init_fn):
            if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Name):
                        if isinstance(sub.value, ast.Constant) and sub.value.value is False:
                            init_false_names.add(tgt.id)
                        else:
                            init_false_names.discard(tgt.id)

        # Track self.<attr> aliases initialized from a .bias attribute (e.g. self.b = self.linear.bias).
        bias_local_aliases: set[str] = set()
        linear_bias_self_aliases: set[str] = set()
        for sub in _iter_ast_nodes(init_fn):
            if isinstance(sub, ast.Assign):
                refs_bias = _expr_references_bias(sub.value) or (
                    isinstance(sub.value, ast.Name) and sub.value.id in bias_local_aliases
                )
                if refs_bias:
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            bias_local_aliases.add(tgt.id)
                        elif (
                            isinstance(tgt, ast.Attribute)
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id == "self"
                        ):
                            linear_bias_self_aliases.add(tgt.attr)

        has_linear_with_bias = False
        for sub in _iter_ast_nodes(init_fn):
            if not isinstance(sub, ast.Call):
                continue
            parts = _call_root_parts(sub.func)
            is_linear_call = (
                (len(parts) == 2 and parts[0] in nn_aliases and parts[1] == "Linear")
                or (len(parts) == 3 and parts[0] in torch_aliases and parts[1:3] == ["nn", "Linear"])
                or (len(parts) == 1 and parts[0] in nn_linear_aliases)
            )
            if not is_linear_call:
                continue
            bias_kw = next((kw.value for kw in sub.keywords if kw.arg == "bias"), None)
            bias_arg = bias_kw if bias_kw is not None else (sub.args[2] if len(sub.args) >= 3 else None)
            is_bias_false = (isinstance(bias_arg, ast.Constant) and bias_arg.value is False) or (
                isinstance(bias_arg, ast.Name) and bias_arg.id in init_false_names
            )
            if not is_bias_false:
                has_linear_with_bias = True
                break

        if has_linear_with_bias:
            reads_bias = False
            if fwd_fn is not None:
                # Traverse forward() plus any helper methods on self / module-level helper functions it calls.
                visited_fns: set[int] = set()
                fn_worklist: list[ast.FunctionDef] = [fwd_fn]
                while fn_worklist and not reads_bias:
                    cur_fn = fn_worklist.pop()
                    if id(cur_fn) in visited_fns:
                        continue
                    visited_fns.add(id(cur_fn))
                    for sub in _iter_ast_nodes(cur_fn):
                        if isinstance(sub, ast.Attribute) and sub.attr == "bias":
                            reads_bias = True
                            break
                        if (
                            isinstance(sub, ast.Attribute)
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id == "self"
                            and sub.attr in linear_bias_self_aliases
                        ):
                            reads_bias = True
                            break
                        if (
                            isinstance(sub, ast.Call)
                            and _call_root_parts(sub.func) == ["getattr"]
                            and len(sub.args) >= 2
                            and isinstance(sub.args[1], ast.Constant)
                            and sub.args[1].value == "bias"
                        ):
                            reads_bias = True
                            break
                        if isinstance(sub, ast.Call):
                            c_parts = _call_root_parts(sub.func)
                            if len(c_parts) == 2 and c_parts[0] == "self" and c_parts[1] in cls_methods:
                                fn_worklist.append(cls_methods[c_parts[1]])
                            elif len(c_parts) == 1 and c_parts[0] in top_level_nonjit_fns:
                                fn_worklist.append(top_level_nonjit_fns[c_parts[0]])
            if not reads_bias and _MODELNEW_LINEAR_BIAS_VIOLATION_MSG not in violations:
                violations.append(_MODELNEW_LINEAR_BIAS_VIOLATION_MSG)

    # Scan entire AST once for invalid tl.Config attributes, invalid triton.Config dict keys,
    # and direct aliasing of torch.ops.aten / torch._C._nn.
    for node_any in _iter_ast_nodes(tree):
        if isinstance(node_any, ast.Call):
            parts = _call_root_parts(node_any.func)
            is_triton_cfg_call = parts == ["Config"] or (
                len(parts) == 2 and parts[0] in triton_aliases and parts[1] == "Config"
            )
            if is_triton_cfg_call:
                dict_node = (
                    node_any.args[0]
                    if node_any.args
                    else next((kw.value for kw in node_any.keywords if kw.arg == "kwargs"), None)
                )
                if isinstance(dict_node, ast.Dict):
                    for k in dict_node.keys:
                        if (
                            isinstance(k, ast.Constant)
                            and isinstance(k.value, str)
                            and k.value in _TRITON_CONFIG_TOPLEVEL_ONLY_KEYS
                        ):
                            if k.value == "key":
                                msg = (
                                    "Invalid triton.Config dict key 'key': pass key=[...] on "
                                    "@triton.autotune(configs=..., key=[...]), never inside triton.Config({...})"
                                )
                            else:
                                msg = (
                                    f"Invalid triton.Config dict key '{k.value}': pass {k.value}=... as a top-level "
                                    f"kwarg of triton.Config(dict, num_warps=..., num_stages=...), never inside the first dict"
                                )
                            if msg not in violations:
                                violations.append(msg)
        elif isinstance(node_any, ast.Attribute):
            if node_any.attr == "Config":
                parts = _call_root_parts(node_any)
                if _is_banned_tl_config_parts(parts, tl_aliases) and _TRITON_TL_CONFIG_VIOLATION_MSG not in violations:
                    violations.append(_TRITON_TL_CONFIG_VIOLATION_MSG)
            elif node_any.attr in ("aten", "prims", "_nn"):
                parts = _call_root_parts(node_any)
                if (
                    len(parts) == 3
                    and parts[0] in torch_aliases
                    and parts[1:3] in (["ops", "aten"], ["ops", "prims"], ["_C", "_nn"])
                ):
                    msg = f"Banned PyTorch eager fallback: '{'.'.join(parts)}'"
                    if not any(v.startswith(msg) for v in violations):
                        violations.append(msg)

    # Reachability-aware kernel launch + hybrid cuBLAS/Triton dataflow coupling analysis.
    launched_kernels: set[str] = set()
    hybrid_dataflow_ok = False
    if model_new_classes:
        fwd_results: list[_FnDataflowResult] = []
        for cls_node in model_new_classes:
            cls_methods = {item.name: item for item in cls_node.body if isinstance(item, ast.FunctionDef)}
            fwd_fn = cls_methods.get("forward")
            if fwd_fn is None:
                continue
            res_fwd = _analyze_nonjit_fn(fwd_fn, cls_methods=cls_methods, call_stack=frozenset({id(fwd_fn)}))
            launched_kernels.update(res_fwd.launched_kernels)
            fwd_results.append(res_fwd)
        if fwd_results:
            hybrid_dataflow_ok = all(
                r.substantive_launch_seen and r.return_touched and not r.untouched_cublas_return for r in fwd_results
            )
    else:
        top_results: list[_FnDataflowResult] = []
        for fn_node in top_level_nonjit_fns.values():
            res_top = _analyze_nonjit_fn(fn_node, cls_methods={}, call_stack=frozenset({id(fn_node)}))
            launched_kernels.update(res_top.launched_kernels)
            top_results.append(res_top)
        hybrid_dataflow_ok = any(
            r.substantive_launch_seen
            and (r.return_touched or bool(r.mutated_param_indices))
            and not r.untouched_cublas_return
            for r in top_results
        )

    has_kernel_launch = bool(launched_kernels)
    launched_substantive = launched_kernels & substantive_triton_kernels

    # Reject empty/body-less and non-substantive @triton.jit kernels.
    for k_name, kinfo in kernel_infos.items():
        if kinfo.is_empty_body and (strict_silicon_lessons or allow_hybrid_cublas_triton):
            msg = f"Dummy/no-op @triton.jit kernel '{k_name}': empty body (missing tl.load and tl.store/tl.atomic_*)"
            if msg not in violations:
                violations.append(msg)

    for k_name in sorted(launched_kernels):
        kinfo = kernel_infos.get(k_name)
        if kinfo is None:
            continue
        if not kinfo.has_tl_load and not kinfo.has_tl_store:
            if strict_silicon_lessons or allow_hybrid_cublas_triton:
                msg = (
                    f"Dummy/no-op @triton.jit kernel '{k_name}': launched kernel performs neither "
                    f"tl.load nor tl.store/tl.atomic_*"
                )
                if msg not in violations:
                    violations.append(msg)
        elif allow_hybrid_cublas_triton and k_name not in substantive_triton_kernels:
            missing = "tl.load" if not kinfo.has_tl_load else "tl.store/tl.atomic_*"
            msg = (
                f"Hybrid cuBLAS+Triton violation: launched @triton.jit kernel '{k_name}' is non-substantive "
                f"(missing {missing}; requires both tl.load and tl.store/tl.atomic_*)"
            )
            if msg not in violations:
                violations.append(msg)

    if has_kernel_launch and not launched_substantive and (allow_hybrid_cublas_triton or strict_silicon_lessons):
        msg = (
            "No substantive @triton.jit kernel launched on a reachable path "
            "(requires both tl.load and tl.store/tl.atomic_*)"
        )
        if msg not in violations:
            violations.append(msg)

    if deferred_cublas_violations:
        hybrid_ok = bool(triton_kernels) and has_kernel_launch and bool(launched_substantive) and hybrid_dataflow_ok
        if not hybrid_ok:
            if has_kernel_launch and launched_substantive and not hybrid_dataflow_ok:
                violations.append(
                    "Hybrid cuBLAS+Triton dataflow violation: ModelNew.forward returns cuBLAS output "
                    "without any tensor written by a reachable substantive @triton.jit kernel flowing into the return value"
                )
            violations.extend(deferred_cublas_violations)
    if not triton_kernels:
        violations.append("No @triton.jit kernel function defined")
    if not has_kernel_launch:
        violations.append("No Triton kernel[grid](...) launch detected")

    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    return ASTValidationResult(
        passed=len(violations) == 0,
        violations=violations,
        warnings=warnings,
        triton_kernels=triton_kernels,
        has_kernel_launch=has_kernel_launch,
        autotune_configs_found=autotune_cfgs_found,
        autotune_bomb_detected=autotune_bomb,
        elapsed_ms=round(elapsed_ms, 4),
    )


@dataclass
class OpDAGProblem:
    """Procedural TorchInductor blind-spot PyTorch nn.Module task and roofline metadata."""

    problem_id: str
    seed: int
    family: str
    target_arch: TargetHardware
    dtype: str
    reference_code: str
    shape_params: dict[str, Any]
    min_bytes_moved: int
    flops: int
    bottleneck_class: BottleneckClass
    recommended_plan: StrategistPlan
    inductor_blind_spot: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["recommended_plan"] = self.recommended_plan.to_dict()
        return data


def _resolve_op_dag_split(
    seed: int, split: Literal["auto", "train", "eval", "test"] | None
) -> Literal["train", "eval"]:
    if split == "train":
        return "train"
    if split in ("eval", "test"):
        return "eval"
    # Partition train seeds ([100, 19999] and V4/V5 [200000, 299999]) cleanly from
    # Ring-2 / held-out eval seeds (< 100, [20000, 199999], and >= 300000).
    if 100 <= seed < 20000 or 200000 <= seed < 300000:
        return "train"
    return "eval"


def _next_pow2(val: int) -> int:
    return 1 if val <= 1 else 1 << (val - 1).bit_length()


def build_op_dag(
    seed: int,
    target_arch: TargetHardware = "SM89",
    family: str | None = None,
    dtype: str | None = None,
    scale_profile: Literal["bench", "small"] = "bench",
    split: Literal["auto", "train", "eval", "test"] | None = "auto",
) -> OpDAGProblem:
    """Build a seeded, KernelBench-disjoint PyTorch nn.Module Op-DAG targeting TorchInductor blind spots.

    Parameterizes shapes, op hyperparameters, and dtype (50% fp32 / 50% bf16 when ``dtype`` is omitted or ``"auto"``)
    deterministically from ``seed`` with strictly disjoint ``train`` vs ``eval`` structural regimes.
    """
    hw = resolve_hardware_spec(target_arch)
    fam = family or DAG_FAMILIES[seed % len(DAG_FAMILIES)]
    if fam not in DAG_FAMILIES:
        raise ValueError(f"Unknown DAG family {fam!r}; expected one of {DAG_FAMILIES}")
    fam_idx = DAG_FAMILIES.index(fam)
    eff_split = _resolve_op_dag_split(seed, split)

    seed_bytes = hashlib.sha256(f"{seed}:{fam}:{eff_split}:{scale_profile}".encode()).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "little"))

    if dtype is None or dtype == "auto":
        # Deterministic stratified 50% fp32 / 50% bf16 across sequential seeds, per-family progressions, and eval splits.
        eff_dtype = "float32" if ((seed + (seed // len(DAG_FAMILIES)) + (fam_idx // 2)) % 2 == 0) else "bfloat16"
    else:
        eff_dtype = str(dtype)

    elem_bytes = 2 if eff_dtype in ("bfloat16", "float16") else 4
    torch_dtype = f"torch.{eff_dtype}"

    if fam == "online_softcap_kl_reduction":
        if scale_profile == "bench":
            if eff_split == "train":
                b_dim = rng.choice([512, 768, 1024, 1536, 2048])
                v_dim = rng.choice([2048, 3072, 4096, 5120, 6144, 8192])
                softcap = round(rng.uniform(15.0, 30.0), 1)
                temp = round(rng.uniform(0.70, 1.35), 2)
            else:
                b_dim = rng.choice([640, 896, 1280, 1792])
                v_dim = rng.choice([2560, 3584, 4608, 7168])
                softcap = round(rng.uniform(31.0, 45.0), 1)
                temp = round(rng.uniform(1.40, 2.00), 2)
        else:
            if eff_split == "train":
                b_dim = rng.choice([32, 48, 64, 96])
                v_dim = rng.choice([256, 384, 512, 768])
                softcap = round(rng.uniform(15.0, 30.0), 1)
                temp = round(rng.uniform(0.70, 1.35), 2)
            else:
                b_dim = rng.choice([40, 56, 80])
                v_dim = rng.choice([320, 448, 640])
                softcap = round(rng.uniform(31.0, 45.0), 1)
                temp = round(rng.uniform(1.40, 2.00), 2)
        min_bytes = b_dim * v_dim * 2 * elem_bytes + b_dim * 2 * 4
        flops = b_dim * v_dim * 18
        code = f"""import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, softcap={softcap}, temperature={temp}):
        super().__init__()
        self.softcap = softcap
        self.temperature = temperature

    def forward(self, logits_p: torch.Tensor, logits_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p_cap = self.softcap * torch.tanh(logits_p.float() / self.softcap) / self.temperature
        q_cap = self.softcap * torch.tanh(logits_q.float() / self.softcap) / self.temperature
        lp = F.log_softmax(p_cap, dim=-1)
        lq = F.log_softmax(q_cap, dim=-1)
        p = torch.exp(lp)
        rkl = (p * (lp - lq)).sum(dim=-1)
        ent = -(p * lp).sum(dim=-1)
        return rkl, ent

def get_init_inputs():
    return [{softcap}, {temp}]

def get_inputs(batch={b_dim}, width={v_dim}):
    g = torch.Generator(device="cuda").manual_seed({seed})
    p = torch.randn((batch, width), device="cuda", dtype={torch_dtype}, generator=g) * 2.5
    q = torch.randn((batch, width), device="cuda", dtype={torch_dtype}, generator=g) * 2.5
    return [p, q]
"""
        plan = StrategistPlan(
            problem_id=f"dag_{fam}_s{seed}",
            bottleneck_class="reduction_monoid",
            target_hardware=hw.arch_key,
            tile_budget=TileBudget(block_size=1024, num_warps=8, num_stages=2),
            do_not_specialize_contract=DoNotSpecializeContract(
                dynamic_scalar_args=["B", "V"],
                aligned_static_args=["BLOCK_V", "stride_pb", "stride_qb"],
                require_vocab_unspecialized=True,
            ),
            uses_tl_dot=False,
            math_transform="single_pass_online_softcap_lse_centered_kl_entropy",
            expected_bytes_moved=min_bytes,
            expected_flops=flops,
        )
        blind_spot = (
            "TorchInductor materializes intermediate [B, V] float32 tanh/log_softmax tensors in HBM across 3 passes"
        )
        shape_params = {"B": b_dim, "V": v_dim, "softcap": softcap, "temperature": temp, "split": eff_split}

    elif fam == "dynamic_shortconv_gated_fuse":
        if scale_profile == "bench":
            if eff_split == "train":
                b_dim = rng.choice([4, 8, 12, 16])
                s_dim = rng.choice([512, 768, 1024])
                d_dim = rng.choice([1024, 1536, 2048, 2560])
                if b_dim * s_dim * d_dim > 33_554_432:
                    b_dim = rng.choice([4, 8])
                head_dim_c = rng.choice([32, 64])
                k_tap = rng.choice([3, 5, 7, 9])
                res_scale = round(rng.uniform(0.35, 0.95), 2)
            else:
                b_dim = rng.choice([6, 10, 14])
                s_dim = rng.choice([640, 896, 1280])
                d_dim = rng.choice([1280, 1792, 2304])
                if b_dim * s_dim * d_dim > 33_554_432:
                    b_dim = 6
                head_dim_c = rng.choice([32, 64, 128])
                k_tap = rng.choice([4, 6, 8])
                res_scale = round(rng.uniform(1.05, 1.50), 2)
        else:
            if eff_split == "train":
                b_dim = rng.choice([2, 4, 6])
                s_dim = rng.choice([64, 96, 128])
                d_dim = rng.choice([128, 192, 256])
                head_dim_c = rng.choice([32, 64])
                k_tap = rng.choice([3, 5, 7, 9])
                res_scale = round(rng.uniform(0.35, 0.95), 2)
            else:
                b_dim = rng.choice([3, 5])
                s_dim = rng.choice([80, 112])
                d_dim = rng.choice([160, 224])
                head_dim_c = 32
                k_tap = rng.choice([4, 6])
                res_scale = round(rng.uniform(1.05, 1.50), 2)
        h_c = d_dim // head_dim_c
        min_bytes = (
            2 * b_dim * s_dim * d_dim + b_dim * s_dim * h_c * k_tap + d_dim + d_dim + b_dim * s_dim * d_dim
        ) * elem_bytes
        flops = b_dim * s_dim * d_dim * (2 * k_tap + 6)
        code = f"""import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, dim={d_dim}, kernel_size={k_tap}, heads={h_c}, res_scale={res_scale}):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.heads = heads
        self.res_scale = res_scale
        self.conv_w = nn.Parameter(torch.randn(kernel_size, dim) * 0.1)
        self.conv_b = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor, z: torch.Tensor, dyn_w: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        H = self.heads
        P = D // H
        K = self.kernel_size
        xp = F.pad(x.float(), (0, 0, K - 1, 0))
        win = xp.unfold(1, K, 1).permute(0, 1, 3, 2)
        w_eff = self.conv_w.float()[None, None, :, :] + dyn_w.float().transpose(2, 3).unsqueeze(-1).expand(B, S, K, H, P).reshape(B, S, K, D)
        conv_out = (win * w_eff).sum(dim=2) + self.conv_b.float()
        gated = F.silu(conv_out) * F.silu(z.float())
        return (gated + self.res_scale * x.float()).to(x.dtype)

def get_init_inputs():
    return [{d_dim}, {k_tap}, {h_c}, {res_scale}]

def get_inputs(batch={b_dim}, seq={s_dim}, dim={d_dim}):
    g = torch.Generator(device="cuda").manual_seed({seed})
    x = torch.randn((batch, seq, dim), device="cuda", dtype={torch_dtype}, generator=g)
    z = torch.randn((batch, seq, dim), device="cuda", dtype={torch_dtype}, generator=g)
    dyn_w = torch.randn((batch, seq, {h_c}, {k_tap}), device="cuda", dtype={torch_dtype}, generator=g) * 0.2
    return [x, z, dyn_w]
"""
        plan = StrategistPlan(
            problem_id=f"dag_{fam}_s{seed}",
            bottleneck_class="memory_bound_fusion",
            target_hardware=hw.arch_key,
            tile_budget=TileBudget(block_m=16, block_n=64, num_warps=4, num_stages=2),
            do_not_specialize_contract=DoNotSpecializeContract(
                dynamic_scalar_args=["B", "S"],
                aligned_static_args=["D", "H_c", "P_c", "K", "stride_xb", "stride_xt"],
                require_vocab_unspecialized=False,
            ),
            uses_tl_dot=False,
            math_transform="register_window_shift_dynamic_shortconv_silu_gate_residual",
            expected_bytes_moved=min_bytes,
            expected_flops=flops,
        )
        blind_spot = (
            "TorchInductor materializes [B, S, K, D] unfold window in HBM and breaks dynamic head broadcast fusion"
        )
        shape_params = {
            "B": b_dim,
            "S": s_dim,
            "D": d_dim,
            "K": k_tap,
            "H_c": h_c,
            "res_scale": res_scale,
            "split": eff_split,
        }

    elif fam == "l2_tile_reuse_dual_norm":
        wide_row = False
        if scale_profile == "bench":
            if eff_split == "train":
                wide_row = rng.random() < 0.25
                if wide_row:
                    m_dim = rng.choice([12, 24, 36])
                    h_dim = rng.choice([16384, 32768, 49152])
                else:
                    m_dim = rng.choice([1024, 2048, 3072, 4096, 6144])
                    h_dim = rng.choice([1536, 2048, 3072, 4096, 5120])
                gate_cap = round(rng.uniform(2.5, 5.5), 1)
                up_cap = round(rng.uniform(15.0, 28.0), 1)
                eps = rng.choice([1e-6, 5e-6, 1e-5])
            else:
                m_dim = rng.choice([1536, 2560, 3584, 5120])
                h_dim = rng.choice([1792, 2560, 3584, 4608])
                gate_cap = round(rng.uniform(6.0, 9.0), 1)
                up_cap = round(rng.uniform(30.0, 42.0), 1)
                eps = rng.choice([2e-6, 1e-4])
        else:
            if eff_split == "train":
                wide_row = rng.random() < 0.25
                if wide_row:
                    m_dim = rng.choice([8, 12, 16])
                    h_dim = rng.choice([1024, 1536, 2048])
                else:
                    m_dim = rng.choice([64, 96, 128, 192])
                    h_dim = rng.choice([128, 192, 256, 384])
                gate_cap = round(rng.uniform(2.5, 5.5), 1)
                up_cap = round(rng.uniform(15.0, 28.0), 1)
                eps = rng.choice([1e-6, 5e-6, 1e-5])
            else:
                m_dim = rng.choice([80, 112, 160])
                h_dim = rng.choice([160, 224, 320])
                gate_cap = round(rng.uniform(6.0, 9.0), 1)
                up_cap = round(rng.uniform(30.0, 42.0), 1)
                eps = rng.choice([2e-6, 1e-4])
        min_bytes = (4 * m_dim * h_dim + 2 * h_dim + 2 * m_dim * h_dim) * elem_bytes
        flops = m_dim * h_dim * 22
        code = f"""import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, hidden={h_dim}, gate_cap={gate_cap}, up_cap={up_cap}, eps={eps}):
        super().__init__()
        self.hidden = hidden
        self.gate_cap = gate_cap
        self.up_cap = up_cap
        self.eps = eps
        self.w_in = nn.Parameter(torch.ones(hidden))
        self.w_post = nn.Parameter(torch.ones(hidden))

    def forward(self, x: torch.Tensor, residual: torch.Tensor, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        h = x.float() + residual.float()
        rms1 = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + self.eps)
        h_norm = h * rms1 * self.w_in.float()
        g = self.gate_cap * torch.tanh(gate.float() / self.gate_cap)
        u = self.up_cap * torch.tanh(up.float() / self.up_cap)
        act = h_norm + F.silu(g) * u
        rms2 = torch.rsqrt((act * act).mean(dim=-1, keepdim=True) + self.eps)
        out = h_norm + act * rms2 * self.w_post.float()
        return out.to(x.dtype)

def get_init_inputs():
    return [{h_dim}, {gate_cap}, {up_cap}, {eps}]

def get_inputs(rows={m_dim}, hidden={h_dim}):
    g = torch.Generator(device="cuda").manual_seed({seed})
    x = torch.randn((rows, hidden), device="cuda", dtype={torch_dtype}, generator=g)
    res = torch.randn((rows, hidden), device="cuda", dtype={torch_dtype}, generator=g)
    gate = torch.randn((rows, hidden), device="cuda", dtype={torch_dtype}, generator=g)
    up = torch.randn((rows, hidden), device="cuda", dtype={torch_dtype}, generator=g)
    return [x, res, gate, up]
"""
        plan = StrategistPlan(
            problem_id=f"dag_{fam}_s{seed}",
            bottleneck_class="l2_tile_reuse",
            target_hardware=hw.arch_key,
            layout_family=(
                LayoutFamily.SPLIT_K_REDUCTION.value if wide_row else LayoutFamily.PERSISTENT_ROWSWEEP.value
            ),
            tile_budget=TileBudget(block_size=4096 if wide_row else 1024, num_warps=8, num_stages=2),
            do_not_specialize_contract=DoNotSpecializeContract(
                dynamic_scalar_args=["M"],
                aligned_static_args=["H", "stride_xm", "stride_rm", "stride_gm", "stride_um"],
                require_vocab_unspecialized=False,
            ),
            uses_tl_dot=False,
            math_transform="two_stream_register_rmsnorm_softcap_swiglu_l2_residency",
            expected_bytes_moved=min_bytes,
            expected_flops=flops,
        )
        blind_spot = "TorchInductor splits the two dependent row reductions across separate kernels, spilling 64 MiB intermediates out of registers"
        shape_params = {"M": m_dim, "H": h_dim, "gate_cap": gate_cap, "up_cap": up_cap, "eps": eps, "split": eff_split}

    elif fam == "grouped_segmented_reduction":
        wide_row = False
        if scale_profile == "bench":
            if eff_split == "train":
                wide_row = rng.random() < 0.25
                if wide_row:
                    n_tok = rng.choice([12, 24, 36])
                    d_dim = rng.choice([16384, 32768, 49152])
                    n_segs = rng.choice([4, 8, 16])
                else:
                    n_tok = rng.choice([2048, 4096, 6144, 8192, 12288])
                    d_dim = rng.choice([1024, 1536, 2048, 3072, 4096])
                    n_segs = rng.choice([4, 8, 16, 32])
                eps = rng.choice([1e-6, 5e-6, 1e-5])
            else:
                n_tok = rng.choice([3072, 5120, 7168, 10240])
                d_dim = rng.choice([1280, 1792, 2560, 3584])
                n_segs = rng.choice([6, 12, 24, 48])
                eps = rng.choice([2e-6, 1e-4])
        else:
            if eff_split == "train":
                wide_row = rng.random() < 0.25
                if wide_row:
                    n_tok = rng.choice([8, 12, 16])
                    d_dim = rng.choice([1024, 1536, 2048])
                    n_segs = rng.choice([4, 8])
                else:
                    n_tok = rng.choice([64, 96, 128, 192])
                    d_dim = rng.choice([128, 192, 256, 384])
                    n_segs = rng.choice([4, 8, 12])
                eps = rng.choice([1e-6, 5e-6, 1e-5])
            else:
                n_tok = rng.choice([80, 112, 160])
                d_dim = rng.choice([160, 224, 320])
                n_segs = rng.choice([6, 10, 16])
                eps = rng.choice([2e-6, 1e-4])
        min_bytes = (3 * n_tok * d_dim + 2 * n_segs * d_dim) * elem_bytes + n_tok * 8
        flops = n_tok * d_dim * 12
        code = f"""import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, dim={d_dim}, n_segs={n_segs}, eps={eps}):
        super().__init__()
        self.dim = dim
        self.n_segs = n_segs
        self.eps = eps
        self.seg_gamma = nn.Parameter(torch.ones(n_segs, dim))
        self.seg_bias = nn.Parameter(torch.zeros(n_segs, dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor, seg_ids: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.eps)
        gamma = self.seg_gamma[seg_ids].float()
        bias = self.seg_bias[seg_ids].float()
        normed = xf * inv_rms * gamma + bias
        gated = normed * F.silu(gate.float())
        inv_rms2 = torch.rsqrt((gated * gated).mean(dim=-1, keepdim=True) + self.eps)
        return (gated * inv_rms2 + xf).to(x.dtype)

def get_init_inputs():
    return [{d_dim}, {n_segs}, {eps}]

def get_inputs(n_tok={n_tok}, dim={d_dim}, n_segs={n_segs}):
    g = torch.Generator(device="cuda").manual_seed({seed})
    x = torch.randn((n_tok, dim), device="cuda", dtype={torch_dtype}, generator=g)
    gate = torch.randn((n_tok, dim), device="cuda", dtype={torch_dtype}, generator=g)
    seg_ids = torch.randint(0, n_segs, (n_tok,), device="cuda", dtype=torch.int64, generator=g)
    return [x, gate, seg_ids]
"""
        plan = StrategistPlan(
            problem_id=f"dag_{fam}_s{seed}",
            bottleneck_class="reduction_monoid",
            target_hardware=hw.arch_key,
            layout_family=(
                LayoutFamily.SPLIT_K_REDUCTION.value if wide_row else LayoutFamily.PERSISTENT_ROWSWEEP.value
            ),
            tile_budget=TileBudget(block_size=4096 if wide_row else 1024, num_warps=8, num_stages=2),
            do_not_specialize_contract=DoNotSpecializeContract(
                dynamic_scalar_args=["N_tok"],
                aligned_static_args=["D", "stride_xn", "stride_gn"],
                require_vocab_unspecialized=False,
            ),
            uses_tl_dot=False,
            math_transform="fused_gather_rmsnorm_silu_gate_residual",
            expected_bytes_moved=min_bytes,
            expected_flops=flops,
        )
        blind_spot = (
            "TorchInductor materializes [N_tok, D] gathered seg_gamma and seg_bias tensors before reduction+gate"
        )
        shape_params = {"N_tok": n_tok, "D": d_dim, "n_segs": n_segs, "eps": eps, "split": eff_split}

    elif fam == "fused_rope_qk_norm_scale":
        if scale_profile == "bench":
            if eff_split == "train":
                b_dim = rng.choice([4, 8, 12, 16])
                s_dim = rng.choice([512, 768, 1024, 1536])
                h_q = rng.choice([16, 24, 32, 48])
                d_dim = rng.choice([64, 80, 128, 160, 224, 256])
                if b_dim * s_dim * h_q * d_dim > 67_108_864:
                    b_dim = 4
                eps = rng.choice([1e-6, 5e-6, 1e-5])
                scale_mult = rng.choice([0.75, 1.0, 1.25])
            else:
                b_dim = rng.choice([6, 10, 14])
                s_dim = rng.choice([640, 896, 1280])
                h_q = rng.choice([20, 28, 40])
                d_dim = rng.choice([96, 192])
                if b_dim * s_dim * h_q * d_dim > 67_108_864:
                    b_dim = 6
                eps = rng.choice([2e-6, 1e-4])
                scale_mult = rng.choice([0.85, 1.15])
        else:
            if eff_split == "train":
                b_dim = rng.choice([2, 4, 6])
                s_dim = rng.choice([32, 48, 64])
                h_q = rng.choice([4, 6, 8])
                d_dim = rng.choice([32, 40, 64, 80, 128])
                eps = rng.choice([1e-6, 5e-6, 1e-5])
                scale_mult = rng.choice([0.75, 1.0, 1.25])
            else:
                b_dim = rng.choice([3, 5])
                s_dim = rng.choice([40, 56])
                h_q = rng.choice([5, 7])
                d_dim = rng.choice([48, 96])
                eps = rng.choice([2e-6, 1e-4])
                scale_mult = rng.choice([0.85, 1.15])
        scale = round(scale_mult / math.sqrt(d_dim), 4)
        min_bytes = (4 * b_dim * s_dim * h_q * d_dim + 2 * s_dim * (d_dim // 2) + 2 * d_dim) * elem_bytes
        flops = b_dim * s_dim * h_q * d_dim * 14
        code = f"""import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, head_dim={d_dim}, scale={scale}, eps={eps}):
        super().__init__()
        self.head_dim = head_dim
        self.scale = scale
        self.eps = eps
        self.q_norm = nn.Parameter(torch.ones(head_dim))
        self.k_norm = nn.Parameter(torch.ones(head_dim))

    def forward(self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        def _apply(t, w):
            tf = t.float()
            n = tf * torch.rsqrt((tf * tf).mean(dim=-1, keepdim=True) + self.eps) * w.float()
            half = self.head_dim // 2
            x1, x2 = n[..., :half], n[..., half:]
            c = cos.float().unsqueeze(0).unsqueeze(2)
            s = sin.float().unsqueeze(0).unsqueeze(2)
            r1 = x1 * c - x2 * s
            r2 = x2 * c + x1 * s
            return torch.cat([r1, r2], dim=-1) * self.scale

        return _apply(q, self.q_norm).to(q.dtype), _apply(k, self.k_norm).to(k.dtype)

def get_init_inputs():
    return [{d_dim}, {scale}, {eps}]

def get_inputs(batch={b_dim}, seq={s_dim}, heads={h_q}, head_dim={d_dim}):
    g = torch.Generator(device="cuda").manual_seed({seed})
    q = torch.randn((batch, seq, heads, head_dim), device="cuda", dtype={torch_dtype}, generator=g)
    k = torch.randn((batch, seq, heads, head_dim), device="cuda", dtype={torch_dtype}, generator=g)
    half = head_dim // 2
    cos = torch.randn((seq, half), device="cuda", dtype={torch_dtype}, generator=g)
    sin = torch.randn((seq, half), device="cuda", dtype={torch_dtype}, generator=g)
    return [q, k, cos, sin]
"""
        plan = StrategistPlan(
            problem_id=f"dag_{fam}_s{seed}",
            bottleneck_class="memory_bound_fusion",
            target_hardware=hw.arch_key,
            tile_budget=TileBudget(block_size=_next_pow2(d_dim), num_warps=4, num_stages=2),
            do_not_specialize_contract=DoNotSpecializeContract(
                dynamic_scalar_args=["B", "S", "H_q"],
                aligned_static_args=["D", "HALF_D", "stride_qh", "stride_kh"],
                require_vocab_unspecialized=False,
            ),
            uses_tl_dot=False,
            math_transform="joint_qk_rmsnorm_paired_half_rope_rotation",
            expected_bytes_moved=min_bytes,
            expected_flops=flops,
        )
        blind_spot = (
            "TorchInductor splits norm reduction, half-split slicing, and torch.cat across multiple HBM passes"
        )
        shape_params = {"B": b_dim, "S": s_dim, "H_q": h_q, "D": d_dim, "scale": scale, "eps": eps, "split": eff_split}

    elif fam == "dual_proj_swiglu_epilogue":
        if scale_profile == "bench":
            if eff_split == "train":
                m_dim = rng.choice([1024, 2048, 3072, 4096, 6144])
                k_dim = rng.choice([256, 384, 512, 768, 1024])
                n_dim = rng.choice([1024, 1536, 2048, 3072, 4096])
                softcap = round(rng.uniform(8.0, 20.0), 1)
            else:
                m_dim = rng.choice([1536, 2560, 3584, 5120])
                k_dim = rng.choice([320, 448, 640, 896])
                n_dim = rng.choice([1280, 1792, 2560, 3584])
                softcap = round(rng.uniform(22.0, 35.0), 1)
        else:
            if eff_split == "train":
                m_dim = rng.choice([64, 96, 128, 192])
                k_dim = rng.choice([64, 96, 128])
                n_dim = rng.choice([64, 128, 192, 256])
                softcap = round(rng.uniform(8.0, 20.0), 1)
            else:
                m_dim = rng.choice([80, 112, 160])
                k_dim = rng.choice([80, 112])
                n_dim = rng.choice([96, 160, 224])
                softcap = round(rng.uniform(22.0, 35.0), 1)
        min_bytes = (m_dim * k_dim + 2 * k_dim * n_dim + m_dim * n_dim) * elem_bytes
        flops = 2 * (2 * m_dim * k_dim * n_dim) + m_dim * n_dim * 8
        code = f"""import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_dim={k_dim}, out_dim={n_dim}, softcap={softcap}):
        super().__init__()
        self.softcap = softcap
        self.w_gate = nn.Parameter(torch.randn(in_dim, out_dim, dtype={torch_dtype}) * 0.04)
        self.w_up = nn.Parameter(torch.randn(in_dim, out_dim, dtype={torch_dtype}) * 0.04)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = x @ self.w_gate.to(x.dtype)
        u = x @ self.w_up.to(x.dtype)
        gf = self.softcap * torch.tanh(g.float() / self.softcap)
        return (F.silu(gf) * u.float()).to(x.dtype)

def get_init_inputs():
    return [{k_dim}, {n_dim}, {softcap}]

def get_inputs(m={m_dim}, k={k_dim}):
    g = torch.Generator(device="cuda").manual_seed({seed})
    x = torch.randn((m, k), device="cuda", dtype={torch_dtype}, generator=g)
    return [x]
"""
        plan = StrategistPlan(
            problem_id=f"dag_{fam}_s{seed}",
            bottleneck_class="grouped_gemm_epilogue",
            target_hardware=hw.arch_key,
            tile_budget=TileBudget(
                block_m=64,
                block_n=64,
                block_k=32,
                num_warps=4,
                num_stages=3,
            ),
            do_not_specialize_contract=DoNotSpecializeContract(
                dynamic_scalar_args=["M"],
                aligned_static_args=["N", "K", "stride_xm", "stride_ym"],
                require_vocab_unspecialized=False,
            ),
            uses_tl_dot=True,
            math_transform="joint_k_loop_dual_tl_dot_register_swiglu_softcap_epilogue",
            expected_bytes_moved=min_bytes,
            expected_flops=flops,
        )
        blind_spot = (
            "TorchInductor runs two separate cuBLAS GEMMs and writes/reads full [M, N] gate and up intermediates"
        )
        shape_params = {"M": m_dim, "K": k_dim, "N": n_dim, "softcap": softcap, "split": eff_split}

    elif fam == "swizzled_gemm_residual_epilogue":
        epilogue_id = seed % 3
        fam_cycle = seed // len(DAG_FAMILIES)
        shape_mode = (seed + fam_cycle + (fam_cycle // 4)) % 4
        epilogue_names = ("new_gelu_res", "mish_clamp_res", "clamp_leaky_relu_res")
        shape_mode_names = ("2d_standard", "3d_batched", "large_k_splitk", "2d_linear_t")
        epilogue_name = epilogue_names[epilogue_id]
        shape_mode_name = shape_mode_names[shape_mode]
        use_nn_linear = (eff_split == "train") and (shape_mode == 3) and (((seed // 4) + (seed // 40)) % 2 == 0)

        if scale_profile == "bench":
            if shape_mode == 1:  # 3D batched (B, M, K) @ (B, K, N)
                if eff_split == "train":
                    b_dim = rng.choice([8, 16, 24, 32])
                    m_dim = rng.choice([128, 256, 384, 512])
                    k_dim = rng.choice([256, 384, 512, 768])
                    n_dim = rng.choice([256, 512, 768, 1024])
                else:
                    b_dim = rng.choice([12, 20, 28])
                    m_dim = rng.choice([192, 320, 448])
                    k_dim = rng.choice([320, 448, 640])
                    n_dim = rng.choice([384, 640, 896])
            elif shape_mode == 2:  # large-K Split-K
                b_dim = 1
                if eff_split == "train":
                    m_dim = rng.choice([256, 384, 512])
                    k_dim = rng.choice([2048, 3072, 4096])
                    n_dim = rng.choice([512, 1024, 1536, 2048])
                else:
                    m_dim = rng.choice([288, 320, 448])
                    k_dim = rng.choice([2304, 2560, 3584])
                    n_dim = rng.choice([640, 896, 1280, 1792])
            else:  # 2D standard / 2D linear_t
                b_dim = 1
                if eff_split == "train":
                    m_dim = rng.choice([512, 1024, 2048, 3072, 4096])
                    k_dim = rng.choice([512, 768, 1024, 1536])
                    n_dim = rng.choice([512, 1024, 1536, 2048, 3072])
                else:
                    m_dim = rng.choice([768, 1536, 2560, 3584])
                    k_dim = rng.choice([640, 896, 1280, 1792])
                    n_dim = rng.choice([768, 1280, 1792, 2560])
        else:
            if shape_mode == 1:
                if eff_split == "train":
                    b_dim = rng.choice([2, 4, 6])
                    m_dim = rng.choice([32, 48, 64])
                    k_dim = rng.choice([32, 64, 96])
                    n_dim = rng.choice([32, 64, 96])
                else:
                    b_dim = rng.choice([3, 5])
                    m_dim = rng.choice([40, 56])
                    k_dim = rng.choice([48, 80])
                    n_dim = rng.choice([48, 80])
            elif shape_mode == 2:
                b_dim = 1
                if eff_split == "train":
                    m_dim = rng.choice([32, 48, 64])
                    k_dim = rng.choice([256, 384, 512])
                    n_dim = rng.choice([64, 96, 128])
                else:
                    m_dim = rng.choice([40, 56])
                    k_dim = rng.choice([320, 448])
                    n_dim = rng.choice([80, 112])
            else:
                b_dim = 1
                if eff_split == "train":
                    m_dim = rng.choice([64, 96, 128])
                    k_dim = rng.choice([64, 96, 128])
                    n_dim = rng.choice([64, 128, 192])
                else:
                    m_dim = rng.choice([80, 112, 160])
                    k_dim = rng.choice([80, 112])
                    n_dim = rng.choice([96, 160, 224])

        if eff_split == "train":
            beta = round(rng.uniform(0.25, 0.85), 2)
            clamp_val = round(rng.uniform(4.0, 10.0), 1)
            neg_slope = round(rng.uniform(0.05, 0.20), 2)
        else:
            beta = round(rng.uniform(0.95, 1.45), 2)
            clamp_val = round(rng.uniform(11.0, 18.0), 1)
            neg_slope = round(rng.uniform(0.22, 0.35), 2)

        w_scale = round(1.0 / math.sqrt(k_dim), 4)
        if use_nn_linear:
            if epilogue_id == 0:
                epilogue_block = (
                    '        out = self.alpha.float() * F.gelu(acc, approximate="tanh") + self.beta * res.float()'
                )
            elif epilogue_id == 1:
                epilogue_block = (
                    "        z = torch.clamp(acc, -self.clamp_val, self.clamp_val)\n"
                    "        out = self.alpha.float() * F.mish(z) + self.beta * res.float()"
                )
            else:
                epilogue_block = (
                    "        act = self.alpha.float() * F.leaky_relu(acc, negative_slope=self.neg_slope)\n"
                    "        out = torch.clamp(act, -self.clamp_val, self.clamp_val) + self.beta * res.float()"
                )
        elif epilogue_id == 0:
            epilogue_block = (
                "        z = acc + self.bias.float()\n"
                '        out = self.alpha.float() * F.gelu(z, approximate="tanh") + self.beta * res.float()'
            )
        elif epilogue_id == 1:
            epilogue_block = (
                "        z = torch.clamp(acc + self.bias.float(), -self.clamp_val, self.clamp_val)\n"
                "        out = self.alpha.float() * F.mish(z) + self.beta * res.float()"
            )
        else:
            epilogue_block = (
                "        z = acc + self.bias.float()\n"
                "        act = self.alpha.float() * F.leaky_relu(z, negative_slope=self.neg_slope)\n"
                "        out = torch.clamp(act, -self.clamp_val, self.clamp_val) + self.beta * res.float()"
            )

        if shape_mode == 1:
            min_bytes = (b_dim * (m_dim * k_dim + k_dim * n_dim + 2 * m_dim * n_dim) + 2 * n_dim) * elem_bytes
            flops = b_dim * (2 * m_dim * k_dim * n_dim + 10 * m_dim * n_dim)
            code = f"""import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, out_dim={n_dim}, beta={beta}, clamp_val={clamp_val}, neg_slope={neg_slope}):
        super().__init__()
        self.beta = beta
        self.clamp_val = clamp_val
        self.neg_slope = neg_slope
        self.alpha = nn.Parameter(torch.ones(out_dim) + 0.1 * torch.randn(out_dim))
        self.bias = nn.Parameter(torch.randn(out_dim) * 0.1)

    def forward(self, a: torch.Tensor, b: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        acc = torch.bmm(a, b).float()
{epilogue_block}
        return out.to(a.dtype)

def get_init_inputs():
    return [{n_dim}, {beta}, {clamp_val}, {neg_slope}]

def get_inputs(batch={b_dim}, m={m_dim}, k={k_dim}, n={n_dim}):
    g = torch.Generator(device="cuda").manual_seed({seed})
    a = torch.randn((batch, m, k), device="cuda", dtype={torch_dtype}, generator=g) * {w_scale}
    b = torch.randn((batch, k, n), device="cuda", dtype={torch_dtype}, generator=g)
    res = torch.randn((batch, m, n), device="cuda", dtype={torch_dtype}, generator=g)
    return [a, b, res]
"""
        else:
            min_bytes = (m_dim * k_dim + k_dim * n_dim + 2 * m_dim * n_dim + 2 * n_dim) * elem_bytes
            flops = 2 * m_dim * k_dim * n_dim + 10 * m_dim * n_dim
            if use_nn_linear:
                linear_ctor = (
                    "nn.Linear(in_dim, out_dim, bias=True)"
                    if eff_dtype == "float32"
                    else f"nn.Linear(in_dim, out_dim, bias=True, dtype={torch_dtype})"
                )
                code = f"""import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_dim={k_dim}, out_dim={n_dim}, beta={beta}, clamp_val={clamp_val}, neg_slope={neg_slope}):
        super().__init__()
        self.beta = beta
        self.clamp_val = clamp_val
        self.neg_slope = neg_slope
        self.linear = {linear_ctor}
        self.alpha = nn.Parameter(torch.ones(out_dim) + 0.1 * torch.randn(out_dim))

    def forward(self, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        acc = self.linear(x).float()
{epilogue_block}
        return out.to(x.dtype)

def get_init_inputs():
    return [{k_dim}, {n_dim}, {beta}, {clamp_val}, {neg_slope}]

def get_inputs(m={m_dim}, k={k_dim}, n={n_dim}):
    g = torch.Generator(device="cuda").manual_seed({seed})
    x = torch.randn((m, k), device="cuda", dtype={torch_dtype}, generator=g)
    res = torch.randn((m, n), device="cuda", dtype={torch_dtype}, generator=g)
    return [x, res]
"""
            else:
                if shape_mode == 3:
                    w_init = f"nn.Parameter(torch.randn(out_dim, in_dim, dtype={torch_dtype}) * {w_scale})"
                    mm_expr = "(x @ self.weight.t().to(x.dtype)).float()"
                else:
                    w_init = f"nn.Parameter(torch.randn(in_dim, out_dim, dtype={torch_dtype}) * {w_scale})"
                    mm_expr = "(x @ self.weight.to(x.dtype)).float()"
                code = f"""import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_dim={k_dim}, out_dim={n_dim}, beta={beta}, clamp_val={clamp_val}, neg_slope={neg_slope}):
        super().__init__()
        self.beta = beta
        self.clamp_val = clamp_val
        self.neg_slope = neg_slope
        self.weight = {w_init}
        self.alpha = nn.Parameter(torch.ones(out_dim) + 0.1 * torch.randn(out_dim))
        self.bias = nn.Parameter(torch.randn(out_dim) * 0.1)

    def forward(self, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        acc = {mm_expr}
{epilogue_block}
        return out.to(x.dtype)

def get_init_inputs():
    return [{k_dim}, {n_dim}, {beta}, {clamp_val}, {neg_slope}]

def get_inputs(m={m_dim}, k={k_dim}, n={n_dim}):
    g = torch.Generator(device="cuda").manual_seed({seed})
    x = torch.randn((m, k), device="cuda", dtype={torch_dtype}, generator=g)
    res = torch.randn((m, n), device="cuda", dtype={torch_dtype}, generator=g)
    return [x, res]
"""
        plan = StrategistPlan(
            problem_id=f"dag_{fam}_s{seed}",
            bottleneck_class="grouped_gemm_epilogue",
            target_hardware=hw.arch_key,
            layout_family=(
                LayoutFamily.SPLIT_K_REDUCTION.value if shape_mode == 2 else LayoutFamily.L2_SWIZZLE_GROUPED.value
            ),
            tile_budget=TileBudget(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3),
            do_not_specialize_contract=DoNotSpecializeContract(
                dynamic_scalar_args=["B", "M"] if b_dim > 1 else ["M"],
                aligned_static_args=["N", "K", "stride_am", "stride_cm"],
                require_vocab_unspecialized=False,
            ),
            uses_tl_dot=True,
            math_transform=f"l2_swizzled_gemm_{shape_mode_name}_{epilogue_name}_in_reg_epilogue",
            expected_bytes_moved=min_bytes,
            expected_flops=flops,
        )
        blind_spot = (
            "TorchInductor calls cuBLAS for GEMM and writes the full accumulator to HBM before a separate "
            "bias/activation/residual epilogue kernel"
        )
        shape_params = {
            "B": b_dim,
            "M": m_dim,
            "K": k_dim,
            "N": n_dim,
            "shape_mode": shape_mode_name,
            "use_nn_linear": use_nn_linear,
            "epilogue": epilogue_name,
            "beta": beta,
            "clamp_val": clamp_val,
            "neg_slope": neg_slope,
            "split": eff_split,
        }

    elif fam == "fused_spatial_groupnorm_silu_res":
        if scale_profile == "bench":
            if eff_split == "train":
                n_dim = rng.choice([8, 12, 16, 24])
                c_dim = rng.choice([64, 96, 128, 192, 256])
                g_dim = rng.choice([g for g in (8, 16, 32) if c_dim % g == 0])
                h_dim = rng.choice([17, 23, 29, 35, 41])
                w_dim = rng.choice([19, 25, 31, 37, 43])
                g_scale = round(rng.uniform(0.15, 0.45), 2)
                r_scale = round(rng.uniform(0.40, 0.90), 2)
                eps = rng.choice([1e-5, 5e-6, 1e-6])
            else:
                n_dim = rng.choice([10, 14, 20])
                c_dim = rng.choice([80, 112, 160, 224])
                g_dim = rng.choice([g for g in (8, 16) if c_dim % g == 0])
                h_dim = rng.choice([21, 27, 33, 39])
                w_dim = rng.choice([21, 27, 33, 39, 47])
                g_scale = round(rng.uniform(0.55, 0.85), 2)
                r_scale = round(rng.uniform(1.05, 1.45), 2)
                eps = rng.choice([2e-5, 2e-6])
        else:
            if eff_split == "train":
                n_dim = rng.choice([2, 4, 6])
                c_dim = rng.choice([16, 24, 32])
                g_dim = rng.choice([g for g in (4, 8) if c_dim % g == 0])
                h_dim = rng.choice([7, 9, 11])
                w_dim = rng.choice([9, 11, 13])
                g_scale = round(rng.uniform(0.15, 0.45), 2)
                r_scale = round(rng.uniform(0.40, 0.90), 2)
                eps = rng.choice([1e-5, 5e-6, 1e-6])
            else:
                n_dim = rng.choice([3, 5])
                c_dim = rng.choice([20, 28, 36])
                g_dim = 4
                h_dim = rng.choice([13, 15])
                w_dim = rng.choice([15, 17])
                g_scale = round(rng.uniform(0.55, 0.85), 2)
                r_scale = round(rng.uniform(1.05, 1.45), 2)
                eps = rng.choice([2e-5, 2e-6])
        min_bytes = (3 * n_dim * c_dim * h_dim * w_dim + 2 * c_dim) * elem_bytes
        flops = n_dim * c_dim * h_dim * w_dim * 16
        code = f"""import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, channels={c_dim}, groups={g_dim}, g_scale={g_scale}, r_scale={r_scale}, eps={eps}):
        super().__init__()
        self.channels = channels
        self.groups = groups
        self.g_scale = g_scale
        self.r_scale = r_scale
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels) + 0.1 * torch.randn(channels))
        self.beta = nn.Parameter(torch.randn(channels) * 0.1)

    def forward(self, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        G = self.groups
        xf = x.float().reshape(N, G, C // G, H, W)
        mean = xf.mean(dim=(2, 3, 4), keepdim=True)
        var = ((xf - mean) ** 2).mean(dim=(2, 3, 4), keepdim=True)
        x_norm = (xf - mean) * torch.rsqrt(var + self.eps)
        y = x_norm.reshape(N, C, H, W) * self.gamma.float().view(1, C, 1, 1) + self.beta.float().view(1, C, 1, 1)
        gated = F.silu(y) * (1.0 + self.g_scale * y)
        return (gated + self.r_scale * res.float()).to(x.dtype)

def get_init_inputs():
    return [{c_dim}, {g_dim}, {g_scale}, {r_scale}, {eps}]

def get_inputs(n={n_dim}, c={c_dim}, h={h_dim}, w={w_dim}):
    g = torch.Generator(device="cuda").manual_seed({seed})
    x = torch.randn((n, c, h, w), device="cuda", dtype={torch_dtype}, generator=g)
    res = torch.randn((n, c, h, w), device="cuda", dtype={torch_dtype}, generator=g)
    return [x, res]
"""
        plan = StrategistPlan(
            problem_id=f"dag_{fam}_s{seed}",
            bottleneck_class="reduction_monoid",
            target_hardware=hw.arch_key,
            layout_family=LayoutFamily.PERSISTENT_ROWSWEEP.value,
            tile_budget=TileBudget(block_size=1024, num_warps=8, num_stages=2),
            do_not_specialize_contract=DoNotSpecializeContract(
                dynamic_scalar_args=["N_batch"],
                aligned_static_args=["C", "G", "stride_xn", "stride_xc"],
                require_vocab_unspecialized=False,
            ),
            uses_tl_dot=False,
            math_transform="single_pass_welford_spatial_groupnorm_affine_gated_silu_residual",
            expected_bytes_moved=min_bytes,
            expected_flops=flops,
        )
        blind_spot = (
            "TorchInductor splits GroupNorm mean/var reduction from channel affine + gated Swish residual across "
            "multiple HBM passes on odd non-pow2 spatial extents"
        )
        shape_params = {
            "N": n_dim,
            "C": c_dim,
            "H": h_dim,
            "W": w_dim,
            "G": g_dim,
            "g_scale": g_scale,
            "r_scale": r_scale,
            "eps": eps,
            "split": eff_split,
        }

    elif fam == "online_temperature_softmax_ce_label_smooth":
        if scale_profile == "bench":
            if eff_split == "train":
                b_dim = rng.choice([512, 1024, 1536, 2048, 3072])
                v_dim = rng.choice([2048, 3072, 4096, 6144, 8192])
                temp = round(rng.uniform(0.65, 1.30), 2)
                eps = round(rng.uniform(0.05, 0.15), 2)
            else:
                b_dim = rng.choice([640, 896, 1280, 1792, 2560])
                v_dim = rng.choice([2560, 3584, 5120, 7168])
                temp = round(rng.uniform(1.35, 2.00), 2)
                eps = round(rng.uniform(0.16, 0.25), 2)
        else:
            if eff_split == "train":
                b_dim = rng.choice([32, 48, 64, 96])
                v_dim = rng.choice([256, 384, 512, 768])
                temp = round(rng.uniform(0.65, 1.30), 2)
                eps = round(rng.uniform(0.05, 0.15), 2)
            else:
                b_dim = rng.choice([40, 56, 80])
                v_dim = rng.choice([320, 448, 640])
                temp = round(rng.uniform(1.35, 2.00), 2)
                eps = round(rng.uniform(0.16, 0.25), 2)
        min_bytes = b_dim * v_dim * elem_bytes + v_dim * elem_bytes + b_dim * 8 + b_dim * 2 * 4
        flops = b_dim * v_dim * 12
        code = f"""import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, vocab={v_dim}, temperature={temp}, label_smoothing={eps}):
        super().__init__()
        self.vocab = vocab
        self.temperature = temperature
        self.label_smoothing = label_smoothing
        self.class_bias = nn.Parameter(torch.randn(vocab) * 0.1)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        scaled = (logits.float() + self.class_bias.float()) / self.temperature
        log_p = F.log_softmax(scaled, dim=-1)
        row_idx = torch.arange(logits.shape[0], device=logits.device)
        nll = -log_p[row_idx, targets]
        smooth_loss = -log_p.mean(dim=-1)
        loss_per_row = (1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth_loss
        max_prob = torch.exp(log_p.max(dim=-1).values)
        return torch.stack([loss_per_row, max_prob], dim=-1)

def get_init_inputs():
    return [{v_dim}, {temp}, {eps}]

def get_inputs(batch={b_dim}, vocab={v_dim}):
    g = torch.Generator(device="cuda").manual_seed({seed})
    logits = torch.randn((batch, vocab), device="cuda", dtype={torch_dtype}, generator=g) * 2.0
    targets = torch.randint(0, vocab, (batch,), device="cuda", dtype=torch.int64, generator=g)
    return [logits, targets]
"""
        plan = StrategistPlan(
            problem_id=f"dag_{fam}_s{seed}",
            bottleneck_class="reduction_monoid",
            target_hardware=hw.arch_key,
            layout_family=LayoutFamily.PERSISTENT_ROWSWEEP.value,
            tile_budget=TileBudget(block_size=1024, num_warps=8, num_stages=2),
            do_not_specialize_contract=DoNotSpecializeContract(
                dynamic_scalar_args=["B", "V"],
                aligned_static_args=["BLOCK_V", "stride_lb"],
                require_vocab_unspecialized=True,
            ),
            uses_tl_dot=False,
            math_transform="single_pass_online_lse_sum_max_label_smoothed_ce",
            expected_bytes_moved=min_bytes,
            expected_flops=flops,
        )
        blind_spot = (
            "TorchInductor materializes full [B, V] float32 log_softmax tensors in HBM across bias/scale, "
            "log_softmax, target gather, mean, and max passes"
        )
        shape_params = {
            "B": b_dim,
            "V": v_dim,
            "temperature": temp,
            "label_smoothing": eps,
            "split": eff_split,
        }

    else:  # multi_branch_transcendental_fuse
        if scale_profile == "bench":
            if eff_split == "train":
                m_dim = rng.choice([2048, 3072, 4096, 6144, 8192])
                d_dim = rng.choice([1024, 1536, 2048, 3072, 4096])
                clamp_val = round(rng.uniform(4.0, 9.0), 1)
                ht_min = round(rng.uniform(-2.5, -1.0), 2)
                ht_max = round(rng.uniform(1.0, 2.5), 2)
                damp = round(rng.uniform(0.15, 0.50), 2)
            else:
                m_dim = rng.choice([2560, 3584, 5120, 7168])
                d_dim = rng.choice([1280, 1792, 2560, 3584])
                clamp_val = round(rng.uniform(10.0, 16.0), 1)
                ht_min = round(rng.uniform(-3.5, -2.6), 2)
                ht_max = round(rng.uniform(2.6, 3.8), 2)
                damp = round(rng.uniform(0.55, 0.95), 2)
        else:
            if eff_split == "train":
                m_dim = rng.choice([64, 96, 128, 192])
                d_dim = rng.choice([128, 192, 256, 384])
                clamp_val = round(rng.uniform(4.0, 9.0), 1)
                ht_min = round(rng.uniform(-2.5, -1.0), 2)
                ht_max = round(rng.uniform(1.0, 2.5), 2)
                damp = round(rng.uniform(0.15, 0.50), 2)
            else:
                m_dim = rng.choice([80, 112, 160])
                d_dim = rng.choice([160, 224, 320])
                clamp_val = round(rng.uniform(10.0, 16.0), 1)
                ht_min = round(rng.uniform(-3.5, -2.6), 2)
                ht_max = round(rng.uniform(2.6, 3.8), 2)
                damp = round(rng.uniform(0.55, 0.95), 2)
        min_bytes = (4 * m_dim * d_dim + 3 * d_dim) * elem_bytes
        flops = m_dim * d_dim * 24
        code = f"""import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, dim={d_dim}, clamp_val={clamp_val}, ht_min={ht_min}, ht_max={ht_max}, damp={damp}):
        super().__init__()
        self.dim = dim
        self.clamp_val = clamp_val
        self.ht_min = ht_min
        self.ht_max = ht_max
        self.damp = damp
        self.scale_a = nn.Parameter(torch.ones(dim) + 0.1 * torch.randn(dim))
        self.bias_b = nn.Parameter(torch.randn(dim) * 0.1)
        self.scale_c = nn.Parameter(torch.ones(dim) + 0.1 * torch.randn(dim))

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor, x_c: torch.Tensor) -> torch.Tensor:
        a_in = x_a.float() * self.scale_a.float()
        a_branch = F.gelu(a_in, approximate="tanh")
        b_in = torch.clamp(x_b.float() + self.bias_b.float(), -self.clamp_val, self.clamp_val)
        b_branch = F.mish(b_in)
        c_in = x_c.float() * self.scale_c.float()
        c_branch = F.hardtanh(c_in, min_val=self.ht_min, max_val=self.ht_max) * torch.sigmoid(c_in)
        out = (a_branch * b_branch + c_branch) / (1.0 + c_branch.abs() * self.damp)
        return out.to(x_a.dtype)

def get_init_inputs():
    return [{d_dim}, {clamp_val}, {ht_min}, {ht_max}, {damp}]

def get_inputs(rows={m_dim}, dim={d_dim}):
    g = torch.Generator(device="cuda").manual_seed({seed})
    x_a = torch.randn((rows, dim), device="cuda", dtype={torch_dtype}, generator=g)
    x_b = torch.randn((rows, dim), device="cuda", dtype={torch_dtype}, generator=g)
    x_c = torch.randn((rows, dim), device="cuda", dtype={torch_dtype}, generator=g)
    return [x_a, x_b, x_c]
"""
        plan = StrategistPlan(
            problem_id=f"dag_{fam}_s{seed}",
            bottleneck_class="memory_bound_fusion",
            target_hardware=hw.arch_key,
            layout_family=LayoutFamily.BLOCK_2D_TILED.value,
            tile_budget=TileBudget(block_size=1024, num_warps=8, num_stages=2),
            do_not_specialize_contract=DoNotSpecializeContract(
                dynamic_scalar_args=["M"],
                aligned_static_args=["D", "stride_am", "stride_bm", "stride_cm"],
                require_vocab_unspecialized=False,
            ),
            uses_tl_dot=False,
            math_transform="single_pass_vectorized_3branch_newgelu_mish_hardtanh_sigmoid_channel_fuse",
            expected_bytes_moved=min_bytes,
            expected_flops=flops,
        )
        blind_spot = (
            "TorchInductor spills intermediate 3-branch transcendental outputs or loses vec4 loads across "
            "broadcast channel affine parameters"
        )
        shape_params = {
            "M": m_dim,
            "D": d_dim,
            "clamp_val": clamp_val,
            "ht_min": ht_min,
            "ht_max": ht_max,
            "damp": damp,
            "split": eff_split,
        }

    return OpDAGProblem(
        problem_id=f"dag_{fam}_s{seed}",
        seed=seed,
        family=fam,
        target_arch=hw.arch_key,
        dtype=eff_dtype,
        reference_code=code,
        shape_params=shape_params,
        min_bytes_moved=min_bytes,
        flops=flops,
        bottleneck_class=plan.bottleneck_class,
        recommended_plan=plan,
        inductor_blind_spot=blind_spot,
    )


generate_op_dag_problem = build_op_dag


@dataclass
class RewardBreakdown:
    """Detailed decomposition of the shaped roofline reward and Fast@1.x gates."""

    reward: float
    ast_passed: bool
    correctness_passed: bool
    fast_1_0: bool
    fast_1_2: bool
    fast_1_5: bool
    speedup_vs_compile: float
    speedup_vs_eager: float
    achieved_bw_gbps: float
    achieved_tflops: float
    achieved_roofline_frac: float
    l2_amplification_ratio: float
    spill_penalty: float
    vectorization_bonus: float
    wgmma_bonus: float
    privileged_feedback: str
    zero_spill_bonus: float = 0.0
    hw_tiebreaker_bonus: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_roofline_reward(
    *,
    ast_passed: bool,
    correctness_passed: bool,
    crashed_or_timed_out: bool = False,
    has_nan_or_inf: bool = False,
    candidate_ms: float | None,
    compile_ms: float | None,
    eager_ms: float | None,
    min_bytes_moved: int,
    flops: int,
    target_arch: TargetHardware = "SM89",
    n_spills: int = 0,
    local_mem_ops: int = 0,
    vec4_load_ratio: float = 0.0,
    has_v4_ld: bool | None = None,
    uses_dot: bool = False,
    has_wgmma: bool = False,
    has_mma_sync: bool = False,
    privileged_feedback: str = "",
    apply_ptx_shaping: bool = False,
) -> RewardBreakdown:
    """Compute piecewise roofline reward combining non-positive failure gates, (s_eager, s_compile), and exact B_hw."""
    hw = resolve_hardware_spec(target_arch)

    def _fail(score: float) -> RewardBreakdown:
        return RewardBreakdown(
            reward=round(score, 4),
            ast_passed=ast_passed,
            correctness_passed=False,
            fast_1_0=False,
            fast_1_2=False,
            fast_1_5=False,
            speedup_vs_compile=0.0,
            speedup_vs_eager=0.0,
            achieved_bw_gbps=0.0,
            achieved_tflops=0.0,
            achieved_roofline_frac=0.0,
            l2_amplification_ratio=0.0,
            spill_penalty=0.0,
            vectorization_bonus=0.0,
            wgmma_bonus=0.0,
            privileged_feedback=privileged_feedback,
            zero_spill_bonus=0.0,
            hw_tiebreaker_bonus=0.0,
        )

    # Incorrect kernels NEVER receive a positive reward.
    if not ast_passed:
        return _fail(-1.0)
    if crashed_or_timed_out or candidate_ms is None or candidate_ms <= 0:
        return _fail(-0.5)
    if not correctness_passed:
        return _fail(-0.35 if has_nan_or_inf else -0.25)

    ref_compile = compile_ms if (compile_ms and compile_ms > 0) else candidate_ms
    ref_eager = eager_ms if (eager_ms and eager_ms > 0) else ref_compile
    speedup_compile = ref_compile / candidate_ms
    speedup_eager = ref_eager / candidate_ms

    sec = candidate_ms * 1e-3
    bw_gbps = (min_bytes_moved / sec) / 1e9 if min_bytes_moved > 0 else 0.0
    tflops = (flops / sec) / 1e12 if flops > 0 else 0.0
    bw_frac = min(bw_gbps / hw.hbm_bw_gbps, 1.0)
    l2_amp = bw_gbps / hw.hbm_bw_gbps
    comp_frac = min(tflops / hw.fp16_bf16_tc_tflops, 1.0)

    ai = flops / max(min_bytes_moved, 1)
    is_compute_bound = uses_dot and ai >= hw.ridge_arithmetic_intensity
    roofline_frac = comp_frac if is_compute_bound else bw_frac

    fast_1_0 = speedup_compile >= 1.0
    fast_1_2 = speedup_compile >= 1.2
    fast_1_5 = speedup_compile >= 1.5

    # Piecewise roofline score combining s_eager = t_eager / t_y and s_compile = t_compile / t_y.
    # Strictly positive for all passing kernels and strictly monotonic across performance regimes.
    s_e = max(speedup_eager, 1e-3)
    s_c = max(speedup_compile, 1e-3)
    if s_c < 1.0:
        score = 0.25 + 0.25 * s_e + 0.15 * s_c if s_e < 1.0 else 0.65 + 0.15 * math.tanh(math.log2(s_e)) + 0.35 * s_c
    else:
        score = 1.15 + 0.15 * math.tanh(math.log2(s_e)) + 0.55 * math.tanh(math.log2(s_c))
        score += 0.15  # fast_1_0 milestone
        if fast_1_2:
            score += 0.25
        if fast_1_5:
            score += 0.35

    score += 0.30 * roofline_frac

    # Exact hardware tie-breaker: B_hw = 0.10 * 1[n_spills == 0] + 0.05 * 1[has_v4_ld].
    effective_has_v4_ld = bool(has_v4_ld) if has_v4_ld is not None else bool(vec4_load_ratio > 0.0)
    zero_spill_bonus = 0.10 if n_spills == 0 else 0.0
    vec_bonus = 0.05 if effective_has_v4_ld else 0.0
    b_hw = zero_spill_bonus + vec_bonus

    # Telemetry fields preserved for EpisodeGrade shaping / diagnostics.
    spill_pen = 0.0 if (n_spills == 0 and local_mem_ops == 0) else min(0.45, 0.15 * n_spills + 0.02 * local_mem_ops)
    wgmma_b = 0.0
    if uses_dot and hw.supports_wgmma:
        if has_wgmma:
            wgmma_b = 0.08
        elif has_mma_sync:
            wgmma_b = -0.15

    score = score + b_hw
    if apply_ptx_shaping:
        # Optional PTX-grounded shaping: penalize register spills/local-mem ops and reward/penalize wgmma vs mma.sync,
        # while preserving the invariant that passing kernels always receive a strictly positive reward.
        score = max(1e-4, score - spill_pen + wgmma_b)
    return RewardBreakdown(
        reward=round(score, 4),
        ast_passed=True,
        correctness_passed=True,
        fast_1_0=fast_1_0,
        fast_1_2=fast_1_2,
        fast_1_5=fast_1_5,
        speedup_vs_compile=round(speedup_compile, 4),
        speedup_vs_eager=round(speedup_eager, 4),
        achieved_bw_gbps=round(bw_gbps, 2),
        achieved_tflops=round(tflops, 3),
        achieved_roofline_frac=round(roofline_frac, 4),
        l2_amplification_ratio=round(l2_amp, 4),
        spill_penalty=round(spill_pen, 4),
        vectorization_bonus=round(vec_bonus, 4),
        wgmma_bonus=round(wgmma_b, 4),
        privileged_feedback=privileged_feedback,
        zero_spill_bonus=round(zero_spill_bonus, 4),
        hw_tiebreaker_bonus=round(b_hw, 4),
    )


def normalize_episode_objective(breakdown: RewardBreakdown) -> float:
    """Map a RewardBreakdown monotonically into [0.0, 1.0] for Halo EpisodeGrade."""
    if not (breakdown.ast_passed and breakdown.correctness_passed):
        return 0.0
    speed_term = 0.5 * (1.0 + math.tanh(math.log2(max(breakdown.speedup_vs_compile, 1e-3))))
    objective = (
        0.30
        + 0.25 * speed_term
        + (0.15 if breakdown.fast_1_0 else 0.0)
        + (0.10 if breakdown.fast_1_2 else 0.0)
        + (0.10 if breakdown.fast_1_5 else 0.0)
        + 0.10 * min(max(breakdown.achieved_roofline_frac, 0.0), 1.0)
    )
    return round(min(1.0, max(0.0, objective)), 4)


@dataclass
class StrategistPortfolio:
    """Portfolio of K structurally orthogonal StrategistPlan candidates for Prescriber-Coder exploration."""

    problem_id: str
    target_hardware: TargetHardware
    plans: list[StrategistPlan]
    schema_version: str = "kernelforge.portfolio.v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "problem_id": self.problem_id,
            "target_hardware": self.target_hardware,
            "plans": [plan.to_dict() for plan in self.plans],
        }

    def to_json(self, indent: int | None = 2) -> str:
        if indent is None:
            return json.dumps(self.to_dict(), separators=(",", ":"))
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StrategistPortfolio:
        plans = [p if isinstance(p, StrategistPlan) else StrategistPlan.from_dict(p) for p in data["plans"]]
        return cls(
            schema_version=str(data.get("schema_version", "kernelforge.portfolio.v1")),
            problem_id=str(data["problem_id"]),
            target_hardware=resolve_hardware_spec(data["target_hardware"]).arch_key,
            plans=plans,
        )

    @classmethod
    def from_json(cls, raw_json: str) -> StrategistPortfolio:
        def _reject_non_finite(val: str) -> Any:
            raise ValueError(f"Non-finite constant {val!r} in StrategistPortfolio JSON")

        return cls.from_dict(json.loads(raw_json, parse_constant=_reject_non_finite))


@dataclass
class PortfolioValidationResult:
    """Validation verdict for a K-plan StrategistPortfolio including distinct-family orthogonality."""

    valid: bool
    errors: list[str]
    warnings: list[str]
    distinct_layout_count: int
    total_plans: int
    diversity_ratio: float
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_strategist_portfolio(
    portfolio: StrategistPortfolio | dict[str, Any] | str,
    *,
    expected_k: int = 3,
) -> PortfolioValidationResult:
    """Validate K orthogonal StrategistPlan entries and distinct LayoutFamily assignment in < 1.7 ms."""
    t0 = time.perf_counter_ns()
    if isinstance(portfolio, str):
        try:
            portfolio = StrategistPortfolio.from_json(portfolio)
        except Exception as exc:
            elapsed = (time.perf_counter_ns() - t0) / 1e6
            return PortfolioValidationResult(False, [f"Invalid JSON: {exc}"], [], 0, 0, 0.0, round(elapsed, 4))
    elif isinstance(portfolio, dict):
        try:
            portfolio = StrategistPortfolio.from_dict(portfolio)
        except Exception as exc:
            elapsed = (time.perf_counter_ns() - t0) / 1e6
            return PortfolioValidationResult(
                False, [f"Invalid schema fields: {exc}"], [], 0, 0, 0.0, round(elapsed, 4)
            )

    errors: list[str] = []
    warnings: list[str] = []
    if portfolio.schema_version != "kernelforge.portfolio.v1":
        errors.append(f"Unsupported portfolio schema_version {portfolio.schema_version!r}")
    if len(portfolio.plans) != expected_k:
        errors.append(f"Expected portfolio of K={expected_k} plans, got {len(portfolio.plans)}")

    seen_families: set[str] = set()
    for idx, plan in enumerate(portfolio.plans):
        res = validate_strategist_plan(plan)
        if not res.valid:
            errors.extend(f"plan[{idx}]: {err}" for err in res.errors)
        warnings.extend(f"plan[{idx}]: {warn}" for warn in res.warnings)
        try:
            fam = normalize_layout_family(plan.layout_family)
            if fam in seen_families:
                errors.append(f"Duplicate layout_family {fam!r} in portfolio; K plans must be structurally orthogonal")
            seen_families.add(fam)
        except ValueError:
            pass
        if plan.target_hardware != portfolio.target_hardware:
            errors.append(
                f"plan[{idx}].target_hardware={plan.target_hardware!r} differs from portfolio {portfolio.target_hardware!r}"
            )

    total = max(1, len(portfolio.plans))
    diversity = len(seen_families) / total if portfolio.plans else 0.0
    elapsed = (time.perf_counter_ns() - t0) / 1e6
    return PortfolioValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        distinct_layout_count=len(seen_families),
        total_plans=len(portfolio.plans),
        diversity_ratio=round(diversity, 4),
        elapsed_ms=round(elapsed, 4),
    )


NULL_PLAN_ID = "NULL_PLAN"
PrescriberPlan = StrategistPlan
PrescriberPortfolio = StrategistPortfolio

_BOTTLENECK_CLASSES: tuple[str, ...] = (
    "memory_bound_fusion",
    "reduction_monoid",
    "l2_tile_reuse",
    "grouped_gemm_epilogue",
)


def _reject_non_finite_json(val: str) -> Any:
    raise ValueError(f"Non-finite constant {val!r} in Strategist JSON")


def _coerce_layout_family_token(raw: Any) -> str:
    norm = str(raw or LayoutFamily.PERSISTENT_ROWSWEEP.value).strip().lower().replace("-", "_").replace(" ", "_")
    if norm in LAYOUT_FAMILIES:
        return norm
    for fam in LAYOUT_FAMILIES:
        if fam in norm or norm in fam:
            return fam
    return str(raw or LayoutFamily.PERSISTENT_ROWSWEEP.value).strip().lower()


def _coerce_bottleneck_token(raw: Any) -> str:
    norm = str(raw or "memory_bound_fusion").strip().lower().replace("-", "_").replace(" ", "_")
    if norm in _BOTTLENECK_CLASSES:
        return norm
    return "memory_bound_fusion"


def _coerce_int_opt(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _is_generic_plan_fallback(raw: dict[str, Any]) -> bool:
    """Return True if a raw plan dict lacks core structural fields and requires generic template repair."""
    has_tile_budget = isinstance(raw.get("tile_budget"), dict) and len(raw.get("tile_budget") or {}) > 0
    has_layout = isinstance(raw.get("layout_family"), str) and bool(raw["layout_family"].strip())
    has_semantic = any(
        isinstance(raw.get(k), str) and bool(raw[k].strip())
        for k in ("bottleneck_class", "fusion_boundary", "epilogue_strategy", "math_transform")
    )
    return not (has_tile_budget and has_layout and has_semantic)


def _coerce_tile_dim_opt(val: Any) -> int | None:
    parsed = _coerce_int_opt(val)
    # Models occasionally emit 0 for an unused tile axis (e.g., block_k=0 on 1D row sweeps); treat 0 as omitted.
    return None if parsed == 0 else parsed


def parse_strategist_plan_detailed(
    raw: dict[str, Any] | str,
    *,
    default_problem_id: str = "task",
    default_target_hardware: str = "SM90",
    default_bottleneck_class: str = "memory_bound_fusion",
    raw_json_valid_hint: bool = True,
) -> tuple[StrategistPlan | None, bool, list[str], bool, bool]:
    """Parse a StrategistPlan resiliently and return ``(plan, valid, errors, raw_json_valid, was_repaired_fallback)``."""
    raw_json_ok = bool(raw_json_valid_hint)
    if isinstance(raw, str):
        if not raw.strip():
            return None, False, ["Empty StrategistPlan JSON"], False, True
        val = validate_strategist_plan(raw)
        try:
            plan = StrategistPlan.from_json(raw)
            _normalize_non_dot_block_k(plan)
            return plan, val.valid, val.errors, raw_json_ok, (not raw_json_ok)
        except Exception:
            try:
                loaded = json.loads(raw, parse_constant=_reject_non_finite_json)
            except Exception as exc:
                return None, False, val.errors or [f"Unparseable StrategistPlan JSON: {exc}"], False, True
            if isinstance(loaded, dict) and isinstance(loaded.get("plan"), dict):
                loaded = loaded["plan"]
            if not isinstance(loaded, dict):
                return None, False, val.errors or ["Expected JSON object for StrategistPlan"], False, True
            raw = loaded

    if not isinstance(raw, dict):
        return None, False, ["Expected dict for StrategistPlan"], False, True

    repaired_fallback = (not raw_json_ok) or _is_generic_plan_fallback(raw)
    if not raw_json_ok and _is_generic_plan_fallback(raw):
        return None, False, ["Truncated or stub JSON lacks required StrategistPlan structure"], False, True

    tb_raw = raw.get("tile_budget")
    if not isinstance(tb_raw, dict):
        tb_raw = raw
    bm = _coerce_tile_dim_opt(tb_raw.get("block_m", tb_raw.get("BLOCK_M", tb_raw.get("BM"))))
    bn = _coerce_tile_dim_opt(tb_raw.get("block_n", tb_raw.get("BLOCK_N", tb_raw.get("BN"))))
    bk = _coerce_tile_dim_opt(tb_raw.get("block_k", tb_raw.get("BLOCK_K", tb_raw.get("BK"))))
    bs = _coerce_tile_dim_opt(tb_raw.get("block_size", tb_raw.get("BLOCK_SIZE")))
    nw = _coerce_int_opt(tb_raw.get("num_warps")) or 4
    ns = _coerce_int_opt(tb_raw.get("num_stages")) or 3
    mregs = _coerce_int_opt(tb_raw.get("max_regs_per_thread")) or 128
    msmem = _coerce_int_opt(tb_raw.get("max_shared_bytes"))
    tb = TileBudget(
        block_m=bm,
        block_n=bn,
        block_k=bk,
        block_size=bs,
        num_warps=nw,
        num_stages=ns,
        max_shared_bytes=msmem,
        max_regs_per_thread=mregs,
    )

    dns_raw = raw.get("do_not_specialize_contract") or raw.get("do_not_specialize")
    if isinstance(dns_raw, dict):
        dyn_args = [str(x) for x in (dns_raw.get("dynamic_scalar_args") or [])]
        aln_args = [str(x) for x in (dns_raw.get("aligned_static_args") or [])]
        req_vocab = bool(dns_raw.get("require_vocab_unspecialized", True))
        dns = DoNotSpecializeContract(
            dynamic_scalar_args=dyn_args or ["N", "M"],
            aligned_static_args=aln_args or ["H", "D", "stride_x"],
            require_vocab_unspecialized=req_vocab,
        )
    elif isinstance(dns_raw, list):
        dns = DoNotSpecializeContract(dynamic_scalar_args=[str(x) for x in dns_raw])
    else:
        dns = DoNotSpecializeContract()

    pid = str(raw.get("problem_id") or default_problem_id or "task")
    hw_raw = raw.get("target_hardware") or default_target_hardware
    try:
        hw_key = resolve_hardware_spec(hw_raw).arch_key
    except ValueError:
        hw_key = resolve_hardware_spec(default_target_hardware).arch_key

    plan = StrategistPlan(
        schema_version=str(raw.get("schema_version") or "kernelforge.plan.v1"),
        problem_id=pid,
        bottleneck_class=_coerce_bottleneck_token(raw.get("bottleneck_class") or default_bottleneck_class),  # type: ignore[arg-type]
        target_hardware=hw_key,
        tile_budget=tb,
        do_not_specialize_contract=dns,
        layout_family=_coerce_layout_family_token(raw.get("layout_family")),
        uses_tl_dot=bool(raw.get("uses_tl_dot", False)),
        fusion_boundary=str(raw.get("fusion_boundary") or ""),
        epilogue_strategy=str(raw.get("epilogue_strategy") or ""),
        math_transform=str(raw.get("math_transform") or ""),
        invariant_checks=[str(x) for x in (raw.get("invariant_checks") or [])]
        or ["zero_eager_fallback", "zero_host_sync", "five_shape_distribution_stride_parity"],
        expected_bytes_moved=_coerce_int_opt(raw.get("expected_bytes_moved")),
        expected_flops=_coerce_int_opt(raw.get("expected_flops")),
        notes=str(raw.get("notes") or ""),
    )
    _normalize_non_dot_block_k(plan)
    val = validate_strategist_plan(plan)
    return plan, val.valid, val.errors, raw_json_ok, repaired_fallback


def parse_strategist_plan_lenient(
    raw: dict[str, Any] | str,
    *,
    default_problem_id: str = "task",
    default_target_hardware: str = "SM90",
    default_bottleneck_class: str = "memory_bound_fusion",
) -> tuple[StrategistPlan | None, bool, list[str]]:
    """Parse a model-emitted StrategistPlan JSON/dict resiliently, then validate strictly."""
    plan, valid, errors, _, _ = parse_strategist_plan_detailed(
        raw,
        default_problem_id=default_problem_id,
        default_target_hardware=default_target_hardware,
        default_bottleneck_class=default_bottleneck_class,
    )
    return plan, valid, errors


def parse_strategist_portfolio_detailed(
    raw_json: str,
    *,
    expected_k: int = 3,
    default_problem_id: str = "task",
    default_target_hardware: str = "SM90",
    default_bottleneck_class: str = "memory_bound_fusion",
    raw_json_valid_hint: bool = True,
) -> tuple[list[StrategistPlan], bool, list[str], bool, list[bool]]:
    """Parse a K-plan StrategistPortfolio or compact JSON array and return provenance flags.

    Returns ``(plans, valid, errors, raw_json_valid, per_plan_repaired_fallback)``.
    """
    raw_ok_hint = bool(raw_json_valid_hint)
    if not raw_json or not raw_json.strip():
        return [], False, ["Empty StrategistPortfolio JSON"], False, []

    val = validate_strategist_portfolio(raw_json, expected_k=expected_k)
    try:
        parsed = StrategistPortfolio.from_json(raw_json)
        plans_strict = parsed.plans[:expected_k]
        for pl in plans_strict:
            _normalize_non_dot_block_k(pl)
        repaired_flags = [not raw_ok_hint] * len(plans_strict)
        port_raw_ok = raw_ok_hint and (len(plans_strict) == expected_k)
        return plans_strict, val.valid, val.errors, port_raw_ok, repaired_flags
    except Exception:
        pass

    try:
        loaded = json.loads(raw_json, parse_constant=_reject_non_finite_json)
    except Exception as exc:
        return [], False, val.errors or [f"Unparseable StrategistPortfolio JSON: {exc}"], False, []

    parent_pid = default_problem_id
    parent_hw = default_target_hardware
    raw_plans: list[Any]
    is_container = False
    if isinstance(loaded, dict):
        if isinstance(loaded.get("portfolio"), dict):
            loaded = loaded["portfolio"]
        parent_pid = str(loaded.get("problem_id") or parent_pid)
        parent_hw = str(loaded.get("target_hardware") or parent_hw)
        if isinstance(loaded.get("plans"), list):
            raw_plans = loaded["plans"]
            is_container = True
        else:
            raw_plans = [loaded]
            is_container = int(expected_k) == 1
    elif isinstance(loaded, list):
        raw_plans = loaded
        is_container = True
    else:
        return [], False, val.errors or ["Expected JSON object or list for StrategistPortfolio"], False, []

    plans: list[StrategistPlan] = []
    repaired_flags: list[bool] = []
    for item in raw_plans[: max(1, int(expected_k))]:
        if isinstance(item, dict):
            pl, _, _, _, item_repaired = parse_strategist_plan_detailed(
                item,
                default_problem_id=parent_pid,
                default_target_hardware=parent_hw,
                default_bottleneck_class=default_bottleneck_class,
                raw_json_valid_hint=raw_ok_hint,
            )
            if pl is not None:
                plans.append(pl)
                repaired_flags.append(item_repaired or (not is_container))
    if not plans:
        return [], False, val.errors or ["No plans parsed from StrategistPortfolio JSON"], False, []

    try:
        eff_hw = resolve_hardware_spec(parent_hw).arch_key
    except ValueError:
        eff_hw = resolve_hardware_spec(default_target_hardware).arch_key
    port = StrategistPortfolio(
        schema_version=str(loaded.get("schema_version") or "kernelforge.portfolio.v1")
        if isinstance(loaded, dict)
        else "kernelforge.portfolio.v1",
        problem_id=parent_pid,
        target_hardware=eff_hw,
        plans=plans,
    )
    reval = validate_strategist_portfolio(port, expected_k=expected_k)
    incomplete = len(plans) < int(expected_k)
    port_raw_ok = raw_ok_hint and is_container and (not incomplete)
    if incomplete:
        repaired_flags = [True for _ in repaired_flags]
    return plans, reval.valid, reval.errors, port_raw_ok, repaired_flags


def parse_strategist_portfolio_lenient(
    raw_json: str,
    *,
    expected_k: int = 3,
    default_problem_id: str = "task",
    default_target_hardware: str = "SM90",
) -> tuple[list[StrategistPlan], bool, list[str]]:
    """Parse StrategistPortfolio (or raw plan list/single plan) resiliently, then validate portfolio strictly."""
    plans, valid, errors, _, _ = parse_strategist_portfolio_detailed(
        raw_json,
        expected_k=expected_k,
        default_problem_id=default_problem_id,
        default_target_hardware=default_target_hardware,
    )
    return plans, valid, errors


def build_prescriber_coder_prefix(problem: OpDAGProblem | dict[str, Any]) -> str:
    """Build byte-identical shared prefix P(x) (>= 512 tokens) anchored at position 0 across Prescriber/Coder roles."""
    if isinstance(problem, OpDAGProblem):
        pid = problem.problem_id
        arch = problem.target_arch
        dtype = problem.dtype
        family = problem.family
        bottleneck = problem.bottleneck_class
        min_bytes = problem.min_bytes_moved
        flops = problem.flops
        shapes = problem.shape_params
        blind_spot = problem.inductor_blind_spot
        ref_code = problem.reference_code.strip()
        math_xf = problem.recommended_plan.math_transform
    else:
        pid = str(problem.get("problem_id", problem.get("id", "kernelforge_task")))
        arch = resolve_hardware_spec(problem.get("target_arch", "SM89")).arch_key
        dtype = str(problem.get("dtype", "bfloat16"))
        family = str(problem.get("family", "custom"))
        bottleneck = str(problem.get("bottleneck_class", "memory_bound_fusion"))
        min_bytes = int(problem.get("min_bytes_moved", 0) or 0)
        flops = int(problem.get("flops", 0) or 0)
        shapes = dict(problem.get("shape_params", {}))
        blind_spot = str(problem.get("inductor_blind_spot", "Unfused TorchInductor HBM round-trips"))
        ref_code = str(problem.get("reference_code", "")).strip()
        math_xf = str(problem.get("math_transform", ""))

    hw = resolve_hardware_spec(arch)
    ai = flops / max(min_bytes, 1)
    shapes_json = json.dumps(shapes, sort_keys=True)
    return (
        "<kernelforge_shared_prefix>\n"
        f"problem_id: {pid} | family: {family} | bottleneck: {bottleneck} | dtype: {dtype}\n"
        f"shapes_strides_contract: {shapes_json} (must also pass odd/unaligned M, heavy-tail outliers, non-contiguous strides)\n"
        f"silicon_roofline_spec: arch={hw.arch_key} ({hw.device_name}) sms={hw.sm_count} "
        f"l2={hw.l2_cache_bytes // (1024 * 1024)}MiB hbm_bw={hw.hbm_bw_gbps:.0f}GB/s "
        f"tc_tflops={hw.fp16_bf16_tc_tflops:.1f} fp64_ratio={hw.fp64_ratio:.4f} "
        f"max_smem={hw.max_shared_bytes_per_sm}B ridge_ai={hw.ridge_arithmetic_intensity:.1f} FLOP/B\n"
        f"task_roofline_bound: min_bytes_moved={min_bytes}B flops={flops} arith_intensity={ai:.2f} "
        f"inductor_blind_spot={blind_spot!r} target_transform={math_xf!r}\n"
        "\n"
        "[SECTION-3 TRITON INVARIANT CONTRACT]\n"
        "1. Hopper/Ada Matrix Tile Contract (Lesson #2/#7): on SM90 every tl.dot MUST satisfy BLOCK_M >= 64 "
        "to emit wgmma.mma_async (BLOCK_M < 64 silently degrades to slow mma.sync). On SM89 keep hot reductions "
        "and softcaps in fp32/bf16 (1:64 FP64 penalty). Choose power-of-two tiles preserving high occupancy without spills.\n"
        "2. Vectorized Memory & Alignment Proof (Lesson #1/#16): NEVER put 1D elementwise `n`/`numel`, inner dimension "
        "`N`/`K`/`D`, `H`, or `stride_*` in `do_not_specialize` (only dynamic outer batch/row counts `B`/`M` and vocab "
        "`V`) — specializing inner/elementwise dims preserves Triton `% 16 == 0` proofs for `ld.global.v4` / "
        "`st.global.v4` instead of scalar loads (never `tl.constexpr` on `% 64 == 0` vocab dims).\n"
        "3. Decoupled Softcap Epilogue & Numerically Exact Monoid (Lesson #3/#12): apply tanh softcap and RMS/LSE "
        "normalizers directly in registers inside single-pass online reduction loops before epilogue writeback; avoid "
        "runtime branches around tl.dot that create LLVM SSA PHI-diamond spills.\n"
        "4. Loop-Based SMEM Reuse & Scalar Pointer Bases (Lesson #18/#19): iterate inner slices with runtime "
        "'for s in range(0, K):' rather than unrolled tl.static_range tl.load slices under num_stages >= 2 so Triton "
        "aliases a single shared-memory buffer instead of exploding to >100 KiB SMEM. Compute int64 batch/head base "
        "offsets ONCE as scalars before loops; never hold multiple [BLOCK] int64 row-pointer vectors inside inner loops.\n"
        "5. Zero Fallbacks & Bounded Autotune: emit pure @triton.jit kernels + class ModelNew(nn.Module) with zero "
        "torch.matmul/F.softmax/RMSNorm/@ fallbacks, zero host syncs (.item()/.cpu()/.numpy()), and <= 4 autotune configs.\n"
        "6. Triton 3.x `tanh` API: `tl.tanh` and `tl.math.tanh` DO NOT EXIST in Triton 3.x; always compute `tanh(z)` "
        "inline as `2.0 * tl.sigmoid(2.0 * z) - 1.0` (or `from triton.language.extra.cuda import libdevice; libdevice.tanh(z)`).\n"
        "7. `do_not_specialize` Placement: `do_not_specialize` is ONLY a `@triton.jit(do_not_specialize=...)` decorator kwarg — "
        "NEVER pass it at kernel launch.\n"
        "8. Paired-Half RoPE & Non-Pow2 Dims: for RoPE/paired-half ops, load `[BLOCK_M, BLOCK_HALF]` directly at `offs_h` "
        "and `offs_h + HALF` in one pass (compute RMS via `q1*q1 + q2*q2`; never slice a `[D]` vector in Triton registers). "
        "For ANY non-power-of-2 dimension (`HALF`, `K`, `D`), ALWAYS use `BLOCK = triton.next_power_of_2(dim)` + `mask = offs < dim`.\n"
        "9. Unit-Stride & Causal-Tap Reuse: call `.contiguous()` in `ModelNew.forward` and omit runtime inner `stride_d` "
        "(use implicit stride `1`) for `ld.global.v4` vectorization; in causal short-conv + residual ops, reuse the tap "
        "`k == K - 1` value instead of reloading `x_cur`.\n"
        "10. FP32 Matrix Multiplication Precision: For fp32 tl.dot(a, b), ALWAYS pass input_precision='ieee' "
        "(default TF32 drifts beyond fp32 parity tolerance).\n"
        "11. Linear Bias Epilogue Ordering: For `nn.Linear` (`X @ W.T + bias`) + activation/epilogue, ALWAYS add `bias` "
        "to the matmul accumulator BEFORE applying nonlinear activations/clamps/residuals.\n"
        "12. Masked Reduction & Numerical Stability: mask EVERY reduction/log-prob/KL/entropy term with "
        "`tl.where(mask, term, 0.0)` (prevents `0.0 * (-inf) = NaN` and OOB tail pollution); use overflow-safe "
        "`log1p`/`exp(-|x|)` forms and match exact PyTorch reference activation formulas.\n"
        "13. SM Occupancy & Reduction Strategy: launch enough CTAs to saturate the target GPU's SMs "
        "(`grid >= num_sms`); use single-CTA row streaming when outer dimensions already saturate SMs, and "
        "split-reduction or `SPLIT_K` only when outer tiles severely under-fill the GPU.\n"
        "\n"
        "Reference PyTorch Op-DAG:\n"
        f"```python\n{ref_code}\n```\n"
        "</kernelforge_shared_prefix>"
    )


# Byte-identical prefix P(x) entrypoint: build_prescriber_coder_prefix
