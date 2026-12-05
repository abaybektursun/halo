"""Deterministic `@torch.library.custom_op` auto-wrapper for winning native Triton kernels.

Generates PyTorch 2.x custom_op modules with `register_fake`, optional `register_autograd`,
`warm_kernels()` shape-bucket pre-warming, and batch-orthogonal dispatch enforcement.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import re
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

_VALID_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_VALID_SCALAR_TYPES = frozenset({"int", "float", "bool", "str"})
_DTYPE_NAME_MAP: dict[str, str] = {
    "float32": "torch.float32",
    "fp32": "torch.float32",
    "float": "torch.float32",
    "torch.float32": "torch.float32",
    "bfloat16": "torch.bfloat16",
    "bf16": "torch.bfloat16",
    "torch.bfloat16": "torch.bfloat16",
    "float16": "torch.float16",
    "fp16": "torch.float16",
    "torch.float16": "torch.float16",
    "float64": "torch.float64",
    "fp64": "torch.float64",
    "torch.float64": "torch.float64",
    "int64": "torch.int64",
    "long": "torch.int64",
    "torch.int64": "torch.int64",
    "int32": "torch.int32",
    "int": "torch.int32",
    "torch.int32": "torch.int32",
    "bool": "torch.bool",
    "torch.bool": "torch.bool",
}


def _normalize_dtype_expr(dtype_str: str) -> str:
    raw = str(dtype_str).strip()
    return _DTYPE_NAME_MAP.get(raw.lower(), raw)


@dataclass(frozen=True)
class TensorArgSpec:
    """Signature of a tensor argument accepted by the custom_op."""

    name: str
    dtype: str = "bfloat16"
    shape_expr: tuple[str | int, ...] = ("B", "S", "D")
    optional: bool = False
    requires_grad: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape_expr": list(self.shape_expr),
            "optional": self.optional,
            "requires_grad": self.requires_grad,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TensorArgSpec:
        return cls(
            name=str(data["name"]),
            dtype=str(data.get("dtype", "bfloat16")),
            shape_expr=tuple(data.get("shape_expr", ("B", "S", "D"))),
            optional=bool(data.get("optional", False)),
            requires_grad=bool(data.get("requires_grad", False)),
        )


@dataclass(frozen=True)
class ScalarArgSpec:
    """Signature of a scalar argument accepted by the custom_op."""

    name: str
    py_type: str = "float"
    default: Any = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScalarArgSpec:
        return cls(
            name=str(data["name"]),
            py_type=str(data.get("py_type", "float")),
            default=data.get("default"),
        )


@dataclass(frozen=True)
class OutputSpec:
    """Shape and dtype specification for a custom_op output tensor (used in register_fake)."""

    name: str = "out"
    shape_expr: str = "tuple(x.shape)"
    dtype_expr: str = "x.dtype"
    device_expr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OutputSpec:
        return cls(
            name=str(data.get("name", "out")),
            shape_expr=str(data["shape_expr"]),
            dtype_expr=str(data["dtype_expr"]),
            device_expr=str(data.get("device_expr", "")),
        )


@dataclass(frozen=True)
class WarmupShapeBucket:
    """Concrete input shape bucket pre-warmed by warm_kernels() to avoid mid-step JIT stalls."""

    shapes: dict[str, tuple[int, ...]]
    scalar_kwargs: dict[str, Any] = field(default_factory=dict)
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "shapes": {k: list(v) for k, v in self.shapes.items()},
            "scalar_kwargs": dict(self.scalar_kwargs),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WarmupShapeBucket:
        shapes = {str(k): tuple(int(d) for d in v) for k, v in data.get("shapes", {}).items()}
        return cls(
            shapes=shapes,
            scalar_kwargs=dict(data.get("scalar_kwargs", {})),
            label=str(data.get("label", "")),
        )


@dataclass(frozen=True)
class OperatorSpec:
    """Frozen execution contract emitted by the Frontier architect for KernelForge optimization & wrapping."""

    op_name: str
    namespace: str = "halo_kf"
    tensor_args: tuple[TensorArgSpec, ...] = ()
    scalar_args: tuple[ScalarArgSpec, ...] = ()
    outputs: tuple[OutputSpec, ...] = ()
    warmup_buckets: tuple[WarmupShapeBucket, ...] = ()
    batch_invariance: bool = True
    doc_boundary_arg: str | None = None
    backward_code: str | None = None
    setup_context_code: str | None = None
    setup_context_saved_tensors: tuple[str, ...] = ()
    saved_scalar_names: tuple[str, ...] = ()
    model_init_kwargs: dict[str, Any] = field(default_factory=dict)
    schema_override: str | None = None
    description: str = ""

    @property
    def qualname(self) -> str:
        return f"{self.namespace}::{self.op_name}"

    def validate(self) -> list[str]:
        """Return a list of schema/contract validation errors (empty means valid)."""
        errors: list[str] = []
        if not self.op_name or not _VALID_IDENT_RE.match(self.op_name):
            errors.append(f"Invalid op_name={self.op_name!r}; must be a valid Python identifier")
        if not self.namespace or not _VALID_IDENT_RE.match(self.namespace):
            errors.append(f"Invalid namespace={self.namespace!r}; must be a valid Python identifier")
        if not self.tensor_args:
            errors.append("OperatorSpec requires at least one tensor_arg")
        if not self.outputs:
            errors.append("OperatorSpec requires at least one output spec")

        seen_names: set[str] = set()
        for t in self.tensor_args:
            if not _VALID_IDENT_RE.match(t.name):
                errors.append(f"Invalid tensor arg name {t.name!r}")
            if t.name in seen_names:
                errors.append(f"Duplicate arg name {t.name!r}")
            seen_names.add(t.name)

        for s in self.scalar_args:
            if not _VALID_IDENT_RE.match(s.name):
                errors.append(f"Invalid scalar arg name {s.name!r}")
            if s.name in seen_names:
                errors.append(f"Duplicate arg name {s.name!r}")
            seen_names.add(s.name)
            if s.py_type not in _VALID_SCALAR_TYPES:
                errors.append(f"Unsupported scalar py_type={s.py_type!r} for {s.name!r}")

        for idx, out in enumerate(self.outputs):
            try:
                ast.parse(out.shape_expr, mode="eval")
            except SyntaxError as exc:
                errors.append(f"Invalid output[{idx}].shape_expr={out.shape_expr!r}: {exc}")
            try:
                ast.parse(_normalize_dtype_expr(out.dtype_expr), mode="eval")
            except SyntaxError as exc:
                errors.append(f"Invalid output[{idx}].dtype_expr={out.dtype_expr!r}: {exc}")

        if self.doc_boundary_arg and self.doc_boundary_arg not in seen_names:
            errors.append(
                f"doc_boundary_arg={self.doc_boundary_arg!r} not found in tensor_args/scalar_args {sorted(seen_names)}"
            )

        required_tensors = {t.name for t in self.tensor_args if not t.optional}
        for b_idx, bucket in enumerate(self.warmup_buckets):
            missing = required_tensors - set(bucket.shapes)
            if missing:
                errors.append(f"warmup_buckets[{b_idx}] missing required tensor shapes: {sorted(missing)}")

        if self.backward_code:
            try:
                ast.parse(self.backward_code)
            except SyntaxError as exc:
                errors.append(f"Invalid backward_code syntax: {exc}")
        if self.setup_context_code:
            try:
                ast.parse(self.setup_context_code)
            except SyntaxError as exc:
                errors.append(f"Invalid setup_context_code syntax: {exc}")

        return errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_name": self.op_name,
            "namespace": self.namespace,
            "tensor_args": [t.to_dict() for t in self.tensor_args],
            "scalar_args": [s.to_dict() for s in self.scalar_args],
            "outputs": [o.to_dict() for o in self.outputs],
            "warmup_buckets": [w.to_dict() for w in self.warmup_buckets],
            "batch_invariance": self.batch_invariance,
            "doc_boundary_arg": self.doc_boundary_arg,
            "backward_code": self.backward_code,
            "setup_context_code": self.setup_context_code,
            "setup_context_saved_tensors": list(self.setup_context_saved_tensors),
            "saved_scalar_names": list(self.saved_scalar_names),
            "model_init_kwargs": dict(self.model_init_kwargs),
            "schema_override": self.schema_override,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OperatorSpec:
        return cls(
            op_name=str(data["op_name"]),
            namespace=str(data.get("namespace", "halo_kf")),
            tensor_args=tuple(TensorArgSpec.from_dict(x) for x in data.get("tensor_args", ())),
            scalar_args=tuple(ScalarArgSpec.from_dict(x) for x in data.get("scalar_args", ())),
            outputs=tuple(OutputSpec.from_dict(x) for x in data.get("outputs", ())),
            warmup_buckets=tuple(WarmupShapeBucket.from_dict(x) for x in data.get("warmup_buckets", ())),
            batch_invariance=bool(data.get("batch_invariance", True)),
            doc_boundary_arg=data.get("doc_boundary_arg"),
            backward_code=data.get("backward_code"),
            setup_context_code=data.get("setup_context_code"),
            setup_context_saved_tensors=tuple(data.get("setup_context_saved_tensors", ())),
            saved_scalar_names=tuple(data.get("saved_scalar_names", ())),
            model_init_kwargs=dict(data.get("model_init_kwargs", {})),
            schema_override=data.get("schema_override"),
            description=str(data.get("description", "")),
        )


def select_batch_orthogonal_dispatch_regime(
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    *,
    batch_invariance: bool = True,
    split_k_threshold: int = 128,
) -> dict[str, Any]:
    """Select kernel launch regime while enforcing batch-orthogonal reduction invariance when required.

    When `batch_invariance=True`, `split_k` and reduction-tree topology NEVER depend on `batch_size`
    (fixing v2.1 Flaw #8: switching SPLIT_K across a batch-dependent threshold breaks batch invariance).
    """
    b = max(1, int(batch_size))
    s = max(1, int(seq_len))
    d = max(1, int(hidden_dim))

    if d <= 256:
        block_d = 256
        num_warps = 4
    elif d <= 1024:
        block_d = 1024
        num_warps = 8
    else:
        block_d = 2048
        num_warps = 8

    if batch_invariance:
        return {
            "regime": "batch_invariant_fixed_reduction",
            "batch_orthogonal": True,
            "split_k": 1,
            "block_d": block_d,
            "num_warps": num_warps,
            "reduction_tree": "fixed_row_order",
        }

    total_rows = b * s
    use_split_k = total_rows < max(1, int(split_k_threshold)) and d >= 1024
    return {
        "regime": "low_occupancy_split_k" if use_split_k else "standard_row_parallel",
        "batch_orthogonal": False,
        "split_k": 4 if use_split_k else 1,
        "block_d": block_d,
        "num_warps": num_warps,
        "reduction_tree": "split_k_atomic_free" if use_split_k else "fixed_row_order",
    }


def assert_batch_orthogonal_dispatch(
    seq_len: int,
    hidden_dim: int,
    *,
    batch_sizes: tuple[int, ...] = (1, 4, 16, 64),
    batch_invariance: bool = True,
) -> bool:
    """Verify dispatch reduction parameters stay identical across all tested batch sizes."""
    configs = [
        select_batch_orthogonal_dispatch_regime(b, seq_len, hidden_dim, batch_invariance=batch_invariance)
        for b in batch_sizes
    ]
    ref = (configs[0]["split_k"], configs[0]["block_d"], configs[0]["num_warps"], configs[0]["reduction_tree"])
    return all(
        (c["split_k"], c["block_d"], c["num_warps"], c["reduction_tree"]) == ref for c in configs[1:]
    )


@dataclass(frozen=True)
class GeneratedCustomOp:
    """Result of deterministic `@torch.library.custom_op` wrapping."""

    code: str
    op_qualname: str
    namespace: str
    op_name: str
    module_name: str
    ast_valid: bool
    has_autograd: bool
    code_sha256: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_signature(spec: OperatorSpec) -> tuple[str, str, str]:
    """Build (param_sig, forward_call_args, return_annotation) for custom_op & register_fake."""
    params: list[str] = []
    call_args: list[str] = []

    for t in spec.tensor_args:
        if t.optional:
            params.append(f"{t.name}: Optional[torch.Tensor] = None")
        else:
            params.append(f"{t.name}: torch.Tensor")
        call_args.append(t.name)

    for s in spec.scalar_args:
        if s.default is not None:
            params.append(f"{s.name}: {s.py_type} = {s.default!r}")
        else:
            params.append(f"{s.name}: {s.py_type}")
        call_args.append(s.name)

    if len(spec.outputs) == 1:
        ret_ann = "torch.Tensor"
    else:
        inner = ", ".join(["torch.Tensor"] * len(spec.outputs))
        ret_ann = f"Tuple[{inner}]"

    return ", ".join(params), ", ".join(call_args), ret_ann


def _build_fake_body(spec: OperatorSpec) -> list[str]:
    """Generate exact meta/fake tensor return expressions for `@custom_op.register_fake`."""
    first_tensor = next(t.name for t in spec.tensor_args if not t.optional)
    lines: list[str] = []
    out_vars: list[str] = []
    for idx, out in enumerate(spec.outputs):
        vname = f"_out_{idx}"
        out_vars.append(vname)
        dev_expr = out.device_expr.strip() or f"{first_tensor}.device"
        dtype_expr = _normalize_dtype_expr(out.dtype_expr)
        lines.append(f"    {vname} = torch.empty({out.shape_expr}, dtype={dtype_expr}, device={dev_expr})")
    if len(out_vars) == 1:
        lines.append(f"    return {out_vars[0]}")
    else:
        lines.append(f"    return ({', '.join(out_vars)})")
    return lines


def _build_autograd_block(spec: OperatorSpec) -> list[str]:
    """Generate `.register_autograd(...)` block when backward_code is provided."""
    if not spec.backward_code:
        return []

    all_arg_names = [t.name for t in spec.tensor_args] + [s.name for s in spec.scalar_args]
    lines: list[str] = ["", "# --- Autograd registration (Tier 3 opcheck-verified) ---"]
    if spec.setup_context_code:
        lines.append(spec.setup_context_code.rstrip())
    else:
        unpack_lhs = ", ".join(all_arg_names) + ("," if len(all_arg_names) == 1 else "")
        saved_t = list(spec.setup_context_saved_tensors) or [t.name for t in spec.tensor_args if not t.optional]
        saved_s = list(spec.saved_scalar_names) or [s.name for s in spec.scalar_args]
        lines.extend([
            "def _kf_setup_context(ctx, inputs, output):",
            f"    {unpack_lhs} = inputs",
            f"    ctx.save_for_backward({', '.join(saved_t)})",
        ])
        for sname in saved_s:
            lines.append(f"    ctx.{sname} = {sname}")

    lines.append("")
    lines.append(spec.backward_code.rstrip())
    lines.append("")
    lines.append(f"_{spec.op_name}_impl.register_autograd(_kf_backward, setup_context=_kf_setup_context)")
    return lines


def _build_warmup_block(spec: OperatorSpec) -> list[str]:
    """Generate `warm_kernels(device, dtype)` helper pre-warming all declared shape buckets."""
    tensor_dtype_map = {t.name: _normalize_dtype_expr(t.dtype) for t in spec.tensor_args}
    lines: list[str] = [
        "",
        "WARMUP_BUCKETS: list[dict[str, Any]] = " + repr([b.to_dict() for b in spec.warmup_buckets]),
        "",
        "def warm_kernels(",
        '    device: str | torch.device = "cuda",',
        "    dtype: torch.dtype | None = None,",
        ") -> list[dict[str, Any]]:",
        '    """Pre-warm all declared shape buckets so training/eval loops incur zero mid-step JIT stalls."""',
        "    dev = torch.device(device)",
        "    warmed: list[dict[str, Any]] = []",
        f"    _default_dtypes = {{{', '.join(f'{k!r}: {v}' for k, v in tensor_dtype_map.items())}}}",
        "    with torch.no_grad():",
        "        for idx, bucket in enumerate(WARMUP_BUCKETS):",
        "            t0 = time.perf_counter()",
        "            shapes = bucket.get('shapes', {})",
        "            scalar_kw = bucket.get('scalar_kwargs', {})",
        "            args: list[Any] = []",
    ]

    for t in spec.tensor_args:
        if t.optional:
            lines.extend([
                f"            if {t.name!r} in shapes and shapes[{t.name!r}] is not None:",
                f"                _dt = dtype if (dtype is not None and _default_dtypes[{t.name!r}].is_floating_point) else _default_dtypes[{t.name!r}]",
                f"                args.append(torch.zeros(tuple(shapes[{t.name!r}]), device=dev, dtype=_dt))",
                "            else:",
                "                args.append(None)",
            ])
        else:
            lines.extend([
                f"            _dt = dtype if (dtype is not None and _default_dtypes[{t.name!r}].is_floating_point) else _default_dtypes[{t.name!r}]",
                f"            args.append(torch.zeros(tuple(shapes[{t.name!r}]), device=dev, dtype=_dt))",
            ])

    for s in spec.scalar_args:
        lines.append(f"            args.append(scalar_kw.get({s.name!r}, {s.default!r}))")

    lines.extend([
        f"            _ = {spec.op_name}(*args)",
        "            if dev.type == 'cuda' and torch.cuda.is_available():",
        "                torch.cuda.synchronize(dev)",
        "            warmed.append({",
        "                'bucket_index': idx,",
        "                'label': bucket.get('label', f'bucket_{idx}'),",
        "                'shapes': shapes,",
        "                'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 3),",
        "            })",
        "    return warmed",
    ])
    return lines


def generate_custom_op_module(
    spec: OperatorSpec,
    kernel_source: str,
    *,
    include_autograd: bool | None = None,
) -> GeneratedCustomOp:
    """Deterministically wrap a winning native `@triton.jit` + `ModelNew` kernel into a PyTorch 2.x custom_op module."""
    errors = spec.validate()
    if errors:
        raise ValueError(f"Invalid OperatorSpec for {spec.qualname}: {'; '.join(errors)}")

    # Verify kernel_source parses cleanly before embedding
    try:
        ast.parse(kernel_source)
    except SyntaxError as exc:
        raise ValueError(f"Winning kernel_source has invalid Python syntax: {exc}") from exc

    warnings: list[str] = []
    use_autograd = bool(spec.backward_code) if include_autograd is None else bool(include_autograd)
    if use_autograd and not spec.backward_code:
        warnings.append("include_autograd=True requested without backward_code; skipping register_autograd")
        use_autograd = False

    param_sig, call_args, ret_ann = _format_signature(spec)
    fake_body = _build_fake_body(spec)
    autograd_block = _build_autograd_block(spec) if use_autograd else []
    warmup_block = _build_warmup_block(spec)

    schema_kw = f", schema={spec.schema_override!r}" if spec.schema_override else ""
    init_kwargs_repr = repr(dict(spec.model_init_kwargs))

    header_lines: list[str] = [
        f'"""Auto-generated KernelForge PyTorch 2.x custom_op module for {spec.qualname}.',
        "",
        f"Description: {spec.description or 'Deterministically wrapped Triton kernel'}",
        f"Batch invariance mode: {spec.batch_invariance}",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import time",
        "from typing import Any, Optional, Tuple",
        "",
        "import torch",
        "",
        "# =============================================================================",
        "# Winning Native KernelForge Implementation (embedded verbatim)",
        "# =============================================================================",
        kernel_source.rstrip(),
        "",
        "# =============================================================================",
        "# Deterministic PyTorch 2.x @torch.library.custom_op Wrapper",
        "# =============================================================================",
        f"OP_NAMESPACE: str = {spec.namespace!r}",
        f"OP_NAME: str = {spec.op_name!r}",
        f"OP_QUALNAME: str = {spec.qualname!r}",
        f"BATCH_INVARIANCE_REQUIRED: bool = {spec.batch_invariance!r}",
        f"DOC_BOUNDARY_ARG: Optional[str] = {spec.doc_boundary_arg!r}",
        f"_MODEL_INIT_KWARGS: dict[str, Any] = {init_kwargs_repr}",
        "_MODEL_INSTANCE_CACHE: dict[str, Any] = {}",
        "",
        "",
        "def select_batch_orthogonal_dispatch_regime(",
        "    batch_size: int,",
        "    seq_len: int,",
        "    hidden_dim: int,",
        f"    batch_invariance: bool = {spec.batch_invariance!r},",
        "    split_k_threshold: int = 128,",
        ") -> dict[str, Any]:",
        '    """Batch-orthogonal dispatch helper: locks split_k=1 when batch_invariance=True."""',
        "    d = max(1, int(hidden_dim))",
        "    block_d = 256 if d <= 256 else (1024 if d <= 1024 else 2048)",
        "    num_warps = 4 if d <= 256 else 8",
        "    if batch_invariance:",
        "        return {",
        "            'regime': 'batch_invariant_fixed_reduction',",
        "            'batch_orthogonal': True,",
        "            'split_k': 1,",
        "            'block_d': block_d,",
        "            'num_warps': num_warps,",
        "            'reduction_tree': 'fixed_row_order',",
        "        }",
        "    use_split_k = (max(1, int(batch_size)) * max(1, int(seq_len))) < max(1, int(split_k_threshold)) and d >= 1024",
        "    return {",
        "        'regime': 'low_occupancy_split_k' if use_split_k else 'standard_row_parallel',",
        "        'batch_orthogonal': False,",
        "        'split_k': 4 if use_split_k else 1,",
        "        'block_d': block_d,",
        "        'num_warps': num_warps,",
        "        'reduction_tree': 'split_k_atomic_free' if use_split_k else 'fixed_row_order',",
        "    }",
        "",
        "",
        "def _get_kernel_model(device: torch.device) -> Any:",
        "    key = str(device)",
        "    inst = _MODEL_INSTANCE_CACHE.get(key)",
        "    if inst is None:",
        "        inst = ModelNew(**_MODEL_INIT_KWARGS)",
        "        if isinstance(inst, torch.nn.Module):",
        "            inst = inst.to(device).eval()",
        "        _MODEL_INSTANCE_CACHE[key] = inst",
        "    return inst",
        "",
        "",
        f"@torch.library.custom_op({spec.qualname!r}, mutates_args=(){schema_kw})",
        f"def _{spec.op_name}_impl({param_sig}) -> {ret_ann}:",
        f"    _mod = _get_kernel_model({next(t.name for t in spec.tensor_args if not t.optional)}.device)",
        f"    return _mod({call_args})",
        "",
        "",
        f"@_{spec.op_name}_impl.register_fake",
        f"def _{spec.op_name}_fake({param_sig}) -> {ret_ann}:",
        *fake_body,
        *autograd_block,
        "",
        "",
        f"def {spec.op_name}({param_sig}) -> {ret_ann}:",
        f'    """Public PyTorch 2.x custom_op entrypoint for {spec.qualname}."""',
        f"    return getattr(getattr(torch.ops, {spec.namespace!r}), {spec.op_name!r})({call_args})",
        *warmup_block,
        "",
    ]

    code = "\n".join(header_lines)
    ast.parse(code)
    code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
    return GeneratedCustomOp(
        code=code,
        op_qualname=spec.qualname,
        namespace=spec.namespace,
        op_name=spec.op_name,
        module_name=f"kf_custom_op_{spec.namespace}_{spec.op_name}",
        ast_valid=True,
        has_autograd=use_autograd,
        code_sha256=code_hash,
        warnings=tuple(warnings),
    )


def verify_custom_op_module_cpu(
    generated: GeneratedCustomOp | str,
    sample_inputs: tuple[Any, ...],
    *,
    namespace: str | None = None,
    op_name: str | None = None,
    check_meta: bool = True,
    check_opcheck: bool = True,
    check_warmup: bool = True,
) -> dict[str, Any]:
    """Load a generated custom_op module on CPU and verify AST, meta/FakeTensor inference, warmup, and opcheck."""
    if isinstance(generated, GeneratedCustomOp):
        code = generated.code
        ns = namespace or generated.namespace
        op = op_name or generated.op_name
    else:
        code = generated
        if not namespace or not op_name:
            raise ValueError("namespace and op_name are required when verifying raw generated code")
        ns = namespace
        op = op_name

    ast.parse(code)
    tmpdir = tempfile.mkdtemp(prefix="kf_custom_op_verify_")
    mod_path = os.path.join(tmpdir, f"{ns}_{op}.py")
    mod_name = f"_kf_verify_{ns}_{op}_{hashlib.sha256(code.encode()).hexdigest()[:10]}"
    try:
        with open(mod_path, "w", encoding="utf-8") as f:
            f.write(code)
        spec_obj = importlib.util.spec_from_file_location(mod_name, mod_path)
        assert spec_obj is not None and spec_obj.loader is not None
        mod = importlib.util.module_from_spec(spec_obj)
        sys.modules[mod_name] = mod
        spec_obj.loader.exec_module(mod)

        op_overload = getattr(getattr(torch.ops, ns), op).default
        eager_out = getattr(mod, op)(*sample_inputs)

        meta_ok = True
        meta_shapes: list[list[int]] = []
        if check_meta:
            meta_inputs = tuple(
                t.detach().to("meta") if isinstance(t, torch.Tensor) else t for t in sample_inputs
            )
            meta_out = getattr(mod, op)(*meta_inputs)
            e_list = list(eager_out) if isinstance(eager_out, tuple) else [eager_out]
            m_list = list(meta_out) if isinstance(meta_out, tuple) else [meta_out]
            meta_ok = len(e_list) == len(m_list) and all(
                tuple(eo.shape) == tuple(mo.shape) and eo.dtype == mo.dtype and mo.device.type == "meta"
                for eo, mo in zip(e_list, m_list, strict=True)
            )
            meta_shapes = [list(mo.shape) for mo in m_list]

        warmup_res: list[dict[str, Any]] = []
        if check_warmup and hasattr(mod, "warm_kernels"):
            warmup_res = mod.warm_kernels(device="cpu")

        opcheck_checks: list[str] = []
        opcheck_ok = True
        opcheck_error = ""
        if check_opcheck:
            try:
                res = torch.library.opcheck(op_overload, sample_inputs)
                opcheck_checks = list(res.keys()) if isinstance(res, dict) else ["passed"]
            except Exception as exc:
                opcheck_ok = False
                opcheck_error = f"{type(exc).__name__}: {exc}"

        return {
            "passed": bool(meta_ok and opcheck_ok),
            "op_qualname": f"{ns}::{op}",
            "meta_passed": meta_ok,
            "meta_shapes": meta_shapes,
            "opcheck_passed": opcheck_ok,
            "opcheck_checks": opcheck_checks,
            "opcheck_error": opcheck_error,
            "warmed_buckets": len(warmup_res),
        }
    finally:
        sys.modules.pop(mod_name, None)
        shutil.rmtree(tmpdir, ignore_errors=True)
