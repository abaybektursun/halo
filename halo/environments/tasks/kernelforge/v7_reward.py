"""V7.0-MVP (v2.1 Locked) copy-proof, noise-proof continuous refinement reward and complexity control.

Implements AST-normalized copy guards, paired log2 noise dead-zones, strictly incremental
baseline-weighted speedup/shape/HBM/HW rewards, strict SDPG gating, and sign-safe length scaling.
"""

from __future__ import annotations

import ast
import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

MIN_NOISE_FLOOR_LOG2: float = math.log2(1.0 / 0.97)
MAX_G_REL: float = 2.0
IQR_TO_SIGMA: float = 1.349

REWARD_AST_FAIL: float = -1.0
REWARD_CRASH: float = -0.50
REWARD_INCORRECT: float = -0.25
REWARD_AST_COPY: float = -0.05
REWARD_PASS_BASE: float = 0.20

_COMMENT_LINE_RE = re.compile(r"#[^\n]*")
_FENCED_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_NON_OP_CALL_NAMES: frozenset[str] = frozenset(
    {
        "range",
        "len",
        "int",
        "float",
        "bool",
        "str",
        "tuple",
        "list",
        "dict",
        "set",
        "enumerate",
        "zip",
        "isinstance",
        "hasattr",
        "getattr",
        "setattr",
        "print",
        "super",
        "type",
        "size",
        "dim",
        "numel",
        "element_size",
        "is_contiguous",
        "stride",
        "is_floating_point",
        "item",
    }
)


def _strip_docstring_from_body(body: list[ast.stmt]) -> list[ast.stmt]:
    """Remove a leading docstring literal statement from a Module/Class/Function body."""
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


class _CanonicalASTNormalizer(ast.NodeTransformer):
    """Strip docstrings and alpha-normalize purely local variable names inside function scopes.

    Preserves:
    - Function/class/method/attribute names, parameter names, keyword argument names,
      imports, globals/nonlocals, operators, and all numeric/string constants.
    """

    def visit_Module(self, node: ast.Module) -> ast.AST:
        node.body = _strip_docstring_from_body(node.body)
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.body = _strip_docstring_from_body(node.body)
        self.generic_visit(node)
        return node

    def _normalize_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        node.body = _strip_docstring_from_body(node.body)
        # First normalize nested functions/classes recursively before renaming this scope's locals.
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.visit(child)

        # Collect names that MUST NOT be alpha-renamed in this scope:
        # parameters, global/nonlocal declarations, imported aliases, nested def/class names, and kwarg keys.
        protected: set[str] = set()
        args = node.args
        for a in (
            list(args.posonlyargs)
            + list(args.args)
            + list(args.kwonlyargs)
            + ([args.vararg] if args.vararg else [])
            + ([args.kwarg] if args.kwarg else [])
        ):
            protected.add(a.arg)

        local_stored: set[str] = set()

        def _scan_scope(stmts: list[ast.stmt]) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    protected.add(st.name)
                    continue
                for sub in ast.walk(st):
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        protected.add(sub.name)
                    elif isinstance(sub, (ast.Global, ast.Nonlocal)):
                        protected.update(sub.names)
                    elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                        for alias in sub.names:
                            protected.add(alias.asname or alias.name.split(".")[0])
                    elif isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                        local_stored.add(sub.id)
                    elif isinstance(sub, ast.ExceptHandler) and sub.name:
                        local_stored.add(sub.name)

        _scan_scope(node.body)
        renameable = local_stored - protected
        if renameable:
            mapping: dict[str, str] = {}

            def _rename_node(n: ast.AST) -> None:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    return
                if isinstance(n, ast.Name) and n.id in renameable:
                    if n.id not in mapping:
                        mapping[n.id] = f"_v{len(mapping)}"
                    n.id = mapping[n.id]
                    return
                if isinstance(n, ast.ExceptHandler) and n.name in renameable:
                    if n.name not in mapping:
                        mapping[n.name] = f"_v{len(mapping)}"
                    n.name = mapping[n.name]
                for child in ast.iter_child_nodes(n):
                    _rename_node(child)

            for st in node.body:
                _rename_node(st)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._normalize_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._normalize_func(node)


def normalized_code_ast_hash(code: str) -> str:
    """Compute a comment-, docstring-, whitespace-, and local-rename-invariant AST SHA-256 digest.

    Falls back to comment-stripped, whitespace-collapsed SHA-256 on ``SyntaxError``.
    """
    stripped = (code or "").strip()
    try:
        tree = ast.parse(stripped)
        tree = _CanonicalASTNormalizer().visit(tree)
        dumped = ast.dump(tree, annotate_fields=True, include_attributes=False)
        return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
    except SyntaxError:
        no_comments = _COMMENT_LINE_RE.sub("", stripped)
        norm = re.sub(r"\s+", " ", no_comments).strip()
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    """Linearly interpolated percentile matching ``numpy.percentile(..., method='linear')``."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def paired_log2_speedups_from_timings(
    seed_times_ms: Sequence[float],
    cand_times_ms: Sequence[float],
) -> list[float]:
    """Compute paired interleaved log2 speedup samples ``d_i = log2(t_seed_i / t_cand_i)``."""
    out: list[float] = []
    for ts, tc in zip(seed_times_ms, cand_times_ms, strict=False):
        try:
            fs = float(ts)
            fc = float(tc)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fs) and math.isfinite(fc) and fs > 0.0 and fc > 0.0:
            out.append(math.log2(fs / fc))
    return out


def compute_paired_noise_floor(paired_log2_speedups: Sequence[float]) -> tuple[float, float]:
    """Compute paired ``(median_d, delta_noise)`` from interleaved ``d_i = log2(t_seed_i / t_y_i)``.

    Formula (v2.1 §3.1):
        ``delta_noise = max(log2(1 / 0.97), 2.5 * IQR(d) / (1.349 * sqrt(n)))``
    """
    vals = sorted(float(x) for x in paired_log2_speedups if isinstance(x, (int, float)) and math.isfinite(float(x)))
    n = len(vals)
    if n == 0:
        return 0.0, MIN_NOISE_FLOOR_LOG2
    median_d = _percentile_linear(vals, 50.0)
    q1 = _percentile_linear(vals, 25.0)
    q3 = _percentile_linear(vals, 75.0)
    iqr = max(0.0, q3 - q1)
    delta_noise = max(MIN_NOISE_FLOOR_LOG2, 2.5 * iqr / (IQR_TO_SIGMA * math.sqrt(float(n))))
    return float(median_d), float(delta_noise)


def compute_g_rel(median_d: float, delta_noise: float) -> float:
    """Compute noise-hinged relative log2 gain ``g_rel = min(2.0, max(0.0, median_d - delta_noise))``."""
    return float(min(MAX_G_REL, max(0.0, float(median_d) - float(delta_noise))))


def compute_v7_sdpg_gate(
    advantage: float,
    g_rel: float,
    *,
    passed: bool = True,
    is_ast_copy: bool = False,
) -> bool:
    """Strict v2.1 SDPG gate: ``(advantage > 0) and (g_rel > 0)`` on genuine passing improvements."""
    return bool(passed and (not is_ast_copy) and float(advantage) > 0.0 and float(g_rel) > 0.0)


def compute_complexity_target_tokens(n_ops: int, mode: str = "C") -> float:
    """Compute Op-DAG complexity-conditioned target think token budget ``L_target(x)`` (v2.1 §3.2)."""
    mode_norm = str(mode or "C").strip().upper()
    is_a = 1 if mode_norm in ("A", "MODE_A", "SEED_TO_SPEED") else 0
    is_b = 1 if mode_norm in ("B", "MODE_B", "PAIRED_FB") else 0
    return float(140.0 + 25.0 * max(0, int(n_ops)) + 80.0 * is_a + 180.0 * is_b)


def compute_complexity_eff_multiplier(n_ops: int, think_tokens: int, mode: str = "C") -> float:
    """Compute Op-DAG complexity-conditioned efficiency multiplier ``m_eff`` (v2.1 §3.2).

    Formula:
        ``L_target = 140 + 25 * n_ops + 80 * I[mode == 'A'] + 180 * I[mode == 'B']``
        ``m_eff = clip(1.15 - 0.35 * max(0.0, think_tokens / L_target - 1.0), 0.70, 1.15)``
    """
    l_target = compute_complexity_target_tokens(n_ops, mode=mode)
    ratio = float(max(0, int(think_tokens))) / l_target
    raw = 1.15 - 0.35 * max(0.0, ratio - 1.0)
    return float(min(1.15, max(0.70, raw)))


def compute_thm_e9_length_advantages(
    rewards: Sequence[float],
    lengths: Sequence[float],
    solved_flags: Sequence[bool | int | float],
    *,
    beta: float = 0.02,
    l0: float = 0.0,
    l1: float = 1.0,
    max_beta_scale_guard: float = 0.99,
    length_scale: float = 1.0,
    max_norm_length: float = 1.0,
) -> tuple[list[float], list[int]]:
    """Exact zero-curl THM-E9 Theorem LP advantages for graded rewards and binary solve flags.

    Implements the unbiased product-rule gradient of ``U(theta) = J_R - beta * (l0 + l1 * J_S) * E[L]``:
        ``A_g = (R_g - Rbar_{-g}) - eff_beta * l1 * Lbar_{-g} * (S_g - Sbar_{-g})
        - eff_beta * (l0 + l1 * Sbar_{-g}) * (L_g - Lbar_{-g})``
    with ``eff_beta`` clamped strictly against the fixed constant ``max_norm_length`` (never sample ``Lbar_{-g}``).
    """
    n = len(rewards)
    if len(lengths) != n or len(solved_flags) != n:
        raise ValueError(
            f"rewards ({n}), lengths ({len(lengths)}), and solved_flags ({len(solved_flags)}) must have equal length."
        )
    if n == 0:
        return [], []
    if n == 1:
        return [0.0], [0]

    scale = float(length_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"length_scale must be finite and > 0.0, got {length_scale!r}.")
    max_norm_len = float(max_norm_length)
    if not math.isfinite(max_norm_len) or max_norm_len <= 0.0:
        raise ValueError(f"max_norm_length must be finite and > 0.0, got {max_norm_length!r}.")

    r_vals = [float(r) for r in rewards]
    l_vals = [max(0.0, float(x)) / scale for x in lengths]
    s_vals = [1.0 if bool(f) else 0.0 for f in solved_flags]

    r_sum = sum(r_vals)
    l_sum = sum(l_vals)
    s_sum = sum(s_vals)
    beta_f = max(0.0, float(beta))
    l0_f = max(0.0, float(l0))
    l1_f = max(0.0, float(l1))
    guard = min(0.999999, max(1e-6, float(max_beta_scale_guard)))
    # Sample-independent constant clamp using only the fixed max_norm_length upper bound (preserves zero curl).
    l1_bound = l1_f * max_norm_len
    eff_beta = (guard / l1_bound) if (beta_f * l1_bound >= guard and l1_bound > 0.0) else beta_f
    denom = float(n - 1)

    advs: list[float] = []
    for r_g, l_g, s_g in zip(r_vals, l_vals, s_vals, strict=True):
        rbar_minus_g = (r_sum - r_g) / denom
        sbar_minus_g = (s_sum - s_g) / denom
        lbar_minus_g = (l_sum - l_g) / denom

        solve_coupling = eff_beta * l1_f * lbar_minus_g
        length_coeff = eff_beta * (l0_f + l1_f * sbar_minus_g)
        adv_g = (r_g - rbar_minus_g) - solve_coupling * (s_g - sbar_minus_g) - length_coeff * (l_g - lbar_minus_g)
        advs.append(float(adv_g))

    gates = [1 if a > 0.0 else 0 for a in advs]
    return advs, gates


def apply_sign_safe_eff_multiplier(r_refine: float, m_eff: float) -> float:
    """Apply ``m_eff`` ONLY when ``r_refine > 0`` so negative failure/crash rewards never flip or inflate."""
    val = float(r_refine)
    if val > 0.0:
        return float(val * float(m_eff))
    return val


def _parse_reference_ast(reference_code: str) -> ast.Module | None:
    """Parse raw Python source or extract Python code blocks from Markdown prompt prose."""
    src = (reference_code or "").strip()
    if not src:
        return None
    try:
        return ast.parse(src)
    except SyntaxError:
        pass

    parsed_blocks: list[tuple[bool, bool, ast.Module]] = []
    for raw_block in _FENCED_CODE_BLOCK_RE.findall(src):
        cleaned = raw_block.strip()
        if not cleaned:
            continue
        try:
            cand_tree = ast.parse(cleaned)
        except SyntaxError:
            continue
        has_model = any(isinstance(n, ast.ClassDef) and n.name == "Model" for n in cand_tree.body)
        has_forward = any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "forward"
            for n in ast.walk(cand_tree)
        )
        parsed_blocks.append((has_model, has_forward, cand_tree))

    for has_model, _, cand_tree in parsed_blocks:
        if has_model:
            return cand_tree
    for _, has_forward, cand_tree in parsed_blocks:
        if has_forward:
            return cand_tree
    if parsed_blocks:
        return parsed_blocks[0][2]
    return None


def count_reference_ops(reference_code: str) -> int:
    """Count arithmetic/tensor/module operations inside PyTorch ``Model.forward`` for ``N_ops(x)``."""
    tree = _parse_reference_ast(reference_code)
    if tree is None:
        return 1

    target_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Model":
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "forward":
                    target_fn = item
                    break
        if target_fn is not None:
            break
    if target_fn is None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "forward":
                target_fn = node
                break

    root: ast.AST = target_fn if target_fn is not None else tree
    ops = 0
    for node in ast.walk(root):
        if isinstance(node, (ast.BinOp, ast.AugAssign)):
            ops += 1
        elif isinstance(node, ast.UnaryOp):
            # Ignore literal negative/positive numeric constants such as `dim=-1` or `-1e-5`.
            if not (isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float))):
                ops += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            call_name = ""
            if isinstance(fn, ast.Attribute):
                call_name = fn.attr
            elif isinstance(fn, ast.Name):
                call_name = fn.id
            if call_name and call_name not in _NON_OP_CALL_NAMES:
                ops += 1
    return max(1, ops)


@dataclass(frozen=True)
class V7RefineRewardBreakdown:
    """Full structured breakdown of v2.1 ``R_refine(y)`` and sign-safe ``R_final(y)``."""

    status: str
    r_refine: float
    r_final: float
    m_eff: float
    g_rel: float
    median_d: float
    delta_noise: float
    w_abs: float
    delta_base: float
    rho_reg: float
    g_speed: float
    b_shape: float
    b_hbm: float
    b_hw: float
    is_ast_copy: bool
    sdpg_gate: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_v7_refine_reward(
    *,
    ast_passed: bool,
    correctness_passed: bool,
    crashed: bool = False,
    timed_out: bool = False,
    cand_code: str | None = None,
    seed_code: str | None = None,
    is_ast_copy: bool | None = None,
    paired_log2_speedups: Sequence[float] | None = None,
    seed_times_ms: Sequence[float] | None = None,
    cand_times_ms: Sequence[float] | None = None,
    seed_ms: float | None = None,
    cand_ms: float | None = None,
    speedup_vs_base: float = 0.0,
    seed_speedup_vs_base: float = 0.0,
    s_min_cand: float | None = None,
    s_min_seed: float | None = None,
    hbm_ref_bytes: float | None = None,
    hbm_cand_bytes: float | None = None,
    n_spills: int = 0,
    has_v4_ld: bool = False,
    advantage: float | None = None,
    n_ops: int | None = None,
    think_tokens: int | None = None,
    mode: str = "A",
) -> V7RefineRewardBreakdown:
    """Compute exact v2.1 §3.1/§3.2 copy-proof, noise-proof continuous refinement reward."""
    m_eff = (
        compute_complexity_eff_multiplier(n_ops, think_tokens, mode=mode)
        if (n_ops is not None and think_tokens is not None)
        else 1.0
    )

    def _fail(status: str, r_val: float, *, ast_copy_flag: bool = False) -> V7RefineRewardBreakdown:
        r_fin = apply_sign_safe_eff_multiplier(r_val, m_eff)
        return V7RefineRewardBreakdown(
            status=status,
            r_refine=r_val,
            r_final=r_fin,
            m_eff=m_eff,
            g_rel=0.0,
            median_d=0.0,
            delta_noise=MIN_NOISE_FLOOR_LOG2,
            w_abs=0.0,
            delta_base=0.0,
            rho_reg=1.0,
            g_speed=0.0,
            b_shape=0.0,
            b_hbm=0.0,
            b_hw=0.0,
            is_ast_copy=ast_copy_flag,
            sdpg_gate=False,
        )

    if not ast_passed:
        return _fail("ast_fail", REWARD_AST_FAIL)
    if crashed or timed_out:
        return _fail("crash", REWARD_CRASH)
    if not correctness_passed:
        return _fail("incorrect", REWARD_INCORRECT)

    copy_detected = bool(is_ast_copy) if is_ast_copy is not None else False
    if (
        (not copy_detected)
        and cand_code is not None
        and seed_code is not None
        and normalized_code_ast_hash(cand_code) == normalized_code_ast_hash(seed_code)
    ):
        copy_detected = True
    if copy_detected:
        return _fail("ast_copy", REWARD_AST_COPY, ast_copy_flag=True)

    # Resolve paired log2 speedup samples and adaptive noise dead-zone.
    if paired_log2_speedups is not None and len(paired_log2_speedups) > 0:
        median_d, delta_noise = compute_paired_noise_floor(paired_log2_speedups)
    elif seed_times_ms is not None and cand_times_ms is not None:
        d_vals = paired_log2_speedups_from_timings(seed_times_ms, cand_times_ms)
        median_d, delta_noise = compute_paired_noise_floor(d_vals)
    elif seed_ms is not None and cand_ms is not None and float(seed_ms) > 0.0 and float(cand_ms) > 0.0:
        median_d = math.log2(float(seed_ms) / float(cand_ms))
        delta_noise = MIN_NOISE_FLOOR_LOG2
    elif float(speedup_vs_base) > 0.0 and float(seed_speedup_vs_base) > 0.0:
        median_d = math.log2(float(speedup_vs_base) / float(seed_speedup_vs_base))
        delta_noise = MIN_NOISE_FLOOR_LOG2
    else:
        median_d = 0.0
        delta_noise = MIN_NOISE_FLOOR_LOG2

    g_rel = compute_g_rel(median_d, delta_noise)

    s_base_y = max(0.0, float(speedup_vs_base))
    s_base_seed = max(0.0, float(seed_speedup_vs_base))
    eff_s_min_y = max(0.0, float(s_min_cand)) if s_min_cand is not None else s_base_y
    eff_s_min_seed = max(0.0, float(s_min_seed)) if s_min_seed is not None else s_base_seed

    worst_shape_regressed = (
        eff_s_min_seed > 0.0 and eff_s_min_y < eff_s_min_seed * (2.0 ** (-delta_noise))
    )
    rho_reg = 0.5 if worst_shape_regressed else 1.0

    # Strictly incremental, baseline-weighted speed gain.
    w_abs = 0.40 + 0.60 * min(s_base_y, 1.0)
    delta_base = max(0.0, math.log2(s_base_y) - math.log2(max(1.0, s_base_seed))) if s_base_y > 0.0 else 0.0
    g_speed = rho_reg * (0.90 * w_abs * g_rel + 0.60 * delta_base) if g_rel > 0.0 else 0.0

    # Continuous worst-shape floor bonus (zero cliff at s_min >= 1.0).
    if eff_s_min_y > 0.0 and eff_s_min_seed > 0.0:
        shape_gain = min(1.0, max(0.0, math.log2(eff_s_min_y / eff_s_min_seed) - delta_noise))
        crossed_one = (eff_s_min_y >= (2.0 ** delta_noise)) and (eff_s_min_seed < 1.0)
        b_shape = 0.25 * shape_gain + (0.15 if crossed_one else 0.0)
    else:
        b_shape = 0.0

    # Speed-gated, non-regressing HBM bonus.
    if (
        g_rel > 0.0
        and (not worst_shape_regressed)
        and hbm_ref_bytes is not None
        and hbm_cand_bytes is not None
        and float(hbm_ref_bytes) > 0.0
        and float(hbm_cand_bytes) > 0.0
    ):
        hbm_log2 = math.log2(float(hbm_ref_bytes) / float(hbm_cand_bytes))
        b_hbm = 0.25 * min(1.0, max(-0.5, hbm_log2))
    else:
        b_hbm = 0.0

    # Improvement-gated hardware hygiene bonus.
    b_hw = ((0.10 if int(n_spills) == 0 else 0.0) + (0.05 if bool(has_v4_ld) else 0.0)) if g_rel > 0.0 else 0.0

    r_refine = REWARD_PASS_BASE + g_speed + b_shape + b_hbm + b_hw
    r_final = apply_sign_safe_eff_multiplier(r_refine, m_eff)
    sdpg_gate = (
        compute_v7_sdpg_gate(advantage, g_rel, passed=True, is_ast_copy=False)
        if advantage is not None
        else bool(g_rel > 0.0)
    )
    return V7RefineRewardBreakdown(
        status="pass",
        r_refine=round(r_refine, 6),
        r_final=round(r_final, 6),
        m_eff=round(m_eff, 6),
        g_rel=round(g_rel, 6),
        median_d=round(median_d, 6),
        delta_noise=round(delta_noise, 6),
        w_abs=round(w_abs, 6),
        delta_base=round(delta_base, 6),
        rho_reg=round(rho_reg, 6),
        g_speed=round(g_speed, 6),
        b_shape=round(b_shape, 6),
        b_hbm=round(b_hbm, 6),
        b_hw=round(b_hw, 6),
        is_ast_copy=False,
        sdpg_gate=sdpg_gate,
    )
