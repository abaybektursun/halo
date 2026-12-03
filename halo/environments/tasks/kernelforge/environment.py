"""Multi-turn Triton GPU kernel synthesis environment with zygote verification and SDPG feedback.

Exposes AST gating, Strategist plan checks, L2-flushed 5-case profiling, and zero-ncu PTX diagnostics as native tools.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable
from typing import Any

from halo.config_validation import present, require_bool, require_callable, require_finite, require_int
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    EPISODE_SLICES_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tasks.kernelforge.search_space import (
    RewardBreakdown,
    TargetHardware,
    compute_roofline_reward,
    normalize_episode_objective,
    resolve_hardware_spec,
    validate_kernel_ast,
    validate_strategist_plan,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    CUDAZygotePool,
    cap_autotune_configs,
)
from halo.environments.tools.definitions import (
    NativeTool,
    NativeToolRegistry,
    ToolParameter,
)

logger = logging.getLogger(__name__)

_PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

KERNELFORGE_SYSTEM_PROMPT = """You are an expert GPU kernel engineer targeting Triton on NVIDIA Ada (SM89) and Hopper (SM90).

Implement `class ModelNew(nn.Module)` backed by `@triton.jit` kernel(s) that matches `Model` across arbitrary batch sizes, odd/unaligned leading shapes, heavy-tail outliers, and non-contiguous tensor strides while beating `torch.compile` latency.

Hardware rules:
- SM89 (L40S): 96 MiB L2, 100 KiB shared memory/SM, 1:64 FP64 throughput (keep hot accumulators in fp32/bf16).
- SM90 (H100): 50 MiB L2, `tl.dot` requires `BLOCK_M >= 64` to emit `wgmma.mma_async` (smaller falls back to `mma.sync`).
- Never place stride/hidden-dim alignment args (`H`, `D`, `stride_*`) or `BLOCK_*` in `do_not_specialize`; keep vocab/dynamic row sizes in `do_not_specialize` rather than `tl.constexpr`.
- Zero eager PyTorch fallbacks (`torch.matmul`, `F.softmax`, `.layer_norm`, `.rms_norm`, `@`) or host-CPU syncs (`.item()`, `.cpu()`, `.numpy()`).
- Keep `@triton.autotune` configs <= 4. Avoid unrolled `tl.static_range` loads with `num_stages >= 2` or extra `[R] int64` pointer vectors inside loops.

Use `validate_strategist_plan` and `check_kernel_ast` before `profile_kernel`, inspect `<privileged_compiler_feedback>`, and finalize with `submit_kernel`."""


def extract_python_source(text: str) -> str | None:
    """Extract the last fenced Python block (or raw kernel source) from a model response."""
    if not text:
        return None
    matches = _PYTHON_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip()
    if "class ModelNew" in text and "@triton.jit" in text:
        return text.strip()
    return None


def _parse_problem_spec(ctx: dict[str, Any], default_arch: TargetHardware) -> dict[str, Any]:
    spec: dict[str, Any] = {}
    ans = ctx.get(ANSWER_KEY)
    if isinstance(ans, dict):
        spec.update(ans)
    elif isinstance(ans, str) and ans.strip():
        stripped = ans.strip()
        if stripped.startswith("{"):
            try:
                loaded = json.loads(stripped)
                if isinstance(loaded, dict):
                    spec.update(loaded)
            except json.JSONDecodeError:
                pass
        if "reference_code" not in spec:
            spec["reference_code"] = ans

    for key in ("reference_code", "seed", "min_bytes_moved", "flops", "family", "bottleneck_class", "target_arch"):
        if key in ctx and ctx[key] is not None and (key not in spec or spec[key] is None):
            spec[key] = ctx[key]

    spec.setdefault("seed", 0)
    spec.setdefault("min_bytes_moved", 0)
    spec.setdefault("flops", 0)
    spec.setdefault("family", "custom")
    spec.setdefault("bottleneck_class", "memory_bound_fusion")
    spec["target_arch"] = resolve_hardware_spec(spec.get("target_arch") or default_arch).arch_key
    return spec


class KernelForgeEnvironment(NativeToolUseEnvironment):
    """Multi-turn Triton kernel optimization environment backed by CUDAZygotePool."""

    DEFAULT_MAX_TURNS = 6
    SHAPING_COMPONENTS = ("ast_gate", "silicon_hygiene")
    requires_answer = True
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(
        self,
        target_arch: str = "SM89",
        solve_speedup_threshold: float = 1.0,
        max_autotune_configs: int = 4,
        max_submissions: int = 2,
        l2_flush_mb: int = 160,
        eval_timeout_s: float = 25.0,
        warmup_iters: int = 4,
        bench_iters: int = 15,
        num_workers: int = 1,
        standby_workers: int = 1,
        strict_silicon_lessons: bool = True,
        allow_text_code_fallback: bool = True,
        verifier_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        system_prompt: str | None = None,
        **kwargs,
    ):
        require_callable(type(self).__name__, **present(verifier_fn=verifier_fn))
        require_finite(
            type(self).__name__,
            gt=0,
            solve_speedup_threshold=solve_speedup_threshold,
            eval_timeout_s=eval_timeout_s,
        )
        require_int(
            type(self).__name__,
            ge=1,
            max_autotune_configs=max_autotune_configs,
            max_submissions=max_submissions,
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
            num_workers=num_workers,
        )
        require_int(type(self).__name__, ge=128, l2_flush_mb=l2_flush_mb)
        require_int(type(self).__name__, ge=0, standby_workers=standby_workers)
        require_bool(
            type(self).__name__,
            strict_silicon_lessons=strict_silicon_lessons,
            allow_text_code_fallback=allow_text_code_fallback,
        )

        self.target_arch: TargetHardware = resolve_hardware_spec(target_arch).arch_key
        self.solve_speedup_threshold = float(solve_speedup_threshold)
        self.max_autotune_configs = int(max_autotune_configs)
        self.max_submissions = int(max_submissions)
        self.l2_flush_mb = int(l2_flush_mb)
        self.eval_timeout_s = float(eval_timeout_s)
        self.warmup_iters = int(warmup_iters)
        self.bench_iters = int(bench_iters)
        self.num_workers = int(num_workers)
        self.standby_workers = int(standby_workers)
        self.strict_silicon_lessons = strict_silicon_lessons
        self.allow_text_code_fallback = allow_text_code_fallback
        self._verifier_fn = verifier_fn

        self._pool_lock = threading.Lock()
        self._pool: CUDAZygotePool | None = None

        kwargs.setdefault("tool_success_reward", self.DEFAULT_TOOL_SUCCESS_REWARD)
        kwargs.setdefault("tool_error_penalty", self.DEFAULT_TOOL_ERROR_PENALTY)

        super().__init__(
            tool_registry=self._build_tools(),
            system_prompt=system_prompt or KERNELFORGE_SYSTEM_PROMPT,
            **kwargs,
        )

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        info = trajectory.info
        ver = info.get("submitted_verification") or {}
        rb = info.get("reward_breakdown") or {}
        metrics[SOLVE_RATE_KEY] = float(info.get(SOLVE_RATE_KEY, 0.0))
        metrics["outcome/ast_pass"] = 1.0 if ver.get("ast_passed") else 0.0
        metrics["outcome/correctness_pass"] = 1.0 if ver.get("correctness_passed") else 0.0
        metrics["outcome/fast_1_0"] = 1.0 if rb.get("fast_1_0") else 0.0
        metrics["outcome/fast_1_2"] = 1.0 if rb.get("fast_1_2") else 0.0
        metrics["outcome/fast_1_5"] = 1.0 if rb.get("fast_1_5") else 0.0
        metrics["outcome/speedup_vs_compile"] = float(rb.get("speedup_vs_compile", 0.0))
        metrics["episode/profile_calls"] = float(info.get("profile_calls", 0))
        metrics["episode/submit_calls"] = float(info.get("submit_calls", 0))
        return metrics

    def close(self) -> None:
        with self._pool_lock:
            if self._pool is not None:
                self._pool.close()
                self._pool = None
        super().close()

    def _build_tools(self) -> NativeToolRegistry:
        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name="validate_strategist_plan",
                description="Validate a StrategistPlan JSON spec against SM89/SM90 hardware and Silicon Lessons.",
                parameters=[
                    ToolParameter(
                        name="plan_json",
                        type="string",
                        description="JSON string following kernelforge.plan.v1 schema.",
                    )
                ],
                handler=self._tool_validate_plan,
            )
        )
        registry.register(
            NativeTool(
                name="check_kernel_ast",
                description="Run sub-ms AST safety/fallback checks and @triton.autotune bomb capper preview.",
                parameters=[
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Candidate Python source containing @triton.jit kernel(s) and ModelNew.",
                    )
                ],
                handler=self._tool_check_ast,
            )
        )
        registry.register(
            NativeTool(
                name="profile_kernel",
                description="Compile and benchmark ModelNew in an isolated CUDA worker across 5 parity cases and return <privileged_compiler_feedback>.",
                parameters=[
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Candidate Python source containing @triton.jit kernel(s) and ModelNew.",
                    )
                ],
                handler=self._tool_profile_kernel,
            )
        )
        registry.register(
            NativeTool(
                name="submit_kernel",
                description="Submit final Triton kernel for verification, L2-flushed speedup scoring, and grading.",
                parameters=[
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Final Python source containing @triton.jit kernel(s) and ModelNew.",
                    ),
                    ToolParameter(
                        name="plan_json",
                        type="string",
                        description="Optional StrategistPlan JSON attached to the final submission.",
                        required=False,
                    ),
                ],
                handler=self._tool_submit_kernel,
            )
        )
        return registry

    def _get_pool(self) -> CUDAZygotePool:
        with self._pool_lock:
            if self._pool is None:
                self._pool = CUDAZygotePool(
                    num_workers=self.num_workers,
                    standby_workers=self.standby_workers,
                    l2_flush_mb=self.l2_flush_mb,
                    eval_timeout_s=self.eval_timeout_s,
                )
            return self._pool

    def _evaluate_candidate(self, trajectory: Trajectory, code: str) -> dict[str, Any]:
        ctx = trajectory.info.get(CONTEXT_KEY) or {}
        spec = _parse_problem_spec(ctx, self.target_arch)
        ref_code = spec.get("reference_code")
        if not ref_code:
            raise ValueError(
                f"{type(self).__name__} has no reference_code in row context['answer'] or context['reference_code']"
            )

        cached = trajectory.info.get("_eval_cache") or {}
        if code in cached:
            return cached[code]

        arch = spec["target_arch"]
        ast_res = validate_kernel_ast(
            code,
            target_arch=arch,
            max_autotune_configs=self.max_autotune_configs,
            reject_autotune_bombs=False,
            strict_silicon_lessons=self.strict_silicon_lessons,
        )
        if not ast_res.passed:
            res = {
                "ast_passed": False,
                "ast_result": ast_res.to_dict(),
                "correctness_passed": False,
                "crashed": False,
                "privileged_feedback": (
                    f"<privileged_compiler_feedback arch={arch!r}>\n"
                    f"ast_gate: FAILED violations={ast_res.violations[:4]}\n"
                    "</privileged_compiler_feedback>"
                ),
            }
        elif self._verifier_fn is not None:
            capped_code, at_report = cap_autotune_configs(
                code,
                target_arch=arch,
                max_configs=self.max_autotune_configs,
            )
            res = dict(
                self._verifier_fn(
                    {
                        "reference_code": ref_code,
                        "candidate_code": capped_code,
                        "raw_candidate_code": code,
                        "seed": int(spec["seed"]),
                        "target_arch": arch,
                        "min_bytes_moved": int(spec["min_bytes_moved"]),
                        "flops": int(spec["flops"]),
                        "warmup_iters": self.warmup_iters,
                        "bench_iters": self.bench_iters,
                        "max_autotune_configs": self.max_autotune_configs,
                        "ast_result": ast_res.to_dict(),
                        "autotune_report": at_report.to_dict(),
                    }
                )
            )
            res.setdefault("ast_passed", True)
            res.setdefault("ast_result", ast_res.to_dict())
            res.setdefault("autotune_report", at_report.to_dict())
        else:
            res = self._get_pool().evaluate(
                reference_code=ref_code,
                candidate_code=code,
                seed=int(spec["seed"]),
                min_bytes_moved=int(spec["min_bytes_moved"]),
                flops=int(spec["flops"]),
                warmup_iters=self.warmup_iters,
                bench_iters=self.bench_iters,
                max_autotune_configs=self.max_autotune_configs,
                bypass_ast_gate=not self.strict_silicon_lessons,
            )

        trajectory.info.setdefault("_eval_cache", {})[code] = res
        return res

    def _compute_breakdown_from_result(self, ctx: dict[str, Any], ver: dict[str, Any]):
        spec = _parse_problem_spec(ctx, self.target_arch)
        if "reward_breakdown" in ver and isinstance(ver["reward_breakdown"], dict):
            return ver["reward_breakdown"]
        cand_ms = (ver.get("candidate_timing") or {}).get("median_ms")
        compile_ms = (ver.get("compile_timing") or {}).get("median_ms")
        eager_ms = (ver.get("eager_timing") or {}).get("median_ms")
        kernels_meta = ver.get("kernels_metadata") or []
        uses_dot = any(
            (km.get("ptx") or {}).get("wgmma_count", 0) > 0 or (km.get("ptx") or {}).get("mma_sync_count", 0) > 0
            for km in kernels_meta
        )
        n_spills = sum(int(km.get("n_spills", 0) or 0) for km in kernels_meta)
        local_ops = sum(
            int((km.get("ptx") or {}).get("st_local_count", 0) or 0)
            + int((km.get("ptx") or {}).get("ld_local_count", 0) or 0)
            for km in kernels_meta
        )
        vec_ratio = min((float((km.get("ptx") or {}).get("vec4_load_ratio", 0.0) or 0.0) for km in kernels_meta), default=0.0)
        has_wgmma = any((km.get("ptx") or {}).get("wgmma_count", 0) > 0 for km in kernels_meta)
        has_mma_sync = any((km.get("ptx") or {}).get("mma_sync_count", 0) > 0 for km in kernels_meta)
        return compute_roofline_reward(
            ast_passed=bool(ver.get("ast_passed", False)),
            correctness_passed=bool(ver.get("correctness_passed", False)),
            crashed_or_timed_out=bool(ver.get("crashed", False) or ver.get("timed_out", False)),
            has_nan_or_inf=bool(ver.get("has_nan_inf", False)),
            candidate_ms=cand_ms,
            compile_ms=compile_ms,
            eager_ms=eager_ms,
            min_bytes_moved=int(spec["min_bytes_moved"]),
            flops=int(spec["flops"]),
            target_arch=spec["target_arch"],
            n_spills=n_spills,
            local_mem_ops=local_ops,
            vec4_load_ratio=vec_ratio,
            uses_dot=uses_dot,
            has_wgmma=has_wgmma,
            has_mma_sync=has_mma_sync,
            privileged_feedback=str(ver.get("privileged_feedback", "")),
        ).to_dict()

    def _tool_validate_plan(self, plan_json: str) -> str:
        res = validate_strategist_plan(plan_json)
        return json.dumps(
            {
                "valid": res.valid,
                "errors": res.errors,
                "warnings": res.warnings,
                "estimated_shared_bytes": res.estimated_shared_bytes,
            }
        )

    def _tool_check_ast(self, code: str) -> str:
        trajectory = self.active_trajectory()
        ctx = (trajectory.info.get(CONTEXT_KEY) or {}) if trajectory is not None else {}
        arch = _parse_problem_spec(ctx, self.target_arch)["target_arch"]
        ast_res = validate_kernel_ast(
            code,
            target_arch=arch,
            max_autotune_configs=self.max_autotune_configs,
            reject_autotune_bombs=False,
            strict_silicon_lessons=self.strict_silicon_lessons,
        )
        capped_src, at_rep = cap_autotune_configs(code, target_arch=arch, max_configs=self.max_autotune_configs)
        return json.dumps(
            {
                **ast_res.to_dict(),
                "autotune_report": at_rep.to_dict(),
                "source_changed_by_capper": capped_src != code,
            }
        )

    def _tool_profile_kernel(self, code: str) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("profile_kernel called outside an active episode")
        trajectory.info["profile_calls"] = trajectory.info.get("profile_calls", 0) + 1
        res = self._evaluate_candidate(trajectory, code)
        trajectory.info["last_verification"] = res
        trajectory.info["privileged_feedback"] = res.get("privileged_feedback", "")
        return res.get("privileged_feedback", json.dumps(res))

    def _tool_submit_kernel(self, code: str, plan_json: str = "") -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("submit_kernel called outside an active episode")
        info = trajectory.info
        info["submit_calls"] = info.get("submit_calls", 0) + 1
        info["submitted_code"] = code
        if plan_json.strip():
            plan_res = validate_strategist_plan(plan_json)
            info["strategist_plan_valid"] = plan_res.valid
        res = self._evaluate_candidate(trajectory, code)
        ctx = info.get(CONTEXT_KEY) or {}
        rb = self._compute_breakdown_from_result(ctx, res)
        info["submitted_verification"] = res
        info["reward_breakdown"] = rb
        info["privileged_feedback"] = res.get("privileged_feedback", "")
        accepted = (
            bool(res.get("ast_passed"))
            and bool(res.get("correctness_passed"))
            and float(rb.get("speedup_vs_compile", 0.0)) >= self.solve_speedup_threshold
        )
        info["accepted_submission"] = accepted
        if accepted or info["submit_calls"] >= self.max_submissions:
            info[COMPLETED_KEY] = True
        return json.dumps(
            {
                "accepted": accepted,
                "ast_passed": bool(res.get("ast_passed")),
                "correctness_passed": bool(res.get("correctness_passed")),
                "speedup_vs_compile": rb.get("speedup_vs_compile", 0.0),
                "privileged_feedback": info["privileged_feedback"],
            }
        )

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        if outcome.done:
            return outcome
        if outcome.trajectory.info.get(COMPLETED_KEY):
            return outcome._replace(done=True)
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        info = trajectory.info
        # ``context`` on a finished step carries step args (such as ``tool_calls``), so merge reset context first.
        ctx = {**(info.get(CONTEXT_KEY) or {}), **(context or {})}
        spec = _parse_problem_spec(ctx, self.target_arch)
        info[EPISODE_SLICES_KEY] = {
            "arch": spec["target_arch"],
            "family": str(spec["family"]),
            "bottleneck": str(spec["bottleneck_class"]),
        }

        if self.objective_term is None or not info.get(COMPLETED_KEY):
            info[SOLVE_RATE_KEY] = 0.0
            return EpisodeGrade(0.0)

        ver = info.get("submitted_verification")
        if ver is None and self.allow_text_code_fallback:
            extracted = extract_python_source(info.get("final_response", ""))
            if extracted:
                info["submitted_code"] = extracted
                try:
                    ver = self._evaluate_candidate(trajectory, extracted)
                    info["submitted_verification"] = ver
                except Exception as exc:
                    info[EPISODE_INVALID_KEY] = True
                    info[EPISODE_INVALID_REASON_KEY] = f"KernelForge evaluator failed: {type(exc).__name__}: {exc}"
                    info[SOLVE_RATE_KEY] = 0.0
                    return EpisodeGrade(0.0)

        if ver is None:
            if ANSWER_KEY in ctx and ctx[ANSWER_KEY] is None:
                return self._null_answer_grade(trajectory)
            info[SOLVE_RATE_KEY] = 0.0
            return EpisodeGrade(0.0)

        rb_dict = info.get("reward_breakdown") or self._compute_breakdown_from_result(ctx, ver)
        info["reward_breakdown"] = rb_dict
        info["privileged_feedback"] = str(ver.get("privileged_feedback", info.get("privileged_feedback", "")))

        rb = RewardBreakdown(**rb_dict)
        objective = normalize_episode_objective(rb)
        solved = (
            rb.ast_passed
            and rb.correctness_passed
            and rb.speedup_vs_compile >= self.solve_speedup_threshold
        )
        info[SOLVE_RATE_KEY] = 1.0 if solved else 0.0

        ast_shaping = 0.0 if rb.ast_passed else -0.25
        hygiene_shaping = round(rb.vectorization_bonus + rb.wgmma_bonus - rb.spill_penalty, 4)
        return EpisodeGrade(objective, {"ast_gate": ast_shaping, "silicon_hygiene": hygiene_shaping})
