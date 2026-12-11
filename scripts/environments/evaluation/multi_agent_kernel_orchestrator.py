#!/usr/bin/env python
"""Multi-agent kernel optimization orchestrator, shared Pareto ledger, matched-budget tracker, and 6-arm comparator.

Implements:
  - `ParetoKernelLedger`: async-safe shared ledger across `M` parallel islands storing Pareto-non-dominated,
    AST-distinct verified kernels and deduplicated failed hypotheses with crossover brief rendering.
  - `BudgetSpec` & `BudgetTracker`: simultaneous hard caps (`wall_clock_cap_s`, `usd_cap`, `profile_cap`)
    tracking real wall-clock, Frontier API USD, and GPU time USD (`t_local_decode + t_verify`) identically across arms.
  - `ArchitectClient`: clean async interface with `OpenAIFrontierArchitect`, `LocalModelArchitect` (`$0` Frontier
    cost for `M4_multi_ft_self`), and deterministic `DryRunArchitect`.
  - Orchestrators on top of `LongHorizonKernelForgeEnvironment` + Halo `play_episode`:
      * `run_single_agent_episode` (`M1`, `M2`, `M3`)
      * `run_team_episode` (Topology A: Engineer + budgeted `consult_architect` + Profiler Critic)
      * `run_parallel_islands_episode` (Topology B: `M=4` concurrent islands via `asyncio.gather`, distinct Turn-0
        algorithmic priors, shared `ParetoKernelLedger`, barrier crossover every `sync_interval_turns=3`, hard budget stops)
  - 6-arm ablation definitions (`ABLATION_ARMS`) & statistical comparator (`compare_multi_agent_arms`) with
    survivorship-free `effective_geomean_speedup_all`, `pass_weighted_geomean`, `fast@1.0/1.2/1.5`,
    `r0_to_best_gain`, anytime Pareto curves, exact two-sided McNemar p-values, paired bootstrap 95% CIs,
    and Markdown summary tables.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import random
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from halo.environments.episodes.reasoning_effort import EpisodeEffort, bind_episode_effort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import TurnGeneration, play_episode
from halo.environments.tasks.kernelforge.v7_reward import normalized_code_ast_hash
from halo.inference.openai_client import build_openai_client, chat_completion
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    MatchedBudgetSpec,
    resolve_frontier_pricing,
)
from scripts.environments.evaluation.kernelforge_long_horizon import (
    CandidateStore,
    LongHorizonKernelForgeEnvironment,
    _extract_telemetry_from_ver,
    _normalize_error_key,
    compute_long_horizon_metrics,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ABLATION_ARMS",
    "AblationArmSpec",
    "ArchitectClient",
    "ArchitectResponse",
    "BudgetSpec",
    "BudgetTracker",
    "DryRunArchitect",
    "FAST_BUDGET",
    "ISLAND_PRIORS",
    "LONG_HORIZON_BUDGET",
    "LocalModelArchitect",
    "MultiAgentEpisodeResult",
    "OpenAIFrontierArchitect",
    "ParetoKernelLedger",
    "SharedKernelEntry",
    "compare_multi_agent_arms",
    "exact_mcnemar_p_value",
    "paired_bootstrap_ci",
    "run_parallel_islands_episode",
    "run_single_agent_episode",
    "run_team_episode",
]

RequestTurnFn = Callable[[list[dict[str, Any]], RolloutConfig, EpisodeEffort], Awaitable[TurnGeneration]]


class _BudgetExhaustedStop(Exception):
    """Internal control-flow signal halting an episode cleanly when a hard budget cap is hit."""


# ---------------------------------------------------------------------------
# 1. Shared ParetoKernelLedger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SharedKernelEntry:
    """Verified, AST-distinct kernel stored inside the cross-island `ParetoKernelLedger`."""

    entry_id: str
    island_id: str
    candidate_id: str
    code: str
    ast_hash: str
    speedup_vs_compile: float
    spills: int = 0
    regs: int = 0
    smem_bytes: int = 0
    vec4_load_ratio: float | None = None
    has_tcgen05: bool = False
    has_wgmma: bool = False
    has_tma_tensor: bool = False
    loop_cvt_count: int = 0
    hbm_bytes_saved: int = 0
    kernel_ms: float | None = None
    ref_ms: float | None = None
    diagnostics_bullets: tuple[str, ...] = ()
    turn_idx: int = 0
    elapsed_wall_s: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "island_id": self.island_id,
            "candidate_id": self.candidate_id,
            "ast_hash": self.ast_hash[:12],
            "speedup_vs_compile": round(float(self.speedup_vs_compile), 4),
            "spills": int(self.spills),
            "regs": int(self.regs),
            "smem_bytes": int(self.smem_bytes),
            "vec4_load_ratio": round(float(self.vec4_load_ratio), 3) if self.vec4_load_ratio is not None else None,
            "has_tcgen05": bool(self.has_tcgen05),
            "has_wgmma": bool(self.has_wgmma),
            "has_tma_tensor": bool(self.has_tma_tensor),
            "loop_cvt_count": int(self.loop_cvt_count),
            "hbm_bytes_saved": int(self.hbm_bytes_saved),
            "kernel_ms": round(float(self.kernel_ms), 4) if self.kernel_ms is not None else None,
            "turn_idx": int(self.turn_idx),
            "elapsed_wall_s": round(float(self.elapsed_wall_s), 3),
        }


def _entry_dominates(a: SharedKernelEntry, b: SharedKernelEntry) -> bool:
    """Return True if `a` strictly Pareto-dominates `b` on `(speedup_vs_compile, -spills, hbm_bytes_saved)`."""
    a_vec = (float(a.speedup_vs_compile), -int(a.spills), int(a.hbm_bytes_saved))
    b_vec = (float(b.speedup_vs_compile), -int(b.spills), int(b.hbm_bytes_saved))
    return all(x >= y for x, y in zip(a_vec, b_vec, strict=True)) and any(
        x > y for x, y in zip(a_vec, b_vec, strict=True)
    )


class ParetoKernelLedger:
    """Async-safe shared kernel ledger across `M` parallel islands.

    Retains Pareto-non-dominated, AST-distinct verified kernels and deduplicated failed hypotheses.
    """

    def __init__(self) -> None:
        self._async_lock = asyncio.Lock()
        self._thread_lock = threading.Lock()
        self._by_ast_hash: dict[str, SharedKernelEntry] = {}
        self._failed_hypotheses: dict[str, dict[str, Any]] = {}
        self._seq = 0

    def _add_candidate_unlocked(
        self,
        *,
        island_id: str,
        candidate_id: str,
        code: str,
        speedup_vs_compile: float,
        spills: int = 0,
        regs: int = 0,
        smem_bytes: int = 0,
        vec4_load_ratio: float | None = None,
        has_tcgen05: bool = False,
        has_wgmma: bool = False,
        has_tma_tensor: bool = False,
        loop_cvt_count: int = 0,
        hbm_bytes_saved: int = 0,
        kernel_ms: float | None = None,
        ref_ms: float | None = None,
        diagnostics_bullets: Sequence[str] = (),
        turn_idx: int = 0,
        elapsed_wall_s: float = 0.0,
        ast_hash: str | None = None,
    ) -> tuple[bool, SharedKernelEntry]:
        h = ast_hash or normalized_code_ast_hash(code)
        existing = self._by_ast_hash.get(h)
        if existing is not None:
            if float(speedup_vs_compile) <= existing.speedup_vs_compile:
                return False, existing
            updated = SharedKernelEntry(
                entry_id=existing.entry_id,
                island_id=str(island_id),
                candidate_id=str(candidate_id),
                code=code,
                ast_hash=h,
                speedup_vs_compile=float(speedup_vs_compile),
                spills=int(spills),
                regs=int(regs),
                smem_bytes=int(smem_bytes),
                vec4_load_ratio=vec4_load_ratio,
                has_tcgen05=bool(has_tcgen05),
                has_wgmma=bool(has_wgmma),
                has_tma_tensor=bool(has_tma_tensor),
                loop_cvt_count=int(loop_cvt_count),
                hbm_bytes_saved=int(hbm_bytes_saved),
                kernel_ms=kernel_ms,
                ref_ms=ref_ms,
                diagnostics_bullets=tuple(diagnostics_bullets),
                turn_idx=int(turn_idx),
                elapsed_wall_s=float(elapsed_wall_s),
            )
            self._by_ast_hash[h] = updated
            return True, updated

        entry = SharedKernelEntry(
            entry_id=f"shared_{self._seq}",
            island_id=str(island_id),
            candidate_id=str(candidate_id),
            code=code,
            ast_hash=h,
            speedup_vs_compile=float(speedup_vs_compile),
            spills=int(spills),
            regs=int(regs),
            smem_bytes=int(smem_bytes),
            vec4_load_ratio=vec4_load_ratio,
            has_tcgen05=bool(has_tcgen05),
            has_wgmma=bool(has_wgmma),
            has_tma_tensor=bool(has_tma_tensor),
            loop_cvt_count=int(loop_cvt_count),
            hbm_bytes_saved=int(hbm_bytes_saved),
            kernel_ms=kernel_ms,
            ref_ms=ref_ms,
            diagnostics_bullets=tuple(diagnostics_bullets),
            turn_idx=int(turn_idx),
            elapsed_wall_s=float(elapsed_wall_s),
        )
        self._seq += 1
        self._by_ast_hash[h] = entry
        return True, entry

    def add_candidate_sync(self, **kwargs: Any) -> tuple[bool, SharedKernelEntry]:
        with self._thread_lock:
            return self._add_candidate_unlocked(**kwargs)

    async def add_candidate(self, **kwargs: Any) -> tuple[bool, SharedKernelEntry]:
        async with self._async_lock:
            with self._thread_lock:
                return self._add_candidate_unlocked(**kwargs)

    def add_failed_hypothesis_sync(
        self,
        *,
        island_id: str,
        error_summary: str,
        candidate_id: str = "",
    ) -> None:
        clean = (error_summary or "").strip()
        if not clean:
            return
        key = _normalize_error_key(clean)
        with self._thread_lock:
            item = self._failed_hypotheses.get(key)
            if item is None:
                self._failed_hypotheses[key] = {
                    "summary": clean[:140],
                    "count": 1,
                    "islands": [str(island_id)],
                    "last_candidate_id": str(candidate_id),
                }
            else:
                item["count"] = int(item["count"]) + 1
                if str(island_id) not in item["islands"]:
                    item["islands"].append(str(island_id))
                item["last_candidate_id"] = str(candidate_id)

    async def add_failed_hypothesis(
        self,
        *,
        island_id: str,
        error_summary: str,
        candidate_id: str = "",
    ) -> None:
        async with self._async_lock:
            self.add_failed_hypothesis_sync(
                island_id=island_id,
                error_summary=error_summary,
                candidate_id=candidate_id,
            )

    def all_entries(self) -> list[SharedKernelEntry]:
        with self._thread_lock:
            entries = list(self._by_ast_hash.values())
        entries.sort(key=lambda e: (e.speedup_vs_compile, -e.spills, e.hbm_bytes_saved), reverse=True)
        return entries

    def pareto_frontier(self) -> list[SharedKernelEntry]:
        """Return Pareto-non-dominated AST-distinct verified entries sorted by speedup descending."""
        entries = self.all_entries()
        if not entries:
            return []
        frontier = [e for e in entries if not any(_entry_dominates(other, e) for other in entries if other is not e)]
        frontier.sort(key=lambda e: (e.speedup_vs_compile, -e.spills, e.hbm_bytes_saved), reverse=True)
        return frontier

    def best_overall(self) -> SharedKernelEntry | None:
        entries = self.all_entries()
        return entries[0] if entries else None

    def island_best(self, island_id: str) -> SharedKernelEntry | None:
        own = [e for e in self.all_entries() if e.island_id == str(island_id)]
        return own[0] if own else None

    def failed_hypotheses(self, limit: int = 8) -> list[dict[str, Any]]:
        with self._thread_lock:
            items = [dict(v) for v in self._failed_hypotheses.values()]
        items.sort(key=lambda d: int(d["count"]), reverse=True)
        return items[:limit]

    def format_crossover_brief(
        self,
        island_id: str | int,
        *,
        max_entries: int = 3,
        include_leader_code: bool = True,
        max_code_chars: int = 2400,
    ) -> str:
        """Render a compact cross-island `<crossover_brief>` highlighting Pareto leaders and shared failures."""
        iid = str(island_id)
        frontier = self.pareto_frontier()
        peer_first = [e for e in frontier if e.island_id != iid] + [e for e in frontier if e.island_id == iid]
        chosen = peer_first[:max_entries]
        own_best = self.island_best(iid)
        global_best = self.best_overall()

        lines: list[str] = [
            (
                f'<crossover_brief target_island="{iid}" '
                f'own_best_speedup="{own_best.speedup_vs_compile if own_best else 0.0:.3f}x" '
                f'global_best_speedup="{global_best.speedup_vs_compile if global_best else 0.0:.3f}x" '
                f'pareto_size="{len(frontier)}">'
            ),
            "<pareto_leaders>",
        ]
        if not chosen:
            lines.append("  (no verified kernels across islands yet)")
        else:
            lines.append("  entry | island | spd | spills | regs | vec4 | tc | cvt | hbm_saved")
            for e in chosen:
                v4_s = f"{e.vec4_load_ratio:.2f}" if e.vec4_load_ratio is not None else "-"
                tc_s = "tcgen05" if e.has_tcgen05 else ("wgmma" if e.has_wgmma else "-")
                lines.append(
                    f"  {e.entry_id} | {e.island_id} | {e.speedup_vs_compile:.3f}x | {e.spills} | "
                    f"{e.regs} | {v4_s} | {tc_s} | {e.loop_cvt_count} | {e.hbm_bytes_saved}B"
                )
        lines.append("</pareto_leaders>")

        if include_leader_code and global_best is not None and global_best.island_id != iid:
            snippet = global_best.code.strip()
            if len(snippet) > max_code_chars:
                snippet = snippet[:max_code_chars] + "\n# ...[truncated]"
            lines.append(
                f'<leader_kernel source_island="{global_best.island_id}" '
                f'speedup="{global_best.speedup_vs_compile:.3f}x">\n'
                f"```python\n{snippet}\n```\n</leader_kernel>"
            )

        fails = self.failed_hypotheses(5)
        lines.append("<shared_failed_hypotheses>")
        if not fails:
            lines.append("  (none)")
        else:
            for f in fails:
                lines.append(f"  - [{f['count']}x, islands={','.join(f['islands'])}] {f['summary']}")
        lines.append("</shared_failed_hypotheses>")
        lines.append("</crossover_brief>")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Simultaneous Matched-Budget Spec & Thread/Async-Safe BudgetTracker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetSpec:
    """Simultaneous hard budget caps shared identically across single-agent and multi-agent arms."""

    wall_clock_cap_s: float = 300.0
    usd_cap: float = 0.70
    profile_cap: int = 16
    frontier_in_uncached_per_mtok_usd: float = 3.0
    frontier_in_cached_per_mtok_usd: float = 0.30
    frontier_out_per_mtok_usd: float = 15.0
    gpu_hourly_usd: float = 4.54
    target_arch: str = "SM100"

    def __post_init__(self) -> None:
        if self.wall_clock_cap_s <= 0.0:
            raise ValueError(f"wall_clock_cap_s must be > 0, got {self.wall_clock_cap_s}")
        if self.usd_cap <= 0.0:
            raise ValueError(f"usd_cap must be > 0, got {self.usd_cap}")
        if self.profile_cap < 1:
            raise ValueError(f"profile_cap must be >= 1, got {self.profile_cap}")

    @classmethod
    def for_frontier_model(
        cls,
        model: str,
        *,
        wall_clock_cap_s: float = 300.0,
        usd_cap: float = 0.70,
        profile_cap: int = 16,
        gpu_hourly_usd: float = 4.54,
        target_arch: str = "SM100",
    ) -> BudgetSpec:
        preset = resolve_frontier_pricing(model)
        in_unc = preset[0] if preset is not None else cls.frontier_in_uncached_per_mtok_usd
        in_cac = preset[1] if preset is not None else cls.frontier_in_cached_per_mtok_usd
        out_p = preset[2] if preset is not None else cls.frontier_out_per_mtok_usd
        return cls(
            wall_clock_cap_s=float(wall_clock_cap_s),
            usd_cap=float(usd_cap),
            profile_cap=int(profile_cap),
            frontier_in_uncached_per_mtok_usd=float(in_unc),
            frontier_in_cached_per_mtok_usd=float(in_cac),
            frontier_out_per_mtok_usd=float(out_p),
            gpu_hourly_usd=float(gpu_hourly_usd),
            target_arch=target_arch,
        )

    def to_matched_budget_spec(self) -> MatchedBudgetSpec:
        return MatchedBudgetSpec(
            max_wall_clock_s=self.wall_clock_cap_s,
            max_total_usd=self.usd_cap,
            frontier_in_uncached_per_mtok_usd=self.frontier_in_uncached_per_mtok_usd,
            frontier_in_cached_per_mtok_usd=self.frontier_in_cached_per_mtok_usd,
            frontier_out_per_mtok_usd=self.frontier_out_per_mtok_usd,
            gpu_hourly_usd=self.gpu_hourly_usd,
            target_arch=self.target_arch,
        )

    def compute_api_usd(self, *, in_uncached: int, in_cached: int, out_tokens: int) -> float:
        return (
            (max(0, int(in_uncached)) / 1e6) * self.frontier_in_uncached_per_mtok_usd
            + (max(0, int(in_cached)) / 1e6) * self.frontier_in_cached_per_mtok_usd
            + (max(0, int(out_tokens)) / 1e6) * self.frontier_out_per_mtok_usd
        )

    def compute_gpu_usd(self, gpu_seconds: float) -> float:
        return (max(0.0, float(gpu_seconds)) / 3600.0) * self.gpu_hourly_usd

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


FAST_BUDGET = BudgetSpec(wall_clock_cap_s=300.0, usd_cap=0.70, profile_cap=16)
LONG_HORIZON_BUDGET = BudgetSpec(wall_clock_cap_s=900.0, usd_cap=2.00, profile_cap=32)


class BudgetTracker:
    """Thread-safe / async-safe tracker enforcing simultaneous wall-clock, USD, and profile hard caps.

    Bills shared-GPU USD against deduplicated wall-clock GPU occupancy (union of active local-decode and
    verification intervals) rather than summing overlapping concurrent island durations, while retaining
    ``summed_island_decode_s`` and ``summed_verify_s`` for throughput telemetry.
    """

    def __init__(
        self,
        spec: BudgetSpec,
        *,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.spec = spec
        self._clock = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._start_time = float(self._clock())
        self.frontier_in_uncached_tokens: int = 0
        self.frontier_in_cached_tokens: int = 0
        self.frontier_out_tokens: int = 0
        self.local_decode_s: float = 0.0
        self.summed_island_decode_s: float = 0.0
        self.verify_s: float = 0.0
        self.summed_verify_s: float = 0.0
        self.peak_concurrent_gpu_ops: int = 0
        self._active_gpu_ops: int = 0
        self._active_decode_ops: int = 0
        self._active_verify_ops: int = 0
        self._gpu_span_start: float | None = None
        self._decode_span_start: float | None = None
        self._verify_span_start: float | None = None
        self._completed_gpu_wall_s: float = 0.0
        self._completed_decode_wall_s: float = 0.0
        self._completed_verify_wall_s: float = 0.0
        self._manual_gpu_s: float = 0.0
        self._manual_decode_s: float = 0.0
        self._manual_verify_s: float = 0.0
        self.profiles_used: int = 0
        self.architect_calls: int = 0
        self.anytime_events: list[dict[str, Any]] = []
        self._best_speedup_so_far: float = 0.0

    def _shared_decode_wall_s_unlocked(self, now: float) -> float:
        in_flight = (
            max(0.0, now - self._decode_span_start)
            if self._active_decode_ops > 0 and self._decode_span_start is not None
            else 0.0
        )
        return self._completed_decode_wall_s + in_flight + self._manual_decode_s

    def _shared_verify_wall_s_unlocked(self, now: float) -> float:
        in_flight = (
            max(0.0, now - self._verify_span_start)
            if self._active_verify_ops > 0 and self._verify_span_start is not None
            else 0.0
        )
        return self._completed_verify_wall_s + in_flight + self._manual_verify_s

    def _shared_gpu_wall_s_unlocked(self, now: float) -> float:
        in_flight = (
            max(0.0, now - self._gpu_span_start)
            if self._active_gpu_ops > 0 and self._gpu_span_start is not None
            else 0.0
        )
        return self._completed_gpu_wall_s + in_flight + self._manual_gpu_s

    def shared_gpu_wall_s(self) -> float:
        """Return deduplicated shared-GPU wall-clock seconds billed toward ``gpu_usd``."""
        with self._lock:
            return self._shared_gpu_wall_s_unlocked(float(self._clock()))

    def elapsed_wall_s(self) -> float:
        return max(0.0, float(self._clock()) - self._start_time)

    def frontier_api_usd(self) -> float:
        with self._lock:
            return self.spec.compute_api_usd(
                in_uncached=self.frontier_in_uncached_tokens,
                in_cached=self.frontier_in_cached_tokens,
                out_tokens=self.frontier_out_tokens,
            )

    def gpu_usd(self) -> float:
        with self._lock:
            now = float(self._clock())
            return self.spec.compute_gpu_usd(self._shared_gpu_wall_s_unlocked(now))

    def total_usd(self) -> float:
        with self._lock:
            now = float(self._clock())
            api = self.spec.compute_api_usd(
                in_uncached=self.frontier_in_uncached_tokens,
                in_cached=self.frontier_in_cached_tokens,
                out_tokens=self.frontier_out_tokens,
            )
            gpu = self.spec.compute_gpu_usd(self._shared_gpu_wall_s_unlocked(now))
            return api + gpu

    def profiles_remaining(self) -> int:
        with self._lock:
            return max(0, int(self.spec.profile_cap) - int(self.profiles_used))

    def _exhaustion_reason_unlocked(self) -> str | None:
        now = float(self._clock())
        elapsed = max(0.0, now - self._start_time)
        if elapsed >= self.spec.wall_clock_cap_s:
            return "wall_clock_cap"
        api = self.spec.compute_api_usd(
            in_uncached=self.frontier_in_uncached_tokens,
            in_cached=self.frontier_in_cached_tokens,
            out_tokens=self.frontier_out_tokens,
        )
        gpu = self.spec.compute_gpu_usd(self._shared_gpu_wall_s_unlocked(now))
        if (api + gpu) >= self.spec.usd_cap:
            return "usd_cap"
        if self.profiles_used >= self.spec.profile_cap:
            return "profile_cap"
        return None

    def exhaustion_reason(self) -> str | None:
        with self._lock:
            return self._exhaustion_reason_unlocked()

    def is_exhausted(self) -> bool:
        return self.exhaustion_reason() is not None

    def record_frontier_usage(
        self,
        *,
        in_uncached: int = 0,
        in_cached: int = 0,
        out_tokens: int = 0,
    ) -> None:
        with self._lock:
            self.frontier_in_uncached_tokens += max(0, int(in_uncached))
            self.frontier_in_cached_tokens += max(0, int(in_cached))
            self.frontier_out_tokens += max(0, int(out_tokens))

    @contextlib.contextmanager
    def track_local_decode(self) -> Iterator[None]:
        """Track a local-GPU decode call, deduplicating overlapping concurrent island spans."""
        with self._lock:
            start = float(self._clock())
            if self._active_gpu_ops == 0:
                self._gpu_span_start = start
            self._active_gpu_ops += 1
            if self._active_gpu_ops > self.peak_concurrent_gpu_ops:
                self.peak_concurrent_gpu_ops = self._active_gpu_ops
            if self._active_decode_ops == 0:
                self._decode_span_start = start
            self._active_decode_ops += 1
        try:
            yield
        finally:
            with self._lock:
                end = float(self._clock())
                self.summed_island_decode_s += max(0.0, end - start)
                self._active_decode_ops = max(0, self._active_decode_ops - 1)
                if self._active_decode_ops == 0 and self._decode_span_start is not None:
                    self._completed_decode_wall_s += max(0.0, end - self._decode_span_start)
                    self._decode_span_start = None
                self._active_gpu_ops = max(0, self._active_gpu_ops - 1)
                if self._active_gpu_ops == 0 and self._gpu_span_start is not None:
                    self._completed_gpu_wall_s += max(0.0, end - self._gpu_span_start)
                    self._gpu_span_start = None
                self.local_decode_s = self._shared_decode_wall_s_unlocked(end)

    @contextlib.contextmanager
    def track_verify(self) -> Iterator[None]:
        """Track a local-GPU verification/profiling call, deduplicating overlapping GPU spans."""
        with self._lock:
            start = float(self._clock())
            if self._active_gpu_ops == 0:
                self._gpu_span_start = start
            self._active_gpu_ops += 1
            if self._active_gpu_ops > self.peak_concurrent_gpu_ops:
                self.peak_concurrent_gpu_ops = self._active_gpu_ops
            if self._active_verify_ops == 0:
                self._verify_span_start = start
            self._active_verify_ops += 1
        try:
            yield
        finally:
            with self._lock:
                end = float(self._clock())
                self.summed_verify_s += max(0.0, end - start)
                self._active_verify_ops = max(0, self._active_verify_ops - 1)
                if self._active_verify_ops == 0 and self._verify_span_start is not None:
                    self._completed_verify_wall_s += max(0.0, end - self._verify_span_start)
                    self._verify_span_start = None
                self._active_gpu_ops = max(0, self._active_gpu_ops - 1)
                if self._active_gpu_ops == 0 and self._gpu_span_start is not None:
                    self._completed_gpu_wall_s += max(0.0, end - self._gpu_span_start)
                    self._gpu_span_start = None
                self.verify_s = self._shared_verify_wall_s_unlocked(end)

    def record_gpu_time(
        self,
        *,
        local_decode_s: float = 0.0,
        verify_s: float = 0.0,
        active_concurrent_islands: int | None = None,
    ) -> None:
        raw_decode = max(0.0, float(local_decode_s))
        raw_verify = max(0.0, float(verify_s))
        with self._lock:
            self.summed_island_decode_s += raw_decode
            self.summed_verify_s += raw_verify
            if active_concurrent_islands is not None:
                denom = max(1, int(active_concurrent_islands))
                if denom > self.peak_concurrent_gpu_ops:
                    self.peak_concurrent_gpu_ops = denom
            elif self._active_gpu_ops > 0:
                denom = self._active_gpu_ops + 1
            else:
                denom = 1
            billed_decode = raw_decode / denom
            billed_verify = raw_verify / denom
            self._manual_decode_s += billed_decode
            self._manual_verify_s += billed_verify
            self._manual_gpu_s += billed_decode + billed_verify
            now = float(self._clock())
            self.local_decode_s = self._shared_decode_wall_s_unlocked(now)
            self.verify_s = self._shared_verify_wall_s_unlocked(now)

    def record_architect_call(self) -> None:
        with self._lock:
            self.architect_calls += 1

    def can_profile(self) -> bool:
        """Return True if another verification/profile slot is within all simultaneous budget caps."""
        with self._lock:
            return self._exhaustion_reason_unlocked() is None

    def try_consume_profile(self) -> bool:
        """Atomically check all caps and reserve 1 profile slot if still within budget."""
        with self._lock:
            if self._exhaustion_reason_unlocked() is not None:
                return False
            self.profiles_used += 1
            return True

    def record_anytime_event(
        self,
        *,
        speedup: float,
        passed: bool,
        candidate_id: str,
        island_id: str = "single",
        hbm_bytes_saved: int = 0,
        turn_idx: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            now = float(self._clock())
            elapsed = max(0.0, now - self._start_time)
            api = self.spec.compute_api_usd(
                in_uncached=self.frontier_in_uncached_tokens,
                in_cached=self.frontier_in_cached_tokens,
                out_tokens=self.frontier_out_tokens,
            )
            gpu = self.spec.compute_gpu_usd(self._shared_gpu_wall_s_unlocked(now))
            if passed and float(speedup) > self._best_speedup_so_far:
                self._best_speedup_so_far = float(speedup)
            ev = {
                "turn": int(turn_idx) if turn_idx is not None else 0,
                "elapsed_wall_s": round(elapsed, 4),
                "elapsed_wall_min": round(elapsed / 60.0, 5),
                "total_usd": round(api + gpu, 6),
                "profiles_used": int(self.profiles_used),
                "passed": bool(passed),
                "speedup": round(float(speedup), 5) if passed else 0.0,
                "best_speedup_so_far": round(float(self._best_speedup_so_far), 5),
                "hbm_bytes_saved": int(hbm_bytes_saved),
                "candidate_id": str(candidate_id),
                "island_id": str(island_id),
            }
            self.anytime_events.append(ev)
            return ev

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = float(self._clock())
            elapsed = max(0.0, now - self._start_time)
            api = self.spec.compute_api_usd(
                in_uncached=self.frontier_in_uncached_tokens,
                in_cached=self.frontier_in_cached_tokens,
                out_tokens=self.frontier_out_tokens,
            )
            shared_decode_s = self._shared_decode_wall_s_unlocked(now)
            shared_verify_s = self._shared_verify_wall_s_unlocked(now)
            shared_gpu_s = self._shared_gpu_wall_s_unlocked(now)
            gpu = self.spec.compute_gpu_usd(shared_gpu_s)
            return {
                "elapsed_wall_s": round(elapsed, 4),
                "wall_clock_cap_s": self.spec.wall_clock_cap_s,
                "frontier_api_usd": round(api, 6),
                "gpu_usd": round(gpu, 6),
                "total_usd": round(api + gpu, 6),
                "usd_cap": self.spec.usd_cap,
                "profiles_used": int(self.profiles_used),
                "profile_cap": int(self.spec.profile_cap),
                "architect_calls": int(self.architect_calls),
                "frontier_in_uncached_tokens": int(self.frontier_in_uncached_tokens),
                "frontier_in_cached_tokens": int(self.frontier_in_cached_tokens),
                "frontier_out_tokens": int(self.frontier_out_tokens),
                "local_decode_s": round(shared_decode_s, 4),
                "summed_island_decode_s": round(self.summed_island_decode_s, 4),
                "shared_gpu_wall_s": round(shared_gpu_s, 4),
                "verify_s": round(shared_verify_s, 4),
                "summed_verify_s": round(self.summed_verify_s, 4),
                "peak_concurrent_gpu_ops": int(self.peak_concurrent_gpu_ops),
                "exhaustion_reason": self._exhaustion_reason_unlocked(),
            }


# ---------------------------------------------------------------------------
# 3. ArchitectClient Hierarchy (OpenAI Frontier / Local Inkling / DryRun)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchitectResponse:
    """Structured advice returned by an `ArchitectClient` along with exact token/time billing."""

    advice: str
    in_uncached_tokens: int = 0
    in_cached_tokens: int = 0
    out_tokens: int = 0
    local_decode_s: float = 0.0
    model_name: str = ""
    raw_payload: dict[str, Any] = field(default_factory=dict)


class ArchitectClient(ABC):
    """Async interface for both `consult_architect` and Topology B Crossover Supervisor."""

    @abstractmethod
    async def consult(self, request: Mapping[str, Any]) -> ArchitectResponse:
        """Answer an engineer's targeted `consult_architect` question."""

    @abstractmethod
    async def synthesize_crossover(
        self,
        *,
        task_id: str,
        target_arch: str,
        ledger_brief: str,
        stagnant_islands: Sequence[str],
        island_summaries: Mapping[str, Mapping[str, Any]],
    ) -> tuple[dict[str, str], ArchitectResponse]:
        """Produce targeted crossover directives `{island_id: directive}` for stagnant islands."""


class OpenAIFrontierArchitect(ArchitectClient):
    """OpenAI-compatible Frontier Architect (`Fable 5.2`, `Neon`, `claude_code_openai_bridge`, etc.)."""

    SYSTEM_PROMPT = (
        "You are a principal NVIDIA GPU Kernel Architect advising Triton kernel engineers targeting Blackwell "
        "(SM100/SM103) and Hopper (SM90). Reply concisely with concrete algorithmic, tiling, memory-layout, "
        "vectorization (`ld.global.v4`), Tensor Core (`tcgen05.mma`/`wgmma`), TMA, and zero-spill prescriptions."
    )

    def __init__(
        self,
        *,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self._client = client
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = build_openai_client(base_url=self.base_url, api_key=self.api_key)
        return self._client

    async def _complete(self, user_prompt: str) -> ArchitectResponse:
        client = self._get_client()
        completion = await chat_completion(
            client,
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            timeout=self.timeout,
        )
        dumped = completion.model_dump() if hasattr(completion, "model_dump") else dict(completion)
        choices = dumped.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        content = str(msg.get("content") or "").strip()
        usage = dumped.get("usage") or {}
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_toks = int(prompt_details.get("cached_tokens") or usage.get("cached_tokens") or 0)
        uncached_toks = max(0, prompt_toks - cached_toks)
        comp_toks = int(usage.get("completion_tokens") or 0)
        return ArchitectResponse(
            advice=content,
            in_uncached_tokens=uncached_toks,
            in_cached_tokens=cached_toks,
            out_tokens=comp_toks,
            model_name=self.model,
            raw_payload=dumped,
        )

    async def consult(self, request: Mapping[str, Any]) -> ArchitectResponse:
        prompt = (
            f"Mode: {request.get('mode', 'plan')}\n"
            f"Target: {request.get('task_id')} on {request.get('target_arch')} ({request.get('bottleneck_class')})\n"
            f"Question: {request.get('question')}\n\n"
            f"{request.get('experiment_ledger', '')}\n\n"
            f"Candidates:\n{json.dumps(request.get('candidates', []), default=str)[:6000]}"
        )
        return await self._complete(prompt)

    async def synthesize_crossover(
        self,
        *,
        task_id: str,
        target_arch: str,
        ledger_brief: str,
        stagnant_islands: Sequence[str],
        island_summaries: Mapping[str, Mapping[str, Any]],
    ) -> tuple[dict[str, str], ArchitectResponse]:
        prompt = (
            f"Crossover Supervision for {task_id} on {target_arch}.\n"
            f"Stagnant islands: {list(stagnant_islands)}\n"
            f"Island states:\n{json.dumps(dict(island_summaries), default=str)}\n\n"
            f"{ledger_brief}\n\n"
            "Return JSON object mapping each stagnant island_id to a concise (<80 word) concrete mutation directive "
            "fusing the leader's winning technique with a distinct optimization."
        )
        resp = await self._complete(prompt)
        directives: dict[str, str] = {}
        try:
            parsed = json.loads(resp.advice)
            if isinstance(parsed, dict):
                for iid in stagnant_islands:
                    if iid in parsed and str(parsed[iid]).strip():
                        directives[iid] = str(parsed[iid]).strip()
        except Exception:
            pass
        for iid in stagnant_islands:
            directives.setdefault(iid, resp.advice or "Adopt leader layout and eliminate spills / scalar loads.")
        return directives, resp


class LocalModelArchitect(ArchitectClient):
    """Local `Inkling-2-Mini` Self-Architect for `M4_multi_ft_self` at `$0` Frontier API cost."""

    def __init__(
        self,
        backend_fn: RequestTurnFn,
        *,
        rollout_config: RolloutConfig | None = None,
        model_name: str = "Inkling-2-Mini-SelfArchitect",
    ) -> None:
        self._backend_fn = backend_fn
        self._rollout = rollout_config or RolloutConfig(temperature=0.3, max_tokens=1024)
        self.model_name = model_name

    async def _ask_local(self, user_prompt: str) -> ArchitectResponse:
        effort = EpisodeEffort(level="medium", thinking_cap=None, max_tokens=self._rollout.max_tokens)
        messages = [
            {
                "role": "system",
                "content": "You are a GPU Kernel Architect. Give concise, concrete Triton optimization directives.",
            },
            {"role": "user", "content": user_prompt},
        ]
        t0 = time.perf_counter()
        gen = await self._backend_fn(messages, self._rollout, effort)
        decode_s = time.perf_counter() - t0
        return ArchitectResponse(
            advice=(gen.text or "").strip(),
            in_uncached_tokens=0,
            in_cached_tokens=0,
            out_tokens=0,
            local_decode_s=decode_s,
            model_name=self.model_name,
        )

    async def consult(self, request: Mapping[str, Any]) -> ArchitectResponse:
        prompt = (
            f"Mode={request.get('mode', 'plan')} | Target={request.get('task_id')} ({request.get('target_arch')})\n"
            f"Question: {request.get('question')}\n"
            f"{request.get('experiment_ledger', '')}"
        )
        return await self._ask_local(prompt)

    async def synthesize_crossover(
        self,
        *,
        task_id: str,
        target_arch: str,
        ledger_brief: str,
        stagnant_islands: Sequence[str],
        island_summaries: Mapping[str, Mapping[str, Any]],
    ) -> tuple[dict[str, str], ArchitectResponse]:
        prompt = (
            f"Crossover for {task_id} ({target_arch}). Stagnant={list(stagnant_islands)}.\n"
            f"Summaries={json.dumps(dict(island_summaries), default=str)}\n{ledger_brief}\n"
            "Return JSON mapping each stagnant island_id to a concise directive."
        )
        resp = await self._ask_local(prompt)
        directives: dict[str, str] = {}
        try:
            parsed = json.loads(resp.advice)
            if isinstance(parsed, dict):
                for iid in stagnant_islands:
                    if iid in parsed:
                        directives[iid] = str(parsed[iid])
        except Exception:
            pass
        for iid in stagnant_islands:
            directives.setdefault(iid, resp.advice or "Import leader schedule and tune tile/warp budget.")
        return directives, resp


class DryRunArchitect(ArchitectClient):
    """Deterministic zero-network mock Architect for CPU unit testing and dry runs."""

    def __init__(
        self,
        *,
        simulated_in_tokens: int = 800,
        simulated_out_tokens: int = 200,
        bill_as_frontier: bool = True,
    ) -> None:
        self.simulated_in_tokens = int(simulated_in_tokens)
        self.simulated_out_tokens = int(simulated_out_tokens)
        self.bill_as_frontier = bool(bill_as_frontier)
        self.consult_history: list[dict[str, Any]] = []
        self.crossover_history: list[dict[str, Any]] = []

    async def consult(self, request: Mapping[str, Any]) -> ArchitectResponse:
        self.consult_history.append(dict(request))
        mode = str(request.get("mode") or "plan")
        arch = str(request.get("target_arch") or "SM100")
        advice = (
            f"[DryRunArchitect mode={mode} arch={arch}] "
            "Fuse epilogue in registers, enforce unit inner-stride alignment for ld.global.v4, "
            "keep BLOCK_M>=64 for tcgen05/wgmma when using tl.dot, and cut num_stages to 2 if spills > 0."
        )
        return ArchitectResponse(
            advice=advice,
            in_uncached_tokens=self.simulated_in_tokens if self.bill_as_frontier else 0,
            in_cached_tokens=0,
            out_tokens=self.simulated_out_tokens if self.bill_as_frontier else 0,
            local_decode_s=0.01 if not self.bill_as_frontier else 0.0,
            model_name="dry_run_architect",
        )

    async def synthesize_crossover(
        self,
        *,
        task_id: str,
        target_arch: str,
        ledger_brief: str,
        stagnant_islands: Sequence[str],
        island_summaries: Mapping[str, Mapping[str, Any]],
    ) -> tuple[dict[str, str], ArchitectResponse]:
        self.crossover_history.append(
            {
                "task_id": task_id,
                "target_arch": target_arch,
                "stagnant_islands": list(stagnant_islands),
                "island_summaries": dict(island_summaries),
            }
        )
        directives = {
            str(iid): (
                f"Island {iid}: crossover from leader in <crossover_brief>, eliminate register spills, "
                "and fuse remaining elementwise tail ops into one @triton.jit launch."
            )
            for iid in stagnant_islands
        }
        resp = ArchitectResponse(
            advice=json.dumps(directives),
            in_uncached_tokens=self.simulated_in_tokens if self.bill_as_frontier else 0,
            in_cached_tokens=0,
            out_tokens=self.simulated_out_tokens if self.bill_as_frontier else 0,
            local_decode_s=0.01 if not self.bill_as_frontier else 0.0,
            model_name="dry_run_architect",
        )
        return directives, resp


# ---------------------------------------------------------------------------
# 4. Orchestrators (Single-Agent, Topology A Team, Topology B Parallel Islands)
# ---------------------------------------------------------------------------


ISLAND_PRIORS: tuple[dict[str, str], ...] = (
    {
        "island_id": "island_0",
        "layout_family": "persistent_rowsweep",
        "prior": (
            "Turn-0 Algorithmic Prior (Island 0 - Persistent Row-Sweep + Vec4): "
            "Use a persistent CTA row-sweep grid over SMs, specialize contiguous inner stride=1 with "
            "`tl.multiple_of`/`tl.max_contiguous` for 128-bit `ld.global.v4`, and fuse all epilogues in registers."
        ),
    },
    {
        "island_id": "island_1",
        "layout_family": "block_2d_tiled",
        "prior": (
            "Turn-0 Algorithmic Prior (Island 1 - 2D Tensor Core Tiling + TMA): "
            "Use 2D tiled blocks with `BLOCK_M >= 64` for `tcgen05.mma`/`wgmma.mma_async` when matrix ops exist, "
            "prefer `num_warps=4..8`, and minimize inner-loop `convert_layout` shuffles."
        ),
    },
    {
        "island_id": "island_2",
        "layout_family": "split_k_reduction",
        "prior": (
            "Turn-0 Algorithmic Prior (Island 2 - Online Streaming / Split-K Fusion): "
            "Use a single-pass online reduction monoid (e.g. online max/sumexp) or split-K workspace-free pass "
            "to minimize HBM round-trips and keep peak activation memory O(1) per tile."
        ),
    },
    {
        "island_id": "island_3",
        "layout_family": "l2_swizzle_grouped",
        "prior": (
            "Turn-0 Algorithmic Prior (Island 3 - L2 Swizzled + Zero-Spill Register Hygiene): "
            "Group program IDs with L2 cache swizzling + `eviction_policy='evict_last'` on reused weights, "
            "keep tile footprint lean (`<=64` regs/thread, 0 spills, 100% occupancy)."
        ),
    },
)


@dataclass
class MultiAgentEpisodeResult:
    """Unified outcome record returned by single-agent, Topology A team, and Topology B parallel-island runs."""

    arm_id: str
    topology: Literal["single", "team", "parallel_islands"]
    task_id: str
    passed: bool
    speedup_vs_compile: float
    best_profiled_speedup: float
    first_pass_speedup: float
    r0_to_best_gain: float
    submitted_code: str
    winning_island_id: str
    budget_snapshot: dict[str, Any]
    anytime_events: list[dict[str, Any]]
    long_horizon_metrics: dict[str, Any]
    island_results: list[dict[str, Any]] = field(default_factory=list)
    crossover_rounds: list[dict[str, Any]] = field(default_factory=list)
    exhaustion_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_verification_hooks(
    *,
    budget_tracker: BudgetTracker,
    ledger: ParetoKernelLedger | None = None,
    island_id: str = "single",
) -> tuple[
    Callable[[dict[str, Any]], dict[str, Any] | None],
    Callable[[dict[str, Any], dict[str, Any]], None],
    Callable[[], contextlib.AbstractContextManager[Any]],
]:
    """Build verification hooks enforcing budget caps, verify_s billing, anytime events, and live ledger sync.

    Works identically for both custom `verifier_fn` (dry-run / mock) AND live GPU mode (`verifier_fn=None`
    dispatching to `CUDAZygotePool`), ensuring `ParetoKernelLedger` is populated mid-episode before crossover
    barriers (`t = 3, 6, 9`).
    """

    def _pre_verification_hook(_hook_ctx: dict[str, Any]) -> dict[str, Any] | None:
        if not budget_tracker.try_consume_profile():
            reason = budget_tracker.exhaustion_reason() or "profile_cap"
            return {
                "ast_passed": True,
                "correctness_passed": False,
                "crashed": False,
                "timed_out": False,
                "error": f"budget_exhausted:{reason}",
                "kernels_metadata": [],
                "privileged_feedback": (
                    f"<privileged_compiler_feedback>\nbudget_exhausted: {reason}\n</privileged_compiler_feedback>"
                ),
            }
        return None

    def _on_verification_hook(hook_ctx: dict[str, Any], res: dict[str, Any]) -> None:
        tel = _extract_telemetry_from_ver(res)
        passed = bool(tel["ast_passed"] and tel["correctness_passed"])
        spd = float(tel["speedup_vs_compile"]) if passed else 0.0
        code = str(hook_ctx.get("raw_candidate_code") or hook_ctx.get("candidate_code") or "")
        turn_idx = int(hook_ctx.get("turn_idx") or 0)
        cand_id = f"{island_id}_p{budget_tracker.profiles_used}"
        budget_tracker.record_anytime_event(
            speedup=spd,
            passed=passed,
            candidate_id=cand_id,
            island_id=island_id,
            hbm_bytes_saved=int(tel["hbm_bytes_saved"]),
            turn_idx=turn_idx,
        )
        if ledger is not None:
            if passed and code:
                ledger.add_candidate_sync(
                    island_id=island_id,
                    candidate_id=cand_id,
                    code=code,
                    speedup_vs_compile=spd,
                    spills=int(tel["spills"]),
                    regs=int(tel["regs"]),
                    smem_bytes=int(tel["smem_bytes"]),
                    vec4_load_ratio=tel["vec4_load_ratio"],
                    has_tcgen05=bool(tel["has_tcgen05"]),
                    has_wgmma=bool(tel["has_wgmma"]),
                    has_tma_tensor=bool(tel["has_tma_tensor"]),
                    loop_cvt_count=int(tel["loop_cvt_count"]),
                    hbm_bytes_saved=int(tel["hbm_bytes_saved"]),
                    kernel_ms=tel["kernel_ms"],
                    ref_ms=tel["ref_ms"],
                    turn_idx=turn_idx,
                    elapsed_wall_s=budget_tracker.elapsed_wall_s(),
                )
            elif tel["error_summary"]:
                ledger.add_failed_hypothesis_sync(
                    island_id=island_id,
                    error_summary=str(tel["error_summary"]),
                    candidate_id=cand_id,
                )

    return _pre_verification_hook, _on_verification_hook, budget_tracker.track_verify


def _wrap_verifier_with_budget_and_ledger(
    base_verifier_fn: Callable[[dict[str, Any]], dict[str, Any]] | None,
    *,
    budget_tracker: BudgetTracker,
    ledger: ParetoKernelLedger | None = None,
    island_id: str = "single",
) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
    if base_verifier_fn is None:
        return None
    pre_hook, on_hook, ctx_factory = _build_verification_hooks(
        budget_tracker=budget_tracker,
        ledger=ledger,
        island_id=island_id,
    )

    def _wrapped(payload: dict[str, Any]) -> dict[str, Any]:
        blocked = pre_hook(payload)
        if blocked is not None:
            return blocked
        with ctx_factory():
            res = dict(base_verifier_fn(payload))
        on_hook(payload, res)
        return res

    return _wrapped


def _wrap_request_turn_with_budget(
    request_turn: RequestTurnFn,
    *,
    budget_tracker: BudgetTracker,
    bill_as_frontier: bool = False,
    frontier_usage_hook: Callable[[TurnGeneration], tuple[int, int, int]] | None = None,
) -> RequestTurnFn:
    async def _guarded(
        messages: list[dict[str, Any]],
        config: RolloutConfig,
        effort: EpisodeEffort,
    ) -> TurnGeneration:
        if budget_tracker.is_exhausted():
            raise _BudgetExhaustedStop(budget_tracker.exhaustion_reason() or "budget_exhausted")
        if bill_as_frontier:
            gen = await request_turn(messages, config, effort)
            if frontier_usage_hook is not None:
                in_u, in_c, out_t = frontier_usage_hook(gen)
            else:
                est_in = sum(len(str(m.get("content") or "")) for m in messages) // 4
                in_u, in_c, out_t = est_in, 0, int(gen.tokens or 0)
            budget_tracker.record_frontier_usage(in_uncached=in_u, in_cached=in_c, out_tokens=out_t)
        else:
            with budget_tracker.track_local_decode():
                gen = await request_turn(messages, config, effort)
        return gen

    return _guarded


def _make_architect_callback(
    architect: ArchitectClient,
    budget_tracker: BudgetTracker,
) -> Callable[[dict[str, Any]], Awaitable[str]]:
    async def _cb(req: dict[str, Any]) -> str:
        if budget_tracker.is_exhausted():
            return f"Architect consultation skipped: budget exhausted ({budget_tracker.exhaustion_reason()})."
        if isinstance(architect, LocalModelArchitect):
            with budget_tracker.track_local_decode():
                resp = await architect.consult(req)
        else:
            resp = await architect.consult(req)
        budget_tracker.record_architect_call()
        if resp.in_uncached_tokens or resp.in_cached_tokens or resp.out_tokens:
            budget_tracker.record_frontier_usage(
                in_uncached=resp.in_uncached_tokens,
                in_cached=resp.in_cached_tokens,
                out_tokens=resp.out_tokens,
            )
        if not isinstance(architect, LocalModelArchitect) and resp.local_decode_s > 0.0:
            budget_tracker.record_gpu_time(local_decode_s=resp.local_decode_s)
        return resp.advice

    return _cb


class _DynamicAsyncBarrier:
    """Deadlock-free async barrier for `M` islands that shrinks cleanly as islands finish or budget-stop."""

    def __init__(self, island_ids: Sequence[str]) -> None:
        self._lock = asyncio.Lock()
        self._active: set[str] = set(island_ids)
        self._arrivals: dict[int, set[str]] = {}
        self._events: dict[int, asyncio.Event] = {}
        self._round_results: dict[int, dict[str, str]] = {}
        self._released_rounds: set[int] = set()

    async def arrive(
        self,
        round_idx: int,
        island_id: str,
        on_release: Callable[[], Awaitable[dict[str, str]]],
    ) -> dict[str, str]:
        run_leader = False
        async with self._lock:
            if island_id not in self._active:
                return self._round_results.get(round_idx, {})
            ev = self._events.setdefault(round_idx, asyncio.Event())
            arr = self._arrivals.setdefault(round_idx, set())
            arr.add(island_id)
            if round_idx not in self._released_rounds and self._active.issubset(arr):
                self._released_rounds.add(round_idx)
                run_leader = True

        if run_leader:
            res: dict[str, str] = {}
            try:
                res = await on_release()
            except Exception as exc:
                logger.warning("Crossover round %d supervisor failed: %s", round_idx, exc)
            finally:
                async with self._lock:
                    self._round_results[round_idx] = res
                    self._events[round_idx].set()
            return res

        await ev.wait()
        return self._round_results.get(round_idx, {})

    async def leave(self, island_id: str, on_release_by_round: Callable[[int], Awaitable[dict[str, str]]]) -> None:
        """Unregister a finished island and release any waiting barrier rounds if all remaining active islands arrived."""
        ready_rounds: list[int] = []
        async with self._lock:
            self._active.discard(island_id)
            for r_idx, ev in list(self._events.items()):
                if r_idx in self._released_rounds or ev.is_set():
                    continue
                arr = self._arrivals.get(r_idx, set())
                if self._active and self._active.issubset(arr):
                    self._released_rounds.add(r_idx)
                    ready_rounds.append(r_idx)
                elif not self._active:
                    self._released_rounds.add(r_idx)
                    self._round_results.setdefault(r_idx, {})
                    ev.set()

        for r_idx in ready_rounds:
            res: dict[str, str] = {}
            try:
                res = await on_release_by_round(r_idx)
            except Exception as exc:
                logger.warning("Crossover round %d release after leave failed: %s", r_idx, exc)
            finally:
                async with self._lock:
                    self._round_results[r_idx] = res
                    self._events[r_idx].set()


async def run_single_agent_episode(
    task: Mapping[str, Any],
    request_turn: RequestTurnFn,
    *,
    arm_id: str = "M2_single_ft",
    budget: BudgetSpec = FAST_BUDGET,
    budget_tracker: BudgetTracker | None = None,
    max_turns: int = 12,
    verify_mode: Literal["eval", "tiered"] = "tiered",
    toolset_profile: Literal["v1_core", "v2_long_horizon"] = "v2_long_horizon",
    verifier_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    rollout_config: RolloutConfig | None = None,
    bill_as_frontier: bool = False,
    frontier_usage_hook: Callable[[TurnGeneration], tuple[int, int, int]] | None = None,
    env_kwargs: Mapping[str, Any] | None = None,
) -> MultiAgentEpisodeResult:
    """Run a single-agent long-horizon KernelForge episode (`M1`, `M2`, or `M3`) under matched budget caps."""
    tracker = budget_tracker or BudgetTracker(budget)
    ledger = ParetoKernelLedger()
    pre_hook, on_hook, ctx_factory = _build_verification_hooks(
        budget_tracker=tracker,
        ledger=ledger,
        island_id="single",
    )
    extra_env = dict(env_kwargs or {})
    env = LongHorizonKernelForgeEnvironment(
        target_arch=str(task.get("target_arch") or budget.target_arch),
        toolset_profile=toolset_profile,
        verify_mode=verify_mode,
        max_turns=max_turns,
        profile_budget=budget.profile_cap,
        verifier_fn=verifier_fn,
        pre_verification_hook=pre_hook,
        on_verification_hook=on_hook,
        verify_context_factory=ctx_factory,
        **extra_env,
    )
    rollout = rollout_config or RolloutConfig(max_tokens=4096)
    ctx = dict(task.get("context") or {})
    effort = bind_episode_effort(ctx, env, max_tokens=rollout.max_tokens)
    guarded_req = _wrap_request_turn_with_budget(
        request_turn,
        budget_tracker=tracker,
        bill_as_frontier=bill_as_frontier,
        frontier_usage_hook=frontier_usage_hook,
    )
    task_id = str(task.get("task_id") or ctx.get("task_id") or "unknown")
    try:
        played = await play_episode(
            env,
            str(task.get("prompt") or ""),
            ctx,
            effort,
            guarded_req,
            rollout,
            log_prefix=f"{arm_id}:{task_id}",
            keep_lost=lambda exc: isinstance(exc, _BudgetExhaustedStop),
        )
    finally:
        env.close()

    lh = compute_long_horizon_metrics(played.trajectory)
    sub_code = str(played.trajectory.info.get("submitted_code") or "")
    best_entry = ledger.best_overall()
    best_spd = max(float(lh["best_profiled_speedup"]), best_entry.speedup_vs_compile if best_entry else 0.0)
    sub_spd = float(lh["submitted_speedup"])
    eff_spd = sub_spd if sub_spd > 0.0 else best_spd
    passed = eff_spd > 0.0
    if not sub_code and best_entry is not None:
        sub_code = best_entry.code

    return MultiAgentEpisodeResult(
        arm_id=arm_id,
        topology="single",
        task_id=task_id,
        passed=passed,
        speedup_vs_compile=round(eff_spd, 5),
        best_profiled_speedup=round(best_spd, 5),
        first_pass_speedup=float(lh["first_pass_speedup"]),
        r0_to_best_gain=float(lh["r0_to_best_gain"]),
        submitted_code=sub_code,
        winning_island_id="single",
        budget_snapshot=tracker.snapshot(),
        anytime_events=list(tracker.anytime_events),
        long_horizon_metrics=lh,
        exhaustion_reason=tracker.exhaustion_reason(),
    )


async def run_team_episode(
    task: Mapping[str, Any],
    request_turn: RequestTurnFn,
    architect: ArchitectClient,
    *,
    arm_id: str = "M5_team_frontier_ft",
    budget: BudgetSpec = FAST_BUDGET,
    budget_tracker: BudgetTracker | None = None,
    max_turns: int = 12,
    architect_budget: int = 2,
    verify_mode: Literal["eval", "tiered"] = "tiered",
    verifier_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    rollout_config: RolloutConfig | None = None,
    bill_engineer_as_frontier: bool = False,
    env_kwargs: Mapping[str, Any] | None = None,
) -> MultiAgentEpisodeResult:
    """Topology A: Engineer + budgeted `consult_architect` + deterministic Profiler Critic."""
    tracker = budget_tracker or BudgetTracker(budget)
    ledger = ParetoKernelLedger()
    pre_hook, on_hook, ctx_factory = _build_verification_hooks(
        budget_tracker=tracker,
        ledger=ledger,
        island_id="team_engineer",
    )
    extra_env = dict(env_kwargs or {})
    env = LongHorizonKernelForgeEnvironment(
        target_arch=str(task.get("target_arch") or budget.target_arch),
        toolset_profile="v2_long_horizon",
        verify_mode=verify_mode,
        max_turns=max_turns,
        architect_callback=_make_architect_callback(architect, tracker),
        architect_budget=architect_budget,
        profile_budget=budget.profile_cap,
        verifier_fn=verifier_fn,
        pre_verification_hook=pre_hook,
        on_verification_hook=on_hook,
        verify_context_factory=ctx_factory,
        **extra_env,
    )
    rollout = rollout_config or RolloutConfig(max_tokens=4096)
    ctx = dict(task.get("context") or {})
    effort = bind_episode_effort(ctx, env, max_tokens=rollout.max_tokens)
    guarded_req = _wrap_request_turn_with_budget(
        request_turn,
        budget_tracker=tracker,
        bill_as_frontier=bill_engineer_as_frontier,
    )
    task_id = str(task.get("task_id") or ctx.get("task_id") or "unknown")
    try:
        played = await play_episode(
            env,
            str(task.get("prompt") or ""),
            ctx,
            effort,
            guarded_req,
            rollout,
            log_prefix=f"{arm_id}:{task_id}",
            keep_lost=lambda exc: isinstance(exc, _BudgetExhaustedStop),
        )
    finally:
        env.close()

    lh = compute_long_horizon_metrics(played.trajectory)
    sub_code = str(played.trajectory.info.get("submitted_code") or "")
    best_entry = ledger.best_overall()
    best_spd = max(float(lh["best_profiled_speedup"]), best_entry.speedup_vs_compile if best_entry else 0.0)
    sub_spd = float(lh["submitted_speedup"])
    eff_spd = sub_spd if sub_spd > 0.0 else best_spd
    passed = eff_spd > 0.0
    if not sub_code and best_entry is not None:
        sub_code = best_entry.code

    return MultiAgentEpisodeResult(
        arm_id=arm_id,
        topology="team",
        task_id=task_id,
        passed=passed,
        speedup_vs_compile=round(eff_spd, 5),
        best_profiled_speedup=round(best_spd, 5),
        first_pass_speedup=float(lh["first_pass_speedup"]),
        r0_to_best_gain=float(lh["r0_to_best_gain"]),
        submitted_code=sub_code,
        winning_island_id="team_engineer",
        budget_snapshot=tracker.snapshot(),
        anytime_events=list(tracker.anytime_events),
        long_horizon_metrics=lh,
        exhaustion_reason=tracker.exhaustion_reason(),
    )


async def run_parallel_islands_episode(
    task: Mapping[str, Any],
    request_turn_factory: Callable[[str, int], RequestTurnFn],
    *,
    architect: ArchitectClient | None = None,
    arm_id: str = "M5_multi_frontier_ft",
    num_islands: int = 4,
    sync_interval_turns: int = 3,
    max_turns_per_island: int = 9,
    architect_budget_per_island: int = 1,
    budget: BudgetSpec = LONG_HORIZON_BUDGET,
    budget_tracker: BudgetTracker | None = None,
    verify_mode: Literal["eval", "tiered"] = "tiered",
    verifier_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    rollout_config: RolloutConfig | None = None,
    bill_engineer_as_frontier: bool = False,
    env_kwargs: Mapping[str, Any] | None = None,
) -> MultiAgentEpisodeResult:
    """Topology B: `M` concurrent `play_episode` islands via `asyncio.gather` with shared `ParetoKernelLedger`
    and barrier crossover every `sync_interval_turns` turns.
    """
    if num_islands < 1:
        raise ValueError(f"num_islands must be >= 1, got {num_islands}")
    if sync_interval_turns < 1:
        raise ValueError(f"sync_interval_turns must be >= 1, got {sync_interval_turns}")

    tracker = budget_tracker or BudgetTracker(budget)
    ledger = ParetoKernelLedger()
    task_id = str(task.get("task_id") or (task.get("context") or {}).get("task_id") or "unknown")
    target_arch = str(task.get("target_arch") or budget.target_arch)
    base_prompt = str(task.get("prompt") or "")
    base_ctx = dict(task.get("context") or {})
    rollout = rollout_config or RolloutConfig(max_tokens=4096)

    island_specs = [
        ISLAND_PRIORS[i]
        if i < len(ISLAND_PRIORS)
        else {
            "island_id": f"island_{i}",
            "layout_family": ISLAND_PRIORS[i % len(ISLAND_PRIORS)]["layout_family"],
            "prior": ISLAND_PRIORS[i % len(ISLAND_PRIORS)]["prior"],
        }
        for i in range(num_islands)
    ]
    island_ids = [s["island_id"] for s in island_specs]
    barrier = _DynamicAsyncBarrier(island_ids)

    last_barrier_best: dict[str, float] = {iid: 0.0 for iid in island_ids}
    crossover_rounds: list[dict[str, Any]] = []

    async def _run_crossover_supervisor(round_idx: int) -> dict[str, str]:
        global_best = ledger.best_overall()
        global_spd = global_best.speedup_vs_compile if global_best is not None else 0.0
        stagnant: list[str] = []
        summaries: dict[str, dict[str, Any]] = {}
        for iid in island_ids:
            ib = ledger.island_best(iid)
            cur_spd = ib.speedup_vs_compile if ib is not None else 0.0
            prev_spd = last_barrier_best.get(iid, 0.0)
            improved = cur_spd > prev_spd + 1e-4
            trails_global = global_spd > 0.0 and cur_spd < global_spd - 1e-4
            if (not improved) or trails_global:
                stagnant.append(iid)
            last_barrier_best[iid] = max(prev_spd, cur_spd)
            summaries[iid] = {
                "best_speedup": round(cur_spd, 4),
                "improved_since_last_barrier": improved,
                "spills": ib.spills if ib is not None else None,
            }

        directives: dict[str, str] = {}
        if architect is not None and stagnant and not tracker.is_exhausted():
            brief = ledger.format_crossover_brief("supervisor")
            if isinstance(architect, LocalModelArchitect):
                with tracker.track_local_decode():
                    directives, resp = await architect.synthesize_crossover(
                        task_id=task_id,
                        target_arch=target_arch,
                        ledger_brief=brief,
                        stagnant_islands=stagnant,
                        island_summaries=summaries,
                    )
            else:
                directives, resp = await architect.synthesize_crossover(
                    task_id=task_id,
                    target_arch=target_arch,
                    ledger_brief=brief,
                    stagnant_islands=stagnant,
                    island_summaries=summaries,
                )
            tracker.record_architect_call()
            if resp.in_uncached_tokens or resp.in_cached_tokens or resp.out_tokens:
                tracker.record_frontier_usage(
                    in_uncached=resp.in_uncached_tokens,
                    in_cached=resp.in_cached_tokens,
                    out_tokens=resp.out_tokens,
                )
            if not isinstance(architect, LocalModelArchitect) and resp.local_decode_s > 0.0:
                tracker.record_gpu_time(local_decode_s=resp.local_decode_s)
        else:
            for iid in stagnant:
                directives[iid] = (
                    "Adopt winning techniques from the cross-island Pareto leader and avoid shared failed hypotheses."
                )

        crossover_rounds.append(
            {
                "round_idx": round_idx,
                "global_best_speedup": round(global_spd, 4),
                "stagnant_islands": list(stagnant),
                "directives": dict(directives),
                "ledger_entries": len(ledger.all_entries()),
                "ledger_pareto_size": len(ledger.pareto_frontier()),
                "ledger_failed_hypotheses": len(ledger.failed_hypotheses(limit=100)),
                "profiles_used_at_barrier": int(tracker.profiles_used),
                "elapsed_wall_s": round(tracker.elapsed_wall_s(), 3),
            }
        )
        return directives

    async def _run_one_island(idx: int, spec: dict[str, str]) -> dict[str, Any]:
        iid = spec["island_id"]
        pre_hook, on_hook, ctx_factory = _build_verification_hooks(
            budget_tracker=tracker,
            ledger=ledger,
            island_id=iid,
        )
        extra_env = dict(env_kwargs or {})
        arch_cb = (
            _make_architect_callback(architect, tracker)
            if (architect is not None and architect_budget_per_island > 0)
            else None
        )
        env = LongHorizonKernelForgeEnvironment(
            target_arch=target_arch,
            toolset_profile="v2_long_horizon",
            verify_mode=verify_mode,
            max_turns=max_turns_per_island,
            architect_callback=arch_cb,
            architect_budget=architect_budget_per_island if arch_cb is not None else 0,
            profile_budget=budget.profile_cap,
            verifier_fn=verifier_fn,
            pre_verification_hook=pre_hook,
            on_verification_hook=on_hook,
            verify_context_factory=ctx_factory,
            **extra_env,
        )
        raw_req_fn = request_turn_factory(iid, idx)
        budget_req_fn = _wrap_request_turn_with_budget(
            raw_req_fn,
            budget_tracker=tracker,
            bill_as_frontier=bill_engineer_as_frontier,
        )
        turn_state = {"turn": 0}

        async def _island_request_turn(
            messages: list[dict[str, Any]],
            config: RolloutConfig,
            effort: EpisodeEffort,
        ) -> TurnGeneration:
            t = turn_state["turn"]
            turn_state["turn"] += 1
            eff_messages = list(messages)

            if t > 0 and t % sync_interval_turns == 0 and not tracker.is_exhausted():
                round_idx = t // sync_interval_turns
                directives = await barrier.arrive(
                    round_idx,
                    iid,
                    lambda r=round_idx: _run_crossover_supervisor(r),
                )
                brief = ledger.format_crossover_brief(iid)
                directive = directives.get(iid, "")
                crossover_msg = f"[CROSSOVER BARRIER ROUND {round_idx} — {iid}]\n{brief}" + (
                    f"\n<supervisor_directive>\n{directive}\n</supervisor_directive>" if directive else ""
                )
                eff_messages.append({"role": "user", "content": crossover_msg})

            return await budget_req_fn(eff_messages, config, effort)

        island_prompt = f"{base_prompt}\n\n{spec['prior']}"
        island_ctx = {**base_ctx, "island_id": iid, "island_layout_prior": spec["layout_family"]}
        effort = bind_episode_effort(island_ctx, env, max_tokens=rollout.max_tokens)

        try:
            played = await play_episode(
                env,
                island_prompt,
                island_ctx,
                effort,
                _island_request_turn,
                rollout,
                log_prefix=f"{arm_id}:{task_id}:{iid}",
                keep_lost=lambda exc: isinstance(exc, _BudgetExhaustedStop),
            )
            # Sync any verified candidates in store that may not have gone through wrapped_ver (e.g. default verifier).
            store = played.trajectory.info.get("_candidate_store")
            if isinstance(store, CandidateStore):
                for c in store.all_candidates():
                    if c.passed:
                        await ledger.add_candidate(
                            island_id=iid,
                            candidate_id=c.candidate_id,
                            code=c.code,
                            ast_hash=c.ast_hash,
                            speedup_vs_compile=c.speedup_vs_compile,
                            spills=c.spills,
                            regs=c.regs,
                            smem_bytes=c.smem_bytes,
                            vec4_load_ratio=c.vec4_load_ratio,
                            has_tcgen05=c.has_tcgen05,
                            has_wgmma=c.has_wgmma,
                            has_tma_tensor=c.has_tma_tensor,
                            loop_cvt_count=c.loop_cvt_count,
                            hbm_bytes_saved=c.hbm_bytes_saved,
                            kernel_ms=c.kernel_ms,
                            ref_ms=c.ref_ms,
                            diagnostics_bullets=c.diagnostics_bullets,
                            turn_idx=c.turn_idx,
                            elapsed_wall_s=tracker.elapsed_wall_s(),
                        )
            lh = compute_long_horizon_metrics(played.trajectory)
            return {
                "island_id": iid,
                "layout_family": spec["layout_family"],
                "num_turns": int(played.trajectory.num_turns),
                "submitted_code": str(played.trajectory.info.get("submitted_code") or ""),
                "long_horizon_metrics": lh,
            }
        finally:
            await barrier.leave(iid, _run_crossover_supervisor)
            env.close()

    island_results = list(await asyncio.gather(*[_run_one_island(i, spec) for i, spec in enumerate(island_specs)]))

    best_entry = ledger.best_overall()
    first_pass_candidates = [
        float(r["long_horizon_metrics"]["first_pass_speedup"])
        for r in island_results
        if float(r["long_horizon_metrics"]["first_pass_speedup"]) > 0.0
    ]
    first_pass_spd = min(first_pass_candidates) if first_pass_candidates else 0.0
    best_spd = (
        float(best_entry.speedup_vs_compile)
        if best_entry is not None
        else max((float(r["long_horizon_metrics"]["best_profiled_speedup"]) for r in island_results), default=0.0)
    )
    winning_island = best_entry.island_id if best_entry is not None else island_ids[0]
    winning_code = best_entry.code if best_entry is not None else ""
    r0_gain = (best_spd - first_pass_spd) if first_pass_spd > 0.0 else 0.0

    # Aggregate best_speedup_by_turn across islands
    max_t = max((len(r["long_horizon_metrics"].get("best_speedup_by_turn") or []) for r in island_results), default=0)
    agg_by_turn: list[float] = []
    for t in range(max_t):
        vals = [
            float(r["long_horizon_metrics"]["best_speedup_by_turn"][t])
            for r in island_results
            if t < len(r["long_horizon_metrics"].get("best_speedup_by_turn") or [])
        ]
        agg_by_turn.append(round(max(vals) if vals else 0.0, 5))

    agg_lh = {
        "best_profiled_speedup": round(best_spd, 5),
        "first_pass_speedup": round(first_pass_spd, 5),
        "submitted_speedup": round(best_spd, 5),
        "r0_to_best_gain": round(r0_gain, 5),
        "best_minus_submitted_regret": 0.0,
        "best_speedup_by_turn": agg_by_turn,
        "anytime_auc": round(sum(agg_by_turn) / len(agg_by_turn), 5) if agg_by_turn else 0.0,
        "num_profile_calls": int(tracker.profiles_used),
        "pareto_frontier_size": len(ledger.pareto_frontier()),
        "shared_unique_verified": len(ledger.all_entries()),
    }

    return MultiAgentEpisodeResult(
        arm_id=arm_id,
        topology="parallel_islands",
        task_id=task_id,
        passed=best_spd > 0.0,
        speedup_vs_compile=round(best_spd, 5),
        best_profiled_speedup=round(best_spd, 5),
        first_pass_speedup=round(first_pass_spd, 5),
        r0_to_best_gain=round(r0_gain, 5),
        submitted_code=winning_code,
        winning_island_id=winning_island,
        budget_snapshot=tracker.snapshot(),
        anytime_events=list(tracker.anytime_events),
        long_horizon_metrics=agg_lh,
        island_results=island_results,
        crossover_rounds=crossover_rounds,
        exhaustion_reason=tracker.exhaustion_reason(),
    )


# ---------------------------------------------------------------------------
# 5. 6-Arm Ablation Definitions & Statistical Comparator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AblationArmSpec:
    """Formal specification for one arm in the 6-arm multi-agent vs single-agent ablation matrix."""

    arm_id: str
    label: str
    topology: Literal["single", "team", "parallel_islands"]
    engineer_model: str
    architect_model: str | None
    uses_frontier: bool
    num_islands: int
    description: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ABLATION_ARMS: dict[str, AblationArmSpec] = {
    "M1_single_base": AblationArmSpec(
        arm_id="M1_single_base",
        label="Single Base Inkling",
        topology="single",
        engineer_model="inkling2_base",
        architect_model=None,
        uses_frontier=False,
        num_islands=1,
        description="Single-agent long-horizon loop with base untrained Inkling-2-Mini.",
    ),
    "M2_single_ft": AblationArmSpec(
        arm_id="M2_single_ft",
        label="Single FT Inkling",
        topology="single",
        engineer_model="inkling2_ft",
        architect_model=None,
        uses_frontier=False,
        num_islands=1,
        description="Single-agent long-horizon loop with KernelForge fine-tuned Inkling-2-Mini.",
    ),
    "M3_single_frontier": AblationArmSpec(
        arm_id="M3_single_frontier",
        label="Single Frontier",
        topology="single",
        engineer_model="frontier",
        architect_model=None,
        uses_frontier=True,
        num_islands=1,
        description="Single-agent long-horizon loop with Frontier model under identical matched budget.",
    ),
    "M4_multi_ft_self": AblationArmSpec(
        arm_id="M4_multi_ft_self",
        label="Multi FT Self ($0 API)",
        topology="parallel_islands",
        engineer_model="inkling2_ft",
        architect_model="inkling2_ft",
        uses_frontier=False,
        num_islands=4,
        description="M=4 parallel islands + local Inkling-2-Mini FT Self-Architect & Crossover at $0 Frontier API cost.",
    ),
    "M5_multi_frontier_ft": AblationArmSpec(
        arm_id="M5_multi_frontier_ft",
        label="Multi Frontier+FT",
        topology="parallel_islands",
        engineer_model="inkling2_ft",
        architect_model="frontier",
        uses_frontier=True,
        num_islands=4,
        description="M=4 parallel islands with fine-tuned Inkling-2-Mini Engineers + Frontier Architect/Crossover Supervisor.",
    ),
    "M6_multi_frontier_base": AblationArmSpec(
        arm_id="M6_multi_frontier_base",
        label="Multi Frontier+Base",
        topology="parallel_islands",
        engineer_model="inkling2_base",
        architect_model="frontier",
        uses_frontier=True,
        num_islands=4,
        description="M=4 parallel islands with base Inkling-2-Mini Engineers + Frontier Architect/Crossover (isolates RL lift).",
    ),
}


def exact_mcnemar_p_value(baseline_only: int, candidate_only: int) -> float:
    """Exact two-sided McNemar p-value computed via pure stdlib `math.comb`."""
    b = int(baseline_only)
    c = int(candidate_only)
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative, got b={b}, c={c}")
    n = b + c
    if n == 0 or b == c:
        return 1.0
    k = min(b, c)
    tail_sum = sum(math.comb(n, i) for i in range(k + 1))
    p_val = (2 * tail_sum) / (1 << n)
    return float(min(1.0, max(0.0, p_val)))


def _geomean_positive(vals: Sequence[float]) -> float | None:
    pos = [float(v) for v in vals if math.isfinite(float(v)) and float(v) > 0.0]
    if not pos:
        return None
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos)))


def paired_bootstrap_ci(
    base_values: Sequence[float],
    cand_values: Sequence[float],
    *,
    agg_fn: Callable[[Sequence[float]], float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Deterministic paired bootstrap confidence interval for `agg_fn(cand) - agg_fn(base)`."""
    n = len(base_values)
    if n != len(cand_values):
        raise ValueError(f"Paired lengths mismatch: {n} vs {len(cand_values)}")
    if n == 0:
        return {"point_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    point = float(agg_fn(cand_values)) - float(agg_fn(base_values))
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(max(1, int(n_resamples))):
        idxs = [rng.randrange(n) for _ in range(n)]
        b_samp = [base_values[i] for i in idxs]
        c_samp = [cand_values[i] for i in idxs]
        deltas.append(float(agg_fn(c_samp)) - float(agg_fn(b_samp)))
    deltas.sort()
    lo_idx = min(len(deltas) - 1, max(0, int(math.floor((alpha / 2.0) * len(deltas)))))
    hi_idx = min(len(deltas) - 1, max(0, int(math.ceil((1.0 - alpha / 2.0) * len(deltas)) - 1)))
    return {
        "point_delta": round(point, 5),
        "ci_low": round(deltas[lo_idx], 5),
        "ci_high": round(deltas[hi_idx], 5),
    }


def _normalize_task_record(rec: Mapping[str, Any] | MultiAgentEpisodeResult) -> dict[str, Any]:
    d = rec.to_dict() if isinstance(rec, MultiAgentEpisodeResult) else dict(rec)
    passed = bool(d.get("passed", False))
    spd = float(d.get("speedup_vs_compile") or 0.0) if passed else 0.0
    first_spd = float(
        d.get("first_pass_speedup") or (d.get("long_horizon_metrics") or {}).get("first_pass_speedup") or 0.0
    )
    best_spd = float(
        d.get("best_profiled_speedup") or (d.get("long_horizon_metrics") or {}).get("best_profiled_speedup") or spd
    )
    r0_gain = float(
        d.get("r0_to_best_gain")
        if d.get("r0_to_best_gain") is not None
        else (best_spd - first_spd if first_spd > 0 else 0.0)
    )
    bs = d.get("budget_snapshot") if isinstance(d.get("budget_snapshot"), Mapping) else {}
    total_usd = float(d.get("total_usd") if d.get("total_usd") is not None else bs.get("total_usd", 0.0))
    wall_s = float(d.get("wall_clock_s") if d.get("wall_clock_s") is not None else bs.get("elapsed_wall_s", 0.0))
    profiles = int(d.get("num_profiles") if d.get("num_profiles") is not None else bs.get("profiles_used", 0))
    return {
        "task_id": str(d.get("task_id") or ""),
        "passed": passed,
        "speedup_vs_compile": spd,
        "effective_speedup": spd if (passed and spd > 0.0) else 1.0,
        "first_pass_speedup": first_spd,
        "best_profiled_speedup": best_spd,
        "r0_to_best_gain": r0_gain,
        "total_usd": total_usd,
        "wall_clock_s": wall_s,
        "num_profiles": profiles,
        "anytime_events": list(d.get("anytime_events") or []),
    }


def _aggregate_anytime_pareto(records: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, float]]]:
    """Compute anytime mean effective speedup (fail=1.0x) across USD, wall-minute, and profile grids."""
    if not records:
        return {"vs_usd": [], "vs_wall_min": [], "vs_profiles": []}

    def _curve(axis_key: str, grid: Sequence[float]) -> list[dict[str, float]]:
        pts: list[dict[str, float]] = []
        for x in grid:
            eff_vals: list[float] = []
            for r in records:
                evs = r.get("anytime_events") or []
                best_at_x = 0.0
                for ev in evs:
                    if float(ev.get(axis_key, 0.0)) <= x:
                        best_at_x = max(best_at_x, float(ev.get("best_speedup_so_far", 0.0)))
                if not evs and r["passed"]:
                    # Fallback if only terminal record was provided without per-event trace
                    term_x = (
                        r["total_usd"]
                        if axis_key == "total_usd"
                        else (r["wall_clock_s"] / 60.0 if axis_key == "elapsed_wall_min" else float(r["num_profiles"]))
                    )
                    if term_x <= x:
                        best_at_x = r["speedup_vs_compile"]
                eff_vals.append(best_at_x if best_at_x > 0.0 else 1.0)
            gm = _geomean_positive(eff_vals) or 1.0
            pts.append({axis_key: round(float(x), 4), "effective_geomean_speedup": round(gm, 5)})
        return pts

    max_usd = max((r["total_usd"] for r in records), default=1.0)
    usd_grid = sorted({0.05, 0.10, 0.25, 0.50, 0.70, 1.00, 1.50, 2.00, round(max_usd, 4)})
    max_min = max((r["wall_clock_s"] / 60.0 for r in records), default=5.0)
    min_grid = sorted({0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, round(max_min, 3)})
    max_prof = max((r["num_profiles"] for r in records), default=16)
    prof_grid = sorted({1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, float(max_prof)})

    return {
        "vs_usd": _curve("total_usd", [x for x in usd_grid if x > 0.0]),
        "vs_wall_min": _curve("elapsed_wall_min", [x for x in min_grid if x > 0.0]),
        "vs_profiles": _curve("profiles_used", [x for x in prof_grid if x > 0.0]),
    }


def _summarize_arm(arm_id: str, raw_records: Sequence[Mapping[str, Any] | MultiAgentEpisodeResult]) -> dict[str, Any]:
    records = [_normalize_task_record(r) for r in raw_records]
    n = len(records)
    if n == 0:
        return {
            "arm_id": arm_id,
            "num_tasks": 0,
            "pass_rate": 0.0,
            "fast_at_1_0": 0.0,
            "fast_at_1_2": 0.0,
            "fast_at_1_5": 0.0,
            "effective_geomean_speedup_all": 1.0,
            "pass_weighted_geomean": 0.0,
            "passing_geomean_speedup": None,
            "mean_r0_to_best_gain": 0.0,
            "mean_usd": 0.0,
            "mean_wall_s": 0.0,
            "mean_profiles": 0.0,
            "anytime_pareto": {"vs_usd": [], "vs_wall_min": [], "vs_profiles": []},
        }

    n_pass = sum(1 for r in records if r["passed"])
    pass_rate = n_pass / n
    fast_1_0 = sum(1 for r in records if r["passed"] and r["speedup_vs_compile"] >= 1.0) / n
    fast_1_2 = sum(1 for r in records if r["passed"] and r["speedup_vs_compile"] >= 1.2) / n
    fast_1_5 = sum(1 for r in records if r["passed"] and r["speedup_vs_compile"] >= 1.5) / n

    eff_geomean = _geomean_positive([r["effective_speedup"] for r in records]) or 1.0
    passing_spds = [r["speedup_vs_compile"] for r in records if r["passed"] and r["speedup_vs_compile"] > 0.0]
    passing_gm = _geomean_positive(passing_spds)
    pass_weighted_gm = (pass_rate * passing_gm) if passing_gm is not None else 0.0

    return {
        "arm_id": arm_id,
        "num_tasks": n,
        "pass_rate": round(pass_rate, 5),
        "fast_at_1_0": round(fast_1_0, 5),
        "fast_at_1_2": round(fast_1_2, 5),
        "fast_at_1_5": round(fast_1_5, 5),
        "effective_geomean_speedup_all": round(eff_geomean, 5),
        "pass_weighted_geomean": round(pass_weighted_gm, 5),
        "passing_geomean_speedup": round(passing_gm, 5) if passing_gm is not None else None,
        "mean_r0_to_best_gain": round(sum(r["r0_to_best_gain"] for r in records) / n, 5),
        "mean_usd": round(sum(r["total_usd"] for r in records) / n, 5),
        "mean_wall_s": round(sum(r["wall_clock_s"] for r in records) / n, 3),
        "mean_profiles": round(sum(r["num_profiles"] for r in records) / n, 3),
        "anytime_pareto": _aggregate_anytime_pareto(records),
    }


def _render_comparison_markdown(
    arm_summaries: Mapping[str, Mapping[str, Any]],
    pairwise: Mapping[str, Mapping[str, Any]],
    baseline_arm: str,
) -> str:
    headers = [
        "Arm",
        "N",
        "Pass%",
        "fast@1.0",
        "fast@1.2",
        "fast@1.5",
        "EffGM(all)",
        "PassWtGM",
        "R0->Best",
        "Mean$",
        "Wall(s)",
        "Prof",
        f"ΔEffGM vs {baseline_arm} (95% CI)",
        "McNemar p (fast@1.0)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for arm_id, s in arm_summaries.items():
        if arm_id == baseline_arm:
            delta_s = "baseline"
            p_s = "-"
        elif arm_id in pairwise:
            pw = pairwise[arm_id]
            ci = pw["delta_effective_geomean_ci95"]
            delta_s = f"{ci['point_delta']:+.3f}x [{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}]"
            p_s = f"{pw['mcnemar_fast_1_0']['p_value']:.4f}"
        else:
            delta_s = "-"
            p_s = "-"
        lines.append(
            f"| `{arm_id}` | {s['num_tasks']} | {100.0 * s['pass_rate']:.1f}% | "
            f"{100.0 * s['fast_at_1_0']:.1f}% | {100.0 * s['fast_at_1_2']:.1f}% | {100.0 * s['fast_at_1_5']:.1f}% | "
            f"{s['effective_geomean_speedup_all']:.3f}x | {s['pass_weighted_geomean']:.3f}x | "
            f"{s['mean_r0_to_best_gain']:+.3f}x | ${s['mean_usd']:.3f} | {s['mean_wall_s']:.1f} | "
            f"{s['mean_profiles']:.1f} | {delta_s} | {p_s} |"
        )
    return "\n".join(lines)


def compare_multi_agent_arms(
    arm_results: Mapping[str, Sequence[Mapping[str, Any] | MultiAgentEpisodeResult]],
    *,
    baseline_arm: str = "M3_single_frontier",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare multi-agent & single-agent arms with survivorship-free geomean, McNemar p-values, paired bootstrap 95% CIs, and Markdown table."""
    if not arm_results:
        return {"arms": {}, "pairwise_vs_baseline": {}, "baseline_arm": baseline_arm, "markdown_table": ""}

    eff_baseline = baseline_arm if baseline_arm in arm_results else next(iter(arm_results.keys()))
    normalized_by_arm: dict[str, list[dict[str, Any]]] = {
        arm: [_normalize_task_record(r) for r in rows] for arm, rows in arm_results.items()
    }
    arm_summaries = {arm: _summarize_arm(arm, rows) for arm, rows in arm_results.items()}

    base_by_tid = {r["task_id"]: r for r in normalized_by_arm[eff_baseline]}
    pairwise: dict[str, dict[str, Any]] = {}

    def _agg_eff_gm(xs: Sequence[float]) -> float:
        return _geomean_positive(xs) or 1.0

    def _agg_mean(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    for arm_id, rows in normalized_by_arm.items():
        if arm_id == eff_baseline:
            continue
        cand_by_tid = {r["task_id"]: r for r in rows}
        matched_tids = sorted(set(base_by_tid.keys()) & set(cand_by_tid.keys()))
        if not matched_tids:
            continue

        base_eff = [base_by_tid[t]["effective_speedup"] for t in matched_tids]
        cand_eff = [cand_by_tid[t]["effective_speedup"] for t in matched_tids]
        base_pass = [1.0 if base_by_tid[t]["passed"] else 0.0 for t in matched_tids]
        cand_pass = [1.0 if cand_by_tid[t]["passed"] else 0.0 for t in matched_tids]
        base_f10 = [
            1.0 if (base_by_tid[t]["passed"] and base_by_tid[t]["speedup_vs_compile"] >= 1.0) else 0.0
            for t in matched_tids
        ]
        cand_f10 = [
            1.0 if (cand_by_tid[t]["passed"] and cand_by_tid[t]["speedup_vs_compile"] >= 1.0) else 0.0
            for t in matched_tids
        ]

        pass_base_only = sum(1 for b, c in zip(base_pass, cand_pass, strict=True) if b > 0.5 and c < 0.5)
        pass_cand_only = sum(1 for b, c in zip(base_pass, cand_pass, strict=True) if b < 0.5 and c > 0.5)
        f10_base_only = sum(1 for b, c in zip(base_f10, cand_f10, strict=True) if b > 0.5 and c < 0.5)
        f10_cand_only = sum(1 for b, c in zip(base_f10, cand_f10, strict=True) if b < 0.5 and c > 0.5)

        pairwise[arm_id] = {
            "matched_tasks": len(matched_tids),
            "mcnemar_pass": {
                "baseline_only": pass_base_only,
                "candidate_only": pass_cand_only,
                "p_value": round(exact_mcnemar_p_value(pass_base_only, pass_cand_only), 6),
            },
            "mcnemar_fast_1_0": {
                "baseline_only": f10_base_only,
                "candidate_only": f10_cand_only,
                "p_value": round(exact_mcnemar_p_value(f10_base_only, f10_cand_only), 6),
            },
            "delta_effective_geomean_ci95": paired_bootstrap_ci(
                base_eff,
                cand_eff,
                agg_fn=_agg_eff_gm,
                n_resamples=n_bootstrap,
                seed=seed,
            ),
            "delta_fast_1_0_ci95": paired_bootstrap_ci(
                base_f10,
                cand_f10,
                agg_fn=_agg_mean,
                n_resamples=n_bootstrap,
                seed=seed + 1,
            ),
            "delta_pass_rate_ci95": paired_bootstrap_ci(
                base_pass,
                cand_pass,
                agg_fn=_agg_mean,
                n_resamples=n_bootstrap,
                seed=seed + 2,
            ),
        }

    md_table = _render_comparison_markdown(arm_summaries, pairwise, eff_baseline)
    return {
        "baseline_arm": eff_baseline,
        "arms": arm_summaries,
        "pairwise_vs_baseline": pairwise,
        "markdown_table": md_table,
    }
