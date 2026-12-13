#!/usr/bin/env python
"""Two-track Multi-Turn Agentic Evaluation Suite (Track A: Seeded SWE + Track B: Holdout KernelForge).

Provides:
  - Track A (`agentic_swe`): 12 deterministic, pure-Python, multi-file debugging/systems/GPU-static tasks
    executed inside ``SeededSweEnvironment(SweEnvironment)`` with hidden edge-case workspace grading.
  - Track B (`agentic_kernelforge`): Fail-closed ``eval_holdout`` loader and adapter converting HaloBench
    targets and Ring-2 Op-DAG JSONL rows into ``KernelForgeEnvironment`` tasks.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_SLICES_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import EnvStep, Trajectory
from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxExecutor
from halo.environments.sandbox.results import run_reporting_faults
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tasks.kernelforge.trajectory_dataset import EVAL_HOLDOUT_SPLITS
from scripts.environments.evaluation.halobench_targets import (
    HaloBenchmarkTarget,
    build_halo_unfused_targets,
    resolve_halobench_target_id,
)

logger = logging.getLogger(__name__)

AGENTIC_EVAL_SPLIT: str = "eval_holdout"
if AGENTIC_EVAL_SPLIT not in EVAL_HOLDOUT_SPLITS:
    raise RuntimeError(f"{AGENTIC_EVAL_SPLIT!r} must remain in EVAL_HOLDOUT_SPLITS")

SWE_BUCKETS: tuple[str, ...] = ("python_debug", "systems_numerical", "gpu_static")

DEFAULT_HALOBENCH_EVAL_IDS: tuple[str, ...] = (
    "inkling2_topk_router",
    "muse_spark_residual_gate",
    "divergences_reverse_kl",
    "head_logprobs_softcap_tile",
)

FORBIDDEN_SANDBOX_FILENAMES: frozenset[str] = frozenset({"main.py", "main.sh"})

_HIDDEN_OUTPUT_LIMIT = 2000

_DTYPE_BYTES: dict[str, int] = {
    "float64": 8,
    "double": 8,
    "int64": 8,
    "long": 8,
    "float32": 4,
    "float": 4,
    "int32": 4,
    "bfloat16": 2,
    "float16": 2,
    "half": 2,
    "int16": 2,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}


# ---------------------------------------------------------------------------
# Track A: Seeded Multi-Turn SWE Environment & Task Schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgenticSweTask:
    """Self-contained multi-file debugging/systems task graded by a hidden workspace test script."""

    task_id: str
    bucket: str
    title: str
    prompt: str
    initial_files: dict[str, str]
    hidden_test_script: str
    gold_patch_files: dict[str, str]
    max_turns: int = 12

    def __post_init__(self) -> None:
        if self.bucket not in SWE_BUCKETS:
            raise ValueError(f"Unknown SWE bucket {self.bucket!r}; expected one of {SWE_BUCKETS}")
        if self.max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {self.max_turns}")
        for mapping_name, files in (
            ("initial_files", self.initial_files),
            ("gold_patch_files", self.gold_patch_files),
        ):
            for rel_path in files:
                norm = rel_path.replace("\\", "/").strip("/")
                if norm in FORBIDDEN_SANDBOX_FILENAMES or Path(norm).name in FORBIDDEN_SANDBOX_FILENAMES:
                    raise ValueError(
                        f"{self.task_id}: {mapping_name} contains forbidden sandbox filename {rel_path!r}"
                    )

    def to_reset_context(self) -> dict[str, Any]:
        """Build the reset context dict passed to ``SeededSweEnvironment.reset``."""
        return {
            "task_id": self.task_id,
            "bucket": self.bucket,
            "title": self.title,
            "initial_files": dict(self.initial_files),
            "hidden_test_script": self.hidden_test_script,
            "dataset_split": AGENTIC_EVAL_SPLIT,
            "is_eval_holdout": True,
        }


class SeededSweEnvironment(SweEnvironment):
    """Multi-turn SWE environment that seeds per-episode workspace files and grades via hidden tests."""

    DEFAULT_MAX_TURNS = 12
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    SEEDED_SWE_SYSTEM_PROMPT = """You are a skilled software engineer working inside an isolated persistent workspace.
You have tools to list, read, and write workspace files, run Python snippets, and run bash commands.

Workflow:
1. Inspect the workspace with `list_files` and `read_file`.
2. Run the starter test suite with `run_bash_command` (e.g. `python3 -m unittest discover -s tests -v 2>&1`).
3. Diagnose the root causes and fix the implementation files in place using `write_file`.
4. Re-run the tests (plus edge-case checks via `run_code` or `run_bash_command`) until everything passes.
5. Provide a concise final summary of your fix without calling further tools.

Notes:
- Do not create or rely on files named `main.py` or `main.sh`, as `run_code` and `run_bash_command` overwrite them.
- Fix the underlying bugs generally rather than hardcoding test inputs."""

    def __init__(
        self,
        *,
        sandbox: SandboxExecutor | None = None,
        sandbox_backend: str | None = "local",
        sandbox_options: dict[str, Any] | None = None,
        max_turns: int = 12,
        code_timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        system_prompt: str | None = None,
        requires_answer: bool = False,
        **kwargs: Any,
    ) -> None:
        eff_backend = None if sandbox is not None else sandbox_backend
        eff_options = (
            None
            if sandbox is not None
            else ({"memory_limit_mb": 0} if sandbox_options is None else dict(sandbox_options))
        )
        super().__init__(
            sandbox=sandbox,
            sandbox_backend=eff_backend,
            sandbox_options=eff_options,
            max_turns=max_turns,
            code_timeout=code_timeout,
            system_prompt=system_prompt or self.SEEDED_SWE_SYSTEM_PROMPT,
            **kwargs,
        )
        self.code_timeout = float(code_timeout)
        # SeededSweEnvironment grades workspaces via context["hidden_test_script"] instead of context["answer"].
        self.requires_answer = bool(requires_answer)
        self._seeded_episodes: set[int] = set()

    def _seed_workspace(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> None:
        episode_id = trajectory.info.get("episode_id")
        if episode_id is None or episode_id in self._seeded_episodes:
            return
        ctx = {**(trajectory.info.get(CONTEXT_KEY) or {}), **(context or {})}
        initial_files = ctx.get("initial_files") or {}
        session = self._session_for(trajectory)
        if isinstance(initial_files, dict):
            for rel_path, content in initial_files.items():
                session.write_file(str(rel_path), str(content))
        self._seeded_episodes.add(episode_id)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        if "episode_id" in trajectory.info:
            self._seed_workspace(trajectory, context)
        return trajectory

    def _register_episode(self, episode_id: int, trajectory: Trajectory, context: dict[str, Any] | None) -> EnvStep:
        step = super()._register_episode(episode_id, trajectory, context)
        self._seed_workspace(trajectory, context)
        return step

    def _release_episode(self, episode_id: int) -> None:
        self._seeded_episodes.discard(episode_id)
        super()._release_episode(episode_id)

    def close(self) -> None:
        self._seeded_episodes.clear()
        super().close()

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        info = trajectory.info
        metrics[SOLVE_RATE_KEY] = float(info.get(SOLVE_RATE_KEY, 0.0))
        metrics["outcome/hidden_test_passed"] = 1.0 if info.get("hidden_test_passed") else 0.0
        metrics["outcome/workspace_fixed_on_cutoff"] = 1.0 if info.get("workspace_fixed_on_cutoff") else 0.0
        return metrics

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        info = trajectory.info
        ctx = {**(info.get(CONTEXT_KEY) or {}), **(context or {})}
        if ctx.get("bucket"):
            info[EPISODE_SLICES_KEY] = {"bucket": str(ctx["bucket"])}

        if self.objective_term is None:
            info[SOLVE_RATE_KEY] = 0.0
            return EpisodeGrade(0.0)

        hidden_test_script = ctx.get("hidden_test_script")
        if not isinstance(hidden_test_script, str) or not hidden_test_script.strip():
            grade = super()._grade_episode(trajectory, context)
            info[SOLVE_RATE_KEY] = 1.0 if grade.objective >= 1.0 else 0.0
            return grade

        self._seed_workspace(trajectory, ctx)
        session = self._session_for(trajectory)
        res = run_reporting_faults(
            session.run,
            hidden_test_script,
            language="python",
            timeout=self.code_timeout,
        )

        output_parts: list[str] = []
        if res.stdout:
            output_parts.append(res.stdout)
        if res.stderr:
            output_parts.append(res.stderr)
        if res.timed_out:
            output_parts.append("[hidden test timed out]")
        if res.agent_fault:
            output_parts.append(f"[sandbox agent fault: {res.agent_fault}]")
        if res.error:
            output_parts.append(f"[sandbox error: {res.error}]")
        combined_output = "\n".join(part for part in output_parts if part)[:_HIDDEN_OUTPUT_LIMIT]

        if res.error is not None:
            info["hidden_test_passed"] = False
            info["hidden_test_exit_code"] = res.returncode
            info["hidden_test_output"] = combined_output
            info["workspace_fixed_on_cutoff"] = False
            info[SOLVE_RATE_KEY] = 0.0
            logger.warning("Hidden SWE grader hit sandbox infra error: %s", res.error)
            return self._invalid_grade(trajectory, f"hidden test sandbox error: {res.error}")

        hidden_passed = bool(res.ok)
        info["hidden_test_passed"] = hidden_passed
        info["hidden_test_exit_code"] = res.returncode
        info["hidden_test_output"] = combined_output

        completed = bool(info.get(COMPLETED_KEY))
        if not completed:
            info["workspace_fixed_on_cutoff"] = hidden_passed
            info[SOLVE_RATE_KEY] = 0.0
            return EpisodeGrade(0.0)

        info["workspace_fixed_on_cutoff"] = False
        info[SOLVE_RATE_KEY] = 1.0 if hidden_passed else 0.0
        return EpisodeGrade(1.0 if hidden_passed else 0.0)


# ---------------------------------------------------------------------------
# Track A Tasks: Bucket 1 — python_debug (4 tasks)
# ---------------------------------------------------------------------------


def _task_lru_ttl_cache() -> AgenticSweTask:
    clock_py = """\
class ManualClock:
    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("seconds must be non-negative")
        self._now += float(seconds)
        return self._now
"""

    buggy_cache_py = """\
from collections import OrderedDict
from typing import Any

from clock import ManualClock


class LruTtlCache:
    \"\"\"Bounded LRU cache with per-entry TTL expiration.\"\"\"

    def __init__(self, capacity: int, default_ttl: float, clock: ManualClock) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if default_ttl <= 0:
            raise ValueError("default_ttl must be > 0")
        self.capacity = int(capacity)
        self.default_ttl = float(default_ttl)
        self.clock = clock
        self._entries: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def _is_expired(self, expires_at: float) -> bool:
        return self.clock.now() >= expires_at

    def purge_expired(self) -> int:
        removed = 0
        for key in list(self._entries.keys()):
            _, expires_at = self._entries[key]
            if self._is_expired(expires_at):
                del self._entries[key]
                removed += 1
        return removed

    def get(self, key: str, default: Any = None) -> Any:
        item = self._entries.get(key)
        if item is None:
            return default
        value, expires_at = item
        if self._is_expired(expires_at):
            del self._entries[key]
            return default
        return value

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        eff_ttl = self.default_ttl if ttl is None else float(ttl)
        expires_at = self.clock.now() + eff_ttl
        if key in self._entries:
            self._entries[key] = (value, expires_at)
            self._entries.move_to_end(key)
            return
        while len(self._entries) >= self.capacity:
            self._entries.popitem(last=False)
        self._entries[key] = (value, expires_at)

    def keys(self) -> list[str]:
        self.purge_expired()
        return list(self._entries.keys())

    def __len__(self) -> int:
        self.purge_expired()
        return len(self._entries)
"""

    gold_cache_py = """\
from collections import OrderedDict
from typing import Any

from clock import ManualClock


class LruTtlCache:
    \"\"\"Bounded LRU cache with per-entry TTL expiration.\"\"\"

    def __init__(self, capacity: int, default_ttl: float, clock: ManualClock) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if default_ttl <= 0:
            raise ValueError("default_ttl must be > 0")
        self.capacity = int(capacity)
        self.default_ttl = float(default_ttl)
        self.clock = clock
        self._entries: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def _is_expired(self, expires_at: float) -> bool:
        return self.clock.now() >= expires_at

    def purge_expired(self) -> int:
        removed = 0
        for key in list(self._entries.keys()):
            _, expires_at = self._entries[key]
            if self._is_expired(expires_at):
                del self._entries[key]
                removed += 1
        return removed

    def get(self, key: str, default: Any = None) -> Any:
        item = self._entries.get(key)
        if item is None:
            return default
        value, expires_at = item
        if self._is_expired(expires_at):
            del self._entries[key]
            return default
        self._entries.move_to_end(key)
        return value

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        eff_ttl = self.default_ttl if ttl is None else float(ttl)
        if eff_ttl <= 0:
            self._entries.pop(key, None)
            return
        self.purge_expired()
        expires_at = self.clock.now() + eff_ttl
        if key in self._entries:
            self._entries[key] = (value, expires_at)
            self._entries.move_to_end(key)
            return
        while len(self._entries) >= self.capacity:
            self._entries.popitem(last=False)
        self._entries[key] = (value, expires_at)

    def keys(self) -> list[str]:
        self.purge_expired()
        return list(self._entries.keys())

    def __len__(self) -> int:
        self.purge_expired()
        return len(self._entries)
"""

    starter_test_py = """\
import unittest

from cache import LruTtlCache
from clock import ManualClock


class TestLruTtlCache(unittest.TestCase):
    def test_get_refreshes_recency(self) -> None:
        clk = ManualClock()
        cache = LruTtlCache(capacity=2, default_ttl=10.0, clock=clk)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.get("a"), 1)
        cache.set("c", 3)
        self.assertEqual(cache.get("a"), 1)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("c"), 3)

    def test_expired_purged_before_eviction(self) -> None:
        clk = ManualClock()
        cache = LruTtlCache(capacity=2, default_ttl=10.0, clock=clk)
        cache.set("live", 1, ttl=20.0)
        cache.set("short", 2, ttl=5.0)
        clk.advance(5.0)
        cache.set("new", 3, ttl=20.0)
        self.assertEqual(cache.get("live"), 1)
        self.assertIsNone(cache.get("short"))
        self.assertEqual(cache.get("new"), 3)


if __name__ == "__main__":
    unittest.main()
"""

    hidden_test = """\
from cache import LruTtlCache
from clock import ManualClock

# 1. Recency refresh across multiple gets
clk = ManualClock(100.0)
c = LruTtlCache(capacity=3, default_ttl=50.0, clock=clk)
c.set("a", 1)
c.set("b", 2)
c.set("c", 3)
assert c.get("a") == 1
assert c.get("b") == 2
c.set("d", 4)
assert c.get("c") is None
assert c.keys() == ["a", "b", "d"]

# 2. Expired MRU entry purged before evicting live LRU entry
clk2 = ManualClock(0.0)
c2 = LruTtlCache(capacity=2, default_ttl=10.0, clock=clk2)
c2.set("keep", "v1", ttl=100.0)
c2.set("ephemeral", "v2", ttl=2.0)
clk2.advance(2.0)  # boundary: now == expires_at -> expired
c2.set("fresh", "v3", ttl=10.0)
assert c2.get("keep") == "v1"
assert c2.get("fresh") == "v3"
assert c2.get("ephemeral") is None
assert len(c2) == 2

# 3. Updating existing key at full capacity refreshes TTL & recency without evicting others
clk3 = ManualClock(0.0)
c3 = LruTtlCache(capacity=2, default_ttl=10.0, clock=clk3)
c3.set("x", 10, ttl=5.0)
c3.set("y", 20, ttl=10.0)
clk3.advance(4.0)
c3.set("x", 11, ttl=10.0)
assert c3.keys() == ["y", "x"]
clk3.advance(3.0)  # t=7: x would have expired at 5 if TTL wasn't updated
assert c3.get("x") == 11
assert c3.get("y") == 20

# 4. Non-positive TTL removes existing key and never evicts live entries
c3.set("x", 99, ttl=0.0)
assert c3.get("x") is None
assert c3.get("y") == 20
c3.set("z", 30, ttl=-1.0)
assert c3.get("z") is None
assert c3.get("y") == 20
print("ALL HIDDEN CHECKS PASSED")
"""

    prompt = (
        "Fix the bugs in `cache.py` (using `clock.py`) for `LruTtlCache`.\n\n"
        "Observed defects:\n"
        "1. `get()` on a live key does not refresh its LRU recency order.\n"
        "2. `set()` evicts live LRU entries before purging already-expired entries.\n"
        "3. `set()` with `ttl <= 0` should immediately remove any existing entry for that key without storing "
        "an expired item or evicting other entries.\n\n"
        "Inspect the workspace files (`clock.py`, `cache.py`, `tests/test_cache.py`), run "
        "`python3 -m unittest discover -s tests -v`, fix `cache.py` in place, verify tests pass, and summarize the fix."
    )
    return AgenticSweTask(
        task_id="swe_lru_ttl_cache",
        bucket="python_debug",
        title="LRU + TTL Cache Eviction & Recency Bug",
        prompt=prompt,
        initial_files={"clock.py": clock_py, "cache.py": buggy_cache_py, "tests/test_cache.py": starter_test_py},
        hidden_test_script=hidden_test,
        gold_patch_files={"cache.py": gold_cache_py},
    )


def _task_dag_scheduler() -> AgenticSweTask:
    buggy_graph_py = """\
class TaskGraph:
    \"\"\"Directed acyclic dependency graph where add_dependency(task, depends_on) means depends_on -> task.\"\"\"

    def __init__(self) -> None:
        self._tasks: set[str] = set()
        self._dependents: dict[str, list[str]] = {}
        self._in_degree: dict[str, int] = {}

    def add_task(self, name: str) -> None:
        if name not in self._tasks:
            self._tasks.add(name)
            self._dependents[name] = []
            self._in_degree[name] = 0

    def add_dependency(self, task: str, depends_on: str) -> None:
        self.add_task(task)
        self.add_task(depends_on)
        self._dependents[depends_on].append(task)
        self._in_degree[task] += 1

    @property
    def tasks(self) -> set[str]:
        return set(self._tasks)

    def in_degrees(self) -> dict[str, int]:
        return dict(self._in_degree)

    def dependents(self, task: str) -> list[str]:
        return list(self._dependents.get(task, ()))
"""

    gold_graph_py = """\
class TaskGraph:
    \"\"\"Directed acyclic dependency graph where add_dependency(task, depends_on) means depends_on -> task.\"\"\"

    def __init__(self) -> None:
        self._tasks: set[str] = set()
        self._dependents: dict[str, set[str]] = {}
        self._in_degree: dict[str, int] = {}

    def add_task(self, name: str) -> None:
        if name not in self._tasks:
            self._tasks.add(name)
            self._dependents[name] = set()
            self._in_degree[name] = 0

    def add_dependency(self, task: str, depends_on: str) -> None:
        self.add_task(task)
        self.add_task(depends_on)
        if task not in self._dependents[depends_on]:
            self._dependents[depends_on].add(task)
            self._in_degree[task] += 1

    @property
    def tasks(self) -> set[str]:
        return set(self._tasks)

    def in_degrees(self) -> dict[str, int]:
        return dict(self._in_degree)

    def dependents(self, task: str) -> list[str]:
        return sorted(self._dependents.get(task, ()))
"""

    buggy_scheduler_py = """\
from collections import deque

from graph import TaskGraph


class CycleError(ValueError):
    \"\"\"Raised when a dependency cycle prevents a valid topological schedule.\"\"\"


def schedule_tasks(graph: TaskGraph) -> list[str]:
    in_deg = graph.in_degrees()
    ready = deque(sorted(t for t, deg in in_deg.items() if deg == 0))
    order: list[str] = []
    while ready:
        current = ready.popleft()
        order.append(current)
        for nxt in graph.dependents(current):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                ready.append(nxt)
    return order
"""

    gold_scheduler_py = """\
import heapq

from graph import TaskGraph


class CycleError(ValueError):
    \"\"\"Raised when a dependency cycle prevents a valid topological schedule.\"\"\"


def schedule_tasks(graph: TaskGraph) -> list[str]:
    in_deg = graph.in_degrees()
    ready = [t for t, deg in in_deg.items() if deg == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        current = heapq.heappop(ready)
        order.append(current)
        for nxt in graph.dependents(current):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                heapq.heappush(ready, nxt)
    if len(order) != len(in_deg):
        raise CycleError("Task graph contains a dependency cycle")
    return order
"""

    starter_test_py = """\
import unittest

from graph import TaskGraph
from scheduler import CycleError, schedule_tasks


class TestDagScheduler(unittest.TestCase):
    def test_lexicographic_tie_breaking_when_unlocked_dynamically(self) -> None:
        g = TaskGraph()
        g.add_task("c")
        g.add_dependency("a", "b")
        # Initially ready: b, c -> pick b -> unlocks a -> ready: a, c -> must pick a before c!
        self.assertEqual(schedule_tasks(g), ["b", "a", "c"])

    def test_cycle_raises_error(self) -> None:
        g = TaskGraph()
        g.add_dependency("a", "b")
        g.add_dependency("b", "a")
        with self.assertRaises(CycleError):
            schedule_tasks(g)


if __name__ == "__main__":
    unittest.main()
"""

    hidden_test = """\
from graph import TaskGraph
from scheduler import CycleError, schedule_tasks

# 1. Empty graph
assert schedule_tasks(TaskGraph()) == []

# 2. Dynamic lexicographic priority queue across multi-level unlocks
g = TaskGraph()
g.add_task("z")
g.add_task("m")
g.add_dependency("d", "m")
g.add_dependency("a", "d")
g.add_dependency("c", "m")
# Ready: m, z -> m unlocks c, d -> ready: c, d, z -> c -> d unlocks a -> ready: a, z -> a -> z
assert schedule_tasks(g) == ["m", "c", "d", "a", "z"]

# 3. Duplicate dependency edges must be deduplicated cleanly
g_dup = TaskGraph()
g_dup.add_dependency("build", "fetch")
g_dup.add_dependency("build", "fetch")
g_dup.add_dependency("test", "build")
assert schedule_tasks(g_dup) == ["fetch", "build", "test"]

# 4. Self-loop raises CycleError
g_self = TaskGraph()
g_self.add_dependency("x", "x")
try:
    schedule_tasks(g_self)
    raise AssertionError("expected CycleError on self-loop")
except CycleError:
    pass

# 5. Disconnected cycle with valid acyclic prefix must still raise CycleError
g_partial = TaskGraph()
g_partial.add_dependency("init_done", "init")
g_partial.add_dependency("loop_a", "loop_b")
g_partial.add_dependency("loop_b", "loop_c")
g_partial.add_dependency("loop_c", "loop_a")
try:
    schedule_tasks(g_partial)
    raise AssertionError("expected CycleError on partial cycle")
except CycleError:
    pass

print("ALL HIDDEN CHECKS PASSED")
"""

    prompt = (
        "Fix the topological DAG scheduler bugs across `graph.py` and `scheduler.py`.\n\n"
        "Requirements:\n"
        "1. `schedule_tasks(graph)` must always pick the lexicographically smallest currently ready task "
        "(using a min-heap priority queue, not a FIFO deque).\n"
        "2. Any cycle (direct, indirect, self-loop, or disconnected component cycle) must raise `CycleError`.\n"
        "3. Duplicate `add_dependency(task, depends_on)` calls must be idempotent rather than inflating in-degrees.\n\n"
        "Inspect workspace files, run `python3 -m unittest discover -s tests -v`, fix the bugs in place, "
        "verify tests pass, and summarize the fix."
    )
    return AgenticSweTask(
        task_id="swe_dag_scheduler",
        bucket="python_debug",
        title="DAG Scheduler Priority Tie-Break, Cycles & Duplicate Edges",
        prompt=prompt,
        initial_files={
            "graph.py": buggy_graph_py,
            "scheduler.py": buggy_scheduler_py,
            "tests/test_scheduler.py": starter_test_py,
        },
        hidden_test_script=hidden_test,
        gold_patch_files={"graph.py": gold_graph_py, "scheduler.py": gold_scheduler_py},
    )


def _task_interval_merger() -> AgenticSweTask:
    buggy_intervals_py = """\
class IntervalSet:
    \"\"\"Disjoint, sorted half-open integer intervals [start, end) with start < end.\"\"\"

    def __init__(self) -> None:
        self._items: list[tuple[int, int]] = []

    def add(self, start: int, end: int) -> None:
        if start >= end:
            return
        raw = sorted([*self._items, (int(start), int(end))])
        merged: list[tuple[int, int]] = []
        for s, e in raw:
            if not merged or s >= merged[-1][1]:
                merged.append((s, e))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        self._items = merged

    def remove(self, start: int, end: int) -> None:
        if start >= end:
            return
        updated: list[tuple[int, int]] = []
        for s, e in self._items:
            if e <= start or s >= end:
                updated.append((s, e))
            elif s < start:
                updated.append((s, start))
            elif e > end:
                updated.append((end, e))
        self._items = updated

    def intervals(self) -> list[tuple[int, int]]:
        return list(self._items)

    def total_length(self) -> int:
        return sum(e - s for s, e in self._items)
"""

    gold_intervals_py = """\
class IntervalSet:
    \"\"\"Disjoint, sorted half-open integer intervals [start, end) with start < end.\"\"\"

    def __init__(self) -> None:
        self._items: list[tuple[int, int]] = []

    def add(self, start: int, end: int) -> None:
        if start >= end:
            return
        raw = sorted([*self._items, (int(start), int(end))])
        merged: list[tuple[int, int]] = []
        for s, e in raw:
            if not merged or s > merged[-1][1]:
                merged.append((s, e))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        self._items = merged

    def remove(self, start: int, end: int) -> None:
        if start >= end:
            return
        updated: list[tuple[int, int]] = []
        for s, e in self._items:
            if e <= start or s >= end:
                updated.append((s, e))
            else:
                if s < start:
                    updated.append((s, start))
                if e > end:
                    updated.append((end, e))
        self._items = updated

    def intervals(self) -> list[tuple[int, int]]:
        return list(self._items)

    def total_length(self) -> int:
        return sum(e - s for s, e in self._items)
"""

    buggy_query_py = """\
from intervals import IntervalSet


def contains_point(iset: IntervalSet, x: int) -> bool:
    return any(s <= x <= e for s, e in iset.intervals())


def covered_length(iset: IntervalSet, start: int, end: int) -> int:
    if start >= end:
        return 0
    total = 0
    for s, e in iset.intervals():
        lo = max(s, start)
        hi = min(e, end)
        if lo < hi:
            total += hi - lo
    return total


def gaps(iset: IntervalSet, start: int, end: int) -> list[tuple[int, int]]:
    if start >= end:
        return []
    result: list[tuple[int, int]] = []
    cursor = start
    for s, e in iset.intervals():
        if e <= cursor:
            continue
        if s >= end:
            break
        if s > cursor:
            result.append((cursor, s))
        cursor = max(cursor, min(e, end))
    if cursor < end:
        result.append((cursor, end))
    return result
"""

    gold_query_py = """\
from intervals import IntervalSet


def contains_point(iset: IntervalSet, x: int) -> bool:
    return any(s <= x < e for s, e in iset.intervals())


def covered_length(iset: IntervalSet, start: int, end: int) -> int:
    if start >= end:
        return 0
    total = 0
    for s, e in iset.intervals():
        lo = max(s, start)
        hi = min(e, end)
        if lo < hi:
            total += hi - lo
    return total


def gaps(iset: IntervalSet, start: int, end: int) -> list[tuple[int, int]]:
    if start >= end:
        return []
    result: list[tuple[int, int]] = []
    cursor = start
    for s, e in iset.intervals():
        if e <= cursor:
            continue
        if s >= end:
            break
        if s > cursor:
            result.append((cursor, s))
        cursor = max(cursor, min(e, end))
    if cursor < end:
        result.append((cursor, end))
    return result
"""

    starter_test_py = """\
import unittest

from intervals import IntervalSet
from query import contains_point, gaps


class TestIntervalSet(unittest.TestCase):
    def test_adjacent_intervals_merge(self) -> None:
        iset = IntervalSet()
        iset.add(1, 3)
        iset.add(3, 5)
        self.assertEqual(iset.intervals(), [(1, 5)])

    def test_remove_splits_enclosing_interval(self) -> None:
        iset = IntervalSet()
        iset.add(0, 10)
        iset.remove(3, 7)
        self.assertEqual(iset.intervals(), [(0, 3), (7, 10)])
        self.assertTrue(contains_point(iset, 0))
        self.assertFalse(contains_point(iset, 3))
        self.assertEqual(gaps(iset, 0, 10), [(3, 7)])


if __name__ == "__main__":
    unittest.main()
"""

    hidden_test = """\
from intervals import IntervalSet
from query import contains_point, covered_length, gaps

iset = IntervalSet()
iset.add(5, 5)  # empty no-op
iset.add(8, 2)  # inverted no-op
assert iset.intervals() == []

# Adjacent and bridging merges with negative coordinates
iset.add(-10, -5)
iset.add(-5, 0)
iset.add(2, 4)
iset.add(4, 6)
assert iset.intervals() == [(-10, 0), (2, 6)]
iset.add(0, 2)
assert iset.intervals() == [(-10, 6)]

# Multi-split removal
iset.remove(-4, -1)
iset.remove(1, 3)
assert iset.intervals() == [(-10, -4), (-1, 1), (3, 6)]
assert iset.total_length() == 6 + 2 + 3

# Half-open point checks
assert contains_point(iset, -10) is True
assert contains_point(iset, -4) is False
assert contains_point(iset, -1) is True
assert contains_point(iset, 1) is False
assert contains_point(iset, 6) is False

# Remove spanning across multiple intervals
iset.remove(-5, 4)
assert iset.intervals() == [(-10, -5), (4, 6)]
assert covered_length(iset, -8, 5) == 3 + 1
assert gaps(iset, -8, 5) == [(-5, 4)]

# Empty remove is no-op
iset.remove(4, 4)
assert iset.intervals() == [(-10, -5), (4, 6)]
print("ALL HIDDEN CHECKS PASSED")
"""

    prompt = (
        "Fix the half-open `[start, end)` interval set bugs across `intervals.py` and `query.py`.\n\n"
        "Observed defects:\n"
        "1. Adjacent intervals like `[1, 3)` and `[3, 5)` fail to merge into `[1, 5)`.\n"
        "2. `remove(start, end)` drops the right remainder when subtracting strictly from the middle of an interval.\n"
        "3. `contains_point(iset, x)` treats intervals as closed `[s, e]` instead of half-open `[s, e)`.\n\n"
        "Inspect workspace files, run `python3 -m unittest discover -s tests -v`, fix the bugs in place, "
        "verify tests pass, and summarize the fix."
    )
    return AgenticSweTask(
        task_id="swe_interval_merger",
        bucket="python_debug",
        title="Half-Open Interval Set Merge, Split & Membership Bugs",
        prompt=prompt,
        initial_files={
            "intervals.py": buggy_intervals_py,
            "query.py": buggy_query_py,
            "tests/test_intervals.py": starter_test_py,
        },
        hidden_test_script=hidden_test,
        gold_patch_files={"intervals.py": gold_intervals_py, "query.py": gold_query_py},
    )


def _task_config_interpolator() -> AgenticSweTask:
    buggy_parser_py = """\
import re

_VAR_RE = re.compile(r"\\$\\{([A-Za-z_][A-Za-z0-9_]*)\\}")


def tokenize_template(text: str) -> list[tuple[str, str]]:
    \"\"\"Return a list of ('literal', text) and ('var', name) tokens.\"\"\"
    tokens: list[tuple[str, str]] = []
    pos = 0
    for match in _VAR_RE.finditer(text):
        if match.start() > pos:
            tokens.append(("literal", text[pos : match.start()]))
        tokens.append(("var", match.group(1)))
        pos = match.end()
    if pos < len(text):
        tokens.append(("literal", text[pos:]))
    return tokens
"""

    gold_parser_py = """\
import re

_TOKEN_RE = re.compile(r"\\$\\$|\\$\\{([A-Za-z_][A-Za-z0-9_]*)\\}")


def tokenize_template(text: str) -> list[tuple[str, str]]:
    \"\"\"Return a list of ('literal', text) and ('var', name) tokens, handling '$$' as literal '$'.\"\"\"
    tokens: list[tuple[str, str]] = []
    pos = 0
    for match in _TOKEN_RE.finditer(text):
        if match.start() > pos:
            tokens.append(("literal", text[pos : match.start()]))
        var_name = match.group(1)
        if var_name is None:
            tokens.append(("literal", "$"))
        else:
            tokens.append(("var", var_name))
        pos = match.end()
    if pos < len(text):
        tokens.append(("literal", text[pos:]))
    return tokens
"""

    buggy_resolver_py = """\
from parser import tokenize_template


class CircularReferenceError(ValueError):
    \"\"\"Raised when configuration variables reference each other in a cycle.\"\"\"


class MissingVariableError(KeyError):
    \"\"\"Raised when a template references an undefined configuration variable.\"\"\"


def resolve_config(raw: dict[str, str]) -> dict[str, str]:
    cache: dict[str, str] = {}

    def _resolve_key(key: str) -> str:
        if key in cache:
            return cache[key]
        if key not in raw:
            raise MissingVariableError(key)
        parts: list[str] = []
        for kind, val in tokenize_template(raw[key]):
            if kind == "literal":
                parts.append(val)
            else:
                parts.append(_resolve_key(val))
        resolved = "".join(parts)
        cache[key] = resolved
        return resolved

    return {k: _resolve_key(k) for k in raw}
"""

    gold_resolver_py = """\
from parser import tokenize_template


class CircularReferenceError(ValueError):
    \"\"\"Raised when configuration variables reference each other in a cycle.\"\"\"


class MissingVariableError(KeyError):
    \"\"\"Raised when a template references an undefined configuration variable.\"\"\"


def resolve_config(raw: dict[str, str]) -> dict[str, str]:
    cache: dict[str, str] = {}
    visiting: set[str] = set()

    def _resolve_key(key: str) -> str:
        if key in cache:
            return cache[key]
        if key not in raw:
            raise MissingVariableError(key)
        if key in visiting:
            raise CircularReferenceError(f"Circular config reference involving {key!r}")
        visiting.add(key)
        try:
            parts: list[str] = []
            for kind, val in tokenize_template(raw[key]):
                if kind == "literal":
                    parts.append(val)
                else:
                    parts.append(_resolve_key(val))
            resolved = "".join(parts)
            cache[key] = resolved
            return resolved
        finally:
            visiting.discard(key)

    return {k: _resolve_key(k) for k in raw}
"""

    starter_test_py = """\
import unittest

from resolver import CircularReferenceError, resolve_config


class TestConfigInterpolator(unittest.TestCase):
    def test_escaped_dollar_is_literal(self) -> None:
        cfg = {"host": "localhost", "pattern": "$${host}", "price": "$$100"}
        resolved = resolve_config(cfg)
        self.assertEqual(resolved["pattern"], "${host}")
        self.assertEqual(resolved["price"], "$100")

    def test_cycle_raises_circular_reference_error(self) -> None:
        cfg = {"a": "${b}", "b": "${a}"}
        with self.assertRaises(CircularReferenceError):
            resolve_config(cfg)


if __name__ == "__main__":
    unittest.main()
"""

    hidden_test = """\
from resolver import CircularReferenceError, MissingVariableError, resolve_config

# 1. Chained + diamond DAG resolution (diamond must NOT raise cycle error)
cfg = {
    "env": "prod",
    "region": "us-east",
    "prefix": "${env}-${region}",
    "db": "${prefix}-db",
    "cache": "${prefix}-cache",
    "summary": "${db}:${cache}:${prefix}",
}
out = resolve_config(cfg)
assert out["summary"] == "prod-us-east-db:prod-us-east-cache:prod-us-east"

# 2. Escaped $$ edge cases: $${x}, $$${x}, $$$$, and no double-interpolation downstream
esc = {
    "x": "VAL",
    "lit": "$${x}",
    "dollar_then_var": "$$${x}",
    "two_dollars": "$$$$",
    "downstream": "wrap(${lit})",
}
out_esc = resolve_config(esc)
assert out_esc["lit"] == "${x}"
assert out_esc["dollar_then_var"] == "$VAL"
assert out_esc["two_dollars"] == "$$"
assert out_esc["downstream"] == "wrap(${x})"

# 3. Direct self-cycle and 3-node cycle raise CircularReferenceError (not RecursionError)
for bad in ({"a": "${a}"}, {"a": "${b}", "b": "${c}", "c": "${a}"}):
    try:
        resolve_config(bad)
        raise AssertionError("expected CircularReferenceError")
    except CircularReferenceError:
        pass

# 4. Missing variable raises MissingVariableError
try:
    resolve_config({"a": "${nope}"})
    raise AssertionError("expected MissingVariableError")
except MissingVariableError:
    pass

print("ALL HIDDEN CHECKS PASSED")
"""

    prompt = (
        "Fix the configuration template interpolation bugs in `parser.py` and `resolver.py`.\n\n"
        "Requirements:\n"
        "1. `$$` must be unescaped to a single literal `$` left-to-right before variable expansion, so "
        "`$${foo}` yields literal `${foo}`, `$$${foo}` yields `$` + value of `foo`, and `$$$$` yields `$$`.\n"
        "2. Downstream references to a resolved value containing literal `${...}` must NOT re-interpolate it.\n"
        "3. Direct and indirect cycles must raise `CircularReferenceError` (never `RecursionError`), while "
        "shared diamond references must resolve cleanly.\n"
        "4. Undefined `${var}` references must raise `MissingVariableError`.\n\n"
        "Inspect workspace files, run `python3 -m unittest discover -s tests -v`, fix the bugs in place, "
        "verify tests pass, and summarize the fix."
    )
    return AgenticSweTask(
        task_id="swe_config_interpolator",
        bucket="python_debug",
        title="Recursive Config Interpolator Escape & Cycle Bugs",
        prompt=prompt,
        initial_files={
            "parser.py": buggy_parser_py,
            "resolver.py": buggy_resolver_py,
            "tests/test_config.py": starter_test_py,
        },
        hidden_test_script=hidden_test,
        gold_patch_files={"parser.py": gold_parser_py, "resolver.py": gold_resolver_py},
    )


# ---------------------------------------------------------------------------
# Track A Tasks: Bucket 2 — systems_numerical (4 tasks)
# ---------------------------------------------------------------------------


def _task_ring_buffer_wrap() -> AgenticSweTask:
    buggy_ringbuf_py = """\
from typing import Any


class BufferFullError(OverflowError):
    \"\"\"Raised when pushing to a full non-overwriting ring buffer.\"\"\"


class BufferEmptyError(IndexError):
    \"\"\"Raised when popping or peeking from an empty ring buffer.\"\"\"


class RingBuffer:
    \"\"\"Bounded circular FIFO ring buffer.\"\"\"

    def __init__(self, capacity: int, overwrite: bool = False) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.overwrite = bool(overwrite)
        self._buf: list[Any] = [None] * self.capacity
        self._head = 0
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def is_full(self) -> bool:
        return self._count == self.capacity

    def push(self, item: Any) -> None:
        if self._count == self.capacity:
            if not self.overwrite:
                raise BufferFullError("ring buffer is full")
            self._buf[self._head] = item
            return
        tail = (self._head + self._count) % self.capacity
        self._buf[tail] = item
        self._count += 1

    def extend(self, items: list[Any]) -> None:
        for item in items:
            self.push(item)

    def pop(self) -> Any:
        if self._count == 0:
            raise BufferEmptyError("ring buffer is empty")
        val = self._buf[self._head]
        self._buf[self._head] = None
        self._head = (self._head + 1) % self.capacity
        self._count -= 1
        return val

    def peek(self) -> Any:
        if self._count == 0:
            raise BufferEmptyError("ring buffer is empty")
        return self._buf[self._head]

    def to_list(self) -> list[Any]:
        return [self._buf[(self._head + i) % self.capacity] for i in range(self._count)]

    def slice(self, start: int | None = None, stop: int | None = None) -> list[Any]:
        s = 0 if start is None else start
        e = self._count if stop is None else stop
        return self._buf[self._head + s : self._head + e]
"""

    gold_ringbuf_py = """\
from typing import Any


class BufferFullError(OverflowError):
    \"\"\"Raised when pushing to a full non-overwriting ring buffer.\"\"\"


class BufferEmptyError(IndexError):
    \"\"\"Raised when popping or peeking from an empty ring buffer.\"\"\"


class RingBuffer:
    \"\"\"Bounded circular FIFO ring buffer.\"\"\"

    def __init__(self, capacity: int, overwrite: bool = False) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.overwrite = bool(overwrite)
        self._buf: list[Any] = [None] * self.capacity
        self._head = 0
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def is_full(self) -> bool:
        return self._count == self.capacity

    def push(self, item: Any) -> None:
        if self._count == self.capacity:
            if not self.overwrite:
                raise BufferFullError("ring buffer is full")
            self._buf[self._head] = item
            self._head = (self._head + 1) % self.capacity
            return
        tail = (self._head + self._count) % self.capacity
        self._buf[tail] = item
        self._count += 1

    def extend(self, items: list[Any]) -> None:
        for item in items:
            self.push(item)

    def pop(self) -> Any:
        if self._count == 0:
            raise BufferEmptyError("ring buffer is empty")
        val = self._buf[self._head]
        self._buf[self._head] = None
        self._head = (self._head + 1) % self.capacity
        self._count -= 1
        return val

    def peek(self) -> Any:
        if self._count == 0:
            raise BufferEmptyError("ring buffer is empty")
        return self._buf[self._head]

    def to_list(self) -> list[Any]:
        return [self._buf[(self._head + i) % self.capacity] for i in range(self._count)]

    def slice(self, start: int | None = None, stop: int | None = None) -> list[Any]:
        s, e, _ = slice(start, stop).indices(self._count)
        return [self._buf[(self._head + i) % self.capacity] for i in range(s, e)]
"""

    starter_test_py = """\
import unittest

from ringbuf import RingBuffer


class TestRingBuffer(unittest.TestCase):
    def test_overwrite_advances_head_in_fifo_order(self) -> None:
        rb = RingBuffer(capacity=3, overwrite=True)
        rb.extend([1, 2, 3, 4, 5])
        self.assertEqual(rb.to_list(), [3, 4, 5])
        self.assertEqual(rb.pop(), 3)

    def test_slice_across_wrap_boundary(self) -> None:
        rb = RingBuffer(capacity=4, overwrite=True)
        rb.extend([10, 20, 30, 40, 50, 60])
        self.assertEqual(rb.slice(1, 4), [40, 50, 60])


if __name__ == "__main__":
    unittest.main()
"""

    hidden_test = """\
from ringbuf import BufferEmptyError, BufferFullError, RingBuffer

# 1. Overwrite over multiple full revolutions
rb = RingBuffer(capacity=4, overwrite=True)
for i in range(15):
    rb.push(i)
assert len(rb) == 4
assert rb.is_full() is True
assert rb.to_list() == [11, 12, 13, 14]
assert rb.slice(0, 4) == [11, 12, 13, 14]
assert rb.slice(-2, None) == [13, 14]
assert rb.slice(1, -1) == [12, 13]
assert rb.slice(3, 1) == []
assert rb.slice(-100, 100) == [11, 12, 13, 14]

# 2. Interleaved pop + push wrap-around
assert rb.pop() == 11
assert rb.pop() == 12
rb.push(15)
assert rb.to_list() == [13, 14, 15]
assert rb.slice(0, 3) == [13, 14, 15]
assert rb.peek() == 13

# 3. Non-overwriting buffer raises BufferFullError
rb_strict = RingBuffer(capacity=2, overwrite=False)
rb_strict.push("a")
rb_strict.push("b")
try:
    rb_strict.push("c")
    raise AssertionError("expected BufferFullError")
except BufferFullError:
    pass
assert rb_strict.pop() == "a"
rb_strict.push("c")
assert rb_strict.to_list() == ["b", "c"]
assert rb_strict.slice(0, 2) == ["b", "c"]

# 4. Capacity=1 edge case and empty errors
rb1 = RingBuffer(capacity=1, overwrite=True)
rb1.push("first")
rb1.push("second")
assert rb1.to_list() == ["second"]
assert rb1.pop() == "second"
try:
    rb1.pop()
    raise AssertionError("expected BufferEmptyError")
except BufferEmptyError:
    pass
print("ALL HIDDEN CHECKS PASSED")
"""

    prompt = (
        "Fix the circular wrap-around bugs in `ringbuf.py` for `RingBuffer`.\n\n"
        "Observed defects:\n"
        "1. When `overwrite=True` and the buffer is full, `push()` overwrites the oldest slot without advancing "
        "`_head`, breaking FIFO order.\n"
        "2. `slice(start, stop)` indexes directly into the physical backing array instead of wrapping modulo "
        "`capacity` and supporting standard Python slice semantics (negative/clamped/None bounds).\n\n"
        "Inspect workspace files, run `python3 -m unittest discover -s tests -v`, fix `ringbuf.py` in place, "
        "verify tests pass, and summarize the fix."
    )
    return AgenticSweTask(
        task_id="swe_ring_buffer_wrap",
        bucket="systems_numerical",
        title="Circular Ring Buffer Overwrite & Wrap-Around Slice Bugs",
        prompt=prompt,
        initial_files={"ringbuf.py": buggy_ringbuf_py, "tests/test_ringbuf.py": starter_test_py},
        hidden_test_script=hidden_test,
        gold_patch_files={"ringbuf.py": gold_ringbuf_py},
    )


def _task_logsumexp_stability() -> AgenticSweTask:
    buggy_math_ops_py = """\
import math
from collections.abc import Sequence


def logsumexp(xs: Sequence[float]) -> float:
    if not xs:
        raise ValueError("logsumexp requires a non-empty sequence")
    return math.log(sum(math.exp(x) for x in xs))


def log_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")
    scaled = [float(x) / float(temperature) for x in logits]
    lse = logsumexp(scaled)
    return [z - lse for z in scaled]


def reverse_kl(
    student_logits: Sequence[float],
    teacher_logits: Sequence[float],
    temperature: float = 1.0,
) -> float:
    if len(student_logits) != len(teacher_logits):
        raise ValueError("logit lengths must match")
    lp_s = log_softmax(student_logits, temperature=temperature)
    lp_t = log_softmax(teacher_logits, temperature=temperature)
    total = sum(math.exp(s) * (s - t) for s, t in zip(lp_s, lp_t, strict=True))
    return total * float(temperature)


def generalized_jsd(
    student_logits: Sequence[float],
    teacher_logits: Sequence[float],
    beta: float = 0.5,
    temperature: float = 1.0,
) -> float:
    if len(student_logits) != len(teacher_logits):
        raise ValueError("logit lengths must match")
    if not (0.0 <= beta <= 1.0):
        raise ValueError("beta must be in [0, 1]")
    if beta == 0.0 or beta == 1.0:
        return 0.0
    lp_s = log_softmax(student_logits, temperature=temperature)
    lp_t = log_softmax(teacher_logits, temperature=temperature)
    log_b = math.log(beta)
    log_1mb = math.log1p(-beta)
    total = 0.0
    for s, t in zip(lp_s, lp_t, strict=True):
        m = logsumexp([t + log_b, s + log_1mb])
        total += beta * math.exp(t) * (t - m) + (1.0 - beta) * math.exp(s) * (s - m)
    return total * float(temperature)
"""

    gold_math_ops_py = """\
import math
from collections.abc import Sequence


def logsumexp(xs: Sequence[float]) -> float:
    if not xs:
        raise ValueError("logsumexp requires a non-empty sequence")
    m = max(xs)
    if math.isinf(m) and m < 0:
        return float("-inf")
    return m + math.log(sum(math.exp(x - m) for x in xs))


def log_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")
    if not logits:
        raise ValueError("log_softmax requires a non-empty sequence")
    inv_t = 1.0 / float(temperature)
    scaled = [float("-inf") if (math.isinf(x) and x < 0) else float(x) * inv_t for x in logits]
    lse = logsumexp(scaled)
    if math.isinf(lse) and lse < 0:
        return [float("-inf") for _ in scaled]
    return [float("-inf") if (math.isinf(z) and z < 0) else z - lse for z in scaled]


def reverse_kl(
    student_logits: Sequence[float],
    teacher_logits: Sequence[float],
    temperature: float = 1.0,
) -> float:
    if len(student_logits) != len(teacher_logits):
        raise ValueError("logit lengths must match")
    lp_s = log_softmax(student_logits, temperature=temperature)
    lp_t = log_softmax(teacher_logits, temperature=temperature)
    total = 0.0
    for s, t in zip(lp_s, lp_t, strict=True):
        if math.isinf(s) and s < 0:
            continue
        total += math.exp(s) * (s - t)
    return total * (float(temperature) ** 2)


def generalized_jsd(
    student_logits: Sequence[float],
    teacher_logits: Sequence[float],
    beta: float = 0.5,
    temperature: float = 1.0,
) -> float:
    if len(student_logits) != len(teacher_logits):
        raise ValueError("logit lengths must match")
    if not (0.0 <= beta <= 1.0):
        raise ValueError("beta must be in [0, 1]")
    if beta == 0.0 or beta == 1.0:
        return 0.0
    lp_s = log_softmax(student_logits, temperature=temperature)
    lp_t = log_softmax(teacher_logits, temperature=temperature)
    log_b = math.log(beta)
    log_1mb = math.log1p(-beta)
    total = 0.0
    for s, t in zip(lp_s, lp_t, strict=True):
        s_neg_inf = math.isinf(s) and s < 0
        t_neg_inf = math.isinf(t) and t < 0
        if s_neg_inf and t_neg_inf:
            continue
        m = logsumexp([t + log_b if not t_neg_inf else float("-inf"), s + log_1mb if not s_neg_inf else float("-inf")])
        if not t_neg_inf:
            total += beta * math.exp(t) * (t - m)
        if not s_neg_inf:
            total += (1.0 - beta) * math.exp(s) * (s - m)
    return total * (float(temperature) ** 2)
"""

    starter_test_py = """\
import math
import unittest

from math_ops import generalized_jsd, logsumexp, reverse_kl


class TestMathOps(unittest.TestCase):
    def test_logsumexp_large_logits(self) -> None:
        val = logsumexp([1000.0, 1000.0])
        self.assertAlmostEqual(val, 1000.0 + math.log(2.0), places=9)

    def test_masked_neginf_and_temperature_squared(self) -> None:
        s = [2.0, 0.5, float("-inf")]
        t = [1.0, 1.5, float("-inf")]
        kl_t2 = reverse_kl(s, t, temperature=2.0)
        kl_scaled_t1 = reverse_kl([x / 2.0 for x in s], [x / 2.0 for x in t], temperature=1.0)
        self.assertFalse(math.isnan(kl_t2))
        self.assertAlmostEqual(kl_t2, 4.0 * kl_scaled_t1, places=9)

        jsd_t2 = generalized_jsd(s, t, beta=0.5, temperature=2.0)
        jsd_scaled_t1 = generalized_jsd([x / 2.0 for x in s], [x / 2.0 for x in t], beta=0.5, temperature=1.0)
        self.assertFalse(math.isnan(jsd_t2))
        self.assertAlmostEqual(jsd_t2, 4.0 * jsd_scaled_t1, places=9)


if __name__ == "__main__":
    unittest.main()
"""

    hidden_test = """\
import math
from math_ops import generalized_jsd, log_softmax, logsumexp, reverse_kl

# 1. Extreme positive and negative logits + all -inf
assert abs(logsumexp([1000.0, 1000.0, 1000.0]) - (1000.0 + math.log(3.0))) < 1e-9
assert abs(logsumexp([-1000.0, -1000.0]) - (-1000.0 + math.log(2.0))) < 1e-9
assert logsumexp([float("-inf"), float("-inf")]) == float("-inf")

# 2. log_softmax shift invariance and -inf preservation
lp1 = log_softmax([1.0, 3.0, float("-inf")], temperature=1.5)
lp2 = log_softmax([5001.0, 5003.0, float("-inf")], temperature=1.5)
assert abs(lp1[0] - lp2[0]) < 1e-9 and abs(lp1[1] - lp2[1]) < 1e-9
assert lp1[2] == float("-inf") and lp2[2] == float("-inf")
assert abs(math.exp(lp1[0]) + math.exp(lp1[1]) - 1.0) < 1e-12

# 3. reverse_kl & generalized_jsd with large logits, -inf padding, and T^2 scaling
s = [1002.0, 1000.5, 999.0, float("-inf")]
t = [1001.0, 1001.5, 1000.0, float("-inf")]
kl_15 = reverse_kl(s, t, temperature=1.5)
kl_base = reverse_kl([x / 1.5 for x in s], [x / 1.5 for x in t], temperature=1.0)
assert math.isfinite(kl_15) and kl_15 > 0.0
assert abs(kl_15 - (1.5 ** 2) * kl_base) < 1e-9
assert abs(reverse_kl(s, s, temperature=1.5)) < 1e-12

# 4. Generalized JSD beta symmetry: JSD(s, t, beta) == JSD(t, s, 1 - beta)
j1 = generalized_jsd(s, t, beta=0.25, temperature=1.5)
j2 = generalized_jsd(t, s, beta=0.75, temperature=1.5)
assert math.isfinite(j1) and j1 > 0.0
assert abs(j1 - j2) < 1e-9
assert abs(generalized_jsd(s, s, beta=0.3, temperature=2.0)) < 1e-12
assert generalized_jsd(s, t, beta=0.0, temperature=2.0) == 0.0
assert generalized_jsd(s, t, beta=1.0, temperature=2.0) == 0.0

# 5. Disjoint -inf support in JSD (student finite where teacher is -inf) must stay finite!
j_asym = generalized_jsd([1.0, 0.0], [1.0, float("-inf")], beta=0.5, temperature=1.0)
assert math.isfinite(j_asym) and j_asym > 0.0
print("ALL HIDDEN CHECKS PASSED")
"""

    prompt = (
        "Fix the numerical stability and temperature-scaling bugs in `math_ops.py`.\n\n"
        "Observed defects:\n"
        "1. `logsumexp` overflows on large logits (e.g. `+1000`), underflows on `-1000`, and fails on all-`-inf` inputs.\n"
        "2. `log_softmax`, `reverse_kl`, and `generalized_jsd` produce `NaN` when entries are masked with `-inf` "
        "(0 * (-inf - -inf) must contribute 0).\n"
        "3. `reverse_kl` and `generalized_jsd` multiply by `temperature` instead of `temperature ** 2`.\n\n"
        "Inspect workspace files, run `python3 -m unittest discover -s tests -v`, fix `math_ops.py` in place, "
        "verify tests pass, and summarize the fix."
    )
    return AgenticSweTask(
        task_id="swe_logsumexp_stability",
        bucket="systems_numerical",
        title="Numerical Stability of LogSumExp, Reverse KL & Generalized JSD",
        prompt=prompt,
        initial_files={"math_ops.py": buggy_math_ops_py, "tests/test_math_ops.py": starter_test_py},
        hidden_test_script=hidden_test,
        gold_patch_files={"math_ops.py": gold_math_ops_py},
    )


def _task_wal_recovery() -> AgenticSweTask:
    buggy_wal_py = """\
import json
import zlib
from pathlib import Path
from typing import Any


class WalCorruptionError(ValueError):
    \"\"\"Raised when a non-tail WAL record fails CRC32 integrity verification.\"\"\"


def compute_crc32(body: str) -> str:
    return f"{zlib.crc32(body.encode('utf-8')) & 0xFFFFFFFF:08x}"


class WalWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, seq: int, op: str, payload: dict[str, Any]) -> None:
        body = f"{int(seq)}:{op}:{json.dumps(payload, sort_keys=True, separators=(',', ':'))}"
        crc = compute_crc32(body)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(f"{crc}:{body}\\n")


class WalReader:
    @staticmethod
    def iter_valid_records(path: str | Path) -> list[tuple[int, str, dict[str, Any]]]:
        p = Path(path)
        if not p.exists():
            return []
        records: list[tuple[int, str, dict[str, Any]]] = []
        raw_lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
        for raw in raw_lines:
            line = raw.rstrip("\\r\\n")
            _, seq_s, op, payload_s = line.split(":", 3)
            records.append((int(seq_s), op, json.loads(payload_s)))
        return records
"""

    gold_wal_py = """\
import json
import zlib
from pathlib import Path
from typing import Any


class WalCorruptionError(ValueError):
    \"\"\"Raised when a non-tail WAL record fails CRC32 integrity verification.\"\"\"


def compute_crc32(body: str) -> str:
    return f"{zlib.crc32(body.encode('utf-8')) & 0xFFFFFFFF:08x}"


class WalWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, seq: int, op: str, payload: dict[str, Any]) -> None:
        body = f"{int(seq)}:{op}:{json.dumps(payload, sort_keys=True, separators=(',', ':'))}"
        crc = compute_crc32(body)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(f"{crc}:{body}\\n")


class WalReader:
    @staticmethod
    def iter_valid_records(path: str | Path) -> list[tuple[int, str, dict[str, Any]]]:
        p = Path(path)
        if not p.exists():
            return []
        records: list[tuple[int, str, dict[str, Any]]] = []
        raw_lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
        last_idx = len(raw_lines) - 1
        for idx, raw in enumerate(raw_lines):
            is_last = idx == last_idx
            has_newline = raw.endswith("\\n")
            line = raw.rstrip("\\r\\n")
            if not line and is_last:
                break
            try:
                if not has_newline:
                    raise ValueError("missing trailing newline")
                crc_hex, body = line.split(":", 1)
                if len(crc_hex) != 8 or compute_crc32(body) != crc_hex.lower():
                    raise ValueError("CRC32 mismatch")
                seq_s, op, payload_s = body.split(":", 2)
                seq = int(seq_s)
                payload = json.loads(payload_s)
                if not isinstance(payload, dict):
                    raise ValueError("payload must be a JSON object")
            except (ValueError, json.JSONDecodeError) as exc:
                if is_last:
                    break
                raise WalCorruptionError(f"Corrupt WAL record at line {idx + 1}: {exc}") from exc
            records.append((seq, op, payload))
        return records
"""

    buggy_store_py = """\
from pathlib import Path
from typing import Any

from wal import WalReader, WalWriter


class DurableKVStore:
    def __init__(self, wal_path: str | Path) -> None:
        self.wal_path = Path(wal_path)
        self._writer = WalWriter(self.wal_path)
        self._data: dict[str, Any] = {}
        self._next_seq = 1
        self.recover()

    def recover(self) -> None:
        self._data.clear()
        last_seq = 0
        for seq, op, payload in WalReader.iter_valid_records(self.wal_path):
            if op == "PUT":
                self._data[payload["key"]] = payload["value"]
            last_seq = max(last_seq, seq)
        self._next_seq = last_seq + 1

    def put(self, key: str, value: Any) -> None:
        self._writer.append(self._next_seq, "PUT", {"key": key, "value": value})
        self._next_seq += 1
        self._data[key] = value

    def delete(self, key: str) -> None:
        self._writer.append(self._next_seq, "DEL", {"key": key})
        self._next_seq += 1
        self._data.pop(key, None)

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def keys(self) -> list[str]:
        return sorted(self._data.keys())
"""

    gold_store_py = """\
from pathlib import Path
from typing import Any

from wal import WalReader, WalWriter


class DurableKVStore:
    def __init__(self, wal_path: str | Path) -> None:
        self.wal_path = Path(wal_path)
        self._writer = WalWriter(self.wal_path)
        self._data: dict[str, Any] = {}
        self._next_seq = 1
        self.recover()

    def recover(self) -> None:
        self._data.clear()
        last_seq = 0
        for seq, op, payload in WalReader.iter_valid_records(self.wal_path):
            if op == "PUT":
                self._data[payload["key"]] = payload["value"]
            elif op == "DEL":
                self._data.pop(payload["key"], None)
            last_seq = max(last_seq, seq)
        self._next_seq = last_seq + 1

    def put(self, key: str, value: Any) -> None:
        self._writer.append(self._next_seq, "PUT", {"key": key, "value": value})
        self._next_seq += 1
        self._data[key] = value

    def delete(self, key: str) -> None:
        self._writer.append(self._next_seq, "DEL", {"key": key})
        self._next_seq += 1
        self._data.pop(key, None)

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def keys(self) -> list[str]:
        return sorted(self._data.keys())
"""

    starter_test_py = """\
import tempfile
import unittest
from pathlib import Path

from store import DurableKVStore
from wal import WalCorruptionError


class TestWalRecovery(unittest.TestCase):
    def test_delete_tombstone_survives_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal_file = Path(tmp) / "test.wal"
            s1 = DurableKVStore(wal_file)
            s1.put("k1", "v1")
            s1.put("k2", "v2")
            s1.delete("k1")
            s2 = DurableKVStore(wal_file)
            self.assertIsNone(s2.get("k1"))
            self.assertEqual(s2.get("k2"), "v2")

    def test_truncated_tail_tolerated_but_mid_corruption_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wal_file = Path(tmp) / "crash.wal"
            s1 = DurableKVStore(wal_file)
            s1.put("a", 1)
            s1.put("b", 2)
            with wal_file.open("a", encoding="utf-8") as fh:
                fh.write('deadbeef:3:PUT:{"key":"c"')  # truncated tail without newline
            s2 = DurableKVStore(wal_file)
            self.assertEqual(s2.get("a"), 1)
            self.assertEqual(s2.get("b"), 2)
            self.assertIsNone(s2.get("c"))

            lines = wal_file.read_text(encoding="utf-8").splitlines(keepends=True)
            lines[0] = "00000000" + lines[0][8:]
            wal_file.write_text("".join(lines[:2]), encoding="utf-8")
            with self.assertRaises(WalCorruptionError):
                DurableKVStore(wal_file)


if __name__ == "__main__":
    unittest.main()
"""

    hidden_test = """\
import tempfile
from pathlib import Path

from store import DurableKVStore
from wal import WalCorruptionError, WalReader

with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp) / "db.wal"
    s = DurableKVStore(p)
    s.put("a", 1)
    s.put("b", 2)
    s.delete("a")
    s.delete("nonexistent")
    s.put("a", 99)
    s.delete("b")

    # Recover cleanly
    s2 = DurableKVStore(p)
    assert s2.keys() == ["a"]
    assert s2.get("a") == 99
    assert s2.get("b") is None

    # Truncated tail with bad CRC AND newline at EOF is still tolerated as torn tail write
    raw = p.read_text(encoding="utf-8")
    p.write_text(raw + 'ffffffff:99:PUT:{"key":"torn","value":1}\\n', encoding="utf-8")
    s3 = DurableKVStore(p)
    assert s3.keys() == ["a"] and s3.get("a") == 99

    # Truncated tail with missing newline (even if CRC happened to match) is ignored
    p.write_text(raw + raw.splitlines()[0], encoding="utf-8")
    recs = WalReader.iter_valid_records(p)
    assert len(recs) == 6

    # Mid-log bit flip raises WalCorruptionError
    lines = raw.splitlines(keepends=True)
    lines[1] = lines[1].replace('"value":2', '"value":3')
    p.write_text("".join(lines), encoding="utf-8")
    try:
        DurableKVStore(p)
        raise AssertionError("expected WalCorruptionError on tampered middle record")
    except WalCorruptionError:
        pass

    # Clean recovery followed by fresh writes maintains strictly increasing seqs
    p.write_text(raw, encoding="utf-8")
    s4 = DurableKVStore(p)
    s4.put("c", "ok")
    recs_after = WalReader.iter_valid_records(p)
    seqs = [r[0] for r in recs_after]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert DurableKVStore(p).get("c") == "ok"

print("ALL HIDDEN CHECKS PASSED")
"""

    prompt = (
        "Fix the write-ahead log (WAL) integrity and recovery replay bugs in `wal.py` and `store.py`.\n\n"
        "Requirements:\n"
        "1. `WalReader.iter_valid_records` must verify CRC32 checksums and trailing newlines on every record.\n"
        "2. A truncated or corrupt **final** record (EOF crash mid-write) must be tolerated by stopping cleanly "
        "after the last valid record.\n"
        "3. Any corrupted **non-final** (middle) record must raise `WalCorruptionError`.\n"
        "4. `DurableKVStore.recover()` must replay `DEL` tombstones so deleted keys stay deleted after recovery.\n\n"
        "Inspect workspace files, run `python3 -m unittest discover -s tests -v`, fix the bugs in place, "
        "verify tests pass, and summarize the fix."
    )
    return AgenticSweTask(
        task_id="swe_wal_recovery",
        bucket="systems_numerical",
        title="WAL CRC Verification, Tail Truncation & Tombstone Replay Bugs",
        prompt=prompt,
        initial_files={
            "wal.py": buggy_wal_py,
            "store.py": buggy_store_py,
            "tests/test_wal.py": starter_test_py,
        },
        hidden_test_script=hidden_test,
        gold_patch_files={"wal.py": gold_wal_py, "store.py": gold_store_py},
    )


def _task_rate_limiter_token_bucket() -> AgenticSweTask:
    buggy_limiter_py = """\
import math
from collections.abc import Callable


class TokenBucketLimiter:
    \"\"\"Deterministic token-bucket rate limiter with fractional refill and atomic multi-token consume.\"\"\"

    def __init__(self, rate_per_sec: float, capacity: float, clock: Callable[[], float]) -> None:
        if rate_per_sec <= 0.0:
            raise ValueError("rate_per_sec must be > 0")
        if capacity <= 0.0:
            raise ValueError("capacity must be > 0")
        self.rate_per_sec = float(rate_per_sec)
        self.capacity = float(capacity)
        self._clock = clock
        self._tokens = float(capacity)
        self._last_ts = float(clock())

    def _refill(self) -> None:
        now = float(self._clock())
        dt = now - self._last_ts
        added = int(dt * self.rate_per_sec)
        if added > 0:
            self._tokens += added
            self._last_ts = now

    def available_tokens(self) -> float:
        self._refill()
        return self._tokens

    def allow(self, tokens: float = 1.0) -> bool:
        if tokens < 0.0:
            raise ValueError("tokens must be >= 0")
        self._refill()
        self._tokens -= float(tokens)
        if self._tokens >= 0.0:
            return True
        self._tokens = 0.0
        return False

    def time_until_available(self, tokens: float = 1.0) -> float:
        if tokens < 0.0:
            raise ValueError("tokens must be >= 0")
        if tokens > self.capacity:
            return math.inf
        avail = self.available_tokens()
        if avail >= tokens:
            return 0.0
        return (float(tokens) - avail) / self.rate_per_sec
"""

    gold_limiter_py = """\
import math
from collections.abc import Callable


class TokenBucketLimiter:
    \"\"\"Deterministic token-bucket rate limiter with fractional refill and atomic multi-token consume.\"\"\"

    def __init__(self, rate_per_sec: float, capacity: float, clock: Callable[[], float]) -> None:
        if rate_per_sec <= 0.0:
            raise ValueError("rate_per_sec must be > 0")
        if capacity <= 0.0:
            raise ValueError("capacity must be > 0")
        self.rate_per_sec = float(rate_per_sec)
        self.capacity = float(capacity)
        self._clock = clock
        self._tokens = float(capacity)
        self._last_ts = float(clock())

    def _refill(self) -> None:
        now = float(self._clock())
        dt = max(0.0, now - self._last_ts)
        if dt > 0.0:
            self._tokens = min(self.capacity, self._tokens + dt * self.rate_per_sec)
            self._last_ts = now

    def available_tokens(self) -> float:
        self._refill()
        return self._tokens

    def allow(self, tokens: float = 1.0) -> bool:
        if tokens < 0.0:
            raise ValueError("tokens must be >= 0")
        req = float(tokens)
        if req == 0.0:
            return True
        self._refill()
        if req > self.capacity or self._tokens < req:
            return False
        self._tokens -= req
        return True

    def time_until_available(self, tokens: float = 1.0) -> float:
        if tokens < 0.0:
            raise ValueError("tokens must be >= 0")
        req = float(tokens)
        if req > self.capacity:
            return math.inf
        avail = self.available_tokens()
        if avail >= req:
            return 0.0
        return (req - avail) / self.rate_per_sec
"""

    starter_test_py = """\
import unittest

from limiter import TokenBucketLimiter


class TestTokenBucketLimiter(unittest.TestCase):
    def test_burst_clamping_and_fractional_refill(self) -> None:
        t = [0.0]
        lim = TokenBucketLimiter(rate_per_sec=2.0, capacity=5.0, clock=lambda: t[0])
        t[0] = 100.0
        self.assertAlmostEqual(lim.available_tokens(), 5.0)
        self.assertTrue(lim.allow(5.0))
        for _ in range(4):
            t[0] += 0.25
            lim.available_tokens()
        self.assertAlmostEqual(lim.available_tokens(), 2.0)

    def test_atomic_multi_token_consume(self) -> None:
        t = [0.0]
        lim = TokenBucketLimiter(rate_per_sec=1.0, capacity=5.0, clock=lambda: t[0])
        self.assertTrue(lim.allow(3.0))
        self.assertFalse(lim.allow(4.0))
        # Must still have 2.0 tokens remaining!
        self.assertTrue(lim.allow(2.0))


if __name__ == "__main__":
    unittest.main()
"""

    hidden_test = """\
import math
from limiter import TokenBucketLimiter

now = [10.0]
lim = TokenBucketLimiter(rate_per_sec=2.5, capacity=5.0, clock=lambda: now[0])

# 1. Idle clamping
now[0] += 1000.0
assert abs(lim.available_tokens() - 5.0) < 1e-9

# 2. Drain completely, then refill in 10 small 0.1s ticks -> 1.0s * 2.5 = 2.5 tokens
assert lim.allow(5.0) is True
assert abs(lim.available_tokens() - 0.0) < 1e-9
for _ in range(10):
    now[0] += 0.1
    _ = lim.available_tokens()
assert abs(lim.available_tokens() - 2.5) < 1e-9

# 3. Atomic rejection preserves exact balance
assert lim.allow(3.0) is False
assert abs(lim.available_tokens() - 2.5) < 1e-9
assert abs(lim.time_until_available(4.0) - (1.5 / 2.5)) < 1e-9

# 4. Request exceeding capacity is impossible
assert lim.allow(6.0) is False
assert math.isinf(lim.time_until_available(6.0))
assert abs(lim.available_tokens() - 2.5) < 1e-9

# 5. Zero-token consume always succeeds without draining
assert lim.allow(0.0) is True
assert abs(lim.available_tokens() - 2.5) < 1e-9

# 6. Non-monotonic clock jump does not subtract tokens
now[0] -= 5.0
assert abs(lim.available_tokens() - 2.5) < 1e-9
assert lim.allow(2.5) is True
assert abs(lim.available_tokens() - 0.0) < 1e-9
print("ALL HIDDEN CHECKS PASSED")
"""

    prompt = (
        "Fix the token-bucket rate limiter bugs in `limiter.py`.\n\n"
        "Observed defects:\n"
        "1. `_refill()` truncates refilled tokens with `int(...)` (losing fractional precision across frequent polls) "
        "and never clamps tokens to `capacity`.\n"
        "2. `allow(tokens)` drains tokens even when the request is rejected instead of performing an atomic "
        "check-and-consume.\n"
        "3. Backwards clock ticks (`now < last_ts`) must never reduce available tokens.\n\n"
        "Inspect workspace files, run `python3 -m unittest discover -s tests -v`, fix `limiter.py` in place, "
        "verify tests pass, and summarize the fix."
    )
    return AgenticSweTask(
        task_id="swe_rate_limiter_token_bucket",
        bucket="systems_numerical",
        title="Token-Bucket Rate Limiter Refill, Clamping & Atomic Consume Bugs",
        prompt=prompt,
        initial_files={"limiter.py": buggy_limiter_py, "tests/test_limiter.py": starter_test_py},
        hidden_test_script=hidden_test,
        gold_patch_files={"limiter.py": gold_limiter_py},
    )


# ---------------------------------------------------------------------------
# Track A Tasks: Bucket 3 — gpu_static (4 tasks, pure Python)
# ---------------------------------------------------------------------------


def _task_stride_layout_verifier() -> AgenticSweTask:
    buggy_layout_py = """\
from collections.abc import Sequence
from typing import Any


def _validate(shape: Sequence[int], strides: Sequence[int]) -> None:
    if len(shape) != len(strides):
        raise ValueError("shape and strides must have equal rank")
    if any(d < 0 for d in shape):
        raise ValueError("shape dimensions must be non-negative")


def is_c_contiguous(shape: Sequence[int], strides: Sequence[int]) -> bool:
    _validate(shape, strides)
    expected = 1
    for dim, stride in zip(reversed(shape), reversed(strides), strict=True):
        if stride != expected:
            return False
        expected *= dim
    return True


def has_broadcast_dims(shape: Sequence[int], strides: Sequence[int]) -> bool:
    _validate(shape, strides)
    return any(stride == 0 for stride in strides)


def is_vectorized_aligned(
    shape: Sequence[int],
    strides: Sequence[int],
    elem_bytes: int,
    base_ptr_bytes: int = 0,
    vec_bytes: int = 16,
) -> bool:
    _validate(shape, strides)
    if elem_bytes <= 0 or vec_bytes <= 0:
        raise ValueError("elem_bytes and vec_bytes must be positive")
    if not shape or vec_bytes % elem_bytes != 0:
        return False
    if base_ptr_bytes % vec_bytes != 0:
        return False
    return (shape[-1] * elem_bytes) % vec_bytes == 0


def analyze_layout(
    shape: Sequence[int],
    strides: Sequence[int],
    elem_bytes: int,
    base_ptr_bytes: int = 0,
    vec_bytes: int = 16,
) -> dict[str, Any]:
    return {
        "c_contiguous": is_c_contiguous(shape, strides),
        "has_broadcast": has_broadcast_dims(shape, strides),
        "vectorized_aligned": is_vectorized_aligned(
            shape, strides, elem_bytes, base_ptr_bytes=base_ptr_bytes, vec_bytes=vec_bytes
        ),
    }
"""

    gold_layout_py = """\
from collections.abc import Sequence
from typing import Any


def _validate(shape: Sequence[int], strides: Sequence[int]) -> None:
    if len(shape) != len(strides):
        raise ValueError("shape and strides must have equal rank")
    if any(d < 0 for d in shape):
        raise ValueError("shape dimensions must be non-negative")


def is_c_contiguous(shape: Sequence[int], strides: Sequence[int]) -> bool:
    _validate(shape, strides)
    if not shape or any(d == 0 for d in shape):
        return True
    expected = 1
    for dim, stride in zip(reversed(shape), reversed(strides), strict=True):
        if dim == 1:
            continue
        if stride != expected:
            return False
        expected *= dim
    return True


def has_broadcast_dims(shape: Sequence[int], strides: Sequence[int]) -> bool:
    _validate(shape, strides)
    return any(dim > 1 and stride == 0 for dim, stride in zip(shape, strides, strict=True))


def is_vectorized_aligned(
    shape: Sequence[int],
    strides: Sequence[int],
    elem_bytes: int,
    base_ptr_bytes: int = 0,
    vec_bytes: int = 16,
) -> bool:
    _validate(shape, strides)
    if elem_bytes <= 0 or vec_bytes <= 0:
        raise ValueError("elem_bytes and vec_bytes must be positive")
    if not shape or vec_bytes % elem_bytes != 0:
        return False
    if any(d == 0 for d in shape):
        return True
    if base_ptr_bytes % vec_bytes != 0:
        return False
    if strides[-1] != 1:
        return False
    if (shape[-1] * elem_bytes) % vec_bytes != 0:
        return False
    for dim, stride in zip(shape[:-1], strides[:-1], strict=True):
        if dim > 1 and (stride * elem_bytes) % vec_bytes != 0:
            return False
    return True


def analyze_layout(
    shape: Sequence[int],
    strides: Sequence[int],
    elem_bytes: int,
    base_ptr_bytes: int = 0,
    vec_bytes: int = 16,
) -> dict[str, Any]:
    return {
        "c_contiguous": is_c_contiguous(shape, strides),
        "has_broadcast": has_broadcast_dims(shape, strides),
        "vectorized_aligned": is_vectorized_aligned(
            shape, strides, elem_bytes, base_ptr_bytes=base_ptr_bytes, vec_bytes=vec_bytes
        ),
    }
"""

    starter_test_py = """\
import unittest

from layout import has_broadcast_dims, is_c_contiguous, is_vectorized_aligned


class TestStrideLayout(unittest.TestCase):
    def test_singleton_and_empty_dims_contiguity(self) -> None:
        self.assertTrue(is_c_contiguous((4, 1, 8), (8, 999, 1)))
        self.assertTrue(is_c_contiguous((0, 16), (99, 7)))
        self.assertFalse(has_broadcast_dims((1, 8), (0, 1)))
        self.assertTrue(has_broadcast_dims((4, 8), (0, 1)))

    def test_vectorized_alignment_checks_inner_and_outer_strides(self) -> None:
        self.assertFalse(is_vectorized_aligned((8, 8), (1, 8), elem_bytes=2))
        self.assertFalse(is_vectorized_aligned((4, 8), (9, 1), elem_bytes=2))
        self.assertTrue(is_vectorized_aligned((4, 8), (8, 1), elem_bytes=2))


if __name__ == "__main__":
    unittest.main()
"""

    hidden_test = """\
from layout import analyze_layout, has_broadcast_dims, is_c_contiguous, is_vectorized_aligned

# 1. Scalar 0-D and empty tensors
assert is_c_contiguous((), ()) is True
assert has_broadcast_dims((), ()) is False
assert is_vectorized_aligned((), (), elem_bytes=2) is False
assert is_c_contiguous((4, 0, 8), (123, 456, 789)) is True
assert is_vectorized_aligned((4, 0, 8), (123, 456, 789), elem_bytes=2) is True

# 2. Singleton dims with arbitrary stride (including 0) do not break contiguity or count as broadcast
assert is_c_contiguous((2, 1, 4, 1), (4, 0, 1, 42)) is True
assert has_broadcast_dims((2, 1, 4, 1), (4, 0, 1, 0)) is False

# 3. Broadcast dim (dim > 1, stride == 0): not contiguous, is broadcast, IS 16B aligned on outer dim
info_bcast = analyze_layout((4, 8), (0, 1), elem_bytes=2, base_ptr_bytes=32)
assert info_bcast == {"c_contiguous": False, "has_broadcast": True, "vectorized_aligned": True}

# 4. Padded outer stride aligned vs unaligned
assert is_vectorized_aligned((4, 8), (16, 1), elem_bytes=2, base_ptr_bytes=0) is True
assert is_vectorized_aligned((4, 8), (9, 1), elem_bytes=2, base_ptr_bytes=0) is False
# Singleton outer dim with unaligned stride is ignored because dim == 1 never steps along it
assert is_vectorized_aligned((1, 8), (9, 1), elem_bytes=2, base_ptr_bytes=0) is True

# 5. Transposed (inner stride != 1) and unaligned base_ptr
assert is_vectorized_aligned((8, 8), (1, 8), elem_bytes=2, base_ptr_bytes=0) is False
assert is_vectorized_aligned((4, 8), (8, 1), elem_bytes=2, base_ptr_bytes=8) is False
assert is_vectorized_aligned((4, 4), (4, 1), elem_bytes=4, base_ptr_bytes=16) is True
print("ALL HIDDEN CHECKS PASSED")
"""

    prompt = (
        "Fix the tensor stride, broadcast, and 16-byte vectorization alignment bugs in `layout.py`.\n\n"
        "Requirements:\n"
        "1. `is_c_contiguous`: 0-D scalars and empty tensors (any dim == 0) are always C-contiguous; "
        "size-1 dimensions have arbitrary stride and must be skipped.\n"
        "2. `has_broadcast_dims`: a dimension is broadcast only when `dim > 1 and stride == 0`.\n"
        "3. `is_vectorized_aligned`: empty tensors return `True`; 0-D returns `False`; otherwise require "
        "`base_ptr_bytes % vec_bytes == 0`, unit inner stride (`strides[-1] == 1`), "
        "`(shape[-1] * elem_bytes) % vec_bytes == 0`, and for every outer dim with `dim > 1`, "
        "`(stride * elem_bytes) % vec_bytes == 0`.\n\n"
        "Inspect workspace files, run `python3 -m unittest discover -s tests -v`, fix `layout.py` in place, "
        "verify tests pass, and summarize the fix."
    )
    return AgenticSweTask(
        task_id="swe_stride_layout_verifier",
        bucket="gpu_static",
        title="Tensor Stride Contiguity, Broadcast & 16B Vectorization Layout Bugs",
        prompt=prompt,
        initial_files={"layout.py": buggy_layout_py, "tests/test_layout.py": starter_test_py},
        hidden_test_script=hidden_test,
        gold_patch_files={"layout.py": gold_layout_py},
    )


def _task_tile_roofline_planner() -> AgenticSweTask:
    buggy_planner_py = """\
from typing import Any


def next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << int(n).bit_length()


def estimate_smem_bytes(
    block_m: int,
    block_n: int,
    block_k: int,
    elem_bytes: int,
    num_stages: int = 1,
    epilogue_bytes: int = 0,
) -> int:
    if block_m <= 0 or block_n <= 0 or block_k <= 0 or elem_bytes <= 0:
        raise ValueError("tile dimensions and elem_bytes must be positive")
    stage_bytes = (int(block_m) * int(block_k) + int(block_k) * int(block_n)) * int(elem_bytes)
    return stage_bytes + int(epilogue_bytes)


def compute_occupancy(
    regs_per_thread: int,
    threads_per_block: int,
    smem_bytes: int,
    arch_spec: dict[str, int],
) -> dict[str, Any]:
    max_blocks = int(arch_spec["max_blocks_per_sm"])
    max_threads = int(arch_spec["max_threads_per_sm"])
    max_regs = int(arch_spec["max_regs_per_sm"])
    max_smem_sm = int(arch_spec["max_smem_per_sm"])
    max_smem_blk = int(arch_spec.get("max_smem_per_block", max_smem_sm))

    if (
        threads_per_block <= 0
        or threads_per_block > max_threads
        or smem_bytes > max_smem_blk
        or regs_per_thread * threads_per_block > max_regs
    ):
        return {"fits": False, "active_blocks_per_sm": 0, "occupancy": 0.0}

    by_threads = max_threads // threads_per_block
    by_regs = max_regs // (regs_per_thread * threads_per_block) if regs_per_thread > 0 else max_blocks
    by_smem = max_smem_sm // smem_bytes if smem_bytes > 0 else max_blocks
    active = min(max_blocks, by_threads, by_regs, by_smem)
    occ = (active * threads_per_block) / max_threads
    return {"fits": active > 0, "active_blocks_per_sm": active, "occupancy": occ}


def classify_roofline(
    flops: float,
    bytes_moved: float,
    peak_tflops: float,
    peak_bw_gbps: float,
) -> dict[str, Any]:
    if bytes_moved <= 0 or peak_tflops <= 0 or peak_bw_gbps <= 0:
        raise ValueError("bytes_moved, peak_tflops, and peak_bw_gbps must be positive")
    ai = float(flops) / float(bytes_moved)
    ridge_ai = float(peak_tflops) / float(peak_bw_gbps)
    bottleneck = "memory_bound" if ai < ridge_ai else "compute_bound"
    compute_ms = (float(flops) / (float(peak_tflops) * 1e12)) * 1000.0
    memory_ms = (float(bytes_moved) / (float(peak_bw_gbps) * 1e9)) * 1000.0
    return {
        "arithmetic_intensity": ai,
        "ridge_ai": ridge_ai,
        "bottleneck": bottleneck,
        "roofline_ms": max(compute_ms, memory_ms),
    }


def plan_tile(
    m: int,
    n: int,
    k: int,
    elem_bytes: int,
    num_stages: int,
    max_smem_per_block: int,
    min_block_m: int = 64,
) -> dict[str, int]:
    bm = max(next_pow2(min_block_m), min(128, next_pow2(m)))
    bn = min(128, max(16, next_pow2(n)))
    bk = min(64, max(16, next_pow2(k)))
    while estimate_smem_bytes(bm, bn, bk, elem_bytes, num_stages=num_stages) > max_smem_per_block:
        if bk > 16:
            bk //= 2
        elif bn > 16:
            bn //= 2
        elif bm > next_pow2(min_block_m):
            bm //= 2
        else:
            raise ValueError("No valid tile fits within max_smem_per_block")
    return {
        "BLOCK_M": bm,
        "BLOCK_N": bn,
        "BLOCK_K": bk,
        "smem_bytes": estimate_smem_bytes(bm, bn, bk, elem_bytes, num_stages=num_stages),
    }
"""

    gold_planner_py = """\
from typing import Any


def next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (int(n) - 1).bit_length()


def estimate_smem_bytes(
    block_m: int,
    block_n: int,
    block_k: int,
    elem_bytes: int,
    num_stages: int = 1,
    epilogue_bytes: int = 0,
) -> int:
    if block_m <= 0 or block_n <= 0 or block_k <= 0 or elem_bytes <= 0:
        raise ValueError("tile dimensions and elem_bytes must be positive")
    stages = max(1, int(num_stages))
    stage_bytes = (int(block_m) * int(block_k) + int(block_k) * int(block_n)) * int(elem_bytes)
    return stages * stage_bytes + int(epilogue_bytes)


def compute_occupancy(
    regs_per_thread: int,
    threads_per_block: int,
    smem_bytes: int,
    arch_spec: dict[str, int],
) -> dict[str, Any]:
    max_blocks = int(arch_spec["max_blocks_per_sm"])
    max_threads = int(arch_spec["max_threads_per_sm"])
    max_regs = int(arch_spec["max_regs_per_sm"])
    max_smem_sm = int(arch_spec["max_smem_per_sm"])
    max_smem_blk = int(arch_spec.get("max_smem_per_block", max_smem_sm))

    if (
        threads_per_block <= 0
        or threads_per_block > max_threads
        or smem_bytes > max_smem_blk
        or regs_per_thread * threads_per_block > max_regs
    ):
        return {"fits": False, "active_blocks_per_sm": 0, "occupancy": 0.0}

    by_threads = max_threads // threads_per_block
    by_regs = max_regs // (regs_per_thread * threads_per_block) if regs_per_thread > 0 else max_blocks
    by_smem = max_smem_sm // smem_bytes if smem_bytes > 0 else max_blocks
    active = min(max_blocks, by_threads, by_regs, by_smem)
    occ = (active * threads_per_block) / max_threads
    return {"fits": active > 0, "active_blocks_per_sm": active, "occupancy": occ}


def classify_roofline(
    flops: float,
    bytes_moved: float,
    peak_tflops: float,
    peak_bw_gbps: float,
) -> dict[str, Any]:
    if bytes_moved <= 0 or peak_tflops <= 0 or peak_bw_gbps <= 0:
        raise ValueError("bytes_moved, peak_tflops, and peak_bw_gbps must be positive")
    ai = float(flops) / float(bytes_moved)
    ridge_ai = (float(peak_tflops) * 1000.0) / float(peak_bw_gbps)
    bottleneck = "memory_bound" if ai < ridge_ai else "compute_bound"
    compute_ms = (float(flops) / (float(peak_tflops) * 1e12)) * 1000.0
    memory_ms = (float(bytes_moved) / (float(peak_bw_gbps) * 1e9)) * 1000.0
    return {
        "arithmetic_intensity": ai,
        "ridge_ai": ridge_ai,
        "bottleneck": bottleneck,
        "roofline_ms": max(compute_ms, memory_ms),
    }


def plan_tile(
    m: int,
    n: int,
    k: int,
    elem_bytes: int,
    num_stages: int,
    max_smem_per_block: int,
    min_block_m: int = 64,
) -> dict[str, int]:
    bm = max(next_pow2(min_block_m), min(128, next_pow2(m)))
    bn = min(128, max(16, next_pow2(n)))
    bk = min(64, max(16, next_pow2(k)))
    while estimate_smem_bytes(bm, bn, bk, elem_bytes, num_stages=num_stages) > max_smem_per_block:
        if bk > 16:
            bk //= 2
        elif bn > 16:
            bn //= 2
        elif bm > next_pow2(min_block_m):
            bm //= 2
        else:
            raise ValueError("No valid tile fits within max_smem_per_block")
    return {
        "BLOCK_M": bm,
        "BLOCK_N": bn,
        "BLOCK_K": bk,
        "smem_bytes": estimate_smem_bytes(bm, bn, bk, elem_bytes, num_stages=num_stages),
    }
"""

    starter_test_py = """\
import unittest

from planner import classify_roofline, estimate_smem_bytes, next_pow2


class TestTileRooflinePlanner(unittest.TestCase):
    def test_next_pow2_exact_powers(self) -> None:
        self.assertEqual(next_pow2(64), 64)
        self.assertEqual(next_pow2(65), 128)

    def test_double_buffered_smem_and_roofline_ridge(self) -> None:
        smem = estimate_smem_bytes(64, 64, 32, elem_bytes=2, num_stages=2)
        self.assertEqual(smem, 2 * (64 * 32 + 32 * 64) * 2)
        # H100 SM90 BF16: 989 TFLOP/s, 3350 GB/s -> ridge AI ~ 295.2 FLOP/byte
        res = classify_roofline(flops=16e9, bytes_moved=1e9, peak_tflops=989.0, peak_bw_gbps=3350.0)
        self.assertEqual(res["bottleneck"], "memory_bound")
        self.assertAlmostEqual(res["ridge_ai"], 989000.0 / 3350.0, places=4)


if __name__ == "__main__":
    unittest.main()
"""

    hidden_test = """\
from planner import classify_roofline, compute_occupancy, estimate_smem_bytes, next_pow2, plan_tile

# 1. Power-of-2 rounding across exact powers and boundary values
assert next_pow2(0) == 1
assert next_pow2(1) == 1
assert next_pow2(2) == 2
assert next_pow2(3) == 4
assert next_pow2(64) == 64
assert next_pow2(128) == 128
assert next_pow2(129) == 256

# 2. Multi-stage SMEM with epilogue bytes
assert estimate_smem_bytes(128, 128, 64, elem_bytes=2, num_stages=3, epilogue_bytes=4096) == (
    3 * (128 * 64 + 64 * 128) * 2 + 4096
)

# 3. Occupancy limiters (SM90-like spec)
sm90 = {
    "max_blocks_per_sm": 32,
    "max_threads_per_sm": 2048,
    "max_regs_per_sm": 65536,
    "max_smem_per_sm": 232448,
    "max_smem_per_block": 232448,
}
occ_ok = compute_occupancy(64, 256, 32768, sm90)
assert occ_ok["fits"] is True and occ_ok["active_blocks_per_sm"] == 4 and abs(occ_ok["occupancy"] - 0.5) < 1e-9
occ_fail = compute_occupancy(64, 256, 240000, sm90)
assert occ_fail["fits"] is False and occ_fail["active_blocks_per_sm"] == 0 and occ_fail["occupancy"] == 0.0

# 4. Roofline classification & roofline_ms
r_mem = classify_roofline(flops=100e9, bytes_moved=1e9, peak_tflops=989.0, peak_bw_gbps=3350.0)
assert r_mem["bottleneck"] == "memory_bound"
assert abs(r_mem["roofline_ms"] - (1e9 / 3350e9) * 1000.0) < 1e-9

r_cmp = classify_roofline(flops=400e9, bytes_moved=1e9, peak_tflops=989.0, peak_bw_gbps=3350.0)
assert r_cmp["bottleneck"] == "compute_bound"
assert abs(r_cmp["roofline_ms"] - (400e9 / 989e12) * 1000.0) < 1e-9

# 5. Tile planner must shrink tiles under 3-stage SMEM budget
tile = plan_tile(m=1024, n=1024, k=1024, elem_bytes=2, num_stages=3, max_smem_per_block=65536, min_block_m=64)
assert tile["BLOCK_M"] >= 64
assert tile["smem_bytes"] <= 65536
assert tile["smem_bytes"] == estimate_smem_bytes(
    tile["BLOCK_M"], tile["BLOCK_N"], tile["BLOCK_K"], 2, num_stages=3
)
print("ALL HIDDEN CHECKS PASSED")
"""

    prompt = (
        "Fix the GPU tile, shared-memory, and roofline calculation bugs in `planner.py`.\n\n"
        "Observed defects:\n"
        "1. `next_pow2(n)` doubles exact powers of 2 (e.g., returns 128 for 64).\n"
        "2. `estimate_smem_bytes` omits multiplying stage tile bytes by `max(1, num_stages)`.\n"
        "3. `classify_roofline` computes `ridge_ai = peak_tflops / peak_bw_gbps` without converting "
        "TFLOP/s to GFLOP/s (missing `* 1000.0`), misclassifying memory-bound kernels as compute-bound.\n\n"
        "Inspect workspace files, run `python3 -m unittest discover -s tests -v`, fix `planner.py` in place, "
        "verify tests pass, and summarize the fix."
    )
    return AgenticSweTask(
        task_id="swe_tile_roofline_planner",
        bucket="gpu_static",
        title="GPU Tile Power-of-2, Multi-Stage SMEM & Roofline Ridge Bugs",
        prompt=prompt,
        initial_files={"planner.py": buggy_planner_py, "tests/test_planner.py": starter_test_py},
        hidden_test_script=hidden_test,
        gold_patch_files={"planner.py": gold_planner_py},
    )


def _task_triton_ast_linter() -> AgenticSweTask:
    buggy_lint_py = """\
import ast
from typing import Any

_REMOVED_TL_ATTRS = frozenset({"tanh", "relu", "logaddexp"})


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _is_triton_jit_fn(fn: ast.FunctionDef) -> bool:
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Attribute) and _dotted_name(dec) == "triton.jit":
            return True
    return False


def lint_triton_source(source: str) -> list[dict[str, Any]]:
    \"\"\"Static AST linter for Triton 3.x kernels.\"\"\"
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [{"code": "SYNTAX_ERROR", "line": exc.lineno or 1, "message": str(exc)}]

    violations: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "tl" and node.attr in _REMOVED_TL_ATTRS:
                violations.append(
                    {
                        "code": "TRITON_REMOVED_API",
                        "line": getattr(node, "lineno", 1),
                        "message": f"Removed Triton 3.x API: tl.{node.attr}",
                    }
                )
        if isinstance(node, ast.FunctionDef) and _is_triton_jit_fn(node):
            for arg in node.args.args:
                if arg.arg.startswith("BLOCK_") and arg.annotation is None:
                    violations.append(
                        {
                            "code": "MISSING_CONSTEXPR",
                            "line": getattr(arg, "lineno", node.lineno),
                            "message": f"{arg.arg} must be annotated with tl.constexpr",
                        }
                    )
    violations.sort(key=lambda item: (item["line"], item["code"], item["message"]))
    return violations
"""

    gold_lint_py = """\
import ast
from typing import Any

_REMOVED_APIS = frozenset(
    {
        "tl.math.round",
        "triton.language.math.round",
        "tl.math.tanh",
        "triton.language.math.tanh",
        "tl.sign",
        "triton.language.sign",
        "tl.tanh",
        "triton.language.tanh",
        "tl.relu",
        "triton.language.relu",
        "tl.logaddexp",
        "triton.language.logaddexp",
    }
)


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _is_triton_jit_fn(fn: ast.FunctionDef) -> bool:
    for dec in fn.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        name = _dotted_name(target)
        if name in {"triton.jit", "jit"}:
            return True
    return False


def _is_constexpr_annotation(annotation: ast.AST | None) -> bool:
    if annotation is None:
        return False
    return _dotted_name(annotation) in {"tl.constexpr", "triton.language.constexpr", "constexpr"}


def _is_zero_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == 0.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_zero_literal(node.operand)
    return False


def _is_zero_padded_tl_load(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if _dotted_name(node.func) not in {"tl.load", "triton.language.load"}:
        return False
    for kw in node.keywords:
        if kw.arg == "other" and _is_zero_literal(kw.value):
            return True
    return False


def lint_triton_source(source: str) -> list[dict[str, Any]]:
    \"\"\"Static AST linter for Triton 3.x kernels.\"\"\"
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [{"code": "SYNTAX_ERROR", "line": exc.lineno or 1, "message": str(exc)}]

    violations: list[dict[str, Any]] = []
    seen_removed: set[tuple[int, str]] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            full = _dotted_name(node)
            if full in _REMOVED_APIS:
                key = (getattr(node, "lineno", 1), full)
                if key not in seen_removed:
                    seen_removed.add(key)
                    violations.append(
                        {
                            "code": "TRITON_REMOVED_API",
                            "line": key[0],
                            "message": f"Removed Triton 3.x API: {full}",
                        }
                    )

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or not _is_triton_jit_fn(node):
            continue
        all_args = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        for arg in all_args:
            if arg.arg.startswith("BLOCK_") and not _is_constexpr_annotation(arg.annotation):
                violations.append(
                    {
                        "code": "MISSING_CONSTEXPR",
                        "line": getattr(arg, "lineno", node.lineno),
                        "message": f"{arg.arg} must be annotated with tl.constexpr",
                    }
                )

        zero_loaded_vars: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign) and _is_zero_padded_tl_load(sub.value):
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Name):
                        zero_loaded_vars.add(tgt.id)
            elif isinstance(sub, ast.AnnAssign) and sub.value is not None and _is_zero_padded_tl_load(sub.value):
                if isinstance(sub.target, ast.Name):
                    zero_loaded_vars.add(sub.target.id)

        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and _dotted_name(sub.func) in {"tl.max", "triton.language.max"}:
                first_arg = sub.args[0] if sub.args else None
                if isinstance(first_arg, ast.Name) and first_arg.id in zero_loaded_vars:
                    violations.append(
                        {
                            "code": "LOAD_ZERO_BEFORE_MAX",
                            "line": getattr(sub, "lineno", node.lineno),
                            "message": f"Variable {first_arg.id!r} loaded with other=0.0 before tl.max",
                        }
                    )
                elif first_arg is not None and _is_zero_padded_tl_load(first_arg):
                    violations.append(
                        {
                            "code": "LOAD_ZERO_BEFORE_MAX",
                            "line": getattr(sub, "lineno", node.lineno),
                            "message": "tl.load(..., other=0.0) passed directly into tl.max",
                        }
                    )

    violations.sort(key=lambda item: (item["line"], item["code"], item["message"]))
    return violations
"""

    starter_test_py = """\
import unittest

from triton_lint import lint_triton_source


class TestTritonLint(unittest.TestCase):
    def test_catches_removed_apis_and_zero_before_max_and_call_jit_constexpr(self) -> None:
        src = \"\"\"
import triton
import triton.language as tl

@triton.jit(do_not_specialize=["N"])
def bad_kernel(x_ptr, N, BLOCK_N):
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + offs, mask=offs < N, other=0.0)
    m = tl.max(x, axis=0)
    y = tl.math.round(m) + tl.sign(m)
\"\"\"
        codes = {v["code"] for v in lint_triton_source(src)}
        self.assertIn("TRITON_REMOVED_API", codes)
        self.assertIn("LOAD_ZERO_BEFORE_MAX", codes)
        self.assertIn("MISSING_CONSTEXPR", codes)


if __name__ == "__main__":
    unittest.main()
"""

    hidden_test = """\
from triton_lint import lint_triton_source

# 1. Clean kernel with comments/strings mentioning banned names -> 0 violations
clean_src = '''
import triton
import triton.language as tl

def helper_not_jit(BLOCK_M):
    # Do not use tl.sign or tl.math.round here
    msg = "tl.math.round tl.sign tl.tanh"
    return BLOCK_M, msg

@triton.jit(do_not_specialize=["B", "N"])
def good_kernel(x_ptr, out_ptr, B, N, BLOCK_N: tl.constexpr):
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + offs, mask=offs < N, other=-float("inf"))
    m = tl.max(x, axis=0)
    tl.store(out_ptr, m)
'''
assert lint_triton_source(clean_src) == []

# 2. Detect tl.math.round and tl.sign specifically
api_src = '''
import triton
import triton.language as tl

@triton.jit
def api_kernel(x_ptr, BLOCK_N: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, BLOCK_N))
    a = tl.math.round(x)
    b = tl.sign(a)
    c = tl.math.tanh(b)
'''
api_viols = lint_triton_source(api_src)
assert len([v for v in api_viols if v["code"] == "TRITON_REMOVED_API"]) == 3

# 3. Detect other=0 (int) before tl.max AND non-constexpr annotation on BLOCK_M
bad2 = '''
import triton
import triton.language as tl

@triton.jit(num_stages=2)
def bad2_kernel(x_ptr, BLOCK_M: int):
    x = tl.load(x_ptr + tl.arange(0, BLOCK_M), other=0)
    m = tl.max(x, axis=0)
'''
codes2 = {v["code"] for v in lint_triton_source(bad2)}
assert codes2 == {"LOAD_ZERO_BEFORE_MAX", "MISSING_CONSTEXPR"}

# 4. Syntax error returns SYNTAX_ERROR cleanly
syn = lint_triton_source("def broken(:\\n    pass\\n")
assert len(syn) == 1 and syn[0]["code"] == "SYNTAX_ERROR"
print("ALL HIDDEN CHECKS PASSED")
"""

    prompt = (
        "Fix the Python `ast`-based Triton 3.x static linter in `triton_lint.py`.\n\n"
        "Requirements:\n"
        "1. `TRITON_REMOVED_API`: detect removed APIs including `tl.math.round`, `tl.math.tanh`, `tl.sign`, "
        "`tl.tanh`, `tl.relu`, `tl.logaddexp` (and `triton.language.*` equivalents) via AST only (ignore comments/strings).\n"
        "2. `LOAD_ZERO_BEFORE_MAX`: inside `@triton.jit` functions, flag when a variable loaded with "
        "`tl.load(..., other=0.0)` or `other=0` is passed to `tl.max(...)`.\n"
        "3. `MISSING_CONSTEXPR`: on any `@triton.jit` or `@triton.jit(...)` function (NOT plain Python helpers), "
        "flag any `BLOCK_*` parameter lacking a `tl.constexpr` (or `triton.language.constexpr`) annotation.\n"
        "4. Syntax errors return a single `SYNTAX_ERROR` entry.\n\n"
        "Inspect workspace files, run `python3 -m unittest discover -s tests -v`, fix `triton_lint.py` in place, "
        "verify tests pass, and summarize the fix."
    )
    return AgenticSweTask(
        task_id="swe_triton_ast_linter",
        bucket="gpu_static",
        title="AST-Based Triton 3.x Static Linter Bugs",
        prompt=prompt,
        initial_files={"triton_lint.py": buggy_lint_py, "tests/test_triton_lint.py": starter_test_py},
        hidden_test_script=hidden_test,
        gold_patch_files={"triton_lint.py": gold_lint_py},
    )


def _task_benchmark_aggregator() -> AgenticSweTask:
    buggy_stats_py = """\
import math
from collections.abc import Sequence
from typing import Any


def deduplicate_runs(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    \"\"\"Keep one representative run per (target_id, seed).\"\"\"
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for rec in records:
        key = (str(rec["target_id"]), int(rec["seed"]))
        by_key[key] = dict(rec)
    return [by_key[k] for k in sorted(by_key)]


def geometric_mean_speedup(
    records: Sequence[dict[str, Any]],
    *,
    field: str = "speedup_vs_compile",
) -> float | None:
    vals: list[float] = []
    for rec in records:
        raw = rec.get(field)
        val = 0.0 if raw is None else float(raw)
        if val > 0.0:
            vals.append(val)
    if not vals:
        return 0.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def summarize_by_target(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    deduped = deduplicate_runs(records)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in deduped:
        grouped.setdefault(str(rec["target_id"]), []).append(rec)

    summary: dict[str, dict[str, Any]] = {}
    for tid in sorted(grouped):
        rows = grouped[tid]
        n = len(rows)
        n_pass = sum(1 for r in rows if bool(r.get("passed")))
        gm_compile = geometric_mean_speedup(rows, field="speedup_vs_compile")
        gm_eager = geometric_mean_speedup(rows, field="speedup_vs_eager")
        passing_compile = [
            float(r["speedup_vs_compile"])
            for r in rows
            if bool(r.get("passed"))
            and r.get("speedup_vs_compile") is not None
            and math.isfinite(float(r["speedup_vs_compile"]))
            and float(r["speedup_vs_compile"]) > 0.0
        ]
        summary[tid] = {
            "num_seeds": n,
            "pass_rate": n_pass / n if n else 0.0,
            "geomean_speedup_vs_compile": gm_compile,
            "geomean_speedup_vs_eager": 0.0 if gm_eager is None else gm_eager,
            "best_speedup_vs_compile": max(passing_compile) if passing_compile else None,
        }
    return summary
"""

    gold_stats_py = """\
import math
from collections.abc import Sequence
from typing import Any


def _positive_finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and f > 0.0) else None


def _rank_key(rec: dict[str, Any]) -> tuple[int, int, float, str]:
    passed_rank = 0 if bool(rec.get("passed")) else 1
    round_idx = int(rec.get("round_idx", rec.get("turn", 0)) or 0)
    cand_ms = _positive_finite(rec.get("cand_ms"))
    ms_rank = cand_ms if cand_ms is not None else math.inf
    cand_id = str(rec.get("candidate_id") or "")
    return (passed_rank, -round_idx, ms_rank, cand_id)


def deduplicate_runs(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    \"\"\"Keep one deterministic, order-independent best representative per (target_id, seed).\"\"\"
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for rec in records:
        key = (str(rec["target_id"]), int(rec["seed"]))
        existing = by_key.get(key)
        if existing is None or _rank_key(rec) < _rank_key(existing):
            by_key[key] = dict(rec)
    return [by_key[k] for k in sorted(by_key)]


def geometric_mean_speedup(
    records: Sequence[dict[str, Any]],
    *,
    field: str = "speedup_vs_compile",
) -> float | None:
    vals: list[float] = []
    for rec in records:
        if not bool(rec.get("passed")):
            continue
        val = _positive_finite(rec.get(field))
        if val is not None:
            vals.append(val)
    if not vals:
        return None
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def summarize_by_target(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    deduped = deduplicate_runs(records)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in deduped:
        grouped.setdefault(str(rec["target_id"]), []).append(rec)

    summary: dict[str, dict[str, Any]] = {}
    for tid in sorted(grouped):
        rows = grouped[tid]
        n = len(rows)
        n_pass = sum(1 for r in rows if bool(r.get("passed")))
        gm_compile = geometric_mean_speedup(rows, field="speedup_vs_compile")
        gm_eager = geometric_mean_speedup(rows, field="speedup_vs_eager")
        passing_compile = [
            v
            for r in rows
            if bool(r.get("passed"))
            for v in (_positive_finite(r.get("speedup_vs_compile")),)
            if v is not None
        ]
        summary[tid] = {
            "num_seeds": n,
            "pass_rate": n_pass / n if n else 0.0,
            "geomean_speedup_vs_compile": gm_compile,
            "geomean_speedup_vs_eager": gm_eager,
            "best_speedup_vs_compile": max(passing_compile) if passing_compile else None,
        }
    return summary
"""

    starter_test_py = """\
import unittest

from stats_agg import deduplicate_runs, geometric_mean_speedup, summarize_by_target


class TestBenchmarkAggregator(unittest.TestCase):
    def test_order_independent_dedup(self) -> None:
        r1 = {"target_id": "opA", "seed": 42, "passed": True, "round_idx": 1, "cand_ms": 0.5, "candidate_id": "b"}
        r2 = {"target_id": "opA", "seed": 42, "passed": False, "round_idx": 2, "cand_ms": 0.1, "candidate_id": "a"}
        self.assertEqual(deduplicate_runs([r1, r2]), deduplicate_runs([r2, r1]))
        self.assertTrue(deduplicate_runs([r1, r2])[0]["passed"])

    def test_none_preserved_and_only_passing_in_geomean(self) -> None:
        rows = [
            {"target_id": "opA", "seed": 42, "passed": False, "speedup_vs_compile": 9.0, "speedup_vs_eager": None},
            {"target_id": "opA", "seed": 43, "passed": True, "speedup_vs_compile": 2.0, "speedup_vs_eager": None},
        ]
        self.assertAlmostEqual(geometric_mean_speedup(rows), 2.0)
        summary = summarize_by_target(rows)
        self.assertIsNone(summary["opA"]["geomean_speedup_vs_eager"])


if __name__ == "__main__":
    unittest.main()
"""

    hidden_test = """\
import itertools
import math
from stats_agg import deduplicate_runs, geometric_mean_speedup, summarize_by_target

# 1. Order-independent tie-breaking hierarchy across all permutations:
#    passed > higher round_idx > lower cand_ms > lexicographically smallest candidate_id
cands = [
    {"target_id": "op1", "seed": 1, "passed": False, "round_idx": 5, "cand_ms": 0.1, "candidate_id": "a"},
    {"target_id": "op1", "seed": 1, "passed": True, "round_idx": 1, "cand_ms": 0.2, "candidate_id": "a"},
    {"target_id": "op1", "seed": 1, "passed": True, "round_idx": 2, "cand_ms": 0.5, "candidate_id": "z"},
    {"target_id": "op1", "seed": 1, "passed": True, "round_idx": 2, "cand_ms": 0.4, "candidate_id": "c"},
    {"target_id": "op1", "seed": 1, "passed": True, "round_idx": 2, "cand_ms": 0.4, "candidate_id": "b"},
]
expected = deduplicate_runs(cands)
assert len(expected) == 1 and expected[0]["candidate_id"] == "b"
for perm in itertools.islice(itertools.permutations(cands), 24):
    assert deduplicate_runs(list(perm)) == expected

# 2. Strict None preservation when empty or all failing or all missing baseline
assert geometric_mean_speedup([]) is None
assert summarize_by_target([]) == {}
all_fail = [
    {"target_id": "op2", "seed": 1, "passed": False, "speedup_vs_compile": 5.0, "speedup_vs_eager": 6.0},
]
assert geometric_mean_speedup(all_fail) is None
s_fail = summarize_by_target(all_fail)
assert s_fail["op2"]["pass_rate"] == 0.0
assert s_fail["op2"]["geomean_speedup_vs_compile"] is None
assert s_fail["op2"]["geomean_speedup_vs_eager"] is None
assert s_fail["op2"]["best_speedup_vs_compile"] is None

# 3. Partial missing baselines + NaN/inf/non-positive filtered safely
mixed = [
    {"target_id": "op3", "seed": 1, "passed": True, "speedup_vs_compile": 1.0, "speedup_vs_eager": 2.0},
    {"target_id": "op3", "seed": 2, "passed": True, "speedup_vs_compile": 4.0, "speedup_vs_eager": None},
    {"target_id": "op3", "seed": 3, "passed": True, "speedup_vs_compile": float("nan"), "speedup_vs_eager": 8.0},
    {"target_id": "op3", "seed": 4, "passed": True, "speedup_vs_compile": -2.0, "speedup_vs_eager": float("inf")},
]
s_mix = summarize_by_target(mixed)
assert abs(s_mix["op3"]["geomean_speedup_vs_compile"] - 2.0) < 1e-9
assert abs(s_mix["op3"]["geomean_speedup_vs_eager"] - 4.0) < 1e-9
assert abs(s_mix["op3"]["best_speedup_vs_compile"] - 4.0) < 1e-9
print("ALL HIDDEN CHECKS PASSED")
"""

    prompt = (
        "Fix the multi-seed benchmark aggregator bugs in `stats_agg.py`.\n\n"
        "Requirements:\n"
        "1. `deduplicate_runs(records)` must be completely order-independent per `(target_id, seed)`, "
        "selecting the best record by priority: `passed=True` > higher `round_idx` (or `turn`) > "
        "lower positive finite `cand_ms` > lexicographically smallest `candidate_id`.\n"
        "2. `geometric_mean_speedup` must include ONLY passing (`passed=True`) runs with positive finite "
        "speedups, returning `None` (never `0.0`) when no valid passing runs exist.\n"
        "3. `summarize_by_target` must strictly preserve `None` for missing baselines (never fabricating `0.0`).\n\n"
        "Inspect workspace files, run `python3 -m unittest discover -s tests -v`, fix `stats_agg.py` in place, "
        "verify tests pass, and summarize the fix."
    )
    return AgenticSweTask(
        task_id="swe_benchmark_aggregator",
        bucket="gpu_static",
        title="Multi-Seed Benchmark Aggregator None-Preservation & Dedup Bugs",
        prompt=prompt,
        initial_files={"stats_agg.py": buggy_stats_py, "tests/test_stats_agg.py": starter_test_py},
        hidden_test_script=hidden_test,
        gold_patch_files={"stats_agg.py": gold_stats_py},
    )


def build_agentic_swe_tasks(buckets: Sequence[str] | None = None) -> list[AgenticSweTask]:
    """Return the deterministic 12-task Track A SWE suite, optionally filtered by bucket(s)."""
    all_tasks = [
        # Bucket 1: python_debug (4)
        _task_lru_ttl_cache(),
        _task_dag_scheduler(),
        _task_interval_merger(),
        _task_config_interpolator(),
        # Bucket 2: systems_numerical (4)
        _task_ring_buffer_wrap(),
        _task_logsumexp_stability(),
        _task_wal_recovery(),
        _task_rate_limiter_token_bucket(),
        # Bucket 3: gpu_static (4)
        _task_stride_layout_verifier(),
        _task_tile_roofline_planner(),
        _task_triton_ast_linter(),
        _task_benchmark_aggregator(),
    ]
    if buckets is None:
        return all_tasks
    requested = list(buckets)
    unknown = [b for b in requested if b not in SWE_BUCKETS]
    if unknown:
        raise ValueError(f"Unknown SWE bucket(s) {unknown}; expected subset of {SWE_BUCKETS}")
    wanted = set(requested)
    return [task for task in all_tasks if task.bucket in wanted]


# ---------------------------------------------------------------------------
# Track B: Holdout KernelForge Task Adapter & Loader
# ---------------------------------------------------------------------------


def _infer_target_dtype_and_roofline(target: HaloBenchmarkTarget) -> tuple[str, int, int]:
    """Estimate primary dtype, minimum bytes moved, and FLOPs from a HaloBenchmarkTarget's OperatorSpec."""
    spec = target.operator_spec
    arg_dtypes = {arg.name: arg.dtype for arg in spec.tensor_args}
    float_dtypes = [arg.dtype for arg in spec.tensor_args if "float" in arg.dtype or "half" in arg.dtype]
    dtype = float_dtypes[0] if float_dtypes else (spec.tensor_args[0].dtype if spec.tensor_args else "bfloat16")

    if not spec.warmup_buckets:
        return dtype, 0, 0

    shapes = spec.warmup_buckets[0].shapes
    input_bytes = 0
    primary_elems = 0
    for idx, (name, shape) in enumerate(shapes.items()):
        elems = math.prod(int(d) for d in shape) if shape else 1
        if idx == 0:
            primary_elems = elems
        eb = _DTYPE_BYTES.get(arg_dtypes.get(name, dtype), 2)
        input_bytes += elems * eb

    out_bytes = primary_elems * _DTYPE_BYTES.get(dtype, 2)
    min_bytes_moved = max(1, int(input_bytes + out_bytes))
    flops = max(1, int(primary_elems * 8))
    return dtype, min_bytes_moved, flops


def _build_halobench_kf_prompt(
    target: HaloBenchmarkTarget,
    *,
    target_arch: str,
    dtype: str,
    min_bytes_moved: int,
    flops: int,
) -> str:
    return (
        "Synthesize an optimized Triton `class ModelNew(nn.Module)` replacing the reference PyTorch `Model` below.\n\n"
        f"- Target ID: `{target.target_id}` ({target.title})\n"
        f"- Target Hardware: `{target_arch}` (dtype `{dtype}`)\n"
        f"- Family / Bucket: `{target.bucket}`\n"
        f"- Bottleneck Regime: `{target.bottleneck_regime}`\n"
        f"- Minimum Bytes Moved (roofline bound): {min_bytes_moved} bytes, FLOPs: {flops}\n"
        f"- Rationale: {target.rationale}\n"
        f"- Key Failure Boundary: {target.expected_failure_boundary}\n\n"
        "Reference PyTorch implementation:\n"
        f"```python\n{target.reference_code.strip()}\n```\n\n"
        "Use `validate_strategist_plan`, `check_kernel_ast`, and `profile_kernel` to iterate on your Triton kernel, "
        "then finalize your best solution with `submit_kernel`."
    )


def halobench_target_to_kf_task(
    target: HaloBenchmarkTarget,
    *,
    target_arch: str = "SM90",
) -> dict[str, Any]:
    """Adapt a ``HaloBenchmarkTarget`` into a ``KernelForgeEnvironment``-compatible eval-holdout task dict."""
    dtype, min_bytes_moved, flops = _infer_target_dtype_and_roofline(target)
    prompt = _build_halobench_kf_prompt(
        target,
        target_arch=target_arch,
        dtype=dtype,
        min_bytes_moved=min_bytes_moved,
        flops=flops,
    )
    context: dict[str, Any] = {
        "answer": target.reference_code,
        "reference_code": target.reference_code,
        "seed": 42,
        "family": target.bucket,
        "bottleneck_class": target.bottleneck_regime,
        "target_arch": target_arch,
        "dtype": dtype,
        "min_bytes_moved": min_bytes_moved,
        "flops": flops,
        "task_id": target.target_id,
        "source_suite": "halobench_eval_holdout",
        "dataset_split": AGENTIC_EVAL_SPLIT,
        "is_eval_holdout": True,
    }
    return {
        "task_id": target.target_id,
        "title": target.title,
        "source_suite": "halobench_eval_holdout",
        "family": target.bucket,
        "bottleneck_class": target.bottleneck_regime,
        "target_arch": target_arch,
        "prompt": prompt,
        "context": context,
        "dataset_split": AGENTIC_EVAL_SPLIT,
        "is_eval_holdout": True,
    }


def _extract_prompt_text(raw_prompt: Any) -> str:
    if isinstance(raw_prompt, str):
        return raw_prompt
    if isinstance(raw_prompt, list):
        for msg in reversed(raw_prompt):
            if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                return msg["content"]
        parts = [str(msg.get("content", "")) for msg in raw_prompt if isinstance(msg, dict) and msg.get("content")]
        return "\n\n".join(parts)
    return str(raw_prompt or "")


def _ring2_row_to_kf_task(row: dict[str, Any], *, target_arch: str) -> dict[str, Any]:
    parsed_ans: dict[str, Any] = {}
    raw_ans = row.get("answer")
    if isinstance(raw_ans, dict):
        parsed_ans = dict(raw_ans)
    elif isinstance(raw_ans, str) and raw_ans.strip().startswith("{"):
        try:
            loaded = json.loads(raw_ans)
            if isinstance(loaded, dict):
                parsed_ans = loaded
        except json.JSONDecodeError:
            parsed_ans = {}

    task_id = str(row.get("id") or row.get("task_id") or parsed_ans.get("problem_id") or "ring2_task")
    family = str(row.get("family") or parsed_ans.get("family") or "op_dag")
    bottleneck_class = str(row.get("bottleneck_class") or parsed_ans.get("bottleneck_class") or "memory_bound_fusion")
    reference_code = str(row.get("reference_code") or parsed_ans.get("reference_code") or "")
    if not reference_code and isinstance(raw_ans, str) and "class Model" in raw_ans:
        reference_code = raw_ans
    seed = int(row.get("seed", parsed_ans.get("seed", 0)) or 0)
    min_bytes_moved = int(row.get("min_bytes_moved", parsed_ans.get("min_bytes_moved", 0)) or 0)
    flops = int(row.get("flops", parsed_ans.get("flops", 0)) or 0)
    dtype = str(row.get("dtype") or parsed_ans.get("dtype") or "bfloat16")
    prompt = _extract_prompt_text(row.get("prompt"))

    context: dict[str, Any] = {
        "answer": reference_code if reference_code else raw_ans,
        "reference_code": reference_code,
        "seed": seed,
        "family": family,
        "bottleneck_class": bottleneck_class,
        "target_arch": target_arch,
        "dtype": dtype,
        "min_bytes_moved": min_bytes_moved,
        "flops": flops,
        "task_id": task_id,
        "source_suite": "ring2_eval_holdout",
        "dataset_split": AGENTIC_EVAL_SPLIT,
        "is_eval_holdout": True,
    }
    return {
        "task_id": task_id,
        "source_suite": "ring2_eval_holdout",
        "family": family,
        "bottleneck_class": bottleneck_class,
        "target_arch": target_arch,
        "prompt": prompt,
        "context": context,
        "dataset_split": AGENTIC_EVAL_SPLIT,
        "is_eval_holdout": True,
    }


def _load_diverse_ring2_tasks(
    ring2_jsonl: str | Path,
    *,
    max_ring2: int,
    target_arch: str,
) -> list[dict[str, Any]]:
    path = Path(ring2_jsonl)
    if not path.is_file():
        logger.warning("Ring-2 eval JSONL not found at %s; skipping Ring-2 tasks", path)
        return []

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed JSONL line %d in %s", line_no, path)
                continue
            if isinstance(parsed, dict):
                rows.append(parsed)

    # First pass: select 1 task per distinct family for maximum coverage.
    selected: list[dict[str, Any]] = []
    selected_indices: set[int] = set()
    seen_families: set[str] = set()
    for idx, row in enumerate(rows):
        if len(selected) >= max_ring2:
            break
        task = _ring2_row_to_kf_task(row, target_arch=target_arch)
        if task["family"] not in seen_families:
            seen_families.add(task["family"])
            selected.append(task)
            selected_indices.add(idx)

    # Second pass: backfill remaining slots if fewer than max_ring2 distinct families exist.
    if len(selected) < max_ring2:
        for idx, row in enumerate(rows):
            if len(selected) >= max_ring2:
                break
            if idx in selected_indices:
                continue
            selected.append(_ring2_row_to_kf_task(row, target_arch=target_arch))
            selected_indices.add(idx)

    return selected


def build_agentic_kernelforge_tasks(
    *,
    ring2_jsonl: str | Path | None = None,
    halobench_ids: Sequence[str] | None = None,
    max_ring2: int = 4,
    max_halobench: int = 4,
    target_arch: str = "SM90",
) -> list[dict[str, Any]]:
    """Build holdout Track B KernelForge tasks combining diverse Ring-2 rows and HaloBench targets."""
    tasks: list[dict[str, Any]] = []

    if ring2_jsonl is not None and max_ring2 > 0:
        tasks.extend(_load_diverse_ring2_tasks(ring2_jsonl, max_ring2=int(max_ring2), target_arch=target_arch))

    if max_halobench > 0:
        registry = build_halo_unfused_targets()
        raw_ids = DEFAULT_HALOBENCH_EVAL_IDS if halobench_ids is None else tuple(halobench_ids)
        for raw_id in raw_ids[: int(max_halobench)]:
            tid = resolve_halobench_target_id(str(raw_id))
            if tid not in registry:
                raise KeyError(f"Unknown HaloBench target_id {raw_id!r}")
            tasks.append(halobench_target_to_kf_task(registry[tid], target_arch=target_arch))

    # Fail-closed invariant: every returned task is strictly tagged as eval_holdout.
    for task in tasks:
        task["dataset_split"] = AGENTIC_EVAL_SPLIT
        task["is_eval_holdout"] = True
        if isinstance(task.get("context"), dict):
            task["context"]["dataset_split"] = AGENTIC_EVAL_SPLIT
            task["context"]["is_eval_holdout"] = True

    return tasks


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for listing Track A / Track B agentic evaluation tasks."""
    parser = argparse.ArgumentParser(description="Inspect Track A (SWE) and Track B (KernelForge) agentic eval tasks.")
    parser.add_argument(
        "--track",
        choices=("swe", "kernelforge", "all"),
        default="all",
        help="Evaluation track to list (default: all).",
    )
    parser.add_argument(
        "--max-halobench",
        type=int,
        default=4,
        help="Maximum HaloBench targets to include when listing Track B tasks (default: 4).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """List seeded SWE and/or holdout KernelForge agentic evaluation tasks."""
    args = parse_args(argv)
    if args.track in ("swe", "all"):
        swe_tasks = build_agentic_swe_tasks()
        print(f"Track A SWE tasks ({len(swe_tasks)}):")
        for task in swe_tasks:
            print(f"  - {task.task_id} [{task.bucket}]: {task.title}")
    if args.track in ("kernelforge", "all"):
        kf_tasks = build_agentic_kernelforge_tasks(max_ring2=0, max_halobench=int(args.max_halobench))
        print(f"Track B KernelForge tasks ({len(kf_tasks)}):")
        for task in kf_tasks:
            print(f"  - {task.get('problem_id', task.get('id', 'unknown'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
