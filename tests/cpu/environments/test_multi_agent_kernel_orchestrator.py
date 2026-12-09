"""CPU unit tests for `scripts.environments.evaluation.multi_agent_kernel_orchestrator`."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import TurnGeneration
from scripts.environments.evaluation.multi_agent_kernel_orchestrator import (
    ABLATION_ARMS,
    FAST_BUDGET,
    LONG_HORIZON_BUDGET,
    BudgetSpec,
    BudgetTracker,
    DryRunArchitect,
    LocalModelArchitect,
    ParetoKernelLedger,
    compare_multi_agent_arms,
    exact_mcnemar_p_value,
    run_parallel_islands_episode,
    run_single_agent_episode,
    run_team_episode,
)

_REF_CODE = """\
import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return x * 2.0 + 1.0

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(16, 64)]
"""


def _make_kernel(block_size: int, tag: str = "") -> str:
    return f"""\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def k_{tag or "v"}(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x * 2.0 + 1.0, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        k_{tag or "v"}[grid](x, out, n, BLOCK_SIZE={block_size})
        return out
"""


def _mock_task() -> dict[str, Any]:
    return {
        "task_id": "test_holdout_op",
        "target_arch": "SM100",
        "prompt": "Optimize the reference PyTorch kernel into Triton.",
        "context": {
            "answer": _REF_CODE,
            "reference_code": _REF_CODE,
            "target_arch": "SM100",
            "family": "test_family",
            "bottleneck_class": "memory_bound_fusion",
            "min_bytes_moved": 4096,
            "flops": 8192,
            "dataset_split": "eval_holdout",
            "is_eval_holdout": True,
        },
    }


def _mock_verifier_factory(speedup_by_block: dict[int, float]):
    def _verify(payload: dict[str, Any]) -> dict[str, Any]:
        src = str(payload.get("raw_candidate_code") or payload.get("candidate_code") or "")
        spd = 1.05
        spills = 2
        for bs, val in speedup_by_block.items():
            if f"BLOCK_SIZE={bs}" in src:
                spd = val
                spills = 0 if val >= 1.4 else 2
        ref_ms = 1.0
        cand_ms = ref_ms / spd
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "crashed": False,
            "timed_out": False,
            "candidate_timing": {"median_ms": cand_ms},
            "compile_timing": {"median_ms": ref_ms},
            "hbm_ref_bytes": 4_000_000,
            "hbm_cand_bytes": 2_000_000,
            "kernels_metadata": [
                {
                    "name": "k_v",
                    "n_regs": 32,
                    "n_spills": spills,
                    "ptx": {
                        "vec4_load_ratio": 1.0 if spills == 0 else 0.5,
                        "tcgen05_mma_count": 1 if spills == 0 else 0,
                    },
                }
            ],
            "privileged_feedback": (
                f"<privileged_compiler_feedback arch='SM100'>\n"
                f"parity: PASS | speedup_vs_compile={spd:.3f}x | spills={spills}\n"
                "</privileged_compiler_feedback>"
            ),
        }

    return _verify


def _tc(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_pareto_kernel_ledger_dominance_and_crossover_brief() -> None:
    ledger = ParetoKernelLedger()

    # Dominated kernel (slow + spills + low HBM)
    ledger.add_candidate_sync(
        island_id="island_0",
        candidate_id="cand_0",
        code=_make_kernel(128, "a"),
        speedup_vs_compile=1.10,
        spills=4,
        hbm_bytes_saved=100,
    )
    # Fast leader (dominates cand_0)
    ledger.add_candidate_sync(
        island_id="island_1",
        candidate_id="cand_0",
        code=_make_kernel(512, "b"),
        speedup_vs_compile=1.80,
        spills=0,
        hbm_bytes_saved=1_000_000,
    )
    # Pareto-incomparable HBM saver (lower speedup, higher HBM saved)
    ledger.add_candidate_sync(
        island_id="island_2",
        candidate_id="cand_0",
        code=_make_kernel(256, "c"),
        speedup_vs_compile=1.50,
        spills=0,
        hbm_bytes_saved=4_000_000,
    )
    # Cosmetic duplicate of island_1 -> deduplicated, not added twice
    added, _ = ledger.add_candidate_sync(
        island_id="island_3",
        candidate_id="cand_0",
        code="# comment only\n" + _make_kernel(512, "b"),
        speedup_vs_compile=1.75,
        spills=0,
        hbm_bytes_saved=1_000_000,
    )
    assert added is False

    frontier = ledger.pareto_frontier()
    assert len(frontier) == 2
    assert {e.island_id for e in frontier} == {"island_1", "island_2"}
    assert ledger.best_overall() is not None
    assert ledger.best_overall().island_id == "island_1"

    ledger.add_failed_hypothesis_sync(island_id="island_0", error_summary="parity_fail: max_abs=0.51 on row 2")
    ledger.add_failed_hypothesis_sync(island_id="island_3", error_summary="parity_fail: max_abs=0.99 on row 2")
    brief = ledger.format_crossover_brief("island_0")
    assert '<crossover_brief target_island="island_0"' in brief
    assert '<leader_kernel source_island="island_1"' in brief
    assert "shared_failed_hypotheses" in brief
    assert "[2x," in brief


def test_budget_tracker_simultaneous_hard_stops_and_presets() -> None:
    assert FAST_BUDGET.wall_clock_cap_s == 300.0
    assert FAST_BUDGET.usd_cap == 0.70
    assert FAST_BUDGET.profile_cap == 16
    assert LONG_HORIZON_BUDGET.wall_clock_cap_s == 900.0
    assert LONG_HORIZON_BUDGET.usd_cap == 2.00
    assert LONG_HORIZON_BUDGET.profile_cap == 32

    # 1. Wall-clock cap
    now = [100.0]
    t_wall = BudgetTracker(BudgetSpec(wall_clock_cap_s=10.0, usd_cap=5.0, profile_cap=10), clock_fn=lambda: now[0])
    assert t_wall.try_consume_profile() is True
    now[0] = 111.0
    assert t_wall.is_exhausted() is True
    assert t_wall.exhaustion_reason() == "wall_clock_cap"
    assert t_wall.try_consume_profile() is False

    # 2. USD cap (Frontier API + GPU time)
    t_usd = BudgetTracker(
        BudgetSpec(
            wall_clock_cap_s=300.0,
            usd_cap=0.10,
            profile_cap=10,
            frontier_in_uncached_per_mtok_usd=5.0,
            frontier_in_cached_per_mtok_usd=0.50,
            frontier_out_per_mtok_usd=25.0,
            gpu_hourly_usd=3.60,
        ),
        clock_fn=lambda: 0.0,
    )
    t_usd.record_frontier_usage(in_uncached=10_000, in_cached=0, out_tokens=2_000)  # 0.05 + 0.05 = $0.10
    assert t_usd.total_usd() == pytest.approx(0.10, abs=1e-6)
    assert t_usd.is_exhausted() is True
    assert t_usd.exhaustion_reason() == "usd_cap"

    # 3. Profile cap
    t_prof = BudgetTracker(BudgetSpec(wall_clock_cap_s=300.0, usd_cap=5.0, profile_cap=2), clock_fn=lambda: 0.0)
    assert t_prof.try_consume_profile() is True
    assert t_prof.try_consume_profile() is True
    assert t_prof.try_consume_profile() is False
    assert t_prof.exhaustion_reason() == "profile_cap"


def test_topology_a_team_episode_dry_run() -> None:
    task = _mock_task()
    architect = DryRunArchitect(simulated_in_tokens=400, simulated_out_tokens=100, bill_as_frontier=True)
    verifier = _mock_verifier_factory({256: 1.10, 512: 1.65})
    turn_idx = {"n": 0}

    async def _mock_engineer(
        messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort
    ) -> TurnGeneration:
        t = turn_idx["n"]
        turn_idx["n"] += 1
        if t == 0:
            return TurnGeneration(
                text="",
                tool_calls=[
                    _tc("t0_w", "write_kernel", {"code": _make_kernel(256, "team")}),
                    _tc("t0_p", "profile_kernel", {"candidate_id": "cand_0"}),
                ],
                reasoning="Write and profile baseline.",
                tokens=40,
                finish_reason="tool_calls",
            )
        if t == 1:
            return TurnGeneration(
                text="",
                tool_calls=[
                    _tc(
                        "t1_a",
                        "consult_architect",
                        {"question": "How to hit >1.5x?", "candidate_ids": "cand_0", "mode": "diagnose"},
                    )
                ],
                reasoning="Ask architect.",
                tokens=30,
                finish_reason="tool_calls",
            )
        if t == 2:
            return TurnGeneration(
                text="",
                tool_calls=[
                    _tc(
                        "t2_patch",
                        "patch_kernel",
                        {"base_id": "cand_0", "old_str": "BLOCK_SIZE=256", "new_str": "BLOCK_SIZE=512"},
                    ),
                    _tc("t2_prof", "profile_kernel", {"candidate_id": "cand_1"}),
                ],
                reasoning="Apply architect tile advice.",
                tokens=35,
                finish_reason="tool_calls",
            )
        return TurnGeneration(
            text="",
            tool_calls=[_tc("t3_sub", "submit_kernel", {"candidate_id": "cand_1"})],
            reasoning="Submit faster kernel.",
            tokens=20,
            finish_reason="tool_calls",
        )

    res = asyncio.run(
        run_team_episode(
            task,
            _mock_engineer,
            architect,
            budget=FAST_BUDGET,
            max_turns=6,
            architect_budget=2,
            verifier_fn=verifier,
        )
    )
    assert res.topology == "team"
    assert res.passed is True
    assert res.speedup_vs_compile == pytest.approx(1.65, abs=1e-3)
    assert res.r0_to_best_gain == pytest.approx(0.55, abs=1e-3)
    assert len(architect.consult_history) == 1
    assert res.budget_snapshot["architect_calls"] == 1
    assert res.budget_snapshot["profiles_used"] == 2
    assert res.budget_snapshot["frontier_api_usd"] > 0.0


def test_topology_b_parallel_islands_concurrent_barrier_and_crossover() -> None:
    task = _mock_task()
    architect = DryRunArchitect(simulated_in_tokens=500, simulated_out_tokens=150, bill_as_frontier=True)
    # Island 1 discovers a 2.10x kernel before barrier; stagnant islands receive crossover brief at turn 3!
    verifier = _mock_verifier_factory({128: 1.05, 256: 2.10, 512: 1.20, 1024: 1.15, 2048: 1.90})

    active_concurrent = {"cur": 0, "peak": 0}
    saw_crossover_by_island: dict[str, bool] = {}
    saw_prior_by_island: dict[str, bool] = {}

    def _factory(island_id: str, idx: int):
        state = {"t": 0}
        init_bs = [128, 256, 512, 1024][idx]

        async def _req(messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort) -> TurnGeneration:
            active_concurrent["cur"] += 1
            active_concurrent["peak"] = max(active_concurrent["peak"], active_concurrent["cur"])
            await asyncio.sleep(0.01)
            try:
                t = state["t"]
                state["t"] += 1
                joined = "\n".join(str(m.get("content") or "") for m in messages)
                if t == 0:
                    saw_prior_by_island[island_id] = f"Island {idx}" in joined
                    return TurnGeneration(
                        text="",
                        tool_calls=[
                            _tc(f"{island_id}_w0", "write_kernel", {"code": _make_kernel(init_bs, f"i{idx}")})
                        ],
                        reasoning="Write initial prior kernel.",
                        tokens=25,
                        finish_reason="tool_calls",
                    )
                if t == 1:
                    return TurnGeneration(
                        text="",
                        tool_calls=[_tc(f"{island_id}_p1", "profile_kernel", {"candidate_id": "cand_0"})],
                        reasoning="Profile initial candidate.",
                        tokens=20,
                        finish_reason="tool_calls",
                    )
                if t == 2:
                    return TurnGeneration(
                        text="",
                        tool_calls=[_tc(f"{island_id}_l2", "list_candidates", {})],
                        reasoning="Inspect candidates before barrier.",
                        tokens=15,
                        finish_reason="tool_calls",
                    )
                if t == 3:
                    saw_crossover_by_island[island_id] = (
                        "[CROSSOVER BARRIER ROUND 1" in joined and "<crossover_brief" in joined
                    )
                    return TurnGeneration(
                        text="",
                        tool_calls=[
                            _tc(
                                f"{island_id}_patch3",
                                "patch_kernel",
                                {
                                    "base_id": "cand_0",
                                    "old_str": f"BLOCK_SIZE={init_bs}",
                                    "new_str": "BLOCK_SIZE=2048",
                                },
                            ),
                            _tc(f"{island_id}_prof3", "profile_kernel", {"candidate_id": "cand_1"}),
                        ],
                        reasoning="Apply crossover mutation.",
                        tokens=30,
                        finish_reason="tool_calls",
                    )
                return TurnGeneration(
                    text="",
                    tool_calls=[_tc(f"{island_id}_sub", "submit_kernel", {"candidate_id": "cand_0"})],
                    reasoning="Finalize island.",
                    tokens=15,
                    finish_reason="tool_calls",
                )
            finally:
                active_concurrent["cur"] -= 1

        return _req

    res = asyncio.run(
        run_parallel_islands_episode(
            task,
            _factory,
            architect=architect,
            arm_id="M5_multi_frontier_ft",
            num_islands=4,
            sync_interval_turns=3,
            max_turns_per_island=5,
            budget=LONG_HORIZON_BUDGET,
            verifier_fn=verifier,
        )
    )
    assert res.topology == "parallel_islands"
    assert len(res.island_results) == 4
    assert active_concurrent["peak"] >= 2, "Expected true concurrent execution across islands via asyncio.gather"
    assert all(saw_prior_by_island.values()), f"Distinct Turn-0 priors missing: {saw_prior_by_island}"
    assert all(saw_crossover_by_island.values()), f"Barrier crossover brief missing: {saw_crossover_by_island}"
    assert len(res.crossover_rounds) == 1
    assert len(architect.crossover_history) == 1
    assert res.winning_island_id == "island_1"
    assert res.speedup_vs_compile == pytest.approx(2.10, abs=1e-3)
    assert res.long_horizon_metrics["shared_unique_verified"] >= 4


def test_parallel_islands_hard_stop_and_local_self_architect_zero_frontier_usd() -> None:
    task = _mock_task()
    verifier = _mock_verifier_factory({128: 1.15})

    async def _local_arch_backend(
        messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort
    ) -> TurnGeneration:
        return TurnGeneration(text='{"island_0": "Try BLOCK_SIZE=256"}', tool_calls=[], reasoning="", tokens=12)

    local_arch = LocalModelArchitect(_local_arch_backend)

    def _factory(island_id: str, idx: int):
        state = {"t": 0}

        async def _req(messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort) -> TurnGeneration:
            t = state["t"]
            state["t"] += 1
            return TurnGeneration(
                text="",
                tool_calls=[
                    _tc(f"{island_id}_{t}", "profile_kernel", {"code": _make_kernel(128 + 16 * t, f"h{idx}_{t}")})
                ],
                reasoning="Keep profiling until budget cap hits.",
                tokens=15,
                finish_reason="tool_calls",
            )

        return _req

    # Hard profile_cap=2 must halt all 4 islands cleanly with zero deadlock and $0 Frontier USD!
    res = asyncio.run(
        run_parallel_islands_episode(
            task,
            _factory,
            architect=local_arch,
            arm_id="M4_multi_ft_self",
            num_islands=4,
            sync_interval_turns=2,
            max_turns_per_island=6,
            budget=BudgetSpec(wall_clock_cap_s=60.0, usd_cap=1.0, profile_cap=2),
            verifier_fn=verifier,
        )
    )
    assert res.budget_snapshot["profiles_used"] <= 2
    assert res.budget_snapshot["frontier_api_usd"] == 0.0
    assert res.exhaustion_reason == "profile_cap"

    # Single-agent smoke test
    s_turn = {"n": 0}

    async def _single_req(
        messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort
    ) -> TurnGeneration:
        if s_turn["n"] == 0:
            s_turn["n"] += 1
            return TurnGeneration(
                text="",
                tool_calls=[_tc("s0", "profile_kernel", {"code": _make_kernel(128, "s0")})],
                reasoning="",
                tokens=20,
                finish_reason="tool_calls",
            )
        return TurnGeneration(
            text="",
            tool_calls=[_tc("s1", "submit_kernel", {"candidate_id": "cand_0"})],
            reasoning="",
            tokens=15,
            finish_reason="tool_calls",
        )

    s_res = asyncio.run(run_single_agent_episode(task, _single_req, verifier_fn=verifier, max_turns=4))
    assert s_res.passed is True
    assert s_res.speedup_vs_compile == pytest.approx(1.15, abs=1e-3)


def test_ablation_arms_and_statistical_comparator() -> None:
    assert set(ABLATION_ARMS.keys()) == {
        "M1_single_base",
        "M2_single_ft",
        "M3_single_frontier",
        "M4_multi_ft_self",
        "M5_multi_frontier_ft",
        "M6_multi_frontier_base",
    }
    assert ABLATION_ARMS["M4_multi_ft_self"].uses_frontier is False
    assert exact_mcnemar_p_value(0, 6) == pytest.approx(2.0 / 64.0, abs=1e-9)
    assert exact_mcnemar_p_value(3, 3) == 1.0

    # Synthetic matched 6-task dataset comparing M3_single_frontier vs M5_multi_frontier_ft
    arm_results = {
        "M3_single_frontier": [
            {
                "task_id": f"op_{i}",
                "passed": i < 3,
                "speedup_vs_compile": 1.2 if i < 3 else 0.0,
                "first_pass_speedup": 1.1 if i < 3 else 0.0,
                "best_profiled_speedup": 1.2 if i < 3 else 0.0,
                "total_usd": 0.40,
                "wall_clock_s": 120.0,
                "num_profiles": 8,
            }
            for i in range(6)
        ],
        "M5_multi_frontier_ft": [
            {
                "task_id": f"op_{i}",
                "passed": True,
                "speedup_vs_compile": 1.6,
                "first_pass_speedup": 1.15,
                "best_profiled_speedup": 1.6,
                "total_usd": 0.35,
                "wall_clock_s": 110.0,
                "num_profiles": 12,
            }
            for i in range(6)
        ],
    }
    rep1 = compare_multi_agent_arms(arm_results, baseline_arm="M3_single_frontier", n_bootstrap=500, seed=123)
    rep2 = compare_multi_agent_arms(arm_results, baseline_arm="M3_single_frontier", n_bootstrap=500, seed=123)
    assert rep1 == rep2, "Paired bootstrap CIs must be deterministic for fixed seed"

    m3 = rep1["arms"]["M3_single_frontier"]
    m5 = rep1["arms"]["M5_multi_frontier_ft"]
    # Survivorship-free effective geomean: 3 passes at 1.2x + 3 fails at 1.0x -> sqrt(1.2) ~= 1.095445
    assert m3["effective_geomean_speedup_all"] == pytest.approx(1.2**0.5, abs=1e-4)
    assert m3["pass_weighted_geomean"] == pytest.approx(0.5 * 1.2, abs=1e-4)
    assert m5["effective_geomean_speedup_all"] == pytest.approx(1.6, abs=1e-4)
    assert m5["fast_at_1_5"] == pytest.approx(1.0, abs=1e-6)
    assert len(m5["anytime_pareto"]["vs_usd"]) > 0
    assert len(m5["anytime_pareto"]["vs_wall_min"]) > 0
    assert len(m5["anytime_pareto"]["vs_profiles"]) > 0

    pw = rep1["pairwise_vs_baseline"]["M5_multi_frontier_ft"]
    assert pw["mcnemar_fast_1_0"]["baseline_only"] == 0
    assert pw["mcnemar_fast_1_0"]["candidate_only"] == 3
    assert pw["mcnemar_fast_1_0"]["p_value"] == pytest.approx(0.25, abs=1e-6)
    assert pw["delta_effective_geomean_ci95"]["ci_low"] > 0.0
    assert "| `M5_multi_frontier_ft` |" in rep1["markdown_table"]
    assert "McNemar p" in rep1["markdown_table"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
