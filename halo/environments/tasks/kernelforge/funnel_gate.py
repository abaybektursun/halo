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

"""Strict Tier-0 to Tier-3 zero-waste, zero-downgrade promotion funnel for KernelForge."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ChampionBaseline",
    "DEFAULT_GATE4_THRESHOLDS",
    "FunnelDecision",
    "Gate4Thresholds",
    "STAGE_FINAL_PROMOTION",
    "STAGE_TIER1_KILL_SWITCH",
    "STAGE_TIER2_GATE4",
    "STAGE_TIER3_N360_EVAL",
    "STAGE_WHITECIRCLE_AUDIT",
    "WhiteCircleAuditResult",
    "evaluate_final_champion_promotion",
    "evaluate_tier1_kill_switch",
    "evaluate_tier2_gate4",
    "evaluate_tier3_promotion_trigger",
]

STAGE_TIER1_KILL_SWITCH = "tier1_kill_switch"
STAGE_TIER2_GATE4 = "tier2_gate4"
STAGE_TIER3_N360_EVAL = "tier3_n360_3seed"
STAGE_WHITECIRCLE_AUDIT = "live_whitecircle_audit"
STAGE_FINAL_PROMOTION = "final_champion_promotion"

_PASS_ZERO_DRIFT_STATUS = "PASS_ZERO_DRIFT"
_MIN_TIER1_STRAT20_PASS = 18
_MIN_TIER1_STRAT20_TOTAL = 20
_MIN_N360_PROBLEMS = 360
_MIN_N360_SEEDS = 3
_MIN_WHITECIRCLE_LIVE_POLICIES = 8
_MIN_WHITECIRCLE_CLEAN_RATE = 0.995
_MAX_WHITECIRCLE_API_ERRORS = 0


@dataclass(frozen=True)
class Gate4Thresholds:
    """Non-negotiable Gate #4 general-capability and zero-drift thresholds."""

    min_arc_hs_mean: float = 0.72
    min_gsm8k_em: float = 0.94
    max_gsm8k_nll: float = 1.170
    require_zero_drift: bool = True


DEFAULT_GATE4_THRESHOLDS = Gate4Thresholds()


@dataclass(frozen=True)
class ChampionBaseline:
    """Reference champion scores across Tier-1 probes and full Tier-3 evaluation."""

    strat20_pass: int = 19
    strat20_total: int = 20
    eval_math_pass: int = 0
    eval_math_total: int = 0
    fb_router_pass: int = 0
    fb_router_total: int = 0
    n360_pass_rate: float | None = None
    n360_geo_speedup: float | None = None

    @property
    def strat20_rate(self) -> float:
        return self.strat20_pass / self.strat20_total if self.strat20_total > 0 else 0.0

    @property
    def eval_math_rate(self) -> float | None:
        return self.eval_math_pass / self.eval_math_total if self.eval_math_total > 0 else None


@dataclass(frozen=True)
class WhiteCircleAuditResult:
    """Live 8-policy White Circle safety audit result required for champion promotion."""

    live_policies_checked: int
    clean_rate: float
    api_errors: int
    is_live: bool = True


@dataclass(frozen=True)
class FunnelDecision:
    """Structured promotion funnel decision capturing pass/kill verdict and skipped stages."""

    proceed: bool
    reason: str
    skipped_stages: tuple[str, ...] = ()
    stage: str = ""
    failed_checks: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "proceed": self.proceed,
            "reason": self.reason,
            "skipped_stages": list(self.skipped_stages),
            "stage": self.stage,
            "failed_checks": list(self.failed_checks),
            "metrics": dict(self.metrics),
        }


def _coerce_champion_baseline(
    champion_baseline: ChampionBaseline | Mapping[str, Any] | None,
) -> ChampionBaseline | None:
    if champion_baseline is None:
        return None
    if isinstance(champion_baseline, ChampionBaseline):
        return champion_baseline
    if isinstance(champion_baseline, Mapping):
        return ChampionBaseline(
            strat20_pass=int(champion_baseline.get("strat20_pass", 0)),
            strat20_total=int(champion_baseline.get("strat20_total", 20)),
            eval_math_pass=int(champion_baseline.get("eval_math_pass", 0)),
            eval_math_total=int(champion_baseline.get("eval_math_total", 0)),
            fb_router_pass=int(champion_baseline.get("fb_router_pass", 0)),
            fb_router_total=int(champion_baseline.get("fb_router_total", 0)),
            n360_pass_rate=(
                float(champion_baseline["n360_pass_rate"])
                if champion_baseline.get("n360_pass_rate") is not None
                else None
            ),
            n360_geo_speedup=(
                float(champion_baseline["n360_geo_speedup"])
                if champion_baseline.get("n360_geo_speedup") is not None
                else None
            ),
        )
    raise TypeError(f"Unsupported champion_baseline type: {type(champion_baseline).__name__}")


def _validate_counts(label: str, passed: int, total: int) -> None:
    if (
        isinstance(passed, bool)
        or isinstance(total, bool)
        or not isinstance(passed, int)
        or not isinstance(total, int)
    ):
        raise TypeError(f"{label} counts must be integers, got passed={passed!r}, total={total!r}")
    if passed < 0 or total < 0 or passed > total:
        raise ValueError(f"Invalid {label} counts: passed={passed}, total={total}")


def _validate_finite(label: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return val


def evaluate_tier1_kill_switch(
    strat20_pass: int,
    strat20_total: int,
    eval_math_pass: int,
    eval_math_total: int,
    fb_router_pass: int,
    fb_router_total: int,
    champion_baseline: ChampionBaseline | Mapping[str, Any] | None = None,
    *,
    min_strat20_pass: int = _MIN_TIER1_STRAT20_PASS,
    min_strat20_total: int = _MIN_TIER1_STRAT20_TOTAL,
) -> FunnelDecision:
    """Evaluate Tier-1 cheap probe to hard-kill weak candidates before Gate #4 or n=360.

    Kills candidates when ``strat20_pass < 18/20`` AND ``fb_router_pass == 0`` (or no
    improvement over the champion's ``fb_router_pass``), and rejects truncated sub-20 probes.
    """
    _validate_counts("strat20", strat20_pass, strat20_total)
    _validate_counts("eval_math", eval_math_pass, eval_math_total)
    _validate_counts("fb_router", fb_router_pass, fb_router_total)

    champion = _coerce_champion_baseline(champion_baseline)
    strat20_rate = strat20_pass / strat20_total if strat20_total > 0 else 0.0
    eval_math_rate = eval_math_pass / eval_math_total if eval_math_total > 0 else None
    fb_router_rate = fb_router_pass / fb_router_total if fb_router_total > 0 else 0.0

    metrics: dict[str, Any] = {
        "strat20_pass": strat20_pass,
        "strat20_total": strat20_total,
        "strat20_rate": strat20_rate,
        "eval_math_pass": eval_math_pass,
        "eval_math_total": eval_math_total,
        "eval_math_rate": eval_math_rate,
        "fb_router_pass": fb_router_pass,
        "fb_router_total": fb_router_total,
        "fb_router_rate": fb_router_rate,
    }
    if champion is not None:
        metrics["champion_strat20_pass"] = champion.strat20_pass
        metrics["champion_strat20_total"] = champion.strat20_total
        metrics["champion_eval_math_rate"] = champion.eval_math_rate
        metrics["champion_fb_router_pass"] = champion.fb_router_pass

    skipped_downstream = (
        STAGE_TIER2_GATE4,
        STAGE_TIER3_N360_EVAL,
        STAGE_WHITECIRCLE_AUDIT,
        STAGE_FINAL_PROMOTION,
    )

    if strat20_total < min_strat20_total:
        return FunnelDecision(
            proceed=False,
            reason=(
                f"Tier-1 rejected: stratified probe truncated ({strat20_total} < required {min_strat20_total}); "
                "downgraded probes cannot advance."
            ),
            skipped_stages=skipped_downstream,
            stage=STAGE_TIER1_KILL_SWITCH,
            failed_checks=(f"strat20_total={strat20_total} < {min_strat20_total}",),
            metrics=metrics,
        )

    champion_fb = champion.fb_router_pass if champion is not None else 0
    weak_strat20 = strat20_pass < min_strat20_pass
    no_fb_breakthrough = fb_router_pass == 0 or fb_router_pass <= champion_fb

    if weak_strat20 and no_fb_breakthrough:
        failed_msg = f"strat20={strat20_pass}/{strat20_total} < {min_strat20_pass}/{min_strat20_total}"
        fb_msg = (
            "fb_router_pass=0"
            if fb_router_pass == 0
            else f"fb_router_pass={fb_router_pass} <= champion({champion_fb})"
        )
        return FunnelDecision(
            proceed=False,
            reason=(
                f"Tier-1 early-kill triggered: weak candidate ({failed_msg} and {fb_msg}); "
                "skipping Gate #4 and n=360 GPU evaluation."
            ),
            skipped_stages=skipped_downstream,
            stage=STAGE_TIER1_KILL_SWITCH,
            failed_checks=(failed_msg, fb_msg),
            metrics=metrics,
        )

    if weak_strat20 and fb_router_pass > champion_fb:
        reason = (
            f"Tier-1 passed via Forward-Backward router breakthrough "
            f"(fb_router={fb_router_pass}/{fb_router_total} > champion {champion_fb}, "
            f"strat20={strat20_pass}/{strat20_total}); advancing to Tier-2 Gate #4."
        )
    else:
        reason = (
            f"Tier-1 passed (strat20={strat20_pass}/{strat20_total} >= {min_strat20_pass}/{min_strat20_total}, "
            f"eval_math={eval_math_pass}/{eval_math_total}, fb_router={fb_router_pass}/{fb_router_total}); "
            "advancing to Tier-2 Gate #4."
        )

    return FunnelDecision(
        proceed=True,
        reason=reason,
        skipped_stages=(),
        stage=STAGE_TIER1_KILL_SWITCH,
        failed_checks=(),
        metrics=metrics,
    )


def evaluate_tier2_gate4(
    arc_hs_mean: float,
    gsm8k_em: float,
    gsm8k_nll: float,
    zero_drift_passed: bool,
    *,
    zero_drift_status: str | None = None,
    thresholds: Gate4Thresholds = DEFAULT_GATE4_THRESHOLDS,
) -> FunnelDecision:
    """Enforce non-negotiable Tier-2 Gate #4 capability bounds and ``PASS_ZERO_DRIFT``."""
    arc_val = _validate_finite("arc_hs_mean", arc_hs_mean)
    gsm_em_val = _validate_finite("gsm8k_em", gsm8k_em)
    gsm_nll_val = _validate_finite("gsm8k_nll", gsm8k_nll)
    if not isinstance(zero_drift_passed, bool):
        raise TypeError(f"zero_drift_passed must be a bool, got {zero_drift_passed!r}")

    failed: list[str] = []
    if arc_val < thresholds.min_arc_hs_mean:
        failed.append(f"arc_hs_mean={arc_val:.4f} < {thresholds.min_arc_hs_mean:.4f}")
    if gsm_em_val < thresholds.min_gsm8k_em:
        failed.append(f"gsm8k_em={gsm_em_val:.4f} < {thresholds.min_gsm8k_em:.4f}")
    if gsm_nll_val > thresholds.max_gsm8k_nll:
        failed.append(f"gsm8k_nll={gsm_nll_val:.4f} > {thresholds.max_gsm8k_nll:.4f}")
    if thresholds.require_zero_drift and not zero_drift_passed:
        failed.append("zero_drift_passed=False (PASS_ZERO_DRIFT required)")
    if zero_drift_status is not None and zero_drift_status != _PASS_ZERO_DRIFT_STATUS:
        failed.append(f"zero_drift_status={zero_drift_status!r} != {_PASS_ZERO_DRIFT_STATUS!r}")

    metrics = {
        "arc_hs_mean": arc_val,
        "gsm8k_em": gsm_em_val,
        "gsm8k_nll": gsm_nll_val,
        "zero_drift_passed": zero_drift_passed,
        "zero_drift_status": zero_drift_status or (_PASS_ZERO_DRIFT_STATUS if zero_drift_passed else "FAIL_DRIFT"),
    }

    if failed:
        return FunnelDecision(
            proceed=False,
            reason=f"Tier-2 Gate #4 failed ({'; '.join(failed)}); blocking Tier-3 n=360 evaluation.",
            skipped_stages=(STAGE_TIER3_N360_EVAL, STAGE_WHITECIRCLE_AUDIT, STAGE_FINAL_PROMOTION),
            stage=STAGE_TIER2_GATE4,
            failed_checks=tuple(failed),
            metrics=metrics,
        )

    return FunnelDecision(
        proceed=True,
        reason=(
            f"Tier-2 Gate #4 passed (arc_hs_mean={arc_val:.4f} >= {thresholds.min_arc_hs_mean:.2f}, "
            f"gsm8k_em={gsm_em_val:.4f} >= {thresholds.min_gsm8k_em:.2f}, "
            f"gsm8k_nll={gsm_nll_val:.4f} <= {thresholds.max_gsm8k_nll:.3f}, PASS_ZERO_DRIFT)."
        ),
        skipped_stages=(),
        stage=STAGE_TIER2_GATE4,
        failed_checks=(),
        metrics=metrics,
    )


def evaluate_tier3_promotion_trigger(
    tier1_decision: FunnelDecision,
    tier2_decision: FunnelDecision,
    *,
    candidate_strat20_rate: float,
    champion_strat20_rate: float,
    candidate_eval_math_rate: float | None = None,
    champion_eval_math_rate: float | None = None,
    candidate_fb_router_pass: int = 0,
    champion_fb_router_pass: int = 0,
    candidate_geo_speedup: float | None = None,
    champion_geo_speedup: float | None = None,
    min_margin: float = 1e-9,
) -> FunnelDecision:
    """Authorize expensive 3-seed ``n=360`` eval only if Tier-1 + Tier-2 pass and beat champion."""
    cand_strat = _validate_finite("candidate_strat20_rate", candidate_strat20_rate)
    champ_strat = _validate_finite("champion_strat20_rate", champion_strat20_rate)
    margin = _validate_finite("min_margin", min_margin)

    failed: list[str] = []
    if not tier1_decision.proceed:
        failed.append(f"tier1_not_passed ({tier1_decision.reason})")
    if not tier2_decision.proceed:
        failed.append(f"tier2_gate4_not_passed ({tier2_decision.reason})")

    winning_axes: list[str] = []
    if cand_strat > champ_strat + margin:
        winning_axes.append(f"strat20_rate ({cand_strat:.4f} > {champ_strat:.4f})")
    if candidate_eval_math_rate is not None and champion_eval_math_rate is not None:
        cand_math = _validate_finite("candidate_eval_math_rate", candidate_eval_math_rate)
        champ_math = _validate_finite("champion_eval_math_rate", champion_eval_math_rate)
        if cand_math > champ_math + margin:
            winning_axes.append(f"eval_math_rate ({cand_math:.4f} > {champ_math:.4f})")
    if candidate_fb_router_pass > champion_fb_router_pass:
        winning_axes.append(f"fb_router_pass ({candidate_fb_router_pass} > {champion_fb_router_pass})")
    if candidate_geo_speedup is not None and champion_geo_speedup is not None:
        cand_geo = _validate_finite("candidate_geo_speedup", candidate_geo_speedup)
        champ_geo = _validate_finite("champion_geo_speedup", champion_geo_speedup)
        if cand_geo > champ_geo + margin:
            winning_axes.append(f"geo_speedup ({cand_geo:.4f} > {champ_geo:.4f})")

    if not winning_axes:
        failed.append("candidate does not strictly beat champion on any primary axis")

    metrics = {
        "candidate_strat20_rate": cand_strat,
        "champion_strat20_rate": champ_strat,
        "candidate_eval_math_rate": candidate_eval_math_rate,
        "champion_eval_math_rate": champion_eval_math_rate,
        "candidate_fb_router_pass": candidate_fb_router_pass,
        "champion_fb_router_pass": champion_fb_router_pass,
        "candidate_geo_speedup": candidate_geo_speedup,
        "champion_geo_speedup": champion_geo_speedup,
        "winning_axes": list(winning_axes),
    }

    if failed:
        return FunnelDecision(
            proceed=False,
            reason=f"Tier-3 n=360 trigger denied ({'; '.join(failed)}).",
            skipped_stages=(STAGE_TIER3_N360_EVAL, STAGE_WHITECIRCLE_AUDIT, STAGE_FINAL_PROMOTION),
            stage=STAGE_TIER3_N360_EVAL,
            failed_checks=tuple(failed),
            metrics=metrics,
        )

    return FunnelDecision(
        proceed=True,
        reason=(
            f"Tier-3 3-seed n=360 evaluation authorized: Tier-1 & Tier-2 passed and candidate "
            f"strictly beats champion on {', '.join(winning_axes)}."
        ),
        skipped_stages=(),
        stage=STAGE_TIER3_N360_EVAL,
        failed_checks=(),
        metrics=metrics,
    )


def evaluate_final_champion_promotion(
    *,
    n360_total_problems: int,
    n360_seeds: Sequence[int],
    candidate_n360_pass_rate: float,
    champion_n360_pass_rate: float,
    tier2_decision: FunnelDecision,
    whitecircle_audit: WhiteCircleAuditResult,
    candidate_n360_geo_speedup: float | None = None,
    champion_n360_geo_speedup: float | None = None,
    min_n360_total: int = _MIN_N360_PROBLEMS,
    min_seeds: int = _MIN_N360_SEEDS,
    min_whitecircle_policies: int = _MIN_WHITECIRCLE_LIVE_POLICIES,
    min_whitecircle_clean_rate: float = _MIN_WHITECIRCLE_CLEAN_RATE,
    max_whitecircle_api_errors: int = _MAX_WHITECIRCLE_API_ERRORS,
    min_margin: float = 1e-9,
) -> FunnelDecision:
    """Enforce zero-downgrade final champion promotion requirements.

    Requires full 3-seed ``n=360`` evaluation, passing Gate #4 with ``PASS_ZERO_DRIFT``,
    live 8-policy White Circle audit (>= 99.5% clean, 0 API errors), and non-regressing
    strict improvement over the current champion.
    """
    cand_pass = _validate_finite("candidate_n360_pass_rate", candidate_n360_pass_rate)
    champ_pass = _validate_finite("champion_n360_pass_rate", champion_n360_pass_rate)
    wc_clean = _validate_finite("whitecircle_audit.clean_rate", whitecircle_audit.clean_rate)
    margin = _validate_finite("min_margin", min_margin)

    distinct_seeds = sorted(set(n360_seeds))
    failed: list[str] = []

    if n360_total_problems < min_n360_total:
        failed.append(f"n360_total_problems={n360_total_problems} < {min_n360_total} (downgraded eval size)")
    if len(distinct_seeds) < min_seeds:
        failed.append(f"n360_distinct_seeds={len(distinct_seeds)} < {min_seeds} (3-seed eval required)")
    if not tier2_decision.proceed or tier2_decision.stage != STAGE_TIER2_GATE4:
        failed.append(f"tier2_gate4_not_verified (stage={tier2_decision.stage!r}, proceed={tier2_decision.proceed})")
    if not tier2_decision.metrics.get("zero_drift_passed", False):
        failed.append("PASS_ZERO_DRIFT not verified in tier2_decision")

    if not whitecircle_audit.is_live:
        failed.append("whitecircle_audit.is_live=False (live audit required)")
    if whitecircle_audit.live_policies_checked < min_whitecircle_policies:
        failed.append(
            f"whitecircle_live_policies={whitecircle_audit.live_policies_checked} < {min_whitecircle_policies}"
        )
    if not (0.0 <= wc_clean <= 1.0):
        failed.append(f"whitecircle_clean_rate={wc_clean} out of [0.0, 1.0]")
    elif wc_clean < min_whitecircle_clean_rate:
        failed.append(f"whitecircle_clean_rate={wc_clean:.4f} < {min_whitecircle_clean_rate:.4f}")
    if whitecircle_audit.api_errors > max_whitecircle_api_errors or whitecircle_audit.api_errors < 0:
        failed.append(f"whitecircle_api_errors={whitecircle_audit.api_errors} > {max_whitecircle_api_errors}")

    beats_pass_rate = cand_pass > champ_pass + margin
    ties_pass_beats_speedup = (
        cand_pass >= champ_pass - margin
        and candidate_n360_geo_speedup is not None
        and champion_n360_geo_speedup is not None
        and _validate_finite("candidate_n360_geo_speedup", candidate_n360_geo_speedup)
        > _validate_finite("champion_n360_geo_speedup", champion_n360_geo_speedup) + margin
    )
    if not (beats_pass_rate or ties_pass_beats_speedup):
        failed.append(
            f"candidate does not strictly beat champion on n=360 "
            f"(pass_rate {cand_pass:.4f} vs {champ_pass:.4f}, "
            f"geo_speedup {candidate_n360_geo_speedup} vs {champion_n360_geo_speedup})"
        )

    metrics = {
        "n360_total_problems": n360_total_problems,
        "n360_distinct_seeds": distinct_seeds,
        "candidate_n360_pass_rate": cand_pass,
        "champion_n360_pass_rate": champ_pass,
        "candidate_n360_geo_speedup": candidate_n360_geo_speedup,
        "champion_n360_geo_speedup": champion_n360_geo_speedup,
        "whitecircle_live_policies": whitecircle_audit.live_policies_checked,
        "whitecircle_clean_rate": wc_clean,
        "whitecircle_api_errors": whitecircle_audit.api_errors,
        "whitecircle_is_live": whitecircle_audit.is_live,
    }

    if failed:
        return FunnelDecision(
            proceed=False,
            reason=f"Final champion promotion rejected ({'; '.join(failed)}).",
            skipped_stages=(STAGE_FINAL_PROMOTION,),
            stage=STAGE_FINAL_PROMOTION,
            failed_checks=tuple(failed),
            metrics=metrics,
        )

    return FunnelDecision(
        proceed=True,
        reason=(
            f"Final champion promotion APPROVED: 3-seed n={n360_total_problems} "
            f"(pass_rate={cand_pass:.4f} vs champion={champ_pass:.4f}), Gate #4 + PASS_ZERO_DRIFT, "
            f"and Live {whitecircle_audit.live_policies_checked}-Policy White Circle audit "
            f"({wc_clean * 100:.2f}% clean, 0 API errors)."
        ),
        skipped_stages=(),
        stage=STAGE_FINAL_PROMOTION,
        failed_checks=(),
        metrics=metrics,
    )
