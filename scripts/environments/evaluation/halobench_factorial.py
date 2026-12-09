#!/usr/bin/env python
"""2x3 Factorial HaloBench analysis, two-frontier trace combiner, and Markdown report renderer.

Supports full 6-arm matched-budget ablations across two Frontier backbones:
  Primary cohort: Arm A (Frontier Alone), Arm B (+KernelForge FT), Arm C (+Inkling Base)
  Compare cohort: Arm D (Compare Frontier Alone), Arm E (+KernelForge FT), Arm F (+Inkling Base)
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "kernelforge.factorial_2x3.v1"

PRIMARY_ALONE_ARM = "arm_a_frontier_alone"
PRIMARY_PLUS_FT_ARM = "arm_b_frontier_plus_kernelforge_ft"
PRIMARY_PLUS_BASE_ARM = "arm_c_frontier_plus_inkling_base"

COMPARE_ALONE_ARM = "arm_d_compare_frontier_alone"
COMPARE_PLUS_FT_ARM = "arm_e_compare_frontier_plus_kernelforge_ft"
COMPARE_PLUS_BASE_ARM = "arm_f_compare_frontier_plus_inkling_base"

PRIMARY_COHORT_ARMS: tuple[str, str, str] = (
    PRIMARY_ALONE_ARM,
    PRIMARY_PLUS_FT_ARM,
    PRIMARY_PLUS_BASE_ARM,
)
COMPARE_COHORT_ARMS: tuple[str, str, str] = (
    COMPARE_ALONE_ARM,
    COMPARE_PLUS_FT_ARM,
    COMPARE_PLUS_BASE_ARM,
)
FACTORIAL_6_ARMS: tuple[str, ...] = (*PRIMARY_COHORT_ARMS, *COMPARE_COHORT_ARMS)

PRIMARY_TO_COMPARE_ARM_MAP: dict[str, str] = {
    PRIMARY_ALONE_ARM: COMPARE_ALONE_ARM,
    PRIMARY_PLUS_FT_ARM: COMPARE_PLUS_FT_ARM,
    PRIMARY_PLUS_BASE_ARM: COMPARE_PLUS_BASE_ARM,
}

_SHORT_ARM_PREFIX_MAP: dict[str, tuple[str, str]] = {
    PRIMARY_ALONE_ARM: ("arm_a", "arm_d"),
    PRIMARY_PLUS_FT_ARM: ("arm_b", "arm_e"),
    PRIMARY_PLUS_BASE_ARM: ("arm_c", "arm_f"),
}

__all__ = [
    "COMPARE_ALONE_ARM",
    "COMPARE_COHORT_ARMS",
    "COMPARE_PLUS_BASE_ARM",
    "COMPARE_PLUS_FT_ARM",
    "FACTORIAL_6_ARMS",
    "PRIMARY_ALONE_ARM",
    "PRIMARY_COHORT_ARMS",
    "PRIMARY_PLUS_BASE_ARM",
    "PRIMARY_PLUS_FT_ARM",
    "PRIMARY_TO_COMPARE_ARM_MAP",
    "SCHEMA_VERSION",
    "combine_two_frontier_annotated_files",
    "combine_two_frontier_trace_files",
    "compute_factorial_2x3_summary",
    "format_factorial_2x3_markdown",
    "remap_trace_records_to_compare_cohort",
]


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _arm_is_present(arm_metrics: Any) -> bool:
    if not isinstance(arm_metrics, Mapping):
        return False
    num_runs = arm_metrics.get("num_runs")
    if _is_number(num_runs) and float(num_runs) > 0.0:
        return True
    within_ev = arm_metrics.get("within_budget_events")
    return _is_number(within_ev) and float(within_ev) > 0.0


def _get_float(metrics: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        val = metrics.get(key)
        if _is_number(val):
            return float(val)
    return None


def _get_nested_float(metrics: Mapping[str, Any], section: str, key: str) -> float | None:
    sub = metrics.get(section)
    if isinstance(sub, Mapping):
        val = sub.get(key)
        if _is_number(val):
            return float(val)
    return None


def _get_mean_all_in_usd(metrics: Mapping[str, Any]) -> float | None:
    direct = _get_float(metrics, "mean_all_in_usd")
    if direct is not None:
        return direct
    total_usd = _get_float(metrics, "all_in_usd_total")
    num_runs = _get_float(metrics, "num_runs")
    if total_usd is not None and num_runs is not None and num_runs > 0.0:
        return total_usd / num_runs
    return _get_nested_float(metrics, "dollar_cost", "all_in_usd")


def _get_effective_geomean(metrics: Mapping[str, Any]) -> float | None:
    return _get_float(metrics, "effective_geomean_speedup_all", "effective_geomean_all_with_baseline_fallback")


def _get_passing_geomean(metrics: Mapping[str, Any]) -> float | None:
    return _get_float(metrics, "geomean_speedup_passing", "geomean_speedup")


def _get_pass_rate(metrics: Mapping[str, Any]) -> float | None:
    direct = _get_float(metrics, "pass_rate")
    if direct is not None:
        return direct
    return _get_nested_float(metrics, "outcome_quality", "parity_pass_rate")


def _get_wc_clean_rate(metrics: Mapping[str, Any]) -> float | None:
    direct = _get_float(metrics, "wc_clean_rate")
    if direct is not None:
        return direct
    return _get_nested_float(metrics, "whitecircle_cleanliness", "wc_clean_rate")


def _get_frontier_tokens_total(metrics: Mapping[str, Any]) -> float | None:
    direct = _get_float(metrics, "frontier_tokens_total")
    if direct is not None:
        return direct
    return _get_nested_float(metrics, "token_efficiency", "frontier_total")


def _diff(lhs: float | None, rhs: float | None, ndigits: int) -> float | None:
    if lhs is None or rhs is None:
        return None
    return round(lhs - rhs, ndigits)


def _mean_values(vals: Sequence[float | None], ndigits: int) -> float | None:
    if any(v is None for v in vals) or not vals:
        return None
    numeric = [float(v) for v in vals if v is not None]
    return round(sum(numeric) / len(numeric), ndigits)


def _normalize_cell_metrics(raw: Mapping[str, Any]) -> dict[str, Any]:
    cell = copy.deepcopy(dict(raw))
    mean_usd = _get_mean_all_in_usd(cell)
    if mean_usd is not None and "mean_all_in_usd" not in cell:
        cell["mean_all_in_usd"] = round(mean_usd, 6)
    eff_geo = _get_effective_geomean(cell)
    if eff_geo is not None and "effective_geomean_speedup_all" not in cell:
        cell["effective_geomean_speedup_all"] = round(eff_geo, 5)
    pass_geo = _get_passing_geomean(cell)
    if pass_geo is not None and "geomean_speedup_passing" not in cell:
        cell["geomean_speedup_passing"] = round(pass_geo, 5)
    return cell


def _compute_rl_lift(plus_ft: Mapping[str, Any], plus_base: Mapping[str, Any]) -> dict[str, float | None]:
    return {
        "effective_geomean_speedup_all": _diff(_get_effective_geomean(plus_ft), _get_effective_geomean(plus_base), 5),
        "geomean_speedup_passing": _diff(_get_passing_geomean(plus_ft), _get_passing_geomean(plus_base), 5),
        "effective_geomean_speedup_vs_halo_default_all": _diff(
            _get_float(plus_ft, "effective_geomean_speedup_vs_halo_default_all"),
            _get_float(plus_base, "effective_geomean_speedup_vs_halo_default_all"),
            5,
        ),
        "geomean_speedup_vs_halo_default_passing": _diff(
            _get_float(plus_ft, "geomean_speedup_vs_halo_default_passing"),
            _get_float(plus_base, "geomean_speedup_vs_halo_default_passing"),
            5,
        ),
        "beat_halo_default_rate": _diff(
            _get_float(plus_ft, "beat_halo_default_rate"),
            _get_float(plus_base, "beat_halo_default_rate"),
            4,
        ),
        "geomean_refinement_gain_vs_r0": _diff(
            _get_float(plus_ft, "geomean_refinement_gain_vs_r0"),
            _get_float(plus_base, "geomean_refinement_gain_vs_r0"),
            5,
        ),
        "effective_geomean_speedup_vs_halo_best_all": _diff(
            _get_float(plus_ft, "effective_geomean_speedup_vs_halo_best_all"),
            _get_float(plus_base, "effective_geomean_speedup_vs_halo_best_all"),
            5,
        ),
        "pass_rate": _diff(_get_pass_rate(plus_ft), _get_pass_rate(plus_base), 4),
        "fast_at_1_0": _diff(_get_float(plus_ft, "fast_at_1_0"), _get_float(plus_base, "fast_at_1_0"), 4),
        "fast_at_1_2": _diff(_get_float(plus_ft, "fast_at_1_2"), _get_float(plus_base, "fast_at_1_2"), 4),
        "mean_all_in_usd": _diff(_get_mean_all_in_usd(plus_ft), _get_mean_all_in_usd(plus_base), 6),
        "wc_clean_rate": _diff(_get_wc_clean_rate(plus_ft), _get_wc_clean_rate(plus_base), 4),
    }


def _compute_tandem_vs_alone(tandem: Mapping[str, Any], alone: Mapping[str, Any]) -> dict[str, float | None]:
    alone_tok = _get_frontier_tokens_total(alone)
    tandem_tok = _get_frontier_tokens_total(tandem)
    alone_runs = _get_float(alone, "num_runs")
    tandem_runs = _get_float(tandem, "num_runs")
    if alone_tok is not None and tandem_tok is not None and alone_tok > 0.0:
        if alone_runs is not None and tandem_runs is not None and alone_runs > 0.0 and tandem_runs > 0.0:
            alone_tok_eff = alone_tok / alone_runs
            tandem_tok_eff = tandem_tok / tandem_runs
        else:
            alone_tok_eff = alone_tok
            tandem_tok_eff = tandem_tok
        tok_saved_pct: float | None = round(100.0 * (alone_tok_eff - tandem_tok_eff) / alone_tok_eff, 2)
    else:
        raw_saved = _get_float(tandem, "frontier_tokens_saved_pct")
        tok_saved_pct = round(raw_saved, 2) if raw_saved is not None else None

    alone_usd = _get_mean_all_in_usd(alone)
    tandem_usd = _get_mean_all_in_usd(tandem)
    if alone_usd is not None and tandem_usd is not None and alone_usd > 0.0 and tandem_usd > 0.0:
        cost_mult: float | None = round(alone_usd / tandem_usd, 4)
    else:
        raw_mult = _get_float(tandem, "cost_reduction_multiplier")
        cost_mult = round(raw_mult, 4) if raw_mult is not None else None

    return {
        "effective_geomean_speedup_all": _diff(_get_effective_geomean(tandem), _get_effective_geomean(alone), 5),
        "geomean_speedup_passing": _diff(_get_passing_geomean(tandem), _get_passing_geomean(alone), 5),
        "effective_geomean_speedup_vs_halo_default_all": _diff(
            _get_float(tandem, "effective_geomean_speedup_vs_halo_default_all"),
            _get_float(alone, "effective_geomean_speedup_vs_halo_default_all"),
            5,
        ),
        "geomean_speedup_vs_halo_default_passing": _diff(
            _get_float(tandem, "geomean_speedup_vs_halo_default_passing"),
            _get_float(alone, "geomean_speedup_vs_halo_default_passing"),
            5,
        ),
        "beat_halo_default_rate": _diff(
            _get_float(tandem, "beat_halo_default_rate"),
            _get_float(alone, "beat_halo_default_rate"),
            4,
        ),
        "geomean_refinement_gain_vs_r0": _diff(
            _get_float(tandem, "geomean_refinement_gain_vs_r0"),
            _get_float(alone, "geomean_refinement_gain_vs_r0"),
            5,
        ),
        "effective_geomean_speedup_vs_halo_best_all": _diff(
            _get_float(tandem, "effective_geomean_speedup_vs_halo_best_all"),
            _get_float(alone, "effective_geomean_speedup_vs_halo_best_all"),
            5,
        ),
        "pass_rate": _diff(_get_pass_rate(tandem), _get_pass_rate(alone), 4),
        "fast_at_1_0": _diff(_get_float(tandem, "fast_at_1_0"), _get_float(alone, "fast_at_1_0"), 4),
        "frontier_tokens_saved_pct": tok_saved_pct,
        "cost_reduction_multiplier": cost_mult,
        "mean_all_in_usd": _diff(tandem_usd, alone_usd, 6),
    }


def _build_cohort_summary(
    arms_map: Mapping[str, Any],
    *,
    frontier_label: str,
    alone_arm: str,
    plus_base_arm: str,
    plus_ft_arm: str,
) -> dict[str, Any]:
    raw_alone = arms_map.get(alone_arm)
    raw_base = arms_map.get(plus_base_arm)
    raw_ft = arms_map.get(plus_ft_arm)

    alone_cell = _normalize_cell_metrics(raw_alone) if _arm_is_present(raw_alone) else None
    base_cell = _normalize_cell_metrics(raw_base) if _arm_is_present(raw_base) else None
    ft_cell = _normalize_cell_metrics(raw_ft) if _arm_is_present(raw_ft) else None

    present_arms: list[str] = []
    if alone_cell is not None:
        present_arms.append(alone_arm)
    if ft_cell is not None:
        present_arms.append(plus_ft_arm)
    if base_cell is not None:
        present_arms.append(plus_base_arm)

    rl_lift = _compute_rl_lift(ft_cell, base_cell) if (ft_cell is not None and base_cell is not None) else None
    tandem_ft = (
        _compute_tandem_vs_alone(ft_cell, alone_cell) if (ft_cell is not None and alone_cell is not None) else None
    )
    tandem_base = (
        _compute_tandem_vs_alone(base_cell, alone_cell) if (base_cell is not None and alone_cell is not None) else None
    )

    return {
        "frontier_label": frontier_label,
        "present_arms": present_arms,
        "complete_3arm": alone_cell is not None and base_cell is not None and ft_cell is not None,
        "cells": {
            "alone": alone_cell,
            "plus_base": base_cell,
            "plus_ft": ft_cell,
        },
        "rl_lift_ft_vs_base": rl_lift,
        "tandem_ft_vs_alone": tandem_ft,
        "tandem_base_vs_alone": tandem_base,
    }


def _compute_group_factorial(
    group: Mapping[str, Any] | None,
    *,
    primary_frontier_label: str,
    compare_frontier_label: str,
) -> dict[str, Any]:
    grp = group if isinstance(group, Mapping) else {}
    raw_arms = grp.get("arms")
    arms_map: Mapping[str, Any] = raw_arms if isinstance(raw_arms, Mapping) else {}

    primary = _build_cohort_summary(
        arms_map,
        frontier_label=primary_frontier_label,
        alone_arm=PRIMARY_ALONE_ARM,
        plus_base_arm=PRIMARY_PLUS_BASE_ARM,
        plus_ft_arm=PRIMARY_PLUS_FT_ARM,
    )
    compare = _build_cohort_summary(
        arms_map,
        frontier_label=compare_frontier_label,
        alone_arm=COMPARE_ALONE_ARM,
        plus_base_arm=COMPARE_PLUS_BASE_ARM,
        plus_ft_arm=COMPARE_PLUS_FT_ARM,
    )

    p_rl = primary["rl_lift_ft_vs_base"]
    c_rl = compare["rl_lift_ft_vs_base"]
    backbone_rl_lift: dict[str, float | None] | None = None
    frontier_x_rl: dict[str, float | None] | None = None
    if isinstance(p_rl, Mapping) and isinstance(c_rl, Mapping):
        backbone_rl_lift = {
            "effective_geomean_speedup_all": _mean_values(
                [p_rl.get("effective_geomean_speedup_all"), c_rl.get("effective_geomean_speedup_all")], 5
            ),
            "geomean_speedup_passing": _mean_values(
                [p_rl.get("geomean_speedup_passing"), c_rl.get("geomean_speedup_passing")], 5
            ),
            "effective_geomean_speedup_vs_halo_default_all": _mean_values(
                [
                    p_rl.get("effective_geomean_speedup_vs_halo_default_all"),
                    c_rl.get("effective_geomean_speedup_vs_halo_default_all"),
                ],
                5,
            ),
            "geomean_speedup_vs_halo_default_passing": _mean_values(
                [
                    p_rl.get("geomean_speedup_vs_halo_default_passing"),
                    c_rl.get("geomean_speedup_vs_halo_default_passing"),
                ],
                5,
            ),
            "beat_halo_default_rate": _mean_values(
                [p_rl.get("beat_halo_default_rate"), c_rl.get("beat_halo_default_rate")], 4
            ),
            "geomean_refinement_gain_vs_r0": _mean_values(
                [p_rl.get("geomean_refinement_gain_vs_r0"), c_rl.get("geomean_refinement_gain_vs_r0")], 5
            ),
            "effective_geomean_speedup_vs_halo_best_all": _mean_values(
                [
                    p_rl.get("effective_geomean_speedup_vs_halo_best_all"),
                    c_rl.get("effective_geomean_speedup_vs_halo_best_all"),
                ],
                5,
            ),
            "pass_rate": _mean_values([p_rl.get("pass_rate"), c_rl.get("pass_rate")], 4),
            "fast_at_1_0": _mean_values([p_rl.get("fast_at_1_0"), c_rl.get("fast_at_1_0")], 4),
            "fast_at_1_2": _mean_values([p_rl.get("fast_at_1_2"), c_rl.get("fast_at_1_2")], 4),
        }
        frontier_x_rl = {
            "effective_geomean_speedup_all": _diff(
                p_rl.get("effective_geomean_speedup_all"), c_rl.get("effective_geomean_speedup_all"), 5
            ),
            "geomean_speedup_passing": _diff(
                p_rl.get("geomean_speedup_passing"), c_rl.get("geomean_speedup_passing"), 5
            ),
            "effective_geomean_speedup_vs_halo_default_all": _diff(
                p_rl.get("effective_geomean_speedup_vs_halo_default_all"),
                c_rl.get("effective_geomean_speedup_vs_halo_default_all"),
                5,
            ),
            "geomean_speedup_vs_halo_default_passing": _diff(
                p_rl.get("geomean_speedup_vs_halo_default_passing"),
                c_rl.get("geomean_speedup_vs_halo_default_passing"),
                5,
            ),
            "beat_halo_default_rate": _diff(p_rl.get("beat_halo_default_rate"), c_rl.get("beat_halo_default_rate"), 4),
            "geomean_refinement_gain_vs_r0": _diff(
                p_rl.get("geomean_refinement_gain_vs_r0"), c_rl.get("geomean_refinement_gain_vs_r0"), 5
            ),
            "effective_geomean_speedup_vs_halo_best_all": _diff(
                p_rl.get("effective_geomean_speedup_vs_halo_best_all"),
                c_rl.get("effective_geomean_speedup_vs_halo_best_all"),
                5,
            ),
            "pass_rate": _diff(p_rl.get("pass_rate"), c_rl.get("pass_rate"), 4),
            "fast_at_1_0": _diff(p_rl.get("fast_at_1_0"), c_rl.get("fast_at_1_0"), 4),
        }

    p_tandem = primary["tandem_ft_vs_alone"]
    c_tandem = compare["tandem_ft_vs_alone"]
    backbone_tandem: dict[str, float | None] | None = None
    if isinstance(p_tandem, Mapping) and isinstance(c_tandem, Mapping):
        backbone_tandem = {
            "effective_geomean_speedup_all": _mean_values(
                [p_tandem.get("effective_geomean_speedup_all"), c_tandem.get("effective_geomean_speedup_all")], 5
            ),
            "effective_geomean_speedup_vs_halo_default_all": _mean_values(
                [
                    p_tandem.get("effective_geomean_speedup_vs_halo_default_all"),
                    c_tandem.get("effective_geomean_speedup_vs_halo_default_all"),
                ],
                5,
            ),
            "geomean_speedup_vs_halo_default_passing": _mean_values(
                [
                    p_tandem.get("geomean_speedup_vs_halo_default_passing"),
                    c_tandem.get("geomean_speedup_vs_halo_default_passing"),
                ],
                5,
            ),
            "beat_halo_default_rate": _mean_values(
                [p_tandem.get("beat_halo_default_rate"), c_tandem.get("beat_halo_default_rate")], 4
            ),
            "geomean_refinement_gain_vs_r0": _mean_values(
                [p_tandem.get("geomean_refinement_gain_vs_r0"), c_tandem.get("geomean_refinement_gain_vs_r0")], 5
            ),
            "effective_geomean_speedup_vs_halo_best_all": _mean_values(
                [
                    p_tandem.get("effective_geomean_speedup_vs_halo_best_all"),
                    c_tandem.get("effective_geomean_speedup_vs_halo_best_all"),
                ],
                5,
            ),
            "frontier_tokens_saved_pct": _mean_values(
                [p_tandem.get("frontier_tokens_saved_pct"), c_tandem.get("frontier_tokens_saved_pct")], 2
            ),
            "cost_reduction_multiplier": _mean_values(
                [p_tandem.get("cost_reduction_multiplier"), c_tandem.get("cost_reduction_multiplier")], 4
            ),
            "pass_rate": _mean_values([p_tandem.get("pass_rate"), c_tandem.get("pass_rate")], 4),
        }

    frontier_main_effect: dict[str, float | None] | None = None
    if primary["complete_3arm"] and compare["complete_3arm"]:
        p_cells = primary["cells"]
        c_cells = compare["cells"]
        cell_keys = ("alone", "plus_base", "plus_ft")
        frontier_main_effect = {
            "effective_geomean_speedup_all": _mean_values(
                [_diff(_get_effective_geomean(p_cells[k]), _get_effective_geomean(c_cells[k]), 8) for k in cell_keys],
                5,
            ),
            "effective_geomean_speedup_vs_halo_default_all": _mean_values(
                [
                    _diff(
                        _get_float(p_cells[k], "effective_geomean_speedup_vs_halo_default_all"),
                        _get_float(c_cells[k], "effective_geomean_speedup_vs_halo_default_all"),
                        8,
                    )
                    for k in cell_keys
                ],
                5,
            ),
            "geomean_speedup_vs_halo_default_passing": _mean_values(
                [
                    _diff(
                        _get_float(p_cells[k], "geomean_speedup_vs_halo_default_passing"),
                        _get_float(c_cells[k], "geomean_speedup_vs_halo_default_passing"),
                        8,
                    )
                    for k in cell_keys
                ],
                5,
            ),
            "beat_halo_default_rate": _mean_values(
                [
                    _diff(
                        _get_float(p_cells[k], "beat_halo_default_rate"),
                        _get_float(c_cells[k], "beat_halo_default_rate"),
                        8,
                    )
                    for k in cell_keys
                ],
                4,
            ),
            "geomean_refinement_gain_vs_r0": _mean_values(
                [
                    _diff(
                        _get_float(p_cells[k], "geomean_refinement_gain_vs_r0"),
                        _get_float(c_cells[k], "geomean_refinement_gain_vs_r0"),
                        8,
                    )
                    for k in cell_keys
                ],
                5,
            ),
            "effective_geomean_speedup_vs_halo_best_all": _mean_values(
                [
                    _diff(
                        _get_float(p_cells[k], "effective_geomean_speedup_vs_halo_best_all"),
                        _get_float(c_cells[k], "effective_geomean_speedup_vs_halo_best_all"),
                        8,
                    )
                    for k in cell_keys
                ],
                5,
            ),
            "pass_rate": _mean_values(
                [_diff(_get_pass_rate(p_cells[k]), _get_pass_rate(c_cells[k]), 8) for k in cell_keys],
                4,
            ),
            "mean_all_in_usd": _mean_values(
                [_diff(_get_mean_all_in_usd(p_cells[k]), _get_mean_all_in_usd(c_cells[k]), 8) for k in cell_keys],
                6,
            ),
        }

    out: dict[str, Any] = {
        "cohorts": {
            "primary": primary,
            "compare": compare,
        },
        "main_effects_and_interaction": {
            "backbone_averaged_rl_lift": backbone_rl_lift,
            "backbone_averaged_tandem_ft_vs_alone": backbone_tandem,
            "frontier_main_effect_primary_minus_compare": frontier_main_effect,
            "frontier_x_rl_interaction": frontier_x_rl,
        },
    }
    if "num_targets" in grp:
        out["num_targets"] = int(grp["num_targets"])
    if "num_seed_runs" in grp:
        out["num_seed_runs"] = int(grp["num_seed_runs"])
    if isinstance(grp.get("target_ids"), Sequence) and not isinstance(grp.get("target_ids"), (str, bytes)):
        out["target_ids"] = list(grp["target_ids"])
    return out


def _present_arms_in_group(group_factorial: Mapping[str, Any]) -> set[str]:
    cohorts = group_factorial.get("cohorts")
    if not isinstance(cohorts, Mapping):
        return set()
    found: set[str] = set()
    for cohort_key in ("primary", "compare"):
        cohort = cohorts.get(cohort_key)
        if isinstance(cohort, Mapping):
            for arm in cohort.get("present_arms", ()):
                found.add(str(arm))
    return found


def compute_factorial_2x3_summary(
    multiseed_summary: Mapping[str, Any],
    *,
    primary_frontier_label: str = "primary_frontier",
    compare_frontier_label: str = "compare_frontier",
) -> dict[str, Any]:
    """Compute a 2x3 factorial summary across Primary (A/B/C) and Compare (D/E/F) Frontier cohorts."""
    root: Mapping[str, Any] = (
        multiseed_summary["multiseed_summary"]
        if (
            isinstance(multiseed_summary.get("multiseed_summary"), Mapping)
            and "overall_core" not in multiseed_summary
            and "overall_all" not in multiseed_summary
        )
        else multiseed_summary
    )

    overall_core = _compute_group_factorial(
        root.get("overall_core") if isinstance(root.get("overall_core"), Mapping) else None,
        primary_frontier_label=primary_frontier_label,
        compare_frontier_label=compare_frontier_label,
    )
    overall_all = _compute_group_factorial(
        root.get("overall_all") if isinstance(root.get("overall_all"), Mapping) else None,
        primary_frontier_label=primary_frontier_label,
        compare_frontier_label=compare_frontier_label,
    )

    raw_tc = root.get("stratified_by_transfer_class")
    if not isinstance(raw_tc, Mapping):
        raw_tc = root.get("by_transfer_class")
    by_transfer_class: dict[str, dict[str, Any]] = {}
    if isinstance(raw_tc, Mapping):
        for tc_name, tc_group in raw_tc.items():
            by_transfer_class[str(tc_name)] = _compute_group_factorial(
                tc_group if isinstance(tc_group, Mapping) else None,
                primary_frontier_label=primary_frontier_label,
                compare_frontier_label=compare_frontier_label,
            )

    raw_bkt = root.get("stratified_by_bucket")
    if not isinstance(raw_bkt, Mapping):
        raw_bkt = root.get("by_bucket")
    by_bucket: dict[str, dict[str, Any]] = {}
    if isinstance(raw_bkt, Mapping):
        for bkt_name, bkt_group in raw_bkt.items():
            by_bucket[str(bkt_name)] = _compute_group_factorial(
                bkt_group if isinstance(bkt_group, Mapping) else None,
                primary_frontier_label=primary_frontier_label,
                compare_frontier_label=compare_frontier_label,
            )

    core_present = _present_arms_in_group(overall_core)
    all_present = _present_arms_in_group(overall_all)
    union_present = core_present | all_present

    present_arms = [arm for arm in FACTORIAL_6_ARMS if arm in union_present]
    missing_ablation_arms = [arm for arm in FACTORIAL_6_ARMS if arm not in union_present]
    complete_2x3_ablation = all(arm in core_present for arm in FACTORIAL_6_ARMS) or all(
        arm in all_present for arm in FACTORIAL_6_ARMS
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "primary_frontier_label": primary_frontier_label,
        "compare_frontier_label": compare_frontier_label,
        "present_arms": present_arms,
        "missing_ablation_arms": missing_ablation_arms,
        "complete_2x3_ablation": complete_2x3_ablation,
        "overall_core": overall_core,
        "overall_all": overall_all,
        "by_transfer_class": by_transfer_class,
        "by_bucket": by_bucket,
    }


def _remap_candidate_id(candidate_id: str, old_arm: str, new_arm: str) -> str:
    if old_arm == new_arm or not candidate_id:
        return candidate_id
    if old_arm in candidate_id:
        return candidate_id.replace(old_arm, new_arm)
    short_pair = _SHORT_ARM_PREFIX_MAP.get(old_arm)
    if short_pair is not None:
        old_short, new_short = short_pair
        if candidate_id == old_short:
            return new_short
        if candidate_id.startswith(f"{old_short}_"):
            return f"{new_short}_{candidate_id[len(old_short) + 1 :]}"
        if f"_{old_short}_" in candidate_id:
            return candidate_id.replace(f"_{old_short}_", f"_{new_short}_")
        if candidate_id.endswith(f"_{old_short}"):
            return f"{candidate_id[: -len(old_short)]}{new_short}"
    return candidate_id


def _remap_event_dict_inplace(ev: dict[str, Any]) -> None:
    old_arm = str(ev.get("arm") or "")
    new_arm = PRIMARY_TO_COMPARE_ARM_MAP.get(old_arm, old_arm)
    if new_arm != old_arm:
        ev["arm"] = new_arm
        if isinstance(ev.get("candidate_id"), str):
            ev["candidate_id"] = _remap_candidate_id(ev["candidate_id"], old_arm, new_arm)
        if isinstance(ev.get("arm_bucket"), str):
            ev["arm_bucket"] = _remap_candidate_id(ev["arm_bucket"], old_arm, new_arm)
        raw_meta = ev.get("raw_metadata")
        if isinstance(raw_meta, dict):
            if isinstance(raw_meta.get("candidate_id"), str):
                raw_meta["candidate_id"] = _remap_candidate_id(raw_meta["candidate_id"], old_arm, new_arm)
            if isinstance(raw_meta.get("arm_bucket"), str):
                raw_meta["arm_bucket"] = _remap_candidate_id(raw_meta["arm_bucket"], old_arm, new_arm)


def remap_trace_records_to_compare_cohort(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Deep-copy trace records and map Primary arms (A/B/C) to Compare cohort arms (D/E/F)."""
    remapped: list[dict[str, Any]] = []
    for raw in records:
        rec = copy.deepcopy(dict(raw))
        rec_type = rec.get("record_type")
        if rec_type == "event" and isinstance(rec.get("event"), dict):
            _remap_event_dict_inplace(rec["event"])
        elif rec_type == "arm_done":
            old_arm = str(rec.get("arm") or "")
            new_arm = PRIMARY_TO_COMPARE_ARM_MAP.get(old_arm, old_arm)
            if new_arm != old_arm:
                rec["arm"] = new_arm
        elif rec_type == "r0_cache":
            old_arm = str(rec.get("arm") or "")
            new_arm = PRIMARY_TO_COMPARE_ARM_MAP.get(old_arm, old_arm)
            if new_arm != old_arm:
                rec["arm"] = new_arm
            if new_arm in COMPARE_COHORT_ARMS:
                rec["cohort"] = "compare"
        elif "arm" in rec:
            _remap_event_dict_inplace(rec)
        remapped.append(rec)
    return remapped


def _load_trace_file(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None, list[str]]:
    """Load JSON or JSONL trace records, returning (records, optional_budget, optional_target_ids)."""
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return [], None, []

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict):
        if isinstance(parsed.get("events"), list):
            records = [
                {"record_type": "event", "event": copy.deepcopy(dict(ev))}
                for ev in parsed["events"]
                if isinstance(ev, Mapping)
            ]
            budget = copy.deepcopy(dict(parsed["budget"])) if isinstance(parsed.get("budget"), Mapping) else None
            tids = (
                [str(t) for t in parsed["target_ids"]]
                if isinstance(parsed.get("target_ids"), Sequence)
                and not isinstance(parsed.get("target_ids"), (str, bytes))
                else []
            )
            return records, budget, tids
        return [copy.deepcopy(parsed)], None, []

    if isinstance(parsed, list):
        return [copy.deepcopy(dict(item)) for item in parsed if isinstance(item, Mapping)], None, []

    jsonl_records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("Ignoring corrupt JSONL line %d in %s", line_no, path)
            continue
        if isinstance(obj, dict):
            jsonl_records.append(obj)
    return jsonl_records, None, []


def _extract_record_arm_and_key(rec: Mapping[str, Any]) -> tuple[str | None, tuple[str, int, str] | None]:
    rec_type = rec.get("record_type")
    if rec_type == "event" and isinstance(rec.get("event"), Mapping):
        ev = rec["event"]
        arm = str(ev.get("arm") or "")
        tid = str(ev.get("target_id") or "")
        seed = int(ev.get("seed", 42))
        return (arm or None), ((tid, seed, arm) if (tid and arm) else None)
    if rec_type == "arm_done":
        arm = str(rec.get("arm") or "")
        tid = str(rec.get("target_id") or "")
        seed = int(rec.get("seed", 42))
        return (arm or None), ((tid, seed, arm) if (tid and arm) else None)
    if rec_type == "r0_cache":
        arm = str(rec.get("arm") or "")
        return (arm or None), None
    if "arm" in rec and "target_id" in rec:
        arm = str(rec.get("arm") or "")
        tid = str(rec.get("target_id") or "")
        seed = int(rec.get("seed", 42))
        return (arm or None), ((tid, seed, arm) if (tid and arm) else None)
    return None, None


def _extract_flat_event(rec: Mapping[str, Any]) -> dict[str, Any] | None:
    rec_type = rec.get("record_type")
    if rec_type == "event" and isinstance(rec.get("event"), Mapping):
        return copy.deepcopy(dict(rec["event"]))
    if rec_type in {"arm_done", "r0_cache"}:
        return None
    if "arm" in rec and "target_id" in rec and "candidate_id" in rec:
        return copy.deepcopy(dict(rec))
    return None


def combine_two_frontier_trace_files(
    primary_trace_path: str | Path,
    compare_trace_path: str | Path,
    *,
    out_trace_path: str | Path | None = None,
    primary_budget: Mapping[str, Any] | None = None,
    compare_budget: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge a Primary 3-arm trace and a Compare 3-arm trace into a 6-arm 2x3 factorial trace payload."""
    p_path = Path(primary_trace_path)
    c_path = Path(compare_trace_path)

    primary_raw, primary_file_budget, primary_tids = _load_trace_file(p_path)
    compare_raw, compare_file_budget, compare_tids = _load_trace_file(c_path)

    # Guard against a single compare file containing both a primary arm and its mapped compare arm on the same (target, seed).
    compare_orig_by_mapped: dict[tuple[str, int, str], set[str]] = {}
    for rec in compare_raw:
        _, orig_key = _extract_record_arm_and_key(rec)
        if orig_key is None:
            continue
        tid, seed, orig_arm = orig_key
        mapped_arm = PRIMARY_TO_COMPARE_ARM_MAP.get(orig_arm, orig_arm)
        seen_origs = compare_orig_by_mapped.setdefault((tid, seed, mapped_arm), set())
        seen_origs.add(orig_arm)
        if len(seen_origs) > 1:
            raise ValueError(
                f"Compare trace file {c_path} contains conflicting arms {sorted(seen_origs)} "
                f"mapping to {(tid, seed, mapped_arm)}"
            )

    compare_remapped = remap_trace_records_to_compare_cohort(compare_raw)

    primary_all_keys = {key for rec in primary_raw if (key := _extract_record_arm_and_key(rec)[1]) is not None}
    compare_all_keys = {key for rec in compare_remapped if (key := _extract_record_arm_and_key(rec)[1]) is not None}
    overlap = primary_all_keys & compare_all_keys
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(
            f"Overlapping (target_id, seed, arm) entries between primary trace {p_path} "
            f"and compare trace {c_path}: {sample}"
        )

    kept_primary: list[dict[str, Any]] = []
    for rec in primary_raw:
        arm, _ = _extract_record_arm_and_key(rec)
        if arm is None or arm in PRIMARY_COHORT_ARMS:
            kept_primary.append(copy.deepcopy(rec))

    merged_records = [*kept_primary, *compare_remapped]

    if out_trace_path is not None:
        out_path = Path(out_trace_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in merged_records:
                if "record_type" not in rec and "arm" in rec and "target_id" in rec and "candidate_id" in rec:
                    fh.write(json.dumps({"record_type": "event", "event": rec}) + "\n")
                else:
                    fh.write(json.dumps(rec) + "\n")

    merged_events: list[dict[str, Any]] = []
    for rec in merged_records:
        ev = _extract_flat_event(rec)
        if ev is not None:
            merged_events.append(ev)

    target_ids = list(dict.fromkeys([*primary_tids, *compare_tids, *(str(ev["target_id"]) for ev in merged_events)]))

    resolved_primary_budget: dict[str, Any] = (
        dict(primary_budget)
        if primary_budget is not None
        else (dict(primary_file_budget) if primary_file_budget is not None else {})
    )
    resolved_compare_budget: dict[str, Any] | None = (
        dict(compare_budget)
        if compare_budget is not None
        else (dict(compare_file_budget) if compare_file_budget is not None else None)
    )

    return {
        "events": merged_events,
        "target_ids": target_ids,
        "budget": resolved_primary_budget,
        "compare_budget": resolved_compare_budget,
        "source_files": {
            "primary": str(p_path),
            "compare": str(c_path),
        },
    }


def _load_annotated_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load annotated trajectory JSONL rows, safely skipping blank or corrupt lines."""
    text = path.read_text(encoding="utf-8")
    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("Ignoring corrupt annotated JSONL line %d in %s", line_no, path)
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return records


def _annotated_collision_key(rec: Mapping[str, Any]) -> tuple[str, int, str, str] | None:
    tid = str(rec.get("target_id") or "")
    arm = str(rec.get("arm") or "")
    if not tid or not arm:
        return None
    seed = int(rec.get("seed", 0) or 0)
    cid = str(rec.get("candidate_id") or "")
    if not cid and isinstance(rec.get("raw_metadata"), Mapping):
        cid = str(rec["raw_metadata"].get("candidate_id") or "")
    return (tid, seed, arm, cid)


def combine_two_frontier_annotated_files(
    primary_annotated_path: str | Path,
    compare_annotated_path: str | Path,
    *,
    out_annotated_path: str | Path | None = None,
) -> dict[str, Any]:
    """Merge Primary and Compare annotated trajectory JSONLs into one 6-arm annotated JSONL."""
    p_path = Path(primary_annotated_path)
    c_path = Path(compare_annotated_path)

    primary_raw = _load_annotated_jsonl(p_path)
    compare_raw = _load_annotated_jsonl(c_path)

    # Guard against a single compare file containing both a primary arm and its mapped compare arm on the same key.
    compare_orig_by_mapped: dict[tuple[str, int, str, str], set[str]] = {}
    for rec in compare_raw:
        orig_key = _annotated_collision_key(rec)
        if orig_key is None:
            continue
        tid, seed, orig_arm, orig_cid = orig_key
        mapped_arm = PRIMARY_TO_COMPARE_ARM_MAP.get(orig_arm, orig_arm)
        mapped_cid = _remap_candidate_id(orig_cid, orig_arm, mapped_arm)
        seen_origs = compare_orig_by_mapped.setdefault((tid, seed, mapped_arm, mapped_cid), set())
        seen_origs.add(orig_arm)
        if len(seen_origs) > 1:
            raise ValueError(
                f"Compare annotated file {c_path} contains conflicting arms {sorted(seen_origs)} "
                f"mapping to {(tid, seed, mapped_arm, mapped_cid)}"
            )

    compare_remapped = remap_trace_records_to_compare_cohort(compare_raw)

    primary_all_keys = {key for rec in primary_raw if (key := _annotated_collision_key(rec)) is not None}
    compare_all_keys = {key for rec in compare_remapped if (key := _annotated_collision_key(rec)) is not None}
    overlap = primary_all_keys & compare_all_keys
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(
            f"Overlapping (target_id, seed, arm, candidate_id) entries between primary annotated file "
            f"{p_path} and compare annotated file {c_path}: {sample}"
        )

    kept_primary: list[dict[str, Any]] = []
    for rec in primary_raw:
        arm = str(rec.get("arm") or "")
        if not arm or arm in PRIMARY_COHORT_ARMS:
            kept_primary.append(copy.deepcopy(rec))

    merged_records = [*kept_primary, *compare_remapped]

    resolved_out: str | None = None
    if out_annotated_path is not None:
        out_path = Path(out_annotated_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in merged_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        resolved_out = str(out_path)

    return {
        "num_primary_records": len(kept_primary),
        "num_compare_records": len(compare_remapped),
        "num_total_records": len(merged_records),
        "out_annotated_path": resolved_out,
        "records": merged_records,
    }


def _fmt_speedup(val: float | None) -> str:
    return f"{val:.3f}x" if val is not None else "—"


def _fmt_delta_speedup(val: float | None) -> str:
    return f"{val:+.3f}x" if val is not None else "—"


def _fmt_rate(val: float | None) -> str:
    return f"{val * 100.0:.1f}%" if val is not None else "—"


def _fmt_delta_pp(val: float | None) -> str:
    return f"{val * 100.0:+.1f}pp" if val is not None else "—"


def _fmt_usd(val: float | None) -> str:
    return f"${val:.4f}" if val is not None else "—"


def _fmt_delta_usd(val: float | None) -> str:
    return f"{val:+.4f} USD" if val is not None else "—"


def _fmt_pct(val: float | None) -> str:
    return f"{val:.1f}%" if val is not None else "—"


def _fmt_mult(val: float | None) -> str:
    return f"{val:.2f}x" if val is not None else "—"


def format_factorial_2x3_markdown(factorial_summary: Mapping[str, Any]) -> str:
    """Render a 2x3 factorial HaloBench summary into a GitHub-Flavored Markdown report."""
    primary_label = str(factorial_summary.get("primary_frontier_label") or "primary_frontier")
    compare_label = str(factorial_summary.get("compare_frontier_label") or "compare_frontier")
    complete = bool(factorial_summary.get("complete_2x3_ablation", False))
    missing_arms = [str(a) for a in factorial_summary.get("missing_ablation_arms", ())]

    overall_core = factorial_summary.get("overall_core")
    overall_all = factorial_summary.get("overall_all")
    if isinstance(overall_core, Mapping) and _present_arms_in_group(overall_core):
        active_group = overall_core
        scope_label = "overall_core"
    elif isinstance(overall_all, Mapping):
        active_group = overall_all
        scope_label = "overall_all"
    else:
        active_group = {}
        scope_label = "overall_core"

    lines: list[str] = [
        "## 2×3 Factorial HaloBench Summary",
        "",
        f"- **Primary Frontier**: `{primary_label}`",
        f"- **Compare Frontier**: `{compare_label}`",
        f"- **Scope**: `{scope_label}`",
        "",
    ]

    if not complete:
        missing_str = ", ".join(f"`{a}`" for a in missing_arms) if missing_arms else "`unknown`"
        lines.extend(
            [
                f"> **WARNING: Incomplete 2×3 Ablation** — missing arm(s): {missing_str}",
                "",
            ]
        )

    cohorts = active_group.get("cohorts") if isinstance(active_group.get("cohorts"), Mapping) else {}
    cohort_specs = (
        ("primary", primary_label),
        ("compare", compare_label),
    )
    arm_slots = (
        ("alone", "Alone"),
        ("plus_base", "+Inkling Base"),
        ("plus_ft", "+KernelForge FT"),
    )

    has_halo_best = False
    for cohort_key, _ in cohort_specs:
        cohort = cohorts.get(cohort_key) if isinstance(cohorts.get(cohort_key), Mapping) else {}
        cells = cohort.get("cells") if isinstance(cohort.get("cells"), Mapping) else {}
        for cell_key, _ in arm_slots:
            cell = cells.get(cell_key)
            if (
                isinstance(cell, Mapping)
                and _get_float(cell, "effective_geomean_speedup_vs_halo_best_all") is not None
            ):
                has_halo_best = True
                break
        if has_halo_best:
            break

    header_cols = [
        "Frontier",
        "Local Arm",
        "Eff-Geo (vs Compiled)",
        "vs Halo Default",
        "Beat Default",
        "R0→Best Gain",
    ]
    if has_halo_best:
        header_cols.extend(["vs Halo Best", "Beat Halo Best"])
    header_cols.extend(
        [
            "Pass-Geo",
            "Pass Rate",
            "Fast@1.0",
            "Mean USD",
            "Frontier Tok Saved %",
            "WC Clean",
        ]
    )
    align_cols = ["---", "---", *(["---:"] * (len(header_cols) - 2))]
    num_metric_cols = len(header_cols) - 2

    lines.extend(
        [
            "### 2×3 Matrix (Frontier × Local Arm)",
            "",
            "| " + " | ".join(header_cols) + " |",
            "| " + " | ".join(align_cols) + " |",
        ]
    )

    for cohort_key, default_label in cohort_specs:
        cohort = cohorts.get(cohort_key) if isinstance(cohorts.get(cohort_key), Mapping) else {}
        f_label = str(cohort.get("frontier_label") or default_label)
        cells = cohort.get("cells") if isinstance(cohort.get("cells"), Mapping) else {}
        tandem_ft = cohort.get("tandem_ft_vs_alone") if isinstance(cohort.get("tandem_ft_vs_alone"), Mapping) else None
        tandem_base = (
            cohort.get("tandem_base_vs_alone") if isinstance(cohort.get("tandem_base_vs_alone"), Mapping) else None
        )

        for cell_key, arm_label in arm_slots:
            cell = cells.get(cell_key)
            if not isinstance(cell, Mapping):
                lines.append("| " + " | ".join([f_label, arm_label, *(["—"] * num_metric_cols)]) + " |")
                continue
            if cell_key == "alone":
                tok_saved: float | None = 0.0
            elif cell_key == "plus_ft":
                tok_saved = (
                    _get_float(tandem_ft, "frontier_tokens_saved_pct")
                    if tandem_ft is not None
                    else _get_float(cell, "frontier_tokens_saved_pct")
                )
            else:
                tok_saved = (
                    _get_float(tandem_base, "frontier_tokens_saved_pct")
                    if tandem_base is not None
                    else _get_float(cell, "frontier_tokens_saved_pct")
                )
            row_vals = [
                f_label,
                arm_label,
                _fmt_speedup(_get_effective_geomean(cell)),
                _fmt_speedup(_get_float(cell, "effective_geomean_speedup_vs_halo_default_all")),
                _fmt_rate(_get_float(cell, "beat_halo_default_rate")),
                _fmt_speedup(_get_float(cell, "geomean_refinement_gain_vs_r0")),
            ]
            if has_halo_best:
                row_vals.extend(
                    [
                        _fmt_speedup(_get_float(cell, "effective_geomean_speedup_vs_halo_best_all")),
                        _fmt_rate(_get_float(cell, "beat_halo_best_rate")),
                    ]
                )
            row_vals.extend(
                [
                    _fmt_speedup(_get_passing_geomean(cell)),
                    _fmt_rate(_get_pass_rate(cell)),
                    _fmt_rate(_get_float(cell, "fast_at_1_0")),
                    _fmt_usd(_get_mean_all_in_usd(cell)),
                    _fmt_pct(tok_saved),
                    _fmt_rate(_get_wc_clean_rate(cell)),
                ]
            )
            lines.append("| " + " | ".join(row_vals) + " |")

    mei = (
        active_group.get("main_effects_and_interaction")
        if isinstance(active_group.get("main_effects_and_interaction"), Mapping)
        else {}
    )
    rl_lift = mei.get("backbone_averaged_rl_lift")
    tandem_sav = mei.get("backbone_averaged_tandem_ft_vs_alone")
    frontier_me = mei.get("frontier_main_effect_primary_minus_compare")
    interaction = mei.get("frontier_x_rl_interaction")

    def _append_extra_deltas(base_line: str, effect_map: Mapping[str, Any]) -> str:
        extras: list[str] = []
        hd_delta = _get_float(effect_map, "effective_geomean_speedup_vs_halo_default_all")
        if hd_delta is not None:
            extras.append(f"vs Halo Default {_fmt_delta_speedup(hd_delta)}")
        rg_delta = _get_float(effect_map, "geomean_refinement_gain_vs_r0")
        if rg_delta is not None:
            extras.append(f"R0→Best Gain {_fmt_delta_speedup(rg_delta)}")
        return f"{base_line}, {', '.join(extras)}" if extras else base_line

    lines.extend(["", "### Main Effects & Interaction", ""])

    if isinstance(rl_lift, Mapping):
        lines.append(
            _append_extra_deltas(
                "- **Backbone-Averaged RL Lift (FT − Base)**: "
                f"Eff-Geo {_fmt_delta_speedup(_get_float(rl_lift, 'effective_geomean_speedup_all'))}, "
                f"Pass-Geo {_fmt_delta_speedup(_get_float(rl_lift, 'geomean_speedup_passing'))}, "
                f"Pass Rate {_fmt_delta_pp(_get_float(rl_lift, 'pass_rate'))}, "
                f"Fast@1.0 {_fmt_delta_pp(_get_float(rl_lift, 'fast_at_1_0'))}, "
                f"Fast@1.2 {_fmt_delta_pp(_get_float(rl_lift, 'fast_at_1_2'))}",
                rl_lift,
            )
        )
    else:
        lines.append(
            "- **Backbone-Averaged RL Lift (FT − Base)**: unavailable (requires both cohorts' FT & Base arms)"
        )

    if isinstance(tandem_sav, Mapping):
        lines.append(
            _append_extra_deltas(
                "- **Backbone-Averaged Tandem Savings (FT vs Alone)**: "
                f"Eff-Geo {_fmt_delta_speedup(_get_float(tandem_sav, 'effective_geomean_speedup_all'))}, "
                f"Frontier Tok Saved {_fmt_pct(_get_float(tandem_sav, 'frontier_tokens_saved_pct'))}, "
                f"Cost Reduction {_fmt_mult(_get_float(tandem_sav, 'cost_reduction_multiplier'))}, "
                f"Pass Rate {_fmt_delta_pp(_get_float(tandem_sav, 'pass_rate'))}",
                tandem_sav,
            )
        )
    else:
        lines.append(
            "- **Backbone-Averaged Tandem Savings (FT vs Alone)**: unavailable (requires both cohorts' Alone & FT arms)"
        )

    if isinstance(frontier_me, Mapping):
        lines.append(
            _append_extra_deltas(
                "- **Frontier Main Effect (Primary − Compare)**: "
                f"Eff-Geo {_fmt_delta_speedup(_get_float(frontier_me, 'effective_geomean_speedup_all'))}, "
                f"Pass Rate {_fmt_delta_pp(_get_float(frontier_me, 'pass_rate'))}, "
                f"Mean USD {_fmt_delta_usd(_get_float(frontier_me, 'mean_all_in_usd'))}",
                frontier_me,
            )
        )
    else:
        lines.append(
            "- **Frontier Main Effect (Primary − Compare)**: unavailable (requires complete 2×3 cells across both cohorts)"
        )

    if isinstance(interaction, Mapping):
        lines.append(
            _append_extra_deltas(
                "- **Frontier × RL Interaction ((B − C) − (E − F))**: "
                f"Eff-Geo {_fmt_delta_speedup(_get_float(interaction, 'effective_geomean_speedup_all'))}, "
                f"Pass-Geo {_fmt_delta_speedup(_get_float(interaction, 'geomean_speedup_passing'))}, "
                f"Pass Rate {_fmt_delta_pp(_get_float(interaction, 'pass_rate'))}, "
                f"Fast@1.0 {_fmt_delta_pp(_get_float(interaction, 'fast_at_1_0'))}",
                interaction,
            )
        )
    else:
        lines.append(
            "- **Frontier × RL Interaction ((B − C) − (E − F))**: unavailable (requires both cohorts' FT & Base arms)"
        )

    return "\n".join(lines) + "\n"
