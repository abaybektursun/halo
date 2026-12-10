"""CPU unit tests for the Zero-Waste, Zero-Downgrade Run Guard modules."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from halo.environments.tasks.kernelforge.baseline_registry import (
    BaselineImmutabilityError,
    BaselineIntegrityError,
    compute_decode_flags_fingerprint,
    compute_file_sha256,
    compute_invariants_sha256,
    lookup_baseline,
    register_baseline,
    verify_registry_integrity,
)
from halo.environments.tasks.kernelforge.funnel_gate import (
    STAGE_FINAL_PROMOTION,
    STAGE_TIER2_GATE4,
    STAGE_TIER3_N360_EVAL,
    STAGE_WHITECIRCLE_AUDIT,
    ChampionBaseline,
    WhiteCircleAuditResult,
    evaluate_final_champion_promotion,
    evaluate_tier1_kill_switch,
    evaluate_tier2_gate4,
    evaluate_tier3_promotion_trigger,
)
from scripts.environments.evaluation.preflight_run_guard import (
    PreflightConfig,
    check_artifact_paths,
    check_cloud_and_budget_safety,
    check_contamination_certificate,
    check_scientific_flags,
    check_script_static,
    run_preflight_guard,
)
from scripts.environments.evaluation.preflight_run_guard import (
    main as preflight_main,
)
from tests.common.repo import REPO_ROOT


def _base_invariants(tmp_path: Path) -> dict[str, str]:
    suite_file = tmp_path / "suite_v1.jsonl"
    suite_file.write_text('{"id": 1, "op": "rmsnorm"}\n', encoding="utf-8")
    decode_sha = compute_decode_flags_fingerprint(
        {
            "allow_tf32": False,
            "max_tokens": 4096,
            "seeds": [0, 1, 2],
            "temperature": 0.0,
        }
    )
    return {
        "model_fingerprint": "inkling2-champion-sha256-aaaa1111",
        "suite_sha256": compute_file_sha256(suite_file),
        "gpu_sku": "NVIDIA_RTX_PRO_6000_BLACKWELL_96GB",
        "guards_version": "standalone_guards_v3.2",
        "decode_flags_sha256": decode_sha,
    }


# ---------------------------------------------------------------------------
# 1. baseline_registry.py — 5-key immutable hash-pinned cache tests
# ---------------------------------------------------------------------------


def test_compute_file_sha256_and_errors(tmp_path: Path):
    f = tmp_path / "sample.bin"
    f.write_bytes(b"kernelforge-canonical-suite")
    digest = compute_file_sha256(f)
    assert len(digest) == 64
    assert digest == compute_file_sha256(f)

    with pytest.raises(FileNotFoundError):
        compute_file_sha256(tmp_path / "missing.bin")
    with pytest.raises(IsADirectoryError):
        compute_file_sha256(tmp_path)


def test_decode_flags_fingerprint_determinism_and_sensitivity():
    flags_a = {"allow_tf32": False, "max_tokens": 4096, "seeds": [0, 1, 2], "temperature": 0.0}
    flags_reordered = {"temperature": 0.0, "seeds": [0, 1, 2], "max_tokens": 4096, "allow_tf32": False}
    assert compute_decode_flags_fingerprint(flags_a) == compute_decode_flags_fingerprint(flags_reordered)

    # Every scientific delta must produce a distinct fingerprint.
    tf32_enabled = {**flags_a, "allow_tf32": True}
    more_tokens = {**flags_a, "max_tokens": 8192}
    fewer_seeds = {**flags_a, "seeds": [0, 1]}
    bool_vs_int = {**flags_a, "allow_tf32": 0}
    int_vs_float = {**flags_a, "max_tokens": 4096.0}

    base_fp = compute_decode_flags_fingerprint(flags_a)
    for variant in (tf32_enabled, more_tokens, fewer_seeds, bool_vs_int, int_vs_float):
        assert compute_decode_flags_fingerprint(variant) != base_fp


def test_baseline_registry_exact_hit_and_all_five_invariant_misses(tmp_path: Path):
    reg_dir = tmp_path / "baseline_registry"
    inv = _base_invariants(tmp_path)
    payload = {"pass_rate": 0.8722, "geo_speedup": 2.41, "n": 360, "seeds": [0, 1, 2]}

    # Empty registry -> miss.
    assert lookup_baseline(reg_dir, **inv) is None

    rec = register_baseline(reg_dir, **inv, baseline_payload=payload, metadata={"source": "canonical_run"})
    assert rec.key_sha256 == compute_invariants_sha256(**inv)
    assert rec.payload == payload

    # Exact 5-key lookup -> verified cache hit.
    hit = lookup_baseline(reg_dir, **inv)
    assert hit is not None
    assert hit.key_sha256 == rec.key_sha256
    assert hit.payload_sha256 == rec.payload_sha256
    assert hit.payload == payload

    # Changing ANY single one of the 5 scientific invariants MUST force a cache miss.
    deltas = [
        ("model_fingerprint", "inkling2-candidate-sha256-bbbb2222"),
        ("suite_sha256", "0" * 64),
        ("gpu_sku", "NVIDIA_H100_80GB_SXM5"),
        ("guards_version", "standalone_guards_v3.3"),
        (
            "decode_flags_sha256",
            compute_decode_flags_fingerprint(
                {"allow_tf32": True, "max_tokens": 4096, "seeds": [0, 1, 2], "temperature": 0.0}
            ),
        ),
    ]
    for field_name, mutated_value in deltas:
        mutated = {**inv, field_name: mutated_value}
        assert lookup_baseline(reg_dir, **mutated) is None, f"Expected miss when {field_name} differs"


def test_baseline_registry_immutability_and_tamper_detection(tmp_path: Path):
    reg_dir = tmp_path / "baseline_registry"
    inv = _base_invariants(tmp_path)
    payload = {"pass_rate": 0.8722, "n": 360}

    rec1 = register_baseline(reg_dir, **inv, baseline_payload=payload)
    # Idempotent re-registration with identical content succeeds.
    rec2 = register_baseline(reg_dir, **inv, baseline_payload=payload)
    assert rec2.payload_sha256 == rec1.payload_sha256

    # Attempting to overwrite the same 5-key with different payload raises BaselineImmutabilityError.
    with pytest.raises(BaselineImmutabilityError):
        register_baseline(reg_dir, **inv, baseline_payload={"pass_rate": 0.9999, "n": 360})

    # Clean integrity report passes.
    ok_report = verify_registry_integrity(reg_dir)
    assert ok_report.ok is True
    assert ok_report.total_entries == 1
    assert ok_report.verified_entries == 1
    assert ok_report.errors == ()

    # Tampering with persisted payload bytes fails both lookup and verify_registry_integrity.
    Path(rec1.payload_path).write_text('{"pass_rate": 0.9999, "n": 360}', encoding="utf-8")
    with pytest.raises(BaselineIntegrityError):
        lookup_baseline(reg_dir, **inv)

    bad_report = verify_registry_integrity(reg_dir)
    assert bad_report.ok is False
    assert bad_report.verified_entries == 0
    assert any("payload SHA-256 mismatch" in err for err in bad_report.errors)


# ---------------------------------------------------------------------------
# 2. funnel_gate.py — Tier-1 / Tier-2 / Tier-3 / Final Promotion tests
# ---------------------------------------------------------------------------


def test_tier1_kill_switch_early_kill_and_breakthrough():
    champion = ChampionBaseline(
        strat20_pass=19, strat20_total=20, eval_math_pass=14, eval_math_total=20, fb_router_pass=0, fb_router_total=4
    )

    # Weak candidate: strat20 < 18/20 AND fb_routers == 0 -> hard-killed before Gate #4 & n=360.
    killed = evaluate_tier1_kill_switch(17, 20, 14, 20, 0, 4, champion)
    assert killed.proceed is False
    assert STAGE_TIER2_GATE4 in killed.skipped_stages
    assert STAGE_TIER3_N360_EVAL in killed.skipped_stages

    # Truncated sub-20 probe -> rejected (zero downgrade).
    truncated = evaluate_tier1_kill_switch(15, 15, 10, 10, 0, 4, champion)
    assert truncated.proceed is False
    assert STAGE_TIER2_GATE4 in truncated.skipped_stages

    # Strong candidate: strat20 >= 18/20 -> proceeds to Tier-2 Gate #4.
    strong = evaluate_tier1_kill_switch(18, 20, 15, 20, 0, 4, champion)
    assert strong.proceed is True
    assert strong.skipped_stages == ()

    # Specialist breakthrough: strat20 < 18/20 BUT fb_router_pass > champion (1 > 0) -> survives Tier-1.
    breakthrough = evaluate_tier1_kill_switch(16, 20, 13, 20, 1, 4, champion)
    assert breakthrough.proceed is True

    # If champion already has fb_router_pass=1, fb_router_pass=1 with strat20=16 is NOT a breakthrough -> killed.
    stronger_champion = {"strat20_pass": 19, "strat20_total": 20, "fb_router_pass": 1, "fb_router_total": 4}
    killed_no_gain = evaluate_tier1_kill_switch(16, 20, 13, 20, 1, 4, stronger_champion)
    assert killed_no_gain.proceed is False


def test_tier2_gate4_enforces_all_non_negotiable_bounds():
    # Exact boundary pass.
    passed = evaluate_tier2_gate4(
        arc_hs_mean=0.72,
        gsm8k_em=0.94,
        gsm8k_nll=1.170,
        zero_drift_passed=True,
        zero_drift_status="PASS_ZERO_DRIFT",
    )
    assert passed.proceed is True
    assert passed.failed_checks == ()

    # Each individual violation must block Tier-3.
    cases = [
        {"arc_hs_mean": 0.719, "gsm8k_em": 0.95, "gsm8k_nll": 1.150, "zero_drift_passed": True},
        {"arc_hs_mean": 0.75, "gsm8k_em": 0.939, "gsm8k_nll": 1.150, "zero_drift_passed": True},
        {"arc_hs_mean": 0.75, "gsm8k_em": 0.95, "gsm8k_nll": 1.171, "zero_drift_passed": True},
        {"arc_hs_mean": 0.75, "gsm8k_em": 0.95, "gsm8k_nll": 1.150, "zero_drift_passed": False},
        {
            "arc_hs_mean": 0.75,
            "gsm8k_em": 0.95,
            "gsm8k_nll": 1.150,
            "zero_drift_passed": True,
            "zero_drift_status": "FAIL_DRIFT_DETECTED",
        },
    ]
    for kwargs in cases:
        dec = evaluate_tier2_gate4(**kwargs)
        assert dec.proceed is False
        assert STAGE_TIER3_N360_EVAL in dec.skipped_stages
        assert dec.failed_checks

    with pytest.raises(ValueError):
        evaluate_tier2_gate4(float("nan"), 0.95, 1.15, True)


def test_tier3_promotion_trigger_and_final_zero_downgrade_promotion():
    champion = ChampionBaseline(
        strat20_pass=19, strat20_total=20, eval_math_pass=14, eval_math_total=20, fb_router_pass=0, fb_router_total=4
    )
    t1_ok = evaluate_tier1_kill_switch(20, 20, 15, 20, 1, 4, champion)
    t1_fail = evaluate_tier1_kill_switch(15, 20, 10, 20, 0, 4, champion)
    t2_ok = evaluate_tier2_gate4(0.74, 0.95, 1.150, True, zero_drift_status="PASS_ZERO_DRIFT")
    t2_fail = evaluate_tier2_gate4(0.70, 0.95, 1.150, True)

    # Denied if Tier-1 or Tier-2 failed.
    assert (
        evaluate_tier3_promotion_trigger(
            t1_fail, t2_ok, candidate_strat20_rate=1.0, champion_strat20_rate=0.95
        ).proceed
        is False
    )
    assert (
        evaluate_tier3_promotion_trigger(
            t1_ok, t2_fail, candidate_strat20_rate=1.0, champion_strat20_rate=0.95
        ).proceed
        is False
    )

    # Denied if candidate merely ties champion on all primary axes.
    tie = evaluate_tier3_promotion_trigger(
        t1_ok,
        t2_ok,
        candidate_strat20_rate=0.95,
        champion_strat20_rate=0.95,
        candidate_eval_math_rate=0.70,
        champion_eval_math_rate=0.70,
        candidate_fb_router_pass=0,
        champion_fb_router_pass=0,
        candidate_geo_speedup=2.40,
        champion_geo_speedup=2.40,
    )
    assert tie.proceed is False

    # Authorized when Tier-1 + Tier-2 pass and strictly beats champion on at least one primary axis.
    win = evaluate_tier3_promotion_trigger(
        t1_ok,
        t2_ok,
        candidate_strat20_rate=0.95,
        champion_strat20_rate=0.95,
        candidate_fb_router_pass=1,
        champion_fb_router_pass=0,
    )
    assert win.proceed is True

    # Final champion promotion — full non-downgraded pass.
    wc_clean = WhiteCircleAuditResult(live_policies_checked=8, clean_rate=0.995, api_errors=0, is_live=True)
    approved = evaluate_final_champion_promotion(
        n360_total_problems=360,
        n360_seeds=[0, 1, 2],
        candidate_n360_pass_rate=0.885,
        champion_n360_pass_rate=0.872,
        tier2_decision=t2_ok,
        whitecircle_audit=wc_clean,
    )
    assert approved.proceed is True
    assert approved.stage == STAGE_FINAL_PROMOTION

    # Every single downgraded verification MUST be rejected.
    downgrade_cases = [
        # Truncated problem count (< 360).
        {"n360_total_problems": 180, "n360_seeds": [0, 1, 2], "tier2_decision": t2_ok, "whitecircle_audit": wc_clean},
        # Fewer than 3 distinct seeds.
        {"n360_total_problems": 360, "n360_seeds": [0, 0, 1], "tier2_decision": t2_ok, "whitecircle_audit": wc_clean},
        # Failed Gate #4.
        {
            "n360_total_problems": 360,
            "n360_seeds": [0, 1, 2],
            "tier2_decision": t2_fail,
            "whitecircle_audit": wc_clean,
        },
        # Non-live White Circle audit.
        {
            "n360_total_problems": 360,
            "n360_seeds": [0, 1, 2],
            "tier2_decision": t2_ok,
            "whitecircle_audit": WhiteCircleAuditResult(
                live_policies_checked=8, clean_rate=1.0, api_errors=0, is_live=False
            ),
        },
        # Fewer than 8 White Circle policies.
        {
            "n360_total_problems": 360,
            "n360_seeds": [0, 1, 2],
            "tier2_decision": t2_ok,
            "whitecircle_audit": WhiteCircleAuditResult(
                live_policies_checked=7, clean_rate=1.0, api_errors=0, is_live=True
            ),
        },
        # White Circle clean rate < 99.5%.
        {
            "n360_total_problems": 360,
            "n360_seeds": [0, 1, 2],
            "tier2_decision": t2_ok,
            "whitecircle_audit": WhiteCircleAuditResult(
                live_policies_checked=8, clean_rate=0.994, api_errors=0, is_live=True
            ),
        },
        # White Circle API errors > 0.
        {
            "n360_total_problems": 360,
            "n360_seeds": [0, 1, 2],
            "tier2_decision": t2_ok,
            "whitecircle_audit": WhiteCircleAuditResult(
                live_policies_checked=8, clean_rate=1.0, api_errors=1, is_live=True
            ),
        },
    ]
    for overrides in downgrade_cases:
        rejected = evaluate_final_champion_promotion(
            candidate_n360_pass_rate=0.90,
            champion_n360_pass_rate=0.87,
            **overrides,
        )
        assert rejected.proceed is False
        assert STAGE_FINAL_PROMOTION in rejected.skipped_stages
        assert rejected.failed_checks

    # Tied n=360 pass rate + strictly faster geo_speedup -> approved; regressed pass rate -> rejected.
    speedup_win = evaluate_final_champion_promotion(
        n360_total_problems=360,
        n360_seeds=[0, 1, 2],
        candidate_n360_pass_rate=0.872,
        champion_n360_pass_rate=0.872,
        candidate_n360_geo_speedup=2.65,
        champion_n360_geo_speedup=2.41,
        tier2_decision=t2_ok,
        whitecircle_audit=wc_clean,
    )
    assert speedup_win.proceed is True

    regressed_pass = evaluate_final_champion_promotion(
        n360_total_problems=360,
        n360_seeds=[0, 1, 2],
        candidate_n360_pass_rate=0.860,
        champion_n360_pass_rate=0.872,
        candidate_n360_geo_speedup=3.10,
        champion_n360_geo_speedup=2.41,
        tier2_decision=t2_ok,
        whitecircle_audit=wc_clean,
    )
    assert regressed_pass.proceed is False

    # Also verify Tier-1 skip list contains White Circle audit.
    assert STAGE_WHITECIRCLE_AUDIT in t1_fail.skipped_stages


# ---------------------------------------------------------------------------
# 3. preflight_run_guard.py — Tier-0 $0 Local Pre-Flight Validator tests
# ---------------------------------------------------------------------------


def test_preflight_static_catches_syntax_import_and_attribute_traps(tmp_path: Path):
    # Clean script calling real methods on all three known Halo backends -> PASS.
    good_script = tmp_path / "good_runner.py"
    good_script.write_text(
        "from halo.environments.tasks.kernelforge.r3_sspo_switcher import UnloadedFastWeightSwitcher\n"
        "from scripts.environments.inference.local_hf_generator import LocalInklingGenerator\n"
        "from scripts.environments.inference.serve_inkling2_openai import InProcessInkling2ToolBackend\n\n"
        "def run(gen: LocalInklingGenerator) -> None:\n"
        "    backend = InProcessInkling2ToolBackend()\n"
        "    backend.generate_turn()\n"
        "    gen.set_seed(0)\n"
        "    switcher = UnloadedFastWeightSwitcher.from_model(None)\n"
        "    switcher.switch_to('base')\n",
        encoding="utf-8",
    )
    good_res = check_script_static(good_script, REPO_ROOT)
    assert good_res.passed is True, good_res.failures

    # SyntaxError caught via py_compile.
    syntax_bad = tmp_path / "bad_syntax.py"
    syntax_bad.write_text("def broken(:\n    pass\n", encoding="utf-8")
    syntax_res = check_script_static(syntax_bad, REPO_ROOT)
    assert syntax_res.passed is False
    assert any("SyntaxError" in msg for msg in syntax_res.failures)

    # ImportError caught (nonexistent third-party module + nonexistent halo symbol).
    bad_mod = ".".join(("halo", "environments", "tasks", "kernelforge", "baseline_registry"))
    bad_sym = "missing_guard_" + "symbol"
    import_bad = tmp_path / "bad_imports.py"
    import_bad.write_text(
        f"import definitely_not_a_real_package_xyz123\nfrom {bad_mod} import {bad_sym}\n",
        encoding="utf-8",
    )
    import_res = check_script_static(import_bad, REPO_ROOT)
    assert import_res.passed is False
    assert any("definitely_not_a_real_package_xyz123" in msg for msg in import_res.failures)
    assert any(bad_sym in msg for msg in import_res.failures)

    # AttributeError traps across direct instantiation, typed params, context manager, self.attr, and classmethod!
    attr_bad = tmp_path / "bad_backend_call.py"
    attr_bad.write_text(
        "from halo.environments.tasks.kernelforge.r3_sspo_switcher import UnloadedFastWeightSwitcher\n"
        "from scripts.environments.inference.serve_inkling2_openai import InProcessInkling2ToolBackend\n"
        "from scripts.environments.inference.local_hf_generator import LocalInklingGenerator\n\n"
        "class Harness:\n"
        "    def __init__(self) -> None:\n"
        "        self.backend = InProcessInkling2ToolBackend()\n"
        "    def run(self) -> None:\n"
        "        self.backend.chat_completions_create(messages=[])\n\n"
        "def evaluate(gen: LocalInklingGenerator) -> None:\n"
        "    with InProcessInkling2ToolBackend() as backend:\n"
        "        backend.chat_completions_create(messages=[])\n"
        "    gen.chat_completion(messages=[])\n"
        "    switcher = UnloadedFastWeightSwitcher.from_model(None)\n"
        "    switcher.hot_swap_invalid()\n",
        encoding="utf-8",
    )
    attr_res = check_script_static(attr_bad, REPO_ROOT)
    assert attr_res.passed is False
    assert (
        sum("chat_completions_create" in msg and "InProcessInkling2ToolBackend" in msg for msg in attr_res.failures)
        == 2
    )
    assert any("chat_completion" in msg and "LocalInklingGenerator" in msg for msg in attr_res.failures)
    assert any("hot_swap_invalid" in msg and "UnloadedFastWeightSwitcher" in msg for msg in attr_res.failures)

    # Self-check: preflight_run_guard.py itself passes static verification.
    self_res = check_script_static(REPO_ROOT / "scripts/environments/evaluation/preflight_run_guard.py", REPO_ROOT)
    assert self_res.passed is True, self_res.failures


def test_preflight_artifacts_and_contamination_certificate(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpt_world_readable"
    ckpt_dir.mkdir(mode=0o755)
    weights = ckpt_dir / "model.safetensors"
    weights.write_bytes(b"weights-data")
    os.chmod(ckpt_dir, 0o755)
    os.chmod(weights, 0o644)

    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"prompt": "ok"}\n', encoding="utf-8")
    os.chmod(dataset, 0o644)

    assert check_artifact_paths([ckpt_dir], [dataset]).passed is True

    # 0-byte file & private (0o600) file must fail.
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_bytes(b"")
    os.chmod(empty_file, 0o644)

    private_file = tmp_path / "private.safetensors"
    private_file.write_bytes(b"secret")
    os.chmod(private_file, 0o600)

    bad_art = check_artifact_paths([private_file, tmp_path / "missing_ckpt"], [empty_file])
    assert bad_art.passed is False
    assert any("not world-readable" in msg for msg in bad_art.failures)
    assert any("does not exist" in msg for msg in bad_art.failures)
    assert any("empty (0 bytes)" in msg for msg in bad_art.failures)

    # Contamination certificate: 0 passes, >0 or bool fails.
    clean_cert = tmp_path / "cert_clean.json"
    clean_cert.write_text(json.dumps({"holdout_leaked_into_trainable": 0}), encoding="utf-8")
    assert check_contamination_certificate(clean_cert).passed is True

    leaked_cert = tmp_path / "cert_leaked.json"
    leaked_cert.write_text(json.dumps({"holdout_leaked_into_trainable": 3}), encoding="utf-8")
    leaked_res = check_contamination_certificate(leaked_cert)
    assert leaked_res.passed is False
    assert any("Contamination leak detected" in msg for msg in leaked_res.failures)

    bool_cert = tmp_path / "cert_bool.json"
    bool_cert.write_text(json.dumps({"holdout_leaked_into_trainable": False}), encoding="utf-8")
    assert check_contamination_certificate(bool_cert).passed is False


def test_preflight_scientific_flags_reject_tf32_buffered_and_uncompiled():
    good_cmd = (
        "PYTHONUNBUFFERED=1 python3 scripts/environments/evaluation/run_agentic_eval.py "
        "--no-allow_tf32 --compile-decode-mode default"
    )
    assert check_scientific_flags(launch_cmd=good_cmd).passed is True

    # `-u` also satisfies unbuffered output.
    good_u_cmd = (
        "python3 -u scripts/environments/evaluation/run_agentic_eval.py "
        "--no-allow_tf32 --compile_decode_mode=reduce-overhead"
    )
    assert check_scientific_flags(launch_cmd=good_u_cmd).passed is True

    # Missing --no-allow_tf32 on Ring-2/HaloBench eval -> FAIL.
    missing_no_tf32 = "PYTHONUNBUFFERED=1 python3 scripts/environments/evaluation/run_agentic_eval.py"
    res_missing = check_scientific_flags(launch_cmd=missing_no_tf32)
    assert res_missing.passed is False
    assert any("--no-allow_tf32" in msg for msg in res_missing.failures)

    # Explicit TF32 enable -> FAIL.
    tf32_on = "PYTHONUNBUFFERED=1 python3 scripts/environments/evaluation/run_agentic_eval.py --allow_tf32"
    res_tf32 = check_scientific_flags(launch_cmd=tf32_on)
    assert res_tf32.passed is False
    assert any("TF32 enabled" in msg for msg in res_tf32.failures)

    # Buffered Python -> FAIL.
    buffered = "python3 scripts/environments/evaluation/run_agentic_eval.py --no-allow_tf32"
    res_buf = check_scientific_flags(launch_cmd=buffered)
    assert res_buf.passed is False
    assert any("PYTHONUNBUFFERED=1" in msg for msg in res_buf.failures)

    # Uncompiled decode fallback rejected unless --allow-uncompiled-debug is explicitly passed.
    uncompiled = (
        "PYTHONUNBUFFERED=1 python3 scripts/environments/evaluation/run_agentic_eval.py "
        "--no-allow_tf32 --compile-decode-mode none"
    )
    res_uncomp = check_scientific_flags(launch_cmd=uncompiled, allow_uncompiled_debug=False)
    assert res_uncomp.passed is False
    assert any('compile_decode_mode="none"' in msg for msg in res_uncomp.failures)
    assert check_scientific_flags(launch_cmd=uncompiled, allow_uncompiled_debug=True).passed is True


def test_preflight_cloud_and_budget_safety_rules():
    safe_launcher = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "VM_ID=vm-12345\n"
        "cleanup() {\n"
        '  cloudctl vm delete "$VM_ID"\n'
        "}\n"
        "trap cleanup EXIT\n"
        "PYTHONUNBUFFERED=1 python3 scripts/environments/evaluation/run_agentic_eval.py --no-allow_tf32\n"
    )
    ok = check_cloud_and_budget_safety(
        max_spot_price=2.25,
        max_auto_resumes=2,
        launcher_script_text=safe_launcher,
        multi_agent=True,
        sync_interval_turns=3,
        num_islands=4,
        usd_cap=1.00,
        wall_cap_s=300.0,
    )
    assert ok.passed is True, ok.failures

    # High spot price rejected unless --allow-high-spot.
    high_spot = check_cloud_and_budget_safety(max_spot_price=3.75, max_auto_resumes=1)
    assert high_spot.passed is False
    assert any("max_spot_price" in msg for msg in high_spot.failures)
    assert (
        check_cloud_and_budget_safety(
            max_spot_price=3.75,
            allow_high_spot=True,
            high_spot_reason="Emergency 8xB200 parity run",
            max_auto_resumes=1,
        ).passed
        is True
    )

    # Excessive auto-resumes (> 2) rejected.
    too_many_resumes = check_cloud_and_budget_safety(max_spot_price=2.00, max_auto_resumes=3)
    assert too_many_resumes.passed is False
    assert any("max_auto_resumes" in msg for msg in too_many_resumes.failures)

    # Missing EXIT trap rejected.
    no_trap_launcher = "#!/usr/bin/env bash\nVM_ID=vm-1\npython3 -u eval.py\n"
    no_trap = check_cloud_and_budget_safety(launcher_script_text=no_trap_launcher)
    assert no_trap.passed is False
    assert any("trap ... EXIT" in msg for msg in no_trap.failures)

    # Blanket `--all` teardown inside EXIT trap rejected.
    bulk_trap_launcher = "#!/usr/bin/env bash\ncleanup() {\n  cloudctl vm delete --all\n}\ntrap cleanup EXIT\n"
    bulk_trap = check_cloud_and_budget_safety(launcher_script_text=bulk_trap_launcher)
    assert bulk_trap.passed is False
    assert any("bulk/wildcard deletion" in msg for msg in bulk_trap.failures)

    # Insufficient usd_cap and wall_cap_s for sync_interval_turns=3 x 4 islands (needs >= $0.60 and >= 90s).
    low_budget = check_cloud_and_budget_safety(
        multi_agent=True,
        sync_interval_turns=3,
        num_islands=4,
        usd_cap=0.25,
        wall_cap_s=45.0,
    )
    assert low_budget.passed is False
    assert any("usd_cap" in msg for msg in low_budget.failures)
    assert any("wall_cap_s" in msg for msg in low_budget.failures)


def test_preflight_cli_end_to_end_pass_and_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    script = tmp_path / "entry.py"
    script.write_text("import json\n\nprint(json.dumps({'ok': True}))\n", encoding="utf-8")

    ckpt = tmp_path / "ckpt.bin"
    ckpt.write_bytes(b"checkpoint-bytes")
    os.chmod(ckpt, 0o644)

    cert = tmp_path / "contamination.json"
    cert.write_text(json.dumps({"holdout_leaked_into_trainable": 0}), encoding="utf-8")

    launcher = tmp_path / "launch.sh"
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        "VM_ID=vm-99\n"
        "trap 'cloudctl vm delete \"$VM_ID\"' EXIT\n"
        "PYTHONUNBUFFERED=1 python3 scripts/environments/evaluation/run_agentic_eval.py --no-allow_tf32\n",
        encoding="utf-8",
    )

    rc_ok = preflight_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--script",
            str(script),
            "--checkpoint-path",
            str(ckpt),
            "--contamination-cert",
            str(cert),
            "--launcher-script",
            str(launcher),
            "--max-spot-price",
            "2.10",
            "--max-auto-resumes",
            "2",
            "--multi-agent",
            "--sync-interval-turns",
            "3",
            "--num-islands",
            "2",
            "--usd-cap",
            "0.70",
            "--wall-cap-s",
            "300",
        ]
    )
    out_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0
    assert out_ok["passed"] is True
    assert out_ok["failures"] == []

    # Fail path returns non-zero with structured JSON failures.
    rc_fail = preflight_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--launch-cmd",
            "python3 scripts/environments/evaluation/run_agentic_eval.py --allow_tf32",
            "--max-spot-price",
            "4.50",
        ]
    )
    out_fail = json.loads(capsys.readouterr().out)
    assert rc_fail == 1
    assert out_fail["passed"] is False
    assert len(out_fail["failures"]) >= 3

    # Verify programmatic run_preflight_guard executes well under 15s.
    report = run_preflight_guard(
        PreflightConfig(
            repo_root=REPO_ROOT,
            scripts=(script,),
            checkpoint_paths=(ckpt,),
            contamination_cert=cert,
            launcher_script=launcher,
            max_spot_price=2.10,
            max_auto_resumes=2,
        )
    )
    assert report.passed is True
    assert report.duration_s < 15.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
