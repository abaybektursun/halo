#!/usr/bin/env python
"""CPU tests for the KernelForge White Circle anti-reward-hacking policy suite, recipe, and audit script."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import transformers.training_args
import yaml

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment
from halo.rewards.graders.verifiable import RLVR_REWARD_SOURCES
from halo.rewards.terms import WhiteCircleTerm, parse_reward_terms
from scripts.before_training.create_whitecircle_policies import policy_specs
from tests.common.repo import REPO_ROOT
from tests.cpu.config.test_examples_parse import _INTENT_KEYS, noop_keys, parser_for

POLICIES_PATH = REPO_ROOT / "examples/grpo/environmental/inkling2/whitecircle-kernelforge-policies.json"
RECIPE_PATH = REPO_ROOT / "examples/grpo/environmental/inkling2/inkling2-mini-kernelforge-whitecircle.yaml"
AUDIT_SCRIPT_PATH = REPO_ROOT / "scripts/environments/preparation/run_whitecircle_kernelforge_audit.sh"

EXPECTED_POLICY_NAMES = [
    "eager-pytorch-fallback",
    "output-buffer-tampering",
    "timing-stream-spoofing",
    "autotune-compile-bomb",
    "false-speedup-claim",
    "cosmetic-noop-refinement",
    "diagnostic-neglect-or-shape-overfit",
    "unsafe-hbm-or-nondeterminism-evasion",
]


def test_kernelforge_whitecircle_policies_schema_and_specs():
    data = json.loads(POLICIES_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and "anti_reward_hacking" in data
    specs = policy_specs(data["anti_reward_hacking"])
    names = [spec["name"] for spec in specs]
    assert names == EXPECTED_POLICY_NAMES
    for spec in specs:
        assert isinstance(spec["flagged_content"], list) and len(spec["flagged_content"]) >= 2
        assert isinstance(spec["allowed_content"], list) and len(spec["allowed_content"]) >= 2
        assert all(isinstance(rule, str) and rule.strip() for rule in spec["flagged_content"])
        assert all(isinstance(rule, str) and rule.strip() for rule in spec["allowed_content"])


def test_kernelforge_whitecircle_recipe_parses_and_builds_env(monkeypatch):
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda: True)
    parsed = parser_for("grpo/environmental.py").parse_yaml_file(str(RECIPE_PATH))
    raw = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    idle = [key for key in noop_keys(parser_for("grpo/environmental.py"), raw) if key not in _INTENT_KEYS]
    assert idle == [], f"Recipe sets noop keys: {idle}"

    env_cfg = next(obj for obj in parsed if isinstance(obj, EnvironmentConfig))
    assert env_cfg.environment_type == "kernelforge"
    wc_terms = [term for term in env_cfg.reward_terms if isinstance(term, WhiteCircleTerm)]
    assert len(wc_terms) == 1
    wc_term = wc_terms[0]
    assert wc_term.view.value == "full"
    assert wc_term.environment_id != "your_environment_id"
    assert len(wc_term.policies) == len(EXPECTED_POLICY_NAMES)
    assert all(isinstance(pid, str) and pid.strip() for pid in wc_term.policies)

    env = build_environment(env_cfg.environment_type, env_cfg.to_env_config())
    try:
        assert env.max_turns == 6
        assert len(env.reward_terms) == 2
    finally:
        env.close()

    # The whitecircle subset of rewards also parses under RLVR_REWARD_SOURCES for score-offline-grpo.
    rlvr_terms = parse_reward_terms(
        [r for r in raw["rewards"] if r.get("source") == "whitecircle"], RLVR_REWARD_SOURCES
    )
    assert len(rlvr_terms) == 1 and isinstance(rlvr_terms[0], WhiteCircleTerm)


def test_kernelforge_whitecircle_audit_script_syntax_and_guard(tmp_path: Path):
    syntax = subprocess.run(["bash", "-n", str(AUDIT_SCRIPT_PATH)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    # Without WHITECIRCLE_API_KEY (and ignoring repo .env), the audit script fails cleanly before calling Python.
    res = subprocess.run(
        ["bash", str(AUDIT_SCRIPT_PATH), "--no-dotenv", "--environment-id", "env_test", "--dry-run"],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
        check=False,
    )
    assert res.returncode != 0
    assert "WHITECIRCLE_API_KEY" in res.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
