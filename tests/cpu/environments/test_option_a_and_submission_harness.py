"""CPU unit tests for unified Option-A loader, IFEval 100 channel-split verifier,
final model handoff verifier, 20-kernel benchmark registry, and turnkey submission verifiers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml
from safetensors.torch import save_file
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.environments.tasks.kernelforge.mimimo_control_plane import (
    DEFAULT_CONTROL_WEIGHTS_FILENAME,
    MiMiMoPassUntiedController,
)
from halo.environments.tasks.kernelforge.option_a_loader import (
    inspect_option_a_fp32_counts,
    load_inkling2_option_a,
)
from scripts import verify_submission, verify_submission_integrity
from scripts.environments.evaluation import bench_all_20_kernels_table as bench20
from scripts.environments.evaluation import eval_ifeval_100 as ifeval
from scripts.environments.evaluation import verify_final_model_handoff as handoff
from scripts.environments.preparation.export_merged_w52_mimimo import (
    _export_quantized_base_via_transformers,
    load_w52_mimimo,
)
from tests.common.inkling2 import tiny_inkling2_loop_config


def test_option_a_loader_full_roundtrip_with_control_plane(tmp_path: Path) -> None:
    """Verify load_inkling2_option_a and load_w52_mimimo restore 100% FP32 down_proj + attach MiMiMo control plane."""
    torch.manual_seed(23)
    vlm = Inkling2LoopForConditionalGeneration(tiny_inkling2_loop_config()).to(torch.bfloat16)

    # Keep all 16 message-gate down_proj + 32 forget/message gate_proj in FP32 with distinct mantissa bits.
    expected_dp: dict[str, torch.Tensor] = {}
    for mod_name, mod in vlm.named_modules():
        if not hasattr(mod, "weight") or not isinstance(mod.weight, nn.Parameter):
            continue
        if "_message_gate" in mod_name and mod_name.endswith(".down_proj"):
            w_f32 = mod.weight.detach().float() + 3.14159e-4
            mod.weight = nn.Parameter(w_f32, requires_grad=False)
            expected_dp[mod_name] = w_f32.clone()
        elif mod_name.endswith((".forget_gate_proj", ".message_gate_proj")):
            mod.weight = nn.Parameter(mod.weight.detach().float(), requires_grad=False)
    assert len(expected_dp) == 16

    ckpt_dir = tmp_path / "tiny_option_a"
    vlm.save_pretrained(str(ckpt_dir))

    # Add m8_fast_merge_meta.json + MiMiMo control-plane sidecar.
    (ckpt_dir / "m8_fast_merge_meta.json").write_text(
        json.dumps(
            {
                "export_recipe": "Option-A-W52-MiMiMo",
                "down_proj_fp32_count": 16,
                "native_loop_gates_fp32_count": 32,
                "total_loop_gates_fp32_count": 48,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    ctrl = MiMiMoPassUntiedController(
        vlm,
        looped_layer_to_experts={1: [0, 1], 2: [0, 1]},
        enable_pass_router=True,
        enable_pass2_msg_gate=True,
        msg_gate_rank=2,
        msg_gate_alpha=4.0,
    )
    save_file(ctrl.state_dict_export(), str(ckpt_dir / DEFAULT_CONTROL_WEIGHTS_FILENAME))

    # Load via unified load_inkling2_option_a (and alias load_w52_mimimo).
    loaded = load_inkling2_option_a(
        ckpt_dir,
        dtype=torch.bfloat16,
        device_map=None,
        attach_control_plane=True,
        verify_option_a_counts=True,
    )
    counts = inspect_option_a_fp32_counts(loaded)
    assert counts["down_proj_fp32_count"] == 16
    assert counts["native_loop_gates_fp32_count"] == 32
    assert counts["total_loop_gates_fp32_count"] == 48
    assert hasattr(loaded, "_mimimo_control_plane")
    assert loaded._mimimo_control_plane.is_installed is True
    assert loaded._option_a_load_report["control_plane_attached"] is True

    loaded_mods = dict(loaded.named_modules())
    for mod_name, exp_w in expected_dp.items():
        actual_w = loaded_mods[mod_name].weight
        assert actual_w.dtype == torch.float32
        assert torch.equal(actual_w, exp_w)

    loaded_alias = load_w52_mimimo(ckpt_dir, dtype=torch.bfloat16, device_map=None, verify_option_a_counts=True)
    assert loaded_alias._option_a_load_report["fp32_counts"]["down_proj_fp32_count"] == 16

    with pytest.raises(RuntimeError, match="Expected 17 FP32"):
        load_inkling2_option_a(ckpt_dir, dtype=torch.bfloat16, device_map=None, expected_down_proj=17)


def test_quantized_base_export_restores_fp32_down_proj_when_arm1a_is_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _export_quantized_base_via_transformers restores FP32 down_proj when arm1a_adapter=None,
    threads sr_rng into fold_sparse_expert_lora_into_model, and writes full FP32 counts into meta."""
    import halo.environments.tasks.kernelforge.sparse_expert_lora as sel_mod  # noqa: PLC0415

    torch.manual_seed(29)
    vlm = Inkling2LoopForConditionalGeneration(tiny_inkling2_loop_config()).to(torch.bfloat16)
    for mod_name, mod in vlm.named_modules():
        if not hasattr(mod, "weight") or not isinstance(mod.weight, nn.Parameter):
            continue
        if "_message_gate" in mod_name and mod_name.endswith(".down_proj"):
            mod.weight = nn.Parameter(mod.weight.detach().float() + 5e-4, requires_grad=False)
        elif mod_name.endswith((".forget_gate_proj", ".message_gate_proj")):
            mod.weight = nn.Parameter(mod.weight.detach().float(), requires_grad=False)

    base_dir = tmp_path / "base_opt_a"
    vlm.save_pretrained(str(base_dir))

    seen_fold_kwargs: list[dict] = []

    def _fake_fold(model, paths, **kwargs):
        seen_fold_kwargs.append({"paths": list(paths), **kwargs})
        return {"total_experts_folded": 192, "sr_rng": kwargs.get("sr_rng")}

    monkeypatch.setattr(sel_mod, "fold_sparse_expert_lora_into_model", _fake_fold)

    out_dir = tmp_path / "out_dequant"
    meta = _export_quantized_base_via_transformers(
        base_dir=base_dir,
        base_model_label=str(base_dir),
        out_dir=out_dir,
        arm1a_adapter=None,
        expert_lora_paths=[str(tmp_path / "dummy_192e")],
        mimimo_control_plane_path=None,
        theseus_draft_path=None,
        mode="m8_fast",
        expert_lora_merge_mode="bf16_sr",
        sr_seed=77,
        sr_rng="cpu",
        max_shard_bytes=4_500_000_000,
    )
    assert meta["down_proj_fp32_count"] == 16
    assert meta["native_loop_gates_fp32_count"] == 32
    assert meta["total_loop_gates_fp32_count"] == 48
    assert len(meta["fp32_down_proj_keys"]) == 16
    assert meta["down_proj_restore_stats"]["restored"] == 16
    assert seen_fold_kwargs and seen_fold_kwargs[-1]["sr_rng"] == "cpu"


def test_ifeval_100_dataset_verifiers_and_channel_split(tmp_path: Path) -> None:
    """Verify promoted ifeval_100.jsonl dataset, all 24 verifiers, channel split, and 0/100 thought-leak gate."""
    rows = ifeval.load_ifeval_dataset()
    assert len(rows) == 100
    all_types = {iid for r in rows for iid in r["instruction_id_list"]}
    assert len(all_types) == 24
    assert sum(1 for r in rows if "detectable_format:json_format" in r["instruction_id_list"]) == 17

    # Smoke-test every single row in ifeval_100.jsonl without error.
    for row in rows:
        ifeval.evaluate_ifeval_row(row, "<|content_thinking|>reasoning<|end_message|><|content_text|>Hello world.")

    # Verify Inkling-2 native <|content_thinking|> / <|content_text|> channel split.
    raw_clean = (
        "<|message_model|><|content_thinking|>Let me plan the JSON carefully.<|end_message|>"
        '<|message_model|><|content_text|>{"ok": true}<|end_message|><|content_model_end_sampling|>'
    )
    ch = ifeval.split_inkling2_channels(raw_clean)
    assert ch["visible_response"] == '{"ok": true}'
    assert ch["reasoning"] == "Let me plan the JSON carefully."
    assert ch["raw_has_think_tag"] is True
    assert ch["visible_has_think_leak"] is False
    assert ch["visible_has_triton_leak"] is False
    assert ch["channel_split_used"] is True

    # Verify <|thought|>...<|/thought|> channel split.
    ch_t = ifeval.split_inkling2_channels("<|thought|>draft<|/thought|>Final answer.")
    assert ch_t["visible_response"] == "Final answer."
    assert ch_t["visible_has_think_leak"] is False

    # Verify unclosed thought block triggers leak detection & fails assert_zero_thought_leaks.
    ch_leak = ifeval.split_inkling2_channels("<|thought|>unclosed reasoning\n@triton.jit\ndef k(): pass")
    assert ch_leak["visible_has_think_leak"] is True
    assert ch_leak["visible_has_triton_leak"] is True

    # Offline CLI execution on clean completions passes 0/100 thought-leak gate.
    comp_jsonl = tmp_path / "completions.jsonl"
    with comp_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows[:5]:
            fh.write(
                json.dumps(
                    {
                        "key": r["key"],
                        "raw_completion": "<|thought|>plan<|/thought|>Clean visible response.",
                    }
                )
                + "\n"
            )
    out_json = tmp_path / "ifeval_out.json"
    rc = ifeval.main(["--completions-jsonl", str(comp_jsonl), "--limit", "5", "--output-json", str(out_json)])
    assert rc == 0
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["skip_special_tokens"] is False
    assert summary["leak_audit"]["visible_think_leak_count"] == 0
    assert summary["leak_audit"]["zero_thought_leak_passed"] is True

    # Thought leak must raise AssertionError.
    with pytest.raises(AssertionError, match="thought-leak gate FAILED"):
        ifeval.assert_zero_thought_leaks({"leak_audit": {"visible_think_leak_count": 1}})


def test_handoff_verifier_dry_run_receipt(tmp_path: Path) -> None:
    """Verify verify_final_model_handoff.py CLI & receipt emission in --dry-run mode."""
    out_dir = tmp_path / "handoff_dry"
    rc = handoff.main(["--output-dir", str(out_dir), "--dry-run"])
    assert rc == 0
    receipt = json.loads((out_dir / "handoff_cert_receipt.json").read_text(encoding="utf-8"))
    assert receipt["all_passed"] is True
    assert receipt["stages"]["option_a_export"]["expert_slices_folded"] == 192
    assert receipt["stages"]["option_a_loader_parity"]["fp32_counts"]["down_proj_fp32_count"] == 48
    assert (out_dir / "handoff_cert_receipt.md").is_file()


def test_bench_all_20_kernels_registry_and_dry_run(tmp_path: Path) -> None:
    """Verify bench_all_20_kernels_table.py covers exact 20/20 default-on kernels + SDPO multistep CLI."""
    reg = bench20.validate_registry_completeness()
    assert reg["complete"] is True
    assert reg["count"] == 20

    out_json = tmp_path / "bench20.json"
    out_md = tmp_path / "bench20.md"
    rc = bench20.main(
        [
            "--dry-run",
            "--sdpo-multistep",
            "10",
            "--sdpo-seq-lens",
            "256,1024,2048",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["kernels_covered"] == 20
    assert report["all_passed"] is True
    assert len(report["sdpo_multistep"]) == 6
    md = out_md.read_text(encoding="utf-8")
    assert "HALO_FUSED_L2CLIP_NORMS" in md
    assert "Multi-Step Live SDPO Curve" in md


def _make_valid_submission_yaml() -> dict:
    return {
        "schema": 1,
        "track": "ft-inkling",
        "partner_tracks": ["modal", "white-circle"],
        "title": "KernelForge 192E-MiMiMo + 20 Baked Triton Kernels",
        "description": "Post-trained Inkling-2-Mini with 20 default-on kernels and 49/49 Lean proofs.",
        "base_commit": "2e91de0e3aab1387d608845ecc3ec119c7924775",
        "run": {
            "command": "python scripts/verify_submission.py --mode full",
            "config": "examples/distillation/inkling2/self-distill-inkling2-mini-kernelforge.yaml",
            "gpus": 1,
            "hardware": "H200",
            "minutes": 35,
        },
        "result": {
            "metric": "Pass@1 on Ring-2 V3+V4",
            "unit": "fraction",
            "baseline": 0.7333,
            "value": 0.975,
            "repeats": 3,
            "seed": 42,
            "conditions": "Verified single-commit run.",
            "points": [0.975, 0.975, 0.975],
        },
        "optimization": {"category": "", "dataset": "", "subset": "", "dataset_reason": "", "post": ""},
        "finetune": {
            "checkpoint": "org/inkling2-192e-option-a",
            "recipe": "examples/distillation/inkling2/self-distill-inkling2-mini-kernelforge.yaml",
            "command": "python scripts/environments/preparation/train_w52_mimimo_rlvr.py",
            "dataset": "0%-overlap KernelForge corpus",
            "dataset_code": "scripts/environments/preparation/prepare_kernelforge_suites.py",
            "generated_with": ["thinkingmachines/Inkling-2-Mini"],
            "eval_command": "python scripts/verify_submission.py --mode full",
            "eval_data": "Ring-1 + Ring-2 V3/V4 + Gate #4 + IFEval 100",
            "post": "192E Option-A merged checkpoint + MiMiMo control plane",
        },
        "partner": {"used": "Modal + White Circle", "url": "", "video": ""},
        "final_review": False,
        "trajectories": [],
        "builds_on": ["whitecircle/halo", "thinkingmachines/Inkling-2-Mini"],
        "writeup": "",
        "artifacts": [],
        "agents": [{"name": "Antigravity", "model": "Gemini / Pro"}],
        "notes": "Clean v12 manifest.",
        "limitations": "Standard BF16 tolerance.",
        "extra": {"champion": "192E-MiMiMo", "baked_kernels": "20"},
    }


def test_verify_submission_integrity_and_turnkey_cpu_mode(tmp_path: Path) -> None:
    """Verify verify_submission_integrity.py catches schema/type/secret/stale-v75 faults and verify_submission.py --mode cpu passes."""
    good_yaml = tmp_path / "submission.yaml"
    good_md = tmp_path / "SUBMISSION.md"
    good_yaml.write_text(yaml.safe_dump(_make_valid_submission_yaml(), sort_keys=False), encoding="utf-8")
    good_md.write_text("# Clean Submission\n\nAll 20 kernels and 49/49 Lean proofs pass.\n", encoding="utf-8")

    ok = verify_submission_integrity.verify_submission_integrity(
        submission_yaml_path=good_yaml,
        submission_md_path=good_md,
        repo_root=tmp_path,
        fail_on_stale_v75=True,
        require_final_review_false=True,
        check_sizes=False,
    )
    assert ok["all_passed"] is True

    # Fault 1: stale V7.5-Soup claim + quoted numeric value + secret + local home path + non-str extra
    bad_data = _make_valid_submission_yaml()
    bad_data["title"] = "V7.5-Soup champion"
    bad_data["result"]["value"] = "0.8667"  # quoted number must fail
    bad_data["extra"]["bad_num"] = 123  # non-str extra must fail
    fake_tok = "hf_" + "a" * 30
    fake_home = "/home/" + "ubuntu/leak"
    bad_data["notes"] = f"secret {fake_tok} at {fake_home}"
    bad_yaml = tmp_path / "bad_submission.yaml"
    bad_yaml.write_text(yaml.safe_dump(bad_data, sort_keys=False), encoding="utf-8")

    bad = verify_submission_integrity.verify_submission_integrity(
        submission_yaml_path=bad_yaml,
        submission_md_path=good_md,
        repo_root=tmp_path,
        fail_on_stale_v75=True,
        check_sizes=False,
    )
    assert bad["all_passed"] is False
    assert bad["checks"]["yaml_schema"]["passed"] is False
    assert bad["checks"]["zero_secrets"]["passed"] is False
    assert bad["checks"]["zero_home_paths"]["passed"] is False
    assert bad["checks"]["zero_stale_v75_claims"]["passed"] is False

    # Turnkey scripts/verify_submission.py --mode cpu
    fp_contract = verify_submission.check_fused_profile_contract()
    assert fp_contract["passed"] is True
    assert fp_contract["default_on_count"] == 20
    assert fp_contract["all_promoted_0_enabled_count"] == 0
    assert fp_contract["all_promoted_1_enabled_count"] == 21

    out_json = tmp_path / "verify_cpu.json"
    out_md = tmp_path / "verify_cpu.md"
    rc = verify_submission.main(
        [
            "--mode",
            "cpu",
            "--submission-yaml",
            str(good_yaml),
            "--submission-md",
            str(good_md),
            "--skip-pytest",
            "--skip-lean",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert rc == 0
    rec = json.loads(out_json.read_text(encoding="utf-8"))
    assert rec["all_passed"] is True
    assert out_md.is_file()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
