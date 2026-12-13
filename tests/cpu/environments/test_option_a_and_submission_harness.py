"""CPU unit tests for unified Option-A loader, IFEval 100 channel-split verifier,
final model handoff verifier, 20-kernel benchmark registry, and turnkey submission verifiers."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import yaml
from safetensors.torch import save_file
from torch._subclasses.fake_tensor import FakeTensorMode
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
    """Verify bench_all_20_kernels_table.py covers exact 26/26 default-on kernels + SDPO multistep CLI."""
    reg = bench20.validate_registry_completeness()
    assert reg["complete"] is True
    assert reg["count"] == 26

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
    assert report["kernels_covered"] == 26
    assert report["all_passed"] is True
    assert len(report["sdpo_multistep"]) == 6
    md = out_md.read_text(encoding="utf-8")
    assert "HALO_FUSED_L2CLIP_NORMS" in md
    assert "HALO_FUSED_EP_SOFTMAX_TOPK_ROUTER" in md
    assert "HALO_FUSED_GLM5_DSA_INDEXER_SCORES" in md
    assert "HALO_FUSED_MTP_DRAFT_ACCEPTANCE" in md
    assert "Multi-Step Live SDPO Curve" in md


def test_bench_all_20_kernels_signatures_imports_and_cpu_bindings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 20 kernel specs in bench_all_20_kernels_table.py resolve cleanly, bind inspect.signature,
    execute eager/fused contracts without TypeError/ImportError/shape mismatch, and pass valid SDPO CLI flags."""
    import halo.kernels.inkling2_moe_fused_swiglu as moe_mod  # noqa: PLC0415
    import halo.kernels.lowp.block_fp8_triton as fp8_mod  # noqa: PLC0415
    import halo.kernels.short_conv as sc_mod  # noqa: PLC0415
    from halo.kernels.circular_swa import circular_swa_decode_attn  # noqa: PLC0415
    from scripts.environments.evaluation import tier_b_ab_benchmark as tier_b  # noqa: PLC0415

    # 1. AST + inspect.signature audit of every imported symbol called inside _build_kernel_pair.
    src_path = Path(bench20.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    build_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_build_kernel_pair")

    imported_syms: dict[str, object] = {}
    for node in ast.walk(build_fn):
        if isinstance(node, ast.ImportFrom) and node.module:
            mod = importlib.import_module(node.module)
            for alias in node.names:
                asname = alias.asname or alias.name
                imported_syms[asname] = getattr(mod, alias.name)
    assert len(imported_syms) >= 20

    bound_calls = 0
    for node in ast.walk(build_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in imported_syms:
            obj = imported_syms[node.func.id]
            sig = inspect.signature(obj)
            pos_args = [object() for _ in node.args]
            kw_args = {kw.arg: object() for kw in node.keywords if kw.arg is not None}
            sig.bind(*pos_args, **kw_args)
            bound_calls += 1
    assert bound_calls >= 35

    # 2. Verify _run_sdpo_multistep_arm passes valid CLI arguments to tier_b_ab_benchmark.parse_args.
    seen_cmds: list[list[str]] = []

    class _DummyProc:
        returncode = 0
        stderr = ""

    def _fake_run(cmd, **_kwargs):
        seen_cmds.append(list(cmd))
        return _DummyProc()

    monkeypatch.setattr(bench20.subprocess, "run", _fake_run)
    bench20._run_sdpo_multistep_arm(
        model_id="thinkingmachines/Inkling-2-Mini",
        steps=2,
        batch_size=2,
        seq_len=256,
        fused_on=True,
    )
    assert len(seen_cmds) == 1
    parsed_sdpo = tier_b.build_arg_parser().parse_args(seen_cmds[0][2:])
    assert parsed_sdpo.mode == "real_sdpo"
    assert parsed_sdpo.real_sdpo_steps == 2
    assert parsed_sdpo.real_sdpo_batch == 2
    assert parsed_sdpo.real_sdpo_seq == 256
    assert parsed_sdpo.out_json is not None

    # 3. Real CPU / meta / spy execution across ALL 20 kernel specs.
    triton_only_fused = {
        "HALO_FUSED_SHORT_CONV",
        "HALO_FUSED_BLOCK_FP8_QUANT",
        "HALO_FUSED_CIRCULAR_SWA",
        "HALO_FUSED_CIRCULAR_SWA_COMPILED",
    }
    large_alloc_cpu = {
        "HALO_FUSED_DISTILLATION_DIVERGENCES",
        "HALO_FUSED_MOE_SWIGLU",
        "HALO_FUSED_SELECTIVE_LOGPROBS",
        "HALO_FUSED_GLM5_DSA_INDEXER_SCORES",
        "HALO_FUSED_MTP_DRAFT_ACCEPTANCE",
    }

    checked_flags: list[str] = []
    for spec in bench20.KERNEL_BENCH_SPECS:
        if spec.flag in large_alloc_cpu:
            eager_meta, fused_meta = bench20._build_kernel_pair(spec, torch.device("meta"))
            if spec.flag == "HALO_FUSED_DISTILLATION_DIVERGENCES":
                out_ref = bench20._extract_primary_tensor(eager_meta())
                out_fus = bench20._extract_primary_tensor(fused_meta())
                assert tuple(out_ref.shape) == (256,)
                assert tuple(out_fus.shape) == (256,)
            elif spec.flag == "HALO_FUSED_SELECTIVE_LOGPROBS":
                out_ref = bench20._extract_primary_tensor(eager_meta())
                out_fus = bench20._extract_primary_tensor(fused_meta())
                assert tuple(out_ref.shape) == (2, 256)
                assert tuple(out_fus.shape) == (2, 256)
            elif spec.flag == "HALO_FUSED_GLM5_DSA_INDEXER_SCORES":
                out_ref = bench20._extract_primary_tensor(eager_meta())
                out_fus = bench20._extract_primary_tensor(fused_meta())
                assert tuple(out_ref.shape) == (2048, 1024)
                assert tuple(out_fus.shape) == (2048, 1024)
            elif spec.flag == "HALO_FUSED_MTP_DRAFT_ACCEPTANCE":
                out_ref = bench20._extract_primary_tensor(eager_meta())
                out_fus = bench20._extract_primary_tensor(fused_meta())
                assert tuple(out_ref.shape) == (1024,)
                assert tuple(out_fus.shape) == (1024,)
            else:
                # Verify real CPU eager+fused execution of inkling2_moe_swiglu with matching signature & dtypes.
                x = torch.randn((4, 32), dtype=torch.bfloat16, requires_grad=True)
                idx = torch.argsort(torch.randn((4, 8)), dim=-1)[:, :2].contiguous()
                wts = torch.softmax(torch.randn((4, 2), dtype=torch.float32), dim=-1)
                wgu = torch.randn((8, 32, 32), dtype=torch.bfloat16) * 0.02
                wdn = torch.randn((8, 32, 16), dtype=torch.bfloat16) * 0.02
                y_ref = moe_mod.eager_inkling2_moe_swiglu(x, idx, wts, wgu, wdn, gate_softcap=7.0, up_softcap=7.0)
                y_fus = moe_mod.fused_inkling2_moe_swiglu(x, idx, wts, wgu, wdn, gate_softcap=7.0, up_softcap=7.0)
                assert y_ref.shape == y_fus.shape == (4, 32)
                assert torch.allclose(y_ref.float(), y_fus.float(), rtol=1e-3, atol=1e-3)
            checked_flags.append(spec.flag)
            continue

        eager_fn, fused_fn = bench20._build_kernel_pair(spec, torch.device("cpu"))
        t_ref = bench20._extract_primary_tensor(eager_fn())
        assert torch.isfinite(t_ref.float()).all(), f"{spec.flag} eager produced non-finite values"

        if spec.flag in triton_only_fused:
            if spec.flag == "HALO_FUSED_SHORT_CONV":
                seen_sc: list[tuple] = []

                def _spy_sc(
                    x,
                    w_static=None,
                    dyn_weight=None,
                    bias=None,
                    *,
                    seq_idx=None,
                    kernel_size,
                    residual_add=True,
                    out_scale=1.0,
                ):
                    seen_sc.append((tuple(x.shape), tuple(w_static.shape), kernel_size, residual_add))
                    return x + (w_static.sum() * 0.0)

                with patch.object(sc_mod, "triton_short_conv", side_effect=_spy_sc):
                    _, f_sc = bench20._build_kernel_pair(spec, torch.device("cpu"))
                    f_sc()
                assert seen_sc == [((2, 256, 2304), (4, 2304), 4, True)]
            elif spec.flag == "HALO_FUSED_BLOCK_FP8_QUANT":
                seen_fp8: list[tuple] = []

                def _spy_fp8(weight, block_size=128):
                    seen_fp8.append((tuple(weight.shape), block_size))
                    nbn = (weight.shape[0] + block_size - 1) // block_size
                    nbk = (weight.shape[1] + block_size - 1) // block_size
                    return torch.empty_like(weight, dtype=torch.float8_e4m3fn), torch.ones(
                        (nbn, nbk), dtype=torch.float32
                    )

                with patch.object(fp8_mod, "quantize_block_fp8_triton", side_effect=_spy_fp8):
                    _, f_fp8 = bench20._build_kernel_pair(spec, torch.device("cpu"))
                    out_fp8 = f_fp8()
                assert tuple(out_fp8.shape) == tuple(t_ref.shape)
                assert seen_fp8 == [((2048, 2048), 128)]
            else:
                is_verify = spec.flag == "HALO_FUSED_CIRCULAR_SWA_COMPILED"
                bsz, q_len = (4, 5) if is_verify else (16, 1)
                with FakeTensorMode():
                    fq = torch.empty((bsz, 24, q_len, 128), dtype=torch.bfloat16)
                    fk = torch.empty((bsz, 8, 1024, 128), dtype=torch.bfloat16)
                    fv = torch.empty((bsz, 8, 1024, 128), dtype=torch.bfloat16)
                    fout = circular_swa_decode_attn(
                        fq, fk, fv, None, None, 1024 - q_len, None, 128**-0.5, valid_len=1024, is_linear=True
                    )
                assert tuple(fout.shape) == tuple(t_ref.shape)
                assert fout.dtype == t_ref.dtype
        else:
            t_fus = bench20._extract_primary_tensor(fused_fn())
            assert tuple(t_fus.shape) == tuple(t_ref.shape)
            assert t_fus.dtype == t_ref.dtype
            max_abs, rel_l2 = bench20._tensor_pair_metrics(
                t_fus, t_ref, sort_last_dim=spec.flag in bench20._UNORDERED_TOPK_PARITY_FLAGS
            )
            assert max_abs <= spec.parity_atol or rel_l2 <= spec.parity_rtol

        checked_flags.append(spec.flag)

    assert len(checked_flags) == 26
    assert set(bench20._UNORDERED_TOPK_PARITY_FLAGS) == {
        "HALO_FUSED_TOPK_ROUTER",
        "HALO_FUSED_EP_GROUP_LIMITED_TOPK",
    }
    w_ref = torch.tensor([[0.45, 0.30, 0.15, 0.10], [0.50, 0.25, 0.15, 0.10]])
    w_perm = torch.tensor([[0.15, 0.45, 0.10, 0.30], [0.10, 0.50, 0.25, 0.15]])
    raw_max, _ = bench20._tensor_pair_metrics(w_perm, w_ref, sort_last_dim=False)
    sorted_max, sorted_rel = bench20._tensor_pair_metrics(w_perm, w_ref, sort_last_dim=True)
    assert raw_max > 0.1
    assert sorted_max == 0.0 and sorted_rel == 0.0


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
    assert fp_contract["default_on_count"] == 26
    assert fp_contract["all_promoted_0_enabled_count"] == 0
    assert fp_contract["all_promoted_1_enabled_count"] == 27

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


def test_environments_conftest_and_registry_import_without_ray() -> None:
    """Verify tests/cpu/environments/conftest.py and halo.environments.registry work with ray, mcp, and ddgs absent."""
    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)

    probe_conftest = (
        "import sys\n"
        "sys.modules['ray'] = None\n"
        "sys.modules['mcp'] = None\n"
        "sys.modules['ddgs'] = None\n"
        "import tests.cpu.environments.conftest as cf\n"
        "assert hasattr(cf, 'isolated_registry')\n"
        "assert 'halo.environments.registry' not in sys.modules\n"
        "import halo.environments.registry as reg\n"
        "assert 'kernelforge' in reg.get_registered_environments()\n"
        "try:\n"
        "    reg.build_environment('mcp', {})\n"
        "except ImportError as exc:\n"
        "    assert 'mcp' in str(exc).lower()\n"
        "else:\n"
        "    raise AssertionError('expected ImportError when building mcp without mcp package')\n"
        "import halo.environments.tools.web_search as ws\n"
        "try:\n"
        "    ws._search_duckduckgo('halo', 1)\n"
        "except ImportError as exc:\n"
        "    assert 'ddgs' in str(exc).lower()\n"
        "else:\n"
        "    raise AssertionError('expected ImportError when calling duckduckgo search without ddgs package')\n"
        "print('CONFTEST_AND_REGISTRY_NO_RAY_MCP_DDGS_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_conftest],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "CONFTEST_AND_REGISTRY_NO_RAY_MCP_DDGS_OK" in proc.stdout

    probe_pickle_fallback = (
        "import pickle, sys; sys.modules['ray'] = None; sys.modules['cloudpickle'] = None; "
        "sys.modules['mcp'] = None; sys.modules['ddgs'] = None; "
        "import halo.environments.registry as reg; "
        "assert reg.cloudpickle is pickle; "
        "assert 'kernelforge' in reg.get_registered_environments(); "
        "print('PICKLE_FALLBACK_OK')"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", probe_pickle_fallback],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, f"stdout={proc2.stdout}\nstderr={proc2.stderr}"
    assert "PICKLE_FALLBACK_OK" in proc2.stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
