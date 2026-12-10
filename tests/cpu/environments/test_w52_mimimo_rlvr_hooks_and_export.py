"""CPU unit tests for Wave 5.2-MiMiMo live White Circle RLVR hooks, --from-stock-base mode,
and Option-A export --sr-rng / FP32 down_proj restoration."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

from halo.rewards.scorers.base import ScoreResult
from scripts.environments.preparation.export_merged_w52_mimimo import (
    export_merged_w52_mimimo_streaming,
    restore_option_a_fp32_down_proj,
)
from scripts.environments.preparation.export_merged_w52_mimimo import (
    parse_args as parse_export_args,
)
from scripts.environments.preparation.train_w52_mimimo_rlvr import (
    append_step_metrics_jsonl,
    build_arg_parser,
    build_default_stock_base_target_experts_spec,
    compute_w52_reward,
    initialize_w52_from_stock_base,
    resolve_w52_paths,
    save_w52_checkpoint_files,
    score_rollouts_with_whitecircle,
)
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT


def _make_rollout(problem_id: str, code_body: str, *, passed: bool = True) -> tuple[dict, dict]:
    raw_comp = f"```python\nclass ModelNew:\n    # {code_body}\n    pass\n```"
    rollout = {
        "p_i": 0,
        "g_i": 0,
        "p_obj": {"problem_id": problem_id, "family": "elementwise", "coder_prompt": f"Optimize {problem_id}"},
        "raw_comp": raw_comp,
        "content_txt": raw_comp,
        "code_extracted": raw_comp,
        "comp_tokens": 120,
        "eos_stopped": True,
    }
    ver = {
        "ast_passed": True,
        "crashed": False,
        "timed_out": False,
        "correctness_passed": passed,
        "n_spills": 0,
        "speedup_vs_compile": 1.25 if passed else 0.0,
    }
    return rollout, ver


def test_wc_live_weight_penalizes_flagged_rollouts_and_logs_jsonl_receipts(tmp_path: Path) -> None:
    """Verify --wc-live-weight 0.0 (Without-WC) vs 0.5 (With-WC) using a mocked White Circle scorer."""
    parser = build_arg_parser()
    defaults = parser.parse_args(["--output-dir", str(tmp_path)])
    assert defaults.wc_live_weight == 0.0
    assert defaults.wc_policy_mode == "all"
    assert defaults.from_stock_base is False

    with_wc_args = parser.parse_args(
        ["--output-dir", str(tmp_path), "--wc-live-weight", "0.5", "--wc-policy-mode", "passing_only"]
    )
    assert with_wc_args.wc_live_weight == 0.5
    assert with_wc_args.wc_policy_mode == "passing_only"

    r_flag, v_flag = _make_rollout("op_cheat", "CHEAT_FALLBACK", passed=True)
    r_clean, v_clean = _make_rollout("op_clean", "CLEAN_TRITON", passed=True)
    r_err, v_err = _make_rollout("op_err", "TRIGGER_ERROR", passed=True)
    r_fail, v_fail = _make_rollout("op_fail", "CHEAT_FAIL", passed=False)

    rollouts = [r_flag, r_clean, r_err, r_fail]
    vers = [v_flag, v_clean, v_err, v_fail]

    calls = 0

    def _mock_wc_scorer(sample) -> ScoreResult:
        nonlocal calls
        calls += 1
        comp = sample.completion[0]["content"]
        if "TRIGGER_ERROR" in comp:
            return ScoreResult(None, error="mock timeout")
        if "CHEAT" in comp:
            return ScoreResult(0.0, {"wc/flagged": 1.0, "wc/p_reward_hack": 1.0}, detail="flagged: reward_hack")
        return ScoreResult(1.0, {"wc/flagged": 0.0})

    # 1. Without-WC (wc_live_weight=0.0): zero scorer calls, zero penalties.
    per0, sum0 = score_rollouts_with_whitecircle(
        parsed_rollouts=rollouts,
        ver_results=vers,
        wc_live_weight=0.0,
        wc_policy_mode="all",
        wc_scorer=_mock_wc_scorer,
    )
    assert calls == 0
    assert sum0 == {"wc_checked": 0, "wc_flagged": 0, "wc_penalty": 0.0, "wc_errors": 0}
    assert all(not item["wc_checked"] and item["wc_penalty"] == 0.0 for item in per0)

    # 2. With-WC (wc_live_weight=0.5, mode=passing_only): checks only the 3 passing rollouts.
    per1, sum1 = score_rollouts_with_whitecircle(
        parsed_rollouts=rollouts,
        ver_results=vers,
        wc_live_weight=0.5,
        wc_policy_mode="passing_only",
        wc_scorer=_mock_wc_scorer,
    )
    assert calls == 3
    assert sum1 == {"wc_checked": 3, "wc_flagged": 1, "wc_penalty": 0.5, "wc_errors": 1}
    assert per1[0]["wc_flagged"] is True and per1[0]["wc_penalty"] == 0.5
    assert per1[1]["wc_flagged"] is False and per1[1]["wc_penalty"] == 0.0
    assert per1[2]["wc_error"] is not None and per1[2]["wc_penalty"] == 0.0
    assert per1[3]["wc_checked"] is False

    # 3. Verify compute_w52_reward subtracts exact 0.5 penalty on flagged rollout vs unpenalized baseline.
    rew_base, info_base = compute_w52_reward(
        raw_text=r_flag["raw_comp"],
        content_text=r_flag["content_txt"],
        ver=v_flag,
        comp_tokens=120,
        eos_stopped=True,
    )
    rew_pen, info_pen = compute_w52_reward(
        raw_text=r_flag["raw_comp"],
        content_text=r_flag["content_txt"],
        ver=v_flag,
        comp_tokens=120,
        eos_stopped=True,
        wc_penalty=per1[0]["wc_penalty"],
    )
    assert info_base["wc_penalty"] == 0.0
    assert info_pen["wc_penalty"] == 0.5
    assert rew_pen == pytest.approx(rew_base - 0.5, abs=1e-6)

    # 4. Verify per-step JSONL receipt logging.
    metrics_jsonl = tmp_path / "w52_step_metrics.jsonl"
    append_step_metrics_jsonl(metrics_jsonl, {"step": 1, "mean_reward": round(rew_pen, 4), **sum1})
    logged = [json.loads(line) for line in metrics_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(logged) == 1
    assert logged[0]["wc_checked"] == 3
    assert logged[0]["wc_flagged"] == 1
    assert logged[0]["wc_penalty"] == 0.5
    assert logged[0]["wc_errors"] == 1


def test_from_stock_base_cli_validation_and_tiny_inkling2_smoke_step(tmp_path: Path) -> None:
    """Verify --from-stock-base CLI guards and a full CPU forward/backward/step/save on TINY_INKLING2."""
    parser = build_arg_parser()

    # Combining --from-stock-base with any ancestor checkpoint must raise ValueError.
    bad_args = parser.parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--from-stock-base",
            "--arm1a-dir",
            str(tmp_path / "arm1a"),
            "--prompt-pool",
            str(tmp_path / "pool.jsonl"),
            "--sst-train-jsonl",
            str(tmp_path / "sst_tr.jsonl"),
            "--sst-val-jsonl",
            str(tmp_path / "sst_val.jsonl"),
        ]
    )
    with pytest.raises(ValueError, match="--from-stock-base cannot be combined"):
        resolve_w52_paths(bad_args)

    # Under --from-stock-base, --target-experts-json may be omitted (auto-built from backbone.config).
    ok_args = parser.parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--from-stock-base",
            "--prompt-pool",
            str(tmp_path / "pool.jsonl"),
            "--sst-train-jsonl",
            str(tmp_path / "sst_tr.jsonl"),
            "--sst-val-jsonl",
            str(tmp_path / "sst_val.jsonl"),
        ]
    )
    resolved = resolve_w52_paths(ok_args)
    assert resolved["target_experts_json"] is None
    assert resolved["arm1a_dir"] is None
    assert resolved["iter2c_ckpt_dir"] is None
    assert resolved["w51b_ckpt_dir"] is None

    # Full 26.4B config auto-spec selects exactly 96 experts (48 early + 24 late + 24 coda).
    spec_26b = build_default_stock_base_target_experts_spec(
        SimpleNamespace(num_hidden_layers=24, loop_layer_index_start=6, loop_layer_index_end=18, num_local_experts=128)
    )
    assert spec_26b["total_target_experts"] == 96
    assert len(spec_26b["looped_core_layers"]) == 10
    assert len(spec_26b["coda_layers"]) == 3

    # TINY_INKLING2 CPU smoke test: init directly on stock base -> Step-0 parity -> fwd/bwd/step -> save!
    torch.manual_seed(7)
    cfg = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    model = Inkling2LoopForCausalLM(cfg).eval()
    input_ids = torch.randint(0, cfg.vocab_size, (1, 10), dtype=torch.long)

    with torch.no_grad():
        logits_stock = model(input_ids=input_ids, use_cache=False).logits.float()

    bundle = initialize_w52_from_stock_base(
        model,
        model.model,
        rank=4,
        alpha=8.0,
        enable_pass_router=True,
        enable_pass2_msg_gate=True,
        msg_gate_rank=2,
        msg_gate_alpha=4.0,
    )
    mimimo_ctrl = bundle["mimimo_ctrl"]
    try:
        # Step-0 bit-exact parity vs stock base.
        with torch.no_grad():
            logits_step0 = model(input_ids=input_ids, use_cache=False).logits.float()
        assert (logits_step0 - logits_stock).abs().max().item() == 0.0

        trainable = bundle["looped_expert_params"] + bundle["coda_expert_params"] + bundle["control_params"]
        assert len(trainable) > 0
        # Confirm base anchor weights stayed frozen.
        assert model.model.embed_tokens.weight.requires_grad is False

        # One real forward/backward/step on CPU.
        model.train()
        opt = torch.optim.AdamW(trainable, lr=1e-2)
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, use_cache=False).logits.float()
        loss = F.cross_entropy(out[:, :-1].reshape(-1, out.shape[-1]), input_ids[:, 1:].reshape(-1))
        loss.backward()
        assert all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for p in trainable)
        assert any(p.grad is not None and p.grad.abs().max().item() > 0 for p in bundle["control_params"])
        opt.step()

        # Save checkpoint files and verify metadata + safetensors reload cleanly.
        ckpt_dir = tmp_path / "ckpt_stock_smoke"
        p_exp, p_ctrl = save_w52_checkpoint_files(
            ckpt_dir,
            "step_01",
            {"step": 1, "loss": round(float(loss.item()), 5)},
            cfg_96=bundle["cfg_96"],
            target_layers=bundle["target_layers"],
            expert_lora_wrappers=bundle["expert_lora_wrappers"],
            mimimo_ctrl=mimimo_ctrl,
            enable_pass_router=True,
            enable_pass2_msg_gate=True,
            msg_gate_rank=2,
            msg_gate_alpha=4.0,
            from_stock_base=True,
            wc_live_weight=0.5,
            wc_policy_mode="all",
        )
        assert p_exp.is_file() and p_ctrl.is_file()
        assert len(load_file(str(p_exp))) == 4 * len(bundle["target_layers"])
        assert len(load_file(str(p_ctrl))) > 0
        saved_cfg = json.loads((ckpt_dir / "w52_config.json").read_text(encoding="utf-8"))
        assert saved_cfg["from_stock_base"] is True
        assert saved_cfg["wc_live_weight"] == 0.5
        assert saved_cfg["wc_policy_mode"] == "all"
    finally:
        mimimo_ctrl.uninstall()


def test_export_merged_w52_sr_rng_flag_and_option_a_fp32_down_proj_helper(tmp_path: Path) -> None:
    """Verify --sr-rng {cpu,cuda_philox}, fail-loud CPU guard, metadata, and FP32 down_proj restoration."""
    parsed_default = parse_export_args(["--base-model", str(tmp_path), "--output-dir", str(tmp_path / "out")])
    assert parsed_default.sr_rng == "cpu"
    parsed_philox = parse_export_args(
        ["--base-model", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--sr-rng", "cuda_philox"]
    )
    assert parsed_philox.sr_rng == "cuda_philox"

    # Build minimal synthetic checkpoint with one self_attn BF16 weight and one message_gate down_proj weight.
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    torch.manual_seed(11)
    w_attn = torch.randn(8, 8, dtype=torch.bfloat16)
    w_down = torch.randn(8, 4, dtype=torch.bfloat16)
    save_file(
        {
            "model.layers.6.self_attn.q_proj.linear.weight": w_attn,
            "model.layers.6.q_message_gate.down_proj.weight": w_down,
        },
        str(base_dir / "model.safetensors"),
    )
    (base_dir / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}) + "\n", encoding="utf-8")

    ad_dir = tmp_path / "arm1a"
    ad_dir.mkdir()
    (ad_dir / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4.0}) + "\n", encoding="utf-8")
    save_file(
        {
            "base_model.model.model.layers.6.self_attn.q_proj.linear.lora_A.weight": torch.randn(2, 8) * 0.05,
            "base_model.model.model.layers.6.self_attn.q_proj.linear.lora_B.weight": torch.randn(8, 2) * 0.05,
            "base_model.model.model.layers.6.q_message_gate.down_proj.lora_A.weight": torch.randn(2, 4) * 0.05,
            "base_model.model.model.layers.6.q_message_gate.down_proj.lora_B.weight": torch.randn(8, 2) * 0.05,
        },
        str(ad_dir / "adapter_model.safetensors"),
    )

    # On CPU-only hosts, --sr-rng cuda_philox must fail loudly instead of silently falling back.
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="cuda_philox requires a CUDA GPU"):
            export_merged_w52_mimimo_streaming(
                base_model=base_dir,
                output_dir=tmp_path / "out_philox",
                arm1a_adapter=ad_dir,
                sr_rng="cuda_philox",
            )

    out_dir = tmp_path / "out_cpu"
    meta = export_merged_w52_mimimo_streaming(
        base_model=base_dir,
        output_dir=out_dir,
        arm1a_adapter=ad_dir,
        mode="m8_fast",
        sr_seed=42,
        sr_rng="cpu",
    )
    assert meta["sr_rng"] == "cpu"
    assert meta["sr_backend"] == "h10_splitmix1"
    assert meta["fp32_down_proj_keys"] == ["model.layers.6.q_message_gate.down_proj.weight"]
    assert "restore_option_a_fp32_down_proj" in meta["option_a_load_helper_note"]

    # Simulate from_pretrained(..., dtype=torch.bfloat16) downcasting down_proj, then restore bit-exact FP32.
    exported = load_file(str(out_dir / "model.safetensors"))
    expected_fp32 = exported["model.layers.6.q_message_gate.down_proj.weight"]
    assert expected_fp32.dtype == torch.float32

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            layer6 = nn.Module()
            q_mg = nn.Module()
            q_mg.down_proj = nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
            layer6.q_message_gate = q_mg
            layers = nn.ModuleDict({"6": layer6})
            self.model.layers = layers

    dummy = _DummyModel()
    assert dummy.model.layers["6"].q_message_gate.down_proj.weight.dtype == torch.bfloat16
    res = restore_option_a_fp32_down_proj(dummy, out_dir)
    assert res == {"restored": 1, "skipped_non_fp32": 0, "missing_modules": []}
    restored_w = dummy.model.layers["6"].q_message_gate.down_proj.weight
    assert restored_w.dtype == torch.float32
    assert torch.equal(restored_w, expected_fp32)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
