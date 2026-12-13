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
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
)

from halo.environments.tasks.kernelforge.option_a_loader import restore_option_a_fp32_down_proj
from halo.rewards.scorers.base import ScoreResult
from scripts.environments.preparation.export_merged_w52_mimimo import (
    _export_quantized_base_via_transformers,
    export_merged_w52_mimimo_streaming,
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
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, tiny_inkling2_loop_config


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


def test_restore_option_a_fp32_down_proj_thinkingmachines_save_pretrained_keys(tmp_path: Path) -> None:
    """Verify restore_option_a_fp32_down_proj restores 100% of raw ThinkingMachines
    ``model.llm.layers.*.controllers.*.down_weight`` keys on an ``Inkling2LoopForConditionalGeneration``
    checkpoint saved via ``save_pretrained`` and reloaded with ``dtype=torch.bfloat16``."""
    torch.manual_seed(17)
    vlm = Inkling2LoopForConditionalGeneration(tiny_inkling2_loop_config()).to(torch.bfloat16)

    # First verify a BF16-only save_pretrained checkpoint skips all non-FP32 down_weight tensors.
    bf16_dir = tmp_path / "bf16_vlm"
    vlm.save_pretrained(str(bf16_dir))
    reloaded_bf16 = AutoModelForImageTextToText.from_pretrained(str(bf16_dir), dtype=torch.bfloat16)
    res_bf16 = restore_option_a_fp32_down_proj(reloaded_bf16, bf16_dir)
    assert res_bf16 == {"restored": 0, "skipped_non_fp32": 16, "missing_modules": []}

    # Upcast all 16 (4 looped layers x 4 controllers) down_proj weights to distinct FP32 values and save.
    expected_by_mod: dict[str, torch.Tensor] = {}
    for mod_name, mod in vlm.named_modules():
        if "_message_gate" in mod_name and mod_name.endswith(".down_proj"):
            # Perturb low FP32 mantissa bits that BF16 truncation would destroy.
            w_f32 = mod.weight.detach().float() + 1.234567e-4
            mod.weight = nn.Parameter(w_f32, requires_grad=False)
            expected_by_mod[mod_name] = w_f32.clone()
    assert len(expected_by_mod) == 16

    fp32_dir = tmp_path / "option_a_vlm"
    vlm.save_pretrained(str(fp32_dir))
    with safe_open(str(fp32_dir / "model.safetensors"), framework="pt") as reader:
        tm_keys = [k for k in reader.keys() if ".controllers." in k and k.endswith(".down_weight")]  # noqa: SIM118
        assert len(tm_keys) == 16
        assert all(reader.get_slice(k).get_dtype() == "F32" for k in tm_keys)

    # Reload via AutoModelForImageTextToText(..., dtype=torch.bfloat16): upstream downcasts down_proj to BF16.
    reloaded = AutoModelForImageTextToText.from_pretrained(str(fp32_dir), dtype=torch.bfloat16)
    for mod_name in expected_by_mod:
        mod = dict(reloaded.named_modules())[mod_name]
        assert mod.weight.dtype == torch.bfloat16

    res = restore_option_a_fp32_down_proj(reloaded, fp32_dir)
    assert res == {"restored": 16, "skipped_non_fp32": 0, "missing_modules": []}
    reloaded_mods = dict(reloaded.named_modules())
    for mod_name, expected_w in expected_by_mod.items():
        actual_w = reloaded_mods[mod_name].weight
        assert actual_w.dtype == torch.float32
        assert torch.equal(actual_w, expected_w)


def test_export_quantized_base_via_transformers_uses_i2t_and_propagates_sr_rng(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _export_quantized_base_via_transformers loads with AutoModelForImageTextToText
    (with AutoModelForCausalLM fallback) and propagates sr_rng into merge_peft_model_m8_fast."""
    import peft  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    import scripts.environments.preparation.merge_m8_fast as m8_mod  # noqa: PLC0415

    calls: dict[str, list[dict]] = {"i2t": [], "clm": [], "peft": [], "merge": []}

    class _FakeModel:
        def save_pretrained(self, save_dir: str, **kwargs) -> None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            (Path(save_dir) / "config.json").write_text('{"model_type": "inkling2_loop"}\n', encoding="utf-8")

    def _fake_i2t_load(path: str, **kwargs):
        calls["i2t"].append({"path": path, **kwargs})
        if "fallback_clm" in path:
            raise ValueError("Unrecognized configuration class for AutoModelForImageTextToText")
        return _FakeModel()

    def _fake_clm_load(path: str, **kwargs):
        calls["clm"].append({"path": path, **kwargs})
        return _FakeModel()

    def _fake_peft_load(model, adapter_dir: str, **kwargs):
        calls["peft"].append({"adapter_dir": adapter_dir})
        return model

    def _fake_merge(peft_model, *, mode: str, sr_seed: int, sr_rng: str = "cpu", **kwargs):
        calls["merge"].append({"mode": mode, "sr_seed": sr_seed, "sr_rng": sr_rng})
        return peft_model, {"mode": mode, "sr_seed": sr_seed, "sr_rng": sr_rng}

    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", staticmethod(_fake_i2t_load))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(_fake_clm_load))
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", staticmethod(_fake_peft_load))
    monkeypatch.setattr(m8_mod, "merge_peft_model_m8_fast", _fake_merge)

    base_vlm = tmp_path / "base_vlm"
    base_vlm.mkdir()
    ad_dir = tmp_path / "arm1a"
    ad_dir.mkdir()

    # 1. Standard Inkling2LoopConfig path: AutoModelForImageTextToText + sr_rng="cuda_philox" propagated!
    meta_philox = _export_quantized_base_via_transformers(
        base_dir=base_vlm,
        base_model_label=str(base_vlm),
        out_dir=tmp_path / "out_vlm",
        arm1a_adapter=ad_dir,
        expert_lora_paths=None,
        mimimo_control_plane_path=None,
        theseus_draft_path=None,
        mode="m8_fast",
        expert_lora_merge_mode="bf16_rtn",
        sr_seed=123,
        sr_rng="cuda_philox",
        max_shard_bytes=4_500_000_000,
    )
    assert len(calls["i2t"]) == 1
    assert len(calls["clm"]) == 0
    assert calls["merge"][-1] == {"mode": "m8_fast", "sr_seed": 123, "sr_rng": "cuda_philox"}
    assert meta_philox["sr_rng"] == "cuda_philox"
    assert meta_philox["sr_backend"] == "cuda_philox"
    assert meta_philox["arm1a_merge_stats"]["sr_rng"] == "cuda_philox"

    # 2. Text-only CausalLM fallback path: AutoModelForImageTextToText raises ValueError -> AutoModelForCausalLM.
    base_clm = tmp_path / "fallback_clm"
    base_clm.mkdir()
    meta_cpu = _export_quantized_base_via_transformers(
        base_dir=base_clm,
        base_model_label=str(base_clm),
        out_dir=tmp_path / "out_clm",
        arm1a_adapter=ad_dir,
        expert_lora_paths=None,
        mimimo_control_plane_path=None,
        theseus_draft_path=None,
        mode="m8_fast",
        expert_lora_merge_mode="bf16_rtn",
        sr_seed=42,
        sr_rng="cpu",
        max_shard_bytes=4_500_000_000,
    )
    assert len(calls["i2t"]) == 2
    assert len(calls["clm"]) == 1
    assert calls["merge"][-1] == {"mode": "m8_fast", "sr_seed": 42, "sr_rng": "cpu"}
    assert meta_cpu["sr_rng"] == "cpu"
    assert meta_cpu["sr_backend"] == "h10_splitmix1"

    # 3. Direct merge_peft_model_m8_fast sr_rng validation on CPU-only host.
    monkeypatch.undo()
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="cuda_philox requires a CUDA GPU"):
            m8_mod.merge_peft_model_m8_fast(nn.Linear(4, 4), sr_rng="cuda_philox")
    with pytest.raises(ValueError, match="Unsupported sr_rng"):
        m8_mod.merge_peft_model_m8_fast(nn.Linear(4, 4), sr_rng="bogus_rng")


def test_192e_option_a_export_roundtrip_and_loader_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full CPU Option-A roundtrip matching the real 192E schema:
    13 target layers (7..11, 13..20 incl. coda 18..20), rank=32, alpha=64.0,
    52-key expert_lora_model.safetensors, 222-key mimimo_control_model.safetensors,
    48/48 FP32 down_proj + 96/96 native FP32 loop gates, 0-byte SHA-256 drift on all
    2,880/3,072 non-target experts, HF Hub repo-ID resolution, Philox guard, and dynamic 192exp naming.
    """
    from halo.environments.tasks.kernelforge.mimimo_control_plane import (  # noqa: PLC0415
        parse_mimimo_control_state_dict,
    )
    from halo.environments.tasks.kernelforge.sparse_expert_lora import (  # noqa: PLC0415
        resolve_expert_lora_files,
        tensor_sha256,
    )
    from scripts.environments.preparation.train_w52_mimimo_rlvr import (  # noqa: PLC0415
        resolve_total_target_experts,
        resolve_w52_expert_ckpt_path,
    )

    torch.manual_seed(192)
    num_layers = 24
    num_experts = 128
    hidden_dim = 8
    inter_dim = 4
    rank = 32
    alpha = 64.0
    scaling = alpha / rank

    # Exact 13-layer 192E layout (10 looped + 3 coda = 192 experts)
    per_layer_counts = {
        7: 14,
        8: 16,
        9: 13,
        10: 16,
        11: 16,
        13: 16,
        14: 13,
        15: 16,
        16: 14,
        17: 13,
        18: 15,
        19: 15,
        20: 15,
    }
    assert sum(per_layer_counts.values()) == 192
    target_layers = sorted(per_layer_counts.keys())
    layer_to_experts = {li: list(range(cnt)) for li, cnt in per_layer_counts.items()}

    # 1. Build synthetic 24-layer Option-A base checkpoint with 48 FP32 down_proj, 96 FP32 loop gates, and 24*128 experts.
    base_dir = tmp_path / "base_24l_128e"
    base_dir.mkdir()
    base_sd: dict[str, torch.Tensor] = {}
    orig_expert_gu: dict[int, torch.Tensor] = {}
    orig_expert_dn: dict[int, torch.Tensor] = {}
    expected_fp32_down: dict[str, torch.Tensor] = {}

    for li in range(num_layers):
        gu = torch.randn((num_experts, 2 * inter_dim, hidden_dim), dtype=torch.bfloat16)
        dn = torch.randn((num_experts, hidden_dim, inter_dim), dtype=torch.bfloat16)
        base_sd[f"model.layers.{li}.mlp.experts.gate_up_proj"] = gu
        base_sd[f"model.layers.{li}.mlp.experts.down_proj"] = dn
        orig_expert_gu[li] = gu.clone()
        orig_expert_dn[li] = dn.clone()
        if 6 <= li < 18:
            for ctrl_attr in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                dp_key = f"model.layers.{li}.{ctrl_attr}.down_proj.weight"
                dp_t = torch.randn((hidden_dim, 4), dtype=torch.float32) + 1.234567e-4
                base_sd[dp_key] = dp_t
                expected_fp32_down[dp_key] = dp_t.clone()
                base_sd[f"model.layers.{li}.{ctrl_attr}.forget_gate_proj.weight"] = torch.randn(
                    (4, hidden_dim), dtype=torch.float32
                )
                base_sd[f"model.layers.{li}.{ctrl_attr}.message_gate_proj.weight"] = torch.randn(
                    (4, hidden_dim), dtype=torch.float32
                )

    assert len(expected_fp32_down) == 48
    save_file(base_sd, str(base_dir / "model.safetensors"))
    (base_dir / "config.json").write_text(
        json.dumps({"model_type": "inkling2_loop", "num_hidden_layers": num_layers}) + "\n", encoding="utf-8"
    )

    # 2. Build 192E 52-key expert LoRA + 222-key mimimo_control_model sidecar in one checkpoint dir.
    ckpt_192_dir = tmp_path / "stage3_192e_ckpt"
    ckpt_192_dir.mkdir()
    exp_sd: dict[str, torch.Tensor] = {}
    for li in target_layers:
        n_e = per_layer_counts[li]
        exp_sd[f"layer_{li:02d}.lora_A_gu"] = torch.randn((n_e, rank, hidden_dim), dtype=torch.float32) * 0.02
        exp_sd[f"layer_{li:02d}.lora_B_gu"] = torch.randn((n_e, 2 * inter_dim, rank), dtype=torch.float32) * 0.02
        exp_sd[f"layer_{li:02d}.lora_A_dn"] = torch.randn((n_e, rank, inter_dim), dtype=torch.float32) * 0.02
        exp_sd[f"layer_{li:02d}.lora_B_dn"] = torch.randn((n_e, hidden_dim, rank), dtype=torch.float32) * 0.02
    assert len(exp_sd) == 52
    save_file(exp_sd, str(ckpt_192_dir / "w52_192exp_step_005.safetensors"))
    (ckpt_192_dir / "expert_lora_config.json").write_text(
        json.dumps(
            {
                "target_layers": target_layers,
                "looped_core_layers": [li for li in target_layers if li < 18],
                "coda_layers": [18, 19, 20],
                "layer_to_experts": {str(k): v for k, v in layer_to_experts.items()},
                "total_target_experts": 192,
                "rank": rank,
                "lora_alpha": alpha,
                "scaling": scaling,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Build exact 222-key mimimo_control_model.safetensors (30 router keys + 192 pass2_msg_gate keys).
    ctrl_sd: dict[str, torch.Tensor] = {}
    for li in [li for li in target_layers if li < 18]:
        n_e = per_layer_counts[li]
        ctrl_sd[f"pass_router.{li}.delta_w"] = torch.zeros((3, n_e, hidden_dim), dtype=torch.float32)
        ctrl_sd[f"pass_router.{li}.delta_b"] = torch.zeros((3, n_e), dtype=torch.float32)
        ctrl_sd[f"pass_router.{li}.target_idx_tensor"] = torch.tensor(layer_to_experts[li], dtype=torch.long)
    for li in range(6, 18):
        for g_attr in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            for proj_name in ("forget_gate_proj", "message_gate_proj"):
                ctrl_sd[f"pass2_msg_gate.deltas.L{li:02d}__{g_attr}__{proj_name}.lora_A"] = (
                    torch.randn((8, hidden_dim), dtype=torch.float32) * 0.01
                )
                ctrl_sd[f"pass2_msg_gate.deltas.L{li:02d}__{g_attr}__{proj_name}.lora_B"] = torch.zeros(
                    (4, 8), dtype=torch.float32
                )
    assert len(ctrl_sd) == 222
    parsed_ctrl = parse_mimimo_control_state_dict(ctrl_sd)
    assert parsed_ctrl["total_keys"] == 222
    assert parsed_ctrl["total_router_experts"] == 147
    save_file(ctrl_sd, str(ckpt_192_dir / "mimimo_control_model.safetensors"))
    # Also place a w52_control + theseus sidecar in same dir to verify resolve_expert_lora_files ignores sidecars!
    save_file(ctrl_sd, str(ckpt_192_dir / "w52_control_step_005.safetensors"))
    save_file({"dummy": torch.zeros(1)}, str(ckpt_192_dir / "theseus2_draft.safetensors"))

    resolved_w, resolved_c = resolve_expert_lora_files(ckpt_192_dir)
    assert resolved_w.name == "w52_192exp_step_005.safetensors"
    assert resolved_c.name == "expert_lora_config.json"

    # 3. Run full streaming Option-A 192E export on CPU.
    out_dir = tmp_path / "exported_192e_option_a"
    meta = export_merged_w52_mimimo_streaming(
        base_model=base_dir,
        output_dir=out_dir,
        arm1a_adapter=None,
        expert_lora_paths=[ckpt_192_dir],
        mimimo_control_plane_path=ckpt_192_dir,
        mode="m8_fast",
        expert_lora_merge_mode="bf16_rtn",
        sr_rng="cpu",
    )
    assert meta["down_proj_fp32_count"] == 48
    assert meta["native_loop_gates_fp32_count"] == 96
    assert meta["total_loop_gates_fp32_count"] == 144
    assert meta["expert_slices_folded"] == 192
    assert meta["expert_tensors_folded"] == 26
    assert meta["expert_nontarget_sha256_status"] == "PASS_ZERO_DRIFT"
    assert (out_dir / "mimimo_control_model.safetensors").is_file()

    # 4. Verify 0-byte SHA-256 drift on ALL 2,880/3,072 non-target experts and real delta on all 192 target experts.
    exported = load_file(str(out_dir / "model.safetensors"))
    untouched_checked = 0
    touched_checked = 0
    for li in range(num_layers):
        t_set = set(layer_to_experts.get(li, []))
        non_t = [e for e in range(num_experts) if e not in t_set]
        exp_gu = exported[f"model.layers.{li}.mlp.experts.gate_up_proj"]
        exp_dn = exported[f"model.layers.{li}.mlp.experts.down_proj"]
        assert tensor_sha256(exp_gu[non_t]) == tensor_sha256(orig_expert_gu[li][non_t])
        assert tensor_sha256(exp_dn[non_t]) == tensor_sha256(orig_expert_dn[li][non_t])
        untouched_checked += len(non_t)
        for e_id in sorted(t_set):
            assert not torch.equal(exp_gu[e_id], orig_expert_gu[li][e_id])
            assert not torch.equal(exp_dn[e_id], orig_expert_dn[li][e_id])
            touched_checked += 1
    assert untouched_checked == 2880
    assert touched_checked == 192

    # 5. Verify 48/48 FP32 down_proj restoration via both local dir AND mocked HF Hub repo ID!
    class _Dummy24LayerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            layers = nn.ModuleDict()
            for li in range(6, 18):
                layer = nn.Module()
                for ctrl_attr in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                    mg = nn.Module()
                    mg.down_proj = nn.Linear(4, hidden_dim, bias=False, dtype=torch.bfloat16)
                    setattr(layer, ctrl_attr, mg)
                layers[str(li)] = layer
            self.model.layers = layers

    dummy_local = _Dummy24LayerModel()
    res_local = restore_option_a_fp32_down_proj(dummy_local, out_dir, expected_count=48)
    assert res_local == {"restored": 48, "skipped_non_fp32": 0, "missing_modules": []}
    for li in range(6, 18):
        for ctrl_attr in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            w_restored = getattr(dummy_local.model.layers[str(li)], ctrl_attr).down_proj.weight
            assert w_restored.dtype == torch.float32
            assert torch.equal(w_restored, expected_fp32_down[f"model.layers.{li}.{ctrl_attr}.down_proj.weight"])

    # Mock HF Hub repo ID resolution
    import huggingface_hub  # noqa: PLC0415

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id, **kwargs: str(out_dir))
    dummy_hub = _Dummy24LayerModel()
    res_hub = restore_option_a_fp32_down_proj(dummy_hub, "org/inkling2-192e-option-a", expected_count=48)
    assert res_hub["restored"] == 48

    with pytest.raises(RuntimeError, match="Expected 49 FP32"):
        restore_option_a_fp32_down_proj(dummy_hub, out_dir, expected_count=49)

    # 6. Verify CAV-SPLITMIX1-POSTHOC guard on Philox-marked Arm 1A adapter.
    philox_ad = tmp_path / "arm1a_philox"
    philox_ad.mkdir()
    (philox_ad / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4.0, "sr_rng": "cuda_philox"}) + "\n", encoding="utf-8"
    )
    save_file({}, str(philox_ad / "adapter_model.safetensors"))
    with pytest.raises(RuntimeError, match="CAV-SPLITMIX1-POSTHOC"):
        export_merged_w52_mimimo_streaming(
            base_model=base_dir,
            output_dir=tmp_path / "out_guarded",
            arm1a_adapter=philox_ad,
            mode="m8_fast",
            sr_rng="cpu",
        )

    # 7. Verify dynamic 192exp filename helper and legacy 96exp fallback in train_w52_mimimo_rlvr.
    assert resolve_total_target_experts({"total_target_experts": 192}) == 192
    resume_dir = tmp_path / "resume_legacy"
    resume_dir.mkdir()
    legacy_path = resume_dir / "w52_96exp_step_03.safetensors"
    legacy_path.write_bytes(b"")
    assert resolve_w52_expert_ckpt_path(resume_dir, "step_03", 192) == legacy_path
    dyn_path = resume_dir / "w52_192exp_step_03.safetensors"
    dyn_path.write_bytes(b"")
    assert resolve_w52_expert_ckpt_path(resume_dir, "step_03", 192) == dyn_path


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
