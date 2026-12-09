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

"""Unit tests for Cycle 13 V8.1 Looped-Core trainer physics fixes and FP32 adapter souping."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file

from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    ADAPTER_DELTA_GROUPS,
    build_bakeoff_optimizer,
    build_cosine_schedule_with_nonzero_warmup,
    compute_adapter_delta_telemetry,
    format_adapter_delta_telemetry,
    parse_args,
    save_peft_adapter_checkpoint,
    soup_lora_adapter_dirs_fp32,
    soup_lora_adapters_fp32,
)
from scripts.environments.preparation.merge_m8_fast import merge_peft_model_m8_fast

REPO_ROOT = Path(__file__).resolve().parents[3]
BAKEOFF_SCRIPT_PATH = REPO_ROOT / "scripts" / "environments" / "preparation" / "kernelforge_sdpg_bakeoff.py"


class _DummyLoopedCoreModel(nn.Module):
    """Minimal Inkling-2-Mini looped-core module hierarchy covering all 5 LoRA parameter groups."""

    def __init__(self, dim: int = 16, *, bf16_base: bool = False) -> None:
        super().__init__()
        attn_dtype = torch.bfloat16 if bf16_base else torch.float32
        self.self_attn = nn.ModuleDict(
            {
                "q_proj": nn.ModuleDict({"linear": nn.Linear(dim, dim, bias=False).to(attn_dtype)}),
                "o_proj": nn.ModuleDict({"gate_proj": nn.Linear(dim, dim, bias=False).to(attn_dtype)}),
            }
        )
        self.mlp_message_gate = nn.ModuleDict(
            {
                "down_proj": nn.Linear(dim, dim, bias=False).to(attn_dtype),
                "forget_gate_proj": nn.Linear(dim, dim, bias=False).to(torch.float32),
                "message_gate_proj": nn.Linear(dim, dim, bias=False).to(torch.float32),
            }
        )


def _param_lr_wd_map(opt: torch.optim.Optimizer) -> dict[int, tuple[float, float]]:
    mapping: dict[int, tuple[float, float]] = {}
    groups = getattr(opt, "_muon_param_groups", None) or opt.param_groups
    for g in groups:
        lr = float(g["lr"])
        wd = float(g.get("weight_decay", 0.0))
        for p in g["params"]:
            mapping[id(p)] = (lr, wd)
    return mapping


def test_build_bakeoff_optimizer_freezes_down_proj_and_damps_o_proj_gate_adamw() -> None:
    """AdamW routes down_proj to lr=0.0 (literally 0.0000 drift) and o_proj.gate_proj to loop_gate_lr_mult."""
    torch.manual_seed(0)
    model = _DummyLoopedCoreModel(dim=16)
    base_lr = 1e-2
    opt = build_bakeoff_optimizer(
        model,
        optimizer_name="adamw",
        lr=base_lr,
        weight_decay=0.05,
        down_proj_lr_mult=0.0,
        loop_gate_lr_mult=0.25,
    )

    p_q = model.self_attn["q_proj"]["linear"].weight
    p_ogate = model.self_attn["o_proj"]["gate_proj"].weight
    p_down = model.mlp_message_gate["down_proj"].weight
    p_forget = model.mlp_message_gate["forget_gate_proj"].weight
    p_msg = model.mlp_message_gate["message_gate_proj"].weight

    # Down-proj stays requires_grad=True for PEFT compatibility while strictly frozen via lr=0.0 & wd=0.0.
    assert p_down.requires_grad is True
    lr_wd = _param_lr_wd_map(opt)
    assert lr_wd[id(p_down)] == pytest.approx((0.0, 0.0))
    assert lr_wd[id(p_ogate)][0] <= 0.25 * base_lr + 1e-12
    assert lr_wd[id(p_ogate)][0] == pytest.approx(0.25 * base_lr)
    assert lr_wd[id(p_forget)][0] == pytest.approx(0.25 * base_lr)
    assert lr_wd[id(p_msg)][0] == pytest.approx(0.25 * base_lr)
    assert lr_wd[id(p_q)][0] == pytest.approx(base_lr)

    sched = build_cosine_schedule_with_nonzero_warmup(opt, num_training_steps=4, num_warmup_steps=1)

    before_down = p_down.detach().clone()
    before_ogate = p_ogate.detach().clone()
    before_q = p_q.detach().clone()

    for _ in range(3):
        opt.zero_grad()
        x = torch.randn(4, 16)
        out = (
            model.self_attn["q_proj"]["linear"](x)
            + model.self_attn["o_proj"]["gate_proj"](x)
            + model.mlp_message_gate["down_proj"](x)
            + model.mlp_message_gate["forget_gate_proj"](x)
            + model.mlp_message_gate["message_gate_proj"](x)
        )
        out.pow(2).sum().backward()
        opt.step()
        sched.step()

    assert torch.equal(p_down.detach(), before_down)
    assert float((p_down.detach() - before_down).abs().max().item()) == 0.0
    assert float((p_ogate.detach() - before_ogate).abs().max().item()) > 0.0
    assert float((p_q.detach() - before_q).abs().max().item()) > float(
        (p_ogate.detach() - before_ogate).abs().max().item()
    )


def test_build_bakeoff_optimizer_muon_routes_down_proj_and_o_proj_gate_proj() -> None:
    """Muon splits *_message_gate.down_proj to down_proj_lr_mult and self_attn.o_proj.gate_proj to loop_gate_lr_mult."""
    torch.manual_seed(1)
    model = _DummyLoopedCoreModel(dim=16)
    base_lr = 4e-4
    opt = build_bakeoff_optimizer(
        model,
        optimizer_name="muon",
        lr=base_lr,
        weight_decay=0.01,
        ns_use_kernels=False,
        down_proj_lr_mult=0.0,
        loop_gate_lr_mult=0.25,
    )

    lr_wd = _param_lr_wd_map(opt)
    p_q = model.self_attn["q_proj"]["linear"].weight
    p_ogate = model.self_attn["o_proj"]["gate_proj"].weight
    p_down = model.mlp_message_gate["down_proj"].weight
    p_forget = model.mlp_message_gate["forget_gate_proj"].weight
    p_msg = model.mlp_message_gate["message_gate_proj"].weight

    assert lr_wd[id(p_down)] == pytest.approx((0.0, 0.0))
    assert lr_wd[id(p_ogate)][0] <= 0.25 * base_lr + 1e-12
    assert lr_wd[id(p_ogate)][0] == pytest.approx(0.25 * base_lr)
    assert lr_wd[id(p_forget)][0] == pytest.approx(0.25 * base_lr)
    assert lr_wd[id(p_msg)][0] == pytest.approx(0.25 * base_lr)
    assert lr_wd[id(p_q)][0] == pytest.approx(base_lr)


def test_cold_opt_call_site_passes_looped_core_lr_mults() -> None:
    """Every build_bakeoff_optimizer call in main() — including cold_opt — forwards down_proj_lr_mult & loop_gate_lr_mult."""
    tree = ast.parse(BAKEOFF_SCRIPT_PATH.read_text(encoding="utf-8"))
    main_fn = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"),
        None,
    )
    assert main_fn is not None

    found_cold_opt = False
    optimizer_calls: list[tuple[str, ast.Call]] = []
    for node in ast.walk(main_fn):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Name) and fn.id == "build_bakeoff_optimizer":
                target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                label = ",".join(target_names) or "<assign>"
                if "cold_opt" in target_names:
                    found_cold_opt = True
                optimizer_calls.append((label, node.value))

    assert found_cold_opt, "Expected cold_opt = build_bakeoff_optimizer(...) inside main()"
    assert len(optimizer_calls) >= 2
    for label, call in optimizer_calls:
        kw_map = {kw.arg: ast.unparse(kw.value) for kw in call.keywords if kw.arg is not None}
        assert kw_map.get("down_proj_lr_mult") == "args.down_proj_lr_mult", (
            f"{label} call to build_bakeoff_optimizer missing down_proj_lr_mult=args.down_proj_lr_mult"
        )
        assert kw_map.get("loop_gate_lr_mult") == "args.loop_gate_lr_mult", (
            f"{label} call to build_bakeoff_optimizer missing loop_gate_lr_mult=args.loop_gate_lr_mult"
        )


def test_fp32_adapter_soup_eliminates_bf16_rtn_halving_noise() -> None:
    """FP32 soup of BF16 + FP32 LoRA deltas has 0.0 RTN halving error vs ~40-50% error on BF16 RTN soup."""
    torch.manual_seed(42)
    rank = 16
    dim = 256
    scale = 2.0

    # Construct BF16 ancestor adapter A/B and a small ~0.76% raw delta (sub-1-ULP in BF16, matching Cycle 12 V8.0).
    a_bf16 = (torch.randn(rank, dim) * 0.05).to(torch.bfloat16)
    b_bf16 = (torch.randn(dim, rank) * 0.05).to(torch.bfloat16)

    # Perturb in float32 by ~0.76% relative Frobenius norm, then quantize B-side to BF16-representable values
    # promoted to FP32 (matching Muon BF16 weights saved with --save_adapter_fp32).
    raw_rel = 0.0076
    da = torch.randn_like(a_bf16, dtype=torch.float32)
    da = da * (raw_rel * a_bf16.float().norm() / da.norm())
    db = torch.randn_like(b_bf16, dtype=torch.float32)
    db = db * (raw_rel * b_bf16.float().norm() / db.norm())

    a_b_fp32 = (a_bf16.float() + da).to(torch.bfloat16).to(torch.float32)
    b_b_fp32 = (b_bf16.float() + db).to(torch.bfloat16).to(torch.float32)

    state_a = {
        "base_model.model.layers.0.self_attn.q_proj.linear.lora_A.weight": a_bf16,
        "base_model.model.layers.0.self_attn.q_proj.linear.lora_B.weight": b_bf16,
    }
    state_b = {
        "base_model.model.layers.0.self_attn.q_proj.linear.lora_A.weight": a_b_fp32,
        "base_model.model.layers.0.self_attn.q_proj.linear.lora_B.weight": b_b_fp32,
    }

    fp32_soup = soup_lora_adapters_fp32(state_a, state_b, weight_a=0.5, weight_b=0.5)
    assert all(t.dtype == torch.float32 for t in fp32_soup.values())

    # Naive BF16 RTN soup (Smoking Gun #3)
    bf16_rtn_soup = {k: v.to(torch.bfloat16) for k, v in fp32_soup.items()}

    k_a = "base_model.model.layers.0.self_attn.q_proj.linear.lora_A.weight"
    k_b = "base_model.model.layers.0.self_attn.q_proj.linear.lora_B.weight"

    w_a = scale * (b_bf16.float() @ a_bf16.float())
    w_b = scale * (b_b_fp32 @ a_b_fp32)
    intended_step_norm = float((0.5 * (w_b - w_a)).norm().item())

    # Exact float32 parameter-averaged effective weight (0.5*(B_a+B_b) @ 0.5*(A_a+A_b))
    w_mid_exact = scale * ((0.5 * b_bf16.float() + 0.5 * b_b_fp32) @ (0.5 * a_bf16.float() + 0.5 * a_b_fp32))
    w_fp32_soup = scale * (fp32_soup[k_b] @ fp32_soup[k_a])
    w_bf16_soup = scale * (bf16_rtn_soup[k_b].float() @ bf16_rtn_soup[k_a].float())

    fp32_rtn_err = float((w_fp32_soup - w_mid_exact).norm().item())
    bf16_rtn_err = float((w_bf16_soup - w_mid_exact).norm().item())
    bf16_noise_ratio = bf16_rtn_err / intended_step_norm

    assert fp32_rtn_err == 0.0
    assert bf16_noise_ratio > 0.30, f"Expected severe (>30%) BF16 RTN halving noise, got {bf16_noise_ratio:.3f}"


def test_save_adapter_fp32_telemetry_and_m8_fast_merge_roundtrip(tmp_path: Path) -> None:
    """Verify --save_adapter_fp32, exact per-group ||ΔW||_F telemetry, FP32 soup, and M8-Fast merge."""
    default_args = parse_args(["--train_dataset", "dummy.jsonl", "--num_plans", "0", "--output_dir", str(tmp_path)])
    assert default_args.save_adapter_fp32 is False
    fp32_args = parse_args(
        ["--train_dataset", "dummy.jsonl", "--num_plans", "0", "--output_dir", str(tmp_path), "--save_adapter_fp32"]
    )
    assert fp32_args.save_adapter_fp32 is True

    torch.manual_seed(7)
    base = _DummyLoopedCoreModel(dim=16, bf16_base=True)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=r".*(linear|gate_proj|down_proj|forget_gate_proj|message_gate_proj)",
    )
    peft_model = get_peft_model(base, lora_cfg)
    with torch.no_grad():
        for p in peft_model.parameters():
            if p.requires_grad:
                p.data = (torch.randn_like(p, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    dir_resume = tmp_path / "v75_bf16"
    dir_v81 = tmp_path / "v81_fp32"
    dir_soup = tmp_path / "v81_soup_fp32"

    save_peft_adapter_checkpoint(peft_model, None, dir_resume, save_adapter_fp32=False)

    # Perturb everything EXCEPT down_proj to verify 0.0000% down_proj drift telemetry.
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if p.requires_grad and "_message_gate.down_proj" not in name:
                p.data = (p.data.float() + torch.randn_like(p, dtype=torch.float32) * 0.002).to(torch.bfloat16)

    save_peft_adapter_checkpoint(peft_model, None, dir_v81, save_adapter_fp32=True)

    # Live bf16 parameters must remain unmutated for subsequent Muon rounds.
    assert {p.dtype for p in peft_model.parameters() if p.requires_grad} == {torch.bfloat16}
    sd_resume = load_file(str(dir_resume / "adapter_model.safetensors"))
    sd_v81 = load_file(str(dir_v81 / "adapter_model.safetensors"))
    assert all(t.dtype == torch.bfloat16 for t in sd_resume.values())
    assert all(t.dtype == torch.float32 for t in sd_v81.values())

    # Verify telemetry matches direct dense B@A Frobenius norms across all 5 canonical groups.
    tel = compute_adapter_delta_telemetry(dir_resume, dir_v81)
    for grp in ADAPTER_DELTA_GROUPS:
        assert grp in tel["groups"]
    assert tel["groups"]["down_proj"]["delta_w_fro"] == 0.0
    assert tel["groups"]["down_proj"]["rel_pct"] == 0.0

    # Cross-check exact dense Frobenius norm on self_attn.o_proj.gate_proj
    og_a_key = next(k for k in sd_resume if "o_proj.gate_proj" in k and k.endswith(".lora_A.weight"))
    og_b_key = og_a_key.replace(".lora_A.weight", ".lora_B.weight")
    dense_w0 = 2.0 * (sd_resume[og_b_key].double() @ sd_resume[og_a_key].double())
    dense_w1 = 2.0 * (sd_v81[og_b_key].double() @ sd_v81[og_a_key].double())
    expected_dw = float((dense_w1 - dense_w0).norm().item())
    expected_rel = 100.0 * expected_dw / float(dense_w0.norm().item())
    assert math.isclose(tel["groups"]["o_proj.gate_proj"]["delta_w_fro"], expected_dw, rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(tel["groups"]["o_proj.gate_proj"]["rel_pct"], expected_rel, rel_tol=1e-3, abs_tol=1e-3)

    formatted = format_adapter_delta_telemetry(tel, stage="cold_start")
    assert "down_proj: ||ΔW||=0.000000 (0.0000%)" in formatted
    assert "o_proj.gate_proj:" in formatted

    # Soup BF16 + FP32 -> FP32 and verify PeftModel + merge_peft_model_m8_fast loads seamlessly.
    soup_report = soup_lora_adapter_dirs_fp32(dir_resume, dir_v81, dir_soup, weight_a=0.5, weight_b=0.5)
    assert soup_report["output_dtype"] == "float32"
    sd_soup = load_file(str(dir_soup / "adapter_model.safetensors"))
    assert all(t.dtype == torch.float32 for t in sd_soup.values())

    fresh_base = _DummyLoopedCoreModel(dim=16, bf16_base=True)
    loaded = PeftModel.from_pretrained(fresh_base, str(dir_soup), is_trainable=False)
    for name, p in loaded.named_parameters():
        if "lora_" in name:
            assert p.dtype == torch.float32, f"Expected FP32 loaded LoRA {name}, got {p.dtype}"
    merged, stats = merge_peft_model_m8_fast(loaded, mode="m8_fast", sr_seed=42)
    assert stats["upcast_down_proj_fp32"] == 1
    assert stats["native_fp32_loop_gates"] == 2
    assert merged.mlp_message_gate["down_proj"].weight.dtype == torch.float32
    assert merged.mlp_message_gate["forget_gate_proj"].weight.dtype == torch.float32
    assert merged.self_attn["q_proj"]["linear"].weight.dtype == torch.bfloat16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
