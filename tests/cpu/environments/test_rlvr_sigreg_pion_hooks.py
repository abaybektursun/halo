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

"""CPU unit tests for RMS-SIGReg, High-Pass PION hooks, and post-RLVR adapter audit."""

from __future__ import annotations

import ast
import contextlib
import json
import math
import types
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from scripts.environments.preparation.rlvr_sigreg_pion_hooks import (
    HighPassPionGradFilter,
    LiveRMSSIGRegController,
    PionPreconditionedOptimizer,
    SIGRegManifoldShield,
    analyze_post_rlvr_adapter_mechanics,
    classify_inkling_module_group,
    discover_decoder_layers,
    install_bakeoff_sigreg_pion_hooks,
    main,
    resolve_default_sigreg_layer_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
BAKEOFF_PATH = REPO_ROOT / "scripts" / "environments" / "preparation" / "kernelforge_sdpg_bakeoff.py"


class _ToyLoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 8) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=False)
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5.0))
        nn.init.normal_(self.lora_B.weight, mean=0.0, std=0.05)
        self._disable_adapters: bool = False
        self.disable_adapters: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self._disable_adapters or self.disable_adapters:
            return out
        return out + 2.0 * self.lora_B(self.lora_A(x))


class _HFStyleCheckpointedLayer(nn.Module):
    def __init__(self, d_model: int, rank: int = 8, use_reentrant: bool = True) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = _ToyLoRALinear(d_model, d_model, rank=rank)
        self.self_attn.o_proj = _ToyLoRALinear(d_model, d_model, rank=rank)
        self.norm = nn.LayerNorm(d_model)
        self.gradient_checkpointing: bool = False
        self._use_reentrant = bool(use_reentrant)
        self._gradient_checkpointing_func = self._default_gc_func

    def _default_gc_func(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        return torch_checkpoint(fn, *args, use_reentrant=self._use_reentrant, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.gradient_checkpointing and self.training:
            return self._gradient_checkpointing_func(super().__call__, *args, **kwargs)
        return super().__call__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        h = x + self.self_attn.o_proj(torch.relu(self.self_attn.q_proj(self.norm(x))))
        return (h,)


class _ToyPEFTTransformer(nn.Module):
    def __init__(
        self, num_layers: int = 6, d_model: int = 32, vocab_size: int = 64, use_reentrant: bool = True
    ) -> None:
        super().__init__()
        inner = nn.Module()
        inner.embed = nn.Embedding(vocab_size, d_model)
        inner.embed.weight.requires_grad_(False)
        inner.layers = nn.ModuleList(
            [_HFStyleCheckpointedLayer(d_model, rank=8, use_reentrant=use_reentrant) for _ in range(num_layers)]
        )
        inner.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        inner.lm_head.weight.requires_grad_(False)

        causal_lm = nn.Module()
        causal_lm.model = inner
        base_wrap = nn.Module()
        base_wrap.model = causal_lm
        self.base_model = base_wrap

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        for layer in self.base_model.model.model.layers:
            layer.gradient_checkpointing = bool(enabled)

    @contextlib.contextmanager
    def disable_adapter(self) -> Iterator[None]:
        toggled: list[_ToyLoRALinear] = []
        for mod in self.modules():
            if isinstance(mod, _ToyLoRALinear):
                mod._disable_adapters = True
                mod.disable_adapters = True
                toggled.append(mod)
        try:
            yield
        finally:
            for mod in toggled:
                mod._disable_adapters = False
                mod.disable_adapters = False

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        inner = self.base_model.model.model
        h = inner.embed(input_ids)
        if torch.is_grad_enabled() and self.training:
            h = h.requires_grad_(True)
        for layer in inner.layers:
            h = layer(h)[0]
        return inner.lm_head(h)


def test_sigreg_manifold_shield_finite_loss_and_gradient_flow() -> None:
    torch.manual_seed(0)
    shield = SIGRegManifoldShield(num_slices=16, num_knots=17, weight=0.05)
    h = torch.randn(2, 16, 32, requires_grad=True)
    loss = shield(h)
    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0
    loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert float(h.grad.norm().item()) > 0.0

    # Small-token edge case (n < 4) produces finite zero loss without crashing.
    h_tiny = torch.randn(1, 2, 32, requires_grad=True)
    loss_tiny = shield(h_tiny)
    assert float(loss_tiny.item()) == 0.0


def test_layer_discovery_and_disabled_controller_has_no_side_effects(tmp_path: Path) -> None:
    torch.manual_seed(1)
    model = _ToyPEFTTransformer(num_layers=6, d_model=32)
    model.train()
    assert len(discover_decoder_layers(model)) == 6
    assert resolve_default_sigreg_layer_indices(24) == [17, 20, 23]

    # Disabled controller captures nothing, returns None loss, and leaves gradients untouched.
    ctrl_off = LiveRMSSIGRegController(
        weight=0.05, num_slices=16, enabled=False, telemetry_jsonl=tmp_path / "disabled.jsonl"
    ).attach(model)
    ids = torch.randint(0, 64, (2, 12))
    with ctrl_off.capture_policy_step(clear_on_enter=True):
        _ = model(ids)
    assert len(ctrl_off._captured) == 0
    loss_off, info_off = ctrl_off.pop_sigreg_loss(scale=1.0, token_ids=ids, record_step=1)
    assert loss_off is None
    assert info_off["captured_layers"] == 0
    assert not (tmp_path / "disabled.jsonl").exists()
    ctrl_off.remove()


def test_sigreg_controller_skips_no_grad_and_disable_adapter(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _ToyPEFTTransformer(num_layers=6, d_model=32)
    model.train()
    ctrl = LiveRMSSIGRegController(weight=0.025, num_slices=16, telemetry_jsonl=tmp_path / "sigreg.jsonl").attach(
        model
    )
    assert ctrl.target_layer_indices == [3, 4, 5]

    ids = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        _ = model(ids)
    assert len(ctrl._captured) == 0

    with model.disable_adapter():
        _ = model(ids)
    assert len(ctrl._captured) == 0

    with ctrl.capture_policy_step(clear_on_enter=True):
        _ = model(ids)
    assert sorted(ctrl._captured.keys()) == [3, 4, 5]
    sig_loss, info = ctrl.pop_sigreg_loss(scale=1.0, token_ids=ids, record_step=1)
    assert sig_loss is not None and sig_loss.requires_grad and torch.isfinite(sig_loss)
    assert float(sig_loss.item()) > 0.0
    assert info["captured_layers"] == 3

    model.zero_grad(set_to_none=True)
    sig_loss.backward()
    lora_grads = [
        float(p.grad.norm().item()) for _, p in model.named_parameters() if p.requires_grad and p.grad is not None
    ]
    assert lora_grads and max(lora_grads) > 0.0
    assert all(math.isfinite(g) for g in lora_grads)
    ctrl.remove()


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_sigreg_controller_gradient_checkpointing_and_grad_flow(use_reentrant: bool) -> None:
    torch.manual_seed(7)
    model = _ToyPEFTTransformer(num_layers=6, d_model=32, use_reentrant=use_reentrant)
    model.set_gradient_checkpointing(True)
    model.train()

    ctrl = LiveRMSSIGRegController(weight=0.05, num_slices=16).attach(model)
    ids = torch.randint(0, 64, (2, 16))
    with ctrl.capture_policy_step(clear_on_enter=True):
        _ = model(ids)

    sig_loss, info = ctrl.pop_sigreg_loss(scale=1.0, token_ids=ids)
    assert info["captured_layers"] == 3
    assert sig_loss is not None and sig_loss.requires_grad and torch.isfinite(sig_loss)

    model.zero_grad(set_to_none=True)
    sig_loss.backward()
    assert len(ctrl._captured) == 0
    nonzero_lora = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad
        and p.grad is not None
        and float(p.grad.norm().item()) > 0.0
        and torch.isfinite(p.grad).all()
    ]
    assert len(nonzero_lora) >= 6
    ctrl.remove()


def test_pion_preconditioned_optimizer_damps_self_attn_only_and_disabled_noop(tmp_path: Path) -> None:
    torch.manual_seed(42)
    assert classify_inkling_module_group("base_model.model.layers.0.self_attn.q_proj.lora_A.weight") == "self_attn"
    assert (
        classify_inkling_module_group("base_model.model.layers.0.self_attn.o_proj.gate_proj.lora_A.weight")
        == "o_proj.gate_proj"
    )
    assert (
        classify_inkling_module_group("base_model.model.layers.4.mlp_message_gate.down_proj.lora_A.weight")
        == "down_proj"
    )

    class _MixedLoRAModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn_q_a = nn.Parameter(torch.randn(16, 64))
            self.self_attn_o_b = nn.Parameter(torch.randn(64, 16))
            self.o_proj_gate_a = nn.Parameter(torch.randn(16, 64))
            self.down_proj_a = nn.Parameter(torch.randn(16, 64))
            self.forget_gate_a = nn.Parameter(torch.randn(16, 64))
            self.message_gate_a = nn.Parameter(torch.randn(16, 64))
            self.norm_1d = nn.Parameter(torch.randn(64))

    m = _MixedLoRAModel()
    name_map = {
        id(m.self_attn_q_a): "base_model.model.layers.12.self_attn.q_proj.lora_A.weight",
        id(m.self_attn_o_b): "base_model.model.layers.12.self_attn.o_proj.lora_B.weight",
        id(m.o_proj_gate_a): "base_model.model.layers.12.self_attn.o_proj.gate_proj.lora_A.weight",
        id(m.down_proj_a): "base_model.model.layers.12.mlp_message_gate.down_proj.lora_A.weight",
        id(m.forget_gate_a): "base_model.model.layers.12.mixer_message_gate.forget_gate_proj.lora_A.weight",
        id(m.message_gate_a): "base_model.model.layers.12.mlp_message_gate.message_gate_proj.lora_A.weight",
        id(m.norm_1d): "base_model.model.layers.12.norm.weight",
    }

    # Verify disabled filter leaves all gradients bit-identical (zero side effects).
    filt_off = HighPassPionGradFilter(enabled=False)
    g_raw = torch.randn(16, 64)
    assert filt_off.should_filter(name_map[id(m.self_attn_q_a)], m.self_attn_q_a) is False
    g_out, _ = filt_off.filter_gradient(g_raw)
    assert torch.equal(g_out, g_raw)

    inner = torch.optim.AdamW(list(m.parameters()), lr=1e-3, weight_decay=0.01)
    opt = PionPreconditionedOptimizer(
        inner,
        param_name_map=name_map,
        drop_bottom_frac=0.35,
        min_keep_rank=4,
        taper_frac=0.15,
        floor_gain=0.0,
        telemetry_jsonl=tmp_path / "pion.jsonl",
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda step: 0.5**step)

    orig_grads: dict[int, torch.Tensor] = {}
    for p in m.parameters():
        g = torch.randn_like(p)
        p.grad = g.clone()
        orig_grads[id(p)] = g.clone()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt.step()
        sched.step()
    assert not any("before `optimizer.step()`" in str(w.message) for w in caught)
    assert math.isclose(inner.param_groups[0]["lr"], 5e-4, rel_tol=1e-6)

    tel = opt.last_telemetry
    assert tel["filtered_param_count"] == 2
    assert tel["untouched_param_count"] == 5
    assert tel["grad_eff_rank_after"] < tel["grad_eff_rank_before"]
    for untouched_p in (m.o_proj_gate_a, m.down_proj_a, m.forget_gate_a, m.message_gate_a, m.norm_1d):
        assert torch.equal(untouched_p.grad, orig_grads[id(untouched_p)])


def test_post_rlvr_mechanics_audit_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    torch.manual_seed(11)
    base_dir = tmp_path / "base_adapter"
    trained_dir = tmp_path / "trained_adapter"
    base_dir.mkdir()
    trained_dir.mkdir()

    cfg = {"r": 8, "lora_alpha": 16, "use_rslora": False}
    (base_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (trained_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    prefixes = [
        "base_model.model.model.layers.17.self_attn.q_proj",
        "base_model.model.model.layers.17.mlp_message_gate.down_proj",
    ]
    base_sd: dict[str, torch.Tensor] = {}
    trained_sd: dict[str, torch.Tensor] = {}
    for pref in prefixes:
        a0 = torch.randn(8, 64, dtype=torch.float32) * 0.02
        b0 = torch.randn(64, 8, dtype=torch.float32) * 0.02
        base_sd[f"{pref}.lora_A.weight"] = a0
        base_sd[f"{pref}.lora_B.weight"] = b0
        if "down_proj" in pref:
            trained_sd[f"{pref}.lora_A.weight"] = a0.clone()
            trained_sd[f"{pref}.lora_B.weight"] = b0.clone()
        else:
            trained_sd[f"{pref}.lora_A.weight"] = a0 + torch.randn_like(a0) * 0.01
            trained_sd[f"{pref}.lora_B.weight"] = b0 + torch.randn_like(b0) * 0.01

    save_file(base_sd, str(base_dir / "adapter_model.safetensors"))
    save_file(trained_sd, str(trained_dir / "adapter_model.safetensors"))

    report = analyze_post_rlvr_adapter_mechanics(base_dir, trained_dir)
    assert report["groups"]["down_proj"]["delta_w_fro"] == 0.0
    assert report["groups"]["self_attn"]["delta_w_fro"] > 0.0

    out_json = tmp_path / "audit.json"
    rc = main(["--base-adapter", str(base_dir), "--trained-adapter", str(trained_dir), "--output-json", str(out_json)])
    assert rc == 0
    assert out_json.is_file()
    cli_report = json.loads(capsys.readouterr().out)
    assert cli_report["groups"]["down_proj"]["delta_w_fro"] == 0.0


def test_install_bakeoff_hooks_and_real_bakeoff_targets(tmp_path: Path) -> None:
    tree = ast.parse(BAKEOFF_PATH.read_text(encoding="utf-8"), filename=str(BAKEOFF_PATH))
    top_funcs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    top_classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    assert "build_bakeoff_optimizer" in top_funcs
    assert "_KernelForgeSelfDistillTrainer" in top_classes

    class _MockTrainer:
        def compute_loss(
            self,
            model: nn.Module,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            logits = model(inputs["input_ids"])
            loss = logits.pow(2).mean()
            return (loss, logits) if return_outputs else loss

    mock_mod = types.SimpleNamespace(
        build_bakeoff_optimizer=lambda model, **kw: torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3
        ),
        _KernelForgeSelfDistillTrainer=_MockTrainer,
    )
    orig_opt_fn = mock_mod.build_bakeoff_optimizer
    orig_cl_fn = _MockTrainer.compute_loss

    handle = install_bakeoff_sigreg_pion_hooks(
        mock_mod,
        arm_name="Arm3_SIGReg_PION",
        telemetry_dir=tmp_path / "tel",
        sigreg_weight=0.025,
        sigreg_num_slices=16,
        enable_pion=True,
    )
    model = _ToyPEFTTransformer(num_layers=6, d_model=32)
    model.set_gradient_checkpointing(True)
    model.train()

    opt = mock_mod.build_bakeoff_optimizer(model)
    assert isinstance(opt, PionPreconditionedOptimizer)
    loss = _MockTrainer().compute_loss(model, {"input_ids": torch.randint(0, 64, (2, 12))})
    assert loss.requires_grad and torch.isfinite(loss)
    loss.backward()
    opt.step()

    summary = handle.summary()
    assert summary["optimizer_steps_logged"] == 1
    assert summary["sigreg_records"] == 1
    assert summary["pion_records"] == 1

    handle.uninstall()
    assert mock_mod.build_bakeoff_optimizer is orig_opt_fn
    assert _MockTrainer.compute_loss is orig_cl_fn


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
