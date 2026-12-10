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

"""CPU unit tests for Wave 5.2-MiMiMo pass-untied control plane, ShortConv left-pad cache merge, and CLI plumbing."""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

from halo.environments.tasks.kernelforge.mimimo_control_plane import (
    DEFAULT_CONTROL_WEIGHTS_FILENAME,
    MiMiMoPassUntiedController,
    build_asymmetric_mimimo_param_groups,
    cache_offset_to_pass_idx,
    load_mimimo_control_plane,
    parse_mimimo_control_state_dict,
    resolve_mimimo_control_files,
    verify_mimimo_step0_invariance,
)
from halo.environments.tasks.kernelforge.sparse_expert_lora import (
    fold_sparse_expert_lora_into_model,
    parse_expert_lora_safetensors_layers,
    parse_target_experts_spec,
    resolve_expert_lora_files,
)
from halo.models.inkling2_prefix_cache import merge_single_row_hybrid_caches_left_padded
from scripts.environments.inference import eval_kernelforge, local_hf_generator


def _make_tiny_inkling2(seed: int = 0) -> Inkling2LoopForCausalLM:
    """Real Inkling2LoopForCausalLM with 6 physical layers, L2..L3 looped 3x (10 effective layers)."""
    torch.manual_seed(seed)
    cfg = Inkling2LoopTextConfig(
        vocab_size=128,
        unpadded_vocab_size=128,
        hidden_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        d_rel=4,
        rel_extent=32,
        sliding_window_size=16,
        layer_types=[
            "hybrid_sliding",
            "hybrid",
            "hybrid_sliding",
            "hybrid",
            "hybrid_sliding",
            "hybrid",
        ],
        n_layers_per_attn_res_block=2,
        n_routed_experts=8,
        num_local_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        intermediate_size=32,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        loop_gate_rank=8,
        sconv_kernel_size=4,
        conv_kernel_size=4,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        routed_scaling_factor=2.0,
        final_logit_softcapping=30.0,
        scoring_func="sigmoid",
    )
    model = Inkling2LoopForCausalLM(cfg)
    model.eval()
    return model


class _TinyDummyTokenizer:
    def encode(self, _text: str, add_special_tokens: bool = False) -> list[int]:
        return [1]

    def get_vocab(self) -> dict[str, int]:
        return {"<|endoftext|>": 0}


def test_cache_offset_to_pass_idx_exact_and_bounds() -> None:
    # Full 26.4B Inkling-2-Mini (24 layers, loop [6, 18), 3 passes).
    assert cache_offset_to_pass_idx(0, num_hidden_layers=24, loop_start=6, loop_end=18, num_passes=3) == 0
    assert cache_offset_to_pass_idx(18, num_hidden_layers=24, loop_start=6, loop_end=18, num_passes=3) == 1
    assert cache_offset_to_pass_idx(30, num_hidden_layers=24, loop_start=6, loop_end=18, num_passes=3) == 2

    # Tiny 6-layer test config (6 layers, loop [2, 4), 3 passes).
    assert cache_offset_to_pass_idx(0, num_hidden_layers=6, loop_start=2, loop_end=4, num_passes=3) == 0
    assert cache_offset_to_pass_idx(4, num_hidden_layers=6, loop_start=2, loop_end=4, num_passes=3) == 1
    assert cache_offset_to_pass_idx(6, num_hidden_layers=6, loop_start=2, loop_end=4, num_passes=3) == 2

    with pytest.raises(ValueError, match="Unexpected cache_offset"):
        cache_offset_to_pass_idx(5, num_hidden_layers=6, loop_start=2, loop_end=4, num_passes=3)
    with pytest.raises(ValueError, match="outside"):
        cache_offset_to_pass_idx(8, num_hidden_layers=6, loop_start=2, loop_end=4, num_passes=3)


def test_mimimo_step0_zero_drift_invariance_and_pass_isolation() -> None:
    model = _make_tiny_inkling2(seed=13)
    backbone = model.model
    inp = torch.randint(1, 100, (1, 12))

    dp_before = [
        getattr(backbone.layers[li], ga).down_proj.weight.detach().clone()
        for li in (2, 3)
        for ga in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")
    ]
    base_router_w = {li: backbone.layers[li].mlp.gate.weight.detach().clone() for li in range(6)}

    ctrl = MiMiMoPassUntiedController(
        model,
        backbone,
        looped_layer_to_experts={2: [1, 3], 3: [2, 5]},
        enable_pass_router=True,
        enable_pass2_msg_gate=True,
        msg_gate_rank=4,
        msg_gate_alpha=8.0,
    )
    ctrl.install()

    # 1. Exact Step-0 bit parity (0.00000000 max_abs) and PASS_ZERO_DRIFT receipt.
    step0_report = verify_mimimo_step0_invariance(model, ctrl, inp, atol=0.0)
    assert step0_report["status"] == "PASS_ZERO_DRIFT"
    assert step0_report["step0_max_abs_diff"] == 0.0
    assert step0_report["toggle_off_max_abs_diff"] == 0.0
    assert step0_report["control_scale_data_ptr_invariant"] is True

    # 2. Pass-specific router isolation: perturb ONLY Pass 2 of L2 -> Pass 0 & Pass 1 stay 0.0 diff.
    captured_l2_logits: list[torch.Tensor] = []
    h_cap = backbone.layers[2].mlp.gate.register_forward_hook(
        lambda _m, _i, o: captured_l2_logits.append(o[0].detach().clone())
    )
    with torch.no_grad():
        _ = model(input_ids=inp, use_cache=False)
        l2_base = list(captured_l2_logits)
        captured_l2_logits.clear()
        ctrl.router_deltas["2"].delta_w.data[2].fill_(0.5)
        _ = model(input_ids=inp, use_cache=False)
        l2_pert = list(captured_l2_logits)
    h_cap.remove()
    assert len(l2_base) == 3 and len(l2_pert) == 3
    assert float((l2_pert[0] - l2_base[0]).abs().max().item()) == 0.0
    assert float((l2_pert[1] - l2_base[1]).abs().max().item()) == 0.0
    nontarget_cols = [0, 2, 4, 5, 6, 7]
    assert float((l2_pert[2][:, nontarget_cols] - l2_base[2][:, nontarget_cols]).abs().max().item()) == 0.0
    assert float((l2_pert[2][:, [1, 3]] - l2_base[2][:, [1, 3]]).abs().max().item()) > 1e-2
    ctrl.router_deltas["2"].delta_w.data.zero_()

    # 3. Pass2MessageGateLoRA isolation: perturb Pass 2 gate -> Pass 1 message gate stays 0.0 diff.
    assert ctrl.pass2_msg_gate is not None
    mg_outs: list[torch.Tensor] = []
    h_mg = backbone.layers[2].mlp_message_gate.register_forward_hook(
        lambda _m, _i, o: mg_outs.append(o.detach().clone())
    )
    with torch.no_grad():
        _ = model(input_ids=inp, use_cache=False)
        mg_base = list(mg_outs)
        mg_outs.clear()
        ctrl.pass2_msg_gate.deltas["L02__mlp_message_gate__message_gate_proj"].lora_B.data.fill_(0.25)
        _ = model(input_ids=inp, use_cache=False)
        mg_pert = list(mg_outs)
    h_mg.remove()
    assert len(mg_base) == 2 and len(mg_pert) == 2
    assert float((mg_pert[0] - mg_base[0]).abs().max().item()) == 0.0
    assert float((mg_pert[1] - mg_base[1]).abs().max().item()) > 1e-3

    # 4. Non-positive router bias clamp & relative-delta cap on Pass-2 message-gate LoRA.
    ctrl.router_deltas["2"].delta_b.data.fill_(0.5)
    ctrl.clamp_router_biases_nonpositive()
    assert float(ctrl.router_deltas["2"].delta_b.data.max().item()) <= 0.0
    ctrl.pass2_msg_gate.deltas["L02__mlp_message_gate__message_gate_proj"].lora_B.data.fill_(5.0)
    cap_info = ctrl.pass2_msg_gate.enforce_rel_delta_cap(0.015)
    assert cap_info["n_clamped"] >= 1
    cap_info2 = ctrl.pass2_msg_gate.enforce_rel_delta_cap(0.015)
    assert cap_info2["max_rel_delta"] <= 0.0151

    # 5. Base down_proj and router weights remain 100% bit-exact untouched.
    dp_after = [
        getattr(backbone.layers[li], ga).down_proj.weight.detach()
        for li in (2, 3)
        for ga in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")
    ]
    for a, b in zip(dp_before, dp_after, strict=True):
        assert torch.equal(a, b)
    for li in range(6):
        assert torch.equal(base_router_w[li], backbone.layers[li].mlp.gate.weight.detach())

    ctrl.uninstall()


def test_mimimo_control_scale_toggle_and_load_roundtrip(tmp_path: Path) -> None:
    model = _make_tiny_inkling2(seed=31)
    inp = torch.randint(1, 100, (1, 12))
    with torch.no_grad():
        base_logits = model(input_ids=inp, use_cache=False).logits.float()

    ctrl = MiMiMoPassUntiedController(
        model,
        model.model,
        looped_layer_to_experts={2: [1, 3], 3: [2, 5]},
        enable_pass_router=True,
        enable_pass2_msg_gate=True,
        msg_gate_rank=4,
        msg_gate_alpha=8.0,
    )
    ctrl.install()

    # Populate non-zero control deltas.
    with torch.no_grad():
        ctrl.router_deltas["2"].delta_w.data.normal_(0.0, 0.2)
        ctrl.router_deltas["2"].delta_b.data.fill_(-0.25)
        ctrl.router_deltas["3"].delta_w.data.normal_(0.0, 0.2)
        assert ctrl.pass2_msg_gate is not None
        ctrl.pass2_msg_gate.deltas["L02__mlp_message_gate__message_gate_proj"].lora_B.data.normal_(0.0, 0.2)
        ctrl.pass2_msg_gate.deltas["L03__q_message_gate__forget_gate_proj"].lora_B.data.normal_(0.0, 0.2)

        # 0-D _control_scale toggle 0.0 -> 1.0 -> 0.0 preserves exact tensor address and causal semantics.
        scale_ptr = int(ctrl._control_scale.data_ptr())
        ctrl.control_enabled = False
        assert float(ctrl._control_scale.item()) == 0.0
        off_logits = model(input_ids=inp, use_cache=False).logits.float()
        assert float((off_logits - base_logits).abs().max().item()) == 0.0

        ctrl.control_enabled = True
        assert float(ctrl._control_scale.item()) == 1.0
        on_logits = model(input_ids=inp, use_cache=False).logits.float()
        assert float((on_logits - base_logits).abs().max().item()) > 1e-3
        assert int(ctrl._control_scale.data_ptr()) == scale_ptr

        # Toggle-off invariance receipt against base_logits passes with 0.0 drift.
        toggle_report = verify_mimimo_step0_invariance(model, ctrl, inp, reference_logits=base_logits, atol=0.0)
        assert toggle_report["status"] == "PASS_ZERO_DRIFT"
        assert toggle_report["toggle_off_max_abs_diff"] == 0.0
        assert toggle_report["step0_max_abs_diff"] > 1e-3

    # Save checkpoint and reload from BOTH directory path and direct .safetensors file path.
    ckpt_dir = tmp_path / "w52_ctrl_ckpt"
    weights_path = ctrl.save_checkpoint(ckpt_dir)
    assert weights_path == ckpt_dir / DEFAULT_CONTROL_WEIGHTS_FILENAME
    ctrl.uninstall()

    for load_target in (ckpt_dir, weights_path):
        reloaded = load_mimimo_control_plane(model, load_target, attach_to_model=True)
        assert model._mimimo_control_plane is reloaded
        with torch.no_grad():
            reloaded_on = model(input_ids=inp, use_cache=False).logits.float()
            assert float((reloaded_on - on_logits).abs().max().item()) == 0.0
            reloaded.control_enabled = False
            reloaded_off = model(input_ids=inp, use_cache=False).logits.float()
            assert float((reloaded_off - base_logits).abs().max().item()) == 0.0
        reloaded.uninstall()
        delattr(model, "_mimimo_control_plane")


def test_mimimo_unified_r3_gc_recompute_and_asymmetric_param_groups() -> None:
    model = _make_tiny_inkling2(seed=19)
    inp = torch.randint(1, 100, (1, 10))
    ctrl = MiMiMoPassUntiedController(
        model,
        model.model,
        looped_layer_to_experts={2: [1, 3], 3: [2, 5]},
        enable_pass_router=True,
        enable_pass2_msg_gate=True,
        msg_gate_rank=4,
        msg_gate_alpha=8.0,
    )
    ctrl.install()

    for p in model.parameters():
        p.requires_grad_(False)
    for p in ctrl.control_parameters():
        p.requires_grad_(True)

    ctrl.start_record()
    with torch.no_grad():
        _ = model(input_ids=inp, use_cache=False)
    masks = ctrl.stop_record_and_extract()
    assert len(masks) == 1 and len(masks[0]) == 10

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    with ctrl.replay_batch(masks, max_len=int(inp.shape[1])):
        logits_tr = model(input_ids=inp, use_cache=False).logits
        loss = F.cross_entropy(logits_tr[:, :-1].reshape(-1, logits_tr.shape[-1]), inp[:, 1:].reshape(-1))
        loss = loss + 1e-3 * ctrl.cross_pass_tie_loss()
        loss.backward()

    assert ctrl.replay_stats["recompute_matched"] == 10.0
    assert all(
        m.delta_w.grad is not None and m.delta_w.grad.abs().max().item() > 0 for m in ctrl.router_deltas.values()
    )
    assert all(
        m.delta_b.grad is not None and m.delta_b.grad.abs().max().item() > 0 for m in ctrl.router_deltas.values()
    )
    assert sum(1 for p in ctrl.msg_gate_parameters() if p.grad is not None and p.grad.abs().max().item() > 0) >= 4
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in ctrl.control_parameters())

    pgs = build_asymmetric_mimimo_param_groups(
        looped_expert_params=[nn.Parameter(torch.zeros(2))],
        coda_expert_params=[nn.Parameter(torch.zeros(2))],
        control_params=ctrl.control_parameters(),
    )
    assert len(pgs) == 3
    assert pgs[0]["lr"] > pgs[1]["lr"]
    assert pgs[1]["lambda_cpo"] > pgs[0]["lambda_cpo"]
    ctrl.uninstall()


def test_shortconv_left_pad_hybrid_cache_merge_metadata_and_parity() -> None:
    model = _make_tiny_inkling2(seed=55)

    # 1. Equal-length merge: verifies LinearAttentionCacheLayerMixin metadata + exact decode parity (< 1e-4, NOT 0.03168).
    seq_a = torch.randint(1, 100, (1, 10))
    seq_b = torch.randint(1, 100, (1, 10))
    nxt_a = torch.randint(1, 100, (1, 1))
    nxt_b = torch.randint(1, 100, (1, 1))
    with torch.no_grad():
        out_a = model(input_ids=seq_a, use_cache=True)
        out_b = model(input_ids=seq_b, use_cache=True)
        ref_a = model(
            input_ids=nxt_a,
            position_ids=torch.tensor([[10]]),
            cache=copy.deepcopy(out_a.cache),
            use_cache=True,
        ).logits.float()
        ref_b = model(
            input_ids=nxt_b,
            position_ids=torch.tensor([[10]]),
            cache=copy.deepcopy(out_b.cache),
            use_cache=True,
        ).logits.float()

        merged, l_max = merge_single_row_hybrid_caches_left_padded(
            [copy.deepcopy(out_a.cache), copy.deepcopy(out_b.cache)],
            [10, 10],
            model.config,
            device=torch.device("cpu"),
        )
        assert l_max == 10
        for ref_layer, m_layer in zip(out_a.cache.layers, merged.layers, strict=True):
            assert getattr(m_layer, "dtype", None) == getattr(ref_layer, "dtype", None)
            if hasattr(ref_layer, "is_conv_states_initialized"):
                assert m_layer.is_conv_states_initialized == ref_layer.is_conv_states_initialized
                assert any(bool(v) for v in m_layer.is_conv_states_initialized.values())
            if hasattr(ref_layer, "has_previous_state"):
                assert m_layer.has_previous_state == ref_layer.has_previous_state
            if hasattr(ref_layer, "conv_kernel_size"):
                assert m_layer.conv_kernel_size == ref_layer.conv_kernel_size
            if hasattr(ref_layer, "cumulative_length_linear"):
                cl = m_layer.cumulative_length_linear
                assert int(cl.item() if torch.is_tensor(cl) else cl) == 10

        bat_logits = model(
            input_ids=torch.cat([nxt_a, nxt_b], dim=0),
            attention_mask=torch.ones((2, 11), dtype=torch.long),
            position_ids=torch.tensor([[10], [10]]),
            cache=merged,
            use_cache=True,
        ).logits.float()
        err_a = float((bat_logits[0:1] - ref_a).abs().max().item())
        err_b = float((bat_logits[1:2] - ref_b).abs().max().item())
        assert err_a < 1e-4 and err_b < 1e-4, f"ShortConv left-pad merge drift: err_a={err_a}, err_b={err_b}"

    # 2. Heterogeneous-length merge crossing sliding_window=16 boundary (len 11 vs len 22).
    seq_short = torch.randint(1, 100, (1, 11))
    seq_long = torch.randint(1, 100, (1, 22))
    nxt_short = torch.randint(1, 100, (1, 1))
    nxt_long = torch.randint(1, 100, (1, 1))
    with torch.no_grad():
        out_s = model(input_ids=seq_short, use_cache=True)
        out_l = model(input_ids=seq_long, use_cache=True)
        ref_s = model(
            input_ids=nxt_short,
            position_ids=torch.tensor([[11]]),
            cache=copy.deepcopy(out_s.cache),
            use_cache=True,
        ).logits.float()
        ref_l = model(
            input_ids=nxt_long,
            position_ids=torch.tensor([[22]]),
            cache=copy.deepcopy(out_l.cache),
            use_cache=True,
        ).logits.float()

        merged_het, l_max_het = merge_single_row_hybrid_caches_left_padded(
            [copy.deepcopy(out_s.cache), copy.deepcopy(out_l.cache)],
            [11, 22],
            model.config,
            device=torch.device("cpu"),
        )
        assert l_max_het == 22
        attn_mask = torch.zeros((2, 23), dtype=torch.long)
        attn_mask[0, 11:] = 1
        attn_mask[1, :] = 1
        bat_het = model(
            input_ids=torch.cat([nxt_short, nxt_long], dim=0),
            attention_mask=attn_mask,
            position_ids=torch.tensor([[11], [22]]),
            cache=merged_het,
            use_cache=True,
        ).logits.float()
        assert torch.isfinite(bat_het).all()
        assert float((bat_het[0:1] - ref_s).abs().max().item()) < 1e-4
        assert float((bat_het[1:2] - ref_l).abs().max().item()) < 1e-4


def test_synthetic_96_expert_w52_config_discovery_and_folding(tmp_path: Path) -> None:
    """Verify sparse_expert_lora resolves w52_config.json and folds variable-count 96-expert layouts."""
    torch.manual_seed(0)
    layer_to_experts = {
        7: list(range(8)),
        8: list(range(8)),
        9: list(range(8)),
        10: list(range(8)),
        11: list(range(8)),
        13: list(range(8)),
        14: list(range(5)),
        15: list(range(8)),
        16: list(range(6)),
        17: list(range(5)),
        18: list(range(8)),
        19: list(range(8)),
        20: list(range(8)),
    }
    assert sum(len(v) for v in layer_to_experts.values()) == 96

    h_dim, m_dim, rank, alpha = 16, 8, 4, 8.0
    ckpt_dir = tmp_path / "checkpoint_w52_mimimo"
    ckpt_dir.mkdir(parents=True)
    state: dict[str, torch.Tensor] = {}
    for li, eids in layer_to_experts.items():
        n_e = len(eids)
        state[f"layer_{li:02d}.lora_A_gu"] = torch.randn(n_e, rank, h_dim, dtype=torch.float32) * 0.05
        state[f"layer_{li:02d}.lora_B_gu"] = torch.randn(n_e, 2 * m_dim, rank, dtype=torch.float32) * 0.05
        state[f"layer_{li:02d}.lora_A_dn"] = torch.randn(n_e, rank, m_dim, dtype=torch.float32) * 0.05
        state[f"layer_{li:02d}.lora_B_dn"] = torch.randn(n_e, h_dim, rank, dtype=torch.float32) * 0.05
    save_file(state, str(ckpt_dir / "expert_lora_model.safetensors"))
    # Place a sibling control-plane safetensors in the same dir to confirm weights disambiguation.
    save_file({"pass_router.7.delta_b": torch.zeros((3, 8))}, str(ckpt_dir / DEFAULT_CONTROL_WEIGHTS_FILENAME))
    w52_cfg = {
        "architecture": "MiMiMo_FullCycle96Exp_PassUntiedControl_RLVR",
        "target_layers": list(layer_to_experts.keys()),
        "layer_to_experts": {str(k): v for k, v in layer_to_experts.items()},
        "total_target_experts": 96,
        "rank": rank,
        "lora_alpha": alpha,
        "scaling": alpha / rank,
    }
    (ckpt_dir / "w52_config.json").write_text(json.dumps(w52_cfg, indent=2), encoding="utf-8")

    w_path, c_path = resolve_expert_lora_files(ckpt_dir)
    assert w_path.name == "expert_lora_model.safetensors"
    assert c_path.name == "w52_config.json"

    # Minimal 24-layer MoE container to fold all 96 experts with SHA-256 non-target drift audit.
    layers = nn.ModuleList()
    for _ in range(24):
        layer = nn.Module()
        mlp = nn.Module()
        gate = nn.Module()
        gate.weight = nn.Parameter(torch.randn(10, h_dim, dtype=torch.float32) * 0.02)
        gate.e_score_correction_bias = nn.Parameter(torch.zeros(10, dtype=torch.float32))
        experts = nn.Module()
        experts.gate_up_proj = nn.Parameter(torch.randn(10, 2 * m_dim, h_dim, dtype=torch.bfloat16) * 0.05)
        experts.down_proj = nn.Parameter(torch.randn(10, h_dim, m_dim, dtype=torch.bfloat16) * 0.05)
        mlp.gate = gate
        mlp.experts = experts
        layer.mlp = mlp
        layers.append(layer)
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = layers

    report = fold_sparse_expert_lora_into_model(model, ckpt_dir, merge_mode="bf16_rtn", verify_untouched_sha256=True)
    assert report["total_experts_folded"] == 96
    assert report["sha256_drift_audit"]["status"] == "PASS_ZERO_DRIFT"
    assert report["sha256_drift_audit"]["nontarget_experts_checked"] == 24 * 10 - 96


def test_real_w52_mimimo_checkpoint_keys_and_shapes_when_present() -> None:
    """Validate real Wave 5.2-MiMiMo control-plane & 96-expert LoRA safetensors when local scratch is present."""
    ckpt_dir = Path.home() / "halo-scratch" / "mimimo_iteration" / "stage2" / "outputs" / "checkpoint_w52_mimimo"
    if not ckpt_dir.is_dir():
        pytest.skip("Local Wave 5.2-MiMiMo scratch checkpoint directory is not present in this environment.")

    # 1. Control plane safetensors validation (via both directory and direct file path).
    ctrl_w, ctrl_cfg_path = resolve_mimimo_control_files(ckpt_dir)
    ctrl_w_direct, ctrl_cfg_direct = resolve_mimimo_control_files(ctrl_w)
    assert ctrl_w == ctrl_w_direct
    assert ctrl_cfg_path is not None and ctrl_cfg_path == ctrl_cfg_direct and ctrl_cfg_path.name == "w52_config.json"

    w52_cfg = json.loads(ctrl_cfg_path.read_text(encoding="utf-8"))
    ctrl_sd = load_file(str(ctrl_w), device="cpu")
    parsed_ctrl = parse_mimimo_control_state_dict(ctrl_sd, config=w52_cfg)
    assert parsed_ctrl["enable_pass_router"] is True
    assert parsed_ctrl["enable_pass2_msg_gate"] is True
    assert parsed_ctrl["total_keys"] == 222
    assert parsed_ctrl["num_router_keys"] == 30
    assert parsed_ctrl["num_msg_gate_keys"] == 192
    assert parsed_ctrl["router_layers"] == [7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
    assert parsed_ctrl["total_router_experts"] == 72
    assert parsed_ctrl["num_passes"] == 3
    assert parsed_ctrl["router_hidden_dim"] == 2304
    assert parsed_ctrl["msg_gate_layers"] == list(range(6, 18))
    assert parsed_ctrl["msg_gate_rank"] == 8
    assert parsed_ctrl["msg_gate_alpha"] == 16.0

    # 2. 96-expert LoRA safetensors validation via sparse_expert_lora.
    exp_w, exp_cfg_path = resolve_expert_lora_files(ckpt_dir)
    assert exp_w.name == "expert_lora_model.safetensors"
    assert exp_cfg_path.name == "w52_config.json"
    exp_cfg = parse_target_experts_spec(json.loads(exp_cfg_path.read_text(encoding="utf-8")))
    assert exp_cfg.total_target_experts == 96
    assert len(exp_cfg.target_layers) == 13
    exp_sd = load_file(str(exp_w), device="cpu")
    by_layer = parse_expert_lora_safetensors_layers(exp_sd)
    assert set(by_layer.keys()) == set(exp_cfg.target_layers)
    for li, e_ids in exp_cfg.layer_to_experts.items():
        assert int(by_layer[li]["lora_A_gu"].shape[0]) == len(e_ids)
        assert int(by_layer[li]["lora_B_dn"].shape[0]) == len(e_ids)


def test_opt_in_mimimo_control_plane_cli_and_generator_plumbing(tmp_path: Path) -> None:
    # 1. eval_kernelforge CLI defaults to None (zero behavior change when unset) and accepts both flag spellings.
    args_default = eval_kernelforge.parse_args(["--dataset", "dummy.jsonl", "--local_hf_model", "fake/model"])
    assert args_default.mimimo_control_plane_path is None

    args_dash = eval_kernelforge.parse_args(
        [
            "--dataset",
            "dummy.jsonl",
            "--local_hf_model",
            "fake/model",
            "--mimimo-control-plane-path",
            "/tmp/w52_ctrl",
        ]
    )
    assert args_dash.mimimo_control_plane_path == "/tmp/w52_ctrl"

    args_under = eval_kernelforge.parse_args(
        [
            "--dataset",
            "dummy.jsonl",
            "--local_hf_model",
            "fake/model",
            "--mimimo_control_plane_path",
            "/tmp/w52_ctrl_u",
        ]
    )
    assert args_under.mimimo_control_plane_path == "/tmp/w52_ctrl_u"

    # 2. Signatures default mimimo_control_plane_path to None.
    load_sig = inspect.signature(local_hf_generator.load_local_hf_model_and_tokenizer)
    assert "mimimo_control_plane_path" in load_sig.parameters
    assert load_sig.parameters["mimimo_control_plane_path"].default is None

    gen_sig = inspect.signature(local_hf_generator.LocalInklingGenerator.__init__)
    assert "mimimo_control_plane_path" in gen_sig.parameters
    assert gen_sig.parameters["mimimo_control_plane_path"].default is None

    # 3. LocalInklingGenerator attaches control plane ONLY when opt-in path is provided.
    model = _make_tiny_inkling2(seed=77)
    tok = _TinyDummyTokenizer()
    gen_off = local_hf_generator.LocalInklingGenerator(model, tok)
    assert gen_off.mimimo_control_plane_path is None
    assert gen_off._mimimo_control_plane is None
    assert not hasattr(model, "_mimimo_control_plane")

    ctrl = MiMiMoPassUntiedController(
        model,
        model.model,
        looped_layer_to_experts={2: [0, 1]},
        enable_pass_router=True,
        enable_pass2_msg_gate=True,
        msg_gate_rank=4,
        msg_gate_alpha=8.0,
    )
    ckpt_dir = tmp_path / "gen_ctrl_ckpt"
    ctrl.save_checkpoint(ckpt_dir)

    gen_on = local_hf_generator.LocalInklingGenerator(model, tok, mimimo_control_plane_path=str(ckpt_dir))
    assert gen_on.mimimo_control_plane_path == str(ckpt_dir)
    assert isinstance(gen_on._mimimo_control_plane, MiMiMoPassUntiedController)
    assert model._mimimo_control_plane is gen_on._mimimo_control_plane
    assert gen_on._mimimo_control_plane.is_installed is True
    gen_on._mimimo_control_plane.uninstall()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
