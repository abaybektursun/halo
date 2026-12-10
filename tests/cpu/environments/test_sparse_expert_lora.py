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

"""CPU unit tests for sparse MoE Expert LoRA folding, SHA-256 guards, eval plumbing, and trainer CLI."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from halo.environments.tasks.kernelforge.sparse_expert_lora import (
    TargetedExpertLoRA,
    build_kfac_nullspace_projector,
    export_sparse_expert_lora_checkpoint,
    fold_sparse_expert_lora_into_model,
    parse_expert_lora_safetensors_layers,
    parse_target_experts_spec,
    snapshot_non_target_expert_hashes,
    verify_non_target_expert_hashes,
)
from scripts.environments.inference import eval_kernelforge, local_hf_generator
from scripts.environments.preparation import train_sparse_expert_lora


class _SyntheticMoEExperts(nn.Module):
    def __init__(self, num_experts: int, h_dim: int, m_dim: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * m_dim, h_dim, dtype=dtype) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(num_experts, h_dim, m_dim, dtype=dtype) * 0.05)
        self.intermediate_dim = m_dim
        self.act_fn = F.silu

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        g, u = gate_up.chunk(2, dim=-1)
        return self.act_fn(g) * u

    def forward(self, hs: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = hs.shape
        x = hs.reshape(-1, orig_shape[-1])
        tk_idx = top_k_index.reshape(-1, top_k_index.shape[-1])
        tk_w = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(x, dtype=torch.float32)
        for t in range(x.shape[0]):
            for slot in range(tk_idx.shape[-1]):
                e_id = int(tk_idx[t, slot].item())
                w_slot = float(tk_w[t, slot].item())
                gu = F.linear(x[t : t + 1].to(self.gate_up_proj.dtype), self.gate_up_proj[e_id])
                inter = self._apply_gate(gu)
                y = F.linear(inter, self.down_proj[e_id])
                out[t] += w_slot * y.squeeze(0).float()
        return out.to(hs.dtype).view(*orig_shape)


class _SyntheticMoEModel(nn.Module):
    """Minimal Inkling-2-Mini MoE hierarchy: model.language_model.layers[li].mlp.{gate, experts}."""

    def __init__(
        self,
        num_layers: int = 24,
        num_experts: int = 16,
        h_dim: int = 32,
        m_dim: int = 16,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(
            model_type="synthetic_moe",
            num_experts=num_experts,
            hidden_size=h_dim,
            moe_intermediate_size=m_dim,
        )
        layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.Module()
            mlp = nn.Module()
            gate = nn.Module()
            gate.weight = nn.Parameter(torch.randn(num_experts, h_dim, dtype=torch.float32) * 0.02)
            gate.e_score_correction_bias = nn.Parameter(torch.zeros(num_experts, dtype=torch.float32))
            mlp.gate = gate
            mlp.experts = _SyntheticMoEExperts(num_experts, h_dim, m_dim, dtype=dtype)
            layer.mlp = mlp
            layers.append(layer)
        lm = nn.Module()
        lm.layers = layers
        inner = nn.Module()
        inner.language_model = lm
        self.model = inner


def _write_synthetic_expert_lora_ckpt(
    ckpt_dir: Path,
    *,
    layer_to_experts: dict[int, list[int]],
    h_dim: int = 32,
    m_dim: int = 16,
    rank: int = 4,
    lora_alpha: float = 8.0,
    seed: int = 13,
    weights_filename: str = "expert_lora_model.safetensors",
) -> tuple[dict[str, torch.Tensor], float]:
    torch.manual_seed(seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scaling = float(lora_alpha) / float(rank)
    state: dict[str, torch.Tensor] = {}
    for li, e_ids in layer_to_experts.items():
        n_e = len(e_ids)
        prefix = f"layer_{li:02d}"
        state[f"{prefix}.lora_A_gu"] = torch.randn(n_e, rank, h_dim, dtype=torch.float32) * 0.1
        state[f"{prefix}.lora_B_gu"] = torch.randn(n_e, 2 * m_dim, rank, dtype=torch.float32) * 0.1
        state[f"{prefix}.lora_A_dn"] = torch.randn(n_e, rank, m_dim, dtype=torch.float32) * 0.1
        state[f"{prefix}.lora_B_dn"] = torch.randn(n_e, h_dim, rank, dtype=torch.float32) * 0.1

    save_file(state, str(ckpt_dir / weights_filename))
    cfg = {
        "architecture": "TargetedExpertLoRA",
        "target_layers": list(layer_to_experts.keys()),
        "layer_to_experts": {str(k): v for k, v in layer_to_experts.items()},
        "total_target_experts": sum(len(v) for v in layer_to_experts.values()),
        "rank": rank,
        "lora_alpha": lora_alpha,
        "scaling": scaling,
    }
    (ckpt_dir / "expert_lora_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return state, scaling


def test_fold_48_and_72_expert_lora_exact_delta_and_sha256_invariance(tmp_path: Path) -> None:
    torch.manual_seed(0)
    # 24 layers x 16 experts -> supports exact Iter 2c (6 layers x 8 = 48) and Wave 5.1 (9 layers x 8 = 72) layouts!
    model = _SyntheticMoEModel(num_layers=24, num_experts=16, h_dim=32, m_dim=16, dtype=torch.bfloat16)

    iter2c_map = {li: list(range(8)) for li in (13, 9, 7, 8, 10, 11)}
    w51_map = {li: list(range(8)) for li in (13, 9, 7, 8, 10, 11, 18, 19, 20)}

    ckpt_48 = tmp_path / "iter2c_48exp"
    st_48, scale_48 = _write_synthetic_expert_lora_ckpt(ckpt_48, layer_to_experts=iter2c_map, seed=101)
    assert len(st_48) == 24
    assert len(parse_expert_lora_safetensors_layers(st_48)) == 6

    ckpt_72 = tmp_path / "w51b_72exp"
    st_72, scale_72 = _write_synthetic_expert_lora_ckpt(
        ckpt_72, layer_to_experts=w51_map, seed=202, weights_filename="w51b_72exp_best.safetensors"
    )
    assert len(st_72) == 36
    assert len(parse_expert_lora_safetensors_layers(st_72)) == 9

    # Snapshot original weights of a target expert (layer 7, expert 3) before folding.
    orig_gu = model.model.language_model.layers[7].mlp.experts.gate_up_proj[3].detach().clone()
    orig_dn = model.model.language_model.layers[7].mlp.experts.down_proj[3].detach().clone()

    # 1. Fold 48-expert Iter 2c checkpoint with SHA-256 guard.
    report_48 = fold_sparse_expert_lora_into_model(model, ckpt_48, merge_mode="bf16_rtn", verify_untouched_sha256=True)
    assert report_48["total_experts_folded"] == 48
    assert report_48["sha256_drift_audit"]["status"] == "PASS_ZERO_DRIFT"
    assert report_48["sha256_drift_audit"]["nontarget_experts_checked"] == 24 * 16 - 48

    expected_gu = (orig_gu.float() + (st_48["layer_07.lora_B_gu"][3] @ st_48["layer_07.lora_A_gu"][3]) * scale_48).to(
        torch.bfloat16
    )
    expected_dn = (orig_dn.float() + (st_48["layer_07.lora_B_dn"][3] @ st_48["layer_07.lora_A_dn"][3]) * scale_48).to(
        torch.bfloat16
    )
    assert torch.equal(model.model.language_model.layers[7].mlp.experts.gate_up_proj[3], expected_gu)
    assert torch.equal(model.model.language_model.layers[7].mlp.experts.down_proj[3], expected_dn)

    # 2. Fold 72-expert Wave 5.1b direct .safetensors file on top of Iter 2c!
    orig_l20_gu = model.model.language_model.layers[20].mlp.experts.gate_up_proj[5].detach().clone()
    report_72 = fold_sparse_expert_lora_into_model(
        model,
        ckpt_72 / "w51b_72exp_best.safetensors",
        merge_mode="bf16_rtn",
        verify_untouched_sha256=True,
    )
    assert report_72["total_experts_folded"] == 72
    assert report_72["sha256_drift_audit"]["status"] == "PASS_ZERO_DRIFT"
    assert report_72["sha256_drift_audit"]["nontarget_experts_checked"] == 24 * 16 - 72

    expected_l20_gu = (
        orig_l20_gu.float() + (st_72["layer_20.lora_B_gu"][5] @ st_72["layer_20.lora_A_gu"][5]) * scale_72
    ).to(torch.bfloat16)
    assert torch.equal(model.model.language_model.layers[20].mlp.experts.gate_up_proj[5], expected_l20_gu)


def test_sha256_guard_detects_untouched_expert_or_router_mutation() -> None:
    torch.manual_seed(5)
    model = _SyntheticMoEModel(num_layers=4, num_experts=8, h_dim=16, m_dim=8)
    targets = {1: [0, 1]}
    before = snapshot_non_target_expert_hashes(model, targets, include_routers=True)
    res_ok = verify_non_target_expert_hashes(model, targets, before, include_routers=True)
    assert res_ok["status"] == "PASS_ZERO_DRIFT"

    # Mutate an untouched expert (layer 1, expert 7) -> MUST raise RuntimeError!
    with torch.no_grad():
        model.model.language_model.layers[1].mlp.experts.down_proj.data[7].add_(1.0)
    with pytest.raises(RuntimeError, match="SHA-256 drift detected"):
        verify_non_target_expert_hashes(model, targets, before, include_routers=True)


def test_targeted_expert_lora_step0_parity_ste_grad_and_kfac_nullspace(tmp_path: Path) -> None:
    torch.manual_seed(9)
    base_exp = _SyntheticMoEExperts(num_experts=8, h_dim=16, m_dim=8, dtype=torch.bfloat16)
    wrap = TargetedExpertLoRA(base_exp, layer_idx=7, target_expert_ids=[1, 3], r=4, lora_alpha=8.0)

    hs = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    top_k_idx = torch.tensor([[1, 2], [3, 4], [0, 1], [5, 6], [3, 7], [1, 3], [2, 4], [0, 7], [1, 5], [3, 6]]).view(
        2, 5, 2
    )
    top_k_w = torch.full((2, 5, 2), 0.5, dtype=torch.float32)

    # Step-0 parity: lora_B_* == 0 -> exact zero delta vs base_experts!
    wrap.enabled = False
    out_base = wrap(hs, top_k_idx, top_k_w)
    wrap.enabled = True
    wrap.merge_ste = False
    out_wrap = wrap(hs, top_k_idx, top_k_w)
    assert float((out_wrap.float() - out_base.float()).abs().max().item()) == 0.0

    # BF16 RTN STE forward + backward flows finite non-zero gradients into LoRA params.
    with torch.no_grad():
        wrap.lora_B_gu.normal_(std=0.05)
        wrap.lora_B_dn.normal_(std=0.05)
    wrap.merge_ste = True
    out_ste = wrap(hs, top_k_idx, top_k_w)
    out_ste.float().pow(2).mean().backward()
    for p in (wrap.lora_A_gu, wrap.lora_B_gu, wrap.lora_A_dn, wrap.lora_B_dn):
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.norm().item()) > 0.0

    # K-FAC nullspace projector removes top-k general-text eigendirections.
    x_gen = torch.randn(64, 16, dtype=torch.float32)
    gram = (x_gen.T @ x_gen) / 64.0
    p_hard, p_grad, energy = build_kfac_nullspace_projector(gram, k_null=4, gamma_tail=8.0)
    assert 0.0 < energy <= 1.0
    assert p_hard.shape == (16, 16) and p_grad.shape == (16, 16)
    # P_hard is idempotent (P^2 == P).
    torch.testing.assert_close(p_hard @ p_hard, p_hard, rtol=1e-4, atol=1e-4)

    # Export round-trip matches parser & folder.
    export_dir = export_sparse_expert_lora_checkpoint({7: wrap}, tmp_path / "exported_ckpt")
    st = load_file(str(export_dir / "expert_lora_model.safetensors"))
    assert sorted(st.keys()) == [
        "layer_07.lora_A_dn",
        "layer_07.lora_A_gu",
        "layer_07.lora_B_dn",
        "layer_07.lora_B_gu",
    ]


def test_parse_both_target_expert_json_schemas() -> None:
    cfg_iter2c_style = parse_target_experts_spec(
        {
            "target_layers": [7, 8],
            "per_layer": {"7": {"expert_ids": [1, 2]}, "8": {"expert_ids": [3, 4]}},
            "rank": 16,
            "lora_alpha": 32.0,
        }
    )
    assert cfg_iter2c_style.total_target_experts == 4
    assert cfg_iter2c_style.scaling == pytest.approx(2.0)

    cfg_ckpt_style = parse_target_experts_spec(
        {
            "target_layers": [7, 18],
            "layer_to_experts": {"7": [1, 2], "18": [5, 6]},
            "scaling": 2.0,
        }
    )
    assert cfg_ckpt_style.total_target_experts == 4
    assert cfg_ckpt_style.layer_to_experts[18] == (5, 6)


def test_eval_kernelforge_and_local_hf_generator_expert_lora_plumbing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. CLI parsing default is None (zero change when unset) and accepts both hyphen/underscore forms.
    args_default = eval_kernelforge.parse_args(["--dataset", "dummy.jsonl"])
    assert args_default.expert_lora_path is None

    ckpt_dir = tmp_path / "ckpt_48"
    _write_synthetic_expert_lora_ckpt(
        ckpt_dir, layer_to_experts={2: [0, 1]}, h_dim=16, m_dim=8, rank=4, lora_alpha=8.0
    )

    args_set = eval_kernelforge.parse_args(["--dataset", "dummy.jsonl", "--expert-lora-path", str(ckpt_dir)])
    assert args_set.expert_lora_path == str(ckpt_dir)
    args_under = eval_kernelforge.parse_args(["--dataset", "dummy.jsonl", "--expert_lora_path", str(ckpt_dir)])
    assert args_under.expert_lora_path == str(ckpt_dir)

    # 2. Mock load_local_hf_model_and_tokenizer dependencies to verify expert_lora_path folds cleanly on CPU.
    import halo.checkpoint.tools.bf16_conversion as bf16_conv  # noqa: PLC0415
    import halo.model_loading.finalization as finalization_mod  # noqa: PLC0415
    import halo.model_loading.model_preparation as prep_mod  # noqa: PLC0415

    fake_model = _SyntheticMoEModel(num_layers=4, num_experts=4, h_dim=16, m_dim=8, dtype=torch.bfloat16)
    before_e0 = fake_model.model.language_model.layers[2].mlp.experts.gate_up_proj[0].detach().clone()
    before_e3 = fake_model.model.language_model.layers[2].mlp.experts.gate_up_proj[3].detach().clone()

    class _FakeTok:
        pad_token = "<pad>"
        eos_token = "<eos>"

    monkeypatch.setattr(bf16_conv, "load_model", lambda *a, **kw: fake_model)
    monkeypatch.setattr(finalization_mod, "finalize_loaded_model", lambda m: m)
    monkeypatch.setattr(prep_mod, "apply_family_patches", lambda cfg, attn: attn)
    monkeypatch.setattr(local_hf_generator.AutoTokenizer, "from_pretrained", lambda *a, **kw: _FakeTok())

    loaded_model, _ = local_hf_generator.load_local_hf_model_and_tokenizer(
        "synthetic/model",
        expert_lora_path=str(ckpt_dir),
        dtype_name="bfloat16",
        device="cpu",
    )
    # Target expert 0 changed, untouched expert 3 is bit-exact!
    assert not torch.equal(loaded_model.model.language_model.layers[2].mlp.experts.gate_up_proj[0], before_e0)
    assert torch.equal(loaded_model.model.language_model.layers[2].mlp.experts.gate_up_proj[3], before_e3)


def test_train_sparse_expert_lora_cli_and_loss_helpers(tmp_path: Path) -> None:
    sft_file = tmp_path / "sft_sdpo_train.jsonl"
    dpo_file = tmp_path / "dpo_train.jsonl"
    sft_file.write_text('{"id": "1"}\n', encoding="utf-8")
    dpo_file.write_text('{"id": "2"}\n', encoding="utf-8")

    files = train_sparse_expert_lora.resolve_dataset_files(tmp_path)
    assert files["sft"] == sft_file
    assert files["dpo"] == dpo_file

    args = train_sparse_expert_lora.build_arg_parser().parse_args(
        [
            "--target-experts-json",
            "targets.json",
            "--dataset-path",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--bf16-rtn-ste",
            "--kfac-general-nullspace",
        ]
    )
    assert args.bf16_rtn_ste is True
    assert args.kfac_general_nullspace is True
    assert args.max_completion_tokens == 1800

    ent = torch.tensor([0.05] * 20 + [2.0] * 16, dtype=torch.float32)
    w = train_sparse_expert_lora.compute_eaft_weights(ent, protect_tail_tokens=16)
    assert torch.isfinite(w).all()
    assert abs(float(w.mean().item()) - 1.0) < 1e-5

    raw_m, dpo_loss, g_coeff = train_sparse_expert_lora.compute_dpo_step_coeffs(0.10, -0.05, beta=16.0)
    assert raw_m == pytest.approx(0.15)
    assert dpo_loss > 0.0
    assert g_coeff < 0.0


def test_online_rollout_jsonl_persistence_default_override_and_atomic_steps(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_out"
    args_default = train_sparse_expert_lora.build_arg_parser().parse_args(
        [
            "--target-experts-json",
            "targets.json",
            "--dataset-path",
            str(tmp_path),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert args_default.save_rollouts_jsonl is None
    assert train_sparse_expert_lora.resolve_rollouts_jsonl_path(out_dir, args_default.save_rollouts_jsonl) == (
        out_dir / "online_rollouts.jsonl"
    )

    custom_path = tmp_path / "custom" / "my_rollouts.jsonl"
    args_custom = train_sparse_expert_lora.build_arg_parser().parse_args(
        [
            "--target-experts-json",
            "targets.json",
            "--dataset-path",
            str(tmp_path),
            "--output-dir",
            str(out_dir),
            "--save-rollouts-jsonl",
            str(custom_path),
        ]
    )
    assert args_custom.save_rollouts_jsonl == str(custom_path)
    assert (
        train_sparse_expert_lora.resolve_rollouts_jsonl_path(out_dir, args_custom.save_rollouts_jsonl) == custom_path
    )

    # Verify atomic per-step appending to default <output_dir>/online_rollouts.jsonl
    writer = train_sparse_expert_lora.OnlineRolloutPersistenceWriter(out_dir)
    assert writer.path == out_dir / "online_rollouts.jsonl"
    assert writer.append_step_rollouts(0, []) == 0
    assert not writer.path.exists()

    n_step0 = writer.append_step_rollouts(
        0,
        [
            {
                "prompt_id": "dag_dual_proj_swiglu_epilogue_s204005",
                "code": "class ModelNew(nn.Module): pass",
                "correctness": True,
                "spills": 0,
                "speedup": 1.42,
                "reward": 1.85,
            },
            {
                "problem_id": "oom_train_d1_jsd_b20_s730001",
                "candidate_code": "@triton.jit\ndef _k(): pass",
                "passed_parity": False,
                "n_spills": 2,
                "speedup_vs_compile": 0.0,
                "reward": -0.5,
            },
        ],
    )
    assert n_step0 == 2
    assert writer.total_persisted == 2
    assert writer.steps_persisted == 1

    n_step1 = writer.append_step_rollouts(
        1,
        [
            {
                "target_id": "halotrain_mhc_sinkhorn_knopp",
                "extracted_code": "class ModelNew(nn.Module):\n    def forward(self, x): return x",
                "correctness_passed": True,
                "n_spills": 0,
                "speedup_vs_compile": 2.15,
                "reward": 2.40,
            }
        ],
    )
    assert n_step1 == 1
    assert writer.total_persisted == 3
    assert writer.steps_persisted == 2

    rows = [json.loads(line) for line in writer.path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 3
    for row in rows:
        for required_key in ("prompt_id", "code", "correctness", "spills", "speedup", "reward", "step"):
            assert required_key in row
    assert rows[0]["prompt_id"] == "dag_dual_proj_swiglu_epilogue_s204005"
    assert rows[0]["correctness"] is True and rows[0]["spills"] == 0 and rows[0]["speedup"] == pytest.approx(1.42)
    assert rows[0]["reward"] == pytest.approx(1.85) and rows[0]["step"] == 0
    assert rows[1]["prompt_id"] == "oom_train_d1_jsd_b20_s730001"
    assert rows[1]["correctness"] is False and rows[1]["spills"] == 2 and rows[1]["step"] == 0
    assert rows[2]["prompt_id"] == "halotrain_mhc_sinkhorn_knopp"
    assert rows[2]["correctness"] is True and rows[2]["speedup"] == pytest.approx(2.15) and rows[2]["step"] == 1
    # No leftover temporary files after atomic replace.
    assert [p.name for p in out_dir.iterdir() if ".tmp." in p.name] == []

    # Also verify kernelforge_sdpg_bakeoff CLI + flush_pretrain_rollout_telemetry persists online_rollouts.jsonl
    from scripts.environments.preparation import kernelforge_sdpg_bakeoff  # noqa: PLC0415

    bake_out = tmp_path / "bakeoff_out"
    bake_args = kernelforge_sdpg_bakeoff.parse_args(
        [
            "--train_dataset",
            "dummy.jsonl",
            "--num_plans",
            "3",
            "--output_dir",
            str(bake_out),
            "--save-rollouts-jsonl",
            str(custom_path),
        ]
    )
    assert bake_args.save_rollouts_jsonl == str(custom_path)
    kernelforge_sdpg_bakeoff.flush_pretrain_rollout_telemetry(
        bake_out,
        round_idx=3,
        round_rows=[
            {
                "problem_id": "p1",
                "candidate_code": "code1",
                "passed_parity": True,
                "n_spills": 0,
                "speedup_vs_compile": 1.3,
                "reward": 1.2,
            }
        ],
        all_trajectories=[
            {
                "problem_id": "p1",
                "candidate_code": "code1",
                "passed_parity": True,
                "n_spills": 0,
                "speedup_vs_compile": 1.3,
                "reward": 1.2,
            }
        ],
        r_stats={"pass_rate": 1.0},
        round_tok_eff={},
        save_rollouts_jsonl=custom_path,
    )
    persisted = [json.loads(line) for line in custom_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(persisted) == 1
    assert persisted[0]["prompt_id"] == "p1"
    assert persisted[0]["code"] == "code1"
    assert persisted[0]["correctness"] is True
    assert persisted[0]["spills"] == 0
    assert persisted[0]["speedup"] == pytest.approx(1.3)
    assert persisted[0]["reward"] == pytest.approx(1.2)
    assert persisted[0]["step"] == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
