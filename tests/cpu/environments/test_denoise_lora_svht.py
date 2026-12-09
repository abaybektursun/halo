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

"""CPU unit tests for SVHT / soft-tail LoRA spectral denoising and CLI round-trip."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts.environments.preparation.denoise_lora_svht import (
    apply_svd_gauge_rotation,
    classify_lora_module_name,
    classify_nonlooped_lora_module_name,
    compact_lora_qr_svd,
    main,
    rebalance_svd_gauge,
    svht_spectral_shrink,
    transform_peft_adapter_dir,
)


def _write_synthetic_adapter(
    dst: Path,
    *,
    seed: int = 19,
    rank: int = 16,
    lora_alpha: int = 32,
    attn_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": lora_alpha, "peft_type": "LORA"}), encoding="utf-8"
    )
    (dst / "README.md").write_text("# synthetic adapter\n", encoding="utf-8")

    # Construct a spiked self_attn spectrum: 4 strong signal modes + 12 small noise modes.
    u, _ = torch.linalg.qr(torch.randn(64, rank, dtype=torch.float32))
    v, _ = torch.linalg.qr(torch.randn(64, rank, dtype=torch.float32))
    s_true = torch.tensor([4.0, 3.2, 2.5, 2.0] + [0.12] * (rank - 4), dtype=torch.float32)
    b_attn = (u * torch.sqrt(s_true).unsqueeze(0)).to(attn_dtype).contiguous()
    a_attn = (torch.sqrt(s_true).unsqueeze(1) * v.T).to(attn_dtype).contiguous()

    tensors = {
        "base_model.model.model.language_model.layers.6.self_attn.q_proj.linear.lora_A.weight": a_attn,
        "base_model.model.model.language_model.layers.6.self_attn.q_proj.linear.lora_B.weight": b_attn,
        "base_model.model.model.language_model.layers.6.q_message_gate.down_proj.lora_A.weight": (
            torch.randn(rank, 64, dtype=torch.float32) * 0.01
        ).to(torch.bfloat16),
        "base_model.model.model.language_model.layers.6.q_message_gate.down_proj.lora_B.weight": (
            torch.randn(32, rank, dtype=torch.float32) * 0.01
        ).to(torch.bfloat16),
        "base_model.model.model.language_model.layers.6.q_message_gate.forget_gate_proj.lora_A.weight": (
            torch.randn(rank, 32, dtype=torch.float32) * 0.01
        ),
        "base_model.model.model.language_model.layers.6.q_message_gate.forget_gate_proj.lora_B.weight": (
            torch.randn(64, rank, dtype=torch.float32) * 0.01
        ),
        "base_model.model.model.language_model.layers.6.q_message_gate.message_gate_proj.lora_A.weight": (
            torch.randn(rank, 32, dtype=torch.float32) * 0.01
        ),
        "base_model.model.model.language_model.layers.6.q_message_gate.message_gate_proj.lora_B.weight": (
            torch.randn(64, rank, dtype=torch.float32) * 0.01
        ),
    }
    save_file(tensors, str(dst / "adapter_model.safetensors"))
    return tensors


def test_classify_lora_module_name_matches_m8_fast() -> None:
    assert (
        classify_lora_module_name("base_model.model.model.language_model.layers.6.self_attn.q_proj.linear")
        == "self_attn"
    )
    assert (
        classify_lora_module_name("base_model.model.model.language_model.layers.6.q_message_gate.down_proj")
        == "message_gate_down"
    )
    assert (
        classify_lora_module_name("base_model.model.model.language_model.layers.6.v_message_gate.forget_gate_proj")
        == "forget_gate_proj"
    )
    assert (
        classify_lora_module_name("base_model.model.model.language_model.layers.6.k_message_gate.message_gate_proj")
        == "message_gate_proj"
    )
    assert classify_lora_module_name("layers.2.sconv.conv") == "sconv"
    assert classify_nonlooped_lora_module_name("model.layers.0.self_attn.q_proj") == "self_attn"
    assert classify_nonlooped_lora_module_name("model.layers.0.mlp.down_proj") == "mlp_down_proj"


@pytest.mark.parametrize(
    "d_out,d_in,r,scale",
    [
        (256, 128, 16, 2.0),
        (192, 192, 16, 1.0),
        (64, 128, 16, -0.5),
        (8, 64, 16, 2.0),
    ],
)
def test_compact_qr_svd_exactness_and_rank_preservation(d_out: int, d_in: int, r: int, scale: float) -> None:
    torch.manual_seed(7)
    b = torch.randn((d_out, r), dtype=torch.float32) * 0.05
    a = torch.randn((r, d_in), dtype=torch.float32) * 0.05

    qr_svd = compact_lora_qr_svd(b, a, scale=scale)
    dense = (b @ a) * scale
    dense_sv = torch.linalg.svdvals(dense)

    k = qr_svd.S.numel()
    sv_err = float((qr_svd.S - dense_sv[:k]).abs().max().item()) / max(float(dense_sv[0].item()), 1e-8)
    assert sv_err < 1e-6

    b_rec, a_rec = qr_svd.reconstruct_factors(qr_svd.S)
    assert b_rec.shape == (d_out, r)
    assert a_rec.shape == (r, d_in)
    assert b_rec.dtype == torch.float32 and a_rec.dtype == torch.float32

    dense_rec = (b_rec @ a_rec) * scale
    rel_err = float((dense_rec - dense).norm().item()) / max(float(dense.norm().item()), 1e-8)
    assert rel_err < 1e-6


def test_svht_and_tail_drop_exact_singular_value_truncation() -> None:
    torch.manual_seed(11)
    d_out, d_in, r = 128, 128, 16
    u, _ = torch.linalg.qr(torch.randn(d_out, r))
    v, _ = torch.linalg.qr(torch.randn(d_in, r))
    s_true = torch.tensor([5.0, 4.0, 3.0, 2.5] + [0.15] * 12, dtype=torch.float32)
    b = u * torch.sqrt(s_true).unsqueeze(0)
    a = torch.sqrt(s_true).unsqueeze(1) * v.T

    # 1. Gavish-Donoho SVHT hard threshold truncates exactly the 12 noise modes while preserving rank shape.
    b_gd, a_gd, st_gd = svht_spectral_shrink(b, a, scale=2.0, mode="svht", min_keep_rank=4)
    assert b_gd.shape == (d_out, r) and a_gd.shape == (r, d_in)
    assert b_gd.dtype == torch.float32 and a_gd.dtype == torch.float32
    assert st_gd["kept_rank"] == 4
    sv_gd = compact_lora_qr_svd(b_gd, a_gd, scale=2.0).S
    assert int((sv_gd > 1e-5).sum().item()) == 4
    torch.testing.assert_close(sv_gd[:4], s_true[:4] * 2.0, rtol=1e-5, atol=1e-5)
    assert float(sv_gd[4:].abs().max().item()) < 1e-5

    # 2. Exact soft-tail shrinkage: s_i -> max(s_i - tail_drop_frac * median(S), 0).
    b_td, a_td, st_td = svht_spectral_shrink(b, a, scale=2.0, mode="tail_drop", tail_drop_frac=0.35, min_keep_rank=4)
    assert b_td.shape == (d_out, r) and a_td.shape == (r, d_in)
    assert b_td.dtype == torch.float32 and a_td.dtype == torch.float32
    s_scaled = s_true * 2.0
    expected_tau = 0.35 * float(torch.median(s_scaled).item())
    expected_s = torch.clamp(s_scaled - expected_tau, min=0.0)
    sv_td = compact_lora_qr_svd(b_td, a_td, scale=2.0).S
    torch.testing.assert_close(sv_td, expected_s, rtol=1e-5, atol=1e-5)
    assert st_td["guard_triggered"] is False

    # 3. Flat spectrum triggers min_keep_rank=4 guard in both modes.
    s_flat = torch.linspace(1.2, 0.85, r, dtype=torch.float32)
    b_flat = u * torch.sqrt(s_flat).unsqueeze(0)
    a_flat = torch.sqrt(s_flat).unsqueeze(1) * v.T
    _, _, st_flat_gd = svht_spectral_shrink(b_flat, a_flat, scale=2.0, mode="svht", min_keep_rank=4)
    assert st_flat_gd["guard_triggered"] is True
    assert st_flat_gd["kept_rank"] == 4

    _, _, st_flat_td = svht_spectral_shrink(
        b_flat, a_flat, scale=2.0, mode="tail_drop", tail_drop_frac=5.0, min_keep_rank=4
    )
    assert st_flat_td["guard_triggered"] is True
    assert st_flat_td["kept_rank"] >= 4


def test_transform_peft_adapter_dir_preserves_gates_and_supports_fp32_soup(tmp_path: Path) -> None:
    src_a = tmp_path / "adapter_a"
    src_b = tmp_path / "adapter_b"
    tensors_a = _write_synthetic_adapter(src_a, seed=19, attn_dtype=torch.bfloat16)
    tensors_b = _write_synthetic_adapter(src_b, seed=23, attn_dtype=torch.float32)

    for mode in ("tail_drop", "svht", "svht_spectral"):
        dst_dir = tmp_path / f"dst_{mode}"
        tel = transform_peft_adapter_dir(
            src_a, dst_dir, transform_mode=mode, tail_drop_frac=0.35, min_keep_rank=4, output_dtype="float32"
        )
        assert tel["untouched_bit_exact_verified"] is True
        assert tel["transformed_modules"] == 1
        assert tel["untouched_tensors"] == 6
        assert tel["output_dtype"] == "float32"
        assert (dst_dir / "adapter_config.json").is_file()
        assert (dst_dir / "spectral_transform_telemetry.json").is_file()

        with safe_open(str(dst_dir / "adapter_model.safetensors"), framework="pt") as reader:
            for k, orig in tensors_a.items():
                got = reader.get_tensor(k)
                assert got.shape == orig.shape
                if "self_attn" in k:
                    assert got.dtype == torch.float32
                else:
                    assert got.dtype == orig.dtype
                    assert torch.equal(got, orig)

    # Verify optional FP32 souping + SVHT denoising produces exact FP32 soup on untouched gates.
    dst_soup = tmp_path / "dst_soup_svht"
    tel_soup = transform_peft_adapter_dir(
        src_a,
        dst_soup,
        transform_mode="tail_drop",
        tail_drop_frac=0.35,
        output_dtype="float32",
        soup_with=src_b,
        soup_weight=0.6,
    )
    assert tel_soup["soup_with"] is not None
    assert tel_soup["soup_weight"] == pytest.approx(0.6)
    with safe_open(str(dst_soup / "adapter_model.safetensors"), framework="pt") as reader:
        for k in tensors_a:
            got = reader.get_tensor(k)
            assert got.dtype == torch.float32
            if "self_attn" not in k:
                expected = 0.6 * tensors_a[k].float() + 0.4 * tensors_b[k].float()
                torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-6)


def test_cli_round_trip_and_flag_aliases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src_a = tmp_path / "src_a"
    src_b = tmp_path / "src_b"
    _write_synthetic_adapter(src_a, seed=31)
    _write_synthetic_adapter(src_b, seed=37)

    out_1 = tmp_path / "out_tail_drop"
    rc1 = main(
        [
            "--adapter-dir",
            str(src_a),
            "--output-dir",
            str(out_1),
            "--mode",
            "tail_drop",
            "--tail-drop-frac",
            "0.35",
            "--dtype",
            "float32",
            "--soup-with",
            str(src_b),
            "--soup-weight",
            "0.5",
        ]
    )
    assert rc1 == 0
    payload1 = json.loads(capsys.readouterr().out)
    assert payload1["transform_mode"] == "tail_drop"
    assert payload1["output_dtype"] == "float32"
    assert payload1["transformed_modules"] == 1
    assert (out_1 / "adapter_model.safetensors").is_file()

    # Blueprint alias flags (--src_dir / --dst_dir / --mode svht)
    out_2 = tmp_path / "out_svht"
    rc2 = main(
        [
            "--src_dir",
            str(src_a),
            "--dst_dir",
            str(out_2),
            "--mode",
            "svht",
            "--min_keep_rank",
            "4",
        ]
    )
    assert rc2 == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["transform_mode"] == "svht"
    assert payload2["mean_kept_rank"] == pytest.approx(4.0)


def test_svd_gauge_rotation_and_rebalance_fp32_exact() -> None:
    torch.manual_seed(42)
    b = torch.randn((64, 16), dtype=torch.float32) * 0.03
    a = torch.randn((16, 64), dtype=torch.float32) * 0.03
    b_rot, a_rot, tel_rot = apply_svd_gauge_rotation(b, a, cond_number=10.0, seed=42, cast_bf16=False)
    assert b_rot.dtype == torch.float32 and a_rot.dtype == torch.float32
    assert tel_rot["fp32_delta_max_abs_rel"] < 1e-5

    b_bal, a_bal, tel_bal = rebalance_svd_gauge(b, a, cast_bf16=False)
    assert b_bal.dtype == torch.float32 and a_bal.dtype == torch.float32
    assert tel_bal["fp32_delta_max_abs_rel"] < 1e-5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
