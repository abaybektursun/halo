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

"""CPU unit tests for Theseus 2.0 lossless self-speculative decoding, trainer, and CLI plumbing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

from halo.environments.tasks.kernelforge.mimimo_control_plane import MiMiMoPassUntiedController
from halo.environments.tasks.kernelforge.theseus_spec_decode import (
    QUIET9_CODA_SWA_LAYERS,
    QUIET9_PRE_CODA_SWA_LAYERS,
    QUIET9_SWA_LAYERS,
    QUIET15_PRE_CODA_SWA_LAYERS,
    DiagonalLowRankBridge,
    Quiet9SWABypassContext,
    SIGRegManifoldShield,
    TheseusDraftAdapter,
    baseline_generate_3pass,
    compute_rankme,
    dmnn_loss,
    fit_diag_plus_lowrank_ridge_fp64,
    forward_kl_mixture_loss,
    generate_onpolicy_batched_3pass,
    infer_theseus_draft_config,
    load_theseus_draft_adapter,
    precentered_ucka_loss,
    save_theseus_draft_adapter,
    snapshot_frozen_target_hashes,
    theseus2_multi_layer_rep_loss,
    theseus_speculative_generate,
    validate_quiet_swa_layers,
    verify_draft_tokens_exact,
    verify_frozen_target_hashes,
)
from halo.models.families import inkling2 as inkling2_mod
from halo.models.families.inkling2 import (
    _dynamic_short_convolution_forward,
    _short_convolution_forward,
    _static_conv_w_lag,
)
from scripts.environments.inference import eval_kernelforge, local_hf_generator
from scripts.environments.preparation import train_theseus_draft


def _make_mini_inkling24(seed: int = 123, sliding_window_size: int = 16) -> Inkling2LoopForCausalLM:
    torch.manual_seed(seed)
    cfg = Inkling2LoopTextConfig(
        vocab_size=128,
        unpadded_vocab_size=128,
        eos_token_id=2,
        hidden_size=48,
        intermediate_size=24,
        moe_intermediate_size=24,
        num_hidden_layers=24,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=12,
        d_rel=4,
        rel_extent=16,
        sliding_window_size=sliding_window_size,
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=6,
        n_routed_experts=4,
        num_local_experts=4,
        num_experts_per_tok=2,
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        loop_num_passes=3,
        loop_gate_rank=12,
    )
    model = Inkling2LoopForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "query" in name or "static_weight" in name or "e_score_correction_bias" in name:
                p.normal_(0.0, 0.25)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class _MinimalTokenizer:
    """Deterministic integer-token stub tokenizer for CPU LocalInklingGenerator tests."""

    def __init__(self, eos_token_id: int = 2, pad_token_id: int = 0) -> None:
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.padding_side = "left"
        self.chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        toks = [3 + (ord(ch) % 120) for ch in text]
        return toks if toks else [5, 7, 11]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return " ".join(str(int(t)) for t in token_ids)

    def __call__(
        self,
        texts: list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 128,
    ) -> dict[str, torch.Tensor]:
        del return_tensors, padding, truncation
        seqs = [self.encode(t)[:max_length] for t in texts]
        max_w = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), max_w), self.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), max_w), dtype=torch.long)
        for i, s in enumerate(seqs):
            inp[i, max_w - len(s) :] = torch.tensor(s, dtype=torch.long)
            attn[i, max_w - len(s) :] = 1
        return {"input_ids": inp, "attention_mask": attn}


def test_quiet9_swa_layer_mask_respects_attnres_boundaries_and_context() -> None:
    assert QUIET9_PRE_CODA_SWA_LAYERS == (1, 2, 3, 4, 8)
    assert QUIET9_CODA_SWA_LAYERS == (19, 20, 21, 22)
    assert QUIET9_SWA_LAYERS == (1, 2, 3, 4, 8, 19, 20, 21, 22)
    assert len(QUIET9_SWA_LAYERS) == 9

    # Every bypassed layer must avoid AttnRes boundaries (li % 6 == 0) and Full anchors (li % 6 == 5).
    for li in QUIET9_SWA_LAYERS:
        assert li % 6 != 0
        assert li % 6 != 5
    kept = {0, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 23}
    assert kept.isdisjoint(set(QUIET9_SWA_LAYERS))
    assert len(kept | set(QUIET9_SWA_LAYERS)) == 24

    for boundary_li in (0, 6, 12, 18):
        with pytest.raises(ValueError, match="block-boundary"):
            validate_quiet_swa_layers([boundary_li])
        with pytest.raises(ValueError, match="block-boundary"):
            Quiet9SWABypassContext(pre_coda_layers=[boundary_li])

    for full_anchor_li in (5, 11, 17, 23):
        with pytest.raises(ValueError, match="Full-Attention"):
            validate_quiet_swa_layers([full_anchor_li])

    # Quiet9SWABypassContext activates cleanly and restores state even on exception.
    model = _make_mini_inkling24(seed=17)
    adapter = TheseusDraftAdapter(
        model,
        bridge_h_rank=8,
        bridge_h_mlp_rank=8,
        bridge_b12_rank=4,
        bridge_b12_mlp_rank=4,
        coda_lora_r=4,
        exit_adapter_rank=4,
    )
    assert adapter.mode == "target"
    assert adapter.quiet_pre_coda_layers == ()
    with pytest.raises(RuntimeError, match="boom"):
        with adapter.quiet_swa_bypass_context() as ctx:
            assert adapter.mode == "draft_varB"
            assert ctx.is_layer_bypassed(8) is True
            assert ctx.is_layer_bypassed(6) is False
            assert ctx.is_layer_bypassed(12) is False
            assert ctx.is_layer_bypassed(18) is False
            assert adapter.quiet_pre_coda_layers == QUIET9_PRE_CODA_SWA_LAYERS
            raise RuntimeError("boom")
    assert adapter.mode == "target"
    assert adapter.quiet_pre_coda_layers == ()
    adapter.detach_lora_from_model()


def test_frozen_target_bit_exact_invariance_and_sha256_zero_drift() -> None:
    model = _make_mini_inkling24(seed=19)
    before_hashes = snapshot_frozen_target_hashes(model)
    x = torch.randint(0, 128, (1, 14))
    with torch.no_grad():
        pristine = model(input_ids=x, use_cache=False).logits.clone()

    for name, qpre, qcoda in (
        ("VarA2_FullSWA", (), ()),
        ("VarB2_Quiet9_Turbo", QUIET9_PRE_CODA_SWA_LAYERS, QUIET9_CODA_SWA_LAYERS),
    ):
        adapter = TheseusDraftAdapter(
            model,
            quiet_pre_coda_layers=qpre,
            quiet_coda_layers=qcoda,
            bridge_h_rank=16,
            bridge_h_mlp_rank=16,
            bridge_b12_rank=8,
            bridge_b12_mlp_rank=8,
            coda_lora_r=8,
            coda_lora_alpha=8.0,
            quiet_mixer_rank=12,
            exit_adapter_rank=8,
        )
        with torch.no_grad():
            for p in adapter.draft_parameters():
                p.normal_(0.0, 1.5)

        adapter.set_mode("target")
        with torch.no_grad():
            after = model(input_ids=x, use_cache=False).logits
        assert float((pristine - after).abs().max().item()) == 0.0, f"{name} leaked into target!"
        sha_res = verify_frozen_target_hashes(model, before_hashes)
        assert sha_res["drifted"] == 0 and sha_res["missing"] == 0 and sha_res["checked"] == len(before_hashes)

        # Draft forward genuinely differs from target.
        draft_logits, _, _ = adapter.forward_draft(x)
        assert float((pristine - draft_logits).abs().max().item()) > 1e-2

        # Target remains strictly bit-exact after draft forward.
        with torch.no_grad():
            after2 = model(input_ids=x, use_cache=False).logits
        assert float((pristine - after2).abs().max().item()) == 0.0
        adapter.detach_lora_from_model()

    # Confirm SHA-256 guard catches any base parameter mutation.
    with torch.no_grad():
        first_param = next(model.parameters())
        orig = first_param.clone()
        first_param.add_(1.0)
    with pytest.raises(RuntimeError, match="SHA-256 verification failed"):
        verify_frozen_target_hashes(model, before_hashes)
    with torch.no_grad():
        first_param.copy_(orig)


def test_fp64_dume_ridge_closed_form_fit_exactness() -> None:
    torch.manual_seed(42)
    n, d, r_true = 400, 48, 8
    x = torch.randn(n, d, dtype=torch.float32) * 1.7 + 0.5
    true_diag = torch.linspace(-3.0, 4.0, d)
    true_a = torch.randn(r_true, d) * 0.5
    true_b = torch.randn(d, r_true) * 0.5
    true_bias = torch.randn(d) * 2.0
    y = x * true_diag + (x @ true_a.T) @ true_b.T + true_bias + torch.randn(n, d) * 0.01

    sol = fit_diag_plus_lowrank_ridge_fp64(
        x[:300],
        y[:300],
        rank=12,
        ridge_lambda_diag=1e-5,
        x_val=x[300:],
        y_val=y[300:],
        lambda_grid=(1e-5, 1e-3, 1e-1),
    )
    assert sol["train_r2_diag_plus_lr"] > 0.999
    assert sol["val_r2_diag_plus_lr"] > 0.999
    assert sol["train_r2_diag_plus_lr"] > sol["train_r2_diag_only"] > sol["train_r2_raw_identity"]

    bridge = DiagonalLowRankBridge(hidden_size=d, rank=12, mlp_rank=16, num_cross_inputs=2)
    stats = bridge.warmstart_ridge(
        x[:300],
        y[:300],
        ridge_lambda_diag=1e-5,
        x_val=x[300:],
        y_val=y[300:],
        lambda_grid=(1e-5, 1e-3),
    )
    assert stats["val_r2_diag_plus_lr"] > 0.999
    with torch.no_grad():
        pred = bridge(x[300:], cross_inputs=(torch.randn(100, d), torch.randn(100, d)))
        mse = float((pred - y[300:]).pow(2).mean().item())
        assert mse < 5e-3


def test_song2012_ucka_dmnn_sigreg_and_rankme_invariants() -> None:
    torch.manual_seed(123)
    # Construct anisotropic cone activations to exercise pre-centered UCKA stability.
    mean_shift = torch.full((1, 64), 25.0)
    t = torch.randn(48, 64) + mean_shift
    s = (t + 0.35 * torch.randn(48, 64)).detach().requires_grad_(True)

    # Identical inputs -> near-zero UCKA and minimal D-MNN (exact 0 at full support k=N-1, strict min at k=16).
    assert float(precentered_ucka_loss(t, t, row_normalize=True).item()) < 1e-5
    assert float(precentered_ucka_loss(t, t, row_normalize=False).item()) < 1e-5
    assert float(dmnn_loss(t, t, k=t.shape[0] - 1, tau=0.35, center=True).item()) < 1e-5
    assert float(dmnn_loss(t, t, k=16, tau=0.35, center=True).item()) < float(
        dmnn_loss(s, t, k=16, tau=0.35, center=True).item()
    )

    # Positive finite losses & gradients on distinct representations.
    shield = SIGRegManifoldShield(num_slices=64, weight=0.02)
    rep_l, sig_l, stats = theseus2_multi_layer_rep_loss(
        [s, s * 1.15],
        [t, t * 0.85],
        sigreg_shield=shield,
        ucka_weight=1.0,
        dmnn_weight=0.25,
        dmnn_k=16,
        dmnn_tau=0.35,
        sigreg_weight=0.02,
    )
    total = 0.20 * rep_l + sig_l
    total.backward()
    assert torch.isfinite(total).item()
    assert s.grad is not None and torch.isfinite(s.grad).all().item()
    assert float(s.grad.abs().sum().item()) > 0.0
    assert stats["ucka_loss"] > 0.0 and stats["dmnn_loss"] > 0.0 and stats["sigreg_loss"] >= 0.0

    # RankMe cleanly separates isotropic full-rank from collapsed rank-2 matrices.
    rng = np.random.default_rng(7)
    x_iso = rng.standard_normal((128, 32))
    x_low = rng.standard_normal((128, 2)) @ rng.standard_normal((2, 32))
    assert compute_rankme(x_iso) > 20.0
    assert compute_rankme(x_low) < 3.0


def test_cached_prefix_equivalence_and_draft_only_gradients() -> None:
    model = _make_mini_inkling24(seed=43)
    x = torch.randint(0, 128, (1, 20))
    shield = SIGRegManifoldShield(num_slices=32, weight=0.02)

    for name, qpre, qcoda, mode in (
        ("VarA2_FullSWA", (), (), "draft_varA"),
        ("VarB2_Quiet9_Turbo", QUIET9_PRE_CODA_SWA_LAYERS, QUIET9_CODA_SWA_LAYERS, "draft_varB"),
    ):
        adapter = TheseusDraftAdapter(
            model,
            quiet_pre_coda_layers=qpre,
            quiet_coda_layers=qcoda,
            bridge_h_rank=16,
            bridge_h_mlp_rank=16,
            bridge_b12_rank=8,
            bridge_b12_mlp_rank=8,
            coda_lora_r=8,
            coda_lora_alpha=8.0,
            quiet_mixer_rank=12,
            exit_adapter_rank=8,
        )
        with torch.no_grad():
            for p in adapter.draft_parameters():
                p.normal_(0.0, 0.08)

        h_p0, bs_p0 = adapter.extract_prefix_l0_l17(x, quiet_pre_layers=qpre)
        if name == "VarB2_Quiet9_Turbo":
            h_full, _ = adapter.extract_prefix_l0_l17(x, quiet_pre_layers=())
            h_q15, _ = adapter.extract_prefix_l0_l17(x, quiet_pre_layers=QUIET15_PRE_CODA_SWA_LAYERS)
            assert float((h_full - h_p0).abs().max().item()) > 1e-3
            assert float((h_p0 - h_q15).abs().max().item()) > 1e-3

        with adapter.mode_context(mode), torch.no_grad():
            out_cached = adapter.run_coda_from_cached(
                h_p0, bs_p0, use_bridge=True, use_exit_adapter=True, quiet_coda_swa=(mode == "draft_varB")
            )
        logits_full, _, _ = adapter.forward_draft(x, cache=None, mode=mode)
        assert float((out_cached["logits"] - logits_full).abs().max().item()) < 1e-5

        # Gradients flow ONLY to draft parameters, ZERO to frozen base model weights.
        ts = adapter.extract_teacher_3pass_states(x)
        with torch.no_grad():
            t_logits = adapter.logit_softcap(adapter.lm_head(ts["h_final_p2"]).float())[0]

        with adapter.mode_context(mode):
            out = adapter.run_coda_from_cached(
                h_p0, bs_p0, use_bridge=True, use_exit_adapter=True, quiet_coda_swa=(mode == "draft_varB")
            )
            loss_kl, _ = forward_kl_mixture_loss(out["logits"][0], t_logits)
            rep_l, sig_l, _ = theseus2_multi_layer_rep_loss(
                [out["h_L17"][0], out["h_L20"][0], out["h_L23"][0]],
                [ts["h_L17_p2"][0], ts["h_L20_p2"][0], ts["h_L23_p2"][0]],
                sigreg_shield=shield,
            )
            loss = loss_kl + 0.20 * rep_l + sig_l
            loss.backward()

        draft_ids = {id(p) for p in adapter.draft_parameters()}
        for p in adapter.draft_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all().item()
        for p in model.parameters():
            if id(p) not in draft_ids:
                assert p.grad is None, f"{name}: frozen target weight received gradient!"
        adapter.detach_lora_from_model()


@pytest.mark.parametrize("draft_k", [4, 5, 6])
def test_lossless_bit_exact_greedy_speculative_decoding_across_swa_window(draft_k: int) -> None:
    model = _make_mini_inkling24(seed=59, sliding_window_size=16)
    prompt = torch.randint(3, 127, (1, 12))

    ref_adapter = TheseusDraftAdapter(
        model,
        bridge_h_rank=16,
        bridge_h_mlp_rank=16,
        bridge_b12_rank=8,
        bridge_b12_mlp_rank=8,
        coda_lora_r=8,
        exit_adapter_rank=8,
    )
    base_res = baseline_generate_3pass(ref_adapter, prompt, max_new_tokens=36, temperature=0.0, eos_token_id=2)
    ref_adapter.detach_lora_from_model()

    configs = (
        ("VarA2_FullSWA_sep", (), (), "draft_varA", False),
        ("VarA2_FullSWA_shared", (), (), "draft_varA", True),
        ("VarB2_Quiet9_sep", QUIET9_PRE_CODA_SWA_LAYERS, QUIET9_CODA_SWA_LAYERS, "draft_varB", False),
    )
    for name, qpre, qcoda, mode, shared in configs:
        adapter = TheseusDraftAdapter(
            model,
            quiet_pre_coda_layers=qpre,
            quiet_coda_layers=qcoda,
            bridge_h_rank=16,
            bridge_h_mlp_rank=16,
            bridge_b12_rank=8,
            bridge_b12_mlp_rank=8,
            coda_lora_r=8,
            coda_lora_alpha=8.0,
            quiet_mixer_rank=12,
            exit_adapter_rank=8,
        )
        with torch.no_grad():
            for p in adapter.draft_parameters():
                p.normal_(0.0, 0.35)
        spec_res = theseus_speculative_generate(
            adapter,
            prompt,
            draft_mode=mode,
            draft_k=draft_k,
            max_new_tokens=36,
            temperature=0.0,
            eos_token_id=2,
            shared_l0_l17=shared,
        )
        assert adapter.mode == "target"
        assert spec_res.tokens == base_res.tokens, f"{name} k={draft_k} mismatch"
        adapter.detach_lora_from_model()


def test_full_gamma_bonus_acceptance_path_exact() -> None:
    model = _make_mini_inkling24(seed=303, sliding_window_size=16)
    model.config.loop_num_passes = 1
    model.model.config.loop_num_passes = 1
    adapter = TheseusDraftAdapter(
        model,
        bridge_h_rank=8,
        bridge_h_mlp_rank=8,
        bridge_b12_rank=4,
        bridge_b12_mlp_rank=4,
        coda_lora_r=4,
        exit_adapter_rank=4,
    )
    prompt = torch.randint(3, 127, (1, 12))
    base_res = baseline_generate_3pass(adapter, prompt, max_new_tokens=32, temperature=0.0, eos_token_id=None)
    for shared in (False, True):
        spec_res = theseus_speculative_generate(
            adapter,
            prompt,
            draft_mode="draft_zero_shot",
            draft_k=4,
            max_new_tokens=32,
            temperature=0.0,
            eos_token_id=None,
            shared_l0_l17=shared,
        )
        assert spec_res.realized_alpha == 1.0
        assert spec_res.tokens == base_res.tokens
    adapter.detach_lora_from_model()


@pytest.mark.parametrize("top_p", [1.0, 0.85])
def test_leviathan_rejection_sampling_exact_distribution_parity(top_p: float) -> None:
    vocab = 8
    draft_logits = torch.tensor([2.0, 1.5, 0.2, -0.5, -1.0, 0.8, -0.2, 1.1])
    target_logits = torch.tensor([0.3, 2.2, 1.4, 0.1, -0.3, -0.8, 1.8, -0.4])
    temp = 0.7

    def _dist(logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits / temp, dim=-1)
        if top_p < 1.0:
            s_p, s_i = torch.sort(probs, descending=True)
            rem = (torch.cumsum(s_p, dim=-1) - s_p) > top_p
            rem[0] = False
            f_s = s_p.masked_fill(rem, 0.0)
            out = torch.zeros_like(probs)
            out.scatter_(0, s_i, f_s / f_s.sum())
            return out
        return probs

    p_true = _dist(draft_logits)
    q_true = _dist(target_logits)

    gen = torch.Generator().manual_seed(12345)
    n_draws = 30000
    counts = torch.zeros(vocab, dtype=torch.float64)
    n_acc = 0
    for _ in range(n_draws):
        d_tok = int(torch.multinomial(p_true, 1, generator=gen).item())
        committed, acc = verify_draft_tokens_exact(
            [d_tok],
            [draft_logits],
            torch.stack([target_logits, target_logits], dim=0),
            temperature=temp,
            top_p=top_p,
            generator=gen,
        )
        counts[committed[0]] += 1.0
        n_acc += acc

    emp_q = counts / n_draws
    tvd = float(0.5 * (emp_q - q_true.double()).abs().sum().item())
    expected_alpha = float(torch.minimum(p_true, q_true).sum().item())
    emp_alpha = n_acc / n_draws
    assert tvd < 0.012
    assert abs(emp_alpha - expected_alpha) < 0.015


def test_load_theseus_draft_adapter_both_variants_with_and_without_metadata(tmp_path: Path) -> None:
    model = _make_mini_inkling24(seed=83)
    x = torch.randint(0, 128, (1, 10))

    cases = (
        (
            "theseus2_1p_quiet9_turbo.safetensors",
            QUIET9_PRE_CODA_SWA_LAYERS,
            QUIET9_CODA_SWA_LAYERS,
            "quiet9_turbo",
            44,
        ),
        ("theseus2_1p_fullswa.safetensors", (), (), "fullswa", 76),
    )
    for filename, qpre, qcoda, expected_variant, expected_nkeys in cases:
        adapter = TheseusDraftAdapter(
            model,
            quiet_pre_coda_layers=qpre,
            quiet_coda_layers=qcoda,
            bridge_h_rank=16,
            bridge_h_mlp_rank=16,
            bridge_b12_rank=8,
            bridge_b12_mlp_rank=8,
            coda_lora_r=8,
            coda_lora_alpha=8.0,
            quiet_mixer_rank=12,
            exit_adapter_rank=8,
        )
        with torch.no_grad():
            for p in adapter.draft_parameters():
                p.normal_(0.0, 0.2)
        adapter.cast_draft_weights(torch.bfloat16)
        logits_before, _, _ = adapter.forward_draft(x)

        # 1. Save WITHOUT metadata (exact match to pre-existing Iter-3A checkpoints).
        tensors = adapter.export_draft_tensors(dtype=torch.bfloat16)
        assert len(tensors) == expected_nkeys
        cfg = infer_theseus_draft_config(tensors, metadata=None, checkpoint_path=filename)
        assert cfg.variant == expected_variant
        raw_path = tmp_path / filename
        save_file(tensors, str(raw_path))

        # 2. Save WITH provenance metadata via save_theseus_draft_adapter into a subdirectory.
        meta_dir = tmp_path / f"dir_{expected_variant}"
        save_theseus_draft_adapter(adapter, meta_dir / filename, dtype=torch.bfloat16)
        adapter.detach_lora_from_model()

        # Reload raw (no metadata) and directory (with metadata) and verify max_abs == 0.0!
        for reload_target in (raw_path, meta_dir):
            loaded = load_theseus_draft_adapter(model, reload_target, dtype=torch.bfloat16)
            assert loaded.variant == expected_variant
            assert loaded.mode == "target"
            logits_after, _, _ = loaded.forward_draft(x)
            assert float((logits_before - logits_after).abs().max().item()) == 0.0
            loaded.detach_lora_from_model()


def test_batched_onpolicy_3pass_matches_bs1_and_trainer_e2e(tmp_path: Path) -> None:
    model = _make_mini_inkling24(seed=71, sliding_window_size=32)
    tokenizer = _MinimalTokenizer(eos_token_id=2, pad_token_id=0)
    adapter = TheseusDraftAdapter(
        model,
        bridge_h_rank=8,
        bridge_h_mlp_rank=8,
        bridge_b12_rank=4,
        bridge_b12_mlp_rank=4,
        coda_lora_r=4,
        exit_adapter_rank=4,
    )
    prompts = [[5, 11, 23, 37, 41, 53], [3, 9, 14, 19, 28, 33, 45, 51, 62]]
    batched = generate_onpolicy_batched_3pass(adapter, prompts, max_new_tokens=10, temperature=0.0, eos_token_id=2)
    for i, p in enumerate(prompts):
        ref = baseline_generate_3pass(
            adapter, torch.tensor([p], dtype=torch.long), max_new_tokens=10, temperature=0.0, eos_token_id=2
        )
        assert batched[i] == ref.tokens
    adapter.detach_lora_from_model()

    # End-to-end mini CPU run of train_theseus_draft_from_model for both variants!
    train_rows = (
        [
            {
                "id": f"k{i}",
                "domain": "kernel",
                "sub_bucket": "kernel_comp",
                "formatted_text": f"kernel_prog_{i} " * 4,
                "eval_start_token": 4,
            }
            for i in range(4)
        ]
        + [
            {
                "id": f"m{i}",
                "domain": "math",
                "sub_bucket": "math_comp",
                "formatted_text": f"math_deriv_{i} " * 4,
                "eval_start_token": 4,
            }
            for i in range(2)
        ]
        + [
            {
                "id": "g0",
                "domain": "general",
                "sub_bucket": "general_chat_cot",
                "formatted_text": "solve 2+2=",
                "needs_onpolicy_gen": True,
            }
        ]
    )
    val_rows = [
        {
            "id": "vk0",
            "domain": "kernel",
            "sub_bucket": "kernel_comp",
            "formatted_text": "val_kernel_prog " * 4,
            "eval_start_token": 4,
        },
        {
            "id": "vm0",
            "domain": "math",
            "sub_bucket": "math_comp",
            "formatted_text": "val_math_prog " * 4,
            "eval_start_token": 4,
        },
    ]
    summary = train_theseus_draft.train_theseus_draft_from_model(
        model,
        tokenizer,
        train_rows=train_rows,
        val_rows=val_rows,
        output_dir=tmp_path / "trained",
        variant="both",
        bridge_h_rank=8,
        bridge_h_mlp_rank=8,
        bridge_b12_rank=4,
        bridge_b12_mlp_rank=4,
        coda_lora_r=4,
        coda_lora_alpha=4.0,
        quiet_mixer_rank=6,
        exit_adapter_rank=4,
        stage1a_steps=2,
        stage1b_steps=2,
        onpolicy_max_new_tokens=8,
        save_dtype=torch.bfloat16,
        seed=42,
    )
    assert set(summary["results"].keys()) == {"fullswa", "quiet9_turbo"}
    for vname in ("fullswa", "quiet9_turbo"):
        res = summary["results"][vname]
        assert Path(res["checkpoint_path"]).is_file()
        assert res["frozen_target_sha256"]["drifted"] == 0
        reloaded = load_theseus_draft_adapter(model, res["checkpoint_path"], dtype=torch.bfloat16)
        assert reloaded.variant == vname
        reloaded.detach_lora_from_model()

    # Verify trainer CLI parser accepts standard options cleanly.
    cli_args = train_theseus_draft.parse_args(
        [
            "--model",
            "dummy-model",
            "--train-jsonl",
            "train.jsonl",
            "--output-dir",
            str(tmp_path / "out"),
            "--variant",
            "quiet9_turbo",
        ]
    )
    assert cli_args.variant == "quiet9_turbo"
    assert cli_args.allow_tf32 is False


def test_cli_and_local_hf_generator_opt_in_plumbing(tmp_path: Path) -> None:
    # 1. Default eval_kernelforge CLI has theseus_draft_path=None and theseus_draft_k=None (zero change when unset).
    args_default = eval_kernelforge.parse_args(["--dataset", "dummy.jsonl"])
    assert args_default.theseus_draft_path is None
    assert args_default.theseus_draft_k is None

    # 2. Both kebab-case and snake_case flags parse cleanly.
    args_kebab = eval_kernelforge.parse_args(
        ["--dataset", "dummy.jsonl", "--theseus-draft-path", "/tmp/draft.safetensors", "--theseus-draft-k", "6"]
    )
    assert args_kebab.theseus_draft_path == "/tmp/draft.safetensors"
    assert args_kebab.theseus_draft_k == 6

    args_snake = eval_kernelforge.parse_args(
        ["--dataset", "dummy.jsonl", "--theseus_draft_path", "/tmp/draft2.safetensors", "--theseus_draft_k", "4"]
    )
    assert args_snake.theseus_draft_path == "/tmp/draft2.safetensors"
    assert args_snake.theseus_draft_k == 4

    # 3. End-to-end LocalInklingGenerator with opt-in Theseus draft matches baseline greedy output bit-for-bit.
    model = _make_mini_inkling24(seed=101, sliding_window_size=16)
    tokenizer = _MinimalTokenizer(eos_token_id=2, pad_token_id=0)

    # Save a Quiet-9 checkpoint to disk and detach.
    tmp_adapter = TheseusDraftAdapter(
        model,
        quiet_pre_coda_layers=QUIET9_PRE_CODA_SWA_LAYERS,
        quiet_coda_layers=QUIET9_CODA_SWA_LAYERS,
        bridge_h_rank=12,
        bridge_h_mlp_rank=12,
        bridge_b12_rank=6,
        bridge_b12_mlp_rank=6,
        coda_lora_r=4,
        quiet_mixer_rank=8,
        exit_adapter_rank=4,
    )
    ckpt_path = save_theseus_draft_adapter(
        tmp_adapter, tmp_path / "theseus2_1p_quiet9_turbo.safetensors", dtype=torch.float32
    )
    tmp_adapter.detach_lora_from_model()

    # Baseline LocalInklingGenerator (theseus_draft_path=None) -> standard path, no theseus_speculative key.
    gen_base = local_hf_generator.LocalInklingGenerator(
        model,
        tokenizer,
        system_prompt="",
        batch_size=2,
        temperature=0.0,
        max_tokens_override=14,
        compact_finished=False,
    )
    prompts = ["alpha beta gamma delta", "hello world test prompt"]
    base_outputs = gen_base(prompts)
    base_summary = gen_base.get_generation_summary()
    assert "theseus_speculative" not in base_summary

    # Opt-in Theseus LocalInklingGenerator -> exact greedy parity + speculative telemetry + target mode restored!
    gen_spec = local_hf_generator.LocalInklingGenerator(
        model,
        tokenizer,
        system_prompt="",
        batch_size=2,
        temperature=0.0,
        max_tokens_override=14,
        compact_finished=False,
        theseus_draft_path=str(ckpt_path),
        theseus_draft_k=4,
    )
    spec_outputs = gen_spec(prompts)
    spec_summary: dict[str, Any] = gen_spec.get_generation_summary()
    assert spec_outputs == base_outputs
    assert "theseus_speculative" in spec_summary
    assert spec_summary["theseus_speculative"]["variant"] == "quiet9_turbo"
    assert spec_summary["theseus_speculative"]["draft_k"] == 4
    assert spec_summary["theseus_speculative"]["rounds"] > 0
    assert gen_spec._theseus_adapter.mode == "target"
    gen_spec._theseus_adapter.detach_lora_from_model()


def test_extract_teacher_3pass_states_mimimo_cache_offset_parity() -> None:
    """``extract_teacher_3pass_states`` must pass exact ``cache_offset`` so MiMiMo control matches target 0.0."""
    model = _make_mini_inkling24(seed=303, sliding_window_size=16)
    looped_l2e = {li: [0, 1] for li in (7, 8, 9, 10, 11, 13, 14, 15, 16, 17)}
    ctrl = MiMiMoPassUntiedController(
        model,
        looped_layer_to_experts=looped_l2e,
        enable_pass_router=True,
        enable_pass2_msg_gate=True,
        msg_gate_rank=4,
        msg_gate_alpha=8.0,
    )
    torch.manual_seed(304)
    with torch.no_grad():
        for mod in ctrl.router_deltas.values():
            mod.delta_w.normal_(0.0, 0.25)
            mod.delta_b.uniform_(-0.1, 0.0)
        assert ctrl.pass2_msg_gate is not None
        for mod in ctrl.pass2_msg_gate.deltas.values():
            mod.lora_A.normal_(0.0, 0.25)
            mod.lora_B.normal_(0.0, 0.25)
    for p in ctrl.control_parameters():
        p.requires_grad_(False)
    ctrl.install()
    ctrl.control_enabled = True

    try:
        inp = torch.randint(3, 120, (1, 18), dtype=torch.long)
        with torch.no_grad():
            ref_logits = model(input_ids=inp, use_cache=False).logits.detach().float()

        adapter = TheseusDraftAdapter(
            model,
            quiet_pre_coda_layers=QUIET9_PRE_CODA_SWA_LAYERS,
            quiet_coda_layers=QUIET9_CODA_SWA_LAYERS,
            bridge_h_rank=8,
            bridge_h_mlp_rank=8,
            bridge_b12_rank=8,
            bridge_b12_mlp_rank=8,
            coda_lora_r=4,
            quiet_mixer_rank=8,
            exit_adapter_rank=8,
        )
        try:
            with torch.no_grad():
                ts = adapter.extract_teacher_3pass_states(inp)
                ext_logits = adapter.logit_softcap(adapter.lm_head(ts["h_final_p2"]).float())
            max_abs = float((ext_logits - ref_logits).abs().max().item())
            assert max_abs == 0.0, f"Expected bit-exact 0.0 teacher extraction parity with MiMiMo, got {max_abs}"
        finally:
            adapter.detach_lora_from_model()
    finally:
        ctrl.uninstall()


def test_static_conv_w_lag_inference_mode_cache_safe_for_autograd() -> None:
    """Caching ``_static_conv_w_lag`` under ``torch.inference_mode()`` must remain safe for later autograd."""

    class _SaveForBackwardCheck(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, w_lag: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(w_lag)
            return x * w_lag[0, 0]

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
            (w_lag,) = ctx.saved_tensors
            return grad_out * w_lag[0, 0], None

    conv = torch.nn.Conv1d(8, 8, kernel_size=4, groups=8, bias=False)
    conv.weight.requires_grad_(False)

    with torch.inference_mode():
        w_inf = _static_conv_w_lag(conv, conv.weight)
        assert not w_inf.is_inference()

    w_grad_ctx = _static_conv_w_lag(conv, conv.weight)
    assert not w_grad_ctx.is_inference()
    x = torch.randn(2, 8, requires_grad=True)
    out = _SaveForBackwardCheck.apply(x, w_grad_ctx)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_short_and_dynamic_conv_record_past_cuda_guard_no_attr_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """``record_past=True`` on CUDA must bypass Triton cached-prefill cleanly for both ShortConv & DynamicShortConv."""
    monkeypatch.setattr(inkling2_mod, "fused_short_conv_enabled", lambda: True)

    fake_x = SimpleNamespace(shape=(1, 8, 16), is_cuda=True, dtype=torch.bfloat16)
    fake_cache = SimpleNamespace(layers=[SimpleNamespace(record_past=True)])

    # 1. Static ShortConvolution (has conv1d, NO static_weight): must fall through to upstream without AttributeError.
    upstream_calls: list[str] = []

    def _fake_upstream_static(self_mod: Any, hs: Any, dyn: Any, **kw: Any) -> str:
        del self_mod, hs, dyn, kw
        upstream_calls.append("static")
        return "static_ok"

    static_mod = SimpleNamespace(
        conv1d=torch.nn.Conv1d(16, 16, kernel_size=4, groups=16, bias=False),
        conv_kernel_size=4,
        layer_idx=0,
        conv_idx=0,
    )
    wrapped_static = _short_convolution_forward(_fake_upstream_static)
    assert wrapped_static(static_mod, fake_x, None, cache=fake_cache, conv_mask=None, cache_offset=0) == "static_ok"

    # 2. DynamicShortConvolution (has static_weight + weight_proj, NO conv1d): must fall through to upstream cleanly.
    def _fake_upstream_dynamic(self_mod: Any, hs: Any, dyn: Any, **kw: Any) -> str:
        del self_mod, hs, dyn, kw
        upstream_calls.append("dynamic")
        return "dynamic_ok"

    dynamic_mod = SimpleNamespace(
        static_weight=torch.nn.Parameter(torch.zeros(4, 16, dtype=torch.bfloat16), requires_grad=False),
        weight_proj=torch.nn.Linear(16, 8, bias=False),
        conv_kernel_size=4,
        num_heads=2,
        layer_idx=0,
        conv_idx=0,
    )
    wrapped_dynamic = _dynamic_short_convolution_forward(_fake_upstream_dynamic)
    assert (
        wrapped_dynamic(dynamic_mod, fake_x, fake_x, cache=fake_cache, conv_mask=None, cache_offset=0) == "dynamic_ok"
    )
    assert upstream_calls == ["static", "dynamic"]


def test_train_theseus_draft_cli_accepts_model_id_mimimo_and_stacked_expert_loras(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``train_theseus_draft.py`` CLI accepts --model-id alias, --mimimo-control-plane-path, and stacked --expert-lora-path."""
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text('{"id": "row0", "text": "hello world"}\n', encoding="utf-8")
    out_dir = tmp_path / "theseus_out"

    args = train_theseus_draft.parse_args(
        [
            "--model-id",
            "thinkingmachines/Inkling-2-Mini",
            "--adapter-path",
            "/tmp/arm1a",
            "--expert-lora-path",
            "/tmp/iter2c,/tmp/w51b,/tmp/w52",
            "--mimimo-control-plane-path",
            "/tmp/w52_ctrl",
            "--train-jsonl",
            str(train_jsonl),
            "--output-dir",
            str(out_dir),
            "--variant",
            "quiet9_turbo",
            "--device",
            "cpu",
        ]
    )
    assert args.model == "thinkingmachines/Inkling-2-Mini"
    assert args.expert_lora_path == "/tmp/iter2c,/tmp/w51b,/tmp/w52"
    assert args.mimimo_control_plane_path == "/tmp/w52_ctrl"
    assert args.expert_lora_merge_mode == "bf16_rtn"

    captured_load_kwargs: dict[str, Any] = {}

    def _fake_load(**kwargs: Any) -> tuple[Any, Any]:
        captured_load_kwargs.update(kwargs)
        return _make_mini_inkling24(seed=5), _MinimalTokenizer()

    def _fake_train(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"total_wall_s": 0.01}

    monkeypatch.setattr(train_theseus_draft, "_load_target_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(train_theseus_draft, "train_theseus_draft_from_model", _fake_train)

    rc = train_theseus_draft.main(
        [
            "--model-id",
            "thinkingmachines/Inkling-2-Mini",
            "--expert-lora-path",
            "/tmp/iter2c,/tmp/w51b,/tmp/w52",
            "--mimimo-control-plane-path",
            "/tmp/w52_ctrl",
            "--train-jsonl",
            str(train_jsonl),
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert captured_load_kwargs["model_id"] == "thinkingmachines/Inkling-2-Mini"
    assert captured_load_kwargs["expert_lora_path"] == "/tmp/iter2c,/tmp/w51b,/tmp/w52"
    assert captured_load_kwargs["mimimo_control_plane_path"] == "/tmp/w52_ctrl"


def test_theseus_resolve_checkpoint_file_supports_hf_repo_id_and_multi_safetensors_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub  # noqa: PLC0415

    from halo.environments.tasks.kernelforge.theseus_spec_decode import _resolve_checkpoint_file  # noqa: PLC0415

    # 1. Option-A directory containing base model shards + MiMiMo sidecar + Theseus sidecar resolves cleanly.
    opt_a_dir = tmp_path / "option_a_repo"
    opt_a_dir.mkdir(parents=True, exist_ok=True)
    save_file({"w": torch.zeros(2)}, str(opt_a_dir / "model-00001-of-00002.safetensors"))
    save_file({"c": torch.zeros(2)}, str(opt_a_dir / "mimimo_control_model.safetensors"))
    theseus_file = opt_a_dir / "theseus2_w52_mimimo_quiet9_turbo.safetensors"
    save_file({"t": torch.zeros(2)}, str(theseus_file))
    assert _resolve_checkpoint_file(opt_a_dir) == theseus_file

    # 2. HF repo ID (`org/repo`) delegates to huggingface_hub.snapshot_download.
    snap_calls: list[dict[str, Any]] = []

    def _fake_snapshot_download(**kwargs: Any) -> str:
        snap_calls.append(dict(kwargs))
        return str(opt_a_dir)

    hub_calls: list[dict[str, Any]] = []

    def _fake_hf_hub_download(**kwargs: Any) -> str:
        hub_calls.append(dict(kwargs))
        return str(theseus_file)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf_hub_download)

    assert _resolve_checkpoint_file("abayb/inkling2-mini-kernelforge-w52-mimimo") == theseus_file
    assert snap_calls and snap_calls[0]["repo_id"] == "abayb/inkling2-mini-kernelforge-w52-mimimo"

    # 3. Direct repo/filename reference delegates to hf_hub_download.
    assert (
        _resolve_checkpoint_file(
            "abayb/inkling2-mini-kernelforge-w52-mimimo/theseus2_w52_mimimo_quiet9_turbo.safetensors"
        )
        == theseus_file
    )
    assert hub_calls and hub_calls[0]["repo_id"] == "abayb/inkling2-mini-kernelforge-w52-mimimo"
    assert hub_calls[0]["filename"] == "theseus2_w52_mimimo_quiet9_turbo.safetensors"


def test_local_hf_generator_hf_m8_fast_snapshot_resolve_and_theseus_batch_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging  # noqa: PLC0415

    import huggingface_hub  # noqa: PLC0415

    # 1. _resolve_m8_fast_checkpoint_dir resolves HF repo ID from local HF cache.
    snap_dir = tmp_path / "hf_snap"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "m8_fast_merge_meta.json").write_text('{"mode": "m8_fast"}\n', encoding="utf-8")

    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda repo_id, revision=None, local_files_only=False: str(snap_dir),
    )
    resolved = local_hf_generator._resolve_m8_fast_checkpoint_dir("abayb/w52-mimimo-merged")
    assert resolved == snap_dir

    # 2. LocalInklingGenerator emits a clear warning when Theseus 2.0 is combined with batch_size > 1 or compile_decode.
    model = _make_mini_inkling24(seed=29)
    tok = _MinimalTokenizer()
    adapter = TheseusDraftAdapter(
        model,
        bridge_h_rank=8,
        bridge_h_mlp_rank=8,
        bridge_b12_rank=4,
        bridge_b12_mlp_rank=4,
        coda_lora_r=4,
        exit_adapter_rank=4,
        attach_coda_lora=False,
    )
    model._theseus_draft_adapter = adapter

    with caplog.at_level(logging.WARNING, logger=local_hf_generator.logger.name):
        _gen_warn = local_hf_generator.LocalInklingGenerator(
            model,
            tok,
            batch_size=16,
            compile_decode_mode="default",
        )
    assert any("eager bs=1 (DynamicCache)" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=local_hf_generator.logger.name):
        _gen_clean = local_hf_generator.LocalInklingGenerator(
            model,
            tok,
            batch_size=1,
            compile_decode_mode=None,
        )
    assert not any("eager bs=1 (DynamicCache)" in rec.message for rec in caplog.records)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
