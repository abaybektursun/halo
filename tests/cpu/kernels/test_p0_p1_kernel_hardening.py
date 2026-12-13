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

"""CPU regression tests for P0/P1 kernel, model-wiring, Theseus rollback, and verifier hardening."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers.cache_utils import StaticSlidingWindowLayer

from halo.distributed.context_parallel.families import _resolve_fusable_qk_rms_norms
from halo.environments.tasks.kernelforge.compiled_theseus_static import (
    StaticCacheRollbackManager,
    reset_static_cache_preserving_addresses,
)
from halo.environments.tasks.kernelforge.search_space import resolve_hardware_spec
from halo.environments.tasks.kernelforge.zygote_verifier import resolve_verifier_hardware_spec
from halo.kernels import (
    block_attn_residual,
    circular_swa,
    cohere2_topk_sigmoid_router,
    distillation_divergences,
    doc_short_conv,
    ep_group_limited_topk,
    ep_softmax_topk_router,
    fused_glu,
    fused_profile,
    fused_rope_qk_norm,
    glm5_dsa_indexer_scores,
    grpo_score_centering,
    inkling2_gated_out_proj,
    inkling2_l2clip_norms,
    inkling2_moe_fused_swiglu,
    inkling2_topk_router,
    message_gate,
    mtp_draft_acceptance,
    muse_spark_residual_gate,
    nemotron_h_gated_rmsnorm,
    qsa_block_scores_select,
    qwen4_ple_gate_norm,
    selective_logprobs,
    short_conv,
    zaya_cca_conv,
)
from halo.kernels.circular_swa import disable_circular_swa_on_cache, install_circular_swa_patches
from halo.kernels.lowp import block_fp8_triton
from halo.models.families import inkling2
from halo.models.families.qwen4_exp import sparse_attention as qsa_mod
from tests.common.repo import load_script_module

REPO_ROOT = Path(__file__).resolve().parents[3]


class _FakeCudaDTensor(torch.Tensor):
    """Minimal torch.Tensor subclass simulating a CUDA DTensor on CPU-only hosts."""

    @staticmethod
    def __new__(cls, elem: torch.Tensor):
        return torch.Tensor._make_subclass(cls, elem, elem.requires_grad)

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _make_fake_cuda_dtensor(shape: tuple[int, ...], *, dtype: torch.dtype = torch.float32) -> _FakeCudaDTensor:
    return _FakeCudaDTensor(torch.randn(shape, dtype=dtype))


# ---------------------------------------------------------------------------
# F-01: Atomic-free deterministic K20 (inkling2_l2clip_norms.py)
# ---------------------------------------------------------------------------


def test_f01_k20_l2clip_norms_is_strictly_atomic_free() -> None:
    path = REPO_ROOT / "halo/kernels/inkling2_l2clip_norms.py"
    src = path.read_text()
    assert "atomic_add" not in src
    assert "tl.atomic" not in src

    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("atomic"):
            raise AssertionError(f"Found forbidden Triton atomic call: {node.attr}")

    assert "NUM_SPLITS" in inkling2_l2clip_norms._l2clip_norm_bwd_large_k.arg_names
    assert "ds_part_ptr" in inkling2_l2clip_norms._l2clip_norm_bwd_large_k.arg_names
    assert "NUM_SPLITS" in inkling2_l2clip_norms._reduce_dscale_k.arg_names


# ---------------------------------------------------------------------------
# F-02: DTensor / FSDP2 / LoRA / hook guards across kernels & model wiring
# ---------------------------------------------------------------------------


def test_f02_plain_cuda_tensor_guards_reject_dtensor_subclasses() -> None:
    dt = _make_fake_cuda_dtensor((4, 8))
    dt_param = nn.Parameter(_make_fake_cuda_dtensor((4, 8)))

    modules_with_helper = [
        block_attn_residual,
        cohere2_topk_sigmoid_router,
        distillation_divergences,
        doc_short_conv,
        ep_group_limited_topk,
        fused_glu,
        fused_rope_qk_norm,
        grpo_score_centering,
        inkling2_moe_fused_swiglu,
        inkling2_topk_router,
        message_gate,
        muse_spark_residual_gate,
        qsa_block_scores_select,
        short_conv,
        zaya_cca_conv,
        block_fp8_triton,
    ]
    for mod in modules_with_helper:
        assert mod._is_plain_cuda_tensor(dt) is False, f"{mod.__name__} accepted DTensor"
        assert mod._is_plain_cuda_tensor(dt_param) is False, f"{mod.__name__} accepted Parameter(DTensor)"

    # Already-guarded kernels must also reject fake CUDA DTensors.
    assert inkling2_gated_out_proj._can_use_triton_gated_out_proj(dt, dt) is False
    assert inkling2_l2clip_norms._can_use_triton_l2clip_norm(dt, None, None, 1.0, 8192.0, 1e-6) is False
    assert block_fp8_triton.can_use_triton_block_fp8(dt) is False
    assert block_fp8_triton.can_use_triton_block_fp8(dt_param) is False


def test_f02_inkling2_experts_eager_branch_guards_lora_hooks_and_dtensor(monkeypatch: pytest.MonkeyPatch) -> None:
    fused_calls: list[int] = []
    upstream_calls: list[int] = []

    def fake_fused(*_args, **_kwargs):
        fused_calls.append(1)
        return torch.zeros(2, 4)

    def fake_upstream(_self, hidden_states, _idx, _wts):
        upstream_calls.append(1)
        return torch.zeros_like(hidden_states)

    monkeypatch.setattr(inkling2, "fused_inkling2_moe_swiglu", fake_fused)
    monkeypatch.setattr(inkling2, "fused_moe_swiglu_enabled", lambda: True)

    wrapped = inkling2._experts_forward(fake_upstream)

    class _Act(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_softcap = SimpleNamespace(softcap=4.0)
            self.up_softcap = SimpleNamespace(softcap=25.0)

    class _Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(2, 8, 4))
            self.down_proj = nn.Parameter(torch.randn(2, 4, 4))
            self.act_fn = _Act()

    # 1. DTensor input (with is_cuda=True) must bypass fused and call upstream.
    mod = _Experts()
    dt_h = _make_fake_cuda_dtensor((2, 4))
    idx = torch.zeros((2, 1), dtype=torch.long)
    wts = torch.ones((2, 1))
    wrapped(mod, dt_h, idx, wts)
    assert fused_calls == []
    assert len(upstream_calls) == 1

    # 2. LoRA attributes (base_layer / lora_A) & hooks must also bypass fused even if tensors report is_cuda=True.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    h_plain = torch.randn(2, 4)

    mod_lora = _Experts()
    mod_lora.lora_A = nn.Identity()
    wrapped(mod_lora, h_plain, idx, wts)
    assert fused_calls == []

    mod_base = _Experts()
    mod_base.base_layer = nn.Identity()
    wrapped(mod_base, h_plain, idx, wts)
    assert fused_calls == []

    mod_bwd_hook = _Experts()
    mod_bwd_hook.register_full_backward_hook(lambda _m, _gi, _go: None)
    wrapped(mod_bwd_hook, h_plain, idx, wts)
    assert fused_calls == []

    mod_act_hook = _Experts()
    mod_act_hook.act_fn.register_forward_hook(lambda _m, _i, o: o)
    wrapped(mod_act_hook, h_plain, idx, wts)
    assert fused_calls == []

    # 3. Clean module with plain tensors invokes fused path.
    mod_clean = _Experts()
    wrapped(mod_clean, h_plain, idx, wts)
    assert len(fused_calls) == 1


def test_f02_inkling2_bar_and_message_gate_guard_fsdp_and_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    fused_bar_calls: list[int] = []
    fused_mg_calls: list[int] = []

    monkeypatch.setattr(
        inkling2,
        "fused_block_attention_residual",
        lambda *_a, **_k: (fused_bar_calls.append(1), torch.zeros(2, 2, 4))[1],
    )
    monkeypatch.setattr(
        inkling2,
        "fused_message_gate",
        lambda *_a, **_k: (fused_mg_calls.append(1), torch.zeros(2, 4))[1],
    )
    monkeypatch.setattr(
        inkling2,
        "fused_dual_rmsnorm_cat",
        lambda *_a, **_k: (fused_mg_calls.append(1), torch.zeros(2, 8))[1],
    )
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))

    # BlockAttentionResidual with _fsdp_state on norm -> falls back to eager.
    norm_fsdp = nn.Identity()
    norm_fsdp._fsdp_state = object()
    bar_mod = SimpleNamespace(query=nn.Parameter(torch.randn(2, 4)), norm=norm_fsdp)
    bs = torch.randn(2, 3, 4)
    pbs = torch.randn(2, 4)
    out = inkling2._block_attention_residual_forward(bar_mod, bs, pbs)
    assert len(out) == 2
    assert fused_bar_calls == []

    # MessageAttentionResidual with backward hook on norm -> falls back to eager.
    norm_hooked = nn.Identity()
    norm_hooked.register_full_backward_hook(lambda _m, _gi, _go: None)
    mar_mod = SimpleNamespace(query=nn.Parameter(torch.randn(1, 2, 4)), norm=norm_hooked)
    out_m = inkling2._message_attention_residual_forward(mar_mod, bs, pbs, 0)
    assert out_m.shape == (2, 2, 4)
    assert fused_bar_calls == []

    # MessageGate with forward hook on norm -> falls back to eager.
    mg_norm = nn.Identity()
    mg_norm.register_forward_hook(lambda _m, _i, o: o)
    mg_mod = SimpleNamespace(
        norm=mg_norm,
        down_proj=nn.Linear(8, 4, bias=False),
        forget_gate_proj=nn.Linear(4, 4, bias=False),
        message_gate_proj=nn.Linear(4, 4, bias=False),
    )
    y_mg = inkling2._message_gate_forward(mg_mod, torch.randn(2, 4), torch.randn(2, 4))
    assert y_mg.shape == (2, 4)
    assert fused_mg_calls == []


def test_f02_cp_and_qsa_guard_backward_hooks_fsdp_and_dtensor(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Context-parallel _resolve_fusable_qk_rms_norms
    q_norm = nn.RMSNorm(8, eps=1e-6)
    k_norm = nn.RMSNorm(8, eps=1e-6)
    attn = SimpleNamespace(q_norm=q_norm, k_norm=k_norm)
    assert _resolve_fusable_qk_rms_norms(attn, 8) is not None

    h = q_norm.register_full_backward_hook(lambda _m, _gi, _go: None)
    assert _resolve_fusable_qk_rms_norms(attn, 8) is None
    h.remove()

    h_pre = k_norm.register_full_backward_pre_hook(lambda _m, _go: None)
    assert _resolve_fusable_qk_rms_norms(attn, 8) is None
    h_pre.remove()

    q_norm._fsdp_state = object()
    assert _resolve_fusable_qk_rms_norms(attn, 8) is None
    del q_norm._fsdp_state
    assert _resolve_fusable_qk_rms_norms(attn, 8) is not None

    # 2. QSA _can_fuse_qsa_rope_qk_norm
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    qsa_cls = qsa_mod.qwen4_exp_modeling.Qwen4ExpTextRMSNorm
    q_n = qsa_cls(8, eps=1e-6)
    k_n = qsa_cls(8, eps=1e-6)
    mod = SimpleNamespace(q_norm=q_n, k_norm=k_n, head_dim=8)
    q = torch.randn(1, 4, 2, 8)
    k = torch.randn(1, 4, 2, 8)
    cos = torch.randn(1, 4, 8)
    sin = torch.randn(1, 4, 8)
    assert qsa_mod._can_fuse_qsa_rope_qk_norm(mod, q, k, cos, sin) is True

    # DTensor query -> rejected.
    assert qsa_mod._can_fuse_qsa_rope_qk_norm(mod, _make_fake_cuda_dtensor((1, 4, 2, 8)), k, cos, sin) is False

    # Backward hook -> rejected.
    hb = q_n.register_full_backward_hook(lambda _m, _gi, _go: None)
    assert qsa_mod._can_fuse_qsa_rope_qk_norm(mod, q, k, cos, sin) is False
    hb.remove()

    # _fsdp_state -> rejected.
    k_n._fsdp_state = object()
    assert qsa_mod._can_fuse_qsa_rope_qk_norm(mod, q, k, cos, sin) is False
    del k_n._fsdp_state


# ---------------------------------------------------------------------------
# F-04: Empty tensor (fused_glu) & sentinel expert (inkling2_moe_fused_swiglu)
# ---------------------------------------------------------------------------


def test_f04_fused_glu_empty_tensor_falls_back_to_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))

    def _boom(*_args, **_kwargs):
        raise AssertionError("Triton launcher must not run on empty tensors")

    monkeypatch.setattr(fused_glu._FusedGLU, "apply", staticmethod(_boom))
    monkeypatch.setattr(fused_glu._FusedPackedGLU, "apply", staticmethod(_boom))

    combine = fused_glu.GluCombine.silu()
    empty_g = torch.empty((0, 16), dtype=torch.float32)
    empty_u = torch.empty((0, 16), dtype=torch.float32)
    out = combine(empty_g, empty_u)
    assert out.shape == (0, 16)

    empty_gu = torch.empty((0, 32), dtype=torch.float32)
    out_p = combine.packed(empty_gu)
    assert out_p.shape == (0, 16)

    empty_b0 = torch.empty((2, 0, 32), dtype=torch.float32)
    out_b0 = combine.packed(empty_b0)
    assert out_b0.shape == (2, 0, 16)


def test_f04_moe_swiglu_sentinel_expert_guard_and_eager_parity() -> None:
    src = inspect.getsource(inkling2_moe_fused_swiglu._MoESwiGLUFn.forward)
    assert "minlength=E + 1)[:E]" in src
    assert "sorted_valid = sorted_e < E" in src

    dec_src = inspect.getsource(inkling2_moe_fused_swiglu._decode_forward)
    assert "minlength=E + 1)[:E]" in dec_src
    assert "valid_mask" in dec_src

    # Verify eager reference handles sentinel expert E cleanly (zero contribution).
    torch.manual_seed(0)
    E, H, INTER, M = 4, 8, 6, 3
    x = torch.randn(M, H)
    gup = torch.randn(E, 2 * INTER, H)
    dn = torch.randn(E, H, INTER)
    idx = torch.tensor([[0, E], [E, E], [2, 1]], dtype=torch.long)
    wts = torch.tensor([[0.7, 0.3], [0.5, 0.5], [0.4, 0.6]])
    out = inkling2_moe_fused_swiglu.fused_inkling2_moe_swiglu(x, idx, wts, gup, dn)
    assert out.shape == (M, H)
    assert torch.all(out[1] == 0.0)


# ---------------------------------------------------------------------------
# F-06: do_not_specialize on dynamic-shape kernels (zero constexpr conflicts)
# ---------------------------------------------------------------------------


def test_f06_do_not_specialize_present_and_no_constexpr_conflicts() -> None:
    kernels = [
        inkling2_moe_fused_swiglu._gather_tokens_kernel,
        inkling2_moe_fused_swiglu._softcapped_swiglu_fwd_kernel,
        inkling2_moe_fused_swiglu._softcapped_swiglu_bwd_kernel,
        inkling2_moe_fused_swiglu._weighted_unpermute_fwd_kernel,
        inkling2_moe_fused_swiglu._weighted_unpermute_bwd_kernel,
        inkling2_moe_fused_swiglu._scatter_tokens_bwd_kernel,
        inkling2_moe_fused_swiglu._grouped_mm_kernel,
        inkling2_moe_fused_swiglu._grouped_outer_kernel,
        doc_short_conv._doc_conv_fwd_kernel,
        doc_short_conv._doc_conv_bwd_kernel,
        doc_short_conv._doc_conv_reduce_kernel,
        qsa_block_scores_select._qsa_fused_kernel,
        qsa_block_scores_select._qsa_dense_kernel,
    ]
    for fn in kernels:
        dns = set(fn.do_not_specialize)
        assert dns, f"{fn.__name__} missing do_not_specialize"
        constexpr_names = {p.name for p in fn.params if p.is_constexpr}
        overlap = dns & constexpr_names
        assert not overlap, f"{fn.__name__} has constexpr params in do_not_specialize: {overlap}"


# ---------------------------------------------------------------------------
# F-11 & F-20: Runtime HALO_FUSED_ALL_PROMOTED=0 toggle across all 20 kernels
# ---------------------------------------------------------------------------


def test_f11_f20_runtime_all_promoted_toggle_disables_all_20_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    # F-20: dead _FUSED_BLOCK_ATTN_RESIDUAL_ENABLED removed.
    assert not hasattr(block_attn_residual, "_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED")
    # All specs are live-evaluated (no read_at_import latch).
    assert all(spec.read_at_import is False for spec in fused_profile.FUSED_KERNEL_SPECS)

    for flag in (fused_profile.ALL_PROMOTED_ENV_VAR, *fused_profile.PROMOTED_FUSED_KERNEL_FLAGS):
        monkeypatch.delenv(flag, raising=False)

    enabled_fns = {
        "HALO_FUSED_GLU": fused_glu.fused_glu_enabled,
        "HALO_FUSED_BLOCK_ATTN_RESIDUAL": block_attn_residual.fused_block_attn_residual_enabled,
        "HALO_FUSED_MESSAGE_GATE": message_gate.fused_message_gate_enabled,
        "HALO_FUSED_SHORT_CONV": short_conv.fused_short_conv_enabled,
        "HALO_FUSED_TOPK_ROUTER": inkling2_topk_router.fused_topk_router_enabled,
        "HALO_FUSED_DISTILLATION_DIVERGENCES": distillation_divergences.fused_distillation_divergences_enabled,
        "HALO_FUSED_MUSE_SPARK_RESIDUAL_GATE": muse_spark_residual_gate.fused_muse_spark_residual_gate_enabled,
        "HALO_FUSED_QSA_BLOCK_SCORES": qsa_block_scores_select.fused_qsa_block_scores_enabled,
        "HALO_FUSED_EP_GROUP_LIMITED_TOPK": ep_group_limited_topk.fused_ep_group_limited_topk_enabled,
        "HALO_FUSED_GRPO_SCORE_CENTERING": grpo_score_centering.fused_grpo_score_centering_enabled,
        "HALO_FUSED_BLOCK_FP8_QUANT": block_fp8_triton.fused_block_fp8_quant_enabled,
        "HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER": cohere2_topk_sigmoid_router.fused_cohere2_topk_sigmoid_router_enabled,
        "HALO_FUSED_CIRCULAR_SWA": circular_swa.circular_swa_enabled,
        "HALO_FUSED_CIRCULAR_SWA_COMPILED": circular_swa.circular_swa_compiled_enabled,
        "HALO_FUSED_DOC_SHORT_CONV": doc_short_conv.fused_doc_short_conv_enabled,
        "HALO_FUSED_MOE_SWIGLU": inkling2_moe_fused_swiglu.fused_moe_swiglu_enabled,
        "HALO_FUSED_ROPE_QK_NORM": fused_rope_qk_norm.fused_rope_qk_norm_enabled,
        "HALO_FUSED_ZAYA_CCA_CONV": zaya_cca_conv.fused_zaya_cca_conv_enabled,
        "HALO_FUSED_GATED_OUT_PROJ": inkling2_gated_out_proj.fused_gated_out_proj_enabled,
        "HALO_FUSED_L2CLIP_NORMS": inkling2_l2clip_norms.fused_l2clip_norms_enabled,
        "HALO_FUSED_SELECTIVE_LOGPROBS": selective_logprobs.fused_selective_logprobs_enabled,
        "HALO_FUSED_QWEN4_PLE_GATE_NORM": qwen4_ple_gate_norm.fused_qwen4_ple_gate_norm_enabled,
        "HALO_FUSED_NEMOTRON_H_GATED_RMSNORM": nemotron_h_gated_rmsnorm.fused_nemotron_h_gated_rmsnorm_enabled,
        "HALO_FUSED_EP_SOFTMAX_TOPK_ROUTER": ep_softmax_topk_router.fused_ep_softmax_topk_router_enabled,
        "HALO_FUSED_GLM5_DSA_INDEXER_SCORES": glm5_dsa_indexer_scores.fused_glm5_dsa_indexer_scores_enabled,
        "HALO_FUSED_MTP_DRAFT_ACCEPTANCE": mtp_draft_acceptance.fused_mtp_draft_acceptance_enabled,
    }
    assert set(enabled_fns) == set(fused_profile.DEFAULT_ON_FUSED_KERNEL_FLAGS)

    # All 20 default-on when unset.
    for name, fn in enabled_fns.items():
        assert fn() is True, f"{name} expected True by default"

    # Runtime toggle AFTER import disables ALL 20 cleanly.
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "0")
    for name, fn in enabled_fns.items():
        assert fn() is False, f"{name} failed to disable under runtime HALO_FUSED_ALL_PROMOTED=0"

    # Restoring re-enables all 20.
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED")
    for name, fn in enabled_fns.items():
        assert fn() is True, f"{name} failed to re-enable after unsetting HALO_FUSED_ALL_PROMOTED"


# ---------------------------------------------------------------------------
# F-09: Theseus HALO_THESEUS_CIRCULAR_SWA 1 -> 0 -> 1 runtime toggle safety
# ---------------------------------------------------------------------------


def test_f09_theseus_circular_swa_runtime_toggle_1_to_0_to_1(monkeypatch: pytest.MonkeyPatch) -> None:
    install_circular_swa_patches()
    monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA", "1")
    monkeypatch.setenv("HALO_FUSED_CIRCULAR_SWA_COMPILED", "1")

    W = 8
    layer = StaticSlidingWindowLayer(max_cache_len=W, sliding_window=W)
    cache = SimpleNamespace(layers=[layer], reset=lambda: layer.reset())

    # Phase 1: Circular SWA ON (1), prefill > W so layer._circular_layout_active == True.
    k0 = torch.randn(1, 2, 10, 4)
    v0 = torch.randn(1, 2, 10, 4)
    layer.update(k0, v0)
    assert getattr(layer, "_circular_layout_active", False) is True

    rb = StaticCacheRollbackManager(cache, max_round_tokens=3, mode="verify_ring", allow_circular_swa=True)
    rb.ensure_allocated()
    assert 0 not in rb._swa_scratch_k  # Circular mode skips full-window scratch allocation initially.

    # Phase 2: Toggle 1 -> 0 on the SAME reused cache & rollback manager!
    reset_static_cache_preserving_addresses(cache)
    disable_circular_swa_on_cache(cache)
    assert getattr(layer, "_disable_circular_swa", False) is True
    assert getattr(layer, "_circular_layout_active", False) is False

    layer.update(k0, v0)  # Linear prefill (>= W -> Regime 1)
    assert getattr(layer, "_circular_layout_active", False) is False
    rb.allow_circular_swa = False
    rb.ensure_allocated()
    assert 0 in rb._swa_scratch_k and 0 in rb._swa_scratch_v

    k_before = layer.keys.clone()
    v_before = layer.values.clone()
    rb.begin_round()
    layer.update(torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4))
    # Linear Regime-1 rollback must succeed with zero KeyError and exact restoration.
    rb.rollback(k_written=3, k_keep=0)
    assert torch.equal(layer.keys, k_before)
    assert torch.equal(layer.values, v_before)

    # Phase 3: Toggle 0 -> 1 again and verify clearing _disable_circular_swa restores circular layout.
    reset_static_cache_preserving_addresses(cache)
    for lyr in cache.layers:
        lyr._disable_circular_swa = False
    layer.update(k0, v0)
    assert getattr(layer, "_circular_layout_active", False) is True
    rb.allow_circular_swa = True
    rb.begin_round()
    k_circ_before = layer.keys.clone()
    layer.update(torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4))
    rb.rollback(k_written=3, k_keep=0)
    assert torch.equal(layer.keys, k_circ_before)


# ---------------------------------------------------------------------------
# F-13, F-14, F-17 & DOC-01: B300/GB300 aliases, promo gate, and config doc
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alias", ["B300", "b300", "B300-SXM", "B300SXM", "GB300", "gb300", "SM103", (10, 3)])
def test_f13_b300_gb300_arch_aliases_resolve_cleanly(alias) -> None:
    hw1 = resolve_hardware_spec(alias)
    hw2 = resolve_verifier_hardware_spec(alias)
    assert hw1.arch_key == "SM100"
    assert hw2.arch_key == "SM100"


def test_f14_benchmark_candidate_fb_vs_baselines_fresh_compile_model_and_seed() -> None:
    bkp = load_script_module("scripts/environments/preparation/bench_candidate_kernel_promotions.py", register=True)

    src = inspect.getsource(bkp.benchmark_candidate_fb_vs_baselines)
    assert "gpu_clock_ramp_warmup" in src
    assert "torch.manual_seed" in src
    assert "comp_ref_model" in src

    ref_code = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(4, 4))
        self.register_buffer("calls", torch.zeros(1))

    def forward(self, x):
        self.calls.add_(1)
        return x @ self.w

def get_inputs():
    return [torch.randn(2, 4, requires_grad=True)]
"""
    cand_code = ref_code.replace("class Model(", "class ModelNew(")
    res = bkp.benchmark_candidate_fb_vs_baselines(
        ref_code,
        cand_code,
        device="cpu",
        warmup_iters=1,
        bench_iters=2,
        compile_ref=True,
        seed=42,
    )
    assert res["cand_median_ms"] is not None
    assert res["compile_median_ms"] is not None


def test_doc01_configuration_reference_documents_bar_compiled_flag() -> None:
    doc = (REPO_ROOT / "agent-docs/reference/configuration-reference.md").read_text()
    assert "| `HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED` | `0` |" in doc


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
