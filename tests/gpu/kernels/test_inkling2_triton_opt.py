#!/usr/bin/env python
"""GPU numerical parity, 10-step synthetic SFT LoRA verification, and microbenchmarks for Inkling 2's 4-kernel Triton stack:
1. Packed ``SoftcappedSwiGLUCombine`` (uncapped ``sigmoid(g)``, zero ``chunk()``/``cat()`` copies),
2. Zero-stack ``fused_block_attention_residual`` (register-softmax + fused backward for ``K+1<=16``),
3. Zero-sync chunked ``zero_sync_softcap_linear_ce`` (SM-capped persistent CTAs, fast sigmoid-tanh, auto chunk size),
4. Fused ``message_gate`` (dual unweighted RMSNorm + concat, fused gate GEMM, and fp32 tanh gate mix)."""

from __future__ import annotations

import argparse
import copy
import time
from types import MethodType
from unittest.mock import patch

import torch
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopDynamicShortConvolution,
    Inkling2LoopForCausalLM,
    Inkling2LoopMessageGate,
    Inkling2LoopShortConvolution,
)

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.moe_layer.expert_lora import (
    expert_lora_layers,
    gather_and_pack_expert_wire_adapters,
)
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels import block_attn_residual, fused_glu, message_gate, short_conv
from halo.kernels.block_attn_residual import fused_block_attention_residual
from halo.kernels.fused_glu import SoftcappedSwiGLUCombine, softcapped_silu_mul_eager
from halo.kernels.grad_norm import fused_grad_clip
from halo.kernels.message_gate import fused_dual_rmsnorm_cat, fused_tanh_gate_mix
from halo.kernels.softcap_linear_ce import zero_sync_softcap_linear_ce
from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.models.attention.inkling2_relative_flex import (
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.trainers.grpo.rollout.adapter_sync import _build_hub_respeller, _engine_expert_adapters
from halo.weight_sync.adapter_payload import wire_adapter_tensors
from tests.common.composite_rows import composite_model_and_rows
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.rank_log import log

DEV = "cuda"


def _eager_block_res(
    block_states: torch.Tensor,
    partial: torch.Tensor,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + eps)
    if norm_weight is not None:
        normed = normed * norm_weight.float()
    weights = (normed @ queries.float().T * normed.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def _eager_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    softcap: float | None = 30.0,
    vocab_size: int | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if vocab_size is not None and vocab_size < weight.shape[0]:
        weight = weight[:vocab_size]
        if bias is not None:
            bias = bias[:vocab_size]
    logits = F.linear(hidden, weight.to(hidden.dtype), None if bias is None else bias.to(hidden.dtype)).float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    valid = targets != ignore_index
    n_valid = valid.sum().to(torch.float32)
    if num_items_in_batch is None:
        denom = n_valid.clamp_min(1.0)
    elif isinstance(num_items_in_batch, torch.Tensor):
        denom = num_items_in_batch.to(device=hidden.device, dtype=torch.float32).clamp_min(1.0)
    else:
        denom = torch.tensor(float(num_items_in_batch), device=hidden.device, dtype=torch.float32).clamp_min(1.0)
    loss = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="sum") / denom
    acc = ((logits.argmax(dim=-1) == targets) & valid).sum().to(torch.float32) / n_valid.clamp_min(1.0)
    return loss, acc


def test_softcapped_swiglu_parity() -> None:
    """Packed & separate SoftcappedSwiGLU forward + backward match eager fp32 and verify uncapped sigmoid(g)."""
    for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
        for gate_cap, up_cap in ((4.0, 25.0), (0.5, 0.3)):
            combine = SoftcappedSwiGLUCombine(gate_cap, up_cap)
            assert combine.name == "softcapped_silu"
            gen = torch.Generator(device=DEV).manual_seed(7)
            x = torch.randn(513, 2 * 1152, device=DEV, dtype=dtype, generator=gen) * 3.0
            dy = torch.randn(513, 1152, device=DEV, dtype=dtype, generator=gen)

            x_ref = x.clone().requires_grad_(True)
            y_ref = softcapped_silu_mul_eager(*x_ref.chunk(2, dim=-1), gate_cap, up_cap)
            y_ref.backward(dy)

            # Packed path (no chunk/cat).
            x_pack = x.clone().requires_grad_(True)
            y_pack = combine.packed(x_pack)
            y_pack.backward(dy)
            torch.testing.assert_close(y_pack, y_ref, atol=atol, rtol=rtol)
            torch.testing.assert_close(x_pack.grad, x_ref.grad, atol=atol, rtol=rtol)

            # Separate path.
            g_sep, u_sep = (h.contiguous().requires_grad_(True) for h in x.chunk(2, dim=-1))
            y_sep = combine(g_sep, u_sep)
            y_sep.backward(dy)
            torch.testing.assert_close(y_sep, y_ref, atol=atol, rtol=rtol)
            torch.testing.assert_close(torch.cat([g_sep.grad, u_sep.grad], dim=-1), x_ref.grad, atol=atol, rtol=rtol)

    # Anti-vacuity: verify sigmoid uses UNCAPPED g, not capped g (diff is O(1) at |g| > gate_cap).
    g_big = torch.tensor([[-8.0, 8.0]], device=DEV, dtype=torch.float32)
    u_big = torch.ones_like(g_big)
    out = SoftcappedSwiGLUCombine(4.0, 25.0)(g_big, u_big)
    wrong_capped_sig = F.silu(4.0 * torch.tanh(g_big / 4.0)) * (25.0 * torch.tanh(u_big / 25.0))
    assert (out - wrong_capped_sig).abs().max() > 0.05


def test_block_attn_residual_parity() -> None:
    """Zero-stack Block/MessageAttentionResidual matches eager across K, Q, weighted/unweighted, LoRA/full."""
    gen = torch.Generator(device=DEV).manual_seed(11)
    for k_blocks in (0, 1, 4, 8, 16):
        n_queries_list = (1, 3, 4) if k_blocks <= 8 else (3,)
        for n_queries in n_queries_list:
            for weighted in (False, True):
                for train_q in (False, True):
                    hidden = 2304 if k_blocks == 4 and n_queries == 3 else 384
                    bs = torch.randn(2, 65, k_blocks, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
                    pa = torch.randn(2, 65, hidden, device=DEV, dtype=torch.float32, generator=gen)
                    qs = torch.randn(n_queries, hidden, device=DEV, dtype=torch.float32, generator=gen)
                    nw = torch.randn(hidden, device=DEV, dtype=torch.bfloat16, generator=gen) if weighted else None
                    dout = torch.randn(2, 65, n_queries, hidden, device=DEV, dtype=torch.float32, generator=gen)

                    bs1, pa1 = bs.clone().requires_grad_(True), pa.clone().requires_grad_(True)
                    qs1 = qs.clone().requires_grad_(train_q)
                    nw1 = None if nw is None else nw.clone().requires_grad_(True)
                    o1 = _eager_block_res(bs1, pa1, qs1, nw1)
                    o1.backward(dout)

                    bs2, pa2 = bs.clone().requires_grad_(True), pa.clone().requires_grad_(True)
                    qs2 = qs.clone().requires_grad_(train_q)
                    nw2 = None if nw is None else nw.clone().requires_grad_(True)
                    o2 = fused_block_attention_residual(bs2, pa2, qs2, norm_weight=nw2)
                    o2.backward(dout)

                    torch.testing.assert_close(o2, o1, atol=1e-4, rtol=1e-4)
                    if k_blocks > 0:
                        torch.testing.assert_close(bs2.grad.float(), bs1.grad.float(), atol=2e-2, rtol=1e-2)
                    else:
                        assert bs2.grad.shape == bs.shape
                    torch.testing.assert_close(pa2.grad, pa1.grad, atol=1e-4, rtol=1e-4)
                    if train_q:
                        torch.testing.assert_close(qs2.grad, qs1.grad, atol=2e-3, rtol=2e-3)
                    else:
                        assert qs2.grad is None
                    if nw is not None:
                        torch.testing.assert_close(nw2.grad.float(), nw1.grad.float(), atol=2e-2, rtol=2e-2)

    # no_grad path (SAVE_FOR_BWD=False, as in use_reentrant=True initial checkpoint forward).
    with torch.no_grad():
        bs_ng = torch.randn(1, 128, 6, 2304, device=DEV, dtype=torch.bfloat16, generator=gen)
        pa_ng = torch.randn(1, 128, 2304, device=DEV, dtype=torch.float32, generator=gen)
        qs_ng = torch.randn(4, 2304, device=DEV, dtype=torch.float32, generator=gen)
        torch.testing.assert_close(
            fused_block_attention_residual(bs_ng, pa_ng, qs_ng),
            _eager_block_res(bs_ng, pa_ng, qs_ng),
            atol=1e-4,
            rtol=1e-4,
        )

    # Peak HBM savings check at realistic Inkling-2-Mini dimensions.
    bs = torch.randn(1, 4096, 4, 2304, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    pa = torch.randn(1, 4096, 2304, device=DEV, dtype=torch.float32, requires_grad=True)
    qs = torch.randn(3, 2304, device=DEV, dtype=torch.float32)
    dout = torch.randn(1, 4096, 3, 2304, device=DEV, dtype=torch.float32)

    def _peak(fn) -> float:
        bs.grad = pa.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        fn(bs, pa, qs).backward(dout)
        torch.cuda.synchronize()
        return (torch.cuda.max_memory_allocated() - base) / 2**30

    _peak(_eager_block_res)
    eager_gb = _peak(_eager_block_res)
    _peak(fused_block_attention_residual)
    triton_gb = _peak(fused_block_attention_residual)
    log(f"  BlockAttnRes 4096x2304 K=4 Q=3 peak HBM: eager={eager_gb:.3f} GiB, triton={triton_gb:.3f} GiB")
    assert triton_gb < eager_gb


def test_zero_sync_softcap_linear_ce_parity() -> None:
    """ZeroSyncSoftcapLinearCE matches eager at Inkling-2's V=200058 (sliced from 201024), cap=30.0."""
    gen = torch.Generator(device=DEV).manual_seed(23)

    # 1) Production Inkling-2 vocabulary & softcap: frozen LoRA head AND trainable Full-SFT head.
    V_FULL, V_UNPADDED, D, T = 201024, 200058, 2304, 384
    h_prod = torch.randn(T, D, device=DEV, dtype=torch.bfloat16, generator=gen) * 0.5
    w_prod = torch.randn(V_FULL, D, device=DEV, dtype=torch.bfloat16, generator=gen) * 0.02
    t_prod = torch.randint(0, V_UNPADDED, (T,), device=DEV, dtype=torch.long, generator=gen)
    t_prod[:32] = -100

    for train_w in (False, True):
        for num_items in (None, 512, torch.tensor(512, device=DEV, dtype=torch.long)):
            h1 = h_prod.clone().requires_grad_(True)
            w1 = w_prod.clone().requires_grad_(train_w)
            l1, acc1 = _eager_softcap_ce(
                h1, w1, t_prod, softcap=30.0, vocab_size=V_UNPADDED, num_items_in_batch=num_items
            )
            l1.backward()

            h2 = h_prod.clone().requires_grad_(True)
            w2 = w_prod.clone().requires_grad_(train_w)
            # Prove zero host-device synchronizations on the hot path (after warmup compile on first iter).
            if train_w and num_items is None:
                torch.cuda.set_sync_debug_mode("error")
            try:
                l2, acc2 = zero_sync_softcap_linear_ce(
                    h2,
                    w2,
                    t_prod,
                    softcap=30.0,
                    vocab_size=V_UNPADDED,
                    num_items_in_batch=num_items,
                    chunk_size=128,
                    return_token_accuracy=True,
                )
                l2.backward()
            finally:
                torch.cuda.set_sync_debug_mode("default")

            torch.testing.assert_close(l2, l1, atol=2e-4, rtol=1e-4)
            torch.testing.assert_close(acc2, acc1, atol=0.0, rtol=0.0)
            torch.testing.assert_close(h2.grad.float(), h1.grad.float(), atol=5e-3, rtol=2e-2)
            if train_w:
                torch.testing.assert_close(w2.grad.float(), w1.grad.float(), atol=5e-3, rtol=2e-2)
                assert torch.equal(w2.grad[V_UNPADDED:], torch.zeros_like(w2.grad[V_UNPADDED:]))
            else:
                assert w2.grad is None

    # 2) Bias + softcap=None + all-ignored batch edge cases.
    h_sm = torch.randn(2, 33, 128, device=DEV, dtype=torch.float32, generator=gen) * 0.5
    w_sm = torch.randn(512, 128, device=DEV, dtype=torch.float32, generator=gen) * 0.1
    b_sm = torch.randn(512, device=DEV, dtype=torch.float32, generator=gen) * 0.1
    t_sm = torch.randint(0, 500, (2, 33), device=DEV, dtype=torch.long, generator=gen)
    t_sm[:, :5] = -100

    for softcap in (None, 30.0):
        h1, w1, b1 = (x.clone().requires_grad_(True) for x in (h_sm, w_sm, b_sm))
        l1, acc1 = _eager_softcap_ce(h1.view(-1, 128), w1, t_sm.view(-1), bias=b1, softcap=softcap, vocab_size=500)
        l1.backward()

        h2, w2, b2 = (x.clone().requires_grad_(True) for x in (h_sm, w_sm, b_sm))
        l2, acc2 = zero_sync_softcap_linear_ce(
            h2, w2, t_sm, bias=b2, softcap=softcap, vocab_size=500, chunk_size=16, return_token_accuracy=True
        )
        l2.backward()

        torch.testing.assert_close(l2, l1, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(acc2, acc1, atol=0.0, rtol=0.0)
        torch.testing.assert_close(h2.grad, h1.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(w2.grad, w1.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b2.grad, b1.grad, atol=1e-5, rtol=1e-5)

    # All-ignored targets: exact 0.0 loss, 0.0 accuracy, zero grads, no NaNs.
    h_ign = h_sm.clone().requires_grad_(True)
    w_ign = w_sm.clone().requires_grad_(False)
    t_ign = torch.full_like(t_sm, -100)
    l_ign, acc_ign = zero_sync_softcap_linear_ce(
        h_ign, w_ign, t_ign, softcap=30.0, vocab_size=500, return_token_accuracy=True
    )
    l_ign.backward()
    assert l_ign.item() == 0.0 and acc_ign.item() == 0.0
    assert torch.equal(h_ign.grad, torch.zeros_like(h_ign.grad))

    # 3) Auto chunk_size (1024 at <=1024, 2048 at >=2048), persistent CTA loop (n > num_sms), and large-|z| stability.
    for n_tok in (1024, 2048):
        h_big = torch.randn(n_tok, 128, device=DEV, dtype=torch.bfloat16, generator=gen) * 80.0
        w_big = torch.randn(512, 128, device=DEV, dtype=torch.bfloat16, generator=gen) * 2.0
        t_big = torch.randint(0, 500, (n_tok,), device=DEV, dtype=torch.long, generator=gen)
        t_big[::17] = -100
        h1, w1 = h_big.clone().requires_grad_(True), w_big.clone().requires_grad_(False)
        l1, a1 = _eager_softcap_ce(h1, w1, t_big, softcap=30.0, vocab_size=500)
        l1.backward()
        h2, w2 = h_big.clone().requires_grad_(True), w_big.clone().requires_grad_(False)
        torch.cuda.set_sync_debug_mode("error")
        try:
            l2, a2 = zero_sync_softcap_linear_ce(
                h2, w2, t_big, softcap=30.0, vocab_size=500, return_token_accuracy=True
            )
            l2.backward()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert torch.isfinite(l2) and torch.isfinite(h2.grad).all()
        torch.testing.assert_close(l2, l1, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(a2, a1, atol=0.0, rtol=0.0)
        torch.testing.assert_close(h2.grad.float(), h1.grad.float(), atol=5e-3, rtol=2e-2)

    # 4) Active HF Trainer bf16 autocast (both train_w=False and train_w=True), retain_graph=True, and empty batch.
    h_ac_src = torch.randn(128, 256, device=DEV, dtype=torch.float32, generator=gen) * 0.5
    w_ac_src = torch.randn(512, 256, device=DEV, dtype=torch.float32, generator=gen) * 0.1
    t_ac = torch.randint(0, 500, (128,), device=DEV, dtype=torch.long, generator=gen)
    t_ac[:16] = -100
    for train_w in (False, True):
        for h_dt in (torch.bfloat16, torch.float32):
            h_in = h_ac_src.to(h_dt)
            h1, w1 = h_in.clone().requires_grad_(True), w_ac_src.clone().requires_grad_(train_w)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                l1, acc1 = _eager_softcap_ce(h1, w1, t_ac, softcap=30.0, vocab_size=500)
            l1.backward()

            h2, w2 = h_in.clone().requires_grad_(True), w_ac_src.clone().requires_grad_(train_w)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                l2, acc2 = zero_sync_softcap_linear_ce(
                    h2, w2, t_ac, softcap=30.0, vocab_size=500, chunk_size=64, return_token_accuracy=True
                )
            l2.backward(retain_graph=True)
            gh_first = h2.grad.clone()
            gw_first = w2.grad.clone() if train_w else None
            h2.grad = None
            if train_w:
                w2.grad = None
            l2.backward()
            torch.testing.assert_close(h2.grad, gh_first, atol=0.0, rtol=0.0)
            if train_w:
                torch.testing.assert_close(w2.grad, gw_first, atol=0.0, rtol=0.0)

            assert h2.grad.dtype == h_dt
            torch.testing.assert_close(l2, l1, atol=2e-2, rtol=2e-2)
            if h_dt == torch.bfloat16:
                torch.testing.assert_close(acc2, acc1, atol=0.0, rtol=0.0)
            torch.testing.assert_close(h2.grad.float(), h1.grad.float(), atol=2e-2, rtol=2e-2)
            if train_w:
                assert w2.grad.dtype == w_ac_src.dtype
                torch.testing.assert_close(w2.grad.float(), w1.grad.float(), atol=2e-2, rtol=2e-2)
            else:
                assert w2.grad is None

    h_empty = torch.empty((0, 256), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w_empty = w_ac_src.clone().requires_grad_(True)
    t_empty = torch.empty((0,), device=DEV, dtype=torch.long)
    l_empty, acc_empty = zero_sync_softcap_linear_ce(
        h_empty, w_empty, t_empty, softcap=30.0, vocab_size=500, return_token_accuracy=True
    )
    l_empty.backward()
    assert l_empty.item() == 0.0 and acc_empty.item() == 0.0
    assert h_empty.grad is not None and h_empty.grad.shape == h_empty.shape
    assert w_empty.grad is not None and torch.equal(w_empty.grad, torch.zeros_like(w_empty))


def _eager_message_gate(gate: Inkling2LoopMessageGate, hidden: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    with patch.object(message_gate, "_FUSED_MESSAGE_GATE_ENABLED", False):
        return gate(hidden, message)


def test_fused_message_gate_parity() -> None:
    """Fused dual-RMSNorm+cat, tanh gate mix, and Inkling2LoopMessageGate forward+backward match eager (plain & LoRA)."""
    apply_inkling2_patches()
    gen = torch.Generator(device=DEV).manual_seed(31)

    # 1) Direct kernel parity across single-tile (<=4096) and multi-tile (>4096), including strided unbind(-2) view.
    for hidden_size in (384, 2304, 4608):
        for h_dtype in (torch.float32, torch.bfloat16):
            for out_dtype in (torch.bfloat16, torch.float32):
                h_src = torch.randn(2, 65, hidden_size, device=DEV, dtype=h_dtype, generator=gen)
                m_src = torch.randn(2, 65, 4, hidden_size, device=DEV, dtype=torch.float32, generator=gen)
                dout = torch.randn(2, 65, 2 * hidden_size, device=DEV, dtype=out_dtype, generator=gen)

                h1 = h_src.clone().requires_grad_(True)
                m1_buf = m_src.clone().requires_grad_(True)
                m1 = m1_buf.unbind(-2)[2]
                hf, mf = h1.float(), m1.float()
                ref_cat = torch.cat(
                    [
                        hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + 1e-6),
                        mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + 1e-6),
                    ],
                    dim=-1,
                ).to(out_dtype)
                ref_cat.backward(dout)

                h2 = h_src.clone().requires_grad_(True)
                m2_buf = m_src.clone().requires_grad_(True)
                m2 = m2_buf.unbind(-2)[2]
                got_cat = fused_dual_rmsnorm_cat(h2, m2, eps=1e-6, out_dtype=out_dtype)
                got_cat.backward(dout)

                tol = (1e-5, 1e-5) if (h_dtype == torch.float32 and out_dtype == torch.float32) else (2e-2, 2e-2)
                torch.testing.assert_close(got_cat.float(), ref_cat.float(), atol=tol[0], rtol=tol[1])
                torch.testing.assert_close(h2.grad.float(), h1.grad.float(), atol=tol[0], rtol=tol[1])
                torch.testing.assert_close(m2_buf.grad, m1_buf.grad, atol=tol[0], rtol=tol[1])

        # Fused tanh gate mix (packed and separate), including partial requires_grad.
        for req_h in (False, True):
            h_s = torch.randn(2, 65, hidden_size, device=DEV, dtype=torch.float32, generator=gen)
            m_s = torch.randn(2, 65, 4, hidden_size, device=DEV, dtype=torch.float32, generator=gen)
            g_s = torch.randn(2, 65, 2 * hidden_size, device=DEV, dtype=torch.bfloat16, generator=gen) * 3.0
            dy = torch.randn(2, 65, hidden_size, device=DEV, dtype=torch.float32, generator=gen)

            h1 = h_s.clone().requires_grad_(req_h)
            m1_buf = m_s.clone().requires_grad_(True)
            g1 = g_s.clone().requires_grad_(True)
            fg1, mg1 = g1.chunk(2, dim=-1)
            ref_mix = (1.0 - torch.tanh(fg1.float())) * h1 + torch.tanh(mg1.float()) * m1_buf.unbind(-2)[1]
            ref_mix.backward(dy)

            h2 = h_s.clone().requires_grad_(req_h)
            m2_buf = m_s.clone().requires_grad_(True)
            g2 = g_s.clone().requires_grad_(True)
            got_pack = fused_tanh_gate_mix(h2, m2_buf.unbind(-2)[1], gates_2h=g2)
            got_pack.backward(dy)
            torch.testing.assert_close(got_pack, ref_mix, atol=1e-5, rtol=1e-5)
            if req_h:
                torch.testing.assert_close(h2.grad, h1.grad, atol=1e-5, rtol=1e-5)
            else:
                assert h2.grad is None
            torch.testing.assert_close(m2_buf.grad, m1_buf.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(g2.grad.float(), g1.grad.float(), atol=2e-2, rtol=2e-2)

            h3 = h_s.clone().requires_grad_(req_h)
            m3_buf = m_s.clone().requires_grad_(True)
            fg3, mg3 = (t.contiguous().requires_grad_(True) for t in g_s.chunk(2, dim=-1))
            got_sep = fused_tanh_gate_mix(h3, m3_buf.unbind(-2)[1], fg_raw=fg3, mg_raw=mg3)
            got_sep.backward(dy)
            torch.testing.assert_close(got_sep, ref_mix, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                torch.cat([fg3.grad, mg3.grad], dim=-1).float(), g1.grad.float(), atol=2e-2, rtol=2e-2
            )

    # 2) Full Inkling2LoopMessageGate parity: plain nn.Linear (bf16, mixed, & full fp32) AND PEFT LoRA-wrapped.
    cfg = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "hidden_size": 384, "loop_gate_rank": 64})
    for down_dtype, gate_dtype in (
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    ):
        gate = Inkling2LoopMessageGate(cfg).to(device=DEV, dtype=down_dtype)
        gate.forget_gate_proj.to(dtype=gate_dtype)
        gate.message_gate_proj.to(dtype=gate_dtype)
        with torch.no_grad():
            gate.forget_gate_proj.weight.normal_(std=0.2)
            gate.message_gate_proj.weight.normal_(std=0.2)

        h_in = torch.randn(2, 64, 384, device=DEV, dtype=torch.float32, generator=gen)
        m_in = torch.randn(2, 64, 384, device=DEV, dtype=torch.float32, generator=gen)
        dy = torch.randn(2, 64, 384, device=DEV, dtype=torch.float32, generator=gen) * (
            1.0 / (2 * 64 * 2 * 384) ** 0.5
        )

        gate_e, gate_t = copy.deepcopy(gate), copy.deepcopy(gate)
        h1, m1 = h_in.clone().requires_grad_(True), m_in.clone().requires_grad_(True)
        out_e = _eager_message_gate(gate_e, h1, m1)
        out_e.backward(dy)

        h2, m2 = h_in.clone().requires_grad_(True), m_in.clone().requires_grad_(True)
        # Warm up Triton forward+backward compilation first, then enforce zero host syncs.
        gate_t(h2.detach().requires_grad_(True), m2.detach().requires_grad_(True)).backward(dy)
        gate_t.zero_grad(set_to_none=True)
        torch.cuda.set_sync_debug_mode("error")
        try:
            out_t = gate_t(h2, m2)
            out_t.backward(dy)
        finally:
            torch.cuda.set_sync_debug_mode("default")

        tol = 1e-4 if (down_dtype == torch.float32 and gate_dtype == torch.float32) else 2e-2
        torch.testing.assert_close(out_t, out_e, atol=tol, rtol=tol)
        torch.testing.assert_close(h2.grad, h1.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(m2.grad, m1.grad, atol=tol, rtol=tol)
        for (name, pe), (_, pt) in zip(gate_e.named_parameters(), gate_t.named_parameters(), strict=True):
            p_tol = 1e-4 if (gate_dtype == torch.float32 and pe.dtype == torch.float32) else 2e-2
            torch.testing.assert_close(pt.grad.float(), pe.grad.float(), atol=p_tol, rtol=p_tol, msg=name)

    # Frozen gate weights cache [W_fg; W_mg] across calls and invalidate on weight update.
    gate_frz = Inkling2LoopMessageGate(cfg).to(device=DEV, dtype=torch.bfloat16)
    with torch.no_grad():
        gate_frz.forget_gate_proj.weight.normal_(std=0.2)
        gate_frz.message_gate_proj.weight.normal_(std=0.2)
    gate_frz.forget_gate_proj.weight.requires_grad_(False)
    gate_frz.message_gate_proj.weight.requires_grad_(False)
    out_f1 = gate_frz(h_in.clone().requires_grad_(True), m_in.clone().requires_grad_(True))
    out_f1.backward(dy)
    cache_1 = getattr(gate_frz, "_halo_concat_gate_cache", None)
    assert cache_1 is not None
    out_f2 = gate_frz(h_in.clone().requires_grad_(True), m_in.clone().requires_grad_(True))
    out_f2.backward(dy)
    assert gate_frz._halo_concat_gate_cache[1] is cache_1[1]
    torch.testing.assert_close(out_f2, out_f1, atol=0.0, rtol=0.0)
    with torch.no_grad():
        gate_frz.forget_gate_proj.weight.add_(0.1)
    out_f3 = gate_frz(h_in.clone(), m_in.clone())
    assert gate_frz._halo_concat_gate_cache[1] is not cache_1[1]
    torch.testing.assert_close(out_f3, _eager_message_gate(gate_frz, h_in, m_in), atol=2e-2, rtol=2e-2)

    # PEFT LoRA-wrapped projections (exercises non-concat fallback + fused_tanh_gate_mix).
    gate_base = Inkling2LoopMessageGate(cfg).to(device=DEV, dtype=torch.bfloat16)
    with torch.no_grad():
        gate_base.forget_gate_proj.weight.normal_(std=0.2)
        gate_base.message_gate_proj.weight.normal_(std=0.2)
    lora = LoraConfig(r=4, lora_alpha=8, target_modules=["down_proj", "forget_gate_proj", "message_gate_proj"])
    lora_e = get_peft_model(copy.deepcopy(gate_base), lora).train()
    lora_t = get_peft_model(copy.deepcopy(gate_base), lora).train()
    lora_t.load_state_dict(lora_e.state_dict())

    h1, m1 = h_in.clone().requires_grad_(True), m_in.clone().requires_grad_(True)
    out_le = _eager_message_gate(lora_e, h1, m1)
    out_le.backward(dy)
    h2, m2 = h_in.clone().requires_grad_(True), m_in.clone().requires_grad_(True)
    out_lt = lora_t(h2, m2)
    out_lt.backward(dy)
    torch.testing.assert_close(out_lt, out_le, atol=2e-2, rtol=2e-2)
    for (name, pe), (_, pt) in zip(lora_e.named_parameters(), lora_t.named_parameters(), strict=True):
        if pe.requires_grad:
            torch.testing.assert_close(pt.grad.float(), pe.grad.float(), atol=2e-2, rtol=2e-2, msg=name)


def test_batched_inkling2_relative_flex_parity() -> None:
    """Canonical multi-row batches run one batched FlexAttention call matching eager fwd+bwd, and padded falls back."""
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    gen = torch.Generator(device=DEV).manual_seed(37)
    batch, heads, kv_heads, length, head_dim, extent = 4, 8, 2, 160, 128, 64

    class _Layer(torch.nn.Module):
        num_key_value_groups = heads // kv_heads
        training = True

    def _run_eager(q, k, v, rel, sinks):
        pos = torch.arange(length, device=DEV)
        dist = pos[:, None] - pos[None, :]
        idx = dist.clamp(0, extent - 1)[None, None].expand(batch, heads, -1, -1)
        bias = rel.gather(-1, idx).masked_fill((dist < 0) | (dist >= extent), 0.0)
        causal = torch.full((length, length), float("-inf"), device=DEV, dtype=q.dtype).triu(1)[None, None]
        out, _ = inkling2_modeling.eager_attention_forward(
            _Layer(), q, k, v, causal, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        return out

    q = torch.randn(batch, heads, length, head_dim, device=DEV, dtype=torch.bfloat16, generator=gen)
    k = torch.randn(batch, kv_heads, length, head_dim, device=DEV, dtype=torch.bfloat16, generator=gen)
    v = torch.randn(batch, kv_heads, length, head_dim, device=DEV, dtype=torch.bfloat16, generator=gen)
    rel = torch.randn(batch, length, heads, extent, device=DEV, dtype=torch.bfloat16, generator=gen)
    sinks = torch.randn(batch, heads, length, 1, device=DEV, dtype=torch.bfloat16, generator=gen)
    dout = torch.randn(batch, length, heads, head_dim, device=DEV, dtype=torch.bfloat16, generator=gen)

    q1, k1, v1, r1, s1 = (t.clone().requires_grad_(True) for t in (q, k, v, rel, sinks))
    o1 = _run_eager(q1, k1, v1, r1.transpose(1, 2), s1)
    o1.backward(dout)

    q2, k2, v2, r2, s2 = (t.clone().requires_grad_(True) for t in (q, k, v, rel, sinks))
    o2, _ = inkling2_relative_flex_attention(
        _Layer(), q2, k2, v2, None, scaling=head_dim**-0.5, position_bias=r2.transpose(1, 2), sinks=s2
    )
    o2.backward(dout)

    torch.testing.assert_close(o2.float(), o1.float(), atol=2e-2, rtol=2e-2)
    for got, ref in zip(
        (q2.grad, k2.grad, v2.grad, r2.grad, s2.grad), (q1.grad, k1.grad, v1.grad, r1.grad, s1.grad), strict=True
    ):
        torch.testing.assert_close(got.float(), ref.float(), atol=5e-2, rtol=5e-2)

    # Varying (B, length) hits the compiled batched graph with zero recompiles; padded rows fall back to per-row.
    with patch.object(torch._dynamo.config, "error_on_recompile", True):
        q3 = torch.randn(3, heads, 192, head_dim, device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=True)
        k3 = torch.randn(
            3, kv_heads, 192, head_dim, device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=True
        )
        v3 = torch.randn(
            3, kv_heads, 192, head_dim, device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=True
        )
        r3 = torch.randn(3, 192, heads, extent, device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=True)
        s3 = torch.randn(3, heads, 192, 1, device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=True)
        o3, _ = inkling2_relative_flex_attention(
            _Layer(), q3, k3, v3, None, scaling=head_dim**-0.5, position_bias=r3.transpose(1, 2), sinks=s3
        )
        o3.float().sum().backward()
        assert torch.isfinite(o3).all() and torch.isfinite(q3.grad).all()

    pad_mask = torch.ones(batch, length, device=DEV, dtype=torch.long)
    pad_mask[1, :17] = 0
    o_pad, _ = inkling2_relative_flex_attention(
        _Layer(),
        q.detach(),
        k.detach(),
        v.detach(),
        pad_mask,
        scaling=head_dim**-0.5,
        position_bias=rel.detach().transpose(1, 2),
        sinks=sinks.detach(),
    )
    torch.testing.assert_close(o_pad[0].float(), o1[0].float(), atol=2e-2, rtol=2e-2)
    assert torch.isfinite(o_pad).all()


def test_inkling2_loop_10step_sft_lora_parity() -> None:
    """10-step synthetic Inkling-2-Loop SFT LoRA run: eager vs full 3-kernel Triton stack (<1e-3 loss parity)."""
    apply_inkling2_patches()
    torch.manual_seed(42)
    cfg = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "final_logit_softcapping": 30.0})
    cfg._attn_implementation = "eager"

    base = Inkling2LoopForCausalLM(cfg).to(device=DEV, dtype=torch.bfloat16)
    excite_messages(base)
    apply_ep_layers(base, single_process_ep_config(cfg.n_routed_experts))

    # Confirm EPInkling2LoopMoELayer latched SoftcappedSwiGLUCombine.
    ep_blocks = [m for m in base.modules() if isinstance(m, EPInkling2LoopMoELayer)]
    assert ep_blocks and all(isinstance(m._fused_glu_mul, SoftcappedSwiGLUCombine) for m in ep_blocks)

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
    )
    eager_model = get_peft_model(copy.deepcopy(base), lora_cfg).train()
    triton_model = get_peft_model(copy.deepcopy(base), lora_cfg).train()
    triton_model.load_state_dict(eager_model.state_dict())

    # Wire fused softcap LCE forward on the Triton model's base causal LM.
    triton_inner = triton_model.get_base_model()
    triton_inner.forward = MethodType(build_lce_forward(router_aux_loss_in_head=False, fp32_logits=True), triton_inner)

    opt_eager = torch.optim.AdamW([p for p in eager_model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
    opt_triton = torch.optim.AdamW(
        [p for p in triton_model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0
    )

    gen = torch.Generator(device=DEV).manual_seed(123)
    vocab = cfg.unpadded_vocab_size

    # Step-0 isolated kernel breakdown so any numeric delta is attributed to the exact kernel.
    with torch.no_grad():
        diag_ids = torch.randint(3, vocab, (1, 48), device=DEV, generator=torch.Generator(device=DEV).manual_seed(7))
        diag_lbl = diag_ids.clone()
        diag_lbl[:, :12] = -100
        with (
            patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
            patch.object(block_attn_residual, "_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED", False),
            patch.object(message_gate, "_FUSED_MESSAGE_GATE_ENABLED", False),
        ):
            ref_loss = eager_model(input_ids=diag_ids, labels=diag_lbl, use_cache=False).loss.item()
        with (
            patch.object(fused_glu, "_FUSED_GLU_ENABLED", True),
            patch.object(block_attn_residual, "_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED", False),
            patch.object(message_gate, "_FUSED_MESSAGE_GATE_ENABLED", False),
        ):
            d_glu = abs(eager_model(input_ids=diag_ids, labels=diag_lbl, use_cache=False).loss.item() - ref_loss)
        with (
            patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
            patch.object(block_attn_residual, "_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED", True),
            patch.object(message_gate, "_FUSED_MESSAGE_GATE_ENABLED", False),
        ):
            d_res = abs(eager_model(input_ids=diag_ids, labels=diag_lbl, use_cache=False).loss.item() - ref_loss)
        with (
            patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
            patch.object(block_attn_residual, "_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED", False),
            patch.object(message_gate, "_FUSED_MESSAGE_GATE_ENABLED", True),
        ):
            d_mg = abs(eager_model(input_ids=diag_ids, labels=diag_lbl, use_cache=False).loss.item() - ref_loss)
        with (
            patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
            patch.object(block_attn_residual, "_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED", False),
            patch.object(message_gate, "_FUSED_MESSAGE_GATE_ENABLED", False),
        ):
            d_lce = abs(
                triton_model(
                    input_ids=diag_ids, labels=diag_lbl, use_cache=False, skip_logits=True, return_token_accuracy=True
                ).loss.item()
                - ref_loss
            )
        log(
            f"  Step-0 isolated loss diffs vs eager (ref={ref_loss:.6f}): "
            f"swiglu={d_glu:.2e}, block_res={d_res:.2e}, msg_gate={d_mg:.2e}, softcap_lce={d_lce:.2e}"
        )

    max_loss_diff = 0.0
    max_rel_diff = 0.0
    for step in range(10):
        input_ids = torch.randint(3, vocab, (1, 48), device=DEV, generator=gen)
        labels = input_ids.clone()
        labels[:, :12] = -100  # completion-only mask

        # Eager reference (all 4 kernels disabled).
        opt_eager.zero_grad(set_to_none=True)
        with (
            patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
            patch.object(block_attn_residual, "_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED", False),
            patch.object(message_gate, "_FUSED_MESSAGE_GATE_ENABLED", False),
        ):
            out_e = eager_model(input_ids=input_ids, labels=labels, use_cache=False)
            out_e.loss.backward()
        opt_eager.step()
        with torch.no_grad():
            shift_l, shift_y = out_e.logits[:, :-1, :], labels[:, 1:]
            valid = shift_y != -100
            acc_e = ((shift_l.argmax(dim=-1) == shift_y) & valid).float().sum() / valid.sum().clamp_min(1)

        # Full 3-kernel Triton stack (skip_logits=True, return_token_accuracy=True).
        opt_triton.zero_grad(set_to_none=True)
        out_t = triton_model(
            input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True, return_token_accuracy=True
        )
        assert out_t.logits is None, "fused softcap LCE materialized full logits"
        assert out_t.token_accuracy is not None, "fused softcap LCE returned no token_accuracy"
        out_t.loss.backward()
        opt_triton.step()

        diff = abs(out_e.loss.item() - out_t.loss.item())
        rel_diff = diff / max(abs(out_e.loss.item()), 1e-8)
        max_loss_diff = max(max_loss_diff, diff)
        max_rel_diff = max(max_rel_diff, rel_diff)
        # Halo official opt parity bar is 0.5% relative; enforce 5x tighter (<0.1% rel, <5e-3 abs) across 10 steps.
        assert rel_diff < 1e-3 and diff < 5e-3, (
            f"step {step}: eager={out_e.loss.item():.6f}, triton={out_t.loss.item():.6f} "
            f"(diff={diff:.2e}, rel={rel_diff:.2e})"
        )
        torch.testing.assert_close(out_t.token_accuracy, acc_e, atol=1e-5, rtol=1e-5)

    log(
        f"  10-step Inkling-2-Loop SFT LoRA parity passed: "
        f"max_loss_diff={max_loss_diff:.2e}, max_rel_diff={max_rel_diff:.2e}"
    )


def test_inkling2_loop_vlm_lce_parity() -> None:
    """Inkling2LoopForConditionalGeneration fused LCE matches native on image rows (skip_logits=True & False)."""
    apply_inkling2_patches()
    torch.manual_seed(0)
    ref_model, image_row, _ = composite_model_and_rows("inkling2_loop")
    excite_messages(ref_model)
    ref_model = ref_model.to(device=DEV, dtype=torch.bfloat16).train()
    ref_model.config._attn_implementation = "eager"

    fused_model = copy.deepcopy(ref_model)
    fused_model.forward = MethodType(build_lce_forward(router_aux_loss_in_head=False, fp32_logits=True), fused_model)

    batch = {k: v.to(device=DEV) for k, v in image_row.items()}
    with (
        patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
        patch.object(block_attn_residual, "_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED", False),
        patch.object(message_gate, "_FUSED_MESSAGE_GATE_ENABLED", False),
    ):
        ref_out = ref_model(**batch, use_cache=False)
        ref_out.loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in ref_model.named_parameters() if p.grad is not None}

    # 1) skip_logits=True: fused softcap CE, token_accuracy, VLM kwargs, and preserved image_hidden_states.
    fused_model.zero_grad(set_to_none=True)
    fused_out = fused_model(**batch, use_cache=False, skip_logits=True, return_token_accuracy=True)
    assert fused_out.logits is None
    assert fused_out.token_accuracy is not None
    if hasattr(ref_out, "image_hidden_states") and ref_out.image_hidden_states is not None:
        fused_img = getattr(fused_out, "image_hidden_states", None)
        assert fused_img is not None
        if isinstance(ref_out.image_hidden_states, (tuple, list)):
            assert isinstance(fused_img, (tuple, list)) and len(fused_img) == len(ref_out.image_hidden_states)
            for f_t, r_t in zip(fused_img, ref_out.image_hidden_states, strict=True):
                if r_t is None:
                    assert f_t is None
                else:
                    torch.testing.assert_close(f_t.float(), r_t.float(), atol=1e-2, rtol=1e-2)
        else:
            torch.testing.assert_close(fused_img.float(), ref_out.image_hidden_states.float(), atol=1e-2, rtol=1e-2)
    fused_out.loss.backward()
    torch.testing.assert_close(fused_out.loss, ref_out.loss, atol=2e-2, rtol=1e-2)
    for name, p in fused_model.named_parameters():
        if name in ref_grads:
            assert p.grad is not None, f"missing grad on {name}"

    # 2) skip_logits=False: unfused fp32 logits and non-loss VLM/TRL kwargs stripped before loss_function.
    fused_model.zero_grad(set_to_none=True)
    unfused_out = fused_model(
        **batch,
        use_cache=False,
        skip_logits=False,
        return_token_accuracy=True,
        use_token_scaling=False,
    )
    assert unfused_out.logits is not None and unfused_out.logits.dtype == torch.float32
    torch.testing.assert_close(unfused_out.loss, ref_out.loss, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(unfused_out.logits, ref_out.logits, atol=5e-2, rtol=2e-2)
    unfused_out.loss.backward()


def test_short_conv_parity() -> None:
    """Zero-sync Triton ShortConvolution and DynamicShortConvolution match eager forward+backward + doc isolation."""
    apply_inkling2_patches()
    gen = torch.Generator(device=DEV).manual_seed(51)
    for k_size in (3, 4, 5):
        convs = []
        # Upstream causal_conv1d_fn only supports conv_kernel_size in 2..4; DynamicShortConvolution supports 3..5.
        if k_size <= 4:
            convs.append(
                Inkling2LoopShortConvolution(384, k_size, layer_idx=0, conv_idx=0).to(device=DEV, dtype=torch.bfloat16)
            )
        convs.append(
            Inkling2LoopDynamicShortConvolution(384, 384, 6, k_size, layer_idx=0, conv_idx=0).to(
                device=DEV, dtype=torch.bfloat16
            )
        )
        x_in = torch.randn(1, 130, 384, device=DEV, dtype=torch.bfloat16, generator=gen)
        d_in = torch.randn(1, 130, 384, device=DEV, dtype=torch.bfloat16, generator=gen)
        dy = torch.randn(1, 130, 384, device=DEV, dtype=torch.bfloat16, generator=gen)
        pos = torch.cat(
            [torch.arange(55, device=DEV), torch.arange(45, device=DEV), torch.arange(30, device=DEV)]
        ).unsqueeze(0)

        for mod in convs:
            mod_e, mod_t = copy.deepcopy(mod), copy.deepcopy(mod)
            x1 = x_in.clone().requires_grad_(True)
            d1 = d_in.clone().requires_grad_(True)
            mod_e.document_positions = pos.clone()
            with patch.object(short_conv, "_FUSED_SHORT_CONV_ENABLED", False):
                y_e = mod_e(x1, d1)
            mod_e.document_positions = None
            y_e.backward(dy)

            # Warm forward and backward compiles before strict zero-sync enforcement.
            mod_t.document_positions = pos.clone()
            xw = x_in.clone().requires_grad_(True)
            dw = d_in.clone().requires_grad_(True)
            mod_t(xw, dw).backward(dy)
            mod_t.zero_grad(set_to_none=True)

            x2 = x_in.clone().requires_grad_(True)
            d2 = d_in.clone().requires_grad_(True)
            torch.cuda.set_sync_debug_mode("error")
            try:
                y_t = mod_t(x2, d2)
                y_t.backward(dy)
            finally:
                mod_t.document_positions = None
                torch.cuda.set_sync_debug_mode("default")

            torch.testing.assert_close(y_t.float(), y_e.float(), atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(x2.grad.float(), x1.grad.float(), atol=2e-2, rtol=2e-2)
            if d1.grad is not None:
                torch.testing.assert_close(d2.grad.float(), d1.grad.float(), atol=3e-2, rtol=3e-2)
            for (n_e, p_e), (_, p_t) in zip(mod_e.named_parameters(), mod_t.named_parameters(), strict=True):
                if p_e.grad is not None:
                    torch.testing.assert_close(p_t.grad.float(), p_e.grad.float(), atol=3e-2, rtol=3e-2, msg=n_e)


def test_fused_grad_norm_parity() -> None:
    """Single-pass Triton L2 grad norm + clip matches fp32 reference with zero host syncs and inf/nan parity."""
    gen = torch.Generator(device=DEV).manual_seed(61)
    for clip_val in (0.5, 1e6):
        grads = [
            torch.randn(1027, device=DEV, dtype=torch.bfloat16, generator=gen) * 3.0,
            torch.randn(512, 64, device=DEV, dtype=torch.float32, generator=gen) * 2.0,
            torch.randn(17, device=DEV, dtype=torch.bfloat16, generator=gen),
        ]
        # Exact fp32 L2 norm reference (torch.nn.utils.clip_grad_norm_ accumulates per-bf16 tensor norms in bf16).
        ref_norm = torch.linalg.vector_norm(torch.stack([g.norm(dtype=torch.float32) for g in grads]))
        coeff = (clip_val / (ref_norm + 1e-6)).clamp(max=1.0)
        ref_clipped = [(g.float() * coeff).to(g.dtype) for g in grads]
        shards = [g.clone() for g in grads]

        # Warm workspace and kernels before strict zero-sync check.
        fused_grad_clip([g.clone() for g in grads], max_norm=clip_val)
        torch.cuda.set_sync_debug_mode("error")
        try:
            got_norm = fused_grad_clip(shards, max_norm=clip_val)
        finally:
            torch.cuda.set_sync_debug_mode("default")

        torch.testing.assert_close(got_norm.float(), ref_norm.float(), atol=1e-5, rtol=1e-5)
        for g_ref, g_got in zip(ref_clipped, shards, strict=True):
            torch.testing.assert_close(g_got.float(), g_ref.float(), atol=2e-2, rtol=2e-2)

    # Inf and NaN semantics match overflow-safe global clipping.
    inf_shards = [torch.tensor([1.0, float("inf")], device=DEV, dtype=torch.float32)]
    n_inf = fused_grad_clip(inf_shards, max_norm=1.0)
    assert torch.isinf(n_inf) and torch.equal(inf_shards[0], torch.zeros_like(inf_shards[0]))


def test_adapter_pack_gpu_parity() -> None:
    """Coalesced GPU expert wire packing matches Halo's CPU reference bit for bit on EP1 Inkling2Loop adapters."""
    torch.manual_seed(71)
    cfg = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    base = Inkling2LoopForCausalLM(cfg).to(device=DEV, dtype=torch.bfloat16)
    ep_cfg = single_process_ep_config(
        cfg.n_routed_experts,
        expert_lora=ExpertLoraSpec(r=8, alpha=16),
    )
    apply_ep_layers(base, ep_cfg)
    for name, p in base.named_parameters():
        if "lora_" in name:
            with torch.no_grad():
                p.normal_(std=0.2)

    scaling = 2.0
    respell = _build_hub_respeller(base)
    got_wire = gather_and_pack_expert_wire_adapters(base, scaling=scaling, respell=respell)
    assert got_wire is not None and len(got_wire) > 0

    cpu_gathered = {}
    for layer_name, layer in expert_lora_layers(base):
        for attr_name, ckpt_key in layer._expert_lora_slots():
            cpu_gathered[f"{layer_name}.{ckpt_key}"] = getattr(layer, attr_name).data.detach().cpu().clone()
    ref_wire = wire_adapter_tensors(_engine_expert_adapters(base, cpu_gathered), scaling)

    assert got_wire.keys() == ref_wire.keys()
    for key in ref_wire:
        assert got_wire[key].device.type == "cpu" and got_wire[key].dtype == torch.bfloat16
        assert torch.equal(got_wire[key].view(torch.int16), ref_wire[key].view(torch.int16)), key


def _measure_fwd_bwd(fn, clear_fn, warmup: int = 2, iters: int = 5) -> tuple[float, float] | None:
    """Returns ``(mean_ms, peak_gib)`` or ``None`` if CUDA OOMs."""
    try:
        for _ in range(warmup):
            clear_fn()
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for _ in range(iters):
            clear_fn()
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / iters * 1e3
        peak_gib = (torch.cuda.max_memory_allocated() - base) / 2**30
        return ms, peak_gib
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None


def _bench_ce(T: int, w_ce: torch.Tensor) -> float | None:
    h_ce = (torch.randn(T, w_ce.shape[1], device=DEV, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    t_ce = torch.randint(0, w_ce.shape[0], (T,), device=DEV, dtype=torch.long)

    def _clr():
        h_ce.grad = None

    e_ce = _measure_fwd_bwd(lambda: _eager_softcap_ce(h_ce, w_ce, t_ce, softcap=30.0)[0].backward(), _clr)
    t_res = _measure_fwd_bwd(
        lambda: zero_sync_softcap_linear_ce(h_ce, w_ce, t_ce, softcap=30.0, return_token_accuracy=True)[0].backward(),
        _clr,
    )
    e_str = "OOM" if e_ce is None else f"{e_ce[0]:.2f}ms/{e_ce[1]:.2f}GiB"
    t_str = "OOM" if t_res is None else f"{t_res[0]:.2f}ms/{t_res[1]:.2f}GiB"
    log(f"  SoftcapCE T={T}: eager={e_str}, triton={t_str}")
    return None if t_res is None else t_res[0]


def _bench_res(T: int, K: int, Q: int, H: int) -> float | None:
    bs = torch.randn(1, T, K, H, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    pa = torch.randn(1, T, H, device=DEV, dtype=torch.float32, requires_grad=True)
    qs = torch.randn(Q, H, device=DEV, dtype=torch.float32)
    dout = torch.randn(1, T, Q, H, device=DEV, dtype=torch.float32)

    def _clr():
        bs.grad = pa.grad = None

    e_res = _measure_fwd_bwd(lambda: _eager_block_res(bs, pa, qs).backward(dout), _clr)
    t_res = _measure_fwd_bwd(lambda: fused_block_attention_residual(bs, pa, qs).backward(dout), _clr)
    e_str = "OOM" if e_res is None else f"{e_res[0]:.2f}ms/{e_res[1]:.2f}GiB"
    t_str = "OOM" if t_res is None else f"{t_res[0]:.2f}ms/{t_res[1]:.2f}GiB"
    log(f"  BlockAttnRes K={K} Q={Q} T={T}: eager={e_str}, triton={t_str}")
    return None if t_res is None else t_res[0]


def _bench_mg(T: int, H: int, r: int, gate: Inkling2LoopMessageGate) -> tuple[float | None, float | None]:
    h_mg = torch.randn(1, T, H, device=DEV, dtype=torch.float32, requires_grad=True)
    m_mg = torch.randn(1, T, H, device=DEV, dtype=torch.float32, requires_grad=True)
    dy_mg = torch.randn(1, T, H, device=DEV, dtype=torch.float32)

    def _clr():
        h_mg.grad = m_mg.grad = None
        gate.zero_grad(set_to_none=True)

    for p in gate.parameters():
        p.requires_grad_(True)
    e_mg = _measure_fwd_bwd(lambda: _eager_message_gate(gate, h_mg, m_mg).backward(dy_mg), _clr)
    t_mg = _measure_fwd_bwd(lambda: gate(h_mg, m_mg).backward(dy_mg), _clr)
    e_str = "OOM" if e_mg is None else f"{e_mg[0]:.2f}ms/{e_mg[1]:.2f}GiB"
    t_str = "OOM" if t_mg is None else f"{t_mg[0]:.2f}ms/{t_mg[1]:.2f}GiB"
    log(f"  MessageGate (trainable) H={H} r={r} T={T}: eager={e_str}, triton={t_str}")

    for p in gate.parameters():
        p.requires_grad_(False)
    ef_mg = _measure_fwd_bwd(lambda: _eager_message_gate(gate, h_mg, m_mg).backward(dy_mg), _clr)
    tf_mg = _measure_fwd_bwd(lambda: gate(h_mg, m_mg).backward(dy_mg), _clr)
    ef_str = "OOM" if ef_mg is None else f"{ef_mg[0]:.2f}ms/{ef_mg[1]:.2f}GiB"
    tf_str = "OOM" if tf_mg is None else f"{tf_mg[0]:.2f}ms/{tf_mg[1]:.2f}GiB"
    log(f"  MessageGate (frozen LoRA) H={H} r={r} T={T}: eager={ef_str}, triton={tf_str}")
    return (None if t_mg is None else t_mg[0]), (None if tf_mg is None else tf_mg[0])


def run_microbenchmarks() -> dict[str, float]:
    """Eager vs Triton wall-clock ms & peak HBM across T in {1024, 4096, 16384}."""
    apply_inkling2_patches()
    metrics: dict[str, float] = {}
    V, H, r, K = 200058, 2304, 64, 6
    w_ce = torch.randn(V, H, device=DEV, dtype=torch.bfloat16) * 0.02
    cfg_mg = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "hidden_size": H, "loop_gate_rank": r})
    gate = Inkling2LoopMessageGate(cfg_mg).to(device=DEV, dtype=torch.bfloat16)

    log("  --- Microbenchmarks (fwd+bwd ms / peak GiB) ---")
    for T in (1024, 4096, 16384):
        if (ms := _bench_ce(T, w_ce)) is not None:
            metrics[f"ce_triton_ms_{T}"] = ms
        for Q in (1, 4):
            if (ms := _bench_res(T, K, Q, H)) is not None:
                metrics[f"res_q{Q}_triton_ms_{T}"] = ms
        t_ms, tf_ms = _bench_mg(T, H, r, gate)
        if t_ms is not None:
            metrics[f"mg_triton_ms_{T}"] = t_ms
        if tf_ms is not None:
            metrics[f"mg_frozen_triton_ms_{T}"] = tf_ms
    return metrics


@gpu_test_main(exact_world_size=1, prefix="inkling2_triton_opt", partial_state=False)
def run(ctx) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run eager vs Triton microbenchmark suite")
    args, _ = parser.parse_known_args()

    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    record_check(checks, "softcapped_swiglu_parity", test_softcapped_swiglu_parity)
    record_check(checks, "block_attn_residual_parity", test_block_attn_residual_parity)
    record_check(checks, "zero_sync_softcap_linear_ce_parity", test_zero_sync_softcap_linear_ce_parity)
    record_check(checks, "fused_message_gate_parity", test_fused_message_gate_parity)
    record_check(checks, "batched_inkling2_relative_flex_parity", test_batched_inkling2_relative_flex_parity)
    record_check(checks, "short_conv_parity", test_short_conv_parity)
    record_check(checks, "fused_grad_norm_parity", test_fused_grad_norm_parity)
    record_check(checks, "adapter_pack_gpu_parity", test_adapter_pack_gpu_parity)
    record_check(checks, "inkling2_loop_10step_sft_lora_parity", test_inkling2_loop_10step_sft_lora_parity)
    record_check(checks, "inkling2_loop_vlm_lce_parity", test_inkling2_loop_vlm_lce_parity)
    if args.bench:
        record_check(checks, "microbenchmarks", lambda: metrics.update(run_microbenchmarks()))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
