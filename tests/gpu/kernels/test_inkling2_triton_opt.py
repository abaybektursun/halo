#!/usr/bin/env python
"""GPU numerical parity and 10-step synthetic SFT LoRA verification for Inkling 2's 3-kernel Triton stack:
1. Packed ``SoftcappedSwiGLUCombine`` (uncapped ``sigmoid(g)``, zero ``chunk()``/``cat()`` copies),
2. Zero-stack ``fused_block_attention_residual`` (BlockAttentionResidual & MessageAttentionResidual),
3. Zero-sync chunked ``zero_sync_softcap_linear_ce`` (softcap + vocab cut + in-register token accuracy)."""

from __future__ import annotations

import copy
from types import MethodType
from unittest.mock import patch

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels import block_attn_residual, fused_glu
from halo.kernels.block_attn_residual import fused_block_attention_residual
from halo.kernels.fused_glu import SoftcappedSwiGLUCombine, softcapped_silu_mul_eager
from halo.kernels.softcap_linear_ce import zero_sync_softcap_linear_ce
from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.models.families.inkling2 import apply_inkling2_patches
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
    for k_blocks in (0, 1, 4, 8):
        for n_queries in (1, 3, 4):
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
        ):
            ref_loss = eager_model(input_ids=diag_ids, labels=diag_lbl, use_cache=False).loss.item()
        with (
            patch.object(fused_glu, "_FUSED_GLU_ENABLED", True),
            patch.object(block_attn_residual, "_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED", False),
        ):
            d_glu = abs(eager_model(input_ids=diag_ids, labels=diag_lbl, use_cache=False).loss.item() - ref_loss)
        with (
            patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
            patch.object(block_attn_residual, "_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED", True),
        ):
            d_res = abs(eager_model(input_ids=diag_ids, labels=diag_lbl, use_cache=False).loss.item() - ref_loss)
        with (
            patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
            patch.object(block_attn_residual, "_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED", False),
        ):
            d_lce = abs(
                triton_model(
                    input_ids=diag_ids, labels=diag_lbl, use_cache=False, skip_logits=True, return_token_accuracy=True
                ).loss.item()
                - ref_loss
            )
        log(
            f"  Step-0 isolated loss diffs vs eager (ref={ref_loss:.6f}): "
            f"swiglu={d_glu:.2e}, block_res={d_res:.2e}, softcap_lce={d_lce:.2e}"
        )

    max_loss_diff = 0.0
    max_rel_diff = 0.0
    for step in range(10):
        input_ids = torch.randint(3, vocab, (1, 48), device=DEV, generator=gen)
        labels = input_ids.clone()
        labels[:, :12] = -100  # completion-only mask

        # Eager reference (all 3 kernels disabled).
        opt_eager.zero_grad(set_to_none=True)
        with (
            patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
            patch.object(block_attn_residual, "_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED", False),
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


@gpu_test_main(exact_world_size=1, prefix="inkling2_triton_opt", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "softcapped_swiglu_parity", test_softcapped_swiglu_parity)
    record_check(checks, "block_attn_residual_parity", test_block_attn_residual_parity)
    record_check(checks, "zero_sync_softcap_linear_ce_parity", test_zero_sync_softcap_linear_ce_parity)
    record_check(checks, "inkling2_loop_10step_sft_lora_parity", test_inkling2_loop_10step_sft_lora_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
