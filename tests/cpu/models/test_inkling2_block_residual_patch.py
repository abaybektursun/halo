"""Inkling 2's block attention residual patch: upstream's residual's outputs and input gradients under the eager
attention, from one block state to the full stack and for one and three queries, as plain matmuls;
``apply_inkling2_patches`` installs it."""

from types import SimpleNamespace

import pytest
import torch
import torch._dynamo
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual

from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _message_attention_residual_forward,
    apply_inkling2_patches,
)

HIDDEN = 64
# Inkling-2-Small's 48 layers in blocks of 6: the final residual reads all eight finished blocks.
BLOCK_COUNTS = (0, 1, 8)


def _scored(forward, module, block_states, partial):
    block_states.grad = partial.grad = None
    outputs = torch.stack(forward(module, block_states, partial))
    weights = torch.linspace(-1.0, 1.0, HIDDEN)
    (outputs * weights).sum().backward()
    return outputs.detach(), block_states.grad.clone(), partial.grad.clone()


@pytest.mark.parametrize("num_queries", [1, 2, 3])
@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_patch_is_the_upstream_residual(num_queries, blocks):
    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states = torch.randn(2, 7, blocks, HIDDEN, requires_grad=True)
    partial = torch.randn(2, 7, HIDDEN, requires_grad=True)
    expected = _scored(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, module, block_states, partial)
    actual = _scored(_block_attention_residual_forward, module, block_states, partial)
    assert actual[0].shape == (num_queries, 2, 7, HIDDEN)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_block_and_message_residual_fullgraph_compile(blocks):
    apply_inkling2_patches()
    torch._dynamo.reset()
    torch.manual_seed(5)

    bar_cfg = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    bar_mod = Inkling2BlockAttentionResidual(bar_cfg, num_queries=2).eval()
    torch.nn.init.normal_(bar_mod.query, std=1.0)

    msg_cfg = Inkling2LoopTextConfig(
        hidden_size=HIDDEN,
        n_layers_per_attn_res_block=1,
        loop_layer_index_start=1,
        loop_layer_index_end=3,
        _attn_implementation="eager",
    )
    msg_mod = Inkling2LoopMessageAttentionResidual(msg_cfg).eval()
    torch.nn.init.normal_(msg_mod.query, std=1.0)

    compiled_bar = torch.compile(bar_mod, fullgraph=True, dynamic=True, backend="eager")
    compiled_msg = torch.compile(msg_mod, fullgraph=True, dynamic=True, backend="eager")

    with torch.inference_mode():
        for seq_len in (1, 5, 8, 16):
            bs = torch.randn(1, seq_len, blocks, HIDDEN)
            pbs = torch.randn(1, seq_len, HIDDEN)
            want_bar = bar_mod(bs, pbs)
            got_bar = compiled_bar(bs, pbs)
            for g, w in zip(got_bar, want_bar, strict=True):
                torch.testing.assert_close(g, w, rtol=1e-5, atol=1e-6)

            want_msg = msg_mod(bs, pbs, 0)
            got_msg = compiled_msg(bs, pbs, 0)
            assert got_msg.shape == (1, seq_len, 4, HIDDEN)
            torch.testing.assert_close(got_msg, want_msg, rtol=1e-5, atol=1e-6)


def test_apply_installs_the_residual_patch():
    apply_inkling2_patches()
    assert Inkling2BlockAttentionResidual.forward is _block_attention_residual_forward
    assert Inkling2LoopMessageAttentionResidual.forward is _message_attention_residual_forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
