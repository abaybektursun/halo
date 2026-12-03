#!/usr/bin/env python
"""Opt-in vLLM adapter sync gate for ``inkling2_loop`` (``HALO_ALLOW_INKLING2_LOOP_ADAPTER_SYNC=1``): off by default
to preserve existing refusal contracts, enabled explicitly for same-image Workstream-1 RL adapter sync."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model

import halo.trainers.grpo.rollout.adapter_sync as adapter_sync
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.models.moe.family_specs import INKLING2_LOOP
from halo.trainers.grpo.rollout.weight_push import reject_unsyncable_config, serves_family_as_adapter
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_NO_PARALLELISM = SimpleNamespace(is_tp_mode=False, is_pp_mode=False, is_cp_mode=False)


def test_inkling2_loop_adapter_sync_defaults_off():
    cfg = SimpleNamespace(model_type="inkling2_loop", num_experts=16)
    assert INKLING2_LOOP.adapter_sync_backends == ()
    assert not serves_family_as_adapter(cfg, "vllm")
    with pytest.raises(ValueError, match="does not support weight sync"):
        reject_unsyncable_config(cfg, "vllm", adapter_sync=True)


def test_inkling2_loop_adapter_sync_opt_in_passes_vllm_gates(monkeypatch):
    monkeypatch.setenv("HALO_ALLOW_INKLING2_LOOP_ADAPTER_SYNC", "1")
    cfg = SimpleNamespace(model_type="inkling2_loop", num_experts=16)
    assert serves_family_as_adapter(cfg, "vllm")
    assert not serves_family_as_adapter(cfg, "sglang")
    reject_unsyncable_config(cfg, "vllm", adapter_sync=True)
    assert VLLMWeightSyncClient.image_for(("inkling2_loop",)) == VLLMWeightSyncClient.INKLING2_IMAGE
    assert VLLMWeightSyncClient.serves_expert_adapters(("inkling2_loop",))

    torch.manual_seed(0)
    base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    ep_cfg = single_process_ep_config(
        base.config.n_routed_experts,
        expert_lora=ExpertLoraSpec(r=8, alpha=16),
    )
    apply_ep_layers(base, ep_cfg)
    peft_model = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=r".*self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        ),
    ).to(torch.bfloat16)
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=True)
    assert adapter_sync._unadaptable_reasons(peft_model, _NO_PARALLELISM, VLLMWeightSyncClient) == []
    adapter_sync.reject_unadaptable_model(peft_model, parallelism, VLLMWeightSyncClient)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
