"""Muse Spark's residual gates at the precision the release computes them: transformers keeps each gate in fp32 and mixes
the residual stream in fp32, while the toolkit stores the gate at the run dtype (FSDP2 takes one dtype per shard group),
which holds the release's bf16-stored values exactly."""

import torch
from transformers.models.muse_spark import modeling_muse_spark

from halo.kernels.muse_spark_residual_gate import fused_muse_spark_residual_gate
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forward transformers ships, before apply_muse_spark_patches replaces it.
UPSTREAM_RESIDUAL_GATE_FORWARD = modeling_muse_spark.MuseSparkResidualGate.forward


def _residual_gate_forward(self, residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """The upstream forward with the gate upcast at use (fused Triton on CUDA, exact fp32 eager on CPU)."""
    return fused_muse_spark_residual_gate(residual, hidden_states, self.gate, self.temperature, self.eps)


def apply_muse_spark_patches() -> None:
    """Idempotent."""
    gate = modeling_muse_spark.MuseSparkResidualGate
    if gate.forward is _residual_gate_forward:
        return
    verify_upstream_parameters(gate.forward, ("self", "residual", "hidden_states"), "_residual_gate_forward")
    patch_layer_forward(gate, _residual_gate_forward)
