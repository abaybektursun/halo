"""Unified profile registry and ``HALO_FUSED_ALL_PROMOTED`` switch for all promoted Halo fused kernels."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass

from halo.env import env_flag, env_pinned, env_str, parse_flag

ALL_PROMOTED_ENV_VAR = "HALO_FUSED_ALL_PROMOTED"


@dataclass(frozen=True)
class FusedKernelFlagSpec:
    """Declarative metadata for one promoted ``HALO_FUSED_*`` Triton kernel flag."""

    env_var: str
    module: str
    default_on: bool
    read_at_import: bool = False


FUSED_KERNEL_SPECS: tuple[FusedKernelFlagSpec, ...] = (
    FusedKernelFlagSpec("HALO_FUSED_GLU", "halo.kernels.fused_glu", default_on=True, read_at_import=True),
    FusedKernelFlagSpec(
        "HALO_FUSED_BLOCK_ATTN_RESIDUAL", "halo.kernels.block_attn_residual", default_on=True, read_at_import=True
    ),
    FusedKernelFlagSpec("HALO_FUSED_MESSAGE_GATE", "halo.kernels.message_gate", default_on=True, read_at_import=True),
    FusedKernelFlagSpec("HALO_FUSED_SHORT_CONV", "halo.kernels.short_conv", default_on=True, read_at_import=True),
    FusedKernelFlagSpec("HALO_FUSED_TOPK_ROUTER", "halo.kernels.inkling2_topk_router", default_on=True),
    FusedKernelFlagSpec(
        "HALO_FUSED_DISTILLATION_DIVERGENCES", "halo.kernels.distillation_divergences", default_on=True
    ),
    FusedKernelFlagSpec(
        "HALO_FUSED_MUSE_SPARK_RESIDUAL_GATE", "halo.kernels.muse_spark_residual_gate", default_on=False
    ),
    FusedKernelFlagSpec("HALO_FUSED_QSA_BLOCK_SCORES", "halo.kernels.qsa_block_scores_select", default_on=False),
    FusedKernelFlagSpec("HALO_FUSED_EP_GROUP_LIMITED_TOPK", "halo.kernels.ep_group_limited_topk", default_on=False),
    FusedKernelFlagSpec("HALO_FUSED_GRPO_SCORE_CENTERING", "halo.kernels.grpo_score_centering", default_on=False),
    FusedKernelFlagSpec("HALO_FUSED_BLOCK_FP8_QUANT", "halo.kernels.lowp.block_fp8_triton", default_on=False),
    FusedKernelFlagSpec(
        "HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER", "halo.kernels.cohere2_topk_sigmoid_router", default_on=False
    ),
    FusedKernelFlagSpec("HALO_FUSED_ELASTIC_GGLR_ROUTER", "halo.kernels.inkling2_topk_router", default_on=False),
)

DEFAULT_ON_FUSED_KERNEL_FLAGS: tuple[str, ...] = tuple(spec.env_var for spec in FUSED_KERNEL_SPECS if spec.default_on)
OPT_IN_FUSED_KERNEL_FLAGS: tuple[str, ...] = tuple(spec.env_var for spec in FUSED_KERNEL_SPECS if not spec.default_on)
PROMOTED_FUSED_KERNEL_FLAGS: tuple[str, ...] = tuple(spec.env_var for spec in FUSED_KERNEL_SPECS)

_SPEC_BY_ENV_VAR: dict[str, FusedKernelFlagSpec] = {spec.env_var: spec for spec in FUSED_KERNEL_SPECS}


def all_promoted_fused_kernels_enabled() -> bool:
    """Return True when the unified ``HALO_FUSED_ALL_PROMOTED`` switch is enabled."""
    return env_flag(ALL_PROMOTED_ENV_VAR, False)


def fused_kernel_enabled(flag_name: str, default: bool = False) -> bool:
    """Resolve a single ``HALO_FUSED_*`` flag while honoring explicit ``0`` overrides under ``HALO_FUSED_ALL_PROMOTED``."""
    effective_default = True if all_promoted_fused_kernels_enabled() else bool(default)
    return env_flag(flag_name, effective_default)


def fused_profile_status() -> dict[str, bool]:
    """Return the resolved boolean status of every promoted ``HALO_FUSED_*`` kernel flag."""
    all_on = all_promoted_fused_kernels_enabled()
    return {spec.env_var: env_flag(spec.env_var, True if all_on else spec.default_on) for spec in FUSED_KERNEL_SPECS}


def apply_all_promoted_fused_profile(*, overwrite: bool = False) -> dict[str, bool]:
    """Export all promoted ``HALO_FUSED_*`` flags (and ``HALO_FUSED_ALL_PROMOTED=1``) in ``os.environ``.

    Unless ``overwrite=True``, any flag explicitly set to a valid boolean (such as ``0`` to disable one kernel)
    is preserved. Call before importing import-time-latched kernel modules to affect them as well.
    """
    if overwrite or parse_flag(env_str(ALL_PROMOTED_ENV_VAR) or "") is None:
        os.environ[ALL_PROMOTED_ENV_VAR] = "1"
    for spec in FUSED_KERNEL_SPECS:
        raw = env_str(spec.env_var)
        if overwrite or raw is None or parse_flag(raw) is None:
            os.environ[spec.env_var] = "1"
    return fused_profile_status()


@contextlib.contextmanager
def scoped_all_promoted_fused_profile(*, overwrite: bool = False) -> Iterator[dict[str, bool]]:
    """Temporarily enable all promoted ``HALO_FUSED_*`` flags and restore the prior environment on exit."""
    with contextlib.ExitStack() as stack:
        if overwrite or parse_flag(env_str(ALL_PROMOTED_ENV_VAR) or "") is None:
            stack.enter_context(env_pinned(ALL_PROMOTED_ENV_VAR, "1"))
        for spec in FUSED_KERNEL_SPECS:
            raw = env_str(spec.env_var)
            if overwrite or raw is None or parse_flag(raw) is None:
                stack.enter_context(env_pinned(spec.env_var, "1"))
        yield fused_profile_status()


def get_fused_kernel_spec(flag_name: str) -> FusedKernelFlagSpec:
    """Look up the :class:`FusedKernelFlagSpec` for ``flag_name``."""
    if flag_name not in _SPEC_BY_ENV_VAR:
        raise KeyError(f"Unknown fused kernel flag: {flag_name!r}")
    return _SPEC_BY_ENV_VAR[flag_name]
