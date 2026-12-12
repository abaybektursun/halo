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

"""Fused zero-spill Triton Inkling-2 MoE softcapped SwiGLU + grouped/gather GEMM kernel (full F+B),
default-on via ``HALO_FUSED_MOE_SWIGLU`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out),
plus arch-aware ``HALO_FUSED_MOE_SWIGLU_COMPILED`` (auto-enabled on Blackwell ``major >= 10`` and
off on Hopper/older unless explicitly overridden) for ``torch.compile(fullgraph=True)`` decode and
opt-in ``HALO_FUSED_MOE_SWIGLU_RECOMPUTE_ACT=1`` to drop ``act`` from ``ctx.save_for_backward`` and
recompute it inside backward with 2D-tiled weighted unpermute backward."""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import env_flag, parse_flag
from halo.hardware import supports_grouped_mm
from halo.kernels.fused_profile import fused_kernel_enabled

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

__all__ = [
    "eager_inkling2_moe_swiglu",
    "fused_inkling2_moe_swiglu",
    "fused_moe_swiglu_compiled_enabled",
    "fused_moe_swiglu_enabled",
    "fused_moe_swiglu_recompute_act_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_DECODE_DTYPES = (torch.bfloat16, torch.float16)
_MOE_SWIGLU_MAX_DECODE_TOKENS = 32
_GM_BM, _GM_BN, _GM_BK = 32, 64, 64
_DEC_GRP_BM, _DEC_GRP_BN, _DEC_GRP_BK = 16, 32, 64


_ORIG_CUDA_IS_AVAILABLE = torch.cuda.is_available
_ORIG_GET_DEVICE_CAPABILITY = torch.cuda.get_device_capability
_CUDA_MAJOR_CAPABILITY_CACHE: dict[int, int] = {}
_MOE_SWIGLU_COMPILED_MIN_CUDA_MAJOR = 10


def _cuda_device_major(device: torch.device | int | str | None = None) -> int | None:
    """Return CUDA compute capability major version for ``device``, or ``None`` on CPU / unavailable CUDA."""
    if not torch.cuda.is_available():
        return None
    cache_key: int | None = None
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        cache_key = device.index
    elif isinstance(device, str):
        parsed = torch.device(device)
        if parsed.type != "cuda":
            return None
        cache_key = parsed.index
    elif isinstance(device, int) and not isinstance(device, bool):
        cache_key = device
    elif device is not None:
        return None

    use_cache = (
        torch.cuda.is_available is _ORIG_CUDA_IS_AVAILABLE
        and torch.cuda.get_device_capability is _ORIG_GET_DEVICE_CAPABILITY
    )
    if use_cache:
        if cache_key is None:
            try:
                cache_key = int(torch.cuda.current_device())
            except (AssertionError, RuntimeError):
                return None
        cached = _CUDA_MAJOR_CAPABILITY_CACHE.get(cache_key)
        if cached is not None:
            return cached
    try:
        major = int(torch.cuda.get_device_capability(device)[0])
    except (AssertionError, RuntimeError, ValueError):
        return None
    if use_cache and cache_key is not None:
        _CUDA_MAJOR_CAPABILITY_CACHE[cache_key] = major
    return major


@torch._dynamo.assume_constant_result
def _default_compiled_for_device(device: torch.device | int | str | None = None) -> bool:
    """Auto-enable compiled MoE decode on Blackwell (``major >= 10``); stay off on Hopper/older and CPU."""
    major = _cuda_device_major(device)
    return major is not None and major >= _MOE_SWIGLU_COMPILED_MIN_CUDA_MAJOR


def fused_moe_swiglu_enabled() -> bool:
    """Return whether the fused Triton Inkling-2 MoE SwiGLU kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_MOE_SWIGLU", True)


def fused_moe_swiglu_compiled_enabled(device: torch.device | int | str | None = None) -> bool:
    """Return whether the ``torch.library.custom_op`` decode path is enabled under ``torch.compile``.

    Returns ``False`` whenever ``HALO_FUSED_MOE_SWIGLU`` is disabled. Honors an explicit non-empty
    ``HALO_FUSED_MOE_SWIGLU_COMPILED`` override; when unset, auto-enables on Blackwell
    (``major >= 10``) and stays off on Hopper/older (``major < 10``) and CPU.
    """
    if not fused_moe_swiglu_enabled():
        return False
    raw = os.environ.get("HALO_FUSED_MOE_SWIGLU_COMPILED")
    if raw is not None and raw.strip():
        parsed = parse_flag(raw)
        if parsed is not None:
            return parsed
        return env_flag("HALO_FUSED_MOE_SWIGLU_COMPILED", _default_compiled_for_device(device))
    return _default_compiled_for_device(device)


def fused_moe_swiglu_recompute_act_enabled() -> bool:
    """Return whether the opt-in activation-recompute MoE SwiGLU backward (saving ``act`` VRAM) is enabled."""
    if not fused_moe_swiglu_enabled():
        return False
    return env_flag("HALO_FUSED_MOE_SWIGLU_RECOMPUTE_ACT", False)


def _is_cuda_tensor(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda


def _is_plain_cuda_tensor(tensor: torch.Tensor) -> bool:
    return _is_cuda_tensor(tensor) and (
        type(tensor) is torch.Tensor or (type(tensor) is torch.nn.Parameter and type(tensor.data) is torch.Tensor)
    )


def eager_inkling2_moe_swiglu(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
) -> torch.Tensor:
    """Exact fp32-accumulated reference matching ``Inkling2Experts.forward``."""
    num_experts = gate_up_proj.shape[0]
    final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index.to(torch.long), num_classes=num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for expert_idx in expert_hit:
        e = expert_idx[0]
        if e == num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[e])
        current_state = hidden_states[token_idx]
        gu = F.linear(current_state, gate_up_proj[e])
        gate, up = gu.chunk(2, dim=-1)
        gf, uf = gate.float(), up.float()
        act = (
            (torch.tanh(gf / gate_softcap) * gate_softcap)
            * torch.sigmoid(gf)
            * (torch.tanh(uf / up_softcap) * up_softcap)
        ).to(gate.dtype)
        current_hidden_states = F.linear(act, down_proj[e])
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

    return final_hidden_states.to(hidden_states.dtype)


def _valid_triton_moe_swiglu_inputs(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
) -> bool:
    if not (
        _HAS_TRITON
        and _is_plain_cuda_tensor(hidden_states)
        and _is_plain_cuda_tensor(top_k_index)
        and _is_plain_cuda_tensor(top_k_weights)
        and _is_plain_cuda_tensor(gate_up_proj)
        and _is_plain_cuda_tensor(down_proj)
        and hidden_states.device
        == top_k_index.device
        == top_k_weights.device
        == gate_up_proj.device
        == down_proj.device
        and hidden_states.ndim == 2
        and top_k_index.ndim == 2
        and top_k_weights.ndim == 2
        and gate_up_proj.ndim == 3
        and down_proj.ndim == 3
    ):
        return False
    M, H = hidden_states.shape
    K = top_k_index.shape[1]
    E = gate_up_proj.shape[0]
    INTER = down_proj.shape[2]
    return (
        M > 0
        and H > 0
        and K > 0
        and E > 0
        and INTER > 0
        and top_k_index.shape == (M, K)
        and top_k_weights.shape == (M, K)
        and gate_up_proj.shape == (E, 2 * INTER, H)
        and down_proj.shape == (E, H, INTER)
        and hidden_states.dtype in _TRITON_DTYPES
        and gate_up_proj.dtype == hidden_states.dtype
        and down_proj.dtype == hidden_states.dtype
        and top_k_weights.dtype in _TRITON_DTYPES
        and 0.0 < gate_softcap < math.inf
        and 0.0 < up_softcap < math.inf
    )


def _can_use_triton_moe_swiglu(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
) -> bool:
    return (
        fused_moe_swiglu_enabled()
        and not torch.compiler.is_compiling()
        and _valid_triton_moe_swiglu_inputs(
            hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, gate_softcap, up_softcap
        )
    )


def _can_use_compiled_moe_swiglu_decode(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
) -> bool:
    return (
        torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and fused_moe_swiglu_enabled()
        and _valid_triton_moe_swiglu_inputs(
            hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, gate_softcap, up_softcap
        )
        and fused_moe_swiglu_compiled_enabled(device=hidden_states.device)
        and 1 <= hidden_states.shape[0] <= _MOE_SWIGLU_MAX_DECODE_TOKENS
        and hidden_states.dtype in _DECODE_DTYPES
    )


if _HAS_TRITON:

    @triton.jit
    def _tanh(x):
        e = tl.exp(-2.0 * tl.abs(x))
        t = (1.0 - e) / (1.0 + e)
        return tl.where(x < 0, -t, t)

    # -------------------------------------------------------------------------
    # Decode v2 kernels (1 <= M <= 32, no grad, bf16/fp16): 0 B spill
    #   - M <= 16: zero-sort coalesced decode GEMV + deterministic L2 combine
    #   - 16 < M <= 32: GPU-sorted fixed-grid grouped decode (zero host syncs)
    # -------------------------------------------------------------------------
    @triton.jit(do_not_specialize=["S"])
    def _decode_gemv_gu_swiglu_k(
        x_ptr,
        gup_ptr,
        exp_ptr,
        act_ptr,
        S,
        H: tl.constexpr,
        INTER: tl.constexpr,
        K_TOP: tl.constexpr,
        gate_sc,
        up_sc,
        BN: tl.constexpr,
        BK: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
    ):
        slot = tl.program_id(0).to(tl.int64)
        if slot >= S:
            return
        bn_id = tl.program_id(1)
        e_val = tl.load(exp_ptr + slot).to(tl.int64)
        tok = slot // K_TOP
        on = bn_id * BN + tl.arange(0, BN)
        mn = on < INTER

        x_base = x_ptr + tok * H
        gup_g = gup_ptr + e_val * (2 * INTER * H)
        gup_u = gup_g + INTER * H

        acc_g = tl.zeros((BN,), dtype=tl.float32)
        acc_u = tl.zeros((BN,), dtype=tl.float32)
        for k0 in range(0, H, BK):
            ok = k0 + tl.arange(0, BK)
            if EVEN_K:
                xv = tl.load(x_base + ok, eviction_policy="evict_last").to(tl.float32)
                if EVEN_N:
                    wg = tl.load(gup_g + on[:, None] * H + ok[None, :], eviction_policy="evict_first").to(tl.float32)
                    wu = tl.load(gup_u + on[:, None] * H + ok[None, :], eviction_policy="evict_first").to(tl.float32)
                else:
                    wg = tl.load(
                        gup_g + on[:, None] * H + ok[None, :],
                        mask=mn[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    wu = tl.load(
                        gup_u + on[:, None] * H + ok[None, :],
                        mask=mn[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
            else:
                mk = ok < H
                m2 = mn[:, None] & mk[None, :]
                xv = tl.load(x_base + ok, mask=mk, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg = tl.load(
                    gup_g + on[:, None] * H + ok[None, :], mask=m2, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                wu = tl.load(
                    gup_u + on[:, None] * H + ok[None, :], mask=m2, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
            acc_g += tl.sum(wg * xv[None, :], axis=1)
            acc_u += tl.sum(wu * xv[None, :], axis=1)

        gate = acc_g.to(act_ptr.dtype.element_ty).to(tl.float32)
        up = acc_u.to(act_ptr.dtype.element_ty).to(tl.float32)
        tg = 2.0 * tl.sigmoid(2.0 * (gate / gate_sc)) - 1.0
        tu = 2.0 * tl.sigmoid(2.0 * (up / up_sc)) - 1.0
        act_val = (tg * gate_sc) * tl.sigmoid(gate) * (tu * up_sc)

        act_base = act_ptr + slot * INTER
        if EVEN_N:
            tl.store(act_base + on, act_val.to(act_ptr.dtype.element_ty))
        else:
            tl.store(act_base + on, act_val.to(act_ptr.dtype.element_ty), mask=mn)

    @triton.jit(do_not_specialize=["S"])
    def _decode_gemv_dn_k(
        act_ptr,
        dn_ptr,
        exp_ptr,
        down_ptr,
        S,
        H: tl.constexpr,
        INTER: tl.constexpr,
        BN_DN: tl.constexpr,
        BK_DN: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
    ):
        slot = tl.program_id(0).to(tl.int64)
        if slot >= S:
            return
        bn_id = tl.program_id(1)
        e_val = tl.load(exp_ptr + slot).to(tl.int64)
        on = bn_id * BN_DN + tl.arange(0, BN_DN)
        mn = on < H

        act_base = act_ptr + slot * INTER
        dn_base = dn_ptr + e_val * (H * INTER)
        acc = tl.zeros((BN_DN,), dtype=tl.float32)
        for k0 in range(0, INTER, BK_DN):
            ok = k0 + tl.arange(0, BK_DN)
            if EVEN_K:
                av = tl.load(act_base + ok, eviction_policy="evict_last").to(tl.float32)
                if EVEN_N:
                    wd = tl.load(dn_base + on[:, None] * INTER + ok[None, :], eviction_policy="evict_first").to(
                        tl.float32
                    )
                else:
                    wd = tl.load(
                        dn_base + on[:, None] * INTER + ok[None, :],
                        mask=mn[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
            else:
                mk = ok < INTER
                av = tl.load(act_base + ok, mask=mk, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wd = tl.load(
                    dn_base + on[:, None] * INTER + ok[None, :],
                    mask=mn[:, None] & mk[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            acc += tl.sum(wd * av[None, :], axis=1)

        down_base = down_ptr + slot * H
        if EVEN_N:
            tl.store(down_base + on, acc.to(down_ptr.dtype.element_ty))
        else:
            tl.store(down_base + on, acc.to(down_ptr.dtype.element_ty), mask=mn)

    @triton.jit
    def _decode_grp_gu_swiglu_k(
        x_ptr,
        gup_ptr,
        order_ptr,
        inv_ptr,
        starts_ptr,
        ends_ptr,
        act_ptr,
        H: tl.constexpr,
        INTER: tl.constexpr,
        K_TOP: tl.constexpr,
        gate_sc,
        up_sc,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        e = tl.program_id(0).to(tl.int64)
        bn_id = tl.program_id(1)
        s0 = tl.load(starts_ptr + e)
        s1 = tl.load(ends_ptr + e)
        if s0 >= s1:
            return
        gup_g = gup_ptr + e * (2 * INTER * H)
        gup_u = gup_g + INTER * H
        on = bn_id * BN + tl.arange(0, BN)
        mn = on < INTER
        for m0 in range(s0, s1, BM):
            om = m0 + tl.arange(0, BM)
            mm = om < s1
            ord_val = tl.load(order_ptr + om, mask=mm, other=0).to(tl.int64)
            if bn_id == 0:
                tl.store(inv_ptr + ord_val, om.to(tl.int32), mask=mm)
            tok = ord_val // K_TOP
            acc_g = tl.zeros((BM, BN), dtype=tl.float32)
            acc_u = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, H, BK):
                ok = k0 + tl.arange(0, BK)
                mk = ok < H
                xv = tl.load(
                    x_ptr + tok[:, None] * H + ok[None, :],
                    mask=mm[:, None] & mk[None, :],
                    other=0.0,
                    eviction_policy="evict_last",
                )
                wm = mn[None, :] & mk[:, None]
                wg = tl.load(gup_g + on[None, :] * H + ok[:, None], mask=wm, other=0.0, eviction_policy="evict_first")
                wu = tl.load(gup_u + on[None, :] * H + ok[:, None], mask=wm, other=0.0, eviction_policy="evict_first")
                acc_g = tl.dot(xv, wg, acc=acc_g)
                acc_u = tl.dot(xv, wu, acc=acc_u)
            gate = acc_g.to(act_ptr.dtype.element_ty).to(tl.float32)
            up = acc_u.to(act_ptr.dtype.element_ty).to(tl.float32)
            tg = 2.0 * tl.sigmoid(2.0 * (gate / gate_sc)) - 1.0
            tu = 2.0 * tl.sigmoid(2.0 * (up / up_sc)) - 1.0
            act_val = (tg * gate_sc) * tl.sigmoid(gate) * (tu * up_sc)
            tl.store(
                act_ptr + om[:, None].to(tl.int64) * INTER + on[None, :],
                act_val.to(act_ptr.dtype.element_ty),
                mask=mm[:, None] & mn[None, :],
            )

    @triton.jit
    def _decode_grp_dn_k(
        act_ptr,
        dn_ptr,
        starts_ptr,
        ends_ptr,
        down_ptr,
        H: tl.constexpr,
        INTER: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        e = tl.program_id(0).to(tl.int64)
        bn_id = tl.program_id(1)
        s0 = tl.load(starts_ptr + e)
        s1 = tl.load(ends_ptr + e)
        if s0 >= s1:
            return
        dn_base = dn_ptr + e * (H * INTER)
        on = bn_id * BN + tl.arange(0, BN)
        mn = on < H
        for m0 in range(s0, s1, BM):
            om = m0 + tl.arange(0, BM)
            mm = om < s1
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, INTER, BK):
                ok = k0 + tl.arange(0, BK)
                mk = ok < INTER
                av = tl.load(
                    act_ptr + om[:, None].to(tl.int64) * INTER + ok[None, :],
                    mask=mm[:, None] & mk[None, :],
                    other=0.0,
                    eviction_policy="evict_last",
                )
                wd = tl.load(
                    dn_base + on[None, :] * INTER + ok[:, None],
                    mask=mn[None, :] & mk[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                acc = tl.dot(av, wd, acc=acc)
            tl.store(
                down_ptr + om[:, None].to(tl.int64) * H + on[None, :],
                acc.to(down_ptr.dtype.element_ty),
                mask=mm[:, None] & mn[None, :],
            )

    @triton.jit(do_not_specialize=["M"])
    def _unpermute_combine_k(
        src_ptr,
        inv_ptr,
        w_ptr,
        out_ptr,
        M,
        H: tl.constexpr,
        K_TOP: tl.constexpr,
        BH: tl.constexpr,
        EVEN_H: tl.constexpr,
        USE_W: tl.constexpr,
        USE_INV: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        if m >= M:
            return
        bh_id = tl.program_id(1)
        oh = bh_id * BH + tl.arange(0, BH)
        mh = oh < H
        acc = tl.zeros((BH,), dtype=tl.float32)
        inv_base = inv_ptr + m * K_TOP
        w_base = w_ptr + m * K_TOP
        for k in range(K_TOP):
            if USE_INV:  # noqa: SIM108 - static constexpr branch pruning for Triton JIT
                p = tl.load(inv_base + k).to(tl.int64)
            else:
                p = m * K_TOP + k
            src_row = src_ptr + p * H
            if EVEN_H:
                v = tl.load(src_row + oh, eviction_policy="evict_first").to(tl.float32)
            else:
                v = tl.load(src_row + oh, mask=mh, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if USE_W:
                acc += v * tl.load(w_base + k).to(tl.float32)
            else:
                acc += v
        out_base = out_ptr + m * H
        if EVEN_H:
            tl.store(out_base + oh, acc.to(out_ptr.dtype.element_ty))
        else:
            tl.store(out_base + oh, acc.to(out_ptr.dtype.element_ty), mask=mh)

    # -------------------------------------------------------------------------
    # Prefill / training kernels
    # -------------------------------------------------------------------------
    @triton.jit(do_not_specialize=["H"])
    def _gather_tokens_kernel(x_ptr, tok_ptr, out_ptr, H, BLOCK_H: tl.constexpr):
        p = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        tok = tl.load(tok_ptr + p).to(tl.int64)
        v = tl.load(x_ptr + tok * H + offs, mask=mask)
        tl.store(out_ptr + p * H + offs, v, mask=mask)

    @triton.jit(do_not_specialize=["INTER"])
    def _softcapped_swiglu_fwd_kernel(gu_ptr, act_ptr, INTER, gate_cap, up_cap, BLOCK: tl.constexpr):
        p = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < INTER
        base = gu_ptr + p * (2 * INTER)
        g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
        sg = 1.0 / (1.0 + tl.exp(-g))
        a = (_tanh(g / gate_cap) * gate_cap) * sg * (_tanh(u / up_cap) * up_cap)
        tl.store(act_ptr + p * INTER + offs, a.to(act_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["INTER"])
    def _softcapped_swiglu_bwd_kernel(gu_ptr, dact_ptr, dgu_ptr, INTER, gate_cap, up_cap, BLOCK: tl.constexpr):
        p = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < INTER
        base = gu_ptr + p * (2 * INTER)
        g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
        da = tl.load(dact_ptr + p * INTER + offs, mask=mask, other=0.0).to(tl.float32)
        sg = 1.0 / (1.0 + tl.exp(-g))
        tg = _tanh(g / gate_cap)
        tu = _tanh(u / up_cap)
        gcap = tg * gate_cap
        ucap = tu * up_cap
        dg = da * ((1.0 - tg * tg) * sg + gcap * sg * (1.0 - sg)) * ucap
        du = da * (gcap * sg) * (1.0 - tu * tu)
        obase = dgu_ptr + p * (2 * INTER)
        tl.store(obase + offs, dg.to(dgu_ptr.dtype.element_ty), mask=mask)
        tl.store(obase + INTER + offs, du.to(dgu_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["H", "K"])
    def _weighted_unpermute_fwd_kernel(down_ptr, inv_ptr, w_ptr, out_ptr, H, K, BLOCK_H: tl.constexpr):
        m = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in range(K):
            slot = tl.load(inv_ptr + m * K + k).to(tl.int64)
            wt = tl.load(w_ptr + m * K + k).to(tl.float32)
            d = tl.load(down_ptr + slot * H + offs, mask=mask, other=0.0).to(tl.float32)
            acc += d * wt
        tl.store(out_ptr + m * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["H", "K"])
    def _weighted_unpermute_bwd_kernel(
        gout_ptr, down_ptr, w_ptr, order_ptr, ddown_ptr, dw_ptr, H, K, BLOCK_H: tl.constexpr
    ):
        p = tl.program_id(0).to(tl.int64)
        flat = tl.load(order_ptr + p).to(tl.int64)
        tok = flat // K
        wt = tl.load(w_ptr + flat).to(tl.float32)
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            g = tl.load(gout_ptr + tok * H + offs, mask=mask, other=0.0).to(tl.float32)
            d = tl.load(down_ptr + p * H + offs, mask=mask, other=0.0).to(tl.float32)
            acc += g * d
            tl.store(ddown_ptr + p * H + offs, (g * wt).to(ddown_ptr.dtype.element_ty), mask=mask)
        tl.store(dw_ptr + flat, tl.sum(acc, axis=0))

    @triton.jit(do_not_specialize=["H", "K"])
    def _scatter_tokens_bwd_kernel(dx_ptr, inv_ptr, out_ptr, H, K, BLOCK_H: tl.constexpr):
        m = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in range(K):
            slot = tl.load(inv_ptr + m * K + k).to(tl.int64)
            acc += tl.load(dx_ptr + slot * H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + m * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

    # -------------------------------------------------------------------------
    # Opt-in v3 VRAM-saver backward kernels (HALO_FUSED_MOE_SWIGLU_RECOMPUTE_ACT=1)
    # -------------------------------------------------------------------------
    @triton.jit(do_not_specialize=["S"])
    def _swiglu_recompute_k(
        gu_ptr,
        io_ptr,
        d_gu_ptr,
        act_out_ptr,
        S,
        INTER: tl.constexpr,
        gate_sc,
        up_sc,
        BI: tl.constexpr,
        EVEN_I: tl.constexpr,
        IS_BWD: tl.constexpr,
        RECOMP_ACT: tl.constexpr,
    ):
        p = tl.program_id(0).to(tl.int64)
        if p >= S:
            return
        bi_id = tl.program_id(1)
        oi = bi_id * BI + tl.arange(0, BI)
        mi = oi < INTER
        gu_base = gu_ptr + p * (2 * INTER)
        if EVEN_I:
            g_raw = tl.load(gu_base + oi, eviction_policy="evict_first").to(tl.float32)
            u_raw = tl.load(gu_base + oi + INTER, eviction_policy="evict_first").to(tl.float32)
        else:
            g_raw = tl.load(gu_base + oi, mask=mi, other=0.0, eviction_policy="evict_first").to(tl.float32)
            u_raw = tl.load(gu_base + oi + INTER, mask=mi, other=0.0, eviction_policy="evict_first").to(tl.float32)

        tg = 2.0 * tl.sigmoid(2.0 * (g_raw / gate_sc)) - 1.0
        tu = 2.0 * tl.sigmoid(2.0 * (u_raw / up_sc)) - 1.0
        sg = tl.sigmoid(g_raw)
        act_g = tg * gate_sc
        act_u = tu * up_sc
        io_base = io_ptr + p * INTER
        if IS_BWD:
            if EVEN_I:
                d_act = tl.load(io_base + oi, eviction_policy="evict_first").to(tl.float32)
            else:
                d_act = tl.load(io_base + oi, mask=mi, other=0.0, eviction_policy="evict_first").to(tl.float32)
            d_g = d_act * ((1.0 - tg * tg) * sg + act_g * sg * (1.0 - sg)) * act_u
            d_u = d_act * (act_g * sg) * (1.0 - tu * tu)
            d_gu_base = d_gu_ptr + p * (2 * INTER)
            if EVEN_I:
                tl.store(d_gu_base + oi, d_g.to(d_gu_ptr.dtype.element_ty), eviction_policy="evict_first")
                tl.store(d_gu_base + oi + INTER, d_u.to(d_gu_ptr.dtype.element_ty), eviction_policy="evict_first")
            else:
                tl.store(d_gu_base + oi, d_g.to(d_gu_ptr.dtype.element_ty), mask=mi, eviction_policy="evict_first")
                tl.store(
                    d_gu_base + oi + INTER, d_u.to(d_gu_ptr.dtype.element_ty), mask=mi, eviction_policy="evict_first"
                )
            if RECOMP_ACT:
                act_val = act_g * sg * act_u
                act_out_base = act_out_ptr + p * INTER
                if EVEN_I:
                    tl.store(
                        act_out_base + oi, act_val.to(act_out_ptr.dtype.element_ty), eviction_policy="evict_first"
                    )
                else:
                    tl.store(
                        act_out_base + oi,
                        act_val.to(act_out_ptr.dtype.element_ty),
                        mask=mi,
                        eviction_policy="evict_first",
                    )
        else:
            act_val = act_g * sg * act_u
            if EVEN_I:
                tl.store(io_base + oi, act_val.to(io_ptr.dtype.element_ty), eviction_policy="evict_first")
            else:
                tl.store(io_base + oi, act_val.to(io_ptr.dtype.element_ty), mask=mi, eviction_policy="evict_first")

    @triton.jit(do_not_specialize=["M"])
    def _weighted_unpermute_bwd_2d_k(
        g_out_ptr,
        down_ptr,
        w_ptr,
        inv_ptr,
        d_down_ptr,
        dw_part_ptr,
        d_w_ptr,
        M,
        H: tl.constexpr,
        K_TOP: tl.constexpr,
        BH: tl.constexpr,
        N_TILES_H: tl.constexpr,
        NT_PAD: tl.constexpr,
        EVEN_H: tl.constexpr,
        REDUCE_ONLY: tl.constexpr,
    ):
        if REDUCE_ONLY:
            s = tl.program_id(0).to(tl.int64)
            if s >= M:
                return
            ot = tl.arange(0, NT_PAD)
            mt = ot < N_TILES_H
            vals = tl.load(dw_part_ptr + s * N_TILES_H + ot, mask=mt, other=0.0)
            tl.store(d_w_ptr + s, tl.sum(vals, axis=0))
            return
        m = tl.program_id(0).to(tl.int64)
        if m >= M:
            return
        bh_id = tl.program_id(1)
        oh = bh_id * BH + tl.arange(0, BH)
        mh = oh < H
        g_base = g_out_ptr + m * H
        if EVEN_H:
            go = tl.load(g_base + oh, eviction_policy="evict_last").to(tl.float32)
        else:
            go = tl.load(g_base + oh, mask=mh, other=0.0, eviction_policy="evict_last").to(tl.float32)
        for k in range(K_TOP):
            flat = m * K_TOP + k
            slot = tl.load(inv_ptr + flat).to(tl.int64)
            wt = tl.load(w_ptr + flat).to(tl.float32)
            dn_base = down_ptr + slot * H
            if EVEN_H:
                dn = tl.load(dn_base + oh, eviction_policy="evict_first").to(tl.float32)
                tl.store(
                    d_down_ptr + slot * H + oh,
                    (go * wt).to(d_down_ptr.dtype.element_ty),
                    eviction_policy="evict_first",
                )
            else:
                dn = tl.load(dn_base + oh, mask=mh, other=0.0, eviction_policy="evict_first").to(tl.float32)
                tl.store(
                    d_down_ptr + slot * H + oh,
                    (go * wt).to(d_down_ptr.dtype.element_ty),
                    mask=mh,
                    eviction_policy="evict_first",
                )
            partial_dw = tl.sum(go * dn, axis=0)
            tl.store(dw_part_ptr + flat * N_TILES_H + bh_id, partial_dw)

    # -------------------------------------------------------------------------
    # Triton grouped GEMM kernels (used when F.grouped_mm does not apply)
    # -------------------------------------------------------------------------
    @triton.jit(do_not_specialize=["KD", "N", "w_se", "w_sk", "w_sn"])
    def _grouped_mm_kernel(
        a_ptr,
        w_ptr,
        out_ptr,
        ts_ptr,
        te_ptr,
        tx_ptr,
        KD,
        N,
        w_se,
        w_sk,
        w_sn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        s0 = tl.load(ts_ptr + pid_t).to(tl.int64)
        s1 = tl.load(te_ptr + pid_t).to(tl.int64)
        e = tl.load(tx_ptr + pid_t).to(tl.int64)
        offs_m = s0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < s1
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        w_base = w_ptr + e * w_se
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, KD, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < KD
            a = tl.load(
                a_ptr + offs_m[:, None] * KD + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w = tl.load(
                w_base + offs_k[:, None] * w_sk + offs_n[None, :] * w_sn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(a, w, input_precision="ieee")
        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit(do_not_specialize=["N", "KD"])
    def _grouped_outer_kernel(
        g_ptr,
        x_ptr,
        out_ptr,
        starts_ptr,
        ends_ptr,
        N,
        KD,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        e = tl.program_id(0).to(tl.int64)
        offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.program_id(2) * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_n = offs_n < N
        mask_k = offs_k < KD
        start = tl.load(starts_ptr + e)
        end = tl.load(ends_ptr + e)
        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        for s0 in range(start, end, BLOCK_S):
            offs_s = (s0 + tl.arange(0, BLOCK_S)).to(tl.int64)
            mask_s = offs_s < end
            g = tl.load(
                g_ptr + offs_s[None, :] * N + offs_n[:, None],
                mask=mask_n[:, None] & mask_s[None, :],
                other=0.0,
            ).to(tl.float32)
            x = tl.load(
                x_ptr + offs_s[:, None] * KD + offs_k[None, :],
                mask=mask_s[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(g, x, input_precision="ieee")
        tl.store(
            out_ptr + (e * N + offs_n[:, None]) * KD + offs_k[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_k[None, :],
        )


def _build_tiles(
    counts: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    block_m: int,
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
    E = counts.numel()
    dev = counts.device
    ntile = (counts + (block_m - 1)) // block_m
    T = int(ntile.sum().item())
    tile_e = torch.repeat_interleave(torch.arange(E, device=dev), ntile)
    first = torch.cumsum(ntile, 0) - ntile
    within = torch.arange(T, device=dev) - first[tile_e]
    t_start = starts[tile_e] + within * block_m
    t_end = torch.minimum(t_start + block_m, ends[tile_e])
    return T, t_start.contiguous(), t_end.contiguous(), tile_e.contiguous()


def _triton_grouped_mm(
    a: torch.Tensor,
    w: torch.Tensor,
    tiles: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor],
    N: int,
    KD: int,
    w_se: int,
    w_sk: int,
    w_sn: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    S = a.shape[0]
    out = torch.empty((S, N), device=a.device, dtype=out_dtype)
    T, ts, te, tx = tiles
    if T > 0:
        grid = (T, triton.cdiv(N, _GM_BN))
        _grouped_mm_kernel[grid](
            a,
            w,
            out,
            ts,
            te,
            tx,
            KD,
            N,
            w_se,
            w_sk,
            w_sn,
            BLOCK_M=_GM_BM,
            BLOCK_N=_GM_BN,
            BLOCK_K=_GM_BK,
            num_warps=4,
        )
    return out


def _triton_grouped_outer(
    g: torch.Tensor,
    x: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    E: int,
    N: int,
    KD: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    out = torch.empty((E, N, KD), device=g.device, dtype=out_dtype)
    grid = (E, triton.cdiv(N, 64), triton.cdiv(KD, 64))
    _grouped_outer_kernel[grid](
        g,
        x,
        out,
        starts,
        ends,
        N,
        KD,
        BLOCK_N=64,
        BLOCK_K=64,
        BLOCK_S=32,
        num_warps=4,
    )
    return out


def _row_block(n: int) -> int:
    return 512 if n >= 512 else max(16, triton.next_power_of_2(n))


class _MoESwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            M, H = hidden_states.shape
            K = top_k_index.shape[1]
            E = gate_up_proj.shape[0]
            INTER = down_proj.shape[2]
            S = M * K
            dtype = hidden_states.dtype
            dev = hidden_states.device

            x = hidden_states.contiguous()
            gup = gate_up_proj.contiguous()
            dn = down_proj.contiguous()
            flat_e = top_k_index.reshape(-1).to(torch.int64)
            flat_w_raw = top_k_weights.reshape(-1).float()
            valid_mask = (flat_e >= 0) & (flat_e < E)
            clamped_e = torch.where(valid_mask, flat_e, E)
            flat_w = torch.where(valid_mask, flat_w_raw, 0.0).contiguous()

            order = torch.argsort(clamped_e, stable=True).contiguous()
            sorted_e = clamped_e[order]
            sorted_valid = sorted_e < E
            tok_ids = (order // K).contiguous()
            counts = torch.bincount(sorted_e, minlength=E + 1)[:E]
            ends64 = torch.cumsum(counts, dim=0)
            offs = ends64.to(torch.int32)
            starts64 = ends64 - counts
            inv = torch.empty_like(order)
            inv[order] = torch.arange(S, device=dev, dtype=order.dtype)

            use_gmm = (
                hasattr(F, "grouped_mm")
                and x.is_cuda
                and dtype in (torch.bfloat16, torch.float16)
                and supports_grouped_mm()
                and (H % 8 == 0)
                and (INTER % 8 == 0)
            )
            mid_dtype = dtype if use_gmm else torch.float32
            tiles = None if use_gmm else _build_tiles(counts, starts64, ends64, _GM_BM)

            BH = _row_block(H)
            BI = _row_block(INTER)

            x_sorted = torch.empty((S, H), device=dev, dtype=dtype)
            _gather_tokens_kernel[(S, triton.cdiv(H, BH))](x, tok_ids, x_sorted, H, BLOCK_H=BH, num_warps=4)

            if use_gmm:
                gu = F.grouped_mm(x_sorted, gup.transpose(1, 2), offs=offs).contiguous()
            else:
                assert tiles is not None
                gu = _triton_grouped_mm(x_sorted, gup, tiles, 2 * INTER, H, 2 * INTER * H, 1, H, mid_dtype)

            act = torch.empty((S, INTER), device=dev, dtype=dtype)
            _softcapped_swiglu_fwd_kernel[(S, triton.cdiv(INTER, BI))](
                gu, act, INTER, gate_cap, up_cap, BLOCK=BI, num_warps=4
            )

            if use_gmm:
                down = F.grouped_mm(act, dn.transpose(1, 2), offs=offs).contiguous()
            else:
                assert tiles is not None
                down = _triton_grouped_mm(act, dn, tiles, H, INTER, H * INTER, 1, INTER, mid_dtype)
            down = torch.where(sorted_valid[:, None], down, 0.0)

            out = torch.empty((M, H), device=dev, dtype=dtype)
            _weighted_unpermute_fwd_kernel[(M, triton.cdiv(H, BH))](
                down, inv, flat_w, out, H, K, BLOCK_H=BH, num_warps=4
            )

        if any(ctx.needs_input_grad[:5]):
            recompute_act = fused_moe_swiglu_recompute_act_enabled()
            if recompute_act:
                ctx.save_for_backward(x_sorted, gu, down, gate_up_proj, down_proj)
            else:
                ctx.save_for_backward(x_sorted, gu, act, down, gate_up_proj, down_proj)
            ctx.recompute_act = recompute_act
            ctx.order = order
            ctx.inv = inv
            ctx.offs = offs
            ctx.starts32 = starts64.to(torch.int32).contiguous()
            ctx.ends32 = offs.contiguous()
            ctx.tiles = tiles
            ctx.flat_w = flat_w
            ctx.valid_mask = valid_mask
            ctx.sorted_valid = sorted_valid
            ctx.top_k_weights_dtype = top_k_weights.dtype
            ctx.use_gmm = use_gmm
            ctx.mid_dtype = mid_dtype
            ctx.dims = (M, H, K, E, INTER)
            ctx.caps = (gate_cap, up_cap)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, g_out: torch.Tensor):
        need_x, _, need_w, need_gup, need_dn, _, _ = ctx.needs_input_grad
        if not (need_x or need_w or need_gup or need_dn):
            return None, None, None, None, None, None, None

        recompute_act = bool(getattr(ctx, "recompute_act", False))
        if recompute_act:
            x_sorted, gu, down, gate_up_proj, down_proj = ctx.saved_tensors
            act = None
        else:
            x_sorted, gu, act, down, gate_up_proj, down_proj = ctx.saved_tensors
        M, H, K, E, INTER = ctx.dims
        S = M * K
        gate_cap, up_cap = ctx.caps
        offs, tiles, use_gmm, mid_dtype = ctx.offs, ctx.tiles, ctx.use_gmm, ctx.mid_dtype
        dtype = x_sorted.dtype
        dev = x_sorted.device

        with torch.autocast(device_type=dev.type, enabled=False):
            gup = gate_up_proj.contiguous()
            dn = down_proj.contiguous()
            g_out_c = g_out.contiguous()

            BH = _row_block(H)
            BI = _row_block(INTER)

            d_down = torch.empty((S, H), device=dev, dtype=mid_dtype)
            d_w = torch.empty((S,), device=dev, dtype=torch.float32)

            if recompute_act:
                bh_2d = 256 if H % 256 == 0 else min(256, max(16, triton.next_power_of_2(H)))
                bi_v3 = 128 if INTER % 128 == 0 else min(128, max(16, triton.next_power_of_2(INTER)))
                n_tiles_h = triton.cdiv(H, bh_2d)
                nt_pad = max(8, triton.next_power_of_2(n_tiles_h))
                dw_part = torch.empty((S, n_tiles_h), device=dev, dtype=torch.float32)
                _weighted_unpermute_bwd_2d_k[(M, n_tiles_h)](
                    g_out_c,
                    down,
                    ctx.flat_w,
                    ctx.inv,
                    d_down,
                    dw_part,
                    d_w,
                    M,
                    H,
                    K,
                    BH=bh_2d,
                    N_TILES_H=n_tiles_h,
                    NT_PAD=nt_pad,
                    EVEN_H=(H % bh_2d == 0),
                    REDUCE_ONLY=False,
                    num_warps=4,
                )
                _weighted_unpermute_bwd_2d_k[(S,)](
                    g_out_c,
                    down,
                    ctx.flat_w,
                    ctx.inv,
                    d_down,
                    dw_part,
                    d_w,
                    S,
                    H,
                    K,
                    BH=bh_2d,
                    N_TILES_H=n_tiles_h,
                    NT_PAD=nt_pad,
                    EVEN_H=(H % bh_2d == 0),
                    REDUCE_ONLY=True,
                    num_warps=2,
                )

                d_dn = None
                d_gup = None
                d_hidden = None

                if need_x or need_gup:
                    if use_gmm:
                        d_act = F.grouped_mm(d_down, dn, offs=offs).contiguous()
                    else:
                        assert tiles is not None
                        d_act = _triton_grouped_mm(d_down, dn, tiles, INTER, H, H * INTER, INTER, 1, dtype)

                    act_tmp = torch.empty((S, INTER), device=dev, dtype=dtype) if need_dn else d_act
                    d_gu = torch.empty((S, 2 * INTER), device=dev, dtype=mid_dtype)
                    _swiglu_recompute_k[(S, triton.cdiv(INTER, bi_v3))](
                        gu,
                        d_act,
                        d_gu,
                        act_tmp,
                        S,
                        INTER,
                        gate_cap,
                        up_cap,
                        BI=bi_v3,
                        EVEN_I=(INTER % bi_v3 == 0),
                        IS_BWD=True,
                        RECOMP_ACT=bool(need_dn),
                        num_warps=4,
                    )

                    if need_dn:
                        if use_gmm:
                            d_dn = F.grouped_mm(d_down.t(), act_tmp, offs=offs)
                        else:
                            d_dn = _triton_grouped_outer(
                                d_down, act_tmp, ctx.starts32, ctx.ends32, E, H, INTER, dn.dtype
                            )
                        del act_tmp

                    if need_gup:
                        if use_gmm:
                            d_gup = F.grouped_mm(d_gu.t(), x_sorted, offs=offs)
                        else:
                            d_gup = _triton_grouped_outer(
                                d_gu, x_sorted, ctx.starts32, ctx.ends32, E, 2 * INTER, H, gup.dtype
                            )

                    if need_x:
                        if use_gmm:
                            d_xs = F.grouped_mm(d_gu, gup, offs=offs).contiguous()
                        else:
                            assert tiles is not None
                            d_xs = _triton_grouped_mm(d_gu, gup, tiles, H, 2 * INTER, 2 * INTER * H, H, 1, dtype)
                        d_xs = torch.where(ctx.sorted_valid[:, None], d_xs, 0.0)
                        d_hidden = torch.empty((M, H), device=dev, dtype=dtype)
                        _scatter_tokens_bwd_kernel[(M, triton.cdiv(H, BH))](
                            d_xs, ctx.inv, d_hidden, H, K, BLOCK_H=BH, num_warps=4
                        )
                elif need_dn:
                    act_tmp = torch.empty((S, INTER), device=dev, dtype=dtype)
                    _swiglu_recompute_k[(S, triton.cdiv(INTER, bi_v3))](
                        gu,
                        act_tmp,
                        act_tmp,
                        act_tmp,
                        S,
                        INTER,
                        gate_cap,
                        up_cap,
                        BI=bi_v3,
                        EVEN_I=(INTER % bi_v3 == 0),
                        IS_BWD=False,
                        RECOMP_ACT=False,
                        num_warps=4,
                    )
                    if use_gmm:
                        d_dn = F.grouped_mm(d_down.t(), act_tmp, offs=offs)
                    else:
                        d_dn = _triton_grouped_outer(d_down, act_tmp, ctx.starts32, ctx.ends32, E, H, INTER, dn.dtype)
                    del act_tmp

                d_w = torch.where(ctx.valid_mask, d_w, 0.0)
                d_wts = d_w.view(M, K).to(ctx.top_k_weights_dtype) if need_w else None
                return d_hidden, None, d_wts, d_gup, d_dn, None, None

            _weighted_unpermute_bwd_kernel[(S,)](
                g_out_c, down, ctx.flat_w, ctx.order, d_down, d_w, H, K, BLOCK_H=BH, num_warps=4
            )

            d_dn = None
            if need_dn:
                assert act is not None
                if use_gmm:
                    d_dn = F.grouped_mm(d_down.t(), act, offs=offs)
                else:
                    d_dn = _triton_grouped_outer(d_down, act, ctx.starts32, ctx.ends32, E, H, INTER, dn.dtype)

            d_gup = None
            d_hidden = None
            if need_x or need_gup:
                if use_gmm:
                    d_act = F.grouped_mm(d_down, dn, offs=offs).contiguous()
                else:
                    assert tiles is not None
                    d_act = _triton_grouped_mm(d_down, dn, tiles, INTER, H, H * INTER, INTER, 1, dtype)

                d_gu = torch.empty((S, 2 * INTER), device=dev, dtype=mid_dtype)
                _softcapped_swiglu_bwd_kernel[(S, triton.cdiv(INTER, BI))](
                    gu, d_act, d_gu, INTER, gate_cap, up_cap, BLOCK=BI, num_warps=4
                )

                if need_gup:
                    if use_gmm:
                        d_gup = F.grouped_mm(d_gu.t(), x_sorted, offs=offs)
                    else:
                        d_gup = _triton_grouped_outer(
                            d_gu, x_sorted, ctx.starts32, ctx.ends32, E, 2 * INTER, H, gup.dtype
                        )

                if need_x:
                    if use_gmm:
                        d_xs = F.grouped_mm(d_gu, gup, offs=offs).contiguous()
                    else:
                        assert tiles is not None
                        d_xs = _triton_grouped_mm(d_gu, gup, tiles, H, 2 * INTER, 2 * INTER * H, H, 1, dtype)
                    d_xs = torch.where(ctx.sorted_valid[:, None], d_xs, 0.0)
                    d_hidden = torch.empty((M, H), device=dev, dtype=dtype)
                    _scatter_tokens_bwd_kernel[(M, triton.cdiv(H, BH))](
                        d_xs, ctx.inv, d_hidden, H, K, BLOCK_H=BH, num_warps=4
                    )

            d_w = torch.where(ctx.valid_mask, d_w, 0.0)
            d_wts = d_w.view(M, K).to(ctx.top_k_weights_dtype) if need_w else None
        return d_hidden, None, d_wts, d_gup, d_dn, None, None


def _decode_gemv_bk(dim: int) -> int:
    if dim >= 256 and dim % 256 == 0:
        return 256
    if dim >= 128:
        return 128
    if dim >= 64:
        return 64
    return max(16, triton.next_power_of_2(dim))


def _decode_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    with torch.autocast(device_type=hidden_states.device.type, enabled=False):
        M, H = hidden_states.shape
        K = top_k_index.shape[1]
        E = gate_up_proj.shape[0]
        INTER = down_proj.shape[2]
        S = M * K
        dev = hidden_states.device
        dtype = hidden_states.dtype

        x = hidden_states.contiguous()
        gup = gate_up_proj.contiguous()
        dn = down_proj.contiguous()
        flat_e_raw = top_k_index.reshape(-1).to(torch.int32)
        valid_mask = (flat_e_raw >= 0) & (flat_e_raw < E)
        flat_w = torch.where(valid_mask, top_k_weights.reshape(-1).float(), 0.0).contiguous()
        BH = 256 if H % 256 == 0 else min(256, max(16, triton.next_power_of_2(H)))

        if M <= 16:
            flat_e = torch.where(valid_mask, flat_e_raw, 0).contiguous()
            act = torch.empty((S, INTER), device=dev, dtype=dtype)
            BN = 8 if M == 1 else 16
            BK = _decode_gemv_bk(H)
            _decode_gemv_gu_swiglu_k[(S, triton.cdiv(INTER, BN))](
                x,
                gup,
                flat_e,
                act,
                S,
                H,
                INTER,
                K,
                gate_cap,
                up_cap,
                BN=BN,
                BK=BK,
                EVEN_K=(H % BK == 0),
                EVEN_N=(INTER % BN == 0),
                num_warps=4,
                num_stages=2,
            )
            down = torch.empty((S, H), device=dev, dtype=dtype)
            BN_DN = 8 if M == 1 else 16
            BK_DN = _decode_gemv_bk(INTER)
            _decode_gemv_dn_k[(S, triton.cdiv(H, BN_DN))](
                act,
                dn,
                flat_e,
                down,
                S,
                H,
                INTER,
                BN_DN=BN_DN,
                BK_DN=BK_DN,
                EVEN_K=(INTER % BK_DN == 0),
                EVEN_N=(H % BN_DN == 0),
                num_warps=4,
                num_stages=2,
            )
            out = torch.empty((M, H), device=dev, dtype=dtype)
            _unpermute_combine_k[(M, triton.cdiv(H, BH))](
                down,
                flat_e,
                flat_w,
                out,
                M,
                H,
                K,
                BH=BH,
                EVEN_H=(H % BH == 0),
                USE_W=True,
                USE_INV=False,
                num_warps=4,
            )
            return out

        clamped_e = torch.where(valid_mask, flat_e_raw, E).contiguous()
        sorted_e, order64 = torch.sort(clamped_e)
        order = order64.to(torch.int32).contiguous()
        counts = torch.bincount(sorted_e, minlength=E + 1)[:E]
        ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
        starts = ends - counts.to(torch.int32)
        inv = torch.zeros(S, device=dev, dtype=torch.int32)

        act = torch.empty((S, INTER), device=dev, dtype=dtype)
        _decode_grp_gu_swiglu_k[(E, triton.cdiv(INTER, _DEC_GRP_BN))](
            x,
            gup,
            order,
            inv,
            starts,
            ends,
            act,
            H,
            INTER,
            K,
            gate_cap,
            up_cap,
            BM=_DEC_GRP_BM,
            BN=_DEC_GRP_BN,
            BK=_DEC_GRP_BK,
            num_warps=4,
            num_stages=2,
        )
        down = torch.zeros((S, H), device=dev, dtype=dtype)
        _decode_grp_dn_k[(E, triton.cdiv(H, _DEC_GRP_BN))](
            act,
            dn,
            starts,
            ends,
            down,
            H,
            INTER,
            BM=_DEC_GRP_BM,
            BN=_DEC_GRP_BN,
            BK=_DEC_GRP_BK,
            num_warps=4,
            num_stages=2,
        )
        out = torch.empty((M, H), device=dev, dtype=dtype)
        _unpermute_combine_k[(M, triton.cdiv(H, BH))](
            down,
            inv,
            flat_w,
            out,
            M,
            H,
            K,
            BH=BH,
            EVEN_H=(H % BH == 0),
            USE_W=True,
            USE_INV=True,
            num_warps=4,
        )
        return out


@torch.library.custom_op("halo_moe::inkling2_moe_swiglu_decode", mutates_args=())
def _moe_swiglu_decode_custom(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    return _decode_forward(
        hidden_states,
        top_k_index,
        top_k_weights,
        gate_up_proj,
        down_proj,
        float(gate_softcap),
        float(up_softcap),
    )


@_moe_swiglu_decode_custom.register_fake
def _moe_swiglu_decode_custom_fake(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    del top_k_index, top_k_weights, gate_up_proj, down_proj, gate_softcap, up_softcap
    return hidden_states.new_empty(hidden_states.shape)


def fused_inkling2_moe_swiglu(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
) -> torch.Tensor:
    """Compute Inkling-2 MoE softcapped SwiGLU FFN using fused Triton decode/prefill/training kernels on CUDA."""
    g_cap = float(gate_softcap)
    u_cap = float(up_softcap)
    if torch.compiler.is_compiling():
        if _can_use_compiled_moe_swiglu_decode(
            hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, g_cap, u_cap
        ):
            return _moe_swiglu_decode_custom(
                hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, g_cap, u_cap
            )
        return eager_inkling2_moe_swiglu(
            hidden_states,
            top_k_index,
            top_k_weights,
            gate_up_proj,
            down_proj,
            gate_softcap=g_cap,
            up_softcap=u_cap,
        )
    if not _can_use_triton_moe_swiglu(
        hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, g_cap, u_cap
    ):
        return eager_inkling2_moe_swiglu(
            hidden_states,
            top_k_index,
            top_k_weights,
            gate_up_proj,
            down_proj,
            gate_softcap=g_cap,
            up_softcap=u_cap,
        )
    M = hidden_states.shape[0]
    if (
        1 <= M <= _MOE_SWIGLU_MAX_DECODE_TOKENS
        and not torch.is_grad_enabled()
        and hidden_states.dtype in _DECODE_DTYPES
        and gate_up_proj.dtype == hidden_states.dtype
        and down_proj.dtype == hidden_states.dtype
    ):
        return _decode_forward(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, g_cap, u_cap)
    return _MoESwiGLUFn.apply(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, g_cap, u_cap)
