"""Shared-prompt prefix KV-cache deduplication and exact multi-branch attention factoring (THM-H1).
Deduplicates identical prompt prefixes across teacher/student rollouts above the L_P >= 512 crossover and provides
Milakov-Gimelshein LSE split merging with fp32 cotangent accumulation."""

from __future__ import annotations

import copy
import inspect
from typing import Any

import torch
import torch.distributed as dist

from halo.models.introspection.config_access import model_type_matches
from halo.models.introspection.unwrapping import base_transformers_model

SHARED_PREFIX_MIN_TOKENS = 512
_EPS = 1e-30


def should_share_prefix(
    prefix_len: int,
    num_branches: int,
    *,
    min_prefix_tokens: int = SHARED_PREFIX_MIN_TOKENS,
) -> bool:
    """Crossover gate: prefix sharing wins once ``prefix_len >= min_prefix_tokens`` with ``>= 2`` branches."""
    return int(prefix_len) >= int(min_prefix_tokens) and int(num_branches) >= 2


def shared_prefix_lengths(
    seq_a: torch.Tensor,
    seq_b: torch.Tensor,
    mask_a: torch.Tensor | None = None,
    mask_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Leading exact matching token count per row between ``seq_a`` and ``seq_b``."""
    if seq_a.ndim != 2 or seq_b.ndim != 2 or seq_a.size(0) != seq_b.size(0):
        raise ValueError(f"Expected 2D tensors with matching batch dim, got {seq_a.shape} and {seq_b.shape}.")
    width = min(seq_a.size(1), seq_b.size(1))
    if width == 0:
        return torch.zeros(seq_a.size(0), dtype=torch.long, device=seq_a.device)
    match = seq_a[:, :width] == seq_b[:, :width]
    if mask_a is not None:
        match = match & mask_a[:, :width].bool()
    if mask_b is not None:
        match = match & mask_b[:, :width].bool()
    return match.cumprod(dim=1).sum(dim=1)


def batch_common_prefix_length(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> int:
    """Leading unpadded token count shared identically by every row in ``input_ids``."""
    if input_ids.ndim != 2 or input_ids.size(0) < 2 or input_ids.size(1) == 0:
        return 0
    row0 = input_ids[:1]
    match = (input_ids == row0).all(dim=0)
    if attention_mask is not None:
        match = match & attention_mask.bool().all(dim=0)
    return int(match.long().cumprod(dim=0).sum().item())


def group_identical_prefixes(
    prefix_ids: torch.Tensor,
    prefix_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Deduplicate identical ``(prefix_ids, prefix_mask)`` rows into ``(unique_idx, gather_idx, min_valid_tokens)``."""
    batch_size = prefix_ids.size(0)
    if batch_size == 0:
        empty = torch.empty(0, dtype=torch.long, device=prefix_ids.device)
        return empty, empty, 0

    dev = prefix_ids.device
    mask_b = prefix_mask.bool()
    min_valid = int(mask_b.sum(dim=1).min().item())

    # On-device uniform-prefix fast path avoids bulk (B, L_P) D2H transfers in standard single-prompt groups.
    if batch_size == 1 or bool(((prefix_ids == prefix_ids[:1]) & (mask_b == mask_b[:1])).all().item()):
        return (
            torch.zeros(1, dtype=torch.long, device=dev),
            torch.zeros(batch_size, dtype=torch.long, device=dev),
            min_valid,
        )

    seen: dict[tuple[bytes, bytes], int] = {}
    unique_rows: list[int] = []
    gather_rows: list[int] = []

    ids_cpu = prefix_ids.detach().cpu()
    mask_cpu = mask_b.detach().cpu()
    for row in range(batch_size):
        key = (ids_cpu[row].numpy().tobytes(), mask_cpu[row].numpy().tobytes())
        group_id = seen.get(key)
        if group_id is None:
            group_id = len(unique_rows)
            seen[key] = group_id
            unique_rows.append(row)
        gather_rows.append(group_id)

    unique_idx = torch.tensor(unique_rows, dtype=torch.long, device=dev)
    gather_idx = torch.tensor(gather_rows, dtype=torch.long, device=dev)
    return unique_idx, gather_idx, min_valid


def consensus_can_share_prefix(local_ok: bool) -> bool:
    """Collective agreement when ``torch.distributed`` is active so every rank takes the same forward pass count."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return bool(local_ok)
    flag = torch.tensor(
        1 if local_ok else 0, dtype=torch.int64, device="cuda" if torch.cuda.is_initialized() else "cpu"
    )
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item() == 1)


def extract_cache(outputs: Any) -> Any | None:
    """Read either HF v5 ``.cache`` or legacy ``.past_key_values`` from model outputs."""
    cache = getattr(outputs, "cache", None)
    if cache is not None:
        return cache
    return getattr(outputs, "past_key_values", None)


def _model_accepts_cache_kwarg(model: Any) -> str | None:
    target = base_transformers_model(model)
    try:
        params = inspect.signature(target.forward).parameters
    except (TypeError, ValueError):
        return None
    if "cache" in params:
        return "cache"
    if "past_key_values" in params:
        return "past_key_values"
    return None


def forward_with_cache(model: Any, *, cache: Any = None, **kwargs) -> Any:
    """Forward ``model`` passing whichever cache kwarg name its signature accepts."""
    if cache is not None:
        kw_name = _model_accepts_cache_kwarg(model)
        if kw_name is None:
            raise TypeError(f"{type(model).__name__}.forward declares neither 'cache' nor 'past_key_values'.")
        kwargs[kw_name] = cache
    return model(**kwargs)


def select_cache_rows(cache: Any, row_indices: torch.Tensor) -> Any:
    """Shallow-clone and gather ``row_indices`` across DynamicCache KV layers and Inkling-2 conv/recurrent states."""
    idx = row_indices.to(dtype=torch.long)
    idx_by_device: dict[torch.device, torch.Tensor] = {idx.device: idx}

    def _idx_on(dev: torch.device) -> torch.Tensor:
        out = idx_by_device.get(dev)
        if out is None:
            out = idx.to(dev)
            idx_by_device[dev] = out
        return out

    layers = getattr(cache, "layers", None)
    if layers is not None:
        cloned = copy.copy(cache)
        new_layers = []
        for layer in layers:
            new_layer = copy.copy(layer)
            conv_states = getattr(layer, "conv_states", None)
            if isinstance(conv_states, dict) and conv_states:
                new_layer.conv_states = {
                    key: tensor.index_select(0, _idx_on(tensor.device)) for key, tensor in conv_states.items()
                }
            rec_state = getattr(layer, "recurrent_states", None)
            if torch.is_tensor(rec_state):
                new_layer.recurrent_states = rec_state.index_select(0, _idx_on(rec_state.device))
            keys_t = getattr(layer, "keys", None)
            target_idx = _idx_on(keys_t.device) if torch.is_tensor(keys_t) else idx
            if hasattr(new_layer, "batch_select_indices"):
                new_layer.batch_select_indices(target_idx)
            else:
                for attr in ("keys", "values"):
                    tensor = getattr(layer, attr, None)
                    if torch.is_tensor(tensor) and tensor.numel() > 0:
                        setattr(new_layer, attr, tensor.index_select(0, _idx_on(tensor.device)))
            new_layers.append(new_layer)
        cloned.layers = new_layers
        return cloned
    if hasattr(cache, "batch_select_indices"):
        cloned = copy.deepcopy(cache)
        cloned.batch_select_indices(idx)
        return cloned
    if isinstance(cache, tuple):
        return tuple(
            tuple(
                tensor.index_select(0, _idx_on(tensor.device)) if torch.is_tensor(tensor) else tensor
                for tensor in entry
            )
            for entry in cache
        )
    raise TypeError(f"Unsupported cache type {type(cache).__name__} for prefix row gathering.")


def clone_and_repeat_cache(cache: Any, repeats: int) -> Any:
    """Clone a batch=1 cache and expand it across ``repeats`` suffixes (including Inkling-2 ``conv_states``)."""
    idx = torch.zeros(repeats, dtype=torch.long)
    return select_cache_rows(cache, idx)


def _uses_inkling2_relative_flex(config: Any) -> bool:
    """True when ``config`` (or its ``text_config``) runs ``inkling2_relative_flex``, which falls back to dense eager
    attention whenever ``q_len != kv_len``."""
    if config is None:
        return False
    for cfg in (config, getattr(config, "text_config", None)):
        if cfg is None:
            continue
        impl = getattr(cfg, "_attn_implementation", None) or getattr(cfg, "attn_implementation", None)
        if impl == "inkling2_relative_flex":
            return True
    return False


def model_supports_prefix_kv_cache(model: Any) -> bool:
    """Whether ``model`` declares a CausalLM cache argument and is safe for text-only prefix KV caching."""
    if _model_accepts_cache_kwarg(model) is None:
        return False
    target = base_transformers_model(model)
    config = getattr(target, "config", None) or getattr(model, "config", None)
    if _uses_inkling2_relative_flex(config):
        return False
    return not (config is not None and model_type_matches(config, "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "lfm2_vl"))


def _run_grouped_prefix_suffix(
    module: Any,
    prefix_ids: torch.Tensor,
    prefix_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    output_attr: str,
    *,
    min_prefix_tokens: int,
    supports_logits_to_keep: bool,
    before_forward: Any | None,
) -> torch.Tensor | None:
    batch_size = prefix_ids.size(0)
    comp_len = completion_ids.size(1)
    if comp_len < 1 or not model_supports_prefix_kv_cache(module):
        consensus_can_share_prefix(False)
        return None

    unique_idx, gather_idx, min_valid = group_identical_prefixes(prefix_ids, prefix_mask)
    local_ok = int(unique_idx.numel()) < batch_size and min_valid >= int(min_prefix_tokens)
    if not consensus_can_share_prefix(local_ok):
        return None

    if before_forward is not None:
        before_forward()
    p_kwargs: dict[str, Any] = {
        "input_ids": prefix_ids.index_select(0, unique_idx),
        "attention_mask": prefix_mask.index_select(0, unique_idx),
        "use_cache": True,
    }
    if supports_logits_to_keep:
        p_kwargs["logits_to_keep"] = 1
    p_out = forward_with_cache(module, **p_kwargs)
    cache = extract_cache(p_out)
    if cache is None:
        return None

    full_cache = select_cache_rows(cache, gather_idx)
    full_mask = torch.cat([prefix_mask, completion_mask], dim=1)
    if before_forward is not None:
        before_forward()
    s_out = forward_with_cache(
        module,
        input_ids=completion_ids,
        attention_mask=full_mask,
        cache=full_cache,
        use_cache=True,
    )
    prefix_last = getattr(p_out, output_attr).index_select(0, gather_idx)[:, -1:, :]
    suffix_vals = getattr(s_out, output_attr)[:, :-1, :]
    return torch.cat([prefix_last, suffix_vals], dim=1)


def _run_common_prefix_suffix(
    module: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    output_attr: str,
    *,
    min_prefix_tokens: int,
    before_forward: Any | None,
) -> torch.Tensor | None:
    batch_size, seq_len = input_ids.shape
    if batch_size < 2 or seq_len < 2 or not model_supports_prefix_kv_cache(module):
        consensus_can_share_prefix(False)
        return None

    prefix_len = min(batch_common_prefix_length(input_ids, attention_mask), seq_len - 1)
    local_ok = should_share_prefix(prefix_len, batch_size, min_prefix_tokens=min_prefix_tokens)
    if not consensus_can_share_prefix(local_ok):
        return None

    if before_forward is not None:
        before_forward()
    p_out = forward_with_cache(
        module,
        input_ids=input_ids[:1, :prefix_len],
        attention_mask=attention_mask[:1, :prefix_len],
        use_cache=True,
    )
    cache = extract_cache(p_out)
    if cache is None:
        return None

    expanded_cache = clone_and_repeat_cache(cache, batch_size)
    if before_forward is not None:
        before_forward()
    s_out = forward_with_cache(
        module,
        input_ids=input_ids[:, prefix_len:],
        attention_mask=attention_mask,
        cache=expanded_cache,
        use_cache=True,
    )
    return torch.cat([getattr(p_out, output_attr).expand(batch_size, -1, -1), getattr(s_out, output_attr)], dim=1)


def grouped_prefix_completion_logits(
    model: Any,
    prefix_ids: torch.Tensor,
    prefix_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    min_prefix_tokens: int = SHARED_PREFIX_MIN_TOKENS,
    supports_logits_to_keep: bool = False,
) -> torch.Tensor | None:
    """Compute ``[B, C, V]`` completion next-token logits with prefix deduplication, or return ``None`` to fall back."""
    return _run_grouped_prefix_suffix(
        model,
        prefix_ids,
        prefix_mask,
        completion_ids,
        completion_mask,
        "logits",
        min_prefix_tokens=min_prefix_tokens,
        supports_logits_to_keep=supports_logits_to_keep,
        before_forward=None,
    )


def grouped_prefix_hidden_states(
    backbone: Any,
    prefix_ids: torch.Tensor,
    prefix_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    min_prefix_tokens: int = SHARED_PREFIX_MIN_TOKENS,
    before_forward: Any | None = None,
) -> torch.Tensor | None:
    """Compute ``[B, C, H]`` completion last hidden states with prefix deduplication, or return ``None``."""
    return _run_grouped_prefix_suffix(
        backbone,
        prefix_ids,
        prefix_mask,
        completion_ids,
        completion_mask,
        "last_hidden_state",
        min_prefix_tokens=min_prefix_tokens,
        supports_logits_to_keep=False,
        before_forward=before_forward,
    )


def common_prefix_full_logits(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    min_prefix_tokens: int = SHARED_PREFIX_MIN_TOKENS,
) -> torch.Tensor | None:
    """Compute ``[B, T, V]`` teacher logits by caching an identical leading prefix once across rows."""
    return _run_common_prefix_suffix(
        model,
        input_ids,
        attention_mask,
        "logits",
        min_prefix_tokens=min_prefix_tokens,
        before_forward=None,
    )


def common_prefix_last_hidden_state(
    backbone: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    min_prefix_tokens: int = SHARED_PREFIX_MIN_TOKENS,
    before_forward: Any | None = None,
) -> torch.Tensor | None:
    """Compute ``[B, T, H]`` teacher hidden states by caching an identical leading prefix once across rows."""
    return _run_common_prefix_suffix(
        backbone,
        input_ids,
        attention_mask,
        "last_hidden_state",
        min_prefix_tokens=min_prefix_tokens,
        before_forward=before_forward,
    )


class Fp32Split2(torch.autograd.Function):
    """Splits a shared tensor into 2 identical views and accumulates their backward cotangents in fp32."""

    @staticmethod
    def forward(ctx, x: torch.Tensor):
        ctx.dtype = x.dtype
        return x.view_as(x), x.view_as(x)

    @staticmethod
    def backward(ctx, g1: torch.Tensor | None, g2: torch.Tensor | None):
        if g1 is None and g2 is None:
            return None
        if g1 is None:
            return g2
        if g2 is None:
            return g1
        acc_dtype = torch.promote_types(ctx.dtype, torch.float32)
        return (g1.to(acc_dtype) + g2.to(acc_dtype)).to(ctx.dtype)


class FanoutFp32Sum(torch.autograd.Function):
    """Zero-copy ``(1, ...) -> (G, ...)`` fan-out in forward with fp32 backward cotangent reduction."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, branches: int) -> torch.Tensor:
        ctx.dtype = x.dtype
        return x.expand(branches, *x.shape[1:])

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        acc_dtype = torch.promote_types(ctx.dtype, torch.float32)
        return grad.to(acc_dtype).sum(dim=0, keepdim=True).to(ctx.dtype), None


class MergeLSE(torch.autograd.Function):
    """Exact Milakov-Gimelshein log-sum-exp split merge combining branch and prefix attention outputs."""

    @staticmethod
    def forward(
        ctx,
        out_own: torch.Tensor,
        lse_own: torch.Tensor,
        out_anc: torch.Tensor,
        lse_anc: torch.Tensor,
    ):
        own_f = out_own.float() if out_own.dtype != torch.float64 else out_own
        anc_f = out_anc.float() if out_anc.dtype != torch.float64 else out_anc
        lo_f = lse_own.float() if lse_own.dtype != torch.float64 else lse_own
        la_f = lse_anc.float() if lse_anc.dtype != torch.float64 else lse_anc

        both_neg_inf = ~torch.isfinite(lo_f) & ~torch.isfinite(la_f)
        delta = torch.where(both_neg_inf, torch.zeros_like(lo_f), lo_f - la_f)
        w = torch.where(both_neg_inf, torch.full_like(lo_f, 0.5), torch.sigmoid(delta))
        acc_dtype = torch.promote_types(own_f.dtype, w.dtype)
        w4 = w.to(acc_dtype).transpose(1, 2).unsqueeze(-1)
        out = torch.lerp(anc_f.to(acc_dtype), own_f.to(acc_dtype), w4).to(out_own.dtype)
        lse = torch.where(both_neg_inf, lo_f, torch.logaddexp(lo_f, la_f))

        ctx.save_for_backward(w4, own_f - anc_f)
        ctx.out_dtype = out_own.dtype
        return out, lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_lse: torch.Tensor | None = None):
        w4, diff = ctx.saved_tensors
        g = grad_out.float() if grad_out.dtype != torch.float64 else grad_out
        d_out_own = (g * w4).to(ctx.out_dtype)
        d_out_anc = (g * (1.0 - w4)).to(ctx.out_dtype)

        w = w4.squeeze(-1).transpose(1, 2)
        d_lse_diff = (g * diff).sum(dim=-1).transpose(1, 2) * (w * (1.0 - w))
        if grad_lse is not None:
            gl = grad_lse.float() if grad_lse.dtype != torch.float64 else grad_lse
            d_lse_own = d_lse_diff + gl * w
            d_lse_anc = -d_lse_diff + gl * (1.0 - w)
        else:
            d_lse_own = d_lse_diff
            d_lse_anc = -d_lse_diff
        return d_out_own, d_lse_own, d_out_anc, d_lse_anc


def merge_prefix_branch_attention(
    out_own: torch.Tensor,
    lse_own: torch.Tensor,
    out_anc: torch.Tensor,
    lse_anc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Functional wrapper for :class:`MergeLSE`."""
    return MergeLSE.apply(out_own, lse_own, out_anc, lse_anc)


def gqa_causal_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sinks: torch.Tensor | None = None,
    window_size: int | None = None,
    causal: bool = True,
    k_pos_offset: int = 0,
    q_pos_offset: int = 0,
    return_lse: bool = False,
):
    """Exact PyTorch GQA causal/cross attention with optional attention sinks and sliding window."""
    batch, lq, h_q, d_h = q.shape
    lk, h_kv = k.shape[1], k.shape[2]
    if h_q % h_kv != 0:
        raise ValueError(f"num_heads={h_q} must be divisible by num_kv_heads={h_kv}.")
    hg = h_q // h_kv
    if k.shape[0] != batch:
        k = k.expand(batch, lk, h_kv, d_h)
        v = v.expand(batch, lk, h_kv, d_h)

    k_exp = k.repeat_interleave(hg, dim=2)
    v_exp = v.repeat_interleave(hg, dim=2)
    scale = d_h**-0.5
    acc_dtype = torch.promote_types(q.dtype, torch.float32)

    scores = torch.einsum("bqhd,bkhd->bhqk", q.to(acc_dtype), k_exp.to(acc_dtype)) * scale
    qi = q_pos_offset + torch.arange(lq, device=q.device)[:, None]
    kj = k_pos_offset + torch.arange(lk, device=q.device)[None, :]
    mask = torch.ones((lq, lk), dtype=torch.bool, device=q.device)
    if causal:
        mask = mask & (kj <= qi)
    if window_size is not None:
        mask = mask & (kj > qi - int(window_size))

    scores = scores.masked_fill(~mask[None, None, :, :], -float("inf"))
    has_key = mask.any(dim=-1)[None, None, :]

    if sinks is not None:
        s_col = sinks.view(1, h_q, 1, 1).expand(batch, h_q, lq, 1).to(scores.dtype)
        m = torch.maximum(scores.max(dim=-1, keepdim=True).values, s_col)
        e_k = torch.exp(scores - m)
        e_s = torch.exp(s_col - m)
        denom = e_k.sum(dim=-1, keepdim=True) + e_s
        probs = e_k / denom
        lse = m.squeeze(-1) + torch.log(denom.squeeze(-1))
    else:
        m = scores.max(dim=-1, keepdim=True).values
        m_safe = torch.where(has_key[..., None], m, torch.zeros_like(m))
        e_k = torch.where(mask[None, None, :, :], torch.exp(scores - m_safe), torch.zeros_like(scores))
        denom = e_k.sum(dim=-1, keepdim=True)
        probs = torch.where(
            has_key[..., None] & (denom > 0), e_k / torch.clamp(denom, min=_EPS), torch.zeros_like(e_k)
        )
        lse = torch.where(
            has_key,
            m_safe.squeeze(-1) + torch.log(torch.clamp(denom.squeeze(-1), min=_EPS)),
            -float("inf"),
        )

    out = torch.einsum("bhqk,bkhd->bqhd", probs, v_exp.to(acc_dtype)).to(q.dtype)
    return (out, lse) if return_lse else out


def shared_prefix_causal_attention(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_branches: torch.Tensor | None = None,
    k_branches: torch.Tensor | None = None,
    v_branches: torch.Tensor | None = None,
    q_nograd: torch.Tensor | None = None,
    k_nograd: torch.Tensor | None = None,
    v_nograd: torch.Tensor | None = None,
    *,
    sinks: torch.Tensor | None = None,
    window_size: int | None = None,
) -> dict[str, torch.Tensor | int | None]:
    """Multi-branch shared-prefix GQA forward/backward combining trainable and frozen rollout branches."""
    prefix_len = q_prefix.shape[1]
    has_grad = q_branches is not None and q_branches.shape[0] > 0
    has_nograd = q_nograd is not None and q_nograd.shape[0] > 0
    kv_tokens = prefix_len if window_size is None else min(prefix_len, max(0, int(window_size) - 1))

    if has_grad and kv_tokens > 0:
        k_pfx, k_br = Fp32Split2.apply(k_prefix)
        v_pfx, v_br = Fp32Split2.apply(v_prefix)
    else:
        k_pfx = k_br = k_prefix
        v_pfx = v_br = v_prefix

    with torch.set_grad_enabled(has_grad and torch.is_grad_enabled()):
        out_prefix = gqa_causal_attention_ref(
            q_prefix, k_pfx, v_pfx, sinks=sinks, window_size=window_size, causal=True, return_lse=False
        )

    out_grad = None
    if has_grad:
        if kv_tokens > 0:
            k_win = k_br[:, prefix_len - kv_tokens :, :, :]
            v_win = v_br[:, prefix_len - kv_tokens :, :, :]
            out_own_g, lse_own_g = gqa_causal_attention_ref(
                q_branches, k_branches, v_branches, sinks=sinks, window_size=window_size, causal=True, return_lse=True
            )
            out_anc_g, lse_anc_g = gqa_causal_attention_ref(
                q_branches,
                k_win,
                v_win,
                sinks=None,
                window_size=window_size,
                causal=False,
                k_pos_offset=prefix_len - kv_tokens,
                q_pos_offset=prefix_len,
                return_lse=True,
            )
            out_grad, _ = MergeLSE.apply(out_own_g, lse_own_g, out_anc_g, lse_anc_g)
        else:
            out_grad = gqa_causal_attention_ref(
                q_branches, k_branches, v_branches, sinks=sinks, window_size=window_size, causal=True, return_lse=False
            )

    out_nograd = None
    if has_nograd:
        with torch.no_grad():
            if kv_tokens > 0:
                k_win_ng = k_prefix[:, prefix_len - kv_tokens :, :, :].detach()
                v_win_ng = v_prefix[:, prefix_len - kv_tokens :, :, :].detach()
                out_own_ng, lse_own_ng = gqa_causal_attention_ref(
                    q_nograd, k_nograd, v_nograd, sinks=sinks, window_size=window_size, causal=True, return_lse=True
                )
                out_anc_ng, lse_anc_ng = gqa_causal_attention_ref(
                    q_nograd,
                    k_win_ng,
                    v_win_ng,
                    sinks=None,
                    window_size=window_size,
                    causal=False,
                    k_pos_offset=prefix_len - kv_tokens,
                    q_pos_offset=prefix_len,
                    return_lse=True,
                )
                out_nograd, _ = MergeLSE.apply(out_own_ng, lse_own_ng, out_anc_ng, lse_anc_ng)
            else:
                out_nograd = gqa_causal_attention_ref(
                    q_nograd, k_nograd, v_nograd, sinks=sinks, window_size=window_size, causal=True, return_lse=False
                )

    return {
        "out_p": out_prefix,
        "out_grad": out_grad,
        "out_nograd": out_nograd,
        "kv_cache_tokens": kv_tokens,
    }
