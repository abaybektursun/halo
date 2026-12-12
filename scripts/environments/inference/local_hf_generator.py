#!/usr/bin/env python
"""Local Transformers inference, Inkling-2-Mini message parsing, and Gate #4 General Check evaluator."""

from __future__ import annotations

import contextlib
import gc
import inspect
import json
import logging
import math
import random
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, CompileConfig, LogitsProcessor, LogitsProcessorList
from transformers.generation.logits_process import TemperatureLogitsWarper, TopPLogitsWarper

from scripts.environments.inference.fast_inkling2_decode import (
    FAST_DECODE_MODES,
    UnclosedFenceEOSMaskProcessor,
    build_compile_decode_config,
    enable_fast_inkling2_decode,
    enable_loop_cd_hidden,
    resolve_fence_and_eos_token_ids,
)

try:
    from halo.environments.tasks.kernelforge.environment import (
        CODER_GENERATION_PARAMS,
        KERNELFORGE_SYSTEM_PROMPT,
        PRESCRIBER_GENERATION_PARAMS,
    )
except Exception:  # pragma: no cover - standalone CPU venv fallback without full halo package
    KERNELFORGE_SYSTEM_PROMPT = ""
    PRESCRIBER_GENERATION_PARAMS = {"reasoning_effort": "high", "max_new_tokens": 1024}
    CODER_GENERATION_PARAMS = {"reasoning_effort": "medium", "max_new_tokens": 2048}

logger = logging.getLogger(__name__)

_DEFAULT_COMPILE_BUCKETS: tuple[int, ...] = (4, 8, 16, 24, 32, 40, 48, 56, 64)

_INKLING_THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", re.DOTALL)
_INKLING_THOUGHT_FALLBACK_RE = re.compile(r"<\|thought\|>(.*?)<\|/thought\|>", re.DOTALL)
_INKLING_TEXT_RE = re.compile(
    r"<\|content_text\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|<\|endoftext\|>|$)",
    re.DOTALL,
)
_INKLING_SPECIAL_RE = re.compile(r"<\|[^|>]+\|>")
_GSM8K_NUM_RE = re.compile(r"####\s*([-+]?\d[\d,]*\.?\d*)|\\boxed\{([^}]+)\}")


def parse_inkling_raw_completion(raw_text: str) -> tuple[str, str]:
    """Split an Inkling-2 raw completion into ``(reasoning_content, final_content)``."""
    if not raw_text:
        return "", ""
    thinks = _INKLING_THINK_RE.findall(raw_text)
    used_thought_tag = False
    if not thinks:
        thinks = _INKLING_THOUGHT_FALLBACK_RE.findall(raw_text)
        used_thought_tag = bool(thinks)
    reasoning = "\n".join(t.strip() for t in thinks if t.strip()).strip()
    texts = _INKLING_TEXT_RE.findall(raw_text)
    if texts:
        content = texts[-1].strip()
    elif "<|content_thinking|>" in raw_text:
        # Token cap ended before closing thinking block cleanly; salvage stripped tail.
        tail = raw_text.split("<|content_thinking|>", maxsplit=1)[-1]
        content = _INKLING_SPECIAL_RE.sub("", tail).strip()
    elif used_thought_tag:
        stripped = _INKLING_THOUGHT_FALLBACK_RE.sub("", raw_text)
        content = _INKLING_SPECIAL_RE.sub("", stripped).strip()
    else:
        content = _INKLING_SPECIAL_RE.sub("", raw_text).strip()
    content = _INKLING_SPECIAL_RE.sub("", content).strip()
    reasoning = _INKLING_SPECIAL_RE.sub("", reasoning).strip()
    return reasoning, content


def maybe_merge_peft_adapter(model: Any, *, merge_adapter: bool = True) -> Any:
    """Fold PEFT LoRA adapters into base weights via ``merge_and_unload()`` for read-only inference."""
    if not merge_adapter:
        return model
    merge_fn = getattr(model, "merge_and_unload", None)
    if callable(merge_fn):
        merged = merge_fn()
        logger.info("Merged PEFT adapter into base weights via merge_and_unload() for read-only inference.")
        return merged
    return model


def _resolve_m8_fast_checkpoint_dir(model_id: str | None, revision: str | None = None) -> Path | None:
    """Resolve a local dir or HF Hub cached snapshot directory containing ``m8_fast_merge_meta.json``."""
    if not model_id:
        return None
    local_dir = Path(model_id)
    if local_dir.is_dir():
        return local_dir if (local_dir / "m8_fast_merge_meta.json").is_file() else None
    raw = str(model_id).strip()
    if raw.startswith(("/", "./", "../", "~")) or "/" not in raw:
        return None
    try:
        from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415

        try:
            snap_dir = Path(snapshot_download(repo_id=raw, revision=revision, local_files_only=True))
            if (snap_dir / "m8_fast_merge_meta.json").is_file():
                return snap_dir
        except Exception:
            pass
        try:
            meta_local = Path(
                hf_hub_download(
                    repo_id=raw,
                    filename="m8_fast_merge_meta.json",
                    revision=revision,
                    local_files_only=True,
                )
            )
            if meta_local.is_file():
                return meta_local.parent
        except Exception:
            pass
        meta_remote = Path(
            hf_hub_download(
                repo_id=raw,
                filename="m8_fast_merge_meta.json",
                revision=revision,
            )
        )
        if meta_remote.is_file():
            return meta_remote.parent
    except Exception:
        return None
    return None


def load_local_hf_model_and_tokenizer(
    model_id: str,
    *,
    revision: str | None = None,
    adapter_path: str | None = None,
    expert_lora_path: str | Sequence[str] | None = None,
    expert_lora_merge_mode: str = "bf16_rtn",
    merge_adapter: bool = False,
    merge_mode: str = "rtn",
    sr_seed: int = 42,
    dtype_name: str = "bfloat16",
    device: str = "cuda",
    fast_decode: str = "triton_gather_mm",
    loop_cd_alpha: float = 0.0,
    theseus_draft_path: str | None = None,
    theseus_draft_k: int | None = None,
    mimimo_control_plane_path: str | None = None,
) -> tuple[Any, Any]:
    """Load base or PEFT-adapted HF CausalLM via Halo's verified loader with Inkling-2-Mini patches."""
    from peft import PeftConfig  # noqa: PLC0415

    from halo.checkpoint.tools.bf16_conversion import load_model  # noqa: PLC0415
    from halo.model_loading.dtype import DTYPE_BY_NAME  # noqa: PLC0415
    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415
    from halo.model_loading.model_preparation import (  # noqa: PLC0415
        apply_family_patches,
        resolve_and_patch_attn_implementation,
        resolve_build_config,
    )
    from halo.models.attention.backend_setup import ensure_cudnn_sdpa_off_on_affected_hopper  # noqa: PLC0415
    from halo.models.attention.gpt_oss_sinks import SinksPolicy  # noqa: PLC0415
    from halo.models.families.inkling2 import apply_inkling2_patches  # noqa: PLC0415
    from halo.models.introspection.config_access import model_type_matches  # noqa: PLC0415

    if fast_decode not in FAST_DECODE_MODES:
        raise ValueError(f"Unsupported fast_decode={fast_decode!r}; expected one of {FAST_DECODE_MODES}")
    torch_dtype = DTYPE_BY_NAME[dtype_name]
    ensure_cudnn_sdpa_off_on_affected_hopper()
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()

    cfg_source = model_id
    cfg_rev = None if (cfg_source and Path(cfg_source).is_dir()) else revision
    if adapter_path and not model_id:
        peft_cfg = PeftConfig.from_pretrained(adapter_path)
        cfg_source = peft_cfg.base_model_name_or_path
        cfg_rev = None if (cfg_source and Path(cfg_source).is_dir()) else (peft_cfg.revision or revision)

    build_attn: str | None = None
    if use_cuda and cfg_source:
        build_cfg = resolve_build_config(cfg_source, revision=cfg_rev, trust_remote_code=False)
        build_attn = resolve_and_patch_attn_implementation(build_cfg, None, torch_dtype, sinks_policy=SinksPolicy.LIVE)

    load_extra = {"attn_implementation": build_attn} if build_attn else {}
    if adapter_path:
        model = load_model(
            adapter_path,
            "causal_lm",
            is_peft=True,
            trust_remote_code=False,
            dtype=torch_dtype,
            device_map=device,
            **load_extra,
        )
        if merge_adapter:
            if merge_mode in ("m8_fast", "m8_fast_rtn", "sr"):
                from scripts.environments.preparation.merge_m8_fast import merge_peft_model_m8_fast  # noqa: PLC0415

                model, merge_stats = merge_peft_model_m8_fast(
                    model,
                    mode=merge_mode,
                    sr_seed=sr_seed,
                )
                logger.info(
                    "Applied %s direct PEFT merge_and_unload (sr_seed=%d): %s",
                    merge_mode,
                    sr_seed,
                    merge_stats,
                )
            else:
                model = maybe_merge_peft_adapter(model, merge_adapter=True)
        tok_source = cfg_source or adapter_path
    else:
        model = load_model(
            model_id,
            "causal_lm",
            is_peft=False,
            revision=cfg_rev,
            trust_remote_code=False,
            dtype=torch_dtype,
            device_map=device,
            **load_extra,
        )
        m8_ckpt_dir = _resolve_m8_fast_checkpoint_dir(model_id, revision=cfg_rev)
        from halo.environments.tasks.kernelforge.option_a_loader import (  # noqa: PLC0415
            restore_option_a_fp32_down_proj,
        )

        if m8_ckpt_dir is not None:
            expected_dp: int | None = None
            meta_file = m8_ckpt_dir / "m8_fast_merge_meta.json"
            if meta_file.is_file():
                try:
                    meta_obj = json.loads(meta_file.read_text(encoding="utf-8"))
                    if isinstance(meta_obj, dict) and int(meta_obj.get("down_proj_fp32_count", 0)) > 0:
                        expected_dp = int(meta_obj["down_proj_fp32_count"])
                except Exception:
                    expected_dp = None
            restore_res = restore_option_a_fp32_down_proj(model, m8_ckpt_dir, expected_count=expected_dp)
            logger.info(
                "Preserved %d Option-A float32 *_message_gate.down_proj tensors from %s (resolved=%s, skipped_non_fp32=%d)",
                restore_res["restored"],
                model_id,
                m8_ckpt_dir,
                restore_res["skipped_non_fp32"],
            )
        elif model_id:
            try:
                restore_res = restore_option_a_fp32_down_proj(model, model_id, revision=cfg_rev)
                if restore_res["restored"] > 0:
                    logger.info(
                        "Preserved %d Option-A float32 *_message_gate.down_proj tensors from %s",
                        restore_res["restored"],
                        model_id,
                    )
            except FileNotFoundError:
                pass
        tok_source = model_id

    if expert_lora_path:
        from halo.environments.tasks.kernelforge.sparse_expert_lora import (  # noqa: PLC0415
            fold_sparse_expert_lora_into_model,
        )

        expert_fold_stats = fold_sparse_expert_lora_into_model(
            model,
            expert_lora_path,
            merge_mode=expert_lora_merge_mode,
            sr_seed=sr_seed,
            verify_untouched_sha256=True,
        )
        logger.info(
            "Folded sparse MoE Expert LoRA (%s) into model (merge_mode=%s): %s",
            expert_lora_path,
            expert_lora_merge_mode,
            expert_fold_stats,
        )

    base_cfg = getattr(getattr(model, "base_model", model), "config", getattr(model, "config", None))
    if base_cfg is not None:
        if build_attn is None:
            apply_family_patches(base_cfg, getattr(base_cfg, "_attn_implementation", None))
        if model_type_matches(base_cfg, "inkling2", "inkling2_loop"):
            apply_inkling2_patches()
            enable_fast_inkling2_decode(model, mode=fast_decode)
            if loop_cd_alpha != 0.0:
                enable_loop_cd_hidden(model, alpha=loop_cd_alpha)
    finalize_loaded_model(model)
    model.eval()

    if theseus_draft_path:
        from halo.environments.tasks.kernelforge.theseus_spec_decode import (  # noqa: PLC0415
            load_theseus_draft_adapter,
        )

        theseus_adapter = load_theseus_draft_adapter(model, theseus_draft_path, dtype=torch_dtype)
        model._theseus_draft_adapter = theseus_adapter
        if theseus_draft_k is not None:
            model._theseus_draft_k = int(theseus_draft_k)
        logger.info(
            "Attached Theseus 2.0 lossless draft adapter from %s (variant=%s, k=%s)",
            theseus_draft_path,
            theseus_adapter.variant,
            theseus_draft_k,
        )

    if mimimo_control_plane_path:
        from halo.environments.tasks.kernelforge.mimimo_control_plane import (  # noqa: PLC0415
            load_mimimo_control_plane,
        )

        mimimo_ctrl = load_mimimo_control_plane(model, mimimo_control_plane_path, attach_to_model=True)
        logger.info(
            "Attached Wave 5.2-MiMiMo pass-untied control plane from %s (telemetry=%s)",
            mimimo_control_plane_path,
            mimimo_ctrl.get_control_telemetry(),
        )

    tok_rev = None if (adapter_path or Path(tok_source).is_dir()) else cfg_rev
    tokenizer = AutoTokenizer.from_pretrained(tok_source, revision=tok_rev)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>" if "<|endoftext|>" in tokenizer.get_vocab() else tokenizer.eos_token
    return model, tokenizer


class ThinkCapTransitionProcessor(LogitsProcessor):
    """Single-pass think-cap logits processor preserving StaticCache and torch.compile.

    Tracks per-row generated token count since ``prompt_len``. If a row has not yet
    emitted ``content_text_id`` (nor EOS) when ``gen_len == think_cap``, forces the
    exact transition token sequence (e.g., ``<|end_message|><|message_model|><|content_text|>``)
    over the next ``len(transition_ids)`` decode steps, then restores unconstrained
    decoding for the remainder of the same ``model.generate()`` call.
    """

    def __init__(
        self,
        *,
        prompt_len: int,
        think_cap: int,
        content_text_id: int,
        transition_ids: Sequence[int],
        end_msg_id: int | None = None,
        eos_token_id: int | Sequence[int] | None = None,
        banned_token_ids: Sequence[int] | None = None,
        force_python_code_fence: bool = False,
        code_fence_ids: Sequence[int] | None = None,
        tokenizer: Any = None,
    ) -> None:
        if not transition_ids:
            raise ValueError("transition_ids must be non-empty")
        self.prompt_len = int(prompt_len)
        self.think_cap = max(0, int(think_cap))
        self.content_text_id = int(content_text_id)
        base_trans: tuple[int, ...] = tuple(int(t) for t in transition_ids)
        self.force_python_code_fence: bool = bool(force_python_code_fence)
        fence_ids: tuple[int, ...] = ()
        if self.force_python_code_fence:
            if code_fence_ids is not None:
                fence_ids = tuple(int(t) for t in code_fence_ids)
            elif tokenizer is not None:
                fence_ids = tuple(int(t) for t in tokenizer.encode("```python\n", add_special_tokens=False))
            else:
                raise ValueError("force_python_code_fence=True requires code_fence_ids or tokenizer")
            if not fence_ids:
                raise ValueError("force_python_code_fence=True resolved empty code_fence_ids")
            if len(base_trans) < len(fence_ids) or base_trans[-len(fence_ids) :] != fence_ids:
                base_trans = base_trans + fence_ids
        self.code_fence_ids: tuple[int, ...] = fence_ids
        self.transition_ids: tuple[int, ...] = base_trans
        self._n_trans = len(self.transition_ids)
        self.end_msg_id = int(end_msg_id) if end_msg_id is not None else None
        if eos_token_id is None:
            self._eos_ids: tuple[int, ...] = ()
        elif isinstance(eos_token_id, int):
            self._eos_ids = (int(eos_token_id),)
        else:
            self._eos_ids = tuple(int(x) for x in eos_token_id if x is not None)
        trans_set = set(self.transition_ids)
        self.banned_token_ids: tuple[int, ...] = tuple(
            sorted({int(t) for t in (banned_token_ids or ()) if int(t) >= 0 and int(t) not in trans_set})
        )

        self.steps_called: int = 0
        self._forced_mask: torch.Tensor | None = None
        self._cursor: torch.Tensor | None = None
        self._trans_tensor_cache: dict[torch.device, torch.Tensor] = {}
        self._banned_tensor_cache: dict[torch.device, torch.Tensor] = {}

    def _get_trans_tensor(self, device: torch.device) -> torch.Tensor:
        t = self._trans_tensor_cache.get(device)
        if t is None:
            t = torch.tensor(self.transition_ids, dtype=torch.long, device=device)
            self._trans_tensor_cache[device] = t
        return t

    def _mask_banned(self, scores: torch.Tensor) -> torch.Tensor:
        if not self.banned_token_ids:
            return scores
        idx = self._banned_tensor_cache.get(scores.device)
        if idx is None:
            idx = torch.tensor(self.banned_token_ids, dtype=torch.long, device=scores.device)
            self._banned_tensor_cache[scores.device] = idx
        vocab_size = int(scores.shape[-1])
        if self.banned_token_ids[-1] >= vocab_size:
            idx = idx[idx < vocab_size]
            if idx.numel() == 0:
                return scores
        return scores.index_fill(1, idx, -math.inf)

    @property
    def forced_mask(self) -> torch.Tensor | None:
        return self._forced_mask

    def forced_count(self, valid_rows: int | None = None) -> int:
        if self._forced_mask is None:
            return 0
        mask = self._forced_mask if valid_rows is None else self._forced_mask[:valid_rows]
        return int(mask.sum().item())

    def forced_rows(self, valid_rows: int | None = None) -> list[bool]:
        if self._forced_mask is None:
            return [False] * valid_rows if valid_rows is not None else []
        mask = self._forced_mask if valid_rows is None else self._forced_mask[:valid_rows]
        return [bool(v) for v in mask.tolist()]

    def select_rows(self, keep_indices: torch.Tensor) -> None:
        """Compact internal per-row state after mid-decode finished-row pruning."""
        if self._cursor is not None:
            self._cursor = self._cursor.index_select(0, keep_indices.to(self._cursor.device))
        if self._forced_mask is not None:
            self._forced_mask = self._forced_mask.index_select(0, keep_indices.to(self._forced_mask.device))

    def __call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor:
        self.steps_called += 1
        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len < self.think_cap or gen_len >= self.think_cap + self._n_trans:
            return self._mask_banned(scores)

        device = scores.device
        batch_size = input_ids.shape[0]

        if gen_len == self.think_cap:
            generated = input_ids[:, self.prompt_len :]
            if generated.shape[1] > 0:
                has_ct = (generated == self.content_text_id).any(dim=1)
                has_eos = torch.zeros(batch_size, dtype=torch.bool, device=generated.device)
                for eid in self._eos_ids:
                    has_eos = has_eos | (generated == eid).any(dim=1)
            else:
                has_ct = torch.zeros(batch_size, dtype=torch.bool, device=device)
                has_eos = torch.zeros(batch_size, dtype=torch.bool, device=device)
            needs_force = (~has_ct) & (~has_eos)
            needs_force = needs_force.to(device=device)
            self._forced_mask = needs_force

            # If a row just ended with <|end_message|> right at think_cap, skip duplicating it.
            if (
                self.end_msg_id is not None
                and self._n_trans >= 2
                and self.transition_ids[0] == self.end_msg_id
                and generated.shape[1] > 0
            ):
                already_ended = (generated[:, -1] == self.end_msg_id).to(device=device)
                start_offset = torch.where(
                    already_ended,
                    torch.ones(batch_size, dtype=torch.long, device=device),
                    torch.zeros(batch_size, dtype=torch.long, device=device),
                )
            else:
                start_offset = torch.zeros(batch_size, dtype=torch.long, device=device)

            done_val = torch.full((batch_size,), self._n_trans, dtype=torch.long, device=device)
            self._cursor = torch.where(needs_force, start_offset, done_val)

        if self._cursor is None:
            return self._mask_banned(scores)

        active = self._cursor < self._n_trans
        trans_t = self._get_trans_tensor(device)
        clamped_idx = self._cursor.clamp(max=self._n_trans - 1)
        target_ids = trans_t[clamped_idx]
        forced_scores = torch.full_like(scores, -math.inf)
        forced_scores.scatter_(1, target_ids.unsqueeze(1), 0.0)
        masked_scores = self._mask_banned(scores)
        scores_out = torch.where(active.unsqueeze(1), forced_scores, masked_scores)
        self._cursor = torch.where(active, self._cursor + 1, self._cursor)
        return scores_out


class ToolCallSuppressionProcessor(LogitsProcessor):
    """Lightweight logits processor masking banned tool-invocation token IDs to ``-inf`` every decode step."""

    def __init__(self, banned_token_ids: Sequence[int]) -> None:
        self.banned_token_ids: tuple[int, ...] = tuple(sorted({int(t) for t in banned_token_ids if int(t) >= 0}))
        self._idx_cache: dict[torch.device, torch.Tensor] = {}

    def _get_idx_tensor(self, device: torch.device) -> torch.Tensor:
        t = self._idx_cache.get(device)
        if t is None:
            t = torch.tensor(self.banned_token_ids, dtype=torch.long, device=device)
            self._idx_cache[device] = t
        return t

    def __call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor:
        if not self.banned_token_ids:
            return scores
        idx = self._get_idx_tensor(scores.device)
        vocab_size = int(scores.shape[-1])
        if self.banned_token_ids[-1] >= vocab_size:
            idx = idx[idx < vocab_size]
            if idx.numel() == 0:
                return scores
        return scores.index_fill(1, idx, -math.inf)


class _GenerationTimingProcessor(LogitsProcessor):
    """Records exact prefill completion timestamp on decode step 0 with zero overhead on steps 1..T."""

    def __init__(self, *, sync_cuda: bool = False) -> None:
        self.sync_cuda = bool(sync_cuda)
        self.t_first_token: float | None = None
        self.steps_called: int = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor:
        self.steps_called += 1
        if self.t_first_token is None:
            if self.sync_cuda and torch.cuda.is_available():
                torch.cuda.synchronize()
            self.t_first_token = time.perf_counter()
        return scores


def plan_generation_chunks(
    items: Sequence[Any],
    batch_size: int,
    *,
    tail_absorb_ratio: float = 1.25,
    balance_chunks: bool = True,
) -> list[list[Any]]:
    """Partition ``items`` into decode chunks while eliminating wasteful tiny tail chunks.

    When ``tail_absorb_ratio > 1.0`` reduces the number of chunks (e.g. 49 items with
    ``batch_size=40`` -> 1 chunk of 49 instead of 40+9, or 89 -> [45, 44] instead of 40+40+9),
    all items are distributed evenly across the smaller chunk count.
    """
    n = len(items)
    if n == 0:
        return []
    bs = max(1, int(batch_size))
    ratio = max(1.0, float(tail_absorb_ratio))
    max_bs = max(bs, int(bs * ratio))
    k_std = (n + bs - 1) // bs
    k_abs = (n + max_bs - 1) // max_bs
    k = k_abs if k_abs < k_std else k_std
    if k == 1:
        return [list(items)]
    if balance_chunks or k < k_std:
        q, rem = divmod(n, k)
        chunks: list[list[Any]] = []
        pos = 0
        for i in range(k):
            sz = q + (1 if i < rem else 0)
            chunks.append(list(items[pos : pos + sz]))
            pos += sz
        return chunks
    return [list(items[i : i + bs]) for i in range(0, n, bs)]


def select_compile_bucket(
    real_bs: int,
    *,
    buckets: Sequence[int],
    max_bs: int,
) -> int:
    """Pick the smallest fixed batch-size bucket ``>= real_bs`` (bounded by ``max_bs``) for torch.compile."""
    if real_bs <= 0 or not buckets:
        return real_bs
    cap = max(real_bs, int(max_bs))
    candidates = sorted({int(b) for b in buckets if real_bs <= int(b) <= cap})
    return candidates[0] if candidates else real_bs


def select_compile_prompt_bucket(
    prompt_len: int,
    *,
    buckets: Sequence[int],
    max_prompt_len: int | None = None,
) -> int:
    """Pick the smallest fixed prompt-width bucket ``>= prompt_len`` (bounded by ``max_prompt_len`` if set)."""
    if prompt_len <= 0 or not buckets:
        return prompt_len
    cap = int(max_prompt_len) if max_prompt_len is not None else None
    candidates = sorted({int(b) for b in buckets if int(b) >= prompt_len and (cap is None or int(b) <= cap)})
    return candidates[0] if candidates else prompt_len


def _model_supports_prefill_chunk_size(model: Any) -> bool:
    if hasattr(model, "_prefill"):
        return True
    base = getattr(model, "base_model", None)
    return base is not None and hasattr(base, "_prefill")


def _unwrap_base_causal_lm(model: Any) -> Any:
    target = model
    if hasattr(target, "get_base_model") and callable(target.get_base_model):
        with contextlib.suppress(Exception):
            target = target.get_base_model()
    elif hasattr(target, "peft_config") and hasattr(target, "base_model"):
        base = target.base_model
        target = getattr(base, "model", base)
    return target


@contextlib.contextmanager
def _eager_prefill_only(model: Any) -> Any:
    """Run ``model._prefill`` eagerly (``disable_compile=True``) while keeping compiled ``q_len=1`` decode."""
    targets: list[Any] = []
    for candidate in (model, _unwrap_base_causal_lm(model)):
        if candidate is not None and hasattr(candidate, "_prefill") and all(candidate is not t for t in targets):
            targets.append(candidate)

    saved: list[tuple[Any, bool, Any]] = []
    try:
        for target in targets:
            inst_dict = getattr(target, "__dict__", {})
            had_inst_attr = "_prefill" in inst_dict
            prev_attr = inst_dict.get("_prefill")
            orig_prefill = target._prefill

            def _make_wrapper(orig_fn: Any) -> Any:
                def _wrapped_prefill(*args: Any, **kwargs: Any) -> Any:
                    gen_cfg = kwargs.get("generation_config")
                    if gen_cfg is None and len(args) >= 2:
                        gen_cfg = args[1]
                    if gen_cfg is None:
                        return orig_fn(*args, **kwargs)
                    had_attr = hasattr(gen_cfg, "disable_compile")
                    orig_disable = getattr(gen_cfg, "disable_compile", False)
                    gen_cfg.disable_compile = True
                    try:
                        return orig_fn(*args, **kwargs)
                    finally:
                        if had_attr:
                            gen_cfg.disable_compile = orig_disable
                        elif hasattr(gen_cfg, "disable_compile"):
                            delattr(gen_cfg, "disable_compile")

                return _wrapped_prefill

            target._prefill = _make_wrapper(orig_prefill)
            saved.append((target, had_inst_attr, prev_attr))
        yield
    finally:
        for target, had_inst_attr, prev_attr in reversed(saved):
            if had_inst_attr:
                target._prefill = prev_attr
            else:
                with contextlib.suppress(AttributeError):
                    delattr(target, "_prefill")


def _cache_kwarg_name(model: Any) -> str | None:
    target = _unwrap_base_causal_lm(model)
    try:
        params = inspect.signature(target.forward).parameters
    except (TypeError, ValueError):
        return None
    if "cache" in params:
        return "cache"
    if "past_key_values" in params:
        return "past_key_values"
    return None


def _model_supports_logits_to_keep(model: Any) -> bool:
    for candidate in (model, _unwrap_base_causal_lm(model)):
        try:
            if "logits_to_keep" in inspect.signature(candidate.forward).parameters:
                return True
        except (TypeError, ValueError, AttributeError):
            continue
    return False


def _model_supports_compacting_decode(model: Any) -> bool:
    return (
        callable(getattr(model, "prepare_inputs_for_generation", None))
        and _cache_kwarg_name(model) is not None
        and type(model).forward is not torch.nn.Module.forward
    )


def _extract_cache_from_outputs(outputs: Any) -> Any | None:
    cache = getattr(outputs, "cache", None)
    if cache is not None:
        return cache
    return getattr(outputs, "past_key_values", None)


def _select_state_container_rows(container: Any, idx: torch.Tensor) -> Any:
    if isinstance(container, dict):
        return {
            key: (val.index_select(0, idx.to(val.device)) if torch.is_tensor(val) and val.numel() > 0 else val)
            for key, val in container.items()
        }
    if torch.is_tensor(container) and container.numel() > 0:
        return container.index_select(0, idx.to(container.device))
    return container


def _concat_state_containers(containers: Sequence[Any]) -> Any:
    first = containers[0]
    if isinstance(first, dict):
        out: dict[Any, Any] = {}
        for key, val in first.items():
            if torch.is_tensor(val) and val.numel() > 0:
                out[key] = torch.cat([c[key] for c in containers], dim=0)
            else:
                out[key] = val
        return out
    if torch.is_tensor(first) and first.numel() > 0:
        return torch.cat(list(containers), dim=0)
    return first


def _compact_dynamic_cache(cache: Any, keep_indices: torch.Tensor) -> Any:
    """In-place batch-row compaction across DynamicCache KV tensors and Inkling-2 conv/recurrent states."""
    idx = keep_indices.to(dtype=torch.long)
    layers = getattr(cache, "layers", None)
    if layers is not None:
        for layer in layers:
            for attr in ("keys", "values"):
                tensor = getattr(layer, attr, None)
                if torch.is_tensor(tensor) and tensor.numel() > 0:
                    setattr(layer, attr, tensor.index_select(0, idx.to(tensor.device)))
            for state_attr in ("conv_states", "recurrent_states"):
                state = getattr(layer, state_attr, None)
                if state is not None:
                    setattr(layer, state_attr, _select_state_container_rows(state, idx))
        return cache
    if isinstance(cache, tuple):
        return tuple(
            tuple(
                tensor.index_select(0, idx.to(tensor.device)) if torch.is_tensor(tensor) else tensor
                for tensor in entry
            )
            for entry in cache
        )
    if hasattr(cache, "batch_select_indices"):
        cache.batch_select_indices(idx)
        return cache
    raise TypeError(f"Unsupported cache type {type(cache).__name__} for finished-row compaction.")


def _concat_dynamic_caches(caches: Sequence[Any]) -> Any:
    """Concatenate batch-chunked prefill DynamicCaches along batch dim 0 (preserving Inkling-2 conv states)."""
    if len(caches) == 1:
        return caches[0]
    first = caches[0]
    layers = getattr(first, "layers", None)
    if layers is not None:
        for l_idx, layer in enumerate(layers):
            peer_layers = [c.layers[l_idx] for c in caches]
            for attr in ("keys", "values"):
                tensor = getattr(layer, attr, None)
                if torch.is_tensor(tensor) and tensor.numel() > 0:
                    setattr(layer, attr, torch.cat([getattr(pl, attr) for pl in peer_layers], dim=0))
                    for pl in peer_layers[1:]:
                        setattr(pl, attr, None)
            for state_attr in ("conv_states", "recurrent_states"):
                state = getattr(layer, state_attr, None)
                if state is not None:
                    setattr(
                        layer, state_attr, _concat_state_containers([getattr(pl, state_attr) for pl in peer_layers])
                    )
                    for pl in peer_layers[1:]:
                        setattr(pl, state_attr, None)
        return first
    if isinstance(first, tuple):
        return tuple(
            tuple(
                torch.cat([c[l_idx][t_idx] for c in caches], dim=0) if torch.is_tensor(entry) else entry
                for t_idx, entry in enumerate(layer_tuple)
            )
            for l_idx, layer_tuple in enumerate(first)
        )
    raise TypeError(f"Unsupported cache type {type(first).__name__} for batch-chunked prefill concatenation.")


def _should_compact_rows(
    cur_bs: int,
    num_active: int,
    *,
    min_drop_fraction: float = 0.25,
    fast_kernel_bs: int = 8,
) -> bool:
    """Compact when >=25% rows finished, when crossing into the T<=8 Triton fast path, or on tiny tails (<=4)."""
    if num_active <= 0 or num_active >= cur_bs:
        return False
    if cur_bs > fast_kernel_bs >= num_active:
        return True
    if cur_bs <= 4:
        return True
    return (cur_bs - num_active) / cur_bs >= min_drop_fraction


def sample_jittered_think_cap(base_cap: int, max_tok: int, rng: random.Random) -> int:
    """Sample BRPO think-cap jitter from ``[int(cap*0.8), cap, int(cap*1.25)]`` capped within ``max_tok - 128``."""
    cap = max(1, int(base_cap))
    upper = max(1, int(max_tok) - 128) if int(max_tok) > 128 else max(1, min(cap, int(max_tok)))
    candidates = [
        min(upper, max(1, int(cap * 0.8))),
        min(upper, cap),
        min(upper, max(1, int(cap * 1.25))),
    ]
    return int(rng.choice(candidates))


@contextlib.contextmanager
def merged_lora_for_rollout(model: Any) -> Any:
    """Merge LoRA adapters for fast compiled StaticCache rollout decode, then restore bit-exact base weights on exit.

    Snapshotting only LoRA-targeted base weights prevents bf16 ``W + BA - BA`` rounding drift across RL rounds while
    avoiding LoRA branch overhead during compiled decode.
    """
    merge_fn = getattr(model, "merge_adapter", None)
    unmerge_fn = getattr(model, "unmerge_adapter", None)
    if not (callable(merge_fn) and callable(unmerge_fn)):
        yield model
        return

    snapshots: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    has_unmerged = False
    for module in model.modules():
        if not (hasattr(module, "get_base_layer") and callable(module.get_base_layer) and hasattr(module, "merge")):
            continue
        if not bool(getattr(module, "merged", False)):
            has_unmerged = True
        base = module.get_base_layer()
        weight = getattr(base, "weight", None)
        if isinstance(weight, torch.nn.Parameter):
            snapshots.append((weight, weight.detach().to(device="cpu", copy=True)))
        bias = getattr(base, "bias", None)
        if isinstance(bias, torch.nn.Parameter) and getattr(module, "lora_bias", None):
            snapshots.append((bias, bias.detach().to(device="cpu", copy=True)))

    if not has_unmerged:
        snapshots.clear()
        yield model
        return

    with torch.no_grad():
        merge_fn()
    try:
        yield model
    finally:
        with torch.no_grad():
            try:
                unmerge_fn()
            finally:
                for param, snap in snapshots:
                    param.data.copy_(snap.to(device=param.device, dtype=param.dtype))
                snapshots.clear()


class LocalInklingGenerator:
    """Batched HF ``model.generate`` callable compatible with ``eval_kernelforge`` and ``PrescriberCoderCollector``."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        system_prompt: str = KERNELFORGE_SYSTEM_PROMPT,
        batch_size: int = 8,
        temperature: float = 0.6,
        top_p: float = 0.95,
        seed: int = 42,
        max_tokens_override: int | None = None,
        prescriber_max_tokens: int | None = None,
        coder_max_tokens: int | None = None,
        prescriber_effort: str | None = None,
        coder_effort: str | None = None,
        compile_decode_mode: str | None = None,
        max_cache_len: int = 7168,
        training_think_cap: bool = False,
        think_cap_jitter: bool = False,
        prescriber_think_cap: int = 320,
        prescriber_code_cap: int = 512,
        coder_think_cap: int = 448,
        coder_code_cap: int = 1024,
        tail_absorb_ratio: float = 1.25,
        balance_chunks: bool = True,
        compile_bucket_sizes: Sequence[int] | None = None,
        compile_prompt_bucket_sizes: Sequence[int] | None = None,
        prefill_chunk_size: int | None = None,
        prefill_token_budget: int = 16384,
        prefill_batch_size: int | None = None,
        compact_finished: bool = True,
        stop_check_interval: int = 8,
        suppress_tool_calls: bool = False,
        force_python_code_fence: bool = False,
        mask_eos_in_unclosed_fence: bool = False,
        theseus_draft_path: str | None = None,
        theseus_draft_k: int | None = None,
        mimimo_control_plane_path: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.batch_size = max(1, int(batch_size))
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.seed = int(seed)
        self.max_tokens_override = max_tokens_override
        self.prescriber_max_tokens = prescriber_max_tokens
        self.coder_max_tokens = coder_max_tokens
        self.prescriber_effort = prescriber_effort
        self.coder_effort = coder_effort
        self.compile_decode_mode = compile_decode_mode
        self.max_cache_len = int(max_cache_len)
        self.training_think_cap = bool(training_think_cap)
        self.think_cap_jitter = bool(think_cap_jitter)
        self.prescriber_think_cap = max(1, int(prescriber_think_cap))
        self.prescriber_code_cap = max(1, int(prescriber_code_cap))
        self.coder_think_cap = max(1, int(coder_think_cap))
        self.coder_code_cap = max(1, int(coder_code_cap))
        self.tail_absorb_ratio = max(1.0, float(tail_absorb_ratio))
        self.balance_chunks = bool(balance_chunks)
        self.compile_bucket_sizes: tuple[int, ...] | None = (
            tuple(int(b) for b in compile_bucket_sizes) if compile_bucket_sizes is not None else None
        )
        self.compile_prompt_bucket_sizes: tuple[int, ...] | None = (
            tuple(int(b) for b in compile_prompt_bucket_sizes) if compile_prompt_bucket_sizes is not None else None
        )
        self.prefill_chunk_size = int(prefill_chunk_size) if prefill_chunk_size is not None else None
        self.prefill_token_budget = max(0, int(prefill_token_budget))
        self.prefill_batch_size = max(1, int(prefill_batch_size)) if prefill_batch_size is not None else None
        self.compact_finished = bool(compact_finished)
        self.stop_check_interval = max(1, int(stop_check_interval))
        self.suppress_tool_calls = bool(suppress_tool_calls)
        self.force_python_code_fence = bool(force_python_code_fence)
        self.mask_eos_in_unclosed_fence = bool(mask_eos_in_unclosed_fence)
        self.theseus_draft_path: str | None = str(theseus_draft_path) if theseus_draft_path else None
        raw_theseus_k = theseus_draft_k if theseus_draft_k is not None else getattr(model, "_theseus_draft_k", None)
        self.theseus_draft_k: int | None = int(raw_theseus_k) if raw_theseus_k is not None else None
        self._theseus_adapter: Any = getattr(model, "_theseus_draft_adapter", None)
        if self.theseus_draft_path and self._theseus_adapter is None:
            from halo.environments.tasks.kernelforge.theseus_spec_decode import (  # noqa: PLC0415
                load_theseus_draft_adapter,
            )

            try:
                adapter_dtype = next(self.model.parameters()).dtype
            except StopIteration:
                adapter_dtype = torch.bfloat16
            self._theseus_adapter = load_theseus_draft_adapter(
                self.model, self.theseus_draft_path, dtype=adapter_dtype
            )
            self.model._theseus_draft_adapter = self._theseus_adapter
        self._theseus_stats: dict[str, int] = {"rounds": 0, "proposed": 0, "accepted": 0, "tested": 0}
        if self._theseus_adapter is not None and (self.batch_size > 1 or self.compile_decode_mode is not None):
            logger.warning(
                "Theseus 2.0 speculative decoding (--theseus-draft-path) executes eager bs=1 (DynamicCache) "
                "sequentially per prompt and does NOT use batched StaticCache or torch.compile "
                "(got batch_size=%d, compile_decode_mode=%r). Use --batch_size 1 without --compile_decode "
                "for interactive single-prompt latency, or omit --theseus-draft-path for batched throughput.",
                self.batch_size,
                self.compile_decode_mode,
            )
        self.mimimo_control_plane_path: str | None = (
            str(mimimo_control_plane_path) if mimimo_control_plane_path else None
        )
        self._mimimo_control_plane: Any = getattr(model, "_mimimo_control_plane", None)
        if self.mimimo_control_plane_path and self._mimimo_control_plane is None:
            from halo.environments.tasks.kernelforge.mimimo_control_plane import (  # noqa: PLC0415
                load_mimimo_control_plane,
            )

            self._mimimo_control_plane = load_mimimo_control_plane(
                self.model,
                self.mimimo_control_plane_path,
                attach_to_model=True,
            )
        self.raw_history: dict[tuple[str, str], tuple[str, str, str, dict[str, Any]]] = {}
        self.last_batch_raw_records: list[tuple[str, str, str, dict[str, Any]]] = []
        self._role_stats: dict[str, dict[str, Any]] = {}
        self._ct_id, self._end_msg_id, self._msg_model_id = self._resolve_special_ids()
        self._tool_invoke_ids: tuple[int, ...] = self._resolve_tool_invoke_ids()
        self._code_fence_ids: tuple[int, ...] = self._resolve_python_code_fence_ids()
        (
            self._fence_parity_ids,
            self._single_backtick_ids,
            self._double_backtick_ids,
            self._fence_eos_mask_ids,
            self._fence_ct_id,
        ) = resolve_fence_and_eos_token_ids(self.tokenizer)
        self.reset_stats()

    def _resolve_special_ids(self) -> tuple[int | None, int | None, int | None]:
        def _single_id(tok_str: str) -> int | None:
            try:
                ids = self.tokenizer.encode(tok_str, add_special_tokens=False)
                if len(ids) == 1:
                    return int(ids[0])
            except Exception:
                pass
            return None

        return (
            _single_id("<|content_text|>"),
            _single_id("<|end_message|>"),
            _single_id("<|message_model|>"),
        )

    def _resolve_tool_invoke_ids(self) -> tuple[int, ...]:
        """Resolve tool-invocation special token IDs in the tokenizer for decode-time suppression."""
        if self.tokenizer is None:
            return ()
        candidates: set[str] = {
            "<|content_invoke_tool_json|>",
            "<|content_invoke_tool|>",
            "<|tool_call|>",
        }
        for attr in ("all_special_tokens", "additional_special_tokens"):
            toks = getattr(self.tokenizer, attr, None)
            if isinstance(toks, (list, tuple, set)):
                for tok in toks:
                    if isinstance(tok, str) and "invoke_tool" in tok:
                        candidates.add(tok)

        added_enc = getattr(self.tokenizer, "added_tokens_encoder", None)
        if isinstance(added_enc, dict):
            for tok in added_enc:
                if isinstance(tok, str) and "invoke_tool" in tok:
                    candidates.add(tok)

        vocab: dict[str, int] | None = None
        get_vocab = getattr(self.tokenizer, "get_vocab", None)
        if callable(get_vocab):
            with contextlib.suppress(Exception):
                raw_vocab = get_vocab()
                if isinstance(raw_vocab, dict):
                    vocab = raw_vocab
                    for tok in vocab:
                        if isinstance(tok, str) and "invoke_tool" in tok:
                            candidates.add(tok)

        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        resolved: set[int] = set()
        for tok_str in candidates:
            tid: int | None = None
            if isinstance(added_enc, dict) and tok_str in added_enc:
                with contextlib.suppress(Exception):
                    tid = int(added_enc[tok_str])
            if tid is None and vocab is not None and tok_str in vocab:
                with contextlib.suppress(Exception):
                    tid = int(vocab[tok_str])
            if tid is None and vocab is None:
                conv = getattr(self.tokenizer, "convert_tokens_to_ids", None)
                if callable(conv):
                    with contextlib.suppress(Exception):
                        raw_id = conv(tok_str)
                        if isinstance(raw_id, int) and raw_id >= 0 and raw_id != unk_id:
                            tid = int(raw_id)
                if tid is None:
                    encode_fn = getattr(self.tokenizer, "encode", None)
                    if callable(encode_fn):
                        with contextlib.suppress(Exception):
                            ids = encode_fn(tok_str, add_special_tokens=False)
                            if isinstance(ids, (list, tuple)) and len(ids) == 1:
                                cand_id = int(ids[0])
                                if cand_id >= 0 and cand_id != unk_id:
                                    tid = cand_id
            if tid is not None and tid >= 0:
                resolved.add(tid)
        return tuple(sorted(resolved))

    def _resolve_python_code_fence_ids(self) -> tuple[int, ...]:
        """Resolve token IDs for `````python\\n`` to optionally append after ``<|content_text|>``."""
        if self.tokenizer is None:
            return ()
        encode_fn = getattr(self.tokenizer, "encode", None)
        if not callable(encode_fn):
            return ()
        try:
            ids = encode_fn("```python\n", add_special_tokens=False)
            if isinstance(ids, (list, tuple)) and ids:
                return tuple(int(t) for t in ids)
        except Exception:
            pass
        return ()

    def _build_transition_ids(self, *, force_python_code_fence: bool = False) -> list[int]:
        base: list[int] = []
        if self._ct_id is not None and self._msg_model_id is not None:
            if self._end_msg_id is not None:
                base = [self._end_msg_id, self._msg_model_id, self._ct_id]
            else:
                base = [self._msg_model_id, self._ct_id]
        elif self._ct_id is not None:
            try:
                enc = self.tokenizer.encode(
                    "<|end_message|><|message_model|><|content_text|>", add_special_tokens=False
                )
                if enc and int(enc[-1]) == self._ct_id:
                    base = [int(t) for t in enc]
            except Exception:
                pass
            if not base:
                base = [self._end_msg_id, self._ct_id] if self._end_msg_id is not None else [self._ct_id]
        if base and force_python_code_fence and self._code_fence_ids:
            fence_list = list(self._code_fence_ids)
            if len(base) < len(fence_list) or base[-len(fence_list) :] != fence_list:
                base = base + fence_list
        return base

    def _resolve_compile_buckets(self, max_bs: int) -> tuple[int, ...]:
        if self.compile_bucket_sizes is not None:
            return self.compile_bucket_sizes
        return tuple(sorted({*_DEFAULT_COMPILE_BUCKETS, self.batch_size, max_bs}))

    def _build_compile_config(self) -> CompileConfig | None:
        return build_compile_decode_config(self.compile_decode_mode, fullgraph=False)

    def _resolve_prefill_chunk_size(self, eff_bs: int, prompt_len: int, *, static_compile: bool = False) -> int | None:
        if prompt_len <= 1 or not _model_supports_prefill_chunk_size(self.model):
            return None
        if self.prefill_chunk_size is not None:
            chunk = min(self.prefill_chunk_size, 256) if static_compile else self.prefill_chunk_size
            return chunk if 0 < chunk < prompt_len else None
        budget = (
            min(self.prefill_token_budget, 8192)
            if (static_compile and self.prefill_token_budget > 0)
            else self.prefill_token_budget
        )
        if budget > 0 and eff_bs * prompt_len > budget:
            raw_c = max(128, (budget // max(1, eff_bs) // 64) * 64)
            if static_compile:
                raw_c = min(raw_c, 256)
            return raw_c if raw_c < prompt_len else None
        return None

    def _resolve_prefill_batch_size(self, real_bs: int, prompt_len: int) -> int:
        """Choose prefill micro-batch size (<=16 prompts & <=prefill_token_budget tokens) for FlexAttention prefill."""
        if real_bs <= 1:
            return real_bs
        if self.prefill_batch_size is not None:
            return max(1, min(real_bs, self.prefill_batch_size))
        if self.prefill_token_budget > 0 and real_bs * prompt_len > self.prefill_token_budget:
            by_budget = max(1, self.prefill_token_budget // max(1, prompt_len))
            return max(1, min(real_bs, 16, by_budget))
        return real_bs

    def _generate_with_row_compaction(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int,
        do_sample: bool,
        eos_id: int | Sequence[int],
        pad_id: int | None,
        timer_proc: _GenerationTimingProcessor,
        think_proc: ThinkCapTransitionProcessor | None,
        eff_prefill_bs: int,
        trim_fn: Any,
        forced_rows_out: list[bool] | None = None,
        stop_check_interval: int | None = None,
        tool_proc: ToolCallSuppressionProcessor | None = None,
        fence_proc: UnclosedFenceEOSMaskProcessor | None = None,
    ) -> tuple[list[tuple[list[int], bool]], int, int]:
        """Eager DynamicCache decode with batch-chunked prefill, periodic host sync, and finished-row KV compaction."""
        real_bs = int(input_ids.size(0))
        if max_new_tokens <= 0:
            if forced_rows_out is not None:
                forced_rows_out[:] = [False] * real_bs
            return [([], False)] * real_bs, 0, 0

        device = input_ids.device
        check_interval = max(1, int(self.stop_check_interval if stop_check_interval is None else stop_check_interval))
        eos_ids: tuple[int, ...] = (
            (int(eos_id),) if isinstance(eos_id, int) else tuple(int(x) for x in eos_id if x is not None)
        )
        eff_pad = int(pad_id) if pad_id is not None else (eos_ids[0] if eos_ids else 0)
        pad_scalar = torch.tensor(eff_pad, dtype=input_ids.dtype, device=device)
        eos_tensor = torch.tensor(eos_ids, dtype=input_ids.dtype, device=device) if eos_ids else None
        cache_kw = _cache_kwarg_name(self.model)
        assert cache_kw is not None
        use_ltk = _model_supports_logits_to_keep(self.model)

        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids = position_ids.masked_fill(attention_mask == 0, 0)

        # Batch-chunked prefill keeps q_len == kv_len (100% FlexAttention on CUDA) while capping peak activation VRAM.
        if eff_prefill_bs < real_bs:
            sub_logits: list[torch.Tensor] = []
            sub_caches: list[Any] = []
            for s0 in range(0, real_bs, eff_prefill_bs):
                s1 = min(real_bs, s0 + eff_prefill_bs)
                pf_kw: dict[str, Any] = {
                    "input_ids": input_ids[s0:s1],
                    "attention_mask": attention_mask[s0:s1],
                    "position_ids": position_ids[s0:s1],
                    "use_cache": True,
                }
                if use_ltk:
                    pf_kw["logits_to_keep"] = 1
                pf_out = self.model(**pf_kw)
                sub_logits.append(pf_out.logits[:, -1, :].to(dtype=torch.float32, device=device, copy=True))
                sub_caches.append(_extract_cache_from_outputs(pf_out))
                del pf_out
            next_logits = torch.cat(sub_logits, dim=0)
            cache = _concat_dynamic_caches(sub_caches)
            del sub_caches, sub_logits
        else:
            pf_kw = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "use_cache": True,
            }
            if use_ltk:
                pf_kw["logits_to_keep"] = 1
            pf_out = self.model(**pf_kw)
            next_logits = pf_out.logits[:, -1, :].to(dtype=torch.float32, device=device, copy=True)
            cache = _extract_cache_from_outputs(pf_out)
            del pf_out

        warpers_list: list[LogitsProcessor] = []
        if do_sample:
            warpers_list.append(TemperatureLogitsWarper(self.temperature))
            if self.top_p < 1.0:
                warpers_list.append(TopPLogitsWarper(self.top_p))
        warpers = LogitsProcessorList(warpers_list)

        active_orig = list(range(real_bs))
        active_orig_t = torch.arange(real_bs, dtype=torch.long, device=device)
        active_ids = input_ids
        active_mask = attention_mask
        active_last_pos = position_ids[:, -1:]
        active_finished = torch.zeros(real_bs, dtype=torch.bool, device=device)

        gen_buf = torch.full((real_bs, max_new_tokens), eff_pad, dtype=input_ids.dtype, device=device)
        gen_valid = torch.zeros((real_bs, max_new_tokens), dtype=torch.bool, device=device)
        forced_gpu = torch.zeros(real_bs, dtype=torch.bool, device=device)
        compactions = 0
        steps_run = 0

        for step in range(max_new_tokens):
            steps_run = step + 1
            scores = timer_proc(active_ids, next_logits)
            if think_proc is not None:
                scores = think_proc(active_ids, scores)
                if step == think_proc.think_cap and think_proc.forced_mask is not None:
                    forced_gpu[active_orig_t] |= (~active_finished) & think_proc.forced_mask.to(
                        device=device, dtype=torch.bool
                    )
            elif tool_proc is not None:
                scores = tool_proc(active_ids, scores)
            if fence_proc is not None:
                scores = fence_proc(active_ids, scores)

            if do_sample:
                warped = warpers(active_ids, scores)
                probs = F.softmax(warped, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                next_tok = scores.argmax(dim=-1)

            # Branchless device-side masking and token buffering avoid per-step CUDA->CPU host syncs.
            next_tok = torch.where(active_finished, pad_scalar, next_tok)
            gen_buf[active_orig_t, step] = next_tok
            gen_valid[active_orig_t, step] = ~active_finished

            if eos_tensor is not None:
                hit_eos_now = (next_tok.unsqueeze(-1) == eos_tensor).any(dim=-1)
                active_finished = active_finished | hit_eos_now

            if step + 1 >= max_new_tokens:
                break

            should_sync = ((step + 1) % check_interval == 0) or (
                think_proc is not None and step == think_proc.think_cap
            )
            num_active: int | None = None
            if should_sync:
                num_active = int((~active_finished).sum().item())
                if num_active == 0:
                    break

            active_ids = torch.cat([active_ids, next_tok.unsqueeze(1)], dim=1)
            active_mask = torch.cat([active_mask, active_mask.new_ones((len(active_orig), 1))], dim=1)
            active_last_pos = active_last_pos + 1

            if num_active is not None and _should_compact_rows(len(active_orig), num_active):
                keep_local = torch.nonzero(~active_finished, as_tuple=False).squeeze(-1)
                keep_list = keep_local.tolist()
                active_orig = [active_orig[i] for i in keep_list]
                active_orig_t = active_orig_t.index_select(0, keep_local)
                active_ids = active_ids.index_select(0, keep_local)
                active_mask = active_mask.index_select(0, keep_local)
                active_last_pos = active_last_pos.index_select(0, keep_local)
                next_tok = next_tok.index_select(0, keep_local)
                active_finished = torch.zeros(len(active_orig), dtype=torch.bool, device=device)
                cache = _compact_dynamic_cache(cache, keep_local)
                if think_proc is not None:
                    think_proc.select_rows(keep_local)
                if fence_proc is not None:
                    fence_proc.select_rows(keep_local)
                compactions += 1

            step_kw: dict[str, Any] = {
                "input_ids": next_tok.unsqueeze(1),
                "attention_mask": active_mask,
                "position_ids": active_last_pos,
                cache_kw: cache,
                "use_cache": True,
            }
            if use_ltk:
                step_kw["logits_to_keep"] = 1
            step_out = self.model(**step_kw)
            next_logits = step_out.logits[:, -1, :].to(dtype=torch.float32, device=device, copy=True)
            cache = _extract_cache_from_outputs(step_out)

        buf_cpu = gen_buf[:, :steps_run].detach().cpu().tolist()
        valid_cpu = gen_valid[:, :steps_run].detach().cpu().tolist()
        forced_by_orig = [bool(v) for v in forced_gpu.detach().cpu().tolist()]
        generated_by_orig = [
            [int(tok) for tok, is_v in zip(buf_cpu[i], valid_cpu[i], strict=True) if is_v] for i in range(real_bs)
        ]

        per_row = [trim_fn(generated_by_orig[i]) for i in range(real_bs)]
        if forced_rows_out is not None:
            forced_rows_out[:] = forced_by_orig
        return per_row, sum(1 for v in forced_by_orig if v), compactions

    def set_seed(self, seed: int) -> None:
        self.seed = int(seed)

    def release_decode_caches(self) -> int:
        """Explicitly tear down any StaticCache / decode caches attached to the model before SDPG backward (v2.1 #18)."""
        released = 0
        seen_ids: set[int] = set()
        roots: list[Any] = [self, self.model]
        if hasattr(self.model, "base_model"):
            roots.append(self.model.base_model)
            if hasattr(self.model.base_model, "model"):
                roots.append(self.model.base_model.model)
        if hasattr(self.model, "get_base_model") and callable(self.model.get_base_model):
            with contextlib.suppress(Exception):
                roots.append(self.model.get_base_model())
        cache_attrs = ("_cache", "_static_cache", "static_cache", "past_key_values")
        for obj in roots:
            if obj is None or id(obj) in seen_ids:
                continue
            seen_ids.add(id(obj))
            for attr in cache_attrs:
                val = getattr(obj, attr, None)
                if val is not None:
                    with contextlib.suppress(Exception):
                        if hasattr(val, "reset") and callable(val.reset):
                            val.reset()
                    with contextlib.suppress(Exception):
                        delattr(obj, attr)
                    if getattr(obj, attr, None) is not None:
                        with contextlib.suppress(Exception):
                            setattr(obj, attr, None)
                    released += 1
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return released

    def reset_stats(self) -> None:
        self._role_stats = {
            role: {
                "calls": 0,
                "content_text_hits": 0,
                "eos_stops": 0,
                "gen_tokens": 0,
                "forced_think_caps": 0,
                "wall_s": 0.0,
                "prefill_s": 0.0,
                "num_chunks": 0,
                "peak_vram_gb": 0.0,
            }
            for role in ("prescriber", "coder")
        }
        self._theseus_stats = {"rounds": 0, "proposed": 0, "accepted": 0, "tested": 0}

    def get_generation_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        tot_calls = 0
        tot_toks = 0
        tot_ct = 0
        tot_eos = 0
        tot_forced = 0
        tot_wall = 0.0
        tot_prefill = 0.0
        tot_chunks = 0
        max_vram_gb = 0.0
        for role, s in self._role_stats.items():
            n = int(s["calls"])
            gen_toks = int(s["gen_tokens"])
            wall_s = float(s["wall_s"])
            prefill_s = float(s["prefill_s"])
            decode_s = max(1e-9, wall_s - prefill_s) if wall_s > 0.0 else 0.0
            decode_tok_s = (gen_toks / decode_s) if decode_s > 0.0 else 0.0
            peak_vram = float(s["peak_vram_gb"])

            tot_calls += n
            tot_toks += gen_toks
            tot_ct += int(s["content_text_hits"])
            tot_eos += int(s["eos_stops"])
            tot_forced += int(s["forced_think_caps"])
            tot_wall += wall_s
            tot_prefill += prefill_s
            tot_chunks += int(s["num_chunks"])
            max_vram_gb = max(max_vram_gb, peak_vram)

            out[role] = {
                "calls": n,
                "total_gen_tokens": gen_toks,
                "mean_gen_tokens": round(gen_toks / max(1, n), 2),
                "content_text_rate": round(int(s["content_text_hits"]) / max(1, n), 4),
                "eos_stop_rate": round(int(s["eos_stops"]) / max(1, n), 4),
                "forced_think_cap_rate": round(int(s["forced_think_caps"]) / max(1, n), 4),
                "wall_s": round(wall_s, 4),
                "prefill_s": round(prefill_s, 4),
                "decode_tok_s": round(decode_tok_s, 2),
                "num_chunks": int(s["num_chunks"]),
                "peak_vram_gb": round(peak_vram, 3),
            }
        tot_decode_s = max(1e-9, tot_wall - tot_prefill) if tot_wall > 0.0 else 0.0
        tot_decode_tok_s = (tot_toks / tot_decode_s) if tot_decode_s > 0.0 else 0.0
        out["overall"] = {
            "calls": tot_calls,
            "total_gen_tokens": tot_toks,
            "mean_gen_tokens": round(tot_toks / max(1, tot_calls), 2),
            "content_text_rate": round(tot_ct / max(1, tot_calls), 4),
            "eos_stop_rate": round(tot_eos / max(1, tot_calls), 4),
            "forced_think_cap_rate": round(tot_forced / max(1, tot_calls), 4),
            "wall_s": round(tot_wall, 4),
            "prefill_s": round(tot_prefill, 4),
            "decode_tok_s": round(tot_decode_tok_s, 2),
            "num_chunks": tot_chunks,
            "peak_vram_gb": round(max_vram_gb, 3),
        }
        if self._theseus_adapter is not None:
            ts = self._theseus_stats
            out["theseus_speculative"] = {
                "variant": getattr(self._theseus_adapter, "variant", "unknown"),
                "draft_k": self.theseus_draft_k,
                "rounds": int(ts["rounds"]),
                "total_draft_proposed": int(ts["proposed"]),
                "total_draft_accepted": int(ts["accepted"]),
                "total_draft_tested": int(ts["tested"]),
                "realized_alpha": round(ts["accepted"] / max(1, ts["tested"]), 5),
                "mean_accepted_per_round": round(ts["accepted"] / max(1, ts["rounds"]), 4),
            }
        return out

    def _role_params(self, prompt: str) -> tuple[str, str, int]:
        if "[ROLE: PRESCRIBER]" in prompt:
            effort = self.prescriber_effort or str(PRESCRIBER_GENERATION_PARAMS["reasoning_effort"])
            max_tok = int(
                self.prescriber_max_tokens
                or self.max_tokens_override
                or PRESCRIBER_GENERATION_PARAMS["max_new_tokens"]
            )
            return "prescriber", effort, max_tok
        effort = self.coder_effort or str(CODER_GENERATION_PARAMS["reasoning_effort"])
        max_tok = int(self.coder_max_tokens or self.max_tokens_override or CODER_GENERATION_PARAMS["max_new_tokens"])
        return "coder", effort, max_tok

    def _render_prompt(self, user_prompt: str, effort: str) -> str:
        msgs = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": user_prompt})
        if getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=effort
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return f"{self.system_prompt}\n\n{user_prompt}\n"

    def _run_two_phase_fallback(
        self,
        *,
        seq_1: torch.Tensor | None,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        real_bs: int,
        gen_kwargs: dict[str, Any],
        t_cap: int,
        c_cap: int,
        max_tok: int,
        eos_id: int | None,
        pad_id: int | None,
        do_sample: bool,
        device: torch.device,
        gen_step: int,
        trim_fn: Any,
        forced_rows_out: list[bool] | None = None,
    ) -> tuple[list[tuple[list[int], bool]], int, int]:
        """Fallback 2-phase think-cap for stub models that ignore logits_processor or lack single special IDs."""
        if seq_1 is None:
            phase1_kwargs = dict(gen_kwargs)
            phase1_kwargs["max_new_tokens"] = min(max_tok, t_cap)
            phase1_kwargs.pop("compile_config", None)
            phase1_kwargs.pop("cache_implementation", None)
            phase1_kwargs.pop("max_cache_len", None)
            phase1_kwargs.pop("logits_processor", None)
            seq_1 = self.model.generate(**phase1_kwargs)
        prompt_w1 = input_ids.size(1)

        chunk_forced = 0
        forced_by_row: list[bool] = [False] * real_bs
        p2_rows: list[int] = []
        p2_prefixes: list[list[int]] = []
        p1_gen_by_row: list[list[int]] = []
        p1_done_by_row: list[bool] = []
        for b_i in range(real_bs):
            g1, hit_eos_1 = trim_fn(seq_1[b_i, prompt_w1:].tolist())
            if hit_eos_1:
                p1_gen_by_row.append(g1)
                p1_done_by_row.append(True)
                continue
            has_ct_1 = (self._ct_id is not None and self._ct_id in g1) or (
                self._ct_id is None and "<|content_text|>" in self.tokenizer.decode(g1, skip_special_tokens=False)
            )
            if not has_ct_1:
                chunk_forced += 1
                forced_by_row[b_i] = True
                if self._ct_id is not None and self._msg_model_id is not None:
                    if self._end_msg_id is not None and (not g1 or g1[-1] != self._end_msg_id):
                        g1 = [*g1, self._end_msg_id, self._msg_model_id, self._ct_id]
                    else:
                        g1 = [*g1, self._msg_model_id, self._ct_id]
                else:
                    g1 = [
                        *g1,
                        *self.tokenizer.encode(
                            "<|end_message|><|message_model|><|content_text|>", add_special_tokens=False
                        ),
                    ]
            p_ids = input_ids[b_i][attention_mask[b_i].bool()].tolist()
            p2_rows.append(b_i)
            p2_prefixes.append([*p_ids, *g1])
            p1_gen_by_row.append(g1)
            p1_done_by_row.append(False)

        p2_tails: dict[int, tuple[list[int], bool]] = {}
        if p2_rows:
            max_w2 = max(len(seq) for seq in p2_prefixes)
            eff_pad = pad_id if pad_id is not None else 0
            inp2 = torch.full((len(p2_prefixes), max_w2), eff_pad, dtype=torch.long, device=device)
            attn2 = torch.zeros((len(p2_prefixes), max_w2), dtype=torch.long, device=device)
            for k_i, seq in enumerate(p2_prefixes):
                inp2[k_i, max_w2 - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                attn2[k_i, max_w2 - len(seq) :] = 1
            torch.manual_seed(self.seed + gen_step)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed + gen_step)
            gen_step += 1
            phase2_kwargs: dict[str, Any] = {
                "input_ids": inp2,
                "attention_mask": attn2,
                "max_new_tokens": c_cap,
                "do_sample": do_sample,
                "use_cache": True,
                "eos_token_id": eos_id,
                "pad_token_id": pad_id,
            }
            if do_sample:
                phase2_kwargs["temperature"] = self.temperature
                phase2_kwargs["top_p"] = self.top_p
            seq_2 = self.model.generate(**phase2_kwargs)
            for k_i, b_i in enumerate(p2_rows):
                g2, hit_eos_2 = trim_fn(seq_2[k_i, max_w2:].tolist())
                p2_tails[b_i] = ([*p1_gen_by_row[b_i], *g2], hit_eos_2)

        per_row_gen_ids: list[tuple[list[int], bool]] = []
        for b_i in range(real_bs):
            if p1_done_by_row[b_i]:
                per_row_gen_ids.append((p1_gen_by_row[b_i], True))
            else:
                per_row_gen_ids.append(p2_tails[b_i])
        if forced_rows_out is not None:
            forced_rows_out[:] = forced_by_row
        return per_row_gen_ids, chunk_forced, gen_step

    def __call__(self, prompts: list[str]) -> list[str]:
        if not prompts:
            self.last_batch_raw_records = []
            return []
        orig_side = self.tokenizer.padding_side
        orig_use_cache = getattr(getattr(self.model, "config", None), "use_cache", True)
        self.tokenizer.padding_side = "left"
        if hasattr(self.model, "config"):
            self.model.config.use_cache = True
        was_training = bool(getattr(self.model, "training", False))
        self.model.eval()
        device = next(self.model.parameters()).device
        is_cuda = device.type == "cuda" and torch.cuda.is_available()

        # Group by (role, effort, max_tokens) while preserving exact output index order.
        buckets: dict[tuple[str, str, int], list[tuple[int, str, str]]] = {}
        for idx, p in enumerate(prompts):
            role, effort, max_tok = self._role_params(p)
            buckets.setdefault((role, effort, max_tok), []).append((idx, p, self._render_prompt(p, effort)))

        outputs_out = [""] * len(prompts)
        batch_raw_records: list[tuple[str, str, str, dict[str, Any]]] = [
            ("", "", "", {"forced_think_cap": False, "prompt": p}) for p in prompts
        ]
        self.last_batch_raw_records = batch_raw_records
        do_sample = self.temperature > 0.0
        gen_step = 0
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        compile_cfg = self._build_compile_config()
        max_bs = max(self.batch_size, int(self.batch_size * self.tail_absorb_ratio))
        compile_buckets = self._resolve_compile_buckets(max_bs) if compile_cfg is not None else ()
        transition_ids = self._build_transition_ids() if self.training_think_cap else []

        def _trim_gen(toks: list[int]) -> tuple[list[int], bool]:
            if eos_id is not None and eos_id in toks:
                pos = toks.index(eos_id)
                return toks[: pos + 1], True
            if pad_id is not None and pad_id != eos_id:
                while toks and toks[-1] == pad_id:
                    toks.pop()
            return toks, False

        try:
            with torch.inference_mode():
                for (role, _effort, max_tok), items in buckets.items():
                    # Length-sort chunks to avoid unnecessary left-padding waste across heterogeneous prompts.
                    sorted_items = sorted(items, key=lambda x: len(x[2]))
                    chunks = plan_generation_chunks(
                        sorted_items,
                        self.batch_size,
                        tail_absorb_ratio=self.tail_absorb_ratio,
                        balance_chunks=self.balance_chunks,
                    )
                    n_chunks = len(chunks)
                    n_std = max(1, (len(sorted_items) + self.batch_size - 1) // self.batch_size)
                    if n_chunks < n_std:
                        logger.info(
                            "LocalInklingGenerator [%s] absorbed tiny tail: %d prompts -> %d balanced chunk(s) %s (saved %d decode pass(es), bs=%d)",
                            role,
                            len(sorted_items),
                            n_chunks,
                            [len(c) for c in chunks],
                            n_std - n_chunks,
                            self.batch_size,
                        )
                    elif n_chunks > 1 and min(len(c) for c in chunks) < max(2, self.batch_size // 2):
                        logger.warning(
                            "LocalInklingGenerator [%s] small tail chunk detected: chunk_sizes=%s for batch_size=%d (consider raising batch_size or tail_absorb_ratio)",
                            role,
                            [len(c) for c in chunks],
                            self.batch_size,
                        )

                    tok_max_len = max(12288, self.max_cache_len)
                    use_code_fence = bool(
                        self.force_python_code_fence and role != "prescriber" and self._code_fence_ids
                    )
                    role_transition_ids = (
                        self._build_transition_ids(force_python_code_fence=use_code_fence)
                        if self.training_think_cap
                        else []
                    )

                    for c_i, chunk in enumerate(chunks, start=1):
                        real_bs = len(chunk)
                        rendered_list = [c[2] for c in chunk]
                        enc = self.tokenizer(
                            rendered_list,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=tok_max_len,
                        )
                        input_ids = enc["input_ids"].to(device)
                        attention_mask = enc["attention_mask"].to(device)
                        raw_prompt_w = input_ids.size(1)
                        prompt_w = raw_prompt_w

                        use_single_pass_think_cap = bool(
                            self.training_think_cap and self._ct_id is not None and role_transition_ids
                        )
                        base_t_cap = self.prescriber_think_cap if role == "prescriber" else self.coder_think_cap
                        if self.training_think_cap and self.think_cap_jitter:
                            jitter_rng = random.Random(self.seed + gen_step * 9973 + c_i)
                            t_cap = sample_jittered_think_cap(base_t_cap, max_tok, jitter_rng)
                        else:
                            t_cap = base_t_cap
                        c_cap = self.prescriber_code_cap if role == "prescriber" else self.coder_code_cap
                        eff_max_new = (
                            min(max_tok, t_cap + len(role_transition_ids) + c_cap)
                            if use_single_pass_think_cap
                            else max_tok
                        )

                        # Check StaticCache capacity BEFORE applying prompt-width or batch-size compile-bucket padding
                        # so oversized prompts falling back to eager decode never pay dummy padded rows.
                        use_theseus_spec = self._theseus_adapter is not None
                        can_use_static_compile = bool(
                            not use_theseus_spec
                            and compile_cfg is not None
                            and raw_prompt_w + eff_max_new <= self.max_cache_len
                        )

                        # When torch.compile is enabled with fixed prompt-width buckets, left-pad prompts up to the
                        # smallest bucket >= prompt_w (within max_cache_len - eff_max_new) so every chunk compiles ONCE.
                        if can_use_static_compile and self.compile_prompt_bucket_sizes:
                            padded_prompt_w = select_compile_prompt_bucket(
                                raw_prompt_w,
                                buckets=self.compile_prompt_bucket_sizes,
                                max_prompt_len=self.max_cache_len - eff_max_new,
                            )
                            if padded_prompt_w > raw_prompt_w:
                                pad_cols = padded_prompt_w - raw_prompt_w
                                eff_pad = (
                                    int(pad_id)
                                    if pad_id is not None
                                    else (int(eos_id) if isinstance(eos_id, int) else 0)
                                )
                                pad_ids = torch.full(
                                    (input_ids.size(0), pad_cols), eff_pad, dtype=input_ids.dtype, device=device
                                )
                                pad_mask = torch.zeros(
                                    (attention_mask.size(0), pad_cols), dtype=attention_mask.dtype, device=device
                                )
                                input_ids = torch.cat([pad_ids, input_ids], dim=1)
                                attention_mask = torch.cat([pad_mask, attention_mask], dim=1)
                                prompt_w = padded_prompt_w

                        can_use_static_compile = bool(
                            compile_cfg is not None and prompt_w + eff_max_new <= self.max_cache_len
                        )

                        # When torch.compile is enabled and StaticCache fits, pad batch rows up to a fixed compile bucket.
                        padded_bs = real_bs
                        if can_use_static_compile and compile_buckets:
                            padded_bs = select_compile_bucket(real_bs, buckets=compile_buckets, max_bs=max_bs)
                            if padded_bs > real_bs:
                                extra = padded_bs - real_bs
                                input_ids = torch.cat([input_ids, input_ids[:1].expand(extra, -1).clone()], dim=0)
                                attention_mask = torch.cat(
                                    [attention_mask, attention_mask[:1].expand(extra, -1).clone()], dim=0
                                )

                        torch.manual_seed(self.seed + gen_step)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(self.seed + gen_step)
                        gen_step += 1

                        gen_kwargs: dict[str, Any] = {
                            "input_ids": input_ids,
                            "attention_mask": attention_mask,
                            "max_new_tokens": eff_max_new,
                            "do_sample": do_sample,
                            "use_cache": True,
                            "eos_token_id": eos_id,
                            "pad_token_id": pad_id,
                        }
                        if can_use_static_compile:
                            gen_kwargs["cache_implementation"] = "static"
                            gen_kwargs["max_cache_len"] = self.max_cache_len
                            gen_kwargs["compile_config"] = compile_cfg
                        if do_sample:
                            gen_kwargs["temperature"] = self.temperature
                            gen_kwargs["top_p"] = self.top_p

                        eff_prefill_chunk = self._resolve_prefill_chunk_size(
                            padded_bs, prompt_w, static_compile=can_use_static_compile
                        )
                        if eff_prefill_chunk is not None:
                            gen_kwargs["prefill_chunk_size"] = eff_prefill_chunk

                        banned_tool_ids = self._tool_invoke_ids if self.suppress_tool_calls else ()
                        timer_proc = _GenerationTimingProcessor(sync_cuda=is_cuda)
                        think_proc: ThinkCapTransitionProcessor | None = None
                        tool_proc: ToolCallSuppressionProcessor | None = None
                        processors: list[LogitsProcessor] = [timer_proc]
                        fence_proc: UnclosedFenceEOSMaskProcessor | None = None
                        if self.mask_eos_in_unclosed_fence and role != "prescriber":
                            eos_candidates = list(self._fence_eos_mask_ids)
                            if isinstance(eos_id, int) and eos_id >= 0 and eos_id not in eos_candidates:
                                eos_candidates.append(eos_id)
                            elif isinstance(eos_id, (list, tuple, set)):
                                for eid in eos_id:
                                    if eid is not None and int(eid) >= 0 and int(eid) not in eos_candidates:
                                        eos_candidates.append(int(eid))
                            if self._end_msg_id is not None and self._end_msg_id not in eos_candidates:
                                eos_candidates.append(self._end_msg_id)
                            if (
                                self._fence_parity_ids or self._single_backtick_ids or self._double_backtick_ids
                            ) and eos_candidates:
                                fence_proc = UnclosedFenceEOSMaskProcessor(
                                    prompt_len=prompt_w,
                                    fence_token_ids=self._fence_parity_ids,
                                    single_backtick_ids=self._single_backtick_ids,
                                    double_backtick_ids=self._double_backtick_ids,
                                    eos_token_ids=eos_candidates,
                                    content_text_id=self._ct_id if self._ct_id is not None else self._fence_ct_id,
                                    max_new_tokens=eff_max_new,
                                )
                                processors.append(fence_proc)
                        if use_single_pass_think_cap:
                            assert self._ct_id is not None
                            think_proc = ThinkCapTransitionProcessor(
                                prompt_len=prompt_w,
                                think_cap=min(t_cap, eff_max_new),
                                content_text_id=self._ct_id,
                                transition_ids=transition_ids,
                                end_msg_id=self._end_msg_id,
                                eos_token_id=eos_id,
                                banned_token_ids=banned_tool_ids,
                                force_python_code_fence=use_code_fence,
                                code_fence_ids=self._code_fence_ids if use_code_fence else None,
                            )
                            processors.append(think_proc)
                        elif banned_tool_ids:
                            tool_proc = ToolCallSuppressionProcessor(banned_tool_ids)
                            processors.append(tool_proc)
                        gen_kwargs["logits_processor"] = LogitsProcessorList(processors)

                        if is_cuda:
                            torch.cuda.synchronize()
                        t_gen = time.perf_counter()
                        chunk_forced = 0
                        chunk_forced_rows: list[bool] = [False] * real_bs
                        chunk_compactions = 0
                        eff_prefill_bs = real_bs
                        per_row_gen_ids: list[tuple[list[int], bool]] = []

                        use_compacting_decode = bool(
                            not use_theseus_spec
                            and self.compact_finished
                            and not can_use_static_compile
                            and real_bs > 1
                            and eos_id is not None
                            and not (self.training_think_cap and not use_single_pass_think_cap)
                            and _model_supports_compacting_decode(self.model)
                        )

                        theseus_prefill_s: float | None = None
                        if use_theseus_spec:
                            from halo.environments.tasks.kernelforge.theseus_spec_decode import (  # noqa: PLC0415
                                theseus_speculative_generate,
                            )

                            theseus_prefill_ms = 0.0
                            for b_i in range(real_bs):
                                row_ids = input_ids[b_i][attention_mask[b_i].bool()].unsqueeze(0)
                                spec_res = theseus_speculative_generate(
                                    self._theseus_adapter,
                                    row_ids,
                                    draft_k=self.theseus_draft_k,
                                    max_new_tokens=eff_max_new,
                                    temperature=self.temperature if do_sample else 0.0,
                                    top_p=self.top_p,
                                    eos_token_id=eos_id,
                                    seed=self.seed + gen_step * 997 + b_i,
                                )
                                theseus_prefill_ms += float(spec_res.prefill_ms)
                                self._theseus_stats["rounds"] += int(spec_res.n_rounds)
                                self._theseus_stats["proposed"] += int(spec_res.total_draft_proposed)
                                self._theseus_stats["accepted"] += int(spec_res.total_draft_accepted)
                                self._theseus_stats["tested"] += int(spec_res.total_draft_tested)
                                per_row_gen_ids.append(_trim_gen(list(spec_res.tokens)))
                            theseus_prefill_s = theseus_prefill_ms / 1000.0
                        elif self.training_think_cap and not use_single_pass_think_cap:
                            per_row_gen_ids, chunk_forced, gen_step = self._run_two_phase_fallback(
                                seq_1=None,
                                input_ids=input_ids[:real_bs],
                                attention_mask=attention_mask[:real_bs],
                                real_bs=real_bs,
                                gen_kwargs=gen_kwargs,
                                t_cap=t_cap,
                                c_cap=c_cap,
                                max_tok=max_tok,
                                eos_id=eos_id,
                                pad_id=pad_id,
                                do_sample=do_sample,
                                device=device,
                                gen_step=gen_step,
                                trim_fn=_trim_gen,
                                forced_rows_out=chunk_forced_rows,
                            )
                        elif use_compacting_decode:
                            assert eos_id is not None
                            eff_prefill_bs = self._resolve_prefill_batch_size(real_bs, prompt_w)
                            per_row_gen_ids, chunk_forced, chunk_compactions = self._generate_with_row_compaction(
                                input_ids=input_ids[:real_bs],
                                attention_mask=attention_mask[:real_bs],
                                max_new_tokens=eff_max_new,
                                do_sample=do_sample,
                                eos_id=eos_id,
                                pad_id=pad_id,
                                timer_proc=timer_proc,
                                think_proc=think_proc,
                                eff_prefill_bs=eff_prefill_bs,
                                trim_fn=_trim_gen,
                                forced_rows_out=chunk_forced_rows,
                                tool_proc=tool_proc,
                                fence_proc=fence_proc,
                            )
                        else:
                            prefill_ctx = (
                                _eager_prefill_only(self.model)
                                if (can_use_static_compile and eff_prefill_chunk is not None)
                                else contextlib.nullcontext()
                            )
                            with prefill_ctx:
                                seq_out = self.model.generate(**gen_kwargs)
                            if think_proc is not None and think_proc.steps_called == 0:
                                # Stub mock model.generate() ignored logits_processor; fall back cleanly to 2-phase stitch.
                                per_row_gen_ids, chunk_forced, gen_step = self._run_two_phase_fallback(
                                    seq_1=seq_out[:real_bs],
                                    input_ids=input_ids[:real_bs],
                                    attention_mask=attention_mask[:real_bs],
                                    real_bs=real_bs,
                                    gen_kwargs=gen_kwargs,
                                    t_cap=t_cap,
                                    c_cap=c_cap,
                                    max_tok=max_tok,
                                    eos_id=eos_id,
                                    pad_id=pad_id,
                                    do_sample=do_sample,
                                    device=device,
                                    gen_step=gen_step,
                                    trim_fn=_trim_gen,
                                    forced_rows_out=chunk_forced_rows,
                                )
                            else:
                                if think_proc is not None:
                                    chunk_forced = think_proc.forced_count(valid_rows=real_bs)
                                    chunk_forced_rows = think_proc.forced_rows(valid_rows=real_bs)
                                for b_i in range(real_bs):
                                    per_row_gen_ids.append(_trim_gen(seq_out[b_i, prompt_w:].tolist()))

                        if is_cuda:
                            torch.cuda.synchronize()
                        dt_gen = time.perf_counter() - t_gen
                        dt_prefill = (
                            min(dt_gen, theseus_prefill_s)
                            if theseus_prefill_s is not None
                            else (
                                max(0.0, min(dt_gen, timer_proc.t_first_token - t_gen))
                                if timer_proc.t_first_token is not None
                                else 0.0
                            )
                        )
                        peak_vram_gb = (
                            max(
                                torch.cuda.memory_allocated(device),
                                torch.cuda.max_memory_allocated(device),
                            )
                            / (1024**3)
                            if is_cuda
                            else 0.0
                        )

                        chunk_toks = 0
                        chunk_ct = 0
                        chunk_eos = 0
                        rs = self._role_stats[role]
                        for b_i, (orig_idx, orig_prompt, _) in enumerate(chunk):
                            gen_ids, hit_eos = per_row_gen_ids[b_i]
                            n_tok = len(gen_ids)
                            raw_txt = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                            has_ct = "<|content_text|>" in raw_txt
                            chunk_toks += n_tok
                            chunk_ct += int(has_ct)
                            chunk_eos += int(hit_eos)
                            rs["calls"] += 1
                            rs["gen_tokens"] += n_tok
                            rs["content_text_hits"] += int(has_ct)
                            rs["eos_stops"] += int(hit_eos)

                            reasoning, content = parse_inkling_raw_completion(raw_txt)
                            out_text = content or _INKLING_SPECIAL_RE.sub("", raw_txt).strip()
                            was_forced_cap = bool(chunk_forced_rows[b_i]) if b_i < len(chunk_forced_rows) else False
                            hist_key = (orig_prompt, out_text)
                            prev_hist = self.raw_history.get(hist_key)
                            if prev_hist is None or (
                                bool(reasoning) and (not prev_hist[0] or len(reasoning) >= len(prev_hist[0]))
                            ):
                                self.raw_history[hist_key] = (
                                    reasoning,
                                    content,
                                    raw_txt,
                                    {"forced_think_cap": was_forced_cap},
                                )
                            batch_raw_records[orig_idx] = (
                                reasoning,
                                content,
                                raw_txt,
                                {"forced_think_cap": was_forced_cap, "prompt": orig_prompt},
                            )
                            outputs_out[orig_idx] = out_text
                        rs["forced_think_caps"] += chunk_forced
                        rs["wall_s"] += dt_gen
                        rs["prefill_s"] += dt_prefill
                        rs["num_chunks"] += 1
                        rs["peak_vram_gb"] = max(float(rs["peak_vram_gb"]), peak_vram_gb)

                        decode_s = max(1e-9, dt_gen - dt_prefill)
                        chunk_tok_s = chunk_toks / decode_s
                        logger.info(
                            "LocalInklingGenerator [%s chunk %d/%d bs=%d(pad=%d) pw=%d(pad=%d) max=%d pchunk=%s pbs=%d compact=%d forced=%d] "
                            "wall=%.2fs prefill=%.2fs tok/s=%.1f mean_tok=%.1f ct=%.0f%% eos=%.0f%% vram=%.2fGB",
                            role,
                            c_i,
                            n_chunks,
                            real_bs,
                            padded_bs,
                            raw_prompt_w,
                            prompt_w,
                            eff_max_new,
                            eff_prefill_chunk,
                            eff_prefill_bs,
                            chunk_compactions,
                            chunk_forced,
                            dt_gen,
                            dt_prefill,
                            chunk_tok_s,
                            chunk_toks / max(1, real_bs),
                            100.0 * chunk_ct / max(1, real_bs),
                            100.0 * chunk_eos / max(1, real_bs),
                            peak_vram_gb,
                        )
        finally:
            self.tokenizer.padding_side = orig_side
            if hasattr(self.model, "config"):
                self.model.config.use_cache = orig_use_cache
            if was_training:
                self.model.train()
            if is_cuda:
                torch.cuda.empty_cache()
        return outputs_out


def _extract_gsm8k_answer(text: str) -> str | None:
    matches = _GSM8K_NUM_RE.findall(text or "")
    if matches:
        raw = matches[-1][0] or matches[-1][1]
        return raw.replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text or "")
    return nums[-1].replace(",", "").strip() if nums else None


def _numeric_equal(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    p = pred.strip().replace(",", "")
    g = gold.strip().replace(",", "")
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) <= 1e-6
    except ValueError:
        return False


def evaluate_general_check(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    *,
    batch_size: int = 8,
    eval_gsm8k_gen: bool = True,
    gsm8k_effort: str = "minimal",
    gsm8k_max_new_tokens: int = 768,
    item_records_out: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Measure Gate #4 held-out ARC-Challenge, HellaSwag (acc_norm), and GSM8K (held-out NLL + greedy EM)."""
    device = next(model.parameters()).device
    orig_side = tokenizer.padding_side
    orig_use_cache = getattr(getattr(model, "config", None), "use_cache", True)
    was_training = bool(getattr(model, "training", False))
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False

    def _score_loglikelihoods(contexts: list[str], continuations: list[str]) -> list[float]:
        scores: list[float] = []
        tokenizer.padding_side = "right"
        for start in range(0, len(contexts), batch_size):
            c_chunk = contexts[start : start + batch_size]
            cont_chunk = continuations[start : start + batch_size]
            full_ids_list: list[list[int]] = []
            prompt_lens: list[int] = []
            for ctx, cont in zip(c_chunk, cont_chunk, strict=True):
                p_ids = tokenizer.encode(ctx, add_special_tokens=False)
                f_ids = tokenizer.encode(ctx + cont, add_special_tokens=False)
                full_ids_list.append(f_ids)
                prompt_lens.append(len(p_ids))
            max_len = max(len(x) for x in full_ids_list)
            pad_id = tokenizer.pad_token_id or 0
            inp = torch.full((len(full_ids_list), max_len), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(full_ids_list), max_len), dtype=torch.long, device=device)
            for i, f_ids in enumerate(full_ids_list):
                inp[i, : len(f_ids)] = torch.tensor(f_ids, dtype=torch.long, device=device)
                attn[i, : len(f_ids)] = 1
            with torch.inference_mode():
                logits = model(input_ids=inp, attention_mask=attn).logits.float()
            shift_logits = logits[:, :-1, :]
            shift_labels = inp[:, 1:]
            log_probs = F.log_softmax(shift_logits, dim=-1)
            tok_lp = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
            for i, (f_ids, p_len, cont) in enumerate(zip(full_ids_list, prompt_lens, cont_chunk, strict=True)):
                lo = max(0, p_len - 1)
                hi = len(f_ids) - 1
                ll = float(tok_lp[i, lo:hi].sum().item()) if hi > lo else -1e9
                scores.append(ll / max(1, len(cont)))
        return scores

    mc_results: dict[str, list[bool]] = {"arc_challenge": [], "hellaswag": []}
    for task_name in ("arc_challenge", "hellaswag"):
        task_items = [r for r in items if r.get("task") == task_name]
        if not task_items:
            continue
        ctxs, conts = [], []
        spans: list[tuple[int, int, int]] = []
        for it in task_items:
            s_idx = len(ctxs)
            for ch in it["choices"]:
                ctxs.append(str(it["context"]))
                conts.append(str(ch))
            spans.append((s_idx, len(ctxs), int(it["label_index"])))
        norm_lls = _score_loglikelihoods(ctxs, conts)
        for item_i, (it, (s_idx, e_idx, gold_idx)) in enumerate(zip(task_items, spans, strict=True)):
            choice_norm_lls = [round(float(norm_lls[k]), 6) for k in range(s_idx, e_idx)]
            pred_idx = max(range(e_idx - s_idx), key=lambda offset: norm_lls[s_idx + offset])
            is_correct = bool(pred_idx == gold_idx)
            mc_results[task_name].append(is_correct)
            if item_records_out is not None:
                item_records_out.append(
                    {
                        "id": str(it.get("id") or f"{task_name}_{item_i}"),
                        "task": task_name,
                        "prompt": str(it.get("context", "")),
                        "choices": [str(ch) for ch in it["choices"]],
                        "choice_norm_lls": choice_norm_lls,
                        "pred_idx": int(pred_idx),
                        "gold_idx": int(gold_idx),
                        "correct": is_correct,
                    }
                )

    gsm_items = [r for r in items if r.get("task") == "gsm8k"]
    gsm_nll_sum = 0.0
    gsm_nll_toks = 0
    gsm_correct = 0
    gsm_item_nlls: list[float | None] = [None] * len(gsm_items)
    gsm_item_prompts: list[str] = [""] * len(gsm_items)
    if gsm_items:
        tokenizer.padding_side = "right"
        for start in range(0, len(gsm_items), batch_size):
            chunk = gsm_items[start : start + batch_size]
            full_seqs, prompt_lens = [], []
            for i, it in enumerate(chunk):
                msgs_p = [
                    {
                        "role": "user",
                        "content": f"Solve step by step and end with '#### <number>'.\n\n{it['question']}",
                    }
                ]
                msgs_f = msgs_p + [{"role": "assistant", "content": str(it["answer_text"])}]
                if getattr(tokenizer, "chat_template", None):
                    p_str = tokenizer.apply_chat_template(msgs_p, tokenize=False, reasoning_effort="none")
                    f_str = tokenizer.apply_chat_template(msgs_f, tokenize=False, reasoning_effort="none")
                else:
                    p_str = f"Question: {it['question']}\nAnswer:"
                    f_str = f"{p_str} {it['answer_text']}"
                gsm_item_prompts[start + i] = p_str
                p_ids = tokenizer.encode(p_str, add_special_tokens=False)
                f_ids = tokenizer.encode(f_str, add_special_tokens=False)
                full_seqs.append(f_ids)
                prompt_lens.append(len(p_ids))
            max_len = max(len(x) for x in full_seqs)
            pad_id = tokenizer.pad_token_id or 0
            inp = torch.full((len(full_seqs), max_len), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(full_seqs), max_len), dtype=torch.long, device=device)
            for i, f_ids in enumerate(full_seqs):
                inp[i, : len(f_ids)] = torch.tensor(f_ids, dtype=torch.long, device=device)
                attn[i, : len(f_ids)] = 1
            with torch.inference_mode():
                logits = model(input_ids=inp, attention_mask=attn).logits.float()
            shift_logits = logits[:, :-1, :]
            shift_labels = inp[:, 1:]
            ce = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                reduction="none",
            ).view_as(shift_labels)
            for i, (f_ids, p_len) in enumerate(zip(full_seqs, prompt_lens, strict=True)):
                lo = max(0, p_len - 1)
                hi = len(f_ids) - 1
                if hi > lo:
                    item_loss = float(ce[i, lo:hi].sum().item())
                    item_toks = hi - lo
                    gsm_nll_sum += item_loss
                    gsm_nll_toks += item_toks
                    gsm_item_nlls[start + i] = round(item_loss / item_toks, 6)

        if eval_gsm8k_gen:
            tokenizer.padding_side = "left"
            if hasattr(model, "config"):
                model.config.use_cache = True
            for start in range(0, len(gsm_items), batch_size):
                chunk = gsm_items[start : start + batch_size]
                prompts_g = []
                for it in chunk:
                    msgs_p = [
                        {
                            "role": "user",
                            "content": f"Solve step by step and end with '#### <number>'.\n\n{it['question']}",
                        }
                    ]
                    if getattr(tokenizer, "chat_template", None):
                        prompts_g.append(
                            tokenizer.apply_chat_template(
                                msgs_p, tokenize=False, add_generation_prompt=True, reasoning_effort=gsm8k_effort
                            )
                        )
                    else:
                        prompts_g.append(f"Question: {it['question']}\nAnswer:")
                enc = tokenizer(prompts_g, return_tensors="pt", padding=True, truncation=True, max_length=2048)
                inp = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                with torch.inference_mode():
                    gen_out = model.generate(
                        input_ids=inp,
                        attention_mask=attn,
                        max_new_tokens=gsm8k_max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                pw = inp.size(1)
                for b_i, it in enumerate(chunk):
                    g_idx = start + b_i
                    raw_g = tokenizer.decode(gen_out[b_i, pw:], skip_special_tokens=False)
                    reasoning_g, content_g = parse_inkling_raw_completion(raw_g)
                    pred = _extract_gsm8k_answer(content_g or raw_g)
                    gold_num = str(it["gold_number"])
                    is_correct = bool(_numeric_equal(pred, gold_num))
                    if is_correct:
                        gsm_correct += 1
                    if item_records_out is not None:
                        item_records_out.append(
                            {
                                "id": str(it.get("id") or f"gsm8k_{g_idx}"),
                                "task": "gsm8k",
                                "prompt": prompts_g[b_i],
                                "nll": gsm_item_nlls[g_idx],
                                "raw_completion": raw_g,
                                "reasoning_text": reasoning_g,
                                "content_text": content_g,
                                "pred_answer": pred,
                                "gold_number": gold_num,
                                "correct": is_correct,
                            }
                        )
        elif item_records_out is not None:
            for g_idx, it in enumerate(gsm_items):
                item_records_out.append(
                    {
                        "id": str(it.get("id") or f"gsm8k_{g_idx}"),
                        "task": "gsm8k",
                        "prompt": gsm_item_prompts[g_idx],
                        "nll": gsm_item_nlls[g_idx],
                        "raw_completion": "",
                        "reasoning_text": "",
                        "content_text": "",
                        "pred_answer": None,
                        "gold_number": str(it.get("gold_number", "")),
                        "correct": None,
                    }
                )

    tokenizer.padding_side = orig_side
    if hasattr(model, "config"):
        model.config.use_cache = orig_use_cache
    if was_training:
        model.train()

    arc_acc = (
        sum(mc_results["arc_challenge"]) / len(mc_results["arc_challenge"]) if mc_results["arc_challenge"] else 0.0
    )
    hs_acc = sum(mc_results["hellaswag"]) / len(mc_results["hellaswag"]) if mc_results["hellaswag"] else 0.0
    gsm_nll = (gsm_nll_sum / gsm_nll_toks) if gsm_nll_toks > 0 else 0.0
    gsm_acc = (gsm_correct / len(gsm_items)) if (gsm_items and eval_gsm8k_gen) else None
    mean_acc = (arc_acc + hs_acc) / 2.0
    return {
        "arc_challenge_acc_norm": round(arc_acc, 4),
        "arc_acc": round(arc_acc, 4),
        "arc_challenge_n": len(mc_results["arc_challenge"]),
        "hellaswag_acc_norm": round(hs_acc, 4),
        "hellaswag_acc": round(hs_acc, 4),
        "hellaswag_n": len(mc_results["hellaswag"]),
        "gsm8k_heldout_nll": round(gsm_nll, 4),
        "gsm8k_nll": round(gsm_nll, 4),
        "gsm8k_acc": round(gsm_acc, 4) if gsm_acc is not None else None,
        "gsm8k_n": len(gsm_items),
        "general_check_acc_mean": round(mean_acc, 4),
        "arc_hs_mean": round(mean_acc, 4),
    }


def load_jsonl_rows(path: str | Path, limit: int = 0) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows
