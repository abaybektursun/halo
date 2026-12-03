#!/usr/bin/env python
"""Local Transformers inference, Inkling-2-Mini message parsing, and Gate #4 General Check evaluator."""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import PeftConfig
from transformers import AutoTokenizer, CompileConfig

from halo.checkpoint.tools.bf16_conversion import load_model
from halo.environments.tasks.kernelforge.environment import (
    CODER_GENERATION_PARAMS,
    KERNELFORGE_SYSTEM_PROMPT,
    PRESCRIBER_GENERATION_PARAMS,
)
from halo.model_loading.dtype import DTYPE_BY_NAME
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import (
    apply_family_patches,
    ensure_cudnn_sdpa_off_on_affected_hopper,
    resolve_build_config,
)
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.selection import resolve_attn_implementation
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.introspection.config_access import model_type_matches
from scripts.environments.inference.fast_inkling2_decode import FAST_DECODE_MODES, enable_fast_inkling2_decode

logger = logging.getLogger(__name__)

_INKLING_THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", re.DOTALL)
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
    reasoning = "\n".join(t.strip() for t in thinks if t.strip()).strip()
    texts = _INKLING_TEXT_RE.findall(raw_text)
    if texts:
        content = texts[-1].strip()
    elif "<|content_thinking|>" in raw_text:
        # Token cap ended before closing thinking block cleanly; salvage stripped tail.
        tail = raw_text.split("<|content_thinking|>", maxsplit=1)[-1]
        content = _INKLING_SPECIAL_RE.sub("", tail).strip()
    else:
        content = _INKLING_SPECIAL_RE.sub("", raw_text).strip()
    content = _INKLING_SPECIAL_RE.sub("", content).strip()
    reasoning = _INKLING_SPECIAL_RE.sub("", reasoning).strip()
    return reasoning, content


def load_local_hf_model_and_tokenizer(
    model_id: str,
    *,
    revision: str | None = None,
    adapter_path: str | None = None,
    dtype_name: str = "bfloat16",
    device: str = "cuda",
    fast_decode: str = "triton_gather_mm",
) -> tuple[Any, Any]:
    """Load base or PEFT-adapted HF CausalLM via Halo's verified loader with Inkling-2-Mini patches."""
    if fast_decode not in FAST_DECODE_MODES:
        raise ValueError(f"Unsupported fast_decode={fast_decode!r}; expected one of {FAST_DECODE_MODES}")
    torch_dtype = DTYPE_BY_NAME[dtype_name]
    ensure_cudnn_sdpa_off_on_affected_hopper()
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()

    cfg_source = model_id
    cfg_rev = revision
    if adapter_path and not model_id:
        peft_cfg = PeftConfig.from_pretrained(adapter_path)
        cfg_source = peft_cfg.base_model_name_or_path
        cfg_rev = peft_cfg.revision or revision

    build_attn: str | None = None
    if use_cuda and cfg_source:
        build_cfg = resolve_build_config(cfg_source, revision=cfg_rev, trust_remote_code=False)
        resolved_attn = resolve_attn_implementation(build_cfg, None, torch_dtype, sinks_policy=SinksPolicy.LIVE)
        build_attn = apply_family_patches(build_cfg, resolved_attn)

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
        tok_source = cfg_source or adapter_path
    else:
        model = load_model(
            model_id,
            "causal_lm",
            is_peft=False,
            revision=revision,
            trust_remote_code=False,
            dtype=torch_dtype,
            device_map=device,
            **load_extra,
        )
        tok_source = model_id

    base_cfg = getattr(getattr(model, "base_model", model), "config", getattr(model, "config", None))
    if base_cfg is not None:
        if build_attn is None:
            apply_family_patches(base_cfg, getattr(base_cfg, "_attn_implementation", None))
        if model_type_matches(base_cfg, "inkling2", "inkling2_loop"):
            apply_inkling2_patches()
            enable_fast_inkling2_decode(model, mode=fast_decode)
    finalize_loaded_model(model)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(tok_source, revision=revision if not adapter_path else None)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>" if "<|endoftext|>" in tokenizer.get_vocab() else tokenizer.eos_token
    return model, tokenizer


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
        max_cache_len: int = 4096,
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
        self.raw_history: dict[tuple[str, str], tuple[str, str, str]] = {}
        self._role_stats: dict[str, dict[str, int]] = {}
        self.reset_stats()

    def set_seed(self, seed: int) -> None:
        self.seed = int(seed)

    def reset_stats(self) -> None:
        self._role_stats = {
            role: {"calls": 0, "content_text_hits": 0, "eos_stops": 0, "gen_tokens": 0}
            for role in ("prescriber", "coder")
        }

    def get_generation_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        tot_calls = 0
        tot_toks = 0
        tot_ct = 0
        tot_eos = 0
        for role, s in self._role_stats.items():
            n = s["calls"]
            tot_calls += n
            tot_toks += s["gen_tokens"]
            tot_ct += s["content_text_hits"]
            tot_eos += s["eos_stops"]
            out[role] = {
                "calls": n,
                "mean_gen_tokens": round(s["gen_tokens"] / max(1, n), 2),
                "content_text_rate": round(s["content_text_hits"] / max(1, n), 4),
                "eos_stop_rate": round(s["eos_stops"] / max(1, n), 4),
            }
        out["overall"] = {
            "calls": tot_calls,
            "mean_gen_tokens": round(tot_toks / max(1, tot_calls), 2),
            "content_text_rate": round(tot_ct / max(1, tot_calls), 4),
            "eos_stop_rate": round(tot_eos / max(1, tot_calls), 4),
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
        max_tok = int(
            self.coder_max_tokens or self.max_tokens_override or CODER_GENERATION_PARAMS["max_new_tokens"]
        )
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

    def __call__(self, prompts: list[str]) -> list[str]:
        if not prompts:
            return []
        orig_side = self.tokenizer.padding_side
        orig_use_cache = getattr(getattr(self.model, "config", None), "use_cache", True)
        self.tokenizer.padding_side = "left"
        if hasattr(self.model, "config"):
            self.model.config.use_cache = True
        was_training = bool(getattr(self.model, "training", False))
        self.model.eval()
        device = next(self.model.parameters()).device

        # Group by (role, effort, max_tokens) while preserving exact output index order.
        buckets: dict[tuple[str, str, int], list[tuple[int, str, str]]] = {}
        for idx, p in enumerate(prompts):
            role, effort, max_tok = self._role_params(p)
            buckets.setdefault((role, effort, max_tok), []).append((idx, p, self._render_prompt(p, effort)))

        outputs_out = [""] * len(prompts)
        do_sample = self.temperature > 0.0
        gen_step = 0
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        compile_cfg = (
            CompileConfig(mode=self.compile_decode_mode, fullgraph=False)
            if self.compile_decode_mode
            else None
        )
        try:
            with torch.inference_mode():
                for (role, _effort, max_tok), items in buckets.items():
                    # Length-sort chunks to avoid unnecessary left-padding waste across heterogeneous prompts.
                    sorted_items = sorted(items, key=lambda x: len(x[2]))
                    n_chunks = max(1, (len(sorted_items) + self.batch_size - 1) // self.batch_size)
                    for c_i, start in enumerate(range(0, len(sorted_items), self.batch_size), start=1):
                        chunk = sorted_items[start : start + self.batch_size]
                        rendered_list = [c[2] for c in chunk]
                        enc = self.tokenizer(
                            rendered_list,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=8192,
                        )
                        input_ids = enc["input_ids"].to(device)
                        attention_mask = enc["attention_mask"].to(device)
                        torch.manual_seed(self.seed + gen_step)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(self.seed + gen_step)
                        gen_step += 1

                        gen_kwargs: dict[str, Any] = {
                            "input_ids": input_ids,
                            "attention_mask": attention_mask,
                            "max_new_tokens": max_tok,
                            "do_sample": do_sample,
                            "use_cache": True,
                            "eos_token_id": eos_id,
                            "pad_token_id": pad_id,
                        }
                        if compile_cfg is not None and input_ids.size(1) + max_tok <= self.max_cache_len:
                            gen_kwargs["cache_implementation"] = "static"
                            gen_kwargs["max_cache_len"] = self.max_cache_len
                            gen_kwargs["compile_config"] = compile_cfg
                        if do_sample:
                            gen_kwargs["temperature"] = self.temperature
                            gen_kwargs["top_p"] = self.top_p

                        t_gen = time.perf_counter()
                        seq_out = self.model.generate(**gen_kwargs)
                        dt_gen = time.perf_counter() - t_gen
                        prompt_w = input_ids.size(1)
                        chunk_toks = 0
                        chunk_ct = 0
                        chunk_eos = 0
                        rs = self._role_stats[role]
                        for b_i, (orig_idx, orig_prompt, _) in enumerate(chunk):
                            new_ids = seq_out[b_i, prompt_w:]
                            if pad_id is not None and pad_id != eos_id:
                                n_tok = int((new_ids != pad_id).sum().item())
                            else:
                                eos_pos = (new_ids == eos_id).nonzero(as_tuple=False) if eos_id is not None else torch.empty(0)
                                n_tok = int(eos_pos[0].item()) + 1 if eos_pos.numel() > 0 else int(new_ids.numel())
                            hit_eos = bool(eos_id is not None and (new_ids == eos_id).any().item())
                            raw_txt = self.tokenizer.decode(new_ids[:n_tok], skip_special_tokens=False)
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
                            self.raw_history[(orig_prompt, out_text)] = (reasoning, content, raw_txt)
                            outputs_out[orig_idx] = out_text
                        logger.info(
                            "LocalInklingGenerator [%s chunk %d/%d bs=%d max=%d] wall=%.1fs mean_tok=%.1f ct=%.0f%% eos=%.0f%%",
                            role,
                            c_i,
                            n_chunks,
                            len(chunk),
                            max_tok,
                            dt_gen,
                            chunk_toks / max(1, len(chunk)),
                            100.0 * chunk_ct / max(1, len(chunk)),
                            100.0 * chunk_eos / max(1, len(chunk)),
                        )
        finally:
            self.tokenizer.padding_side = orig_side
            if hasattr(self.model, "config"):
                self.model.config.use_cache = orig_use_cache
            if was_training:
                self.model.train()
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
        for s_idx, e_idx, gold_idx in spans:
            pred_idx = max(range(e_idx - s_idx), key=lambda offset: norm_lls[s_idx + offset])
            mc_results[task_name].append(pred_idx == gold_idx)

    gsm_items = [r for r in items if r.get("task") == "gsm8k"]
    gsm_nll_sum = 0.0
    gsm_nll_toks = 0
    gsm_correct = 0
    if gsm_items:
        tokenizer.padding_side = "right"
        for start in range(0, len(gsm_items), batch_size):
            chunk = gsm_items[start : start + batch_size]
            full_seqs, prompt_lens = [], []
            for it in chunk:
                msgs_p = [{"role": "user", "content": f"Solve step by step and end with '#### <number>'.\n\n{it['question']}"}]
                msgs_f = msgs_p + [{"role": "assistant", "content": str(it["answer_text"])}]
                if getattr(tokenizer, "chat_template", None):
                    p_str = tokenizer.apply_chat_template(msgs_p, tokenize=False, reasoning_effort="none")
                    f_str = tokenizer.apply_chat_template(msgs_f, tokenize=False, reasoning_effort="none")
                else:
                    p_str = f"Question: {it['question']}\nAnswer:"
                    f_str = f"{p_str} {it['answer_text']}"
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
                    gsm_nll_sum += float(ce[i, lo:hi].sum().item())
                    gsm_nll_toks += hi - lo

        if eval_gsm8k_gen:
            tokenizer.padding_side = "left"
            if hasattr(model, "config"):
                model.config.use_cache = True
            for start in range(0, len(gsm_items), batch_size):
                chunk = gsm_items[start : start + batch_size]
                prompts_g = []
                for it in chunk:
                    msgs_p = [{"role": "user", "content": f"Solve step by step and end with '#### <number>'.\n\n{it['question']}"}]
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
                    raw_g = tokenizer.decode(gen_out[b_i, pw:], skip_special_tokens=False)
                    _, content_g = parse_inkling_raw_completion(raw_g)
                    pred = _extract_gsm8k_answer(content_g or raw_g)
                    if _numeric_equal(pred, str(it["gold_number"])):
                        gsm_correct += 1

    tokenizer.padding_side = orig_side
    if hasattr(model, "config"):
        model.config.use_cache = orig_use_cache
    if was_training:
        model.train()

    arc_acc = sum(mc_results["arc_challenge"]) / len(mc_results["arc_challenge"]) if mc_results["arc_challenge"] else 0.0
    hs_acc = sum(mc_results["hellaswag"]) / len(mc_results["hellaswag"]) if mc_results["hellaswag"] else 0.0
    gsm_nll = (gsm_nll_sum / gsm_nll_toks) if gsm_nll_toks > 0 else 0.0
    gsm_acc = (gsm_correct / len(gsm_items)) if (gsm_items and eval_gsm8k_gen) else None
    mean_acc = (arc_acc + hs_acc) / 2.0
    return {
        "arc_challenge_acc_norm": round(arc_acc, 4),
        "arc_challenge_n": len(mc_results["arc_challenge"]),
        "hellaswag_acc_norm": round(hs_acc, 4),
        "hellaswag_n": len(mc_results["hellaswag"]),
        "gsm8k_heldout_nll": round(gsm_nll, 4),
        "gsm8k_acc": round(gsm_acc, 4) if gsm_acc is not None else None,
        "gsm8k_n": len(gsm_items),
        "general_check_acc_mean": round(mean_acc, 4),
    }


def load_jsonl_rows(path: str | Path, limit: int = 0) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows
