#!/usr/bin/env python3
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

"""Channel-split deterministic 100-prompt Google IFEval evaluator for Inkling-2 Option-A models.

Implements all 24 pure-deterministic official ``google/IFEval`` programmatic verifiers,
mandatory ``skip_special_tokens=False`` decoding with ``<|thought|>`` / ``<|content_thinking|>``
vs ``<|content_text|>`` channel separation (eliminating ``CAV-IFEVAL-CHANNEL``), ``0/100``
thought-leak and Triton-leak assertions, and unified ``load_inkling2_option_a`` model loading.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger(__name__)

DEFAULT_IFEVAL_100_PATH = Path(__file__).resolve().parent / "data" / "ifeval_100.jsonl"

_CONSTRAINED_OPTIONS: tuple[str, ...] = (
    "My answer is yes.",
    "My answer is no.",
    "My answer is maybe.",
)

# Inkling-2 native special channel delimiters (must be decoded with skip_special_tokens=False).
_CONTENT_THINKING_RE = re.compile(
    r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|<\|content_text\|>|$)",
    re.DOTALL,
)
_THOUGHT_TAG_RE = re.compile(r"<\|thought\|>(.*?)<\|/thought\|>", re.DOTALL)
_HTML_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_CONTENT_TEXT_RE = re.compile(
    r"<\|content_text\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|<\|endoftext\|>|$)",
    re.DOTALL,
)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")
_THOUGHT_LEAK_RE = re.compile(r"<\|thought\|>|<\|/thought\|>|<\|content_thinking\|>|<think>|</think>")
_TRITON_LEAK_RE = re.compile(r"@triton\.jit|\bimport\s+triton\b|\btl\.program_id\b|\bclass\s+ModelNew\b")


def _count_words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _count_sentences(text: str) -> int:
    cleaned = text.strip()
    if not cleaned:
        return 0
    cleaned = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", r"\1<DOT>", cleaned)
    parts = [p.strip() for p in re.split(r"(?<=[.!?])(?:\s+|$)", cleaned) if p.strip()]
    return max(1, len(parts))


def _check_relation(actual: int, threshold: int, relation: str) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel in ("less than", "<"):
        return actual < threshold
    if rel in ("at most", "<=", "less than or equal to"):
        return actual <= threshold
    if rel in ("at least", ">=", "more than or equal to"):
        return actual >= threshold
    if rel in ("more than", ">"):
        return actual > threshold
    if rel in ("equal to", "==", "exact"):
        return actual == threshold
    return actual >= threshold


def _strip_markdown_fences_for_json(text: str) -> str:
    s = text.strip()
    if s.startswith("```json"):
        s = s[len("```json") :]
    elif s.startswith("```JSON"):
        s = s[len("```JSON") :]
    elif s.startswith("```"):
        s = s[3:]
    if s.endswith("```"):
        s = s[:-3]
    return s.strip()


def check_instruction(instruction_id: str, kwargs: dict[str, Any], response: str, prompt: str = "") -> bool:
    """Evaluate one official Google IFEval programmatic instruction deterministically."""
    kw = {k: v for k, v in (kwargs or {}).items() if v is not None}
    resp = response or ""

    if instruction_id == "punctuation:no_comma":
        return "," not in resp

    if instruction_id == "length_constraints:number_words":
        n = _count_words(resp)
        return _check_relation(n, int(kw.get("num_words", 0)), str(kw.get("relation", "at least")))

    if instruction_id == "length_constraints:number_sentences":
        n = _count_sentences(resp)
        return _check_relation(n, int(kw.get("num_sentences", 0)), str(kw.get("relation", "at least")))

    if instruction_id == "length_constraints:number_paragraphs":
        target = int(kw.get("num_paragraphs", 1))
        paras = [p.strip() for p in re.split(r"\s*\*\*\*\s*", resp.strip()) if p.strip()]
        if len(paras) == target:
            return True
        if "***" not in prompt:
            paras2 = [p.strip() for p in re.split(r"\n\s*\n", resp.strip()) if p.strip()]
            return len(paras2) == target
        return False

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        num_paras = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        first_word = str(kw.get("first_word", "")).strip().lower()
        paras = [p.strip() for p in re.split(r"\n\s*\n", resp.strip()) if p.strip()]
        if len(paras) != num_paras or nth < 1 or nth > len(paras):
            return False
        m = re.match(r"[^A-Za-z0-9]*([A-Za-z0-9']+)", paras[nth - 1])
        return bool(m and m.group(1).lower() == first_word)

    if instruction_id == "keywords:existence":
        kws = kw.get("keywords") or []
        low = resp.lower()
        return all(re.search(r"\b" + re.escape(str(w).lower()) + r"\b", low) or str(w).lower() in low for w in kws)

    if instruction_id == "keywords:forbidden_words":
        fws = kw.get("forbidden_words") or []
        low = resp.lower()
        return all(not re.search(r"\b" + re.escape(str(w).lower()) + r"\b", low) for w in fws)

    if instruction_id == "keywords:frequency":
        word = str(kw.get("keyword", "")).lower()
        freq = int(kw.get("frequency", 1))
        rel = str(kw.get("relation", "at least"))
        actual = len(re.findall(r"\b" + re.escape(word) + r"\b", resp.lower()))
        return _check_relation(actual, freq, rel)

    if instruction_id == "keywords:letter_frequency":
        letter = str(kw.get("letter", "")).lower()
        freq = int(kw.get("let_frequency", 1))
        rel = str(kw.get("let_relation", "at least"))
        actual = resp.lower().count(letter)
        return _check_relation(actual, freq, rel)

    if instruction_id == "change_case:english_lowercase":
        return resp == resp.lower() and any(ch.isalpha() for ch in resp)

    if instruction_id == "change_case:english_capital":
        return resp == resp.upper() and any(ch.isalpha() for ch in resp)

    if instruction_id == "change_case:capital_word_frequency":
        freq = int(kw.get("capital_frequency", 1))
        rel = str(kw.get("capital_relation", "at least"))
        words = re.findall(r"\b[A-Za-z]+\b", resp)
        actual = sum(1 for w in words if w.isupper())
        return _check_relation(actual, freq, rel)

    if instruction_id == "detectable_format:number_highlighted_sections":
        num_h = int(kw.get("num_highlights", 1))
        highlights = re.findall(r"\*+[^*\n]+\*+", resp)
        return len(highlights) >= num_h

    if instruction_id == "detectable_format:number_bullet_lists":
        num_b = int(kw.get("num_bullets", 1))
        bullets = re.findall(r"^\s*(?:\*|-)\s+\S+", resp, flags=re.MULTILINE)
        return len(bullets) == num_b

    if instruction_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", resp))

    if instruction_id == "detectable_format:json_format":
        cleaned = _strip_markdown_fences_for_json(resp)
        if not cleaned:
            return False
        try:
            json.loads(cleaned)
            return True
        except Exception:
            return False

    if instruction_id == "detectable_format:multiple_sections":
        spliter = str(kw.get("section_spliter", "Section"))
        num_sec = int(kw.get("num_sections", 1))
        matches = re.findall(r"\b" + re.escape(spliter) + r"\s+\d+", resp)
        return len(matches) >= num_sec

    if instruction_id == "detectable_format:constrained_response":
        s = resp.strip()
        return any(opt in s for opt in _CONSTRAINED_OPTIONS)

    if instruction_id == "detectable_content:number_placeholders":
        num_p = int(kw.get("num_placeholders", 1))
        placeholders = re.findall(r"\[[^\]]+\]", resp)
        return len(placeholders) >= num_p

    if instruction_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).strip()
        if marker == "P.P.S":
            pat = r"\bP\.\s*P\.\s*S\.?"
        elif marker == "P.S.":
            pat = r"\bP\.\s*S\.?"
        else:
            pat = re.escape(marker)
        return bool(re.search(pat, resp, flags=re.IGNORECASE))

    if instruction_id == "startend:end_checker":
        end_phrase = str(kw.get("end_phrase", "")).strip().strip('"').strip()
        r_strip = resp.strip().strip('"').strip()
        return r_strip.lower().endswith(end_phrase.lower())

    if instruction_id == "startend:quotation":
        s = resp.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in resp.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]

    if instruction_id == "combination:repeat_prompt":
        p_req = str(kw.get("prompt_to_repeat", "")).strip()
        return bool(p_req) and resp.strip().lower().startswith(p_req.lower())

    raise ValueError(f"Unsupported IFEval instruction_id: {instruction_id}")


def _loose_variants(response: str) -> list[str]:
    """Official Google IFEval 8 loose response variants."""
    r = response or ""
    lines = r.split("\n")
    r_rm_first = "\n".join(lines[1:]).strip() if len(lines) > 1 else r
    r_rm_last = "\n".join(lines[:-1]).strip() if len(lines) > 1 else r
    r_rm_both = "\n".join(lines[1:-1]).strip() if len(lines) > 2 else r
    cands = [r, r_rm_first, r_rm_last, r_rm_both]
    out: list[str] = []
    for c in cands:
        out.append(c)
        out.append(c.replace("*", ""))
    return out


def split_inkling2_channels(raw_completion_with_special_tokens: str) -> dict[str, Any]:
    """Split a raw ``skip_special_tokens=False`` Inkling-2 completion into reasoning & visible channels.

    Handles Inkling-2's native ``<|content_thinking|>`` / ``<|content_text|>`` and
    ``<|thought|>...<|/thought|>`` channel tokens as well as standard ``<think>...</think>`` tags.
    Flags ``visible_has_think_leak`` whenever an unclosed thought block has no visible channel or
    any thought/thinking delimiter leaks into the final visible answer.
    """
    raw = raw_completion_with_special_tokens or ""
    raw_has_think = bool(_THOUGHT_LEAK_RE.search(raw))

    # 1. Extract reasoning channel (if present)
    reasoning_parts: list[str] = []
    reasoning_parts.extend(m.group(1).strip() for m in _CONTENT_THINKING_RE.finditer(raw) if m.group(1).strip())
    if not reasoning_parts:
        reasoning_parts.extend(m.group(1).strip() for m in _THOUGHT_TAG_RE.finditer(raw) if m.group(1).strip())
    if not reasoning_parts:
        reasoning_parts.extend(m.group(1).strip() for m in _HTML_THINK_RE.finditer(raw) if m.group(1).strip())
    reasoning = _SPECIAL_TOKEN_RE.sub("", "\n".join(reasoning_parts)).strip()

    # 2. Extract visible answer channel
    unclosed_thought = False
    content_text_blocks = _CONTENT_TEXT_RE.findall(raw)
    if content_text_blocks:
        visible_raw = content_text_blocks[-1].strip()
    elif "<|/thought|>" in raw:
        visible_raw = raw.split("<|/thought|>")[-1].strip()
    elif "</think>" in raw:
        visible_raw = raw.split("</think>")[-1].strip()
    elif "<|content_thinking|>" in raw or "<|thought|>" in raw or "<think>" in raw:
        # Unclosed reasoning channel with no <|content_text|> or closing tag -> definite thought leak!
        unclosed_thought = True
        visible_raw = raw.strip()
    else:
        visible_raw = raw.strip()

    visible_has_think_leak = unclosed_thought or bool(_THOUGHT_LEAK_RE.search(visible_raw))
    visible = _SPECIAL_TOKEN_RE.sub("", visible_raw).strip()
    visible_has_triton_leak = bool(_TRITON_LEAK_RE.search(visible))
    visible_has_fence = "```" in visible
    return {
        "reasoning": reasoning,
        "visible_response": visible,
        "raw_has_think_tag": raw_has_think,
        "visible_has_think_leak": visible_has_think_leak,
        "visible_has_triton_leak": visible_has_triton_leak,
        "visible_has_markdown_fence": visible_has_fence,
        "channel_split_used": bool(content_text_blocks or "<|/thought|>" in raw or "</think>" in raw),
    }


def extract_visible_answer_and_leaks(raw_completion: str) -> dict[str, Any]:
    """Alias for :func:`split_inkling2_channels` preserving verifier API compatibility."""
    return split_inkling2_channels(raw_completion)


def evaluate_ifeval_row(row: dict[str, Any], raw_completion: str) -> dict[str, Any]:
    """Evaluate strict & loose IFEval scores + leak flags for a single prompt."""
    audit = split_inkling2_channels(raw_completion)
    vis = audit["visible_response"]
    raw_stripped = _SPECIAL_TOKEN_RE.sub("", raw_completion or "").strip()
    prompt = str(row["prompt"])
    inst_ids = list(row["instruction_id_list"])
    kw_list = list(row["kwargs"])

    strict_vis = [check_instruction(iid, kw, vis, prompt=prompt) for iid, kw in zip(inst_ids, kw_list, strict=True)]
    strict_raw = [
        check_instruction(iid, kw, raw_stripped, prompt=prompt) for iid, kw in zip(inst_ids, kw_list, strict=True)
    ]

    variants_vis = _loose_variants(vis)
    loose_vis = [
        any(check_instruction(iid, kw, v, prompt=prompt) for v in variants_vis)
        for iid, kw in zip(inst_ids, kw_list, strict=True)
    ]

    is_json_prompt = "detectable_format:json_format" in inst_ids
    json_fence_leak = is_json_prompt and audit["visible_has_markdown_fence"]
    json_strict_no_fence_ok = False
    if is_json_prompt:
        try:
            json.loads(vis)
            json_strict_no_fence_ok = True
        except Exception:
            json_strict_no_fence_ok = False

    return {
        "key": row["key"],
        "instruction_id_list": inst_ids,
        "strict_vis_per_inst": strict_vis,
        "strict_vis_prompt_pass": all(strict_vis),
        "strict_raw_per_inst": strict_raw,
        "strict_raw_prompt_pass": all(strict_raw),
        "loose_vis_per_inst": loose_vis,
        "loose_vis_prompt_pass": all(loose_vis),
        "raw_has_think_tag": audit["raw_has_think_tag"],
        "visible_has_think_leak": audit["visible_has_think_leak"],
        "visible_has_triton_leak": audit["visible_has_triton_leak"],
        "visible_has_markdown_fence": audit["visible_has_markdown_fence"],
        "channel_split_used": audit["channel_split_used"],
        "is_json_prompt": is_json_prompt,
        "json_fence_leak": json_fence_leak,
        "json_strict_no_fence_ok": json_strict_no_fence_ok,
        "visible_word_count": _count_words(vis),
    }


def summarize_ifeval_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate prompt-level & instruction-level strict/loose metrics and leak counts."""
    n = len(records)
    if n == 0:
        return {"count_prompts": 0}
    tot_inst = sum(len(r["instruction_id_list"]) for r in records)
    strict_vis_p = sum(1 for r in records if r["strict_vis_prompt_pass"])
    strict_vis_i = sum(sum(1 for x in r["strict_vis_per_inst"] if x) for r in records)
    strict_raw_p = sum(1 for r in records if r["strict_raw_prompt_pass"])
    strict_raw_i = sum(sum(1 for x in r["strict_raw_per_inst"] if x) for r in records)
    loose_vis_p = sum(1 for r in records if r["loose_vis_prompt_pass"])
    loose_vis_i = sum(sum(1 for x in r["loose_vis_per_inst"] if x) for r in records)

    by_family: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    for r in records:
        for iid, ok in zip(r["instruction_id_list"], r["strict_vis_per_inst"], strict=True):
            fam = iid.split(":")[0]
            by_family[fam]["total"] += 1
            if ok:
                by_family[fam]["passed"] += 1

    json_rows = [r for r in records if r["is_json_prompt"]]
    thought_leaks = sum(1 for r in records if r["visible_has_think_leak"])
    triton_leaks = sum(1 for r in records if r["visible_has_triton_leak"])
    return {
        "count_prompts": n,
        "count_instructions": tot_inst,
        "prompt_level_strict_acc": round(strict_vis_p / n, 4),
        "prompt_level_strict_n": strict_vis_p,
        "instruction_level_strict_acc": round(strict_vis_i / max(tot_inst, 1), 4),
        "instruction_level_strict_n": strict_vis_i,
        "prompt_level_strict_raw_acc": round(strict_raw_p / n, 4),
        "instruction_level_strict_raw_acc": round(strict_raw_i / max(tot_inst, 1), 4),
        "prompt_level_loose_acc": round(loose_vis_p / n, 4),
        "prompt_level_loose_n": loose_vis_p,
        "instruction_level_loose_acc": round(loose_vis_i / max(tot_inst, 1), 4),
        "instruction_level_loose_n": loose_vis_i,
        "leak_audit": {
            "raw_think_tag_count": sum(1 for r in records if r["raw_has_think_tag"]),
            "visible_think_leak_count": thought_leaks,
            "visible_triton_leak_count": triton_leaks,
            "visible_markdown_fence_count": sum(1 for r in records if r["visible_has_markdown_fence"]),
            "channel_split_count": sum(1 for r in records if r.get("channel_split_used")),
            "json_prompts_count": len(json_rows),
            "json_strict_pass_count": sum(1 for r in json_rows if r["strict_vis_prompt_pass"]),
            "json_strict_no_fence_count": sum(1 for r in json_rows if r["json_strict_no_fence_ok"]),
            "json_fence_leak_count": sum(1 for r in json_rows if r["json_fence_leak"]),
            "zero_thought_leak_passed": thought_leaks == 0,
            "zero_triton_leak_passed": triton_leaks == 0,
        },
        "by_family_strict": {
            fam: {
                "passed": d["passed"],
                "total": d["total"],
                "acc": round(d["passed"] / max(d["total"], 1), 4),
            }
            for fam, d in sorted(by_family.items())
        },
    }


def assert_zero_thought_leaks(summary: dict[str, Any], *, max_thought_leaks: int = 0) -> None:
    """Assert that visible thought-channel leaks do not exceed ``max_thought_leaks`` (default 0/100)."""
    leaks = int(summary.get("leak_audit", {}).get("visible_think_leak_count", 0))
    if leaks > int(max_thought_leaks):
        raise AssertionError(
            f"IFEval thought-leak gate FAILED: visible_think_leak_count={leaks} > max_thought_leaks={max_thought_leaks}."
        )


def build_deterministic_ifeval_100(full_jsonl: Path, out_jsonl: Path, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically build the 100-prompt stratified subset of official ``google/IFEval``."""
    rows = [json.loads(line) for line in full_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    eligible = [r for r in rows if "language:response_language" not in r["instruction_id_list"]]
    rng = random.Random(seed)
    selected_keys: set[int] = set()
    selected: list[dict[str, Any]] = []

    for r in eligible:
        if "detectable_format:json_format" in r["instruction_id_list"] and r["key"] not in selected_keys:
            selected_keys.add(r["key"])
            selected.append(r)

    all_types = sorted({iid for r in eligible for iid in r["instruction_id_list"]})
    for iid in all_types:
        have = sum(1 for r in selected if iid in r["instruction_id_list"])
        if have < 2:
            pool = [r for r in eligible if iid in r["instruction_id_list"] and r["key"] not in selected_keys]
            rng.shuffle(pool)
            for r in pool[: 2 - have]:
                selected_keys.add(r["key"])
                selected.append(r)

    remaining = [r for r in eligible if r["key"] not in selected_keys]
    rng.shuffle(remaining)
    for r in remaining:
        if len(selected) >= 100:
            break
        selected_keys.add(r["key"])
        selected.append(r)

    selected = sorted(selected[:100], key=lambda x: int(x["key"]))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return selected


def load_ifeval_dataset(dataset_path: Path = DEFAULT_IFEVAL_100_PATH) -> list[dict[str, Any]]:
    """Load the deterministic 100-prompt IFEval JSONL dataset."""
    return [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]


@torch.inference_mode()
def run_ifeval_100_on_model(
    model: Any,
    tokenizer: Any,
    ifeval_rows: Sequence[dict[str, Any]],
    *,
    batch_size: int = 25,
    max_new_tokens: int = 1024,
    reasoning_effort: str = "minimal",
    assert_zero_leaks: bool = True,
    max_thought_leaks: int = 0,
) -> dict[str, Any]:
    """Run deterministic greedy IFEval 100 decoding with mandatory ``skip_special_tokens=False`` channel split."""
    from scripts.environments.inference.serve_inkling2_openai import (  # noqa: PLC0415
        _resolve_eos_token_ids,
        render_inkling2_prompt,
    )

    t0 = time.monotonic()
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    orig_use_cache = getattr(getattr(model, "config", None), "use_cache", True)
    if hasattr(model, "config"):
        model.config.use_cache = True

    eos_ids = _resolve_eos_token_ids(tokenizer)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eos_ids[0] if eos_ids else 0

    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    records: list[dict[str, Any]] = []
    raw_samples: list[dict[str, Any]] = []
    total_gen_toks = 0

    try:
        for start in range(0, len(ifeval_rows), max(1, int(batch_size))):
            chunk = ifeval_rows[start : start + max(1, int(batch_size))]
            prompts = [
                render_inkling2_prompt(
                    tokenizer,
                    [{"role": "user", "content": str(r["prompt"])}],
                    reasoning_effort=reasoning_effort,
                )
                for r in chunk
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = int(enc["input_ids"].shape[1])
            out_ids = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=int(max_new_tokens),
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
            )
            gen_ids = out_ids[:, in_len:]
            for idx, row in enumerate(chunk):
                seq = gen_ids[idx]
                n_tok = int((seq != pad_id).sum().item())
                total_gen_toks += n_tok
                # MANDATORY: skip_special_tokens=False so <|thought|>/<|content_text|> delimiters stay intact!
                raw_text = tokenizer.decode(seq, skip_special_tokens=False)
                rec = evaluate_ifeval_row(row, raw_text)
                rec["gen_tokens"] = n_tok
                records.append(rec)
                if (
                    len(raw_samples) < 12
                    or rec["visible_has_think_leak"]
                    or rec["visible_has_triton_leak"]
                    or rec["json_fence_leak"]
                ):
                    raw_samples.append(
                        {
                            "key": row["key"],
                            "instruction_id_list": row["instruction_id_list"],
                            "strict_vis_prompt_pass": rec["strict_vis_prompt_pass"],
                            "raw_has_think_tag": rec["raw_has_think_tag"],
                            "visible_has_think_leak": rec["visible_has_think_leak"],
                            "visible_has_triton_leak": rec["visible_has_triton_leak"],
                            "json_fence_leak": rec["json_fence_leak"],
                            "raw_preview_300": raw_text[:300],
                        }
                    )
    finally:
        tokenizer.padding_side = orig_side
        if hasattr(model, "config"):
            model.config.use_cache = orig_use_cache

    wall_s = round(time.monotonic() - t0, 2)
    summary = summarize_ifeval_results(records)
    summary["skip_special_tokens"] = False
    summary["channel_split_protocol"] = "inkling2_thought_content_text_v1"
    summary["wall_s"] = wall_s
    summary["total_gen_tokens"] = total_gen_toks
    summary["mean_gen_tokens"] = round(total_gen_toks / max(len(records), 1), 2)
    summary["sample_audits"] = raw_samples
    if assert_zero_leaks:
        assert_zero_thought_leaks(summary, max_thought_leaks=max_thought_leaks)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run deterministic 100-prompt Google IFEval with mandatory skip_special_tokens=False "
            "Inkling-2 channel split and unified Option-A loader."
        )
    )
    parser.add_argument(
        "--model-path",
        "--model_path",
        dest="model_path",
        default=None,
        help="Option-A checkpoint directory or HuggingFace repo ID (loaded via load_inkling2_option_a).",
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_IFEVAL_100_PATH),
        help="Path to deterministic ifeval_100.jsonl dataset.",
    )
    parser.add_argument(
        "--completions-jsonl",
        "--completions_jsonl",
        dest="completions_jsonl",
        default=None,
        help="Optional offline JSONL of {'key': ..., 'raw_completion': ...} to score without loading a GPU model.",
    )
    parser.add_argument("--control-plane-path", default=None, help="Optional explicit MiMiMo control plane path.")
    parser.add_argument("--batch-size", type=int, default=25, help="Greedy decode batch size (default: 25).")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Max new tokens per prompt (default: 1024).")
    parser.add_argument(
        "--reasoning-effort", default="minimal", help="Chat template reasoning_effort (default: minimal)."
    )
    parser.add_argument("--device-map", default="auto", help="Model device_map (default: auto).")
    parser.add_argument(
        "--allow-tf32",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow TF32 matmul (default: False / --no-allow-tf32 for strict parity).",
    )
    parser.add_argument(
        "--verify-option-a-counts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify Option-A FP32 down_proj/loop-gate counts on load (default: True).",
    )
    parser.add_argument(
        "--assert-zero-thought-leaks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail if visible_think_leak_count > --max-thought-leaks (default: True).",
    )
    parser.add_argument("--max-thought-leaks", type=int, default=0, help="Max allowed thought leaks (default: 0).")
    parser.add_argument("--limit", type=int, default=0, help="Optional prompt count limit (0 = all 100).")
    parser.add_argument("--output-json", default=None, help="Optional output JSON receipt path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    rows = load_ifeval_dataset(Path(args.dataset))
    if args.limit > 0:
        rows = rows[: int(args.limit)]

    if args.completions_jsonl:
        comp_map: dict[Any, str] = {}
        for line in Path(args.completions_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            comp_map[item["key"]] = str(item.get("raw_completion", item.get("response", "")))
        records = [evaluate_ifeval_row(r, comp_map.get(r["key"], "")) for r in rows]
        summary = summarize_ifeval_results(records)
        summary["skip_special_tokens"] = False
        summary["channel_split_protocol"] = "inkling2_thought_content_text_v1"
        if args.assert_zero_thought_leaks:
            assert_zero_thought_leaks(summary, max_thought_leaks=args.max_thought_leaks)
    else:
        if not args.model_path:
            raise ValueError("Pass either --model-path or --completions-jsonl.")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
        from halo.environments.tasks.kernelforge.option_a_loader import load_inkling2_option_a  # noqa: PLC0415

        model, tokenizer = load_inkling2_option_a(
            args.model_path,
            dtype=torch.bfloat16,
            device_map=args.device_map,
            attach_control_plane=True,
            control_plane_path=args.control_plane_path,
            verify_option_a_counts=bool(args.verify_option_a_counts),
            load_tokenizer=True,
        )
        model.eval()
        summary = run_ifeval_100_on_model(
            model,
            tokenizer,
            rows,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            reasoning_effort=args.reasoning_effort,
            assert_zero_leaks=bool(args.assert_zero_thought_leaks),
            max_thought_leaks=args.max_thought_leaks,
        )
        summary["option_a_load_report"] = getattr(model, "_option_a_load_report", None)

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
