#!/usr/bin/env python
"""CPU verification tests for Fast Decode v2 (single-pass ThinkCapTransitionProcessor, smart batching, telemetry, Colab preflight)."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig, LogitsProcessorList

from scripts.environments.inference.local_hf_generator import (
    LocalInklingGenerator,
    ThinkCapTransitionProcessor,
    plan_generation_chunks,
    select_compile_bucket,
)
from scripts.environments.preparation import colab_kernelforge_preflight as preflight

# Synthetic special token IDs matching Inkling-2-Mini semantics.
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
THINK_ID = 30
THINK_TOK = 31
CODE_TOK = 32
CT_ID = 91
END_MSG_ID = 92
MSG_MODEL_ID = 93
TRANSITION_IDS = [END_MSG_ID, MSG_MODEL_ID, CT_ID]


def _simulate_greedy_decode(
    prompt_ids: torch.LongTensor,
    per_row_preferred: list[list[int]],
    processor: ThinkCapTransitionProcessor,
    *,
    vocab_size: int = 128,
    max_new_tokens: int = 16,
) -> tuple[torch.LongTensor, list[torch.Tensor]]:
    """Run step-by-step greedy decode through ``ThinkCapTransitionProcessor`` with deterministic preferred logits."""
    seq = prompt_ids.clone()
    bsz = seq.size(0)
    raw_logits_history: list[torch.Tensor] = []
    for step in range(max_new_tokens):
        scores = torch.full((bsz, vocab_size), -1.0, dtype=torch.float32)
        for r in range(bsz):
            pref = per_row_preferred[r]
            tok = pref[step] if step < len(pref) else CODE_TOK
            scores[r, tok] = 5.0
        raw_logits_history.append(scores.clone())
        processed = processor(seq, scores.clone())
        next_tok = processed.argmax(dim=-1, keepdim=True)
        seq = torch.cat([seq, next_tok], dim=1)
    return seq, raw_logits_history


def test_think_cap_natural_transition_never_forced() -> None:
    """(a) A row that naturally emits <|content_text|> before think_cap is NEVER forced."""
    prompt = torch.tensor([[11, 12, 13, 14]], dtype=torch.long)
    think_cap = 6
    preferred = [[THINK_ID, THINK_TOK, END_MSG_ID, MSG_MODEL_ID, CT_ID, CODE_TOK, CODE_TOK, CODE_TOK, EOS_ID]]
    proc = ThinkCapTransitionProcessor(
        prompt_len=prompt.size(1),
        think_cap=think_cap,
        content_text_id=CT_ID,
        transition_ids=TRANSITION_IDS,
        end_msg_id=END_MSG_ID,
        eos_token_id=EOS_ID,
    )
    seq, _ = _simulate_greedy_decode(prompt, preferred, proc, max_new_tokens=9)
    gen = seq[0, prompt.size(1) :].tolist()
    assert gen == preferred[0]
    assert proc.forced_count() == 0
    assert proc.forced_rows() == [False]
    assert proc.steps_called == 9


def test_think_cap_forces_exact_transition_and_resumes_free_decode() -> None:
    """(b) A row still thinking at think_cap is forced through exact transition tokens, then resumes free decoding."""
    prompt = torch.tensor([[11, 12, 13]], dtype=torch.long)
    think_cap = 4
    code_cap = 5
    max_new = think_cap + len(TRANSITION_IDS) + code_cap  # 4 + 3 + 5 = 12
    # Model tries to keep emitting THINK_TOK forever until after transition, then emits CODE_TOK.
    preferred = [[THINK_ID, THINK_TOK, THINK_TOK, THINK_TOK, THINK_TOK, THINK_TOK, THINK_TOK, 41, 42, 43, 44, EOS_ID]]
    proc = ThinkCapTransitionProcessor(
        prompt_len=prompt.size(1),
        think_cap=think_cap,
        content_text_id=CT_ID,
        transition_ids=TRANSITION_IDS,
        end_msg_id=END_MSG_ID,
        eos_token_id=EOS_ID,
    )
    seq, _ = _simulate_greedy_decode(prompt, preferred, proc, max_new_tokens=max_new)
    gen = seq[0, prompt.size(1) :].tolist()

    assert gen[:think_cap] == [THINK_ID, THINK_TOK, THINK_TOK, THINK_TOK]
    assert gen[think_cap : think_cap + 3] == TRANSITION_IDS
    # Free decoding resumes immediately after transition tokens up to think_cap + len(trans) + code_cap.
    assert gen[think_cap + 3 :] == [41, 42, 43, 44, EOS_ID]
    assert len(gen) == max_new
    assert proc.forced_count() == 1
    assert proc.forced_rows() == [True]


def test_think_cap_skips_duplicate_end_message_when_already_emitted() -> None:
    """If a forced row's last token at think_cap is already <|end_message|>, emit only [msg_model, content_text]."""
    prompt = torch.tensor([[11, 12]], dtype=torch.long)
    think_cap = 3
    preferred = [[THINK_ID, THINK_TOK, END_MSG_ID, THINK_TOK, THINK_TOK, 55, 56]]
    proc = ThinkCapTransitionProcessor(
        prompt_len=prompt.size(1),
        think_cap=think_cap,
        content_text_id=CT_ID,
        transition_ids=TRANSITION_IDS,
        end_msg_id=END_MSG_ID,
        eos_token_id=EOS_ID,
    )
    seq, _ = _simulate_greedy_decode(prompt, preferred, proc, max_new_tokens=7)
    gen = seq[0, prompt.size(1) :].tolist()
    # At step 3, last generated token was END_MSG_ID, so only [MSG_MODEL_ID, CT_ID] are forced, then free decode at step 5!
    assert gen == [THINK_ID, THINK_TOK, END_MSG_ID, MSG_MODEL_ID, CT_ID, 55, 56]
    assert proc.forced_count() == 1


def test_think_cap_mixed_batch_natural_forced_and_eos() -> None:
    """(c) Mixed batch: natural transition rows and early-EOS rows are untouched while thinking rows are forced."""
    prompt = torch.tensor([[11, 12, 13]] * 4, dtype=torch.long)
    think_cap = 4
    preferred = [
        # Row 0: natural transition before think_cap
        [THINK_ID, END_MSG_ID, MSG_MODEL_ID, CT_ID, 50, 51, 52, 53, 54, EOS_ID],
        # Row 1: still thinking at think_cap -> must be forced
        [THINK_ID, THINK_TOK, THINK_TOK, THINK_TOK, THINK_TOK, THINK_TOK, THINK_TOK, 60, 61, 62],
        # Row 2: early EOS before think_cap -> must NOT be forced
        [THINK_ID, THINK_TOK, EOS_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID],
        # Row 3: still thinking at think_cap -> must be forced
        [THINK_ID, THINK_TOK, THINK_TOK, THINK_TOK, THINK_TOK, THINK_TOK, THINK_TOK, 70, 71, 72],
    ]
    proc = ThinkCapTransitionProcessor(
        prompt_len=prompt.size(1),
        think_cap=think_cap,
        content_text_id=CT_ID,
        transition_ids=TRANSITION_IDS,
        end_msg_id=END_MSG_ID,
        eos_token_id=EOS_ID,
    )
    seq, _ = _simulate_greedy_decode(prompt, preferred, proc, max_new_tokens=10)
    gens = [seq[r, prompt.size(1) :].tolist() for r in range(4)]

    # Row 0: completely untouched natural decode.
    assert gens[0] == preferred[0]
    # Row 1: forced exact transition at steps 4,5,6, then free decode 60,61,62.
    assert gens[1] == [THINK_ID, THINK_TOK, THINK_TOK, THINK_TOK, END_MSG_ID, MSG_MODEL_ID, CT_ID, 60, 61, 62]
    # Row 2: already hit EOS -> untouched.
    assert gens[2] == preferred[2]
    # Row 3: forced exact transition at steps 4,5,6, then free decode 70,71,72.
    assert gens[3] == [THINK_ID, THINK_TOK, THINK_TOK, THINK_TOK, END_MSG_ID, MSG_MODEL_ID, CT_ID, 70, 71, 72]

    assert proc.forced_rows() == [False, True, False, True]
    assert proc.forced_count() == 2
    assert proc.forced_count(valid_rows=2) == 1


class _MockSinglePassTok:
    eos_token_id = EOS_ID
    pad_token_id = PAD_ID
    padding_side = "left"
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        mapping = {
            "<|content_text|>": [CT_ID],
            "<|end_message|>": [END_MSG_ID],
            "<|message_model|>": [MSG_MODEL_ID],
            "<|end_message|><|message_model|><|content_text|>": TRANSITION_IDS,
        }
        if text in mapping:
            return mapping[text]
        return [10 + (ord(c) % 15) for c in text[:6]]

    def __call__(
        self,
        texts: list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 8192,
    ) -> dict[str, torch.Tensor]:
        # Encode prompt index into token 0 so our mock model can tell natural vs forced prompts apart.
        rows = []
        for t in texts:
            marker = 20 if "NATURAL" in t else 21
            rows.append([marker, 11, 12, 13])
        ids = torch.tensor(rows, dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
        toks = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        rev = {
            CT_ID: "<|content_text|>",
            END_MSG_ID: "<|end_message|>",
            MSG_MODEL_ID: "<|message_model|>",
            EOS_ID: "<|content_model_end_sampling|>",
            THINK_ID: "<|content_thinking|>",
            THINK_TOK: "think ",
            CODE_TOK: "code",
        }
        return "".join(rev.get(int(t), "x") for t in toks)


class _SinglePassSpyModel(torch.nn.Module):
    """Lightweight model that actually invokes HF logits_processor and records all generate() kwargs."""

    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.config = types.SimpleNamespace(use_cache=True)
        self.calls: list[dict[str, Any]] = []

    def _prefill(self) -> None:  # marks prefill_chunk_size capability
        return None

    def generate(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor | None = None,
        max_new_tokens: int = 16,
        logits_processor: LogitsProcessorList | None = None,
        **kwargs: Any,
    ) -> torch.LongTensor:
        self.calls.append(
            {
                "batch_size": int(input_ids.size(0)),
                "prompt_len": int(input_ids.size(1)),
                "max_new_tokens": int(max_new_tokens),
                "cache_implementation": kwargs.get("cache_implementation"),
                "compile_config": kwargs.get("compile_config"),
                "max_cache_len": kwargs.get("max_cache_len"),
                "prefill_chunk_size": kwargs.get("prefill_chunk_size"),
            }
        )
        seq = input_ids.clone()
        bsz = seq.size(0)
        is_natural = (input_ids[:, 0] == 20).tolist()
        for step in range(max_new_tokens):
            scores = torch.full((bsz, 128), -1.0, dtype=torch.float32)
            for r in range(bsz):
                if is_natural[r]:
                    script = [THINK_ID, END_MSG_ID, MSG_MODEL_ID, CT_ID, CODE_TOK, CODE_TOK, EOS_ID]
                    tok = script[step] if step < len(script) else EOS_ID
                else:
                    full_row = seq[r].tolist()
                    if CT_ID in full_row:
                        after_ct = len(full_row) - full_row.index(CT_ID) - 1
                        tok = CODE_TOK if after_ct < 3 else EOS_ID
                    else:
                        tok = THINK_ID if step == 0 else THINK_TOK
                scores[r, tok] = 5.0
            if logits_processor is not None:
                scores = logits_processor(seq, scores)
            next_tok = scores.argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, next_tok], dim=1)
        return seq


def test_local_generator_single_pass_preserves_compile_and_reports_telemetry() -> None:
    """(d) Single-pass training_think_cap keeps StaticCache+compile active, pads to bucket, and populates telemetry."""
    model = _SinglePassSpyModel()
    tok = _MockSinglePassTok()
    gen = LocalInklingGenerator(
        model,
        tok,
        batch_size=8,
        temperature=0.0,
        compile_decode_mode="default",
        compile_bucket_sizes=(4, 8),
        max_cache_len=512,
        training_think_cap=True,
        coder_think_cap=5,
        coder_code_cap=6,
    )
    prompts = ["NATURAL prompt 0", "FORCED prompt 1", "FORCED prompt 2"]
    outs = gen(prompts)

    # Exactly ONE single-pass model.generate() call (no 2-phase KV discard / re-prefill!).
    assert len(model.calls) == 1
    call = model.calls[0]
    assert call["cache_implementation"] == "static"
    assert call["compile_config"] is not None
    assert call["compile_config"].mode == "default"
    assert call["max_cache_len"] == 512
    # 3 real prompts padded cleanly to compile bucket 4; dummy row excluded from outputs and stats.
    assert call["batch_size"] == 4
    assert len(outs) == 3
    assert outs[0] == "codecode"
    assert outs[1] == "codecodecode"
    assert outs[2] == "codecodecode"

    summary = gen.get_generation_summary()
    coder = summary["coder"]
    overall = summary["overall"]
    assert coder["calls"] == 3
    assert coder["forced_think_cap_rate"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert coder["content_text_rate"] == 1.0
    assert coder["num_chunks"] == 1
    assert coder["total_gen_tokens"] > 0
    assert coder["wall_s"] >= 0.0
    assert coder["prefill_s"] >= 0.0
    assert coder["decode_tok_s"] > 0.0
    assert coder["peak_vram_gb"] == 0.0

    for required_key in (
        "wall_s",
        "decode_tok_s",
        "prefill_s",
        "num_chunks",
        "total_gen_tokens",
        "peak_vram_gb",
        "forced_think_cap_rate",
    ):
        assert required_key in overall
        assert required_key in coder
    assert overall["forced_think_cap_rate"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert overall["num_chunks"] == 1
    assert overall["total_gen_tokens"] == coder["total_gen_tokens"]


def test_smart_batching_tail_absorption_and_compile_buckets() -> None:
    """Verify tiny tail-chunk elimination (49 @ bs=40 -> [49], 60 -> [30, 30], 89 -> [45, 44]) and compile bucketing."""
    # Forensics case 1: 49 prompts @ bs=40 used to run 40+9 (2x decode passes); now 1 pass of 49!
    chunks_49 = plan_generation_chunks(list(range(49)), batch_size=40, tail_absorb_ratio=1.25)
    assert [len(c) for c in chunks_49] == [49]

    # Forensics case 2: 60 prompts @ bs=40 -> balanced [30, 30], both hitting the SAME compile bucket 32!
    chunks_60 = plan_generation_chunks(list(range(60)), batch_size=40, tail_absorb_ratio=1.25, balance_chunks=True)
    assert [len(c) for c in chunks_60] == [30, 30]
    buckets = (8, 16, 24, 32, 40, 48, 50, 64)
    assert [select_compile_bucket(len(c), buckets=buckets, max_bs=50) for c in chunks_60] == [32, 32]

    # Case 3: 89 prompts @ bs=40 -> [45, 44] (eliminates 3rd bs=9 tail pass!).
    chunks_89 = plan_generation_chunks(list(range(89)), batch_size=40, tail_absorb_ratio=1.25)
    assert [len(c) for c in chunks_89] == [45, 44]

    # Opt-out preserves strict batch_size ceiling.
    chunks_strict = plan_generation_chunks(
        list(range(49)), batch_size=40, tail_absorb_ratio=1.0, balance_chunks=False
    )
    assert [len(c) for c in chunks_strict] == [40, 9]


def test_real_tiny_inkling2_static_cache_chunked_prefill_and_think_cap() -> None:
    """End-to-end CPU check on a real tiny Inkling2LoopForCausalLM with StaticCache + prefill_chunk_size + ThinkCap."""
    default_cfg = Inkling2LoopTextConfig()
    cfg = Inkling2LoopTextConfig(
        vocab_size=256,
        unpadded_vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        loop_start_layer=1,
        loop_end_layer=3,
        loop_num_passes=2,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        layer_types=default_cfg.layer_types[:4],
    )
    torch.manual_seed(7)
    model = Inkling2LoopForCausalLM(cfg).eval()
    inp = torch.randint(10, 80, (2, 24), dtype=torch.long)
    mask = torch.ones_like(inp)
    mask[0, :4] = 0

    think_cap = 4
    max_new = 10
    proc_dyn = ThinkCapTransitionProcessor(
        prompt_len=24,
        think_cap=think_cap,
        content_text_id=CT_ID,
        transition_ids=TRANSITION_IDS,
        end_msg_id=END_MSG_ID,
        eos_token_id=EOS_ID,
    )
    proc_static = ThinkCapTransitionProcessor(
        prompt_len=24,
        think_cap=think_cap,
        content_text_id=CT_ID,
        transition_ids=TRANSITION_IDS,
        end_msg_id=END_MSG_ID,
        eos_token_id=EOS_ID,
    )
    with torch.inference_mode():
        out_dyn = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            eos_token_id=EOS_ID,
            pad_token_id=PAD_ID,
            logits_processor=LogitsProcessorList([proc_dyn]),
        )
        out_static_chunked = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            cache_implementation="static",
            max_cache_len=64,
            prefill_chunk_size=8,
            eos_token_id=EOS_ID,
            pad_token_id=PAD_ID,
            logits_processor=LogitsProcessorList([proc_static]),
        )
    assert torch.equal(out_dyn, out_static_chunked)
    assert proc_static.steps_called == max_new
    for r in range(2):
        gen_row = out_static_chunked[r, 24:].tolist()
        assert CT_ID in gen_row
        if proc_static.forced_rows()[r]:
            assert gen_row[think_cap : think_cap + 3] == TRANSITION_IDS


def test_colab_preflight_cpu_check_and_fast_fail() -> None:
    """Verify colab_kernelforge_preflight.py --cpu_check passes cleanly on CPU and fast-fails on unmet constraints."""
    rep = preflight.run_env_preflight(cpu_check=True)
    assert rep["ok"] is True
    assert rep["mode"] == "cpu_check"
    assert rep["packages"]["torch"] is not None
    assert rep["packages"]["transformers"] is not None
    assert rep["grouped_mm"]["symbol_present"] is True
    assert rep["elapsed_s"] < 5.0

    # CLI dry-run via current Python interpreter.
    script_path = Path(preflight.__file__).resolve()
    proc = subprocess.run(
        [sys.executable, str(script_path), "--cpu_check", "--json"],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    data = json.loads(proc.stdout)
    assert data["preflight"]["ok"] is True
    assert data["bench_decode"] is None

    # Fast-fail when an impossible RAM requirement is requested.
    fail_proc = subprocess.run(
        [sys.executable, str(script_path), "--cpu_check", "--min_ram_gb", "999999", "--json"],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert fail_proc.returncode != 0
    fail_data = json.loads(fail_proc.stdout)
    assert fail_data["preflight"]["ok"] is False
    assert fail_data["preflight"]["failures"]


def test_auto_prefill_chunk_size_and_multitoken_special_fallback() -> None:
    """Verify auto prefill_chunk_size protects bs=64 prefill VRAM and multi-token special IDs fall back cleanly."""
    model = _SinglePassSpyModel()
    tok = _MockSinglePassTok()
    gen = LocalInklingGenerator(
        model,
        tok,
        batch_size=64,
        temperature=0.0,
        prefill_token_budget=32768,
    )
    # bs=64 x prompt_len=1536 = 98,304 > 32,768 -> auto prefill_chunk_size = 512 (preventing 101 GB prefill OOM).
    assert gen._resolve_prefill_chunk_size(64, 1536) == 512
    # Small batch fits within budget -> no chunking overhead.
    assert gen._resolve_prefill_chunk_size(8, 1024) is None

    # Explicit prefill_chunk_size=2 passes through to model.generate() when prompt_len > 2.
    gen_explicit = LocalInklingGenerator(model, tok, batch_size=2, temperature=0.0, prefill_chunk_size=2)
    gen_explicit(["NATURAL prompt 0"])
    assert model.calls[-1]["prefill_chunk_size"] == 2

    # Mock tokenizer where <|content_text|> encodes as 2 tokens -> falls back to 2-phase stitch cleanly.
    class _MultiTok(_MockSinglePassTok):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == "<|content_text|>":
                return [90, 91]
            if text == "<|end_message|><|message_model|><|content_text|>":
                return [END_MSG_ID, MSG_MODEL_ID, 90, 91]
            return super().encode(text, add_special_tokens=add_special_tokens)

        def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
            s = super().decode(ids, skip_special_tokens=skip_special_tokens)
            return s.replace("x<|content_text|>", "<|content_text|>")

    model2 = _SinglePassSpyModel()
    gen_fb = LocalInklingGenerator(
        model2,
        _MultiTok(),
        batch_size=2,
        temperature=0.0,
        training_think_cap=True,
        coder_think_cap=4,
        coder_code_cap=5,
    )
    assert gen_fb._ct_id is None
    outs = gen_fb(["FORCED prompt 0"])
    assert len(model2.calls) == 2
    assert outs == ["codecodecode"]
    assert gen_fb.get_generation_summary()["coder"]["forced_think_cap_rate"] == 1.0
