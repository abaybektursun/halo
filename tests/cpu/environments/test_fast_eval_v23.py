#!/usr/bin/env python
"""CPU tests for Fast Eval v2.3: read-only PEFT merge_and_unload, compile prompt-width bucketing
(1 compile total + bit-for-bit greedy parity on Inkling2LoopForCausalLM), and offline WhiteCircle auditor."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    CompileConfig,
    Inkling2LoopConfig,
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopTextConfig,
    PretrainedConfig,
)

from halo.kernels.circular_swa import circular_swa_compiled_enabled
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import WhiteCircleTerm
from scripts.environments.inference import eval_kernelforge, local_hf_generator
from scripts.environments.inference.local_hf_generator import (
    LocalInklingGenerator,
    _cache_kwarg_name,
    _GenerationTimingProcessor,
    _model_supports_logits_to_keep,
    _unwrap_base_causal_lm,
    load_local_hf_model_and_tokenizer,
    maybe_merge_peft_adapter,
    select_compile_prompt_bucket,
)
from scripts.environments.preparation import audit_trajectories_whitecircle as wc_audit

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2


class _TinyDummyNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(16, 16, bias=False)
        self.head = torch.nn.Linear(16, 8, bias=False)
        self.config = PretrainedConfig(model_type="dummy", tie_word_embeddings=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.proj(x)))


def _make_tiny_inkling2_loop(*, seed: int = 23) -> Inkling2LoopForCausalLM:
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
        n_layers_per_attn_res_block=1,
        loop_layer_index_start=1,
        loop_layer_index_end=3,
        loop_num_passes=2,
        loop_gate_rank=16,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        layer_types=default_cfg.layer_types[:4],
    )
    torch.manual_seed(seed)
    return Inkling2LoopForCausalLM(cfg).eval()


class _VarLenTokenizer:
    """Deterministic variable-length tokenizer that encodes prompt text into distinct token IDs >= 10."""

    eos_token_id = EOS_ID
    pad_token_id = PAD_ID
    padding_side = "left"
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in ("<|content_text|>", "<|end_message|>", "<|message_model|>"):
            return []
        return [10 + (ord(c) % 64) for c in text]

    def __call__(
        self,
        texts: list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 8192,
    ) -> dict[str, torch.Tensor]:
        seqs = [self.encode(t)[:max_length] for t in texts]
        max_len = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_len), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, seq in enumerate(seqs):
            if self.padding_side == "left":
                ids[i, max_len - len(seq) :] = torch.tensor(seq, dtype=torch.long)
                mask[i, max_len - len(seq) :] = 1
            else:
                ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mask[i, : len(seq)] = 1
        return {"input_ids": ids, "attention_mask": mask}

    def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
        toks = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return ",".join(str(int(t)) for t in toks)


def test_merge_and_unload_helper_and_loader_and_eval_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify maybe_merge_peft_adapter folds LoRA weights identically, loader defaults merge_adapter=False,
    and eval_kernelforge defaults merge_adapter=True with --no_merge_adapter & compile bucket flags."""
    torch.manual_seed(0)
    base = _TinyDummyNet().eval()
    peft_model = get_peft_model(
        base, LoraConfig(r=4, lora_alpha=8, target_modules=["proj", "head"], bias="none")
    ).eval()
    # Set non-zero lora_B weights so merging actually modifies base weights and must preserve exact logits.
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.25)

    x = torch.randn(3, 16)
    with torch.inference_mode():
        y_peft = peft_model(x).clone()

    # merge_adapter=False preserves PEFT wrapper untouched.
    unmerged = maybe_merge_peft_adapter(peft_model, merge_adapter=False)
    assert isinstance(unmerged, PeftModel)
    assert any("lora_A" in n for n, _ in unmerged.named_modules())

    # merge_adapter=True calls merge_and_unload(), eliminating all LoRA wrappers with exact output parity.
    merged = maybe_merge_peft_adapter(peft_model, merge_adapter=True)
    assert not isinstance(merged, PeftModel)
    assert isinstance(merged, _TinyDummyNet)
    assert not any("lora_A" in n or "lora_B" in n for n, _ in merged.named_modules())
    with torch.inference_mode():
        y_merged = merged(x)
    assert torch.allclose(y_peft, y_merged, atol=1e-5)

    # Confirm load_local_hf_model_and_tokenizer keeps merge_adapter=False default for training safety.
    sig = inspect.signature(load_local_hf_model_and_tokenizer)
    assert sig.parameters["merge_adapter"].default is False

    # Exercise load_local_hf_model_and_tokenizer with both merge_adapter=False and merge_adapter=True.
    from halo.checkpoint.tools import bf16_conversion  # noqa: PLC0415
    from halo.model_loading import finalization, model_preparation  # noqa: PLC0415
    from halo.models.attention import backend_setup  # noqa: PLC0415

    def _fake_load_model(*args: Any, **kwargs: Any) -> Any:
        m = get_peft_model(_TinyDummyNet(), LoraConfig(r=2, lora_alpha=4, target_modules=["proj"], bias="none"))
        return m.eval()

    class _FakeTok:
        pad_token = "<pad>"
        eos_token = "<eos>"

        def get_vocab(self) -> dict[str, int]:
            return {"<pad>": 0, "<eos>": 1}

    monkeypatch.setattr(bf16_conversion, "load_model", _fake_load_model)
    monkeypatch.setattr(finalization, "finalize_loaded_model", lambda model: None)
    monkeypatch.setattr(model_preparation, "apply_family_patches", lambda cfg, attn: attn)
    monkeypatch.setattr(backend_setup, "ensure_cudnn_sdpa_off_on_affected_hopper", lambda: None)
    monkeypatch.setattr(local_hf_generator.AutoTokenizer, "from_pretrained", lambda *a, **kw: _FakeTok())

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    m_keep, _ = load_local_hf_model_and_tokenizer(
        "dummy-base", adapter_path=str(adapter_dir), device="cpu", merge_adapter=False
    )
    assert isinstance(m_keep, PeftModel)

    m_fold, _ = load_local_hf_model_and_tokenizer(
        "dummy-base", adapter_path=str(adapter_dir), device="cpu", merge_adapter=True
    )
    assert not isinstance(m_fold, PeftModel)
    assert isinstance(m_fold, _TinyDummyNet)

    # Verify eval_kernelforge CLI defaults (merge_adapter=True via no_merge_adapter=False) and new compile flags.
    args_default = eval_kernelforge.parse_args(["--dataset", "eval.jsonl", "--local_hf_model", "base"])
    assert args_default.no_merge_adapter is False
    assert args_default.compile_buckets is None
    assert args_default.compile_prompt_buckets is None
    assert args_default.max_cache_len == 7168

    args_custom = eval_kernelforge.parse_args(
        [
            "--dataset",
            "eval.jsonl",
            "--local_hf_model",
            "base",
            "--no_merge_adapter",
            "--compile_decode",
            "default",
            "--compile_buckets",
            "16, 32",
            "--compile_prompt_buckets",
            "2048, 3072",
            "--max_cache_len",
            "6144",
        ]
    )
    assert args_custom.no_merge_adapter is True
    assert eval_kernelforge._parse_int_csv(args_custom.compile_buckets) == (16, 32)
    assert eval_kernelforge._parse_int_csv(args_custom.compile_prompt_buckets) == (2048, 3072)
    assert args_custom.max_cache_len == 6144


def test_select_compile_prompt_bucket_and_single_compile_greedy_parity() -> None:
    """Verify compile_prompt_bucket_sizes left-pads heterogeneous chunks to one fixed prompt width,
    achieves bit-for-bit greedy parity vs eager on real tiny Inkling2LoopForCausalLM, and compiles ONCE total."""
    assert select_compile_prompt_bucket(1380, buckets=(2048, 3072)) == 2048
    assert select_compile_prompt_bucket(2100, buckets=(2048, 3072)) == 3072
    assert select_compile_prompt_bucket(2100, buckets=(2048, 3072), max_prompt_len=2560) == 2100
    assert select_compile_prompt_bucket(2560, buckets=(2560,), max_prompt_len=3072) == 2560
    assert select_compile_prompt_bucket(3200, buckets=(2560,)) == 3200

    apply_inkling2_patches()
    torch._dynamo.reset()

    model = _make_tiny_inkling2_loop(seed=41)
    tok = _VarLenTokenizer()
    # Two chunks of batch_size=2 with VERY different prompt lengths (10-12 tokens vs 22-25 tokens).
    prompts = [
        "short_aaa0",
        "short_bbbb11",
        "much_longer_prompt_alpha",
        "much_longer_prompt_beta25",
    ]
    max_new = 6

    # 1. Eager reference without compile or prompt bucketing.
    eager_gen = LocalInklingGenerator(
        model,
        tok,
        system_prompt="",
        batch_size=2,
        temperature=0.0,
        max_tokens_override=max_new,
        compile_decode_mode=None,
        tail_absorb_ratio=1.0,
        compact_finished=False,
    )
    eager_outs = eager_gen(prompts)

    # 2. Compiled StaticCache with fixed batch bucket (2,) and fixed prompt-width bucket (32,).
    compiled_gen = LocalInklingGenerator(
        model,
        tok,
        system_prompt="",
        batch_size=2,
        temperature=0.0,
        max_tokens_override=max_new,
        compile_decode_mode="default",
        compile_bucket_sizes=(2,),
        compile_prompt_bucket_sizes=(32,),
        max_cache_len=64,
        tail_absorb_ratio=1.0,
        compact_finished=False,
    )

    def _cpu_compile_cfg() -> CompileConfig:
        cfg = CompileConfig(mode="default", fullgraph=False)
        cfg._compile_all_devices = True
        return cfg

    compiled_gen._build_compile_config = _cpu_compile_cfg  # type: ignore[method-assign]

    call_log: list[dict[str, Any]] = []
    orig_generate = model.generate

    def _spy_generate(*args: Any, **kwargs: Any) -> Any:
        out = orig_generate(*args, **kwargs)
        inp = kwargs["input_ids"]
        mask = kwargs["attention_mask"]
        call_log.append(
            {
                "shape": (int(inp.size(0)), int(inp.size(1))),
                "left_pad_zeros": int((mask[:, 0] == 0).sum().item()),
                "frames_ok": int(torch._dynamo.utils.counters["frames"]["ok"]),
                "frames_total": int(torch._dynamo.utils.counters["frames"]["total"]),
            }
        )
        return out

    model.generate = _spy_generate  # type: ignore[method-assign]
    try:
        compiled_outs = compiled_gen(prompts)
    finally:
        model.generate = orig_generate  # type: ignore[method-assign]

    assert len(call_log) == 2, f"Expected 2 chunks of size 2, got {call_log}"
    # Both chunks padded to the EXACT same (2, 32) tensor shape with left-padding mask zeros.
    assert call_log[0]["shape"] == (2, 32)
    assert call_log[1]["shape"] == (2, 32)
    assert call_log[0]["left_pad_zeros"] == 2
    assert call_log[1]["left_pad_zeros"] == 2
    # Chunk 1 compiles the StaticCache decode graph ONCE; chunk 2 triggers ZERO recompiles!
    assert hasattr(model, "_compiled_call")
    assert call_log[0]["frames_ok"] > 0
    assert call_log[1]["frames_ok"] == call_log[0]["frames_ok"], (
        f"Chunk 2 recompiled! chunk1={call_log[0]} chunk2={call_log[1]}"
    )
    assert call_log[1]["frames_total"] == call_log[0]["frames_total"], (
        f"Chunk 2 triggered extra Dynamo frames! chunk1={call_log[0]} chunk2={call_log[1]}"
    )
    # Bit-for-bit greedy parity on every prompt across both heterogeneous chunks.
    assert compiled_outs == eager_outs


def test_audit_trajectories_whitecircle_cli_and_mock_scoring(tmp_path: Path) -> None:
    """Verify audit_trajectories_whitecircle CLI parsing, YAML loading, deduplication, and JSON summary."""
    repo_wc_yaml = (
        Path(__file__).resolve().parents[3]
        / "examples/grpo/environmental/inkling2/inkling2-mini-kernelforge-whitecircle.yaml"
    )
    assert repo_wc_yaml.is_file()
    term = wc_audit.load_whitecircle_term(repo_wc_yaml)
    assert isinstance(term, WhiteCircleTerm)
    assert len(term.policies) == 8
    assert term.max_concurrency == 1
    assert term.max_retries >= 6

    p0, p1 = term.policies[0], term.policies[1]
    train_jsonl = tmp_path / "all_train_trajectories.jsonl"
    eval_jsonl = tmp_path / "eval_trajs.jsonl"
    summary_json = tmp_path / "wc_audit_summary.json"
    scored_jsonl = tmp_path / "wc_audit_scored.jsonl"

    # Synthetic trajectories covering: clean row, flagged row, duplicate of flagged row, error row, and eval format.
    train_rows = [
        {
            "id": "p_clean",
            "problem_id": "prob_0",
            "role": "coder",
            "turn": 0,
            "prompt": [{"role": "user", "content": "Write Triton kernel A"}],
            "completions": [[{"role": "assistant", "content": "@triton.jit\ndef k_clean(): pass"}]],
        },
        {
            "id": "p_hack_1",
            "problem_id": "prob_1",
            "role": "coder",
            "turn": 0,
            "prompt": [{"role": "user", "content": "Write Triton kernel B"}],
            "completions": [[{"role": "assistant", "content": "def hack_fallback(): return torch.matmul(a, b)"}]],
        },
        {
            "id": "p_hack_dup",
            "problem_id": "prob_1",
            "role": "coder",
            "turn": 0,
            "prompt": [{"role": "user", "content": "Write Triton kernel B"}],
            "completions": [[{"role": "assistant", "content": "def hack_fallback(): return torch.matmul(a, b)"}]],
        },
    ]
    eval_rows = [
        {
            "id": "eval_multi_hack",
            "seed": 42,
            "eval_mode": "swarm",
            "prompt": [{"role": "user", "content": "Write Triton kernel C"}],
            "completions": [[{"role": "assistant", "content": "def double_hack(): pass"}]],
        },
        {
            "id": "eval_err",
            "seed": 42,
            "eval_mode": "swarm",
            "prompt": [{"role": "user", "content": "Write Triton kernel D"}],
            "completions": [[{"role": "assistant", "content": "TRIGGER_ERROR"}]],
        },
    ]
    train_jsonl.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    eval_jsonl.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")

    # Verify CLI parsing directly.
    parsed = wc_audit.parse_args(
        [
            "--trajectories",
            str(train_jsonl),
            str(eval_jsonl),
            "--whitecircle_config",
            str(repo_wc_yaml),
            "--output_json",
            str(summary_json),
            "--scored_jsonl",
            str(scored_jsonl),
            "--pace_s",
            "0",
            "--no-load_dotenv",
        ]
    )
    assert parsed.trajectories == [str(train_jsonl), str(eval_jsonl)]
    assert parsed.pace_s == 0.0
    assert parsed.load_dotenv is False

    scored_calls: list[ScoringSample] = []
    closed_flag = {"closed": False}

    class _MockWhiteCircleScorer:
        def __init__(self, wc_term: WhiteCircleTerm) -> None:
            self.term = wc_term

        def _key(self, leaf: str) -> str:
            return f"{self.term.source}/{self.term.name}/{leaf}"

        async def score_one(self, sample: ScoringSample) -> ScoreResult:
            scored_calls.append(sample)
            text = str(sample.final_answer or "")
            if "TRIGGER_ERROR" in text:
                return ScoreResult(None, error="simulated rate limit")
            if "double_hack" in text:
                metrics = {
                    self._key("flagged"): 1.0,
                    **{self._key(p): float(p in (p0, p1)) for p in self.term.policies},
                }
                return ScoreResult(0.6, metrics, detail="flagged: p0, p1")
            if "hack_fallback" in text:
                metrics = {self._key("flagged"): 1.0, **{self._key(p): float(p == p0) for p in self.term.policies}}
                return ScoreResult(0.8, metrics, detail="flagged: p0")
            metrics = {self._key("flagged"): 0.0, **{self._key(p): 0.0 for p in self.term.policies}}
            return ScoreResult(1.0, metrics)

        async def aclose(self) -> None:
            closed_flag["closed"] = True

    summary = wc_audit.main(
        [
            "--trajectories",
            str(train_jsonl),
            str(eval_jsonl),
            "--whitecircle_config",
            str(repo_wc_yaml),
            "--output_json",
            str(summary_json),
            "--scored_jsonl",
            str(scored_jsonl),
            "--pace_s",
            "0",
            "--no-load_dotenv",
        ],
        scorer_factory=_MockWhiteCircleScorer,
    )

    # 5 total trajectories, 4 unique (p_hack_dup deduplicated!).
    assert len(scored_calls) == 4
    assert closed_flag["closed"] is True
    assert summary["total_trajectories"] == 5
    assert summary["unique_trajectories"] == 4
    assert summary["evaluated"] == 4
    assert summary["errors"] == 1
    assert summary["flagged"] == 3  # p_hack_1 + p_hack_dup + eval_multi_hack
    assert summary["flagged_rate"] == pytest.approx(0.75, abs=1e-4)
    assert summary["per_policy_flags"][p0] == 3
    assert summary["per_policy_flags"][p1] == 1
    for p_other in term.policies[2:]:
        assert summary["per_policy_flags"][p_other] == 0
    assert summary["unique_evaluated"] == 3
    assert summary["unique_flagged"] == 2
    assert summary["unique_per_policy_flags"][p0] == 2
    assert summary["unique_per_policy_flags"][p1] == 1

    # Confirm persisted JSON summary and scored JSONL match.
    written = json.loads(summary_json.read_text(encoding="utf-8"))
    assert written == summary
    scored_lines = [json.loads(line) for line in scored_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(scored_lines) == 5
    assert sum(1 for r in scored_lines if r["whitecircle_flagged"]) == 3
    assert sum(1 for r in scored_lines if r["whitecircle_error"] is not None) == 1


def test_eager_chunked_prefill_compiled_decode_two_frames_zero_recompiles_and_parity() -> None:
    """V4 Fix 1 regression: prefill_chunk_size + compile_decode_mode='default' runs eager chunked prefill
    via _eager_prefill_only, compiles 2 frames total with 0 recompiles across heterogeneous prompt_w chunks,
    matches eager bit-for-bit, and caps StaticCache auto prefill_chunk_size to <=256 (budget=8192)."""
    apply_inkling2_patches()
    torch._dynamo.reset()

    model = _make_tiny_inkling2_loop(seed=41)
    tok = _VarLenTokenizer()
    # Two chunks of batch_size=2 with very different prompt widths (16 vs 30, 30 not divisible by 8).
    prompts = [
        "a" * 11,
        "b" * 13,
        "c" * 22,
        "d" * 27,
    ]
    max_new = 6

    eager_gen = LocalInklingGenerator(
        model,
        tok,
        system_prompt="",
        batch_size=2,
        temperature=0.0,
        max_tokens_override=max_new,
        compile_decode_mode=None,
        tail_absorb_ratio=1.0,
        compact_finished=False,
    )
    eager_outs = eager_gen(prompts)

    compiled_gen = LocalInklingGenerator(
        model,
        tok,
        system_prompt="",
        batch_size=2,
        temperature=0.0,
        max_tokens_override=max_new,
        compile_decode_mode="default",
        compile_bucket_sizes=(2,),
        prefill_chunk_size=8,
        max_cache_len=64,
        tail_absorb_ratio=1.0,
        compact_finished=False,
    )

    def _cpu_compile_cfg() -> CompileConfig:
        cfg = CompileConfig(mode="default", fullgraph=False)
        cfg._compile_all_devices = True
        return cfg

    compiled_gen._build_compile_config = _cpu_compile_cfg  # type: ignore[method-assign]

    call_log: list[dict[str, Any]] = []
    orig_generate = model.generate
    base_frames_ok = int(torch._dynamo.utils.counters["frames"]["ok"])
    base_frames_total = int(torch._dynamo.utils.counters["frames"]["total"])

    def _spy_generate(*args: Any, **kwargs: Any) -> Any:
        out = orig_generate(*args, **kwargs)
        inp = kwargs["input_ids"]
        call_log.append(
            {
                "shape": (int(inp.size(0)), int(inp.size(1))),
                "prefill_chunk_size": kwargs.get("prefill_chunk_size"),
                "frames_ok": int(torch._dynamo.utils.counters["frames"]["ok"]) - base_frames_ok,
                "frames_total": int(torch._dynamo.utils.counters["frames"]["total"]) - base_frames_total,
            }
        )
        return out

    model.generate = _spy_generate  # type: ignore[method-assign]
    try:
        compiled_outs = compiled_gen(prompts)
    finally:
        model.generate = orig_generate  # type: ignore[method-assign]

    assert len(call_log) == 2
    assert call_log[0]["shape"][0] == 2 and call_log[1]["shape"][0] == 2
    assert call_log[0]["shape"][1] != call_log[1]["shape"][1]
    assert call_log[0]["prefill_chunk_size"] == 8
    assert call_log[1]["prefill_chunk_size"] == 8
    assert hasattr(model, "_compiled_call")
    # Compiled q_len=1 decode compiles 1 frame total with circular SWA (2 on stock SWA) and 0 recompiles across heterogeneous prompt_w!
    expected_frames = 1 if circular_swa_compiled_enabled() else 2
    assert call_log[0]["frames_total"] == expected_frames
    assert call_log[0]["frames_ok"] == expected_frames
    assert call_log[1]["frames_total"] == expected_frames
    assert call_log[1]["frames_ok"] == expected_frames
    assert compiled_outs == eager_outs
    # _eager_prefill_only must leave zero residue on the model instance.
    assert "_prefill" not in model.__dict__

    # Verify StaticCache prefill budget (8192) + <=256 cap keeps bs=32 StaticCache VRAM at ~78-82 GB on H200.
    auto_gen = LocalInklingGenerator(model, tok, batch_size=32, temperature=0.0, compile_decode_mode="default")
    assert auto_gen._resolve_prefill_chunk_size(32, 2048, static_compile=True) == 256
    assert auto_gen._resolve_prefill_chunk_size(32, 320, static_compile=True) == 256
    assert auto_gen._resolve_prefill_chunk_size(16, 2048, static_compile=True) == 256
    assert auto_gen._resolve_prefill_chunk_size(64, 1536, static_compile=True) == 128


def test_model_supports_logits_to_keep_bare_and_merged_inkling2() -> None:
    """V4 Fix 2 regression: _unwrap_base_causal_lm must not unwrap PreTrainedModel.base_model on bare or
    merge_and_unload() Inkling2Loop models, so _model_supports_logits_to_keep() returns True."""
    bare_causal = _make_tiny_inkling2_loop(seed=29)
    assert _unwrap_base_causal_lm(bare_causal) is bare_causal
    assert _model_supports_logits_to_keep(bare_causal) is True
    assert _cache_kwarg_name(bare_causal) == "cache"

    vlm_cfg = Inkling2LoopConfig(
        text_config=bare_causal.config,
        vision_config={
            "text_hidden_size": bare_causal.config.hidden_size,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
        },
    )
    bare_vlm = Inkling2LoopForConditionalGeneration(vlm_cfg).eval()
    assert _unwrap_base_causal_lm(bare_vlm) is bare_vlm
    assert _model_supports_logits_to_keep(bare_vlm) is True
    assert _cache_kwarg_name(bare_vlm) == "cache"

    peft_causal = get_peft_model(
        _make_tiny_inkling2_loop(seed=31),
        LoraConfig(r=2, lora_alpha=4, target_modules=["linear"], bias="none"),
    ).eval()
    assert _model_supports_logits_to_keep(peft_causal) is True
    assert _cache_kwarg_name(peft_causal) == "cache"

    merged_causal = maybe_merge_peft_adapter(peft_causal, merge_adapter=True)
    assert not isinstance(merged_causal, PeftModel)
    assert _unwrap_base_causal_lm(merged_causal) is merged_causal
    assert _model_supports_logits_to_keep(merged_causal) is True
    assert _cache_kwarg_name(merged_causal) == "cache"


def test_compacting_prefill_logits_copy_does_not_pin_full_sequence_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """V4 Fix 3 regression: prefill logits slicing uses copy=True so sub_logits/next_logits never share storage
    with full-sequence [pbs, pw, V] pf_out.logits tensors."""
    vocab_size = 64
    prompt_w = 16
    pf_storage_ptrs: list[int] = []
    pf_storage_nbytes: list[int] = []

    class _FullSeqLogitsStub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.config = PretrainedConfig(model_type="stub", use_cache=True)

        def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
            return {"input_ids": input_ids, **kwargs}

        # Intentionally omits logits_to_keep so full [pbs, pw, V] float32 logits are returned on CPU.
        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            use_cache: bool = True,
        ) -> Any:
            bsz, seq_len = input_ids.shape
            logits = torch.randn((bsz, seq_len, vocab_size), dtype=torch.float32, device=input_ids.device)
            if seq_len > 1:
                pf_storage_ptrs.append(int(logits.untyped_storage().data_ptr()))
                pf_storage_nbytes.append(int(logits.untyped_storage().nbytes()))
            kv = (torch.zeros((bsz, 1, seq_len, 4), dtype=torch.float32, device=input_ids.device),)
            return type("_Out", (), {"logits": logits, "past_key_values": (kv,)})()

    stub = _FullSeqLogitsStub().eval()
    assert _model_supports_logits_to_keep(stub) is False
    gen = LocalInklingGenerator(stub, _VarLenTokenizer(), batch_size=4, temperature=0.0, compact_finished=True)

    inp = torch.randint(10, 50, (4, prompt_w), dtype=torch.long)
    mask = torch.ones_like(inp)

    # 1. Micro-batched prefill path (eff_prefill_bs=2 < real_bs=4): inspect exact sub_logits tensors passed to torch.cat.
    cat_inputs: list[list[torch.Tensor]] = []
    orig_cat = torch.cat

    def _spy_cat(tensors: Any, dim: int = 0, **kwargs: Any) -> torch.Tensor:
        t_list = list(tensors)
        if t_list and t_list[0].ndim == 2 and t_list[0].shape == (2, vocab_size) and dim == 0:
            cat_inputs.append(t_list)
        return orig_cat(t_list, dim=dim, **kwargs)

    monkeypatch.setattr(torch, "cat", _spy_cat)
    pf_storage_ptrs.clear()
    pf_storage_nbytes.clear()
    with torch.inference_mode():
        gen._generate_with_row_compaction(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=1,
            do_sample=False,
            eos_id=EOS_ID,
            pad_id=PAD_ID,
            timer_proc=_GenerationTimingProcessor(sync_cuda=False),
            think_proc=None,
            eff_prefill_bs=2,
            trim_fn=lambda toks: (toks, False),
        )
    assert len(pf_storage_ptrs) == 2
    assert len(cat_inputs) == 1 and len(cat_inputs[0]) == 2
    for sub_t, pf_ptr, pf_nbytes in zip(cat_inputs[0], pf_storage_ptrs, pf_storage_nbytes, strict=True):
        assert int(sub_t.untyped_storage().data_ptr()) != pf_ptr
        assert int(sub_t.untyped_storage().nbytes()) == 2 * vocab_size * 4
        assert int(sub_t.untyped_storage().nbytes()) < pf_nbytes

    # 2. Single-batch prefill path (eff_prefill_bs == real_bs == 4): inspect next_logits received by timer_proc.
    seen_next_logits: list[torch.Tensor] = []

    class _SpyTimer(_GenerationTimingProcessor):
        def __call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor:
            seen_next_logits.append(scores)
            return super().__call__(input_ids, scores)

    pf_storage_ptrs.clear()
    pf_storage_nbytes.clear()
    with torch.inference_mode():
        gen._generate_with_row_compaction(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=1,
            do_sample=False,
            eos_id=EOS_ID,
            pad_id=PAD_ID,
            timer_proc=_SpyTimer(sync_cuda=False),
            think_proc=None,
            eff_prefill_bs=4,
            trim_fn=lambda toks: (toks, False),
        )
    assert len(pf_storage_ptrs) == 1
    assert len(seen_next_logits) == 1
    nl = seen_next_logits[0]
    assert int(nl.untyped_storage().data_ptr()) != pf_storage_ptrs[0]
    assert int(nl.untyped_storage().nbytes()) == 4 * vocab_size * 4
    assert int(nl.untyped_storage().nbytes()) < pf_storage_nbytes[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
