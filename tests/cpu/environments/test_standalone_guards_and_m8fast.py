"""Unit tests for unclosed-fence EOS mask, standalone Triton/SM120 guards, AST-stub retry, and M8-Fast merge."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, Inkling2LoopTextConfig

from halo.environments.tasks.kernelforge.standalone_guards import (
    SM120_SAFE_SHMEM_BYTES,
    detect_stub_or_missing_triton_launch,
    estimate_gemm_shmem_bytes,
    repair_standalone_triton3_and_shmem,
    run_single_ast_stub_retry,
)
from scripts.environments.inference import eval_kernelforge
from scripts.environments.inference.fast_inkling2_decode import (
    COMPILE_DECODE_MODES,
    UnclosedFenceEOSMaskProcessor,
    build_compile_decode_config,
    build_unclosed_fence_eos_processor,
    validate_compile_decode_mode,
)
from scripts.environments.preparation.merge_m8_fast import (
    build_m8_fast_checkpoint_streaming,
    classify_lora_module_name,
    map_adapter_module_to_base_tensor_key,
    merge_peft_model_m8_fast,
    restore_m8_fast_fp32_down_proj_from_checkpoint,
    stochastic_round_fp32_to_bf16,
    verify_m8_fast_checkpoint_dir,
)


class _FakeTokenizer:
    """Minimal deterministic tokenizer mimicking Inkling-2-Mini fence + EOS special IDs."""

    def __init__(self, *, split_backticks: bool = False) -> None:
        self.eos_token_id = 101
        self.unk_token_id = 0
        self._split = split_backticks
        self._vocab = {
            "<unk>": 0,
            "code": 10,
            "grid": 11,
            "=": 12,
            "lambda": 13,
            "python": 14,
            "\n": 15,
            "<|content_text|>": 100,
            "<|content_model_end_sampling|>": 101,
            "<|end_message|>": 102,
            "<|endoftext|>": 103,
        }
        if split_backticks:
            self._vocab["`"] = 50
        else:
            self._vocab["```"] = 51
            self._vocab[" ```"] = 52
        self._inv = {v: k for k, v in self._vocab.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._inv.get(int(i), "") for i in ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        if self._split and text == "```":
            return [50, 50, 50]
        return [10]


# ---------------------------------------------------------------------------
# 1. Unclosed-Fence EOS Logit Mask & Compile Decode Mode Verification
# ---------------------------------------------------------------------------


def test_unclosed_fence_factory_opt_in_zero_drift() -> None:
    tok = _FakeTokenizer()
    proc_off = build_unclosed_fence_eos_processor(prompt_len=4, mask_eos_in_unclosed_fence=False, tokenizer=tok)
    assert proc_off is None
    proc_on = build_unclosed_fence_eos_processor(prompt_len=4, mask_eos_in_unclosed_fence=True, tokenizer=tok)
    assert isinstance(proc_on, UnclosedFenceEOSMaskProcessor)


def test_unclosed_fence_eos_mask_blocks_premature_grid_lambda_and_unmasks_on_close() -> None:
    tok = _FakeTokenizer()
    proc = UnclosedFenceEOSMaskProcessor(prompt_len=2, tokenizer=tok, max_new_tokens=64, release_margin_tokens=8)
    vocab = 128

    # Step 0: prompt only -> fence depth 0 -> EOS untouched
    ids = torch.tensor([[10, 10]], dtype=torch.long)
    scores = torch.ones((1, vocab), dtype=torch.float32)
    out0 = proc(ids, scores.clone())
    assert torch.equal(out0, scores)

    # Emit ``` python \n grid = lambda (forensic pattern: `grid = lambda<|end_message|>`)
    for tok_id in (51, 14, 15, 11, 12, 13):
        ids = torch.cat([ids, torch.tensor([[tok_id]], dtype=torch.long)], dim=1)
        out = proc(ids, scores.clone())
        assert out[0, 101].item() == -math.inf
        assert out[0, 102].item() == -math.inf
        assert out[0, 103].item() == -math.inf
        assert out[0, 10].item() == 1.0

    # Emit closing ``` -> fence depth 2 -> EOS completely unmasked!
    ids = torch.cat([ids, torch.tensor([[51]], dtype=torch.long)], dim=1)
    out_closed = proc(ids, scores.clone())
    assert torch.equal(out_closed, scores)


def test_unclosed_fence_eos_mask_batch_parity_content_text_reset_and_row_compaction() -> None:
    tok = _FakeTokenizer()
    proc = UnclosedFenceEOSMaskProcessor(prompt_len=1, tokenizer=tok, max_new_tokens=32, release_margin_tokens=4)
    scores = torch.zeros((2, 128), dtype=torch.float32)

    # Row 0 opens a fence in thinking, then receives <|content_text|> (resets parity to 0);
    # Row 1 opens a fence after <|content_text|> (parity stays 1).
    ids = torch.tensor(
        [
            [10, 51, 100, 11],
            [10, 100, 51, 11],
        ],
        dtype=torch.long,
    )
    out = proc(ids, scores.clone())
    assert out[0, 102].item() == 0.0
    assert out[1, 102].item() == -math.inf

    # Compact to keep only row 1; incremental next token preserves open-fence state.
    proc.select_rows(torch.tensor([1], dtype=torch.long))
    ids_compact = torch.cat([ids[1:2], torch.tensor([[12]], dtype=torch.long)], dim=1)
    out_next = proc(ids_compact, torch.zeros((1, 128), dtype=torch.float32))
    assert out_next[0, 102].item() == -math.inf
    assert out_next[0, 101].item() == -math.inf


def test_unclosed_fence_eos_mask_split_backticks_and_safety_release() -> None:
    tok = _FakeTokenizer(split_backticks=True)
    proc = UnclosedFenceEOSMaskProcessor(prompt_len=1, tokenizer=tok, max_new_tokens=10, release_margin_tokens=3)
    scores = torch.zeros((1, 128), dtype=torch.float32)

    # Three single backticks open a fence
    ids = torch.tensor([[10, 50, 50, 50, 11]], dtype=torch.long)
    out_open = proc(ids, scores.clone())
    assert out_open[0, 102].item() == -math.inf

    # Reaching max_new_tokens - release_margin_tokens (= 7 generated tokens) releases the mask
    ids_near_cap = torch.tensor([[10, 50, 50, 50, 11, 12, 13, 10]], dtype=torch.long)
    out_release = proc(ids_near_cap, scores.clone())
    assert torch.equal(out_release, scores)


def test_compile_decode_mode_supports_reduce_overhead() -> None:
    assert "reduce-overhead" in COMPILE_DECODE_MODES
    assert validate_compile_decode_mode("reduce-overhead") == "reduce-overhead"
    assert validate_compile_decode_mode(None) is None
    cfg = build_compile_decode_config("reduce-overhead")
    assert cfg is not None
    assert cfg.mode == "reduce-overhead"
    assert cfg.fullgraph is False
    with pytest.raises(ValueError, match="Unsupported compile decode mode"):
        validate_compile_decode_mode("bogus-mode")


# ---------------------------------------------------------------------------
# 2. AST-Stub Detection & Single Retry (<2 ms)
# ---------------------------------------------------------------------------

_VALID_TRITON_KERNEL = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x + y, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x, y):
        out = torch.empty_like(x)
        _add_kernel[(triton.cdiv(x.numel(), 128),)](x, y, out, x.numel(), BLOCK=128)
        return out
"""


def test_ast_stub_detection_catches_all_forensic_surrender_and_truncation_patterns() -> None:
    # 1. Premature EOS mid-line (`grid = lambda`)
    truncated_grid = """\
import torch, torch.nn as nn, triton, triton.language as tl
@triton.jit
def _k(x, out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(out + offs, tl.load(x + offs))
class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        grid = lambda
"""
    is_stub, reason = detect_stub_or_missing_triton_launch(truncated_grid)
    assert is_stub and reason.startswith("syntax_error")

    # 2. `class ModelNew(nn.Module): pass`
    stub_pass = """\
import torch, torch.nn as nn, triton, triton.language as tl
@triton.jit
def _k(x, out, BLOCK: tl.constexpr):
    tl.static_assert(True)
class ModelNew(nn.Module):
    pass
"""
    is_stub, reason = detect_stub_or_missing_triton_launch(stub_pass)
    assert is_stub and reason in ("triton_kernel_placeholder_stub", "missing_model_new_forward")

    # 3. `def forward(self, x, res): return x` (missing launch surrender)
    stub_return_x = """\
import torch, torch.nn as nn, triton, triton.language as tl
@triton.jit
def _k(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=offs < N, other=0.0), mask=offs < N)
class ModelNew(nn.Module):
    def forward(self, x, res):
        return x
"""
    is_stub, reason = detect_stub_or_missing_triton_launch(stub_return_x)
    assert is_stub and reason == "model_new_forward_stub"

    # 4. Valid kernel passes in < 2 ms (warm check)
    detect_stub_or_missing_triton_launch(_VALID_TRITON_KERNEL)
    t0 = time.perf_counter()
    is_stub_valid, reason_valid = detect_stub_or_missing_triton_launch(_VALID_TRITON_KERNEL)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert not is_stub_valid and reason_valid == ""
    assert elapsed_ms < 2.0


def test_run_single_ast_stub_retry_only_retries_flagged_rows() -> None:
    prompts = ["p0", "p1", "p2"]
    replies = [
        f"```python\n{_VALID_TRITON_KERNEL}\n```",
        "```python\nclass ModelNew:\n    def forward(self, x): return x\n```",
        "```python\nimport triton\ngrid = lambda",
    ]
    called_with: list[list[str]] = []

    def _regen(sub_prompts: list[str]) -> list[str]:
        called_with.append(list(sub_prompts))
        return [f"```python\n{_VALID_TRITON_KERNEL}\n```" for _ in sub_prompts]

    updated, stats = run_single_ast_stub_retry(
        prompts,
        replies,
        extract_code_fn=lambda s: s.replace("```python\n", "").replace("\n```", ""),
        regenerate_fn=_regen,
    )
    assert called_with == [["p1", "p2"]]
    assert stats["checked"] == 3
    assert stats["flagged"] == 2
    assert stats["retried"] == 2
    assert stats["recovered"] == 2
    assert updated[0] == replies[0]
    assert "_add_kernel" in updated[1] and "_add_kernel" in updated[2]


# ---------------------------------------------------------------------------
# 3. Deterministic Triton 3.x API / SSA & SM120 Shared-Memory Repairs
# ---------------------------------------------------------------------------


def test_repair_jit_float_method_preserves_host_pytorch_float() -> None:
    src = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _dual_norm_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).float()
    tl.store(out_ptr + offs, x, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        x = x.contiguous().float()
        out = torch.empty_like(x)
        _dual_norm_kernel[(1,)](x, out, x.numel(), BLOCK=128)
        return out
"""
    repaired, tags = repair_standalone_triton3_and_shmem(src, target_arch="SM120")
    assert "jit_float_to_f32(1)" in tags
    assert ".to(tl.float32)" in repaired
    # Host PyTorch `.float()` must remain untouched!
    assert "x = x.contiguous().float()" in repaired


def test_repair_static_range_non_constexpr_and_preserve_constexpr() -> None:
    src = """\
import triton
import triton.language as tl

@triton.jit
def _shortconv_bad(x_ptr, out_ptr, K, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(K):
        acc += tl.load(x_ptr + k + tl.arange(0, BLOCK))
    tl.store(out_ptr + tl.arange(0, BLOCK), acc)

@triton.jit
def _shortconv_good(x_ptr, out_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(K):
        acc += tl.load(x_ptr + k + tl.arange(0, BLOCK))
    tl.store(out_ptr + tl.arange(0, BLOCK), acc)
"""
    repaired, tags = repair_standalone_triton3_and_shmem(src, target_arch="SM120")
    assert "static_range_to_range(1)" in tags
    assert "for k in range(K):" in repaired
    assert "for k in tl.static_range(K):" in repaired


def test_repair_tl_log1p_to_tl_log_one_plus_x() -> None:
    src = """\
import triton
import triton.language as tl

@triton.jit
def _log1p_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.log1p(x)
    z = tl.math.log1p(x * 2.0)
    tl.store(out_ptr + offs, y + z)
"""
    repaired, tags = repair_standalone_triton3_and_shmem(src, target_arch="SM120")
    assert "tl_log1p_to_log(2)" in tags
    assert "tl.log1p" not in repaired
    assert "tl.log(1.0 + x)" in repaired
    assert "tl.log(1.0 + x * 2.0)" in repaired


def test_repair_triton3_ssa_scalar_to_tensor_loop_carried_online_softmax_ce() -> None:
    # Exact forensic failure pattern from `dag_online_temperature_softmax_ce_label_smooth_s302638`
    src = """\
import triton
import triton.language as tl

@triton.jit
def _fused_ce_kernel(logits_ptr, targets_ptr, bias_ptr, out_ptr, M, V, temperature, label_smoothing, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    if row < M:
        base = row.to(tl.int64) * V
        m = -float('inf')
        s = 0.0
        for start in range(0, V, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(logits_ptr + base + offs, mask=mask, other=-float('inf')).to(tl.float32)
            b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            z = tl.where(mask, (x + b) / temperature, -float('inf'))
            chunk_max = tl.max(z, axis=0)
            new_m = tl.maximum(m, chunk_max)
            s = s * tl.exp(m - new_m) + tl.sum(tl.exp(z - new_m), axis=0)
            m = new_m
        lse = m + tl.log(s)
        sum_log_p = 0.0
        target = tl.load(targets_ptr + row)
        target_z = 0.0
        for start in range(0, V, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(logits_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            z = (x + b) / temperature
            log_p = z - lse
            sum_log_p += tl.sum(tl.where(mask, log_p, 0.0), axis=0)
            target_z = tl.where(offs == target, z, target_z)
        target_log_p = tl.sum(target_z, axis=0) - lse
        tl.store(out_ptr + row, -target_log_p)
"""
    repaired, tags = repair_standalone_triton3_and_shmem(src, target_arch="SM120")
    assert "ssa_loop_scalar_to_tensor(1)" in tags
    assert "target_z = tl.zeros((BLOCK_V,), dtype=tl.float32)" in repaired
    # Scalar loop-carried vars (`m`, `s`, `sum_log_p`) MUST remain untouched!
    assert "m = -float('inf')" in repaired
    assert "s = 0.0" in repaired
    assert "sum_log_p = 0.0" in repaired


def test_repair_sm120_shmem_cliff_clamps_hardcoded_and_autotune_configs_and_skips_sm100() -> None:
    # Exact forensic SM120 OutOfResources failure (196,608 B > 101,376 B hardware limit)
    src_hardcoded = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _dual_proj_kernel(x_ptr, wg_ptr, wu_ptr, out_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        x = tl.load(x_ptr)
        wg = tl.load(wg_ptr)
        wu = tl.load(wu_ptr)
        acc_g = tl.dot(x, wg, acc_g, input_precision='ieee')
        acc_u = tl.dot(x, wu, acc_u, input_precision='ieee')
    tl.store(out_ptr, acc_g * acc_u)

class ModelNew(nn.Module):
    def forward(self, x):
        M, K = x.shape
        N = 2048
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 64
        _dual_proj_kernel[(1, 1)](x, x, x, out, M, N, K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=8, num_stages=3)
        return out
"""
    assert estimate_gemm_shmem_bytes(128, 128, 64, 3, elem_bytes=4, n_b_tiles=2) == 196_608
    repaired_sm120, tags_sm120 = repair_standalone_triton3_and_shmem(src_hardcoded, target_arch="SM120")
    assert any("sm120_shmem_launch_clamp(128x128x64,s3->128x128x32,s2)" in t for t in tags_sm120)
    assert "num_stages=2" in repaired_sm120
    assert "(128, 128, 32)" in repaired_sm120
    assert estimate_gemm_shmem_bytes(128, 128, 32, 2, elem_bytes=4, n_b_tiles=2) <= SM120_SAFE_SHMEM_BYTES

    # On SM100 (228 KB shmem), the same kernel must remain untouched!
    repaired_sm100, tags_sm100 = repair_standalone_triton3_and_shmem(src_hardcoded, target_arch="SM100")
    assert tags_sm100 == []
    assert repaired_sm100 == src_hardcoded

    # Autotune + tl.Config -> triton.Config + SM120 clamp
    src_autotune = """\
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        tl.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 64}, num_warps=8, num_stages=3),
        tl.Config({'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 64}, num_warps=8, num_stages=3),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def _k(a, b1, b2, c, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    g = tl.dot(a, b1, input_precision='ieee')
    u = tl.dot(a, b2, input_precision='ieee')
    tl.store(c, g + u)
"""
    rep_at, tags_at = repair_standalone_triton3_and_shmem(src_autotune, target_arch="SM120")
    assert "tl_config_to_triton_config(2)" in tags_at
    assert any("sm120_shmem_autotune_clamp" in t for t in tags_at)
    assert "tl.Config" not in rep_at
    assert "triton.Config" in rep_at
    assert "num_stages=3" not in rep_at


# ---------------------------------------------------------------------------
# 4. M8-Fast Merger: Fair Cast SR + FP32 Loop Gates + Streaming Checkpoint
# ---------------------------------------------------------------------------


def test_fair_cast_stochastic_rounding_unbiased_deterministic_and_edge_safe() -> None:
    # Unbiasedness test on a sub-ULP BF16 update (`1.0 + 0.001` lies between BF16 1.0 and 1.0078125)
    target_val = 1.0 + 0.001
    x = torch.full((20_000,), target_val, dtype=torch.float32)
    g1 = torch.Generator(device="cpu").manual_seed(42)
    g2 = torch.Generator(device="cpu").manual_seed(42)
    sr1 = stochastic_round_fp32_to_bf16(x, generator=g1)
    sr2 = stochastic_round_fp32_to_bf16(x, generator=g2)
    assert sr1.dtype == torch.bfloat16
    assert torch.equal(sr1, sr2)
    # RTN rounds all 20k elements to 1.0 (bias = -0.001); SR mean matches target_val closely!
    assert abs(float(sr1.float().mean().item()) - target_val) < 2e-4
    assert float(x.to(torch.bfloat16).float().mean().item()) == 1.0

    # Edge cases: +0.0, -0.0, finite overflow clamp, +inf, -inf, NaN
    edge = torch.tensor([0.0, -0.0, 3.4e38, -3.4e38, float("inf"), float("-inf"), float("nan")], dtype=torch.float32)
    out = stochastic_round_fp32_to_bf16(edge, generator=torch.Generator(device="cpu").manual_seed(7))
    # Signed zero bit preservation
    out_bits = out.float().view(torch.int32)
    assert int(out_bits[0].item()) == 0
    assert (int(out_bits[1].item()) & 0x80000000) != 0 and float(out[1].item()) == 0.0
    # Finite overflow clamped (never inf/NaN)
    assert torch.isfinite(out[2]) and torch.isfinite(out[3])
    # Non-finite preserved
    assert torch.isinf(out[4]) and float(out[4].item()) > 0
    assert torch.isinf(out[5]) and float(out[5].item()) < 0
    assert torch.isnan(out[6])


class _ToyMessageGate(nn.Module):
    def __init__(self, hidden: int = 16, rank: int = 8) -> None:
        super().__init__()
        self.down_proj = nn.Linear(2 * hidden, rank, bias=False, dtype=torch.bfloat16)
        self.forget_gate_proj = nn.Linear(rank, hidden, bias=False, dtype=torch.float32)
        self.message_gate_proj = nn.Linear(rank, hidden, bias=False, dtype=torch.float32)


class _ToySelfAttn(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Module()
        self.q_proj.linear = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)


class _ToyInklingLayer(nn.Module):
    def __init__(self, hidden: int = 16, rank: int = 8) -> None:
        super().__init__()
        self.self_attn = _ToySelfAttn(hidden)
        self.q_message_gate = _ToyMessageGate(hidden, rank)


class _ToyInklingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ToyInklingLayer()])


def test_merge_peft_model_m8_fast_upcasts_down_proj_and_unloads_wrappers() -> None:
    torch.manual_seed(0)
    base = _ToyInklingModel()
    cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["linear", "down_proj", "forget_gate_proj", "message_gate_proj"],
    )
    peft_model = get_peft_model(base, cfg)

    # Set non-zero tiny sub-ULP LoRA weights to verify exact FP32 on down_proj + Fair Cast SR on self_attn
    expected_fp32: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, mod in peft_model.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and len(mod.lora_A) > 0:
                nn.init.normal_(mod.lora_A["default"].weight, std=0.05)
                nn.init.normal_(mod.lora_B["default"].weight, std=0.02)
                delta = (mod.lora_B["default"].weight.float() @ mod.lora_A["default"].weight.float()) * float(
                    mod.scaling["default"]
                )
                expected_fp32[name] = mod.get_base_layer().weight.detach().float() + delta

    merged, stats = merge_peft_model_m8_fast(peft_model, mode="m8_fast", sr_seed=42)
    assert isinstance(merged, _ToyInklingModel)
    layer0 = merged.layers[0]
    # Zero PEFT wrappers remain!
    assert type(layer0.q_message_gate.down_proj) is nn.Linear
    assert type(layer0.self_attn.q_proj.linear) is nn.Linear
    # Exact FP32 on all 3 loop-gate projections (2 native + 1 upcast down_proj)
    assert layer0.q_message_gate.down_proj.weight.dtype == torch.float32
    assert layer0.q_message_gate.forget_gate_proj.weight.dtype == torch.float32
    assert layer0.q_message_gate.message_gate_proj.weight.dtype == torch.float32
    assert layer0.self_attn.q_proj.linear.weight.dtype == torch.bfloat16

    for name, exp in expected_fp32.items():
        if name.endswith("down_proj"):
            assert torch.equal(layer0.q_message_gate.down_proj.weight, exp)
        elif name.endswith("forget_gate_proj"):
            assert torch.equal(layer0.q_message_gate.forget_gate_proj.weight, exp)
        elif name.endswith("message_gate_proj"):
            assert torch.equal(layer0.q_message_gate.message_gate_proj.weight, exp)

    assert stats["upcast_down_proj_fp32"] == 1
    assert stats["native_fp32_loop_gates"] == 2
    assert stats["sr_bf16_modules"] == 1
    assert stats["down_proj_vram_delta_bytes"] == layer0.q_message_gate.down_proj.weight.numel() * 2


def test_streaming_m8_fast_checkpoint_build_verify_and_hf_autocausallm_load(tmp_path: Path) -> None:
    # 1. Verify raw ThinkingMachines key mapping + bucket classification
    raw_keys = {
        "model.llm.layers.6.attn.wq_du.weight",
        "model.llm.layers.6.attn.gate_attn.weight",
        "model.llm.layers.6.controllers.attn.down_weight",
        "model.llm.layers.6.controllers.attn.forget_weight",
        "model.llm.layers.6.controllers.attn.gain_weight",
    }
    assert (
        map_adapter_module_to_base_tensor_key(
            "base_model.model.model.language_model.layers.6.self_attn.q_proj.linear", raw_keys
        )
        == "model.llm.layers.6.attn.wq_du.weight"
    )
    assert (
        map_adapter_module_to_base_tensor_key(
            "base_model.model.model.language_model.layers.6.q_message_gate.down_proj", raw_keys
        )
        == "model.llm.layers.6.controllers.attn.down_weight"
    )
    assert classify_lora_module_name("layers.6.q_message_gate.down_proj") == "message_gate_down"
    assert classify_lora_module_name("layers.6.q_message_gate.forget_gate_proj") == "forget_gate_proj"
    assert classify_lora_module_name("layers.6.q_message_gate.message_gate_proj") == "message_gate_proj"
    assert classify_lora_module_name("layers.6.self_attn.o_proj.gate_proj") == "self_attn"

    # 2. Build tiny real Inkling2LoopTextConfig base model, save, create LoRA adapter, stream-merge M8-Fast, reload!
    tiny_cfg = Inkling2LoopTextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        swa_head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=2,
        d_rel=4,
        rel_extent=16,
        local_layer_ids=[0, 1],
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_shared_experts=0,
        n_layers_per_attn_res_block=1,
        loop_num_passes=2,
        loop_layer_index_start=1,
        loop_layer_index_end=2,
        loop_gate_rank=8,
        dtype="bfloat16",
    )
    base_dir = tmp_path / "base"
    adapter_dir = tmp_path / "adapter"
    out_dir = tmp_path / "merged_m8fast"
    base_model = AutoModelForCausalLM.from_config(tiny_cfg).to(dtype=torch.bfloat16)
    # Keep native fp32 forget/message gates just like Inkling-2-Mini
    for name, mod in base_model.named_modules():
        if classify_lora_module_name(name) in ("forget_gate_proj", "message_gate_proj") and hasattr(mod, "weight"):
            mod.weight = nn.Parameter(mod.weight.detach().float(), requires_grad=False)
    base_model.save_pretrained(base_dir)

    # Create a valid PEFT adapter targeting self_attn + message_gate.{down,forget,message}
    sd = base_model.state_dict()
    adapter_tensors: dict[str, torch.Tensor] = {}
    rank = 4
    torch.manual_seed(123)
    for key, tensor in sd.items():
        if not key.endswith(".weight"):
            continue
        mod_path = key[: -len(".weight")]
        bucket = classify_lora_module_name(mod_path)
        if bucket in ("message_gate_down", "forget_gate_proj", "message_gate_proj") or (
            ".self_attn." in mod_path and (mod_path.endswith(".linear") or mod_path.endswith(".gate_proj"))
        ):
            out_f, in_f = tensor.shape
            adapter_tensors[f"base_model.model.{mod_path}.lora_A.weight"] = (
                torch.randn(rank, in_f, dtype=torch.bfloat16) * 0.05
            )
            adapter_tensors[f"base_model.model.{mod_path}.lora_B.weight"] = (
                torch.randn(out_f, rank, dtype=torch.bfloat16) * 0.05
            )

    adapter_dir.mkdir(parents=True, exist_ok=True)
    save_file(adapter_tensors, str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": 8, "fan_in_fan_out": False, "use_rslora": False}),
        encoding="utf-8",
    )

    meta = build_m8_fast_checkpoint_streaming(base_dir, adapter_dir, out_dir, mode="m8_fast", sr_seed=42)
    assert meta["adapter_sconv_count"] == 0
    assert meta["nan_inf_count"] == 0
    assert meta["down_proj_fp32_count"] == 4  # 1 looped layer * 4 message gates (q,k,v,mlp)
    assert meta["native_loop_gates_fp32_count"] == 8  # 1 looped layer * 4 * 2
    assert meta["down_proj_delta_bytes_vs_bf16"] == meta["down_proj_fp32_params"] * 2

    ver = verify_m8_fast_checkpoint_dir(out_dir, check_tensor_finite=True)
    assert ver["nan_inf_tensors"] == []
    assert ver["down_proj_fp32_count"] == 4
    assert ver["total_loop_gates_fp32_count"] == 12

    # Clean HuggingFace AutoModelForCausalLM.from_pretrained load on CPU + M8-Fast F32 restoration!
    reloaded = AutoModelForCausalLM.from_pretrained(out_dir, dtype=torch.bfloat16)
    n_restored = restore_m8_fast_fp32_down_proj_from_checkpoint(reloaded, out_dir)
    assert n_restored == 4
    down_weights = [p for n, p in reloaded.named_parameters() if "_message_gate.down_proj.weight" in n]
    assert len(down_weights) == 4
    assert all(p.dtype == torch.float32 for p in down_weights)


# ---------------------------------------------------------------------------
# 5. Eval Runner CLI Flags & Opt-In Guard Wiring
# ---------------------------------------------------------------------------


def test_eval_kernelforge_cli_flags_default_off_and_opt_in_wire() -> None:
    args_default = eval_kernelforge.parse_args(["--dataset", "dummy.jsonl", "--mode", "oneshot", "--model", "m"])
    assert args_default.unclosed_fence_eos_mask is False
    assert args_default.ast_stub_retry is False
    assert args_default.standalone_triton_guards is False
    assert args_default.merge_mode == "rtn"
    assert args_default.sr_seed == 42

    args_on = eval_kernelforge.parse_args(
        [
            "--dataset",
            "dummy.jsonl",
            "--mode",
            "oneshot",
            "--model",
            "m",
            "--unclosed-fence-eos-mask",
            "--ast-stub-retry",
            "--standalone-triton-guards",
            "--guards_target_arch",
            "SM120",
            "--merge_mode",
            "m8_fast",
            "--sr_seed",
            "123",
            "--compile-decode-mode",
            "reduce-overhead",
        ]
    )
    assert args_on.unclosed_fence_eos_mask is True
    assert args_on.ast_stub_retry is True
    assert args_on.standalone_triton_guards is True
    assert args_on.guards_target_arch == "SM120"
    assert args_on.merge_mode == "m8_fast"
    assert args_on.sr_seed == 123
    assert args_on.compile_decode == "reduce-overhead"


def test_eval_prescriber_coder_mode_runs_ast_stub_retry_and_triton_guards() -> None:
    seen_codes: list[str] = []

    class _FakeEnv:
        target_arch = "SM100"
        solve_speedup_threshold = 1.0
        system_prompt = ""

        def verify_source_for_spec(self, spec: dict[str, Any], code: str) -> dict[str, Any]:
            seen_codes.append(code)
            has_bad_float = ").float()" in code
            return {
                "ast_passed": not has_bad_float,
                "correctness_passed": not has_bad_float,
                "n_spills": 0,
            }

        def _compute_breakdown_from_result(self, spec: dict[str, Any], ver: dict[str, Any]) -> dict[str, Any]:
            ok = bool(ver.get("correctness_passed"))
            return {
                "reward": 1.5 if ok else -1.0,
                "fast_1_0": ok,
                "fast_1_2": ok,
                "fast_1_5": False,
                "speedup_vs_compile": 1.25 if ok else 0.0,
            }

    row = {
        "id": "prob_0",
        "family": "l2_tile_reuse",
        "answer": {
            "problem_id": "prob_0",
            "family": "l2_tile_reuse",
            "reference_code": "class Model:\n    pass",
            "input_shapes": [],
        },
    }
    bad_float_kernel = _VALID_TRITON_KERNEL.replace(
        "tl.load(x_ptr + offs, mask=mask, other=0.0)",
        "tl.load(x_ptr + offs, mask=mask, other=0.0).float()",
    )
    call_idx = {"n": 0}

    def _gen(prompts: list[str]) -> list[str]:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            # First call returns a stub surrender!
            return ["```python\nclass ModelNew:\n    def forward(self, x, y): return x\n```" for _ in prompts]
        # Single retry returns a kernel with `.float()` inside `@triton.jit` (repaired by standalone guard!)
        return [f"```python\n{bad_float_kernel}\n```" for _ in prompts]

    summary, _records = eval_kernelforge.evaluate_prescriber_coder_mode(
        _FakeEnv(),  # type: ignore[arg-type]
        [row],
        mode="oneshot",
        num_plans=0,
        generate_fn=_gen,
        seed=42,
        ast_stub_retry=True,
        standalone_triton_guards=True,
        guards_target_arch="SM120",
    )
    assert call_idx["n"] == 2
    assert summary["correctness_rate"] == 1.0
    assert summary["ast_stub_retry_stats"]["recovered"] == 1
    assert summary["standalone_triton_guards_stats"]["candidates_repaired"] == 1
    assert len(seen_codes) == 1
    assert ".to(tl.float32)" in seen_codes[0]


def test_unclosed_fence_eos_mask_never_creates_all_neg_inf_row_after_forced_transition() -> None:
    """Regression: fence inside thinking + ThinkCapTransitionProcessor forcing <|end_message|> must never produce all -inf."""
    end_msg_id = 12
    fence_id = 5
    ct_id = 13
    proc = UnclosedFenceEOSMaskProcessor(
        prompt_len=2,
        fence_token_ids=(fence_id,),
        eos_token_ids=(end_msg_id,),
        content_text_id=ct_id,
        max_new_tokens=64,
    )
    # Row 0 opened a fence inside thinking (before <|content_text|>); Row 1 also opened a fence.
    input_ids = torch.tensor([[1, 2, fence_id, 7], [1, 2, fence_id, 8]], dtype=torch.long)
    # Row 0: upstream ThinkCapTransitionProcessor forced ONLY end_msg_id finite (0.0), all other logits -inf.
    # Row 1: normal logits where other tokens remain finite -> end_msg_id should still be masked.
    scores = torch.full((2, 20), float("-inf"), dtype=torch.float32)
    scores[0, end_msg_id] = 0.0
    scores[1, :] = 1.0

    out = proc(input_ids, scores)
    # Row 0 MUST preserve finite end_msg_id (zero chance of softmax -> NaN -> CUDA multinomial assert!)
    assert torch.isfinite(out[0]).any()
    assert out[0, end_msg_id] == 0.0
    probs0 = torch.softmax(out[0], dim=-1)
    assert torch.isfinite(probs0).all()
    assert float(probs0[end_msg_id]) == 1.0
    # Row 1 still masks end_msg_id normally because other logits are finite.
    assert out[1, end_msg_id] == float("-inf")
    assert torch.isfinite(out[1, 3])


def test_m8_fast_and_sparse_expert_sr_cpu_generator_determinism_and_device_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify bit-exact SR determinism across repeated calls and CPU-generator noise transfer."""
    from halo.environments.tasks.kernelforge.sparse_expert_lora import (  # noqa: PLC0415
        _stochastic_round_fp32_to_bf16 as sparse_sr,
    )
    from scripts.environments.preparation.merge_m8_fast import (  # noqa: PLC0415
        keyed_stochastic_round_fp32_to_bf16,
        make_cpu_sr_generator,
    )

    torch.manual_seed(99)
    x = torch.randn(32, 64, dtype=torch.float32) * 0.25

    # 1. Keyed THM-H10 splitmix1 SR is 100% bit-identical across calls.
    k1 = keyed_stochastic_round_fp32_to_bf16(x, seed=42, depth=6, stream=0)
    k2 = keyed_stochastic_round_fp32_to_bf16(x, seed=42, depth=6, stream=0)
    assert torch.equal(k1, k2)

    # 2. CPU-generator stateful SR is 100% bit-identical across calls and draws strictly on CPU generator.device.
    seen_devices: list[torch.device] = []
    real_randint = torch.randint

    def _spy_randint(*args: Any, **kwargs: Any) -> torch.Tensor:
        seen_devices.append(torch.device(kwargs["device"]))
        return real_randint(*args, **kwargs)

    monkeypatch.setattr(torch, "randint", _spy_randint)
    c1 = stochastic_round_fp32_to_bf16(x, generator=make_cpu_sr_generator(1234))
    c2 = stochastic_round_fp32_to_bf16(x, generator=make_cpu_sr_generator(1234))
    assert torch.equal(c1, c2)
    assert len(seen_devices) == 2 and all(d.type == "cpu" for d in seen_devices)

    # 3. Sparse Expert LoRA SR also draws deterministically on CPU generator.device.
    seen_devices.clear()
    s1 = sparse_sr(x, generator=make_cpu_sr_generator(5678))
    s2 = sparse_sr(x, generator=make_cpu_sr_generator(5678))
    assert torch.equal(s1, s2)
    assert len(seen_devices) == 2 and all(d.type == "cpu" for d in seen_devices)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
