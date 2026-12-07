"""Comprehensive unit tests for Zero-Training Systems & Pre-Gate v2 upgrades."""

from __future__ import annotations

import ast
import math
from typing import Any

import pytest
import torch

from halo.environments.tasks.kernelforge.hardware_diagnoser import (
    diagnose_kernel_deterministic,
    inspect_triton_ast,
)
from halo.environments.tasks.kernelforge.search_space import (
    compute_roofline_reward,
    validate_kernel_ast,
)
from halo.environments.tasks.kernelforge.triton_lowering_utils import (
    apply_function_patch,
    build_nan_planted_probe_spec,
    check_nan_planted_output,
    lint_and_repair_triton3,
    plant_nan_padding,
)
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    EvaluationResult,
    LocalInklingCandidateGenerator,
    _extract_zygote_telemetry,
)
from scripts.environments.inference.local_hf_generator import (
    LocalInklingGenerator,
    ThinkCapTransitionProcessor,
)

# ---------------------------------------------------------------------------
# (A) ThinkCapTransitionProcessor & LocalInklingGenerator tests
# ---------------------------------------------------------------------------


class _MiniTokenizer:
    """Minimal deterministic tokenizer for testing ThinkCap code-fence and >8192 prompt length."""

    eos_token_id = 2
    pad_token_id = 0
    padding_side = "left"
    chat_template = None

    _SPECIAL = {
        "<|end_message|>": [10],
        "<|message_model|>": [11],
        "<|content_text|>": [12],
        "```python\n": [20, 21, 22],
    }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._SPECIAL:
            return list(self._SPECIAL[text])
        return [30 + (i % 50) for i, _ in enumerate(text.split())]

    def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
        rev = {10: "<|end_message|>", 11: "<|message_model|>", 12: "<|content_text|>", 20: "```", 21: "python", 22: "\n"}
        seq = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return "".join(rev.get(int(t), f"t{int(t)} ") for t in seq)

    def __call__(
        self,
        texts: list[str],
        *,
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 8192,
    ) -> dict[str, torch.Tensor]:
        self.last_max_length = max_length
        encoded = [self.encode(t) for t in texts]
        if truncation:
            encoded = [e[:max_length] for e in encoded]
        width = max(len(e) for e in encoded)
        padded = [[self.pad_token_id] * (width - len(e)) + e for e in encoded]
        mask = [[0] * (width - len(e)) + [1] * len(e) for e in encoded]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


def _greedy_step_loop(
    prompt: torch.Tensor,
    processor: ThinkCapTransitionProcessor,
    preferred_tokens: list[int],
    vocab_size: int = 64,
) -> torch.Tensor:
    ids = prompt.clone()
    for pref in preferred_tokens:
        scores = torch.full((ids.shape[0], vocab_size), -1.0)
        scores[:, pref] = 5.0
        out_scores = processor(ids, scores)
        next_tok = out_scores.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_tok], dim=1)
    return ids


def test_think_cap_force_python_code_fence_and_backwards_compat() -> None:
    prompt = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]], dtype=torch.long)
    # Row 0 stays in reasoning; Row 1 already emitted <|content_text|> before think_cap.
    base_trans = [10, 11, 12]
    fence_ids = [20, 21, 22]

    # Default force_python_code_fence=False preserves legacy 3-token transition.
    proc_default = ThinkCapTransitionProcessor(
        prompt_len=4,
        think_cap=2,
        content_text_id=12,
        transition_ids=base_trans,
        end_msg_id=10,
        eos_token_id=2,
    )
    assert proc_default.transition_ids == (10, 11, 12)
    assert proc_default.force_python_code_fence is False

    # Enabled with code_fence_ids forces <|end_message|><|message_model|><|content_text|>```python\n
    proc_fence = ThinkCapTransitionProcessor(
        prompt_len=4,
        think_cap=2,
        content_text_id=12,
        transition_ids=base_trans,
        end_msg_id=10,
        eos_token_id=2,
        force_python_code_fence=True,
        code_fence_ids=fence_ids,
    )
    assert proc_fence.transition_ids == (10, 11, 12, 20, 21, 22)

    # Simulate step-by-step where row 1 emits content_text at gen_len=1, row 0 stays in reasoning (tok 31).
    ids = prompt.clone()
    # Step 0: both emit tok 31
    scores = torch.full((2, 64), -1.0)
    scores[:, 31] = 5.0
    ids = torch.cat([ids, proc_fence(ids, scores).argmax(dim=-1, keepdim=True)], dim=1)
    # Step 1: row 0 emits 31, row 1 emits content_text (12)
    scores = torch.full((2, 64), -1.0)
    scores[0, 31] = 5.0
    scores[1, 12] = 5.0
    ids = torch.cat([ids, proc_fence(ids, scores).argmax(dim=-1, keepdim=True)], dim=1)
    # Steps 2..8 (6 forced steps + 1 free step): model prefers tok 40 everywhere
    ids = _greedy_step_loop(ids, proc_fence, [40] * 7)

    row0_gen = ids[0, 4:].tolist()
    row1_gen = ids[1, 4:].tolist()
    assert row0_gen == [31, 31, 10, 11, 12, 20, 21, 22, 40]
    assert row1_gen == [31, 12, 40, 40, 40, 40, 40, 40, 40]
    assert proc_fence.forced_rows() == [True, False]

    # If row just ended with <|end_message|> at think_cap, skips duplicate end_msg but still forces fence.
    tok = _MiniTokenizer()
    proc_tok = ThinkCapTransitionProcessor(
        prompt_len=4,
        think_cap=1,
        content_text_id=12,
        transition_ids=base_trans,
        end_msg_id=10,
        force_python_code_fence=True,
        tokenizer=tok,
    )
    ids2 = _greedy_step_loop(torch.tensor([[1, 2, 3, 4]]), proc_tok, [10, 40, 40, 40, 40, 40, 40])
    assert ids2[0, 4:].tolist() == [10, 11, 12, 20, 21, 22, 40]

    # Validation error when enabled without code_fence_ids or tokenizer.
    with pytest.raises(ValueError, match="requires code_fence_ids or tokenizer"):
        ThinkCapTransitionProcessor(
            prompt_len=4,
            think_cap=2,
            content_text_id=12,
            transition_ids=base_trans,
            force_python_code_fence=True,
        )


def test_local_inkling_generator_max_length_and_role_scoped_fence() -> None:
    tok = _MiniTokenizer()

    class _DummyModel:
        def __init__(self) -> None:
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.captured_processors: list[ThinkCapTransitionProcessor] = []
            self.captured_input_widths: list[int] = []

        def parameters(self):
            return iter([self.p])

        def eval(self):
            return self

        def train(self, mode: bool = True):
            return self

        def generate(self, *, input_ids: torch.Tensor, logits_processor=None, **kwargs: Any) -> torch.Tensor:
            self.captured_input_widths.append(int(input_ids.shape[1]))
            if logits_processor is not None:
                for proc in logits_processor:
                    if isinstance(proc, ThinkCapTransitionProcessor):
                        self.captured_processors.append(proc)
            # Emit 2 dummy tokens + eos
            suffix = torch.tensor([[31, 2]] * input_ids.shape[0], dtype=torch.long)
            return torch.cat([input_ids, suffix], dim=1)

    model = _DummyModel()
    gen = LocalInklingGenerator(
        model,
        tok,
        system_prompt="sys",
        batch_size=2,
        temperature=0.0,
        max_cache_len=14000,
        training_think_cap=True,
        force_python_code_fence=True,
        compact_finished=False,
    )
    # 9500-word F+B prompt must NOT truncate at legacy hardcoded 8192!
    long_coder_prompt = " ".join(["tok"] * 9500) + " TAIL_INSTRUCTION"
    prescriber_prompt = "[ROLE: PRESCRIBER] emit JSON plan"

    gen([long_coder_prompt, prescriber_prompt])
    assert tok.last_max_length == 14000
    assert max(model.captured_input_widths) > 9500

    # Verify coder gets forced code fence while prescriber stays JSON-safe (no code fence).
    trans_seqs = [p.transition_ids for p in model.captured_processors]
    assert (10, 11, 12, 20, 21, 22) in trans_seqs
    assert (10, 11, 12) in trans_seqs


# ---------------------------------------------------------------------------
# (B) hardware_diagnoser.py & search_space.py tests
# ---------------------------------------------------------------------------


def test_hardware_diagnoser_new_ast_and_wgmma_rules() -> None:
    bad_code = """
import torch
import triton
import triton.language as tl

GLOBAL_EPS = 1e-5
GOOD_CE: tl.constexpr = 16

@triton.jit
def bad_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < N, other=0.0)
    y = tl.load(y_ptr + offs, mask=offs < N, other=0.0)
    z = tl.logaddexp(x, y)
    z = tl.clamp(z, min=0.0)
    z = tl.math.rsqrt(z + GLOBAL_EPS) + GOOD_CE
    tl.store(out_ptr + offs, z, mask=offs < N)

class ModelNew(torch.nn.Module):
    def forward(self, x, y):
        out = torch.empty_like(x)
        bad_kernel[(1,)](x, y, out, x.numel(), BLOCK=128)
        return out
"""
    info = inspect_triton_ast(bad_code)
    assert "tl.logaddexp" in info["bad_triton3_apis"]
    assert "tl.math.rsqrt" in info["bad_triton3_apis"]
    assert any("tl.clamp" in c for c in info["bad_tl_clamp_calls"])
    assert info["non_constexpr_jit_globals"] == ["GLOBAL_EPS"]

    diag_fail = diagnose_kernel_deterministic(bad_code, {"passed": False, "error": "CompilationError"}, target_arch="SM100")
    assert "INVALID TRITON 3.x API" in diag_fail
    assert "INVALID 2-ARG `tl.clamp`" in diag_fail
    assert "NON-CONSTEXPR MODULE GLOBAL" in diag_fail

    # wgmma_count == 0 with uses_tl_dot on SM90/SM100 must fire; must NOT fire on SM89 or when wgmma > 0.
    dot_code = """
import torch
import triton
import triton.language as tl

@triton.jit
def mm_kernel(a_ptr, b_ptr, c_ptr, BLOCK_M: tl.constexpr):
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    acc = tl.dot(a, b)
    tl.store(c_ptr, acc)

class ModelNew(torch.nn.Module):
    def forward(self, a, b):
        c = torch.empty_like(a)
        mm_kernel[(1,)](a, b, c, BLOCK_M=64)
        return c
"""
    ev_no_wgmma = {
        "passed": True,
        "speedup": 0.95,
        "kernels_metadata": [
            {
                "n_regs": 96,
                "n_spills": 0,
                "shared_bytes": 16384,
                "occupancy": {"theoretical_occupancy": 0.5},
                "ptx": {"vec4_load_ratio": 1.0, "wgmma_count": 0, "mma_sync_count": 12},
            }
        ],
    }
    diag_sm100 = diagnose_kernel_deterministic(dot_code, ev_no_wgmma, target_arch="SM100")
    assert "MISSING TENSOR CORE WGMMA" in diag_sm100
    assert "wgmma=0" in diag_sm100

    diag_sm89 = diagnose_kernel_deterministic(dot_code, ev_no_wgmma, target_arch="SM89")
    assert "MISSING TENSOR CORE WGMMA" not in diag_sm89

    ev_has_wgmma = {
        "passed": True,
        "speedup": 1.25,
        "kernels_metadata": [
            {"n_regs": 96, "n_spills": 0, "ptx": {"vec4_load_ratio": 1.0, "wgmma_count": 8, "mma_sync_count": 0}}
        ],
    }
    diag_ok = diagnose_kernel_deterministic(dot_code, ev_has_wgmma, target_arch="SM90")
    assert "MISSING TENSOR CORE WGMMA" not in diag_ok
    assert "wgmma=8" in diag_ok


def test_validate_kernel_ast_catches_logaddexp_2arg_clamp_and_non_constexpr_globals() -> None:
    src_bad = """
import torch
import triton
import triton.language as tl

UNSAFE_SCALE = 0.5

@triton.jit
def k(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < N, other=0.0)
    y = tl.load(y_ptr + offs, mask=offs < N, other=0.0)
    z = tl.logaddexp(x, y)
    z = tl.clamp(z, min=0.0) * UNSAFE_SCALE
    tl.store(out_ptr + offs, z, mask=offs < N)

class ModelNew(torch.nn.Module):
    def forward(self, x, y):
        out = torch.empty_like(x)
        k[(1,)](x, y, out, x.numel(), BLOCK=128)
        return out
"""
    res = validate_kernel_ast(src_bad, target_arch="SM100")
    assert not res.passed
    joined = "\n".join(res.violations)
    assert "tl.logaddexp" in joined
    assert "tl.clamp" in joined
    assert "UNSAFE_SCALE" in joined

    # Valid 3-arg tl.clamp + tl.constexpr module global + shadowed local variable must pass cleanly!
    src_good = """
import torch
import triton
import triton.language as tl

GOOD_SCALE: tl.constexpr = 0.5
SHADOWED = 1.0

@triton.jit
def k(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    SHADOWED = 2.0
    x = tl.load(x_ptr + offs, mask=offs < N, other=0.0)
    z = tl.clamp(x, 0.0, 1.0) * GOOD_SCALE * SHADOWED
    tl.store(out_ptr + offs, z, mask=offs < N)

class ModelNew(torch.nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        k[(1,)](x, out, x.numel(), BLOCK=128)
        return out
"""
    res_good = validate_kernel_ast(src_good, target_arch="SM100")
    assert res_good.passed, f"Unexpected violations: {res_good.violations}"


def test_compute_roofline_reward_optional_ptx_shaping() -> None:
    base_kw = {
        "ast_passed": True,
        "correctness_passed": True,
        "candidate_ms": 0.16,
        "compile_ms": 0.20,
        "eager_ms": 1.0,
        "min_bytes_moved": 16 * 1024 * 1024,
        "flops": 64_000_000,
        "target_arch": "SM90",
        "uses_dot": True,
        "has_v4_ld": True,
    }
    # Default apply_ptx_shaping=False keeps legacy exact B_hw difference (0.10) regardless of wgmma/spill_penalty.
    r_leg_spill = compute_roofline_reward(n_spills=3, has_wgmma=False, has_mma_sync=True, **base_kw)
    r_leg_clean = compute_roofline_reward(n_spills=0, has_wgmma=True, has_mma_sync=False, **base_kw)
    assert r_leg_clean.reward - r_leg_spill.reward == pytest.approx(0.10, abs=1e-4)

    # Opt-in apply_ptx_shaping=True wires spill_penalty (-0.45) and wgmma_bonus (+0.08 vs -0.15).
    r_sh_spill_mma = compute_roofline_reward(
        n_spills=3, has_wgmma=False, has_mma_sync=True, apply_ptx_shaping=True, **base_kw
    )
    r_sh_clean_wgmma = compute_roofline_reward(
        n_spills=0, has_wgmma=True, has_mma_sync=False, apply_ptx_shaping=True, **base_kw
    )
    assert r_sh_clean_wgmma.reward == pytest.approx(r_leg_clean.reward + 0.08, abs=1e-4)
    assert r_sh_spill_mma.reward == pytest.approx(r_leg_spill.reward - 0.45 - 0.15, abs=1e-4)
    assert r_sh_spill_mma.reward > 0.0  # Passing kernels always stay strictly positive!


# ---------------------------------------------------------------------------
# (C) triton_lowering_utils.py tests
# ---------------------------------------------------------------------------


def test_lint_and_repair_triton3_full_pipeline() -> None:
    broken = """
import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        tl.Config({"BLOCK_M": 32, "BLOCK_N": 64, "num_warps": 4, "num_stages": 2}),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "num_warps": 8}, num_stages=3),
    ],
    key=["M", "N"],
)
@triton.jit
def fused_dot_kernel(a_ptr, b_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs = tl.arange(0, BLOCK_N)
    a = tl.load(a_ptr + offs, mask=offs < N, other=0.0)
    b = tl.load(b_ptr + offs, mask=offs < N, other=0.0)
    c = tl.dot(a, b)
    u = tl.math.expm1(a) + tl.math.log1p(tl.abs(b)) + tl.math.exp2(a) + tl.math.rsqrt(tl.abs(b) + 1.0)
    v = tl.logaddexp(u, b)
    w = tl.clamp(v, min=0.0)
    w2 = tl.clamp(w, max=10.0)
    w3 = tl.clamp(w2, 0.0, 5.0)
    tl.store(out_ptr + offs, w3 + c, mask=offs < N)

class ModelNew(torch.nn.Module):
    def forward(self, a, b):
        out = torch.empty_like(a)
        fused_dot_kernel[(1,)](a, b, out, a.shape[0], a.shape[1], BLOCK_M=64, BLOCK_N=64, num_warps=4)
        return out
"""
    repaired, repairs = lint_and_repair_triton3(broken, target_arch="SM100")
    assert repairs
    ast.parse(repaired)
    assert "tl.extra.cuda.libdevice.expm1" in repaired
    assert "tl.extra.cuda.libdevice.log1p" in repaired
    assert "tl.exp2(" in repaired and "tl.math.exp2" not in repaired
    assert "tl.rsqrt(" in repaired and "tl.math.rsqrt" not in repaired
    assert "tl.logaddexp" not in repaired
    assert "tl.maximum(" in repaired
    assert "tl.minimum(" in repaired
    assert "tl.clamp(w2, 0.0, 5.0)" in repaired  # Valid 3-arg clamp untouched!
    assert "tl.Config" not in repaired
    assert "BLOCK_M': 32" not in repaired and '"BLOCK_M": 32' not in repaired  # Pruned < 64!
    assert "BLOCK_M': 64" in repaired or '"BLOCK_M": 64' in repaired  # Kept >= 64!
    assert "num_warps=8" in repaired
    assert "BLOCK_M=64" not in repaired  # Stripped duplicate launch kwargs!
    assert "BLOCK_N=64" not in repaired
    assert "num_warps=4" not in repaired

    # Verify repaired code passes validate_kernel_ast cleanly!
    val = validate_kernel_ast(repaired, target_arch="SM100")
    assert val.passed, f"Repaired kernel failed AST validation: {val.violations}"

    # Verify numerical accuracy of the logaddexp rewrite formula for extreme values.
    a_val, b_val = 1000.0, 999.0
    formula_val = max(a_val, b_val) + math.log1p(math.exp(-abs(a_val - b_val)))
    expected_val = 1000.0 + math.log1p(math.exp(-1.0))
    assert formula_val == pytest.approx(expected_val, rel=1e-12)


def test_lint_and_repair_triton3_edge_cases() -> None:
    # Never prune all configs if every config has BLOCK_M < 64.
    all_small = """
import triton
import triton.language as tl

@triton.autotune(configs=[triton.Config({"BLOCK_M": 32})], key=["M"])
@triton.jit
def k(a, b, c, BLOCK_M: tl.constexpr):
    tl.store(c, tl.dot(tl.load(a), tl.load(b)))
"""
    repaired, repairs = lint_and_repair_triton3(all_small, target_arch="SM100")
    assert repaired == all_small
    assert repairs == []

    # Invalid syntax returns original unchanged without raising.
    bad_syn = "def broken(:"
    assert lint_and_repair_triton3(bad_syn) == (bad_syn, [])


def test_apply_function_patch_ast_splicing() -> None:
    parent = """# Important header comment
import torch
import triton
import triton.language as tl

@triton.autotune(configs=[triton.Config({"BLOCK": 128})], key=["N"])
@triton.jit
def my_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < N)
    tl.store(y_ptr + offs, x * 2.0, mask=offs < N)

def helper(n: int) -> int:
    return n + 1

class ModelNew(torch.nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        my_kernel[(1,)](x, y, x.numel())
        return y
"""
    # 1. Patch both kernel (without decorators -> preserves existing decorators!) and ModelNew.forward!
    patch = """
<<<EDIT_FUNC: my_kernel>>>
```python
def my_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < N, other=0.0)
    tl.store(y_ptr + offs, x * 3.0, mask=offs < N)
```
<<<END_EDIT>>>

<<<EDIT_FUNC: ModelNew.forward>>>
def forward(self, x):
    y = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), 128),)
    my_kernel[grid](x, y, x.numel())
    return y
<<<END_EDIT>>>
"""
    patched, applied = apply_function_patch(parent, patch)
    assert applied == ["my_kernel", "ModelNew.forward"]
    assert "# Important header comment" in patched
    assert "def helper(n: int) -> int:" in patched
    assert "@triton.autotune" in patched  # Preserved!
    assert "@triton.jit" in patched  # Preserved!
    assert "x * 3.0" in patched
    assert "triton.cdiv" in patched
    ast.parse(patched)

    # 2. Replacing decorators explicitly when replacement starts with '@'.
    patch_with_dec = """
<<<EDIT_FUNC: my_kernel>>>
@triton.jit
def my_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(y_ptr + offs, tl.load(x_ptr + offs), mask=offs < N)
<<<END_EDIT>>>
"""
    patched2, applied2 = apply_function_patch(parent, patch_with_dec)
    assert applied2 == ["my_kernel"]
    assert "@triton.autotune" not in patched2
    assert "@triton.jit" in patched2
    ast.parse(patched2)

    # 3. Missing target raises ValueError in strict mode and returns parent in non-strict mode.
    missing_patch = "<<<EDIT_FUNC: does_not_exist>>>\ndef does_not_exist(): pass\n<<<END_EDIT>>>"
    with pytest.raises(ValueError, match="not found"):
        apply_function_patch(parent, missing_patch, strict=True)
    unchanged, applied_none = apply_function_patch(parent, missing_patch, strict=False)
    assert unchanged == parent
    assert applied_none == []


def test_nan_planted_probe_spec_and_runtime_helpers() -> None:
    spec_ct = build_nan_planted_probe_spec({"x": (8, 50), "w": (50,)}, pad_elements=64, inner_dim_align=16)
    assert spec_ct.mode == "contiguous_tail"
    assert spec_ct.tensors[0].logical_shape == (8, 50)
    assert spec_ct.tensors[0].allocated_shape == (464,)  # 400 + 64 = 464 (already multiple of 16)
    assert "nan" in spec_ct.tensors[0].poison_regions[0]
    assert spec_ct.to_dict()["pad_elements"] == 64

    spec_sd = build_nan_planted_probe_spec(
        {"x": (8, 50)}, pad_elements=64, inner_dim_align=16, mode="strided_dim_pad", pad_dims=(-1,)
    )
    assert spec_sd.tensors[0].allocated_shape == (8, 128)  # align16(50 + 64 = 114) == 128

    # Runtime contiguous_tail view: contiguous, exact values, tail storage is NaN!
    x = torch.randn(4, 13, dtype=torch.float32)
    x_ct = plant_nan_padding(x, pad_elements=32, inner_dim_align=16, mode="contiguous_tail")
    assert x_ct.shape == x.shape
    assert x_ct.is_contiguous()
    assert torch.equal(x_ct, x)
    # Inspect physical underlying storage right past logical numel
    raw_storage = torch.as_tensor(x_ct.untyped_storage(), dtype=torch.float32)
    assert raw_storage.numel() >= x.numel() + 32
    assert torch.isnan(raw_storage[x.numel() : x.numel() + 32]).all()

    # Runtime strided_dim_pad view: exact logical values, padded columns are NaN!
    x_sd = plant_nan_padding(x, pad_elements=16, inner_dim_align=16, mode="strided_dim_pad", pad_dims=(-1,))
    assert x_sd.shape == x.shape
    assert torch.equal(x_sd, x)
    assert x_sd.stride(0) >= 13 + 16
    # Verify check_nan_planted_output passes on finite output and catches leaked NaN.
    ok, msg = check_nan_planted_output(x_sd * 2.0)
    assert ok and msg == ""
    bad_out = x_sd.clone()
    bad_out[0, 0] = float("nan")
    ok_bad, msg_bad = check_nan_planted_output(bad_out, reference=x)
    assert not ok_bad
    assert "nan_planted_oob_leak" in msg_bad


# ---------------------------------------------------------------------------
# (D) benchmark_frontier_vs_kernelforge.py telemetry & fence forwarding tests
# ---------------------------------------------------------------------------


def test_benchmark_telemetry_extracts_ptx_fields_and_forwards_code_fence() -> None:
    receipt = {
        "passed": True,
        "tier2": {"cand_median_ms": 0.25, "baseline_median_ms": 0.20, "speedup_vs_compiled": 0.80},
        "kernels_metadata": [
            {
                "kernel_name": "mm_kernel",
                "n_regs": 72,
                "n_spills": 0,
                "shared_bytes": 8192,
                "occupancy": {"theoretical_occupancy": 0.44, "limiter": "registers"},
                "ptx": {"vec4_load_ratio": 0.95, "wgmma_count": 0, "mma_sync_count": 6},
            }
        ],
    }
    telem = _extract_zygote_telemetry(receipt, target_arch="SM100")
    assert telem.n_regs_max == 72
    assert telem.min_occupancy == pytest.approx(0.44)
    assert telem.max_shared_bytes == 8192
    assert telem.wgmma_count == 0
    assert telem.mma_sync_count == 6
    assert "n_regs=72" in telem.diagnostic_xml
    assert "occupancy=0.440" in telem.diagnostic_xml
    assert "shared_bytes=8192" in telem.diagnostic_xml
    assert "wgmma_count=0" in telem.diagnostic_xml

    # EvaluationResult accepts the new fields and feeds directly into hardware_diagnoser without raw_verify_summary.
    ev_res = EvaluationResult(
        passed_parity=True,
        speedup=telem.speedup,
        n_spills=telem.n_spills,
        vec4_load_ratio=telem.vec4_load_ratio,
        cand_ms=telem.cand_ms,
        compile_ms=telem.compile_ms,
        diagnostic_xml=telem.diagnostic_xml,
        n_regs_max=telem.n_regs_max,
        min_occupancy=telem.min_occupancy,
        max_shared_bytes=telem.max_shared_bytes,
        wgmma_count=telem.wgmma_count,
        mma_sync_count=telem.mma_sync_count,
    )
    dot_code = "@triton.jit\ndef mm(a, b, c):\n    tl.store(c, tl.dot(tl.load(a), tl.load(b)))\n"
    diag = diagnose_kernel_deterministic(dot_code, ev_res, target_arch="SM100")
    assert "MISSING TENSOR CORE WGMMA" in diag
    assert "max_regs=72" in diag
    assert "occ=0.44" in diag
    assert "smem=8192B" in diag

    # LocalInklingCandidateGenerator forwards force_python_code_fence=True when supported.
    captured_kwargs: dict[str, Any] = {}

    class _FakeGen:
        def __init__(self, model: Any, tokenizer: Any, *, force_python_code_fence: bool = False, **kw: Any) -> None:
            captured_kwargs["force_python_code_fence"] = force_python_code_fence
            captured_kwargs.update(kw)

    cand_gen = LocalInklingCandidateGenerator(
        model_id="dummy-model",
        force_python_code_fence=True,
        loader_fn=lambda *a, **kw: ("m", "t"),
        generator_cls=_FakeGen,
    )
    cand_gen._ensure_generator()
    assert captured_kwargs["force_python_code_fence"] is True
