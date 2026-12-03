"""The ``halo/kernels/grouped_mm.py`` autograd wrapper, with a CPU reference for the CUDA-only ``F.grouped_mm``.
The reference enforces the kernel's matching-dtype and int32-offsets contracts, so a leak fails as on device."""

import pytest
import torch
import torch.nn.functional

import halo.kernels.grouped_mm as grouped_mm_mod
from halo.kernels.grouped_mm import grouped_mm


def _reference_grouped_mm(mat_a, mat_b, offs=None):
    """Mimics the kernel's contracts."""
    if mat_a.dtype != mat_b.dtype:
        raise RuntimeError(f"grouped_mm requires matching operand dtypes, got {mat_a.dtype} vs {mat_b.dtype}")
    assert offs is not None and offs.dtype == torch.int32
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    spans = list(zip(starts, ends, strict=True))
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(spans)], dim=0)
    if mat_a.dim() == 2 and mat_b.dim() == 2:
        # Offsets segment the shared dim (a's dim-1, b's dim-0) → stacked per-group [M, N].
        return torch.stack([mat_a[:, s:e] @ mat_b[s:e] for s, e in spans], dim=0)
    raise AssertionError(f"unexpected reference shapes: {mat_a.shape} x {mat_b.shape}")


@pytest.fixture(autouse=True)
def _patch_grouped_mm(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)


def _inputs():
    torch.manual_seed(0)
    mat_a = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    mat_b = torch.randn(2, 8, 4, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([3, 6], dtype=torch.int64)  # int64 on purpose: forward must normalize to int32.
    return mat_a, mat_b, offs


def test_int64_offsets_are_normalized_and_grads_keep_input_dtype():
    mat_a, mat_b, offs = _inputs()
    out = grouped_mm(mat_a, mat_b, offs=offs)
    assert out.dtype == torch.bfloat16
    out.float().sum().backward()
    assert mat_a.grad is not None and mat_a.grad.dtype == torch.bfloat16
    assert mat_b.grad is not None and mat_b.grad.dtype == torch.bfloat16


def test_conditional_backward_save_skips_frozen_operand(monkeypatch):
    """Under LoRA with frozen base experts, ``mat_a`` (activation) must not be saved across recompute."""
    saved_pairs: list[tuple] = []
    orig_apply = grouped_mm_mod._GroupedMMFunction.apply

    def record_backward(ctx, grad_output):
        saved_pairs.append(ctx.saved_tensors)
        return orig_bwd(ctx, grad_output)

    orig_bwd = grouped_mm_mod._GroupedMMFunction.backward
    monkeypatch.setattr(grouped_mm_mod._GroupedMMFunction, "backward", record_backward)

    mat_a = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    mat_b = torch.randn(2, 8, 4, dtype=torch.bfloat16, requires_grad=False)
    offs = torch.tensor([3, 6], dtype=torch.int32)
    out = orig_apply(mat_a, mat_b, offs)
    out.float().sum().backward()
    assert len(saved_pairs) == 1
    assert saved_pairs[0][0] is None
    assert saved_pairs[0][1] is not None
    assert mat_a.grad is not None


def test_dispatch_routes_to_triton_when_grouped_mm_unsupported(monkeypatch):
    """When ``supports_grouped_mm()`` is False on CUDA (e.g. L40S SM89), grouped GEMM uses Triton instead of failing."""

    class _CudaBF16(torch.Tensor):
        is_cuda = property(lambda self: True)

    calls: list[str] = []
    monkeypatch.setattr(grouped_mm_mod, "supports_grouped_mm", lambda: False)
    monkeypatch.setattr(
        torch.nn.functional,
        "grouped_mm",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("CUTLASS F.grouped_mm must not run")),
    )
    monkeypatch.setattr(
        grouped_mm_mod,
        "_triton_grouped_mm_nt",
        lambda a, b, offs: (
            calls.append("nt") or torch.ones(a.shape[0], b.shape[2], dtype=a.dtype).as_subclass(_CudaBF16)
        ),
    )
    monkeypatch.setattr(
        grouped_mm_mod,
        "_triton_grouped_mm_wgrad",
        lambda a, go, offs: (
            calls.append("wgrad")
            or torch.ones(offs.shape[0], a.shape[1], go.shape[1], dtype=a.dtype).as_subclass(_CudaBF16)
        ),
    )

    mat_a = torch.randn(6, 8, dtype=torch.bfloat16).as_subclass(_CudaBF16).requires_grad_(True)
    mat_b = torch.randn(2, 8, 4, dtype=torch.bfloat16).as_subclass(_CudaBF16).requires_grad_(True)
    offs = torch.tensor([3, 6], dtype=torch.int32).as_subclass(_CudaBF16)
    out = grouped_mm(mat_a, mat_b, offs=offs)
    grad_out = torch.ones(out.shape, dtype=torch.bfloat16).as_subclass(_CudaBF16)
    out.backward(grad_out)
    assert calls == ["nt", "nt", "wgrad"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
