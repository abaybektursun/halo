#!/usr/bin/env python
"""Parity, safety fallbacks, Triton-interpreter verification, and runtime dispatch tests for
``halo.kernels.distillation_divergences`` and its wiring in ``halo.trainers.distillation.divergences``."""

import functools
import os
import subprocess
import sys

import pytest
import torch

import halo.trainers.distillation.divergences as div_mod
from halo.kernels.distillation_divergences import (
    _can_use_triton,
    fused_distillation_divergences_enabled,
    fused_generalized_jsd_vocab_sum,
    fused_reverse_kl_vocab_sum,
)
from halo.trainers.distillation.divergences import (
    _vocab_summed_divergence,
    forward_kl_loss,
    generalized_jsd_loss,
    require_divergence,
    reverse_kl_loss,
)

_TEMPERATURES = (0.5, 1.0, 1.5, 2.0)
_BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _assert_fwd_bwd_parity(got_fn, ref_fn, student: torch.Tensor, teacher: torch.Tensor) -> None:
    s_ref = student.detach().clone().requires_grad_(True)
    ref = ref_fn(s_ref, teacher)
    grad_out = torch.randn_like(ref)
    (g_ref,) = torch.autograd.grad(ref, s_ref, grad_out)

    s_got = student.detach().clone().requires_grad_(True)
    got = got_fn(s_got, teacher)
    (g_got,) = torch.autograd.grad(got, s_got, grad_out)

    assert got.dtype == torch.float32
    assert got.shape == ref.shape
    assert g_got.dtype == student.dtype
    assert g_got.shape == student.shape
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(g_got.float(), g_ref.float(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("shape", [(17,), (4, 37), (2, 3, 25)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("temperature", _TEMPERATURES)
def test_reverse_kl_parity_shapes_dtypes_and_temperatures(shape, dtype, temperature):
    torch.manual_seed(len(shape) * 100 + int(temperature * 10))
    student = torch.randn(*shape, dtype=dtype)
    teacher = torch.randn(*shape, dtype=dtype)
    _assert_fwd_bwd_parity(
        lambda s, t: fused_reverse_kl_vocab_sum(s, t, temperature=temperature),
        lambda s, t: reverse_kl_loss(s, t, temperature).sum(-1),
        student,
        teacher,
    )


@pytest.mark.parametrize("shape", [(17,), (4, 37), (2, 3, 25)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("temperature", _TEMPERATURES)
@pytest.mark.parametrize("beta", _BETAS)
def test_generalized_jsd_parity_shapes_dtypes_temperatures_and_betas(shape, dtype, temperature, beta):
    torch.manual_seed(len(shape) * 100 + int(temperature * 10) + int(beta * 100))
    student = torch.randn(*shape, dtype=dtype)
    teacher = torch.randn(*shape, dtype=dtype)
    _assert_fwd_bwd_parity(
        lambda s, t: fused_generalized_jsd_vocab_sum(s, t, temperature=temperature, beta=beta),
        lambda s, t: generalized_jsd_loss(s, t, temperature, jsd_beta=beta).sum(-1),
        student,
        teacher,
    )


def test_non_contiguous_slices_parity():
    torch.manual_seed(11)
    s_full = torch.randn(3, 5, 40, dtype=torch.bfloat16)
    t_full = torch.randn(3, 5, 40, dtype=torch.bfloat16)
    s_slice = s_full[:, :-1, ::2]
    t_slice = t_full[:, :-1, ::2]
    assert not s_slice.is_contiguous()
    assert not t_slice.is_contiguous()

    _assert_fwd_bwd_parity(
        lambda s, t: fused_reverse_kl_vocab_sum(s, t, temperature=1.5),
        lambda s, t: reverse_kl_loss(s, t, 1.5).sum(-1),
        s_slice,
        t_slice,
    )
    for beta in (0.0, 0.3, 0.5, 1.0):
        _assert_fwd_bwd_parity(
            lambda s, t, b=beta: fused_generalized_jsd_vocab_sum(s, t, temperature=1.5, beta=b),
            lambda s, t, b=beta: generalized_jsd_loss(s, t, 1.5, jsd_beta=b).sum(-1),
            s_slice,
            t_slice,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_neg_inf_masked_logits_and_extreme_values(dtype):
    torch.manual_seed(19)
    student = torch.randn(4, 32, dtype=dtype) * 4.0
    teacher = torch.randn(4, 32, dtype=dtype) * 4.0
    student[:, -5:] = float("-inf")
    teacher[:, -5:] = float("-inf")

    _assert_fwd_bwd_parity(
        lambda s, t: fused_reverse_kl_vocab_sum(s, t, temperature=1.5),
        lambda s, t: reverse_kl_loss(s, t, 1.5).sum(-1),
        student,
        teacher,
    )
    for beta in _BETAS:
        _assert_fwd_bwd_parity(
            lambda s, t, b=beta: fused_generalized_jsd_vocab_sum(s, t, temperature=1.5, beta=b),
            lambda s, t, b=beta: generalized_jsd_loss(s, t, 1.5, jsd_beta=b).sum(-1),
            student,
            teacher,
        )

    extreme_s = torch.tensor([[50.0, -50.0, 0.0, 49.0], [-50.0, 50.0, -50.0, 0.0]], dtype=dtype)
    extreme_t = torch.tensor([[-50.0, 50.0, 0.0, -50.0], [50.0, -50.0, 50.0, 0.0]], dtype=dtype)
    _assert_fwd_bwd_parity(
        lambda s, t: fused_reverse_kl_vocab_sum(s, t, temperature=1.0),
        lambda s, t: reverse_kl_loss(s, t, 1.0).sum(-1),
        extreme_s,
        extreme_t,
    )
    for beta in _BETAS:
        _assert_fwd_bwd_parity(
            lambda s, t, b=beta: fused_generalized_jsd_vocab_sum(s, t, temperature=1.0, beta=b),
            lambda s, t, b=beta: generalized_jsd_loss(s, t, 1.0, jsd_beta=b).sum(-1),
            extreme_s,
            extreme_t,
        )


@pytest.mark.parametrize("shape", [(0, 32), (2, 0, 16), (4, 0)])
def test_empty_batch_and_vocab_return_grad_connected_fp32_zeros(shape):
    student = torch.empty(shape, dtype=torch.bfloat16, requires_grad=True)
    teacher = torch.empty(shape, dtype=torch.bfloat16)

    for out in (
        fused_reverse_kl_vocab_sum(student, teacher, temperature=1.5),
        fused_generalized_jsd_vocab_sum(student, teacher, temperature=1.5, beta=0.5),
        fused_generalized_jsd_vocab_sum(student, teacher, temperature=1.5, beta=0.0),
        fused_generalized_jsd_vocab_sum(student, teacher, temperature=1.5, beta=1.0),
    ):
        assert out.shape == shape[:-1]
        assert out.dtype == torch.float32
        assert out.requires_grad
        assert torch.equal(out, torch.zeros(shape[:-1], dtype=torch.float32))
        (grad,) = torch.autograd.grad(out.sum(), student, allow_unused=False)
        assert grad.shape == student.shape
        assert grad.dtype == student.dtype
        assert torch.equal(grad, torch.zeros_like(student))


def test_teacher_requires_grad_falls_back_cleanly_and_detaches_teacher():
    torch.manual_seed(23)
    student = torch.randn(3, 16, requires_grad=True)
    teacher = torch.randn(3, 16, requires_grad=True)
    assert not _can_use_triton(student, teacher, 1.5)

    out_rkl = fused_reverse_kl_vocab_sum(student, teacher, temperature=1.5)
    out_rkl.sum().backward()
    assert student.grad is not None and student.grad.abs().sum() > 0
    assert teacher.grad is None

    student.grad = None
    out_jsd = fused_generalized_jsd_vocab_sum(student, teacher, temperature=1.5, beta=0.5)
    out_jsd.sum().backward()
    assert student.grad is not None and student.grad.abs().sum() > 0
    assert teacher.grad is None


@pytest.mark.parametrize("bad_beta", [-0.1, 1.1, float("nan")])
def test_generalized_jsd_rejects_out_of_range_beta(bad_beta):
    x = torch.randn(2, 8)
    with pytest.raises(ValueError, match="beta"):
        fused_generalized_jsd_vocab_sum(x, x, temperature=1.0, beta=bad_beta)


def test_env_flag_kill_switch(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_DISTILLATION_DIVERGENCES", raising=False)
    assert fused_distillation_divergences_enabled() is True
    monkeypatch.setenv("HALO_FUSED_DISTILLATION_DIVERGENCES", "0")
    assert fused_distillation_divergences_enabled() is False
    monkeypatch.setenv("HALO_FUSED_DISTILLATION_DIVERGENCES", "1")
    assert fused_distillation_divergences_enabled() is True


class _FakeCudaProxy:
    """Minimal proxy exposing ``is_cuda = True`` on CPU to exercise CUDA dispatch routing in unit tests."""

    is_cuda = True

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def dim(self) -> int:
        return self.tensor.dim()


def test_vocab_summed_divergence_dispatch_and_kill_switch(monkeypatch):
    torch.manual_seed(31)
    student_cpu = torch.randn(2, 16)
    teacher_cpu = torch.randn(2, 16)
    student_cuda = _FakeCudaProxy(student_cpu)
    teacher_cuda = _FakeCudaProxy(teacher_cpu)

    calls: list[tuple[str, float, float | None]] = []

    def spy_rkl(s, t, temperature=1.0):
        calls.append(("rkl", temperature, None))
        return fused_reverse_kl_vocab_sum(s.tensor, t.tensor, temperature=temperature)

    def spy_jsd(s, t, temperature=1.0, beta=0.5):
        calls.append(("jsd", temperature, beta))
        return fused_generalized_jsd_vocab_sum(s.tensor, t.tensor, temperature=temperature, beta=beta)

    monkeypatch.setattr(div_mod, "fused_reverse_kl_vocab_sum", spy_rkl)
    monkeypatch.setattr(div_mod, "fused_generalized_jsd_vocab_sum", spy_jsd)
    monkeypatch.setenv("HALO_FUSED_DISTILLATION_DIVERGENCES", "1")

    # 1. reverse_kl_loss dispatches to fused_reverse_kl_vocab_sum (with or without hard_labels).
    got_rkl = _vocab_summed_divergence(reverse_kl_loss, student_cuda, teacher_cuda, temperature=1.5)
    torch.testing.assert_close(got_rkl, reverse_kl_loss(student_cpu, teacher_cpu, 1.5).sum(-1))
    assert calls[-1] == ("rkl", 1.5, None)

    got_rkl_labels = _vocab_summed_divergence(
        reverse_kl_loss, student_cuda, teacher_cuda, temperature=1.5, hard_labels=torch.zeros(2, dtype=torch.long)
    )
    torch.testing.assert_close(got_rkl_labels, reverse_kl_loss(student_cpu, teacher_cpu, 1.5).sum(-1))
    assert calls[-1] == ("rkl", 1.5, None)

    # 2. bare generalized_jsd_loss dispatches with beta=0.5.
    got_jsd_default = _vocab_summed_divergence(generalized_jsd_loss, student_cuda, teacher_cuda, temperature=1.2)
    torch.testing.assert_close(
        got_jsd_default, generalized_jsd_loss(student_cpu, teacher_cpu, 1.2, jsd_beta=0.5).sum(-1)
    )
    assert calls[-1] == ("jsd", 1.2, 0.5)

    # 3. functools.partial(generalized_jsd_loss, jsd_beta=0.3) and require_divergence extract beta=0.3.
    partial_jsd = functools.partial(generalized_jsd_loss, jsd_beta=0.3)
    got_jsd_partial = _vocab_summed_divergence(partial_jsd, student_cuda, teacher_cuda, temperature=1.5)
    torch.testing.assert_close(
        got_jsd_partial, generalized_jsd_loss(student_cpu, teacher_cpu, 1.5, jsd_beta=0.3).sum(-1)
    )
    assert calls[-1] == ("jsd", 1.5, 0.3)

    req_jsd = require_divergence("jensen_shannon", jsd_beta=0.7)
    got_jsd_req = _vocab_summed_divergence(req_jsd, student_cuda, teacher_cuda, temperature=2.0)
    torch.testing.assert_close(got_jsd_req, generalized_jsd_loss(student_cpu, teacher_cpu, 2.0, jsd_beta=0.7).sum(-1))
    assert calls[-1] == ("jsd", 2.0, 0.7)

    # 4. Kill-switch disables fused dispatch and falls back to eager call_divergence.
    calls_before = len(calls)
    monkeypatch.setenv("HALO_FUSED_DISTILLATION_DIVERGENCES", "0")
    eager_rkl = _vocab_summed_divergence(reverse_kl_loss, student_cpu, teacher_cpu, temperature=1.5)
    eager_jsd = _vocab_summed_divergence(partial_jsd, student_cpu, teacher_cpu, temperature=1.5)
    torch.testing.assert_close(eager_rkl, reverse_kl_loss(student_cpu, teacher_cpu, 1.5).sum(-1))
    torch.testing.assert_close(eager_jsd, generalized_jsd_loss(student_cpu, teacher_cpu, 1.5, jsd_beta=0.3).sum(-1))
    assert len(calls) == calls_before

    # Also verify kill-switch stops CUDA proxies from hitting the fused spies.
    called_eager = []
    orig_call_div = div_mod.call_divergence

    def spy_call_div(fn, s, t, temperature, hard_labels=None):
        called_eager.append(fn)
        return orig_call_div(fn, s.tensor, t.tensor, temperature, hard_labels)

    monkeypatch.setattr(div_mod, "call_divergence", spy_call_div)
    got_off = _vocab_summed_divergence(reverse_kl_loss, student_cuda, teacher_cuda, temperature=1.5)
    torch.testing.assert_close(got_off, reverse_kl_loss(student_cpu, teacher_cpu, 1.5).sum(-1))
    assert len(calls) == calls_before
    assert called_eager == [reverse_kl_loss]

    # 5. Non-target losses (forward_kl_loss, topk-wrapped reverse_kl) bypass fused dispatch even when enabled.
    monkeypatch.setenv("HALO_FUSED_DISTILLATION_DIVERGENCES", "1")
    called_eager.clear()
    _vocab_summed_divergence(forward_kl_loss, student_cuda, teacher_cuda, temperature=1.5)
    _vocab_summed_divergence(require_divergence("reverse_kl", topk=4), student_cuda, teacher_cuda, temperature=1.5)
    assert len(calls) == calls_before
    assert len(called_eager) == 2


_INTERP_PROBE = """
import torch
from halo.kernels import distillation_divergences as dd
from halo.trainers.distillation.divergences import reverse_kl_loss, generalized_jsd_loss

dd._rkl_fwd_kernel.configs = [dd._rkl_fwd_kernel.configs[0]]
dd._jsd_fwd_kernel.configs = [dd._jsd_fwd_kernel.configs[0]]

torch.manual_seed(42)
for shape in [(9,), (3, 41), (2, 2050)]:
    for dtype in (torch.float32, torch.bfloat16):
        s = torch.randn(*shape, dtype=dtype)
        t = torch.randn(*shape, dtype=dtype)
        if shape[-1] >= 16:
            s[..., -3:] = float("-inf")
            t[..., -3:] = float("-inf")
        for temp in (0.5, 1.5):
            s_ref = s.clone().requires_grad_(True)
            ref = reverse_kl_loss(s_ref, t, temp).sum(-1)
            go = torch.randn_like(ref)
            (g_ref,) = torch.autograd.grad(ref, s_ref, go)
            s_tri = s.clone().requires_grad_(True)
            out_tri = dd._ReverseKLFn.apply(s_tri, t, temp)
            (g_tri,) = torch.autograd.grad(out_tri, s_tri, go)
            tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
            torch.testing.assert_close(out_tri, ref, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(g_tri.float(), g_ref.float(), rtol=tol, atol=tol)

            for beta in (0.25, 0.5, 0.75):
                s_ref2 = s.clone().requires_grad_(True)
                ref2 = generalized_jsd_loss(s_ref2, t, temp, jsd_beta=beta).sum(-1)
                (g_ref2,) = torch.autograd.grad(ref2, s_ref2, go)
                s_tri2 = s.clone().requires_grad_(True)
                out_tri2 = dd._GeneralizedJSDFn.apply(s_tri2, t, temp, beta)
                (g_tri2,) = torch.autograd.grad(out_tri2, s_tri2, go)
                torch.testing.assert_close(out_tri2, ref2, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(g_tri2.float(), g_ref2.float(), rtol=tol, atol=tol)
print("TRITON_INTERP_OK")
"""


def test_triton_kernels_match_reference_under_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "TRITON_INTERP_OK" in proc.stdout, (
        f"Triton interpreter check failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
