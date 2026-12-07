#!/usr/bin/env python
"""Comprehensive CPU end-to-end tests for the 16-op HaloTrain (`prod_rl_train`) suite:
1. 2e91de0e git source anchors + OperatorSpec + CPU reference execution (16/16)
2. 0% overlap disjointness against locked HaloBench (IDs, anchors, SHA-256, AST, symbols)
3. custom_op generation + eager parity + meta/FakeTensor + torch.library.opcheck + warm_kernels(cpu) (16/16)
4. CPU forward + backward finite non-zero gradients on all 11 differentiable_fb ops
5. verify_tiered(max_tier=3, bypass_ast_gate=True, diff_mode=target.diff_mode) on CPU (16/16)
6. Semantic edge-case invariants + repo convention checks (zero path literals).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from halo.environments.tasks.kernelforge.custom_op import (
    generate_custom_op_module,
    verify_custom_op_module_cpu,
)
from halo.environments.tasks.kernelforge.zygote_verifier import verify_tiered
from scripts.environments.evaluation.halotrain_targets import (
    HALOTRAIN_ALL_TARGET_IDS,
    HALOTRAIN_BUCKET_IDS,
    build_halotrain_targets,
    verify_halotrain_disjoint_from_halobench,
    verify_halotrain_targets,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# 1. Registry Metadata, 2e91de0e Git Anchors & CPU Reference Verification
# ---------------------------------------------------------------------------


def test_halotrain_16op_registry_and_2e91de0e_anchors() -> None:
    targets = build_halotrain_targets()
    assert len(targets) == 16
    assert tuple(targets.keys()) == HALOTRAIN_ALL_TARGET_IDS
    assert all(tid.startswith("halotrain_") for tid in HALOTRAIN_ALL_TARGET_IDS)

    # Exact 4 buckets x 4 ops structure
    assert tuple(HALOTRAIN_BUCKET_IDS.keys()) == (
        "halotrain_moe",
        "halotrain_losses",
        "halotrain_mixers",
        "halotrain_lowp",
    )
    for bkt_key, bkt_ids in HALOTRAIN_BUCKET_IDS.items():
        assert len(bkt_ids) == 4, f"Bucket {bkt_key} expected 4 ops, got {len(bkt_ids)}"

    bucket_counts: dict[str, int] = {}
    for t in targets.values():
        bucket_counts[t.bucket] = bucket_counts.get(t.bucket, 0) + 1
    assert bucket_counts == {
        "moe_routing_gates": 4,
        "losses_divergences_heads": 4,
        "mixers_docs_oracles": 4,
        "lowp_quantization": 4,
    }

    # Verify diff_mode & allow_hybrid_cublas_triton flags
    diff_ids = [t.target_id for t in targets.values() if t.diff_mode == "differentiable_fb"]
    fwd_ids = [t.target_id for t in targets.values() if t.diff_mode == "forward_only"]
    assert len(diff_ids) == 11
    assert len(fwd_ids) == 5
    hybrid_ids = sorted(t.target_id for t in targets.values() if t.allow_hybrid_cublas_triton)
    assert hybrid_ids == [
        "halotrain_qsa_block_scores_select",
        "halotrain_qwen4exp_gated_residual_mix",
    ]

    # Verify ALL 16 ops against git commit 2e91de0e + CPU micro reference execution
    report = verify_halotrain_targets(
        _REPO_ROOT,
        git_ref="2e91de0e",
        run_cpu_reference=True,
    )
    assert report["num_targets"] == 16
    assert report["all_passed"] is True, json.dumps(
        {k: v for k, v in report["targets"].items() if not v["passed"]}, indent=2
    )
    for tid in HALOTRAIN_ALL_TARGET_IDS:
        info = report["targets"][tid]
        assert info["passed"] is True, f"{tid} failed: {info}"
        assert info["spec_errors"] == []
        assert info["cpu_reference_passed"] is True
        assert all(a["passed"] for a in info["anchors"])


# ---------------------------------------------------------------------------
# 2. 0%-Overlap Disjointness Against Locked HaloBench
# ---------------------------------------------------------------------------


def test_halotrain_zero_overlap_with_halobench() -> None:
    rep = verify_halotrain_disjoint_from_halobench()
    assert rep["disjoint"] is True, json.dumps(rep, indent=2)
    assert rep["num_halotrain_targets"] == 16
    assert rep["num_halobench_targets"] == 16
    assert rep["shared_target_ids"] == []
    assert rep["overlapping_anchors"] == []
    assert rep["shared_raw_sha256"] == []
    assert rep["shared_ast_hashes"] == []
    assert rep["halobench_symbol_leaks"] == []
    assert rep["violation_count"] == 0


# ---------------------------------------------------------------------------
# 3. Custom Op Wrap + Eager Parity + Meta + torch.library.opcheck + warm_kernels(cpu)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_id", HALOTRAIN_ALL_TARGET_IDS)
def test_halotrain_custom_op_opcheck_and_cpu_warmup(target_id: str, tmp_path: Path) -> None:
    target = build_halotrain_targets()[target_id]

    ref_ns: dict[str, Any] = {}
    exec(target.reference_code, ref_ns)  # noqa: S102
    ref_mod = ref_ns["Model"](*ref_ns["get_init_inputs"]()).eval()
    micro_inps = ref_ns["get_micro_inputs"]()
    with torch.no_grad():
        ref_out = ref_mod(*micro_inps)
    ref_outs = list(ref_out) if isinstance(ref_out, tuple) else [ref_out]

    cand_code = target.reference_code.replace("class Model(", "class ModelNew(")
    test_spec = dataclasses.replace(target.operator_spec, namespace="halo_kf_ht16_test")
    gen = generate_custom_op_module(test_spec, cand_code)
    assert gen.ast_valid is True, f"{target_id}: generated custom_op AST invalid"

    # Full CPU verification: eager + meta/FakeTensor + torch.library.opcheck + warm_kernels(device="cpu")
    ver = verify_custom_op_module_cpu(
        gen,
        tuple(micro_inps),
        check_meta=True,
        check_opcheck=True,
        check_warmup=True,
    )
    assert ver["passed"] is True, f"{target_id}: verify_custom_op_module_cpu failed: {ver}"
    assert ver["meta_passed"] is True, f"{target_id}: meta shape/dtype mismatch: {ver}"
    assert ver["opcheck_passed"] is True, f"{target_id}: torch.library.opcheck failed: {ver}"
    assert ver["warmed_buckets"] >= 1, f"{target_id}: warm_kernels warmed 0 buckets: {ver}"

    # Verify loaded module eager outputs match reference bit-exact
    mod_path = tmp_path / f"{target_id}_wrapped.py"
    mod_path.write_text(gen.code, encoding="utf-8")
    mod_name = f"_test_ht16_wrap_{target_id}"
    spec_obj = importlib.util.spec_from_file_location(mod_name, mod_path)
    assert spec_obj is not None and spec_obj.loader is not None
    mod = importlib.util.module_from_spec(spec_obj)
    sys.modules[mod_name] = mod
    try:
        spec_obj.loader.exec_module(mod)
        with torch.no_grad():
            wrapped_out = getattr(mod, test_spec.op_name)(*micro_inps)
    finally:
        sys.modules.pop(mod_name, None)

    wrapped_outs = list(wrapped_out) if isinstance(wrapped_out, tuple) else [wrapped_out]
    assert len(wrapped_outs) == len(ref_outs), f"{target_id}: output count mismatch"
    for idx, (w_t, r_t) in enumerate(zip(wrapped_outs, ref_outs, strict=True)):
        assert tuple(w_t.shape) == tuple(r_t.shape), f"{target_id}[{idx}]: shape {w_t.shape} != {r_t.shape}"
        assert w_t.dtype == r_t.dtype, f"{target_id}[{idx}]: dtype {w_t.dtype} != {r_t.dtype}"
        assert torch.equal(w_t, r_t), f"{target_id}[{idx}]: wrapped custom_op output differs from reference"


# ---------------------------------------------------------------------------
# 4. CPU Forward + Backward Finite Non-Zero Gradients (All 11 differentiable_fb Ops)
# ---------------------------------------------------------------------------


def test_halotrain_all_11_differentiable_ops_cpu_backward() -> None:
    targets = build_halotrain_targets()
    diff_targets = [t for t in targets.values() if t.diff_mode == "differentiable_fb"]
    assert len(diff_targets) == 11

    for target in diff_targets:
        ns: dict[str, Any] = {}
        exec(target.reference_code, ns)  # noqa: S102
        mod = ns["Model"](*ns["get_init_inputs"]()).eval()
        micro_inps = ns["get_micro_inputs"]()

        grad_inps: list[Any] = []
        expected_grad_leaves: list[tuple[str, torch.Tensor]] = []
        for arg_spec, x in zip(target.operator_spec.tensor_args, micro_inps, strict=True):
            if arg_spec.requires_grad and isinstance(x, torch.Tensor) and x.is_floating_point():
                leaf = x.detach().clone().requires_grad_(True)
                grad_inps.append(leaf)
                expected_grad_leaves.append((arg_spec.name, leaf))
            else:
                grad_inps.append(x)

        assert len(expected_grad_leaves) >= 1, f"{target.target_id} declared no requires_grad inputs"
        out = mod(*grad_inps)
        outs = list(out) if isinstance(out, tuple) else [out]
        grad_outs = [o for o in outs if isinstance(o, torch.Tensor) and o.is_floating_point() and o.requires_grad]
        assert len(grad_outs) >= 1, f"{target.target_id} produced no differentiable output"

        # Use non-constant projection weights so symmetric losses (e.g. Sinkhorn doubly-stochastic rows)
        # do not have identically-zero constant-sum gradients.
        torch.manual_seed(123)
        loss = sum((o.float() * torch.randn_like(o.float())).sum() for o in grad_outs)
        loss.backward()

        for arg_name, leaf in expected_grad_leaves:
            assert leaf.grad is not None, f"{target.target_id}.{arg_name} received None grad"
            assert torch.isfinite(leaf.grad.float()).all(), f"{target.target_id}.{arg_name} produced non-finite grad"
            assert float(leaf.grad.float().abs().sum().item()) > 0.0, (
                f"{target.target_id}.{arg_name} produced all-zero grad"
            )


# ---------------------------------------------------------------------------
# 5. Tiered Verification Cascade (max_tier=3, bypass_ast_gate=True) on CPU (16/16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_id", HALOTRAIN_ALL_TARGET_IDS)
def test_halotrain_verify_tiered_max_tier_3_cpu(target_id: str) -> None:
    target = build_halotrain_targets()[target_id]
    ref_ns: dict[str, Any] = {}
    exec(target.reference_code, ref_ns)  # noqa: S102
    init_args = ref_ns["get_init_inputs"]()
    ref_mod = ref_ns["Model"](*init_args).eval()
    cand_mod = ref_ns["Model"](*init_args).eval()
    micro_inps = ref_ns["get_micro_inputs"]()
    cand_code = target.reference_code.replace("class Model(", "class ModelNew(")

    receipt = verify_tiered(
        candidate_code=cand_code,
        ref_mod=ref_mod,
        cand_mod=cand_mod,
        base_inputs=micro_inps,
        micro_inputs=micro_inps,
        max_tier=3,
        bypass_ast_gate=True,
        allow_hybrid_cublas_triton=target.allow_hybrid_cublas_triton,
        diff_mode=target.diff_mode,
        warmup_iters=1,
        bench_iters=2,
    )
    assert receipt["passed"] is True, (
        f"{target_id} verify_tiered failed at tier {receipt['failed_tier']}: "
        f"tier1={receipt.get('tier1')} tier2={receipt.get('tier2')} tier3={receipt.get('tier3')}"
    )
    assert receipt["highest_tier_passed"] == 3


# ---------------------------------------------------------------------------
# 6. Key Edge-Case Semantics & Repo Hygiene Checks
# ---------------------------------------------------------------------------


def test_halotrain_semantic_edge_cases_and_hygiene() -> None:
    targets = build_halotrain_targets()

    # 6a. Sentinel row in halotrain_moe_weighted_unpermute produces exact zeros
    ns_unp: dict[str, Any] = {}
    exec(targets["halotrain_moe_weighted_unpermute"].reference_code, ns_unp)  # noqa: S102
    mod_unp = ns_unp["Model"](*ns_unp["get_init_inputs"]()).eval()
    exp_out, w, inv_map = ns_unp["get_micro_inputs"]()
    with torch.no_grad():
        unp_out = mod_unp(exp_out, w, inv_map)
    assert torch.equal(unp_out[0], torch.zeros_like(unp_out[0]))

    # 6b. Empty experts 3 and 7 in halotrain_moe_route_sort preserve flat prefix-sum offsets
    ns_rs: dict[str, Any] = {}
    exec(targets["halotrain_moe_route_sort"].reference_code, ns_rs)  # noqa: S102
    mod_rs = ns_rs["Model"](*ns_rs["get_init_inputs"]()).eval()
    experts, rw = ns_rs["get_micro_inputs"]()
    with torch.no_grad():
        _, _, _, offs, _ = mod_rs(experts, rw)
    assert int(offs[3].item()) == int(offs[2].item())
    assert int(offs[7].item()) == int(offs[6].item())
    assert int(offs[-1].item()) == experts.numel()

    # 6c. complete == 0 in halotrain_qsa_block_scores_select produces all -1 and tied=False
    ns_qsa: dict[str, Any] = {}
    exec(targets["halotrain_qsa_block_scores_select"].reference_code, ns_qsa)  # noqa: S102
    mod_qsa = ns_qsa["Model"](*ns_qsa["get_init_inputs"]()).eval()
    q_t, p_t, comp = ns_qsa["get_micro_inputs"]()
    with torch.no_grad():
        sel, tied = mod_qsa(q_t, p_t, comp)
    assert (sel[0] == -1).all()
    assert bool(tied[0].item()) is False

    # 6d. Exact E2M1 RNE midpoints in halotrain_lowp_nvfp4_fake_quant round odd-lower ties up
    ns_nv: dict[str, Any] = {}
    exec(targets["halotrain_lowp_nvfp4_fake_quant"].reference_code, ns_nv)  # noqa: S102
    mod_nv = ns_nv["Model"](*ns_nv["get_init_inputs"]()).eval()
    x_nv = ns_nv["get_micro_inputs"]()[0]
    with torch.no_grad():
        y_nv = mod_nv(x_nv)
    # Row 0 block 0 all-zero -> exact zero
    assert torch.equal(y_nv[0, :16], torch.zeros(16, dtype=x_nv.dtype))
    # Row 1 block 0 midpoints [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] -> RNE [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]
    expected_pos = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0], dtype=x_nv.dtype)
    assert torch.equal(y_nv[1, :7], expected_pos)
    assert torch.equal(y_nv[1, 7:14], -expected_pos)

    # 6e. Zero `halo/.../*.py` path literals in halotrain_targets source
    src_path = _REPO_ROOT / "scripts" / "environments" / "evaluation" / "halotrain_targets.py"
    src_text = src_path.read_text(encoding="utf-8")
    assert re.search(r"halo/[a-zA-Z0-9_/]+\.py", src_text) is None, "Found forbidden halo/.../*.py path literal"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
