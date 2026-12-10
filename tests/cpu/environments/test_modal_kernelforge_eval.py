"""CPU unit tests for the Modal H200 KernelForge eval & candidate promotion runner."""

from __future__ import annotations

import pytest

from halo.kernels.fused_profile import ALL_PROMOTED_ENV_VAR
from scripts.environments.modal.modal_kernelforge_eval import (
    ModalKernelForgeEvalSpec,
    build_candidate_bench_command,
    collect_modal_secret_env,
)


def test_modal_kernelforge_eval_spec_command_and_env() -> None:
    spec = ModalKernelForgeEvalSpec(
        model_id="thinkingmachines/Inkling-2-Mini",
        dataset_split="halobench",
        targets="ep_group_limited_topk,divergences_reverse_kl",
        expert_lora_paths="/vol/ckpts/w52",
        mimimo_control_plane_path="/vol/ckpts/w52",
        theseus_draft_path="/vol/ckpts/theseus2.safetensors",
        allow_tf32=False,
        all_promoted_kernels=True,
    )
    cmd = spec.build_eval_command(python_bin="python3")
    assert cmd[:2] == ["python3", "scripts/environments/inference/eval_kernelforge.py"]
    assert "--no-allow_tf32" in cmd
    assert "--expert_lora_paths" in cmd
    assert "--mimimo_control_plane_path" in cmd
    assert "--theseus_draft_path" in cmd

    env = spec.build_runtime_env(base_env={})
    assert env[ALL_PROMOTED_ENV_VAR] == "1"
    assert env["HF_HOME"] == "/vol/hf"
    assert env["TORCHINDUCTOR_CACHE_DIR"] == "/vol/inductor_sm90"


def test_modal_candidate_bench_command_and_secret_allowlist() -> None:
    cmd = build_candidate_bench_command(
        ["ep_group_limited_topk=/vol/cands/ep.py", "divergences_reverse_kl=/vol/cands/rkl.jsonl:r2_c3"],
        allow_tf32=False,
        warmup_iters=5,
        bench_iters=20,
        python_bin="python3",
    )
    assert cmd[:2] == ["python3", "scripts/environments/preparation/bench_candidate_kernel_promotions.py"]
    assert "--allow-tf32" not in cmd
    assert cmd.count("--candidate") == 2

    with pytest.raises(ValueError, match="At least one candidate"):
        build_candidate_bench_command([])

    filtered = collect_modal_secret_env(
        {"HF_TOKEN": "hf_test", "WHITECIRCLE_API_KEY": "  ", "AWS_SECRET_ACCESS_KEY": "nope"}
    )
    assert filtered == {"HF_TOKEN": "hf_test"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
