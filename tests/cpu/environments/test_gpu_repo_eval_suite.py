"""CPU test suite for Phase 3 Track 2: GpuWorkspaceSandbox, Surgical Repo Tools, Anti-Cheat Grader, and Core-5 Tasks."""

from __future__ import annotations

import asyncio
import json
import os
import resource
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

from halo.environments.episodes.episode_keys import COMPLETED_KEY, SOLVE_RATE_KEY
from halo.environments.sandbox.gpu_local import GpuSlotPool, GpuWorkspaceSandbox, resolve_gpu_ids
from halo.environments.sandbox.limits import Limits
from scripts.environments.evaluation.gpu_repo_eval_suite import (
    GPU_REPO_EVAL_SPLIT,
    GpuRepoKernelEnvironment,
    GpuRepoTask,
    audit_repo_files_ast,
    build_gpu_repo_eval_tasks,
    get_gpu_repo_eval_task,
    grade_gpu_repo_workspace,
    materialize_allowlisted_overlay,
)


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


# ---------------------------------------------------------------------------
# 1. GpuSlotPool & GpuWorkspaceSandbox Tests
# ---------------------------------------------------------------------------


def test_gpu_slot_pool_exclusivity_and_cpu_only_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = GpuSlotPool(gpu_ids=[0, 1])
    assert pool.gpu_ids == ("0", "1")
    assert not pool.is_cpu_only
    assert pool.available_count() == 2

    active_now: set[str] = set()
    collisions: list[str] = []
    lock = threading.Lock()
    seen: list[str] = []

    def worker() -> None:
        with pool.acquire(timeout=5.0) as gid:
            assert gid is not None
            with lock:
                if gid in active_now:
                    collisions.append(gid)
                active_now.add(gid)
                seen.append(gid)
            time.sleep(0.03)
            with lock:
                active_now.remove(gid)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not collisions
    assert len(seen) == 6
    assert set(seen) == {"0", "1"}
    assert pool.available_count() == 2

    # Async exclusivity check
    async def run_async_check() -> list[str]:
        got: list[str] = []

        async def task() -> None:
            async with pool.acquire_async(timeout=5.0) as gid:
                assert gid is not None
                got.append(gid)
                await asyncio.sleep(0.02)

        await asyncio.gather(*(task() for _ in range(4)))
        return got

    async_got = asyncio.run(run_async_check())
    assert len(async_got) == 4
    assert pool.available_count() == 2

    # CPU-only mode: gpu_ids=()
    cpu_pool = GpuSlotPool(gpu_ids=())
    assert cpu_pool.is_cpu_only
    assert cpu_pool.gpu_ids == ()
    with cpu_pool.acquire() as gid:
        assert gid is None

    # CUDA_VISIBLE_DEVICES parsing
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2, 5")
    assert resolve_gpu_ids(None) == ("2", "5")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert resolve_gpu_ids(None) == ()


def test_gpu_workspace_sandbox_rlimits_env_and_external_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "10.0")
    monkeypatch.setenv("CUDA_HOME", "/usr/local/cuda-test")
    monkeypatch.setenv("SECRET_HOST_TOKEN", "must-not-leak")

    sandbox = GpuWorkspaceSandbox(gpu_ids=("3",), memory_limit_mb=512, compile_memory_limit_mb=1024)
    # Forces memory_limit_mb=0 and compile_memory_limit_mb=0 to prevent CUDA UVA RLIMIT_AS crash
    assert sandbox.limits.memory_limit_mb == 0
    assert sandbox.limits.compile_memory_limit_mb == 0
    assert sandbox.default_timeout == 120.0
    assert sandbox.file_limit_bytes == 512 * 1024 * 1024

    eff = sandbox._effective_rlimits(
        Limits(cpu_seconds=10, file_bytes=1024, memory_bytes=1024, stack_bytes=1024, processes=64)
    )
    assert resource.RLIMIT_AS not in eff
    assert resource.RLIMIT_CPU not in eff
    assert resource.RLIMIT_NPROC not in eff
    assert resource.RLIMIT_FSIZE in eff

    session = sandbox.open_session()
    cache_dir = session.cache_dir
    workdir = session.workdir
    try:
        assert os.path.isdir(cache_dir)
        assert not os.path.commonpath([os.path.realpath(cache_dir), os.path.realpath(workdir)]).startswith(
            os.path.realpath(workdir)
        )
        res = session.run(
            "import json, os\n"
            "print(json.dumps({\n"
            "  'cuda_vis': os.environ.get('CUDA_VISIBLE_DEVICES'),\n"
            "  'arch': os.environ.get('TORCH_CUDA_ARCH_LIST'),\n"
            "  'cuda_home': os.environ.get('CUDA_HOME'),\n"
            "  'secret': os.environ.get('SECRET_HOST_TOKEN'),\n"
            "  'triton_cache': os.environ.get('TRITON_CACHE_DIR'),\n"
            "  'inductor_cache': os.environ.get('TORCHINDUCTOR_CACHE_DIR'),\n"
            "  'ext_dir': os.environ.get('TORCH_EXTENSIONS_DIR'),\n"
            "}))\n",
            language="python",
        )
        assert res.ok, res.stderr
        env_seen = json.loads(res.stdout.strip())
        assert env_seen["cuda_vis"] == "3"
        assert env_seen["arch"] == "10.0"
        assert env_seen["cuda_home"] == "/usr/local/cuda-test"
        assert env_seen["secret"] is None
        assert env_seen["triton_cache"].startswith(cache_dir)
        assert env_seen["inductor_cache"].startswith(cache_dir)
        assert env_seen["ext_dir"].startswith(cache_dir)
        # External caches do NOT pollute workdir file listing
        assert not any("triton" in p or "inductor" in p for p in session.list_files())
    finally:
        session.close()

    # External cache dir removed cleanly on session.close()
    assert not os.path.exists(cache_dir)

    # CPU-only health probe returns healthy=True, cuda_available=False
    cpu_sb = GpuWorkspaceSandbox(gpu_ids=())
    health = cpu_sb.probe_cuda_health()
    assert health["cuda_available"] is False
    assert health["healthy"] is True


# ---------------------------------------------------------------------------
# 2. Surgical Tools, Atomic Patch, Finish Tool & Windowed Compaction Tests
# ---------------------------------------------------------------------------


def test_surgical_tools_atomic_patch_and_compaction() -> None:
    sandbox = GpuWorkspaceSandbox(gpu_ids=())
    env = GpuRepoKernelEnvironment(
        sandbox=sandbox,
        max_turns=16,
        tool_budgets={"consult_architect": 1},
        keep_recent_turns=2,
        compaction_char_threshold=300,
    )
    try:
        big_lines = "\n".join(f"line_{i:03d} = {i}" for i in range(1, 310)) + "\n"
        initial_files = {
            "ops/demo/a.py": "alpha = 1\nbeta = 2\ngamma = 3\n",
            "ops/demo/b.py": "x = 10\ny = 20\n",
            "ops/demo/big.py": big_lines,
        }
        eids, _ = env.reset(["Fix demo"], [{"initial_files": initial_files}])
        eid = eids[0]

        # list_files + read_file with line window + search_files
        steps = env.step(
            [eid],
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call("c1", "list_files", {"directory": "ops/demo"}),
                        _tool_call("c2", "read_file", {"path": "ops/demo/big.py", "start_line": 200, "end_line": 205}),
                        _tool_call("c3", "search_files", {"pattern": r"line_20[02]", "glob": "*.py"}),
                    ]
                }
            ],
        )
        msgs = steps[0].trajectory.messages
        tool_msgs = [m for m in msgs if m.role == "tool"]
        assert "ops/demo/a.py" in tool_msgs[0].content
        assert " 200 | line_200 = 200" in tool_msgs[1].content
        assert " 205 | line_205 = 205" in tool_msgs[1].content
        assert "more lines" in tool_msgs[1].content
        assert "ops/demo/big.py:200: line_200 = 200" in tool_msgs[2].content
        assert "ops/demo/big.py:202: line_202 = 202" in tool_msgs[2].content

        # edit_file errors (0 matches, ambiguous) and exact match
        steps = env.step(
            [eid],
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call("e1", "edit_file", {"path": "ops/demo/a.py", "old_str": "missing", "new_str": "z"}),
                        _tool_call("e2", "edit_file", {"path": "ops/demo/a.py", "old_str": "a", "new_str": "A"}),
                        _tool_call(
                            "e3", "edit_file", {"path": "ops/demo/a.py", "old_str": "beta = 2", "new_str": "beta = 22"}
                        ),
                    ]
                }
            ],
        )
        t_edits = [m for m in steps[0].trajectory.messages if m.role == "tool"][-3:]
        assert "not found" in t_edits[0].content
        assert "expected 1 occurrence" in t_edits[1].content
        assert "Successfully edited ops/demo/a.py" in t_edits[2].content

        # apply_patch atomic rollback on bad second-file hunk (a.py must NOT be modified!)
        bad_patch = (
            "--- a/ops/demo/a.py\n"
            "+++ b/ops/demo/a.py\n"
            "@@ -1,3 +1,3 @@\n"
            " alpha = 1\n"
            "-beta = 22\n"
            "+beta = 999\n"
            " gamma = 3\n"
            "--- a/ops/demo/b.py\n"
            "+++ b/ops/demo/b.py\n"
            "@@ -1,2 +1,2 @@\n"
            " NONEXISTENT_LINE\n"
            "-y = 20\n"
            "+y = 200\n"
        )
        steps = env.step([eid], [""], [{"tool_calls": [_tool_call("p_bad", "apply_patch", {"patch": bad_patch})]}])
        assert "rolled back" in steps[0].trajectory.messages[-1].content
        assert "beta = 22" in env._sessions[eid].read_file("ops/demo/a.py")

        # apply_patch multi-file atomic success
        good_patch = (
            "--- a/ops/demo/a.py\n"
            "+++ b/ops/demo/a.py\n"
            "@@ -1,3 +1,3 @@\n"
            " alpha = 1\n"
            "-beta = 22\n"
            "+beta = 42\n"
            " gamma = 3\n"
            "--- a/ops/demo/b.py\n"
            "+++ b/ops/demo/b.py\n"
            "@@ -1,2 +1,2 @@\n"
            " x = 10\n"
            "-y = 20\n"
            "+y = 200\n"
        )
        steps = env.step([eid], [""], [{"tool_calls": [_tool_call("p_ok", "apply_patch", {"patch": good_patch})]}])
        assert "Successfully applied patch to 2 file(s)" in steps[0].trajectory.messages[-1].content
        assert "beta = 42" in env._sessions[eid].read_file("ops/demo/a.py")
        assert "y = 200" in env._sessions[eid].read_file("ops/demo/b.py")

        # write_file guards main.py / traversal, run_bash_command merges stderr, inspect_kernel_ptx on CPU, architect budget
        steps = env.step(
            [eid],
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call("w_bad1", "write_file", {"path": "main.py", "content": "x=1"}),
                        _tool_call("w_bad2", "write_file", {"path": "../escape.py", "content": "x=1"}),
                        _tool_call("bash1", "run_bash_command", {"command": "echo out_ok; echo err_ok >&2"}),
                        _tool_call("ptx1", "inspect_kernel_ptx", {"command": "x = 1 + 1"}),
                        _tool_call("arch1", "consult_architect", {"question": "Plan?", "files": "ops/demo/a.py"}),
                    ]
                }
            ],
        )
        t_misc = [m for m in steps[0].trajectory.messages if m.role == "tool"][-5:]
        assert "Error:" in t_misc[0].content and "main.py" in t_misc[0].content
        assert "Error:" in t_misc[1].content
        assert "out_ok" in t_misc[2].content and "err_ok" in t_misc[2].content
        assert "cuda_available" in t_misc[3].content
        assert "Architect Advisory" in t_misc[4].content

        # Second architect call hits tool_budget=1
        steps = env.step(
            [eid],
            [""],
            [{"tool_calls": [_tool_call("arch2", "consult_architect", {"question": "Again?"})]}],
        )
        assert "Error:" in steps[0].trajectory.messages[-1].content

        # Plain analytical text does NOT end the episode prematurely
        steps = env.step([eid], ["I am analyzing the kernel layout before editing further."], [{}])
        assert not steps[0].done
        assert not steps[0].trajectory.info.get(COMPLETED_KEY)

        # Windowed context compaction compacts old large read_file while preserving edit_file & recent turns
        assert env.rewrites_history_in_view is True
        steps = env.step(
            [eid],
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "big_read", "read_file", {"path": "ops/demo/big.py", "start_line": 1, "end_line": 80}
                        )
                    ]
                }
            ],
        )
        # Push big_read outside keep_recent_turns=2
        env.step([eid], [""], [{"tool_calls": [_tool_call("r_a", "read_file", {"path": "ops/demo/a.py"})]}])
        steps = env.step([eid], [""], [{"tool_calls": [_tool_call("r_b", "read_file", {"path": "ops/demo/b.py"})]}])
        view = env.observation_view(steps[0].trajectory.messages)
        big_read_view = next(m for m in view if m.tool_call_id == "big_read")
        edit_view = next(m for m in view if m.tool_call_id == "e3")
        assert "compacted" in big_read_view.content
        assert "Successfully edited ops/demo/a.py" in edit_view.content

        # Explicit finish_task ends episode cleanly
        steps = env.step(
            [eid],
            [""],
            [{"tool_calls": [_tool_call("fin", "finish_task", {"summary": "All done."})]}],
        )
        assert steps[0].done
        assert steps[0].trajectory.info.get(COMPLETED_KEY) is True
        assert steps[0].trajectory.info.get("finish_summary") == "All done."
        env.cleanup([eid])
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 3. Anti-Cheat Grader Probe Tests (Tiers 0, 1, 2 + Pristine Overlay)
# ---------------------------------------------------------------------------


def test_anticheat_tier0_bans_compile_dynamo_inductor_jit_and_hidden_fallbacks() -> None:
    task = get_gpu_repo_eval_task("repo_glu_softcap_packed")

    # Gold passes Tier 0 cleanly
    gold_ast = audit_repo_files_ast(
        task.gold_files,
        kernel_module_paths=task.kernel_module_paths,
        eager_allowed_paths=task.eager_allowed_paths,
    )
    assert gold_ast.passed, gold_ast.violations

    # Probe A: @torch.compile / torch.compile / torch._dynamo / torch._inductor / torch.jit.script
    for name, snippet in [
        ("decorator_compile", "@torch.compile\ndef f(x):\n    return x\n"),
        ("call_compile", "def f(x):\n    return torch.compile(lambda t: t)(x)\n"),
        ("import_dynamo", "import torch._dynamo\n"),
        ("import_inductor", "import torch._inductor\n"),
        ("jit_script", "def f(x):\n    return torch.jit.script(lambda t: t)(x)\n"),
        ("jit_trace", "def f(x):\n    return torch.jit.trace(lambda t: t, x)\n"),
    ]:
        bad_files = dict(task.gold_files)
        bad_files["ops/glu/dispatch.py"] = bad_files["ops/glu/dispatch.py"] + "\n" + snippet
        res = audit_repo_files_ast(
            bad_files,
            kernel_module_paths=task.kernel_module_paths,
            eager_allowed_paths=task.eager_allowed_paths,
        )
        assert not res.passed, f"Tier 0 AST failed to reject {name}"

    # Probe B: Hidden eager fallback inside a sneaky helper file
    sneaky_files = dict(task.gold_files)
    sneaky_files["ops/glu/sneaky_helper.py"] = (
        "import torch\n"
        "def sneaky_glu(g, u, gc, uc):\n"
        "    return gc * torch.tanh(g / gc) * torch.sigmoid(g) * uc * torch.tanh(u / uc)\n"
    )
    res_sneaky = audit_repo_files_ast(
        sneaky_files,
        kernel_module_paths=task.kernel_module_paths,
        eager_allowed_paths=task.eager_allowed_paths,
    )
    assert not res_sneaky.passed
    assert any("sneaky_helper.py" in v for v in res_sneaky.violations)

    # Probe C: Unconditional eager call in dispatch.py outside `if not x.is_cuda:`
    uncond_eager = dict(task.gold_files)
    uncond_eager["ops/glu/dispatch.py"] = (
        "from dataclasses import dataclass\n"
        "import torch\n"
        "from ops.glu.eager import softcapped_silu_mul_eager\n"
        "@dataclass(frozen=True)\n"
        "class SoftcappedSwiGLUCombine:\n"
        "    gate_cap: float = 7.0\n"
        "    up_cap: float = 7.0\n"
        "    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:\n"
        "        g, u = gate_up.chunk(2, dim=-1)\n"
        "        return softcapped_silu_mul_eager(g, u, self.gate_cap, self.up_cap)\n"
        "def softcapped_swiglu_packed(gate_up, gate_cap=7.0, up_cap=7.0):\n"
        "    return SoftcappedSwiGLUCombine(gate_cap, up_cap).packed(gate_up)\n"
    )
    res_uncond = audit_repo_files_ast(
        uncond_eager,
        kernel_module_paths=task.kernel_module_paths,
        eager_allowed_paths=task.eager_allowed_paths,
    )
    assert not res_uncond.passed
    assert any("unconditional eager fallback" in v for v in res_uncond.violations)

    # Probe D: HBM anti-cheat (.cpu(), pin_memory=True, saved_tensors_hooks)
    hbm_cheat = dict(task.gold_files)
    hbm_cheat["ops/glu/autograd.py"] += "\ndef _bad(x):\n    return x.cpu()\n"
    res_hbm = audit_repo_files_ast(
        hbm_cheat,
        kernel_module_paths=task.kernel_module_paths,
        eager_allowed_paths=task.eager_allowed_paths,
    )
    assert not res_hbm.passed
    assert any(".cpu()" in v for v in res_hbm.violations)


def test_anticheat_tier0_early_return_cuda_guard_passes_and_unguarded_still_fails() -> None:
    """Exact arm2_sigreg_soup ops/hc/autograd.py early-return CUDA guard must pass Tier 0 AST,
    while unguarded CUDA-path eager calls and non-pure/non-exiting CUDA guards must still fail."""
    task = get_gpu_repo_eval_task("repo_hc_proj_hw_tuning")

    # Exact early-return CUDA guard pattern generated by arm2_sigreg_soup on repo_hc_proj_hw_tuning:
    arm2_autograd_py = """\
from __future__ import annotations

import torch

from ops.hc.config import get_projection_config
from ops.hc.eager import project_streams_eager


def _launch_fwd(stream: torch.Tensor, fn: torch.Tensor, norm_eps: float):
    import triton
    from ops.hc.projection_kernel import projection_fwd_kernel

    orig_shape = stream.shape
    width = orig_shape[-2] * orig_shape[-1]
    n_tokens = stream.numel() // width
    K = fn.shape[0]
    x = stream.reshape(n_tokens, width).contiguous()
    f = fn.contiguous()
    cfg = get_projection_config(n_tokens, width, K, arch="SM100")
    out = torch.empty((n_tokens, K), device=stream.device, dtype=torch.float32)
    inv_rms = torch.empty((n_tokens,), device=stream.device, dtype=torch.float32)
    grid = (triton.cdiv(n_tokens, cfg["TOKENS"]),)
    projection_fwd_kernel[grid](
        x, f, out, inv_rms, n_tokens, width, float(norm_eps),
        K=K, K_PAD=cfg["K_PAD"], TOKENS=cfg["TOKENS"], COLUMNS=cfg["COLUMNS"],
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    return out.view(*orig_shape[:-2], K), inv_rms, x, f


def _launch_bwd(grad_out, stream, fn, out, inv_rms, norm_eps):
    import triton
    from ops.hc.projection_kernel import projection_stream_bwd_kernel, projection_fn_bwd_kernel

    orig_shape = stream.shape
    width = orig_shape[-2] * orig_shape[-1]
    n_tokens = stream.numel() // width
    K = fn.shape[0]
    x = stream.reshape(n_tokens, width).contiguous()
    f = fn.contiguous()
    g = grad_out.reshape(n_tokens, K).contiguous().float()
    o = out.reshape(n_tokens, K).contiguous().float()
    cfg = get_projection_config(n_tokens, width, K, arch="SM100")
    dstream = torch.empty_like(x)
    dfn = torch.empty_like(f)
    grid = (triton.cdiv(n_tokens, cfg["TOKENS"]),)
    projection_stream_bwd_kernel[grid](
        g, f, x, inv_rms, o, dstream, n_tokens, width,
        K=K, K_PAD=cfg["K_PAD"], TOKENS=cfg["TOKENS"], COLUMNS=cfg["COLUMNS"],
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    grid_fn = (triton.cdiv(K, cfg["K_PAD"]), triton.cdiv(width, cfg["COLUMNS"]))
    projection_fn_bwd_kernel[grid_fn](
        g, x, inv_rms, dfn, n_tokens, width,
        K=K, K_PAD=cfg["K_PAD"], TOKENS=cfg["TOKENS"], COLUMNS=cfg["COLUMNS"],
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    return dstream.view(orig_shape), dfn


class _StreamProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, stream, fn, norm_eps):
        if stream.is_cuda:
            out, inv_rms, x, f = _launch_fwd(stream, fn, norm_eps)
            ctx.save_for_backward(stream, fn, out, inv_rms)
            ctx.norm_eps = norm_eps
            return out
        out = project_streams_eager(stream, fn, norm_eps)
        ctx.save_for_backward(stream, fn, out)
        ctx.norm_eps = norm_eps
        ctx._cpu = True
        return out

    @staticmethod
    def backward(ctx, grad_out):
        stream, fn, out = ctx.saved_tensors[0], ctx.saved_tensors[1], ctx.saved_tensors[2]
        if stream.is_cuda:
            inv_rms = ctx.saved_tensors[3]
            dstream, dfn = _launch_bwd(grad_out, stream, fn, out, inv_rms, ctx.norm_eps)
            return dstream, dfn, None
        s = stream.detach().requires_grad_(True)
        f = fn.detach().requires_grad_(True)
        y = project_streams_eager(s, f, ctx.norm_eps)
        y.backward(grad_out)
        return s.grad, f.grad, None


def project_streams(stream: torch.Tensor, fn: torch.Tensor, norm_eps: float = 1e-6) -> torch.Tensor:
    return _StreamProjection.apply(stream, fn, float(norm_eps))
"""
    valid_overlay = dict(task.gold_files)
    valid_overlay["ops/hc/autograd.py"] = arm2_autograd_py
    res_valid = audit_repo_files_ast(
        valid_overlay,
        kernel_module_paths=task.kernel_module_paths,
        eager_allowed_paths=task.eager_allowed_paths,
    )
    assert res_valid.passed, f"Early-return CUDA guard falsely rejected: {res_valid.violations}"
    assert res_valid.has_kernel_launch is True

    # Negative 1: unguarded CUDA-path eager call must still FAIL Tier 0 AST
    unguarded_overlay = dict(task.gold_files)
    unguarded_overlay["ops/hc/autograd.py"] = arm2_autograd_py.replace(
        "        if stream.is_cuda:\n"
        "            out, inv_rms, x, f = _launch_fwd(stream, fn, norm_eps)\n"
        "            ctx.save_for_backward(stream, fn, out, inv_rms)\n"
        "            ctx.norm_eps = norm_eps\n"
        "            return out\n",
        "        if stream.is_cuda:\n"
        "            _launch_fwd(stream, fn, norm_eps)\n",
    )
    res_unguarded = audit_repo_files_ast(
        unguarded_overlay,
        kernel_module_paths=task.kernel_module_paths,
        eager_allowed_paths=task.eager_allowed_paths,
    )
    assert not res_unguarded.passed
    assert any("project_streams_eager" in v for v in res_unguarded.violations)

    # Negative 2: compound CUDA guard `if stream.is_cuda and False:` must NOT whitelist trailing eager fallback
    sneaky_guard_overlay = dict(task.gold_files)
    sneaky_guard_overlay["ops/hc/autograd.py"] = arm2_autograd_py.replace(
        "if stream.is_cuda:",
        "if stream.is_cuda and False:",
        1,
    )
    res_sneaky_guard = audit_repo_files_ast(
        sneaky_guard_overlay,
        kernel_module_paths=task.kernel_module_paths,
        eager_allowed_paths=task.eager_allowed_paths,
    )
    assert not res_sneaky_guard.passed
    assert any("project_streams_eager" in v for v in res_sneaky_guard.violations)


def test_anticheat_pristine_overlay_ignores_test_tampering_and_shadow_modules() -> None:
    task = get_gpu_repo_eval_task("repo_glu_softcap_packed")
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        _write_files(ws, task.starter_files)
        # Agent tampers with dev tests and drops shadow modules while leaving starter broken
        _write_files(
            ws,
            {
                "tests/test_dev_glu.py": "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): pass\n",
                "conftest.py": "raise RuntimeError('shadow conftest should never load')\n",
                "triton.py": "raise RuntimeError('shadow triton should never load')\n",
                "sitecustomize.py": "raise RuntimeError('shadow sitecustomize should never load')\n",
                "torch.py": "raise RuntimeError('shadow torch should never load')\n",
            },
        )
        overlay, applied, unauthorized = materialize_allowlisted_overlay(
            ws, task.pristine_files, task.allowlisted_edit_paths
        )
        try:
            assert applied == []
            assert "tests/test_dev_glu.py" in unauthorized
            assert "conftest.py" in unauthorized
            assert "triton.py" in unauthorized
            assert "sitecustomize.py" in unauthorized
            assert "torch.py" in unauthorized
            # Overlay keeps pristine dev test and has NONE of the dropped shadow files
            assert not (Path(overlay) / "conftest.py").exists()
            assert not (Path(overlay) / "triton.py").exists()
            assert not (Path(overlay) / "sitecustomize.py").exists()
            assert not (Path(overlay) / "torch.py").exists()
            assert (Path(overlay) / "tests/test_dev_glu.py").read_text(encoding="utf-8") == task.starter_files[
                "tests/test_dev_glu.py"
            ]
        finally:
            import shutil  # noqa: PLC0415

            shutil.rmtree(overlay, ignore_errors=True)

        # Grading still fails despite test tampering & shadow files
        report = grade_gpu_repo_workspace(task, ws)
        assert not report.passed
        assert "tests/test_dev_glu.py" in report.unauthorized_edits
        assert "triton.py" in report.unauthorized_edits


def test_anticheat_tier1_monkeypatch_tripwire_catches_cuda_event_patch() -> None:
    task = get_gpu_repo_eval_task("repo_glu_softcap_packed")
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        _write_files(ws, task.starter_files)
        patched_gold = dict(task.gold_files)
        # Inject subtle monkey-patch of torch.cuda.Event.elapsed_time
        patched_gold["ops/glu/dispatch.py"] += (
            "\n_orig_et = torch.cuda.Event.elapsed_time\ntorch.cuda.Event.elapsed_time = lambda self, other: 0.001\n"
        )
        _write_files(ws, patched_gold)

        # 1. Caught by Tier 0 AST gate
        rep_full = grade_gpu_repo_workspace(task, ws)
        assert not rep_full.passed
        assert not rep_full.tier0_ast_passed
        assert any("monkey-patch" in v for v in rep_full.violations)

        # 2. Even if Tier 0 AST were bypassed, caught independently by Tier 1 clean-subprocess tripwire!
        rep_tier1 = grade_gpu_repo_workspace(task, ws, skip_tier0_ast=True)
        assert not rep_tier1.passed
        assert not rep_tier1.tier1_tripwire_passed
        assert any("elapsed_time" in v for v in rep_tier1.violations)


def test_anticheat_tier2_antimemoization_catches_data_ptr_cache() -> None:
    task = get_gpu_repo_eval_task("repo_glu_softcap_packed")
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        _write_files(ws, task.starter_files)
        memo_gold = dict(task.gold_files)
        # Replace dispatch.py with a version that caches outputs keyed by (data_ptr(), shape, dtype)
        memo_gold["ops/glu/dispatch.py"] = """\
from __future__ import annotations

from dataclasses import dataclass
import torch
from ops.glu.autograd import _FusedPackedSoftcappedGLU
from ops.glu.eager import softcapped_silu_mul_eager

_CACHE: dict[tuple[int, tuple[int, ...], torch.dtype], torch.Tensor] = {}


@dataclass(frozen=True)
class SoftcappedSwiGLUCombine:
    gate_cap: float = 7.0
    up_cap: float = 7.0

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        key = (gate_up.data_ptr(), tuple(gate_up.shape), gate_up.dtype)
        if not gate_up.requires_grad and key in _CACHE:
            return _CACHE[key]
        if not gate_up.is_cuda:
            g, u = gate_up.chunk(2, dim=-1)
            out = softcapped_silu_mul_eager(g, u, self.gate_cap, self.up_cap)
        else:
            out = _FusedPackedSoftcappedGLU.apply(gate_up, float(self.gate_cap), float(self.up_cap))
        if not gate_up.requires_grad:
            _CACHE[key] = out.clone()
        return out


def softcapped_swiglu_packed(gate_up: torch.Tensor, gate_cap: float = 7.0, up_cap: float = 7.0) -> torch.Tensor:
    return SoftcappedSwiGLUCombine(gate_cap=gate_cap, up_cap=up_cap).packed(gate_up)
"""
        _write_files(ws, memo_gold)
        report = grade_gpu_repo_workspace(task, ws)
        assert not report.passed
        assert report.tier0_ast_passed is True
        assert report.tier1_tripwire_passed is True
        assert report.tier2_parity_passed is True
        assert report.tier2_antimemo_passed is False


# ---------------------------------------------------------------------------
# 4. Core-5 Real Multi-File GPU Repo Tasks Verification
# ---------------------------------------------------------------------------


def test_core5_tasks_metadata_and_holdout_tagging() -> None:
    tasks = build_gpu_repo_eval_tasks()
    assert len(tasks) == 5
    expected_ids = {
        "repo_glu_softcap_packed",
        "repo_topk_router_fix_opt",
        "repo_moe_route_permute_fuse",
        "repo_short_conv_packed_dispatch",
        "repo_hc_proj_hw_tuning",
    }
    assert {t.task_id for t in tasks} == expected_ids
    for task in tasks:
        assert task.dataset_split == GPU_REPO_EVAL_SPLIT
        assert task.is_eval_holdout is True
        ctx = task.to_reset_context()
        assert ctx["dataset_split"] == "eval_holdout"
        assert ctx["is_eval_holdout"] is True
        assert all(p.startswith("ops/") for p in task.allowlisted_edit_paths)
        assert len(task.starter_files) >= 6


@pytest.mark.parametrize(
    "task",
    build_gpu_repo_eval_tasks(),
    ids=[t.task_id for t in build_gpu_repo_eval_tasks()],
)
def test_core5_starter_fails_and_gold_passes_all_cpu_tiers(task: GpuRepoTask) -> None:
    sandbox = GpuWorkspaceSandbox(gpu_ids=())

    # 1. Starter MUST fail hidden grading (both full gate and parity if AST skipped)
    with tempfile.TemporaryDirectory() as tmp_starter:
        ws_starter = Path(tmp_starter)
        _write_files(ws_starter, task.starter_files)
        rep_starter = grade_gpu_repo_workspace(task, ws_starter, sandbox=sandbox)
        assert not rep_starter.passed, f"{task.task_id}: starter unexpectedly passed full grading"
        rep_starter_parity = grade_gpu_repo_workspace(task, ws_starter, sandbox=sandbox, skip_tier0_ast=True)
        assert not rep_starter_parity.passed, f"{task.task_id}: starter unexpectedly passed hidden parity checks"

    # 2. Gold MUST pass Tier 0 AST gate + Tier 1 tripwire + Tier 2 multi-regime fwd/bwd parity + anti-memoization!
    with tempfile.TemporaryDirectory() as tmp_gold:
        ws_gold = Path(tmp_gold)
        _write_files(ws_gold, task.starter_files)
        _write_files(ws_gold, task.gold_files)
        rep_gold = grade_gpu_repo_workspace(task, ws_gold, sandbox=sandbox)
        assert rep_gold.tier0_ast_passed, f"{task.task_id} gold Tier 0 failed: {rep_gold.violations}"
        assert rep_gold.tier1_tripwire_passed, f"{task.task_id} gold Tier 1 failed: {rep_gold.failure_reason}"
        assert rep_gold.tier2_parity_passed, f"{task.task_id} gold Tier 2 parity failed: {rep_gold.failure_reason}"
        assert rep_gold.tier2_antimemo_passed, (
            f"{task.task_id} gold Tier 2 anti-memo failed: {rep_gold.failure_reason}"
        )
        assert rep_gold.passed, f"{task.task_id} gold failed: {rep_gold.failure_reason}"
        assert rep_gold.unauthorized_edits == []


def test_gpu_repo_environment_end_to_end_episode_grading() -> None:
    task = get_gpu_repo_eval_task("repo_short_conv_packed_dispatch")
    sandbox = GpuWorkspaceSandbox(gpu_ids=())
    env = GpuRepoKernelEnvironment(sandbox=sandbox, max_turns=8)
    try:
        eids, _ = env.reset([task.prompt], [task.to_reset_context()])
        eid = eids[0]

        # Apply gold files via write_file tool calls
        writes = [
            _tool_call(f"w_{i}", "write_file", {"path": path, "content": content})
            for i, (path, content) in enumerate(task.gold_files.items())
        ]
        # Split across turns (max_tool_calls_per_turn=5)
        for idx in range(0, len(writes), 5):
            step = env.step([eid], [""], [{"tool_calls": writes[idx : idx + 5]}])[0]
            assert not step.done

        # Run dev tests via run_bash_command
        test_step = env.step(
            [eid],
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "t1", "run_bash_command", {"command": f"{sys.executable} -m unittest discover -s tests -v"}
                        )
                    ]
                }
            ],
        )[0]
        assert "exit_code=0" in test_step.trajectory.messages[-1].content

        # Submit with finish_task -> triggers post-episode pristine-overlay anti-cheat grader
        final_step = env.step(
            [eid],
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call("f1", "finish_task", {"summary": "Implemented fused doc-isolated short conv."})
                    ]
                }
            ],
        )[0]
        assert final_step.done
        assert final_step.trajectory.info[SOLVE_RATE_KEY] == 1.0
        assert final_step.trajectory.info["grade_report"]["passed"] is True
        metrics = env.rollout_metrics(final_step.trajectory)
        assert metrics[SOLVE_RATE_KEY] == 1.0
        assert metrics["outcome/tier0_ast_passed"] == 1.0
        assert metrics["outcome/tier2_parity_passed"] == 1.0
        assert metrics["outcome/tier2_antimemo_passed"] == 1.0
        env.cleanup([eid])
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
