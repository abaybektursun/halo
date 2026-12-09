"""GPU-aware local subprocess sandbox with exclusive GPU slot pooling and external compiler caches.

Subclasses :class:`LocalSubprocessSandbox` for CUDA/Triton workloads:
  - Forces ``RLIMIT_AS`` off (``memory_limit_mb=0``, ``compile_memory_limit_mb=0``) so CUDA UVA never aborts.
  - Defaults to generous wall-clock timeout (120 s) and 512 MiB ``RLIMIT_FSIZE``, relying on wall-clock timeout
    + ``killpg`` instead of ``RLIMIT_CPU`` (avoiding multi-threaded ``ptxas``/``nvcc`` ``SIGXCPU`` kills) and
    leaving ``RLIMIT_NPROC`` unset on shared non-root hosts.
  - Passes through a strict GPU toolchain env allowlist with ``CUDA_VISIBLE_DEVICES`` pinned to an exclusively
    acquired :class:`GpuSlotPool` slot.
  - Places ``TRITON_CACHE_DIR``, ``TORCHINDUCTOR_CACHE_DIR``, and ``TORCH_EXTENSIONS_DIR`` in a per-session temp
    directory outside ``workdir`` so workspace file listings and diffs stay clean, removing it on ``close()``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import queue
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from typing import Any

from halo.environments.sandbox.languages import LanguageSpec, require_language
from halo.environments.sandbox.limits import Limits, build_program_env, resolve_rlimits
from halo.environments.sandbox.local import (
    _ULIMIT_OPTIONS,
    LocalSession,
    LocalSubprocessSandbox,
    _start_marked,
    _start_marker,
    sandbox_execution_gate,
)
from halo.environments.sandbox.results import (
    COMMAND_NOT_FOUND_RETURNCODE,
    SandboxResult,
    compile_failure_verdict,
    compile_limit_verdict,
)
from halo.environments.sandbox.workspace import Workspace

logger = logging.getLogger(__name__)

GPU_DEFAULT_TIMEOUT = 120.0
GPU_DEFAULT_FILE_LIMIT_BYTES = 512 * 1024 * 1024  # 512 MiB

GPU_ENV_ALLOWLIST: tuple[str, ...] = (
    "CUDA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
    "LIBRARY_PATH",
    "CUDA_HOME",
    "CUDA_PATH",
    "CUDA_ARCH_LIST",
    "TORCH_CUDA_ARCH_LIST",
    "CUDA_MODULE_LOADING",
    "CUDA_DEVICE_MAX_CONNECTIONS",
    "_CUDA_COMPAT_PATH",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_CTK_LIBCUDA_DIR",
    "NVIDIA_DRIVER_CAPABILITIES",
    "TRITON_PTXAS_PATH",
    "TRITON_NVDISASM_PATH",
    "TRITON_CUOBJDUMP_PATH",
    "TRITON_CUDART_PATH",
    "TRITON_CUDACRT_PATH",
    "TRITON_CUPTI_INCLUDE_PATH",
    "TRITON_CUPTI_LIB_PATH",
    "TRITON_LIBCUDA_PATH",
    "CC",
    "CXX",
    "PATH",
)


def resolve_gpu_ids(gpu_ids: Sequence[int | str] | None = None) -> tuple[str, ...]:
    """Resolve explicit GPU IDs, ``CUDA_VISIBLE_DEVICES``, or a default single-device slot.

    Passing an empty sequence ``gpu_ids=()`` (or ``CUDA_VISIBLE_DEVICES=""`` / ``"-1"``) selects CPU-only mode
    where :class:`GpuSlotPool` yields ``None`` without touching CUDA.
    """
    if gpu_ids is not None:
        return tuple(str(g).strip() for g in gpu_ids if str(g).strip() != "")

    raw_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw_env is not None:
        cleaned = raw_env.strip()
        if not cleaned or cleaned.lower() in ("-1", "none", "void"):
            return ()
        return tuple(part.strip() for part in cleaned.split(",") if part.strip())

    return ("0",)


class GpuSlotPool:
    """Thread- and async-safe exclusive pool of GPU device IDs (with CPU-only ``gpu_ids=()`` mode)."""

    def __init__(self, gpu_ids: Sequence[int | str] | None = None) -> None:
        self._gpu_ids: tuple[str, ...] = resolve_gpu_ids(gpu_ids)
        self._queue: queue.Queue[str] = queue.Queue()
        for gid in self._gpu_ids:
            self._queue.put(gid)
        self._lock = threading.Lock()
        self._in_use: set[str] = set()
        # CPU-only mode still serializes exclusive acquisitions per pool instance if callers rely on mutual exclusion.
        self._cpu_semaphore = threading.BoundedSemaphore(1)

    @property
    def gpu_ids(self) -> tuple[str, ...]:
        """Configured GPU device IDs (empty tuple in CPU-only mode)."""
        return self._gpu_ids

    @property
    def is_cpu_only(self) -> bool:
        """True when configured with zero GPU slots (CI / CPU-only mode)."""
        return len(self._gpu_ids) == 0

    def available_count(self) -> int:
        """Number of GPU slots currently idle (0 in CPU-only mode)."""
        return self._queue.qsize()

    def acquire_slot(self, timeout: float | None = None) -> str | None:
        """Exclusively acquire one GPU ID, or ``None`` in CPU-only mode."""
        if self.is_cpu_only:
            acquired = self._cpu_semaphore.acquire(timeout=-1 if timeout is None else timeout)
            if not acquired:
                raise TimeoutError(f"Timed out waiting {timeout}s for CPU-only execution slot")
            return None
        try:
            gid = self._queue.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(f"Timed out waiting {timeout}s for an available GPU slot from {self._gpu_ids}") from exc
        with self._lock:
            self._in_use.add(gid)
        return gid

    def release_slot(self, gpu_id: str | None) -> None:
        """Return a previously acquired slot to the pool (idempotent against accidental double-release)."""
        if self.is_cpu_only:
            if gpu_id is not None:
                raise ValueError(f"Cannot release GPU slot {gpu_id!r} to a CPU-only GpuSlotPool")
            with contextlib.suppress(ValueError):
                self._cpu_semaphore.release()
            return
        if gpu_id is None:
            return
        with self._lock:
            if gpu_id not in self._in_use:
                return
            self._in_use.remove(gpu_id)
        self._queue.put(gpu_id)

    @contextmanager
    def acquire(self, timeout: float | None = None) -> Iterator[str | None]:
        """Synchronous exclusive context manager yielding a GPU device ID (or ``None`` in CPU-only mode)."""
        gid = self.acquire_slot(timeout=timeout)
        try:
            yield gid
        finally:
            self.release_slot(gid)

    @asynccontextmanager
    async def acquire_async(self, timeout: float | None = None) -> AsyncIterator[str | None]:
        """Async-safe exclusive context manager that waits off the event loop."""
        gid = await asyncio.to_thread(self.acquire_slot, timeout)
        try:
            yield gid
        finally:
            self.release_slot(gid)


def _make_external_cache_dir() -> str:
    root = tempfile.mkdtemp(prefix="halo_gpu_cache_")
    for sub in ("triton", "inductor", "torch_extensions", "tmp", "xdg_cache"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    return root


class GpuWorkspaceSandbox(LocalSubprocessSandbox):
    """Local subprocess sandbox tuned for multi-file CUDA/Triton kernel workspaces.

    Unlike :class:`LocalSubprocessSandbox`, this disables ``RLIMIT_AS`` (preventing CUDA UVA reservation crashes),
    optionally disables ``RLIMIT_CPU`` and ``RLIMIT_NPROC``, widens ``RLIMIT_FSIZE`` to 512 MiB, pins each run to an
    exclusively acquired :class:`GpuSlotPool` device, and directs Triton/Inductor/torch-extension caches to a temp
    directory outside ``workdir``.
    """

    def __init__(
        self,
        *,
        gpu_pool: GpuSlotPool | None = None,
        gpu_ids: Sequence[int | str] | None = None,
        timeout: float = GPU_DEFAULT_TIMEOUT,
        compile_timeout: float = GPU_DEFAULT_TIMEOUT,
        file_limit_bytes: int = GPU_DEFAULT_FILE_LIMIT_BYTES,
        disable_cpu_rlimit: bool = True,
        disable_nproc_rlimit: bool = True,
        extra_env_allowlist: Sequence[str] = (),
        memory_limit_mb: int = 0,
        compile_memory_limit_mb: int = 0,
    ) -> None:
        if memory_limit_mb != 0 or compile_memory_limit_mb != 0:
            logger.warning(
                "GpuWorkspaceSandbox forces memory_limit_mb=0 and compile_memory_limit_mb=0 "
                "(got %s, %s) to avoid CUDA UVA RLIMIT_AS crashes.",
                memory_limit_mb,
                compile_memory_limit_mb,
            )
        super().__init__(
            memory_limit_mb=0,
            compile_timeout=float(compile_timeout),
            compile_memory_limit_mb=0,
        )
        self.default_timeout = float(timeout)
        self.file_limit_bytes = int(file_limit_bytes)
        self.disable_cpu_rlimit = bool(disable_cpu_rlimit)
        self.disable_nproc_rlimit = bool(disable_nproc_rlimit)
        self.env_allowlist: tuple[str, ...] = tuple(dict.fromkeys((*GPU_ENV_ALLOWLIST, *extra_env_allowlist)))
        self.gpu_pool = gpu_pool if gpu_pool is not None else GpuSlotPool(gpu_ids=gpu_ids)

    def open_session(self) -> GpuWorkspaceSession:
        return GpuWorkspaceSession(self._new_workspace(), self, cache_dir=_make_external_cache_dir())

    def _effective_rlimits(self, limits: Limits) -> dict[int, int]:
        adjusted = Limits(
            cpu_seconds=limits.cpu_seconds,
            file_bytes=self.file_limit_bytes,
            memory_bytes=None,
            stack_bytes=None,
            processes=None if self.disable_nproc_rlimit else limits.processes,
        )
        resolved = resolve_rlimits(adjusted)
        # Always enforce no address-space cap on GPU sandboxes.
        resolved.pop(resource.RLIMIT_AS, None)
        if self.disable_cpu_rlimit:
            resolved.pop(resource.RLIMIT_CPU, None)
        if self.disable_nproc_rlimit:
            resolved.pop(resource.RLIMIT_NPROC, None)
        return resolved

    def _limit_wrap_gpu(self, argv: list[str], limits: Limits) -> list[str]:
        settings = []
        for kind, value in self._effective_rlimits(limits).items():
            option, unit = _ULIMIT_OPTIONS[kind]
            settings.append(f"ulimit -{option} {value // unit}")
        if not settings:
            return argv
        return ["/bin/bash", "-c", "; ".join(settings) + '; exec "$@"', "halo-gpu-sandbox", *argv]

    def build_gpu_env(
        self,
        workdir: str,
        *,
        cache_dir: str,
        gpu_id: str | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Build child environment with GPU allowlist passthrough and external cache dirs outside ``workdir``."""
        env: dict[str, str] = build_program_env(workdir)
        for key in self.env_allowlist:
            val = os.environ.get(key)
            if val is not None:
                env[key] = val
        env.setdefault("PATH", os.environ.get("PATH", "/usr/bin:/bin"))

        if self.gpu_pool.is_cpu_only:
            env["CUDA_VISIBLE_DEVICES"] = ""
        elif gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        triton_dir = os.path.join(cache_dir, "triton")
        inductor_dir = os.path.join(cache_dir, "inductor")
        ext_dir = os.path.join(cache_dir, "torch_extensions")
        tmp_dir = os.path.join(cache_dir, "tmp")
        xdg_dir = os.path.join(cache_dir, "xdg_cache")
        for d in (triton_dir, inductor_dir, ext_dir, tmp_dir, xdg_dir):
            os.makedirs(d, exist_ok=True)

        env["TRITON_CACHE_DIR"] = triton_dir
        env["TORCHINDUCTOR_CACHE_DIR"] = inductor_dir
        env["TORCH_EXTENSIONS_DIR"] = ext_dir
        env["TMPDIR"] = tmp_dir
        env["XDG_CACHE_HOME"] = xdg_dir
        if extra_env:
            env.update(extra_env)
        return env

    def _compile_with_env(self, workdir: str, spec: LanguageSpec, env: dict[str, str]) -> SandboxResult | None:
        compile_argv = self._limit_wrap_gpu(
            self._wrap_command(list(spec.compile_argv or ()), workdir),
            self.limits.for_build(),
        )
        with sandbox_execution_gate.slot():
            stdout, stderr, returncode, timed_out = self._run_in_new_session(
                compile_argv,
                stdin="",
                timeout=self.limits.compile_timeout,
                cwd=workdir,
                env=env,
            )
        if timed_out:
            return compile_limit_verdict(f"compilation timed out after {self.limits.compile_timeout:g} s")
        if returncode == COMMAND_NOT_FOUND_RETURNCODE:
            return SandboxResult(error=f"compiler not found: {spec.compile_argv[0]!r}", stderr=stderr.strip())
        if returncode != 0:
            return compile_failure_verdict(stderr, stdout, returncode)
        return None

    def _run_gpu_program(
        self,
        workdir: str,
        spec: LanguageSpec,
        *,
        stdin: str,
        timeout: float,
        cache_dir: str,
        extra_env: dict[str, str] | None = None,
    ) -> SandboxResult:
        with self.gpu_pool.acquire() as gpu_id:
            env = self.build_gpu_env(workdir, cache_dir=cache_dir, gpu_id=gpu_id, extra_env=extra_env)
            with sandbox_execution_gate.slot(), _start_marker() as started:
                run_argv = self._wrap_command(_start_marked(self._run_argv(spec), started[1]), workdir)
                run_argv = self._limit_wrap_gpu(run_argv, self.limits.for_run(spec, timeout))
                stdout, stderr, returncode, timed_out = self._run_in_new_session(
                    run_argv,
                    stdin=stdin,
                    timeout=timeout,
                    cwd=workdir,
                    env=env,
                    started=started,
                )
        return self._program_result(stdout, stderr, returncode, timed_out)

    def _run_program(self, workdir: str, spec: LanguageSpec, *, stdin: str, timeout: float) -> SandboxResult:
        cache_dir = _make_external_cache_dir()
        try:
            return self._run_gpu_program(workdir, spec, stdin=stdin, timeout=timeout, cache_dir=cache_dir)
        finally:
            shutil.rmtree(cache_dir, ignore_errors=True)

    def probe_cuda_health(self, *, gpu_id: str | None = None, timeout: float = 15.0) -> dict[str, Any]:
        """Lightweight CUDA health probe; returns a healthy CPU-only report when CUDA is unavailable."""
        if self.gpu_pool.is_cpu_only:
            return {
                "cuda_available": False,
                "healthy": True,
                "gpu_id": None,
                "device_name": None,
                "detail": "cpu_only_pool",
            }
        try:
            import torch  # noqa: PLC0415 — optional runtime check without heavy import cost on non-torch callers
        except ImportError:
            return {
                "cuda_available": False,
                "healthy": True,
                "gpu_id": gpu_id,
                "device_name": None,
                "detail": "torch_not_installed",
            }
        if not torch.cuda.is_available():
            return {
                "cuda_available": False,
                "healthy": True,
                "gpu_id": gpu_id,
                "device_name": None,
                "detail": "cuda_unavailable",
            }

        probe_script = (
            "import json, torch\n"
            "avail = torch.cuda.is_available()\n"
            "if not avail:\n"
            "    print(json.dumps({'cuda_available': False, 'healthy': True, 'device_name': None}))\n"
            "else:\n"
            "    x = torch.ones((64,), device='cuda', dtype=torch.float32)\n"
            "    y = (x * 2.0).sum()\n"
            "    torch.cuda.synchronize()\n"
            "    name = torch.cuda.get_device_name(0)\n"
            "    cap = torch.cuda.get_device_capability(0)\n"
            "    ok = abs(float(y.item()) - 128.0) < 1e-4\n"
            "    print(json.dumps({'cuda_available': True, 'healthy': ok, 'device_name': name, "
            "'capability': list(cap)}))\n"
        )
        cache_dir = _make_external_cache_dir()
        try:
            env = self.build_gpu_env(cache_dir, cache_dir=cache_dir, gpu_id=gpu_id)
            proc = subprocess.run(
                [sys.executable, "-c", probe_script],
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode != 0:
                return {
                    "cuda_available": True,
                    "healthy": False,
                    "gpu_id": gpu_id,
                    "device_name": None,
                    "detail": (proc.stderr or proc.stdout).strip()[:500],
                }
            import json  # noqa: PLC0415

            data = json.loads(proc.stdout.strip().splitlines()[-1])
            data["gpu_id"] = gpu_id
            data["detail"] = "ok"
            return data
        except Exception as exc:
            return {
                "cuda_available": True,
                "healthy": False,
                "gpu_id": gpu_id,
                "device_name": None,
                "detail": f"{type(exc).__name__}: {exc}",
            }
        finally:
            shutil.rmtree(cache_dir, ignore_errors=True)


class GpuWorkspaceSession(LocalSession):
    """Persistent GPU workspace session with dedicated external compiler/Inductor caches cleaned up on close."""

    def __init__(self, workspace: Workspace, executor: GpuWorkspaceSandbox, *, cache_dir: str) -> None:
        super().__init__(workspace, executor)
        self._gpu_executor = executor
        self._cache_dir = cache_dir

    @property
    def cache_dir(self) -> str:
        """External per-session cache directory (outside ``workdir``)."""
        return self._cache_dir

    def run(
        self,
        code: str,
        *,
        stdin: str = "",
        timeout: float | None = None,
        language: str = "python",
        files: dict[str, str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> SandboxResult:
        eff_timeout = self._gpu_executor.default_timeout if timeout is None else float(timeout)
        spec, refused = self._ready_gpu(code, language, files, extra_env=extra_env)
        if refused is not None:
            return refused
        assert spec is not None
        result = self._gpu_executor._run_gpu_program(
            self.workdir,
            spec,
            stdin=stdin,
            timeout=eff_timeout,
            cache_dir=self._cache_dir,
            extra_env=extra_env,
        )
        return self._ensure_workspace() or result

    def _ready_gpu(
        self,
        code: str,
        language: str,
        files: dict[str, str] | None,
        *,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[LanguageSpec | None, SandboxResult | None]:
        try:
            spec = require_language(language)
        except ValueError as exc:
            return None, SandboxResult(error=str(exc))
        broken = self._ensure_workspace()
        if broken is not None:
            return spec, broken
        key = (spec.name, code, tuple(sorted((files or {}).items())))
        if spec.is_compiled and self._build is not None and self._build[0] == key:
            return spec, self._build[1]
        self._build = None
        self.workspace.restore_owner_access()
        refused = self._gpu_executor._write_sources(self.workspace, spec, code, files)
        if refused is not None:
            return spec, refused
        if spec.is_compiled:
            env = self._gpu_executor.build_gpu_env(self.workdir, cache_dir=self._cache_dir, extra_env=extra_env)
            failure = self._gpu_executor._compile_with_env(self.workdir, spec, env)
            self._build = (key, failure)
        else:
            failure = None
        self._prepared = self.workspace.record()
        return spec, failure

    def close(self) -> None:
        """Remove both the workspace and external cache directory cleanly (idempotent)."""
        if self._cache_dir:
            shutil.rmtree(self._cache_dir, ignore_errors=True)
        super().close()
