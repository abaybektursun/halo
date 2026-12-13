#!/usr/bin/env python
"""Verify native C99 packer and BPE cache selection skips noexec and read-only mounts before invoking gcc."""

from __future__ import annotations

import os
import subprocess
import tempfile
from types import SimpleNamespace

import pytest

from halo.data.pipeline import bfd_packer, bpe_encoder

_NATIVE_MODULES = (bfd_packer, bpe_encoder)


def _fake_statvfs(flag_for_path):
    real_statvfs = os.statvfs

    def _statvfs(path: str):
        flag = flag_for_path(os.path.abspath(path))
        if flag is None:
            return real_statvfs(path)
        return SimpleNamespace(f_flag=flag)

    return _statvfs


@pytest.mark.parametrize("mod", _NATIVE_MODULES, ids=["bfd_packer", "bpe_encoder"])
def test_is_exec_writable_dir_checks_mount_flags_and_walks_ancestors(mod, monkeypatch, tmp_path) -> None:
    exec_dir = tmp_path / "exec_dir"
    exec_dir.mkdir()
    noexec_dir = tmp_path / "noexec_dir"
    noexec_dir.mkdir()
    rdonly_dir = tmp_path / "rdonly_dir"
    rdonly_dir.mkdir()
    both_dir = tmp_path / "both_dir"
    both_dir.mkdir()
    regular_file = tmp_path / "not_a_dir"
    regular_file.write_text("x", encoding="utf-8")

    flags_by_dir = {
        str(exec_dir): 0,
        str(noexec_dir): getattr(os, "ST_NOEXEC", 0),
        str(rdonly_dir): getattr(os, "ST_RDONLY", 0),
        str(both_dir): getattr(os, "ST_NOEXEC", 0) | getattr(os, "ST_RDONLY", 0),
    }
    monkeypatch.setattr(os, "statvfs", _fake_statvfs(flags_by_dir.get))

    assert mod._is_exec_writable_dir(str(exec_dir))
    assert mod._is_exec_writable_dir(str(exec_dir / "nested" / "halo_native"))
    assert not mod._is_exec_writable_dir(str(noexec_dir))
    assert not mod._is_exec_writable_dir(str(noexec_dir / "nested" / "halo_native"))
    assert not mod._is_exec_writable_dir(str(rdonly_dir))
    assert not mod._is_exec_writable_dir(str(both_dir))
    assert not mod._is_exec_writable_dir(str(regular_file))

    def _raising_statvfs(_path: str):
        raise OSError("statvfs unavailable")

    monkeypatch.setattr(os, "statvfs", _raising_statvfs)
    assert not mod._is_exec_writable_dir(str(exec_dir))


@pytest.mark.parametrize("mod", _NATIVE_MODULES, ids=["bfd_packer", "bpe_encoder"])
def test_compile_and_load_skips_noexec_tmpdir_before_gcc(mod, monkeypatch, tmp_path) -> None:
    noexec_tmp = tmp_path / "noexec_tmp"
    noexec_tmp.mkdir()
    rdonly_root = tmp_path / "rdonly_root"
    rdonly_root.mkdir()
    exec_xdg = tmp_path / "exec_xdg"
    exec_xdg.mkdir()

    monkeypatch.delenv("HALO_NATIVE_CACHE_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("TMPDIR", str(noexec_tmp))
    monkeypatch.setenv("XDG_CACHE_HOME", str(exec_xdg))
    monkeypatch.setenv("HALO_DATA_ROOT", str(rdonly_root))
    monkeypatch.setattr(tempfile, "tempdir", None)

    def _flag_for(path: str) -> int | None:
        if path.startswith(str(noexec_tmp)):
            return os.ST_NOEXEC
        if path.startswith(str(rdonly_root)):
            return os.ST_RDONLY
        if path.startswith(str(exec_xdg)):
            return 0
        return os.ST_RDONLY

    monkeypatch.setattr(os, "statvfs", _fake_statvfs(_flag_for))

    real_run = subprocess.run
    gcc_calls: list[list[str]] = []

    def _spy_run(cmd, *args, **kwargs):
        gcc_calls.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _spy_run)

    lib = mod._compile_and_load()
    assert lib is not None, f"{mod.__name__} failed to compile/load into exec XDG cache"
    assert gcc_calls, "expected at least one gcc invocation into exec XDG cache"
    out_paths = [cmd[cmd.index("-o") + 1] for cmd in gcc_calls]
    assert all(p.startswith(str(exec_xdg / "halo_native")) for p in out_paths), f"unexpected gcc outputs: {out_paths}"
    assert len({os.path.dirname(p) for p in out_paths}) == 1, f"compiled into multiple dirs: {out_paths}"
    assert list(noexec_tmp.iterdir()) == [], "noexec TMPDIR should remain untouched"

    so_files = list((exec_xdg / "halo_native").rglob("*.so"))
    assert len(so_files) == 1 and so_files[0].is_file()


@pytest.mark.parametrize("mod", _NATIVE_MODULES, ids=["bfd_packer", "bpe_encoder"])
def test_compile_and_load_falls_back_to_halo_data_root_when_tmp_and_xdg_blocked(mod, monkeypatch, tmp_path) -> None:
    noexec_tmp = tmp_path / "noexec_tmp"
    noexec_tmp.mkdir()
    rdonly_xdg = tmp_path / "rdonly_xdg"
    rdonly_xdg.mkdir()
    exec_data_root = tmp_path / "exec_data_root"
    exec_data_root.mkdir()

    monkeypatch.delenv("HALO_NATIVE_CACHE_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("TMPDIR", str(noexec_tmp))
    monkeypatch.setenv("XDG_CACHE_HOME", str(rdonly_xdg))
    monkeypatch.setenv("HALO_DATA_ROOT", str(exec_data_root))
    monkeypatch.setattr(tempfile, "tempdir", None)

    def _flag_for(path: str) -> int | None:
        if path.startswith(str(noexec_tmp)):
            return os.ST_NOEXEC
        if path.startswith(str(rdonly_xdg)):
            return os.ST_RDONLY
        if path.startswith(str(exec_data_root)):
            return 0
        return os.ST_RDONLY

    monkeypatch.setattr(os, "statvfs", _fake_statvfs(_flag_for))

    real_run = subprocess.run
    gcc_calls: list[list[str]] = []

    def _spy_run(cmd, *args, **kwargs):
        gcc_calls.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _spy_run)

    lib = mod._compile_and_load()
    assert lib is not None
    assert gcc_calls
    out_paths = [cmd[cmd.index("-o") + 1] for cmd in gcc_calls]
    assert all(p.startswith(str(exec_data_root / "halo_native")) for p in out_paths)
    assert len({os.path.dirname(p) for p in out_paths}) == 1
    assert list(noexec_tmp.iterdir()) == []
    assert list(rdonly_xdg.iterdir()) == []
    so_files = list((exec_data_root / "halo_native").rglob("*.so"))
    assert len(so_files) == 1 and so_files[0].is_file()


@pytest.mark.parametrize("mod", _NATIVE_MODULES, ids=["bfd_packer", "bpe_encoder"])
def test_compile_and_load_never_invokes_gcc_when_all_roots_blocked(mod, monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("HALO_NATIVE_CACHE_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(os, "statvfs", _fake_statvfs(lambda _path: os.ST_NOEXEC))

    gcc_calls: list[list[str]] = []

    def _fail_if_called(cmd, *args, **kwargs):
        gcc_calls.append(list(cmd))
        raise AssertionError("gcc should not be invoked when all candidate roots are noexec")

    monkeypatch.setattr(subprocess, "run", _fail_if_called)

    assert mod._compile_and_load() is None
    assert gcc_calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
