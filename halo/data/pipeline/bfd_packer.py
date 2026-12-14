"""Zero-copy PyArrow + pure-C99 BFD-FIFO sequence packer with lazy compile and TRL Python fallback."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
import pyarrow as pa
from trl.data_utils import _pack_bfd as _trl_pack_bfd

from halo.env import env_str
from halo.hardware import available_cpu_count
from halo.log import warn_once

# Guard before any native call in subprocesses spawned after import.
os.environ.setdefault("OMP_WAIT_POLICY", "passive")

logger = logging.getLogger(__name__)

_C_SOURCE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "is_bfd_fifo.c")
_OVERFLOW_MODES = {"truncate": 0, "split": 1}
_STRATEGY_OVERFLOW = {"bfd": ("truncate", 0), "bfd_split": ("split", 1)}

_ERR_MESSAGES = {
    -1: "Offsets must be non-decreasing",
    -2: "Invalid arguments for native BFD packing",
    -3: "Packed sequence exceeds int32 offset range (use LargeListArray)",
    -4: "Failed to allocate native packed Arrow buffers",
}

_tls = threading.local()
_warned: set[str] = set()


class _ArrowPackedResult(ctypes.Structure):
    _fields_ = [
        ("nbins", ctypes.c_int64),
        ("total_pieces", ctypes.c_int64),
        ("total_tokens", ctypes.c_int64),
        ("out_offsets_i32", ctypes.c_void_p),
        ("out_offsets_i64", ctypes.c_void_p),
        ("seq_len_offsets", ctypes.c_void_p),
        ("seq_len_vals_i32", ctypes.c_void_p),
        ("seq_len_vals_i64", ctypes.c_void_p),
        ("col_values", ctypes.POINTER(ctypes.c_void_p)),
        ("num_cols", ctypes.c_int32),
        ("t_pass1_ns", ctypes.c_int64),
        ("t_machine_ns", ctypes.c_int64),
        ("t_scatter_ns", ctypes.c_int64),
        ("T_records", ctypes.c_int64),
        ("D_distinct", ctypes.c_int64),
        ("path_used", ctypes.c_int32),
        ("threads_used", ctypes.c_int32),
        ("status", ctypes.c_int32),
    ]


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    ptr = ctypes.c_void_p
    i64 = ctypes.c_int64
    i32 = ctypes.c_int32

    lib.halo_ws_new.restype = ptr
    lib.halo_ws_new.argtypes = []
    lib.halo_ws_free.restype = None
    lib.halo_ws_free.argtypes = [ptr]
    lib.halo_free_buffer.restype = None
    lib.halo_free_buffer.argtypes = [ptr]
    lib.halo_result_free_struct.restype = None
    lib.halo_result_free_struct.argtypes = [ctypes.POINTER(_ArrowPackedResult)]

    lib.halo_pack_bfd_arrow.restype = i32
    lib.halo_pack_bfd_arrow.argtypes = [
        ptr,
        ptr,
        i32,
        i64,
        i64,
        i32,
        ptr,
        i64,
        i32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(i32),
        i32,
        i32,
        ctypes.POINTER(_ArrowPackedResult),
    ]
    lib.halo_pack_bfd_batches_arrow.restype = i32
    lib.halo_pack_bfd_batches_arrow.argtypes = [
        ptr,
        i32,
        i64,
        i64,
        i32,
        i64,
        ptr,
        i64,
        i32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(i32),
        i32,
        ctypes.POINTER(_ArrowPackedResult),
    ]
    lib.halo_pack_bfd_batches_chunked_arrow.restype = i32
    lib.halo_pack_bfd_batches_chunked_arrow.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(i64),
        i32,
        i64,
        i32,
        i64,
        i32,
        i32,
        ctypes.POINTER(_ArrowPackedResult),
    ]
    lib.halo_pack_bfd_to_arrow_files.restype = i32
    lib.halo_pack_bfd_to_arrow_files.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(i64),
        i32,
        i64,
        i32,
        i64,
        i32,
        ctypes.c_char_p,
        ctypes.c_char_p,
        i32,
        i32,
        ctypes.POINTER(i64),
        ctypes.POINTER(i64),
    ]
    return lib


def _is_exec_writable_dir(path: str) -> bool:
    """Return True if ``path`` (or its nearest existing ancestor) sits on a writable, executable mount."""
    cur = os.path.abspath(path)
    while not os.path.exists(cur):
        parent = os.path.dirname(cur)
        if parent == cur:
            return False
        cur = parent
    if not os.path.isdir(cur):
        return False
    statvfs = getattr(os, "statvfs", None)
    if statvfs is None:
        return True
    try:
        flags = statvfs(cur).f_flag
    except OSError:
        return False
    disallowed = getattr(os, "ST_NOEXEC", 0) | getattr(os, "ST_RDONLY", 0)
    return (flags & disallowed) == 0


def _candidate_cache_roots() -> list[str]:
    """Return candidate directories for compiling/dlopen'ing the shared library.

    Tries TMPDIR first (preserving default temp-only hygiene when `/tmp` is
    executable), then falls back to mounted writable volumes (`XDG_CACHE_HOME`,
    `HALO_DATA_ROOT`, `HOME/.cache`, `HF_HOME`) when containerized reruns
    (`docker run --read-only --tmpfs /tmp`) mount `/tmp` with `noexec`.
    """
    candidates: list[str] = []
    explicit = (env_str("HALO_NATIVE_CACHE_DIR") or "").strip()
    if explicit:
        candidates.append(explicit)
    candidates.append(tempfile.gettempdir())
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        candidates.append(os.path.join(xdg_cache, "halo_native"))
    halo_data_root = (env_str("HALO_DATA_ROOT") or "").strip()
    if halo_data_root:
        candidates.append(os.path.join(halo_data_root, "halo_native"))
    home = os.path.expanduser("~")
    if home and home != "~":
        candidates.append(os.path.join(home, ".cache", "halo_native"))
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        candidates.append(os.path.join(hf_home, "halo_native"))
    deduped: list[str] = []
    seen: set[str] = set()
    for path in candidates:
        norm = os.path.abspath(path)
        if norm not in seen:
            seen.add(norm)
            deduped.append(norm)
    return deduped


def _compile_and_load(cxx: str | None = None) -> ctypes.CDLL | None:
    """Compile the native BFD-FIFO shared library once into an exec-capable cache dir; return None if unavailable."""
    compiler = (
        shutil.which(cxx) if cxx is not None else (shutil.which("gcc") or shutil.which("cc") or shutil.which("g++"))
    )
    if compiler is None:
        warn_once(
            logger,
            _warned,
            "missing_compiler",
            "C compiler gcc not found; native BFD-FIFO sequence packer disabled, using TRL Python fallback.",
        )
        return None
    try:
        with open(_C_SOURCE_PATH, "rb") as handle:
            src_hash = hashlib.sha256(handle.read()).hexdigest()[:16]
    except Exception as exc:
        warn_once(
            logger,
            _warned,
            "compile_failed",
            "Failed to read native BFD-FIFO C source (%s: %s); falling back to TRL Python implementation.",
            type(exc).__name__,
            exc,
        )
        return None

    fast_flags = (
        "-pipe",
        "-fno-asynchronous-unwind-tables",
        "-fno-unwind-tables",
        "-fno-stack-protector",
        "-fno-ident",
        "-fno-semantic-interposition",
    )
    cxx_lang = ("-x", "c", "-std=c99") if os.path.basename(compiler) in ("g++", "clang++") else ()

    last_exc: Exception | None = None
    for root in _candidate_cache_roots():
        if not _is_exec_writable_dir(root):
            continue
        try:
            cache_dir = os.path.join(root, f"halo_is_bfd_{os.getuid()}_{src_hash}")
            so_path = os.path.join(cache_dir, "libis_bfd_fifo.so")
            if not os.path.exists(so_path):
                os.makedirs(cache_dir, exist_ok=True)
                fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".so", dir=cache_dir)
                os.close(fd)
                try:
                    built = False
                    if available_cpu_count() >= 2:
                        parts: list[tuple[tuple[str, ...], str]] = [
                            (("HALO_BFD_1A", "HALO_BFD_2A"), "-O0"),
                            (("HALO_BFD_1B",), "-O1"),
                            (("HALO_BFD_2B",), "-O1"),
                        ]
                        objs: list[str] = []
                        try:
                            for idx in range(len(parts)):
                                ofd, opath = tempfile.mkstemp(prefix=f".tmp_b{idx}_", suffix=".o", dir=cache_dir)
                                os.close(ofd)
                                objs.append(opath)

                            def _build_part(
                                item: tuple[tuple[str, ...], str, str],
                                _ff: tuple[str, ...] = fast_flags,
                                _cl: tuple[str, ...] = cxx_lang,
                            ) -> bool:
                                macros, opt, opath = item
                                defs = [f"-D{m}=1" for m in macros]
                                cmd_p = [
                                    compiler,
                                    opt,
                                    *_ff,
                                    *_cl,
                                    *defs,
                                    "-c",
                                    "-fPIC",
                                    "-pthread",
                                    _C_SOURCE_PATH,
                                    "-o",
                                    opath,
                                ]
                                r = subprocess.run(cmd_p, check=False, capture_output=True, text=True)
                                if r.returncode != 0:
                                    cmd_fb = [
                                        compiler,
                                        opt,
                                        *_cl,
                                        *defs,
                                        "-c",
                                        "-fPIC",
                                        "-pthread",
                                        _C_SOURCE_PATH,
                                        "-o",
                                        opath,
                                    ]
                                    r2 = subprocess.run(cmd_fb, check=False, capture_output=True, text=True)
                                    return r2.returncode == 0
                                return True

                            with ThreadPoolExecutor(max_workers=len(parts)) as pool:
                                ok_list = list(
                                    pool.map(_build_part, [(m, o, p) for (m, o), p in zip(parts, objs, strict=True)])
                                )
                            if all(ok_list):
                                lres = subprocess.run(
                                    [
                                        compiler,
                                        "-shared",
                                        "-pthread",
                                        "-Wl,--hash-style=gnu",
                                        "-Wl,--no-eh-frame-hdr",
                                        *objs,
                                        "-o",
                                        tmp_path,
                                    ],
                                    check=False,
                                    capture_output=True,
                                    text=True,
                                )
                                if lres.returncode != 0:
                                    subprocess.run(
                                        [compiler, "-shared", "-pthread", *objs, "-o", tmp_path],
                                        check=True,
                                        capture_output=True,
                                        text=True,
                                    )
                                built = True
                        except Exception:
                            built = False
                        finally:
                            for opath in objs:
                                with contextlib.suppress(OSError):
                                    os.unlink(opath)

                    if not built:
                        cmd = [
                            compiler,
                            "-O2",
                            *cxx_lang,
                            "-shared",
                            "-fPIC",
                            "-pthread",
                            _C_SOURCE_PATH,
                            "-o",
                            tmp_path,
                        ]
                        subprocess.run(cmd, check=True, capture_output=True, text=True)
                    os.chmod(tmp_path, 0o755)
                    os.replace(tmp_path, so_path)
                except Exception:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_path)
                    raise
            return _configure_lib(ctypes.CDLL(so_path))
        except Exception as exc:
            last_exc = exc
            continue

    warn_once(
        logger,
        _warned,
        "compile_failed",
        "Failed to build native BFD-FIFO packer (%s: %s); falling back to TRL Python implementation.",
        type(last_exc).__name__ if last_exc is not None else "RuntimeError",
        last_exc if last_exc is not None else "no writable exec-capable cache directory found",
    )
    return None


_compile_lock = threading.Lock()
_native_state: dict[str, object] = {"loaded": False, "lib": None}


def _native_lib() -> ctypes.CDLL | None:
    if not _native_state["loaded"]:
        with _compile_lock:
            if not _native_state["loaded"]:
                _native_state["lib"] = _compile_and_load()
                _native_state["loaded"] = True
    return _native_state["lib"]  # type: ignore[return-value]


def is_native_packer_available() -> bool:
    """Whether the compiled C++ IS-BFD-FIFO shared library is loaded and ready."""
    return _native_lib() is not None


def _available_thread_count() -> int:
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else available_cpu_count()
    return max(1, min(affinity, available_cpu_count()))


def _resolve_num_threads(num_threads: int) -> int:
    cap = _available_thread_count()
    return cap if num_threads <= 0 else max(1, min(int(num_threads), cap))


class _Workspace:
    __slots__ = ("_lib", "ptr")

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        self.ptr = lib.halo_ws_new()

    def __del__(self) -> None:
        ptr = getattr(self, "ptr", None)
        if ptr:
            self.ptr = None
            self._lib.halo_ws_free(ptr)


def _thread_workspace(lib: ctypes.CDLL) -> _Workspace:
    ws = getattr(_tls, "ws", None)
    if ws is None or ws._lib is not lib:
        ws = _Workspace(lib)
        _tls.ws = ws
    return ws


class _CBufferHolder:
    """Owns one C++-allocated Arrow buffer and frees it when PyArrow drops references."""

    __slots__ = ("_free", "_ptr")

    def __init__(self, free_fn, ptr: int) -> None:
        self._free = free_fn
        self._ptr = ptr

    def __del__(self) -> None:
        ptr = self._ptr
        if ptr:
            self._ptr = 0
            self._free(ptr)


def _wrap_buffer(lib: ctypes.CDLL, ptr: int | None, nbytes: int) -> pa.Buffer:
    if not ptr or nbytes <= 0:
        return pa.allocate_buffer(0)
    address = int(ptr)
    return pa.foreign_buffer(address, nbytes, base=_CBufferHolder(lib.halo_free_buffer, address))


def _is_supported_primitive(dt: pa.DataType) -> bool:
    return (
        pa.types.is_primitive(dt)
        and not pa.types.is_boolean(dt)
        and hasattr(dt, "bit_width")
        and (dt.bit_width % 8 == 0)
    )


def _validate_and_extract_columns(table: pa.Table) -> tuple[list[pa.Array] | None, list[str]]:
    """Validate TRL list-length invariants; return None columns if native zero-copy types are unsupported."""
    if table.num_columns == 0:
        raise ValueError("Packing requires at least one column.")
    try:
        columns: list[pa.Array] = [
            col.chunk(0) if col.num_chunks == 1 else col.combine_chunks() for col in table.columns
        ]
    except (pa.ArrowCapacityError, pa.ArrowInvalid):
        return None, list(table.column_names)
    col0 = columns[0]
    for idx, col in enumerate(columns):
        if not (pa.types.is_list(col.type) or pa.types.is_large_list(col.type)):
            raise TypeError("Packing requires all columns to be lists of lists.")
        if idx > 0 and not col0.offsets.equals(col.offsets):
            raise ValueError("All columns must have values of the same length.")

    # Unsupported edge cases (e.g. non-primitive items, child nulls, differing null masks) fall back cleanly.
    for idx, col in enumerate(columns):
        if not _is_supported_primitive(col.type.value_type):
            return None, list(table.column_names)
        if col.values.null_count > 0:
            return None, list(table.column_names)
        if idx > 0:
            if col.null_count != col0.null_count:
                return None, list(table.column_names)
            if col0.null_count > 0 and not col.is_null().equals(col0.is_null()):
                return None, list(table.column_names)
    return columns, list(table.column_names)


def _prepare_c_inputs(columns: list[pa.Array]):
    col0 = columns[0]
    row_count = len(col0)
    off_is_i64 = 1 if pa.types.is_large_list(col0.type) else 0
    off_elem_bytes = 8 if off_is_i64 else 4

    off_arr = col0.offsets
    off_buf = off_arr.buffers()[1]
    off_ptr = (off_buf.address + off_arr.offset * off_elem_bytes) if (off_buf is not None and row_count > 0) else 0

    if col0.null_count > 0 and col0.buffers()[0] is not None:
        vmap_ptr = col0.buffers()[0].address
        vmap_off = col0.offset
    else:
        vmap_ptr = 0
        vmap_off = 0

    num_cols = len(columns)
    val_ptrs = (ctypes.c_void_p * num_cols)()
    elem_bytes = (ctypes.c_int32 * num_cols)()
    for c, col in enumerate(columns):
        vals = col.values
        eb = vals.type.bit_width // 8
        elem_bytes[c] = eb
        vbuf = vals.buffers()[1]
        val_ptrs[c] = (vbuf.address + vals.offset * eb) if (vbuf is not None and len(vals) > 0) else 0

    return row_count, off_is_i64, off_ptr, vmap_ptr, vmap_off, num_cols, val_ptrs, elem_bytes


def _build_arrow_outputs(
    lib: ctypes.CDLL,
    res: _ArrowPackedResult,
    columns: list[pa.Array],
    off_is_i64: int,
    elem_bytes,
    col_names: list[str],
) -> pa.Table:
    nbins = res.nbins
    piece_count = res.total_pieces
    tot_tok = res.total_tokens
    num_cols = res.num_cols

    col_val_ptrs_raw = [int(res.col_values[c] or 0) for c in range(num_cols)] if res.col_values else [0] * num_cols
    if res.col_values:
        lib.halo_free_buffer(ctypes.cast(res.col_values, ctypes.c_void_p).value)
        res.col_values = None

    try:
        off_elem_bytes = 8 if off_is_i64 else 4
        out_off_raw = res.out_offsets_i64 if off_is_i64 else res.out_offsets_i32
        if off_is_i64:
            res.out_offsets_i64 = None
        else:
            res.out_offsets_i32 = None
        out_off_buf = _wrap_buffer(lib, out_off_raw, (nbins + 1) * off_elem_bytes)

        sl_off_raw = res.seq_len_offsets
        res.seq_len_offsets = None
        sl_off_buf = _wrap_buffer(lib, sl_off_raw, (nbins + 1) * 4)

        sl_val_raw = res.seq_len_vals_i64 if off_is_i64 else res.seq_len_vals_i32
        if off_is_i64:
            res.seq_len_vals_i64 = None
        else:
            res.seq_len_vals_i32 = None
        sl_val_buf = _wrap_buffer(lib, sl_val_raw, piece_count * off_elem_bytes)

        sl_val_type = pa.int64() if off_is_i64 else pa.int32()
        sl_child = pa.Array.from_buffers(sl_val_type, piece_count, [None, sl_val_buf])
        seq_lengths_arr = pa.ListArray.from_buffers(
            pa.list_(sl_val_type), nbins, [None, sl_off_buf], children=[sl_child]
        )

        out_cols: list[pa.Array] = []
        list_cls = pa.LargeListArray if off_is_i64 else pa.ListArray
        for c, col in enumerate(columns):
            vptr = col_val_ptrs_raw[c]
            col_val_ptrs_raw[c] = 0
            vbuf = _wrap_buffer(lib, vptr, tot_tok * elem_bytes[c])
            child = pa.Array.from_buffers(col.type.value_type, tot_tok, [None, vbuf])
            out_cols.append(list_cls.from_buffers(col.type, nbins, [None, out_off_buf], children=[child]))

        return pa.Table.from_arrays([*out_cols, seq_lengths_arr], names=[*col_names, "seq_lengths"])
    except BaseException:
        for ptr in col_val_ptrs_raw:
            if ptr:
                lib.halo_free_buffer(ptr)
        lib.halo_result_free_struct(ctypes.byref(res))
        raise


def arrow_table_from_dataset(rows) -> pa.Table:
    """Arrow table backing a HF Dataset, avoiding a full-table index rebuild when indices are identity."""
    if rows._indices is None:
        return rows.data.table
    if len(rows) == rows.data.table.num_rows:
        idx_arr = rows._indices.column(0).combine_chunks().to_numpy(zero_copy_only=False)
        if np.array_equal(idx_arr, np.arange(len(rows), dtype=idx_arr.dtype)):
            return rows.data.table
    return rows.with_format("arrow")[:]


def pack_bfd(
    examples: pa.Table,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"] = "truncate",
    *,
    num_threads: int = 0,
) -> pa.Table:
    """Drop-in replacement for TRL ``_pack_bfd`` using zero-copy C++ IS-BFD-FIFO when available."""
    overflow_mode = _OVERFLOW_MODES.get(on_seq_length_overflow)
    if overflow_mode is None:
        raise ValueError(f"Invalid `on_seq_length_overflow`: {on_seq_length_overflow}. Use 'truncate' or 'split'.")

    lib = _native_lib()
    if lib is None or seq_length < 1 or seq_length > (1 << 26):
        return _trl_pack_bfd(examples, seq_length, on_seq_length_overflow=on_seq_length_overflow)

    columns, col_names = _validate_and_extract_columns(examples)
    if columns is None:
        return _trl_pack_bfd(examples, seq_length, on_seq_length_overflow=on_seq_length_overflow)

    row_count, off_is_i64, off_ptr, vmap_ptr, vmap_off, num_cols, val_ptrs, elem_bytes = _prepare_c_inputs(columns)
    res = _ArrowPackedResult()
    ws = _thread_workspace(lib)
    threads = _resolve_num_threads(num_threads)
    rc = lib.halo_pack_bfd_arrow(
        ws.ptr,
        off_ptr,
        off_is_i64,
        row_count,
        int(seq_length),
        overflow_mode,
        vmap_ptr,
        vmap_off,
        num_cols,
        val_ptrs,
        elem_bytes,
        threads,
        0,
        ctypes.byref(res),
    )
    if rc != 0:
        lib.halo_result_free_struct(ctypes.byref(res))
        if rc == -3:
            return _trl_pack_bfd(examples, seq_length, on_seq_length_overflow=on_seq_length_overflow)
        raise ValueError(_ERR_MESSAGES.get(rc, f"Native BFD pack failed with status {rc}"))
    return _build_arrow_outputs(lib, res, columns, off_is_i64, elem_bytes, col_names)


def _trl_pack_batches(examples: pa.Table, seq_length: int, overflow_name: str, batch_size: int) -> pa.Table:
    if examples.num_rows == 0:
        return _trl_pack_bfd(examples, seq_length, on_seq_length_overflow=overflow_name)
    tables = [
        _trl_pack_bfd(examples.slice(start, batch_size), seq_length, on_seq_length_overflow=overflow_name)
        for start in range(0, examples.num_rows, batch_size)
    ]
    return pa.concat_tables(tables)


def _try_pack_bfd_batches_chunked(
    lib: ctypes.CDLL,
    examples: pa.Table,
    seq_length: int,
    overflow_mode: int,
    batch_size: int,
    threads: int,
) -> pa.Table | None:
    """Zero-copy fast path for single-column multi-chunk non-null int32-offset ListArray tables."""
    if examples.num_columns != 1:
        return None
    col = examples.column(0)
    if col.num_chunks <= 1 or not pa.types.is_list(col.type):
        return None
    val_type = col.type.value_type
    if not _is_supported_primitive(val_type):
        return None
    eb = val_type.bit_width // 8
    chunks = [c for c in col.chunks if len(c) > 0]
    if not chunks:
        return None
    for c in chunks:
        if c.null_count > 0 or c.values.null_count > 0:
            return None

    nchunks = len(chunks)
    off_ptrs = (ctypes.c_void_p * nchunks)()
    val_ptrs = (ctypes.c_void_p * nchunks)()
    row_cnts = (ctypes.c_int64 * nchunks)()
    for i, c in enumerate(chunks):
        off_arr = c.offsets
        obuf = off_arr.buffers()[1]
        vals = c.values
        vbuf = vals.buffers()[1]
        if obuf is None or (len(vals) > 0 and vbuf is None):
            return None
        off_ptrs[i] = obuf.address + off_arr.offset * 4
        val_ptrs[i] = (vbuf.address + vals.offset * eb) if (vbuf is not None and len(vals) > 0) else 0
        row_cnts[i] = len(c)

    res = _ArrowPackedResult()
    rc = lib.halo_pack_bfd_batches_chunked_arrow(
        off_ptrs,
        val_ptrs,
        row_cnts,
        nchunks,
        int(seq_length),
        overflow_mode,
        int(batch_size),
        eb,
        threads,
        ctypes.byref(res),
    )
    if rc != 0:
        lib.halo_result_free_struct(ctypes.byref(res))
        if rc == -3:
            return None
        raise ValueError(_ERR_MESSAGES.get(rc, f"Native chunked BFD pack failed with status {rc}"))
    eb_arr = (ctypes.c_int32 * 1)(eb)
    return _build_arrow_outputs(lib, res, [chunks[0]], 0, eb_arr, list(examples.column_names))


def pack_bfd_batches(
    examples: pa.Table,
    seq_length: int,
    strategy: Literal["bfd", "bfd_split"] = "bfd",
    batch_size: int = 1000,
    *,
    num_threads: int = 0,
) -> pa.Table:
    """Pack fixed-size row batches of ``examples`` and concatenate into one Arrow table."""
    spec = _STRATEGY_OVERFLOW.get(strategy)
    if spec is None:
        raise ValueError(f"Unsupported packing strategy {strategy!r}; expected 'bfd' or 'bfd_split'.")
    overflow_name, overflow_mode = spec
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    lib = _native_lib()
    if lib is None or seq_length < 1 or seq_length > (1 << 26):
        return _trl_pack_batches(examples, seq_length, overflow_name, batch_size)

    threads = _resolve_num_threads(num_threads)
    chunked_out = _try_pack_bfd_batches_chunked(lib, examples, seq_length, overflow_mode, batch_size, threads)
    if chunked_out is not None:
        return chunked_out

    columns, col_names = _validate_and_extract_columns(examples)
    if columns is None:
        return _trl_pack_batches(examples, seq_length, overflow_name, batch_size)

    row_count, off_is_i64, off_ptr, vmap_ptr, vmap_off, num_cols, val_ptrs, elem_bytes = _prepare_c_inputs(columns)
    res = _ArrowPackedResult()
    rc = lib.halo_pack_bfd_batches_arrow(
        off_ptr,
        off_is_i64,
        row_count,
        int(seq_length),
        overflow_mode,
        int(batch_size),
        vmap_ptr,
        vmap_off,
        num_cols,
        val_ptrs,
        elem_bytes,
        threads,
        ctypes.byref(res),
    )
    if rc != 0:
        lib.halo_result_free_struct(ctypes.byref(res))
        if rc == -3:
            return _trl_pack_batches(examples, seq_length, overflow_name, batch_size)
        raise ValueError(_ERR_MESSAGES.get(rc, f"Native batched BFD pack failed with status {rc}"))
    return _build_arrow_outputs(lib, res, columns, off_is_i64, elem_bytes, col_names)


def pack_bfd_chunks_to_arrow_files(
    id_chunks: list[pa.Array],
    seq_length: int,
    strategy: Literal["bfd", "bfd_split"],
    split_dir: str,
    schema_ipc_bytes: bytes,
    *,
    num_shards: int = 16,
    batch_size: int = 1000,
    num_threads: int = 0,
) -> tuple[int, list[str]] | None:
    """Pack int32 ``input_ids`` ListArray chunks directly into Arrow IPC stream shards with zero intermediate copy.

    Returns ``(total_packed_rows, filenames)`` or ``None`` if inputs are ineligible (caller falls back transparently).
    """
    spec = _STRATEGY_OVERFLOW.get(strategy)
    if spec is None or seq_length < 1 or seq_length > (1 << 26) or batch_size < 1:
        return None
    _overflow_name, overflow_mode = spec
    lib = _native_lib()
    if lib is None:
        return None
    chunks = [c for c in id_chunks if len(c) > 0]
    if not chunks:
        return None
    total_in_rows = 0
    for c in chunks:
        if (
            not pa.types.is_list(c.type)
            or not pa.types.is_int32(c.type.value_type)
            or c.null_count > 0
            or c.values.null_count > 0
        ):
            return None
        total_in_rows += len(c)

    nchunks = len(chunks)
    off_ptrs = (ctypes.c_void_p * nchunks)()
    val_ptrs = (ctypes.c_void_p * nchunks)()
    row_cnts = (ctypes.c_int64 * nchunks)()
    for i, c in enumerate(chunks):
        off_arr = c.offsets
        obuf = off_arr.buffers()[1]
        vals = c.values
        vbuf = vals.buffers()[1]
        if obuf is None or (len(vals) > 0 and vbuf is None):
            return None
        off_ptrs[i] = obuf.address + off_arr.offset * 4
        val_ptrs[i] = (vbuf.address + vals.offset * 4) if (vbuf is not None and len(vals) > 0) else 0
        row_cnts[i] = len(c)

    threads = _resolve_num_threads(num_threads)
    n_batches = (total_in_rows + batch_size - 1) // batch_size
    actual_shards = max(1, min(num_shards, n_batches, threads))
    out_bins = ctypes.c_int64(0)
    out_toks = ctypes.c_int64(0)
    rc = lib.halo_pack_bfd_to_arrow_files(
        off_ptrs,
        val_ptrs,
        row_cnts,
        nchunks,
        int(seq_length),
        overflow_mode,
        int(batch_size),
        threads,
        split_dir.encode("utf-8"),
        schema_ipc_bytes,
        len(schema_ipc_bytes),
        actual_shards,
        ctypes.byref(out_bins),
        ctypes.byref(out_toks),
    )
    if rc != 0:
        return None
    filenames = [f"data-{idx:05d}-of-{actual_shards:05d}.arrow" for idx in range(actual_shards)]
    return int(out_bins.value), filenames
