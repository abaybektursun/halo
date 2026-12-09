"""Pure-C99 multi-threaded ByteLevel BPE encoder over PyArrow UTF-8 buffers with automatic HF fallback."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import unicodedata
from typing import Any

import numpy as np
import pyarrow as pa

from halo.env import env_str
from halo.hardware import available_cpu_count
from halo.log import warn_once

logger = logging.getLogger(__name__)

_C_SOURCE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe_encoder.c")
_MAX_ARROW_LIST_TOKENS = 1 << 30

# Exact pre-tokenizer regex patterns mapped to their \p{N} repetition ceiling (max_digits).
_SUPPORTED_REGEX_MAX_DIGITS: dict[str, int] = {
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+": 1,
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+": 3,
}

_compile_lock = threading.Lock()
_native_state: dict[str, Any] = {"loaded": False, "lib": None}
_model_cache_lock = threading.Lock()
_model_cache: dict[tuple[str, bool], _NativeBpeModel] = {}
_warned: set[str] = set()


class _BpeEncodeHandle(ctypes.Structure):
    _fields_ = [
        ("job_ptr", ctypes.c_void_p),
        ("num_fallback", ctypes.c_int64),
        ("fallback_rows", ctypes.POINTER(ctypes.c_int64)),
        ("status", ctypes.c_int32),
    ]


class _BpeFinalizeResult(ctypes.Structure):
    _fields_ = [
        ("num_chunks", ctypes.c_int32),
        ("total_rows", ctypes.c_int64),
        ("chunk_rows", ctypes.POINTER(ctypes.c_int64)),
        ("chunk_tokens", ctypes.POINTER(ctypes.c_int64)),
        ("chunk_offsets", ctypes.POINTER(ctypes.c_void_p)),
        ("chunk_values", ctypes.POINTER(ctypes.c_void_p)),
        ("status", ctypes.c_int32),
    ]


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    ptr = ctypes.c_void_p
    i32 = ctypes.c_int32
    i64 = ctypes.c_int64

    lib.halo_bpe_create.restype = ptr
    lib.halo_bpe_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        i32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(i32),
        i32,
    ]
    lib.halo_bpe_free.restype = None
    lib.halo_bpe_free.argtypes = [ptr]
    lib.halo_bpe_job_free.restype = None
    lib.halo_bpe_job_free.argtypes = [ptr]
    lib.halo_bpe_free_buffer.restype = None
    lib.halo_bpe_free_buffer.argtypes = [ptr]

    lib.halo_bpe_encode_arrow.restype = i32
    lib.halo_bpe_encode_arrow.argtypes = [
        ptr,
        ptr,
        i32,
        ptr,
        ptr,
        i64,
        ptr,
        i32,
        i64,
        i32,
        i32,
        i32,
        ctypes.POINTER(_BpeEncodeHandle),
    ]
    lib.halo_bpe_finalize_arrow.restype = i32
    lib.halo_bpe_finalize_arrow.argtypes = [
        ptr,
        ptr,
        ptr,
        i64,
        ctypes.POINTER(_BpeFinalizeResult),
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


def _compile_and_load(cc: str | None = None) -> ctypes.CDLL | None:
    """Compile the native C99 BPE shared library into an exec-capable cache dir; return None if unavailable."""
    compiler = (
        shutil.which(cc) if cc is not None else (shutil.which("gcc") or shutil.which("cc") or shutil.which("g++"))
    )
    if compiler is None:
        warn_once(
            logger,
            _warned,
            "missing_compiler",
            "C compiler gcc not found; native ByteLevel BPE encoder disabled, using HF tokenizers.",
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
            "Failed to read native ByteLevel BPE C source (%s: %s); falling back to HF tokenizers.",
            type(exc).__name__,
            exc,
        )
        return None

    last_exc: Exception | None = None
    for root in _candidate_cache_roots():
        if not _is_exec_writable_dir(root):
            continue
        try:
            cache_dir = os.path.join(root, f"halo_bpe_{os.getuid()}_{src_hash}")
            so_path = os.path.join(cache_dir, "libhalo_bpe.so")
            if not os.path.exists(so_path):
                os.makedirs(cache_dir, exist_ok=True)
                fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".so", dir=cache_dir)
                os.close(fd)
                try:
                    cmd = [compiler, "-O2", "-shared", "-fPIC", "-pthread", _C_SOURCE_PATH, "-o", tmp_path]
                    if os.path.basename(compiler) in ("g++", "clang++"):
                        cmd = [
                            compiler,
                            "-O2",
                            "-x",
                            "c",
                            "-std=c99",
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
        "Failed to build native ByteLevel BPE encoder (%s: %s); falling back to HF tokenizers.",
        type(last_exc).__name__ if last_exc is not None else "RuntimeError",
        last_exc if last_exc is not None else "no writable exec-capable cache directory found",
    )
    return None


def warmup_native_bpe() -> bool:
    """Trigger lazy compilation of the native C99 BPE shared library and return whether it is available."""
    return _native_lib() is not None


def _native_lib() -> ctypes.CDLL | None:
    if not _native_state["loaded"]:
        with _compile_lock:
            if not _native_state["loaded"]:
                _native_state["lib"] = _compile_and_load()
                _native_state["loaded"] = True
    return _native_state["lib"]


class _CBufferHolder:
    """Owns one C-allocated Arrow buffer and frees it when PyArrow releases all references."""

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
    return pa.foreign_buffer(address, nbytes, base=_CBufferHolder(lib.halo_bpe_free_buffer, address))


class _NativeBpeModel:
    __slots__ = ("_lib", "ptr")

    def __init__(self, lib: ctypes.CDLL, ptr: int) -> None:
        self._lib = lib
        self.ptr = ptr

    def __del__(self) -> None:
        ptr = getattr(self, "ptr", None)
        if ptr:
            self.ptr = None
            self._lib.halo_bpe_free(ptr)


def _parse_tokenizer_header(raw_json: str) -> dict[str, Any] | None:
    """Parse tokenizer metadata quickly without deserializing the multi-MB vocab/merges payloads."""
    idx = raw_json.find('"vocab":')
    if idx > 0:
        try:
            return json.loads(raw_json[:idx] + '"vocab":{}}}')
        except json.JSONDecodeError:
            pass
    try:
        return json.loads(raw_json)
    except json.JSONDecodeError:
        return None


def _extract_native_spec(meta: dict[str, Any], split_special: bool) -> tuple[int, list[bytes]] | None:
    """Return ``(max_digits, active_added_tokens)`` if ``meta`` matches our exact ByteLevel BPE contract."""
    model = meta.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return None
    if (
        model.get("byte_fallback")
        or model.get("dropout") is not None
        or model.get("fuse_unk")
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
        or model.get("ignore_merges")
    ):
        return None

    normalizer = meta.get("normalizer")
    has_nfc = isinstance(normalizer, dict) and normalizer.get("type") == "NFC"
    if normalizer is not None and not has_nfc:
        return None

    pre = meta.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        return None
    steps = pre.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2:
        return None
    split_step, bl_step = steps
    if (
        not isinstance(split_step, dict)
        or split_step.get("type") != "Split"
        or split_step.get("behavior") != "Isolated"
        or split_step.get("invert", False)
    ):
        return None
    pattern = split_step.get("pattern")
    if not isinstance(pattern, dict) or "Regex" not in pattern:
        return None
    max_digits = _SUPPORTED_REGEX_MAX_DIGITS.get(pattern["Regex"])
    if max_digits is None:
        return None

    if (
        not isinstance(bl_step, dict)
        or bl_step.get("type") != "ByteLevel"
        or bl_step.get("add_prefix_space", False)
        or bl_step.get("use_regex", False)
    ):
        return None

    post = meta.get("post_processor")
    if post is not None and (
        not isinstance(post, dict) or post.get("type") not in ("ByteLevel", "TemplateProcessing")
    ):
        return None

    added_bytes: list[bytes] = []
    seen_added: set[bytes] = set()
    for entry in meta.get("added_tokens") or ():
        if not isinstance(entry, dict):
            continue
        if split_special and entry.get("special", False):
            continue
        content = entry.get("content")
        if isinstance(content, str) and content:
            if "\x00" in content:
                return None
            raw_b = content.encode("utf-8")
            if raw_b not in seen_added:
                seen_added.add(raw_b)
                added_bytes.append(raw_b)
            if has_nfc and entry.get("normalized", False):
                nfc_content = unicodedata.normalize("NFC", content)
                if "\x00" in nfc_content:
                    return None
                if nfc_content and nfc_content != content:
                    nfc_b = nfc_content.encode("utf-8")
                    if nfc_b not in seen_added:
                        seen_added.add(nfc_b)
                        added_bytes.append(nfc_b)
    return max_digits, added_bytes


def get_native_bpe_model(backend_tokenizer: Any, *, split_special: bool = False) -> _NativeBpeModel | None:
    """Build or retrieve a compiled native BPE handle for ``backend_tokenizer``; returns None if unsupported."""
    lib = _native_lib()
    if lib is None:
        return None
    raw_json = backend_tokenizer.to_str()
    meta = _parse_tokenizer_header(raw_json)
    if meta is None:
        return None
    spec = _extract_native_spec(meta, split_special)
    if spec is None:
        return None
    max_digits, added_bytes = spec

    raw_bytes = raw_json.encode("utf-8")
    cache_key = (hashlib.sha256(raw_bytes).hexdigest(), split_special)
    with _model_cache_lock:
        cached = _model_cache.get(cache_key)
        if cached is not None:
            return cached

    n_added = len(added_bytes)
    c_added = (ctypes.c_char_p * n_added)(*added_bytes) if n_added else None
    c_lens = (ctypes.c_int32 * n_added)(*(len(b) for b in added_bytes)) if n_added else None
    ptr = lib.halo_bpe_create(raw_bytes, len(raw_bytes), max_digits, c_added, c_lens, n_added)
    if not ptr:
        return None
    model = _NativeBpeModel(lib, int(ptr))
    with _model_cache_lock:
        if len(_model_cache) >= 8:
            _model_cache.clear()
        _model_cache[cache_key] = model
    return model


def _available_thread_count() -> int:
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else available_cpu_count()
    return max(1, min(affinity, available_cpu_count()))


def encode_arrow_column_native(
    model: _NativeBpeModel,
    backend_tokenizer: Any,
    text_col: pa.ChunkedArray,
    indices_col: pa.ChunkedArray | None,
    *,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    num_threads: int,
) -> tuple[list[pa.Array], list[pa.Array], int] | None:
    """Encode an Arrow UTF-8 column directly into int32 ``input_ids`` and int8 ``attention_mask`` ListArray chunks."""
    lib = model._lib
    if hasattr(pa.types, "is_string_view") and pa.types.is_string_view(text_col.type):
        text_col = text_col.cast(pa.large_string())
    if text_col.num_chunks == 1:
        arr = text_col.chunk(0)
    else:
        if pa.types.is_string(text_col.type):
            total_bytes = sum(
                c.buffers()[2].size if (len(c) > 0 and len(c.buffers()) > 2 and c.buffers()[2] is not None) else 0
                for c in text_col.chunks
            )
            if total_bytes >= (1 << 31) - 1024:
                text_col = text_col.cast(pa.large_string())
        try:
            arr = text_col.combine_chunks()
        except (pa.ArrowCapacityError, pa.ArrowInvalid):
            text_col = text_col.cast(pa.large_string())
            arr = text_col.combine_chunks()
    if not (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)):
        return None

    off_is_i64 = 1 if pa.types.is_large_string(arr.type) else 0
    off_elem = 8 if off_is_i64 else 4
    bufs = arr.buffers()
    vmap_buf, off_buf, data_buf = bufs[0], bufs[1], bufs[2]
    vmap_ptr = vmap_buf.address if (arr.null_count > 0 and vmap_buf is not None) else 0
    vmap_off = arr.offset if vmap_ptr else 0
    off_ptr = (off_buf.address + arr.offset * off_elem) if off_buf is not None else 0
    data_ptr = data_buf.address if data_buf is not None else 0

    idx_arr = None
    idx_ptr = 0
    idx_is_i64 = 1
    if indices_col is not None:
        idx_arr = indices_col.chunk(0) if indices_col.num_chunks == 1 else indices_col.combine_chunks()
        row_count = len(idx_arr)
        if pa.types.is_int64(idx_arr.type):
            idx_is_i64 = 1
            idx_elem = 8
        elif pa.types.is_int32(idx_arr.type):
            idx_is_i64 = 0
            idx_elem = 4
        else:
            idx_arr = idx_arr.cast(pa.int64())
            idx_is_i64 = 1
            idx_elem = 8
        ibuf = idx_arr.buffers()[1]
        idx_ptr = (ibuf.address + idx_arr.offset * idx_elem) if (ibuf is not None and row_count > 0) else 0
    else:
        row_count = len(arr)

    threads = max(1, min(num_threads, _available_thread_count()))
    c_eos = int(eos_id) if (add_eos and eos_id is not None) else -1
    c_cap = int(cap) if truncate else -1

    handle = _BpeEncodeHandle()
    rc = lib.halo_bpe_encode_arrow(
        model.ptr,
        off_ptr,
        off_is_i64,
        data_ptr,
        vmap_ptr,
        vmap_off,
        idx_ptr,
        idx_is_i64,
        row_count,
        c_eos,
        c_cap,
        threads,
        ctypes.byref(handle),
    )
    if rc != 0:
        return None

    # Encode any fallback documents (non-BMP, NFC-unsafe, or containing active added tokens) via HF backend.
    fb_vals_np = np.empty(0, dtype=np.int32)
    fb_lens_np = np.empty(0, dtype=np.int32)
    try:
        nfb = int(handle.num_fallback)
        if nfb > 0:
            fb_rows_np = np.ctypeslib.as_array(handle.fallback_rows, shape=(nfb,)).copy()
            if idx_arr is not None:
                src_indices = pa.array(fb_rows_np, type=pa.int64())
                src_rows = idx_arr.take(src_indices)
                fb_texts = arr.take(src_rows).to_pylist()
            else:
                fb_texts = arr.take(pa.array(fb_rows_np, type=pa.int64())).to_pylist()
            prev_par = os.environ.get("TOKENIZERS_PARALLELISM")
            prev_ray = os.environ.get("RAYON_NUM_THREADS")
            try:
                os.environ["TOKENIZERS_PARALLELISM"] = "true" if threads > 1 else "false"
                if threads > 1 and prev_ray is None:
                    os.environ["RAYON_NUM_THREADS"] = str(threads)
                encs = backend_tokenizer.encode_batch_fast(fb_texts, add_special_tokens=False)
            finally:
                if prev_par is None:
                    os.environ.pop("TOKENIZERS_PARALLELISM", None)
                else:
                    os.environ["TOKENIZERS_PARALLELISM"] = prev_par
                if prev_ray is None:
                    os.environ.pop("RAYON_NUM_THREADS", None)
                else:
                    os.environ["RAYON_NUM_THREADS"] = prev_ray
            fb_lens_np = np.empty(nfb, dtype=np.int32)
            parts: list[list[int]] = []
            for i, enc in enumerate(encs):
                ids = enc.ids
                if truncate and len(ids) > cap:
                    ids = ids[:cap]
                if add_eos and eos_id is not None:
                    ids.append(eos_id)
                fb_lens_np[i] = len(ids)
                if ids:
                    parts.append(ids)
            if parts:
                flat = [x for seq in parts for x in seq]
                fb_vals_np = np.asarray(flat, dtype=np.int32)
    except BaseException:
        lib.halo_bpe_job_free(handle.job_ptr)
        raise

    res = _BpeFinalizeResult()
    rc2 = lib.halo_bpe_finalize_arrow(
        handle.job_ptr,
        fb_vals_np.ctypes.data if len(fb_vals_np) else 0,
        fb_lens_np.ctypes.data if len(fb_lens_np) else 0,
        _MAX_ARROW_LIST_TOKENS,
        ctypes.byref(res),
    )
    if rc2 != 0:
        return None

    num_chunks = int(res.num_chunks)
    total_rows = int(res.total_rows)
    if num_chunks == 0:
        return [], [], 0

    chunk_rows = [int(res.chunk_rows[c]) for c in range(num_chunks)]
    chunk_toks = [int(res.chunk_tokens[c]) for c in range(num_chunks)]
    off_ptrs = [int(res.chunk_offsets[c] or 0) for c in range(num_chunks)]
    val_ptrs = [int(res.chunk_values[c] or 0) for c in range(num_chunks)]
    lib.halo_bpe_free_buffer(ctypes.cast(res.chunk_rows, ctypes.c_void_p).value)
    lib.halo_bpe_free_buffer(ctypes.cast(res.chunk_tokens, ctypes.c_void_p).value)
    lib.halo_bpe_free_buffer(ctypes.cast(res.chunk_offsets, ctypes.c_void_p).value)
    lib.halo_bpe_free_buffer(ctypes.cast(res.chunk_values, ctypes.c_void_p).value)

    id_chunks: list[pa.Array] = []
    mask_chunks: list[pa.Array] = []
    try:
        max_toks = max(chunk_toks)
        ones_np = np.ones(max_toks, dtype=np.int8)
        ones_pa = pa.array(ones_np, type=pa.int8())

        for c in range(num_chunks):
            c_rows = chunk_rows[c]
            c_toks = chunk_toks[c]
            optr = off_ptrs[c]
            off_ptrs[c] = 0
            off_buf_c = _wrap_buffer(lib, optr, (c_rows + 1) * 4)
            vptr = val_ptrs[c]
            val_ptrs[c] = 0
            val_buf_c = _wrap_buffer(lib, vptr, c_toks * 4)
            child_ids = pa.Array.from_buffers(pa.int32(), c_toks, [None, val_buf_c])
            ids_arr = pa.ListArray.from_buffers(pa.list_(pa.int32()), c_rows, [None, off_buf_c], children=[child_ids])
            mask_arr = pa.ListArray.from_buffers(
                pa.list_(pa.int8()), c_rows, [None, off_buf_c], children=[ones_pa.slice(0, c_toks)]
            )
            id_chunks.append(ids_arr)
            mask_chunks.append(mask_arr)
    except BaseException:
        for ptr in off_ptrs:
            if ptr:
                lib.halo_bpe_free_buffer(ptr)
        for ptr in val_ptrs:
            if ptr:
                lib.halo_bpe_free_buffer(ptr)
        raise
    return id_chunks, mask_chunks, total_rows
