"""Pure-C99 multi-threaded ByteLevel BPE encoder & fused Snappy Parquet reader with automatic HF fallback."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa

from halo.env import env_str
from halo.hardware import available_cpu_count
from halo.log import warn_once

logger = logging.getLogger(__name__)

_C_SOURCE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe_encoder.c")
_MAX_ARROW_LIST_TOKENS = 1 << 30

_REGEX_QWEN_1 = 0
_REGEX_LLAMA_3 = 1
_REGEX_TEKKEN = 2
_REGEX_GEMMA_SP = 3

# Exact pre-tokenizer regex patterns mapped to their native regex_mode ID.
_SUPPORTED_REGEX_MODES: dict[str, int] = {
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+": _REGEX_QWEN_1,
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+": _REGEX_LLAMA_3,
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+": _REGEX_TEKKEN,
}

# Preserve backward-compatible alias used by unit tests.
_SUPPORTED_REGEX_MAX_DIGITS: dict[str, int] = {
    pat: (3 if mode == _REGEX_LLAMA_3 else 1) for pat, mode in _SUPPORTED_REGEX_MODES.items()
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
        ("fb_utf8_buf", ctypes.POINTER(ctypes.c_uint8)),
        ("fb_utf8_offs", ctypes.POINTER(ctypes.c_int64)),
        ("total_input_rows", ctypes.c_int64),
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
        i32,
        i32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(i32),
        ctypes.POINTER(i32),
        i32,
        i32,
    ]
    lib.halo_bpe_create_from_file.restype = ptr
    lib.halo_bpe_create_from_file.argtypes = [
        ctypes.c_char_p,
        i32,
        i32,
        i32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(i32),
        ctypes.POINTER(i32),
        i32,
        i32,
    ]
    lib.halo_bpe_vocab_count.restype = i32
    lib.halo_bpe_vocab_count.argtypes = [ptr]
    lib.halo_bpe_total_vocab_size.restype = i32
    lib.halo_bpe_total_vocab_size.argtypes = [ptr]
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
        i32,
        ctypes.POINTER(_BpeEncodeHandle),
    ]
    lib.halo_bpe_encode_parquet.restype = i32
    lib.halo_bpe_encode_parquet.argtypes = [
        ptr,
        ctypes.c_char_p,
        ctypes.c_char_p,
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
    """Return candidate directories for compiling/dlopen'ing the shared library."""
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


_FAST_CC_FLAGS = (
    "-pipe",
    "-fno-asynchronous-unwind-tables",
    "-fno-unwind-tables",
    "-fno-stack-protector",
    "-fno-ident",
    "-fno-semantic-interposition",
)


def _build_compile_cmd(
    compiler: str,
    src_path: str,
    out_path: str,
    *,
    march_native: bool,
    part_macros: tuple[str, ...] | None = None,
    opt: str = "-O2",
    fast_flags: bool = True,
) -> list[str]:
    arch_flags = ["-march=native"] if march_native else []
    extra = [*(f"-D{m}=1" for m in part_macros), "-c"] if part_macros else ["-shared"]
    ff = list(_FAST_CC_FLAGS) if fast_flags else []
    if os.path.basename(compiler) in ("g++", "clang++"):
        return [compiler, opt, *arch_flags, *ff, "-x", "c", "-std=c99", *extra, "-fPIC", "-pthread", src_path, "-o", out_path]
    return [compiler, opt, *arch_flags, *ff, *extra, "-fPIC", "-pthread", src_path, "-o", out_path]


def _compile_shared_object(compiler: str, src_path: str, out_path: str, cache_dir: str) -> None:
    """Compile ``bpe_encoder.c`` into ``out_path`` using 13 balanced parallel TUs when multi-CPU, else single TU."""
    use_parallel = available_cpu_count() >= 4
    if use_parallel:
        parts: list[tuple[tuple[str, ...], str]] = [
            (("HALO_PART_1", "HALO_PART_2B2"), "-O0"),
            (("HALO_PART_2A", "HALO_PART_4B"), "-O0"),
            (("HALO_PART_2B1",), "-O0"),
            (("HALO_PART_2C",), "-O2"),
            (("HALO_PART_3A1",), "-O2"),
            (("HALO_PART_3A2",), "-O2"),
            (("HALO_PART_3B",), "-O2"),
            (("HALO_PART_3C", "HALO_PART_3C2"), "-O1"),
            (("HALO_PART_3D", "HALO_PART_3D2"), "-O1"),
            (("HALO_PART_3E", "HALO_PART_4C"), "-O0"),
            (("HALO_PART_3F1",), "-O2"),
            (("HALO_PART_3F2",), "-O2"),
            (("HALO_PART_4A",), "-O2"),
        ]
        objs: list[str] = []
        try:
            for idx in range(len(parts)):
                fd, opath = tempfile.mkstemp(prefix=f".tmp_p{idx}_", suffix=".o", dir=cache_dir)
                os.close(fd)
                objs.append(opath)

            def _compile_part(item: tuple[tuple[str, ...], str, str]) -> bool:
                macros, opt, opath = item
                cmd = _build_compile_cmd(
                    compiler, src_path, opath, march_native=True, part_macros=macros, opt=opt, fast_flags=True
                )
                res = subprocess.run(cmd, check=False, capture_output=True, text=True)
                if res.returncode != 0:
                    cmd = _build_compile_cmd(
                        compiler, src_path, opath, march_native=False, part_macros=macros, opt=opt, fast_flags=False
                    )
                    res2 = subprocess.run(cmd, check=False, capture_output=True, text=True)
                    return res2.returncode == 0
                return True

            with ThreadPoolExecutor(max_workers=len(parts)) as pool:
                ok_list = list(pool.map(_compile_part, [(m, o, p) for (m, o), p in zip(parts, objs, strict=True)]))
            if all(ok_list):
                link_cmd = [
                    compiler,
                    "-shared",
                    "-pthread",
                    "-Wl,--hash-style=gnu",
                    "-Wl,--no-eh-frame-hdr",
                    *objs,
                    "-o",
                    out_path,
                ]
                lres = subprocess.run(link_cmd, check=False, capture_output=True, text=True)
                if lres.returncode != 0:
                    subprocess.run(
                        [compiler, "-shared", "-pthread", *objs, "-o", out_path],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                return
        except Exception:
            pass
        finally:
            for opath in objs:
                with contextlib.suppress(OSError):
                    os.unlink(opath)

    cmd = _build_compile_cmd(compiler, src_path, out_path, march_native=True, fast_flags=True)
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        cmd = _build_compile_cmd(compiler, src_path, out_path, march_native=False, fast_flags=False)
        subprocess.run(cmd, check=True, capture_output=True, text=True)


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

    arch_tag = platform.machine() or "unknown"
    last_exc: Exception | None = None
    for root in _candidate_cache_roots():
        if not _is_exec_writable_dir(root):
            continue
        try:
            cache_dir = os.path.join(root, f"halo_bpe_{os.getuid()}_{arch_tag}_{src_hash}")
            so_path = os.path.join(cache_dir, "libhalo_bpe.so")
            if not os.path.exists(so_path):
                os.makedirs(cache_dir, exist_ok=True)
                fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".so", dir=cache_dir)
                os.close(fd)
                try:
                    _compile_shared_object(compiler, _C_SOURCE_PATH, tmp_path, cache_dir)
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
    __slots__ = ("_lib", "added_strs", "has_nfc", "native_added_ok", "ptr", "total_vocab_size")

    def __init__(
        self,
        lib: ctypes.CDLL,
        ptr: int,
        *,
        has_nfc: bool,
        native_added_ok: bool,
        added_strs: tuple[str, ...],
        total_vocab_size: int,
    ) -> None:
        self._lib = lib
        self.ptr = ptr
        self.has_nfc = has_nfc
        self.native_added_ok = native_added_ok
        self.added_strs = added_strs
        self.total_vocab_size = total_vocab_size

    def __del__(self) -> None:
        ptr = getattr(self, "ptr", None)
        if ptr:
            self.ptr = None
            self._lib.halo_bpe_free(ptr)


@dataclass(frozen=True)
class FastLocalBpeTokenizer:
    """Lightweight native-backed tokenizer handle loaded directly from local tokenizer.json + tokenizer_config.json."""

    model: _NativeBpeModel
    eos_token_id: int | None
    vocab_size: int
    split_special_tokens: bool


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


def _read_tokenizer_header_from_file(path: str) -> dict[str, Any] | None:
    """Read only the leading metadata prefix of ``tokenizer.json`` before ``"vocab":``."""
    try:
        with open(path, "rb") as f:
            # Read in chunks until "vocab": is seen (typically within the first 256 KB even for 1000 added tokens).
            chunks: list[bytes] = []
            needle = b'"vocab":'
            tail = b""
            while True:
                blk = f.read(1 << 18)
                if not blk:
                    break
                search = tail + blk
                pos = search.find(needle)
                if pos >= 0:
                    prefix = b"".join(chunks)
                    if tail:
                        prefix = prefix[: len(prefix) - len(tail)]
                    head_bytes = prefix + search[:pos] + b'"vocab":{}}}'
                    try:
                        return json.loads(head_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        break
                chunks.append(blk)
                tail = blk[-len(needle) :]
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _extract_native_spec(
    meta: dict[str, Any], split_special: bool
) -> tuple[int, bool, bool, list[bytes], list[int], list[str], bool] | None:
    """Return ``(regex_mode, has_nfc, ignore_merges, added_bytes, added_ids, added_strs, native_added_ok)``."""
    model = meta.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return None
    if (
        model.get("dropout") is not None
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
    ):
        return None
    ignore_merges = bool(model.get("ignore_merges", False))
    normalizer = meta.get("normalizer")
    pre = meta.get("pre_tokenizer")
    post = meta.get("post_processor")

    if model.get("byte_fallback"):
        # SentencePiece/Metaspace BPE (e.g. Gemma 4): Replace(" " -> "▁") normalizer + byte_fallback <0xXX>.
        if ignore_merges:
            return None
        if (
            not isinstance(normalizer, dict)
            or normalizer.get("type") != "Replace"
            or normalizer.get("pattern") != {"String": " "}
            or normalizer.get("content") != "\u2581"
        ):
            return None
        if pre is not None and not (
            isinstance(pre, dict)
            and pre.get("type") == "Split"
            and pre.get("pattern") == {"String": " "}
            and pre.get("behavior") == "MergedWithPrevious"
            and not pre.get("invert", False)
        ):
            return None
        if post is not None and (
            not isinstance(post, dict) or post.get("type") not in ("ByteLevel", "TemplateProcessing")
        ):
            return None
        has_nfc = False
        regex_mode = _REGEX_GEMMA_SP
    else:
        if model.get("fuse_unk"):
            return None
        has_nfc = isinstance(normalizer, dict) and normalizer.get("type") == "NFC"
        if normalizer is not None and not has_nfc:
            return None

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
        regex_mode = _SUPPORTED_REGEX_MODES.get(pattern["Regex"])
        if regex_mode is None:
            return None

        if (
            not isinstance(bl_step, dict)
            or bl_step.get("type") != "ByteLevel"
            or bl_step.get("add_prefix_space", False)
            or bl_step.get("use_regex", False)
        ):
            return None

        if post is not None and (
            not isinstance(post, dict) or post.get("type") not in ("ByteLevel", "TemplateProcessing")
        ):
            return None

    added_bytes: list[bytes] = []
    added_ids: list[int] = []
    added_strs: list[str] = []
    seen_added: set[bytes] = set()
    native_added_ok = True

    for entry in meta.get("added_tokens") or ():
        if not isinstance(entry, dict):
            continue
        if split_special and entry.get("special", False):
            continue
        content = entry.get("content")
        if not isinstance(content, str) or not content:
            continue
        if "\x00" in content:
            return None
        tok_id = entry.get("id")
        if (
            not isinstance(tok_id, int)
            or tok_id < 0
            or entry.get("lstrip", False)
            or entry.get("rstrip", False)
            or entry.get("single_word", False)
            or entry.get("normalized", False)
        ):
            native_added_ok = False
            tok_id = -1
        raw_b = content.encode("utf-8")
        if raw_b not in seen_added:
            seen_added.add(raw_b)
            added_bytes.append(raw_b)
            added_ids.append(tok_id)
            added_strs.append(content)
        if has_nfc and entry.get("normalized", False):
            nfc_content = unicodedata.normalize("NFC", content)
            if "\x00" in nfc_content:
                return None
            if nfc_content and nfc_content != content:
                nfc_b = nfc_content.encode("utf-8")
                if nfc_b not in seen_added:
                    seen_added.add(nfc_b)
                    added_bytes.append(nfc_b)
                    added_ids.append(-1)
                    added_strs.append(nfc_content)
    return regex_mode, has_nfc, ignore_merges, added_bytes, added_ids, added_strs, native_added_ok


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
    regex_mode, has_nfc, ignore_merges, added_bytes, added_ids, added_strs, native_added_ok = spec

    raw_bytes = raw_json.encode("utf-8")
    cache_key = (hashlib.sha256(raw_bytes).hexdigest(), split_special)
    with _model_cache_lock:
        cached = _model_cache.get(cache_key)
        if cached is not None:
            return cached

    n_added = len(added_bytes)
    c_added = (ctypes.c_char_p * n_added)(*added_bytes) if n_added else None
    c_lens = (ctypes.c_int32 * n_added)(*(len(b) for b in added_bytes)) if n_added else None
    c_ids = (ctypes.c_int32 * n_added)(*added_ids) if n_added else None
    ptr = lib.halo_bpe_create(
        raw_bytes,
        len(raw_bytes),
        regex_mode,
        1 if has_nfc else 0,
        1 if ignore_merges else 0,
        c_added,
        c_lens,
        c_ids,
        n_added,
        1 if native_added_ok else 0,
    )
    if not ptr:
        return None
    total_vocab = int(lib.halo_bpe_total_vocab_size(ptr))
    model = _NativeBpeModel(
        lib,
        int(ptr),
        has_nfc=has_nfc,
        native_added_ok=native_added_ok,
        added_strs=tuple(added_strs),
        total_vocab_size=total_vocab,
    )
    with _model_cache_lock:
        if len(_model_cache) >= 8:
            _model_cache.clear()
        _model_cache[cache_key] = model
    return model


def _extract_token_content(val: Any) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str):
        return val["content"]
    return None


def try_load_fast_local_bpe_tokenizer(model_dir: str) -> FastLocalBpeTokenizer | None:
    """Load a local directory's ByteLevel BPE tokenizer directly into C99 without Rust ``AutoTokenizer`` startup.

    Returns ``None`` if any config file, override, or tokenizer feature cannot be verified with 100% certainty.
    """
    if not os.path.isdir(model_dir):
        return None
    tjson_path = os.path.join(model_dir, "tokenizer.json")
    tcfg_path = os.path.join(model_dir, "tokenizer_config.json")
    if not (os.path.isfile(tjson_path) and os.path.isfile(tcfg_path)):
        return None
    # Overlap cold C99 compilation with JSON config & tokenizer.json header parsing.
    lib_fut = None
    pool: ThreadPoolExecutor | None = None
    if not _native_state["loaded"]:
        pool = ThreadPoolExecutor(max_workers=1)
        lib_fut = pool.submit(_native_lib)
    try:
        try:
            with open(tcfg_path, encoding="utf-8") as f:
                tcfg = json.load(f)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(tcfg, dict):
            return None

        # Refuse custom code tokenizers (auto_map) so custom subclasses run through AutoTokenizer.
        if tcfg.get("auto_map"):
            return None

        split_special = bool(tcfg.get("split_special_tokens", False))
        meta = _read_tokenizer_header_from_file(tjson_path)
        if meta is None:
            return None
        spec = _extract_native_spec(meta, split_special)
        if spec is None:
            return None
        lib = lib_fut.result() if lib_fut is not None else _native_lib()
        if lib is None:
            return None
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    regex_mode, has_nfc, ignore_merges, added_bytes, added_ids, added_strs, native_added_ok = spec

    # Map every added token in tokenizer.json by content -> id and id -> content.
    tjson_added_by_content: dict[str, int] = {}
    tjson_added_by_id: dict[int, str] = {}
    for entry in meta.get("added_tokens") or ():
        if isinstance(entry, dict) and isinstance(entry.get("content"), str) and isinstance(entry.get("id"), int):
            tjson_added_by_content[entry["content"]] = entry["id"]
            tjson_added_by_id[entry["id"]] = entry["content"]

    # Verify tokenizer_config.json added_tokens_decoder does not declare tokens absent from tokenizer.json.
    decoder_map = tcfg.get("added_tokens_decoder")
    if isinstance(decoder_map, dict):
        for k_str, entry in decoder_map.items():
            if not isinstance(entry, dict):
                return None
            content = entry.get("content")
            try:
                tid = int(k_str)
            except ValueError:
                return None
            if not isinstance(content, str) or tjson_added_by_id.get(tid) != content:
                return None

    # Verify added_tokens.json (if present) does not add extra tokens beyond tokenizer.json.
    added_json_path = os.path.join(model_dir, "added_tokens.json")
    if os.path.isfile(added_json_path):
        try:
            with open(added_json_path, encoding="utf-8") as f:
                extra_added = json.load(f)
            if isinstance(extra_added, dict):
                for content, tid in extra_added.items():
                    if tjson_added_by_content.get(content) != tid:
                        return None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None

    # Resolve eos_token from tokenizer_config.json (and check special_tokens_map.json agrees if present).
    eos_str = _extract_token_content(tcfg.get("eos_token"))
    stm_path = os.path.join(model_dir, "special_tokens_map.json")
    if os.path.isfile(stm_path):
        try:
            with open(stm_path, encoding="utf-8") as f:
                stm = json.load(f)
            if isinstance(stm, dict) and "eos_token" in stm:
                stm_eos = _extract_token_content(stm.get("eos_token"))
                if stm_eos is not None and eos_str is not None and stm_eos != eos_str:
                    return None
                if eos_str is None:
                    eos_str = stm_eos
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None

    eos_id: int | None = None
    if eos_str is not None:
        eos_id = tjson_added_by_content.get(eos_str)
        if eos_id is None:
            return None

    n_added = len(added_bytes)
    c_added = (ctypes.c_char_p * n_added)(*added_bytes) if n_added else None
    c_lens = (ctypes.c_int32 * n_added)(*(len(b) for b in added_bytes)) if n_added else None
    c_ids = (ctypes.c_int32 * n_added)(*added_ids) if n_added else None
    ptr = lib.halo_bpe_create_from_file(
        tjson_path.encode("utf-8"),
        regex_mode,
        1 if has_nfc else 0,
        1 if ignore_merges else 0,
        c_added,
        c_lens,
        c_ids,
        n_added,
        1 if native_added_ok else 0,
    )
    if not ptr:
        return None
    total_vocab = int(lib.halo_bpe_total_vocab_size(ptr))
    if total_vocab <= 0 or total_vocab >= (1 << 31):
        lib.halo_bpe_free(ptr)
        return None

    model = _NativeBpeModel(
        lib,
        int(ptr),
        has_nfc=has_nfc,
        native_added_ok=native_added_ok,
        added_strs=tuple(added_strs),
        total_vocab_size=total_vocab,
    )
    return FastLocalBpeTokenizer(
        model=model,
        eos_token_id=eos_id,
        vocab_size=total_vocab,
        split_special_tokens=split_special,
    )


def _available_thread_count() -> int:
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else available_cpu_count()
    return max(1, min(affinity, available_cpu_count()))


_NON_ASCII_RUN_RE = re.compile(r"[^\x00-\x7f]+")


def _can_python_nfc_reencode(text: str, added_strs: tuple[str, ...]) -> bool:
    """True when Python's ``unicodedata.normalize('NFC', text)`` is provably identical to Rust tokenizers' NFC."""
    if not text.isascii():
        seen: set[str] = set()
        for run in _NON_ASCII_RUN_RE.findall(text):
            for ch in run:
                if ch not in seen:
                    seen.add(ch)
                    if unicodedata.category(ch) == "Cn":
                        return False
    if added_strs:
        # Fast pre-check by distinct first characters (e.g. only '<' for Qwen3!) avoids O(N*K) full-string scans.
        first_chars = {tok[0] for tok in added_strs if tok}
        if any(fc in text for fc in first_chars):
            for tok in added_strs:
                if tok in text:
                    return False
    return True


def _encode_via_native_skip_nfc(
    model: _NativeBpeModel,
    texts: list[str],
    *,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    threads: int,
) -> tuple[list[np.ndarray], list[int]] | None:
    """Re-encode already-NFC-normalized strings through C99 with ``skip_nfc=1``."""
    encoded_list = [t.encode("utf-8") for t in texts]
    offs_np = np.empty(len(encoded_list) + 1, dtype=np.int64)
    offs_np[0] = 0
    pos = 0
    for i, b in enumerate(encoded_list):
        pos += len(b)
        offs_np[i + 1] = pos
    data_np = np.frombuffer(b"".join(encoded_list), dtype=np.uint8)
    off_ptr = offs_np.ctypes.data
    data_ptr = data_np.ctypes.data if len(data_np) else 0
    lib = model._lib
    c_eos = int(eos_id) if (add_eos and eos_id is not None) else -1
    c_cap = int(cap) if truncate else -1
    h = _BpeEncodeHandle()
    rc = lib.halo_bpe_encode_arrow(
        model.ptr,
        off_ptr,
        1,
        data_ptr,
        0,
        0,
        0,
        1,
        len(texts),
        c_eos,
        c_cap,
        min(threads, max(1, len(texts))),
        1,
        ctypes.byref(h),
    )
    if rc != 0:
        return None
    if int(h.num_fallback) != 0:
        lib.halo_bpe_job_free(h.job_ptr)
        return None
    res = _BpeFinalizeResult()
    rc2 = lib.halo_bpe_finalize_arrow(h.job_ptr, 0, 0, _MAX_ARROW_LIST_TOKENS, ctypes.byref(res))
    if rc2 != 0:
        return None
    try:
        if int(res.num_chunks) != 1 or int(res.total_rows) != len(texts):
            return None
        n_rows = int(res.chunk_rows[0])
        n_toks = int(res.chunk_tokens[0])
        offs = np.ctypeslib.as_array(
            ctypes.cast(res.chunk_offsets[0], ctypes.POINTER(ctypes.c_int32)), shape=(n_rows + 1,)
        ).copy()
        vals = np.ctypeslib.as_array(
            ctypes.cast(res.chunk_values[0], ctypes.POINTER(ctypes.c_int32)), shape=(n_toks,)
        ).copy()
        lens = (offs[1:] - offs[:-1]).tolist()
        slices = [vals[offs[i] : offs[i + 1]] for i in range(n_rows)]
        return slices, lens
    finally:
        for c in range(int(res.num_chunks)):
            lib.halo_bpe_free_buffer(res.chunk_offsets[c])
            lib.halo_bpe_free_buffer(res.chunk_values[c])
        lib.halo_bpe_free_buffer(ctypes.cast(res.chunk_rows, ctypes.c_void_p).value)
        lib.halo_bpe_free_buffer(ctypes.cast(res.chunk_tokens, ctypes.c_void_p).value)
        lib.halo_bpe_free_buffer(ctypes.cast(res.chunk_offsets, ctypes.c_void_p).value)
        lib.halo_bpe_free_buffer(ctypes.cast(res.chunk_values, ctypes.c_void_p).value)


def _resolve_fallback_texts(
    model: _NativeBpeModel,
    fb_texts: list[str],
    *,
    backend_tokenizer: Any | None,
    lazy_backend_fn: Callable[[], Any] | None,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    threads: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode fallback documents, using Python NFC + C99 skip-NFC when provably exact, else HF backend."""
    nfb = len(fb_texts)
    if nfb == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    out_slices: list[np.ndarray | None] = [None] * nfb
    fb_lens_np = np.empty(nfb, dtype=np.int32)

    nfc_indices: list[int] = []
    nfc_texts: list[str] = []
    hf_indices: list[int] = []
    hf_texts: list[str] = []

    if model.has_nfc and model.native_added_ok:
        is_norm = unicodedata.is_normalized
        norm_fn = unicodedata.normalize
        for i, text in enumerate(fb_texts):
            if text and _can_python_nfc_reencode(text, model.added_strs):
                norm = text if is_norm("NFC", text) else norm_fn("NFC", text)
                if norm:
                    nfc_indices.append(i)
                    nfc_texts.append(norm)
                    continue
            hf_indices.append(i)
            hf_texts.append(text)
    else:
        hf_indices = list(range(nfb))
        hf_texts = fb_texts

    if nfc_texts:
        reenc = _encode_via_native_skip_nfc(
            model,
            nfc_texts,
            eos_id=eos_id,
            add_eos=add_eos,
            truncate=truncate,
            cap=cap,
            threads=threads,
        )
        if reenc is not None:
            slices, lens = reenc
            for idx, sl, ln in zip(nfc_indices, slices, lens, strict=True):
                out_slices[idx] = sl
                fb_lens_np[idx] = ln
        else:
            hf_indices.extend(nfc_indices)
            hf_texts.extend(nfc_texts)

    if hf_texts:
        bt = backend_tokenizer if backend_tokenizer is not None else (lazy_backend_fn() if lazy_backend_fn else None)
        if bt is None:
            raise RuntimeError("Native BPE fallback requires a HuggingFace backend tokenizer.")
        prev_par = os.environ.get("TOKENIZERS_PARALLELISM")
        prev_ray = os.environ.get("RAYON_NUM_THREADS")
        try:
            os.environ["TOKENIZERS_PARALLELISM"] = "true" if threads > 1 else "false"
            if threads > 1 and prev_ray is None:
                os.environ["RAYON_NUM_THREADS"] = str(threads)
            encs = bt.encode_batch_fast(hf_texts, add_special_tokens=False)
        finally:
            if prev_par is None:
                os.environ.pop("TOKENIZERS_PARALLELISM", None)
            else:
                os.environ["TOKENIZERS_PARALLELISM"] = prev_par
            if prev_ray is None:
                os.environ.pop("RAYON_NUM_THREADS", None)
            else:
                os.environ["RAYON_NUM_THREADS"] = prev_ray
        for idx, enc in zip(hf_indices, encs, strict=True):
            ids = enc.ids
            if truncate and len(ids) > cap:
                ids = ids[:cap]
            if add_eos and eos_id is not None:
                ids.append(eos_id)
            fb_lens_np[idx] = len(ids)
            out_slices[idx] = np.asarray(ids, dtype=np.int32)

    non_empty = [sl for sl in out_slices if sl is not None and len(sl) > 0]
    fb_vals_np = np.concatenate(non_empty) if non_empty else np.empty(0, dtype=np.int32)
    return fb_vals_np, fb_lens_np


def _finalize_handle_to_arrow(
    model: _NativeBpeModel,
    handle: _BpeEncodeHandle,
    fb_vals_np: np.ndarray,
    fb_lens_np: np.ndarray,
    *,
    include_attention_mask: bool,
    zero_copy_chunks: bool = False,
) -> tuple[list[pa.Array], list[pa.Array], int] | None:
    lib = model._lib
    res = _BpeFinalizeResult()
    max_toks_arg = 0 if (zero_copy_chunks and not include_attention_mask) else _MAX_ARROW_LIST_TOKENS
    rc2 = lib.halo_bpe_finalize_arrow(
        handle.job_ptr,
        fb_vals_np.ctypes.data if len(fb_vals_np) else 0,
        fb_lens_np.ctypes.data if len(fb_lens_np) else 0,
        max_toks_arg,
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
        ones_pa = None
        if include_attention_mask:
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
            id_chunks.append(ids_arr)
            if include_attention_mask and ones_pa is not None:
                mask_arr = pa.ListArray.from_buffers(
                    pa.list_(pa.int8()), c_rows, [None, off_buf_c], children=[ones_pa.slice(0, c_toks)]
                )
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
    include_attention_mask: bool = True,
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
        0,
        ctypes.byref(handle),
    )
    if rc != 0:
        return None

    try:
        nfb = int(handle.num_fallback)
        if nfb > 0:
            fb_rows_np = np.ctypeslib.as_array(handle.fallback_rows, shape=(nfb,)).copy()
            if idx_arr is not None:
                src_rows = idx_arr.take(pa.array(fb_rows_np, type=pa.int64()))
                fb_texts = arr.take(src_rows).to_pylist()
            else:
                fb_texts = arr.take(pa.array(fb_rows_np, type=pa.int64())).to_pylist()
            fb_vals_np, fb_lens_np = _resolve_fallback_texts(
                model,
                fb_texts,
                backend_tokenizer=backend_tokenizer,
                lazy_backend_fn=None,
                eos_id=eos_id,
                add_eos=add_eos,
                truncate=truncate,
                cap=cap,
                threads=threads,
            )
        else:
            fb_vals_np = np.empty(0, dtype=np.int32)
            fb_lens_np = np.empty(0, dtype=np.int32)
    except BaseException:
        lib.halo_bpe_job_free(handle.job_ptr)
        raise

    return _finalize_handle_to_arrow(
        model, handle, fb_vals_np, fb_lens_np, include_attention_mask=include_attention_mask
    )


def encode_parquet_column_native(
    model: _NativeBpeModel,
    parquet_path: str,
    text_col_name: str,
    *,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    num_threads: int,
    include_attention_mask: bool = True,
    backend_tokenizer: Any | None = None,
    lazy_backend_fn: Callable[[], Any] | None = None,
    zero_copy_chunks: bool = False,
) -> tuple[list[pa.Array], list[pa.Array], int, int] | None:
    """Fused parallel C99 Snappy Parquet page reader + ByteLevel BPE directly into Arrow ListArray chunks.

    Returns ``(id_chunks, mask_chunks, kept_rows, input_rows)`` or ``None`` if the parquet file uses
    unsupported compression/schema/encoding (caller falls back cleanly to PyArrow).
    """
    lib = model._lib
    threads = max(1, min(num_threads, _available_thread_count()))
    c_eos = int(eos_id) if (add_eos and eos_id is not None) else -1
    c_cap = int(cap) if truncate else -1

    handle = _BpeEncodeHandle()
    rc = lib.halo_bpe_encode_parquet(
        model.ptr,
        parquet_path.encode("utf-8"),
        text_col_name.encode("utf-8"),
        c_eos,
        c_cap,
        threads,
        ctypes.byref(handle),
    )
    if rc != 0:
        return None

    input_rows = int(handle.total_input_rows)
    try:
        nfb = int(handle.num_fallback)
        if nfb > 0:
            offs = np.ctypeslib.as_array(handle.fb_utf8_offs, shape=(nfb + 1,))
            total_b = int(offs[-1])
            raw_mv = (
                memoryview(np.ctypeslib.as_array(handle.fb_utf8_buf, shape=(total_b,)))
                if total_b > 0
                else memoryview(b"")
            )
            fb_texts: list[str] = []
            for i in range(nfb):
                s_bytes = bytes(raw_mv[int(offs[i]) : int(offs[i + 1])])
                try:
                    fb_texts.append(s_bytes.decode("utf-8"))
                except UnicodeDecodeError:
                    lib.halo_bpe_job_free(handle.job_ptr)
                    return None
            fb_vals_np, fb_lens_np = _resolve_fallback_texts(
                model,
                fb_texts,
                backend_tokenizer=backend_tokenizer,
                lazy_backend_fn=lazy_backend_fn,
                eos_id=eos_id,
                add_eos=add_eos,
                truncate=truncate,
                cap=cap,
                threads=threads,
            )
        else:
            fb_vals_np = np.empty(0, dtype=np.int32)
            fb_lens_np = np.empty(0, dtype=np.int32)
    except BaseException:
        lib.halo_bpe_job_free(handle.job_ptr)
        raise

    fin = _finalize_handle_to_arrow(
        model,
        handle,
        fb_vals_np,
        fb_lens_np,
        include_attention_mask=include_attention_mask,
        zero_copy_chunks=zero_copy_chunks,
    )
    if fin is None:
        return None
    id_chunks, mask_chunks, kept_rows = fin
    return id_chunks, mask_chunks, kept_rows, input_rows
