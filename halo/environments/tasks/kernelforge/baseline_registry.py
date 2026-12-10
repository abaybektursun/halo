# Copyright 2026 Halo Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Immutable 5-key SHA-256 hash-pinned baseline evaluation registry for KernelForge."""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "BaselineImmutabilityError",
    "BaselineIntegrityError",
    "BaselineInvariantKey",
    "BaselineRecord",
    "REGISTRY_SCHEMA_VERSION",
    "RegistryIntegrityReport",
    "compute_decode_flags_fingerprint",
    "compute_file_sha256",
    "compute_invariants_sha256",
    "lookup_baseline",
    "register_baseline",
    "verify_registry_integrity",
]

REGISTRY_SCHEMA_VERSION = 1
_INDEX_FILENAME = "registry_index.json"
_ENTRIES_DIRNAME = "entries"
_READ_CHUNK_BYTES = 1024 * 1024
_INVARIANT_FIELDS = (
    "model_fingerprint",
    "suite_sha256",
    "gpu_sku",
    "guards_version",
    "decode_flags_sha256",
)


class BaselineImmutabilityError(ValueError):
    """Raised when attempting to overwrite an immutable baseline entry with different content."""


class BaselineIntegrityError(RuntimeError):
    """Raised when a stored baseline artifact fails SHA-256 or schema verification."""


def _validate_non_empty_str(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object to deterministic UTF-8 JSON bytes preserving scalar types."""
    normalized = _normalize_for_canonical_json(obj)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _normalize_for_canonical_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, Mapping):
        return {str(k): _normalize_for_canonical_json(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_canonical_json(item) for item in obj]
    if isinstance(obj, (set, frozenset)):
        items = [_normalize_for_canonical_json(item) for item in obj]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
    raise TypeError(f"Unsupported value type for canonical JSON fingerprinting: {type(obj).__name__}")


def compute_file_sha256(path: str | Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a regular file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File does not exist for SHA-256 computation: {file_path}")
    if file_path.is_dir():
        raise IsADirectoryError(f"Expected regular file for SHA-256 computation, got directory: {file_path}")
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(_READ_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_decode_flags_fingerprint(decode_flags: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint for decode and evaluation flags.

    Preserves exact boolean/numeric/list distinctions so any change to ``allow_tf32``,
    ``max_tokens``, ``seeds``, temperature, or sampling flags yields a distinct hash.
    """
    if not isinstance(decode_flags, Mapping) or not decode_flags:
        raise ValueError("decode_flags must be a non-empty mapping")
    # Tag scalar types explicitly so bool False vs int 0 or int 1 vs float 1.0 never collide.
    typed_payload = _tag_types_for_fingerprint(decode_flags)
    return hashlib.sha256(_canonical_json_bytes(typed_payload)).hexdigest()


def _tag_types_for_fingerprint(obj: Any) -> Any:
    if obj is None:
        return {"__t__": "null", "v": None}
    if isinstance(obj, bool):
        return {"__t__": "bool", "v": obj}
    if isinstance(obj, int):
        return {"__t__": "int", "v": obj}
    if isinstance(obj, float):
        return {"__t__": "float", "v": obj}
    if isinstance(obj, str):
        return {"__t__": "str", "v": obj}
    if isinstance(obj, Path):
        return {"__t__": "path", "v": obj.as_posix()}
    if isinstance(obj, Mapping):
        return {
            "__t__": "dict",
            "v": {str(k): _tag_types_for_fingerprint(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))},
        }
    if isinstance(obj, (list, tuple)):
        return {"__t__": "seq", "v": [_tag_types_for_fingerprint(item) for item in obj]}
    if isinstance(obj, (set, frozenset)):
        tagged = [_tag_types_for_fingerprint(item) for item in obj]
        tagged.sort(key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
        return {"__t__": "set", "v": tagged}
    raise TypeError(f"Unsupported value type in decode_flags: {type(obj).__name__}")


@dataclass(frozen=True)
class BaselineInvariantKey:
    """All 5 scientific invariants required for an exact baseline cache hit."""

    model_fingerprint: str
    suite_sha256: str
    gpu_sku: str
    guards_version: str
    decode_flags_sha256: str

    def __post_init__(self) -> None:
        for field_name in _INVARIANT_FIELDS:
            cleaned = _validate_non_empty_str(field_name, getattr(self, field_name))
            object.__setattr__(self, field_name, cleaned)

    def to_dict(self) -> dict[str, str]:
        return {
            "model_fingerprint": self.model_fingerprint,
            "suite_sha256": self.suite_sha256,
            "gpu_sku": self.gpu_sku,
            "guards_version": self.guards_version,
            "decode_flags_sha256": self.decode_flags_sha256,
        }

    def compute_sha256(self) -> str:
        return hashlib.sha256(_canonical_json_bytes(self.to_dict())).hexdigest()


@dataclass(frozen=True)
class BaselineRecord:
    """Verified immutable baseline record returned on an exact 5-key cache hit."""

    key: BaselineInvariantKey
    key_sha256: str
    payload_sha256: str
    payload_path: str
    payload: dict[str, Any]
    registered_at_utc: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key.to_dict(),
            "key_sha256": self.key_sha256,
            "payload_sha256": self.payload_sha256,
            "payload_path": self.payload_path,
            "payload": copy.deepcopy(self.payload),
            "registered_at_utc": self.registered_at_utc,
            "metadata": copy.deepcopy(self.metadata),
        }


@dataclass(frozen=True)
class RegistryIntegrityReport:
    """Verification report across every registered baseline entry."""

    ok: bool
    total_entries: int
    verified_entries: int
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "total_entries": self.total_entries,
            "verified_entries": self.verified_entries,
            "errors": list(self.errors),
        }


def compute_invariants_sha256(
    *,
    model_fingerprint: str,
    suite_sha256: str,
    gpu_sku: str,
    guards_version: str,
    decode_flags_sha256: str,
) -> str:
    """Compute the canonical SHA-256 key over all 5 baseline scientific invariants."""
    key = BaselineInvariantKey(
        model_fingerprint=model_fingerprint,
        suite_sha256=suite_sha256,
        gpu_sku=gpu_sku,
        guards_version=guards_version,
        decode_flags_sha256=decode_flags_sha256,
    )
    return key.compute_sha256()


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target_path.parent, prefix=f".{target_path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_index(registry_root: Path) -> dict[str, Any]:
    index_path = registry_root / _INDEX_FILENAME
    if not index_path.exists():
        return {"schema_version": REGISTRY_SCHEMA_VERSION, "entries": {}}
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BaselineIntegrityError(f"Corrupt baseline registry index at {index_path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
        raise BaselineIntegrityError(f"Invalid baseline registry index structure at {index_path}")
    if data.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        raise BaselineIntegrityError(
            f"Unsupported registry schema_version={data.get('schema_version')!r} at {index_path}"
        )
    return data


def _serialize_payload(baseline_payload: Mapping[str, Any]) -> tuple[dict[str, Any], bytes, str]:
    if not isinstance(baseline_payload, Mapping):
        raise TypeError(f"baseline_payload must be a mapping, got {type(baseline_payload).__name__}")
    canonical_bytes = _canonical_json_bytes(dict(baseline_payload))
    payload_sha256 = hashlib.sha256(canonical_bytes).hexdigest()
    normalized_dict = json.loads(canonical_bytes.decode("utf-8"))
    return normalized_dict, canonical_bytes, payload_sha256


def register_baseline(
    registry_dir: str | Path,
    *,
    model_fingerprint: str,
    suite_sha256: str,
    gpu_sku: str,
    guards_version: str,
    decode_flags_sha256: str,
    baseline_payload: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
    allow_idempotent: bool = True,
) -> BaselineRecord:
    """Register an immutable canonical baseline keyed by all 5 scientific invariants.

    Re-registering the exact same 5-key tuple with identical payload bytes succeeds when
    ``allow_idempotent=True``; attempting to overwrite an existing key with different payload
    content raises ``BaselineImmutabilityError``.
    """
    registry_root = Path(registry_dir)
    key = BaselineInvariantKey(
        model_fingerprint=model_fingerprint,
        suite_sha256=suite_sha256,
        gpu_sku=gpu_sku,
        guards_version=guards_version,
        decode_flags_sha256=decode_flags_sha256,
    )
    key_sha256 = key.compute_sha256()
    normalized_payload, payload_bytes, payload_sha256 = _serialize_payload(baseline_payload)
    normalized_meta = dict(metadata) if metadata is not None else {}

    index = _load_index(registry_root)
    entries: dict[str, Any] = index["entries"]
    rel_payload_path = f"{_ENTRIES_DIRNAME}/{key_sha256}.json"
    abs_payload_path = registry_root / rel_payload_path

    if key_sha256 in entries:
        existing = entries[key_sha256]
        existing_sha = existing.get("payload_sha256")
        if existing_sha == payload_sha256 and allow_idempotent:
            if not abs_payload_path.exists():
                raise BaselineIntegrityError(
                    f"Existing baseline entry {key_sha256} is missing payload file {abs_payload_path}"
                )
            actual_sha = compute_file_sha256(abs_payload_path)
            if actual_sha != existing_sha:
                raise BaselineIntegrityError(
                    f"Existing baseline payload tampered for {key_sha256}: expected {existing_sha}, got {actual_sha}"
                )
            return BaselineRecord(
                key=key,
                key_sha256=key_sha256,
                payload_sha256=existing_sha,
                payload_path=str(abs_payload_path),
                payload=copy.deepcopy(normalized_payload),
                registered_at_utc=str(existing["registered_at_utc"]),
                metadata=copy.deepcopy(existing.get("metadata", {})),
            )
        raise BaselineImmutabilityError(
            f"Baseline entry {key_sha256} already exists and is immutable "
            f"(existing payload_sha256={existing_sha}, attempted={payload_sha256})."
        )

    registered_at_utc = datetime.datetime.now(datetime.UTC).isoformat()
    _atomic_write_bytes(abs_payload_path, payload_bytes)
    entries[key_sha256] = {
        "key": key.to_dict(),
        "key_sha256": key_sha256,
        "payload_file": rel_payload_path,
        "payload_sha256": payload_sha256,
        "registered_at_utc": registered_at_utc,
        "metadata": normalized_meta,
    }
    index_bytes = _canonical_json_bytes(index)
    _atomic_write_bytes(registry_root / _INDEX_FILENAME, index_bytes)

    return BaselineRecord(
        key=key,
        key_sha256=key_sha256,
        payload_sha256=payload_sha256,
        payload_path=str(abs_payload_path),
        payload=copy.deepcopy(normalized_payload),
        registered_at_utc=registered_at_utc,
        metadata=copy.deepcopy(normalized_meta),
    )


def lookup_baseline(
    registry_dir: str | Path,
    *,
    model_fingerprint: str,
    suite_sha256: str,
    gpu_sku: str,
    guards_version: str,
    decode_flags_sha256: str,
    verify_integrity: bool = True,
) -> BaselineRecord | None:
    """Look up a verified cached baseline by exact 5-key scientific invariant match.

    Returns ``None`` on any mismatch of ``model_fingerprint``, ``suite_sha256``,
    ``gpu_sku``, ``guards_version``, or ``decode_flags_sha256``.
    """
    registry_root = Path(registry_dir)
    key = BaselineInvariantKey(
        model_fingerprint=model_fingerprint,
        suite_sha256=suite_sha256,
        gpu_sku=gpu_sku,
        guards_version=guards_version,
        decode_flags_sha256=decode_flags_sha256,
    )
    key_sha256 = key.compute_sha256()

    index_path = registry_root / _INDEX_FILENAME
    if not index_path.exists():
        return None
    index = _load_index(registry_root)
    entry = index["entries"].get(key_sha256)
    if entry is None:
        return None

    stored_key = entry.get("key")
    if not isinstance(stored_key, dict) or stored_key != key.to_dict():
        return None

    payload_file = entry.get("payload_file")
    expected_payload_sha = entry.get("payload_sha256")
    if not isinstance(payload_file, str) or not isinstance(expected_payload_sha, str):
        raise BaselineIntegrityError(f"Malformed registry metadata for key {key_sha256}")

    abs_payload_path = registry_root / payload_file
    if not abs_payload_path.exists():
        raise BaselineIntegrityError(f"Missing baseline payload file for key {key_sha256}: {abs_payload_path}")

    if verify_integrity:
        actual_sha = compute_file_sha256(abs_payload_path)
        if actual_sha != expected_payload_sha:
            raise BaselineIntegrityError(
                f"Baseline payload SHA-256 mismatch for key {key_sha256}: "
                f"expected {expected_payload_sha}, got {actual_sha}"
            )

    try:
        payload = json.loads(abs_payload_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BaselineIntegrityError(f"Corrupt baseline payload JSON for key {key_sha256}: {exc}") from exc
    if not isinstance(payload, dict):
        raise BaselineIntegrityError(f"Baseline payload for key {key_sha256} must be a JSON object")

    return BaselineRecord(
        key=key,
        key_sha256=key_sha256,
        payload_sha256=expected_payload_sha,
        payload_path=str(abs_payload_path),
        payload=copy.deepcopy(payload),
        registered_at_utc=str(entry.get("registered_at_utc", "")),
        metadata=copy.deepcopy(entry.get("metadata", {})),
    )


def verify_registry_integrity(registry_dir: str | Path) -> RegistryIntegrityReport:
    """Verify every index entry, 5-key SHA-256 digest, and payload SHA-256 in the registry."""
    registry_root = Path(registry_dir)
    index_path = registry_root / _INDEX_FILENAME
    if not index_path.exists():
        return RegistryIntegrityReport(ok=True, total_entries=0, verified_entries=0, errors=())

    try:
        index = _load_index(registry_root)
    except BaselineIntegrityError as exc:
        return RegistryIntegrityReport(ok=False, total_entries=0, verified_entries=0, errors=(str(exc),))

    entries: dict[str, Any] = index["entries"]
    errors: list[str] = []
    verified = 0

    for entry_key_sha, entry in sorted(entries.items()):
        if not isinstance(entry, dict):
            errors.append(f"Entry {entry_key_sha}: expected JSON object")
            continue
        raw_key = entry.get("key")
        if not isinstance(raw_key, dict):
            errors.append(f"Entry {entry_key_sha}: missing or invalid invariant key mapping")
            continue
        try:
            invariant_key = BaselineInvariantKey(
                model_fingerprint=raw_key["model_fingerprint"],
                suite_sha256=raw_key["suite_sha256"],
                gpu_sku=raw_key["gpu_sku"],
                guards_version=raw_key["guards_version"],
                decode_flags_sha256=raw_key["decode_flags_sha256"],
            )
        except (KeyError, ValueError, TypeError) as exc:
            errors.append(f"Entry {entry_key_sha}: invalid 5-key invariants ({exc})")
            continue

        recomputed_key_sha = invariant_key.compute_sha256()
        if recomputed_key_sha != entry_key_sha or entry.get("key_sha256") != entry_key_sha:
            errors.append(
                f"Entry {entry_key_sha}: key SHA-256 mismatch "
                f"(recomputed={recomputed_key_sha}, recorded={entry.get('key_sha256')})"
            )
            continue

        payload_file = entry.get("payload_file")
        expected_payload_sha = entry.get("payload_sha256")
        if not isinstance(payload_file, str) or not isinstance(expected_payload_sha, str):
            errors.append(f"Entry {entry_key_sha}: missing payload_file or payload_sha256")
            continue

        abs_payload_path = registry_root / payload_file
        if not abs_payload_path.exists():
            errors.append(f"Entry {entry_key_sha}: missing payload file {abs_payload_path}")
            continue

        actual_payload_sha = compute_file_sha256(abs_payload_path)
        if actual_payload_sha != expected_payload_sha:
            errors.append(
                f"Entry {entry_key_sha}: payload SHA-256 mismatch "
                f"(expected={expected_payload_sha}, actual={actual_payload_sha})"
            )
            continue

        try:
            payload_obj = json.loads(abs_payload_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Entry {entry_key_sha}: unreadable payload JSON ({exc})")
            continue
        if not isinstance(payload_obj, dict):
            errors.append(f"Entry {entry_key_sha}: payload JSON is not an object")
            continue

        verified += 1

    return RegistryIntegrityReport(
        ok=len(errors) == 0,
        total_entries=len(entries),
        verified_entries=verified,
        errors=tuple(errors),
    )
