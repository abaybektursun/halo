#!/usr/bin/env python
"""Unit and SHA-256 bit-exactness tests for native C++17 IS-BFD-FIFO packer and Python fallback."""

from __future__ import annotations

import hashlib
import os
import tempfile

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from trl.data_utils import _pack_bfd as trl_pack_bfd

from halo.data.pipeline import bfd_packer
from halo.data.pipeline.bfd_packer import (
    _compile_and_load,
    is_native_packer_available,
    pack_bfd,
    pack_bfd_batches,
)
from halo.data.pipeline.coordinated_map import _PACK_BATCH_ROWS, _pack_batches, coordinated_pack


def _table_digest(table: pa.Table) -> str:
    """Hash schema names/types and every row's exact arrays and offsets."""
    h = hashlib.sha256()
    for field in table.schema:
        h.update(f"{field.name}:{field.type}|".encode())
    for name in table.column_names:
        arr = table.column(name).combine_chunks()
        h.update(f"col={name}:len={len(arr)}|".encode())
        for buf in arr.buffers():
            h.update(b"<null>|" if buf is None else hashlib.sha256(memoryview(buf)).digest())
        if hasattr(arr, "values") and arr.values is not None:
            for buf in arr.values.buffers():
                h.update(b"<null>|" if buf is None else hashlib.sha256(memoryview(buf)).digest())
    return h.hexdigest()


def _make_distribution(kind: str, n: int, seq_length: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    if kind == "uniform_with_empty_and_over":
        lens = rng.integers(0, int(1.8 * seq_length) + 1, size=n)
    elif kind == "fineweb_like":
        raw = rng.lognormal(mean=5.8, sigma=0.95, size=n).astype(np.int64)
        lens = np.clip(raw, 0, 3 * seq_length)
    elif kind == "fifo_adversarial":
        half = n // 2
        lens = np.concatenate(
            [
                rng.integers(max(1, seq_length // 3), seq_length - 1, size=half),
                rng.integers(1, max(2, seq_length // 4), size=n - half),
            ]
        )
    elif kind == "all_exact_c":
        lens = np.full(n, seq_length, dtype=np.int64)
    elif kind == "all_over_c":
        lens = rng.integers(seq_length + 1, 3 * seq_length + 5, size=n)
    else:
        raise ValueError(f"Unknown test distribution {kind!r}")

    out: list[list[int]] = []
    for i, ln in enumerate(lens.tolist()):
        if ln == 0:
            out.append([])
        else:
            out.append(((np.arange(ln, dtype=np.int64) + i * 13) % 50000).tolist())
    return out


def _trl_batches(table: pa.Table, seq_length: int, strategy: str, batch_size: int) -> pa.Table:
    overflow = "split" if strategy == "bfd_split" else "truncate"
    chunks = [
        trl_pack_bfd(table.slice(start, batch_size), seq_length, on_seq_length_overflow=overflow)
        for start in range(0, table.num_rows, batch_size)
    ]
    return pa.concat_tables(chunks)


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize(
    ("kind", "n", "seq_length"),
    [
        ("uniform_with_empty_and_over", 35, 256),  # triggers small-N guard (4*N < C)
        ("fineweb_like", 600, 128),  # triggers dense path (4*N >= C)
        ("fifo_adversarial", 400, 96),  # stress FIFO bucket ordering
        ("all_exact_c", 50, 64),
        ("all_over_c", 120, 48),
    ],
)
def test_native_pack_bfd_is_bit_identical_to_trl(kind: str, n: int, seq_length: int, overflow: str) -> None:
    seqs = _make_distribution(kind, n, seq_length, seed=42)
    labels = [[-(i + 1) if j % 2 else v for j, v in enumerate(row)] for i, row in enumerate(seqs)]
    table = pa.table(
        {
            "input_ids": pa.array(seqs, type=pa.list_(pa.int64())),
            "labels": pa.array(labels, type=pa.list_(pa.int64())),
        }
    )

    ref = trl_pack_bfd(table, seq_length, on_seq_length_overflow=overflow)
    for threads in (1, 4):
        got = pack_bfd(table, seq_length, on_seq_length_overflow=overflow, num_threads=threads)
        assert _table_digest(got) == _table_digest(ref), f"Mismatch for {kind} ({overflow}, threads={threads})"


@pytest.mark.parametrize("overflow", ["truncate", "split"])
def test_native_pack_supports_int32_and_large_list_offsets(overflow: str) -> None:
    seqs = _make_distribution("fineweb_like", 200, 64, seed=7)
    for arr_type in (pa.list_(pa.int32()), pa.large_list(pa.int64())):
        table = pa.table({"input_ids": pa.array(seqs, type=arr_type)})
        ref = trl_pack_bfd(table, 64, on_seq_length_overflow=overflow)
        got = pack_bfd(table, 64, on_seq_length_overflow=overflow, num_threads=2)
        assert _table_digest(got) == _table_digest(ref), f"Type {arr_type} ({overflow}) diverged"


def test_native_pack_handles_nulls_slices_and_multi_chunks() -> None:
    # Null top-level rows, multi-chunk table, and sliced ListArray with child offset.
    child = pa.array([999, 10, 20, 30, 40, 50, 60, 70], type=pa.int32()).slice(1, 7)
    sliced = pa.ListArray.from_arrays([0, 2, 4, 7], child).slice(1, 2)  # [[30, 40], [50, 60, 70]]
    assert sliced.offsets[0].as_py() > 0 and sliced.values.offset > 0
    for overflow in ("truncate", "split"):
        # Note: TRL split has a slice-offset bug when off[0] > 0; check native against logical row slices.
        got = pack_bfd(pa.table({"input_ids": sliced}), 2, on_seq_length_overflow=overflow)
        unsliced = pa.table({"input_ids": pa.array(sliced.to_pylist(), type=pa.list_(pa.int32()))})
        ref = trl_pack_bfd(unsliced, 2, on_seq_length_overflow=overflow)
        assert _table_digest(got) == _table_digest(ref)

    t_null = pa.table({"input_ids": pa.array([[1, 2], None, [3], [], [4, 5]], type=pa.list_(pa.int64()))})
    chunked = pa.concat_tables([t_null, t_null])
    for overflow in ("truncate", "split"):
        ref = trl_pack_bfd(chunked, 4, on_seq_length_overflow=overflow)
        got = pack_bfd(chunked, 4, on_seq_length_overflow=overflow, num_threads=2)
        assert _table_digest(got) == _table_digest(ref)


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
def test_pack_batches_matches_trl_batches_and_handles_trailing_empty_batch(strategy: str) -> None:
    seqs = _make_distribution("fineweb_like", 230, 64, seed=11)
    table = pa.table({"input_ids": pa.array(seqs, type=pa.list_(pa.int64()))})
    ref = _trl_batches(table, 64, strategy, batch_size=37)
    got = pack_bfd_batches(table, 64, strategy=strategy, batch_size=37, num_threads=4)
    assert _table_digest(got) == _table_digest(ref)

    # Trailing batch has only empty/null rows after non-empty batches -> final offset must equal total tokens.
    trailing_empty = pa.table({"input_ids": pa.array([[1, 2, 3], [4, 5], [], None, []], type=pa.list_(pa.int64()))})
    got_trailing = pack_bfd_batches(trailing_empty, 4, strategy=strategy, batch_size=2, num_threads=2)
    assert got_trailing.to_pydict() == {"input_ids": [[1, 2, 3], [4, 5]], "seq_lengths": [[3], [2]]}

    # All-empty or zero-row tables return valid empty packed schemas cleanly.
    all_empty = pa.table({"input_ids": pa.array([[], None], type=pa.list_(pa.int64()))})
    out_empty = pack_bfd_batches(all_empty, 4, strategy=strategy, batch_size=1)
    assert out_empty.num_rows == 0 and out_empty.column_names == ["input_ids", "seq_lengths"]


def test_python_fallback_when_compiler_missing_or_types_unsupported(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    assert _compile_and_load(cxx="nonexistent-halo-g++-binary") is None

    table = pa.table({"input_ids": pa.array([[1, 2, 3], [4, 5]], type=pa.list_(pa.int64()))})
    expected = trl_pack_bfd(table, 4, on_seq_length_overflow="truncate")

    monkeypatch.setattr(bfd_packer, "_native_lib", lambda: None)
    assert not is_native_packer_available()
    assert _table_digest(pack_bfd(table, 4, on_seq_length_overflow="truncate")) == _table_digest(expected)
    assert _table_digest(pack_bfd_batches(table, 4, strategy="bfd", batch_size=10)) == _table_digest(expected)

    # Bool child lists and child nulls trigger the per-type Python fallback even when C++ lib is available.
    monkeypatch.undo()
    bool_table = pa.table({"input_ids": pa.array([[True, False], [True]], type=pa.list_(pa.bool_()))})
    assert pack_bfd(bool_table, 4).to_pydict() == trl_pack_bfd(bool_table, 4).to_pydict()

    child_null_table = pa.table({"input_ids": pa.array([[1, None], [2]], type=pa.list_(pa.int64()))})
    assert pack_bfd(child_null_table, 4).to_pydict() == trl_pack_bfd(child_null_table, 4).to_pydict()


def test_compile_cache_uses_tmpdir_only(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)
    lib = _compile_and_load()
    if lib is not None:
        cached = list(tmp_path.glob("halo_is_bfd_*/libis_bfd_fifo.so"))
        assert len(cached) == 1 and cached[0].is_file()


def test_partial_batch_starts_and_filtered_dataset_identity_optimization(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1})
    assert bfd_packer._resolve_num_threads(64) <= 2

    seqs = _make_distribution("fineweb_like", _PACK_BATCH_ROWS + 250, 64, seed=99)
    ds = Dataset.from_dict({"input_ids": seqs, "attention_mask": [[1] * len(r) for r in seqs]})
    # Simulate coordinated_filter leaving _indices intact on kept rows, including partial row drops.
    kept = ds.filter(lambda row: len(row["input_ids"]) > 5)
    assert kept._indices is not None
    packed = coordinated_pack(kept, 64, strategy="bfd", num_proc=2)
    ref = pa.concat_tables(
        [
            trl_pack_bfd(kept.with_format("arrow")[s : s + _PACK_BATCH_ROWS].drop(["attention_mask"]), 64)
            for s in range(0, len(kept), _PACK_BATCH_ROWS)
        ]
    )
    assert packed.with_format("arrow")[:].to_pydict() == ref.to_pydict()

    # Partial starts passed directly to _pack_batches use per-batch fallback cleanly.
    subset_starts = pa.table({"batch_start": [0]})
    partial_out = _pack_batches(subset_starts, ds.remove_columns("attention_mask").with_format("arrow"), 64, "bfd")
    expected_first = trl_pack_bfd(ds.remove_columns("attention_mask").with_format("arrow")[:_PACK_BATCH_ROWS], 64)
    assert _table_digest(partial_out) == _table_digest(expected_first)


def test_validation_errors_match_contract() -> None:
    with pytest.raises(ValueError, match="at least one column"):
        pack_bfd(pa.table({}), 4)
    with pytest.raises(TypeError, match="lists of lists"):
        pack_bfd(pa.table({"input_ids": [1, 2, 3]}), 4)
    with pytest.raises(ValueError, match="same length"):
        pack_bfd(pa.table({"a": [[1, 2]], "b": [[1, 2, 3]]}), 4)
    with pytest.raises(ValueError, match="on_seq_length_overflow"):
        pack_bfd(pa.table({"a": [[1]]}), 4, on_seq_length_overflow="drop")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strategy"):
        pack_bfd_batches(pa.table({"a": [[1]]}), 4, strategy="wrapped")  # type: ignore[arg-type]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
