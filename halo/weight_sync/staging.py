"""A weight-sync chunk staged once into the buffers a broadcast reads, for every communicator that sends it. Memory
held for staging is bounded by the THM-G3 variable-size ``k``-slot circular arena (or zero bytes for single-tensor
zero-copy views), however many servers receive it."""

import threading
import weakref
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass

import torch

from halo.env import fast_weight_sync_enabled, weight_sync_ring_slots
from halo.weight_sync.chunking import WEIGHT_SYNC_CHUNK_BYTES
from halo.weight_sync.g3_schedule import vllm_pack_groups
from halo.weight_sync.transport.packed_broadcast import (
    PACKED_BUFFER_BYTES,
    allocate_send_buffer,
    hold_for_stream,
    pack_tensors,
)

# 256-byte sub-slice alignment inside the circular byte arena for coalesced GPU loads/stores.
_ARENA_ALIGN_BYTES = 256


def _align_up(nbytes: int, align: int = _ARENA_ALIGN_BYTES) -> int:
    return (nbytes + align - 1) // align * align


def _on(stream: torch.cuda.Stream | None) -> AbstractContextManager:
    return torch.cuda.stream(stream) if stream is not None else nullcontext()


def _record_ready(stream: torch.cuda.Stream | None) -> torch.cuda.Event | None:
    if stream is None:
        return None
    ready = torch.cuda.Event()
    ready.record(stream)
    return ready


class StagedChunk:
    """The tensors one chunk puts on the wire, in order, read-only to every sender. A sender queues its reads after
    :attr:`ready`, holds :attr:`wire` for its stream and reports the event its last read retires on."""

    def __init__(self, sources: Sequence[torch.Tensor], wire: list[torch.Tensor], ready: torch.cuda.Event | None):
        self.wire = wire
        self.ready = ready
        # Weak, so a staged chunk neither pins its snapshots nor matches a later sync's tensor at a reused address.
        self._sources = [weakref.ref(tensor) for tensor in sources]
        self._readers: list[torch.cuda.Event] = []
        self._lock = threading.Lock()

    @property
    def readers(self) -> list[torch.cuda.Event]:
        """The events recorded after each sender's reads of :attr:`wire`."""
        with self._lock:
            return list(self._readers)

    def add_reader(self, event: torch.cuda.Event) -> None:
        with self._lock:
            self._readers.append(event)

    def stages(self, tensors: Sequence[torch.Tensor]) -> bool:
        """Whether these are the very tensors this was staged from."""
        return len(tensors) == len(self._sources) and all(
            ref() is tensor for ref, tensor in zip(self._sources, tensors, strict=True)
        )


@dataclass(frozen=True)
class _RingAlloc:
    """One live byte range ``[start, end)`` inside the circular staging arena, protected by ``chunk.readers``."""

    start: int
    end: int
    chunk: StagedChunk


class ChunkStager(ABC):
    """Stages each chunk once and hands the same :class:`StagedChunk` to every caller of it, so concurrent senders
    share one buffer. A new chunk replaces the last, and :meth:`release` ends a sync."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._staged: StagedChunk | None = None

    @property
    @abstractmethod
    def staged_bytes(self) -> int:
        """Device bytes this stager holds for staging."""

    @abstractmethod
    def _stage(
        self,
        tensors: Sequence[torch.Tensor],
        readers: list[torch.cuda.Event],
        source_ready: torch.cuda.Event | None = None,
    ) -> StagedChunk:
        """Stage ``tensors`` on the current stream (or after ``source_ready`` when staged from a worker thread).
        ``readers`` are the events of the senders of the chunk this one replaces, which a reused buffer must wait on."""

    @abstractmethod
    def _drop_buffers(self) -> None:
        """Free what is held across chunks."""

    def stage(
        self,
        chunk: Sequence[tuple[str, torch.Tensor]],
        *,
        source_ready: torch.cuda.Event | None = None,
    ) -> StagedChunk:
        """The staging of ``chunk``, made by whichever caller comes first. A snapshot must be complete."""
        tensors = [tensor for _, tensor in chunk]
        with self._lock:
            if self._staged is not None and self._staged.stages(tensors):
                return self._staged
            readers = [] if self._staged is None else self._staged.readers
            self._staged = None
            self._staged = self._stage(tensors, readers, source_ready)
            return self._staged

    def release(self) -> None:
        """Drop the last chunk and every buffer; the senders must have queued their reads (the allocator keeps a block
        another stream still reads)."""
        with self._lock:
            self._staged = None
            self._drop_buffers()


class PackedChunkStager(ChunkStager):
    """A chunk packed into byte buffers of the packed wire format, reusing a THM-G3 variable-size ``k``-slot circular
    CUDA arena when ``HALO_FAST_WEIGHT_SYNC`` is enabled.

    Supports both single-buffer and multi-buffer (``groups > 1``) chunks without falling back to fresh allocations:
    - Any single-tensor contiguous pack group rides zero-copy (0 arena bytes, 0 copy).
    - Multi-tensor groups pack via one fused ``torch.cat(..., out=wire_buf)`` into aligned slices of a single circular
      arena, waiting only on overlapping prior allocations' reader events.
    """

    def __init__(self) -> None:
        super().__init__()
        self._arena: torch.Tensor | None = None
        self._ring_allocs: deque[_RingAlloc] = deque()
        self._ring_head = 0
        self._stream: torch.cuda.Stream | None = None

    @property
    def staged_bytes(self) -> int:
        if self._arena is not None:
            return self._arena.nbytes
        return 0 if self._staged is None else sum(buffer.nbytes for buffer in self._staged.wire)

    def _stage_fallback(self, tensors: Sequence[torch.Tensor]) -> StagedChunk:
        stream = torch.cuda.current_stream(tensors[0].device) if tensors[0].is_cuda else None
        if stream is not None:
            for tensor in tensors:
                hold_for_stream(tensor, stream)
        return StagedChunk(tensors, pack_tensors(tensors), _record_ready(stream))

    def _ensure_arena(
        self,
        needed_bytes: int,
        device: torch.device,
        pool_stream: torch.cuda.Stream,
    ) -> torch.Tensor:
        """Ensure the circular arena can hold ``needed_bytes`` contiguously with THM-G3 ``k``-slot room."""
        k_slots = weight_sync_ring_slots()
        # Keep k >= 3 live variable-size slots for <= 1 GiB chunks (THM-G3 Claim 5), and 2 slots for larger
        # multi-buffer chunks to bound trainer VRAM headroom safely.
        target_slots = k_slots if needed_bytes <= PACKED_BUFFER_BYTES else 2
        desired = max(needed_bytes * target_slots, min(WEIGHT_SYNC_CHUNK_BYTES, PACKED_BUFFER_BYTES))
        # Cap excess pre-allocation so a 3 GiB chunk never reserves more than 2x its own size.
        desired = min(desired, max(needed_bytes * 2, PACKED_BUFFER_BYTES * k_slots))
        if self._arena is None or self._arena.numel() < needed_bytes:
            self._arena = allocate_send_buffer(
                max(needed_bytes, desired),
                device,
                pool_stream=pool_stream,
                send_stream=self._stream,
            )
            self._ring_allocs.clear()
            self._ring_head = 0
        return self._arena

    def _reserve_span(self, needed_bytes: int, arena: torch.Tensor) -> tuple[int, int]:
        """Reserve a contiguous ``[start, end)`` span in ``arena`` and wait only on overlapping prior readers."""
        cap = arena.numel()
        start = self._ring_head if self._ring_head + needed_bytes <= cap else 0
        end = start + needed_bytes
        self._ring_head = end if end < cap else 0
        remaining: deque[_RingAlloc] = deque()
        for alloc in self._ring_allocs:
            if alloc.start < end and start < alloc.end:
                for reader in alloc.chunk.readers:
                    self._stream.wait_event(reader)
            else:
                remaining.append(alloc)
        self._ring_allocs = remaining
        return start, end

    def _stage(
        self,
        tensors: Sequence[torch.Tensor],
        readers: list[torch.cuda.Event],
        source_ready: torch.cuda.Event | None = None,
    ) -> StagedChunk:
        if not tensors:
            return StagedChunk(tensors, [], None)
        if not (fast_weight_sync_enabled() and all(tensor.is_cuda for tensor in tensors)):
            return self._stage_fallback(tensors)
        device = tensors[0].device
        if any(tensor.device != device for tensor in tensors):
            return self._stage_fallback(tensors)

        groups = vllm_pack_groups(tensors, PACKED_BUFFER_BYTES)
        # Classify each pack group: lone contiguous tensors ride zero-copy; others pack into the circular arena.
        group_plan: list[tuple[bool, list[torch.Tensor], int, int]] = []
        chunk_arena_bytes = 0
        for group in groups:
            if len(group) == 1 and group[0].is_contiguous():
                group_plan.append((True, group, 0, group[0].nbytes))
            else:
                nbytes = sum(t.nbytes for t in group)
                offset = chunk_arena_bytes
                chunk_arena_bytes += _align_up(nbytes)
                group_plan.append((False, group, offset, nbytes))

        caller = torch.cuda.current_stream(device)
        if chunk_arena_bytes == 0:
            wire_bufs = [group[0].view(-1).view(torch.uint8) for _, group, _, _ in group_plan]
            ready = source_ready if source_ready is not None else _record_ready(caller)
            return StagedChunk(tensors, wire_bufs, ready)

        # Materialize any strided tensor on the pool/caller stream so ``self._stream`` never strands its own pool.
        pool_stream = torch.cuda.default_stream(device) if source_ready is not None else caller
        group_flats: list[list[torch.Tensor]] = []
        for is_zero_copy, group, _, _ in group_plan:
            if is_zero_copy:
                group_flats.append([])
            else:
                flats = [
                    (tensor if tensor.is_contiguous() else tensor.contiguous()).view(-1).view(torch.uint8)
                    for tensor in group
                ]
                group_flats.append(flats)

        if self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
        if source_ready is not None:
            self._stream.wait_event(source_ready)
        else:
            self._stream.wait_stream(caller)

        arena = self._ensure_arena(chunk_arena_bytes, device, pool_stream)
        span_start, span_end = self._reserve_span(chunk_arena_bytes, arena)

        wire_bufs: list[torch.Tensor] = []
        with _on(self._stream):
            for (is_zero_copy, group, offset, nbytes), flats in zip(group_plan, group_flats, strict=True):
                if is_zero_copy:
                    wire_bufs.append(group[0].view(-1).view(torch.uint8))
                    continue
                wire_buf = arena[span_start + offset : span_start + offset + nbytes]
                if len(flats) == 1:
                    wire_buf.copy_(flats[0], non_blocking=True)
                else:
                    # Single fused CatArrayBatchedCopy CUDA kernel instead of N sequential copy_ launches.
                    torch.cat(flats, dim=0, out=wire_buf)
                for tensor, flat in zip(group, flats, strict=True):
                    hold_for_stream(tensor, self._stream)
                    if flat.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr():
                        hold_for_stream(flat, self._stream)
                wire_bufs.append(wire_buf)

        staged = StagedChunk(tensors, wire_bufs, _record_ready(self._stream))
        self._ring_allocs.append(_RingAlloc(span_start, span_end, staged))
        return staged

    def _drop_buffers(self) -> None:
        self._arena = None
        self._ring_allocs.clear()
        self._ring_head = 0


class ArenaChunkStager(ChunkStager):
    """A chunk copied into one arena that every chunk of a sync reuses, as a block freed mid-chunk carries a pending
    NCCL event the next upload would wait on inside the allocator. The copies run on a stream of their own that waits
    for the previous chunk's senders."""

    def __init__(self) -> None:
        super().__init__()
        self._arena: torch.Tensor | None = None
        self._stream: torch.cuda.Stream | None = None

    @property
    def staged_bytes(self) -> int:
        return 0 if self._arena is None else self._arena.nbytes

    def _stage(
        self,
        tensors: Sequence[torch.Tensor],
        readers: list[torch.cuda.Event],
        source_ready: torch.cuda.Event | None = None,
    ) -> StagedChunk:
        device = tensors[0].device
        offsets: list[int] = []
        total = 0
        for tensor in tensors:
            offsets.append(total)
            # 256-byte aligned, a multiple of every dtype's size, so a uint8 slice views as the tensor.
            total += (tensor.nbytes + 255) // 256 * 256
        caller = None
        if device.type == "cuda":
            caller = torch.cuda.current_stream(device)
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=device)
            # The arena's block may last have been used on the caller's stream (``allocate_send_buffer``), and a
            # reused arena is still being read by the previous chunk's senders.
            if source_ready is not None:
                self._stream.wait_event(source_ready)
            else:
                self._stream.wait_stream(caller)
            for reader in readers:
                self._stream.wait_event(reader)
        if self._arena is None or self._arena.numel() < total:
            size = max(total, WEIGHT_SYNC_CHUNK_BYTES)
            if caller is None:
                self._arena = torch.empty(size, dtype=torch.uint8, device=device)
            else:
                self._arena = allocate_send_buffer(size, device, pool_stream=caller, send_stream=self._stream)
        views = []
        with _on(self._stream if caller is not None else None):
            for tensor, offset in zip(tensors, offsets, strict=True):
                view = self._arena[offset : offset + tensor.nbytes].view(tensor.dtype).view(tensor.shape)
                view.copy_(tensor, non_blocking=True)
                if caller is not None:
                    hold_for_stream(tensor, self._stream)
                views.append(view)
        return StagedChunk(tensors, views, _record_ready(self._stream if caller is not None else None))

    def _drop_buffers(self) -> None:
        self._arena = None
