# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory as the session KV cache's second tier.

Idle snapshots are copied to host memory in the background. Eviction then frees a
snapshot's GPU blocks but keeps the snapshot, whose session resumes after copying it
back. Copies move whole block pages by block id through the
`SimpleCPUOffloadWorker`, so recurrent states come back byte for byte at the
snapshot's commit points, and every tensor-parallel or context-parallel rank copies
its own shards of the same block ids.

Snapshots share attention blocks on the GPU (a session's prompt-end and final
states, checkpoints, common prefixes); their copies share the host blocks
copied from them, while those GPU blocks are held.
"""

from collections import Counter, OrderedDict
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.session.protocol import SnapshotId

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.session_kv_cache_manager import SessionKVCacheManager

logger = init_logger(__name__)

# Load events report through `finished_recving` under these ids.
_LOAD_ID_PREFIX = "session-host-load-"

Blocks = tuple[list["KVCacheBlock"], ...]


class _Copy:
    """A snapshot's blocks in host memory, valid while the snapshot's GPU blocks are
    the ones copied (or the snapshot lives on host only)."""

    __slots__ = ("end", "commit_points", "host", "gpu_ids")

    def __init__(
        self,
        end: int,
        commit_points: tuple[int, ...] | None,
        host: tuple[list[int | None], ...],
        gpu_ids: tuple[tuple[int, ...], ...],
    ) -> None:
        self.end = end
        self.commit_points = commit_points
        # Per KV cache group, a host block per snapshot block (None: null block).
        self.host = host
        self.gpu_ids = gpu_ids

    def host_blocks(self) -> list[int]:
        return [b for group in self.host for b in group if b is not None]


def _gpu_ids(blocks: Blocks) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(b.block_id for b in group) for group in blocks)


class SessionHostTier:
    def __init__(self, num_blocks: int) -> None:
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks - 1, -1, -1))
        # References to each host block: copies, and `_of_gpu`.
        self._refs: Counter[int] = Counter()
        # GPU blocks snapshots hold, the host block copied from each, and how many
        # of its leading positions that copy has (None: a whole state).
        self._of_gpu: dict[int, tuple[int, int | None]] = {}
        # Completed copies, least recently used first.
        self.copies: OrderedDict[SnapshotId, _Copy] = OrderedDict()
        # Snapshots whose GPU blocks are freed: they live in `copies` only.
        self.offloaded: set[SnapshotId] = set()
        # Snapshots changed since their last copy.
        self._dirty: dict[SnapshotId, None] = {}
        self._store_event = 0
        self._load_event = 0
        # Copies in flight, and for each copied GPU block (id, host, fill).
        self._stores: dict[
            int, list[tuple[SnapshotId, _Copy, list[tuple[int, int, int | None]]]]
        ] = {}
        self._store_reports: dict[int, int] = {}
        self._loads: dict[int, list[SnapshotId]] = {}
        # Snapshots being copied back, and the GPU blocks they get.
        self.reloading: dict[SnapshotId, Blocks] = {}
        # Transfers for the next step: (gpu block ids, host block ids).
        self._new_stores: tuple[list[int], list[int]] = ([], [])
        self._new_loads: tuple[list[int], list[int], list[SnapshotId]] = ([], [], [])
        self.store: SessionKVCacheManager | None = None
        # Per group: the block size where snapshot blocks hold positions (shared
        # between snapshots up to their ends), None for states.
        self._sizes: list[int | None] = []
        self.stats = {
            "stored_nodes": 0,
            "copied_blocks": 0,
            "offloaded": 0,
            "reloads": 0,
            "dropped": 0,
        }

    def bind(self, store: "SessionKVCacheManager") -> None:
        self.store = store
        self._sizes = [
            m.block_size if store._positional(m) and not store._stateful(m) else None
            for m in store.coordinator.single_type_managers
        ]

    def _fill(self, group: int, index: int, end: int) -> int | None:
        """Positions block `index` of a snapshot ending at `end` holds in `group`
        (None for a state)."""
        size = self._sizes[group]
        return None if size is None else min(size, end - index * size)

    def _unref(self, host_blocks: list[int]) -> None:
        for h in host_blocks:
            self._refs[h] -= 1
            if not self._refs[h]:
                del self._refs[h]
                self._free.append(h)

    # ------------------------------------------------------------ store side
    def mark_dirty(self, snapshot_id: SnapshotId) -> None:
        self._dirty[snapshot_id] = None

    def touch(self, snapshot_id: SnapshotId) -> None:
        if snapshot_id in self.copies:
            self.copies.move_to_end(snapshot_id)

    def has_copy(self, snapshot_id: SnapshotId, blocks: Blocks) -> bool:
        copy = self.copies.get(snapshot_id)
        return copy is not None and copy.gpu_ids == _gpu_ids(blocks)

    def forget_gpu_block(self, block_id: int) -> None:
        """No snapshot holds GPU block `block_id` any more."""
        entry = self._of_gpu.pop(block_id, None)
        if entry is not None:
            self._unref([entry[0]])

    def offload(self, snapshot_id: SnapshotId) -> None:
        self.offloaded.add(snapshot_id)
        self._dirty.pop(snapshot_id, None)
        self.stats["offloaded"] += 1

    def drop(self, snapshot_id: SnapshotId) -> None:
        """Forget a snapshot's copy (its snapshot is gone)."""
        self._dirty.pop(snapshot_id, None)
        self.offloaded.discard(snapshot_id)
        copy = self.copies.pop(snapshot_id, None)
        if copy is not None:
            self._unref(copy.host_blocks())

    def start_reload(self, snapshot_id: SnapshotId, blocks: Blocks) -> None:
        copy = self.copies[snapshot_id]
        gpu, host, snapshots = self._new_loads
        for host_group, gpu_group in zip(copy.host, blocks):
            for h, b in zip(host_group, gpu_group):
                if h is not None:
                    gpu.append(b.block_id)
                    host.append(h)
        snapshots.append(snapshot_id)
        self.reloading[snapshot_id] = blocks
        self.stats["reloads"] += 1

    def reset(self) -> None:
        """Forget every copy (no snapshot is being copied back, none holds GPU
        blocks)."""
        assert not self.reloading
        self.copies.clear()
        self.offloaded.clear()
        self._dirty.clear()
        self._of_gpu.clear()
        self._new_stores = ([], [])
        # Host blocks of stores in flight come back as they complete.
        self._refs = Counter(
            h
            for recs in self._stores.values()
            for _, c, _ in recs
            for h in c.host_blocks()
        )
        self._free = [
            b for b in range(self.num_blocks - 1, -1, -1) if b not in self._refs
        ]

    # ------------------------------------------------------- connector side
    def _reserve(self, num_blocks: int) -> bool:
        """Free host blocks by dropping least recently used copies."""
        assert self.store is not None
        victims = iter(list(self.copies))
        while len(self._free) < num_blocks:
            victim = next(victims, None)
            if victim is None:
                return False
            if victim in self.reloading:
                continue
            if victim in self.offloaded:
                # Its only copy: the session loses this state.
                self.store._drop_offloaded(victim, evicted=True)
            else:
                self.drop(victim)
            self.stats["dropped"] += 1
        return True

    def _prepare_stores(self) -> None:
        store = self.store
        assert store is not None
        writing = {snapshot.snapshot_id for snapshot in store._own.values()}
        gpu, host = self._new_stores
        for snapshot_id in list(self._dirty):
            snapshot = store.snapshots.get(snapshot_id)
            if snapshot is None or snapshot.commit_points == ():
                # Gone, or a hybrid snapshot never sealed (not resumable).
                if snapshot is None or snapshot_id not in writing:
                    del self._dirty[snapshot_id]
                continue
            if snapshot_id in writing:
                continue
            del self._dirty[snapshot_id]
            if self.has_copy(snapshot_id, snapshot.blocks):
                continue
            shared = []
            num_new = 0
            for g, group in enumerate(snapshot.blocks):
                for i, b in enumerate(group):
                    entry = self._of_gpu.get(b.block_id)
                    fill = self._fill(g, i, snapshot.end)
                    reuse = (
                        not b.is_null
                        and fill is not None
                        and entry is not None
                        and entry[1] is not None
                        and entry[1] >= fill
                    )
                    shared.append(entry[0] if reuse else None)
                    num_new += not b.is_null and not reuse
            if not self._reserve(num_new):
                continue
            table = []
            copied = []
            it = iter(shared)
            for g, group in enumerate(snapshot.blocks):
                ids: list[int | None] = []
                for i, b in enumerate(group):
                    h = next(it)
                    if b.is_null:
                        ids.append(None)
                        continue
                    if h is None:
                        h = self._free.pop()
                        gpu.append(b.block_id)
                        host.append(h)
                        copied.append((b.block_id, h, self._fill(g, i, snapshot.end)))
                    self._refs[h] += 1
                    ids.append(h)
                table.append(ids)
            copy = _Copy(
                snapshot.end,
                snapshot.commit_points,
                tuple(table),
                _gpu_ids(snapshot.blocks),
            )
            self._stores.setdefault(self._store_event, []).append(
                (snapshot_id, copy, copied)
            )
            self.stats["copied_blocks"] += len(copied)

    def build_transfers(
        self,
    ) -> tuple[int, list[int], list[int], int, list[int], list[int]]:
        """This step's stores and loads: (store event, GPU ids, host ids, load
        event, host ids, GPU ids); events are -1 when empty."""
        self._prepare_stores()
        (store_gpu, store_host), self._new_stores = self._new_stores, ([], [])
        (load_gpu, load_host, snapshots), self._new_loads = (
            self._new_loads,
            ([], [], []),
        )
        store_event = load_event = -1
        if store_gpu:
            store_event = self._store_event
            self._store_event += 1
        else:
            # Copies made entirely of shared host blocks complete at once.
            self._complete(self._stores.pop(self._store_event, []))
        if load_gpu:
            load_event = self._load_event
            self._load_event += 1
            self._loads[load_event] = snapshots
        else:
            # Snapshots without host blocks (nothing to copy) are back at once.
            for snapshot_id in snapshots:
                self._finish_reload(snapshot_id)
        return store_event, store_gpu, store_host, load_event, load_host, load_gpu

    def load_event_to_ids(self) -> dict[int, list[str]]:
        return {e: [f"{_LOAD_ID_PREFIX}{e}"] for e in self._loads}

    def on_store_reports(self, reports: dict[int, int], world_size: int) -> None:
        for event, count in reports.items():
            total = self._store_reports.get(event, 0) + count
            if total < world_size:
                self._store_reports[event] = total
                continue
            self._store_reports.pop(event, None)
            self._complete(self._stores.pop(event, []))

    def _complete(
        self, records: list[tuple[SnapshotId, _Copy, list[tuple[int, int, int | None]]]]
    ) -> None:
        store = self.store
        assert store is not None
        for snapshot_id, copy, copied in records:
            snapshot = store.snapshots.get(snapshot_id)
            if snapshot is None or copy.gpu_ids != _gpu_ids(snapshot.blocks):
                self._unref(copy.host_blocks())
                continue
            old = self.copies.pop(snapshot_id, None)
            if old is not None:
                self._unref(old.host_blocks())
            self.copies[snapshot_id] = copy
            self.stats["stored_nodes"] += 1
            for block_id, h, fill in copied:
                self._share(block_id, h, fill)

    def _share(self, block_id: int, h: int, fill: int | None) -> None:
        """Let later copies of snapshots holding GPU block `block_id` use host
        block `h` for its first `fill` positions."""
        assert self.store is not None
        if fill is None or block_id not in self.store._held:
            return
        entry = self._of_gpu.get(block_id)
        if entry is not None:
            if entry[1] is not None and entry[1] >= fill:
                return
            self._unref([entry[0]])
        self._refs[h] += 1
        self._of_gpu[block_id] = (h, fill)

    def take_finished_loads(self, finished: set[str] | None) -> None:
        if not finished:
            return
        done = {r for r in finished if r.startswith(_LOAD_ID_PREFIX)}
        finished.difference_update(done)
        for r in done:
            for snapshot_id in self._loads.pop(int(r[len(_LOAD_ID_PREFIX) :]), []):
                self._finish_reload(snapshot_id)

    def _finish_reload(self, snapshot_id: SnapshotId) -> None:
        blocks = self.reloading.pop(snapshot_id)
        store = self.store
        assert store is not None
        copy = self.copies.get(snapshot_id)
        if snapshot_id not in self.offloaded or copy is None:
            # Dropped meanwhile.
            store.block_pool.free_blocks(b for g in blocks for b in g if not b.is_null)
            return
        self.offloaded.discard(snapshot_id)
        copy.gpu_ids = _gpu_ids(blocks)
        self.copies.move_to_end(snapshot_id)
        store._reloaded(snapshot_id, copy.end, copy.commit_points, blocks)
        for g, (host_group, group) in enumerate(zip(copy.host, blocks)):
            for i, (h, b) in enumerate(zip(host_group, group)):
                if h is not None:
                    self._share(b.block_id, h, self._fill(g, i, copy.end))

    def has_pending(self) -> bool:
        return bool(self._stores or self._loads)
