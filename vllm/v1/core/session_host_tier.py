# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory as the session KV cache's second tier.

Idle nodes are copied to host memory in the background. Eviction then frees a
node's GPU blocks but keeps the node, whose session resumes after copying it
back. Copies move whole block pages by block id through the
`SimpleCPUOffloadWorker`, so recurrent states come back byte for byte at the
node's commit points, and every tensor-parallel or context-parallel rank copies
its own shards of the same block ids.

Nodes share attention blocks on the GPU (a session's prompt-end and final
states, checkpoints, common prefixes); their copies share the host blocks
copied from them, while those GPU blocks are held.

With `capacity_blocks` set, copies live in an external snapshot store
(Mooncake) instead: each copy is written once under its own snapshot id
(`{origin}-{local}.{n}`, never reused), host blocks only stage stores in
flight, and `capacity_blocks` bounds the blocks the copies hold there. The
workers report a copy they could not write or read back (store down, a block
evicted or corrupt, another layout) as failed: a failed store leaves no copy,
a failed reload drops its node, and requests waiting for it recompute.
"""

from collections import Counter, OrderedDict
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.session.protocol import NodeId

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.session_kv_cache_manager import SessionKVCacheManager

logger = init_logger(__name__)

# Load events report through `finished_recving` under these ids.
_LOAD_ID_PREFIX = "session-host-load-"

Blocks = tuple[list["KVCacheBlock"], ...]


class _Copy:
    """A node's blocks in host memory, valid while the node's GPU blocks are
    the ones copied (or the node lives on host only)."""

    __slots__ = ("end", "commit_points", "host", "gpu_ids", "key")

    def __init__(
        self,
        end: int,
        commit_points: tuple[int, ...] | None,
        host: tuple[list[int | None], ...],
        gpu_ids: tuple[tuple[int, ...], ...],
    ) -> None:
        self.end = end
        self.commit_points = commit_points
        # Per KV cache group, a host block per node block (None: null block).
        self.host = host
        self.gpu_ids = gpu_ids
        # Snapshot id in the external store (None: copy in host memory).
        self.key: str | None = None

    def host_blocks(self) -> list[int]:
        return [b for group in self.host for b in group if b is not None]


def _gpu_ids(blocks: Blocks) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(b.block_id for b in group) for group in blocks)


class SessionHostTier:
    def __init__(self, num_blocks: int, capacity_blocks: int | None = None) -> None:
        self.num_blocks = num_blocks
        # External snapshot store: its block budget, the blocks copies (and
        # stores in flight) hold there, and the ids of the next copies.
        self.keyed = capacity_blocks is not None
        self.capacity_blocks = capacity_blocks or 0
        self.keyed_used = 0
        self._copy_seq = 0
        # Copies the workers failed to store or load.
        self._failed: set[str] = set()
        # This step's snapshot stores (id, end, [(group, index, GPU block,
        # host block)]), loads (id, [(group, index, GPU block)]) and removes.
        self._new_snapshot_ops: tuple[list, list, list[str]] = ([], [], [])
        self._free = list(range(num_blocks - 1, -1, -1))
        # References to each host block: copies, and `_of_gpu`.
        self._refs: Counter[int] = Counter()
        # GPU blocks nodes hold, the host block copied from each, and how many
        # of its leading positions that copy has (None: a whole state).
        self._of_gpu: dict[int, tuple[int, int | None]] = {}
        # Completed copies, least recently used first.
        self.copies: OrderedDict[NodeId, _Copy] = OrderedDict()
        # Nodes whose GPU blocks are freed: they live in `copies` only.
        self.offloaded: set[NodeId] = set()
        # Nodes changed since their last copy.
        self._dirty: dict[NodeId, None] = {}
        self._store_event = 0
        self._load_event = 0
        # Copies in flight, and for each copied GPU block (id, host, fill).
        self._stores: dict[
            int, list[tuple[NodeId, _Copy, list[tuple[int, int, int | None]]]]
        ] = {}
        self._store_reports: dict[int, int] = {}
        self._loads: dict[int, list[NodeId]] = {}
        # Nodes being copied back, and the GPU blocks they get.
        self.reloading: dict[NodeId, Blocks] = {}
        # Transfers for the next step: (gpu block ids, host block ids).
        self._new_stores: tuple[list[int], list[int]] = ([], [])
        self._new_loads: tuple[list[int], list[int], list[NodeId]] = ([], [], [])
        self.store: SessionKVCacheManager | None = None
        # Per group: the block size where node blocks hold positions (shared
        # between nodes up to their ends), None for states.
        self._sizes: list[int | None] = []
        self.stats = {
            "stored_nodes": 0,
            "copied_blocks": 0,
            "offloaded": 0,
            "reloads": 0,
            "dropped": 0,
            "store_failed": 0,
            "reload_failed": 0,
        }

    def bind(self, store: "SessionKVCacheManager") -> None:
        self.store = store
        self._sizes = [
            m.block_size if store._positional(m) and not store._stateful(m) else None
            for m in store.coordinator.single_type_managers
        ]

    def _fill(self, group: int, index: int, end: int) -> int | None:
        """Positions block `index` of a node ending at `end` holds in `group`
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
    def mark_dirty(self, node_id: NodeId) -> None:
        self._dirty[node_id] = None

    def touch(self, node_id: NodeId) -> None:
        if node_id in self.copies:
            self.copies.move_to_end(node_id)

    def has_copy(self, node_id: NodeId, blocks: Blocks) -> bool:
        copy = self.copies.get(node_id)
        return copy is not None and copy.gpu_ids == _gpu_ids(blocks)

    def forget_gpu_block(self, block_id: int) -> None:
        """No node holds GPU block `block_id` any more."""
        entry = self._of_gpu.pop(block_id, None)
        if entry is not None:
            self._unref([entry[0]])

    def offload(self, node_id: NodeId) -> None:
        self.offloaded.add(node_id)
        self._dirty.pop(node_id, None)
        self.stats["offloaded"] += 1

    def drop(self, node_id: NodeId) -> None:
        """Forget a node's copy (its node is gone)."""
        self._dirty.pop(node_id, None)
        self.offloaded.discard(node_id)
        copy = self.copies.pop(node_id, None)
        if copy is not None:
            self._release(copy)

    def _release(self, copy: _Copy) -> None:
        """Free a completed copy's space."""
        if copy.key is None:
            self._unref(copy.host_blocks())
            return
        self.keyed_used -= len(copy.host_blocks())
        self._new_snapshot_ops[2].append(copy.key)

    def import_copy(
        self,
        node_id: NodeId,
        end: int,
        commit_points: tuple[int, ...] | None,
        shape: tuple[tuple[bool, ...], ...],
        key: str,
    ) -> bool:
        """An offloaded node whose copy another instance stored under `key`
        (`{its key base}|{snapshot id}`); dropping it never deletes it."""
        assert self.keyed
        num = sum(map(sum, shape))
        if not self._reserve_keyed(num):
            return False
        copy = _Copy(
            end, commit_points, tuple([-1 if b else None for b in g] for g in shape), ()
        )
        copy.key = key
        self.keyed_used += num
        self.copies[node_id] = copy
        self.offloaded.add(node_id)
        return True

    def start_reload(self, node_id: NodeId, blocks: Blocks) -> None:
        copy = self.copies[node_id]
        gpu, host, nodes = self._new_loads
        keyed = []
        for g, (host_group, gpu_group) in enumerate(zip(copy.host, blocks)):
            for i, (h, b) in enumerate(zip(host_group, gpu_group)):
                if h is not None:
                    gpu.append(b.block_id)
                    host.append(h)
                    keyed.append((g, i, b.block_id))
        if copy.key is not None and keyed:
            self._new_snapshot_ops[1].append((copy.key, keyed))
        nodes.append(node_id)
        self.reloading[node_id] = blocks
        self.stats["reloads"] += 1

    def reset(self) -> None:
        """Forget every copy (no node is being copied back, none holds GPU
        blocks)."""
        assert not self.reloading
        for copy in self.copies.values():
            if copy.key is not None:
                self._new_snapshot_ops[2].append(copy.key)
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
        self.keyed_used = sum(self._refs.values()) if self.keyed else 0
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

    def _reserve_keyed(self, num_blocks: int) -> bool:
        """Free external store space by dropping least recently used copies."""
        assert self.store is not None
        if num_blocks > self.capacity_blocks:
            return False
        victims = iter(list(self.copies))
        while self.keyed_used + num_blocks > self.capacity_blocks:
            victim = next(victims, None)
            if victim is None:
                return False
            if victim in self.reloading:
                continue
            if victim in self.offloaded:
                self.store._drop_offloaded(victim, evicted=True)
            else:
                self.drop(victim)
            self.stats["dropped"] += 1
        return True

    def _prepare_stores(self) -> None:
        store = self.store
        assert store is not None
        writing = {node.node_id for node in store._own.values()}
        gpu, host = self._new_stores
        for node_id in list(self._dirty):
            node = store.nodes.get(node_id)
            if node is None or node.commit_points == ():
                # Gone, or a hybrid node never sealed (not resumable).
                if node is None or node_id not in writing:
                    del self._dirty[node_id]
                continue
            if node_id in writing:
                continue
            del self._dirty[node_id]
            if self.has_copy(node_id, node.blocks):
                continue
            shared = []
            num_new = 0
            for g, group in enumerate(node.blocks):
                for i, b in enumerate(group):
                    entry = self._of_gpu.get(b.block_id)
                    fill = self._fill(g, i, node.end)
                    reuse = (
                        not self.keyed
                        and not b.is_null
                        and fill is not None
                        and entry is not None
                        and entry[1] is not None
                        and entry[1] >= fill
                    )
                    shared.append(entry[0] if reuse else None)
                    num_new += not b.is_null and not reuse
            if self.keyed:
                # Host blocks only stage the copy: wait for stores in flight
                # to return theirs.
                if num_new > len(self._free):
                    if num_new <= self.num_blocks:
                        self._dirty[node_id] = None
                    continue
                if not self._reserve_keyed(num_new):
                    continue
                self.keyed_used += num_new
            elif not self._reserve(num_new):
                continue
            table = []
            copied = []
            it = iter(shared)
            for g, group in enumerate(node.blocks):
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
                        copied.append((b.block_id, h, self._fill(g, i, node.end)))
                    self._refs[h] += 1
                    ids.append(h)
                table.append(ids)
            copy = _Copy(
                node.end, node.commit_points, tuple(table), _gpu_ids(node.blocks)
            )
            if self.keyed:
                copy.key = f"{node_id.origin:x}-{node_id.local}.{self._copy_seq}"
                self._copy_seq += 1
                if copied:
                    self._new_snapshot_ops[0].append(
                        (
                            copy.key,
                            node.end,
                            [
                                (g, i, b.block_id, h)
                                for g, (group, ids) in enumerate(
                                    zip(node.blocks, table)
                                )
                                for i, (b, h) in enumerate(zip(group, ids))
                                if h is not None
                            ],
                        )
                    )
            self._stores.setdefault(self._store_event, []).append(
                (node_id, copy, copied)
            )
            self.stats["copied_blocks"] += len(copied)

    def build_transfers(
        self,
    ) -> tuple[int, list[int], list[int], int, list[int], list[int]]:
        """This step's stores and loads: (store event, GPU ids, host ids, load
        event, host ids, GPU ids); events are -1 when empty."""
        self._prepare_stores()
        (store_gpu, store_host), self._new_stores = self._new_stores, ([], [])
        (load_gpu, load_host, nodes), self._new_loads = self._new_loads, ([], [], [])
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
            self._loads[load_event] = nodes
        else:
            # Nodes without host blocks (nothing to copy) are back at once.
            for node_id in nodes:
                self._finish_reload(node_id)
        return store_event, store_gpu, store_host, load_event, load_host, load_gpu

    def take_snapshot_ops(self) -> tuple[list, list, list[str]]:
        """The snapshot stores, loads and removes of the transfers just built
        (external store only)."""
        ops, self._new_snapshot_ops = self._new_snapshot_ops, ([], [], [])
        return ops

    def on_failed(self, keys: list[str]) -> None:
        """Copies a worker failed to store or load; reported no later than
        the transfer's completion."""
        self._failed.update(keys)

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
        self, records: list[tuple[NodeId, _Copy, list[tuple[int, int, int | None]]]]
    ) -> None:
        store = self.store
        assert store is not None
        for node_id, copy, copied in records:
            node = store.nodes.get(node_id)
            failed = copy.key in self._failed
            if failed:
                self._failed.discard(copy.key)
                self.stats["store_failed"] += 1
            if node is None or copy.gpu_ids != _gpu_ids(node.blocks) or failed:
                self._unref(copy.host_blocks())
                if copy.key is not None:
                    self.keyed_used -= len(copy.host_blocks())
                    self._new_snapshot_ops[2].append(copy.key)
                continue
            old = self.copies.pop(node_id, None)
            if old is not None:
                self._release(old)
            if copy.key is not None:
                # The external store holds it now; staging blocks go back.
                self._unref(copy.host_blocks())
                copy.host = tuple(
                    [None if h is None else -1 for h in group] for group in copy.host
                )
                copied = []
            self.copies[node_id] = copy
            self.stats["stored_nodes"] += 1
            for block_id, h, fill in copied:
                self._share(block_id, h, fill)

    def _share(self, block_id: int, h: int, fill: int | None) -> None:
        """Let later copies of nodes holding GPU block `block_id` use host
        block `h` for its first `fill` positions."""
        assert self.store is not None
        if fill is None or self.keyed or block_id not in self.store._held:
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
            for node_id in self._loads.pop(int(r[len(_LOAD_ID_PREFIX) :]), []):
                self._finish_reload(node_id)

    def _finish_reload(self, node_id: NodeId) -> None:
        blocks = self.reloading.pop(node_id)
        store = self.store
        assert store is not None
        copy = self.copies.get(node_id)
        failed = copy is not None and copy.key in self._failed
        if failed:
            self._failed.discard(copy.key)
        if node_id not in self.offloaded or copy is None or failed:
            # Dropped meanwhile, or not read back: the node is lost and
            # requests waiting for it recompute.
            store.block_pool.free_blocks(b for g in blocks for b in g if not b.is_null)
            if failed and node_id in self.offloaded:
                self.stats["reload_failed"] += 1
                store._drop_offloaded(node_id, evicted=True)
            return
        self.offloaded.discard(node_id)
        copy.gpu_ids = _gpu_ids(blocks)
        self.copies.move_to_end(node_id)
        store._reloaded(node_id, copy.end, copy.commit_points, blocks)
        for g, (host_group, group) in enumerate(zip(copy.host, blocks)):
            for i, (h, b) in enumerate(zip(host_group, group)):
                if h is not None:
                    self._share(b.block_id, h, self._fill(g, i, copy.end))

    def has_pending(self) -> bool:
        return bool(self._stores or self._loads)
