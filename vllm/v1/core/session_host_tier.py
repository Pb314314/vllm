# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory as the session KV cache's second tier.

Idle nodes are copied to host memory in the background. Eviction then frees a
node's GPU blocks but keeps the node, whose session resumes after copying it
back. Copies move whole block pages by block id through the
`SimpleCPUOffloadWorker`, so recurrent states come back byte for byte at the
node's commit points, and every tensor-parallel or context-parallel rank copies
its own shards of the same block ids.
"""

from collections import OrderedDict
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.session.protocol import NodeId

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.session_kv_cache_manager import SessionKVCacheManager

logger = init_logger(__name__)

# Load events report through `finished_recving` under these ids.
_LOAD_ID_PREFIX = "session-host-load-"


class _Copy:
    """A node's blocks in host memory, valid while the node's GPU blocks are
    the ones copied (or the node lives on host only)."""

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
        # Per KV cache group, a host block per node block (None: null block).
        self.host = host
        self.gpu_ids = gpu_ids

    def host_blocks(self) -> list[int]:
        return [b for group in self.host for b in group if b is not None]


def _gpu_ids(blocks: tuple[list["KVCacheBlock"], ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(b.block_id for b in group) for group in blocks)


class SessionHostTier:
    def __init__(self, num_blocks: int) -> None:
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks - 1, -1, -1))
        # Completed copies, least recently used first.
        self.copies: OrderedDict[NodeId, _Copy] = OrderedDict()
        # Nodes whose GPU blocks are freed: they live in `copies` only.
        self.offloaded: set[NodeId] = set()
        # Nodes changed since their last copy.
        self._dirty: dict[NodeId, None] = {}
        self._store_event = 0
        self._load_event = 0
        self._stores: dict[int, list[tuple[NodeId, _Copy]]] = {}
        self._store_reports: dict[int, int] = {}
        self._loads: dict[int, list[NodeId]] = {}
        # Nodes being copied back, and the GPU blocks they get.
        self.reloading: dict[NodeId, tuple[list[KVCacheBlock], ...]] = {}
        # Transfers for the next step: (gpu block ids, host block ids).
        self._new_stores: tuple[list[int], list[int]] = ([], [])
        self._new_loads: tuple[list[int], list[int], list[NodeId]] = ([], [], [])
        self.store: SessionKVCacheManager | None = None
        self.stats = {"stored_nodes": 0, "offloaded": 0, "reloads": 0, "dropped": 0}

    # ------------------------------------------------------------ store side
    def mark_dirty(self, node_id: NodeId) -> None:
        self._dirty[node_id] = None

    def touch(self, node_id: NodeId) -> None:
        if node_id in self.copies:
            self.copies.move_to_end(node_id)

    def has_copy(
        self, node_id: NodeId, blocks: tuple[list["KVCacheBlock"], ...]
    ) -> bool:
        copy = self.copies.get(node_id)
        return copy is not None and copy.gpu_ids == _gpu_ids(blocks)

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
            self._free.extend(copy.host_blocks())

    def start_reload(
        self, node_id: NodeId, blocks: tuple[list["KVCacheBlock"], ...]
    ) -> None:
        copy = self.copies[node_id]
        gpu, host, nodes = self._new_loads
        for host_group, gpu_group in zip(copy.host, blocks):
            for h, b in zip(host_group, gpu_group):
                if h is not None:
                    gpu.append(b.block_id)
                    host.append(h)
        nodes.append(node_id)
        self.reloading[node_id] = blocks
        self.stats["reloads"] += 1

    def reset(self) -> None:
        """Forget every copy (no node is being copied back)."""
        assert not self.reloading
        self.copies.clear()
        self.offloaded.clear()
        self._dirty.clear()
        self._new_stores = ([], [])
        # Host blocks of stores in flight come back as they complete.
        busy = {
            h
            for recs in self._stores.values()
            for _, c in recs
            for h in c.host_blocks()
        }
        self._free = [b for b in range(self.num_blocks - 1, -1, -1) if b not in busy]

    # ------------------------------------------------------- connector side
    def _reserve(self, num_blocks: int) -> bool:
        """Free host blocks by dropping least recently used copies."""
        assert self.store is not None
        if num_blocks > self.num_blocks:
            return False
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
            num_blocks = sum(not b.is_null for g in node.blocks for b in g)
            if not self._reserve(num_blocks):
                continue
            table = []
            for group in node.blocks:
                ids: list[int | None] = []
                for b in group:
                    if b.is_null:
                        ids.append(None)
                    else:
                        h = self._free.pop()
                        ids.append(h)
                        gpu.append(b.block_id)
                        host.append(h)
                table.append(ids)
            copy = _Copy(
                node.end, node.commit_points, tuple(table), _gpu_ids(node.blocks)
            )
            self._stores.setdefault(self._store_event, []).append((node_id, copy))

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
            self._stores.pop(self._store_event, None)
        if load_gpu:
            load_event = self._load_event
            self._load_event += 1
            self._loads[load_event] = nodes
        else:
            # Nodes without host blocks (nothing to copy) are back at once.
            for node_id in nodes:
                self._finish_reload(node_id)
        return store_event, store_gpu, store_host, load_event, load_host, load_gpu

    def load_event_to_ids(self) -> dict[int, list[str]]:
        return {e: [f"{_LOAD_ID_PREFIX}{e}"] for e in self._loads}

    def on_store_reports(self, reports: dict[int, int], world_size: int) -> None:
        store = self.store
        assert store is not None
        for event, count in reports.items():
            total = self._store_reports.get(event, 0) + count
            if total < world_size:
                self._store_reports[event] = total
                continue
            self._store_reports.pop(event, None)
            for node_id, copy in self._stores.pop(event, []):
                node = store.nodes.get(node_id)
                if node is not None and copy.gpu_ids == _gpu_ids(node.blocks):
                    old = self.copies.pop(node_id, None)
                    if old is not None:
                        self._free.extend(old.host_blocks())
                    self.copies[node_id] = copy
                    self.stats["stored_nodes"] += 1
                else:
                    self._free.extend(copy.host_blocks())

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
        assert self.store is not None
        copy = self.copies.get(node_id)
        if node_id not in self.offloaded or copy is None:
            # Dropped meanwhile.
            self.store.block_pool.free_blocks(
                b for g in blocks for b in g if not b.is_null
            )
            return
        self.offloaded.discard(node_id)
        copy.gpu_ids = _gpu_ids(blocks)
        self.copies.move_to_end(node_id)
        self.store._reloaded(node_id, copy.end, copy.commit_points, blocks)

    def has_pending(self) -> bool:
        return bool(self._stores or self._loads)
