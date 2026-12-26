# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eviction policy for prefix caching: which snapshots go first. The cache evicts
them and keeps the tree correct."""

from __future__ import annotations

import heapq
import itertools
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.snapshot import Snapshot

# Puts superseded snapshots before all others.
_SUPERSEDED = 1 << 62
# At least so many entries are added before stale ones are cleaned up.
_MIN_REQUEUED = 4096


class SnapshotLRU:
    """Evict superseded snapshots in FIFO order, then the rest by last use. Only the
    cache edits the tree or releases blocks."""

    def __init__(self, pools: Collection[BlockPool], clock: Iterator[int]) -> None:
        self.pools = pools
        self.clock = clock
        # A heap per pool. An entry is stale if its snapshot was used later. Those
        # that free nothing there have none until a child of theirs goes or one of
        # the blocks that they wait for becomes idle.
        self.heaps: defaultdict[BlockPool, list[tuple[int, Snapshot]]]
        self.heaps = defaultdict(list)
        self.waiting: defaultdict[BlockPool, dict[int, set[Snapshot]]]
        self.waiting = defaultdict(dict)
        self.num_requeued, self.max_requeued = 0, _MIN_REQUEUED

    def clear(self) -> None:
        self.heaps.clear()
        self.waiting.clear()

    def add(self, node: Snapshot) -> None:
        node.queued = True
        self.touch(node)

    def touch(self, node: Snapshot) -> None:
        node.last_use = next(self.clock)
        self.requeue(node)

    def requeue(self, node: Snapshot) -> None:
        """Consider `node` again, at its place by last use."""
        if not node.queued:
            return
        for pool in self.pools:
            heapq.heappush(self.heaps[pool], (node.last_use, node))
        self.num_requeued += 1
        if self.num_requeued > self.max_requeued:
            self._drop_stale()

    def _drop_stale(self) -> None:
        for heap in self.heaps.values():
            heap[:] = {entry for entry in heap if self._is_current(*entry)}
            heapq.heapify(heap)
        for waiting in self.waiting.values():
            for block_id, nodes in waiting.items():
                waiting[block_id] = {node for node in nodes if node.queued}
        self.num_requeued = 0
        self.max_requeued = max(_MIN_REQUEUED, *map(len, self.heaps.values()))

    @staticmethod
    def _is_current(last_use: int, node: Snapshot) -> bool:
        return node.queued and node.last_use == last_use

    def select(
        self,
        pool: BlockPool,
        blocks_in_use: Callable[[Snapshot, BlockPool], list[KVCacheBlock] | None],
    ) -> Snapshot | None:
        """The next snapshot that frees idle blocks. Those before it wait for their
        `blocks_in_use`."""
        heap, waiting = self.heaps[pool], self.waiting[pool]
        while heap:
            last_use, node = heap[0]
            if self._is_current(last_use, node):
                blocks = blocks_in_use(node, pool)
                if blocks is None:
                    return node
                for block in blocks:
                    waiting.setdefault(block.block_id, set()).add(node)
            heapq.heappop(heap)
        return None

    def wake(self, pool: BlockPool, blocks: Iterable[KVCacheBlock]) -> None:
        """Consider the snapshots again that wait for `blocks`."""
        if waiting := self.waiting[pool]:
            for block in blocks:
                for node in waiting.pop(block.block_id, ()):
                    self.requeue(node)

    def finish_turn(self, tip: Snapshot, resumed: int, is_remote: bool) -> None:
        """If this turn continued an earlier one, keep that for rollback and evict
        the turn before it first. With a remote state, evict the earlier one first:
        the engine that supplied the state serves rollbacks, too."""
        tip.ends_turn = True
        ends = (node for node in tip.chain() if node.ends_turn)
        last = list(itertools.islice(ends, 3))
        i = 1 if is_remote else 2
        if len(last) <= i or not (is_remote or last[1].position == resumed):
            return
        old = last[i]
        if old.queued and len(old.children) == 1 and not old.pins:
            if old.last_use > 0:
                old.last_use = next(self.clock) - _SUPERSEDED
            self.requeue(old)
