# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eviction policy for prefix caching: an order over the snapshots, and a choice
of victims in that order. The cache evicts them and keeps the tree correct."""

from __future__ import annotations

import itertools
import sys
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Set
from typing import TYPE_CHECKING, Final

from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock

if TYPE_CHECKING:
    from vllm.v1.core.snapshot import Snapshot, SnapshotLayout


# Sentinel value in `MambaManager._tips` marking a cached tip that has already
# been extended once (retained as a one-turn rollback fallback).
_FALLBACK_TIP: Final = BlockHash(b"")


def supersede_tip(
    tips: dict[BlockHash, BlockHash | None], hit: BlockHash | None, tip: BlockHash
) -> BlockHash | None:
    """Advance the tip chains (`MambaManager._tips`) for a request that resumed
    from `hit` and saved `tip`. Returns the state two turns behind `tip`, for
    the caller to evict first, or None."""
    if hit is None or hit not in tips:
        tips[tip] = None
    elif (prev := tips[hit]) == _FALLBACK_TIP:
        # Shared fork point: stop tracking so it stays in normal LRU.
        tips.pop(hit)
        tips[tip] = None
    else:
        tips[hit] = _FALLBACK_TIP
        tips[tip] = hit
        if prev is not None and tips.pop(prev, None) is not None:
            return prev
    return None


class SnapshotLRU:
    """Order unpinned snapshots. Only the cache edits the tree or releases blocks."""

    def __init__(self) -> None:
        self.lru: OrderedDict[Snapshot, None] = OrderedDict()
        self.clock = 0

    def clear(self) -> None:
        self.lru.clear()
        self.clock = 0

    def discard(self, node: Snapshot) -> None:
        self.lru.pop(node, None)

    def add(self, node: Snapshot) -> None:
        self.clock += 1
        node.last_use = self.clock
        self.lru[node] = None

    def refresh_chain(self, tip: Snapshot) -> None:
        for node in tip.chain():
            self.clock += 1
            node.last_use = self.clock

    def prefer_replay(self, tip: Snapshot, alignment: int) -> None:
        """Break a tie between the two windows of an aligned prompt."""
        parent = tip.parent
        if (
            parent is not None
            and parent.parent is None
            and len(parent.children) == 1
            and not tip.children
            and tip.position - parent.position == alignment
            and parent in self.lru
            and tip in self.lru
            and parent.last_use + 1 == tip.last_use == self.clock
        ):
            # Only the parent serves exact replay. An extension can fall
            # back to it at the cost of one alignment unit.
            self.lru.move_to_end(parent)
            parent.last_use, tip.last_use = tip.last_use, parent.last_use

    def restore_order(self, node: Snapshot) -> None:
        """Make `node` a candidate at its place by `last_use`."""
        if node.pins or node in self.lru:
            return
        older = []
        for n in self.lru:
            if n.last_use > node.last_use:
                break
            older.append(n)
        self.lru[node] = None
        self.lru.move_to_end(node, last=False)
        for n in reversed(older):
            self.lru.move_to_end(n, last=False)

    def __iter__(self) -> Iterator[Snapshot]:
        return iter(self.lru)

    def finish_turn(
        self,
        tip: Snapshot | None,
        hit: BlockHash | None,
        junction: BlockHash | None,
        nodes: Mapping[BlockHash, Snapshot],
        max_entries: int,
    ) -> None:
        """Ordinary LRU needs no conversation history."""


class SupersededLRU(SnapshotLRU):
    """Consider superseded checkpoints in FIFO order before ordinary LRU."""

    def __init__(self) -> None:
        super().__init__()
        self.deprioritized: OrderedDict[Snapshot, None] = OrderedDict()
        self.tips: dict[BlockHash, BlockHash | None] = {}

    def __iter__(self) -> Iterator[Snapshot]:
        return itertools.chain(self.deprioritized, self.lru)

    def clear(self) -> None:
        super().clear()
        self.deprioritized.clear()
        self.tips.clear()

    def discard(self, node: Snapshot) -> None:
        super().discard(node)
        self.deprioritized.pop(node, None)

    def finish_turn(
        self,
        tip: Snapshot | None,
        hit: BlockHash | None,
        junction: BlockHash | None,
        nodes: Mapping[BlockHash, Snapshot],
        max_entries: int,
    ) -> None:
        """Keep the previous turn for rollback and age superseded checkpoints."""
        tips = self.tips
        if junction is not None:
            tips.pop(junction, None)
        if tip is None or tip.key in (hit, junction):
            return
        if (
            (prev := supersede_tip(tips, hit, tip.key)) is not None
            and (node := nodes.get(prev)) is not None
            and not node.pins
            and (node.state is not None or not node.children)
        ):
            self.discard(node)
            self.deprioritized[node] = None

        if len(tips) > max_entries:
            self.tips = {
                k: v
                for k, v in tips.items()
                if (entry := nodes.get(k)) is not None and entry.state is not None
            }


class Shortage:
    """What an allocation still needs. The cache lowers `num_blocks` as it
    evicts. `gids` are the groups whose blocks count, or None for all."""

    __slots__ = ("num_blocks", "gids")

    def __init__(self, num_blocks: int, gids: Set[int] | None = None) -> None:
        self.num_blocks = num_blocks
        self.gids = gids


class VictimSelector:
    """Choose which snapshots to evict, in the given order. Only reads the tree
    and the blocks."""

    def __init__(
        self, layout: SnapshotLayout, nodes: Mapping[BlockHash, Snapshot]
    ) -> None:
        self.layout = layout
        self.nodes = nodes

    def candidates(
        self, order: SnapshotLRU, gids: Set[int] | None = None
    ) -> Iterator[tuple[Snapshot, Iterable[KVCacheBlock]]]:
        """Pair each snapshot with the holds its eviction drops."""
        for node in order:
            yield node, node.own_blocks(self.layout, gids)

    def select(self, order: SnapshotLRU, short: Shortage) -> Iterator[Snapshot]:
        """Yield victims one at a time. The cache evicts each and updates `short`
        before it asks for the next. Running out means that no snapshot can
        help."""
        layout = self.layout
        if (
            short.gids is not None
            and layout.hybrid
            and short.gids.isdisjoint(layout.state_groups)
        ):
            yield from self._walk(order, short)
        while victims := self._batch(order, short):
            yield from victims

    def _batch(self, order: SnapshotLRU, short: Shortage) -> list[Snapshot]:
        """Batch independent victims in order. Reconsider earlier candidates
        as soon as dropping a shared block or a child can make one eligible.
        """
        batch: list[Snapshot] = []
        layout = self.layout
        num_blocks = short.num_blocks
        for node in order:
            if node.covered:
                continue
            independent = node.parent is None and not node.children
            freed = 0
            for block in node.own_blocks(layout, short.gids):
                if block.ref_cnt:
                    continue
                if block.cache_ref_cnt == 1:
                    freed += 1
                    if not independent or freed >= num_blocks:
                        break
                else:
                    independent = False
            if freed:
                batch.append(node)
                num_blocks -= freed
                if num_blocks <= 0 or not independent:
                    break
            elif node.children and layout.composable:
                node.covered = self._is_covered(node)
        if batch:
            return batch
        # Nothing frees a block directly, so every idle block here is shared.
        idle = (
            node
            for node, blocks in self.candidates(order, short.gids)
            if any(not block.ref_cnt for block in blocks)
        )
        if (shared := next(idle, None)) is None:
            return []
        if not layout.composable or layout.sub_block or not shared.children:
            return [shared]

        # No idle block can be freed directly. Each aligned window holds a
        # block at most once. With k holds, at most k - 1 drops are safe
        # before we must reconsider a newly unique block in policy order.
        limit = sys.maxsize
        for node, blocks in self.candidates(order, short.gids):
            holds = min((b.cache_ref_cnt for b in blocks if not b.ref_cnt), default=0)
            if not holds:
                continue
            batch.append(node)
            limit = min(limit, holds - 1)
            # Removing a leaf can also expose its parent.
            if not node.children or len(batch) >= limit:
                break
        return batch

    def _is_covered(self, node: Snapshot) -> bool:
        """Whether one child holds every state block of `node` too."""
        assert node.state is not None
        state = {id(block) for block in node.state}
        children = (self.nodes[key] for key in node.children)
        return any(state.issubset(map(id, child.state or ())) for child in children)

    def _walk(self, order: SnapshotLRU, short: Shortage) -> Iterator[Snapshot]:
        """Select for a pool without states in one walk. Most snapshots free
        nothing there until their children are gone, so after a victim only its
        nearest ancestor needs another look."""
        layout, gids = self.layout, short.gids
        assert gids is not None
        # A branch can only free a block that it ends inside of.
        skip_branches = all(layout.block_sizes[g] <= layout.alignment for g in gids)
        passed: set[Snapshot] = set()
        rest, copied = iter(order), False
        while (candidate := next(rest, None)) is not None:
            node: Snapshot | None = candidate
            while node is not None and node.alive:
                freed = 0
                if not (skip_branches and node.children):
                    for block in node.own_blocks(layout, gids):
                        freed += not block.ref_cnt and block.cache_ref_cnt == 1
                        if freed >= short.num_blocks:
                            yield node
                            return
                if not freed:
                    passed.add(node)
                    break
                if not copied:
                    # The eviction changes the order.
                    rest, copied = iter(list(rest)), True
                parent = node.parent
                yield node
                while parent is not None and not parent.alive:
                    parent = parent.parent
                node = parent if parent in passed else None
