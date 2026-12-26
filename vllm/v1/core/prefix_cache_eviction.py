# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eviction policy for prefix caching: which snapshots go first. The cache evicts
them and keeps the tree correct."""

from __future__ import annotations

import itertools
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.snapshot import Snapshot


class SnapshotLRU:
    """Evict superseded snapshots in FIFO order, then the rest by last use.
    Only the cache edits the tree or releases blocks."""

    def __init__(self) -> None:
        self.deprioritized: OrderedDict[Snapshot, None] = OrderedDict()
        self.lru: OrderedDict[Snapshot, None] = OrderedDict()
        # The same for pools without states. Scans take out those with children.
        self.leaves: OrderedDict[Snapshot, None] = OrderedDict()

    def __iter__(self) -> Iterator[Snapshot]:
        return itertools.chain(self.deprioritized, self.lru)

    def clear(self) -> None:
        self.deprioritized.clear()
        self.lru.clear()
        self.leaves.clear()

    def discard(self, node: Snapshot) -> None:
        self.lru.pop(node, None)
        self.deprioritized.pop(node, None)
        self.leaves.pop(node, None)

    def add(self, node: Snapshot) -> None:
        self.lru[node] = self.leaves[node] = None
        self.touch(node)

    def add_leaf(self, node: Snapshot) -> None:
        """Its last child went. If a scan took it out, it is older than the rest."""
        queued = node in self.lru or node in self.deprioritized
        if queued and node not in self.leaves:
            self.leaves[node] = None
            self.leaves.move_to_end(node, last=False)

    def touch(self, node: Snapshot) -> None:
        for order in (self.lru, self.leaves):
            if node in order:
                order.move_to_end(node)

    def select(self, gids: Sequence[int], state_gids: Sequence[int]) -> Snapshot | None:
        """The next snapshot with idle blocks of the groups in `gids`, or with
        children, in `state_gids`: they inherit its attention KV. Requests use a
        prefix from its start and leave a window from there, so check both ends."""
        inner = []
        for node in self if state_gids else self.leaves:
            if node.children and not state_gids:
                inner.append(node)
                continue
            lists = (node.blocks[g] for g in (state_gids if node.children else gids))
            if any(b and not (b[0].ref_cnt and b[-1].ref_cnt) for b in lists):
                break
        else:
            node = None
        for parent in inner:
            del self.leaves[parent]
        return node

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
        if old in self.lru and len(old.children) == 1 and not old.pins:
            del self.lru[old]
            self.deprioritized[old] = None
