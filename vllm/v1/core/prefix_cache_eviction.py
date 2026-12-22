# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eviction order for prefix caching. The cache owns eligibility and release."""

from __future__ import annotations

import itertools
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Final, NamedTuple

from vllm.v1.core.kv_cache_utils import BlockHash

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

    def on_hit(self, node: Snapshot, layout: SnapshotLayout) -> None:
        """Ordinary LRU refreshes only the accepted node at unpin."""

    def refresh_chain(self, tip: Snapshot) -> None:
        for node in tip.chain():
            self.clock += 1
            node.last_use = self.clock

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

    def finish_window_turn(
        self,
        tip: Snapshot | None,
        hit: int,
        prompt: Sequence[int],
        hashes: Sequence[BlockHash],
        layout: SnapshotLayout,
        nodes: Mapping[BlockHash, Snapshot],
    ) -> None:
        """Plain LRU does not track answers."""


class _Answer(NamedTuple):
    tip: BlockHash
    saved_at: int
    prompt_length: int
    tail_hash: int
    first_block: BlockHash


class SupersededLRU(SnapshotLRU):
    """Consider superseded checkpoints in FIFO order before ordinary LRU."""

    def __init__(self) -> None:
        super().__init__()
        self.answers: dict[BlockHash, _Answer] = {}
        self.deprioritized: OrderedDict[Snapshot, None] = OrderedDict()
        self.tips: dict[BlockHash, BlockHash | None] = {}

    def __iter__(self) -> Iterator[Snapshot]:
        return itertools.chain(self.deprioritized, self.lru)

    def clear(self) -> None:
        super().clear()
        self.deprioritized.clear()
        self.tips.clear()
        self.answers.clear()

    def discard(self, node: Snapshot) -> None:
        super().discard(node)
        self.deprioritized.pop(node, None)
        if not node.alive:
            self.answers.pop(node.key, None)

    def on_hit(self, node: Snapshot, layout: SnapshotLayout) -> None:
        """Refresh fallback windows only when a request adopts a hit."""
        span = layout.window_span
        if span is None:
            return
        # A hit inside an existing path can signal a rollback. Keep the
        # preceding aligned window for a further one-step rollback.
        first = node.parent
        if (
            node.children
            and first is not None
            and node.position - first.position == layout.alignment
            and first in self.lru
        ):
            self.discard(first)
            self.add(first)

        # Skip only the tail within one window. A fork before that tail
        # would have to start from zero if the first checkpoint expired.
        while first is not None and node.position - first.position <= span:
            first = first.parent
        if (
            first is not None
            and first.parent is None
            and len(first.children) == 1
            and first in self.lru
        ):
            self.discard(first)
            self.add(first)

    def finish_window_turn(
        self,
        tip: Snapshot | None,
        hit: int,
        prompt: Sequence[int],
        hashes: Sequence[BlockHash],
        layout: SnapshotLayout,
        nodes: Mapping[BlockHash, Snapshot],
    ) -> None:
        """A new prompt can follow the old prompt without using its answer."""
        step = layout.alignment
        # Require a full block of the next prompt beyond the hit. The
        # aligned hash alone cannot distinguish two different prompt tails.
        hashed_prompt = min(len(prompt), len(hashes) * layout.hash_block_size)
        if hit and hit + step <= hashed_prompt:
            key = layout.key(hashes, hit)
            answer = self.answers.get(key)
            if answer is not None and (
                hash(tuple(prompt[hit : answer.prompt_length])) == answer.tail_hash
                and layout.key(hashes, hit + step) != answer.first_block
            ):
                del self.answers[key]
                self._supersede_answer(nodes.get(answer.tip), key, answer.saved_at)

        # Remember only a fingerprint of the unaligned prompt suffix. No
        # request or snapshot reference should outlive the cached prefix.
        end = len(prompt) // step * step
        if (
            not end
            or tip is None
            or tip.position <= len(prompt)
            or tip not in self.lru
            or tip.children
        ):
            return
        base = layout.key(hashes, end)
        if base in nodes:
            self.answers[base] = _Answer(
                tip.key,
                tip.last_use,
                len(prompt),
                hash(tuple(prompt[end:])),
                layout.key(hashes, end + step),
            )

    def _supersede_answer(
        self, node: Snapshot | None, base: BlockHash, saved_at: int
    ) -> None:
        chain = []
        while node is not None and node.key != base:
            # Check the entire path before changing its order. A new pin,
            # reuse without extension, or a shared branch cancels the hint.
            expected_children = 1 if chain else 0
            if (
                node not in self.lru
                or node.last_use > saved_at
                or len(node.children) != expected_children
            ):
                return
            chain.append(node)
            node = node.parent
        if node is not None:
            for old in chain:
                del self.lru[old]
                self.deprioritized[old] = None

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
