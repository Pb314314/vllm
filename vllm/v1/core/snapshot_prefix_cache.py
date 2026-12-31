# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching (`--prefix-caching-mode snapshot`).

A snapshot at position `p` holds the blocks each group's manager needs to
resume at `p`, keyed by the request's block hash at `p`. Three parts:

- `SnapshotTree`: which blocks belong to each snapshot, and the holds on them.
- `SnapshotEviction`: what goes first.
- `SnapshotCache`: what each request looks up, adds and pins.

Invariant: a live node implies that every block of its chain is cached. Every
loss the cache did not choose reaches `invalidate`, which drops what needs the
block.
"""

import itertools
import sys
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence, Set

from vllm.utils.math_utils import round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    trim_null_head,
)
from vllm.v1.core.snapshot import KeptBlock, Snapshot, SnapshotLayout, SnapshotTree
from vllm.v1.request import Request, RequestStatus

# `match` compares a prompt with each of them, which takes about 10 us.
_MAX_KNOWN_FORKS = 128

# A running request keeps the state at the end of its prompt if that is worth this
# many times its blocks (see `_is_left_behind`). Chosen by replays: 2 does as well.
# With 4 or more, chats whose clients drop the answers could hit less than block mode.
_MIN_STATE_WORTH = 3


class SnapshotEviction(OrderedDict[Snapshot | KeptBlock, int]):
    """In what order the cache gives things up: the time of the last use of each,
    least recent first. Superseded snapshots go to the front. It only orders. The
    tree tells what a victim frees, and the cache drops it."""

    def __init__(self, tree: SnapshotTree) -> None:
        super().__init__()
        self.tree = tree
        tree.root.pins = 1  # It is never evicted.
        self.clock = itertools.count(1)
        # How many of the last turns resumed at the end of the prompt of the turn
        # before, and how many behind it, in the answer.
        self.num_turns_from = [0, 0]

    def add(self, node: Snapshot | KeptBlock) -> None:
        self[node] = next(self.clock)
        self.move_to_end(node)

    def _add_first(self, node: Snapshot) -> None:
        # The times follow the order of the queue.
        self[node] = min(next(iter(self.values()), 0), 0) - 1
        self.move_to_end(node, last=False)

    def _touch(self, node: Snapshot) -> None:
        # A covered one is not queued, see `victims`.
        if node in self or not node.pins:
            self.add(node)

    def pin(self, node: Snapshot) -> None:
        """A request goes on from `node`."""
        node.pins += 1
        self.pop(node, None)
        if self._is_left_behind(node):
            self.add(node)

    def unpin(self, node: Snapshot, has_moved: bool) -> None:
        """The request has moved on or is gone."""
        node.pins -= 1
        # If the request left it behind before, it keeps its age.
        if node.alive and not node.pins and not (has_moved and node in self):
            self.add(node)

    def remove(self, node: Snapshot | KeptBlock) -> None:
        """The cache drops `node`. Those next to it may free something now: they go
        next, the one above first."""
        self.pop(node, None)
        if not isinstance(node, Snapshot) or node.parent is None:
            return
        nodes, parent = self.tree.nodes, node.parent
        branches = [nodes[key] for key in node.children]
        if not branches and len(parent.children) == 2:
            branches = [nodes[key] for key in parent.children if key != node.key]
        near = [parent, *branches]
        if len(node.children) != 1:
            # A fork is gone, so it covers nothing on its branches any more.
            fork = node if node.children else parent
            for other in branches:
                while len(other.children) == 1 and self.tree.needs_from(other, fork):
                    other = nodes[other.children[0]]
                    near.append(other)
        for other in reversed(near):
            if not other.pins and other not in self:
                self._add_first(other)

    def note_next_turn(self, node: Snapshot) -> None:
        """Count where a turn resumes, if `node` is from the turn before."""
        children = (self.tree.nodes[key] for key in node.children)
        prompt_end = node.prompt_end
        if self.tree.layout.saves_newer_states and (
            prompt_end is not None
            or any(child.prompt_end == node.position for child in children)
        ):
            is_behind = prompt_end is not None and prompt_end < node.position
            self.num_turns_from[is_behind] += 1
            if sum(self.num_turns_from) >= 64:
                # Follow the traffic.
                self.num_turns_from = [n // 2 for n in self.num_turns_from]

    def finish(
        self, tip: Snapshot, num_prompt_tokens: int, is_turn: bool, is_remote: bool
    ) -> None:
        """Order the path of a request that ended at `tip`."""
        layout = self.tree.layout
        for node in tip.chain():
            if len(node.children) > 1:
                # Others share it, so what this request added goes first.
                self._touch(node)
        if (
            tip.parent is not None
            and tip.position == num_prompt_tokens
            and not layout.pending_group_ids
        ):
            # The same prompt again recomputes its last token, so it resumes from
            # the parent. Evict the tip first.
            self._touch(tip.parent)
        if is_turn:
            tip.prompt_end = round_down(num_prompt_tokens, layout.alignment)
            # The turn before this one serves rollbacks, or the hit if a drafter lacks
            # its window here. A prefill node sends the states, so none has to stay.
            num_kept = 0 if is_remote and not layout.tail_groups else 2
            turns = (node for node in tip.chain() if node.prompt_end is not None)
            old = next(itertools.islice(turns, num_kept, None), None)
            if old is not None and old in self and len(old.children) <= 1:
                self._add_first(old)

    def _is_left_behind(self, node: Snapshot) -> bool:
        """Whether the state at the end of a running prompt can go like that of an
        idle request. The request saves a newer one at its end, so this one only
        serves a next turn that resumes here: the client drops the answer, or the
        answer ends before the next boundary. Per block, it is worth
        P(resumes here) * all blocks up to `node` / blocks of the state
        times as much as an idle conversation of the same length. It goes if that
        is less than `_MIN_STATE_WORTH`."""
        layout = self.tree.layout
        if not layout.saves_newer_states:
            return False
        num_states = sum(len(node.blocks[gid]) for gid in layout.state_groups)
        num_blocks = num_states + sum(
            node.position // layout.block_sizes[gid] for gid in layout.kv_group_ids
        )
        here, behind = self.num_turns_from
        return here * num_blocks < _MIN_STATE_WORTH * (here + behind) * num_states

    def victims(self, pool: BlockPool) -> Iterator[Snapshot | KeptBlock]:
        """What frees idle blocks of `pool`, in one pass."""
        num_kept = 0
        # In growing parts: each victim changes the queue, and few of it are needed.
        while part := tuple(itertools.islice(self, num_kept, 2 * num_kept + 32)):
            for victim in part:
                size, last_use = len(self), self[victim]
                if self.tree.is_covered(victim):
                    # It frees nothing before it is queued again.
                    del self[victim]
                elif not isinstance(victim, Snapshot):
                    if victim[0] is pool:
                        yield victim
                else:
                    # Without it, those above that were used before can free more.
                    for node in victim.chain():
                        if self.get(node, sys.maxsize) > last_use:
                            break
                        if not self.tree.frees_idle_blocks(node, pool):
                            break
                        yield node
                num_kept += 1 + len(self) - size


class SnapshotCache:
    """What requests find, add and keep in the tree. The only part that knows them,
    and the one that the coordinator and the block pools call."""

    def __init__(self, layout: SnapshotLayout) -> None:
        self.layout = layout
        self.tree = SnapshotTree(layout)
        self.eviction = SnapshotEviction(self.tree)
        # The deepest node on each request's path, which the request pins.
        self.tips: dict[Request, Snapshot] = {}
        # Requests whose synchronous load can still fail. A failure takes their blocks,
        # so others must not come to depend on these.
        self.pending_loads: set[str] = set()
        # States that running requests keep allocated for others.
        self.held_states: dict[Request, list[KVCacheBlock]] = {}
        # Where prompts part, by the key of the shared prefix. The one used last is
        # at the end. They hold no KV, so they outlive their snapshots and a reset.
        self.forks: OrderedDict[BlockHash, int] = OrderedDict()

    def connect(self, pools: Sequence[BlockPool]) -> None:
        """Cache the blocks of these pools, one per group. Call again if a group
        changes pools, before anything is cached."""
        self.tree.connect(pools)
        for gid in self.layout.cacheable_group_ids:
            pools[gid].prefix_cache = self

    def match(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Return block tables, reusable tokens and the extra shared prefix, without
        pinning or refreshing any snapshot."""
        layout = self.layout
        size = layout.hash_block_size
        limit = min(max_cache_hit_length, len(block_hashes) * size)
        end = round_down(self._shared_end(block_hashes, limit), layout.alignment)
        # A known fork can be further on, if its attention KV is gone.
        forks = (
            position
            for key, position in self.forks.items()
            if end < position <= limit and block_hashes[position // size - 1] == key
        )
        shared = max(forks, default=end)
        while node := self.tree.last_snapshot(block_hashes, end):
            position = end = node.position
            blocks = self.tree.restore(node, layout.prefix_group_ids)
            for gid, manager in layout.tail_groups.items():
                (blocks[gid],), length = manager.find_longest_cache_hit(
                    block_hashes,
                    position,
                    [gid],
                    self.tree.pools[gid],
                    manager.block_size,
                    manager.manager_config,
                    layout.alignment,
                    num_request_tokens=num_request_tokens,
                )
                end = min(end, length)
            if end == position:
                return tuple(blocks), position, max(shared - position, 0)
        return tuple([] for _ in layout.block_sizes), 0, shared

    def _shared_end(self, hashes: Sequence[BlockHash], limit: int) -> int:
        """How much of the prefix one full-attention group has cached."""
        layout = self.layout
        gid = layout.kv_group_ids[0]
        size = layout.block_sizes[gid]
        pool = self.tree.pools[gid]

        def missing(end: int) -> bool:
            key = layout.key(hashes, end)
            return pool.get_cached_block(key, [gid]) is None

        end = size * bisect_left(range(size, limit + 1, size), True, key=missing)
        # A block can also be cached up to a boundary inside it.
        last = round_down(min(limit, end + size - 1), layout.alignment)
        tails = range(last, end, -layout.alignment)
        return next((tail for tail in tails if not missing(tail)), end)

    def acquire(self, request: Request, num_tokens: int, can_fail: bool) -> None:
        """Pin the last snapshot of the tokens that an admitted request has. With
        `can_fail`, a connector loads more in this step."""
        if can_fail:
            self.pending_loads.add(request.request_id)
        node = self.tree.last_snapshot(request.block_hashes, num_tokens)
        tip = self.tips.get(request)
        if node is None or (tip and tip.alive and tip.position >= node.position):
            return  # What it has loaded can already go further.
        self._move_pin(request, node)
        if not self._is_fork(node):
            # At a fork, others are not the next turn of the same conversation.
            self.eviction.note_next_turn(node)

    def finish_sync_load(self, request_id: str) -> None:
        """The request's synchronous load can no longer fail."""
        self.pending_loads.discard(request_id)

    def pin_last_snapshot(self, request: Request) -> None:
        """Let the request go on from the last snapshot of its tokens."""
        node = self.tree.last_snapshot(request.block_hashes, sys.maxsize)
        self._move_pin(request, node)

    def _is_fork(self, node: Snapshot) -> bool:
        """Whether others part at `node`, which a request pins."""
        # A single other user can be the last turn of the same conversation.
        return len(node.children) + node.pins > 2 or node.key in self.forks

    def hold_fork(self, request: Request) -> None:
        """Keep the states at a fork allocated while the request runs, once it has its
        own blocks. It keeps the attention KV up to there, which others cannot use
        without them."""
        node = self.tips.get(request)
        if node is None or not node.alive or not self._is_fork(node):
            return
        if request.resumable:
            return  # A streaming session would keep them while it is paused.
        self.forks[node.key] = node.position
        self.forks.move_to_end(node.key)
        if len(self.forks) > _MAX_KNOWN_FORKS:
            self.forks.popitem(last=False)
        tables = self.tree.restore(node, self.layout.state_groups)
        for gid in self.layout.state_groups:
            self.hold_states(request, gid, trim_null_head(tables[gid]))

    def hold_states(
        self, request: Request, gid: int, states: Sequence[KVCacheBlock]
    ) -> None:
        """Keep these states allocated until the request ends or lacks blocks."""
        self.tree.pools[gid].touch(states)
        self.held_states.setdefault(request, []).extend(states)

    def release_states(self, request: Request) -> None:
        """Give up the states that the request keeps allocated."""
        self.tree.pools[0].free_blocks(self.held_states.pop(request, ()))

    def _move_pin(self, request: Request, node: Snapshot | None) -> None:
        """Move the request's single pin."""
        old = self.tips.pop(request, None)
        if node is not None:
            self.tips[request] = node
            self.eviction.pin(node)
        if old is not None:
            self.eviction.unpin(old, has_moved=node is not None)

    def committed_length(self, request: Request) -> int:
        """How far the request has committed. A lost snapshot still counts."""
        node = self.tips.get(request)
        return node.position if node is not None else 0

    def commit(
        self,
        request: Request,
        position: int,
        tables: Sequence[list[KVCacheBlock]],
        states: Mapping[int, KVCacheBlock] | None,
    ) -> None:
        """Advance this request to the snapshot ending at `position`, if its blocks
        are cached. `states` are those published for it, None to look them up."""
        parent = self.tips.get(request, self.tree.root)
        if not parent.alive:
            # It lost blocks that others computed. Go on with the request's own.
            hashes = request.block_hashes
            parent = self.tree.last_snapshot(hashes, position - 1) or self.tree.root
        layout = self.layout
        key = layout.key(request.block_hashes, position)
        node = self.tree.nodes.get(key)
        if node is None:
            for gid in layout.kv_group_ids if layout.sub_block else ():
                size = layout.block_sizes[gid]
                if position % size:
                    block = tables[gid][position // size]
                    self.tree.pools[gid].cache_partial_block(
                        request, block, position, gid, size
                    )
            node = self.tree.add(
                parent,
                request.block_hashes,
                position,
                tables,
                states,
                shared_end=request.shared_prefix_boundary,
                can_fail=request.request_id in self.pending_loads,
            )
            if node is None:
                return
        self._move_pin(request, node)
        # One whose load has just arrived waits to be admitted.
        is_waiting = request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        if position == request.shared_prefix_boundary and not is_waiting:
            self.hold_fork(request)

    def finish_request(
        self, request: Request, completed_turn: bool = False, is_remote: bool = False
    ) -> None:
        """Drop the request pin. Only completed turns affect retention."""
        tip = self.tips.get(request)
        self._move_pin(request, None)
        self.release_states(request)
        if tip is not None and tip.alive:
            self.eviction.finish(
                tip, request.num_prompt_tokens, completed_turn, is_remote
            )

    def keep(self, gid: int, blocks: list[KVCacheBlock]) -> None:
        """Hold each cached block for itself. `note_idle` queues it for eviction."""
        self.tree.keep(self.tree.pools[gid], blocks)

    def rehome(self, block: KVCacheBlock, copy: KVCacheBlock) -> None:
        """Move the cache holds to a copy. The request keeps the source."""
        self.tree.rehome(block, copy)

    def note_idle(self, pool: BlockPool, blocks: list[KVCacheBlock]) -> None:
        """Requests have used these blocks until now, in this order."""
        if kept := self.tree.kept[pool]:
            for block in blocks:
                if block.block_id in kept:
                    self.eviction.add((pool, block.block_id))

    def make_room(self, pool: BlockPool, num_blocks: int) -> None:
        """Evict snapshots until `pool` can allocate `num_blocks`."""
        victims = self.eviction.victims(pool)
        while pool.get_num_unheld_free_blocks() < num_blocks:
            if (victim := next(victims, None)) is not None:
                self._drop(victim)
                continue
            # Requests pin the rest. Give up those with the oldest idle blocks.
            free = itertools.islice(pool.iter_free_blocks(), num_blocks)
            lost = {block.block_id for block in free if block.cache_ref_cnt}
            assert lost, "idle blocks out of sync with the cache's holds"
            self.invalidate(pool, lost)
            victims = self.eviction.victims(pool)

    def _drop(self, node: Snapshot | KeptBlock) -> None:
        self.eviction.remove(node)
        self.tree.drop(node)

    def invalidate(self, pool: BlockPool, lost: Set[int]) -> None:
        """Drop what needs a lost block of `pool`, given the block IDs. The other blocks
        can stay cached without a snapshot."""
        for node in self.tree.holders(pool, lost):
            self._drop(node)

    def clear(self) -> None:
        self.tree.clear()
        self.tips.clear()
        self.eviction.clear()
