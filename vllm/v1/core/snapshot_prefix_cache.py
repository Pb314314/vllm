# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching (`--prefix-caching-mode snapshot`).

A snapshot at position `p` holds the blocks each group's manager needs to
resume at `p`, keyed by the request's block hash at `p`. Each node holds one
cache reference per block it adds; children inherit the parent's blocks.
Drafter windows depend on the length of the request, too, so no snapshot holds
them: each cached drafter block has one cache reference of its own.

Without window or recurrent groups (`SnapshotLayout.ranges`), every boundary is
such a position. One node then serves all boundaries of the blocks it adds, and it
is keyed by the hash at the first of them, so that it can grow, and be cut, at its
end.

Invariant: a live node implies that every block of its chain is cached. Every
loss the cache did not choose reaches `invalidate`, which drops what needs the
block.
"""

import itertools
import sys
from bisect import bisect_left
from collections import OrderedDict, defaultdict
from collections.abc import Container, Iterable, Mapping, Sequence, Set
from functools import partial

from vllm.utils.gc_utils import gc_untrack, untracked_list
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    null_head_len,
    trim_null_head,
)
from vllm.v1.core.prefix_cache_eviction import SnapshotLRU
from vllm.v1.core.snapshot import Snapshot, SnapshotLayout, required_blocks
from vllm.v1.request import Request

# `match` compares a prompt with each of them, which takes about 10 us.
_MAX_KNOWN_FORKS = 128

# A running request keeps the state at the end of its prompt if that is worth this
# many times its blocks (see `_is_left_behind`). Chosen by replays: with 1 or 2, such
# states could push out finished short chats. With 4, very short answers lost hits.
_MIN_STATE_WORTH = 3


class SnapshotCache:
    """Track reusable prefixes independently of request block tables. Pins
    affect eviction order only, not block reference counts."""

    def __init__(self, layout: SnapshotLayout) -> None:
        self.layout = layout
        # Each group's pool. Block IDs are only unique within a pool.
        self.pools: Sequence[BlockPool] = ()
        self.pool_gids: dict[BlockPool, list[int]] = {}
        # Per pool, when its drafter blocks went idle, oldest first. Each is evicted
        # by its own last use, on the same clock as snapshots. Some are in use again.
        self.idle_drafts: defaultdict[BlockPool, OrderedDict[int, int]] = defaultdict(
            OrderedDict
        )
        self.clock = itertools.count(1)
        self.nodes: dict[BlockHash, Snapshot] = {}
        # Pinned nodes at position 0, by the key of the first boundary below.
        self.roots: dict[BlockHash, Snapshot] = {}
        self.eviction = SnapshotLRU(self.pool_gids.keys(), self.clock)
        # The group whose blocks get their key only once they are written: HiSparse
        # copies its attention KV to the host.
        self.host_gid: int | None = None
        # The deepest node on each request's path, which the request pins.
        self.tips: dict[Request, Snapshot] = {}
        # Requests whose recurrent states a connector supplies.
        self.remote_state: set[Request] = set()
        # Synchronous loads that can still fail, by request, and the load that each
        # request depends on. A failure takes all blocks computed from it, so until
        # then other snapshots keep their own copies.
        self.pending_loads: set[str] = set()
        self.loads: dict[Request, str] = {}
        # The position where each running request resumed.
        self.resumed: dict[Request, int] = {}
        # How many of the last turns resumed at the end of the prompt of the turn
        # before, and how many behind it, in the answer.
        self.num_turns_from = [0, 0]
        # States that running requests keep allocated for others.
        self.held_states: dict[Request, list[KVCacheBlock]] = {}
        # Where prompts part, by the key of the shared prefix. The one used last is
        # at the end. They outlive their snapshots.
        self.forks: OrderedDict[BlockHash, int] = OrderedDict()

    def match(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Return block tables, reusable tokens and the extra shared prefix, without
        pinning or refreshing any snapshot."""
        layout = self.layout
        limit = min(max_cache_hit_length, len(block_hashes) * layout.hash_block_size)
        if layout.ranges:
            node, shared = self._find(block_hashes, limit)
            if node is not None:
                written = self._num_written(node, shared)
                node, shared = self._find(block_hashes, written, node)
            end = shared
            drafts = self._draft_windows(block_hashes, end, num_request_tokens)
            while isinstance(drafts, int):
                # Every boundary from there on needs the missing block, too.
                node, end = self._find(block_hashes, drafts - 1, node)
                drafts = self._draft_windows(block_hashes, end, num_request_tokens)
            blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
            if node is not None:
                blocks = self.restore(node, layout.kv_group_ids, end)
                for gid, window in drafts.items():
                    blocks[gid] = window
            return tuple(blocks), end, shared - end
        end = round_down(self._shared_end(block_hashes, limit), layout.alignment)
        shared = self._last_fork(block_hashes, end, limit)
        if not layout.kv_group_ids:
            # Only cached attention bounds the positions of snapshots.
            end = round_down(limit, layout.alignment)
        while node := self._last_snapshot(block_hashes, end):
            position = node.position
            end = position - layout.alignment
            if self._num_written(node, position) < position:
                continue
            drafts = self._draft_windows(block_hashes, position, num_request_tokens)
            if isinstance(drafts, int):
                continue
            blocks = self.restore(node, layout.prefix_group_ids)
            for gid, window in drafts.items():
                blocks[gid] = window
            return tuple(blocks), position, max(shared - position, 0)
        return tuple([] for _ in layout.block_sizes), 0, shared

    def _last_snapshot(self, hashes: Sequence[BlockHash], end: int) -> Snapshot | None:
        """The last snapshot of this prefix up to `end` that a request can resume."""
        key, step = self.layout.key, self.layout.alignment
        if end < step or key(hashes, step) not in self.roots:
            return None
        for position in range(round_down(end, step), 0, -step):
            node = self.nodes.get(key(hashes, position))
            if node is not None and node.resumable:
                return node
        return None

    def _num_written(self, node: Snapshot, end: int) -> int:
        """How much of the prefix up to `end` has its HiSparse host pages written."""
        if (gid := self.host_gid) is not None:
            for n in node.chain():
                for i, page in enumerate(n.blocks[gid], n.start[gid]):
                    if page.block_hash is None:
                        end = min(end, i * self.layout.block_sizes[gid])
                        break
        return end

    def _last_fork(self, hashes: Sequence[BlockHash], start: int, end: int) -> int:
        """The last known fork of this prompt in `(start, end]`, or `start`."""
        size = self.layout.hash_block_size
        return max(
            (
                position
                for key, position in self.forks.items()
                if start < position <= end and hashes[position // size - 1] == key
            ),
            default=start,
        )

    def _find(
        self, hashes: Sequence[BlockHash], limit: int, node: Snapshot | None = None
    ) -> tuple[Snapshot | None, int]:
        """Follow a prefix down, from `node` if it is still on it. Return the range
        where its cached part ends, and that end."""
        key, step = self.layout.key, self.layout.alignment

        def differs(node: Snapshot, end: int) -> bool:
            return self._key_at(node, end) != key(hashes, end)

        limit = round_down(limit, step)
        while (
            node is not None
            and node.position
            and (node.position > limit or differs(node, node.position))
        ):
            # Other requests have extended or split it since.
            node = node.parent
        end = node.position if node else 0
        while end < limit and (below := self.nodes.get(key(hashes, end + step))):
            node, first, end = below, end + step, min(below.position, limit)
            if differs(node, end):
                # The first block matches, the last does not.
                ends = range(first, end, step)
                end = ends[bisect_left(ends, True, 1, key=partial(differs, node)) - 1]
        return (node if end else None), end

    def _key_at(self, node: Snapshot, position: int) -> BlockHash:
        # HiSparse's host group comes first and can still lack keys.
        gid = self.layout.kv_group_ids[-1]
        i = position // self.layout.block_sizes[gid] - 1 - node.start[gid]
        name = node.blocks[gid][i].block_hash
        assert name is not None
        return get_block_hash(name)

    def _split(self, node: Snapshot, position: int) -> Snapshot:
        """Return the range that ends at `position`. `node` keeps what follows."""
        if position == node.position:
            return node
        layout = self.layout
        upper = Snapshot(node.key, node.parent, position)
        assert upper.parent is not None
        # It takes the place of `node` there.
        upper.parent.children.pop()
        upper.start, upper.need = node.start, node.need
        upper.resumable = True
        node.key = self._key_at(node, position + layout.alignment)
        node.parent = upper
        node.start = tuple(position // size for size in layout.block_sizes)
        upper.blocks = gc_untrack([])
        for blocks, first, start in zip(node.blocks, node.start, upper.start):
            upper.blocks.append(gc_untrack(blocks[: first - start]))
            del blocks[: first - start]
        upper.children.append(node.key)
        self.nodes[upper.key], self.nodes[node.key] = upper, node
        self.eviction.requeue(node)
        return upper

    def _trim(self, node: Snapshot, end: int, keep_keys: bool = False) -> None:
        """Give up what a range holds after `end`."""
        assert node.parent is not None
        if end <= node.parent.position:
            self._drop(node, keep_keys)
            return
        node.position = end
        stale = {}
        for gid in self.layout.kv_group_ids:
            num_kept = end // self.layout.block_sizes[gid] - node.start[gid]
            stale[gid] = node.blocks[gid][num_kept:]
            del node.blocks[gid][num_kept:]
        self._release(stale, keep_keys)

    def commit_range(
        self,
        request: Request,
        end: int,
        tables: Sequence[list[KVCacheBlock]],
        num_cached: int | None = None,
    ) -> None:
        """Pin the range that has this request's prefix up to `end`, and add what it
        lacks. A running request had cached `num_cached` tokens before."""
        layout, sizes = self.layout, self.layout.block_sizes
        tip = self.tips.get(request)
        last = tip if tip is not None and tip.alive else None
        node, start = self._find(request.block_hashes, end, last)
        if node is not None:
            if num_cached and start == end < node.position:
                # Another request is ahead on this path. Do not cut it at each block.
                return
            node = self._split(node, start)
        if node is not tip:
            self._move_pin(request, node)
        if start >= end:
            return
        new = {
            gid: tables[gid][start // sizes[gid] : end // sizes[gid]]
            for gid in layout.kv_group_ids
        }
        for gid, blocks in new.items():
            if gid == self.host_gid:
                continue
            ends = range(start + sizes[gid], end + 1, sizes[gid])
            # A block that lost its key can only have one for a boundary inside it.
            if any(b.block_hash_num_tokens != e for b, e in zip(blocks, ends)):
                return
        if node is None or node.children:
            key = layout.key(request.block_hashes, start + layout.alignment)
            node = Snapshot(key, node or self._root(request), end)
            node.blocks = gc_untrack([untracked_list() for _ in sizes])
            node.start = tuple(start // size for size in sizes)
            node.need = (0,) * len(sizes)
            node.resumable = True
            self.nodes[key] = node
            self._move_pin(request, node)
        node.position = end
        for gid, blocks in new.items():
            for block in blocks:
                block.cache_ref_cnt += 1
            node.blocks[gid] += blocks

    def _shared_end(self, hashes: Sequence[BlockHash], limit: int) -> int:
        """How much of the prefix one full-attention group has cached. Without any, an
        end of what the first other group has."""
        layout = self.layout
        gid = layout.prefix_group_ids[0]
        size = layout.block_sizes[gid]
        pool = self.pools[gid]

        def missing(end: int) -> bool:
            key = layout.key(hashes, end)
            return pool.get_cached_block_for_group(key, gid) is None

        # Most misses already miss the first block.
        if limit >= size and not missing(size):
            end = size * bisect_left(range(size, limit + 1, size), True, key=missing)
        else:
            end = 0
        # A block can also be cached up to a boundary inside it.
        last = round_down(min(limit, end + size - 1), layout.alignment)
        tails = range(last, end, -layout.alignment)
        return next((tail for tail in tails if not missing(tail)), end)

    def _draft_windows(
        self, hashes: Sequence[BlockHash], position: int, num_request_tokens: int
    ) -> dict[int, list[KVCacheBlock]] | int:
        """The blocks the drafters read before `position`, or where a missing
        one ends."""
        windows = {}
        for gid, group in self.layout.tail_groups.items():
            pool = self.pools[gid]
            start, end = required_blocks(group, position, num_request_tokens)
            window = windows[gid] = [pool.null_block] * start
            for i in range(start, end):
                boundary = (i + 1) * group.block_size
                key = self.layout.key(hashes, boundary)
                block = pool.get_cached_block_for_group(key, gid)
                if block is None:
                    return boundary
                window.append(block)
        return windows

    def restore(
        self, node: Snapshot, gids: Iterable[int], position: int | None = None
    ) -> list[list[KVCacheBlock]]:
        """Collect what a request resuming at `node`, or at `position` inside it,
        needs of the groups in `gids`, which are not of drafters."""
        layout = self.layout
        position = position or node.position
        blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
        for gid in gids:
            first = layout.first_needed(gid, position)
            end = cdiv(position, layout.block_sizes[gid])
            parts = []
            n: Snapshot | None = node
            if gid in layout.kv_group_ids and not layout.sub_block:
                # Each holds what comes after its parent.
                parts = [n.blocks[gid] for n in node.chain()]
                if position < node.position:
                    parts[0] = parts[0][: end - node.start[gid]]
                n = None
            while end > first and n is not None:
                start = n.start[gid]
                if start < end:
                    part = n.blocks[gid]
                    if start < first or len(part) > end - start:
                        part = part[max(first - start, 0) : end - start]
                    parts.append(part)
                    end = start
                n = n.parent
            blocks[gid] = [self.pools[gid].null_block] * first
            blocks[gid] += itertools.chain.from_iterable(reversed(parts))
        return blocks

    def acquire(
        self,
        request: Request,
        num_local_tokens: int,
        num_tokens: int,
        remote_state: bool = False,
        sync_load: bool = False,
        is_load: bool = False,
    ) -> None:
        """Pin the last snapshot of the hit that the scheduler accepted: the first
        `num_local_tokens`, or `num_tokens` with a load. If a connector continues it
        (`is_load`), admission did not count its states, so do not hold them. With
        `remote_state` it brings the recurrent states. A `sync_load` can still fail
        after its blocks are cached."""
        layout = self.layout
        node: Snapshot | None
        if layout.ranges:
            node, end = self._find(request.block_hashes, num_local_tokens)
            node = self._split(node, end) if node else None
        else:
            end = min(num_tokens, len(request.block_hashes) * layout.hash_block_size)
            node = self._last_snapshot(request.block_hashes, end)
        if (
            remote_state
            and layout.kv_group_ids
            and len(layout.pending_group_ids) == len(layout.state_groups)
            and not layout.tail_groups
        ):
            self.remote_state.add(request)
            if num_local_tokens:
                # A transfer can reuse more KV than the last local snapshot.
                key = layout.key(request.block_hashes, num_local_tokens)
                node = self.nodes.get(key, node)
        if sync_load:
            self.pending_loads.add(request.request_id)
            self.loads[request] = request.request_id
        elif node is not None and node.load in self.pending_loads:
            self.loads[request] = node.load
        if node is not None and node.alive:
            if not is_load:
                self._hold_shared_states(request, node)
            self._move_pin(request, node)
            self.resumed[request] = node.position
            children = (self.nodes[key] for key in node.children)
            # At a fork, others are not the next turn of the same conversation.
            if (
                layout.saves_newer_states
                and node.key not in self.forks
                and (
                    node.ends_turn
                    or any(c.prompt_end == node.position for c in children)
                )
            ):
                is_behind = node.ends_turn and node.prompt_end < node.position
                self.num_turns_from[is_behind] += 1
                if sum(self.num_turns_from) >= 64:
                    # Follow the traffic.
                    self.num_turns_from = [n // 2 for n in self.num_turns_from]

    def _hold_shared_states(self, request: Request, node: Snapshot) -> None:
        """Keep the states at a fork allocated while the request runs. It keeps the
        attention KV up to there, which others cannot use without them."""
        # A single other user can be the last turn of the same conversation.
        is_fork = len(node.children) + node.pins > 1 or node.key in self.forks
        if not is_fork or not self.layout.state_groups:
            return
        self.forks[node.key] = node.position
        self.forks.move_to_end(node.key)
        if len(self.forks) > _MAX_KNOWN_FORKS:
            self.forks.popitem(last=False)
        tables = self.restore(node, self.layout.state_groups)
        held = self.held_states.setdefault(request, [])
        for gid in self.layout.state_groups:
            states = trim_null_head(tables[gid])
            self.pools[gid].touch(states)
            held += states

    def release_states(self, request: Request) -> None:
        """Give up the states that the request keeps for others."""
        self.pools[0].free_blocks(self.held_states.pop(request, ()))

    def _is_left_behind(self, node: Snapshot) -> bool:
        """Whether the state at the end of a running prompt can go like that of an
        idle request. The request saves a newer one at its end, so this one only
        serves a next turn that resumes here: the client drops the answer, or the
        answer ends before the next boundary. Per block, it is worth
        P(resumes here) * all blocks up to `node` / blocks of the state
        times as much as an idle conversation of the same length. It stays if that
        is more than `_MIN_STATE_WORTH`."""
        layout = self.layout
        if not (layout.saves_newer_states and node.resumable):
            return False
        num_states = sum(len(node.blocks[gid]) for gid in layout.state_groups)
        num_blocks = num_states + sum(
            node.position // layout.block_sizes[gid] for gid in layout.kv_group_ids
        )
        here, behind = self.num_turns_from
        return here * num_blocks <= _MIN_STATE_WORTH * (here + behind) * num_states

    def _move_pin(self, request: Request, node: Snapshot | None) -> None:
        """Move the request's single pin. Of a pinned node, eviction can only take the
        state."""
        old = self.tips.pop(request, None)
        if node is not None:
            self.tips[request] = node
            node.pins += 1
            node.queued = False
            if self._is_left_behind(node):
                self.eviction.add(node)
        if old is None:
            return
        old.pins -= 1
        if node is None:
            # It or its next turn resumes here, even if others still use the node.
            self.eviction.touch(old)
        if not old.alive or old.pins:
            return
        # A connector can supply the state that a KV-only tail lacks.
        is_tail = request in self.remote_state and not old.children
        if old.resumable or (is_tail and any(old.blocks)):
            # If the request left it behind before, it keeps its age.
            if node is None or not old.queued:
                self.eviction.add(old)
            if node is not None:
                # It is further down the same path, so `old` goes first.
                self.eviction.touch(node)
        else:
            self._drop(old)

    def _pending_load(self, request: Request) -> str | None:
        """The load that the request depends on, if it can still fail."""
        load = self.loads.get(request)
        return load if load in self.pending_loads else None

    def committed_length(self, request: Request) -> int:
        """How far the request has committed. A lost snapshot still counts."""
        node = self.tips.get(request)
        return node.position if node is not None else 0

    def commit(
        self,
        request: Request,
        position: int,
        tables: Sequence[list[KVCacheBlock]],
        states: Mapping[int, KVCacheBlock] | None = None,
        *,
        kv_only: bool = False,
    ) -> int:
        """Advance this request to the snapshot ending at `position`. A KV-only
        tail does not advance the pin. Return the next position worth trying."""
        parent = self.tips.get(request)
        if parent is not None and not parent.alive:
            # It lost blocks that others computed. Go on with the request's own.
            parent = self._last_snapshot(request.block_hashes, position - 1)
        layout = self.layout
        key = layout.key(request.block_hashes, position)
        node = self.nodes.get(key)
        if node is None or not (node.resumable or kv_only):
            if node is not None:
                parent = node.parent
            found = self._collect(request, position, parent, tables, states, kv_only)
            if isinstance(found, int):
                return found
            if node is None:
                parent = parent or self._root(request)
                node = self.nodes[key] = Snapshot(key, parent, position)
                self.eviction.requeue(parent)
            old = node.blocks
            blocks, start, need = found
            node.load = self._pending_load(request)
            inherits = position <= request.shared_prefix_boundary and not (
                old or kv_only or node.load
            )
            if old and node.load:
                # Snapshots below use these blocks, and the new ones can still go.
                for gid in layout.prefix_group_ids:
                    for i, mine in enumerate(old[gid], node.start[gid] - start[gid]):
                        if i >= 0:
                            blocks[gid][i] = mine
            node.blocks = gc_untrack(blocks)
            # The GC stops tracking tuples of numbers by itself.
            node.start, node.need = tuple(start), tuple(need)
            node.resumable = not kv_only
            assert parent is not None
            for gid, group in enumerate(blocks):
                if group:
                    pool = self.pools[gid]
                    idle = [b for b in group if not (b.ref_cnt or b.cache_ref_cnt)]
                    pool.touch(idle)
                    for block in gc_untrack(group):
                        block.cache_ref_cnt += 1
                    pool.free_blocks(idle)
            self._release(dict(enumerate(old)))
            if inherits:
                self._inherit(node, parent)
            if not parent.resumable:
                # It can have less to keep now.
                self._drop(parent)
            if layout.sub_block and not kv_only:
                for gid in layout.kv_group_ids:
                    size = layout.block_sizes[gid]
                    if position % size:
                        self.pools[gid].cache_partial_block(
                            request, node.blocks[gid][-1], position, gid, size
                        )
        if not kv_only:
            if position == request.shared_prefix_boundary:
                self._hold_shared_states(request, node)
            self._move_pin(request, node)
        elif not node.children and not node.pins:
            self.eviction.add(node)
        return position

    def _root(self, request: Request) -> Snapshot:
        layout = self.layout
        key = layout.key(request.block_hashes, layout.alignment)
        if (root := self.roots.get(key)) is None:
            root = self.roots[key] = Snapshot(key, None, 0)
            root.blocks = [[] for _ in layout.block_sizes]
            root.start = root.need = (0,) * len(layout.block_sizes)
            root.resumable = True
            root.pins = 1
        return root

    def _inherit(self, node: Snapshot, parent: Snapshot) -> None:
        """Move the children of `parent` that continue the path of `node` below it."""
        if not self.layout.kv_group_ids:
            return
        gid = self.layout.kv_group_ids[0]
        last = cdiv(node.position, self.layout.block_sizes[gid]) - 1
        name = make_block_hash_with_group_id(node.key, gid)
        for key in parent.children[:-1]:
            child = self.nodes[key]
            i = last - child.start[gid]
            if (
                child.position <= node.position
                or not 0 <= i < len(child.blocks[gid])
                or name not in self.pools[gid].block_keys(child.blocks[gid][i])
            ):
                continue
            parent.children.remove(key)
            node.children.append(key)
            child.parent = node
            start, need = list(child.start), list(child.need)
            for g in self.layout.prefix_group_ids:
                end = node.position // self.layout.block_sizes[g]
                need[g] = min(need[g], start[g])
                if (num_shared := end - start[g]) > 0:
                    stale = child.blocks[g][:num_shared]
                    del child.blocks[g][:num_shared]
                    start[g] = end
                    self._release({g: stale})
            child.start, child.need = tuple(start), tuple(need)
            if not (child.resumable or child.children or any(child.blocks)):
                self._drop(child)

    def _collect(
        self,
        request: Request,
        position: int,
        parent: Snapshot | None,
        tables: Sequence[list[KVCacheBlock]],
        states: Mapping[int, KVCacheBlock] | None,
        kv_only: bool,
    ) -> tuple[list[list[KVCacheBlock]], list[int], list[int]] | int:
        """Find the blocks a snapshot at `position` adds to `parent`: the
        request's own, or a copy another snapshot holds. If one is missing,
        return the next position worth trying."""
        layout = self.layout
        blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
        share = layout.sub_block and not self._pending_load(request)
        starts = [0] * len(layout.block_sizes)
        if kv_only:
            for gid in layout.state_groups:
                # It needs none.
                starts[gid] = position
        need = starts.copy()
        # Windows first: they are the ones that can be missing.
        state_groups = () if kv_only else layout.state_groups
        for gid in (*state_groups, *layout.kv_group_ids):
            size = layout.block_sizes[gid]
            start = 0
            if gid in layout.state_groups:
                start = layout.first_needed(gid, position)
            need[gid] = start
            if parent is not None and start < (end := parent.position // size):
                if start < min(parent.need[gid], parent.start[gid]):
                    # The parent's chain lacks some, so hold the whole window.
                    need[gid] = end
                else:
                    start = end
            starts[gid] = start
            pool = self.pools[gid]
            table = tables[gid]
            state = states.get(gid) if states else None
            for i in range(cdiv(position, size) - 1, start - 1, -1):
                end = (i + 1) * size
                block = state or (table[i] if i < len(table) else pool.null_block)
                if end > position:
                    # A running request goes on writing its own state.
                    found = state is not None or (
                        gid in layout.kv_group_ids and not block.is_null
                    )
                else:
                    found = block.block_hash_num_tokens == end
                    # Prefixes can also differ from where snapshots can be. No
                    # snapshot then ends at the shared part, so share its blocks.
                    if not found or (share and not block.cache_ref_cnt):
                        key = make_block_hash_with_group_id(
                            layout.key(request.block_hashes, end), gid
                        )
                        copies = pool.cached_block_hash_to_block
                        held = copies.get_held_block(key)
                        if held is None and not found and gid in layout.kv_group_ids:
                            # With HiSparse, another request can publish it first.
                            held = copies.get_one_block(key)
                        if held is not None:
                            found, block = True, held
                    if gid == self.host_gid and not block.is_null:
                        found = True
                if not found:
                    # Later windows start after the missing block.
                    return end + layout.window_reach.get(gid, sys.maxsize)
                blocks[gid].append(block)
            blocks[gid].reverse()
        return blocks, starts, need

    def _windows_from(self, position: int) -> int:
        """Where the windows read at `position` start. A recurrent state always
        serves the whole prefix."""
        layout = self.layout
        if layout.pending_group_ids:
            return 0
        starts = (
            layout.first_needed(gid, position) * layout.block_sizes[gid]
            for gid in layout.state_groups
        )
        return min(starts, default=0)

    def finish_request(self, request: Request, completed_turn: bool = False) -> None:
        """Drop the request pin. Only completed turns affect retention."""
        tip = self.tips.get(request)
        self._move_pin(request, None)
        self.loads.pop(request, None)
        self.release_states(request)
        resumed = self.resumed.pop(request, 0)
        is_remote = request in self.remote_state
        self.remote_state.discard(request)
        if tip is None or not tip.alive:
            return
        reads_from, branch_from = map(self._windows_from, (tip.position, resumed))
        for node in tip.chain():
            num_branches = len(node.children)
            # Its branches no longer need the window of an old fork. Only new ones
            # do, and those come if this is not one of the first two.
            if num_branches > 1 and (
                node.position > reads_from
                or (num_branches > 2 and node.position > branch_from)
            ):
                # Others share it, so what this request added goes first.
                self.eviction.touch(node)
        if (
            tip.parent is not None
            and tip.position == request.num_prompt_tokens
            and not self.layout.pending_group_ids
        ):
            # The same prompt again recomputes its last token, so it resumes from
            # the parent. Evict the tip first.
            self.eviction.touch(tip.parent)
        if completed_turn:
            step = self.layout.alignment
            tip.prompt_end = round_down(request.num_prompt_tokens, step)
            self.eviction.finish_turn(tip, resumed, is_remote)

    def emit_hit_events(
        self, request: Request, tables: Sequence[Sequence[KVCacheBlock]], length: int
    ) -> None:
        """Report the blocks that `request` holds of a hit."""
        for gid in self.layout.cacheable_group_ids:
            pool, blocks = self.pools[gid], tables[gid]
            size = self.layout.block_sizes[gid]
            # The hit can skip the head of a window and end inside a block.
            first = null_head_len(blocks)
            full, tail = divmod(length, size)
            if (num_full := min(full, len(blocks)) - first) > 0:
                pool.emit_cached_block_events(request, num_full, size, gid, first)
            if tail and first <= full < len(blocks):
                # A longer physical block need not have a key at this boundary.
                idx = length // pool.hash_block_size - 1
                key = make_block_hash_with_group_id(request.block_hashes[idx], gid)
                block_id = blocks[full].block_id
                if pool.cached_block_hash_to_block.contain(key, block_id):
                    pool.emit_cached_block_events(
                        request, 1, pool.hash_block_size, gid, start_block=idx
                    )

    def make_room(self, pool: BlockPool, num_blocks: int) -> None:
        """Evict until `pool` can allocate `num_blocks`."""
        while (short := num_blocks - pool.free_block_queue.num_free_blocks) > 0:
            self.evict(pool, short)

    def evict(self, pool: BlockPool, num_blocks: int) -> None:
        """Evict the next snapshot that frees blocks of `pool`, or the drafter blocks
        used before it."""
        # With several pools, a snapshot frees more than `pool` needs.
        keep_keys = len(self.pool_gids) > 1
        gids = self.pool_gids[pool]
        node = self.eviction.select(pool, self._blocks_in_use)
        last_use = sys.maxsize if node is None else node.last_use
        if node is not None and self.layout.ranges:
            # Its end goes first. Drafter blocks there are of no use without it.
            ends = (node.blocks[gid][-1].idle_since for gid in self.layout.kv_group_ids)
            last_use = max(last_use, *ends)
        if self._evict_drafts(pool, num_blocks, last_use):
            return
        if node is not None:
            if self.layout.ranges:
                step, sizes = self.layout.alignment, self.layout.block_sizes
                num_per_step = sum(step // sizes[g] for g in gids if node.blocks[g])
                num_steps = cdiv(num_blocks, num_per_step)
                self._trim(node, node.position - num_steps * step)
            else:
                self._drop(node, keep_keys)
            return
        # Requests pin the rest. Give up those with the oldest idle blocks.
        oldest = itertools.islice(pool.iter_cached_idle_blocks(), num_blocks)
        lost = {block.block_id for block in oldest}
        assert lost, "idle blocks out of sync with the cache's holds"
        self.invalidate(pool, lost, keep_keys)

    def _blocks_in_use(
        self, node: Snapshot, pool: BlockPool
    ) -> list[KVCacheBlock] | None:
        """None if idle blocks of `pool` go with `node`, maybe only once older
        snapshots go, too. Else the blocks to wait for, none if the snapshots below
        need all. Requests use a prefix from its start and leave a window from there,
        so if any block of a range is idle, the first or the last one is."""
        in_use: list[KVCacheBlock] = []
        for gid in self.pool_gids[pool]:
            blocks, first = node.blocks[gid], node.start[gid]
            stop = first + len(blocks)
            num_full = node.position // self.layout.block_sizes[gid]
            max_holds = sys.maxsize
            if node.children and stop > num_full:
                # They never need its partial tail, but can hold the block, too.
                first, max_holds = stop - 1, 1
            elif node.children:
                if gid not in self.layout.state_groups:
                    continue  # They inherit its attention KV.
                first = min(node.need[gid], first)
                stop = num_full
                for key in node.children:
                    stop = min(stop, self.nodes[key].need[gid])
                    if stop <= first:
                        break  # Mostly the first one needs all of it.
            for i in (stop - 1, first) if first < stop else ():
                holder = node
                while holder.start[gid] > i and holder.parent is not None:
                    holder = holder.parent
                block = holder.blocks[gid][i - holder.start[gid]]
                if not block.ref_cnt and block.cache_ref_cnt <= max_holds:
                    return None
                in_use.append(block)
        return in_use

    def note_idle(self, pool: BlockPool, blocks: list[KVCacheBlock]) -> None:
        """Remember when `blocks` went idle, in this order."""
        self.eviction.wake(pool, blocks)
        if not self.layout.tail_groups:
            return
        drafts = self.idle_drafts[pool]
        for block in blocks:
            block.idle_since = next(self.clock)
            assert block.block_hash is not None
            if get_group_id(block.block_hash) in self.layout.tail_groups:
                drafts[block.block_id] = block.idle_since
                drafts.move_to_end(block.block_id)

    def _evict_drafts(self, pool: BlockPool, num_blocks: int, last_use: int) -> bool:
        """Free up to `num_blocks` drafter blocks that went idle before `last_use`."""
        drafts = self.idle_drafts[pool]
        if not drafts:
            return False
        older: list[KVCacheBlock] = []
        while drafts and len(older) < num_blocks:
            block_id, since = next(iter(drafts.items()))
            if since > last_use:
                break
            del drafts[block_id]
            block = pool.blocks[block_id]
            if block.idle_since == since and block.cache_ref_cnt and not block.ref_cnt:
                older.append(block)
        self._release({self.pool_gids[pool][0]: older})
        return bool(older)

    def _release(
        self, blocks: dict[int, list[KVCacheBlock]], keep_keys: bool = False
    ) -> None:
        """Return idle blocks of each group to its pool. Requests keep the active
        ones. With `keep_keys`, the blocks stay cached until reused."""
        idle: dict[BlockPool, list[KVCacheBlock]] = {}
        # States go first, and a prefix from its end, or what is left is no use.
        for gid in reversed(blocks):
            released = idle.setdefault(self.pools[gid], [])
            self.eviction.wake(self.pools[gid], blocks[gid])
            for block in reversed(blocks[gid]):
                assert block.cache_ref_cnt > 0
                block.cache_ref_cnt -= 1
                if not block.cache_ref_cnt and not block.ref_cnt:
                    released.append(block)
        for pool, released in idle.items():
            pool.release_cache_held(released, keep_keys)

    def _drop(
        self,
        node: Snapshot,
        keep_keys: bool = False,
        dropped_next: Container[Snapshot] = (),
    ) -> None:
        """Stop resuming at `node`. Its only child takes over what it still
        needs. Without a child nothing needs it, unless a request extends it."""
        while node.position:
            node.queued = False
            old_need = node.need
            unused = not node.children and not node.pins
            spare = node.blocks
            if not unused:
                # The first block index that the snapshots below need, per group.
                needs = (self.nodes[key].need for key in node.children)
                needed = [*map(min, zip(self.layout.no_need, *needs))]
                start, need = list(node.start), list(old_need)
                spare = []
                for gid, blocks in enumerate(node.blocks):
                    # They never need its partial tail.
                    size = self.layout.block_sizes[gid]
                    stop = max(node.position // size - start[gid], 0)
                    first = min(max(needed[gid] - start[gid], 0), stop)
                    spare.append(blocks[:first] + blocks[stop:])
                    del blocks[stop:], blocks[:first]
                    start[gid] += first
                    end = start[gid] + len(blocks)
                    need[gid] = max(need[gid], min(needed[gid], end))
                node.start, node.need = tuple(start), tuple(need)
            node.resumable = False
            parent = node.parent
            assert parent is not None
            if len(node.children) < 2 and not node.pins:
                node.alive = False
                del self.nodes[node.key]
                parent.children.remove(node.key)
                for key in node.children:
                    self._absorb(self.nodes[key], node)
                if not (parent.position or parent.children):
                    del self.roots[parent.key]
            groups = self.layout.prefix_group_ids
            self._release({g: spare[g] for g in groups if spare[g]}, keep_keys)
            if parent in dropped_next:
                # Until then, do not go through its other children for each one that
                # goes.
                return
            if parent.resumable:
                self.eviction.requeue(parent)
                return
            if len(parent.children) > 1 and all(
                old_need[gid] > min(parent.need[gid], parent.start[gid])
                for gid in self.layout.state_groups
            ):
                # Another child needs all that it keeps.
                return
            # What it kept for `node` can be spare now.
            node = parent

    def _absorb(self, node: Snapshot, parent: Snapshot) -> None:
        """Let `node` take over its parent, which only it needs."""
        start = list(node.start)
        for gid, blocks in enumerate(parent.blocks):
            if blocks:
                start[gid] = parent.start[gid]
                blocks += node.blocks[gid]
                node.blocks[gid] = blocks
        node.start = tuple(start)
        node.need = tuple(map(max, parent.need, node.need))
        assert parent.parent is not None
        node.parent = parent.parent
        node.parent.children.append(node.key)
        self.eviction.requeue(node)

    def rehome(self, block: KVCacheBlock, copy: KVCacheBlock) -> None:
        """Move the cache holds to a copy. The request keeps the source."""
        assert block.ref_cnt and block.block_hash is not None
        gid = get_group_id(block.block_hash)
        for key in self.pools[gid].block_keys(block):
            node = self.nodes.get(get_block_hash(key))
            if node is not None and node.blocks[gid] and node.blocks[gid][-1] is block:
                node.blocks[gid][-1] = copy
                copy.cache_ref_cnt += 1
                block.cache_ref_cnt -= 1
        assert not block.cache_ref_cnt
        self.eviction.wake(self.pools[gid], [block])
        self._move_hold(block, copy)

    def _move_hold(self, old: KVCacheBlock, new: KVCacheBlock) -> None:
        """Let requests that keep the state `old` for others keep `new` instead."""
        for states in self.held_states.values():
            for i, state in enumerate(states):
                if state is old:
                    states[i] = new
                    self.pools[0].touch([new])
                    self.pools[0].free_blocks([old])

    def invalidate(
        self, pool: BlockPool, lost: Set[int], keep_keys: bool = False
    ) -> None:
        """Drop what needs a lost block of `pool`, given the block IDs. Only this
        needs to find owners, so scan for them once. The other blocks can stay
        cached without a snapshot."""
        layout = self.layout
        broken: dict[Snapshot, None] = {}
        # Lost their attention KV, as did all below them.
        dead: set[Snapshot] = set()
        gids = self.pool_gids[pool]
        num_left = sum(pool.blocks[block_id].cache_ref_cnt for block_id in lost)
        for node in self.nodes.values():
            if not num_left:
                break
            for gid in gids:
                blocks = node.blocks[gid]
                found = [i for i, b in enumerate(blocks) if b.block_id in lost]
                if not found:
                    continue
                num_left -= len(found)
                first, size = node.start[gid], layout.block_sizes[gid]
                end = node.position // size
                # Snapshots below inherit complete blocks only.
                last = max((first + i for i in found if first + i < end), default=-1)
                users = [node]
                if layout.ranges:
                    kept = round_down((first + found[0]) * size, layout.alignment)
                    assert node.parent is not None
                    if kept > node.parent.position:
                        # What comes before the first lost block stays.
                        self._trim(node, kept, keep_keys)
                        users = [self.nodes[key] for key in node.children]
                for user in users:
                    if user in dead:
                        continue
                    if last >= 0 and gid in layout.kv_group_ids:
                        # No request can extend it any more.
                        user.pins = 0
                        dead.add(user)
                    children = map(self.nodes.__getitem__, user.children)
                    users += [c for c in children if c.need[gid] <= last]
                broken.update(dict.fromkeys(users))
        for node in sorted(broken, key=lambda n: n.position, reverse=True):
            self._drop(node, keep_keys, dropped_next=broken)
        # No snapshot held the drafter blocks among them.
        drafts = [pool.blocks[i] for i in lost if pool.blocks[i].cache_ref_cnt]
        self._release({gids[0]: drafts}, keep_keys)

    def clear(self) -> None:
        for node in self.nodes.values():
            node.alive = False
        by_request = (self.tips, self.resumed, self.loads)
        shared = (self.nodes, self.roots, self.idle_drafts, self.pending_loads)
        for entries in (*shared, *by_request, self.eviction):
            entries.clear()
