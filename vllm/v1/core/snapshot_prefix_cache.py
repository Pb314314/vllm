# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching (`--prefix-caching-mode snapshot`).

A snapshot at position `p` is a prefix the engine can resume from: for each
group, the blocks of `[skipped(p), p)`, where `skipped` is the group manager's
`get_num_skipped_tokens`. A prefix group (full attention: nothing skipped)
needs all of `[0, p)`; a window group (sliding window, chunked local, Mamba
state) needs only its window ending at `p`. The index keeps one node per
snapshot, holding the prefix blocks it adds to its parent and its windows.
It matches a request against its own snapshot ids (hint first, then deeper)
and evicts by snapshot: LRU over nodes, leaves first. Nodes hold no
block references; idle snapshot blocks stay free at `ref_cnt == 0`, and a
victim's blocks are uncached and moved to the head of the free queue right
before the pool hands blocks out.

Invariant: a live node implies that every block of its chain is cached, so
a hit at `p` covers all of `[0, p)`. Every loss the index did not choose (the
pool's fallback pop, connector evictions, rollbacks) reaches `on_uncached`,
which repairs the node from another cached copy or drops it and its subtree.
"""

import itertools
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

from vllm.logger import init_logger
from vllm.utils.math_utils import round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    partial_hash_hits_enabled,
    resolve_block_hashes,
)
from vllm.v1.core.prefix_snapshot import SnapshotResume, snapshot_resume
from vllm.v1.core.single_type_kv_cache_manager import _FALLBACK_TIP, MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


class SnapshotNode:
    __slots__ = (
        "key",
        "parent",
        "position",
        "blocks",
        "state",
        "children",
        "pins",
        "alive",
        "last_use",
    )

    def __init__(
        self,
        key: BlockHash,
        parent: "SnapshotNode | None",
        position: int,
        blocks: tuple[list[KVCacheBlock], ...],
        state: list[KVCacheBlock] | None,
    ) -> None:
        # The request's block hash ending at `position`.
        self.key = key
        self.parent = parent
        self.position = position
        # Per KV cache group, the blocks covering `(parent.position, position]`;
        # empty for window and scratch groups.
        self.blocks = blocks
        # Hybrid: the window blocks ending at `position` of every window group,
        # concatenated in group order (one block per Mamba group). Windows of
        # nearby snapshots may share blocks.
        self.state = state
        self.children: list[SnapshotNode] = []
        # Running requests whose tip is this node.
        self.pins = 0
        self.alive = True
        # Clock value of the last touch: a full-attention release through
        # it, or its unpin.
        self.last_use = 0

    def chain(self) -> list["SnapshotNode"]:
        """The nodes from the root to this one."""
        nodes: list[SnapshotNode] = []
        node: SnapshotNode | None = self
        while node is not None:
            nodes.append(node)
            node = node.parent
        return nodes[::-1]

    def all_blocks(self) -> Iterator[KVCacheBlock]:
        for blocks in self.blocks:
            yield from blocks
        if self.state is not None:
            yield from self.state


class _ReqState:
    __slots__ = ("tip", "committing", "num_hit")

    def __init__(
        self, tip: SnapshotNode | None, committing: bool, num_hit: int = 0
    ) -> None:
        # The request's deepest snapshot, pinned while the request runs.
        self.tip = tip
        # False once the request can no longer extend its chain.
        self.committing = committing
        # Tokens of the request's local prefix-cache hit.
        self.num_hit = num_hit


def _queued(block: KVCacheBlock) -> bool:
    return block.ref_cnt == 0 and block.prev_free_block is not None


class SnapshotIndex:
    """Snapshot nodes over the blocks of one `BlockPool`."""

    def __init__(
        self,
        block_pool: BlockPool,
        block_sizes: Sequence[int],
        kv_group_ids: Sequence[int],
        state_group_ids: Sequence[int],
        granularity: int,
        resume: SnapshotResume,
        skipped: Mapping[int, Callable[[int], int]] | None = None,
        pending_group_ids: Sequence[int] | None = None,
    ) -> None:
        self.pool = block_pool
        self.block_sizes = tuple(block_sizes)
        self.kv_group_ids = tuple(kv_group_ids)
        # Window groups, in the order of `SnapshotNode.state`.
        self.state_group_ids = tuple(state_group_ids)
        self.cacheable_group_ids = tuple(sorted((*kv_group_ids, *state_group_ids)))
        # `state`: resumable only where every window group has its window.
        self.hybrid = resume == "state"
        assert self.hybrid == bool(state_group_ids)
        # Per window group, the tokens before its window at a position (the
        # manager's `get_num_skipped_tokens`); a state group by default.
        self.skipped: dict[int, Callable[[int], int]] = {
            gid: (lambda p: p - 1) for gid in state_group_ids
        }
        if skipped is not None:
            self.skipped.update(skipped)
        # Window groups whose window is a state block the pool hashes at a
        # position (Mamba: possibly a block outside the request's table).
        self.pending_group_ids = tuple(
            state_group_ids if pending_group_ids is None else pending_group_ids
        )
        self.g = granularity
        self.hash_block_size = block_pool.hash_block_size
        self.nodes: dict[BlockHash, SnapshotNode] = {}
        # block_id -> [(node, group id)] for every block live nodes hold: one
        # entry for a prefix or state block, several for a shared window block.
        self.owner: dict[int, list[tuple[SnapshotNode, int]]] = {}
        # Eviction candidates, least recently used first (by `last_use`).
        self.lru: OrderedDict[SnapshotNode, None] = OrderedDict()
        # Hybrid: superseded candidates, evicted before `lru` in FIFO order.
        self.deprioritized: OrderedDict[SnapshotNode, None] = OrderedDict()
        # Hybrid tip chains by key, as `MambaManager._tips`.
        self.tips: dict[BlockHash, BlockHash | None] = {}
        self.clock = 0
        self.reqs: dict[str, _ReqState] = {}
        # (group id, block, position, hash) of pending-group blocks hashed since
        # the last commit, filled by `SnapshotBlockPool._insert_block_hash`.
        self.pending_states: list[
            tuple[int, KVCacheBlock, int, BlockHashWithGroupId]
        ] = []
        # Changes to the set of resumable snapshot keys, for routers that pull
        # them (`keys_since`): (version, added, key), bounded.
        self.version = 0
        self.changes: deque[tuple[int, bool, BlockHash]] = deque(
            maxlen=2 * block_pool.num_gpu_blocks + 1024
        )
        # Versions up to here are no longer in `changes`.
        self.changes_floor = 0

    def _key(self, block_hashes: Sequence[BlockHash], position: int) -> BlockHash:
        return block_hashes[position // self.hash_block_size - 1]

    def window_len(self, gid: int, position: int) -> int:
        """Blocks of window group `gid` a snapshot at `position` holds."""
        bs = self.block_sizes[gid]
        return position // bs - self.skipped[gid](position) // bs

    def windows(self, node: SnapshotNode) -> dict[int, list[KVCacheBlock]]:
        """`node.state` split by window group."""
        assert node.state is not None
        out: dict[int, list[KVCacheBlock]] = {}
        i = 0
        for gid in self.state_group_ids:
            n = self.window_len(gid, node.position)
            out[gid] = node.state[i : i + n]
            i += n
        return out

    def _own(self, node: SnapshotNode, gid: int, block: KVCacheBlock) -> None:
        self.owner.setdefault(block.block_id, []).append((node, gid))

    def _disown(self, node: SnapshotNode, block: KVCacheBlock) -> bool:
        """Drop `node`'s claims on `block`; True if no node holds it now."""
        entries = self.owner.get(block.block_id)
        if entries is None:
            return True
        entries[:] = [e for e in entries if e[0] is not node]
        if entries:
            return False
        del self.owner[block.block_id]
        return True

    def eligible(self, node: SnapshotNode) -> bool:
        if not node.alive or node.pins:
            return False
        return node.state is not None if self.hybrid else not node.children

    def _resumable(self, node: SnapshotNode | None) -> bool:
        return node is not None and (not self.hybrid or node.state is not None)

    def _log(self, node: SnapshotNode, added: bool) -> None:
        if len(self.changes) == self.changes.maxlen:
            self.changes_floor = self.changes[0][0]
        self.version += 1
        self.changes.append((self.version, added, node.key))

    def keys_since(self, since: int) -> dict:
        """The resumable snapshot keys (hex block hashes) added and removed
        after version `since`; all of them (`full`) if `since` is negative or
        older than the change log."""
        if since < 0 or since < self.changes_floor or since > self.version:
            added = [
                bytes(n.key).hex() for n in self.nodes.values() if self._resumable(n)
            ]
            return {
                "version": self.version,
                "full": True,
                "added": added,
                "removed": [],
            }
        last: dict[BlockHash, bool] = {}
        for version, was_added, key in reversed(self.changes):
            if version <= since:
                break
            last.setdefault(key, was_added)
        return {
            "version": self.version,
            "full": False,
            "added": [bytes(k).hex() for k, a in last.items() if a],
            "removed": [bytes(k).hex() for k, a in last.items() if not a],
        }

    # Match.

    def match(
        self, block_hashes: Sequence[BlockHash], max_length: int, hint: int
    ) -> tuple[SnapshotNode | None, str | None]:
        """The deepest resumable snapshot on the request's path, at most
        `max_length` tokens, and how the hint was used (None without one)."""
        g = self.g
        top = min(max_length, len(block_hashes) * self.hash_block_size) // g

        def ok(k: int) -> SnapshotNode | None:
            node = self.nodes.get(self._key(block_hashes, k * g))
            return node if self._resumable(node) else None

        lo, best, used = 0, None, None
        h = hint // g
        if 0 < h <= top:
            node = self.nodes.get(self._key(block_hashes, h * g))
            used = "resolved"
            # As the Mooncake master: a hinted snapshot that lost its state
            # walks back to the nearest ancestor with a state.
            while node is not None and not self._resumable(node):
                node, used = node.parent, "walked"
            if node is None:
                used = "fallback"
            else:
                lo, best = node.position // g, node
        start = lo
        if not self.hybrid:
            # Downward-closed along the path: gallop, then bisect.
            step = 1
            while lo + step <= top and (node := ok(lo + step)) is not None:
                lo, best, step = lo + step, node, step * 2
            hi = min(lo + step - 1, top)
            while lo < hi:
                mid = lo + (hi - lo + 1) // 2
                if (node := ok(mid)) is not None:
                    lo, best = mid, node
                else:
                    hi = mid - 1
        else:
            # States are sparse: top-down, first hit wins.
            for k in range(top, lo, -1):
                if (node := ok(k)) is not None:
                    lo, best = k, node
                    break
        if used in ("resolved", "walked") and lo > start:
            used = "deeper"
        return best, used

    # Pin and commit.

    def pin_hit(
        self,
        request_id: str,
        hit: Sequence[Sequence[KVCacheBlock]],
        position: int,
    ) -> None:
        """Pin the node a new request's local hit (`hit`, per group) ends at."""
        node = self._hit_node(hit, position)
        if node is None:
            # A hybrid hit truncated below its windows: nothing to extend.
            logger.debug("Snapshot hit of %s truncated; not committing", request_id)
            self.reqs[request_id] = _ReqState(None, False, position)
            return
        rs = self.reqs[request_id] = _ReqState(None, True, position)
        self._move_pin(rs, node)

    def _hit_node(
        self, hit: Sequence[Sequence[KVCacheBlock]], position: int
    ) -> SnapshotNode | None:
        """The resumable node at `position` whose windows `hit` carries."""
        prefix = hit[self.kv_group_ids[0]]
        if not prefix or prefix[-1].block_hash is None:
            return None
        node = self.nodes.get(get_block_hash(prefix[-1].block_hash))
        if node is None or node.position != position or not self._resumable(node):
            return None
        for gid in self.state_group_ids:
            n = self.window_len(gid, position)
            window = hit[gid][len(hit[gid]) - n :] if n else []
            if len(window) != n or any(b.is_null for b in window):
                return None
            if n and window[-1].block_hash != make_block_hash_with_group_id(
                node.key, gid
            ):
                return None
        return node

    def _move_pin(self, rs: _ReqState, node: SnapshotNode) -> None:
        old = rs.tip
        if old is node:
            return
        node.pins += 1
        self._pop_candidate(node)
        rs.tip = node
        if old is not None:
            self._unpin(old)

    def _pop_candidate(self, node: SnapshotNode) -> None:
        self.lru.pop(node, None)
        self.deprioritized.pop(node, None)

    def _touch(self, node: SnapshotNode) -> None:
        self.clock += 1
        node.last_use = self.clock
        if node in self.lru:
            self.lru.move_to_end(node)

    def _unpin(self, node: SnapshotNode) -> None:
        node.pins -= 1
        if not node.alive or node.pins:
            return
        if self.eligible(node):
            self._touch(node)
            self.lru[node] = None
        elif self.hybrid and node.state is None and not node.children:
            self._remove(node)

    def _take_states(
        self, request: Request
    ) -> dict[tuple[int, int], list[KVCacheBlock]]:
        """This request's pending-group blocks hashed since the last commit,
        as windows by (group id, position). Others are uncached unless a node
        holds them."""
        states: dict[tuple[int, int], list[KVCacheBlock]] = {}
        num_hashed = len(request.block_hashes) * self.hash_block_size
        for gid, block, pos, key in self.pending_states:
            if block.block_hash != key:
                # Uncached (and maybe reused) since it was hashed.
                continue
            if (
                pos % self.g == 0
                and 0 < pos <= num_hashed
                and key
                == make_block_hash_with_group_id(
                    self._key(request.block_hashes, pos), gid
                )
            ):
                states[(gid, pos)] = [block]
            elif block.block_id not in self.owner:
                self.pool._maybe_evict_cached_block(block)
        self.pending_states.clear()
        return states

    def _table_window(
        self,
        request: Request,
        tables: Sequence[Sequence[KVCacheBlock]],
        gid: int,
        position: int,
    ) -> list[KVCacheBlock] | None:
        """The request's blocks of window group `gid` ending at `position`, if
        every one is hashed at its place."""
        bs = self.block_sizes[gid]
        start = self.skipped[gid](position) // bs
        end = position // bs
        if end > len(tables[gid]):
            return None
        window = list(tables[gid][start:end])
        for i, block in enumerate(window, start):
            if block.is_null or block.block_hash != make_block_hash_with_group_id(
                self._key(request.block_hashes, (i + 1) * bs), gid
            ):
                return None
        return window

    def _windows_at(
        self,
        request: Request,
        tables: Sequence[Sequence[KVCacheBlock]],
        states: dict[tuple[int, int], list[KVCacheBlock]],
        position: int,
    ) -> list[KVCacheBlock] | None:
        """Every window group's window at `position`, concatenated, or None if
        one is missing."""
        out: list[KVCacheBlock] = []
        for gid in self.state_group_ids:
            if gid in self.pending_group_ids:
                window = states.get((gid, position))
            else:
                window = self._table_window(request, tables, gid, position)
            if window is None:
                return None
            out.extend(window)
        return out

    def commit(
        self,
        request: Request,
        tables: Sequence[Sequence[KVCacheBlock]],
        num_cached_tokens: int,
    ) -> None:
        """Add the snapshots the request has hashed beyond its tip.

        Args:
            request: The request.
            tables: The request's block table of each KV cache group.
            num_cached_tokens: The prefix every KV group has hashed.

        """
        rs = self.reqs.get(request.request_id)
        if rs is None:
            rs = self.reqs[request.request_id] = _ReqState(None, True)
        states = self._take_states(request)
        windows: dict[int, list[KVCacheBlock]] = {}
        if rs.tip is not None and not rs.tip.alive:
            rs.committing = False
        pos0 = rs.tip.position if rs.tip is not None else 0
        g = self.g
        if not rs.committing:
            positions: Sequence[int] = ()
        elif not self.hybrid:
            positions = range(pos0 + g, round_down(num_cached_tokens, g) + 1, g)
        else:
            if self.pending_group_ids:
                first = self.pending_group_ids[0]
                candidates: Iterator[int] = iter(
                    sorted(p for gid, p in states if gid == first and p > pos0)
                )
            else:
                candidates = iter(
                    range(pos0 + g, round_down(num_cached_tokens, g) + 1, g)
                )
            for p in candidates:
                window = self._windows_at(request, tables, states, p)
                if window is not None:
                    windows[p] = window
            positions = list(windows)
        for p in positions:
            key = self._key(request.block_hashes, p)
            node = self.nodes.get(key)
            if node is None:
                node = self._new_node(rs.tip, pos0, p, key, tables, windows.get(p))
                if node is None:
                    rs.committing = False
                    logger.debug("Snapshot commit of %s stopped", request.request_id)
                    break
            elif self.hybrid and node.state is None:
                self._set_state(node, windows[p])
            self._move_pin(rs, node)
            pos0 = p
        for window in states.values():
            for block in window:
                if block.block_id not in self.owner:
                    self.pool._maybe_evict_cached_block(block)

    def _set_state(self, node: SnapshotNode, window: list[KVCacheBlock]) -> None:
        node.state = window
        for gid, blocks in self.windows(node).items():
            for block in blocks:
                self._own(node, gid, block)
        self._log(node, True)

    def _new_node(
        self,
        parent: SnapshotNode | None,
        start: int,
        end: int,
        key: BlockHash,
        tables: Sequence[Sequence[KVCacheBlock]],
        window: list[KVCacheBlock] | None,
    ) -> SnapshotNode | None:
        blocks: list[list[KVCacheBlock]] = [[] for _ in self.block_sizes]
        for gid in self.kv_group_ids:
            bs = self.block_sizes[gid]
            delta = list(tables[gid][start // bs : end // bs])
            if len(delta) != (end - start) // bs or any(
                b.is_null or b.block_hash is None or b.block_id in self.owner
                for b in delta
            ):
                return None
            blocks[gid] = delta
        assert (window is not None) == self.hybrid
        node = SnapshotNode(key, parent, end, tuple(blocks), None)
        for gid in self.kv_group_ids:
            for block in blocks[gid]:
                self._own(node, gid, block)
        if window is not None:
            self._set_state(node, window)
        self.nodes[key] = node
        if not self.hybrid:
            self._log(node, True)
        if parent is not None:
            # The parent is the committing request's pinned tip.
            parent.children.append(node)
        return node

    # Release.

    def release(self, request: Request) -> None:
        """Unpin the request's tip. Full attention first touches the whole
        chain, newest at the tip, as block mode refreshes every block a
        finished request held: a node keeps that recency until it becomes a
        leaf. A hybrid state is touched only when its pin is released (a
        deeper commit or this release), as block mode refreshes only the
        state blocks a request held, and as the Mooncake master's
        `--snapshot_state_touch=node` does."""
        rs = self.reqs.pop(request.request_id, None)
        if rs is None:
            return
        if self.hybrid:
            self._deprioritize_superseded_state(request, rs)
        if rs.tip is None:
            return
        if rs.tip.alive and not self.hybrid:
            for node in rs.tip.chain():
                self._touch(node)
        self._unpin(rs.tip)

    def _deprioritize_superseded_state(self, request: Request, rs: _ReqState) -> None:
        """Main's `MambaManager._deprioritize_superseded_state` on snapshot
        keys: a finished request keeps its tip and the tip it resumed from (its
        fallback), and the snapshot that one resumed from is evicted first. A
        shared-prefix junction and a snapshot resumed from twice (a fork) stay
        in LRU order."""
        if request.status not in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        ):
            return
        tips = self.tips
        hashes = request.block_hashes
        junction = round_down(request.shared_prefix_boundary, self.g)
        junction_key = None
        if 0 < junction <= len(hashes) * self.hash_block_size:
            junction_key = self._key(hashes, junction)
            tips.pop(junction_key, None)
        hit = self._key(hashes, rs.num_hit) if rs.num_hit else None
        tip = rs.tip.key if rs.tip is not None else None
        if tip is None or tip in (hit, junction_key):
            return

        if hit is None or hit not in tips:
            tips[tip] = None
        elif (prev := tips[hit]) == _FALLBACK_TIP:
            # A fork: stop tracking it so it stays in LRU order.
            tips.pop(hit)
            tips[tip] = None
        else:
            tips[hit] = _FALLBACK_TIP
            tips[tip] = hit
            if (
                prev is not None
                and tips.pop(prev, None) is not None
                and (node := self.nodes.get(prev)) is not None
                and self.eligible(node)
            ):
                self._pop_candidate(node)
                self.deprioritized[node] = None

        if len(tips) > self.pool.num_gpu_blocks:
            self.tips = {
                k: v for k, v in tips.items() if self._resumable(self.nodes.get(k))
            }

    def _insert_lru(self, node: SnapshotNode) -> None:
        """Make `node` a candidate at its place by `last_use`."""
        older = []
        for n in self.lru:
            if n.last_use > node.last_use:
                break
            older.append(n)
        self.lru[node] = None
        self.lru.move_to_end(node, last=False)
        for n in reversed(older):
            self.lru.move_to_end(n, last=False)

    # Eviction.

    def make_room(self, num_blocks: int) -> None:
        """Free victims until the next `num_blocks` pops take uncached blocks."""
        short = num_blocks - self.pool.get_num_uncached_free_blocks(num_blocks)
        while short > 0:
            for victim in itertools.chain(self.deprioritized, self.lru):
                blocks = (
                    victim.state
                    if self.hybrid and victim.children
                    else victim.all_blocks()
                )
                assert blocks is not None
                # Skip a victim whose free blocks other windows still hold:
                # dropping it frees nothing and loses a resumable snapshot.
                if any(
                    _queued(b)
                    and all(n is victim for n, _ in self.owner.get(b.block_id, ()))
                    for b in blocks
                ):
                    break
            else:
                return
            if self.hybrid and victim.children:
                short -= self._drop_state(victim)
            else:
                short -= self._remove(victim)

    def _reclaim(self, node: SnapshotNode, blocks: Sequence[KVCacheBlock]) -> int:
        """Drop `node`'s claims on `blocks`; uncache the ones no other node
        holds and move the free ones to the queue head."""
        moved: list[KVCacheBlock] = []
        for block in blocks:
            if not self._disown(node, block):
                continue
            self.pool._maybe_evict_cached_block(block)
            if _queued(block):
                self.pool.free_block_queue.remove(block)
                moved.append(block)
        self.pool.free_block_queue.prepend_n(moved)
        return len(moved)

    def _drop_state(self, node: SnapshotNode) -> int:
        assert node.state is not None
        state, node.state = node.state, None
        self._log(node, False)
        self._pop_candidate(node)
        moved = self._reclaim(node, state)
        if not node.children and not node.pins:
            moved += self._remove(node)
        return moved

    def _remove(self, node: SnapshotNode) -> int:
        """Remove `node` and its subtree; cascade to the ancestors that are
        left with nothing to resume from."""
        moved = 0
        stack = [node]
        while stack:
            n = stack.pop()
            stack.extend(n.children)
            moved += self._delete(n)
        node.children = []
        parent = node.parent
        while parent is not None and parent.alive:
            parent.children.remove(node)
            if parent.children or parent.pins or parent.state is not None:
                break
            if not self.hybrid:
                self._insert_lru(parent)
                break
            # A KV-only node with no children and no pins resumes nothing.
            node, parent = parent, parent.parent
            moved += self._delete(node)
        return moved

    def _delete(self, node: SnapshotNode) -> int:
        if self._resumable(node):
            self._log(node, False)
        node.alive = False
        del self.nodes[node.key]
        self._pop_candidate(node)
        return self._reclaim(node, list(node.all_blocks()))

    def on_uncached(self, block: KVCacheBlock, key: BlockHashWithGroupId) -> None:
        """A node's block lost its hash outside the index's own eviction."""
        entries = self.owner.pop(block.block_id)
        copy = self.pool.cached_block_hash_to_block.get_one_block(key)
        if (
            copy is not None
            and copy.block_hash == key
            and copy.block_id not in self.owner
        ):
            # Another cached copy of the same block: keep the nodes.
            for node, gid in entries:
                blocks = node.state if gid in self.state_group_ids else node.blocks[gid]
                assert blocks is not None
                blocks[blocks.index(block)] = copy
            self.owner[copy.block_id] = entries
            return
        for node, gid in entries:
            if not node.alive:
                continue
            if gid in self.state_group_ids:
                assert node.state is not None
                node.state.remove(block)
                self._drop_state(node)
            else:
                self._remove(node)

    def clear(self) -> None:
        for node in self.nodes.values():
            node.alive = False
        self.nodes.clear()
        self.owner.clear()
        self.lru.clear()
        self.deprioritized.clear()
        self.tips.clear()
        self.reqs.clear()
        self.pending_states.clear()
        # Routers resync from scratch.
        self.version += 1
        self.changes.clear()
        self.changes_floor = self.version

    def check(self, quiescent: bool = False) -> None:
        """Assert the index invariants. With `quiescent`, also that no request
        is running: every cached block is held by a node (no dead KV)."""
        g = self.g
        for key, node in self.nodes.items():
            assert node.alive and node.key == key
            parent = node.parent
            start = parent.position if parent is not None else 0
            if parent is not None:
                assert parent.alive and node in parent.children
                assert parent.position < node.position
            assert node.position % g == 0
            if not self.hybrid:
                assert node.position - start == g, "full attention: dense chain"
            for gid in self.kv_group_ids:
                bs = self.block_sizes[gid]
                assert len(node.blocks[gid]) == (node.position - start) // bs
                for i, block in enumerate(node.blocks[gid]):
                    assert self.owner[block.block_id] == [(node, gid)]
                    assert block.block_hash is not None
                    assert get_group_id(block.block_hash) == gid
                    assert block.block_hash_num_tokens == start + (i + 1) * bs
                last = node.blocks[gid][-1]
                assert last.block_hash is not None
                assert get_block_hash(last.block_hash) == node.key
            if node.state is not None:
                assert len(node.state) == sum(
                    self.window_len(gid, node.position) for gid in self.state_group_ids
                )
                for gid, window in self.windows(node).items():
                    for block in window:
                        assert (node, gid) in self.owner[block.block_id]
                        assert block.block_hash is not None
                        assert get_group_id(block.block_hash) == gid
                    if gid in self.pending_group_ids:
                        (block,) = window
                        assert block.block_hash == make_block_hash_with_group_id(
                            node.key, gid
                        )
                    elif window:
                        assert window[-1].block_hash == make_block_hash_with_group_id(
                            node.key, gid
                        )
            elif self.hybrid:
                assert node.children or node.pins, "KV-only leaf"
            assert (node in self.lru) + (node in self.deprioritized) == (
                self.eligible(node)
            )
        for block_id, entries in self.owner.items():
            assert entries
            for node, _ in entries:
                assert node.alive and self.nodes[node.key] is node
                assert any(b.block_id == block_id for b in node.all_blocks())
        assert self.hybrid or not (self.deprioritized or self.tips)
        assert all(node.alive for node in (*self.lru, *self.deprioritized))
        uses = [node.last_use for node in self.lru]
        assert uses == sorted(uses), "LRU out of recency order"
        pins: dict[SnapshotNode, int] = {}
        for rs in self.reqs.values():
            if rs.tip is not None:
                pins[rs.tip] = pins.get(rs.tip, 0) + 1
        for node in self.nodes.values():
            assert node.pins == pins.get(node, 0)
        if quiescent:
            assert not self.reqs
            for block in self.pool.blocks:
                if block.block_hash is not None:
                    assert block.block_id in self.owner, f"dead KV: {block}"


class SnapshotBlockPool(BlockPool):
    """`BlockPool` that reports hash changes to a `SnapshotIndex`."""

    index: SnapshotIndex

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        self.index.make_room(num_blocks)
        return super().get_new_blocks(num_blocks)

    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        # A block a request lets go of mid-flight (out of its window, or a gap)
        # that no snapshot holds resumes nothing: uncache it so it is reused
        # first, as `_release` does at the end of a request.
        blocks = list(ordered_blocks)
        for block in blocks:
            if (
                not block.is_null
                and block.pool is self._weak_self
                and block.ref_cnt == 1
                and block.block_hash is not None
                and block.block_id not in self.index.owner
            ):
                self._maybe_evict_cached_block(block)
        super().free_blocks(blocks, evict_first)

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        new = block.block_hash != block_hash_with_group_id and not (
            self.cached_block_hash_to_block.contain(
                block_hash_with_group_id, block.block_id
            )
        )
        super()._insert_block_hash(block_hash_with_group_id, block, num_tokens)
        gid = get_group_id(block_hash_with_group_id)
        if new and gid in self.index.pending_group_ids:
            assert num_tokens is not None
            self.index.pending_states.append(
                (gid, block, num_tokens, block_hash_with_group_id)
            )

    def _remove_cached_block_hashes(
        self, block: KVCacheBlock
    ) -> list[BlockHashWithGroupId]:
        key = block.block_hash
        removed = super()._remove_cached_block_hashes(block)
        if key is not None and block.block_id in self.index.owner:
            self.index.on_uncached(block, key)
        return removed


class SnapshotKVCacheCoordinator(KVCacheCoordinator):
    """Prefix caching by snapshot: one index over every prefix-cacheable
    group. Needs a full-attention group; any other group is a window group."""

    block_pool_cls = SnapshotBlockPool
    block_pool: SnapshotBlockPool

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            True,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        groups = kv_cache_config.kv_cache_groups
        kv_group_ids: list[int] = []
        state_group_ids: list[int] = []
        pending_group_ids: list[int] = []
        skipped: dict[int, Callable[[int], int]] = {}
        for gid, (group, manager) in enumerate(zip(groups, self.single_type_managers)):
            if not group.prefix_cacheable:
                continue
            if manager.get_num_skipped_tokens(max_model_len) == 0:
                kv_group_ids.append(gid)
                continue
            # A window group: resumable from the blocks of its window.
            state_group_ids.append(gid)
            skipped[gid] = manager.get_num_skipped_tokens
            if isinstance(manager, MambaManager):
                pending_group_ids.append(gid)
        unsupported = None
        if not kv_group_ids:
            unsupported = "models without full-attention layers"
        elif dcp_world_size > 1:
            unsupported = "decode context parallelism"
        elif partial_hash_hits_enabled(
            groups,
            hash_block_size,
            dcp_world_size,
            [type(manager) for manager in self.single_type_managers],
        ) or kv_cache_config.cache_hit_alignment_tokens not in (
            None,
            scheduler_block_size,
        ):
            unsupported = (
                "prefix-cache hits finer than the scheduler block size "
                "(--prefix-match-unit or a hash block smaller than the Mamba "
                "block)"
            )
        if unsupported is not None:
            self._unsupported(unsupported)
        self.index = SnapshotIndex(
            self.block_pool,
            self.group_block_sizes,
            kv_group_ids,
            state_group_ids,
            granularity=scheduler_block_size,
            resume=snapshot_resume(kv_cache_config.prefix_cacheable_groups),
            skipped=skipped,
            pending_group_ids=pending_group_ids,
        )
        self.block_pool.index = self.index
        # As on `HybridKVCacheCoordinator` (read by the aux output connector).
        self.full_attention_group_id = kv_group_ids[0]

    def _unsupported(self, what: str) -> None:
        layout = ", ".join(
            f"{type(m).__name__}(block_size={m.block_size})"
            for m in self.single_type_managers
        )
        raise ValueError(
            f"--prefix-caching-mode snapshot does not support {what} yet "
            f"(KV cache groups: {layout}); use --prefix-caching-mode block"
        )

    def get_num_cacheable_tokens(self, num_computed_tokens: int) -> int:
        return round_down(num_computed_tokens, self.scheduler_block_size)

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
        request: Request | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        index = self.index
        snapshot = request.snapshot if request is not None else None
        node, used = index.match(
            block_hashes,
            max_cache_hit_length,
            snapshot.hint if snapshot is not None else 0,
        )
        if snapshot is not None and request is not None and not request.num_preemptions:
            snapshot.hint_used = used
        hit_blocks: list[list[KVCacheBlock]] = [[] for _ in self.single_type_managers]
        if node is None:
            position = 0
        else:
            position = node.position
            if not index.hybrid:
                chain = node.chain()
                for gid in index.kv_group_ids:
                    hit_blocks[gid] = [b for n in chain for b in n.blocks[gid]]
            else:
                # Hybrid roots can overlap (a junction root inside an older
                # root's delta): take the copies main would, so running
                # requests share them.
                for gid in index.kv_group_ids:
                    bs = self.group_block_sizes[gid]
                    hashes = resolve_block_hashes(
                        block_hashes, index.hash_block_size, bs
                    )
                    for i in range(position // bs):
                        cached = self.block_pool.get_cached_block(hashes[i], [gid])
                        assert cached is not None
                        hit_blocks[gid].append(cached[0])
                for gid, window in index.windows(node).items():
                    bs = self.group_block_sizes[gid]
                    num_skipped = position // bs - len(window)
                    hashes = resolve_block_hashes(
                        block_hashes, index.hash_block_size, bs
                    )
                    hit_blocks[gid] = [self.block_pool.null_block] * num_skipped
                    for i in range(num_skipped, position // bs):
                        cached = self.block_pool.get_cached_block(hashes[i], [gid])
                        assert cached is not None
                        hit_blocks[gid].append(cached[0])
        num_uncached_common_prefix_tokens = 0
        if index.hybrid:
            # Main's shared-prefix junction: full-attention KV cached past the
            # hit (by another branch), so the request saves a state there.
            gid = index.kv_group_ids[0]
            bs = self.group_block_sizes[gid]
            hbs = index.hash_block_size
            end = position
            limit = min(max_cache_hit_length, len(block_hashes) * hbs)
            while end + bs <= limit and self.block_pool.get_cached_block(
                block_hashes[(end + bs) // hbs - 1], [gid]
            ):
                end += bs
            num_uncached_common_prefix_tokens = (
                round_down(end, self.scheduler_block_size) - position
            )
        return tuple(hit_blocks), position, num_uncached_common_prefix_tokens

    def allocate_new_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        num_tokens_main_model: int,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> None:
        index = self.index
        if (
            num_local_computed_tokens > 0
            and request_id not in index.reqs
            and not any(
                request_id in manager.num_cached_block
                for manager in self.single_type_managers
            )
        ):
            # Pin before super: its external allocation may make room.
            index.pin_hit(request_id, new_computed_blocks, num_local_computed_tokens)
        super().allocate_new_computed_blocks(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
            num_tokens_main_model,
            skip_zeroing_group_ids,
        )

    def _commit(self, request: Request) -> None:
        index = self.index
        rid = request.request_id
        num_cached_tokens = min(
            self.single_type_managers[gid].num_cached_block.get(rid, 0)
            * self.group_block_sizes[gid]
            for gid in index.kv_group_ids
        )
        index.commit(request, self.get_blocks(rid), num_cached_tokens)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        super().cache_blocks(request, num_computed_tokens)
        self._commit(request)

    def _release(self, request: Request) -> None:
        """Index the request's last snapshots and drop the rest of what it
        hashed, before its blocks return to the pool."""
        index = self.index
        pool = self.block_pool
        tables = self.get_blocks(request.request_id)
        # Tokens of the request's local hit. Another request hashed these
        # blocks and wrote their KV, so they are never rolled back, and that
        # request may still commit them.
        rs = index.reqs.get(request.request_id)
        num_hit = rs.num_hit if rs is not None else 0
        # Blocks this request hashed for a step that never ran (preempted
        # inside the scheduling step that cached them) hold no KV. A failed
        # async load frees the request at 0 computed tokens; its hit stays.
        for gid in index.cacheable_group_ids:
            for block in tables[gid][num_hit // self.group_block_sizes[gid] :]:
                if (
                    block.block_hash is not None
                    and block.block_hash_num_tokens is not None
                    and block.block_hash_num_tokens > request.num_computed_tokens
                ):
                    pool._maybe_evict_cached_block(block)
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        self._commit(request)
        # Open tails, duplicate copies and states no snapshot uses. In the hit,
        # only blocks left with a partial-tail key (their node was dropped):
        # no snapshot can own them.
        for gid in index.cacheable_group_ids:
            bs = self.group_block_sizes[gid]
            for i, block in enumerate(tables[gid]):
                if (
                    block.block_hash is not None
                    and block.block_id not in index.owner
                    and (
                        i >= num_hit // bs
                        or block.block_hash_num_tokens != (i + 1) * bs
                    )
                ):
                    pool._maybe_evict_cached_block(block)
        index.release(request)

    def free(self, request: Request) -> None:
        self._release(request)
        for manager in self.single_type_managers:
            manager.free(request.request_id)

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        self._release(request)
        blocks: list[KVCacheBlock] = []
        for manager in self.single_type_managers:
            blocks.extend(manager.pop_blocks_for_free(request.request_id))
        return blocks

    def get_snapshot_keys(self, since: int) -> dict:
        return self.index.keys_since(since)

    def reset_prefix_cache(self) -> bool:
        if not super().reset_prefix_cache():
            return False
        self.index.clear()
        return True
