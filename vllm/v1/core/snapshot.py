# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshots: what a prefix needs to resume, and the tree that holds its blocks."""

import itertools
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence, Set
from typing import Any

from vllm.utils.gc_utils import gc_untrack, untracked_list
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager


class Snapshot:
    """A position to resume from. It holds only the blocks that its parent's
    chain lacks. Nodes are hidden from the cyclic GC, so a node holds its parent and
    its children's keys, never its children: no cycles."""

    __slots__ = (
        "key",
        "parent",
        "position",
        "blocks",
        "start",
        "need",
        "children",
        "pins",
        "prompt_end",
        "alive",
    )

    def __init__(
        self,
        key: BlockHash,
        parent: "Snapshot | None",
        position: int,
        blocks: list[list[KVCacheBlock]],
        start: list[int],
        need: Sequence[int] = (),
    ) -> None:
        # The request's block hash at `position`.
        self.key = key
        self.parent = parent
        self.position = position
        # Per KV and state group, consecutive blocks up to `position`.
        self.blocks = gc_untrack(blocks)
        # Per group, the index of its first block, and of the first block that it
        # needs, maybe from the parent's chain.
        self.start = gc_untrack(start)
        self.need = tuple(need)
        self.children: list[BlockHash] = untracked_list()
        self.pins = 0
        # If a turn ended here, the last boundary inside its prompt.
        self.prompt_end: int | None = None
        self.alive = True
        gc_untrack(self)

    def chain(self) -> Iterator["Snapshot"]:
        node: Snapshot | None = self
        while node is not None:
            yield node
            node = node.parent


class SnapshotLayout:
    """Block sizes and the history each group needs to resume a prefix."""

    def __init__(
        self,
        hash_block_size: int,
        alignment: int,
        block_sizes: Sequence[int],
        groups: Mapping[Any, Mapping[int, SingleTypeKVCacheManager]],
    ) -> None:
        self.hash_block_size = hash_block_size
        # Snapshots are at multiples of this.
        self.alignment = alignment
        self.block_sizes = tuple(block_sizes)
        self.kv_group_ids = tuple(groups["prefix"])
        # Groups that can publish a state outside the request's block table.
        self.pending_group_ids = tuple(groups["checkpoint"])
        # Drafters reading only the window before a request's end (DFlash).
        self.tail_groups = groups["tail"]
        self.state_groups = {**groups["window"], **groups["checkpoint"]}
        # At its end, a request saves a newer recurrent state, but no newer window.
        self.saves_newer_states = bool(groups["checkpoint"]) and not groups["window"]
        self.prefix_group_ids = (*self.kv_group_ids, *self.state_groups)
        self.cacheable_group_ids = (*self.prefix_group_ids, *self.tail_groups)
        self.sub_block = any(block_sizes[g] > alignment for g in self.prefix_group_ids)

    def first_needed(self, gid: int, position: int) -> int:
        """Index of the first block that resuming at `position` reads."""
        manager = self.state_groups.get(gid)
        if manager is None:
            return 0
        return manager.get_num_skipped_tokens(position) // manager.block_size

    def key(self, block_hashes: Sequence[BlockHash], position: int) -> BlockHash:
        return block_hashes[position // self.hash_block_size - 1]


# A cached block that is kept for itself, as its pool and block ID.
KeptBlock = tuple[BlockPool, int]


class SnapshotTree:
    """What the cache holds: snapshots, and blocks kept for themselves. Only the
    tree takes and releases holds. Each node holds the blocks it adds to its
    parent's. It knows neither requests nor the order of eviction."""

    def __init__(self, layout: SnapshotLayout) -> None:
        self.layout = layout
        # Each group's pool. Block IDs are only unique within a pool.
        self.pools: Sequence[BlockPool] = ()
        self.pool_gids: dict[BlockPool, list[int]] = {}
        self.nodes: dict[BlockHash, Snapshot] = {}
        self.kept: defaultdict[BlockPool, set[int]] = defaultdict(set)
        sizes = layout.block_sizes
        self.root = Snapshot(
            BlockHash(b""), None, 0, [[] for _ in sizes], [0] * len(sizes)
        )

    def connect(self, pools: Sequence[BlockPool]) -> None:
        assert not self.nodes
        self.pools = pools
        self.pool_gids.clear()
        for gid in self.layout.cacheable_group_ids:
            self.pool_gids.setdefault(pools[gid], []).append(gid)

    def clear(self) -> None:
        """Forget everything. The pools have dropped the holds."""
        self.root.children.clear()
        self.nodes.clear()
        self.kept.clear()

    def last_snapshot(self, hashes: Sequence[BlockHash], end: int) -> Snapshot | None:
        """The last snapshot of this prefix up to `end`."""
        key, step = self.layout.key, self.layout.alignment
        # A load can end where the last hash is not known yet.
        end = min(end, len(hashes) * self.layout.hash_block_size)
        for position in range(round_down(end, step), 0, -step):
            node = self.nodes.get(key(hashes, position))
            if node is not None:
                return node
        return None

    def restore(self, node: Snapshot, gids: Iterable[int]) -> list[list[KVCacheBlock]]:
        """Collect what a request resuming at `node` needs of the groups in `gids`."""
        layout = self.layout
        blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
        for gid in gids:
            first = node.need[gid]
            end = cdiv(node.position, layout.block_sizes[gid])
            parts = []
            n: Snapshot | None = node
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

    def add(
        self,
        parent: Snapshot,
        hashes: Sequence[BlockHash],
        position: int,
        tables: Sequence[list[KVCacheBlock]],
        states: Mapping[int, KVCacheBlock] | None,
        shared_end: int,
        can_fail: bool,
    ) -> Snapshot | None:
        """Add a snapshot at `position` below `parent`, of the blocks in `tables` or
        cached copies. None if one is missing. Others continue the prefix up to
        `shared_end`. With `can_fail`, a failed load can still take the blocks."""
        layout = self.layout
        blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
        share = layout.sub_block and not can_fail
        # Up to a fork, `_inherit` moves the others to the new copies instead.
        share_between = bool(parent.children) and position > shared_end
        starts = [0] * len(layout.block_sizes)
        need = starts.copy()
        # Windows first: they are the ones that can be missing.
        for gid in (*layout.state_groups, *layout.kv_group_ids):
            size = layout.block_sizes[gid]
            need[gid] = layout.first_needed(gid, position)
            start = starts[gid] = max(need[gid], parent.position // size)
            stop = cdiv(position, size)
            ends = [*range((start + 1) * size, position, size)]
            if start < stop:
                ends.append(position)  # This block can be partial.
            own = tables[gid][start:stop]
            if states and gid in states:
                own = [states[gid]]
            joins = share or (share_between and size < layout.alignment)
            if not joins and [block.block_hash_num_tokens for block in own] == ends:
                blocks[gid] = own  # Mostly, and they can be thousands.
                continue
            for end, block in zip(ends, own, strict=True):
                is_own = block.block_hash_num_tokens == end
                # Prefixes can also differ from where snapshots can be. No snapshot
                # then ends at the shared part, so share its blocks: all of them, or
                # those that end between two snapshots.
                if not is_own or (
                    (share or (share_between and end % layout.alignment))
                    and not block.cache_ref_cnt
                ):
                    key = layout.key(hashes, end)
                    copies = self.pools[gid].get_cached_block(key, [gid])
                    # A window or state that nothing holds can stem from a failed load.
                    if copies and (
                        copies[0].cache_ref_cnt
                        or (
                            not is_own
                            and (states is None or gid in layout.kv_group_ids)
                        )
                    ):
                        block = copies[0]
                    elif not is_own:
                        return None
                blocks[gid].append(block)
        key = layout.key(hashes, position)
        node = Snapshot(key, parent, position, blocks, starts, need)
        for gid, group in enumerate(blocks):
            self.pools[gid].hold_for_cache(gc_untrack(group))
        parent.children.append(key)
        self.nodes[key] = node
        if position <= shared_end and not can_fail:
            self._inherit(node, parent)
        return node

    def _inherit(self, node: Snapshot, parent: Snapshot) -> None:
        """Move the children of `parent` that continue the path of `node` below it."""
        gid = self.layout.kv_group_ids[0]
        last = cdiv(node.position, self.layout.block_sizes[gid]) - 1
        name = make_block_hash_with_group_id(node.key, gid)
        for key in parent.children[:-1]:
            child = self.nodes[key]
            if child.position <= node.position:
                continue
            block = child.blocks[gid][last - child.start[gid]]
            if name not in self.pools[gid].block_keys(block):
                continue
            parent.children.remove(key)
            node.children.append(key)
            child.parent = node
            for g in self.layout.prefix_group_ids:
                end = node.position // self.layout.block_sizes[g]
                if (num_shared := end - child.start[g]) > 0:
                    stale = child.blocks[g][:num_shared]
                    del child.blocks[g][:num_shared]
                    child.start[g] = end
                    self.pools[g].release_cache_held(reversed(stale))

    def keep(self, pool: BlockPool, blocks: list[KVCacheBlock]) -> None:
        """Hold each cached block for itself."""
        kept = self.kept[pool]
        for block in blocks:
            if block.block_hash is not None and block.block_id not in kept:
                pool.hold_for_cache([block])
                kept.add(block.block_id)

    def rehome(self, block: KVCacheBlock, copy: KVCacheBlock) -> None:
        """Move the cache holds to a copy. The request keeps the source."""
        assert block.ref_cnt and block.block_hash is not None
        gid = get_group_id(block.block_hash)
        for key in self.pools[gid].block_keys(block):
            node = self.nodes.get(get_block_hash(key))
            if node is not None and node.blocks[gid] and node.blocks[gid][-1] is block:
                self.pools[gid].hold_for_cache([copy])
                self.pools[gid].release_cache_held([block])
                node.blocks[gid][-1] = copy
        assert not block.cache_ref_cnt

    def holders(
        self, pool: BlockPool, lost: Set[int]
    ) -> Iterator[Snapshot | KeptBlock]:
        """What holds a lost block of `pool`, given the block IDs. Drop each before the
        next: those below take over a lost block that they need, and follow."""
        yield from [(pool, block_id) for block_id in lost & self.kept[pool]]
        gids = self.pool_gids[pool]
        for node in sorted(self.nodes.values(), key=lambda n: n.position):
            if any(b.block_id in lost for gid in gids for b in node.blocks[gid]):
                yield node

    def is_covered(self, node: Snapshot | KeptBlock) -> bool:
        """Whether others need all that `node` needs: its only child, or snapshots at
        forks above, as windows overlap. Or whether requests use a kept block."""
        if not isinstance(node, Snapshot):
            pool, block_id = node
            return pool.blocks[block_id].ref_cnt > 0
        if len(node.children) != 1 or self.layout.sub_block:
            return False
        child = self.nodes[node.children[0]]
        for gid in self.layout.state_groups:
            num_full = node.position // self.layout.block_sizes[gid]
            last = min(child.need[gid], num_full) - 1
            if last < node.need[gid]:
                continue
            # Up to the one that holds the block.
            above = node
            while len(above.children) == 1:
                if above.start[gid] <= last or above.parent is None:
                    return False
                above = above.parent
        return True

    def needs_from(self, node: Snapshot, fork: Snapshot) -> bool:
        """Whether a window of `node` starts before `fork` ends."""
        sizes = self.layout.block_sizes
        groups = self.layout.state_groups
        return any(node.need[gid] * sizes[gid] < fork.position for gid in groups)

    def frees_idle_blocks(self, node: Snapshot, pool: BlockPool) -> bool:
        """Whether idle blocks of `pool` go with `node`, maybe only once older
        snapshots go, too. Requests use a prefix from its start and leave a window
        from there, so if any of these blocks is idle, the first or the last one is."""
        for gid in self.pool_gids[pool]:
            blocks, first = node.blocks[gid], node.start[gid]
            stop = first + len(blocks)
            num_full = node.position // self.layout.block_sizes[gid]
            max_holds = sys.maxsize
            if node.children and stop > num_full:
                # They never need its partial tail, but can hold the block, too.
                first, max_holds = stop - 1, 1
            elif node.children:
                first = min(node.need[gid], first)
                stop = num_full
                for key in node.children:
                    stop = min(stop, self.nodes[key].need[gid])
                    if stop <= first:
                        # Mostly the first one needs all of it, and always all
                        # attention KV.
                        break
            for i in (stop - 1, first) if first < stop else ():
                holder = node
                while holder.start[gid] > i and holder.parent is not None:
                    holder = holder.parent
                block = holder.blocks[gid][i - holder.start[gid]]
                if not block.ref_cnt and block.cache_ref_cnt <= max_holds:
                    return True
        return False

    def drop(self, node: Snapshot | KeptBlock) -> None:
        """Stop resuming at `node`. Each snapshot below takes over what it needs."""
        if not isinstance(node, Snapshot):
            pool, block_id = node
            self.kept[pool].remove(block_id)
            pool.release_cache_held([pool.blocks[block_id]])
            return
        node.alive = False
        del self.nodes[node.key]
        parent = node.parent
        assert parent is not None
        parent.children.remove(node.key)
        for i, key in enumerate(node.children, 1):
            child = self.nodes[key]
            child.parent = parent
            parent.children.append(key)
            for gid in self.layout.prefix_group_ids:
                blocks, start = node.blocks[gid], node.start[gid]
                # It never needs a partial tail.
                stop = node.position // self.layout.block_sizes[gid] - start
                stop = max(min(stop, len(blocks)), 0)
                first = min(max(child.need[gid] - start, 0), stop)
                child.start[gid] -= stop - first
                if i == len(node.children):
                    # The last one takes over the list itself, as it can be long.
                    node.blocks[gid] = blocks[:first] + blocks[stop:]
                    del blocks[stop:], blocks[:first]
                    blocks += child.blocks[gid]
                    child.blocks[gid] = blocks
                else:
                    taken = blocks[first:stop]
                    self.pools[gid].hold_for_cache(taken)
                    child.blocks[gid][:0] = taken
        # A prefix goes from its end, or what is left is no use.
        for gid in (*self.layout.state_groups, *self.layout.kv_group_ids):
            self.pools[gid].release_cache_held(reversed(node.blocks[gid]))
