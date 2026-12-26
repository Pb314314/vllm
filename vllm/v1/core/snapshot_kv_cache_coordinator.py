# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Commit snapshots as requests compute, load and release KV."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import chain

from vllm.utils.math_utils import round_down
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock, trim_null_head
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    SingleTypeKVCacheManager,
    SnapshotStorage,
)
from vllm.v1.core.snapshot import SnapshotLayout
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.request import Request, RequestStatus


def snapshot_storage(group: KVCacheGroup) -> SnapshotStorage | None:
    """How the group's manager stores snapshots. None if a derived class does not
    say, as its retention or allocation can differ."""
    cls = group.manager_cls
    return cls.snapshot_storage if "snapshot_storage" in vars(cls) else None


def needs_snapshots(groups: Sequence[KVCacheGroup]) -> bool:
    """Whether a request can resume only where a state or window was saved. With just
    full attention and drafters, it can after any block, so block mode is enough."""
    kinds = {snapshot_storage(group) for group in groups if group.prefix_cacheable}
    return not kinds <= {"prefix", "tail"}


def snapshot_layout_error(groups: Sequence[KVCacheGroup]) -> str | None:
    """Check compatibility before constructing a pool or any group manager."""
    can_resume, kinds = False, set()
    for group in groups:
        if not group.prefix_cacheable:
            continue
        storage = snapshot_storage(group)
        if storage is None:
            return f"{group.manager_cls.__name__} groups"
        kinds.add(storage)
        # A position between two chunks needs no blocks, so its snapshot would
        # hold none and never be evicted.
        can_resume |= storage != "tail" and not issubclass(
            group.manager_cls, ChunkedLocalAttentionManager
        )
    if not can_resume:
        return "models with only chunked local attention"
    if any(group.host_resident for group in groups) and kinds & {"window", "tail"}:
        return "HiSparse with sliding-window or drafter groups"
    return None


class SnapshotKVCacheCoordinator(HybridKVCacheCoordinator):
    """Prefix caching by snapshot: one cache over every prefix-cacheable
    group, classified by `snapshot_storage`."""

    def verify_and_split_kv_cache_groups(self) -> None:
        super().verify_and_split_kv_cache_groups()
        # Per request and position, the states that its managers published.
        self._checkpoints: dict[str, dict[int, dict[int, KVCacheBlock]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        config = self.kv_cache_config
        groups: dict[SnapshotStorage | None, dict[int, SingleTypeKVCacheManager]]
        groups = defaultdict(dict)
        for gid, group in enumerate(config.kv_cache_groups):
            if group.prefix_cacheable:
                manager = self.single_type_managers[gid]
                manager.on_checkpoint = self._record_checkpoint
                groups[snapshot_storage(group)][gid] = manager
        alignment = self._cache_hit_alignment_tokens
        assert config.cache_hit_alignment_tokens in (None, alignment)
        self.layout = SnapshotLayout(
            self.hash_block_size, alignment, self.group_block_sizes, groups
        )
        # Attention groups with blocks larger than the hash block can cache the
        # partial block at the end of a prompt at any step.
        self._prompts_end_in_blocks = any(
            self.group_block_sizes[gid] > self.hash_block_size
            for gid in self.layout.kv_group_ids
        )
        self.snapshot_cache = SnapshotCache(self.layout)
        self.connect_pools()

    def connect_pools(self) -> None:
        """Cache the blocks of every group's pool. Call again if a group changes
        pools, before anything is cached."""
        assert not self.snapshot_cache.nodes
        pools = [manager.block_pool for manager in self.single_type_managers]
        cache = self.snapshot_cache
        cache.pools = pools
        cache.pool_gids.clear()
        for gid in self.layout.cacheable_group_ids:
            pool = pools[gid]
            pool.prefix_cache = cache
            cache.pool_gids.setdefault(pool, []).append(gid)
            # LMCache's lazy offload follows the links of the free queue to find the
            # blocks to store. Lead them on to the idle blocks that the cache holds.
            # TODO: drop once lmcache uses `KVCacheManager.iter_free_block_hashes`.
            tail = pool.free_block_queue.fake_free_list_tail
            tail.next_free_block = pool.cached_idle_queue.fake_free_list_head

    def reset_prefix_cache(self) -> bool:
        """Snapshots span pools, so reset either all of them or none."""
        for pool in self.snapshot_cache.pools:
            if pool.get_num_free_blocks() != pool.num_gpu_blocks - 1:
                return pool.reset_prefix_cache()  # Fails and logs why.
        return super().reset_prefix_cache()

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        return self.snapshot_cache.match(
            block_hashes, max_cache_hit_length, num_request_tokens
        )

    def _record_checkpoint(
        self, request_id: str, gid: int, position: int, block: KVCacheBlock
    ) -> None:
        """Stage the manager's own state until all groups finish caching."""
        if position % self.layout.alignment == 0 and not block.cache_ref_cnt:
            self._checkpoints[request_id][position][gid] = block

    def _num_cached_tokens(self, request_id: str) -> int:
        """The prefix that the request has cached so far: its attention, or its
        windows without any."""
        return min(
            self.single_type_managers[gid].num_cached_block.get(request_id, 0)
            * self.group_block_sizes[gid]
            for gid in self.layout.kv_group_ids or self.layout.state_groups
        )

    def _commit_snapshots(self, request: Request, start: int | None = None) -> None:
        """Commit complete snapshots from a load, prefill or decode after
        `start`, or what is left when the request ends."""
        cache = self.snapshot_cache
        rid = request.request_id
        step = self.layout.alignment
        checkpoints = self._checkpoints.pop(rid, {})
        start = max(cache.committed_length(request), round_down(start or 0, step))
        positions: Iterable[int] = sorted(checkpoints)
        if not self.layout.pending_group_ids:
            end = self._num_cached_tokens(rid)
            positions = range(start + step, end + 1, step)
        tables = self.get_blocks(rid)
        next_position = start + step
        for position in positions:
            if position >= next_position:
                states = checkpoints.get(position)
                next_position = cache.commit(request, position, tables, states)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        rid = request.request_id
        start = 0
        if not self.layout.pending_group_ids:
            # In most steps, no block has filled. All these groups cache alike.
            gid = self.layout.prefix_group_ids[0]
            num_cached = self.single_type_managers[gid].num_cached_block.get(rid, 0)
            num_cacheable = self.get_num_cacheable_tokens(num_computed_tokens)
            if num_cached * self.group_block_sizes[gid] >= num_cacheable:
                return
            # The windows up to here have been tried.
            start = self._num_cached_tokens(rid)
        elif (
            not self._prompts_end_in_blocks
            and request.num_computed_tokens >= request.num_prompt_tokens
            and rid not in self._checkpoints
        ):
            # In most decode steps, no block has filled.
            managers = self.single_type_managers
            if all(
                managers[gid].num_cached_block.get(rid, 0)
                >= num_computed_tokens // managers[gid].block_size
                for gid in self.layout.cacheable_group_ids
            ):
                return
        super().cache_blocks(request, num_computed_tokens)
        if not self.layout.pending_group_ids or rid in self._checkpoints:
            self._commit_snapshots(request, start)

    def _completed_turn(self, request: Request) -> bool:
        return bool(self.layout.pending_group_ids) and request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        )

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        # Finish cache bookkeeping while the managers still hold the blocks.
        cache = self.snapshot_cache
        rid = request.request_id
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        # Windows borrowed from a sibling can appear behind the tried ones.
        self._commit_snapshots(request)
        completed_turn = self._completed_turn(request)
        if completed_turn and request in cache.remote_state:
            # The next state comes from the prefill node, so attention KV past the
            # last one here saves a part of that transfer. Hash lookahead can leave
            # a computed tail without a prefix key, and the connector can reuse
            # only a scheduler-aligned prefix.
            hashed = len(request.block_hashes) * self.hash_block_size
            processed = min(request.num_processed_tokens, hashed)
            end = round_down(processed, self.scheduler_block_size)
            if end > cache.committed_length(request):
                cache.commit(request, end, self.get_blocks(rid), kv_only=True)
        self._end_request(request)
        tables = [m.pop_blocks_for_free(rid) for m in self.single_type_managers]
        if self.layout.tail_groups:
            # Each drafter block ages alone. A hit needs those of every group.
            return self._order_blocks_for_free(tables)
        return list(chain.from_iterable(reversed(trim_null_head(t)) for t in tables))

    def _end_request(self, request: Request) -> None:
        self.snapshot_cache.finish_request(request, self._completed_turn(request))
