# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching with HiSparse."""

from collections.abc import Iterable
from typing import TYPE_CHECKING

from vllm.utils.math_utils import round_down
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.snapshot_kv_cache_coordinator import SnapshotKVCacheCoordinator
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseHostManager


class HiSparseSnapshotCoordinator(SnapshotKVCacheCoordinator):
    """Snapshots hold their host pages before these are written. A page gets its key
    when it is, and only then others can resume there."""

    def bind_host(self, manager: "HiSparseHostManager") -> None:
        """The host group has moved to a pool of its own."""
        self.snapshot_cache.host_gid = manager.kv_cache_group_id
        # Where each request next looks for a state that is still cached.
        self._next_lookup: dict[str, int] = {}
        self.connect_pools()

    def _num_cached_tokens(self, request_id: str) -> int:
        return min(
            self.single_type_managers[gid].num_cached_block.get(request_id, 0)
            * self.group_block_sizes[gid]
            for gid in self.layout.kv_group_ids
            if gid != self.snapshot_cache.host_gid
        )

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        # A host pool that ran out takes snapshots whose states are still cached. They
        # can serve again once a request computes the attention KV again.
        if num_computed_tokens >= self._next_lookup.get(request.request_id, 0):
            self._find_states(request, num_computed_tokens)
        super().cache_blocks(request, num_computed_tokens)

    def _find_states(self, request: Request, num_computed_tokens: int) -> None:
        rid, step = request.request_id, self.layout.alignment
        resumed_at = self.snapshot_cache.committed_length(request)
        first = max(self._next_lookup.get(rid, 0), round_down(resumed_at, step) + step)
        end = min(
            self.get_num_cacheable_tokens(num_computed_tokens),
            len(request.block_hashes) * self.hash_block_size,
        )
        for position in range(first, end + 1, step):
            key = self.layout.key(request.block_hashes, position)
            for gid in self.layout.pending_group_ids:
                if state := self.block_pool.get_cached_block_for_group(key, gid):
                    self._checkpoints[rid][position][gid] = state
        self._next_lookup[rid] = max(first, round_down(end, step) + step)

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        self._next_lookup.pop(request.request_id, None)
        return super().pop_blocks_for_free(request)

    def drop_unwritten(self, pages: Iterable[KVCacheBlock]) -> None:
        """Nothing will write these host pages any more."""
        cache, gid = self.snapshot_cache, self.snapshot_cache.host_gid
        assert gid is not None
        lost = {p.block_id for p in pages if p.cache_ref_cnt and p.block_hash is None}
        if not lost:
            return
        for request, tip in cache.tips.items():
            # Others that computed the same prefix have pages of their own for it. A
            # dead tip has released its pages, and a load can still fail.
            if not tip.alive or cache._pending_load(request):
                continue
            rid = request.request_id
            table = self.single_type_managers[gid].req_to_blocks[rid]
            end = self._num_cached_tokens(rid) // self.group_block_sizes[gid]
            for node in tip.chain():
                held = node.blocks[gid]
                for i, own in enumerate(table[node.start[gid] : end][: len(held)]):
                    if held[i].block_id in lost and own.block_id not in lost:
                        own.cache_ref_cnt += 1
                        cache._release({gid: [held[i]]})
                        held[i] = own
        cache.invalidate(cache.pools[gid], lost, keep_keys=True)
