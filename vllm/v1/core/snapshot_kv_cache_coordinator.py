# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Publish recovery points as requests compute, load and release KV."""

from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain

from vllm.utils.math_utils import round_down
from vllm.v1.core.block_pool import BlockPool, Released
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    make_block_hash_with_group_id,
    trim_null_head,
)
from vllm.v1.core.single_type_kv_cache_manager import SnapshotStorage
from vllm.v1.core.snapshot import Snapshot, SnapshotLayout
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache
from vllm.v1.kv_cache_interface import KVCacheGroup, PrefixLookupGroup
from vllm.v1.request import Request, RequestStatus


def snapshot_storage(group: KVCacheGroup) -> SnapshotStorage | None:
    """A derived manager may have different retention or allocation rules."""
    cls = group.manager_cls
    return cls.snapshot_storage if "snapshot_storage" in vars(cls) else None


def snapshot_layout_error(
    groups: Sequence[KVCacheGroup], dcp_world_size: int
) -> str | None:
    """Check compatibility before constructing a pool or any group manager."""
    kinds = set()
    publishes_late = False
    for group in groups:
        storage = snapshot_storage(group)
        if group.prefix_cacheable:
            if storage is None:
                return f"{group.manager_cls.__name__} groups"
            kinds.add(storage)
            publishes_late |= group.manager_cls.publishes_late
        if dcp_world_size > 1 and group.dcp_sharded and storage != "prefix":
            return "decode context parallelism with this layout"
    if "prefix" not in kinds:
        return "models without full-attention layers"
    if publishes_late and kinds != {"prefix", "checkpoint"}:
        return "HiSparse on models without recurrent layers"
    return None


@dataclass(slots=True)
class _LateFinish:
    """A freed request whose last states wait for attention KV to be published."""

    cache_id: str
    finish: Callable[[str], Released]
    checkpoints: dict[int, dict[int, KVCacheBlock]]
    tables: list[list[KVCacheBlock]]
    leases: list[KVCacheBlock]
    published: int


class SnapshotKVCacheCoordinator(HybridKVCacheCoordinator):
    """Prefix caching by snapshot: one cache over every prefix-cacheable
    group, classified by `snapshot_storage`. Needs a full-attention
    group."""

    def verify_and_split_kv_cache_groups(self) -> None:
        super().verify_and_split_kv_cache_groups()
        kv_cache_config = self.kv_cache_config
        groups = kv_cache_config.kv_cache_groups
        kv_group_ids: list[int] = []
        state_groups: dict[int, PrefixLookupGroup] = {}
        pending_group_ids: list[int] = []
        self._checkpoints: dict[str, dict[int, dict[int, KVCacheBlock]]] = {}
        # States past the published attention KV, each with a reference.
        self._late_checkpoints: dict[str, dict[int, dict[int, KVCacheBlock]]] = {}
        self._late_finishes: dict[int, _LateFinish] = {}
        # How much of each request's attention KV has been published.
        self._late_published: dict[str, int] = {}
        tail_groups: dict[int, PrefixLookupGroup] = {}
        for gid, (group, manager) in enumerate(zip(groups, self.single_type_managers)):
            if not group.prefix_cacheable:
                continue
            kind = snapshot_storage(group)
            if kind == "prefix":
                kv_group_ids.append(gid)
                continue
            lookup = PrefixLookupGroup(group.manager_config, manager.block_size, [gid])
            if kind == "tail":
                tail_groups[gid] = lookup
            else:
                state_groups[gid] = lookup
                if kind == "checkpoint":
                    pending_group_ids.append(gid)
                    manager.on_checkpoint = self._record_checkpoint
        alignment = self._cache_hit_alignment_tokens
        if kv_cache_config.cache_hit_alignment_tokens not in (None, alignment):
            raise ValueError(
                "Expected prefix-cache hits every "
                f"{kv_cache_config.cache_hit_alignment_tokens}"
                f" tokens but the KV cache groups require {alignment}."
            )
        self.layout = SnapshotLayout(
            self.hash_block_size,
            self.group_block_sizes,
            kv_group_ids,
            state_groups,
            scheduler_block_size=self.scheduler_block_size,
            allow_partial_hash_hits=self.enable_partial_hash_hits,
            pending_group_ids=pending_group_ids,
            tail_groups=tail_groups,
        )
        self.snapshot_cache = SnapshotCache(self.layout, ())
        self._late_group_ids = tuple(
            gid for gid in kv_group_ids if self.single_type_managers[gid].publishes_late
        )
        # How far each running request has looked for windows.
        self._checked_windows: dict[str, int] = {}
        self.connect_pools()

    def connect_pools(self) -> None:
        """Attach every group's pool. Call again if a group changes pools,
        before anything is cached."""
        cache = self.snapshot_cache
        assert not cache.nodes
        cache.pools = tuple(m.block_pool for m in self.single_type_managers)
        cached = self.layout.cacheable_group_ids
        # The groups whose blocks can satisfy each pool. None means all.
        self._evictable_groups: dict[BlockPool, frozenset[int] | None] = {}
        for pool in dict.fromkeys(cache.pools):
            pool.prefix_cache = cache
            pool.reclaim = self._make_room
            gids = frozenset(gid for gid in cached if cache.pools[gid] is pool)
            self._evictable_groups[pool] = gids if len(gids) < len(cached) else None

    def match(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], Snapshot | None, int, int]:
        return self.snapshot_cache.match(
            block_hashes, max_cache_hit_length, num_request_tokens
        )

    def estimate_cached_tokens(self, request_id: str) -> int:
        # A detached checkpoint need not be in the request's block table.
        return self.snapshot_cache.committed_length(request_id, resumable_only=True)

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        blocks, _, length, extra = self.match(
            block_hashes, max_cache_hit_length, num_request_tokens
        )
        return blocks, length, extra

    def new_step_starts(self) -> None:
        super().new_step_starts()
        self.snapshot_cache.new_step_starts()

    def _make_room(self, pool: BlockPool, num_blocks: int) -> None:
        """Pass blocks from the cache to the pool until the pool has enough.
        Which snapshots to evict is up to the cache."""
        cache = self.snapshot_cache
        gids = self._evictable_groups[pool]
        while (short := pool.num_missing_blocks(num_blocks)) > 0:
            released = cache.evict(short, gids)
            if not released:
                return
            pool.release_cache_held(released)

    def reset_prefix_cache(self) -> bool:
        """Snapshots span pools, so reset either all of them or none."""
        pools = self._evictable_groups
        if len(pools) > 1 and any(
            pool.get_num_free_blocks() != pool.num_gpu_blocks - 1 for pool in pools
        ):
            return False
        return super().reset_prefix_cache()

    def _cache_partial_block(
        self,
        request: Request,
        block: KVCacheBlock,
        num_tokens: int,
        gid: int,
        block_size: int,
    ) -> BlockHashWithGroupId | None:
        pool = self.snapshot_cache.pools[gid]
        return pool.cache_partial_block(request, block, num_tokens, gid, block_size)

    def _record_checkpoint(
        self, request_id: str, gid: int, position: int, block: KVCacheBlock
    ) -> None:
        """Stage the manager's own state until all groups finish caching."""
        if position % self.snapshot_cache.alignment == 0 and not block.cache_ref_cnt:
            self._checkpoints.setdefault(request_id, {}).setdefault(position, {})[
                gid
            ] = block

    def _commit_at(
        self,
        cache_id: str,
        request: Request,
        positions: Sequence[int],
        start: int,
        tables: Sequence[list[KVCacheBlock]],
        checkpoints: Mapping[int, dict[int, KVCacheBlock]] | None,
    ) -> None:
        """Commit every complete position past `start`."""
        cache = self.snapshot_cache
        pool = self.block_pool
        layout = self.layout
        cache_partial_block = (
            partial(self._cache_partial_block, request) if layout.sub_block else None
        )
        i = bisect_left(positions, start + layout.alignment) if checkpoints else 0
        while i < len(positions):
            p = positions[i]
            i += 1
            state = None
            if layout.hybrid:
                state, next_position = cache.window_at(
                    request.block_hashes,
                    p,
                    tables,
                    checkpoints[p] if checkpoints else None,
                )
                if state is None:
                    if next_position > p + layout.alignment:
                        i = bisect_left(positions, next_position, i)
                    continue
            released = cache.commit(
                cache_id,
                prefix_hash=layout.key(request.block_hashes, p),
                position=p,
                block_tables=tables,
                state_blocks=state,
                cache_partial_block=cache_partial_block,
            )
            if released:
                pool.release_cache_held(released)

    def _commit_snapshots(
        self,
        request: Request,
        tables: Sequence[list[KVCacheBlock]] | None = None,
        *,
        final_length: int | None = None,
    ) -> None:
        """Commit complete recovery points from a load, prefill or decode."""
        cache = self.snapshot_cache
        pool = self.block_pool
        rid = request.request_id
        layout = self.layout
        checkpoints = self._checkpoints.pop(rid, None)
        own = checkpoints
        leases: list[KVCacheBlock] = []
        if self._late_group_ids:
            checkpoints, own, leases = self._split_late(request, checkpoints or {})
        start = cache.committed_length(rid)
        if layout.pending_group_ids:
            positions: Sequence[int] = sorted(checkpoints) if checkpoints else ()
        else:
            end = min(
                self.single_type_managers[gid].num_cached_block.get(rid, 0)
                * self.group_block_sizes[gid]
                for gid in layout.kv_group_ids
            )
            if layout.composable:
                checked = self._checked_windows.pop(rid, 0)
                # On free, retained or borrowed windows can appear behind it.
                if final_length is None:
                    start = max(start, round_down(min(checked, end), layout.alignment))
                    self._checked_windows[rid] = end
            positions = range(start + layout.alignment, end + 1, layout.alignment)

        if tables is None:
            if not positions:
                pool.free_blocks(leases)
                return
            tables = self.get_blocks(rid)
        self._commit_at(rid, request, positions, start, tables, checkpoints)

        if final_length is not None and layout.kv_tail_unit < self.scheduler_block_size:
            # Keep complete KV after the final checkpoint for future forks.
            last = round_down(final_length, self.scheduler_block_size)
            end = round_down(final_length, layout.kv_tail_unit)
            if last <= cache.committed_length(rid) < end:
                released = cache.commit(
                    rid,
                    prefix_hash=layout.key(request.block_hashes, end),
                    position=end,
                    block_tables=tables,
                    state_blocks=None,
                )
                pool.release_cache_held(released)
        pool.free_blocks(leases)
        if own:
            self._evict_unused(own)

    def _evict_unused(self, checkpoints: Mapping[int, dict[int, KVCacheBlock]]) -> None:
        """No snapshot needs these states, so nothing can resume from them."""
        unused: dict[BlockPool, list[int]] = {}
        for groups in checkpoints.values():
            for gid, block in groups.items():
                if not block.cache_ref_cnt:
                    pool = self.snapshot_cache.pools[gid]
                    unused.setdefault(pool, []).append(block.block_id)
        for pool, block_ids in unused.items():
            pool.evict_blocks(block_ids)

    def _has_states(
        self, request: Request, position: int, states: dict[int, KVCacheBlock]
    ) -> bool:
        """A state held back can lose its hash before it is committed."""
        prefix_hash = self.layout.key(request.block_hashes, position)
        return all(
            make_block_hash_with_group_id(prefix_hash, gid)
            in self.snapshot_cache.pools[gid].block_keys(block)
            for gid, block in states.items()
        )

    def _split_late(
        self, request: Request, checkpoints: dict[int, dict[int, KVCacheBlock]]
    ) -> tuple[
        dict[int, dict[int, KVCacheBlock]],
        dict[int, dict[int, KVCacheBlock]],
        list[KVCacheBlock],
    ]:
        """Return the states whose attention KV is published, those of them that
        this request computed, and the references to drop after the commit.
        Hold the request's other states until their KV is published."""
        request_id = request.request_id
        published = self._published_length(request_id)
        late = self._late_checkpoints.pop(request_id, {})
        ready = {p: late.pop(p) for p in list(late) if p <= published}
        leases = [block for states in ready.values() for block in states.values()]
        ready = {p: s for p, s in ready.items() if self._has_states(request, p, s)}
        for position, states in checkpoints.items():
            if position <= published:
                ready[position] = states
            elif position not in late:
                self.block_pool.touch(list(states.values()))
                late[position] = states
        if late:
            self._late_checkpoints[request_id] = late
        own = ready.copy()
        leases += self._add_orphans(
            request, ready, self._late_published.get(request_id, 0), published
        )
        self._late_published[request_id] = published
        return ready, own, leases

    def _published_length(self, request_id: str) -> int:
        return min(
            self.single_type_managers[gid].num_cached_block.get(request_id, 0)
            * self.group_block_sizes[gid]
            for gid in self._late_group_ids
        )

    def _add_orphans(
        self,
        request: Request,
        checkpoints: dict[int, dict[int, KVCacheBlock]],
        start: int,
        end: int,
    ) -> list[KVCacheBlock]:
        """Reuse states that lost their attention KV, now that it is back.
        Returns the references to drop after the commit."""
        leases: list[KVCacheBlock] = []
        step = self.layout.alignment
        for position in range(round_down(start, step) + step, end + 1, step):
            if position not in checkpoints and (
                states := self.snapshot_cache.orphan_states(
                    request.block_hashes, position
                )
            ):
                checkpoints[position] = states
                leases += states.values()
        self.block_pool.touch(leases)
        return leases

    def commit_late(self, request: Request) -> None:
        """More of a live request's attention KV has been published."""
        rid = request.request_id
        if self._published_length(rid) > self._late_published.get(rid, 0):
            self._commit_snapshots(request)

    def finish_late(
        self, request: Request, published: Mapping[int, list[KVCacheBlock]]
    ) -> None:
        """Commit a freed request's last snapshots, now that no more of its
        attention KV will be published."""
        late = self._late_finishes.pop(id(request), None)
        if late is None:
            return
        cache = self.snapshot_cache
        end = min(
            len(published.get(gid, ())) * self.group_block_sizes[gid]
            for gid in self._late_group_ids
        )
        for gid, blocks in published.items():
            late.tables[gid] = blocks
        checkpoints = late.checkpoints.copy()
        late.leases += self._add_orphans(request, checkpoints, late.published, end)
        self._commit_at(
            late.cache_id,
            request,
            sorted(
                p
                for p, states in checkpoints.items()
                if p <= end and self._has_states(request, p, states)
            ),
            cache.committed_length(late.cache_id),
            late.tables,
            checkpoints,
        )
        pool = self.block_pool
        pool.free_blocks(late.leases)
        self._evict_unused(late.checkpoints)
        pool.release_cache_held(late.finish(late.cache_id))

    def _publish_blocks(
        self,
        request: Request,
        num_cacheable_tokens: int,
        prompt_boundaries: tuple[int, int],
    ) -> None:
        rid = request.request_id
        if (
            not self.enable_partial_hash_hits
            and self._checked_windows.get(rid) == num_cacheable_tokens
        ):
            # No group can publish another full block before the next
            # scheduler boundary.
            return
        super()._publish_blocks(request, num_cacheable_tokens, prompt_boundaries)
        if self.layout.pending_group_ids and rid not in self._checkpoints:
            return
        self._commit_snapshots(request)

    def _cache_windows_on_free(
        self, request: Request, tables: Sequence[list[KVCacheBlock]], boundary: int
    ) -> None:
        """Hash the windows ending at the same boundary as the decode state."""
        if not boundary:
            return
        for gid, group in self.layout.state_groups.items():
            if gid in self.layout.pending_group_ids:
                continue
            bs = self.group_block_sizes[gid]
            start, end = group.get_required_context_block_range(boundary, boundary)
            blocks = tables[gid]
            if end > len(blocks):
                continue
            missing = [b.block_hash is None for b in blocks[start:end]]
            if not any(missing):
                continue
            self.snapshot_cache.pools[gid].cache_full_blocks(
                request=request,
                blocks=blocks,
                num_cached_blocks=start,
                num_full_blocks=end,
                block_size=bs,
                kv_cache_group_id=gid,
                block_mask=missing,
                materialized=True,
            )

    def _completed_turn(self, request: Request) -> bool:
        return bool(self.layout.pending_group_ids) and request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        )

    def _keep_kv_only(self, request: Request) -> bool:
        """A dedicated consumer receives fresh recurrent state on the next turn."""
        return (
            self._completed_turn(request)
            and self.retention_interval == 0
            and not self._late_group_ids
            and not request.has_failed_kv_load
            and self.snapshot_cache.uses_remote_state(request.request_id)
        )

    def cache_retained_blocks(self, request: Request) -> None:
        if not self._keep_kv_only(request):
            super().cache_retained_blocks(request)

    def _finish_request(self, request: Request) -> Callable[[str], Released]:
        """Commit while the managers still hold the blocks. Returns the call
        that drops the request from the cache."""
        cache = self.snapshot_cache
        tables = self.get_blocks(request.request_id)
        # Hash lookahead can leave a computed tail without a prefix key.
        processed = min(
            request.num_processed_tokens,
            len(request.block_hashes) * self.layout.hash_block_size,
        )
        completed_turn_hashes = None
        boundary = round_down(processed, self.scheduler_block_size)
        if self._keep_kv_only(request):
            # The connector can reuse only a scheduler-aligned prefix.
            if boundary > cache.committed_length(request.request_id):
                released = cache.commit(
                    request.request_id,
                    prefix_hash=self.layout.key(request.block_hashes, boundary),
                    position=boundary,
                    block_tables=tables,
                    state_blocks=None,
                )
                self.block_pool.release_cache_held(released)
        else:
            for manager in self.single_type_managers:
                manager.cache_blocks_on_free(request)
            self._cache_windows_on_free(request, tables, boundary)
            self._commit_snapshots(request, tables, final_length=processed)
            if self._completed_turn(request):
                completed_turn_hashes = request.block_hashes
        if cache.sub_block:
            self._discard_unused_hashes(tables)
        return partial(
            cache.finish_request,
            completed_turn_hashes=completed_turn_hashes,
            shared_prefix_boundary=request.shared_prefix_boundary,
            sparse_prompt_end=(
                request.num_prompt_tokens
                if self.retention_interval == 0
                and self.layout.bounded_windows
                and not cache.sub_block
                and not self.layout.tail_groups
                and not self.block_pool.num_hash_lookahead_tokens
                else 0
            ),
        )

    def _discard_unused_hashes(self, tables: Sequence[list[KVCacheBlock]]) -> None:
        cache = self.snapshot_cache
        for gid in self.layout.cacheable_group_ids:
            pool = cache.pools[gid]
            bs = self.group_block_sizes[gid]
            for i, block in enumerate(tables[gid]):
                if block.cache_ref_cnt and (
                    block.block_hash_num_tokens != (i + 1) * bs
                    or len(pool.block_keys(block)) > 1
                ):
                    pool.retain_block_hashes(block, cache.kept_keys(block))

    def _lease_late(
        self,
        request: Request,
        checkpoints: dict[int, dict[int, KVCacheBlock]],
        finish: Callable[[str], Released],
    ) -> None:
        """Keep what the request's last snapshots need after it is freed."""
        cache = self.snapshot_cache
        start = cache.committed_length(request.request_id)
        leases = [block for states in checkpoints.values() for block in states.values()]
        tables = [list(table) for table in self.get_blocks(request.request_id)]
        others: list[KVCacheBlock] = []
        for gid in self.layout.kv_group_ids:
            if gid not in self._late_group_ids:
                bs = self.group_block_sizes[gid]
                others += tables[gid][start // bs : max(checkpoints) // bs]
        self.block_pool.touch(others)
        self._late_finishes[id(request)] = _LateFinish(
            cache.detach(request.request_id),
            finish,
            checkpoints,
            tables,
            leases + others,
            self._late_published.get(request.request_id, 0),
        )

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        rid = request.request_id
        finish = self._finish_request(request)
        checkpoints = self._late_checkpoints.pop(rid, None)
        if checkpoints is not None:
            self._lease_late(request, checkpoints, finish)
        tables = [m.pop_blocks_for_free(rid) for m in self.single_type_managers]
        self._late_published.pop(rid, None)
        if checkpoints is None:
            self.block_pool.release_cache_held(finish(rid))
        elif not any(
            getattr(self.single_type_managers[gid], "publishes_after_free", False)
            for gid in self._late_group_ids
        ):
            self.finish_late(request, {})
        return list(chain.from_iterable(reversed(trim_null_head(t)) for t in tables))
