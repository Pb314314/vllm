# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The snapshot decisions of fork PR #44 at 17efcf8ace, the differential
oracle for `test_mooncake_store_snapshot_gate.py` (not collected).

Copied verbatim from `scheduler.py` (`_snapshot_positions`,
`_snapshot_stored_windows`, `_snapshot_commit`), `coordinator.py`
(`snapshot_kv_blocks`, `window_blocks`, `load_mask`, `store_mask`,
`lookup_mask` and the hit search they run) and `worker.py`
(`_snapshot_nodes`, `_kv_prefix_nodes`, `_node_kind`, `_commit_snapshots`),
as free functions: `self` becomes the
coordinator, the `_SnapshotReq` facts and the chain's parent (`parent`, which
#44 kept on the record), or the rank-0 worker, whose unchanged helpers
(`_snapshot_keys`, `_snapshot_id`, `_prefix_commit`, `_live_snapshot_parent`,
stats) it calls. The masks are copied too, so the oracle does not run the code
it checks. Two coordinator pieces F1 deleted are copied too: the all-present
pool (`ExternalCachedBlockPool(hbs)`, now `_AllPresentPool`) and
`window_group_ids` (now `_window_group_ids(coord)`). Delete with the gate once
F2 lands.
"""

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import cast

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    ExternalCachedBlockPool,
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.prefix_index import (
    MooncakePrefixIndex,
    PrefixIndexStatus,
    PrefixNode,
    PrefixNodeKind,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    ManagerConfig,
    get_reusable_prefix_length,
    prefix_lookup_groups,
)

REF_SHA = "17efcf8ace0eaa2bfe2148c9e511f069e18257c8"

_PREFIX_COMMIT_REJECTED = (
    PrefixIndexStatus.OBJECT_NOT_FOUND,
    PrefixIndexStatus.PARENT_NOT_FOUND,
    PrefixIndexStatus.LIMIT,
)


@dataclass
class Ref44Commit:
    """#44's `SnapshotCommit`."""

    req_id: str
    parent: int
    positions: list[int]
    block_hashes: Sequence[BlockHash]
    checkpoints: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# coordinator.py
# ---------------------------------------------------------------------------


class _AllPresentPool:
    """`ExternalCachedBlockPool(hash_block_size)` (`exists=None`)."""

    def __init__(self, hash_block_size: int) -> None:
        self.hash_block_size = hash_block_size
        self.null_block = KVCacheBlock(block_id=0)
        self._present_block = KVCacheBlock(block_id=1)

    def get_cached_block(
        self, block_hash: BlockHash, group_ids: list[int]
    ) -> list[KVCacheBlock]:
        return [self._present_block] * len(group_ids)


def _window_group_ids(coord: MooncakeStoreCoordinator) -> set[int]:
    return {
        group_id
        for group_id, group in enumerate(coord.kv_cache_groups)
        if group_id not in coord.mamba_group_ids
        and not issubclass(group.manager_cls, FullAttentionManager)
    }


def _coverage_config(config: ManagerConfig) -> ManagerConfig:
    if (
        isinstance(config.params, SlidingWindowManager.Params)
        and config.params.extra_retained_tokens
    ):
        return config.replace_params(
            sliding_window=config.params.sliding_window
            + config.params.extra_retained_tokens,
            extra_retained_tokens=0,
        )
    return config


def _attention_groups(coord: MooncakeStoreCoordinator):
    attention_groups = [
        g._replace(manager_config=_coverage_config(g.manager_config))
        for g in prefix_lookup_groups(coord.kv_cache_groups)
    ]
    attention_groups.sort(
        key=lambda g: not issubclass(g.manager_cls, FullAttentionManager)
    )
    return attention_groups


def _find_hit_blocks(
    coord: MooncakeStoreCoordinator,
    block_hashes: Sequence[BlockHash],
    max_length: int,
    cached_block_pool: ExternalCachedBlockPool,
) -> tuple[tuple[list[KVCacheBlock], ...], int]:
    attention_groups = _attention_groups(coord)
    alignment_tokens = coord.hit_alignment_tokens
    if len(attention_groups) == 1:
        manager_config, block_size, group_ids = attention_groups[0]
        manager_cls = manager_config.manager_cls
        hit_blocks, hit_length = manager_cls.find_longest_cache_hit(
            block_hashes=block_hashes,  # type: ignore[arg-type]
            max_length=max_length,
            kv_cache_group_ids=group_ids,
            block_pool=cast(BlockPool, cached_block_pool),
            block_size=block_size,
            manager_config=manager_config,
            alignment_tokens=alignment_tokens,
        )
        num_groups = len(coord.kv_cache_groups)
        blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
        for gid, blks in zip(group_ids, hit_blocks, strict=True):
            blocks_by_group[gid] = blks
        return tuple(blocks_by_group), hit_length

    num_groups = len(coord.kv_cache_groups)
    hit_length = max_length
    hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups

    is_simple_hybrid = len(attention_groups) == 2 and issubclass(
        attention_groups[0].manager_cls, FullAttentionManager
    )

    while True:
        curr_hit_length = hit_length

        for manager_config, block_size, group_ids in attention_groups:
            manager_cls = manager_config.manager_cls
            first_group_id = group_ids[0]
            cached = hit_blocks_by_group[first_group_id]
            if issubclass(manager_cls, FullAttentionManager) and cached is not None:
                continue

            hit_blocks, _new_hit_length = manager_cls.find_longest_cache_hit(
                block_hashes=block_hashes,  # type: ignore[arg-type]
                max_length=curr_hit_length,
                kv_cache_group_ids=group_ids,
                block_pool=cast(BlockPool, cached_block_pool),
                block_size=block_size,
                manager_config=manager_config,
                alignment_tokens=alignment_tokens,
            )
            curr_hit_length = _new_hit_length
            for gid, blocks in zip(group_ids, hit_blocks, strict=True):
                hit_blocks_by_group[gid] = blocks

        if curr_hit_length >= hit_length:
            break
        hit_length = curr_hit_length
        if is_simple_hybrid:
            break

    for group in attention_groups:
        if not issubclass(group.manager_cls, FullAttentionManager):
            continue
        num_blocks = cdiv(hit_length, group.block_size)
        for group_id in group.group_ids:
            full_blks = hit_blocks_by_group[group_id]
            assert full_blks is not None
            del full_blks[num_blocks:]

    return (
        tuple(blks if blks is not None else [] for blks in hit_blocks_by_group),
        hit_length,
    )


def load_mask(
    coord: MooncakeStoreCoordinator, block_hashes: Sequence[BlockHash], token_len: int
) -> tuple[list[bool], ...]:
    pool = _AllPresentPool(coord.hash_block_size)
    blocks_per_group, _ = _find_hit_blocks(coord, block_hashes, token_len, pool)
    return tuple(
        [blk is not pool.null_block for blk in blocks] for blocks in blocks_per_group
    )


def find_longest_cache_hit(
    coord: MooncakeStoreCoordinator,
    block_hashes: Sequence[BlockHash],
    max_length: int,
    cached_block_pool: ExternalCachedBlockPool,
) -> tuple[tuple[list[bool], ...], int]:
    blocks_per_group, hit_length = _find_hit_blocks(
        coord, block_hashes, max_length, cached_block_pool
    )
    masks = tuple(
        [blk is not cached_block_pool.null_block for blk in blocks]
        for blocks in blocks_per_group
    )
    return masks, hit_length


def lookup_mask(
    coord: MooncakeStoreCoordinator, aligned_token_len: int
) -> tuple[list[bool] | None, ...]:
    masks: list[list[bool] | None] = []
    for g in coord.kv_cache_groups:
        end_block = aligned_token_len // g.block_size
        masks.append(
            g.manager_cls.reachable_block_mask(
                start_block=0,
                end_block=end_block,
                alignment_tokens=coord.lcm_block_size,
                block_size=g.block_size,
                manager_config=_coverage_config(g.manager_config),
                retention_interval=None,
                reachable_boundaries=(),
                dcp_world_size=1,
            )
        )
    return tuple(masks)


def store_mask(
    coord: MooncakeStoreCoordinator,
    aligned_token_len: int,
    start_token: int = 0,
    num_prompt_tokens: int | None = None,
) -> tuple[list[bool] | None, ...]:
    mask_alignment = coord.hit_alignment_tokens
    assert aligned_token_len % mask_alignment == 0
    reachable_boundaries = (
        ()
        if num_prompt_tokens is None
        else replay_boundaries(
            num_prompt_tokens,
            num_hash_lookahead_tokens=coord.num_hash_lookahead_tokens,
        )
    )
    masks: list[list[bool] | None] = []
    for g_idx, g in enumerate(coord.kv_cache_groups):
        end_block = aligned_token_len // g.block_size
        start_block = min(end_block, max(0, cdiv(start_token, g.block_size)))
        if g_idx in coord.mamba_group_ids:
            masks.append([False] * (end_block - start_block))
            continue
        mask = g.manager_cls.reachable_block_mask(
            start_block=start_block,
            end_block=end_block,
            alignment_tokens=coord.lcm_block_size,
            block_size=g.block_size,
            manager_config=_coverage_config(g.manager_config),
            retention_interval=coord.retention_interval,
            reachable_boundaries=reachable_boundaries,
            dcp_world_size=1,
        )
        if mask is not None:
            assert len(mask) == end_block - start_block
        masks.append(mask)
    return tuple(masks)


def snapshot_kv_blocks(
    coord: MooncakeStoreCoordinator,
    block_hashes: Sequence[BlockHash],
    parent: int,
    m: int,
) -> list[tuple[int, int]]:
    blocks = []
    for group_id, mask in enumerate(load_mask(coord, block_hashes, m)):
        if group_id in coord.mamba_group_ids:
            continue
        start = 0 if group_id in _window_group_ids(coord) else parent
        block_size = coord.kv_cache_groups[group_id].block_size
        for block_idx, needed in enumerate(mask):
            num_tokens = min((block_idx + 1) * block_size, m)
            if needed and num_tokens > start:
                blocks.append((group_id, num_tokens))
    return blocks


def window_blocks(
    coord: MooncakeStoreCoordinator, block_hashes: Sequence[BlockHash], m: int
) -> list[tuple[int, int]]:
    pool = _AllPresentPool(coord.hash_block_size)
    blocks = []
    for manager_config, block_size, group_ids in _attention_groups(coord):
        if group_ids[0] not in _window_group_ids(coord):
            continue
        hit_blocks, _ = manager_config.manager_cls.find_longest_cache_hit(
            block_hashes=block_hashes,  # type: ignore[arg-type]
            max_length=m,
            kv_cache_group_ids=group_ids,
            block_pool=cast(BlockPool, pool),
            block_size=block_size,
            manager_config=manager_config,
            alignment_tokens=coord.hit_alignment_tokens,
        )
        null = pool.null_block
        for group_id, group_blocks in zip(group_ids, hit_blocks, strict=True):
            start = group_blocks.count(null)
            if null in group_blocks[start:]:
                blocks.extend(
                    (group_id, i)
                    for i, block in enumerate(group_blocks)
                    if block is not null
                )
            else:
                blocks.extend((group_id, i) for i in range(start, len(group_blocks)))
    return blocks


# ---------------------------------------------------------------------------
# scheduler.py
# ---------------------------------------------------------------------------


def snapshot_positions(
    coord: MooncakeStoreCoordinator,
    granularity: int,
    unit: int,
    kv_prefix: bool,
    num_state_groups: int,
    rec,
    parent: int,
) -> list[int]:
    if kv_prefix:
        top = rec.kv_end // granularity * granularity
        ends = [*range((parent // unit + 1) * unit, top + 1, unit)]
        prompt_end = (
            max(0, rec.num_prompt_tokens - coord.num_hash_lookahead_tokens)
            // granularity
            * granularity
        )
        if rec.finished and not rec.jobs:
            end = top
        else:
            end = prompt_end if top >= prompt_end else 0
        if end > (ends[-1] if ends else parent):
            ends.append(end)
        return ends
    lcm = coord.lcm_block_size
    num_groups = num_state_groups
    if num_groups:
        candidates: Iterable[int] = (
            p for p, groups in rec.states.items() if len(groups) == num_groups
        )
    else:
        first = (parent // granularity + 1) * granularity
        candidates = {*range(first, rec.kv_end + 1, granularity), *rec.tails}
    positions = sorted(
        p
        for p in candidates
        if p > parent
        and p % granularity == 0
        and (
            (p <= rec.kv_end and p % lcm == 0)
            or (p in rec.tails and p // lcm * lcm <= rec.kv_end)
        )
    )
    if _window_group_ids(coord) and positions:
        positions = snapshot_stored_windows(coord, rec, positions, parent)
    return positions


def snapshot_stored_windows(
    coord: MooncakeStoreCoordinator, rec, positions: list[int], parent: int
) -> list[int]:
    lcm = coord.lcm_block_size
    alignment = coord.hit_alignment_tokens
    stored: dict[int, set[int]] = {g: set() for g in _window_group_ids(coord)}
    dense_end = 0
    for prefill_end, kv_end in rec.saved.items():
        end = kv_end // alignment * alignment
        masks = store_mask(coord, end, num_prompt_tokens=prefill_end)
        if all(masks[g] is None for g in stored):
            dense_end = max(dense_end, end)
            continue
        for g, blocks in stored.items():
            mask = masks[g]
            n = end // coord.kv_cache_groups[g].block_size
            blocks.update(i for i in range(n) if mask is None or mask[i])
    if parent:
        for g, i in window_blocks(coord, rec.block_hashes, parent):
            stored[g].add(i)

    def has(p: int, g: int, i: int) -> bool:
        block_size = coord.kv_cache_groups[g].block_size
        return (
            (i + 1) * block_size <= dense_end
            or i in stored[g]
            or (p in rec.tails and i * block_size >= p // lcm * lcm)
        )

    out = []
    for p in positions:
        if p <= dense_end:
            out.append(p)
            continue
        if not all(
            has(p, g, p // coord.kv_cache_groups[g].block_size - 1) for g in stored
        ):
            continue
        window = window_blocks(coord, rec.block_hashes, p)
        if all(has(p, g, i) for g, i in window):
            out.append(p)
    return out


def snapshot_commit(
    coord: MooncakeStoreCoordinator,
    granularity: int,
    unit: int,
    kv_prefix: bool,
    num_state_groups: int,
    hash_block_size: int,
    req_id: str,
    rec,
    parent: int,
) -> Ref44Commit | None:
    """#44's `_snapshot_commit`; the caller sets its parent to the last
    position."""
    positions = snapshot_positions(
        coord, granularity, unit, kv_prefix, num_state_groups, rec, parent
    )
    if not positions:
        return None
    prompt_end = get_reusable_prefix_length(
        rec.num_prompt_tokens,
        num_hash_lookahead_tokens=coord.num_hash_lookahead_tokens,
        alignment_tokens=hash_block_size,
    )
    return Ref44Commit(
        req_id,
        parent,
        positions,
        rec.block_hashes[: positions[-1] // hash_block_size],
        [p for p in positions if p in rec.junctions and p < prompt_end],
    )


# ---------------------------------------------------------------------------
# worker.py
# ---------------------------------------------------------------------------


def snapshot_nodes(
    worker, index: MooncakePrefixIndex, job: Ref44Commit, parent: int
) -> list[PrefixNode]:
    hashes = job.block_hashes
    ends = [p for p in job.positions if p > parent]
    if not ends:
        return []

    def keys(blocks: Iterable[tuple[int, int]]) -> list[str]:
        return [
            key
            for group_id, num_tokens in blocks
            for key in worker._snapshot_keys(group_id, num_tokens, hashes)
        ]

    if index.resume == "node":
        return kv_prefix_nodes(worker, job, parent, ends, keys, index.max_node_entries)
    nodes: list[PrefixNode] = []
    cap = index.max_node_entries
    for end in ends:
        node_id = worker._snapshot_id(hashes, end)
        parent_id = worker._snapshot_id(hashes, parent)
        kv: list[str] = []
        window: list[str] = []
        tail = keys((group_id, end) for group_id in worker.coord.mamba_group_ids)
        for group_id, num_tokens in snapshot_kv_blocks(
            worker.coord, hashes, parent, end
        ):
            block_keys = worker._snapshot_keys(group_id, num_tokens, hashes)
            if group_id in _window_group_ids(worker.coord):
                window += block_keys
                continue
            if num_tokens == end and end % worker.token_dbs[group_id].chunk_size:
                n = len(worker._lookup_key_prefixes[group_id])
                tail += block_keys[-n:]
                block_keys = block_keys[:-n]
            kv += block_keys
        if len(tail) + len(window) <= cap:
            tail += window
        else:
            kv = window + kv
        num_segments = 0
        while kv and len(kv) + len(tail) > cap:
            segment = node_id + b"#%d" % num_segments
            nodes.append(PrefixNode(segment, parent_id, kv[:cap], resumable=False))
            kv, parent_id = kv[cap:], segment
            num_segments += 1
        nodes.append(PrefixNode(node_id, parent_id, kv, tail, kind=node_kind(job, end)))
        parent = end
    return nodes


def node_kind(job: Ref44Commit, position: int) -> PrefixNodeKind:
    return "checkpoint" if position in job.checkpoints else "tip"


def kv_prefix_nodes(
    worker,
    job: Ref44Commit,
    parent: int,
    ends: list[int],
    keys: Callable[[Iterable[tuple[int, int]]], list[str]],
    max_entries: int,
) -> list[PrefixNode]:
    hashes = job.block_hashes
    g = worker._snapshot_layout.granularity
    steps = range(parent + g, ends[-1] + 1, g)
    step_blocks: list[list[tuple[int, int]]] = [[] for _ in steps]
    for block in snapshot_kv_blocks(worker.coord, hashes, parent, ends[-1]):
        step_blocks[(block[1] - parent - 1) // g].append(block)
    cuts = set(ends[:-1])
    groups: list[tuple[list[int], list[str]]] = [([], [])]
    for step, blocks in zip(steps, step_blocks):
        node_steps, node_keys = groups[-1]
        step_keys = keys(blocks)
        if node_steps and (
            len(node_keys) + len(step_keys) + len(node_steps) > max_entries
        ):
            node_steps, node_keys = [], []
            groups.append((node_steps, node_keys))
        node_steps.append(step)
        node_keys += step_keys
        if step in cuts:
            groups.append(([], []))
    nodes: list[PrefixNode] = []
    for node_steps, node_keys in groups:
        nodes.append(
            PrefixNode(
                id=worker._snapshot_id(hashes, node_steps[-1]),
                parent=worker._snapshot_id(hashes, parent),
                keys=node_keys,
                aliases=[worker._snapshot_id(hashes, p) for p in node_steps[:-1]],
                kind=node_kind(job, node_steps[-1]),
            )
        )
        parent = node_steps[-1]
    return nodes


def commit_snapshots(worker, job: Ref44Commit) -> None:
    index = worker._prefix_index
    if index is None:
        return
    start = time.perf_counter()
    nodes = snapshot_nodes(worker, index, job, job.parent)
    replies = worker._prefix_commit(index, nodes)
    if replies and replies[0].status is PrefixIndexStatus.PARENT_NOT_FOUND:
        parent = worker._live_snapshot_parent(index, job)
        nodes = snapshot_nodes(worker, index, job, parent)
        replies = worker._prefix_commit(index, nodes)
    if worker._prefix_index is not index or not nodes:
        return
    failed = [r for r in replies if not r.ok]
    rejected = all(r.status in _PREFIX_COMMIT_REJECTED for r in failed)
    worker._record_kv_connector_operation(
        "prefix_commit",
        time.perf_counter() - start,
        len(nodes),
        status="ok" if not failed else "rejected" if rejected else "error",
        num_failed_keys=len(failed),
    )
    if failed:
        worker._warn_prefix_index(
            "rejected" if rejected else "commit_error",
            "Mooncake prefix index %s did not commit %d of %d snapshots (first: %s)",
            index.name,
            len(failed),
            len(nodes),
            failed[0].describe(),
        )
