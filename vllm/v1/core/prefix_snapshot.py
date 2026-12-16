# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshots: resumable prompt prefixes named by their content.

A snapshot at position `m` is the first `m` tokens of a request, at a position
the engine can resume from. Its id is the namespace plus the chained block hash
that ends at `m`, so the engine, a router and a remote KV store each compute
the same id from the prompt alone. A router reads the parameters it needs
from `GET /snapshot/layout`.

With hash lookahead `L > 0` (MTP drafters), the block hash ending at `m` also
covers tokens `[m, m + L)` (see `get_request_block_hasher`), so an id names
the first `m + L` tokens, not only the first `m`.
"""

import bisect
import hashlib
import json
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from vllm.config import VllmConfig
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.kv_cache_utils import (
    _NON_CRYPTO_HASH_FUNCTIONS,
    BlockHash,
    KVCacheBlock,
    is_mamba_group,
    resolve_none_hash_seed,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    ManagerConfig,
    get_reusable_prefix_length,
    prefix_lookup_groups,
)

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.store.interface import KVKey
    from vllm.distributed.kv_transfer.kv_connector.store.snapshots import (
        SnapshotInfo,
    )
    from vllm.v1.core.block_pool import BlockPool

SnapshotResume = Literal["state", "kv_prefix"]


@dataclass(frozen=True, slots=True)
class SnapshotGroup:
    """How a resume reads one store group (design `layout.groups`)."""

    # The KV cache group id (`KVKey.group_id`).
    group_id: int
    # `prefix`: the whole prefix, read by every deeper resume (full
    # attention). `tail`: only what a resume at exactly the position loads,
    # a state or a window.
    role: Literal["prefix", "tail"]
    # A `tail` group whose resume reads a handed-off state (Mamba), not
    # blocks of the prefix.
    state: bool
    # DCP-resolved: the tokens of one block-table entry.
    block_size: int
    # With the window an external hit restores (`coverage_manager_config`).
    manager_config: ManagerConfig


@dataclass(frozen=True, slots=True)
class SnapshotGroups:
    """A store's groups and the hit search over them."""

    groups: tuple[SnapshotGroup, ...]
    # Group ids of each joint cache-hit lookup, full attention first.
    lookups: tuple[tuple[int, ...], ...]
    scheduler_block_size: int
    # The alignment of hits: the hash block with partial hash hits, else the
    # scheduler block.
    hit_alignment: int
    retention_interval: int | None


@dataclass(frozen=True, slots=True)
class SnapshotLayout:
    """What a router needs to name this engine's snapshots."""

    # Prefix of every snapshot id; differs when the model, the KV layout or
    # the hash parameters differ.
    namespace: str
    # Tokens between candidate snapshot positions (g).
    granularity: int
    hash_block_size: int
    hash_algo: str
    none_hash: bytes
    # Tokens after each hashed block that its hash also covers.
    lookahead: int
    # `kv_prefix`: resumable at every multiple of g that the cached KV
    # covers. `state`: resumable only where a state (e.g. Mamba) is saved.
    resume: SnapshotResume
    # For stores only, so neither in `to_json` nor in the namespace: the
    # store's groups, and (`kv_prefix`) the tokens between declared records.
    groups: SnapshotGroups | None = None
    node_unit: int = 0

    def to_json(self, epoch: int) -> dict[str, Any]:
        """The `GET /snapshot/layout` body."""
        return {
            "namespace": self.namespace,
            "granularity": self.granularity,
            "hash_block_size": self.hash_block_size,
            "hash_algo": self.hash_algo,
            "none_hash": self.none_hash.hex(),
            "lookahead": self.lookahead,
            "resume": self.resume,
            "epoch": epoch,
        }


def get_snapshot_layout(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> SnapshotLayout | None:
    """The snapshot layout of an engine, from its resolved KV cache config.

    Snapshot positions are where prefix-cache hits land, the KV cache config's
    `cache_hit_alignment_tokens`. Returns None when the engine has no
    snapshots: it computes no block hashes (no prefix caching and no KV
    connector), the KV cache config is unresolved, no group is prefix
    cacheable, or the hash algorithm is not cryptographic. Publishing the
    `NONE_HASH` of a non-cryptographic algorithm would let clients build
    colliding blocks (see `init_none_hash`).

    Args:
        vllm_config: The engine's config.
        kv_cache_config: The KV cache config after the engine core resolved
            `hash_block_size` and `cache_hit_alignment_tokens`.

    """
    cache_config = vllm_config.cache_config
    if not (
        cache_config.enable_prefix_caching or vllm_config.kv_transfer_config is not None
    ):
        return None
    hash_block_size = kv_cache_config.hash_block_size
    granularity = kv_cache_config.cache_hit_alignment_tokens
    groups = kv_cache_config.prefix_cacheable_groups
    if hash_block_size is None or granularity is None or not groups:
        return None
    hash_fn = get_hash_fn_by_name(cache_config.prefix_caching_hash_algo)
    if hash_fn in _NON_CRYPTO_HASH_FUNCTIONS:
        return None
    none_hash = BlockHash(hash_fn(resolve_none_hash_seed(hash_fn)))
    resume: SnapshotResume = (
        "kv_prefix"
        if all(issubclass(g.manager_cls, FullAttentionManager) for g in groups)
        else "state"
    )
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    identity = {
        "model": model_config.model,
        "revision": model_config.revision,
        "quantization": model_config.quantization,
        "dtype": str(model_config.dtype),
        "parallel": [
            parallel_config.tensor_parallel_size,
            parallel_config.pipeline_parallel_size,
            parallel_config.prefill_context_parallel_size,
            parallel_config.decode_context_parallel_size,
        ],
        "groups": [
            [
                g.manager_cls.__name__,
                g.block_size,
                g.dcp_sharded,
                sorted({repr(spec) for spec in g.kv_cache_specs.values()}),
            ]
            for g in kv_cache_config.kv_cache_groups
        ],
        "hash": [
            cache_config.prefix_caching_hash_algo,
            none_hash.hex(),
            hash_block_size,
            vllm_config.num_hash_lookahead_tokens,
        ],
        "snapshot": [granularity, resume],
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    return SnapshotLayout(
        namespace="vllm-" + digest.hexdigest()[:24],
        granularity=granularity,
        hash_block_size=hash_block_size,
        hash_algo=cache_config.prefix_caching_hash_algo,
        none_hash=none_hash,
        lookahead=vllm_config.num_hash_lookahead_tokens,
        resume=resume,
    )


def snapshot_id(
    namespace: str, block_hashes: Sequence[BlockHash], m: int, hash_block_size: int
) -> str:
    """The id of the snapshot at position `m`: `{namespace}/{hex}`, where `hex`
    is the block hash ending at `m`. Empty for `m == 0`.

    Args:
        namespace: `SnapshotLayout.namespace`.
        block_hashes: The request's block hashes, chained from the first
            token at `hash_block_size` tokens per hash.
        m: A multiple of `hash_block_size`, at most
            `len(block_hashes) * hash_block_size`.
        hash_block_size: Tokens per block hash.

    """
    if m == 0:
        return ""
    return f"{namespace}/{bytes(block_hashes[m // hash_block_size - 1]).hex()}"


def snapshot_top(num_tokens: int, num_block_hashes: int, layout: SnapshotLayout) -> int:
    """The deepest snapshot position a request of `num_tokens` tokens can
    resume at: the engine computes at least one token, and the last
    `lookahead` tokens are not hashed yet. Matches the scheduler's
    `get_reusable_prefix_length`."""
    top = get_reusable_prefix_length(
        num_tokens, layout.lookahead, alignment_tokens=layout.granularity
    )
    hashed = num_block_hashes * layout.hash_block_size
    return min(top, hashed // layout.granularity * layout.granularity)


def snapshot_candidates(
    block_hashes: Sequence[BlockHash], num_tokens: int, layout: SnapshotLayout
) -> list[tuple[int, str]]:
    """Every `(position, snapshot id)` a request can resume at, shallowest
    first: positions `g, 2g, ...` up to `snapshot_top`."""
    g = layout.granularity
    return [
        (m, snapshot_id(layout.namespace, block_hashes, m, layout.hash_block_size))
        for m in range(g, snapshot_top(num_tokens, len(block_hashes), layout) + 1, g)
    ]


def next_snapshot_epoch(epoch: int = 0) -> int:
    """A new engine epoch: the wall clock in milliseconds, and always above
    `epoch`, so that it also differs from the epochs of earlier engines."""
    return max(epoch + 1, time.time_ns() // 1_000_000)


def coverage_manager_config(config: ManagerConfig) -> ManagerConfig:
    """The config whose window covers every block an external hit restores.

    An external SWA hit allocates the MTP re-prefill tail
    (`extra_retained_tokens`) below the window, so lookup, load and store
    must cover it too, as the offloading connector does.
    """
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


def snapshot_groups(
    kv_cache_groups: Sequence[KVCacheGroup],
    scheduler_block_size: int,
    hit_alignment: int,
    retention_interval: int | None,
    group_ids: Sequence[int] | None = None,
) -> SnapshotGroups:
    """The roles and hit search of a store's (prefix-cacheable, DCP-resolved)
    groups; `group_ids` are their KV cache group ids (default: their
    indices)."""
    if group_ids is None:
        group_ids = range(len(kv_cache_groups))
    lookups = sorted(
        prefix_lookup_groups(kv_cache_groups),
        key=lambda g: not issubclass(g.manager_cls, FullAttentionManager),
    )
    return SnapshotGroups(
        groups=tuple(
            SnapshotGroup(
                group_id=group_id,
                role="prefix"
                if issubclass(g.manager_cls, FullAttentionManager)
                else "tail",
                state=is_mamba_group(g),
                block_size=g.block_size,
                manager_config=coverage_manager_config(g.manager_config),
            )
            for group_id, g in zip(group_ids, kv_cache_groups, strict=True)
        ),
        lookups=tuple(tuple(lookup.group_ids) for lookup in lookups),
        scheduler_block_size=scheduler_block_size,
        hit_alignment=hit_alignment,
        retention_interval=retention_interval,
    )


class _HeldPool:
    """A block pool that holds every block (duck-typed `BlockPool`)."""

    def __init__(self, hash_block_size: int):
        self.hash_block_size = hash_block_size
        self.null_block = KVCacheBlock(block_id=0)
        self._block = KVCacheBlock(block_id=1)

    def get_cached_block(
        self, block_hash: BlockHash, group_ids: list[int]
    ) -> list[KVCacheBlock]:
        return [self._block] * len(group_ids)


def snapshot_hit_blocks(
    groups: SnapshotGroups,
    block_hashes: Sequence[BlockHash],
    max_length: int,
    block_pool: Any,
) -> tuple[tuple[list[KVCacheBlock], ...], int]:
    """Each group's hit blocks and the hit length over `block_pool` (any
    object with `BlockPool.get_cached_block`, `null_block` and
    `hash_block_size`), converged as `HybridKVCacheCoordinator` does."""
    pool = cast("BlockPool", block_pool)
    alignment_tokens = groups.hit_alignment
    num_groups = len(groups.groups)
    lookups = [
        (groups.groups[ids[0]].manager_config, groups.groups[ids[0]].block_size, ids)
        for ids in groups.lookups
    ]
    if len(lookups) == 1:
        manager_config, block_size, group_ids = lookups[0]
        hit_blocks, hit_length = manager_config.manager_cls.find_longest_cache_hit(
            block_hashes=block_hashes,  # type: ignore[arg-type]
            max_length=max_length,
            kv_cache_group_ids=list(group_ids),
            block_pool=pool,
            block_size=block_size,
            manager_config=manager_config,
            alignment_tokens=alignment_tokens,
        )
        blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
        for gid, blocks in zip(group_ids, hit_blocks, strict=True):
            blocks_by_group[gid] = blocks
        return tuple(blocks_by_group), hit_length

    hit_length = max_length
    hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups
    is_simple_hybrid = len(lookups) == 2 and issubclass(
        lookups[0][0].manager_cls, FullAttentionManager
    )
    while True:
        curr_hit_length = hit_length
        for manager_config, block_size, group_ids in lookups:
            manager_cls = manager_config.manager_cls
            if (
                issubclass(manager_cls, FullAttentionManager)
                and hit_blocks_by_group[group_ids[0]] is not None
            ):
                continue
            hit_blocks, curr_hit_length = manager_cls.find_longest_cache_hit(
                block_hashes=block_hashes,  # type: ignore[arg-type]
                max_length=curr_hit_length,
                kv_cache_group_ids=list(group_ids),
                block_pool=pool,
                block_size=block_size,
                manager_config=manager_config,
                alignment_tokens=alignment_tokens,
            )
            for gid, blocks in zip(group_ids, hit_blocks, strict=True):
                hit_blocks_by_group[gid] = blocks
        if curr_hit_length >= hit_length:
            break
        hit_length = curr_hit_length
        if is_simple_hybrid:
            break

    # Truncate full-attention hits to the converged length; other managers
    # trim themselves. cdiv keeps a partial tail block.
    for manager_config, block_size, group_ids in lookups:
        if not issubclass(manager_config.manager_cls, FullAttentionManager):
            continue
        for gid in group_ids:
            full_blocks = hit_blocks_by_group[gid]
            assert full_blocks is not None
            del full_blocks[cdiv(hit_length, block_size) :]
    return (
        tuple(blocks or [] for blocks in hit_blocks_by_group),
        hit_length,
    )


def resume_masks(
    groups: SnapshotGroups,
    hash_block_size: int,
    block_hashes: Sequence[BlockHash],
    m: int,
) -> tuple[list[bool], ...]:
    """Per group, whether a resume at `m` loads each block (e.g. only the
    window of a sliding-window group, only the last block of Mamba)."""
    pool = _HeldPool(hash_block_size)
    blocks_per_group, _ = snapshot_hit_blocks(groups, block_hashes, m, pool)
    return tuple(
        [block is not pool.null_block for block in blocks]
        for blocks in blocks_per_group
    )


def kept_masks(
    groups: SnapshotGroups,
    end: int,
    *,
    start: int = 0,
    prefill_end: int | None = None,
    lookahead: int = 0,
    sparse: bool = True,
    states: bool = False,
) -> tuple[list[bool] | None, ...]:
    """Per group, whether the engine's prefix cache keeps each block in
    `[start, end)` (`reachable_block_mask`); None keeps all.

    Args:
        groups: The store's groups.
        end: A multiple of `groups.hit_alignment`.
        start: The first token of the masks.
        prefill_end: The prompt (or replay) length whose boundaries sparse
            retention keeps reachable; None: none.
        lookahead: Hash lookahead tokens.
        sparse: Apply `groups.retention_interval`.
        states: Mask state groups too; otherwise they are all False (their
            states are handed off, not kept as blocks).

    """
    assert end % groups.hit_alignment == 0, (
        f"end ({end}) must be a multiple of {groups.hit_alignment}"
    )
    boundaries = (
        ()
        if prefill_end is None
        else replay_boundaries(prefill_end, num_hash_lookahead_tokens=lookahead)
    )
    masks: list[list[bool] | None] = []
    for group in groups.groups:
        end_block = end // group.block_size
        start_block = min(end_block, max(0, cdiv(start, group.block_size)))
        if group.state and not states:
            masks.append([False] * (end_block - start_block))
            continue
        mask = group.manager_config.manager_cls.reachable_block_mask(
            start_block=start_block,
            end_block=end_block,
            alignment_tokens=groups.scheduler_block_size,
            block_size=group.block_size,
            manager_config=group.manager_config,
            retention_interval=groups.retention_interval if sparse else None,
            reachable_boundaries=boundaries,
            # Block sizes are DCP-resolved.
            dcp_world_size=1,
        )
        assert mask is None or len(mask) == end_block - start_block
        masks.append(mask)
    return tuple(masks)


def _window_blocks(
    groups: SnapshotGroups,
    hash_block_size: int,
    block_hashes: Sequence[BlockHash],
    m: int,
) -> list[tuple[int, int]]:
    """`(group id, block index)` of the blocks each window group's own hit at
    `m` loads."""
    pool = _HeldPool(hash_block_size)
    blocks = []
    for ids in groups.lookups:
        group = groups.groups[ids[0]]
        if group.role != "tail" or group.state:
            continue
        hit_blocks, _ = group.manager_config.manager_cls.find_longest_cache_hit(
            block_hashes=block_hashes,  # type: ignore[arg-type]
            max_length=m,
            kv_cache_group_ids=list(ids),
            block_pool=cast("BlockPool", pool),
            block_size=group.block_size,
            manager_config=group.manager_config,
            alignment_tokens=groups.hit_alignment,
        )
        null = pool.null_block
        for gid, group_blocks in zip(ids, hit_blocks, strict=True):
            # Usually a suffix after the skipped blocks: found in C loops.
            start = group_blocks.count(null)
            if null in group_blocks[start:]:
                blocks.extend(
                    (gid, i)
                    for i, block in enumerate(group_blocks)
                    if block is not null
                )
            else:
                blocks.extend((gid, i) for i in range(start, len(group_blocks)))
    return blocks


@dataclass(frozen=True, slots=True)
class SnapshotSaves:
    """What every rank of a request reported stored."""

    block_hashes: Sequence[BlockHash]
    num_prompt_tokens: int
    # Replay boundary -> KV saved under it: a generation (preemption replays
    # the outputs) saves from 0 with its own boundary.
    saved: Mapping[int | None, int]
    # Sub-block KV ends (the prompt's partial tail).
    tails: AbstractSet[int]
    # Position -> state groups stored there.
    states: Mapping[int, AbstractSet[int]]
    # Finished, with no save in flight.
    done: bool


@dataclass(frozen=True, slots=True)
class SnapshotChain:
    """A request's declarations to one store so far."""

    # The previous declaration's end; None: the next one is the first (after
    # a lookup, e.g. after preemption).
    parent_end: int | None
    # The store's hit: a first declaration starts above it. Not above a
    # deeper GPU hit: the saves also store the KV below that hit.
    store_hit: int
    # The request's hit (store or GPU): junctions at or below it are sent as
    # junction updates.
    hit: int
    junctions: AbstractSet[int]
    # Junctions already declared as checkpoints or sent as updates.
    junctions_sent: AbstractSet[int]


class _ChainMembers:
    """The members of a chain's records, computed on first access (by the
    store's committer, not the scheduler)."""

    __slots__ = ("_layout", "_block_hashes", "_parent_end", "_ends", "_members")

    def __init__(
        self,
        layout: SnapshotLayout,
        block_hashes: Sequence[BlockHash],
        parent_end: int,
        ends: Sequence[int],
    ):
        self._layout = layout
        self._block_hashes = block_hashes
        self._parent_end = parent_end
        self._ends = ends
        self._members: list[tuple[list[KVKey], list[KVKey]]] = []

    def get(self, i: int) -> tuple[list["KVKey"], list["KVKey"]]:
        if not self._members:
            self._members = self._compute()
        return self._members[i]

    def _compute(self) -> list[tuple[list["KVKey"], list["KVKey"]]]:
        layout, hashes, ends = self._layout, self._block_hashes, self._ends
        if layout.resume == "state":
            parents = [self._parent_end, *ends[:-1]]
            return [
                snapshot_members(layout, hashes, parent, end)
                for parent, end in zip(parents, ends)
            ]
        # kv_prefix: one mask for the chain, as for a single record, so an
        # end inside a block does not split it.
        keys, tail_keys = snapshot_members(layout, hashes, self._parent_end, ends[-1])
        members: list[tuple[list[KVKey], list[KVKey]]] = [([], []) for _ in ends]
        for key in keys:
            members[bisect.bisect_left(ends, key.end)][0].append(key)
        members[-1][1].extend(tail_keys)
        return members


class _Members(Sequence["KVKey"]):
    """A record's `keys` or `tail_keys`: a view of its chain's members."""

    __slots__ = ("_chain", "_index", "_tail")

    def __init__(self, chain: _ChainMembers, index: int, tail: bool):
        self._chain = chain
        self._index = index
        self._tail = tail

    def _keys(self) -> list["KVKey"]:
        return self._chain.get(self._index)[self._tail]

    @overload
    def __getitem__(self, i: int) -> "KVKey": ...

    @overload
    def __getitem__(self, i: slice) -> list["KVKey"]: ...

    def __getitem__(self, i: int | slice) -> "KVKey | list[KVKey]":
        return self._keys()[i]

    def __len__(self) -> int:
        return len(self._keys())

    def __iter__(self) -> Iterator["KVKey"]:
        return iter(self._keys())


class _Ids(Sequence[BlockHash]):
    """The snapshot ids at `positions`, read from the block hashes on access."""

    __slots__ = ("_block_hashes", "_hash_block_size", "_positions")

    def __init__(
        self, block_hashes: Sequence[BlockHash], hash_block_size: int, positions: range
    ):
        self._block_hashes = block_hashes
        self._hash_block_size = hash_block_size
        self._positions = positions

    @overload
    def __getitem__(self, i: int) -> BlockHash: ...

    @overload
    def __getitem__(self, i: slice) -> "_Ids": ...

    def __getitem__(self, i: int | slice) -> "BlockHash | _Ids":
        if isinstance(i, slice):
            return _Ids(self._block_hashes, self._hash_block_size, self._positions[i])
        return self._block_hashes[self._positions[i] // self._hash_block_size - 1]

    def __len__(self) -> int:
        return len(self._positions)


def snapshot_members(
    layout: SnapshotLayout,
    block_hashes: Sequence[BlockHash],
    parent_end: int | None,
    end: int,
) -> tuple[list["KVKey"], list["KVKey"]]:
    """The `keys` and `tail_keys` of a record at `end` over `parent_end`
    (None: from 0): a key per group block a resume at `end` loads, ending at
    `end` at most. `keys` are the `prefix` blocks keyed in `(parent_end,
    end]`; `tail_keys` are each state group's state at `end`, then each
    `prefix` block keyed at `end` inside it, then each window block; both by
    group then block."""
    from vllm.distributed.kv_transfer.kv_connector.store.interface import KVKey

    groups = layout.groups
    assert groups is not None, "the layout has no store groups"
    parent_end = parent_end or 0
    hash_block_size = layout.hash_block_size

    def key(group: SnapshotGroup, num_tokens: int) -> KVKey:
        start = (num_tokens - 1) // group.block_size * group.block_size
        block_hash = block_hashes[num_tokens // hash_block_size - 1]
        return KVKey(group.group_id, start, num_tokens, block_hash)

    masks = resume_masks(groups, hash_block_size, block_hashes, end)
    keys: list[KVKey] = []
    partial: list[KVKey] = []
    windows: list[KVKey] = []
    states = [key(group, end) for group in groups.groups if group.state]
    for group, mask in zip(groups.groups, masks, strict=True):
        if group.state:
            continue
        window = group.role == "tail"
        start = 0 if window else parent_end
        for i, needed in enumerate(mask):
            num_tokens = min((i + 1) * group.block_size, end)
            if not needed or num_tokens <= start:
                continue
            if window:
                windows.append(key(group, num_tokens))
            elif num_tokens == end and end % group.block_size:
                partial.append(key(group, num_tokens))
            else:
                keys.append(key(group, num_tokens))
    return keys, states + partial + windows


def snapshot_chain(
    layout: SnapshotLayout,
    block_hashes: Sequence[BlockHash],
    parent_end: int | None,
    ends: Sequence[int],
    checkpoints: AbstractSet[int],
) -> list["SnapshotInfo"]:
    """The records at `ends` (ascending, above `parent_end`), each the parent
    of the next; members are computed on first access.

    With `parent_end` None (a first declaration) the first record has no
    parent, keys from 0 and its grid positions as `ancestors`; 0 is a root.
    """
    from vllm.distributed.kv_transfer.kv_connector.store.snapshots import (
        SnapshotInfo,
        SnapshotKind,
    )

    if not ends:
        return []
    g, hash_block_size = layout.granularity, layout.hash_block_size
    step = g // hash_block_size
    members = _ChainMembers(layout, block_hashes, parent_end or 0, ends)
    records = []
    parent = parent_end or 0
    for i, end in enumerate(ends):
        # The grid ids strictly between `parent` and `end`.
        first, last = parent // hash_block_size + step, end // hash_block_size
        aliases = (
            tuple(block_hashes[first - 1 : last - 1 : step])
            if layout.resume == "kv_prefix"
            else ()
        )
        records.append(
            SnapshotInfo(
                id=block_hashes[end // hash_block_size - 1],
                end=end,
                parent=block_hashes[parent // hash_block_size - 1] if parent else None,
                parent_end=parent,
                keys=_Members(members, i, False),
                tail_keys=_Members(members, i, True),
                ancestors=(
                    _Ids(block_hashes, hash_block_size, range(g, end, g))
                    if i == 0 and parent_end is None
                    else ()
                ),
                aliases=aliases,
                kind=SnapshotKind.CHECKPOINT
                if end in checkpoints
                else SnapshotKind.TIP,
            )
        )
        parent = end
    return records


def is_junction_update(info: "SnapshotInfo") -> bool:
    """Whether `info` is a junction update (design C1): a snapshot without
    keys and tail keys. `snapshot_chain`'s records are not, and their members
    are not computed."""
    if isinstance(info.keys, _Members):
        return False
    return not info.keys and not info.tail_keys


def read_set(keys: Sequence["KVKey"], layout: SnapshotLayout, m: int) -> set["KVKey"]:
    """The keys among `keys` that a resume at `m` reads: those whose
    `(group_id, start, end)` is a member of a snapshot at `m` (design C1).
    A store answers HIT for exactly these after matching `m`."""
    if m <= 0:
        return set()
    # Members depend on positions only, not on the hashes.
    hashes = [BlockHash(b"")] * (m // layout.hash_block_size)
    prefix_keys, tail_keys = snapshot_members(layout, hashes, None, m)
    spans = {(key.group_id, key.start, key.end) for key in prefix_keys + tail_keys}
    return {key for key in keys if (key.group_id, key.start, key.end) in spans}


def snapshot_top_from_keys(
    keys: Sequence["KVKey"], layout: SnapshotLayout
) -> tuple[int, int]:
    """The deepest snapshot position a lookup of a store planner's `keys`
    can hit, and the deepest one it can hit without reading `per_key` keys
    (design C6, `top` and `bound`).

    `top` is the largest end among the keys of `tail` groups, else among all
    keys, on the grid. The planner extends `prefix` keys to the end of the
    block the top falls in, which is the top itself when hits land on whole
    blocks, as they do without a state group. `bound` is `top`: layouts have
    no `per_key` groups.
    """
    groups = layout.groups
    assert groups is not None, "the layout has no store groups"
    tail_ids = {group.group_id for group in groups.groups if group.role == "tail"}
    ends = [key.end for key in keys if key.group_id in tail_ids] or [
        key.end for key in keys
    ]
    top = max(ends, default=0) // layout.granularity * layout.granularity
    return top, top


def _declared_positions(
    saves: SnapshotSaves, layout: SnapshotLayout, floor: int
) -> list[int]:
    """Positions above `floor`, a position the store already holds, whose
    members every rank stored."""
    groups = layout.groups
    assert groups is not None, "the layout has no store groups"
    g = layout.granularity
    kv_end = max(saves.saved.values(), default=0)
    if layout.resume == "kv_prefix":
        # Every stored block resumes inside a record (aliases): records at
        # node units, the prompt end and, once done, the last stored block.
        unit = layout.node_unit
        top = kv_end // g * g
        ends = [*range((floor // unit + 1) * unit, top + 1, unit)]
        # `num_prompt_tokens - lookahead`, not `snapshot_top`'s
        # `max(1, lookahead)`: the prompt-end record serves follow-up turns,
        # whose own top caps their match.
        prompt_end = max(0, saves.num_prompt_tokens - layout.lookahead) // g * g
        end = top if saves.done else prompt_end if top >= prompt_end else 0
        if end > (ends[-1] if ends else floor):
            ends.append(end)
        return ends
    lcm = groups.scheduler_block_size
    num_states = sum(group.state for group in groups.groups)
    candidates: Iterable[int]
    if num_states:
        # Every state on the grid (or the prompt's partial tail), including
        # the decode states the core keeps.
        candidates = (
            p for p, stored in saves.states.items() if len(stored) == num_states
        )
    else:
        first = (floor // g + 1) * g
        candidates = {*range(first, kv_end + 1, g), *saves.tails}
    positions = sorted(
        p
        for p in candidates
        if p > floor
        and p % g == 0
        and (
            (p <= kv_end and p % lcm == 0)
            or (p in saves.tails and p // lcm * lcm <= kv_end)
        )
    )
    if positions and any(
        group.role == "tail" and not group.state for group in groups.groups
    ):
        positions = _stored_windows(saves, layout, positions, floor)
    return positions


def _stored_windows(
    saves: SnapshotSaves, layout: SnapshotLayout, positions: list[int], base: int
) -> list[int]:
    """The `positions` where every window block a resume loads is stored: a
    block the engine keeps in a generation's saves (main's retention: by
    default only the windows at the replay boundary), the prompt's partial
    tail at a tail position, or a block of the window at `base`. A position
    whose last window block is not stored is skipped without computing its
    window."""
    groups = layout.groups
    assert groups is not None
    hbs = layout.hash_block_size
    lcm = groups.scheduler_block_size
    alignment = groups.hit_alignment
    stored: dict[int, set[int]] = {
        gid: set()
        for gid, group in enumerate(groups.groups)
        if group.role == "tail" and not group.state
    }
    dense_end = 0
    for prefill_end, kv_end in saves.saved.items():
        end = kv_end // alignment * alignment
        masks = kept_masks(
            groups, end, prefill_end=prefill_end, lookahead=layout.lookahead
        )
        if all(masks[gid] is None for gid in stored):
            dense_end = max(dense_end, end)
            continue
        for gid, blocks in stored.items():
            mask = masks[gid]
            n = end // groups.groups[gid].block_size
            blocks.update(i for i in range(n) if mask is None or mask[i])
    if base:
        for gid, i in _window_blocks(groups, hbs, saves.block_hashes, base):
            stored[gid].add(i)

    def has(p: int, gid: int, i: int) -> bool:
        block_size = groups.groups[gid].block_size
        return (
            (i + 1) * block_size <= dense_end
            or i in stored[gid]
            or (p in saves.tails and i * block_size >= p // lcm * lcm)
        )

    out = []
    for p in positions:
        if p <= dense_end:
            out.append(p)
            continue
        if not all(
            has(p, gid, p // groups.groups[gid].block_size - 1) for gid in stored
        ):
            continue
        window = _window_blocks(groups, hbs, saves.block_hashes, p)
        if all(has(p, gid, i) for gid, i in window):
            out.append(p)
    return out


def snapshot_infos(
    saves: SnapshotSaves, layout: SnapshotLayout, chain: SnapshotChain
) -> list["SnapshotInfo"]:
    """What a request declares to a store now (design C1-C3): records above
    its previous declaration (above its store hit for a first declaration)
    where every member is stored, shallow to deep, after its junction
    updates.

    A first declaration has no parent (the store resolves it) and keys from
    0. Junction updates (`state` resume only) re-declare a junction at or
    below the hit that is not a record here as a checkpoint, once.

    Args:
        saves: What every rank reported stored.
        layout: A layout with store groups (and `node_unit` for
            `kv_prefix`).
        chain: The request's declarations so far.

    Returns:
        The junction updates, then the records, each the parent of the next.

    """
    floor = chain.store_hit if chain.parent_end is None else chain.parent_end
    ends = _declared_positions(saves, layout, floor)
    prompt_end = get_reusable_prefix_length(
        saves.num_prompt_tokens,
        num_hash_lookahead_tokens=layout.lookahead,
        alignment_tokens=layout.hash_block_size,
    )
    # A junction the prompt continues past; the request's own resume points
    # (its deepest included) are tips.
    checkpoints = {p for p in ends if p in chain.junctions and p < prompt_end}
    records = snapshot_chain(
        layout, saves.block_hashes, chain.parent_end, ends, checkpoints
    )
    if layout.resume != "state":
        return records
    from vllm.distributed.kv_transfer.kv_connector.store.snapshots import (
        SnapshotInfo,
        SnapshotKind,
    )

    hashes = saves.block_hashes
    updates = [
        SnapshotInfo(
            id=hashes[j // layout.hash_block_size - 1],
            end=j,
            parent=None,
            parent_end=0,
            keys=(),
            tail_keys=(),
            kind=SnapshotKind.CHECKPOINT,
        )
        for j in sorted(chain.junctions - chain.junctions_sent - checkpoints)
        if 0 < j <= chain.hit and j < prompt_end
    ]
    return updates + records
