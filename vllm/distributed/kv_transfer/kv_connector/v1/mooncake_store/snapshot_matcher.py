# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot ids and deepest-hit search for the Mooncake snapshot tree.

Pure functions with no vLLM, torch or layout imports, so a router sidecar can
import this file standalone and compute the same ids as the engine from the
request's prompt block hashes (`EngineCoreRequest.block_hashes`).

A snapshot node at position `m` holds the state at `m` plus the KV of tokens
`[0, m)`. Its id is `"{namespace}/{hex(block_hashes[m // hash_block_size - 1])}"`:
the chained prefix hash covering exactly the first `m` tokens, which already
includes the cache salt, LoRA and multimodal extra keys. The namespace covers
everything else that makes stored objects layout-specific (model, key prefix,
store TP layout); the engine logs it at startup and registers it with the
master under its model key, so a router can call `snapshot_match(model_key,
block_hashes, num_tokens)` without knowing namespaces or granularity.

Resume rules (`resume` of the registration):

- `state` (hybrid models): only nodes with state are resume points.
- `kv_prefix` (full attention): every checkpoint a live node's KV chain covers
  is one; a node lists the ids of the checkpoints its delta KV covers below
  its own position as aliases (`alias_positions`), and any existing node or
  alias counts (status >= 1).
"""

from collections.abc import Callable, Sequence
from typing import Protocol

# Status values returned by `snapshot_lookup`.
SNAP_NONE = 0
SNAP_KV_ONLY = 1
SNAP_LOADABLE = 2

RESUME_STATE = "state"
RESUME_KV_PREFIX = "kv_prefix"


class SnapshotLookupStore(Protocol):
    def snapshot_lookup(self, ids: list[str]) -> list[int]: ...


def snapshot_id(namespace: str, block_hash: bytes) -> str:
    return f"{namespace}/{bytes(block_hash).hex()}"


def max_snapshot_position(
    num_tokens: int,
    num_hashed_tokens: int,
    granularity: int,
    num_hash_lookahead_tokens: int = 0,
) -> int:
    """Deepest checkpoint a request of `num_tokens` can resume at.

    Mirrors vLLM's `get_reusable_prefix_length`: the last token (and any hash
    lookahead) is always recomputed, and only hashed tokens can be matched.
    """
    limit = max(0, num_tokens - max(1, num_hash_lookahead_tokens))
    limit = min(limit, num_hashed_tokens)
    return limit // granularity * granularity


def candidates(
    block_hashes: Sequence[bytes],
    hash_block_size: int,
    granularity: int,
    namespace: str,
    num_tokens: int | None = None,
    num_hash_lookahead_tokens: int = 0,
    max_position: int | None = None,
) -> list[tuple[int, str]]:
    """Candidate `(position, id)` pairs, deepest first.

    Args:
        block_hashes: Chained prompt block hashes, one per `hash_block_size`
            tokens.
        hash_block_size: Tokens per block hash.
        granularity: Checkpoint spacing in tokens (the scheduler block size, or
            the prefix match unit when enabled). Multiple of `hash_block_size`.
        namespace: Engine snapshot namespace.
        num_tokens: Request length; positions stay below it so the last token
            is recomputed. Defaults to the hashed length plus one.
        num_hash_lookahead_tokens: Hash lookahead of the engine, if any.
        max_position: Optional inclusive upper bound on positions.

    Returns:
        Candidates at every multiple of `granularity`, deepest first.

    """
    if granularity <= 0 or granularity % hash_block_size:
        raise ValueError(
            f"granularity {granularity} must be a positive multiple of "
            f"hash_block_size {hash_block_size}"
        )
    num_hashed = len(block_hashes) * hash_block_size
    if num_tokens is None:
        num_tokens = num_hashed + 1
    top = max_snapshot_position(
        num_tokens, num_hashed, granularity, num_hash_lookahead_tokens
    )
    if max_position is not None:
        top = min(top, max_position // granularity * granularity)
    return [
        (pos, snapshot_id(namespace, block_hashes[pos // hash_block_size - 1]))
        for pos in range(top, 0, -granularity)
    ]


def alias_positions(parent_m: int, m: int, granularity: int) -> list[int]:
    """Checkpoints a kv_prefix node at `m` covers below `m`: its delta KV
    `[parent_m, m)` reaches each of them, the parent's chain the rest."""
    return list(range(parent_m + granularity, m, granularity))


def min_resume_status(resume: str) -> int:
    """Lowest `snapshot_lookup` status that is a resume point."""
    return SNAP_KV_ONLY if resume == RESUME_KV_PREFIX else SNAP_LOADABLE


def lookup_statuses(
    store: SnapshotLookupStore, cands: Sequence[tuple[int, str]]
) -> list[int]:
    """One `snapshot_lookup` call over all candidate ids, in order."""
    if not cands:
        return []
    statuses = store.snapshot_lookup([cid for _, cid in cands])
    if len(statuses) != len(cands):
        raise RuntimeError(
            f"snapshot_lookup returned {len(statuses)} statuses for {len(cands)} ids"
        )
    return [int(s) for s in statuses]


def deepest(
    cands: Sequence[tuple[int, str]],
    statuses: Sequence[int],
    min_status: int = SNAP_LOADABLE,
    below: int | None = None,
) -> int:
    """Position of the first (deepest) candidate with at least `min_status`,
    optionally strictly below `below`; 0 if none."""
    for (pos, _), status in zip(cands, statuses, strict=True):
        if below is not None and pos >= below:
            continue
        if status >= min_status:
            return pos
    return 0


def find_deepest(
    store: SnapshotLookupStore, cands: Sequence[tuple[int, str]]
) -> tuple[int, int]:
    """Return `(m*, ids_checked)`: the deepest loadable snapshot position (0 if
    none) and how many ids the single lookup call checked."""
    statuses = lookup_statuses(store, cands)
    return deepest(cands, statuses), len(cands)


def statuses_by_position(
    cands: Sequence[tuple[int, str]], statuses: Sequence[int]
) -> dict[int, int]:
    """Sparse `{position: status}` of the candidates that exist."""
    return {
        pos: status
        for (pos, _), status in zip(cands, statuses, strict=True)
        if status > SNAP_NONE
    }


def make_store_lookup(
    fn: Callable[[list[str]], list[int]],
) -> SnapshotLookupStore:
    """Wrap a bare callable (e.g. an RPC stub) as a lookup store."""

    class _Store:
        def snapshot_lookup(self, ids: list[str]) -> list[int]:
            return fn(ids)

    return _Store()
