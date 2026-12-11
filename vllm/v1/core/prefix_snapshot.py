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

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from vllm.config import VllmConfig
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import (
    _NON_CRYPTO_HASH_FUNCTIONS,
    BlockHash,
    resolve_none_hash_seed,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    get_reusable_prefix_length,
)

SnapshotResume = Literal["state", "kv_prefix"]

# The request and response key in `kv_transfer_params`.
SNAPSHOT_HINT_KEY = "snapshot_hint"
SNAPSHOT_KEY = "snapshot"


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

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "tuple[SnapshotLayout, int]":
        """The layout and epoch of a `GET /snapshot/layout` body."""
        layout = cls(
            namespace=data["namespace"],
            granularity=data["granularity"],
            hash_block_size=data["hash_block_size"],
            hash_algo=data["hash_algo"],
            none_hash=bytes.fromhex(data["none_hash"]),
            lookahead=data["lookahead"],
            resume=data["resume"],
        )
        return layout, data["epoch"]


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

    Returns:
        The layout, or None if the engine has no snapshots.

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
    resume = snapshot_resume(groups)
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
                [repr(spec) for spec in g.distinct_specs],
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


def snapshot_resume(groups: Sequence[KVCacheGroup]) -> SnapshotResume:
    """`kv_prefix` if every prefix-cacheable group is full attention, else
    `state`."""
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    if all(issubclass(g.manager_cls, FullAttentionManager) for g in groups):
        return "kv_prefix"
    return "state"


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


@dataclass(slots=True)
class SnapshotRequest:
    """A request that asked for its snapshot report."""

    # The hint position, 0 if none or ignored.
    hint: int
    # Whether the hint was invalid.
    hint_ignored: bool
    # Tokens found in this engine's prefix cache and loaded by the KV
    # connector when the request was first scheduled.
    num_hbm_tokens: int = 0
    num_remote_tokens: int = 0
    # How the local prefix-cache lookup used the hint, if it probed it
    # (`--prefix-caching-mode snapshot`). Reported only when the request
    # resumed from the local hit, i.e. no connector loaded tokens.
    hint_used: str | None = None


def parse_snapshot_hint(
    kv_transfer_params: Mapping[str, Any] | None,
    block_hashes: Sequence[BlockHash],
    num_tokens: int,
    layout: SnapshotLayout,
    epoch: int,
) -> SnapshotRequest | None:
    """Read `kv_transfer_params["snapshot_hint"]`.

    A request opts in by sending the key; `{"position": 0}` asks for the
    report without a hint. A hint is used only if its position is a multiple
    of the granularity in `(0, snapshot_top]` and its optional epoch equals
    the engine's; anything else is ignored rather than rejected.

    Returns:
        The request's snapshot state, or None if it did not send the key.

    """
    if not kv_transfer_params or SNAPSHOT_HINT_KEY not in kv_transfer_params:
        return None
    hint = kv_transfer_params[SNAPSHOT_HINT_KEY]
    position = hint.get("position") if isinstance(hint, Mapping) else None
    if type(position) is int and position == 0:
        return SnapshotRequest(hint=0, hint_ignored=False)
    hint_epoch = hint.get("epoch") if isinstance(hint, Mapping) else None
    valid = (
        type(position) is int
        and position % layout.granularity == 0
        and 0 < position <= snapshot_top(num_tokens, len(block_hashes), layout)
        and (hint_epoch is None or hint_epoch == epoch)
    )
    return SnapshotRequest(hint=position if valid else 0, hint_ignored=not valid)


def snapshot_report(
    request: SnapshotRequest,
    block_hashes: Sequence[BlockHash],
    num_cached_tokens: int,
    layout: SnapshotLayout,
    epoch: int,
) -> dict[str, Any]:
    """The response's `kv_transfer_params["snapshot"]`.

    Args:
        request: The request's snapshot state.
        block_hashes: The request's block hashes.
        num_cached_tokens: The request's longest prefix this engine keeps
            cached, from `KVCacheManager.estimate_cached_tokens`. For a
            hybrid request it can stop short of the prefix the request
            resumed from (0 for a request that saved no new state), which
            was cached when the request was scheduled.
        layout: The engine's snapshot layout.
        epoch: The engine's epoch.

    """
    g = layout.granularity
    hit = request.num_hbm_tokens + request.num_remote_tokens
    hashed = len(block_hashes) * layout.hash_block_size
    deepest = min(max(num_cached_tokens, hit), hashed) // g * g
    if request.hint_ignored:
        hint_used = "ignored"
    elif request.hint == 0:
        hint_used = ""
    elif request.hint_used is not None and not request.num_remote_tokens:
        hint_used = request.hint_used
    elif hit == request.hint:
        hint_used = "resolved"
    elif hit > request.hint:
        hint_used = "deeper"
    else:
        hint_used = "fallback"
    return {
        "deepest": {
            "position": deepest,
            "snapshot_id": snapshot_id(
                layout.namespace, block_hashes, deepest, layout.hash_block_size
            ),
        },
        "hit": {
            "hbm": request.num_hbm_tokens,
            "remote": request.num_remote_tokens,
            "hint_used": hint_used,
        },
        "epoch": epoch,
    }
