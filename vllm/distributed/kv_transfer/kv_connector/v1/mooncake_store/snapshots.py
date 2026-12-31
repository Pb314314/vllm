# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix snapshots: a lookup as one request to the Mooncake master.

A snapshot is a prefix the store can resume from. The master knows which
objects each one needs, so a lookup asks it for the deepest one instead of
asking about every key. Which lengths a hit may have and which keys it loads
are core's rules (`PrefixHitRules`).
"""

import hashlib
import itertools
import time
from bisect import bisect_right
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.store.interface import KVKeys
from vllm.distributed.kv_transfer.kv_connector.store.loads import PrefixHitRules
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (  # noqa: E501
    SnapshotCommit,
)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import BlockHash

logger = init_logger(__name__)

OBJECT_NOT_FOUND = -704
RPC_FAIL = -900
RPC_TIMEOUT = -901
UNAVAILABLE_IN_CURRENT_STATUS = -1010


class PrefixSnapshots:
    """Matches and commits snapshots for all ranks, on worker rank 0.

    `object_names` gives the Store objects of keys on every rank: those of full
    chunks and those of partial last chunks. `identity` is what the objects of
    two incompatible deployments differ in. `record_operation` takes one row of
    telemetry.
    """

    def __init__(
        self,
        store: Any,
        rules: PrefixHitRules,
        object_names: Callable[[KVKeys], tuple[list[str], list[str]]],
        identity: object,
        record_operation: Callable[..., None],
    ):
        self._store = store
        self._rules = rules
        self._object_names = object_names
        self._record_operation = record_operation
        self._namespace = hashlib.sha256(repr(identity).encode()).hexdigest()[:8]
        self._committer = ThreadPoolExecutor(1, "MooncakeSnapshotCommitter")

    @staticmethod
    def supported(store: Any) -> bool:
        """Whether the installed client and the master have the calls. A master
        that took over from another has them, but refuses them for now."""
        match = getattr(store, "match_prefix_snapshot", None)
        return match is not None and match("-", 1, lease=False) in (
            0,
            UNAVAILABLE_IN_CURRENT_STATUS,
        )

    def _ids(self, keys: KVKeys, lengths: Sequence[int]) -> str:
        """The snapshot ids of `lengths`, back to back.

        They are cut short, as a lookup sends one per length. Loads name objects
        in full, so ids that collide can fail a load but not load wrong KV.
        """
        hashes = [
            keys.block_hashes[n // keys.hash_block_size - 1][:12] for n in lengths
        ]
        hex_hashes = b"".join(hashes).hex("-", len(hashes[0]))
        return self._namespace + hex_hashes.replace("-", self._namespace)

    def match(self, keys: KVKeys, lease: bool) -> int:
        """The longest of `keys.hit_lengths` past the local hit that the store
        can resume from, or 0. Raises ConnectionError if the master did not
        answer, another error if it has no answer."""
        lengths = keys.hit_lengths
        held = bisect_right(lengths, keys.num_local_tokens)
        if held == len(lengths):
            return 0
        ids = self._ids(keys, lengths)
        count = self._store.match_prefix_snapshot(
            ids, len(ids) // len(lengths), held, lease
        )
        if count in (RPC_FAIL, RPC_TIMEOUT):
            raise ConnectionError(f"no answer from the Mooncake master: {count}")
        if count < 0:
            raise RuntimeError(f"Mooncake snapshot match failed: {count}")
        return lengths[count - 1] if count > held else 0

    def stored_blocks(
        self, block_hashes: Sequence[BlockHash], hash_block_size: int
    ) -> int:
        """How many of a prompt's `block_hashes` the store can resume from.
        Leases nothing; raises as `match`."""
        lengths = self._rules.hit_lengths(len(block_hashes) * hash_block_size)
        keys = KVKeys((), (), (), block_hashes, hash_block_size, lengths)
        return self.match(keys, lease=False) // hash_block_size

    def submit(self, commits: list[SnapshotCommit]) -> None:
        self._committer.submit(self._commit_all, commits)

    def _commit_all(self, commits: list[SnapshotCommit]) -> None:
        for commit in commits:
            num_tokens = commit.num_tokens
            if num_tokens not in self._rules.hit_lengths(num_tokens):
                continue  # no hit ends there
            start_time = time.perf_counter()
            code = None
            try:
                code = self._commit(commit)
            except Exception as e:
                logger.error_once("Mooncake snapshot commits fail: %s", repr(e))
            self._record_operation(
                "snapshot_commit",
                time.perf_counter() - start_time,
                1,
                status="error" if code != 0 else "ok",
                num_failed_keys=int(code != 0),
            )
            if code == OBJECT_NOT_FOUND:
                # A rank failed to store an object, or one is evicted already.
                logger.debug("Mooncake snapshot at %d lacks KV", num_tokens)
            elif code:
                logger.error_once("Mooncake snapshot commits fail: %d", code)

    def _commit(self, commit: SnapshotCommit) -> int:
        full, rest = self._rules.resume_keys(commit.block_hashes, commit.num_tokens)
        # Asking for the parent each time needs no record of past commits, which
        # the master may have dropped.
        parent = self.match(
            replace(full, hit_lengths=full.hit_lengths[:-1]), lease=False
        )
        added = tuple(ends[bisect_right(ends, parent) :] for ends in full.ends)
        # Longer prefixes load the full chunks of a partial block too, so they
        # are KV of the chain, not states of this point.
        kv, tails = self._object_names(replace(full, ends=added))
        states = itertools.chain(tails, *self._object_names(rest))
        # Empty, or the shared prefix core keeps a state for: others branch there.
        junction = self._rules.hit_lengths(commit.shared_prefix_boundary)[-1:]
        (code,) = self._store.batch_commit_prefix_snapshot(
            [
                (
                    self._ids(full, [commit.num_tokens]),
                    self._ids(full, [parent]) if parent else "",
                    kv,
                    list(states),
                    commit.num_tokens not in junction,
                )
            ]
        )
        return code

    def close(self) -> None:
        self._committer.shutdown(cancel_futures=True)
