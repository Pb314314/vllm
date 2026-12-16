# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of Mooncake Store as a KV store."""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKey,
    KVStoreConnector,
    LookupResult,
    StoreLoadJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (  # noqa: E501
    LOOKUP_MODE,
    PROBE_MODE,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (  # noqa: E501
    LookupKeyClient,
)
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.prefix_snapshot import read_set, snapshot_top_from_keys

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (  # noqa: E501
        MooncakeStoreScheduler,
    )


class MooncakeKVStore(KVStoreConnector):
    """Answers which keys Mooncake Store holds, through worker rank 0, which
    owns the store client.

    A lookup leases every key it finds (`batch_is_exist`). With
    `VLLM_MOONCAKE_STORE_SELECTIVE_LEASE`, lookups probe without a lease and
    `prepare_load` leases only the keys a load reads. Without `lookup_async`
    (the default), `lookup` and the selective `prepare_load` calls after it
    wait for rank 0's answers for up to `lookup_timeout_s` together.

    In snapshot mode (`scheduler`, given in prefix index mode) a lookup pass is
    answered from the scheduler's match of the pass (`m*`, leased by the
    match): HIT for the keys a resume at `m*` reads (`read_set`), MISS for
    the others, and every planned key kept. Selective leases do not apply
    there; they do when rank 0's index is off and lookups are per key.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        client: LookupKeyClient,
        scheduler: "MooncakeStoreScheduler | None" = None,
    ):
        assert vllm_config.kv_transfer_config is not None
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self._client = client
        self._non_block = extra_config.get("lookup_async", False)
        self._lookup_mode = (
            PROBE_MODE if envs.VLLM_MOONCAKE_STORE_SELECTIVE_LEASE else LOOKUP_MODE
        )
        self._loads: list[StoreLoadJob] = []
        self._scheduler = scheduler
        # Snapshot mode: per request, the last pass's keys, `m*` and answers,
        # reused for the same keys list (the planner keeps it until the
        # request changes) and `m*`.
        self._snapshot_answers: dict[
            str, tuple[Sequence[KVKey], int, list[LookupResult]]
        ] = {}

    def prefetch(
        self,
        request_id: str,
        keys: Callable[[], Sequence[KVKey]],
        block_hashes: Sequence[BlockHash],
    ) -> None:
        if not self._non_block:
            return
        scheduler = self._scheduler
        if scheduler is not None and scheduler.snapshot_mode:
            layout = scheduler._snapshot_layout
            self._client.prefetch_match(
                request_id,
                lambda: snapshot_top_from_keys(keys(), layout)[0],
                block_hashes,
            )
        else:
            self._client.prefetch(request_id, keys, block_hashes, self._lookup_mode)

    def lookup(
        self,
        request_id: str,
        keys: Sequence[KVKey],
        block_hashes: Sequence[BlockHash],
    ) -> Sequence[LookupResult]:
        scheduler = self._scheduler
        if scheduler is not None and (
            (m := scheduler.snapshot_matches.get(request_id)) is not None
        ):
            cached = self._snapshot_answers.get(request_id)
            if cached is not None and cached[0] is keys and cached[1] == m:
                return cached[2]
            hits = read_set(keys, scheduler._snapshot_layout, m)
            answers = [
                LookupResult.HIT if k in hits else LookupResult.MISS for k in keys
            ]
            self._snapshot_answers[request_id] = (keys, m, answers)
            return answers
        present = self._client.lookup(
            request_id,
            keys,
            block_hashes,
            self._lookup_mode,
            non_block=self._non_block,
        )
        if present is None:
            return [LookupResult.PENDING] * len(keys)
        return [LookupResult.HIT if hit else LookupResult.MISS for hit in present]

    def prepare_load(
        self,
        request_id: str,
        keys: Sequence[KVKey],
        block_hashes: Sequence[BlockHash],
    ) -> Sequence[bool] | None:
        scheduler = self._scheduler
        if self._lookup_mode == LOOKUP_MODE or (
            scheduler is not None and request_id in scheduler.snapshot_matches
        ):
            # The lookup (or the pass's match) already leased the keys.
            return [True] * len(keys)
        return self._client.lease(
            request_id, keys, block_hashes, non_block=self._non_block
        )

    def load(self, job: StoreLoadJob) -> None:
        self._loads.append(job)

    def take_loads(self) -> list[StoreLoadJob]:
        """Loads to send to the workers with this step."""
        loads, self._loads = self._loads, []
        return loads

    def discard_lookup(self, request_id: str) -> None:
        # Only the answers: the request's chain keeps its store hit.
        if self._scheduler is not None:
            self._scheduler.snapshot_matches.pop(request_id, None)
            self._snapshot_answers.pop(request_id, None)
        self._client.discard(request_id)
