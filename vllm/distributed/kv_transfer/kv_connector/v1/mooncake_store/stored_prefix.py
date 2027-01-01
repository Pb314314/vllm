# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""API-server side of the stored-prefix query, for routers."""

import asyncio
import contextlib
from collections.abc import Sequence

import zmq
import zmq.asyncio

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import CircuitBreaker
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (  # noqa: E501
    STORED_PREFIX_MSG,
    decode_stored_prefix,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (  # noqa: E501
    LOOKUP_BREAKER_COOLDOWN_S,
    LOOKUP_BREAKER_FAILURE_THRESHOLD,
    get_zmq_rpc_path_lookup,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)


class StoredPrefixClient:
    """Asks worker rank 0, past the engine core: a query does not wait for a
    step. Rank 0 answers the engine's own lookups on the same thread, so each
    API server sends one query at a time and stops for a while after several in
    a row fail."""

    def __init__(self, vllm_config: VllmConfig):
        assert vllm_config.kv_transfer_config is not None
        self._timeout_s = vllm_config.kv_transfer_config.get_from_extra_config(
            "lookup_timeout_s", 1.0
        )
        # Kept for all queries: rank 0 would serve new connections before the
        # engine's. In the shared context: the garbage collector can finalize a
        # private one before its socket, and then waits for the socket forever.
        self._socket = zmq.asyncio.Context.instance().socket(zmq.REQ)
        self._socket.setsockopt(zmq.LINGER, 0)
        # Allow a new request after a timeout and discard late replies to it.
        self._socket.setsockopt(zmq.REQ_RELAXED, 1)
        self._socket.setsockopt(zmq.REQ_CORRELATE, 1)
        self._socket.connect(get_zmq_rpc_path_lookup(vllm_config))
        self._one_at_a_time = asyncio.Lock()
        self._breaker = CircuitBreaker(
            "Mooncake stored-prefix query",
            LOOKUP_BREAKER_COOLDOWN_S,
            LOOKUP_BREAKER_FAILURE_THRESHOLD,
            probe_window_s=self._timeout_s,
        )

    @classmethod
    def from_config(cls, vllm_config: VllmConfig) -> "StoredPrefixClient | None":
        """A client if a Mooncake store connector, alone or in MultiConnector,
        has `prefix_snapshots` on."""
        configs = [vllm_config]
        config = vllm_config.kv_transfer_config
        if config is not None and config.kv_connector == "MultiConnector":
            children = MultiConnector._get_connector_classes_and_configs(vllm_config)
            configs = [child for _, child in children]
        for child in configs:
            config = child.kv_transfer_config
            if (
                config is not None
                and config.kv_connector == "MooncakeStoreConnector"
                and config.get_from_extra_config("prefix_snapshots", False)
            ):
                return cls(child)
        return None

    async def ask(self, block_hashes: Sequence[bytes]) -> tuple[int, int] | None:
        """How many of a prompt's `block_hashes`, from the first one on, the
        store can resume from, and the engine's hash block size, which they must
        have been computed with. None if that is not known now. Takes up to
        `lookup_timeout_s` behind other queries, and as long again to ask."""
        hash_len = len(block_hashes[0]) if block_hashes else 0
        frames = (
            STORED_PREFIX_MSG,
            hash_len.to_bytes(2, byteorder="big"),
            b"".join(block_hashes),
        )
        try:
            # Waiting behind other queries says nothing about rank 0.
            async with asyncio.timeout(self._timeout_s):
                await self._one_at_a_time.acquire()
        except TimeoutError:
            return None
        try:
            return await self._request(frames) if self._breaker.allow() else None
        finally:
            self._one_at_a_time.release()

    async def _request(self, frames: tuple[bytes, ...]) -> tuple[int, int] | None:
        answer = None
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(self._timeout_s):
                await self._socket.send_multipart(frames)
                answer = decode_stored_prefix(await self._receive())
        if answer is None:
            self._breaker.record_failure()
        else:
            self._breaker.record_success()
        return answer

    async def _receive(self) -> bytes:
        while True:
            # REQ_CORRELATE can discard a late reply after POLLIN.
            with contextlib.suppress(zmq.Again):
                return await self._socket.recv()
