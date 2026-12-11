# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only snapshot lookups in a Mooncake master (`POST /snapshot/match`)."""

import json
from collections.abc import Sequence

import aiohttp

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.prefix_snapshot import SnapshotLayout

logger = init_logger(__name__)


class MooncakeSnapshotMatcher:
    """A `RemoteMatcher` over a Mooncake master's HTTP match endpoint.

    Matches under the layout's namespace, which the engines register as a
    model key of its own, so the master answers only with snapshots instances
    of that layout can load. The endpoint never leases, so lookups do not keep
    snapshots alive. Any error or timeout is a miss.

    Args:
        url: The master's HTTP address, e.g. "http://10.0.0.1:9003".
        timeout: Seconds to wait for an answer.

    """

    def __init__(self, url: str, timeout: float = 0.05) -> None:
        self.url = url.rstrip("/") + "/snapshot/match"
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self._session: aiohttp.ClientSession | None = None

    async def match(
        self,
        layout: SnapshotLayout,
        block_hashes: Sequence[BlockHash],
        num_tokens: int,
        hint_position: int,
    ) -> tuple[int, str] | None:
        """The deepest `(position, snapshot id)` the master holds for the
        prompt in `layout.namespace`, or None."""
        if self._session is None:
            self._session = aiohttp.ClientSession(timeout=self.timeout)
        meta = {
            "model_key": layout.namespace,
            "hash_algo": layout.hash_algo,
            "hash_block_size": layout.hash_block_size,
            "none_hash": layout.none_hash.hex(),
            "num_tokens": num_tokens,
            "hint_position": hint_position,
        }
        body = json.dumps(meta).encode() + b"\n" + b"".join(block_hashes)
        try:
            async with self._session.post(
                self.url,
                data=body,
                headers={"Content-Type": "application/octet-stream"},
            ) as response:
                result = await response.json(content_type=None)
                if response.status != 200:
                    logger.warning_once(
                        "Mooncake snapshot match failed: HTTP %d %s",
                        response.status,
                        result,
                    )
                    return None
        except (aiohttp.ClientError, TimeoutError, ValueError) as e:
            logger.debug("Mooncake snapshot match failed: %r", e)
            return None
        if result.get("ns") != layout.namespace or not result.get("m_tokens"):
            return None
        return result["m_tokens"], result["snapshot_id"]

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None
