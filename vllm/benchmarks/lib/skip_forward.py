# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import contextlib
import ssl
from collections.abc import AsyncIterator

import aiohttp

CLEAR_ATTEMPTS = 10


class SkipForward:
    """Makes the server skip the forward pass while the prefix cache is filled.

    The prefix cache holds garbage KV until this context manager exits, which clears it.
    """

    def __init__(
        self,
        base_url: str,
        headers: dict | None,
        ssl_context: ssl.SSLContext | bool | None,
    ):
        self.base_url = base_url
        self.headers = headers
        self.ssl_context = ssl_context
        self.needs_clear = False

    async def __aenter__(self) -> "SkipForward":
        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(ssl=self.ssl_context),
            headers=self.headers,
            trust_env=True,
            timeout=aiohttp.ClientTimeout(total=60),
        )
        return self

    async def __aexit__(self, *exc_info) -> None:
        async with self.session:
            if self.needs_clear:
                await self._clear_garbage_kv()

    @contextlib.asynccontextmanager
    async def during_fill(self) -> AsyncIterator[None]:
        """Skip the forward pass inside this context."""
        self.needs_clear = True
        await self._switch(True)
        try:
            yield
        finally:
            num_skipped = await self._switch(False)
        if not num_skipped or 0 in num_skipped:
            raise RuntimeError(
                "The cache fill did not skip the forward pass on every worker: "
                f"{num_skipped}"
            )
        print(
            "WARNING: the prefix cache holds garbage KV until the end of this run. "
            "Generated texts are invalid."
        )

    async def _switch(self, enabled: bool) -> list[int]:
        """Call `Worker.set_skip_forward` and return its result for each worker."""
        body = {"method": "set_skip_forward", "args": [enabled]}
        async with self.session.post(
            f"{self.base_url}/collective_rpc", json=body
        ) as response:
            if response.status != 200:
                if enabled and response.status == 404:
                    self.needs_clear = False  # Not in dev mode.
                raise RuntimeError(
                    f"set_skip_forward({enabled}) failed with HTTP {response.status}: "
                    f"{await response.text()}. The server must run with "
                    "VLLM_SERVER_DEV_MODE=1 and a setup that supports it."
                )
            return [int(count) for count in (await response.json())["results"]]

    async def _clear_garbage_kv(self) -> None:
        url = f"{self.base_url}/reset_prefix_cache?reset_external=true"
        cleared = False
        try:
            for _ in range(CLEAR_ATTEMPTS):
                # A failed request must not hide the results or the original error.
                with contextlib.suppress(Exception):
                    # Sent again in case the earlier switch was lost.
                    await self._switch(False)
                    async with self.session.post(url, raise_for_status=True) as resp:
                        cleared = (await resp.json())["success"]
                if cleared:
                    print("Cleared the garbage KV from the prefix cache.")
                    return
                # Offload transfers that are still running block the reset.
                await asyncio.sleep(1)
        finally:
            if not cleared:  # Also when the user interrupts the retries.
                print(
                    "WARNING: could not clear the garbage KV. The server may still "
                    "skip the forward pass. Restart it."
                )
