# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The serving frontend's side of the snapshot maintainer.

The engine never matches requests to snapshots; the maintainer does. With
VLLM_SNAPSHOT_MAINTAINER unset (or `auto`), `vllm serve --session-cache`
starts a maintainer process next to itself (IPC sockets, stopped with the
server) and the frontend asks it for each request's candidates before
handing the request to the engine -- the role a router plays when several
instances share one maintainer (VLLM_SNAPSHOT_MAINTAINER=<address>).

A request the maintainer does not answer in time (or a multimodal / prompt
embedding request, whose content keys only the engine computes) goes without
candidates: it computes from scratch, and its states are still saved."""

from __future__ import annotations

import asyncio
import atexit
import os
import pickle
import secrets
import subprocess
import sys
import tempfile
from array import array
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.session.index import BINDING_ARG

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreRequest

logger = init_logger(__name__)

QUERY_TIMEOUT_S = float(os.environ.get("VLLM_SNAPSHOT_QUERY_TIMEOUT_S", "0.5"))
_process: subprocess.Popen | None = None


def maintainer_mode() -> str:
    """`auto` (a maintainer of this server's own, the default) or the
    address of a shared one."""
    return os.environ.get("VLLM_SNAPSHOT_MAINTAINER") or "auto"


def start_local_maintainer() -> bool:
    """Unless VLLM_SNAPSHOT_MAINTAINER names a shared maintainer: start one
    for this server and point the engine at it (environment the engine
    processes inherit). Returns whether the frontend should attach
    candidates."""
    global _process
    if maintainer_mode() != "auto":
        return os.environ.get("VLLM_SNAPSHOT_FRONTEND_QUERIES") == "1"
    base = os.path.join(tempfile.gettempdir(), f"vllm-snap-{secrets.token_hex(6)}")
    events, queries = f"ipc://{base}-ev", f"ipc://{base}-q"
    _process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "vllm.v1.session.maintainer",
            "--events",
            events,
            "--queries",
            queries,
        ],
        start_new_session=True,
    )
    atexit.register(stop_local_maintainer)
    os.environ.update(
        VLLM_SNAPSHOT_MAINTAINER=events,
        VLLM_SNAPSHOT_MAINTAINER_QUERIES=queries,
        VLLM_SNAPSHOT_INSTANCE=os.environ.get("VLLM_SNAPSHOT_INSTANCE") or "local",
        VLLM_SNAPSHOT_FRONTEND_QUERIES="1",
    )
    logger.info("Started a snapshot maintainer (pid %d) at %s", _process.pid, base)
    return True


def stop_local_maintainer() -> None:
    global _process
    if _process is not None and _process.poll() is None:
        _process.terminate()
        try:
            _process.wait(5)
        except subprocess.TimeoutExpired:
            _process.kill()
    _process = None


class SnapshotQueryClient:
    """Asks the maintainer for this instance's candidates (op "bind")."""

    def __init__(self) -> None:
        import zmq
        import zmq.asyncio

        self.address = os.environ["VLLM_SNAPSHOT_MAINTAINER_QUERIES"]
        self.instance = os.environ.get("VLLM_SNAPSHOT_INSTANCE", "local")
        self._ctx = zmq.asyncio.Context.instance()
        self._sock = self._ctx.socket(zmq.DEALER)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(self.address)
        self._waiting: dict[bytes, asyncio.Future] = {}
        self._reader: asyncio.Task | None = None
        self._next = 0
        self.num_attached = 0
        self.num_timeouts = 0
        self.num_skipped = 0

    async def _read(self) -> None:
        while True:
            tag, raw = await self._sock.recv_multipart()
            future = self._waiting.pop(tag, None)
            if future is not None and not future.done():
                future.set_result(pickle.loads(raw))

    async def attach(self, request: EngineCoreRequest) -> None:
        """Puts the maintainer's candidates in the request (replacing any the
        client sent: candidates come from the maintainer only)."""
        params = request.sampling_params
        if params is None:
            return
        if params.extra_args:
            params.extra_args.pop(BINDING_ARG, None)
        tokens = request.prompt_token_ids
        if (
            tokens is None
            or len(tokens) < 2
            or request.mm_features
            or request.prompt_embeds is not None
        ):
            self.num_skipped += 1
            return
        if self._reader is None or self._reader.done():
            self._reader = asyncio.get_running_loop().create_task(self._read())
        packed = array("i", tokens).tobytes()
        lora = request.lora_request.lora_name if request.lora_request else None
        self._next += 1
        tag = self._next.to_bytes(8, "little")
        future = asyncio.get_running_loop().create_future()
        self._waiting[tag] = future
        query = ("bind", self.instance, packed, len(tokens) - 1, (request.cache_salt, lora))
        await self._sock.send_multipart([pickle.dumps((tag, query))])
        try:
            payload = await asyncio.wait_for(future, QUERY_TIMEOUT_S)
        except asyncio.TimeoutError:
            self._waiting.pop(tag, None)
            self.num_timeouts += 1
            return
        if isinstance(payload, dict):
            if params.extra_args is None:
                params.extra_args = {}
            params.extra_args[BINDING_ARG] = payload
            self.num_attached += 1
