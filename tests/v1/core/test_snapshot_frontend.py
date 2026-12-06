# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The default (VLLM_SNAPSHOT_MAINTAINER unset or `auto`): a maintainer
process started next to the server, a real publisher (ZMQ, heartbeat thread)
on the engine, and the frontend's query client attaching candidates."""

import asyncio
import os
import time
from types import SimpleNamespace

import pytest

from vllm.sampling_params import SamplingParams
from vllm.v1.session import frontend
from vllm.v1.session.index import BINDING_ARG
from vllm.v1.session.maintainer import EventPublisher, SnapshotMaintainer

from .test_snapshot_external import Engine


def _request(tokens, cache_salt=None, extra=None):
    return SimpleNamespace(
        prompt_token_ids=list(tokens),
        sampling_params=SamplingParams(max_tokens=2, extra_args=extra),
        mm_features=None,
        prompt_embeds=None,
        lora_request=None,
        cache_salt=cache_salt,
    )


@pytest.fixture(params=["unset", "auto"])
def auto(monkeypatch, request):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    monkeypatch.setenv("PYTHONPATH", root)
    if request.param == "auto":
        monkeypatch.setenv("VLLM_SNAPSHOT_MAINTAINER", "auto")
    else:
        monkeypatch.delenv("VLLM_SNAPSHOT_MAINTAINER", raising=False)
    for key in ("VLLM_SNAPSHOT_MAINTAINER_QUERIES",
                "VLLM_SNAPSHOT_INSTANCE", "VLLM_SNAPSHOT_FRONTEND_QUERIES"):
        monkeypatch.delenv(key, raising=False)
    assert frontend.start_local_maintainer()
    yield
    frontend.stop_local_maintainer()


def test_auto_maintainer_serves_the_frontend(auto):
    assert os.environ["VLLM_SNAPSHOT_MAINTAINER"].startswith("ipc://")
    engine = Engine(SnapshotMaintainer(), "local", hybrid=True)
    # Its events go to the server's maintainer process instead.
    engine.h.mirrored = False
    store = engine.h.store
    publisher = EventPublisher(
        os.environ["VLLM_SNAPSHOT_MAINTAINER"],
        os.environ["VLLM_SNAPSHOT_INSTANCE"],
        store.resume_alignment,
        store.draft_lookahead,
        dump=engine.index.dump,
        base=engine.index.base,
        query_address=os.environ["VLLM_SNAPSHOT_MAINTAINER_QUERIES"],
    )
    store._listeners[:] = [engine.index.apply, publisher]
    engine.index.stream = publisher.stream
    client = frontend.SnapshotQueryClient()

    async def scenario():
        system = list(range(1000, 1700))
        tokens = system + [1] * 100
        # Nothing saved yet: no candidates, the request still runs and saves.
        request = _request(tokens)
        await client.attach(request)
        payload = (request.sampling_params.extra_args or {}).get(BINDING_ARG)
        assert not (payload and payload["c"])
        _, cached = engine.turn(tokens, payload=payload)
        assert cached == 0
        # A second session with the same system prompt: the maintainer says
        # how far it agrees with saved states, so the engine keeps a state
        # where they part (the system prompt's end).
        async def ask(tokens, want_candidates):
            deadline = time.monotonic() + 10
            while True:
                # A client-written binding is replaced, never passed on.
                request = _request(tokens, extra={BINDING_ARG: {"stream": 1, "c": []}})
                await client.attach(request)
                payload = request.sampling_params.extra_args.get(BINDING_ARG)
                ready = payload and (payload["c"] if want_candidates else payload["m"])
                if ready or time.monotonic() > deadline:
                    return payload
                await asyncio.sleep(0.1)

        payload = await ask(system + [2] * 100, want_candidates=False)
        assert payload["m"] >= 690
        engine.turn(system + [2] * 100, payload=payload)
        # A third session starts from that state.
        follow = system + [3] * 100
        payload = await ask(follow, want_candidates=True)
        assert payload["stream"] == publisher.stream and payload["c"]
        _, cached = engine.turn(follow, payload=payload)
        assert cached > 0
        assert engine.index.num_rejected == 0
        # Multimodal requests are not asked about (only the engine keys
        # their content): they compute from scratch.
        request = _request(follow)
        request.mm_features = [object()]
        await client.attach(request)
        assert client.num_skipped == 1

    asyncio.run(scenario())
    publisher.close() if hasattr(publisher, "close") else None


def test_requests_go_on_when_the_maintainer_is_gone(auto, monkeypatch):
    monkeypatch.setattr(frontend, "QUERY_TIMEOUT_S", 0.2)
    client = frontend.SnapshotQueryClient()
    frontend.stop_local_maintainer()

    async def scenario():
        request = _request(list(range(100)))
        started = time.monotonic()
        await client.attach(request)
        assert time.monotonic() - started < 1
        assert not (request.sampling_params.extra_args or {}).get(BINDING_ARG)
        assert client.num_timeouts == 1

    asyncio.run(scenario())
