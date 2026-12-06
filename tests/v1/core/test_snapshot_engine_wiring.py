# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""connect_engine(): what the engine core runs at startup to wire the
session cache (snapshot index, and the publisher to a shared maintainer)."""

import pickle
import uuid
from types import SimpleNamespace

import zmq

from vllm.v1.session.engine import connect_engine
from vllm.v1.session.maintainer import pack

from .test_session_kv_cache import Harness
from .test_snapshot_maintainer_process import Maintainer, _free_port_pair, _wait


def _fresh(**kwargs) -> Harness:
    h = Harness(hybrid=True, **kwargs)
    h.store._listeners.clear()
    h.store._find_state = None
    # The harness's own in-process maintainer no longer gets the events.
    h.mirrored = False
    return h


def test_without_a_maintainer_address_the_index_follows_the_store(monkeypatch):
    monkeypatch.delenv("VLLM_SNAPSHOT_MAINTAINER", raising=False)
    h = _fresh()
    index, publisher = connect_engine(h.store, SimpleNamespace(waiting=[], running=[]))
    assert publisher is None
    h.index = index
    request = h.add(list(range(1000, 1700)))
    h.run(request)
    assert h.store.nodes and set(index.entries) == set(h.store.nodes)


def test_with_a_maintainer_address_states_reach_the_maintainer(monkeypatch):
    port = _free_port_pair()
    maintainer = Maintainer(port)
    maintainer.start()
    try:
        monkeypatch.setenv("VLLM_SNAPSHOT_MAINTAINER", f"tcp://127.0.0.1:{port}")
        monkeypatch.setenv("VLLM_SNAPSHOT_INSTANCE", "a")
        monkeypatch.delenv("VLLM_SNAPSHOT_MAINTAINER_QUERIES", raising=False)
        h = _fresh()
        woken = []
        index, publisher = connect_engine(
            h.store, SimpleNamespace(waiting=[], running=[]), lambda: woken.append(1)
        )
        assert publisher is not None and index.stream == publisher.stream
        h.index = index
        tokens = list(range(1000, 1700))
        h.run(h.add(tokens))
        client = zmq.Context.instance().socket(zmq.DEALER)
        client.setsockopt(zmq.LINGER, 0)
        client.connect(f"tcp://127.0.0.1:{port + 1}")

        def hit() -> int:
            tag = uuid.uuid4().bytes
            query = ("lookup", pack(tokens + [1] * 10), len(tokens) + 9, (None, None))
            client.send_multipart([pickle.dumps((tag, query))])
            if not client.poll(2000):
                return 0
            _, raw = client.recv_multipart()
            return pickle.loads(raw).get("a", (0, 0))[0]

        _wait(lambda: hit() > 0, timeout=30)
    finally:
        maintainer.kill()
