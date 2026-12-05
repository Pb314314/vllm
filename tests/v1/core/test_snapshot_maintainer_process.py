# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The maintainer as its own process over real ZMQ: engines (real stores,
real publishers with their heartbeat threads) keep working while the
maintainer is killed (SIGKILL) and restarted; after the next heartbeat and
event each engine resends its states and the answers equal store reuse
again."""

import os
import pickle
import socket
import subprocess
import sys
import threading
import time
import uuid

import zmq

from vllm.v1.session.maintainer import EventPublisher, pack, resolver_base, resolver_dump

from .test_session_kv_cache import Harness


def _free_port_pair() -> int:
    while True:
        with socket.socket() as a, socket.socket() as b:
            a.bind(("127.0.0.1", 0))
            port = a.getsockname()[1]
            try:
                b.bind(("127.0.0.1", port + 1))
            except OSError:
                continue
            return port


class Maintainer:
    def __init__(self, port: int) -> None:
        self.port = port
        self.proc = None

    def start(self) -> None:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))))
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "vllm.v1.session.maintainer",
             "--events", f"tcp://127.0.0.1:{self.port}",
             "--queries", f"tcp://127.0.0.1:{self.port + 1}"],
            env={**os.environ, "PYTHONPATH": root},
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def kill(self) -> None:
        self.proc.kill()
        self.proc.wait()


def _ask(sock, *query, timeout=20.0):
    tag = uuid.uuid4().bytes
    sock.send_multipart([pickle.dumps((tag, query))])
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if sock.poll(500):
            rtag, raw = sock.recv_multipart()
            if rtag == tag:
                return pickle.loads(raw)
    raise TimeoutError(query)


def _wait(predicate, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.2)
    raise TimeoutError


def test_maintainer_killed_and_restarted():
    port = _free_port_pair()
    maintainer = Maintainer(port)
    maintainer.start()
    ctx = zmq.Context.instance()
    client = ctx.socket(zmq.DEALER)
    client.connect(f"tcp://127.0.0.1:{port + 1}")
    engines, publishers, woken = {}, {}, {}
    for name in ("a", "b"):
        h = Harness(hybrid=True)
        publisher = EventPublisher(
            f"tcp://127.0.0.1:{port}", name, h.store.resume_alignment,
            h.store.draft_lookahead, dump=resolver_dump(h.resolver),
            base=resolver_base(h.resolver),
        )
        h.store.connect(publisher, h.resolver.resolve)
        engines[name] = h
        publishers[name] = publisher
        # Like the engine loop: the heartbeat thread wakes it, and it sends
        # the dump between steps.
        woken[name] = threading.Event()
        publisher.wake = woken[name].set
    system = list(range(1000, 1400))
    history = {}

    def turn(name, key):
        h = engines[name]
        tokens = history.get(key, system + [hash(key) % 50] * 30) + [7] * 60
        request = h.add(tokens, max_tokens=2)
        h.step()
        reused = h.cached[request.request_id]
        h.run(request)
        history[key] = list(request.all_token_ids)
        return tokens, reused

    def predicted(name, tokens):
        hits = _ask(client, "lookup", pack(tokens), len(tokens) - 1)
        return hits.get(name, (0, 0))[0]

    def agree(rounds=6):
        for i in range(rounds):
            name = "ab"[i % 2]
            key = (name, i % 3)
            tokens = history.get(key, system + [hash(key) % 50] * 30) + [7] * 60
            # Let the maintainer take in the events already sent.
            time.sleep(0.3)
            expect = predicted(name, tokens)
            _, reused = turn(name, key)
            assert expect == reused, (name, key, expect, reused)

    try:
        time.sleep(2)
        agree()
        stats = _ask(client, "stats")
        # Startup: a beat overtaking the hello must not cost a resync.
        assert stats["dumps"] == 0 and stats["gaps"] == 0, stats
        nodes_before = stats["tree_nodes"]
        assert nodes_before > 0

        maintainer.kill()
        # Engines keep serving while it is down.
        for i in range(4):
            turn("ab"[i % 2], ("ab"[i % 2], i % 3))
        maintainer.start()
        # Traffic goes on; heartbeats get 'resync' and the next event of each
        # engine sends a dump.
        # Engine a keeps serving; engine b is idle (no store events) and must
        # resync through its wake-up alone.
        deadline = time.monotonic() + 90
        k = 0
        while time.monotonic() < deadline:
            k += 1
            turn("a", ("a", "probe", k))
            for name, event in woken.items():
                if event.is_set():
                    event.clear()
                    publishers[name].resync_now()
            try:
                if _ask(client, "stats", timeout=1.0)["dumps"] >= 2:
                    break
            except TimeoutError:
                pass
            time.sleep(1.0)
        final = _ask(client, "stats")
        assert final["dumps"] >= 2, (final, {n: (e.store is not None) for n, e in engines.items()})
        stats = _ask(client, "stats")
        assert all(s["synced"] for s in stats["streams"].values())
        assert stats["tree_nodes"] > 0
        agree()
    finally:
        maintainer.kill()
