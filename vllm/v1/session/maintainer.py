# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot maintainer: one content index for many KV stores.

Every engine that runs a session KV store pushes its store events (states
published, extended, truncated, requests finished, resets) to the maintainer.
The maintainer keeps the states of all stores in one radix tree (shared
prefixes stored once, each state tagged with its store) and answers one
question for a request's tokens: how many of them can each instance resume
from, exactly as that instance's store would. A router (SMG, or the
maintainer's own routing mode) uses the answer to pick the instance.

Experiment version:
  * the engine still resolves locally, so a stale or wrong answer here can
    only cost hits, never correctness;
  * one namespace (no cache salt, no LoRA), text tokens only;
  * transport: ZMQ PUSH/PULL for events, DEALER/ROUTER for queries, pickled
    plain data (trusted, cluster-internal).

Engine side: set VLLM_SNAPSHOT_MAINTAINER=tcp://host:port (the event address)
and VLLM_SNAPSHOT_INSTANCE=<the URL a router sends this engine's requests to>.
"""

import os
import pickle
import secrets
import threading
import time
from array import array
from collections.abc import Hashable
from dataclasses import dataclass, field

import zmq

from vllm.logger import init_logger
from vllm.v1.core.session_kv_cache_manager import _resume_length
from vllm.v1.session.protocol import (
    NodeExtended,
    NodeId,
    NodePublished,
    NodeTruncated,
    RequestFinished,
    StoreEvent,
    StoreReset,
)
from vllm.v1.session.resolver import MAX_CANDIDATES, SessionResolver, _Node

logger = init_logger(__name__)

DEFAULT_NAMESPACE: Hashable = (None, None)
HEARTBEAT_S = 1.0
# A stream whose engine sent nothing for this long is dropped with its states.
STREAM_TIMEOUT_S = 15.0


# --------------------------------------------------------------------- engine
class EventPublisher:
    """Store listener that forwards every event to the maintainer. Sends are
    queued by ZMQ, so the engine never waits on the maintainer."""

    def __init__(
        self, address: str, instance: str, alignment: int = 1, lookahead: int = 0
    ) -> None:
        self.address = address
        self.instance = instance
        # Identifies this store's event stream (seq restarts per stream).
        self.stream = secrets.randbits(63)
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.PUSH)
        self._sock.setsockopt(zmq.SNDHWM, 0)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(address)
        # How the store rounds a candidate down (see SessionKVCacheManager).
        self._sock.send(
            pickle.dumps(("hello", self.stream, instance, alignment, lookahead))
        )
        self.sent_seq = 0
        self._stop = threading.Event()
        self._beat = threading.Thread(
            target=self._heartbeat, name="snapshot-heartbeat", daemon=True
        )
        self._beat.start()
        logger.info(
            "Snapshot events -> %s as instance %s (stream %x)",
            address,
            instance,
            self.stream,
        )

    def __call__(self, event: StoreEvent) -> None:
        self.sent_seq = event.seq
        self._sock.send(pickle.dumps(("event", self.stream, event), protocol=5))

    def _heartbeat(self) -> None:
        # Own socket: ZMQ sockets are not thread safe.
        sock = self._ctx.socket(zmq.PUSH)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self.address)
        while not self._stop.wait(HEARTBEAT_S):
            sock.send(
                pickle.dumps(("beat", self.stream, self.instance, self.sent_seq))
            )
        sock.close()

    def close(self) -> None:
        self._stop.set()
        self._sock.close()


# --------------------------------------------------------------- the tree
class GlobalTree(SessionResolver):
    """One radix tree over the states of every store. A state (node) belongs
    to exactly one store: its NodeId's origin is drawn per store, so ids never
    collide. Shared prefixes are stored once; a vertex lists every state whose
    path runs through it, whichever store holds it. The tree assigns no
    sessions; it only answers, per store, how far a token sequence resumes."""

    def __init__(self, on_remove=None) -> None:
        super().__init__()
        self.owner: dict[NodeId, "_Stream"] = {}
        self.on_remove = on_remove

    def insert(self, stream: "_Stream", event: NodePublished) -> None:
        namespace = event.namespace if event.namespace is not None else DEFAULT_NAMESPACE
        self.nodes[event.node_id] = _Node(event.end, event.commit_points, namespace)
        self.owner[event.node_id] = stream
        stream.nodes.add(event.node_id)
        if event.commit_points is None:
            self.resume_anywhere = True
        self._add_path(event.node_id, event.tokens)

    def path_of(self, node_id: NodeId) -> bytes:
        return self._node_path(self.nodes[node_id])

    def remove(self, node_id: NodeId) -> None:
        stream = self.owner.pop(node_id, None)
        if stream is not None:
            stream.nodes.discard(node_id)
        if self.on_remove is not None:
            self.on_remove(node_id)
        self._truncate(node_id, 0, None)

    def apply_event(self, stream: "_Stream", event: StoreEvent) -> None:
        if isinstance(event, NodePublished):
            self.insert(stream, event)
        elif isinstance(event, NodeExtended):
            if event.node_id in self.nodes:
                self._extend(event)
        elif isinstance(event, NodeTruncated):
            if event.end == 0:
                self.remove(event.node_id)
            else:
                self._truncate(event.node_id, event.end, event.commit_points)
        elif isinstance(event, StoreReset):
            self.drop(stream)

    def drop(self, stream: "_Stream") -> None:
        """Forget every state of one store (reset, resync, timeout)."""
        for node_id in list(stream.nodes):
            self.remove(node_id)

    def peek(
        self, tokens: bytes, limit: int, namespace: Hashable = DEFAULT_NAMESPACE
    ) -> tuple[dict["_Stream", int], int]:
        """Per store: the length its store would resume (its candidates in
        the order its own resolver ranks them, each rounded the way that store
        rounds); and the matched length over all stores."""
        # A namespace has its own root: states of another namespace are never
        # on the path, whatever the tokens.
        path, matched = self._match(namespace, tokens, limit)
        found: dict[_Stream, dict[NodeId, int]] = {}

        def offer(node_id: NodeId, length: int) -> None:
            stream = self.owner[node_id]
            mine = found.setdefault(stream, {})
            if node_id not in mine and len(mine) < MAX_CANDIDATES:
                mine[node_id] = length

        for vertex in reversed(path):
            reach = min(vertex.depth, matched)
            if self.resume_anywhere:
                for node_id in reversed(vertex.owners):
                    node = self.nodes[node_id]
                    if node.commit_points is None and node.end >= reach:
                        offer(node_id, reach)
            for node_id in reversed(vertex.ends):
                length = self._resume_length(self.nodes[node_id], reach)
                if length:
                    offer(node_id, length)
        hits: dict[_Stream, int] = {}
        for stream, candidates in found.items():
            ranked = sorted(candidates.items(), key=lambda kv: (-kv[1], -kv[0].local))
            for node_id, length in ranked[:MAX_CANDIDATES]:
                node = self.nodes[node_id]
                rounded = _resume_length(
                    node.end,
                    node.commit_points,
                    min(length - stream.lookahead, limit),
                    stream.alignment,
                )
                if rounded:
                    hits[stream] = rounded
                    break
        return hits, matched


@dataclass(eq=False)
class _Stream:
    instance: str
    alignment: int = 1
    lookahead: int = 0
    seq: int = 0
    # Last seq the engine reports having sent (heartbeat): seq lag.
    sent_seq: int = 0
    synced: bool = True
    last_seen: float = field(default_factory=time.monotonic)
    nodes: set = field(default_factory=set)


@dataclass
class _Load:
    # Uncached prompt tokens of routed requests whose first output has not
    # come back yet (prefill still queued or running).
    pending_prefill: int = 0
    inflight: int = 0
    routed: int = 0


class SnapshotMaintainer:
    """Content index over many stores, plus (optionally) the routing choice."""

    def __init__(self, decode_weight: float = 2048.0) -> None:
        self.streams: dict[int, _Stream] = {}
        self.tree = GlobalTree(on_remove=self._forget_node)
        self.load: dict[str, _Load] = {}
        # Cost of one in-flight request, in prefill tokens: keeps decode load
        # and KV memory from piling onto the instance with the best hits.
        self.decode_weight = decode_weight
        self.inflight_requests: dict[str, tuple[str, int, bool]] = {}
        self.num_events = 0
        self.num_gaps = 0
        self.num_lookups = 0
        self.lookup_seconds = 0.0
        self.sessions: dict[tuple, NodeId] = {}
        self.cursor_of: dict[NodeId, set] = {}
        self.last_hint: str | None = None
        self.num_session_verified = 0
        self.num_session_mismatch = 0
        self.num_session_unknown = 0
        self.route_hit_tokens = 0
        self.route_tokens = 0

    # -------------------------------------------------------------- events
    def on_message(self, message: tuple) -> None:
        kind, stream_id = message[0], message[1]
        stream = self.streams.get(stream_id)
        if kind == "hello":
            alignment, lookahead = message[3:5] if len(message) > 3 else (1, 0)
            if stream is not None:
                self.tree.drop(stream)
            self.streams[stream_id] = _Stream(message[2], alignment, lookahead)
            self.load.setdefault(message[2], _Load())
            logger.info("Snapshot stream %x from %s", stream_id, message[2])
            return
        if stream is None:
            # A stream this maintainer never saw start (it restarted): unusable
            # until the engine resends its states.
            return
        stream.last_seen = time.monotonic()
        if kind == "beat":
            if len(message) > 3:
                stream.sent_seq = message[3]
            return
        if kind != "event":
            return
        event = message[2]
        self.num_events += 1
        if not stream.synced:
            return
        if event.seq != stream.seq + 1:
            self.num_gaps += 1
            stream.synced = False
            self.tree.drop(stream)
            logger.warning(
                "Snapshot stream %x of %s lost events (%d -> %d); dropped its states",
                stream_id,
                stream.instance,
                stream.seq,
                event.seq,
            )
            return
        stream.seq = event.seq
        if isinstance(event, RequestFinished):
            self._on_finished(stream, event)
        else:
            self.tree.apply_event(stream, event)

    def expire(self) -> None:
        now = time.monotonic()
        for stream_id, stream in list(self.streams.items()):
            if now - stream.last_seen > STREAM_TIMEOUT_S:
                logger.warning("Snapshot stream %x of %s timed out", stream_id,
                               stream.instance)
                self.tree.drop(stream)
                del self.streams[stream_id]

    # ------------------------------------------------------------ sessions
    def _on_finished(self, stream: _Stream, event: RequestFinished) -> None:
        """Remember a client session's latest state, as a hint only."""
        node_id = event.node_id
        if event.session_id is None or node_id is None or node_id not in self.tree.nodes:
            return
        key = (self.tree.nodes[node_id].namespace, event.session_id)
        previous = self.sessions.get(key)
        if previous is not None and previous != node_id:
            self.cursor_of[previous].discard(key)
        self.sessions[key] = node_id
        self.cursor_of.setdefault(node_id, set()).add(key)

    def _forget_node(self, node_id: NodeId) -> None:
        for key in self.cursor_of.pop(node_id, ()):
            if self.sessions.get(key) == node_id:
                del self.sessions[key]

    def _session_hint(
        self, tokens: bytes, namespace: Hashable, session_id: str | None
    ) -> str | None:
        """The instance holding the session's latest state, if the request's
        tokens really extend that state's content; else None. A session id
        never grants content: a wrong, stale or someone else's id only loses
        the hint (and is counted)."""
        if session_id is None:
            return None
        node_id = self.sessions.get((namespace, session_id))
        if node_id is None:
            self.num_session_unknown += 1
            return None
        path = self.tree.path_of(node_id)
        if not tokens.startswith(path):
            self.num_session_mismatch += 1
            return None
        self.num_session_verified += 1
        return self.tree.owner[node_id].instance

    # -------------------------------------------------------------- queries
    def lookup(
        self,
        tokens: bytes,
        limit: int,
        namespace: Hashable = DEFAULT_NAMESPACE,
        session_id: str | None = None,
    ) -> dict[str, tuple[int, int]]:
        """instance -> (resumable length, matched length over all instances),
        by token match within the namespace. The session id cannot change it."""
        start = time.perf_counter()
        per_stream, matched = self.tree.peek(tokens, limit, namespace)
        hits: dict[str, tuple[int, int]] = {}
        for stream, length in per_stream.items():
            if stream.synced and length > hits.get(stream.instance, (0, 0))[0]:
                hits[stream.instance] = (length, matched)
        self.last_hint = self._session_hint(tokens, namespace, session_id)
        self.num_lookups += 1
        self.lookup_seconds += time.perf_counter() - start
        return hits

    def route(
        self,
        request_id: str,
        tokens: bytes,
        limit: int,
        instances: list[str],
        namespace: Hashable = DEFAULT_NAMESPACE,
        session_id: str | None = None,
    ) -> tuple[str, int, dict[str, tuple[int, int]]]:
        """Pick the instance with the earliest expected prefill finish:
        uncached tokens + queued prefill + decode_weight x in-flight."""
        hits = self.lookup(tokens, limit, namespace, session_id)
        hint = self.last_hint
        num_tokens = len(tokens) // 4

        def cost(instance: str) -> tuple[float, int]:
            load = self.load.setdefault(instance, _Load())
            uncached = num_tokens - hits.get(instance, (0, 0))[0]
            return (
                uncached + load.pending_prefill + self.decode_weight * load.inflight,
                instance != hint,
                load.routed,
            )

        chosen = min(instances, key=cost)
        hit = hits.get(chosen, (0, 0))[0]
        load = self.load[chosen]
        load.pending_prefill += num_tokens - hit
        load.inflight += 1
        load.routed += 1
        self.inflight_requests[request_id] = (chosen, num_tokens - hit, True)
        self.route_tokens += num_tokens
        self.route_hit_tokens += hit
        return chosen, hit, hits

    def first_output(self, request_id: str) -> None:
        entry = self.inflight_requests.get(request_id)
        if entry is None or not entry[2]:
            return
        instance, uncached, _ = entry
        self.load[instance].pending_prefill -= uncached
        self.inflight_requests[request_id] = (instance, uncached, False)

    def finished(self, request_id: str) -> None:
        self.first_output(request_id)
        entry = self.inflight_requests.pop(request_id, None)
        if entry is not None:
            self.load[entry[0]].inflight -= 1

    def stats(self) -> dict:
        return {
            "streams": {
                f"{k:x}": {
                    "instance": s.instance,
                    "synced": s.synced,
                    "seq": s.seq,
                    "lag": max(0, s.sent_seq - s.seq),
                    "nodes": len(s.nodes),
                }
                for k, s in self.streams.items()
            },
            "tree_nodes": len(self.tree.nodes),
            "sessions": len(self.sessions),
            "session_verified": self.num_session_verified,
            "session_mismatch": self.num_session_mismatch,
            "session_unknown": self.num_session_unknown,
            "load": {k: vars(v) for k, v in self.load.items()},
            "events": self.num_events,
            "gaps": self.num_gaps,
            "lookups": self.num_lookups,
            "lookup_ms_mean": 1e3 * self.lookup_seconds / max(1, self.num_lookups),
            "route_hit_ratio": self.route_hit_tokens / max(1, self.route_tokens),
        }


# ---------------------------------------------------------------- server
def pack(tokens: list[int]) -> bytes:
    return array("i", tokens).tobytes()


def serve(event_address: str, query_address: str, decode_weight: float) -> None:
    """Single-threaded loop: apply events, answer queries.

    Queries (DEALER -> ROUTER, one frame: pickled (tag, query); replies are
    [tag, pickled answer], none when tag is None):
      ("lookup", tokens, limit)                    -> {instance: (hit, matched)}
      ("route", request_id, tokens, limit, [urls]) -> (instance, hit, lookup)
      ("first", request_id) / ("done", request_id) -> no reply
      ("stats",)                                   -> dict
    """
    maintainer = SnapshotMaintainer(decode_weight)
    ctx = zmq.Context.instance()
    events = ctx.socket(zmq.PULL)
    events.setsockopt(zmq.RCVHWM, 0)
    events.bind(event_address)
    queries = ctx.socket(zmq.ROUTER)
    queries.bind(query_address)
    poller = zmq.Poller()
    poller.register(events, zmq.POLLIN)
    poller.register(queries, zmq.POLLIN)
    logger.info("Snapshot maintainer: events %s, queries %s", event_address,
                query_address)
    last_expire = time.monotonic()
    while True:
        ready = dict(poller.poll(1000))
        # Events first: answers then reflect everything that arrived.
        if events in ready:
            while True:
                try:
                    raw = events.recv(zmq.NOBLOCK)
                except zmq.Again:
                    break
                maintainer.on_message(pickle.loads(raw))
        if queries in ready:
            while True:
                try:
                    ident, raw = queries.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
                # (tag, query): the reply carries the tag back; no tag, no reply.
                tag, query = pickle.loads(raw)
                op = query[0]
                if op == "route":
                    reply = maintainer.route(*query[1:])
                elif op == "lookup":
                    reply = maintainer.lookup(*query[1:])
                elif op == "first":
                    maintainer.first_output(query[1])
                    continue
                elif op == "done":
                    maintainer.finished(query[1])
                    continue
                elif op == "stats":
                    reply = maintainer.stats()
                else:
                    reply = None
                if tag is not None:
                    queries.send_multipart([ident, tag, pickle.dumps(reply)])
        if time.monotonic() - last_expire > HEARTBEAT_S:
            maintainer.expire()
            last_expire = time.monotonic()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="vLLM snapshot maintainer")
    parser.add_argument("--events", default="tcp://*:7100")
    parser.add_argument("--queries", default="tcp://*:7101")
    parser.add_argument(
        "--decode-weight",
        type=float,
        default=float(os.environ.get("VLLM_MAINTAINER_DECODE_WEIGHT", "2048")),
    )
    args = parser.parse_args()
    serve(args.events, args.queries, args.decode_weight)


if __name__ == "__main__":
    main()
