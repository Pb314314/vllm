# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot maintainer: one content index for many KV stores.

Every engine that runs a session KV store pushes its store events (states
published, extended, truncated, requests finished, resets) to the maintainer.
The maintainer mirrors each store's states in a radix tree, the same one the
engine's own resolver keeps, and answers one question for a request's tokens:
how many of them can each instance resume from. A router (SMG, or the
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
from vllm.v1.session.protocol import NodePublished, StoreEvent, StoreReset
from vllm.v1.session.resolver import SessionResolver, _Node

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
        self._sock.send(pickle.dumps(("event", self.stream, event), protocol=5))

    def _heartbeat(self) -> None:
        # Own socket: ZMQ sockets are not thread safe.
        sock = self._ctx.socket(zmq.PUSH)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self.address)
        while not self._stop.wait(HEARTBEAT_S):
            sock.send(pickle.dumps(("beat", self.stream, self.instance)))
        sock.close()

    def close(self) -> None:
        self._stop.set()
        self._sock.close()


# ------------------------------------------------------------------ mirrors
class MirrorResolver(SessionResolver):
    """The engine resolver's tree, fed only by store events. It assigns no
    sessions; it only answers how far a token sequence resumes."""

    def __init__(self, alignment: int = 1, lookahead: int = 0) -> None:
        super().__init__()
        self.alignment = alignment
        self.lookahead = lookahead

    def _insert(self, event: NodePublished) -> None:
        self.nodes[event.node_id] = _Node(
            event.end, event.commit_points, DEFAULT_NAMESPACE
        )
        self.resume_anywhere = event.commit_points is None
        self._add_path(event.node_id, event.tokens)

    def peek(self, tokens: bytes, limit: int) -> tuple[int, int]:
        """(resumable length, matched length) for packed tokens."""
        path, matched = self._match(DEFAULT_NAMESPACE, tokens, limit)
        path, matched = self._live_match(path, matched)
        for candidate in self._candidates(path, matched):
            # The store's own rounding of a candidate.
            node = self.nodes[candidate.node_id]
            length = _resume_length(
                node.end,
                node.commit_points,
                min(candidate.length - self.lookahead, limit),
                self.alignment,
            )
            if length:
                return length, matched
        return 0, matched


@dataclass
class _Stream:
    instance: str
    mirror: MirrorResolver
    synced: bool = True
    last_seen: float = field(default_factory=time.monotonic)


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
        self.load: dict[str, _Load] = {}
        # Cost of one in-flight request, in prefill tokens: keeps decode load
        # and KV memory from piling onto the instance with the best hits.
        self.decode_weight = decode_weight
        self.inflight_requests: dict[str, tuple[str, int, bool]] = {}
        self.num_events = 0
        self.num_gaps = 0
        self.num_lookups = 0
        self.lookup_seconds = 0.0
        self.route_hit_tokens = 0
        self.route_tokens = 0

    # -------------------------------------------------------------- events
    def on_message(self, message: tuple) -> None:
        kind, stream_id = message[0], message[1]
        stream = self.streams.get(stream_id)
        if kind == "hello":
            alignment, lookahead = message[3:5] if len(message) > 3 else (1, 0)
            self.streams[stream_id] = _Stream(
                message[2], MirrorResolver(alignment, lookahead)
            )
            self.load.setdefault(message[2], _Load())
            logger.info("Snapshot stream %x from %s", stream_id, message[2])
            return
        if stream is None:
            # Events from before this maintainer started: unusable until the
            # engine restarts its stream.
            if kind == "beat":
                self.load.setdefault(message[2], _Load())
            return
        stream.last_seen = time.monotonic()
        if kind != "event":
            return
        event = message[2]
        self.num_events += 1
        if not stream.synced:
            return
        if event.seq != stream.mirror.seq + 1:
            self.num_gaps += 1
            stream.synced = False
            logger.warning(
                "Snapshot stream %x of %s lost events (%d -> %d); ignoring it",
                stream_id,
                stream.instance,
                stream.mirror.seq,
                event.seq,
            )
            return
        if isinstance(event, StoreReset):
            stream.mirror.seq = event.seq
            stream.mirror._reset(event.epoch)
            return
        stream.mirror.apply(event)

    def expire(self) -> None:
        now = time.monotonic()
        for stream_id, stream in list(self.streams.items()):
            if now - stream.last_seen > STREAM_TIMEOUT_S:
                logger.warning("Snapshot stream %x of %s timed out", stream_id,
                               stream.instance)
                del self.streams[stream_id]

    # -------------------------------------------------------------- queries
    def lookup(self, tokens: bytes, limit: int) -> dict[str, tuple[int, int]]:
        """instance -> (resumable length, matched length)."""
        start = time.perf_counter()
        hits: dict[str, tuple[int, int]] = {}
        for stream in self.streams.values():
            if not stream.synced:
                continue
            hit = stream.mirror.peek(tokens, limit)
            if hit > hits.get(stream.instance, (0, 0)):
                hits[stream.instance] = hit
        self.num_lookups += 1
        self.lookup_seconds += time.perf_counter() - start
        return hits

    def route(
        self, request_id: str, tokens: bytes, limit: int, instances: list[str]
    ) -> tuple[str, int, dict[str, tuple[int, int]]]:
        """Pick the instance with the earliest expected prefill finish:
        uncached tokens + queued prefill + decode_weight x in-flight."""
        hits = self.lookup(tokens, limit)
        num_tokens = len(tokens) // 4

        def cost(instance: str) -> tuple[float, int]:
            load = self.load.setdefault(instance, _Load())
            uncached = num_tokens - hits.get(instance, (0, 0))[0]
            return (
                uncached + load.pending_prefill + self.decode_weight * load.inflight,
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
                    "seq": s.mirror.seq,
                    "nodes": len(s.mirror.nodes),
                }
                for k, s in self.streams.items()
            },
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
