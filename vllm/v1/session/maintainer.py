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

Current version:
  * the engine still resolves locally, so a stale or wrong answer here can
    only cost hits, never correctness;
  * content is matched by tokens within a namespace (cache salt, LoRA);
    a session id is only a hint, verified against the tokens;
  * a restarted maintainer, or one that lost events, asks the engine (via
    its heartbeat) to resend its states;
  * text tokens only (multimodal requests are not indexed);
  * transport: ZMQ PUSH/PULL for events, DEALER/ROUTER for queries, pickled
    plain data (trusted, cluster-internal).

Engine side: set VLLM_SNAPSHOT_MAINTAINER=tcp://host:port (the event address)
and VLLM_SNAPSHOT_INSTANCE=<the URL a router sends this engine's requests to>.
"""

import dataclasses
import os
import pickle
import secrets
import threading
import time
from array import array
from collections.abc import Callable, Hashable
from typing import Any
from dataclasses import dataclass, field

import zmq

from vllm.logger import init_logger
from vllm.v1.session.protocol import (
    NodeExtended,
    NodeId,
    NodePublished,
    NodeTruncated,
    RequestFinished,
    StoreEvent,
    StoreReset,
)
from vllm.v1.session.protocol import resume_length as _resume_length
from vllm.v1.session.resolver import MAX_CANDIDATES, SessionResolver, _Node

logger = init_logger(__name__)

DEFAULT_NAMESPACE: Hashable = (None, None)
HEARTBEAT_S = 1.0
# Bumped when the event or query messages change; a stream that speaks
# another version is refused rather than misread.
PROTOCOL_VERSION = 2
# Longest stretch of event processing before queries get a turn.
EVENT_BATCH_S = 0.005
# A stream whose engine sent nothing for this long is dropped with its states.
STREAM_TIMEOUT_S = 15.0
# A routed request the router never reported done (the router died) stops
# counting as load after this long.
INFLIGHT_TIMEOUT_S = 1800.0


# --------------------------------------------------------------------- engine
class EventPublisher:
    """Store listener that forwards every event to the maintainer.

    Events go over a PUSH socket, queued by ZMQ, so the engine never waits on
    the maintainer. A heartbeat thread asks the maintainer, once a second,
    whether it still follows this store (a DEALER request with the last seq
    sent and the engine's load). If not (the maintainer restarted, or lost
    events of this stream), the next store event, on the engine thread,
    starts a new stream and sends a dump of every state the engine's
    resolver holds, then the events continue on the new stream.
    """

    def __init__(
        self,
        address: str,
        instance: str,
        alignment: int = 1,
        lookahead: int = 0,
        dump: Callable[[], tuple[list, list]] | None = None,
        load: Callable[[], dict] | None = None,
        query_address: str | None = None,
        transport: Any = None,
        base: Callable[[NodePublished], tuple | None] | None = None,
    ) -> None:
        """`transport` (tests): an object with send(message) and
        ask(query) -> reply, used instead of ZMQ sockets and the heartbeat
        thread; call beat_once() to beat."""
        self.address = address
        self.query_address = query_address or _next_port(address)
        self.instance = instance
        self.alignment = alignment
        self.lookahead = lookahead
        self._dump = dump
        self._load = load
        # resolver_base(): send a new state as its delta from a known one.
        self._base = base
        self.sent_seq = 0
        self.num_resyncs = 0
        self._resync = threading.Event()
        self._stop = threading.Event()
        # Set by the engine: wakes its loop to call resync_now().
        self.wake: Callable[[], None] | None = None
        self._transport = transport
        if transport is None:
            self._ctx = zmq.Context.instance()
            self._sock = self._ctx.socket(zmq.PUSH)
            self._sock.setsockopt(zmq.SNDHWM, 0)
            self._sock.setsockopt(zmq.LINGER, 0)
            self._sock.connect(address)
        self._start_stream(base_seq=0)
        if transport is None:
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

    def _start_stream(self, base_seq: int, dump_follows: bool = False) -> None:
        # Identifies this store's event stream; its events continue base_seq.
        # With dump_follows the maintainer trusts the stream only once the
        # dump has arrived (a lost dump must not leave it silently empty).
        self.stream = secrets.randbits(63)
        self._send(
            (
                "hello",
                self.stream,
                self.instance,
                self.alignment,
                self.lookahead,
                base_seq,
                PROTOCOL_VERSION,
                dump_follows,
            )
        )

    def __call__(self, event: StoreEvent) -> None:
        if self._resync.is_set() and self._dump is not None:
            # The resolver has already applied `event`: the dump includes it.
            self._send_dump(event.seq)
            return
        self.sent_seq = event.seq
        if self._base is not None and isinstance(event, NodePublished):
            base = self._base(event)
            if base is not None:
                event = dataclasses.replace(
                    event, tokens=event.tokens[base[1] * 4 :], base=base
                )
        self._send(("event", self.stream, event))

    def resync_now(self) -> None:
        """On the engine thread, between steps: send the dump the maintainer
        asked for without waiting for a store event (an idle engine has none,
        and a router that cannot see its states would keep it idle)."""
        if self._resync.is_set() and self._dump is not None:
            self._send_dump(self.sent_seq)

    def _send_dump(self, base_seq: int) -> None:
        self._resync.clear()
        self.num_resyncs += 1
        self._start_stream(base_seq=base_seq, dump_follows=True)
        states, sessions = self._dump()
        self._send(("dump", self.stream, states, sessions))
        self.sent_seq = base_seq
        logger.info(
            "Snapshot stream resynced: %d states, %d sessions (stream %x)",
            len(states),
            len(sessions),
            self.stream,
        )

    def _request_resync(self) -> None:
        self._resync.set()
        if self.wake is not None:
            try:
                self.wake()
            except Exception:  # the next store event resyncs instead
                pass

    def _send(self, message: tuple) -> None:
        if self._transport is not None:
            self._transport.send(message)
        else:
            self._sock.send(pickle.dumps(message, protocol=5))

    def _beat_message(self) -> tuple:
        load = None
        if self._load is not None:
            try:
                load = self._load()
            except Exception:  # racy read of scheduler queues; next beat
                load = None
        return ("beat", self.stream, self.instance, self.sent_seq, load)

    def beat_once(self) -> None:
        """One heartbeat through the test transport."""
        if self._transport.ask(self._beat_message()) == "resync":
            self._request_resync()

    def _heartbeat(self) -> None:
        # Own socket: ZMQ sockets are not thread safe.
        sock = self._ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.LINGER, 0)
        # No queueing while the maintainer is down: a backlog of old beats
        # delivered at once to a restarted maintainer only adds noise.
        sock.setsockopt(zmq.IMMEDIATE, 1)
        sock.connect(self.query_address)
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        while not self._stop.wait(HEARTBEAT_S):
            message = self._beat_message()
            # The tag names the stream the beat was about: any reply about
            # the current stream counts, whichever beat it answers (replies
            # can arrive late, after a newer beat was sent).
            tag = message[1].to_bytes(8, "little") + secrets.token_bytes(4)
            try:
                sock.send_multipart([pickle.dumps((tag, message))], zmq.NOBLOCK)
            except zmq.Again:
                continue  # Maintainer not connected: beat again later.
            if not dict(poller.poll(int(1000 * HEARTBEAT_S))):
                continue
            while True:
                try:
                    rtag, raw = sock.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
                about = int.from_bytes(rtag[:8], "little")
                if about == self.stream and pickle.loads(raw) == "resync":
                    self._request_resync()
        sock.close()

    def close(self) -> None:
        self._stop.set()
        if self._transport is None:
            self._sock.close()


def _next_port(address: str) -> str:
    host, port = address.rsplit(":", 1)
    return f"{host}:{int(port) + 1}"


def resolver_dump(resolver: SessionResolver) -> Callable[[], tuple[list, list]]:
    """Every state the engine's resolver can offer (not ghosts: they hold no
    KV), with its tokens; and each client session's latest state."""

    def dump() -> tuple[list, list]:
        states = [
            (
                node_id,
                node.end,
                resolver._node_path(node),
                node.commit_points,
                node.namespace,
            )
            for node_id, node in resolver.nodes.items()
            if node_id not in resolver.ghosts and node.end > 0
        ]
        sessions = [
            (session.namespace, session.client_id, session.cursor)
            for session in resolver.sessions.values()
            if session.client_id is not None and session.cursor is not None
        ]
        return states, sessions

    return dump


def resolver_base(resolver: SessionResolver) -> Callable[[NodePublished], tuple | None]:
    """For a state the engine's resolver has just inserted: the live state it
    shares the longest prefix with, and that length -- so the publisher sends
    only the new tokens. Everything the resolver holds (but ghosts) the
    maintainer holds too, at the same event."""

    def base(event: NodePublished) -> tuple | None:
        node = resolver.nodes.get(event.node_id)
        if node is None or node.terminal is None:
            return None
        best = None
        vertex = node.terminal
        while vertex is not None and best is None:
            for other in reversed(vertex.owners):
                if other == event.node_id or other in resolver.ghosts:
                    continue
                shared = min(resolver.nodes[other].end, vertex.depth, event.end)
                if best is None or shared > best[1]:
                    best = (other, shared)
            vertex = vertex.parent
        # Not worth it for a short shared prefix.
        return best if best is not None and best[1] >= 256 else None

    return base


def scheduler_load(scheduler: Any) -> Callable[[], dict]:
    """Requests waiting and running, and the prompt tokens still to prefill
    (read from another thread: a racy but harmless snapshot)."""

    def load() -> dict:
        waiting = list(scheduler.waiting)
        running = list(scheduler.running)

        def expected_hit(request: Any) -> int:
            # A queued request has computed nothing yet, but will resume from
            # its binding's best state: only the rest is prefill work.
            binding = getattr(request, "session_binding", None)
            if binding is None or not binding.candidates:
                return 0
            return binding.candidates[0].length

        pending = sum(
            max(0, r.num_prompt_tokens - max(r.num_computed_tokens, expected_hit(r)))
            for r in waiting
        )
        pending += sum(
            max(0, r.num_prompt_tokens - r.num_computed_tokens) for r in running
        )
        return {
            "waiting": len(waiting),
            "running": len(running),
            "pending_prefill": pending,
            "time": time.time(),
        }

    return load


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
        # Logical snapshots: content (namespace, path, end) independent of
        # where it is held. Each state the stores report is a physical
        # replica of exactly one; a logical snapshot lives while it has one.
        self.logical_of: dict[NodeId, int] = {}
        self.replicas: dict[int, dict[NodeId, None]] = {}
        self._next_logical = 1

    def _assign(self, node_id: NodeId) -> None:
        """(Re)file a state under its logical snapshot: the one of any other
        state ending at the same position of the same path (same terminal
        vertex, same end), else a new one."""
        node = self.nodes[node_id]
        logical = next(
            (
                self.logical_of[peer]
                for peer in node.terminal.ends
                if peer != node_id
                and peer in self.logical_of
                and self.nodes[peer].end == node.end
            ),
            None,
        )
        old = self.logical_of.get(node_id)
        if old is not None and old == logical:
            return
        self._unassign(node_id)
        if logical is None:
            logical = self._next_logical
            self._next_logical += 1
        self.logical_of[node_id] = logical
        self.replicas.setdefault(logical, {})[node_id] = None

    def _unassign(self, node_id: NodeId) -> None:
        logical = self.logical_of.pop(node_id, None)
        if logical is None:
            return
        replicas = self.replicas[logical]
        replicas.pop(node_id, None)
        if not replicas:
            del self.replicas[logical]

    def replicas_of(self, node_id: NodeId) -> dict[str, list[NodeId]]:
        """Instance -> its states holding the same content as `node_id`."""
        out: dict[str, list[NodeId]] = {}
        for replica in self.replicas.get(self.logical_of.get(node_id, -1), ()):
            out.setdefault(self.owner[replica].instance, []).append(replica)
        return out

    def logical_stats(self) -> dict[str, int]:
        across = within = 0
        for replicas in self.replicas.values():
            owners = [self.owner[r] for r in replicas]
            across += len(set(map(id, owners))) > 1
            within += len(owners) > len(set(map(id, owners)))
        return {
            "logical": len(self.replicas),
            "physical": len(self.logical_of),
            "logical_on_several_instances": across,
            "logical_twice_on_one_instance": within,
        }

    def insert(self, stream: "_Stream", event: NodePublished) -> None:
        if event.base is not None:
            base_id, length = event.base
            base_node = self.nodes.get(base_id)
            if base_node is None or self.owner.get(base_id) is not stream or base_node.end < length:
                # Out of step with this engine: the caller drops the stream
                # and the engine resyncs.
                raise ValueError(f"unknown base state {base_id} for a delta")
            event = dataclasses.replace(
                event, tokens=self.path_of(base_id)[: length * 4] + event.tokens, base=None
            )
        namespace = event.namespace if event.namespace is not None else DEFAULT_NAMESPACE
        self.nodes[event.node_id] = _Node(event.end, event.commit_points, namespace)
        self.owner[event.node_id] = stream
        stream.nodes.add(event.node_id)
        if event.commit_points is None:
            self.resume_anywhere = True
        self._add_path(event.node_id, event.tokens)
        self._assign(event.node_id)

    def path_of(self, node_id: NodeId) -> bytes:
        return self._node_path(self.nodes[node_id])

    def remove(self, node_id: NodeId) -> None:
        stream = self.owner.pop(node_id, None)
        if stream is not None:
            stream.nodes.discard(node_id)
        if self.on_remove is not None:
            self.on_remove(node_id)
        self._unassign(node_id)
        self._truncate(node_id, 0, None)

    def apply_event(self, stream: "_Stream", event: StoreEvent) -> None:
        if isinstance(event, NodePublished):
            self.insert(stream, event)
        elif isinstance(event, NodeExtended):
            if event.node_id in self.nodes:
                self._extend(event)
                self._assign(event.node_id)
        elif isinstance(event, NodeTruncated):
            if event.end == 0:
                self.remove(event.node_id)
            else:
                self._truncate(event.node_id, event.end, event.commit_points)
                if event.node_id in self.nodes:
                    self._assign(event.node_id)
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


    def binding_for(
        self, tokens: bytes, limit: int, namespace: Hashable, stream: "_Stream"
    ) -> dict:
        """What one store needs to continue this request without a resolver
        of its own (VLLM_SESSION_EXTERNAL): its candidates, longest first, as
        its resolver would rank them; how far the request agrees with its
        states; the states the match stops at or inside of; and its states on
        the request's path by end position (to save a state once)."""
        path, matched = self._match(namespace, tokens, limit)
        offered: dict[NodeId, int] = {}
        states: list[list[int]] = []
        match_length = 0

        def offer(node_id: NodeId, length: int) -> None:
            if node_id not in offered:
                offered[node_id] = length

        for vertex in reversed(path):
            reach = min(vertex.depth, matched)
            if self.resume_anywhere:
                for node_id in reversed(vertex.owners):
                    node = self.nodes[node_id]
                    if (
                        self.owner.get(node_id) is stream
                        and node.commit_points is None
                        and node.end >= reach
                    ):
                        offer(node_id, reach)
            for node_id in reversed(vertex.ends):
                if self.owner.get(node_id) is not stream:
                    continue
                node = self.nodes[node_id]
                length = self._resume_length(node, reach)
                if length:
                    offer(node_id, length)
                if node.end <= matched:
                    states.append([node_id.origin, node_id.local, node.end])
            if not match_length and any(
                self.owner.get(n) is stream for n in vertex.owners
            ):
                match_length = reach
        ranked = sorted(offered.items(), key=lambda kv: (-kv[1], -kv[0].local))
        overshoot = (
            [
                [n.origin, n.local, self.nodes[n].end - matched]
                for n in path[-1].ends
                if self.owner.get(n) is stream and self.nodes[n].end >= matched
            ]
            if path
            else []
        )
        return {
            "c": [[n.origin, n.local, length] for n, length in ranked[:MAX_CANDIDATES]],
            "m": match_length,
            "o": overshoot,
            "s": states,
        }


@dataclass(eq=False)
class _Stream:
    instance: str
    alignment: int = 1
    lookahead: int = 0
    seq: int = 0
    # Last seq the engine reports having sent (heartbeat): seq lag.
    sent_seq: int = 0
    synced: bool = True
    awaiting_dump: bool = False
    last_seen: float = field(default_factory=time.monotonic)
    nodes: set = field(default_factory=set)


@dataclass
class _Load:
    # Router accounting: uncached prompt tokens of routed requests whose
    # first output has not come back yet, and requests in flight.
    pending_prefill: int = 0
    inflight: int = 0
    routed: int = 0
    # The engine's own report (heartbeat) and when it arrived (monotonic).
    engine: dict | None = None
    engine_at: float = 0.0
    # Routed, first output not yet seen: request id -> (routed at, uncached).
    unprefilled: dict = field(default_factory=dict)

    def estimate(self, now: float) -> tuple[float, float]:
        """(prefill tokens queued, requests in flight). The engine's report
        plus what was routed after it; router accounting alone when the
        report is stale (engine silent) -- so a lost router or a request the
        router never saw cannot skew it for long."""
        if self.engine is None or now - self.engine_at > 3 * HEARTBEAT_S:
            return self.pending_prefill, self.inflight
        newer = [u for t, u in self.unprefilled.values() if t > self.engine_at]
        return (
            self.engine["pending_prefill"] + sum(newer),
            self.engine["waiting"] + self.engine["running"] + len(newer),
        )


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
        self.inflight_started: dict[str, float] = {}
        self.num_events = 0
        self.num_gaps = 0
        self.num_lookups = 0
        self.lookup_seconds = 0.0
        self.sessions: dict[tuple, NodeId] = {}
        self.cursor_of: dict[NodeId, set] = {}
        self.last_hint: str | None = None
        self.num_event_bytes = 0
        self.num_refused = 0
        self.num_dumps = 0
        self.num_resync_requests = 0
        self.num_session_verified = 0
        self.num_session_mismatch = 0
        self.num_session_unknown = 0
        self.route_hit_tokens = 0
        self.route_tokens = 0
        # Streams replaced by a newer stream of the same instance. One that
        # keeps talking means two engines share an instance name.
        self.superseded: dict[int, list] = {}
        self.num_instance_conflicts = 0
        self.num_bad_messages = 0
        self.num_bad_queries = 0
        self.num_unknown_candidates = 0

    # -------------------------------------------------------------- events
    def on_message(self, message: tuple) -> None:
        kind, stream_id = message[0], message[1]
        stream = self.streams.get(stream_id)
        if kind == "hello":
            instance = message[2]
            alignment, lookahead = message[3:5] if len(message) > 3 else (1, 0)
            base_seq = message[5] if len(message) > 5 else 0
            version = message[6] if len(message) > 6 else 1
            if version != PROTOCOL_VERSION:
                self.num_refused += 1
                logger.error(
                    "Snapshot stream %x of %s speaks protocol %s, not %s: refused",
                    stream_id, instance, version, PROTOCOL_VERSION,
                )
                return
            # A new stream replaces every older stream of the same store.
            for old_id, old in list(self.streams.items()):
                if old.instance == instance or old_id == stream_id:
                    self._retire(old_id)
            dump_follows = bool(message[7]) if len(message) > 7 else False
            self.streams[stream_id] = _Stream(
                instance,
                alignment,
                lookahead,
                seq=base_seq,
                sent_seq=base_seq,
                synced=not dump_follows,
                awaiting_dump=dump_follows,
            )
            self.load.setdefault(instance, _Load())
            logger.info("Snapshot stream %x from %s", stream_id, instance)
            return
        if stream is None:
            # A stream this maintainer never saw start (it restarted): unusable
            # until the engine resends its states.
            self._note_superseded(stream_id)
            return
        stream.last_seen = time.monotonic()
        if kind == "dump":
            if stream.awaiting_dump:
                stream.awaiting_dump = False
                stream.synced = True
                self._apply_dump(stream, message[2], message[3])
            return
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
            return
        try:
            self.tree.apply_event(stream, event)
        except ValueError as e:
            # A delta against a state this view lacks: out of step.
            self.num_gaps += 1
            self.drop_stream(stream_id, str(e))

    def _retire(self, stream_id: int) -> None:
        stream = self.streams.pop(stream_id)
        self.tree.drop(stream)
        self.superseded[stream_id] = [stream.instance, 0]
        while len(self.superseded) > 4096:
            self.superseded.pop(next(iter(self.superseded)))

    def _note_superseded(self, stream_id: int) -> bool:
        """True when a replaced stream keeps talking: two live engines claim
        one instance name. (One late message right after a resync is not
        enough: a beat built before the new hello can still be in flight.)"""
        entry = self.superseded.get(stream_id)
        if entry is None:
            return False
        entry[1] += 1
        if entry[1] < 2:
            return False
        if entry[1] == 2:
            self.num_instance_conflicts += 1
            logger.error(
                "Two engines report as instance %s (stream %x was replaced "
                "but is still sending); give each engine its own "
                "VLLM_SNAPSHOT_INSTANCE", entry[0], stream_id,
            )
        return True

    def drop_stream(self, stream_id: int, reason: str) -> None:
        """Stop trusting a stream (its engine is asked to resync)."""
        stream = self.streams.get(stream_id)
        if stream is not None and stream.synced:
            stream.synced = False
            self.tree.drop(stream)
            logger.warning("Snapshot stream %x of %s dropped: %s", stream_id,
                           stream.instance, reason)

    def expire(self) -> None:
        now = time.monotonic()
        for stream_id, stream in list(self.streams.items()):
            if now - stream.last_seen > STREAM_TIMEOUT_S:
                logger.warning("Snapshot stream %x of %s timed out", stream_id,
                               stream.instance)
                self.tree.drop(stream)
                del self.streams[stream_id]
        for request_id, (instance, _, _) in list(self.inflight_requests.items()):
            routed_at = self.inflight_started.get(request_id, now)
            if now - routed_at > INFLIGHT_TIMEOUT_S:
                self.finished(request_id)

    def _apply_dump(self, stream: _Stream, states: list, sessions: list) -> None:
        """A store's full state, sent when it (re)starts a stream."""
        self.num_dumps += 1
        for node_id, end, tokens, commit_points, namespace in states:
            self.tree.insert(
                stream,
                NodePublished(0, node_id, end, tokens, commit_points, "", namespace),
            )
        for namespace, client_id, node_id in sessions:
            if node_id in self.tree.nodes:
                key = (namespace, client_id)
                self.sessions[key] = node_id
                self.cursor_of.setdefault(node_id, set()).add(key)

    def beat(self, stream_id: int, instance: str, sent_seq: int, load) -> str:
        """An engine's heartbeat (a query): 'resync' when this maintainer does
        not follow its stream (never saw it start, or lost its events)."""
        stream = self.streams.get(stream_id)
        record = self.load.setdefault(instance, _Load())
        if load is not None:
            record.engine = load
            record.engine_at = time.monotonic()
        if stream is None and sent_seq == 0:
            # Beats and events use separate sockets, so a new engine's first
            # beat can overtake its hello. With no event sent yet there is
            # nothing to resend: wait for the hello instead of a resync (a
            # lost hello is caught by the first beat after an event).
            return "wait"
        if stream is None and stream_id in self.superseded:
            # A stream already replaced by a newer one of this instance: a
            # late beat (harmless), or, if it keeps beating, a duplicate
            # engine -- ignored, never allowed to replace the newer stream
            # (the two would keep replacing each other), and reported.
            return "conflict" if self._note_superseded(stream_id) else "stale"
        if stream is None:
            # The instance now runs a stream this maintainer has not seen
            # start (a restart, or its hello was lost): whatever it holds for
            # the instance under older streams is gone with that engine.
            for old_id, old in list(self.streams.items()):
                if old.instance == instance:
                    self._retire(old_id)
        if stream is None or not stream.synced:
            self.num_resync_requests += 1
            return "resync"
        stream.last_seen = time.monotonic()
        stream.sent_seq = sent_seq
        return "ok"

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
        if not isinstance(tokens, bytes) or len(tokens) % 4:
            raise ValueError("tokens must be packed int32 bytes")
        limit = max(0, min(int(limit), len(tokens) // 4))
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
        policy: str = "aware",
    ) -> tuple[str, int, dict[str, tuple[int, int]]]:
        """Pick an instance.
        aware: lowest uncached tokens + queued prefill + decode_weight x
          in-flight (workload- and cache-aware);
        cache: longest hit; load breaks ties (cache-aware only).
        Equal costs go to the instance the session's hint names."""
        hits = self.lookup(tokens, limit, namespace, session_id)
        hint = self.last_hint
        num_tokens = len(tokens) // 4
        known = {stream.instance for stream in self.streams.values()}
        if known and not known.intersection(instances):
            # The router names instances differently from the engines
            # (VLLM_SNAPSHOT_INSTANCE): every hit would be invisible.
            self.num_unknown_candidates += 1
            if self.num_unknown_candidates in (1, 100, 10000):
                logger.warning(
                    "Route candidates %s match no engine instance %s; set "
                    "VLLM_SNAPSHOT_INSTANCE to the URL the router uses",
                    instances[:4], sorted(known)[:4],
                )

        now = time.monotonic()

        def cost(instance: str) -> tuple:
            load = self.load.setdefault(instance, _Load())
            uncached = num_tokens - hits.get(instance, (0, 0))[0]
            queued, inflight = load.estimate(now)
            busy = queued + self.decode_weight * inflight
            if policy == "cache":
                return (uncached, instance != hint, busy, load.routed)
            return (uncached + busy, instance != hint, load.routed)

        chosen = min(instances, key=cost)
        hit = hits.get(chosen, (0, 0))[0]
        load = self.load[chosen]
        load.pending_prefill += num_tokens - hit
        load.inflight += 1
        load.routed += 1
        load.unprefilled[request_id] = (now, num_tokens - hit)
        self.inflight_requests[request_id] = (chosen, num_tokens - hit, True)
        self.inflight_started[request_id] = now
        self.route_tokens += num_tokens
        self.route_hit_tokens += hit
        return chosen, hit, hits, self.binding_for(chosen, tokens, limit, namespace)

    def binding_for(
        self, instance: str, tokens: bytes, limit: int, namespace: Hashable
    ) -> dict | None:
        """The binding payload for `instance`'s engine (see GlobalTree), or
        None when its stream is unknown or out of sync."""
        for stream_id, stream in self.streams.items():
            if stream.instance == instance and stream.synced:
                payload = self.tree.binding_for(tokens, limit, namespace, stream)
                payload["stream"] = stream_id
                return payload
        return None

    def first_output(self, request_id: str) -> None:
        entry = self.inflight_requests.get(request_id)
        if entry is None or not entry[2]:
            return
        instance, uncached, _ = entry
        self.load[instance].pending_prefill -= uncached
        self.load[instance].unprefilled.pop(request_id, None)
        self.inflight_requests[request_id] = (instance, uncached, False)

    def finished(self, request_id: str) -> None:
        self.first_output(request_id)
        entry = self.inflight_requests.pop(request_id, None)
        self.inflight_started.pop(request_id, None)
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
            **self.tree.logical_stats(),
            "sessions": len(self.sessions),
            "dumps": self.num_dumps,
            "resync_requests": self.num_resync_requests,
            "refused_streams": self.num_refused,
            "session_verified": self.num_session_verified,
            "session_mismatch": self.num_session_mismatch,
            "session_unknown": self.num_session_unknown,
            "load": {
                k: {
                    "pending_prefill": v.pending_prefill,
                    "inflight": v.inflight,
                    "routed": v.routed,
                    "engine": v.engine,
                }
                for k, v in self.load.items()
            },
            "events": self.num_events,
            "event_bytes": self.num_event_bytes,
            "gaps": self.num_gaps,
            "instance_conflicts": self.num_instance_conflicts,
            "bad_messages": self.num_bad_messages,
            "bad_queries": self.num_bad_queries,
            "unknown_candidates": self.num_unknown_candidates,
            "inflight_requests": len(self.inflight_requests),
            "lookups": self.num_lookups,
            "lookup_ms_mean": 1e3 * self.lookup_seconds / max(1, self.num_lookups),
            "route_hit_ratio": self.route_hit_tokens / max(1, self.route_tokens),
        }


# ---------------------------------------------------------------- server
def pack(tokens: list[int]) -> bytes:
    return array("i", tokens).tobytes()


def answer(maintainer: SnapshotMaintainer, query: tuple):
    op = query[0]
    if op == "route":
        return maintainer.route(*query[1:])
    if op == "lookup":
        return maintainer.lookup(*query[1:])
    if op == "bind":
        # ("bind", instance, tokens, limit, namespace): one instance's
        # candidates, no routing (the frontend of a single server).
        _, instance, tokens, limit, namespace = query
        if not isinstance(tokens, bytes) or len(tokens) % 4:
            raise ValueError("tokens must be packed int32 bytes")
        return maintainer.binding_for(
            instance, tokens, max(0, min(int(limit), len(tokens) // 4)), tuple(namespace)
        )
    if op == "first":
        maintainer.first_output(query[1])
        return None
    if op == "done":
        maintainer.finished(query[1])
        return None
    if op == "beat":
        return maintainer.beat(*query[1:])
    if op == "stats":
        return maintainer.stats()
    raise ValueError(f"unknown op {op!r}")


def _apply_safely(maintainer: SnapshotMaintainer, raw: bytes) -> None:
    """Apply one engine message; one that cannot be applied costs its stream
    a resync, never the maintainer."""
    try:
        message = pickle.loads(raw)
    except Exception:
        maintainer.num_bad_messages += 1
        return
    try:
        maintainer.on_message(message)
    except Exception as e:
        maintainer.num_bad_messages += 1
        stream_id = message[1] if isinstance(message, tuple) and len(message) > 1 else None
        logger.warning("Bad snapshot message %r: %s",
                       message[0] if isinstance(message, tuple) else type(message), e)
        if stream_id is not None:
            maintainer.drop_stream(stream_id, f"bad message: {e!r}")


def serve(event_address: str, query_address: str, decode_weight: float) -> None:
    """Single-threaded loop: apply events, answer queries.

    Queries (DEALER -> ROUTER, one frame: pickled (tag, query); replies are
    [tag, pickled answer], none when tag is None):
      ("lookup", tokens, limit)                    -> {instance: (hit, matched)}
      ("route", request_id, tokens, limit, [urls]) -> (instance, hit, lookup, binding)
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
        # Events first, so answers reflect what has arrived -- but in bounded
        # batches: under a burst, queries and heartbeats must not wait behind
        # the whole backlog (a starved heartbeat would look like a dead
        # engine).
        if events in ready:
            batch_end = time.monotonic() + EVENT_BATCH_S
            while time.monotonic() < batch_end:
                try:
                    raw = events.recv(zmq.NOBLOCK)
                except zmq.Again:
                    break
                maintainer.num_event_bytes += len(raw)
                _apply_safely(maintainer, raw)
        if queries in ready:
            while True:
                try:
                    ident, raw = queries.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
                # (tag, query): the reply carries the tag back; no tag, no reply.
                try:
                    tag, query = pickle.loads(raw)
                except Exception:
                    maintainer.num_bad_queries += 1
                    continue
                try:
                    reply = answer(maintainer, query)
                except Exception as e:
                    # A bad query must not take the index down: answer with
                    # an error (the router falls back to its own choice).
                    maintainer.num_bad_queries += 1
                    logger.warning("Bad snapshot query %r: %s",
                                   query[0] if query else query, e)
                    reply = ("error", repr(e))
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
