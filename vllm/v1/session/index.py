# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The engine's record of its own snapshots, with no matching.

The engine holds no resolver: which snapshot a request continues from is
decided outside, by the snapshot maintainer (one process for any number of
engines), and arrives with the request as a short list of candidates
(snapshot id, length), longest first. The engine only checks them:

- the snapshot still exists here (the store);
- it belongs to the request's namespace (cache salt, LoRA);
- its tokens equal the request's first `length` tokens (a comparison,
  O(length), not a search).

A candidate that fails any check is dropped; with none left the request
computes from scratch. A wrong, stale or forged candidate list can only cost
hits, never reuse KV of other content.

The index also gives the publisher each new state's base (to send only new
tokens) and a full dump (resync after the maintainer restarts), and the
states each client session id published (to release a session that ended)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from vllm.v1.session.protocol import (
    Candidate,
    NodeExtended,
    NodeId,
    NodePublished,
    NodeTruncated,
    RequestFinished,
    SessionBinding,
    StoreEvent,
    StoreReset,
)
from vllm.v1.session.tokens import (
    MAX_CANDIDATES,
    cut_to_item_start,
    pack_request_tokens,
)

if TYPE_CHECKING:
    from vllm.v1.request import Request

_ITEMSIZE = 4
# The request's extra argument carrying the maintainer's answer.
BINDING_ARG = "snapshot_binding"


def namespace_of(request: Request) -> tuple:
    lora = request.lora_request.lora_name if request.lora_request else None
    return (request.cache_salt, lora)


class _Entry:
    """A snapshot's tokens as shared segments: a state that continues another
    holds the other's segments (references, not copies) plus its own new
    tokens, so the index costs about the new tokens of each state."""

    __slots__ = ("namespace", "segments", "length", "commit_points", "parent")

    def __init__(self, namespace: tuple, segments: tuple, length: int, commit_points):
        # The state it continues and how many positions they share.
        self.parent: tuple[NodeId, int] | None = None
        self.namespace = namespace
        self.segments = segments
        self.length = length
        self.commit_points = commit_points

    def tokens(self) -> bytes:
        return b"".join(self.segments)

    def prefix_equals(self, packed: bytes, length: int) -> bool:
        """Whether its first `length` positions are `packed` (bytes of at
        least `length` positions)."""
        if length > self.length:
            return False
        want = length * _ITEMSIZE
        at = 0
        view = memoryview(packed)
        for segment in self.segments:
            if at >= want:
                break
            n = min(len(segment), want - at)
            if view[at : at + n] != segment[:n]:
                return False
            at += n
        return at >= want


def _cut(segments: tuple, nbytes: int) -> tuple:
    out = []
    at = 0
    for segment in segments:
        if at >= nbytes:
            break
        take = min(len(segment), nbytes - at)
        out.append(segment if take == len(segment) else segment[:take])
        at += take
    return tuple(out)


class SnapshotIndex:
    def __init__(self) -> None:
        self.entries: dict[NodeId, _Entry] = {}
        # Request id -> the snapshot it continued from and where: the base of
        # the states it publishes.
        self.request_base: dict[str, tuple[NodeId, int]] = {}
        # Request id -> states on its path the maintainer reported (position
        # -> ids), for saving a state once.
        self.request_states: dict[str, dict[int, list[NodeId]]] = {}
        # Request id -> its latest published state: the base of its next one.
        self.request_last: dict[str, NodeId] = {}
        # State -> the states that continue it (their parent).
        self.children: dict[NodeId, set[NodeId]] = {}
        # (namespace, client session id) -> the states its requests published,
        # and back: what a caller that knows a session ended may release.
        self.client_nodes: dict[tuple, set[NodeId]] = {}
        self.node_client: dict[NodeId, tuple] = {}
        self.stream: int | None = None
        self.num_bindings = 0
        self.num_candidates = 0
        self.num_rejected = 0
        self.num_foreign_stream = 0
        self.num_malformed = 0

    # ------------------------------------------------------------ store events
    def apply(self, event: StoreEvent) -> None:
        if isinstance(event, NodePublished):
            namespace = (
                tuple(event.namespace) if event.namespace is not None else (None, None)
            )
            segments: tuple = (bytes(event.tokens),)
            parent = self._parent(event)
            if parent is not None:
                parent_id, length = parent
                segments = _cut(
                    self.entries[parent_id].segments, length * _ITEMSIZE
                ) + (bytes(event.tokens[length * _ITEMSIZE :]),)
            entry = self.entries[event.node_id] = _Entry(
                namespace, segments, event.end, event.commit_points
            )
            entry.parent = parent
            if parent is not None:
                self.children.setdefault(parent[0], set()).add(event.node_id)
            if event.request_id:
                self.request_last[event.request_id] = event.node_id
            if event.session_id is not None:
                key = (namespace, event.session_id)
                self.client_nodes.setdefault(key, set()).add(event.node_id)
                self.node_client[event.node_id] = key
        elif isinstance(event, NodeExtended):
            entry = self.entries.get(event.node_id)
            if entry is not None:
                entry.segments = _cut(entry.segments, event.start * _ITEMSIZE) + (
                    bytes(event.tokens),
                )
                entry.length = event.end
                if event.commit_points is not None:
                    entry.commit_points = event.commit_points
        elif isinstance(event, NodeTruncated):
            if event.end == 0:
                self._forget_client(event.node_id)
                gone = self.entries.pop(event.node_id, None)
                self.children.pop(event.node_id, None)
                if gone is not None and gone.parent is not None:
                    siblings = self.children.get(gone.parent[0])
                    if siblings is not None:
                        siblings.discard(event.node_id)
            elif (entry := self.entries.get(event.node_id)) is not None:
                entry.segments = _cut(entry.segments, event.end * _ITEMSIZE)
                entry.length = event.end
                entry.commit_points = event.commit_points
        elif isinstance(event, RequestFinished):
            self.request_base.pop(event.request_id, None)
            self.request_states.pop(event.request_id, None)
            self.request_last.pop(event.request_id, None)
        elif isinstance(event, StoreReset):
            self.entries.clear()
            self.request_base.clear()
            self.request_states.clear()
            self.request_last.clear()
            self.children.clear()
            self.client_nodes.clear()
            self.node_client.clear()

    def _forget_client(self, node_id: NodeId) -> None:
        key = self.node_client.pop(node_id, None)
        if key is not None:
            published = self.client_nodes[key]
            published.discard(node_id)
            if not published:
                del self.client_nodes[key]

    def release(self, client_ids: list[str], namespace: tuple) -> list[NodeId]:
        """The states the named client sessions published, within the
        caller's namespace (cache salt, LoRA), for the store to free."""
        released: set[NodeId] = set()
        for client_id in client_ids:
            released |= self.client_nodes.pop((namespace, client_id), set())
        for node_id in released:
            self.node_client.pop(node_id, None)
        return list(released)

    def _parent(self, event: NodePublished) -> tuple[NodeId, int] | None:
        """The state a new one continues -- the request's previous state, or
        the one it resumed from -- if its tokens are a prefix of the new
        state's (checked: the index never trusts a guess)."""
        for found in (
            (self.request_last.get(event.request_id), None),
            self.request_base.get(event.request_id),
        ):
            if found is None or found[0] is None:
                continue
            entry = self.entries.get(found[0])
            if entry is None:
                continue
            length = min(entry.length, event.end)
            if found[1] is not None:
                length = min(length, found[1])
            if length > 0 and entry.prefix_equals(event.tokens, length):
                return found[0], length
        return None

    # ----------------------------------------------------------------- checks
    def verify(self, node_id: NodeId, request: Request, length: int) -> bool:
        """Whether snapshot `node_id` holds exactly the request's first
        `length` positions, in the request's namespace."""
        entry = self.entries.get(node_id)
        if entry is None or length <= 0:
            return False
        if entry.namespace != namespace_of(request):
            return False
        if entry.length < length or request.num_tokens < length:
            return False
        return entry.prefix_equals(pack_request_tokens(request, 0, length), length)

    def binding(
        self, request: Request, epoch: int, seq: int, payload: Any = None
    ) -> SessionBinding:
        """The request's binding from the maintainer's answer (`payload`, else
        the request's extra argument), every candidate checked; an empty one
        (compute from scratch, still save states) when there is no answer or
        it is for another engine."""
        payload = self._payload(request, payload)
        # Resume points never fall inside a multimodal item or right after a
        # prompt-embedding row (see cut_to_item_start).
        cut = (
            (lambda n: cut_to_item_start(request, n))
            if request.mm_features or request.prompt_embeds is not None
            else (lambda n: n)
        )
        candidates: list[Candidate] = []
        match_length = 0
        overshoot: tuple = ()
        parsed = self._parse(payload) if payload is not None else None
        if parsed is not None:
            raw_candidates, raw_match, raw_overshoot, raw_states = parsed
            self.num_bindings += 1
            for node_id, length in raw_candidates:
                length = cut(min(length, request.num_prompt_tokens))
                if length <= 0:
                    continue
                self.num_candidates += 1
                if self.verify(node_id, request, length):
                    candidates.append(Candidate(node_id, length))
                else:
                    self.num_rejected += 1
            # How far the request's prefix agrees with states here, and the
            # states it stops at or inside of: both from the maintainer, and
            # only steer where new states are saved, never what is reused.
            match_length = cut(max(0, min(raw_match, request.num_prompt_tokens)))
            overshoot = tuple(
                (node_id, over)
                for node_id, over in raw_overshoot
                if node_id in self.entries
            )
            states: dict[int, list[NodeId]] = {}
            for node_id, end in raw_states:
                states.setdefault(end, []).append(node_id)
            if states:
                self.request_states[request.request_id] = states
        if candidates:
            self.request_base[request.request_id] = (
                candidates[0].node_id,
                candidates[0].length,
            )
        return SessionBinding(
            epoch, 0, tuple(candidates), seq, match_length, overshoot
        )

    def _parse(self, payload: dict) -> tuple | None:
        """The payload's fields as typed values, or None (counted as malformed:
        the request computes from scratch) if any is not well formed. Never
        raises: the payload comes from outside the engine."""
        try:
            candidates = [
                (NodeId(int(o), int(lo)), int(n))
                for o, lo, n in list(payload.get("c", ()))[:MAX_CANDIDATES]
            ]
            match = int(payload.get("m", 0))
            overshoot = [
                (NodeId(int(o), int(lo)), int(over))
                for o, lo, over in payload.get("o", ())
            ]
            states = [
                (NodeId(int(o), int(lo)), int(end))
                for o, lo, end in payload.get("s", ())
            ]
        except (TypeError, ValueError, AttributeError, OverflowError):
            self.num_malformed += 1
            return None
        return candidates, match, overshoot, states

    def _payload(self, request: Request, raw: Any = None) -> dict | None:
        if raw is None:
            params = request.sampling_params
            extra = params.extra_args if params is not None else None
            raw = extra.get(BINDING_ARG) if extra else None
        if raw is None:
            return None
        try:
            payload = json.loads(raw) if isinstance(raw, str) else dict(raw)
            stream = int(payload.get("stream", -1))
        except (TypeError, ValueError, AttributeError):
            self.num_malformed += 1
            return None
        if self.stream is None or stream != self.stream:
            # Meant for another engine, or for this one before a restart.
            self.num_foreign_stream += 1
            return None
        return payload

    def state_at(
        self, request: Request, end: int, exclude: NodeId | None = None
    ) -> NodeId | None:
        """A live state of exactly the request's first `end` positions, among
        those the maintainer reported on its path and those that continue the
        request's own states: saved once, not twice."""
        near: list[NodeId] = list(
            self.request_states.get(request.request_id, {}).get(end, ())
        )
        # Descendants of the request's own states that end at or before
        # `end` (a state reused instead of saved publishes nothing, so the
        # one wanted may be a grandchild).
        frontier = [
            n
            for n in (
                self.request_last.get(request.request_id),
                self.request_base.get(request.request_id, (None,))[0],
            )
            if n is not None
        ]
        visited = 0
        while frontier and visited < 64:
            node_id = frontier.pop()
            for child in self.children.get(node_id, ()):
                visited += 1
                length = self.entries[child].length
                if length == end:
                    near.append(child)
                elif length < end:
                    frontier.append(child)
        for node_id in near:
            if node_id != exclude and self.verify(node_id, request, end):
                entry = self.entries[node_id]
                if entry.commit_points is None or end in entry.commit_points:
                    return node_id
        return None

    # --------------------------------------------------------------- publisher
    def base(self, event: NodePublished) -> tuple | None:
        """The state this new one continues and how many positions they share
        (the publisher sends only the rest). Applied before the publisher sees
        the event; the parent is live here, so the maintainer holds it too."""
        entry = self.entries.get(event.node_id)
        if entry is None or entry.parent is None:
            return None
        parent_id, length = entry.parent
        if length < 256 or parent_id not in self.entries:
            return None
        return (parent_id, length)

    def dump(self) -> tuple[list, list]:
        states = [
            (
                node_id,
                entry.length,
                entry.tokens(),
                entry.commit_points,
                entry.namespace,
            )
            for node_id, entry in self.entries.items()
            if entry.length
        ]
        return states, []

    def stats(self) -> dict[str, Any]:
        return {
            "snapshots": len(self.entries),
            "bindings": self.num_bindings,
            "candidates": self.num_candidates,
            "rejected": self.num_rejected,
            "foreign_stream": self.num_foreign_stream,
            "malformed": self.num_malformed,
            "client_sessions": len(self.client_nodes),
        }
