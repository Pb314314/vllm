# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Messages between the session resolver (content) and the KV state store
(physical memory).

The resolver only hands out references to content it has compared token by
token; the store only checks that a referenced state still exists. Every
message is plain data so the resolver can later run in another process.
"""

from dataclasses import dataclass
from typing import NamedTuple


class NodeId(NamedTuple):
    """Identity of a saved state (a store node). `origin` is drawn at
    random whenever a store starts or resets, so an id is never reused across
    stores, restarts or resets, and a node id with a length always names the
    same tokens wherever it is seen (another engine, a KV connector, a
    router's index). `local` counts nodes within one origin."""

    origin: int
    local: int


@dataclass(frozen=True)
class Candidate:
    """The first `length` tokens of the request equal those of `node_id`."""

    node_id: NodeId
    length: int


@dataclass(frozen=True)
class SessionBinding:
    epoch: int
    session_id: int
    # Longest first. The store takes the first one it can still resume from.
    candidates: tuple[Candidate, ...]
    # Last store event the resolver had applied when it produced this binding.
    seq: int
    # Longest prefix this request shares with any state, resumable or not.
    match_length: int = 0
    # States the match stopped inside of or at the end of, with how many
    # tokens they go on.
    overshoot: tuple[tuple[NodeId, int], ...] = ()
    # Whether this request continues a session: from a live state (False), or
    # one that eviction removed before the session came back (True). None for
    # new sessions and re-resolves.
    lost_state: bool | None = None


# `NodePublished.request_id` of a state imported from another instance's
# snapshot (no request of this engine computed it).
IMPORTED = "snapshot-import"


@dataclass(frozen=True)
class NodePublished:
    """A new state: the KV of path positions `[0, end)`, held on its own."""

    seq: int
    node_id: NodeId
    end: int
    # Packed int32 tokens [0, end).
    tokens: bytes
    # Positions a request may resume at. None means any position in (0, end]
    # (attention-only models).
    commit_points: tuple[int, ...] | None
    request_id: str
    # Who may reuse it: (cache salt, LoRA name); a state is matched only by
    # requests of the same namespace.
    namespace: tuple | None = None
    # The client's session id of the publishing request, if any (a hint for
    # an external index, never trusted for content).
    session_id: str | None = None
    # Over the wire only: `tokens` holds positions [base[1], end) and
    # positions [0, base[1]) are those of state base[0] (already known to the
    # receiver). Lets a long session's new state cost only its new tokens.
    base: tuple | None = None


@dataclass(frozen=True)
class NodeExtended:
    """The publishing request computed more tokens: `[start, end)` now follow
    the node's previous end `start`. Earlier content is unchanged. A hybrid
    node becomes resumable when it is sealed with `commit_points`."""

    seq: int
    node_id: NodeId
    start: int
    end: int
    tokens: bytes
    commit_points: tuple[int, ...] | None = None


@dataclass(frozen=True)
class NodeTruncated:
    seq: int
    node_id: NodeId
    # New exclusive end; 0 means the state was removed.
    end: int
    commit_points: tuple[int, ...] | None
    # Removed by eviction (memory pressure), not because something replaced
    # or released it.
    evicted: bool = False


@dataclass(frozen=True)
class RequestFinished:
    seq: int
    request_id: str
    # The node ending at the request's final committed position, or None if
    # the request committed nothing (aborted, failed, or preempted for good).
    node_id: NodeId | None
    session_id: str | None = None


@dataclass(frozen=True)
class StoreReset:
    seq: int
    epoch: int


StoreEvent = NodePublished | NodeExtended | NodeTruncated | RequestFinished | StoreReset


def resume_length(
    end: int, commit_points: tuple[int, ...] | None, length: int, alignment: int
) -> int:
    """Longest position <= `length` a store resumes a state at: a commit
    point, or (no commit points) any position rounded down to `alignment`.
    The store and every index that predicts it use this one rule."""
    if commit_points is None:
        length = min(length, end)
        return length - length % alignment
    return max((c for c in commit_points if c <= length), default=0)
