# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Messages between the session index (content) and the KV state store
(physical memory).

The index only hands out references to content it has compared token by
token; the store only checks that a referenced state still exists. Every
message is plain data so the index can later run in another process.
"""

from dataclasses import dataclass
from typing import NamedTuple


class SnapshotId(NamedTuple):
    """Identity of a saved state (a snapshot in the store). `instance_id` is
    a random id of the store instance, drawn again whenever a store starts or
    resets, so an id is never reused across stores, restarts or resets, and a
    snapshot id with a length always names the same tokens wherever it is seen
    (another engine, a KV connector, a router's index). `serial` counts
    snapshots within one instance."""

    instance_id: int
    serial: int


@dataclass(frozen=True)
class Candidate:
    """The first `length` tokens of the request equal those of `snapshot_id`."""

    snapshot_id: SnapshotId
    length: int


@dataclass(frozen=True)
class SessionLookup:
    epoch: int
    session_id: int
    # Longest first. The store takes the first one it can still resume from.
    candidates: tuple[Candidate, ...]
    # Last store event the index had applied when it produced this lookup.
    seq: int
    # Longest prefix this request shares with any state, resumable or not.
    match_length: int = 0
    # States the match stopped inside of or at the end of, with how many
    # tokens they go on.
    overshoot: tuple[tuple[SnapshotId, int], ...] = ()
    # Whether this request continues a session: from a live state (False), or
    # one that eviction removed before the session came back (True). None for
    # new sessions and repeat lookups.
    lost_state: bool | None = None


@dataclass(frozen=True)
class SnapshotPublished:
    """A new state: the KV of path positions `[0, end)`, held on its own."""

    seq: int
    snapshot_id: SnapshotId
    end: int
    # Packed int32 tokens [0, end).
    tokens: bytes
    # Positions a request may resume at. None means any position in (0, end]
    # (attention-only models).
    commit_points: tuple[int, ...] | None
    request_id: str


@dataclass(frozen=True)
class SnapshotExtended:
    """The publishing request computed more tokens: `[start, end)` now follow
    the snapshot's previous end `start`. Earlier content is unchanged. A hybrid
    snapshot becomes resumable when it is sealed with `commit_points`."""

    seq: int
    snapshot_id: SnapshotId
    start: int
    end: int
    tokens: bytes
    commit_points: tuple[int, ...] | None = None


@dataclass(frozen=True)
class SnapshotTruncated:
    seq: int
    snapshot_id: SnapshotId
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
    # The snapshot ending at the request's final committed position, or None if
    # the request committed nothing (aborted, failed, or preempted for good).
    snapshot_id: SnapshotId | None


@dataclass(frozen=True)
class StoreReset:
    seq: int
    epoch: int


StoreEvent = (
    SnapshotPublished
    | SnapshotExtended
    | SnapshotTruncated
    | RequestFinished
    | StoreReset
)
