# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The session KV cache's two records: a saved state (`Snapshot`) and what
the store tracks for a running or queued request (`RequestSession`).

Everything the store knows about one snapshot or one request lives on its
record, so its lifecycle state reads off one object (see
`SessionKVCacheManager.snapshot_state`)."""

from __future__ import annotations

from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.session.protocol import NodeId, resume_length

__all__ = ["NO_SESSION", "NodeId", "RequestSession", "Snapshot"]


class Snapshot:
    """A saved state: the KV of positions `[0, end)` (and, in hybrid models,
    the recurrent state at its commit points), held whole."""

    __slots__ = (
        "node_id",
        "end",
        "blocks",
        "commit_points",
        "kind",
        "last_used",
        "demoted",
        "aligned",
        "prompt_tail",
        "alternate",
    )

    def __init__(
        self,
        node_id: NodeId,
        end: int,
        blocks: tuple[list[KVCacheBlock], ...],
        commit_points: tuple[int, ...] | None,
        last_used: float = 0.0,
    ) -> None:
        self.node_id = node_id
        self.end = end
        # Per KV cache group: the block table for positions `[0, end)`, the
        # saved state (Mamba, ring buffers), or nothing (per-request scratch).
        self.blocks = blocks
        # None: attention-only, resumable at any aligned position. Otherwise
        # the positions its saved recurrent state is valid at (empty while a
        # request still writes it).
        self.commit_points = commit_points
        # A turn's own state: "final" (where its request stopped) or
        # "prompt_end"; None for checkpoints where requests diverge, which
        # serve every request sharing the prefix.
        self.kind: str | None = None
        # When it was last used (the LRU order of the store's `nodes`).
        self.last_used = last_used
        # Superseded (its session continued past it) and moved to the LRU
        # head, not used since.
        self.demoted = False
        # A block-aligned checkpoint made for a new prefix, not resumed yet.
        self.aligned = False
        # A prompt-end state: how many prompt tokens it ends short of, and
        # the prompt's last tokens.
        self.prompt_tail: tuple[int, tuple[int, ...]] | None = None
        # The other state of its turn (final <-> prompt-end): the next turn
        # resumes from one, and the other goes.
        self.alternate: NodeId | None = None

    def resume_length(self, length: int, alignment: int) -> int:
        """Longest position <= `length` a request can resume this state at."""
        return resume_length(self.end, self.commit_points, length, alignment)

    def take_metadata(self, other: Snapshot) -> None:
        """Carry what the store knows about `other` (the same snapshot, e.g.
        before it was offloaded) over to this record."""
        self.kind = other.kind
        self.demoted = other.demoted
        self.prompt_tail = other.prompt_tail
        self.alternate = other.alternate

    def __repr__(self) -> str:
        return (
            f"Snapshot({self.node_id.origin:x}:{self.node_id.local}, end={self.end}, "
            f"kind={self.kind}, demoted={self.demoted})"
        )


class RequestSession:
    """What the store tracks for one request, from when it is queued until
    `free` (preemption or finish) drops the record."""

    __slots__ = (
        "waiting",
        "awaiting_reload",
        "attach_point",
        "resumed",
        "own",
        "prompt_end",
        "lineage",
        "stop",
    )

    def __init__(self) -> None:
        # Queued: the state it is bound to resume from (kept from eviction
        # while anything else can go).
        self.waiting: NodeId | None = None
        # Queued while its state comes back from host memory.
        self.awaiting_reload = False
        # The snapshot and position it attached to when scheduled.
        self.attach_point: tuple[Snapshot, int] | None = None
        # The snapshot and position it resumes at: the attach point, then the
        # states it seals on the way.
        self.resumed: tuple[Snapshot, int] | None = None
        # The snapshot it publishes and extends as it computes.
        self.own: Snapshot | None = None
        # Hybrid: its prompt-end state, which its session's next turn may
        # resume from.
        self.prompt_end: NodeId | None = None
        # Which kind of state it resumed from (`Snapshot.kind`).
        self.lineage: str | None = None
        # A divergence point its prefill stopped at before moving on.
        self.stop: int | None = None

    def __repr__(self) -> str:
        fields = (f"{k}={getattr(self, k)!r}" for k in self.__slots__)
        return f"RequestSession({', '.join(fields)})"


# Read-only stand-in for a request the store tracks nothing for.
NO_SESSION = RequestSession()
