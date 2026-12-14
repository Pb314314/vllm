# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Mooncake prefix index, as MooncakeStoreConnector uses it.

The only module that calls Mooncake's prefix index API
(`create_prefix_index`, `prefix_commit_batch`, `prefix_match`,
`clear_prefix_index`, `ReplicateConfig.prefix_index_pending`). It maps the
master's codes to `PrefixIndexStatus`; what the connector does about each one
is decided in `MooncakeStoreWorker`.
"""

import enum
import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from vllm.v1.core.prefix_snapshot import SnapshotLayout

PrefixResume = Literal["node", "tail"]


class PrefixIndexStatus(enum.Enum):
    OK = enum.auto()
    # The Mooncake client has no prefix index API (an older package, or a
    # client mode without a master connection: NOT_SUPPORTED, -1012).
    UNSUPPORTED = enum.auto()
    # PREFIX_INDEX_DISABLED (-1800): the master runs without
    # `--enable_prefix_index`, or predates it.
    DISABLED = enum.auto()
    # PREFIX_INDEX_NOT_FOUND (-1801), e.g. after a master restart.
    NOT_FOUND = enum.auto()
    # PREFIX_INDEX_CONFLICT (-1802): created with another compat token.
    CONFLICT = enum.auto()
    # PREFIX_INDEX_PARENT_NOT_FOUND (-1803): the commit's parent is gone.
    PARENT_NOT_FOUND = enum.auto()
    # OBJECT_NOT_FOUND (-704): a commit named a key that is missing or whose
    # put is unfinished.
    KEY_NOT_FOUND = enum.auto()
    # Anything else: transient (RPC) or unexpected.
    ERROR = enum.auto()


_STATUS_BY_CODE = {
    0: PrefixIndexStatus.OK,
    -1012: PrefixIndexStatus.UNSUPPORTED,
    -1800: PrefixIndexStatus.DISABLED,
    -1801: PrefixIndexStatus.NOT_FOUND,
    -1802: PrefixIndexStatus.CONFLICT,
    -1803: PrefixIndexStatus.PARENT_NOT_FOUND,
    -704: PrefixIndexStatus.KEY_NOT_FOUND,
}


@dataclass(frozen=True, slots=True)
class PrefixIndexReply:
    status: PrefixIndexStatus
    # The Mooncake code, for logs.
    code: int = 0
    # Match: the deepest resumable candidate (-1: none) and the master's
    # epoch, which changes when it restarts.
    deepest_index: int = -1
    epoch: int = 0
    # Clear: the number of nodes removed.
    removed: int = 0

    @classmethod
    def of(cls, code: int, **kwargs: int) -> "PrefixIndexReply":
        status = _STATUS_BY_CODE.get(code, PrefixIndexStatus.ERROR)
        return cls(status, code, **kwargs)

    @property
    def ok(self) -> bool:
        return self.status is PrefixIndexStatus.OK


@dataclass(frozen=True, slots=True)
class PrefixNode:
    """A node: resumable once every key in `keys` (and, for `tail`
    resume, `tail_keys`) is stored, given its parent is."""

    id: str
    parent: str  # "" for a root
    keys: list[str]
    tail_keys: list[str] = field(default_factory=list)
    # Ids of earlier positions the node's keys cover (`node` resume).
    aliases: list[str] = field(default_factory=list)


class PrefixIndex(ABC):
    """One named index of a tenant; Mooncake's semantics are in its docs.

    Commits are fail-closed: a node is rejected unless every key is a
    complete object. Duplicate ids are idempotent (a resumable node is
    touched). `match` returns the deepest resumable candidate.
    """

    def __init__(self, name: str, resume: PrefixResume, compat_token: bytes):
        self.name = name
        self.resume = resume
        self.compat_token = compat_token

    @abstractmethod
    def create(self) -> PrefixIndexReply:
        """Create the index; idempotent for the same resume and token."""

    @abstractmethod
    def commit_batch(self, nodes: Sequence[PrefixNode]) -> list[PrefixIndexReply]:
        """Commit `nodes` in order; one reply per node."""

    @abstractmethod
    def match(self, candidates: Sequence[str], lease: bool) -> PrefixIndexReply:
        """The deepest resumable one of `candidates` (equal-length ids,
        shallowest first). `lease` keeps it from eviction for a load."""

    @abstractmethod
    def clear(self) -> PrefixIndexReply:
        """Remove every node; the index stays."""


class MooncakePrefixIndex(PrefixIndex):
    """A `PrefixIndex` over a `MooncakeDistributedStore`."""

    def __init__(
        self, store: Any, name: str, resume: PrefixResume, compat_token: bytes
    ):
        super().__init__(name, resume, compat_token)
        self._store = store

    def create(self) -> PrefixIndexReply:
        if not hasattr(self._store, "create_prefix_index"):
            return PrefixIndexReply(PrefixIndexStatus.UNSUPPORTED)
        return PrefixIndexReply.of(
            self._store.create_prefix_index(self.name, self.resume, self.compat_token)
        )

    def commit_batch(self, nodes: Sequence[PrefixNode]) -> list[PrefixIndexReply]:
        codes = self._store.prefix_commit_batch(
            self.name, [asdict(node) for node in nodes]
        )
        return [PrefixIndexReply.of(code) for code in codes]

    def match(self, candidates: Sequence[str], lease: bool) -> PrefixIndexReply:
        result = self._store.prefix_match(self.name, list(candidates), lease)
        return PrefixIndexReply.of(
            result["code"],
            deepest_index=result["deepest_index"],
            epoch=result["epoch"],
        )

    def clear(self) -> PrefixIndexReply:
        result = self._store.clear_prefix_index(self.name)
        return PrefixIndexReply.of(result["code"], removed=result["removed"])


def snapshot_prefix_index(
    store: Any, layout: SnapshotLayout, key_prefixes: Sequence[str]
) -> MooncakePrefixIndex:
    """The index of an engine's snapshots, named by its snapshot namespace.

    The namespace covers the model, the KV layout and the hash parameters,
    but not the store keys a node names. The compat token adds those, so an
    engine with other store keys (e.g. other Store layout settings) gets
    `CONFLICT` instead of matching snapshots it cannot load.
    """
    identity = {"namespace": layout.namespace, "key_prefixes": list(key_prefixes)}
    token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    resume: PrefixResume = "node" if layout.resume == "kv_prefix" else "tail"
    return MooncakePrefixIndex(
        store, layout.namespace, resume, token.hexdigest().encode()
    )


def enable_pending_protection(replicate_config: Any) -> bool:
    """Mark puts made with `replicate_config` as pending a prefix index
    commit, so the master keeps them from eviction until a node references
    them or its pending TTL passes. False if the client lacks the option."""
    if not hasattr(replicate_config, "prefix_index_pending"):
        return False
    replicate_config.prefix_index_pending = True
    return True
