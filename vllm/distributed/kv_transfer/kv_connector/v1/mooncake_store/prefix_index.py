# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Mooncake prefix index, as MooncakeStoreConnector uses it.

The only module that calls Mooncake's prefix index API
(`create_prefix_index`, `prefix_commit_batch`, `prefix_match`,
`ReplicateConfig.prefix_index_pending`). It maps the master's codes to
`PrefixIndexStatus`; what the connector does about each one is decided in
`MooncakeStoreWorker`.

Snapshot ids are the block hash ending at the snapshot (raw bytes, all of
one length): the index is named by the snapshot namespace, so
`{namespace}/{hash hex}` (`snapshot_id`) maps to `(index name, id)`.
"""

import enum
import functools
import hashlib
import importlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any, Literal

from vllm.v1.core.prefix_snapshot import SnapshotLayout

PrefixResume = Literal["node", "tail"]


class PrefixIndexStatus(enum.Enum):
    """Mooncake's codes, as listed in its Prefix Index API reference."""

    OK = enum.auto()
    # NOT_SUPPORTED (-1012): the master predates the prefix index; also a
    # client without the API.
    UNSUPPORTED = enum.auto()
    DISABLED = enum.auto()  # -1800
    NOT_FOUND = enum.auto()  # -1801
    CONFLICT = enum.auto()  # -1802
    PARENT_NOT_FOUND = enum.auto()  # -1803
    LIMIT = enum.auto()  # -1804
    EPOCH_MISMATCH = enum.auto()  # -1805
    KEY_NOT_FOUND = enum.auto()  # OBJECT_NOT_FOUND (-704)
    # Anything else (an RPC error), or the binding raised.
    ERROR = enum.auto()


_STATUS_BY_CODE = {
    0: PrefixIndexStatus.OK,
    -1012: PrefixIndexStatus.UNSUPPORTED,
    -1800: PrefixIndexStatus.DISABLED,
    -1801: PrefixIndexStatus.NOT_FOUND,
    -1802: PrefixIndexStatus.CONFLICT,
    -1803: PrefixIndexStatus.PARENT_NOT_FOUND,
    -1804: PrefixIndexStatus.LIMIT,
    -1805: PrefixIndexStatus.EPOCH_MISMATCH,
    -704: PrefixIndexStatus.KEY_NOT_FOUND,
}


@dataclass(frozen=True, slots=True)
class PrefixIndexReply:
    status: PrefixIndexStatus
    # The Mooncake code, for logs.
    code: int = 0
    # Match: the deepest resumable candidate (-1: none).
    deepest_index: int = -1
    # Create: the index's epoch, new with every creation.
    epoch: int = 0
    # What the binding raised, for logs.
    detail: str = ""

    @classmethod
    def of(cls, code: int, **kwargs: Any) -> "PrefixIndexReply":
        status = _STATUS_BY_CODE.get(code, PrefixIndexStatus.ERROR)
        return cls(status, code, **kwargs)

    @classmethod
    def raised(cls, e: Exception) -> "PrefixIndexReply":
        return cls(PrefixIndexStatus.ERROR, detail=f"{type(e).__name__}: {e}")

    @property
    def ok(self) -> bool:
        return self.status is PrefixIndexStatus.OK

    def describe(self) -> str:
        """`STATUS (code N)`, and what the binding raised."""
        text = f"{self.status.name} (code {self.code})"
        return f"{text}: {self.detail}" if self.detail else text


@dataclass(frozen=True, slots=True)
class PrefixNode:
    """A node: resumable once every key in `keys` (and, for `tail`
    resume, `tail_keys`) is stored, given its parent is."""

    id: bytes
    parent: bytes  # b"" for a root
    keys: list[str]
    tail_keys: list[str] = field(default_factory=list)
    # Ids of earlier positions the node's keys cover (`node` resume).
    aliases: list[bytes] = field(default_factory=list)

    @property
    def num_entries(self) -> int:
        return len(self.keys) + len(self.tail_keys) + len(self.aliases)

    @property
    def wire_size(self) -> int:
        """The bytes of ids and keys Mooncake counts against a call."""
        return (
            len(self.id)
            + len(self.parent)
            + sum(map(len, self.keys))
            + sum(map(len, self.tail_keys))
            + len(self.aliases) * len(self.id)
        )


@dataclass(frozen=True, slots=True)
class PrefixIndexLimits:
    """Mooncake's limits; `mooncake.store` exports them as
    `PREFIX_INDEX_<FIELD NAME>`. The defaults are the first release's."""

    max_node_entries: int = 2048
    max_candidates: int = 1 << 17
    max_match_bytes: int = 8 << 20
    tail_window: int = 4096
    max_commit_bytes: int = 16 << 20


@functools.cache
def prefix_index_limits() -> PrefixIndexLimits:
    try:
        store_module: Any = importlib.import_module("mooncake.store")
    except Exception:
        store_module = None
    defaults = PrefixIndexLimits()
    return PrefixIndexLimits(
        **{
            f.name: int(
                getattr(
                    store_module,
                    f"PREFIX_INDEX_{f.name.upper()}",
                    getattr(defaults, f.name),
                )
            )
            for f in fields(PrefixIndexLimits)
        }
    )


class MooncakePrefixIndex:
    """One named prefix index of the client's tenant, over a
    `MooncakeDistributedStore`; Mooncake's semantics are in its docs.

    Commits are fail-closed: a node is rejected unless every key is a
    complete object. Duplicate ids are idempotent (a resumable node is
    touched). `match` returns the deepest resumable candidate. `create`
    records the index's `epoch`; `match` and `commit_batch` fail with
    `EPOCH_MISMATCH` once the index was created again since. No call raises:
    what the binding raises is an `ERROR` reply.
    """

    def __init__(
        self,
        store: Any,
        name: str,
        resume: PrefixResume,
        compat_token: bytes,
        limits: PrefixIndexLimits | None = None,
    ):
        self._store = store
        self.name = name
        self.resume = resume
        self.compat_token = compat_token
        self.limits = limits or prefix_index_limits()
        self.epoch = 0

    def create(self) -> PrefixIndexReply:
        """Create the index, or find it with the same resume and token, and
        record its epoch."""
        if not hasattr(self._store, "create_prefix_index"):
            return PrefixIndexReply(PrefixIndexStatus.UNSUPPORTED)
        try:
            result = self._store.create_prefix_index(
                self.name, self.resume, self.compat_token
            )
        except Exception as e:
            return PrefixIndexReply.raised(e)
        reply = PrefixIndexReply.of(result["code"], epoch=result["epoch"])
        if reply.ok:
            self.epoch = reply.epoch
        return reply

    def commit_batch(self, nodes: Sequence[PrefixNode]) -> list[PrefixIndexReply]:
        """Commit `nodes` in order, one reply per node, in calls of at most
        half of Mooncake's bytes per call. A call that fails a node ends the
        batch (the nodes below it would miss their parent)."""
        budget = self.limits.max_commit_bytes // 2
        replies: list[PrefixIndexReply] = []
        start = size = 0
        for end, node in enumerate(nodes):
            node_size = node.wire_size
            if end > start and size + node_size > budget:
                if not self._commit_call(nodes[start:end], replies):
                    break
                start, size = end, 0
            size += node_size
        else:
            if start < len(nodes):
                self._commit_call(nodes[start:], replies)
        missing = PrefixIndexReply.of(-1803)
        return replies + [missing] * (len(nodes) - len(replies))

    def _commit_call(
        self, nodes: Sequence[PrefixNode], replies: list[PrefixIndexReply]
    ) -> bool:
        try:
            codes = self._store.prefix_commit_batch(
                self.name,
                [
                    # Exactly the fields Mooncake takes: it refuses others.
                    {
                        "id": n.id,
                        "parent": n.parent,
                        "keys": n.keys,
                        "tail_keys": n.tail_keys,
                        "aliases": n.aliases,
                    }
                    for n in nodes
                ],
                expected_epoch=self.epoch,
            )
        except Exception as e:
            replies += [PrefixIndexReply.raised(e)] * len(nodes)
            return False
        replies += map(PrefixIndexReply.of, codes)
        return not any(codes)

    def match(self, candidates: bytes, id_len: int, lease: bool) -> PrefixIndexReply:
        """The deepest resumable one of `candidates`, ids of `id_len` bytes
        back to back, shallowest first. `lease` keeps it from eviction for a
        load."""
        try:
            result = self._store.prefix_match(
                self.name,
                candidates,
                lease=lease,
                expected_epoch=self.epoch,
                id_len=id_len,
            )
        except Exception as e:
            return PrefixIndexReply.raised(e)
        return PrefixIndexReply.of(
            result["code"], deepest_index=result["deepest_index"]
        )


def snapshot_prefix_index(
    store: Any, layout: SnapshotLayout, key_prefixes: Sequence[str]
) -> MooncakePrefixIndex:
    """The index of an engine's snapshots, named by its snapshot namespace.

    The namespace covers the model, the KV layout and the hash parameters,
    but not the store keys a node names. The compat token adds those and the
    id scheme, so an engine with other store keys (e.g. other Store layout
    settings) gets `CONFLICT` instead of matching snapshots it cannot load.
    """
    identity = {
        "namespace": layout.namespace,
        "key_prefixes": list(key_prefixes),
        "ids": "block hash",
    }
    token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    resume: PrefixResume = "node" if layout.resume == "kv_prefix" else "tail"
    return MooncakePrefixIndex(
        store, layout.namespace, resume, token.hexdigest().encode()
    )


def set_pending_protection(replicate_config: Any, enabled: bool) -> None:
    """Mark puts made with `replicate_config` as pending a prefix index
    commit (or not), so the master keeps them from eviction until a node
    references them or its pending TTL passes. A client without the option
    is left as is."""
    if hasattr(replicate_config, "prefix_index_pending"):
        replicate_config.prefix_index_pending = enabled
