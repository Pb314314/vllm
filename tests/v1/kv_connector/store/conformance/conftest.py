# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, field

import pytest

from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKey,
    LookupResult,
)
from vllm.distributed.kv_transfer.kv_connector.store.snapshots import (
    SnapshotsOffered,
    SnapshotTable,
)
from vllm.v1.core.kv_cache_utils import BlockHash

from .harness import Harness, ToyLayout, payload


@dataclass
class Clock:
    t: float = 0.0

    def __call__(self) -> float:
        return self.t


@dataclass
class TableStore:
    """`SnapshotTable` over an in-memory object store: MATCH + RETAIN.

    Objects are named `(object namespace, key, shard)` when put. Answers are
    authoritative over what the store observed; a loss behind its back is
    found at `prepare_load` (verify-on-load). Load protection lasts until
    `transfer_done`, or `protect_ttl_s` when set. Every call first expires
    pending records and protection past their TTL.
    """

    table: SnapshotTable
    backend: dict
    # Index namespace -> object namespace, shared by the table's key mapping.
    object_namespaces: dict[str, str]
    shards: int
    writer: str
    protect_ttl_s: float | None = None
    index_ns: str = ""
    # Request id -> (candidate ids, index of the match); cached per signature.
    _answers: dict[str, tuple[tuple[BlockHash, ...], int]] = field(default_factory=dict)
    # Request id -> object namespace of its planned load.
    _loads: dict[str, str] = field(default_factory=dict)
    # Losses found since `observed_losses`; shared by peers.
    _observed: list = field(default_factory=list)

    def peer(self, writer: str) -> "TableStore":
        """Another engine sharing this store."""
        return TableStore(
            self.table,
            self.backend,
            self.object_namespaces,
            self.shards,
            writer,
            _observed=self._observed,
        )

    def set_layout(self, index_ns: str, object_ns: str) -> None:
        self.object_namespaces[index_ns] = object_ns
        self.index_ns = index_ns
        self._answers.clear()
        self.table.switch(self.writer, index_ns)

    def _objects(self, key: KVKey, object_ns: str | None = None) -> list[tuple]:
        object_ns = object_ns or self.object_namespaces[self.index_ns]
        return [(object_ns, key, shard) for shard in range(self.shards)]

    def offer(self, event: SnapshotsOffered) -> None:
        self.table.expire()
        self.table.offer(self.writer, event)

    def put(self, key: KVKey, shard: int) -> None:
        self.table.expire()
        obj = self._objects(key)[shard]
        self.backend[obj] = payload(obj)
        self.table.on_held([obj])

    def lose(self, obj) -> None:
        self.table.expire()
        self.backend.pop(obj, None)
        self._lost([obj])

    def _lost(self, objects: list) -> None:
        self.table.on_object_lost(objects)
        self._observed += objects

    def observed_losses(self) -> list:
        lost = self._observed[:]
        self._observed.clear()
        return lost

    def match_snapshots(self, ids) -> int:
        self.table.expire()
        return self.table.match(self.writer, ids)

    def lookup(self, request_id: str, ids, keys) -> list[LookupResult]:
        self.table.expire()
        answer = self._answers.get(request_id)
        if answer is None or answer[0] != tuple(ids):
            m = self.table.match(self.writer, ids, lease=request_id)
            answer = self._answers[request_id] = (tuple(ids), m)
        ids, m = answer
        members = (self.table.members(self.writer, ids[m]) if m >= 0 else None) or ()
        hits = set(members)
        return [LookupResult.HIT if k in hits else LookupResult.MISS for k in keys]

    def prepare_load(self, request_id: str, keys) -> list[bool]:
        ids, m = self._answers[request_id]
        # Verify on load: the whole matched chain, not only the planned keys.
        chain = self.table.members(self.writer, ids[m]) or []
        self._lost(
            [
                o
                for k in {*keys, *chain}
                for o in self._objects(k)
                if o not in self.backend
            ]
        )
        kept = self.table.protect(self.writer, ids[m], request_id, self.protect_ttl_s)
        result = [
            kept and all(o in self.backend for o in self._objects(k)) for k in keys
        ]
        if all(result):
            self._loads[request_id] = self.object_namespaces[self.index_ns]
        else:
            self._answers.pop(request_id)
        return result

    def load(self, request_id: str, keys) -> dict | None:
        objects = [o for k in keys for o in self._objects(k, self._loads[request_id])]
        if any(o not in self.backend for o in objects):
            return None
        return {(o[1], o[2]): self.backend[o] for o in objects}

    def transfer_done(self, request_id: str) -> None:
        self._loads.pop(request_id, None)
        self.table.unprotect(self.writer, request_id)

    def discard_lookup(self, request_id: str) -> None:
        self._answers.pop(request_id, None)

    def evict(self, num_objects: int) -> list[tuple[str, BlockHash]]:
        """Delete `num_objects` objects: unreferenced ones first, then by
        `victims()`. Returns the resume points released."""
        self.table.expire()
        swept = [o for o in self.backend if not self.table.referenced(o)]
        swept = swept[:num_objects]
        self.table.on_object_lost(swept)
        for obj in swept:
            del self.backend[obj]
        deleted, released = len(swept), []
        while deleted < num_objects and (victims := self.table.victims()):
            namespace, id, tail_only = victims[0]
            for obj in self.table.release(namespace, id, tail_only):
                if self.backend.pop(obj, None) is None:
                    # Already gone behind the store's back.
                    self._observed.append(obj)
                else:
                    deleted += 1
            released.append((namespace, id))
        return released


@pytest.fixture
def store_factory():
    """`store_factory(shards, resume, ...)` -> `(store, harness)`."""

    def make(
        shards=2, resume="state", protect_ttl_s=None, pending_ttl_s=60.0, **kwargs
    ):
        clock = Clock()
        backend: dict = {}
        object_namespaces: dict[str, str] = {}
        table = SnapshotTable(
            lambda ns, key: [(object_namespaces[ns], key, s) for s in range(shards)],
            pending_ttl_s=pending_ttl_s,
            now=clock,
            **kwargs,
        )
        store = TableStore(
            table, backend, object_namespaces, shards, "engine0", protect_ttl_s
        )
        layout = ToyLayout(resume)
        harness = Harness(store, backend, shards, layout, clock, pending_ttl_s)
        harness.switch_namespace("ns0", "obj0")
        return store, harness

    return make
