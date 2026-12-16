# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot records for KV stores, and `SnapshotTable`, the reference index
that keeps and matches them.

A snapshot is a prefix a request can resume from: `keys` are read by a resume
at its end and by every descendant, `tail_keys` only by a resume at exactly
its end. Core declares snapshots in `SnapshotsOffered`; a store that opts in
retains and matches by snapshot, so it never answers a prefix with a hole.
"""

import enum
import itertools
import math
import time
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.store.interface import KVKey
from vllm.v1.core.kv_cache_utils import BlockHash

ObjectId = Hashable


class SnapshotSupport(enum.IntFlag):
    NONE = 0
    RETAIN = 1
    """Retains and evicts by snapshot, from `SnapshotsOffered`."""
    MATCH = 2
    """Answers `lookup` from one snapshot match."""
    ROUTER_QUERY = 4
    """`match_snapshots` is read-only and thread-safe, so routers may call it."""


class SnapshotKind(enum.Enum):
    TIP = "tip"
    """The deepest snapshot of a request so far."""
    CHECKPOINT = "checkpoint"
    """A position other requests fork from: never superseded, and sticky."""


@dataclass(frozen=True, slots=True)
class SnapshotInfo:
    """One snapshot core declares to a store.

    `id` is the request's block hash at `end`. `keys` are the prefix keys in
    `[parent_end, end)`; `tail_keys` are read only by a resume at exactly
    `end`. With `parent` None the store links the snapshot to the deepest
    committed record a resume can use among `ancestors` (grid ids below
    `end`, shallow to deep) and drops the keys and aliases at or below it.
    `aliases` are grid ids between `parent_end` and `end` that a `kv_prefix`
    resume reads from this chain. A snapshot without keys and tail keys only
    updates an existing record (a junction update) and never creates one.
    """

    id: BlockHash
    end: int
    parent: BlockHash | None
    parent_end: int
    keys: Sequence[KVKey]
    tail_keys: Sequence[KVKey]
    ancestors: Sequence[BlockHash] = ()
    aliases: tuple[BlockHash, ...] = ()
    kind: SnapshotKind = SnapshotKind.TIP


@dataclass(frozen=True, slots=True)
class SnapshotsOffered:
    """A request's snapshots in index namespace `namespace`, shallow to deep:
    each one's parent is the previous one, or None."""

    request_id: str
    namespace: str
    snapshots: tuple[SnapshotInfo, ...]


@dataclass(eq=False)
class _Record:
    namespace: str
    id: BlockHash
    end: int
    parent: "_Record | None"
    keys: list[KVKey]
    tail: list[KVKey]
    key_objects: set[ObjectId]
    tail_objects: set[ObjectId]
    aliases: tuple[BlockHash, ...]
    kind: SnapshotKind
    writer: str
    deadline: float
    children: set["_Record"] = field(default_factory=set)
    committed: bool = False
    # Whether the record still has its tail: a resume at `end` needs it.
    resumable: bool = True
    rank: int = 0


class SnapshotTable:
    """Records, lineage and object refcounts of declared snapshots.

    The caller maps keys to objects (`objects(namespace, key)`: every object
    backing the key, e.g. one per shard; an object may back several keys),
    reports the objects it holds and loses, and deletes the objects `release`
    returns: every held object no record uses any more, whichever call freed
    it. Answers are authoritative over those reports: a record commits once
    its members are held and its parent committed, and an observed loss
    removes what it breaks before the next answer. Each writer (an engine)
    declares and matches in the index namespace its last `switch` installed.

    Protection keeps a record out of `victims`: a leasing `match` for
    `lease_ttl_s`, and `protect` (a planned load) until its TTL or, without
    one, until `unprotect` reports the load done.
    """

    def __init__(
        self,
        objects: Callable[[str, KVKey], Iterable[ObjectId]],
        *,
        lease_ttl_s: float = 5.0,
        pending_ttl_s: float = 60.0,
        pending_cap: int | None = None,
        now: Callable[[], float] = time.monotonic,
    ):
        self._objects = objects
        self.lease_ttl_s = lease_ttl_s
        self.pending_ttl_s = pending_ttl_s
        self.pending_cap = pending_cap
        self._now = now
        self._records: dict[tuple[str, BlockHash], _Record] = {}
        self._aliases: dict[tuple[str, BlockHash], dict[_Record, None]] = {}
        # Object -> the records whose keys or tail it backs.
        self._users: dict[ObjectId, set[_Record]] = {}
        self._held: set[ObjectId] = set()
        # Held objects that lost their last user, for `release` to return.
        self._freed: dict[ObjectId, None] = {}
        # Declaration order, for the pending cap.
        self._pending: dict[_Record, None] = {}
        # (kind, writer, request id) -> protected record -> deadline.
        self._holds: dict[tuple[str, str, str], dict[_Record, float]] = {}
        self._namespaces: dict[str, str] = {}
        self._ticks = itertools.count(1)
        self.counters: Counter[str] = Counter()

    def switch(self, writer: str, namespace: str) -> None:
        """Install `writer`'s index namespace.

        On a change, drops the writer's leases and its pending records of the
        old namespace. Protection behind planned loads stays until they end;
        committed records and other writers' records stay.
        """
        old = self._namespaces.get(writer)
        self._namespaces[writer] = namespace
        if old is None or old == namespace:
            return
        # Children first, so none commits by folding into a dropped parent.
        for record in reversed(
            [r for r in self._pending if r.writer == writer and r.namespace == old]
        ):
            self._drop_pending(record, "switched")
        for owner in [o for o in self._holds if o[:2] == ("lease", writer)]:
            del self._holds[owner]

    def offer(self, writer: str, event: SnapshotsOffered) -> list[BlockHash]:
        """Declare `event`'s snapshots; returns the ids committed.

        A new record stays pending until every member is held and its parent
        committed. Re-declaring a record raises its recency, makes it a
        checkpoint if declared one, and re-tails it if it lost its tail. An
        event from a namespace other than the writer's current one is stale
        and dropped.
        """
        namespace = event.namespace
        if self._namespaces.get(writer) != namespace:
            self.counters["stale_offers"] += 1
            return []
        committed: list[BlockHash] = []
        for info in event.snapshots:
            record = self._records.get((namespace, info.id))
            if record is not None:
                self._redeclare(record, info, committed)
            elif info.keys or info.tail_keys:
                self._declare(writer, namespace, info, committed)
            else:
                self.counters["kind_updates_dropped"] += 1
        while self.pending_cap is not None and len(self._pending) > self.pending_cap:
            self._drop_pending(next(iter(self._pending)), "capped", committed)
        return committed

    def on_held(self, objects: Iterable[ObjectId]) -> list[BlockHash]:
        """Record that `objects` are held on every tier the store answers
        from; returns the ids committed or re-tailed, parent first."""
        committed: list[BlockHash] = []
        for obj in objects:
            self._held.add(obj)
            for record in list(self._users.get(obj, ())):
                self._try_commit(record, committed)
        return committed

    def on_object_lost(self, objects: Iterable[ObjectId]) -> list[BlockHash]:
        """Apply observed losses; returns the ids no longer resumable.

        A lost tail object removes the resume points it backs; a lost key
        object removes the records it backs with their subtrees. Pending
        records wait for the object to be held again.
        """
        gone: list[BlockHash] = []
        for obj in objects:
            self._held.discard(obj)
            for record in list(self._users.get(obj, ())):
                if not record.committed or not self._indexed(record):
                    continue
                if obj in record.key_objects:
                    parent = record.parent
                    self._remove(record, gone)
                    self._prune(parent)
                elif record.resumable:
                    self._drop_tail(record, gone)
        return gone

    def expire(self) -> list[BlockHash]:
        """Drop pending records past their TTL, folding each one's pending
        children into it, and protection past its deadline; returns the ids
        dropped."""
        now = self._now()
        dropped = []
        for record in [r for r in self._pending if r.deadline <= now]:
            if record in self._pending:
                self._drop_pending(record, "expired")
                dropped.append(record.id)
        for owner, records in list(self._holds.items()):
            if all(deadline <= now for deadline in records.values()):
                del self._holds[owner]
        return dropped

    def match(
        self, writer: str, ids: Sequence[BlockHash], lease: str | None = None
    ) -> int:
        """Index of the deepest available id in `ids`, or -1.

        With `lease` (a request id) the matched record is protected for
        `lease_ttl_s` and its recency rises; without it nothing changes.
        """
        namespace = self._namespaces[writer]
        for i in range(len(ids) - 1, -1, -1):
            record = self._find(namespace, ids[i])
            if record is not None:
                if lease is not None:
                    self._hold(("lease", writer, lease), record, self.lease_ttl_s)
                return i
        return -1

    def members(self, writer: str, id: BlockHash) -> list[KVKey] | None:
        """The keys a resume at available `id` reads per the declarations:
        the chain's keys and the tail. None if `id` is not available."""
        record = self._find(self._namespaces[writer], id)
        if record is None:
            return None
        keys = list(record.tail) if record.id == id else []
        node: _Record | None = record
        while node is not None:
            keys += node.keys
            node = node.parent
        return keys

    def protect(
        self, writer: str, id: BlockHash, request_id: str, ttl_s: float | None = None
    ) -> bool:
        """Protect the record that makes `id` available for a planned load,
        for `ttl_s` or until `unprotect`; raises its recency. Returns
        whether `id` is available."""
        record = self._find(self._namespaces[writer], id)
        if record is None:
            return False
        self._hold(("load", writer, request_id), record, ttl_s)
        return True

    def unprotect(self, writer: str, request_id: str) -> None:
        """End the request's lease and load protection: its load is done."""
        self._holds.pop(("lease", writer, request_id), None)
        self._holds.pop(("load", writer, request_id), None)

    def touch(self, writer: str, id: BlockHash) -> None:
        """Raise an existing record's recency; never creates one."""
        record = self._records.get((self._namespaces[writer], id))
        if record is not None:
            record.rank = next(self._ticks)

    def referenced(self, obj: ObjectId) -> bool:
        """Whether a record's keys or tail use `obj`."""
        return obj in self._users

    def victims(self) -> list[tuple[str, BlockHash, bool]]:
        """Unprotected committed records in eviction order, as
        `(namespace, id, tail_only)`.

        Superseded tails (a TIP with a tail and exactly one committed child)
        come first, then tails of records with children and whole leaves,
        least recent first.
        """
        protected = self._protected()
        # (not superseded, rank, namespace, id, tail_only); ranks are unique.
        order: list[tuple[bool, int, str, BlockHash, bool]] = []
        for r in self._records.values():
            if not r.committed or r in protected:
                continue
            if not r.children:
                order.append((True, r.rank, r.namespace, r.id, False))
            elif r.resumable and r.tail_objects:
                superseded = r.kind is SnapshotKind.TIP and (
                    sum(c.committed for c in r.children) == 1
                )
                order.append((not superseded, r.rank, r.namespace, r.id, True))
        return [(ns, id, tail_only) for _, _, ns, id, tail_only in sorted(order)]

    def release(self, namespace: str, id: BlockHash, tail_only: bool) -> list[ObjectId]:
        """Evict a victim: its tail, or the whole leaf. Returns the held
        objects no record uses any more, for the caller to delete; the table
        no longer counts them as held."""
        record = self._records.get((namespace, id))
        if record is not None and record.committed and record not in self._protected():
            if tail_only and record.resumable and record.tail_objects:
                self._drop_tail(record, [])
            elif not tail_only and not record.children:
                self._unlink(record)
                self._prune(record.parent)
        freed = [o for o in self._freed if o in self._held and o not in self._users]
        self._freed.clear()
        self._held.difference_update(freed)
        return freed

    def _declare(
        self,
        writer: str,
        namespace: str,
        info: SnapshotInfo,
        committed: list[BlockHash],
    ) -> None:
        keys, aliases = list(info.keys), info.aliases
        if info.parent is not None:
            parent = self._records.get((namespace, info.parent))
            if parent is None:
                self.counters["parent_gone"] += 1
                return
        else:
            parent, depth = None, len(info.ancestors)
            while parent is None and depth > 0:
                depth -= 1
                parent = self._records.get((namespace, info.ancestors[depth]))
                if parent is not None and not (parent.committed and parent.resumable):
                    parent = None
            if parent is not None:
                below = set(info.ancestors[: depth + 1])
                keys = [k for k in keys if k.end > parent.end]
                aliases = tuple(a for a in aliases if a not in below)
        tail = list(info.tail_keys)
        record = _Record(
            namespace=namespace,
            id=info.id,
            end=info.end,
            parent=parent,
            keys=keys,
            tail=tail,
            key_objects=self._objects_of(namespace, keys),
            tail_objects=self._objects_of(namespace, tail),
            aliases=aliases,
            kind=info.kind,
            writer=writer,
            deadline=self._now() + self.pending_ttl_s,
        )
        self._records[(namespace, info.id)] = record
        if parent is not None:
            parent.children.add(record)
        self._use(record, record.key_objects | record.tail_objects)
        self._pending[record] = None
        self._try_commit(record, committed)

    def _redeclare(
        self, record: _Record, info: SnapshotInfo, committed: list[BlockHash]
    ) -> None:
        record.rank = next(self._ticks)
        if info.kind is SnapshotKind.CHECKPOINT:
            record.kind = SnapshotKind.CHECKPOINT
        if record.resumable or not info.tail_keys:
            return
        self._unuse(record, record.tail_objects - record.key_objects)
        record.tail = list(info.tail_keys)
        record.tail_objects = self._objects_of(record.namespace, record.tail)
        self._use(record, record.tail_objects)
        self._try_commit(record, committed)

    def _try_commit(self, record: _Record, committed: list[BlockHash]) -> None:
        """Commit or re-tail `record` if its members are held, then its
        pending descendants, parent first."""
        todo = [record]
        while todo:
            record = todo.pop()
            if record.committed:
                if (
                    not record.resumable
                    and record.tail_objects
                    and record.tail_objects <= self._held
                ):
                    record.resumable = True
                    committed.append(record.id)
                continue
            if (
                (record.parent is not None and not record.parent.committed)
                or not record.key_objects <= self._held
                or not record.tail_objects <= self._held
            ):
                continue
            record.committed = True
            record.rank = next(self._ticks)
            del self._pending[record]
            for alias in record.aliases:
                self._aliases.setdefault((record.namespace, alias), {})[record] = None
            committed.append(record.id)
            todo += record.children

    def _drop_pending(
        self, record: _Record, cause: str, committed: list[BlockHash] | None = None
    ) -> None:
        self.counters[f"pending_{cause}"] += 1
        children = list(record.children)
        record.children.clear()
        for child in children:
            self._fold(child, record)
        self._unlink(record)
        self._prune(record.parent)
        for child in children:
            self._try_commit(child, committed if committed is not None else [])

    def _fold(self, child: _Record, dropped: _Record) -> None:
        """A pending child takes over a dropped record's keys and parent."""
        child.keys = dropped.keys + child.keys
        child.key_objects = child.key_objects | dropped.key_objects
        child.aliases = dropped.aliases + child.aliases
        self._use(child, dropped.key_objects)
        child.parent = dropped.parent
        if child.parent is not None:
            child.parent.children.add(child)
        self.counters["pending_folded"] += 1

    def _remove(self, record: _Record, gone: list[BlockHash]) -> None:
        """Remove a committed record and its subtree; pending descendants
        fold upwards instead."""
        subtree, todo = [], [record]
        while todo:
            node = todo.pop()
            subtree.append(node)
            todo += [c for c in node.children if c.committed]
        # Children before parents: folded records climb past every removed one.
        for node in reversed(subtree):
            for child in [c for c in node.children if not c.committed]:
                node.children.discard(child)
                self._fold(child, node)
            if node.resumable:
                gone.append(node.id)
            self._unlink(node)

    def _drop_tail(self, record: _Record, gone: list[BlockHash]) -> None:
        self._unuse(record, record.tail_objects - record.key_objects)
        record.tail, record.tail_objects, record.resumable = [], set(), False
        gone.append(record.id)
        self._prune(record)

    def _prune(self, record: _Record | None) -> None:
        """Remove records left with neither a tail nor children, upwards."""
        while (
            record is not None
            and record.committed
            and not record.resumable
            and not record.children
            and self._indexed(record)
        ):
            self._unlink(record)
            record = record.parent

    def _unlink(self, record: _Record) -> None:
        del self._records[(record.namespace, record.id)]
        self._pending.pop(record, None)
        for alias in record.aliases:
            records = self._aliases.get((record.namespace, alias))
            if records is not None:
                records.pop(record, None)
                if not records:
                    del self._aliases[(record.namespace, alias)]
        if record.parent is not None:
            record.parent.children.discard(record)
        self._unuse(record, record.key_objects | record.tail_objects)

    def _indexed(self, record: _Record) -> bool:
        return self._records.get((record.namespace, record.id)) is record

    def _find(self, namespace: str, id: BlockHash) -> _Record | None:
        """The committed record that makes `id` resumable in `namespace`."""
        record = self._records.get((namespace, id))
        if record is not None and record.committed and record.resumable:
            return record
        return next(iter(self._aliases.get((namespace, id), ())), None)

    def _objects_of(self, namespace: str, keys: Iterable[KVKey]) -> set[ObjectId]:
        return {obj for key in keys for obj in self._objects(namespace, key)}

    def _use(self, record: _Record, objects: Iterable[ObjectId]) -> None:
        for obj in objects:
            self._users.setdefault(obj, set()).add(record)

    def _unuse(self, record: _Record, objects: Iterable[ObjectId]) -> None:
        for obj in objects:
            users = self._users.get(obj)
            if users is None:
                continue
            users.discard(record)
            if not users:
                del self._users[obj]
                if obj in self._held:
                    self._freed[obj] = None

    def _hold(
        self, owner: tuple[str, str, str], record: _Record, ttl_s: float | None
    ) -> None:
        deadline = math.inf if ttl_s is None else self._now() + ttl_s
        self._holds.setdefault(owner, {})[record] = deadline
        record.rank = next(self._ticks)

    def _protected(self) -> set[_Record]:
        now = self._now()
        return {
            record
            for records in self._holds.values()
            for record, deadline in records.items()
            if deadline > now
        }
