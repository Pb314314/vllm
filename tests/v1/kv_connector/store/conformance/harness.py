# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Payload-tier conformance harness for snapshot-aware KV stores.

`Harness` plays core over a toy hybrid layout (full attention, a state and a
sliding window of two units, one key unit per grid unit `G`): it declares
snapshots, saves their members through the store, plans loads from the
store's per-key answers and compares the loaded bytes, `f(object namespace,
key, shard)`. It owns ground truth: the objects in the backend. `Oracle`
evaluates availability over the declarations and the objects the store can
know it holds: the backend plus objects dropped behind its back that it has
not found lost yet (an authoritative store answers from what it observed;
verify-on-load catches the rest).

A store under test provides `set_layout`, `offer`, `put`, `lose` (a loss the
store observes), `match_snapshots`, `lookup`, `prepare_load`, `load`,
`transfer_done`, `discard_lookup`, `evict` and `observed_losses` (the objects
it found lost since the last call), and expires pending records at
`pending_ttl_s`; see `conftest.TableStore`.
"""

import hashlib
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKey,
    LookupResult,
)
from vllm.distributed.kv_transfer.kv_connector.store.snapshots import (
    SnapshotInfo,
    SnapshotKind,
    SnapshotsOffered,
)
from vllm.v1.core.kv_cache_utils import BlockHash

G = 4
FA, STATE, WINDOW = 0, 1, 2
WINDOW_UNITS = 2


def block_hashes(seq: Sequence[int]) -> list[BlockHash]:
    """Chained hashes of a sequence given as one int per grid unit."""
    hashes, h = [], b""
    for unit in seq:
        h = hashlib.sha256(h + unit.to_bytes(8, "little")).digest()[:16]
        hashes.append(BlockHash(h))
    return hashes


def payload(obj: Hashable) -> bytes:
    return hashlib.sha256(repr(obj).encode()).digest()


@dataclass
class ToyLayout:
    """Core's builder and read sets for the toy layout."""

    resume: str = "state"
    # kv_prefix: grid units between records.
    node_units: int = 2

    def prefix_keys(self, hashes: list[BlockHash], end: int) -> list[KVKey]:
        return [KVKey(FA, i * G, (i + 1) * G, hashes[i]) for i in range(end // G)]

    def tail_keys(self, hashes: list[BlockHash], end: int) -> list[KVKey]:
        if self.resume == "kv_prefix":
            return []
        n = end // G
        window = range(max(0, n - WINDOW_UNITS), n)
        return [KVKey(STATE, end - G, end, hashes[n - 1])] + [
            KVKey(WINDOW, i * G, (i + 1) * G, hashes[i]) for i in window
        ]

    def read_keys(self, hashes: list[BlockHash], end: int) -> list[KVKey]:
        return self.prefix_keys(hashes, end) + self.tail_keys(hashes, end)

    def record_ends(self, num_units: int) -> list[int]:
        """kv_prefix record ends: every `node_units` grid units and the end."""
        step = self.node_units * G
        return sorted(set(range(step, num_units * G + 1, step)) | {num_units * G})

    def infos(
        self,
        hashes: list[BlockHash],
        ends: Sequence[int],
        checkpoints: Sequence[int] = (),
    ) -> tuple[SnapshotInfo, ...]:
        """A first declaration: no parent, keys from 0 and ancestors;
        each later snapshot chains to the previous one."""
        infos: list[SnapshotInfo] = []
        prev = 0
        for end in ends:
            aliases = ()
            if self.resume == "kv_prefix":
                aliases = tuple(hashes[p // G - 1] for p in range(prev + G, end, G))
            infos.append(
                SnapshotInfo(
                    id=hashes[end // G - 1],
                    end=end,
                    parent=infos[-1].id if infos else None,
                    parent_end=prev,
                    keys=[k for k in self.prefix_keys(hashes, end) if k.end > prev],
                    tail_keys=self.tail_keys(hashes, end),
                    ancestors=() if infos else tuple(hashes[: end // G - 1]),
                    aliases=aliases,
                    kind=(
                        SnapshotKind.CHECKPOINT
                        if end in checkpoints
                        else SnapshotKind.TIP
                    ),
                )
            )
            prev = end
        return tuple(infos)


@dataclass(eq=False)
class _Record:
    writer: str
    namespace: str
    # The snapshot's id, then its aliases.
    ids: tuple[BlockHash, ...]
    # Objects of the prefix keys `[0, end)` and of the tail at `end`.
    keys: frozenset
    tail: frozenset
    parent: "_Record | None"
    deadline: float
    committed: bool = False
    resumable: bool = False
    # Re-declared with its tail after losing it: resumable again once held.
    retail: bool = False


class Oracle:
    """The records a store should keep, modelled from the declarations
    without the store's code; availability is checked over a held set.

    An id is available if a committed record of it (or with it as an alias)
    in the namespace still has its tail, if any, and every object a resume
    there reads is held.
    Lineage follows the declarations: a record commits once its objects are
    held and its parent committed; a pending record ends at its TTL or its
    writer's namespace switch, its children taking over its parent; a loss
    of a prefix object removes the committed records reading it (pending
    ones take over the aliases and parent of a removed or dropped parent),
    a loss or eviction of a tail removes that resume point, and records left
    with neither a tail nor children go.
    """

    def __init__(self, pending_ttl_s: float):
        self.pending_ttl_s = pending_ttl_s
        self.records: dict[tuple[str, BlockHash], _Record] = {}

    def declare(self, writer, namespace, info, keys, tail, now) -> None:
        record = self.records.get((namespace, info.id))
        if record is not None:
            record.retail |= record.committed and not record.resumable and bool(tail)
            return
        aliases = info.aliases
        if info.parent is not None:
            parent = self.records.get((namespace, info.parent))
            if parent is None:
                return
        else:
            parent, below = None, set()
            for i, ancestor in enumerate(info.ancestors):
                r = self.records.get((namespace, ancestor))
                if r is not None and r.committed and r.resumable:
                    parent, below = r, set(info.ancestors[: i + 1])
            # Ids at or below the parent resume through the parent's chain.
            aliases = tuple(a for a in aliases if a not in below)
        self.records[(namespace, info.id)] = _Record(
            writer,
            namespace,
            (info.id, *aliases),
            frozenset(keys),
            frozenset(tail),
            parent,
            now + self.pending_ttl_s,
        )

    def update(self, held: set, now: float) -> None:
        # Parents precede their children in declaration order, so a child
        # whose parent expires can take over the grandparent and commit.
        for r in list(self.records.values()):
            if not self._live(r):
                continue
            is_held = r.keys | r.tail <= held
            if r.committed:
                if r.retail and is_held:
                    r.resumable, r.retail = True, False
            elif is_held and (r.parent is None or r.parent.committed):
                r.committed = r.resumable = True
            elif r.deadline <= now:
                self._drop_pending(r)

    def observed_lost(self, objects) -> None:
        lost = set(objects)
        removed = [r for r in self.records.values() if r.committed and r.keys & lost]
        for r in removed:
            del self.records[(r.namespace, r.ids[0])]
        for r in self.records.values():
            while r.parent is not None and not self._live(r.parent):
                self._fold(r, r.parent)
        for r in removed:
            while r.parent is not None and not self._live(r.parent):
                r = r.parent
            self._prune(r.parent)
        for r in list(self.records.values()):
            if self._live(r) and r.committed and r.resumable and r.tail & lost:
                r.resumable = False
                self._prune(r)

    def evicted(self, namespace: str, id: BlockHash) -> None:
        r = self.records[(namespace, id)]
        if self._children(r):
            r.resumable = False
        else:
            del self.records[(namespace, id)]
            self._prune(r.parent)

    def switched(self, writer: str, old_namespace: str) -> None:
        for r in list(self.records.values()):
            if (
                self._live(r)
                and not r.committed
                and r.writer == writer
                and r.namespace == old_namespace
            ):
                self._drop_pending(r)

    def deepest(self, namespace: str, ids: Sequence[BlockHash], held: set) -> int:
        live = {
            i
            for r in self.records.values()
            if r.namespace == namespace
            and r.committed
            and r.resumable
            and r.keys | r.tail <= held
            for i in r.ids
        }
        return max((i for i, id in enumerate(ids) if id in live), default=-1)

    def _live(self, r: _Record) -> bool:
        return self.records.get((r.namespace, r.ids[0])) is r

    def _children(self, r: _Record) -> list[_Record]:
        return [c for c in self.records.values() if c.parent is r]

    def _fold(self, child: _Record, parent: _Record) -> None:
        """`child` takes over a dropped parent's aliases and parent."""
        child.ids = (child.ids[0], *parent.ids[1:], *child.ids[1:])
        child.parent = parent.parent

    def _drop_pending(self, r: _Record) -> None:
        for child in self._children(r):
            self._fold(child, r)
        del self.records[(r.namespace, r.ids[0])]
        self._prune(r.parent)

    def _prune(self, r: _Record | None) -> None:
        while (
            r is not None
            and self._live(r)
            and r.committed
            and not r.resumable
            and not self._children(r)
        ):
            del self.records[(r.namespace, r.ids[0])]
            r = r.parent


class Harness:
    def __init__(
        self,
        store,
        backend: dict,
        shards: int,
        layout: ToyLayout,
        clock,
        pending_ttl_s: float,
    ):
        self.store = store
        self.backend = backend
        self.shards = shards
        self.layout = layout
        self.clock = clock
        self.oracle = Oracle(pending_ttl_s)
        # Objects dropped behind the store's back that it has not found lost.
        self.dropped: set = set()
        # Writer -> (index namespace, object namespace).
        self.namespaces: dict[str, tuple[str, str]] = {}

    def objects(self, key: KVKey, store=None) -> list[tuple]:
        object_ns = self.namespaces[(store or self.store).writer][1]
        return [(object_ns, key, shard) for shard in range(self.shards)]

    def switch_namespace(self, index_ns: str, object_ns: str, store=None) -> None:
        store = store or self.store
        self._sync()
        old = self.namespaces.get(store.writer)
        self.namespaces[store.writer] = (index_ns, object_ns)
        store.set_layout(index_ns, object_ns)
        if old is not None and old[0] != index_ns:
            self.oracle.switched(store.writer, old[0])

    def advance(self, seconds: float) -> None:
        self.clock.t += seconds

    def event(
        self, seq, ends, checkpoints=(), store=None, request_id="w"
    ) -> SnapshotsOffered:
        store = store or self.store
        hashes = block_hashes(seq)
        infos = self.layout.infos(hashes, ends, checkpoints)
        return SnapshotsOffered(request_id, self.namespaces[store.writer][0], infos)

    def offer(self, event: SnapshotsOffered, seq, store=None) -> None:
        """Send `event` for `seq` and declare its snapshots to the oracle,
        unless the event is stale (built before a namespace switch)."""
        store = store or self.store
        self._sync()
        hashes = block_hashes(seq)
        for info in event.snapshots:
            if event.namespace != self.namespaces[store.writer][0]:
                break
            if not (info.keys or info.tail_keys):
                continue
            keys, tail = (
                [o for k in f(hashes, info.end) for o in self.objects(k, store)]
                for f in (self.layout.prefix_keys, self.layout.tail_keys)
            )
            self.oracle.declare(
                store.writer, event.namespace, info, keys, tail, self.clock.t
            )
        store.offer(event)
        self._sync()

    def put(self, keys, store=None, skip=()) -> None:
        """Save every shard of `keys`, except `(key, shard)` pairs in `skip`."""
        store = store or self.store
        self._sync()
        for key in keys:
            for shard in range(self.shards):
                if (key, shard) not in skip:
                    store.put(key, shard)
                    self.dropped.discard(self.objects(key, store)[shard])
        self._sync()

    def save(self, seq, ends, checkpoints=(), store=None, skip=()) -> SnapshotsOffered:
        """Declare `ends` of `seq` as a first declaration and save members."""
        event = self.event(seq, ends, checkpoints, store)
        self.offer(event, seq, store)
        keys = {k: None for i in event.snapshots for k in (*i.keys, *i.tail_keys)}
        self.put(keys, store, skip)
        return event

    def drop(self, obj) -> None:
        """Lose an object behind the store's back."""
        if self.backend.pop(obj, None) is not None:
            self.dropped.add(obj)
        self._sync()

    def lose(self, obj, store=None) -> None:
        """Lose an object the store observes losing."""
        self._sync()
        (store or self.store).lose(obj)
        self._sync()

    def pressure(self, num_objects: int, store=None) -> list:
        self._sync()
        released = (store or self.store).evict(num_objects)
        for namespace, id in released:
            self.oracle.evicted(namespace, id)
        self._sync()
        return released

    def match(self, seq, store=None) -> int:
        """The store's read-only match, as a position (0 for none)."""
        return (store or self.store).match_snapshots(block_hashes(seq)) * G + G

    def deepest(self, seq, store=None) -> int:
        """The oracle's deepest available position (0 for none)."""
        self._sync()
        index_ns = self.namespaces[(store or self.store).writer][0]
        ids = block_hashes(seq)
        return self.oracle.deepest(index_ns, ids, self._held()) * G + G

    def hit(self, seq, store=None, request_id="r") -> int:
        """Core's side of one request: search the hit over the store's
        answers with the layout's read sets, reserve and load it, compare
        every byte. Returns the hit position; 0 if none or the load failed."""
        store = store or self.store
        ids = block_hashes(seq)
        ends = range(G, len(seq) * G + 1, G)
        reads = {end: self.layout.read_keys(ids, end) for end in ends}
        keys = list({k: None for read in reads.values() for k in read})
        object_ns = self.namespaces[store.writer][1]
        self._sync()
        try:
            for _ in range(len(seq) + 1):
                answers = dict(zip(keys, store.lookup(request_id, ids, keys)))
                end = max(
                    (
                        e
                        for e in ends
                        if all(answers[k] == LookupResult.HIT for k in reads[e])
                    ),
                    default=0,
                )
                if end == 0:
                    return 0
                kept = store.prepare_load(request_id, reads[end])
                self._sync()
                if all(kept):
                    break
            else:
                raise AssertionError("store keeps answering gone keys as HIT")
            data = store.load(request_id, reads[end])
        finally:
            store.transfer_done(request_id)
            store.discard_lookup(request_id)
        if data is None:
            return 0
        for key in reads[end]:
            for shard in range(self.shards):
                assert data[(key, shard)] == payload((object_ns, key, shard))
        return end

    def _held(self) -> set:
        return set(self.backend) | self.dropped

    def _sync(self) -> None:
        lost = self.store.observed_losses()
        self.dropped.difference_update(lost)
        self.oracle.observed_lost(lost)
        self.oracle.update(self._held(), self.clock.t)
