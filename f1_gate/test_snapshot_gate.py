# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Differential gate for the snapshot builder in core (`snapshot_infos`).

Every step runs twice from the same scheduler facts: the connector as it is
(core's records, translated to Mooncake commits) on store A, and fork PR
#44's decisions (`mooncake_snapshot_ref44`) on store B. Both stores share
their objects and lose the same nodes, tails and objects, so parent misses,
resolution, fail-closed rejections and segments happen in both. The commits
(positions, parent, kinds), the commit calls and lease-free probes and the
stores' nodes after each step must be equal except where design C2 allows
them to differ:

1. A request's first declaration (after a lookup or preemption) has no
   parent in core, keys from 0 (checked against #44's blocks from 0) and
   its grid positions as ancestors; the worker trims it above the store hit
   (its first guess) or the parent it resolved, and on the wire it is
   #44's commit from the store hit.
2. Junction updates (`resume == "state"`): member-less checkpoint records
   of a junction at or below the hit, checked against C1's rule. The
   connector does not send them (no Mooncake binding has the M2(a) guard).
3. (`kv_prefix` node ends between the store hit and a deeper GPU hit) does
   not occur: a first declaration starts above the store hit, as in #44,
   because the saves also store the KV below a GPU hit.

Any other difference fails with the pair of commits.

A one-off equivalence check for F1, not for commit (it imports private test
helpers and carries a copy of the deleted code). Run from the tree's root:
`python -m pytest -q -p no:cacheprovider f1_gate`.
"""

import collections
import copy
import dataclasses
import hashlib
import inspect
import itertools
import random
import threading
from types import SimpleNamespace
from unittest.mock import patch

import mooncake_snapshot_ref44 as ref44
import pytest
import torch

from tests.v1.core.utils import chunked_local_layer, sliding_window_layer
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    mamba_layer,
)
from tests.v1.kv_connector.unit.test_mooncake_store_scheduler import (
    _make_bare_scheduler,
)
from tests.v1.kv_connector.unit.test_mooncake_store_snapshot import (
    FakePrefixStore,
    _engine_config,
    _engine_run,
    _FakeNode,
    _key_metadata,
    _WorkerLookupClient,
)
from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _make_store_sending_thread,
    _run_store_req,
)
from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _rank_local_db as _worker_rank_local_db,
)
from tests.v1.kv_connector.unit.utils import (
    EOS_TOKEN_ID,
    create_model_runner_output,
    create_scheduler,
    set_mtp_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    scheduler as scheduler_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    ExternalCachedBlockPool,
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    BoundaryPut,
    ChunkedTokenDatabase,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
    TPShardedStoreLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.metrics import (
    MooncakeStoreConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.prefix_index import (
    PrefixNode,
    snapshot_prefix_index,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (
    MooncakeStoreService,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
    MooncakeStoreWorker,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import round_up
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_dcp_kv_block_size,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.prefix_snapshot import SnapshotLayout, snapshot_chain
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    get_reusable_prefix_length,
)
from vllm.v1.request import Request

# The digest of #44's stream over `_drift_sequences()`, recorded from the
# connector at 17efcf8ace (whose stream the gate showed equal to the oracle's).
REF44_DIGEST = "b7d41b3a12425303f9fc2d73d253783cdbe56a278dcc0c4b52498a62028da0f7"

HBS = 4  # hash block size of the scheduler-level sequences

# ---------------------------------------------------------------------------
# The store: FakePrefixStore with node kinds, the M2(a) guard and a log
# ---------------------------------------------------------------------------


class GateStore(FakePrefixStore):
    """`FakePrefixStore` over shared objects, with node kinds (first-wins,
    tip to checkpoint only), Mooncake's M2(a) guard (`kind_guard`: a commit
    without members only updates an existing node's kind) and a log of
    commit calls and lease-free probes. `virtual`: every object is held
    except those `lost` names."""

    def __init__(self, data, *, max_node_entries, kind_guard=False, virtual=False):
        super().__init__(max_node_entries)
        self._data = data
        self.kind_guard = kind_guard
        self.virtual = virtual
        self.loss_seed = b""
        self.log: list[tuple] = []

    def _held(self, keys):
        if self.virtual:
            return not any(_lost(self.loss_seed, k) for k in keys)
        return all(k in self._data for k in keys)

    def prefix_commit_batch(self, name, nodes):
        codes = super().prefix_commit_batch(name, nodes)
        self.log.append(
            ("commit", tuple(_node_tuple(PrefixNode(**n)) for n in nodes), tuple(codes))
        )
        return codes

    def prefix_match(self, name, candidates, lease=True, id_len=0):
        result = super().prefix_match(name, candidates, lease, id_len)
        if not lease:
            self.log.append(("probe", bytes(candidates), result["deepest_index"]))
        return result

    def _commit(self, index, node):
        if (
            node.num_entries > self.max_node_entries
            or (node.tail_keys if index.resume == "node" else node.aliases)
            or any(len(a) != len(node.id) for a in node.aliases)
            or not (node.resumable or index.resume == "tail" and not node.tail_keys)
        ):
            return -600
        existing = index.nodes.get(node.id)
        if self.kind_guard and node.resumable and not node.keys and not node.tail_keys:
            if existing is None or (index.resume == "tail" and not existing.has_tail):
                return -600
            if node.kind == "checkpoint":
                existing.kind = "checkpoint"
            return 0
        if existing is not None and node.resumable:
            if index.resume == "tail" and not existing.has_tail:
                if not self._held(node.tail_keys):
                    return -704
                existing.has_tail = True
            if node.kind == "checkpoint":
                existing.kind = "checkpoint"
            return 0
        parent = index.resolve(node.parent) if node.parent else b""
        if parent is None:
            return -1803
        if not self._held([*node.keys, *node.tail_keys]):
            return -704
        created = _FakeNode(parent, node.resumable, list(node.aliases))
        created.kind = node.kind or "checkpoint"
        index.nodes[node.id] = created
        return 0


def _lost(seed: bytes, key: str, rate: float = 0.004) -> bool:
    digest = hashlib.sha256(seed + key.encode()).digest()
    return int.from_bytes(digest[:4], "little") < rate * 2**32


def _node_tuple(node: PrefixNode) -> tuple:
    return (
        node.id,
        node.parent,
        tuple(node.keys),
        tuple(node.tail_keys),
        tuple(node.aliases),
        node.resumable,
        node.kind,
    )


def _node_state(node) -> tuple:
    return (
        node.parent,
        node.has_tail,
        tuple(node.aliases),
        getattr(node, "kind", None),
    )


def _member_less(node: tuple) -> bool:
    return node[5] and not node[2] and not node[3]


# ---------------------------------------------------------------------------
# Rank 0 workers and the shadow scheduler
# ---------------------------------------------------------------------------


def _rank0(store, coord, dbs, hash_block_size):
    worker = object.__new__(MooncakeStoreWorker)
    worker.store = store
    worker.store_service = MooncakeStoreService(store)
    worker.store_replicate_config = SimpleNamespace(prefix_index_pending=True)
    worker._prefix_index_enabled = True
    worker.hash_block_size = hash_block_size
    worker.coord = coord
    worker._kv_cache_groups = coord.kv_cache_groups
    worker.token_dbs = dbs
    worker._lookup_key_prefixes = tuple(
        db.store_layout.lookup_key_prefixes([(0, 0, 0)]) for db in dbs
    )
    worker._capacity_only = False
    worker._selective_lease = None
    worker._kv_connector_stats_lock = threading.Lock()
    worker.kv_connector_stats = MooncakeStoreConnectorStats()
    return worker


def _attach(worker, layout, max_entries):
    prefixes = [p for ps in worker._lookup_key_prefixes for p in ps]
    index = snapshot_prefix_index(worker.store, layout, prefixes)
    index.sends_kind = True
    index.max_node_entries = max_entries
    worker._attach_prefix_index(index, layout)
    return index


@dataclasses.dataclass
class Pair:
    """One `_snapshot_commit` call: #44's commit and the connector's, and the
    request's chain state before it."""

    req_id: str
    ref: ref44.Ref44Commit | None
    new: object | None
    # What `snapshot_infos` returned for `new`.
    records: list
    first: bool
    store_hit: int
    hit: int
    junctions: frozenset
    junctions_sent: frozenset
    prompt_end: int


class Gate:
    """Shadows a `MooncakeStoreScheduler`: each `_snapshot_commit` also
    computes #44's commit from the same facts, and `process` applies both
    to their rank-0 workers and compares the streams.

    `mode`: `gate` (both), `new` or `ref` (one stream, for the drift digest).
    """

    def __init__(self, sched, layout, unit, mode="gate"):
        self.sched = sched
        self.mode = mode
        # With the store groups the scheduler filled in.
        self.layout = sched._snapshot_layout
        self.kv_prefix = layout.resume == "kv_prefix"
        self.unit = unit
        self.coord = sched._store_coord
        self.ref_parent: dict[str, int] = {}
        self.pairs: list[Pair] = []
        self.sent_updates: set[tuple[str, int]] = set()
        self.diffs: collections.Counter = collections.Counter()
        # What the #44 stream exercised (coverage).
        self.seen: collections.Counter = collections.Counter()
        self.examples: dict[str, list] = collections.defaultdict(list)
        self.unexpected: list[str] = []
        self.digest = hashlib.sha256()
        self._canon: dict[bytes, int] = {}
        self.workers: dict[str, MooncakeStoreWorker] = {}
        self.indexes: dict[str, object] = {}
        self._install()

    # -- shadow ------------------------------------------------------------

    def _install(self):
        sched = self.sched
        matched = sched._snapshot_matched_at
        record = sched._snapshot_record_job
        commit = sched._snapshot_commit
        coord = self.coord

        def shadow_matched(request, hit_length, *args):
            self.ref_parent[request.request_id] = hit_length
            return matched(request, hit_length, *args)

        def shadow_record(req_meta):
            if req_meta.req_id not in sched._snapshot_reqs:
                self.ref_parent[req_meta.req_id] = 0
            return record(req_meta)

        def shadow_commit(req_id, rec):
            parent = self.ref_parent.get(req_id, 0)
            ref = ref44.snapshot_commit(
                coord,
                self.layout.granularity,
                self.unit,
                self.kv_prefix,
                len(sched._boundary_state_group_ids),
                sched._hash_block_size,
                req_id,
                _ref_facts(rec),
                parent,
            )
            if ref is not None:
                self.ref_parent[req_id] = ref.positions[-1]
            pair = Pair(
                req_id,
                ref,
                None,
                [],
                getattr(rec, "declared", 0) is None,
                getattr(rec, "store_hit", parent),
                getattr(rec, "hit", parent),
                frozenset(rec.junctions),
                frozenset(getattr(rec, "junctions_sent", ())),
                get_reusable_prefix_length(
                    rec.num_prompt_tokens,
                    num_hash_lookahead_tokens=coord.num_hash_lookahead_tokens,
                    alignment_tokens=sched._hash_block_size,
                ),
            )
            before = len(sched._snapshot_commits)
            infos = scheduler_module.snapshot_infos

            def capture(*args):
                pair.records = infos(*args)
                return pair.records

            with patch.object(scheduler_module, "snapshot_infos", capture):
                commit(req_id, rec)
            new = sched._snapshot_commits[before:]
            assert len(new) <= 1
            pair.new = new[0] if new else None
            self.pairs.append(pair)

        sched._snapshot_matched_at = shadow_matched
        sched._snapshot_record_job = shadow_record
        sched._snapshot_commit = shadow_commit

    def drain(self) -> list[Pair]:
        pairs, self.pairs = self.pairs, []
        return pairs

    # -- comparison --------------------------------------------------------

    def _fail(self, what, pair, **detail):
        self.unexpected.append(
            f"{what}: req {pair.req_id} first={pair.first} h={pair.store_hit} "
            f"hit={pair.hit} ref={_commit_str(pair.ref)} new={_commit_str(pair.new)} "
            f"{detail}"
        )

    def _store(self, side):
        return self.workers[side].store

    def _run(self, side, job):
        store = self._store(side)
        start = len(store.log)
        if side == "new":
            self.workers[side]._commit_snapshots(job)
        else:
            ref44.commit_snapshots(self.workers[side], job)
        return store.log[start:]

    def process(self, pair: Pair) -> None:
        if self.mode == "ref":
            if pair.ref is not None:
                self._feed_digest(("job", pair.req_id, _commit_key(pair.ref)))
                for event in self._run("ref", pair.ref):
                    self._feed_digest(event)
            return
        if self.mode == "new":
            if pair.new is not None and pair.new.positions:
                self._feed_digest(("job", pair.req_id, _commit_key(pair.new)))
                for event in self._run("new", pair.new):
                    if event[0] == "commit" and all(map(_member_less, event[1])):
                        continue
                    self._feed_digest(event)
            return
        new, ref = pair.new, pair.ref
        self._check_updates(pair, [r.end for r in pair.records if r.junction_update])
        self._check_encoding(pair)
        new_pos = new.positions if new is not None else []
        ref_pos = ref.positions if ref is not None else []
        same = new_pos == ref_pos and (
            not ref_pos
            or (
                _hint(new) == ref.parent
                and new.checkpoints == ref.checkpoints
                and list(new.block_hashes[: len(ref.block_hashes)])
                == list(ref.block_hashes)
            )
        )
        if not same:
            self._fail("scheduler commit", pair)
            return
        if new_pos:
            self._check_first(pair)
        new_events = self._run("new", new) if new is not None else []
        ref_events = self._run("ref", ref) if ref is not None else []
        self._count(ref_events)
        updates_sent, new_events = _split_updates(new_events)
        if updates_sent:
            self._fail("junction update sent", pair, sent=updates_sent)
        if new_events != ref_events:
            self._fail("wire", pair, new=new_events, ref=ref_events)
            return
        self._compare_stores(pair)

    def _count(self, events):
        for event in events:
            if event[0] == "probe":
                self.seen["probes"] += 1
                continue
            self.seen["commit calls"] += 1
            for node, code in zip(*event[1:]):
                self.seen["nodes"] += 1
                self.seen["segments"] += not node[5]
                self.seen["aliased nodes"] += bool(node[4])
                self.seen["checkpoints"] += node[6] == "checkpoint"
                self.seen[f"code {code}"] += 1

    def _check_encoding(self, pair):
        """The commit carries the records' parent, ends and kinds, from which
        the worker rebuilds them (`snapshot_chain`) as `snapshot_infos`
        built them."""
        records = [r for r in pair.records if not r.junction_update]
        new = pair.new
        if not records:
            if new is not None:
                self._fail("commit without records", pair)
            return
        if (
            new is None
            or new.parent != records[0].parent_end
            or new.positions != [r.end for r in records]
            or new.checkpoints != [r.end for r in records if r.kind == "checkpoint"]
        ):
            self._fail("commit encoding", pair)
            return
        rebuilt = snapshot_chain(
            self.layout,
            new.block_hashes,
            new.parent,
            new.positions,
            frozenset(new.checkpoints),
        )
        if list(map(_record_tuple, rebuilt)) != list(map(_record_tuple, records)):
            self._fail("rebuilt records", pair)

    def _check_first(self, pair):
        """C2(1): a first declaration has no parent, its grid positions as
        ancestors and keys from 0: #44's blocks from 0 (`snapshot_kv_blocks`
        of the reference, with each state at the end)."""
        records = [r for r in pair.records if not r.junction_update]
        first = records[0]
        if not pair.first:
            if first.parent_end is None:
                self._fail("first record without a lookup", pair)
            return
        self.diffs["C2.1"] += 1
        g = self.layout.granularity
        hashes = pair.new.block_hashes
        if self.kv_prefix:
            # One mask for the chain: an end inside a block does not split it.
            members = {m for r in records for m in (*r.keys, *r.tail_keys)}
            expected = set(
                ref44.snapshot_kv_blocks(self.coord, hashes, 0, records[-1].end)
            )
            aliases_ok = list(first.aliases) == list(range(g, first.end, g))
        else:
            members = {*first.keys, *first.tail_keys}
            expected = {
                *ref44.snapshot_kv_blocks(self.coord, hashes, 0, first.end),
                *((gid, first.end) for gid in self.coord.mamba_group_ids),
            }
            aliases_ok = not first.aliases
        if (
            first.parent_end is not None
            or first.ancestors(g) != range(g, first.end, g)
            or members != expected
            or not aliases_ok
        ):
            self._fail("first record", pair, got=members, want=expected)

    def _check_updates(self, pair, updates):
        for j in updates:
            ok = (
                not self.kv_prefix
                and 0 < j <= pair.hit
                and j in pair.junctions
                and j < pair.prompt_end
                and j not in pair.junctions_sent
            )
            if not ok:
                self._fail("junction update", pair, j=j)
            if (pair.req_id, j) not in self.sent_updates:
                self.diffs["C2.2 not sent"] += 1
            self.sent_updates.add((pair.req_id, j))

    def _states(self, side):
        index = self._store(side).indexes.get(self.layout.namespace)
        return {} if index is None else index.nodes

    def _compare_stores(self, pair):
        new, ref = self._states("new"), self._states("ref")
        if new.keys() != ref.keys():
            self._fail("store nodes", pair, only_new=new.keys() - ref.keys())
            self._resync()
            return
        for node_id, node in new.items():
            a, b = _node_state(node), _node_state(ref[node_id])
            if a == b:
                continue
            self._fail("store node", pair, node=(node_id.hex()[:8], a, b))
            self._resync()
            return

    def _resync(self):
        if self.mode == "gate":
            self._store("ref").indexes = copy.deepcopy(self._store("new").indexes)

    # -- churn -------------------------------------------------------------

    def churn(self, rng: random.Random, evict=0.08, tails=0.08):
        """Evict nodes (and their subtrees) and drop tails, the same in both
        stores: only nodes the stores hold alike."""
        sides = ["new", "ref"] if self.mode == "gate" else [self.mode]
        indexes = [self._store(s).indexes.get(self.layout.namespace) for s in sides]
        if any(i is None for i in indexes):
            return
        for node_id in sorted(indexes[0].nodes):
            nodes = [i.nodes.get(node_id) for i in indexes]
            if (
                any(n is None for n in nodes)
                or len({_node_state(n) for n in nodes}) > 1
            ):
                continue
            x = rng.random()
            if x < evict:
                for side in sides:
                    self._store(side).evict(self.layout.namespace, node_id)
            elif x < evict + tails and nodes[0].has_tail and not self.kv_prefix:
                for n in nodes:
                    n.has_tail = False

    # -- digest ------------------------------------------------------------

    def _canonical(self, value):
        if isinstance(value, bytes):
            if len(value) >= 32:
                head = self._canon.setdefault(value[:32], len(self._canon))
                return ("h", head, value[32:].decode(errors="replace"))
            return value.hex()
        if isinstance(value, str) and len(value) >= 64:
            try:
                head = self._canon.setdefault(
                    bytes.fromhex(value[-64:]), len(self._canon)
                )
                return (value[:-64], head)
            except ValueError:
                return value
        if isinstance(value, (tuple, list)):
            return tuple(self._canonical(v) for v in value)
        return value

    def _feed_digest(self, event):
        self.digest.update(repr(self._canonical(event)).encode())


def _ref_facts(rec):
    """#44's `_SnapshotReq` facts; it also kept `kv_end`, the deepest save."""
    if hasattr(rec, "kv_end"):
        return rec
    return SimpleNamespace(
        block_hashes=rec.block_hashes,
        num_prompt_tokens=rec.num_prompt_tokens,
        kv_end=max(rec.saved.values(), default=0),
        saved=rec.saved,
        tails=rec.tails,
        states=rec.states,
        jobs=rec.jobs,
        finished=rec.finished,
        junctions=rec.junctions,
    )


def _hint(commit) -> int:
    """The parent the worker tries first, which #44 committed under."""
    store_hit = getattr(commit, "store_hit", 0)
    return store_hit if commit.parent is None else commit.parent


def _record_tuple(record) -> tuple:
    return (
        record.end,
        record.parent_end,
        record.kind,
        tuple(record.aliases),
        tuple(record.keys),
        tuple(record.tail_keys),
    )


def _commit_key(commit) -> tuple:
    return (_hint(commit), tuple(commit.positions), tuple(commit.checkpoints))


def _commit_str(commit) -> str:
    if commit is None:
        return "-"
    return f"({commit.parent}, {commit.positions}, cp={commit.checkpoints})"


def _split_updates(events):
    updates, rest = [], []
    for event in events:
        if event[0] == "commit" and all(map(_member_less, event[1])):
            updates += zip(event[1], event[2])
        else:
            rest.append(event)
    return updates, rest


# ---------------------------------------------------------------------------
# (b) Seeded request sequences at the scheduler's snapshot API
# ---------------------------------------------------------------------------

# (name, groups, Mamba): groups are (kind, block size, arg).
SCHED_CONFIGS = [
    ("state", [("full", 4, None)], True),
    ("state-block8", [("full", 8, None)], True),
    ("state-store-tp", [("full-tp", 16, 8)], True),
    ("kv_prefix", [("full", 4, None)], False),
    ("kv_prefix-2groups", [("full", 4, None), ("full", 8, None)], False),
    ("swa+mamba", [("full", 4, None), ("swa", 4, 24)], True),
    ("swa", [("full", 4, None), ("swa", 4, 24)], False),
    ("swa-extra", [("full", 4, None), ("swa-extra", 4, 16)], False),
    # Chunked local needs hits on its block (no partial hash hits).
    ("local", [("full", 4, None), ("local", 16, 64)], False),
    ("local+mamba", [("full", 4, None), ("local", 16, 64)], True),
]


def _attention_group(i, kind, block_size, arg):
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    if kind == "swa":
        spec = sliding_window_layer(spec, arg)
    elif kind == "swa-extra":
        spec = sliding_window_layer(spec, arg, extra_retained_tokens=8)
    elif kind == "local":
        spec = chunked_local_layer(spec, arg)
    return make_kv_cache_group([f"attention{i}"], spec)


def _db(kind, group_id, block_size, arg):
    if kind == "full-tp":
        layout = TPShardedStoreLayout(
            _key_metadata(group_id), block_size, HBS, 1, 2, 0, store_chunk_size=arg
        )
        return ChunkedTokenDatabase(_key_metadata(group_id), arg, store_layout=layout)
    return _worker_rank_local_db(_key_metadata(group_id), block_size, HBS)


def _sched_setup(rng: random.Random, config, mode, max_entries, guard):
    name, attention, mamba = config
    groups = [
        _attention_group(i, kind, block_size, arg)
        for i, (kind, block_size, arg) in enumerate(attention)
    ]
    dbs = [
        _db(kind, i, block_size, arg)
        for i, (kind, block_size, arg) in enumerate(attention)
    ]
    if mamba:
        groups.append(
            make_kv_cache_group(
                ["mamba"],
                mamba_layer(
                    block_size=16,
                    shapes=((1,),),
                    dtypes=(torch.float32,),
                    enable_prefix_caching=True,
                ),
            )
        )
        dbs.append(_worker_rank_local_db(_key_metadata(len(attention)), 16, HBS))
    partial = rng.random() < 0.5 and not any(k == "local" for k, *_ in attention)
    lookahead = rng.choice([0, 0, 2])
    coord = MooncakeStoreCoordinator(
        groups,
        16,
        HBS,
        retention_interval=rng.choice([None, 0]),
        enable_partial_hash_hits=partial,
        num_hash_lookahead_tokens=lookahead,
    )
    kv_prefix = not mamba and all(kind.startswith("full") for kind, *_ in attention)
    g = coord.hit_alignment_tokens
    layout = SnapshotLayout(
        namespace="ns",
        granularity=g,
        hash_block_size=HBS,
        hash_algo="sha256",
        none_hash=bytes(32),
        lookahead=lookahead,
        resume="kv_prefix" if kv_prefix else "state",
    )
    unit = rng.choice([g, 2 * g, 3 * g, 8 * g, round_up(2048, g)])
    sched = _make_bare_scheduler(hash_block_size=HBS, enable_partial_hash_hits=partial)
    sched._store_coord = coord
    sched._boundary_state_group_ids = frozenset(coord.mamba_group_ids)
    sched._init_snapshot_mode(layout, unit)
    gate = Gate(sched, layout, unit, mode)
    data: dict = {}
    seed = rng.randbytes(8)
    sides = ["new", "ref"] if mode == "gate" else [mode]
    for side in sides:
        store = GateStore(
            data, max_node_entries=max_entries, kind_guard=guard, virtual=True
        )
        store.loss_seed = seed
        worker = _rank0(store, coord, dbs, HBS)
        gate.workers[side] = worker
        gate.indexes[side] = _attach(worker, layout, max_entries)
    return sched, gate, coord, layout


def _chain_hashes(tokens):
    hashes, prev = [], b""
    for i in range(len(tokens) // HBS):
        prev = hashlib.sha256(prev + bytes(tokens[i * HBS : (i + 1) * HBS])).digest()
        hashes.append(prev)
    return hashes


def run_sched_sequence(seed, mode="gate", *, guard=None):
    rng = random.Random(seed)
    config = SCHED_CONFIGS[seed % len(SCHED_CONFIGS)]
    max_entries = rng.choice([8, 12, 16, 32, 2048])
    guard = rng.random() < 0.5 if guard is None else guard
    sched, gate, coord, layout = _sched_setup(rng, config, mode, max_entries, guard)
    g = layout.granularity
    lookahead = coord.num_hash_lookahead_tokens
    takes_gpu = (
        "num_computed_tokens"
        in inspect.signature(type(sched)._snapshot_matched_at).parameters
    )
    base = [rng.randrange(256) for _ in range(200)]
    reqs = []
    for i in range(rng.randint(1, 3)):
        prompt_len = rng.randint(10, 130)
        shared = rng.choice([0, prompt_len, rng.randint(0, prompt_len)])
        tokens = base[:shared] + [rng.randrange(256) for _ in range(200)]
        decode = rng.choice([0, 0, rng.randint(1, 24)])
        total = prompt_len + decode
        request = SimpleNamespace(
            request_id=f"r{i}",
            num_prompt_tokens=prompt_len,
            block_hashes=_chain_hashes(tokens[: total + HBS]),
            shared_prefix_boundary=0,
        )
        reqs.append(
            SimpleNamespace(
                request=request,
                total=total,
                status="waiting",
                computed=0,
                prefill_end=prompt_len,
                jobs=[],
                preempted=0,
            )
        )
        sched._unfinished_requests[request.request_id] = (request, ())
    job_ids = itertools.count(1000)
    churn_rng = random.Random(seed ^ 0x5EED)

    def deliver():
        for pair in gate.drain():
            gate.process(pair)
        sched._snapshot_commits.clear()
        gate.churn(churn_rng)

    def lookup(r):
        req = r.request
        prompt_top = get_reusable_prefix_length(
            req.num_prompt_tokens, lookahead, alignment_tokens=g
        )
        cap = min(prompt_top, len(req.block_hashes) * HBS) // g * g
        h = rng.choice([0, 0, rng.randrange(0, cap + 1, g)])
        gpu = rng.choice([0, 0, rng.randrange(0, cap + 1, 16) if cap >= 16 else 0])
        req.shared_prefix_boundary = rng.choice(
            [0, req.shared_prefix_boundary, rng.randint(0, req.num_prompt_tokens)]
        )
        if takes_gpu:
            sched._snapshot_matched_at(req, h, gpu)
        else:
            sched._snapshot_matched_at(req, h)
        r.computed = max(h, gpu)
        r.status = "running"

    def save(r):
        req = r.request
        chunk = rng.choice([4, 8, 16, 16, 32, 48])
        end = min(r.computed + chunk, r.total)
        if end <= r.computed:
            return
        states = sorted(coord.mamba_group_ids)
        puts = []
        if end % 16 == 0 and rng.random() < (
            0.85 if end <= req.num_prompt_tokens else 0.3
        ):
            puts += [BoundaryPut(s, 1, end) for s in states]
        tail = get_reusable_prefix_length(
            req.num_prompt_tokens, lookahead, alignment_tokens=HBS
        )
        if r.computed < tail <= end and tail % 16 and rng.random() < 0.7:
            puts += [BoundaryPut(s, 1, tail) for s in states]
            puts += [
                BoundaryPut(gid, 1, tail)
                for gid in range(len(coord.kv_cache_groups))
                if gid not in coord.mamba_group_ids
            ]
        junction = req.shared_prefix_boundary
        if states and r.computed < junction <= end and junction % 16:
            puts += [BoundaryPut(s, 1, junction) for s in states]
        job = next(job_ids)
        meta = SimpleNamespace(
            req_id=req.request_id,
            store_job_id=job,
            token_len_chunk=end,
            boundary_puts=puts,
            prefill_end_tokens=r.prefill_end,
            block_hashes=req.block_hashes,
            num_prompt_tokens=req.num_prompt_tokens,
        )
        if rng.random() < 0.1:
            req.shared_prefix_boundary = rng.randint(0, req.num_prompt_tokens)
        sched._snapshot_record_job(meta)
        r.jobs.append(job)
        r.computed = end

    def complete(r):
        job = r.jobs.pop(rng.randrange(len(r.jobs)) if rng.random() < 0.3 else 0)
        if rng.random() < 0.1:
            sched._snapshot_drop_job(job)
        sched._snapshot_job_done(job)

    def preempt(r):
        if (rec := sched._snapshot_reqs.get(r.request.request_id)) is not None:
            for job in rec.jobs:
                sched._snapshot_drop_job(job)
        r.prefill_end = max(r.request.num_prompt_tokens, r.computed)
        r.computed = 0
        r.status = "waiting"
        r.preempted += 1

    def finish(r):
        req_id = r.request.request_id
        if (rec := sched._snapshot_reqs.get(req_id)) is not None:
            rec.finished = True
            if not rec.jobs:
                sched._snapshot_commit(req_id, rec)
            sched._snapshot_maybe_retire(req_id, rec)
        r.status = "finished"

    for _ in range(60):
        live = [r for r in reqs if r.status != "finished" or r.jobs]
        if not live:
            break
        r = rng.choice(live)
        if r.status == "waiting":
            lookup(r)
        elif r.status == "finished":
            complete(r)
        else:
            x = rng.random()
            if r.jobs and x < 0.35:
                complete(r)
            elif x < 0.04 and r.preempted < 2:
                preempt(r)
            elif r.computed >= r.total or (
                r.computed >= r.request.num_prompt_tokens and x > 0.93
            ):
                finish(r)
            else:
                save(r)
        deliver()
    for r in reqs:
        if r.status != "finished":
            finish(r)
            deliver()
        while r.jobs:
            complete(r)
            deliver()
    return gate


# ---------------------------------------------------------------------------
# (c) Seeded runs of the real Scheduler, send thread and rank 0
# ---------------------------------------------------------------------------

ENGINE_SPECS = [
    ("full",),
    ("full", "mamba"),
    ("full", "sliding_window"),
    ("full", "sliding_window_large"),
    ("full", "chunked_local"),
    ("full", "mamba", "sliding_window"),
]


def _engine_kv_cache_config(specs, num_blocks):
    def spec():
        return AttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
        )

    layers = {
        "full": spec,
        "sliding_window": lambda: sliding_window_layer(spec(), 32),
        "sliding_window_large": lambda: sliding_window_layer(spec(), 64),
        "chunked_local": lambda: chunked_local_layer(spec(), 64),
        "mamba": lambda: mamba_layer(
            block_size=16,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            enable_prefix_caching=True,
        ),
    }
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group([f"layer{i}"], layers[s]()) for i, s in enumerate(specs)
        ],
    )


def run_engine(seed, mode="gate"):
    rng = random.Random(seed)
    specs = ENGINE_SPECS[seed % len(ENGINE_SPECS)]
    lookahead = rng.choice([0, 2])
    prefix_caching = rng.random() < 0.75
    extra = {
        "load_async": False,
        "save_decode_cache": rng.random() < 0.4,
    }
    kv_unit = rng.choice([None, 16, 48])
    if kv_unit is not None:
        extra["prefix_index_kv_unit_tokens"] = kv_unit
    retention = rng.choice([None, 0])
    max_entries = rng.choice([8, 16, 32, 2048])
    guard = rng.random() < 0.5
    num_blocks = rng.choice([30, 60, 60])
    config = _engine_config(enable_prefix_index=True, **extra)
    config.cache_config.enable_prefix_caching = prefix_caching
    if lookahead:
        set_mtp_config(config, lookahead)
    kv_cache_config = _engine_kv_cache_config(specs, num_blocks)
    kv_cache_config.prefix_cache_retention_interval = retention
    block_size, hash_block_size = resolve_kv_cache_block_sizes(kv_cache_config, config)
    kv_cache_config.hash_block_size = hash_block_size
    kv_cache_config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        kv_cache_config, config, block_size, hash_block_size
    )
    client = _WorkerLookupClient()
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "scheduler.LookupKeyClient",
        return_value=client,
    ):
        scheduler = create_scheduler(
            config, num_blocks=num_blocks, kv_cache_config=kv_cache_config
        )
    connector = scheduler.connector.connector_scheduler
    coord = connector._store_coord
    layout = connector._snapshot_layout
    unit = getattr(connector, "_snapshot_unit", None) or layout.node_unit
    gate = Gate(connector, layout, unit, mode)
    dbs = [
        _worker_rank_local_db(
            KeyMetadata("test-model", 0, 0, 0, (0, 1), group_id=gid),
            16,
            16,
            buffers=(gid,),
        )
        for gid in range(len(coord.kv_cache_groups))
    ]
    data: dict = {}
    sides = ["new", "ref"] if mode == "gate" else [mode]
    thread = None
    for side in sides:
        store = GateStore(data, max_node_entries=max_entries, kind_guard=guard)
        worker = _rank0(store, coord, dbs, hash_block_size)
        gate.workers[side] = worker
        gate.indexes[side] = _attach(worker, layout, max_entries)
        if thread is None:
            thread = _make_store_sending_thread(store, coord=coord, token_databases=dbs)
    client.worker = gate.workers[sides[0]]
    init_none_hash(sha256)
    shared = [rng.randrange(1, 1000) for _ in range(200)]
    prompts = []
    for _ in range(rng.randint(2, 5)):
        n = rng.randint(20, 200)
        s = rng.choice([0, n, rng.randint(0, n)])
        prompts.append(shared[:s] + [rng.randrange(1, 1000) for _ in range(n - s)])
    queue = []
    for i, tokens in enumerate(prompts):
        params = SamplingParams(max_tokens=rng.randint(1, 24))
        params.update_from_generation_config({}, EOS_TOKEN_ID)
        queue.append(
            Request(
                request_id=f"r{i}",
                prompt_token_ids=tokens,
                sampling_params=params,
                pooling_params=None,
                block_hasher=get_request_block_hasher(16, sha256, lookahead),
            )
        )
    concurrent = rng.random() < 0.5
    churn_rng = random.Random(seed ^ 0x5EED)
    for _ in range(200):
        if queue and (concurrent or not scheduler.requests):
            if not concurrent and rng.random() < 0.4 and len(queue) < len(prompts):
                # Fails while a save job pins blocks; then the cache stays.
                scheduler.reset_prefix_cache()
            scheduler.add_request(queue.pop(0))
        output = scheduler.schedule()
        meta = output.kv_connector_metadata
        assert isinstance(meta, MooncakeStoreConnectorMetadata)
        failed = set()
        for req_meta in meta.requests:
            if not req_meta.can_save:
                continue
            if rng.random() < 0.05:
                failed.add(req_meta.store_job_id)
                continue
            _run_store_req(thread, req_meta)
        pairs = gate.drain()
        assert [p.new for p in pairs if p.new is not None] == meta.snapshot_commits
        for pair in pairs:
            gate.process(pair)
        gate.churn(churn_rng, evict=0.05, tails=0.05)
        for key in sorted(data):
            if churn_rng.random() < 0.004:
                del data[key]
        running = [scheduler.requests[r] for r in output.num_scheduled_tokens]
        engine_outputs = scheduler.update_from_output(
            output,
            create_model_runner_output(
                running,
                kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                    completed_saves={m.store_job_id: 1 for m in meta.requests},
                    failed_saves=failed,
                ),
            ),
        )
        del engine_outputs
        if not scheduler.has_requests() and not queue:
            break
    return gate


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _report(gates, label):
    diffs = collections.Counter()
    seen = collections.Counter()
    examples = collections.defaultdict(list)
    unexpected = []
    for gate in gates:
        diffs += gate.diffs
        seen += gate.seen
        for k, v in gate.examples.items():
            examples[k] += v[: 5 - len(examples[k])]
        unexpected += gate.unexpected
    print(f"\n[{label}] #44 stream: {dict(sorted(seen.items()))}")
    print(f"[{label}] differences: {dict(sorted(diffs.items()))}")
    for k, v in sorted(examples.items()):
        print(f"[{label}] {k} examples (req, h, hit, dropped): {v}")
    return unexpected


def test_scheduler_sequences_commit_as_44_does():
    """300 seeded request sequences over state and kv_prefix layouts (Mamba,
    sliding windows with and without the MTP tail, chunked local, sub-block
    chunks, Store TP chunks), with chunked saves, decode states, partial
    tails, failed saves, preemption and re-lookup, finish with jobs in
    flight, junctions above and below the hit, small node entry caps, and
    node, tail and object losses."""
    gates = [run_sched_sequence(seed) for seed in range(300)]
    unexpected = _report(gates, "sequences")
    assert not unexpected, "\n".join(unexpected[:20])


def test_engine_runs_commit_as_44_does():
    """40 seeded runs of the real Scheduler, send thread and rank 0 over full,
    Mamba, sliding-window and chunked-local models, MTP lookahead, node
    units, retention, prefix caching on and off, shared prefixes, HBM cache
    resets and concurrent requests, with failed saves and store losses."""
    gates = [run_engine(seed) for seed in range(40)]
    unexpected = _report(gates, "engine")
    assert not unexpected, "\n".join(unexpected[:20])


@pytest.mark.parametrize("dcp", [1, 2])
@pytest.mark.parametrize("config", SCHED_CONFIGS, ids=[c[0] for c in SCHED_CONFIGS])
def test_core_masks_are_44s(config, dcp):
    """The hit search and the load, store and lookup masks core computes for
    the coordinator are #44's, on random lengths, starts, prompt ends and
    store holes, with DCP-sharded block sizes and the SWA MTP tail."""
    rng = random.Random(f"{config[0]}-{dcp}")
    for _ in range(4):
        sched, _gate, coord, _layout = _sched_setup(rng, config, "none", 2048, False)
        if dcp > 1:
            groups = [
                dataclasses.replace(g, dcp_sharded=True) for g in coord.kv_cache_groups
            ]
            coord = type(coord)(
                [
                    dataclasses.replace(g, block_size=resolve_dcp_kv_block_size(g, dcp))
                    for g in groups
                ],
                16 * dcp,
                HBS,
                retention_interval=coord.retention_interval,
                enable_partial_hash_hits=coord.enable_partial_hash_hits,
                num_hash_lookahead_tokens=coord.num_hash_lookahead_tokens,
            )
        g = coord.hit_alignment_tokens
        hashes = [rng.randbytes(32) for _ in range(512 // HBS)]
        for _ in range(25):
            m = rng.randrange(0, 512 // g + 1) * g
            start = rng.randrange(0, m + 1)
            prompt = rng.choice([None, rng.randrange(1, 513)])
            assert coord.store_mask(m, start, prompt) == ref44.store_mask(
                coord, m, start, prompt
            )
            assert coord.lookup_mask(m) == ref44.lookup_mask(coord, m)
            assert coord.load_mask(hashes, m) == ref44.load_mask(coord, hashes, m)
            exists = {
                (gid, h)
                for gid in range(len(coord.kv_cache_groups))
                for h in hashes
                if rng.random() < 0.95
            }
            pool = ExternalCachedBlockPool(HBS, exists)
            limit = rng.randrange(0, 513)
            assert coord.find_longest_cache_hit(
                hashes, limit, pool
            ) == ref44.find_longest_cache_hit(coord, hashes, limit, pool)


def _drift_sequences():
    return range(40)


def _stream_digest(mode):
    digest = hashlib.sha256()
    for seed in _drift_sequences():
        gate = run_sched_sequence(seed, mode, guard=False)
        digest.update(gate.digest.digest())
    return digest.hexdigest()


def test_reference_has_not_drifted():
    """The oracle still produces #44's stream: its digest over seeded
    sequences was recorded from the connector at 17efcf8ace, and it commits
    the chains the existing snapshot tests assert."""
    assert _stream_digest("ref") == REF44_DIGEST

    def chains(**kwargs):
        captured = []

        def install(scheduler):
            connector = scheduler.connector.connector_scheduler
            layout = connector._snapshot_layout
            unit = getattr(connector, "_snapshot_unit", None) or layout.node_unit
            gate = Gate(connector, layout, unit, mode="none")
            captured.append(gate)

        _engine_run(True, on_scheduler=install, **kwargs)
        return [
            (p.req_id, p.ref.parent, p.ref.positions)
            for p in captured[0].pairs
            if p.ref is not None
        ]

    assert chains(prompts=[list(range(70))], lookahead=0) == [
        ("r0", 0, [32]),
        ("r0", 32, [64]),
    ]
    assert chains(
        prompts=[[7] * 40 + [50] * 30, [7] * 40 + [60] * 30], lookahead=0
    ) == [("r0", 0, [32]), ("r0", 32, [64]), ("r1", 0, [64])]
    assert chains(
        prompts=[list(range(40))],
        lookahead=0,
        specs=("full",),
        max_tokens=60,
        prefix_index_kv_unit_tokens=64,
        save_decode_cache=True,
    ) == [("r0", 0, [32]), ("r0", 32, [64]), ("r0", 64, [96])]
    for prompt_len, positions in [(150, [144]), (70, [16, 32, 48, 64])]:
        got = chains(
            prompts=[list(range(prompt_len))],
            lookahead=0,
            specs=("full", "sliding_window_large"),
            retention_interval=0,
            max_tokens=8,
        )
        assert [p for _, _, chain in got for p in chain] == positions
