# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot mode of MooncakeStoreConnector (`VLLM_MOONCAKE_STORE_SNAPSHOT=1`).

The `real_store` tests need a Mooncake master with the snapshot API at
`VLLM_TEST_MC_SNAP_MASTER=host:port` and its Python package on `PYTHONPATH`.
"""

import collections
import os
import time
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    mamba_layer,
)
from tests.v1.kv_connector.unit.test_mooncake_store_scheduler import (
    _make_bare_scheduler,
)
from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _make_partial_tail_send_thread,
    _make_store_sending_thread,
    _run_store_req,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    ChunkedTokenDatabase,
    MooncakeStoreWorkerMetadata,
    RequestTracker,
    SnapshotCommit,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
    MooncakeLookupResult,
    MooncakeStoreWorker,
)
from vllm.v1.core.sched.output import KVConnectorBlockState
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

# ---------------------------------------------------------------------------
# Scheduler: commits follow the normal save jobs
# ---------------------------------------------------------------------------

TABLES = ([1, 2, 3, 4, 5], [0, 7, 8, 9, 10])
FULL_TABLES = ([1, 2, 3, 4, 5],)


@pytest.fixture(autouse=True)
def _commit_every_position(monkeypatch):
    monkeypatch.setenv("VLLM_MC_SNAP_COMMIT_EVERY_CHUNK", "1")


def _scheduler(*, snapshot=True, hit=0, full_attention=False, kv_unit=2048):
    """A 70-token prompt hashed in 16-token blocks."""
    scheduler = _make_bare_scheduler()
    scheduler.load_async = True
    scheduler._store_group_ids = (0, 1)
    if full_attention:
        scheduler._store_group_ids = (0,)
        scheduler._boundary_state_group_ids = frozenset()
        attention = scheduler._store_coord.kv_cache_groups[0]
        scheduler._store_coord = MooncakeStoreCoordinator([attention], 16, 16)
    if snapshot:
        scheduler._init_snapshot_mode(
            SimpleNamespace(cache_hit_alignment_tokens=None), kv_unit
        )
    request = SimpleNamespace(
        request_id="req-0",
        num_tokens=70,
        num_prompt_tokens=70,
        num_preemptions=0,
        block_hashes=[bytes([i + 1]) * 32 for i in range(4)],
        all_token_ids=list(range(70)),
    )
    scheduler._unfinished_requests["req-0"] = (request, ())
    scheduler._request_trackers["req-0"] = RequestTracker(
        "req-0", 0, ([], []), prefill_end_tokens=70
    )
    if snapshot:
        scheduler.client = MagicMock()
        scheduler.client.lookup.return_value = MooncakeLookupResult(hit)
        scheduler.get_num_new_matched_tokens(request, 0)
    return scheduler


def _step(
    scheduler,
    computed=0,
    scheduled=0,
    offers=(),
    tables=TABLES,
    done=False,
    preempted=False,
):
    req_ids = ["req-0"] if scheduled else []
    output = SimpleNamespace(
        finished_req_ids={"req-0"} if done else set(),
        preempted_req_ids={"req-0"} if preempted else set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=req_ids,
            new_block_ids=[None] * len(req_ids),
            num_computed_tokens=[computed] * len(req_ids),
        ),
        num_scheduled_tokens={"req-0": scheduled} if scheduled else {},
        kv_connector_block_state=KVConnectorBlockState(
            req_ids={"req-0"},
            resolve_block_ids={"req-0": tables}.__getitem__,
            boundary_state_offloads={"req-0": list(offers)} if offers else {},
        ),
    )
    return scheduler.build_connector_meta(output)


def _done(scheduler, meta, num_workers=1):
    for job in meta.requests:
        scheduler.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                    completed_saves={job.store_job_id: num_workers}
                )
            )
        )


def _chains(meta):
    return [(c.parent, c.positions) for c in meta.snapshot_commits]


def _prefill(scheduler, tables=TABLES):
    """Two chunks, each ending at a state the core offers (32, then 64)."""
    first = _step(scheduler, 0, 32, offers=[(1, 7, 32)], tables=tables)
    _done(scheduler, first)
    second = _step(scheduler, 32, 38, offers=[(1, 9, 64)], tables=tables)
    _done(scheduler, second)
    return first, second


@pytest.mark.parametrize("every_position", [True, False])
def test_hybrid_commits_the_stored_states(monkeypatch, every_position):
    """Each stored chunk-end state is committed once its job finished on every
    rank, or only the deepest one once the prompt is stored."""
    monkeypatch.setenv("VLLM_MC_SNAP_COMMIT_EVERY_CHUNK", str(int(every_position)))
    scheduler = _scheduler()
    first = _step(scheduler, 0, 32, offers=[(1, 7, 32)])
    assert not _step(scheduler).snapshot_commits
    _done(scheduler, first)
    second = _step(scheduler, 32, 38, offers=[(1, 9, 64)])
    assert _chains(second) == ([(0, [32])] if every_position else [])
    _done(scheduler, second)
    last = _step(scheduler, done=True)
    assert _chains(last) == ([(32, [64])] if every_position else [(0, [64])])
    stats = scheduler._snapshot_stats
    assert stats["missed_positions"] == (0 if every_position else 1)
    assert not scheduler._snapshot_reqs and not scheduler.has_pending_push_work()


def test_commit_waits_for_every_rank():
    scheduler = _scheduler()
    scheduler._num_workers = 2
    meta = _step(scheduler, 0, 32, offers=[(1, 7, 32)])
    _done(scheduler, meta)
    assert not _step(scheduler).snapshot_commits
    _done(scheduler, meta)
    assert _chains(_step(scheduler)) == [(0, [32])]


def test_preemption_drops_the_queued_jobs_credit():
    """Workers drop a preempted request's queued puts but still report the
    jobs done, so those jobs must not make a position resumable."""
    scheduler = _scheduler()
    request, _ = scheduler._unfinished_requests["req-0"]
    meta = _step(scheduler, 0, 32, offers=[(1, 7, 32)])
    request.status = RequestStatus.PREEMPTED
    _step(scheduler, preempted=True)
    _done(scheduler, meta)
    assert not _step(scheduler, done=True).snapshot_commits
    assert not scheduler._snapshot_reqs


@pytest.mark.parametrize("job_in_flight", [True, False])
def test_finish_retires_the_request_after_its_jobs(job_in_flight):
    """A request that finishes (or is aborted) before or during its first job
    commits what that job stored once it is done, and leaves no record."""
    scheduler = _scheduler()
    meta = _step(scheduler, 0, 32, offers=[(1, 7, 32)]) if job_in_flight else None
    assert not _step(scheduler, done=True).snapshot_commits
    if meta is not None:
        assert scheduler._snapshot_reqs
        _done(scheduler, meta)
        assert _chains(_step(scheduler)) == [(0, [32])]
    assert not scheduler._snapshot_reqs and not scheduler._snapshot_jobs


def test_chain_starts_at_the_store_hit():
    scheduler = _scheduler(hit=32)
    _prefill(scheduler)
    commits = scheduler._snapshot_stats["commit_positions"]
    assert commits == 1 and scheduler._snapshot_reqs["req-0"].parent == 64


def test_full_attention_commits_units_and_the_prompt_end():
    scheduler = _scheduler(full_attention=True, kv_unit=48)
    first = _step(scheduler, 0, 40, tables=FULL_TABLES)
    _done(scheduler, first)
    second = _step(scheduler, 40, 30, tables=FULL_TABLES)
    assert not second.snapshot_commits
    _done(scheduler, second)
    assert _chains(_step(scheduler)) == [(0, [48, 64])]


def test_full_attention_prompt_shorter_than_a_unit():
    scheduler = _scheduler(full_attention=True, kv_unit=128)
    first = _step(scheduler, 0, 40, tables=FULL_TABLES)
    _done(scheduler, first)
    second = _step(scheduler, 40, 30, tables=FULL_TABLES)
    _done(scheduler, second)
    assert _chains(_step(scheduler)) == [(0, [64])]


def test_block_floored_junction_is_committed():
    scheduler = _scheduler()
    scheduler._snapshot_reqs["req-0"].junction = 32
    _prefill(scheduler)
    assert scheduler._snapshot_stats["junction_commits"] == 1


def test_sub_block_state_stays_in_hbm():
    """A state the core offers off the block grid (an exact shared-prefix
    junction) has no stored KV ending there: no node, and not missed."""
    scheduler = _scheduler()
    scheduler._snapshot_granularity = 8
    meta = _step(scheduler, 0, 40, offers=[(1, 8, 40)])
    assert meta.requests[0].boundary_puts[-1].num_tokens == 40
    _done(scheduler, meta)
    _done(scheduler, _step(scheduler, 40, 30, offers=[(1, 9, 64)]))
    assert _chains(_step(scheduler, done=True)) == [(0, [64])]
    assert scheduler._snapshot_stats["missed_positions"] == 0


def _replay(snapshot):
    """Run one request's trace, recording the pool's pins and frees and the
    save jobs."""
    scheduler = _scheduler(snapshot=snapshot)
    pool = scheduler._gpu_block_pool
    calls = []
    touch, free = pool.touch, pool.free_blocks

    def record_touch(blocks):
        blocks = list(blocks)
        calls.append(("touch", [b.block_id for b in blocks]))
        return touch(blocks)

    def record_free(blocks):
        blocks = list(blocks)
        calls.append(("free", [b.block_id for b in blocks]))
        return free(blocks)

    pool.touch, pool.free_blocks = record_touch, record_free
    metas = [*_prefill(scheduler), _step(scheduler, done=True)]
    jobs = [
        (m.req_id, m.store_job_id, m.token_len_chunk, m.block_ids, m.boundary_puts)
        for meta in metas
        for m in meta.requests
    ]
    return calls, jobs, metas


def test_snapshot_mode_keeps_the_save_path():
    """Same pins, frees, save jobs and put keys as without snapshot mode; only
    the commits differ."""
    calls, jobs, metas = _replay(snapshot=False)
    snap_calls, snap_jobs, snap_metas = _replay(snapshot=True)
    assert snap_calls == calls and snap_jobs == jobs
    assert not any(getattr(m, "snapshot_commits", []) for m in metas)
    assert sum(len(m.snapshot_commits) for m in snap_metas) == 2

    def put_keys(metas):
        store = _recording_store()
        dbs = []
        for group_id in (0, 1):
            db = ChunkedTokenDatabase(
                KeyMetadata("test-model", 0, 0, 0, 0, group_id=group_id),
                chunk_size=16,
                hash_block_size=16,
            )
            db.set_kv_caches_base_addr([0x1000 * (group_id + 1)])
            db.set_block_len([256])
            dbs.append(db)
        coord = _scheduler(snapshot=False)._store_coord
        thread = _make_store_sending_thread(store, coord=coord, token_databases=dbs)
        for meta in metas:
            for req_meta in meta.requests:
                _run_store_req(thread, req_meta)
        return [
            call.args[0] for call in store.batch_put_from_multi_buffers.call_args_list
        ]

    keys = put_keys(metas)
    assert keys and put_keys(snap_metas) == keys


def test_match_counters_by_reason():
    scheduler = _scheduler()
    request = scheduler._unfinished_requests["req-0"][0]
    for preemptions in (0, 1):
        request.num_preemptions = preemptions
        scheduler.get_num_new_matched_tokens(request, 0)
    stats = scheduler._snapshot_stats
    assert (stats["match_first"], stats["match_readmission"]) == (1, 1)
    assert stats["match_preemption"] == 1


def test_step_profile_tracks_pins():
    scheduler = _scheduler()
    meta = _step(scheduler, 0, 32, offers=[(1, 7, 32)])
    assert scheduler._pinned_blocks == len(scheduler._pinned_saves[0][0])
    _done(scheduler, meta)
    assert scheduler._pinned_blocks == 0
    assert scheduler._snapshot_prof["pin_jobs"] == 1
    scheduler._snapshot_stats_logged = 0.0
    _step(scheduler)
    assert scheduler._snapshot_prof["steps"] == 0


# ---------------------------------------------------------------------------
# Worker rank 0: commit keys and lookup
# ---------------------------------------------------------------------------


def _recording_store(put_rc=256):
    store = MagicMock()
    store.objects = set()
    store.batch_is_exist.side_effect = lambda keys: [k in store.objects for k in keys]

    def put(keys, *args):
        if put_rc > 0:
            store.objects.update(keys)
        return [put_rc] * len(keys)

    store.batch_put_from_multi_buffers.side_effect = put
    return store


def _snapshot_worker(store, *, full_attention=False, ns="ns"):
    """Rank 0 over the send thread's stores: attention blocks of 4 tokens,
    Mamba blocks of 16, hash blocks of 4."""
    thread = _make_partial_tail_send_thread(store)
    groups = [
        make_kv_cache_group(
            ["attention"],
            AttentionSpec(
                block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
        )
    ]
    if not full_attention:
        mamba = mamba_layer(
            block_size=16,
            shapes=((1,),),
            dtypes=(torch.float32,),
            enable_prefix_caching=True,
        )
        groups.append(make_kv_cache_group(["mamba"], mamba))
    worker = object.__new__(MooncakeStoreWorker)
    worker.store = store
    worker.hash_block_size = 4
    worker.coord = MooncakeStoreCoordinator(groups, 16, 4)
    worker.token_dbs = thread.token_databases
    worker._lookup_key_prefixes = tuple(
        db.store_layout.lookup_key_prefixes([(0, 0, 0, 0)]) for db in worker.token_dbs
    )
    worker.snapshot_mode = True
    worker._snapshot_namespace = ns
    worker._snapshot_model_keys = (f"model-{ns}", ns)
    worker._snapshot_granularity = 4 if full_attention else 16
    worker._snapshot_resume = "kv_prefix" if full_attention else "state"
    worker._snapshot_hash_identity = {"hash_algo": "sha256", "none_hash": bytes(32)}
    worker._snapshot_stats = collections.Counter()
    worker._snapshot_stats_logged = time.monotonic()
    worker._snapshot_match_secs = []
    worker._snapshot_commit_secs = []
    worker._snapshot_build_secs = []
    worker._snapshot_delay_secs = []
    return worker


def _hashes(n=12):
    return [uuid.uuid4().bytes * 2 for _ in range(n)]


def test_commit_names_the_stored_kv_and_states():
    store = MagicMock()
    store.snapshot_commit_batch.return_value = [0, 0]
    worker = _snapshot_worker(store)
    hashes = _hashes()
    worker._commit_snapshots(
        [SnapshotCommit("req-a", 16, [32, 48], hashes[:12], time.time())]
    )
    (nodes,) = store.snapshot_commit_batch.call_args.args

    def node_id(n):
        return "ns/" + hashes[n // 4 - 1].hex()

    def kv_keys(*ends):
        return [k for p in ends for k in worker._snapshot_keys(0, p, hashes)]

    assert [(n["id"], n["parent"], n["position"]) for n in nodes] == [
        (node_id(32), node_id(16), 32),
        (node_id(48), node_id(32), 48),
    ]
    assert [n["keys"] for n in nodes] == [
        kv_keys(20, 24, 28, 32),
        kv_keys(36, 40, 44, 48),
    ]
    assert [n["state_keys"] for n in nodes] == [
        worker._snapshot_keys(1, 32, hashes),
        worker._snapshot_keys(1, 48, hashes),
    ]
    assert len(worker._snapshot_delay_secs) == 2


def test_full_attention_nodes_split_one_mask():
    """kv_prefix nodes take their blocks from one mask of the whole chain and
    alias the granularity positions inside them."""
    store = MagicMock()
    store.snapshot_commit_batch.return_value = [0, 0]
    worker = _snapshot_worker(store, full_attention=True)
    worker._snapshot_granularity = 16
    hashes = _hashes()
    with patch.object(
        worker.coord, "snapshot_kv_blocks", wraps=worker.coord.snapshot_kv_blocks
    ) as masks:
        worker._commit_snapshots([SnapshotCommit("req-a", 0, [32, 48], hashes)])
    assert masks.call_count == 1
    (nodes,) = store.snapshot_commit_batch.call_args.args
    assert [len(n["keys"]) for n in nodes] == [8, 4]
    assert [len(n["aliases"]) for n in nodes] == [1, 0]
    assert all(not n["state_keys"] for n in nodes)


@pytest.mark.parametrize("error", [0, -600, -1801, -1803])
def test_lookup_answers_from_snapshot_match(error):
    """An error is a miss (the lookup also refreshes the hit for eviction);
    an unknown model key (a restarted master) makes
    the worker register its namespace again."""
    store = MagicMock()
    store.snapshot_match.return_value = {"error": error, "m_tokens": 16}
    worker = _snapshot_worker(store)
    hit = worker._snapshot_lookup(40, [b"h" * 32] * 8).hit_length
    assert hit == (16 if error == 0 else 0)
    assert store.snapshot_match.call_args.args[:2] == ("ns", b"h" * 32 * 8)
    assert store.snapshot_match.call_args.kwargs["touch"]
    assert store.snapshot_register.call_count == (2 if error == -1801 else 0)


def test_latencies_are_logged_per_minute():
    store = MagicMock()
    store.snapshot_match.return_value = {"error": 0, "m_tokens": 16}
    store.snapshot_commit_batch.return_value = [0]
    worker = _snapshot_worker(store)
    worker._snapshot_lookup(40, [b"h" * 32] * 8)
    worker._commit_snapshots([SnapshotCommit("req-a", 0, [16], _hashes(), 1.0)])
    worker._snapshot_stats_logged = 0.0
    worker._maybe_log_snapshot_stats()
    assert worker._snapshot_match_secs == worker._snapshot_delay_secs == []


# ---------------------------------------------------------------------------
# Real Mooncake master
# ---------------------------------------------------------------------------


@pytest.fixture
def real_store():
    master = os.environ.get("VLLM_TEST_MC_SNAP_MASTER")
    if not master:
        pytest.skip("VLLM_TEST_MC_SNAP_MASTER not set")
    store_mod = pytest.importorskip("mooncake.store")
    store = store_mod.MooncakeDistributedStore()
    rc = store.setup("127.0.0.1", "P2PHANDSHAKE", 64 << 20, 16 << 20, "tcp", "", master)
    assert rc == 0
    yield store
    store.close()


def _store_positions(worker, hashes, positions, skip=()):
    """Put what the save jobs would: KV up to the last position, and the
    states at each position."""
    ends = range(4, positions[-1] + 1, 4)
    keys = [k for n in ends for k in worker._snapshot_keys(0, n, hashes)]
    if worker._snapshot_resume == "state":
        keys += [k for p in positions for k in worker._snapshot_keys(1, p, hashes)]
    for key in keys:
        if key not in skip:
            assert worker.store.put(key, b"x" * 1024) == 0


def _real_worker(real_store, **kwargs):
    worker = _snapshot_worker(real_store, ns=uuid.uuid4().hex[:8], **kwargs)
    worker._register_snapshot_namespace()
    return worker


def test_real_master_commit_and_match(real_store):
    """A chain resumes at each node; a commit naming a missing key leaves no
    snapshot."""
    worker = _real_worker(real_store)
    hashes = _hashes(8)

    def lookup(hashes=hashes):
        return worker._snapshot_lookup(40, hashes).hit_length

    assert lookup() == 0
    _store_positions(worker, hashes, [16])
    worker._commit_snapshots([SnapshotCommit("r", 0, [16], hashes)])
    assert lookup() == 16
    missing = worker._snapshot_keys(0, 20, hashes)[0]
    _store_positions(worker, hashes, [32], skip={missing})
    worker._commit_snapshots([SnapshotCommit("r", 16, [32], hashes)])
    assert lookup() == 16 and worker._snapshot_stats["failed_positions"] == 1
    _store_positions(worker, hashes, [32])
    worker._commit_snapshots([SnapshotCommit("r", 16, [32], hashes)])
    assert lookup() == 32
    assert lookup(hashes[:5] + _hashes(3)) == 16


@pytest.mark.parametrize("positions", [[32], [16, 32]])
def test_real_master_full_attention_resumes_inside_a_snapshot(real_store, positions):
    worker = _real_worker(real_store, full_attention=True)
    worker_mod = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker"
    with patch(f"{worker_mod}.logger") as log:
        worker._register_snapshot_namespace()  # as after a master restart
    log.error.assert_not_called()
    hashes = _hashes(8)
    _store_positions(worker, hashes, positions)
    worker._commit_snapshots([SnapshotCommit("r", 0, positions, hashes)])
    other = hashes[:5] + _hashes(3)
    assert worker._snapshot_lookup(33, hashes).hit_length == 32
    assert worker._snapshot_lookup(33, other).hit_length == 20
