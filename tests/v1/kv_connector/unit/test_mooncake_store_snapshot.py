# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot mode of MooncakeStoreConnector (`VLLM_MOONCAKE_STORE_SNAPSHOT=1`),
against an in-memory fake of the Mooncake snapshot-tree API."""

import subprocess
import sys
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.v1.kv_connector.unit.test_mooncake_store_scheduler import (
    _make_bare_scheduler,
)
from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _make_partial_tail_send_thread,
    _run_store_req,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    snapshot_matcher as matcher,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    BoundaryPut,
    MooncakeLookupResult,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    ReqMeta,
    RequestTracker,
    SnapshotPutReport,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (
    _SnapshotState,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.snapshot import (
    ProbeTiming,
    SnapshotCommitPlan,
    SnapshotCommitResult,
    SnapshotLayout,
    SnapshotLookupInfo,
    engine_none_hash,
    format_request_record,
    register_snapshot_namespace,
    run_snapshot_commit,
    snapshot_layout,
    snapshot_model_key,
)
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import KVConnectorBlockState
from vllm.v1.outputs import KVConnectorOutput

NS = "ns"
PARENT_MISSING = -1800
KEY_MISSING = -704


class FakeSnapshotStore:
    """In-memory Mooncake objects plus the snapshot-tree API contract."""

    def __init__(self) -> None:
        self.objects: set[str] = set()
        # id -> (parent, keys, state_keys or None)
        self.nodes: dict[str, tuple[str, list[str], list[str] | None]] = {}
        self.commits: list[tuple[str, str, list[str], list[str]]] = []
        self.lookups: list[list[str]] = []
        self.removed: list[str] = []
        # kv_prefix aliases: alias id -> node id; per-node alias lists.
        self.aliases: dict[str, str] = {}
        self.commit_aliases: dict[str, list[str]] = {}
        self.commit_positions: dict[str, int] = {}
        self.registrations: list[tuple] = []
        self.register_rc = 0

    # Object API
    def batch_is_exist(self, keys):
        return [int(k in self.objects) for k in keys]

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, config):
        self.objects.update(keys)
        return [sum(s) for s in sizes]

    def batch_remove(self, keys, force=False):
        self.removed.extend(keys)
        out = []
        for k in keys:
            out.append(0 if k in self.objects else -704)
            self.objects.discard(k)
        return out

    # Snapshot API
    def snapshot_commit(
        self, id, parent, keys, state_keys, meta="", aliases=(), position=0
    ):
        self.commits.append((id, parent, list(keys), list(state_keys)))
        if aliases:
            self.commit_aliases[id] = list(aliases)
        self.commit_positions[id] = position
        parent = (
            self.aliases.get(parent, parent) if parent not in self.nodes else parent
        )
        node = self.nodes.get(id)
        if node is not None:
            if node[2] is None:
                if any(k not in self.objects for k in state_keys):
                    return KEY_MISSING
                self.nodes[id] = (node[0], node[1], list(state_keys))
            return 0
        if parent and parent not in self.nodes:
            return PARENT_MISSING
        if any(k not in self.objects for k in [*keys, *state_keys]):
            return KEY_MISSING
        self.nodes[id] = (parent, list(keys), list(state_keys))
        for alias in aliases:
            self.aliases.setdefault(alias, id)
        return 0

    def _loadable(self, node_id: str) -> bool:
        parent, keys, state = self.nodes[node_id]
        if state is None or any(k not in self.objects for k in state):
            return False
        while True:
            if any(k not in self.objects for k in keys):
                return False
            if not parent:
                return True
            parent, keys, _ = self.nodes[parent]

    def snapshot_lookup(self, ids):
        self.lookups.append(list(ids))
        out = []
        for node_id in ids:
            node_id = self.aliases.get(node_id, node_id)
            if node_id not in self.nodes:
                out.append(0)
            else:
                out.append(2 if self._loadable(node_id) else 1)
        return out

    def snapshot_remove(self, ids):
        return [0 if self.nodes.pop(i, None) else -704 for i in ids]

    def snapshot_get(self, node_id):
        return self.nodes.get(node_id)

    def snapshot_stats(self):
        return {"nodes": len(self.nodes)}

    def snapshot_register(
        self,
        model_key,
        namespace,
        granularity,
        hash_block_size,
        lookahead,
        resume,
        *,
        hash_algo,
        none_hash,
        key_prefixes=(),
    ):
        self.registrations.append(
            (
                model_key,
                namespace,
                granularity,
                hash_block_size,
                lookahead,
                resume,
                hash_algo,
                none_hash,
                list(key_prefixes),
            )
        )
        return self.register_rc

    def drop_state(self, node_id: str) -> None:
        parent, keys, _ = self.nodes[node_id]
        self.nodes[node_id] = (parent, keys, None)


def _hashes(n: int) -> list[bytes]:
    return [bytes([i + 1]) * 4 for i in range(n)]


def _key(group_id: int, num_tokens: int, hashes, hash_block_size=16) -> list[str]:
    return [f"g{group_id}@{hashes[num_tokens // hash_block_size - 1].hex()}"]


def _expander(hash_block_size: int = 16):
    def expand(group_id, num_tokens, hashes):
        return _key(group_id, num_tokens, hashes, hash_block_size)

    return expand


# ----------------------------------------------------------------------------
# Matcher
# ----------------------------------------------------------------------------


def test_matcher_candidates_deepest_first_and_last_token_recomputed():
    hs = _hashes(5)
    cands = matcher.candidates(hs, 16, 32, NS, num_tokens=80)
    # 80 tokens: the last token is recomputed, so 64 is the deepest.
    assert [p for p, _ in cands] == [64, 32]
    assert cands[0][1] == f"{NS}/{hs[3].hex()}"
    assert matcher.candidates(hs, 16, 16, NS, num_tokens=81)[0][0] == 80


def test_lookup_picks_deepest_loadable_and_ignores_kv_only():
    store = FakeSnapshotStore()
    hs = _hashes(4)
    cands = matcher.candidates(hs, 16, 16, NS, num_tokens=65)
    store.objects.update(["a", "s16", "s48"])
    store.nodes[cands[3][1]] = ("", ["a"], ["s16"])  # 16: loadable
    store.nodes[cands[2][1]] = (cands[3][1], [], ["s32-missing"])  # 32: state gone
    store.nodes[cands[1][1]] = (cands[3][1], [], None)  # 48: KV-only
    m, checked = matcher.find_deepest(store, cands)
    assert (m, checked) == (16, 4)
    assert store.lookups == [[cid for _, cid in cands]]


def test_matcher_imports_standalone_without_vllm():
    path = Path(matcher.__file__)
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('m', {str(path)!r})\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "assert not any(n == 'vllm' or n.startswith('vllm.') for n in sys.modules)\n"
        "assert not any(n == 'torch' for n in sys.modules)\n"
        "print(mod.candidates([b'ab'] * 2, 2, 2, 'x', num_tokens=5)[0])\n"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    assert "(4, 'x/6162')" in out.stdout


# ----------------------------------------------------------------------------
# Rank-0 commit: parent, retry, cleanup
# ----------------------------------------------------------------------------


def _plan(m, parent_m, kv_until, **kw) -> SnapshotCommitPlan:
    return SnapshotCommitPlan(
        req_id="r",
        m=m,
        parent_m=parent_m,
        status_at_m=kw.pop("status_at_m", 0),
        kv=[(0, n) for n in range(16, kv_until + 1, 16)],
        state=[(1, m)],
        **kw,
    )


def _commit(store, plan, hs):
    return run_snapshot_commit(store, plan, hs, 16, 16, NS, _expander())


def test_commit_reports_put_to_commit_time():
    """put_to_commit_ms (last put done -> commit sent) justifies the master's
    --snapshot_pending_timeout_ms; it survives the wire to the scheduler."""
    import time

    store = FakeSnapshotStore()
    hs = _hashes(1)
    store.objects.update(_key(0, 16, hs) + _key(1, 16, hs))
    report = SnapshotPutReport(put_done_at=100.0)
    report.merge(SnapshotPutReport(put_done_at=time.time() - 0.25))
    plan = SnapshotCommitPlan.decode(
        _plan(16, 0, 16, put_done_at=report.put_done_at).encode()
    )
    result = SnapshotCommitResult.decode(_commit(store, plan, hs).encode())
    assert result.result == "ok"
    assert 250 <= result.put_to_commit_ms < 10_000
    assert _commit(store, _plan(16, 0, 16), hs).put_to_commit_ms == -1


def test_snapshot_puts_request_no_soft_pin_by_default():
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
        snapshot,
    )

    assert snapshot.SNAPSHOT_PENDING_PIN_DEFAULT_MS == 0


def test_commit_sends_only_delta_since_parent():
    store = FakeSnapshotStore()
    hs = _hashes(4)
    store.objects.update(k for n in (16, 32, 48) for k in _key(0, n, hs))
    store.objects.update(_key(1, 16, hs) + _key(1, 48, hs))
    assert _commit(store, _plan(16, 0, 16), hs).result == "ok"
    res = _commit(store, _plan(48, 16, 48), hs)
    assert res.result == "ok" and res.num_keys == 2
    node_id, parent, keys, state = store.commits[-1]
    assert parent == matcher.snapshot_id(NS, hs[0])
    assert keys == _key(0, 32, hs) + _key(0, 48, hs)
    assert state == _key(1, 48, hs)
    m, _ = matcher.find_deepest(store, matcher.candidates(hs, 16, 16, NS, 65))
    assert m == 48


def test_commit_reject_relookups_parent_once_and_retries():
    store = FakeSnapshotStore()
    hs = _hashes(4)
    store.objects.update(k for n in (16, 32) for k in _key(0, n, hs))
    store.objects.update(_key(1, 32, hs))
    # The scheduler saw a parent at 16 that the master dropped since.
    res = _commit(store, _plan(32, 16, 32), hs)
    assert res.result == "ok_retry" and res.reason == "parent_missing"
    assert res.parent_m == 0
    _, parent, keys, _ = store.commits[-1]
    assert parent == "" and keys == _key(0, 16, hs) + _key(0, 32, hs)


def test_commit_reject_twice_cleans_up_written_objects():
    store = FakeSnapshotStore()
    hs = _hashes(4)
    written = _key(0, 32, hs) + _key(1, 32, hs)
    store.objects.update(written)  # block 16 is missing: no parent covers it
    res = _commit(store, _plan(32, 16, 32, written=written), hs)
    assert res.result == "rejected"
    assert res.reason == "parent_missing+key_missing"
    assert res.removed == 2 and not store.objects
    assert not store.nodes


def test_put_failure_plan_only_cleans_up():
    store = FakeSnapshotStore()
    hs = _hashes(2)
    store.objects.update(_key(0, 16, hs))
    res = _commit(store, _plan(16, 0, 16, written=_key(0, 16, hs), commit=False), hs)
    assert res.result == "put_failed" and res.removed == 1
    assert not store.commits


def test_commit_attaches_state_to_kv_only_node():
    store = FakeSnapshotStore()
    hs = _hashes(2)
    store.objects.update(_key(0, 16, hs) + _key(1, 16, hs))
    node_id = matcher.snapshot_id(NS, hs[0])
    store.nodes[node_id] = ("", _key(0, 16, hs), None)
    res = _commit(store, _plan(16, 0, 16, status_at_m=1), hs)
    assert res.result == "ok"
    assert store.commits[-1] == (node_id, "", [], _key(1, 16, hs))
    assert store.snapshot_lookup([node_id]) == [2]


# ----------------------------------------------------------------------------
# Scheduler: plan, gating, commit after all ranks
# ----------------------------------------------------------------------------


class _SnapClient:
    def __init__(self, info: SnapshotLookupInfo | None = None) -> None:
        self.info = info
        self.commits: list[SnapshotCommitPlan] = []
        self.result = SnapshotCommitResult("ok")

    def discard(self, req_id):
        pass

    def lookup(self, req_id, num_tokens, block_hashes, non_block=False):
        info = self.info or SnapshotLookupInfo()
        return MooncakeLookupResult(info.hit, snapshot=info)

    def snapshot_probe(self, num_tokens, block_hashes, timing=None):
        future: Future = Future()
        future.set_result(self.info or SnapshotLookupInfo())
        return future

    def snapshot_commit_async(self, plan, block_hashes):
        self.commits.append(plan)
        future: Future = Future()
        future.set_result(self.result)
        return future


def _snapshot_scheduler(
    *,
    hash_block_size=16,
    granularity=16,
    num_workers=1,
    info=None,
):
    scheduler = _make_bare_scheduler(
        hash_block_size=hash_block_size,
        enable_partial_hash_hits=hash_block_size < 16,
    )
    scheduler.snapshot_mode = True
    scheduler._snap = _SnapshotState(granularity)
    scheduler._store_group_ids = (0, 1)
    scheduler._num_workers = num_workers
    scheduler.client = _SnapClient(info)
    scheduler.load_async = True
    return scheduler


def _set_state_block(scheduler, block_id: int, num_tokens: int) -> None:
    block = scheduler._gpu_block_pool.blocks[block_id]
    block.block_hash = b"state" + bytes([num_tokens])
    block.block_hash_num_tokens = num_tokens


def _add_request(scheduler, *, prompt_len, hashes, info=None):
    request = SimpleNamespace(
        num_prompt_tokens=prompt_len,
        block_hashes=hashes,
        all_token_ids=list(range(prompt_len)),
    )
    scheduler._unfinished_requests["req-0"] = (request, ())
    scheduler._unfinished_request_ids.add("req-0")
    scheduler._request_trackers["req-0"] = RequestTracker(
        req_id="req-0",
        token_len=0,
        allocated_block_ids=([], []),
        prefill_end_tokens=prompt_len,
    )
    scheduler._snapshot_on_arrival(
        SimpleNamespace(
            request_id="req-0",
            num_prompt_tokens=prompt_len,
            num_tokens=prompt_len,
            block_hashes=[],
            skip_reading_external_kv=False,
        )
    )
    if info is not None:
        scheduler._snap.records["req-0"].lookup = info


def _step(scheduler, *, computed, scheduled, tables, handoffs=()):
    output = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-0"],
            new_block_ids=[None],
            num_computed_tokens=[computed],
        ),
        num_scheduled_tokens={"req-0": scheduled},
        scheduled_spec_decode_tokens={},
        kv_connector_block_state=KVConnectorBlockState(
            req_ids={"req-0"},
            resolve_block_ids={"req-0": tables}.__getitem__,
            boundary_state_offloads={"req-0": list(handoffs)},
        ),
    )
    scheduler._request_trackers["req-0"].token_len = computed
    return scheduler.build_connector_meta(output)


def test_save_writes_only_parent_to_m_plus_one_state():
    """Prompt of 70 tokens: the snapshot is at 64; with a node at 32 it writes
    KV blocks ending at 48 and 64 plus one state, never the block past 64."""
    info = SnapshotLookupInfo(statuses={32: 1, 16: 2})
    scheduler = _snapshot_scheduler(info=info)
    _add_request(scheduler, prompt_len=70, hashes=_hashes(4), info=info)
    _set_state_block(scheduler, 9, 64)
    tables = ([1, 2, 3, 4, 5], [0, 0, 0, 9, 10])
    meta = _step(scheduler, computed=48, scheduled=22, tables=tables)

    (req_meta,) = meta.requests
    assert req_meta.snapshot_m == 64 and req_meta.can_save
    assert req_meta.token_len_chunk == 0
    assert req_meta.boundary_puts == [
        BoundaryPut(0, 3, 48),
        BoundaryPut(0, 4, 64),
        BoundaryPut(1, 9, 64),
    ]
    (job,) = scheduler._snap.jobs.values()
    assert job.plan.parent_m == 32 and job.plan.m == 64
    assert job.plan.kv == [(0, 16), (0, 32), (0, 48), (0, 64)]
    assert job.plan.state == [(1, 64)]
    # One snapshot per request: later steps plan nothing.
    meta = _step(scheduler, computed=70, scheduled=1, tables=tables)
    assert not meta.requests


def test_snapshot_mode_suppresses_normal_and_handoff_saves():
    scheduler = _snapshot_scheduler()
    _add_request(scheduler, prompt_len=70, hashes=_hashes(4))
    # No state block at 64 yet and the prompt is not done: nothing is saved,
    # although the core offered a hand-off and 32 tokens fill two blocks.
    meta = _step(
        scheduler,
        computed=0,
        scheduled=32,
        tables=([1, 2, 3, 4, 5], [0, 9]),
        handoffs=[(1, 9, 64)],
    )
    assert not meta.requests


def test_save_waits_for_state_then_falls_back_to_deepest_kept_state():
    scheduler = _snapshot_scheduler()
    _add_request(scheduler, prompt_len=70, hashes=_hashes(4))
    _set_state_block(scheduler, 8, 32)
    tables = ([1, 2, 3, 4, 5], [0, 8, 0, 0, 10])
    assert not _step(scheduler, computed=48, scheduled=16, tables=tables).requests
    meta = _step(scheduler, computed=64, scheduled=6, tables=tables)
    (req_meta,) = meta.requests
    assert req_meta.snapshot_m == 32
    assert req_meta.boundary_puts[-1] == BoundaryPut(1, 8, 32)
    assert all(put.num_tokens <= 32 for put in req_meta.boundary_puts)


def test_existing_loadable_snapshot_is_not_rewritten():
    info = SnapshotLookupInfo(hit=64, statuses={64: 2})
    scheduler = _snapshot_scheduler(info=info)
    _add_request(scheduler, prompt_len=70, hashes=_hashes(4), info=info)
    _set_state_block(scheduler, 9, 64)
    meta = _step(scheduler, computed=64, scheduled=6, tables=([1] * 5, [0, 0, 0, 9]))
    assert not meta.requests
    assert scheduler._snap.stats.no_save == {"exists": 1}


def _report(job_id, *, ok=True, written=()):
    return KVConnectorOutput(
        kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
            completed_saves={job_id: 1},
            snapshot_reports={
                job_id: SnapshotPutReport(
                    ok=ok, written=list(written), kv_written=len(written)
                )
            },
        )
    )


def _planned_job(scheduler):
    info = SnapshotLookupInfo()
    _add_request(scheduler, prompt_len=70, hashes=_hashes(4), info=info)
    _set_state_block(scheduler, 9, 64)
    _step(scheduler, computed=48, scheduled=22, tables=([1, 2, 3, 4, 5], [0, 0, 0, 9]))
    (job_id,) = scheduler._snap.jobs
    return job_id


def test_commit_only_after_all_ranks_report():
    scheduler = _snapshot_scheduler(num_workers=2)
    job_id = _planned_job(scheduler)
    scheduler.update_connector_output(_report(job_id, written=["k0"]))
    assert not scheduler.client.commits
    scheduler.update_connector_output(_report(job_id, written=["k1"]))
    (plan,) = scheduler.client.commits
    assert plan.commit and plan.written == ["k0", "k1"]
    assert plan.m == 64 and plan.parent_m == 0
    assert not scheduler._snap.jobs and not scheduler._pinned_saves


def test_failed_rank_skips_commit_and_cleans_up():
    scheduler = _snapshot_scheduler(num_workers=2)
    job_id = _planned_job(scheduler)
    scheduler.update_connector_output(_report(job_id, written=["k0"]))
    scheduler.update_connector_output(_report(job_id, ok=False))
    (plan,) = scheduler.client.commits
    assert not plan.commit and plan.written == ["k0"]
    assert scheduler._snap.stats.counters["put_failed"] == 1


def test_lookup_hit_loads_from_local_hit_to_snapshot():
    info = SnapshotLookupInfo(hit=48, statuses={48: 2, 32: 1}, ids_checked=4)
    scheduler = _snapshot_scheduler(info=info)
    request = SimpleNamespace(
        request_id="req-0",
        num_tokens=70,
        num_prompt_tokens=70,
        block_hashes=_hashes(4),
        skip_reading_external_kv=False,
    )
    scheduler._snap.probe = True
    scheduler._snapshot_on_arrival(request)
    assert scheduler.get_num_new_matched_tokens(request, 16) == (32, True)
    spec = scheduler.load_specs["req-0"]
    assert (spec.vllm_cached_tokens, spec.kvpool_cached_tokens) == (16, 48)
    rec = scheduler._snap.records["req-0"]
    assert (rec.local_hit, rec.used_hit, rec.sidecar_hit) == (16, 48, 48)
    assert scheduler._snap.stats.counters["sidecar_match"] == 1
    # A re-poll that returns the same cached result is not a second lookup.
    result = MooncakeLookupResult(48, snapshot=info)
    scheduler.client.lookup = lambda *a, **k: result
    scheduler.get_num_new_matched_tokens(request, 16)
    scheduler.get_num_new_matched_tokens(request, 16)
    assert scheduler._snap.stats.counters["lookups"] == 2


def _probe_future(kind: str) -> Future | None:
    if kind == "dropped":
        return None
    future: Future = Future()
    if kind == "ok":
        future.set_result(SnapshotLookupInfo(hit=32, statuses={32: 2}))
    elif kind == "timeout":
        future.set_exception(TimeoutError("Mooncake snapshot RPC timed out"))
    elif kind == "zmq_error":
        future.set_exception(RuntimeError("socket closed"))
    elif kind == "master_error":
        future.set_result(SnapshotLookupInfo(error=True))
    return future  # "pending": never completes before the lookup


@pytest.mark.parametrize(
    "kind,outcome,counter",
    [
        ("ok", "ok", "probe_ok"),
        ("timeout", "timeout", "probe_timeout"),
        ("zmq_error", "rpc_error", "probe_rpc_error"),
        ("master_error", "rpc_error", "probe_rpc_error"),
        ("pending", "not_done_at_lookup", "probe_not_done_at_lookup"),
        ("dropped", "dropped", "probe_dropped"),
    ],
)
def test_arrival_probe_outcome_is_split_by_cause(kind, outcome, counter):
    """An unanswered probe says why: timed out, failed, dropped, or simply not
    finished when the engine's own lookup arrived."""
    info = SnapshotLookupInfo(hit=32, statuses={32: 2}, ids_checked=3)
    scheduler = _snapshot_scheduler(info=info)
    future = _probe_future(kind)

    def probe(num_tokens, block_hashes, timing):
        if future is not None:
            future.add_done_callback(timing.on_done)
        return future

    scheduler.client.snapshot_probe = probe
    scheduler._snap.probe = True
    request = SimpleNamespace(
        request_id="req-0",
        num_tokens=50,
        num_prompt_tokens=50,
        block_hashes=_hashes(3),
        skip_reading_external_kv=False,
    )
    scheduler._snapshot_on_arrival(request)
    scheduler.get_num_new_matched_tokens(request, 0)
    rec = scheduler._snap.records["req-0"]
    counters = scheduler._snap.stats.counters
    assert rec.probe_outcome == outcome
    assert counters[counter] == 1
    assert counters.get("probe_errors", 0) == (
        1 if outcome in ("timeout", "rpc_error", "not_done_at_lookup") else 0
    )
    assert rec.sidecar_hit == (32 if outcome == "ok" else None)
    line = format_request_record(rec)
    assert f"probe={outcome} " in line
    if kind == "pending":
        # The late answer still reaches the record for the log line.
        assert "probe_final=- " in line
        future.set_result(info)
        assert rec.probe.outcome == "ok" and rec.probe.done >= rec.lookup_at
        assert "probe_final=ok " in format_request_record(rec)


def test_probe_channel_times_each_phase(tmp_path):
    """The probe server stamps receive/answer times, so a late probe can be
    split into channel queueing, the trip to rank 0, the master RPC, and the
    way back."""
    import threading

    import zmq

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
        worker as worker_mod,
    )

    path = f"ipc://{tmp_path}/lookup"
    release = threading.Event()

    class _Worker:
        def snapshot_lookup(self, num_tokens, block_hashes):
            release.wait(5)
            return SnapshotLookupInfo(hit=16, statuses={16: 2}, latency_us=1500)

    cfg = SimpleNamespace()
    orig = worker_mod.get_zmq_rpc_path_lookup
    worker_mod.get_zmq_rpc_path_lookup = lambda _: path
    try:
        servers = [
            worker_mod.LookupKeyServer(_Worker(), cfg, suffix)
            for suffix in ("", worker_mod.SNAP_PROBE_PATH_SUFFIX)
        ]
    finally:
        worker_mod.get_zmq_rpc_path_lookup = orig
    client = object.__new__(worker_mod.LookupKeyClient)
    client._probe_channel = None
    client._rpc_path = path
    client._lookup_timeout_s = 5.0
    try:
        timings = [ProbeTiming(time.monotonic()) for _ in range(5)]
        futures = [client.snapshot_probe(20, _hashes(1), t) for t in timings]
        # One channel thread, at most 4 pending: the fifth is dropped.
        assert futures[4] is None
        release.set()
        for f in futures[:4]:
            assert f.result(5).hit == 16
        for t in timings[:4]:
            assert t.outcome == "ok" and t.rpc_us == 1500
            assert t.submit <= t.start <= t.sent <= t.srv_recv <= t.srv_done
            assert t.srv_done <= t.recv <= t.done
        # Probes queue behind each other in the channel thread.
        assert timings[3].start >= timings[0].recv
        # Only the probe server stamps its answers.
        main = zmq.Context.instance().socket(zmq.REQ)
        main.connect(path)
        main.send_multipart(
            [
                worker_mod.SNAP_LOOKUP_MSG,
                (20).to_bytes(4, "big"),
                (4).to_bytes(2, "big"),
                b"".join(_hashes(1)),
            ]
        )
        assert main.poll(5000)
        assert SnapshotLookupInfo.decode(main.recv()).srv_recv == 0.0
        main.close(linger=0)
    finally:
        client._probe_channel.close()
        for server in servers:
            server.running = False
            server.close()


def test_probe_channel_timeout_is_reported_as_timeout(tmp_path):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
        worker as worker_mod,
    )

    # Nothing serves the socket: the call times out.
    channel = worker_mod._SnapshotRpcChannel(f"ipc://{tmp_path}/none", max_pending=4)
    timing = ProbeTiming(time.monotonic())
    future = channel.submit(
        [worker_mod.SNAP_LOOKUP_MSG], 0.05, SnapshotLookupInfo.decode, timing
    )
    future.add_done_callback(timing.on_done)
    with pytest.raises(TimeoutError):
        future.result(5)
    assert (timing.outcome, timing.recv) == ("timeout", 0.0)
    assert timing.sent > 0 and timing.done - timing.start >= 0.04
    channel.close()


# ----------------------------------------------------------------------------
# Worker: snapshot job puts and report
# ----------------------------------------------------------------------------


def test_worker_snapshot_job_reports_and_pmu_partial_key_differs():
    store = FakeSnapshotStore()
    thread = _make_partial_tail_send_thread(store)
    hs = _hashes(4)  # hash block 4: 16 tokens
    # Partial attention block at the pmu boundary 12 plus the state at 12.
    req = ReqMeta(
        req_id="req-a",
        token_len_chunk=0,
        block_ids=([1, 2, 3, 4], [5]),
        block_hashes=hs,
        can_save=True,
        boundary_puts=[BoundaryPut(0, 3, 12), BoundaryPut(1, 7, 12)],
        snapshot_m=12,
    )
    _run_store_req(thread, req)
    attn_db, mamba_db = thread.token_databases
    partial_key = attn_db.store_layout.key_for(0, BlockHash(hs[2]))
    full_key = attn_db.store_layout.key_for(0, BlockHash(hs[3]))
    state_key = mamba_db.store_layout.key_for(0, BlockHash(hs[2]))
    assert partial_key != full_key
    assert partial_key in store.objects and full_key not in store.objects
    assert state_key in store.objects
    (report,) = thread.take_snapshot_reports().values()
    assert report.ok and report.state_written == 1 and report.kv_written == 1
    assert sorted(report.written) == sorted([partial_key, state_key])

    # A rerun finds everything present: skipped, nothing written.
    req.store_job_id = None
    _run_store_req(thread, req)
    (report,) = thread.take_snapshot_reports().values()
    assert report.ok and not report.written
    assert (report.skipped_kv, report.skipped_state) == (1, 1)


def test_worker_meta_aggregates_snapshot_reports():
    a = MooncakeStoreWorkerMetadata(
        snapshot_reports={3: SnapshotPutReport(written=["a"], kv_written=1)}
    )
    b = MooncakeStoreWorkerMetadata(
        snapshot_reports={3: SnapshotPutReport(ok=False, written=["b"])}
    )
    merged = a.aggregate(b).snapshot_reports[3]
    assert not merged.ok and merged.ranks == 2 and merged.written == ["a", "b"]


@pytest.mark.parametrize("value", ["", "0"])
def test_snapshot_mode_is_off_by_default(monkeypatch, value):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.snapshot import (
        snapshot_enabled,
    )

    monkeypatch.setenv("VLLM_MOONCAKE_STORE_SNAPSHOT", value)
    assert not snapshot_enabled()
    scheduler = _make_bare_scheduler()
    assert scheduler._snap is None and not scheduler.snapshot_mode
    assert isinstance(
        scheduler.build_connector_meta(
            SimpleNamespace(
                finished_req_ids=set(),
                preempted_req_ids=set(),
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[], new_block_ids=[], num_computed_tokens=[]
                ),
                num_scheduled_tokens={},
                kv_connector_block_state=None,
            )
        ),
        MooncakeStoreConnectorMetadata,
    )


# ----------------------------------------------------------------------------
# Prefix match unit: never snapshot a state block the request still writes
# ----------------------------------------------------------------------------


def _pmu_scheduler():
    scheduler = _snapshot_scheduler(hash_block_size=4, granularity=4)
    # 62-token prompt: the prompt checkpoint is at 60, inside block 3.
    _add_request(scheduler, prompt_len=62, hashes=_hashes(15))
    return scheduler


def test_pmu_running_block_is_not_snapshotted():
    """The core ends a chunk at the tail 60 and keys the running state block
    (block 3) at 60; the next forward [60, 62) overwrites it in place. The
    plan must take the core's private copy, never the running block."""
    scheduler = _pmu_scheduler()
    _set_state_block(scheduler, 9, 60)
    tables = ([1, 2, 3, 4], [0, 0, 0, 9])
    assert not _step(scheduler, computed=48, scheduled=12, tables=tables).requests
    # The final chunk: the core copied the state at 60 into block 11.
    meta = _step(
        scheduler, computed=60, scheduled=2, tables=tables, handoffs=[(1, 11, 60)]
    )
    (req_meta,) = meta.requests
    assert req_meta.snapshot_m == 60
    state_puts = [p for p in req_meta.boundary_puts if p.group_id == 1]
    assert state_puts == [BoundaryPut(1, 11, 60)]
    assert 9 not in [p.block_id for p in req_meta.boundary_puts]


def test_pmu_running_block_without_copy_is_skipped():
    scheduler = _pmu_scheduler()
    _set_state_block(scheduler, 9, 60)
    tables = ([1, 2, 3, 4], [0, 0, 0, 9])
    _step(scheduler, computed=48, scheduled=12, tables=tables)
    assert not _step(scheduler, computed=60, scheduled=2, tables=tables).requests
    assert scheduler._snap.stats.no_save == {"no_state": 1}


def test_pmu_internal_checkpoint_below_running_block_is_taken():
    """An internal checkpoint lands in the column below the running block;
    no later forward writes it, so it is final even mid-block."""
    scheduler = _snapshot_scheduler(hash_block_size=4, granularity=4)
    _add_request(scheduler, prompt_len=70, hashes=_hashes(17))
    _set_state_block(scheduler, 9, 68)
    tables = ([1, 2, 3, 4, 5], [0, 0, 0, 9, 10])
    meta = _step(scheduler, computed=32, scheduled=38, tables=tables)
    (req_meta,) = meta.requests
    assert req_meta.snapshot_m == 68
    assert BoundaryPut(1, 9, 68) in req_meta.boundary_puts


# ----------------------------------------------------------------------------
# Same commit paths against a real Mooncake master with the snapshot API.
# Run with VLLM_TEST_MC_SNAP_MASTER=host:port and the fork on PYTHONPATH.
# ----------------------------------------------------------------------------


@pytest.fixture
def real_store():
    import os

    master = os.environ.get("VLLM_TEST_MC_SNAP_MASTER")
    if not master:
        pytest.skip("VLLM_TEST_MC_SNAP_MASTER not set")
    store_mod = pytest.importorskip("mooncake.store")
    store = store_mod.MooncakeDistributedStore()
    rc = store.setup("127.0.0.1", "P2PHANDSHAKE", 64 << 20, 16 << 20, "tcp", "", master)
    assert rc == 0
    yield store
    if hasattr(store, "close"):
        store.close()


def test_real_master_commit_lookup_retry_cleanup(real_store):
    import uuid

    ns = f"t{uuid.uuid4().hex[:8]}"

    def expand(group_id, num_tokens, hashes):
        return [f"{ns}/g{group_id}@{bytes(hashes[num_tokens // 16 - 1]).hex()}"]

    def put(keys):
        for key in keys:
            assert real_store.put(key, b"x" * 4096) == 0

    def commit(plan, hs):
        return run_snapshot_commit(real_store, plan, hs, 16, 16, ns, expand)

    hs = [uuid.uuid4().bytes for _ in range(4)]
    put(expand(0, 16, hs) + expand(0, 32, hs) + expand(1, 16, hs))
    assert commit(_plan(16, 0, 16), hs).result == "ok"
    put(expand(0, 48, hs) + expand(1, 48, hs))
    res = commit(_plan(48, 16, 48), hs)
    assert (res.result, res.num_keys) == ("ok", 2)
    cands = matcher.candidates(hs, 16, 16, ns, num_tokens=65)
    assert matcher.find_deepest(real_store, cands) == (48, 4)

    # Rejected twice (KV block 64 missing): the request's own state object is
    # removed, KV referenced by committed nodes survives the removal attempt.
    put(expand(1, 64, hs))
    written = expand(1, 64, hs) + expand(0, 16, hs)
    res = commit(_plan(64, 48, 64, written=written), hs)
    assert res.result == "rejected" and res.reason == "key_missing+key_missing"
    assert real_store.is_exist(expand(1, 64, hs)[0]) == 0
    assert real_store.is_exist(expand(0, 16, hs)[0]) == 1

    # Retry: the parent the scheduler saw is gone; it re-roots with full delta.
    hs2 = [uuid.uuid4().bytes for _ in range(2)]
    put(expand(0, 16, hs2) + expand(0, 32, hs2) + expand(1, 32, hs2))
    res = commit(_plan(32, 16, 32), hs2)
    assert (res.result, res.reason, res.parent_m) == ("ok_retry", "parent_missing", 0)

    # A plan without state keys is never committed (it would be loadable).
    empty = SnapshotCommitPlan("r", 16, 0, 0, [(0, 16)], [], [])
    assert commit(empty, hs2).reason == "no_state_keys"


# ----------------------------------------------------------------------------
# Router registration and the kv_prefix (full attention) resume rule
# ----------------------------------------------------------------------------


def test_snapshot_layout_resume_rules():
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (  # noqa: E501
        MooncakeStoreCoordinator,
    )
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )

    def coord(*managers):
        c = object.__new__(MooncakeStoreCoordinator)
        c.kv_cache_groups = [SimpleNamespace(manager_cls=m) for m in managers]
        return c

    assert coord(FullAttentionManager, FullAttentionManager).all_full_attention
    assert not coord(FullAttentionManager, MambaManager).all_full_attention
    assert not coord(FullAttentionManager, SlidingWindowManager).all_full_attention

    # Hybrid (Mamba), also with a prefix match unit below the block: unchanged.
    assert snapshot_layout([16, 16], True, False, None, 16, 16) == SnapshotLayout(16)
    assert snapshot_layout([16, 16], True, False, 4, 16, 4) == SnapshotLayout(4)
    # Full attention: kv_prefix, checkpoints on every group's block boundary.
    dense = snapshot_layout([16], False, True, None, 16, 16)
    assert (dense.granularity, dense.resume, dense.has_state) == (
        16,
        matcher.RESUME_KV_PREFIX,
        False,
    )
    assert dense.min_status == matcher.SNAP_KV_ONLY
    assert snapshot_layout([16], False, True, 8, 16, 8).granularity == 16
    # Sliding window without Mamba: state-style points, no state objects.
    swa = snapshot_layout([16, 16], False, False, None, 16, 16)
    assert (swa.resume, swa.has_state, swa.min_status) == (
        matcher.RESUME_STATE,
        False,
        matcher.SNAP_LOADABLE,
    )


# The engine's default-seed NONE_HASH, as the Rust PromptBlockHasher tests pin.
SHA256_CBOR_NONE_HASH = bytes.fromhex(
    "9bd96a485ad84efdafb72ee48a1d7a69bcead0f8f0433173941b276b9581eef0"
)


def test_register_snapshot_namespace_passes_layout_and_never_raises(monkeypatch):
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    store = FakeSnapshotStore()
    layout = SnapshotLayout(64, matcher.RESUME_KV_PREFIX, has_state=False)
    args = ("glm", "mcsnap-x", layout, 16, 2, "sha256_cbor", ["glm@tp_rank:0@"])
    assert register_snapshot_namespace(store, *args)
    assert store.registrations == [
        (
            "glm",
            "mcsnap-x",
            64,
            16,
            2,
            "kv_prefix",
            "sha256_cbor",
            SHA256_CBOR_NONE_HASH,
            ["glm@tp_rank:0@"],
        )
    ]
    store.register_rc = -1802
    assert not register_snapshot_namespace(store, *args)
    assert not register_snapshot_namespace(object(), *args)

    class Broken:
        def snapshot_register(self, *args, **kwargs):
            raise RuntimeError("rpc down")

    assert not register_snapshot_namespace(Broken(), *args)
    # A randomly seeded NONE_HASH cannot be reproduced by a router.
    store = FakeSnapshotStore()
    assert not register_snapshot_namespace(
        store, "glm", "ns", layout, 16, 0, "xxhash_cbor"
    )
    assert store.registrations == []


@pytest.mark.parametrize("hash_algo", ["sha256", "sha256_cbor", "xxhash_cbor"])
@pytest.mark.parametrize("seed", [None, "7"])
def test_engine_none_hash_is_the_engine_cores(monkeypatch, hash_algo, seed):
    """Workers register the NONE_HASH the engine core derives in its own
    process (`init_none_hash`), so a router's hashes can be checked."""
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core import kv_cache_utils

    if seed is None:
        monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    else:
        monkeypatch.setenv("PYTHONHASHSEED", seed)
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    monkeypatch.setattr(kv_cache_utils, "_NONE_HASH_SEED", None)
    kv_cache_utils.init_none_hash(get_hash_fn_by_name(hash_algo))
    got = engine_none_hash(hash_algo)
    if seed is None and hash_algo == "xxhash_cbor":
        assert got is None
    else:
        assert got == bytes(kv_cache_utils.NONE_HASH)
    if seed is None and hash_algo == "sha256_cbor":
        assert got == SHA256_CBOR_NONE_HASH


def test_snapshot_model_key_defaults_to_served_model_name():
    mc = SimpleNamespace(served_model_name="glm-5", model="/models/GLM")
    assert snapshot_model_key({}, mc) == "glm-5"
    assert snapshot_model_key({"snapshot_model_key": "pool-a"}, mc) == "pool-a"
    mc = SimpleNamespace(served_model_name=["a", "b"], model="/m")
    assert snapshot_model_key({}, mc) == "a"
    mc = SimpleNamespace(served_model_name=None, model="/models/GLM")
    assert snapshot_model_key({}, mc) == "/models/GLM"


KV_PREFIX = SnapshotLayout(16, matcher.RESUME_KV_PREFIX, has_state=False)


def _kv_plan(m, parent_m, **kw) -> SnapshotCommitPlan:
    return SnapshotCommitPlan(
        req_id="r",
        m=m,
        parent_m=parent_m,
        status_at_m=kw.pop("status_at_m", 0),
        kv=[(0, n) for n in range(16, m + 1, 16)],
        state=[],
        **kw,
    )


def test_commit_sends_node_position_when_supported():
    """The node's position (for router session hints) goes with the commit;
    a binding without the keyword gets the old call."""

    class OldStore(FakeSnapshotStore):
        def snapshot_commit(self, id, parent, keys, state_keys, meta=""):
            return super().snapshot_commit(id, parent, keys, state_keys, meta)

    for store, want in ((FakeSnapshotStore(), 48), (OldStore(), 0)):
        hs = _hashes(4)
        store.objects.update(k for n in (16, 32, 48) for k in _key(0, n, hs))
        store.objects.update(_key(1, 48, hs))
        assert _commit(store, _plan(48, 0, 48), hs).result == "ok"
        assert store.commit_positions[matcher.snapshot_id(NS, hs[2])] == want


def test_kv_prefix_commit_lists_covered_checkpoints_as_aliases():
    store = FakeSnapshotStore()
    hs = _hashes(6)
    expand = _expander()
    for n in range(16, 97, 16):
        store.objects.update(expand(0, n, hs))

    def commit(plan, layout=KV_PREFIX):
        return run_snapshot_commit(store, plan, hs, 16, 16, NS, expand, layout)

    root = matcher.snapshot_id(NS, hs[0])
    assert commit(_kv_plan(16, 0)).result == "ok"
    res = commit(_kv_plan(64, 16))
    assert (res.result, res.num_keys, res.num_state_keys) == ("ok", 3, 0)
    sid = matcher.snapshot_id(NS, hs[3])
    assert store.commits[-1] == (
        sid,
        root,
        expand(0, 32, hs) + expand(0, 48, hs) + expand(0, 64, hs),
        [],
    )
    assert store.commit_aliases[sid] == [
        matcher.snapshot_id(NS, hs[1]),
        matcher.snapshot_id(NS, hs[2]),
    ]
    # Every covered checkpoint is a resume point, KV-only nodes included.
    cands = matcher.candidates(hs, 16, 16, NS, num_tokens=97)
    statuses = matcher.lookup_statuses(store, cands)
    assert matcher.deepest(cands, statuses, min_status=KV_PREFIX.min_status) == 64
    store.drop_state(sid)
    statuses = matcher.lookup_statuses(store, cands)
    assert matcher.deepest(cands, statuses, min_status=KV_PREFIX.min_status) == 64
    # A KV-only node at m already is a full resume point: nothing to commit.
    n = len(store.commits)
    assert commit(_kv_plan(64, 48, status_at_m=1)).result == "exists"
    assert len(store.commits) == n
    # Without state groups an empty state is the node; with them it is refused.
    assert commit(_kv_plan(96, 64)).result == "ok"
    hybrid = SnapshotLayout(16)
    assert commit(_kv_plan(80, 64), hybrid).reason == "no_state_keys"


def _kv_prefix_scheduler(info=None):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (  # noqa: E501
        MooncakeStoreCoordinator,
    )

    scheduler = _snapshot_scheduler(info=info)
    scheduler._snap = _SnapshotState(16, KV_PREFIX)
    scheduler._boundary_state_group_ids = frozenset()
    scheduler._store_group_ids = (0,)
    attention = scheduler._store_coord.kv_cache_groups[0]
    scheduler._store_coord = MooncakeStoreCoordinator([attention], 16, 16)
    assert scheduler._store_coord.all_full_attention
    return scheduler


def test_kv_prefix_save_writes_delta_kv_without_state():
    """Full attention: the node at the prompt checkpoint holds only the KV past
    the deepest existing node (here a KV-only one at 32); no state block."""
    info = SnapshotLookupInfo(statuses={32: 1, 16: 2})
    scheduler = _kv_prefix_scheduler(info)
    _add_request(scheduler, prompt_len=70, hashes=_hashes(4), info=info)
    tables = ([1, 2, 3, 4, 5],)
    assert not _step(scheduler, computed=32, scheduled=16, tables=tables).requests
    meta = _step(scheduler, computed=48, scheduled=22, tables=tables)
    (req_meta,) = meta.requests
    assert req_meta.snapshot_m == 64
    assert req_meta.boundary_puts == [BoundaryPut(0, 3, 48), BoundaryPut(0, 4, 64)]
    (job,) = scheduler._snap.jobs.values()
    assert (job.plan.parent_m, job.plan.state) == (32, [])
    assert job.plan.kv == [(0, 16), (0, 32), (0, 48), (0, 64)]


def test_kv_prefix_kv_only_node_at_m_is_not_rewritten():
    info = SnapshotLookupInfo(hit=64, statuses={64: 1})
    scheduler = _kv_prefix_scheduler(info)
    _add_request(scheduler, prompt_len=70, hashes=_hashes(4), info=info)
    meta = _step(scheduler, computed=64, scheduled=6, tables=([1] * 5,))
    assert not meta.requests
    assert scheduler._snap.stats.no_save == {"exists": 1}


# ----------------------------------------------------------------------------
# Router match against a real master: the master builds exactly the ids of
# `snapshot_matcher.candidates` (VLLM_TEST_MC_SNAP_MASTER, fork on PYTHONPATH).
# ----------------------------------------------------------------------------


REAL_NONE_HASH = bytes(range(32))


def _real_register(store, model, ns, granularity, hbs, lookahead, resume):
    return store.snapshot_register(
        model,
        ns,
        granularity,
        hbs,
        lookahead,
        resume,
        hash_algo="sha256_cbor",
        none_hash=REAL_NONE_HASH,
    )


def _real_match(store, model, hashes, num_tokens, hbs=16, **identity):
    identity = {
        "hash_algo": "sha256_cbor",
        "hash_block_size": hbs,
        "none_hash": REAL_NONE_HASH,
    } | identity
    return store.snapshot_match(model, hashes, num_tokens, **identity)


@pytest.mark.parametrize(
    "hash_block_size,granularity,lookahead",
    [(16, 16, 0), (4, 8, 3), (16, 64, 1)],
)
def test_real_master_match_ids_equal_matcher_candidates(
    real_store, hash_block_size, granularity, lookahead
):
    import random
    import uuid

    if not hasattr(real_store, "snapshot_match"):
        pytest.skip("Mooncake build without snapshot_match")
    tag = uuid.uuid4().hex[:8]
    ns, model = f"ns-{tag}", f"model-{tag}"
    assert (
        _real_register(
            real_store, model, ns, granularity, hash_block_size, lookahead, "state"
        )
        == 0
    )
    rng = random.Random(0)
    hs = [rng.randbytes(32) for _ in range(12 * granularity // hash_block_size)]
    num_hashed = len(hs) * hash_block_size
    with_state = set(range(granularity, num_hashed + 1, 2 * granularity))
    for pos in with_state:
        key = f"{ns}/state@{pos}"
        assert real_store.put(key, b"s" * 1024) == 0
        sid = matcher.snapshot_id(ns, hs[pos // hash_block_size - 1])
        assert real_store.snapshot_commit(sid, "", [], [key], "") == 0
    for num_tokens in range(0, num_hashed + 2 * granularity):
        cands = matcher.candidates(
            hs,
            hash_block_size,
            granularity,
            ns,
            num_tokens=num_tokens,
            num_hash_lookahead_tokens=lookahead,
        )
        expected = next((p for p, _ in cands if p in with_state), 0)
        r = _real_match(real_store, model, hs, num_tokens, hash_block_size)
        assert r["error"] == 0
        assert r["m_tokens"] == expected, num_tokens
        if expected:
            assert r["snapshot_id"] == dict(cands)[expected]
            assert r["namespace"] == ns
        assert r["checked"] == len([p for p, _ in cands if p >= expected])
    miss = _real_match(real_store, f"unknown-{tag}", hs, 100, hash_block_size)
    assert miss["error"] == real_store.SNAPSHOT_MODEL_NOT_REGISTERED
    assert real_store.snapshot_registry(model) == [
        {
            "model_key": model,
            "namespace": ns,
            "granularity": granularity,
            "hash_block_size": hash_block_size,
            "hash_algo": "sha256_cbor",
            "none_hash": REAL_NONE_HASH.hex(),
            "key_prefixes": [],
            "lookahead": lookahead,
            "resume": "state",
        }
    ]


def test_real_master_kv_prefix_commit_and_match(real_store):
    import uuid

    if not hasattr(real_store, "snapshot_match"):
        pytest.skip("Mooncake build without snapshot_match")
    tag = uuid.uuid4().hex[:8]
    ns, model = f"kv-{tag}", f"model-{tag}"
    assert _real_register(real_store, model, ns, 16, 16, 0, "kv_prefix") == 0

    def expand(group_id, num_tokens, hashes):
        return [f"{ns}/g{group_id}@{bytes(hashes[num_tokens // 16 - 1]).hex()}"]

    hs = [uuid.uuid4().bytes * 2 for _ in range(8)]
    other = hs[:2] + [uuid.uuid4().bytes * 2 for _ in range(6)]  # 32 tokens
    for h in (hs, other):
        for n in range(16, 129, 16):
            assert real_store.put(expand(0, n, h)[0], b"x" * 1024) == 0

    def commit(plan, h):
        return run_snapshot_commit(real_store, plan, h, 16, 16, ns, expand, KV_PREFIX)

    assert commit(_kv_plan(96, 0), hs).result == "ok"
    assert _real_match(real_store, model, hs, 1000)["m_tokens"] == 96
    r = _real_match(real_store, model, other, 1000)
    assert (r["m_tokens"], r["snapshot_id"]) == (32, matcher.snapshot_id(ns, hs[1]))
    # The engine's own lookup agrees, and parents a new node on the alias.
    cands = matcher.candidates(other, 16, 16, ns, num_tokens=129)
    statuses = matcher.lookup_statuses(real_store, cands)
    assert matcher.deepest(cands, statuses, min_status=KV_PREFIX.min_status) == 32
    assert commit(_kv_plan(128, 32), other).result == "ok"
    assert _real_match(real_store, model, other, 1000)["m_tokens"] == 128
    assert real_store.snapshot_get(matcher.snapshot_id(ns, other[7]))["parent"] == (
        matcher.snapshot_id(ns, hs[5])
    )


def test_real_master_match_follows_session_hint(real_store):
    """A router's session hint (the previous answer's id) answers from the
    connector's committed positions, and walks up once the node is gone."""
    import uuid

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.snapshot import (
        commit_takes_position,
    )

    if not hasattr(real_store, "snapshot_match") or not commit_takes_position(
        real_store
    ):
        pytest.skip("Mooncake build without session hints")
    tag = uuid.uuid4().hex[:8]
    ns, model = f"hint-{tag}", f"model-{tag}"
    assert _real_register(real_store, model, ns, 16, 16, 0, "state") == 0

    def expand(group_id, num_tokens, hashes):
        return [f"{ns}/g{group_id}@{bytes(hashes[num_tokens // 16 - 1]).hex()}"]

    hs = [uuid.uuid4().bytes * 2 for _ in range(8)]
    for g in (0, 1):
        for n in range(16, 129, 16):
            assert real_store.put(expand(g, n, hs)[0], b"x" * 1024) == 0
    for plan in (_plan(32, 0, 32), _plan(64, 32, 64)):
        assert (
            run_snapshot_commit(real_store, plan, hs, 16, 16, ns, expand).result == "ok"
        )
    first = _real_match(real_store, model, hs, 129)
    assert first["m_tokens"] == 64 and first["hint_used"] == ""
    # Next turn: the previous answer and only the new hashes.
    r = _real_match(
        real_store, model, hs[4:], 129, hint_id=first["snapshot_id"], hash_offset=4
    )
    assert (r["m_tokens"], r["hint_used"], r["checked"]) == (64, "resolved", 4)
    assert real_store.snapshot_remove([first["snapshot_id"]]) == [0]
    r = _real_match(
        real_store, model, hs[4:], 129, hint_id=first["snapshot_id"], hash_offset=4
    )
    assert (r["m_tokens"], r["hint_used"], r["walk_steps"]) == (32, "walked", 1)
    assert r["snapshot_id"] == matcher.snapshot_id(ns, hs[1])


def test_real_master_sha256_cbor_engine_hashes_match(real_store, monkeypatch):
    """Ids from the engine's sha256_cbor block hashes (as a router computes
    them) hit; another hash identity is an explicit mismatch, not a miss."""
    import uuid

    from vllm.utils.hashing import sha256_cbor
    from vllm.v1.core import kv_cache_utils

    if not hasattr(real_store, "snapshot_match"):
        pytest.skip("Mooncake build without snapshot_match")
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    monkeypatch.setattr(kv_cache_utils, "_NONE_HASH_SEED", None)
    kv_cache_utils.init_none_hash(sha256_cbor)
    none_hash = bytes(kv_cache_utils.NONE_HASH)
    hbs, g = 16, 32
    tokens = list(range(1000, 1000 + 10 * hbs))
    hs, parent = [], kv_cache_utils.NONE_HASH
    for i in range(0, len(tokens), hbs):
        parent = kv_cache_utils.hash_block_tokens(
            sha256_cbor, parent, tokens[i : i + hbs]
        )
        hs.append(bytes(parent))
    assert all(len(h) == 32 for h in hs)

    tag = uuid.uuid4().hex[:8]
    ns, model = f"cbor-{tag}", f"model-{tag}"
    layout = SnapshotLayout(g)
    assert register_snapshot_namespace(
        real_store, model, ns, layout, hbs, 1, "sha256_cbor"
    )
    cands = matcher.candidates(
        hs, hbs, g, ns, num_tokens=len(tokens), num_hash_lookahead_tokens=1
    )
    pos, sid = cands[1]
    assert sid == f"{ns}/{hs[pos // hbs - 1].hex()}" and len(sid) == len(ns) + 65
    assert real_store.put(f"{ns}/state", b"s" * 1024) == 0
    assert real_store.snapshot_commit(sid, "", [], [f"{ns}/state"], "") == 0

    def match(**identity):
        identity = {
            "hash_algo": "sha256_cbor",
            "hash_block_size": hbs,
            "none_hash": none_hash,
        } | identity
        return real_store.snapshot_match(model, hs, len(tokens), **identity)

    r = match()
    assert (r["error"], r["m_tokens"], r["snapshot_id"]) == (0, pos, sid)
    assert (r["hash_algo"], r["none_hash"]) == ("sha256_cbor", none_hash.hex())
    for identity in (
        {"hash_algo": "sha256"},
        {"hash_block_size": 2 * hbs},
        {"none_hash": bytes(32)},
    ):
        r = match(**identity)
        assert r["error"] == real_store.SNAPSHOT_HASH_MISMATCH, identity
        assert r["m_tokens"] == 0 and r["checked"] == 0
        assert (r["hash_algo"], r["hash_block_size"], r["none_hash"]) == (
            "sha256_cbor",
            hbs,
            none_hash.hex(),
        )
    # Hashes are compared whole: a truncated hash is an error, not a miss.
    r = real_store.snapshot_match(
        model,
        [h[:16] for h in hs],
        len(tokens),
        hash_algo="sha256_cbor",
        hash_block_size=hbs,
        none_hash=none_hash,
    )
    assert r["error"] == -600
