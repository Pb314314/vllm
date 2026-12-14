# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot mode of MooncakeStoreConnector (`"enable_snapshot": true`).

The `real_store` tests need a Mooncake master with the snapshot API at
`VLLM_TEST_MC_SNAP_MASTER=host:port` and its Python package on `PYTHONPATH`.
"""

import contextlib
import functools
import os
import tempfile
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import zmq

from tests.v1.core.test_prefix_caching import _make_hybrid_kv_cache_config
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    mamba_layer,
)
from tests.v1.kv_connector.unit.test_mooncake_store_scheduler import (
    _make_bare_scheduler,
    _StubLookupClient,
)
from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _make_partial_tail_send_thread,
    _make_store_sending_thread,
    _run_store_req,
)
from tests.v1.kv_connector.unit.utils import (
    EOS_TOKEN_ID,
    create_model_runner_output,
    create_scheduler,
    create_vllm_config,
    set_mtp_config,
)
from vllm.config import DeviceConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    ChunkedTokenDatabase,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    RequestTracker,
    SnapshotCommit,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
    TPShardedStoreLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.metrics import (
    MooncakeStoreConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
    LookupKeyClient,
    LookupKeyServer,
    MooncakeLookupResult,
    MooncakeStoreWorker,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.prefix_snapshot import SnapshotLayout, snapshot_candidates
from vllm.v1.core.sched.output import KVConnectorBlockState
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

# ---------------------------------------------------------------------------
# Scheduler: commits follow the normal save jobs
# ---------------------------------------------------------------------------

WORKER = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker"
TABLES = ([1, 2, 3, 4, 5], [0, 7, 8, 9, 10])
FULL_TABLES = ([1, 2, 3, 4, 5],)


def _layout(granularity=16, hash_block_size=16, full_attention=False, ns="ns"):
    return SnapshotLayout(
        namespace=ns,
        granularity=granularity,
        hash_block_size=hash_block_size,
        hash_algo="sha256",
        none_hash=bytes(32),
        lookahead=0,
        resume="kv_prefix" if full_attention else "state",
    )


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
        scheduler._init_snapshot_mode(_layout(full_attention=full_attention), kv_unit)
    request = SimpleNamespace(
        request_id="req-0",
        num_tokens=70,
        num_prompt_tokens=70,
        num_preemptions=0,
        block_hashes=[bytes([i + 1]) * 32 for i in range(4)],
        all_token_ids=list(range(70)),
        snapshot=None,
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


def test_hybrid_commits_the_stored_states():
    """Each stored chunk-end state is committed once its job finished on every
    rank, chained onto the previous one."""
    scheduler = _scheduler()
    first = _step(scheduler, 0, 32, offers=[(1, 7, 32)])
    assert not _step(scheduler).snapshot_commits
    _done(scheduler, first)
    second = _step(scheduler, 32, 38, offers=[(1, 9, 64)])
    assert _chains(second) == [(0, [32])]
    _done(scheduler, second)
    last = _step(scheduler, done=True)
    assert _chains(last) == [(32, [64])]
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
    _, second = _prefill(scheduler)
    assert not second.snapshot_commits
    assert _chains(_step(scheduler)) == [(32, [64])]


@pytest.mark.parametrize("kv_unit,chain", [(48, [48, 64]), (128, [64])])
def test_full_attention_commits_units_and_the_prompt_end(kv_unit, chain):
    scheduler = _scheduler(full_attention=True, kv_unit=kv_unit)
    first = _step(scheduler, 0, 40, tables=FULL_TABLES)
    _done(scheduler, first)
    second = _step(scheduler, 40, 30, tables=FULL_TABLES)
    assert not second.snapshot_commits
    _done(scheduler, second)
    assert _chains(_step(scheduler)) == [(0, chain)]


@pytest.mark.parametrize("kv_unit", [0, -16, 24])
def test_full_attention_unit_is_checked_at_startup(kv_unit):
    """A unit of 0 would raise ZeroDivisionError at the first commit."""
    with pytest.raises(ValueError, match="positive multiple"):
        _scheduler(full_attention=True, kv_unit=kv_unit)


def test_default_unit_fits_the_granularity():
    """The default unit does not fail startup on a granularity that does not
    divide 2048."""
    scheduler = _scheduler(snapshot=False, full_attention=True)
    scheduler._init_snapshot_mode(_layout(granularity=48, full_attention=True))
    assert scheduler._snapshot_unit == 2064


def test_tip_counts_the_saves_still_in_flight():
    """The report is built before the request's last save jobs are done (here
    a finish-time state handoff), and already names where they commit."""
    scheduler = _scheduler()
    request, _ = scheduler._unfinished_requests["req-0"]
    _done(scheduler, _step(scheduler, 0, 32, offers=[(1, 7, 32)]))
    in_flight = _step(scheduler, 32, 38)
    request.num_computed_tokens = 70
    scheduler.register_finished_partial_tail(request, TABLES, [(1, 9, 64)])
    assert scheduler._snapshot_tip(request) == 64
    _done(scheduler, in_flight)
    handoff = _step(scheduler, done=True)
    _done(scheduler, handoff)
    assert _chains(_step(scheduler)) == [(32, [64])]


def test_sub_block_state_stays_in_hbm():
    """A state the core offers off the block grid (an exact shared-prefix
    junction) has no stored KV ending there: no node."""
    scheduler = _scheduler()
    scheduler._snapshot_layout = _layout(granularity=8)
    meta = _step(scheduler, 0, 40, offers=[(1, 8, 40)])
    assert meta.requests[0].boundary_puts[-1].num_tokens == 40
    _done(scheduler, meta)
    _done(scheduler, _step(scheduler, 40, 30, offers=[(1, 9, 64)]))
    assert _chains(_step(scheduler, done=True)) == [(0, [64])]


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
                KeyMetadata("test-model", 0, 0, 0, (0, 1), group_id=group_id),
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


def _engine_config(**extra_config):
    return create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        max_num_batched_tokens=32,
        kv_connector_extra_config=extra_config,
    )


def _engine_scheduler(config, client=None, specs=("full", "mamba")):
    """The real `Scheduler` (by default of a hybrid model), with a stub store
    lookup."""
    kv_cache_config = _make_hybrid_kv_cache_config(16, 60, list(specs))
    # Resolved as the engine core does before it builds the scheduler.
    block_size, hash_block_size = resolve_kv_cache_block_sizes(kv_cache_config, config)
    kv_cache_config.hash_block_size = hash_block_size
    kv_cache_config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        kv_cache_config, config, block_size, hash_block_size
    )
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "scheduler.LookupKeyClient",
        return_value=client or _StubLookupClient(hit_tokens=0),
    ):
        return create_scheduler(config, num_blocks=60, kv_cache_config=kv_cache_config)


def _engine_run(
    snapshot,
    prompts,
    lookahead,
    hints=None,
    client=None,
    reset=False,
    specs=("full", "mamba"),
    prefix_caching=True,
    max_tokens=3,
    **extra,
):
    """Serve `prompts` one after another through the real `Scheduler`, with
    every save job reported done in its step. `hints[i]`, if given, is request
    i's `snapshot_hint`; `reset` drops the HBM prefix cache between requests.
    Returns each step's scheduled tokens and save jobs, the states the core
    offered, the commits and each request's final `kv_transfer_params`."""
    config = _engine_config(enable_snapshot=snapshot, **extra)
    config.cache_config.enable_prefix_caching = prefix_caching
    if lookahead:
        set_mtp_config(config, lookahead)
    scheduler = _engine_scheduler(config, client, specs)
    offered: dict[str, list[int]] = {}
    take = scheduler.kv_cache_manager.take_boundary_state_offloads

    def record_offers():
        offers = take()
        for req_id, states in offers.items():
            offered.setdefault(req_id, []).extend(b for _, _, b in states)
        return offers

    scheduler.kv_cache_manager.take_boundary_state_offloads = record_offers
    init_none_hash(sha256)
    queue = []
    for i, tokens in enumerate(prompts):
        params = SamplingParams(max_tokens=max_tokens)
        params.update_from_generation_config({}, EOS_TOKEN_ID)
        request = Request(
            request_id=f"r{i}",
            prompt_token_ids=tokens,
            sampling_params=params,
            pooling_params=None,
            block_hasher=get_request_block_hasher(16, sha256, lookahead),
        )
        if hints is not None:
            request.kv_transfer_params = {"snapshot_hint": hints[i]}
        queue.append(request)
    steps, commits, reports = [], [], {}
    for _ in range(100):
        if not scheduler.requests and queue:
            if reset and len(queue) < len(prompts):
                assert scheduler.reset_prefix_cache()
            scheduler.add_request(queue.pop(0))
        output = scheduler.schedule()
        meta = output.kv_connector_metadata
        assert isinstance(meta, MooncakeStoreConnectorMetadata)
        commits += [(c.req_id, c.parent, c.positions) for c in meta.snapshot_commits]
        steps.append(
            (
                dict(output.num_scheduled_tokens),
                [(m.req_id, m.token_len_chunk, m.boundary_puts) for m in meta.requests],
            )
        )
        running = [scheduler.requests[r] for r in output.num_scheduled_tokens]
        done = {m.store_job_id: 1 for m in meta.requests}
        engine_outputs = scheduler.update_from_output(
            output,
            create_model_runner_output(
                running,
                kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                    completed_saves=done
                ),
            ),
        )
        for outputs in engine_outputs.values():
            for out in outputs.outputs:
                if out.finished:
                    reports[out.request_id] = out.kv_transfer_params
        # As the engine core: step until finished requests are reported.
        if not scheduler.has_requests() and not queue:
            break
    return steps, offered, commits, reports


@pytest.mark.parametrize(
    "prompts,lookahead,chains",
    [
        ([list(range(70))], 0, [("r0", 0, [32]), ("r0", 32, [64])]),
        # MTP: block hashes cover two lookahead tokens past each block.
        ([list(range(65))], 2, [("r0", 0, [32]), ("r0", 32, [64])]),
        # The second request shares a prefix whose KV the first one stored.
        (
            [[7] * 40 + [50] * 30, [7] * 40 + [60] * 30],
            0,
            [("r0", 0, [32]), ("r0", 32, [64]), ("r1", 0, [64])],
        ),
    ],
    ids=["prompt", "mtp-lookahead", "shared-prefix"],
)
def test_engine_commits_what_main_stores(prompts, lookahead, chains):
    """Driven by the real scheduler and KV cache manager, snapshot mode
    schedules and saves exactly as main does, and commits each state the core
    offered once its save job is done."""
    steps, offered, commits, _ = _engine_run(True, prompts, lookahead)
    main_steps, main_offered, main_commits, _ = _engine_run(False, prompts, lookahead)
    # The only extra work is an empty step that carries the last commit out.
    idle = ({}, [])
    assert [s for s in steps if s != idle] == [s for s in main_steps if s != idle]
    assert steps.count(idle) - main_steps.count(idle) <= 1
    assert offered == main_offered and not main_commits
    assert commits == chains
    assert {r: [p for c in commits if c[0] == r for p in c[2]] for r in offered} == (
        offered
    )


@pytest.mark.parametrize(
    "save_decode_cache,saves,chains",
    [
        # The last prompt block is saved by a chunk that does not end the prompt.
        (False, [32], [("r0", 0, [32])]),
        # Decode blocks: unit boundaries while decoding, the rest at finish.
        (
            True,
            [32, 48, 64, 80, 96],
            [("r0", 0, [32]), ("r0", 32, [64]), ("r0", 64, [96])],
        ),
    ],
)
def test_full_attention_commits_what_main_stores_and_no_more(
    save_decode_cache, saves, chains
):
    """Full attention: once committed, every block main stores is resumable
    (inside a node via its aliases), with nodes only at unit boundaries, the
    prompt end and the request's last stored block at finish."""
    run = functools.partial(
        _engine_run,
        prompts=[list(range(40))],
        lookahead=0,
        specs=("full",),
        max_tokens=60,
        snapshot_kv_unit_tokens=64,
        save_decode_cache=save_decode_cache,
    )
    steps, _, commits, _ = run(True)
    main_steps, *_ = run(False)
    assert [s for s in steps if s != ({}, [])] == [
        s for s in main_steps if s != ({}, [])
    ]
    assert [end for _, jobs in steps for _, end, _ in jobs] == saves
    assert commits == chains


class _HintLookupClient(_StubLookupClient):
    """Answers request `r` with `results[r]`, else a miss."""

    def __init__(self, results=None):
        super().__init__(hit_tokens=0)
        self.results = results or {}

    def lookup(
        self, req_id, num_tokens, block_hashes, non_block=False, hint_position=0
    ):
        super().lookup(req_id, num_tokens, block_hashes, non_block, hint_position)
        return self.results.get(req_id, MooncakeLookupResult(0))


@pytest.mark.parametrize(
    "hint,sent",
    [
        (None, 0),
        ({"position": 0}, 0),
        ({"position": 32}, 32),
        # The epoch gates only the HBM side; the master judges the position.
        ({"position": 32, "epoch": 1}, 32),
        ({"position": 40}, 0),
        ({"position": 80}, 0),
    ],
    ids=["no-key", "report-only", "hint", "stale-epoch", "off-grid", "past-top"],
)
def test_store_match_gets_the_engine_validated_hint(hint, sent):
    """The store match gets the hint position the engine validated (snap/api's
    rule without the engine epoch, which gates only the HBM side), nothing
    otherwise; only a request that sent `snapshot_hint` gets a report."""
    client = _HintLookupClient()
    *_, reports = _engine_run(
        True,
        [list(range(70))],
        0,
        hints=None if hint is None else [hint],
        client=client,
    )
    assert client.hints and set(client.hints) == {sent}
    assert (reports["r0"] is None) == (hint is None)
    if hint is not None and "epoch" in hint:
        assert reports["r0"]["snapshot"]["hit"]["hint_used"] == "ignored"


@pytest.mark.parametrize(
    "hint,master_hit,master_hint_used,hint_used",
    [
        (64, 64, "resolved", "resolved"),
        # The hinted snapshot was evicted; the master walked back to 32.
        (64, 32, "walked", "walked"),
        # It walked back to 16, then found 32, still short of the hint.
        (64, 32, "deeper", "deeper"),
        # No snapshot at the hint and none along its parents; the search found
        # one past it (snap/api's position comparison would say `deeper`).
        (32, 48, "fallback", "fallback"),
        # No verdict from the master (no hint frame): snap/api's comparison.
        (64, 32, "", "fallback"),
    ],
)
def test_report_deepest_is_the_chain_tip_and_hint_used_the_masters(
    hint, master_hit, master_hint_used, hint_used
):
    """`deepest` is the last position the request commits. A request resumed
    from the store reports the master's `hint_used` as is, the same verdict
    the master gives a router for that match."""
    prompt = list(range(70))
    client = _HintLookupClient(
        {"r1": MooncakeLookupResult(master_hit, hint_used=master_hint_used)}
    )
    _, _, commits, reports = _engine_run(
        True,
        [prompt, prompt],
        0,
        hints=[{"position": 0}, {"position": hint}],
        client=client,
        reset=True,
        load_async=False,
    )
    assert client.hints == [0, hint]
    first, second = reports["r0"]["snapshot"], reports["r1"]["snapshot"]
    assert first["deepest"]["position"] == max(p for c in commits for p in c[2])
    assert first["hit"] == {"hbm": 0, "remote": 0, "hint_used": ""}
    assert second["deepest"] == first["deepest"]
    assert second["hit"] == {"hbm": 0, "remote": master_hit, "hint_used": hint_used}


@pytest.mark.parametrize("master_hit", [0, 32])
def test_stale_epoch_hint_reports_the_layer_that_resumed(master_hit):
    """A hint from an older engine epoch is ignored by the HBM side but still
    sent to the master: the report says `ignored` only when the store did not
    serve the resume, and otherwise the master's verdict."""
    client = _HintLookupClient(
        {"r0": MooncakeLookupResult(master_hit, hint_used="resolved")}
    )
    *_, reports = _engine_run(
        True,
        [list(range(70))],
        0,
        hints=[{"position": 32, "epoch": 1}],
        client=client,
        load_async=False,
    )
    assert client.hints == [32]
    hit = reports["r0"]["snapshot"]["hit"]
    assert hit["remote"] == master_hit
    assert hit["hint_used"] == ("resolved" if master_hit else "ignored")


def test_report_deepest_covers_what_the_store_commits():
    """Without HBM prefix caching nothing stays cached locally, but the prompt
    is still committed to the store: `deepest` names it."""
    _, _, commits, reports = _engine_run(
        True,
        [list(range(70))],
        0,
        hints=[{"position": 0}],
        specs=("full",),
        prefix_caching=False,
        snapshot_kv_unit_tokens=32,
    )
    assert commits == [("r0", 0, [32]), ("r0", 32, [64])]
    assert reports["r0"]["snapshot"]["deepest"]["position"] == 64


@pytest.mark.parametrize(
    "cache_prefix,hash_algo,error",
    [("team-a", "sha256", "cache_prefix"), ("", "xxhash", "cryptographic")],
)
def test_snapshot_mode_refuses_ids_it_cannot_name(cache_prefix, hash_algo, error):
    """Snapshot ids carry the engine's snapshot namespace, which does not cover
    the store's `cache_prefix` and does not exist for a non-cryptographic hash:
    refuse at startup rather than match other deployments' snapshots."""
    config = _engine_config(enable_snapshot=True, cache_prefix=cache_prefix)
    config.cache_config.prefix_caching_hash_algo = hash_algo
    with pytest.raises(ValueError, match=error):
        _engine_scheduler(config)


def test_snapshot_mode_refuses_attention_without_saved_states():
    """Sliding-window models without Mamba layers have a `state` layout but no
    state to commit snapshots at: refuse at startup rather than turn every
    store lookup into a miss."""
    config = _engine_config(enable_snapshot=True)
    with pytest.raises(ValueError, match="sliding-window"):
        _engine_scheduler(config, specs=("full", "sliding_window"))


def test_capacity_only_instance_ignores_snapshot_mode():
    """Like its worker, a consumer that neither looks up nor saves ignores
    `enable_snapshot`."""
    config = _engine_config(enable_snapshot=True, enable_lookup=False)
    config.kv_transfer_config.kv_role = "kv_consumer"
    scheduler = _engine_scheduler(config)
    assert not scheduler.connector.connector_scheduler.snapshot_mode


@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_consumer"])
def test_snapshot_mode_refuses_the_store_as_pd_transport(kv_role):
    """A decode instance's snapshot lookup would miss the prefill instance's
    stored KV until its commits land, where main's per-key lookup finds it:
    snapshot mode runs only as kv_both (e.g. next to NIXL on a prefill
    instance), and says so at startup."""
    config = _engine_config(enable_snapshot=True)
    config.kv_transfer_config.kv_role = kv_role
    with pytest.raises(ValueError, match="kv_both"):
        _engine_scheduler(config)


@contextlib.contextmanager
def _lookup_channel(monkeypatch, store_worker):
    """A lookup client connected to a server over `store_worker`."""
    with tempfile.TemporaryDirectory(prefix="mc-", dir="/tmp") as rpc_dir:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", rpc_dir)
        config = VllmConfig(
            device_config=DeviceConfig("cpu"),
            kv_transfer_config=KVTransferConfig(
                kv_connector="MooncakeStoreConnector", kv_role="kv_both"
            ),
        )
        server = LookupKeyServer(store_worker, config)
        client = LookupKeyClient(config)
        try:
            yield client
        finally:
            server.running = False
            client._request((b"stop",), time.monotonic() + 5)
            server.thread.join(5)
            client.close()
            server.close()


def test_lookup_channel_carries_the_hint_and_its_use(monkeypatch):
    """The scheduler's lookup reaches worker rank 0 with the hint, and the
    master's `hint_used` comes back; without a hint the frames are main's."""
    store_worker = MagicMock()
    store_worker.lookup.side_effect = lambda n, hashes, hint: MooncakeLookupResult(
        hint, hint_used="resolved" if hint else ""
    )
    with _lookup_channel(monkeypatch, store_worker) as client:
        hashes = [b"h" * 32] * 4
        hinted = client.lookup("a", 64, hashes, hint_position=32)
        assert hinted == MooncakeLookupResult(32, hint_used="resolved")
        assert client.lookup("b", 64, hashes) == MooncakeLookupResult(0)
        assert [c.args[2] for c in store_worker.lookup.call_args_list] == [32, 0]
        # The reply's frames follow the request, whatever the master
        # answers: an unhinted lookup leaves no frame unread.
        store_worker.lookup.side_effect = lambda n, hashes, hint: MooncakeLookupResult(
            n, hint_used="fallback"
        )
        assert client.lookup("c", 48, hashes) == MooncakeLookupResult(48)
        assert not client.socket.getsockopt(zmq.RCVMORE)


@pytest.mark.parametrize("clear_rc", [0, -1])
def test_reset_drops_the_snapshot_namespace_before_remove_all(monkeypatch, clear_rc):
    """`remove_all` keeps every object a snapshot references, so the external
    reset first drops the engine's snapshots (and its queued commits);
    a failed drop fails the reset."""
    store = MagicMock()
    store.snapshot_clear.return_value = clear_rc
    worker = _snapshot_worker(store)
    worker.kv_send_thread = None
    worker._start_snapshot_committer()
    worker._snapshot_commit_queue.append(SnapshotCommit("r", 0, [16], []))
    try:
        with _lookup_channel(monkeypatch, worker) as client:
            assert client.reset() == (clear_rc == 0)
            assert not worker._snapshot_commit_queue
            calls = [c[0] for c in store.mock_calls]
            assert [c for c in calls if c in ("snapshot_clear", "remove_all")] == (
                ["snapshot_clear", "remove_all"][: 2 if clear_rc == 0 else 1]
            )
            store.snapshot_clear.assert_called_once_with("ns")
    finally:
        worker._snapshot_committer.shutdown(wait=True)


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


def _snapshot_worker(store, *, full_attention=False, ns="ns", attn_groups=()):
    """Rank 0 over the send thread's stores: attention blocks of 4 tokens,
    Mamba blocks of 16, hash blocks of 4. `attn_groups` replaces the attention
    group with `(block size, Store token database)` pairs and turns on partial
    hash hits."""
    thread = _make_partial_tail_send_thread(store)
    token_dbs = thread.token_databases
    if attn_groups:
        mamba_db = ChunkedTokenDatabase(
            _key_metadata(len(attn_groups)), chunk_size=16, hash_block_size=4
        )
        token_dbs = [db for _, db in attn_groups] + [mamba_db]
    groups = [
        make_kv_cache_group(
            [f"attention{i}"],
            AttentionSpec(
                block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
        )
        for i, block_size in enumerate([b for b, _ in attn_groups] or [4])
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
    worker.coord = MooncakeStoreCoordinator(
        groups, 16, 4, enable_partial_hash_hits=bool(attn_groups)
    )
    worker.token_dbs = token_dbs
    worker._lookup_key_prefixes = tuple(
        db.store_layout.lookup_key_prefixes([(0, 0, 0)]) for db in worker.token_dbs
    )
    worker.snapshot_mode = True
    worker._snapshot_layout = _layout(
        4 if full_attention else 16, 4, full_attention=full_attention, ns=ns
    )
    worker._snapshot_model_key = f"model-{ns}"
    worker._snapshot_hash_identity = {"hash_algo": "sha256", "none_hash": bytes(32)}
    worker._kv_connector_stats_lock = threading.Lock()
    worker.kv_connector_stats = MooncakeStoreConnectorStats()
    return worker


def _hashes(n=12):
    return [uuid.uuid4().bytes * 2 for _ in range(n)]


def test_commit_names_the_stored_kv_and_states():
    store = MagicMock()
    store.snapshot_commit_batch.return_value = [0, 0]
    worker = _snapshot_worker(store)
    hashes = _hashes()
    worker._commit_snapshots(SnapshotCommit("req-a", 16, [32, 48], hashes[:12]))
    (nodes,) = store.snapshot_commit_batch.call_args.args
    # Ids as snap/api names them, which routers and the master derive too.
    candidates = dict(snapshot_candidates(hashes, 49, worker._snapshot_layout))

    def node_id(n):
        return candidates[n]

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


def _key_metadata(group_id):
    return KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=group_id)


def _rank_local_db(chunk_size, group_id=0):
    """A rank-local Store chunk is the block (DCP: the DCP-sharded block)."""
    return ChunkedTokenDatabase(
        _key_metadata(group_id), chunk_size=chunk_size, hash_block_size=4
    )


def _commit_nodes(worker, positions, hashes, parent=16):
    worker.store.snapshot_commit_batch.return_value = [0] * len(positions)
    worker._commit_snapshots(SnapshotCommit("req-a", parent, positions, hashes))
    (nodes,) = worker.store.snapshot_commit_batch.call_args.args
    return [n["keys"] for n in nodes], [n["state_keys"] for n in nodes]


def _keys_of(worker, hashes, group_id=0):
    def keys(*ends):
        return [k for p in ends for k in worker._snapshot_keys(group_id, p, hashes)]

    return keys


def test_partial_tail_commits_with_the_state():
    """A node's partial last chunk is read only by a resume at that node (the
    child stores the whole chunk again), so it is committed with the node's
    state and is released when the master drops that state."""
    worker = _snapshot_worker(MagicMock(), attn_groups=[(8, _rank_local_db(8))])
    hashes = _hashes()
    kv, states = _keys_of(worker, hashes), _keys_of(worker, hashes, 1)
    # 28 and 44 end inside 8-token blocks: the child stores block 24..32 again.
    assert _commit_nodes(worker, [28, 44], hashes) == (
        [kv(24), kv(32, 40)],
        [states(28) + kv(28), states(44) + kv(44)],
    )


def test_only_the_partial_last_chunk_moves():
    """With Store chunks smaller than the block (Store TP), the chunks before
    the last are keyed as the child keys them, and so is a last chunk that
    ends on the chunk grid: those stay in keys. Every Store shard's key of the
    partial chunk moves."""
    layout = TPShardedStoreLayout(_key_metadata(0), 16, 4, 1, 2, 0, store_chunk_size=8)
    db = ChunkedTokenDatabase(_key_metadata(0), 8, 4, store_layout=layout)
    worker = _snapshot_worker(MagicMock(), attn_groups=[(16, db)])
    hashes = _hashes()
    kv, states = _keys_of(worker, hashes), _keys_of(worker, hashes, 1)
    assert len(kv(28)) == 4  # Two chunks of two shards.
    assert _commit_nodes(worker, [24, 28, 44], hashes) == (
        [kv(24), kv(28)[:2], kv(32) + kv(44)[:2]],
        [states(24), states(28) + kv(28)[2:], states(44) + kv(44)[2:]],
    )


def test_aligned_end_has_no_tail_to_move():
    """A block-aligned end's last block is the child's prefix: it stays in keys."""
    worker = _snapshot_worker(MagicMock(), attn_groups=[(8, _rank_local_db(8))])
    hashes = _hashes()
    kv, states = _keys_of(worker, hashes), _keys_of(worker, hashes, 1)
    assert _commit_nodes(worker, [32, 48], hashes) == (
        [kv(24, 32), kv(40, 48)],
        [states(32), states(48)],
    )


def test_each_attention_group_moves_its_own_tail():
    """Only a group whose last chunk ends off its chunk grid at `end` moves it."""
    worker = _snapshot_worker(
        MagicMock(),
        attn_groups=[(8, _rank_local_db(8)), (4, _rank_local_db(4, group_id=1))],
    )
    hashes = _hashes()
    kv8, kv4 = _keys_of(worker, hashes), _keys_of(worker, hashes, 1)
    states = _keys_of(worker, hashes, 2)
    assert _commit_nodes(worker, [28], hashes) == (
        [kv8(24) + kv4(20, 24, 28)],
        [states(28) + kv8(28)],
    )


def test_kv_prefix_nodes_keep_every_block_in_keys():
    """A kv_prefix node has no state: it is resumed from its keys alone, so all
    of its blocks stay in keys (its ends are on the block grid)."""
    worker = _snapshot_worker(
        MagicMock(), full_attention=True, attn_groups=[(8, _rank_local_db(8))]
    )
    hashes = _hashes()
    kv = _keys_of(worker, hashes)
    assert _commit_nodes(worker, [32, 48], hashes) == (
        [kv(24, 32), kv(40, 48)],
        [[], []],
    )


def test_full_attention_nodes_split_one_mask():
    """kv_prefix nodes take their blocks from one mask of the whole chain and
    alias the granularity positions inside them."""
    store = MagicMock()
    store.snapshot_commit_batch.return_value = [0, 0]
    worker = _snapshot_worker(store, full_attention=True)
    worker._snapshot_layout = _layout(16, 4, full_attention=True)
    hashes = _hashes()
    with patch.object(
        worker.coord, "snapshot_kv_blocks", wraps=worker.coord.snapshot_kv_blocks
    ) as masks:
        worker._commit_snapshots(SnapshotCommit("req-a", 0, [32, 48], hashes))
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
    store.snapshot_match.return_value = {
        "error": error,
        "m_tokens": 16,
        "hint_used": "walked",
    }
    store.snapshot_register.return_value = 0
    worker = _snapshot_worker(store)
    result = worker._snapshot_lookup(40, [b"h" * 32] * 8, hint_position=32)
    assert result == (
        MooncakeLookupResult(16, hint_used="walked")
        if error == 0
        else MooncakeLookupResult(0)
    )
    assert store.snapshot_match.call_args.args[:2] == ("ns", b"h" * 32 * 8)
    kwargs = store.snapshot_match.call_args.kwargs
    assert kwargs["touch"] and kwargs["hint_position"] == 32
    assert "hash_offset" not in kwargs
    assert store.snapshot_register.call_count == (2 if error == -1801 else 0)


def test_a_failed_match_is_logged_and_counted():
    """A match error is a miss, but not a silent one: it is counted in the
    connector's operation metrics and logged, at most once a minute."""
    store = MagicMock()
    store.snapshot_match.return_value = {"error": -600, "m_tokens": 0}
    worker = _snapshot_worker(store)
    with patch(f"{WORKER}.logger") as log:
        for _ in range(3):
            assert worker._snapshot_lookup(40, [b"h" * 32] * 8).hit_length == 0
    assert log.warning.call_count == 1
    stats = worker.get_kv_connector_stats()
    assert stats is not None
    assert stats.reduce()["snapshot_match_error_count"] == 3
    store.snapshot_match.return_value = {"error": 0, "m_tokens": 16}
    worker._snapshot_lookup(40, [b"h" * 32] * 8)
    stats = worker.get_kv_connector_stats()
    assert stats is not None and stats.data["snapshot_match"][0]["status"] == "ok"


def test_a_retry_whose_parent_reaches_the_chain_end_commits_nothing():
    """A rejected chain is retried on the parent looked up again; if a
    snapshot at the chain's last position already exists there is nothing
    left to commit, and that is no failure."""
    store = MagicMock()
    store.snapshot_commit_batch.return_value = [-1]
    store.snapshot_match.return_value = {"error": 0, "m_tokens": 32}
    worker = _snapshot_worker(store, full_attention=True)
    with patch(f"{WORKER}.logger") as log:
        worker._commit_snapshots(SnapshotCommit("req-a", 0, [32], _hashes()))
    log.warning.assert_not_called()
    assert store.snapshot_commit_batch.call_count == 1


def test_commit_queue_drops_the_oldest_when_full(monkeypatch):
    """Commits wait on worker rank 0 for a slow master without blocking the
    step: past the limit the oldest are dropped and counted."""
    monkeypatch.setattr(f"{WORKER}.SNAPSHOT_COMMIT_QUEUE_LIMIT", 2)
    release = threading.Event()
    committed = []

    def commit(nodes):
        release.wait(5)
        committed.append(nodes[-1]["position"])
        return [0] * len(nodes)

    store = MagicMock()
    store.snapshot_commit_batch.side_effect = commit
    worker = _snapshot_worker(store)
    worker._capacity_only, worker.can_put = False, True
    worker.kv_send_thread = MagicMock()
    worker._start_snapshot_committer()
    hashes = _hashes(16)
    try:
        for p in (16, 32, 48, 64):
            meta = MooncakeStoreConnectorMetadata(set(), set())
            meta.snapshot_commits = [SnapshotCommit(f"r{p}", 0, [p], hashes)]
            worker.wait_for_save(meta)
            if p == 16:  # Taken by the committer, which waits on the master.
                deadline = time.monotonic() + 5
                while not store.snapshot_commit_batch.called:
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
    finally:
        release.set()
        worker._snapshot_committer.shutdown(wait=True)
    assert committed == [16, 48, 64]
    stats = worker.get_kv_connector_stats()
    assert stats is not None
    assert [r["status"] for r in stats.data["snapshot_commit"]] == ["dropped"]


def _init_snapshot_worker(store):
    worker = _snapshot_worker(store)
    worker._kv_cache_config = None
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(served_model_name="model")
    )
    with patch(f"{WORKER}.get_store_snapshot_layout", return_value=_layout()):
        worker._init_snapshot_mode(vllm_config, {})
    worker._snapshot_committer.shutdown(wait=True)
    return worker


def test_a_master_rejecting_the_namespace_fails_at_startup():
    """A master without the snapshot API would otherwise cache nothing, and one
    that gave the namespace to other store keys would answer with snapshots
    this engine cannot load."""
    store = MagicMock()
    store.snapshot_register.return_value = -1802
    with pytest.raises(RuntimeError, match="rejected snapshot_register"):
        _init_snapshot_worker(store)
    assert store.snapshot_register.call_args.args[:2] == ("ns", "ns")


def test_a_model_key_conflict_only_warns():
    """The master allows one hash identity per model key; an engine of the
    same served model with another one (e.g. `--block-size`) still starts,
    and its own lookups match under its namespace."""
    store = MagicMock()
    store.snapshot_register.side_effect = lambda model_key, *a, **k: (
        0 if model_key == "ns" else -1802
    )
    with patch(f"{WORKER}.logger") as log:
        worker = _init_snapshot_worker(store)
    assert [c.args[:2] for c in store.snapshot_register.call_args_list] == [
        ("ns", "ns"),
        ("model", "ns"),
    ]
    assert log.warning.call_count == 1 and not log.error.called
    store.snapshot_match.return_value = {"error": 0, "m_tokens": 16}
    assert worker._snapshot_lookup(40, _hashes(8)).hit_length == 16
    assert store.snapshot_match.call_args.args[0] == "ns"


def test_a_namespace_lost_to_other_store_keys_turns_snapshots_off():
    """After a master restart, another engine may register the namespace first
    with other store keys: lookups and commits stop rather than load or offer
    keys of another layout."""
    store = MagicMock()
    store.snapshot_register.return_value = 0
    worker = _init_snapshot_worker(store)
    store.snapshot_register.return_value = -1802
    store.snapshot_match.return_value = {"error": -1801, "m_tokens": 0}
    assert worker._snapshot_lookup(40, _hashes(8)).hit_length == 0
    store.snapshot_match.return_value = {"error": 0, "m_tokens": 16}
    assert worker._snapshot_lookup(40, _hashes(8)).hit_length == 0
    assert store.snapshot_match.call_count == 1
    worker._commit_snapshots(SnapshotCommit("r", 0, [16], _hashes(8)))
    store.snapshot_commit_batch.assert_not_called()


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
    if worker._snapshot_layout.resume == "state":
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
    worker._commit_snapshots(SnapshotCommit("r", 0, [16], hashes))
    assert lookup() == 16
    missing = worker._snapshot_keys(0, 20, hashes)[0]
    _store_positions(worker, hashes, [32], skip={missing})
    worker._commit_snapshots(SnapshotCommit("r", 16, [32], hashes))
    assert lookup() == 16
    _store_positions(worker, hashes, [32])
    worker._commit_snapshots(SnapshotCommit("r", 16, [32], hashes))
    assert lookup() == 32
    assert lookup(hashes[:5] + _hashes(3)) == 16


@pytest.mark.parametrize("positions", [[32], [16, 32]])
def test_real_master_full_attention_resumes_inside_a_snapshot(real_store, positions):
    worker = _real_worker(real_store, full_attention=True)
    with patch(f"{WORKER}.logger") as log:
        worker._register_snapshot_namespace()  # as after a master restart
    log.error.assert_not_called()
    hashes = _hashes(8)
    _store_positions(worker, hashes, positions)
    worker._commit_snapshots(SnapshotCommit("r", 0, positions, hashes))
    other = hashes[:5] + _hashes(3)
    assert worker._snapshot_lookup(33, hashes).hit_length == 32
    assert worker._snapshot_lookup(33, other).hit_length == 20


def test_real_master_answers_the_hint_and_names_snapshot_ids(real_store):
    """The engine's lookup sends the hint and gets the master's verdict; the
    master names hits with snap/api's ids."""
    worker = _real_worker(real_store)
    hashes = _hashes(12)
    _store_positions(worker, hashes, [16, 32])
    worker._commit_snapshots(SnapshotCommit("r", 0, [16, 32], hashes))

    def lookup(hint):
        result = worker._snapshot_lookup(60, hashes, hint)
        return result.hit_length, result.hint_used

    assert lookup(0) == (32, "")
    assert lookup(16) == (32, "deeper")
    assert lookup(32) == (32, "resolved")
    # 48 is a valid hint (top is 48) with nothing committed there.
    assert lookup(48) == (32, "fallback")
    layout = worker._snapshot_layout
    match = real_store.snapshot_match(
        layout.namespace,
        b"".join(hashes),
        60,
        hash_algo=layout.hash_algo,
        hash_block_size=layout.hash_block_size,
        none_hash=layout.none_hash,
    )
    assert match["snapshot_id"] == dict(snapshot_candidates(hashes, 60, layout))[32]


def test_real_master_error_is_a_counted_miss(real_store):
    """The master answers a hash identity it did not register with an error
    code, which the lookup counts and turns into a miss."""
    worker = _real_worker(real_store)
    worker._snapshot_hash_identity = {"hash_algo": "sha256", "none_hash": b"x" * 32}
    assert worker._snapshot_lookup(40, _hashes(8)).hit_length == 0
    stats = worker.get_kv_connector_stats()
    assert stats is not None and stats.reduce()["snapshot_match_error_count"] == 1


def test_real_master_reset_drops_the_namespace(real_store):
    """`remove_all(force=True)` keeps every object a snapshot references, so
    the external reset first clears the engine's namespace; then the master
    matches nothing and the objects go."""
    worker = _real_worker(real_store)
    hashes = _hashes(8)
    _store_positions(worker, hashes, [16])
    worker._commit_snapshots(SnapshotCommit("r", 0, [16], hashes))
    assert worker._snapshot_lookup(40, hashes).hit_length == 16
    key = worker._snapshot_keys(0, 16, hashes)[0]
    assert real_store.remove_all(True) >= 0
    assert worker._snapshot_lookup(40, hashes).hit_length == 16
    worker._start_snapshot_committer()
    try:
        worker.clear_snapshots()
    finally:
        worker._snapshot_committer.shutdown(wait=True)
    assert worker._snapshot_lookup(40, hashes).hit_length == 0
    assert real_store.remove_all(True) >= 0
    assert not real_store.is_exist(key)


def test_real_master_refuses_a_namespace_for_other_store_keys(real_store):
    """The namespace does not cover the store's key layout: an engine whose
    keys differ (e.g. other Store layout settings) is refused at registration
    instead of matching snapshots it cannot load."""
    worker = _real_worker(real_store)
    other = _snapshot_worker(real_store, ns=worker._snapshot_layout.namespace)
    other._lookup_key_prefixes = tuple(
        tuple(f"other-layout{p}" for p in prefixes)
        for prefixes in worker._lookup_key_prefixes
    )
    assert other._register_snapshot_namespace() == -1802
    assert worker._register_snapshot_namespace() == 0
