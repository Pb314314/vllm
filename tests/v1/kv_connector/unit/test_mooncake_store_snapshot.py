# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix index mode of MooncakeStoreConnector (`"enable_prefix_index": true`).

Worker tests run the real adapter against `FakePrefixStore`, an in-memory
Mooncake store with its prefix index. The `real_store` tests need a Mooncake master at
`VLLM_TEST_MC_MASTER=host:port` (TCP) and its Python package on `PYTHONPATH`;
with a master without the prefix index they check the per-key fallback. The
eviction tests assume `--eviction_high_watermark_ratio=0.9`.
"""

import contextlib
import dataclasses
import functools
import itertools
import os
import sys
import tempfile
import threading
import time
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import msgspec
import pytest
import torch

from tests.v1.core.test_prefix_caching import _make_hybrid_kv_cache_config
from tests.v1.core.utils import sliding_window_layer
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    mamba_layer,
)
from tests.v1.kv_connector.unit.test_mooncake_store_hma_e2e import (
    _build_worker_with_dict_store,
    _DictStore,
    _minimal_vllm_config,
)
from tests.v1.kv_connector.unit.test_mooncake_store_hma_e2e import (
    _WorkerLookupClient as _KeysLookupClient,
)
from tests.v1.kv_connector.unit.test_mooncake_store_scheduler import (
    _make_bare_scheduler,
)
from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _make_partial_tail_send_thread,
    _make_store_req,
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
    create_vllm_config,
    set_mtp_config,
)
from vllm.config import DeviceConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKeys,
    LookupResult,
)
from vllm.distributed.kv_transfer.kv_connector.store.snapshot_layout import (
    SnapshotChain,
    SnapshotSaves,
    StoreSnapshotLayout,
    resume_masks,
    snapshot_id,
    snapshot_infos,
    snapshot_top,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    ChunkedTokenDatabase,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    RequestTracker,
    SnapshotCommit,
    per_key_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.kv_store import (
    MooncakeKVStore,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
    PoolKey,
    TPShardedStoreLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.metrics import (
    MooncakeStoreConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.prefix_index import (
    PrefixIndexStatus,
    PrefixNode,
    snapshot_prefix_index,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (
    INDEX_OFF,
    LEASE_MODE,
    LOOKUP_MODE,
    MATCH_MSG,
    PRESENCE_MSG,
    PROBE_MODE,
    RESP_OFF,
    encode_match,
    encode_presence,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (
    MooncakeStoreService,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
    LookupKeyClient,
    LookupKeyServer,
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
from vllm.v1.core.sched.output import KVConnectorBlockState
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

# ---------------------------------------------------------------------------
# Scheduler: commits follow the normal save jobs
# ---------------------------------------------------------------------------

WORKER = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker"
PREFIX_INDEX = (
    "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.prefix_index"
)
PREFIX_SNAPSHOT = "vllm.distributed.kv_transfer.kv_connector.store.snapshot_layout"
TABLES = ([1, 2, 3, 4, 5], [0, 7, 8, 9, 10])
FULL_TABLES = ([1, 2, 3, 4, 5],)


def _layout(granularity=16, hash_block_size=16, full_attention=False, ns="ns"):
    return StoreSnapshotLayout(
        namespace=ns,
        granularity=granularity,
        hash_block_size=hash_block_size,
        lookahead=0,
        resume="kv_prefix" if full_attention else "state",
    )


def _scheduler(*, snapshot=True, hit=0, full_attention=False, kv_unit=2048):
    """A 70-token prompt hashed in 16-token blocks, looked up with no local
    hit; the prefix index matches it at `hit`."""
    scheduler = _make_bare_scheduler()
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
        skip_reading_external_kv=False,
        shared_prefix_boundary=0,
    )
    scheduler._unfinished_requests["req-0"] = request
    scheduler._request_trackers["req-0"] = RequestTracker(
        "req-0", 0, ([], []), prefill_end_tokens=70
    )
    if snapshot:
        client: Any = scheduler.client
        client.match.return_value = hit
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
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


def _done(scheduler, meta, num_workers=1, failed=False):
    for job in meta.requests:
        scheduler.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                    completed_saves={job.store_job_id: num_workers},
                    failed_saves={job.store_job_id} if failed else set(),
                )
            )
        )


def _parent(commit):
    """The parent a commit's chain goes under first: a first declaration
    (no parent) tries the store hit."""
    return commit.store_hit if commit.parent is None else commit.parent


def _chains(meta):
    return [(_parent(c), c.positions) for c in meta.snapshot_commits]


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


@pytest.mark.parametrize(
    "junction,checkpoints",
    [
        (32, [[32], []]),
        (40, [[32], []]),  # on the snapshot grid
        # At the prompt's end the junction is the request's own resume point.
        (64, [[], []]),
        (0, [[], []]),
    ],
)
def test_a_shared_prefix_junction_commits_as_a_checkpoint(junction, checkpoints):
    """A junction a sibling resumes from and the prompt continues past is a
    checkpoint; the request's other positions, its deepest included, are
    tips, which a deeper commit supersedes."""
    scheduler = _scheduler()
    request = scheduler._unfinished_requests["req-0"]
    request.shared_prefix_boundary = junction
    _, second = _prefill(scheduler)
    last = _step(scheduler, done=True)
    assert _chains(second) + _chains(last) == [(0, [32]), (32, [64])]
    assert [c.checkpoints for c in second.snapshot_commits + last.snapshot_commits] == (
        checkpoints
    )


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
    request = scheduler._unfinished_requests["req-0"]
    meta = _step(scheduler, 0, 32, offers=[(1, 7, 32)])
    request.status = RequestStatus.PREEMPTED
    _step(scheduler, preempted=True)
    _done(scheduler, meta)
    assert not _step(scheduler, done=True).snapshot_commits
    assert not scheduler._snapshot_reqs


def test_a_job_a_rank_did_not_store_gets_no_credit():
    """A rank that failed (or skipped) a put reports the job failed: its
    positions are not committed, though every rank finished it."""
    scheduler = _scheduler()
    scheduler._num_workers = 2
    meta = _step(scheduler, 0, 32, offers=[(1, 7, 32)])
    _done(scheduler, meta, failed=True)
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


def test_the_store_answers_the_pass_from_its_match_until_discarded():
    """A lookup pass is answered from the pass's match: HIT for exactly the
    keys a resume there reads, every planned key kept, and no store call. A
    later pass with the same keys and match reuses the answer. Discarding the
    lookup (blocks allocated, or another source loads) drops only that
    answer: the request's chain still starts at the match."""
    scheduler = _scheduler(hit=32)
    client = scheduler.client
    store = MooncakeKVStore(_engine_config(), client, scheduler)
    request = scheduler._unfinished_requests["req-0"]
    hashes = request.block_hashes
    keys = KVKeys((0, 1), (16, 16), ([16, 32, 48], [16, 32, 48]), hashes, 16)
    answers = store.lookup("req-0", keys)
    assert answers is not None
    assert [r.name for r in answers] == [
        "HIT", "HIT", "MISS", "MISS", "HIT", "MISS"
    ]  # fmt: skip
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.kv_store.read_set"
    ) as read_set:
        assert store.lookup("req-0", keys) is answers
    read_set.assert_not_called()
    planned = KVKeys((0, 1), (16, 16), ([16, 32], [32]), hashes, 16)
    assert store.prepare_load("req-0", planned) == [True] * 3
    assert not client.lookup.called and not client.lease.called
    store.discard_lookup("req-0")
    assert scheduler.snapshot_matches == {}
    client.discard.assert_called_once_with("req-0")
    rec = scheduler._snapshot_reqs["req-0"]
    assert (rec.store_hit, rec.hit, rec.declared) == (32, 32, None)
    _, second = _prefill(scheduler)
    assert _chains(second) + _chains(_step(scheduler)) == [(32, [64])]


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
    assert scheduler._snapshot_layout.node_unit == 2064


def test_a_finish_time_handoff_commits_once_its_save_is_done():
    """A state handed off when the request finishes, with an earlier save
    still in flight, is committed only after both are done."""
    scheduler = _scheduler()
    request = scheduler._unfinished_requests["req-0"]
    _done(scheduler, _step(scheduler, 0, 32, offers=[(1, 7, 32)]))
    in_flight = _step(scheduler, 32, 38)
    request.num_computed_tokens = 70
    scheduler.register_finished_partial_tail(request, TABLES, [(1, 9, 64)])
    _done(scheduler, in_flight)
    handoff = _step(scheduler, done=True)
    _done(scheduler, handoff)
    assert _chains(_step(scheduler)) == [(32, [64])]


def test_sub_block_state_stays_in_hbm():
    """A state the core offers off the block grid (an exact shared-prefix
    junction) has no stored KV ending there: no node."""
    scheduler = _scheduler()
    scheduler._snapshot_layout = dataclasses.replace(
        scheduler._snapshot_layout, granularity=8
    )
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
            db = _worker_rank_local_db(
                KeyMetadata("test-model", 0, 0, 0, (0, 1), group_id=group_id),
                16,
                16,
                buffers=(group_id,),
            )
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


class _MissLookupClient:
    """A `LookupKeyClient` whose store holds no keys."""

    def lookup(self, req_id, keys, mode, non_block=False):
        return [LookupResult.MISS] * len(keys)

    def match(self, req_id, top, block_hashes, non_block=False):
        return 0

    def lease(self, req_id, keys, non_block=False):
        return [LookupResult.MISS] * len(keys)

    def discard(self, req_id):
        pass


def _engine_scheduler(
    config, client=None, specs=("full", "mamba"), retention_interval=None
):
    """The real `Scheduler` (by default of a hybrid model), with a stub store
    lookup."""
    kv_cache_config = _make_hybrid_kv_cache_config(16, 60, list(specs))
    kv_cache_config.prefix_cache_retention_interval = retention_interval
    # Resolved as the engine core does before it builds the scheduler.
    block_size, hash_block_size = resolve_kv_cache_block_sizes(kv_cache_config, config)
    kv_cache_config.hash_block_size = hash_block_size
    kv_cache_config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        kv_cache_config, config, block_size, hash_block_size
    )
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "scheduler.LookupKeyClient",
        return_value=client or _MissLookupClient(),
    ):
        return create_scheduler(config, num_blocks=60, kv_cache_config=kv_cache_config)


def _engine_run(
    snapshot,
    prompts,
    lookahead,
    client=None,
    reset=False,
    specs=("full", "mamba"),
    prefix_caching=True,
    max_tokens=3,
    on_scheduler=None,
    on_meta=None,
    retention_interval=None,
    **extra,
):
    """Serve `prompts` one after another through the real `Scheduler`, with
    every save job and store load reported done in its step; `reset` drops
    the HBM prefix cache between requests.
    `on_scheduler(scheduler)` runs once it is built; `on_meta(meta)` runs on
    each step's connector metadata and returns extra worker metadata fields.
    Returns each step's scheduled tokens and save jobs, the states the core
    offered, the commits and each request's final `kv_transfer_params`."""
    config = _engine_config(enable_prefix_index=snapshot, **extra)
    config.cache_config.enable_prefix_caching = prefix_caching
    if lookahead:
        set_mtp_config(config, lookahead)
    scheduler = _engine_scheduler(config, client, specs, retention_interval)
    if on_scheduler is not None:
        on_scheduler(scheduler)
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
        commits += [(c.req_id, _parent(c), c.positions) for c in meta.snapshot_commits]
        steps.append(
            (
                dict(output.num_scheduled_tokens),
                [(m.req_id, m.token_len_chunk, m.boundary_puts) for m in meta.requests],
            )
        )
        running = [scheduler.requests[r] for r in output.num_scheduled_tokens]
        done = {m.store_job_id: 1 for m in meta.requests}
        extra_meta = on_meta(meta) if on_meta is not None else {}
        engine_outputs = scheduler.update_from_output(
            output,
            create_model_runner_output(
                running,
                finished_recving={job.request_id for job in meta.loads} or None,
                kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                    completed_saves=done, **extra_meta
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
        prefix_index_kv_unit_tokens=64,
        save_decode_cache=save_decode_cache,
    )
    steps, _, commits, _ = run(True)
    main_steps, *_ = run(False)
    assert [s for s in steps if s != ({}, [])] == [
        s for s in main_steps if s != ({}, [])
    ]
    assert [end for _, jobs in steps for _, end, _ in jobs] == saves
    assert commits == chains


@pytest.mark.parametrize(
    "prompt_len,positions",
    [
        # Main stores only the window at the replay boundary (144); no other
        # position has its whole window stored.
        (150, [144]),
        # Every block is in the boundary window, so every position resumes.
        (70, [16, 32, 48, 64]),
    ],
)
def test_sliding_window_commits_where_main_stores_the_window(prompt_len, positions):
    """A sliding-window model without Mamba layers saves exactly as main does
    and commits the positions whose whole window main's store mask keeps."""
    run = functools.partial(
        _engine_run,
        prompts=[list(range(prompt_len))],
        lookahead=0,
        specs=("full", "sliding_window_large"),
        retention_interval=0,  # The engine's default.
        max_tokens=8,
    )
    steps, _, commits, _ = run(True)
    main_steps, _, main_commits, _ = run(False)
    idle = ({}, [])
    assert [s for s in steps if s != idle] == [s for s in main_steps if s != idle]
    assert not main_commits
    assert [p for _, _, chain in commits for p in chain] == positions


def test_a_window_counts_only_the_saves_of_its_own_generation():
    """A preempted request replays its outputs from 0 under a later replay
    boundary: until that generation saves the new boundary's window, only the
    windows the earlier generation stored are committed."""
    config = _engine_config(enable_prefix_index=True, save_decode_cache=True)
    scheduler = _engine_scheduler(
        config, specs=("full", "sliding_window_large"), retention_interval=0
    )
    layout = scheduler.connector.connector_scheduler._snapshot_layout
    hashes = [uuid.uuid4().bytes * 2 for _ in range(20)]
    # Generation 1 (prompt 150) saved through 176; generation 2 (boundary 176)
    # has saved its first 32 tokens.
    saved = {150: 176, 176: 32}

    def positions():
        saves = SnapshotSaves(hashes, 150, saved, set(), {}, done=False)
        chain = SnapshotChain(0, 0, 0, set(), set())
        return [r.end for r in snapshot_infos(saves, layout, chain)]

    assert positions() == [144]
    saved[176] = 176
    # Its boundaries: 175 (a resend, floored to 160) and 176.
    assert positions() == [144, 160, 176]


def test_store_commits_without_hbm_prefix_caching():
    """Without HBM prefix caching nothing stays cached locally, but the prompt
    is still committed to the store."""
    _, _, commits, _ = _engine_run(
        True,
        [list(range(70))],
        0,
        specs=("full",),
        prefix_caching=False,
        prefix_index_kv_unit_tokens=32,
    )
    assert commits == [("r0", 0, [32]), ("r0", 32, [64])]


@pytest.mark.parametrize(
    "cache_prefix,hash_algo,error",
    [("team-a", "sha256", "cache_prefix"), ("", "xxhash", "cryptographic")],
)
def test_snapshot_mode_refuses_ids_it_cannot_name(cache_prefix, hash_algo, error):
    """Snapshot ids carry the engine's snapshot namespace, which does not cover
    the store's `cache_prefix` and does not exist for a non-cryptographic hash:
    refuse at startup rather than match other deployments' snapshots."""
    config = _engine_config(enable_prefix_index=True, cache_prefix=cache_prefix)
    config.cache_config.prefix_caching_hash_algo = hash_algo
    with pytest.raises(ValueError, match=error):
        _engine_scheduler(config)


def test_capacity_only_instance_ignores_snapshot_mode():
    """Like its worker, a consumer that neither looks up nor saves ignores
    `enable_prefix_index`."""
    config = _engine_config(enable_prefix_index=True, enable_lookup=False)
    config.kv_transfer_config.kv_role = "kv_consumer"
    scheduler = _engine_scheduler(config)
    assert not scheduler.connector.connector_scheduler.snapshot_mode


def _rank0_socket_client(match_reply: bytes, **extra_config):
    """A real lookup client whose rank 0 answers every match with
    `match_reply` and finds every key, and the (tag, mode or top) frames of
    each request it sent."""
    with patch(f"{WORKER}.make_zmq_socket") as make_socket:
        client = LookupKeyClient(_engine_config(**extra_config))
    sock = make_socket.return_value
    sent: list[tuple[bytes, bytes]] = []

    def recv(flags=0):
        frames = sock.send_multipart.call_args[0][0]
        sent.append((frames[0], frames[1]))
        if frames[0] == MATCH_MSG:
            return match_reply
        num_keys = sum(len(ends) for _, _, ends in msgspec.msgpack.decode(frames[4]))
        return encode_presence([True] * num_keys)

    sock.recv.side_effect = recv
    return client, sent


@pytest.mark.parametrize("index_off", [False, True])
def test_selective_lease_applies_only_to_per_key_lookups(monkeypatch, index_off):
    """`VLLM_MOONCAKE_STORE_SELECTIVE_LEASE` is ignored in snapshot mode: the
    lookup is one leasing match and the load sends no lease. When rank 0's
    index is off, lookups are per key and it applies: a probe, then a lease
    of the keys the load reads."""
    monkeypatch.setenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "1")
    client, sent = _rank0_socket_client(RESP_OFF if index_off else encode_match(32))
    loaded = []

    def record_loads(meta):
        loaded.extend(key.end for job in meta.loads for key in job.keys)
        return {}

    try:
        _engine_run(True, [list(range(70))], 0, client=client, on_meta=record_loads)
    finally:
        client.close()
    top = (64).to_bytes(4, "big")
    if index_off:
        assert sent == [(MATCH_MSG, top), (PRESENCE_MSG, PROBE_MODE)] + [
            (PRESENCE_MSG, LEASE_MODE)
        ]
    else:
        assert sent == [(MATCH_MSG, top)]
    assert max(loaded) == (64 if index_off else 32)


def test_an_async_match_is_prefetched_once_and_reused():
    """With async lookups, the match the store prefetches for a new request is
    the one the request's first lookup pass waits on: rank 0 sees one match."""
    extra = dict(lookup_async=True, lookup_prefetch_limit=1)
    client, sent = _rank0_socket_client(encode_match(32), **extra)
    prefetch_match = client.prefetch_match
    started = []
    client.prefetch_match = lambda *args: started.append(prefetch_match(*args))
    loaded = []

    def record_loads(meta):
        loaded.extend(key.end for job in meta.loads for key in job.keys)
        return {}

    try:
        _engine_run(
            True, [list(range(70))], 0, client=client, on_meta=record_loads, **extra
        )
    finally:
        client.close()
    assert started == [True]
    assert sent == [(MATCH_MSG, (64).to_bytes(4, "big"))]
    assert max(loaded) == 32


def test_a_stale_async_match_is_asked_again(monkeypatch):
    """An async match is reused while it is fresh. Once it is older than
    `lookup_prefetch_ttl_s`, the next pass sends a new match, which leases the
    snapshot again (the lease stays held only with a TTL below the master's
    `--default_kv_lease_ttl`; the docs say so)."""
    client, sent = _rank0_socket_client(
        encode_match(32), lookup_async=True, lookup_prefetch_ttl_s=2.0
    )
    now = [100.0]
    monkeypatch.setattr(f"{WORKER}.time.monotonic", lambda: now[0])
    hashes = [bytes([i]) * 32 for i in range(4)]

    def match():
        while (m := client.match("r", 64, hashes, non_block=True)) is None:
            time.sleep(0.001)
        return m

    try:
        assert match() == 32
        now[0] += 1.5
        assert match() == 32
        assert len(sent) == 1
        now[0] += 1.0
        assert match() == 32
    finally:
        client.close()
    assert sent == [(MATCH_MSG, (64).to_bytes(4, "big"))] * 2


def _drafter_kv_cache_config():
    """Full attention and a DFlash drafter, whose hits read only a window
    before the request's last token (a `per_key` group)."""
    attention = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    drafter = DFlashSlidingWindowManager.layer_config(
        attention, sliding_window=16, num_speculative_tokens=1
    )
    return KVCacheConfig(
        num_blocks=60,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["layer0"], attention),
            make_kv_cache_group(["layer1"], drafter),
        ],
    )


def test_a_drafter_layout_looks_up_per_key():
    """A layout with a group that a snapshot cannot name (a DFlash drafter)
    declines snapshot mode: lookups are per key, nothing is matched or
    committed."""
    kv_cache_config = _drafter_kv_cache_config()
    assert per_key_group_ids(kv_cache_config) == [1]
    config = _engine_config(enable_prefix_index=True)
    block_size, hash_block_size = resolve_kv_cache_block_sizes(kv_cache_config, config)
    kv_cache_config.hash_block_size = hash_block_size
    kv_cache_config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        kv_cache_config, config, block_size, hash_block_size
    )
    client = MagicMock(wraps=_MissLookupClient())
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "scheduler.LookupKeyClient",
        return_value=client,
    ):
        scheduler = create_scheduler(
            config, num_blocks=60, kv_cache_config=kv_cache_config
        )
    connector: Any = scheduler.connector
    assert not connector.connector_scheduler.snapshot_mode
    assert connector.store_load_backend._scheduler is None
    params = SamplingParams(max_tokens=1)
    params.update_from_generation_config({}, EOS_TOKEN_ID)
    init_none_hash(sha256)
    scheduler.add_request(
        Request(
            request_id="r0",
            prompt_token_ids=list(range(70)),
            sampling_params=params,
            pooling_params=None,
            block_hasher=get_request_block_hasher(16, sha256, 0),
        )
    )
    meta = scheduler.schedule().kv_connector_metadata
    assert client.lookup.called and not client.match.called
    assert isinstance(meta, MooncakeStoreConnectorMetadata)
    assert not meta.snapshot_commits


def test_a_drafter_layout_is_logged_and_counted_on_rank_0():
    """Worker rank 0 of a `per_key` layout creates no index, marks no put
    pending, and says why once: a warning and a `prefix_index` operation
    with status `declined`."""
    vllm_config = _minimal_vllm_config()
    vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "enable_prefix_index": True
    }
    with (
        patch(f"{WORKER}.logger") as log,
        patch(f"{WORKER}.set_pending_protection") as pending,
    ):
        worker = _build_worker_with_dict_store(
            vllm_config, _drafter_kv_cache_config(), _DictStore()
        )
    assert not worker._prefix_index_enabled and not pending.called
    (warning,) = [c for c in log.warning.call_args_list if "per key" in c.args[0]]
    assert "DFlashSlidingWindowManager" in str(warning.args)
    assert _stat_statuses(worker, "prefix_index") == ["declined"]


@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_consumer"])
def test_snapshot_mode_refuses_the_store_as_pd_transport(kv_role):
    """A decode instance's snapshot lookup would miss the prefill instance's
    stored KV until its commits land, where main's per-key lookup finds it:
    snapshot mode runs only as kv_both (e.g. next to NIXL on a prefill
    instance), and says so at startup."""
    config = _engine_config(enable_prefix_index=True)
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


# ---------------------------------------------------------------------------
# The prefix index: an in-memory Mooncake store with its prefix index
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _FakeNode:
    parent: bytes
    has_tail: bool
    aliases: list[bytes]


@dataclasses.dataclass
class _FakeIndex:
    resume: str
    compat_token: bytes
    nodes: dict[bytes, _FakeNode] = dataclasses.field(default_factory=dict)

    def resolve(self, node_id):
        if node_id in self.nodes:
            return node_id
        return next((n for n, v in self.nodes.items() if node_id in v.aliases), None)

    def resumable(self, node_id):
        if self.resume == "tail":
            return node_id in self.nodes and self.nodes[node_id].has_tail
        return self.resolve(node_id) is not None


_NODE_FIELDS = {"id", "parent", "keys", "tail_keys", "aliases", "resumable"}
_NODE_KINDS = {"tip", "checkpoint"}


class FakePrefixStore(_DictStore):
    """A `MooncakeDistributedStore` with Mooncake's prefix index, at the
    binding level: fail-closed commits over the stored objects, idempotent
    ids, aliases (`node`), tails and segments (`tail`), strict node fields,
    packed match candidates and the entry and tail-window limits.
    `fail[op] = code` answers every `op` call (create, commit, match) with
    `code`; `supported=False` is a master older than the index,
    `enabled=False` one without `--enable_prefix_index`, `takes_kind=False`
    a binding before node kinds (superseded-first eviction)."""

    def __init__(self, max_node_entries=2048):
        super().__init__()
        self.indexes: dict[str, _FakeIndex] = {}
        self.enabled = True
        self.supported = True
        self.takes_kind = True
        self.max_node_entries = max_node_entries
        self.fail: dict[str, int] = {}
        self.calls: list[str] = []
        self.match_leases: list[bool] = []
        self.leased: list[bytes] = []
        self.committed: list[PrefixNode] = []

    def put(self, key, value, config=None):
        self._data[key] = value
        return 0

    def is_exist(self, key):
        return int(key in self._data)

    def remove_all(self, force=False):
        removed = len(self._data)
        self._data.clear()
        if force:
            self.indexes.clear()
        return removed

    def restart(self, enabled=True):
        """Indexes are soft state: a restarted master has none."""
        self.indexes.clear()
        self.enabled = enabled

    def evict(self, name, node_id):
        """Free a node and the nodes below it, as eviction does."""
        index = self.indexes[name]
        doomed = [node_id]
        while doomed:
            gone = doomed.pop()
            del index.nodes[gone]
            doomed += [n for n, v in index.nodes.items() if v.parent == gone]

    def _refusal(self, op, name):
        self.calls.append(op)
        if op in self.fail:
            return self.fail[op]
        if not self.supported:
            return -1012
        if not self.enabled:
            return -1800
        return 0 if op == "create" or name in self.indexes else -1801

    def create_prefix_index(self, name, resume="node", compat_token=b""):
        if code := self._refusal("create", name):
            return code
        index = self.indexes.setdefault(name, _FakeIndex(resume, compat_token))
        same = (index.resume, index.compat_token) == (resume, compat_token)
        return 0 if same else -1802

    def prefix_commit_batch(self, name, nodes):
        if code := self._refusal("commit", name):
            return [code] * len(nodes)
        fields = _NODE_FIELDS | ({"kind"} if self.takes_kind else set())
        if any(
            set(node) - fields or node.get("kind", "tip") not in _NODE_KINDS
            for node in nodes
        ):
            return [-600] * len(nodes)
        index = self.indexes[name]
        sent = [PrefixNode(**node) for node in nodes]
        self.committed += sent  # every node sent, committed or not
        codes = []
        for node in sent:
            codes.append(-1803 if any(codes) else self._commit(index, node))
        # A segment left without a committed child is dropped with the call.
        for node, code in zip(sent, codes):
            if (
                not node.resumable
                and code == 0
                and not any(v.parent == node.id for v in index.nodes.values())
            ):
                index.nodes.pop(node.id, None)
        return codes

    def _commit(self, index, node):
        assert all(isinstance(i, bytes) for i in (node.id, node.parent, *node.aliases))
        if (
            node.num_entries > self.max_node_entries
            or (node.tail_keys if index.resume == "node" else node.aliases)
            or any(len(a) != len(node.id) for a in node.aliases)
            or not (node.resumable or index.resume == "tail" and not node.tail_keys)
        ):
            return -600  # INVALID_PARAMS
        if (existing := index.nodes.get(node.id)) is not None and node.resumable:
            # A re-commit touches the node (its parent is not checked), or
            # gives a `tail` node without one its tail.
            if index.resume == "tail" and not existing.has_tail:
                if not set(node.tail_keys) <= self._data.keys():
                    return -704
                existing.has_tail = True
            return 0
        parent = index.resolve(node.parent) if node.parent else b""
        if parent is None:
            return -1803
        if not {*node.keys, *node.tail_keys} <= self._data.keys():
            return -704
        # As the master: a resumable node has a tail, even an empty one.
        index.nodes[node.id] = _FakeNode(parent, node.resumable, node.aliases)
        return 0

    def prefix_match(self, name, candidates, lease=True, id_len=0):
        self.match_leases.append(lease)
        packed = isinstance(candidates, bytes) and (
            not candidates or id_len and len(candidates) % id_len == 0
        )
        if code := self._refusal("match", name) if packed else -600:
            return {"code": code, "deepest_index": -1}
        ids = [candidates[i : i + id_len] for i in range(0, len(candidates), id_len)]
        index = self.indexes[name]
        deepest = max(
            (i for i in range(len(ids)) if index.resumable(ids[i])), default=-1
        )
        if lease and deepest >= 0:
            self.leased.append(ids[deepest])
        return {"code": 0, "deepest_index": deepest}


# ---------------------------------------------------------------------------
# Worker rank 0: lookups and commits
# ---------------------------------------------------------------------------


def _recording_store(put_rc=256):
    store = MagicMock()
    store.objects = set()
    store.batch_is_exist.side_effect = lambda keys: [
        int(k in store.objects) for k in keys
    ]

    def put(keys, *args):
        if put_rc > 0:
            store.objects.update(keys)
        return [put_rc] * len(keys)

    store.batch_put_from_multi_buffers.side_effect = put
    return store


def _snapshot_worker(
    store=None, *, full_attention=False, attn_groups=(), windows=None, group_ids=None
):
    """Rank 0 over the send thread's stores, before its prefix index is
    attached: attention blocks of 4 tokens, Mamba blocks of 16, hash blocks
    of 4. Its `key_presence` reads the store. `attn_groups` replaces the
    attention group with `(block size, Store token database)` pairs and turns
    on partial hash hits; `windows` maps an attention group to its sliding
    window; `group_ids` are the store groups' KV cache group ids."""
    store = store if store is not None else FakePrefixStore()
    thread = _make_partial_tail_send_thread(store)
    token_dbs = thread.token_databases
    if attn_groups:
        mamba_db = _worker_rank_local_db(_key_metadata(len(attn_groups)), 16, 4)
        token_dbs = [db for _, db in attn_groups] + [mamba_db]
    windows = windows or {}

    def attention(i, block_size):
        spec = AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
        if i in windows:
            spec = sliding_window_layer(spec, windows[i])
        return make_kv_cache_group([f"attention{i}"], spec)

    groups = [
        attention(i, block_size)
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
    worker.store_service = MooncakeStoreService(store)
    worker.store_replicate_config = SimpleNamespace(prefix_index_pending=True)
    worker._prefix_index_enabled = True
    worker.hash_block_size = 4
    worker.coord = MooncakeStoreCoordinator(
        groups, 16, 4, enable_partial_hash_hits=bool(attn_groups), group_ids=group_ids
    )
    worker._kv_cache_groups = groups
    worker.store_group_ids = {
        group_id: i for i, group_id in enumerate(group_ids or range(len(groups)))
    }
    worker.token_dbs = token_dbs[: len(groups)]
    worker._lookup_key_prefixes = tuple(
        db.store_layout.lookup_key_prefixes([(0, 0, 0)]) for db in worker.token_dbs
    )
    worker._capacity_only = False
    worker._kv_connector_stats_lock = threading.Lock()
    worker.kv_connector_stats = MooncakeStoreConnectorStats()
    return worker


def _worker_layout(full_attention=False, ns="ns"):
    granularity = 4 if full_attention else 16
    return _layout(granularity, 4, full_attention=full_attention, ns=ns)


def _attach(worker, *, full_attention=False, ns="ns", **attrs):
    """Attach the index `_init_prefix_index` creates (its compat token covers
    the worker's store keys), over the worker's store, whose binding takes
    node kinds unless `attrs` say otherwise."""
    layout = _worker_layout(full_attention, ns)
    prefixes = [p for ps in worker._lookup_key_prefixes for p in ps]
    index = snapshot_prefix_index(worker.store, layout, prefixes)
    for name, value in {"sends_kind": True, **attrs}.items():
        setattr(index, name, value)
    worker._attach_prefix_index(index, layout)
    return index


def _hashes(n=12):
    return [uuid.uuid4().bytes * 2 for _ in range(n)]


def _keys(worker, hashes, positions):
    """What the save jobs store for snapshots at `positions`: the KV up to
    the last one, and (hybrid) the state at each."""
    ends = range(4, positions[-1] + 1, 4)
    keys = [k for n in ends for k in worker._snapshot_keys(0, n, hashes)]
    if worker._snapshot_layout.resume == "state":
        keys += [k for p in positions for k in worker._snapshot_keys(1, p, hashes)]
    return keys


def _put(store, keys):
    for key in keys:
        if store.is_exist(key) != 1:
            assert store.put(key, b"x" * 1024) == 0


def _stored(worker, hashes, positions):
    _put(worker.store, _keys(worker, hashes, positions))


def _committed(worker, positions, hashes, parent=0):
    _stored(worker, hashes, positions)
    worker._commit_snapshots(SnapshotCommit("r", parent, positions, hashes))


def _resumes_at(worker, num_tokens, hashes):
    """The deepest committed snapshot a `num_tokens`-token request resumes
    at: a lease-free match of its candidates (the lookup matches only from
    the MATCH commit on). Read off `FakePrefixStore`'s index, so the check
    adds no store calls; a real master is probed through the worker."""
    index = worker._prefix_index
    top = snapshot_top(num_tokens, len(hashes), worker._snapshot_layout)
    positions, ids = worker._prefix_candidates(index, hashes, top)
    deepest = -1
    if positions and isinstance(worker.store, FakePrefixStore):
        fake = worker.store.indexes.get(index.name)
        deepest = max(
            (
                i
                for i, p in enumerate(positions)
                if fake is not None and fake.resumable(worker._snapshot_id(hashes, p))
            ),
            default=-1,
        )
    elif positions:
        reply = worker._prefix_match(index, ids, len(hashes[0]), lease=False)
        deepest = reply.deepest_index if reply is not None and reply.ok else -1
    return positions[deepest] if deepest >= 0 else 0


def _per_key_hit(worker, hashes, end):
    """Whether the per-key lookup (`key_presence`) finds every attention
    block up to `end`."""
    block_size = worker._kv_cache_groups[0].block_size
    ends = list(range(block_size, end + 1, block_size))
    keys = KVKeys((0,), (block_size,), (ends,), hashes, worker.coord.hash_block_size)
    present = worker.key_presence(keys, LOOKUP_MODE)
    return present is not None and all(present)


def _stat_statuses(worker, op):
    stats = worker.get_kv_connector_stats()
    return [] if stats is None else [r["status"] for r in stats.data.get(op, [])]


def _match(worker, num_tokens, hashes):
    """The scheduler's match for a `num_tokens`-token request."""
    top = snapshot_top(num_tokens, len(hashes), worker._snapshot_layout)
    return worker.snapshot_match(top, hashes)


def test_lookup_matches_the_deepest_snapshot():
    """A hit is the deepest committed snapshot of the prompt's candidates,
    leased for the load; a prompt that diverges matches its shared part, and
    an unknown one misses."""
    worker = _snapshot_worker()
    _attach(worker)
    store = worker.store
    hashes = _hashes(10)
    _committed(worker, [16, 32], hashes)
    assert _match(worker, 40, hashes) == 32
    assert store.leased == [worker._snapshot_id(hashes, 32)]
    assert _match(worker, 40, hashes[:5] + _hashes(5)) == 16
    assert _match(worker, 40, _hashes(10)) == 0
    # The engine computes the last token: a 32-token prompt resumes at 16.
    assert _match(worker, 32, hashes) == 16
    assert _stat_statuses(worker, "prefix_match") == ["ok"] * 4


def test_lookup_sends_the_deepest_candidates_that_fit():
    """Past the binding's match cap the shallowest candidates are cut, so the
    deepest snapshot still matches; a cap below one id sends none."""
    worker = _snapshot_worker()
    index = _attach(worker)
    hashes = _hashes(10)
    _committed(worker, [16, 32], hashes)
    index.max_match_bytes = len(hashes[0])
    assert _match(worker, 40, hashes) == 32
    index.max_match_bytes = len(hashes[0]) - 1
    assert _match(worker, 40, hashes) == 0


def test_a_match_that_raises_is_a_miss_with_its_reason():
    worker = _snapshot_worker()
    _attach(worker)
    worker.store.prefix_match = MagicMock(side_effect=RuntimeError("rpc timeout"))
    with patch(f"{WORKER}.logger") as log:
        assert _match(worker, 40, _hashes()) == 0
    assert worker._prefix_index is not None
    assert "RuntimeError: rpc timeout" in log.warning.call_args.args[1]
    assert _stat_statuses(worker, "prefix_match") == ["error"]


def test_the_match_crosses_the_lookup_channel(monkeypatch):
    """The scheduler's match reaches rank 0 under its own tag with the top and
    the request's hashes and returns the position; once rank 0's index is
    off, INDEX_OFF (the scheduler then looks up per key)."""
    worker = _snapshot_worker()
    _attach(worker)
    hashes = _hashes(10)
    _committed(worker, [16, 32], hashes)
    with _lookup_channel(monkeypatch, worker) as client:
        assert client.match("r", 32, hashes) == 32
        assert client.match("r", 28, hashes) == 16
        worker._prefix_index = None
        assert client.match("r", 32, hashes) == INDEX_OFF
    assert worker.store.match_leases == [True, True]


def test_a_parent_probe_sends_the_deepest_candidates_that_fit():
    """Past the binding's match cap the shallowest candidates are cut, so the
    probe for a chain's live parent still finds the deepest snapshot; a cap
    below one id sends none (the chain goes under the root)."""
    worker = _snapshot_worker()
    index = _attach(worker)
    hashes = _hashes(10)
    _committed(worker, [16, 32], hashes)
    job = SnapshotCommit("r", 48, [40], hashes)
    index.max_match_bytes = len(hashes[0])
    assert worker._live_snapshot_parent(index, job) == 32
    index.max_match_bytes = len(hashes[0]) - 1
    assert worker._live_snapshot_parent(index, job) == 0
    assert worker.store.match_leases == [False, False]


def test_commit_names_the_stored_kv_and_states():
    worker = _snapshot_worker()
    index = _attach(worker)
    store = worker.store
    hashes = _hashes()
    _committed(worker, [16], hashes)
    _stored(worker, hashes, [16, 32, 48])
    store.committed.clear()
    worker._commit_snapshots(SnapshotCommit("req-a", 16, [32, 48], hashes))
    # Ids are the block hashes ending at each snapshot; the index name is the
    # namespace, so they map to the ids the snapshot report names.
    ids = {p: hashes[p // 4 - 1] for p in (16, 32, 48)}
    for p, node_id in ids.items():
        assert f"{index.name}/{node_id.hex()}" == snapshot_id(index.name, hashes, p, 4)

    def kv_keys(*ends):
        return [k for p in ends for k in worker._snapshot_keys(0, p, hashes)]

    assert store.committed == [
        PrefixNode(
            ids[32],
            ids[16],
            kv_keys(20, 24, 28, 32),
            worker._snapshot_keys(1, 32, hashes),
            kind="tip",
        ),
        PrefixNode(
            ids[48],
            ids[32],
            kv_keys(36, 40, 44, 48),
            worker._snapshot_keys(1, 48, hashes),
            kind="tip",
        ),
    ]
    assert _stat_statuses(worker, "prefix_commit") == ["ok", "ok"]


def test_full_attention_nodes_split_one_mask():
    """kv_prefix nodes take their blocks from one mask of the whole chain and
    alias the granularity positions inside them."""
    worker = _snapshot_worker(full_attention=True)
    _attach(worker, full_attention=True)
    worker._snapshot_layout = dataclasses.replace(
        worker._snapshot_layout, granularity=16
    )
    hashes = _hashes()
    with patch(f"{PREFIX_SNAPSHOT}.resume_masks", wraps=resume_masks) as masks:
        worker._commit_snapshots(SnapshotCommit("req-a", 0, [32, 48], hashes))
    assert masks.call_count == 1
    committed = worker.store.committed
    assert [len(n.keys) for n in committed] == [8, 4]
    assert [len(n.aliases) for n in committed] == [1, 0]
    assert all(not n.tail_keys for n in committed)


def test_full_attention_nodes_fit_mooncakes_entries_per_node():
    """A kv_prefix node over Mooncake's entries per node (keys and aliases)
    is split at positions inside it, so the long first save of a prompt
    still commits; every position stays resumable."""
    worker = _snapshot_worker(FakePrefixStore(max_node_entries=6), full_attention=True)
    _attach(worker, full_attention=True, max_node_entries=6)
    hashes = _hashes(10)
    _committed(worker, [32], hashes)
    committed = worker.store.committed
    assert [n.id for n in committed] == [
        worker._snapshot_id(hashes, p) for p in (12, 24, 32)
    ]
    assert max(n.num_entries for n in committed) <= 6
    assert _stat_statuses(worker, "prefix_commit") == ["ok"]
    assert _resumes_at(worker, 33, hashes) == 32
    assert _resumes_at(worker, 33, hashes[:5] + _hashes(5)) == 20


def test_a_long_hybrid_step_commits_as_segments():
    """A hybrid node can only end where a state is saved, so a step over
    Mooncake's entries per node commits its first keys as segments (never a
    match), each the parent of the next, and the rest with the state as the
    node, in the same call."""
    worker = _snapshot_worker()
    _attach(worker, max_node_entries=5)
    store = worker.store
    hashes = _hashes(16)
    _committed(worker, [16], hashes)  # 4 KV keys and a state
    _stored(worker, hashes, [16, 48, 64])
    calls = store.calls.count("commit")
    # 8 KV keys and a state, then 4 and a state. The step's node carries
    # its kind; a segment's does not matter.
    worker._commit_snapshots(SnapshotCommit("r", 16, [48, 64], hashes, [48]))
    assert store.calls.count("commit") == calls + 1
    ids = [worker._snapshot_id(hashes, p) for p in (16, 48, 64)]
    assert [
        (n.id, n.parent, len(n.keys), len(n.tail_keys), n.resumable, n.kind)
        for n in store.committed[-3:]
    ] == [
        (ids[1] + b"#0", ids[0], 5, 0, False, None),
        (ids[1], ids[1] + b"#0", 3, 1, True, "checkpoint"),
        (ids[2], ids[1], 4, 1, True, "tip"),
    ]
    assert _resumes_at(worker, 68, hashes) == 64
    # A segment is no match: a prompt that diverges inside the step resumes
    # at its parent.
    assert _resumes_at(worker, 68, hashes[:10] + _hashes(6)) == 16
    assert _stat_statuses(worker, "prefix_commit") == ["ok", "ok"]


def _key_metadata(group_id):
    return KeyMetadata("test-model", 0, 0, 0, (0, 2), group_id=group_id)


def _rank_local_db(chunk_size, group_id=0):
    """A rank-local Store chunk is the block (DCP: the DCP-sharded block)."""
    return _worker_rank_local_db(_key_metadata(group_id), chunk_size, 4)


def _node_keys(worker, positions, hashes, full_attention=False):
    """The keys and tail keys of the nodes committed for `positions`, on a
    chain whose parent is at 16."""
    index = _attach(worker, full_attention=full_attention)
    job = SnapshotCommit("r", 16, positions, hashes)
    nodes = worker._snapshot_nodes(index, job, 16)
    return [n.keys for n in nodes], [n.tail_keys for n in nodes]


def _keys_of(worker, hashes, group_id=0):
    def keys(*ends):
        return [k for p in ends for k in worker._snapshot_keys(group_id, p, hashes)]

    return keys


def test_partial_tail_commits_with_the_tail():
    """A node's partial last chunk is read only by a resume at that node (the
    child stores the whole chunk again), so it is committed in the node's tail
    and is released when the master drops that tail."""
    worker = _snapshot_worker(attn_groups=[(8, _rank_local_db(8))])
    hashes = _hashes()
    kv, states = _keys_of(worker, hashes), _keys_of(worker, hashes, 1)
    # 28 and 44 end inside 8-token blocks: the child stores block 24..32 again.
    assert _node_keys(worker, [28, 44], hashes) == (
        [kv(24), kv(32, 40)],
        [states(28) + kv(28), states(44) + kv(44)],
    )


def test_only_the_partial_last_chunk_moves():
    """With Store chunks smaller than the block (Store TP), the chunks before
    the last are keyed as the child keys them, and so is a last chunk that
    ends on the chunk grid: those stay in keys. Every Store shard's key of the
    partial chunk moves."""
    layout = TPShardedStoreLayout(_key_metadata(0), 16, 4, 1, 2, 0, store_chunk_size=8)
    db = ChunkedTokenDatabase(_key_metadata(0), 8, store_layout=layout)
    worker = _snapshot_worker(attn_groups=[(16, db)])
    hashes = _hashes()
    kv, states = _keys_of(worker, hashes), _keys_of(worker, hashes, 1)
    assert len(kv(28)) == 4  # Two chunks of two shards.
    assert _node_keys(worker, [24, 28, 44], hashes) == (
        [kv(24), kv(28)[:2], kv(32) + kv(44)[:2]],
        [states(24), states(28) + kv(28)[2:], states(44) + kv(44)[2:]],
    )


def test_aligned_end_has_no_tail_to_move():
    """A block-aligned end's last block is the child's prefix: it stays in keys."""
    worker = _snapshot_worker(attn_groups=[(8, _rank_local_db(8))])
    hashes = _hashes()
    kv, states = _keys_of(worker, hashes), _keys_of(worker, hashes, 1)
    assert _node_keys(worker, [32, 48], hashes) == (
        [kv(24, 32), kv(40, 48)],
        [states(32), states(48)],
    )


def test_each_attention_group_moves_its_own_tail():
    """Only a group whose last chunk ends off its chunk grid at `end` moves it."""
    worker = _snapshot_worker(
        attn_groups=[(8, _rank_local_db(8)), (4, _rank_local_db(4, group_id=1))]
    )
    hashes = _hashes()
    kv8, kv4 = _keys_of(worker, hashes), _keys_of(worker, hashes, 1)
    states = _keys_of(worker, hashes, 2)
    assert _node_keys(worker, [28], hashes) == (
        [kv8(24) + kv4(20, 24, 28)],
        [states(28) + kv8(28)],
    )


def test_a_window_commits_whole_in_the_tail():
    """A sliding window is read only by a resume at its node: the whole window
    goes in the tail, including blocks before the parent, so a window block a
    neighbour shares stays stored while either tail holds it and is released
    with the last one."""
    worker = _snapshot_worker(
        attn_groups=[(4, _rank_local_db(4)), (4, _rank_local_db(4, group_id=1))],
        windows={1: 24},
    )
    hashes = _hashes()
    kv, window = _keys_of(worker, hashes), _keys_of(worker, hashes, 1)
    states = _keys_of(worker, hashes, 2)
    # 24 tokens attend 6 blocks: the window at 32 starts at 12, before 16.
    assert _node_keys(worker, [32, 48], hashes) == (
        [kv(20, 24, 28, 32), kv(36, 40, 44, 48)],
        [
            states(32) + window(12, 16, 20, 24, 28, 32),
            states(48) + window(28, 32, 36, 40, 44, 48),
        ],
    )


def test_a_window_over_the_entry_cap_stays_with_the_keys():
    """A window that would take the tail past Mooncake's entries per node is
    committed with the node's keys, which segments carry, so the node is not
    rejected."""
    worker = _snapshot_worker(
        attn_groups=[(4, _rank_local_db(4)), (4, _rank_local_db(4, group_id=1))],
        windows={1: 24},
    )
    index = _attach(worker)
    index.max_node_entries = 5
    hashes = _hashes()
    kv, window = _keys_of(worker, hashes), _keys_of(worker, hashes, 1)
    states = _keys_of(worker, hashes, 2)
    nodes = worker._snapshot_nodes(index, SnapshotCommit("r", 16, [32], hashes), 16)
    assert all(n.num_entries <= 5 for n in nodes)
    assert nodes[-1].tail_keys == states(32)
    assert [k for n in nodes for k in n.keys] == window(12, 16, 20, 24, 28, 32) + kv(
        20, 24, 28, 32
    )


def test_kv_prefix_nodes_keep_every_block_in_keys():
    """A kv_prefix node has no tail: it is resumed from its keys alone, so all
    of its blocks stay in keys (its ends are on the block grid)."""
    worker = _snapshot_worker(full_attention=True, attn_groups=[(8, _rank_local_db(8))])
    hashes = _hashes()
    kv = _keys_of(worker, hashes)
    assert _node_keys(worker, [32, 48], hashes, full_attention=True) == (
        [kv(24, 32), kv(40, 48)],
        [[], []],
    )


def test_a_segmented_step_keeps_its_partial_tail_on_the_node():
    """A step split into segments commits its partial last chunk in the
    final node's tail, never in a segment, and it counts toward the node's
    entries as a tail key does."""
    worker = _snapshot_worker(attn_groups=[(8, _rank_local_db(8))])
    _attach(worker, max_node_entries=2)
    store = worker.store
    hashes = _hashes()
    kv, states = _keys_of(worker, hashes), _keys_of(worker, hashes, 1)
    _put(store, kv(8, 16, 24, 32, 40, 44) + states(44))
    worker._commit_snapshots(SnapshotCommit("r", 0, [44], hashes))
    node_id = worker._snapshot_id(hashes, 44)
    assert [(n.id, n.keys, n.tail_keys, n.resumable) for n in store.committed] == [
        (node_id + b"#0", kv(8, 16), [], False),
        (node_id + b"#1", kv(24, 32), [], False),
        (node_id + b"#2", kv(40), [], False),
        (node_id, [], states(44) + kv(44), True),
    ]
    assert _stat_statuses(worker, "prefix_commit") == ["ok"]


@pytest.mark.parametrize("full_attention", [False, True])
def test_nodes_key_members_by_their_kv_cache_group(full_attention):
    """Members name KV cache groups (`KVKey.group_id`), which the worker maps
    to its store groups: a store that skips KV cache groups (e.g. the QSA
    ring) commits the same nodes."""
    hashes = _hashes()
    committed = []
    for group_ids in (None, (1, 3)[: 1 if full_attention else 2]):
        worker = _snapshot_worker(full_attention=full_attention, group_ids=group_ids)
        _attach(worker, full_attention=full_attention)
        _committed(worker, [16, 32], hashes, parent=None)
        committed.append(worker.store.committed)
    assert committed[0] and committed[1] == committed[0]


@pytest.mark.parametrize("full_attention", [False, True])
def test_each_node_commits_with_its_kind(full_attention):
    worker = _snapshot_worker(full_attention=full_attention)
    _attach(worker, full_attention=full_attention)
    hashes = _hashes()
    _stored(worker, hashes, [16, 32])
    worker._commit_snapshots(SnapshotCommit("r", 0, [16, 32], hashes, [16]))
    assert [n.kind for n in worker.store.committed] == ["checkpoint", "tip"]
    assert _resumes_at(worker, 40, hashes) == 32


@pytest.mark.parametrize("takes_kind", [True, False])
def test_node_kinds_are_sent_iff_the_binding_exports_them(takes_kind):
    """A Mooncake before node kinds (superseded-first eviction) refuses a
    commit that names one and has no `PREFIX_INDEX_NODE_KINDS`: nodes are
    committed without a kind, in one call."""
    worker = _snapshot_worker()
    store = worker.store
    store.takes_kind = takes_kind
    exports = {"PREFIX_INDEX_NODE_KINDS": ("tip", "checkpoint")} if takes_kind else {}
    binding = SimpleNamespace(import_module=lambda _: SimpleNamespace(**exports))
    layout = _worker_layout(False, "ns")
    prefixes = [p for ps in worker._lookup_key_prefixes for p in ps]
    with patch(f"{PREFIX_INDEX}.importlib", binding):
        index = snapshot_prefix_index(store, layout, prefixes)
    assert index.sends_kind is takes_kind
    worker._attach_prefix_index(index, layout)
    hashes = _hashes()
    _stored(worker, hashes, [16, 32])
    worker._commit_snapshots(SnapshotCommit("r", 0, [16, 32], hashes, [16]))
    assert store.calls.count("commit") == 1
    kinds = ["checkpoint", "tip"] if takes_kind else [None, None]
    assert [n.kind for n in store.committed] == kinds
    assert _resumes_at(worker, 40, hashes) == 32


def test_a_commit_at_the_tenant_node_cap_is_rejected():
    """`LIMIT` on a commit means the tenant holds as many nodes as allowed:
    the commit is rejected (counted, warned), the index stays on, and
    commits land again once eviction frees room."""
    worker = _snapshot_worker()
    _attach(worker)
    store = worker.store
    hashes = _hashes()
    store.fail["commit"] = -1804
    with patch(f"{WORKER}.logger") as log:
        _committed(worker, [16], hashes)
    assert worker._prefix_index is not None
    assert "LIMIT" in log.warning.call_args.args[0] % log.warning.call_args.args[1:]
    del store.fail["commit"]
    _committed(worker, [16], hashes)
    assert _resumes_at(worker, 40, hashes) == 16
    assert _stat_statuses(worker, "prefix_commit") == ["rejected", "ok"]


def test_a_commit_names_every_ranks_keys():
    """With TP 2 and two PP stages, rank 0's nodes name the keys of every
    rank and stage, the same keys the per-key lookup checks."""
    worker = _snapshot_worker(full_attention=True)
    worker._lookup_key_prefixes = (
        tuple(
            PoolKey.build_prefix(KeyMetadata("test-model", tp, 0, 0, layers))
            for layers in ((0, 2), (2, 4))
            for tp in (0, 1)
        ),
    )
    _attach(worker, full_attention=True)
    hashes = _hashes(8)
    worker._commit_snapshots(SnapshotCommit("r", 0, [16], hashes))
    (node,) = worker.store.committed
    assert sorted(node.keys) == sorted(
        PoolKey.build_key_string(prefix, bytes(hashes[i]).hex())
        for prefix in worker._lookup_key_prefixes[0]
        for i in range(4)
    )
    assert len(node.keys) == 16


def test_commit_is_fail_closed():
    """A node naming a key the store does not hold (a failed or evicted put)
    is rejected with the nodes below it, counted, logged and not retried;
    the snapshot above it stays."""
    worker = _snapshot_worker()
    _attach(worker)
    store = worker.store
    hashes = _hashes()
    _committed(worker, [16], hashes)
    _stored(worker, hashes, [32, 48])
    del store._data[worker._snapshot_keys(0, 20, hashes)[0]]
    with patch(f"{WORKER}.logger") as log:
        worker._commit_snapshots(SnapshotCommit("r", 16, [32, 48], hashes))
    assert store.calls.count("commit") == 2 and store.calls.count("match") == 0
    assert _resumes_at(worker, 60, hashes) == 16
    assert _stat_statuses(worker, "prefix_commit") == ["ok", "rejected"]
    assert log.warning.call_count == 1


def test_a_chain_whose_parent_is_gone_is_retried_on_a_live_one():
    """The chain's parent was evicted since: probe (without a lease) for the
    deepest snapshot still there and commit the chain again from it."""
    worker = _snapshot_worker()
    _attach(worker)
    store = worker.store
    hashes = _hashes()
    _committed(worker, [16, 32], hashes)
    store.evict("ns", worker._snapshot_id(hashes, 32))
    _committed(worker, [48], hashes, parent=32)
    assert store.match_leases == [False]
    assert [n.parent for n in store.committed[-2:]] == [
        worker._snapshot_id(hashes, 32),
        worker._snapshot_id(hashes, 16),
    ]
    assert _resumes_at(worker, 60, hashes) == 48
    stats = worker.get_kv_connector_stats().data
    assert stats["prefix_commit"][-1]["status"] == "ok"
    assert [r["status"] for r in stats["prefix_probe"]] == ["ok"]


def test_a_retry_whose_parent_reaches_the_chain_end_commits_nothing():
    """If the probe finds a snapshot at the chain's last position, there is
    nothing left to commit, and that is no failure."""
    worker = _snapshot_worker()
    _attach(worker)
    store = worker.store
    hashes = _hashes()
    _committed(worker, [48], hashes)  # by another request
    with patch(f"{WORKER}.logger") as log:
        worker._commit_snapshots(SnapshotCommit("r", 16, [32, 48], hashes))
    log.warning.assert_not_called()
    assert store.match_leases == [False]
    assert worker._snapshot_id(hashes, 32) not in store.indexes["ns"].nodes


# ---------------------------------------------------------------------------
# When the prefix index is unavailable: the per-key lookup
# ---------------------------------------------------------------------------


def _foreign_engine(store):
    """An engine whose store keys differ (e.g. other Store layout settings)."""
    other = _snapshot_worker(store)
    other._lookup_key_prefixes = tuple(
        tuple(f"other-layout{p}" for p in prefixes)
        for prefixes in other._lookup_key_prefixes
    )
    return _attach(other)


def _assert_per_key(worker, log, reason):
    """The index is off with one warning naming `reason`; this rank stops
    marking puts pending and reports it once; commits stop, and the per-key
    lookup still finds the stored keys."""
    store = worker.store
    assert worker._prefix_index is None
    warnings = [c for c in log.warning.call_args_list if "unavailable" in c.args[0]]
    assert len(warnings) == 1 and reason in str(warnings[0].args)
    assert not getattr(worker.store_replicate_config, "prefix_index_pending", 0)
    worker.kv_send_thread = MagicMock()
    worker.kv_send_thread.take_completed_saves.return_value = {}
    worker.kv_send_thread.take_failed_saves.return_value = set()
    assert worker.build_connector_worker_meta().prefix_index_off
    assert worker.build_connector_worker_meta() is None
    hashes = _hashes()
    _stored(worker, hashes, [16, 32])
    calls = list(store.calls)
    assert _per_key_hit(worker, hashes, 32) and not _per_key_hit(worker, hashes, 36)
    assert _match(worker, 40, hashes) is None
    meta = MooncakeStoreConnectorMetadata(set())
    meta.snapshot_commits = [SnapshotCommit("r", 0, [16], hashes)]
    worker._capacity_only, worker.can_put = False, True
    worker.wait_for_save(meta)
    assert store.calls == calls


@pytest.mark.parametrize(
    "case,reason",
    [
        ("old-client", "predates the prefix index"),
        ("old-master", "predates the prefix index"),
        ("disabled", "--enable_prefix_index"),
        ("conflict", "other store keys"),
        ("limit", "as many prefix indexes as allowed"),
        ("raises", "RuntimeError: connection reset"),
    ],
)
def test_startup_falls_back_to_the_per_key_lookup(case, reason):
    store: Any = _DictStore() if case == "old-client" else FakePrefixStore()
    worker = _snapshot_worker(store)
    if case == "old-master":
        store.supported = False
    elif case == "disabled":
        store.enabled = False
    elif case == "conflict":
        _foreign_engine(store)
    elif case == "limit":
        store.fail["create"] = -1804
    elif case == "raises":
        store.create_prefix_index = MagicMock(
            side_effect=RuntimeError("connection reset")
        )
    if case == "old-client":
        worker.store_replicate_config = SimpleNamespace()  # no pending option
        store.calls = []
        store.put = lambda key, value: store._data.update({key: value}) or 0
        store.is_exist = lambda key: int(key in store._data)
    with patch(f"{WORKER}.logger") as log:
        _attach(worker)
        _assert_per_key(worker, log, reason)


@pytest.mark.parametrize("by_a_peer", [False, True])
def test_a_lost_index_is_created_again(by_a_peer):
    """A master restart loses the index (it is soft state): the next commit
    gets NOT_FOUND and creates it again, unless an engine with the same store
    keys created it first; either way this engine keeps using it."""
    worker = _snapshot_worker()
    _attach(worker)
    store = worker.store
    hashes = _hashes()
    _committed(worker, [16], hashes)
    store.restart()
    if by_a_peer:
        _attach(_snapshot_worker(store))
    assert _resumes_at(worker, 40, hashes) == 0
    with patch(f"{WORKER}.logger") as log:
        _committed(worker, [16], hashes)
    assert _resumes_at(worker, 40, hashes) == 16
    log.warning.assert_not_called()
    assert store.calls.count("create") == 2
    assert worker._prefix_index is not None


def test_a_failed_recreate_is_retried_until_a_timeout(monkeypatch):
    """A re-create that fails (e.g. a master failover, or the binding raises)
    is no refusal: commits meanwhile fail and try it again, and the index
    stays on once it succeeds. Failing for `PREFIX_INDEX_RECREATE_TIMEOUT_S` turns
    it off."""
    clock = [1000.0]
    monkeypatch.setattr(f"{WORKER}.time.monotonic", lambda: clock[0])
    worker = _snapshot_worker()
    _attach(worker)
    store = worker.store
    hashes = _hashes()
    _committed(worker, [16], hashes)
    store.restart()
    store.fail["create"] = -900
    with patch(f"{WORKER}.logger") as log:
        _committed(worker, [16], hashes)
        clock[0] += 29
        _committed(worker, [16], hashes)
        del store.fail["create"]
        _committed(worker, [16], hashes)
    assert _resumes_at(worker, 40, hashes) == 16
    assert worker._prefix_index is not None and store.calls.count("create") == 4
    assert not [c for c in log.warning.call_args_list if "unavailable" in c.args[0]]
    assert "-900" in str(log.warning.call_args_list[0])
    store.restart()
    store.fail["create"] = -900
    with patch(f"{WORKER}.logger") as log:
        _committed(worker, [16], hashes)
        clock[0] += 30
        _committed(worker, [16], hashes)
        _assert_per_key(worker, log, "could not be created")


@pytest.mark.parametrize(
    "case,reason",
    [
        ("restarted-without-index", "--enable_prefix_index"),
        ("restarted-and-taken", "other store keys"),
    ],
)
def test_runtime_turns_the_index_off(case, reason):
    """A master restarted without the index (DISABLED), or one where an engine
    with other store keys created it before this one could (NOT_FOUND, then
    CONFLICT on the re-create): no commits from then on."""
    worker = _snapshot_worker()
    _attach(worker)
    store = worker.store
    hashes = _hashes()
    _committed(worker, [16], hashes)
    assert _resumes_at(worker, 40, hashes) == 16
    store.restart(enabled=case != "restarted-without-index")
    if case == "restarted-and-taken":
        store.fail["commit"] = -1801
        _foreign_engine(store)
    with patch(f"{WORKER}.logger") as log:
        _committed(worker, [32], hashes, parent=16)
        _assert_per_key(worker, log, reason)


def test_a_probe_that_raises_finds_no_parent_with_its_reason():
    """A chain whose parent is gone, with a parent probe that raises, is
    committed under the root; the index stays on."""
    worker = _snapshot_worker()
    _attach(worker)
    hashes = _hashes()
    worker.store.prefix_match = MagicMock(side_effect=RuntimeError("rpc timeout"))
    with patch(f"{WORKER}.logger") as log:
        _committed(worker, [48], hashes, parent=32)
    assert worker._prefix_index is not None
    (warning,) = log.warning.call_args_list
    assert "RuntimeError: rpc timeout" in warning.args[1]
    stats = worker.get_kv_connector_stats().data
    assert [r["status"] for r in stats["prefix_probe"]] == ["error"]
    assert stats["prefix_commit"][-1]["status"] == "ok"
    assert _resumes_at(worker, 60, hashes) == 48


def test_a_fallback_on_rank_0_restores_mains_path():
    """Once rank 0 reports the index off, the scheduler commits nothing more
    and tells every rank, which then puts as main does (no pending flag):
    the scheduled steps, the save jobs and the put configs equal main's."""
    prompts = [[7] * 40 + [50] * 30, [7] * 40 + [60] * 30]
    flags = []

    def off_at_first_step(meta):
        flags.append(meta.prefix_index_off)
        return {"prefix_index_off": len(flags) == 1}

    steps, _, commits, _ = _engine_run(True, prompts, 0, on_meta=off_at_first_step)
    main_steps, _, main_commits, _ = _engine_run(False, prompts, 0)
    idle = ({}, [])
    assert [s for s in steps if s != idle] == [s for s in main_steps if s != idle]
    assert commits == main_commits == []
    assert flags[0] is False and all(flags[1:])
    # Every rank: the scheduler's bit turns the pending flag off.
    rank = object.__new__(MooncakeStoreWorker)
    rank._capacity_only, rank.can_put = False, True
    rank._prefix_index_enabled = True
    rank.store_replicate_config = SimpleNamespace(prefix_index_pending=True)
    rank.kv_send_thread = MagicMock()
    meta = MooncakeStoreConnectorMetadata(set())
    meta.prefix_index_off = True
    rank.wait_for_save(meta)
    assert not rank.store_replicate_config.prefix_index_pending
    assert not rank._prefix_index_enabled


def test_reset_waits_for_the_commit_in_flight_then_removes_all(monkeypatch):
    """The external reset drops the queued commits and waits for the one in
    flight (so none lands after it), then `remove_all(force=True)` drops the
    objects and every prefix index of the tenant; the next commit creates the
    index again. A commit that hangs fails the reset instead of blocking the
    lookup server."""
    worker = _snapshot_worker()
    worker.kv_send_thread = None
    _attach(worker)
    store = worker.store
    hashes = _hashes()
    _committed(worker, [16], hashes)
    worker._snapshot_commit_queue.append(SnapshotCommit("r", 0, [16], hashes))
    try:
        with _lookup_channel(monkeypatch, worker) as client:
            assert client.reset()
        assert not worker._snapshot_commit_queue and not store._data
        assert not store.indexes
        with patch(f"{WORKER}.logger") as log:
            _committed(worker, [16], hashes)
        log.warning.assert_not_called()
        assert worker._prefix_index is not None and store.indexes
        assert _resumes_at(worker, 40, hashes) == 16
    finally:
        worker._snapshot_committer.shutdown(wait=True)


def test_reset_fails_if_a_commit_hangs(monkeypatch):
    monkeypatch.setattr(f"{WORKER}.PREFIX_INDEX_RESET_TIMEOUT_S", 0.5)
    release = threading.Event()
    worker = _snapshot_worker()
    worker.kv_send_thread = None
    _attach(worker)
    store = worker.store
    _put(store, ["k"])
    worker._snapshot_committer.submit(release.wait, 10)
    try:
        with _lookup_channel(monkeypatch, worker) as client:
            assert not client.reset()
        assert store._data
    finally:
        release.set()
        worker._snapshot_committer.shutdown(wait=True)


def test_commit_queue_drops_the_oldest_when_full(monkeypatch):
    """Commits wait on worker rank 0 for a slow master without blocking the
    step: past the limit the oldest are dropped and counted."""
    monkeypatch.setattr(f"{WORKER}.SNAPSHOT_COMMIT_QUEUE_LIMIT", 2)
    release, taken = threading.Event(), threading.Event()
    worker = _snapshot_worker()
    index = _attach(worker)
    commit = index.commit_batch

    def slow_commit(nodes):
        taken.set()
        release.wait(10)
        return commit(nodes)

    index.commit_batch = slow_commit
    worker._capacity_only, worker.can_put = False, True
    worker.kv_send_thread = MagicMock()
    hashes = _hashes(16)
    try:
        for p in (16, 32, 48, 64):
            meta = MooncakeStoreConnectorMetadata(set())
            meta.snapshot_commits = [SnapshotCommit(f"r{p}", 0, [p], hashes)]
            worker.wait_for_save(meta)
            if p == 16:  # Taken by the committer, which waits on the master.
                assert taken.wait(10)
    finally:
        release.set()
        worker._snapshot_committer.shutdown(wait=True)
    assert [n.id for n in worker.store.committed] == [
        worker._snapshot_id(hashes, p) for p in (16, 48, 64)
    ]
    assert _stat_statuses(worker, "prefix_commit").count("dropped") == 1


def test_a_commit_that_raises_does_not_stop_later_commits():
    """A bug in one commit's node building costs that commit only: it is
    counted and logged, and the committer keeps draining."""
    worker = _snapshot_worker()
    _attach(worker)
    worker._capacity_only, worker.can_put = False, True
    worker.kv_send_thread = MagicMock()
    hashes = _hashes(16)
    _put(worker.store, _keys(worker, hashes, [16, 32]))
    commit = worker._commit_snapshots

    def commit_or_raise(job):
        if job.req_id == "bad":
            raise IndexError("bad commit")
        commit(job)

    worker._commit_snapshots = commit_or_raise
    try:
        with patch(f"{WORKER}.logger") as log:
            for req_id, positions in (("bad", [16]), ("good", [16, 32])):
                meta = MooncakeStoreConnectorMetadata(set())
                meta.snapshot_commits = [SnapshotCommit(req_id, 0, positions, hashes)]
                worker.wait_for_save(meta)
                worker._snapshot_committer.submit(lambda: None).result(10)
    finally:
        worker._snapshot_committer.shutdown(wait=True)
    assert not worker._snapshot_committing
    assert _resumes_at(worker, 40, hashes) == 32
    assert _stat_statuses(worker, "prefix_commit") == ["error", "ok"]
    assert "bad commit" in str(log.warning.call_args_list)


def test_close_does_not_wait_for_a_hung_commit(monkeypatch):
    monkeypatch.setattr(f"{WORKER}.PREFIX_INDEX_CLOSE_TIMEOUT_S", 0.2)
    release = threading.Event()
    worker = _snapshot_worker()
    index = _attach(worker)
    index.commit_batch = lambda nodes: release.wait(30) and []
    worker._capacity_only, worker.can_put = False, True
    worker.kv_send_thread = MagicMock()
    worker.kv_send_thread.request_queue.unfinished_tasks = 0
    worker.kv_recv_threads = []
    meta = MooncakeStoreConnectorMetadata(set())
    meta.snapshot_commits = [SnapshotCommit("r", 0, [16], _hashes())]
    worker.wait_for_save(meta)
    start = time.monotonic()
    try:
        worker.close()
        assert time.monotonic() - start < 10
    finally:
        release.set()


def test_commit_calls_stay_under_mooncakes_bytes_per_call(monkeypatch):
    """A batch goes in calls of at most half of Mooncake's bytes per call
    (read from `mooncake.store`) that keep a segment with its child (an open
    segment is dropped with its call), and stops at a call that fails a
    node: the nodes below it would miss their parent."""
    ids = [bytes([i]) * 32 for i in range(1, 5)]
    nodes = [
        PrefixNode(i, p, [f"k{n}"]) for n, (i, p) in enumerate(zip(ids, [b"", *ids]))
    ]
    monkeypatch.setitem(
        sys.modules,
        "mooncake.store",
        SimpleNamespace(PREFIX_INDEX_MAX_COMMIT_BYTES=4 * nodes[1].wire_size),
    )
    store = FakePrefixStore()
    index = snapshot_prefix_index(store, _layout(), [])
    assert index.create().ok
    _put(store, ["k0", "k1", "k2", "k3"])
    assert all(r.ok for r in index.commit_batch(nodes))
    assert store.calls.count("commit") == 2
    store.restart()
    index.create()
    segmented = [nodes[0], dataclasses.replace(nodes[1], resumable=False), *nodes[2:]]
    assert all(r.ok for r in index.commit_batch(segmented))
    assert store.calls.count("commit") == 4
    store.restart()
    index.create()
    del store._data["k1"]
    assert [r.status for r in index.commit_batch(nodes)] == [
        PrefixIndexStatus.OK,
        PrefixIndexStatus.OBJECT_NOT_FOUND,
        PrefixIndexStatus.PARENT_NOT_FOUND,
        PrefixIndexStatus.PARENT_NOT_FOUND,
    ]
    assert store.calls.count("commit") == 5


@pytest.mark.parametrize("put_rc", [256, -200])
def test_a_job_reports_whether_it_stored_its_keys(put_rc):
    """A rank reports a job whose put failed, so its positions get no
    credit (see `test_a_job_a_rank_did_not_store_gets_no_credit`)."""
    thread = _make_store_sending_thread(_recording_store(put_rc))
    req = _make_store_req("r", [b"a" * 32, b"b" * 32])
    _run_store_req(thread, req)
    assert thread.take_completed_saves() == {req.store_job_id: 1}
    assert thread.take_failed_saves() == (set() if put_rc > 0 else {req.store_job_id})


# ---------------------------------------------------------------------------
# Scheduler, send thread, rank 0 and the index together
# ---------------------------------------------------------------------------


class _WorkerLookupClient(_KeysLookupClient):
    """The lookup channel, answered by `worker` (set once it is built) in
    process."""

    def __init__(self):
        super().__init__(None)
        self.hits: dict[str, int] = {}
        self.block_hashes: dict[str, list[bytes]] = {}

    def lookup(self, req_id, keys, mode, non_block=False):
        self.block_hashes[req_id] = list(keys.block_hashes)
        return super().lookup(req_id, keys, mode, non_block)

    def match(self, req_id, top, block_hashes, non_block=False):
        hit = self.worker.snapshot_match(top, block_hashes)
        # As the real client decodes rank 0's answer once its index is off.
        hit = INDEX_OFF if hit is None else hit
        self.hits[req_id] = hit
        self.block_hashes[req_id] = list(block_hashes)
        return hit


def test_a_prompt_the_engine_saved_and_committed_resumes_from_the_store():
    """Request A runs through the real `Scheduler`; its save jobs run through
    the real send thread into the store, and the scheduler's commits through
    rank 0 into the index. Request B, which shares A's first 64 tokens,
    resumes at A's committed tip from the store (the HBM cache was reset),
    and only the rest is computed; its chain starts at that store hit. Once
    A's tip is evicted, B resumes at its parent. The committed keys are the
    ones the send thread put."""
    store = FakePrefixStore()
    client = _WorkerLookupClient()
    shared = [7] * 64
    prompts = [shared + [50] * 6, shared + [60] * 6]
    workers = {}

    store_hits = {}

    def run_jobs(meta):
        worker = workers["rank0"]
        for req_id, rec in workers["connector"]._snapshot_reqs.items():
            store_hits[req_id] = rec.store_hit
        for req_meta in meta.requests:
            if req_meta.can_save:
                _run_store_req(workers["thread"], req_meta)
        for job in meta.snapshot_commits:
            worker._commit_snapshots(job)
        return {}

    def build(scheduler):
        connector = workers["connector"] = scheduler.connector.connector_scheduler
        coord = connector._store_coord
        dbs = []
        for group_id in range(len(coord.kv_cache_groups)):
            db = _worker_rank_local_db(
                KeyMetadata("test-model", 0, 0, 0, (0, 1), group_id=group_id),
                16,
                16,
                buffers=(group_id,),
            )
            dbs.append(db)
        workers["thread"] = _make_store_sending_thread(
            store, coord=coord, token_databases=dbs
        )
        worker = object.__new__(MooncakeStoreWorker)
        worker.store = store
        worker.store_replicate_config = SimpleNamespace(prefix_index_pending=True)
        worker._prefix_index_enabled = True
        worker.hash_block_size = 16
        worker.coord = coord
        worker._kv_cache_groups = coord.kv_cache_groups
        worker.store_service = MooncakeStoreService(store)
        worker.store_group_ids = {i: i for i in range(len(dbs))}
        worker.token_dbs = dbs
        worker._lookup_key_prefixes = tuple(
            db.store_layout.lookup_key_prefixes([(0, 0, 0)]) for db in dbs
        )
        worker._capacity_only = False
        worker._kv_connector_stats_lock = threading.Lock()
        worker.kv_connector_stats = MooncakeStoreConnectorStats()
        prefixes = [p for ps in worker._lookup_key_prefixes for p in ps]
        layout = connector._snapshot_layout
        worker._attach_prefix_index(
            snapshot_prefix_index(store, layout, prefixes), layout
        )
        workers["rank0"] = client.worker = worker

    steps, _, commits, _ = _engine_run(
        True,
        prompts,
        0,
        client=client,
        reset=True,
        on_meta=run_jobs,
        on_scheduler=build,
    )
    tip = max(p for req, _, positions in commits if req == "r0" for p in positions)
    assert tip == 64 and client.hits["r1"] == store_hits["r1"] == tip
    first_b = next(n["r1"] for n, _ in steps if "r1" in n)
    assert first_b == len(prompts[1]) - tip
    # The committed nodes name exactly the KV and states the send thread put.
    committed = {k for n in store.committed for k in (*n.keys, *n.tail_keys)}
    assert committed == store._data.keys()
    attention = workers["rank0"]._lookup_key_prefixes[0][0]
    assert sum(k.startswith(attention) for k in committed) == tip // 16
    worker = workers["rank0"]
    hashes = client.block_hashes["r1"]
    store.evict(worker._prefix_index.name, worker._snapshot_id(hashes, tip))
    assert _match(worker, len(prompts[1]), hashes) == 32


# ---------------------------------------------------------------------------
# Real Mooncake master
# ---------------------------------------------------------------------------


@pytest.fixture
def real_store():
    master = os.environ.get("VLLM_TEST_MC_MASTER")
    if not master:
        pytest.skip("VLLM_TEST_MC_MASTER not set")
    store_mod = pytest.importorskip("mooncake.store")
    store = store_mod.MooncakeDistributedStore()
    rc = store.setup("127.0.0.1", "P2PHANDSHAKE", 64 << 20, 16 << 20, "tcp", "", master)
    assert rc == 0
    yield store
    store.remove_all(True)  # also drops the test's prefix indexes
    store.close()


def _real_worker(real_store, full_attention=False, prefixes=None, **kwargs):
    worker = _snapshot_worker(real_store, full_attention=full_attention, **kwargs)
    if prefixes is not None:
        worker._lookup_key_prefixes = prefixes
    layout = _worker_layout(full_attention, ns=uuid.uuid4().hex[:8])
    keys = [p for ps in worker._lookup_key_prefixes for p in ps]
    worker._attach_prefix_index(snapshot_prefix_index(real_store, layout, keys), layout)
    return worker


@pytest.fixture
def real_index_store(real_store):
    probe = snapshot_prefix_index(real_store, _layout(), [])
    if probe.create().status is not PrefixIndexStatus.OK:
        pytest.skip("the master has no prefix index")
    return real_store


def test_real_master_commit_and_match(real_index_store):
    """A chain resumes at each node; a commit naming a missing key leaves no
    snapshot (commits are fail-closed)."""
    worker = _real_worker(real_index_store)
    hashes = _hashes(8)
    assert _resumes_at(worker, 40, hashes) == 0
    _committed(worker, [16], hashes)
    assert _resumes_at(worker, 40, hashes) == 16
    missing = worker._snapshot_keys(0, 20, hashes)[0]
    keys = [k for k in _keys(worker, hashes, [32]) if k != missing]
    _put(real_index_store, keys)
    worker._commit_snapshots(SnapshotCommit("r", 16, [32], hashes))
    assert _resumes_at(worker, 40, hashes) == 16
    _committed(worker, [32], hashes, parent=16)
    assert _resumes_at(worker, 40, hashes) == 32
    assert _resumes_at(worker, 40, hashes[:5] + _hashes(3)) == 16
    assert _stat_statuses(worker, "prefix_commit") == ["ok", "rejected", "ok"]


@pytest.mark.parametrize("positions", [[32], [16, 32]])
def test_real_master_full_attention_resumes_inside_a_snapshot(
    real_index_store, positions
):
    worker = _real_worker(real_index_store, full_attention=True)
    hashes = _hashes(8)
    _committed(worker, positions, hashes)
    assert _resumes_at(worker, 33, hashes) == 32
    assert _resumes_at(worker, 33, hashes[:5] + _hashes(3)) == 20


def test_real_master_commits_a_long_hybrid_step_as_segments(real_index_store):
    """Segments with the master's own checks (one call, in order, never a
    match, with the node kinds the client takes); a client cap of 5 entries
    stands in for a step over 2048."""
    worker = _real_worker(real_index_store)
    worker._prefix_index.max_node_entries = 5
    hashes = _hashes(16)
    _committed(worker, [16], hashes)
    _stored(worker, hashes, [16, 48, 64])
    worker._commit_snapshots(SnapshotCommit("r", 16, [48, 64], hashes, [48]))
    assert _resumes_at(worker, 68, hashes) == 64
    assert _resumes_at(worker, 68, hashes[:10] + _hashes(6)) == 16
    assert _stat_statuses(worker, "prefix_commit") == ["ok", "ok"]


@pytest.mark.parametrize("junction", [True, False])
def test_real_master_evicts_a_superseded_tip_first(real_index_store, junction):
    """Superseded-first eviction: a tip the chain moved past (turn N, one
    child) gives its tail before older nodes; a shared-prefix junction
    committed as a checkpoint is not superseded, so it keeps its tail."""
    store = real_index_store
    worker = _real_worker(store)
    if not worker._prefix_index.sends_kind:
        pytest.skip("the Mooncake binding has no node kinds")
    pending = pytest.importorskip("mooncake.store").ReplicateConfig()
    pending.prefix_index_pending = True
    hashes = _hashes(16)
    tails = {p: worker._snapshot_keys(1, p, hashes) for p in (16, 32, 48)}
    for key in itertools.chain(*tails.values()):
        assert store.put(key, b"s" * (8 << 20), pending) == 0
    _put(
        store, [k for n in range(4, 49, 4) for k in worker._snapshot_keys(0, n, hashes)]
    )
    # The junction at 16 (oldest), then turn N at 32 and turn N+1 at 48.
    for parent, position in ((0, 16), (16, 32), (32, 48)):
        checkpoints = [16] if junction else []
        worker._commit_snapshots(
            SnapshotCommit("r", parent, [position], hashes, checkpoints)
        )
    assert _stat_statuses(worker, "prefix_commit") == ["ok"] * 3

    def stored():
        # `is_exist` leases what it finds, which keeps an evicted tail alive.
        return {p: set(store.batch_probe_key(ks)) == {1} for p, ks in tails.items()}

    # Past the master's high watermark (90% of the 64 MiB segment) with puts
    # it may not evict: one round takes one 8 MiB tail.
    fillers = [f"filler-{uuid.uuid4().hex}" for _ in range(4)]
    try:
        for key in fillers:
            assert store.put(key, b"f" * (9 << 20), pending) == 0
        deadline = time.monotonic() + 10
        while all(stored().values()) and time.monotonic() < deadline:
            time.sleep(0.05)
        gone = 32 if junction else 16
        assert stored() == {p: p != gone for p in tails}
        assert _resumes_at(worker, 52, hashes) == 48
        diverged = hashes[:9] + _hashes(4)
        assert _resumes_at(worker, 52, diverged) == (16 if junction else 32)
    finally:
        for key in fillers:
            store.remove(key)


def test_real_master_frees_a_window_block_with_its_last_tail(real_index_store):
    """Neighbouring windows share blocks across tails: dropping the tail of a
    superseded tip frees the window blocks only it held and keeps the shared
    ones, so the next snapshot still resumes."""
    store = real_index_store
    worker = _real_worker(
        store,
        attn_groups=[(4, _rank_local_db(4)), (4, _rank_local_db(4, group_id=1))],
        windows={1: 24},
    )
    if not worker._prefix_index.sends_kind:
        pytest.skip("the Mooncake binding has no node kinds")
    pending = pytest.importorskip("mooncake.store").ReplicateConfig()
    pending.prefix_index_pending = True
    hashes = _hashes(16)
    kv, window = _keys_of(worker, hashes), _keys_of(worker, hashes, 1)
    states = {p: worker._snapshot_keys(2, p, hashes) for p in (32, 48)}
    for key in itertools.chain(*states.values()):
        assert store.put(key, b"s" * (8 << 20), pending) == 0
    for key in window(*range(12, 49, 4)):
        assert store.put(key, b"w" * 1024, pending) == 0
    _put(store, kv(*range(4, 49, 4)))
    # Windows of 6 blocks: [12, 32] at 32 and [28, 48] at 48 share 28 and 32.
    for parent, position in ((0, 32), (32, 48)):
        worker._commit_snapshots(SnapshotCommit("r", parent, [position], hashes))
    assert _stat_statuses(worker, "prefix_commit") == ["ok"] * 2

    def stored(keys):
        # `is_exist` leases what it finds, which keeps an evicted tail alive.
        return set(store.batch_probe_key(keys)) == {1}

    fillers = [f"filler-{uuid.uuid4().hex}" for _ in range(5)]
    try:
        for key in fillers:
            assert store.put(key, b"f" * (9 << 20), pending) == 0
        deadline = time.monotonic() + 10
        while stored(states[32]) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not stored(states[32]) and stored(states[48])
        assert not any(store.batch_probe_key(window(12, 16, 20, 24)))
        assert stored(window(28, 32, 36, 40, 44, 48))
        assert _resumes_at(worker, 52, hashes) == 48
    finally:
        for key in fillers:
            store.remove(key)


def test_real_master_reset_drops_the_index(real_index_store):
    """The external reset waits for the committer and runs
    `remove_all(force=True)`, which drops the tenant's indexes and their
    objects; the next probe misses and creates the index again."""
    worker = _real_worker(real_index_store)
    hashes = _hashes(8)
    _committed(worker, [16], hashes)
    key = worker._snapshot_keys(0, 16, hashes)[0]
    try:
        assert worker.discard_snapshot_commits(5)
    finally:
        worker._snapshot_committer.shutdown(wait=True)
    real_index_store.remove_all(True)
    assert real_index_store.is_exist(key) != 1
    with patch(f"{WORKER}.logger") as log:
        assert _resumes_at(worker, 40, hashes) == 0
        _committed(worker, [16], hashes)
        assert _resumes_at(worker, 40, hashes) == 16
    log.warning.assert_not_called()


def test_real_master_refuses_the_index_to_other_store_keys(real_index_store):
    """An engine whose store keys differ gets `CONFLICT` for the same index
    and uses the per-key lookup, rather than load another layout's keys."""
    worker = _real_worker(real_index_store)
    other = _snapshot_worker(real_index_store)
    other._lookup_key_prefixes = tuple(
        tuple(f"other-layout{p}" for p in prefixes)
        for prefixes in worker._lookup_key_prefixes
    )
    with patch(f"{WORKER}.logger") as log:
        other._attach_prefix_index(
            snapshot_prefix_index(
                real_index_store,
                worker._snapshot_layout,
                [p for ps in other._lookup_key_prefixes for p in ps],
            ),
            worker._snapshot_layout,
        )
    assert other._prefix_index is None and worker._prefix_index is not None
    assert "other store keys" in str(log.warning.call_args)


def test_real_master_without_the_index_uses_the_per_key_lookup(real_store):
    """A master without `--enable_prefix_index` or older than it, or a client
    without the API: one warning, then the per-key lookup finds what the
    save path stored."""
    probe = snapshot_prefix_index(real_store, _layout(), [])
    if probe.create().status is PrefixIndexStatus.OK:
        pytest.skip("the master has the prefix index")
    with patch(f"{WORKER}.logger") as log:
        worker = _real_worker(real_store)
    assert worker._prefix_index is None and log.warning.call_count == 1
    reason = log.warning.call_args.args[2]
    assert "--enable_prefix_index" in reason or "predates" in reason
    hashes = _hashes(8)
    _stored(worker, hashes, [16, 32])
    assert _per_key_hit(worker, hashes, 32) and not _per_key_hit(worker, hashes, 36)
