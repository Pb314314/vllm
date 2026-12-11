# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot layout, hint validation and the snapshot report a finished
request returns in `kv_transfer_params`."""

import itertools
from typing import Any

import pytest

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from tests.v1.kv_connector.unit import utils as pd_utils
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.prefix_snapshot import (
    SnapshotLayout,
    SnapshotRequest,
    get_snapshot_layout,
    parse_snapshot_hint,
    snapshot_id,
    snapshot_report,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.outputs import ModelRunnerOutput

from .utils import create_requests, create_scheduler, new_mamba_spec

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16


def _resolve(scheduler: Scheduler) -> SnapshotLayout | None:
    """Resolve the KV cache config as the engine core does, then the layout."""
    vllm_config, kv_cache_config = scheduler.vllm_config, scheduler.kv_cache_config
    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    )
    kv_cache_config.hash_block_size = hash_block_size
    kv_cache_config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        kv_cache_config, vllm_config, scheduler_block_size, hash_block_size
    )
    scheduler.snapshot_layout = get_snapshot_layout(vllm_config, kv_cache_config)
    return scheduler.snapshot_layout


@pytest.mark.parametrize("hybrid", [False, True])
def test_snapshots_sit_where_prefix_cache_hits_land(hybrid: bool):
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        block_size=BLOCK_SIZE,
        mamba_layer_config=(
            MambaManager.layer_config(
                new_mamba_spec(block_size=BLOCK_SIZE), enable_prefix_caching=True
            )
            if hybrid
            else None
        ),
    )
    layout = _resolve(scheduler)
    assert layout is not None
    assert layout.granularity == scheduler.kv_cache_config.cache_hit_alignment_tokens
    assert layout.resume == ("state" if hybrid else "kv_prefix")
    assert layout.hash_block_size == BLOCK_SIZE
    init_none_hash(sha256)
    assert layout.none_hash == kv_cache_utils.NONE_HASH


def test_no_snapshots_without_block_hashes_or_with_a_secret_seed():
    scheduler = create_scheduler(enable_prefix_caching=False)
    assert _resolve(scheduler) is None
    scheduler = create_scheduler(enable_prefix_caching=True)
    scheduler.vllm_config.cache_config.prefix_caching_hash_algo = "xxhash"
    # Publishing NONE_HASH would let clients collide with others' blocks.
    assert _resolve(scheduler) is None


def test_namespace_separates_kv_layouts():
    namespaces = set()
    for block_size in (16, 32):
        for hash_algo in ("sha256", "sha256_cbor"):
            scheduler = create_scheduler(
                enable_prefix_caching=True, block_size=block_size
            )
            scheduler.vllm_config.cache_config.prefix_caching_hash_algo = hash_algo
            layout = _resolve(scheduler)
            assert layout is not None
            namespaces.add(layout.namespace)
    assert len(namespaces) == 4
    again = _resolve(create_scheduler(enable_prefix_caching=True, block_size=32))
    assert again is not None
    assert again.namespace in namespaces


LAYOUT = SnapshotLayout(
    namespace="ns",
    granularity=32,
    hash_block_size=16,
    hash_algo="sha256",
    none_hash=b"\0",
    lookahead=0,
    resume="kv_prefix",
)


@pytest.mark.parametrize(
    ("hint", "expected"),
    [
        ({"position": 0}, (0, False)),
        ({"position": 64}, (64, False)),
        ({"position": 64, "epoch": 7}, (64, False)),
        # 100 tokens: the engine computes the last one, so 96 is the deepest.
        ({"position": 96}, (96, False)),
        ({"position": 128}, (0, True)),
        ({"position": 48}, (0, True)),
        ({"position": 64, "epoch": 6}, (0, True)),
        ({"position": -32}, (0, True)),
        ({"position": True}, (0, True)),
        ({"position": "64"}, (0, True)),
        ({}, (0, True)),
        (64, (0, True)),
    ],
)
def test_invalid_hints_are_ignored(hint: Any, expected: tuple[int, bool]):
    block_hashes = [bytes([i]) for i in range(100 // 16)]
    state = parse_snapshot_hint({"snapshot_hint": hint}, block_hashes, 100, LAYOUT, 7)
    assert state is not None
    assert (state.hint, state.hint_ignored) == expected


def test_no_report_unless_asked():
    assert parse_snapshot_hint(None, [], 100, LAYOUT, 7) is None
    assert parse_snapshot_hint({"do_remote_decode": True}, [], 100, LAYOUT, 7) is None


_request_ids = itertools.count()


def _finish(
    scheduler: Scheduler, num_tokens: int, hint: Any = None, max_tokens: int = 2
) -> dict | None:
    """Run a request of `num_tokens` zeros that also generates zeros to the end;
    return its final `kv_transfer_params`."""
    extra_args = None if hint is None else {"kv_transfer_params": hint}
    (request,) = create_requests(
        num_requests=1,
        num_tokens=num_tokens,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=[str(next(_request_ids))],
        sampling_params=SamplingParams(max_tokens=max_tokens, extra_args=extra_args),
    )
    scheduler.add_request(request)
    while True:
        output = scheduler.schedule()
        outputs = scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=[request.request_id],
                sampled_token_ids=[[0]],
            ),
        )
        for eco in outputs[0].outputs if outputs else ():
            if eco.finish_reason is not None:
                return eco.kv_transfer_params


def _report(
    scheduler: Scheduler, num_tokens: int, hint: dict, max_tokens: int = 2
) -> dict:
    params = _finish(scheduler, num_tokens, hint, max_tokens)
    assert params is not None
    return params["snapshot"]


def _epoch(scheduler: Scheduler) -> int:
    layout = scheduler.get_snapshot_layout()
    assert layout is not None
    return layout["epoch"]


def test_finished_request_reports_its_snapshot():
    scheduler = create_scheduler(enable_prefix_caching=True, block_size=BLOCK_SIZE)
    layout = _resolve(scheduler)
    assert layout is not None
    epoch = _epoch(scheduler)

    assert _finish(scheduler, 40) is None

    # 40 prompt and 2 output tokens: two full blocks are cached.
    report = _report(scheduler, 40, {"snapshot_hint": {"position": 0}})
    assert report["epoch"] == epoch
    assert report["hit"] == {"hbm": 32, "remote": 0, "hint_used": ""}
    assert report["deepest"]["position"] == 32
    assert report["deepest"]["snapshot_id"].startswith(layout.namespace + "/")

    # Each 50-token request leaves three full blocks cached.
    for position, hint_used in [
        (48, "fallback"),
        (48, "resolved"),
        (16, "deeper"),
        (40, "ignored"),
    ]:
        hint = {"snapshot_hint": {"position": position}}
        report = _report(scheduler, 50, hint)
        assert report["hit"]["hint_used"] == hint_used, position

    assert scheduler.reset_prefix_cache()
    new_epoch = _epoch(scheduler)
    assert new_epoch > epoch
    stale = {"snapshot_hint": {"position": 32, "epoch": epoch}}
    report = _report(scheduler, 50, stale)
    assert report["epoch"] == new_epoch
    assert report["hit"] == {"hbm": 0, "remote": 0, "hint_used": "ignored"}


@pytest.mark.parametrize("num_tokens", [40, 64])
def test_hybrid_deepest_covers_the_decode_crossed_state(num_tokens: int):
    """The decode-crossed boundary state a hybrid request leaves cached on free
    is the deepest snapshot it reports."""
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        block_size=BLOCK_SIZE,
        mamba_layer_config=MambaManager.layer_config(
            new_mamba_spec(block_size=BLOCK_SIZE), enable_prefix_caching=True
        ),
        prefix_cache_retention_interval=0,
    )
    assert _resolve(scheduler) is not None
    hint = {"snapshot_hint": {"position": 0}}
    deepest = _report(scheduler, num_tokens, hint, max_tokens=30)["deepest"]
    # Prompt plus generated tokens; the state saved at 64 or 80 is cached.
    hit = _report(scheduler, num_tokens + 40, hint)["hit"]
    assert deepest["position"] == hit["hbm"] > num_tokens


def test_report_rides_along_with_pd_params():
    """On a disaggregated prefill instance, the report sits next to the
    connector's own `kv_transfer_params`, which stay unchanged."""
    scheduler = pd_utils.create_scheduler(pd_utils.create_vllm_config())
    assert _resolve(scheduler) is not None
    request = pd_utils.create_request(num_tokens=40, do_remote_decode=True)
    assert request.kv_transfer_params is not None
    request.kv_transfer_params["snapshot_hint"] = {"position": 0}
    scheduler.add_request(request)
    outputs = scheduler.update_from_output(
        scheduler.schedule(), pd_utils.create_model_runner_output(reqs=[request])
    )
    params = outputs[0].outputs[0].kv_transfer_params
    assert params is not None
    assert params.pop("snapshot")["hit"] == {"hbm": 0, "remote": 0, "hint_used": ""}
    assert params["do_remote_prefill"] is True
    assert params["remote_block_ids"]


def test_snapshot_id_is_the_block_hash_ending_at_the_position():
    block_hashes = [bytes([i]) * 2 for i in range(4)]
    assert snapshot_id("ns", block_hashes, 0, 16) == ""
    assert snapshot_id("ns", block_hashes, 32, 16) == "ns/0101"
    assert snapshot_id("ns", block_hashes, 64, 16) == "ns/0303"


def test_deepest_covers_the_resumed_prefix():
    """A hybrid request that resumed from a cached state and saved no new one
    still reports the state it resumed from."""
    block_hashes = [bytes([i]) for i in range(4)]
    request = SnapshotRequest(hint=0, hint_ignored=False, num_hbm_tokens=32)
    report = snapshot_report(request, block_hashes, 0, LAYOUT, 7)
    assert report["deepest"] == {"position": 32, "snapshot_id": "ns/01"}


@pytest.mark.parametrize(
    "hint, hbm, remote, probe, expected",
    [
        # Resumed from the local hit: the lookup's own outcome, even past the
        # hint (a hybrid hint whose state is gone).
        (32, 64, 0, "fallback", "fallback"),
        # A connector loaded past the local hit: the resume position decides,
        # so a connector report that builds on this one stays right.
        (128, 64, 64, "fallback", "resolved"),
        (64, 64, 64, "resolved", "deeper"),
    ],
)
def test_lookup_hint_used_only_for_a_local_resume(
    hint: int, hbm: int, remote: int, probe: str, expected: str
):
    request = SnapshotRequest(
        hint=hint,
        hint_ignored=False,
        num_hbm_tokens=hbm,
        num_remote_tokens=remote,
        hint_used=probe,
    )
    block_hashes = [bytes([i]) for i in range(8)]
    report = snapshot_report(request, block_hashes, 0, LAYOUT, 7)
    assert report["hit"]["hint_used"] == expected
