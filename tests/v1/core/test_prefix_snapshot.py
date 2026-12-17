# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot layout and the resumable keys routers pull."""

import pytest
import torch

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.config import LoRAConfig
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.prefix_snapshot import SnapshotLayout, get_snapshot_layout
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.core.snapshot_keys import SnapshotKeys
from vllm.v1.kv_cache_interface import AttentionSpec

from .utils import create_scheduler, new_mamba_spec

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
def test_layout_publishes_the_engine_hash_parameters(hybrid: bool):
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


def test_namespace_separates_which_groups_are_prefix_cacheable():
    """With bounded replay, the sliding-window group is not prefix cacheable,
    so the same keys name different KV."""
    namespaces = set()
    for bounded_replay in (False, True):
        scheduler = create_scheduler(
            enable_prefix_caching=True,
            block_size=BLOCK_SIZE,
            mamba_layer_config=SlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float16,
                ),
                sliding_window=8 * BLOCK_SIZE,
                bounded_replay=bounded_replay,
            ),
        )
        layout = _resolve(scheduler)
        assert layout is not None
        assert len(scheduler.kv_cache_config.prefix_cacheable_groups) == (
            1 if bounded_replay else 2
        )
        namespaces.add(layout.namespace)
    assert len(namespaces) == 2


def test_tower_connector_lora_is_published_and_separates_namespaces():
    """Multimodal identifiers then carry the adapter, so a router must know."""
    scheduler = create_scheduler(enable_prefix_caching=True, block_size=BLOCK_SIZE)
    plain = _resolve(scheduler)
    scheduler.vllm_config.lora_config = LoRAConfig(enable_tower_connector_lora=True)
    tower = _resolve(scheduler)
    assert plain is not None and tower is not None
    assert not plain.to_json()["enable_tower_connector_lora"]
    assert tower.to_json()["enable_tower_connector_lora"]
    assert tower.namespace != plain.namespace


K = [BlockHash(bytes([i]) * 32) for i in range(8)]


def _apply(keys: set[str], delta: dict) -> set[str]:
    """What a router holds after a `GET /inference/v1/snapshot/keys` delta."""
    if delta["full"]:
        keys = set()
    return (keys - set(delta["removed"])) | set(delta["added"])


def test_router_mirror_follows_adds_removals_and_reactivation():
    """Removal covers both eviction and keeping only part of a snapshot (e.g.
    a hybrid prefix's KV without its state); a later resume reactivates it."""
    log = SnapshotKeys(max_changes=64)
    mirror = _apply(set(), log.since(None))
    seen = log.version
    log.add(K[0])
    log.add(K[1])
    log.remove(K[0])
    log.add(K[0])
    log.remove(K[1])
    delta = log.since(seen)
    assert not delta["full"]
    mirror = _apply(mirror, delta)
    assert mirror == {K[0].hex()} == set(log.since(None)["added"])
    assert log.since(log.version) == {
        "version": log.version,
        "full": False,
        "added": [],
        "removed": [],
    }


def test_repeated_add_or_remove_is_not_a_change():
    log = SnapshotKeys(max_changes=64)
    log.add(K[0])
    version = log.version
    log.add(K[0])
    log.remove(K[1])
    assert log.version == version


@pytest.mark.parametrize(
    "since", [None, "overflowed", "future", "malformed", "superscript"]
)
def test_full_set_when_the_log_cannot_answer(since):
    log = SnapshotKeys(max_changes=2)
    start = log.version
    for key in K[:4]:
        log.add(key)
    instance = log.version.split(".")[0]
    since = {
        "overflowed": start,
        "future": f"{instance}.99",
        "malformed": f"{instance}.x",
        "superscript": f"{instance}.²",
    }.get(since, since)
    delta = log.since(since)
    assert delta["full"] and set(delta["added"]) == {k.hex() for k in K[:4]}


def test_restart_resyncs_a_router_that_kept_an_old_version():
    """Whatever the clocks do: the new process may reach the same count."""
    old = SnapshotKeys(max_changes=64)
    new = SnapshotKeys(max_changes=64)
    for key in K:
        old.add(key)
        new.add(key)
    assert new.since(old.version)["full"]


def test_prefix_cache_reset_resyncs_routers_to_the_empty_set():
    scheduler = create_scheduler(enable_prefix_caching=True)
    assert _resolve(scheduler) is not None
    scheduler.snapshot_keys = log = SnapshotKeys(max_changes=64)
    log.add(K[0])
    seen = log.version
    assert scheduler.reset_prefix_cache()
    assert scheduler.get_snapshot_keys(seen) == {
        "version": log.version,
        "full": True,
        "added": [],
        "removed": [],
    }


def test_no_keys_without_a_producer():
    assert create_scheduler(enable_prefix_caching=True).get_snapshot_keys(None) is None


def test_no_keys_when_the_hash_seed_is_secret():
    """Xxhash keeps its NONE_HASH secret; its chain hashes would let a caller
    search for colliding blocks."""
    scheduler = create_scheduler(enable_prefix_caching=True)
    scheduler.snapshot_layout = None
    scheduler.snapshot_keys = log = SnapshotKeys(max_changes=64)
    log.add(K[0])
    assert scheduler.get_snapshot_keys(None) is None
