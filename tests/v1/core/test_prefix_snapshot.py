# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot layout, epoch and ids."""

import pytest

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.config import LoRAConfig
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.prefix_snapshot import (
    SnapshotLayout,
    get_snapshot_layout,
    snapshot_id,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager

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


def test_prefix_cache_reset_changes_the_epoch():
    scheduler = create_scheduler(enable_prefix_caching=True, block_size=BLOCK_SIZE)
    assert _resolve(scheduler) is not None
    before = scheduler.get_snapshot_layout()
    assert scheduler.reset_prefix_cache()
    after = scheduler.get_snapshot_layout()
    assert before is not None and after is not None
    assert after["epoch"] > before["epoch"]


def test_snapshot_id_is_the_block_hash_ending_at_the_position():
    block_hashes = [bytes([i]) * 2 for i in range(4)]
    assert snapshot_id("ns", block_hashes, 0, 16) == ""
    assert snapshot_id("ns", block_hashes, 32, 16) == "ns/0101"
    assert snapshot_id("ns", block_hashes, 64, 16) == "ns/0303"


def test_tower_connector_lora_is_published_and_separates_namespaces():
    """Multimodal identifiers then carry the adapter, so a router must know."""
    scheduler = create_scheduler(enable_prefix_caching=True, block_size=BLOCK_SIZE)
    plain = _resolve(scheduler)
    scheduler.vllm_config.lora_config = LoRAConfig(enable_tower_connector_lora=True)
    tower = _resolve(scheduler)
    assert plain is not None and tower is not None
    assert not plain.to_json(0)["enable_tower_connector_lora"]
    assert tower.to_json(0)["enable_tower_connector_lora"]
    assert tower.namespace != plain.namespace
