# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The store layout, snapshot ids and the records core declares to stores."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import vllm
from tests.v1.core.utils import (
    create_scheduler,
    full_layer,
    mamba_layer,
    new_kv_cache_group,
    new_mamba_spec,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.utils import create_request, create_vllm_config
from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKey,
    LookupResult,
    StoreLoadBackend,
)
from vllm.distributed.kv_transfer.kv_connector.store.loads import StoreLoadPlanner
from vllm.distributed.kv_transfer.kv_connector.store.snapshot_layout import (
    SnapshotChain,
    SnapshotSaves,
    StoreSnapshotLayout,
    get_snapshot_store_layout,
    is_junction_update,
    read_set,
    snapshot_groups,
    snapshot_id,
    snapshot_infos,
    snapshot_members,
    snapshot_top,
    snapshot_top_from_keys,
)
from vllm.distributed.kv_transfer.kv_connector.store.snapshots import SnapshotKind
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    MooncakeStoreCoordinator,
)
from vllm.v1.core.kv_cache_utils import (
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16


def _resolve(scheduler: Scheduler) -> StoreSnapshotLayout | None:
    """Resolve the KV cache config as the engine core does, then the store
    layout."""
    vllm_config, kv_cache_config = scheduler.vllm_config, scheduler.kv_cache_config
    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    )
    kv_cache_config.hash_block_size = hash_block_size
    kv_cache_config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        kv_cache_config, vllm_config, scheduler_block_size, hash_block_size
    )
    return get_snapshot_store_layout(vllm_config, kv_cache_config)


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


def test_snapshot_id_is_the_block_hash_ending_at_the_position():
    block_hashes = [bytes([i]) * 2 for i in range(4)]
    assert snapshot_id("ns", block_hashes, 0, 16) == ""
    assert snapshot_id("ns", block_hashes, 32, 16) == "ns/0101"
    assert snapshot_id("ns", block_hashes, 64, 16) == "ns/0303"


def _store_layout(
    hybrid: bool, node_unit: int = 0, lookahead: int = 0
) -> StoreSnapshotLayout:
    """Granularity, hash and scheduler blocks of 16; full attention, and a
    Mamba group if `hybrid`."""
    groups = [
        new_kv_cache_group(
            ["attention"],
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
        )
    ]
    if hybrid:
        groups.append(
            new_kv_cache_group(
                ["mamba"],
                mamba_layer(new_mamba_spec(block_size=16), enable_prefix_caching=True),
            )
        )
    return StoreSnapshotLayout(
        namespace="ns",
        granularity=16,
        hash_block_size=16,
        lookahead=lookahead,
        resume="state" if hybrid else "kv_prefix",
        groups=snapshot_groups(groups, 16, 16, None),
        node_unit=node_unit,
    )


HASHES = [bytes([i]) * 32 for i in range(8)]
TIP, CHECKPOINT = SnapshotKind.TIP, SnapshotKind.CHECKPOINT


def _id(position: int) -> bytes:
    return HASHES[position // 16 - 1]


def _key(group_id: int, end: int) -> KVKey:
    """Group `group_id`'s block (16 tokens) that ends at `end`."""
    return KVKey(group_id, (end - 1) // 16 * 16, end, _id(end))


def _saves(kv_end, states=(), done=False, num_prompt_tokens=70):
    return SnapshotSaves(
        block_hashes=HASHES,
        num_prompt_tokens=num_prompt_tokens,
        saved={num_prompt_tokens: kv_end},
        tails=set(),
        states={p: {1} for p in states},
        done=done,
    )


def test_core_imports_no_kv_transfer():
    """Core (imported by every engine) must not load the KV connectors: the
    store side of snapshots lives in the store package."""
    code = (
        f"import sys; sys.path.insert(0, {str(Path(vllm.__file__).parents[1])!r}); "
        "import vllm.v1.core.kv_cache_manager, vllm.v1.core.prefix_snapshot; "
        "assert 'vllm.distributed.kv_transfer' not in sys.modules"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


def _first(store_hit=0, hit=0, junctions=(), sent=()):
    return SnapshotChain(None, store_hit, hit, set(junctions), set(sent))


def test_records_follow_the_kept_states():
    """The design's worked example: states kept at 16, 48 and 64, not at 32,
    so 32 is not declared. The first record has no parent and its keys start
    at 0; prefix keys are read by descendants, the state only at its end; a
    junction the prompt continues past is a checkpoint."""
    records = snapshot_infos(
        _saves(64, states=(16, 48, 64)), _store_layout(True), _first(junctions={16})
    )
    assert [
        (r.id, r.end, r.parent, r.parent_end, list(r.keys), list(r.tail_keys), r.kind)
        for r in records
    ] == [
        (_id(16), 16, None, 0, [_key(0, 16)], [_key(1, 16)], CHECKPOINT),
        (_id(48), 48, _id(16), 16, [_key(0, 32), _key(0, 48)], [_key(1, 48)], TIP),
        (_id(64), 64, _id(48), 48, [_key(0, 64)], [_key(1, 64)], TIP),
    ]
    assert [list(r.ancestors) for r in records] == [[], [], []]
    assert [r.aliases for r in records] == [(), (), ()]
    assert not any(map(is_junction_update, records))


def test_a_first_declaration_starts_above_the_store_hit():
    """Not above a deeper GPU hit: the saves store the KV below it too."""
    records = snapshot_infos(
        _saves(64, states=(16, 48, 64)), _store_layout(True), _first(16, hit=48)
    )
    first = records[0]
    assert [r.end for r in records] == [48, 64]
    assert first.parent is None and first.parent_end == 0
    assert list(first.ancestors) == [_id(16), _id(32)]
    assert list(first.keys) == [_key(0, 16), _key(0, 32), _key(0, 48)]


def test_a_junction_at_or_below_the_hit_is_a_junction_update():
    """A junction at or below the hit that is no record here is re-declared
    as a member-less checkpoint, once; a junction that is a record is a
    checkpoint record, one past the hit or at the prompt end is neither, and
    kv_prefix sends none."""
    chain = _first(32, hit=64, junctions={16, 32, 48, 64, 80}, sent={16})
    records = snapshot_infos(_saves(64, states=(48, 64)), _store_layout(True), chain)
    assert [(r.end, r.kind, is_junction_update(r)) for r in records] == [
        (32, CHECKPOINT, True),
        (48, CHECKPOINT, False),
        (64, TIP, False),
    ]
    update = records[0]
    assert (update.id, update.parent, update.parent_end) == (_id(32), None, 0)
    assert not update.keys and not update.tail_keys and not update.ancestors
    assert not is_junction_update(replace(records[1], keys=list(records[1].keys)))
    kv_prefix = snapshot_infos(_saves(64), _store_layout(False, 32), chain)
    assert not any(map(is_junction_update, kv_prefix))


@pytest.mark.parametrize(
    "kv_end,done,ends",
    [
        # Node units, the prompt end (64) only once it is stored.
        (70, False, [32, 64]),
        (48, False, [32]),
        # Finished with its saves done: the last stored block.
        (96, True, [32, 64, 96]),
    ],
)
def test_kv_prefix_records_alias_the_positions_inside_them(kv_end, done, ends):
    records = snapshot_infos(
        _saves(kv_end, done=done), _store_layout(False, node_unit=32), _first()
    )
    assert [r.end for r in records] == ends
    assert [list(r.aliases) for r in records] == [
        list(map(_id, range(parent + 16, end, 16)))
        for parent, end in zip([0, *ends[:-1]], ends)
    ]
    assert [m for r in records for m in (*r.keys, *r.tail_keys)] == [
        _key(0, n) for n in range(16, ends[-1] + 1, 16)
    ]


@pytest.mark.parametrize("lookahead,num_prompt_tokens", [(0, 65), (2, 66)])
def test_a_junction_at_the_reusable_prompt_end_is_a_tip(lookahead, num_prompt_tokens):
    """A follow-up turn that shares the whole prompt resumes at its end, the
    request's own deepest resume point: a tip, not a checkpoint."""
    records = snapshot_infos(
        _saves(64, states=(48, 64), num_prompt_tokens=num_prompt_tokens),
        _store_layout(True, lookahead=lookahead),
        _first(junctions={48, 64}),
    )
    assert [(r.end, r.kind) for r in records] == [(48, CHECKPOINT), (64, TIP)]


@pytest.mark.parametrize(
    "lookahead,num_prompt_tokens,kv_end,done,ends",
    [
        # `num_prompt_tokens - lookahead`, not `max(1, lookahead)`: 64.
        (0, 64, 64, False, [48, 64]),
        (2, 66, 64, False, [48, 64]),
        (2, 66, 80, True, [48, 80]),
    ],
)
def test_kv_prefix_declares_the_prompt_end(
    lookahead, num_prompt_tokens, kv_end, done, ends
):
    records = snapshot_infos(
        _saves(kv_end, done=done, num_prompt_tokens=num_prompt_tokens),
        _store_layout(False, node_unit=48, lookahead=lookahead),
        _first(),
    )
    assert [r.end for r in records] == ends


def test_a_window_may_reuse_the_parents_window():
    """Sparse retention keeps the windows at the replay boundary only (48),
    so block 0 of the window at 32 is not in this generation's saves; it is
    stored with the window of the parent at 16."""
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    groups = [
        new_kv_cache_group(["attention"], spec),
        new_kv_cache_group(["window"], sliding_window_layer(spec, 32)),
    ]
    layout = StoreSnapshotLayout(
        namespace="ns",
        granularity=16,
        hash_block_size=16,
        lookahead=0,
        resume="state",
        groups=snapshot_groups(groups, 16, 16, 0),
    )
    saves = _saves(32, num_prompt_tokens=49)
    declared = SnapshotChain(16, 0, 0, set(), set())
    assert [r.end for r in snapshot_infos(saves, layout, declared)] == [32]
    assert snapshot_infos(saves, layout, _first()) == []


class _HeldStore(StoreLoadBackend):
    """A store holding exactly the keys of `held`."""

    def __init__(self):
        self.held: set[KVKey] = set()

    def lookup(self, request_id, keys):
        return [
            LookupResult.HIT if key in self.held else LookupResult.MISS for key in keys
        ]

    def prepare_load(self, request_id, keys):
        return [True] * len(keys)

    def load(self, job):
        pass


def _attention(block_size: int, sliding_window: int | None = None):
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    if sliding_window is None:
        return full_layer(spec)
    return sliding_window_layer(spec, sliding_window)


def _mamba(block_size: int):
    spec = new_mamba_spec(block_size=block_size)
    return mamba_layer(spec, enable_prefix_caching=True)


# Layers, `prefix_match_unit` and the DCP size.
_PLANNER_CASES = {
    "full_attention": ([_attention(16)], None, 1),
    "full_attention_two_block_sizes": ([_attention(16), _attention(32)], None, 1),
    "window_over_granularity": ([_attention(16), _attention(16, 40)], None, 1),
    "sub_block_mamba": ([_attention(32), _mamba(32)], 16, 1),
    "window_and_mamba_below_block": (
        [_attention(32), _attention(16, 32), _mamba(32)],
        16,
        1,
    ),
    "dcp_2_full_attention": ([_attention(16)], None, 2),
    "dcp_2_sub_block_mamba": ([_attention(16), _mamba(32)], 16, 2),
}


def _planner_layout(case: str):
    """A planner over a store holding nothing, and the store layout the
    Mooncake store coordinator builds for its KV cache config."""
    layers, prefix_match_unit, dcp = _PLANNER_CASES[case]
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group([f"layer{i}"], layer) for i, layer in enumerate(layers)
        ],
    )
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector", kv_role="kv_both"
    )
    vllm_config.cache_config.prefix_match_unit = prefix_match_unit
    vllm_config.parallel_config.decode_context_parallel_size = dcp
    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    )
    kv_cache_config.hash_block_size = hash_block_size
    kv_cache_config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        kv_cache_config, vllm_config, scheduler_block_size, hash_block_size
    )
    layout = get_snapshot_store_layout(vllm_config, kv_cache_config)
    assert layout is not None
    coordinator = MooncakeStoreCoordinator.from_kv_cache_config(
        kv_cache_config, vllm_config, scheduler_block_size, hash_block_size
    )
    store = _HeldStore()
    planner = StoreLoadPlanner(store, kv_cache_config, vllm_config)
    return store, planner, coordinator.snapshot_layout(layout)


def _hit(
    store, planner, request, lookup, held: set[KVKey], num_local_tokens: int = 0
) -> int:
    """Core's hit when the store holds `held` past a local hit."""
    store.held = held
    results = store.lookup(request.request_id, lookup.keys)
    return planner._plan(request, lookup, num_local_tokens, lookup.keys, results)[0]


@pytest.mark.parametrize("case", list(_PLANNER_CASES))
def test_a_store_answering_the_read_set_gives_cores_hit(case):
    """Design C1/C6 over core's own hit search (`StoreLoadPlanner._plan`):
    answering HIT for exactly `read_set(keys, layout, m)` gives core's hit
    `m`, or the local hit where that is longer; losing any tail member loses
    it; `read_set` takes only members of `m`, whatever the request's length;
    and `snapshot_top_from_keys` of the planner's keys is `snapshot_top`."""
    store, planner, layout = _planner_layout(case)
    g = layout.granularity
    spans_by_length = []
    # 128 tokens: hashed blocks past the top, which `prefix` keys may reach.
    for num_tokens in (101, 128):
        request = create_request(
            num_tokens=num_tokens, block_size=layout.hash_block_size
        )
        lookup = planner._lookup(request)
        keys = lookup.keys
        top = snapshot_top(num_tokens, len(request.block_hashes), layout)
        top_from_keys, bound = snapshot_top_from_keys(keys, layout)
        assert top_from_keys == bound == top
        spans_by_length.append({})
        for m in range(g, top + 1, g):
            reads = read_set(keys, layout, m)
            prefix_keys, tail_keys = snapshot_members(
                layout, request.block_hashes, None, m
            )
            assert reads <= {*prefix_keys, *tail_keys}
            for local in range(0, num_tokens, planner._alignment):
                hit = _hit(store, planner, request, lookup, reads, local)
                assert hit == max(m, local), (m, local)
            for key in reads.intersection(tail_keys):
                assert _hit(store, planner, request, lookup, reads - {key}) < m
            spans_by_length[-1][m] = {(k.group_id, k.start, k.end) for k in reads}
    writer, reader = spans_by_length
    assert all(reader[m] == spans for m, spans in writer.items())


def test_a_partial_tail_is_loaded_only_by_its_own_resume():
    """Kimi's tail rule on the V2 planner: DCP-sharded attention blocks (32
    tokens) above the snapshot granularity (16) with a state group. The
    snapshot at 48 ends inside an attention block, so its partial last block
    (keyed at 48) is in its tail, which only a resume at exactly 48 reads.
    Core's plan for that resume loads the partial key, and a deeper resume (at
    64) loads the full block instead."""
    store, planner, layout = _planner_layout("dcp_2_sub_block_mamba")
    assert layout.groups is not None
    attention = next(g for g in layout.groups.groups if g.role == "prefix")
    assert attention.block_size == 32 and layout.granularity == 16
    request = create_request(num_tokens=101, block_size=layout.hash_block_size)
    hashes = request.block_hashes
    lookup = planner._lookup(request)
    partial = KVKey(attention.group_id, 32, 48, hashes[48 // 16 - 1])
    full = KVKey(attention.group_id, 32, 64, hashes[64 // 16 - 1])
    prefix_keys, tail_keys = snapshot_members(layout, hashes, None, 48)
    assert partial in tail_keys and partial not in prefix_keys

    reads = read_set(lookup.keys, layout, 48)
    assert partial in reads and full not in reads
    store.held = reads
    results = store.lookup(request.request_id, lookup.keys)
    hit, planned, _ = planner._plan(request, lookup, 0, lookup.keys, results)
    assert hit == 48 and partial in set(planned)

    deeper = read_set(lookup.keys, layout, 64)
    assert full in deeper and partial not in deeper
    store.held = deeper
    results = store.lookup(request.request_id, lookup.keys)
    hit, planned, _ = planner._plan(request, lookup, 0, lookup.keys, results)
    assert hit == 64 and full in set(planned) and partial not in set(planned)
