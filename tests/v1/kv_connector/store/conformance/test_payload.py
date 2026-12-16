# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Payload-tier conformance cases for snapshot stores.

Sequences are one int per grid unit of `G` tokens; `[1, 2, 3]` declared at
ends `[4, 8, 12]` is the chain S4 -> S8 -> S12.
"""

import dataclasses
import random

import pytest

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

from .harness import FA, STATE, WINDOW, G, block_hashes, payload

SEQ = [1, 2, 3]
H = block_hashes(SEQ)


def fa(i: int) -> KVKey:
    return KVKey(FA, i * G, (i + 1) * G, H[i])


def state(end: int) -> KVKey:
    return KVKey(STATE, end - G, end, H[end // G - 1])


def window(i: int) -> KVKey:
    return KVKey(WINDOW, i * G, (i + 1) * G, H[i])


# Release order of chain S4 -> S8 -> S12 once S4 is a checkpoint: superseded
# S8's tail, then leaf S12, then S4 (a leaf once S8 goes with S12).
CHAIN_ORDER = [("ns0", H[1]), ("ns0", H[2]), ("ns0", H[0])]


def junction_update(h, id: BlockHash, end: int) -> SnapshotsOffered:
    info = SnapshotInfo(id, end, None, 0, (), (), kind=SnapshotKind.CHECKPOINT)
    return SnapshotsOffered("j", h.namespaces[h.store.writer][0], (info,))


def members(event: SnapshotsOffered) -> list[KVKey]:
    return list({k: None for i in event.snapshots for k in (*i.keys, *i.tail_keys)})


def release_order(h) -> list:
    """Resume points released one at a time until none is left."""
    order = []
    while released := h.pressure(1):
        order += released
    return order


# No wrong bytes.


def test_member_missing_on_one_shard_never_matches(store_factory):
    _, h = store_factory()
    h.save(SEQ, [4, 12], skip={(state(12), 1)})
    assert h.hit(SEQ) == h.deepest(SEQ) == 4


def test_unknown_parent_never_matches(store_factory):
    _, h = store_factory()
    event = h.event(SEQ[:2], [8])
    orphan = dataclasses.replace(
        event.snapshots[0], parent=BlockHash(b"unknown"), parent_end=4, ancestors=()
    )
    event = dataclasses.replace(event, snapshots=(orphan,))
    h.offer(event, SEQ[:2])
    h.put([*orphan.keys, *orphan.tail_keys])
    assert h.hit(SEQ) == h.deepest(SEQ) == 0


def test_object_dropped_before_reservation_is_gone_and_replans(store_factory):
    _, h = store_factory()
    h.save(SEQ, [4, 12])
    h.drop(h.objects(fa(1))[0])
    assert h.match(SEQ) == h.deepest(SEQ) == 12
    assert h.hit(SEQ) == h.deepest(SEQ) == 4
    assert h.match(SEQ) == 4


def test_object_dropped_after_reservation_fails_the_load(store_factory):
    store, h = store_factory()
    h.save(SEQ, [12])
    read = h.layout.read_keys(H, 12)
    store.lookup("r", H, read)
    assert all(store.prepare_load("r", read))
    h.drop(h.objects(fa(1))[1])
    assert store.load("r", read) is None


def test_load_planned_before_a_switch_reads_its_own_bytes(store_factory):
    store, h = store_factory()
    h.save(SEQ, [12])
    read = h.layout.read_keys(H, 12)
    store.lookup("r", H, read)
    assert all(store.prepare_load("r", read))
    h.switch_namespace("ns1", "obj1")
    h.pressure(100)
    data = store.load("r", read)
    assert data == {(k, s): payload(("obj0", k, s)) for k in read for s in range(2)}
    store.transfer_done("r")
    assert h.hit(SEQ) == 0


def test_released_tail_is_not_retailed_without_a_save(store_factory):
    _, h = store_factory()
    h.save(SEQ, [4, 8, 12], checkpoints=[4])
    assert h.pressure(1) == [("ns0", H[1])]
    event = h.event(SEQ[:2], [8])
    h.offer(event, SEQ[:2])
    assert h.match(SEQ[:2]) == h.deepest(SEQ[:2]) == 4
    h.put(members(event))
    assert h.hit(SEQ[:2]) == h.deepest(SEQ[:2]) == 8


def test_redeclared_evicted_snapshot_waits_for_its_saves(store_factory):
    _, h = store_factory()
    h.save(SEQ, [12])
    h.pressure(100)
    event = h.event(SEQ, [12])
    h.offer(event, SEQ)
    assert h.match(SEQ) == h.deepest(SEQ) == 0
    h.put(members(event))
    assert h.hit(SEQ) == h.deepest(SEQ) == 12


# Loss.


def test_lost_tail_costs_only_its_resume_point(store_factory):
    _, h = store_factory()
    h.save(SEQ, [4, 8, 12])
    h.lose(h.objects(state(8))[0])
    assert h.hit(SEQ[:2]) == h.deepest(SEQ[:2]) == 4
    assert h.hit(SEQ) == h.deepest(SEQ) == 12


def test_tailless_leaf_goes_with_tailless_childless_ancestors(store_factory):
    """Only S4 is left: everything a resume at 4 does not read is reclaimed
    before S4 itself."""
    _, h = store_factory()
    h.save(SEQ, [4, 8, 12])
    h.lose(h.objects(state(8))[0])
    h.lose(h.objects(state(12))[0])
    s4 = {o for k in h.layout.read_keys(H, 4) for o in h.objects(k)}
    assert h.pressure(len(h.backend) - len(s4)) == []
    assert set(h.backend) == s4
    assert h.hit(SEQ) == h.deepest(SEQ) == 4


def test_lost_key_on_one_shard_removes_the_subtree(store_factory):
    _, h = store_factory()
    h.save(SEQ, [4, 8, 12])
    h.lose(h.objects(fa(1))[1])
    assert h.match(SEQ) == h.deepest(SEQ) == 4


def test_key_lost_while_pending_commits_once_saved_again(store_factory):
    _, h = store_factory()
    h.save(SEQ, [12], skip={(state(12), 0)})
    h.lose(h.objects(fa(1))[0])
    h.put([fa(1), state(12)])
    assert h.hit(SEQ) == h.deepest(SEQ) == 12


def test_pending_child_of_a_removed_record_needs_its_keys_again(store_factory):
    _, h = store_factory()
    h.save(SEQ[:1], [4])
    h.save(SEQ[:2], [8], skip={(state(8), 0)})
    h.lose(h.objects(fa(0))[0])
    h.put([state(8)])
    assert h.match(SEQ[:2]) == h.deepest(SEQ[:2]) == 0
    h.put([fa(0)])
    assert h.hit(SEQ[:2]) == h.deepest(SEQ[:2]) == 8


# Lineage.


@pytest.mark.parametrize("held_first", [True, False])
def test_commit_does_not_depend_on_offer_and_save_order(store_factory, held_first):
    _, h = store_factory()
    event = h.event(SEQ, [4, 12])
    if held_first:
        h.put(members(event))
        h.offer(event, SEQ)
        assert h.match(SEQ) == h.deepest(SEQ) == 12
    else:
        h.offer(event, SEQ)
        h.advance(30)
        h.put(members(event))
    assert h.hit(SEQ) == h.deepest(SEQ) == 12


def test_saves_swept_before_their_event_must_be_saved_again(store_factory):
    _, h = store_factory()
    event = h.event(SEQ, [12])
    h.put(members(event))
    h.pressure(100)
    h.offer(event, SEQ)
    assert h.match(SEQ) == h.deepest(SEQ) == 0
    h.put(members(event))
    assert h.hit(SEQ) == h.deepest(SEQ) == 12


def test_child_commits_only_after_its_parent(store_factory):
    _, h = store_factory()
    h.save(SEQ[:2], [4, 8], skip={(state(4), 0)})
    assert h.hit(SEQ[:2]) == h.deepest(SEQ[:2]) == 0
    h.put([state(4)])
    assert h.hit(SEQ[:2]) == h.deepest(SEQ[:2]) == 8


def test_expired_pending_parent_folds_into_its_child(store_factory):
    _, h = store_factory(pending_ttl_s=10)
    h.save(SEQ[:2], [4, 8], skip={(state(4), 0)})
    h.advance(11)
    assert h.hit(SEQ[:2]) == h.deepest(SEQ[:2]) == 8


def test_first_declaration_skips_a_stuck_pending_ancestor(store_factory):
    _, h = store_factory()
    h.save(SEQ[:2], [4, 8], skip={(state(8), 0)})
    h.save(SEQ, [12])
    assert h.hit(SEQ) == h.deepest(SEQ) == 12


def test_gone_tail_is_reoffered_and_retails_the_record(store_factory):
    _, h = store_factory()
    h.save(SEQ, [4, 8, 12])
    h.drop(h.objects(state(8))[0])
    assert h.hit(SEQ[:2]) == 4
    h.save(SEQ[:2], [8])
    assert h.hit(SEQ[:2]) == h.deepest(SEQ[:2]) == 8


def test_deeper_first_declaration_reparents_and_supersedes_old_tip(store_factory):
    _, h = store_factory()
    h.save(SEQ[:2], [4, 8], checkpoints=[4])
    h.save(SEQ, [12])
    assert h.pressure(1) == [("ns0", H[1])]
    assert h.hit(SEQ) == 12


def test_junction_update_makes_an_existing_record_a_checkpoint(store_factory):
    _, h = store_factory()
    h.save(SEQ, [4, 8, 12])
    h.offer(junction_update(h, H[0], 4), SEQ[:1])
    assert release_order(h) == CHAIN_ORDER


def test_junction_update_creates_nothing(store_factory):
    _, h = store_factory()
    h.offer(junction_update(h, H[0], 4), SEQ[:1])
    h.put(h.layout.read_keys(H, 4))
    assert h.match(SEQ) == h.deepest(SEQ) == 0


def test_checkpoint_is_sticky(store_factory):
    _, h = store_factory()
    h.save(SEQ, [4, 8, 12], checkpoints=[4])
    h.save(SEQ[:1], [4])
    assert release_order(h) == CHAIN_ORDER


# No creation by re-declaration without members.


def test_memberless_redeclaration_does_not_retail(store_factory):
    _, h = store_factory()
    h.save(SEQ, [4, 8, 12])
    h.lose(h.objects(state(8))[0])
    h.put([state(8)])
    h.offer(junction_update(h, H[1], 8), SEQ[:2])
    assert h.hit(SEQ[:2]) == h.deepest(SEQ[:2]) == 4


# Namespaces.


def test_no_match_across_namespaces(store_factory):
    store, h = store_factory()
    other = store.peer("engine1")
    h.switch_namespace("ns1", "obj1", store=other)
    h.save(SEQ, [12])
    assert h.hit(SEQ, store=other) == 0


def test_switch_drops_cached_answers(store_factory):
    store, h = store_factory()
    h.save(SEQ, [12])
    read = h.layout.read_keys(H, 12)
    assert set(store.lookup("r", H, read)) == {LookupResult.HIT}
    h.switch_namespace("ns1", "obj0")
    assert set(store.lookup("r", H, read)) == {LookupResult.MISS}


def test_switch_drops_own_pending_records_but_not_a_peers(store_factory):
    store, h = store_factory()
    peer = store.peer("engine1")
    h.switch_namespace("ns0", "obj0", store=peer)
    mine, theirs = [5, 6], [7, 8]
    h.offer(h.event(mine, [8]), mine)
    h.offer(h.event(theirs, [8], store=peer), theirs, store=peer)
    h.switch_namespace("ns1", "obj1")
    for seq in (mine, theirs):
        h.put(h.layout.read_keys(block_hashes(seq), 8), store=peer)
    assert h.hit(mine, store=peer) == 0
    assert h.hit(theirs, store=peer) == 8


def test_switch_drops_a_pending_child_whose_parent_it_drops(store_factory):
    _, h = store_factory()
    h.save(SEQ[:2], [4, 8], skip={(state(4), 0)})
    h.switch_namespace("ns1", "obj0")
    h.switch_namespace("ns0", "obj0")
    assert h.hit(SEQ[:2]) == h.deepest(SEQ[:2]) == 0


def test_index_namespace_change_keeps_objects_shared(store_factory):
    _, h = store_factory()
    h.save(SEQ, [12])
    h.switch_namespace("ns1", "obj0")
    assert h.hit(SEQ) == 0
    h.offer(h.event(SEQ, [12]), SEQ)
    assert h.hit(SEQ) == h.deepest(SEQ) == 12


def test_event_from_before_a_switch_is_dropped(store_factory):
    _, h = store_factory()
    event = h.event(SEQ, [12])
    h.switch_namespace("ns1", "obj0")
    h.offer(event, SEQ)
    h.put(members(event))
    h.switch_namespace("ns0", "obj0")
    assert h.hit(SEQ) == h.deepest(SEQ) == 0


# Protection.

X, Y = [1, 2], [5, 6]


def lease(store, h, seq) -> None:
    hashes = block_hashes(seq)
    store.lookup("lease", hashes, h.layout.read_keys(hashes, len(seq) * G))


def test_lease_protects_only_the_matched_snapshot(store_factory):
    store, h = store_factory()
    h.save(X, [4, 8])
    h.save(Y, [4, 8])
    lease(store, h, X)
    h.pressure(100)
    assert h.match(X) == 8
    assert h.match(X[:1]) == h.match(Y) == 0


def test_lease_ends_at_its_ttl(store_factory):
    store, h = store_factory(lease_ttl_s=5)
    h.save(X, [8])
    lease(store, h, X)
    h.advance(6)
    h.pressure(100)
    assert h.match(X) == 0


def test_load_protection_lasts_until_transfer_done(store_factory):
    store, h = store_factory(lease_ttl_s=5)
    h.save(X, [8])
    lease(store, h, X)
    assert all(store.prepare_load("lease", h.layout.read_keys(block_hashes(X), 8)))
    h.advance(60)
    h.pressure(100)
    assert h.match(X) == 8
    store.transfer_done("lease")
    h.pressure(100)
    assert h.match(X) == 0


def test_load_protection_with_a_ttl_ends_at_it(store_factory):
    store, h = store_factory(lease_ttl_s=5, protect_ttl_s=10)
    h.save(X, [8])
    lease(store, h, X)
    assert all(store.prepare_load("lease", h.layout.read_keys(block_hashes(X), 8)))
    h.advance(11)
    h.pressure(100)
    assert h.match(X) == 0


# Quiescent equality.


def random_event(h, rng, seqs, resume) -> tuple[list[int], SnapshotsOffered]:
    base = list(rng.choice(seqs)) if seqs and rng.random() < 0.7 else []
    seq = base[: rng.randint(0, len(base))]
    seq = (seq + [rng.randint(0, 3) for _ in range(rng.randint(1, 3))])[:8]
    num_units = len(seq)
    if resume == "kv_prefix":
        ends = h.layout.record_ends(num_units)
    else:
        grid = range(G, num_units * G + 1, G)
        ends = sorted(rng.sample(grid, rng.randint(1, num_units)))
    seqs.append(seq)
    checkpoints = [e for e in ends if rng.random() < 0.2]
    return seq, h.event(seq, ends, checkpoints)


def random_save(h, rng, seqs, resume) -> None:
    seq, event = random_event(h, rng, seqs, resume)
    h.offer(event, seq)
    h.put(members(event))


@pytest.mark.parametrize("resume", ["state", "kv_prefix"])
def test_quiescent_hit_equals_oracle_deepest(store_factory, resume):
    _, h = store_factory(resume=resume)
    rng = random.Random(1)
    seqs: list[list[int]] = []
    for _ in range(40):
        random_save(h, rng, seqs, resume)
    for seq in seqs:
        for n in range(1, len(seq) + 1):
            assert h.hit(seq[:n]) == h.deepest(seq[:n])
    assert all(h.hit(seq) > 0 for seq in seqs)


def test_kv_prefix_alias_resumes_between_records(store_factory):
    _, h = store_factory(resume="kv_prefix")
    h.save(SEQ, h.layout.record_ends(3))
    assert h.hit(SEQ[:1]) == h.deepest(SEQ[:1]) == 4


# Retention.


def test_superseded_tail_goes_first_and_shared_window_survives(store_factory):
    _, h = store_factory()
    h.save(SEQ, [4, 8, 12], checkpoints=[4])
    assert h.pressure(1) == [("ns0", H[1])]
    assert all(o in h.backend for o in h.objects(window(1)))
    assert h.hit(SEQ[:1]) == 4
    assert h.hit(SEQ) == 12


def test_record_with_children_loses_only_its_tail(store_factory):
    _, h = store_factory()
    h.save(SEQ[:2], [4, 8], checkpoints=[4])
    assert h.pressure(1) == [("ns0", H[0])]
    assert h.hit(SEQ[:1]) == 0
    assert h.hit(SEQ[:2]) == 8


def test_read_only_match_leaves_eviction_order_unchanged(store_factory):
    _, h = store_factory()
    h.save(X, [8])
    h.save(Y, [8])
    assert h.match(X) == 8
    assert h.pressure(1) == [("ns0", block_hashes(X)[1])]


# Differential: random commits, partial and late saves, losses, evictions,
# switches and expiry.


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("resume", ["state", "kv_prefix"])
def test_randomized_match_equals_oracle_and_loads_right_bytes(
    store_factory, resume, seed
):
    _, h = store_factory(resume=resume, pending_ttl_s=20)
    rng = random.Random(seed)
    seqs: list[list[int]] = []
    # Events built but not yet offered (may go stale) or not yet saved.
    unoffered: list[tuple[list[int], SnapshotsOffered]] = []
    unsaved: list[SnapshotsOffered] = []
    layouts = [("ns0", "obj0"), ("ns1", "obj0"), ("ns2", "obj1")]
    for _ in range(400):
        op = rng.random()
        if op < 0.25 or not seqs:
            random_save(h, rng, seqs, resume)
        elif op < 0.35:
            seq, event = random_event(h, rng, seqs, resume)
            keys = members(event)
            skip = {(rng.choice(keys), rng.randrange(h.shards))}
            h.offer(event, seq)
            h.put(keys, skip=skip)
        elif op < 0.4:
            seq, event = random_event(h, rng, seqs, resume)
            h.offer(event, seq)
            unsaved.append(event)
        elif op < 0.45:
            seq, event = random_event(h, rng, seqs, resume)
            h.put(members(event))
            unoffered.append((seq, event))
        elif op < 0.5 and (unoffered or unsaved):
            if unoffered and (not unsaved or rng.random() < 0.5):
                h.offer(*reversed(unoffered.pop(rng.randrange(len(unoffered)))))
            else:
                h.put(members(unsaved.pop(rng.randrange(len(unsaved)))))
        elif op < 0.6 and h.backend:
            h.lose(rng.choice(list(h.backend)))
        elif op < 0.68 and h.backend:
            h.drop(rng.choice(list(h.backend)))
        elif op < 0.8:
            h.pressure(rng.randint(1, 8))
        elif op < 0.85:
            h.switch_namespace(*rng.choice(layouts))
        elif op < 0.9:
            h.advance(rng.uniform(0, 15))
        else:
            seq = rng.choice(seqs)
            assert h.hit(seq, request_id="probe") == h.deepest(seq)
        for seq in seqs:
            assert h.match(seq) == h.deepest(seq)
