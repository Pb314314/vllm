# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`SnapshotTable` behaviour outside the store-agnostic conformance suite:
refcounts, freed objects, pending limits and eviction order."""

from vllm.distributed.kv_transfer.kv_connector.store.interface import KVKey
from vllm.distributed.kv_transfer.kv_connector.store.snapshots import (
    SnapshotInfo,
    SnapshotsOffered,
    SnapshotTable,
)

from .conformance.harness import FA, STATE, G, ToyLayout, block_hashes

H = block_hashes([1, 2, 3])


def make_table(**kwargs) -> SnapshotTable:
    table = SnapshotTable(lambda ns, key: [key], **kwargs)
    table.switch("w", "ns")
    return table


def offer(table, hashes, ends, request_id="r") -> tuple[SnapshotInfo, ...]:
    infos = ToyLayout().infos(hashes, ends)
    table.offer("w", SnapshotsOffered(request_id, "ns", infos))
    return infos


def members(*infos: SnapshotInfo) -> list[KVKey]:
    return [k for i in infos for k in (*i.keys, *i.tail_keys)]


def chain(n: int) -> tuple[list, tuple[SnapshotInfo, ...]]:
    """A chain of `n` one-unit snapshots, declared as one event."""
    hashes = block_hashes(list(range(n)))
    infos = tuple(
        SnapshotInfo(
            id=hashes[i],
            end=(i + 1) * G,
            parent=hashes[i - 1] if i else None,
            parent_end=i * G,
            keys=[KVKey(FA, i * G, (i + 1) * G, hashes[i])],
            tail_keys=[KVKey(STATE, i * G, (i + 1) * G, hashes[i])],
        )
        for i in range(n)
    )
    return hashes, infos


def test_long_pending_chain_commits_when_its_root_lands_last():
    hashes, infos = chain(2000)
    table = make_table()
    table.offer("w", SnapshotsOffered("r", "ns", infos))
    table.on_held(members(*infos[1:]))
    assert table.match("w", hashes) == -1
    table.on_held(members(infos[0]))
    assert table.match("w", hashes) == 1999


def test_loss_at_the_root_of_a_long_chain_removes_it():
    hashes, infos = chain(2000)
    table = make_table()
    table.on_held(members(*infos))
    table.offer("w", SnapshotsOffered("r", "ns", infos))
    table.on_object_lost([infos[0].keys[0]])
    assert table.match("w", hashes) == -1
    assert not any(table.referenced(k) for k in members(*infos))


def test_released_objects_are_no_longer_held():
    table = make_table()
    (s12,) = offer(table, H, [12])
    table.on_held(members(s12))
    assert set(table.release("ns", H[2], tail_only=False)) == set(members(s12))
    offer(table, H, [12], request_id="again")
    assert table.match("w", H) == -1


def test_release_returns_objects_freed_by_a_loss():
    table = make_table()
    s4, s8 = offer(table, H, [4, 8])
    table.on_held(members(s4, s8))
    table.on_object_lost([s8.tail_keys[0]])
    freed = table.release("ns", H[0], tail_only=False)
    assert set(freed) == set(members(s4, s8)) - {s8.tail_keys[0]}


def test_expired_pending_child_takes_its_tailless_parent_along():
    now = [0.0]
    table = make_table(pending_ttl_s=10, now=lambda: now[0])
    s4, s8 = offer(table, H, [4, 8])
    table.on_held([*members(s4), *s8.keys])
    table.on_object_lost([s4.tail_keys[0]])
    now[0] = 11
    table.expire()
    assert not any(table.referenced(k) for k in members(s4, s8))


def test_pending_cap_drops_the_oldest_declaration():
    table = make_table(pending_cap=1)
    x, y = block_hashes([5]), block_hashes([6])
    (sx,) = offer(table, x, [4], request_id="x")
    (sy,) = offer(table, y, [4], request_id="y")
    table.on_held(members(sx, sy))
    assert table.match("w", x) == -1
    assert table.match("w", y) == 0


def test_object_shared_by_records_survives_until_the_last_one():
    """S4's and S8's prefix keys live in one chunk object."""
    table = SnapshotTable(lambda ns, key: ["c0"] if key.group_id == FA else [key])
    table.switch("w", "ns")
    s4, s8 = offer(table, H, [4, 8])
    table.on_held(["c0", *s4.tail_keys, *s8.tail_keys])
    assert table.match("w", H[:2]) == 1
    assert "c0" not in table.release("ns", H[1], tail_only=False)
    assert table.referenced("c0")


def test_touch_creates_nothing():
    table = make_table()
    table.on_held(ToyLayout().read_keys(H, 4))
    table.touch("w", H[0])
    assert table.match("w", H) == -1


def test_pending_child_does_not_keep_a_tip_from_being_superseded():
    """S4 has a committed child S8 and a pending child S8' of another
    request: its tail is still superseded and goes before the older leaf."""
    table = make_table()
    s4, s8 = offer(table, H, [4, 8])
    table.on_held(members(s4, s8))
    other = block_hashes([1, 9])
    offer(table, other, [8], request_id="other")
    table.touch("w", H[0])
    assert table.victims()[0] == ("ns", H[0], True)
