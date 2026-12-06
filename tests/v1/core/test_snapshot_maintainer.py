# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The maintainer's per-instance answer must equal what each engine's store
then reuses."""

import dataclasses
import pickle
import random

import pytest

from vllm.v1.session.maintainer import (
    PROTOCOL_VERSION,
    SnapshotMaintainer,
    pack,
    resolver_base,
)
from vllm.v1.session.protocol import NodeId, NodePublished, StoreReset

from .test_session_kv_cache import Harness, history


def _hello(stream, instance, alignment=1, lookahead=0, base_seq=0):
    return ("hello", stream, instance, alignment, lookahead, base_seq, PROTOCOL_VERSION)


DELTAS: list[int] = []


def _attach(h: Harness, maintainer: SnapshotMaintainer, instance: str) -> None:
    stream = random.getrandbits(63)
    maintainer.on_message(
        _hello(stream, instance, h.store.resume_alignment, h.store.draft_lookahead)
    )

    base = resolver_base(h.resolver)

    def forward(event):
        # Through pickle, as on the wire; new states as deltas, as the
        # engine's publisher sends them.
        if isinstance(event, NodePublished) and (b := base(event)) is not None:
            event = dataclasses.replace(event, tokens=event.tokens[b[1] * 4 :], base=b)
            DELTAS.append(b[1])
        maintainer.on_message(pickle.loads(pickle.dumps(("event", stream, event))))

    h.store.connect(forward, h.resolver.resolve)


def _predicted(maintainer, instance, tokens):
    return maintainer.lookup(pack(tokens), len(tokens) - 1).get(instance, (0, 0))[0]


@pytest.mark.parametrize("num_blocks", [1000, 160])
@pytest.mark.parametrize("hybrid", [False, True])
def test_lookup_matches_what_each_store_reuses(hybrid, num_blocks):
    rng = random.Random(num_blocks)
    maintainer = SnapshotMaintainer()
    engines = {
        name: Harness(hybrid=hybrid, num_blocks=num_blocks) for name in ("a", "b", "c")
    }
    for name, h in engines.items():
        _attach(h, maintainer, name)
    system = list(range(1000, 1100))
    histories: dict[str, list[int]] = {}
    checked = 0
    for turn in range(120):
        name = rng.choice(list(engines))
        h = engines[name]
        key = f"{name}{rng.randrange(6)}"
        base = histories.get(key, system + [rng.randrange(50) for _ in range(30)])
        tokens = base + [rng.randrange(50) for _ in range(rng.randrange(1, 200))]
        tokens = tokens[:1800]
        expected = {n: _predicted(maintainer, n, tokens) for n in engines}
        request = h.add(tokens, max_tokens=2)
        h.step()
        assert h.cached[request.request_id] == expected[name], (turn, name)
        checked += expected[name] > 0
        h.run(request)
        histories[key] = list(request.prompt_token_ids)
    assert checked > 5
    stats = maintainer.stats()
    # Every state is a replica of exactly one logical snapshot.
    tree = maintainer.tree
    assert set(tree.logical_of) == set(tree.nodes)
    assert sum(map(len, tree.replicas.values())) == len(tree.nodes)
    assert stats["gaps"] == 0
    assert all(s["synced"] for s in stats["streams"].values())


def test_lost_event_marks_stream_unsynced():
    maintainer = SnapshotMaintainer()
    maintainer.on_message(_hello(1, "a"))
    event = NodePublished(2, NodeId(1, 0), 4, pack([1, 2, 3, 4]), None, "r")
    maintainer.on_message(("event", 1, event))
    assert not maintainer.streams[1].synced
    assert maintainer.lookup(pack([1, 2, 3, 4, 5]), 4) == {}


def test_route_prefers_hits_until_loaded():
    maintainer = SnapshotMaintainer(decode_weight=100)
    maintainer.on_message(_hello(1, "a"))
    maintainer.on_message(_hello(2, "b"))
    tokens = list(range(1000))
    published = NodePublished(1, NodeId(1, 0), 900, pack(tokens[:900]), None, "r")
    maintainer.on_message(("event", 1, published))
    assert maintainer.lookup(pack(tokens), 999) == {"a": (900, 900)}
    instance, hit, _, _ = maintainer.route("q0", pack(tokens), 999, ["a", "b"])
    assert (instance, hit) == ("a", 900)
    # A cold request goes to the idle instance.
    assert maintainer.route("q1", pack([7] * 50), 49, ["a", "b"])[0] == "b"
    maintainer.finished("q1")
    # Pile in-flight requests on a until its hit no longer pays.
    for i in range(10):
        maintainer.route(f"p{i}", pack(tokens), 999, ["a"])
    assert maintainer.route("q2", pack(tokens), 999, ["a", "b"])[0] == "b"
    for i in range(10):
        maintainer.finished(f"p{i}")
    maintainer.finished("q0")
    maintainer.finished("q2")
    assert maintainer.load["a"].inflight == 0
    assert maintainer.load["a"].pending_prefill == 0
    assert maintainer.load["b"].pending_prefill == 0


def test_shared_prefix_stored_once_and_reset_drops_one_store():
    maintainer = SnapshotMaintainer()
    system = list(range(500))
    for stream, name in ((1, "a"), (2, "b")):
        maintainer.on_message(_hello(stream, name))
        tokens = system + [stream] * 100
        event = NodePublished(1, NodeId(stream, 0), 600, pack(tokens), None, "r")
        maintainer.on_message(("event", stream, event))
    # One vertex holds the shared 500 tokens, one leaf per store.
    root = maintainer.tree.roots[(None, None)]
    (shared,) = root.children.values()
    assert shared.depth == 500 and len(shared.children) == 2
    query = pack(system + [2] * 100 + [9])
    assert maintainer.lookup(query, 600) == {"a": (500, 600), "b": (600, 600)}
    maintainer.on_message(("event", 2, StoreReset(2, 1)))
    assert maintainer.lookup(query, 600) == {"a": (500, 500)}
    assert maintainer.stats()["tree_nodes"] == 1


def test_timeout_drops_the_store():
    maintainer = SnapshotMaintainer()
    maintainer.on_message(_hello(1, "a"))
    event = NodePublished(1, NodeId(1, 0), 4, pack([1, 2, 3, 4]), None, "r")
    maintainer.on_message(("event", 1, event))
    maintainer.streams[1].last_seen -= 3600
    maintainer.expire()
    assert maintainer.lookup(pack([1, 2, 3, 4, 5]), 4) == {}
    assert maintainer.stats()["tree_nodes"] == 0


def _two_engines(hybrid=True):
    maintainer = SnapshotMaintainer()
    engines = {name: Harness(hybrid=hybrid) for name in ("a", "b")}
    for name, h in engines.items():
        _attach(h, maintainer, name)
    return maintainer, engines


def _turn(h, tokens, session_id=None, cache_salt=None):
    request = h.add(tokens, max_tokens=2, session_id=session_id, cache_salt=cache_salt)
    h.step()
    cached = h.cached[request.request_id]
    h.run(request)
    return request, cached


def test_namespaces_never_share_states():
    maintainer, engines = _two_engines()
    tokens = list(range(1000, 1600))
    _turn(engines["a"], tokens, cache_salt="tenant-a")
    probe = pack(tokens + [1])
    # Same tokens, another tenant (or none): nothing anywhere.
    assert maintainer.lookup(probe, 600, ("tenant-b", None)) == {}
    assert maintainer.lookup(probe, 600) == {}
    assert maintainer.lookup(probe, 600, ("tenant-a", None))["a"][0] > 0
    # And the engine agrees: tenant b recomputes.
    _, cached = _turn(engines["a"], tokens + [1], cache_salt="tenant-b")
    assert cached == 0


def test_someone_elses_session_id_grants_nothing():
    maintainer, engines = _two_engines()
    victim = list(range(1000, 1600))
    _turn(engines["a"], victim, session_id="victim")
    stats = maintainer.stats()
    assert stats["sessions"] == 1
    # An attacker names the victim's session with other tokens.
    attacker = list(range(5000, 5600))
    hits = maintainer.route("q", pack(attacker), 599, ["a", "b"], (None, None), "victim")
    assert hits[1] == 0 and hits[2] == {}
    assert maintainer.stats()["session_mismatch"] == 1
    maintainer.finished("q")
    # The engine reuses nothing either.
    _, cached = _turn(engines["a"], attacker, session_id="victim")
    assert cached == 0
    # The real session still continues (by its tokens).
    request, cached = _turn(engines["a"], victim + [7] * 50, session_id="victim")
    assert cached > 0


def test_session_hint_verified_and_breaks_ties():
    maintainer, engines = _two_engines()
    system = list(range(1000, 1500))
    # The same system prompt on both instances; the session lives on b.
    _turn(engines["a"], system + [1] * 100)
    previous, _ = _turn(engines["b"], system + [2] * 100, session_id="s")
    # The next turn carries the reply.
    tokens = list(previous.all_token_ids) + [3] * 50
    instance, hit, hits, _ = maintainer.route(
        "q", pack(tokens), len(tokens) - 1, ["a", "b"], (None, None), "s"
    )
    assert instance == "b" and hit == hits["b"][0] > hits.get("a", (0, 0))[0]
    assert maintainer.stats()["session_verified"] == 1


def test_new_sessions_reuse_the_system_prompt_state():
    """A new session (no session id, or an unknown one) is matched from the
    root, so it starts from the shared system prompt's state."""
    maintainer, engines = _two_engines()
    h = engines["a"]
    system = list(range(1000, 1700))
    _turn(h, system + [1] * 100, session_id="s1")
    _turn(h, system + [2] * 100, session_id="s2")
    tokens = system + [3] * 100
    predicted = maintainer.lookup(pack(tokens), len(tokens) - 1, (None, None), "s3")
    _, cached = _turn(h, tokens, session_id="s3")
    assert cached == predicted["a"][0] > 0
    assert cached >= len(system) - len(system) % h.store.resume_alignment - 64


def test_bad_messages_and_queries_never_take_the_maintainer_down():
    from vllm.v1.session.maintainer import _apply_safely, answer

    maintainer = SnapshotMaintainer()
    h = Harness(hybrid=True)
    _attach(h, maintainer, "a")
    request, _ = _turn(h, list(range(100, 700)))
    tokens = list(request.all_token_ids) + [1] * 20
    assert _predicted(maintainer, "a", tokens) > 0
    # Garbage bytes, a message of the wrong shape, an event that cannot apply.
    _apply_safely(maintainer, b"not a pickle")
    _apply_safely(maintainer, pickle.dumps(("event",)))
    sid = next(iter(maintainer.streams))
    _apply_safely(maintainer, pickle.dumps(("event", sid, object())))
    assert maintainer.num_bad_messages == 3
    # The stream with the bad event is no longer trusted: no answer, and its
    # next heartbeat asks for a resync.
    assert "a" not in maintainer.lookup(pack(tokens), len(tokens) - 1)
    assert maintainer.beat(sid, "a", 0, None) == "resync"
    # Bad queries get an error reply; good ones still work.
    for query in [("nope",), ("lookup", b"\x01\x02\x03", 2), ("route",)]:
        try:
            answer(maintainer, query)
        except Exception:
            maintainer.num_bad_queries += 1
    assert maintainer.num_bad_queries == 3
    assert answer(maintainer, ("stats",))["bad_messages"] == 3


def test_two_engines_with_one_instance_name_are_reported():
    maintainer = SnapshotMaintainer()
    maintainer.on_message(_hello(1, "dup"))
    maintainer.on_message(_hello(2, "dup"))  # replaces stream 1
    assert maintainer.num_instance_conflicts == 0
    # One late beat of the replaced stream (built before a resync) is fine.
    assert maintainer.beat(1, "dup", 5, None) == "stale"
    assert maintainer.num_instance_conflicts == 0 and 2 in maintainer.streams
    # Stream 1 keeps beating: a second live engine with the same name. It is
    # reported and ignored; the newer stream keeps its place.
    assert maintainer.beat(1, "dup", 6, None) == "conflict"
    assert maintainer.num_instance_conflicts == 1
    assert 2 in maintainer.streams
    # A restarted engine (old stream silent) is not a conflict.
    maintainer.on_message(_hello(3, "solo"))
    maintainer.on_message(_hello(4, "solo"))
    maintainer.beat(4, "solo", 5, None)
    assert maintainer.num_instance_conflicts == 1


def test_lost_router_does_not_leave_load_forever(monkeypatch):
    import vllm.v1.session.maintainer as m

    maintainer = SnapshotMaintainer()
    maintainer.on_message(_hello(1, "a"))
    maintainer.route("r1", pack(list(range(50))), 49, ["a"])
    assert maintainer.load["a"].inflight == 1
    monkeypatch.setattr(m, "INFLIGHT_TIMEOUT_S", 0.0)
    maintainer.expire()
    assert maintainer.load["a"].inflight == 0
    assert maintainer.load["a"].pending_prefill == 0
    assert not maintainer.inflight_requests


def test_new_states_travel_as_deltas():
    """A growing session's states are sent as deltas from its previous state;
    the maintainer rebuilds the full path, and answers stay exact."""
    DELTAS.clear()
    maintainer = SnapshotMaintainer()
    h = Harness(hybrid=True)
    _attach(h, maintainer, "a")
    tokens = list(range(100, 700))
    for turn in range(5):
        request, cached = _turn(h, tokens)
        tokens = list(request.all_token_ids) + [turn] * 200
        predicted = _predicted(maintainer, "a", tokens)
        request = h.add(tokens, max_tokens=2)
        h.step()
        assert predicted == h.cached[request.request_id] > 0
        h.run(request)
    assert len(DELTAS) >= 3 and max(DELTAS) >= 1000


def test_a_delta_against_an_unknown_state_drops_the_stream():
    maintainer = SnapshotMaintainer()
    maintainer.on_message(_hello(1, "a"))
    event = NodePublished(1, NodeId(9, 9), 300, pack([1] * 44), (300,), "r", base=(NodeId(9, 1), 256))
    maintainer.on_message(("event", 1, event))
    assert maintainer.num_gaps == 1
    assert maintainer.beat(1, "a", 1, None) == "resync"


def test_engine_load_counts_only_uncached_prefill():
    from vllm.v1.session.maintainer import scheduler_load

    h = Harness()
    first = h.add(list(range(100, 900)), max_tokens=2)
    h.run(first)
    # Queued, not yet scheduled: it will resume from the first turn's state.
    second = h.add(history(first) + list(range(1, 50)), max_tokens=2)
    load = scheduler_load(h.sched)()
    assert load["waiting"] == 1
    assert load["pending_prefill"] < 100
    h.run(second)


def test_logical_snapshot_outlives_one_replica():
    """The same content on two instances is one logical snapshot with two
    physical replicas; it lives while either does."""
    maintainer, engines = _two_engines()
    tokens = list(range(1000, 1700))
    for name in ("a", "b"):
        _turn(engines[name], tokens)
    tree = maintainer.tree
    stats = tree.logical_stats()
    assert stats["logical_on_several_instances"] >= 1
    assert stats["logical_twice_on_one_instance"] == 0
    shared = next(
        n for n in tree.logical_of if len(tree.replicas_of(n)) == 2
    )
    logical = tree.logical_of[shared]
    replicas = tree.replicas_of(shared)
    # Instance a loses its copy: the snapshot is still on b.
    for node_id in replicas["a"]:
        engines["a"].store._remove(engines["a"].store.nodes[node_id], evicted=True)
    assert logical in tree.replicas and list(tree.replicas_of(replicas["b"][0])) == ["b"]
    # And b's too: gone.
    for node_id in replicas["b"]:
        engines["b"].store._remove(engines["b"].store.nodes[node_id], evicted=True)
    assert logical not in tree.replicas
    assert tree.logical_stats()["physical"] == len(tree.logical_of)
