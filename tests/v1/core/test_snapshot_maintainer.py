# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The maintainer's per-instance answer must equal what each engine's store
then reuses."""

import pickle
import random

import pytest

from vllm.v1.session.maintainer import SnapshotMaintainer, pack
from vllm.v1.session.protocol import NodeId, NodePublished, StoreReset

from .test_session_kv_cache import Harness


def _attach(h: Harness, maintainer: SnapshotMaintainer, instance: str) -> None:
    stream = random.getrandbits(63)
    maintainer.on_message(
        ("hello", stream, instance, h.store.resume_alignment, h.store.draft_lookahead)
    )

    def forward(event):
        # Through pickle, as on the wire.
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
    assert stats["gaps"] == 0
    assert all(s["synced"] for s in stats["streams"].values())


def test_lost_event_marks_stream_unsynced():
    maintainer = SnapshotMaintainer()
    maintainer.on_message(("hello", 1, "a"))
    event = NodePublished(2, NodeId(1, 0), 4, pack([1, 2, 3, 4]), None, "r")
    maintainer.on_message(("event", 1, event))
    assert not maintainer.streams[1].synced
    assert maintainer.lookup(pack([1, 2, 3, 4, 5]), 4) == {}


def test_route_prefers_hits_until_loaded():
    maintainer = SnapshotMaintainer(decode_weight=100)
    maintainer.on_message(("hello", 1, "a"))
    maintainer.on_message(("hello", 2, "b"))
    tokens = list(range(1000))
    published = NodePublished(1, NodeId(1, 0), 900, pack(tokens[:900]), None, "r")
    maintainer.on_message(("event", 1, published))
    assert maintainer.lookup(pack(tokens), 999) == {"a": (900, 900)}
    instance, hit, _ = maintainer.route("q0", pack(tokens), 999, ["a", "b"])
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
        maintainer.on_message(("hello", stream, name))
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
    maintainer.on_message(("hello", 1, "a"))
    event = NodePublished(1, NodeId(1, 0), 4, pack([1, 2, 3, 4]), None, "r")
    maintainer.on_message(("event", 1, event))
    maintainer.streams[1].last_seen -= 3600
    maintainer.expire()
    assert maintainer.lookup(pack([1, 2, 3, 4, 5]), 4) == {}
    assert maintainer.stats()["tree_nodes"] == 0
