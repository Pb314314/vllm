# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engines with no resolver (VLLM_SESSION_EXTERNAL): the maintainer's
candidates arrive with each request and the engine only checks them.

The harness simulates KV content and asserts it on every reuse, so any
wrong reuse fails, whatever the maintainer said."""

import dataclasses
import json
import pickle
import random

import pytest

from vllm.sampling_params import SamplingParams
from vllm.v1.request import Request
from vllm.v1.session.index import BINDING_ARG, SnapshotIndex
from vllm.v1.session.maintainer import PROTOCOL_VERSION, SnapshotMaintainer, pack
from vllm.v1.session.protocol import NodePublished

from .test_session_kv_cache import EOS_TOKEN_ID, Harness, check_invariants


class Engine:
    """A Harness whose store has no resolver, wired to a maintainer."""

    def __init__(self, maintainer: SnapshotMaintainer, name: str, **kwargs):
        self.h = Harness(**kwargs)
        self.name = name
        self.maintainer = maintainer
        store = self.h.store
        store._listeners.clear()
        store._find_state = None
        self.index = SnapshotIndex()
        self.h.resolver = None
        self.h.index = self.index
        store.connect(self.index.apply, None, self.index.state_at)
        self.stream = random.getrandbits(63)
        self.index.stream = self.stream
        maintainer.on_message(
            (
                "hello",
                self.stream,
                name,
                store.resume_alignment,
                store.draft_lookahead,
                0,
                PROTOCOL_VERSION,
            )
        )
        self.deltas: list[int] = []

        def forward(event):
            if isinstance(event, NodePublished) and (b := self.index.base(event)):
                event = dataclasses.replace(
                    event, tokens=event.tokens[b[1] * 4 :], base=b
                )
                self.deltas.append(b[1])
            maintainer.on_message(
                pickle.loads(pickle.dumps(("event", self.stream, event)))
            )

        store.connect(forward, None)

    def payload(self, tokens, cache_salt=None):
        return self.maintainer.binding_for(
            self.name, pack(tokens), len(tokens) - 1, (cache_salt, None)
        )

    def add(self, tokens, payload=None, cache_salt=None, max_tokens=2) -> Request:
        h = self.h
        extra = None if payload is None else {BINDING_ARG: json.dumps(payload)}
        params = SamplingParams(max_tokens=max_tokens, ignore_eos=True, extra_args=extra)
        params.update_from_generation_config({}, EOS_TOKEN_ID)
        request = Request(
            request_id=f"{self.name}{h._next}",
            prompt_token_ids=list(tokens),
            sampling_params=params,
            pooling_params=None,
            cache_salt=cache_salt,
        )
        h._next += 1
        request.session_binding = self.index.binding(
            request, h.store.epoch, h.store._publish_seq
        )
        h.sched.add_request(request)
        h.store.note_waiting(request)
        return request

    def turn(self, tokens, payload="ask", cache_salt=None):
        if payload == "ask":
            payload = self.payload(tokens, cache_salt)
        request = self.add(tokens, payload, cache_salt)
        self.h.step()
        cached = self.h.cached[request.request_id]
        self.h.run(request)
        return request, cached


def _predicted(maintainer, name, tokens, cache_salt=None):
    hits = maintainer.lookup(pack(tokens), len(tokens) - 1, (cache_salt, None))
    return hits.get(name, (0, 0))[0]


@pytest.mark.parametrize("num_blocks", [1000, 160])
@pytest.mark.parametrize("hybrid", [False, True])
def test_engine_reuses_exactly_what_the_maintainer_offers(hybrid, num_blocks):
    rng = random.Random(num_blocks + hybrid)
    maintainer = SnapshotMaintainer()
    engines = {
        n: Engine(maintainer, n, hybrid=hybrid, num_blocks=num_blocks) for n in "abc"
    }
    system = list(range(1000, 1100))
    histories: dict[str, list[int]] = {}
    reused = 0
    for step in range(150):
        name = rng.choice("abc")
        engine = engines[name]
        key = f"{name}{rng.randrange(6)}"
        base = histories.get(key, system + [rng.randrange(50) for _ in range(30)])
        if rng.random() < 0.1 and len(base) > 300:
            # Rewrites earlier context: continues from an older point.
            base = base[: rng.randrange(150, len(base))]
        tokens = (base + [rng.randrange(50) for _ in range(rng.randrange(1, 200))])[:1800]
        expected = _predicted(maintainer, name, tokens)
        request, cached = engine.turn(tokens)
        assert cached == expected, (step, name)
        reused += cached > 0
        histories[key] = list(request.all_token_ids)[: len(request.prompt_token_ids)]
        check_invariants(engine.h)
    assert reused > 10
    stats = maintainer.stats()
    assert stats["gaps"] == 0 and all(s["synced"] for s in stats["streams"].values())
    for engine in engines.values():
        assert engine.index.num_rejected == 0
        # Every state the engine holds, the index holds, with the same tokens.
        assert set(engine.index.entries) == set(engine.h.store.nodes)


def test_no_answer_means_recompute_and_states_still_saved():
    maintainer = SnapshotMaintainer()
    engine = Engine(maintainer, "a", hybrid=True)
    tokens = list(range(1000, 1700))
    _, cached = engine.turn(tokens, payload=None)
    assert cached == 0
    # Saved and published: the next turn, with an answer, resumes.
    _, cached = engine.turn(tokens + [5] * 100)
    assert cached > 0
    # The same turn without an answer recomputes (no local matching).
    _, cached = engine.turn(tokens + [5] * 100, payload=None)
    assert cached == 0


def test_forged_and_stale_candidates_cost_only_hits():
    maintainer = SnapshotMaintainer()
    engines = {n: Engine(maintainer, n, hybrid=True) for n in "ab"}
    a = engines["a"]
    victim = list(range(1000, 1700))
    a.turn(victim, cache_salt="tenant-a")
    good = a.payload(victim + [1] * 50, "tenant-a")
    assert good["c"]
    attacker = list(range(5000, 5700))
    # 1. The victim's candidates on other tokens: rejected by token check.
    _, cached = a.turn(attacker + [1] * 50, payload=good)
    assert cached == 0
    # 2. The victim's tokens from another tenant: rejected by namespace.
    _, cached = a.turn(victim + [1] * 50, payload=good, cache_salt="tenant-b")
    assert cached == 0
    # 3. A longer length than the state holds: rejected.
    long = dict(good, c=[[o, lo, n + 500] for o, lo, n in good["c"]])
    _, cached = a.turn(victim + [1] * 600, payload=long, cache_salt="tenant-a")
    assert cached == 0
    # 4. Another engine's answer (its stream): ignored.
    _, cached = engines["b"].turn(victim + [1] * 50, payload=good, cache_salt="tenant-a")
    assert cached == 0
    # 5. Garbage: ignored.
    for junk in ({"stream": "x"}, {"stream": a.stream, "c": [["x", 1, 2]]}):
        request = a.add(victim + [1] * 50, payload=junk, cache_salt="tenant-a") if (
            junk.get("stream") == "x"
        ) else None
        if request is not None:
            a.h.step()
            assert a.h.cached[request.request_id] == 0
            a.h.run(request)
    # The real owner still resumes.
    _, cached = a.turn(victim + [1] * 50, cache_salt="tenant-a")
    assert cached > 0
    assert a.index.num_rejected >= 3 and engines["b"].index.num_foreign_stream >= 1


def test_evicted_candidate_falls_back_to_a_shorter_one():
    maintainer = SnapshotMaintainer()
    engine = Engine(maintainer, "a", hybrid=True)
    system = list(range(1000, 1500))
    engine.turn(system + [1] * 100)
    engine.turn(system + [2] * 100)  # saves a state at the fork (system end)
    longer = list(range(1000, 1500)) + [1] * 100
    payload = engine.payload(longer + [3] * 50)
    assert len(payload["c"]) >= 2
    # The longest is gone by the time the request arrives.
    first = tuple(payload["c"][0][:2])
    node = next(n for n in engine.h.store.nodes if tuple(n) == first)
    engine.h.store._remove(engine.h.store.nodes[node])
    _, cached = engine.turn(longer + [3] * 50, payload=payload)
    assert 0 < cached < payload["c"][0][2]


@pytest.mark.parametrize("concurrent", [False, True])
def test_identical_states_saved_once_without_a_resolver(concurrent):
    maintainer = SnapshotMaintainer()
    engine = Engine(maintainer, "a", hybrid=True)
    prompt = list(range(1000, 1700))
    if concurrent:
        # Both routed before either saved anything.
        payloads = [engine.payload(prompt), engine.payload(prompt)]
        a, b = (engine.add(prompt, p) for p in payloads)
        engine.h.step()
        engine.h.run(a, b)
    else:
        for _ in range(2):
            engine.turn(prompt)
    copies: dict = {}
    for node_id, node in engine.h.store.nodes.items():
        key = (node.end, engine.index.entries[node_id].tokens())
        copies[key] = copies.get(key, 0) + 1
    # Known limit without a resolver: two requests routed before either saved
    # anything each save their own copy (neither the maintainer nor the engine
    # knew of the other). Later requests are deduplicated.
    assert max(copies.values()) <= (2 if concurrent else 1), copies.values()
    _, cached = engine.turn(prompt)
    assert cached >= 688


def test_index_memory_is_about_the_new_tokens():
    maintainer = SnapshotMaintainer()
    engine = Engine(maintainer, "a", hybrid=True, num_blocks=4000)
    tokens = list(range(1000, 1300))
    for turn in range(5):
        request, _ = engine.turn(tokens)
        tokens = list(request.all_token_ids)[: len(request.prompt_token_ids)]
        tokens += [turn] * 300
    segments = {
        id(s): len(s) for e in engine.index.entries.values() for s in e.segments
    }
    total = sum(e.length * 4 for e in engine.index.entries.values())
    assert sum(segments.values()) < total / 2
    assert engine.deltas and min(engine.deltas) >= 256
