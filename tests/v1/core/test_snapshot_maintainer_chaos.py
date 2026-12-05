# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chaos test for the snapshot maintainer: several engines, real stores and
publishers, and a transport that loses messages; the maintainer restarts,
engines restart, stores reset, memory is tight, tenants and session ids mix
(some ids wrong or someone else's).

Invariant, checked before every request: whenever the maintainer follows an
engine's current stream, its answer for that engine equals what the engine's
store then reuses; it never offers a state across namespaces; and an engine it
knows it does not follow gets no answer at all."""

import pickle
import random

import pytest

from vllm.v1.session.maintainer import (
    EventPublisher,
    SnapshotMaintainer,
    pack,
    resolver_base,
    resolver_dump,
)

from .test_session_kv_cache import Harness


class LossyLink:
    """Maintainer transport that pickles every message and drops some."""

    def __init__(self, world: "World", rng: random.Random, loss: float) -> None:
        self.world, self.rng, self.loss = world, rng, loss
        self.dropped = 0

    def send(self, message):
        if self.rng.random() < self.loss:
            self.dropped += 1
            return
        self.world.maintainer.on_message(pickle.loads(pickle.dumps(message)))

    def ask(self, query):
        if self.rng.random() < self.loss:
            self.dropped += 1
            return None
        return self.world.maintainer.beat(*query[1:])


class World:
    def __init__(self, seed: int, hybrid: bool, num_blocks: int, loss: float):
        self.rng = random.Random(seed)
        self.hybrid, self.num_blocks = hybrid, num_blocks
        self.maintainer = SnapshotMaintainer()
        self.link = LossyLink(self, self.rng, loss)
        self.engines: dict[str, tuple[Harness, EventPublisher]] = {}
        for name in ("a", "b", "c"):
            self.start_engine(name)

    def start_engine(self, name: str) -> None:
        h = Harness(hybrid=self.hybrid, num_blocks=self.num_blocks)
        publisher = EventPublisher(
            "tcp://unused:0",
            name,
            h.store.resume_alignment,
            h.store.draft_lookahead,
            dump=resolver_dump(h.resolver),
            base=resolver_base(h.resolver),
            transport=self.link,
        )
        h.store.connect(publisher, h.resolver.resolve)
        self.engines[name] = (h, publisher)

    def follows(self, name: str) -> bool:
        _, publisher = self.engines[name]
        stream = self.maintainer.streams.get(publisher.stream)
        return (
            stream is not None
            and stream.synced
            and stream.seq == publisher.sent_seq
            and not publisher._resync.is_set()
        )


@pytest.mark.parametrize(
    "seed,hybrid,num_blocks,loss",
    [
        (1, False, 1000, 0.0),
        (2, True, 1000, 0.02),
        (3, False, 160, 0.05),
        (4, True, 160, 0.05),
        (5, True, 120, 0.10),
        (6, True, 160, 0.03),
        (7, False, 200, 0.03),
        (8, True, 1000, 0.01),
    ],
)
def test_chaos(seed, hybrid, num_blocks, loss):
    w = World(seed, hybrid, num_blocks, loss)
    rng = w.rng
    tenants = [None, "t1", "t2"]
    systems = {t: [rng.randrange(1000, 2000) for _ in range(300)] for t in tenants}
    histories: dict[tuple, list[int]] = {}
    checks = followed_checks = 0
    faults = {"maintainer_restart": 0, "engine_restart": 0, "store_reset": 0}
    for step in range(500):
        roll = rng.random()
        if roll < 0.01:
            w.maintainer = SnapshotMaintainer()
            faults["maintainer_restart"] += 1
        elif roll < 0.02:
            w.start_engine(rng.choice(list(w.engines)))
            faults["engine_restart"] += 1
        elif roll < 0.03:
            h, _ = w.engines[rng.choice(list(w.engines))]
            h.store.reset_prefix_cache()
            faults["store_reset"] += 1
        # Heartbeats: most engines beat most steps.
        for _, publisher in w.engines.values():
            if rng.random() < 0.7:
                publisher.beat_once()

        name = rng.choice(list(w.engines))
        h, _ = w.engines[name]
        tenant = rng.choice(tenants)
        key = (name, tenant, rng.randrange(5))
        base = histories.get(key, systems[tenant] + [rng.randrange(50) for _ in range(20)])
        tokens = (base + [rng.randrange(50) for _ in range(rng.randrange(1, 150))])[:1700]
        session_id = rng.choice([f"{key}", f"{key}", "someone-else", None])
        namespace = (tenant, None)

        answers = w.maintainer.lookup(pack(tokens), len(tokens) - 1, namespace, session_id)
        following = w.follows(name)
        stream = w.maintainer.streams.get(w.engines[name][1].stream)
        knows = stream is not None and stream.synced
        # Never across namespaces: another tenant's view of the same tokens
        # must not include states this tenant cannot see -- checked below by
        # equality with the store, which keeps namespaces apart.
        request = h.add(tokens, max_tokens=2, session_id=session_id, cache_salt=tenant)
        h.step()
        reused = h.cached[request.request_id]
        checks += 1
        if following:
            followed_checks += 1
            assert answers.get(name, (0, 0))[0] == reused, (step, name, faults)
        elif not knows:
            # The maintainer knows it does not follow this engine (unknown
            # stream, a gap seen, a dump awaited): no answer for it at all.
            # (A tail of lost events it has not noticed yet only makes it
            # answer from an older view: safe, as states never change.)
            assert name not in answers, (step, name, answers)
        h.run(request)
        histories[key] = list(request.all_token_ids)

    # Recovery keeps the maintainer following most of the time (each request
    # sends several events, so heavy loss means frequent resyncs).
    floor = 0.5 if loss <= 0.05 else 0.25
    assert followed_checks > checks * floor, (followed_checks, checks, w.link.dropped)
    stats = w.maintainer.stats()
    if loss:
        assert w.link.dropped > 0
