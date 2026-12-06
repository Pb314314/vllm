# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The snapshot lifecycle as a state machine (store.snapshot_state): under a
random multi-session workload, with and without a host tier and under memory
pressure, every observed change of state is one the design allows.

States are sampled once per scheduler step, so changes within one step show
as a single transition (e.g. none -> idle: published and sealed at once)."""

import collections
import random

import pytest

from .test_session_kv_cache import Harness, check_invariants, history

# (from, to) the design allows, sampled per step.
ALLOWED = {
    # Saved: written, then sealed (or both within one step).
    ("none", "writing"), ("none", "idle"), ("none", "attached"),
    ("writing", "idle"), ("writing", "prompt_end"), ("writing", "attached"),
    ("writing", "reserved"), ("writing", "superseded"),
    # Cut: the writer was aborted or preempted before sealing.
    ("writing", "gone"),
    ("prompt_end", "idle"), ("prompt_end", "superseded"), ("idle", "prompt_end"),
    # Its request finished and another attached within the same step.
    ("prompt_end", "attached"), ("prompt_end", "reserved"),
    # Used: queued requests reserve, running ones attach.
    ("idle", "reserved"), ("idle", "attached"), ("reserved", "attached"),
    ("reserved", "idle"), ("superseded", "reserved"), ("superseded", "attached"),
    ("offloaded", "reserved"),
    # Done with: superseded by the request's newer state, or idle again.
    ("attached", "idle"), ("attached", "superseded"), ("attached", "reserved"),
    ("reserved", "superseded"), ("superseded", "idle"),
    # Attached and superseded within one step (a request whose prompt fits
    # one step and that stops after its first token).
    ("idle", "superseded"),
    # Memory: offloaded to the host tier, reloaded, or evicted. Attached
    # states are not protected: the running request holds the blocks it uses
    # (its own copy of recurrent state), so eviction frees only the state's
    # own pages. Reserved ones go last, not never.
    ("idle", "offloaded"), ("superseded", "offloaded"), ("reserved", "offloaded"),
    ("attached", "offloaded"), ("offloaded", "idle"), ("offloaded", "superseded"),
    ("idle", "gone"), ("superseded", "gone"), ("offloaded", "gone"),
    ("reserved", "gone"), ("attached", "gone"),
}


def _run(seed: int, hybrid: bool, num_blocks: int, host_blocks):
    rng = random.Random(seed)
    h = Harness(hybrid=hybrid, num_blocks=num_blocks, host_blocks=host_blocks)
    store = h.store
    previous: dict = {}
    seen: collections.Counter = collections.Counter()

    def sample():
        ids = set(store.nodes) | set(previous)
        if h.host is not None:
            ids |= set(h.host.offloaded)
        for node_id in ids:
            state = store.snapshot_state(node_id)
            before = previous.get(node_id, "none")
            if before != state:
                seen[(before, state)] += 1
                assert (before, state) in ALLOWED, (seed, node_id, before, state)
            if state == "gone":
                previous.pop(node_id, None)
            else:
                previous[node_id] = state

    sessions: dict = {}
    live: list = []
    for _ in range(300):
        if rng.random() < 0.4 or not live:
            key = rng.randrange(8)
            base = sessions.get(
                key, list(range(1000, 1300)) + [rng.randrange(50) for _ in range(20)]
            )
            if rng.random() < 0.1 and len(base) > 400:
                base = base[: rng.randrange(300, len(base))]
            tokens = (base + [rng.randrange(50) for _ in range(rng.randrange(1, 300))])
            live.append((key, h.add(tokens[:1800], max_tokens=rng.randrange(1, 4))))
        h.step()
        sample()
        for key, request in list(live):
            if request.is_finished():
                sessions[key] = history(request)[: len(request.prompt_token_ids)]
                live.remove((key, request))
    while live:
        h.step()
        sample()
        live = [(k, r) for k, r in live if not r.is_finished()]
    check_invariants(h)
    return seen


@pytest.mark.parametrize(
    "hybrid,num_blocks,host_blocks",
    [(True, 1000, None), (True, 160, None), (False, 160, None),
     (True, 160, 200), (True, 120, 400)],
)
def test_snapshot_lifecycle_transitions_are_allowed(hybrid, num_blocks, host_blocks):
    seen = collections.Counter()
    for seed in range(3):
        seen += _run(seed, hybrid, num_blocks, host_blocks)
    # The workload exercises the lifecycle, not just saving.
    assert seen[("idle", "attached")] + seen[("reserved", "attached")] > 0
    if num_blocks < 1000:
        assert seen[("idle", "gone")] + seen[("idle", "offloaded")] > 0
