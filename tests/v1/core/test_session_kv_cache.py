# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Session KV reuse through the real scheduler, KV manager and resolver.

Requests carry no session id unless stated: the resolver must find reuse from
token content alone, and the store must never hand out KV whose content or
ownership is wrong.
"""

import random
from array import array
from collections import Counter

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.session_host_tier import SessionHostTier
from vllm.v1.core.session_kv_cache_manager import (
    SessionKVCacheManager,
    validate_session_request,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.session.protocol import Candidate, NodeId, NodePublished, SessionBinding
from vllm.v1.session.resolver import SessionResolver, SessionState, pack_tokens

from .utils import (
    EOS_TOKEN_ID,
    create_scheduler,
    full_layer,
    mamba_layer,
    new_mamba_spec,
    sliding_window_layer,
)

pytestmark = pytest.mark.cpu_test

BLOCK = 16
SAMPLED = 7


@pytest.fixture(autouse=True)
def _strict_session_cache(monkeypatch):
    """Any state the store fails to save, other than for memory pressure or a
    format limit, is an error in these tests."""
    monkeypatch.setenv("VLLM_SESSION_STRICT", "1")


class Harness:
    def __init__(
        self,
        num_blocks: int = 1000,
        hybrid: bool = False,
        num_speculative_blocks: int = 0,
        sliding_window: int | None = None,
        window_block: int = BLOCK,
        ring: bool = False,
        compress_ratio: int = 1,
        second_block: int | None = None,
        host_blocks: int | None = None,
        snapshot_blocks: int | None = None,
        **kwargs,
    ):
        def spec(block_size: int, tokens_per_state: int = 1) -> AttentionSpec:
            return AttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                tokens_per_state=tokens_per_state,
            )

        groups = None
        attention = full_layer(spec(BLOCK, compress_ratio))
        if sliding_window is not None:
            groups = [
                attention,
                sliding_window_layer(spec(window_block), sliding_window),
            ]
        if hybrid:
            groups = [
                attention,
                mamba_layer(
                    new_mamba_spec(block_size=2048),
                    num_speculative_blocks=num_speculative_blocks,
                ),
            ]
        if second_block is not None:
            # A second attention group with another block size (DeepSeek V4.1
            # has seven, of 8 to 128 tokens).
            groups = [attention, full_layer(spec(second_block))]
        if ring:
            # A ring buffer: the open group of a compressed cache (DeepSeek V4.1
            # compressor state, GLM-5.3-Flash indexer tail).
            groups = (groups or [attention]) + [
                CircularBufferManager.layer_config(spec(8))
            ]
        self.sched: Scheduler = create_scheduler(
            session_cache=True,
            num_blocks=num_blocks,
            block_size=BLOCK,
            max_model_len=2048,
            kv_cache_groups=groups,
            scheduler_block_size=(
                2048 if hybrid else 2 * BLOCK if second_block is not None else None
            ),
            **kwargs,
        )
        self.store: SessionKVCacheManager = self.sched.kv_cache_manager  # type: ignore[assignment]
        self.resolver = SessionResolver()
        self.store.connect(
            self.resolver.apply, self.resolver.resolve, self.resolver.state_at
        )
        self._next = 0
        # Tokens each request reused when it was first scheduled.
        self.cached: dict[str, int] = {}
        # Simulated KV content: a slot (or Mamba state) holds the key of the
        # token prefix it was computed from.
        self.slots: dict[int, dict[int, int]] = {}
        self.states: dict[int, int] = {}
        # A host memory tier, with its blocks' simulated content.
        self.host = None
        self.host_kv: dict[int, tuple[dict[int, int], int | None]] = {}
        if host_blocks is not None:
            self.host = SessionHostTier(host_blocks, snapshot_blocks)
            self.store.attach_host_tier(self.host)

    def add(
        self,
        tokens: list[int],
        max_tokens: int = 3,
        session_id: str | None = None,
        cache_salt: str | None = None,
    ) -> Request:
        params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
        params.update_from_generation_config({}, EOS_TOKEN_ID)
        request = Request(
            request_id=f"r{self._next}",
            prompt_token_ids=list(tokens),
            sampling_params=params,
            pooling_params=None,
            session_id=session_id,
            cache_salt=cache_salt,
        )
        self._next += 1
        request.session_binding = self.resolver.resolve(request)
        self.sched.add_request(request)
        self.store.note_waiting(request)
        return request

    def step(self):
        output = self.sched.schedule()
        transfers = self.host.build_transfers() if self.host is not None else None
        if transfers is not None:
            self._start_transfers(transfers)
        for new in output.scheduled_new_reqs:
            self.cached.setdefault(new.req_id, new.num_computed_tokens)
        # The worker gathers every source before writing any destination.
        copies = output.kv_cache_block_copies or ()
        sources = [
            (dict(self.slots.get(c.src_block_id, {})), self.states.get(c.src_block_id))
            for c in copies
        ]
        for copy, (slots, state) in zip(copies, sources):
            self.slots[copy.dst_block_id] = slots
            if state is not None:
                self.states[copy.dst_block_id] = state
            else:
                self.states.pop(copy.dst_block_id, None)
        # The simulated model keeps a speculative step's state per accepted
        # count in the speculative blocks, like the real kernels.
        for _, block_ids, num_accepted_tokens, dst in output.mamba_state_copies or ():
            self.states[dst] = self.states[block_ids[num_accepted_tokens - 1]]
        # Within a step every attention layer writes all tokens' KV before any
        # request reads it; a recurrent state is read before it is updated.
        spans = []
        for req_id, num_tokens in output.num_scheduled_tokens.items():
            request = self.sched.requests[req_id]
            start = request.num_computed_tokens - num_tokens
            spans.append((request, start, start + num_tokens))
            self._verify(request, start, recurrent=True)
        for request, start, end in spans:
            self._write(request, start, end)
        for request, start, _ in spans:
            self._verify(request, start, recurrent=False)
        req_ids = list(output.num_scheduled_tokens)
        sampled = []
        for req_id in req_ids:
            request = self.sched.requests[req_id]
            # `schedule()` already advanced `num_computed_tokens`.
            done = request.num_computed_tokens >= request.num_tokens
            sampled.append([SAMPLED] if done else [])
        self.sched.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=sampled,
            ),
        )
        if transfers is not None:
            self._finish_transfers(transfers)
        check_invariants(self)
        return output

    def _start_transfers(self, transfers) -> None:
        # Copies back run before the forward reads them.
        _, _, _, _, load_host, load_gpu = transfers
        for h, g in zip(load_host, load_gpu):
            slots, state = self.host_kv[h]
            self.slots[g] = dict(slots)
            if state is None:
                self.states.pop(g, None)
            else:
                self.states[g] = state

    def _finish_transfers(self, transfers) -> None:
        # Stores read what this step's forward wrote; both complete now.
        store_event, store_gpu, store_host, load_event, _, _ = transfers
        for g, h in zip(store_gpu, store_host):
            self.host_kv[h] = (dict(self.slots.get(g, {})), self.states.get(g))
        if store_event >= 0:
            self.host.on_store_reports({store_event: 1}, 1)
        if load_event >= 0:
            self.host.take_finished_loads(
                set(self.host.load_event_to_ids()[load_event])
            )

    def _recurrent(self, manager) -> bool:
        """Groups holding one state block updated in place: Mamba, and ring
        buffers where the store saves them as state."""
        return isinstance(manager, MambaManager) or (
            isinstance(manager, CircularBufferManager) and bool(self.store._ring_groups)
        )

    def _groups(self, request: Request):
        for manager in self.store.coordinator.single_type_managers:
            if self.store._positional(manager):
                yield manager, manager.req_to_blocks[request.request_id]

    def _verify(self, request: Request, end: int, recurrent: bool) -> None:
        """The KV the request reads must come from its own token prefix."""
        keys = prefix_keys(request.all_token_ids, end)
        for manager, blocks in self._groups(request):
            if self._recurrent(manager) != recurrent:
                continue
            if recurrent:
                if end:
                    assert self.states.get(blocks[0].block_id) == keys[end]
                continue
            size = manager.block_size
            window = getattr(manager.manager_config.params, "sliding_window", None)
            # A query at `end` attends keys `(end - window, end]`.
            for pos in range(max(0, end - window + 1) if window else 0, end):
                slot = self.slots.get(blocks[pos // size].block_id, {})
                assert slot.get(pos % size) == keys[pos + 1], (request, pos)

    def _write(self, request: Request, start: int, end: int) -> None:
        end = min(end, request.num_tokens)
        keys = prefix_keys(request.all_token_ids, end)
        for manager, blocks in self._groups(request):
            if self._recurrent(manager):
                self.states[blocks[0].block_id] = keys[end]
                continue
            size = manager.block_size
            for pos in range(start, end):
                block_id = blocks[pos // size].block_id
                self.slots.setdefault(block_id, {})[pos % size] = keys[pos + 1]

    def run(self, *requests: Request, max_steps: int = 100):
        for _ in range(max_steps):
            if all(r.is_finished() for r in requests):
                return
            self.step()
        raise AssertionError("requests did not finish")

    def session(self, request: Request):
        assert request.session_binding is not None
        return self.resolver.sessions.get(request.session_binding.session_id)


def check_invariants(h: Harness) -> None:
    store = h.store
    expected: Counter[int] = Counter()
    for node in store.nodes.values():
        assert node.end > 0
        for group in node.blocks:
            expected.update(b.block_id for b in group)
    assert store._held == Counter(
        {i: n for i, n in expected.items() if not store.block_pool.blocks[i].is_null}
    )
    for manager in store.coordinator.single_type_managers:
        for blocks in manager.req_to_blocks.values():
            expected.update(b.block_id for b in blocks if not b.is_null)
    # Endpoints of state rebuilds queued for the next step.
    for _, slots, _, dst in store._state_copies:
        expected.update(b.block_id for b in [*slots, dst])
    # Blocks of states being copied back from host memory.
    for blocks in h.host.reloading.values() if h.host is not None else ():
        expected.update(b.block_id for group in blocks for b in group if not b.is_null)
    # Endpoints of block copies queued for the next step.
    for manager in store.coordinator.single_type_managers:
        for source, dst in manager._pending_cow_copies:
            expected.update(b.block_id for b in (source, dst))
    for block in store.block_pool.blocks:
        if not block.is_null:
            assert block.ref_cnt == expected[block.block_id], block.block_id
            assert block.block_hash is None
    num_free = sum(b.ref_cnt == 0 for b in store.block_pool.blocks if not b.is_null)
    assert store.block_pool.get_num_free_blocks() == num_free
    # Same process, no lag: the resolver mirrors the store exactly, plus the
    # ghosts of evicted session states.
    if h.resolver is not None:
        assert h.resolver.seq == store.seq
    if h.host is not None:
        # Host blocks are referenced by copies, copies in flight and the GPU
        # blocks nodes hold; the rest are free.
        host = h.host
        refs: Counter[int] = Counter()
        for copy in host.copies.values():
            if copy.key is None:
                refs.update(copy.host_blocks())
        for records in host._stores.values():
            for _, copy, _ in records:
                refs.update(copy.host_blocks())
        refs.update(entry[0] for entry in host._of_gpu.values())
        assert host._refs == refs
        assert host._of_gpu.keys() <= store._held.keys()
        assert sorted(host._free + list(refs)) == list(range(host.num_blocks))
        if host.keyed:
            # Snapshot store space: completed copies and stores in flight.
            assert host.keyed_used == sum(
                len(c.host_blocks()) for c in host.copies.values()
            ) + sum(refs.values()) - sum(
                1 for entry in host._of_gpu.values()
            )
            assert host.keyed_used <= host.capacity_blocks
    offloaded = h.host.offloaded if h.host is not None else set()
    assert not offloaded & store.nodes.keys()
    if h.resolver is None:
        # No resolver (external maintainer): the engine's index records
        # exactly the store's states.
        index = h.index
        assert index.entries.keys() == store.nodes.keys() | offloaded
        for node_id, node in store.nodes.items():
            assert index.entries[node_id].length == node.end
    else:
        assert (
            h.resolver.nodes.keys() - h.resolver.ghosts.keys()
            == store.nodes.keys() | offloaded
        )
        assert not h.resolver.ghosts.keys() & store.nodes.keys()
        for node_id, node in store.nodes.items():
            assert h.resolver.nodes[node_id].end == node.end
    if not store.block_pool.enable_kv_cache_events:
        # Block hashes are computed only to report KV cache events.
        for request in h.sched.requests.values():
            assert not request.block_hashes


def prefix_keys(tokens, end: int) -> list[int]:
    keys = [0]
    for token in tokens[:end]:
        keys.append(hash((keys[-1], token)))
    return keys


def history(request: Request) -> list[int]:
    return list(request.all_token_ids)


def test_anonymous_continuation_resumes_at_block_boundary():
    h = Harness()
    first = h.add(list(range(100, 140)))
    h.run(first)
    assert first.num_computed_tokens == 42  # last sampled token not computed

    second = h.add(history(first) + list(range(200, 210)))
    output = h.step()
    # Attention-only: recompute the partial block rather than copy it.
    assert h.cached[second.request_id] == 32
    assert output.num_scheduled_tokens[second.request_id] == 43 + 10 - 32
    assert not output.kv_cache_block_copies
    assert h.session(second) is h.session(first)
    h.run(second)
    assert h.session(first).state == SessionState.IDLE


def test_concurrent_requests_share_a_running_prompt():
    h = Harness()
    system = list(range(300, 348))
    first = h.add(system + [1, 2, 3], max_tokens=20)
    h.step()
    h.step()  # first's prompt is published once its decode is allocated
    second = h.add(system + [4, 5, 6], max_tokens=2)
    h.step()
    assert h.cached[second.request_id] == 48
    assert h.session(second) is not h.session(first)
    h.run(first, second)


def test_fork_of_active_session_gets_its_own_session():
    h = Harness()
    root = h.add(list(range(40)))
    h.run(root)
    base = history(root)
    child = h.add(base + [1, 1], max_tokens=10)
    sibling = h.add(base + [2, 2], max_tokens=2)
    h.step()
    assert h.cached[child.request_id] == h.cached[sibling.request_id] == 32
    assert h.session(child) is h.session(root)
    assert h.session(sibling) is not h.session(root)
    h.run(child, sibling)


def test_edited_history_does_not_reuse_stale_kv():
    h = Harness()
    first = h.add(list(range(64)))
    h.run(first)
    edited = list(range(20)) + [999] * 50
    second = h.add(edited)
    h.step()
    assert h.cached[second.request_id] == 16
    assert h.session(second) is not h.session(first)
    assert h.session(first).cursor is not None
    h.run(second)


def test_namespaces_are_isolated():
    h = Harness()
    first = h.add(list(range(64)))
    h.run(first)
    params = SamplingParams(max_tokens=2, ignore_eos=True)
    params.update_from_generation_config({}, EOS_TOKEN_ID)
    salted = Request("salted", history(first) + [5], params, None, cache_salt="x")
    salted.session_binding = h.resolver.resolve(salted)
    h.sched.add_request(salted)
    h.step()
    assert h.cached[salted.request_id] == 0
    h.run(salted)


def test_evicted_candidate_falls_back_to_surviving_shorter_state():
    h = Harness()
    root = h.add(list(range(48)))
    h.run(root)
    # Branch inside root, so root's state is not covered by the branch.
    branch = h.add(history(root)[:32] + list(range(500, 532)))
    h.run(branch)
    late = h.add(history(branch) + [9])
    # Evict the branch's state before `late` is scheduled.
    h.store._remove(h.store.nodes[h.session(branch).cursor])
    h.step()
    assert h.cached[late.request_id] == 32
    h.run(late)


def test_attention_state_covered_by_its_continuation_is_dropped(monkeypatch):
    """Attention-only: a continuation that resumed an earlier state at its
    last block boundary holds every position that state can be resumed at,
    so once it finishes the earlier state is dropped; a request matching only
    the earlier prefix resumes from the continuation's state."""
    # The old default: a state its own continuation covers is dropped.
    monkeypatch.setenv("VLLM_SESSION_KEEP_SUPERSEDED", "0")
    h = Harness()
    root = h.add(list(range(48)))
    h.run(root)
    root_id = h.session(root).cursor
    later = h.add(history(root) + list(range(500, 532)))
    h.run(later)
    assert root_id not in h.store.nodes
    assert root_id not in h.resolver.nodes
    branch = h.add(history(root) + [9])
    h.step()
    assert h.cached[branch.request_id] == len(history(root)) // BLOCK * BLOCK
    h.run(branch)


def test_intermediate_hybrid_state_is_evicted_without_its_descendant(monkeypatch):
    """A state holds every block it needs, so evicting an earlier state of a
    conversation frees its saved recurrent state while the later state still
    resumes the whole conversation."""
    # The old default: a state its own continuation covers is dropped.
    monkeypatch.setenv("VLLM_SESSION_KEEP_SUPERSEDED", "0")
    h = Harness(hybrid=True)
    first = h.add(list(range(40)), max_tokens=3)
    h.run(first)
    earlier = h.store.nodes[h.session(first).cursor]
    second = h.add(history(first) + list(range(300, 310)))
    h.run(second)
    later = h.store.nodes[h.session(second).cursor]
    assert later.end > earlier.end
    (state,) = earlier.blocks[1]
    # The next turn continued from it, so it is already gone.
    assert earlier.node_id not in h.store.nodes
    assert state.ref_cnt == 0
    third = h.add(history(second) + [7, 8])
    h.step()
    assert h.cached[third.request_id] == later.end
    h.run(third)


def test_memory_pressure_trims_idle_states_not_running_requests():
    h = Harness(num_blocks=24)
    finished = []
    for i in range(4):
        request = h.add([1000 * (i + 1) + t for t in range(60)], max_tokens=2)
        h.run(request)
        finished.append(request)
    assert h.store.nodes
    big = h.add(list(range(5000, 5000 + 300)), max_tokens=2)
    h.run(big)
    assert big.num_preemptions == 0
    assert h.store.num_evicted_blocks > 0


def test_abort_returns_session_to_idle_and_frees_nothing_shared():
    h = Harness()
    first = h.add(list(range(40)))
    h.run(first)
    second = h.add(history(first) + [3], max_tokens=50)
    h.step()
    assert h.session(first).state == SessionState.ACTIVE
    h.sched.finish_requests([second.request_id], RequestStatus.FINISHED_ABORTED)
    check_invariants(h)
    assert h.session(first).state == SessionState.IDLE
    third = h.add(history(first) + [4])
    h.step()
    assert h.cached[third.request_id] == 32
    assert h.session(third) is h.session(first)
    h.run(third)


def test_reset_invalidates_bindings():
    h = Harness()
    first = h.add(list(range(40)))
    h.run(first)
    pending = h.add(history(first) + [1])
    assert h.sched.reset_prefix_cache()
    assert not h.store.nodes
    h.step()
    assert h.cached[pending.request_id] == 0
    h.run(pending)


def test_hybrid_resumes_only_at_commit_points():
    h = Harness(hybrid=True)
    first = h.add(list(range(40)))
    h.run(first)
    second = h.add(history(first) + [5, 6])
    output = h.step()
    assert h.cached[second.request_id] == 42
    # Both the attention tail block and the Mamba state are copied.
    assert len(output.kv_cache_block_copies) == 2
    h.run(second)
    # Diverging before first's saved state has no state to resume from.
    third = h.add(history(first)[:30] + [8] * 20)
    h.step()
    assert h.cached[third.request_id] == 0
    h.run(third)


@pytest.mark.parametrize("budget", [8192, 24])
@pytest.mark.parametrize(
    "hybrid,sliding_window,ring",
    [
        (False, None, False),
        (True, None, False),
        (False, 32, False),
        (False, None, True),
        (True, None, True),
    ],
)
@pytest.mark.parametrize("host_blocks", [None, 50])
@pytest.mark.parametrize("seed", range(8))
def test_fuzz_invariants(
    seed: int,
    hybrid: bool,
    sliding_window: int | None,
    ring: bool,
    budget: int,
    host_blocks: int | None,
):
    rng = random.Random(seed)
    h = Harness(
        num_blocks=60,
        hybrid=hybrid,
        sliding_window=sliding_window,
        ring=ring,
        max_num_batched_tokens=budget,
        host_blocks=host_blocks,
    )
    done: list[Request] = []
    live: list[Request] = []
    for _ in range(400):
        op = rng.random()
        if op < 0.35 or not live:
            if done and rng.random() < 0.7:
                base = history(rng.choice(done))
                cut = rng.choice([len(base), len(base), rng.randrange(len(base))])
                tokens = base[:cut] + [
                    rng.randrange(50) for _ in range(rng.randrange(1, 20))
                ]
            else:
                tokens = [rng.randrange(50) for _ in range(rng.randrange(1, 80))]
            live.append(h.add(tokens[:300], max_tokens=rng.randrange(1, 8)))
        elif op < 0.42:
            victim = rng.choice(live)
            h.sched.finish_requests([victim.request_id], RequestStatus.FINISHED_ABORTED)
            check_invariants(h)
        elif op < 0.44:
            h.sched.reset_prefix_cache()
            check_invariants(h)
        else:
            h.step()
        for request in [r for r in live if r.is_finished()]:
            live.remove(request)
            done.append(request)
    while live:
        h.step()
        live = [r for r in live if not r.is_finished()]
    for state in h.resolver.sessions.values():
        assert state.state != SessionState.ACTIVE
    assert h.store.num_attached_requests > 0


def test_store_rejects_non_commit_point_candidates():
    """The store, not only the resolver, enforces resumable positions."""
    h = Harness(hybrid=True)
    first = h.add(list(range(40)))
    h.run(first)
    second = h.add(history(first) + [5])
    node_id = h.session(first).cursor
    binding = second.session_binding
    assert binding is not None
    second.session_binding = SessionBinding(
        binding.epoch, binding.session_id, (Candidate(node_id, 30),), h.store.seq
    )
    h.step()
    assert h.cached[second.request_id] == 0
    h.run(second)


def test_failed_admission_keeps_idle_states():
    """A request that cannot fit even after eviction must not destroy the
    cache on the way to failing."""
    h = Harness(num_blocks=24)
    first = h.add(list(range(60)), max_tokens=2)
    h.run(first)
    nodes = dict(h.store.nodes)
    blocker = h.add(list(range(1000, 1000 + 16 * 15)), max_tokens=40)
    h.step()
    too_big = h.add(list(range(2000, 2000 + 16 * 12)), max_tokens=2)
    h.step()
    assert too_big.status == RequestStatus.WAITING
    assert nodes.keys() <= h.store.nodes.keys()
    h.run(blocker, too_big)


def test_aborted_request_publishes_without_moving_session():
    h = Harness()
    first = h.add(list(range(40)))
    h.run(first)
    cursor = h.session(first).cursor
    second = h.add(history(first) + list(range(300, 340)), max_tokens=50)
    h.step()
    h.step()
    h.sched.finish_requests([second.request_id], RequestStatus.FINISHED_ABORTED)
    check_invariants(h)
    assert h.session(first).cursor == cursor
    third = h.add(history(second) + [1])
    h.step()
    assert h.cached[third.request_id] >= len(history(first)) + 32
    h.run(third)


def test_same_step_arrivals_share_the_prompt_being_computed():
    h = Harness()
    system = list(range(400, 448))
    first = h.add(system + [1, 2], max_tokens=4)
    second = h.add(system + [3, 4], max_tokens=4)
    h.step()
    assert h.cached[first.request_id] == 0
    assert h.cached[second.request_id] == 48
    h.run(first, second)


def test_prompt_is_shared_while_it_is_still_prefilling():
    h = Harness(max_num_batched_tokens=32)
    first = h.add(list(range(500, 600)), max_tokens=2)
    h.step()
    h.step()
    second = h.add(list(range(500, 564)) + [1, 2, 3], max_tokens=2)
    h.run(first, second)
    assert h.cached[second.request_id] == 64


def test_preempted_writer_does_not_extend_a_node_it_no_longer_writes():
    """After preemption a request recomputes into fresh blocks, so it must not
    append to its old node: that node's partial last block was never filled
    past the old end."""
    h = Harness(max_num_batched_tokens=24)
    prompt = list(range(700, 760))
    writer = h.add(prompt, max_tokens=2)
    h.step()  # computes [0, 24): its node ends inside block 1
    h.sched.running.remove(writer)
    h.sched._preempt_request(writer, timestamp=0.0)
    check_invariants(h)
    for _ in range(3):
        h.step()  # resumes at 16 and recomputes past 24
    reader = h.add(prompt[:40] + [1, 2], max_tokens=2)
    h.run(writer, reader)
    assert h.cached[reader.request_id] >= 32


def test_waiting_request_match_does_not_preempt_running_requests():
    """As with prefix caching, a waiting request that cannot be admitted must
    not keep the idle state it matched from a running request that grows."""
    h = Harness(num_blocks=24)
    done = h.add(list(range(3000, 3160)), max_tokens=2)
    h.run(done)
    running = h.add(list(range(4000, 4128)), max_tokens=100)
    h.step()
    waiting = h.add(history(done) + list(range(5000, 5200)), max_tokens=2)
    h.run(running, waiting, max_steps=300)
    assert running.num_preemptions == 0


def test_continued_attention_state_is_dropped_without_eviction(monkeypatch):
    """A continuation that covers the earlier state replaces it once it
    finishes, freeing nothing through eviction."""
    # The old default: a state its own continuation covers is dropped.
    monkeypatch.setenv("VLLM_SESSION_KEEP_SUPERSEDED", "0")
    h = Harness()
    first = h.add(list(range(40)))
    h.run(first)
    earlier = h.store.nodes[h.session(first).cursor]
    assert earlier.end % BLOCK == 0
    second = h.add(history(first) + list(range(300, 340)))
    h.run(second)
    assert earlier.node_id not in h.store.nodes
    assert h.store.num_evicted_blocks == 0
    third = h.add(history(second) + [1])
    h.step()
    assert h.cached[third.request_id] == len(history(second)) // BLOCK * BLOCK


def test_preempted_request_chunks_are_reclaimable():
    """Like prefix caching, a preempted request's computed chunks stay
    reusable but no longer pin memory while it waits."""
    h = Harness(max_num_batched_tokens=32)
    writer = h.add(list(range(800, 900)), max_tokens=2)
    h.step()
    h.step()  # [0, 64) published in its own node
    h.sched.running.remove(writer)
    h.sched._preempt_request(writer, timestamp=0.0)
    assert h.store._num_reclaimable_blocks(100) == 64 // BLOCK
    h.run(writer)
    assert writer.num_computed_tokens == 101


def test_hybrid_saves_state_where_conversations_diverge():
    """A hybrid request that shares a prompt prefix with another stops a
    chunk at the divergence and saves its recurrent state there, so later
    conversations with the same system prompt resume from it."""
    h = Harness(hybrid=True)
    system = list(range(1000, 1100))
    first = h.add(system + list(range(2000, 2040)))
    h.run(first)
    second = h.add(system + list(range(3000, 3040)))
    h.run(second)
    assert h.cached[second.request_id] == 0
    third = h.add(system + list(range(4000, 4040)))
    h.step()
    assert h.cached[third.request_id] == len(system)
    h.run(third)


def test_admission_counts_a_whole_idle_conversation_as_reclaimable():
    """Like prefix caching, a request that fits only by evicting an entire
    idle conversation, not just its newest turn, is admitted."""
    h = Harness(num_blocks=24)
    turn = h.add(list(range(6000, 6060)), max_tokens=2)
    h.run(turn)
    for i in range(2):
        turn = h.add(history(turn) + list(range(7000 + 100 * i, 7060 + 100 * i)))
        h.run(turn)
    big = h.add(list(range(9000, 9000 + 16 * 20)), max_tokens=2)
    h.step()
    assert big.status == RequestStatus.RUNNING
    h.run(big)


def test_eagle_resume_stops_before_the_unshared_next_token():
    """EAGLE draft KV at a position also reflects the next token, which a
    stored state does not record past its end: resume at least one token
    before the shared content ends."""
    h = Harness()
    h.store.draft_lookahead = 1
    first = h.add(list(range(100, 146)), max_tokens=3)
    h.run(first)
    assert first.num_computed_tokens == 48
    second = h.add(history(first) + list(range(200, 210)))
    h.step()
    assert h.cached[second.request_id] == 32
    h.run(second)


def test_hybrid_running_prompt_lets_a_concurrent_request_save_the_divergence():
    """A hybrid prompt is published for matching while it runs, so a request
    arriving meanwhile still saves its state where the two diverge."""
    h = Harness(hybrid=True)
    system = list(range(1000, 1100))
    first = h.add(system + list(range(2000, 2040)), max_tokens=30)
    h.step()
    second = h.add(system + list(range(3000, 3040)), max_tokens=30)
    h.step()
    h.step()
    third = h.add(system + list(range(4000, 4040)))
    h.step()
    assert not first.is_finished()
    assert h.cached[third.request_id] == len(system)
    h.run(first, second, third)


def test_hybrid_with_speculative_state_resumes_where_its_prefill_ended():
    """Under speculative decoding a hybrid request's final state sits in a
    speculative block chosen by acceptance. Where the store cannot rebuild it,
    the prefill-end copy is what a continuation resumes from."""
    h = Harness(hybrid=True, num_speculative_blocks=2)
    h.store.final_speculative_state = False
    first = h.add(list(range(40)), max_tokens=5)
    h.run(first)
    second = h.add(history(first) + list(range(300, 310)))
    h.step()
    assert h.cached[second.request_id] == 40
    h.run(second)


def test_hybrid_with_speculative_state_resumes_where_it_stopped():
    """A speculative request's final state is rebuilt from the block its last
    step's acceptance selects, so a continuation resumes where it stopped."""
    h = Harness(hybrid=True, num_speculative_blocks=2)
    first = h.add(list(range(40)), max_tokens=5)
    h.run(first)
    # The rebuild runs with the next step; a request scheduled in that same
    # step cannot copy from it yet and resumes at the prefill end instead.
    h.step()
    second = h.add(history(first) + list(range(300, 310)))
    h.step()
    assert h.cached[second.request_id] == first.num_computed_tokens
    h.run(second)


def _add_with_priority(h: Harness, tokens: list[int], priority: int) -> Request:
    params = SamplingParams(max_tokens=2, ignore_eos=True)
    params.update_from_generation_config({}, EOS_TOKEN_ID)
    request = Request(f"p{h._next}", tokens, params, None, priority=priority)
    h._next += 1
    request.session_binding = h.resolver.resolve(request)
    h.sched.add_request(request)
    return request


@pytest.mark.parametrize("num_blocks", range(14, 30))
def test_priority_preemption_unpublishes_the_chunk_it_scheduled(num_blocks: int):
    """Under the priority policy a request can be preempted after its chunk
    was scheduled (and published) in the same step; that chunk is never
    computed, so nobody, including the request itself, may resume from it."""
    h = Harness(
        num_blocks=num_blocks,
        scheduling_policy="priority",
        long_prefill_token_threshold=32,
        max_num_batched_tokens=64,
    )
    low = _add_with_priority(h, list(range(1000, 1000 + 16 * 12)), priority=1)
    h.step()
    high = _add_with_priority(h, list(range(2000, 2000 + 16 * 6)), priority=0)
    h.run(low, high)


def test_hybrid_checkpoint_sharing_a_block_with_a_later_state_is_reclaimable():
    """A divergence inside a block leaves that block held by both the
    checkpoint and the later state; evicting both frees it, so an idle cache
    must still admit what an empty one admits."""

    def admits(h: Harness, num_tokens: int) -> bool:
        request = h.add(list(range(5000, 5000 + num_tokens)), max_tokens=1)
        h.step()
        return request.status != RequestStatus.WAITING

    largest = max(
        n
        for n in range(15, 16 * 40, 16)
        if admits(Harness(num_blocks=40, hybrid=True), n)
    )
    h = Harness(num_blocks=40, hybrid=True)
    system = list(range(1000, 1100))
    for suffix in (2000, 3000):
        h.run(h.add(system + list(range(suffix, suffix + 40))))
    assert any(b.ref_cnt > 1 for n in h.store.nodes.values() for b in n.blocks[0])
    assert admits(h, largest)


def test_streaming_input_is_rejected():
    params = SamplingParams(max_tokens=2)
    request = Request("s", [1, 2, 3], params, None, resumable=True)
    with pytest.raises(ValueError, match="streaming input"):
        validate_session_request(request)


def test_reset_with_running_requests_keeps_states():
    h = Harness()
    h.run(h.add(list(range(40))))
    nodes = dict(h.store.nodes)
    running = h.add(list(range(500, 540)), max_tokens=20)
    h.step()
    assert not h.store.reset_prefix_cache()
    assert nodes.keys() <= h.store.nodes.keys()
    h.run(running)


def test_ring_buffer_is_scratch_and_resume_stays_aligned():
    """A ring buffer (DeepSeek V4.1 compressor state) belongs to its request:
    states never hold it, and a continuation resumes at a block boundary with
    a fresh ring, as with prefix caching."""
    h = Harness(ring=True)
    first = h.add(list(range(100, 146)), max_tokens=3)
    h.run(first)
    ring = h.store.coordinator.single_type_managers[1]
    assert all(not node.blocks[1] for node in h.store.nodes.values())
    second = h.add(history(first) + list(range(200, 210)))
    h.step()
    assert h.cached[second.request_id] == 48
    assert len(ring.req_to_blocks[second.request_id]) == 1
    h.run(second)


def test_hybrid_with_compressed_cache_saves_only_whole_groups():
    """With a compressed cache (GLM-5.3 / DeepSeek V4.1 style), a group still
    being compressed lives in per-request scratch, so a hybrid state is saved
    only at multiples of the ratio: a request stopping mid-group saves where
    its prefill ends, rounded down, and continuations resume there."""
    h = Harness(hybrid=True, compress_ratio=4)
    first = h.add(list(range(41)), max_tokens=3)
    h.run(first)
    assert first.num_computed_tokens % 4
    points = [p for n in h.store.nodes.values() for p in n.commit_points or ()]
    assert points and all(p % 4 == 0 for p in points)
    second = h.add(history(first) + list(range(300, 310)))
    h.step()
    assert h.cached[second.request_id] == 40
    h.run(second)


def test_node_ids_are_never_reused_across_stores_or_resets():
    """A node id with a length must name the same tokens wherever it is seen,
    so ids differ between engines and across resets."""
    first, second = Harness(), Harness()
    for h in (first, second):
        h.run(h.add(list(range(40))))
    before = set(first.store.nodes)
    assert before.isdisjoint(second.store.nodes)
    assert first.store.reset_prefix_cache()
    first.run(first.add(list(range(40))))
    assert before.isdisjoint(first.store.nodes)


def test_store_events_round_trip_through_msgpack():
    """Events are plain data so the resolver can run in another process."""
    import msgspec

    from vllm.v1.session.protocol import NodeId, NodePublished, SessionBinding

    event = NodePublished(3, NodeId(2**62, 7), 16, b"\x01" * 64, (16,), "r")
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(event), type=NodePublished)
    assert decoded == event and isinstance(decoded.node_id, NodeId)
    h = Harness()
    h.run(h.add(list(range(40))))
    binding = h.resolver.resolve(h.add(list(range(40)) + [1]))
    encoded = msgspec.msgpack.encode(binding)
    assert msgspec.msgpack.decode(encoded, type=SessionBinding) == binding


def test_session_id_continues_its_session_directly():
    """A request naming its session resumes from that session's latest state
    without matching from the root, reusing exactly what matching would."""
    h = Harness()
    first = h.add(list(range(100, 140)), session_id="s")
    h.run(first)
    second = h.add(history(first) + list(range(200, 210)), session_id="s")
    assert h.resolver.num_direct == 1
    h.step()
    assert h.cached[second.request_id] == 32
    assert h.session(second) is h.session(first)
    h.run(second)


def test_session_id_with_rewritten_history_falls_back_to_matching():
    """A client that rewrites its history (dropped reasoning, edited tool
    output) no longer extends the session's state: the request is matched
    like any other and reuses the prefix it still shares."""
    h = Harness()
    first = h.add(list(range(100, 164)), session_id="s")
    h.run(first)
    rewritten = history(first)[:40] + list(range(900, 930))
    second = h.add(rewritten, session_id="s")
    assert h.resolver.num_direct == 0
    h.step()
    assert h.cached[second.request_id] == 32
    h.run(second)


def test_session_id_is_scoped_by_cache_salt():
    """Two tenants using the same session id never continue or release each
    other's sessions."""
    h = Harness()
    tokens = list(range(100, 164))
    mine = h.add(tokens, session_id="s", cache_salt="a")
    h.run(mine)
    theirs = h.add(history(mine) + [1, 2], session_id="s", cache_salt="b")
    assert h.resolver.num_direct == 0
    h.step()
    assert h.cached[theirs.request_id] == 0
    h.run(theirs)
    assert h.store.release(h.resolver.release(["s"], ("b", None))) > 0
    check_invariants(h)
    again = h.add(history(mine) + [3], session_id="s", cache_salt="a")
    assert h.resolver.num_direct == 1
    h.step()
    assert h.cached[again.request_id] == 64
    h.run(again)


def test_session_id_naming_an_anonymous_session_takes_it_over():
    """A request with a session id that continues a session without one names
    it, so ending that session later drops the id with it."""
    h = Harness()
    first = h.add(list(range(100, 164)))
    h.run(first)
    named = h.add(history(first) + [1, 2], session_id="s")
    assert h.session(named) is h.session(first)
    h.run(named)
    session = h.session(named)
    assert session is not None and session.client_id == "s"
    _release(h, "s")
    again = h.add(history(named) + [3], session_id="s")
    assert h.resolver.num_direct == 0
    h.run(again)


def test_session_id_never_continues_another_clients_session():
    """A request whose tokens extend another client's session forks it rather
    than taking over that client's id."""
    h = Harness()
    first = h.add(list(range(100, 164)), session_id="a")
    h.run(first)
    other = h.add(history(first) + [1, 2], session_id="b")
    assert h.session(other) is not h.session(first)
    h.run(other)
    # The fork's state covers `first`'s, so it replaced it; "a" still reuses it.
    again = h.add(history(first) + [5], session_id="a")
    assert h.session(again) is not h.session(other)
    h.step()
    assert h.cached[again.request_id] == 64
    h.run(again)


def test_session_id_on_a_busy_session_forks():
    """A second request naming a session whose request is still running
    cannot continue it; it is matched and gets a session of its own."""
    h = Harness()
    first = h.add(list(range(100, 164)), session_id="s")
    h.run(first)
    base = history(first)
    child = h.add(base + [1, 1], max_tokens=10, session_id="s")
    sibling = h.add(base + [2, 2], max_tokens=2, session_id="s")
    assert h.resolver.num_direct == 1
    assert h.session(sibling) is not h.session(child)
    h.run(child, sibling)


def test_eviction_spares_the_state_a_queued_request_resumes_from():
    """LRU would evict the oldest idle state even when a queued request is
    about to resume from it; the store takes other states first."""
    h = Harness()
    first = h.add(list(range(100, 164)), session_id="a")
    h.run(first)
    other = h.add(list(range(500, 564)), session_id="b")
    h.run(other)
    queued = h.add(history(first) + [1], session_id="a")
    assert queued.session_binding is not None
    state = queued.session_binding.candidates[0].node_id
    assert next(iter(h.store.nodes)) == state  # least recently used
    end = h.store.nodes[state].end
    assert h.store._evict(1)
    assert h.store.nodes[state].end == end
    h.step()
    assert h.cached[queued.request_id] == 64
    h.run(queued)


def test_recency_counts_from_when_a_request_stops():
    """A long request publishes its state early but uses it until it stops;
    LRU must not evict it before states whose requests stopped earlier."""
    h = Harness()
    long = h.add(list(range(100, 164)), max_tokens=20)
    h.step()
    short = h.add(list(range(500, 564)), max_tokens=2)
    h.step()
    long_state = h.store._own[long.request_id].node_id
    short_state = h.store._own[short.request_id].node_id
    h.run(short)
    h.run(long)
    assert list(h.store.nodes) == [short_state, long_state]


def test_finished_attention_state_drops_its_partial_block():
    """Attention-only states resume at block boundaries, so a finished state
    keeps no block past its last one, as prefix caching caches full blocks
    only."""
    h = Harness()
    first = h.add(list(range(100, 140)))
    h.run(first)
    (state,) = h.store.nodes.values()
    assert state.end == 32
    second = h.add(history(first) + list(range(200, 210)))
    h.step()
    assert h.cached[second.request_id] == 32
    h.run(second)


def test_eviction_trims_every_group_back_to_one_position():
    """With several attention groups, eviction gives up a state's tail in all
    of them at once instead of dropping the whole state."""
    h = Harness(second_block=2 * BLOCK)
    first = h.add(list(range(100, 228)), max_tokens=1)
    h.run(first)
    (state,) = h.store.nodes.values()
    end = state.end
    assert h.store._evict(1)
    assert state.node_id in h.store.nodes
    assert 0 < state.end < end and state.end % (2 * BLOCK) == 0
    again = h.add(history(first)[: state.end] + [1, 2])
    h.step()
    assert h.cached[again.request_id] == state.end
    h.run(again)


def test_hybrid_turn_that_drops_the_reply_resumes_at_the_prompt_end():
    """Reasoning templates drop a turn's thinking from the next prompt, so a
    hybrid final state no longer matches; the prompt-end state does. Once a
    session shows this, its turns keep only their prompt-end state."""
    h = Harness(hybrid=True)
    first = h.add(list(range(40)), max_tokens=3)
    h.run(first)
    prompt = list(first.prompt_token_ids)
    second = h.add(prompt + list(range(300, 310)))
    h.step()
    assert h.cached[second.request_id] == len(prompt)
    h.run(second)
    ends = {node.end for node in h.store.nodes.values()}
    assert len(second.prompt_token_ids) in ends
    assert second.num_computed_tokens not in ends
    third = h.add(list(second.prompt_token_ids) + [7, 8])
    h.step()
    assert h.cached[third.request_id] == len(second.prompt_token_ids)
    h.run(third)


def test_hybrid_turn_that_keeps_the_reply_drops_the_prompt_end_state():
    """A session whose next turn resumes from the final state no longer needs
    its prompt-end state, and its later turns save none."""
    h = Harness(hybrid=True)
    first = h.add(list(range(40)), max_tokens=3)
    h.run(first)
    assert {n.end for n in h.store.nodes.values()} == {
        32,
        40,
        first.num_computed_tokens,
    }
    second = h.add(history(first) + list(range(300, 310)))
    h.step()
    assert h.cached[second.request_id] == first.num_computed_tokens
    h.run(second)
    ends = {node.end for node in h.store.nodes.values()}
    assert 40 not in ends
    assert len(second.prompt_token_ids) not in ends


def test_running_request_keeps_its_prompt_end_state():
    """While a hybrid request decodes, the state at its prompt end is the only
    one a reply-dropping next turn could resume from: eviction keeps it."""
    h = Harness(hybrid=True)
    running = h.add(list(range(40)), max_tokens=20)
    for _ in range(3):
        h.step()
    (state,) = h.store._prompt_end.values()
    assert state in h.store._protected()
    h.run(running)


def test_eviction_drops_the_oldest_state_even_if_it_only_shares_blocks():
    """When a turn drops the previous reply (reasoning templates), the older
    state shares its whole prefix with the newer one and has no tail left to
    trim. Eviction must still take it first, as prefix caching evicts by age,
    instead of trimming younger states that are about to be reused."""
    h = Harness()
    first = h.add(list(range(100, 196)), max_tokens=3)
    h.run(first)
    second = h.add(list(range(100, 164)) + list(range(300, 360)))
    h.run(second)
    older, newer = list(h.store.nodes.values())
    assert older.end == 96 and newer.end > older.end
    while older.end > 64:  # its own tail goes first
        assert h.store._evict(1)
    end = newer.end
    assert h.store._evict(1)
    assert older.node_id not in h.store.nodes
    assert newer.end == end


def _preempt(h: Harness, request: Request) -> None:
    h.sched.running.remove(request)
    h.sched._preempt_request(request, timestamp=0.0)
    check_invariants(h)


def _reply_dropping_turns(h: Harness, extra: list[int], max_tokens: int) -> Request:
    first = h.add(list(range(40)), session_id="s")
    h.run(first)
    mid = h.add(list(first.prompt_token_ids) + list(range(60, 80)), session_id="s")
    h.run(mid)
    return h.add(
        list(mid.prompt_token_ids) + extra, max_tokens=max_tokens, session_id="s"
    )


def test_preempted_hybrid_request_resumes_its_own_prompt_end():
    """A preempted request's prompt-end state is no longer protected, and the
    request, re-resolved, resumes from it instead of its session's cursor."""
    h = Harness(hybrid=True)
    third = _reply_dropping_turns(h, list(range(300, 500)), max_tokens=50)
    for _ in range(4):
        h.step()
    state = h.store._prompt_end[third.request_id]
    _preempt(h, third)
    assert state not in h.store._protected()
    del h.cached[third.request_id]
    h.step()
    assert h.cached[third.request_id] == h.store.nodes[state].end
    h.run(third, max_steps=300)


def test_preempted_hybrid_request_finishes_in_a_tight_pool():
    h = Harness(hybrid=True, num_blocks=40)
    third = _reply_dropping_turns(h, list(range(300, 620)), max_tokens=60)
    for _ in range(4):
        h.step()
    _preempt(h, third)
    h.run(third, max_steps=200)


def test_reclaimable_count_leaves_out_states_eviction_keeps():
    """A running hybrid request's prompt-end state holds its own copied state
    block; eviction keeps it, so the pre-check must not count it, or eviction
    empties the store and still fails."""
    h = Harness(hybrid=True, num_blocks=60)
    idle = h.add(list(range(1000, 1100)))
    h.run(idle)
    running = h.add(list(range(40)), max_tokens=40)
    for _ in range(3):
        h.step()
    state = h.store._prompt_end[running.request_id]
    kept = {
        b.block_id
        for group in h.store.nodes[state].blocks
        for b in group
        if not b.is_null and b.ref_cnt == 1
    }
    assert kept
    store = h.store
    # What the pre-check says eviction can free, eviction must free.
    promised = store._num_reclaimable_blocks(10**6)
    assert store._ensure_free_blocks(store.block_pool.get_num_free_blocks() + promised)
    assert state in store.nodes
    h.run(running)


def test_preempted_fork_keeps_its_session():
    """A request re-resolved after preemption keeps its session, so no session
    is left active with no writer to finish it."""
    h = Harness()
    prompt = list(range(100, 140))
    r0 = h.add(prompt, max_tokens=30, session_id="s")
    h.step()
    r1 = h.add(prompt, max_tokens=30, session_id="s")
    h.step()
    r2 = h.add(prompt, max_tokens=2, session_id="s")
    h.run(r2)
    _preempt(h, r1)
    h.run(r0, r1)
    assert all(
        session.state == SessionState.IDLE for session in h.resolver.sessions.values()
    )


def _release(h: Harness, *client_ids: str) -> int:
    freed = h.store.release(h.resolver.release(list(client_ids)))
    check_invariants(h)
    return freed


def test_release_frees_an_ended_session():
    """A caller that knows a session (an RL trajectory) has ended frees all
    of its states at once instead of waiting for LRU."""
    h = Harness()
    free = h.store.block_pool.get_num_free_blocks()
    turn = h.add(list(range(100, 160)), session_id="traj")
    h.run(turn)
    turn = h.add(history(turn) + list(range(300, 340)), session_id="traj")
    h.run(turn)
    assert h.store.block_pool.get_num_free_blocks() < free
    assert _release(h, "traj") > 0
    assert h.store.block_pool.get_num_free_blocks() == free
    assert not h.store.nodes
    again = h.add(history(turn) + [1], session_id="traj")
    h.step()
    assert h.cached[again.request_id] == 0
    h.run(again)


def test_release_keeps_a_prompt_other_sessions_share_until_they_end():
    """GRPO-style rollouts share a prompt: releasing one trajectory frees only
    what it alone used; the shared prompt goes with the last one."""
    h = Harness()
    free = h.store.block_pool.get_num_free_blocks()
    prompt = list(range(1000, 1064))
    first = h.add(prompt + list(range(2000, 2030)), session_id="a")
    h.run(first)
    second = h.add(prompt + list(range(3000, 3030)), session_id="b")
    h.run(second)
    assert h.cached[second.request_id] == 64
    _release(h, "a")
    third = h.add(prompt + list(range(4000, 4030)), session_id="c")
    h.step()
    assert h.cached[third.request_id] == 64
    h.run(third)
    _release(h, "b", "c")
    assert not h.store.nodes
    assert h.store.block_pool.get_num_free_blocks() == free


def test_release_of_a_running_session_waits_for_its_request():
    """Releasing a session whose request is still running keeps that
    request's state until it stops, then frees it."""
    h = Harness()
    free = h.store.block_pool.get_num_free_blocks()
    running = h.add(list(range(500, 560)), max_tokens=20, session_id="s")
    h.step()
    own = h.store._own[running.request_id].node_id
    _release(h, "s")
    assert own in h.store.nodes
    h.run(running)
    assert not h.store.nodes
    assert h.store.block_pool.get_num_free_blocks() == free
    assert _release(h, "unknown") == 0


def test_sliding_window_state_keeps_only_the_window_before_commit_points():
    """Like prefix caching, a long conversation must not pin every
    sliding-window block it ever wrote: a state keeps the window before its
    commit point, and a continuation resumes exactly there."""
    h = Harness(sliding_window=32)
    first = h.add(list(range(100, 400)), max_tokens=3)
    h.run(first)
    node = max(h.store.nodes.values(), key=lambda n: n.end)
    window = [b for b in node.blocks[1] if not b.is_null]
    assert len(window) <= 32 // BLOCK + 2
    assert len(node.blocks[0]) == cdiv(node.end, BLOCK)
    second = h.add(history(first) + list(range(500, 520)))
    h.step()
    assert h.cached[second.request_id] == node.end
    h.run(second)


@pytest.mark.parametrize(
    "sliding_window,window_block", [(4, 4), (4, 16), (16, 16), (17, 16), (32, 16)]
)
def test_sliding_window_states_are_saved_for_any_window_size(
    sliding_window: int, window_block: int
):
    """Windows as short as a block (Inkling's short-conv state: 4 tokens in
    4-token blocks) must still be saved where requests stop and diverge."""
    h = Harness(sliding_window=sliding_window, window_block=window_block)
    first = h.add(list(range(100, 200)), max_tokens=3)
    h.run(first)
    assert any(n.commit_points for n in h.store.nodes.values())
    second = h.add(history(first) + list(range(500, 520)))
    h.step()
    assert h.cached[second.request_id] == first.num_computed_tokens
    h.run(second)


def test_sliding_window_conversations_share_a_system_prompt():
    """Models with sliding windows save the window where conversations
    diverge, like hybrid models, so a shared system prompt is reused."""
    h = Harness(sliding_window=32)
    system = list(range(1000, 1100))
    for suffix in (2000, 3000):
        h.run(h.add(system + list(range(suffix, suffix + 40))))
    third = h.add(system + list(range(4000, 4040)))
    h.step()
    assert h.cached[third.request_id] == len(system)
    h.run(third)


def test_hybrid_ring_state_needs_no_compression_alignment():
    """When the open group of a compressed cache lives in a ring buffer
    (GLM-5.3-Flash), the ring is saved with the recurrent state, so a request
    stopping mid-group is resumable right where it stopped, with no extra
    prefill chunk stop at an aligned position."""
    h = Harness(hybrid=True, compress_ratio=4, ring=True)
    assert h.store.commit_alignment == 1
    first = h.add(list(range(41)), max_tokens=3)
    h.run(first)
    assert first.num_computed_tokens % 4
    second = h.add(history(first) + list(range(300, 310)))
    h.step()
    assert h.cached[second.request_id] == first.num_computed_tokens
    h.run(second)


def test_hybrid_spec_decode_resume_one_token_before_prefill_end():
    """A resumed hybrid request whose only new token is padded for spec
    decode still stops where its prefill state is saved."""
    h = Harness(hybrid=True, num_speculative_blocks=2, num_speculative_tokens=2)
    first = h.add(list(range(40)), max_tokens=5)
    h.run(first)
    second = h.add(list(range(40)) + [999])
    h.step()
    assert h.cached[second.request_id] == 40
    h.run(second)


def test_attention_candidates_prefer_states_reaching_the_match():
    """Newer states holding only a prefix of the match must not crowd out an
    older state that holds all of it."""
    resolver = SessionResolver()
    tokens = list(range(1000))
    for local, end in enumerate((1000, 100, 200, 300, 400), start=1):
        resolver.apply(
            NodePublished(
                local, NodeId(1, local), end, pack_tokens(tokens[:end]), None, "r"
            )
        )
    path, matched = resolver._match(None, pack_tokens(tokens + [5]), 1000)
    candidates = resolver._candidates(path, matched)
    assert candidates[0] == Candidate(NodeId(1, 1), 1000)


def _image(identifier: str, offset: int, length: int):
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange

    return MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


IMAGE_TOKEN = 9


class _TextScheduled(Request):
    """The harness model has no encoder: placeholders are scheduled as text."""

    num_encoder_inputs = property(lambda self: 0)  # type: ignore[assignment]


def _add_with_images(h: Harness, prefix: list[int], images: list[str], suffix):
    tokens, features = list(prefix), []
    for identifier in images:
        features.append(_image(identifier, len(tokens), 40))
        tokens += [IMAGE_TOKEN] * 40
    tokens += suffix
    params = SamplingParams(max_tokens=3, ignore_eos=True)
    params.update_from_generation_config({}, EOS_TOKEN_ID)
    request = _TextScheduled(f"m{h._next}", tokens, params, None, mm_features=features)
    h._next += 1
    request.session_binding = h.resolver.resolve(request)
    h.sched.add_request(request)
    return request


@pytest.mark.parametrize("hybrid", [False, True])
def test_multimodal_prompts_match_only_as_far_as_their_media(hybrid: bool):
    """Prompts with the same placeholder tokens but different images share
    nothing past the first image they differ in; the same image is reused."""
    import vllm.v1.session.resolver as resolver

    prefix = list(range(100, 132))
    h = Harness(hybrid=hybrid)
    first = _add_with_images(h, prefix, ["cat"], list(range(200, 230)))
    h.run(first)
    for images, expected in ((["dog"], 32), (["cat"], 32 + 40 + 30)):
        tokens = list(prefix) + [IMAGE_TOKEN] * 40 + list(range(200, 230))
        request = Request(
            request_id=f"q{images[0]}{hybrid}",
            prompt_token_ids=tokens + [7, 8],
            sampling_params=first.sampling_params,
            pooling_params=None,
            mm_features=[_image(images[0], 32, 40)],
        )
        binding = h.resolver.resolve(request)
        best = max((c.length for c in binding.candidates), default=0)
        reach = expected if hybrid else expected - expected % BLOCK
        if images == ["dog"] and hybrid:
            # A hybrid state resumes only at its commit points.
            reach = 0
        assert best <= expected and resolver.cut_to_item_start(request, best) == best
        assert best >= reach


def test_hybrid_learns_the_prompt_tail_later_turns_drop():
    """Chat templates can end a prompt with tokens history does not repeat
    (an empty reasoning block). Once turns show it, hybrid prompt-end states
    are saved before that tail, so the next turn resumes there."""
    gen_prompt = [5, 6, 7, 8]
    h = Harness(hybrid=True)
    base = list(range(100, 400))
    first = h.add(base + gen_prompt, max_tokens=3)
    h.run(first)
    turn = base + list(range(500, 540))
    second = h.add(turn + gen_prompt, max_tokens=3)
    h.run(second)
    assert h.store._prompt_tails.most_common(1)[0][0] == tuple(gen_prompt)
    third = h.add(turn + list(range(600, 640)) + gen_prompt)
    h.step()
    assert h.cached[third.request_id] == len(turn)
    h.run(third)


def test_hybrid_cohort_resumes_a_checkpoint_before_its_copy_runs():
    """Requests that arrive together share a system prompt. The first step's
    requests save a checkpoint where they diverge; the next step's requests
    resume from it at once, from the saving request's own state blocks,
    before the checkpoint's copy has run."""
    h = Harness(hybrid=True, max_num_batched_tokens=4096, num_blocks=2000)
    system = list(range(1000, 2200))
    requests = [
        h.add(system + [5000 + 50 * i + j for j in range(40)], max_tokens=2)
        for i in range(6)
    ]
    h.run(*requests)
    assert [h.cached[r.request_id] for r in requests] == [0, 0] + [1200] * 4


def test_hybrid_parallel_copies_of_a_prompt_resume_one_token_short():
    """Copies of one prompt sent together (parallel samples) always recompute
    their last token. The first saves block-aligned states, so the second
    resumes at the last block boundary and saves a state one token short of
    the end only if that is worth a state; here the rest resume at the same
    boundary."""
    h = Harness(hybrid=True, max_num_batched_tokens=4096, num_blocks=2000)
    prompt = list(range(100, 1300))
    copies = [h.add(prompt, max_tokens=2) for _ in range(6)]
    h.run(*copies)
    cached = [h.cached[r.request_id] for r in copies]
    aligned = (len(prompt) - 1) // BLOCK * BLOCK
    assert cached == [0] + [aligned] * 5


def test_hybrid_spec_session_keeping_replies_drops_its_prompt_end_states():
    """Under speculative decoding a hybrid request saves a prompt-end state in
    case its final state cannot be rebuilt; once the session's turns are known
    to keep the reply and the final state was saved, that copy is dropped so
    states do not take twice the memory."""
    h = Harness(hybrid=True, num_speculative_blocks=2)
    first = h.add(list(range(40)), max_tokens=5)
    h.run(first)
    h.step()
    second = h.add(history(first) + list(range(300, 310)), max_tokens=5)
    h.run(second)
    assert h.cached[second.request_id] == first.num_computed_tokens
    ends = {node.end for node in h.store.nodes.values()}
    assert second.num_computed_tokens in ends
    assert len(second.prompt_token_ids) not in ends


def test_hybrid_spec_session_supersedes_its_previous_states(monkeypatch):
    """A speculative hybrid request saves a prompt-end copy while it runs; at
    finish the state it attached to (the previous turn's) still goes, so a
    session keeps its latest states only instead of one per turn."""
    # The old default: a state its own continuation covers is dropped.
    monkeypatch.setenv("VLLM_SESSION_KEEP_SUPERSEDED", "0")
    h = Harness(hybrid=True, num_speculative_blocks=2)
    request = h.add(list(range(40)), max_tokens=5)
    h.run(request)
    finals = [request.num_computed_tokens]
    for turn in range(3):
        h.step()
        request = h.add(
            history(request) + list(range(300 + 20 * turn, 310 + 20 * turn))
        )
        h.run(request)
        assert h.cached[request.request_id] == finals[-1]
        finals.append(request.num_computed_tokens)
    ends = {node.end for node in h.store.nodes.values()}
    assert not ends & set(finals[:-1])


def test_hybrid_spec_with_ring_resumes_where_it_stopped():
    """A model with a ring buffer (GLM-5.3-Flash's indexer tail) also keeps
    its final state under speculative decoding: the ring is copied whole."""
    h = Harness(hybrid=True, ring=True, num_speculative_blocks=2)
    first = h.add(list(range(40)), max_tokens=5)
    h.run(first)
    h.step()
    second = h.add(history(first) + list(range(300, 310)))
    h.step()
    assert h.cached[second.request_id] == first.num_computed_tokens
    h.run(second)


def test_hybrid_second_request_resumes_a_shared_prefix_at_a_block_boundary():
    """Like prefix caching, the first prefill of a new prefix saves hybrid
    states at block-aligned positions, so the second request that shares only
    a system prompt resumes at its last block boundary, not from scratch."""
    h = Harness(hybrid=True)
    system = list(range(1000, 1000 + 100))
    # The last block boundary inside the first prompt falls in the system
    # prompt, as with a short first user message.
    first = h.add(system + list(range(3000, 3010)), max_tokens=2)
    h.run(first)
    second = h.add(system + list(range(4000, 4060)), max_tokens=2)
    h.step()
    assert h.cached[second.request_id] == len(system) // BLOCK * BLOCK
    h.run(second)
    # The second saved a state where the two diverge: later requests resume
    # the whole system prompt.
    third = h.add(system + list(range(5000, 5060)), max_tokens=2)
    h.step()
    assert h.cached[third.request_id] == len(system)
    h.run(third)


def test_hybrid_hinted_system_prompt_end_resumes_from_the_second_request():
    """A chat frontend marks where the system message ends; the first request
    keeps a state there, so the second request resumes the whole system
    prompt instead of a block-aligned part of it."""
    from vllm.v1.core.session_kv_cache_manager import SESSION_CHECKPOINT_HINT
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope

    def add(tokens):
        params = SamplingParams(max_tokens=2, ignore_eos=True)
        params.update_from_generation_config({}, EOS_TOKEN_ID)
        hints = KvHintsEnvelope(
            "1",
            f"m{h._next}",
            [KvHintAction("sys", SESSION_CHECKPOINT_HINT, "1", {"positions": [100]})],
        )
        request = Request(f"h{h._next}", tokens, params, None, kv_hints=hints)
        h._next += 1
        request.session_binding = h.resolver.resolve(request)
        h.sched.add_request(request)
        return request

    h = Harness(hybrid=True)
    system = list(range(1000, 1100))
    first = add(system + list(range(3000, 3060)))
    h.run(first)
    second = add(system + list(range(4000, 4060)))
    h.step()
    assert h.cached[second.request_id] == len(system)
    h.run(second)


def test_state_reserve_does_not_throttle_single_turn_traffic():
    """The admission reserve for idle states applies only once sessions are
    seen resuming: single-turn traffic, whose states are never reused, keeps
    its full concurrency."""
    h = Harness(num_blocks=64)
    requests = [
        h.add([10000 * (i + 1) + t for t in range(100)], max_tokens=4)
        for i in range(24)
    ]
    steps = 0
    while not all(r.is_finished() for r in requests):
        h.step()
        steps += 1
        assert steps < 200
    assert not h.store._thrashing()
    assert "admission_waits_for_reserve" not in h.store._debug_counts


def test_hybrid_aligned_checkpoints_stop_when_nobody_resumes_them():
    """Block-aligned checkpoints cost a prefill stop; when prompts share
    nothing, the store stops making them (no extra step per request)."""
    h = Harness(hybrid=True)
    requests = [
        h.add([20000 + 1000 * i + t for t in range(100)], max_tokens=1)
        for i in range(40)
    ]
    h.run(*requests, max_steps=400)
    store = h.store
    # 32 to learn, then one new prefix in 20.
    assert 32 <= store._aligned_made <= 33 and store._aligned_used == 0


def _two_turn_sessions(
    h: Harness, num_sessions: int, length: int, ids: bool = True
) -> None:
    """Every session's first turn, then every second turn, so later sessions'
    first turns compete with earlier sessions' states."""
    first = [
        h.add(
            [30000 + 1000 * i + t for t in range(length)],
            max_tokens=2,
            session_id=f"s{i}" if ids else None,
        )
        for i in range(num_sessions)
    ]
    h.run(*first, max_steps=2000)
    second = [
        h.add(
            list(r.all_token_ids) + [7, 8, 9],
            max_tokens=2,
            session_id=f"s{i}" if ids else None,
        )
        for i, r in enumerate(first)
    ]
    h.run(*second, max_steps=2000)


@pytest.mark.parametrize("ids", [True, False])
def test_state_reserve_engages_only_when_sessions_return_to_evicted_states(
    monkeypatch, ids
):
    """The reserve delays admissions, so it applies only while sessions come
    back to states eviction removed; with room for every session it stays
    off. (Hybrid states are evicted whole; attention-only ones are trimmed.)"""
    roomy = Harness(num_blocks=8000, hybrid=True)
    _two_turn_sessions(roomy, 48, 512, ids)
    assert roomy.store._resume_outcomes[True] == 0
    assert not roomy.store._thrashing()

    tight = Harness(num_blocks=320, hybrid=True)
    _two_turn_sessions(tight, 48, 512, ids)
    assert (
        tight.store._resume_outcomes[True] > 0.05 * tight.store._resume_outcomes.total()
    )
    assert tight.store._thrashing()


def test_ghost_paths_do_not_count_as_shared_prefix():
    """A ghost keeps an evicted session's path only to recognize it: a
    request returning to it shares nothing with existing states, so the store
    sees no shared prefix to stop at or save."""
    tight = Harness(num_blocks=320, hybrid=True)
    _two_turn_sessions(tight, 48, 512, ids=False)
    resolver = tight.resolver
    assert resolver.ghosts
    ghost = next(iter(resolver.ghosts))
    path = resolver._node_path(resolver.nodes[ghost])
    tokens = list(array("i", path)) + [5, 6, 7]
    request = tight.add(tokens, max_tokens=1)
    binding = request.session_binding
    assert binding.lost_state
    assert binding.match_length == 0 and not binding.candidates


def test_inactive_horizon_is_learned_from_session_return_gaps():
    """Sessions that came back after about one second of idling make states
    idle for over twice that inactive."""
    h = Harness(num_blocks=8000, hybrid=True)
    now = [0.0]
    h.store._clock = lambda: now[0]
    first = [
        h.add(
            [30000 + 1000 * i + t for t in range(64)], max_tokens=2, session_id=f"s{i}"
        )
        for i in range(48)
    ]
    h.run(*first, max_steps=500)
    now[0] += 1.0
    second = [
        h.add(list(r.all_token_ids) + [7], max_tokens=2, session_id=f"s{i}")
        for i, r in enumerate(first)
    ]
    h.run(*second, max_steps=500)
    assert h.store._horizon == pytest.approx(2.0, abs=0.1)


def test_new_session_waits_instead_of_evicting_live_sessions(monkeypatch):
    """Under memory pressure a request that starts a new session evicts only
    inactive sessions' states and otherwise waits; a later turn of a live
    session still runs."""
    h = Harness(num_blocks=200, hybrid=True)
    store = h.store
    # The client releases the sessions it ends, so the others are live.
    store._releases_seen = True
    now = [0.0]
    store._clock = lambda: now[0]
    live = [
        h.add(
            [30000 + 1000 * i + t for t in range(160)], max_tokens=2, session_id=f"s{i}"
        )
        for i in range(12)
    ]
    h.run(*live, max_steps=500)
    store._horizon = 10.0
    long = h.add([90000 + t for t in range(16)], max_tokens=200)
    h.step()
    newcomer = h.add([70000 + t for t in range(400)], max_tokens=2, session_id="new")
    for _ in range(5):
        h.step()
    assert newcomer.num_computed_tokens == 0
    assert store._debug_counts.get("admission_waits_for_live_sessions")
    returning = h.add(list(live[0].all_token_ids) + [7], max_tokens=2, session_id="s0")
    h.run(returning, max_steps=50)
    now[0] += 20.0
    h.run(newcomer, max_steps=100)
    assert long.num_computed_tokens > 0


def test_multimodal_position_keys_collide_independently():
    """Two items whose content hashes are adjacent, or that share a few
    position keys by chance, still differ at almost every position."""
    from vllm.v1.session.resolver import _position_key

    keys = [[_position_key(item, offset) for offset in range(256)] for item in (7, 8)]
    assert sum(a == b for a, b in zip(*keys)) <= 1
    assert all(-(2**31) <= k < 0 for k in keys[0])


def test_release_keeps_hybrid_checkpoints_other_sessions_resume():
    """Releasing a hybrid session frees its own turns' states but not the
    divergence checkpoint it saved, which later sessions sharing the prefix
    resume from."""
    h = Harness(hybrid=True)
    shared = [50000 + t for t in range(256)]
    a = h.add(shared + [1, 2, 3] * 20, max_tokens=2, session_id="a")
    h.run(a)
    b = h.add(shared + [4, 5, 6] * 20, max_tokens=2, session_id="b")
    h.run(b)
    h.store.release(h.resolver.release(["b"]))
    c = h.add(shared + [7, 8, 9] * 20, max_tokens=2, session_id="c")
    h.run(c)
    assert h.store.num_attached_tokens >= 256
    check_invariants(h)


def test_usage_counts_idle_states_as_free():
    """KV cache usage reports what running requests hold, as with prefix
    caching: a pool full of idle states reads as free."""
    h = Harness(num_blocks=200)
    r = h.add([10 + t for t in range(320)], max_tokens=1)
    h.run(r)
    assert h.store.block_pool.get_usage() > 0.05
    h.store._refresh_stats()
    assert h.store.usage == 0.0


def test_session_pressure_reports_live_states_and_idle_share():
    """Idle states used within the inactivity horizon count as live; older
    ones do not. Idle states' share of the pool counts them all."""
    h = Harness(num_blocks=400, hybrid=True)
    now = [0.0]
    h.store._clock = lambda: now[0]
    first = h.add([30000 + t for t in range(160)], max_tokens=2, session_id="a")
    h.run(first)
    now[0] = 100.0
    second = h.add([40000 + t for t in range(160)], max_tokens=2, session_id="b")
    h.run(second)
    h.store._horizon = 10.0
    h.store._refresh_stats()
    pressure = dict(h.store._pressure)
    assert 0 < pressure["live_states"] < len(h.store.nodes)
    assert pressure["idle_states"] > 0
    h.store._horizon = 1000.0
    h.store._refresh_stats()
    assert h.store._pressure["live_states"] == len(h.store.nodes)


def test_kv_cache_events_report_prefix_caching_block_hashes():
    """With KV cache events on, the store reports each full block once when a
    state first holds it, under prefix caching's block hashes, and removes it
    when no state holds it any more."""
    from vllm.distributed.kv_events import BlockRemoved, BlockStored
    from vllm.utils.hashing import sha256_cbor
    from vllm.v1.core.kv_cache_utils import (
        get_request_block_hasher,
        init_none_hash,
        maybe_convert_block_hash,
    )

    init_none_hash(sha256_cbor)
    hasher = get_request_block_hasher(BLOCK, sha256_cbor)
    h = Harness(num_blocks=64)
    pool = h.store.block_pool
    pool.enable_kv_cache_events = True
    # The scheduler takes the events every step.
    events: list = []
    take = pool.take_events
    pool.take_events = lambda: events.extend(take()) or []

    def taken():
        events.extend(take())
        out = list(events)
        events.clear()
        return out

    def add(tokens, session_id):
        request = h.add(tokens, max_tokens=2, session_id=session_id)
        request._block_hasher = hasher
        request.block_hashes = hasher(request)
        return request

    shared = [100 + t for t in range(4 * BLOCK)]
    a = add(shared + [1] * BLOCK, "a")
    h.run(a)
    b = add(shared + [2] * BLOCK, "b")
    h.run(b)
    stored = [x for e in taken() if isinstance(e, BlockStored) for x in e.block_hashes]
    expected = [maybe_convert_block_hash(x) for x in a.block_hashes[:5]]
    # The shared blocks are reported once; b adds only its own last block.
    assert stored[:5] == expected
    assert len(stored) == len(set(stored)) == 6
    # Evict everything: each reported block is removed exactly once.
    for _ in range(3):
        filler = add([5000 + 100 * _ + t for t in range(56 * BLOCK)], f"f{_}")
        h.run(filler)
    removed = [
        x for e in taken() if isinstance(e, BlockRemoved) for x in e.block_hashes
    ]
    assert set(stored) <= set(removed)
    assert len(removed) == len(set(removed))


def test_new_sessions_wait_only_while_sessions_lose_states(
    monkeypatch,
):
    """In "both" mode a new session waits for live sessions only once
    sessions are seen coming back to evicted states."""
    h = Harness(num_blocks=200, hybrid=True)
    store = h.store
    live = [
        h.add(
            [30000 + 1000 * i + t for t in range(160)], max_tokens=2, session_id=f"s{i}"
        )
        for i in range(12)
    ]
    h.run(*live, max_steps=500)
    store._horizon = 1e9
    h.add([90000 + t for t in range(16)], max_tokens=200)
    h.step()
    newcomer = h.add([70000 + t for t in range(400)], max_tokens=2, session_id="new")
    assert not store.wait_for_live_sessions(newcomer)
    store._resume_outcomes.update({True: 20, False: 20})
    assert store.wait_for_live_sessions(newcomer)


def test_new_sessions_wait_from_the_start_once_clients_release(
    monkeypatch,
):
    """A client that releases ended sessions makes every other idle state
    live: in "both" mode new sessions then wait for them without waiting for
    evidence of lost states."""
    h = Harness(num_blocks=200, hybrid=True)
    store = h.store
    live = [
        h.add(
            [30000 + 1000 * i + t for t in range(160)], max_tokens=2, session_id=f"s{i}"
        )
        for i in range(12)
    ]
    h.run(*live, max_steps=500)
    store._horizon = 1e9
    h.add([90000 + t for t in range(16)], max_tokens=200)
    h.step()
    newcomer = h.add([70000 + t for t in range(400)], max_tokens=2, session_id="new")
    assert not store.wait_for_live_sessions(newcomer)
    store.release(h.resolver.release(["s0"]))
    assert store.wait_for_live_sessions(newcomer)


@pytest.mark.parametrize("hybrid", [False, True])
def test_evicted_state_comes_back_from_host_memory(hybrid: bool):
    h = Harness(num_blocks=12, hybrid=hybrid, host_blocks=40)
    first = h.add(list(range(60)))
    h.run(first)
    h.step()  # the idle state is copied to host memory
    assert h.host.copies
    # Another session takes the GPU blocks.
    other = h.add([100 + i for i in range(150)])
    h.run(other)
    assert h.host.offloaded
    later = h.add(history(first) + [5, 6])
    h.run(later)
    # Resumed where it would have without eviction, after the copy back,
    # reading the copied KV and state.
    # (A hybrid state ends before the last sampled token, never computed.)
    end = len(history(first))
    assert h.cached[later.request_id] == (end - 1 if hybrid else end - end % BLOCK)
    assert h.host.stats["reloads"] == 1


def test_hybrid_no_final_keeps_one_token_reply_state_at_prompt_end(monkeypatch):
    """With replies never kept, a request that stops one token after its
    prompt never reaches its prompt-end save; its final state is that state
    and must stay resumable."""
    monkeypatch.setenv("VLLM_SESSION_NO_FINAL", "1")
    h = Harness(hybrid=True)
    first = h.add(list(range(40)), max_tokens=1)
    h.run(first)
    prompt = list(first.prompt_token_ids)
    second = h.add(prompt + list(range(300, 310)))
    h.step()
    assert h.cached[second.request_id] == len(prompt)
    h.run(second)


def test_continued_state_stays_cached_by_default():
    """A state the next turn continued past is not dropped: it ages out by LRU
    like any other, and a turn that rewrites the latest reply resumes it."""
    h = Harness(hybrid=True)
    first = h.add(list(range(100, 740)), max_tokens=2)
    h.run(first)
    second = h.add(history(first) + list(range(200, 300)), max_tokens=2)
    h.run(second)
    # A retry of the second turn's question with a different ending.
    retry = h.add(history(first) + list(range(200, 260)) + [7] * 20, max_tokens=2)
    h.step()
    assert h.cached[retry.request_id] >= 640
    h.run(retry)


@pytest.mark.parametrize("no_final", ["0", "1"])
def test_identical_states_are_saved_once(monkeypatch, no_final):
    """The same prompt, again or at the same time: one state per position."""
    monkeypatch.setenv("VLLM_SESSION_NO_FINAL", no_final)
    for concurrent in (False, True):
        h = Harness(hybrid=True)
        prompt = list(range(1000, 1700))
        if concurrent:
            a, b = h.add(prompt, max_tokens=2), h.add(prompt, max_tokens=2)
            h.step()
            h.run(a, b)
        else:
            for _ in range(2):
                r = h.add(prompt, max_tokens=2)
                h.step()
                h.run(r)
        seen = {}
        for node in h.store.nodes.values():
            assert node.commit_points, "an unsealed node was left behind"
            key = (node.end, h.resolver._node_path(h.resolver.nodes[node.node_id]))
            assert key not in seen, (concurrent, node.end)
            seen[key] = node.node_id
        if concurrent:
            assert h.store._debug_counts.get("dedup_states", 0) >= 1
        # And the next identical prompt still reuses all it can.
        r = h.add(prompt, max_tokens=2)
        h.step()
        assert h.cached[r.request_id] >= 688
        h.run(r)


def test_superseded_state_is_kept_demoted_and_reusable():
    """A state the next turn superseded stays (first in line for eviction):
    a turn that rewrites the later context still resumes from it."""
    h = Harness(hybrid=True)
    first = h.add(list(range(1000, 1700)), max_tokens=2)
    h.step()
    h.run(first)
    second = h.add(history(first) + [5] * 300, max_tokens=2)
    h.step()
    assert h.cached[second.request_id] > 0
    h.run(second)
    assert h.store._debug_counts.get("superseded_demoted", 0) >= 1
    # Demoted: at the head of the LRU order.
    assert next(iter(h.store.nodes)) in h.store._demoted
    # Rewrite: back to the first turn's history, another continuation.
    third = h.add(history(first) + [9] * 300, max_tokens=2)
    h.step()
    assert h.cached[third.request_id] >= len(history(first)) - 64
    h.run(third)
    assert h.store._debug_counts.get("superseded_reused", 0) == 1
    check_invariants(h)
