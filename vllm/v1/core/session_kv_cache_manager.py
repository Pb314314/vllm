# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Physical side of session KV reuse: a set of independent committed states.

A node is one state: it holds every block a request needs to resume at path
positions up to `end`, starting from position 0. Nodes share blocks only by
reference count, never by structure, so any node can be evicted without
affecting another, and a node's blocks are directly the block table of a
request resuming it. The store never compares tokens or hashes blocks: the
resolver tells it which node a request matches, and the store only checks that
the node still holds that position.

Invariants:
  1. Only the store publishes nodes, from the blocks of the request that
     computed them.
  2. A published node never changes except by truncating its tail. Only the
     publishing request may still write its tail block, and only past `end`.
     A request resuming inside a block gets a private copy of it.
  3. A block returns to the pool only when its `ref_cnt` reaches 0; each node
     holds one reference on each of its blocks.
"""

import functools
import math
import os
import secrets
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed.kv_events import BlockRemoved
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    ExternalBlockHash,
    KVCacheBlock,
    KVCacheBlockCopy,
    maybe_convert_block_hash,
    resolve_block_hashes,
)
from vllm.v1.core.session_host_tier import SessionHostTier
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.session.protocol import (
    resume_length,
    NodeExtended,
    NodeId,
    IMPORTED,
    NodePublished,
    NodeTruncated,
    RequestFinished,
    SessionBinding,
    StoreEvent,
    StoreReset,
)
from vllm.v1.session.resolver import pack_request_tokens

_COMMITTED = (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)
# Aborted requests (including stop strings, which the frontend aborts) still
# computed valid KV; they publish it without advancing their session.
_PUBLISHED = (*_COMMITTED, RequestStatus.FINISHED_ABORTED)
# Provisional: the longest shared span a hybrid divergence must have before
# it is saved, for models whose attention block is larger than this.
_MAX_CHECKPOINT_GAP = 256


logger = init_logger(__name__)

# KV hint action carrying prompt positions to keep a state at (the end of a
# chat's system message), set by the chat frontend.
SESSION_CHECKPOINT_HINT = "session_checkpoint"


def hinted_prompt_end(request: Request) -> int | None:
    """Where the renderer marked the prompt's last message end."""
    hints = request.kv_hints
    if hints is None:
        return None
    for action in hints.actions:
        if action.action_type == SESSION_CHECKPOINT_HINT:
            end = action.payload.get("prompt_end")
            if end is not None:
                return int(end)
    return None


def hinted_positions(request: Request) -> tuple[int, ...]:
    hints = request.kv_hints
    if hints is None:
        return ()
    return tuple(
        sorted(
            {
                int(p)
                for action in hints.actions
                if action.action_type == SESSION_CHECKPOINT_HINT
                for p in action.payload.get("positions", ())
            }
        )
    )


# Admission under memory pressure, chosen on GB200 (GLM-5.3, DeepSeek-V4.1,
# MiMo-V2.6; same-node mirrored runs). Both apply only while sessions keep
# coming back to states eviction removed, or once the client releases the
# sessions it ends; traffic that does not thrash is admitted as with prefix
# caching.
# - A request that starts a new session waits (later turns of live sessions
#   go ahead) unless free blocks and blocks only inactive sessions' states
#   hold cover its prompt and leave this share of the pool to live sessions
#   and running requests: +17-20% on GLM-5.3 RL, +19-25% on GLM-5.3 agents at
#   N=256, at the cost of new sessions' first turns queueing.
_LIVE_BUDGET = 0.9
# - While other requests run, a request that starts may not evict idle states
#   below this share of the pool; it waits for the running requests (+21% over
#   prefix caching on GLM-5.3 + MTP5, where running requests' speculative state
#   alone overflows the pool).
_STATE_RESERVE = 0.7

# Seconds between recomputing usage and session pressure, which scan every
# held block.
_STATS_INTERVAL_S = 5.0

# Longest prompt tail (generation prompt) a prompt-end state skips.
_MAX_PROMPT_TAIL = 64


def validate_session_cache_config(vllm_config: VllmConfig) -> None:
    unsupported = {
        "encoder-decoder models": vllm_config.model_config.is_encoder_decoder,
    }
    found = [name for name, present in unsupported.items() if present]
    if found:
        raise ValueError(f"Session KV cache does not support {', '.join(found)} yet")


def validate_session_request(request: Request) -> None:
    if request.resumable:
        raise ValueError("Session KV cache does not support streaming input yet")


class _Node:
    __slots__ = ("node_id", "end", "blocks", "commit_points")

    def __init__(
        self,
        node_id: NodeId,
        end: int,
        blocks: tuple[list[KVCacheBlock], ...],
        commit_points: tuple[int, ...] | None,
    ) -> None:
        self.node_id = node_id
        self.end = end
        # Per KV cache group: the block table for positions `[0, end)`, the
        # saved state (Mamba, ring buffers), or nothing (per-request scratch).
        self.blocks = blocks
        self.commit_points = commit_points

    def resume_length(self, length: int, alignment: int) -> int:
        """Longest position <= `length` a request can resume this node at."""
        return _resume_length(self.end, self.commit_points, length, alignment)


def _namespace(request: Request) -> tuple:
    """Same as SessionResolver.namespace: who may reuse a state."""
    lora = request.lora_request.lora_name if request.lora_request else None
    return (request.cache_salt, lora)


_resume_length = resume_length


class SessionKVCacheManager(KVCacheManager):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("enable_caching"):
            raise ValueError("Session KV cache replaces prefix caching")
        super().__init__(*args, **kwargs)
        self._positional_groups: dict[int, bool] = {}
        managers = self.coordinator.single_type_managers
        # Groups that opt out of prefix caching (windows rebuilt by bounded
        # replay, and ring buffers outside hybrid models) are per-request
        # scratch that nodes never hold, as with prefix caching.
        supported = (
            FullAttentionManager,
            SlidingWindowManager,
            MambaManager,
            CircularBufferManager,
        )
        if any(type(m) not in supported for m in managers):
            raise ValueError(
                "Session KV cache supports full, sliding-window, ring-buffer and "
                "Mamba layers only; got "
                f"{sorted({type(m).__name__ for m in managers})}"
            )
        # Mamba state and a sliding window are both state that moves on as a
        # request computes: a node keeps it only at commit points (a copy of
        # the Mamba state; references to the window's blocks), so these models
        # resume at commit points, and full-attention-only models anywhere.
        self.commit_points_only = any(
            isinstance(m, MambaManager) or self._windowed(m) for m in managers
        )
        # In such models a ring buffer (the open group of a compressed cache,
        # e.g. GLM-5.3-Flash's indexer tail) is state too: saved at commit
        # points like Mamba state. Attention-only models resume at block
        # boundaries, where the ring is empty, so it stays per-request scratch.
        # (With VLLM_SESSION_APC_POINTS=1 states sit on block boundaries like
        # attention-only resumes, so the ring stays per-request scratch.)
        self._ring_groups = [
            g
            for g, m in enumerate(managers)
            if self.commit_points_only
            and isinstance(m, CircularBufferManager)
            and os.environ.get("VLLM_SESSION_APC_POINTS", "0") != "1"
        ]
        # With speculative decoding, the state after the last verified token
        # lives in whichever speculative block the acceptance count selects,
        # so a hybrid request saves its state where its prefill ends instead
        # of where it stops.
        self.speculative_state = any(
            isinstance(m, MambaManager) and m.num_speculative_blocks for m in managers
        )
        # EAGLE-style draft KV at a position also depends on the next
        # `draft_lookahead` tokens. Resuming without them costs draft
        # acceptance, never output correctness (the target model verifies);
        # attention-only models give up the few tokens, as prefix caching does,
        # while hybrid models resume exactly at their saved states.
        self.draft_lookahead = (
            0 if self.commit_points_only else kwargs.get("num_hash_lookahead_tokens", 0)
        )
        self.block_sizes = [m.block_size for m in managers]
        self._window_groups = [g for g, m in enumerate(managers) if self._windowed(m)]
        positional = [
            m.block_size
            for m in managers
            if self._positional(m) and not self._stateful(m)
        ] or [m.block_size for m in managers if self._positional(m)]
        # A divergence checkpoint costs one recurrent state block. Require the
        # shared span to cover an attention block (the same memory), capped at
        # _MAX_CHECKPOINT_GAP so hybrid models with very large blocks still
        # share common system prompts; shorter spans (such as a chat
        # template's header) are recomputed.
        self.min_checkpoint_gap = min(*positional, _MAX_CHECKPOINT_GAP)
        # A hybrid prefill of a prefix no state holds also saves states at
        # multiples of the attention block, as prefix caching does, so a
        # request sharing only part of it (a system prompt) resumes at the
        # same block-aligned position prefix caching would.
        self.checkpoint_block = (
            max(positional)
            if self.commit_points_only
            and os.environ.get("VLLM_SESSION_ALIGNED_CHECKPOINTS", "1") == "1"
            else 0
        )
        # Attention-only models resume at block boundaries and recompute the
        # rest of the block, which is cheaper than copying it. Hybrid models
        # must resume exactly at a commit point, copying the boundary blocks.
        self.resume_alignment = math.lcm(*positional)
        # Compressed caches (`tokens_per_state > 1`, e.g. DeepSeek V4.1 and
        # GLM-5.3 indexers) finish a state only at a multiple of the ratio;
        # the open group lives in per-request scratch. A hybrid state saved
        # elsewhere could not be resumed, so commit points are multiples of
        # every ratio. Attention-only resumes are block aligned, which blocks
        # (whole numbers of states) already satisfy.
        all_ratios = [
            spec.tokens_per_state
            for group, m in zip(self.kv_cache_config.kv_cache_groups, managers)
            if self._positional(m) and not self._stateful(m)
            for spec in group.kv_cache_specs.values()
        ]
        ratios = [r for r in all_ratios if isinstance(r, int)]
        if len(ratios) != len(all_ratios):
            raise ValueError("Session KV cache needs whole-token compression ratios")
        # A saved ring holds the open group, so states then need no alignment.
        self.commit_alignment = 1 if self._ring_groups else math.lcm(1, *ratios)
        assert all(
            m.block_size % self.commit_alignment == 0
            for m in managers
            if self._positional(m) and not self._stateful(m)
        )
        # A hybrid request's own final state is unusable when it sits in a
        # speculative block or off the commit alignment, so it also saves a
        # state where its prefill ends (rounded down to the alignment).
        # A speculative request's final state is rebuilt from its speculative
        # blocks (`_final_accepted`); dim-first conv states are not.
        self.final_speculative_state = (
            self.speculative_state
            and not is_conv_state_dim_first()
            and os.environ.get("VLLM_SESSION_SPEC_FINAL_STATE", "1") == "1"
        )
        if self.speculative_state and not self.final_speculative_state:
            logger.warning(
                "Session KV cache: a hybrid request's final state cannot be "
                "saved under speculative decoding with this configuration "
                "(dim-first conv state layout or VLLM_SESSION_SPEC_FINAL_STATE"
                "=0); each turn recomputes the previous reply."
            )
        self.save_at_prefill_end = self.commit_points_only and (
            self.speculative_state or self.commit_alignment > 1
        )
        # Hybrid models otherwise save the prompt end too, until a session
        # shows which state its next turns resume from (experiment knob).
        self.save_prompt_end = (
            self.commit_points_only
            and os.environ.get("VLLM_SESSION_SAVE_PROMPT_END", "1") == "1"
        )
        # Experiment knob: keep both of every turn's states (prompt end and
        # final) until the session's next turn picks one, instead of
        # predicting which one it will need.
        self._keep_both = os.environ.get("VLLM_SESSION_KEEP_BOTH", "0") == "1"
        # Experiment knob: never keep a turn's final state (reply end); keep
        # its prompt-end state instead, as prefix caching would.
        self._no_final = self.commit_points_only and (
            os.environ.get("VLLM_SESSION_NO_FINAL", "0") == "1"
        )
        # Experiment knob: evict a hybrid checkpoint whose attention blocks
        # other states still hold (a fork point on a live session's prefix,
        # freeing only its recurrent state) only once nothing else is left.
        # Experiment knob: keep the state a session continued from, as the
        # first to evict, for later turns that diverge before the new one.
        # ("lru": kept in plain recency order, like any other state.)
        # A state a later turn continued past stays cached, aging out by LRU
        # like any other (forks and rewrites still resume from it).
        # Default: a state a newer one superseded stays, first in line for
        # eviction (kept at the tail it would crowd out other sessions' resume
        # states). "lru" keeps it in LRU order; "0" drops it at once.
        self._keep_superseded = os.environ.get("VLLM_SESSION_KEEP_SUPERSEDED", "1")
        # Superseded states demoted to the LRU head and not used since.
        self._demoted: set[NodeId] = set()
        self._superseded_lru = self._keep_superseded == "lru"
        self._keep_superseded = self._keep_superseded in ("1", "lru")
        # Experiment knob: save a state every this many prompt tokens in every
        # hybrid prefill (rounded to the checkpoint block), like prefix
        # caching's states at block boundaries; 0 keeps the adaptive default.
        every = int(os.environ.get("VLLM_SESSION_CHECKPOINT_EVERY", "0"))
        self._checkpoint_every = (
            max(self.checkpoint_block, every - every % max(1, self.checkpoint_block))
            if every and self.checkpoint_block
            else 0
        )
        # Experiment knob: VLLM_SESSION_EVICTION=gdsf ranks a hybrid model's
        # idle states by the recompute their loss costs per block they free
        # (Greedy-Dual-Size-Frequency) instead of by recency alone.
        self._gdsf = (
            self.commit_points_only
            and os.environ.get("VLLM_SESSION_EVICTION", "lru") == "gdsf"
        )
        self._gd_clock = 0.0
        self._gd_base: dict[NodeId, float] = {}
        self._gd_uses: Counter[NodeId] = Counter()
        # Experiment knob: states saved where the renderer marks a system
        # prompt's end are refreshed whenever their client session is used,
        # so a session that later rewrites its history after the system prompt
        # still finds them; every other state ages by its own last use.
        self._anchor_hints = os.environ.get("VLLM_SESSION_ANCHOR_HINTS", "0") == "1"
        self._anchors: dict[Any, set[NodeId]] = {}
        # Experiment knob: VLLM_SESSION_PROMPT_END=structural saves a chat
        # turn's prompt-end state where its last message ends (renderer hint)
        # instead of before the trailing tokens later turns were seen dropping.
        self._structural_prompt_end = (
            os.environ.get("VLLM_SESSION_PROMPT_END", "learned") == "structural"
        )
        # Experiment knob: VLLM_SESSION_EVICT_LEAVES=1 evicts a hybrid model's
        # idle states least recently used first among the deepest states of
        # their paths only, so a path loses its tail first, as prefix caching
        # frees a request's blocks tail first.
        self._evict_leaves = self.commit_points_only and (
            os.environ.get("VLLM_SESSION_EVICT_LEAVES", "0") == "1"
        )
        # Experiment knob: VLLM_SESSION_APC_POINTS=1 saves hybrid states only
        # where prefix caching keeps them by default: the last block boundary
        # before a prompt's end, the block boundary at or below where a prompt
        # diverges from stored ones, and a request's final state (prefix
        # caching keeps the last block boundary its decode crossed); no
        # adaptive block-aligned checkpoints.
        self._apc_points = self.commit_points_only and (
            os.environ.get("VLLM_SESSION_APC_POINTS", "0") == "1"
        )
        self._apc_block = self.checkpoint_block or self.commit_alignment
        # Experiment knob: VLLM_SESSION_EXACT_GATE=x saves prompt-end states at
        # the block boundary below (as prefix caching does) instead of exactly
        # while above a share x of the last 128 session turns came back to an
        # evicted state, and exactly again once that share is below x / 4.
        self._exact_gate = float(os.environ.get("VLLM_SESSION_EXACT_GATE", "0"))
        self._recent_lost: deque[bool] = deque(maxlen=128)
        self._exact_off = False
        self._keep_prefix_states = (
            os.environ.get("VLLM_SESSION_KEEP_PREFIX_STATES", "0") == "1"
        )

        self.epoch = 0
        self.seq = 0
        self._publish_seq = 0
        self._origin = secrets.randbits(63)
        self._next_node_id = 1
        # Least recently used first.
        self.nodes: OrderedDict[NodeId, _Node] = OrderedDict()
        # Queued requests and the state each is bound to resume from.
        # Experiment knob (not a supported setting): VLLM_SESSION_PROTECT_WAITING=0
        # restores plain LRU.
        # Debug knob: log block pool occupancy every this many seconds.
        self._occupancy_interval = envs.VLLM_SESSION_OCCUPANCY_S
        self._next_occupancy = 0.0
        # Per-interval scheduling profile logged with the occupancy (same knob).
        self._step_profile: Counter[str] = Counter()
        self._usage = 0.0
        self._idle_blocks = 0
        self._stats_at = -math.inf
        # Blocks reported in KV cache events: their hash and group.
        self._reported: dict[int, tuple[ExternalBlockHash, int]] = {}
        self._pressure: dict[str, float] = {}
        self._debug_counts: dict[str, int] = {}
        self._clock = time.monotonic
        # When each node was last used (LRU order of `nodes` is the same).
        self._touched: dict[NodeId, float] = {}
        # Idle gaps after which sessions came back, newest last; a session
        # idle for twice their 95th percentile is taken as inactive.
        self._return_gaps: deque[float] = deque(maxlen=512)
        self._horizon: float | None = None
        self._new_sessions_wait = False
        # Whether the client releases sessions it ends.
        self._releases_seen = False
        # Experiment knob: 0 admits as with prefix caching under any pressure.
        self._admission_control = (
            os.environ.get("VLLM_SESSION_ADMISSION_CONTROL", "1") == "1"
        )
        # Block-aligned checkpoints made for new prefixes, how many were resumed
        # from, and those not yet resumed from.
        self._aligned_made = 0
        self._aligned_used = 0
        self._aligned_nodes: set[NodeId] = set()
        self._aligned_asks = 0
        # Admitted later turns of sessions: whether eviction had removed their
        # session's latest state (True, `SessionBinding.lost_state`) or not,
        # halved past 1024 to follow the workload.
        self._resume_outcomes: Counter[bool] = Counter()
        self._reserving = False
        self._admitting = False
        # Tests and model bring-up: any unexpected fallback is an error.
        self._strict = envs.VLLM_SESSION_STRICT
        self._seal_failure = ""
        self.protect_waiting = (
            os.environ.get("VLLM_SESSION_PROTECT_WAITING", "1") == "1"
        )
        self._waiting: dict[str, NodeId] = {}
        # A hybrid request's prompt-end state and its final state: the next
        # turn resumes from one (the final one if it kept the reply, the
        # prompt-end one if its template dropped reasoning); the other goes.
        self._prompt_end: dict[str, NodeId] = {}
        self._alternate: dict[NodeId, NodeId] = {}
        # The state each running request resumed from when it was scheduled.
        # Which of a pair each state is, and which kind each running request
        # resumed from: its session's next turns most likely do the same.
        self._kind: dict[NodeId, str] = {}
        self._lineage: dict[str, str] = {}
        # Engine-wide: which kind turns resumed from lately (one chat template
        # usually serves every session), for first turns with no lineage.
        self._resumed_kinds: Counter[str] = Counter()
        # Engine-wide: how many trailing prompt tokens later turns dropped.
        self._prompt_tails: Counter[tuple[int, ...]] = Counter()
        # The prompt tokens each prompt-end state ends short of.
        self._prompt_tail_tokens: dict[NodeId, tuple[int, tuple[int, ...]]] = {}
        # Divergence points a request's prefill stopped at before moving on.
        self._stops: dict[str, int] = {}
        self._listeners: list[Callable[[StoreEvent], None]] = []
        self._find_state: Callable[..., NodeId | None] | None = None
        # Save a state only once per instance: a request reaching a position
        # where an identical state is already saved uses that one.
        self._dedup = os.environ.get("VLLM_SESSION_DEDUP", "1") == "1"
        self._rebind: Callable[[Request], SessionBinding] | None = None
        # The attach just handed to the scheduler, protected from eviction
        # only while that request allocates; after that the request holds the
        # blocks itself. Like prefix caching, a waiting request's match never
        # keeps running requests from growing.
        self._pending: tuple[str, _Node, int] | None = None
        # The node and position each running request attached to when it was
        # scheduled.
        self._attach_point: dict[str, tuple[_Node, int]] = {}
        # The node and position each running request resumed at.
        self._resumed: dict[str, tuple[_Node, int]] = {}
        # The node each running request publishes and extends as it computes.
        self._own: dict[str, _Node] = {}
        # Checkpoints whose recurrent state is copied with this step's
        # batched block copies: not a copy source until the step is sent.
        self._unsettled: set[NodeId] = set()
        # Their recurrent state blocks before the copy, by group.
        self._copy_sources: dict[NodeId, dict[int, list[KVCacheBlock]]] = {}
        # Speculative final states rebuilt with this step's block copies:
        # `(group, speculative blocks, num_accepted_tokens, destination)`.
        self._state_copies: list[tuple[int, list[KVCacheBlock], int, KVCacheBlock]] = []
        self._sent_state_copies: list[tuple[int, tuple[int, ...], int, int]] = []
        # States of released sessions that a running request still writes,
        # removed once it stops.
        self._orphans: set[NodeId] = set()
        # Number of nodes referencing each block.
        self._held: Counter[int] = Counter()
        # Tokens each request had computed before the chunk scheduled this
        # step, in case it is preempted before the step is sent.
        self._scheduled_from: dict[str, int] = {}

        self.num_attached_requests = 0
        self.num_attached_tokens = 0
        self.num_stale_bindings = 0
        self.num_evicted_blocks = 0
        # Host memory as a second tier (with a CPU offload connector).
        self.host: SessionHostTier | None = None
        # Waiting requests whose state is being copied back from host memory.
        self._awaiting_reload: set[str] = set()

    def attach_host_tier(self, host: SessionHostTier) -> None:
        host.bind(self)
        self.host = host

    def connect(
        self,
        listener: Callable[[StoreEvent], None],
        rebind: Callable[[Request], SessionBinding] | None = None,
        find_state: Callable[..., NodeId | None] | None = None,
    ) -> None:
        self._listeners.append(listener)
        self._rebind = rebind
        if find_state is not None:
            # The resolver's state_at(): lets a request about to save a state
            # find an identical one already saved (same namespace, path and
            # position) and use it instead of saving a second copy.
            self._find_state = find_state

    def _duplicate_of(self, request: Request, end: int) -> "_Node | None":
        if not self._dedup or self._find_state is None or not self.commit_points_only:
            return None
        node_id = self._find_state(request, end)
        node = self.nodes.get(node_id) if node_id is not None else None
        if node is None or end not in (node.commit_points or ()):
            return None
        self._count("dedup_states")
        self._touch(node.node_id)
        return node

    def _emit(self, make_event: Callable[[int], StoreEvent]) -> None:
        self.seq += 1
        event = make_event(self.seq)
        if self.host is not None and (
            isinstance(event, (NodePublished, NodeExtended))
            or (isinstance(event, NodeTruncated) and event.end > 0)
        ):
            self.host.mark_dirty(event.node_id)
        for listener in self._listeners:
            listener(event)

    # ------------------------------------------------------------------ attach
    def prefix_cache_lookup_enabled(self, request: Request) -> bool:
        return request.prefix_cache_hit_limit != 0

    def get_num_cached_tokens(self, request: Request) -> int:
        return 0

    def get_computed_blocks(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int]:
        self._pending = None
        self._awaiting_reload.discard(request.request_id)
        binding = request.session_binding
        if not self.prefix_cache_lookup_enabled(request) or binding is None:
            return self.empty_kv_cache_blocks, 0, 0
        if binding.seq < self._publish_seq and self._rebind is not None:
            # Only a new node can offer a longer match.
            lost = binding.lost_state
            binding = request.session_binding = self._rebind(request)
            if lost is not None:
                binding = request.session_binding = replace(binding, lost_state=lost)
        if binding.epoch != self.epoch:
            self.num_stale_bindings += 1
            return self.empty_kv_cache_blocks, 0, 0

        limit = request.get_max_cache_hit_length(max_cache_hit_length)
        found = None
        for candidate in binding.candidates:
            node = self.nodes.get(candidate.node_id)
            if node is None and self._awaits_reload(request, candidate, limit):
                return self.empty_kv_cache_blocks, 0, 0
            if node is None or (
                node.node_id in self._unsettled
                and node.node_id not in self._copy_sources
            ):
                continue
            length = node.resume_length(
                min(candidate.length - self.draft_lookahead, limit),
                self.resume_alignment,
            )
            if length:
                found = (node, length)
                break
        else:
            if binding.candidates:
                self.num_stale_bindings += 1
        if found is not None and found[0].node_id in self._demoted:
            # A demoted state used again: what keeping it was for.
            self._demoted.discard(found[0].node_id)
            self._count("superseded_reused")
            self._count(f"superseded_reused_{found[0].node_id in self._kind}")
        if found is not None and found[0].node_id in self._kind:
            kind = self._kind[found[0].node_id]
            if request.request_id not in self._lineage:
                self._resumed_kinds[kind] += 1
                if self._resumed_kinds.total() > 256:
                    for key in self._resumed_kinds:
                        self._resumed_kinds[key] //= 2
            self._lineage[request.request_id] = kind
        checkpoint = self._checkpoint_position(
            request, min(binding.match_length, limit), found[1] if found else 0
        )
        if self.commit_points_only:
            # Positions the client marks as shared (a system message's end):
            # keep a state there unless one already holds it.
            resume = found[1] if found is not None else 0
            request.checkpoint_positions = tuple(
                p
                for p in hinted_positions(request)
                if resume < p < request.num_prompt_tokens
            )
        if found is None:
            request.checkpoint_block = self._checkpoint_every or (
                self.checkpoint_block if self._aligned_checkpoints_pay() else 0
            )
            return self.empty_kv_cache_blocks, 0, checkpoint
        request.checkpoint_block = self._checkpoint_every

        node, length = found
        self._pending = (request.request_id, node, length)
        blocks = tuple(
            self._table(node, length, group) for group in range(len(self.block_sizes))
        )
        return self.create_kv_cache_blocks(blocks), length, checkpoint

    def _awaits_reload(self, request: Request, candidate: Any, limit: int) -> bool:
        """Whether `request` waits for its candidate state to come back from
        host memory (a copy takes milliseconds; recomputing, seconds)."""
        host = self.host
        if host is None or candidate.node_id not in host.offloaded:
            return False
        copy = host.copies[candidate.node_id]
        length = min(candidate.length - self.draft_lookahead, limit)
        if not _resume_length(
            copy.end, copy.commit_points, length, self.resume_alignment
        ):
            return False
        if candidate.node_id not in host.reloading:
            num_blocks = len(copy.host_blocks())
            if not self._ensure_free_blocks(num_blocks):
                return False
            new = iter(self.block_pool.get_new_blocks(num_blocks))
            null = self.block_pool.null_block
            host.start_reload(
                candidate.node_id,
                tuple([null if h is None else next(new) for h in g] for g in copy.host),
            )
            self._count("host_reloads")
        self._awaiting_reload.add(request.request_id)
        return True

    def _reloaded(
        self,
        node_id: NodeId,
        end: int,
        commit_points: tuple[int, ...] | None,
        blocks: tuple[list[KVCacheBlock], ...],
    ) -> None:
        """A node copied back from host memory, holding `blocks`."""
        self.nodes[node_id] = _Node(node_id, end, blocks, commit_points)
        self._held.update(b.block_id for g in blocks for b in g if not b.is_null)
        self._touch(node_id)

    def import_snapshot(
        self,
        node_id: NodeId,
        end: int,
        commit_points: tuple[int, ...] | None,
        tokens: bytes,
        shape: tuple[tuple[bool, ...], ...],
        key: str,
        namespace: tuple = (None, None),
    ) -> bool:
        """Know a state another instance stored in the snapshot store under
        `key`: tokens `[0, end)` (packed), and per KV cache group which of
        its blocks hold data. It lives in the snapshot store only, and a
        request that resumes it copies it in like any offloaded state (a
        failed copy drops it and the request recomputes)."""
        host = self.host
        if host is None or not host.keyed or node_id in self.nodes:
            return False
        if node_id in host.copies:
            return False
        if not host.import_copy(node_id, end, commit_points, shape, key):
            return False
        self._touched[node_id] = self._clock()
        self._emit(
            lambda seq: NodePublished(
                seq, node_id, end, tokens, commit_points, IMPORTED, namespace
            )
        )
        return True

    def take_kv_cache_block_copies(
        self,
    ) -> tuple[list[KVCacheBlockCopy], list[KVCacheBlock]]:
        # Called once at the end of every scheduling step.
        if self._occupancy_interval and time.monotonic() >= self._next_occupancy:
            self._next_occupancy = time.monotonic() + self._occupancy_interval
            self._log_occupancy()
        self._new_sessions_wait = False
        self._unsettled.clear()
        self._copy_sources.clear()
        self._scheduled_from.clear()
        copies, retained = super().take_kv_cache_block_copies()
        if self._occupancy_interval:
            self._step_profile["steps"] += 1
            self._step_profile["block_copies"] += len(copies)
            self._step_profile["state_rebuilds"] += len(self._state_copies)
        self._sent_state_copies = [
            (g, tuple(b.block_id for b in slots), n, dst.block_id)
            for g, slots, n, dst in self._state_copies
        ]
        for _, slots, _, dst in self._state_copies:
            retained.extend(slots)
            retained.append(dst)
        self._state_copies = []
        return copies, retained

    def take_mamba_state_copies(
        self,
    ) -> list[tuple[int, tuple[int, ...], int, int]]:
        copies, self._sent_state_copies = self._sent_state_copies, []
        return copies

    def _checkpoint_position(self, request: Request, shared: int, resume: int) -> int:
        """Where a hybrid request should first stop a prefill chunk and save
        its recurrent state: the end of the prefix it shares with other
        requests, when that is far enough past where it resumes to be worth a
        state, else where its prefill state must be saved. Attention-only
        models publish every chunk and need no stop."""
        if not self.commit_points_only:
            return 0
        shared -= shared % self.commit_alignment
        if self._apc_points:
            shared -= shared % self._apc_block
            if shared > resume and shared >= self._apc_block:
                return shared
            prefill_end = self._prefill_save_point(request)
            return prefill_end if prefill_end > resume else 0
        if shared - resume >= self.min_checkpoint_gap or (
            # Resumed at a block-aligned prefill checkpoint: the exact
            # divergence (a system prompt's end) serves every later request.
            self.checkpoint_block
            and resume
            and resume % self.checkpoint_block == 0
            and shared > resume
        ):
            return shared
        prefill_end = self._prefill_save_point(request)
        return prefill_end if prefill_end > resume else 0

    def _wants_prompt_end(self, request: Request) -> bool:
        if self._keep_both or self._no_final:
            return True
        lineage = self._lineage.get(request.request_id)
        if lineage is not None:
            return lineage == "prompt_end"
        kinds = self._resumed_kinds
        # Unknown session: follow what turns did lately, both until known.
        return kinds["prompt_end"] * 10 >= kinds["final"] or kinds.total() < 32

    def _prefill_save_point(self, request: Request) -> int:
        """Where a hybrid request saves its state at the end of its prefill,
        when its final state will not be usable; 0 otherwise."""
        if not self.save_at_prefill_end and not (
            self.save_prompt_end and self._wants_prompt_end(request)
        ):
            return 0
        # Not one token short for resent prompts: stopping the prefill there
        # costs every request a step. Copies sent together (parallel samples)
        # resume where they diverge, one token short, from the checkpoint the
        # second one saves there.
        if self._apc_points or self._exact_gated():
            end = request.num_prompt_tokens - 1
            end -= end % self._apc_block
            return max(end - end % self.commit_alignment, 0)
        if self._structural_prompt_end:
            # A chat prompt ends with the opener the template appends for the
            # reply, which later turns render differently: its state is kept
            # where the last message ends. Token prompts keep their end.
            end = hinted_prompt_end(request)
            if end is None or not 0 < end <= request.num_prompt_tokens:
                end = request.num_prompt_tokens
            return max(end - end % self.commit_alignment, 0)
        end = request.num_prompt_tokens - self._prompt_tail(request)
        return max(end - end % self.commit_alignment, 0)

    def _exact_gated(self) -> bool:
        if not self._exact_gate or len(self._recent_lost) < 32:
            return self._exact_off
        rate = sum(self._recent_lost) / len(self._recent_lost)
        off = rate > (self._exact_gate / 4 if self._exact_off else self._exact_gate)
        if off != self._exact_off:
            self._count("exact_off" if off else "exact_on")
            self._exact_off = off
        if off:
            self._count("exact_gated_saves")
        return off

    def _prompt_tail(self, request: Request) -> int:
        """How many trailing tokens of this prompt later turns drop: the tail
        most later turns dropped, once it is the majority and this prompt
        ends with it."""
        if not self._prompt_tails:
            return 0
        tail, count = self._prompt_tails.most_common(1)[0]
        if 2 * count <= self._prompt_tails.total():
            return 0
        prompt = request.prompt_token_ids or ()
        return len(tail) if tuple(prompt[-len(tail) :]) == tail else 0

    @staticmethod
    def _windowed(manager: Any) -> bool:
        """Sliding-window groups whose blocks nodes hold only for the window
        before each commit point (scratch windows are not positional)."""
        return isinstance(manager, SlidingWindowManager) and manager.prefix_cacheable(
            manager.manager_config
        )

    def _is_ring(self, manager: Any) -> bool:
        return isinstance(manager, CircularBufferManager) and bool(self._ring_groups)

    def _stateful(self, manager: Any) -> bool:
        """Groups whose content moves on as a request computes, so nodes keep
        it only at commit points."""
        return (
            isinstance(manager, MambaManager)
            or self._windowed(manager)
            or self._is_ring(manager)
        )

    def _positional(self, manager: Any) -> bool:
        """Whether nodes hold this group's blocks at all: not per-request
        scratch. Mamba groups are positional for one block that holds the
        state at a node's commit point."""
        key = id(manager)
        if key not in self._positional_groups:
            self._positional_groups[key] = manager.prefix_cacheable(
                manager.manager_config
            ) or self._is_ring(manager)
        return self._positional_groups[key]

    @functools.cached_property
    def _plain_kv(self) -> tuple[bool, ...]:
        """Per group: whether nodes hold its blocks by token position (not a
        saved state or per-request scratch)."""
        return tuple(
            self._positional(m) and not self._stateful(m)
            for m in self.coordinator.single_type_managers
        )

    def _table(self, node: _Node, length: int, group: int) -> list[KVCacheBlock]:
        """Block table of `group` for a request resuming `node` at `length`."""
        manager = self.coordinator.single_type_managers[group]
        if not self._positional(manager):
            return []
        if self._is_ring(manager):
            return list(node.blocks[group][:1])
        blocks = self._copy_sources.get(node.node_id, {}).get(group, node.blocks[group])
        return list(blocks[: cdiv(length, self.block_sizes[group])])

    # ------------------------------------------------------------- allocation
    def allocate_slots(
        self, request: Request, num_new_tokens: int, *args: Any, **kwargs: Any
    ) -> KVCacheBlocks | None:
        if self._pending is not None and self._pending[0] != request.request_id:
            self._pending = None
        managers = self.coordinator.single_type_managers
        running = managers[0].req_to_blocks
        self._admitting = request.num_computed_tokens == 0 and (
            len(running) > (request.request_id in running)
        )
        try:
            new_blocks = super().allocate_slots(
                request, num_new_tokens, *args, **kwargs
            )
        finally:
            self._admitting = False
        pending, self._pending = self._pending, None
        if new_blocks is None:
            return None
        if self._occupancy_interval:
            prefill = request.num_computed_tokens < request.num_prompt_tokens
            self._step_profile["prefill_rows" if prefill else "decode_rows"] += 1
            self._step_profile["prefill_tokens" if prefill else "decode_tokens"] += (
                num_new_tokens
            )
            if pending is not None:
                self._step_profile["resumes"] += 1
        binding = request.session_binding
        lost = binding.lost_state if binding is not None else None
        if (
            binding is not None
            and request.num_computed_tokens == 0
            and request.num_preemptions == 0
        ):
            self._note_resume_gap(request, binding, pending)
        if (
            lost is not None
            and request.num_computed_tokens == 0
            and request.num_preemptions == 0
        ):
            self._resume_outcomes[lost] += 1
            self._recent_lost.append(lost)
            if self._resume_outcomes.total() > 1024:
                for key in self._resume_outcomes:
                    self._resume_outcomes[key] //= 2
        self._waiting.pop(request.request_id, None)
        num_scheduled_end = request.num_computed_tokens + num_new_tokens
        if pending is not None:
            _, node, length = pending
            num_scheduled_end += length
            self._resumed[request.request_id] = (node, length)
            self._attach_point[request.request_id] = (node, length)
            if node.node_id in self._aligned_nodes:
                self._aligned_used += 1
                self._aligned_nodes.discard(node.node_id)
            kind = self._kind.get(node.node_id)
            if kind is not None:
                self._lineage[request.request_id] = kind
            if lost is False and node.node_id in self._touched:
                self._note_return(self._clock() - self._touched[node.node_id])
            self._touch(node.node_id)
            if self._anchor_hints:
                if length in hinted_positions(request):
                    self._anchors.setdefault(self._anchor_key(request), set()).add(
                        node.node_id
                    )
                self._touch_anchors(request)
            self.num_attached_requests += 1
            self.num_attached_tokens += length
        self._scheduled_from[request.request_id] = num_scheduled_end - num_new_tokens
        boundary = request.num_computed_tokens
        if self.commit_points_only and boundary <= request.num_prompt_tokens:
            # Hybrid prefill (up to its end): where to save states.
            self._save_prefill_states(request, boundary, num_scheduled_end)
        # Like prefix caching, publish each prompt chunk from the step that
        # computes it: every attention layer writes all tokens' KV before any
        # request in the batch reads it, and a preempted request can resume
        # from its own chunks. Recurrent state is updated in place, so a
        # hybrid chunk only lets other requests find where they diverge; it
        # becomes resumable where the request saves or stops its state.
        end = min(num_scheduled_end, request.num_prompt_tokens)
        if end > self._published_end(request):
            self._publish(request, end)
        return new_blocks

    def _note_resume_gap(
        self,
        request: Request,
        binding: SessionBinding,
        pending: tuple[str, _Node, int] | None,
    ) -> None:
        """Diagnostics: tokens a new request matches past where it resumes
        (recomputed although cached content matched), by size and by the kind
        of state it resumed from."""
        matched = min(binding.match_length, request.num_prompt_tokens - 1)
        resumed = pending[2] if pending is not None else 0
        gap = max(0, matched - resumed)
        kind = (
            self._kind.get(pending[1].node_id, "other")
            if pending is not None
            else "none"
        )
        bucket = next(
            (f"<{b}" for b in (1, 256, 1024, 4096, 16384) if gap < b), ">=16384"
        )
        counts = self._debug_counts
        for key, n in (
            (f"gap_{bucket}", 1),
            ("gap_tokens", gap),
            ("matched_tokens", matched),
            (f"resumed_{kind}", 1),
            (f"gap_tokens_{kind}", gap),
        ):
            counts[key] = counts.get(key, 0) + n

    def _save_prefill_states(
        self, request: Request, boundary: int, num_scheduled_end: int
    ) -> None:
        prefill_end = self._prefill_save_point(request)
        stop = self._stops.pop(request.request_id, None) if boundary else None
        if (
            boundary
            and (
                boundary in (request.shared_prefix_boundary, prefill_end, stop)
                or (
                    request.checkpoint_block
                    and boundary % request.checkpoint_block == 0
                    and boundary < request.num_prompt_tokens
                )
                or boundary in request.checkpoint_positions
            )
            and not self._resumable_at(request, boundary)
        ):
            # The previous chunk stopped where this request diverges from
            # others, or where its prefill state must be saved; save a copy
            # of its state before this step advances it.
            checkpoint = self._duplicate_of(request, boundary)
            if checkpoint is not None:
                sealed = True
            else:
                checkpoint = self._publish(request, boundary)
                sealed = checkpoint is not None and self._seal(
                    request, checkpoint, boundary, copy=True
                )
            if not sealed:
                self._seal_fallback("checkpoint", checkpoint is None)
            if sealed and self._anchor_hints and boundary in hinted_positions(request):
                self._anchors.setdefault(self._anchor_key(request), set()).add(
                    checkpoint.node_id
                )
                self._count("anchors_saved")
            if (
                sealed
                and request.checkpoint_block
                and boundary % request.checkpoint_block == 0
                and boundary not in (prefill_end, request.shared_prefix_boundary)
            ):
                self._aligned_made += 1
                self._aligned_nodes.add(checkpoint.node_id)
            if sealed and boundary == prefill_end:
                self._prompt_end[request.request_id] = checkpoint.node_id
                prompt = request.prompt_token_ids or ()
                self._prompt_tail_tokens[checkpoint.node_id] = (
                    len(prompt) - boundary,
                    tuple(prompt[-_MAX_PROMPT_TAIL:]),
                )
        if num_scheduled_end == request.shared_prefix_boundary < prefill_end:
            # The scheduler stops each prefill chunk at this boundary: once a
            # chunk reaches the divergence, stop next where the prefill state
            # is saved.
            self._stops[request.request_id] = num_scheduled_end
            request.shared_prefix_boundary = prefill_end

    def _published_end(self, request: Request) -> int:
        """How far a node already holds this request's own path."""
        own = self._own.get(request.request_id)
        if own is not None and own.node_id in self.nodes:
            return own.end
        node, length = self._resumed.get(request.request_id, (None, 0))
        return length if node is not None and node.node_id in self.nodes else 0

    def _resumable_at(self, request: Request, position: int) -> bool:
        if request.request_id in self._own:
            return False
        node, length = self._resumed.get(request.request_id, (None, 0))
        return (
            node is not None
            and node.node_id in self.nodes
            and length == position
            and node.resume_length(position, self.resume_alignment) == position
        )

    def _publish(self, request: Request, end: int) -> _Node | None:
        """Publish the request's KV up to `end` in its own node."""
        own = self._own.get(request.request_id)
        if own is not None and self._can_extend(request, own):
            return self._extend(request, own, end)
        resumed, length = self._resumed.get(request.request_id, (None, 0))
        if resumed is not None and end <= length:
            return resumed if end == length and resumed.node_id in self.nodes else None
        managers = self.coordinator.single_type_managers
        blocks = tuple(
            []
            if self._stateful(m) or not self._positional(m)
            else list(m.req_to_blocks[request.request_id][: cdiv(end, m.block_size)])
            for m in managers
        )
        if any(block.is_null for group in blocks for block in group):
            return None
        self._hold([b for group in blocks for b in group])
        self._report_stored(request, blocks, 0, end)
        # A hybrid node is resumable only once sealed with a recurrent state.
        commit_points = () if self.commit_points_only else None
        node_id = NodeId(self._origin, self._next_node_id)
        node = _Node(node_id, end, blocks, commit_points)
        self._next_node_id += 1
        self.nodes[node.node_id] = node
        self._touched[node.node_id] = self._clock()
        self._own[request.request_id] = node
        self._publish_seq = self.seq + 1
        tokens = pack_request_tokens(request, 0, end)
        self._emit(
            lambda seq: NodePublished(
                seq,
                node.node_id,
                end,
                tokens,
                commit_points,
                request.request_id,
                _namespace(request),
                request.session_id,
            )
        )
        return node

    def _covers(self, node: _Node, length: int) -> bool:
        """Whether a request that resumed `node` at `length` now holds every
        position the node can be resumed at: an attention-only node resumed at
        its last block boundary, or a hybrid one at its last commit point (a
        hybrid request normally extends the node it resumed in place, but not
        once it saved a copy on the way), that no request still writes or is
        about to read. A hybrid node must be a turn's own final or prompt-end
        state: a checkpoint where requests diverge serves every request that
        shares the prefix."""
        return (
            node.node_id in self.nodes
            and (node.commit_points is None or node.node_id in self._kind)
            and length == node.resume_length(node.end, self.resume_alignment)
            and node not in self._own.values()
            and node.node_id not in self._waiting.values()
            and node.node_id not in self._prompt_end.values()
            and (self._pending is None or self._pending[1] is not node)
        )

    def _seal(
        self,
        request: Request,
        node: _Node,
        end: int,
        copy: bool,
        num_accepted: int | None = None,
    ) -> bool:
        """Make a hybrid request's own node resumable at its end `end` by
        giving it the recurrent state there: a copy if the request computes
        past it, else the request's own state. With `num_accepted`, the state
        is rebuilt from the speculative blocks of the step that accepted that
        many drafts. A sealed node never changes."""
        request_id = request.request_id
        if end % self.commit_alignment:
            # Compressed caches complete a state only at whole groups.
            self._seal_failure = "unaligned"
            return False
        if node is not self._own.get(request_id) or node.end != end:
            self._seal_failure = "not_own_node"
            return False
        managers = self.coordinator.single_type_managers
        recurrent = [
            g
            for g, m in enumerate(managers)
            if isinstance(m, MambaManager) or self._is_ring(m)
        ]
        states = [
            managers[g].req_to_blocks[request_id][
                : 1 if self._is_ring(managers[g]) else cdiv(end, managers[g].block_size)
            ]
            for g in recurrent
        ]
        if any(block.is_null for group in states for block in group):
            self._seal_failure = "null_state_block"
            return False
        windows: list[list[KVCacheBlock]] = []
        for g in self._window_groups:
            window = self._window(request, end, g)
            if window is None:
                self._seal_failure = "window_incomplete"
                return False
            windows.append(window)
        if copy:
            if not self._ensure_free_blocks(sum(map(len, states))):
                self._seal_failure = "no_free_blocks"
                return False
            if num_accepted is None:
                if not self._ring_groups:
                    # Until the copies run, the request's own state blocks
                    # still hold this state: resume from them meanwhile.
                    self._copy_sources[node.node_id] = dict(zip(recurrent, states))
                states = [
                    [managers[g].copy_block(block) for block in group]
                    for g, group in zip(recurrent, states)
                ]
            else:
                states = []
                for g in recurrent:
                    manager = managers[g]
                    if self._is_ring(manager):
                        # Its capacity exceeds the compression ratio by the
                        # speculative lookahead: drafts never overwrite the
                        # open group's committed keys.
                        states.append(
                            [manager.copy_block(manager.req_to_blocks[request_id][0])]
                        )
                        continue
                    slots = manager.req_to_blocks[request_id][
                        : 1 + manager.num_speculative_blocks
                    ]
                    dst = manager.block_pool.get_new_blocks(1)[0]
                    for block in slots:
                        block.ref_cnt += 1
                    self._state_copies.append((g, slots, num_accepted + 1, dst))
                    states.append([dst])
            self._unsettled.add(node.node_id)
        self._hold([b for group in states for b in group])
        for g, group in zip(recurrent, states):
            node.blocks[g][:] = group
        for g, window in zip(self._window_groups, windows):
            self._hold(window)
            node.blocks[g][:] = window
        node.commit_points = (end,)
        del self._own[request_id]
        self._resumed[request_id] = (node, end)
        self._publish_seq = self.seq + 1
        self._emit(lambda seq: NodeExtended(seq, node.node_id, end, end, b"", (end,)))
        return True

    def _final_accepted(self, request: Request, end: int) -> int | None:
        """Drafts accepted up to token `end` in the last step, when the
        speculative blocks still hold the state there: nothing is in flight to
        overwrite them."""
        start = request.spec_state_start
        if self.final_speculative_state and (
            request.num_output_placeholders or request.num_in_flight_tokens
        ):
            # Async scheduling: the next step is in flight and overwrites the
            # speculative blocks. When the last applied step accepted all its
            # drafts, the in-flight step starts at the request's last token,
            # so its first block then holds the state after it; otherwise its
            # positions were scheduled for drafts that were rejected.
            in_flight_start = request.num_computed_tokens - request.num_in_flight_tokens
            if (
                request.num_output_placeholder_steps == 1
                and end == request.num_tokens
                and in_flight_start == end - 1
                and start == end
            ):
                return 0
            self._fallback("spec_final_in_flight_after_rejection", expected=True)
            return None
        if not self.final_speculative_state:
            self._fallback("spec_final_disabled", expected=True)
            return None
        if start is None or end > request.num_computed_tokens:
            self._fallback("spec_final_position_unknown")
            return None
        accepted = end - start
        managers = self.coordinator.single_type_managers
        if accepted < 0 or any(
            isinstance(m, MambaManager) and accepted > m.num_speculative_blocks
            for m in managers
        ):
            self._fallback("spec_final_accepted_out_of_range")
            return None
        return accepted

    def _window(
        self, request: Request, end: int, group: int
    ) -> list[KVCacheBlock] | None:
        """A node's blocks of a sliding-window group for a commit point at
        `end`: the request's blocks for the window before `end`, null before
        it. None if the request no longer holds the window."""
        manager = self.coordinator.single_type_managers[group]
        size = manager.block_size
        lower = manager.get_num_skipped_tokens(end) // size
        held = manager.req_to_blocks[request.request_id][lower : cdiv(end, size)]
        if len(held) < cdiv(end, size) - lower or any(b.is_null for b in held):
            return None
        return [self.block_pool.null_block] * lower + list(held)

    def _can_extend(self, request: Request, node: _Node) -> bool:
        """A request may append to its own node only while it is still the
        node's tail writer: same position, and still writing the node's last
        (partial) block rather than a copy made after preemption."""
        if node.commit_points or node.node_id not in self.nodes:
            return False
        for manager, blocks in zip(self.coordinator.single_type_managers, node.blocks):
            if self._stateful(manager) or not self._positional(manager):
                continue
            last = (node.end - 1) // manager.block_size
            req_blocks = manager.req_to_blocks[request.request_id]
            if node.end % manager.block_size and (
                last >= len(req_blocks) or req_blocks[last] is not blocks[-1]
            ):
                return False
        return True

    def _extend(self, request: Request, node: _Node, end: int) -> _Node:
        if end <= node.end:
            return node
        new_blocks = [
            []
            if self._stateful(manager) or not self._positional(manager)
            else manager.req_to_blocks[request.request_id][
                cdiv(node.end, manager.block_size) : cdiv(end, manager.block_size)
            ]
            for manager in self.coordinator.single_type_managers
        ]
        self._hold([b for group in new_blocks for b in group])
        for blocks, added in zip(node.blocks, new_blocks):
            blocks.extend(added)
        self._report_stored(request, node.blocks, node.end, end)
        start, node.end = node.end, end
        self._publish_seq = self.seq + 1
        tokens = pack_request_tokens(request, start, end)
        self._emit(lambda seq: NodeExtended(seq, node.node_id, start, end, tokens))
        return node

    def free(self, request: Request) -> None:
        request_id = request.request_id
        self._waiting.pop(request_id, None)
        if self._pending is not None and self._pending[0] == request_id:
            self._pending = None
        if request.is_finished():
            committed = None
            # Speculative tokens still in flight may be rejected.
            end = min(request.num_computed_tokens, request.num_tokens)
            # (Not with NO_FINAL: the final state is dropped below, and a
            # duplicate is someone else's.)
            duplicate = (
                self._duplicate_of(request, end)
                if request.status in _PUBLISHED and end > 0 and not self._no_final
                else None
            )
            if duplicate is not None:
                committed = duplicate
                own = self._own.get(request_id)
                if (
                    own is not None
                    and own is not duplicate
                    and own.node_id in self.nodes
                    and not own.commit_points
                ):
                    # The request's own chunks were never sealed: unusable.
                    self._remove(own)
            elif request.status in _PUBLISHED and end > 0:
                committed = self._publish(request, end)
                if committed is None:
                    self._fallback("final_publish_failed")
                if committed is not None and self.commit_points_only:
                    if not self.speculative_state:
                        sealed = self._seal(request, committed, end, copy=False)
                    elif (accepted := self._final_accepted(request, end)) is not None:
                        sealed = self._seal(
                            request, committed, end, copy=True, num_accepted=accepted
                        )
                    else:
                        sealed = None
                    if sealed is not None:
                        self._count("final_sealed")
                        if not sealed:
                            self._seal_fallback("final", False)
                    if end not in (committed.commit_points or ()):
                        if not committed.commit_points:
                            # Never resumable: free the reply's blocks now.
                            self._remove(committed)
                        committed = None
                    elif (
                        self._apc_points
                        and committed.commit_points == (end,)
                        and end // self._apc_block
                        <= (request.num_prompt_tokens - 1) // self._apc_block
                    ):
                        # Prefix caching keeps a final state only where the
                        # decode crossed a block boundary.
                        self._remove(committed)
                        committed = None
            node_id = (
                committed.node_id
                if committed is not None and request.status in _COMMITTED
                else None
            )
            if node_id is not None:
                # A state is published when its prefill starts but used until
                # its request stops; count recency from then, as prefix caching
                # does by freeing a request's blocks to the LRU tail.
                self._touch(node_id)
                node = self.nodes[node_id]
                if node.commit_points is None:
                    # Attention-only states resume only at aligned positions:
                    # the partial blocks past the last one are never read.
                    aligned = node.end - node.end % self.resume_alignment
                    if 0 < aligned < node.end:
                        self._cut(node, aligned)
            prompt_end = self._prompt_end.pop(request_id, None)
            wants_prompt_end = self._wants_prompt_end(request)
            lineage = self._lineage.pop(request_id, None)
            if node_id is not None:
                self._kind.setdefault(node_id, "final")
            if (
                self._no_final
                and node_id is not None
                and (prompt_end is None or prompt_end not in self.nodes)
            ):
                if end <= request.num_prompt_tokens:
                    # Nothing past the prompt was computed (a 1-token reply
                    # stops before its prompt-end save): the final state is
                    # the prompt-end state.
                    self._count("no_final_kept_at_prompt")
                    self._kind[node_id] = "prompt_end"
                else:
                    self._count("no_final_dropped")
                    self._remove(self.nodes[node_id])
                    node_id = None
            if (
                node_id is not None
                and prompt_end is not None
                and prompt_end != node_id
                and (lineage == "prompt_end" or self._no_final)
                and prompt_end in self.nodes
                and not self._keep_both
            ):
                # This session's turns drop the reply: keep the prompt end only.
                self._kind[prompt_end] = "prompt_end"
                self._remove(self.nodes[node_id])
                node_id = prompt_end
            elif (
                node_id not in (None, prompt_end)
                and prompt_end in self.nodes
                and not wants_prompt_end
            ):
                # Turns keep the reply: the prompt-end state was saved only in
                # case the final one could not be (speculative decoding).
                self._remove(self.nodes[prompt_end])
            elif (
                node_id not in (None, prompt_end)
                and prompt_end is not None
                and prompt_end in self.nodes
            ):
                self._kind[prompt_end] = "prompt_end"
                self._alternate[node_id] = prompt_end
                self._alternate[prompt_end] = node_id
                if prompt_end in self.nodes:
                    # Under pressure the final state goes first: it holds the
                    # reply's KV, and losing it costs only recomputing the
                    # reply; the prompt-end state holds little and is the only
                    # one a turn that drops the reply can resume from.
                    self._touch(prompt_end)
            self._emit(
                lambda seq: RequestFinished(
                    seq, request_id, node_id, request.session_id
                )
            )
            # The state the request attached to: a prompt-end or divergence
            # copy saved meanwhile replaces it in `_resumed`.
            resumed, length = self._attach_point.get(request_id, (None, 0))
            attached = resumed.node_id if resumed is not None else None
            if attached is not None and node_id is not None:
                other = self._alternate.pop(attached, None)
                if other is not None:
                    self._alternate.pop(other, None)
                    unused = self.nodes.get(other)
                    if (
                        unused is None
                        and self.host is not None
                        and other in self.host.offloaded
                        and other not in self._waiting.values()
                    ):
                        self._drop_offloaded(other, evicted=False)
                    if (
                        unused is not None
                        and unused not in self._own.values()
                        and other not in self._waiting.values()
                        and (self._pending is None or self._pending[1] is not unused)
                    ):
                        self._remove(unused)
            if (
                node_id is not None
                and resumed is not None
                and resumed is not committed
                and self._covers(resumed, length)
            ):
                # The session continues from the request's own state.
                if self._keep_superseded and (self._gdsf or self._superseded_lru):
                    # Kept for turns that rewrite earlier context; eviction
                    # weighs it like any other state.
                    pass
                elif self._keep_superseded:
                    # Kept for turns that rewrite earlier context, first to go.
                    self.nodes.move_to_end(resumed.node_id, last=False)
                    self._touched[resumed.node_id] = 0.0
                    self._demoted.add(resumed.node_id)
                    self._count("superseded_demoted")
                else:
                    self._remove(resumed)
        else:
            own = self._own.get(request_id)
            computed = self._scheduled_from.get(request_id)
            if own is not None and computed is not None and own.end > computed:
                # Preempted in the step that scheduled it (priority policy):
                # the chunk it just published will never be computed.
                self._cut(own, computed)
        # A preempted request's chunks stay published but unprotected, as
        # with prefix caching; it re-attaches to them like any new request.
        self._resumed.pop(request_id, None)
        # A preempted request's prompt-end state stays published like its
        # other chunks, but is no longer a running request's to protect.
        self._prompt_end.pop(request_id, None)
        self._lineage.pop(request_id, None)
        self._own.pop(request_id, None)
        self._stops.pop(request_id, None)
        self._attach_point.pop(request_id, None)
        super().free(request)
        if self._orphans:
            self._free_orphans()

    # ----------------------------------------------------------------- release
    def release(self, node_ids: list[NodeId]) -> int:
        """Free the given states of ended sessions as far as nothing else uses
        them, and the rest as soon as nothing does. Returns the number of
        blocks freed now."""
        self._releases_seen = True
        num_free = self.block_pool.get_num_free_blocks()
        # A hybrid session's checkpoints (divergences, system prompts) serve
        # every session sharing that prefix: only its own turns' states go.
        present = [
            n
            for n in node_ids
            if n in self.nodes and (not self.commit_points_only or n in self._kind)
        ]
        self._orphans.update(present)
        self._free_orphans()
        if self.host is not None:
            for n in node_ids:
                if n in self.host.offloaded and (
                    not self.commit_points_only or n in self._kind
                ):
                    self._drop_offloaded(n, evicted=False)
        freed = self.block_pool.get_num_free_blocks() - num_free
        self._debug_counts["release_calls"] = (
            self._debug_counts.get("release_calls", 0) + 1
        )
        for key, n in (
            ("released_nodes", len(present)),
            ("released_nodes_gone", len(node_ids) - len(present)),
            ("released_blocks_freed", freed),
        ):
            self._debug_counts[key] = self._debug_counts.get(key, 0) + n
        return freed

    def _free_orphans(self) -> None:
        """Remove released states that no running request is writing; blocks
        other states share stay with them."""
        protected = self._protected()
        for node_id in list(self._orphans):
            node = self.nodes.get(node_id)
            if node is None:
                self._orphans.discard(node_id)
            elif node_id not in protected:
                self._remove(node)

    # ---------------------------------------------------------------- eviction
    def _thrashing(self) -> bool:
        """Whether sessions come back to evicted states often enough that new
        admissions should wait instead of evicting more: on above 5% of the
        recent session turns, off again below 1% (the reserve itself lowers
        the rate, so it stays on while sessions still lose states)."""
        lost, total = self._resume_outcomes[True], self._resume_outcomes.total()
        if total >= 32:
            reserving = lost > (0.01 if self._reserving else 0.05) * total
            if reserving != self._reserving:
                self._count("reserve_on" if reserving else "reserve_off")
            self._reserving = reserving
        return self._reserving

    def _anchor_key(self, request: Request) -> Any:
        return (request.cache_salt, request.session_id or request.request_id)

    def _touch_anchors(self, request: Request) -> None:
        anchors = self._anchors.get(self._anchor_key(request))
        if not anchors:
            return
        for node_id in list(anchors):
            if node_id in self.nodes:
                self._touch(node_id)
                self._count("anchor_touches")
            else:
                anchors.discard(node_id)

    def _touch(self, node_id: NodeId) -> None:
        self.nodes.move_to_end(node_id)
        self._touched[node_id] = self._clock()
        if self._gdsf:
            self._gd_base[node_id] = self._gd_clock
            self._gd_uses[node_id] += 1
        if self.host is not None:
            self.host.touch(node_id)

    def _note_return(self, gap: float) -> None:
        self._return_gaps.append(gap)
        if len(self._return_gaps) >= 32 and len(self._return_gaps) % 16 == 0:
            gaps = sorted(self._return_gaps)
            self._horizon = 2 * gaps[int(0.95 * (len(gaps) - 1))]

    def wait_for_live_sessions(self, request: Request) -> bool:
        """Whether a waiting request that starts a new session should stay
        queued (later turns of live sessions behind it still go): it would
        take blocks live sessions' states hold, or the headroom running
        requests grow into."""
        if request.request_id in self._awaiting_reload:
            self._awaiting_reload.discard(request.request_id)
            return True
        binding = request.session_binding
        if (
            not self._admission_control
            or request.num_computed_tokens
            or request.num_preemptions
            or (binding is not None and binding.lost_state is not None)
            or not next(iter(self.coordinator.single_type_managers)).req_to_blocks
            # A client that releases sessions it ends (RL rollouts) tells which
            # idle states are live, so hold new sessions back from the start.
            # Without releases, finished sessions look live until they age
            # out; only sessions coming back to evicted states show that live
            # states are what the pool lacks.
            or (not self._releases_seen and not self._thrashing())
        ):
            return False
        # Within a step nothing frees up: once one new session waits, the
        # rest do too, without rescanning the states.
        if not self._new_sessions_wait and self._room_for_new_session(
            self._prompt_blocks(request)
        ):
            return False
        self._new_sessions_wait = True
        self._count("admission_waits_for_live_sessions")
        return True

    def _prompt_blocks(self, request: Request) -> int:
        return sum(
            cdiv(request.num_prompt_tokens, size)
            for size, m in zip(self.block_sizes, self.coordinator.single_type_managers)
            if self._positional(m) and not self._stateful(m)
        )

    def _room_for_new_session(self, num_blocks: int) -> bool:
        """Whether a request starting a new session fits in free blocks and
        blocks only inactive sessions' states hold, leaving `_LIVE_BUDGET` of
        the pool to live sessions and running requests. Until sessions are
        seen coming back, every idle state counts as inactive."""
        if self._horizon is None:
            return True
        pool = self.block_pool.num_gpu_blocks
        headroom = (1 - _LIVE_BUDGET) * pool
        free = self.block_pool.get_num_free_blocks()
        need = num_blocks + headroom - free
        if need <= 0:
            return True
        stale = self._clock() - self._horizon
        protected = self._protected()
        blocks = self.block_pool.blocks
        seen: set[int] = set()
        for node in self.nodes.values():
            if self._touched.get(node.node_id, 0.0) > stale:
                break
            if node.node_id in protected:
                continue
            for group in node.blocks:
                for b in group:
                    if (
                        not b.is_null
                        and b.block_id not in seen
                        and self._held[b.block_id] == blocks[b.block_id].ref_cnt
                    ):
                        seen.add(b.block_id)
            if len(seen) >= need:
                return True
        return False

    def _ensure_free_blocks(self, num_blocks: int) -> bool:
        """Evict idle states only if that makes room for `num_blocks`."""
        deficit = num_blocks - self.block_pool.get_num_free_blocks()
        if deficit <= 0:
            return True
        if (
            self._admitting
            and self._admission_control
            and self._thrashing()
            and len(self._held) - deficit
            < _STATE_RESERVE * self.block_pool.num_gpu_blocks
        ):
            self._count("admission_waits_for_reserve")
            return False

        if self._num_reclaimable_blocks(deficit) < deficit and not (
            self._cut_pending_tail()
            and self._num_reclaimable_blocks(
                deficit := num_blocks - self.block_pool.get_num_free_blocks()
            )
            >= deficit
        ):
            return deficit <= 0
        while (
            deficit := num_blocks - self.block_pool.get_num_free_blocks()
        ) > 0 and self._evict(deficit):
            pass
        return deficit <= 0

    def _cut_pending_tail(self) -> bool:
        """Last resort when nothing else frees enough: the state the request
        being allocated resumes from is kept for it, but only up to where it
        resumes -- past that, its blocks are of no use to this request, and
        keeping them could leave it waiting forever (state + request larger
        than the pool)."""
        if self._pending is None:
            return False
        _, node, length = self._pending
        if (
            node.commit_points is not None
            or node.node_id not in self.nodes
            or node in self._own.values()
            or node.end <= length
        ):
            return False
        self._count("pending_tail_cut")
        self._cut(node, length)
        return True

    def _hold(self, blocks: list[KVCacheBlock]) -> None:
        """Take a node's reference on each of `blocks`."""
        self.block_pool.touch(blocks)
        self._held.update(b.block_id for b in blocks if not b.is_null)

    def _release(self, blocks: list[KVCacheBlock]) -> None:
        """Drop a node's reference on each of `blocks`, tail first."""
        for block in blocks:
            if not block.is_null:
                self._held[block.block_id] -= 1
                if not self._held[block.block_id]:
                    del self._held[block.block_id]
                    if self.host is not None:
                        self.host.forget_gpu_block(block.block_id)
                    reported = self._reported.pop(block.block_id, None)
                    if reported is not None:
                        self.block_pool.kv_event_queue.append(
                            BlockRemoved(
                                block_hashes=[reported[0]],
                                medium=self.block_pool.medium,
                                group_idx=reported[1],
                            )
                        )
        self.block_pool.free_blocks(reversed(blocks))

    def _report_stored(
        self,
        request: Request,
        blocks: tuple[list[KVCacheBlock], ...] | list[list[KVCacheBlock]],
        start: int,
        end: int,
    ) -> None:
        """With KV cache events on, report the full attention blocks of
        positions `[start, end)` that states now hold and no state held
        before, under the same block hashes prefix caching reports, so
        KV-aware routers work unchanged. Recurrent state is not reported, as
        with prefix caching."""
        if not self.block_pool.enable_kv_cache_events or not request.block_hashes:
            return
        pool = self.block_pool
        for group, (group_blocks, plain) in enumerate(zip(blocks, self._plain_kv)):
            if not plain:
                continue
            size = self.block_sizes[group]
            hashes = resolve_block_hashes(
                request.block_hashes, pool.hash_block_size, size
            )
            last = min(end // size, len(group_blocks), len(hashes))
            first = start // size
            while first < last:
                block = group_blocks[first]
                if block.is_null or block.block_id in self._reported:
                    first += 1
                    continue
                stop = first
                new_hashes: list[ExternalBlockHash] = []
                extra_keys: list[tuple[Any, ...] | None] = []
                lookahead: list[list[int]] | None = (
                    [] if pool.num_hash_lookahead_tokens else None
                )
                mm_idx = 0
                while stop < last and not (
                    group_blocks[stop].is_null
                    or group_blocks[stop].block_id in self._reported
                ):
                    external = maybe_convert_block_hash(hashes[stop])
                    self._reported[group_blocks[stop].block_id] = (external, group)
                    new_hashes.append(external)
                    keys, mm_idx = pool.generate_event_extra_keys(
                        request, stop * size, (stop + 1) * size, mm_idx
                    )
                    extra_keys.append(keys)
                    if lookahead is not None:
                        lookahead.append(
                            pool.get_lookahead_token_ids(request, (stop + 1) * size)
                        )
                    stop += 1
                pool.kv_event_queue.append(
                    pool._build_block_stored_event(
                        request,
                        block_hashes=new_hashes,
                        parent_block_hash=(
                            maybe_convert_block_hash(hashes[first - 1])
                            if first
                            else None
                        ),
                        start_token_idx=first * size,
                        end_token_idx=stop * size,
                        block_size=size,
                        kv_cache_group_id=group,
                        extra_keys_list=extra_keys,
                        lookahead_token_ids=lookahead,
                    )
                )
                first = stop

    def _aligned_checkpoints_pay(self) -> bool:
        """Block-aligned checkpoints for new prefixes cost a prefill stop each;
        keep making them while other requests resume from them (shared system
        prompts), not under traffic whose prompts share nothing (random or
        one-off prompts): after 32 made, at least 1 in 20 must be resumed. One
        new prefix in 20 still gets them, so the rate can recover."""
        self._aligned_asks += 1
        if self._apc_points:
            return False
        return (
            self._aligned_made < 32
            or 20 * self._aligned_used >= self._aligned_made
            or self._aligned_asks % 20 == 0
        )

    def _protected(self) -> set[NodeId]:
        """Nodes eviction must keep: the attach being allocated, whose blocks
        the request does not hold yet, and the nodes running requests write."""
        protected = {node.node_id for node in self._own.values()}
        # A running request's prompt-end state: its session's next turn may
        # resume only from there.
        protected.update(self._prompt_end.values())
        if self._pending is not None:
            protected.add(self._pending[1].node_id)
        return protected

    def _num_reclaimable_blocks(self, limit: int) -> int:
        """Count blocks repeated eviction can free, stopping at `limit`: every
        block only idle nodes reference, outside the nodes eviction keeps.
        Least recently used nodes first, which eviction takes first and which
        are mostly idle, so the count usually stops after a few nodes."""
        protected = self._protected()
        # Running requests hold their own nodes' blocks (ref_cnt > held), so
        # only the other protected nodes need listing: prompt-end copies and
        # the attach being allocated.
        own = {node.node_id for node in self._own.values()}
        attaching = {
            b.block_id
            for node_id in protected - own
            if node_id in self.nodes
            for group in self.nodes[node_id].blocks
            for b in group
        }
        blocks = self.block_pool.blocks
        counted: set[int] = set()
        for node in self.nodes.values():
            if node.node_id in protected:
                continue
            for group in node.blocks:
                for b in group:
                    if (
                        not b.is_null
                        and b.block_id not in attaching
                        and self._held[b.block_id] == blocks[b.block_id].ref_cnt
                    ):
                        counted.add(b.block_id)
            if len(counted) >= limit:
                break
        return len(counted)

    def defer_to_shared_state(self, request: Request, num_computed: int) -> bool:
        """Whether a hybrid request should wait a step instead of computing a
        prefix it shares with a request that stops and saves its state there
        in this step, as requests arriving together with one system prompt
        do; it then resumes from that state."""
        binding = request.session_binding
        if not self.commit_points_only or binding is None:
            return False
        shared = binding.match_length
        if shared - num_computed < self.min_checkpoint_gap:
            return False
        saving = {node.node_id: rid for rid, node in self._own.items()}
        for node_id, overshoot in binding.overshoot:
            rid = saving.get(node_id)
            if not overshoot and rid is not None and rid in self._scheduled_from:
                # Its chunk this step ends where this request diverges.
                return True
        return False

    def note_waiting(self, request: Request) -> None:
        """A request entered the queue bound to resume from a state: keep that
        state out of eviction while anything else can go, since the request
        is about to read it."""
        binding = request.session_binding
        if self.protect_waiting and binding is not None and binding.candidates:
            self._waiting[request.request_id] = binding.candidates[0].node_id
        if self.save_prompt_end and binding is not None:
            for node_id, overshoot in binding.overshoot:
                if not overshoot:
                    continue
                # Prompt-end states end a little short of their prompt's end.
                record = self._prompt_tail_tokens.get(node_id)
                if record is None or self._kind.get(node_id) != "prompt_end":
                    continue
                short, suffix = record
                tail = short + overshoot
                if tail <= len(suffix):
                    # The next turn kept all of an earlier prompt but its last
                    # tokens: a chat template's generation prompt that history
                    # does not repeat (an empty reasoning block). Learned by
                    # content, so prompts that merely diverge late (parallel
                    # samples) never agree on one.
                    self._prompt_tails[suffix[-tail:]] += 1
                    break

    def _evict(self, num_blocks: int) -> bool:
        """Free blocks of the least recently used idle node: its exclusive tail,
        like prefix caching's block LRU, in attention-only models with one KV
        cache group; the whole node otherwise. States queued requests will
        resume from go last, those queued latest first."""
        protected = self._protected()
        if self._waiting:
            if self._evict_from(
                self.nodes.values(), protected | set(self._waiting.values()), num_blocks
            ):
                return True
            queued = dict.fromkeys(reversed(self._waiting.values()))
            return self._evict_from(
                (self.nodes[n] for n in queued if n in self.nodes),
                protected,
                num_blocks,
            )
        return self._evict_from(self.nodes.values(), protected, num_blocks)

    def _gd_victim(
        self, nodes: Iterable[_Node], protected: set[NodeId]
    ) -> _Node | None:
        """The idle state whose loss costs the least recompute per block it
        frees, weighted by how often and how recently it was used: priority
        `clock at last use + uses * cost / size`, the lowest goes, and the
        clock moves to its priority (Greedy-Dual-Size-Frequency). Cost is the
        positions a request resuming it would recompute from the next state
        below it on its path; size, the blocks only it holds."""
        candidates = [n for n in nodes if n.node_id not in protected]
        if not candidates:
            return None
        managers = self.coordinator.single_type_managers
        group = next(
            g
            for g, m in enumerate(managers)
            if self._positional(m) and not self._stateful(m)
        )
        size_of = managers[group].block_size
        # Resume positions of all states by the last whole block before them.
        below: dict[int, list[tuple[int, NodeId]]] = {}
        resume: dict[NodeId, int] = {}
        for node in self.nodes.values():
            r = node.resume_length(node.end, self.resume_alignment)
            resume[node.node_id] = r
            blocks = node.blocks[group]
            if r >= size_of and r // size_of <= len(blocks):
                below.setdefault(blocks[r // size_of - 1].block_id, []).append(
                    (r, node.node_id)
                )
        pool = self.block_pool.blocks
        best, best_priority = None, math.inf
        for node in candidates:
            r = resume[node.node_id]
            blocks = node.blocks[group]
            fallback = 0
            for i in range(min(r // size_of, len(blocks)) - 1, -1, -1):
                found = [
                    p
                    for p, other in below.get(blocks[i].block_id, ())
                    if other != node.node_id and p <= r
                ]
                if found:
                    fallback = max(found)
                    break
            size = sum(
                1
                for g in node.blocks
                for b in g
                if not b.is_null and pool[b.block_id].ref_cnt == 1
            )
            priority = self._gd_base.get(node.node_id, self._gd_clock) + (
                max(1, self._gd_uses[node.node_id]) * (r - fallback) / max(1, size)
            )
            if priority < best_priority:
                best, best_priority = node, priority
        if best is not None:
            self._gd_clock = max(self._gd_clock, best_priority)
        return best

    def _deeper_holders(self) -> dict[int, int]:
        """For each block a node ends its whole blocks with, the end of the
        deepest node holding it."""
        managers = self.coordinator.single_type_managers
        group = next(
            g
            for g, m in enumerate(managers)
            if self._positional(m) and not self._stateful(m)
        )
        deepest: dict[int, int] = {}
        for node in self.nodes.values():
            for block in node.blocks[group]:
                if not block.is_null and deepest.get(block.block_id, -1) < node.end:
                    deepest[block.block_id] = node.end
        self._leaf_group = group
        return deepest

    def _is_leaf(self, node: _Node, deepest: dict[int, int]) -> bool:
        size = self.coordinator.single_type_managers[self._leaf_group].block_size
        full = node.end // size
        blocks = node.blocks[self._leaf_group]
        if full == 0 or full > len(blocks):
            return True
        return deepest.get(blocks[full - 1].block_id, -1) <= node.end

    def _evict_from(
        self, nodes: Iterable[_Node], protected: set[NodeId], num_blocks: int
    ) -> bool:
        if self._evict_leaves:
            nodes = list(nodes)
            deepest = self._deeper_holders()
            leaves = [n for n in nodes if self._is_leaf(n, deepest)]
            # Deeper states that eviction must keep (running, queued) keep
            # their paths too; without any leaf, fall back to plain LRU.
            nodes = leaves or nodes
            self._count("evict_leaf")
        if self._gdsf:
            nodes = [n] if (n := self._gd_victim(nodes, protected)) else []
        deferred: list[_Node] = []
        for node in self._prefix_states_last(nodes, protected, deferred):
            if node.node_id in protected:
                continue
            self._count(f"evict_{self._kind.get(node.node_id, 'other')}")
            if (
                self.host is not None
                and node.node_id not in self._orphans
                and self.host.has_copy(node.node_id, node.blocks)
            ):
                self._offload(node)
            elif self._trims_whole_nodes() or not self._trim(node, num_blocks):
                # The least recently used idle state goes, as prefix caching
                # evicts by age alone: if it has no exclusive tail left, its
                # blocks are shared, and dropping it leaves them to the states
                # sharing them, whose tails become trimmable in turn.
                self._remove(node, evicted=True)
            return True
        return False

    def _prefix_states_last(
        self, nodes: Iterable[_Node], protected: set[NodeId], deferred: list[_Node]
    ) -> Iterable[_Node]:
        """`nodes` in order, hybrid checkpoints on other states' prefixes
        after the rest when keeping those."""
        if not (self._keep_prefix_states and self.commit_points_only):
            yield from nodes
            return
        for node in nodes:
            if node.node_id not in protected and self._on_held_prefix(node):
                deferred.append(node)
            else:
                yield node
        yield from list(deferred)

    def _on_held_prefix(self, node: _Node) -> bool:
        """Whether `node` is a checkpoint whose last attention block another
        state also holds: removing it frees only its recurrent state."""
        if node.node_id in self._kind:
            return False
        for manager, blocks in zip(self.coordinator.single_type_managers, node.blocks):
            if self._stateful(manager) or not self._positional(manager):
                continue
            last = next((b for b in reversed(blocks) if not b.is_null), None)
            if last is not None and self._held[last.block_id] < 2:
                return False
        return True

    def _trims_whole_nodes(self) -> bool:
        # A hybrid state resumes only at its commit points; anything else can
        # give up its tail like prefix caching, in every group at once.
        return self.commit_points_only

    def _trim(self, node: _Node, num_blocks: int) -> int:
        """Free up to about `num_blocks` of `node`'s exclusive tail, cutting
        every positional group back to the same resume position."""
        managers = self.coordinator.single_type_managers
        groups = [
            (manager.block_size, blocks)
            for manager, blocks in zip(managers, node.blocks)
            if self._positional(manager) and not self._stateful(manager)
        ]
        alignment = self.resume_alignment
        end = node.end
        freed = 0
        while freed < num_blocks and end > 0:
            lower = (end - 1) // alignment * alignment
            tail = [
                block
                for size, blocks in groups
                for block in blocks[cdiv(lower, size) : cdiv(end, size)]
                if not block.is_null
            ]
            if any(block.ref_cnt != 1 for block in tail):
                break
            freed += len(tail)
            end = lower
        if end == node.end:
            return 0
        if end == 0:
            self._remove(node)
            return freed
        self._cut(node, end)
        self.num_evicted_blocks += freed
        return freed

    def _cut(self, node: _Node, end: int) -> None:
        """Shrink `node` to `[0, end)`."""
        if end <= 0:
            self._remove(node)
            return
        end = min(node.end, end)
        for manager, blocks in zip(self.coordinator.single_type_managers, node.blocks):
            if self._stateful(manager) or not self._positional(manager):
                continue
            keep = cdiv(end, manager.block_size)
            self._release(blocks[keep:])
            del blocks[keep:]
        node.end = end
        commit_points = node.commit_points
        self._emit(lambda seq: NodeTruncated(seq, node.node_id, end, commit_points))

    def _offload(self, node: _Node) -> None:
        """Free `node`'s GPU blocks, keeping it in host memory."""
        assert self.host is not None
        del self.nodes[node.node_id]
        self._aligned_nodes.discard(node.node_id)
        self.num_evicted_blocks += sum(
            b.ref_cnt == 1 for group in node.blocks for b in group if not b.is_null
        )
        for group in node.blocks:
            self._release(group)
        self.host.offload(node.node_id)

    def _drop_offloaded(self, node_id: NodeId, evicted: bool) -> None:
        """Forget a node that lives in host memory only."""
        assert self.host is not None
        self.host.drop(node_id)
        self._touched.pop(node_id, None)
        self._kind.pop(node_id, None)
        self._prompt_tail_tokens.pop(node_id, None)
        other = self._alternate.pop(node_id, None)
        if other is not None:
            self._alternate.pop(other, None)
        self._emit(lambda seq: NodeTruncated(seq, node_id, 0, None, evicted))

    def _remove(self, node: _Node, evicted: bool = False) -> None:
        if node.node_id in self._demoted:
            self._demoted.discard(node.node_id)
            self._count("superseded_removed_unused")
        del self.nodes[node.node_id]
        self._gd_base.pop(node.node_id, None)
        self._gd_uses.pop(node.node_id, None)
        if self.host is not None:
            self.host.drop(node.node_id)
        self._touched.pop(node.node_id, None)
        self._kind.pop(node.node_id, None)
        self._aligned_nodes.discard(node.node_id)
        self._prompt_tail_tokens.pop(node.node_id, None)
        other = self._alternate.pop(node.node_id, None)
        if other is not None:
            self._alternate.pop(other, None)
        self._orphans.discard(node.node_id)
        freed = sum(
            b.ref_cnt == 1 for group in node.blocks for b in group if not b.is_null
        )
        self.num_evicted_blocks += freed
        for group in node.blocks:
            self._release(group)
        self._emit(lambda seq: NodeTruncated(seq, node.node_id, 0, None, evicted))

    def reset_prefix_cache(self) -> bool:
        if any(m.req_to_blocks for m in self.coordinator.single_type_managers) or (
            self.host is not None and self.host.reloading
        ):
            # Like prefix caching, never reset under running requests.
            return False
        # The block pool reports every block cleared at once.
        self._reported.clear()
        for node in reversed(self.nodes.values()):
            for group in node.blocks:
                self._release(group)
        self.nodes.clear()
        if self.host is not None:
            self.host.reset()
        self._awaiting_reload.clear()
        self._pending = None
        self._unsettled.clear()
        self._copy_sources.clear()
        self._orphans.clear()
        self._resumed.clear()
        self._attach_point.clear()
        self._own.clear()
        self._waiting.clear()
        self._prompt_end.clear()
        self._alternate.clear()
        self._kind.clear()
        self._lineage.clear()
        self.epoch += 1
        # Ids of dropped states are never handed out again.
        self._origin = secrets.randbits(63)
        self._next_node_id = 1
        self._emit(lambda seq: StoreReset(seq, self.epoch))
        return super().reset_prefix_cache()

    def _count(self, key: str) -> None:
        self._debug_counts[key] = self._debug_counts.get(key, 0) + 1

    def _seal_fallback(self, kind: str, not_published: bool) -> None:
        reason = "not_published" if not_published else self._seal_failure
        # Memory pressure and whole-group alignment are capacity and format
        # limits, not lost states.
        self._fallback(
            f"{kind}_{reason}", expected=reason in ("no_free_blocks", "unaligned")
        )

    def _fallback(self, reason: str, expected: bool = False) -> None:
        """A state the store meant to save could not be saved: a request will
        recompute more than it should. Counted in the session stats, logged
        once per reason, and an error under VLLM_SESSION_STRICT=1 unless it is
        a known limitation (`expected`)."""
        key = f"fallback_{reason}"
        self._count(key)
        if self._debug_counts[key] == 1:
            (logger.info if expected else logger.warning)(
                "Session KV cache could not save a state (%s); requests recompute "
                "instead. Counted in the session stats.",
                reason,
            )
        if self._strict and not expected:
            raise RuntimeError(f"Session KV cache fallback: {reason}")

    def _log_occupancy(self) -> None:
        """Where the block pool goes (debug knob VLLM_SESSION_OCCUPANCY_S)."""
        self._refresh_stats()
        logger.info(
            "Session KV occupancy: free %d, idle states only %d, running %d, "
            "requests %d, nodes %d, %s",
            self.block_pool.get_num_free_blocks(),
            self._idle_blocks,
            self.block_pool.num_gpu_blocks
            - 1
            - self.block_pool.get_num_free_blocks()
            - self._idle_blocks,
            len(next(iter(self.coordinator.single_type_managers)).req_to_blocks),
            len(self.nodes),
            self._debug_counts
            | (
                {f"host_{k}": v for k, v in self.host.stats.items()}
                | {"host_nodes": len(self.host.offloaded)}
                if self.host is not None
                else {}
            ),
        )
        logger.info(
            "Session KV pressure: %s",
            {k: round(v, 3) for k, v in self._pressure.items()},
        )
        logger.info("Session KV idle composition: %s", self._idle_composition())
        steps = self._step_profile.pop("steps", 0)
        if steps:
            logger.info(
                "Session KV steps: %d; per step %s",
                steps,
                {k: round(v / steps, 2) for k, v in sorted(self._step_profile.items())},
            )
        self._step_profile.clear()

    def _idle_composition(self) -> dict[str, int]:
        """Diagnostics: blocks only idle states hold, recurrent-state pages vs
        attention blocks, and idle nodes by kind."""
        managers = self.coordinator.single_type_managers
        blocks = self.block_pool.blocks
        seen: set[int] = set()
        out: Counter[str] = Counter()
        running = {node.node_id for node in self._own.values()}
        for node in self.nodes.values():
            kind = self._kind.get(node.node_id, "other")
            if node.node_id not in running:
                out[f"nodes_{kind}"] += 1
            for manager, group in zip(managers, node.blocks):
                state = self._stateful(manager) or self._is_ring(manager)
                for b in group:
                    if (
                        b.is_null
                        or b.block_id in seen
                        or self._held[b.block_id] != blocks[b.block_id].ref_cnt
                    ):
                        continue
                    seen.add(b.block_id)
                    out["idle_state_pages" if state else "idle_attn_blocks"] += 1
                    out[f"idle_blocks_{kind}"] += 1
        return dict(out)

    def _refresh_stats(self) -> None:
        """One pass over the held blocks and the recently used nodes, for
        usage and session pressure."""
        self._stats_at = time.monotonic()
        blocks = self.block_pool.blocks
        self._idle_blocks = sum(
            held == blocks[block_id].ref_cnt for block_id, held in self._held.items()
        )
        stale = -math.inf if self._horizon is None else self._clock() - self._horizon
        live_states = 0
        for node in reversed(self.nodes.values()):
            if self._touched.get(node.node_id, 0.0) <= stale:
                break
            live_states += 1
        total = self.block_pool.num_gpu_blocks - 1
        used = total - self.block_pool.get_num_free_blocks() - self._idle_blocks
        self._usage = max(0.0, used / total) if total > 0 else 0.0
        outcomes = self._resume_outcomes
        self._pressure = {
            "live_states": live_states,
            "idle_states": self._idle_blocks / total if total > 0 else 0.0,
            "lost_state_rate": (
                outcomes[True] / outcomes.total() if outcomes.total() else 0.0
            ),
            "inactive_after_s": self._horizon or 0.0,
        }

    def session_pressure(self) -> dict[str, float]:
        """What an agentic or RL client can steer concurrency by: idle states
        used within the learned inactivity horizon (all of them until one is
        learned), the share of the pool idle states hold (running requests'
        share is the KV cache usage), and the share of recent session turns
        that came back to an evicted state (refreshed every few seconds)."""
        if time.monotonic() - self._stats_at >= _STATS_INTERVAL_S:
            self._refresh_stats()
        return self._pressure

    @property
    def usage(self) -> float:
        """Share of the pool running requests hold. Blocks only idle states
        hold count as free, as prefix caching counts its cached blocks: they
        go to whatever needs them (refreshed every few seconds: counting
        scans every held block)."""
        if time.monotonic() - self._stats_at >= _STATS_INTERVAL_S:
            self._refresh_stats()
        return self._usage

    def snapshot_state(self, node_id: NodeId) -> str:
        """The lifecycle state of a snapshot, from the store's tables (see
        docs/design/session_kv_cache.md): writing, prompt_end (a running
        request's prompt-end state), attached (a running request resumed it),
        reserved (a queued request will), superseded (demoted, unused since),
        idle, offloaded (only on the host tier) or gone."""
        if node_id not in self.nodes:
            if self.host is not None and node_id in self.host.offloaded:
                return "offloaded"
            return "gone"
        if any(n.node_id == node_id for n in self._own.values()):
            return "writing"
        if node_id in self._prompt_end.values():
            return "prompt_end"
        if any(n.node_id == node_id for n, _ in self._resumed.values()):
            return "attached"
        if node_id in self._waiting.values():
            return "reserved"
        if node_id in self._demoted:
            return "superseded"
        return "idle"

    def session_stats(self) -> dict[str, int]:
        held = {b.block_id for n in self.nodes.values() for g in n.blocks for b in g}
        return {
            "nodes": len(self.nodes),
            "node_blocks": len(held),
            "attached_requests": self.num_attached_requests,
            "attached_tokens": self.num_attached_tokens,
            "stale_bindings": self.num_stale_bindings,
            "evicted_blocks": self.num_evicted_blocks,
            **(
                {f"host_{k}": v for k, v in self.host.stats.items()}
                | {"host_nodes": len(self.host.offloaded)}
                if self.host is not None
                else {}
            ),
            **self._debug_counts,
        }
