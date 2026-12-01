# Session KV Cache

`--session-cache` is an experimental alternative to [automatic prefix caching](prefix_caching.md).
Instead of naming every KV block by a hash of its content and searching the hash table for
the longest cached prefix, the engine keeps KV in *states* that requests publish, and an
upper-layer *index* tells each request which states share its content. The two modes
coexist; one engine instance uses one of them, and prefix caching stays the default.

## Components

```text
 request ──► SessionIndex ──lookup──► SessionKVCacheManager (store) ──► block tables
                 ▲                                   │
                 └────────── seq-numbered events ◄───┘
```

- **Index** (`vllm/v1/session/index.py`): a token radix tree over everything the store
  has published. For each request it returns a `SessionLookup`: up to four candidate
  `(snapshot_id, length)` pairs, longest first, the longest content match (`match_length`), the
  epoch, and the index's last applied event `seq`. It also tracks sessions (a sequence of
  turns that extend each other) for bookkeeping; clients may pass `session_id` as a hint but
  never need to.
- **Store** (`vllm/v1/core/session_kv_cache_manager.py`): owns physical KV as a set of
  independent *snapshots*, one per saved state. A snapshot holds, per KV cache group, every block a
  request needs to resume it, from position 0 to its `end`. Snapshots share blocks only by
  reference count, never by structure, so any snapshot can be evicted without affecting another.
  The store never hashes or compares tokens: it trusts the index for content and enforces
  only ownership and resumability.
- **Protocol** (`vllm/v1/session/protocol.py`): plain, serializable messages so the index
  can later move out of the engine process. Store → index events: `SnapshotPublished` (a new
  state with its whole token path), `SnapshotExtended` (also seals a hybrid snapshot with its commit
  points), `SnapshotTruncated`, `RequestFinished`, `StoreReset`. In the index's radix tree
  every state owns all vertices on its path, so removing one state never removes the content
  another still holds.

## Lifecycle of a request

1. **Lookup** (engine `add_request`): the index matches the prompt and attaches a lookup.
2. **Attach** (`get_computed_blocks`): the store repeats the lookup if anything was published since
   the last one, then takes the first candidate it can still resume from. The block table is
   the snapshot's own block list, cut to the resume position.
3. **Publish** (`allocate_slots`): each scheduled prompt chunk is published in the request's
   own snapshot, which it extends chunk by chunk, so other requests can share the prompt from
   the step that computes it (every attention layer writes a step's KV before reading it).
4. **Finish** (`free`): the request publishes up to its computed tokens and reports the snapshot
   that its session continues from.

## Resume rules

| Model | Where a request can resume | Why |
| --- | --- | --- |
| Attention only | Any block boundary inside the matched content | Recomputing the rest of the block is cheaper than copying it. |
| Hybrid (Mamba / GDN) or sliding window | Exactly at a snapshot's commit point | A recurrent state exists only for the position it was saved at. The boundary attention block and the state are copied (copy-on-write) so snapshots never change after sealing. |
| With EAGLE-style drafting (attention only) | The drafter's lookahead (`num_hash_lookahead_tokens`, 0 for DSpark) before the shared content ends | Draft KV at a position also reflects the next tokens. A mismatch would only lower draft acceptance. |

Hybrid snapshots are published as *content-only* while the request runs (matchable, not
resumable) and become resumable when *sealed* with a recurrent state at their end:

- where the request stops (its own state), or
- at a **divergence checkpoint**: when the index reports that a request shares at least
  an attention block (at most 256 tokens) more content with some state than it can resume from, the store returns that
  position as `shared_prefix_boundary`, the scheduler ends a prefill chunk there, and on the
  next step the store copies the state into a new snapshot before the request advances it in
  place. Conversations that share a system prompt therefore resume after the second one.
- Under speculative decoding the state after the last verified token lives in a
  speculative block chosen by acceptance, so a hybrid request saves a copy where its prefill
  ends instead of where it stops.

A checkpoint is not resumable in the step that fills it: the worker applies a step's block
copies as one gather-then-scatter, so chained copies in one step would read stale data.

## Why the index matches tokens, not block hashes

Hybrid states resume only at the exact position they were saved at: where a request
stopped, or where two conversations diverge. Neither is usually a block boundary. A token
radix tree returns the exact length a request shares with each state, so the index can:

- hand the store a request that matches a state saved at position 1037 (64 full blocks of
  16 tokens and 13 more);
- report where two conversations diverge, so the scheduler can stop and save a state
  exactly there.

Block hashes match only whole blocks. They would need a separate path for the partial last
block, as prefix caching does with its partial-tail hashes, and a token comparison to find
divergence points. Lookup speed is not the reason: both are cheap at this scale.

Hashes are content addresses that every process computes the same way, which suits
cross-instance indexes, routers and shared stores such as Mooncake. If those need them,
the store can compute block hashes at that boundary, for example when exporting a state.
Matching inside the engine stays exact. The store never sees how the index matches:
lookups carry only `(state, length)`, so the index's matching structure can change without touching
the store or the scheduler.

## State identity

A snapshot id is `SnapshotId(instance_id, serial)`: `instance_id` is a random id of the
store instance, drawn again whenever a store starts or resets, and `serial` counts
snapshots within it. Snapshots only grow at their end or shrink, so a
snapshot id with a length always names the same tokens, and an id is never reused by another
engine, after a restart, or after a reset. A reference that went stale (the state was
evicted, or belongs to another engine) can therefore only fail to resolve; it can never
resolve to different content. This is what lets lookups, events and future KV connectors
or routers refer to states across processes without agreeing on content hashes. Events and
lookups are plain data and round-trip through msgpack.

## Invariants

1. A request reads only KV computed from its own token prefix (index matches content; the
   store resumes only at block boundaries or commit points of the candidate snapshot).
2. A sealed snapshot never changes; only its own running request extends an unsealed snapshot, and
   only while it is still writing that snapshot's last block.
3. Every block a snapshot holds carries one reference for that snapshot; a block is free exactly when
   neither a snapshot nor a request holds it.
4. The index mirrors the store: it applies every event in `seq` order, and a lookup older
   than the store's last publication is repeated before use; a lookup from an older
   epoch (after a cache reset) is ignored.
5. Eviction frees only blocks of idle states, and only when that lets the allocation fit.

## Eviction

When an allocation does not fit, the store counts every block that only idle snapshots hold. A
running request holds its own blocks, so only the snapshot it is attaching and the snapshots running
requests write are protected. If that covers the deficit, it frees the least recently used
idle snapshots:

- In attention-only models, it trims their exclusive tails block by block, in every group
  back to the same resume position, like prefix caching's block LRU.
- In other models it removes them whole.

In attention-only models, a request that resumed a state at its last block boundary holds
every position that state can be resumed at, with the same blocks. Once the request
finishes and its session moves on, the earlier state is dropped. A conversation therefore
keeps one state per branch, not one per turn. Hybrid states are kept: each holds the only
saved state at its position.

Admission under memory pressure acts only while sessions keep coming back to states eviction
removed (over 5% of recent session turns, until under 1%; the index keeps the paths of
evicted idle sessions' states, without KV, to recognize them), or once the client releases
the sessions it ends, which tells which idle states are still live. Traffic that does not
thrash is admitted as with prefix caching. Two rules then apply:

- A request that starts a new session waits in the queue, while later turns of live sessions
  behind it go ahead, unless free blocks and blocks only inactive sessions' states hold
  cover its prompt and leave 90% of the pool to live sessions and running requests. A state
  is inactive once idle for twice the 95th percentile of the gaps after which sessions came
  back. This keeps the live working set in memory; new sessions' first turns queue instead.
- While other requests run, a request that starts may not evict idle states below 70% of
  the pool; it waits for the running requests. This covers running requests whose
  speculative state alone overflows the pool.

Removing a snapshot frees only the blocks no other snapshot holds. An earlier state of a
conversation therefore frees its saved recurrent state, while later states keep resuming the
conversation. The state a queued request will resume goes last, after every other idle
state; a preempted request's chunks are not protected, matching prefix caching.

## Releasing ended sessions

A caller that knows a session has ended (an RL trajectory, a deleted conversation) can free
it at once instead of waiting for eviction: `AsyncLLM.release_sessions(session_ids)`, or
`POST /release_sessions` with `{"session_ids": [...]}` on a server in development mode
(`VLLM_SERVER_DEV_MODE=1`), takes the client `session_id`s the requests carried (the
`X-Session-ID` header). The index returns the states those sessions published and forgets
the sessions. The store removes their own turns' states at once, or once the running request
writing one stops; a hybrid session's checkpoints (system prompts, divergences) and blocks
other states share stay for the sessions that use them. Requests without a `session_id` are
freed only by eviction. A stable public API is not defined yet.

## Shared prefixes on hybrid models

A hybrid state resumes only where it was saved, so a prefix that two requests share but that
no request stopped at (a system prompt) is not resumable by itself. Three mechanisms cover it:

- The chat renderer (every chat-style API: chat completions, Responses, Anthropic messages,
  `LLM.chat`) marks where the leading system and developer messages end. The engine saves a
  state there the first time it sees that system prompt, so the second request resumes all of
  it.
- A prefill of a prefix no state holds saves states at block-aligned chunk ends and at the
  last block boundary in the prompt, as prefix caching does, for raw token prompts. Each
  costs a prefill stop, so the store keeps making them only while other requests resume from
  them.
- A request that diverges from a published path saves a state at the divergence, so later
  requests resume exactly there.

## Inputs

Multimodal items and prompt embeddings are matched by content: inside an item, the index
uses a key of the item's content hash and offset instead of the placeholder token, and a
prompt-embedding row is keyed by a hash of the row. Resume points never fall inside a
multimodal item. LoRA adapters and cache salts partition the index, so states are never
shared across adapters.

## Speculative decoding

A hybrid request under speculative decoding keeps its final state: the store rebuilds it from
the speculative block that the position it stopped at selects, as the next speculative step
would read it. Under async scheduling this works when the step before the in-flight one
accepted all its drafts; otherwise the request falls back to the state saved where its prefill
ended.

## Diagnostics

`VLLM_SESSION_STRICT=1` turns every state the store failed to save, other than for memory
pressure or a format limit, into an error. Otherwise each reason is logged once and counted in
the session stats printed at shutdown. `VLLM_SESSION_OCCUPANCY_S=<seconds>` logs where the
block pool goes (free, idle states, running requests) at that interval. KV cache usage
(metrics, scheduling, DP load balancing) counts only what running requests hold, as with
prefix caching, whose cached blocks count as free. Three gauges report session pressure, for
clients that steer their own concurrency (RL rollouts, agent runners):
`vllm:session_live_states` (idle states used within the learned inactivity horizon),
`vllm:session_idle_states_perc` (the share of the pool only idle states hold; running
requests' share is `vllm:kv_cache_usage_perc`) and `vllm:session_lost_state_rate` (recent session turns that came back to a
state eviction had removed).

## Group kinds

| Group | What a snapshot holds |
| --- | --- |
| Full attention, MLA, indexer caches | Blocks by token position. Compressed caches (`tokens_per_state > 1`) complete a state only at multiples of the ratio; unless a ring buffer holds the open group, hybrid commit points are multiples of every ratio. |
| Sliding window | References to the window's blocks before each commit point (null elsewhere). Like Mamba state, a window moves on as a request computes, so models with sliding windows resume at commit points; unlike Mamba it is written by position, so no copy is needed. |
| Mamba / GDN / KDA | One state block per commit point. |
| Ring buffers (the open group of a compressed cache) | In models that resume at commit points: a copy of the ring at each commit point, like Mamba state, so commit points need no compression alignment. In attention-only models: nothing, since block-aligned resumes find the ring empty. |
| Windows rebuilt by bounded replay | Nothing: per-request scratch, as with prefix caching. |

## Not supported yet

KV connectors with hybrid (recurrent-state) models (attention-only models work with P/D,
offloading and Mooncake), streaming input, and encoder-decoder models.

KV cache events are reported for attention groups' full blocks under prefix caching's block
hashes, so KV-aware routers work unchanged: a block is stored when a state first holds it and
removed when none does. Recurrent state is not reported. Unsupported configurations fail at startup; unsupported requests are
rejected.
