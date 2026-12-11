# [RFC] Snapshot: one content-addressed id for KV cache reuse across router, engine and Mooncake

## Summary

Make the **resumable prefix** ("snapshot") the unit of KV cache reuse and eviction, and give it one **content-addressed id** that the router, the vLLM engine and Mooncake each compute the same way.

- A **snapshot** is the cached state of prefix `[0, m)`: its KV, plus (for hybrid models) the Mamba state at `m`. It is reused and evicted as a whole, so a live snapshot (not a tombstone) means all of `[0, m)` can be reused.
- **snapshot id(m)** = namespace + chained block hash of the tokens before `m`. Same prefix ⇒ same id, with no coordination or allocator.
- The only thing that crosses layers is this id (plus the position `m`).
- Routers learn what each instance holds from **snapshot events**, not per-block KV events: one event per snapshot, enough for KV-aware routing.
- So **before dispatch the router knows, per instance, both hits**: the HBM hit (snapshot events / dispatch table) and the Mooncake hit (one match RPC on the same ids), so uncached tokens `u = L − max(m_hbm, m_remote)`. This is a routing estimate; the engine still verifies and reports the actual `hit {hbm, remote}`.

This RFC asks for agreement on the **engine-facing contract** (PR #45). Everything else (connector, router, HBM mode) builds on it and can land independently.

## Motivation

### A. Matching
- **A1:** each KV group manager (full attention, sliding window, Mamba) has its own match logic; hit lengths are reconciled afterwards, and groups can evict independently and fall out of sync.
- **A2:** a hot session's next turn still matches from block 0.

### B. Per-block state
- **B1: lookups are slow.** Mooncake checks `(L/B) × G × S` keys per lookup (block × KV group × rank). Router-side p50, 4096 blocks per PP rank (256 tokens each), cross host: **per-key 20.54 ms vs snapshot 0.774 ms** (0.447 ms same host). Master handler alone: **15,084 µs vs 20 µs (~750×)**. For snapshot, the handler is ≤ 2.7% of the call; the rest is RPC + network.
- **B2: dead KV in hybrid models.** The Mamba manager frees σ when prefill ends; the full-attention manager frees KV when the request ends. Both go into one free queue ordered only by free time, so σ is evicted first, and its KV stays in HBM even though no request can resume from it. On GLM-5.3-Flash TP4 (AgentX, 900 s), C = 80: **883 → 1596 tok/s (+81%)** and prefix hit rate **68.9% → 83.5%** once dead KV is removed; DP4, C = 128: 842 → 1029 tok/s (+22%).

## Proposal

### Snapshot
- Positions `m = g, 2g, 3g, …` where `g` is the snapshot spacing in tokens (GLM: 2176). Full attention: every block can resume.
- Each snapshot stores only the new blocks from its parent to `m`, plus the Mamba state at `m` (hybrid). Shared prefixes are stored once.
- **Snapshot-level eviction**, leaves only: the prefix shrinks from the tail, never leaving a hole. When a victim has children (hybrid), only its Mamba state is dropped. An evicted snapshot leaves a tombstone `{id → parent}` so stale hints can walk back.

### Snapshot id
`snapshot_id(m) = namespace + "/" + h(last block before m)`, where `h_k = H(h_{k-1}, block_k)` is the block hash vLLM already computes for prefix caching, and namespace = model + KV layout. Ships with test vectors so any router or language can verify its implementation.

### Matching
The match is the longest candidate id found in the table:
- **Hybrid:** scan top-down, stop at the first hit. Cost `(top − M)/g + 1`.
- **Full attention:** binary search (the resumable set is contiguous from 0).
- One RPC, independent of G and S.

What a hint saves: the hashes sent (3 vs 91 for GLM 200k), routing, and the full-attention search range. It does **not** reduce hybrid probe count.

## Interface contract (PR #45)

> Field names below follow the design doc; #45 is authoritative and one naming question is open (see Open questions).

1. **Pure function** `snapshot_candidates(token_ids, layout, …) -> [(m, snapshot_id)]` + test vectors.
2. **`GET /snapshot/layout`** → `namespace, granularity, hash_block_size, hash_algo, none_hash, lookahead, resume ("state" | "kv_prefix"), epoch`. Routers fetch it at startup and when `epoch` changes.
3. **Hint in / report out** via `kv_transfer_params`:
   ```jsonc
   // request
   "kv_transfer_params": { "snapshot_hint": { "position": 6528, "epoch": 17 } }
   // response
   "kv_transfer_params": { "snapshot": {
       "deepest": { "position": 8704, "snapshot_id": "…" },
       "hit": { "hbm": 6528, "remote": 6528 } } }
   ```
   The hint only decides where the search starts; the engine validates it (multiple of `g`, ≤ top) and its own result wins. `deepest` is the snapshot this request will commit (async), used as the next turn's hint. `hit` lets routers calibrate.
4. **Epoch:** changes on restart / failover; routers drop state for that instance.

Minimum to plug in any router: this contract. Without a router the engine still works, just with no hint.

## Components

| PR | What | Status |
|---|---|---|
| [#45](https://github.com/Pb314314/vllm/pull/45) snap/api | ids, `/snapshot/layout`, hint in / report out, epoch | Ready; no blocking issues. 820 CPU tests + GPU checks on two small models |
| [Mooncake#1](https://github.com/Pb314314/Mooncake/pull/1) | master snapshot table: refcount, snapshot-level LRU, tombstones, match (one RPC), commit | Ready; 3 review rounds, 3 bugs fixed with tests |
| [#44](https://github.com/Pb314314/vllm/pull/44) connector snapshot mode (on #45) | chain commit after every rank has stored; match + lease; fetch only `[m_hbm, m_remote)` | Ready; 711 unit + 5 real-master tests, e2e hint 7/7, P/D passes |
| [#46](https://github.com/Pb314314/vllm/pull/46) snap/router (on #45) | dispatch table (`snapshot id → instance, m`, written on dispatch and from each response's deepest snapshot) + advisor + reference proxy → HBM-KV-aware routing | Ready; 71 unit + real-master tests, two-instance routing on GPU |
| [#47](https://github.com/Pb314314/vllm/pull/47) snap/hbm (on #45) | HBM snapshot table + snapshot-level LRU (removes dead KV) | In review (round 4), then GPU checks |

Requirement today: `--prefix-caching-hash-algo sha256_cbor`, so router and engine hash the same way (a mismatch returns 409).

## Compatibility and failure modes
- Opt-in (`kv_connector_extra_config: {"enable_snapshot": true}`); off = today's behaviour.
- No router, or router call fails (timeout / 404 / 409): fall back to full search / today's estimate. Correctness never depends on the router.
- Stale or unknown hint: ignored or walked back via tombstones; result still comes from the engine's own search.
- Known gaps: `u` can be under-estimated for 3–9 s after a master failover, or if a snapshot is evicted between match and load.
- Risk to fix: if only hashes after the hint are sent and the chain is broken, the master cannot search below the hint → `m` too small. Rule: send one hash per `g` (~91 for 200k tokens, ~3 KB).

## Alternatives considered
- **Per-key lookups (today):** cost grows with `L/B × G × S`; the router cannot build the keys.
- **Keep APC in the engine, snapshots only in Mooncake:** simpler, but leaves dead KV in HBM (B2).
- **Per-block KV events for router views:** not needed. Snapshot events replace them (see below): fewer, and they say where an instance can resume, which block events cannot for hybrid models.

## Rollout
1. Agree on the #45 contract (this RFC).
2. Land Mooncake#1 + #44: vLLM ↔ Mooncake on snapshots.
3. #46 reference router; SMG integrates first, then a shared library for other routers (llm-d, Dynamo, custom).
4. #47 HBM snapshot mode.
5. Snapshot events from engines replace the inferred dispatch table.
6. Validation: same-node A/B, correctness eval, shadow mode in production (HY4) before routing on `u`.

Suggested review order: #45 → Mooncake#1 → #44 → #46.

## Snapshot events instead of KV events

With snapshots, routers do not need per-block KV events. Engines publish **snapshot events** instead:

```
{instance_id, epoch, seq, kind: add | remove | clear, id, parent, position}
```

- **They express the layout directly.** `id` + `parent` + `position` is the instance's snapshot tree. Together with `/snapshot/layout` (namespace, `g`, hash algorithm), a router knows exactly which prefixes an instance can resume, with no per-group reconstruction. A live snapshot means all of `[0, m)` is reusable: every KV group, every rank, plus the Mamba state for hybrid models.
- **They are correct for hybrid models.** Block events say which KV blocks exist, not where the engine can resume: a router would have to intersect groups and still could not see the Mamba state. A snapshot event is a resume point by definition.
- **They are fewer.** One event per snapshot (every `g` tokens; about 91 for 200k tokens with GLM) instead of one per block per KV group.
- **They use the same id as matching.** The router computes candidate ids from the tokens and looks them up in the event-fed table; there is no second key scheme.

What this gives the router:
- **KV-aware routing** on a global view of which snapshots every instance holds in HBM, shareable across router replicas and not misled by evictions;
- spreading hot shared prefixes (such as a common system prompt) across instances;
- trading cache depth against load (deepest hit vs. second deepest vs. a fetch from Mooncake);
- later, prefetching the missing range from Mooncake to the chosen instance.

Status: in #46 the dispatch table is still **inferred** from what the router dispatched and the deepest snapshot each response reports (LRU / TTL, dropped on epoch change). Engine-side evictions are invisible to it, so entries can go stale; correctness is unaffected because the engine verifies every hint. Snapshot events replace this inference. They are the next step after #45 and not part of its minimum contract.

## Open questions
1. **#45 field names:** keep the new HTTP names, or rename to main's `PrefixHashConfig` names (e.g. `num_lookahead_tokens`)?
2. **#44 stale-epoch hint:** it is still sent to Mooncake; report `hint_used = ignored`, or Mooncake's verdict?
3. **#46 hybrid shared prefixes:** full attention records every grid position; hybrid records only reported positions (the engine can resume only where it saved a state). Right rule?
4. **Mooncake#1:** fold the PutStart fix into #1, or a separate PR?
5. Is there an official vLLM router project where the reference dispatch table should live?
6. Not yet tested: several prefill instances sharing one remote Mooncake pool (the production setup).
