# Prefix Snapshots for Routers

A snapshot is a prompt prefix that the engine can resume from without recomputing it. Each snapshot has a content-addressed id, so a router can compute the ids of a prompt's snapshots itself, send the engine a hint about where the last turn ended, and read back how much of the prompt the engine actually reused. Snapshots build on [automatic prefix caching](automatic_prefix_caching.md) and on KV connectors. Nothing changes for requests that do not ask for them.

They are not related to [initialized snapshots](initialized_snapshots.md).

[Routing by Prefix Snapshots](prefix_snapshot_router.md) describes the router side: a dispatch table, instance scoring and a reference proxy.

## Layout: `GET /snapshot/layout`

```console
$ curl http://localhost:8000/snapshot/layout
{
  "namespace": "vllm-5f1c0d2a9e8b7c6d5e4f3a2b",
  "granularity": 16,
  "hash_block_size": 16,
  "hash_algo": "sha256",
  "none_hash": "066b1e8987e027138e98701c46128929378935f9b6cd1549105ae6b4f0d71198",
  "lookahead": 0,
  "resume": "kv_prefix",
  "epoch": 1765456789012
}
```

| Field | Meaning |
| --- | --- |
| `namespace` | Prefix of every snapshot id. It changes with the model, its revision, quantization and dtype, the tensor, pipeline and context parallel sizes, the KV cache groups and the hash parameters. It takes `--model` as given, so the same weights loaded from two paths get two namespaces, and it does not cover every setting that changes the KV (e.g. `--hf-overrides`): run the engines a router groups by namespace with the same settings. |
| `granularity` | `g`: snapshots sit at multiples of `g` tokens, where prefix-cache hits land. |
| `hash_block_size`, `hash_algo`, `none_hash` | What a router needs to reproduce the engine's prompt block hashes: tokens per hash, the `--prefix-caching-hash-algo`, and the parent hash of the first block, in hex. A router that is not written in Python needs `sha256_cbor`: `sha256` hashes Python pickles. |
| `lookahead` | Tokens after each hashed block that its hash also covers (MTP drafters). |
| `resume` | `kv_prefix`: the engine can resume at every multiple of `g` its cached KV covers, so the cached positions are contiguous from 0. `state`: hybrid models resume only where a recurrent state is saved, so cached positions can have gaps. |
| `epoch` | Changes when the engine drops its cached prefixes: at startup, on every prefix-cache reset (also one that fails because requests are running, as a failed reset can clear part of the cache), and when sleeping at level 1 or 2. Compare for equality only. |

The server returns 404 when the engine has no snapshots: prefix caching is off and no KV connector is configured, no KV cache group is prefix cacheable (e.g. attention-free models), or the hash algorithm is not cryptographic (`xxhash`, `xxhash_cbor`), whose `none_hash` must stay secret. The Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) does not serve this endpoint yet; hints and reports pass through it. With data parallelism behind one API server, the endpoint reports the first engine's epoch; each engine has its own, and responses carry the epoch of the engine that served them.

## Snapshot ids

The snapshot at position `m` has the id `{namespace}/{hex}`, where `hex` is the prompt block hash that ends at token `m`: hash number `m / hash_block_size`, counting from 1. Block hashes are chained, so the id covers every token before `m`. The candidates of a prompt of `n` tokens are `m = g, 2g, ...` up to `top = floor((n - max(1, lookahead)) / g) * g`: the engine always computes at least the last prompt token, and a block is hashed only once its lookahead tokens exist. With `lookahead > 0`, the id at `m` therefore also covers tokens `m` to `m + lookahead - 1`.

The block hashes also cover LoRA adapters, `cache_salt` and multimodal inputs. The shared test vectors in `rust/src/engine-core-client/src/tests/prompt_block_hash_vectors.json` pin both the block hashes and the snapshot ids.

## Hint in, report out

A request opts in by sending `snapshot_hint` in `kv_transfer_params`:

```json
{"kv_transfer_params": {"snapshot_hint": {"position": 2048, "epoch": 1765456789012}}}
```

`position` is where the router expects the deepest snapshot of this prompt to be, usually the `deepest.position` of the previous turn; `0` asks for the report without a hint. `epoch` is optional. A hint is ignored, never rejected, unless its position is a multiple of `granularity` in `(0, top]` and its epoch, if given, equals the engine's.

The final response (the last chunk when streaming) then carries `kv_transfer_params.snapshot`:

```json
{
  "snapshot": {
    "deepest": {"position": 2048, "snapshot_id": "vllm-5f1c.../9a3e..."},
    "hit": {"hbm": 2048, "remote": 0, "hint_used": "resolved"},
    "epoch": 1765456789012
  }
}
```

| Field | Meaning |
| --- | --- |
| `deepest` | The deepest snapshot of this request the engine keeps cached when it finishes, including generated tokens. Position 0 and an empty id if none. Treat it as a hint: it can be evicted at any time. |
| `hit.hbm` | Prompt tokens found in this engine's prefix cache when the request was first scheduled. |
| `hit.remote` | Prompt tokens a KV connector loaded on top of `hit.hbm`. |
| `hit.hint_used` | `resolved`: the request resumed exactly at the hint. `deeper`: past it. `fallback`: before it, because the hinted snapshot is gone, the request may not read that far into the prefix cache (prompt logprobs, `skip_reading_prefix_cache`), or it finished before it was scheduled. `ignored`: the hint was invalid. Empty when the request sent position 0. A KV connector may also report `walked`. |
| `epoch` | The engine's epoch when the request finished. |

`hint_used` is the verdict of the layer the request resumed from:

| Request | `hint_used` |
| --- | --- |
| No KV connector loaded tokens (`hit.remote` is 0, always the case without a connector), default `--prefix-caching-mode block` | The comparison of `hbm + remote` with the hint in the table above. |
| No KV connector loaded tokens, [`--prefix-caching-mode snapshot`](automatic_prefix_caching.md#snapshot-mode) | The outcome of the prefix-cache lookup, which probes the hint first, in the Mooncake master's vocabulary: `resolved`: the hinted snapshot is cached. `walked`: it lost its state (hybrid models) and the lookup went back to its nearest ancestor with a state. `deeper`: a deeper snapshot than the resolved or walked one was found, which after a walk can still be short of the hint. `fallback`: neither, so the whole prompt was searched; for hybrid models the hit can then lie past the hint. |
| A KV connector loaded tokens (`hit.remote` > 0) | The connector's verdict if it returns its own report (`MooncakeStoreConnector` with snapshots: the Mooncake master's, same vocabulary); otherwise the comparison above. |

The prefix cache keeps no record of evicted snapshots, so a hinted snapshot that was evicted whole is `fallback` in snapshot mode, where the Mooncake master, which keeps tombstones, reports `walked` or `deeper`. Both resume at the same position.

Without a KV connector, this is the only key in the response's `kv_transfer_params`. With one, the report sits next to the connector's own keys. In disaggregated prefill, send the hint to the prefill instance: its response carries the report, which the proxy must pass back to the router, since the decode instance gets no hint and returns none. A KV connector can return its own `snapshot` report, which replaces this one, as the [Mooncake store connector](mooncake_store_connector_usage.md#snapshot-mode) does in snapshot mode: a request that loaded tokens from the store reports the store's `hint_used`, also for a hint whose epoch is stale, since the epoch covers only this engine's prefix cache. For the same reason, a prefix-cache reset leaves a connector's snapshots in place unless it also resets the external cache. For a streaming-input session, the hint and the hits are those of the first chunk.
