# Prefix Snapshots for Routers

A snapshot is a prompt prefix that the engine can resume from without recomputing it. Each snapshot has a content-addressed id, so a router can compute the ids of a prompt's snapshots itself. Snapshots build on [automatic prefix caching](automatic_prefix_caching.md) and on KV connectors.

They are not related to [initialized snapshots](initialized_snapshots.md).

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

The server returns 404 when the engine has no snapshots: prefix caching is off and no KV connector is configured, no KV cache group is prefix cacheable (e.g. attention-free models), or the hash algorithm is not cryptographic (`xxhash`, `xxhash_cbor`), whose `none_hash` must stay secret. The Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) does not serve this endpoint yet. With data parallelism behind one API server, the endpoint reports the first engine's epoch; each engine has its own.

## Snapshot ids

The snapshot at position `m` has the id `{namespace}/{hex}`, where `hex` is the prompt block hash that ends at token `m`: hash number `m / hash_block_size`, counting from 1. Block hashes are chained, so the id covers every token before `m`. The candidates of a prompt of `n` tokens are `m = g, 2g, ...` up to `top = floor((n - max(1, lookahead)) / g) * g`: the engine always computes at least the last prompt token, and a block is hashed only once its lookahead tokens exist. With `lookahead > 0`, the id at `m` therefore also covers tokens `m` to `m + lookahead - 1`.

The block hashes also cover LoRA adapters, `cache_salt` and multimodal inputs. The shared test vectors in `rust/src/engine-core-client/src/tests/prompt_block_hash_vectors.json` pin both the block hashes and the snapshot ids.
