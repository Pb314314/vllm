# Prefix Snapshots for Routers

A router that sends a request to the instance that already holds most of its prompt saves prefill, and a KV store shared by several instances needs a name for each prompt prefix it keeps. vLLM lets both compute the engine's own names for prompt prefixes from the request's token ids and the hash function. They do not need to know the model architecture.

A snapshot is a prompt prefix the engine can resume from without recomputing it. Its key is the prompt's block hash at that position, so the engine, a router and a store name the same prefix the same way. Snapshots build on [automatic prefix caching](automatic_prefix_caching.md) and on KV connectors. They are not related to [initialized snapshots](initialized_snapshots.md).

1. Read the hash parameters and the namespace from `GET /inference/v1/snapshot/layout`, once per engine.
2. Compute the request's block hashes from its `/render` output.
3. To know what each instance holds, pull its resumable keys from `GET /inference/v1/snapshot/keys` (section 4).

## 1. Hash parameters: `GET /inference/v1/snapshot/layout`

```console
$ curl -H "Authorization: Bearer $VLLM_API_KEY" \
    http://localhost:8000/inference/v1/snapshot/layout
{
  "namespace": "vllm-5f1c0d2a9e8b7c6d5e4f3a2b",
  "hash_block_size": 16,
  "hash_algo": "sha256",
  "none_hash": "066b1e8987e027138e98701c46128929378935f9b6cd1549105ae6b4f0d71198",
  "lookahead": 0,
  "enable_tower_connector_lora": false
}
```

| Field | Meaning |
| --- | --- |
| `hash_block_size`, `hash_algo`, `none_hash`, `lookahead` | What a router needs to reproduce the engine's prompt block hashes: tokens per hash, the `--prefix-caching-hash-algo`, the parent hash of the first block (hex), and the tokens after each block that its hash also covers (MTP drafters). |
| `enable_tower_connector_lora` | With `--enable-tower-connector-lora`, multimodal items hash with a LoRA prefix, so the router must know it. |
| `namespace` | Changes with the model, its revision, quantization and dtype, the parallel sizes, the KV cache groups and the hash parameters. Engines with equal namespaces name the same prefix with the same key. It takes `--model` as given and does not cover every setting that changes the KV (e.g. `--hf-overrides`), so run the engines a router groups by namespace with the same settings. |

It is served next to `/inference/v1/generate`: with `--enable-scale-out` (or `--tokens-only`), behind `--api-key`. With `sha256` and `sha256_cbor`, `none_hash` is a public constant unless the operator sets a private `PYTHONHASHSEED`; then the layout also publishes the `none_hash` derived from it. The server returns 404 when the engine has no snapshots: prefix caching is off and no KV connector is configured, no KV cache group is prefix cacheable, or the hash algorithm is `xxhash` or `xxhash_cbor`, whose `none_hash` must stay secret. The Rust frontend does not serve it yet and answers 501; set `VLLM_USE_RUST_FRONTEND=0` to use the Python frontend.

## 2. Block hashes from a `/render` request

`/v1/chat/completions/render` turns a chat request into token ids and multimodal features without running the model. `prompt_block_hashes` computes the engine's block hashes from that output:

```python
import requests

from vllm.entrypoints.scale_out.token_in_token_out.block_hashes import (
    prompt_block_hashes,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateRequest
from vllm.v1.engine import PrefixHashConfig

auth = {"Authorization": f"Bearer {api_key}"}
layout = requests.get(f"{url}/inference/v1/snapshot/layout", headers=auth).json()
config = PrefixHashConfig(
    hash_algo=layout["hash_algo"],
    hash_block_size=layout["hash_block_size"],
    none_hash=bytes.fromhex(layout["none_hash"]),
    num_lookahead_tokens=layout["lookahead"],
)
rendered = requests.post(f"{url}/v1/chat/completions/render", json=chat).json()
block_hashes = prompt_block_hashes(
    GenerateRequest.model_validate(rendered),
    config,
    enable_tower_connector_lora=layout["enable_tower_connector_lora"],
)
```

It builds the request the frontend would send, passes it through the engine's own transport and runs the engine's own block hasher, so the hashes are the engine's by construction: tokens, `cache_salt`, LoRA, and images, video and audio at any position. The router never runs the tokenizer or the multimodal processor.

- Keep the `features` of the render output as they are. The order of their modality keys decides how items that share an offset are hashed (e.g. a video and its audio track).
- Pass `lora_request` with the adapter the serving path resolves for the request: the one named by `model`, whose path `/v1/models` lists as `root`. `/v1/chat/completions` also applies a `--default-mm-loras` adapter when the messages contain that modality; `/render` followed by generate does not.
- Requests with `content_parts` (media the server expands itself) cannot be hashed outside the engine; the function raises.
- The hashes are for matching only. Never send them to the engine as `EngineCoreRequest.block_hashes`.
- Importing the module loads vLLM's engine code once, at router startup. Per request, the cost grows with the prompt and is mostly encoding the tokens of each block, which the engine also does. A router written in another language hashes natively against the test vectors below.

Routers not written in Python reproduce the same hashes from the shared test vectors in `rust/src/engine-core-client/src/tests/prompt_block_hash_vectors.json`: `cases` for text with LoRA and `cache_salt`, and `mm_cases` for multimodal requests in the render format. Prefer `--prefix-caching-hash-algo sha256_cbor` for such routers: `sha256` hashes Python pickles, whose bytes depend on which equal strings in a block are the same object.

## 3. What a key names, and when it goes stale

The key of the prefix that ends at token `m` (a multiple of `hash_block_size`) is `block_hashes[m // hash_block_size - 1]`. It is chained, so it names every token before `m` plus `cache_salt`, LoRA and multimodal inputs; with `lookahead` `L > 0` it also names tokens `[m, m + L)`. A key is meaningful only within its `namespace`: a router or a store keeps keys of different namespaces apart, e.g. by prefixing them with it.

A key names token content, not weights or cache state. The engine checks every hit against its own cache, so a stale key in a router costs a misrouted request, never a wrong output. A KV store returns whatever KV it holds under a key, so it must not keep KV across a change of weights.

| Event | Namespace and keys | Router | KV store |
| --- | --- | --- | --- |
| Other model, revision, quantization, dtype, parallel sizes, KV cache groups or hash parameters | New namespace | Groups the engine with others of the same namespace | Keys of other namespaces are never matched |
| Restart with the same settings | Same namespace and keys (with a private `PYTHONHASHSEED`, only if the seed is the same; pin `--revision`, or the model may change under the same name) | Keeps its keys | Keeps its KV |
| `reset_prefix_cache` | Unchanged | Predicted hits on that engine may miss until the router refreshes what it knows; `/inference/v1/snapshot/keys` sends the full (empty) set | Kept unless `reset_connector=True` |
| Weights updated in place (RL), or a LoRA adapter reloaded under the same name and path | Unchanged: block hashes do not cover weights, as in [async RL](../training/async_rl.md) | As for `reset_prefix_cache` | Must be cleared (`pause_generation(clear_cache=True)`, or `reset_prefix_cache(reset_connector=True)`), or requests use a `cache_salt` per weight version, which gives new keys |

## 4. What each instance holds: `GET /inference/v1/snapshot/keys`

```console
$ curl -H "Authorization: Bearer $VLLM_API_KEY" \
    "http://localhost:8000/inference/v1/snapshot/keys?since=0:5d41a2c3e8f0b917.1041"
{"0": {"version": "5d41a2c3e8f0b917.1057", "full": false, "added": ["9a3e…", "51c0…"], "removed": ["e77b…"]}}
```

The keys (hex) are those the engine can resume from now. A key leaves the set when the engine can no longer resume there: its KV was evicted, or the engine kept only part of what a resume needs (e.g. a hybrid model's KV without the recurrent state). It returns when a request saves that prefix again. Each engine keeps its own versions and a bounded change log, so `since` names a version per engine: `since=0:<version>,1:<version>`.

| Field | Meaning |
| --- | --- |
| top-level key | The engine's index behind this API server, the value `X-data-parallel-rank` takes (its data-parallel rank minus `--data-parallel-start-rank`). An engine that does not report keys maps to `null`. |
| `version` | An opaque string; send it back for this engine on the next pull. |
| `full` | `true` when the response is the whole set: the engine was not in `since`, or its version is outside the change log, which also happens after `reset_prefix_cache` or an engine restart. Replace the set. Otherwise apply `removed`, then `added`. |
| `added`, `removed` | Keys that became resumable or stopped being resumable after `since`. A key that changed back and forth appears once, with its last state. |

It is served next to `/inference/v1/generate`: with `--enable-scale-out` (or `--tokens-only`), behind `--api-key`. It returns 404 when no engine's prefix cache reports its resumable keys, and, like the layout, with `xxhash` or `xxhash_cbor`. The Rust frontend does not serve it yet and answers 501; set `VLLM_USE_RUST_FRONTEND=0` to use the Python frontend. Pass `since` on every pull after the first: each engine builds a full response on its scheduling loop, so it delays that engine's next step by a time that grows with the number of keys.

Per request, the prefix an instance holds is its deepest prompt key, because keys are chained:

```python
block_size = config.hash_block_size
# A hit is at most n - 1 tokens: the engine computes at least the last token.
ids = [bytes(h).hex() for h in block_hashes][: (num_prompt_tokens - 1) // block_size]
held = next(((i + 1) * block_size for i in reversed(range(len(ids))) if ids[i] in keys), 0)
```

The set is at most one pull interval old, so a key can look held after it left or be missed after it arrived. Both cost a routing decision, never correctness: the engine matches every request against its own cache. With data parallelism behind one API server, the sets are per engine; send `X-data-parallel-rank: <index>` with the request to use an engine's hit.

The keys tell their holder which prompts are cached: with the layout's hash parameters, anyone who can read them can test whether a known prompt is cached. Let only the router reach the `/inference/*` endpoints, and give each tenant its own secret `cache_salt`, so that one tenant's keys cannot be computed without its salt.
