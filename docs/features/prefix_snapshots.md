# Prefix Snapshots for Routers

A router that sends a request to the instance that already holds most of its prompt saves prefill. vLLM lets a router ask, for each request, how many prompt tokens each instance holds in its prefix cache (HBM). The router needs only the request's token ids and the hash function. It does not need to know the model architecture, keep per-session state, or subscribe to KV events.

A snapshot is a prompt prefix the engine can resume from without recomputing it. Its key is the prompt's block hash at that position, so the engine and a router name the same prefix the same way. Snapshots build on [automatic prefix caching](automatic_prefix_caching.md) and on KV connectors. They are not related to [initialized snapshots](initialized_snapshots.md).

## How a router uses them

```text
 vLLM server     GET /inference/v1/             GET /inference/v1/
                   snapshot/layout                 snapshot/keys
                  (once per engine)            (about once a second)
                          |                              |
                          v                              v
 router            hash parameters             resumable keys per instance
                          |                              |
 per request:  /render output                            |
                  -> prompt_block_hashes ----> deepest prompt hash in each set -> HBM tokens per instance
```

1. Read the hash parameters from `GET /inference/v1/snapshot/layout`, once per engine.
2. Compute the request's block hashes from its `/render` output.
3. Keep each instance's set of resumable keys by pulling `GET /inference/v1/snapshot/keys` about once a second, passing `since` after the first pull.
4. Per request, the HBM hit on an instance is the deepest prompt block hash found in its set.

## 1. Hash parameters: `GET /inference/v1/snapshot/layout`

```console
$ curl -H "Authorization: Bearer $VLLM_API_KEY" \
    http://localhost:8000/inference/v1/snapshot/layout
{
  "namespace": "vllm-5f1c0d2a9e8b7c6d5e4f3a2b",
  "granularity": 16,
  "hash_block_size": 16,
  "hash_algo": "sha256",
  "none_hash": "066b1e8987e027138e98701c46128929378935f9b6cd1549105ae6b4f0d71198",
  "lookahead": 0,
  "resume": "kv_prefix",
  "enable_tower_connector_lora": false
}
```

| Field | Meaning |
| --- | --- |
| `hash_block_size`, `hash_algo`, `none_hash`, `lookahead` | What a router needs to reproduce the engine's prompt block hashes: tokens per hash, the `--prefix-caching-hash-algo`, the parent hash of the first block (hex), and the tokens after each block that its hash also covers (MTP drafters). |
| `enable_tower_connector_lora` | With `--enable-tower-connector-lora`, multimodal items hash with a LoRA prefix, so the router must know it. |
| `namespace` | Changes with the model, its revision, quantization and dtype, the parallel sizes, the KV cache groups and the hash parameters. Engines with equal namespaces name the same prefix with the same key. It takes `--model` as given and does not cover every setting that changes the KV (e.g. `--hf-overrides`), so run the engines a router groups by namespace with the same settings. |
| `granularity`, `resume` | Informational. Snapshots sit at multiples of `granularity` tokens. `resume` is `kv_prefix` when every cached prefix is resumable and `state` when a recurrent or window state must also be saved (hybrid and sliding-window models). A router needs neither: the key set holds only resumable positions. |

It is served next to `/inference/v1/generate`: with `--enable-scale-out` (or `--tokens-only`), behind `--api-key`, because the keys endpoint (section 3) reveals which prompts are cached. With `sha256` and `sha256_cbor`, `none_hash` is a public constant unless the operator sets a private `PYTHONHASHSEED`; then the layout also publishes the `none_hash` derived from it. The server returns 404 when the engine has no snapshots: prefix caching is off and no KV connector is configured, no KV cache group is prefix cacheable, or the hash algorithm is `xxhash` or `xxhash_cbor`, whose `none_hash` must stay secret. The Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) does not serve these endpoints yet.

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

## 3. What each instance holds: `GET /inference/v1/snapshot/keys`

```console
$ curl -H "Authorization: Bearer $VLLM_API_KEY" \
    "http://localhost:8000/inference/v1/snapshot/keys?since=0:1041"
{"0": {"version": 1057, "full": false, "added": ["9a3e…", "51c0…"], "removed": ["e77b…"]}}
```

The keys are the block hashes (hex) at the positions the engine can resume from: for full-attention models every cached snapshot, for hybrid and sliding-window models only those whose state is saved too. Each engine keeps its own version counter and a bounded change log, so `since` names a version per data-parallel rank: `since=0:1041,1:977`. A rank missing from `since` sends its whole set.

| Field | Meaning |
| --- | --- |
| top-level key | The engine's data-parallel rank. An engine without snapshot keys maps to `null`. |
| `version` | Send it back for this rank on the next pull. |
| `full` | `true` when the response is the whole set: the rank was not in `since`, or its version is older than the change log, which also happens after a prefix-cache reset or an engine restart. Replace the set. Otherwise apply `removed`, then `added`. |
| `added`, `removed` | Keys that became resumable or stopped being resumable after `since`. A key that changed back and forth appears once, with its last state. |

The endpoint is served next to `/inference/v1/generate`: with `--enable-scale-out` (or `--tokens-only`), behind `--api-key`. It returns 404 when no engine keeps snapshot keys: only `--prefix-caching-mode snapshot` keeps them, with a hash algorithm other than `xxhash` and `xxhash_cbor`.

Pass `since` on every pull after the first. A full response lists every resumable key, and each engine builds its part on its scheduling loop, so it delays that engine's next step by a time that grows with the number of cached snapshots (tens of milliseconds for a few hundred thousand keys). A delta costs only the changes since `since`.

The set is at most one pull interval old. A key that left the set after the pull can still look held, and one added since can be missed. On hybrid Mamba models that hit inside a block (`--prefix-match-unit`, decode context parallelism, or a hash block smaller than the Mamba block), a key can also be listed one engine step before the engine uses it. Both cost a routing decision, never correctness: the engine matches every request against its own cache.

With a DFlash or DSpark drafter, whose layers keep a sliding window over the context KV, a hit also needs the drafter's KV in that window before the end of the request. A request computes drafter KV only near the end of each prefill chunk, so a key at a branch point (a shared system prompt followed by different user messages) is listed without it, and memory pressure can evict it. A request that ends within the drafter window past such a key then hits shorter than predicted; the engine reuses the shorter prefix it still holds.

On sliding-window models without Mamba layers, the engine can also resume where no key is listed: after memory pressure drops a snapshot's window, a lookup can rebuild it from window blocks that other snapshots hold, and only then (or when a request saves the window there again) lists the key again. Until that lookup, the router underestimates the hit.

## 4. Per request: HBM hits

`config` and `block_hashes` come from section 2, `num_prompt_tokens` is `len(rendered["token_ids"])`, and `key_sets` maps each instance (or data-parallel rank) to the key set kept from section 3.

```python
block_size = config.hash_block_size
# A hit is at most n - 1 tokens: the engine computes at least the last token.
ids = [bytes(h).hex() for h in block_hashes][: (num_prompt_tokens - 1) // block_size]


def deepest(keys: set[str]) -> int:
    return next(
        ((i + 1) * block_size for i in reversed(range(len(ids))) if ids[i] in keys), 0
    )


hbm = {instance: deepest(keys) for instance, keys in key_sets.items()}
```

A key covers its whole prefix (block hashes are chained), so the deepest prompt key in an instance's set is how many prompt tokens that instance holds. No architecture rule is needed, because the set holds only resumable positions. With data parallelism behind one API server, the sets are per rank; send `X-data-parallel-rank: <rank>` with the request to use a rank's hit.
