# Routing by Prefix Snapshots

[Prefix snapshots](prefix_snapshots.md) let a router compute which cached prompt prefixes a request can reuse and tell the engine where to look. `vllm.distributed.prefix_snapshot_router` is the router side of that contract: a table of which instance holds which snapshot, a cost function to choose an instance, and the hint to send with the request. A router written in Python imports it; any other router (e.g. in Rust) can run it as an HTTP service. [examples/features/prefix_snapshots/snapshot_router_proxy.py](../../examples/features/prefix_snapshots/snapshot_router_proxy.py) is a small proxy built on it.

Routing only changes where a request runs and which hint it carries. Each engine checks every hint against the request's own tokens before it reuses anything, so a stale or wrong table costs cache hits, never correctness, and instances work the same with no router at all.

## Requirements

- Every instance runs with prefix caching (or a KV connector) and a cryptographic `--prefix-caching-hash-algo`, so that `GET /snapshot/layout` answers. Instances without a layout are still routed by load, without hints.
- The router hashes prompts as the engine does, from the published layout (`prompt_block_hashes`). It supports `cache_salt` and LoRA adapters (given as the adapter's name and path), but not multimodal inputs or prompt embeddings. Routers in other languages need `--prefix-caching-hash-algo sha256_cbor`; a router that cannot hash prompts itself can use this module's HTTP service.

## The dispatch table

`DispatchTable` maps a snapshot id to the instances believed to hold it. One table serves every session and every instance: ids are content addresses, so nothing is keyed by session.

- **Writes.** When a request is sent, the router records the snapshot it expects the request to leave behind: position `floor_g(n - lookahead)` of its `n` prompt tokens (0 if `n < lookahead`). One exception: a `state` layout with `lookahead` 1 saves the state at `n` when `n` is on the grid, and its id needs the first generated token, so the router records nothing and waits for the report. When the response arrives, it records the reported `deepest` snapshot, and if the report is shallower drops the estimate and the ids between the two. Recording an id that exists only adds the instance and refreshes it. Other ids are never replaced, so a request that forks off an earlier turn still finds the snapshots both branches share.
- **Every grid position (`kv_prefix` layouts).** A full-attention engine can resume at any grid position below a prefix it holds, so `advise` adds the prompt's ids at `g, 2g, ...` to the table, and recording a snapshot also marks the shallower ids of its prompt as held. Two sessions that share a system prompt of `S` tokens and ran on two instances therefore give a third session `m_hbm = floor_g(S)` on both. This costs `O(n/g)` per request, and the table holds about one id per grid position of each distinct prefix.
- **Reported positions only (`state` layouts).** A hybrid engine resumes only where it saved a state (e.g. at the end of a prompt), not at every grid position. The table records only the dispatch estimate and the reported `deepest`, so a prefix shared across sessions is found once some request was recorded at its end.
- **Reads.** `match(candidates)` returns, per instance, the deepest of the request's candidate ids it holds: `m_hbm(i)`. This is where the router expects the instance to resume, not an exact view of its HBM: a report's `deepest` can also count what the request commits to a KV connector's store.
- **Bounds.** Ids are evicted least recently used first beyond `max_snapshots` (default 100,000), and after `ttl` seconds (default 600) without use. Recording a snapshot also refreshes its ancestors, so a prefix is evicted from its end. An instance stops counting as a holder `ttl` seconds after it was last recorded. Size `max_snapshots` to about the HBM token capacity of all instances divided by `g`.
- **Epochs.** A report (or a layout) with a new epoch drops everything the table holds for that instance; the router then fetches the instance's layout again. With data parallelism behind one API server, the engines' epochs differ and alternate in responses, which drops the instance's entries over and over: give each data parallel rank its own API server (external load balancing) and register each as an instance.
- **Parents.** In a `kv_prefix` layout each id links to the id one grid step shallower of the same prompt; recording and dropping estimates follow these links. `get(snapshot_id)` returns `(position, parent id)`.

## Choosing an instance

For a prompt of `n` tokens, instance `i` costs

```text
cost(i) = prefill_cost * (n - max(m_hbm(i), m_remote))
        + remote_load_cost * max(m_remote - m_hbm(i), 0)
        + queue_cost * load(i)
```

where `m_remote` is the remote store's hit for the instance's namespace and `load(i)` is what the router has booked on the instance (the reference proxy books the request's uncached prompt tokens until its prefill returns with disaggregated prefill, otherwise until the response ends). The defaults (`1.0`, `0.1`, `1.0`) are placeholders, not measurements: they prefer the cached instance, count a remote load as cheaper than a prefill, and give up affinity once the cached instance has more tokens queued than the cache saves. Calibrate `ScoreConfig` from your traces.

The hint sent to the chosen instance is `{"position": max(m_hbm(i), m_remote), "epoch": <the instance's epoch>}`: the engine probes it in its HBM and passes it on to its KV connector. A request without a known snapshot still sends `{"position": 0}`, which asks for the report.

With a [Mooncake store](mooncake_store_connector_usage.md) shared by the instances, `MooncakeSnapshotMatcher` asks the master's read-only `POST /snapshot/match` for `m_remote`, hinted at the deepest HBM hit. It passes the instance's `namespace` as the `model_key`, which the connector registers, so the master answers with the deepest snapshot of that layout only, even when instances of another layout (e.g. another tensor parallel size) of the same model hold deeper ones.

## Disaggregated prefill

Instances have a role: `both` (colocated), `prefill` or `decode`. Only `both` and `prefill` instances are scored; decode instances are picked by load (`least_loaded("decode")`). The hint goes to the prefill instance, whose response carries the report next to its transfer parameters; the router records it and forwards the remaining parameters to the decode instance. The client gets the report unchanged on the decode instance's final output, where a colocated instance puts it.

## Python API

```python
from vllm.distributed.prefix_snapshot_router import SnapshotDispatcher

dispatcher = SnapshotDispatcher()
dispatcher.set_instance(url, role="both", layout=layout)  # GET /snapshot/layout body

advice = (await dispatcher.advise(token_ids, cache_salt=cache_salt))[0]
body["kv_transfer_params"] = {"snapshot_hint": advice.hint}
dispatcher.record_dispatch(advice.instance, *advice.dispatch)
# ... send the request to advice.instance ...
if dispatcher.record_response(
    advice.instance,
    response["kv_transfer_params"]["snapshot"],
    dispatch=advice.dispatch,
):
    ...  # the epoch changed: fetch the instance's layout again
```

`advise` returns one `InstanceAdvice` per candidate instance, cheapest first, with `m_hbm`, `m_remote`, `cost`, `hint` and `dispatch` (as `(position, snapshot id)`), so a router can apply its own policy instead of taking the first.

## HTTP service

```console
python -m vllm.distributed.prefix_snapshot_router.advisor --host 127.0.0.1 --port 8300 \
    --instance http://10.0.0.1:8000 --instance http://10.0.0.2:8000,prefill \
    [--mooncake-url http://10.0.0.9:9003]
```

| Endpoint | Body | Returns |
| --- | --- | --- |
| `PUT /instances` | `{url, role?, layout?, load?}`; `role` is `both`, `prefill` or `decode`; a new instance's layout is fetched from it if not given | `{url, role}` |
| `DELETE /instances` | `{url}` | `{}` |
| `GET /instances` | | `[{url, role, layout, load}]` |
| `POST /advise` | `{token_ids, cache_salt?, lora?: {name, path}, instances?, record?}`; `record` also records the dispatch to the cheapest instance | `{instances: [{instance, m_hbm, m_remote, cost, hint, dispatch}]}`, cheapest first |
| `POST /record` | a dispatch `{instance, dispatch}` or a response `{instance, snapshot, dispatch?}`, with `dispatch` from the instance's advice | `{epoch_changed}` for a response |

A router makes one `POST /advise` per request (with `record: true` if it follows the advice) and one `POST /record` per response. The service holds an approximate view only: restarting it loses nothing the engines need.

The service has no authentication, and `PUT /instances` makes it fetch `GET /snapshot/layout` from any URL a caller registers. It binds `127.0.0.1` by default; use `--host` to serve routers on other hosts only on a trusted network (see [Security](../usage/security.md#prefix-snapshot-advisor)).

## Reference proxy

`snapshot_router_proxy.py` forwards `/v1/completions` and `/v1/chat/completions` to the instances. It gets the prompt's token ids from the request (token prompts) or from an instance's `/tokenize` (text and text-only chat prompts), routes with the dispatcher, adds the hint to `kv_transfer_params`, and records the report from the response (the last event when streaming). With `--prefill` and `--decode` instances it prefills with `max_tokens=1` on the chosen prefill instance and streams the answer from the least loaded decode instance, like the [disaggregated serving](disagg_prefill.md) proxies, adding the prefill's report to the answer's final output. It does not pass LoRA adapters to the dispatcher, so the dispatch estimate of a LoRA request uses the base model's ids, and the estimate of a request that fails or is aborted stays until `ttl` expires: both only cost cache hits.
