"""Dump the KV cache layout the engine builds for a real model.

Starts the engine with dummy weights, captures the `KVCacheConfig` and the
scheduler-side settings in `Scheduler.__init__`, writes them as JSON and
exits before any request runs. Run with the engine core in-process:

    VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONPATH=<tree> python dump_layout.py \
        --model <path> --out layout.json [engine args as key=value]
"""

import argparse
import dataclasses
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tp", type=int, default=4)
ap.add_argument("--max-model-len", type=int, default=131072)
ap.add_argument("--extra", default="{}", help="JSON dict of extra LLM kwargs")
args = ap.parse_args()

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from vllm.v1.core.sched import scheduler as sched_mod  # noqa: E402

orig_init = sched_mod.Scheduler.__init__


def _jsonable(x):
    if dataclasses.is_dataclass(x):
        return {f.name: _jsonable(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    return repr(x)


def dump_and_exit(self, *a, **k):
    orig_init(self, *a, **k)
    try:
        _dump(self)
    except Exception:
        import traceback

        traceback.print_exc()
        import pickle

        pickle.dump(self.kv_cache_manager.kv_cache_config, open(args.out + ".pkl", "wb"))
    os._exit(0)


def _dump(self):
    kcc = self.kv_cache_manager.kv_cache_config
    vc = self.vllm_config
    groups = []
    for g in kcc.kv_cache_groups:
        mc = g.manager_config
        groups.append(
            {
                "manager_cls": mc.manager_cls.__name__,
                "params": _jsonable(mc.params),
                "spec_cls": sorted({type(x).__name__ for x in g.kv_cache_specs.values()})[0],
                "spec_classes": sorted({type(x).__name__ for x in g.kv_cache_specs.values()}),
                "specs": sorted({repr(x) for x in g.kv_cache_specs.values()})[:4],
                "block_size": g.block_size,
                "num_layers": len(g.layer_names),
                "layer_names": list(g.layer_names)[:4],
                "prefix_cacheable": g.prefix_cacheable,
                "dcp_sharded": getattr(g, "dcp_sharded", None),
            }
        )
    out = {
        "model": vc.model_config.model,
        "num_blocks": kcc.num_blocks,
        "hash_block_size": self.kv_cache_manager.block_pool.hash_block_size,
        "scheduler_block_size": self.block_size,
        "cache_hit_alignment_tokens": kcc.cache_hit_alignment_tokens,
        "prefix_cache_retention_interval": kcc.prefix_cache_retention_interval,
        "num_hash_lookahead_tokens": getattr(vc, "num_hash_lookahead_tokens", None),
        "cache_config": {
            k: _jsonable(getattr(vc.cache_config, k, None))
            for k in (
                "block_size",
                "enable_prefix_caching",
                "prefix_caching_mode",
                "prefix_match_unit",
                "prefix_cache_retention_interval",
                "mamba_cache_mode",
                "mamba_block_size",
                "enable_mamba_shared_prefix_checkpoint",
                "cache_dtype",
            )
        },
        "scheduler_config": {
            k: _jsonable(getattr(vc.scheduler_config, k, None))
            for k in ("max_num_batched_tokens", "max_num_seqs", "max_model_len")
        },
        "coordinator": type(self.kv_cache_manager.coordinator).__name__,
        "groups": groups,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("LAYOUT_DUMPED", args.out, flush=True)


sched_mod.Scheduler.__init__ = dump_and_exit

from vllm import LLM  # noqa: E402

kwargs = dict(
    model=args.model,
    tensor_parallel_size=args.tp,
    load_format="dummy",
    max_model_len=args.max_model_len,
    max_num_batched_tokens=16384,
    max_num_seqs=128,
    enable_prefix_caching=True,
    enforce_eager=True,
    gpu_memory_utilization=0.85,
    trust_remote_code=True,
)
kwargs.update(json.loads(args.extra))
LLM(**kwargs)
print("Scheduler was not constructed", file=sys.stderr)
sys.exit(1)
