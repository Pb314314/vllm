"""MEM-01 GPU check: does the cache mode change the KV cache the engine
allocates, or GPU memory during a prefix-sharing workload?

Starts the engine (dummy weights, engine core in-process) with the given
mode, records the engine's num_gpu_blocks and KV cache tokens, nvidia-smi
used memory per GPU after start-up, after a workload (64 branches of one
shared prefix, then 16 sessions x 4 turns), and after reset_prefix_cache().

  VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONPATH=<tree> python gpu_probe.py \
      --tree <tree> --mode {native,block,auto} --model <path> --tp N --out f.json
"""

import argparse
import json
import os
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument("--tree", required=True)
ap.add_argument("--mode", required=True, choices=["native", "block", "auto"])
ap.add_argument("--model", required=True)
ap.add_argument("--tp", type=int, default=1)
ap.add_argument("--max-model-len", type=int, default=131072)
ap.add_argument("--extra", default="{}")
ap.add_argument("--out", required=True)
args = ap.parse_args()
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import vllm  # noqa: E402

assert os.path.realpath(vllm.__file__).startswith(os.path.realpath(args.tree))
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402


def smi():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
    ).decode()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    vis = [int(x) for x in vis.split(",")] if vis else None
    res = {}
    for line in out.strip().splitlines():
        i, m = (int(x) for x in line.split(","))
        if vis is None or i in vis:
            res[i] = m
    return res


kw = dict(model=args.model, tensor_parallel_size=args.tp, load_format="dummy",
          max_model_len=args.max_model_len, max_num_batched_tokens=16384, max_num_seqs=128,
          enable_prefix_caching=True, enforce_eager=True, gpu_memory_utilization=0.85,
          trust_remote_code=True, disable_log_stats=True)
if args.mode != "native":
    kw["prefix_caching_mode"] = args.mode
kw.update(json.loads(args.extra))
t0 = time.time()
llm = LLM(**kw)
core = llm.llm_engine.engine_core.engine_core
sched = core.scheduler
mgr = sched.kv_cache_manager
kcc = mgr.kv_cache_config
rec = {
    "tree": args.tree,
    "head": subprocess.check_output(["git", "-C", args.tree, "rev-parse", "HEAD"]).decode().strip(),
    "mode": args.mode, "model": args.model, "tp": args.tp,
    "coordinator": type(mgr.coordinator).__name__,
    "resolved": "snapshot" if getattr(mgr, "snapshot_cache", None) is not None else "block",
    "num_blocks": kcc.num_blocks,
    "kv_cache_tensor_bytes": sum(t.size for t in kcc.kv_cache_tensors),
    "block_sizes": [g.block_size for g in kcc.kv_cache_groups],
    "managers": [g.manager_config.manager_cls.__name__ for g in kcc.kv_cache_groups],
    "startup_s": round(time.time() - t0, 1),
    "smi_after_start": smi(),
}
import random  # noqa: E402

rng = random.Random(0)
vocab = 30000
prefix = [rng.randrange(100, vocab) for _ in range(8192)]
sp = SamplingParams(max_tokens=32, ignore_eos=True, temperature=0)
prompts = [TokensPrompt(prompt_token_ids=prefix + [rng.randrange(100, vocab) for _ in range(2085)])
           for _ in range(64)]
outs = llm.generate(prompts, sp, use_tqdm=False)
rec["branch_cached_tokens"] = sum((o.num_cached_tokens or 0) for o in outs)
seqs = [[rng.randrange(100, vocab) for _ in range(8192)] for _ in range(16)]
cached = 0
for t in range(4):
    ps = [TokensPrompt(prompt_token_ids=s) for s in seqs]
    outs = llm.generate(ps, SamplingParams(max_tokens=64, ignore_eos=True, temperature=0),
                        use_tqdm=False)
    cached += sum((o.num_cached_tokens or 0) for o in outs)
    seqs = [s + list(o.outputs[0].token_ids) + [rng.randrange(100, vocab) for _ in range(523)]
            for s, o in zip(seqs, outs)]
rec["turn_cached_tokens"] = cached
sc = getattr(mgr, "snapshot_cache", None)
pool = mgr.block_pool
rec["after_workload"] = {
    "smi": smi(),
    "free_blocks": pool.get_num_free_blocks(),
    "hashed_blocks": sum(1 for b in pool.blocks if b.block_hash is not None),
    "snapshot_nodes": len(sc.nodes) if sc is not None else None,
    "snapshot_held_blocks": sum(1 for b in pool.blocks if getattr(b, "cache_ref_cnt", 0)),
}
ok = llm.reset_prefix_cache()
rec["after_reset"] = {
    "reset_ok": ok, "smi": smi(), "free_blocks": pool.get_num_free_blocks(),
    "snapshot_nodes": len(sc.nodes) if sc is not None else None,
}
json.dump(rec, open(args.out, "w"), indent=1)
print("GPU_PROBE_DONE", json.dumps({k: rec[k] for k in ("mode", "resolved", "num_blocks")}),
      flush=True)
os._exit(0)
