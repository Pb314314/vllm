"""MEM-01: memory cost of snapshot prefix caching (PR #74749), no GPU.

Drives the production `Scheduler`, `KVCacheManager`, coordinators,
`BlockPool` and (candidate) `SnapshotCache` of the tree on PYTHONPATH, as
CPU-01 does. Model execution is replaced by a `ModelRunnerOutput` that samples
a deterministic token per request. Three kinds of numbers are kept apart:

  host   Python heap retained by the tree's own code (tracemalloc, traces
         allocated under <tree>/vllm, after gc.collect), process RSS
         (/proc/self/statm, separate runs without tracemalloc) and a
         structural size of the prefix-cache indexes (sys.getsizeof walk).
  blocks logical block counts from the BlockPool (active, idle cached,
         snapshot-held, free) per KV cache group. No GPU memory is involved.

Scenarios (one process each):
  static    scheduler construction at the engine's real num_blocks.
  branches  shared prefix + B branches, measured at B = 1, 2, 4, ... 1024.
  turns     16 sessions, measured after turn 1, 2, 4, ... 32.
  prefix    64 branches, shared fraction 0 .. 0.95 (fresh scheduler each).
  capacity  how many fresh requests run at once under a fixed block budget,
            from a cold cache and from a cache filled with retained prefixes.
  churn     repeated allocation / commit / eviction / abort / release cycles
            under a tight budget, then reset_prefix_cache().

  PYTHONPATH=<tree>:bench python mem01_bench.py --tree <tree> --mode {native,block,auto}
      --layout {fa,fa_kda,fa_swa} --scenario <s> [--tm] --out f.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import subprocess
import sys
import time
import tracemalloc
from math import gcd, lcm

ap = argparse.ArgumentParser()
ap.add_argument("--tree", required=True)
ap.add_argument("--mode", required=True, choices=["native", "block", "auto", "snapshot"])
ap.add_argument("--layout", required=True)
ap.add_argument("--scenario", required=True,
                choices=["static", "branches", "turns", "prefix", "capacity", "churn"])
ap.add_argument("--tm", action="store_true", help="tracemalloc (Python heap); off for RSS runs")
ap.add_argument("--num-blocks", type=int, default=0)
ap.add_argument("--warm", type=int, default=0, help="capacity: fill the cache first")
ap.add_argument("--cycles", type=int, default=60)
ap.add_argument("--out", required=True)
args = ap.parse_args()

os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
if args.tm:
    tracemalloc.start(1)

import vllm  # noqa: E402

TREE = os.path.realpath(args.tree)
assert os.path.realpath(vllm.__file__).startswith(TREE), (vllm.__file__, TREE)

from layouts import LAYOUTS  # noqa: E402
from tests.v1.core.utils import create_scheduler  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import get_hash_fn_by_name  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
)
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.kv_cache_interface import KVCacheConfig  # noqa: E402
from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402
from vllm.v1.request import Request, RequestStatus  # noqa: E402

K = 1024
MAX_MODEL_LEN = 256 * K
CHUNK = 16 * K
VOCAB = 50000
PAGE = os.sysconf("SC_PAGE_SIZE")
VLLM_GLOB = os.path.join(TREE, "vllm", "*")


def git_head(tree: str) -> str:
    return subprocess.check_output(["git", "-C", tree, "rev-parse", "HEAD"]).decode().strip()


def rss_bytes() -> int:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * PAGE


def hwm_bytes() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM"):
                return int(line.split()[1]) * 1024
    return 0


# --------------------------------------------------------------- scheduler
class Bench:
    def __init__(self, num_blocks: int):
        groups = LAYOUTS[args.layout]["groups"]()
        base = create_scheduler(
            enable_prefix_caching=True, block_size=16, num_blocks=num_blocks,
            max_num_batched_tokens=CHUNK, max_num_seqs=128, max_model_len=MAX_MODEL_LEN,
        )
        vc = base.vllm_config
        cc = vc.cache_config
        if args.mode != "native":
            assert hasattr(cc, "prefix_caching_mode"), "tree has no prefix_caching_mode"
            cc.prefix_caching_mode = args.mode
        else:
            assert not hasattr(cc, "prefix_caching_mode"), "native mode is for the base"
        for k, v in LAYOUTS[args.layout].get("cache_config", {}).items():
            setattr(cc, k, v)
        block_sizes = [g.block_size for g in groups]
        self.a = lcm(*block_sizes)
        hbs = LAYOUTS[args.layout].get("hash_block_size") or gcd(*block_sizes)
        kcc = KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups,
                            prefix_cache_retention_interval=0)
        kcc.hash_block_size = hbs
        kcc.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(kcc, vc, self.a, hbs)
        hash_fn = get_hash_fn_by_name(cc.prefix_caching_hash_algo)
        init_none_hash(hash_fn)
        self.sched = Scheduler(vllm_config=vc, kv_cache_config=kcc,
                               structured_output_manager=base.structured_output_manager, block_size=self.a,
                               hash_block_size=hbs, collect_stats=True)
        self.groups = groups
        self.num_blocks = num_blocks
        self.mgr = self.sched.kv_cache_manager
        self.pool = self.mgr.block_pool
        self.sc = getattr(self.mgr, "snapshot_cache", None)
        self.resolved = "snapshot" if self.sc is not None else "block"
        self.coordinator = type(self.mgr.coordinator).__name__
        self.hasher = get_request_block_hasher(hbs, hash_fn)
        self.next_id = 0
        self.preemptions = 0
        self.max_running = 0
        self.peak_in_use = 0
        self.steps = 0
        self.evicted = 0
        self.snapshots_deleted = 0
        self.states_dropped = 0
        self._wrap_counters()

    def _wrap_counters(self):
        pool = self.pool
        f = pool._maybe_evict_cached_block

        def ev(block):
            r = f(block)
            if r:
                self.evicted += 1
            return r

        pool._maybe_evict_cached_block = ev
        if self.sc is not None:
            d, s = self.sc._delete, self.sc._drop_state

            def dele(n):
                self.snapshots_deleted += 1
                return d(n)

            def drop(n):
                self.states_dropped += 1
                return s(n)

            self.sc._delete, self.sc._drop_state = dele, drop

    def make(self, tokens: list[int], max_tokens: int, key: str) -> Request:
        r = Request(request_id=f"r{self.next_id}", prompt_token_ids=tokens,
                    sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
                    pooling_params=None, block_hasher=self.hasher)
        self.next_id += 1
        SAMPLE_KEYS[r.request_id] = key
        return r

    def step(self) -> None:
        sched = self.sched
        out = sched.schedule()
        req_ids = list(out.num_scheduled_tokens)
        sampled = []
        for rid in req_ids:
            r = sched.requests.get(rid)
            if r is not None and r.num_computed_tokens >= r.num_tokens:
                sampled.append([sample_token(rid, len(r.output_token_ids))])
            else:
                sampled.append([])
        sched.update_from_output(out, ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled))
        self.preemptions += len(getattr(out, "preempted_req_ids", None) or ())
        self.max_running = max(self.max_running, len(sched.running))
        in_use = self.num_blocks - 1 - self.pool.get_num_free_blocks()
        self.peak_in_use = max(self.peak_in_use, in_use)
        self.steps += 1

    def run_until_idle(self, limit: int = 200000) -> None:
        for _ in range(limit):
            if not self.sched.requests:
                return
            self.step()
        raise RuntimeError("scheduler did not drain")


SAMPLE_KEYS: dict[str, str] = {}


def sample_token(rid: str, idx: int) -> int:
    key = SAMPLE_KEYS.get(rid, rid)
    return random.Random(f"{key}:{idx}").randrange(VOCAB)


_toks: dict[tuple[str, int], tuple[int, ...]] = {}


def toks(seed: str, n: int) -> list[int]:
    k = (seed, n)
    if k not in _toks:
        rng = random.Random(seed)
        _toks[k] = tuple(rng.randrange(VOCAB) for _ in range(n))
    return list(_toks[k])


# ------------------------------------------------------------- measurement
_SMALL = {id(i) for i in range(-5, 257)}


def deep_size(roots, exclude_ids: set[int]) -> int:
    """Bytes of objects reachable from `roots`, each counted once. Pool blocks,
    the pool, layouts and anything outside plain containers/slots are skipped."""
    seen = set(exclude_ids)
    total = 0
    stack = list(roots)
    while stack:
        o = stack.pop()
        i = id(o)
        if i in seen or o is None or o is True or o is False or i in _SMALL:
            continue
        seen.add(i)
        if isinstance(o, KVCacheBlock):
            continue
        t = type(o)
        if t.__module__ not in ("builtins", "collections") and not hasattr(t, "__slots__"):
            continue
        total += sys.getsizeof(o)
        if isinstance(o, dict):
            stack.extend(o.keys())
            stack.extend(o.values())
        elif isinstance(o, (list, tuple, set, frozenset)):
            stack.extend(o)
        elif isinstance(o, (bytes, str, int, float)):
            pass
        elif hasattr(t, "__slots__"):
            for c in t.__mro__:
                for s in getattr(c, "__slots__", ()):
                    if s in ("__weakref__", "__dict__"):
                        continue
                    v = getattr(o, s, None)
                    if isinstance(v, KVCacheBlock):
                        continue
                    t2 = type(v)
                    if t2.__name__ in ("SnapshotLayout", "BlockPool", "weakref", "ReferenceType"):
                        continue
                    stack.append(v)
    return total


def containers(obj, prefix: str, out: dict):
    """Sizes of every dict/set/list/deque attribute (leak scan)."""
    if obj is None:
        return
    names = list(getattr(obj, "__dict__", {}).keys())
    for c in type(obj).__mro__:
        names += [s for s in getattr(c, "__slots__", ()) if s not in names]
    for n in names:
        v = getattr(obj, n, None)
        if v is None or n in ("blocks",) and prefix == "pool":
            continue
        if isinstance(v, (dict, set, list)) or type(v).__name__ in ("deque", "OrderedDict", "Counter", "defaultdict"):
            out[f"{prefix}.{n}"] = len(v)


def measure(b: Bench, label: str, extra: dict | None = None, files: bool = False,
            full: bool = True) -> dict:
    t_m = time.time()
    gc.collect()
    rec = {"label": label, "rss": rss_bytes(), "hwm": hwm_bytes()}
    if args.tm:
        rec["heap_total"] = tracemalloc.get_traced_memory()[0]
    if args.tm and full:
        snap = tracemalloc.take_snapshot().filter_traces(
            [tracemalloc.Filter(True, VLLM_GLOB)])
        stats = snap.statistics("filename")
        rec["heap_vllm"] = sum(s.size for s in stats)
        rec["heap_total"] = tracemalloc.get_traced_memory()[0]
        if files:
            rec["heap_by_file"] = {
                os.path.relpath(s.traceback[0].filename, TREE): s.size for s in stats[:25]
            }
    pool = b.pool
    blocks = pool.blocks
    act = idle_cached = held = held_idle = clean = 0
    per_group_cached = [0] * len(b.groups)
    per_group_held = [0] * len(b.groups)
    for blk in blocks:
        if blk.is_null:
            continue
        cr = getattr(blk, "cache_ref_cnt", 0)
        if blk.ref_cnt:
            act += 1
        elif blk.block_hash is not None or cr:
            idle_cached += 1
        else:
            clean += 1
        if cr:
            held += 1
            if not blk.ref_cnt:
                held_idle += 1
    from vllm.v1.core.kv_cache_utils import get_group_id
    for blk in blocks:
        if blk.block_hash is not None and not blk.is_null:
            g = get_group_id(blk.block_hash)
            per_group_cached[g] += 1
            if getattr(blk, "cache_ref_cnt", 0):
                per_group_held[g] += 1
    rec["blocks"] = {
        "num_blocks": b.num_blocks, "free_reported": pool.get_num_free_blocks(),
        "active": act, "idle_cached": idle_cached, "clean_free": clean,
        "snapshot_held": held, "snapshot_held_idle": held_idle,
        "cached_by_group": per_group_cached, "held_by_group": per_group_held,
    }
    excl = {id(pool.blocks)}
    hmap = pool.cached_block_hash_to_block
    rec["pool_index_bytes"] = deep_size(
        [hmap, pool.cached_block_hashes_by_block, getattr(pool, "_deferred_removals", None)]
        + [blk.block_hash for blk in blocks if blk.block_hash is not None], excl)
    rec["pool_index_entries"] = sum(1 for blk in blocks if blk.block_hash is not None) + sum(
        len(v) for v in pool.cached_block_hashes_by_block.values())
    sc = b.sc
    if sc is not None:
        nodes = list(sc.nodes.values())
        sg = sc.layout.state_groups
        rec["snap"] = {
            "nodes": len(nodes),
            "nodes_with_state": sum(1 for n in nodes if n.state is not None),
            "state_blocks": sum(len(n.state) for n in nodes if n.state is not None),
            "kv_block_refs": sum(len(g) for n in nodes for g in n.blocks),
            "pinned": sum(1 for n in nodes if n.pins),
            "pins": sum(n.pins for n in nodes),
            "max_depth": max((len(n.chain()) for n in nodes), default=0),
            "lru": len(sc.eviction.lru), "deprioritized": len(sc.eviction.deprioritized),
            "tips": len(sc.eviction.tips),
            "tips_dead": sum(1 for k in sc.eviction.tips if k not in sc.nodes),
            "reqs": len(sc.reqs), "state_groups": sorted(sg),
            "cache_ref_sum": sum(getattr(x, "cache_ref_cnt", 0) for x in blocks),
            "held_refs_expected": sum(1 for n in nodes for _ in n.iter_blocks()),
        }
        rec["snap_index_bytes"] = deep_size(
            [sc.nodes, sc.eviction.lru, sc.eviction.deprioritized, sc.eviction.tips,
             sc.reqs, sc._covered, sc._trims, sc._released], excl)
        rec["snap_tips_bytes"] = deep_size([sc.eviction.tips], excl | {
            id(n.key) for n in nodes})
    cont: dict[str, int] = {}
    containers(b.sched, "sched", cont)
    containers(b.mgr, "mgr", cont)
    containers(b.mgr.coordinator, "coord", cont)
    for i, m in enumerate(b.mgr.coordinator.single_type_managers):
        containers(m, f"m{i}", cont)
    containers(pool, "pool", cont)
    if sc is not None:
        containers(sc, "sc", cont)
        containers(sc.eviction, "lru", cont)
    rec["containers"] = {k: v for k, v in cont.items() if v}
    rec["counters"] = {"evicted": b.evicted, "snapshots_deleted": b.snapshots_deleted,
                       "states_dropped": b.states_dropped, "preemptions": b.preemptions,
                       "max_running": b.max_running, "steps": b.steps,
                       "peak_in_use": b.peak_in_use}
    if extra:
        rec.update(extra)
    rec["measure_s"] = round(time.time() - t_m, 2)
    print(f"[{time.strftime('%H:%M:%S')}] {label} heap={rec.get('heap_vllm')} rss={rec['rss']>>20}MiB "
          f"nodes={rec.get('snap', {}).get('nodes')} active={rec['blocks']['active']} "
          f"idle_cached={rec['blocks']['idle_cached']} took={rec['measure_s']}s", flush=True)
    return rec


def drained_check(b: Bench) -> dict:
    sched, pool = b.sched, b.pool
    ok = not sched.requests and not sched.running and not sched.waiting
    leaked = [x.block_id for x in pool.blocks if x.ref_cnt and not x.is_null]
    res = {"drained": ok, "blocks_still_referenced": len(leaked)}
    if b.sc is not None:
        res["sc_reqs"] = len(b.sc.reqs)
        res["pins"] = sum(n.pins for n in b.sc.nodes.values())
        res["cache_ref_mismatch"] = (
            sum(getattr(x, "cache_ref_cnt", 0) for x in pool.blocks)
            - sum(1 for n in b.sc.nodes.values() for _ in n.iter_blocks()))
    return res


def reset_check(b: Bench) -> dict:
    ok = b.sched.reset_prefix_cache()
    pool = b.pool
    res = {"reset_ok": bool(ok),
           "free_after_reset": pool.get_num_free_blocks(),
           "hashed_after_reset": sum(1 for x in pool.blocks if x.block_hash is not None),
           "cache_ref_after_reset": sum(getattr(x, "cache_ref_cnt", 0) for x in pool.blocks)}
    if b.sc is not None:
        res["nodes_after_reset"] = len(b.sc.nodes)
        res["tips_after_reset"] = len(b.sc.eviction.tips)
    return res


# --------------------------------------------------------------- workloads
def sizes(b: Bench):
    a = b.a
    P = max(8192, 8 * a)  # shared prefix, aligned
    SUF = max(2048, 2 * a) + 37  # branch suffix, unaligned tail
    U = max(512, a) + 11  # new tokens per turn
    return a, P, SUF, U


def run_batch(b: Bench, items):
    for tokens, mt, key in items:
        b.sched.add_request(b.make(tokens, mt, key))
    b.run_until_idle()


def sc_branches(b: Bench, recs: list):
    a, P, SUF, _ = sizes(b)
    prefix = toks("sys", P)
    points = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    done = 0
    for pnt in points:
        run_batch(b, [(prefix + toks(f"br{i}", SUF), 32, f"br{i}") for i in range(done, pnt)])
        done = pnt
        recs.append(measure(b, f"B={pnt}", {"x": pnt}, files=pnt in (1, 1024)))


def sc_turns(b: Bench, recs: list):
    a, P, _, U = sizes(b)
    S = 16
    seqs = {s: toks(f"s{s}:sys", P) for s in range(S)}
    pts = {1, 2, 4, 8, 16, 32}
    for t in range(1, 33):
        reqs = []
        for s in range(S):
            prompt = seqs[s] if t == 1 else seqs[s] + toks(f"s{s}:u{t}", U)
            r = b.make(prompt, 64, f"s{s}:t{t}")
            reqs.append((s, r))
            b.sched.add_request(r)
        b.run_until_idle()
        for s, r in reqs:
            seqs[s] = list(r.all_token_ids)
        del reqs, r
        if t in pts:
            recs.append(measure(b, f"T={t}", {"x": t, "tokens_per_session": len(seqs[0])},
                                files=t in (1, 32)))


def sc_prefix(recs: list, nb: int):
    for f in [0.0, 0.25, 0.5, 0.75, 0.95]:
        b = Bench(nb)
        a, P, SUF, _ = sizes(b)
        total = P + SUF
        shared = (int(f * total) // a) * a
        base = measure(b, "base")
        prefix = toks("sys", shared)
        run_batch(b, [(prefix + toks(f"br{i}", total - shared), 32, f"br{i}") for i in range(64)])
        r = measure(b, f"f={f}", {"x": f, "shared_tokens": shared, "total_tokens": total,
                                   "base_heap": base.get("heap_vllm"), "base_rss": base["rss"]})
        recs.append(r)
        del b
        gc.collect()


def sc_capacity(b: Bench, recs: list):
    """N fresh requests of P tokens with 1,024 outputs each. Count how many run
    at once. With --warm, 256 branches (prefix + suffix) are retained first."""
    a, P, SUF, _ = sizes(b)
    if args.warm:
        prefix = toks("sys", P)
        run_batch(b, [(prefix + toks(f"br{i}", SUF), 32, f"br{i}") for i in range(256)])
    pre = measure(b, "before")
    b.max_running = 0
    b.preemptions = 0
    ev0, del0, drop0, st0 = b.evicted, b.snapshots_deleted, b.states_dropped, b.steps
    N = 128
    for i in range(N):
        b.sched.add_request(b.make(toks(f"cap{i}", P + 7), 1024, f"cap{i}"))
    first_preempt_running = None
    running_series = []
    while b.sched.requests:
        p0 = b.preemptions
        b.step()
        running_series.append(len(b.sched.running))
        if first_preempt_running is None and b.preemptions > p0:
            first_preempt_running = running_series[-2] if len(running_series) > 1 else None
    post = measure(b, "after")
    recs.append({"label": "capacity", "warm": args.warm, "before": pre, "after": post,
                 "max_running": b.max_running, "preemptions": b.preemptions,
                 "first_preempt_running": first_preempt_running,
                 "steps": b.steps - st0, "evicted": b.evicted - ev0,
                 "snapshots_deleted": b.snapshots_deleted - del0,
                 "states_dropped": b.states_dropped - drop0,
                 "running_hist": {str(k): running_series.count(k) for k in sorted(set(running_series))}})


def sc_churn(b: Bench, recs: list):
    """Each cycle: 4 continuing sessions, 8 branches of a system prompt that
    changes every 10 cycles, 4 cold requests, one abort during prefill and
    one during decode. Sessions restart past 48K tokens."""
    a, P, SUF, U = sizes(b)
    seqs: dict[int, list[int]] = {}
    gen: dict[int, int] = {}
    _toks.clear()
    recs.append(measure(b, "c=0", {"x": 0}, files=True))
    for c in range(1, args.cycles + 1):
        items = []
        sess = []
        for s in range(4):
            if s not in seqs or len(seqs[s]) > 48 * K:
                gen[s] = gen.get(s, -1) + 1
                seqs[s] = toks(f"cs{s}g{gen[s]}", P)
                prompt = seqs[s]
            else:
                prompt = seqs[s] + toks(f"cs{s}:{c}", U)
            sess.append((s, b.make(prompt, 64, f"cs{s}:{c}")))
        sysp = toks(f"csys{c // 10}", P)
        others = [b.make(sysp + toks(f"cb{c}:{i}", SUF), 32, f"cb{c}:{i}") for i in range(8)]
        others += [b.make(toks(f"cc{c}:{i}", P + 5), 16, f"cc{c}:{i}") for i in range(4)]
        ab_prefill = b.make(toks(f"ap{c}", 3 * CHUNK + 5), 64, f"ap{c}")
        ab_decode = b.make(toks(f"ad{c}", P + 3), 4096, f"ad{c}")
        for _, r in sess:
            b.sched.add_request(r)
        for r in others + [ab_prefill, ab_decode]:
            b.sched.add_request(r)
        aborted = set()
        n = 0
        while b.sched.requests:
            b.step()
            n += 1
            if ab_prefill.request_id not in aborted and ab_prefill.num_computed_tokens >= CHUNK:
                b.sched.finish_requests(ab_prefill.request_id, RequestStatus.FINISHED_ABORTED)
                aborted.add(ab_prefill.request_id)
            if ab_decode.request_id not in aborted and len(ab_decode.output_token_ids) >= 8:
                b.sched.finish_requests(ab_decode.request_id, RequestStatus.FINISHED_ABORTED)
                aborted.add(ab_decode.request_id)
        for s, r in sess:
            seqs[s] = list(r.all_token_ids)
        del sess, others, ab_prefill, ab_decode, r
        SAMPLE_KEYS.clear()
        _toks.clear()
        recs.append(measure(b, f"c={c}", {"x": c, "drain": drained_check(b), "aborted": len(aborted)},
                            files=c == args.cycles, full=c % 10 == 0 or c == 1))


# --------------------------------------------------------------------- main
def main():
    layout_nb = json.load(open(os.path.join(os.path.dirname(__file__), "..", "layouts",
                                            LAYOUTS[args.layout]["source"])))["num_blocks"]
    nb = args.num_blocks or layout_nb
    head = git_head(args.tree)
    recs: list = []
    meta = {"tree": args.tree, "head": head, "mode": args.mode, "layout": args.layout,
            "scenario": args.scenario, "tm": args.tm, "num_blocks": nb,
            "engine_num_blocks": layout_nb, "python": sys.version.split()[0],
            "platform": platform.platform(), "warm": args.warm,
            "kvcacheblock_bytes": sys.getsizeof(KVCacheBlock(0)),
            "kvcacheblock_slots": list(KVCacheBlock.__slots__)}
    t0 = time.time()
    gc.collect()
    rss0 = rss_bytes()
    heap0 = tracemalloc.get_traced_memory()[0] if args.tm else None
    if args.scenario == "prefix":
        sc_prefix(recs, nb)
        b = None
    else:
        b = Bench(nb)
        meta.update(resolved=b.resolved, coordinator=b.coordinator, a=b.a,
                    sizes=list(sizes(b)))
        recs.append(measure(b, "constructed", {"x": 0}, files=True))
        recs[-1]["construct_rss_delta"] = recs[-1]["rss"] - rss0
        if args.tm:
            recs[-1]["construct_heap_delta"] = recs[-1]["heap_total"] - heap0
        if args.scenario == "branches":
            sc_branches(b, recs)
        elif args.scenario == "turns":
            sc_turns(b, recs)
        elif args.scenario == "capacity":
            sc_capacity(b, recs)
        elif args.scenario == "churn":
            sc_churn(b, recs)
        if args.scenario != "static":
            meta["drain"] = drained_check(b)
            meta["reset"] = reset_check(b)
            recs.append(measure(b, "after_reset", {"x": -1}, files=True))
    if b is not None:
        meta.update(resolved=b.resolved, coordinator=b.coordinator)
    meta["elapsed_s"] = round(time.time() - t0, 1)
    json.dump({"meta": meta, "records": recs}, open(args.out, "w"))
    print("DONE", args.out, meta.get("resolved"), meta["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
