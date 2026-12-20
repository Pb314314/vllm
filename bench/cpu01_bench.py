"""CPU-01: scheduler CPU overhead of prefix caching modes (no GPU, no model).

Drives the production `Scheduler`, `KVCacheManager`, coordinators,
`BlockPool` and (in the candidate) `SnapshotCache` of the tree on
PYTHONPATH. Model execution is replaced by a `ModelRunnerOutput` that samples
a deterministic token for every request that finished its prompt this step.

Timed per step (`--kind time`): `Scheduler.schedule()` and
`Scheduler.update_from_output()`, plus `Scheduler.add_request()`, with
`time.thread_time_ns` (scheduler thread CPU) and `time.perf_counter_ns`
(wall). Not timed: `Request` construction (including prompt block hashing),
token generation, building the `ModelRunnerOutput`, scheduler construction,
cache priming and validation.

Kinds:
  time     uninstrumented; the numbers for the overhead table.
  count    same trace with counting wrappers: evictions, cached blocks
           dropped, snapshot nodes removed, per-step trace digest.
  profile  inclusive thread-CPU timers on cache entry points (nested;
           do not sum across levels).
  cprofile cProfile of the measured repetitions.

Usage (one process per tree, layout and mode):
  PYTHONPATH=<tree> python cpu01_bench.py --tree <tree> --mode {native,block,auto}
      --layout <name> --workloads W1,W2,... --warmup 5 --reps 5 --out f.jsonl
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from math import gcd, lcm

ap = argparse.ArgumentParser()
ap.add_argument("--tree", required=True, help="checkout on PYTHONPATH")
ap.add_argument("--mode", required=True, choices=["native", "block", "auto", "snapshot"])
ap.add_argument("--layout", required=True)
ap.add_argument("--workloads", default="W1,W2,W3a,W3u,W3ca,W3cu,W4,W5f2,W5f32,W6p,W6c")
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--round", type=int, default=0)
ap.add_argument("--arm", default="", help="arm label from run_matrix.py")
ap.add_argument("--kind", default="time", choices=["time", "count", "profile", "cprofile"])
ap.add_argument("--budgets", default=None, help="budgets JSON (num_blocks per case)")
ap.add_argument("--calibrate", action="store_true", help="print block usage only")
ap.add_argument("--lockstep", action="store_true",
                help="wait for a line on stdin before each repetition (run_lockstep.py)")
ap.add_argument("--scale", type=float, default=1.0, help="token scale (smoke only)")
ap.add_argument("--out", required=True)
args = ap.parse_args()

# The stand-in ModelConfig (opt-125m) caps max_model_len at 2048.
os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"

import vllm  # noqa: E402

assert os.path.realpath(vllm.__file__).startswith(os.path.realpath(args.tree)), (
    vllm.__file__,
    args.tree,
)

from layouts import LAYOUTS, describe_groups  # noqa: E402
from tests.v1.core.utils import create_scheduler  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import get_hash_fn_by_name  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
)
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.kv_cache_interface import KVCacheConfig  # noqa: E402
from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402
from vllm.v1.request import Request  # noqa: E402

TT = time.thread_time_ns
PC = time.perf_counter_ns
K = 1024
MAX_MODEL_LEN = 256 * K
CHUNK = 16 * K
VOCAB = 50000


def git_head(tree: str) -> str:
    return subprocess.check_output(["git", "-C", tree, "rev-parse", "HEAD"]).decode().strip()


def S(n: int) -> int:
    """Scale token counts for smoke runs only."""
    return max(1, int(n * args.scale))


# --------------------------------------------------------------- scheduler
class Bench:
    """One scheduler for one repetition."""

    def __init__(self, num_blocks: int):
        self.groups = LAYOUTS[args.layout]["groups"]()
        groups = self.groups
        base = create_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            num_blocks=num_blocks,
            max_num_batched_tokens=CHUNK,
            max_num_seqs=128,
            max_model_len=MAX_MODEL_LEN,
        )
        vc = base.vllm_config
        cc = vc.cache_config
        if args.mode != "native":
            assert hasattr(cc, "prefix_caching_mode"), "tree has no prefix_caching_mode"
            cc.prefix_caching_mode = args.mode
        else:
            assert not hasattr(cc, "prefix_caching_mode"), "native mode is for the base"
        extra = LAYOUTS[args.layout].get("cache_config", {})
        for k, v in extra.items():
            setattr(cc, k, v)
        block_sizes = [g.block_size for g in groups]
        scheduler_block_size = lcm(*block_sizes)
        hash_block_size = LAYOUTS[args.layout].get("hash_block_size") or gcd(*block_sizes)
        kcc = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=groups,
            prefix_cache_retention_interval=0,
        )
        kcc.hash_block_size = hash_block_size
        kcc.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
            kcc, vc, scheduler_block_size, hash_block_size
        )
        self.hash_fn = get_hash_fn_by_name(cc.prefix_caching_hash_algo)
        init_none_hash(self.hash_fn)
        self.sched = Scheduler(
            vllm_config=vc,
            kv_cache_config=kcc,
            structured_output_manager=base.structured_output_manager,
            block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            collect_stats=True,
        )
        self.hash_block_size = hash_block_size
        self.scheduler_block_size = scheduler_block_size
        self.num_blocks = num_blocks
        mgr = self.sched.kv_cache_manager
        self.resolved = (
            "snapshot" if getattr(mgr, "snapshot_cache", None) is not None else "block"
        )
        self.coordinator = type(mgr.coordinator).__name__
        self.block_hasher = get_request_block_hasher(hash_block_size, self.hash_fn)
        self.next_id = 0
        self.steps: list[tuple[int, int, int]] = []  # (cpu_ns, wall_ns, num_tokens)
        self.add_cpu = 0
        self.add_wall = 0
        self.build_ns = 0  # request construction incl. prompt hashing
        self.digest = hashlib.sha256()
        self.preemptions = 0
        self.timing = False
        self.finished: dict[str, Request] = {}
        self.requests: dict[str, Request] = {}
        # Tokens a request starts from when first scheduled (prefix hit).
        self.first_hit: dict[str, int] = {}

    # Not timed: construction hashes the prompt.
    def make(self, tokens: list[int], max_tokens: int) -> Request:
        t = PC()
        r = Request(
            request_id=f"r{self.next_id}",
            prompt_token_ids=tokens,
            sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
            pooling_params=None,
            block_hasher=self.block_hasher,
        )
        self.build_ns += PC() - t
        self.next_id += 1
        self.requests[r.request_id] = r
        return r

    def add(self, r: Request) -> None:
        c, w = TT(), PC()
        self.sched.add_request(r)
        c2, w2 = TT(), PC()
        if self.timing:
            self.add_cpu += c2 - c
            self.add_wall += w2 - w

    def step(self) -> None:
        sched = self.sched
        c0, w0 = TT(), PC()
        out = sched.schedule()
        c1, w1 = TT(), PC()
        # Simulated model execution (not timed).
        req_ids = list(out.num_scheduled_tokens)
        sampled = []
        for rid in req_ids:
            r = sched.requests.get(rid)
            if r is not None and r.num_computed_tokens >= r.num_tokens:
                sampled.append([sample_token(rid, len(r.output_token_ids))])
            else:
                sampled.append([])
        mro = ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled)
        c2, w2 = TT(), PC()
        sched.update_from_output(out, mro)
        c3, w3 = TT(), PC()
        n = out.total_num_scheduled_tokens
        self.preemptions += len(getattr(out, "preempted_req_ids", None) or ())
        if self.timing:
            self.steps.append((c1 - c0 + c3 - c2, w1 - w0 + w3 - w2, n))
        for nr in out.scheduled_new_reqs:
            self.first_hit.setdefault(nr.req_id, nr.num_computed_tokens)
        self.digest.update(repr(sorted(out.num_scheduled_tokens.items())).encode())

    def run_until_idle(self, limit: int = 100000) -> None:
        for _ in range(limit):
            if not self.sched.requests:
                return
            self.step()
        raise RuntimeError("scheduler did not drain")

    def check_drained(self) -> None:
        sched = self.sched
        assert not sched.requests and not sched.running and not sched.waiting
        pool = sched.kv_cache_manager.block_pool
        leaked = [b.block_id for b in pool.blocks if b.ref_cnt and not b.is_null]
        assert not leaked, f"blocks still referenced: {leaked[:8]}"
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1

    def used_blocks(self) -> int:
        """Blocks ever handed out (never-used blocks sit at the free queue head)."""
        pool = self.sched.kv_cache_manager.block_pool
        return sum(1 for b in pool.blocks if b.block_hash is not None or b.ref_cnt)


_sample_cache: dict[tuple[str, int], int] = {}


def sample_token(rid: str, idx: int) -> int:
    return SAMPLER.token(rid, idx)


class Sampler:
    """Output token `idx` of a request depends only on its stable key."""

    def __init__(self):
        self.keys: dict[str, str] = {}

    def token(self, rid: str, idx: int) -> int:
        key = self.keys.get(rid, rid)
        h = hashlib.blake2b(f"{key}:{idx}".encode(), digest_size=4).digest()
        return int.from_bytes(h, "little") % VOCAB


SAMPLER = Sampler()


_toks: dict[tuple[str, int], tuple[int, ...]] = {}


def toks(seed: str, n: int) -> list[int]:
    key = (seed, n)
    if key not in _toks:
        rng = random.Random(seed)
        _toks[key] = tuple(rng.randrange(VOCAB) for _ in range(n))
    return list(_toks[key])


# ---------------------------------------------------------------- workloads
@dataclass
class Case:
    name: str
    num_blocks: int
    run: object  # callable(bench, rep) -> dict of request-level facts
    prime: object = None  # callable(bench) run before timing
    meta: dict = field(default_factory=dict)


def lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class History:
    """Previously computed token sequences, for recomputation accounting."""

    def __init__(self):
        self.seqs: list[list[int]] = []

    def best(self, prompt: list[int]) -> int:
        return max((lcp(prompt, s) for s in self.seqs), default=0)

    def add(self, r: Request) -> None:
        # The last sampled token is never fed back, so it has no KV.
        self.seqs.append(list(r.all_token_ids)[:-1])


def submit(b: Bench, hist: History, items: list[tuple[str, list[int], int]]):
    """Build (untimed) and add requests. Returns facts per request."""
    reqs = []
    for key, prompt, max_tokens in items:
        r = b.make(prompt, max_tokens)
        SAMPLER.keys[r.request_id] = key
        reqs.append((r, hist.best(prompt)))
    for r, _ in reqs:
        b.add(r)
    return reqs


def facts(reqs, hist: History, b: "Bench") -> list[dict]:
    out = []
    for r, prev in reqs:
        cached = b.first_hit[r.request_id]
        computed_prompt = r.num_prompt_tokens - cached
        new_input = r.num_prompt_tokens - prev
        out.append(
            {
                "prompt": r.num_prompt_tokens,
                "output": len(r.output_token_ids),
                "cached": cached,
                "prev_computed_prefix": prev,
                "recomputed": max(0, computed_prompt - new_input),
                "status": str(r.status),
            }
        )
        hist.add(r)
    return out


def w_cold(b: Bench, rep: int):
    hist = History()
    reqs = submit(b, hist, [("cold", toks("w1", S(128 * K)), 1)])
    b.run_until_idle()
    return facts(reqs, hist, b)


def prime_long(b: Bench, hist: History, n: int, key: str = "a"):
    reqs = submit(b, hist, [(key, toks("prefix", n), 1)])
    b.run_until_idle()
    facts(reqs, hist, b)


def w_warm(b: Bench, rep: int, hist: History):
    reqs = submit(b, hist, [("b", toks("prefix", S(128 * K)), 1)])
    b.run_until_idle()
    return facts(reqs, hist, b)


def w_partial(offset_fn):
    def run(b: Bench, rep: int, hist: History):
        shared = offset_fn(b)
        prompt = toks("prefix", S(128 * K))[:shared] + toks("fork", S(128 * K) - shared)
        reqs = submit(b, hist, [("p", prompt, 1)])
        b.run_until_idle()
        f = facts(reqs, hist, b)
        f[0]["shared_tokens"] = shared
        return f

    return run


def prime_fork_checkpoint(b: Bench, hist: History):
    """A finished request ending at the fork leaves a recovery point there."""
    prime_long(b, hist, S(64 * K), key="a1")
    prime_long(b, hist, S(128 * K), key="a2")


def aligned_fork(b: Bench) -> int:
    a = b.scheduler_block_size
    return (S(64 * K) // a) * a


def unaligned_fork(b: Bench) -> int:
    a = b.scheduler_block_size
    return (S(64 * K) // a) * a + a // 2 + 3


def w_multiturn(b: Bench, rep: int):
    hist = History()
    out = []
    sessions = 4
    prev: dict[int, Request] = {}
    turn_steps = []
    for turn in range(3):
        items = []
        for s in range(sessions):
            if turn == 0:
                prompt = toks(f"s{s}:sys", S(112 * K))
            else:
                p = prev[s]
                prompt = list(p.all_token_ids) + toks(f"s{s}:u{turn}", S(4 * K))
            items.append((f"s{s}:t{turn}", prompt, 256))
        n0 = len(b.steps)
        reqs = submit(b, hist, items)
        b.run_until_idle()
        turn_steps.append(len(b.steps) - n0)
        for s, (r, _) in enumerate(reqs):
            prev[s] = r
        f = facts(reqs, hist, b)
        for x in f:
            x["turn"] = turn
        out += f
    return out


def w_fork(fanout: int):
    def run(b: Bench, rep: int, hist: History):
        sys_p = toks("system", S(64 * K))
        items = [
            (f"br{i}", sys_p + toks(f"branch{i}", S(4 * K)), 64) for i in range(fanout)
        ]
        reqs = submit(b, hist, items)
        b.run_until_idle()
        return facts(reqs, hist, b)

    return run


def prime_fork(b: Bench, hist: History):
    sys_p = toks("system", S(64 * K))
    reqs = submit(b, hist, [("br-prime", sys_p + toks("branch-prime", S(4 * K)), 16)])
    b.run_until_idle()
    facts(reqs, hist, b)


def w_pressure(b: Bench, rep: int):
    """Eight 32K-token conversations, one request at a time. Pass 1 sends
    each first turn; pass 2, in reverse order, extends each with its output
    and 1K new tokens. Under a small block budget, pass 1 already evicts."""
    hist = History()
    out = []
    n = 8
    first: dict[int, Request] = {}
    order = [(0, k) for k in range(n)] + [(1, k) for k in reversed(range(n))]
    for p, k in order:
        if p == 0:
            prompt = toks(f"ev{k}", S(32 * K))
        else:
            prompt = list(first[k].all_token_ids) + toks(f"ev{k}:u1", S(1 * K))
        reqs = submit(b, hist, [(f"ev{k}:p{p}", prompt, 16)])
        b.run_until_idle()
        if p == 0:
            first[k] = reqs[0][0]
        f = facts(reqs, hist, b)
        f[0]["pass"] = p
        out += f
    return out


def cases(budgets: dict) -> list[Case]:
    def nb(name):
        return budgets[args.layout][name]

    hist_cases = []
    return [
        Case("W1", nb("W1"), w_cold),
        Case("W2", nb("W2"), w_warm, prime=lambda b, h: prime_long(b, h, S(128 * K))),
        Case(
            "W3a",
            nb("W3a"),
            w_partial(aligned_fork),
            prime=lambda b, h: prime_long(b, h, S(128 * K)),
        ),
        Case(
            "W3u",
            nb("W3u"),
            w_partial(unaligned_fork),
            prime=lambda b, h: prime_long(b, h, S(128 * K)),
        ),
        Case(
            "W3ca",
            nb("W3a"),
            w_partial(aligned_fork),
            prime=prime_fork_checkpoint,
        ),
        Case(
            "W3cu",
            nb("W3u"),
            w_partial(unaligned_fork),
            prime=prime_fork_checkpoint,
        ),
        Case("W4", nb("W4"), w_multiturn),
        Case("W5f2", nb("W5f2"), w_fork(2), prime=prime_fork),
        Case("W5f32", nb("W5f32"), w_fork(32), prime=prime_fork),
        Case("W6p", nb("W6p"), w_pressure),
        Case("W6c", nb("W6c"), w_pressure),
    ] + hist_cases


# ----------------------------------------------------------- instrumentation
class Counters:
    def __init__(self):
        self.n: dict[str, int] = {}
        self.cpu: dict[str, int] = {}

    def wrap(self, obj, name, label, count_true=False, timed=False):
        fn = getattr(obj, name, None)
        if fn is None:
            return
        n, cpu = self.n, self.cpu
        n.setdefault(label, 0)
        if timed:
            cpu.setdefault(label, 0)

        if count_true:

            def w(*a, **k):
                r = fn(*a, **k)
                if r:
                    n[label] += 1
                return r
        elif timed:

            def w(*a, **k):
                t = TT()
                try:
                    return fn(*a, **k)
                finally:
                    cpu[label] += TT() - t
                    n[label] += 1
        else:

            def w(*a, **k):
                n[label] += 1
                return fn(*a, **k)

        setattr(obj, name, w)


def instrument(b: Bench, kind: str) -> Counters:
    c = Counters()
    mgr = b.sched.kv_cache_manager
    coord = mgr.coordinator
    pool = mgr.block_pool
    snap = getattr(mgr, "snapshot_cache", None)
    if kind == "count":
        c.wrap(pool, "_maybe_evict_cached_block", "cached_blocks_evicted", count_true=True)
        c.wrap(pool, "get_new_blocks", "get_new_blocks")
        if snap is not None:
            c.wrap(snap, "evict", "snapshot_evict_calls")
            c.wrap(snap, "_delete", "snapshots_deleted")
            c.wrap(snap, "_drop_state", "snapshot_states_dropped")
            c.wrap(snap, "_last_resort", "snapshot_last_resort")
            c.wrap(snap, "on_uncached", "snapshot_on_uncached")
            c.wrap(pool, "_reclaim_cache_held", "pool_reclaim_cache_held")
    elif kind == "profile":
        t = dict(timed=True)
        c.wrap(mgr, "get_computed_blocks", "lookup: KVCacheManager.get_computed_blocks", **t)
        c.wrap(mgr, "allocate_slots", "alloc: KVCacheManager.allocate_slots", **t)
        c.wrap(mgr, "free", "release: KVCacheManager.free", **t)
        c.wrap(coord, "cache_blocks", "commit: coordinator.cache_blocks", **t)
        c.wrap(coord, "find_longest_cache_hit", "lookup: coordinator.find_longest_cache_hit", **t)
        c.wrap(coord, "allocate_new_computed_blocks", "alloc: coordinator.allocate_new_computed_blocks", **t)
        c.wrap(coord, "allocate_new_blocks", "alloc: coordinator.allocate_new_blocks", **t)
        c.wrap(pool, "get_new_blocks", "alloc: BlockPool.get_new_blocks", **t)
        c.wrap(pool, "touch", "alloc: BlockPool.touch", **t)
        c.wrap(pool, "free_blocks", "release: BlockPool.free_blocks", **t)
        c.wrap(pool, "cache_full_blocks", "commit: BlockPool.cache_full_blocks", **t)
        c.wrap(pool, "_maybe_evict_cached_block", "evict: BlockPool._maybe_evict_cached_block", **t)
        c.wrap(mgr, "remove_skipped_blocks", "other: KVCacheManager.remove_skipped_blocks", **t)
        c.wrap(mgr, "new_step_starts", "other: KVCacheManager.new_step_starts", **t)
        if snap is not None:
            c.wrap(snap, "match", "lookup: SnapshotCache.match", **t)
            c.wrap(snap, "acquire", "acquire: SnapshotCache.acquire", **t)
            c.wrap(snap, "commit", "commit: SnapshotCache.commit", **t)
            c.wrap(coord, "_commit_snapshots", "commit: SnapshotKVCacheCoordinator._commit_snapshots", **t)
            c.wrap(coord, "_finish_request", "release: SnapshotKVCacheCoordinator._finish_request", **t)
            c.wrap(snap, "finish_request", "release: SnapshotCache.finish_request", **t)
            c.wrap(snap, "evict", "evict: SnapshotCache.evict", **t)
            c.wrap(pool, "release_cache_held", "evict: BlockPool.release_cache_held", **t)
    return c


# ---------------------------------------------------------------- execution
def env_info() -> dict:
    cpu = ""
    try:
        cpu = subprocess.check_output(["lscpu"]).decode()
        cpu = next(l for l in cpu.splitlines() if "Model name" in l).split(":", 1)[1].strip()
    except Exception:
        pass
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_model": cpu,
        "affinity": sorted(os.sched_getaffinity(0)),
        "vllm_file": vllm.__file__,
        "gc_threshold": gc.get_threshold(),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("VLLM_", "PYTHON", "OMP", "CUDA_VISIBLE"))},
    }


def summarize_steps(steps):
    cpu = sorted(s[0] for s in steps)
    wall = sorted(s[1] for s in steps)

    def pct(xs, p):
        if not xs:
            return None
        return xs[min(len(xs) - 1, int(p * len(xs)))]

    return {
        "n_steps": len(steps),
        "cpu_ns_total": sum(cpu),
        "wall_ns_total": sum(wall),
        "wall_p50": pct(wall, 0.5),
        "wall_p95": pct(wall, 0.95),
        "wall_p99": pct(wall, 0.99),
        "cpu_p50": pct(cpu, 0.5),
        "tokens": sum(s[2] for s in steps),
    }


def run_case(case: Case, rep: int, measured: bool, fout, head: str, env: dict):
    b = Bench(case.num_blocks)
    hist = History()
    touched: set[int] = set()
    if args.calibrate:
        pool = b.sched.kv_cache_manager.block_pool
        get_new = pool.get_new_blocks

        def tracking(n, *a, **k):
            out = get_new(n, *a, **k)
            touched.update(x.block_id for x in out)
            return out

        pool.get_new_blocks = tracking
    if case.prime is not None:
        case.prime(b, hist)
        b.check_drained()
    counters = instrument(b, args.kind) if args.kind in ("count", "profile") else None
    gc.collect()
    gc.freeze()
    b.timing = True
    b.digest = hashlib.sha256()
    prof = None
    if args.kind == "cprofile" and measured:
        import cProfile

        prof = cProfile.Profile(time.thread_time_ns, 1e-9)
        prof.enable()
    if case.prime is not None:
        f = case.run(b, rep, hist)
    else:
        f = case.run(b, rep)
    if prof is not None:
        prof.disable()
    b.timing = False
    gc.unfreeze()
    b.check_drained()
    if args.calibrate:
        print(json.dumps({"case": case.name, "used_blocks": len(touched),
                          "num_blocks": case.num_blocks}), flush=True)
    if not measured:
        return
    steps = b.steps
    rec = {
        "tree_head": head,
        "mode": args.mode,
        "resolved_mode": b.resolved,
        "coordinator": b.coordinator,
        "layout": args.layout,
        "layout_digest": hashlib.sha256(describe_groups(b.groups).encode()).hexdigest()[:16],
        "hash_block_size": b.hash_block_size,
        "scheduler_block_size": b.scheduler_block_size,
        "num_blocks": case.num_blocks,
        "workload": case.name,
        "kind": args.kind,
        "round": args.round,
        "arm": args.arm,
        "rep": rep,
        "scale": args.scale,
        "requests": f,
        "n_requests": len(f),
        "add_cpu_ns": b.add_cpu,
        "add_wall_ns": b.add_wall,
        "request_build_ns": b.build_ns,
        "preemptions": b.preemptions,
        "trace_digest": b.digest.hexdigest()[:16],
        "steps": [list(s) for s in steps] if args.kind == "time" else None,
        **summarize_steps(steps),
        "env": env if rep == 0 else None,
    }
    rec["sched_cpu_ns"] = rec["cpu_ns_total"] + b.add_cpu
    rec["sched_wall_ns"] = rec["wall_ns_total"] + b.add_wall
    if counters is not None:
        rec["counters"] = counters.n
        rec["op_cpu_ns"] = counters.cpu
    if prof is not None:
        import pstats

        path = args.out.replace(".jsonl", f".{case.name}.r{rep}.prof")
        prof.dump_stats(path)
        rec["prof"] = path
    fout.write(json.dumps(rec) + "\n")
    fout.flush()


def main():
    head = git_head(args.tree)
    env = env_info()
    budgets = json.load(open(args.budgets)) if args.budgets else None
    if budgets is None:
        budgets = {args.layout: {k: 20000 for k in
                                 ["W1", "W2", "W3a", "W3u", "W4", "W5f2", "W5f32", "W6p", "W6c"]}}
    wanted = args.workloads.split(",")
    with open(args.out, "a") as fout:
        for case in cases(budgets):
            if case.name not in wanted:
                continue
            for i in range(args.warmup + args.reps):
                measured = i >= args.warmup
                rep = i - args.warmup if measured else -1 - i
                if args.lockstep:
                    print(f"READY {case.name} {rep}", flush=True)
                    if sys.stdin.readline().strip() != "go":
                        return
                run_case(case, rep, measured, fout, head, env)
                if args.lockstep:
                    print("DONE", flush=True)
            print(f"{args.layout} {args.mode} {case.name} done", file=sys.stderr, flush=True)
        if args.lockstep:
            print("EXIT", flush=True)


if __name__ == "__main__":
    main()
