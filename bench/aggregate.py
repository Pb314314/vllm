"""Summarize CPU-01 raw records into per-case tables.

Per case and arm: median over repetitions of scheduler CPU per request and
per step, total scheduler CPU, pooled step wall-time percentiles, steps,
requests, cached and recomputed tokens. Deltas use the ratio of medians with
a 95% bootstrap interval over repetitions (10,000 resamples, fixed seed).

  python aggregate.py results/time/*.jsonl --out results/summary
"""

import argparse
import collections
import glob
import json
import os
import random
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", required=True)
args = ap.parse_args()

ARM_ORDER = ["base-native", "base2-native", "cand-block", "cand-auto"]


def arm_name(rec):
    # "a1-base-native" -> second base copy is the A/A control.
    label = rec["arm"]
    idx, rest = label.split("-", 1)
    if rest == "base-native" and idx != "a0":
        return "base2-native"
    return rest


recs = collections.defaultdict(list)
files = [f for pat in args.files for f in glob.glob(pat)]
for path in files:
    for line in open(path):
        r = json.loads(line)
        if r["kind"] != "time":
            continue
        r["run"] = os.path.basename(os.path.dirname(os.path.abspath(path)))
        recs[(r["layout"], r["workload"], arm_name(r))].append(r)


def med(xs):
    return statistics.median(xs)


def boot_ratio(a, b, n=10000, seed=0):
    """95% interval of median(b) / median(a), resampling repetitions."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        sa = [a[rng.randrange(len(a))] for _ in a]
        sb = [b[rng.randrange(len(b))] for _ in b]
        out.append(med(sb) / med(sa))
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n) - 1]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


summary = {}
for key, rs in sorted(recs.items()):
    layout, wl, arm = key
    per_req = [r["sched_cpu_ns"] / r["n_requests"] for r in rs]
    per_step = [r["cpu_ns_total"] / r["n_steps"] for r in rs]
    total = [r["sched_cpu_ns"] for r in rs]
    walls = [s[1] for r in rs for s in r["steps"]]
    reqs0 = rs[0]["requests"]
    s = {
        "n_reps": len(rs),
        "rounds": sorted({r["round"] for r in rs}),
        "resolved_mode": sorted({r["resolved_mode"] for r in rs}),
        "coordinator": sorted({r["coordinator"] for r in rs}),
        "tree_head": sorted({r["tree_head"] for r in rs}),
        "num_blocks": sorted({r["num_blocks"] for r in rs}),
        "layout_digest": sorted({r["layout_digest"] for r in rs}),
        "trace_digests": sorted({r["trace_digest"] for r in rs}),
        "cpu_per_req_ms": med(per_req) / 1e6,
        "cpu_per_req_ms_iqr": [pct(per_req, 0.25) / 1e6, pct(per_req, 0.75) / 1e6],
        "cpu_per_req_ms_cv": statistics.pstdev(per_req) / statistics.mean(per_req),
        "cpu_per_step_us": med(per_step) / 1e3,
        "cpu_total_ms": med(total) / 1e6,
        "add_request_cpu_us": med([r["add_cpu_ns"] for r in rs]) / 1e3,
        "request_build_ms": med([r["request_build_ns"] for r in rs]) / 1e6,
        "n_step_samples": len(walls),
        "wall_p50_us": pct(walls, 0.5) / 1e3,
        "wall_p95_us": pct(walls, 0.95) / 1e3,
        "wall_p99_us": pct(walls, 0.99) / 1e3,
        "p99_small_sample": len(walls) < 1000,
        "steps": sorted({r["n_steps"] for r in rs}),
        "requests": rs[0]["n_requests"],
        "tokens_scheduled": sorted({r["tokens"] for r in rs}),
        "cached_tokens": sum(x["cached"] for x in reqs0),
        "recomputed_tokens": sum(x["recomputed"] for x in reqs0),
        "prompt_tokens": sum(x["prompt"] for x in reqs0),
        "preemptions": sorted({r["preemptions"] for r in rs}),
        "per_request": [
            {k: x[k] for k in x if k != "status"} for x in reqs0
        ],
        "_per_req": per_req,
        "_runs": {run: [r["sched_cpu_ns"] / r["n_requests"] for r in rs if r["run"] == run]
                  for run in sorted({r["run"] for r in rs})},
        "n_runs": len({r["run"] for r in rs}),
    }
    summary[key] = s

rows = []
cases = sorted({(k[0], k[1]) for k in summary})
for layout, wl in cases:
    get = lambda arm: summary.get((layout, wl, arm))  # noqa: E731
    a, a2, b, c = (get(x) for x in ARM_ORDER)
    row = {"layout": layout, "workload": wl}
    for name, s in (("main", a), ("main_aa", a2), ("block", b), ("auto", c)):
        if s is None:
            continue
        row[name] = {k: v for k, v in s.items() if not k.startswith("_")}
    for label, x, y in (("aa", a, a2), ("block_vs_main", a, b),
                        ("auto_vs_block", b, c), ("auto_vs_main", a, c)):
        if x is None or y is None:
            continue
        lo, hi = boot_ratio(x["_per_req"], y["_per_req"])
        row[label] = {
            "ratio": y["cpu_per_req_ms"] / x["cpu_per_req_ms"],
            "ci95": [lo, hi],
            "abs_ms_per_req": y["cpu_per_req_ms"] - x["cpu_per_req_ms"],
            "per_run_ratio": [med(y["_runs"][k]) / med(x["_runs"][k])
                              for k in sorted(x["_runs"]) if k in y["_runs"]],
        }
    rows.append(row)

os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "summary.json"), "w") as f:
    json.dump(rows, f, indent=1)


def fmt_delta(d):
    if d is None:
        return "–"
    runs = "/".join(f"{(r - 1) * 100:+.0f}" for r in d["per_run_ratio"])
    return (f"{(d['ratio'] - 1) * 100:+.1f}% ({d['abs_ms_per_req']:+.3f} ms) "
            f"runs {runs}")


lines = [
    "| Layout | Workload | Main | PR block | PR auto | Block vs Main | Auto vs Block "
    "| Auto vs Main | A/A |",
    "| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |",
]
for row in rows:
    v = lambda k: f"{row[k]['cpu_per_req_ms']:.3f}" if k in row else "–"  # noqa: E731
    lines.append(
        f"| {row['layout']} | {row['workload']} | {v('main')} | {v('block')} | "
        f"{v('auto')} | {fmt_delta(row.get('block_vs_main'))} | "
        f"{fmt_delta(row.get('auto_vs_block'))} | {fmt_delta(row.get('auto_vs_main'))} | "
        f"{fmt_delta(row.get('aa'))} |"
    )
open(os.path.join(args.out, "table.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
