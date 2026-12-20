"""Median inclusive thread-CPU per repetition for each instrumented operation.

Timers nest (allocate_slots contains cache_blocks, which contains
_commit_snapshots ...). Compare one operation across arms; do not sum rows.

  python profile_table.py "results/profile/*.jsonl" > results/summary/profile.md
"""

import collections
import glob
import json
import statistics
import sys

data = collections.defaultdict(lambda: collections.defaultdict(list))
calls = {}
for pat in sys.argv[1:]:
    for f in glob.glob(pat):
        for line in open(f):
            r = json.loads(line)
            arm = r["arm"].split("-", 1)[1]
            key = (r["layout"], r["workload"])
            data[key][(arm, "_total")].append(r["sched_cpu_ns"])
            for op, ns in r["op_cpu_ns"].items():
                data[key][(arm, op)].append(ns)
                calls[(key, arm, op)] = r["counters"][op]

arms = ["base-native", "cand-block", "cand-auto"]
for key in sorted(data):
    ops = sorted({op for (_, op) in data[key]} - {"_total"})
    print(f"\n### {key[0]} {key[1]}\n")
    print("| Operation (inclusive) | " + " | ".join(f"{a} ms (calls)" for a in arms) + " |")
    print("| --- |" + " ---: |" * len(arms))
    row = ["scheduler total"]
    for a in arms:
        xs = data[key].get((a, "_total"))
        row.append(f"{statistics.median(xs) / 1e6:.3f}" if xs else "–")
    print("| " + " | ".join(row) + " |")
    for op in ops:
        row = [op]
        show = False
        for a in arms:
            xs = data[key].get((a, op))
            if xs is None:
                row.append("–")
                continue
            m = statistics.median(xs) / 1e6
            show |= m >= 0.005
            row.append(f"{m:.3f} ({calls[(key, a, op)]})")
        if show:
            print("| " + " | ".join(row) + " |")
