"""Markdown tables for the PR from results/summary/summary.json and the count pass."""

import glob
import json
import sys

root = sys.argv[1]
rows = json.load(open(f"{root}/results/summary/summary.json"))
counts = {}
for f in glob.glob(f"{root}/results/count/*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        arm = r["arm"].split("-", 1)[1]
        counts[(r["layout"], r["workload"], arm)] = r
ARM = {"main": "base-native", "block": "cand-block", "auto": "cand-auto"}
LAYOUT = {"fa": "Full attention (Qwen3-8B)", "fa_kda": "KDA + MLA (GLM-5.3-Flash)",
          "fa_swa": "Sliding window + full (gpt-oss-20b)"}
WL = {"W1": "W1 cold 128K", "W2": "W2 exact hit", "W3a": "W3 fork, aligned, no checkpoint",
      "W3u": "W3 fork, unaligned, no checkpoint", "W3ca": "W3 fork, aligned, checkpoint",
      "W3cu": "W3 fork, unaligned, checkpoint", "W4": "W4 4 sessions x 3 turns",
      "W5f2": "W5 fork x2", "W5f32": "W5 fork x32", "W6p": "W6 pressure",
      "W6c": "W6 same trace, no pressure"}
ORDER = list(WL)

checks = []
for row in rows:
    for a in ("main", "block", "auto"):
        s = row[a]
        if len(s["trace_digests"]) != 1 or len(s["layout_digest"]) != 1 or s["preemptions"] != [0]:
            checks.append((row["layout"], row["workload"], a))
    digests = {row[a]["layout_digest"][0] for a in ("main", "main_aa", "block", "auto")}
    if len(digests) != 1:
        checks.append((row["layout"], row["workload"], "layout differs"))
print("<!-- consistency problems:", checks, "-->")


def d(row, k):
    x = row[k]
    return f"{(x['ratio'] - 1) * 100:+.1f}% ({x['abs_ms_per_req'] * 1e3:+.0f} µs)"


rows.sort(key=lambda r: (list(LAYOUT).index(r["layout"]), ORDER.index(r["workload"])))
print("| Layout | Workload | Main | PR block | PR auto | Block vs Main | Auto vs Block | Auto vs Main | A/A (Main vs Main) |")
print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for row in rows:
    v = lambda a: f"{row[a]['cpu_per_req_ms']:.2f}"  # noqa: E731
    print(f"| {LAYOUT[row['layout']]} | {WL[row['workload']]} | {v('main')} | {v('block')} | {v('auto')} "
          f"| {d(row, 'block_vs_main')} | {d(row, 'auto_vs_block')} | {d(row, 'auto_vs_main')} | {d(row, 'aa')} |")

print()
print("| Layout | Workload | Arm | Mode | CPU ms/req (IQR) | CPU µs/step | Step wall p50 / p95 / p99 µs (steps) | Steps/rep | Requests | Cached / recomputed tokens | Cached blocks evicted | Snapshots removed |")
print("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for row in rows:
    for a in ("main", "block", "auto"):
        s = row[a]
        c = counts.get((row["layout"], row["workload"], ARM[a]))
        ev = c["counters"]["cached_blocks_evicted"] if c else "?"
        sn = (c["counters"].get("snapshots_deleted", 0) + c["counters"].get("snapshot_states_dropped", 0)) if c and a == "auto" and s["resolved_mode"] == ["snapshot"] else "–"
        small = "†" if s["n_step_samples"] < 1000 else ""
        lo, hi = s["cpu_per_req_ms_iqr"]
        print(f"| {row['layout']} | {row['workload']} | {a} | {s['resolved_mode'][0]} | {s['cpu_per_req_ms']:.3f} ({lo:.3f}–{hi:.3f}) "
              f"| {s['cpu_per_step_us']:.0f} | {s['wall_p50_us']:.0f} / {s['wall_p95_us']:.0f} / {s['wall_p99_us']:.0f}{small} ({s['n_step_samples']}) "
              f"| {s['steps'][0]} | {s['requests']} | {s['cached_tokens']:,} / {s['recomputed_tokens']:,} | {ev} | {sn} |")
