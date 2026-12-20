"""MEM-01 tables and figures from results/main/*.json and results/gpu/*.json.

  python analyze.py /mnt/data/bopang/mem01 > results/summary/report.md
"""

import glob
import json
import os
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = sys.argv[1]
OUT = os.path.join(R, "results", "summary")
os.makedirs(OUT, exist_ok=True)
LAYOUTS = [("fa", "Full attention (Qwen3-8B)"), ("fa_kda", "KDA + MLA (GLM-5.3-Flash)"),
           ("fa_swa", "Sliding window + full attention (gpt-oss-20b)")]
ARMS = [("base_native", "Main"), ("cand_block", "PR `block`"), ("cand_auto", "PR `auto`")]
COLORS = {"base_native": "#257de0", "cand_block": "#f47230", "cand_auto": "#00b894"}
MARK = {"base_native": "o", "cand_block": "s", "cand_auto": "^"}


def load(L, arm, sc, kind, w=0, rep="r1"):
    f = os.path.join(R, "results", "main", f"{L}_{arm}_{sc}_{kind}_w{w}_{rep}.json")
    return json.load(open(f)) if os.path.exists(f) else None


def kb(x):
    return f"{x / 1024:,.0f}" if x is not None else "–"


def mib(x):
    return f"{x / 2**20:,.1f}" if x is not None else "–"


def sweep_rows(L, arm, sc):
    d = load(L, arm, sc, "tm")
    if d is None:
        return None, None
    recs = d["records"]
    c0 = recs[0]
    rows = [r for r in recs[1:] if r.get("x", -1) not in (-1,) and r["label"] != "after_reset"]
    return d, (c0, rows, recs[-1])


def rss_rows(L, arm, sc):
    out = []
    for rep in ("r1", "r2"):
        d = load(L, arm, sc, "rss", rep=rep)
        if d is None:
            continue
        recs = d["records"]
        out.append({r["label"]: r["rss"] - recs[0]["rss"] for r in recs})
    return out


p = print

# ------------------------------------------------------------------ static
p("## Static: scheduler construction at the engine's num_blocks\n")
p("| Layout | num_blocks | Arm | Python heap of scheduler (MiB) | vs Main (KiB) | bytes per block | `KVCacheBlock` size (B) |")
p("| --- | ---: | --- | ---: | ---: | ---: | ---: |")
for L, name in LAYOUTS:
    base = None
    for arm, an in ARMS:
        d = load(L, arm, "static", "tm")
        if d is None:
            continue
        c = d["records"][0]
        h = c["construct_heap_delta"]
        nb = d["meta"]["num_blocks"]
        if arm == "base_native":
            base = h
        diff = h - base if base is not None else None
        p(f"| {name} | {nb:,} | {an} | {mib(h)} | {kb(diff) if arm != 'base_native' else ''} | "
          f"{(diff / nb if diff is not None and arm != 'base_native' else 0):.1f} | {d['meta']['kvcacheblock_bytes']} |")
p()

# ------------------------------------------------------------- sweeps
figs = {}
for sc, xlab, title in [("branches", "Branches sharing one prefix", "branch count"),
                        ("turns", "Turns per session (16 sessions)", "turns")]:
    p(f"## Sweep: {sc}\n")
    p("Δheap = Python heap allocated by vLLM code and retained after all requests finish, "
      "relative to the empty scheduler (tracemalloc). Index = `sys.getsizeof` walk of the "
      "prefix-cache structures. Blocks = idle cached blocks in the pool (logical, no GPU).\n")
    p("| Layout | Point | Main Δheap KiB | PR `block` Δheap KiB | PR `auto` Δheap KiB | auto − block KiB | snapshots | auto − block per snapshot (B) | idle cached blocks Main / block / auto | snapshot-held blocks | states held | snapshot index KiB | pool index KiB block / auto | RSS Δ MiB Main / block / auto | evicted |")
    p("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (L, name) in zip(axes, LAYOUTS):
        data = {arm: sweep_rows(L, arm, sc) for arm, _ in ARMS}
        rss = {arm: rss_rows(L, arm, sc) for arm, _ in ARMS}
        if any(v[0] is None for v in data.values()):
            continue
        for arm, an in ARMS:
            c0, rows, _ = data[arm][1]
            xs = [r["x"] for r in rows]
            ys = [(r["heap_vllm"] - c0["heap_vllm"]) / 2**20 for r in rows]
            ax.plot(xs, ys, color=COLORS[arm], marker=MARK[arm], lw=2, ms=8 if arm != "cand_auto" else 7,
                    label=an.replace("`", ""), zorder=3 if arm == "cand_auto" else 2)
        ax.set_xscale("log", base=2)
        note = ("PR auto resolves to block mode: all three lines overlap" if L == "fa"
                else "Main and PR block overlap")
        ax.text(0.02, 0.97, note, transform=ax.transAxes, fontsize=8, color="#666666", va="top")
        ax.set_title(name, fontsize=10, color="#191919")
        ax.set_xlabel(xlab, color="#666666")
        ax.set_ylabel("Retained Python heap (MiB)", color="#666666")
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        n = len(data["cand_auto"][1][1])
        for i in range(n):
            vals = {}
            for arm, _ in ARMS:
                c0, rows, _ = data[arm][1]
                vals[arm] = rows[i]
            ra = vals["cand_auto"]
            rb = vals["cand_block"]
            dh = {a: v["heap_vllm"] - data[a][1][0]["heap_vllm"] for a, v in vals.items()}
            diff = dh["cand_auto"] - dh["cand_block"]
            nodes = ra.get("snap", {}).get("nodes")
            per = f"{diff / nodes:,.0f}" if nodes else "–"
            rs = []
            for a, _ in ARMS:
                vv = [r.get(ra["label"]) for r in rss[a] if r.get(ra["label"]) is not None]
                rs.append(mib(statistics.median(vv)) if vv else "–")
            ev = max(v["counters"]["evicted"] for v in vals.values())
            p(f"| {name if i == 0 else ''} | {ra['label']} | {kb(dh['base_native'])} | {kb(dh['cand_block'])} | "
              f"{kb(dh['cand_auto'])} | {kb(diff)} | {nodes if nodes is not None else '–'} | {per} | "
              f"{vals['base_native']['blocks']['idle_cached']:,} / {rb['blocks']['idle_cached']:,} / {ra['blocks']['idle_cached']:,} | "
              f"{ra['blocks']['snapshot_held']:,} | {ra.get('snap', {}).get('state_blocks', '–')} | "
              f"{kb(ra.get('snap_index_bytes'))} | {kb(rb['pool_index_bytes'])} / {kb(ra['pool_index_bytes'])} | "
              f"{' / '.join(rs)} | {ev} |")
    axes[0].legend(frameon=False, loc="center left")
    fig.suptitle(f"MEM-01: retained Python heap vs {title} (CPU simulation, tracemalloc)", fontsize=11)
    fig.tight_layout()
    path = os.path.join(OUT, f"mem01_heap_vs_{sc}.png")
    fig.savefig(path, dpi=130)
    figs[sc] = path
    p()

# ------------------------------------------------------- per-snapshot cost
p("## Per-snapshot cost (least squares over sweep points)\n")
p("| Layout | Sweep | snapshots (max) | slope of (auto − block) Δheap vs snapshots, B/snapshot | index bytes / snapshot | idle-block delta auto − block at max |")
p("| --- | --- | ---: | ---: | ---: | ---: |")
for L, name in LAYOUTS:
    for sc in ("branches", "turns"):
        da, db = sweep_rows(L, "cand_auto", sc), sweep_rows(L, "cand_block", sc)
        if da[0] is None or db[0] is None or da[0]["meta"]["resolved"] != "snapshot":
            continue
        (ca, ra, _), (cb, rb, _) = da[1], db[1]
        xs = [r["snap"]["nodes"] for r in ra]
        ys = [(a["heap_vllm"] - ca["heap_vllm"]) - (b["heap_vllm"] - cb["heap_vllm"]) for a, b in zip(ra, rb)]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        idx = ra[-1]["snap_index_bytes"] / ra[-1]["snap"]["nodes"]
        p(f"| {name} | {sc} | {xs[-1]:,} | {slope:,.0f} | {idx:,.0f} | {ra[-1]['blocks']['idle_cached'] - rb[-1]['blocks']['idle_cached']:+,} |")
p()

# ------------------------------------------------------- heap by file
p("## Retained heap by allocating file at the largest sweep point (KiB, minus the empty scheduler)\n")
for L, name in LAYOUTS:
    for sc, lab in (("branches", "B=1024"), ("turns", "T=32")):
        rows = {}
        for arm, an in ARMS:
            d = load(L, arm, sc, "tm")
            if d is None:
                continue
            recs = d["records"]
            c0 = recs[0]["heap_by_file"]
            last = next(r for r in recs if r["label"] == lab)["heap_by_file"]
            rows[arm] = {f: last.get(f, 0) - c0.get(f, 0) for f in set(last) | set(c0)}
        if len(rows) < 3:
            continue
        files = sorted({f for v in rows.values() for f, s in v.items() if abs(s) > 8 * 1024},
                       key=lambda f: -max(abs(rows[a].get(f, 0)) for a in rows))
        p(f"**{name}, {sc} {lab}**\n")
        p("| File | Main | PR `block` | PR `auto` |\n| --- | ---: | ---: | ---: |")
        for f in files[:8]:
            p(f"| `{f}` | {kb(rows['base_native'].get(f, 0))} | {kb(rows['cand_block'].get(f, 0))} | {kb(rows['cand_auto'].get(f, 0))} |")
        p()

# ------------------------------------------------------------- prefix
p("## Shared-prefix sweep: 64 branches, total prompt fixed\n")
p("| Layout | shared fraction | Main Δheap KiB | PR `block` | PR `auto` | auto − block | snapshots | idle cached blocks Main / block / auto |")
p("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
for L, name in LAYOUTS:
    ds = {arm: load(L, arm, "prefix", "tm") for arm, _ in ARMS}
    if any(v is None for v in ds.values()):
        continue
    for i, ra in enumerate(ds["cand_auto"]["records"]):
        dh = {a: ds[a]["records"][i]["heap_vllm"] - ds[a]["records"][i]["base_heap"] for a in ds}
        p(f"| {name if i == 0 else ''} | {ra['x']} ({ra['shared_tokens']:,}/{ra['total_tokens']:,}) | {kb(dh['base_native'])} | "
          f"{kb(dh['cand_block'])} | {kb(dh['cand_auto'])} | {kb(dh['cand_auto'] - dh['cand_block'])} | "
          f"{ra.get('snap', {}).get('nodes', '–')} | "
          + " / ".join(f"{ds[a]['records'][i]['blocks']['idle_cached']:,}" for a, _ in ARMS) + " |")
p()

# ----------------------------------------------------------- capacity
p("## Capacity: 128 fresh requests (prefix-length prompt, 1,024 outputs) under a fixed block budget\n")
p("| Layout | budget (blocks) | cache before | Arm | idle cached before | max running | running before 1st preemption | preemptions | steps | cached blocks evicted | snapshots removed / states dropped |")
p("| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
for L, name in LAYOUTS:
    for w in (0, 1):
        for arm, an in ARMS:
            d = load(L, arm, "capacity", "rss", w=w)
            if d is None:
                continue
            c = d["records"][1]
            p(f"| {name} | {d['meta']['num_blocks']:,} | {'256 branches retained' if w else 'empty'} | {an} | "
              f"{c['before']['blocks']['idle_cached']:,} | {c['max_running']} | {c['first_preempt_running']} | "
              f"{c['preemptions']} | {c['steps']} | {c['evicted']} | {c['snapshots_deleted']} / {c['states_dropped']} |")
p()

# --------------------------------------------------------------- churn
p("## Reclamation: 60 churn cycles under a tight budget, then reset_prefix_cache()\n")
p("Each cycle: 4 continuing sessions, 8 branches of a system prompt that changes every 10 cycles, "
  "4 cold requests, one abort during prefill, one during decode. Heap = vLLM-allocated Python heap "
  "(tracemalloc, filtered), at cycles 1, 10, ..., 60.\n")
p("| Layout | Arm | revision | budget | heap c1 KiB | heap c10 | heap c60 | slope c10→c60 B/cycle | after reset − empty KiB | max snapshots | max tips | per-cycle drain checks failed | preemptions | evicted | RSS c10 → c60 MiB |")
p("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
churn_fig = plt.figure(figsize=(15, 4.2))
axs = churn_fig.subplots(1, 3)
for ax, (L, name) in zip(axs, LAYOUTS):
    for arm, an in ARMS + [("head_block", "PR head `block`"), ("head_auto", "PR head `auto`")]:
        d = load(L, arm, "churn", "tm")
        if d is None:
            continue
        recs = d["records"]
        c0 = recs[0]["heap_vllm"]
        full = [r for r in recs if "heap_vllm" in r and r["label"].startswith("c=") and r["x"] > 0]
        byx = {r["x"]: r["heap_vllm"] - c0 for r in full}
        tail = [(r["x"], r["heap_vllm"] - c0) for r in full if r["x"] >= 10]
        mx = statistics.mean(x for x, _ in tail)
        my = statistics.mean(y for _, y in tail)
        slope = sum((x - mx) * (y - my) for x, y in tail) / sum((x - mx) ** 2 for x, _ in tail)
        after = recs[-1]["heap_vllm"] - c0
        cyc = [r for r in recs if r["label"].startswith("c=") and r["x"] > 0]
        fails = sum(1 for r in cyc if not r["drain"]["drained"] or r["drain"]["blocks_still_referenced"]
                    or r["drain"].get("sc_reqs") or r["drain"].get("pins") or r["drain"].get("cache_ref_mismatch"))
        mxn = max((r.get("snap", {}).get("nodes", 0) for r in cyc), default=0)
        mxt = max((r.get("snap", {}).get("tips", 0) for r in cyc), default=0)
        last = cyc[-1]["counters"]
        dr = load(L, arm, "churn", "rss")
        rs = "–"
        if dr is not None:
            rr = {r["label"]: r["rss"] for r in dr["records"]}
            rs = f"{mib(rr['c=10'] - dr['records'][0]['rss'])} → {mib(rr['c=60'] - dr['records'][0]['rss'])}"
        p(f"| {name} | {an} | `{d['meta']['head'][:10]}` | {d['meta']['num_blocks']:,} | {kb(byx.get(1))} | {kb(byx.get(10))} | "
          f"{kb(byx.get(60))} | {slope:,.0f} | {kb(after)} | {mxn if d['meta']['resolved'] == 'snapshot' else '–'} | "
          f"{mxt if d['meta']['resolved'] == 'snapshot' else '–'} | {fails} | {last['preemptions']} | {last['evicted']} | {rs} |")
        if arm in dict(ARMS):
            xs = sorted(byx)
            ax.plot(xs, [byx[x] / 1024 for x in xs], color=COLORS[arm], marker=MARK[arm], lw=2, ms=7,
                    label=an.replace("`", ""))
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("Churn cycle", color="#666666")
    ax.set_ylabel("Retained Python heap (KiB)", color="#666666")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].legend(frameon=False)
churn_fig.suptitle("MEM-01: retained Python heap across churn cycles (tight block budget)", fontsize=11)
churn_fig.tight_layout()
churn_fig.savefig(os.path.join(OUT, "mem01_churn_heap.png"), dpi=130)
p()

# ---------------------------------------------------------------- GPU
p("## GPU: engine start with dummy weights (measured)\n")
p("| Model | Arm | revision | resolved | num_blocks | nvidia-smi MiB after start | after workload | after reset | cached tokens (branches / turns) | snapshots after workload |")
p("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |")
for f in sorted(glob.glob(os.path.join(R, "results", "gpu", "*.json"))):
    d = json.load(open(f))
    one = lambda m: next(iter(m.values())) if m else None  # noqa: E731
    p(f"| {os.path.basename(f)[:-5]} | {d['mode']} | `{d['head'][:10]}` | {d['resolved']} | {d['num_blocks']:,} | "
      f"{one(d['smi_after_start'])} | {one(d['after_workload']['smi'])} | {one(d['after_reset']['smi'])} | "
      f"{d['branch_cached_tokens']:,} / {d['turn_cached_tokens']:,} | {d['after_workload']['snapshot_nodes']} |")
