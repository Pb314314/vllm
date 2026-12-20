"""Choose one block budget per layout and workload, shared by all arms.

Runs every workload once with a large pool in the base tree and in the
candidate (`auto`), and counts the blocks each run touched. Budgets:

- W1-W5 and W6c: 1.25 x the larger count + 16, so nothing is evicted;
- W6p: 0.40 x the W6 count, so pass 1 already evicts. Each request alone
  still fits, so pressure does not preempt (checked by the count pass).

  python calibrate.py --root /mnt/data/bopang/cpu01 --layouts fa,fa_kda,fa_swa
"""

import argparse
import collections
import json
import math
import os
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--python", default="/home/bopang/vllm/.venv/bin/python")
ap.add_argument("--layouts", default="fa,fa_kda,fa_swa")
ap.add_argument("--big", type=int, default=80000)
ap.add_argument("--core", default="24")
args = ap.parse_args()

WORKLOADS = ["W1", "W2", "W3a", "W3u", "W3ca", "W3cu", "W4", "W5f2", "W5f32", "W6p", "W6c"]
bench = os.path.join(args.root, "bench")
path = os.path.join(args.root, "layouts", "budgets.json")
budgets = json.load(open(path)) if os.path.exists(path) else {}
big = os.path.join(args.root, "layouts", "budgets_big.json")
json.dump({l: {w: args.big for w in WORKLOADS} for l in args.layouts.split(",")},
          open(big, "w"))

for layout in args.layouts.split(","):
    used = collections.defaultdict(int)
    for tree, mode in (("base", "native"), ("cand", "auto")):
        t = os.path.join(args.root, tree)
        env = dict(os.environ, PYTHONPATH=f"{t}:{bench}", CUDA_VISIBLE_DEVICES="",
                   HF_HUB_OFFLINE="1")
        out = subprocess.check_output(
            ["taskset", "-c", args.core, args.python,
             os.path.join(bench, "cpu01_bench.py"), "--tree", t, "--mode", mode,
             "--layout", layout, "--warmup", "0", "--reps", "1", "--calibrate",
             "--budgets", big, "--out", os.devnull],
            env=env, stderr=subprocess.DEVNULL, cwd="/tmp").decode()
        for line in out.splitlines():
            if line.startswith("{"):
                r = json.loads(line)
                used[r["case"]] = max(used[r["case"]], r["used_blocks"])
                print(layout, tree, mode, r, flush=True)
    b = {}
    for w in WORKLOADS:
        key = "W6p" if w in ("W6p", "W6c") else w
        n = used[key]
        b[w] = math.ceil(1.25 * n) + 16
    b["W6p"] = math.ceil(0.40 * used["W6p"])
    budgets[layout] = b
    budgets.setdefault("_used", {})[layout] = dict(used)
    json.dump(budgets, open(path, "w"), indent=1)
    print(layout, b, flush=True)
