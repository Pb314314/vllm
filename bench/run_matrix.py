"""Run base / PR block / PR auto side by side, one pinned core each.

Each round starts the three arms at the same time on three cores and
rotates the core assignment, so arms share the same background load and no
arm keeps the same core. Every process runs `--warmup` + `--reps`
repetitions of each workload.

  python run_matrix.py --root /mnt/data/bopang/cpu01 --rounds 6 \
      --layouts fa,fa_kda,fa_swa --cores 24,26,28 --out results/time
"""

import argparse
import itertools
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--python", default="/home/bopang/vllm/.venv/bin/python")
ap.add_argument("--rounds", type=int, default=6)
ap.add_argument("--layouts", default="fa,fa_kda,fa_swa")
ap.add_argument("--workloads", default="W1,W2,W3a,W3u,W3ca,W3cu,W4,W5f2,W5f32,W6p,W6c")
ap.add_argument("--cores", default="24,26,28,30")
ap.add_argument("--arms", default="base:native,base:native,cand:block,cand:auto",
                help="tree:mode list; a repeated arm is an A/A noise control")
ap.add_argument("--kind", default="time")
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--first-round", type=int, default=0)
ap.add_argument("--out", required=True)
args = ap.parse_args()

ARMS = [tuple(a.split(":")) for a in args.arms.split(",")]
cores = args.cores.split(",")
assert len(cores) == len(ARMS)
bench = os.path.join(args.root, "bench")
os.makedirs(args.out, exist_ok=True)


def launch(arm, tree, mode, layout, core, rnd):
    t = os.path.join(args.root, tree)
    out = os.path.join(args.out, f"{layout}.a{arm}-{tree}-{mode}.r{rnd}.jsonl")
    log = open(out.replace(".jsonl", ".log"), "w")
    env = dict(
        os.environ,
        PYTHONPATH=f"{t}:{bench}",
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        PYTHONHASHSEED="0",
        OMP_NUM_THREADS="1",
    )
    cmd = [
        "taskset", "-c", core, args.python, os.path.join(bench, "cpu01_bench.py"),
        "--tree", t, "--mode", mode, "--layout", layout,
        "--workloads", args.workloads, "--warmup", str(args.warmup),
        "--reps", str(args.reps), "--round", str(rnd), "--arm", f"a{arm}-{tree}-{mode}", "--kind", args.kind,
        "--budgets", os.path.join(args.root, "layouts", "budgets.json"),
        "--out", out,
    ]
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                            cwd=args.out)


for rnd in range(args.first_round, args.first_round + args.rounds):
    for layout in args.layouts.split(","):
        shift = rnd % len(ARMS)
        assign = cores[shift:] + cores[:shift]
        t0 = time.time()
        procs = [launch(i, tree, mode, layout, core, rnd)
                 for i, ((tree, mode), core) in enumerate(zip(ARMS, assign))]
        codes = [p.wait() for p in procs]
        print(f"round {rnd} {layout} cores={assign} codes={codes} "
              f"{time.time() - t0:.0f}s", flush=True)
        if any(codes):
            sys.exit(1)
