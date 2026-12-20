"""Run all arms of a layout on one core, alternating repetitions.

Each arm is its own process (its own checkout), pinned to the same core.
Arms block on stdin between repetitions, so only one runs at a time. For
repetition k the arms run in rotated order (k mod n), so no arm always goes
first. Layouts run in parallel, one core each.

  python run_lockstep.py --root /mnt/data/bopang/cpu01 \
      --layouts fa:20,fa_kda:22,fa_swa:24 --out results/time
"""

import argparse
import os
import subprocess
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--python", default="/home/bopang/vllm/.venv/bin/python")
ap.add_argument("--layouts", default="fa:20,fa_kda:22,fa_swa:24")
ap.add_argument("--arms", default="base:native,base:native,cand:block,cand:auto",
                help="tree:mode list; a repeated arm is an A/A noise control")
ap.add_argument("--workloads", default="W1,W2,W3a,W3u,W3ca,W3cu,W4,W5f2,W5f32,W6p,W6c")
ap.add_argument("--kind", default="time")
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--out", required=True)
args = ap.parse_args()

arms = [tuple(a.split(":")) for a in args.arms.split(",")]
bench = os.path.join(args.root, "bench")
os.makedirs(args.out, exist_ok=True)


def run_layout(layout: str, core: str) -> None:
    procs = []
    for i, (tree, mode) in enumerate(arms):
        t = os.path.join(args.root, tree)
        label = f"a{i}-{tree}-{mode}"
        out = os.path.join(args.out, f"{layout}.{label}.jsonl")
        env = dict(os.environ, PYTHONPATH=f"{t}:{bench}", CUDA_VISIBLE_DEVICES="",
                   HF_HUB_OFFLINE="1", PYTHONHASHSEED="0", OMP_NUM_THREADS="1")
        cmd = ["taskset", "-c", core, args.python, os.path.join(bench, "cpu01_bench.py"),
               "--tree", t, "--mode", mode, "--layout", layout, "--workloads",
               args.workloads, "--warmup", str(args.warmup), "--reps", str(args.reps),
               "--kind", args.kind, "--arm", label, "--lockstep",
               "--budgets", os.path.join(args.root, "layouts", "budgets.json"),
               "--out", out]
        log = open(out.replace(".jsonl", ".log"), "w")
        procs.append(subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=log, text=True,
                                      bufsize=1, cwd=args.out))
    k = 0
    t0 = time.time()
    while True:
        lines = [p.stdout.readline().strip() for p in procs]
        if all(line == "EXIT" for line in lines):
            break
        assert all(line.startswith("READY") for line in lines), (layout, lines)
        assert len(set(lines)) == 1, (layout, lines)  # same case and rep everywhere
        order = list(range(len(procs)))
        order = order[k % len(order):] + order[:k % len(order)]
        for i in order:
            procs[i].stdin.write("go\n")
            procs[i].stdin.flush()
            done = procs[i].stdout.readline().strip()
            assert done == "DONE", (layout, i, done)
        k += 1
        if k % 50 == 0:
            print(f"{layout} core {core}: {k} slots, {time.time() - t0:.0f}s, at {lines[0]}",
                  flush=True)
    codes = [p.wait() for p in procs]
    print(f"{layout} core {core} finished codes={codes} slots={k} "
          f"{time.time() - t0:.0f}s", flush=True)


threads = []
for item in args.layouts.split(","):
    layout, core = item.split(":")
    th = threading.Thread(target=run_layout, args=(layout, core))
    th.start()
    threads.append(th)
for th in threads:
    th.join()
