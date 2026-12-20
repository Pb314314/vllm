# MEM-01: memory cost of snapshot prefix caching (PR #74749 §4.4)

Main = base `f943c94721` (native prefix caching). PR = candidate `d6d8abf7ad`
in `block` and `auto` mode. The PR head at the time of the run,
`49dc2d9889`, was run as a separate arm for the branch sweep and the
reclamation (churn) test only.

## Three kinds of numbers, kept apart

| Kind | How | Where |
| --- | --- | --- |
| Measured GPU memory | Engine start with dummy weights, enforce eager, `gpu_memory_utilization=0.85`; engine `num_blocks` and `nvidia-smi` used memory after start-up, after a workload and after `reset_prefix_cache()` | `bench/gpu_probe.py`, `results/gpu/` |
| Logical block counts | `BlockPool` state in the CPU simulation: active (`ref_cnt > 0`), idle cached, snapshot-held (`cache_ref_cnt > 0`), states held by snapshots, per KV cache group | `bench/mem01_bench.py`, `results/main/` |
| Host (CPU) memory | Python heap allocated by the tree's own code (`tracemalloc`, traces under `<tree>/vllm`, after `gc.collect()`), `sys.getsizeof` walk of the prefix-cache indexes, and process RSS from runs without `tracemalloc` | same |

## CPU simulation

`mem01_bench.py` builds the production `Scheduler`, `KVCacheManager`,
coordinators, `BlockPool` and `SnapshotCache` of one checkout (as CPU-01 does)
and replaces model execution with a `ModelRunnerOutput` that samples a fixed
token per request. KV cache groups are rebuilt from engine dumps of real models
(CPU-01's `layouts/`): Qwen3-8B (one full-attention group, block 64),
GLM-5.3-Flash TP4 (four KDA groups + MLA + a 4-token circular buffer, block
2,176), gpt-oss-20b (full attention + 128-token sliding window, block 64).
`auto` resolves to block mode on Qwen3-8B and to snapshot mode on the other two.

Scenarios (one process each):

- `static`: scheduler construction at the engine's real `num_blocks`.
- `branches`: one shared prefix (8,192 tokens; 17,408 on GLM) and B branches
  with their own 2,085-token suffix (4,389 on GLM), 32 outputs each. Measured
  after B = 1, 2, 4, ..., 1,024. Large budget, no eviction.
- `turns`: 16 sessions, each turn appends the outputs and 523 new tokens
  (2,187 on GLM), 64 outputs. Measured after turn 1, 2, 4, ..., 32.
- `prefix`: 64 branches with a fixed total prompt and a shared fraction of
  0 to 0.95 (fresh scheduler per point).
- `capacity`: 128 fresh requests (prefix-length prompt, 1,024 outputs) under a
  block budget of half their cold peak demand, from an empty cache and from a
  cache holding 256 retained branches. Records max running, preemptions,
  evictions and steps.
- `churn`: 60 cycles under a budget of 0.8x the cold per-cycle peak. Each cycle
  has 4 continuing sessions (restarted past 48K tokens), 8 branches of a system
  prompt that changes every 10 cycles, 4 cold requests, one request aborted
  during prefill and one during decode. After every cycle: no request left,
  no block with `ref_cnt > 0`, no snapshot pin or request state, and the sum
  of `cache_ref_cnt` equals the block references held by snapshots. Then
  `reset_prefix_cache()`.

Budgets are identical for all arms of a layout (`bench/jobs.py`, from
`results/calib`).

## Environment

GB200 host, Neoverse-V2, Python 3.12.3, torch 2.14.0+cu132, driver 580.126.09.
CPU runs: `CUDA_VISIBLE_DEVICES=`, `HF_HUB_OFFLINE=1`, 16 processes in parallel
in a `MemoryMax=150G` scope (memory numbers do not depend on CPU contention).
GPU runs: one GPU per run, runs of one model back to back on the same GPU.
The CPU-01 worktrees (`/mnt/data/bopang/cpu01/{base,cand}`) were used for the
CPU runs; the GPU runs used COR-01's full builds of the same commits for
Qwen3.5-9B (the CPU-01 trees lack `vllm_flash_attn.ops`).

## Reproduce

```bash
R=/mnt/data/bopang/mem01   # base/ and cand/ worktrees as in CPU-01; head/ at 49dc2d9889
# budgets (already in bench/jobs.py)
python bench/mem01_bench.py --tree <tree> --mode {native,block,auto} --layout L \
    --scenario {capacity,churn} --num-blocks 200000 --cycles 2 --out calib.json
# full matrix: 111 processes
python bench/jobs.py > bench/jobs.txt
systemd-run --user --scope -p MemoryMax=150G bash -c "xargs -P 16 -L 1 bench/run_one.sh < bench/jobs.txt"
# GPU (dummy weights, one GPU)
bench/run_gpu.sh 0 1 qwen3_8b <Qwen3-8B path> 32768
bench/run_gpu_rep.sh 1 gptoss20b <gpt-oss-20b path> 131072 base:native:r2 cand:auto:r2 base:native:r3 cand:block:r3
PY=<venv>/bin/python TROOT=<full builds> bench/run_gpu_rep.sh 3 qwen35_9b <Qwen3.5-9B path> 131072 \
    base:native:r1 cand:block:r1 cand:auto:r1 base:native:r2 cand:auto:r2 cand:block:r2
# tables and figures
python bench/analyze.py $R > results/summary/report.md
```

`results/summary/report.md` has every table; figures are in `results/summary/`.
