# CPU-01: scheduler CPU overhead of snapshot prefix caching (PR #74749)

Everything for CPU-01 lives here. The benchmark runs the production
`Scheduler` of a checkout without a GPU or model weights. A fake
`ModelRunnerOutput` simulates model execution.

## Layout

```
base/      git worktree at f943c94721223f4f11613370a8c01f832943f471 (main, PR base)
cand/      git worktree at d6d8abf7adc76ac1b16d15dd6feb5a4140421b0c (PR candidate)
bench/
  cpu01_bench.py   the benchmark (one process = one tree, mode, layout)
  layouts.py       rebuilds KV cache groups from layouts/*.json
  dump_layout.py   dumps a real model's KVCacheConfig (dummy weights, GPU)
  calibrate.py     picks one block budget per layout x workload
  run_lockstep.py  runs all arms of a layout on one core, alternating repetitions
  run_matrix.py    one process per arm on separate cores (used for the count pass)
  profile_table.py per-operation inclusive CPU from the profile pass
  report.py        PR tables
  aggregate.py     per-case tables, ratios and bootstrap intervals
layouts/   real-model layouts and budgets.json
results/   raw JSONL (one record per repetition), summaries, profiles
logs/
```

## Environment

- Python from `/home/bopang/vllm/.venv` (3.12). Both worktrees import their own
  `vllm` through `PYTHONPATH=<tree>:bench`; each record carries the worktree HEAD
  and the benchmark asserts that `vllm.__file__` lies in that tree.
- Neither tree imports compiled ops on the scheduler path. Git-ignored build
  files were copied from a checkout of the same main base, so `import vllm`
  behaves the same in both trees.
- `CUDA_VISIBLE_DEVICES=` and `taskset -c <core>`. One process per core.

## Reproduce

```bash
R=/mnt/data/bopang/cpu01
git -C ~/vllm worktree add --detach $R/base f943c94721223f4f11613370a8c01f832943f471
git -C ~/vllm worktree add --detach $R/cand d6d8abf7adc76ac1b16d15dd6feb5a4140421b0c
# copy git-ignored build files (vllm/*.so, vllm/_version.py, third_party) into both

# 1. real layouts (one-time, GPU, dummy weights)
VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_DEEP_GEMM_WARMUP=skip PYTHONPATH=$R/cand \
  python bench/dump_layout.py --model <hf path> --out layouts/<name>_cand.json [--tp 4] [--extra JSON]
# 2. budgets
python bench/calibrate.py --root $R --layouts fa,fa_kda,fa_swa
# 3. timed runs: 3 independent runs x 30 measured reps (+5 warm-up) per case and arm.
#    Arms of one layout share a core; repetition k runs the arms in rotated order.
for run in 1 2 3; do  # pick idle cores
  python bench/run_lockstep.py --root $R --layouts fa:C1,fa_kda:C2,fa_swa:C3 --out $R/results/time_run$run
done
# 4. validity counts and operation profile (instrumented, not used for timing)
python bench/run_matrix.py --root $R --rounds 1 --warmup 0 --reps 1 --kind count \
  --arms base:native,cand:block,cand:auto --cores C1,C2,C3 --out $R/results/count
python bench/run_lockstep.py --root $R --arms base:native,cand:block,cand:auto --kind profile \
  --warmup 1 --reps 5 --layouts fa:C1,fa_kda:C2,fa_swa:C3 --out $R/results/profile
# 5. tables
python bench/aggregate.py "$R/results/time_run*/*.jsonl" --out $R/results/summary
python bench/profile_table.py "$R/results/profile/*.jsonl" > $R/results/summary/profile.md
python bench/report.py $R > $R/results/summary/report.md
```

To test another revision, add a worktree and pass it as an arm, for example
`--arms base:native,cand:block,cand:auto,new:auto`.

## Method notes

- Arms: `base:native` twice (A/A noise control), `cand:block`, `cand:auto`. Each record
  carries the worktree HEAD, requested mode, resolved mode (coordinator class),
  layout digest, block budget, per-step CPU/wall samples and per-request hit facts.
- Timed: `Scheduler.add_request`, `Scheduler.schedule`, `Scheduler.update_from_output`
  (thread CPU via `time.thread_time_ns`, wall via `time.perf_counter_ns`). Not timed:
  `Request` construction (includes prompt block hashing), token generation,
  `ModelRunnerOutput` construction, scheduler construction, priming, checks.
- Each repetition builds a new scheduler; priming runs before timing; `gc.collect()`
  and `gc.freeze()` before the timed region, as the engine core freezes its heap.
- A first design pinned each arm to a different core and rotated cores per round.
  Identical arms differed by up to 40% across cores, so it was replaced by the
  lockstep runner (all arms of a layout on one core, alternating repetitions).
- Block budgets (`layouts/budgets.json`): 1.25x the distinct blocks a run touches
  with a large pool (no eviction), and 0.40x for W6 pressure. Counts in
  `results/count` confirm no eviction outside W6p, eviction in W6p and no preemption.

## Workloads (token IDs from seeded `random.Random`, chunk budget 16,384 tokens, `max_num_seqs=128`)

| Case | Primed before timing | Timed |
| --- | --- | --- |
| W1 | – | one 131,072-token prompt, 1 output token |
| W2 | the same 131,072-token prompt | the same prompt again (hit stops before the last token) |
| W3a / W3u | 131,072-token prompt A | prompt sharing A's first 64K tokens (aligned to the scheduler block, or +half block +3), then new tokens up to 131,072 |
| W3ca / W3cu | A's first 64K tokens as its own request, then A | as W3a / W3u; the first prime leaves a recovery point at the fork |
| W4 | – | 4 sessions x 3 turns; turn 1 = 112K new tokens, turn n+1 = turn n prompt + 256 outputs + 4K new tokens; turns run together per session round |
| W5f2 / W5f32 | system prompt (64K) + 4K suffix, 16 outputs | 2 or 32 requests: same system prompt + own 4K suffix, 64 outputs each, submitted together |
| W6p / W6c | – | 8 conversations of 32K tokens one at a time, then in reverse order each extended by its 16 outputs + 1K new tokens; W6p uses 0.40x the blocks W6 touches, W6c has room for all |

Layouts (`layouts/*_cand.json`, dumped from engine start-up with dummy weights on GB200):
Qwen3-8B (one full-attention group, block 64), GLM-5.3-Flash TP4 (four KDA `MambaManager`
groups + one MLA `FullAttentionManager` group, block 2,176, plus a `CircularBufferManager`
group that is not prefix-cacheable), gpt-oss-20b (full attention + 128-token sliding window,
block 64).
