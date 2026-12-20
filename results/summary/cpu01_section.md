**CPU-01 results at `d6d8abf7ad` vs base `f943c94721`** (scheduler CPU without GPU execution, Neoverse-V2, Python 3.12.3)

**Method.** The benchmark drives the production `Scheduler`, `KVCacheManager`, coordinators, `BlockPool` and `SnapshotCache` of each checkout and replaces model execution with a `ModelRunnerOutput` that samples fixed tokens. Timing covers `add_request`, `schedule` and `update_from_output`: scheduler-thread CPU via `time.thread_time_ns`, wall time via `time.perf_counter_ns`. It excludes `Request` construction (including prompt hashing), simulated execution and scheduler construction. Cache layouts come from engine start-up with dummy weights on GB200: Qwen3-8B (one full-attention group, block 64), GLM-5.3-Flash TP4 (four KDA groups and one MLA group, block 2,176) and gpt-oss-20b (full attention + 128-token sliding window, block 64). Prompts use 128K tokens, 16K-token chunks and fixed token IDs. Each repetition starts with a new scheduler and primes the cache before timing. All arms of a layout run on one pinned core and alternate repetitions. Each cell is the median of 90 repetitions (3 independent runs × 30, each after 5 warm-ups). Main vs Main is an identical second copy of the base and shows the noise.

**Scheduler CPU per request (ms, median).** `auto` resolves to block mode for Qwen3-8B and to snapshot mode for the other two layouts. Deltas are relative and absolute per request.

| Layout | Workload | Main | PR `block` | PR `auto` | Block vs Main | Auto vs Block | Auto vs Main | Main vs Main |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full attention (Qwen3-8B) | W1 cold 128K | 2.56 | 2.57 | 2.53 | +0.5% (+0.01 ms) | -1.7% (-0.04 ms) | -1.2% (-0.03 ms) | -0.5% (-0.01 ms) |
|  | W2 exact hit | 2.49 | 2.50 | 2.50 | +0.1% (+0.00 ms) | +0.0% (+0.00 ms) | +0.1% (+0.00 ms) | -2.3% (-0.06 ms) |
|  | W3 fork, aligned | 2.53 | 2.53 | 2.52 | +0.2% (+0.01 ms) | -0.5% (-0.01 ms) | -0.3% (-0.01 ms) | -0.7% (-0.02 ms) |
|  | W3 fork, unaligned | 2.57 | 2.61 | 2.59 | +1.4% (+0.04 ms) | -0.8% (-0.02 ms) | +0.6% (+0.02 ms) | -1.5% (-0.04 ms) |
|  | W3 fork at a checkpoint, aligned | 2.63 | 2.63 | 2.57 | -0.3% (-0.01 ms) | -2.0% (-0.05 ms) | -2.3% (-0.06 ms) | -2.7% (-0.07 ms) |
|  | W3 fork at a checkpoint, unaligned | 2.60 | 2.65 | 2.60 | +1.6% (+0.04 ms) | -1.8% (-0.05 ms) | -0.2% (-0.00 ms) | -2.5% (-0.07 ms) |
|  | W4 4 sessions × 3 turns | 7.13 | 7.24 | 7.16 | +1.5% (+0.10 ms) | -1.1% (-0.08 ms) | +0.4% (+0.03 ms) | -0.7% (-0.05 ms) |
|  | W5 2 branches | 3.75 | 3.91 | 3.83 | +4.3% (+0.16 ms) | -1.9% (-0.08 ms) | +2.2% (+0.08 ms) | +2.1% (+0.08 ms) |
|  | W5 32 branches | 1.73 | 1.74 | 1.73 | +0.3% (+0.00 ms) | -0.4% (-0.01 ms) | -0.1% (-0.00 ms) | -0.5% (-0.01 ms) |
|  | W6 eviction pressure | 1.66 | 1.71 | 1.72 | +3.0% (+0.05 ms) | +0.4% (+0.01 ms) | +3.5% (+0.06 ms) | +0.0% (+0.00 ms) |
|  | W6 no pressure | 1.53 | 1.61 | 1.56 | +5.4% (+0.08 ms) | -2.9% (-0.05 ms) | +2.3% (+0.04 ms) | +1.3% (+0.02 ms) |
| KDA + MLA (GLM-5.3-Flash) | W1 cold 128K | 2.26 | 2.16 | 2.23 | -4.8% (-0.11 ms) | +3.4% (+0.07 ms) | -1.6% (-0.04 ms) | -2.4% (-0.05 ms) |
|  | W2 exact hit | 0.81 | 0.76 | 0.71 | -5.2% (-0.04 ms) | -6.6% (-0.05 ms) | -11.5% (-0.09 ms) | -0.7% (-0.01 ms) |
|  | W3 fork, aligned | 2.40 | 2.27 | 2.39 | -5.3% (-0.13 ms) | +5.2% (+0.12 ms) | -0.3% (-0.01 ms) | -1.3% (-0.03 ms) |
|  | W3 fork, unaligned | 2.38 | 2.26 | 2.39 | -5.2% (-0.12 ms) | +6.0% (+0.14 ms) | +0.5% (+0.01 ms) | +1.0% (+0.02 ms) |
|  | W3 fork at a checkpoint, aligned | 1.64 | 1.56 | 1.59 | -5.0% (-0.08 ms) | +2.2% (+0.03 ms) | -2.9% (-0.05 ms) | -3.0% (-0.05 ms) |
|  | W3 fork at a checkpoint, unaligned | 1.65 | 1.56 | 1.61 | -5.2% (-0.09 ms) | +3.3% (+0.05 ms) | -2.1% (-0.03 ms) | -0.2% (-0.00 ms) |
|  | W4 4 sessions × 3 turns | 12.80 | 12.54 | 13.06 | -2.0% (-0.26 ms) | +4.2% (+0.52 ms) | +2.1% (+0.27 ms) | +0.2% (+0.02 ms) |
|  | W5 2 branches | 6.27 | 6.07 | 6.18 | -3.3% (-0.20 ms) | +1.8% (+0.11 ms) | -1.5% (-0.09 ms) | +0.3% (+0.02 ms) |
|  | W5 32 branches | 2.75 | 2.68 | 2.68 | -2.5% (-0.07 ms) | -0.1% (-0.00 ms) | -2.5% (-0.07 ms) | -0.2% (-0.01 ms) |
|  | W6 eviction pressure | 2.01 | 2.03 | 2.05 | +1.2% (+0.02 ms) | +0.7% (+0.01 ms) | +1.9% (+0.04 ms) | +0.7% (+0.01 ms) |
|  | W6 no pressure | 1.94 | 1.94 | 1.94 | +0.3% (+0.01 ms) | -0.0% (-0.00 ms) | +0.2% (+0.00 ms) | +0.6% (+0.01 ms) |
| Sliding window + full attention (gpt-oss-20b) | W1 cold 128K | 3.97 | 3.87 | 4.41 | -2.6% (-0.10 ms) | +14.0% (+0.54 ms) | +11.0% (+0.44 ms) | +0.3% (+0.01 ms) |
|  | W2 exact hit | 2.64 | 2.67 | 1.43 | +1.2% (+0.03 ms) | -46.3% (-1.24 ms) | -45.7% (-1.21 ms) | +0.4% (+0.01 ms) |
|  | W3 fork, aligned | 5.68 | 5.57 | 9.14 | -2.0% (-0.11 ms) | +64.3% (+3.58 ms) | +60.9% (+3.46 ms) | +0.2% (+0.01 ms) |
|  | W3 fork, unaligned | 5.83 | 5.75 | 9.32 | -1.3% (-0.08 ms) | +62.0% (+3.57 ms) | +59.9% (+3.49 ms) | -0.9% (-0.05 ms) |
|  | W3 fork at a checkpoint, aligned | 3.40 | 3.43 | 4.32 | +0.8% (+0.03 ms) | +25.9% (+0.89 ms) | +27.0% (+0.92 ms) | +0.7% (+0.02 ms) |
|  | W3 fork at a checkpoint, unaligned | 3.47 | 3.44 | 4.32 | -0.9% (-0.03 ms) | +25.7% (+0.88 ms) | +24.6% (+0.85 ms) | -0.6% (-0.02 ms) |
|  | W4 4 sessions × 3 turns | 8.74 | 8.86 | 8.97 | +1.5% (+0.13 ms) | +1.2% (+0.10 ms) | +2.6% (+0.23 ms) | -0.1% (-0.01 ms) |
|  | W5 2 branches | 5.94 | 6.10 | 6.71 | +2.7% (+0.16 ms) | +10.1% (+0.62 ms) | +13.1% (+0.78 ms) | -0.1% (-0.01 ms) |
|  | W5 32 branches | 2.18 | 2.19 | 1.73 | +0.3% (+0.01 ms) | -20.8% (-0.45 ms) | -20.6% (-0.45 ms) | -0.2% (-0.00 ms) |
|  | W6 eviction pressure | 2.15 | 2.19 | 2.84 | +1.7% (+0.04 ms) | +30.0% (+0.66 ms) | +32.2% (+0.69 ms) | +0.5% (+0.01 ms) |
|  | W6 no pressure | 1.88 | 1.92 | 2.09 | +2.4% (+0.05 ms) | +8.6% (+0.17 ms) | +11.3% (+0.21 ms) | +1.0% (+0.02 ms) |

- **Sliding-window layout, `auto` vs `block`.** Snapshot mode costs more CPU for prefill without a usable hit: +0.54 ms per cold 128K request (+14%), +3.6 ms (+63%) after a fork with no recovery point, +0.89 ms (+26%) after a fork at a checkpoint and +0.66 ms (+30%) under eviction pressure. It costs less for hits: −1.24 ms (−46%) for an exact 128K hit and −0.45 ms (−21%) per request with 32 branches. The step-time p99 rises from 1.74 to 2.71 ms after a fork with no recovery point (720 steps per arm, approximate) and from 0.78 to 1.32 ms under eviction pressure. Each of these deltas had the same sign and a similar size in all three runs.
- **Where the time goes (gpt-oss-20b, instrumented run, inclusive CPU per repetition).** On commit, `SnapshotKVCacheCoordinator._commit_snapshots` probes `SnapshotLayout.window_at` at each 64-token position of a new chunk: 3.1 ms per fork request without a recovery point, 0.6 ms per cold request and 10.0 ms per 16 requests under pressure. On a lookup miss, `SnapshotCache.match` walks back through `_compose`: 1.64 ms vs 1.05 ms for `find_longest_cache_hit`. Under pressure, `BlockPool.release_cache_held` takes 13.2 ms per 16 requests against 6.4 ms of block-mode eviction, and snapshot mode evicts 6,276 cached blocks vs 5,829. On hits, `SnapshotCache.match` takes 0.06 ms vs 1.34 ms for `find_longest_cache_hit` (exact 128K hit).
- **KDA + MLA layout.** `auto` vs `block` is within −7% to +6%. The largest absolute change is +0.52 ms per request (+4.2%) for four three-turn sessions, consistent across runs. On W1–W5, PR `block` is 2–5% faster than base, so `auto` vs base stays within −12% to +2%.
- **Block path.** PR `block` reproduced base's scheduled-token trace in every case. On full attention, `block` vs base is within ±2% except +3% to +5% on the W6 traces and +4% on two branches (≤0.16 ms per request). Main vs Main reaches ±2.7%, so only the W6 differences are consistent across runs. The cProfile diff shows the extra `cache_blocks` → `_cache_group_blocks` call and `isinstance` checks in `allocate_slots`, about 1%.

**Validity.** All arms of a layout use the same KV cache groups and block budget. Each arm's 90 repetitions produce the same per-step trace. No case preempts a request. W1 has no hits. Only W6 pressure evicts: base and PR `block` drop the same cached blocks (4,992 / 212 / 5,829), and PR `auto` drops 228 and 6,276 on the two snapshot layouts while removing 12 and 32 snapshots. Without a recovery point (W3 aligned/unaligned), the KDA and sliding-window layouts reuse nothing in any arm. Recovery-point checkpoints give 65,280 / 65,536 cached tokens.

**Limitations.** The scheduler is synchronous with no speculative decoding, connector, KV events or async scheduling. The rebuilt groups keep each engine group's manager class, manager parameters and block size but not tensor shapes, which the scheduler does not read. Results come from a shared host. Each layout ran on one core, and arms alternated repetitions. W1–W3 have fewer than 1,000 step samples per arm, so their p99 is approximate. Inkling-2-Small was not measured. With the default retention interval, its short-convolution groups use `SparseSlidingWindowManager`, so `auto` resolves to block mode and `snapshot` mode is rejected. This was derived from the model code and checked on CPU, not from an engine start. The PR head is now `60e2c2296d`, which removes `_rollback_uncomputed_blocks` from snapshot-mode request release. Rerun the sliding-window rows and W4 on the final commit.

<details>
<summary>Workloads, per-case measurements and reproduction</summary>

**Workloads.** W1: one 131,072-token prompt. W2: the same prompt again after priming. W3: a 131,072-token prompt sharing the first 64K tokens of a primed prompt, at a scheduler-block boundary (aligned) or half a block plus 3 tokens past it (unaligned). In the checkpoint variants, a separate 64K request also ends at the fork. W4: 4 sessions × 3 turns, 112K-token first turn, 256 outputs, 4K new tokens per turn. W5: 2 or 32 requests sharing a primed 64K system prompt, each with its own 4K suffix and 64 outputs. W6: eight 32K conversations, then each extended in reverse order by its 16 outputs and 1K new tokens. The block budget is 0.40× (pressure) or 1.25× (no pressure) the blocks the trace touches.

**Snapshot layouts, per-step wall time and reuse** (* fewer than 1,000 step samples; p99 is approximate). The [per-case table](LINK_DETAIL) adds CPU per step, IQR and the Qwen3-8B rows.

| Layout | Workload | Step wall p50 / p95 / p99 µs (Main → PR `block` → PR `auto`) | Steps | Cached / recomputed tokens (Main = PR `block`; PR `auto`) | Cached blocks evicted (Main, PR `block`, PR `auto`) |
| --- | --- | --- | ---: | --- | --- |
| GLM-5.3-Flash | W1 | 207/549/624 → 190/523/572 → 197/518/570* | 9 | 0 / 0; 0 / 0 | 0, 0, 0 |
| GLM-5.3-Flash | W2 | 781/877/1050 → 740/850/945 → 690/770/868* | 1 | 130,560 / 512; 130,560 / 512 | 0, 0, 0 |
| GLM-5.3-Flash | W3a | 187/561/598 → 174/538/585 → 190/528/563* | 10 | 0 / 65,280; 0 / 65,280 | 0, 0, 0 |
| GLM-5.3-Flash | W3u | 193/576/658 → 181/547/613 → 201/539/642* | 10 | 0 / 66,371; 0 / 66,371 | 0, 0, 0 |
| GLM-5.3-Flash | W3ca | 255/676/781 → 241/627/875 → 243/607/689* | 5 | 65,280 / 0; 65,280 / 0 | 0, 0, 0 |
| GLM-5.3-Flash | W3cu | 258/672/766 → 236/631/689 → 247/622/817* | 5 | 65,280 / 1,091; 65,280 / 1,091 | 0, 0, 0 |
| GLM-5.3-Flash | W4 | 176/254/511 → 171/253/524 → 174/247/552 | 800 | 922,624 / 14,328; 922,624 / 14,328 | 0, 0, 0 |
| GLM-5.3-Flash | W5f2 | 161/295/648 → 154/284/629 → 160/321/612 | 69 | 65,280 / 65,792; 65,280 / 65,792 | 0, 0, 0 |
| GLM-5.3-Flash | W5f32 | 1198/1874/2248 → 1161/1792/2188 → 1170/1797/2234 | 78 | 2,023,680 / 73,472; 2,023,680 / 73,472 | 0, 0, 0 |
| GLM-5.3-Flash | W6p | 90/251/351 → 91/251/369 → 91/256/351 | 285 / 284 | 65,280 / 196,984; 65,280 / 196,984 | 212, 212, 228 |
| GLM-5.3-Flash | W6c | 91/272/390 → 91/266/445 → 91/257/417 | 272 | 261,120 / 1,144; 261,120 / 1,144 | 0, 0, 0 |
| gpt-oss-20b | W1 | 431/883/1019 → 412/896/1001 → 464/1093/1156* | 8 | 0 / 0; 0 / 0 | 0, 0, 0 |
| gpt-oss-20b | W2 | 2619/3025/3506 → 2649/2926/3094 → 1412/1500/1581* | 1 | 131,008 / 64; 131,008 / 64 | 0, 0, 0 |
| gpt-oss-20b | W3a | 475/1703/1783 → 462/1646/1738 → 915/2570/2711* | 8 | 0 / 65,536; 0 / 65,536 | 0, 0, 0 |
| gpt-oss-20b | W3u | 494/1778/1924 → 476/1709/1834 → 944/2613/2753* | 8 | 0 / 65,571; 0 / 65,571 | 0, 0, 0 |
| gpt-oss-20b | W3ca | 751/1741/1856 → 729/1738/1863 → 1107/1522/1655* | 4 | 65,536 / 0; 65,536 / 0 | 0, 0, 0 |
| gpt-oss-20b | W3cu | 812/1734/1893 → 753/1724/1946 → 1202/1552/1751* | 4 | 65,536 / 35; 65,536 / 35 | 0, 0, 0 |
| gpt-oss-20b | W4 | 85/309/600 → 87/326/592 → 81/349/969 | 798 | 934,912 / 2,040; 936,448 / 504 | 0, 0, 0 |
| gpt-oss-20b | W5f2 | 93/541/1747 → 97/552/1731 → 87/1013/2633 | 68 | 65,536 / 65,536; 65,536 / 65,536 | 0, 0, 0 |
| gpt-oss-20b | W5f32 | 522/4122/4366 → 527/4129/4349 → 484/2314/2535 | 76 | 2,031,616 / 65,536; 2,031,616 / 65,536 | 0, 0, 0 |
| gpt-oss-20b | W6p | 60/519/769 → 60/534/777 → 58/926/1322 | 276 | 65,536 / 196,728; 65,536 / 196,728 | 5829, 5829, 6276 |
| gpt-oss-20b | W6c | 59/451/792 → 59/464/812 → 56/721/920 | 264 | 262,144 / 120; 262,144 / 120 | 0, 0, 0 |

**Reproduction.** Benchmark, layouts, budgets, raw per-repetition JSONL (every step's CPU and wall time), counts, profiles and cProfile files: [cpu01 data at bfdae7a68c](https://github.com/Pb314314/vllm/tree/bfdae7a68c3d2f7bc6ce34327e4ac5430560d508).

```bash
# Two worktrees (base f943c94721, candidate d6d8abf7ad) with the same build files.
R=<dir with base/, cand/, bench/, layouts/>
python bench/calibrate.py --root $R --layouts fa,fa_kda,fa_swa      # block budgets
for run in 1 2 3; do                                                # timed runs
  python bench/run_lockstep.py --root $R --layouts fa:C1,fa_kda:C2,fa_swa:C3 --out $R/results/time_run$run
done
python bench/run_matrix.py --root $R --rounds 1 --warmup 0 --reps 1 --kind count \
  --arms base:native,cand:block,cand:auto --cores C1,C2,C3 --out $R/results/count
python bench/run_lockstep.py --root $R --arms base:native,cand:block,cand:auto --kind profile \
  --warmup 1 --reps 5 --layouts fa:C1,fa_kda:C2,fa_swa:C3 --out $R/results/profile
python bench/aggregate.py "$R/results/time_run*/*.jsonl" --out $R/results/summary
```

To compare a new revision, add its worktree as another arm (`--arms base:native,cand:block,cand:auto,new:auto`).

</details>
