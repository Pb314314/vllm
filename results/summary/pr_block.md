<!-- MEM-01 BEGIN -->
**MEM-01 results at `d6d8abf7ad` vs base `f943c94721`** (memory and capacity; CPU simulation and GPU start-up checks on a GB200 host, Neoverse-V2, Python 3.12.3)

**Method.** Three kinds of numbers are kept separate. *Measured GPU memory* comes from engine starts with dummy weights on one GB200 GPU: `num_gpu_blocks`, and `nvidia-smi` memory after start-up, after a prefix-sharing workload and after `reset_prefix_cache()`. *Logical block counts* come from a CPU simulation that drives the production `Scheduler`, `KVCacheManager`, coordinators, `BlockPool` and `SnapshotCache` with CPU-01's real-model layouts and a simulated `ModelRunnerOutput`. *Host memory* is the Python heap that vLLM code allocated and still holds after all requests finish (`tracemalloc` after `gc.collect()`, relative to the empty scheduler), plus a `sys.getsizeof` walk of the prefix-cache indexes and process RSS from separate runs without `tracemalloc`. `auto` resolves to block mode for Qwen3-8B (full attention) and to snapshot mode for GLM-5.3-Flash (four KDA groups and one MLA group) and gpt-oss-20b (full attention and a 128-token sliding window). Budgets are identical across arms.

- **GPU memory.** The mode does not change the KV cache allocation, and snapshot metadata lives only in host memory. The PR does not change KV cache sizing code. In back-to-back runs on one GPU, gpt-oss-20b got 95,520 blocks in all arms, and Qwen3.5-9B (Gated DeltaNet + full attention, the recurrent-state check on GPU) got 7,668 blocks in Main, PR `block` and PR `auto`. Repeated runs of one tree still varied: Qwen3.5-9B from 7,477 to 7,668 blocks and Qwen3-8B from 15,376 to 16,646 in the PR (15,392 to 15,836 on Main). The extensible KV cache is sized from free device memory after warm-up, so block counts depend on the state of the GPU. `nvidia-smi` memory after the workload also varied by up to 6 GiB between runs of one tree, with no consistent difference between arms, and did not change after reset.
- **Fixed host cost.** `KVCacheBlock` grows from 96 to 104 bytes (`cache_ref_cnt`) in both PR modes. At the engines' block counts, the scheduler heap is 0.20 MiB (6,040 blocks) to 0.88 MiB (96,016 blocks) larger than on Main. That is about 8 bytes per block plus about 0.15 MiB of fixed objects.
- **Cost per snapshot.** Snapshot mode retains **0.5–0.9 KiB of Python heap per snapshot** more than PR `block` on the same trace. This is the least-squares slope of the heap difference against snapshot count: 543 and 919 B on GLM-5.3-Flash (branches, turns), and 870 and 552 B on gpt-oss-20b. The index walk gives 0.74–1.03 KiB per snapshot. Most of it is allocated in `snapshot.py` (nodes and per-group block lists) and `snapshot_prefix_cache.py` (index and LRU). On GLM-5.3-Flash, block mode allocates more in `kv_cache_utils.py` and `single_type_kv_cache_manager.py`, which offsets part of the cost. With 1,024 branches, the retained heap rises from 1.50 to 2.04 MiB on GLM-5.3-Flash and from 4.81 to 6.51 MiB on gpt-oss-20b (+35–36%). After 32 turns of 16 sessions, it doubles on GLM-5.3-Flash (0.45 → 0.91 MiB) and rises by 46% on gpt-oss-20b. The difference grows with the number of snapshots. With 64 branches and a shared fraction from 0 to 0.95, it stays between 22 and 33 KiB on GLM-5.3-Flash and falls from 170 to 100 KiB on gpt-oss-20b. RSS cannot resolve these differences: on Qwen3-8B, `block` and `auto` run the same code but differed by 13 MiB at 1,024 branches.
- **Blocks held.** In snapshot mode, every idle cached block is held by a snapshot. On GLM-5.3-Flash, each group holds the same number of blocks as in block mode, and each snapshot holds one state block per KDA group. On gpt-oss-20b, a snapshot that ends inside a block keeps its partial full-attention block, which block mode does not cache. That adds one block per branch (+1,024 blocks, +2.8%). In multi-turn sessions, snapshot mode keeps only the blocks that some snapshot needs, and holds 464 fewer blocks than block mode after 32 turns (−5.4%).
- **Capacity.** Idle snapshot-held blocks are reclaimable. With 128 fresh requests and a budget of half their peak demand, all three arms ran the same maximum number of requests at once (Qwen3-8B 71, GLM-5.3-Flash 63, gpt-oss-20b 70). They also had the same preemptions and step counts, both from an empty cache and with 256 retained branches. To free the same space, snapshot mode evicted slightly more cached blocks: 19,875 vs 19,595 on gpt-oss-20b with retained branches, removing 653 snapshots and dropping 327 states.
- **Reclamation.** The churn test ran 60 cycles of allocation, commit, eviction, preemption and release, with one abort during prefill and one during decode in every cycle. The checks ran after every cycle and found no remaining request state, snapshot pin or block reference. The `cache_ref_cnt` totals also matched the references held by snapshots. From cycle 10 to cycle 60, the retained heap grew by at most 0.2 KiB per cycle in every arm, Main included, and fell on gpt-oss-20b. After `reset_prefix_cache()`, no snapshot, hashed block or cache reference remains, and the heap is within 11–20 KiB of the empty scheduler in every arm, Main included. The snapshot `tips` dict keeps the keys of removed snapshots until it holds more entries than `num_gpu_blocks`; the largest observed size was 164 entries (about 19 KiB) with 168 blocks. Main's `MambaManager._tips` has the same bound in each Mamba group. **No memory leak was found.**

**Validity and limitations.** No sweep evicted any block. PR head `49dc2d9889` gave the same branch-sweep and churn results as `d6d8abf7ad`. `4d8670e760` gave the same results as well (see details). One RSS run (GLM-5.3-Flash, PR `block`, which does not use snapshots) stepped up by 512 MiB between cycles 42 and 45 and stayed there. Its `tracemalloc` run kept a flat heap, and two repeats of all arms stayed at 18–20 MiB, so the step is not attributed to the PR. The GLM-5.3-Flash GPU start needs TP4 and was not run because the host's GPUs were shared with another experiment. The CPU simulation uses a synchronous scheduler with no speculative decoding, connectors, KV events or async scheduling.

<details>
<summary>Per-case measurements, figures and reproduction</summary>

![Retained Python heap vs branch count](https://raw.githubusercontent.com/Pb314314/vllm/DATA_SHA/results/summary/mem01_heap_vs_branches.png)

![Retained Python heap vs turns](https://raw.githubusercontent.com/Pb314314/vllm/DATA_SHA/results/summary/mem01_heap_vs_turns.png)

**Branch sweep.** One shared prefix (8,192 tokens; 17,408 on GLM-5.3-Flash) and B branches with their own 2,085-token suffix (4,389), 32 outputs each. Δheap is relative to the empty scheduler, in KiB.

| Layout | B | Main Δheap | PR `block` | PR `auto` | auto − block | Snapshots | Per snapshot (B) | Idle cached blocks (Main / `block` / `auto`) | States held | RSS Δ MiB (Main / `block` / `auto`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Qwen3-8B | 64 | 298 | 297 | 298 | 0 | – | – | 2,240 / 2,240 / 2,240 | – | 7.4 / 6.5 / 6.5 |
| Qwen3-8B | 1,024 | 4,669 | 4,669 | 4,669 | 0 | – | – | 33,920 / 33,920 / 33,920 | – | 169.0 / 161.6 / 174.8 |
| GLM-5.3-Flash | 64 | 135 | 135 | 161 | 26 | 65 | 412 | 404 / 404 / 404 | 260 | 11.6 / 11.1 / 11.1 |
| GLM-5.3-Flash | 256 | 524 | 540 | 642 | 102 | 257 | 406 | 1,556 / 1,556 / 1,556 | 1,028 | 83.8 / 83.3 / 83.4 |
| GLM-5.3-Flash | 1,024 | 1,536 | 1,536 | 2,086 | 550 | 1,025 | 550 | 6,164 / 6,164 / 6,164 | 4,100 | 352.7 / 352.2 / 352.6 |
| gpt-oss-20b | 64 | 358 | 358 | 467 | 109 | 129 | 864 | 2,498 / 2,498 / 2,562 | 258 | 7.9 / 6.3 / 6.4 |
| gpt-oss-20b | 256 | 1,263 | 1,263 | 1,703 | 440 | 513 | 879 | 9,218 / 9,218 / 9,474 | 1,026 | 45.0 / 43.5 / 43.9 |
| gpt-oss-20b | 1,024 | 4,929 | 4,929 | 6,670 | 1,741 | 2,049 | 870 | 36,098 / 36,098 / 37,122 | 4,098 | 175.7 / 174.3 / 175.7 |

**Turn sweep.** 16 sessions; each turn appends the previous outputs and 523 new tokens (2,187 on GLM-5.3-Flash), 64 outputs.

| Layout | Turns | Main Δheap | PR `block` | PR `auto` | auto − block | Snapshots | Per snapshot (B) | Idle cached blocks (Main / `block` / `auto`) | States held |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Qwen3-8B | 32 | 940 | 940 | 940 | 0 | – | – | 6,608 / 6,608 / 6,608 | – |
| GLM-5.3-Flash | 8 | 153 | 152 | 264 | 112 | 144 | 794 | 816 / 816 / 816 | 576 |
| GLM-5.3-Flash | 32 | 459 | 459 | 933 | 474 | 544 | 892 | 2,816 / 2,816 / 2,816 | 2,176 |
| gpt-oss-20b | 8 | 521 | 521 | 681 | 161 | 256 | 642 | 3,552 / 3,552 / 3,472 | 512 |
| gpt-oss-20b | 32 | 1,261 | 1,261 | 1,836 | 576 | 1,024 | 576 | 8,608 / 8,608 / 8,144 | 2,048 |

**Shared-prefix sweep.** 64 branches with a fixed prompt length and a shared fraction from 0 to 0.95. `auto` − `block` stays at 22–33 KiB on GLM-5.3-Flash and 100–170 KiB on gpt-oss-20b, while the cached blocks fall 2.6× and 10× in all arms.

**Capacity.** 128 fresh requests (prefix-length prompt, 1,024 outputs), budget = half of their cold peak demand.

| Layout | Budget | Cache before | Idle cached before (Main / `block` / `auto`) | Max running (all arms) | Preemptions (all arms) | Steps (all arms) | Cached blocks evicted (Main / `block` / `auto`) | `auto`: snapshots removed / states dropped |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- |
| Qwen3-8B | 9,220 | empty | 0 / 0 / 0 | 71 | 8 | 2,081 | 10,171 / 10,171 / 10,171 | – |
| Qwen3-8B | 9,220 | 256 branches | 8,576 / 8,576 / 8,576 | 71 | 8 | 2,081 | 18,747 / 18,747 / 18,747 | – |
| GLM-5.3-Flash | 898 | empty | 0 / 0 / 0 | 63 | 0 | 3,076 | 1,015 / 1,015 / 1,015 | 124 / 124 |
| GLM-5.3-Flash | 898 | 256 branches | 257 / 257 / 257 | 63 | 0 | 3,076 | 1,272 / 1,272 / 1,272 | 132 / 125 |
| gpt-oss-20b | 9,411 | empty | 0 / 0 / 0 | 70 | 7 | 2,081 | 10,433 / 10,433 / 10,601 | 144 / 72 |
| gpt-oss-20b | 9,411 | 256 branches | 9,162 / 9,162 / 9,274 | 70 | 7 | 2,081 | 19,595 / 19,595 / 19,875 | 653 / 327 |

**Reclamation.** Each cycle has 4 continuing sessions (restarted past 48K tokens), 8 branches of a system prompt that changes every 10 cycles, 4 cold requests, one abort during prefill and one during decode, under a budget of 0.8× the cold peak demand of one cycle. Heap in KiB relative to the empty scheduler.

| Layout | Arm | Heap c10 → c60 | Slope c10–c60 (B/cycle) | After reset | Max snapshots | Failed per-cycle checks | Preemptions | RSS Δ c10 → c60 MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3-8B | Main / `block` / `auto` | 299 → 306 / 298 → 306 / 298 → 306 | 145 / 146 / 152 | 11 / 11 / 11 | – | 0 | 6 | 6.8 → 13.6 / 6.7 → 13.7 / 6.7 → 13.9 |
| GLM-5.3-Flash | Main / `block` / `auto` | 91 → 91 / 93 → 91 / 55 → 61 | 174 / 167 / 148 | 20 / 20 / 20 | 6 | 0 | 31 / 31 / 18 | 16.2 → 18.7 / 16.1 → 532.4 (repeats: 19, 19) / 15.9 → 18.5 |
| gpt-oss-20b | Main / `block` / `auto` | 403 → 332 / 404 → 332 / 370 → 230 | −1,035 / −1,038 / −3,029 | 11 / 12 / 12 | 163 | 0 | 0 / 0 / 1 | 6.8 → 13.8 / 6.6 → 14.0 / 6.6 → 13.9 |

**Later PR revisions (run separately).** On `49dc2d9889`, the branch sweep and the churn test gave the same numbers as `d6d8abf7ad` in every arm. On `4d8670e760`, PR `auto` on GLM-5.3-Flash and gpt-oss-20b gave the same snapshot counts, held blocks, states and capacity results. Its retained heap was the same within 4 KiB (branch, turn and churn tests), with no failed per-cycle checks and the same state after reset. PR `block` on `4d8670e760` matched in the churn test.

**GPU start-up (measured, dummy weights, one GB200, `gpu_memory_utilization=0.85`, enforce eager).** Back-to-back runs per model on one GPU.

| Model | Main | PR `block` | PR `auto` | `nvidia-smi` MiB after workload (Main / `block` / `auto`) |
| --- | --- | --- | --- | --- |
| gpt-oss-20b | 95,520; 95,520 (first run, started alongside another engine: 94,032) | 95,520; 95,520 | 95,520; 95,520 | 161,377 / 161,377 / 161,377 |
| Qwen3.5-9B | 7,668; 7,668 | 7,668; 7,477 | 7,668; 7,668 | 163,547 / 163,547 / 163,547 (first runs) |
| Qwen3-8B | 15,688; 15,836; 15,392; 9,296 (concurrent start) | 15,688; 15,688 | 15,688; 16,646; 15,376 | 165,051 / 161,317 / 161,317 (runs with 15,688 blocks) |

**Reproduction.** Scripts, layouts, raw JSON (every measurement point, per-file heap, block counts by group, container sizes), logs and the full report: [MEM-01 data at DATA_SHORT](https://github.com/Pb314314/vllm/tree/DATA_SHA). See its `README.md` for the environment.

```bash
# base f943c94721 and candidate d6d8abf7ad worktrees as in CPU-01; CPU runs use CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
python bench/jobs.py > bench/jobs.txt     # 111 runs: 3 layouts x 3 arms x scenarios, plus the PR head
xargs -P 16 -L 1 bench/run_one.sh < bench/jobs.txt
# run_one.sh: python bench/mem01_bench.py --tree <tree> --mode {native,block,auto} --layout {fa,fa_kda,fa_swa} \
#   --scenario {static,branches,turns,prefix,capacity,churn} [--tm] --num-blocks N [--warm 1]
bench/run_gpu_rep.sh <gpu> <name> <model path> <max_model_len> base:native:r1 cand:block:r1 cand:auto:r1 ...
python bench/analyze.py <dir> > results/summary/report.md
```

</details>
<!-- MEM-01 END -->
