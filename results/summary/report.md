## Static: scheduler construction at the engine's num_blocks

| Layout | num_blocks | Arm | Python heap of scheduler (MiB) | vs Main (KiB) | bytes per block | `KVCacheBlock` size (B) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Full attention (Qwen3-8B) | 15,688 | Main | 54.5 |  | 0.0 | 96 |
| Full attention (Qwen3-8B) | 15,688 | PR `block` | 54.7 | 259 | 16.9 | 104 |
| Full attention (Qwen3-8B) | 15,688 | PR `auto` | 54.8 | 278 | 18.1 | 104 |
| KDA + MLA (GLM-5.3-Flash) | 6,040 | Main | 53.1 |  | 0.0 | 96 |
| KDA + MLA (GLM-5.3-Flash) | 6,040 | PR `block` | 53.3 | 201 | 34.1 | 104 |
| KDA + MLA (GLM-5.3-Flash) | 6,040 | PR `auto` | 53.3 | 201 | 34.1 | 104 |
| Sliding window + full attention (gpt-oss-20b) | 96,016 | Main | 66.3 |  | 0.0 | 96 |
| Sliding window + full attention (gpt-oss-20b) | 96,016 | PR `block` | 67.2 | 906 | 9.7 | 104 |
| Sliding window + full attention (gpt-oss-20b) | 96,016 | PR `auto` | 67.2 | 908 | 9.7 | 104 |

## Sweep: branches

Δheap = Python heap allocated by vLLM code and retained after all requests finish, relative to the empty scheduler (tracemalloc). Index = `sys.getsizeof` walk of the prefix-cache structures. Blocks = idle cached blocks in the pool (logical, no GPU).

| Layout | Point | Main Δheap KiB | PR `block` Δheap KiB | PR `auto` Δheap KiB | auto − block KiB | snapshots | auto − block per snapshot (B) | idle cached blocks Main / block / auto | snapshot-held blocks | states held | snapshot index KiB | pool index KiB block / auto | RSS Δ MiB Main / block / auto | evicted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| Full attention (Qwen3-8B) | B=1 | 21 | 21 | 21 | -0 | – | – | 161 / 161 / 161 | 0 | – | – | 11 / 11 | 0.0 / 0.3 / 0.3 | 0 |
|  | B=2 | 28 | 28 | 28 | -0 | – | – | 194 / 194 / 194 | 0 | – | – | 13 / 13 | 0.1 / 0.3 / 0.3 | 0 |
|  | B=4 | 35 | 35 | 35 | -0 | – | – | 260 / 260 / 260 | 0 | – | – | 18 / 18 | 0.2 / 0.3 / 0.3 | 0 |
|  | B=8 | 57 | 57 | 57 | -0 | – | – | 392 / 392 / 392 | 0 | – | – | 27 / 27 | 0.3 / 0.3 / 0.3 | 0 |
|  | B=16 | 84 | 84 | 84 | -0 | – | – | 656 / 656 / 656 | 0 | – | – | 44 / 44 | 0.3 / 0.3 / 0.3 | 0 |
|  | B=32 | 155 | 155 | 155 | -0 | – | – | 1,184 / 1,184 / 1,184 | 0 | – | – | 80 / 80 | 1.4 / 0.4 / 0.4 | 0 |
|  | B=64 | 298 | 297 | 298 | 0 | – | – | 2,240 / 2,240 / 2,240 | 0 | – | – | 151 / 151 | 7.4 / 6.5 / 6.5 | 0 |
|  | B=128 | 584 | 584 | 584 | -0 | – | – | 4,352 / 4,352 / 4,352 | 0 | – | – | 293 / 293 | 19.8 / 18.9 / 18.9 | 0 |
|  | B=256 | 1,154 | 1,154 | 1,154 | -0 | – | – | 8,576 / 8,576 / 8,576 | 0 | – | – | 578 / 578 | 44.5 / 43.5 / 43.6 | 0 |
|  | B=512 | 2,283 | 2,283 | 2,283 | -0 | – | – | 17,024 / 17,024 / 17,024 | 0 | – | – | 1,147 / 1,147 | 87.9 / 87.1 / 87.1 | 0 |
|  | B=1024 | 4,669 | 4,669 | 4,669 | -0 | – | – | 33,920 / 33,920 / 33,920 | 0 | – | – | 2,286 / 2,286 | 169.0 / 161.6 / 174.8 | 0 |
| KDA + MLA (GLM-5.3-Flash) | B=1 | 6 | 6 | 6 | 0 | 1 | 253 | 14 / 14 / 14 | 14 | 4 | 2 | 1 / 1 | 0.1 / 0.5 / 0.5 | 0 |
|  | B=2 | 10 | 10 | 12 | 2 | 3 | 548 | 32 / 32 / 32 | 32 | 12 | 4 | 2 / 2 | 0.2 / 0.6 / 0.6 | 0 |
|  | B=4 | 12 | 12 | 15 | 3 | 5 | 529 | 44 / 44 / 44 | 44 | 20 | 6 | 3 / 3 | 0.5 / 0.6 / 0.6 | 0 |
|  | B=8 | 21 | 20 | 26 | 6 | 9 | 667 | 68 / 68 / 68 | 68 | 36 | 10 | 5 / 5 | 0.7 / 0.6 / 0.6 | 0 |
|  | B=16 | 37 | 37 | 44 | 7 | 17 | 418 | 116 / 116 / 116 | 116 | 68 | 18 | 8 / 8 | 1.1 / 0.6 / 0.7 | 0 |
|  | B=32 | 70 | 74 | 83 | 9 | 33 | 291 | 212 / 212 / 212 | 212 | 132 | 33 | 14 / 14 | 7.2 / 6.8 / 6.8 | 0 |
|  | B=64 | 135 | 135 | 161 | 26 | 65 | 412 | 404 / 404 / 404 | 404 | 260 | 65 | 27 / 27 | 11.6 / 11.1 / 11.1 | 0 |
|  | B=128 | 264 | 273 | 322 | 49 | 129 | 392 | 788 / 788 / 788 | 788 | 516 | 130 | 53 / 53 | 28.1 / 27.7 / 27.7 | 0 |
|  | B=256 | 524 | 540 | 642 | 102 | 257 | 406 | 1,556 / 1,556 / 1,556 | 1,556 | 1028 | 261 | 105 / 105 | 83.8 / 83.3 / 83.4 | 0 |
|  | B=512 | 872 | 872 | 1,123 | 251 | 513 | 501 | 3,092 / 3,092 / 3,092 | 3,092 | 2052 | 517 | 208 / 208 | 179.1 / 178.6 / 178.7 | 0 |
|  | B=1024 | 1,536 | 1,536 | 2,086 | 550 | 1025 | 550 | 6,164 / 6,164 / 6,164 | 6,164 | 4100 | 1,030 | 415 / 415 | 352.7 / 352.2 / 352.6 | 0 |
| Sliding window + full attention (gpt-oss-20b) | B=1 | 21 | 21 | 24 | 3 | 2 | 1,568 | 163 / 163 / 164 | 164 | 4 | 4 | 11 / 11 | 0.1 / 0.2 / 0.2 | 0 |
|  | B=2 | 74 | 74 | 80 | 6 | 5 | 1,251 | 328 / 328 / 330 | 330 | 10 | 7 | 22 / 22 | 0.2 / 0.2 / 0.2 | 0 |
|  | B=4 | 81 | 81 | 91 | 9 | 9 | 1,064 | 398 / 398 / 402 | 402 | 18 | 10 | 27 / 27 | 0.3 / 0.2 / 0.2 | 0 |
|  | B=8 | 104 | 105 | 120 | 16 | 17 | 961 | 538 / 538 / 546 | 546 | 34 | 16 | 36 / 37 | 0.5 / 0.2 / 0.2 | 0 |
|  | B=16 | 151 | 151 | 180 | 29 | 33 | 909 | 818 / 818 / 834 | 834 | 66 | 28 | 55 / 56 | 0.5 / 0.2 / 0.2 | 0 |
|  | B=32 | 208 | 208 | 264 | 56 | 65 | 877 | 1,378 / 1,378 / 1,410 | 1,410 | 130 | 53 | 93 / 95 | 1.6 / 0.3 / 0.4 | 0 |
|  | B=64 | 358 | 358 | 467 | 109 | 129 | 864 | 2,498 / 2,498 / 2,562 | 2,562 | 258 | 102 | 168 / 173 | 7.9 / 6.3 / 6.4 | 0 |
|  | B=128 | 660 | 661 | 880 | 219 | 257 | 874 | 4,738 / 4,738 / 4,866 | 4,866 | 514 | 205 | 319 / 328 | 20.3 / 18.8 / 19.0 | 0 |
|  | B=256 | 1,263 | 1,263 | 1,703 | 440 | 513 | 879 | 9,218 / 9,218 / 9,474 | 9,474 | 1026 | 411 | 621 / 639 | 45.0 / 43.5 / 43.9 | 0 |
|  | B=512 | 2,442 | 2,442 | 3,315 | 873 | 1025 | 872 | 18,178 / 18,178 / 18,690 | 18,690 | 2050 | 815 | 1,225 / 1,260 | 88.7 / 87.1 / 87.9 | 0 |
|  | B=1024 | 4,929 | 4,929 | 6,670 | 1,741 | 2049 | 870 | 36,098 / 36,098 / 37,122 | 37,122 | 4098 | 1,625 | 2,433 / 2,502 | 175.7 / 174.3 / 175.7 | 0 |

## Sweep: turns

Δheap = Python heap allocated by vLLM code and retained after all requests finish, relative to the empty scheduler (tracemalloc). Index = `sys.getsizeof` walk of the prefix-cache structures. Blocks = idle cached blocks in the pool (logical, no GPU).

| Layout | Point | Main Δheap KiB | PR `block` Δheap KiB | PR `auto` Δheap KiB | auto − block KiB | snapshots | auto − block per snapshot (B) | idle cached blocks Main / block / auto | snapshot-held blocks | states held | snapshot index KiB | pool index KiB block / auto | RSS Δ MiB Main / block / auto | evicted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| Full attention (Qwen3-8B) | T=1 | 273 | 273 | 274 | 0 | – | – | 2,048 / 2,048 / 2,048 | 0 | – | – | 138 / 138 | 7.4 / 6.8 / 6.7 | 0 |
|  | T=2 | 290 | 290 | 290 | 0 | – | – | 2,208 / 2,208 / 2,208 | 0 | – | – | 149 / 149 | 8.3 / 7.6 / 7.5 | 0 |
|  | T=4 | 318 | 318 | 318 | 0 | – | – | 2,496 / 2,496 / 2,496 | 0 | – | – | 168 / 168 | 10.1 / 9.1 / 9.0 | 0 |
|  | T=8 | 449 | 448 | 449 | 0 | – | – | 3,088 / 3,088 / 3,088 | 0 | – | – | 208 / 208 | 13.8 / 13.3 / 13.1 | 0 |
|  | T=16 | 564 | 564 | 564 | 0 | – | – | 4,256 / 4,256 / 4,256 | 0 | – | – | 287 / 287 | 21.1 / 20.2 / 19.8 | 0 |
|  | T=32 | 940 | 940 | 940 | 0 | – | – | 6,608 / 6,608 / 6,608 | 0 | – | – | 445 / 445 | 35.3 / 34.8 / 34.8 | 0 |
| KDA + MLA (GLM-5.3-Flash) | T=1 | 52 | 52 | 74 | 22 | 32 | 695 | 256 / 256 / 256 | 256 | 128 | 31 | 17 / 17 | 20.9 / 20.5 / 20.6 | 0 |
|  | T=2 | 72 | 74 | 98 | 25 | 48 | 526 | 336 / 336 / 336 | 336 | 192 | 48 | 23 / 23 | 23.7 / 23.2 / 23.3 | 0 |
|  | T=4 | 101 | 103 | 155 | 52 | 80 | 663 | 496 / 496 / 496 | 496 | 320 | 80 | 34 / 34 | 30.3 / 30.0 / 30.0 | 0 |
|  | T=8 | 153 | 152 | 264 | 112 | 144 | 794 | 816 / 816 / 816 | 816 | 576 | 140 | 55 / 55 | 44.4 / 43.8 / 43.4 | 0 |
|  | T=16 | 256 | 252 | 480 | 228 | 272 | 859 | 1,456 / 1,456 / 1,456 | 1,456 | 1088 | 259 | 98 / 98 | 71.0 / 71.2 / 71.0 | 0 |
|  | T=32 | 459 | 459 | 933 | 474 | 544 | 892 | 2,816 / 2,816 / 2,816 | 2,816 | 2176 | 511 | 190 / 190 | 127.2 / 126.1 / 127.0 | 0 |
| Sliding window + full attention (gpt-oss-20b) | T=1 | 279 | 279 | 316 | 37 | 32 | 1,197 | 2,096 / 2,096 / 2,096 | 2,096 | 64 | 37 | 141 / 141 | 7.9 / 6.4 / 6.4 | 0 |
|  | T=2 | 299 | 299 | 359 | 61 | 64 | 975 | 2,288 / 2,288 / 2,304 | 2,304 | 128 | 59 | 154 / 155 | 8.8 / 7.2 / 7.3 | 0 |
|  | T=4 | 348 | 348 | 441 | 94 | 128 | 751 | 2,704 / 2,704 / 2,688 | 2,688 | 256 | 103 | 182 / 181 | 10.4 / 8.8 / 8.8 | 0 |
|  | T=8 | 521 | 521 | 681 | 161 | 256 | 642 | 3,552 / 3,552 / 3,472 | 3,472 | 512 | 192 | 239 / 234 | 14.3 / 13.1 / 13.2 | 0 |
|  | T=16 | 719 | 719 | 1,018 | 299 | 512 | 598 | 5,232 / 5,232 / 5,024 | 5,024 | 1024 | 374 | 353 / 339 | 21.7 / 20.1 / 20.6 | 0 |
|  | T=32 | 1,261 | 1,261 | 1,836 | 576 | 1024 | 576 | 8,608 / 8,608 / 8,144 | 8,144 | 2048 | 737 | 580 / 549 | 36.4 / 35.1 / 35.4 | 0 |

## Per-snapshot cost (least squares over sweep points)

| Layout | Sweep | snapshots (max) | slope of (auto − block) Δheap vs snapshots, B/snapshot | index bytes / snapshot | idle-block delta auto − block at max |
| --- | --- | ---: | ---: | ---: | ---: |
| KDA + MLA (GLM-5.3-Flash) | branches | 1,025 | 543 | 1,029 | +0 |
| KDA + MLA (GLM-5.3-Flash) | turns | 544 | 919 | 962 | +0 |
| Sliding window + full attention (gpt-oss-20b) | branches | 2,049 | 870 | 812 | +1,024 |
| Sliding window + full attention (gpt-oss-20b) | turns | 1,024 | 552 | 737 | -464 |

## Retained heap by allocating file at the largest sweep point (KiB, minus the empty scheduler)

**Full attention (Qwen3-8B), branches B=1024**

| File | Main | PR `block` | PR `auto` |
| --- | ---: | ---: | ---: |
| `vllm/v1/core/block_pool.py` | 4,626 | 4,626 | 4,626 |
| `vllm/v1/core/sched/scheduler.py` | 69 | 69 | 69 |
| `vllm/v1/attention/backend.py` | -49 | -49 | -49 |
| `vllm/v1/core/single_type_kv_cache_manager.py` | 13 | 13 | 13 |

**Full attention (Qwen3-8B), turns T=32**

| File | Main | PR `block` | PR `auto` |
| --- | ---: | ---: | ---: |
| `vllm/v1/core/block_pool.py` | 938 | 938 | 938 |

**KDA + MLA (GLM-5.3-Flash), branches B=1024**

| File | Main | PR `block` | PR `auto` |
| --- | ---: | ---: | ---: |
| `vllm/v1/core/snapshot.py` | 0 | 0 | 650 |
| `vllm/v1/core/block_pool.py` | 622 | 622 | 622 |
| `vllm/v1/core/kv_cache_utils.py` | 566 | 566 | 306 |
| `vllm/v1/core/single_type_kv_cache_manager.py` | 348 | 348 | 189 |
| `vllm/v1/core/snapshot_prefix_cache.py` | 0 | 0 | 237 |
| `vllm/v1/core/sched/scheduler.py` | 68 | 68 | 68 |
| `vllm/utils/hashing.py` | 0 | 0 | 67 |
| `vllm/utils/gc_utils.py` | 0 | 0 | 66 |

**KDA + MLA (GLM-5.3-Flash), turns T=32**

| File | Main | PR `block` | PR `auto` |
| --- | ---: | ---: | ---: |
| `vllm/v1/core/snapshot.py` | 0 | 0 | 349 |
| `vllm/v1/core/block_pool.py` | 289 | 289 | 289 |
| `vllm/v1/core/kv_cache_utils.py` | 175 | 175 | 163 |
| `vllm/v1/core/snapshot_prefix_cache.py` | 0 | 0 | 120 |
| `vllm/outputs.py` | 0 | 0 | -52 |
| `vllm/model_executor/layers/attention/mla_attention.py` | 0 | 0 | -51 |
| `vllm/v1/attention/backend.py` | -49 | -49 | -49 |
| `vllm/v1/core/single_type_kv_cache_manager.py` | 25 | 25 | 15 |

**Sliding window + full attention (gpt-oss-20b), branches B=1024**

| File | Main | PR `block` | PR `auto` |
| --- | ---: | ---: | ---: |
| `vllm/v1/core/block_pool.py` | 4,873 | 4,873 | 4,974 |
| `vllm/v1/core/snapshot.py` | 0 | 0 | 1,003 |
| `vllm/v1/core/snapshot_prefix_cache.py` | 0 | 0 | 369 |
| `vllm/utils/hashing.py` | 0 | 0 | 132 |
| `vllm/utils/gc_utils.py` | 0 | 0 | 122 |
| `vllm/v1/core/snapshot_kv_cache_coordinator.py` | 0 | 0 | 72 |
| `vllm/v1/core/sched/scheduler.py` | 69 | 69 | 69 |
| `vllm/distributed/parallel_state.py` | 0 | 0 | -57 |

**Sliding window + full attention (gpt-oss-20b), turns T=32**

| File | Main | PR `block` | PR `auto` |
| --- | ---: | ---: | ---: |
| `vllm/v1/core/block_pool.py` | 1,258 | 1,258 | 1,089 |
| `vllm/v1/core/snapshot.py` | 0 | 0 | 429 |
| `vllm/v1/core/snapshot_prefix_cache.py` | 0 | 0 | 201 |
| `vllm/utils/hashing.py` | 0 | 0 | 67 |
| `vllm/utils/gc_utils.py` | 0 | 0 | 66 |
| `vllm/distributed/device_communicators/all2all.py` | 0 | 0 | -53 |
| `vllm/outputs.py` | 0 | 0 | -52 |
| `vllm/model_executor/layers/attention/mla_attention.py` | 0 | 0 | -51 |

## Shared-prefix sweep: 64 branches, total prompt fixed

| Layout | shared fraction | Main Δheap KiB | PR `block` | PR `auto` | auto − block | snapshots | idle cached blocks Main / block / auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Full attention (Qwen3-8B) | 0.0 (0/10,277) | 1,302 | 1,302 | 1,302 | -0 | – | 10,304 / 10,304 / 10,304 |
|  | 0.25 (2,560/10,277) | 1,061 | 1,061 | 1,061 | 0 | – | 7,784 / 7,784 / 7,784 |
|  | 0.5 (5,120/10,277) | 668 | 668 | 668 | -0 | – | 5,264 / 5,264 / 5,264 |
|  | 0.75 (7,680/10,277) | 420 | 420 | 420 | 0 | – | 2,744 / 2,744 / 2,744 |
|  | 0.95 (9,728/10,277) | 115 | 115 | 115 | 0 | – | 728 / 728 / 728 |
| KDA + MLA (GLM-5.3-Flash) | 0.0 (0/21,797) | 185 | 185 | 218 | 33 | 64 | 896 / 896 / 896 |
|  | 0.25 (4,352/21,797) | 188 | 188 | 214 | 26 | 65 | 776 / 776 / 776 |
|  | 0.5 (10,880/21,797) | 152 | 153 | 177 | 24 | 65 | 590 / 590 / 590 |
|  | 0.75 (15,232/21,797) | 141 | 141 | 164 | 24 | 65 | 466 / 466 / 466 |
|  | 0.95 (19,584/21,797) | 120 | 120 | 143 | 22 | 65 | 342 / 342 / 342 |
| Sliding window + full attention (gpt-oss-20b) | 0.0 (0/10,277) | 1,317 | 1,317 | 1,487 | 170 | 128 | 10,432 / 10,432 / 10,496 |
|  | 0.25 (2,560/10,277) | 1,090 | 1,090 | 1,242 | 151 | 129 | 7,954 / 7,954 / 8,018 |
|  | 0.5 (5,120/10,277) | 712 | 712 | 844 | 132 | 129 | 5,474 / 5,474 / 5,538 |
|  | 0.75 (7,680/10,277) | 478 | 478 | 591 | 113 | 129 | 2,994 / 2,994 / 3,058 |
|  | 0.95 (9,728/10,277) | 182 | 182 | 282 | 100 | 129 | 1,010 / 1,010 / 1,074 |

## Capacity: 128 fresh requests (prefix-length prompt, 1,024 outputs) under a fixed block budget

| Layout | budget (blocks) | cache before | Arm | idle cached before | max running | running before 1st preemption | preemptions | steps | cached blocks evicted | snapshots removed / states dropped |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Full attention (Qwen3-8B) | 9,220 | empty | Main | 0 | 71 | 71 | 8 | 2081 | 10171 | 0 / 0 |
| Full attention (Qwen3-8B) | 9,220 | empty | PR `block` | 0 | 71 | 71 | 8 | 2081 | 10171 | 0 / 0 |
| Full attention (Qwen3-8B) | 9,220 | empty | PR `auto` | 0 | 71 | 71 | 8 | 2081 | 10171 | 0 / 0 |
| Full attention (Qwen3-8B) | 9,220 | 256 branches retained | Main | 8,576 | 71 | 71 | 8 | 2081 | 18747 | 0 / 0 |
| Full attention (Qwen3-8B) | 9,220 | 256 branches retained | PR `block` | 8,576 | 71 | 71 | 8 | 2081 | 18747 | 0 / 0 |
| Full attention (Qwen3-8B) | 9,220 | 256 branches retained | PR `auto` | 8,576 | 71 | 71 | 8 | 2081 | 18747 | 0 / 0 |
| KDA + MLA (GLM-5.3-Flash) | 898 | empty | Main | 0 | 63 | None | 0 | 3076 | 1015 | 0 / 0 |
| KDA + MLA (GLM-5.3-Flash) | 898 | empty | PR `block` | 0 | 63 | None | 0 | 3076 | 1015 | 0 / 0 |
| KDA + MLA (GLM-5.3-Flash) | 898 | empty | PR `auto` | 0 | 63 | None | 0 | 3076 | 1015 | 124 / 124 |
| KDA + MLA (GLM-5.3-Flash) | 898 | 256 branches retained | Main | 257 | 63 | None | 0 | 3076 | 1272 | 0 / 0 |
| KDA + MLA (GLM-5.3-Flash) | 898 | 256 branches retained | PR `block` | 257 | 63 | None | 0 | 3076 | 1272 | 0 / 0 |
| KDA + MLA (GLM-5.3-Flash) | 898 | 256 branches retained | PR `auto` | 257 | 63 | None | 0 | 3076 | 1272 | 132 / 125 |
| Sliding window + full attention (gpt-oss-20b) | 9,411 | empty | Main | 0 | 70 | 70 | 7 | 2081 | 10433 | 0 / 0 |
| Sliding window + full attention (gpt-oss-20b) | 9,411 | empty | PR `block` | 0 | 70 | 70 | 7 | 2081 | 10433 | 0 / 0 |
| Sliding window + full attention (gpt-oss-20b) | 9,411 | empty | PR `auto` | 0 | 70 | 70 | 7 | 2081 | 10601 | 144 / 72 |
| Sliding window + full attention (gpt-oss-20b) | 9,411 | 256 branches retained | Main | 9,162 | 70 | 70 | 7 | 2081 | 19595 | 0 / 0 |
| Sliding window + full attention (gpt-oss-20b) | 9,411 | 256 branches retained | PR `block` | 9,162 | 70 | 70 | 7 | 2081 | 19595 | 0 / 0 |
| Sliding window + full attention (gpt-oss-20b) | 9,411 | 256 branches retained | PR `auto` | 9,274 | 70 | 70 | 7 | 2081 | 19875 | 653 / 327 |

## Reclamation: 60 churn cycles under a tight budget, then reset_prefix_cache()

Each cycle: 4 continuing sessions, 8 branches of a system prompt that changes every 10 cycles, 4 cold requests, one abort during prefill, one during decode. Heap = vLLM-allocated Python heap (tracemalloc, filtered), at cycles 1, 10, ..., 60.

| Layout | Arm | revision | budget | heap c1 KiB | heap c10 | heap c60 | slope c10→c60 B/cycle | after reset − empty KiB | max snapshots | max tips | per-cycle drain checks failed | preemptions | evicted | RSS c10 → c60 MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Full attention (Qwen3-8B) | Main | `f943c94721` | 1,544 | 224 | 299 | 306 | 145 | 11 | – | – | 0 | 6 | 169766 | 6.8 → 13.6 |
| Full attention (Qwen3-8B) | PR `block` | `d6d8abf7ad` | 1,544 | 224 | 298 | 306 | 146 | 11 | – | – | 0 | 6 | 169766 | 6.7 → 13.7 |
| Full attention (Qwen3-8B) | PR `auto` | `d6d8abf7ad` | 1,544 | 224 | 298 | 306 | 152 | 11 | – | – | 0 | 6 | 169766 | 6.7 → 13.9 |
| Full attention (Qwen3-8B) | PR head `block` | `49dc2d9889` | 1,544 | 224 | 298 | 306 | 150 | 11 | – | – | 0 | 6 | 169766 | – |
| Full attention (Qwen3-8B) | PR head `auto` | `49dc2d9889` | 1,544 | 224 | 298 | 306 | 155 | 11 | – | – | 0 | 6 | 169766 | – |
| KDA + MLA (GLM-5.3-Flash) | Main | `f943c94721` | 168 | 42 | 91 | 91 | 174 | 20 | – | – | 0 | 31 | 13901 | 16.2 → 18.7 |
| KDA + MLA (GLM-5.3-Flash) | PR `block` | `d6d8abf7ad` | 168 | 42 | 93 | 91 | 167 | 20 | – | – | 0 | 31 | 13901 | 16.1 → 532.4 |
| KDA + MLA (GLM-5.3-Flash) | PR `auto` | `d6d8abf7ad` | 168 | 32 | 55 | 61 | 148 | 20 | 6 | 164 | 0 | 18 | 13769 | 15.9 → 18.5 |
| KDA + MLA (GLM-5.3-Flash) | PR head `block` | `49dc2d9889` | 168 | 42 | 93 | 91 | 153 | 20 | – | – | 0 | 31 | 13901 | – |
| KDA + MLA (GLM-5.3-Flash) | PR head `auto` | `49dc2d9889` | 168 | 32 | 54 | 60 | 193 | 20 | 6 | 164 | 0 | 18 | 13769 | – |
| Sliding window + full attention (gpt-oss-20b) | Main | `f943c94721` | 1,892 | 278 | 403 | 332 | -1,035 | 11 | – | – | 0 | 0 | 187855 | 6.8 → 13.8 |
| Sliding window + full attention (gpt-oss-20b) | PR `block` | `d6d8abf7ad` | 1,892 | 279 | 404 | 332 | -1,038 | 12 | – | – | 0 | 0 | 187855 | 6.6 → 14.0 |
| Sliding window + full attention (gpt-oss-20b) | PR `auto` | `d6d8abf7ad` | 1,892 | 305 | 370 | 230 | -3,029 | 12 | 163 | 0 | 0 | 1 | 176308 | 6.6 → 13.9 |
| Sliding window + full attention (gpt-oss-20b) | PR head `block` | `49dc2d9889` | 1,892 | 279 | 404 | 332 | -1,035 | 12 | – | – | 0 | 0 | 187855 | – |
| Sliding window + full attention (gpt-oss-20b) | PR head `auto` | `49dc2d9889` | 1,892 | 305 | 371 | 230 | -3,033 | 12 | 163 | 0 | 0 | 1 | 176308 | – |

## GPU: engine start with dummy weights (measured)

| Model | Arm | revision | resolved | num_blocks | nvidia-smi MiB after start | after workload | after reset | cached tokens (branches / turns) | snapshots after workload |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| gptoss20b_base_native | native | `f943c94721` | block | 94,032 | 157771 | 159145 | 159145 | 507,904 / 420,864 | None |
| gptoss20b_base_native_r2 | native | `f943c94721` | block | 95,520 | 160003 | 161377 | 161377 | 507,904 / 420,864 | None |
| gptoss20b_base_native_r3 | native | `f943c94721` | block | 95,520 | 160003 | 161377 | 161377 | 507,904 / 420,864 | None |
| gptoss20b_cand_auto | auto | `d6d8abf7ad` | snapshot | 95,520 | 160003 | 161377 | 161377 | 507,904 / 422,912 | 257 |
| gptoss20b_cand_auto_r2 | auto | `d6d8abf7ad` | snapshot | 95,520 | 160003 | 161377 | 161377 | 507,904 / 422,912 | 257 |
| gptoss20b_cand_block | block | `d6d8abf7ad` | block | 95,520 | 160003 | 161377 | 161377 | 507,904 / 420,864 | None |
| gptoss20b_cand_block_r3 | block | `d6d8abf7ad` | block | 95,520 | 160003 | 161377 | 161377 | 507,904 / 420,864 | None |
| qwen35_9b_base_native_r1 | native | `f943c94721` | block | 7,668 | 159199 | 163547 | 163547 | 499,968 / 414,720 | None |
| qwen35_9b_base_native_r2 | native | `f943c94721` | block | 7,668 | 159199 | 167823 | 168175 | 499,968 / 414,720 | None |
| qwen35_9b_cand_auto_r1 | auto | `d6d8abf7ad` | snapshot | 7,668 | 159199 | 163547 | 163547 | 499,968 / 414,720 | 129 |
| qwen35_9b_cand_auto_r2 | auto | `d6d8abf7ad` | snapshot | 7,668 | 163889 | 163547 | 163547 | 499,968 / 414,720 | 129 |
| qwen35_9b_cand_block_r1 | block | `d6d8abf7ad` | block | 7,668 | 159199 | 163547 | 163547 | 499,968 / 414,720 | None |
| qwen35_9b_cand_block_r2 | block | `d6d8abf7ad` | block | 7,477 | 158137 | 165175 | 165175 | 499,968 / 414,720 | None |
| qwen3_8b_base_native | native | `f943c94721` | block | 9,296 | 159337 | 103789 | 103789 | 516,096 / 422,912 | None |
| qwen3_8b_base_native_r3 | native | `f943c94721` | block | 15,688 | 159299 | 165051 | 165051 | 516,096 / 422,912 | None |
| qwen3_8b_base_native_r4 | native | `f943c94721` | block | 15,836 | 162103 | 162685 | 162685 | 516,096 / 422,912 | None |
| qwen3_8b_base_native_rerun | native | `f943c94721` | block | 15,392 | 160377 | 158653 | 158653 | 516,096 / 422,912 | None |
| qwen3_8b_cand_auto | auto | `d6d8abf7ad` | block | 15,688 | 159299 | 161317 | 161317 | 516,096 / 422,912 | None |
| qwen3_8b_cand_auto_r2 | auto | `d6d8abf7ad` | block | 16,646 | 167939 | 174853 | 174853 | 516,096 / 422,912 | None |
| qwen3_8b_cand_auto_r4 | auto | `d6d8abf7ad` | block | 15,376 | 159309 | 158509 | 158509 | 516,096 / 422,912 | None |
| qwen3_8b_cand_block | block | `d6d8abf7ad` | block | 15,688 | 159299 | 161317 | 161317 | 516,096 / 422,912 | None |
| qwen3_8b_cand_block_r3 | block | `d6d8abf7ad` | block | 15,688 | 159299 | 161317 | 161317 | 516,096 / 422,912 | None |
