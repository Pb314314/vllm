
### fa W1

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 2.783 | 2.639 | 2.750 |
| alloc: BlockPool.get_new_blocks | 0.229 (8) | 0.223 (8) | 0.226 (8) |
| alloc: KVCacheManager.allocate_slots | 1.609 (8) | 1.522 (8) | 1.605 (8) |
| alloc: coordinator.allocate_new_blocks | 0.329 (8) | 0.328 (8) | 0.329 (8) |
| commit: BlockPool.cache_full_blocks | 1.039 (8) | 0.949 (8) | 1.014 (8) |
| commit: coordinator.cache_blocks | 1.121 (8) | 1.024 (8) | 1.091 (8) |
| lookup: KVCacheManager.get_computed_blocks | 0.039 (1) | 0.035 (1) | 0.038 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.024 (1) | 0.022 (1) | 0.024 (1) |
| other: KVCacheManager.new_step_starts | 0.027 (8) | 0.026 (8) | 0.027 (8) |
| release: BlockPool.free_blocks | 0.188 (1) | 0.207 (1) | 0.198 (1) |
| release: KVCacheManager.free | 0.234 (1) | 0.257 (1) | 0.246 (1) |

### fa W2

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 2.731 | 2.696 | 2.621 |
| alloc: BlockPool.get_new_blocks | 0.006 (1) | 0.005 (1) | 0.005 (1) |
| alloc: BlockPool.touch | 0.276 (1) | 0.287 (1) | 0.280 (1) |
| alloc: KVCacheManager.allocate_slots | 0.579 (1) | 0.626 (1) | 0.621 (1) |
| alloc: coordinator.allocate_new_blocks | 0.023 (1) | 0.023 (1) | 0.025 (1) |
| alloc: coordinator.allocate_new_computed_blocks | 0.306 (1) | 0.320 (1) | 0.316 (1) |
| commit: BlockPool.cache_full_blocks | 0.015 (1) | 0.016 (1) | 0.014 (1) |
| commit: coordinator.cache_blocks | 0.030 (1) | 0.032 (1) | 0.030 (1) |
| lookup: KVCacheManager.get_computed_blocks | 1.401 (1) | 1.371 (1) | 1.367 (1) |
| lookup: coordinator.find_longest_cache_hit | 1.383 (1) | 1.350 (1) | 1.349 (1) |
| other: KVCacheManager.new_step_starts | 0.010 (1) | 0.011 (1) | 0.010 (1) |
| release: BlockPool.free_blocks | 0.198 (1) | 0.203 (1) | 0.215 (1) |
| release: KVCacheManager.free | 0.241 (1) | 0.246 (1) | 0.258 (1) |

### fa W3a

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 2.693 | 2.720 | 2.648 |
| alloc: BlockPool.get_new_blocks | 0.124 (4) | 0.116 (4) | 0.124 (4) |
| alloc: BlockPool.touch | 0.133 (1) | 0.162 (1) | 0.140 (1) |
| alloc: KVCacheManager.allocate_slots | 1.137 (4) | 1.136 (4) | 1.132 (4) |
| alloc: coordinator.allocate_new_blocks | 0.176 (4) | 0.167 (4) | 0.177 (4) |
| alloc: coordinator.allocate_new_computed_blocks | 0.159 (1) | 0.187 (1) | 0.162 (1) |
| commit: BlockPool.cache_full_blocks | 0.532 (4) | 0.518 (4) | 0.537 (4) |
| commit: coordinator.cache_blocks | 0.578 (4) | 0.562 (4) | 0.587 (4) |
| lookup: KVCacheManager.get_computed_blocks | 0.675 (1) | 0.678 (1) | 0.703 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.657 (1) | 0.660 (1) | 0.687 (1) |
| other: KVCacheManager.new_step_starts | 0.019 (4) | 0.020 (4) | 0.020 (4) |
| release: BlockPool.free_blocks | 0.198 (1) | 0.212 (1) | 0.200 (1) |
| release: KVCacheManager.free | 0.238 (1) | 0.252 (1) | 0.248 (1) |

### fa W3ca

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 2.706 | 2.820 | 2.648 |
| alloc: BlockPool.get_new_blocks | 0.112 (4) | 0.123 (4) | 0.127 (4) |
| alloc: BlockPool.touch | 0.142 (1) | 0.190 (1) | 0.138 (1) |
| alloc: KVCacheManager.allocate_slots | 1.147 (4) | 1.222 (4) | 1.153 (4) |
| alloc: coordinator.allocate_new_blocks | 0.165 (4) | 0.188 (4) | 0.179 (4) |
| alloc: coordinator.allocate_new_computed_blocks | 0.164 (1) | 0.222 (1) | 0.164 (1) |
| commit: BlockPool.cache_full_blocks | 0.557 (4) | 0.531 (4) | 0.550 (4) |
| commit: coordinator.cache_blocks | 0.603 (4) | 0.579 (4) | 0.595 (4) |
| lookup: KVCacheManager.get_computed_blocks | 0.685 (1) | 0.670 (1) | 0.709 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.668 (1) | 0.655 (1) | 0.689 (1) |
| other: KVCacheManager.new_step_starts | 0.020 (4) | 0.020 (4) | 0.017 (4) |
| release: BlockPool.free_blocks | 0.190 (1) | 0.204 (1) | 0.198 (1) |
| release: KVCacheManager.free | 0.232 (1) | 0.253 (1) | 0.244 (1) |

### fa W3cu

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 2.759 | 2.889 | 2.901 |
| alloc: BlockPool.get_new_blocks | 0.122 (4) | 0.121 (4) | 0.130 (4) |
| alloc: BlockPool.touch | 0.148 (1) | 0.175 (1) | 0.138 (1) |
| alloc: KVCacheManager.allocate_slots | 1.217 (4) | 1.218 (4) | 1.225 (4) |
| alloc: coordinator.allocate_new_blocks | 0.182 (4) | 0.181 (4) | 0.186 (4) |
| alloc: coordinator.allocate_new_computed_blocks | 0.172 (1) | 0.204 (1) | 0.164 (1) |
| commit: BlockPool.cache_full_blocks | 0.599 (4) | 0.543 (4) | 0.583 (4) |
| commit: coordinator.cache_blocks | 0.647 (4) | 0.590 (4) | 0.653 (4) |
| lookup: KVCacheManager.get_computed_blocks | 0.716 (1) | 0.741 (1) | 0.724 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.699 (1) | 0.721 (1) | 0.707 (1) |
| other: KVCacheManager.new_step_starts | 0.020 (4) | 0.021 (4) | 0.021 (4) |
| release: BlockPool.free_blocks | 0.188 (1) | 0.218 (1) | 0.217 (1) |
| release: KVCacheManager.free | 0.230 (1) | 0.269 (1) | 0.257 (1) |

### fa W3u

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 2.927 | 2.772 | 2.921 |
| alloc: BlockPool.get_new_blocks | 0.124 (4) | 0.117 (4) | 0.130 (4) |
| alloc: BlockPool.touch | 0.129 (1) | 0.166 (1) | 0.139 (1) |
| alloc: KVCacheManager.allocate_slots | 1.228 (4) | 1.162 (4) | 1.260 (4) |
| alloc: coordinator.allocate_new_blocks | 0.187 (4) | 0.168 (4) | 0.181 (4) |
| alloc: coordinator.allocate_new_computed_blocks | 0.157 (1) | 0.191 (1) | 0.172 (1) |
| commit: BlockPool.cache_full_blocks | 0.584 (4) | 0.541 (4) | 0.592 (4) |
| commit: coordinator.cache_blocks | 0.632 (4) | 0.588 (4) | 0.654 (4) |
| lookup: KVCacheManager.get_computed_blocks | 0.772 (1) | 0.702 (1) | 0.701 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.752 (1) | 0.682 (1) | 0.681 (1) |
| other: KVCacheManager.new_step_starts | 0.023 (4) | 0.019 (4) | 0.021 (4) |
| release: BlockPool.free_blocks | 0.199 (1) | 0.204 (1) | 0.207 (1) |
| release: KVCacheManager.free | 0.247 (1) | 0.247 (1) | 0.254 (1) |

### fa W4

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 98.765 | 98.650 | 98.459 |
| alloc: BlockPool.get_new_blocks | 0.910 (86) | 0.907 (86) | 0.921 (86) |
| alloc: BlockPool.touch | 1.804 (8) | 1.923 (8) | 1.934 (8) |
| alloc: KVCacheManager.allocate_slots | 44.205 (3101) | 44.425 (3101) | 44.205 (3101) |
| alloc: coordinator.allocate_new_blocks | 12.212 (3101) | 11.942 (3101) | 12.164 (3101) |
| alloc: coordinator.allocate_new_computed_blocks | 1.921 (8) | 2.045 (8) | 2.068 (8) |
| commit: BlockPool.cache_full_blocks | 4.136 (77) | 3.922 (77) | 3.975 (77) |
| commit: coordinator.cache_blocks | 9.379 (3101) | 9.289 (3101) | 9.253 (3101) |
| lookup: KVCacheManager.get_computed_blocks | 8.524 (12) | 8.413 (12) | 8.400 (12) |
| lookup: coordinator.find_longest_cache_hit | 8.421 (12) | 8.299 (12) | 8.298 (12) |
| other: KVCacheManager.new_step_starts | 0.839 (798) | 0.825 (798) | 0.855 (798) |
| release: BlockPool.free_blocks | 2.007 (12) | 2.200 (12) | 2.211 (12) |
| release: KVCacheManager.free | 2.476 (12) | 2.700 (12) | 2.705 (12) |

### fa W5f2

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 9.000 | 9.257 | 9.146 |
| alloc: BlockPool.get_new_blocks | 0.035 (4) | 0.035 (4) | 0.036 (4) |
| alloc: BlockPool.touch | 0.185 (2) | 0.194 (2) | 0.184 (2) |
| alloc: KVCacheManager.allocate_slots | 2.997 (128) | 3.178 (128) | 3.189 (128) |
| alloc: coordinator.allocate_new_blocks | 0.632 (128) | 0.636 (128) | 0.695 (128) |
| alloc: coordinator.allocate_new_computed_blocks | 0.225 (2) | 0.238 (2) | 0.239 (2) |
| commit: BlockPool.cache_full_blocks | 0.092 (2) | 0.084 (2) | 0.088 (2) |
| commit: coordinator.cache_blocks | 0.473 (128) | 0.502 (128) | 0.465 (128) |
| lookup: KVCacheManager.get_computed_blocks | 1.435 (2) | 1.378 (2) | 1.441 (2) |
| lookup: coordinator.find_longest_cache_hit | 1.405 (2) | 1.350 (2) | 1.413 (2) |
| other: KVCacheManager.new_step_starts | 0.104 (64) | 0.112 (64) | 0.121 (64) |
| release: BlockPool.free_blocks | 0.171 (2) | 0.189 (2) | 0.184 (2) |
| release: KVCacheManager.free | 0.241 (2) | 0.249 (2) | 0.244 (2) |

### fa W5f32

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 64.140 | 64.303 | 63.875 |
| alloc: BlockPool.get_new_blocks | 0.312 (66) | 0.320 (66) | 0.315 (66) |
| alloc: BlockPool.touch | 1.285 (32) | 1.273 (32) | 1.304 (32) |
| alloc: KVCacheManager.allocate_slots | 24.548 (2055) | 24.874 (2055) | 24.758 (2055) |
| alloc: coordinator.allocate_new_blocks | 4.785 (2055) | 4.800 (2055) | 4.826 (2055) |
| alloc: coordinator.allocate_new_computed_blocks | 1.567 (32) | 1.565 (32) | 1.573 (32) |
| commit: BlockPool.cache_full_blocks | 1.044 (39) | 1.059 (39) | 1.039 (39) |
| commit: coordinator.cache_blocks | 4.240 (2055) | 4.293 (2055) | 4.266 (2055) |
| lookup: KVCacheManager.get_computed_blocks | 18.157 (32) | 17.979 (32) | 17.875 (32) |
| lookup: coordinator.find_longest_cache_hit | 17.943 (32) | 17.779 (32) | 17.709 (32) |
| other: KVCacheManager.new_step_starts | 0.108 (72) | 0.107 (72) | 0.109 (72) |
| release: BlockPool.free_blocks | 1.848 (32) | 1.882 (32) | 1.887 (32) |
| release: KVCacheManager.free | 2.353 (32) | 2.404 (32) | 2.390 (32) |

### fa W6c

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 28.852 | 28.972 | 30.199 |
| alloc: BlockPool.get_new_blocks | 0.606 (32) | 0.593 (32) | 0.626 (32) |
| alloc: BlockPool.touch | 0.680 (8) | 0.559 (8) | 0.569 (8) |
| alloc: KVCacheManager.allocate_slots | 9.374 (264) | 10.721 (264) | 11.038 (264) |
| alloc: coordinator.allocate_new_blocks | 1.970 (264) | 3.144 (264) | 3.329 (264) |
| alloc: coordinator.allocate_new_computed_blocks | 0.786 (8) | 0.686 (8) | 0.678 (8) |
| commit: BlockPool.cache_full_blocks | 2.254 (24) | 2.162 (24) | 2.277 (24) |
| commit: coordinator.cache_blocks | 3.065 (264) | 2.949 (264) | 3.119 (264) |
| lookup: KVCacheManager.get_computed_blocks | 2.999 (16) | 2.949 (16) | 2.979 (16) |
| lookup: coordinator.find_longest_cache_hit | 2.833 (16) | 2.803 (16) | 2.806 (16) |
| other: KVCacheManager.new_step_starts | 0.397 (264) | 0.390 (264) | 0.458 (264) |
| release: BlockPool.free_blocks | 0.892 (16) | 0.922 (16) | 0.922 (16) |
| release: KVCacheManager.free | 1.233 (16) | 1.259 (16) | 1.265 (16) |

### fa W6p

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 37.076 | 37.698 | 36.627 |
| alloc: BlockPool.get_new_blocks | 10.519 (41) | 10.846 (41) | 10.268 (41) |
| alloc: BlockPool.touch | 0.267 (4) | 0.237 (4) | 0.228 (4) |
| alloc: KVCacheManager.allocate_slots | 19.643 (273) | 21.103 (273) | 20.672 (273) |
| alloc: coordinator.allocate_new_blocks | 11.910 (273) | 13.405 (273) | 12.836 (273) |
| alloc: coordinator.allocate_new_computed_blocks | 0.323 (4) | 0.292 (4) | 0.279 (4) |
| commit: BlockPool.cache_full_blocks | 3.165 (33) | 3.081 (33) | 3.145 (33) |
| commit: coordinator.cache_blocks | 4.040 (273) | 3.952 (273) | 3.970 (273) |
| evict: BlockPool._maybe_evict_cached_block | 5.797 (4992) | 6.009 (4992) | 5.763 (4992) |
| lookup: KVCacheManager.get_computed_blocks | 1.369 (16) | 1.392 (16) | 1.384 (16) |
| lookup: coordinator.find_longest_cache_hit | 1.224 (16) | 1.260 (16) | 1.254 (16) |
| other: KVCacheManager.new_step_starts | 0.415 (273) | 0.430 (273) | 0.435 (273) |
| release: BlockPool.free_blocks | 0.889 (16) | 0.957 (16) | 0.972 (16) |
| release: KVCacheManager.free | 1.233 (16) | 1.296 (16) | 1.298 (16) |

### fa_kda W1

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 2.640 | 2.674 | 2.590 |
| alloc: BlockPool.get_new_blocks | 0.113 (50) | 0.096 (50) | 0.101 (50) |
| alloc: KVCacheManager.allocate_slots | 1.486 (9) | 1.468 (9) | 1.453 (9) |
| alloc: coordinator.allocate_new_blocks | 0.352 (9) | 0.329 (9) | 0.318 (9) |
| commit: BlockPool.cache_full_blocks | 0.187 (45) | 0.175 (45) | 0.173 (45) |
| commit: SnapshotCache.commit | – | – | 0.038 (1) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.059 (2) |
| commit: coordinator.cache_blocks | 0.441 (10) | 0.448 (10) | 0.488 (10) |
| lookup: KVCacheManager.get_computed_blocks | 0.077 (1) | 0.066 (1) | 0.043 (1) |
| lookup: SnapshotCache.match | – | – | 0.023 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.060 (1) | 0.053 (1) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.043 (9) | 0.046 (9) | 0.049 (9) |
| release: BlockPool.free_blocks | 0.069 (30) | 0.071 (30) | 0.069 (30) |
| release: KVCacheManager.free | 0.071 (1) | 0.073 (1) | 0.109 (1) |
| release: SnapshotCache.finish_request | – | – | 0.008 (1) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.042 (1) |

### fa_kda W2

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 0.892 | 0.899 | 0.802 |
| acquire: SnapshotCache.acquire | – | – | 0.009 (1) |
| alloc: BlockPool.get_new_blocks | 0.011 (6) | 0.013 (6) | 0.010 (6) |
| alloc: BlockPool.touch | 0.024 (5) | 0.020 (5) | 0.017 (5) |
| alloc: KVCacheManager.allocate_slots | 0.308 (1) | 0.298 (1) | 0.287 (1) |
| alloc: coordinator.allocate_new_blocks | 0.048 (1) | 0.054 (1) | 0.045 (1) |
| alloc: coordinator.allocate_new_computed_blocks | 0.056 (1) | 0.059 (1) | 0.047 (1) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.008 (1) |
| commit: coordinator.cache_blocks | 0.035 (2) | 0.045 (2) | 0.036 (2) |
| lookup: KVCacheManager.get_computed_blocks | 0.124 (1) | 0.160 (1) | 0.058 (1) |
| lookup: SnapshotCache.match | – | – | 0.038 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.110 (1) | 0.143 (1) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.017 (1) | 0.016 (1) | 0.018 (1) |
| release: BlockPool.free_blocks | 0.014 (1) | 0.016 (1) | 0.012 (1) |
| release: KVCacheManager.free | 0.065 (1) | 0.068 (1) | 0.096 (1) |
| release: SnapshotCache.finish_request | – | – | 0.008 (1) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.050 (1) |

### fa_kda W3a

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 3.241 | 3.123 | 3.155 |
| alloc: BlockPool.get_new_blocks | 0.131 (55) | 0.114 (55) | 0.102 (55) |
| alloc: KVCacheManager.allocate_slots | 1.823 (10) | 1.718 (10) | 1.823 (10) |
| alloc: coordinator.allocate_new_blocks | 0.417 (10) | 0.393 (10) | 0.364 (10) |
| commit: BlockPool.cache_full_blocks | 0.234 (50) | 0.227 (50) | 0.227 (50) |
| commit: SnapshotCache.commit | – | – | 0.057 (2) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.089 (3) |
| commit: coordinator.cache_blocks | 0.552 (11) | 0.541 (11) | 0.652 (11) |
| lookup: KVCacheManager.get_computed_blocks | 0.129 (1) | 0.127 (1) | 0.071 (1) |
| lookup: SnapshotCache.match | – | – | 0.059 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.111 (1) | 0.112 (1) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.052 (10) | 0.053 (10) | 0.054 (10) |
| release: BlockPool.free_blocks | 0.080 (34) | 0.086 (34) | 0.073 (34) |
| release: KVCacheManager.free | 0.073 (1) | 0.077 (1) | 0.099 (1) |
| release: SnapshotCache.finish_request | – | – | 0.008 (1) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.042 (1) |

### fa_kda W3ca

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 2.038 | 2.268 | 2.184 |
| acquire: SnapshotCache.acquire | – | – | 0.010 (1) |
| alloc: BlockPool.get_new_blocks | 0.069 (30) | 0.067 (30) | 0.062 (30) |
| alloc: BlockPool.touch | 0.018 (5) | 0.016 (5) | 0.013 (5) |
| alloc: KVCacheManager.allocate_slots | 1.072 (5) | 1.165 (5) | 1.196 (5) |
| alloc: coordinator.allocate_new_blocks | 0.214 (5) | 0.234 (5) | 0.229 (5) |
| alloc: coordinator.allocate_new_computed_blocks | 0.052 (1) | 0.059 (1) | 0.043 (1) |
| commit: BlockPool.cache_full_blocks | 0.115 (25) | 0.127 (25) | 0.122 (25) |
| commit: SnapshotCache.commit | – | – | 0.034 (1) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.055 (2) |
| commit: coordinator.cache_blocks | 0.293 (6) | 0.325 (6) | 0.360 (6) |
| lookup: KVCacheManager.get_computed_blocks | 0.107 (1) | 0.129 (1) | 0.065 (1) |
| lookup: SnapshotCache.match | – | – | 0.052 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.092 (1) | 0.113 (1) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.033 (5) | 0.037 (5) | 0.039 (5) |
| release: BlockPool.free_blocks | 0.049 (18) | 0.059 (18) | 0.047 (18) |
| release: KVCacheManager.free | 0.076 (1) | 0.085 (1) | 0.105 (1) |
| release: SnapshotCache.finish_request | – | – | 0.009 (1) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.044 (1) |

### fa_kda W3cu

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 2.139 | 2.137 | 2.310 |
| acquire: SnapshotCache.acquire | – | – | 0.010 (1) |
| alloc: BlockPool.get_new_blocks | 0.074 (30) | 0.070 (30) | 0.064 (30) |
| alloc: BlockPool.touch | 0.026 (5) | 0.016 (5) | 0.014 (5) |
| alloc: KVCacheManager.allocate_slots | 1.142 (5) | 1.128 (5) | 1.270 (5) |
| alloc: coordinator.allocate_new_blocks | 0.220 (5) | 0.226 (5) | 0.242 (5) |
| alloc: coordinator.allocate_new_computed_blocks | 0.076 (1) | 0.053 (1) | 0.046 (1) |
| commit: BlockPool.cache_full_blocks | 0.120 (25) | 0.116 (25) | 0.120 (25) |
| commit: SnapshotCache.commit | – | – | 0.033 (1) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.056 (2) |
| commit: coordinator.cache_blocks | 0.289 (6) | 0.290 (6) | 0.372 (6) |
| lookup: KVCacheManager.get_computed_blocks | 0.115 (1) | 0.117 (1) | 0.067 (1) |
| lookup: SnapshotCache.match | – | – | 0.054 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.101 (1) | 0.101 (1) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.034 (5) | 0.035 (5) | 0.040 (5) |
| release: BlockPool.free_blocks | 0.060 (18) | 0.056 (18) | 0.049 (18) |
| release: KVCacheManager.free | 0.082 (1) | 0.077 (1) | 0.105 (1) |
| release: SnapshotCache.finish_request | – | – | 0.009 (1) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.047 (1) |

### fa_kda W3u

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 3.436 | 3.262 | 3.458 |
| alloc: BlockPool.get_new_blocks | 0.131 (55) | 0.108 (55) | 0.117 (55) |
| alloc: KVCacheManager.allocate_slots | 2.027 (10) | 1.916 (10) | 2.041 (10) |
| alloc: coordinator.allocate_new_blocks | 0.468 (10) | 0.410 (10) | 0.420 (10) |
| commit: BlockPool.cache_full_blocks | 0.275 (50) | 0.243 (50) | 0.237 (50) |
| commit: SnapshotCache.commit | – | – | 0.062 (2) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.101 (3) |
| commit: coordinator.cache_blocks | 0.620 (11) | 0.625 (11) | 0.700 (11) |
| lookup: KVCacheManager.get_computed_blocks | 0.133 (1) | 0.140 (1) | 0.070 (1) |
| lookup: SnapshotCache.match | – | – | 0.057 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.119 (1) | 0.125 (1) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.055 (10) | 0.057 (10) | 0.057 (10) |
| release: BlockPool.free_blocks | 0.085 (34) | 0.083 (34) | 0.083 (34) |
| release: KVCacheManager.free | 0.095 (1) | 0.075 (1) | 0.106 (1) |
| release: SnapshotCache.finish_request | – | – | 0.008 (1) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.041 (1) |

### fa_kda W4

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 174.807 | 169.335 | 175.444 |
| acquire: SnapshotCache.acquire | – | – | 0.033 (8) |
| alloc: BlockPool.get_new_blocks | 0.434 (268) | 0.409 (268) | 0.384 (268) |
| alloc: BlockPool.touch | 0.105 (40) | 0.105 (40) | 0.097 (40) |
| alloc: KVCacheManager.allocate_slots | 102.005 (3104) | 96.743 (3104) | 102.088 (3104) |
| alloc: coordinator.allocate_new_blocks | 21.104 (3104) | 20.837 (3104) | 24.872 (3104) |
| alloc: coordinator.allocate_new_computed_blocks | 0.254 (8) | 0.250 (8) | 0.229 (8) |
| commit: BlockPool.cache_full_blocks | 0.687 (205) | 0.604 (205) | 0.626 (205) |
| commit: SnapshotCache.commit | – | – | 0.224 (12) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.387 (24) |
| commit: coordinator.cache_blocks | 38.290 (6176) | 37.590 (6176) | 38.934 (6176) |
| evict: BlockPool.release_cache_held | – | – | 0.014 (12) |
| lookup: KVCacheManager.get_computed_blocks | 1.199 (36) | 1.147 (36) | 0.659 (36) |
| lookup: SnapshotCache.match | – | – | 0.492 (36) |
| lookup: coordinator.find_longest_cache_hit | 1.020 (36) | 0.973 (36) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 1.534 (800) | 1.521 (800) | 1.704 (800) |
| release: BlockPool.free_blocks | 0.464 (179) | 0.437 (179) | 0.386 (179) |
| release: KVCacheManager.free | 0.647 (12) | 0.659 (12) | 0.705 (12) |
| release: SnapshotCache.finish_request | – | – | 0.073 (12) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.343 (12) |

### fa_kda W5f2

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 15.681 | 16.229 | 14.370 |
| acquire: SnapshotCache.acquire | – | – | 0.005 (1) |
| alloc: BlockPool.get_new_blocks | 0.126 (55) | 0.130 (55) | 0.099 (55) |
| alloc: BlockPool.touch | 0.016 (5) | 0.012 (5) | 0.007 (5) |
| alloc: KVCacheManager.allocate_slots | 8.278 (134) | 8.258 (134) | 7.269 (134) |
| alloc: coordinator.allocate_new_blocks | 1.696 (133) | 1.658 (133) | 1.502 (133) |
| alloc: coordinator.allocate_new_computed_blocks | 0.050 (1) | 0.044 (1) | 0.029 (1) |
| commit: BlockPool.cache_full_blocks | 0.201 (35) | 0.188 (35) | 0.172 (35) |
| commit: SnapshotCache.commit | – | – | 0.105 (5) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.162 (5) |
| commit: coordinator.cache_blocks | 2.634 (261) | 2.897 (261) | 2.609 (261) |
| lookup: KVCacheManager.get_computed_blocks | 0.493 (7) | 0.549 (7) | 0.262 (7) |
| lookup: SnapshotCache.match | – | – | 0.211 (7) |
| lookup: coordinator.find_longest_cache_hit | 0.431 (7) | 0.482 (7) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.237 (69) | 0.234 (69) | 0.244 (69) |
| release: BlockPool.free_blocks | 0.094 (35) | 0.112 (35) | 0.080 (35) |
| release: KVCacheManager.free | 0.103 (2) | 0.108 (2) | 0.138 (2) |
| release: SnapshotCache.finish_request | – | – | 0.013 (2) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.073 (2) |

### fa_kda W5f32

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 102.006 | 99.649 | 99.550 |
| acquire: SnapshotCache.acquire | – | – | 0.082 (31) |
| alloc: BlockPool.get_new_blocks | 0.534 (510) | 0.516 (510) | 0.515 (510) |
| alloc: BlockPool.touch | 0.179 (155) | 0.170 (155) | 0.154 (155) |
| alloc: KVCacheManager.allocate_slots | 65.388 (2059) | 62.666 (2059) | 63.536 (2059) |
| alloc: coordinator.allocate_new_blocks | 12.574 (2058) | 12.669 (2058) | 12.490 (2058) |
| alloc: coordinator.allocate_new_computed_blocks | 0.635 (31) | 0.606 (31) | 0.534 (31) |
| commit: BlockPool.cache_full_blocks | 0.500 (210) | 0.469 (210) | 0.494 (210) |
| commit: SnapshotCache.commit | – | – | 0.606 (65) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.960 (70) |
| commit: coordinator.cache_blocks | 22.877 (4106) | 22.740 (4106) | 24.136 (4106) |
| evict: BlockPool.release_cache_held | – | – | 0.024 (32) |
| lookup: KVCacheManager.get_computed_blocks | 1.655 (45) | 1.653 (45) | 0.702 (45) |
| lookup: SnapshotCache.match | – | – | 0.566 (45) |
| lookup: coordinator.find_longest_cache_hit | 1.499 (45) | 1.504 (45) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.201 (78) | 0.188 (78) | 0.223 (78) |
| release: BlockPool.free_blocks | 0.513 (333) | 0.529 (333) | 0.527 (333) |
| release: KVCacheManager.free | 0.856 (32) | 0.872 (32) | 1.105 (32) |
| release: SnapshotCache.finish_request | – | – | 0.088 (32) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.569 (32) |

### fa_kda W6c

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 37.811 | 38.807 | 45.858 |
| acquire: SnapshotCache.acquire | – | – | 0.041 (8) |
| alloc: BlockPool.get_new_blocks | 0.396 (208) | 0.415 (208) | 0.412 (208) |
| alloc: BlockPool.touch | 0.072 (40) | 0.066 (40) | 0.067 (40) |
| alloc: KVCacheManager.allocate_slots | 18.091 (272) | 17.901 (272) | 19.460 (272) |
| alloc: coordinator.allocate_new_blocks | 4.481 (272) | 4.689 (272) | 4.183 (272) |
| alloc: coordinator.allocate_new_computed_blocks | 0.227 (8) | 0.240 (8) | 0.202 (8) |
| commit: BlockPool.cache_full_blocks | 0.493 (120) | 0.507 (120) | 0.541 (120) |
| commit: SnapshotCache.commit | – | – | 0.225 (8) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.437 (24) |
| commit: coordinator.cache_blocks | 5.599 (528) | 5.756 (528) | 6.294 (528) |
| evict: BlockPool.release_cache_held | – | – | 0.021 (16) |
| lookup: KVCacheManager.get_computed_blocks | 0.867 (16) | 0.834 (16) | 0.456 (16) |
| lookup: SnapshotCache.match | – | – | 0.325 (16) |
| lookup: coordinator.find_longest_cache_hit | 0.717 (16) | 0.688 (16) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.754 (272) | 0.813 (272) | 0.962 (272) |
| release: BlockPool.free_blocks | 0.303 (120) | 0.328 (120) | 0.306 (120) |
| release: KVCacheManager.free | 0.704 (16) | 0.763 (16) | 0.983 (16) |
| release: SnapshotCache.finish_request | – | – | 0.101 (16) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.548 (16) |

### fa_kda W6p

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 38.128 | 37.666 | 39.855 |
| acquire: SnapshotCache.acquire | – | – | 0.010 (2) |
| alloc: BlockPool.get_new_blocks | 1.085 (293) | 1.006 (293) | 1.348 (292) |
| alloc: BlockPool.touch | 0.020 (10) | 0.017 (10) | 0.016 (10) |
| alloc: KVCacheManager.allocate_slots | 18.586 (285) | 18.004 (285) | 18.489 (284) |
| alloc: coordinator.allocate_new_blocks | 4.969 (285) | 4.879 (285) | 3.626 (284) |
| alloc: coordinator.allocate_new_computed_blocks | 0.066 (2) | 0.061 (2) | 0.052 (2) |
| commit: BlockPool.cache_full_blocks | 0.678 (210) | 0.668 (210) | 0.709 (210) |
| commit: SnapshotCache.commit | – | – | 0.299 (14) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.510 (30) |
| commit: coordinator.cache_blocks | 5.742 (541) | 5.547 (541) | 6.245 (540) |
| evict: BlockPool._maybe_evict_cached_block | 0.339 (212) | 0.329 (212) | 0.291 (228) |
| evict: BlockPool.release_cache_held | – | – | 0.581 (28) |
| evict: SnapshotCache.evict | – | – | 0.236 (12) |
| lookup: KVCacheManager.get_computed_blocks | 0.673 (16) | 0.664 (16) | 0.393 (16) |
| lookup: SnapshotCache.match | – | – | 0.272 (16) |
| lookup: coordinator.find_longest_cache_hit | 0.537 (16) | 0.524 (16) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.769 (285) | 0.797 (285) | 0.879 (284) |
| release: BlockPool.free_blocks | 0.346 (153) | 0.360 (153) | 0.315 (150) |
| release: KVCacheManager.free | 0.645 (16) | 0.691 (16) | 0.858 (16) |
| release: SnapshotCache.finish_request | – | – | 0.097 (16) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.486 (16) |

### fa_swa W1

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 4.372 | 4.149 | 4.568 |
| alloc: BlockPool.get_new_blocks | 0.412 (16) | 0.398 (16) | 0.393 (16) |
| alloc: KVCacheManager.allocate_slots | 2.825 (8) | 2.646 (8) | 3.243 (8) |
| alloc: coordinator.allocate_new_blocks | 0.562 (8) | 0.559 (8) | 0.545 (8) |
| commit: BlockPool.cache_full_blocks | 1.225 (16) | 1.058 (16) | 1.040 (17) |
| commit: SnapshotCache.commit | – | – | 0.305 (2) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.588 (9) |
| commit: coordinator.cache_blocks | 1.401 (8) | 1.228 (8) | 1.838 (8) |
| lookup: KVCacheManager.get_computed_blocks | 0.067 (1) | 0.080 (1) | 0.035 (1) |
| lookup: SnapshotCache.match | – | – | 0.022 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.054 (1) | 0.064 (1) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.033 (8) | 0.033 (8) | 0.039 (8) |
| release: BlockPool.free_blocks | 0.437 (8) | 0.426 (8) | 0.403 (8) |
| release: KVCacheManager.free | 0.488 (1) | 0.449 (1) | 0.313 (1) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.039 (1) |

### fa_swa W2

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 2.760 | 2.958 | 1.562 |
| acquire: SnapshotCache.acquire | – | – | 0.010 (1) |
| alloc: BlockPool.get_new_blocks | 0.006 (2) | 0.007 (2) | 0.007 (2) |
| alloc: BlockPool.touch | 0.261 (2) | 0.295 (2) | 0.280 (2) |
| alloc: KVCacheManager.allocate_slots | 0.652 (1) | 0.725 (1) | 0.744 (1) |
| alloc: coordinator.allocate_new_blocks | 0.027 (1) | 0.032 (1) | 0.028 (1) |
| alloc: coordinator.allocate_new_computed_blocks | 0.302 (1) | 0.342 (1) | 0.323 (1) |
| commit: BlockPool.cache_full_blocks | 0.019 (2) | 0.021 (2) | 0.028 (3) |
| commit: SnapshotCache.commit | – | – | 0.009 (1) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 0.037 (2) |
| commit: coordinator.cache_blocks | 0.048 (1) | 0.054 (1) | 0.089 (1) |
| lookup: KVCacheManager.get_computed_blocks | 1.353 (1) | 1.433 (1) | 0.073 (1) |
| lookup: SnapshotCache.match | – | – | 0.061 (1) |
| lookup: coordinator.find_longest_cache_hit | 1.336 (1) | 1.410 (1) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.011 (1) | 0.012 (1) | 0.015 (1) |
| release: BlockPool.free_blocks | 0.210 (1) | 0.220 (1) | 0.178 (1) |
| release: KVCacheManager.free | 0.279 (1) | 0.285 (1) | 0.292 (1) |
| release: SnapshotCache.finish_request | – | – | 0.005 (1) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.045 (1) |

### fa_swa W3a

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 6.077 | 5.997 | 9.570 |
| alloc: BlockPool.get_new_blocks | 0.414 (16) | 0.404 (16) | 0.408 (16) |
| alloc: KVCacheManager.allocate_slots | 3.618 (8) | 3.506 (8) | 6.668 (8) |
| alloc: coordinator.allocate_new_blocks | 0.579 (8) | 0.590 (8) | 0.567 (8) |
| commit: BlockPool.cache_full_blocks | 2.008 (16) | 1.894 (16) | 1.870 (17) |
| commit: SnapshotCache.commit | – | – | 0.320 (3) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 3.139 (9) |
| commit: coordinator.cache_blocks | 2.197 (8) | 2.060 (8) | 5.241 (8) |
| lookup: KVCacheManager.get_computed_blocks | 1.063 (1) | 1.123 (1) | 1.655 (1) |
| lookup: SnapshotCache.match | – | – | 1.640 (1) |
| lookup: coordinator.find_longest_cache_hit | 1.049 (1) | 1.105 (1) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.032 (8) | 0.037 (8) | 0.044 (8) |
| release: BlockPool.free_blocks | 0.401 (8) | 0.423 (8) | 0.392 (8) |
| release: KVCacheManager.free | 0.503 (1) | 0.487 (1) | 0.306 (1) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.037 (1) |

### fa_swa W3ca

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 3.615 | 3.967 | 4.770 |
| acquire: SnapshotCache.acquire | – | – | 0.010 (1) |
| alloc: BlockPool.get_new_blocks | 0.227 (8) | 0.217 (8) | 0.231 (8) |
| alloc: BlockPool.touch | 0.135 (2) | 0.149 (2) | 0.138 (2) |
| alloc: KVCacheManager.allocate_slots | 1.697 (4) | 1.824 (4) | 3.624 (4) |
| alloc: coordinator.allocate_new_blocks | 0.308 (4) | 0.305 (4) | 0.332 (4) |
| alloc: coordinator.allocate_new_computed_blocks | 0.166 (1) | 0.183 (1) | 0.167 (1) |
| commit: BlockPool.cache_full_blocks | 0.633 (8) | 0.641 (8) | 0.619 (9) |
| commit: SnapshotCache.commit | – | – | 0.175 (2) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 1.681 (5) |
| commit: coordinator.cache_blocks | 0.723 (4) | 0.736 (4) | 2.506 (4) |
| lookup: KVCacheManager.get_computed_blocks | 0.732 (1) | 0.770 (1) | 0.111 (1) |
| lookup: SnapshotCache.match | – | – | 0.098 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.712 (1) | 0.749 (1) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.022 (4) | 0.029 (4) | 0.029 (4) |
| release: BlockPool.free_blocks | 0.306 (4) | 0.333 (4) | 0.297 (4) |
| release: KVCacheManager.free | 0.429 (1) | 0.469 (1) | 0.315 (1) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.041 (1) |

### fa_swa W3cu

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 3.706 | 3.569 | 4.934 |
| acquire: SnapshotCache.acquire | – | – | 0.010 (1) |
| alloc: BlockPool.get_new_blocks | 0.215 (8) | 0.206 (8) | 0.229 (8) |
| alloc: BlockPool.touch | 0.140 (2) | 0.156 (2) | 0.139 (2) |
| alloc: KVCacheManager.allocate_slots | 1.757 (4) | 1.683 (4) | 3.737 (4) |
| alloc: coordinator.allocate_new_blocks | 0.296 (4) | 0.305 (4) | 0.333 (4) |
| alloc: coordinator.allocate_new_computed_blocks | 0.169 (1) | 0.186 (1) | 0.169 (1) |
| commit: BlockPool.cache_full_blocks | 0.649 (8) | 0.572 (8) | 0.606 (9) |
| commit: SnapshotCache.commit | – | – | 0.177 (2) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 1.782 (5) |
| commit: coordinator.cache_blocks | 0.764 (4) | 0.668 (4) | 2.549 (4) |
| lookup: KVCacheManager.get_computed_blocks | 0.798 (1) | 0.752 (1) | 0.102 (1) |
| lookup: SnapshotCache.match | – | – | 0.089 (1) |
| lookup: coordinator.find_longest_cache_hit | 0.779 (1) | 0.723 (1) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.022 (4) | 0.023 (4) | 0.030 (4) |
| release: BlockPool.free_blocks | 0.306 (4) | 0.333 (4) | 0.284 (4) |
| release: KVCacheManager.free | 0.459 (1) | 0.449 (1) | 0.323 (1) |
| release: SnapshotCache.finish_request | – | – | 0.005 (1) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.042 (1) |

### fa_swa W3u

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 6.276 | 6.443 | 10.286 |
| alloc: BlockPool.get_new_blocks | 0.425 (16) | 0.421 (16) | 0.419 (16) |
| alloc: KVCacheManager.allocate_slots | 3.790 (8) | 3.814 (8) | 6.899 (8) |
| alloc: coordinator.allocate_new_blocks | 0.601 (8) | 0.614 (8) | 0.591 (8) |
| commit: BlockPool.cache_full_blocks | 2.114 (16) | 2.035 (16) | 1.956 (17) |
| commit: SnapshotCache.commit | – | – | 0.329 (3) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 3.212 (9) |
| commit: coordinator.cache_blocks | 2.298 (8) | 2.231 (8) | 5.420 (8) |
| lookup: KVCacheManager.get_computed_blocks | 1.108 (1) | 1.150 (1) | 1.743 (1) |
| lookup: SnapshotCache.match | – | – | 1.713 (1) |
| lookup: coordinator.find_longest_cache_hit | 1.095 (1) | 1.134 (1) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.035 (8) | 0.040 (8) | 0.046 (8) |
| release: BlockPool.free_blocks | 0.418 (8) | 0.435 (8) | 0.398 (8) |
| release: KVCacheManager.free | 0.435 (1) | 0.492 (1) | 0.312 (1) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.039 (1) |

### fa_swa W4

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 120.649 | 124.255 | 122.544 |
| acquire: SnapshotCache.acquire | – | – | 0.038 (8) |
| alloc: BlockPool.get_new_blocks | 1.747 (172) | 1.663 (172) | 1.720 (172) |
| alloc: BlockPool.touch | 1.807 (16) | 1.936 (16) | 1.934 (16) |
| alloc: KVCacheManager.allocate_slots | 63.297 (3101) | 67.299 (3101) | 70.893 (3101) |
| alloc: coordinator.allocate_new_blocks | 16.392 (3101) | 18.809 (3101) | 18.546 (3101) |
| alloc: coordinator.allocate_new_computed_blocks | 1.998 (8) | 2.133 (8) | 2.113 (8) |
| commit: BlockPool.cache_full_blocks | 4.832 (154) | 4.442 (154) | 4.593 (166) |
| commit: SnapshotCache.commit | – | – | 1.474 (36) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 9.785 (127) |
| commit: coordinator.cache_blocks | 13.013 (3101) | 12.898 (3101) | 18.064 (3101) |
| evict: BlockPool.release_cache_held | – | – | 0.015 (12) |
| lookup: KVCacheManager.get_computed_blocks | 8.737 (12) | 8.638 (12) | 0.668 (12) |
| lookup: SnapshotCache.match | – | – | 0.588 (12) |
| lookup: coordinator.find_longest_cache_hit | 8.624 (12) | 8.520 (12) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.986 (798) | 1.037 (798) | 1.198 (798) |
| release: BlockPool.free_blocks | 2.864 (89) | 3.221 (89) | 2.739 (89) |
| release: KVCacheManager.free | 2.697 (12) | 2.967 (12) | 3.197 (12) |
| release: SnapshotCache.finish_request | – | – | 0.031 (12) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.661 (12) |

### fa_swa W5f2

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 12.954 | 14.370 | 14.911 |
| acquire: SnapshotCache.acquire | – | – | 0.006 (1) |
| alloc: BlockPool.get_new_blocks | 0.286 (16) | 0.288 (16) | 0.284 (16) |
| alloc: BlockPool.touch | 0.134 (2) | 0.150 (2) | 0.039 (2) |
| alloc: KVCacheManager.allocate_slots | 6.304 (132) | 6.911 (132) | 8.075 (132) |
| alloc: coordinator.allocate_new_blocks | 1.110 (132) | 1.317 (132) | 1.148 (132) |
| alloc: coordinator.allocate_new_computed_blocks | 0.160 (1) | 0.176 (1) | 0.062 (1) |
| commit: BlockPool.cache_full_blocks | 1.799 (12) | 1.761 (12) | 1.833 (14) |
| commit: SnapshotCache.commit | – | – | 0.243 (5) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 1.990 (10) |
| commit: coordinator.cache_blocks | 2.432 (132) | 2.418 (132) | 4.196 (132) |
| lookup: KVCacheManager.get_computed_blocks | 1.776 (2) | 1.883 (2) | 1.778 (2) |
| lookup: SnapshotCache.match | – | – | 1.755 (2) |
| lookup: coordinator.find_longest_cache_hit | 1.749 (2) | 1.848 (2) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.140 (68) | 0.166 (68) | 0.166 (68) |
| release: BlockPool.free_blocks | 0.347 (8) | 0.397 (8) | 0.306 (8) |
| release: KVCacheManager.free | 0.308 (2) | 0.362 (2) | 0.327 (2) |
| release: SnapshotCache.finish_request | – | – | 0.009 (2) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.073 (2) |

### fa_swa W5f32

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 79.258 | 80.345 | 66.645 |
| acquire: SnapshotCache.acquire | – | – | 0.079 (31) |
| alloc: BlockPool.get_new_blocks | 0.764 (140) | 0.750 (140) | 0.766 (140) |
| alloc: BlockPool.touch | 1.262 (62) | 1.264 (62) | 1.163 (62) |
| alloc: KVCacheManager.allocate_slots | 36.521 (2059) | 37.295 (2059) | 39.904 (2059) |
| alloc: coordinator.allocate_new_blocks | 7.266 (2059) | 7.439 (2059) | 7.460 (2059) |
| alloc: coordinator.allocate_new_computed_blocks | 1.729 (31) | 1.723 (31) | 1.588 (31) |
| commit: BlockPool.cache_full_blocks | 1.922 (86) | 1.965 (86) | 2.069 (118) |
| commit: SnapshotCache.commit | – | – | 0.938 (65) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 4.879 (244) |
| commit: coordinator.cache_blocks | 6.846 (2059) | 6.950 (2059) | 9.563 (2059) |
| evict: BlockPool.release_cache_held | – | – | 0.025 (32) |
| lookup: KVCacheManager.get_computed_blocks | 18.794 (32) | 18.777 (32) | 2.239 (32) |
| lookup: SnapshotCache.match | – | – | 2.119 (32) |
| lookup: coordinator.find_longest_cache_hit | 18.595 (32) | 18.579 (32) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.140 (76) | 0.158 (76) | 0.172 (76) |
| release: BlockPool.free_blocks | 2.238 (75) | 2.314 (75) | 2.202 (75) |
| release: KVCacheManager.free | 2.837 (32) | 2.943 (32) | 3.345 (32) |
| release: SnapshotCache.finish_request | – | – | 0.068 (32) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.618 (32) |

### fa_swa W6c

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 35.917 | 34.270 | 39.780 |
| acquire: SnapshotCache.acquire | – | – | 0.042 (8) |
| alloc: BlockPool.get_new_blocks | 1.076 (64) | 0.993 (64) | 1.094 (64) |
| alloc: BlockPool.touch | 0.681 (16) | 0.569 (16) | 0.588 (16) |
| alloc: KVCacheManager.allocate_slots | 14.884 (264) | 14.942 (264) | 20.610 (264) |
| alloc: coordinator.allocate_new_blocks | 3.124 (264) | 3.976 (264) | 3.067 (264) |
| alloc: coordinator.allocate_new_computed_blocks | 0.820 (8) | 0.712 (8) | 0.713 (8) |
| commit: BlockPool.cache_full_blocks | 2.553 (48) | 2.342 (48) | 2.543 (64) |
| commit: SnapshotCache.commit | – | – | 0.947 (24) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 6.326 (56) |
| commit: coordinator.cache_blocks | 4.049 (264) | 3.796 (264) | 9.859 (264) |
| evict: BlockPool.release_cache_held | – | – | 0.022 (16) |
| lookup: KVCacheManager.get_computed_blocks | 3.374 (16) | 3.349 (16) | 0.638 (16) |
| lookup: SnapshotCache.match | – | – | 0.514 (16) |
| lookup: coordinator.find_longest_cache_hit | 3.209 (16) | 3.184 (16) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.456 (264) | 0.479 (264) | 0.618 (264) |
| release: BlockPool.free_blocks | 1.405 (40) | 1.434 (40) | 1.269 (40) |
| release: KVCacheManager.free | 1.490 (16) | 1.461 (16) | 1.793 (16) |
| release: SnapshotCache.finish_request | – | – | 0.076 (16) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.531 (16) |

### fa_swa W6p

| Operation (inclusive) | base-native ms (calls) | cand-block ms (calls) | cand-auto ms (calls) |
| --- | ---: | ---: | ---: |
| scheduler total | 45.323 | 46.354 | 58.879 |
| acquire: SnapshotCache.acquire | – | – | 0.011 (2) |
| alloc: BlockPool.get_new_blocks | 12.315 (88) | 12.554 (88) | 15.822 (88) |
| alloc: BlockPool.touch | 0.167 (4) | 0.142 (4) | 0.147 (4) |
| alloc: KVCacheManager.allocate_slots | 26.968 (276) | 28.377 (276) | 40.640 (276) |
| alloc: coordinator.allocate_new_blocks | 14.487 (276) | 15.754 (276) | 18.123 (276) |
| alloc: coordinator.allocate_new_computed_blocks | 0.212 (2) | 0.179 (2) | 0.180 (2) |
| commit: BlockPool.cache_full_blocks | 3.841 (72) | 3.800 (72) | 3.879 (88) |
| commit: SnapshotCache.commit | – | – | 1.316 (24) |
| commit: SnapshotKVCacheCoordinator._commit_snapshots | – | – | 10.002 (68) |
| commit: coordinator.cache_blocks | 5.430 (276) | 5.274 (276) | 15.041 (276) |
| evict: BlockPool._maybe_evict_cached_block | 6.425 (5829) | 6.739 (5829) | 7.287 (6276) |
| evict: BlockPool.release_cache_held | – | – | 13.209 (28) |
| evict: SnapshotCache.evict | – | – | 0.802 (12) |
| lookup: KVCacheManager.get_computed_blocks | 1.701 (16) | 1.723 (16) | 1.734 (16) |
| lookup: SnapshotCache.match | – | – | 0.404 (16) |
| lookup: coordinator.find_longest_cache_hit | 1.565 (16) | 1.581 (16) | 0.000 (0) |
| other: KVCacheManager.new_step_starts | 0.462 (276) | 0.519 (276) | 0.622 (276) |
| release: BlockPool.free_blocks | 1.745 (52) | 1.796 (52) | 1.589 (52) |
| release: KVCacheManager.free | 1.438 (16) | 1.540 (16) | 1.746 (16) |
| release: SnapshotCache.finish_request | – | – | 0.065 (16) |
| release: SnapshotKVCacheCoordinator._finish_request | – | – | 0.518 (16) |
