# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""External-store cache-hit coordinator for MooncakeStoreConnector."""

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from vllm.utils.math_utils import round_up
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    is_mamba_group,
    resolve_dcp_kv_block_size,
)
from vllm.v1.core.prefix_snapshot import (
    SnapshotLayout,
    kept_masks,
    resume_masks,
    snapshot_groups,
    snapshot_hit_blocks,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class ExternalCachedBlockPool:
    """Duck-typed BlockPool backed by a `(group_id, hash)` exists set."""

    def __init__(
        self,
        hash_block_size: int,
        exists: set[tuple[int, bytes]],
    ) -> None:
        self._exists = exists
        self.hash_block_size = hash_block_size
        self.null_block = KVCacheBlock(block_id=0)
        # Dummy ID 1 for present block for duck-typing.
        self._present_block = KVCacheBlock(block_id=1)

    def get_cached_block(
        self,
        block_hash: BlockHash,
        group_ids: list[int],
    ) -> list[KVCacheBlock] | None:
        # Mirrors BlockPool.get_cached_block: hit only when every group_id
        # (groups sharing a spec) has the hash cached.
        h = bytes(block_hash)
        if all((g, h) in self._exists for g in group_ids):
            return [self._present_block] * len(group_ids)
        return None

    def contains(self, group_id: int, block_hash: BlockHash) -> bool:
        """Return whether a group has a loadable key for this hash."""
        return (group_id, bytes(block_hash)) in self._exists


class MooncakeStoreCoordinator:
    """Mirror of `HybridKVCacheCoordinator.find_longest_cache_hit` over an
    `ExternalCachedBlockPool`."""

    def __init__(
        self,
        kv_cache_groups: list[KVCacheGroup],
        scheduler_block_size: int,
        hash_block_size: int,
        retention_interval: int | None = None,
        enable_partial_hash_hits: bool = False,
        num_hash_lookahead_tokens: int = 0,
        group_ids: Sequence[int] | None = None,
    ) -> None:
        # Match core's alignment requirements for prefix-cacheable groups.
        assert all(
            g.block_size % hash_block_size == 0
            for g in kv_cache_groups
            if g.prefix_cacheable
        ), "block_size must be divisible by hash_block_size"
        assert scheduler_block_size % hash_block_size == 0, (
            f"scheduler_block_size ({scheduler_block_size}) must be a multiple of "
            f"hash_block_size ({hash_block_size})"
        )
        assert all(
            scheduler_block_size % g.block_size == 0
            for g in kv_cache_groups
            if g.prefix_cacheable
        ), "scheduler_block_size must be a multiple of each group's block_size"
        self.kv_cache_groups = kv_cache_groups
        self.mamba_group_ids = {
            group_id
            for group_id, group in enumerate(kv_cache_groups)
            if is_mamba_group(group)
        }
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self.hash_block_size = hash_block_size
        self.lcm_block_size = scheduler_block_size
        # Core's decision: whether hits land on the hash unit, below the block.
        self.enable_partial_hash_hits = enable_partial_hash_hits
        # Mirror vLLM core's KVCacheCoordinator.retention_interval.
        self.retention_interval = retention_interval
        # Roles and joint cache-hit lookups of the groups.
        self.snapshot_groups = snapshot_groups(
            kv_cache_groups,
            scheduler_block_size,
            self.hit_alignment_tokens,
            retention_interval,
            group_ids,
        )

    @classmethod
    def from_kv_cache_config(
        cls,
        kv_cache_config: KVCacheConfig,
        vllm_config: "VllmConfig",
        scheduler_block_size: int,
        hash_block_size: int,
    ) -> "MooncakeStoreCoordinator":
        """Build the coordinator the connector's scheduler and workers share.

        Block sizes are DCP-resolved, so a block spans the tokens of one block-table
        entry. Partial hits follow core's hit alignment, which checks every KV
        cache group and its manager, not only the groups the store transfers;
        unset (a config the engine core did not resolve) keeps hits on the
        block.
        """
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        alignment = kv_cache_config.cache_hit_alignment_tokens
        return cls(
            [
                replace(
                    group, block_size=resolve_dcp_kv_block_size(group, dcp_world_size)
                )
                for group in kv_cache_config.prefix_cacheable_groups
            ],
            scheduler_block_size,
            hash_block_size,
            num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
            retention_interval=kv_cache_config.prefix_cache_retention_interval,
            enable_partial_hash_hits=(
                alignment is not None and alignment < scheduler_block_size
            ),
            group_ids=kv_cache_config.prefix_cacheable_group_ids,
        )

    def snapshot_layout(
        self, layout: SnapshotLayout, node_unit: int | None = None
    ) -> SnapshotLayout:
        """`layout` with this store's groups and, for `kv_prefix`, the tokens
        between declared records (default: the first multiple of the
        granularity from 2048)."""
        granularity = layout.granularity
        if layout.resume != "kv_prefix":
            node_unit = 0
        elif node_unit is None:
            node_unit = round_up(2048, granularity)
        elif node_unit <= 0 or node_unit % granularity:
            raise ValueError(
                f"prefix_index_kv_unit_tokens={node_unit} must be a positive "
                f"multiple of the snapshot granularity {granularity}"
            )
        return replace(layout, groups=self.snapshot_groups, node_unit=node_unit)

    @property
    def hit_alignment_tokens(self) -> int:
        """The alignment of hits and of `store_mask` lengths."""
        return (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.lcm_block_size
        )

    def align_lookup_length(self, length: int) -> int:
        alignment = self.hit_alignment_tokens
        return length // alignment * alignment

    def find_longest_cache_hit(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
    ) -> tuple[tuple[list[bool], ...], int]:
        """Returns `(load_mask_per_group, hit_length)`. `mask[g][i]` is True iff
        group `g` populates physical block `i` (e.g. SWA and Mamba tail-only);
        recv-side callers skip False slots.
        """
        blocks_per_group, hit_length = snapshot_hit_blocks(
            self.snapshot_groups, block_hashes, max_length, cached_block_pool
        )
        masks = tuple(
            [blk is not cached_block_pool.null_block for blk in blocks]
            for blocks in blocks_per_group
        )
        return masks, hit_length

    def load_mask(
        self,
        block_hashes: Sequence[BlockHash],
        token_len: int,
    ) -> tuple[list[bool], ...]:
        """Per-group load masks: `mask[g][i]` is True iff group `g`'s
        spec would populate physical block `i` at length `token_len`
        (e.g. SWA / Mamba tail-only).
        """
        return resume_masks(
            self.snapshot_groups, self.hash_block_size, block_hashes, token_len
        )

    def store_mask(
        self,
        aligned_token_len: int,
        start_token: int = 0,
        num_prompt_tokens: int | None = None,
    ) -> tuple[list[bool] | None, ...]:
        """Per-group store masks for the suffix starting at `start_token`.

        `mask[g][i]` is True iff the i-th physical block of group `g` *after*
        `start_token` should be written to the store so a future cache hit
        can consume it. `None` is the all-True sentinel for the suffix.

        Reuses the engine's `SingleTypeKVCacheManager.reachable_block_mask`
        so the store retains exactly the blocks the local prefix cache would.

        Mamba groups are all-False; checkpoint block IDs arrive through
        `SchedulerOutput.kv_connector_block_state.boundary_state_offloads`.
        """
        return kept_masks(
            self.snapshot_groups,
            aligned_token_len,
            start=start_token,
            prefill_end=num_prompt_tokens,
            lookahead=self.num_hash_lookahead_tokens,
        )

    def lookup_mask(
        self,
        aligned_token_len: int,
    ) -> tuple[list[bool] | None, ...]:
        """Per-group lookup masks.

        `mask[g][i]` is True iff physical block `i` of group `g` should be
        looked up as an aligned hit boundary. `None` is the all-True
        sentinel.
        """
        return kept_masks(
            self.snapshot_groups, aligned_token_len, sparse=False, states=True
        )
