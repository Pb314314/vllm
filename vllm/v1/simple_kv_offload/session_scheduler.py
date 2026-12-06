# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of `SimpleCPUOffloadConnector` under `--session-cache`.

The session KV cache keeps idle states in host memory itself
(`SessionHostTier`); the connector only carries its copies to the workers.
Requests never load external tokens: a state copied back is resumed like any
other.
"""

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.core.session_host_tier import SessionHostTier
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)

if TYPE_CHECKING:
    from vllm.distributed.kv_events import KVCacheEvent
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)


class SessionOffloadScheduler:
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: "KVCacheConfig",
        cpu_capacity_bytes: int,
        num_cpu_blocks: int | None,
        snapshot_capacity_bytes: int | None = None,
    ) -> None:
        # The workers size their host pools the same way.
        num_blocks = SimpleCPUOffloadScheduler._derive_cpu_config(
            kv_cache_config, cpu_capacity_bytes, num_cpu_blocks
        ).num_blocks
        capacity_blocks = None
        if snapshot_capacity_bytes is not None:
            # Host blocks stage the copies to an external snapshot store.
            capacity_blocks = SimpleCPUOffloadScheduler._derive_cpu_config(
                kv_cache_config, snapshot_capacity_bytes, None
            ).num_blocks
        self.tier = SessionHostTier(num_blocks, capacity_blocks)
        self._world_size = vllm_config.parallel_config.world_size
        logger.info(
            "Session KV cache: %d host blocks (%.2f GB per rank) as a second tier%s",
            num_blocks,
            cpu_capacity_bytes / (1 << 30),
            ""
            if capacity_blocks is None
            else f", staging copies to a snapshot store of {capacity_blocks} "
            f"blocks ({snapshot_capacity_bytes / (1 << 30):.2f} GB per rank)",
        )

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        attach = getattr(kv_cache_manager, "attach_host_tier", None)
        if attach is None:
            raise ValueError("SessionOffloadScheduler needs the session KV cache")
        attach(self.tier)

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        pass

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        return 0, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        pass

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> SimpleCPUOffloadMetadata:
        store_event, store_gpu, store_cpu, load_event, load_cpu, load_gpu = (
            self.tier.build_transfers()
        )
        stores, loads, removes = self.tier.take_snapshot_ops()
        return SimpleCPUOffloadMetadata(
            snapshot_stores=stores,
            snapshot_loads=loads,
            snapshot_removes=removes,
            load_event=load_event,
            load_gpu_blocks=load_gpu,
            load_cpu_blocks=load_cpu,
            load_event_to_reqs=self.tier.load_event_to_ids(),
            store_event=store_event,
            store_gpu_blocks=store_gpu,
            store_cpu_blocks=store_cpu,
            need_flush=bool(scheduler_output.preempted_req_ids),
        )

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        meta = connector_output.kv_connector_worker_meta
        if isinstance(meta, SimpleCPUOffloadWorkerMetadata):
            # Failures first: they arrive no later than their completions.
            self.tier.on_failed(meta.failed_snapshots)
        self.tier.take_finished_loads(connector_output.finished_recving)
        if isinstance(meta, SimpleCPUOffloadWorkerMetadata):
            self.tier.on_store_reports(meta.completed_store_events, self._world_size)

    def request_finished(
        self, request: "Request", block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        return False, None

    def request_finished_all_groups(
        self, request: "Request", block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        return False, None

    def has_pending_stores(self) -> bool:
        return self.tier.has_pending()

    def get_boundary_store_stats(self) -> None:
        return None

    def get_stats(self) -> None:
        return None

    def take_events(self) -> Iterable["KVCacheEvent"]:
        return []

    def reset(self) -> bool:
        return True
