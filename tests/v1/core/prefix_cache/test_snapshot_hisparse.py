# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching with HiSparse: attention KV lives in the host pool and
is published only after its write-back, recurrent state in the GPU pool."""

import random
from collections import deque

import pytest

from tests.v1.core.prefix_cache.snapshot_cache_utils import check_cache
from tests.v1.core.test_prefix_caching import (
    HISPARSE_BLOCK_SIZE as BS,
)
from tests.v1.core.test_prefix_caching import (
    make_hisparse_kv_cache_config,
    make_request,
)
from tests.v1.core.utils import create_scheduler, new_kv_cache_group, new_mamba_layer
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorWorkerMetadata,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.snapshot_kv_cache_coordinator import SnapshotKVCacheCoordinator
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


class Engine:
    """A HiSparse scheduler whose write-backs finish `delay` steps later."""

    def __init__(self, mode: str, gpu: int, host: int, delay: int, mamba: bool = True):
        self.delay = delay
        self.writes: deque[dict[int, int]] = deque()
        template = create_scheduler(
            enable_prefix_caching=True,
            max_model_len=512,
            max_num_batched_tokens=64,
            max_num_seqs=4,
            num_blocks=gpu,
        )
        config = template.vllm_config
        config.cache_config.prefix_caching_mode = mode
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="HiSparseConnector", kv_role="kv_both"
        )
        kv_cache_config = make_hisparse_kv_cache_config(gpu, host)
        kv_cache_config.prefix_cache_retention_interval = 0
        if mamba:
            layer = new_mamba_layer(enable_prefix_caching=True, block_size=BS)
            kv_cache_config.kv_cache_groups.append(new_kv_cache_group(["m"], layer))
        self.scheduler = Scheduler(
            vllm_config=config,
            kv_cache_config=kv_cache_config,
            block_size=BS,
            hash_block_size=BS,
            collect_stats=True,
            structured_output_manager=template.structured_output_manager,
        )
        self.manager = self.scheduler.kv_cache_manager
        self.coordinator = self.manager.coordinator

    @property
    def cache(self):
        assert isinstance(self.coordinator, SnapshotKVCacheCoordinator)
        return self.coordinator.snapshot_cache

    def step(self) -> None:
        output = self.scheduler.schedule()
        command = output.kv_connector_metadata.command
        transfers = command.page_transfers if command is not None else ()
        self.writes.append({t.transfer_id: 1 for t in transfers})
        done = self.writes.popleft() if len(self.writes) > self.delay else {}
        ids = list(output.num_scheduled_tokens)
        sampled = []
        for rid in ids:
            request = self.scheduler.requests.get(rid)
            ready = request and request.num_computed_tokens >= request.num_tokens
            sampled.append([7] if ready else [])
        self.scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=ids,
                sampled_token_ids=sampled,
                kv_connector_output=KVConnectorOutput(
                    kv_connector_worker_meta=HiSparseConnectorWorkerMetadata(done, done)
                ),
            ),
        )
        if isinstance(self.coordinator, SnapshotKVCacheCoordinator):
            check_cache(self.cache)

    def run(self, *prompts: list[int], max_tokens: int = 1) -> list[Request]:
        requests = []
        for prompt in prompts:
            params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
            rid = f"r{next(_ids)}"
            requests.append(
                make_request(rid, prompt, BS, sha256, sampling_params=params)
            )
            self.scheduler.add_request(requests[-1])
        for _ in range(3000):
            if not self.scheduler.requests and not any(self.writes):
                break
            self.step()
        assert not self.scheduler.requests
        for _ in range(self.delay + 1):
            self.step()
        return requests

    def hit(self, prompt: list[int]) -> int:
        probe = make_request(f"r{next(_ids)}", prompt, BS, sha256)
        return self.manager.get_computed_blocks(probe)[1]


_ids = iter(range(1 << 30))


def _prompts(seed: int, num: int = 24) -> list[list[int]]:
    """Multi-turn conversations with forks and a shared system prompt."""
    rng = random.Random(seed)
    sessions: list[list[int]] = [list(range(40))]
    for _ in range(num):
        base = rng.choice(sessions)
        if rng.random() < 0.3:
            base = base[: rng.randrange(len(base) + 1)]
        tail = [rng.randrange(1000, 2000) for _ in range(rng.randrange(1, 40))]
        sessions.append((base + tail)[:240])
    return sessions


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_state_waits_for_its_attention_kv(delay: int):
    """The state is ready first. Its snapshot appears once the KV is written,
    also when the request has finished by then."""
    engine = Engine("snapshot", gpu=128, host=64, delay=delay)
    prompt = list(range(4 * BS + 1))
    engine.run(prompt)
    assert engine.hit(prompt) == 4 * BS
    check_cache(engine.cache, quiescent=True)
    assert not engine.coordinator._late_checkpoints
    assert not engine.coordinator._late_finishes


@pytest.mark.parametrize("delay", [0, 2])
@pytest.mark.parametrize("seed", range(3))
def test_hits_equal_block_mode_without_pressure(seed: int, delay: int):
    snapshot = Engine("snapshot", gpu=2000, host=2000, delay=delay)
    block = Engine("block", gpu=2000, host=2000, delay=delay)
    assert not isinstance(block.coordinator, SnapshotKVCacheCoordinator)
    for prompt in _prompts(seed):
        assert snapshot.hit(prompt) == block.hit(prompt)
        for engine in (snapshot, block):
            engine.run(prompt, max_tokens=20)
    check_cache(snapshot.cache, quiescent=True)


@pytest.mark.parametrize(("gpu", "host"), [(60, 400), (400, 24), (60, 24)])
@pytest.mark.parametrize("seed", range(3))
def test_pressure_leaks_nothing(seed: int, gpu: int, host: int):
    """Short pools force evictions and preemptions while writes are in flight."""
    engine = Engine("snapshot", gpu=gpu, host=host, delay=2)
    prompts = _prompts(seed)
    for i in range(0, len(prompts), 3):
        engine.run(*prompts[i : i + 3], max_tokens=20)
    check_cache(engine.cache, quiescent=True)
    assert not engine.coordinator._late_checkpoints
    assert not engine.coordinator._late_finishes
    for pool in set(engine.cache.pools):
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1
    assert engine.manager.reset_prefix_cache()


@pytest.mark.parametrize("mamba", [True, False])
def test_auto_uses_snapshots_only_with_recurrent_layers(mamba: bool):
    engine = Engine("auto", gpu=128, host=64, delay=0, mamba=mamba)
    assert isinstance(engine.coordinator, SnapshotKVCacheCoordinator) == mamba
