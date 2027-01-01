# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix snapshots of MooncakeStoreConnector: core's scheduler, the connector
and its workers on CPU blocks, over a store in this process."""

import asyncio
import copy
import gc
import tempfile
import threading
from collections.abc import Callable, Iterator
from itertools import count
from unittest.mock import MagicMock

import pytest
import torch
import zmq
import zmq.asyncio

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (
    LEASE_MODE,
    LOOKUP_MODE,
    PROBE_MODE,
    RESP_ERR,
    encode_stored_prefix,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.stored_prefix import (
    StoredPrefixClient,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.request import Request

from .offloading_connector.utils import mamba_layer, sliding_window_layer
from .test_mooncake_store_worker import (
    _install_fake_mooncake,
    _patch_worker_runtime,
    _write_mooncake_config,
)
from .utils import (
    as_single_stage,
    create_model_runner_output,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_group,
)

pytestmark = pytest.mark.cpu_test

NUM_BLOCKS = 64
BLOCK_SIZE = 16
HASH_BLOCK_SIZE = 4
_request_ids = count()


class PerKeyStore:
    """A Mooncake store whose client predates snapshots."""

    def __init__(self) -> None:
        self.objects: set[str] = set()
        self.loaded: set[str] = set()

    def setup(self, *args, **kwargs) -> int:
        return 0

    def register_buffer(self, addr, length) -> int:
        return 0

    def close(self) -> None:
        pass

    def batch_is_exist(self, keys):
        return [int(key in self.objects) for key in keys]

    batch_probe_key = batch_is_exist

    def batch_put_from_multi_buffers(self, keys, *args):
        self.objects.update(keys)
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, addrs, sizes, *args):
        self.loaded.update(keys)
        return [
            sum(key_sizes) if key in self.objects else -704
            for key, key_sizes in zip(keys, sizes, strict=True)
        ]


class SnapshotStore(PerKeyStore):
    """A store with Mooncake's snapshot calls."""

    def __init__(self) -> None:
        super().__init__()
        self.snapshots: dict[str, tuple[str, list[str], list[str], bool]] = {}
        self.commit_codes: list[int] = []
        self.match_leases: list[bool] = []
        self.looked_up: set[str] = set()

    def _readable(self, snapshot_id: str) -> bool:
        """Whether the KV of the snapshot's chain is here."""
        while snapshot_id:
            if snapshot_id not in self.snapshots:
                return False
            parent, keys, _, _ = self.snapshots[snapshot_id]
            if not self.objects >= set(keys):
                return False
            snapshot_id = parent
        return True

    def commit_prefix_snapshot(self, snapshot_id, parent, keys, state_keys, tip):
        code = -704
        stored = self.objects >= {*keys, *state_keys}
        if stored and self._readable(parent):
            # A known id keeps its place in the tree.
            place = self.snapshots.get(snapshot_id, (parent, keys))[:2]
            self.snapshots[snapshot_id] = (*place, state_keys, tip)
            code = 0
        self.commit_codes.append(code)
        return code

    def match_prefix_snapshot(self, ids, id_size, lease=True):
        self.match_leases.append(lease)
        candidates = [ids[i : i + id_size] for i in range(0, len(ids), id_size)]
        if lease:
            self.looked_up.update(candidates)
        for i in range(len(candidates) - 1, -1, -1):
            if (
                (snapshot := self.snapshots.get(candidates[i])) is not None
                and self.objects >= set(snapshot[2])
                and self._readable(candidates[i])
            ):
                return i + 1
        return 0


class OldMasterStore(SnapshotStore):
    """A client with the snapshot calls, on a master without them."""

    def match_prefix_snapshot(self, ids, id_size, lease=True):
        return -902  # RPC_NOT_SUPPORTED


def _kv_cache_config(window: bool, partial_hits: bool) -> KVCacheConfig:
    attention = dict(num_kv_heads=2, head_size=4, dtype=torch.float16)
    layers = {
        "full": AttentionSpec(block_size=BLOCK_SIZE, **attention),
        "mamba": mamba_layer(
            block_size=BLOCK_SIZE,
            shapes=((4, 4),),
            dtypes=(torch.float32,),
            enable_prefix_caching=True,
        ),
    }
    if window:
        layers["window"] = sliding_window_layer(
            # Core allows sub-block hits only if windows end on the hash unit.
            block_size=HASH_BLOCK_SIZE if partial_hits else BLOCK_SIZE,
            sliding_window=20,
            **attention,
        )
    groups = [make_kv_cache_group([name], layer) for name, layer in layers.items()]
    return as_single_stage(
        KVCacheConfig(
            num_blocks=NUM_BLOCKS,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=NUM_BLOCKS * group.page_size_bytes,
                    layers=group.layer_names,
                    layer_stride=NUM_BLOCKS * group.page_size_bytes,
                    block_stride=group.page_size_bytes,
                )
                for group in groups
            ],
            kv_cache_groups=groups,
            cache_hit_alignment_tokens=(
                HASH_BLOCK_SIZE if partial_hits else BLOCK_SIZE
            ),
        )
    )


class Instance:
    """An engine on the installed Mooncake store: core's scheduler with the
    connector, and one connector worker per TP rank with its transfer threads."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        rpc_dir: str,
        *,
        tp_size: int = 1,
        window: bool = False,
        partial_hits: bool = True,
        prefix_snapshots: bool = True,
        store_chunk_size: int | None = None,
        kv_role: str = "kv_both",
        save_decode_cache: bool = False,
    ):
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", rpc_dir)
        kv_cache_config = _kv_cache_config(window, partial_hits)
        vllm_config = create_vllm_config(
            kv_connector="MooncakeStoreConnector",
            kv_role=kv_role,
            max_num_batched_tokens=256,
            kv_connector_extra_config={
                "prefix_snapshots": prefix_snapshots,
                "save_decode_cache": save_decode_cache,
                "lookup_timeout_s": 10.0,
            },
        )
        vllm_config.scheduler_config.async_scheduling = False
        self.hash_block_size = HASH_BLOCK_SIZE if partial_hits else BLOCK_SIZE
        if partial_hits:
            vllm_config.cache_config.prefix_match_unit = HASH_BLOCK_SIZE
        vllm_config.parallel_config.tensor_parallel_size = tp_size
        vllm_config.parallel_config.world_size = tp_size
        self.vllm_config = vllm_config
        self.workers = []
        self._kv_caches = []
        for rank in range(tp_size):
            config = copy.deepcopy(vllm_config)
            config.parallel_config.rank = rank
            with monkeypatch.context() as patch:
                _patch_worker_runtime(
                    patch, tp_rank=rank, tp_size=tp_size, local_ip="127.0.0.1"
                )
                rank_worker = worker.MooncakeStoreWorker(config, kv_cache_config)
            if store_chunk_size is not None:
                # What Store TP sharding does to attention blocks.
                rank_worker.token_dbs[0].chunk_size = store_chunk_size
            kv_caches = {
                name: torch.zeros(NUM_BLOCKS, group.page_size_bytes, dtype=torch.int8)
                for group in kv_cache_config.kv_cache_groups
                for name in group.layer_names
            }
            rank_worker.register_kv_caches(kv_caches)
            self.workers.append(rank_worker)
            # A store may use the buffers registered with it until it closes.
            self._kv_caches.append(kv_caches)
        self._server = worker.LookupKeyServer(self.workers[0], vllm_config)
        self.scheduler = create_scheduler(
            vllm_config,
            num_blocks=NUM_BLOCKS,
            kv_cache_config=kv_cache_config,
            hash_block_size=self.hash_block_size,
        )
        self.commits_sent = 0

    def step(self, ranks_saving: int | None = None) -> None:
        """One engine step. Only the first `ranks_saving` ranks report the saves
        they finished, by default all."""
        output = self.scheduler.schedule()
        meta = output.kv_connector_metadata
        assert isinstance(meta, MooncakeStoreConnectorMetadata)
        self.commits_sent += len(meta.snapshot_commits)
        saved: MooncakeStoreWorkerMetadata | None = None
        received: set[str] = set()
        for rank_worker in self.workers:
            rank_worker.start_load_kv(meta)
            rank_worker.wait_for_save(meta)
            rank_worker.store_service.load_queue.join()
            rank_worker.store_service.save_queue.join()
            if rank_worker.snapshots is not None:
                rank_worker.snapshots._committer.submit(int).result()
            received |= rank_worker.get_finished(set(), meta)[1]
        for rank_worker in self.workers[:ranks_saving]:
            rank_saved = rank_worker.build_connector_worker_meta()
            if rank_saved is not None:
                saved = rank_saved if saved is None else saved.aggregate(rank_saved)
        requests = [self.scheduler.requests[r] for r in output.num_scheduled_tokens]
        model_output = create_model_runner_output(
            requests, finished_recving=received, kv_connector_worker_meta=saved
        )
        model_output.sampled_token_ids = [
            [7] if request.num_computed_tokens >= request.num_tokens else []
            for request in requests
        ]
        self.scheduler.update_from_output(output, model_output)

    def run(
        self, prompt: list[int], *, reset: bool = True, max_tokens: int = 2
    ) -> tuple[int, int]:
        """Run a request until its saves are done, by default from an empty GPU
        prefix cache. Returns its tokens hit there and in the store."""
        if reset:
            assert self.scheduler.reset_prefix_cache()
        request = self.add(prompt, max_tokens)
        # The request drops its reference once it reports them.
        stats = request.prefill_stats
        assert stats is not None
        while not request.is_finished():
            self.step()
        self.settle()
        return stats.num_local_cached_tokens, stats.num_external_cached_tokens

    def add(self, prompt: list[int], max_tokens: int = 2) -> Request:
        request = Request(
            f"r{next(_request_ids)}",
            prompt,
            SamplingParams(max_tokens=max_tokens, ignore_eos=True),
            None,
            block_hasher=get_request_block_hasher(self.hash_block_size, sha256),
        )
        self.scheduler.add_request(request)
        return request

    def ask(self, prompt: list[int], unit: int) -> tuple[int, int] | None:
        """What a router that hashes `unit` tokens at a time is told: how many
        blocks of `prompt` are stored, and the engine's hash block size."""
        client = StoredPrefixClient.from_config(self.vllm_config)
        assert client is not None
        hasher = get_request_block_hasher(unit, sha256)
        request = Request("q", prompt[:-1], SamplingParams(), None, block_hasher=hasher)
        return asyncio.run(client.ask(request.block_hashes))

    def stored_blocks(self, prompt: list[int]) -> int | None:
        answer = self.ask(prompt, self.hash_block_size)
        return answer and answer[0]

    def settle(self) -> None:
        while self.scheduler.connector.has_pending_push_work():
            self.step()
        assert not self.scheduler.connector.connector_scheduler._saving_snapshots

    def close(self) -> None:
        self.scheduler.connector.connector_scheduler.client.close()
        self._server.running = False
        for rank_worker in self.workers:
            rank_worker.close()


@pytest.fixture
def start(monkeypatch, tmp_path) -> Iterator[Callable[..., Instance]]:
    """Starts instances on a store of this process."""
    init_none_hash(sha256)
    # Saves fence on a device event; the blocks here are CPU memory.
    monkeypatch.setattr(torch, "Event", MagicMock)
    monkeypatch.setenv(
        "MOONCAKE_CONFIG_PATH",
        _write_mooncake_config(
            tmp_path,
            {
                "metadata_server": "",
                "master_server_address": "",
                "global_segment_size": 1 << 20,
                "local_buffer_size": 1 << 20,
                "protocol": "tcp",
                "device_name": "",
            },
        ),
    )
    instances = []
    with tempfile.TemporaryDirectory(prefix="mc-", dir="/tmp") as rpc_dir:

        def _start(store: PerKeyStore, **kwargs) -> Instance:
            _install_fake_mooncake(monkeypatch, store)
            instances.append(Instance(monkeypatch, rpc_dir, **kwargs))
            return instances[-1]

        yield _start
        for instance in instances:
            instance.close()


def _tokens(length: int, seed: int = 0) -> list[int]:
    return [seed * 1000 + i for i in range(length)]


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("partial_hits", [False, True])
def test_snapshot_hits_equal_per_key_hits(start, tp_size, window, partial_hits):
    """One match finds the hits the per-key lookup finds, and what it loads is
    what the matched snapshots name."""
    turns = [_tokens(n) for n in (45, 90, 90, 150)] + [_tokens(20) + _tokens(60, 1)]

    def run(store: PerKeyStore) -> list[tuple[int, int]]:
        instance = start(
            store, tp_size=tp_size, window=window, partial_hits=partial_hits
        )
        return [instance.run(turn) for turn in turns]

    store = SnapshotStore()
    hits = run(store)
    assert hits == run(PerKeyStore())
    assert [external > 0 for _, external in hits] == [
        False,
        True,
        True,
        True,
        False,
    ]
    assert store.commit_codes and not any(store.commit_codes)
    named = {k for _, kv, own, _ in store.snapshots.values() for k in (*kv, *own)}
    assert store.loaded and store.loaded <= named


@pytest.mark.parametrize("save_decode_cache", [False, True])
def test_prefiller_and_decoder_share_snapshots(start, save_decode_cache):
    """The prefiller commits the prompt. The decoder commits the answer if it
    saves it, and the prefiller's next turn resumes there, else at the end of
    the prompt."""
    prompt = _tokens(45)

    def run(store: PerKeyStore) -> tuple[int, int]:
        prefiller = start(store, kv_role="kv_producer")
        prefiller.run(prompt)
        decoder = start(
            store, kv_role="kv_consumer", save_decode_cache=save_decode_cache
        )
        decoder.run(prompt, max_tokens=60)
        assert bool(decoder.commits_sent) == (
            save_decode_cache and isinstance(store, SnapshotStore)
        )
        # The model of these tests always answers 7.
        return prefiller.run(prompt + [7] * 60 + _tokens(20, seed=1))

    store = SnapshotStore()
    hit = run(store)
    assert hit == run(PerKeyStore())
    assert (hit[1] > len(prompt)) == save_decode_cache
    assert not any(store.commit_codes)


def test_commit_waits_for_every_rank(start):
    store = SnapshotStore()
    instance = start(store, tp_size=2)
    request = instance.add(_tokens(45))
    while not request.is_finished():
        instance.step(ranks_saving=1)
    for _ in range(3):
        instance.step(ranks_saving=1)
    assert not store.commit_codes

    instance.settle()
    # Prefill stops at the last block boundary, 32, and the last hash unit, 44.
    assert store.commit_codes == [0, 0]


def test_a_gap_the_gpu_covers_costs_one_hit(start):
    """The Store lost blocks that the GPU still has, so nothing past them is
    found. The save of that request stores them again. The lookup leaves out
    what the GPU has, or the master would lease it for nothing."""
    store = SnapshotStore()
    instance = start(store)
    instance.run(_tokens(45))
    instance.run(_tokens(90))
    # The GPU cache holds only the start of the prefix.
    instance.run(_tokens(45))
    (root,) = (i for i, s in store.snapshots.items() if not s[0])
    gap = store.snapshots[root][1][0]
    store.objects.remove(gap)
    assert root in store.looked_up
    store.looked_up.clear()

    assert instance.run(_tokens(150), reset=False) == (44, 0)
    assert store.looked_up and root not in store.looked_up
    assert gap in store.objects
    assert not any(store.commit_codes)
    assert instance.run(_tokens(200)) == (0, 148)


def test_lost_object_shortens_the_hit(start):
    store = SnapshotStore()
    instance = start(store)
    instance.run(_tokens(45))
    instance.run(_tokens(90))
    _, _, states, _ = list(store.snapshots.values())[-1]
    store.objects.remove(states[0])

    # From 88 tokens to the snapshot before it.
    assert instance.run(_tokens(100)) == (0, 80)


def test_failed_commits_are_counted(start, monkeypatch):
    """Without its snapshot a stored prefix cannot be found, so a commit the
    master rejects must show up in the metrics."""
    store = SnapshotStore()
    instance = start(store)
    monkeypatch.setattr(store, "commit_prefix_snapshot", lambda *_: -704)
    instance.run(_tokens(45))
    stats = instance.workers[0].get_kv_connector_stats()
    assert stats is not None
    reduced = stats.reduce()
    assert reduced["snapshot_commit_count"] > 0
    assert reduced["snapshot_commit_error_count"] == reduced["snapshot_commit_count"]


@pytest.mark.parametrize("window", [False, True])
def test_chain_outlives_the_states_of_replaced_snapshots(start, window):
    """The master evicts the states of a snapshot first once a longer one
    replaces it. With Store chunks smaller than a block, the chunks of its
    partial block are KV of the longer one and must survive that."""
    store = SnapshotStore()
    instance = start(store, window=window, store_chunk_size=2 * HASH_BLOCK_SIZE)
    instance.run(_tokens(45))
    instance.run(_tokens(90))
    *replaced, last = store.snapshots.values()
    for _, _, states, _ in replaced:
        store.objects -= set(states) - set(last[2])
    assert instance.run(_tokens(150)) == (0, 88)


def test_junction_is_not_a_tip(start):
    """A state other requests branch from must not be evicted once one
    conversation moves on from it."""
    store = SnapshotStore()
    instance = start(store, partial_hits=False)
    instance.run(_tokens(64) + _tokens(40, seed=1))
    assert [tip for *_, tip in store.snapshots.values()] == [True]

    instance.run(_tokens(64) + _tokens(40, seed=2), reset=False)
    parents = {parent for parent, *_ in store.snapshots.values()} - {""}
    (junction,) = parents
    assert store.snapshots[junction][3] is False
    assert instance.run(_tokens(64) + _tokens(40, seed=3)) == (0, 64)


@pytest.mark.parametrize("store_cls", [PerKeyStore, OldMasterStore, SnapshotStore])
def test_falls_back_to_per_key_lookup(start, store_cls):
    """Without the calls in the client or the master, or with the option off,
    lookups ask per key and nothing is committed."""
    store = store_cls()
    instance = start(store, prefix_snapshots=store_cls is not SnapshotStore)
    assert instance.workers[0].snapshots is None
    instance.run(_tokens(45))
    assert instance.run(_tokens(90)) == (0, 44)
    assert not instance.commits_sent


@pytest.mark.parametrize(
    "answer", [{"return_value": -902}, {"side_effect": RuntimeError("broken")}]
)
def test_failed_match_asks_per_key(start, monkeypatch, answer):
    store = SnapshotStore()
    instance = start(store)
    instance.run(_tokens(45))
    monkeypatch.setattr(store, "match_prefix_snapshot", MagicMock(**answer))
    assert instance.run(_tokens(90)) == (0, 44)
    stats = instance.workers[0].get_kv_connector_stats()
    assert stats is not None and stats.reduce()["lookup_match_error_count"] > 0


@pytest.mark.parametrize("code", [-900, -901])
def test_unreachable_master_is_asked_once(start, monkeypatch, code):
    """Asking again per key would only wait for a second timeout."""
    store = SnapshotStore()
    instance = start(store)
    instance.run(_tokens(45))
    monkeypatch.setattr(store, "match_prefix_snapshot", lambda *_, **__: code)
    instance.workers[0].get_kv_connector_stats()
    assert instance.run(_tokens(90)) == (0, 0)
    stats = instance.workers[0].get_kv_connector_stats()
    assert stats is not None
    reduced = stats.reduce()
    assert reduced["lookup_match_error_count"] > 0
    assert not [name for name in reduced if name.startswith("lookup_exists")]


def test_master_that_refuses_at_start_is_used_later(start):
    """A master that took over from another refuses snapshots until one starts
    empty. An instance started meanwhile must not stay without them."""
    store = SnapshotStore()
    with pytest.MonkeyPatch.context() as takeover:
        refuse = MagicMock(return_value=-1010)
        takeover.setattr(store, "match_prefix_snapshot", refuse)
        instance = start(store)
    instance.run(_tokens(45))
    assert store.snapshots
    assert instance.run(_tokens(90)) == (0, 44)


@pytest.mark.parametrize(
    "store_cls, prefix_snapshots, modes",
    [
        (SnapshotStore, True, [LOOKUP_MODE]),
        (OldMasterStore, True, [PROBE_MODE, LEASE_MODE]),
        (SnapshotStore, False, [PROBE_MODE, LEASE_MODE]),
    ],
)
def test_selective_lease(start, monkeypatch, store_cls, prefix_snapshots, modes):
    """A match leases what the hit loads, so no lease call follows it. Where
    snapshots turned themselves off, lookups act as without the option."""
    monkeypatch.setenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "1")
    store = store_cls()
    instance = start(store, prefix_snapshots=prefix_snapshots)
    instance.run(_tokens(45))
    store.match_leases.clear()
    key_presence = MagicMock(wraps=instance.workers[0].key_presence)
    monkeypatch.setattr(instance.workers[0], "key_presence", key_presence)
    assert instance.scheduler.reset_prefix_cache()
    instance.add(_tokens(90))
    instance.step()
    assert [call.args[1] for call in key_presence.call_args_list] == modes
    assert store.match_leases == ([True] if modes == [LOOKUP_MODE] else [])
    assert store.loaded


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("window,partial_hits", [(False, True), (True, False)])
def test_router_is_told_the_hit(start, tp_size, window, partial_hits):
    """The answer is the hit the engine then finds, and asking leases nothing."""
    store = SnapshotStore()
    instance = start(store, tp_size=tp_size, window=window, partial_hits=partial_hits)
    prompts = [_tokens(n) for n in (45, 90, 90, 150)] + [_tokens(60, seed=1)]
    for prompt in prompts:
        store.match_leases.clear()
        told = instance.stored_blocks(prompt)
        assert not any(store.match_leases)
        assert told is not None
        assert instance.run(prompt) == (0, told * instance.hash_block_size)
    assert instance.stored_blocks(prompts[-2]) > 0
    assert instance.stored_blocks([1, 2]) == 0


@pytest.mark.parametrize("code", [-900, -902, -1010])
def test_router_is_not_told_zero_on_failure(start, monkeypatch, code):
    store = SnapshotStore()
    instance = start(store)
    instance.run(_tokens(45))
    monkeypatch.setattr(store, "match_prefix_snapshot", lambda *_, **__: code)
    assert instance.stored_blocks(_tokens(90)) is None


@pytest.mark.parametrize("partial_hits", [False, True])
def test_router_learns_the_hash_block_size(start, partial_hits):
    """Hashes of another block size match nothing, so the answer names the
    engine's: a router can tell that from a prompt that is not stored."""
    instance = start(SnapshotStore(), partial_hits=partial_hits)
    prompt = _tokens(90)
    instance.run(prompt)
    unit = instance.hash_block_size
    num_blocks, told = instance.ask(prompt, unit)
    assert num_blocks > 0 and told == unit
    assert instance.ask(prompt, unit // 2) == (0, unit)
    assert instance.ask([1], unit) == (0, unit)  # no hash at all


def test_router_is_not_told_zero_without_snapshots(start):
    instance = start(OldMasterStore())
    instance.run(_tokens(45))
    assert instance.stored_blocks(_tokens(90)) is None


@pytest.fixture
def router_clients(monkeypatch) -> Iterator[list[StoredPrefixClient]]:
    store_config = {
        "kv_connector": "MooncakeStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "prefix_snapshots": True,
            "lookup_timeout_s": 0.1,
            "lookup_rpc_port": 7,
        },
    }
    vllm_config = create_vllm_config(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"connectors": [store_config]},
    )
    with tempfile.TemporaryDirectory(prefix="mc-", dir="/tmp") as rpc_dir:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", rpc_dir)
        clients = [StoredPrefixClient.from_config(vllm_config) for _ in range(8)]
        assert None not in clients
        yield clients


def _endpoint(client: StoredPrefixClient) -> str:
    return client._socket.getsockopt_string(zmq.LAST_ENDPOINT)


@pytest.mark.parametrize("reply", [None, RESP_ERR])
def test_router_queries_do_not_pile_up(router_clients, reply):
    """While rank 0 is silent or the store fails, few queries reach rank 0: the
    engine's own lookups wait behind them."""
    client = router_clients[0]
    received = []

    async def ask() -> list[tuple[int, int] | None]:
        rank0 = zmq.asyncio.Context.instance().socket(zmq.ROUTER)
        rank0.bind(_endpoint(client))

        async def answer() -> None:
            while True:
                peer, request_id, *frames = await rank0.recv_multipart()
                received.append(frames)
                if reply is not None:
                    await rank0.send_multipart([peer, request_id, b"", reply])

        server = asyncio.create_task(answer())
        answers = []
        for _ in range(5):
            answers += await asyncio.gather(*(client.ask([b"h"]) for _ in "ab"))
        server.cancel()
        rank0.close(linger=0)
        return answers

    assert asyncio.run(ask()) == [None] * 10
    assert len(received) == worker.LOOKUP_BREAKER_FAILURE_THRESHOLD


def test_busy_router_client_keeps_asking(router_clients):
    """Queries that expire behind others do not count against rank 0."""
    client = router_clients[0]
    client._timeout_s = 0.3

    async def ask() -> list[tuple[int, int] | None]:
        rank0 = zmq.asyncio.Context.instance().socket(zmq.REP)
        rank0.bind(_endpoint(client))

        async def answer_slowly() -> None:
            while True:
                await rank0.recv_multipart()
                await asyncio.sleep(0.15)
                await rank0.send(encode_stored_prefix(1, 16))

        server = asyncio.create_task(answer_slowly())
        queries = []
        for _ in range(12):
            queries.append(asyncio.create_task(client.ask([b"h"])))
            await asyncio.sleep(0.08)
        answers = await asyncio.gather(*queries)
        answers.append(await client.ask([b"h"]))
        server.cancel()
        rank0.close(linger=0)
        return answers

    *burst, last = asyncio.run(ask())
    assert None in burst
    assert last == (1, 16)


def test_late_reply_is_not_the_answer_to_the_next_query(router_clients):
    client = router_clients[0]
    client._timeout_s = 0.3

    async def ask() -> list[tuple[int, int] | None]:
        rank0 = zmq.asyncio.Context.instance().socket(zmq.REP)
        rank0.bind(_endpoint(client))

        async def answer() -> None:
            for delay in (0, 0.4, 0):
                *_, hashes = await rank0.recv_multipart()
                await asyncio.sleep(delay)
                await rank0.send(encode_stored_prefix(len(hashes), 16))

        server = asyncio.create_task(answer())
        answers = [await client.ask([b"h"] * n) for n in (1, 2, 3)]
        await server
        rank0.close(linger=0)
        return answers

    assert asyncio.run(ask()) == [(1, 16), None, (3, 16)]


def test_collecting_a_client_does_not_hang(router_clients):
    """The server's app, a reference cycle, is collected at shutdown."""
    cycle = [router_clients.pop()]
    cycle.append(cycle)
    del cycle
    collector = threading.Thread(target=gc.collect, daemon=True)
    collector.start()
    collector.join(timeout=10)
    assert not collector.is_alive()


def test_router_queries_do_not_starve_the_engine(router_clients):
    """With several busy API servers, a lookup of the engine waits behind about
    one query of each."""
    served = 0

    async def ask() -> list[int]:
        rank0 = zmq.asyncio.Context.instance().socket(zmq.REP)
        rank0.bind(_endpoint(router_clients[0]))
        engine = zmq.asyncio.Context.instance().socket(zmq.REQ)
        engine.connect(_endpoint(router_clients[0]))

        async def answer() -> None:
            nonlocal served
            while True:
                await rank0.recv_multipart()
                await asyncio.sleep(0.001)
                await rank0.send(encode_stored_prefix(1, 16))
                served += 1

        async def query(client: StoredPrefixClient) -> None:
            while True:
                await client.ask([b"h"])

        tasks = [asyncio.create_task(answer())]
        tasks += [asyncio.create_task(query(client)) for client in router_clients]
        ahead = []
        for _ in range(20):
            await asyncio.sleep(0.01)
            before = served
            await engine.send(b"lookup")
            await asyncio.wait_for(engine.recv(), timeout=5)
            ahead.append(served - before)
        for task in tasks:
            task.cancel()
        rank0.close(linger=0)
        engine.close(linger=0)
        return ahead

    assert max(asyncio.run(ask())) <= 3 * len(router_clients)
