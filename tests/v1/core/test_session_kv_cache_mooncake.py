# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Session snapshots in a Mooncake store, through the real scheduler, KV
manager and snapshot maintainer, with the KV content checked on every read.

The simulated GPU blocks are encoded into a CPU tensor that the real
`MooncakeSnapshotBackend` copies through Mooncake. A copy that cannot be read
back whole (store down, a block lost, a CRC or layout mismatch, a load past
its deadline) must drop its node and let the request recompute: never wrong
KV, never a hang.

Tests marked `real` start a local Mooncake master and a store service
process; the others use an in-process fake with the same calls.
"""

import contextlib
import ctypes
import json
import os
import pickle
import random
import select
import socket
import subprocess
import sys
import threading
import time

import pytest
import torch

from vllm.v1.core.session_kv_cache_manager import SessionKVCacheManager
from vllm.v1.request import RequestStatus
from vllm.v1.session.tokens import pack_tokens
from vllm.v1.simple_kv_offload.mooncake_backend import (
    MooncakeSnapshotBackend,
    block_key,
    manifest_key,
)

from .test_session_kv_cache import Harness, check_invariants, history

pytestmark = pytest.mark.cpu_test

BPB = 2048  # bytes per simulated block: an encoded (slots, state)
FP = {"model": "test", "kv_dtype": "auto", "block_sizes": [16]}


class FakeMooncake:
    """Mooncake's put/get calls on a dict: write-once keys, b"" or a negative
    code for what it does not hold, and switches to fail or to hang reads."""

    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}
        self.down = False
        self.hang = threading.Event()
        self.hanging = False
        self.evict_prob = 0.0
        self.rng = random.Random(0)

    def _wait(self) -> None:
        if self.hanging:
            self.hang.wait()

    def register_buffer(self, ptr, size):
        return 0

    def _evict(self) -> None:
        if self.data and self.rng.random() < self.evict_prob:
            del self.data[self.rng.choice(list(self.data))]

    def batch_put_from(self, keys, ptrs, sizes):
        if self.down:
            return [-800] * len(keys)
        for k, p, n in zip(keys, ptrs, sizes):
            self.data.setdefault(k, ctypes.string_at(p, n))
            self._evict()
        return [0] * len(keys)

    def put(self, key, value):
        if self.down:
            return -800
        self.data.setdefault(key, bytes(value))
        return 0

    def get(self, key):
        self._wait()
        return b"" if self.down else self.data.get(key, b"")

    def is_exist(self, key):
        return int(not self.down and key in self.data)

    def batch_is_exist(self, keys):
        return [self.is_exist(k) for k in keys]

    def batch_get_into(self, keys, ptrs, sizes):
        self._wait()
        out = []
        for k, p, n in zip(keys, ptrs, sizes):
            v = None if self.down else self.data.get(k)
            if v is None:
                out.append(-704)
            elif len(v) > n:
                out.append(-600)
            else:
                ctypes.memmove(p, v, len(v))
                out.append(len(v))
        return out

    def remove(self, key, force=False):
        self.data.pop(key, None)
        return 0

    def batch_remove(self, keys, force=False):
        return [self.remove(k) for k in keys]


def _encode(slots: dict, state) -> bytes:
    raw = pickle.dumps((slots, state))
    assert len(raw) + 4 <= 2048
    return len(raw).to_bytes(4, "little") + raw


def _decode(row: torch.Tensor):
    raw = row.numpy().tobytes()
    n = int.from_bytes(raw[:4], "little")
    return pickle.loads(raw[4 : 4 + n]) if n else ({}, None)


class SnapshotHarness(Harness):
    """The session store with its copies in Mooncake: block content travels
    as bytes through the real backend."""

    def __init__(self, store, num_blocks: int, host_blocks: int,
                 snapshot_blocks: int, fingerprint=FP, load_timeout_s=30.0,
                 bpb: int = BPB, **kwargs):
        super().__init__(num_blocks=num_blocks, host_blocks=host_blocks,
                         snapshot_blocks=snapshot_blocks, **kwargs)
        n = len(self.store.block_pool.blocks)
        self.bpb = bpb
        self.region = torch.zeros((n, bpb), dtype=torch.int8)
        self.backend = MooncakeSnapshotBackend(
            store,
            {"kv": self.region},
            torch.zeros((host_blocks, bpb), dtype=torch.int8),
            torch.zeros((2, bpb), dtype=torch.int8),
            f"t{os.getpid()}-{id(self) & 0xFFFFFF:x}/0.0",
            fingerprint,
            verify=True,
            load_timeout_s=load_timeout_s,
            stats_interval_s=0,
        )
        self._loads = None
        self.failed: list[str] = []

    def _wait_for(self, kind: int, event: int) -> None:
        """Until the backend reports `event` (0: stores, 1: loads)."""
        deadline = time.monotonic() + 120
        while True:
            stores, loads, failed = self.backend.poll()
            self.failed += failed
            self._done[0].update(stores)
            self._done[1].update(loads)
            if event in self._done[kind]:
                self._done[kind].discard(event)
                return
            assert time.monotonic() < deadline, "transfer hung"
            time.sleep(0.002)

    _done = None

    def _start_transfers(self, transfers) -> None:
        if self._done is None:
            self._done = (set(), set())
        stores, loads, removes = self.host.take_snapshot_ops()
        self._stores = stores
        self.backend.remove_snapshots(removes)
        load_event = transfers[3]
        if loads:
            targets = [b for _, entries in loads for _, _, b in entries]
            self.region[targets] = 0
            self.backend.load_snapshots(load_event, loads)
            self._wait_for(1, load_event)
            # The GPU holds whatever the backend wrote, failed or not.
            for b in targets:
                slots, state = _decode(self.region[b])
                self.slots[b] = slots
                if state is None:
                    self.states.pop(b, None)
                else:
                    self.states[b] = state

    def _finish_transfers(self, transfers) -> None:
        store_event, _, _, load_event, _, _ = transfers
        if self._stores:
            for _, _, entries in self._stores:
                for _, _, b, _ in entries:
                    raw = _encode(self.slots.get(b, {}), self.states.get(b))
                    row = torch.zeros(self.bpb, dtype=torch.uint8)
                    row[: len(raw)] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                    self.region[b] = row.view(torch.int8)
            self.backend.store_snapshots(store_event, self._stores, None)
            self._wait_for(0, store_event)
        self.host.on_failed(self.failed)
        self.failed = []
        if store_event >= 0:
            self.host.on_store_reports({store_event: 1}, 1)
        if load_event >= 0:
            self.host.take_finished_loads(
                set(self.host.load_event_to_ids()[load_event])
            )


def _evict_first_session(h: SnapshotHarness, hybrid: bool):
    """A session whose idle state is copied out and evicted from the GPU."""
    first = h.add(list(range(60)))
    h.run(first)
    h.step()
    h.step()  # the store completes
    assert h.host.copies, h.backend.stats
    other = h.add([100 + i for i in range(150)])
    h.run(other)
    assert h.host.offloaded
    return first


def _resume(h: SnapshotHarness, first, hybrid: bool) -> int:
    later = h.add(history(first) + [5, 6])
    h.run(later)
    return h.cached[later.request_id]


def _expected(first, hybrid: bool) -> int:
    end = len(history(first))
    return end - 1 if hybrid else end - end % 16


# ----------------------------------------------------------------- fake store
@pytest.mark.parametrize("hybrid", [False, True])
def test_fake_reload_equals_original(hybrid: bool):
    h = SnapshotHarness(FakeMooncake(), 12, 40, 40, hybrid=hybrid)
    first = _evict_first_session(h, hybrid)
    assert _resume(h, first, hybrid) == _expected(first, hybrid)
    assert h.host.stats["reloads"] == 1 and h.host.stats["reload_failed"] == 0


def _damage(store: FakeMooncake, sid: str, damage: str) -> None:
    keys = [k for k in store.data if f"/{sid}/" in k]
    blocks = sorted(k for k in keys if not k.endswith("/m"))
    mkey = [k for k in keys if k.endswith("/m")][0]
    if damage == "block":
        del store.data[blocks[-1]]
    elif damage == "manifest":
        del store.data[mkey]
    elif damage == "crc":
        k = blocks[0]
        store.data[k] = bytes([store.data[k][0] ^ 1]) + store.data[k][1:]
    elif damage == "down":
        store.down = True
    elif damage == "fingerprint":
        manifest = json.loads(store.data[mkey])
        manifest["fp"] = {**FP, "kv_dtype": "fp8"}
        store.data[mkey] = json.dumps(manifest).encode()


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize(
    "damage", ["block", "manifest", "crc", "down", "fingerprint", "timeout"]
)
def test_fake_failed_reload_recomputes(hybrid: bool, damage: str):
    store = FakeMooncake()
    h = SnapshotHarness(store, 12, 40, 40, hybrid=hybrid, load_timeout_s=0.5)
    first = _evict_first_session(h, hybrid)
    lost = set(h.host.offloaded)
    for node_id in lost:
        _damage(store, h.host.copies[node_id].key, damage)
    if damage == "timeout":
        store.hanging = True
    t0 = time.monotonic()
    cached = _resume(h, first, hybrid)
    store.hang.set()
    assert time.monotonic() - t0 < 30
    # Recomputed from scratch, with every read checked.
    assert cached == 0
    assert h.host.stats["reload_failed"] >= 1
    assert not lost & h.host.offloaded and not h.host.reloading
    assert not lost & h.store.nodes.keys()
    # A store that is down answers like one without the snapshot.
    key = {"timeout": "load_timeout", "down": "load_fail_manifest"}.get(
        damage, f"load_fail_{damage}"
    )
    assert h.backend.stats[key] >= 1, dict(h.backend.stats)
    check_invariants(h)


def test_fake_store_failure_leaves_no_copy():
    store = FakeMooncake()
    store.down = True
    h = SnapshotHarness(store, 12, 40, 40)
    first = h.add(list(range(60)))
    h.run(first)
    for _ in range(3):
        h.step()
    assert not h.host.copies and h.host.stats["store_failed"] >= 1
    # Without a copy the GPU eviction just drops the state.
    other = h.add([100 + i for i in range(150)])
    h.run(other)
    assert not h.host.offloaded
    # Only what the GPU kept (a truncated state), never a copy.
    assert _resume(h, first, False) < _expected(first, False)
    assert h.host.stats["reloads"] == 0


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_fake_fuzz_with_evictions_and_outages(seed: int, hybrid: bool):
    rng = random.Random(seed)
    store = FakeMooncake()
    store.evict_prob = 0.05
    h = SnapshotHarness(store, 60, 24, 50, hybrid=hybrid,
                        max_num_batched_tokens=64)
    done, live = [], []
    for _ in range(300):
        op = rng.random()
        store.down = rng.random() < 0.1
        if op < 0.35 or not live:
            if done and rng.random() < 0.7:
                base = history(rng.choice(done))
                cut = rng.choice([len(base), len(base), rng.randrange(len(base))])
                tokens = base[:cut] + [rng.randrange(50) for _ in range(rng.randrange(1, 20))]
            else:
                tokens = [rng.randrange(50) for _ in range(rng.randrange(1, 80))]
            live.append(h.add(tokens[:300], max_tokens=rng.randrange(1, 8)))
        elif op < 0.42:
            victim = rng.choice(live)
            h.sched.finish_requests([victim.request_id], RequestStatus.FINISHED_ABORTED)
            check_invariants(h)
        elif op < 0.44:
            h.sched.reset_prefix_cache()
            check_invariants(h)
        else:
            h.step()
        for request in [r for r in live if r.is_finished()]:
            live.remove(request)
            done.append(request)
    store.down = False
    for _ in range(500):
        if not live:
            break
        h.step()
        live = [r for r in live if not r.is_finished()]
    assert not live
    assert h.host.stats["offloaded"] > 0, (h.host.stats, dict(h.backend.stats))


# ------------------------------------------------------------- real Mooncake
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def mc_master(tmp_path):
    """A local master on free ports (a master keeps a dead service's segment
    mounted for a while, so tests do not share one)."""
    try:
        import mooncake.store  # noqa: F401
    except ImportError:
        pytest.skip("mooncake not installed")
    import mooncake

    master_bin = os.environ.get("MOONCAKE_MASTER") or os.path.join(
        os.path.dirname(mooncake.__file__), "mooncake_master"
    )
    if not os.path.exists(master_bin):
        pytest.skip("mooncake_master not found")
    procs = []
    rpc, http = _free_port(), _free_port()
    env = {"master": f"127.0.0.1:{rpc}",
           "metadata": f"http://127.0.0.1:{http}/metadata"}
    procs.append(subprocess.Popen(
        [master_bin, "--rpc_port", str(rpc), "--enable_http_metadata_server",
         "--http_metadata_server_port", str(http), "--default_kv_lease_ttl", "200",
         "--metrics_port", str(_free_port()),
         "--eviction_high_watermark_ratio", "0.9", "--eviction_ratio", "0.2"],
        stdout=open(tmp_path / "master.log", "w"), stderr=subprocess.STDOUT))
    deadline = time.monotonic() + 30
    while True:
        with socket.socket() as s, contextlib.suppress(OSError):
            s.connect(("127.0.0.1", http))
            break
        assert time.monotonic() < deadline, "master did not start"
        time.sleep(0.2)
    time.sleep(1)

    def service(segment_mb: float):
        for _ in range(3):
            p = subprocess.Popen(
                [sys.executable, "-m", "vllm.v1.simple_kv_offload.mooncake_service",
                 "--master", env["master"], "--metadata", env["metadata"],
                 "--segment-gb", str(segment_mb / 1024)],
                stdout=subprocess.PIPE, stderr=open(tmp_path / "service.log", "a"),
                text=True)
            procs.append(p)
            ready, _, _ = select.select([p.stdout], [], [], 60)
            if ready and "ready" in p.stdout.readline():
                return p
            p.kill()
            print(open(tmp_path / "service.log").read()[-3000:])
            time.sleep(2)
        raise AssertionError("store service did not start")

    def client():
        from vllm.v1.simple_kv_offload.mooncake_backend import connect

        return connect({"mooncake_master": env["master"],
                        "mooncake_metadata": env["metadata"]})

    env["service"] = service
    env["client"] = client
    env["procs"] = procs
    yield env
    for p in reversed(procs):
        with contextlib.suppress(Exception):
            p.kill()
            p.wait(5)


@pytest.fixture
def mooncake(mc_master):
    """The module's master and store service processes started by the test
    (owning `segment_mb` each), killed after it."""
    first = len(mc_master["procs"])
    yield mc_master
    for p in mc_master["procs"][first:]:
        with contextlib.suppress(Exception):
            p.kill()
            p.wait(5)
    del mc_master["procs"][first:]


@pytest.mark.parametrize("hybrid", [False, True])
def test_real_offload_reload_equality(mooncake, hybrid: bool):
    mooncake["service"](64)
    h = SnapshotHarness(mooncake["client"](), 12, 40, 40, hybrid=hybrid)
    first = _evict_first_session(h, hybrid)
    for n in h.host.offloaded:
        key = manifest_key(h.backend.base, h.host.copies[n].key)
        assert h.backend.store.is_exist(key) == 1
    assert _resume(h, first, hybrid) == _expected(first, hybrid)
    assert h.host.stats["reloads"] == 1 and h.host.stats["reload_failed"] == 0
    assert h.backend.stats["load_ok"] == 1


def test_real_backend_roundtrip_and_checks(mooncake):
    """Bytes equal after a trip through Mooncake; another layout, a lost
    block and a changed block are refused before the GPU is written."""
    mooncake["service"](64)
    store = mooncake["client"]()
    gen = torch.Generator().manual_seed(0)
    regions = {
        "a": torch.randint(-128, 127, (8, 3000), dtype=torch.int8, generator=gen),
        "b": torch.randint(-128, 127, (8, 1000), dtype=torch.int8, generator=gen),
    }
    original = {k: v.clone() for k, v in regions.items()}

    def backend(fp, base="rt/0.0"):
        return MooncakeSnapshotBackend(
            store, regions, torch.zeros((4, 4000), dtype=torch.int8),
            torch.zeros((2, 4000), dtype=torch.int8), base, fp,
            stats_interval_s=0)

    def wait(b, kind):
        for _ in range(5000):
            s, l, f = b.poll()
            if (s, l)[kind]:
                return f
            time.sleep(0.002)
        raise AssertionError("hung")

    b = backend(FP)
    b.store_snapshots(0, [("s1", 64, [(0, 0, 1, 0), (0, 1, 2, 1), (1, 0, 5, 2)])], None)
    assert wait(b, 0) == []
    for r in regions.values():
        r[[6, 7, 3]] = 0
    b.load_snapshots(0, [("s1", [(0, 0, 6), (0, 1, 7), (1, 0, 3)])])
    assert wait(b, 1) == []
    for k, r in regions.items():
        assert torch.equal(r[[6, 7, 3]], original[k][[1, 2, 5]])
    # Another layout fingerprint: refused, GPU untouched.
    other = backend({**FP, "kv_dtype": "fp8"})
    regions["a"][4] = 0
    other.load_snapshots(1, [("s1", [(0, 0, 4), (0, 1, 4), (1, 0, 4)])])
    assert wait(other, 1) == ["s1"], dict(other.stats)
    assert other.stats["load_fail_fingerprint"] == 1, dict(other.stats)
    assert not regions["a"][4].any()
    # A changed block (written under the same key after removal).
    k = block_key(b.base, "s1", 0, 1)
    raw = bytearray(store.get(k))
    raw[10] ^= 1
    store.remove(k, True)
    assert store.put(k, bytes(raw)) == 0
    print("corrupt stored:", store.get(k) == bytes(raw), store.is_exist(k))
    b.load_snapshots(1, [("s1", [(0, 0, 4), (0, 1, 4), (1, 0, 4)])])
    assert wait(b, 1) == ["s1"] and b.stats["load_fail_crc"] == 1, dict(b.stats)
    # A lost block.
    assert store.remove(k, True) == 0 and store.is_exist(k) == 0
    b.load_snapshots(2, [("s1", [(0, 0, 4), (0, 1, 4), (1, 0, 4)])])
    assert wait(b, 1) == ["s1"] and b.stats["load_fail_block"] == 1, dict(b.stats)
    # Removal takes the manifest.
    b.remove_snapshots(["s1"])  # asynchronous, on the store thread
    for _ in range(1000):
        if not store.is_exist(manifest_key(b.base, "s1")):
            break
        time.sleep(0.005)
    b.load_snapshots(3, [("s1", [(0, 0, 4)])])
    assert wait(b, 1) == ["s1"] and b.stats["load_fail_manifest"] == 1, dict(b.stats)
    b.shutdown()
    other.shutdown()


@pytest.mark.parametrize("hybrid", [False, True])
def test_real_partial_block_loss(mooncake, hybrid: bool):
    mooncake["service"](64)
    h = SnapshotHarness(mooncake["client"](), 12, 40, 40, hybrid=hybrid)
    first = _evict_first_session(h, hybrid)
    # Mooncake evicts one block of each snapshot.
    for n in h.host.offloaded:
        key = block_key(h.backend.base, h.host.copies[n].key, 0, 0)
        assert h.backend.store.remove(key, True) == 0
    assert _resume(h, first, hybrid) == 0
    assert h.host.stats["reload_failed"] >= 1
    assert h.backend.stats["load_fail_block"] >= 1


def test_real_eviction_small_capacity(mooncake):
    """Many sessions through a store service far too small for them, and a
    tier budget larger than it: Mooncake refuses and evicts, every read is
    still right, and later sessions still hit."""
    mooncake["service"](16)  # 16 MB: about 60 blocks of 256 KB
    h = SnapshotHarness(mooncake["client"](), 30, 40, 400, bpb=256 << 10)
    rng = random.Random(0)
    sessions = []
    for i in range(30):
        if sessions and rng.random() < 0.6:
            prev = rng.choice(sessions)
            r = h.add(history(prev) + [rng.randrange(50) for _ in range(5)])
        else:
            r = h.add([1000 * (i + 1) + t for t in range(rng.randrange(20, 120))])
        h.run(r)
        h.step()
        sessions.append(r)
    stats = h.host.stats
    print(dict(stats), dict(h.backend.stats))
    assert stats["reloads"] > 0
    assert h.backend.stats["load_ok"] > 0
    assert stats["store_failed"] + stats["reload_failed"] > 0
    check_invariants(h)


def test_real_store_service_killed(mooncake):
    """The service owning the memory dies with snapshots in it: reloads fail
    (and recompute) without hanging, later copies fail, requests go on, and a
    new service brings hits back."""
    service = mooncake["service"](64)
    h = SnapshotHarness(mooncake["client"](), 12, 40, 40, load_timeout_s=10)
    first = _evict_first_session(h, False)
    service.kill()
    service.wait()
    t0 = time.monotonic()
    assert _resume(h, first, False) == 0
    assert time.monotonic() - t0 < 30
    assert h.host.stats["reload_failed"] == 1
    # Keep serving: new sessions, idle copies fail while the store is gone.
    for i in range(3):
        r = h.add([5000 * (i + 1) + t for t in range(60)])
        h.run(r)
        h.step()
    print(dict(h.host.stats), dict(h.backend.stats))
    # A new service: copies go through again (once the master forgets the
    # dead segment's keys, stores succeed).
    mooncake["service"](64)
    deadline = time.monotonic() + 90
    ok0 = h.backend.stats["store_ok"]
    i = 0
    while h.backend.stats["store_ok"] == ok0:
        assert time.monotonic() < deadline, dict(h.backend.stats)
        r = h.add([90000 + 100 * i + t for t in range(60)])
        i += 1
        h.run(r)
        h.step()
        h.step()
        time.sleep(1)
    check_invariants(h)


# ------------------------------------------------------ cross-instance import
def _export(a: SnapshotHarness, first):
    """What a router would hand another instance for `first`'s state on `a`:
    the offloaded node of the full history and its copy."""
    tokens = history(first)
    (node_id,) = [
        n for n in a.host.offloaded if a.host.copies[n].end == max(
            a.host.copies[m].end for m in a.host.offloaded)
    ]
    copy = a.host.copies[node_id]
    shape = tuple(tuple(h is not None for h in g) for g in copy.host)
    return (node_id, copy.end, copy.commit_points,
            pack_tokens(tokens[: copy.end]), shape,
            f"{a.backend.base}|{copy.key}")


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("source_gone", [False, True])
def test_fake_import_snapshot_from_another_instance(hybrid: bool, source_gone: bool):
    store = FakeMooncake()
    a = SnapshotHarness(store, 12, 40, 40, hybrid=hybrid)
    first = _evict_first_session(a, hybrid)
    node_id, end, commit_points, tokens, shape, key = _export(a, first)
    b = SnapshotHarness(store, 12, 40, 40, hybrid=hybrid)
    assert b.store.import_snapshot(node_id, end, commit_points, tokens, shape, key)
    check_invariants(b)
    if source_gone:
        a.host.drop(node_id)
        a.backend.remove_snapshots(a.host.take_snapshot_ops()[2])
        deadline = time.monotonic() + 10
        while any(f"/{key.split('|')[1]}/" in k for k in store.data):
            assert time.monotonic() < deadline
            time.sleep(0.01)
    later = b.add(history(first) + [5, 6])
    b.run(later)
    # Resumed from A's snapshot, every read checked against B's own tokens;
    # or recomputed when it is gone.
    if source_gone:
        assert b.cached[later.request_id] == 0
        assert b.host.stats["reload_failed"] == 1
    else:
        assert b.cached[later.request_id] == min(end, _expected(first, hybrid))
        assert b.host.stats["reloads"] == 1 and b.host.stats["reload_failed"] == 0
    # B never deletes A's snapshot.
    b.store.reset_prefix_cache()
    b.step()
    b.backend.remove_snapshots(b.host.take_snapshot_ops()[2])
    time.sleep(0.1)
    assert source_gone or any(f"/{key.split('|')[1]}/" in k for k in store.data)


@pytest.mark.parametrize("hybrid", [False, True])
def test_real_import_snapshot_from_another_instance(mooncake, hybrid: bool):
    mooncake["service"](64)
    a = SnapshotHarness(mooncake["client"](), 12, 40, 40, hybrid=hybrid)
    first = _evict_first_session(a, hybrid)
    node_id, end, commit_points, tokens, shape, key = _export(a, first)
    # Another engine: its own client of the same Mooncake store.
    b = SnapshotHarness(mooncake["client"](), 12, 40, 40, hybrid=hybrid)
    assert b.store.import_snapshot(node_id, end, commit_points, tokens, shape, key)
    later = b.add(history(first) + [5, 6])
    b.run(later)
    assert b.cached[later.request_id] == min(end, _expected(first, hybrid))
    assert b.host.stats["reloads"] == 1 and b.backend.stats["load_ok"] == 1
