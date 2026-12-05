# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Session KV snapshots in a Mooncake store (worker side).

A snapshot is one copy of a session store node, under an id the scheduler
never reuses. Each rank stores its own shards:

    {prefix}/{dp}.{rank}/{id}/g{group}/b{index}   one key per block, written once
    {prefix}/{dp}.{rank}/{id}/m                   the manifest, written last

A block's value is the block's bytes in every KV cache region, in region
order (what the host tier's DMA copies). The manifest holds the layout
fingerprint and every block key with its size and CRC32. A load trusts a
snapshot only if the manifest exists, matches this worker's fingerprint and
the requested blocks, and every block reads back whole with its CRC; anything
else fails the load, and the scheduler drops the node (the request
recomputes). Nothing reaches the GPU before the block passed these checks.

Mooncake keeps data in the memory of the process that mounted it, so a
separate store service (`mooncake_service`) owns the memory; engines mount
none. Stores copy GPU -> pinned staging in stream order at the step's end
(like the DMA tier), then a thread writes Mooncake. Loads run on another
thread through a small staging buffer; a load past its deadline is reported
failed and never touches the GPU afterwards.
"""

import json
import queue
import threading
import time
import zlib
from collections import Counter
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MANIFEST = "m"


def block_key(base: str, sid: str, group: int, index: int) -> str:
    return f"{base}/{sid}/g{group}/b{index}"


def manifest_key(base: str, sid: str) -> str:
    return f"{base}/{sid}/{MANIFEST}"


def split_id(base: str, sid: str) -> tuple[str, str, bool]:
    """(key base, snapshot id, whether this rank stored it): an imported
    snapshot's id is `{its key base}|{snapshot id}`."""
    if "|" in sid:
        other, sid = sid.split("|", 1)
        return other, sid, other == base
    return base, sid, True


def connect(config: dict[str, Any]) -> Any:
    """A Mooncake client that mounts no memory of its own."""
    from mooncake.store import MooncakeDistributedStore

    store = MooncakeDistributedStore()
    rc = store.setup(
        str(config.get("mooncake_local_hostname", "127.0.0.1")),
        str(config.get("mooncake_metadata", "http://127.0.0.1:18191/metadata")),
        0,
        int(config.get("mooncake_local_buffer_bytes", 64 << 20)),
        str(config.get("mooncake_protocol", "tcp")),
        str(config.get("mooncake_device", "")),
        str(config.get("mooncake_master", "127.0.0.1:50191")),
    )
    if rc != 0:
        raise RuntimeError(f"Mooncake setup failed: {rc}")
    return store


class _LoadJob:
    __slots__ = ("event", "nodes", "deadline", "lock", "state")

    def __init__(self, event: int, nodes: list, deadline: float) -> None:
        self.event = event
        self.nodes = nodes
        self.deadline = deadline
        self.lock = threading.Lock()
        # queued -> running <-> h2d -> done, or abandoned (past the deadline,
        # reported failed; the GPU is not written any more).
        self.state = "queued"


class MooncakeSnapshotBackend:
    def __init__(
        self,
        store: Any,
        regions: dict[str, torch.Tensor],
        staging: torch.Tensor,
        load_staging: torch.Tensor,
        base: str,
        fingerprint: dict[str, Any],
        load_stream: "torch.cuda.Stream | None" = None,
        store_stream: "torch.cuda.Stream | None" = None,
        verify: bool = True,
        load_timeout_s: float = 30.0,
        stats_interval_s: float = 60.0,
    ) -> None:
        # `regions`: [num_blocks, block_bytes] int8 views of the KV caches.
        # `staging`: [slots, total] int8 for stores (slots are the scheduler's
        # host blocks); `load_staging`: [n, total] int8 for loads.
        self.store = store
        self.regions = list(regions.values())
        self.bpb = np.array(
            [r.stride(0) * r.element_size() for r in self.regions], dtype=np.uint64
        )
        self.offs = np.concatenate([[0], np.cumsum(self.bpb)[:-1]]).astype(np.uint64)
        self.total = int(self.bpb.sum())
        assert staging.shape[1] == self.total == load_staging.shape[1]
        self.staging = staging
        self.load_staging = load_staging
        self._staging_np = staging.numpy().view(np.uint8)
        self._load_np = load_staging.numpy().view(np.uint8)
        self.base = base
        self.fingerprint = json.loads(json.dumps(fingerprint))
        self.verify = verify
        self.load_timeout_s = load_timeout_s
        self.cuda = self.regions[0].is_cuda
        self.load_stream = load_stream
        self.store_stream = store_stream
        if self.cuda:
            from vllm.v1.simple_kv_offload.cuda_mem_ops import (
                CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
                CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
                build_params,
            )

            assert load_stream is not None and store_stream is not None
            self._d2h = build_params(
                regions, regions, store_stream, CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
            )
            self._h2d = build_params(
                regions, regions, load_stream, CU_MEMCPY_SRC_ACCESS_ORDER_ANY
            )
        self._gpu_bases = np.array([r.data_ptr() for r in self.regions], np.uint64)
        self.device = self.regions[0].device
        if store is not None:
            for buf in (staging, load_staging):
                if store.register_buffer(buf.data_ptr(), buf.numel()) != 0:
                    logger.error("Mooncake register_buffer failed; snapshots off")
                    self.store = None
        self._lock = threading.Lock()
        self._done_stores: list[int] = []
        self._done_loads: list[int] = []
        self._failed: list[str] = []
        self._loads: dict[int, _LoadJob] = {}
        # Block keys of the snapshots this backend stored (removal must not
        # need a read).
        self._keys: dict[str, list[str]] = {}
        self.stats: Counter[str] = Counter()
        self._stats_interval = stats_interval_s
        self._next_stats = time.monotonic() + stats_interval_s
        self._store_q: queue.SimpleQueue = queue.SimpleQueue()
        self._load_q: queue.SimpleQueue = queue.SimpleQueue()
        self._threads = [
            threading.Thread(target=self._store_loop, daemon=True),
            threading.Thread(target=self._load_loop, daemon=True),
        ]
        for t in self._threads:
            t.start()

    # ---------------------------------------------------------------- copies
    def _copy(self, gpu_ids: list[int], slots: list[int], staging: torch.Tensor,
              to_gpu: bool) -> None:
        """Blocks `gpu_ids` <-> staging rows `slots`, every region."""
        if not gpu_ids:
            return
        if not self.cuda:
            for r, (region, off, size) in enumerate(
                zip(self.regions, self.offs, self.bpb)
            ):
                cols = slice(int(off), int(off + size))
                for g, s in zip(gpu_ids, slots):
                    if to_gpu:
                        region[g].copy_(staging[s, cols].view(region.dtype))
                    else:
                        staging[s, cols].copy_(region[g].view(torch.int8))
            return
        from vllm.v1.simple_kv_offload.cuda_mem_ops import copy_ranges

        g = np.array(gpu_ids, dtype=np.uint64)
        s = np.array(slots, dtype=np.uint64)
        gpu_addr = (self._gpu_bases[:, None] + g[None, :] * self.bpb[:, None]).ravel()
        st_addr = (
            np.uint64(staging.data_ptr())
            + self.offs[:, None]
            + s[None, :] * np.uint64(self.total)
        ).ravel()
        sizes = np.repeat(self.bpb, len(gpu_ids))
        if to_gpu:
            copy_ranges(st_addr, gpu_addr, sizes, self._h2d)
        else:
            copy_ranges(gpu_addr, st_addr, sizes, self._d2h)

    # ------------------------------------------------------------- main thread
    def store_snapshots(
        self, event: int, nodes: list, wait_event: "torch.Event | None"
    ) -> None:
        """Stage `nodes` (id, end, [(group, index, GPU block, slot)]) now, in
        stream order after `wait_event`, and write them to Mooncake later."""
        gpu = [b for _, _, entries in nodes for _, _, b, _ in entries]
        slots = [s for _, _, entries in nodes for _, _, _, s in entries]
        done = None
        if self.cuda:
            assert self.store_stream is not None
            if wait_event is not None:
                self.store_stream.wait_event(wait_event)
            self._copy(gpu, slots, self.staging, to_gpu=False)
            done = torch.Event()
            done.record(self.store_stream)
        else:
            self._copy(gpu, slots, self.staging, to_gpu=False)
        self._store_q.put(("store", event, nodes, done))

    def remove_snapshots(self, sids: list[str]) -> None:
        if sids:
            self._store_q.put(("remove", sids))

    def load_snapshots(self, event: int, nodes: list) -> None:
        job = _LoadJob(event, nodes, time.monotonic() + self.load_timeout_s)
        with self._lock:
            self._loads[event] = job
        self._load_q.put(job)

    def poll(self) -> tuple[list[int], list[int], list[str]]:
        """Completed store events, completed load events and failed snapshot
        ids since the last call (a failure comes no later than its event)."""
        now = time.monotonic()
        with self._lock:
            for event, job in list(self._loads.items()):
                with job.lock:
                    if job.state in ("queued", "running") and now > job.deadline:
                        job.state = "abandoned"
                        self.stats["load_timeout"] += 1
                        self._failed.extend(sid for sid, _ in job.nodes)
                        self._done_loads.append(event)
                        del self._loads[event]
            out = (self._done_stores, self._done_loads, self._failed)
            self._done_stores, self._done_loads, self._failed = [], [], []
        if self._stats_interval and now >= self._next_stats:
            self._next_stats = now + self._stats_interval
            logger.info("Mooncake snapshots: %s", dict(self.stats))
        return out

    def shutdown(self) -> None:
        self._store_q.put(None)
        self._load_q.put(None)
        for t in self._threads:
            t.join(timeout=10.0)

    # ------------------------------------------------------------ store thread
    def _set_device(self) -> None:
        if self.cuda:
            torch.cuda.set_device(self.device)

    def _store_loop(self) -> None:
        self._set_device()
        while (item := self._store_q.get()) is not None:
            if item[0] == "remove":
                for sid in item[1]:
                    self._remove(sid)
                continue
            _, event, nodes, done = item
            try:
                if done is not None:
                    done.synchronize()
                failed = [sid for sid, end, entries in nodes
                          if not self._put(sid, end, entries)]
            except Exception as e:
                logger.exception("Mooncake snapshot store failed: %s", e)
                failed = [sid for sid, _, _ in nodes]
            with self._lock:
                self._failed.extend(failed)
                self._done_stores.append(event)

    def _put(self, sid: str, end: int, entries: list) -> bool:
        t0 = time.monotonic()
        keys = [block_key(self.base, sid, g, i) for g, i, _, _ in entries]
        mkey = manifest_key(self.base, sid)
        try:
            if self.store is None:
                raise RuntimeError("no Mooncake store")
            base = self.staging.data_ptr()
            ptrs = [base + s * self.total for _, _, _, s in entries]
            crcs = [
                zlib.crc32(self._staging_np[s]) if self.verify else 0
                for _, _, _, s in entries
            ]
            rcs = self.store.batch_put_from(keys, ptrs, [self.total] * len(keys))
            if any(rc != 0 for rc in rcs):
                raise RuntimeError(f"put {sorted(set(rcs))}")
            # A put can report success while its target segment is going
            # away: publish only what is there.
            if any(x != 1 for x in self.store.batch_is_exist(keys)):
                raise RuntimeError("block missing after put")
            blocks = [[k, self.total, c] for k, c in zip(keys, crcs)]
            manifest = {"id": sid, "end": end, "fp": self.fingerprint,
                        "blocks": blocks,
                        "crc": zlib.crc32(json.dumps(blocks).encode())}
            if self.store.put(mkey, json.dumps(manifest).encode()) != 0:
                raise RuntimeError("manifest put")
            if self.store.is_exist(mkey) != 1:
                raise RuntimeError("manifest missing after put")
        except Exception as e:
            self.stats["store_fail"] += 1
            if self.stats["store_fail"] <= 5 or self.stats["store_fail"] % 100 == 0:
                logger.warning("Mooncake snapshot %s not stored: %s", sid, e)
            self._remove(sid, keys)
            return False
        self._keys[sid] = keys
        self.stats["store_ok"] += 1
        self.stats["store_blocks"] += len(keys)
        self.stats["store_ms"] += int((time.monotonic() - t0) * 1000)
        return True

    def _remove(self, sid: str, keys: list[str] | None = None) -> None:
        if not split_id(self.base, sid)[2]:
            return  # another instance's snapshot: never ours to delete
        stored = self._keys.pop(sid, None)
        keys = keys if keys is not None else stored
        if self.store is None:
            return
        mkey = manifest_key(self.base, sid)
        try:
            # Manifest first: readers stop trusting the snapshot first.
            self.store.remove(mkey, True)
            if keys:
                self.store.batch_remove(keys, True)
            self.stats["removed"] += 1
        except Exception as e:
            self.stats["remove_fail"] += 1
            logger.debug("Mooncake snapshot %s not removed: %s", sid, e)

    # ------------------------------------------------------------- load thread
    def _load_loop(self) -> None:
        self._set_device()
        while (job := self._load_q.get()) is not None:
            with job.lock:
                if job.state == "abandoned":
                    continue
                job.state = "running"
            failed = []
            for sid, entries in job.nodes:
                reason = "timeout" if job.state == "abandoned" else None
                try:
                    reason = reason or self._get(job, sid, entries)
                except Exception as e:
                    logger.exception("Mooncake snapshot load failed: %s", e)
                    reason = "error"
                if reason:
                    failed.append(sid)
                    self.stats[f"load_fail_{reason}"] += 1
                    if sum(v for k, v in self.stats.items()
                           if k.startswith("load_fail")) <= 5:
                        logger.warning("Mooncake snapshot %s not loaded: %s",
                                       sid, reason)
                else:
                    self.stats["load_ok"] += 1
            with self._lock, job.lock:
                if job.state == "abandoned":
                    continue
                job.state = "done"
                self._loads.pop(job.event, None)
                self._failed.extend(failed)
                self._done_loads.append(job.event)

    def _get(self, job: _LoadJob, sid: str, entries: list) -> str | None:
        """Copy snapshot `sid` into its GPU blocks; the failure reason, or
        None."""
        if self.store is None:
            return "down"
        t0 = time.monotonic()
        base, sid, _ = split_id(self.base, sid)
        try:
            raw = self.store.get(manifest_key(base, sid))
        except Exception:
            return "down"
        if not raw:
            return "manifest"
        try:
            manifest = json.loads(raw)
            blocks = manifest["blocks"]
            ok = manifest["crc"] == zlib.crc32(json.dumps(blocks).encode())
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            return "corrupt"
        if manifest.get("fp") != self.fingerprint:
            return "fingerprint"
        keys = [block_key(base, sid, g, i) for g, i, _ in entries]
        if [b[0] for b in blocks] != keys or any(b[1] != self.total for b in blocks):
            return "layout"
        n = len(self.load_staging)
        base = self.load_staging.data_ptr()
        for start in range(0, len(entries), n):
            chunk = entries[start : start + n]
            ptrs = [base + j * self.total for j in range(len(chunk))]
            try:
                rcs = self.store.batch_get_into(
                    keys[start : start + n], ptrs, [self.total] * len(chunk)
                )
            except Exception:
                return "down"
            if any(rc != self.total for rc in rcs):
                return "block"
            if self.verify:
                for j in range(len(chunk)):
                    if zlib.crc32(self._load_np[j]) != blocks[start + j][2]:
                        return "crc"
            with job.lock:
                if job.state == "abandoned":
                    return "timeout"
                job.state = "h2d"
            try:
                self._copy([b for _, _, b in chunk], list(range(len(chunk))),
                           self.load_staging, to_gpu=True)
                if self.cuda:
                    assert self.load_stream is not None
                    self.load_stream.synchronize()
            finally:
                with job.lock:
                    job.state = "running"
        self.stats["load_blocks"] += len(entries)
        self.stats["load_ms"] += int((time.monotonic() - t0) * 1000)
        return None
