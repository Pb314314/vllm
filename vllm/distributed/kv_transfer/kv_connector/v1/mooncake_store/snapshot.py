# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot mode of MooncakeStoreConnector (`VLLM_MOONCAKE_STORE_SNAPSHOT=1`).

A snapshot node at position `m` is the Mamba state at `m` plus the KV of the
first `m` tokens. The Mooncake master keeps the nodes as a tree; each node
lists only the KV keys added since its parent (its delta) and its state keys.

- Save: one snapshot per request, at the deepest prompt checkpoint whose state
  the core keeps. Workers write the delta KV blocks and the state; once every
  rank reports success the scheduler commits the node through worker rank 0.
- Lookup: one `snapshot_lookup` over the request's candidate ids, deepest
  first (`snapshot_matcher`); the first loadable id is the hit.
- Router: at startup the engine registers its namespace under a model key
  (`snapshot_model_key`, default the served model name) with its hash
  identity (hash algorithm, hash block size, `NONE_HASH`), so a router can ask
  the master `snapshot_match(model_key, block_hashes, num_tokens, ...)`; a
  router hashing another way gets an explicit hash mismatch, not a miss.

Resume rule (`SnapshotLayout`): models with Mamba state are `state` (nodes
carry state objects). Models with only full-attention groups are `kv_prefix`:
nodes carry delta KV only, list the checkpoints they cover as aliases, and
checkpoints are block-aligned in every group. Models with sliding-window (or
other non-full-attention) groups but no Mamba state are `state` with no state
objects: a resume point needs the window blocks right before it, which are
held only at committed positions.

This module holds what the scheduler and worker rank 0 share: wire payloads,
key expansion, the commit/retry/cleanup procedure, and the counters.
"""

import inspect
import json
import math
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    snapshot_matcher as matcher,
)
from vllm.logger import init_logger

logger = init_logger(__name__)

SNAPSHOT_ENV = "VLLM_MOONCAKE_STORE_SNAPSHOT"
SNAPSHOT_LOG_ENV = "VLLM_MC_SNAP_LOG"
SNAPSHOT_NAMESPACE_ENV = "VLLM_MC_SNAP_NAMESPACE"
SNAPSHOT_STATS_INTERVAL_ENV = "VLLM_MC_SNAP_STATS_INTERVAL_S"
SNAPSHOT_PROBE_ENV = "VLLM_MC_SNAP_ARRIVAL_PROBE"
# Soft-pin TTL (ms) for snapshot puts, so an uncommitted object is not
# evicted as unreferenced before its snapshot commits. 0 disables.
SNAPSHOT_PENDING_PIN_ENV = "VLLM_MC_SNAP_PENDING_PIN_MS"
# Soft pin on snapshot puts is off unless asked for: the master keeps
# uncommitted snapshot objects from eviction itself (registered key prefixes).
SNAPSHOT_PENDING_PIN_DEFAULT_MS = 0

SNAPSHOT_API = (
    "snapshot_commit",
    "snapshot_lookup",
    "snapshot_remove",
    "snapshot_get",
    "snapshot_stats",
)

# Mooncake ErrorCode values returned by `snapshot_commit`.
_COMMIT_REASONS = {
    -1800: "parent_missing",
    -704: "key_missing",
    -600: "invalid_params",
}
_REGISTER_REASONS = {
    -1802: "namespace registered with other parameters, or another hash "
    "identity (hash_algo, hash_block_size, NONE_HASH) under this model key",
    -600: "invalid parameters or registry full",
}


def snapshot_enabled() -> bool:
    return os.environ.get(SNAPSHOT_ENV, "0").strip().lower() in ("1", "true")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def snapshot_granularity(
    cache_hit_alignment_tokens: int | None,
    scheduler_block_size: int,
    hash_block_size: int,
) -> int:
    """Checkpoint spacing: the core's hit alignment (prefix match unit) when it
    is finer than the scheduler block, else the scheduler block."""
    gran = scheduler_block_size
    if (
        cache_hit_alignment_tokens is not None
        and cache_hit_alignment_tokens < scheduler_block_size
    ):
        gran = cache_hit_alignment_tokens
    if gran % hash_block_size:
        gran = hash_block_size
    return gran


def commit_reason(rc: int) -> str:
    return _COMMIT_REASONS.get(rc, f"rc{rc}")


@dataclass(frozen=True, slots=True)
class SnapshotLayout:
    """Checkpoint spacing and resume rule of an engine's snapshots."""

    granularity: int
    resume: str = matcher.RESUME_STATE
    # Whether nodes carry state objects (Mamba groups).
    has_state: bool = True

    @property
    def kv_prefix(self) -> bool:
        return self.resume == matcher.RESUME_KV_PREFIX

    @property
    def min_status(self) -> int:
        return matcher.min_resume_status(self.resume)


def snapshot_layout(
    group_block_sizes: Sequence[int],
    has_mamba: bool,
    all_full_attention: bool,
    cache_hit_alignment_tokens: int | None,
    scheduler_block_size: int,
    hash_block_size: int,
) -> SnapshotLayout:
    """The layout both the scheduler and the workers derive.

    `group_block_sizes` are the prefix-cacheable groups' block sizes. A
    kv_prefix checkpoint is aligned to every group's block so that each one is
    a full-block boundary (a mid-block position would need a partial-block key
    only a node at that very position writes).
    """
    gran = snapshot_granularity(
        cache_hit_alignment_tokens, scheduler_block_size, hash_block_size
    )
    if has_mamba:
        return SnapshotLayout(gran)
    if all_full_attention:
        return SnapshotLayout(
            math.lcm(gran, *group_block_sizes),
            matcher.RESUME_KV_PREFIX,
            has_state=False,
        )
    return SnapshotLayout(gran, has_state=False)


def snapshot_model_key(extra_config: dict[str, Any], model_config: Any) -> str:
    """The key routers match this engine's snapshots under:
    `kv_connector_extra_config["snapshot_model_key"]`, else the served model
    name."""
    key = extra_config.get("snapshot_model_key")
    if key:
        return str(key)
    served = model_config.served_model_name or model_config.model
    return str(served[0] if isinstance(served, (list, tuple)) else served)


def engine_none_hash(hash_algo: str) -> bytes | None:
    """The engine core's `NONE_HASH` for `hash_algo`, derived as
    `init_none_hash` does (this process may not be the engine core's). None
    if the engine seeds it randomly (a non-cryptographic algorithm without
    PYTHONHASHSEED): then no other process can reproduce its block hashes."""
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core import kv_cache_utils

    hash_fn = get_hash_fn_by_name(hash_algo)
    if (
        os.getenv("PYTHONHASHSEED") is None
        and hash_fn in kv_cache_utils._NON_CRYPTO_HASH_FUNCTIONS
    ):
        return None
    return bytes(hash_fn(kv_cache_utils.resolve_none_hash_seed(hash_fn)))


def register_snapshot_namespace(
    store: Any,
    model_key: str,
    namespace: str,
    layout: SnapshotLayout,
    hash_block_size: int,
    num_hash_lookahead_tokens: int,
    hash_algo: str,
    key_prefixes: Sequence[str] = (),
) -> bool:
    """Register `namespace` under `model_key` for router matches, with the
    prefixes of the object keys the engine writes (the master keeps an object
    under one from eviction until a commit references it). Failures are
    logged, never raised: the engine's own lookups do not depend on it."""
    register = getattr(store, "snapshot_register", None)
    if register is None:
        logger.warning(
            "Mooncake snapshot: this Mooncake build has no snapshot_register; "
            "routers cannot snapshot_match model_key=%s",
            model_key,
        )
        return False
    none_hash = engine_none_hash(hash_algo)
    if none_hash is None:
        logger.warning(
            "Mooncake snapshot: %s block hashes are seeded randomly without "
            "PYTHONHASHSEED; routers cannot snapshot_match model_key=%s",
            hash_algo,
            model_key,
        )
        return False
    try:
        rc = int(
            register(
                model_key,
                namespace,
                layout.granularity,
                hash_block_size,
                num_hash_lookahead_tokens,
                layout.resume,
                hash_algo=hash_algo,
                none_hash=none_hash,
                key_prefixes=list(key_prefixes),
            )
        )
    except Exception as e:
        logger.warning("Mooncake snapshot_register failed: %s", e)
        return False
    if rc != 0:
        logger.error(
            "Mooncake snapshot_register(model_key=%s, namespace=%s, "
            "granularity=%d, hash_block_size=%d, lookahead=%d, resume=%s, "
            "hash_algo=%s, none_hash=%s) returned %d (%s); routers cannot "
            "snapshot_match this engine",
            model_key,
            namespace,
            layout.granularity,
            hash_block_size,
            num_hash_lookahead_tokens,
            layout.resume,
            hash_algo,
            none_hash.hex(),
            rc,
            _REGISTER_REASONS.get(rc, "error"),
        )
        return False
    logger.info(
        "Mooncake snapshot namespace registered: model_key=%s namespace=%s "
        "resume=%s hash_algo=%s none_hash=%s",
        model_key,
        namespace,
        layout.resume,
        hash_algo,
        none_hash.hex(),
    )
    return True


# ----------------------------------------------------------------------------
# Wire payloads (scheduler <-> worker rank 0 over the LookupKey channel)
# ----------------------------------------------------------------------------


@dataclass(slots=True)
class SnapshotLookupInfo:
    """Rank 0's answer to a snapshot lookup."""

    hit: int = 0
    # Sparse {position: status} of the candidate nodes that exist.
    statuses: dict[int, int] = field(default_factory=dict)
    ids_checked: int = 0
    latency_us: int = 0
    error: bool = False
    # Probe server only: when it received the request and sent the answer
    # (`time.monotonic()`, comparable across processes on the host).
    srv_recv: float = 0.0
    srv_done: float = 0.0

    def parent_below(self, m: int) -> int:
        return max((p for p, s in self.statuses.items() if p < m and s >= 1), default=0)

    def encode(self) -> bytes:
        d: dict[str, Any] = {
            "hit": self.hit,
            "st": sorted(self.statuses.items()),
            "n": self.ids_checked,
            "us": self.latency_us,
            "err": self.error,
        }
        if self.srv_recv:
            d["rt"] = self.srv_recv
            d["dt"] = self.srv_done
        return json.dumps(d).encode()

    @classmethod
    def decode(cls, payload: bytes) -> "SnapshotLookupInfo":
        d = json.loads(bytes(payload))
        return cls(
            hit=int(d["hit"]),
            statuses={int(p): int(s) for p, s in d["st"]},
            ids_checked=int(d["n"]),
            latency_us=int(d["us"]),
            error=bool(d["err"]),
            srv_recv=float(d.get("rt", 0.0)),
            srv_done=float(d.get("dt", 0.0)),
        )


@dataclass(slots=True)
class ProbeTiming:
    """Times of one arrival probe (`time.monotonic()` seconds; one clock for
    every process on the host). 0 means the step was not reached."""

    submit: float
    start: float = 0.0  # the probe channel's thread picked it up
    sent: float = 0.0
    srv_recv: float = 0.0  # the rank 0 probe server received it
    srv_done: float = 0.0  # ... and answered
    rpc_us: int = -1  # master `snapshot_lookup` time inside the server
    recv: float = 0.0  # the channel received the answer
    done: float = 0.0  # the future completed
    # ok | timeout | rpc_error | dropped, once known.
    outcome: str = ""
    error: str = ""

    def on_done(self, future: Any) -> None:
        self.done = time.monotonic()
        self.outcome, self.error = probe_outcome(future)
        if self.outcome == "ok" or self.error == "master":
            info = future.result()
            self.srv_recv, self.srv_done = info.srv_recv, info.srv_done
            self.rpc_us = info.latency_us

    def format(self, lookup_at: float | None) -> str:
        def ms(a: float, b: float) -> str:
            return f"{(b - a) * 1e3:.2f}" if a and b else "-"

        return (
            f"probe_done_ms={ms(self.submit, self.done)} "
            f"lookup_at_ms={ms(self.submit, lookup_at or 0.0)} "
            f"probe_q_ms={ms(self.submit, self.start)} "
            f"probe_to_srv_ms={ms(self.sent, self.srv_recv)} "
            f"probe_srv_ms={ms(self.srv_recv, self.srv_done)} "
            f"probe_rpc_ms={self.rpc_us / 1e3 if self.rpc_us >= 0 else '-'} "
            f"probe_from_srv_ms={ms(self.srv_done, self.recv)} "
            f"probe_cb_ms={ms(self.recv, self.done)}"
        )


def probe_outcome(future: Any) -> tuple[str, str]:
    """`(outcome, error)` of a finished probe future."""
    if future.cancelled():
        return "rpc_error", "cancelled"
    exc = future.exception()
    if isinstance(exc, TimeoutError):
        return "timeout", ""
    if exc is not None:
        return "rpc_error", type(exc).__name__
    if future.result().error:
        return "rpc_error", "master"
    return "ok", ""


@dataclass(slots=True)
class SnapshotCommitPlan:
    """What rank 0 needs to commit (or clean up) one request's snapshot.

    `kv` lists every non-Mamba block put of the full prefix `[0, m)` as
    `(store_group_id, key_num_tokens)`, the same entries the workers put as
    boundary puts. The delta for a parent at `p` is the entries ending past
    `p`. `state` lists the Mamba state puts at `m`.
    """

    req_id: str
    m: int
    parent_m: int
    status_at_m: int
    kv: list[tuple[int, int]]
    state: list[tuple[int, int]]
    written: list[str] = field(default_factory=list)
    commit: bool = True
    # Wall time the last rank's puts finished (SnapshotPutReport).
    put_done_at: float = 0.0

    def encode(self) -> bytes:
        return json.dumps(
            {
                "pd": self.put_done_at,
                "req": self.req_id,
                "m": self.m,
                "p": self.parent_m,
                "sm": self.status_at_m,
                "kv": self.kv,
                "state": self.state,
                "w": self.written,
                "c": self.commit,
            }
        ).encode()

    @classmethod
    def decode(cls, payload: bytes) -> "SnapshotCommitPlan":
        d = json.loads(bytes(payload))
        return cls(
            req_id=d["req"],
            m=int(d["m"]),
            parent_m=int(d["p"]),
            status_at_m=int(d["sm"]),
            kv=[(int(g), int(n)) for g, n in d["kv"]],
            state=[(int(g), int(n)) for g, n in d["state"]],
            written=list(d["w"]),
            commit=bool(d["c"]),
            put_done_at=float(d.get("pd", 0.0)),
        )


@dataclass(slots=True)
class SnapshotCommitResult:
    # ok | ok_retry | exists | rejected | put_failed | error
    result: str
    reason: str = ""
    parent_m: int = 0
    num_keys: int = 0
    num_state_keys: int = 0
    removed: int = 0
    # Last put done -> commit sent to the master; -1 if unknown.
    put_to_commit_ms: float = -1.0

    @property
    def committed(self) -> bool:
        return self.result in ("ok", "ok_retry", "exists")

    def encode(self) -> bytes:
        return json.dumps(
            [
                self.result,
                self.reason,
                self.parent_m,
                self.num_keys,
                self.num_state_keys,
                self.removed,
                self.put_to_commit_ms,
            ]
        ).encode()

    @classmethod
    def decode(cls, payload: bytes) -> "SnapshotCommitResult":
        r, reason, parent_m, nk, ns, removed, ptc = json.loads(bytes(payload))
        return cls(r, reason, int(parent_m), int(nk), int(ns), int(removed), float(ptc))


# ----------------------------------------------------------------------------
# Rank 0: commit with one re-lookup retry, then cleanup
# ----------------------------------------------------------------------------

KeyExpander = Callable[[int, int, Sequence[bytes]], list[str]]


def _expand(
    entries: Sequence[tuple[int, int]],
    block_hashes: Sequence[bytes],
    expand: KeyExpander,
) -> list[str]:
    keys: list[str] = []
    for group_id, num_tokens in entries:
        keys.extend(expand(group_id, num_tokens, block_hashes))
    return list(dict.fromkeys(keys))


_COMMIT_TAKES_POSITION: dict[type, bool] = {}


def commit_takes_position(store: Any) -> bool:
    """Whether `store.snapshot_commit` accepts `position` (Mooncake builds
    with session-hint support; older ones would reject the keyword)."""
    kind = type(store)
    if kind not in _COMMIT_TAKES_POSITION:
        fn = store.snapshot_commit
        try:
            takes = "position" in inspect.signature(fn).parameters
        except (TypeError, ValueError):  # pybind11 builtins
            takes = "position" in (getattr(fn, "__doc__", None) or "")
        _COMMIT_TAKES_POSITION[kind] = takes
    return _COMMIT_TAKES_POSITION[kind]


def run_snapshot_commit(
    store: Any,
    plan: SnapshotCommitPlan,
    block_hashes: Sequence[bytes],
    hash_block_size: int,
    granularity: int,
    namespace: str,
    expand: KeyExpander,
    layout: SnapshotLayout | None = None,
) -> SnapshotCommitResult:
    """Commit `plan` on the Mooncake master (see `_run_snapshot_commit`),
    timing the last put done -> commit sent."""
    sent_at = time.time()
    result = _run_snapshot_commit(
        store,
        plan,
        block_hashes,
        hash_block_size,
        granularity,
        namespace,
        expand,
        layout,
    )
    if plan.put_done_at > 0:
        result.put_to_commit_ms = round((sent_at - plan.put_done_at) * 1e3, 3)
    return result


def _run_snapshot_commit(
    store: Any,
    plan: SnapshotCommitPlan,
    block_hashes: Sequence[bytes],
    hash_block_size: int,
    granularity: int,
    namespace: str,
    expand: KeyExpander,
    layout: SnapshotLayout | None,
) -> SnapshotCommitResult:
    """Commit `plan` on the Mooncake master.

    On a reject, look the candidates up once more, re-pick the parent (and
    notice a node that appeared at `m`), and retry once. If that fails too, or
    the plan is a cleanup, best-effort remove the keys this request wrote.
    A kv_prefix node lists the checkpoints its delta covers as aliases.
    """
    if layout is None:
        layout = SnapshotLayout(granularity)
    loadable = layout.min_status

    def node_id(pos: int) -> str:
        return matcher.snapshot_id(namespace, block_hashes[pos // hash_block_size - 1])

    sid = node_id(plan.m)
    state_keys = _expand(plan.state, block_hashes, expand)

    def attempt(parent_m: int, status_at_m: int) -> tuple[int, list[str], str]:
        if status_at_m >= loadable:
            return 0, [], ""
        if status_at_m == matcher.SNAP_KV_ONLY:
            # The node exists without state: only the state is attached.
            keys: list[str] = []
            parent = ""
        else:
            keys = _expand(
                [(g, n) for g, n in plan.kv if n > parent_m], block_hashes, expand
            )
            parent = node_id(parent_m) if parent_m > 0 else ""
        # The node's position lets snapshot_match answer a router's session
        # hint (the previous answer's id) with it.
        extra: dict[str, Any] = (
            {"position": plan.m} if commit_takes_position(store) else {}
        )
        if layout.kv_prefix:
            extra["aliases"] = [
                node_id(p)
                for p in matcher.alias_positions(parent_m, plan.m, granularity)
            ]
        rc = int(store.snapshot_commit(sid, parent, keys, state_keys, "", **extra))
        return rc, keys, parent

    result = SnapshotCommitResult("put_failed", "put_failed", plan.parent_m)
    if plan.commit and layout.has_state and not state_keys:
        # The master marks a node with no state keys loadable; a hybrid
        # snapshot without its state must never become one.
        result = SnapshotCommitResult("rejected", "no_state_keys", plan.parent_m)
    elif plan.commit:
        rc, keys, _ = attempt(plan.parent_m, plan.status_at_m)
        if rc == 0:
            return SnapshotCommitResult(
                "exists" if plan.status_at_m >= loadable else "ok",
                "",
                plan.parent_m,
                len(keys),
                len(state_keys),
            )
        first_reason = commit_reason(rc)
        cands = matcher.candidates(
            block_hashes, hash_block_size, granularity, namespace, max_position=plan.m
        )
        try:
            statuses = matcher.lookup_statuses(store, cands)
        except Exception as e:
            logger.warning("Mooncake snapshot re-lookup failed: %s", e)
            statuses = []
        if statuses and min(statuses) >= 0:
            by_pos = matcher.statuses_by_position(cands, statuses)
            status_at_m = by_pos.get(plan.m, 0)
            parent_m = max(
                (p for p, s in by_pos.items() if p < plan.m and s >= 1), default=0
            )
            rc2, keys2, _ = attempt(parent_m, status_at_m)
            if rc2 == 0:
                return SnapshotCommitResult(
                    "exists" if status_at_m >= loadable else "ok_retry",
                    first_reason,
                    parent_m,
                    len(keys2),
                    len(state_keys),
                )
            result = SnapshotCommitResult(
                "rejected", f"{first_reason}+{commit_reason(rc2)}", parent_m
            )
        else:
            result = SnapshotCommitResult(
                "rejected", f"{first_reason}+lookup_error", plan.parent_m
            )

    # Best-effort cleanup of the objects this request wrote itself. The master
    # refuses an ordinary removal of an object some node references, so an
    # object another request committed over in the meantime survives.
    removed = 0
    if plan.written:
        try:
            if hasattr(store, "batch_remove"):
                codes = store.batch_remove(plan.written, False)
                removed = sum(1 for c in codes if c == 0)
            else:
                for key in plan.written:
                    removed += int(store.remove(key) == 0)
        except Exception as e:
            logger.warning("Mooncake snapshot cleanup failed: %s", e)
    result.removed = removed
    return result


# ----------------------------------------------------------------------------
# Scheduler-side per-request record and counters
# ----------------------------------------------------------------------------


@dataclass(slots=True)
class SnapshotRequestRecord:
    req_id: str
    prompt_len: int
    log: bool = False
    sidecar_hit: int | None = None
    sidecar_future: Any = None
    probe: ProbeTiming | None = None
    # ok | timeout | rpc_error | dropped | not_done_at_lookup, at the lookup.
    probe_outcome: str = "-"
    lookup_at: float | None = None
    local_hit: int | None = None
    used_hit: int | None = None
    lookup: SnapshotLookupInfo | None = None
    # The MooncakeLookupResult last counted, so re-polls are not recounted.
    last_lookup: Any = None
    tokens_loaded: int = 0
    load: str = "-"  # - | issued | ok | fail
    save_m: int = 0
    parent_m: int = 0
    save_note: str = "-"
    keys_written: int = 0
    keys_skipped: int = 0
    state_written: int = 0
    commit: str = "-"
    put_to_commit_ms: float = -1.0
    commit_pending: bool = False
    finished: bool = False
    logged: bool = False


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))
    return ordered[idx]


class SnapshotStats:
    """Cumulative snapshot counters, logged every interval."""

    _MAX_SAMPLES = 20000

    def __init__(self) -> None:
        self.counters: dict[str, int] = {}
        self.commit_rejects: dict[str, int] = {}
        self.no_save: dict[str, int] = {}
        self.lookup_us: list[float] = []
        self.ids_per_lookup: list[int] = []
        # Arrival probe phase times (ms), per finished request.
        self.probe_ms: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self.interval_s = float(_env_int(SNAPSHOT_STATS_INTERVAL_ENV, 60))
        self._last_log = time.monotonic()

    def add(self, name: str, value: int = 1) -> None:
        with self._lock:
            self.counters[name] = self.counters.get(name, 0) + value

    def add_reason(self, table: dict[str, int], reason: str) -> None:
        with self._lock:
            table[reason] = table.get(reason, 0) + 1

    def record_lookup(self, info: SnapshotLookupInfo) -> None:
        with self._lock:
            self.counters["lookups"] = self.counters.get("lookups", 0) + 1
            if info.error:
                self.counters["lookup_errors"] = (
                    self.counters.get("lookup_errors", 0) + 1
                )
                return
            if len(self.lookup_us) >= self._MAX_SAMPLES:
                self.lookup_us = self.lookup_us[self._MAX_SAMPLES // 2 :]
                self.ids_per_lookup = self.ids_per_lookup[self._MAX_SAMPLES // 2 :]
            self.lookup_us.append(info.latency_us)
            self.ids_per_lookup.append(info.ids_checked)

    def record_probe(self, t: ProbeTiming, lookup_at: float | None) -> None:
        phases = {
            "done": (t.submit, t.done),
            "queue": (t.submit, t.start),
            "to_srv": (t.sent, t.srv_recv),
            "srv": (t.srv_recv, t.srv_done),
            "from_srv": (t.srv_done, t.recv),
            # How long after the engine's lookup a late probe finished.
            "late": (lookup_at or 0.0, t.done if t.done > (lookup_at or 0) else 0),
        }
        with self._lock:
            for name, (a, b) in phases.items():
                if a and b:
                    self._append(name, (b - a) * 1e3)
            if t.rpc_us >= 0:
                self._append("rpc", t.rpc_us / 1e3)

    def _append(self, name: str, value: float) -> None:
        values = self.probe_ms.setdefault(name, [])
        if len(values) >= self._MAX_SAMPLES:
            del values[: self._MAX_SAMPLES // 2]
        values.append(value)

    def format(self) -> str:
        """One line of cumulative counters.

        `kv_keys_put`/`state_keys_put` and the `skipped_*` counters count
        Mooncake keys summed over all ranks and store shards (one logical
        block is one key per shard); bytes are summed the same way.
        `tokens_loaded` counts tokens of loads that completed without error.
        `sidecar_*` compare the arrival probe's m* with the m* used at
        schedule time (deeper/shallower: the used one is deeper/shallower).
        `probe_errors` = `probe_timeout` + `probe_rpc_error` +
        `probe_not_done_at_lookup` (probe outcome when the engine's own lookup
        result arrived); `probe_*_ms` are the probe's phases (see
        `ProbeTiming.format`).
        """
        with self._lock:
            c = dict(self.counters)
            lat = list(self.lookup_us)
            ids = list(self.ids_per_lookup)
            rejects = dict(self.commit_rejects)
            no_save = dict(self.no_save)
            probe_ms = {k: list(v) for k, v in self.probe_ms.items()}
        g = c.get
        probe_lat = " ".join(
            f"probe_{k}_ms_p50={_percentile(v, 0.5):.2f} "
            f"probe_{k}_ms_p99={_percentile(v, 0.99):.2f} "
            f"probe_{k}_ms_max={max(v):.2f}"
            for k, v in sorted(probe_ms.items())
            if v
        )
        return (
            f"commits_ok={g('commits_ok', 0)} commits_retry_ok="
            f"{g('commits_retry_ok', 0)} commits_exists={g('commits_exists', 0)} "
            f"commits_rejected={g('commits_rejected', 0)} reject_reasons={rejects} "
            f"commit_timeout={g('commit_timeout', 0)} "
            f"commit_errors={g('commit_errors', 0)} "
            f"put_failed={g('put_failed', 0)} cleanup_removes="
            f"{g('cleanup_removes', 0)} snapshots_planned="
            f"{g('snapshots_planned', 0)} no_save={no_save} "
            f"kv_keys_put={g('kv_keys_put', 0)} kv_bytes={g('kv_bytes', 0)} "
            f"state_keys_put={g('state_keys_put', 0)} "
            f"state_bytes={g('state_bytes', 0)} "
            f"skipped_kv={g('skipped_kv', 0)} "
            f"skipped_state={g('skipped_state', 0)} "
            f"lookups={g('lookups', 0)} lookup_errors={g('lookup_errors', 0)} "
            f"ids_per_lookup_mean={sum(ids) / len(ids) if ids else 0:.1f} "
            f"ids_per_lookup_max={max(ids, default=0)} "
            f"lookup_p50_ms={_percentile(lat, 0.5) / 1e3:.3f} "
            f"lookup_p99_ms={_percentile(lat, 0.99) / 1e3:.3f} "
            f"loads={g('loads', 0)} load_failures={g('load_failures', 0)} "
            f"tokens_load_issued={g('tokens_load_issued', 0)} "
            f"tokens_loaded={g('tokens_loaded', 0)} "
            f"probes={g('probes', 0)} probe_dropped={g('probe_dropped', 0)} "
            f"probe_errors={g('probe_errors', 0)} "
            f"probe_ok={g('probe_ok', 0)} probe_timeout={g('probe_timeout', 0)} "
            f"probe_rpc_error={g('probe_rpc_error', 0)} "
            f"probe_not_done_at_lookup={g('probe_not_done_at_lookup', 0)} "
            f"probe_submit_error={g('probe_submit_error', 0)} "
            f"sidecar_match={g('sidecar_match', 0)} "
            f"sidecar_mismatch={g('sidecar_mismatch', 0)} "
            f"sidecar_used_deeper={g('sidecar_used_deeper', 0)} "
            f"sidecar_used_shallower={g('sidecar_used_shallower', 0)}"
            + (f" {probe_lat}" if probe_lat else "")
        )

    def maybe_log(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_log < self.interval_s:
            return
        self._last_log = now
        logger.info("Mooncake snapshot stats: %s", self.format())


def format_request_record(rec: SnapshotRequestRecord) -> str:
    return (
        f"req={rec.req_id} prompt_len={rec.prompt_len} "
        f"sidecar_m*={rec.sidecar_hit if rec.sidecar_hit is not None else '-'} "
        f"v={rec.local_hit if rec.local_hit is not None else '-'} "
        f"used_m*={rec.used_hit if rec.used_hit is not None else '-'} "
        f"tokens_loaded={rec.tokens_loaded} load={rec.load} "
        f"save_m={rec.save_m} parent_m={rec.parent_m} save={rec.save_note} "
        f"keys_written={rec.keys_written} keys_skipped={rec.keys_skipped} "
        f"state_written={rec.state_written} commit={rec.commit} "
        f"put_to_commit_ms={rec.put_to_commit_ms:g}"
        + (
            f" probe={rec.probe_outcome} probe_final={rec.probe.outcome or '-'}"
            f"{'/' + rec.probe.error if rec.probe.error else ''} "
            f"{rec.probe.format(rec.lookup_at)}"
            if rec.probe is not None
            else ""
        )
    )
