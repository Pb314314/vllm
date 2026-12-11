# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A router's view of which instances hold which prefix snapshots.

Engines are the authority on what their HBM holds; this is an approximate view
built from the router's own dispatches and the snapshot reports that come
back. A wrong view only makes routing worse: the engine verifies every hint
against the request's own tokens before it reuses anything.
"""

import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, get_args

from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import BlockHash, hash_block_tokens
from vllm.v1.core.prefix_snapshot import (
    SnapshotLayout,
    snapshot_candidates,
    snapshot_id,
)

InstanceRole = Literal["both", "prefill", "decode"]


def prompt_block_hashes(
    token_ids: Sequence[int],
    layout: SnapshotLayout,
    *,
    cache_salt: str | None = None,
    lora: tuple[str, str] | None = None,
) -> list[BlockHash]:
    """The prompt block hashes an engine with this layout computes.

    Covers `cache_salt` and LoRA adapters; prompts with multimodal inputs or
    prompt embeddings hash differently and are not supported.

    Args:
        token_ids: The prompt as the engine tokenizes it.
        layout: The engine's snapshot layout.
        cache_salt: The request's `cache_salt`.
        lora: The LoRA adapter's `(name, path)` as the engine loaded it.

    Returns:
        One hash per full block of `layout.hash_block_size` tokens.

    """
    hash_fn = get_hash_fn_by_name(layout.hash_algo)
    block_size, lookahead = layout.hash_block_size, layout.lookahead
    lora_keys: list[Any] = [("lora", *lora)] if lora else []
    hashes: list[BlockHash] = []
    parent = BlockHash(layout.none_hash)
    for start in range(0, len(token_ids) - lookahead - block_size + 1, block_size):
        end = start + block_size
        keys = lora_keys + (
            [("cache_salt", cache_salt)] if start == 0 and cache_salt else []
        )
        extra_keys: tuple[Any, ...] | None = tuple(keys) if keys else None
        if lookahead:
            extra_keys = (extra_keys, *token_ids[end : end + lookahead])
        parent = hash_block_tokens(hash_fn, parent, token_ids[start:end], extra_keys)
        hashes.append(parent)
    return hashes


@dataclass(slots=True)
class _Snapshot:
    position: int
    # The id one grid step shallower of the same prompt, `""` if none or
    # not known.
    parent: str
    # Instance -> when it was last recorded as holding the snapshot.
    holders: dict[str, float]
    # When the snapshot was last added or recorded.
    last_used: float


class DispatchTable:
    """Snapshot id -> the instances believed to hold it, for every session and
    instance a router serves.

    `add_chain` adds a prompt's snapshots at every grid position, each linked
    to the one a grid step shallower (its parent). `record` marks a snapshot
    and its ancestors as held by an instance, so a prefix shared by several
    prompts (e.g. a system prompt) is found on every instance that served one
    of them. Recording never replaces other ids, so requests that fork from a
    common prefix still find their common ancestors. Ids leave only by LRU or
    TTL; an ancestor is always more recently used than its descendants, so a
    prefix is evicted from its end.

    Args:
        max_snapshots: Ids kept; the least recently used go first.
        ttl: Seconds after which an instance no longer counts as holding a
            snapshot it was last recorded with, and an unused id is evicted.
        clock: Time source in seconds.

    """

    def __init__(
        self,
        max_snapshots: int = 100_000,
        ttl: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_snapshots = max_snapshots
        self.ttl = ttl
        self._clock = clock
        self._snapshots: OrderedDict[str, _Snapshot] = OrderedDict()
        self._ids_by_instance: dict[str, set[str]] = {}

    def __len__(self) -> int:
        return len(self._snapshots)

    def __contains__(self, snapshot_id: str) -> bool:
        return snapshot_id in self._snapshots

    def get(self, snapshot_id: str) -> tuple[int, str] | None:
        """`(position, parent id)` of a known snapshot, None if not known."""
        entry = self._snapshots.get(snapshot_id)
        return None if entry is None else (entry.position, entry.parent)

    def add_chain(self, chain: Sequence[tuple[int, str]]) -> None:
        """Add the snapshots of one prompt, without holders.

        Args:
            chain: `(position, snapshot id)` at positions `g, 2g, ..., m`.

        """
        now = self._clock()
        # Deepest first, so that ancestors end up the most recently used.
        for i in range(len(chain) - 1, -1, -1):
            position, sid = chain[i]
            entry = self._snapshots.pop(sid, None) or _Snapshot(position, "", {}, now)
            entry.position, entry.parent = position, chain[i - 1][1] if i else ""
            entry.last_used = now
            self._snapshots[sid] = entry
        self._evict(now)

    def record(self, snapshot_id: str, position: int, instance: str) -> None:
        """Record that `instance` holds the snapshot `snapshot_id` at
        `position` and every known ancestor of it."""
        now = self._clock()
        if snapshot_id not in self._snapshots:
            self._snapshots[snapshot_id] = _Snapshot(position, "", {}, now)
        ids = self._ids_by_instance.setdefault(instance, set())
        sid = snapshot_id
        while (entry := self._snapshots.get(sid)) is not None:
            entry.holders[instance] = entry.last_used = now
            self._snapshots.move_to_end(sid)
            ids.add(sid)
            sid = entry.parent
        self._evict(now)

    def forget(self, snapshot_id: str, instance: str, above: int = 0) -> None:
        """Record that `instance` does not hold `snapshot_id`, nor its
        ancestors deeper than `above`."""
        sid = snapshot_id
        while (entry := self._snapshots.get(sid)) is not None and (
            entry.position > above
        ):
            if entry.holders.pop(instance, None) is not None:
                self._ids_by_instance[instance].discard(sid)
            sid = entry.parent

    def drop_instance(self, instance: str) -> None:
        """Forget everything `instance` holds, e.g. after its epoch changed."""
        for sid in self._ids_by_instance.pop(instance, ()):
            del self._snapshots[sid].holders[instance]

    def _evict(self, now: float) -> None:
        while self._snapshots:
            oldest_id, oldest = next(iter(self._snapshots.items()))
            if (
                len(self._snapshots) <= self.max_snapshots
                and now - oldest.last_used <= self.ttl
            ):
                break
            self._snapshots.popitem(last=False)
            for holder in oldest.holders:
                self._ids_by_instance[holder].discard(oldest_id)

    def match(
        self, candidates: Sequence[tuple[int, str]]
    ) -> dict[str, tuple[int, str]]:
        """The deepest candidate each instance holds.

        Args:
            candidates: `(position, snapshot id)` of a request, from
                `snapshot_candidates`, in any order.

        Returns:
            Instance -> `(position, snapshot id)` for every instance that
            holds at least one candidate.

        """
        now = self._clock()
        hits: dict[str, tuple[int, str]] = {}
        for position, sid in candidates:
            entry = self._snapshots.get(sid)
            if entry is None:
                continue
            for instance, seen in entry.holders.items():
                if now - seen <= self.ttl and position > hits.get(instance, (0,))[0]:
                    hits[instance] = (position, sid)
        return hits


@dataclass(frozen=True, slots=True)
class ScoreConfig:
    """Weights of `score`, in prefill-token equivalents.

    The defaults are unmeasured placeholders: affinity first, a little cheaper
    to load from the remote store than to prefill, and a token already booked
    on an instance delays a request as much as one of its own. Calibrate them
    by replaying traces.
    """

    # Per prompt token neither the instance's HBM nor the remote store holds.
    prefill_cost: float = 1.0
    # Per prompt token the instance loads from the remote store.
    remote_load_cost: float = 0.1
    # Per token of load booked on the instance.
    queue_cost: float = 1.0


def score(n: int, m_hbm: int, m_remote: int, load: float, config: ScoreConfig) -> float:
    """The cost of sending a request of `n` prompt tokens to an instance;
    lower is better.

    Args:
        n: Prompt tokens.
        m_hbm: Tokens the instance's HBM holds.
        m_remote: Tokens the remote store holds for the instance's layout.
        load: Tokens booked on the instance.
        config: The weights.

    """
    uncached = n - max(m_hbm, m_remote)
    return (
        config.prefill_cost * uncached
        + config.remote_load_cost * max(m_remote - m_hbm, 0)
        + config.queue_cost * load
    )


@dataclass(slots=True)
class SnapshotInstance:
    """An engine the router sends requests to."""

    # Base URL, e.g. "http://10.0.0.1:8000"; also the instance's name.
    url: str
    role: InstanceRole = "both"
    # From `GET /snapshot/layout`; None if the engine has no snapshots.
    layout: SnapshotLayout | None = None
    epoch: int | None = None
    # Tokens booked on the instance by its router; the router keeps it.
    load: float = 0.0


@dataclass(frozen=True, slots=True)
class InstanceAdvice:
    """What sending a request to one instance would cost and carry."""

    instance: str
    m_hbm: int
    m_remote: int
    cost: float
    # `kv_transfer_params["snapshot_hint"]` for the request, None if the
    # instance has no snapshots.
    hint: dict[str, int] | None
    # `(position, snapshot id)` the request is expected to leave behind:
    # the prompt's last snapshot position, `(0, "")` if none or not known
    # before the request runs.
    dispatch: tuple[int, str]


class RemoteMatcher(Protocol):
    """Read-only lookups in a remote snapshot store (e.g. Mooncake)."""

    async def match(
        self,
        layout: SnapshotLayout,
        block_hashes: Sequence[BlockHash],
        num_tokens: int,
        hint_position: int,
    ) -> tuple[int, str] | None:
        """The deepest stored `(position, snapshot id)` of a prompt, or None
        if unknown."""
        ...


@dataclass
class SnapshotDispatcher:
    """The state of every instance under a router and the dispatch table
    over them.

    Usage per request: `advise`, send the request with the chosen instance's
    `hint` in `kv_transfer_params["snapshot_hint"]`, `record_dispatch`, then
    `record_response` with the response's `kv_transfer_params["snapshot"]`.
    """

    table: DispatchTable = field(default_factory=DispatchTable)
    score_config: ScoreConfig = field(default_factory=ScoreConfig)
    remote: RemoteMatcher | None = None
    instances: dict[str, SnapshotInstance] = field(default_factory=dict)

    def set_instance(
        self,
        url: str,
        *,
        role: InstanceRole | None = None,
        layout: Mapping[str, Any] | None = None,
    ) -> SnapshotInstance:
        """Add an instance or update it.

        Args:
            url: The instance's base URL.
            role: Its role; kept if None (new instances: `"both"`).
            layout: A `GET /snapshot/layout` body; kept if None. A new epoch
                or namespace drops what the table holds for the instance.

        Raises:
            ValueError: If `role` is not an `InstanceRole`.

        """
        if role is not None and role not in get_args(InstanceRole):
            raise ValueError(f"Unknown instance role {role!r}")
        instance = self.instances.setdefault(url, SnapshotInstance(url))
        if role is not None:
            instance.role = role
        if layout is not None:
            new_layout, epoch = SnapshotLayout.from_json(layout)
            if epoch != instance.epoch or new_layout != instance.layout:
                self.table.drop_instance(url)
            instance.layout, instance.epoch = new_layout, epoch
        return instance

    def remove_instance(self, url: str) -> None:
        self.instances.pop(url, None)
        self.table.drop_instance(url)

    def least_loaded(self, role: InstanceRole) -> SnapshotInstance | None:
        """The least loaded instance of `role`, e.g. a decode instance."""
        instances = [i for i in self.instances.values() if i.role == role]
        return min(instances, key=lambda i: i.load, default=None)

    async def advise(
        self,
        token_ids: Sequence[int],
        *,
        cache_salt: str | None = None,
        lora: tuple[str, str] | None = None,
        instances: Sequence[str] | None = None,
    ) -> list[InstanceAdvice]:
        """Score the instances that can prefill a prompt, cheapest first.

        With a `kv_prefix` layout, also adds the prompt's snapshots to the
        table (`DispatchTable.add_chain`), so that recording the dispatch or
        the report marks every shallower snapshot as held too.

        Args:
            token_ids: The prompt as the engines tokenize it.
            cache_salt: The request's `cache_salt`.
            lora: The LoRA adapter's `(name, path)`.
            instances: URLs to choose from; every `"both"` and `"prefill"`
                instance if None.

        """
        n = len(token_ids)
        urls = list(self.instances) if instances is None else instances
        chosen = [
            self.instances[url]
            for url in urls
            if self.instances[url].role in ("both", "prefill")
        ]
        hits: dict[str, tuple[int, str]] = {}
        remote: dict[str, tuple[int, str]] = {}
        dispatches: dict[str, tuple[int, str]] = {}
        for layout in {i.layout for i in chosen if i.layout is not None}:
            block_hashes = prompt_block_hashes(
                token_ids, layout, cache_salt=cache_salt, lora=lora
            )
            candidates = snapshot_candidates(block_hashes, n, layout)
            matched = self.table.match(candidates)
            g = layout.granularity
            position = len(block_hashes) * layout.hash_block_size // g * g
            # What the request leaves behind: the last candidate, or a grid
            # step deeper if the prompt ends on the grid.
            chain = candidates
            if not candidates or candidates[-1][0] != position:
                sid = snapshot_id(
                    layout.namespace, block_hashes, position, layout.hash_block_size
                )
                chain = [*candidates, (position, sid)]
            dispatches[layout.namespace] = chain[-1]
            if layout.resume == "state" and layout.lookahead == 1 and n % g == 0:
                # The engine saves the state at n, not a grid step earlier,
                # and its id needs the first generated token: only the report
                # can name it.
                dispatches[layout.namespace] = (0, "")
            # A KV prefix resumes at every grid position up to its end. A
            # state resumes only where the engine saved one, which a router
            # learns only from dispatches and reports.
            if layout.resume == "kv_prefix" and position > 0:
                self.table.add_chain(chain)
            # An instance may still be recorded with ids of a layout it had
            # before (reports that were in flight across a change).
            layout_hits = {
                i.url: matched[i.url]
                for i in chosen
                if i.layout == layout and i.url in matched
            }
            hits.update(layout_hits)
            if self.remote is not None:
                hint = max((m for m, _ in layout_hits.values()), default=0)
                remote_hit = await self.remote.match(layout, block_hashes, n, hint)
                if remote_hit is not None:
                    remote[layout.namespace] = remote_hit
        advice = []
        for instance in chosen:
            layout = instance.layout
            m_hbm = hits.get(instance.url, (0,))[0]
            m_remote = 0 if layout is None else remote.get(layout.namespace, (0,))[0]
            hint: dict[str, int] | None = None
            dispatch = (0, "")
            if layout is not None:
                # The engine probes the hint in HBM and passes it on to the
                # remote store, so hint the deeper of the two.
                hint = {"position": max(m_hbm, m_remote)}
                if instance.epoch is not None:
                    hint["epoch"] = instance.epoch
                dispatch = dispatches[layout.namespace]
            advice.append(
                InstanceAdvice(
                    instance=instance.url,
                    m_hbm=m_hbm,
                    m_remote=m_remote,
                    cost=score(n, m_hbm, m_remote, instance.load, self.score_config),
                    hint=hint,
                    dispatch=dispatch,
                )
            )
        advice.sort(key=lambda a: a.cost)
        return advice

    def record_dispatch(self, instance: str, position: int, snapshot_id: str) -> None:
        """Record that a request expected to leave `snapshot_id` behind was
        sent to `instance` (`InstanceAdvice.dispatch`)."""
        if position > 0:
            self.table.record(snapshot_id, position, instance)

    def record_response(
        self,
        instance: str,
        report: Mapping[str, Any],
        *,
        dispatch: tuple[int, str] = (0, ""),
    ) -> bool:
        """Record a response's `kv_transfer_params["snapshot"]`.

        Args:
            instance: The instance that prefilled the request.
            report: The snapshot report.
            dispatch: `InstanceAdvice.dispatch` of the request; it and its
                ancestors deeper than the reported `deepest` are dropped.

        Returns:
            Whether the instance's epoch changed, so its layout may have too:
            fetch `GET /snapshot/layout` again.

        """
        state = self.instances[instance]
        changed = report["epoch"] != state.epoch
        if changed:
            self.table.drop_instance(instance)
            state.epoch = report["epoch"]
        deepest = report["deepest"]
        if deepest["position"] > 0:
            self.table.record(deepest["snapshot_id"], deepest["position"], instance)
        if dispatch[0] > deepest["position"]:
            self.table.forget(dispatch[1], instance, above=deepest["position"])
        return changed
