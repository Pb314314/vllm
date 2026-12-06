# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An engine's side of the session cache, wired in one place.

The engine matches nothing: its snapshot index records what the store saved
and checks the candidates each request brings. With a maintainer address
(VLLM_SNAPSHOT_MAINTAINER), the store's events are also published to it."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from vllm.v1.session.index import SnapshotIndex

if TYPE_CHECKING:
    from vllm.v1.core.session_kv_cache_manager import SessionKVCacheManager
    from vllm.v1.session.maintainer import EventPublisher


def _timed(fn: Callable, key: str, profile: dict, enabled: bool) -> Callable:
    """`fn`, adding its time to `profile[key]` (ms) when timing is enabled."""
    if not enabled:
        return fn

    def timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            profile[key] += 1e3 * (time.perf_counter() - start)

    return timed


def connect_engine(
    store: SessionKVCacheManager,
    scheduler: Any,
    wake: Callable[[], None] | None = None,
) -> tuple[SnapshotIndex, EventPublisher | None]:
    """Connect a new snapshot index (and, given a maintainer address, an
    event publisher) to the store. `wake` makes an idle engine take a step,
    so a maintainer that asks for a resync gets the dump at once."""
    timing = os.environ.get("VLLM_SESSION_TIMING") == "1"
    profile = store._step_profile
    index = SnapshotIndex()
    store.connect(
        _timed(index.apply, "index_apply_ms", profile, timing), index.state_at
    )
    address = os.environ.get("VLLM_SNAPSHOT_MAINTAINER")
    if not address:
        return index, None
    from vllm.v1.session.maintainer import EventPublisher, scheduler_load

    publisher = EventPublisher(
        address,
        os.environ.get("VLLM_SNAPSHOT_INSTANCE", ""),
        store.resume_alignment,
        store.draft_lookahead,
        dump=index.dump,
        base=index.base,
        load=scheduler_load(scheduler),
        query_address=os.environ.get("VLLM_SNAPSHOT_MAINTAINER_QUERIES"),
    )
    store.connect(_timed(publisher, "publish_ms", profile, timing))
    index.stream = publisher.stream
    if wake is not None:
        publisher.wake = wake
    return index, publisher
