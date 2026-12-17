# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The resumable snapshot keys an engine reports to routers
(`GET /inference/v1/snapshot/keys`).

A key is the block hash that ends at a snapshot position (see
`vllm.v1.core.prefix_snapshot`). The prefix cache adds a key when a request
can resume there and removes it when a request no longer can: the snapshot is
evicted, or only part of what a resume needs is kept (e.g. the KV of a hybrid
model's prefix without its state). A router keeps the version it last got and
asks for the changes after it.
"""

import time
from collections import deque
from typing import Any

from vllm.v1.core.kv_cache_utils import BlockHash


class SnapshotKeys:
    """The set of resumable snapshot keys, with a bounded log of its changes."""

    def __init__(self, max_changes: int):
        self._keys: dict[BlockHash, None] = {}
        # One version per change, starting at the wall clock in microseconds:
        # a version from before a restart is then below `_floor` (unless the
        # earlier process changed keys faster than once per microsecond), so a
        # router that kept it gets the full set.
        self.version = time.time_ns() // 1000
        # Every change after this version is in `_changes`.
        self._floor = self.version
        self._changes: deque[tuple[int, bool, BlockHash]] = deque(maxlen=max_changes)

    def add(self, key: BlockHash) -> None:
        if key in self._keys:
            return
        self._keys[key] = None
        self._log(True, key)

    def remove(self, key: BlockHash) -> None:
        if key not in self._keys:
            return
        del self._keys[key]
        self._log(False, key)

    def clear(self) -> None:
        """Drop every key, e.g. on a prefix cache reset. Every router resyncs
        to the empty set."""
        self._keys.clear()
        self._changes.clear()
        self.version += 1
        self._floor = self.version

    def _log(self, added: bool, key: BlockHash) -> None:
        if len(self._changes) == self._changes.maxlen:
            self._floor = self._changes[0][0]
        self.version += 1
        self._changes.append((self.version, added, key))

    def since(self, version: int) -> dict[str, Any]:
        """The keys (hex) added and removed after `version`, or the whole set
        (`full`) if `version` is negative or outside the change log."""
        if not self._floor <= version <= self.version:
            return {
                "version": self.version,
                "full": True,
                "added": [key.hex() for key in self._keys],
                "removed": [],
            }
        last: dict[BlockHash, bool] = {}
        for changed, added, key in reversed(self._changes):
            if changed <= version:
                break
            last.setdefault(key, added)
        return {
            "version": self.version,
            "full": False,
            "added": [key.hex() for key, added in last.items() if added],
            "removed": [key.hex() for key, added in last.items() if not added],
        }
