# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Router-side prefix snapshot routing: which instance holds which snapshot,
what sending a request there costs, and the hint to send with it. See
`docs/features/prefix_snapshot_router.md`."""

from vllm.distributed.prefix_snapshot_router.dispatcher import (
    DispatchTable,
    InstanceAdvice,
    InstanceRole,
    RemoteMatcher,
    ScoreConfig,
    SnapshotDispatcher,
    SnapshotInstance,
    prompt_block_hashes,
    score,
)
from vllm.distributed.prefix_snapshot_router.mooncake import MooncakeSnapshotMatcher

__all__ = [
    "DispatchTable",
    "InstanceAdvice",
    "InstanceRole",
    "MooncakeSnapshotMatcher",
    "RemoteMatcher",
    "ScoreConfig",
    "SnapshotDispatcher",
    "SnapshotInstance",
    "prompt_block_hashes",
    "score",
]
