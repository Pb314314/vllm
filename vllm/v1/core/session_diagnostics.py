# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Counters, logs and state inspection for the session KV cache. Part of
`SessionKVCacheManager`; nothing here changes what is cached."""

from __future__ import annotations

import time
from collections import Counter
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.session.protocol import NodeId, SessionBinding

if TYPE_CHECKING:
    from vllm.v1.core.session_snapshot import Snapshot
    from vllm.v1.request import Request

logger = init_logger("vllm.v1.core.session_kv_cache_manager")


# Seconds between recomputing usage and session pressure, which scan every
# held block.
_STATS_INTERVAL_S = 5.0


class SessionDiagnostics:
    """Diagnostic methods of `SessionKVCacheManager`."""

    def _note_resume_gap(
        self,
        request: Request,
        binding: SessionBinding,
        pending: tuple[str, Snapshot, int] | None,
    ) -> None:
        """Diagnostics: tokens a new request matches past where it resumes
        (recomputed although cached content matched), by size and by the kind
        of state it resumed from."""
        matched = min(binding.match_length, request.num_prompt_tokens - 1)
        resumed = pending[2] if pending is not None else 0
        gap = max(0, matched - resumed)
        kind = (
            (pending[1].kind or "other")
            if pending is not None
            else "none"
        )
        bucket = next(
            (f"<{b}" for b in (1, 256, 1024, 4096, 16384) if gap < b), ">=16384"
        )
        counts = self._debug_counts
        for key, n in (
            (f"gap_{bucket}", 1),
            ("gap_tokens", gap),
            ("matched_tokens", matched),
            (f"resumed_{kind}", 1),
            (f"gap_tokens_{kind}", gap),
        ):
            counts[key] = counts.get(key, 0) + n

    def _count(self, key: str) -> None:
        self._debug_counts[key] = self._debug_counts.get(key, 0) + 1

    def _seal_fallback(self, kind: str, not_published: bool) -> None:
        reason = "not_published" if not_published else self._seal_failure
        # Memory pressure and whole-group alignment are capacity and format
        # limits, not lost states.
        self._fallback(
            f"{kind}_{reason}", expected=reason in ("no_free_blocks", "unaligned")
        )

    def _fallback(self, reason: str, expected: bool = False) -> None:
        """A state the store meant to save could not be saved: a request will
        recompute more than it should. Counted in the session stats, logged
        once per reason, and an error under VLLM_SESSION_STRICT=1 unless it is
        a known limitation (`expected`)."""
        key = f"fallback_{reason}"
        self._count(key)
        if self._debug_counts[key] == 1:
            (logger.info if expected else logger.warning)(
                "Session KV cache could not save a state (%s); requests recompute "
                "instead. Counted in the session stats.",
                reason,
            )
        if self._strict and not expected:
            raise RuntimeError(f"Session KV cache fallback: {reason}")

    def _log_occupancy(self) -> None:
        """Where the block pool goes (debug knob VLLM_SESSION_OCCUPANCY_S)."""
        self._refresh_stats()
        logger.info(
            "Session KV occupancy: free %d, idle states only %d, running %d, "
            "requests %d, nodes %d, %s",
            self.block_pool.get_num_free_blocks(),
            self._idle_blocks,
            self.block_pool.num_gpu_blocks
            - 1
            - self.block_pool.get_num_free_blocks()
            - self._idle_blocks,
            len(next(iter(self.coordinator.single_type_managers)).req_to_blocks),
            len(self.nodes),
            self._debug_counts
            | (
                {f"host_{k}": v for k, v in self.host.stats.items()}
                | {"host_nodes": len(self.host.offloaded)}
                if self.host is not None
                else {}
            ),
        )
        logger.info(
            "Session KV pressure: %s",
            {k: round(v, 3) for k, v in self._pressure.items()},
        )
        logger.info("Session KV idle composition: %s", self._idle_composition())
        steps = self._step_profile.pop("steps", 0)
        if steps:
            logger.info(
                "Session KV steps: %d; per step %s",
                steps,
                {k: round(v / steps, 2) for k, v in sorted(self._step_profile.items())},
            )
        self._step_profile.clear()

    def _idle_composition(self) -> dict[str, int]:
        """Diagnostics: blocks only idle states hold, recurrent-state pages vs
        attention blocks, and idle nodes by kind."""
        managers = self.coordinator.single_type_managers
        blocks = self.block_pool.blocks
        seen: set[int] = set()
        out: Counter[str] = Counter()
        running = {node.node_id for node in self._owned()}
        for node in self.nodes.values():
            kind = node.kind or "other"
            if node.node_id not in running:
                out[f"nodes_{kind}"] += 1
            for manager, group in zip(managers, node.blocks):
                state = self._stateful(manager) or self._is_ring(manager)
                for b in group:
                    if (
                        b.is_null
                        or b.block_id in seen
                        or self._held[b.block_id] != blocks[b.block_id].ref_cnt
                    ):
                        continue
                    seen.add(b.block_id)
                    out["idle_state_pages" if state else "idle_attn_blocks"] += 1
                    out[f"idle_blocks_{kind}"] += 1
        return dict(out)

    def _refresh_stats(self) -> None:
        """One pass over the held blocks and the recently used nodes, for
        usage and session pressure."""
        self._stats_at = time.monotonic()
        blocks = self.block_pool.blocks
        self._idle_blocks = sum(
            held == blocks[block_id].ref_cnt for block_id, held in self._held.items()
        )
        live_states = len(self.nodes)
        total = self.block_pool.num_gpu_blocks - 1
        used = total - self.block_pool.get_num_free_blocks() - self._idle_blocks
        self._usage = max(0.0, used / total) if total > 0 else 0.0
        outcomes = self._resume_outcomes
        self._pressure = {
            "live_states": live_states,
            "idle_states": self._idle_blocks / total if total > 0 else 0.0,
            "lost_state_rate": (
                outcomes[True] / outcomes.total() if outcomes.total() else 0.0
            ),
        }

    def session_pressure(self) -> dict[str, float]:
        """What an agentic or RL client can steer concurrency by: idle states
        used within the learned inactivity horizon (all of them until one is
        learned), the share of the pool idle states hold (running requests'
        share is the KV cache usage), and the share of recent session turns
        that came back to an evicted state (refreshed every few seconds)."""
        if time.monotonic() - self._stats_at >= _STATS_INTERVAL_S:
            self._refresh_stats()
        return self._pressure

    @property
    def usage(self) -> float:
        """Share of the pool running requests hold. Blocks only idle states
        hold count as free, as prefix caching counts its cached blocks: they
        go to whatever needs them (refreshed every few seconds: counting
        scans every held block)."""
        if time.monotonic() - self._stats_at >= _STATS_INTERVAL_S:
            self._refresh_stats()
        return self._usage

    def snapshot_state(self, node_id: NodeId) -> str:
        """The lifecycle state of a snapshot, from the store's tables (see
        docs/design/session_kv_cache.md): writing, prompt_end (a running
        request's prompt-end state), attached (a running request resumed it),
        reserved (a queued request will), superseded (demoted, unused since),
        idle, offloaded (only on the host tier) or gone."""
        if node_id not in self.nodes:
            if self.host is not None and node_id in self.host.offloaded:
                return "offloaded"
            return "gone"
        requests = self.requests.values()
        if any(r.own is not None and r.own.node_id == node_id for r in requests):
            return "writing"
        if any(r.prompt_end == node_id for r in requests):
            return "prompt_end"
        if any(r.resumed and r.resumed[0].node_id == node_id for r in requests):
            return "attached"
        if any(r.waiting == node_id for r in requests):
            return "reserved"
        if self.nodes[node_id].demoted:
            return "superseded"
        return "idle"

    def session_stats(self) -> dict[str, int]:
        held = {b.block_id for n in self.nodes.values() for g in n.blocks for b in g}
        return {
            "nodes": len(self.nodes),
            "node_blocks": len(held),
            "attached_requests": self.num_attached_requests,
            "attached_tokens": self.num_attached_tokens,
            "stale_bindings": self.num_stale_bindings,
            "evicted_blocks": self.num_evicted_blocks,
            **(
                {f"host_{k}": v for k, v in self.host.stats.items()}
                | {"host_nodes": len(self.host.offloaded)}
                if self.host is not None
                else {}
            ),
            **self._debug_counts,
        }
