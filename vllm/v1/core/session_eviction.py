# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eviction for the session KV cache: which idle snapshots go when the
pool runs short, and how one goes (trimmed, offloaded to the host tier, or
removed whole). Part of `SessionKVCacheManager`."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.session.protocol import NodeId, NodeTruncated

if TYPE_CHECKING:
    from vllm.v1.core.session_snapshot import Snapshot


class SessionEviction:
    """Eviction methods of `SessionKVCacheManager` (LRU over `nodes`, least
    recently used first; superseded snapshots are demoted to the head)."""

    def _touch(self, node_id: NodeId) -> None:
        self.nodes.move_to_end(node_id)
        self.nodes[node_id].last_used = self._clock()
        if self.host is not None:
            self.host.touch(node_id)

    def _ensure_free_blocks(self, num_blocks: int) -> bool:
        """Evict idle states only if that makes room for `num_blocks`."""
        deficit = num_blocks - self.block_pool.get_num_free_blocks()
        if deficit <= 0:
            return True
        if self._num_reclaimable_blocks(deficit) < deficit and not (
            self._cut_pending_tail()
            and self._num_reclaimable_blocks(
                deficit := num_blocks - self.block_pool.get_num_free_blocks()
            )
            >= deficit
        ):
            return deficit <= 0
        while (
            deficit := num_blocks - self.block_pool.get_num_free_blocks()
        ) > 0 and self._evict(deficit):
            pass
        return deficit <= 0

    def _cut_pending_tail(self) -> bool:
        """Last resort when nothing else frees enough: the state the request
        being allocated resumes from is kept for it, but only up to where it
        resumes -- past that, its blocks are of no use to this request, and
        keeping them could leave it waiting forever (state + request larger
        than the pool)."""
        if self._pending is None:
            return False
        _, node, length = self._pending
        if (
            node.commit_points is not None
            or node.node_id not in self.nodes
            or any(node is own for own in self._owned())
            or node.end <= length
        ):
            return False
        self._count("pending_tail_cut")
        self._cut(node, length)
        return True

    def _protected(self) -> set[NodeId]:
        """Nodes eviction must keep: the attach being allocated, whose blocks
        the request does not hold yet, and the nodes running requests write."""
        protected = {node.node_id for node in self._owned()}
        # A running request's prompt-end state: its session's next turn may
        # resume only from there.
        protected.update(self._prompt_end_states())
        if self._pending is not None:
            protected.add(self._pending[1].node_id)
        return protected

    def _num_reclaimable_blocks(self, limit: int) -> int:
        """Count blocks repeated eviction can free, stopping at `limit`: every
        block only idle nodes reference, outside the nodes eviction keeps.
        Least recently used nodes first, which eviction takes first and which
        are mostly idle, so the count usually stops after a few nodes."""
        protected = self._protected()
        # Running requests hold their own nodes' blocks (ref_cnt > held), so
        # only the other protected nodes need listing: prompt-end copies and
        # the attach being allocated.
        own = {node.node_id for node in self._owned()}
        attaching = {
            b.block_id
            for node_id in protected - own
            if node_id in self.nodes
            for group in self.nodes[node_id].blocks
            for b in group
        }
        blocks = self.block_pool.blocks
        counted: set[int] = set()
        for node in self.nodes.values():
            if node.node_id in protected:
                continue
            for group in node.blocks:
                for b in group:
                    if (
                        not b.is_null
                        and b.block_id not in attaching
                        and self._held[b.block_id] == blocks[b.block_id].ref_cnt
                    ):
                        counted.add(b.block_id)
            if len(counted) >= limit:
                break
        return len(counted)

    def _evict(self, num_blocks: int) -> bool:
        """Free blocks of the least recently used idle node: its exclusive tail,
        like prefix caching's block LRU, in attention-only models with one KV
        cache group; the whole node otherwise. States queued requests will
        resume from go last, those queued latest first."""
        protected = self._protected()
        waiting = self._queued_states()
        if waiting:
            if self._evict_from(self.nodes.values(), protected | set(waiting), num_blocks):
                return True
            queued = dict.fromkeys(reversed(waiting))
            return self._evict_from(
                (self.nodes[n] for n in queued if n in self.nodes),
                protected,
                num_blocks,
            )
        return self._evict_from(self.nodes.values(), protected, num_blocks)

    def _evict_from(
        self, nodes: Iterable[Snapshot], protected: set[NodeId], num_blocks: int
    ) -> bool:
        for node in nodes:
            if node.node_id in protected:
                continue
            self._count(f"evict_{node.kind or 'other'}")
            if (
                self.host is not None
                and node.node_id not in self._orphans
                and self.host.has_copy(node.node_id, node.blocks)
            ):
                self._offload(node)
            elif self._trims_whole_nodes() or not self._trim(node, num_blocks):
                # The least recently used idle state goes, as prefix caching
                # evicts by age alone: if it has no exclusive tail left, its
                # blocks are shared, and dropping it leaves them to the states
                # sharing them, whose tails become trimmable in turn.
                self._remove(node, evicted=True)
            return True
        return False

    def _trims_whole_nodes(self) -> bool:
        # A hybrid state resumes only at its commit points; anything else can
        # give up its tail like prefix caching, in every group at once.
        return self.commit_points_only

    def _trim(self, node: Snapshot, num_blocks: int) -> int:
        """Free up to about `num_blocks` of `node`'s exclusive tail, cutting
        every positional group back to the same resume position."""
        managers = self.coordinator.single_type_managers
        groups = [
            (manager.block_size, blocks)
            for manager, blocks in zip(managers, node.blocks)
            if self._positional(manager) and not self._stateful(manager)
        ]
        alignment = self.resume_alignment
        end = node.end
        freed = 0
        while freed < num_blocks and end > 0:
            lower = (end - 1) // alignment * alignment
            tail = [
                block
                for size, blocks in groups
                for block in blocks[cdiv(lower, size) : cdiv(end, size)]
                if not block.is_null
            ]
            if any(block.ref_cnt != 1 for block in tail):
                break
            freed += len(tail)
            end = lower
        if end == node.end:
            return 0
        if end == 0:
            self._remove(node)
            return freed
        self._cut(node, end)
        self.num_evicted_blocks += freed
        return freed

    def _cut(self, node: Snapshot, end: int) -> None:
        """Shrink `node` to `[0, end)`."""
        if end <= 0:
            self._remove(node)
            return
        end = min(node.end, end)
        for manager, blocks in zip(self.coordinator.single_type_managers, node.blocks):
            if self._stateful(manager) or not self._positional(manager):
                continue
            keep = cdiv(end, manager.block_size)
            self._release(blocks[keep:])
            del blocks[keep:]
        node.end = end
        commit_points = node.commit_points
        self._emit(lambda seq: NodeTruncated(seq, node.node_id, end, commit_points))

    def _offload(self, node: Snapshot) -> None:
        """Free `node`'s GPU blocks, keeping it in host memory."""
        assert self.host is not None
        del self.nodes[node.node_id]
        node.aligned = False
        self.offloaded[node.node_id] = node
        self.num_evicted_blocks += sum(
            b.ref_cnt == 1 for group in node.blocks for b in group if not b.is_null
        )
        for group in node.blocks:
            self._release(group)
        self.host.offload(node.node_id)

    def _drop_offloaded(self, node_id: NodeId, evicted: bool) -> None:
        """Forget a node that lives in host memory only."""
        assert self.host is not None
        self.host.drop(node_id)
        record = self.offloaded.pop(node_id, None)
        if record is not None:
            self._unlink_alternate(record)
        self._emit(lambda seq: NodeTruncated(seq, node_id, 0, None, evicted))

    def _remove(self, node: Snapshot, evicted: bool = False) -> None:
        if node.demoted:
            self._count("superseded_removed_unused")
        del self.nodes[node.node_id]
        if self.host is not None:
            self.host.drop(node.node_id)
        self._unlink_alternate(node)
        self._orphans.discard(node.node_id)
        freed = sum(
            b.ref_cnt == 1 for group in node.blocks for b in group if not b.is_null
        )
        self.num_evicted_blocks += freed
        for group in node.blocks:
            self._release(group)
        self._emit(lambda seq: NodeTruncated(seq, node.node_id, 0, None, evicted))
