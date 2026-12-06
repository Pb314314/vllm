# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The snapshot maintainer's radix tree over the token content of saved
states (snapshots).

One root per namespace (cache salt, LoRA): states of another namespace are
never on a request's path, whatever its tokens. Each state owns every vertex
on its path, so states come and go independently, and shared prefixes are
stored once. The tree holds no KV and no blocks; engines check every
candidate it yields against their own copy of the content.

Plain Python: the maintainer imports it and must start without torch."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

from vllm.v1.session.protocol import NodeExtended, NodeId

_ITEMSIZE = 4


def _common_prefix(a: bytes, b: bytes) -> int:
    """Number of leading tokens two packed sequences share."""
    n = min(len(a), len(b)) // _ITEMSIZE
    if a[: n * _ITEMSIZE] == b[: n * _ITEMSIZE]:
        return n
    lo, hi = 0, n - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[: mid * _ITEMSIZE] == b[: mid * _ITEMSIZE]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _token_at(tokens: bytes, pos: int) -> int:
    return int.from_bytes(
        tokens[pos * _ITEMSIZE : (pos + 1) * _ITEMSIZE], "little", signed=True
    )


class _Vertex:
    """A radix edge and the vertex it leads to. Covers path positions
    `[depth - len(label), depth)`."""

    __slots__ = ("label", "depth", "parent", "children", "owners", "ends")

    def __init__(self, label: bytes, depth: int, parent: _Vertex | None) -> None:
        self.label = label
        self.depth = depth
        self.parent = parent
        self.children: dict[int, _Vertex] = {}
        # States whose path reaches into this span, oldest first.
        self.owners: dict[NodeId, None] = {}
        # Those of them that end inside it.
        self.ends: dict[NodeId, None] = {}

    @property
    def start(self) -> int:
        return self.depth - len(self.label) // _ITEMSIZE


@dataclass
class _Node:
    end: int
    commit_points: tuple[int, ...] | None
    namespace: Hashable
    # The vertex the state ends in.
    terminal: _Vertex | None = None


class RadixTree:
    """Token paths of states, by namespace. Single-threaded."""

    def __init__(self) -> None:
        self.roots: dict[Hashable, _Vertex] = {}
        self.nodes: dict[NodeId, _Node] = {}
        # Whether some state resumes at any position (attention-only models)
        # rather than only at its commit points.
        self.resume_anywhere = False

    def _match(
        self, namespace: Hashable, tokens: bytes, limit: int
    ) -> tuple[list[_Vertex], int]:
        """Vertices along the longest match and the matched length."""
        vertex = self.roots.get(namespace)
        path: list[_Vertex] = []
        matched = 0
        while vertex is not None and matched < limit:
            child = vertex.children.get(_token_at(tokens, matched))
            if child is None:
                break
            n = _common_prefix(child.label, tokens[matched * _ITEMSIZE :])
            path.append(child)
            matched = min(matched + n, limit)
            if n < len(child.label) // _ITEMSIZE:
                break
            vertex = child
        return path, matched

    @staticmethod
    def _resume_length(node: _Node, reach: int) -> int:
        if node.commit_points is None:
            return min(reach, node.end)
        return max((c for c in node.commit_points if c <= reach), default=0)

    def _extend(self, event: NodeExtended) -> None:
        node = self.nodes[event.node_id]
        assert node.end == event.start
        if event.commit_points is not None:
            node.commit_points = event.commit_points
        if event.end == event.start:
            return
        # Splits during the insert see the old end: a path that leaves an edge
        # where the state used to end gives up the rest of that edge.
        self._add_path(event.node_id, self._node_path(node) + event.tokens)
        node.end = event.end

    @staticmethod
    def _node_path(node: _Node) -> bytes:
        parts: list[bytes] = []
        vertex = node.terminal
        while vertex is not None:
            parts.append(vertex.label)
            vertex = vertex.parent
        return b"".join(reversed(parts))[: node.end * _ITEMSIZE]

    def _add_path(self, node_id: NodeId, path: bytes) -> None:
        """Insert `path` and make `node_id` an owner of every vertex on it."""
        node = self.nodes[node_id]
        end = len(path) // _ITEMSIZE
        vertex = self.roots.setdefault(node.namespace, _Vertex(b"", 0, None))
        depth = 0
        while depth < end:
            first = _token_at(path, depth)
            child = vertex.children.get(first)
            if child is None:
                child = _Vertex(path[depth * _ITEMSIZE :], end, vertex)
                vertex.children[first] = child
            else:
                cut = _common_prefix(child.label, path[depth * _ITEMSIZE :])
                if cut < len(child.label) // _ITEMSIZE and depth + cut < end:
                    child = self._split(child, cut)
            child.owners[node_id] = None
            vertex, depth = child, child.depth
        if node.terminal is not None:
            node.terminal.ends.pop(node_id, None)
        node.terminal = vertex
        vertex.ends[node_id] = None

    def _split(self, vertex: _Vertex, cut: int) -> _Vertex:
        """Split `vertex` after `cut` tokens; return the upper half."""
        assert vertex.parent is not None and cut > 0
        upper = _Vertex(vertex.label[: cut * _ITEMSIZE], vertex.start + cut, None)
        upper.parent = vertex.parent
        upper.owners = dict(vertex.owners)
        vertex.parent.children[_token_at(vertex.label, 0)] = upper
        vertex.label = vertex.label[cut * _ITEMSIZE :]
        vertex.parent = upper
        upper.children[_token_at(vertex.label, 0)] = vertex
        for node_id in list(vertex.ends):
            node = self.nodes[node_id]
            if node.end <= upper.depth:
                del vertex.ends[node_id]
                del vertex.owners[node_id]
                upper.ends[node_id] = None
                node.terminal = upper
        return upper

    def _truncate(
        self, node_id: NodeId, end: int, commit_points: tuple[int, ...] | None
    ) -> None:
        """Cut a state back to `end` positions; 0 removes it."""
        node = self.nodes.get(node_id)
        if node is None:
            return
        vertex = node.terminal
        assert vertex is not None
        vertex.ends.pop(node_id, None)
        while vertex.parent is not None and vertex.start >= end:
            vertex.owners.pop(node_id, None)
            parent = vertex.parent
            self._prune(vertex)
            vertex = parent
        node.end = min(node.end, end)
        node.commit_points = commit_points
        if end > 0:
            node.terminal = vertex
            vertex.ends[node_id] = None
            return
        del self.nodes[node_id]

    def _prune(self, vertex: _Vertex) -> None:
        while vertex.parent is not None and not vertex.owners and not vertex.children:
            parent = vertex.parent
            del parent.children[_token_at(vertex.label, 0)]
            vertex = parent
