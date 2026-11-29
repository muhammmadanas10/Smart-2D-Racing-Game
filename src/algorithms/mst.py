"""
Minimum Spanning Tree (MST) Module
Implements Section 5.4 (Act 4) & Section 6 Checklist:
Kruskal's Algorithm with Disjoint Set Union (DSU / Union-Find) with path compression
and union by rank.
Time Complexity: O(E log E)
Auxiliary Space: O(V)
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple, Any, Optional
from src.models.graph import Graph, Edge, Vertex


class DisjointSetUnion:
    """Disjoint Set Union (DSU) with path compression and union by rank."""

    def __init__(self, elements: List[int]):
        self.parent: Dict[int, int] = {x: x for x in elements}
        self.rank: Dict[int, int] = {x: 0 for x in elements}
        self.num_sets: int = len(elements)

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])  # Path compression
        return self.parent[x]

    def union(self, x: int, y: int) -> bool:
        root_x = self.find(x)
        root_y = self.find(y)
        if root_x == root_y:
            return False  # Already in same set

        # Union by rank
        if self.rank[root_x] < self.rank[root_y]:
            root_x, root_y = root_y, root_x
        self.parent[root_y] = root_x
        if self.rank[root_x] == self.rank[root_y]:
            self.rank[root_x] += 1

        self.num_sets -= 1
        return True


@dataclass
class MSTResult:
    mst_edges: List[Edge]
    total_weight: float
    num_vertices: int
    is_connected: bool
    execution_time_ms: float
    tree_graph: Optional[Graph] = None
    # Ordered accept/reject trace for the step-through view.  Rejections are the
    # edges union-find refuses because both endpoints are already in one set.
    steps: List[Dict[str, Any]] = field(default_factory=list)


class KruskalMST:
    """
    Constructs an undirected Minimum Spanning Tree backbone from a candidate graph.
    """

    @staticmethod
    def compute_mst(graph: Graph, weight_attribute: str = "distance") -> MSTResult:
        start_time = time.perf_counter()

        v_ids = list(graph.vertices.keys())
        if not v_ids:
            return MSTResult(mst_edges=[], total_weight=0.0, num_vertices=0, is_connected=True,
                             execution_time_ms=0.0, steps=[])

        dsu = DisjointSetUnion(v_ids)

        # Collect unique undirected candidate edges
        unique_edges: Dict[Tuple[int, int], Edge] = {}
        for edge in graph.edges.values():
            key = tuple(sorted([edge.from_node, edge.to_node]))
            if key not in unique_edges or getattr(edge, weight_attribute) < getattr(unique_edges[key], weight_attribute):
                unique_edges[key] = edge

        sorted_edges = sorted(unique_edges.values(), key=lambda e: getattr(e, weight_attribute))

        mst_edges: List[Edge] = []
        total_weight = 0.0
        steps: List[Dict[str, Any]] = []

        # Process every candidate edge, not just until V-1 accepts, so the trace
        # also contains the cycle rejections that define Kruskal's rule.
        for edge in sorted_edges:
            weight = getattr(edge, weight_attribute)
            if dsu.union(edge.from_node, edge.to_node):
                mst_edges.append(edge)
                total_weight += weight
                steps.append({
                    "action": "accept",
                    "edge": edge,
                    "weight": weight,
                    "sets": dsu.num_sets,
                })
            else:
                steps.append({
                    "action": "reject",
                    "edge": edge,
                    "weight": weight,
                    "sets": dsu.num_sets,
                    "reason": "would form a cycle",
                })

        is_connected = (dsu.num_sets == 1)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # Construct an undirected MST graph backbone
        mst_graph = Graph()
        for v in graph.vertices.values():
            mst_graph.add_vertex(v)
        for e in mst_edges:
            mst_graph.add_edge(Edge(
                id=f"mst_{e.id}",
                from_node=e.from_node,
                to_node=e.to_node,
                distance=e.distance,
                base_time=e.base_time,
                fuel_cost=e.fuel_cost,
                difficulty=e.difficulty,
                directed=False,
            ))

        return MSTResult(
            mst_edges=mst_edges,
            total_weight=total_weight,
            num_vertices=len(v_ids),
            is_connected=is_connected,
            execution_time_ms=elapsed_ms,
            tree_graph=mst_graph,
            steps=steps,
        )
