"""
Breadth-First Search (BFS) Module
Implements Section 5.1 (Act 1): Circuit Explorer - Reachability and Minimum-Edge-Count Path.
Time Complexity: O(V + E)
Space Complexity: O(V) auxiliary space
"""

from __future__ import annotations
import time
from collections import deque
from typing import Dict, List, Optional, Set, Tuple, Any
from src.models.graph import Graph, Edge, VertexType
from src.algorithms.search_result import SearchResult


class BreadthFirstSearch:
    """
    Breadth-First Search for unweighted shortest path (minimum edge count)
    and reachability exploration.
    """

    @staticmethod
    def find_path(graph: Graph, source_id: int, target_id: int, 
                  record_steps: bool = False) -> SearchResult:
        """
        Find a path from source_id to target_id minimizing edge count.
        Excludes blocked edges automatically.
        """
        start_time = time.perf_counter()

        # Validate endpoints
        if source_id not in graph.vertices or target_id not in graph.vertices:
            return SearchResult(
                algorithm_name="BFS",
                source_id=source_id,
                target_id=target_id,
                found=False,
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        # Base case: source == target
        if source_id == target_id:
            return SearchResult(
                algorithm_name="BFS",
                source_id=source_id,
                target_id=target_id,
                found=True,
                path=[source_id],
                edges=[],
                expanded_vertices=1,
                visited_order=[source_id],
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        queue = deque([source_id])
        visited: Set[int] = {source_id}
        parent: Dict[int, Tuple[int, Edge]] = {}  # v -> (u, edge)
        visited_order: List[int] = []
        steps: List[Dict[str, Any]] = []

        expanded_count = 0
        examined_edges = 0
        found = False

        if record_steps:
            steps.append({
                "action": "start",
                "current": source_id,
                "queue": list(queue),
                "visited": list(visited),
            })

        while queue:
            u = queue.popleft()
            expanded_count += 1
            visited_order.append(u)

            if record_steps:
                steps.append({
                    "action": "expand",
                    "current": u,
                    "queue": list(queue),
                    "visited": list(visited),
                })

            if u == target_id:
                found = True
                break

            for v, edge in graph.get_neighbors(u, include_blocked=False):
                examined_edges += 1
                if v not in visited:
                    visited.add(v)
                    parent[v] = (u, edge)
                    queue.append(v)
                    if record_steps:
                        steps.append({
                            "action": "discover",
                            "from": u,
                            "to": v,
                            "edge_id": edge.id,
                            "queue": list(queue),
                            "visited": list(visited),
                        })

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        if not found:
            return SearchResult(
                algorithm_name="BFS",
                source_id=source_id,
                target_id=target_id,
                found=False,
                expanded_vertices=expanded_count,
                relaxed_edges=examined_edges,
                visited_order=visited_order,
                execution_time_ms=elapsed_ms,
                steps=steps,
            )

        # Reconstruct path from target to source
        path = []
        edges = []
        curr = target_id
        while curr in parent:
            p_node, edge = parent[curr]
            path.append(curr)
            edges.append(edge)
            curr = p_node
        path.append(source_id)
        path.reverse()
        edges.reverse()

        tot_dist = sum(e.distance for e in edges)
        tot_time = sum(e.effective_time for e in edges)
        tot_fuel = sum(e.effective_fuel_cost for e in edges)

        return SearchResult(
            algorithm_name="BFS",
            source_id=source_id,
            target_id=target_id,
            found=True,
            path=path,
            edges=edges,
            total_distance=tot_dist,
            total_time=tot_time,
            total_fuel=tot_fuel,
            expanded_vertices=expanded_count,
            relaxed_edges=examined_edges,
            visited_order=visited_order,
            execution_time_ms=elapsed_ms,
            steps=steps,
        )

    @staticmethod
    def explore_reachability(graph: Graph, source_id: int) -> Dict[str, Any]:
        """
        Explores reachable checkpoints and service vertices from source_id.
        Reports reachable checkpoints and unreachable destinations.
        """
        if source_id not in graph.vertices:
            return {"reachable_nodes": set(), "reachable_checkpoints": [], "unreachable_checkpoints": []}

        queue = deque([source_id])
        visited: Set[int] = {source_id}

        while queue:
            u = queue.popleft()
            for v, _ in graph.get_neighbors(u, include_blocked=False):
                if v not in visited:
                    visited.add(v)
                    queue.append(v)

        all_cps = graph.get_checkpoints()
        reachable_cps = [cp for cp in all_cps if cp.id in visited]
        unreachable_cps = [cp for cp in all_cps if cp.id not in visited]

        return {
            "source_id": source_id,
            "reachable_nodes": visited,
            "total_reachable": len(visited),
            "reachable_checkpoints": reachable_cps,
            "unreachable_checkpoints": unreachable_cps,
            "all_checkpoints_reachable": len(unreachable_cps) == 0,
        }
