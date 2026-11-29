"""
Dijkstra's Algorithm Module
Implements Section 5.2 (Act 2): Route Optimization - Optimal Paths with Non-Negative Scalar Costs.
Time Complexity: O((V + E) log V) with binary min-heap
Space Complexity: O(V) auxiliary space
"""

from __future__ import annotations
import heapq
import time
from typing import Dict, List, Optional, Tuple, Any, Callable
from src.models.graph import Graph, Edge
from src.models.cost_model import CostModel, CostPreset
from src.algorithms.search_result import SearchResult


class Dijkstra:
    """
    Dijkstra's algorithm for single-source shortest path optimization.
    Guaranteed optimal for all non-negative edge costs.
    Instruments expanded vertices, relaxed edges, heap operations, and execution time.
    """

    @staticmethod
    def find_path(graph: Graph, source_id: int, target_id: int,
                  cost_fn: Optional[Callable[[Edge], float]] = None,
                  cost_model: Optional[CostModel] = None,
                  record_steps: bool = False) -> SearchResult:
        """
        Finds the minimum-cost path from source_id to target_id.
        Defaults to CostModel.compute_edge_cost if no custom cost_fn is provided.
        Excludes blocked edges automatically.
        """
        start_time = time.perf_counter()

        # Determine cost function
        if cost_fn is None:
            if cost_model is None:
                cost_model = CostModel(preset=CostPreset.BALANCED)
            cost_eval = cost_model.compute_edge_cost
        else:
            cost_eval = cost_fn

        # Endpoints validation
        if source_id not in graph.vertices or target_id not in graph.vertices:
            return SearchResult(
                algorithm_name="Dijkstra",
                source_id=source_id,
                target_id=target_id,
                found=False,
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        # Base case: source == target
        if source_id == target_id:
            return SearchResult(
                algorithm_name="Dijkstra",
                source_id=source_id,
                target_id=target_id,
                found=True,
                path=[source_id],
                edges=[],
                expanded_vertices=1,
                visited_order=[source_id],
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        # Priority queue holds: (dist_u, tie_counter, u)
        # tie_counter guarantees deterministic extraction order when costs tie
        tie_counter = 0
        pq: List[Tuple[float, int, int]] = [(0.0, tie_counter, source_id)]
        heap_ops = 1

        dist: Dict[int, float] = {source_id: 0.0}
        parent: Dict[int, Tuple[int, Edge]] = {}
        visited: Dict[int, bool] = {}
        visited_order: List[int] = []
        steps: List[Dict[str, Any]] = []

        expanded_count = 0
        relaxed_count = 0
        found = False

        if record_steps:
            steps.append({
                "action": "start",
                "current": source_id,
                "dist": dict(dist),
                "pq_size": len(pq),
            })

        while pq:
            d_u, _, u = heapq.heappop(pq)
            heap_ops += 1

            # Skip stale entries
            if visited.get(u, False):
                continue

            visited[u] = True
            expanded_count += 1
            visited_order.append(u)

            if record_steps:
                steps.append({
                    "action": "settle",
                    "current": u,
                    "cost_so_far": d_u,
                    "pq_size": len(pq),
                })

            if u == target_id:
                found = True
                break

            for v, edge in graph.get_neighbors(u, include_blocked=False):
                w = cost_eval(edge)
                if w < 0:
                    raise ValueError(f"Dijkstra encountered negative edge cost {w} on edge {edge.id}")

                relaxed_count += 1
                new_dist = d_u + w
                if new_dist < dist.get(v, float("inf")):
                    dist[v] = new_dist
                    parent[v] = (u, edge)
                    tie_counter += 1
                    heapq.heappush(pq, (new_dist, tie_counter, v))
                    heap_ops += 1

                    if record_steps:
                        steps.append({
                            "action": "relax",
                            "from": u,
                            "to": v,
                            "edge_id": edge.id,
                            "new_cost": new_dist,
                            "pq_size": len(pq),
                        })

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        if not found:
            return SearchResult(
                algorithm_name="Dijkstra",
                source_id=source_id,
                target_id=target_id,
                found=False,
                expanded_vertices=expanded_count,
                relaxed_edges=relaxed_count,
                heap_operations=heap_ops,
                visited_order=visited_order,
                execution_time_ms=elapsed_ms,
                steps=steps,
            )

        # Path reconstruction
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
        final_cost = dist[target_id]

        return SearchResult(
            algorithm_name="Dijkstra",
            source_id=source_id,
            target_id=target_id,
            found=True,
            path=path,
            edges=edges,
            total_cost=final_cost,
            total_distance=tot_dist,
            total_time=tot_time,
            total_fuel=tot_fuel,
            expanded_vertices=expanded_count,
            relaxed_edges=relaxed_count,
            heap_operations=heap_ops,
            visited_order=visited_order,
            execution_time_ms=elapsed_ms,
            steps=steps,
        )
