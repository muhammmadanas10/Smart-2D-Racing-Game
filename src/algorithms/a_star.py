"""
A* (A-Star) Path Search Module
Implements Section 5.2 (Act 2): Route Optimization - Heuristic-Guided Optimal Path Search.
Features:
- Admissible Euclidean straight-line distance heuristic for distance-based routing.
- Scaled minimum-cost-per-distance ratio heuristic for weighted scalar cost routing.
- Reopening of closed vertices to guarantee optimality under general admissible heuristics.
- Detailed operation instrumentation (expanded nodes, relaxed edges, heap ops, runtime).
"""

from __future__ import annotations
import heapq
import math
import time
from typing import Dict, List, Optional, Tuple, Any, Callable, Set
from src.models.graph import Graph, Edge, Vertex, EdgeStatus
from src.models.cost_model import CostModel, CostPreset
from src.algorithms.search_result import SearchResult


class AStar:
    """
    A* Heuristic-guided shortest path algorithm.
    Guaranteed optimal when heuristic h(u) is admissible: h(u) <= h*(u).
    """

    @staticmethod
    def compute_min_cost_ratio(graph: Graph, cost_eval: Callable[[Edge], float]) -> float:
        """
        Calculates the minimum cost-to-distance ratio across all traversable edges.
        Guarantees that h(u) = Euclidean(u, target) * ratio is strictly admissible.
        """
        min_ratio = float("inf")
        for edge in graph.edges.values():
            # Only traversable edges participate; blocked roads are not part of any route.
            if edge.status == EdgeStatus.BLOCKED:
                continue
            if edge.distance > 0:
                ratio = cost_eval(edge) / edge.distance
                if ratio < min_ratio:
                    min_ratio = ratio
        if min_ratio == float("inf") or min_ratio < 0:
            return 0.0
        return min_ratio

    @staticmethod
    def find_path(graph: Graph, source_id: int, target_id: int,
                  cost_fn: Optional[Callable[[Edge], float]] = None,
                  cost_model: Optional[CostModel] = None,
                  heuristic_weight: float = 1.0,
                  record_steps: bool = False,
                  heuristic_ratio: Optional[float] = None) -> SearchResult:
        """
        Finds optimal path using A* search.
        If cost_fn/cost_model is scalar cost, scales Euclidean distance by the
        cost-per-distance ratio.

        heuristic_ratio: explicit cost per unit distance for the heuristic.
            When None, the minimum admissible ratio is derived from the graph.
            Pass 1.0 when the cost function is pure distance.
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
                algorithm_name="A*",
                source_id=source_id,
                target_id=target_id,
                found=False,
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        target_v = graph.get_vertex(target_id)
        assert target_v is not None

        # Base case
        if source_id == target_id:
            return SearchResult(
                algorithm_name="A*",
                source_id=source_id,
                target_id=target_id,
                found=True,
                path=[source_id],
                edges=[],
                expanded_vertices=1,
                visited_order=[source_id],
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        # Heuristic setup: an explicit ratio wins; otherwise derive the minimum
        # admissible cost-per-distance ratio from the actual graph.
        if heuristic_ratio is None:
            cost_per_dist = AStar.compute_min_cost_ratio(graph, cost_eval)
        else:
            if heuristic_ratio < 0:
                raise ValueError("heuristic_ratio must be non-negative")
            cost_per_dist = float(heuristic_ratio)

        def heuristic(u_id: int) -> float:
            u_v = graph.get_vertex(u_id)
            if not u_v:
                return 0.0
            euclidean = u_v.distance_to(target_v)
            return euclidean * cost_per_dist * heuristic_weight

        # Priority queue holds: (f_score, h_score, tie_counter, u)
        tie_counter = 0
        h_start = heuristic(source_id)
        pq: List[Tuple[float, float, int, int]] = [(h_start, h_start, tie_counter, source_id)]
        heap_ops = 1

        g_score: Dict[int, float] = {source_id: 0.0}
        f_score: Dict[int, float] = {source_id: h_start}
        parent: Dict[int, Tuple[int, Edge]] = {}
        closed: Set[int] = set()
        visited_order: List[int] = []
        steps: List[Dict[str, Any]] = []

        expanded_count = 0
        relaxed_count = 0
        found = False

        if record_steps:
            steps.append({
                "action": "start",
                "current": source_id,
                "g_score": 0.0,
                "h_score": h_start,
                "f_score": h_start,
                "pq_size": len(pq),
            })

        while pq:
            f_u, h_u, _, u = heapq.heappop(pq)
            heap_ops += 1

            # Skip stale entry if a strictly better g_score was already expanded
            if u in closed:
                continue

            closed.add(u)
            expanded_count += 1
            visited_order.append(u)

            if record_steps:
                steps.append({
                    "action": "expand",
                    "current": u,
                    "g_score": g_score.get(u, 0.0),
                    "h_score": h_u,
                    "f_score": f_u,
                    "pq_size": len(pq),
                })

            if u == target_id:
                found = True
                break

            current_g = g_score[u]

            for v, edge in graph.get_neighbors(u, include_blocked=False):
                w = cost_eval(edge)
                relaxed_count += 1
                tentative_g = current_g + w

                if tentative_g < g_score.get(v, float("inf")):
                    g_score[v] = tentative_g
                    h_v = heuristic(v)
                    new_f = tentative_g + h_v
                    f_score[v] = new_f
                    parent[v] = (u, edge)

                    # Closed set reopening support (ensures optimality for general admissible heuristics)
                    if v in closed:
                        closed.remove(v)

                    tie_counter += 1
                    # Heap order: f_score primary, h_score secondary (closer to goal preferred)
                    heapq.heappush(pq, (new_f, h_v, tie_counter, v))
                    heap_ops += 1

                    if record_steps:
                        steps.append({
                            "action": "relax",
                            "from": u,
                            "to": v,
                            "edge_id": edge.id,
                            "g_score": tentative_g,
                            "h_score": h_v,
                            "f_score": new_f,
                            "pq_size": len(pq),
                        })

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        if not found:
            return SearchResult(
                algorithm_name="A*",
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

        # Reconstruct path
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
        final_cost = g_score[target_id]

        return SearchResult(
            algorithm_name="A*",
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
