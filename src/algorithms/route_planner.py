"""
Checkpoint-Aware Multi-Leg Route Planner
Implements Section 5.2 (Act 2):
"Checkpoint-aware routing rule: the route planner must preserve checkpoint order.
A practical implementation runs a shortest-path search from the racer's current vertex
to the next required checkpoint, then repeats for subsequent checkpoints and the finish.
After a closure or cost update, recompute from the current state. Do not let a route
skip a mandatory checkpoint."
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Callable
from src.models.graph import Graph, Edge, VertexType
from src.models.cost_model import CostModel, CostPreset
from src.algorithms.search_result import SearchResult
from src.algorithms.dijkstra import Dijkstra
from src.algorithms.a_star import AStar


@dataclass
class RoutePlan:
    """Represents a complete checkpoint-constrained route plan."""
    algorithm_name: str
    preset_name: str
    is_valid: bool
    legs: List[SearchResult] = field(default_factory=list)
    full_path: List[int] = field(default_factory=list)
    full_edges: List[Edge] = field(default_factory=list)
    total_cost: float = 0.0
    total_distance: float = 0.0
    total_time: float = 0.0
    total_fuel: float = 0.0
    total_expanded_vertices: int = 0
    total_relaxed_edges: int = 0
    total_heap_operations: int = 0
    total_execution_time_ms: float = 0.0

    @property
    def total_edges_count(self) -> int:
        return len(self.full_edges)


class RoutePlanner:
    """Orchestrates checkpoint-constrained optimal routing and dynamic recalculation."""

    @staticmethod
    def plan_checkpoint_route(graph: Graph,
                              current_vertex: int,
                              next_checkpoint_order: int,
                              algorithm: str = "Dijkstra",
                              cost_model: Optional[CostModel] = None,
                              cost_fn: Optional[Callable[[Edge], float]] = None,
                              via: Optional[Dict[int, List[int]]] = None) -> RoutePlan:
        """
        Plans from current_vertex through remaining checkpoints (order >= next_checkpoint_order)
        to the finish vertex.
        via: optional extra waypoints (a planned pit stop or nitro pickup) keyed by the checkpoint
             order they must be visited BEFORE (K+1 means "before the finish"). Checkpoint order
             is still preserved: waypoints are only inserted between legs.
        """
        if cost_model is None:
            cost_model = CostModel(preset=CostPreset.BALANCED)

        # Get sorted mandatory checkpoints
        checkpoints = graph.get_checkpoints()
        remaining_cps = [cp for cp in checkpoints if cp.checkpoint_order >= next_checkpoint_order]

        finish_v = graph.get_finish_vertex()
        finish_id = finish_v.id if finish_v else None

        # Build list of waypoints (optional via-points are inserted before their checkpoint)
        via = via or {}
        waypoints: List[int] = []
        for cp in remaining_cps:
            waypoints.extend(via.get(cp.checkpoint_order, []))
            waypoints.append(cp.id)
        if finish_id is not None:
            waypoints.extend(via.get(len(checkpoints) + 1, []))
            if not waypoints or waypoints[-1] != finish_id:
                waypoints.append(finish_id)

        legs: List[SearchResult] = []
        curr = current_vertex
        all_path: List[int] = [curr]
        all_edges: List[Edge] = []
        is_valid = True

        tot_cost = 0.0
        tot_dist = 0.0
        tot_time = 0.0
        tot_fuel = 0.0
        tot_expanded = 0
        tot_relaxed = 0
        tot_heap_ops = 0
        tot_runtime = 0.0

        for target in waypoints:
            if curr == target:
                continue

            if algorithm.upper() == "A*":
                leg_res = AStar.find_path(graph, curr, target, cost_fn=cost_fn, cost_model=cost_model)
            else:
                leg_res = Dijkstra.find_path(graph, curr, target, cost_fn=cost_fn, cost_model=cost_model)

            if not leg_res.found:
                is_valid = False
                legs.append(leg_res)
                break

            legs.append(leg_res)
            # Append path (excluding first node to avoid duplication)
            if len(leg_res.path) > 1:
                all_path.extend(leg_res.path[1:])
            all_edges.extend(leg_res.edges)

            tot_cost += leg_res.total_cost
            tot_dist += leg_res.total_distance
            tot_time += leg_res.total_time
            tot_fuel += leg_res.total_fuel
            tot_expanded += leg_res.expanded_vertices
            tot_relaxed += leg_res.relaxed_edges
            tot_heap_ops += leg_res.heap_operations
            tot_runtime += leg_res.execution_time_ms

            curr = target

        preset_name = cost_model.preset.value if hasattr(cost_model.preset, "value") else str(cost_model.preset)
        return RoutePlan(
            algorithm_name=algorithm,
            preset_name=preset_name,
            is_valid=is_valid,
            legs=legs,
            full_path=all_path if is_valid else [],
            full_edges=all_edges if is_valid else [],
            total_cost=tot_cost,
            total_distance=tot_dist,
            total_time=tot_time,
            total_fuel=tot_fuel,
            total_expanded_vertices=tot_expanded,
            total_relaxed_edges=tot_relaxed,
            total_heap_operations=tot_heap_ops,
            total_execution_time_ms=tot_runtime,
        )

    @staticmethod
    def needs_recalculation(graph: Graph, active_plan: RoutePlan) -> bool:
        """
        Checks whether any edge in the active plan is currently blocked.
        """
        if not active_plan or not active_plan.is_valid:
            return True
        for edge in active_plan.full_edges:
            current_edge = graph.get_edge(edge.id)
            if not current_edge or not current_edge.is_traversable:
                return True
        return False

    @staticmethod
    def recalculate_if_needed(graph: Graph,
                              current_vertex: int,
                              next_checkpoint_order: int,
                              active_plan: Optional[RoutePlan],
                              algorithm: str = "Dijkstra",
                              cost_model: Optional[CostModel] = None) -> RoutePlan:
        """
        Recalculates from current state if the active route is broken or invalid.
        Section 5.2: 'After a closure or cost update, recompute from the current state.'
        """
        if active_plan is None or RoutePlanner.needs_recalculation(graph, active_plan):
            return RoutePlanner.plan_checkpoint_route(
                graph=graph,
                current_vertex=current_vertex,
                next_checkpoint_order=next_checkpoint_order,
                algorithm=algorithm,
                cost_model=cost_model,
            )
        return active_plan
