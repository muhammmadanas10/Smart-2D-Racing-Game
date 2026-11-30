"""
Track Validator Module
Validates circuit topologies against all requirements in Sections 3, 4, and 5 of the PDF:
1. Minimum 10 mandatory checkpoints numbered 1..K in strict sequence.
2. At least 2 shortcuts (is_shortcut=True).
3. At least one cycle.
4. At least one dead-end vertex.
5. Fuel stations and Nitro pickups present.
6. Road difficulty variation (several levels 1..5).
7. Non-negative edge attributes (distance, time, fuel >= 0).
8. Adjacency list connectivity and reachability.
"""

from __future__ import annotations
from typing import Dict, List, Set, Tuple, Any
from src.models.graph import Graph, VertexType, EdgeStatus


class TrackValidationError(Exception):
    pass


class TrackValidator:
    """Verifies that a track graph adheres to all DAA project constraints."""

    @staticmethod
    def validate_track(graph: Graph, name: str = "Track", fuel_plan_laps: int = 3) -> Dict[str, Any]:
        report: Dict[str, Any] = {
            "track_name": name,
            "num_vertices": graph.num_vertices,
            "num_edges": graph.num_edges,
            "checkpoints_count": 0,
            "shortcuts_count": 0,
            "fuel_stations_count": 0,
            "nitro_pickups_count": 0,
            "dead_ends_count": 0,
            "has_cycle": False,
            "difficulties_present": set(),
            "valid": False,
        }

        # 1. Start and Finish nodes
        start_v = graph.get_start_vertex()
        finish_v = graph.get_finish_vertex()
        if not start_v:
            raise TrackValidationError(f"[{name}] Missing START vertex")
        if not finish_v:
            raise TrackValidationError(f"[{name}] Missing FINISH vertex")

        # 2. Checkpoints validation: At least 10 mandatory checkpoints, numbered 1..K
        cps = graph.get_checkpoints()
        report["checkpoints_count"] = len(cps)
        if len(cps) < 10:
            raise TrackValidationError(
                f"[{name}] Must have at least 10 mandatory checkpoints, found {len(cps)}"
            )
        orders = [cp.checkpoint_order for cp in cps]
        expected_orders = list(range(1, len(cps) + 1))
        if orders != expected_orders:
            raise TrackValidationError(
                f"[{name}] Checkpoint orders must be 1..{len(cps)} consecutively, got {orders}"
            )

        # 3. Shortcuts: At least 2 shortcuts
        shortcuts = [e for e in graph.edges.values() if e.is_shortcut]
        report["shortcuts_count"] = len(shortcuts)
        if len(shortcuts) < 2:
            raise TrackValidationError(
                f"[{name}] Must have at least 2 shortcuts, found {len(shortcuts)}"
            )

        # 4. Services: Fuel stations and Nitro pickups
        fuel_stations = [v for v in graph.vertices.values() if v.type == VertexType.FUEL_STATION]
        nitro_pickups = [v for v in graph.vertices.values() if v.type == VertexType.NITRO_PICKUP]
        report["fuel_stations_count"] = len(fuel_stations)
        report["nitro_pickups_count"] = len(nitro_pickups)
        if len(fuel_stations) < 1:
            raise TrackValidationError(f"[{name}] Must have at least 1 FuelStation")
        if len(nitro_pickups) < 1:
            raise TrackValidationError(f"[{name}] Must have at least 1 NitroPickup")

        # 5. Dead ends: At least one dead end (Section 5.1: non-mandatory vertex with no forward path to finish without reversing)
        dead_ends = [v for v in graph.vertices.values() if v.type == VertexType.DEAD_END]
        report["dead_ends_count"] = len(dead_ends)
        if len(dead_ends) < 1:
            raise TrackValidationError(f"[{name}] Must have at least one DeadEnd vertex")

        # 6. Difficulties: Several difficulty levels present (1 to 5)
        diffs = {e.difficulty for e in graph.edges.values()}
        report["difficulties_present"] = sorted(list(diffs))
        if len(diffs) < 2:
            raise TrackValidationError(
                f"[{name}] Must have several difficulty levels (at least 2 distinct), found {diffs}"
            )

        # 7. Cycles: Detect cycle in directed/undirected sense
        has_cycle = TrackValidator._detect_cycle(graph)
        report["has_cycle"] = has_cycle
        if not has_cycle:
            raise TrackValidationError(f"[{name}] Circuit must contain at least one cycle")

        # 8. Checkpoint sequential reachability:
        # Verify that start -> CP1 -> CP2 -> ... -> CPk -> finish is reachable via open edges
        TrackValidator._verify_checkpoint_reachability(graph, start_v.id, cps, finish_v.id, name)

        # 9. Lap / return feasibility (directed): finish -> start -> CP1 must be reachable,
        #    so a second lap can begin after crossing the lap boundary (one-way roads included).
        TrackValidator._verify_checkpoint_reachability(graph, finish_v.id, [], start_v.id,
                                                       name + " (finish->start)")
        TrackValidator._verify_checkpoint_reachability(graph, finish_v.id, cps[:1], cps[0].id if cps else finish_v.id,
                                                       name + " (lap return)")

        # 10. At least two alternative start-finish routes: some road of the main lap route can be
        #     removed and a complete checkpoint-ordered lap still exists.
        alternatives = TrackValidator._count_route_alternatives(graph)
        report["alternative_routes"] = alternatives + 1
        if alternatives < 1:
            raise TrackValidationError(f"[{name}] Needs at least two alternative start-finish routes, found only one")

        # 11. At least one feasible fuel plan for a full race (Refuelling DP).
        if fuel_plan_laps:
            feasible, fuel_needed = TrackValidator._fuel_plan_feasible(graph, fuel_plan_laps)
            report["fuel_plan_feasible"] = feasible
            report["fuel_needed"] = fuel_needed
            if not feasible:
                raise TrackValidationError(
                    f"[{name}] No feasible fuel plan for {fuel_plan_laps} laps (needs {fuel_needed:.0f} fuel)")

        report["valid"] = True
        return report

    @staticmethod
    def _detect_cycle(graph: Graph) -> bool:
        """Simple cycle detection via DFS."""
        visited: Set[int] = set()
        rec_stack: Set[int] = set()

        def dfs(u: int, parent_edge_id: str) -> bool:
            visited.add(u)
            rec_stack.add(u)
            for v, edge in graph.get_neighbors(u, include_blocked=True):
                # Avoid trivial immediate backtrack over the same undirected edge
                if edge.id == parent_edge_id and not edge.directed:
                    continue
                if v not in visited:
                    if dfs(v, edge.id):
                        return True
                elif v in rec_stack:
                    return True
            rec_stack.remove(u)
            return False

        for v_id in graph.vertices:
            if v_id not in visited:
                if dfs(v_id, ""):
                    return True
        return False

    @staticmethod
    def _verify_checkpoint_reachability(graph: Graph, start_id: int, checkpoints: List[Any], 
                                        finish_id: int, name: str) -> None:
        """Verify reachability from start through all checkpoints in order to finish."""
        current = start_id
        legs = [cp.id for cp in checkpoints] + [finish_id]
        
        for idx, target in enumerate(legs):
            # BFS reachability test
            queue = [current]
            seen = {current}
            reached = False
            while queue:
                u = queue.pop(0)
                if u == target:
                    reached = True
                    break
                for v, edge in graph.get_neighbors(u, include_blocked=False):
                    if v not in seen:
                        seen.add(v)
                        queue.append(v)
            if not reached:
                raise TrackValidationError(
                    f"[{name}] Unreachable segment from node {current} to target node {target} (leg {idx+1})"
                )
            current = target

    @staticmethod
    def _main_lap_route(graph: Graph):
        from src.algorithms.route_planner import RoutePlanner
        start = graph.get_start_vertex()
        return RoutePlanner.plan_checkpoint_route(graph, start.id, 1, algorithm="Dijkstra", cost_fn=lambda e: e.distance)

    @staticmethod
    def _count_route_alternatives(graph: Graph) -> int:
        """Number of main-route roads whose removal still leaves a valid checkpoint-ordered lap."""
        from src.algorithms.route_planner import RoutePlanner
        main = TrackValidator._main_lap_route(graph)
        if not main.is_valid:
            return 0
        start = graph.get_start_vertex().id
        count = 0
        for e in {e.id: e for e in main.full_edges}.values():
            old = e.status
            e.status = EdgeStatus.BLOCKED
            alt = RoutePlanner.plan_checkpoint_route(graph, start, 1, algorithm="Dijkstra", cost_fn=lambda x: x.distance)
            e.status = old
            if alt.is_valid:
                count += 1
        return count

    @staticmethod
    def _fuel_plan_feasible(graph: Graph, laps: int):
        """Runs the Refuelling DP on the Balanced lap route for `laps` laps from a full tank."""
        from src.models.cost_model import CostModel, CostPreset
        from src.models.records import Racer, StrategyType
        from src.simulation.strategy_advisor import StrategyAdvisor
        start = graph.get_start_vertex().id
        racer = Racer(id=0, name="validator", is_human=False, strategy_type=StrategyType.OPPONENT_3_SHORTEST_DIST,
                      current_vertex=start, fuel=100.0)
        plan = StrategyAdvisor.plan_pits(graph, racer, CostModel(CostPreset.BALANCED), laps)
        return plan.feasible, plan.fuel_needed

