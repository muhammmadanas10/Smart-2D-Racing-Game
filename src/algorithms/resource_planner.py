"""
Unified Resource Planner Module
Integrates 0/1 Knapsack DP (for Nitro pickups) and Refuelling DP (for Fuel Stations)
into racer gameplay decision making.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Optional, Any, Tuple
from src.models.graph import Graph, VertexType
from src.models.records import Racer
from src.algorithms.route_planner import RoutePlan
from src.algorithms.knapsack_dp import KnapsackDP, KnapsackItem, KnapsackResult
from src.algorithms.greedy_planner import GreedyPlanner
from src.algorithms.refuel_dp import RefuelDP, RouteStop, RefuelPlan
from src.algorithms.dijkstra import Dijkstra


@dataclass
class ResourceRecommendation:
    racer_id: int
    knapsack_result: KnapsackResult
    refuel_plan: RefuelPlan

    def to_dict(self) -> Dict[str, Any]:
        return {
            "racer_id": self.racer_id,
            "knapsack": self.knapsack_result.to_dict(),
            "refuel": self.refuel_plan.to_dict(),
        }


class ResourcePlanner:
    """Recommends optimal nitro pickups and refueling stops for racers."""

    @staticmethod
    def extract_pickup_items(graph: Graph, active_path: List[int]) -> List[KnapsackItem]:
        """
        Scans for active Nitro pickups on or directly adjacent to the route.
        Assigns integer detour cost c_i and speed boost benefit v_i.
        """
        items: List[KnapsackItem] = []
        path_set = set(active_path)

        for v_id, v in graph.vertices.items():
            if v.type == VertexType.NITRO_PICKUP and v.active:
                if v_id in path_set:
                    # On path: zero detour cost, maximum benefit
                    items.append(KnapsackItem(
                        id=f"nitro_{v_id}",
                        name=f"Direct Nitro #{v_id}",
                        cost=0,
                        benefit=30.0,
                        vertex_id=v_id,
                    ))
                else:
                    # Adjacent detour: cost represents scaled detour travel time
                    min_dist = min((v.distance_to(graph.get_vertex(p_id)) for p_id in active_path), default=100.0)
                    cost = max(1, int(round(min_dist / 20.0)))
                    items.append(KnapsackItem(
                        id=f"nitro_{v_id}",
                        name=f"Detour Nitro #{v_id}",
                        cost=cost,
                        benefit=25.0,
                        vertex_id=v_id,
                    ))
        return items

    @staticmethod
    def extract_route_stops(graph: Graph, route_plan: RoutePlan) -> List[RouteStop]:
        """
        Extracts ordered fuel stations and destination along the route plan.
        Detects both stations directly on the path and eligible stations
        on adjacent pit/service bypass loops along the route.
        Computes fuel burned d_j between consecutive stops using exact path routing.
        """
        if not route_plan.full_path:
            return []

        path = route_plan.full_path
        start_id = path[0]
        finish_id = path[-1]

        # Find fuel stations accessible along the route
        station_vertices = [v for v in graph.vertices.values() if v.type == VertexType.FUEL_STATION]

        station_positions: List[Tuple[int, int, bool]] = []
        for station in station_vertices:
            if station.id in path:
                idx = path.index(station.id)
                station_positions.append((idx, station.id, station.active))
            else:
                # Check if station connects to any path node
                for u in path:
                    nbrs = [n for n, _ in graph.get_neighbors(u, include_blocked=False)]
                    if station.id in nbrs:
                        idx = path.index(u)
                        station_positions.append((idx, station.id, station.active))
                        break

        # Sort by appearance index along the track
        station_positions.sort(key=lambda x: x[0])

        ordered_stops_info: List[Tuple[int, str, bool, bool]] = [(start_id, "Start", False, True)]
        for _, s_id, is_act in station_positions:
            ordered_stops_info.append((s_id, f"Station_{s_id}", True, is_act))
        ordered_stops_info.append((finish_id, "Finish", False, True))

        stops: List[RouteStop] = []
        for j in range(len(ordered_stops_info)):
            v_id, name, is_station, is_active = ordered_stops_info[j]
            fuel_to_next = 0.0
            if j < len(ordered_stops_info) - 1:
                next_id = ordered_stops_info[j + 1][0]
                leg = Dijkstra.find_path(graph, v_id, next_id, cost_fn=lambda e: e.effective_fuel_cost)
                fuel_to_next = leg.total_fuel if leg.found else 999.0

            stops.append(RouteStop(
                stop_index=j,
                vertex_id=v_id,
                name=name,
                is_station=is_station,
                is_active=is_active,
                fuel_to_next=fuel_to_next,
            ))

        return stops

    @staticmethod
    def recommend(graph: Graph,
                  racer: Racer,
                  route_plan: RoutePlan,
                  detour_budget: int = 10,
                  use_greedy: bool = False) -> ResourceRecommendation:
        """Generates comprehensive resource recommendations."""
        # 1. Knapsack pickup planning
        items = ResourcePlanner.extract_pickup_items(graph, route_plan.full_path)
        if use_greedy:
            knapsack_res = GreedyPlanner.solve(items, budget=detour_budget)
        else:
            knapsack_res = KnapsackDP.solve(items, budget=detour_budget)

        # 2. Refuelling DP planning
        stops = ResourcePlanner.extract_route_stops(graph, route_plan)
        refuel_plan = RefuelDP.solve(stops, initial_fuel=int(racer.fuel))

        return ResourceRecommendation(
            racer_id=racer.id,
            knapsack_result=knapsack_res,
            refuel_plan=refuel_plan,
        )
