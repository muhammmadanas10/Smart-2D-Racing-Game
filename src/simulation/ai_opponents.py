"""
Deterministic Computer Opponents Controller Module
Implements Section 4.4 (no learning, no randomness - same inputs always give the same moves).

Opponent 1 - Fixed main route
    The main route is computed ONCE at race start (minimum-distance checkpoint route that uses
    no shortcuts) and stored on the racer. The racer follows it vertex by vertex.
    Blocked-road response (documented fixed detour): shortest-distance path to the next vertex
    of the stored route; if none exists, wait (recovery policy in the race engine).
    Refuelling: below 25% fuel, the FIRST eligible station along the route.

Opponent 2 - Shortcut user
    Plans the checkpoint route with every OPEN designated shortcut discounted to 35% of its
    distance, so it uses a shortcut whenever one is open and legal (never skipping a checkpoint).
    If a shortcut closes, the same planner naturally falls back to the main road.
    Refuelling: below 25% fuel, the FIRST eligible station along the route.

Opponent 3 - Minimum total distance
    Recomputes the minimum-distance checkpoint route at every vertex (so closures are handled
    by recomputation). Refuelling: below 25% fuel, the NEAREST reachable station.

Player (strategist)
    The car drives the A* route for the selected cost preset, visiting the planned pit stops and
    nitro pickups (DP plans from StrategyAdvisor) as via-waypoints. A player-chosen detour or a
    "hold position" decision overrides this until it is completed.
"""

from __future__ import annotations
from types import SimpleNamespace
from typing import Optional, Tuple, List, Dict
from src.simulation.car_physics import CarPhysics
from src.models.graph import Graph, Edge, VertexType
from src.models.cost_model import CostModel, CostPreset
from src.models.records import Racer, StrategyType
from src.algorithms.dijkstra import Dijkstra
from src.algorithms.route_planner import RoutePlanner
from src.simulation.strategy_advisor import StrategyAdvisor

LOW_FUEL_THRESHOLD = 25.0
SHORTCUT_DISCOUNT = 0.35


def _distance(e: Edge) -> float:
    return e.distance


def _no_shortcut_distance(e: Edge) -> float:
    return e.distance if not e.is_shortcut else 1e9


def _shortcut_preferring(e: Edge) -> float:
    return e.distance * (SHORTCUT_DISCOUNT if e.is_shortcut else 1.0)


class AIOpponents:
    """Deterministic decision-making for the 3 computer opponents and the player's strategist car."""

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    @staticmethod
    def compute_fixed_route(graph: Graph) -> List[int]:
        """Opponent 1's stored main route: start -> CP1..CPk -> finish (no shortcuts, min distance)."""
        start = graph.get_start_vertex()
        plan = RoutePlanner.plan_checkpoint_route(graph, start.id, 1, algorithm="Dijkstra",
                                                  cost_fn=_no_shortcut_distance)
        return list(plan.full_path) if plan.is_valid else []

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    @classmethod
    def select_next_edge(cls,
                         graph: Graph,
                         racer: Racer,
                         current_next_cp: int,
                         human_preset: CostPreset = CostPreset.SPEED) -> Tuple[Optional[Edge], bool, bool]:
        """
        Returns (edge, use_nitro, wants_refuel). edge is None when the racer must wait.
        """
        low_fuel = cls.needs_fuel(graph, racer, current_next_cp)
        stype = racer.strategy_type

        if stype == StrategyType.HUMAN:
            edge = cls._decide_human(graph, racer, current_next_cp, human_preset)
            nitro = bool(racer.nitro_request and edge is not None)
        elif stype == StrategyType.OPPONENT_1_FIXED:
            edge, nitro = cls._decide_opponent_1(graph, racer, current_next_cp, low_fuel)
        elif stype == StrategyType.OPPONENT_2_SHORTCUT:
            edge, nitro = cls._decide_opponent_2(graph, racer, current_next_cp, low_fuel)
        elif stype == StrategyType.OPPONENT_3_SHORTEST_DIST:
            edge, nitro = cls._decide_opponent_3(graph, racer, current_next_cp, low_fuel)
        else:
            edge, nitro = cls._fallback_edge(graph, racer.current_vertex), False
        player_skipped = stype == StrategyType.HUMAN and racer.skip_fuel_lap == racer.laps_completed
        if not player_skipped:
            # (the player who declined fuel this lap drives at their own risk: no automatic diversion)
            edge, nitro = cls._fuel_guard(graph, racer, edge, nitro)
        wants_refuel = bool(racer.pit_targets or racer.pit_request) if stype == StrategyType.HUMAN else low_fuel
        return edge, nitro, wants_refuel

    @staticmethod
    def _fuel(e: Edge) -> float:
        return e.effective_fuel_cost

    FINISH_MARGIN = 3.0     # covers the extra fuel of a nitro window carried onto the next road

    @classmethod
    def _reaches_next_lap_station(cls, graph: Graph, racer: Racer, model: CostModel) -> bool:
        """
        True when this is not the final lap and the fuel in the tank covers: the rest of this lap
        (least-fuel checkpoint route) + the next lap up to its first eligible station + FINISH_MARGIN.
        Used so that 'first eligible station on route' looks across the lap line instead of sending
        the car backwards to a station it has already passed.
        """
        if racer.laps_target and racer.laps_completed >= racer.laps_target - 1:
            return False
        finish = graph.get_finish_vertex()
        if finish is None:
            return False
        rest = RoutePlanner.plan_checkpoint_route(graph, racer.current_vertex, racer.next_checkpoint,
                                                  algorithm="Dijkstra", cost_fn=cls._fuel)
        if not rest.is_valid:
            return False
        left = racer.fuel - rest.total_fuel
        ghost = SimpleNamespace(current_vertex=finish.id, next_checkpoint=1)
        ins = StrategyAdvisor.first_station_for(graph, ghost, model, nearest=False, max_fuel=left)
        if ins is None:
            return False
        anchors = StrategyAdvisor.anchors(graph, finish.id, 1)
        cache: Dict = {}
        before = sum(StrategyAdvisor._leg(graph, anchors[k - 1][0], anchors[k][0], model, cache)[2]
                     for k in range(1, ins.leg_index))
        return left >= before + ins.fuel_to + cls.FINISH_MARGIN

    @classmethod
    def _cannot_reach_next_station(cls, graph: Graph, racer: Racer, here: int) -> bool:
        """
        Look-ahead at a station (opponents): buy now if, without buying, the car could reach
        neither another eligible station on the rest of this lap nor the first one of next lap
        (final lap: the finish). Prevents the 25 % rule from stranding a car after it has
        passed the only station on its route with, say, 45 fuel left.
        """
        final = bool(racer.laps_target) and racer.laps_completed >= racer.laps_target - 1
        if final:
            plan = RoutePlanner.plan_checkpoint_route(graph, racer.current_vertex, racer.next_checkpoint,
                                                      algorithm="Dijkstra", cost_fn=cls._fuel)
            return not (plan.is_valid and racer.fuel >= plan.total_fuel + cls.FINISH_MARGIN)
        model = CostModel(preset=CostPreset.BALANCED)
        ahead = StrategyAdvisor.first_station_for(graph, racer, model, nearest=False,
                                                  max_fuel=racer.fuel - cls.FINISH_MARGIN, exclude=here)
        if ahead is not None:
            return False
        return not cls._reaches_next_lap_station(graph, racer, model)

    @classmethod
    def needs_fuel(cls, graph: Graph, racer: Racer, next_cp: int) -> bool:
        """
        Opponent low-fuel rule (deterministic): below LOW_FUEL_THRESHOLD the opponent heads for a
        station - unless it is on its final lap and the fuel it holds already reaches the finish
        (least-fuel checkpoint route + FINISH_MARGIN). Without that exception an opponent behind
        a station could loop: drive back, buy the 40-unit maximum, return below the threshold, repeat.
        """
        if racer.fuel >= LOW_FUEL_THRESHOLD:
            return False
        if racer.laps_target and racer.laps_completed >= racer.laps_target - 1:
            plan = RoutePlanner.plan_checkpoint_route(graph, racer.current_vertex, next_cp,
                                                      algorithm="Dijkstra", cost_fn=cls._fuel)
            if plan.is_valid and racer.fuel >= plan.total_fuel + cls.FINISH_MARGIN:
                return False
        return True

    @classmethod
    def _min_station_fuel(cls, graph: Graph, from_vertex: int) -> float:
        """Least fuel needed to reach any active station from a vertex (inf if none)."""
        best = float("inf")
        for v in graph.vertices.values():
            if v.type != VertexType.FUEL_STATION or not v.active:
                continue
            if v.id == from_vertex:
                return 0.0
            r = Dijkstra.find_path(graph, from_vertex, v.id, cost_fn=cls._fuel)
            if r.found:
                best = min(best, r.total_fuel)
        return best

    @classmethod
    def _fuel_guard(cls, graph: Graph, racer: Racer, edge: Optional[Edge], nitro: bool) -> Tuple[Optional[Edge], bool]:
        """
        Fuel reserve rule (identical for every racer): an edge may be started only if, after it,
        the racer can still reach an active fuel station - or, on the final lap, the finish.
          1) drop nitro if that alone makes the move safe;
          2) otherwise drive toward the active station reachable on the least fuel;
          3) if no station is reachable the racer continues and is DNF when the tank runs dry.
        """
        if edge is None:
            return None, False
        ff = CarPhysics.fuel_factor(racer)

        # Hysteresis for the reserve rule. Once an unsafe edge has sent the car to a station, the
        # NEXT edge back towards the route can look "safe" again, so the two verdicts alternate
        # and the car drives back and forth between the same two vertices (seen at the Alpine
        # finish line after the lap 1 line). Keep the committed stop until the pump is reached.
        if racer.fuel_diversion:
            for st_id in list(racer.pit_targets):
                st = graph.get_vertex(st_id)
                if (st is None or st.type != VertexType.FUEL_STATION or not st.active
                        or st_id == racer.current_vertex):
                    racer.pit_targets.pop(st_id, None)
                    continue
                path = Dijkstra.find_path(graph, racer.current_vertex, st_id, cost_fn=cls._fuel)
                if path.found and path.edges and path.total_fuel * ff <= racer.fuel + 1e-9:
                    return path.edges[0], False
                racer.pit_targets.pop(st_id, None)
            racer.fuel_diversion = False

        # Exact fuel for this road, including a boost carried over from the previous road
        cost = CarPhysics.fuel_for_edge(racer, edge, use_nitro=False)
        need = CarPhysics.fuel_for_edge(racer, edge, use_nitro=nitro)
        if racer.fuel >= need + 45.0:
            return edge, nitro  # plenty of fuel: no reserve check needed

        dest = edge.to_node if edge.from_node == racer.current_vertex else edge.from_node

        def safe(after: float) -> bool:
            if after < 0:
                return False
            dv = graph.get_vertex(dest)
            if dv.type == VertexType.FUEL_STATION and dv.active:
                return True
            if racer.laps_target and racer.laps_completed >= racer.laps_target - 1:
                ncp = racer.next_checkpoint + (1 if dv.checkpoint_order == racer.next_checkpoint else 0)
                plan = RoutePlanner.plan_checkpoint_route(graph, dest, ncp, algorithm="Dijkstra", cost_fn=cls._fuel)
                if plan.is_valid and after >= plan.total_fuel * ff:
                    return True
            return after >= cls._min_station_fuel(graph, dest) * ff

        if safe(racer.fuel - need):
            return edge, nitro
        if nitro and safe(racer.fuel - cost):
            return edge, False

        best = None
        for v in graph.vertices.values():
            if v.type != VertexType.FUEL_STATION or not v.active or v.id == racer.current_vertex:
                continue
            r = Dijkstra.find_path(graph, racer.current_vertex, v.id, cost_fn=cls._fuel)
            if r.found and r.edges and r.total_fuel * ff <= racer.fuel and (best is None or r.total_fuel < best[0]):
                best = (r.total_fuel, r.edges[0], v.id)
        if best is None:
            return edge, False
        racer.pit_targets[best[2]] = 40.0
        racer.fuel_diversion = True
        return best[1], False

    @staticmethod
    def refuel_amount(graph: Graph, racer: Racer, vertex_id: int) -> float:
        """How much the racer buys on arriving at a station (0 = drive through)."""
        v = graph.get_vertex(vertex_id)
        if v is None or v.type != VertexType.FUEL_STATION or not v.active:
            return 0.0
        if racer.strategy_type == StrategyType.HUMAN:
            if vertex_id in racer.pit_targets:
                return float(racer.pit_targets[vertex_id])
            if racer.pit_request:
                return 40.0
            return 0.0
        if vertex_id in racer.pit_targets or AIOpponents.needs_fuel(graph, racer, racer.next_checkpoint):
            return 40.0
        return 40.0 if AIOpponents._cannot_reach_next_station(graph, racer, vertex_id) else 0.0

    @staticmethod
    def on_arrival(graph: Graph, racer: Racer) -> None:
        """Updates route-following state after the racer reaches a new vertex."""
        cur = racer.current_vertex
        # Player waypoints / forced detour progress
        for key in list(racer.plan_via.keys()):
            lst = racer.plan_via[key]
            if cur in lst:
                lst.remove(cur)
            if not lst:
                del racer.plan_via[key]
        if racer.forced_path:
            if cur in racer.forced_path:
                racer.forced_path = racer.forced_path[racer.forced_path.index(cur) + 1:]
            if len(racer.forced_path) == 0:
                racer.forced_path = []
        # Opponent 1 stored-route pointer: jump to this vertex if it is just ahead on the route
        route = racer.fixed_route
        if route:
            n = len(route)
            for step in range(1, min(n, 8)):
                j = (racer.route_pointer + step) % n
                if route[j] == cur:
                    racer.route_pointer = j
                    break

    @staticmethod
    def normalize_via(graph: Graph, racer: Racer) -> None:
        """
        Keeps planned waypoints valid: waypoints whose checkpoint was already passed move to the
        next checkpoint; inactive service vertices (closed station, collected nitro) are dropped.
        """
        if not racer.plan_via:
            return
        fixed: Dict[int, List[int]] = {}
        for key in sorted(racer.plan_via):
            for v_id in racer.plan_via[key]:
                v = graph.get_vertex(v_id)
                if v is None or not v.active:
                    racer.pit_targets.pop(v_id, None)
                    continue
                k = max(key, racer.next_checkpoint)
                if v_id not in fixed.setdefault(k, []):
                    fixed[k].append(v_id)
        racer.plan_via = {k: lst for k, lst in fixed.items() if lst}

    # ------------------------------------------------------------------
    # Player
    # ------------------------------------------------------------------
    @classmethod
    def _decide_human(cls, graph: Graph, racer: Racer, next_cp: int, preset: CostPreset) -> Optional[Edge]:
        curr = racer.current_vertex
        if racer.hold_position:
            return None
        if racer.forced_path:
            nxt = racer.forced_path[0]
            for nb, edge in graph.get_neighbors(curr):
                if nb == nxt:
                    return edge
            racer.forced_path = []  # forced detour broken by a new closure: fall back to planning

        cls.normalize_via(graph, racer)
        model = CostModel(preset=preset)
        plan = RoutePlanner.plan_checkpoint_route(graph, curr, next_cp, algorithm="A*",
                                                  cost_model=model, via=racer.plan_via)
        if not (plan.is_valid and plan.full_edges) and racer.plan_via:
            # A planned waypoint became unreachable: drop the plan for this lap, keep racing
            racer.plan_via = {}
            plan = RoutePlanner.plan_checkpoint_route(graph, curr, next_cp, algorithm="A*", cost_model=model)
        if plan.is_valid and plan.full_edges:
            return plan.full_edges[0]
        return None

    # ------------------------------------------------------------------
    # Opponents
    # ------------------------------------------------------------------
    @classmethod
    def _refuel_route_edge(cls, graph: Graph, racer: Racer, next_cp: int, nearest: bool) -> Optional[Edge]:
        """
        Checkpoint-legal route that visits the chosen station before continuing.
        Eligible = active AND reachable on the fuel left in the tank.
        """
        # Keep driving to an already-chosen station (no flip-flopping between targets)
        for st_id in list(racer.pit_targets):
            st = graph.get_vertex(st_id)
            if st is None or not st.active or st_id == racer.current_vertex:
                racer.pit_targets.pop(st_id, None)
                continue
            path = Dijkstra.find_path(graph, racer.current_vertex, st_id, cost_fn=_distance)
            if path.found and path.edges:
                return path.edges[0]
            racer.pit_targets.pop(st_id, None)

        model = CostModel(preset=CostPreset.BALANCED)
        ins = StrategyAdvisor.first_station_for(graph, racer, model, nearest=nearest, max_fuel=racer.fuel)
        if ins is None and cls._reaches_next_lap_station(graph, racer, model):
            return None     # the first station ON ROUTE is early next lap: keep racing, do not turn back
        if ins is None:
            ins = StrategyAdvisor.first_station_for(graph, racer, model, nearest=True,
                                                    max_fuel=racer.fuel, allow_far=True)
        if ins is None or ins.vertex_id == racer.current_vertex:
            return None
        racer.pit_targets = {ins.vertex_id: 40.0}
        plan = RoutePlanner.plan_checkpoint_route(graph, racer.current_vertex, next_cp, algorithm="Dijkstra",
                                                  cost_fn=_distance, via={ins.via_key: [ins.vertex_id]})
        if plan.is_valid and plan.full_edges:
            return plan.full_edges[0]
        return None

    @classmethod
    def _decide_opponent_1(cls, graph: Graph, racer: Racer, next_cp: int, low_fuel: bool) -> Tuple[Optional[Edge], bool]:
        curr = racer.current_vertex
        if low_fuel:
            edge = cls._refuel_route_edge(graph, racer, next_cp, nearest=False)
            if edge is not None:
                return edge, False

        route = racer.fixed_route
        if not route:
            plan = RoutePlanner.plan_checkpoint_route(graph, curr, next_cp, algorithm="Dijkstra", cost_fn=_distance)
            return (plan.full_edges[0] if plan.is_valid and plan.full_edges else None), False

        target = route[(racer.route_pointer + 1) % len(route)]
        if route[racer.route_pointer] == curr:
            for nb, edge in graph.get_neighbors(curr):
                if nb == target and not edge.is_shortcut:
                    use_nitro = (edge.difficulty == 1 and edge.distance >= 120.0 and racer.fuel > 30.0)
                    return edge, use_nitro
        # Fixed detour: shortest open path back to the next stored-route vertex
        detour = Dijkstra.find_path(graph, curr, target, cost_fn=_distance)
        if detour.found and detour.edges:
            return detour.edges[0], False
        return None, False

    @classmethod
    def _decide_opponent_2(cls, graph: Graph, racer: Racer, next_cp: int, low_fuel: bool) -> Tuple[Optional[Edge], bool]:
        if low_fuel:
            edge = cls._refuel_route_edge(graph, racer, next_cp, nearest=False)
            if edge is not None:
                return edge, False
        # Take a shortcut that starts HERE whenever the shortcut-preferring checkpoint route uses it
        # (open + legal + leads forward); otherwise drive the main road (minimum distance).
        sc_plan = RoutePlanner.plan_checkpoint_route(graph, racer.current_vertex, next_cp,
                                                     algorithm="Dijkstra", cost_fn=_shortcut_preferring)
        if sc_plan.is_valid and sc_plan.full_edges and sc_plan.full_edges[0].is_shortcut:
            return sc_plan.full_edges[0], racer.fuel > 40.0
        plan = RoutePlanner.plan_checkpoint_route(graph, racer.current_vertex, next_cp,
                                                  algorithm="Dijkstra", cost_fn=_no_shortcut_distance)
        if not (plan.is_valid and plan.full_edges):
            plan = sc_plan
        if plan.is_valid and plan.full_edges:
            edge = plan.full_edges[0]
            return edge, (edge.distance >= 200.0 and racer.fuel > 40.0)
        return None, False

    @classmethod
    def _decide_opponent_3(cls, graph: Graph, racer: Racer, next_cp: int, low_fuel: bool) -> Tuple[Optional[Edge], bool]:
        if low_fuel:
            edge = cls._refuel_route_edge(graph, racer, next_cp, nearest=True)
            if edge is not None:
                return edge, False
        plan = RoutePlanner.plan_checkpoint_route(graph, racer.current_vertex, next_cp,
                                                  algorithm="Dijkstra", cost_fn=_distance)
        if plan.is_valid and plan.full_edges:
            edge = plan.full_edges[0]
            use_nitro = edge.distance >= 200.0 and racer.fuel > 35.0
            return edge, use_nitro
        return None, False

    @staticmethod
    def _fallback_edge(graph: Graph, curr: int) -> Optional[Edge]:
        for _, edge in graph.get_neighbors(curr, include_blocked=False):
            return edge
        return None
