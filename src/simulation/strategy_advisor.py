"""
Strategy Advisor Module
Puts Act 3 (Dynamic Programming and Greedy) to work inside the actual race.

1. Waypoint insertion
   Every optional stop (fuel station or nitro pickup) is attached to the route leg
   (checkpoint k -> checkpoint k+1) where visiting it costs the least extra time.
   The racer's checkpoint-aware route then visits it as a `via` waypoint, so the
   mandatory checkpoint order is never broken.

2. Nitro pickups: 0/1 Knapsack (Problem A)
   item i   = an active nitro pickup
   cost c_i = detour time in whole seconds (scaling unit: 1 s, rounded up; 0 if on the route)
   value v_i= NET seconds gained = time one charge saves - detour time.
              One charge = 1.5x speed for 4 s, so it saves 4 x (1.5 - 1) = 2.0 s whenever at least
              6 s of driving remain (less near the finish). A pickup whose detour costs more than that
              is a net loss and is NOT offered to the DP or greedy (kept in `candidates` for display).
   budget B = detour seconds the player allows per lap (briefing setting)
   The same items are also solved with the greedy ratio heuristic for comparison.
   Capacity: free nitro slots (3 minus charges held) is a second constraint inside the DP
   (dp[i][b][c], see KnapsackDP.solve(max_items=...)), so plans can never exceed capacity.

3. Refuelling: Refuelling DP (Problem B)
   Stops = current position, every fuel station occurrence over the remaining laps, finish.
   d_j   = fuel along the racer's own preset route between consecutive stops, rounded UP to
           whole fuel units (scaling unit: 1 fuel unit; state space = (m+1) x (C+1) = (m+1) x 101).
           The leg after a station is lifted to the direct-leg fuel when that is larger, so the
           requirement is conservative whether or not the racer actually stops.
   stop time = documented fixed stop time (5 s) + that station's detour time.
   Decisions are mapped back to "buy X units at station S on lap L"; the race engine then
   routes the racer through S and buys exactly X (capped by tank capacity and 40/stop).
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from src.simulation.car_physics import CarPhysics
from src.models.graph import Graph, VertexType, Edge
from src.models.cost_model import CostModel, CostPreset
from src.models.records import Racer
from src.algorithms.dijkstra import Dijkstra
from src.algorithms.route_planner import RoutePlanner, RoutePlan
from src.algorithms.knapsack_dp import KnapsackDP, KnapsackItem, KnapsackResult
from src.algorithms.greedy_planner import GreedyPlanner
from src.algorithms.refuel_dp import RefuelDP, RouteStop, RefuelPlan

TANK_CAPACITY = 100
MAX_PURCHASE = 40
NITRO_CAPACITY = 3
FIXED_STOP_TIME = 5.0
NITRO_SPEED = 1.5
DEFAULT_NITRO_BUDGET = 20
MAX_STATION_DETOUR = 30.0   # seconds; stations further off the racing line are not planned


@dataclass
class Insertion:
    """Where an optional stop is attached to the route and what it costs."""
    vertex_id: int
    via_key: int          # checkpoint order it is visited BEFORE (K+1 = before the finish)
    leg_index: int        # 1-based leg index into the anchor list
    detour_time: float    # extra seconds compared with the direct leg
    fuel_to: float        # fuel from the leg start to the stop
    fuel_from: float      # fuel from the stop to the leg end
    direct_fuel: float    # fuel of the direct leg (no stop)


@dataclass
class NitroPlan:
    items: List[KnapsackItem]
    dp: KnapsackResult
    greedy: KnapsackResult
    budget: int
    free_slots: int
    selected_vertices: List[int] = field(default_factory=list)
    insertions: Dict[int, Insertion] = field(default_factory=dict)
    # every active pickup considered: vertex, gross saving, detour seconds, net gain (may be negative)
    candidates: List[Dict[str, float]] = field(default_factory=list)
    forced: List[int] = field(default_factory=list)      # pickups added because the player chose them


@dataclass
class PitPlan:
    feasible: bool
    refuel: RefuelPlan
    stops: List[RouteStop]
    stop_meta: List[Tuple[int, Optional[int]]]          # (lap index, station id or None)
    lap_targets: List[Dict[int, float]]                 # per remaining lap: station -> units to buy
    insertions_by_lap: List[Dict[int, Insertion]]
    fuel_needed: float                                  # total fuel to finish (sum of d_j)
    laps_remaining: int


class StrategyAdvisor:
    """Stateless helpers shared by the player strategy and the computer opponents."""

    # ------------------------------------------------------------------
    # Route anchors and leg metrics
    # ------------------------------------------------------------------
    @staticmethod
    def anchors(graph: Graph, start_vertex: int, next_cp: int) -> List[Tuple[int, Optional[int]]]:
        """[(start, None), (cp_n, n), ..., (cp_K, K), (finish, K+1)]"""
        cps = graph.get_checkpoints()
        out: List[Tuple[int, Optional[int]]] = [(start_vertex, None)]
        for cp in cps:
            if cp.checkpoint_order >= next_cp:
                out.append((cp.id, cp.checkpoint_order))
        finish = graph.get_finish_vertex()
        if finish is not None:
            out.append((finish.id, len(cps) + 1))
        return out

    @staticmethod
    def _leg_full(graph: Graph, a: int, b: int, model: CostModel, cache: Dict) -> Tuple[bool, float, float, List[int]]:
        """(found, time, fuel, path) of the preset-optimal path a -> b."""
        key = (a, b)
        if key not in cache:
            if a == b:
                cache[key] = (True, 0.0, 0.0, [a])
            else:
                r = Dijkstra.find_path(graph, a, b, cost_model=model)
                cache[key] = (r.found, r.total_time, r.total_fuel, list(r.path))
        return cache[key]

    @classmethod
    def _leg(cls, graph: Graph, a: int, b: int, model: CostModel, cache: Dict) -> Tuple[bool, float, float]:
        found, t, f, _ = cls._leg_full(graph, a, b, model, cache)
        return found, t, f

    @classmethod
    def best_insertion(cls, graph: Graph, anchors: List[Tuple[int, Optional[int]]], vertex_id: int,
                       model: CostModel, cache: Optional[Dict] = None) -> Optional[Insertion]:
        """Leg where visiting vertex_id adds the least time (ties: earliest leg)."""
        cache = {} if cache is None else cache
        best: Optional[Insertion] = None
        for k in range(1, len(anchors)):
            a, b = anchors[k - 1][0], anchors[k][0]
            ok_d, t_d, f_d = cls._leg(graph, a, b, model, cache)
            ok_1, t_1, f_1, path_1 = cls._leg_full(graph, a, vertex_id, model, cache)
            ok_2, t_2, f_2 = cls._leg(graph, vertex_id, b, model, cache)
            if not (ok_d and ok_1 and ok_2):
                continue
            # Reaching the stop must not pass the leg's own checkpoint first (it would be
            # crossed before the stop and the stop would fall into the following leg).
            if b != vertex_id and b in path_1[1:]:
                continue
            detour = max(0.0, t_1 + t_2 - t_d)
            if best is None or detour < best.detour_time - 1e-9:
                best = Insertion(vertex_id=vertex_id, via_key=anchors[k][1], leg_index=k,
                                 detour_time=detour, fuel_to=f_1, fuel_from=f_2, direct_fuel=f_d)
        return best

    # ------------------------------------------------------------------
    # Nitro: 0/1 Knapsack DP vs. Greedy
    # ------------------------------------------------------------------
    @classmethod
    def plan_nitro(cls, graph: Graph, racer: Racer, model: CostModel,
                   budget: int = DEFAULT_NITRO_BUDGET) -> NitroPlan:
        anchors = cls.anchors(graph, racer.current_vertex, racer.next_checkpoint)
        base = RoutePlanner.plan_checkpoint_route(graph, racer.current_vertex, racer.next_checkpoint,
                                                  algorithm="Dijkstra", cost_model=model)
        # Leg-ordered edges so we know which edges remain after each leg
        leg_edges: List[List[Edge]] = [leg.edges for leg in base.legs] if base.is_valid else []
        free = max(0, NITRO_CAPACITY - racer.nitro_charges)
        cache: Dict = {}
        items: List[KnapsackItem] = []
        insertions: Dict[int, Insertion] = {}
        candidates: List[Dict[str, float]] = []

        for v in sorted(graph.vertices.values(), key=lambda x: x.id):
            if v.type != VertexType.NITRO_PICKUP or not v.active:
                continue
            ins = cls.best_insertion(graph, anchors, v.id, model, cache)
            if ins is None:
                continue
            remaining = [e for legs in leg_edges[ins.leg_index - 1:] for e in legs]
            drive_left = sum(e.effective_time for e in remaining) / CarPhysics.speed_factor(racer)
            n_speed = CarPhysics.nitro_speed(racer)
            boosted = min(CarPhysics.nitro_duration(racer), drive_left / n_speed)
            saving = round(boosted * (n_speed - 1.0), 1)                # exact 4 s window rule
            detour = 0.0 if ins.detour_time < 0.05 else ins.detour_time
            cost = int(math.ceil(detour))
            net = round(saving - detour, 1)
            candidates.append({"vertex_id": v.id, "saving": saving, "detour": round(detour, 1), "net": net})
            insertions[v.id] = ins                                      # kept: the player may still choose it
            if net <= 0:
                continue                                                # a net loss is never RECOMMENDED
            items.append(KnapsackItem(id=f"N{v.id}", name=f"Nitro pickup {v.id}", cost=cost,
                                      benefit=net, vertex_id=v.id))

        # Two constraints modelled explicitly: detour budget AND free nitro slots (capacity 3)
        dp = KnapsackDP.solve(items, budget=budget, max_items=free)
        greedy = GreedyPlanner.solve(items, budget=budget, max_items=free)
        # Greedy is a heuristic, not an optimality guarantee, so the actual nitro plan (selected_vertices,
        # which drives the racer's via-waypoints) is taken from the optimal DP. Greedy's result is kept
        # in the plan and shown in the briefing as a comparison/decision-support alternative (same
        # implementation, invoked in the gameplay planning path - not a detached demo).
        return NitroPlan(items=items, dp=dp, greedy=greedy, budget=budget, free_slots=free,
                         selected_vertices=[it.vertex_id for it in dp.selected_items], insertions=insertions,
                         candidates=candidates)

    # ------------------------------------------------------------------
    # Refuelling DP over the remaining race
    # ------------------------------------------------------------------
    @classmethod
    def plan_pits(cls, graph: Graph, racer: Racer, model: CostModel, laps_remaining: int) -> PitPlan:
        finish = graph.get_finish_vertex()
        stations = [v for v in sorted(graph.vertices.values(), key=lambda x: x.id)
                    if v.type == VertexType.FUEL_STATION]
        cache: Dict = {}
        stops: List[RouteStop] = []
        meta: List[Tuple[int, Optional[int]]] = []
        insertions_by_lap: List[Dict[int, Insertion]] = []

        def add_stop(vertex_id: int, name: str, is_station: bool, active: bool, detour: float,
                     lap: int, station: Optional[int]):
            stops.append(RouteStop(stop_index=len(stops), vertex_id=vertex_id, name=name,
                                   is_station=is_station, is_active=active, fuel_to_next=0.0,
                                   detour_time=detour))
            meta.append((lap, station))

        add_stop(racer.current_vertex, "Current position", False, True, 0.0, 0, None)
        acc = 0.0  # fuel accumulated since the last stop
        total_fuel = 0.0
        ff = CarPhysics.fuel_factor(racer)      # 1.0 except for a player practice setting

        for lap in range(max(1, laps_remaining)):
            if lap == 0:
                anchors = cls.anchors(graph, racer.current_vertex, racer.next_checkpoint)
            else:
                anchors = cls.anchors(graph, finish.id, 1)
            lap_ins: Dict[int, Insertion] = {}
            for st in stations:
                ins = cls.best_insertion(graph, anchors, st.id, model, cache)
                if ins is not None and ins.detour_time <= MAX_STATION_DETOUR:
                    lap_ins[st.id] = ins
            insertions_by_lap.append(lap_ins)

            for k in range(1, len(anchors)):
                a, b = anchors[k - 1][0], anchors[k][0]
                here = sorted((ins for ins in lap_ins.values() if ins.leg_index == k),
                              key=lambda ins: ins.fuel_to)
                _, _, direct = cls._leg(graph, a, b, model, cache)
                direct *= ff
                if not here:
                    acc += direct
                    total_fuel += direct
                    continue
                prev = a
                spent = 0.0
                for ins in here:
                    _, _, f_seg = cls._leg(graph, prev, ins.vertex_id, model, cache)
                    f_seg *= ff
                    acc += f_seg
                    spent += f_seg
                    stops[-1].fuel_to_next = float(math.ceil(acc + 0.25))
                    st_v = graph.get_vertex(ins.vertex_id)
                    add_stop(ins.vertex_id, f"Lap {racer.laps_completed + lap + 1} - Fuel {ins.vertex_id}",
                             True, st_v.active, ins.detour_time, lap, ins.vertex_id)
                    acc = 0.0
                    prev = ins.vertex_id
                _, _, f_last = cls._leg(graph, prev, b, model, cache)
                f_last *= ff
                f_last = max(f_last, direct - spent)  # conservative if the racer skips the stop
                acc += f_last
                total_fuel += max(direct, spent + f_last)

        stops[-1].fuel_to_next = float(math.ceil(acc + 0.25))
        add_stop(finish.id, "Finish", False, True, 0.0, max(0, laps_remaining - 1), None)
        stops[-1].fuel_to_next = 0.0

        refuel = RefuelDP.solve(stops, initial_fuel=int(math.floor(racer.fuel)),
                                tank_capacity=TANK_CAPACITY, max_purchase=MAX_PURCHASE,
                                fixed_stop_time=FIXED_STOP_TIME)
        lap_targets: List[Dict[int, float]] = [dict() for _ in range(max(1, laps_remaining))]
        if refuel.is_feasible:
            for d in refuel.decisions:
                lap, station = meta[d.stop_index]
                if station is not None and d.fuel_purchased > 0:
                    lap_targets[lap][station] = d.fuel_purchased
        return PitPlan(feasible=refuel.is_feasible, refuel=refuel, stops=stops, stop_meta=meta,
                       lap_targets=lap_targets, insertions_by_lap=insertions_by_lap,
                       fuel_needed=sum(s.fuel_to_next for s in stops), laps_remaining=laps_remaining)

    # ------------------------------------------------------------------
    # Applying plans to a racer
    # ------------------------------------------------------------------
    @classmethod
    def apply_lap_strategy(cls, graph: Graph, racer: Racer, preset: CostPreset, laps_remaining: int,
                           nitro_budget: int = DEFAULT_NITRO_BUDGET,
                           forced_pickups: Optional[List[int]] = None) -> Tuple[NitroPlan, PitPlan]:
        """Plans nitro pickups (Knapsack DP) and pit stops (Refuel DP) for the racer's current lap."""
        model = CostModel(preset=preset)
        nitro = cls.plan_nitro(graph, racer, model, budget=nitro_budget)
        pits = cls.plan_pits(graph, racer, model, laps_remaining)

        via: Dict[int, List[Tuple[float, int]]] = {}
        targets: Dict[int, float] = {}
        if pits.feasible:
            for st, amount in pits.lap_targets[0].items():
                ins = pits.insertions_by_lap[0].get(st)
                if ins is not None:
                    via.setdefault(ins.via_key, []).append((ins.fuel_to, st))
                    targets[st] = amount
        else:
            # Infeasible plan: best-effort recovery = fill up at the earliest station this lap
            ins_list = sorted(pits.insertions_by_lap[0].values(), key=lambda i: (i.leg_index, i.detour_time))
            for ins in ins_list[:1]:
                if graph.get_vertex(ins.vertex_id).active:
                    via.setdefault(ins.via_key, []).append((ins.fuel_to, ins.vertex_id))
                    targets[ins.vertex_id] = float(MAX_PURCHASE)
        for v_id in nitro.selected_vertices:
            ins = nitro.insertions[v_id]
            via.setdefault(ins.via_key, []).append((ins.fuel_to, v_id))
        # Pickups the player chose themselves (briefing / GRAB NITRO): visited even at a net loss,
        # but never beyond the 3-charge capacity and only while the pickup is active.
        room = max(0, NITRO_CAPACITY - racer.nitro_charges) - len(nitro.selected_vertices)
        nitro.forced = []
        for v_id in sorted(set(forced_pickups or [])):
            if room <= 0 or v_id in nitro.selected_vertices or v_id not in nitro.insertions:
                continue
            ins = nitro.insertions[v_id]
            via.setdefault(ins.via_key, []).append((ins.fuel_to, v_id))
            nitro.forced.append(v_id)
            room -= 1

        racer.plan_via = {k: [v for _, v in sorted(lst)] for k, lst in via.items()}
        racer.pit_targets = targets
        return nitro, pits

    @classmethod
    def request_manual_pickup(cls, graph: Graph, racer: Racer, preset: CostPreset) -> Tuple[Optional[int], str]:
        """Player pressed GRAB NITRO: route through the active pickup with the smallest detour this lap."""
        if racer.nitro_charges >= NITRO_CAPACITY:
            return None, "full"
        model = CostModel(preset=preset)
        anchors = cls.anchors(graph, racer.current_vertex, racer.next_checkpoint)
        cache: Dict = {}
        best: Optional[Insertion] = None
        for v in graph.vertices.values():
            if v.type != VertexType.NITRO_PICKUP or not v.active or v.id == racer.current_vertex:
                continue
            ins = cls.best_insertion(graph, anchors, v.id, model, cache)
            if ins and (best is None or (ins.detour_time, ins.leg_index) < (best.detour_time, best.leg_index)):
                best = ins
        if best is None:
            return None, "none"
        lst = racer.plan_via.setdefault(best.via_key, [])
        if best.vertex_id not in lst:
            lst.insert(0, best.vertex_id)
        if best.vertex_id not in racer.forced_pickups:
            racer.forced_pickups.append(best.vertex_id)
        return best.vertex_id, f"{best.detour_time:.1f}"

    @classmethod
    def request_manual_pit(cls, graph: Graph, racer: Racer, preset: CostPreset) -> Optional[int]:
        """Player pressed PIT: add the earliest reachable active station on this lap (fill up)."""
        model = CostModel(preset=preset)
        anchors = cls.anchors(graph, racer.current_vertex, racer.next_checkpoint)
        cache: Dict = {}
        best: Optional[Insertion] = None
        for v in graph.vertices.values():
            if v.type != VertexType.FUEL_STATION or not v.active:
                continue
            ins = cls.best_insertion(graph, anchors, v.id, model, cache)
            if ins and (best is None or (ins.leg_index, ins.detour_time) < (best.leg_index, best.detour_time)):
                best = ins
        if best is None:
            return None
        lst = racer.plan_via.setdefault(best.via_key, [])
        if best.vertex_id not in lst:
            lst.insert(0, best.vertex_id)
        racer.pit_targets[best.vertex_id] = float(MAX_PURCHASE)
        return best.vertex_id

    @staticmethod
    def first_station_for(graph: Graph, racer: Racer, model: CostModel, nearest: bool,
                          max_fuel: Optional[float] = None, allow_far: bool = False,
                          exclude: Optional[int] = None) -> Optional[Insertion]:
        """
        Opponent refuelling target (Section 4.4):
          nearest=False -> 'first eligible station' = earliest leg along the route (ties: smaller detour)
          nearest=True  -> 'nearest reachable station' = smallest detour time
        """
        anchors = StrategyAdvisor.anchors(graph, racer.current_vertex, racer.next_checkpoint)
        cache: Dict = {}
        best: Optional[Insertion] = None
        for v in sorted(graph.vertices.values(), key=lambda x: x.id):
            if v.type != VertexType.FUEL_STATION or not v.active or v.id == exclude:
                continue
            if max_fuel is not None:
                reach = Dijkstra.find_path(graph, racer.current_vertex, v.id,
                                           cost_fn=lambda e: e.effective_fuel_cost)
                if not reach.found or reach.total_fuel > max_fuel:
                    continue  # not eligible: cannot be reached on the fuel left
            ins = StrategyAdvisor.best_insertion(graph, anchors, v.id, model, cache)
            if ins is None or (not allow_far and ins.detour_time > MAX_STATION_DETOUR):
                continue
            key = (ins.detour_time, ins.leg_index) if nearest else (ins.leg_index, ins.detour_time)
            if best is None or key < ((best.detour_time, best.leg_index) if nearest else (best.leg_index, best.detour_time)):
                best = ins
        return best
