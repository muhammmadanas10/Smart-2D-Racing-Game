"""
Central Race Simulation Engine Module
Implements Sections 4.2 - 4.6 as a deterministic discrete-event simulation:

- Each racer has its own clock (total_time). The engine always advances the racer with the
  smallest clock (ties: lower racer ID), after first applying every race event whose trigger
  time is <= that clock, in heap order (triggerTime, priority, insertionSequence).
- Checkpoint order is enforced (1..K); a lap counts only at the finish line after CP K.
- Fuel and nitro follow CarPhysics (same rules for the player and the opponents).
- Recovery policy (identical for all racers): a racer with no permitted edge WAITS in 1 s
  steps (waiting time counts toward elapsed time). After RECOVERY_TIMEOUT seconds of
  continuous waiting it is DNF ("stranded"). A racer without fuel for its next edge is DNF.
- Time limit: racers still running at time_limit_seconds stop and are classified as
  unfinished by laps, checkpoints, elapsed time, racer ID. Unfinished racers DO receive points
  for their classified position; DNF racers receive 0 points.
- Fastest-lap bonus: +1 point to the finisher with the fastest lap.

Every move produces a StepRecord with exact depart / arrive / ready times so the GUI can
animate the race faithfully without duplicating any game rule.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Optional, Any
from src.models.graph import Graph, VertexType, Edge, EdgeStatus
from src.models.cost_model import CostModel, CostPreset
from src.models.records import Racer, RaceResult, StrategyType, Event, EventType
from src.simulation.car_physics import CarPhysics
from src.simulation.ai_opponents import AIOpponents
from src.simulation.event_manager import EventManager
from src.simulation.strategy_advisor import StrategyAdvisor, NitroPlan, PitPlan, DEFAULT_NITRO_BUDGET
from src.algorithms.championship_sorter import ChampionshipSorter
from src.algorithms.route_planner import RoutePlanner, RoutePlan
from src.algorithms.dijkstra import Dijkstra

RECOVERY_TIMEOUT = 40.0
WAIT_STEP = 1.0


@dataclass
class RaceConfig:
    race_id: int = 1
    total_laps: int = 2
    time_limit_seconds: float = 900.0
    initial_nitro: int = 1
    initial_fuel: float = 100.0
    fastest_lap_bonus_points: int = 1
    human_preset: CostPreset = CostPreset.SPEED
    nitro_budget: int = DEFAULT_NITRO_BUDGET
    player_pickups: List[int] = field(default_factory=list)   # pickups chosen in the briefing
    auto_strategy: bool = True


@dataclass
class StepRecord:
    racer_id: int
    kind: str                    # "move" | "wait" | "dnf"
    from_vertex: int
    to_vertex: int
    edge_id: Optional[str]
    depart_time: float
    arrive_time: float
    ready_time: float            # arrive_time + pit-stop time
    used_nitro: bool = False
    fuel_before: float = 0.0
    fuel_on_arrival: float = 0.0
    fuel_after: float = 0.0
    refuel_amount: float = 0.0
    nitro_collected: bool = False
    checkpoint_passed: Optional[int] = None
    lap_completed: bool = False
    lap_time: Optional[float] = None
    race_finished: bool = False
    note: str = ""
    boost_start: Optional[float] = None   # race time the 1.5x window starts on this road
    boost_end: Optional[float] = None     # ... and ends (boost_end - boost_start <= 4 s)
    fired_mid_road: bool = False          # charge spent with the NITRO button while on this road


@dataclass
class RerouteOption:
    key: str
    label: str
    description: str
    path: List[int] = field(default_factory=list)
    time: float = 0.0
    distance: float = 0.0
    fuel: float = 0.0
    cost: float = 0.0
    recommended: bool = False


@dataclass
class RerouteDecision:
    edge_id: str
    created_at: float
    options: List[RerouteOption]


class RaceEngine:
    """Manages the full lifecycle of a single race on a circuit."""

    def __init__(self, graph: Graph, racers: List[Racer], config: Optional[RaceConfig] = None):
        self.graph = graph
        self.racers = racers
        self.config = config if config else RaceConfig()
        self.event_manager = EventManager(graph)

        self.current_sim_time: float = 0.0
        self.is_finished: bool = False
        self.results: List[RaceResult] = []
        self.total_mandatory_checkpoints: int = len(graph.get_checkpoints())
        self.timed_out: set = set()
        self.step_log: List[StepRecord] = []
        self.fired_events: List[Event] = []
        self.pending_decision: Optional[RerouteDecision] = None
        self.human_plan: Optional[RoutePlan] = None
        self.nitro_plan: Optional[NitroPlan] = None
        self.pit_plan: Optional[PitPlan] = None
        self._hold_edge: Optional[str] = None
        self.auto_reroutes: List = []      # (time, closed edge id) re-planned without asking

        start_v = graph.get_start_vertex()
        start_id = start_v.id if start_v else 1
        fixed_route = AIOpponents.compute_fixed_route(graph)
        for racer in self.racers:
            racer.current_vertex = start_id
            racer.fuel = self.config.initial_fuel
            racer.nitro_charges = self.config.initial_nitro
            racer.lap = 1
            racer.next_checkpoint = 1
            racer.total_time = 0.0
            racer.is_dnf = False
            racer.dnf_reason = None
            racer.laps_completed = 0
            racer.checkpoints_completed = 0
            racer.fastest_lap_time = float("inf")
            racer.current_lap_start_time = 0.0
            racer.path_history = [start_id]
            racer.nitro_request = False
            racer.pit_request = False
            racer.pit_targets = {}
            racer.plan_via = {}
            racer.forced_path = []
            racer.hold_position = False
            racer.wait_streak = 0.0
            racer.pit_stops = 0
            racer.fuel_purchased = 0.0
            racer.fuel_diversion = False
            racer.nitro_used = 0
            racer.fixed_route = list(fixed_route) if racer.strategy_type == StrategyType.OPPONENT_1_FIXED else []
            racer.route_pointer = 0
            racer.laps_target = self.config.total_laps

        human = self.human
        if human is not None and self.config.auto_strategy:
            self.replan_human()

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    @property
    def human(self) -> Optional[Racer]:
        return next((r for r in self.racers if r.strategy_type == StrategyType.HUMAN), None)

    def is_done(self, racer: Racer) -> bool:
        return racer.is_dnf or racer.laps_completed >= self.config.total_laps or racer.id in self.timed_out

    @property
    def all_done(self) -> bool:
        return all(self.is_done(r) for r in self.racers)

    def laps_remaining(self, racer: Racer) -> int:
        return max(0, self.config.total_laps - racer.laps_completed)

    # ------------------------------------------------------------------
    # Player commands (strategist controls)
    # ------------------------------------------------------------------
    def set_human_preset(self, preset: CostPreset) -> None:
        self.config.human_preset = preset
        if self.human is not None and self.config.auto_strategy:
            self.replan_human()

    def replan_human(self) -> None:
        human = self.human
        if human is None or self.is_done(human):
            return
        forced = [v for v in list(self.config.player_pickups) + list(human.forced_pickups)
                  if self.graph.get_vertex(v) is not None and self.graph.get_vertex(v).active]
        self.nitro_plan, self.pit_plan = StrategyAdvisor.apply_lap_strategy(
            self.graph, human, self.config.human_preset, self.laps_remaining(human), self.config.nitro_budget,
            forced_pickups=forced)
        if human.skip_fuel_lap == human.laps_completed:
            self._drop_station_stops(human)
        self._refresh_human_plan()

    def _drop_station_stops(self, human: Racer) -> None:
        stations = {v.id for v in self.graph.vertices.values() if v.type == VertexType.FUEL_STATION}
        human.pit_targets = {}
        human.pit_request = False
        human.plan_via = {k: [v for v in lst if v not in stations] for k, lst in human.plan_via.items()}

    def skip_pit(self) -> Tuple[bool, str]:
        """
        Player declines refuelling for the rest of this lap (Section 2: 'choose whether and where
        to refuel'). The planned station is removed from the route; no automatic reserve diversion
        is applied this lap, so running dry is a DNF (Section 4.2 rule 6). Calling it again undoes it.
        Returns (skipping_now, verdict) where verdict is 'lap_short', 'race_short' or 'ok'.
        """
        human = self.human
        if human is None or self.is_done(human):
            return False, ""
        if human.skip_fuel_lap == human.laps_completed:
            human.skip_fuel_lap = -1
            self.replan_human()                          # restores the DP's planned stop
            return False, ""
        human.skip_fuel_lap = human.laps_completed
        self._drop_station_stops(human)
        self._refresh_human_plan()
        ff = CarPhysics.fuel_factor(human)
        lap_fuel = self.human_plan.total_fuel * ff if self.human_plan and self.human_plan.is_valid else float("inf")
        if human.fuel < lap_fuel:
            return True, "lap_short"
        laps_after = self.laps_remaining(human) - 1
        race_fuel = lap_fuel + laps_after * self._lap_fuel_estimate() * ff
        return True, ("race_short" if human.fuel < race_fuel else "ok")

    def _lap_fuel_estimate(self) -> float:
        start = self.graph.get_start_vertex()
        plan = RoutePlanner.plan_checkpoint_route(self.graph, start.id, 1, algorithm="Dijkstra",
                                                  cost_model=CostModel(preset=self.config.human_preset))
        return plan.total_fuel if plan.is_valid else 0.0

    def request_pickup(self) -> Tuple[Optional[int], str]:
        """GRAB NITRO: the player routes through the nearest active pickup on this lap."""
        human = self.human
        if human is None or self.is_done(human):
            return None, "none"
        v, info = StrategyAdvisor.request_manual_pickup(self.graph, human, self.config.human_preset)
        if v is not None:
            self._refresh_human_plan()
        return v, info

    def arm_nitro(self) -> bool:
        human = self.human
        if human is None or human.nitro_charges <= 0 or human.nitro_request or self.is_done(human):
            return False
        human.nitro_request = True
        return True

    def fire_nitro_now(self, t: float) -> str:
        """
        NITRO button while driving: the 4 s window starts NOW, mid-road (Section 4.3, exact rule).
        The boosted part of the current road is driven at 1.5x with double fuel; if the road ends
        first, the rest of the window carries onto the next road (minus any pit-stop time).
        If the car is not on a road, or this road already has a boost window, the charge is armed
        for the next departure instead. Returns "fired", "armed" or "" (not possible).
        """
        h = self.human
        if h is None or self.is_done(h) or h.nitro_charges <= 0:
            return ""
        rec = next((r for r in reversed(self.step_log) if r.racer_id == h.id), None)
        if rec is None or rec.kind != "move" or rec.boost_start is not None                 or not (rec.depart_time <= t < rec.arrive_time - 0.05):
            return "armed" if self.arm_nitro() else ""
        edge = self.graph.get_edge(rec.edge_id)
        span = max(1e-6, rec.arrive_time - rec.depart_time)        # unboosted road time
        remaining = rec.arrive_time - t
        rem_fuel = (rec.fuel_before - rec.fuel_on_arrival) * (remaining / span)
        boosted, new_time, new_fuel = CarPhysics.boost_split(remaining, rem_fuel, CarPhysics.nitro_duration(h),
                                                             CarPhysics.nitro_speed(h))
        extra_fuel = new_fuel - rem_fuel
        if h.fuel < extra_fuel:
            return ""
        saved = remaining - new_time
        h.nitro_charges -= 1
        h.nitro_used += 1
        h.fuel -= extra_fuel
        h.total_time -= saved
        rec.boost_start, rec.boost_end = t, t + boosted
        rec.arrive_time -= saved
        rec.ready_time -= saved
        rec.fuel_on_arrival -= extra_fuel
        rec.fuel_after -= extra_fuel
        rec.used_nitro = True
        rec.fired_mid_road = True
        if rec.lap_time is not None:
            rec.lap_time -= saved
            h.fastest_lap_time = min(h.fastest_lap_time, rec.lap_time)
            h.current_lap_start_time -= saved
        stop = rec.ready_time - rec.arrive_time
        h.active_nitro_time_remaining = max(0.0, CarPhysics.nitro_duration(h) - boosted - stop)
        return "fired"

    def request_pit(self) -> Optional[int]:
        human = self.human
        if human is None or self.is_done(human):
            return None
        station = StrategyAdvisor.request_manual_pit(self.graph, human, self.config.human_preset)
        if station is not None:
            human.pit_request = True
            self._refresh_human_plan()
        return station

    def resolve_decision(self, option_key: str) -> None:
        """Applies the player's choice for a pending road-closure decision."""
        decision = self.pending_decision
        human = self.human
        self.pending_decision = None
        if decision is None or human is None:
            return
        opt = next((o for o in decision.options if o.key == option_key), decision.options[0])
        if opt.key == "hold":
            human.hold_position = True
            human.forced_path = []
            self._hold_edge = decision.edge_id
        elif opt.key == "preset":
            # The optimiser's choice: keep re-planning with A* on the updated graph each move
            human.hold_position = False
            human.forced_path = []
        else:
            human.hold_position = False
            human.forced_path = list(opt.path[1:]) if opt.path and opt.path[0] == human.current_vertex else list(opt.path)
        self._refresh_human_plan()

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------
    def _refresh_human_plan(self) -> None:
        human = self.human
        if human is None or self.is_done(human):
            self.human_plan = None
            return
        model = CostModel(preset=self.config.human_preset)
        self.human_plan = RoutePlanner.plan_checkpoint_route(
            self.graph, human.current_vertex, human.next_checkpoint, algorithm="A*",
            cost_model=model, via=human.plan_via)

    def step_racer(self, racer: Racer) -> Optional[StepRecord]:
        """Executes one movement decision for a racer and returns what happened."""
        if self.is_done(racer):
            return None
        if racer.total_time >= self.config.time_limit_seconds:
            self.timed_out.add(racer.id)
            return None

        edge, use_nitro, _ = AIOpponents.select_next_edge(
            self.graph, racer, racer.next_checkpoint, human_preset=self.config.human_preset)
        start_v = racer.current_vertex

        # Section 4.2 rule 6: a car without enough fuel for the next edge must STOP; it is DNF
        # only if no permitted refuelling/recovery route exists. Do not DNF on the first short edge.
        if edge is not None and edge.is_traversable:
            try:
                fuel_needed = CarPhysics.fuel_for_edge(racer, edge, use_nitro=use_nitro)
            except Exception:
                fuel_needed = float("inf")
            if racer.fuel < fuel_needed - 1e-9:
                if not self._has_fuel_recovery(racer):
                    racer.is_dnf = True
                    racer.dnf_reason = "Out of fuel: no permitted refuelling/recovery route"
                    rec = StepRecord(racer.id, "dnf", start_v, start_v, edge.id, racer.total_time,
                                     racer.total_time, racer.total_time, fuel_before=racer.fuel,
                                     fuel_on_arrival=racer.fuel, fuel_after=racer.fuel,
                                     note=racer.dnf_reason)
                    self.step_log.append(rec)
                    return rec
                # Recoverable: stop in place this step; recovery policy / refuelling logic handles the rest
                edge = None
        t0 = racer.total_time
        fuel0 = racer.fuel

        if edge is None or not edge.is_traversable:
            # Recovery policy: wait in place; stranded racers are DNF after RECOVERY_TIMEOUT
            racer.total_time += WAIT_STEP
            racer.wait_streak += WAIT_STEP
            CarPhysics.burn_nitro(racer, WAIT_STEP)
            if racer.hold_position:
                held = self.graph.get_edge(self._hold_edge) if self._hold_edge else None
                if held is None or held.status != EdgeStatus.BLOCKED:
                    racer.hold_position = False
                    self._hold_edge = None
            if racer.wait_streak >= RECOVERY_TIMEOUT:
                racer.is_dnf = True
                racer.dnf_reason = "Stranded: no permitted route (recovery timeout)"
                rec = StepRecord(racer.id, "dnf", start_v, start_v, None, t0, racer.total_time,
                                 racer.total_time, fuel_before=fuel0, fuel_on_arrival=racer.fuel,
                                 fuel_after=racer.fuel, note=racer.dnf_reason)
            else:
                rec = StepRecord(racer.id, "wait", start_v, start_v, None, t0, racer.total_time,
                                 racer.total_time, fuel_before=fuel0, fuel_on_arrival=racer.fuel,
                                 fuel_after=racer.fuel, note="waiting")
            self.step_log.append(rec)
            return rec

        racer.wait_streak = 0.0
        had_charges = racer.nitro_charges
        time_taken, fuel_burned, success = CarPhysics.traverse_edge(racer, edge, use_nitro=use_nitro)
        if racer.strategy_type == StrategyType.HUMAN:
            racer.nitro_request = False
        if not success:
            rec = StepRecord(racer.id, "dnf", start_v, start_v, edge.id, t0, t0, t0,
                             fuel_before=fuel0, fuel_on_arrival=fuel0, fuel_after=fuel0, note=racer.dnf_reason or "")
            self.step_log.append(rec)
            return rec
        used_nitro = racer.nitro_charges < had_charges
        if used_nitro:
            racer.nitro_used += 1

        dest = edge.to_node if edge.from_node == start_v else edge.from_node
        racer.current_vertex = dest
        racer.path_history.append(dest)
        arrive = racer.total_time
        fuel_arrival = racer.fuel
        dest_v = self.graph.get_vertex(dest)

        # Services: nitro pickup and fuel station
        charges_before = racer.nitro_charges
        amount = AIOpponents.refuel_amount(self.graph, racer, dest)
        CarPhysics.handle_service_vertex(self.graph, racer, dest_v, wants_refuel=amount > 0, refuel_amount=amount)
        if racer.nitro_charges > charges_before:
            # booster collected: its pending expiry event is cancelled (lazy deletion), see EventManager
            self.event_manager.on_pickup_collected(dest, arrive)
            if dest in racer.forced_pickups:
                racer.forced_pickups.remove(dest)
        bought = racer.fuel - fuel_arrival
        if bought > 1e-9:
            racer.pit_stops += 1
            racer.fuel_purchased += bought
        if dest_v.type == VertexType.FUEL_STATION and (bought > 0 or racer.strategy_type == StrategyType.HUMAN):
            racer.pit_targets.pop(dest, None)
            if bought > 0:
                racer.pit_request = False
        AIOpponents.on_arrival(self.graph, racer)

        rec = StepRecord(racer.id, "move", start_v, dest, edge.id, t0, arrive, racer.total_time,
                         used_nitro=used_nitro, fuel_before=fuel0, fuel_on_arrival=fuel_arrival,
                         fuel_after=racer.fuel, refuel_amount=max(0.0, bought),
                         nitro_collected=racer.nitro_charges > charges_before)
        if racer.last_boost_seconds > 0:
            rec.boost_start, rec.boost_end = t0, t0 + racer.last_boost_seconds
        CarPhysics.burn_nitro(racer, racer.total_time - arrive)        # pit-stop time uses up the boost

        # Checkpoint progression (Section 4.2)
        if dest_v.type == VertexType.CHECKPOINT and dest_v.checkpoint_order == racer.next_checkpoint:
            racer.next_checkpoint += 1
            racer.checkpoints_completed += 1
            rec.checkpoint_passed = dest_v.checkpoint_order

        # Lap boundary
        finish_v = self.graph.get_finish_vertex()
        if finish_v and dest == finish_v.id and racer.next_checkpoint > self.total_mandatory_checkpoints:
            lap_time = racer.total_time - racer.current_lap_start_time
            racer.fastest_lap_time = min(racer.fastest_lap_time, lap_time)
            racer.laps_completed += 1
            racer.current_lap_start_time = racer.total_time
            racer.next_checkpoint = 1
            rec.lap_completed = True
            rec.lap_time = lap_time
            racer.forced_pickups = []            # a GRAB NITRO request lasts for one lap
            if racer.laps_completed < self.config.total_laps:
                racer.lap = racer.laps_completed + 1
                if racer.strategy_type == StrategyType.HUMAN and self.config.auto_strategy:
                    self.replan_human()
            else:
                rec.race_finished = True

        if racer.strategy_type == StrategyType.HUMAN:
            self._refresh_human_plan()
        self.step_log.append(rec)
        return rec

    def _has_fuel_recovery(self, racer: Racer) -> bool:
        """Section 4.2 rule 6: is there a permitted refuelling/recovery route from the racer's
        current vertex with the fuel currently in the tank? (active station reachable, or finish
        reachable on the remaining fuel on the final lap.)"""
        # Finish reachable on remaining fuel counts as recovery (no refuel needed).
        try:
            plan = RoutePlanner.plan_checkpoint_route(self.graph, racer.current_vertex, racer.next_checkpoint,
                                                      algorithm="Dijkstra", cost_fn=lambda e: e.effective_fuel_cost)
            if plan.is_valid and racer.fuel >= plan.total_fuel - 1e-9:
                return True
        except Exception:
            pass
        # Any active fuel station reachable within current fuel.
        for v in self.graph.vertices.values():
            if v.type != VertexType.FUEL_STATION or not v.active:
                continue
            try:
                r = Dijkstra.find_path(self.graph, racer.current_vertex, v.id,
                                       cost_fn=lambda e: e.effective_fuel_cost)
                if r.found and r.total_fuel <= racer.fuel + 1e-9:
                    return True
            except Exception:
                continue
        return False

    def _next_racer(self) -> Optional[Racer]:
        active = [r for r in self.racers if not self.is_done(r)]
        if not active:
            return None
        return min(active, key=lambda r: (r.total_time, r.id))

    def advance_until(self, t_limit: float, max_steps: int = 10000) -> List[StepRecord]:
        """
        Advances the discrete-event simulation until every active racer's clock exceeds
        t_limit, the race ends, or a player decision is pending.
        """
        records: List[StepRecord] = []
        for _ in range(max_steps):
            if self.pending_decision is not None:
                break
            racer = self._next_racer()
            if racer is None or racer.total_time > t_limit:
                break
            self.current_sim_time = racer.total_time
            processed, changed = self.event_manager.process_due_events(racer.total_time)
            if processed:
                self.fired_events.extend(processed)
            if changed:
                self._on_graph_changed(processed)
                if self.pending_decision is not None:
                    break
            rec = self.step_racer(racer)
            if rec is not None:
                records.append(rec)
        if self.all_done:
            self.is_finished = True
        return records

    def run_race_to_completion(self, max_ticks: int = 20000) -> List[RaceResult]:
        """Runs the full race headless. Pending decisions take the recommended option."""
        for _ in range(max_ticks):
            if self.all_done:
                break
            self.advance_until(float("inf"), max_steps=500)
            if self.pending_decision is not None:
                rec = next((o for o in self.pending_decision.options if o.recommended),
                           self.pending_decision.options[0])
                self.resolve_decision(rec.key)
        self.is_finished = True
        return self._finalize_results()

    # ------------------------------------------------------------------
    # Dynamic road closures and the player's reroute decision
    # ------------------------------------------------------------------
    def _on_graph_changed(self, processed: List[Event]) -> None:
        human = self.human
        if human is None or self.is_done(human):
            return
        if self.config.auto_strategy and any(ev.event_type == EventType.FUEL_STATION_TOGGLE for ev in processed):
            # Station availability changed: re-solve the refuelling DP from the current state
            self.replan_human()
        newly_blocked = [self.graph.get_edge(str(ev.target_id)) for ev in processed
                         if ev.event_type in (EventType.ROAD_BLOCKAGE, EventType.SHORTCUT_TOGGLE)]
        newly_blocked = [e for e in newly_blocked if e is not None and e.status == EdgeStatus.BLOCKED]
        plan = self.human_plan
        if plan is None or not newly_blocked:
            self._refresh_human_plan()
            return
        ahead = plan.full_edges[:4]           # the next few roads of the player's route
        hit = next((e for e in newly_blocked if any(pe.id == e.id for pe in ahead)), None)
        far = next((e for e in newly_blocked if any(pe.id == e.id for pe in plan.full_edges)), None)
        if hit is None:
            if far is not None:
                self.auto_reroutes.append((self.current_sim_time, far.id))
            self._refresh_human_plan()
            return
        human.forced_path = []
        human.hold_position = False
        self.pending_decision = self._build_decision(human, hit)

    def _build_decision(self, human: Racer, blocked: Edge) -> RerouteDecision:
        model = CostModel(preset=self.config.human_preset)
        opts: List[RerouteOption] = []
        a = RoutePlanner.plan_checkpoint_route(self.graph, human.current_vertex, human.next_checkpoint,
                                               algorithm="A*", cost_model=model, via=human.plan_via)
        if not a.is_valid:
            a = RoutePlanner.plan_checkpoint_route(self.graph, human.current_vertex, human.next_checkpoint,
                                                   algorithm="A*", cost_model=model)
        if a.is_valid:
            opts.append(RerouteOption("preset", f"{self.config.human_preset.value.upper()} REROUTE",
                                      "A* re-plan on the updated graph with your preset weights",
                                      a.full_path, a.total_time, a.total_distance, a.total_fuel, a.total_cost))
        d = RoutePlanner.plan_checkpoint_route(self.graph, human.current_vertex, human.next_checkpoint,
                                               algorithm="Dijkstra", cost_fn=lambda e: e.distance, via=human.plan_via)
        if not d.is_valid:
            d = RoutePlanner.plan_checkpoint_route(self.graph, human.current_vertex, human.next_checkpoint,
                                                   algorithm="Dijkstra", cost_fn=lambda e: e.distance)
        if d.is_valid and (not a.is_valid or d.full_path != a.full_path):
            cost = sum(model.compute_edge_cost(e) for e in d.full_edges)
            opts.append(RerouteOption("distance", "SHORTEST DISTANCE",
                                      "Dijkstra on distance only - fewer metres, ignores your preset",
                                      d.full_path, d.total_time, d.total_distance, d.total_fuel, cost))
        reopen = self._scheduled_reopen_time(blocked.id)
        if reopen is not None and reopen - human.total_time <= RECOVERY_TIMEOUT - 5:
            wait = max(0.0, reopen - human.total_time)
            opts.append(RerouteOption("hold", "HOLD POSITION",
                                      f"Wait {wait:.0f}s for marshals to reopen the road (recovery rule)",
                                      [], wait, 0.0, 0.0, 0.0))
        if not opts:
            opts.append(RerouteOption("hold", "HOLD POSITION", "No open route: wait for the road to reopen",
                                      [], 0.0, 0.0, 0.0, 0.0))
        # Recommended = the preset optimiser's own answer (A* on the updated graph)
        best = next((o for o in opts if o.key == "preset"), opts[0])
        best.recommended = True
        return RerouteDecision(edge_id=blocked.id, created_at=human.total_time, options=opts)

    def _scheduled_reopen_time(self, edge_id: str) -> Optional[float]:
        for ev in self.event_manager.pq._heap:
            if ev.cancelled or str(ev.target_id) != edge_id:
                continue
            if ev.payload.get("action") in ("ROAD_UNBLOCK", "SHORTCUT_REVERSE"):
                return ev.trigger_time
        return None

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------
    def classification(self) -> List[Racer]:
        """Live / final order: finishers by time, then unfinished by laps, CPs, time, ID; DNFs last."""
        finishers = [r for r in self.racers if not r.is_dnf and r.laps_completed >= self.config.total_laps]
        running = [r for r in self.racers if r not in finishers and not r.is_dnf]
        dnfs = [r for r in self.racers if r.is_dnf]
        finishers.sort(key=lambda r: (r.total_time, r.id))
        running.sort(key=lambda r: (-r.laps_completed, -r.checkpoints_completed, r.total_time, r.id))
        dnfs.sort(key=lambda r: (-r.laps_completed, -r.checkpoints_completed, r.total_time, r.id))
        return finishers + running + dnfs

    def _finalize_results(self) -> List[RaceResult]:
        ranked = self.classification()
        finishers = [r for r in ranked if not r.is_dnf and r.laps_completed >= self.config.total_laps]
        fastest_id = None
        best = float("inf")
        for r in finishers:
            if r.fastest_lap_time < best:
                best = r.fastest_lap_time
                fastest_id = r.id

        results: List[RaceResult] = []
        for pos, racer in enumerate(ranked, start=1):
            base_points = ChampionshipSorter.get_points_for_position(pos) if not racer.is_dnf else 0
            bonus = self.config.fastest_lap_bonus_points if (racer.id == fastest_id and pos <= 10) else 0
            results.append(RaceResult(
                race_id=self.config.race_id,
                racer_id=racer.id,
                finish_position=pos,
                finish_time=racer.total_time,
                fastest_lap=racer.fastest_lap_time if racer.fastest_lap_time != float("inf") else 0.0,
                bonus_points=bonus,
                points_awarded=base_points,
                is_dnf=racer.is_dnf,
            ))
        self.results = results
        return results
