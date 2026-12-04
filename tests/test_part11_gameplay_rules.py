"""
Part 11 (Group 1): exact gameplay rules inside real races.
  * event cancellation (lazy deletion) used by race control and by early booster collection
  * player-chosen nitro pickups (briefing COLLECT / in-race GRAB NITRO)
  * the exact scalar cost shown to the player is the cost the planner minimised
"""

import pytest

from src.models.records import EventType, Racer, StrategyType
from src.models.cost_model import CostModel, CostPreset
from src.tracks.track_builder import TrackBuilder
from src.algorithms.route_planner import RoutePlanner
from src.simulation.event_manager import EventManager
from src.simulation.championship_session import ChampionshipSession
from src.simulation.race_engine import RaceEngine, RaceConfig


def test_scripted_cancellation_in_a_real_race():
    s = ChampionshipSession(laps=2)
    eng = s.start_round()
    eng.run_race_to_completion()
    em = eng.event_manager
    scripted = [c for c in em.cancellations if c["event_id"] in s.event_labels]
    assert scripted, "race control should cancel the forecast slow zone"
    cid = scripted[0]["event_id"]
    assert all(ev.event_id != cid for ev in eng.fired_events)          # never applied
    assert em.pq.lazy_discard_count >= 1                                # discarded lazily at the heap top
    assert any(l["event_id"] == cid and l["status"] == "cancelled" for l in em.event_log)


def test_collecting_a_booster_cancels_its_stale_expiry():
    g = TrackBuilder.build_circuit_1()
    em = EventManager(g)
    v = g.get_vertex(9)
    v.active = False
    em.schedule_event(EventType.NITRO_BOOSTER, 1.0, "9", duration=25.0)
    em.process_due_events(1.0)
    assert v.active
    v.active = False                                   # a car collects it at t = 5
    cancelled = em.on_pickup_collected(9, 5.0)
    assert len(cancelled) == 1
    em.schedule_event(EventType.NITRO_BOOSTER, 10.0, "9", duration=25.0)
    em.process_due_events(26.0)                        # the first booster's expiry time has passed
    assert v.active, "a stale expiry must not switch off the newer booster"
    em.process_due_events(35.0)                        # the newer booster's own expiry
    assert not v.active


def _engine(**cfg):
    g = TrackBuilder.build_circuit_1()
    racers = [Racer(id=1, name="P", is_human=True, strategy_type=StrategyType.HUMAN, current_vertex=1),
              Racer(id=2, name="B", is_human=False, strategy_type=StrategyType.OPPONENT_1_FIXED, current_vertex=1)]
    return RaceEngine(g, racers, RaceConfig(total_laps=1, **cfg))


def test_player_can_choose_a_pickup_the_planner_skips():
    eng = _engine(player_pickups=[9])
    eng.replan_human()
    assert 9 not in eng.nitro_plan.selected_vertices        # planner: net loss, not recommended
    assert 9 in eng.nitro_plan.forced                       # ...but the player's choice is honoured
    assert 9 in eng.human_plan.full_path
    eng.run_race_to_completion()
    assert any(r.racer_id == 1 and r.to_vertex == 9 and r.nitro_collected for r in eng.step_log)


def test_grab_nitro_in_race_and_capacity_limit():
    eng = _engine()
    eng.replan_human()
    v, detour = eng.request_pickup()
    assert v is not None and float(detour) > 0
    assert v in eng.human_plan.full_path
    eng2 = _engine()
    eng2.human.nitro_charges = 3
    assert eng2.request_pickup() == (None, "full")


def test_displayed_cost_is_the_minimised_cost():
    g = TrackBuilder.build_circuit_1()
    model = CostModel(CostPreset.BALANCED)
    plan = RoutePlanner.plan_checkpoint_route(g, 1, 1, algorithm="Dijkstra", cost_model=model)
    assert plan.total_cost == pytest.approx(sum(model.compute_edge_cost(e) for e in plan.full_edges))
    a_star = RoutePlanner.plan_checkpoint_route(g, 1, 1, algorithm="A*", cost_model=model)
    assert a_star.total_cost == pytest.approx(plan.total_cost)


# ---------------------------------------------------------------- player declines refuelling
def _short_fuel_race():
    s = ChampionshipSession(laps=1, mode="quick", rounds=[1])
    eng = s.start_round()
    eng.human.fuel = 30.0                      # a lap needs about 58
    eng.replan_human()
    return eng, eng.human


def test_skipping_a_needed_stop_runs_dry_and_is_dnf():
    eng, h = _short_fuel_race()
    assert h.pit_targets                       # the refuel DP planned a stop
    skipping, verdict = eng.skip_pit()
    assert skipping and verdict == "lap_short"
    assert not h.pit_targets
    eng.run_race_to_completion()
    assert h.is_dnf and "Out of fuel" in h.dnf_reason
    assert h.pit_stops == 0


def test_skip_can_be_undone_and_the_stop_returns():
    eng, h = _short_fuel_race()
    planned = dict(h.pit_targets)
    eng.skip_pit()
    assert eng.skip_pit() == (False, "")
    assert h.pit_targets == planned
    eng.run_race_to_completion()
    assert not h.is_dnf and h.pit_stops >= 1


def test_without_skipping_the_reserve_rule_still_protects_the_player():
    eng, h = _short_fuel_race()
    eng.run_race_to_completion()
    assert not h.is_dnf and h.laps_completed == 1



# ---------------------------------------------------------------- player-only practice settings
def test_player_practice_settings_are_off_for_submission():
    """Section 4.3: the same rules for the player and the opponents -> every PLAYER_* value must be 1.0."""
    from src.simulation.car_physics import CarPhysics
    for name in ("PLAYER_SPEED", "PLAYER_FUEL_USE", "PLAYER_NITRO_BOOST", "PLAYER_NITRO_DURATION"):
        assert getattr(CarPhysics, name) == 1.0, f"{name} is not 1.0 - set it back before the demo/submission"


def test_player_settings_affect_only_the_player(monkeypatch):
    from src.models.graph import Edge
    from src.simulation.car_physics import CarPhysics
    monkeypatch.setattr(CarPhysics, "PLAYER_SPEED", 1.25)
    monkeypatch.setattr(CarPhysics, "PLAYER_FUEL_USE", 0.5)
    edge = Edge(id="e", from_node=1, to_node=2, distance=100.0, base_time=10.0, fuel_cost=10.0, difficulty=1)
    me = Racer(id=1, name="P", is_human=True, strategy_type=StrategyType.HUMAN, current_vertex=1)
    bot = Racer(id=2, name="B", is_human=False, strategy_type=StrategyType.OPPONENT_1_FIXED, current_vertex=1)
    assert CarPhysics.traverse_edge(me, edge)[:2] == pytest.approx((8.0, 5.0))
    assert CarPhysics.traverse_edge(bot, edge)[:2] == pytest.approx((10.0, 10.0))
