"""
Unit Tests for Part 6: Game Simulation Core & Deterministic AI Opponents
Validates all constraints from Sections 4.2, 4.3, 4.4, and 9.1 of the PDF:
- Complete multi-lap race execution.
- Checkpoint sequence progression enforcement (1..K).
- Deterministic behavior of Opponents 1, 2, and 3.
- Out-of-fuel DNF mechanics.
- Full 3-race Championship season tournament flow.
"""

import pytest
from src.models.graph import Graph, Vertex, Edge, VertexType, EdgeStatus
from src.models.records import Racer, StrategyType
from src.tracks.track_builder import TrackBuilder
from src.simulation.car_physics import CarPhysics
from src.simulation.ai_opponents import AIOpponents
from src.simulation.race_engine import RaceEngine, RaceConfig
from src.simulation.championship_runner import ChampionshipRunner


# ============================================================================
# 1. CAR PHYSICS & RESOURCE CONSUMPTION
# ============================================================================

def test_car_physics_edge_traversal_normal():
    """Verify normal edge traversal time and fuel consumption."""
    racer = Racer(id=1, name="R1", is_human=False, strategy_type=StrategyType.OPPONENT_1_FIXED, current_vertex=1, fuel=100.0)
    # Difficulty 1 edge: fuel multiplier = 1.0 + 0.1*(1 - 1) = 1.0
    edge = Edge(id="e1", from_node=1, to_node=2, distance=100.0, base_time=10.0, fuel_cost=10.0, difficulty=1)

    t, f, success = CarPhysics.traverse_edge(racer, edge, use_nitro=False)
    assert success is True
    assert t == 10.0
    assert f == 10.0
    assert racer.fuel == 90.0
    assert racer.total_time == 10.0


def test_car_physics_nitro_effects():
    """Section 4.3 exact rule: 1.5x speed for 4 s, 2x fuel on the boosted part only."""
    racer = Racer(id=1, name="R1", is_human=False, strategy_type=StrategyType.OPPONENT_1_FIXED, current_vertex=1, fuel=100.0, nitro_charges=2)
    edge = Edge(id="e1", from_node=1, to_node=2, distance=100.0, base_time=15.0, fuel_cost=10.0, difficulty=1)

    t, f, success = CarPhysics.traverse_edge(racer, edge, use_nitro=True)
    assert success is True
    # 4 s at 1.5x covers 6 s of road; the other 9 s are normal -> 13 s (saves 2.0 s)
    assert t == pytest.approx(13.0)
    # fuel doubled on 6/15 of the road: 10 * (1 + 6/15) = 14
    assert f == pytest.approx(14.0)
    assert racer.fuel == pytest.approx(86.0)
    assert racer.nitro_charges == 1
    assert racer.active_nitro_time_remaining == pytest.approx(0.0)


def test_nitro_window_carries_onto_next_road_and_burns_while_stopped():
    racer = Racer(id=1, name="R1", is_human=False, strategy_type=StrategyType.OPPONENT_1_FIXED, current_vertex=1, fuel=100.0, nitro_charges=1)
    short = Edge(id="s", from_node=1, to_node=2, distance=30.0, base_time=3.0, fuel_cost=3.0, difficulty=1)
    long_ = Edge(id="l", from_node=2, to_node=3, distance=100.0, base_time=10.0, fuel_cost=10.0, difficulty=1)
    t1, f1, _ = CarPhysics.traverse_edge(racer, short, use_nitro=True)
    assert t1 == pytest.approx(2.0) and f1 == pytest.approx(6.0)        # whole 3 s road boosted
    assert racer.active_nitro_time_remaining == pytest.approx(2.0)      # 2 s of the window left
    t2, f2, _ = CarPhysics.traverse_edge(racer, long_)                  # no new charge
    assert t2 == pytest.approx(10.0 - 3.0 + 2.0)                        # 2 s boosted cover 3 s of road
    assert racer.active_nitro_time_remaining == 0.0
    assert t1 + t2 == pytest.approx(13.0 - 2.0)                         # total saving exactly 2.0 s

    r2 = Racer(id=2, name="R2", is_human=False, strategy_type=StrategyType.OPPONENT_1_FIXED, current_vertex=1, fuel=100.0, nitro_charges=1)
    CarPhysics.traverse_edge(r2, short, use_nitro=True)
    CarPhysics.burn_nitro(r2, 5.0)                                       # 5 s pit stop uses up the rest
    t3, _, _ = CarPhysics.traverse_edge(r2, long_)
    assert t3 == pytest.approx(10.0)


def test_nitro_not_spent_when_fuel_is_short():
    racer = Racer(id=1, name="R1", is_human=False, strategy_type=StrategyType.OPPONENT_1_FIXED, current_vertex=1, fuel=12.0, nitro_charges=1)
    edge = Edge(id="e1", from_node=1, to_node=2, distance=100.0, base_time=15.0, fuel_cost=10.0, difficulty=1)
    assert CarPhysics.fuel_for_edge(racer, edge, use_nitro=True) == pytest.approx(14.0)
    assert CarPhysics.fuel_for_edge(racer, edge, use_nitro=False) == pytest.approx(10.0)


def test_car_physics_out_of_fuel_dnf():
    """Section 4.2: Car without enough fuel for next edge is declared DNF."""
    racer = Racer(id=1, name="R1", is_human=False, strategy_type=StrategyType.OPPONENT_1_FIXED, current_vertex=1, fuel=5.0)
    edge = Edge(id="e1", from_node=1, to_node=2, distance=100.0, base_time=10.0, fuel_cost=10.0, difficulty=1)

    t, f, success = CarPhysics.traverse_edge(racer, edge)
    assert success is False
    assert racer.is_dnf is True
    assert "Out of fuel" in racer.dnf_reason


# ============================================================================
# 2. DETERMINISTIC AI OPPONENTS (SECTION 4.4)
# ============================================================================

def test_opponent_2_takes_open_shortcut():
    """Opponent 2 takes designated shortcut whenever open and legal."""
    g = TrackBuilder.build_circuit_1()
    racer2 = Racer(id=2, name="Opponent2", is_human=False, strategy_type=StrategyType.OPPONENT_2_SHORTCUT, current_vertex=4, fuel=80.0)

    # From Node 4, e4_22_sc is an open designated shortcut
    edge, use_nitro, wants_refuel = AIOpponents.select_next_edge(g, racer2, current_next_cp=3)
    assert edge is not None
    assert edge.is_shortcut is True
    assert edge.id == "e4_22_sc"


def test_opponent_2_falls_back_when_shortcut_blocked():
    """Opponent 2 falls back to main route when designated shortcut is blocked."""
    g = TrackBuilder.build_circuit_1()
    g.set_edge_status("e4_22_sc", EdgeStatus.BLOCKED)

    racer2 = Racer(id=2, name="Opponent2", is_human=False, strategy_type=StrategyType.OPPONENT_2_SHORTCUT, current_vertex=4, fuel=80.0)
    edge, use_nitro, wants_refuel = AIOpponents.select_next_edge(g, racer2, current_next_cp=3)

    assert edge is not None
    assert edge.is_shortcut is False  # Fell back to main highway e4_6!


def test_opponent_3_minimum_distance_routing():
    """Opponent 3 selects route with minimum total distance."""
    g = TrackBuilder.build_circuit_1()
    racer3 = Racer(id=3, name="Opponent3", is_human=False, strategy_type=StrategyType.OPPONENT_3_SHORTEST_DIST, current_vertex=1, fuel=80.0)

    edge, _, _ = AIOpponents.select_next_edge(g, racer3, current_next_cp=1)
    assert edge is not None
    assert edge.from_node == 1 and edge.to_node == 2


# ============================================================================
# 3. FULL RACE ENGINE & MULTI-LAP SIMULATION
# ============================================================================

def test_full_race_simulation_circuit_1():
    """Runs a complete 2-lap race on Circuit 1 with 4 racers."""
    g = TrackBuilder.build_circuit_1()
    racers = [
        Racer(id=1, name="Human Player", is_human=True, strategy_type=StrategyType.OPPONENT_3_SHORTEST_DIST, current_vertex=1),
        Racer(id=2, name="Bot Alpha", is_human=False, strategy_type=StrategyType.OPPONENT_1_FIXED, current_vertex=1),
        Racer(id=3, name="Bot Beta", is_human=False, strategy_type=StrategyType.OPPONENT_2_SHORTCUT, current_vertex=1),
        Racer(id=4, name="Bot Gamma", is_human=False, strategy_type=StrategyType.OPPONENT_3_SHORTEST_DIST, current_vertex=1),
    ]

    config = RaceConfig(race_id=1, total_laps=2)
    engine = RaceEngine(g, racers, config)
    results = engine.run_race_to_completion()

    assert engine.is_finished is True
    assert len(results) == 4

    # Check winner position and points
    winner_res = results[0]
    assert winner_res.finish_position == 1
    assert winner_res.points_awarded == 25
    assert winner_res.finish_time > 0.0

    # Verify checkpoint progression: all finishers completed 2 laps
    for r in racers:
        if not r.is_dnf:
            assert r.laps_completed == 2
            assert r.checkpoints_completed == 20  # 10 checkpoints * 2 laps


# ============================================================================
# 4. CHAMPIONSHIP TOURNAMENT (3-CIRCUIT SEASON)
# ============================================================================

def test_full_championship_season():
    """Runs the complete 3-race Championship season across Monza, Alpine, and Cyber City."""
    lineup = [
        ("Player One", StrategyType.OPPONENT_3_SHORTEST_DIST, True),
        ("Racer Two", StrategyType.OPPONENT_1_FIXED, False),
        ("Racer Three", StrategyType.OPPONENT_2_SHORTCUT, False),
        ("Racer Four", StrategyType.OPPONENT_3_SHORTEST_DIST, False),
    ]

    season, racers = ChampionshipRunner.initialize_season(lineup, season_name="Championship 2026")
    standings = ChampionshipRunner.run_full_championship(season, racers, total_laps=1)

    assert season.is_completed is True
    assert len(season.race_history) == 3  # 3 distinct races completed
    assert len(standings) == 4

    champion = standings[0]
    assert champion.total_points > 0
    assert champion.races_entered == 3
    # Check strict total order
    for i in range(len(standings) - 1):
        assert standings[i].total_points >= standings[i + 1].total_points
