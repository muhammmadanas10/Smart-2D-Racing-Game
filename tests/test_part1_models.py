"""
Unit Tests for Part 1: Core Data Models, Graph Representation, Cost Model, and Circuits.
Verifies all constraints from Sections 3, 4, and 5 of the Project PDF.
"""

import pytest
import math
from src.models.graph import Vertex, Edge, Graph, VertexType, EdgeStatus, EdgeEffect
from src.models.cost_model import CostModel, CostPreset, CostWeights
from src.models.records import Racer, RaceResult, ChampionshipEntry, Event, EventType, StrategyType
from src.tracks.track_builder import TrackBuilder
from src.tracks.track_validator import TrackValidator, TrackValidationError


# ============================================================================
# 1. VERTEX & EDGE MODEL TESTS
# ============================================================================

def test_vertex_initialization_and_distance():
    v1 = Vertex(id=1, x=0.0, y=0.0, type=VertexType.START)
    v2 = Vertex(id=2, x=3.0, y=4.0, type=VertexType.CHECKPOINT, checkpoint_order=1)
    
    assert v1.distance_to(v2) == pytest.approx(5.0)
    assert v1.type == VertexType.START
    assert v2.checkpoint_order == 1
    assert v1.active is True


def test_checkpoint_requires_order():
    with pytest.raises(ValueError):
        Vertex(id=3, x=10.0, y=10.0, type=VertexType.CHECKPOINT, checkpoint_order=None)


def test_edge_validation():
    # Valid edge
    e = Edge(id="e1", from_node=1, to_node=2, distance=100.0, base_time=10.0, fuel_cost=15.0, difficulty=3)
    assert e.is_traversable is True
    assert e.effective_difficulty == 3
    # Fuel formula: fuelCost * (1.0 + 0.1 * (difficulty - 1)) = 15.0 * (1.0 + 0.2) = 18.0
    assert e.effective_fuel_cost == pytest.approx(18.0)

    # Invalid difficulty
    with pytest.raises(ValueError):
        Edge(id="e2", from_node=1, to_node=2, distance=10.0, base_time=1.0, fuel_cost=1.0, difficulty=6)

    # Negative distance
    with pytest.raises(ValueError):
        Edge(id="e3", from_node=1, to_node=2, distance=-5.0, base_time=1.0, fuel_cost=1.0, difficulty=2)


def test_dynamic_edge_effects_and_overlapping():
    """Section 4.5: Overlapping temporary effects handled with independent expiry."""
    e = Edge(id="e_dyn", from_node=1, to_node=2, distance=100.0, base_time=10.0, fuel_cost=10.0, difficulty=2)
    
    # Add oil spill (increases difficulty penalty by 2)
    eff1 = EdgeEffect(effect_id="oil_1", effect_type="OilSpill", difficulty_penalty=2)
    e.add_effect(eff1)
    assert e.effective_difficulty == 4
    assert e.status == EdgeStatus.RESTRICTED

    # Add speed cap (speed cap 0.5 doubles base time)
    eff2 = EdgeEffect(effect_id="speed_1", effect_type="SpeedRestriction", speed_cap=0.5)
    e.add_effect(eff2)
    assert e.effective_time >= 20.0

    # Remove oil spill, speed cap remains
    e.remove_effect("oil_1")
    assert e.effective_difficulty == 2
    assert e.effective_time >= 20.0
    assert e.status == EdgeStatus.RESTRICTED

    # Remove speed cap -> restores to OPEN
    e.remove_effect("speed_1")
    assert e.effective_difficulty == 2
    assert e.status == EdgeStatus.OPEN
    assert e.effective_time == 10.0


# ============================================================================
# 2. GRAPH ADJACENCY LIST TESTS
# ============================================================================

def test_graph_adjacency_list():
    g = Graph()
    v1 = Vertex(id=1, x=0.0, y=0.0, type=VertexType.START)
    v2 = Vertex(id=2, x=10.0, y=0.0, type=VertexType.INTERSECTION)
    v3 = Vertex(id=3, x=20.0, y=0.0, type=VertexType.FINISH)
    g.add_vertex(v1)
    g.add_vertex(v2)
    g.add_vertex(v3)

    # Directed edge 1 -> 2
    g.add_edge(Edge(id="e1_2", from_node=1, to_node=2, distance=10.0, base_time=1.0, fuel_cost=1.0, difficulty=1, directed=True))
    # Undirected edge 2 <-> 3
    g.add_edge(Edge(id="e2_3", from_node=2, to_node=3, distance=10.0, base_time=1.0, fuel_cost=1.0, difficulty=1, directed=False))

    # Neighbors of 1: only 2
    assert [n for n, _ in g.get_neighbors(1)] == [2]
    # Neighbors of 2: only 3 (since 1->2 is directed) and 3 can reach 2
    assert set(n for n, _ in g.get_neighbors(2)) == {3}
    assert set(n for n, _ in g.get_neighbors(3)) == {2}

    # Dynamic blocking
    g.set_edge_status("e2_3", EdgeStatus.BLOCKED)
    assert g.get_neighbors(2) == []
    assert len(g.get_neighbors(2, include_blocked=True)) == 1


# ============================================================================
# 3. COST MODEL & PRESET DIFFERENTIATION
# ============================================================================

def test_cost_normalization_non_negative():
    cm = CostModel(preset=CostPreset.BALANCED)
    e = Edge(id="test", from_node=1, to_node=2, distance=50.0, base_time=5.0, fuel_cost=10.0, difficulty=1)
    cost = cm.compute_edge_cost(e)
    assert cost >= 0.0

    breakdown = cm.get_breakdown(e)
    assert "distance_norm" in breakdown
    assert "total_scalar_cost" in breakdown


def test_preset_differentiation_on_circuit_1():
    """Section 3.3: Demonstrate at least one circuit where different presets select different routes."""
    g = TrackBuilder.build_circuit_1()
    
    # Route A: Shortcut via Infield (Node 4 -> Node 22 -> Node 8)
    e4_22 = g.get_edge("e4_22_sc")
    e22_8 = g.get_edge("e22_8_sc")
    
    # Route B: Main Asphalt Route (Node 4 -> Node 6 -> Node 8)
    e4_6 = g.get_edge("e4_6")
    e6_8 = g.get_edge("e6_8_main")

    cm_speed = CostModel(preset=CostPreset.SPEED)
    cm_econ = CostModel(preset=CostPreset.ECONOMY)
    cm_safe = CostModel(preset=CostPreset.SAFETY)

    cost_sc_speed = cm_speed.compute_edge_cost(e4_22) + cm_speed.compute_edge_cost(e22_8)
    cost_main_speed = cm_speed.compute_edge_cost(e4_6) + cm_speed.compute_edge_cost(e6_8)

    cost_sc_econ = cm_econ.compute_edge_cost(e4_22) + cm_econ.compute_edge_cost(e22_8)
    cost_main_econ = cm_econ.compute_edge_cost(e4_6) + cm_econ.compute_edge_cost(e6_8)

    cost_sc_safe = cm_safe.compute_edge_cost(e4_22) + cm_safe.compute_edge_cost(e22_8)
    cost_main_safe = cm_safe.compute_edge_cost(e4_6) + cm_safe.compute_edge_cost(e6_8)

    # SPEED prefers Shortcut (lower travel time)
    assert cost_sc_speed < cost_main_speed
    # ECONOMY prefers Main route (lower fuel consumption)
    assert cost_main_econ < cost_sc_econ
    # SAFETY prefers Main route (lower difficulty / hazard)
    assert cost_main_safe < cost_sc_safe


# ============================================================================
# 4. RECORDS & EVENT MIN-HEAP ORDERING
# ============================================================================

def test_event_min_heap_ordering():
    """Section 4.5: Min-heap keyed by (triggerTime, priority, insertionSequence)."""
    import heapq

    events = [
        Event(trigger_time=10.0, priority=3, insertion_sequence=1, event_id="e1", event_type=EventType.OIL_SPILL, target_id="edge_1"),
        Event(trigger_time=5.0, priority=1, insertion_sequence=2, event_id="e2", event_type=EventType.ROAD_BLOCKAGE, target_id="edge_2"),
        Event(trigger_time=10.0, priority=1, insertion_sequence=3, event_id="e3", event_type=EventType.ROAD_BLOCKAGE, target_id="edge_3"),
        Event(trigger_time=10.0, priority=1, insertion_sequence=4, event_id="e4", event_type=EventType.SHORTCUT_TOGGLE, target_id="edge_4"),
    ]
    heapq.heapify(events)

    # First out must be earliest triggerTime (t=5.0)
    first = heapq.heappop(events)
    assert first.event_id == "e2"

    # Next out: t=10.0, tie broken by priority (p=1 vs p=3) -> e3 has priority 1, seq 3
    second = heapq.heappop(events)
    assert second.event_id == "e3"

    # Next out: t=10.0, priority 1, seq 4 -> e4
    third = heapq.heappop(events)
    assert third.event_id == "e4"

    # Last out: t=10.0, priority 3 -> e1
    fourth = heapq.heappop(events)
    assert fourth.event_id == "e1"


def test_racer_and_championship_records():
    racer = Racer(id=1, name="Player1", is_human=True, strategy_type=StrategyType.HUMAN, current_vertex=1)
    assert racer.fuel == 100.0
    assert racer.lap == 1
    assert racer.next_checkpoint == 1

    entry = ChampionshipEntry(racer_id=1, racer_name="Player1")
    res1 = RaceResult(race_id=1, racer_id=1, finish_position=1, finish_time=85.2, fastest_lap=42.1, points_awarded=25)
    entry.add_result(res1)
    assert entry.total_points == 25
    assert entry.wins == 1
    assert entry.best_fastest_lap == 42.1


# ============================================================================
# 5. TRACK VALIDATOR & THE 3 PLAYABLE CIRCUITS
# ============================================================================

def test_all_three_circuits_pass_validation():
    circuits = TrackBuilder.get_all_circuits()
    assert len(circuits) == 3

    for name, graph in circuits.items():
        report = TrackValidator.validate_track(graph, name=name)
        assert report["valid"] is True
        assert report["checkpoints_count"] >= 10
        assert report["shortcuts_count"] >= 2
        assert report["fuel_stations_count"] >= 1
        assert report["nitro_pickups_count"] >= 1
        assert report["dead_ends_count"] >= 1
        assert report["has_cycle"] is True
        assert len(report["difficulties_present"]) >= 2


def test_track_validator_rejects_invalid_track():
    """Ensure validator catches violations (e.g. fewer than 10 checkpoints)."""
    invalid_g = Graph()
    invalid_g.add_vertex(Vertex(id=1, x=0, y=0, type=VertexType.START))
    invalid_g.add_vertex(Vertex(id=2, x=10, y=0, type=VertexType.FINISH))
    invalid_g.add_edge(Edge(id="e1", from_node=1, to_node=2, distance=10, base_time=1, fuel_cost=1, difficulty=1))

    with pytest.raises(TrackValidationError):
        TrackValidator.validate_track(invalid_g, name="TooFewCheckpoints")
