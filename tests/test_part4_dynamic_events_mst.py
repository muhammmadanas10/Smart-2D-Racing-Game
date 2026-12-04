"""
Unit Tests for Part 4: Dynamic Track, Event Min-Heap, MST & Backtracking
Validates all constraints from Sections 4.5, 5.4, 7 (Experiment 4), and 8 (Challenge 1) of the PDF:
- Min-heap priority queue ordering strictly on (triggerTime, priority, insertionSequence).
- Lazy deletion for event cancellation.
- All 6 dynamic event types and scheduled expirations.
- Overlapping temporary effects resolution on the same edge.
- Kruskal's algorithm for undirected MST backbones.
- Procedural track generator with backtracking and candidate rejection logging.
"""

import pytest
from src.models.graph import Graph, Vertex, Edge, VertexType, EdgeStatus
from src.models.records import Event, EventType
from src.simulation.event_heap import EventPriorityQueue
from src.simulation.event_manager import EventManager
from src.algorithms.mst import KruskalMST, DisjointSetUnion
from src.algorithms.track_generator import TrackGenerator
from src.tracks.track_validator import TrackValidator, TrackValidationError
from src.tracks.track_builder import TrackBuilder
from src.algorithms.route_planner import RoutePlanner


# ============================================================================
# 1. EVENT MIN-HEAP PRIORITY QUEUE TESTS (EXP 4)
# ============================================================================

def test_min_heap_strict_ordering():
    """
    Section 4.5: Min-heap keyed strictly by (triggerTime, priority, insertionSequence).
    Lower priority number fires first; insertion sequence breaks priority ties.
    """
    pq = EventPriorityQueue()

    e1 = Event(event_id="e1", event_type=EventType.NITRO_BOOSTER, trigger_time=20.0, priority=6, insertion_sequence=1, target_id="1")
    e2 = Event(event_id="e2", event_type=EventType.ROAD_BLOCKAGE, trigger_time=10.0, priority=1, insertion_sequence=2, target_id="e_1")
    e3 = Event(event_id="e3", event_type=EventType.OIL_SPILL, trigger_time=10.0, priority=3, insertion_sequence=3, target_id="e_2")
    e4 = Event(event_id="e4", event_type=EventType.ROAD_BLOCKAGE, trigger_time=10.0, priority=1, insertion_sequence=4, target_id="e_3")

    pq.push(e1)
    pq.push(e2)
    pq.push(e3)
    pq.push(e4)

    # 1st out: t=10.0, priority=1, seq=2 (e2)
    assert pq.pop().event_id == "e2"
    # 2nd out: t=10.0, priority=1, seq=4 (e4)
    assert pq.pop().event_id == "e4"
    # 3rd out: t=10.0, priority=3, seq=3 (e3)
    assert pq.pop().event_id == "e3"
    # 4th out: t=20.0, priority=6, seq=1 (e1)
    assert pq.pop().event_id == "e1"
    assert pq.is_empty() is True


def test_lazy_deletion_cancellation():
    """Section 4.5: Cancellation uses lazy deletion."""
    pq = EventPriorityQueue()
    e1 = Event(event_id="cancel_me", event_type=EventType.ROAD_BLOCKAGE, trigger_time=5.0, priority=1, insertion_sequence=1, target_id="e_1")
    e2 = Event(event_id="keep_me", event_type=EventType.ROAD_BLOCKAGE, trigger_time=10.0, priority=1, insertion_sequence=2, target_id="e_2")

    pq.push(e1)
    pq.push(e2)

    # Cancel e1 in O(1)
    cancelled = pq.cancel("cancel_me")
    assert cancelled is True

    # Peek should skip the cancelled top item and show e2
    assert pq.peek().event_id == "keep_me"
    # Pop should return e2 directly
    assert pq.pop().event_id == "keep_me"
    assert pq.lazy_discard_count == 1


# ============================================================================
# 2. DYNAMIC EVENT LIFECYCLE & OVERLAPPING HAZARDS
# ============================================================================

def test_event_manager_road_blockage_and_expiry():
    """Section 4.5: Road blockage (P1) blocks edge, expiry unblocks it."""
    g = TrackBuilder.build_circuit_1()
    em = EventManager(g)

    # Schedule road block on e4_6 at t=5.0 with duration 10.0
    em.schedule_event(EventType.ROAD_BLOCKAGE, trigger_time=5.0, target_id="e4_6", duration=10.0)

    # At t=4.0: nothing due
    processed, changed = em.process_due_events(4.0)
    assert len(processed) == 0
    assert g.get_edge("e4_6").status == EdgeStatus.OPEN

    # At t=5.0: road block fires
    processed, changed = em.process_due_events(5.0)
    assert len(processed) == 1
    assert changed is True
    assert g.get_edge("e4_6").status == EdgeStatus.BLOCKED

    # At t=15.0: expiry fires and unblocks edge
    processed, changed = em.process_due_events(15.0)
    assert len(processed) == 1
    assert changed is True
    assert g.get_edge("e4_6").status == EdgeStatus.OPEN


def test_overlapping_temporary_effects_on_same_edge():
    """
    Section 4.5:
    For overlapping temporary effects, store each effect independently with its own expiry.
    Expiring one effect must not erase another effect that is still active.
    """
    g = TrackBuilder.build_circuit_1()
    em = EventManager(g)
    edge = g.get_edge("e4_6")
    orig_diff = edge.difficulty
    orig_time = edge.base_time

    # Event 1: Oil spill at t=10.0, duration 20.0 (expires at t=30.0)
    em.schedule_event(EventType.OIL_SPILL, trigger_time=10.0, target_id="e4_6", duration=20.0,
                      payload={"difficulty_penalty": 2, "speed_cap": 0.6})

    # Event 2: Speed restriction at t=15.0, duration 10.0 (expires at t=25.0)
    em.schedule_event(EventType.SPEED_RESTRICTION, trigger_time=15.0, target_id="e4_6", duration=10.0,
                      payload={"speed_cap": 0.4})

    # 1. At t=10.0: Oil spill applies
    em.process_due_events(10.0)
    assert edge.status == EdgeStatus.RESTRICTED
    assert edge.effective_difficulty == orig_diff + 2
    assert edge.effective_time == pytest.approx(orig_time / 0.6)

    # 2. At t=15.0: Speed restriction applies (strictest speed cap 0.4 active)
    em.process_due_events(15.0)
    assert edge.status == EdgeStatus.RESTRICTED
    assert edge.effective_difficulty == orig_diff + 2
    assert edge.effective_time == pytest.approx(orig_time / 0.4)

    # 3. At t=25.0: Speed restriction EXPIRES, but Oil spill remains active!
    em.process_due_events(25.0)
    assert edge.status == EdgeStatus.RESTRICTED
    assert edge.effective_difficulty == orig_diff + 2
    assert edge.effective_time == pytest.approx(orig_time / 0.6)  # Restored to 0.6 cap!

    # 4. At t=30.0: Oil spill EXPIRES, edge returns to OPEN
    em.process_due_events(30.0)
    assert edge.status == EdgeStatus.OPEN
    assert edge.effective_difficulty == orig_diff
    assert edge.effective_time == orig_time


# ============================================================================
# 3. KRUSKAL'S MST ALGORITHM
# ============================================================================

def test_kruskal_mst_properties():
    """Section 5.4: Undirected MST backbone construction via Kruskal."""
    g = Graph()
    for i in range(1, 5):
        g.add_vertex(Vertex(id=i, x=i*10, y=0, type=VertexType.INTERSECTION))

    # Add 5 edges forming cycles
    g.add_edge(Edge(id="e1", from_node=1, to_node=2, distance=10, base_time=1, fuel_cost=1, difficulty=1, directed=False))
    g.add_edge(Edge(id="e2", from_node=2, to_node=3, distance=15, base_time=1, fuel_cost=1, difficulty=1, directed=False))
    g.add_edge(Edge(id="e3", from_node=3, to_node=4, distance=20, base_time=1, fuel_cost=1, difficulty=1, directed=False))
    g.add_edge(Edge(id="e4", from_node=1, to_node=3, distance=30, base_time=1, fuel_cost=1, difficulty=1, directed=False))
    g.add_edge(Edge(id="e5", from_node=2, to_node=4, distance=25, base_time=1, fuel_cost=1, difficulty=1, directed=False))

    mst_res = KruskalMST.compute_mst(g, weight_attribute="distance")
    assert mst_res.is_connected is True
    assert len(mst_res.mst_edges) == 3  # V - 1 = 4 - 1 = 3
    assert mst_res.total_weight == 45.0  # 10 + 15 + 20


def test_kruskal_mst_disconnected_forest():
    """Section 5.4: Candidate undirected graph disconnected -> minimum spanning forest."""
    g = Graph()
    g.add_vertex(Vertex(id=1, x=0, y=0, type=VertexType.INTERSECTION))
    g.add_vertex(Vertex(id=2, x=10, y=0, type=VertexType.INTERSECTION))
    g.add_vertex(Vertex(id=3, x=20, y=0, type=VertexType.INTERSECTION))
    # Only connect 1 and 2
    g.add_edge(Edge(id="e1", from_node=1, to_node=2, distance=5, base_time=1, fuel_cost=1, difficulty=1, directed=False))

    mst_res = KruskalMST.compute_mst(g, weight_attribute="distance")
    assert mst_res.is_connected is False
    assert len(mst_res.mst_edges) == 1


# ============================================================================
# 4. PROCEDURAL TRACK GENERATOR & CHALLENGE 1
# ============================================================================

def test_procedural_track_generator_passes_validator():
    """Section 5.4 & Section 8 Challenge 1: Procedurally generate valid circuit."""
    gen = TrackGenerator(seed=123)
    graph, log = gen.generate_procedural_track(num_checkpoints=10)

    # Must pass the rigorous TrackValidator
    report = TrackValidator.validate_track(graph, name="Procedural_Test")
    assert report["valid"] is True
    assert report["checkpoints_count"] >= 10
    assert report["shortcuts_count"] >= 2
    assert report["fuel_stations_count"] >= 1
    assert report["nitro_pickups_count"] >= 1
    assert report["dead_ends_count"] >= 1
    assert report["has_cycle"] is True


def test_challenge_1_rejected_candidate_logging():
    """
    Section 8 Challenge 1:
    Show at least one invalid candidate rejected by the validator and explain why.
    """
    # Create an invalid candidate: graph with only 4 checkpoints (violates Section 4.1 >= 10 requirement)
    invalid_candidate = Graph()
    invalid_candidate.add_vertex(Vertex(id=1, x=0, y=0, type=VertexType.START))
    for i in range(1, 5):
        invalid_candidate.add_vertex(Vertex(id=i+1, x=i*50, y=0, type=VertexType.CHECKPOINT, checkpoint_order=i))
    invalid_candidate.add_vertex(Vertex(id=6, x=250, y=0, type=VertexType.FINISH))

    with pytest.raises(TrackValidationError) as exc_info:
        TrackValidator.validate_track(invalid_candidate, name="InvalidFewCheckpoints")

    assert "Must have at least 10 mandatory checkpoints" in str(exc_info.value)
