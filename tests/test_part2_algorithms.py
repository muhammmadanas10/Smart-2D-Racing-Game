"""
Comprehensive Unit Tests for Part 2: Acts 1 & 2 (BFS, DFS, Dijkstra, A*, Route Planner)
Validates all constraints and edge cases from Sections 5.1, 5.2, and 9.1 of the Project PDF:
- Single vertex, disconnected, cyclic, branching, dead-end cases.
- BFS minimum-edge-count vs Dijkstra/A* minimum-weight property.
- Checkpoint-aware multi-leg route ordering (1..K).
- Dynamic route recalculation when an edge is blocked.
- Admissible A* optimality equivalence to Dijkstra.
- Step-by-step recording mode for the Algorithm Lab.
"""

import pytest
from src.models.graph import Graph, Vertex, Edge, VertexType, EdgeStatus
from src.models.cost_model import CostModel, CostPreset
from src.algorithms.bfs import BreadthFirstSearch
from src.algorithms.dfs import DepthFirstSearch
from src.algorithms.dijkstra import Dijkstra
from src.algorithms.a_star import AStar
from src.algorithms.route_planner import RoutePlanner
from src.tracks.track_builder import TrackBuilder


# ============================================================================
# 1. ACT 1 — BFS & DFS TESTS
# ============================================================================

def test_bfs_single_vertex():
    """Test source == target."""
    g = Graph()
    g.add_vertex(Vertex(id=1, x=0, y=0, type=VertexType.START))
    res = BreadthFirstSearch.find_path(g, 1, 1)
    assert res.found is True
    assert res.path == [1]
    assert res.edge_count == 0


def test_bfs_unreachable_target():
    """Disconnected graph: unreachable target must not crash or loop infinitely."""
    g = Graph()
    g.add_vertex(Vertex(id=1, x=0, y=0, type=VertexType.START))
    g.add_vertex(Vertex(id=2, x=10, y=0, type=VertexType.FINISH))
    # No edge connecting 1 and 2
    res = BreadthFirstSearch.find_path(g, 1, 2)
    assert res.found is False
    assert res.path == []


def test_bfs_minimum_edge_count_vs_weighted_distance():
    """
    Section 5.1 PDF Example:
    Direct S-T has length 10 (1 edge).
    S-A-B-T has 3 edges of length 2 each (distance 6).
    BFS chooses S-T (1 edge), whereas Dijkstra chooses S-A-B-T (distance 6).
    """
    g = Graph()
    g.add_vertex(Vertex(id=1, x=0, y=0, type=VertexType.START))     # S
    g.add_vertex(Vertex(id=2, x=2, y=1, type=VertexType.INTERSECTION)) # A
    g.add_vertex(Vertex(id=3, x=4, y=1, type=VertexType.INTERSECTION)) # B
    g.add_vertex(Vertex(id=4, x=6, y=0, type=VertexType.FINISH))    # T

    # Direct edge: length 10
    g.add_edge(Edge(id="e_direct", from_node=1, to_node=4, distance=10.0, base_time=10.0, fuel_cost=10.0, difficulty=1, directed=True))
    # 3-edge path: length 2 + 2 + 2 = 6
    g.add_edge(Edge(id="e_1_2", from_node=1, to_node=2, distance=2.0, base_time=2.0, fuel_cost=2.0, difficulty=1, directed=True))
    g.add_edge(Edge(id="e_2_3", from_node=2, to_node=3, distance=2.0, base_time=2.0, fuel_cost=2.0, difficulty=1, directed=True))
    g.add_edge(Edge(id="e_3_4", from_node=3, to_node=4, distance=2.0, base_time=2.0, fuel_cost=2.0, difficulty=1, directed=True))

    bfs_res = BreadthFirstSearch.find_path(g, 1, 4)
    assert bfs_res.found is True
    assert bfs_res.path == [1, 4]  # Chose 1 edge
    assert bfs_res.edge_count == 1
    assert bfs_res.total_distance == 10.0

    dijk_res = Dijkstra.find_path(g, 1, 4, cost_fn=lambda e: e.distance)
    assert dijk_res.found is True
    assert dijk_res.path == [1, 2, 3, 4]  # Chose 3 edges with lower total distance
    assert dijk_res.total_distance == 6.0


def test_dfs_cycle_detection_and_components():
    """Section 5.1: Traversal, cycle detection, connected components."""
    g = Graph()
    for i in range(1, 6):
        g.add_vertex(Vertex(id=i, x=i*10, y=0, type=VertexType.INTERSECTION))

    # Component 1: Triangle 1-2-3 (has cycle)
    g.add_edge(Edge(id="c1", from_node=1, to_node=2, distance=5, base_time=1, fuel_cost=1, difficulty=1, directed=True))
    g.add_edge(Edge(id="c2", from_node=2, to_node=3, distance=5, base_time=1, fuel_cost=1, difficulty=1, directed=True))
    g.add_edge(Edge(id="c3", from_node=3, to_node=1, distance=5, base_time=1, fuel_cost=1, difficulty=1, directed=True))

    # Component 2: Disconnected pair 4-5
    g.add_edge(Edge(id="c4", from_node=4, to_node=5, distance=5, base_time=1, fuel_cost=1, difficulty=1, directed=True))

    cycle_info = DepthFirstSearch.detect_cycles(g)
    assert cycle_info["has_cycle"] is True
    assert len(cycle_info["cycle_nodes"]) >= 3

    components = DepthFirstSearch.find_connected_components(g)
    assert len(components) == 2


def test_dfs_dead_end_analysis():
    """Section 5.1: Dead-end identification."""
    g = Graph()
    g.add_vertex(Vertex(id=1, x=0, y=0, type=VertexType.START))
    g.add_vertex(Vertex(id=2, x=10, y=0, type=VertexType.INTERSECTION))
    g.add_vertex(Vertex(id=3, x=20, y=0, type=VertexType.FINISH))
    g.add_vertex(Vertex(id=4, x=10, y=10, type=VertexType.DEAD_END))

    g.add_edge(Edge(id="e1_2", from_node=1, to_node=2, distance=10, base_time=1, fuel_cost=1, difficulty=1, directed=True))
    g.add_edge(Edge(id="e2_3", from_node=2, to_node=3, distance=10, base_time=1, fuel_cost=1, difficulty=1, directed=True))
    # Directed edge into dead end with no way to reach finish
    g.add_edge(Edge(id="e2_4", from_node=2, to_node=4, distance=10, base_time=1, fuel_cost=1, difficulty=1, directed=True))

    dead_ends = DepthFirstSearch.find_dead_ends(g, finish_id=3)
    assert 4 in dead_ends
    assert 2 not in dead_ends


def test_dfs_bounded_alternative_paths():
    """Section 5.1: Alternative paths differ from main path by at least 1 edge."""
    g = TrackBuilder.build_circuit_1()
    # Find alternative paths between Node 2 and Node 6
    alts = DepthFirstSearch.find_alternative_paths(g, source_id=2, target_id=6, max_paths=5)
    assert len(alts) >= 2
    for p in alts:
        assert p.path[0] == 2
        assert p.path[-1] == 6


# ============================================================================
# 2. ACT 2 — DIJKSTRA & A* TESTS
# ============================================================================

def test_dijkstra_and_a_star_optimality_agreement():
    """
    Section 5.2: A* must return the exact same optimal path cost as Dijkstra
    when admissible heuristic conditions hold.
    """
    g = TrackBuilder.build_circuit_1()
    cm = CostModel(preset=CostPreset.BALANCED)

    for source_id in [1, 4, 10]:
        for target_id in [6, 14, 20]:
            dijk = Dijkstra.find_path(g, source_id, target_id, cost_model=cm)
            astar = AStar.find_path(g, source_id, target_id, cost_model=cm)

            assert dijk.found == astar.found
            if dijk.found:
                assert dijk.total_cost == pytest.approx(astar.total_cost, rel=1e-5)


def test_dijkstra_zero_weight_and_equal_cost():
    """Section 9.1: Zero-weight edges and equal cost paths."""
    g = Graph()
    g.add_vertex(Vertex(id=1, x=0, y=0, type=VertexType.START))
    g.add_vertex(Vertex(id=2, x=5, y=0, type=VertexType.INTERSECTION))
    g.add_vertex(Vertex(id=3, x=10, y=0, type=VertexType.FINISH))

    # Zero weight edge
    g.add_edge(Edge(id="e1_2", from_node=1, to_node=2, distance=0.0, base_time=0.0, fuel_cost=0.0, difficulty=1, directed=True))
    g.add_edge(Edge(id="e2_3", from_node=2, to_node=3, distance=10.0, base_time=5.0, fuel_cost=5.0, difficulty=1, directed=True))

    res = Dijkstra.find_path(g, 1, 3, cost_fn=lambda e: e.distance)
    assert res.found is True
    assert res.path == [1, 2, 3]
    assert res.total_distance == 10.0


def test_dijkstra_avoids_blocked_edge():
    """Section 5.2: Dynamic graph updates exclude blocked edges."""
    g = TrackBuilder.build_circuit_1()
    
    # Path without block: uses e1_2
    res_orig = Dijkstra.find_path(g, 1, 4)
    assert res_orig.found is True

    # Block the start edge e1_2
    g.set_edge_status("e1_2", EdgeStatus.BLOCKED)
    res_blocked = Dijkstra.find_path(g, 1, 4)
    assert res_blocked.found is False  # Cannot leave start

    # Unblock
    g.set_edge_status("e1_2", EdgeStatus.OPEN)
    res_restored = Dijkstra.find_path(g, 1, 4)
    assert res_restored.found is True


def test_algorithm_lab_step_recording():
    """Verify step recording mode for Algorithm Lab interactive playback."""
    g = TrackBuilder.build_circuit_1()
    
    bfs_res = BreadthFirstSearch.find_path(g, 1, 6, record_steps=True)
    assert len(bfs_res.steps) > 0
    assert bfs_res.steps[0]["action"] == "start"

    dijk_res = Dijkstra.find_path(g, 1, 6, record_steps=True)
    assert len(dijk_res.steps) > 0
    assert dijk_res.steps[0]["action"] == "start"

    astar_res = AStar.find_path(g, 1, 6, record_steps=True)
    assert len(astar_res.steps) > 0


# ============================================================================
# 3. CHECKPOINT-AWARE ROUTE PLANNER TESTS
# ============================================================================

def test_checkpoint_aware_route_preserves_order():
    """
    Section 5.2: The route planner must preserve checkpoint order (1..K).
    A route must never skip a mandatory checkpoint.
    """
    g = TrackBuilder.build_circuit_1()
    plan = RoutePlanner.plan_checkpoint_route(g, current_vertex=1, next_checkpoint_order=1)
    
    assert plan.is_valid is True
    assert len(plan.legs) >= 10  # 10 checkpoints + finish

    # Verify that all mandatory checkpoints appear in order in the full path
    checkpoints = g.get_checkpoints()
    cp_indices = []
    for cp in checkpoints:
        assert cp.id in plan.full_path
        cp_indices.append(plan.full_path.index(cp.id))

    # Strictly monotonically increasing indices
    for i in range(len(cp_indices) - 1):
        assert cp_indices[i] < cp_indices[i + 1]


def test_dynamic_rerouting_on_edge_blockage():
    """Section 5.2: After a closure, recompute from current state."""
    g = TrackBuilder.build_circuit_1()
    plan = RoutePlanner.plan_checkpoint_route(g, current_vertex=4, next_checkpoint_order=3)
    assert plan.is_valid is True

    first_edge = plan.full_edges[0]
    # Block first edge on the planned route
    g.set_edge_status(first_edge.id, EdgeStatus.BLOCKED)

    assert RoutePlanner.needs_recalculation(g, plan) is True

    # Recalculate
    new_plan = RoutePlanner.recalculate_if_needed(g, current_vertex=4, next_checkpoint_order=3, active_plan=plan)
    assert new_plan.is_valid is True
    # New plan does not use blocked edge
    assert first_edge.id not in [e.id for e in new_plan.full_edges]
