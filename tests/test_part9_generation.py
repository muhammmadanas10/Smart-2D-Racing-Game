"""
Part 9: Procedural generation (Act 4, Challenge 1) and the extended track validator.
"""

import pytest

from src.models.graph import Graph, Vertex, Edge, VertexType
from src.algorithms.track_generator import TrackGenerator
from src.algorithms.mst import KruskalMST
from src.tracks.track_builder import TrackBuilder
from src.tracks.track_validator import TrackValidator, TrackValidationError
from src.simulation.championship_session import ChampionshipSession


@pytest.mark.parametrize("seed", range(12))
def test_generator_produces_valid_tracks(seed):
    gen = TrackGenerator(seed)
    g, log = gen.generate_procedural_track()
    report = TrackValidator.validate_track(g, name=f"gen{seed}")
    assert report["valid"]
    assert report["alternative_routes"] >= 2
    assert report["fuel_plan_feasible"]
    assert len(g.get_checkpoints()) >= 10
    assert sum(1 for e in g.edges.values() if e.is_shortcut) >= 2
    assert any(e.directed for e in g.edges.values())          # one-way lap edge added after the MST
    acc = gen.attempts[-1]
    assert acc.accepted
    assert acc.stats["explored"] > 0                          # backtracking actually searched
    assert len(log) == len(gen.attempts) - 1                  # every failed attempt is logged with a reason
    for entry in log:
        assert entry["reason"] and entry["stage"]


def test_generator_is_deterministic_for_a_seed():
    a, _ = TrackGenerator(7).generate_procedural_track()
    b, _ = TrackGenerator(7).generate_procedural_track()
    assert a.to_dict() == b.to_dict()


def test_mst_backbone_spans_candidate_graph():
    gen = TrackGenerator(3)
    gen.generate_procedural_track()
    acc = gen.attempts[-1]
    assert len(acc.mst_pairs) == len(acc.positions) - 1        # spanning tree of the candidate graph
    g = acc.graph
    for a, b in acc.mst_pairs:                                 # backbone is kept in the final circuit
        assert any({e.from_node, e.to_node} == {a, b} for e in g.edges.values())


def test_disconnected_candidate_gives_forest():
    g = Graph()
    for i, (x, y) in enumerate([(0, 0), (10, 0), (100, 100), (110, 100)], start=1):
        g.add_vertex(Vertex(id=i, x=x, y=y, type=VertexType.INTERSECTION))
    g.add_edge(Edge(id="a", from_node=1, to_node=2, distance=10, base_time=1, fuel_cost=1, difficulty=1))
    g.add_edge(Edge(id="b", from_node=3, to_node=4, distance=10, base_time=1, fuel_cost=1, difficulty=1))
    res = KruskalMST.compute_mst(g)
    assert res.is_connected is False                           # generator rejects such candidates before using the MST


def test_alternative_route_check():
    """A plain ring (one possible lap) has no alternative; our circuits have several."""
    ring = Graph()
    types = [VertexType.START] + [VertexType.CHECKPOINT] * 10 + [VertexType.FINISH]
    for i, t in enumerate(types):
        ring.add_vertex(Vertex(id=i + 1, x=100.0 * i, y=0.0 if i % 2 else 5.0, type=t,
                               checkpoint_order=i if t == VertexType.CHECKPOINT else None))
    for i in range(1, 12):
        ring.add_edge(Edge(id=f"r{i}", from_node=i, to_node=i + 1, distance=101, base_time=5, fuel_cost=1, difficulty=1))
    ring.add_edge(Edge(id="lap", from_node=12, to_node=1, distance=1101, base_time=40, fuel_cost=1, difficulty=1, directed=True))
    assert TrackValidator._count_route_alternatives(ring) == 0
    assert TrackValidator._count_route_alternatives(TrackBuilder.build_circuit_1()) >= 1


def test_validator_rejects_infeasible_fuel_plan():
    g = TrackBuilder.build_circuit_1()
    for e in g.edges.values():
        e.fuel_cost *= 2.5
    with pytest.raises(TrackValidationError, match="fuel plan"):
        TrackValidator.validate_track(g, name="thirsty")


def test_generated_circuit_is_raceable():
    g, _ = TrackGenerator(11).generate_procedural_track()
    TrackBuilder.register_generated(g, 11)
    s = ChampionshipSession(laps=2, mode="quick", rounds=[TrackBuilder.GENERATED_INDEX])
    eng = s.start_round()
    results = eng.run_race_to_completion()
    assert len(results) == 4
    assert all(r.laps_completed == 2 for r in eng.racers if not r.is_dnf)
    assert len(s.event_labels) >= 4                            # auto event script uses real targets
