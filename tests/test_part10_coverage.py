"""
Part 10: remaining Section 9.1 coverage (full tank, capacity limits, missing event targets),
the capacity-constrained knapsack, sort step traces and the new Algorithm Lab views.
"""

import random
import pytest

from src.models.graph import Vertex, VertexType
from src.models.records import Racer, StrategyType, ChampionshipEntry, EventType
from src.tracks.track_builder import TrackBuilder
from src.simulation.car_physics import CarPhysics
from src.simulation.event_manager import EventManager
from src.algorithms.knapsack_dp import KnapsackDP, KnapsackItem
from src.algorithms.exhaustive_search import ExhaustiveSearch
from src.algorithms.greedy_planner import GreedyPlanner
from src.algorithms.refuel_dp import RefuelDP, RouteStop
from src.algorithms.merge_sort import MergeSort
from src.algorithms.quick_sort import QuickSort
from src.algorithms.heap_sort import HeapSort


def _racer(**kw):
    base = dict(id=1, name="R", is_human=False, strategy_type=StrategyType.OPPONENT_1_FIXED, current_vertex=1)
    base.update(kw)
    return Racer(**base)


# ---------------------------------------------------------------- resources
def test_full_tank_buys_nothing_and_costs_no_time():
    g = TrackBuilder.build_circuit_1()
    station = g.get_vertex(5)
    r = _racer(fuel=100.0)
    penalty = CarPhysics.handle_service_vertex(g, r, station, wants_refuel=True)
    assert r.fuel == 100.0 and penalty == 0.0 and r.total_time == 0.0


def test_refuel_never_exceeds_tank_or_40_per_stop():
    g = TrackBuilder.build_circuit_1()
    r = _racer(fuel=75.0)
    CarPhysics.handle_service_vertex(g, r, g.get_vertex(5), wants_refuel=True)
    assert r.fuel == 100.0                                    # capped at tank capacity (bought 25, not 40)
    r2 = _racer(fuel=10.0)
    CarPhysics.handle_service_vertex(g, r2, g.get_vertex(5), wants_refuel=True, refuel_amount=90)
    assert r2.fuel == 50.0                                    # capped at 40 per stop


def test_refuel_dp_full_tank_needs_no_stop():
    stops = [RouteStop(0, 1, "Start", False, True, 30.0), RouteStop(1, 2, "Fuel", True, True, 30.0),
             RouteStop(2, 3, "Finish", False, True, 0.0)]
    plan = RefuelDP.solve(stops, initial_fuel=100)
    assert plan.is_feasible and plan.total_fuel_purchased == 0 and plan.total_stop_time == 0


def test_nitro_capacity_limit_is_three():
    g = TrackBuilder.build_circuit_1()
    pickup = g.get_vertex(9)
    r = _racer(nitro_charges=3)
    CarPhysics.handle_service_vertex(g, r, pickup)
    assert r.nitro_charges == 3 and pickup.active          # full: not collected, pickup stays for others
    r2 = _racer(nitro_charges=2)
    CarPhysics.handle_service_vertex(g, r2, pickup)
    assert r2.nitro_charges == 3 and not pickup.active


# ---------------------------------------------------------------- capacity-constrained knapsack
def test_bounded_knapsack_matches_exhaustive_and_respects_capacity():
    rng = random.Random(4)
    for _ in range(150):
        items = [KnapsackItem(f"i{j}", f"i{j}", rng.randint(0, 9), round(rng.uniform(0, 10), 1)) for j in range(rng.randint(1, 7))]
        B, K = rng.randint(0, 22), rng.randint(0, 3)
        dp = KnapsackDP.solve(items, B, max_items=K)
        ex = ExhaustiveSearch.solve(items, B, max_items=K)
        gr = GreedyPlanner.solve(items, B, max_items=K)
        assert dp.total_benefit == pytest.approx(ex.total_benefit)
        assert len(dp.selected_items) <= K and dp.total_cost <= B
        assert len(gr.selected_items) <= K and gr.total_cost <= B
        assert gr.total_benefit <= dp.total_benefit + 1e-9


def test_capacity_changes_the_answer():
    items = [KnapsackItem("a", "a", 2, 5.0), KnapsackItem("b", "b", 2, 4.0), KnapsackItem("c", "c", 2, 3.0)]
    assert len(KnapsackDP.solve(items, 10).selected_items) == 3
    capped = KnapsackDP.solve(items, 10, max_items=2)
    assert [i.id for i in capped.selected_items] == ["a", "b"]


# ---------------------------------------------------------------- events
def test_missing_event_targets_are_rejected_not_crashing():
    g = TrackBuilder.build_circuit_1()
    em = EventManager(g)
    em.schedule_event(EventType.ROAD_BLOCKAGE, 1.0, "no_such_edge", duration=5)
    em.schedule_event(EventType.FUEL_STATION_TOGGLE, 1.0, "999", duration=5)
    em.schedule_event(EventType.NITRO_BOOSTER, 1.0, "not_a_number", duration=5)
    processed, changed = em.process_due_events(2.0)
    assert len(processed) == 3 and changed is False
    assert all(entry["status"] == "rejected" for entry in em.event_log)
    assert all(e.status.value == "Open" for e in g.edges.values())


# ---------------------------------------------------------------- sort traces
@pytest.mark.parametrize("algo", [MergeSort, QuickSort, HeapSort])
def test_sort_traces_end_in_sorted_order(algo):
    rng = random.Random(9)
    entries = [ChampionshipEntry(racer_id=i, total_points=rng.choice([0, 10, 10, 25]), wins=rng.randint(0, 2))
               for i in range(1, 12)]
    plain = algo.sort(entries)
    traced = algo.sort(entries, record_steps=True)
    assert [e.racer_id for e in traced.sorted_entries] == [e.racer_id for e in plain.sorted_entries]
    assert traced.steps and traced.steps[-1]["order"] == [e.racer_id for e in plain.sorted_entries]
    assert plain.steps == []


# ---------------------------------------------------------------- lab views
def test_algorithm_lab_new_views():
    import tkinter as tk
    from src.gui.app import SmartRacingApp
    try:
        root = tk.Tk()
        root.withdraw()
    except tk.TclError as err:
        pytest.skip(f"no display: {err}")
    try:
        app = SmartRacingApp(root=root)
        lab = app.screens["lab"]
        for algo in ("sorts", "heap", "refuel", "knap", "mst"):
            lab._pick_algo(algo)
            assert len(lab.recorded_steps) > 1, algo
            lab._step_end()
        lab._pick_algo("heap")
        actions = {s["action"] for s in lab.recorded_steps}
        assert {"push", "cancel", "pop", "discard"} <= actions     # lazy deletion is shown
    finally:
        root.destroy()


# ---------------------------------------------------------------- found by Experiment 5
@pytest.mark.parametrize("kind", ["sorted", "reverse"])
def test_quick_sort_stays_n_log_n_on_ordered_input(kind):
    """Fixed-position median-of-three degraded to ~5.5 n log2 n comparisons on sorted input (n=10000)."""
    import math
    rng = random.Random(3)
    n = 3000
    es = [ChampionshipEntry(racer_id=i, total_points=rng.randint(0, 500), wins=rng.randint(0, 10),
                            sum_of_finish_positions=rng.randint(10, 200)) for i in range(n)]
    es = MergeSort.sort(es).sorted_entries
    if kind == "reverse":
        es = es[::-1]
    r = QuickSort.sort(es)
    assert [e.racer_id for e in r.sorted_entries] == [e.racer_id for e in MergeSort.sort(es).sorted_entries]
    assert r.comparisons < 2 * n * math.log2(n)
    assert QuickSort.sort(es).comparisons == r.comparisons          # seeded: deterministic


def test_top_k_counts_heap_comparisons_and_matches_full_sort():
    from src.algorithms.top_k import TopKRetriever
    rng = random.Random(5)
    es = [ChampionshipEntry(racer_id=i, total_points=rng.randint(0, 60), wins=rng.randint(0, 3)) for i in range(400)]
    full = [e.racer_id for e in MergeSort.sort(es).sorted_entries]
    for k in (1, 7, 50, 400):
        r = TopKRetriever.retrieve_top_k(es, k)
        assert [e.racer_id for e in r.top_entries] == full[:k]
        assert r.comparisons >= len(es) - k                     # at least one root test per later entry
    assert TopKRetriever.retrieve_top_k(es, 400).comparisons > 0  # k = n used to report 0
