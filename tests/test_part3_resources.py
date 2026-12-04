"""
Unit Tests for Part 3: Fuel and Nitro Resource Optimization (DP and Greedy)
Validates all constraints from Sections 5.3 and 9.1 of the Project PDF:
- Supplied Knapsack example where DP beats Greedy (48 vs 30).
- Two further team-created cases where Greedy is strictly suboptimal.
- Exact verification of DP against Exhaustive Search on small instances.
- Zero-cost items, zero-budget, and deterministic tie-breaking.
- Refuelling DP: minimum stop time, purchase limit, station availability, and infeasible DNF detection.
- Unified ResourcePlanner gameplay recommendation.
"""

import pytest
from src.algorithms.knapsack_dp import KnapsackDP, KnapsackItem, KnapsackResult
from src.algorithms.greedy_planner import GreedyPlanner
from src.algorithms.exhaustive_search import ExhaustiveSearch
from src.algorithms.refuel_dp import RefuelDP, RouteStop, RefuelPlan
from src.algorithms.resource_planner import ResourcePlanner
from src.models.records import Racer, StrategyType
from src.models.graph import Graph, Vertex, VertexType
from src.tracks.track_builder import TrackBuilder
from src.algorithms.route_planner import RoutePlanner


# ============================================================================
# 1. 0/1 KNAPSACK: SUPPLIED & TEAM CASES
# ============================================================================

def test_supplied_knapsack_case():
    """
    PDF Section 5.3 Supplied Example:
    Item A: Cost 6, Benefit 30 (Ratio 5.0)
    Item B: Cost 5, Benefit 24 (Ratio 4.8)
    Item C: Cost 5, Benefit 24 (Ratio 4.8)
    Budget 10:
    Greedy selects A for benefit 30.
    DP selects B + C for benefit 48.
    """
    items = [
        KnapsackItem(id="A", name="Item A", cost=6, benefit=30.0),
        KnapsackItem(id="B", name="Item B", cost=5, benefit=24.0),
        KnapsackItem(id="C", name="Item C", cost=5, benefit=24.0),
    ]
    budget = 10

    greedy_res = GreedyPlanner.solve(items, budget)
    dp_res = KnapsackDP.solve(items, budget)
    ex_res = ExhaustiveSearch.solve(items, budget)

    # Greedy chooses A
    assert [it.id for it in greedy_res.selected_items] == ["A"]
    assert greedy_res.total_benefit == 30.0
    assert greedy_res.total_cost == 6

    # DP chooses B and C
    assert set(it.id for it in dp_res.selected_items) == {"B", "C"}
    assert dp_res.total_benefit == 48.0
    assert dp_res.total_cost == 10

    # Exhaustive search matches DP
    assert ex_res.total_benefit == 48.0
    assert dp_res.total_benefit > greedy_res.total_benefit


def test_team_greedy_suboptimal_case_1():
    """
    Team Case 1: Heavy First Item leaves no room for better combination.
    Budget = 100
    Item 1: Cost 51, Benefit 60 (Ratio 1.176)
    Item 2: Cost 50, Benefit 50 (Ratio 1.000)
    Item 3: Cost 50, Benefit 50 (Ratio 1.000)
    Greedy selects Item 1 (Benefit 60).
    DP selects Item 2 + 3 (Benefit 100).
    """
    items = [
        KnapsackItem(id="item1", name="Heavy High-Ratio", cost=51, benefit=60.0),
        KnapsackItem(id="item2", name="Pair A", cost=50, benefit=50.0),
        KnapsackItem(id="item3", name="Pair B", cost=50, benefit=50.0),
    ]
    budget = 100

    greedy_res = GreedyPlanner.solve(items, budget)
    dp_res = KnapsackDP.solve(items, budget)
    ex_res = ExhaustiveSearch.solve(items, budget)

    assert [it.id for it in greedy_res.selected_items] == ["item1"]
    assert greedy_res.total_benefit == 60.0

    assert set(it.id for it in dp_res.selected_items) == {"item2", "item3"}
    assert dp_res.total_benefit == 100.0

    # DP matches exhaustive search and beats greedy by 40 units
    assert dp_res.total_benefit == ex_res.total_benefit
    assert dp_res.total_benefit > greedy_res.total_benefit


def test_team_greedy_suboptimal_case_2():
    """
    Team Case 2: Discrete Knapsack Gap.
    Budget = 12
    Item X: Cost 7, Benefit 70 (Ratio 10.0)
    Item Y: Cost 6, Benefit 54 (Ratio 9.0)
    Item Z: Cost 6, Benefit 54 (Ratio 9.0)
    Greedy selects Item X (Benefit 70).
    DP selects Item Y + Z (Benefit 108).
    """
    items = [
        KnapsackItem(id="X", name="Nitro X", cost=7, benefit=70.0),
        KnapsackItem(id="Y", name="Nitro Y", cost=6, benefit=54.0),
        KnapsackItem(id="Z", name="Nitro Z", cost=6, benefit=54.0),
    ]
    budget = 12

    greedy_res = GreedyPlanner.solve(items, budget)
    dp_res = KnapsackDP.solve(items, budget)
    ex_res = ExhaustiveSearch.solve(items, budget)

    assert [it.id for it in greedy_res.selected_items] == ["X"]
    assert greedy_res.total_benefit == 70.0

    assert set(it.id for it in dp_res.selected_items) == {"Y", "Z"}
    assert dp_res.total_benefit == 108.0

    assert dp_res.total_benefit == ex_res.total_benefit
    assert dp_res.total_benefit > greedy_res.total_benefit


def test_dp_matches_exhaustive_search_random_instances():
    """Section 5.3: Verify DP against exhaustive search on small instances."""
    import random
    rng = random.Random(42)

    for run in range(10):
        m = rng.randint(4, 7)
        items = [
            KnapsackItem(
                id=f"item_{i}",
                name=f"Random {i}",
                cost=rng.randint(1, 15),
                benefit=float(rng.randint(5, 50)),
            )
            for i in range(m)
        ]
        budget = rng.randint(10, 40)

        dp_res = KnapsackDP.solve(items, budget)
        ex_res = ExhaustiveSearch.solve(items, budget)

        assert dp_res.total_benefit == pytest.approx(ex_res.total_benefit)
        assert dp_res.total_cost <= budget


def test_zero_cost_and_edge_knapsack_cases():
    """Zero-cost items and zero-budget boundaries."""
    items = [
        KnapsackItem(id="free1", name="Free Nitro", cost=0, benefit=20.0),
        KnapsackItem(id="free2", name="Free Useless", cost=0, benefit=0.0),
        KnapsackItem(id="paid1", name="Paid Nitro", cost=5, benefit=25.0),
    ]
    # Budget 0: should take free1, skip free2 and paid1
    res = KnapsackDP.solve(items, budget=0)
    assert [it.id for it in res.selected_items] == ["free1"]
    assert res.total_benefit == 20.0
    assert res.total_cost == 0

    greedy_res = GreedyPlanner.solve(items, budget=0)
    assert [it.id for it in greedy_res.selected_items] == ["free1"]


# ============================================================================
# 2. REFUELLING DP TESTS
# ============================================================================

def test_refuel_dp_sufficient_fuel_no_stops():
    """When starting fuel is plenty, optimal policy is 0 stops (stop time 0)."""
    stops = [
        RouteStop(stop_index=0, vertex_id=1, name="Start", is_station=False, is_active=True, fuel_to_next=30.0),
        RouteStop(stop_index=1, vertex_id=5, name="Station 1", is_station=True, is_active=True, fuel_to_next=30.0),
        RouteStop(stop_index=2, vertex_id=20, name="Finish", is_station=False, is_active=True, fuel_to_next=0.0),
    ]
    # Starting with 100 fuel, total trip needs 60 fuel
    plan = RefuelDP.solve(stops, initial_fuel=100)
    assert plan.is_feasible is True
    assert plan.total_stop_time == 0.0
    assert plan.total_fuel_purchased == 0.0


def test_refuel_dp_requires_refueling():
    """Starting with low fuel, racer must refuel at available station."""
    stops = [
        RouteStop(stop_index=0, vertex_id=1, name="Start", is_station=False, is_active=True, fuel_to_next=20.0),
        RouteStop(stop_index=1, vertex_id=5, name="Station 1", is_station=True, is_active=True, fuel_to_next=40.0),
        RouteStop(stop_index=2, vertex_id=20, name="Finish", is_station=False, is_active=True, fuel_to_next=0.0),
    ]
    # Starting with 25 fuel: reaches Station 1 with 5 fuel. Next leg needs 40 fuel.
    # Must buy at least 35 fuel (<= 40 max purchase).
    plan = RefuelDP.solve(stops, initial_fuel=25, fixed_stop_time=5.0)
    assert plan.is_feasible is True
    assert plan.total_stop_time == 5.0
    assert len(plan.decisions) == 1
    d = plan.decisions[0]
    assert d.fuel_on_arrival == 5.0
    assert d.fuel_purchased >= 35.0
    assert d.fuel_on_departure >= 40.0


def test_refuel_dp_inactive_station_infeasible_dnf():
    """When needed station is inactive, car cannot reach destination (DNF)."""
    stops = [
        RouteStop(stop_index=0, vertex_id=1, name="Start", is_station=False, is_active=True, fuel_to_next=30.0),
        # Station is INACTIVE (e.g. closed by event)
        RouteStop(stop_index=1, vertex_id=5, name="Station 1", is_station=True, is_active=False, fuel_to_next=80.0),
        RouteStop(stop_index=2, vertex_id=20, name="Finish", is_station=False, is_active=True, fuel_to_next=0.0),
    ]
    # Starting with 40 fuel: arrives with 10 fuel. Next leg requires 80 fuel.
    # Since station is inactive, cannot purchase -> DNF!
    plan = RefuelDP.solve(stops, initial_fuel=40)
    assert plan.is_feasible is False
    assert plan.total_stop_time == float("inf")


# ============================================================================
# 3. UNIFIED RESOURCE PLANNER INTEGRATION
# ============================================================================

def test_resource_planner_integration():
    """Verify ResourcePlanner on Circuit 1 with Racer record."""
    g = TrackBuilder.build_circuit_1()
    racer = Racer(id=1, name="TestPlayer", is_human=True, strategy_type=StrategyType.HUMAN, current_vertex=1, fuel=50.0)
    route_plan = RoutePlanner.plan_checkpoint_route(g, current_vertex=1, next_checkpoint_order=1)

    rec = ResourcePlanner.recommend(g, racer, route_plan, detour_budget=15)
    assert rec.racer_id == 1
    assert rec.knapsack_result.total_benefit >= 0.0
    assert rec.refuel_plan.is_feasible is True
