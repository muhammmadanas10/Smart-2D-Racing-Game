"""
Refuelling Dynamic Programming Module
Implements Section 5.3 (Act 3, Problem B):
Optimal refuelling decisions across ordered fuel stations along a route.

dp[j][f] = minimum additional stop time on arrival at stop j with f discrete fuel units.
At station j: buy a units subject to 0 <= a <= min(C - f, max_purchase).
If f + a >= d_j, transition to dp[j+1][f + a - d_j].
Fixed stop time applies for any positive purchase (a > 0).

Time Complexity: O(m * C^2) or O(m * C * max_purchase)
Space Complexity: O(m * C)
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any


@dataclass
class RouteStop:
    """A waypoint along the fixed route (start, fuel station, or destination)."""
    stop_index: int
    vertex_id: int
    name: str
    is_station: bool
    is_active: bool
    fuel_to_next: float  # d_j (fuel needed to reach next stop)
    # Extra time (seconds) spent reaching this station off the racing line. Added to the
    # documented fixed stop time whenever a positive purchase is made here (default 0).
    detour_time: float = 0.0


@dataclass
class RefuelDecision:
    stop_index: int
    vertex_id: int
    station_name: str
    fuel_on_arrival: float
    fuel_purchased: float
    fuel_on_departure: float
    stop_time_penalty: float


@dataclass
class RefuelPlan:
    is_feasible: bool
    total_stop_time: float
    total_fuel_purchased: float
    decisions: List[RefuelDecision] = field(default_factory=list)
    dp_state_count: int = 0
    execution_time_ms: float = 0.0
    dp_table: Optional[List[List[float]]] = None     # dp[j][f] (minimum remaining stop time), when recorded

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_feasible": self.is_feasible,
            "total_stop_time": self.total_stop_time,
            "total_fuel_purchased": self.total_fuel_purchased,
            "decisions": [
                {
                    "stop_index": d.stop_index,
                    "vertex_id": d.vertex_id,
                    "station_name": d.station_name,
                    "fuel_on_arrival": d.fuel_on_arrival,
                    "fuel_purchased": d.fuel_purchased,
                    "fuel_on_departure": d.fuel_on_departure,
                    "stop_time_penalty": d.stop_time_penalty,
                }
                for d in self.decisions
            ],
            "execution_time_ms": self.execution_time_ms,
        }


class RefuelDP:
    """
    Computes the optimal refuelling policy minimizing race stop time
    while guaranteeing that fuel never drops below zero.
    """

    DEFAULT_TANK_CAPACITY = 100
    DEFAULT_MAX_PURCHASE = 40
    DEFAULT_FIXED_STOP_TIME = 5.0  # 5 seconds fixed stop time per refuel

    @staticmethod
    def solve(stops: List[RouteStop],
              initial_fuel: int,
              tank_capacity: int = DEFAULT_TANK_CAPACITY,
              max_purchase: int = DEFAULT_MAX_PURCHASE,
              fixed_stop_time: float = DEFAULT_FIXED_STOP_TIME, record_table: bool = False) -> RefuelPlan:
        """
        Solves the refuelling DP problem.
        stops: list of RouteStop from 0 (start) to m (destination).
        stops[m].fuel_to_next = 0.
        """
        start_perf = time.perf_counter()

        m = len(stops) - 1
        if m < 0:
            return RefuelPlan(is_feasible=False, total_stop_time=0.0, total_fuel_purchased=0.0)

        C = int(tank_capacity)
        init_f = min(C, max(0, int(round(initial_fuel))))

        # dp[j][f] = min remaining stop time from stop j with f fuel to destination m
        # Size: (m + 1) x (C + 1)
        INF = float("inf")
        dp: List[List[float]] = [[INF] * (C + 1) for _ in range(m + 1)]
        choice_a: List[List[int]] = [[0] * (C + 1) for _ in range(m + 1)]

        # Base case at destination m: stop time is 0 for any non-negative arrival fuel
        for f in range(C + 1):
            dp[m][f] = 0.0

        state_count = C + 1

        # Backward DP from stop m-1 down to 0
        for j in range(m - 1, -1, -1):
            stop_j = stops[j]
            d_j = int(round(stop_j.fuel_to_next))

            for f in range(C + 1):
                state_count += 1
                best_val = INF
                best_buy = 0

                # Determine allowed purchase range
                if stop_j.is_station and stop_j.is_active:
                    max_a = min(C - f, max_purchase)
                    allowed_a = range(0, max_a + 1)
                else:
                    # Non-station or inactive: purchase must be 0
                    allowed_a = range(0, 1)

                for a in allowed_a:
                    fuel_after_buy = f + a
                    if fuel_after_buy >= d_j:
                        fuel_next = fuel_after_buy - d_j
                        if fuel_next <= C:
                            cost_a = (fixed_stop_time + stop_j.detour_time) if a > 0 else 0.0
                            val = cost_a + dp[j + 1][fuel_next]
                            if val < best_val:
                                best_val = val
                                best_buy = a

                dp[j][f] = best_val
                choice_a[j][f] = best_buy

        feasible = (dp[0][init_f] != INF)
        elapsed_ms = (time.perf_counter() - start_perf) * 1000.0

        if not feasible:
            return RefuelPlan(
                is_feasible=False,
                total_stop_time=INF,
                total_fuel_purchased=0.0,
                dp_state_count=state_count,
                execution_time_ms=elapsed_ms,
            )

        # Forward reconstruction of decisions
        decisions: List[RefuelDecision] = []
        curr_f = init_f
        tot_purchased = 0.0
        tot_stop_time = dp[0][init_f]

        for j in range(m):
            stop_j = stops[j]
            d_j = int(round(stop_j.fuel_to_next))
            buy = choice_a[j][curr_f]
            departure_f = curr_f + buy
            stop_penalty = (fixed_stop_time + stop_j.detour_time) if buy > 0 else 0.0

            if stop_j.is_station:
                decisions.append(RefuelDecision(
                    stop_index=j,
                    vertex_id=stop_j.vertex_id,
                    station_name=stop_j.name,
                    fuel_on_arrival=float(curr_f),
                    fuel_purchased=float(buy),
                    fuel_on_departure=float(departure_f),
                    stop_time_penalty=stop_penalty,
                ))

            tot_purchased += buy
            curr_f = departure_f - d_j

        return RefuelPlan(
            is_feasible=True,
            total_stop_time=tot_stop_time,
            total_fuel_purchased=tot_purchased,
            decisions=decisions,
            dp_state_count=state_count,
            execution_time_ms=elapsed_ms,
            dp_table=dp if record_table else None,
        )
