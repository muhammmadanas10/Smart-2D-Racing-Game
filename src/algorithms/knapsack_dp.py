"""
0/1 Knapsack Dynamic Programming Module
Implements Section 5.3 (Act 3, Problem A):
dp[i][b] = dp[i-1][b] if c_i > b
dp[i][b] = max(dp[i-1][b], dp[i-1][b - c_i] + v_i) otherwise

Time Complexity: O(m * B) pseudo-polynomial
Space Complexity: O(m * B) with backtracking reconstruction
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Optional, Tuple


@dataclass
class KnapsackItem:
    id: str
    name: str
    cost: int        # Non-negative integer cost c_i (detour penalty)
    benefit: float   # Non-negative value v_i (e.g. speed boost / nitro value)
    vertex_id: Optional[int] = None

    def __post_init__(self):
        if self.cost < 0:
            raise ValueError(f"Item cost must be non-negative, got {self.cost}")
        if self.benefit < 0:
            raise ValueError(f"Item benefit must be non-negative, got {self.benefit}")

    @property
    def ratio(self) -> float:
        if self.cost == 0:
            return float("inf") if self.benefit > 0 else 0.0
        return self.benefit / self.cost

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "cost": self.cost,
            "benefit": self.benefit,
            "ratio": self.ratio if self.ratio != float("inf") else "INF",
            "vertex_id": self.vertex_id,
        }


@dataclass
class KnapsackResult:
    method: str
    selected_items: List[KnapsackItem]
    total_cost: int
    total_benefit: float
    dp_state_count: int
    execution_time_ms: float
    dp_table: Optional[List[List[float]]] = None
    steps: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def num_items_selected(self) -> int:
        return len(self.selected_items)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "selected_items": [item.to_dict() for item in self.selected_items],
            "total_cost": self.total_cost,
            "total_benefit": self.total_benefit,
            "dp_state_count": self.dp_state_count,
            "execution_time_ms": self.execution_time_ms,
        }


class KnapsackDP:
    """
    0/1 Knapsack Solver via Tabulation with Full Item Reconstruction.
    """

    @staticmethod
    def solve(items: List[KnapsackItem], budget: int, record_steps: bool = False,
              max_items: Optional[int] = None) -> KnapsackResult:
        """
        max_items = None : classic 0/1 knapsack, dp[i][b].
        max_items = K    : two constraints modelled explicitly - detour budget AND at most K items
                           (e.g. free nitro slots): dp[i][b][c] = best benefit using the first i items,
                           budget b, at most c picks. O(m * B * K) time and space.
        """
        start_time = time.perf_counter()

        if budget < 0:
            raise ValueError(f"Budget must be non-negative, got {budget}")
        if max_items is not None:
            return KnapsackDP._solve_bounded(items, int(budget), max(0, int(max_items)), start_time)

        # Separate zero-cost items (Section 5.3: always take positive benefit zero-cost items)
        zero_cost_positive: List[KnapsackItem] = []
        positive_cost_items: List[KnapsackItem] = []

        for item in items:
            if item.cost == 0:
                if item.benefit > 0:
                    zero_cost_positive.append(item)
            else:
                positive_cost_items.append(item)

        m = len(positive_cost_items)
        B = int(budget)

        # Allocate DP table: (m + 1) rows x (B + 1) cols
        # dp[i][b] represents maximum benefit using subset of first i items with budget b
        dp: List[List[float]] = [[0.0] * (B + 1) for _ in range(m + 1)]
        steps: List[Dict[str, Any]] = []

        # Fill table
        state_count = 0
        for i in range(1, m + 1):
            item = positive_cost_items[i - 1]
            c_i = item.cost
            v_i = item.benefit

            for b in range(B + 1):
                state_count += 1
                if c_i > b:
                    dp[i][b] = dp[i - 1][b]
                else:
                    dp[i][b] = max(dp[i - 1][b], dp[i - 1][b - c_i] + v_i)

                if record_steps and b % max(1, B // 5) == 0:
                    steps.append({
                        "item_index": i,
                        "item_id": item.id,
                        "budget": b,
                        "val": dp[i][b],
                    })

        # Backtracking item reconstruction
        selected: List[KnapsackItem] = list(zero_cost_positive)
        curr_b = B
        for i in range(m, 0, -1):
            item = positive_cost_items[i - 1]
            c_i = item.cost
            v_i = item.benefit

            # If value came from including item i-1
            if curr_b >= c_i and dp[i][curr_b] != dp[i - 1][curr_b]:
                if dp[i][curr_b] == dp[i - 1][curr_b - c_i] + v_i:
                    selected.append(item)
                    curr_b -= c_i

        selected.reverse()
        total_cost = sum(it.cost for it in selected)
        total_benefit = sum(it.benefit for it in selected)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return KnapsackResult(
            method="0/1_Knapsack_DP",
            selected_items=selected,
            total_cost=total_cost,
            total_benefit=total_benefit,
            dp_state_count=(m + 1) * (B + 1),
            execution_time_ms=elapsed_ms,
            dp_table=dp,
            steps=steps,
        )

    @staticmethod
    def _solve_bounded(items: List[KnapsackItem], B: int, K: int, start_time: float) -> KnapsackResult:
        """
        dp[i][b][c] = max(dp[i-1][b][c],  dp[i-1][b-c_i][c-1] + v_i  if c_i <= b and c >= 1)
        Base: dp[0][b][c] = 0. Zero-cost items are ordinary items here because they still use a slot.
        Answer dp[m][B][K]; items recovered by tracing the table back.
        """
        m = len(items)
        dp = [[[0.0] * (K + 1) for _ in range(B + 1)] for _ in range(m + 1)]
        for i in range(1, m + 1):
            c_i, v_i = items[i - 1].cost, items[i - 1].benefit
            for b in range(B + 1):
                for c in range(K + 1):
                    best = dp[i - 1][b][c]
                    if c >= 1 and c_i <= b:
                        best = max(best, dp[i - 1][b - c_i][c - 1] + v_i)
                    dp[i][b][c] = best
        selected: List[KnapsackItem] = []
        b, c = B, K
        for i in range(m, 0, -1):
            if dp[i][b][c] != dp[i - 1][b][c]:
                selected.append(items[i - 1])
                b -= items[i - 1].cost
                c -= 1
        selected.reverse()
        return KnapsackResult(
            method="0/1_Knapsack_DP_capacity",
            selected_items=selected,
            total_cost=sum(it.cost for it in selected),
            total_benefit=sum(it.benefit for it in selected),
            dp_state_count=(m + 1) * (B + 1) * (K + 1),
            execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            dp_table=[[dp[i][bb][K] for bb in range(B + 1)] for i in range(m + 1)],   # 2-D slice at c = K
            steps=[],
        )
