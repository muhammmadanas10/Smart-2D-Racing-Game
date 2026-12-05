"""
Greedy Pickup Selection Module
Implements Section 5.3 (Act 3): Greedy Heuristic.
Features:
- Prioritizes zero-cost positive-benefit items first.
- Discards zero-cost zero-benefit items.
- Sorts remaining items by benefit-to-cost ratio (v_i / c_i) in descending order.
- Deterministic tie-breaking on equal ratios using lower item ID.
- Time Complexity: O(m log m) due to sorting.
"""

from __future__ import annotations
import time
from typing import Optional, List, Dict, Any
from src.algorithms.knapsack_dp import KnapsackItem, KnapsackResult


class GreedyPlanner:
    """
    Greedy ratio heuristic for item selection.
    Feasible polynomial-time heuristic; not guaranteed to find the global optimum.
    """

    @staticmethod
    def solve(items: List[KnapsackItem], budget: int, record_steps: bool = False,
              max_items: Optional[int] = None) -> KnapsackResult:
        """Greedy by benefit/cost ratio; with max_items it also stops once that many items are taken."""
        if max_items is not None:
            return GreedyPlanner._solve_bounded(items, budget, max_items)
        start_time = time.perf_counter()

        if budget < 0:
            raise ValueError(f"Budget must be non-negative, got {budget}")

        selected: List[KnapsackItem] = []
        remaining_budget = int(budget)
        steps: List[Dict[str, Any]] = []

        # 1. Process zero-cost items:
        # Zero-cost positive-benefit items are always taken. Zero-cost zero-benefit items are skipped.
        candidates: List[KnapsackItem] = []
        for item in items:
            if item.cost == 0:
                if item.benefit > 0:
                    selected.append(item)
                    if record_steps:
                        steps.append({
                            "action": "take_zero_cost",
                            "item": item.to_dict(),
                            "remaining_budget": remaining_budget,
                        })
            else:
                candidates.append(item)

        # 2. Sort remaining positive-cost items by ratio descending, tie-break by item ID ascending
        # Key: (-ratio, item.id)
        candidates.sort(key=lambda it: (-it.ratio, it.id))

        # 3. Greedy selection in order while items fit
        for item in candidates:
            if item.cost <= remaining_budget:
                selected.append(item)
                remaining_budget -= item.cost
                if record_steps:
                    steps.append({
                        "action": "take_greedy_item",
                        "item": item.to_dict(),
                        "remaining_budget": remaining_budget,
                    })
            else:
                if record_steps:
                    steps.append({
                        "action": "skip_does_not_fit",
                        "item": item.to_dict(),
                        "remaining_budget": remaining_budget,
                    })

        total_cost = sum(it.cost for it in selected)
        total_benefit = sum(it.benefit for it in selected)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return KnapsackResult(
            method="Greedy_Ratio",
            selected_items=selected,
            total_cost=total_cost,
            total_benefit=total_benefit,
            dp_state_count=len(candidates),
            execution_time_ms=elapsed_ms,
            steps=steps,
        )

    @staticmethod
    def _solve_bounded(items: List[KnapsackItem], budget: int, max_items: int) -> KnapsackResult:
        start = time.perf_counter()
        order = sorted((it for it in items if it.benefit > 0),
                       key=lambda it: (0 if it.cost == 0 else 1, -(it.benefit / it.cost) if it.cost else 0, it.id))
        chosen: List[KnapsackItem] = []
        left = int(budget)
        for it in order:
            if len(chosen) >= max_items:
                break
            if it.cost <= left:
                chosen.append(it)
                left -= it.cost
        return KnapsackResult(method="Greedy_ratio_capacity", selected_items=chosen,
                              total_cost=sum(i.cost for i in chosen), total_benefit=sum(i.benefit for i in chosen),
                              dp_state_count=0, execution_time_ms=(time.perf_counter() - start) * 1000.0)

