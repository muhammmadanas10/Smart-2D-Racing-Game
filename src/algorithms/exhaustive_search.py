"""
Exhaustive Search Baseline Module
Implements exact 2^m brute-force enumeration of subsets to mathematically prove
and verify the optimality of KnapsackDP on small benchmark instances.
Time Complexity: O(2^m * m)
"""

from __future__ import annotations
import itertools
import time
from typing import Optional, List
from src.algorithms.knapsack_dp import KnapsackItem, KnapsackResult


class ExhaustiveSearch:
    """Exact brute-force solver exploring all 2^m subsets."""

    @staticmethod
    def solve(items: List[KnapsackItem], budget: int, max_items: Optional[int] = None) -> KnapsackResult:
        start_time = time.perf_counter()

        m = len(items)
        best_benefit = -1.0
        best_subset: List[KnapsackItem] = []
        best_cost = 0

        # Try all 2^m subsets
        for r in range(m + 1):
            for subset in itertools.combinations(items, r):
                tot_c = sum(it.cost for it in subset)
                if tot_c <= budget and (max_items is None or len(subset) <= max_items):
                    tot_v = sum(it.benefit for it in subset)
                    if tot_v > best_benefit:
                        best_benefit = tot_v
                        best_subset = list(subset)
                        best_cost = tot_c
                    elif tot_v == best_benefit and tot_c < best_cost:
                        best_subset = list(subset)
                        best_cost = tot_c

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return KnapsackResult(
            method="Exhaustive_Search",
            selected_items=best_subset,
            total_cost=best_cost,
            total_benefit=max(0.0, best_benefit),
            dp_state_count=1 << m,
            execution_time_ms=elapsed_ms,
        )
