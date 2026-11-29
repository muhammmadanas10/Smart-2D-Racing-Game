"""
Quick Sort Module
Implements Section 5.5: Alternative Championship Ranking.
Features:
- Three-way partitioning (Dutch National Flag) for optimal duplicate handling.
- Median-of-three pivot over sampled positions (seeded, deterministic): expected O(n log n) on any input order;
  the worst case is still O(n^2) in theory but has negligible probability.
- Average Time Complexity: O(n log n)
- Space Complexity: O(log n) recursion stack
"""

from __future__ import annotations
import random
import time
from typing import List
from src.models.records import ChampionshipEntry
from src.algorithms.comparator import ChampionshipComparator
from src.algorithms.merge_sort import SortResult


class QuickSort:
    """Three-way Partitioning Quick Sort with comparison tracking."""

    @staticmethod
    def sort(entries: List[ChampionshipEntry], record_steps: bool = False) -> SortResult:
        start_time = time.perf_counter()
        arr = list(entries)
        comparisons = 0
        steps = []
        rng = random.Random(0x5EED)          # same seed every call -> identical comparisons and steps

        def snap(action, rng, pivot=None):
            if record_steps:
                steps.append({"action": action, "order": [e.racer_id for e in arr], "range": rng,
                              "pivot": pivot, "comparisons": comparisons})

        def quick_sort_rec(low: int, high: int):
            nonlocal comparisons
            if low >= high:
                return

            # Median of three SAMPLED positions (fixed-seed generator, so runs are reproducible).
            # Fixed positions (low, mid, high) were measured to degrade on sorted / reverse input:
            # the 3-way partition rearranges the right part into a pattern that defeats them
            # (Experiment 5; partitions shrank by only 2-5 elements per call).
            trio = [rng.randint(low, high), rng.randint(low, high), rng.randint(low, high)]
            for x, y in ((0, 1), (0, 2), (1, 2)):
                comparisons += 1
                if ChampionshipComparator.is_better(arr[trio[y]], arr[trio[x]]):
                    trio[x], trio[y] = trio[y], trio[x]
            m = trio[1]
            arr[m], arr[low] = arr[low], arr[m]
            pivot = arr[low]

            # Dutch National Flag 3-way partition
            # arr[low..lt-1] strictly better than pivot
            # arr[lt..gt] equal to pivot
            # arr[gt+1..high] strictly worse than pivot
            lt = low
            gt = high
            i = low + 1

            while i <= gt:
                comparisons += 1
                if ChampionshipComparator.is_better(arr[i], pivot):
                    arr[lt], arr[i] = arr[i], arr[lt]
                    lt += 1
                    i += 1
                elif ChampionshipComparator.is_better(pivot, arr[i]):
                    arr[i], arr[gt] = arr[gt], arr[i]
                    gt -= 1
                else:
                    i += 1

            snap("partition", (low, high), pivot.racer_id)
            quick_sort_rec(low, lt - 1)
            quick_sort_rec(gt + 1, high)

        if len(arr) > 1:
            quick_sort_rec(0, len(arr) - 1)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return SortResult(
            algorithm_name="QuickSort",
            sorted_entries=arr,
            comparisons=comparisons,
            execution_time_ms=elapsed_ms,
            num_elements=len(entries),
            steps=steps,
        )
