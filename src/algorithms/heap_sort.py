"""
Heap Sort Module
Implements Section 5.5: Third Championship Ranking Method.
Time Complexity: O(n log n) in all cases
Space Complexity: O(1) in-place
Stability: Unstable
"""

from __future__ import annotations
import time
from typing import List
from src.models.records import ChampionshipEntry
from src.algorithms.comparator import ChampionshipComparator
from src.algorithms.merge_sort import SortResult


class HeapSort:
    """In-place O(n log n) Heap Sort sorting into descending leaderboard order."""

    @staticmethod
    def sort(entries: List[ChampionshipEntry], record_steps: bool = False) -> SortResult:
        start_time = time.perf_counter()
        arr = list(entries)
        n = len(arr)
        comparisons = 0
        steps = []

        def snap(action, rng):
            if record_steps:
                steps.append({"action": action, "order": [e.racer_id for e in arr], "range": rng,
                              "comparisons": comparisons})

        # We want descending order: Best at arr[0], worst at arr[n-1].
        # In-place heapsort puts root at the end. So we want the WORST element at the root
        # so that when moved to the end, the worst goes to the back!
        # Root is "larger" if it is WORSE in ranking.
        def is_worse(a: ChampionshipEntry, b: ChampionshipEntry) -> bool:
            nonlocal comparisons
            comparisons += 1
            return ChampionshipComparator.is_better(b, a)

        def sift_down(start: int, end: int):
            root = start
            while True:
                child = 2 * root + 1
                if child > end:
                    break
                # Find worst of the two children
                if child + 1 <= end and is_worse(arr[child + 1], arr[child]):
                    child += 1
                # If child is worse than root, swap
                if is_worse(arr[child], arr[root]):
                    arr[root], arr[child] = arr[child], arr[root]
                    root = child
                else:
                    break

        # 1. Build heap (heapify in O(n))
        for i in range((n - 2) // 2, -1, -1):
            sift_down(i, n - 1)
            snap("heapify", (i, n - 1))

        # 2. Extract elements one by one (O(n log n))
        for end in range(n - 1, 0, -1):
            arr[0], arr[end] = arr[end], arr[0]
            sift_down(0, end - 1)
            snap("extract", (end, n - 1))

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return SortResult(
            algorithm_name="HeapSort",
            sorted_entries=arr,
            comparisons=comparisons,
            execution_time_ms=elapsed_ms,
            num_elements=len(entries),
            steps=steps,
        )
