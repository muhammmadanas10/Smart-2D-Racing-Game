"""
Merge Sort Module
Implements Section 5.5: Primary Championship Ranking.
Time Complexity: O(n log n) in all cases (best, average, worst)
Space Complexity: O(n) auxiliary space
Stability: Stable
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple, Any
from src.models.records import ChampionshipEntry
from src.algorithms.comparator import ChampionshipComparator


@dataclass
class SortResult:
    algorithm_name: str
    sorted_entries: List[ChampionshipEntry]
    comparisons: int
    execution_time_ms: float
    num_elements: int
    steps: List[Dict[str, Any]] = field(default_factory=list)   # optional trace for the Algorithm Lab

    def to_dict(self):
        return {
            "algorithm_name": self.algorithm_name,
            "comparisons": self.comparisons,
            "execution_time_ms": self.execution_time_ms,
            "num_elements": self.num_elements,
            "standings": [e.to_dict() for e in self.sorted_entries],
        }


class MergeSort:
    """Stable O(n log n) Merge Sort with comparison instrumentation."""

    @staticmethod
    def sort(entries: List[ChampionshipEntry], record_steps: bool = False) -> SortResult:
        start_time = time.perf_counter()
        arr = list(entries)
        comparisons = 0
        view = list(arr)            # positions as the recursion writes merged runs back
        steps: List[Dict[str, Any]] = []

        def merge(left: List[ChampionshipEntry], right: List[ChampionshipEntry]) -> List[ChampionshipEntry]:
            nonlocal comparisons
            merged: List[ChampionshipEntry] = []
            i = j = 0
            while i < len(left) and j < len(right):
                comparisons += 1
                # Stable: if left is better or equal, take left
                if ChampionshipComparator.is_better(left[i], right[j]) or left[i].racer_id == right[j].racer_id:
                    merged.append(left[i])
                    i += 1
                else:
                    merged.append(right[j])
                    j += 1
            merged.extend(left[i:])
            merged.extend(right[j:])
            return merged

        def merge_sort_rec(sub: List[ChampionshipEntry], offset: int = 0) -> List[ChampionshipEntry]:
            if len(sub) <= 1:
                return sub
            mid = len(sub) // 2
            left = merge_sort_rec(sub[:mid], offset)
            right = merge_sort_rec(sub[mid:], offset + mid)
            merged = merge(left, right)
            if record_steps:
                view[offset:offset + len(merged)] = merged
                steps.append({"action": "merge", "order": [e.racer_id for e in view],
                              "range": (offset, offset + len(merged) - 1), "comparisons": comparisons})
            return merged

        sorted_arr = merge_sort_rec(arr)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return SortResult(
            algorithm_name="MergeSort",
            sorted_entries=sorted_arr,
            comparisons=comparisons,
            execution_time_ms=elapsed_ms,
            num_elements=len(entries),
            steps=steps,
        )
