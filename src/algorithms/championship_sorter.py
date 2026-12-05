"""
Unified Championship Sorting & Standings Suite
Implements Section 4.6 & Section 5.5:
F1-style points scoring, sorting method switching (Merge, Quick, Heap),
and cross-verification harness guaranteeing 100% agreement among all sorting algorithms.
"""

from __future__ import annotations
from typing import List, Dict, Tuple, Any, Optional
from src.models.records import ChampionshipEntry, RaceResult
from src.algorithms.comparator import ChampionshipComparator
from src.algorithms.merge_sort import MergeSort, SortResult
from src.algorithms.quick_sort import QuickSort
from src.algorithms.heap_sort import HeapSort
from src.algorithms.top_k import TopKRetriever, TopKResult


class ChampionshipSorter:
    """Orchestrates leaderboard ranking, point awards, and sorting benchmarks."""

    # Section 4.6 Official Points Table
    POINTS_TABLE: Dict[int, int] = {
        1: 25,
        2: 18,
        3: 15,
        4: 12,
        5: 10,
        6: 8,
        7: 6,
        8: 4,
        9: 2,
        10: 1,
    }

    @classmethod
    def get_points_for_position(cls, position: int) -> int:
        return cls.POINTS_TABLE.get(position, 0)

    @staticmethod
    def rank_entries(entries: List[ChampionshipEntry], method: str = "MergeSort") -> SortResult:
        """Sorts entries according to chosen algorithm using the strict total comparator."""
        method_lower = method.lower()
        if "quick" in method_lower:
            return QuickSort.sort(entries)
        elif "heap" in method_lower:
            return HeapSort.sort(entries)
        else:
            return MergeSort.sort(entries)

    @staticmethod
    def get_top_k(entries: List[ChampionshipEntry], k: int) -> TopKResult:
        """Returns the top k racers using size-k priority queue."""
        return TopKRetriever.retrieve_top_k(entries, k)

    @staticmethod
    def verify_agreement(entries: List[ChampionshipEntry], k: Optional[int] = None) -> bool:
        """
        Rigorous verification (Section 5.5):
        Asserts that Merge Sort, Quick Sort, and Heap Sort agree 100% on ordering,
        and that Top-k matches the first k elements of full sort.
        """
        res_merge = MergeSort.sort(entries)
        res_quick = QuickSort.sort(entries)
        res_heap = HeapSort.sort(entries)

        merge_ids = [e.racer_id for e in res_merge.sorted_entries]
        quick_ids = [e.racer_id for e in res_quick.sorted_entries]
        heap_ids = [e.racer_id for e in res_heap.sorted_entries]

        if merge_ids != quick_ids:
            raise ValueError(f"MergeSort and QuickSort disagreed!\nMerge: {merge_ids}\nQuick: {quick_ids}")
        if merge_ids != heap_ids:
            raise ValueError(f"MergeSort and HeapSort disagreed!\nMerge: {merge_ids}\nHeap: {heap_ids}")

        if k is not None and k > 0:
            top_k_res = TopKRetriever.retrieve_top_k(entries, k)
            top_k_ids = [e.racer_id for e in top_k_res.top_entries]
            expected_ids = merge_ids[:min(k, len(entries))]
            if top_k_ids != expected_ids:
                raise ValueError(f"Top-k heap disagreed with full sort!\nTop-k: {top_k_ids}\nExpected: {expected_ids}")

        return True
