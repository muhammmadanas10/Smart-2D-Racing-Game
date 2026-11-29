"""
Top-k Priority Queue Retrieval Module
Implements Section 5.5, Experiment 5, and Section 8 (Challenge 3):
Efficient Top-k Retrieval using a Bounded Size-k Min-Heap.
Time Complexity: O(n log k)
Space Complexity: O(k) auxiliary memory
"""

from __future__ import annotations
import heapq
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Any
from src.models.records import ChampionshipEntry
from src.algorithms.comparator import ChampionshipComparator


class _HeapEntry:
    """Wrapper for heap ordering where root is the WORST racer in the top-k."""
    __slots__ = ("entry", "tie_id", "counter")

    def __init__(self, entry: ChampionshipEntry, tie_id: int, counter: List[int]):
        self.entry = entry
        self.tie_id = tie_id
        self.counter = counter          # shared [n]: every heap comparison is counted

    def __lt__(self, other: _HeapEntry) -> bool:
        self.counter[0] += 1
        # In a min-heap of top-k, the root should be the WORST among top-k.
        # So self < other means self is WORSE than other.
        if self.entry.racer_id == other.entry.racer_id:
            return self.tie_id < other.tie_id
        return ChampionshipComparator.is_better(other.entry, self.entry)


@dataclass
class TopKResult:
    algorithm_name: str
    top_entries: List[ChampionshipEntry]
    k: int
    num_elements_scanned: int
    comparisons: int
    execution_time_ms: float

    def to_dict(self):
        return {
            "algorithm_name": self.algorithm_name,
            "k": self.k,
            "num_elements_scanned": self.num_elements_scanned,
            "comparisons": self.comparisons,
            "execution_time_ms": self.execution_time_ms,
            "top_racers": [e.to_dict() for e in self.top_entries],
        }


class TopKRetriever:
    """Bounded size-k heap for efficient live analytics."""

    @staticmethod
    def retrieve_top_k(entries: List[ChampionshipEntry], k: int) -> TopKResult:
        start_time = time.perf_counter()
        if k <= 0:
            return TopKResult(
                algorithm_name="TopK_Heap",
                top_entries=[],
                k=k,
                num_elements_scanned=len(entries),
                comparisons=0,
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        k = min(k, len(entries))
        heap: List[_HeapEntry] = []
        comparisons = 0                 # root tests during the scan
        heap_cmp = [0]                  # comparisons made inside heappush / heappop
        tie_counter = 0

        for entry in entries:
            tie_counter += 1
            wrapped = _HeapEntry(entry, tie_counter, heap_cmp)

            if len(heap) < k:
                heapq.heappush(heap, wrapped)
            else:
                # Compare with root (the worst in current top-k)
                root = heap[0]
                comparisons += 1
                if ChampionshipComparator.is_better(entry, root.entry):
                    heapq.heappop(heap)
                    heapq.heappush(heap, wrapped)

        # Pop the size-k heap (worst first) and reverse: O(k log k), same comparator, no built-in sort.
        extracted: List[ChampionshipEntry] = []
        while heap:
            extracted.append(heapq.heappop(heap).entry)
        extracted.reverse()
        comparisons += heap_cmp[0]

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return TopKResult(
            algorithm_name="TopK_Heap",
            top_entries=extracted,
            k=k,
            num_elements_scanned=len(entries),
            comparisons=comparisons,
            execution_time_ms=elapsed_ms,
        )
