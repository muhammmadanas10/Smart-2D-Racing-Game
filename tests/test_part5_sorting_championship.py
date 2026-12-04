"""
Unit Tests for Part 5: Championship Engine, Sorting & Top-k Analytics
Validates all constraints from Sections 4.6, 5.5, 7 (Experiment 5), and 8 (Challenge 3):
- Strict 5-tier total order comparator including the mandatory final racer-ID tie-breaker.
- 100% agreement between Merge Sort, Quick Sort, and Heap Sort.
- Top-k Min-Heap retrieval matching the first k entries of full sort.
- Robustness across Random, Sorted, Reverse-Sorted, Duplicate-Heavy, and Single-Element datasets.
"""

import pytest
import random
from src.models.records import ChampionshipEntry, RaceResult
from src.algorithms.comparator import ChampionshipComparator
from src.algorithms.merge_sort import MergeSort
from src.algorithms.quick_sort import QuickSort
from src.algorithms.heap_sort import HeapSort
from src.algorithms.top_k import TopKRetriever
from src.algorithms.championship_sorter import ChampionshipSorter


# ============================================================================
# 1. 5-TIER TOTAL COMPARATOR TESTS (SECTION 4.6)
# ============================================================================

def test_comparator_points_hierarchy():
    """Higher championship points outranks lower points."""
    r1 = ChampionshipEntry(racer_id=1, total_points=50, wins=1, sum_of_finish_positions=5, best_fastest_lap=30.0)
    r2 = ChampionshipEntry(racer_id=2, total_points=40, wins=2, sum_of_finish_positions=3, best_fastest_lap=28.0)
    assert ChampionshipComparator.is_better(r1, r2) is True
    assert ChampionshipComparator.is_better(r2, r1) is False


def test_comparator_wins_tie_breaker():
    """Points tied: Higher race wins outranks lower wins."""
    r1 = ChampionshipEntry(racer_id=1, total_points=50, wins=2, sum_of_finish_positions=6, best_fastest_lap=31.0)
    r2 = ChampionshipEntry(racer_id=2, total_points=50, wins=1, sum_of_finish_positions=4, best_fastest_lap=29.0)
    assert ChampionshipComparator.is_better(r1, r2) is True


def test_comparator_sum_of_positions_tie_breaker():
    """Points & Wins tied: Lower sum of finish positions outranks higher sum."""
    r1 = ChampionshipEntry(racer_id=1, total_points=50, wins=1, sum_of_finish_positions=4, best_fastest_lap=32.0)
    r2 = ChampionshipEntry(racer_id=2, total_points=50, wins=1, sum_of_finish_positions=7, best_fastest_lap=28.0)
    assert ChampionshipComparator.is_better(r1, r2) is True


def test_comparator_fastest_lap_tie_breaker():
    """Points, Wins, & Sum of Positions tied: Lower best fastest-lap time outranks higher."""
    r1 = ChampionshipEntry(racer_id=1, total_points=50, wins=1, sum_of_finish_positions=5, best_fastest_lap=29.4)
    r2 = ChampionshipEntry(racer_id=2, total_points=50, wins=1, sum_of_finish_positions=5, best_fastest_lap=30.1)
    assert ChampionshipComparator.is_better(r1, r2) is True


def test_mandatory_racer_id_tie_breaker():
    """
    Section 5.5: Include a case requiring the final racer-ID tie-breaker.
    Points, Wins, Sum of Positions, and Fastest Lap are identical!
    Lower racer ID must strictly outrank higher racer ID.
    """
    r1 = ChampionshipEntry(racer_id=3, total_points=50, wins=1, sum_of_finish_positions=5, best_fastest_lap=29.5)
    r2 = ChampionshipEntry(racer_id=7, total_points=50, wins=1, sum_of_finish_positions=5, best_fastest_lap=29.5)

    assert ChampionshipComparator.is_better(r1, r2) is True  # ID 3 < ID 7
    assert ChampionshipComparator.is_better(r2, r1) is False

    # Verify in sorting
    res = ChampionshipSorter.rank_entries([r2, r1], method="MergeSort")
    assert [e.racer_id for e in res.sorted_entries] == [3, 7]


# ============================================================================
# 2. CROSS-SORTING AGREEMENT ON DIVERSE DATASETS (SECTION 5.5)
# ============================================================================

def test_sorting_empty_and_singleton():
    """Edge cases: empty and single element."""
    empty_res = ChampionshipSorter.rank_entries([], method="MergeSort")
    assert empty_res.sorted_entries == []

    single = [ChampionshipEntry(racer_id=1, total_points=25)]
    single_res = ChampionshipSorter.rank_entries(single, method="QuickSort")
    assert len(single_res.sorted_entries) == 1


def test_sorting_agreement_random_input():
    """Merge Sort, Quick Sort, and Heap Sort must agree 100% on random inputs."""
    rng = random.Random(42)
    entries = [
        ChampionshipEntry(
            racer_id=i + 1,
            total_points=rng.randint(0, 100),
            wins=rng.randint(0, 4),
            sum_of_finish_positions=rng.randint(1, 20),
            best_fastest_lap=round(rng.uniform(25.0, 45.0), 2),
        )
        for i in range(25)
    ]
    assert ChampionshipSorter.verify_agreement(entries, k=5) is True


def test_sorting_agreement_duplicate_heavy():
    """Section 5.5: Duplicate-heavy inputs (tests Dutch National Flag 3-way partition)."""
    # 20 racers, but all share the same points (50) and wins (1)
    entries = [
        ChampionshipEntry(
            racer_id=i + 1,
            total_points=50,
            wins=1,
            sum_of_finish_positions=(i % 3) + 1,
            best_fastest_lap=30.0 if (i % 2 == 0) else 31.0,
        )
        for i in range(20)
    ]
    assert ChampionshipSorter.verify_agreement(entries, k=10) is True


def test_sorting_agreement_sorted_and_reverse_sorted():
    """Sorted and reverse-sorted inputs."""
    entries = [
        ChampionshipEntry(racer_id=i, total_points=(10 - i) * 10, wins=10 - i)
        for i in range(1, 11)
    ]
    # Already sorted descending
    assert ChampionshipSorter.verify_agreement(entries, k=3) is True

    # Reverse sorted ascending
    rev_entries = list(reversed(entries))
    assert ChampionshipSorter.verify_agreement(rev_entries, k=3) is True


# ============================================================================
# 3. TOP-K PRIORITY QUEUE EQUALITY (CHALLENGE 3 & EXP 5)
# ============================================================================

def test_top_k_equals_first_k_of_full_sort():
    """
    Section 5.5: Top-k equals the first k entries of a full sort.
    Tests both small k (k=3) and large k (k=n).
    """
    rng = random.Random(99)
    entries = [
        ChampionshipEntry(
            racer_id=i + 1,
            total_points=rng.randint(0, 80),
            wins=rng.randint(0, 3),
            sum_of_finish_positions=rng.randint(1, 15),
            best_fastest_lap=round(rng.uniform(26.0, 40.0), 2),
        )
        for i in range(30)
    ]

    full_sort = MergeSort.sort(entries).sorted_entries

    for k in [1, 3, 5, 10, 30]:
        top_k_res = TopKRetriever.retrieve_top_k(entries, k)
        top_k_ids = [e.racer_id for e in top_k_res.top_entries]
        expected_ids = [e.racer_id for e in full_sort[:k]]
        assert top_k_ids == expected_ids


def test_f1_points_table_allocation():
    """Section 4.6 Points table check: 25, 18, 15, 12, 10, 8, 6, 4, 2, 1."""
    expected = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
    for pos, pts in enumerate(expected, start=1):
        assert ChampionshipSorter.get_points_for_position(pos) == pts
    assert ChampionshipSorter.get_points_for_position(11) == 0
