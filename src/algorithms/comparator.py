"""
Championship Comparator Module
Implements Section 4.6: Strict Total Order Comparator for Championship Standings.
Tie-Breaking Hierarchy:
1. Higher championship points
2. Higher race wins
3. Lower sum of finishing positions
4. Lower best fastest-lap time (seconds)
5. Lower racer ID (deterministic tie-breaker)
"""

from __future__ import annotations
from typing import Any
from src.models.records import ChampionshipEntry


class ChampionshipComparator:
    """
    Standard comparator enforcing Section 4.6 total order across all sorting methods.
    """

    @staticmethod
    def is_better(a: ChampionshipEntry, b: ChampionshipEntry) -> bool:
        """Returns True if racer 'a' strictly outranks racer 'b'."""
        # 1. Higher championship points
        if a.total_points != b.total_points:
            return a.total_points > b.total_points

        # 2. Higher race wins
        if a.wins != b.wins:
            return a.wins > b.wins

        # 3. Lower sum of finishing positions (lower is better)
        if a.sum_of_finish_positions != b.sum_of_finish_positions:
            return a.sum_of_finish_positions < b.sum_of_finish_positions

        # 4. Lower best fastest-lap time (lower is better)
        if a.best_fastest_lap != b.best_fastest_lap:
            return a.best_fastest_lap < b.best_fastest_lap

        # 5. Lower racer ID (tie-breaker)
        return a.racer_id < b.racer_id

    @staticmethod
    def compare(a: ChampionshipEntry, b: ChampionshipEntry) -> int:
        """
        Standard 3-way comparator:
        Returns -1 if 'a' ranks ahead of 'b',
        +1 if 'b' ranks ahead of 'a',
        0 if they are identical.
        """
        if a.racer_id == b.racer_id and a.total_points == b.total_points:
            return 0
        return -1 if ChampionshipComparator.is_better(a, b) else 1
