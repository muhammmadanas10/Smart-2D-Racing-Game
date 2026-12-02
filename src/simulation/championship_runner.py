"""
Championship Season Runner Module
Implements Section 2.2:
Multi-race championship flow across Circuit 1, Circuit 2, and Circuit 3.
Records results, updates tournament standings, and crowns the Champion.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Any, Optional
from src.models.records import Racer, RaceResult, ChampionshipEntry, StrategyType
from src.tracks.track_builder import TrackBuilder
from src.simulation.race_engine import RaceEngine, RaceConfig
from src.algorithms.championship_sorter import ChampionshipSorter


@dataclass
class ChampionshipSeason:
    season_name: str
    standings: Dict[int, ChampionshipEntry] = field(default_factory=dict)
    race_history: List[List[RaceResult]] = field(default_factory=list)
    current_race_index: int = 0
    total_races: int = 3
    is_completed: bool = False


class ChampionshipRunner:
    """Orchestrates an entire 3-circuit championship season."""

    @staticmethod
    def initialize_season(racer_names_and_strategies: List[Tuple[str, StrategyType, bool]],
                          season_name: str = "Grand Prix Season 2026") -> Tuple[ChampionshipSeason, List[Racer]]:
        season = ChampionshipSeason(season_name=season_name)
        racers: List[Racer] = []

        for idx, (name, strat, is_human) in enumerate(racer_names_and_strategies, start=1):
            racer = Racer(
                id=idx,
                name=name,
                is_human=is_human,
                strategy_type=strat,
                current_vertex=1,
            )
            racers.append(racer)
            season.standings[idx] = ChampionshipEntry(racer_id=idx, racer_name=name)

        return season, racers

    @staticmethod
    def run_full_championship(season: ChampionshipSeason, racers: List[Racer], total_laps: int = 2) -> List[ChampionshipEntry]:
        """
        Runs all 3 championship races (Monza -> Alpine -> Cyber City)
        and returns the final sorted standings.
        """
        circuits = [
            ("Race 1: Monza Speed Ring", TrackBuilder.build_circuit_1()),
            ("Race 2: Alpine Mountain Pass", TrackBuilder.build_circuit_2()),
            ("Race 3: Cyber City Grid", TrackBuilder.build_circuit_3()),
        ]

        for race_num, (circuit_name, graph) in enumerate(circuits, start=1):
            config = RaceConfig(race_id=race_num, total_laps=total_laps)
            engine = RaceEngine(graph, racers, config)
            race_results = engine.run_race_to_completion()
            season.race_history.append(race_results)

            # Update championship entries
            for res in race_results:
                season.standings[res.racer_id].add_result(res)

        season.is_completed = True

        # Sort final standings using MergeSort and 5-tier comparator
        sorted_standings = ChampionshipSorter.rank_entries(
            list(season.standings.values()), method="MergeSort"
        ).sorted_entries

        return sorted_standings
