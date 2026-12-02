"""
Championship Session (GUI-independent season state)
Implements the Section 2.2 championship flow:
  select/follow circuit order -> plan -> race -> record results & award points ->
  update the leaderboard with the common comparator + sorting algorithms -> repeat ->
  declare the champion after the final race.

The GUI screens only read and drive this object; every rule lives here or in the engine.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from src.models.graph import Graph
from src.models.cost_model import CostPreset
from src.models.records import Racer, RaceResult, ChampionshipEntry, StrategyType
from src.tracks.track_builder import TrackBuilder
from src.simulation.race_engine import RaceEngine, RaceConfig
from src.simulation.race_scripts import schedule_race_script
from src.algorithms.championship_sorter import ChampionshipSorter
from src.algorithms.merge_sort import SortResult


@dataclass(frozen=True)
class Driver:
    racer_id: int
    name: str
    code: str               # three-letter timing-tower code
    team: str
    strategy: StrategyType
    color: str              # team colour (hex)
    livery: str             # sprite livery key
    blurb: str


@dataclass(frozen=True)
class RoundInfo:
    index: int              # 1-based
    circuit_name: str
    short_name: str
    location: str
    nickname: str


ROUNDS: Tuple[RoundInfo, ...] = (
    RoundInfo(1, TrackBuilder.CIRCUIT_NAMES[0], "MONZA SPEED RING", "Parco di Monza", "TEMPLE OF SPEED"),
    RoundInfo(2, TrackBuilder.CIRCUIT_NAMES[1], "ALPINE MOUNTAIN PASS", "Passo Alto", "THE CLIMB"),
    RoundInfo(3, TrackBuilder.CIRCUIT_NAMES[2], "CYBER CITY GRID", "Harbour District", "NIGHT STREETS"),
    RoundInfo(4, TrackBuilder.GENERATED_NAME, "GENERATED CIRCUIT", "Procedural", "MST + BACKTRACKING"),
)

DRIVERS: Tuple[Driver, ...] = (
    Driver(1, "You", "YOU", "Apex Rush Works", StrategyType.HUMAN, "#2f7df6", "bmw",
           "BMW M3 GTR - you set the strategy: preset, nitro, pit calls and detours."),
    Driver(2, "Marco Ferrante", "FER", "Scuderia Rossa", StrategyType.OPPONENT_1_FIXED, "#e0313b", "rossa",
           "Drives one stored main route. Takes a fixed detour if a road closes."),
    Driver(3, "Kenji Sato", "SAT", "Solaris Racing", StrategyType.OPPONENT_2_SHORTCUT, "#f2b705", "solaris",
           "Takes every open shortcut. Falls back to the main road when it closes."),
    Driver(4, "Lena Vogel", "VOG", "Verde Motorsport", StrategyType.OPPONENT_3_SHORTEST_DIST, "#19b36b", "verde",
           "Always re-plans the shortest total distance."),
)


@dataclass
class RoundRecord:
    round_info: RoundInfo
    results: List[RaceResult]
    standings_before: List[int]          # racer ids in order before the round
    standings_after: List[int]


class ChampionshipSession:
    """Holds one season: lineup, round order, results history and standings."""

    def __init__(self, laps: int = 2, mode: str = "championship", rounds: Optional[List[int]] = None):
        self.laps = max(1, int(laps))
        self.mode = mode
        self.round_order: List[int] = rounds or [1, 2, 3]
        self.current_round_pos: int = 0
        self.drivers: Dict[int, Driver] = {d.racer_id: d for d in DRIVERS}
        self.standings: Dict[int, ChampionshipEntry] = {
            d.racer_id: ChampionshipEntry(racer_id=d.racer_id, racer_name=d.name) for d in DRIVERS}
        self.history: List[RoundRecord] = []
        self.player_preset: CostPreset = CostPreset.BALANCED
        self.player_pickups: Dict[int, List[int]] = {}     # circuit index -> pickups the player chose
        self.nitro_budget: int = 20
        self.engine: Optional[RaceEngine] = None
        self.graph: Optional[Graph] = None
        self.event_labels: Dict[str, str] = {}
        self.last_sort: Optional[SortResult] = None

    # ------------------------------------------------------------------
    @property
    def total_rounds(self) -> int:
        return len(self.round_order)

    @property
    def current_round(self) -> RoundInfo:
        return ROUNDS[self.round_order[self.current_round_pos] - 1]

    @property
    def is_complete(self) -> bool:
        return len(self.history) >= self.total_rounds

    @property
    def is_last_round(self) -> bool:
        return self.current_round_pos >= self.total_rounds - 1

    def build_preview_graph(self) -> Graph:
        """Fresh copy of the current round's circuit for briefing previews."""
        return TrackBuilder.build_by_index(self.current_round.index)

    def make_racers(self) -> List[Racer]:
        return [Racer(id=d.racer_id, name=d.name, is_human=d.strategy == StrategyType.HUMAN,
                      strategy_type=d.strategy, current_vertex=1) for d in DRIVERS]

    def start_round(self) -> RaceEngine:
        """Builds the circuit, the racers and the scripted events for the current round."""
        info = self.current_round
        self.graph = TrackBuilder.build_by_index(info.index)
        config = RaceConfig(race_id=len(self.history) + 1, total_laps=self.laps,
                            human_preset=self.player_preset, nitro_budget=self.nitro_budget,
                            player_pickups=list(self.player_pickups.get(info.index, [])))
        self.engine = RaceEngine(self.graph, self.make_racers(), config)
        self.event_labels = schedule_race_script(self.engine.event_manager, self.graph, info.index, self.laps)
        return self.engine

    def record_round(self, results: List[RaceResult]) -> RoundRecord:
        before = [e.racer_id for e in self.sorted_standings()]
        for res in results:
            self.standings[res.racer_id].add_result(res)
        after = [e.racer_id for e in self.sorted_standings()]
        rec = RoundRecord(self.current_round, list(results), before, after)
        self.history.append(rec)
        return rec

    def advance(self) -> bool:
        """Moves to the next round. Returns False when the season is over."""
        if self.current_round_pos < self.total_rounds - 1:
            self.current_round_pos += 1
            self.engine = None
            return True
        return False

    def sorted_standings(self, method: str = "MergeSort") -> List[ChampionshipEntry]:
        """Section 4.6 total order via the chosen sort (Merge Sort is the primary ranking)."""
        res = ChampionshipSorter.rank_entries(list(self.standings.values()), method=method)
        self.last_sort = res
        return res.sorted_entries

    def verify_rankings(self) -> bool:
        """Merge, Quick and Heap Sort plus top-k must agree on the same comparator."""
        return ChampionshipSorter.verify_agreement(list(self.standings.values()), k=3)

    def champion(self) -> Optional[ChampionshipEntry]:
        if not self.is_complete:
            return None
        return self.sorted_standings()[0]
