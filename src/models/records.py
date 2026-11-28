"""
Core Simulation and Championship Records
Implements Section 3.2 of the DAA Specification:
Racer, RaceResult, ChampionshipEntry, and Event records.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Any, Dict


class StrategyType(str, Enum):
    HUMAN = "Human"
    OPPONENT_1_FIXED = "Opponent1_Fixed"
    OPPONENT_2_SHORTCUT = "Opponent2_Shortcut"
    OPPONENT_3_SHORTEST_DIST = "Opponent3_ShortestDist"


class EventType(str, Enum):
    ROAD_BLOCKAGE = "RoadBlockage"
    SHORTCUT_TOGGLE = "ShortcutToggle"
    OIL_SPILL = "OilSpill"
    SPEED_RESTRICTION = "SpeedRestriction"
    FUEL_STATION_TOGGLE = "FuelStationToggle"
    NITRO_BOOSTER = "NitroBooster"


@dataclass
class Racer:
    id: int
    name: str
    is_human: bool
    strategy_type: StrategyType
    current_vertex: int
    fuel: float = 100.0
    nitro_charges: int = 1
    lap: int = 1
    next_checkpoint: int = 1
    total_time: float = 0.0

    # Extended telemetry fields
    is_dnf: bool = False
    dnf_reason: Optional[str] = None
    laps_completed: int = 0
    checkpoints_completed: int = 0
    fastest_lap_time: float = float("inf")
    current_lap_start_time: float = 0.0
    active_nitro_time_remaining: float = 0.0
    last_boost_seconds: float = 0.0      # real seconds of the last road driven under nitro
    path_history: List[int] = field(default_factory=list)

    # Strategy / command state (the same race rules apply to the player and opponents)
    nitro_request: bool = False          # Player armed nitro: consumed on the next edge departure
    pit_request: bool = False            # Player asked for a manual pit stop at the next reachable station
    pit_targets: Dict[int, float] = field(default_factory=dict)   # station vertex -> planned purchase this lap
    plan_via: Dict[int, List[int]] = field(default_factory=dict)  # checkpoint order -> waypoints to visit before it
    forced_path: List[int] = field(default_factory=list)          # Player-chosen detour (vertex sequence)
    forced_pickups: List[int] = field(default_factory=list)       # nitro pickups the PLAYER chose (GRAB NITRO)
    skip_fuel_lap: int = -1              # lap (laps_completed value) on which the player declined refuelling
    hold_position: bool = False          # Player chose to wait for a closed road to reopen
    fixed_route: List[int] = field(default_factory=list)          # Opponent 1 stored main route (one lap)
    route_pointer: int = 0               # Index of last fixed-route vertex reached
    wait_streak: float = 0.0             # Seconds spent waiting without moving (recovery policy)
    pit_stops: int = 0
    fuel_purchased: float = 0.0
    fuel_diversion: bool = False         # Reserve rule committed the car to a station: keep going there
    nitro_used: int = 0
    laps_target: int = 0                 # Race length, set by the engine (final-lap fuel reasoning)

    def __post_init__(self):
        if isinstance(self.strategy_type, str):
            self.strategy_type = StrategyType(self.strategy_type)
        if not self.path_history:
            self.path_history = [self.current_vertex]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "is_human": self.is_human,
            "strategy_type": self.strategy_type.value,
            "current_vertex": self.current_vertex,
            "fuel": self.fuel,
            "nitro_charges": self.nitro_charges,
            "lap": self.lap,
            "next_checkpoint": self.next_checkpoint,
            "total_time": self.total_time,
            "is_dnf": self.is_dnf,
            "fastest_lap_time": self.fastest_lap_time if self.fastest_lap_time != float("inf") else None,
        }


@dataclass
class RaceResult:
    race_id: int
    racer_id: int
    finish_position: int
    finish_time: float
    fastest_lap: float
    bonus_points: int = 0
    points_awarded: int = 0
    is_dnf: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "race_id": self.race_id,
            "racer_id": self.racer_id,
            "finish_position": self.finish_position,
            "finish_time": self.finish_time,
            "fastest_lap": self.fastest_lap,
            "bonus_points": self.bonus_points,
            "points_awarded": self.points_awarded,
            "is_dnf": self.is_dnf,
        }


@dataclass
class ChampionshipEntry:
    racer_id: int
    racer_name: str = ""
    total_points: int = 0
    wins: int = 0
    sum_of_finish_positions: int = 0
    best_fastest_lap: float = float("inf")
    races_entered: int = 0

    def add_result(self, result: RaceResult) -> None:
        self.races_entered += 1
        self.total_points += (result.points_awarded + result.bonus_points)
        if result.finish_position == 1 and not result.is_dnf:
            self.wins += 1
        self.sum_of_finish_positions += result.finish_position
        # A racer without a completed lap has no lap time (0 or inf): it never counts as "best".
        if 0.0 < result.fastest_lap < self.best_fastest_lap:
            self.best_fastest_lap = result.fastest_lap

    def to_dict(self) -> Dict[str, Any]:
        return {
            "racer_id": self.racer_id,
            "racer_name": self.racer_name,
            "total_points": self.total_points,
            "wins": self.wins,
            "sum_of_finish_positions": self.sum_of_finish_positions,
            "best_fastest_lap": self.best_fastest_lap if self.best_fastest_lap != float("inf") else None,
            "races_entered": self.races_entered,
        }


@dataclass(order=True)
class Event:
    """
    Min-heap priority queue keying: (triggerTime, priority, insertionSequence)
    Lower priority number fires first. insertionSequence guarantees total determinism.
    """
    trigger_time: float
    priority: int
    insertion_sequence: int
    
    # Non-comparison payload fields
    event_id: str = field(compare=False)
    event_type: EventType = field(compare=False)
    target_id: str = field(compare=False)  # Edge ID or Vertex ID as string
    duration: float = field(compare=False, default=0.0)
    cancelled: bool = field(compare=False, default=False)
    payload: Dict[str, Any] = field(compare=False, default_factory=dict)

    def __post_init__(self):
        if isinstance(self.event_type, str):
            self.event_type = EventType(self.event_type)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "trigger_time": self.trigger_time,
            "priority": self.priority,
            "insertion_sequence": self.insertion_sequence,
            "target_id": self.target_id,
            "duration": self.duration,
            "cancelled": self.cancelled,
            "payload": self.payload,
        }
