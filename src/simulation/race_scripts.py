"""
Race Event Scripts
Deterministic, per-circuit schedules of the six Section 4.5 event types. Every target ID is a
real edge/vertex of that circuit (validated when scheduled), and every temporary effect has a
duration so its expiry/restore event is scheduled deterministically by the EventManager.

Trigger times are expressed as fractions of the expected race length so the same script works
for 1, 2 or 3 laps: t = fraction x (laps x reference lap time).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional
from src.models.graph import Graph
from src.models.records import EventType
from src.simulation.event_manager import EventManager


@dataclass(frozen=True)
class ScriptedEvent:
    fraction: float               # position in the race (0..1) where the event triggers
    event_type: EventType
    target_id: str
    duration: float
    label: str                    # broadcast caption, e.g. "OIL ON TRACK - LESMO 1"
    payload: Optional[Dict] = None
    cancel_at: Optional[float] = None   # race control cancels it at this fraction (before it fires)
    cancel_reason: str = ""


# Reference lap time (seconds) used to place events; close to a Balanced lap on each circuit.
REFERENCE_LAP_TIME = {1: 110.0, 2: 128.0, 3: 92.0}

SCRIPTS: Dict[int, List[ScriptedEvent]] = {
    1: [
        ScriptedEvent(0.10, EventType.OIL_SPILL, "e8_10_main", 22.0, "OIL ON TRACK - LESMO 1",
                      {"difficulty_penalty": 2, "speed_cap": 0.55}),
        ScriptedEvent(0.22, EventType.SPEED_RESTRICTION, "e12_14_main", 18.0, "SLOW ZONE - SERRAGLIO",
                      {"speed_cap": 0.5}),
        ScriptedEvent(0.30, EventType.SHORTCUT_TOGGLE, "e18_19_sc", 30.0, "PARABOLICA CUT CLOSED"),
        ScriptedEvent(0.38, EventType.FUEL_STATION_TOGGLE, "15", 30.0, "NORTH DEPOT FUEL OFFLINE",
                      {"active": False}),
        ScriptedEvent(0.46, EventType.NITRO_BOOSTER, "9", 25.0, "NITRO BOOSTER LIVE - LESMO OUTER"),
        ScriptedEvent(0.56, EventType.ROAD_BLOCKAGE, "e2_4_main", 26.0, "RED FLAG ZONE - RETTIFILO CLOSED"),
        ScriptedEvent(0.70, EventType.ROAD_BLOCKAGE, "e4_22_sc", 24.0, "INFIELD ROAD BLOCKED - DEBRIS"),
        ScriptedEvent(0.80, EventType.NITRO_BOOSTER, "13", 25.0, "NITRO BOOSTER LIVE - SERRAGLIO"),
        ScriptedEvent(0.66, EventType.SPEED_RESTRICTION, "e12_14_main", 18.0, "RAIN SLOW ZONE - SERRAGLIO",
                      {"speed_cap": 0.5}, cancel_at=0.60, cancel_reason="RAIN FORECAST CLEARED"),
    ],
    2: [
        ScriptedEvent(0.12, EventType.SPEED_RESTRICTION, "a_4_6_main", 18.0, "FOG - HAIRPIN 2 SPEED LIMIT",
                      {"speed_cap": 0.5}),
        ScriptedEvent(0.24, EventType.OIL_SPILL, "a_10_12_main", 22.0, "ICE PATCH - SUMMIT ROAD",
                      {"difficulty_penalty": 2, "speed_cap": 0.6}),
        ScriptedEvent(0.34, EventType.SHORTCUT_TOGGLE, "a_14_18_sc", 30.0, "TUNNEL CLOSED"),
        ScriptedEvent(0.44, EventType.FUEL_STATION_TOGGLE, "7", 30.0, "VALLEY FUEL OFFLINE", {"active": False}),
        ScriptedEvent(0.52, EventType.NITRO_BOOSTER, "5", 25.0, "NITRO BOOSTER LIVE - LOWER PASS"),
        ScriptedEvent(0.62, EventType.ROAD_BLOCKAGE, "a_18_20_main", 24.0, "ROCKFALL - DESCENT CLOSED"),
        ScriptedEvent(0.78, EventType.NITRO_BOOSTER, "13", 25.0, "NITRO BOOSTER LIVE - RIDGE"),
        ScriptedEvent(0.70, EventType.SPEED_RESTRICTION, "a_4_6_main", 18.0, "AVALANCHE WATCH - HAIRPIN 2",
                      {"speed_cap": 0.5}, cancel_at=0.64, cancel_reason="SNOW SLOPE DECLARED SAFE"),
    ],
    3: [
        ScriptedEvent(0.10, EventType.SPEED_RESTRICTION, "c_8_10_main", 15.0, "SCHOOL ZONE - AVENUE 4",
                      {"speed_cap": 0.5}),
        ScriptedEvent(0.22, EventType.OIL_SPILL, "c_14_16_main", 20.0, "DIESEL SPILL - MARKET ST",
                      {"difficulty_penalty": 2, "speed_cap": 0.6}),
        ScriptedEvent(0.32, EventType.SHORTCUT_TOGGLE, "c_10_14_sc", 28.0, "AQUEDUCT GATE CLOSED"),
        ScriptedEvent(0.42, EventType.FUEL_STATION_TOGGLE, "15", 30.0, "HARBOUR FUEL OFFLINE", {"active": False}),
        ScriptedEvent(0.50, EventType.NITRO_BOOSTER, "9", 25.0, "NITRO BOOSTER LIVE - PLAZA"),
        ScriptedEvent(0.60, EventType.ROAD_BLOCKAGE, "c_2_4_main", 24.0, "CONSTRUCTION - AVENUE 1 CLOSED"),
        ScriptedEvent(0.76, EventType.NITRO_BOOSTER, "17", 25.0, "NITRO BOOSTER LIVE - OVERPASS"),
        ScriptedEvent(0.70, EventType.SPEED_RESTRICTION, "c_8_10_main", 15.0, "PARADE CLOSURE - AVENUE 4",
                      {"speed_cap": 0.5}, cancel_at=0.66, cancel_reason="PARADE POSTPONED"),
    ],
}


def auto_script(graph: Graph) -> List[ScriptedEvent]:
    """Deterministic event script for a generated circuit: one event of each type on suitable targets."""
    from src.models.graph import VertexType
    edges = sorted(graph.edges.values(), key=lambda e: e.id)
    main = [e for e in edges if not e.is_shortcut and not e.directed and e.difficulty <= 2]
    sc = [e for e in edges if e.is_shortcut]
    fuel = sorted(v.id for v in graph.vertices.values() if v.type == VertexType.FUEL_STATION)
    nitro = sorted(v.id for v in graph.vertices.values() if v.type == VertexType.NITRO_PICKUP)
    out: List[ScriptedEvent] = []
    if main:
        out.append(ScriptedEvent(0.12, EventType.OIL_SPILL, main[len(main) // 3].id, 22.0, "OIL ON TRACK",
                                 {"difficulty_penalty": 2, "speed_cap": 0.55}))
        out.append(ScriptedEvent(0.25, EventType.SPEED_RESTRICTION, main[2 * len(main) // 3].id, 18.0, "SLOW ZONE",
                                 {"speed_cap": 0.5}))
        out.append(ScriptedEvent(0.58, EventType.ROAD_BLOCKAGE, main[len(main) // 2].id, 24.0, "ROAD CLOSED - DEBRIS"))
        out.append(ScriptedEvent(0.70, EventType.SPEED_RESTRICTION, main[len(main) // 3].id, 18.0, "RAIN SLOW ZONE",
                                 {"speed_cap": 0.5}, cancel_at=0.64, cancel_reason="RAIN FORECAST CLEARED"))
    if sc:
        out.append(ScriptedEvent(0.34, EventType.SHORTCUT_TOGGLE, sc[0].id, 28.0, "SHORTCUT CLOSED"))
    if fuel:
        out.append(ScriptedEvent(0.42, EventType.FUEL_STATION_TOGGLE, str(fuel[-1]), 30.0, "FUEL STATION OFFLINE", {"active": False}))
    if nitro:
        out.append(ScriptedEvent(0.5, EventType.NITRO_BOOSTER, str(nitro[0]), 25.0, "NITRO BOOSTER LIVE"))
    return out


def schedule_race_script(event_manager: EventManager, graph: Graph, circuit_index: int,
                         total_laps: int) -> Dict[str, str]:
    """
    Schedules the circuit's script and returns {event_id: broadcast label}.
    Events with a missing target are skipped (validation before scheduling).
    """
    labels: Dict[str, str] = {}
    race_len = REFERENCE_LAP_TIME.get(circuit_index, 110.0) * max(1, total_laps)
    for se in SCRIPTS.get(circuit_index) or auto_script(graph):
        is_vertex = se.event_type in (EventType.FUEL_STATION_TOGGLE, EventType.NITRO_BOOSTER)
        exists = (graph.get_vertex(int(se.target_id)) is not None) if is_vertex else (graph.get_edge(se.target_id) is not None)
        if not exists:
            continue
        evt = event_manager.schedule_event(se.event_type, trigger_time=round(se.fraction * race_len, 1),
                                           target_id=se.target_id, duration=se.duration,
                                           payload=dict(se.payload) if se.payload else None)
        labels[evt.event_id] = se.label
        if se.cancel_at is not None:
            event_manager.schedule_cancellation(evt.event_id, round(se.cancel_at * race_len, 1), se.cancel_reason)
    return labels
