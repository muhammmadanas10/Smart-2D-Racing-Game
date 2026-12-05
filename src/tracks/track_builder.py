"""
Track Builder and Registry Module
Constructs the 3 distinct playable circuits meeting all requirements of Section 4.1:
1. Monza Speed Ring (Circuit 1 - Temple-of-speed layout, chicanes, infield & Parabolica shortcuts)
2. Alpine Mountain Pass (Circuit 2 - Mountain elevation, hairpins, ridge shortcut & tunnel)
3. Cyber City Grid (Circuit 3 - Urban downtown grid, alley shortcuts, multi-cycles & cul-de-sacs)

Each circuit includes:
- >= 10 mandatory checkpoints (strictly sequenced)
- >= 2 designated shortcuts, each of which is LEGAL: a shortcut never bypasses a
  mandatory checkpoint, so using it is a real fuel/difficulty vs. time trade-off
- Multiple intersections and alternative paths
- At least one cycle and at least one dead-end vertex
- Fuel stations and Nitro pickups
- Multiple road difficulty levels (1 to 5)

Distances are always >= the straight-line distance between edge endpoints, which keeps
the A* heuristic (Euclidean distance x minimum cost-per-distance ratio) admissible.
"""

from __future__ import annotations
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple
from src.models.graph import Graph, Vertex, Edge, VertexType, EdgeStatus
from src.tracks.track_validator import TrackValidator


class TrackBuilder:
    """Builds and serializes the 3 mandatory championship circuits."""

    # Road classes used to derive travel time and fuel from the drawn road length.
    # speed = world units per second at normal pace; fuel = base fuel per world unit.
    ROAD_CLASSES = {
        "straight": {"speed": 24.0, "fuel": 0.0175, "difficulty": 1},
        "sweeper":  {"speed": 20.0, "fuel": 0.0183, "difficulty": 2},
        "chicane":  {"speed": 15.0, "fuel": 0.0195, "difficulty": 2},
        "outer":    {"speed": 18.0, "fuel": 0.0183, "difficulty": 2},
        "pickup":   {"speed": 16.0, "fuel": 0.0190, "difficulty": 3},
        "pitlane":  {"speed": 12.0, "fuel": 0.0160, "difficulty": 1},
        "gravel":   {"speed": 19.0, "fuel": 0.0360, "difficulty": 4},
        "banking":  {"speed": 11.0, "fuel": 0.0210, "difficulty": 3},
    }

    @staticmethod
    def _polyline_length(points: Sequence[Tuple[float, float]]) -> float:
        total = 0.0
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            total += ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        return total

    @classmethod
    def _shaped_edge(cls, g: Graph, edge_id: str, u: int, v: int,
                     shape: Sequence[Tuple[float, float]], road: str,
                     shortcut: bool = False, directed: bool = False) -> Edge:
        """Builds an edge whose distance is the drawn road length (never below straight line)."""
        a, b = g.get_vertex(u), g.get_vertex(v)
        pts = [(a.x, a.y)] + [tuple(p) for p in shape] + [(b.x, b.y)]
        dist = round(cls._polyline_length(pts) + 0.05, 1)
        rc = cls.ROAD_CLASSES[road]
        return Edge(
            id=edge_id, from_node=u, to_node=v,
            distance=dist,
            base_time=round(dist / rc["speed"], 1),
            fuel_cost=round(dist * rc["fuel"], 2),
            difficulty=rc["difficulty"],
            is_shortcut=shortcut, directed=directed,
            shape=[(float(p[0]), float(p[1])) for p in shape],
        )

    @staticmethod
    def _enforce_admissible_distances(g: Graph) -> Graph:
        """
        Guarantees distance(e) >= straight-line distance between its endpoints.
        This is the condition under which the Euclidean A* heuristic is admissible.
        """
        for e in g.edges.values():
            a, b = g.get_vertex(e.from_node), g.get_vertex(e.to_node)
            chord = a.distance_to(b)
            if e.distance < chord:
                e.distance = round(chord + 0.05, 1)
        return g

    # ------------------------------------------------------------------
    # Circuit 1
    # ------------------------------------------------------------------
    @classmethod
    def build_circuit_1(cls) -> Graph:
        """
        Circuit 1: 'Monza Speed Ring' (temple-of-speed layout).
        Main straight -> Rettifilo chicane -> Curva Grande -> Roggia -> Lesmo 1 & 2 ->
        Serraglio -> Ascari -> back straight -> Parabolica -> main straight.

        Legal shortcuts (no mandatory checkpoint is bypassed):
          * Infield service road 4 -> 22 -> 8 cuts Curva Grande + Roggia (vertex 6 is not a checkpoint).
          * Parabolica cut 18 -> 19 cuts the Parabolica (apex vertex 23 is not a checkpoint).
        Services: service-depot fuel loops (5, 15); nitro pickups on Lesmo outer (9) and Serraglio (13).
        Dead end: closed access road to the old high-speed banking (21).
        """
        g = Graph()
        V = VertexType
        vertices = [
            Vertex(id=1, x=440.0, y=612.0, type=V.START),
            Vertex(id=2, x=560.0, y=612.0, type=V.CHECKPOINT, checkpoint_order=1),
            Vertex(id=3, x=670.0, y=668.0, type=V.INTERSECTION),          # Rettifilo escape road
            Vertex(id=4, x=770.0, y=612.0, type=V.CHECKPOINT, checkpoint_order=2),
            Vertex(id=5, x=915.0, y=668.0, type=V.FUEL_STATION),          # East service depot
            Vertex(id=6, x=1010.0, y=470.0, type=V.INTERSECTION),         # Roggia entry
            Vertex(id=7, x=1080.0, y=395.0, type=V.INTERSECTION),         # Roggia outer line
            Vertex(id=8, x=990.0, y=330.0, type=V.CHECKPOINT, checkpoint_order=3),
            Vertex(id=9, x=1085.0, y=250.0, type=V.NITRO_PICKUP),         # Lesmo outer nitro
            Vertex(id=10, x=1015.0, y=180.0, type=V.CHECKPOINT, checkpoint_order=4),
            Vertex(id=11, x=965.0, y=62.0, type=V.INTERSECTION),          # Lesmo 2 outer line
            Vertex(id=12, x=850.0, y=112.0, type=V.CHECKPOINT, checkpoint_order=5),
            Vertex(id=13, x=740.0, y=58.0, type=V.NITRO_PICKUP),          # Serraglio nitro
            Vertex(id=14, x=625.0, y=150.0, type=V.CHECKPOINT, checkpoint_order=6),
            Vertex(id=15, x=470.0, y=95.0, type=V.FUEL_STATION),          # North service depot
            Vertex(id=16, x=470.0, y=240.0, type=V.CHECKPOINT, checkpoint_order=7),
            Vertex(id=17, x=345.0, y=212.0, type=V.INTERSECTION),         # Back-straight slip road
            Vertex(id=18, x=300.0, y=318.0, type=V.CHECKPOINT, checkpoint_order=8),
            Vertex(id=19, x=268.0, y=612.0, type=V.CHECKPOINT, checkpoint_order=9),
            Vertex(id=20, x=400.0, y=612.0, type=V.FINISH),
            Vertex(id=21, x=640.0, y=470.0, type=V.DEAD_END),             # Old banking (closed)
            Vertex(id=22, x=860.0, y=480.0, type=V.INTERSECTION),         # Infield service road
            Vertex(id=23, x=128.0, y=465.0, type=V.INTERSECTION),         # Parabolica apex
            Vertex(id=24, x=338.0, y=612.0, type=V.CHECKPOINT, checkpoint_order=10),
        ]
        for v in vertices:
            g.add_vertex(v)

        def E(edge_id, u, v, shape, road, shortcut=False, directed=False):
            g.add_edge(cls._shaped_edge(g, edge_id, u, v, shape, road, shortcut, directed))

        # Main straight & lap boundary (finish line 20 -> start grid 1 is one-way)
        E("e1_2", 1, 2, [], "straight")
        E("e19_24", 19, 24, [], "straight")
        E("e24_20", 24, 20, [], "straight")
        E("e20_1_lap", 20, 1, [], "straight", directed=True)
        # Rettifilo chicane vs. escape road
        E("e2_4_main", 2, 4, [(615, 612), (640, 590), (680, 590), (705, 612)], "chicane")
        E("e2_3", 2, 3, [(610, 645)], "outer")
        E("e3_4", 3, 4, [(725, 662)], "outer")
        # Closed banking access road (dead end)
        E("e2_21", 2, 21, [(592, 560), (605, 505)], "banking")
        # Curva Grande vs. east service depot (fuel)
        E("e4_6", 4, 6, [(880, 610), (965, 578), (1000, 525)], "sweeper")
        E("e4_5", 4, 5, [(840, 662)], "pitlane")
        E("e5_6", 5, 6, [(1000, 662), (1045, 560)], "pitlane")
        # Shortcut 1: infield service road (gravel) 4 -> 22 -> 8
        E("e4_22_sc", 4, 22, [(800, 548)], "gravel", shortcut=True)
        E("e22_8_sc", 22, 8, [(930, 420)], "gravel", shortcut=True)
        # Roggia chicane vs. outer line
        E("e6_8_main", 6, 8, [(1012, 420), (990, 402), (990, 372)], "chicane")
        E("e6_7", 6, 7, [(1062, 452)], "outer")
        E("e7_8", 7, 8, [(1062, 345)], "outer")
        # Lesmo 1 vs. outer nitro road
        E("e8_10_main", 8, 10, [(1012, 258)], "sweeper")
        E("e8_9", 8, 9, [(1052, 300)], "pickup")
        E("e9_10", 9, 10, [(1078, 195)], "pickup")
        # Lesmo 2 vs. outer line
        E("e10_12_main", 10, 12, [(1000, 132), (932, 106)], "sweeper")
        E("e10_11", 10, 11, [(1018, 92)], "outer")
        E("e11_12", 11, 12, [(900, 64)], "outer")
        # Serraglio straight vs. nitro service road
        E("e12_14_main", 12, 14, [(740, 128)], "straight")
        E("e12_13", 12, 13, [(800, 70)], "pickup")
        E("e13_14", 13, 14, [(670, 66)], "pickup")
        # Ascari chicane vs. north service depot (fuel)
        E("e14_16_main", 14, 16, [(570, 166), (552, 196), (515, 200), (490, 222)], "chicane")
        E("e14_15", 14, 15, [(560, 96)], "pitlane")
        E("e15_16", 15, 16, [(432, 150)], "pitlane")
        # Back straight vs. slip road
        E("e16_18_main", 16, 18, [(382, 280)], "straight")
        E("e16_17", 16, 17, [(400, 206)], "outer")
        E("e17_18", 17, 18, [(302, 262)], "outer")
        # Parabolica vs. Shortcut 2 (gravel cut through the Parabolica infield)
        E("e18_23", 18, 23, [(215, 332), (150, 385)], "sweeper")
        E("e23_19", 23, 19, [(130, 560), (190, 612)], "sweeper")
        E("e18_19_sc", 18, 19, [(286, 470)], "gravel", shortcut=True)
        return g

    # ------------------------------------------------------------------
    # Circuit 2
    # ------------------------------------------------------------------
    @staticmethod
    def build_circuit_2() -> Graph:
        """
        Circuit 2: 'Alpine Mountain Pass'
        Hairpins, ridge shortcut through the mountain saddle and a tunnel bypass.
        Legal shortcuts: 6 -> 24 -> 10 (vertex 8 is not a checkpoint) and 14 -> 18
        (vertex 16 is not a checkpoint).
        """
        g = Graph()
        V = VertexType
        vertices = [
            Vertex(id=1, x=80.0, y=600.0, type=V.START),
            Vertex(id=2, x=180.0, y=550.0, type=V.CHECKPOINT, checkpoint_order=1),
            Vertex(id=3, x=260.0, y=620.0, type=V.INTERSECTION),
            Vertex(id=4, x=340.0, y=520.0, type=V.CHECKPOINT, checkpoint_order=2),
            Vertex(id=5, x=420.0, y=620.0, type=V.NITRO_PICKUP),          # Nitro 1
            Vertex(id=6, x=480.0, y=480.0, type=V.CHECKPOINT, checkpoint_order=3),
            Vertex(id=7, x=580.0, y=580.0, type=V.FUEL_STATION),          # Fuel Station 1
            Vertex(id=8, x=640.0, y=420.0, type=V.INTERSECTION),          # Valley junction
            Vertex(id=9, x=750.0, y=520.0, type=V.INTERSECTION),
            Vertex(id=10, x=800.0, y=360.0, type=V.CHECKPOINT, checkpoint_order=4),
            Vertex(id=11, x=880.0, y=260.0, type=V.INTERSECTION),
            Vertex(id=12, x=800.0, y=180.0, type=V.CHECKPOINT, checkpoint_order=5),
            Vertex(id=13, x=700.0, y=100.0, type=V.NITRO_PICKUP),         # Nitro 2
            Vertex(id=14, x=620.0, y=200.0, type=V.CHECKPOINT, checkpoint_order=6),
            Vertex(id=15, x=520.0, y=100.0, type=V.FUEL_STATION),         # Fuel Station 2
            Vertex(id=16, x=460.0, y=220.0, type=V.INTERSECTION),         # Summit junction
            Vertex(id=17, x=380.0, y=120.0, type=V.INTERSECTION),
            Vertex(id=18, x=300.0, y=240.0, type=V.CHECKPOINT, checkpoint_order=7),
            Vertex(id=19, x=200.0, y=180.0, type=V.INTERSECTION),
            Vertex(id=20, x=150.0, y=320.0, type=V.CHECKPOINT, checkpoint_order=8),
            Vertex(id=21, x=100.0, y=440.0, type=V.CHECKPOINT, checkpoint_order=9),
            Vertex(id=22, x=80.0, y=520.0, type=V.FINISH),
            Vertex(id=23, x=920.0, y=80.0, type=V.DEAD_END),              # Cliff lookout
            Vertex(id=24, x=620.0, y=320.0, type=V.INTERSECTION),         # Mountain saddle
            Vertex(id=25, x=88.0, y=482.0, type=V.CHECKPOINT, checkpoint_order=10),  # Tunnel exit
        ]
        for v in vertices:
            g.add_vertex(v)

        edges = [
            Edge(id="a_1_2", from_node=1, to_node=2, distance=112.0, base_time=8.0, fuel_cost=3.2, difficulty=1),
            Edge(id="a_2_4_main", from_node=2, to_node=4, distance=163.0, base_time=12.0, fuel_cost=4.8, difficulty=2),
            Edge(id="a_2_3", from_node=2, to_node=3, distance=106.0, base_time=8.0, fuel_cost=2.8, difficulty=1),
            Edge(id="a_3_4", from_node=3, to_node=4, distance=128.0, base_time=9.0, fuel_cost=3.2, difficulty=2),
            Edge(id="a_4_6_main", from_node=4, to_node=6, distance=146.0, base_time=11.0, fuel_cost=4.4, difficulty=2),
            Edge(id="a_4_5", from_node=4, to_node=5, distance=128.0, base_time=9.0, fuel_cost=3.6, difficulty=3),
            Edge(id="a_5_6", from_node=5, to_node=6, distance=152.0, base_time=10.0, fuel_cost=4.0, difficulty=3),
            Edge(id="a_6_8_main", from_node=6, to_node=8, distance=171.0, base_time=13.0, fuel_cost=5.2, difficulty=2),
            Edge(id="a_6_7", from_node=6, to_node=7, distance=141.0, base_time=10.0, fuel_cost=4.0, difficulty=2),
            Edge(id="a_7_8", from_node=7, to_node=8, distance=171.0, base_time=12.0, fuel_cost=4.8, difficulty=2),
            # Ridge shortcut over the mountain saddle (bypasses valley junction 8)
            Edge(id="a_6_24_sc", from_node=6, to_node=24, distance=210.0, base_time=11.0, fuel_cost=10.0, difficulty=5, is_shortcut=True),
            Edge(id="a_24_10_sc", from_node=24, to_node=10, distance=184.0, base_time=10.0, fuel_cost=9.6, difficulty=5, is_shortcut=True),
            Edge(id="a_8_10_main", from_node=8, to_node=10, distance=171.0, base_time=13.0, fuel_cost=5.2, difficulty=2),
            Edge(id="a_8_9", from_node=8, to_node=9, distance=149.0, base_time=10.0, fuel_cost=4.0, difficulty=3),
            Edge(id="a_9_10", from_node=9, to_node=10, distance=168.0, base_time=12.0, fuel_cost=4.4, difficulty=3),
            Edge(id="a_10_12_main", from_node=10, to_node=12, distance=180.0, base_time=14.0, fuel_cost=5.6, difficulty=3),
            Edge(id="a_10_11", from_node=10, to_node=11, distance=128.0, base_time=9.0, fuel_cost=3.6, difficulty=2),
            Edge(id="a_11_12", from_node=11, to_node=12, distance=113.0, base_time=8.0, fuel_cost=3.2, difficulty=2),
            Edge(id="a_11_23_deadend", from_node=11, to_node=23, distance=184.0, base_time=15.0, fuel_cost=5.6, difficulty=4),
            Edge(id="a_12_14_main", from_node=12, to_node=14, distance=181.0, base_time=13.0, fuel_cost=5.2, difficulty=2),
            Edge(id="a_12_13", from_node=12, to_node=13, distance=128.0, base_time=9.0, fuel_cost=3.6, difficulty=3),
            Edge(id="a_13_14", from_node=13, to_node=14, distance=128.0, base_time=9.0, fuel_cost=3.6, difficulty=3),
            # Tunnel shortcut under the summit (bypasses summit junction 16)
            Edge(id="a_14_18_sc", from_node=14, to_node=18, distance=362.0, base_time=16.0, fuel_cost=12.0, difficulty=4,
                 is_shortcut=True, shape=[(460.0, 300.0)]),
            Edge(id="a_14_16_main", from_node=14, to_node=16, distance=161.0, base_time=12.0, fuel_cost=4.4, difficulty=2),
            Edge(id="a_14_15", from_node=14, to_node=15, distance=141.0, base_time=10.0, fuel_cost=4.0, difficulty=2),
            Edge(id="a_15_16", from_node=15, to_node=16, distance=134.0, base_time=9.0, fuel_cost=3.6, difficulty=2),
            Edge(id="a_16_18_main", from_node=16, to_node=18, distance=161.0, base_time=12.0, fuel_cost=4.4, difficulty=2),
            Edge(id="a_16_17", from_node=16, to_node=17, distance=128.0, base_time=9.0, fuel_cost=3.6, difficulty=3),
            Edge(id="a_17_18", from_node=17, to_node=18, distance=144.0, base_time=10.0, fuel_cost=4.0, difficulty=3),
            Edge(id="a_18_20_main", from_node=18, to_node=20, distance=170.0, base_time=12.0, fuel_cost=4.8, difficulty=2),
            Edge(id="a_18_19", from_node=18, to_node=19, distance=117.0, base_time=8.0, fuel_cost=3.2, difficulty=2),
            Edge(id="a_19_20", from_node=19, to_node=20, distance=149.0, base_time=10.0, fuel_cost=4.0, difficulty=2),
            Edge(id="a_20_21", from_node=20, to_node=21, distance=130.0, base_time=9.0, fuel_cost=3.6, difficulty=1),
            Edge(id="a_21_25", from_node=21, to_node=25, distance=44.0, base_time=3.0, fuel_cost=1.2, difficulty=1),
            Edge(id="a_25_22", from_node=25, to_node=22, distance=40.0, base_time=3.0, fuel_cost=1.2, difficulty=1),
            Edge(id="a_22_1_lap", from_node=22, to_node=1, distance=80.0, base_time=5.0, fuel_cost=2.0, difficulty=1, directed=True),
        ]
        for e in edges:
            g.add_edge(e)
        # Fuel calibration: scale so a 3-lap race stays fuel-feasible with two 40-unit stops.
        for e in g.edges.values():
            e.fuel_cost = round(e.fuel_cost * 0.8, 2)
        return TrackBuilder._enforce_admissible_distances(g)

    # ------------------------------------------------------------------
    # Circuit 3
    # ------------------------------------------------------------------
    @staticmethod
    def build_circuit_3() -> Graph:
        """
        Circuit 3: 'Cyber City Grid'
        Urban downtown grid with multiple cycles, canal aqueduct, overpass shortcuts and cul-de-sacs.
        Legal shortcuts: 4 -> 8 (vertex 6 not a checkpoint), 10 -> 14 (vertex 12 not a checkpoint),
        16 -> 20 (vertex 18 not a checkpoint).
        """
        g = Graph()
        V = VertexType
        vertices = [
            Vertex(id=1, x=80.0, y=300.0, type=V.START),
            Vertex(id=28, x=130.0, y=300.0, type=V.CHECKPOINT, checkpoint_order=1),  # Pit-exit timing line
            Vertex(id=2, x=180.0, y=300.0, type=V.CHECKPOINT, checkpoint_order=2),
            Vertex(id=3, x=180.0, y=420.0, type=V.INTERSECTION),
            Vertex(id=4, x=300.0, y=300.0, type=V.CHECKPOINT, checkpoint_order=3),
            Vertex(id=5, x=300.0, y=420.0, type=V.FUEL_STATION),          # Fuel Station 1
            Vertex(id=6, x=440.0, y=300.0, type=V.INTERSECTION),          # Plaza junction
            Vertex(id=7, x=440.0, y=420.0, type=V.INTERSECTION),
            Vertex(id=8, x=580.0, y=300.0, type=V.CHECKPOINT, checkpoint_order=4),
            Vertex(id=9, x=580.0, y=420.0, type=V.NITRO_PICKUP),          # Nitro 1
            Vertex(id=10, x=720.0, y=300.0, type=V.CHECKPOINT, checkpoint_order=5),
            Vertex(id=11, x=820.0, y=300.0, type=V.INTERSECTION),
            Vertex(id=12, x=820.0, y=180.0, type=V.INTERSECTION),         # Harbour junction
            Vertex(id=13, x=720.0, y=180.0, type=V.INTERSECTION),
            Vertex(id=14, x=600.0, y=180.0, type=V.CHECKPOINT, checkpoint_order=6),
            Vertex(id=15, x=600.0, y=80.0, type=V.FUEL_STATION),          # Fuel Station 2
            Vertex(id=16, x=460.0, y=180.0, type=V.CHECKPOINT, checkpoint_order=7),
            Vertex(id=17, x=460.0, y=80.0, type=V.NITRO_PICKUP),          # Nitro 2
            Vertex(id=18, x=320.0, y=180.0, type=V.INTERSECTION),         # Market junction
            Vertex(id=19, x=320.0, y=80.0, type=V.INTERSECTION),
            Vertex(id=20, x=200.0, y=180.0, type=V.CHECKPOINT, checkpoint_order=8),
            Vertex(id=21, x=200.0, y=80.0, type=V.FUEL_STATION),          # Fuel Station 3
            Vertex(id=22, x=120.0, y=180.0, type=V.CHECKPOINT, checkpoint_order=9),
            Vertex(id=23, x=60.0, y=180.0, type=V.INTERSECTION),
            Vertex(id=24, x=60.0, y=240.0, type=V.CHECKPOINT, checkpoint_order=10),
            Vertex(id=25, x=60.0, y=280.0, type=V.FINISH),
            Vertex(id=26, x=440.0, y=540.0, type=V.DEAD_END),             # Industrial cul-de-sac
            Vertex(id=27, x=820.0, y=80.0, type=V.DEAD_END),              # Harbour pier
        ]
        for v in vertices:
            g.add_vertex(v)

        edges = [
            Edge(id="c_1_28", from_node=1, to_node=28, distance=50.0, base_time=3.5, fuel_cost=1.4, difficulty=1),
            Edge(id="c_28_2", from_node=28, to_node=2, distance=50.0, base_time=3.5, fuel_cost=1.4, difficulty=1),
            Edge(id="c_2_4_main", from_node=2, to_node=4, distance=120.0, base_time=8.0, fuel_cost=3.2, difficulty=1),
            Edge(id="c_2_3", from_node=2, to_node=3, distance=120.0, base_time=8.0, fuel_cost=3.2, difficulty=1),
            Edge(id="c_3_5", from_node=3, to_node=5, distance=120.0, base_time=8.0, fuel_cost=3.2, difficulty=1),
            Edge(id="c_4_5", from_node=4, to_node=5, distance=120.0, base_time=8.0, fuel_cost=3.2, difficulty=1),
            # Shortcut 1: alleyway slipstream above the avenue (bypasses plaza junction 6)
            Edge(id="c_4_8_sc", from_node=4, to_node=8, distance=320.0, base_time=15.0, fuel_cost=10.0, difficulty=3,
                 is_shortcut=True, shape=[(370.0, 245.0), (510.0, 245.0)]),
            Edge(id="c_4_6_main", from_node=4, to_node=6, distance=140.0, base_time=9.0, fuel_cost=3.6, difficulty=1),
            Edge(id="c_5_7", from_node=5, to_node=7, distance=140.0, base_time=9.0, fuel_cost=3.6, difficulty=1),
            Edge(id="c_6_7", from_node=6, to_node=7, distance=120.0, base_time=8.0, fuel_cost=3.2, difficulty=1),
            Edge(id="c_7_26_deadend", from_node=7, to_node=26, distance=120.0, base_time=9.0, fuel_cost=3.2, difficulty=2),
            Edge(id="c_6_8_main", from_node=6, to_node=8, distance=140.0, base_time=9.0, fuel_cost=3.6, difficulty=1),
            Edge(id="c_7_9", from_node=7, to_node=9, distance=140.0, base_time=9.0, fuel_cost=3.6, difficulty=2),
            Edge(id="c_8_9", from_node=8, to_node=9, distance=120.0, base_time=8.0, fuel_cost=3.2, difficulty=2),
            Edge(id="c_8_10_main", from_node=8, to_node=10, distance=140.0, base_time=9.0, fuel_cost=3.6, difficulty=1),
            # Shortcut 2: canal aqueduct (bypasses harbour junction 12)
            Edge(id="c_10_14_sc", from_node=10, to_node=14, distance=170.0, base_time=9.0, fuel_cost=8.8, difficulty=4, is_shortcut=True),
            Edge(id="c_10_11", from_node=10, to_node=11, distance=100.0, base_time=7.0, fuel_cost=2.8, difficulty=1),
            Edge(id="c_11_12", from_node=11, to_node=12, distance=120.0, base_time=8.0, fuel_cost=3.2, difficulty=1),
            Edge(id="c_12_27_deadend", from_node=12, to_node=27, distance=100.0, base_time=8.0, fuel_cost=2.8, difficulty=3),
            Edge(id="c_12_14_main", from_node=12, to_node=14, distance=220.0, base_time=15.0, fuel_cost=6.0, difficulty=1),
            Edge(id="c_12_13", from_node=12, to_node=13, distance=100.0, base_time=7.0, fuel_cost=2.8, difficulty=1),
            Edge(id="c_13_14", from_node=13, to_node=14, distance=120.0, base_time=8.0, fuel_cost=3.2, difficulty=1),
            Edge(id="c_14_16_main", from_node=14, to_node=16, distance=140.0, base_time=9.0, fuel_cost=3.6, difficulty=1),
            Edge(id="c_14_15", from_node=14, to_node=15, distance=100.0, base_time=7.0, fuel_cost=2.8, difficulty=1),
            Edge(id="c_15_16", from_node=15, to_node=16, distance=172.0, base_time=11.0, fuel_cost=4.4, difficulty=1),
            # Shortcut 3: metro-rail overpass (bypasses market junction 18)
            Edge(id="c_16_20_sc", from_node=16, to_node=20, distance=300.0, base_time=13.0, fuel_cost=9.6, difficulty=3,
                 is_shortcut=True, shape=[(390.0, 240.0), (270.0, 240.0)]),
            Edge(id="c_16_18_main", from_node=16, to_node=18, distance=140.0, base_time=9.0, fuel_cost=3.6, difficulty=1),
            Edge(id="c_16_17", from_node=16, to_node=17, distance=100.0, base_time=7.0, fuel_cost=2.8, difficulty=2),
            Edge(id="c_17_18", from_node=17, to_node=18, distance=172.0, base_time=11.0, fuel_cost=4.4, difficulty=2),
            Edge(id="c_18_20_main", from_node=18, to_node=20, distance=120.0, base_time=8.0, fuel_cost=3.2, difficulty=1),
            Edge(id="c_18_19", from_node=18, to_node=19, distance=100.0, base_time=7.0, fuel_cost=2.8, difficulty=1),
            Edge(id="c_19_20", from_node=19, to_node=20, distance=156.0, base_time=10.0, fuel_cost=4.0, difficulty=1),
            Edge(id="c_20_22_main", from_node=20, to_node=22, distance=80.0, base_time=6.0, fuel_cost=2.4, difficulty=1),
            Edge(id="c_20_21", from_node=20, to_node=21, distance=128.0, base_time=8.0, fuel_cost=2.8, difficulty=1),
            Edge(id="c_21_22", from_node=21, to_node=22, distance=128.0, base_time=9.0, fuel_cost=3.6, difficulty=1),
            Edge(id="c_22_24_main", from_node=22, to_node=24, distance=85.0, base_time=6.0, fuel_cost=2.4, difficulty=1),
            Edge(id="c_22_23", from_node=22, to_node=23, distance=60.0, base_time=4.0, fuel_cost=1.6, difficulty=1),
            Edge(id="c_23_24", from_node=23, to_node=24, distance=60.0, base_time=4.0, fuel_cost=1.6, difficulty=1),
            Edge(id="c_24_25", from_node=24, to_node=25, distance=40.0, base_time=3.0, fuel_cost=1.2, difficulty=1),
            Edge(id="c_25_1_lap", from_node=25, to_node=1, distance=28.0, base_time=2.0, fuel_cost=0.8, difficulty=1, directed=True),
        ]
        for e in edges:
            g.add_edge(e)
        return TrackBuilder._enforce_admissible_distances(g)

    # ------------------------------------------------------------------
    # Registry
    # ------------------------------------------------------------------
    CIRCUIT_NAMES = (
        "Circuit 1 - Monza Speed Ring",
        "Circuit 2 - Alpine Mountain Pass",
        "Circuit 3 - Cyber City Grid",
    )

    GENERATED_INDEX = 4
    GENERATED_NAME = "Circuit 4 - Generated Circuit"
    _generated: Optional[Dict] = None      # serialized procedurally generated circuit (see TrackGenerator)
    generated_seed: Optional[int] = None

    @classmethod
    def register_generated(cls, graph: Graph, seed: Optional[int] = None) -> None:
        """Stores a generated circuit so it can be raced like circuits 1-3 (index 4)."""
        cls._generated = graph.to_dict()
        cls.generated_seed = seed

    @classmethod
    def has_generated(cls) -> bool:
        return cls._generated is not None

    @classmethod
    def build_by_index(cls, index: int) -> Graph:
        """Builds circuit 1, 2, 3 or the registered generated circuit (4) as a fresh, independent graph."""
        if index == cls.GENERATED_INDEX:
            if cls._generated is None:
                raise ValueError("No generated circuit registered yet")
            return Graph.from_dict(cls._generated)
        return (cls.build_circuit_1, cls.build_circuit_2, cls.build_circuit_3)[index - 1]()

    @classmethod
    def get_all_circuits(cls) -> Dict[str, Graph]:
        return {name: cls.build_by_index(i) for i, name in enumerate(cls.CIRCUIT_NAMES, start=1)}

    @classmethod
    def export_all_to_json(cls, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        circuits = cls.get_all_circuits()
        for idx, (name, graph) in enumerate(circuits.items(), start=1):
            filepath = os.path.join(directory, f"circuit_{idx}.json")
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(graph.to_dict(), f, indent=2)
