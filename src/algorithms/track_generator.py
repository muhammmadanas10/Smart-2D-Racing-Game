"""
Procedural Track Generator (Act 4, Challenge 1)

Pipeline (Section 5.4), one attempt:
  1. Place vertices   : an outer ring (the racing loop) + random infield vertices.
  2. Candidate roads  : ring neighbours + each infield vertex to its nearest vertices (undirected).
  3. Connectivity     : the candidate graph must be connected, otherwise Kruskal would only give a
                        minimum spanning FOREST -> the attempt is rejected.
  4. MST backbone     : Kruskal (union-find) on road length.
  5. Extra roads      : the outer ring (laps + cycles + alternatives) and two shortcut chords.
                        The one-way lap edge (finish -> start) is added AFTER the MST.
  6. Backtracking     : places checkpoints 1..K, fuel stations and nitro pickups under constraints,
                        undoing assignments that lead to dead ends.
  7. Validation       : TrackValidator (checkpoint order, directed lap return, >= 2 alternative routes,
                        feasible 3-lap fuel plan, cycles, dead end, ...).
  8. Opponent check   : a headless 2-lap and 3-lap race; every rule-based opponent (Section 4.4
                        refuelling rules) must finish. A layout where the fixed rules would strand a car
                        (e.g. both stations on spurs late in the lap) is rejected like any other.
                        Rejected attempts are logged with the reason and the generator retries,
                        up to `max_attempts`.

Backtracking pruning rules (each removes only assignments that could never be valid):
  R1 Shortcut legality : a checkpoint may not sit on a ring vertex that a shortcut skips
                         (otherwise the shortcut would bypass a mandatory checkpoint).
  R2 Capacity bound    : if fewer ring positions remain than checkpoints still to place, stop this
                         branch (no completion exists).
  R3 Fuel spacing      : fuel stations at least FUEL_SPACING apart (one station per region of track).
  R4 Degree cap        : services only on vertices of degree <= 4 (keeps busy junctions clear).
  R5 Pickup spacing    : nitro pickups away from fuel stations and from each other.
Worst case the search is exponential in the number of placed features; the ordering (ideal-spacing
first) plus R1-R5 keep the explored-state count small in practice (counted in `stats`).
"""

from __future__ import annotations
import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from src.models.graph import Graph, Vertex, Edge, VertexType
from src.algorithms.mst import KruskalMST
from src.tracks.track_validator import TrackValidator, TrackValidationError

FUEL_SPACING = 260.0
PICKUP_GAP_FUEL = 140.0
PICKUP_GAP = 200.0
MAX_BACKTRACK_STATES = 20000


@dataclass
class GenerationAttempt:
    attempt: int
    positions: Dict[int, Tuple[float, float]]
    candidate_pairs: List[Tuple[int, int]]
    mst_pairs: List[Tuple[int, int]] = field(default_factory=list)
    graph: Optional[Graph] = None
    accepted: bool = False
    reason: str = ""
    stage: str = ""
    stats: Dict[str, float] = field(default_factory=dict)


class TrackGenerator:
    """Procedurally generates valid circuits with an MST backbone and backtracking placement."""

    def __init__(self, seed: Optional[int] = 42):
        self.seed = seed
        self.rng = random.Random(seed)
        self.rejected_candidates_log: List[Dict] = []
        self.attempts: List[GenerationAttempt] = []

    # ------------------------------------------------------------------
    def generate_procedural_track(self, num_checkpoints: int = 10, max_attempts: int = 12) -> Tuple[Graph, List[Dict]]:
        for attempt in range(1, max_attempts + 1):
            t0 = time.perf_counter()
            att = self._attempt(attempt, num_checkpoints)
            att.stats["time_ms"] = (time.perf_counter() - t0) * 1000.0
            self.attempts.append(att)
            if att.accepted:
                return att.graph, self.rejected_candidates_log
            self.rejected_candidates_log.append({"attempt": attempt, "stage": att.stage, "reason": att.reason,
                                                 "execution_time_ms": att.stats["time_ms"]})
        raise RuntimeError(f"Failed to generate a valid circuit within {max_attempts} attempts")

    # ------------------------------------------------------------------
    def _attempt(self, attempt: int, k: int) -> GenerationAttempt:
        rng = self.rng
        n_ring = k + 8
        n_in = rng.randint(5, 7)
        cx, cy = 600.0, 360.0
        rx, ry = rng.uniform(400, 460), rng.uniform(230, 270)
        pos: Dict[int, Tuple[float, float]] = {}
        # 1. vertices: ring (clockwise from the bottom-left) + infield
        for i in range(n_ring):
            a = math.pi * 0.75 + 2 * math.pi * (i + rng.uniform(-0.18, 0.18)) / n_ring
            r = rng.uniform(0.9, 1.08)
            pos[i + 1] = (round(cx + math.cos(a) * rx * r, 1), round(cy + math.sin(a) * ry * r, 1))
        ring = list(range(1, n_ring + 1))
        tries = 0
        while len(pos) < n_ring + n_in and tries < 400:
            tries += 1
            a, d = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random())
            p = (round(cx + math.cos(a) * rx * 0.62 * d, 1), round(cy + math.sin(a) * ry * 0.62 * d, 1))
            if all(math.dist(p, q) > 85 for q in pos.values()):
                pos[len(pos) + 1] = p
        infield = [v for v in pos if v > n_ring]

        # 2. candidate roads
        pairs: Set[Tuple[int, int]] = set()
        for i in range(n_ring):
            a, b = ring[i], ring[(i + 1) % n_ring]
            pairs.add((min(a, b), max(a, b)))
        for v in infield:
            near = sorted((u for u in pos if u != v), key=lambda u: math.dist(pos[u], pos[v]))
            for u in near[:3]:
                if math.dist(pos[u], pos[v]) < 300:
                    pairs.add((min(u, v), max(u, v)))
        att = GenerationAttempt(attempt, dict(pos), sorted(pairs))

        cand = Graph()
        for v, (x, y) in pos.items():
            cand.add_vertex(Vertex(id=v, x=x, y=y, type=VertexType.INTERSECTION))
        for a, b in sorted(pairs):
            d = math.dist(pos[a], pos[b])
            cand.add_edge(Edge(id=f"c{a}_{b}", from_node=a, to_node=b, distance=round(d + 0.05, 1),
                               base_time=round(d / 18, 1), fuel_cost=round(d * 0.02, 2), difficulty=1))

        # 3 + 4. connectivity, then Kruskal
        mst = KruskalMST.compute_mst(cand, weight_attribute="distance")
        att.mst_pairs = [(min(e.from_node, e.to_node), max(e.from_node, e.to_node)) for e in mst.mst_edges]
        att.stats["mst_weight"] = mst.total_weight
        if not mst.is_connected:
            att.stage, att.reason = "MST", "Candidate road graph is disconnected - Kruskal would only give a spanning forest"
            return att

        # 5. extra roads: the ring (laps, cycles) + 2 shortcut chords that cut a corner of the ring
        final_pairs = set(att.mst_pairs) | {(min(ring[i], ring[(i + 1) % n_ring]), max(ring[i], ring[(i + 1) % n_ring]))
                                           for i in range(n_ring)}
        chords: List[Tuple[int, int]] = []
        starts = list(range(2, n_ring - 4))
        rng.shuffle(starts)
        for s in starts:
            span = rng.choice((3, 4))
            if s + span > n_ring - 1:
                continue
            if any(not (s + span <= c0 or s >= c1) for c0, c1 in chords):
                continue
            chords.append((s, s + span))
            if len(chords) == 2:
                break
        if len(chords) < 2:
            att.stage, att.reason = "SHORTCUTS", "Could not fit two non-overlapping shortcut chords"
            return att

        # 6. backtracking placement
        degree: Dict[int, int] = {v: 0 for v in pos}
        for a, b in final_pairs | set(chords):
            degree[a] += 1
            degree[b] += 1
        skipped = {i for c0, c1 in chords for i in range(c0 + 1, c1)}
        placement, stats = self._backtrack(ring, infield, pos, degree, skipped, k)
        att.stats.update(stats)
        if placement is None:
            att.stage, att.reason = "BACKTRACKING", f"No placement satisfies the constraints ({stats['explored']} states explored)"
            return att

        g = self._build_graph(pos, ring, infield, final_pairs, chords, placement)
        att.graph = g
        # 7. validation
        try:
            TrackValidator.validate_track(g, name=f"Generated #{attempt}")
        except TrackValidationError as err:
            att.stage, att.reason = "VALIDATOR", str(err).split("] ", 1)[-1]
            return att
        # 8. the deterministic opponents must be able to finish on this layout
        stuck = self.opponents_stuck(g)
        if stuck:
            att.stage, att.reason = "OPPONENTS", stuck
            return att
        att.accepted = True
        return att

    @staticmethod
    def opponents_stuck(graph: Graph) -> str:
        """Runs headless 2- and 3-lap races on a copy; returns why an opponent failed ('' = all finished)."""
        from src.models.records import Racer, StrategyType
        from src.simulation.race_engine import RaceEngine, RaceConfig
        kinds = [StrategyType.HUMAN, StrategyType.OPPONENT_1_FIXED,
                 StrategyType.OPPONENT_2_SHORTCUT, StrategyType.OPPONENT_3_SHORTEST_DIST]
        for laps in (2, 3):
            g = Graph.from_dict(graph.to_dict())
            start = g.get_start_vertex().id
            racers = [Racer(id=i + 1, name=k.value, is_human=(i == 0), strategy_type=k, current_vertex=start)
                      for i, k in enumerate(kinds)]
            eng = RaceEngine(g, racers, RaceConfig(total_laps=laps))
            eng.run_race_to_completion()
            for r in racers[1:]:
                if r.is_dnf or r.laps_completed < laps:
                    why = r.dnf_reason or "did not finish inside the time limit (refuelling rules cannot cover this layout)"
                    return f"{r.strategy_type.value}, {laps} laps: {why}"
        return ""

    # ------------------------------------------------------------------
    def _backtrack(self, ring, infield, pos, degree, skipped, k):
        """Assigns CP1..CPk on ring positions, then 2 fuel stations, then 2 nitro pickups."""
        n_ring = len(ring)
        stats = {"explored": 0, "pruned": 0}
        cps: List[int] = []
        fuel: List[int] = []
        nitro: List[int] = []
        ideal = [1 + (i + 1) * (n_ring - 1) / (k + 1) for i in range(k)]
        service_pool = infield + [r for r in ring[1:]]

        def cp_ok(idx: int) -> bool:
            if idx in skipped:                                    # R1 shortcut legality
                stats["pruned"] += 1
                return False
            return True

        def place_cp(j: int, lo: int) -> bool:
            if j == k:
                return place_fuel(0)
            if n_ring - lo < k - j:                               # R2 capacity bound
                stats["pruned"] += 1
                return False
            domain = sorted(range(lo, n_ring + 1), key=lambda i: abs(i - ideal[j]))[:8]
            for idx in domain:
                stats["explored"] += 1
                if stats["explored"] > MAX_BACKTRACK_STATES:
                    return False
                if not cp_ok(idx):
                    continue
                cps.append(idx)
                if place_cp(j + 1, idx + 1):
                    return True
                cps.pop()                                         # undo (backtrack)
            return False

        def place_fuel(j: int) -> bool:
            if j == 2:
                return place_nitro(0)
            for v in service_pool:
                stats["explored"] += 1
                if v in cps or v in fuel or v == 1:
                    continue
                if degree[v] > 4:                                 # R4 degree cap
                    stats["pruned"] += 1
                    continue
                if any(math.dist(pos[v], pos[f]) < FUEL_SPACING for f in fuel) or math.dist(pos[v], pos[1]) < 150:  # R3
                    stats["pruned"] += 1
                    continue
                fuel.append(v)
                if place_fuel(j + 1):
                    return True
                fuel.pop()
            return False

        def place_nitro(j: int) -> bool:
            if j == 2:
                return True
            for v in service_pool:
                stats["explored"] += 1
                if v in cps or v in fuel or v in nitro or v == 1:
                    continue
                if degree[v] > 4:                                 # R4
                    stats["pruned"] += 1
                    continue
                if any(math.dist(pos[v], pos[f]) < PICKUP_GAP_FUEL for f in fuel) or \
                        any(math.dist(pos[v], pos[q]) < PICKUP_GAP for q in nitro):   # R5
                    stats["pruned"] += 1
                    continue
                nitro.append(v)
                if place_nitro(j + 1):
                    return True
                nitro.pop()
            return False

        ok = place_cp(0, 2)
        if not ok:
            return None, stats
        return {"cps": list(cps), "fuel": list(fuel), "nitro": list(nitro)}, stats

    # ------------------------------------------------------------------
    @staticmethod
    def _build_graph(pos, ring, infield, pairs, chords, placement) -> Graph:
        from src.tracks.track_builder import TrackBuilder
        g = Graph()
        n_ring = len(ring)
        cps = {v: i + 1 for i, v in enumerate(placement["cps"])}
        for v, (x, y) in pos.items():
            if v == 1:
                t = VertexType.START
            elif v in cps:
                t = VertexType.CHECKPOINT
            elif v in placement["fuel"]:
                t = VertexType.FUEL_STATION
            elif v in placement["nitro"]:
                t = VertexType.NITRO_PICKUP
            else:
                t = VertexType.INTERSECTION
            g.add_vertex(Vertex(id=v, x=x, y=y, type=t, checkpoint_order=cps.get(v)))
        # finish line just before the start on the last ring road; one-way lap edge finish -> start
        last = ring[-1]
        fx = pos[last][0] + (pos[1][0] - pos[last][0]) * 0.7
        fy = pos[last][1] + (pos[1][1] - pos[last][1]) * 0.7
        fid = max(pos) + 1
        g.add_vertex(Vertex(id=fid, x=round(fx, 1), y=round(fy, 1), type=VertexType.FINISH))
        services = set(placement["fuel"]) | set(placement["nitro"])
        ring_pairs = {(min(ring[i], ring[(i + 1) % n_ring]), max(ring[i], ring[(i + 1) % n_ring])) for i in range(n_ring)}

        def bow(a, b, amount):
            (x1, y1), (x2, y2) = pos[a], pos[b]
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            dx, dy = mx - 600.0, my - 360.0
            L = math.hypot(dx, dy) or 1
            return [(round(mx + dx / L * amount, 1), round(my + dy / L * amount, 1))]

        for a, b in sorted(pairs):
            if (a, b) == (min(last, 1), max(last, 1)):
                continue                                   # replaced by last -> finish -> start
            if (a, b) in ring_pairs:
                road, shape = "sweeper", bow(a, b, 14)
            elif a in services or b in services:
                road, shape = ("pitlane" if (a in placement["fuel"] or b in placement["fuel"]) else "pickup"), []
            else:
                road, shape = "outer", []
            g.add_edge(TrackBuilder._shaped_edge(g, f"g{a}_{b}", a, b, shape, road))
        g.add_edge(TrackBuilder._shaped_edge(g, f"g{last}_{fid}", last, fid, [], "straight"))
        g.add_edge(TrackBuilder._shaped_edge(g, f"g{fid}_1_lap", fid, 1, [], "straight", directed=True))
        for c0, c1 in chords:
            g.add_edge(TrackBuilder._shaped_edge(g, f"g{c0}_{c1}_sc", c0, c1, [], "gravel", shortcut=True))
        # dead end: a spur off the infield vertex nearest the centre, pointing inward
        hub = min(infield, key=lambda v: math.dist(pos[v], (600.0, 360.0)))
        did = fid + 1
        hx, hy = pos[hub]
        g.add_vertex(Vertex(id=did, x=round(hx + 70, 1), y=round(hy + 55, 1), type=VertexType.DEAD_END))
        g.add_edge(TrackBuilder._shaped_edge(g, f"g{hub}_{did}_dead", hub, did, [], "banking"))
        return g
