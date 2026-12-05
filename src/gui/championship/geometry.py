"""
Shared road geometry for the championship renderer and the race animation.
Edge shapes are smoothed (Chaikin corner cutting) once and reused, so the cars drive exactly
along the roads that are painted on the track plate.
"""

from __future__ import annotations
import bisect
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
from src.models.graph import Graph, Edge

Point = Tuple[float, float]


def chaikin(points: Sequence[Point], iterations: int = 3) -> List[Point]:
    """Corner-cutting smoothing that keeps both endpoints fixed."""
    pts = [tuple(p) for p in points]
    if len(pts) < 3:
        return list(pts)
    for _ in range(iterations):
        out = [pts[0]]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            out.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            out.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        out.append(pts[-1])
        # keep exact endpoints, drop the cut points next to them
        pts = [out[0]] + out[2:-2] + [out[-1]]
    return pts


def densify(points: Sequence[Point], step: float) -> List[Point]:
    """Inserts points so no segment is longer than `step` (straight edges animate smoothly)."""
    out: List[Point] = [points[0]]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        d = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(d // step))
        for i in range(1, n + 1):
            t = i / n
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return out


class PolylinePath:
    """Arc-length parameterised polyline: position + heading at any fraction 0..1."""

    def __init__(self, points: Sequence[Point]):
        self.points: List[Point] = list(points)
        self.cum: List[float] = [0.0]
        for (x0, y0), (x1, y1) in zip(self.points, self.points[1:]):
            self.cum.append(self.cum[-1] + math.hypot(x1 - x0, y1 - y0))
        self.length = self.cum[-1]

    def at(self, frac: float) -> Tuple[float, float, float]:
        """Returns (x, y, heading_degrees)."""
        if len(self.points) == 1 or self.length <= 1e-9:
            x, y = self.points[0]
            return x, y, 0.0
        s = min(max(frac, 0.0), 1.0) * self.length
        i = max(1, min(len(self.cum) - 1, bisect.bisect_left(self.cum, s)))
        s0, s1 = self.cum[i - 1], self.cum[i]
        (x0, y0), (x1, y1) = self.points[i - 1], self.points[i]
        t = 0.0 if s1 - s0 <= 1e-9 else (s - s0) / (s1 - s0)
        heading = math.degrees(math.atan2(y1 - y0, x1 - x0))
        return x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, heading

    def reversed(self) -> "PolylinePath":
        return PolylinePath(list(reversed(self.points)))


class RoadGeometry:
    """Smoothed world-space polylines for every edge of a graph (from_node -> to_node)."""

    def __init__(self, graph: Graph):
        self.graph = graph
        self._paths: Dict[str, PolylinePath] = {}
        self._rev: Dict[str, PolylinePath] = {}
        for e in graph.edges.values():
            pts = self.world_points(e)
            self._paths[e.id] = PolylinePath(pts)
            self._rev[e.id] = self._paths[e.id].reversed()

    def world_points(self, e: Edge) -> List[Point]:
        a = self.graph.get_vertex(e.from_node)
        b = self.graph.get_vertex(e.to_node)
        raw = [(a.x, a.y)] + [tuple(p) for p in e.shape] + [(b.x, b.y)]
        smooth = chaikin(raw, 3) if len(raw) > 2 else raw
        return densify(smooth, 6.0)

    def path(self, edge_id: str, from_vertex: int) -> PolylinePath:
        e = self.graph.get_edge(edge_id)
        if e is not None and e.from_node != from_vertex and not e.directed and e.to_node == from_vertex:
            return self._rev[edge_id]
        return self._paths[edge_id]

    def points(self, edge_id: str) -> List[Point]:
        return self._paths[edge_id].points

    def bounds(self) -> Tuple[float, float, float, float]:
        xs, ys = [], []
        for p in self._paths.values():
            for x, y in p.points:
                xs.append(x)
                ys.append(y)
        for v in self.graph.vertices.values():
            xs.append(v.x)
            ys.append(v.y)
        return min(xs), min(ys), max(xs), max(ys)


@dataclass
class WorldTransform:
    scale: float
    ox: float
    oy: float

    def pt(self, x: float, y: float) -> Point:
        return x * self.scale + self.ox, y * self.scale + self.oy

    def pts(self, points: Sequence[Point]) -> List[Point]:
        return [(x * self.scale + self.ox, y * self.scale + self.oy) for x, y in points]

    @staticmethod
    def fit(bounds: Tuple[float, float, float, float], rect: Tuple[float, float, float, float],
            pad: float = 30.0) -> "WorldTransform":
        """Fits world bounds into a screen rect (x0, y0, x1, y1), centred, with padding."""
        bx0, by0, bx1, by1 = bounds
        rx0, ry0, rx1, ry1 = rect
        bw = max(1.0, bx1 - bx0 + 2 * pad)
        bh = max(1.0, by1 - by0 + 2 * pad)
        scale = min((rx1 - rx0) / bw, (ry1 - ry0) / bh)
        ox = rx0 + ((rx1 - rx0) - (bx1 - bx0) * scale) / 2.0 - bx0 * scale
        oy = ry0 + ((ry1 - ry0) - (by1 - by0) * scale) / 2.0 - by0 * scale
        return WorldTransform(scale, ox, oy)
