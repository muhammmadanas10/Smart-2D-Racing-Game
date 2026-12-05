"""
Track map widget shared by Track Explorer and Algorithm Lab.
Shows the finished circuit art (same plate as the race) with the graph drawn on top:
nodes, routes along the real road curves, node highlights. Click picks the nearest node.
"""

from __future__ import annotations
import math
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageEnhance, ImageTk

from src.models.graph import Graph, VertexType, Edge
from src.gui.championship import plates
from src.gui.championship.geometry import RoadGeometry, WorldTransform
from src.gui.championship.style import C, COND, SEMI

NODE_COLORS = {
    VertexType.START: "#2fd27a", VertexType.FINISH: "#ffffff", VertexType.CHECKPOINT: "#3d8bff",
    VertexType.FUEL_STATION: "#f5a524", VertexType.NITRO_PICKUP: "#b06cff", VertexType.DEAD_END: "#e0313b",
    VertexType.INTERSECTION: "#8b97ab",
}


def _point_segment_distance(px: float, py: float, x1: float, y1: float,
                            x2: float, y2: float) -> float:
    """Shortest distance from a point to a line segment."""
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _map_image(circuit_index: int, w: int, h: int, dim: float):
    return _map_image_cached(circuit_index, plates.plate_path(circuit_index), w, h, dim)


@lru_cache(maxsize=12)
def _map_image_cached(circuit_index: int, _plate_key: str, w: int, h: int, dim: float) -> Tuple[Image.Image, Tuple[float, float, float]]:
    """Circuit crop of the plate fitted (contain) into w x h; returns image and (scale, ox, oy) design->map."""
    plate, _ = plates.get_plate(circuit_index)
    x0, y0, x1, y1 = (int(v) for v in plates.DESIGN_FIT)
    crop = plate.crop((x0, y0, x1, y1))
    s = min(w / crop.width, h / crop.height)
    img = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))), Image.LANCZOS)
    img = ImageEnhance.Brightness(img).enhance(dim).convert("RGBA")
    m = Image.new("L", img.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, img.width - 1, img.height - 1], radius=14, fill=255)
    img.putalpha(m)
    ox = (w - img.width) / 2
    oy = (h - img.height) / 2
    return img, (s, ox - x0 * s, oy - y0 * s)


class TrackMap:
    def __init__(self, graph: Graph, circuit_index: int, rect: Tuple[float, float, float, float], dim: float = 0.78):
        self.graph = graph
        self.idx = circuit_index
        self.geo = RoadGeometry(graph)
        x0, y0, x1, y1 = rect
        self.rect = rect
        self.img, (s, ox, oy) = _map_image(circuit_index, int(x1 - x0), int(y1 - y0), dim)
        _, dtf = plates.get_plate(circuit_index)
        self.tf = WorldTransform(dtf.scale * s, dtf.ox * s + ox + x0, dtf.oy * s + oy + y0)
        self.photo: Optional[ImageTk.PhotoImage] = None

    # ------------------------------------------------------------------
    def pt(self, x: float, y: float) -> Tuple[float, float]:
        return self.tf.pt(x, y)

    def draw_base(self, cv):
        self.photo = ImageTk.PhotoImage(self.img)
        x0, y0, x1, y1 = self.rect
        cv.create_image(x0 + (x1 - x0 - self.img.width) / 2, y0 + (y1 - y0 - self.img.height) / 2,
                        image=self.photo, anchor="nw")

    def edge_between(self, a: int, b: int):
        best = None
        for nb, e in self.graph.get_neighbors(a, include_blocked=True):
            if nb == b and (best is None or e.distance < best.distance):
                best = e
        return best

    def path_points(self, vertex_path: Sequence[int]) -> List[float]:
        pts: List[float] = []
        for a, b in zip(vertex_path, vertex_path[1:]):
            e = self.edge_between(a, b)
            if e is None:
                for v in (a, b):
                    pts.extend(self.pt(self.graph.get_vertex(v).x, self.graph.get_vertex(v).y))
                continue
            for x, y in self.geo.path(e.id, a).points:
                pts.extend(self.pt(x, y))
        return pts

    def edge_points(self, edge_id: str, from_vertex: Optional[int] = None) -> List[float]:
        e = self.graph.get_edge(edge_id)
        path = self.geo.path(edge_id, from_vertex if from_vertex is not None else e.from_node)
        return [c for p in path.points for c in self.pt(*p)]

    def draw_route(self, cv, vertex_path: Sequence[int], color: str, width: float = 5, dash=None, glow: bool = True):
        pts = self.path_points(vertex_path)
        if len(pts) < 4:
            return
        if glow:
            cv.create_line(*pts, fill="#06101f", width=width + 5, capstyle="round", joinstyle="round")
        cv.create_line(*pts, fill=color, width=width, capstyle="round", joinstyle="round", dash=dash or ())

    def draw_nodes(self, cv, k: float, marks: Optional[Dict[int, str]] = None, start: Optional[int] = None,
                   target: Optional[int] = None, labels: bool = True, small: bool = False):
        marks = marks or {}
        r0 = (6 if small else 8) * k
        for v in self.graph.vertices.values():
            x, y = self.pt(v.x, v.y)
            col = marks.get(v.id, NODE_COLORS.get(v.type, "#8b97ab"))
            r = r0 * (1.35 if v.id in marks else 1.0)
            cv.create_oval(x - r - 2, y - r - 2, x + r + 2, y + r + 2, fill="#05080f", outline="")
            cv.create_oval(x - r, y - r, x + r, y + r, fill=col, outline="#ffffff" if v.id in marks else "")
            if labels:
                txt = f"CP{v.checkpoint_order}" if v.type == VertexType.CHECKPOINT else str(v.id)
                cv.create_text(x, y - r - 8 * k, text=txt, fill=C.WHITE, font=(SEMI, -max(8, int(10 * k))))
        for vid, col, tag in ((start, C.GREEN, "A"), (target, C.RED, "B")):
            if vid is None or vid not in self.graph.vertices:
                continue
            v = self.graph.get_vertex(vid)
            x, y = self.pt(v.x, v.y)
            r = 15 * k
            cv.create_oval(x - r, y - r, x + r, y + r, outline=col, width=max(2, int(3 * k)))
            cv.create_text(x + r + 8 * k, y + r, text=tag, fill=col, font=(COND, -max(10, int(16 * k)), "italic"))

    def nearest_node(self, sx: float, sy: float, max_px: float = 28) -> Optional[int]:
        best, bd = None, max_px
        for v in self.graph.vertices.values():
            x, y = self.pt(v.x, v.y)
            d = math.hypot(x - sx, y - sy)
            if d < bd:
                best, bd = v.id, d
        return best

    def nearest_edge(self, sx: float, sy: float, max_px: float = 14) -> Optional[Edge]:
        """Nearest road to a screen point, within max_px. Includes blocked roads."""
        best, bd = None, max_px
        for e in self.graph.edges.values():
            pts = self.edge_points(e.id)
            for i in range(0, len(pts) - 3, 2):
                d = _point_segment_distance(sx, sy, pts[i], pts[i + 1], pts[i + 2], pts[i + 3])
                if d < bd:
                    best, bd = e, d
        return best
