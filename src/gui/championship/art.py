"""
Track plate compositor.
The road layout comes from the circuit graph (it must match the race simulation exactly);
everything you see on it is AI-generated art from assets/championship/sprites:
grass / asphalt / gravel textures, trees, grandstands, tyre walls, cones, barriers, garages,
fuel stations. Pillow only tiles, masks, scales, rotates and places those images.
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

from src.models.graph import Graph, Edge, VertexType
from src.gui.championship.geometry import RoadGeometry, WorldTransform
from src.gui.championship.sprites import sprite, scaled, rotated_car, icon, has_sprite, first_sprite, sprite_family  # noqa: F401

Point = Tuple[float, float]

# Road widths in world units (doubled for readability: cars are clearly visible on them)
ROAD_WIDTH = {"main": 34.0, "service": 22.0, "dirt": 22.0, "closed": 20.0}


@dataclass
class Theme:
    name: str
    ground_tint: Tuple[float, float, float]      # brightness, colour saturation, unused
    asphalt_brightness: float
    trees: bool
    tree_tint: float                              # colour saturation for trees (pines look darker)
    city: bool = False
    stands: int = 4
    extra: Dict = field(default_factory=dict)


THEMES: Dict[int, Theme] = {
    1: Theme("monza", (0.92, 0.85, 0), 1.0, True, 1.0, stands=7, extra={"fans": 3}),
    2: Theme("alpine", (0.78, 0.5, 0), 0.9, True, 0.55, stands=5, extra={"fans": 2}),
    3: Theme("city", (0.42, 0.25, 0), 0.75, False, 1.0, city=True, stands=3, extra={"fans": 0}),
}


def t_name_is_pine(names) -> bool:
    return bool(names) and names[0].startswith("pine")


def _comp(base: Image.Image, im: Image.Image, x: int, y: int) -> None:
    """alpha_composite that tolerates sprites hanging over the image edge."""
    sx, sy = max(0, -x), max(0, -y)
    if sx >= im.width or sy >= im.height or x >= base.width or y >= base.height:
        return
    piece = im.crop((sx, sy, min(im.width, base.width - x), min(im.height, base.height - y)))
    if piece.width > 0 and piece.height > 0:
        base.alpha_composite(piece, (max(0, x), max(0, y)))


def _edge_kind(graph: Graph, e: Edge) -> str:
    if e.is_shortcut:
        return "dirt"
    types = {graph.get_vertex(e.from_node).type, graph.get_vertex(e.to_node).type}
    if VertexType.DEAD_END in types:
        return "closed"
    if VertexType.FUEL_STATION in types or VertexType.NITRO_PICKUP in types:
        return "service"
    return "main"


def _offset(points: Sequence[Point], d: float) -> List[Point]:
    out = []
    n = len(points)
    for i in range(n):
        x0, y0 = points[max(0, i - 1)]
        x1, y1 = points[min(n - 1, i + 1)]
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy) or 1.0
        out.append((points[i][0] - dy / L * d, points[i][1] + dx / L * d))
    return out


def _turn_profile(points: Sequence[Point], window: int = 3) -> List[float]:
    n = len(points)
    out = [0.0] * n
    for i in range(n):
        a, b = max(0, i - window), min(n - 1, i + window)
        if b - a < 2:
            continue
        (x0, y0), (x1, y1), (x2, y2) = points[a], points[i], points[b]
        dh = math.atan2(y2 - y1, x2 - x1) - math.atan2(y1 - y0, x1 - x0)
        out[i] = (dh + math.pi) % (2 * math.pi) - math.pi
    return out


def _tile(tex: Image.Image, w: int, h: int, tile_px: int) -> Image.Image:
    t = tex.convert("RGB").resize((tile_px, tile_px), Image.LANCZOS)
    out = Image.new("RGB", (w, h))
    for y in range(0, h, tile_px):
        for x in range(0, w, tile_px):
            out.paste(t, (x, y))
    return out


def _adjust(img: Image.Image, bright: float, sat: float) -> Image.Image:
    return ImageEnhance.Brightness(ImageEnhance.Color(img).enhance(sat)).enhance(bright)


class TrackArtist:
    """Composites the static track plate for one circuit."""

    def __init__(self, graph: Graph, circuit_index: int):
        self.graph = graph
        self.idx = circuit_index
        self.theme = THEMES.get(circuit_index, THEMES[1])
        self.geo = RoadGeometry(graph)
        self.rnd = random.Random(100 + circuit_index)

    # ------------------------------------------------------------------
    def plate(self, w: int, h: int, tf: WorldTransform) -> Image.Image:
        th = self.theme
        S = tf.scale
        ss = 2

        def T(x, y):
            return x * tf.scale + tf.ox, y * tf.scale + tf.oy

        roads = []
        for e in self.graph.edges.values():
            kind = _edge_kind(self.graph, e)
            roads.append((e, kind, [T(x, y) for x, y in self.geo.points(e.id)]))
        order = {"closed": 0, "dirt": 1, "service": 2, "main": 3}
        roads.sort(key=lambda r: order[r[1]])

        def mask(width_of, extra: float = 0.0, kinds=None, caps=True) -> Image.Image:
            m = Image.new("L", (w * ss, h * ss), 0)
            d = ImageDraw.Draw(m)
            for e, kind, pts in roads:
                if kinds and kind not in kinds:
                    continue
                wpx = (width_of(kind) + extra) * S * ss
                p2 = [(x * ss, y * ss) for x, y in pts]
                d.line(p2, fill=255, width=int(wpx), joint="curve")
                if caps:
                    for (x, y) in (p2[0], p2[-1]):
                        r = wpx / 2
                        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
            return m.resize((w, h), Image.LANCZOS)

        # ---------------- ground
        grass = sprite("tex_alpine_ground") if (th.name == "alpine" and has_sprite("tex_alpine_ground")) else sprite("tex_grass")
        if th.city and has_sprite("tex_city_ground"):
            ground = _adjust(_tile(sprite("tex_city_ground"), w, h, int(190 * S)), 0.92, 1.0)
        elif th.city:
            ground = _adjust(_tile(sprite("tex_asphalt"), w, h, int(170 * S)), 0.42, 0.4)
        else:
            g0 = grass.convert("RGB")
            g0 = Image.blend(g0, g0.filter(ImageFilter.GaussianBlur(40)), 0.62)
            ground = _adjust(_tile(g0, w, h, int(150 * S)), th.ground_tint[0], th.ground_tint[1])
        img = ground.convert("RGBA")

        # ---------------- gravel traps (outside of main-road corners) + run-off for every junction
        gravel_mask = Image.new("L", (w, h), 0)
        gd = ImageDraw.Draw(gravel_mask)
        trap_spots: List[Tuple[float, float, float]] = []
        skid_spots: List[Tuple[float, float, float]] = []
        for e, kind, pts in roads:
            if kind != "main" or len(pts) < 6:
                continue
            prof = _turn_profile(pts, 3)
            for i in range(0, len(pts), 2):
                dh = prof[i]
                if abs(dh) < 0.22:
                    continue
                side = -1 if dh > 0 else 1
                q = _offset(pts[max(0, i - 1):i + 2], side * (ROAD_WIDTH[kind] * 0.5 + 12) * S)
                ox, oy = q[min(1, len(q) - 1)]
                r = (16 + 22 * min(1.0, abs(dh) / 0.6)) * S
                gd.ellipse([ox - r, oy - r * 0.8, ox + r, oy + r * 0.8], fill=255)
                heading = math.atan2(pts[min(len(pts) - 1, i + 1)][1] - pts[i][1],
                                     pts[min(len(pts) - 1, i + 1)][0] - pts[i][0])
                if i % 6 == 0:
                    trap_spots.append((ox, oy, heading))
                if abs(dh) >= 0.3 and i % 4 == 2:
                    skid_spots.append((pts[i][0], pts[i][1], heading))
        gravel_mask = gravel_mask.filter(ImageFilter.GaussianBlur(1.2))
        if not th.city:
            gravel = _adjust(_tile(sprite("tex_gravel"), w, h, int(150 * S)), 0.95, 0.85)
            img.paste(gravel.convert("RGBA"), (0, 0), gravel_mask)

        # ---------------- roads: dark border, textured surfaces
        border = mask(lambda k: ROAD_WIDTH[k], extra=5.0)
        img.paste(Image.new("RGBA", (w, h), (18, 19, 22, 255)), (0, 0), border)
        asphalt = _tile(sprite("tex_asphalt"), w, h, int(140 * S))
        surf = {
            "main": _adjust(asphalt, th.asphalt_brightness, 1.0),
            "service": _adjust(asphalt, th.asphalt_brightness * 1.18, 0.9),
            "closed": _adjust(asphalt, 1.55, 0.2),
            "dirt": _adjust(_tile(sprite("tex_gravel"), w, h, int(110 * S)), 0.78, 0.9),
        }
        for kind in ("closed", "dirt", "service", "main"):
            m = mask(lambda k: ROAD_WIDTH[k], kinds={kind})
            img.paste(surf[kind].convert("RGBA"), (0, 0), m)
        # junction caps so main roads meet cleanly
        caps = Image.new("L", (w * ss, h * ss), 0)
        cd = ImageDraw.Draw(caps)
        for v in self.graph.vertices.values():
            kinds = [k for e, k, _ in roads if v.id in (e.from_node, e.to_node)]
            if "main" in kinds:
                x, y = T(v.x, v.y)
                r = ROAD_WIDTH["main"] * 0.5 * S * ss
                cd.ellipse([x * ss - r, y * ss - r, x * ss + r, y * ss + r], fill=255)
        img.paste(surf["main"].convert("RGBA"), (0, 0), caps.resize((w, h), Image.LANCZOS))

        # ---------------- markings
        # White edge lines trace only the OUTER boundary of the whole main-road network,
        # so no line ever crosses a junction or another road.
        main_union = mask(lambda k: ROAD_WIDTH[k], kinds={"main"}).point(lambda v: 255 if v > 110 else 0)
        lw = max(3, int(2.2 * S)) | 1
        inner = main_union.filter(ImageFilter.MinFilter(lw))
        inner2 = inner.filter(ImageFilter.MinFilter(max(3, int(1.6 * S)) | 1))
        edge_line = ImageChops.subtract(inner, inner2)
        img.paste(Image.new("RGBA", (w, h), (238, 238, 232, 255)), (0, 0), edge_line)
        all_roads = mask(lambda k: ROAD_WIDTH[k])
        kerb_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        kd = ImageDraw.Draw(kerb_layer)
        for e, kind, pts in roads:
            half = ROAD_WIDTH[kind] * 0.5 * S
            if kind == "main":
                if not th.city:
                    self._kerbs(kd, pts, half, S)
                else:
                    self._dashes(kd, pts, (235, 180, 40, 220), 14 * S, 12 * S, max(1, int(1.8 * S)))
            elif kind == "service":
                self._dashes(kd, pts, (235, 235, 230, 170), 9 * S, 9 * S, max(1, int(1.4 * S)))
        # kerbs/dashes may not spill onto a DIFFERENT road's surface
        keep = ImageChops.invert(ImageChops.subtract(all_roads, main_union.filter(ImageFilter.MaxFilter(max(3, int(6 * S)) | 1))))
        kerb_layer.putalpha(ImageChops.multiply(kerb_layer.getchannel("A"), keep))
        img.alpha_composite(kerb_layer)
        self._skids(img, skid_spots, main_union, S)
        d = ImageDraw.Draw(img)

        self._finish_line(d, T, S)
        self._checkpoint_lines(d, T, S)

        # ---------------- props (AI sprites)
        occupied = mask(lambda k: ROAD_WIDTH[k], extra=10.0)
        occ = np.asarray(occupied).copy()

        def free(cx, cy, rw, rh) -> bool:
            for fx in (-0.5, 0, 0.5):
                for fy in (-0.5, 0, 0.5):
                    x, y = int(cx + fx * rw), int(cy + fy * rh)
                    if x < 0 or y < 0 or x >= w or y >= h or occ[y, x] > 0:
                        return False
            return True

        def stamp(im: Image.Image, cx: float, cy: float, shadow: bool = True):
            x, y = int(cx - im.width / 2), int(cy - im.height / 2)
            if shadow:
                sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
                sh.putalpha(im.getchannel("A").point(lambda v: int(v * 0.35)).filter(ImageFilter.GaussianBlur(3)))
                img.alpha_composite(sh, (max(0, x + int(4 * S)), max(0, y + int(5 * S))))
            img.alpha_composite(im, (max(0, x), max(0, y)))
            r = max(im.width, im.height) // 2
            occ[max(0, int(cy) - r):int(cy) + r, max(0, int(cx) - r):int(cx) + r] = 255

        if th.city and has_sprite("tex_water"):
            self._water(img, w, h, S, occ)
        pit_done = self.graph.get_start_vertex() is not None and has_sprite("pit_building") and self._pit_lane(T, S, free, stamp)
        self._place_grandstands(roads, S, free, stamp)
        fans = th.extra.get("fans", 0)
        if fans and has_sprite("fan_zone"):
            self._place_along(roads, S, free, stamp, "fan_zone", fans, 130, run_need=9, gap=26)
        if th.city:
            if has_sprite("city_prop_12"):
                self._place_along(roads, S, free, stamp, "city_prop_12", 3, 95, run_need=6, gap=8)
            if has_sprite("city_prop_0"):
                self._place_along(roads, S, free, stamp, "city_prop_0", 3, 58, run_need=6, gap=12)
        # tyre walls on the gravel traps
        tyres = sprite("prop_tyres")
        for (x, y, a) in trap_spots:
            t = tyres.resize((int(40 * S), int(40 * S * tyres.height / tyres.width)), Image.LANCZOS)
            t = t.rotate(-math.degrees(a), expand=True, resample=Image.BICUBIC)
            if free(x, y, t.width * 0.6, t.height * 0.6):
                stamp(t, x, y)
        # cones at both ends of every shortcut, barrier at dead ends
        for e, kind, pts in roads:
            if kind == "dirt":
                for (px, py), (qx, qy) in ((pts[0], pts[min(4, len(pts) - 1)]), (pts[-1], pts[max(0, len(pts) - 5)])):
                    a = math.atan2(qy - py, qx - px)
                    for k in (-1, 1):
                        cx = px + math.cos(a) * 18 * S - math.sin(a) * k * 18 * S
                        cy = py + math.sin(a) * 18 * S + math.cos(a) * k * 18 * S
                        cone = scaled(f"cone_{self.rnd.randint(0, 4)}", width=max(6, int(11 * S)))
                        img.alpha_composite(cone, (int(cx - cone.width / 2), int(cy - cone.height / 2)))
        for v in self.graph.vertices.values():
            x, y = T(v.x, v.y)
            if v.type == VertexType.DEAD_END:
                b = scaled("prop_barrier", width=int(40 * S))
                stamp(b, x, y)
            elif v.type == VertexType.FUEL_STATION:
                fs = scaled("old_fuel_station", width=int(58 * S))
                ang = self._outward(v, T)
                stamp(fs, x + math.cos(ang) * 34 * S, y + math.sin(ang) * 34 * S)
        # pit garages beside the start/finish straight
        st = self.graph.get_start_vertex()
        if st is not None and not pit_done and not th.city:
            sx, sy = T(st.x, st.y)
            g = scaled("prop_garage", width=int(80 * S))
            for k in (-1, 1):
                cx, cy = sx - 70 * S + k * 0, sy - (ROAD_WIDTH["main"] * 0.5 + 40) * S
                if free(cx, cy, g.width, g.height):
                    stamp(g, cx, cy)
                    break
        # marshal posts on a few corners, TV camera towers on others
        booth = scaled("prop_booth", width=int(20 * S))
        for (x, y, a) in trap_spots[1::5]:
            bx, by = x + 22 * S, y - 18 * S
            if free(bx, by, booth.width, booth.height):
                stamp(booth, bx, by)
        if has_sprite("paddock_3"):
            cam = scaled("paddock_3", width=int(22 * S))
            for (x, y, a) in trap_spots[3::6]:
                bx, by = x - 20 * S, y + 20 * S
                if free(bx, by, cam.width, cam.height):
                    stamp(cam, bx, by)
        if th.city:
            self._street_lamps(roads, S, free, stamp)
        # city blocks or trees fill the rest
        if th.city:
            self._city_blocks(img, w, h, S, free, stamp)
        elif th.trees:
            self._trees(w, h, S, free, stamp)

        # ---------------- light & vignette
        out = img.convert("RGB")
        lw, lh = max(8, w // 8), max(8, h // 8)
        vig = Image.new("L", (lw, lh), 140)
        ImageDraw.Draw(vig).ellipse([-lw * 0.12, -lh * 0.15, lw * 1.12, lh * 1.15], fill=0)
        vig = vig.filter(ImageFilter.GaussianBlur(lw * 0.06)).resize((w, h), Image.BICUBIC)
        return Image.composite(Image.new("RGB", (w, h), (4, 6, 10)), out, vig)

    # ------------------------------------------------------------------
    def _outward(self, v, T) -> float:
        """Direction pointing away from the vertex's roads (for placing buildings beside it)."""
        x, y = v.x, v.y
        vx = vy = 0.0
        for e in self.graph.edges.values():
            if v.id in (e.from_node, e.to_node):
                o = self.graph.get_vertex(e.to_node if e.from_node == v.id else e.from_node)
                L = math.hypot(o.x - x, o.y - y) or 1
                vx += (o.x - x) / L
                vy += (o.y - y) / L
        return math.atan2(-vy, -vx) if (vx or vy) else -math.pi / 2

    def _place_grandstands(self, roads, S, free, stamp):
        self._place_along(roads, S, free, stamp, first_sprite("stand_top", "grandstand"),
                          self.theme.stands, 120, run_need=7, gap=10)

    def _place_along(self, roads, S, free, stamp, name, count, length_units, run_need=7, gap=10):
        """Places `count` copies of a sprite beside straight main-road runs, bottom edge facing the track."""
        stand = sprite(name)
        placed = 0
        cands = []
        for e, kind, pts in roads:
            if kind != "main" or len(pts) < 8:
                continue
            prof = _turn_profile(pts, 3)
            run = 0
            for i in range(len(pts)):
                run = run + 1 if abs(prof[i]) < 0.09 else 0
                if run == run_need:
                    j = i - 3
                    cands.append((pts, j))
                    run = 0
        self.rnd.shuffle(cands)
        cands.sort(key=lambda c: -len(c[0]))
        for pts, j in cands:
            if placed >= count:
                break
            (x0, y0), (x1, y1) = pts[max(0, j - 2)], pts[min(len(pts) - 1, j + 2)]
            a = math.atan2(y1 - y0, x1 - x0)
            length = length_units * S
            im = stand.resize((int(length), int(length * stand.height / stand.width)), Image.LANCZOS)
            for side in (-1, 1):
                off = (ROAD_WIDTH["main"] * 0.5 + gap) * S + im.height / 2
                cx = pts[j][0] - math.sin(a) * side * off
                cy = pts[j][1] + math.cos(a) * side * off
                # seats (bottom edge of the sprite) face the track, roof away from it
                nx, ny = -side * math.sin(a), side * math.cos(a)
                phi = math.degrees(math.atan2(nx, -ny))
                rot = im.rotate(-phi, expand=True, resample=Image.BICUBIC)
                if free(cx, cy, rot.width * 0.8, rot.height * 0.8):
                    stamp(rot, cx, cy)
                    placed += 1
                    break

    def _trees(self, w, h, S, free, stamp):
        names = [f"tree_{i}" for i in range(9)]
        if self.theme.name == "alpine" and sprite_family("pine"):
            names = sprite_family("pine") * 3 + sprite_family("rock")
        step = max(10, int(34 * S))
        noise = np.asarray(Image.fromarray((np.random.default_rng(31 + self.idx).random((h // 140 + 2, w // 140 + 2)) * 255)
                                           .astype(np.uint8)).resize((w, h), Image.BICUBIC)) / 255.0
        spots = []
        for gy in range(0, h, step):
            for gx in range(0, w, step):
                x = gx + self.rnd.uniform(-0.45, 0.45) * step
                y = gy + self.rnd.uniform(-0.45, 0.45) * step
                xi, yi = int(min(w - 1, max(0, x))), int(min(h - 1, max(0, y)))
                if noise[yi, xi] < 0.5:
                    continue
                spots.append((y, x))
        spots.sort()
        for y, x in spots:
            size = int(self.rnd.uniform(30, 48) * S)
            if not free(x, y, size * 0.7, size * 0.7):
                continue
            t = scaled(self.rnd.choice(names), width=size)
            if self.theme.tree_tint < 1.0 and not t_name_is_pine(names):
                t2 = ImageEnhance.Brightness(ImageEnhance.Color(t).enhance(self.theme.tree_tint)).enhance(0.8)
                t2.putalpha(t.getchannel("A"))
                t = t2
            x0, y0 = int(x - t.width / 2), int(y - t.height / 2)
            stamp(t, x, y, shadow=True)

    def _city_blocks(self, img, w, h, S, free, stamp):
        roofs = sprite_family("roof")
        if roofs:
            cars = [n for n in ("city_prop_2", "city_prop_3", "city_prop_4") if has_sprite(n)]
            step = int(74 * S)
            for gy in range(step // 2, h, step):
                for gx in range(step // 2, w, step):
                    if cars and self.rnd.random() < 0.12 and free(gx, gy, 54 * S, 40 * S):
                        # a small car park: three cars side by side
                        for k in (-1, 0, 1):
                            c = scaled(self.rnd.choice(cars), height=int(26 * S))
                            stamp(c, gx + k * 16 * S, gy, shadow=True)
                        continue
                    bw = int(self.rnd.uniform(54, 66) * S)
                    r = scaled(self.rnd.choice(roofs), width=bw).rotate(90 * self.rnd.randint(0, 3), expand=True)
                    if free(gx, gy, r.width, r.height):
                        stamp(r, gx, gy)
            return
        garage = sprite("prop_garage")
        step = int(70 * S)
        for gy in range(step // 2, h, step):
            for gx in range(step // 2, w, step):
                bw = int(self.rnd.uniform(44, 62) * S)
                g = garage.resize((bw, int(bw * garage.height / garage.width)), Image.LANCZOS)
                g = ImageEnhance.Brightness(g).enhance(self.rnd.uniform(0.35, 0.6))
                if free(gx, gy, g.width, g.height):
                    stamp(g, gx, gy)

    # ------------------------------------------------------------------ round-2 art
    def _skids(self, img, spots, road_mask, S):
        """Rubber on the racing line at the sharpest corners (clipped to the asphalt)."""
        if not has_sprite("fx_skid") or not spots:
            return
        base = sprite("fx_skid")
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        for (x, y, a) in spots[:22]:
            L = int(self.rnd.uniform(55, 85) * S)
            sk = base.resize((max(4, L), max(2, int(L * base.height / base.width))), Image.LANCZOS)
            sk.putalpha(sk.getchannel("A").point(lambda v: int(v * 0.72)))
            sk = sk.rotate(-math.degrees(a), expand=True, resample=Image.BICUBIC)
            _comp(layer, sk, int(x - sk.width / 2), int(y - sk.height / 2))
        layer.putalpha(ImageChops.multiply(layer.getchannel("A"), road_mask))
        img.alpha_composite(layer)

    def _start_direction(self, T):
        st = self.graph.get_start_vertex()
        best, best_len = None, -1.0
        for e in self.graph.edges.values():
            if st.id in (e.from_node, e.to_node) and _edge_kind(self.graph, e) == "main":
                pts = [T(x, y) for x, y in self.geo.points(e.id)]
                if e.to_node == st.id:
                    pts = pts[::-1]
                j = min(len(pts) - 1, 4)
                straight = math.dist(pts[0], pts[-1])          # longest, straightest road off the grid
                if straight > best_len:
                    best_len = straight
                    best = (pts[0], math.atan2(pts[j][1] - pts[0][1], pts[j][0] - pts[0][0]))
        return best if best else (T(st.x, st.y), 0.0)

    def _pit_lane(self, T, S, free, stamp):
        """Pit building along the start straight, team trucks / tents / helipad in the paddock behind it."""
        (sx, sy), a = self._start_direction(T)
        pb = sprite("pit_building")
        L = 150 * S
        im = pb.resize((int(L), int(L * pb.height / pb.width)), Image.LANCZOS)
        for along in (0.55, -0.55, 1.1, -1.1):
            for side in (-1, 1):
                off = (ROAD_WIDTH["main"] * 0.5 + 16) * S + im.height / 2
                mx, my = sx + math.cos(a) * L * along, sy + math.sin(a) * L * along
                nx, ny = -math.sin(a) * side, math.cos(a) * side           # away from the track
                cx, cy = mx + nx * off, my + ny * off
                phi = math.degrees(math.atan2(nx, -ny))
                rot = im.rotate(-phi, expand=True, resample=Image.BICUBIC)
                if not free(cx, cy, rot.width * 0.85, rot.height * 0.85):
                    continue
                stamp(rot, cx, cy)
                # paddock row behind the building
                row = [n for n in ("paddock_0", "paddock_2", "paddock_1", "paddock_6", "paddock_9", "paddock_5") if has_sprite(n)]
                depth = off + im.height / 2 + 34 * S
                for k, n in enumerate(row):
                    t = (k - (len(row) - 1) / 2) * 30 * S
                    px = mx + math.cos(a) * t + nx * depth
                    py = my + math.sin(a) * t + ny * depth
                    size = {"paddock_0": 64, "paddock_1": 64, "paddock_5": 40}.get(n, 34) * S
                    spr = scaled(n, height=int(size)) if n in ("paddock_0", "paddock_1") else scaled(n, width=int(size))
                    spr = spr.rotate(-phi, expand=True, resample=Image.BICUBIC)
                    if free(px, py, spr.width * 0.8, spr.height * 0.8):
                        stamp(spr, px, py)
                return True
        return False

    def _water(self, img, w, h, S, occ):
        """A canal / bay in open ground away from the roads, with a quay edge and a few boats."""
        rng = np.random.default_rng(71 + self.idx)
        cells = rng.random((h // 260 + 3, w // 260 + 3))
        noise = np.asarray(Image.fromarray((cells * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)) / 255.0
        small = Image.fromarray(occ).resize((max(1, w // 4), max(1, h // 4)))
        k = max(3, int(16 * S / 4) | 1)
        near = np.asarray(small.filter(ImageFilter.MaxFilter(k)).resize((w, h))) > 0
        for thr in (0.74, 0.69, 0.63):
            wm = (noise > thr) & ~near
            if wm.mean() > 0.035:
                break
        mask = Image.fromarray((wm * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.5 * S))
        if np.asarray(mask).mean() < 4:
            return
        quay = mask.filter(ImageFilter.MaxFilter(max(3, int(5 * S) | 1)))
        img.paste(Image.new("RGBA", (w, h), (52, 62, 80, 255)), (0, 0), quay)
        water = _adjust(_tile(sprite("tex_water"), w, h, int(170 * S)), 0.85, 1.0)
        img.paste(water.convert("RGBA"), (0, 0), mask)
        occ[np.asarray(quay) > 30] = 255
        if has_sprite("city_prop_13"):
            m = np.asarray(mask.filter(ImageFilter.MinFilter(max(3, int(20 * S) | 1))))
            ys, xs = np.nonzero(m > 200)
            if len(xs):
                boat = scaled("city_prop_13", width=int(46 * S))
                for i in rng.choice(len(xs), size=min(4, len(xs)), replace=False):
                    b = boat.rotate(float(rng.uniform(0, 360)), expand=True, resample=Image.BICUBIC)
                    _comp(img, b, int(xs[i] - b.width / 2), int(ys[i] - b.height / 2))

    def _street_lamps(self, roads, S, free, stamp):
        lamps = [n for n in (f"city_prop_{i}" for i in range(5, 12)) if has_sprite(n)]
        if not lamps:
            return
        step, side = 115 * S, 1
        for e, kind, pts in roads:
            if kind != "main" or len(pts) < 2:
                continue
            acc = step * 0.5
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                seg = math.hypot(x1 - x0, y1 - y0)
                acc += seg
                if acc < step or seg < 1e-6:
                    continue
                acc = 0.0
                side = -side
                off = (ROAD_WIDTH["main"] * 0.5 + 17) * S
                cx = x1 - (y1 - y0) / seg * off * side
                cy = y1 + (x1 - x0) / seg * off * side
                lamp = scaled(self.rnd.choice(lamps), height=int(24 * S))
                if free(cx, cy, lamp.width * 0.4, lamp.height * 0.4):
                    stamp(lamp, cx, cy, shadow=False)

    @staticmethod
    def _dashes(d, pts, fill, dash, gap, width):
        acc, on, seg = 0.0, True, [pts[0]]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            L = math.hypot(x1 - x0, y1 - y0)
            pos = 0.0
            while pos < L:
                lim = (dash if on else gap) - acc
                step = min(lim, L - pos)
                t = (pos + step) / L if L else 1
                p = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
                if on:
                    seg.append(p)
                pos += step
                acc += step
                if acc >= (dash if on else gap) - 1e-6:
                    if on and len(seg) > 1:
                        d.line(seg, fill=fill, width=width)
                    on, acc, seg = not on, 0.0, [p]
        if on and len(seg) > 1:
            d.line(seg, fill=fill, width=width)

    @staticmethod
    def _kerbs(d, pts, half, S):
        prof = _turn_profile(pts, 3)
        kw = 4.5 * S
        for side in (-1, 1):
            off = _offset(pts, side * (half + kw * 0.3))
            stripe = 0
            for i in range(len(pts) - 1):
                if abs(prof[i]) < 0.2:
                    continue
                stripe += 1
                d.line([off[i], off[i + 1]], fill=(214, 32, 42, 255) if stripe % 2 else (246, 246, 246, 255), width=int(kw))

    def _finish_line(self, d, T, S):
        fin, st = self.graph.get_finish_vertex(), self.graph.get_start_vertex()
        if fin is None:
            return
        lap = next((e for e in self.graph.edges.values() if e.directed and e.from_node == fin.id), None)
        nxt = self.graph.get_vertex(lap.to_node) if lap else st
        ang = math.atan2(nxt.y - fin.y, nxt.x - fin.x)
        nx, ny, tx, ty = -math.sin(ang), math.cos(ang), math.cos(ang), math.sin(ang)
        x, y = T(fin.x, fin.y)
        half = ROAD_WIDTH["main"] * 0.5 * S
        sq = half / 4
        for i in range(-4, 4):
            for j in range(3):
                col = (248, 248, 248, 255) if (i + j) % 2 == 0 else (16, 16, 18, 255)
                cx = x + nx * (i + 0.5) * sq + tx * (j - 1) * sq
                cy = y + ny * (i + 0.5) * sq + ty * (j - 1) * sq
                d.polygon([(cx + (nx * a + tx * b) * sq / 2, cy + (ny * a + ty * b) * sq / 2)
                           for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], fill=col)
        if st is not None:
            sx, sy = T(st.x, st.y)
            for k in range(4):
                back = (k * 1.3 + 0.6) * 18 * S
                lat = (-1 if k % 2 == 0 else 1) * half * 0.45
                gx, gy = sx - tx * back + nx * lat, sy - ty * back + ny * lat
                a = (gx + nx * 5 * S, gy + ny * 5 * S)
                b = (gx - nx * 5 * S, gy - ny * 5 * S)
                for p in (a, b):
                    d.line([p, (p[0] - tx * 7 * S, p[1] - ty * 7 * S)], fill=(240, 240, 240, 220), width=max(1, int(1.6 * S)))
                d.line([a, b], fill=(240, 240, 240, 220), width=max(1, int(1.6 * S)))

    def _checkpoint_lines(self, d, T, S):
        for cp in self.graph.get_checkpoints():
            inc = [e for e in self.graph.edges.values() if cp.id in (e.from_node, e.to_node)]
            if not inc:
                continue
            e = inc[0]
            pts = self.geo.points(e.id)
            p0, p1 = (pts[0], pts[1]) if e.from_node == cp.id else (pts[-1], pts[-2])
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            nx, ny = -math.sin(ang), math.cos(ang)
            x, y = T(cp.x, cp.y)
            half = ROAD_WIDTH["main"] * 0.5 * S
            d.line([(x - nx * half, y - ny * half), (x + nx * half, y + ny * half)], fill=(255, 255, 255, 140),
                   width=max(1, int(2 * S)))

