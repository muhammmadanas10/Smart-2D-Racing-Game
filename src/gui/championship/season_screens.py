"""
Season Intro, Results and Champion screens.
All imagery is AI-generated (backgrounds, cars, button plates) or the finished track plates.
"""

from __future__ import annotations
import math
import random
import time
from typing import Dict, List, Optional

from PIL import Image, ImageDraw, ImageFilter

from src.gui.championship.base import CanvasScreen, glass
from src.gui.championship.sprites import car_side, raw_image
from src.gui.championship.style import C, COND, SEMI, REG
from src.gui.championship import plates
from src.simulation.championship_session import ROUNDS


def _fmt(t: float) -> str:
    m = int(t // 60)
    return f"{m}:{t - m * 60:06.3f}"


def _rounded(img: Image.Image, radius: int) -> Image.Image:
    img = img.convert("RGBA")
    m = Image.new("L", img.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, img.width - 1, img.height - 1], radius=radius, fill=255)
    img.putalpha(m)
    return img


def _card_art(idx: int, w: int, h: int, radius: int) -> Image.Image:
    """Finished circuit plate as card art, darkened toward the bottom for the title."""
    img = plates.thumbnail(idx, w, h).convert("RGBA")
    shade = Image.new("L", (4, 64))
    d = ImageDraw.Draw(shade)
    for y in range(64):
        d.line([(0, y), (4, y)], fill=int(235 * max(0.0, (y - 26) / 38) ** 1.3))
    img = Image.composite(Image.new("RGBA", (w, h), (4, 7, 14, 255)), img, shade.resize((w, h), Image.BICUBIC))
    return _rounded(img, radius)


# =============================================================================
# Season intro
# =============================================================================
class SeasonIntroScreen(CanvasScreen):
    BACKDROP = "bg_paddock"

    def build(self, w: int, h: int):
        s = self.app.session
        if s is None:
            return
        u = self.u
        cv = self.canvas
        from src.gui.championship.style import load_image
        logo = load_image("ui", "apex_rush_logo.png")
        if logo is not None:
            lh = int(120 * u)
            lw = int(logo.width * lh / logo.height)
            cv.create_image(w - 56 * u, 40 * u, image=self.photo("logo", logo.resize((lw, lh), Image.LANCZOS)), anchor="ne")
        self.header(w, "SEASON 2026", "GRAND PRIX CHAMPIONSHIP")

        # ---- circuit cards (the real finished tracks)
        cw, ch = 452 * u, 270 * u
        gap = 26 * u
        x0 = (w - (3 * cw + 2 * gap)) / 2
        y0 = 168 * u
        for i, idx in enumerate(s.round_order):
            info = ROUNDS[idx - 1]
            x = x0 + i * (cw + gap)
            nxt = i == s.current_round_pos
            art = _card_art(idx, int(cw), int(ch), int(14 * u))
            cv.create_image(x, y0, image=self.photo(f"rc{i}", art), anchor="nw")
            if nxt:
                cv.create_rectangle(x - 2, y0 - 2, x + cw + 2, y0 + ch + 2, outline=C.BLUE_HI, width=max(2, int(3 * u)))
            self.text(x + 26 * u, y0 + ch - 66 * u, f"ROUND {i + 1}", 13, C.GOLD, SEMI, anchor="w")
            self.text(x + 24 * u, y0 + ch - 34 * u, info.short_name, 28, C.WHITE, COND, italic=True, anchor="w")
            if nxt:
                self.text(x + cw - 24 * u, y0 + ch - 34 * u, "NEXT", 16, C.CYAN, COND, italic=True, anchor="e")

        # ---- the grid: side-view cars
        y1 = y0 + ch + 34 * u
        dw = (3 * cw + 2 * gap - 3 * 18 * u) / 4
        dh = 236 * u
        for i, d in enumerate(s.drivers.values()):
            x = x0 + i * (dw + 18 * u)
            self.card(f"dc{i}", x, y1, dw, dh, alpha=135)
            car = car_side(d.livery, int(dw - 34 * u))
            cv.create_image(x + dw / 2, y1 + 18 * u + car.height / 2, image=self.photo(f"car{i}", car))
            ny = y1 + dh - 64 * u
            self.text(x + 20 * u, ny, d.name.upper(), 22, C.WHITE, COND, italic=True, anchor="w")
            self.text(x + 20 * u, ny + 28 * u, d.team.upper(), 12, d.color, SEMI, anchor="w")
            self.text(x + dw - 18 * u, ny, f"#{d.racer_id}", 22, C.MUTED, COND, italic=True, anchor="e")

        bw, bh = 330 * u, 70 * u
        self.add_button("go", w - bw - 56 * u, h - bh - 34 * u, bw, bh, "ENTER THE PADDOCK", self.on_enter, size=22)
        self.add_button("back", 56 * u, h - 60 * u - 38 * u, 240 * u, 60 * u, "MAIN MENU", self.on_escape, style="dark", size=17)

    def on_enter(self):
        self.app.show_screen("briefing")

    def on_escape(self):
        self.app.show_screen("menu")


# =============================================================================
# Results
# =============================================================================
class ResultsScreen(CanvasScreen):
    BACKDROP = "bg_paddock"

    def build(self, w: int, h: int):
        s = self.app.session
        if s is None or not s.history:
            return
        u = self.u
        cv = self.canvas
        rec = s.history[-1]
        title = "QUICK RACE" if s.mode == "quick" else f"ROUND {len(s.history)} OF {s.total_rounds}"
        self.header(w, f"{title}  ·  RESULTS", rec.round_info.short_name)
        eng = s.engine
        racers = {r.id: r for r in eng.racers} if eng else {}

        # ---------------- classification
        x0, y0 = 56 * u, 168 * u
        tw = (w - 112 * u - 30 * u) * 0.62
        rh = 78 * u
        self.card("cls", x0, y0, tw, 44 * u + 4 * (rh + 6 * u) + 10 * u, alpha=150)
        for label, fx in (("POS", 0.03), ("DRIVER", 0.27), ("TIME", 0.56), ("BEST LAP", 0.70), ("PITS", 0.83), ("PTS", 0.92)):
            self.text(x0 + fx * tw, y0 + 24 * u, label, 11, C.MUTED, SEMI, anchor="w")
        winner_time = rec.results[0].finish_time
        for i, res in enumerate(rec.results):
            d = s.drivers[res.racer_id]
            y = y0 + 46 * u + i * (rh + 6 * u)
            if d.code == "YOU":
                cv.create_image(x0 + 6 * u, y, image=self.photo(f"hi{i}", glass(int(tw - 12 * u), int(rh), 90, 10)), anchor="nw")
            self.text(x0 + 0.045 * tw, y + rh / 2, str(res.finish_position), 36, C.GOLD if res.finish_position == 1 else C.WHITE, COND, italic=True)
            car = car_side(d.livery, int(150 * u))
            cv.create_image(x0 + 0.17 * tw, y + rh / 2, image=self.photo(f"rcar{i}", car))
            self.text(x0 + 0.27 * tw, y + rh / 2 - 11 * u, d.name.upper(), 21, C.WHITE, COND, italic=True, anchor="w")
            self.text(x0 + 0.27 * tw, y + rh / 2 + 14 * u, d.team.upper(), 10, d.color, SEMI, anchor="w")
            if res.is_dnf:
                ttxt, tcol = "DNF", C.RED
            elif i == 0:
                ttxt, tcol = _fmt(res.finish_time), C.WHITE
            else:
                r = racers.get(res.racer_id)
                ttxt, tcol = (f"{r.laps_completed}/{s.laps} LAPS", C.AMBER) if r and r.laps_completed < s.laps \
                    else (f"+{res.finish_time - winner_time:.3f}", C.TEXT)
            self.text(x0 + 0.56 * tw, y + rh / 2, ttxt, 17, tcol, REG, anchor="w")
            self.text(x0 + 0.70 * tw, y + rh / 2, f"{res.fastest_lap:.3f}" if res.fastest_lap > 0 else "—", 15,
                      C.PURPLE if res.bonus_points else C.TEXT, REG, anchor="w")
            self.text(x0 + 0.83 * tw, y + rh / 2, str(racers[res.racer_id].pit_stops if res.racer_id in racers else 0), 15, C.TEXT, REG, anchor="w")
            pts = res.points_awarded + res.bonus_points
            self.text(x0 + 0.92 * tw, y + rh / 2, f"+{pts}" if pts else "0", 24, C.GREEN if pts else C.DIM, COND, italic=True, anchor="w")

        # ---------------- standings
        sx = x0 + tw + 30 * u
        sw = w - sx - 56 * u
        standings = s.sorted_standings("MergeSort")
        try:
            agree = s.verify_rankings()
        except ValueError:
            agree = False
        self.card("st", sx, y0, sw, 44 * u + 4 * (rh + 6 * u) + 10 * u, alpha=150)
        self.text(sx + 20 * u, y0 + 24 * u, "CHAMPIONSHIP", 15, C.GOLD, COND, italic=True, anchor="w")
        self.text(sx + sw - 18 * u, y0 + 24 * u, "MERGE ✓  QUICK ✓  HEAP ✓" if agree else "SORT MISMATCH", 10,
                  C.GREEN if agree else C.RED, SEMI, anchor="e")
        for i, e in enumerate(standings):
            d = s.drivers[e.racer_id]
            y = y0 + 46 * u + i * (rh + 6 * u)
            self.text(sx + 30 * u, y + rh / 2, str(i + 1), 30, C.GOLD if i == 0 else C.WHITE, COND, italic=True)
            before = rec.standings_before.index(e.racer_id) if e.racer_id in rec.standings_before else i
            delta = before - i if len(s.history) > 1 else 0
            if delta:
                self.text(sx + 58 * u, y + rh / 2, ("▲" if delta > 0 else "▼") + str(abs(delta)), 12, C.GREEN if delta > 0 else C.RED, SEMI)
            self.text(sx + 80 * u, y + rh / 2 - 10 * u, d.name.upper(), 18, C.WHITE, COND, italic=True, anchor="w")
            self.text(sx + 80 * u, y + rh / 2 + 13 * u, f"{e.wins} WIN{'S' if e.wins != 1 else ''}", 10, d.color, SEMI, anchor="w")
            self.text(sx + sw - 20 * u, y + rh / 2, str(e.total_points), 28, C.WHITE, COND, italic=True, anchor="e")

        bw, bh = 360 * u, 70 * u
        bx, by = w - bw - 56 * u, h - bh - 34 * u
        if s.mode == "quick":
            self.add_button("again", bx, by, bw, bh, "RACE AGAIN", self._again, size=21)
            self.add_button("menu", 56 * u, h - 60 * u - 38 * u, 240 * u, 60 * u, "MAIN MENU", self.on_escape, style="dark", size=17)
        elif s.is_last_round:
            self.add_button("next", bx, by, bw, bh, "CROWN THE CHAMPION", self.on_enter, size=21)
        else:
            nxt = ROUNDS[s.round_order[s.current_round_pos + 1] - 1]
            self.add_button("next", bx, by, bw, bh, f"NEXT: {nxt.short_name}", self.on_enter, size=19)

    def on_enter(self):
        s = self.app.session
        if s is None:
            return
        if s.mode == "quick":
            self._again()
        elif s.is_last_round:
            self.app.show_screen("champion")
        else:
            s.advance()
            self.app.show_screen("briefing")

    def _again(self):
        from src.simulation.championship_session import ChampionshipSession
        old = self.app.session
        self.app.session = ChampionshipSession(laps=old.laps, mode="quick", rounds=list(old.round_order))
        self.app.session.player_preset = old.player_preset
        self.app.session.nitro_budget = old.nitro_budget
        self.app.show_screen("briefing")

    def on_escape(self):
        self.app.show_screen("menu")


# =============================================================================
# Champion
# =============================================================================
class ChampionScreen(CanvasScreen):
    BACKDROP = "bg_paddock"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        self._confetti: List[Dict] = []
        self._anim: Optional[str] = None

    def on_show(self):
        super().on_show()
        self._start_confetti()

    def on_hide(self):
        super().on_hide()
        if self._anim:
            self.after_cancel(self._anim)
            self._anim = None

    def build(self, w: int, h: int):
        s = self.app.session
        if s is None:
            return
        u = self.u
        cv = self.canvas
        standings = s.sorted_standings()
        champ = standings[0]
        d = s.drivers[champ.racer_id]
        rays = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        rd = ImageDraw.Draw(rays)
        cx, cy = w / 2, h * 0.55
        for k in range(18):
            a0 = k * math.pi / 9
            rd.polygon([(cx, cy), (cx + math.cos(a0) * w, cy + math.sin(a0) * w),
                        (cx + math.cos(a0 + math.pi / 30) * w, cy + math.sin(a0 + math.pi / 30) * w)], fill=(240, 190, 90, 26))
        cv.create_image(0, 0, image=self.photo("rays", rays.filter(ImageFilter.GaussianBlur(6))), anchor="nw")

        self.text(w / 2, 66 * u, "WORLD CHAMPION", 20, C.GOLD, SEMI)
        self.text(w / 2, 126 * u, d.name.upper(), 76, C.WHITE, COND, italic=True)
        self.text(w / 2, 180 * u, f"{d.team.upper()}   ·   {champ.total_points} POINTS", 16, d.color, SEMI)

        base_y = h * 0.82
        bw = 300 * u
        heights = {1: 190 * u, 2: 130 * u, 3: 95 * u}
        cols = {1: ((243, 207, 122), (150, 104, 30)), 2: ((222, 226, 233), (110, 118, 130)), 3: ((222, 160, 104), (120, 70, 34))}
        for place, cxp in ((2, w / 2 - bw - 20 * u), (1, w / 2), (3, w / 2 + bw + 20 * u)):
            if place > len(standings):
                continue
            e = standings[place - 1]
            dd = s.drivers[e.racer_id]
            ph = heights[place]
            top = base_y - ph
            c1, c2 = cols[place]
            block = Image.new("RGBA", (int(bw), int(ph)))
            bd = ImageDraw.Draw(block)
            for y in range(int(ph)):
                t = y / max(1, ph - 1)
                bd.line([(0, y), (bw, y)], fill=tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3)) + (240,))
            cv.create_image(cxp - bw / 2, top, image=self.photo(f"pod{place}", block), anchor="nw")
            self.text(cxp, top + ph * 0.45, str(place), 66 if place == 1 else 50, "#1a1206", COND, italic=True)
            car = car_side(dd.livery, int(bw * 0.95))
            cv.create_image(cxp, top - car.height / 2 + 6 * u, image=self.photo(f"pcar{place}", car))
            self.text(cxp, top - car.height - 34 * u, dd.name.upper(), 22, C.WHITE, COND, italic=True)
            self.text(cxp, top - car.height - 10 * u, f"{e.total_points} PTS", 13, C.GOLD_HI, SEMI)

        bw2, bh = 340 * u, 66 * u
        self.add_button("dash", w - bw2 - 56 * u, h - bh - 26 * u, bw2, bh, "STANDINGS DASHBOARD", lambda: self.app.show_screen("dashboard"), size=19)
        self.add_button("menu", 56 * u, h - 60 * u - 28 * u, 240 * u, 60 * u, "MAIN MENU", self.on_escape, style="dark", size=17)
        rnd = random.Random(5)
        palette = [C.GOLD, C.GOLD_HI, C.WHITE, C.BLUE_HI, d.color]
        self._confetti = []
        for _ in range(80):
            x, y = rnd.uniform(0, w), rnd.uniform(-h, 0)
            size = rnd.uniform(5, 10) * u
            item = cv.create_rectangle(x, y, x + size, y + size * 0.5, fill=rnd.choice(palette), outline="")
            self._confetti.append({"id": item, "x": x, "y": y, "vy": rnd.uniform(60, 140) * u, "vx": rnd.uniform(-30, 30) * u,
                                   "ph": rnd.uniform(0, 6.28), "s": size})

    def _start_confetti(self):
        if self._anim:
            self.after_cancel(self._anim)
        self._last = time.perf_counter()
        self._anim = self.after(33, self._tick)

    def _tick(self):
        now = time.perf_counter()
        dt = min(0.1, now - self._last)
        self._last = now
        _, h = self._size
        try:
            for c in self._confetti:
                c["y"] += c["vy"] * dt
                c["ph"] += dt * 4
                c["x"] += (c["vx"] + math.sin(c["ph"]) * 40 * self.u) * dt
                if c["y"] > h:
                    c["y"] = -20
                sz = c["s"] * (0.5 + 0.5 * abs(math.sin(c["ph"])))
                self.canvas.coords(c["id"], c["x"], c["y"], c["x"] + c["s"], c["y"] + sz)
        except Exception:
            return
        self._anim = self.after(33, self._tick)

    def on_escape(self):
        self.on_hide()
        self.app.show_screen("menu")
