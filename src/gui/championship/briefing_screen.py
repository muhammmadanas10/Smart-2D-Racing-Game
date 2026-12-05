"""
Pre-Race Briefing (strategy room).
Same algorithm implementations as the race:
  RoutePlanner + Dijkstra / A* (per-preset routes and search counters),
  Refuelling DP (pit plan, shown as fuel cans), 0/1 Knapsack DP vs Greedy (nitro plan, shown as bottles).
"""

from __future__ import annotations
from typing import Dict, List

from PIL import Image, ImageDraw

from src.gui.championship.base import CanvasScreen, glass
from src.gui.championship.geometry import RoadGeometry
from src.gui.championship.sprites import scaled, dimmed, fill_level
from src.gui.championship.style import C, COND, SEMI, REG
from src.gui.championship import plates
from src.models.cost_model import CostModel, CostPreset
from src.models.records import Racer, StrategyType
from src.algorithms.route_planner import RoutePlanner
from src.simulation.strategy_advisor import StrategyAdvisor

PRESET_COLORS = {
    CostPreset.BALANCED: "#7fd4ff",
    CostPreset.SPEED: "#ff4d5e",
    CostPreset.ECONOMY: "#38e07f",
    CostPreset.SAFETY: "#ffb020",
}
BUDGETS = [0, 10, 20, 30]


class BriefingScreen(CanvasScreen):
    BACKDROP = "bg_pitwall"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        self._cache: Dict = {}

    def on_show(self):
        s = self.app.session
        if s is not None:
            plates.prepare_async(s.current_round.index)
        self._cache: Dict = {}
        super().on_show()

    def _analysis(self):
        s = self.app.session
        picks = tuple(sorted(s.player_pickups.get(s.current_round.index, [])))
        key = (s.current_round.index, s.laps, s.nitro_budget, s.player_preset, picks)
        if self._cache.get("key") == key:
            return self._cache
        g = s.build_preview_graph()
        start = g.get_start_vertex().id
        routes = {}
        for p in CostPreset:
            model = CostModel(preset=p)
            routes[p] = (RoutePlanner.plan_checkpoint_route(g, start, 1, algorithm="Dijkstra", cost_model=model),
                         RoutePlanner.plan_checkpoint_route(g, start, 1, algorithm="A*", cost_model=model))
        racer = Racer(id=1, name="You", is_human=True, strategy_type=StrategyType.HUMAN, current_vertex=start,
                      fuel=100.0, nitro_charges=1)
        racer.laps_target = s.laps
        nitro, pits = StrategyAdvisor.apply_lap_strategy(g, racer, s.player_preset, s.laps, s.nitro_budget,
                                                         forced_pickups=list(picks))
        # the route you will actually drive on lap 1: your preset + planned pit stop + pickups you chose
        mine = RoutePlanner.plan_checkpoint_route(g, start, 1, algorithm="A*",
                                                  cost_model=CostModel(preset=s.player_preset), via=racer.plan_via)
        self._cache = {"key": key, "graph": g, "routes": routes, "nitro": nitro, "pits": pits, "mine": mine}
        return self._cache

    # ------------------------------------------------------------------
    def build(self, w: int, h: int):
        s = self.app.session
        if s is None:
            return
        u = self.u
        cv = self.canvas
        a = self._analysis()
        g = a["graph"]
        kick = "QUICK RACE" if s.mode == "quick" else f"ROUND {s.current_round_pos + 1} OF {s.total_rounds}"
        self.header(w, f"{kick}  ·  STRATEGY BRIEFING", s.current_round.short_name)
        if s.mode == "quick":
            from src.tracks.track_builder import TrackBuilder
            opts = [(1, "MONZA"), (2, "ALPINE"), (3, "CITY")] + ([(4, "GENERATED")] if TrackBuilder.has_generated() else [])
            cwq = 150 * u
            for i, (idx, name) in enumerate(opts):
                bx = w - 56 * u - (len(opts) - i) * (cwq + 8 * u) + 8 * u
                self.add_button(f"qc{idx}", bx, 56 * u, cwq, 44 * u, name, (lambda ii=idx: self._pick_circuit(ii)),
                                style="primary" if idx == s.current_round.index else "dark", size=14)

        # ---------------- map: the finished track with each preset's route
        mx0, my0 = 56 * u, 160 * u
        fx0_, fy0_, fx1_, fy1_ = plates.DESIGN_FIT
        aspect = (fx1_ - fx0_) / (fy1_ - fy0_)
        mh = h - my0 - 120 * u
        mw = min((w - 112 * u) * 0.50, mh * aspect)
        mh = mw / aspect
        thumb = plates.thumbnail(s.current_round.index, int(mw), int(mh))
        m = Image.new("L", thumb.size, 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, thumb.width - 1, thumb.height - 1], radius=int(14 * u), fill=255)
        thumb = thumb.convert("RGBA")
        thumb.putalpha(m)
        cv.create_image(mx0, my0, image=self.photo("map", thumb), anchor="nw")
        _, dtf = plates.get_plate(s.current_round.index)
        fx0, fy0, fx1, fy1 = plates.DESIGN_FIT
        sc = max(mw / (fx1 - fx0), mh / (fy1 - fy0))
        offx = ((fx1 - fx0) * sc - mw) / 2
        offy = ((fy1 - fy0) * sc - mh) / 2

        def to_map(x, y):
            dx, dy = dtf.pt(x, y)
            return mx0 + (dx - fx0) * sc - offx, my0 + (dy - fy0) * sc - offy

        geo = RoadGeometry(g)
        order = [p for p in CostPreset if p != s.player_preset] + [s.player_preset]
        for k, p in enumerate(order):
            dj, _ = a["routes"][p]
            if p == s.player_preset and a["mine"].is_valid:
                dj = a["mine"]                      # your lap-1 plan, including stops and chosen pickups
            if not dj.is_valid:
                continue
            off = (k - 1.5) * 3.0 * u
            pts: List[float] = []
            cur = dj.full_path[0]
            for e in dj.full_edges:
                for x, y in geo.path(e.id, cur).points:
                    sx, sy = to_map(x, y)
                    pts.extend((sx + off, sy + off))
                cur = e.to_node if e.from_node == cur else e.from_node
            sel = p == s.player_preset
            if sel:
                cv.create_line(*pts, fill="#0a1a33", width=max(4, int(9 * u)), capstyle="round", joinstyle="round")
            cv.create_line(*pts, fill=PRESET_COLORS[p], width=max(2, int((5 if sel else 2.5) * u)),
                           dash=() if sel else (8, 6), capstyle="round", joinstyle="round")
        lx, ly = mx0 + 18 * u, my0 + mh - 26 * u
        cv.create_image(mx0 + 8 * u, ly - 18 * u, image=self.photo("legend", glass(int(mw - 16 * u), int(36 * u), 175, 8)), anchor="nw")
        for p in CostPreset:
            cv.create_line(lx, ly, lx + 28 * u, ly, fill=PRESET_COLORS[p], width=max(3, int(5 * u)))
            self.text(lx + 36 * u, ly, p.value.upper(), 11, C.WHITE if p == s.player_preset else C.MUTED, SEMI, anchor="w")
            lx += (mw - 40 * u) / 4

        # ---------------- right column
        rx = mx0 + mw + 26 * u
        rw = w - rx - 56 * u
        y = my0
        # route presets
        rh = 38 * u
        self.card("routes", rx, y, rw, 42 * u + 4 * (rh + 4 * u) + 8 * u, alpha=165)
        self.text(rx + 18 * u, y + 22 * u, "RACING LINE", 16, C.GOLD, COND, italic=True, anchor="w")
        cols = (("TIME", 0.34), ("DIST", 0.45), ("FUEL", 0.56), ("COST", 0.65), ("CUTS", 0.76), ("DIJK / A*", 0.84))
        for lab, fx in cols:
            self.text(rx + fx * rw, y + 22 * u, lab, 10, C.MUTED, SEMI, anchor="w")
        y += 42 * u
        for i, p in enumerate(CostPreset):
            dj, ast = a["routes"][p]
            sel = p == s.player_preset
            if sel:
                cv.create_image(rx + 8 * u, y, image=self.photo(f"psel{i}", glass(int(rw - 16 * u), int(rh), 110, 8)), anchor="nw")
                cv.create_rectangle(rx + 8 * u, y, rx + rw - 8 * u, y + rh, outline=PRESET_COLORS[p], width=max(1, int(2 * u)))
            self.text(rx + 22 * u, y + rh / 2, f"{i + 1}   {p.value.upper()}", 18, PRESET_COLORS[p] if sel else C.WHITE, COND, italic=True, anchor="w")
            if dj.is_valid:
                sc_n = sum(1 for e in dj.full_edges if e.is_shortcut)
                # COST = the exact scalar cost Dijkstra / A* minimised for this preset (own weights)
                for t, fx in ((f"{dj.total_time:.1f}s", 0.34), (f"{dj.total_distance:.0f}m", 0.45),
                              (f"{dj.total_fuel:.0f}", 0.56), (f"{dj.total_cost:.3f}", 0.65), (str(sc_n), 0.76),
                              (f"{dj.total_expanded_vertices} / {ast.total_expanded_vertices}", 0.84)):
                    self.text(rx + fx * rw, y + rh / 2, t, 13, C.WHITE if sel else C.TEXT, REG, anchor="w")
            self.buttons.append({"key": f"preset{i}", "box": (rx, y, rx + rw, y + rh), "img": None,
                                 "cmd": (lambda pp=p: self._set_preset(pp))})
            y += rh + 4 * u
        y += 12 * u

        # ---------------- fuel: tank level across the race
        pits = a["pits"]
        lap_fuel = a["routes"][s.player_preset][0].total_fuel
        fh = 236 * u
        self.card("fuel", rx, y, rw, fh, alpha=165)
        self.text(rx + 18 * u, y + 22 * u, "FUEL", 16, C.GOLD, COND, italic=True, anchor="w")
        stops = [(lap, st, amt) for lap, d in enumerate(pits.lap_targets) for st, amt in d.items()]
        status = ("NOT ENOUGH FUEL ON THIS LINE" if not pits.feasible else
                  ("NO STOP NEEDED" if not stops else f"{len(stops)} STOP{'S' if len(stops) > 1 else ''}"))
        self.text(rx + rw - 18 * u, y + 22 * u, status, 13, C.RED if not pits.feasible else C.WHITE, COND, italic=True, anchor="e")
        gx0, gx1 = rx + 64 * u, rx + rw - 24 * u
        gy0, gy1 = y + 46 * u, y + 168 * u
        cv.create_rectangle(gx0, gy1 - (gy1 - gy0) * 0.25, gx1, gy1, fill="#3a1418", outline="")
        for frac in (0.25, 0.5, 0.75, 1.0):
            yy = gy1 - (gy1 - gy0) * frac
            cv.create_line(gx0, yy, gx1, yy, fill="#26324a")
            self.text(gx0 - 8 * u, yy, f"{int(frac * 100)}", 9, C.DIM, SEMI, anchor="e")
        laps_n = max(1, s.laps)
        for L in range(laps_n + 1):
            xx = gx0 + (gx1 - gx0) * L / laps_n
            cv.create_line(xx, gy0, xx, gy1, fill="#26324a", dash=(2, 4))
            if L < laps_n:
                self.text(xx + (gx1 - gx0) / laps_n / 2, gy1 + 14 * u, f"LAP {L + 1}", 10, C.MUTED, SEMI)
        # simulate the tank: steady burn per lap, planned purchases mid-lap
        fuel, pts = 100.0, []
        small = scaled("item_fuel", height=int(30 * u))
        per_lap_stops = {lap: amt for lap, _, amt in stops}
        for L in range(laps_n):
            x_a = gx0 + (gx1 - gx0) * L / laps_n
            x_m = x_a + (gx1 - gx0) / laps_n * 0.5
            x_b = x_a + (gx1 - gx0) / laps_n

            def Y(f):
                return gy1 - (gy1 - gy0) * max(0.0, min(1.0, f / 100.0))
            pts += [x_a, Y(fuel)]
            if L in per_lap_stops:
                fuel -= lap_fuel * 0.5
                pts += [x_m, Y(fuel)]
                fuel = min(100.0, fuel + per_lap_stops[L])
                pts += [x_m, Y(fuel)]
                cv.create_image(x_m, Y(fuel) - 22 * u, image=self.photo(f"can{L}", small))
                self.text(x_m + 18 * u, Y(fuel) - 22 * u, f"+{per_lap_stops[L]:.0f}", 13, C.GREEN, COND, italic=True, anchor="w")
                fuel -= lap_fuel * 0.5
            else:
                fuel -= lap_fuel
            pts += [x_b, Y(fuel)]
        if len(pts) >= 4:
            cv.create_line(*pts, fill=C.GREEN if pits.feasible else C.RED, width=max(2, int(3 * u)))
        can = scaled("item_fuel", height=int(52 * u))
        cv.create_image(rx + 32 * u, (gy0 + gy1) / 2, image=self.photo("bigcan", can))
        stats = [("PER LAP", f"{lap_fuel:.0f}"), ("RACE", f"{pits.fuel_needed:.0f}"), ("TANK", "100"),
                 ("PIT TIME", f"{pits.refuel.total_stop_time:.0f}s" if pits.feasible else "-")]
        for j, (lab, val) in enumerate(stats):
            sx = rx + 24 * u + j * (rw - 48 * u) / 4
            self.text(sx, y + fh - 34 * u, val, 20, C.WHITE, COND, italic=True, anchor="w")
            self.text(sx, y + fh - 14 * u, lab, 9, C.MUTED, SEMI, anchor="w")
        y += fh + 14 * u

        # ---------------- nitro: one card per pickup, DP vs greedy
        n = a["nitro"]
        nh = h - 120 * u - y
        self.card("nitro", rx, y, rw, nh, alpha=165)
        self.text(rx + 18 * u, y + 22 * u, "NITRO", 16, C.GOLD, COND, italic=True, anchor="w")
        self.text(rx + 92 * u, y + 22 * u, "DETOUR", 10, C.MUTED, SEMI, anchor="w")
        bx = rx + 152 * u
        for b in BUDGETS:
            self.add_button(f"bud{b}", bx, y + 8 * u, 64 * u, 30 * u, f"{b}s" if b else "OFF",
                            (lambda bb=b: self._set_budget(bb)), style="primary" if b == s.nitro_budget else "dark", size=12)
            bx += 68 * u
        dp_ids = {it.vertex_id for it in n.dp.selected_items}
        gr_ids = {it.vertex_id for it in n.greedy.selected_items}
        cards = sorted(n.candidates, key=lambda c: -c["net"])[:3]
        if cards:
            cw2 = (rw - 36 * u - (len(cards) - 1) * 10 * u) / len(cards)
            ch2 = nh - 92 * u
            for j, it in enumerate(cards):
                x = rx + 18 * u + j * (cw2 + 10 * u)
                yy = y + 46 * u
                vid = it["vertex_id"]
                picked = vid in dp_ids
                cv.create_image(x, yy, image=self.photo(f"nc{j}", glass(int(cw2), int(ch2), 120 if picked else 70, 8)), anchor="nw")
                bot = scaled("item_nitro", height=int(ch2 * 0.62)) if picked else dimmed("item_nitro", int(ch2 * 0.62 * 0.66))
                cv.create_image(x + 34 * u, yy + ch2 / 2, image=self.photo(f"nb{j}", bot))
                tx = x + 66 * u
                net = it["net"]
                self.text(tx, yy + 16 * u, f"PICKUP {vid}", 13, C.WHITE, COND, italic=True, anchor="w")
                self.text(tx, yy + 38 * u, f"saves {it['saving']:.1f}s  ·  detour {it['detour']:.1f}s", 11, C.MUTED, SEMI, anchor="w")
                self.text(tx, yy + 58 * u, f"NET {net:+.1f}s", 13, C.CYAN if net > 0 else C.RED, SEMI, anchor="w")
                badges = ("DP " if picked else "") + ("GREEDY" if vid in gr_ids else "")
                mine = vid in n.forced or vid in s.player_pickups.get(s.current_round.index, [])
                why = "LOSES TIME" if net <= 0 else ("OVER BUDGET" if not picked else "")
                self.text(tx, yy + ch2 - 14 * u, badges.strip() or why or "SKIPPED", 11, C.GREEN if picked else C.DIM, COND, italic=True, anchor="w")
                if not picked:
                    bw_, bh_ = 104 * u, 28 * u
                    self.add_button(f"pick{vid}", x + cw2 - bw_ - 8 * u, yy + ch2 - bh_ - 6 * u, bw_, bh_,
                                    "COLLECTING" if mine else "COLLECT", (lambda vv=vid: self._toggle_pick(vv)),
                                    style="primary" if mine else "dark", size=11)
            gtxt = "GREEDY AGREES" if dp_ids == gr_ids else f"GREEDY {n.greedy.total_benefit:+.1f}s"
            self.text(rx + rw - 18 * u, y + nh - 20 * u, f"DP NET GAIN {n.dp.total_benefit:+.1f}s  ·  {gtxt}", 12, C.WHITE, SEMI, anchor="e")
        else:
            self.text(rx + 26 * u, y + nh / 2, "NO PICKUPS ON THIS LAP", 16, C.MUTED, COND, italic=True, anchor="w")

        bw, bh = 330 * u, 70 * u
        self.add_button("go", w - bw - 56 * u, h - bh - 32 * u, bw, bh, "GO TO THE GRID", self.on_enter, size=22)
        self.add_button("back", 56 * u, h - 60 * u - 36 * u, 240 * u, 60 * u, "BACK", self.on_escape, style="dark", size=17)
        for i, p in enumerate(CostPreset):
            self.canvas.bind(str(i + 1), lambda e, pp=p: self._set_preset(pp))

    def _pick_circuit(self, idx: int):
        from src.simulation.championship_session import ChampionshipSession
        old = self.app.session
        self.app.session = ChampionshipSession(laps=old.laps, mode="quick", rounds=[idx])
        self.app.session.player_preset = old.player_preset
        self.app.session.nitro_budget = old.nitro_budget
        plates.prepare_async(idx)
        self.rebuild()

    def _set_preset(self, p: CostPreset):
        self.app.session.player_preset = p
        self.rebuild()

    def _toggle_pick(self, vid: int):
        """The player overrides the planner: drive through this pickup anyway (net loss shown on the card)."""
        s = self.app.session
        picks = s.player_pickups.setdefault(s.current_round.index, [])
        if vid in picks:
            picks.remove(vid)
        else:
            picks.append(vid)
        self.rebuild()

    def _set_budget(self, b: int):
        self.app.session.nitro_budget = b
        self.rebuild()

    def on_enter(self):
        self.app.show_screen("racing")

    def on_escape(self):
        s = self.app.session
        if s is not None and s.mode != "quick" and not s.history:
            self.app.show_screen("season")
        else:
            self.app.show_screen("menu")
