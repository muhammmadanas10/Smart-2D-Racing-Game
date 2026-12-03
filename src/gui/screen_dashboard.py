"""
Championship Dashboard (Section 2.1 screen 5, Act 5)
Standings ranked by Merge / Quick / Heap Sort on the single Section 4.6 comparator, top-k via a
size-k heap, all three sorts cross-checked, and points per round from the season history.
"""

from __future__ import annotations
from typing import List, Optional

from src.gui.championship.base import CanvasScreen, glass
from src.gui.championship.sprites import car_side
from src.gui.championship.style import C, COND, SEMI, REG
from src.models.records import ChampionshipEntry
from src.algorithms.championship_sorter import ChampionshipSorter
from src.algorithms.merge_sort import MergeSort
from src.algorithms.quick_sort import QuickSort
from src.algorithms.heap_sort import HeapSort
from src.algorithms.top_k import TopKRetriever
from src.simulation.championship_session import DRIVERS

SORTS = [("MergeSort", "MERGE SORT", "Merge Sort (Stable O(n log n))"),
         ("QuickSort", "QUICK SORT", "Quick Sort (3-Way Partition)"),
         ("HeapSort", "HEAP SORT", "Heap Sort (In-Place O(1))")]


class _Var:
    """Tiny stand-in for the old combobox / scale widgets (keeps the public API)."""

    def __init__(self, value, on_change=None):
        self._v = value
        self._cb = on_change
        self.max = None

    def get(self):
        return self._v

    def set(self, v):
        self._v = v

    def current(self, i):
        self._v = SORTS[i][2]

    def configure(self, **kw):
        if "to" in kw:
            self.max = kw["to"]

    config = configure


class _Rows:
    def __init__(self):
        self.rows: List[ChampionshipEntry] = []

    def get_children(self):
        return list(range(len(self.rows)))


class DashboardScreen(CanvasScreen):
    BACKDROP = "bg_paddock"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.entries: List[ChampionshipEntry] = []
        self._demo = False
        self.sort_combo = _Var(SORTS[0][2])
        self.k_scale = _Var(len(self.entries))
        self.tree = _Rows()
        self._refresh_standings()

    def _generate_sample_standings(self):
        """Demo season with deliberate ties (used until a real season has been raced)."""
        self.entries = [
            ChampionshipEntry(racer_id=1, racer_name="You", total_points=68, wins=2, sum_of_finish_positions=5, best_fastest_lap=32.4),
            ChampionshipEntry(racer_id=2, racer_name="Marco Ferrante", total_points=50, wins=1, sum_of_finish_positions=8, best_fastest_lap=34.1),
            ChampionshipEntry(racer_id=3, racer_name="Kenji Sato", total_points=50, wins=1, sum_of_finish_positions=9, best_fastest_lap=33.2),
            ChampionshipEntry(racer_id=4, racer_name="Lena Vogel", total_points=42, wins=0, sum_of_finish_positions=11, best_fastest_lap=35.0),
            ChampionshipEntry(racer_id=5, racer_name="Guest Driver A", total_points=35, wins=0, sum_of_finish_positions=14, best_fastest_lap=36.2),
            ChampionshipEntry(racer_id=6, racer_name="Guest Driver B", total_points=28, wins=0, sum_of_finish_positions=16, best_fastest_lap=37.1),
            ChampionshipEntry(racer_id=7, racer_name="Guest Driver C", total_points=15, wins=0, sum_of_finish_positions=20, best_fastest_lap=38.0),
            ChampionshipEntry(racer_id=8, racer_name="Guest Driver D", total_points=15, wins=0, sum_of_finish_positions=20, best_fastest_lap=38.0),
        ]
        self._demo = True

    def _sync_session(self):
        s = getattr(self.app, "session", None)
        if s is not None and s.history:
            self.entries = list(s.standings.values())
            for e in self.entries:
                e.racer_name = s.drivers[e.racer_id].name
            self._demo = False
            if self.k_scale.get() > len(self.entries):
                self.k_scale.set(len(self.entries))

    def _method(self) -> str:
        sel = self.sort_combo.get()
        return next((m for m, _, full in SORTS if full == sel or m in sel or ("Quick" in sel and m == "QuickSort")
                     or ("Heap" in sel and m == "HeapSort")), "MergeSort")

    def _refresh_standings(self):
        self._sync_session()
        res = ChampionshipSorter.rank_entries(self.entries, method=self._method())
        k = max(1, min(int(self.k_scale.get()), len(self.entries)))
        self.top = TopKRetriever.retrieve_top_k(self.entries, k)
        self.sorted = res
        self.tree.rows = res.sorted_entries[:k]       # the selected sort's order (top-k heap is cross-checked)
        self.runs = {m: ChampionshipSorter.rank_entries(self.entries, method=m) for m, _, _ in SORTS}
        try:
            self.agree = ChampionshipSorter.verify_agreement(self.entries, k=k)
        except ValueError:
            self.agree = False
        if self.winfo_ismapped():
            self.rebuild()

    def on_show(self):
        self._refresh_standings()
        super().on_show()

    # ------------------------------------------------------------------
    def build(self, w: int, h: int):
        u = self.u
        cv = self.canvas
        self.add_button("back", 56 * u, 40 * u, 150 * u, 44 * u, "BACK", self.on_escape, style="dark", size=14)
        header = "NO SEASON DATA" if not self.entries else ("SEASON 2026")
        self.text(226 * u, 52 * u, header, 13, C.GOLD, SEMI, anchor="w")
        self.text(224 * u, 86 * u, "CHAMPIONSHIP STANDINGS", 36, C.WHITE, COND, italic=True, anchor="w")
        drivers = {d.racer_id: d for d in DRIVERS}
        # ---- controls
        x0, y = 56 * u, 140 * u
        tw = (w - 112 * u) * 0.66
        bw = 170 * u
        for i, (m, label, full) in enumerate(SORTS):
            self.add_button(f"s{i}", x0 + i * (bw + 8 * u), y, bw, 42 * u, label, (lambda ff=full: self._pick_sort(ff)),
                            style="primary" if self._method() == m else "dark", size=14)
        kx = x0 + 3 * (bw + 8 * u) + 30 * u
        self.text(kx, y + 21 * u, "TOP", 12, C.MUTED, SEMI, anchor="w")
        opts = [k for k in ([1, 3, 5, len(self.entries)] if len(self.entries) > 5 else [1, 2, 3, len(self.entries)]) if k > 0]
        for j, kv in enumerate(dict.fromkeys(opts)):
            self.add_button(f"k{kv}", kx + 40 * u + j * 62 * u, y, 58 * u, 42 * u, "ALL" if kv == len(self.entries) else str(kv),
                            (lambda kk=kv: self._pick_k(kk)), style="primary" if int(self.k_scale.get()) == kv else "dark", size=13)
        y += 58 * u
        # ---- standings table
        rows = self.tree.rows
        rh = min(70 * u, (h - y - 70 * u) / max(1, len(rows)) - 6 * u)
        self.card("tbl", x0, y, tw, 40 * u + max(1, len(rows)) * (rh + 6 * u) + 8 * u, alpha=150)
        if rows:
            for lab, fx in (("POS", 0.03), ("DRIVER", 0.25), ("PTS", 0.60), ("WINS", 0.70), ("POS SUM", 0.79), ("BEST LAP", 0.90)):
                self.text(x0 + fx * tw, y + 22 * u, lab, 11, C.MUTED, SEMI, anchor="w")
        else:
            self.text(x0 + tw / 2, y + 60 * u, "NO SEASON RACED YET", 20, C.MUTED, COND, italic=True, anchor="center")
            self.text(x0 + tw / 2, y + 90 * u, "Complete a championship to populate standings. Sorting demo uses live data when available.", 12, C.MUTED, SEMI, anchor="center", width=int(tw - 40 * u))
        for i, e in enumerate(rows):
            ry = y + 40 * u + i * (rh + 6 * u)
            d = drivers.get(e.racer_id)
            if d is not None and d.code == "YOU":
                cv.create_image(x0 + 6 * u, ry, image=self.photo(f"me{i}", glass(int(tw - 12 * u), int(rh), 90, 8)), anchor="nw")
            self.text(x0 + 0.05 * tw, ry + rh / 2, str(i + 1), min(32, rh / u * 0.5), C.GOLD if i == 0 else C.WHITE, COND, italic=True)
            if d is not None:
                car = car_side(d.livery, int(min(150 * u, rh * 2.6)))
                cv.create_image(x0 + 0.16 * tw, ry + rh / 2, image=self.photo(f"car{i}", car))
            self.text(x0 + 0.25 * tw, ry + rh / 2 - (8 * u if d else 0), e.racer_name.upper(), 18, C.WHITE, COND, italic=True, anchor="w")
            if d is not None:
                self.text(x0 + 0.25 * tw, ry + rh / 2 + 13 * u, d.team.upper(), 10, d.color, SEMI, anchor="w")
            bl = f"{e.best_fastest_lap:.2f}" if e.best_fastest_lap != float("inf") else "-"
            for val, fx, big in ((str(e.total_points), 0.60, 24), (str(e.wins), 0.70, 16), (str(e.sum_of_finish_positions), 0.79, 16), (bl, 0.90, 15)):
                self.text(x0 + fx * tw, ry + rh / 2, val, big, C.WHITE, COND if big == 24 else REG, italic=big == 24, anchor="w")
        # ---- algorithm card
        sx = x0 + tw + 24 * u
        sw = w - sx - 56 * u
        self.card("alg", sx, y, sw, 300 * u, alpha=160)
        self.text(sx + 18 * u, y + 24 * u, "SORTING", 17, C.GOLD, COND, italic=True, anchor="w")
        yy = y + 60 * u
        for m, label, _ in SORTS:
            r = self.runs[m]
            on = m == self._method()
            self.text(sx + 18 * u, yy, label, 14, C.WHITE if on else C.TEXT, COND, italic=True, anchor="w")
            self.text(sx + sw - 18 * u, yy, f"{r.comparisons} cmp  ·  {r.execution_time_ms:.3f} ms", 12, C.CYAN if on else C.MUTED, REG, anchor="e")
            yy += 34 * u
        self.text(sx + 18 * u, yy, f"TOP-{len(rows)} HEAP", 14, C.TEXT, COND, italic=True, anchor="w")
        self.text(sx + sw - 18 * u, yy, f"{self.top.execution_time_ms:.3f} ms", 12, C.MUTED, REG, anchor="e")
        yy += 46 * u
        self.text(sx + 18 * u, yy, "ALL THREE SORTS + TOP-K AGREE" if self.agree else "SORTS DISAGREE", 13,
                  C.GREEN if self.agree else C.RED, COND, italic=True, anchor="w")
        yy += 30 * u
        self.text(sx + 18 * u, yy, "Ties: points > wins > lower position sum > faster best lap > lower ID", 10, C.MUTED, SEMI,
                  anchor="w", width=int(sw - 36 * u))
        # ---- points per round
        s = getattr(self.app, "session", None)
        if s is not None and s.history:
            py = y + 316 * u
            ph = 46 * u + len(s.history) * 0 + 4 * 34 * u
            self.card("rounds", sx, py, sw, ph, alpha=160)
            self.text(sx + 18 * u, py + 24 * u, "POINTS BY ROUND", 17, C.GOLD, COND, italic=True, anchor="w")
            colw = (sw - 120 * u) / max(1, len(s.history))
            for j, rec in enumerate(s.history):
                self.text(sx + 100 * u + j * colw + colw / 2, py + 50 * u, f"R{j + 1}", 11, C.MUTED, SEMI)
            for i, d in enumerate(DRIVERS):
                ly = py + 76 * u + i * 30 * u
                self.text(sx + 18 * u, ly, d.code, 14, d.color, COND, italic=True, anchor="w")
                for j, rec in enumerate(s.history):
                    res = next((r for r in rec.results if r.racer_id == d.racer_id), None)
                    pts = (res.points_awarded + res.bonus_points) if res else 0
                    self.text(sx + 100 * u + j * colw + colw / 2, ly, str(pts), 14, C.WHITE, REG)

    def _pick_sort(self, full: str):
        self.sort_combo.set(full)
        self._refresh_standings()

    def _pick_k(self, k: int):
        self.k_scale.set(k)
        self._refresh_standings()

    def on_escape(self):
        self.app.show_screen("menu")
