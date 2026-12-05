"""
Algorithm Lab (Section 2.1 screen 4)
Steps through the SAME implementations the race uses, on the current circuit:
Dijkstra, A*, BFS, DFS (record_steps traces), Kruskal MST, and the 0/1 Knapsack DP
built from the circuit's real nitro pickups (with the greedy answer for comparison).
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Set

from src.gui.championship.base import CanvasScreen, glass
from src.gui.championship.map_view import TrackMap
from src.gui.championship.sprites import scaled, dimmed
from src.gui.championship.style import C, COND, SEMI, REG
from src.models.cost_model import CostModel, CostPreset
from src.models.records import Racer, StrategyType, ChampionshipEntry
from src.tracks.track_builder import TrackBuilder
from src.algorithms.bfs import BreadthFirstSearch
from src.algorithms.dfs import DepthFirstSearch
from src.algorithms.dijkstra import Dijkstra
from src.algorithms.a_star import AStar
from src.algorithms.mst import KruskalMST
from src.algorithms.knapsack_dp import KnapsackDP, KnapsackItem
from src.algorithms.greedy_planner import GreedyPlanner
from src.simulation.strategy_advisor import StrategyAdvisor
from src.simulation.event_manager import EventManager
from src.simulation.race_scripts import schedule_race_script
from src.algorithms.refuel_dp import RefuelDP
from src.algorithms.merge_sort import MergeSort
from src.algorithms.quick_sort import QuickSort
from src.algorithms.heap_sort import HeapSort
from src.simulation.championship_session import DRIVERS

ALGOS = [("dijkstra", "DIJKSTRA"), ("astar", "A*"), ("bfs", "BFS"), ("dfs", "DFS"), ("mst", "KRUSKAL MST"),
         ("knap", "KNAPSACK DP"), ("sorts", "SORTING"), ("heap", "EVENT HEAP"), ("refuel", "REFUEL DP")]
SORT_KINDS = [("merge", "MERGE"), ("quick", "QUICK"), ("heapsort", "HEAP")]
NON_MAP = ("knap", "sorts", "heap", "refuel")
CIRCUITS = [(1, "MONZA"), (2, "ALPINE"), (3, "CYBER CITY")]
SPEEDS = [600, 300, 120]


class AlgorithmLabScreen(CanvasScreen):
    BACKDROP = "bg_pitwall"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.circuit = 1
        self.algo = "dijkstra"
        self.recorded_steps: List[Dict[str, Any]] = []
        self.current_step_index = 0
        self.is_auto_playing = False
        self.speed_idx = 1
        self.result = None
        self.knap = None
        self.sort_kind = "merge"
        self.extra: Dict[str, Any] = {}
        self.map: Optional[TrackMap] = None
        self._load(1)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<Right>", lambda e: self._step_forward())
        self.canvas.bind("<Left>", lambda e: self._step_back())
        self.canvas.bind("<space>", lambda e: self._toggle_auto_play())

    def _load(self, idx: int):
        self.circuit = idx
        self.graph = TrackBuilder.build_by_index(idx)
        self.start = self.graph.get_start_vertex().id
        fv = self.graph.get_finish_vertex()
        self.target = fv.id if fv is not None else self.start
        self.recorded_steps, self.current_step_index, self.result = [], 0, None

    def _refresh(self):
        if self.winfo_ismapped():
            self.rebuild()

    def on_hide(self):
        self.is_auto_playing = False

    # ------------------------------------------------------------------
    def build(self, w: int, h: int):
        u = self.u
        cv = self.canvas
        self.text(226 * u, 52 * u, "ALGORITHM LAB", 13, C.GOLD, SEMI, anchor="w")
        self.text(224 * u, 86 * u, dict(ALGOS)[self.algo], 36, C.WHITE, COND, italic=True, anchor="w")
        self.add_button("back", 56 * u, 40 * u, 150 * u, 44 * u, "BACK", self.on_escape, style="dark", size=14)
        px0, y = 56 * u, 150 * u
        pw = 400 * u
        cw = (pw - 16 * u) / 3
        for i, (idx, name) in enumerate(CIRCUITS):
            self.add_button(f"c{idx}", px0 + i * (cw + 8 * u), y, cw, 38 * u, name, (lambda ii=idx: self._pick_circuit(ii)),
                            style="primary" if idx == self.circuit else "dark", size=13)
        y += 50 * u
        for i, (key, label) in enumerate(ALGOS):
            self.add_button(f"a_{key}", px0 + (i % 3) * (cw + 8 * u), y + (i // 3) * 46 * u, cw, 40 * u, label,
                            (lambda kk=key: self._pick_algo(kk)), style="primary" if key == self.algo else "dark", size=12)
        y += 3 * 46 * u + 4 * u
        if self.algo == "sorts":
            for i, (key, label) in enumerate(SORT_KINDS):
                self.add_button(f"sk_{key}", px0 + i * (cw + 8 * u), y, cw, 36 * u, label, (lambda kk=key: self._pick_sort(kk)),
                                style="primary" if key == self.sort_kind else "dark", size=12)
            y += 46 * u
        if self.algo in ("dijkstra", "astar", "bfs", "dfs"):
            self.card("ab", px0, y, pw, 46 * u, alpha=160)
            self.text(px0 + 16 * u, y + 23 * u, f"A  {self._node_name(self.start)}", 16, C.GREEN, COND, italic=True, anchor="w")
            self.text(px0 + pw / 2, y + 23 * u, f"B  {self._node_name(self.target)}", 16, C.RED, COND, italic=True, anchor="w")
            y += 56 * u
        # step controls
        n = len(self.recorded_steps)
        bw = (pw - 3 * 8 * u) / 4
        self.add_button("prev", px0, y, bw, 42 * u, "◀", self._step_back, style="dark", size=16)
        self.add_button("play", px0 + (bw + 8 * u), y, bw, 42 * u, "II" if self.is_auto_playing else "▶ PLAY", self._toggle_auto_play,
                        style="primary" if self.is_auto_playing else "dark", size=14)
        self.add_button("next", px0 + 2 * (bw + 8 * u), y, bw, 42 * u, "▶", self._step_forward, style="dark", size=16)
        self.add_button("end", px0 + 3 * (bw + 8 * u), y, bw, 42 * u, "▶▶", self._step_end, style="dark", size=15)
        y += 52 * u
        self.card("bar", px0, y, pw, 12 * u, alpha=140)
        if n:
            cv.create_rectangle(px0 + 3, y + 3, px0 + 3 + (pw - 6) * (self.current_step_index + 1) / n, y + 12 * u - 3,
                                fill=C.BLUE_HI, outline="")
        y += 24 * u
        mh = h - y - 40 * u
        self.card("state", px0, y, pw, mh, alpha=170)
        self.text(px0 + 18 * u, y + 24 * u, f"STEP {min(n, self.current_step_index + 1)} / {n}", 17, C.GOLD, COND, italic=True, anchor="w")
        ly = y + 56 * u
        for lab, val in self._state_lines():
            if ly > y + mh - 14 * u:
                break
            self.text(px0 + 18 * u, ly, lab, 11, C.MUTED, SEMI, anchor="w")
            self.text(px0 + pw - 18 * u, ly, val, 13, C.WHITE, REG, anchor="e", width=int(pw * 0.6))
            ly += 26 * u

        # ---- right side: map or DP table
        rx0, ry0, rx1, ry1 = px0 + pw + 24 * u, 40 * u, w - 40 * u, h - 40 * u
        if self.algo == "knap":
            self._draw_knapsack(rx0, ry0, rx1, ry1)
        elif self.algo == "sorts":
            self._draw_sort(rx0, ry0, rx1, ry1)
        elif self.algo == "heap":
            self._draw_heap(rx0, ry0, rx1, ry1)
        elif self.algo == "refuel":
            self._draw_refuel(rx0, ry0, rx1, ry1)
        else:
            self.map = TrackMap(self.graph, self.circuit, (rx0, ry0, rx1, ry1), dim=0.6)
            self.map.draw_base(cv)
            self._draw_trace()

    # ------------------------------------------------------------------
    def _node_name(self, vid) -> str:
        v = self.graph.get_vertex(vid) if vid is not None else None
        if v is None:
            return "-"
        if v.type.value == "Checkpoint":
            return f"CP{v.checkpoint_order}"
        return {"Start": "START", "Finish": "FINISH"}.get(v.type.value, f"NODE {vid}")

    def _pick_circuit(self, idx):
        self.is_auto_playing = False
        self._load(idx)
        self._refresh()

    def _pick_algo(self, key):
        self.is_auto_playing = False
        self.algo = key
        self.recorded_steps, self.current_step_index, self.result = [], 0, None
        self._initialize_algorithm_trace()

    def _on_click(self, event):
        b = self._hit(event.x, event.y)
        if b:
            b["cmd"]()
            return
        if self.map is not None and self.algo in ("dijkstra", "astar", "bfs", "dfs"):
            nid = self.map.nearest_node(event.x, event.y, 30 * self.u)
            if nid is not None:
                self.start = nid
                self._initialize_algorithm_trace()

    def _on_right_click(self, event):
        if self.map is not None and self.algo in ("dijkstra", "astar", "bfs", "dfs"):
            nid = self.map.nearest_node(event.x, event.y, 30 * self.u)
            if nid is not None:
                self.target = nid
                self._initialize_algorithm_trace()

    # ------------------------------------------------------------------
    def _initialize_algorithm_trace(self):
        self.is_auto_playing = False
        g, s, t = self.graph, self.start, self.target
        cm = CostModel(CostPreset.BALANCED)
        self.knap = None
        if self.algo == "dijkstra":
            self.result = Dijkstra.find_path(g, s, t, cost_model=cm, record_steps=True)
        elif self.algo == "astar":
            self.result = AStar.find_path(g, s, t, cost_model=cm, record_steps=True)
        elif self.algo == "bfs":
            self.result = BreadthFirstSearch.find_path(g, s, t, record_steps=True)
        elif self.algo == "dfs":
            self.result = DepthFirstSearch.traverse(g, s, target_id=t, record_steps=True)
        elif self.algo == "mst":
            self.result = KruskalMST.compute_mst(g)
        if self.algo == "mst":
            self.recorded_steps = (list(self.result.steps) if self.result.steps
                                   else [{"action": "accept", "edge": e} for e in self.result.mst_edges])
        elif self.algo == "knap":
            self._build_knapsack()
        elif self.algo == "sorts":
            self._build_sort()
        elif self.algo == "heap":
            self._build_heap()
        elif self.algo == "refuel":
            self._build_refuel()
        else:
            self.recorded_steps = list(self.result.steps)
        self.current_step_index = 0
        self._refresh()

    def _build_knapsack(self):
        g = self.graph
        racer = Racer(id=1, name="P", is_human=True, strategy_type=StrategyType.HUMAN,
                      current_vertex=g.get_start_vertex().id, fuel=100.0, nitro_charges=0)
        plan = StrategyAdvisor.plan_nitro(g, racer, CostModel(CostPreset.BALANCED), budget=20)
        items = list(plan.items)          # this track's pickups that gain time (net of detour)
        # Three DEMO items (not on the track) shaped like the Section 5.3 example, so greedy
        # (best ratio first) takes D1 and is beaten by the DP's D2 + D3 on this budget.
        items += [KnapsackItem(id="D1", name="Demo item", cost=12, benefit=6.0),
                  KnapsackItem(id="D2", name="Demo item", cost=10, benefit=4.8),
                  KnapsackItem(id="D3", name="Demo item", cost=10, benefit=4.8)]
        budget = 20
        dp = KnapsackDP.solve(items, budget=budget, record_steps=True)
        gr = GreedyPlanner.solve(items, budget=budget)
        self.knap = {"items": items, "budget": budget, "dp": dp, "greedy": gr}
        self.recorded_steps = [{"action": "row", "row": i} for i in range(len(items) + 1)]

    # ------------------------------------------------------------------ sorting
    def _pick_sort(self, kind):
        self.sort_kind = kind
        self._initialize_algorithm_trace()

    def _sort_entries(self):
        s = getattr(self.app, "session", None)
        if s is not None and s.history:
            return list(s.standings.values())
        dash = self.app.screens.get("dashboard") if getattr(self.app, "screens", None) else None
        if dash is not None and getattr(dash, "entries", None):
            return list(dash.entries)
        # No real season yet: use a small clearly-synthetic dataset for the sorting
        # visualisation only (never presented as championship standings).
        return [ChampionshipEntry(racer_id=i, racer_name=f"Sample {i}", total_points=p,
                                  wins=w, sum_of_finish_positions=sp, best_fastest_lap=lap)
                for i, (p, w, sp, lap) in enumerate(
                    [(68, 2, 5, 32.4), (50, 1, 8, 34.1), (50, 1, 9, 33.2),
                     (42, 0, 11, 35.0), (35, 0, 14, 36.2), (28, 0, 16, 37.1)],
                    start=1)]

    def _build_sort(self):
        entries = self._sort_entries()
        algo = {"merge": MergeSort, "quick": QuickSort, "heapsort": HeapSort}[self.sort_kind]
        res = algo.sort(entries, record_steps=True)
        self.extra = {"entries": {e.racer_id: e for e in entries}, "result": res}
        self.recorded_steps = [{"action": "start", "order": [e.racer_id for e in entries], "range": None, "comparisons": 0}] + res.steps

    def _draw_sort(self, x0, y0, x1, y1):
        cv, u = self.canvas, self.u
        self.card("sortbg", x0, y0, x1 - x0, y1 - y0, alpha=175)
        st = self.recorded_steps[self.current_step_index]
        ents = self.extra["entries"]
        order = st["order"]
        rng = st.get("range")
        top = max(e.total_points for e in ents.values()) or 1
        rh = min(70 * u, (y1 - y0 - 80 * u) / max(1, len(order)))
        drv = {d.racer_id: d for d in DRIVERS}
        for i, rid in enumerate(order):
            e = ents[rid]
            ry = y0 + 50 * u + i * rh
            inr = rng is not None and rng[0] <= i <= rng[1]
            if inr:
                cv.create_rectangle(x0 + 10 * u, ry + 2, x1 - 10 * u, ry + rh - 2, fill="#102847", outline="")
            pivot = st.get("pivot") == rid
            self.text(x0 + 40 * u, ry + rh / 2, str(i + 1), 20, C.GOLD if pivot else C.WHITE, COND, italic=True)
            self.text(x0 + 70 * u, ry + rh / 2, e.racer_name.upper()[:18], 15, C.WHITE, COND, italic=True, anchor="w")
            bx0 = x0 + 280 * u
            bw = (x1 - bx0 - 140 * u) * e.total_points / top
            col = drv[rid].color if rid in drv else "#5a6b8c"
            cv.create_rectangle(bx0, ry + rh * 0.25, bx0 + max(2, bw), ry + rh * 0.75, fill=col, outline="")
            self.text(bx0 + bw + 10 * u, ry + rh / 2, f"{e.total_points} pts  {e.wins}W", 12, C.TEXT, REG, anchor="w")
        self.text(x0 + 24 * u, y0 + 24 * u, {"start": "UNSORTED", "merge": "MERGED RUN (highlighted)",
                  "partition": "3-WAY PARTITION AROUND PIVOT (gold)", "heapify": "BUILDING THE HEAP",
                  "extract": "MOVING THE ROOT TO THE END"}.get(st["action"], st["action"].upper()), 14, C.GOLD, COND, italic=True, anchor="w")

    # ------------------------------------------------------------------ event heap
    def _build_heap(self):
        g = TrackBuilder.build_by_index(self.circuit)
        em = EventManager(g)
        steps = []

        def snap(action, note=""):
            steps.append({"action": action, "note": note,
                          "heap": [(ev.trigger_time, ev.priority, ev.insertion_sequence, ev.event_type.value, ev.cancelled,
                                    bool(ev.payload.get("is_expiry"))) for ev in em.pq._heap],
                          "done": list(done)})
        done: List[str] = []
        labels = {}
        import types
        orig = em.schedule_event

        def spy(*a, **k):
            ev = orig(*a, **k)
            snap("push", f"push {ev.event_type.value} @ {ev.trigger_time:.1f}s")
            return ev
        em.schedule_event = spy
        labels = schedule_race_script(em, g, self.circuit, 2)
        em.schedule_event = orig
        # race control cancels one scheduled event: lazy deletion (just marked, still in the heap)
        target = sorted(em.pq._heap)[min(2, len(em.pq._heap) - 1)]
        em.cancel_event(target.event_id)
        snap("cancel", f"cancel {target.event_type.value} @ {target.trigger_time:.1f}s (lazy: stays in heap)")
        guard = 0
        while guard < 60:
            guard += 1
            before = em.pq.lazy_discard_count
            nxt = em.pq.peek()                      # peek() drops cancelled events sitting at the top
            if em.pq.lazy_discard_count > before:
                snap("discard", "cancelled event reached the top - discarded")
            if nxt is None:
                break
            processed, _ = em.process_due_events(nxt.trigger_time)
            for ev in processed:
                tag = "expiry" if ev.payload.get("is_expiry") else "event"
                done.append(f"{ev.trigger_time:6.1f}s  P{ev.priority}  {ev.event_type.value}{'  (end)' if tag == 'expiry' else ''}")
            mid = em.pq.lazy_discard_count
            snap("pop", f"pop {len(processed)} due at {nxt.trigger_time:.1f}s" + (" (+ expiry pushed)" if any(
                not ev.payload.get('is_expiry') and ev.duration > 0 for ev in processed) else ""))
            if em.pq.lazy_discard_count > before and mid > before:
                snap("discard", "cancelled event reached the top - discarded (lazy deletion)")
        self.extra = {"pq": em.pq}
        self.recorded_steps = steps

    def _draw_heap(self, x0, y0, x1, y1):
        cv, u = self.canvas, self.u
        self.card("heapbg", x0, y0, x1 - x0, y1 - y0, alpha=175)
        st = self.recorded_steps[self.current_step_index]
        self.text(x0 + 24 * u, y0 + 26 * u, st["note"].upper(), 14, C.GOLD, COND, italic=True, anchor="w")
        heap = st["heap"]
        tw = (x1 - x0) * 0.66
        levels = max(1, len(heap).bit_length())
        lh = (y1 - y0 - 120 * u) / max(1, levels)
        pos = {}
        for i in range(len(heap)):
            lv = (i + 1).bit_length() - 1
            first = 2 ** lv - 1
            n_lv = 2 ** lv
            x = x0 + 20 * u + (i - first + 0.5) * (tw - 40 * u) / n_lv
            y = y0 + 80 * u + lv * lh
            pos[i] = (x, y)
        for i in range(1, len(heap)):
            px_, py_ = pos[(i - 1) // 2]
            cv.create_line(px_, py_, *pos[i], fill="#2a3a58", width=2)
        r = min(26 * u, (tw / max(1, 2 ** (levels - 1))) * 0.45)
        for i, (t, pr, seq, typ, canc, exp) in enumerate(heap):
            x, y = pos[i]
            fill = "#5c1a22" if canc else ("#0f3a26" if exp else "#102847")
            cv.create_oval(x - r, y - r, x + r, y + r, fill=fill, outline=C.GOLD if i == 0 else "#3d8bff", width=2)
            self.text(x, y - r * 0.25, f"{t:.0f}", 11, C.WHITE, COND)
            self.text(x, y + r * 0.35, f"P{pr}·{seq}", 8, C.MUTED, SEMI)
        self.text(x0 + 24 * u, y1 - 22 * u, "node: trigger time  ·  P priority · insertion seq     red = cancelled   green = expiry",
                  10, C.MUTED, SEMI, anchor="w")
        lx = x0 + tw + 10 * u
        self.text(lx, y0 + 60 * u, "PROCESSED ORDER", 13, C.GOLD, COND, italic=True, anchor="w")
        for j, line in enumerate(st["done"][-18:]):
            self.text(lx, y0 + 88 * u + j * 22 * u, line, 10, C.TEXT, REG, anchor="w")

    # ------------------------------------------------------------------ refuel DP
    def _build_refuel(self):
        g = self.graph
        racer = Racer(id=1, name="P", is_human=True, strategy_type=StrategyType.HUMAN,
                      current_vertex=g.get_start_vertex().id, fuel=100.0)
        plan = StrategyAdvisor.plan_pits(g, racer, CostModel(CostPreset.BALANCED), 3)
        res = RefuelDP.solve(plan.stops, 100, record_table=True)
        path, f = [], 100
        buys = {d.stop_index: d.fuel_purchased for d in res.decisions}
        for j, stp in enumerate(plan.stops):
            path.append((j, f))
            f = f + int(buys.get(j, 0)) - int(round(stp.fuel_to_next))
        self.extra = {"stops": plan.stops, "res": res, "path": path, "buys": buys}
        m = len(plan.stops)
        self.recorded_steps = [{"action": "row", "filled": k} for k in range(m + 1)]

    def _draw_refuel(self, x0, y0, x1, y1):
        cv, u = self.canvas, self.u
        self.card("refbg", x0, y0, x1 - x0, y1 - y0, alpha=175)
        stops, res = self.extra["stops"], self.extra["res"]
        table = res.dp_table or []
        m = len(stops)
        filled = self.recorded_steps[self.current_step_index]["filled"]
        self.text(x0 + 24 * u, y0 + 26 * u, "dp[stop][fuel] = least stop time still needed (filled from the finish backwards)",
                  12, C.MUTED, SEMI, anchor="w")
        cols = list(range(0, 101, 5))
        left = x0 + 210 * u
        cwid = (x1 - left - 20 * u) / len(cols)
        rh = min(40 * u, (y1 - y0 - 110 * u) / max(1, m))
        for ci, fv in enumerate(cols):
            self.text(left + ci * cwid + cwid / 2, y0 + 56 * u, str(fv), 9, C.MUTED, SEMI)
        path = {(j, fv) for j, fv in self.extra["path"]}
        show_path = filled >= m
        for j, stp in enumerate(stops):
            ry = y0 + 70 * u + j * rh
            name = stp.name.replace("Current position", "Start")
            self.text(x0 + 24 * u, ry + rh / 2, name[:24], 10, C.AMBER if stp.is_station else C.WHITE, SEMI, anchor="w")
            row_done = j >= m - filled
            for ci, fv in enumerate(cols):
                bx = left + ci * cwid
                val = table[j][fv] if (row_done and j < len(table)) else None
                on_path = show_path and any(pj == j and abs(pf - fv) < 2.5 for pj, pf in path)
                if val is None:
                    col = "#0e1a2e"
                elif val == float("inf"):
                    col = "#2a1015"
                else:
                    col = "#0f2a4a" if val == 0 else "#18406e"
                cv.create_rectangle(bx + 1, ry + 1, bx + cwid - 1, ry + rh - 1, fill=col,
                                    outline=C.GOLD if on_path else "#1b2a44", width=2 if on_path else 1)
                if val is not None and val != float("inf") and cwid > 22 * u:
                    self.text(bx + cwid / 2, ry + rh / 2, f"{val:.0f}", 8, C.WHITE, REG)

    def _step_forward(self):
        if self.current_step_index < len(self.recorded_steps) - 1:
            self.current_step_index += 1
            self._refresh()

    def _step_back(self):
        if self.current_step_index > 0:
            self.current_step_index -= 1
            self._refresh()

    def _step_end(self):
        if self.recorded_steps:
            self.current_step_index = len(self.recorded_steps) - 1
            self.is_auto_playing = False
            self._refresh()

    def _toggle_auto_play(self):
        if not self.recorded_steps:
            self._initialize_algorithm_trace()
        self.is_auto_playing = not self.is_auto_playing
        self._refresh()
        if self.is_auto_playing:
            self.after(SPEEDS[self.speed_idx], self._auto_play_loop)

    def _auto_play_loop(self):
        if not self.is_auto_playing:
            return
        if self.current_step_index < len(self.recorded_steps) - 1:
            self.current_step_index += 1
            if self.current_step_index == len(self.recorded_steps) - 1:
                self.is_auto_playing = False
            self._refresh()
            if self.is_auto_playing:
                self.after(SPEEDS[self.speed_idx], self._auto_play_loop)
        else:
            self.is_auto_playing = False
            self._refresh()

    # ------------------------------------------------------------------
    def _replay(self):
        """Visual state after steps 0..current: done (settled/visited), frontier, current, active edge."""
        done: List[int] = []
        frontier: Set[int] = set()
        current, edge, edge_from = None, None, None
        info: Dict[str, Any] = {}
        for st in self.recorded_steps[: self.current_step_index + 1]:
            a = st.get("action")
            if a in ("settle", "expand", "visit", "start"):
                current = st.get("current")
                if current is not None and current not in done:
                    done.append(current)
                frontier.discard(current)
                edge = None
            elif a in ("relax", "discover", "push"):
                edge, edge_from = st.get("edge_id"), st.get("from")
                if st.get("to") not in done:
                    frontier.add(st.get("to"))
            info = st
        return done, frontier, current, edge, edge_from, info

    def _draw_trace(self):
        cv, m, u = self.canvas, self.map, self.u
        if self.algo == "mst":
            visible = self.recorded_steps[: self.current_step_index + 1]
            last_accept = max((i for i, st in enumerate(visible) if st.get("action") == "accept"), default=-1)
            for i, st in enumerate(visible):
                e = st.get("edge")
                if e is None:
                    continue
                pts = m.edge_points(e.id)
                if st.get("action") == "reject":
                    cv.create_line(*pts, fill="#06101f", width=max(4, int(8 * u)), capstyle="round")
                    cv.create_line(*pts, fill=C.RED, width=max(2, int(4 * u)), dash=(6, 4), capstyle="round")
                else:
                    cv.create_line(*pts, fill="#06101f", width=max(5, int(9 * u)), capstyle="round")
                    cv.create_line(*pts, fill=C.GOLD if i == last_accept else C.GREEN,
                                   width=max(3, int(5 * u)), capstyle="round")
            m.draw_nodes(cv, u, small=True, labels=False)
            lx, ly = m.rect[0] + 18 * u, m.rect[3] - 22 * u
            for col, lab in ((C.GREEN, "TREE"), (C.GOLD, "LAST ACCEPT"), (C.RED, "CYCLE REJECT")):
                cv.create_oval(lx, ly - 6 * u, lx + 12 * u, ly + 6 * u, fill=col, outline="")
                self.text(lx + 18 * u, ly, lab, 10, C.WHITE, SEMI, anchor="w")
                lx += 120 * u
            return
        done, frontier, current, edge, efrom, _ = self._replay()
        marks = {v: "#2fd27a" for v in done}
        marks.update({v: "#f5a524" for v in frontier})
        if current is not None:
            marks[current] = "#ffffff"
        last = self.current_step_index >= len(self.recorded_steps) - 1
        if last and self.result is not None and getattr(self.result, "found", False):
            m.draw_route(cv, self.result.path, C.GOLD, 7 * u + 2)
        if edge is not None and self.graph.get_edge(edge):
            pts = m.edge_points(edge, efrom)
            cv.create_line(*pts, fill=C.CYAN, width=max(4, int(7 * u)), capstyle="round")
        m.draw_nodes(cv, u, marks, self.start, self.target, labels=True)
        # legend
        lx, ly = m.rect[0] + 18 * u, m.rect[3] - 22 * u
        for col, lab in (("#2fd27a", "VISITED"), ("#f5a524", "FRONTIER"), ("#ffffff", "CURRENT"), (C.CYAN, "EDGE"), (C.GOLD, "PATH")):
            cv.create_oval(lx, ly - 6 * u, lx + 12 * u, ly + 6 * u, fill=col, outline="")
            self.text(lx + 18 * u, ly, lab, 10, C.WHITE, SEMI, anchor="w")
            lx += 100 * u

    def _state_lines(self):
        if not self.recorded_steps:
            return [("", "choose an algorithm")]
        if self.algo == "mst":
            visible = self.recorded_steps[: self.current_step_index + 1]
            accepted = [st for st in visible if st.get("action") == "accept"]
            st = visible[-1]
            e = st["edge"]
            common = [("LENGTH", f"{e.distance:.0f}"),
                      ("TREE EDGES", f"{len(accepted)} / {self.graph.num_vertices - 1}"),
                      ("TREE WEIGHT", f"{sum(x['edge'].distance for x in accepted):.0f}"),
                      ("FINAL WEIGHT", f"{self.result.total_weight:.0f}"),
                      ("METHOD", "Kruskal + union-find")]
            if st.get("action") == "reject":
                return [("REJECTED EDGE", e.id), ("REASON", "would form a cycle")] + common
            return [("ACCEPTED EDGE", e.id)] + common
        if self.algo == "sorts":
            st = self.recorded_steps[self.current_step_index]
            r = self.extra["result"]
            return [("ALGORITHM", {"merge": "Merge Sort", "quick": "Quick Sort (3-way)", "heapsort": "Heap Sort"}[self.sort_kind]),
                    ("ACTION", st["action"].upper()), ("COMPARISONS", f"{st['comparisons']} / {r.comparisons}"),
                    ("ENTRIES", str(len(st["order"]))), ("COMPARATOR", "pts > wins > pos sum > lap > ID")]
        if self.algo == "heap":
            st = self.recorded_steps[self.current_step_index]
            pq = self.extra["pq"]
            return [("ACTION", st["action"].upper()), ("HEAP SIZE", str(len(st["heap"]))),
                    ("PROCESSED", str(len(st["done"]))), ("KEY", "(time, priority, sequence)"),
                    ("TOTAL PUSHES", str(pq.push_count)), ("LAZY DISCARDS", str(pq.lazy_discard_count))]
        if self.algo == "refuel":
            res = self.extra["res"]
            filled = self.recorded_steps[self.current_step_index]["filled"]
            lines = [("ROWS FILLED", f"{filled} / {len(self.extra['stops'])}"), ("RACE", "3 laps, tank 100, max 40 per stop"),
                     ("DP STATES", str(res.dp_state_count))]
            if filled >= len(self.extra["stops"]):
                buys = [f"+{d.fuel_purchased:.0f}" for d in res.decisions if d.fuel_purchased > 0]
                lines += [("PLAN", "  ".join(buys) or "no stop"), ("STOP TIME", f"{res.total_stop_time:.1f} s"),
                          ("FEASIBLE", "YES" if res.is_feasible else "NO")]
            return lines
        if self.algo == "knap":
            k = self.knap
            row = self.recorded_steps[self.current_step_index]["row"]
            lines = [("ITEMS FILLED", f"{row} / {len(k['items'])}"), ("BUDGET", f"{k['budget']} s detour")]
            if row == len(k["items"]):
                lines += [("DP PICKS", ", ".join(i.id for i in k["dp"].selected_items) or "-"),
                          ("DP TIME SAVED", f"{k['dp'].total_benefit:.1f} s"),
                          ("GREEDY PICKS", ", ".join(i.id for i in k["greedy"].selected_items) or "-"),
                          ("GREEDY SAVED", f"{k['greedy'].total_benefit:.1f} s"), ("DP STATES", str(k["dp"].dp_state_count))]
            return lines
        done, frontier, current, edge, efrom, info = self._replay()
        r = self.result
        lines = [("ACTION", str(info.get("action", "")).upper()), ("CURRENT", self._node_name(current) if current else "-"),
                 ("VISITED", str(len(done))), ("FRONTIER", str(len(frontier)))]
        if "pq_size" in info:
            lines.append(("HEAP SIZE", str(info["pq_size"])))
        if "queue" in info:
            lines.append(("QUEUE", str(len(info["queue"]))))
        if "new_cost" in info:
            lines.append(("NEW COST", f"{info['new_cost']:.3f}"))
        if "f_score" in info:
            lines.append(("f = g + h", f"{info['f_score']:.2f} = {info.get('g_score', 0):.2f} + {info.get('h_score', 0):.2f}"))
        if self.current_step_index >= len(self.recorded_steps) - 1 and getattr(r, "found", False):
            lines += [("PATH", f"{len(r.path) - 1} roads"), ("EXPANDED", str(r.expanded_vertices))]
        return lines

    def _draw_knapsack(self, x0, y0, x1, y1):
        cv, u, k = self.canvas, self.u, self.knap
        if k is None:
            return
        self.card("tbl", x0, y0, x1 - x0, y1 - y0, alpha=175)
        items, B = k["items"], k["budget"]
        row_filled = self.recorded_steps[self.current_step_index]["row"]
        table = k["dp"].dp_table or []
        self.text(x0 + 24 * u, y0 + 30 * u, "dp[i][b] = best seconds saved using the first i pickups within b seconds of detour", 12, C.MUTED, SEMI, anchor="w")
        top = y0 + 64 * u
        left = x0 + 170 * u
        cwid = (x1 - left - 24 * u) / (B + 1)
        rh = min(54 * u, (y1 - top - 150 * u) / (len(items) + 2))
        for b in range(B + 1):
            if b % 2 == 0 or cwid > 22 * u:
                self.text(left + b * cwid + cwid / 2, top, str(b), 9, C.MUTED, SEMI)
        for i in range(len(items) + 1):
            yy = top + 18 * u + i * rh
            it_ = items[i - 1] if i else None
            lab = "no pickups" if i == 0 else f"{it_.id}{' demo' if it_.id.startswith('X') else ''}  ({it_.cost}s, {it_.benefit:.1f}s)"
            self.text(x0 + 24 * u, yy + rh / 2, lab, 11, C.WHITE if i <= row_filled else C.DIM, SEMI, anchor="w")
            for b in range(B + 1):
                filled = i <= row_filled and i < len(table) and b < len(table[i])
                val = table[i][b] if filled else None
                bx = left + b * cwid
                col = "#0e1a2e" if not filled else ("#123a6b" if i == row_filled else "#0f2a4a")
                cv.create_rectangle(bx + 1, yy + 1, bx + cwid - 1, yy + rh - 1, fill=col, outline="#1b2a44")
                if filled and cwid > 18 * u:
                    self.text(bx + cwid / 2, yy + rh / 2, f"{val:.0f}" if val is not None else "", 9, C.WHITE, REG)
        # items as nitro bottles: lit = chosen by DP
        if row_filled == len(items):
            dp_ids = {it.id for it in k["dp"].selected_items}
            gr_ids = {it.id for it in k["greedy"].selected_items}
            by = y1 - 80 * u
            for j, it in enumerate(items):
                bx = x0 + 60 * u + j * 150 * u
                img = scaled("item_nitro", height=int(62 * u)) if it.id in dp_ids else dimmed("item_nitro", int(42 * u))
                cv.create_image(bx, by, image=self.photo(f"kb{j}", img))
                self.text(bx + 30 * u, by - 12 * u, it.id, 14, C.WHITE, COND, italic=True, anchor="w")
                tag = ("DP" if it.id in dp_ids else "") + (" GREEDY" if it.id in gr_ids else "")
                self.text(bx + 30 * u, by + 10 * u, tag.strip() or "-", 11, C.GREEN if it.id in dp_ids else C.DIM, SEMI, anchor="w")

    def on_escape(self):
        self.is_auto_playing = False
        self.app.show_screen("menu")
