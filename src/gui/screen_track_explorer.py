"""
Track Explorer / Route Planner (Section 2.1 screen 2, Act 1 & 2)
The finished circuit with its graph on top. Click a node = start (A), right-click = target (B).
Shift-click a road = block/unblock it, then the current action runs again.
BFS / DFS / Dijkstra / A* run on the same graph objects the race uses.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

from src.gui.championship.base import CanvasScreen, glass
from src.gui.championship.map_view import TrackMap
from src.gui.championship.style import C, COND, SEMI, REG
from src.models.cost_model import CostModel, CostPreset
from src.models.graph import EdgeStatus
from src.tracks.track_builder import TrackBuilder
from src.algorithms.bfs import BreadthFirstSearch
from src.algorithms.dfs import DepthFirstSearch
from src.algorithms.dijkstra import Dijkstra
from src.algorithms.a_star import AStar
from src.algorithms.route_planner import RoutePlanner
from src.algorithms.track_generator import TrackGenerator
from src.tracks.track_validator import TrackValidator, TrackValidationError
from src.gui.championship import plates
import random

CIRCUITS = [(1, "MONZA"), (2, "ALPINE"), (3, "CITY"), (4, "GENERATE")]
GEN_ACTIONS = [("gen", "SUMMARY"), ("mst", "MST"), ("rejected", "REJECTED"), ("race", "RACE IT")]
ACTIONS = [
    ("dijkstra", "DIJKSTRA"), ("astar", "A*"), ("bfs", "BFS"),
    ("lap", "FULL LAP"), ("compare", "COMPARE"), ("alts", "ALT ROUTES"),
    ("reach", "REACHABLE"), ("cycles", "CYCLES"), ("dead", "DEAD ENDS"),
]
ROUTE_COLORS = {"dijkstra": "#38e07f", "astar": "#7fd4ff", "bfs": "#ffb020", "lap": "#7fd4ff"}
ALT_COLORS = ["#7fd4ff", "#ffb020", "#ff4d5e", "#b06cff", "#38e07f"]


class TrackExplorerScreen(CanvasScreen):
    BACKDROP = "bg_pitwall"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.circuit = 1
        self.preset = CostPreset.BALANCED
        self.highlighted_path: List[int] = []
        self.routes: List[Tuple[List[int], str, float, object]] = []   # (path, colour, width, dash)
        self.marks: Dict[int, str] = {}
        self.metrics: List[Tuple[str, str]] = []
        self.title_text = "PICK A ROUTE"
        self.active: Optional[str] = None
        self.gen: Optional[TrackGenerator] = None
        self.gen_seed: Optional[int] = None
        self._block_restore: Dict[str, EdgeStatus] = {}
        self._load(1)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.map: Optional[TrackMap] = None

    # ------------------------------------------------------------------
    def _load(self, idx: int):
        self.circuit = idx
        self.graph = TrackBuilder.build_by_index(idx)
        self.start = self.graph.get_start_vertex().id
        self.target = self.graph.get_finish_vertex().id
        self._block_restore = {}
        self._clear()

    def _clear(self):
        self.highlighted_path, self.routes, self.marks, self.metrics = [], [], {}, []
        self.title_text, self.active = "PICK A ROUTE", None

    def _refresh(self):
        if self.winfo_ismapped():
            self.rebuild()

    # ------------------------------------------------------------------
    def build(self, w: int, h: int):
        u = self.u
        cv = self.canvas
        title = ("GENERATED CIRCUIT" if self.circuit == 4 else TrackBuilder.CIRCUIT_NAMES[self.circuit - 1].split(" - ")[1].upper())
        self.header(w, "TRACK EXPLORER", title)
        px0, py0 = 56 * u, 150 * u
        pw = 400 * u
        # ---- map
        mx0, my0, mx1, my1 = px0 + pw + 24 * u, 40 * u, w - 40 * u, h - 40 * u
        self.map = TrackMap(self.graph, self.circuit, (mx0, my0, mx1, my1))
        self.map.draw_base(cv)
        for edge in self.graph.edges.values():
            if edge.status == EdgeStatus.BLOCKED:
                pts = self.map.edge_points(edge.id)
                if len(pts) >= 4:
                    cv.create_line(*pts, fill=C.RED, width=max(3, int(5 * u)),
                                   dash=(6, 4), capstyle="round")
        for path, col, width, dash in self.routes:
            self.map.draw_route(cv, path, col, width * u + 2, dash)
        self.map.draw_nodes(cv, u, self.marks, self.start, self.target)
        self.text(mx0 + 14 * u, my1 - 12 * u, "SHIFT+CLICK A ROAD TO BLOCK / UNBLOCK",
                  10, C.MUTED, SEMI, anchor="w")
        if self.active == "rejected":
            self._draw_rejected(mx0, my0, mx1, my1)
        # ---- controls
        y = py0
        cw = (pw - 2 * 8 * u) / 3
        c4 = (pw - 3 * 6 * u) / 4
        for i, (idx, name) in enumerate(CIRCUITS):
            self.add_button(f"c{idx}", px0 + i * (c4 + 6 * u), y, c4, 40 * u, name, (lambda ii=idx: self._pick_circuit(ii)),
                            style="primary" if idx == self.circuit else "dark", size=12)
        y += 54 * u
        self.card("ab", px0, y, pw, 54 * u, alpha=160)
        self.text(px0 + 18 * u, y + 27 * u, f"A  {self._node_name(self.start)}", 17, C.GREEN, COND, italic=True, anchor="w")
        self.text(px0 + pw / 2 + 8 * u, y + 27 * u, f"B  {self._node_name(self.target)}", 17, C.RED, COND, italic=True, anchor="w")
        y += 64 * u
        pw4 = (pw - 3 * 6 * u) / 4
        for i, p in enumerate(CostPreset):
            self.add_button(f"p{i}", px0 + i * (pw4 + 6 * u), y, pw4, 34 * u, p.value.upper(), (lambda pp=p: self._pick_preset(pp)),
                            style="primary" if p == self.preset else "dark", size=11)
        y += 46 * u
        for i, (key, label) in enumerate(ACTIONS):
            self.add_button(f"a_{key}", px0 + (i % 3) * (cw + 8 * u), y + (i // 3) * 46 * u, cw, 40 * u, label,
                            (lambda kk=key: self._run(kk)), style="primary" if key == self.active else "dark", size=13)
        y += 3 * 46 * u
        if self.circuit == 4:
            for i, (key, label) in enumerate(GEN_ACTIONS):
                self.add_button(f"g_{key}", px0 + i * (c4 + 6 * u), y, c4, 40 * u, label, (lambda kk=key: self._run(kk)),
                                style="primary" if key == self.active else "dark", size=12)
            y += 46 * u
        y += 8 * u
        mh = h - y - 40 * u
        self.card("metrics", px0, y, pw, mh, alpha=170)
        self.text(px0 + 18 * u, y + 24 * u, self.title_text, 17, C.GOLD, COND, italic=True, anchor="w")
        ly = y + 54 * u
        for lab, val in self.metrics:
            if ly > y + mh - 14 * u:
                break
            self.text(px0 + 18 * u, ly, lab, 11, C.MUTED, SEMI, anchor="w")
            self.text(px0 + pw - 18 * u, ly, val, 13, C.WHITE, REG, anchor="e", width=int(pw * 0.62))
            ly += 26 * u
        self.add_button("back", 56 * u, 40 * u, 150 * u, 44 * u, "BACK", self.on_escape, style="dark", size=14)

    def header(self, w, kicker, title):
        u = self.u
        self.text(226 * u, 52 * u, kicker, 13, C.GOLD, SEMI, anchor="w")
        self.text(224 * u, 86 * u, title, 36, C.WHITE, COND, italic=True, anchor="w")

    # ------------------------------------------------------------------
    def _node_name(self, vid: int) -> str:
        v = self.graph.get_vertex(vid)
        if v is None:
            return "-"
        t = v.type.value
        if t == "Checkpoint":
            return f"CP{v.checkpoint_order}"
        return {"Start": "START", "Finish": "FINISH", "FuelStation": f"FUEL {vid}", "NitroPickup": f"NITRO {vid}",
                "DeadEnd": f"DEAD END {vid}"}.get(t, f"NODE {vid}")

    def _pick_circuit(self, idx: int):
        if idx == 4:
            self._generate()
            return
        self._load(idx)
        self._refresh()

    def _generate(self):
        """Runs the procedural generator (Kruskal MST + backtracking + validator) with a fresh seed."""
        w, h = self._size if self._size[0] > 10 else (1280, 800)
        self.canvas.create_rectangle(0, 0, w, h, fill="#05080f", stipple="gray50", outline="")
        self.text(w / 2, h / 2, "GENERATING CIRCUIT...", 30, C.WHITE, COND, italic=True)
        self.canvas.update_idletasks()
        self.gen_seed = random.randrange(1, 10 ** 6)
        self.gen = TrackGenerator(self.gen_seed)
        graph, _ = self.gen.generate_procedural_track()
        TrackBuilder.register_generated(graph, self.gen_seed)
        plates.get_plate(4)
        self._load(4)
        self._run("gen")

    def _pick_preset(self, p: CostPreset):
        self.preset = p
        if self.active in ("dijkstra", "astar", "lap", "compare"):
            self._run(self.active)
        else:
            self._refresh()

    def _on_click(self, event):
        if (event.state & 0x0001) and self.map is not None:
            edge = self.map.nearest_edge(event.x, event.y, 14 * self.u)
            if edge is not None:
                self._toggle_edge_block(edge)
                return
        b = self._hit(event.x, event.y)
        if b:
            b["cmd"]()
            return
        if self.map is not None:
            n = self.map.nearest_node(event.x, event.y, 30 * self.u)
            if n is not None:
                self.start = n
                self._rerun()

    def _on_right_click(self, event):
        if self.map is not None:
            n = self.map.nearest_node(event.x, event.y, 30 * self.u)
            if n is not None:
                self.target = n
                self._rerun()

    def _toggle_edge_block(self, edge):
        if edge.status == EdgeStatus.BLOCKED:
            self.graph.set_edge_status(edge.id, self._block_restore.pop(edge.id, EdgeStatus.OPEN))
        else:
            self._block_restore[edge.id] = edge.status
            self.graph.set_edge_status(edge.id, EdgeStatus.BLOCKED)
        self._rerun()

    def _rerun(self):
        if self.active in ("dijkstra", "astar", "bfs", "compare", "alts", "reach",
                           "lap", "cycles", "dead"):
            self._run(self.active)
        else:
            self._clear()
            self._refresh()

    # ------------------------------------------------------------------
    def _run(self, key: str):
        self.active = key
        self.routes, self.marks, self.metrics = [], {}, []
        if key in ("gen", "mst", "rejected", "race"):
            self._run_generated(key)
            return
        g, s, t = self.graph, self.start, self.target
        cm = CostModel(self.preset)
        if key in ("dijkstra", "astar", "bfs"):
            res = {"dijkstra": lambda: Dijkstra.find_path(g, s, t, cost_model=cm),
                   "astar": lambda: AStar.find_path(g, s, t, cost_model=cm),
                   "bfs": lambda: BreadthFirstSearch.find_path(g, s, t)}[key]()
            self.title_text = {"dijkstra": "DIJKSTRA", "astar": "A* SEARCH", "bfs": "BFS - FEWEST ROADS"}[key]
            if res.found:
                self.highlighted_path = res.path
                self.routes = [(res.path, ROUTE_COLORS[key], 5, None)]
                self.metrics = [("ROADS", str(res.edge_count)), ("DISTANCE", f"{res.total_distance:.0f} m"),
                                ("TIME", f"{res.total_time:.1f} s"), ("FUEL", f"{res.total_fuel:.1f}")]
                if key != "bfs":
                    self.metrics.insert(0, ("COST", f"{res.total_cost:.3f}"))
                self.metrics += [("EXPANDED", str(res.expanded_vertices)), ("EDGES CHECKED", str(res.relaxed_edges)),
                                 ("RUNTIME", f"{res.execution_time_ms:.2f} ms")]
            else:
                self.highlighted_path = []
                self.metrics = [("RESULT", "UNREACHABLE")]
        elif key == "lap":
            plan = RoutePlanner.plan_checkpoint_route(g, g.get_start_vertex().id, 1, cost_model=cm)
            self.title_text = "FULL LAP - ALL CHECKPOINTS"
            if plan.is_valid:
                self.highlighted_path = plan.full_path
                self.routes = [(plan.full_path, ROUTE_COLORS["lap"], 5, None)]
                self.metrics = [("CHECKPOINTS", f"{len(g.get_checkpoints())} in order"), ("ROADS", str(len(plan.full_edges))),
                                ("SHORTCUTS", str(sum(1 for e in plan.full_edges if e.is_shortcut))),
                                ("DISTANCE", f"{plan.total_distance:.0f} m"), ("LAP TIME", f"{plan.total_time:.1f} s"),
                                ("FUEL / LAP", f"{plan.total_fuel:.1f}"), ("COST", f"{plan.total_cost:.3f}")]
        elif key == "compare":
            self.title_text = "DIJKSTRA vs A* vs BFS"
            d = Dijkstra.find_path(g, s, t, cost_model=cm)
            a = AStar.find_path(g, s, t, cost_model=cm)
            b = BreadthFirstSearch.find_path(g, s, t)
            if b.found:
                self.routes.append((b.path, ROUTE_COLORS["bfs"], 4, (8, 6)))
            if d.found:
                self.routes.append((d.path, ROUTE_COLORS["dijkstra"], 7, None))
                self.routes.append((a.path, ROUTE_COLORS["astar"], 3, None))
                self.highlighted_path = d.path
                self.metrics = [("DIJKSTRA COST", f"{d.total_cost:.3f}  ·  {d.expanded_vertices} exp"),
                                ("A* COST", f"{a.total_cost:.3f}  ·  {a.expanded_vertices} exp"),
                                ("SAME OPTIMUM", "YES" if abs(d.total_cost - a.total_cost) < 1e-6 else "NO"),
                                ("BFS", f"{b.edge_count} roads  ·  {b.total_distance:.0f} m"),
                                ("DIJKSTRA", f"{d.edge_count} roads  ·  {d.total_distance:.0f} m"),
                                ("HEAP OPS D / A*", f"{d.heap_operations} / {a.heap_operations}")]
            else:
                self.metrics = [("RESULT", "UNREACHABLE")]
        elif key == "alts":
            self.title_text = "ALTERNATIVE ROUTES (DFS)"
            # Pass the Dijkstra main route so it is excluded from the alternative list.
            main_res = Dijkstra.find_path(g, s, t, cost_model=cm)
            main_path = main_res.path if main_res.found else None
            alts = DepthFirstSearch.find_alternative_paths(g, s, t, main_path=main_path, max_paths=5)
            for i, p in enumerate(alts):
                self.routes.append((p.path, ALT_COLORS[i % 5], 6 - i, None if i == 0 else (6, 4)))
                self.metrics.append((f"ROUTE {i + 1}", f"{p.edge_count} roads  ·  {p.total_distance:.0f} m"))
            self.highlighted_path = alts[0].path if alts else []
            if not alts:
                self.metrics = [("RESULT", "NO ROUTE")]
            self.metrics.append(("LIMIT", "5 routes (bounded DFS)"))
        elif key == "reach":
            self.title_text = "REACHABLE FROM A (BFS)"
            r = BreadthFirstSearch.explore_reachability(g, s)
            for v in r["reachable_nodes"]:
                self.marks[v] = C.GREEN
            for cp in r["unreachable_checkpoints"]:
                cid = cp if isinstance(cp, int) else getattr(cp, "id", cp)
                self.marks[cid] = C.RED
            self.highlighted_path = list(r["reachable_nodes"])
            self.metrics = [("REACHABLE", f"{r['total_reachable']} / {g.num_vertices} nodes"),
                            ("TARGET B", "REACHABLE" if self.target in r["reachable_nodes"] else "UNREACHABLE"),
                            ("CHECKPOINTS", "ALL REACHABLE" if r["all_checkpoints_reachable"] else "SOME UNREACHABLE"),
                            ("UNREACHABLE CPs", str(len(r["unreachable_checkpoints"])))]
        elif key == "cycles":
            self.title_text = "CYCLES & COMPONENTS (DFS)"
            c = DepthFirstSearch.detect_cycles(g)
            comps = DepthFirstSearch.find_connected_components(g)
            if c["has_cycle"]:
                self.highlighted_path = c["cycle_nodes"]
                self.routes = [(c["cycle_nodes"], C.RED, 6, None)]
            self.metrics = [("CYCLE FOUND", "YES" if c["has_cycle"] else "NO"),
                            ("CYCLE", " > ".join(self._node_name(v) for v in c["cycle_nodes"][:6])),
                            ("COMPONENTS", str(len(comps)))]
        elif key == "dead":
            self.title_text = "DEAD ENDS (DFS)"
            de = DepthFirstSearch.find_dead_ends(g, finish_id=g.get_finish_vertex().id)
            for v in de:
                self.marks[v] = C.RED
            self.highlighted_path = de
            self.metrics = [("DEAD ENDS", ", ".join(self._node_name(v) for v in de) or "NONE"),
                            ("MEANING", "no way to the finish without reversing")]
        self._append_graph_metrics()
        self._refresh()

    def _append_graph_metrics(self):
        blocked = sum(1 for e in self.graph.edges.values() if e.status == EdgeStatus.BLOCKED)
        components = len(DepthFirstSearch.find_connected_components(self.graph))
        if not any(k == "BLOCKED ROADS" for k, _ in self.metrics):
            self.metrics.append(("BLOCKED ROADS", str(blocked)))
        if not any(k == "COMPONENTS" for k, _ in self.metrics):
            self.metrics.append(("COMPONENTS", str(components)))

    def _run_generated(self, key: str):
        g, gen = self.graph, self.gen
        att = gen.attempts if gen else []
        acc = att[-1] if att else None
        if key == "gen":
            self.title_text = "GENERATED CIRCUIT"
            rej = [a for a in att if not a.accepted]
            self.metrics = [("SEED", str(self.gen_seed)), ("ATTEMPTS", f"{len(att)}  ({len(rej)} rejected)"),
                            ("VERTICES / ROADS", f"{g.num_vertices} / {g.num_edges}"),
                            ("MST WEIGHT", f"{acc.stats.get('mst_weight', 0):.0f}" if acc else "-"),
                            ("BACKTRACKING", f"{acc.stats.get('explored', 0):.0f} states, {acc.stats.get('pruned', 0):.0f} pruned" if acc else "-"),
                            ("VALIDATOR", "PASSED")]
            try:
                r = TrackValidator.validate_track(g)
                self.metrics += [("ALT ROUTES", str(r["alternative_routes"])), ("3-LAP FUEL NEED", f"{r['fuel_needed']:.0f}")]
            except TrackValidationError as err:
                self.metrics[-1] = ("VALIDATOR", str(err)[:60])
        elif key == "mst":
            self.title_text = "KRUSKAL MST BACKBONE"
            pairs = acc.mst_pairs if acc else []
            for a, b in pairs:
                self.routes.append(([a, b], C.GOLD, 6, None))
            self.metrics = [("MST ROADS", f"{len(pairs)}  (= V - 1 of candidate graph)"),
                            ("CANDIDATE ROADS", str(len(acc.candidate_pairs)) if acc else "-"),
                            ("MST WEIGHT", f"{acc.stats.get('mst_weight', 0):.0f}" if acc else "-"),
                            ("THEN ADDED", "outer ring (laps, cycles), 2 shortcuts, one-way lap edge")]
        elif key == "rejected":
            self.title_text = "REJECTED CANDIDATE"
            rej = [a for a in att if not a.accepted]
            if rej:
                a = rej[0]
                self.metrics = [("ATTEMPT", f"#{a.attempt}"), ("STAGE", a.stage), ("REASON", a.reason)]
            else:
                bad = self._stress_candidate()
                self.metrics = [("ALL ATTEMPTS", "passed first time"), ("STRESS TEST", "same layout, roads 2.2x thirstier"),
                                ("VALIDATOR SAYS", bad)]
        elif key == "race":
            self.app.start_quick_race(4)
            return
        self._refresh()

    def _stress_candidate(self) -> str:
        """An invalid variant of the accepted track, to show the validator rejecting a candidate."""
        bad = TrackBuilder.build_by_index(4)
        for e in bad.edges.values():
            e.fuel_cost *= 2.2
        try:
            TrackValidator.validate_track(bad)
            return "accepted (unexpected)"
        except TrackValidationError as err:
            return str(err).split("] ", 1)[-1]

    def _draw_rejected(self, x0, y0, x1, y1):
        """Wireframe of the first rejected candidate: candidate roads grey, MST gold."""
        rej = [a for a in (self.gen.attempts if self.gen else []) if not a.accepted]
        if not rej:
            return
        cv, u = self.canvas, self.u
        a = rej[0]
        cv.create_image(x0, y0, image=self.photo("rej_bg", glass(int(x1 - x0), int(y1 - y0), 225, 14)), anchor="nw")
        xs = [p[0] for p in a.positions.values()]
        ys = [p[1] for p in a.positions.values()]
        s = min((x1 - x0 - 120 * u) / max(1, max(xs) - min(xs)), (y1 - y0 - 200 * u) / max(1, max(ys) - min(ys)))
        ox = x0 + 60 * u - min(xs) * s
        oy = y0 + 120 * u - min(ys) * s

        def P(v):
            x, y = a.positions[v]
            return x * s + ox, y * s + oy
        for p, q in a.candidate_pairs:
            cv.create_line(*P(p), *P(q), fill="#3a4660", width=max(2, int(3 * u)))
        for p, q in a.mst_pairs:
            cv.create_line(*P(p), *P(q), fill=C.GOLD, width=max(2, int(4 * u)))
        for v in a.positions:
            x, y = P(v)
            cv.create_oval(x - 5 * u, y - 5 * u, x + 5 * u, y + 5 * u, fill=C.WHITE, outline="")
        self.text(x0 + 30 * u, y0 + 40 * u, f"ATTEMPT #{a.attempt} REJECTED  ·  {a.stage}", 20, C.RED, COND, italic=True, anchor="w")
        self.text(x0 + 30 * u, y0 + 74 * u, a.reason, 14, C.WHITE, SEMI, anchor="w", width=int(x1 - x0 - 60 * u))

    # API used by the tests / older callers
    def _run_dijkstra(self):
        self._run("dijkstra")

    def _run_astar(self):
        self._run("astar")

    def _run_bfs(self):
        self._run("bfs")

    def _run_full_lap_route(self):
        self._run("lap")

    def _run_dfs_cycles(self):
        self._run("cycles")

    def _run_dfs_deadends(self):
        self._run("dead")

    def on_escape(self):
        self.app.show_screen("menu")
