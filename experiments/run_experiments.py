"""
The five experimental studies of Section 7.

Method (applies to every experiment)
  * Same machine, same interpreter, same input instances for competing algorithms.
  * Each measurement: WARMUP untimed runs, then REPEATS timed runs; we report mean, median, std.
  * Only the algorithm call is timed (time.perf_counter around it). Building graphs / item lists /
    entry lists is done BEFORE timing, so timings EXCLUDE data-structure initialisation of the input.
  * No rendering, no file I/O inside timed regions.
  * Correctness checks are run separately from (after) the timed runs.
  * Every individual run is written to results/expN_raw.csv; aggregated rows to results/expN_summary.csv.

Run:  python experiments/run_experiments.py            (full,  a few minutes)
      python experiments/run_experiments.py --quick    (smaller sizes, for a smoke test)
"""

from __future__ import annotations
import argparse
import csv
import heapq
import json
import math
import os
import platform
import random
import statistics
import sys
import time
import zlib
from typing import Callable, Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.models.graph import Graph, Vertex, Edge, VertexType           # noqa: E402
from src.models.cost_model import CostModel, CostPreset                # noqa: E402
from src.models.records import ChampionshipEntry, Event, EventType     # noqa: E402
from src.algorithms.bfs import BreadthFirstSearch                      # noqa: E402
from src.algorithms.dfs import DepthFirstSearch                        # noqa: E402
from src.algorithms.dijkstra import Dijkstra                           # noqa: E402
from src.algorithms.a_star import AStar                                # noqa: E402
from src.algorithms.knapsack_dp import KnapsackDP, KnapsackItem        # noqa: E402
from src.algorithms.greedy_planner import GreedyPlanner                # noqa: E402
from src.algorithms.exhaustive_search import ExhaustiveSearch          # noqa: E402
from src.algorithms.merge_sort import MergeSort                        # noqa: E402
from src.algorithms.quick_sort import QuickSort                        # noqa: E402
from src.algorithms.heap_sort import HeapSort                          # noqa: E402
from src.algorithms.top_k import TopKRetriever                         # noqa: E402
from src.algorithms.comparator import ChampionshipComparator           # noqa: E402
from src.algorithms.track_generator import TrackGenerator              # noqa: E402
from src.simulation.event_heap import EventPriorityQueue               # noqa: E402
from src.tracks.track_builder import TrackBuilder                      # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "results")
WARMUP, REPEATS = 2, 7
SEED = 2026


# ============================================================================ helpers
def timed(fn: Callable[[], object]) -> List[float]:
    """WARMUP untimed calls, then REPEATS timed calls; returns run times in milliseconds."""
    for _ in range(WARMUP):
        fn()
    out = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def stats(xs: List[float]) -> Dict[str, float]:
    return {"mean_ms": statistics.fmean(xs), "median_ms": statistics.median(xs),
            "std_ms": statistics.stdev(xs) if len(xs) > 1 else 0.0, "min_ms": min(xs)}


def write_csv(name: str, rows: List[Dict]):
    if not rows:
        return
    path = os.path.join(OUT, name)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def geometric_graph(n: int, k: int, rng: random.Random, components: int = 1) -> Graph:
    """
    Random geometric road graph: n vertices in a 1000x1000 square, each joined to its k nearest
    neighbours (undirected), then a chain of nearest links guarantees connectivity per component.
    distance = euclidean * U(1.0, 1.3) (>= straight line, so the A* heuristic stays admissible).
    `components` > 1 places separate clusters with no roads between them.
    """
    g = Graph()
    pts = []
    for i in range(n):
        c = i % components
        ox = (c % 3) * 1400.0
        oy = (c // 3) * 1400.0
        pts.append((ox + rng.uniform(0, 1000), oy + rng.uniform(0, 1000)))
        g.add_vertex(Vertex(id=i, x=pts[-1][0], y=pts[-1][1], type=VertexType.INTERSECTION))
    seen = set()
    eid = 0

    def link(a, b):
        nonlocal eid
        key = (min(a, b), max(a, b))
        if a == b or key in seen:
            return
        seen.add(key)
        d = math.dist(pts[a], pts[b]) * rng.uniform(1.0, 1.3)
        diff = rng.choice((1, 1, 2, 3, 4))
        g.add_edge(Edge(id=f"e{eid}", from_node=a, to_node=b, distance=round(d + 0.05, 2),
                        base_time=round(d / rng.uniform(12, 24), 2), fuel_cost=round(d * 0.02, 3), difficulty=diff))
        eid += 1

    by_comp: Dict[int, List[int]] = {}
    for i in range(n):
        by_comp.setdefault(i % components, []).append(i)
    for members in by_comp.values():
        for a in members:
            near = sorted(members, key=lambda b: math.dist(pts[a], pts[b]))[1:k + 1]
            for b in near:
                link(a, b)
        order = sorted(members, key=lambda i: (pts[i][0], pts[i][1]))
        for a, b in zip(order, order[1:]):           # spanning chain -> connected component
            link(a, b)
    return g


def far_vertex(g: Graph, s: int) -> int:
    """Vertex reached last by a plain BFS (so path searches explore most of the graph)."""
    from collections import deque
    q, seen, last = deque([s]), {s}, s
    while q:
        u = q.popleft()
        last = u
        for v, _ in g.get_neighbors(u):
            if v not in seen:
                seen.add(v)
                q.append(v)
    return last


# ============================================================================ Experiment 1
def exp1(sizes):
    print("Experiment 1: BFS and DFS")
    rng = random.Random(SEED)
    raw, summary, checks = [], [], []
    for density, k in (("sparse", 2), ("dense", 8)):
        for n in sizes:
            g = geometric_graph(n, k, rng)
            V, E = g.num_vertices, g.num_edges
            s = 0
            t = far_vertex(g, s)
            for name, fn in (("BFS", lambda: BreadthFirstSearch.find_path(g, s, t)),
                             ("DFS", lambda: DepthFirstSearch.traverse(g, s))):
                ts = timed(fn)
                res = fn()
                for i, x in enumerate(ts):
                    raw.append({"experiment": 1, "algorithm": name, "density": density, "V": V, "E": E, "run": i, "time_ms": x})
                st = stats(ts)
                summary.append({"algorithm": name, "density": density, "V": V, "E": E, "V_plus_E": V + E, **st,
                                "visited_vertices": res.expanded_vertices, "examined_edges": res.relaxed_edges,
                                "us_per_V_plus_E": st["median_ms"] * 1000 / (V + E)})
            # correctness (separate from timing)
            bfs = BreadthFirstSearch.find_path(g, s, t)
            unit = Dijkstra.find_path(g, s, t, cost_fn=lambda e: 1.0)
            checks.append({"check": f"BFS min edge count {density} V={V}", "passed": bfs.edge_count == len(unit.edges),
                           "detail": f"BFS {bfs.edge_count} edges vs unit-weight Dijkstra {len(unit.edges)}"})
    # DFS cycle / component correctness on planted structures
    for comps in (1, 3, 5):
        g = geometric_graph(300, 3, rng, components=comps)
        found = len(DepthFirstSearch.find_connected_components(g))
        checks.append({"check": f"DFS components planted={comps}", "passed": found == comps, "detail": f"found {found}"})
    tree = Graph()
    for i in range(50):
        tree.add_vertex(Vertex(id=i, x=float(i), y=0.0, type=VertexType.INTERSECTION))
    for i in range(1, 50):
        tree.add_edge(Edge(id=f"t{i}", from_node=(i - 1) // 2, to_node=i, distance=1, base_time=1, fuel_cost=1, difficulty=1))
    checks.append({"check": "DFS no cycle in a tree", "passed": not DepthFirstSearch.detect_cycles(tree)["has_cycle"], "detail": "50-vertex binary tree"})
    g = geometric_graph(200, 3, rng)
    checks.append({"check": "DFS finds cycle in a road graph", "passed": DepthFirstSearch.detect_cycles(g)["has_cycle"], "detail": "200 vertices, k=3"})
    write_csv("exp1_raw.csv", raw)
    write_csv("exp1_summary.csv", summary)
    return summary, checks


# ============================================================================ Experiment 2
def exp2(sizes, pairs):
    print("Experiment 2: Dijkstra and A*")
    rng = random.Random(SEED + 1)
    raw, summary, checks = [], [], []
    instances = [(f"circuit{i}", TrackBuilder.build_by_index(i)) for i in (1, 2, 3)]
    gen, _ = TrackGenerator(7).generate_procedural_track()
    instances.append(("generated", gen))
    for n in sizes:
        instances.append((f"random_V{n}", geometric_graph(n, 4, rng)))
    for label, g in instances:
        ids = sorted(g.vertices)
        prng = random.Random(zlib.crc32(label.encode()))
        qs = [(prng.choice(ids), prng.choice(ids)) for _ in range(pairs)]
        for cost_name, kwargs in (("distance", {"cost_fn": lambda e: e.distance}),
                                  ("balanced", {"cost_model": CostModel(CostPreset.BALANCED)})):
            for qi, (s, t) in enumerate(qs):
                rows = {}
                for name, fn in (("Dijkstra", lambda: Dijkstra.find_path(g, s, t, **kwargs)),
                                 ("A*", lambda: AStar.find_path(g, s, t, **kwargs))):
                    ts = timed(fn)
                    r = fn()
                    for i, x in enumerate(ts):
                        raw.append({"experiment": 2, "graph": label, "cost": cost_name, "query": qi, "algorithm": name,
                                    "V": g.num_vertices, "E": g.num_edges, "run": i, "time_ms": x})
                    rows[name] = (stats(ts), r)
                d, a = rows["Dijkstra"][1], rows["A*"][1]
                for name, (st, r) in rows.items():
                    summary.append({"graph": label, "cost": cost_name, "query": qi, "source": s, "target": t,
                                    "algorithm": name, "V": g.num_vertices, "E": g.num_edges, **st,
                                    "expanded_vertices": r.expanded_vertices, "relaxed_edges": r.relaxed_edges,
                                    "heap_operations": r.heap_operations, "path_cost": round(r.total_cost, 6),
                                    "found": r.found})
                if d.found:
                    checks.append({"check": f"A* cost == Dijkstra cost [{label}, {cost_name}, q{qi}]",
                                   "passed": abs(d.total_cost - a.total_cost) < 1e-6,
                                   "detail": f"{d.total_cost:.4f} vs {a.total_cost:.4f}; expanded D={d.expanded_vertices} A*={a.expanded_vertices}"})
    write_csv("exp2_raw.csv", raw)
    write_csv("exp2_summary.csv", summary)
    return summary, checks


# ============================================================================ Experiment 3
def exp3(item_counts, budgets):
    print("Experiment 3: DP and Greedy")
    rng = random.Random(SEED + 2)
    raw, summary, checks = [], [], []
    cases = [("supplied_example", [KnapsackItem("A", "A", 6, 30), KnapsackItem("B", "B", 5, 24), KnapsackItem("C", "C", 5, 24)], 10),
             ("team_case_1", [KnapsackItem("X", "X", 7, 21), KnapsackItem("Y", "Y", 4, 11), KnapsackItem("Z", "Z", 4, 11)], 8),
             ("team_case_2", [KnapsackItem("N9", "N9", 8, 5.2), KnapsackItem("N13", "N13", 9, 5.2),
                              KnapsackItem("X1", "X1", 13, 8.5), KnapsackItem("X2", "X2", 8, 4.0)], 20)]
    for m in item_counts:
        for B in budgets:
            items = [KnapsackItem(f"i{j}", f"i{j}", rng.randint(1, max(2, B // 3)), round(rng.uniform(1, 30), 1)) for j in range(m)]
            cases.append((f"random_m{m}_B{B}", items, B))
    for label, items, B in cases:
        methods = [("DP", lambda: KnapsackDP.solve(items, B)), ("Greedy", lambda: GreedyPlanner.solve(items, B))]
        if len(items) <= 16:
            methods.append(("Exhaustive", lambda: ExhaustiveSearch.solve(items, B)))
        res = {}
        for name, fn in methods:
            ts = timed(fn)
            r = fn()
            res[name] = r
            for i, x in enumerate(ts):
                raw.append({"experiment": 3, "case": label, "method": name, "m": len(items), "B": B, "run": i, "time_ms": x})
            summary.append({"case": label, "method": name, "m": len(items), "B": B, **stats(ts),
                            "benefit": round(r.total_benefit, 3), "cost": r.total_cost,
                            "selected": " ".join(sorted(i.id for i in r.selected_items)) if len(r.selected_items) <= 12 else f"{len(r.selected_items)} items",
                            "dp_states": r.dp_state_count if name == "DP" else ""})
        if "Exhaustive" in res:
            checks.append({"check": f"DP == exhaustive [{label}]",
                           "passed": abs(res["DP"].total_benefit - res["Exhaustive"].total_benefit) < 1e-9,
                           "detail": f"DP {res['DP'].total_benefit:.2f} vs exhaustive {res['Exhaustive'].total_benefit:.2f}"})
        if label.startswith(("supplied", "team")):
            checks.append({"check": f"Greedy strictly worse [{label}]",
                           "passed": res["Greedy"].total_benefit < res["DP"].total_benefit - 1e-9,
                           "detail": f"greedy {res['Greedy'].total_benefit:.2f} < DP {res['DP'].total_benefit:.2f}"})
    write_csv("exp3_raw.csv", raw)
    write_csv("exp3_summary.csv", summary)
    return summary, checks


# ============================================================================ Experiment 4
def exp4(counts):
    print("Experiment 4: Event priority queue")
    rng = random.Random(SEED + 3)
    raw, summary, checks = [], [], []
    types = list(EventType)
    for n in counts:
        spec = [(round(rng.uniform(0, n / 10), 1), rng.randint(1, 6), types[rng.randint(0, 5)]) for _ in range(n)]
        # Event objects are created once, outside every timed region; the timed part is push() only.
        evs = [Event(trigger_time=t, priority=p, insertion_sequence=i + 1, event_id=f"e{i}", event_type=et, target_id="x")
               for i, (t, p, et) in enumerate(spec)]

        def build():
            pq = EventPriorityQueue()
            for e in evs:
                pq.push(e)
            return pq

        def drain(pq):
            while pq.pop() is not None:
                pass

        ins = timed(build)
        # extraction timed on fresh queues (built outside the timed region)
        ext = []
        for r in range(WARMUP + REPEATS):
            pq = build()
            t0 = time.perf_counter()
            drain(pq)
            if r >= WARMUP:
                ext.append((time.perf_counter() - t0) * 1000.0)
        pq = build()
        drain(pq)
        for i in range(REPEATS):
            raw.append({"experiment": 4, "events": n, "phase": "insert_all", "run": i, "time_ms": ins[i]})
            raw.append({"experiment": 4, "events": n, "phase": "extract_all", "run": i, "time_ms": ext[i]})
        si, se = stats(ins), stats(ext)
        summary.append({"events": n, "insert_mean_ms": si["mean_ms"], "insert_median_ms": si["median_ms"], "insert_std_ms": si["std_ms"],
                        "extract_mean_ms": se["mean_ms"], "extract_median_ms": se["median_ms"], "extract_std_ms": se["std_ms"],
                        "us_per_insert": si["median_ms"] * 1000 / n, "us_per_extract": se["median_ms"] * 1000 / n,
                        "us_per_op_over_log2n": se["median_ms"] * 1000 / n / max(1, math.log2(n)),
                        "heap_operations_total": pq.heap_operations})   # counter already includes the pushes
        # correctness: order must follow (triggerTime, priority, insertionSequence)
        pq = build()
        out = []
        while True:
            e = pq.pop()
            if e is None:
                break
            out.append((e.trigger_time, e.priority, e.insertion_sequence))
        checks.append({"check": f"pop order is sorted by key, n={n}", "passed": out == sorted(out), "detail": f"{len(out)} events"})
    # ties, cancellation (lazy deletion) and expiry ordering
    pq = EventPriorityQueue()
    spec = [(10.0, 3, "a"), (10.0, 1, "b"), (10.0, 1, "c"), (5.0, 6, "d"), (10.0, 2, "e")]
    for i, (t, p, eid) in enumerate(spec):
        pq.push(Event(trigger_time=t, priority=p, insertion_sequence=i + 1, event_id=eid, event_type=EventType.OIL_SPILL, target_id="x"))
    pq.cancel("c")
    order = []
    while True:
        e = pq.pop()
        if e is None:
            break
        order.append(e.event_id)
    checks.append({"check": "equal times: priority then sequence; cancelled skipped", "passed": order == ["d", "b", "e", "a"],
                   "detail": f"order {order}, lazy discards {pq.lazy_discard_count}"})
    from src.simulation.event_manager import EventManager
    g = TrackBuilder.build_circuit_1()
    em = EventManager(g)
    em.schedule_event(EventType.OIL_SPILL, 10.0, "e4_6", duration=20.0, payload={"difficulty_penalty": 2, "speed_cap": 0.6})
    em.schedule_event(EventType.SPEED_RESTRICTION, 15.0, "e4_6", duration=10.0, payload={"speed_cap": 0.4})
    em.process_due_events(25.0)
    still = set(g.get_edge("e4_6").active_effects)
    em.process_due_events(30.0)
    checks.append({"check": "expiry of one effect keeps the other", "passed": len(still) == 1 and not g.get_edge("e4_6").active_effects,
                   "detail": f"after t=25 active={sorted(still)}"})
    write_csv("exp4_raw.csv", raw)
    write_csv("exp4_summary.csv", summary)
    return summary, checks


# ============================================================================ Experiment 5
def make_entries(n: int, kind: str, rng: random.Random) -> List[ChampionshipEntry]:
    if kind == "duplicates":
        es = [ChampionshipEntry(racer_id=i, total_points=rng.choice((0, 25, 50)), wins=rng.choice((0, 1)),
                                sum_of_finish_positions=rng.choice((10, 20)), best_fastest_lap=60.0) for i in range(n)]
    else:
        es = [ChampionshipEntry(racer_id=i, total_points=rng.randint(0, 500), wins=rng.randint(0, 10),
                                sum_of_finish_positions=rng.randint(10, 200), best_fastest_lap=round(rng.uniform(55, 90), 2))
              for i in range(n)]
    if kind in ("sorted", "reverse"):
        es = MergeSort.sort(es).sorted_entries
        if kind == "reverse":
            es = list(reversed(es))
    return es


def exp5(ns, k_values, topk_n):
    print("Experiment 5: Sorting and top-k")
    rng = random.Random(SEED + 4)
    raw, summary, topk_rows, checks = [], [], [], []
    for kind in ("random", "sorted", "reverse", "duplicates"):
        for n in ns:
            es = make_entries(n, kind, rng)
            orders = {}
            for name, algo in (("MergeSort", MergeSort), ("QuickSort", QuickSort), ("HeapSort", HeapSort)):
                ts = timed(lambda: algo.sort(es))
                r = algo.sort(es)
                orders[name] = [e.racer_id for e in r.sorted_entries]
                for i, x in enumerate(ts):
                    raw.append({"experiment": 5, "input": kind, "n": n, "algorithm": name, "run": i, "time_ms": x})
                summary.append({"input": kind, "n": n, "algorithm": name, **stats(ts), "comparisons": r.comparisons,
                                "comparisons_over_nlog2n": r.comparisons / max(1, n * math.log2(max(2, n)))})
            ok = orders["MergeSort"] == orders["QuickSort"] == orders["HeapSort"]
            checks.append({"check": f"three sorts agree [{kind}, n={n}]", "passed": ok, "detail": ""})
            ordered = MergeSort.sort(es).sorted_entries
            adjacent_ok = all(ChampionshipComparator.compare(a, b) <= 0 for a, b in zip(ordered, ordered[1:]))
            checks.append({"check": f"output non-decreasing under comparator [{kind}, n={n}]", "passed": adjacent_ok, "detail": ""})
    # top-k vs full sort
    es = make_entries(topk_n, "random", rng)
    full = timed(lambda: MergeSort.sort(es))
    sorted_ids = [e.racer_id for e in MergeSort.sort(es).sorted_entries]
    for k in k_values:
        tk = timed(lambda: TopKRetriever.retrieve_top_k(es, k))
        r = TopKRetriever.retrieve_top_k(es, k)
        for i in range(REPEATS):
            raw.append({"experiment": 5, "input": "topk", "n": topk_n, "k": k, "algorithm": "TopKHeap", "run": i, "time_ms": tk[i]})
        topk_rows.append({"n": topk_n, "k": k, "topk_median_ms": stats(tk)["median_ms"], "topk_std_ms": stats(tk)["std_ms"],
                          "fullsort_median_ms": stats(full)["median_ms"], "speedup": stats(full)["median_ms"] / stats(tk)["median_ms"],
                          "topk_comparisons": r.comparisons})
        checks.append({"check": f"top-{k} == first {k} of full sort", "passed": [e.racer_id for e in r.top_entries] == sorted_ids[:k], "detail": ""})
    tie = [ChampionshipEntry(racer_id=i, total_points=10, wins=1, sum_of_finish_positions=5, best_fastest_lap=60.0) for i in (9, 3, 7)]
    checks.append({"check": "full tie broken by lower racer ID", "passed": [e.racer_id for e in HeapSort.sort(tie).sorted_entries] == [3, 7, 9], "detail": ""})
    for case, es1 in (("empty", []), ("single", make_entries(1, "random", rng))):
        checks.append({"check": f"sorts handle {case} input", "passed": all(len(a.sort(es1).sorted_entries) == len(es1) for a in (MergeSort, QuickSort, HeapSort)), "detail": ""})
    write_csv("exp5_raw.csv", raw)
    write_csv("exp5_summary.csv", summary)
    write_csv("exp5_topk.csv", topk_rows)
    return summary, topk_rows, checks


# ============================================================================ charts
def charts(e1, e2, e3, e4, e5, topk):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 120, "font.size": 9})

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for algo, mk in (("BFS", "o"), ("DFS", "s")):
        for dens, ls in (("sparse", "-"), ("dense", "--")):
            rows = [r for r in e1 if r["algorithm"] == algo and r["density"] == dens]
            ax[0].plot([r["V_plus_E"] for r in rows], [r["median_ms"] for r in rows], ls, marker=mk, label=f"{algo} {dens}")
            ax[1].plot([r["V_plus_E"] for r in rows], [r["us_per_V_plus_E"] for r in rows], ls, marker=mk, label=f"{algo} {dens}")
    ax[0].set(xlabel="V + E", ylabel="median time (ms)", title="Exp 1: BFS / DFS runtime")
    ax[1].set(xlabel="V + E", ylabel="µs per (V + E)", title="Exp 1: time / (V+E) (flat = linear)")
    for a in ax:
        a.grid(alpha=.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp1_bfs_dfs.png"))
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for cost in ("distance", "balanced"):
        rows = [r for r in e2 if r["cost"] == cost and r["graph"].startswith("random")]
        sizes = sorted({r["V"] for r in rows})
        for algo in ("Dijkstra", "A*"):
            med = [statistics.median([r["median_ms"] for r in rows if r["V"] == v and r["algorithm"] == algo]) for v in sizes]
            exp = [statistics.mean([r["expanded_vertices"] for r in rows if r["V"] == v and r["algorithm"] == algo]) for v in sizes]
            ax[0].plot(sizes, med, marker="o", label=f"{algo} ({cost})")
            ax[1].plot(sizes, exp, marker="o", label=f"{algo} ({cost})")
    ax[0].set(xlabel="V", ylabel="median time (ms)", title="Exp 2: runtime vs graph size")
    ax[1].set(xlabel="V", ylabel="mean expanded vertices", title="Exp 2: expanded vertices")
    for a in ax:
        a.grid(alpha=.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp2_dijkstra_astar.png"))
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    rnd = [r for r in e3 if r["case"].startswith("random")]
    for method in ("DP", "Greedy", "Exhaustive"):
        rows = [r for r in rnd if r["method"] == method]
        if rows:
            ax[0].scatter([r["m"] * r["B"] for r in rows], [r["median_ms"] for r in rows], label=method, s=18)
    ax[0].set(xscale="log", yscale="log", xlabel="m x B (DP table size)", ylabel="median time (ms)", title="Exp 3: runtime")
    cases = sorted({r["case"] for r in rnd})
    gap = []
    for c in cases:
        d = next(r for r in rnd if r["case"] == c and r["method"] == "DP")["benefit"]
        gq = next(r for r in rnd if r["case"] == c and r["method"] == "Greedy")["benefit"]
        gap.append(100 * (d - gq) / d if d else 0)
    ax[1].bar(range(len(cases)), gap)
    ax[1].set(xlabel="random instance", ylabel="greedy loss vs DP (%)", title="Exp 3: greedy optimality gap")
    for a in ax:
        a.grid(alpha=.3)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp3_dp_greedy.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["events"] for r in e4], [r["us_per_insert"] for r in e4], marker="o", label="insert (µs/op)")
    ax.plot([r["events"] for r in e4], [r["us_per_extract"] for r in e4], marker="s", label="extract (µs/op)")
    ax.set(xscale="log", xlabel="events n", ylabel="median µs per operation", title="Exp 4: event heap cost per operation")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp4_event_heap.png"))
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for algo, mk in (("MergeSort", "o"), ("QuickSort", "s"), ("HeapSort", "^")):
        for kind, ls in (("random", "-"), ("sorted", "--"), ("reverse", ":"), ("duplicates", "-.")):
            rows = [r for r in e5 if r["algorithm"] == algo and r["input"] == kind]
            ax[0].plot([r["n"] for r in rows], [r["median_ms"] for r in rows], ls, marker=mk, ms=3, label=f"{algo} {kind}")
            ax[1].plot([r["n"] for r in rows], [r["comparisons"] for r in rows], ls, marker=mk, ms=3)
    ax[0].set(xscale="log", yscale="log", xlabel="n", ylabel="median time (ms)", title="Exp 5: sorting runtime")
    ax[1].set(xscale="log", yscale="log", xlabel="n", ylabel="comparisons", title="Exp 5: comparisons")
    ax[0].legend(fontsize=6, ncol=2)
    ax[2].plot([r["k"] for r in topk], [r["topk_median_ms"] for r in topk], marker="o", label="size-k heap")
    ax[2].plot([r["k"] for r in topk], [r["fullsort_median_ms"] for r in topk], "--", label="full merge sort")
    ax[2].set(xscale="log", xlabel="k", ylabel="median time (ms)", title=f"Exp 5: top-k vs full sort (n={topk[0]['n']})")
    ax[2].legend()
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp5_sorting_topk.png"))
    plt.close(fig)


# ============================================================================ main
def main():
    global REPEATS, WARMUP
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes for a smoke test")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    q = args.quick
    if q:
        REPEATS, WARMUP = 5, 1
    t0 = time.time()
    env = {"python": sys.version.split()[0], "implementation": platform.python_implementation(),
           "os": platform.platform(), "processor": platform.processor(), "machine": platform.machine(),
           "logical_cpus": os.cpu_count(), "warmup_runs": WARMUP, "timed_runs": REPEATS, "seed": SEED,
           "timer": "time.perf_counter around the algorithm call only",
           "initialisation_included": False, "date": time.strftime("%Y-%m-%d %H:%M")}
    e1, c1 = exp1([100, 200, 400] if q else [100, 200, 400, 800, 1600, 3200])
    e2, c2 = exp2([100, 300] if q else [100, 300, 1000, 3000], 3 if q else 6)
    e3, c3 = exp3([5, 10] if q else [5, 10, 14, 20, 40, 80], [20, 50] if q else [20, 50, 100, 200])
    e4, c4 = exp4([100, 1000] if q else [100, 1000, 10000, 50000])
    e5, topk, c5 = exp5([100, 1000] if q else [100, 500, 1000, 5000, 10000],
                        [1, 10, 100] if q else [1, 5, 10, 50, 100, 500, 1000, 5000, 10000], 1000 if q else 10000)
    checks = [dict(c, experiment=i) for i, cs in enumerate((c1, c2, c3, c4, c5), start=1) for c in cs]
    write_csv("correctness_checks.csv", checks)
    charts(e1, e2, e3, e4, e5, topk)
    env["total_runtime_s"] = round(time.time() - t0, 1)
    env["checks_passed"] = sum(1 for c in checks if c["passed"])
    env["checks_total"] = len(checks)
    with open(os.path.join(OUT, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2)
    print(f"done in {env['total_runtime_s']}s - correctness {env['checks_passed']}/{env['checks_total']} passed -> {OUT}")


if __name__ == "__main__":
    main()
