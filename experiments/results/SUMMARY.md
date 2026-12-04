# Experimental results (Section 7)

Produced by `python experiments/run_experiments.py` (about 2 minutes). Everything below comes from the CSV files in this folder.
Wall-clock numbers come from the last full run. Rerunning gives operation counts that are **identical** (fixed seeds), but times that **differ**.

## Method

| Item | Value |
|---|---|
| Machine | Intel64 Family 6 Model 142 (8 logical CPUs), Windows 10 (19045), CPython 3.14.6 (see `environment.json`) |
| Timer | `time.perf_counter()` around the algorithm call only |
| Initialisation | **excluded**: graphs, item lists, entry lists and `Event` objects are built before the timer starts |
| Repetition | 2 untimed warm-up runs + 7 timed runs per measurement; mean, median, std, min reported |
| Fairness | competing algorithms receive the same instance and the same source/target pairs |
| Correctness | checked separately after timing: **189 / 189 checks passed** (`correctness_checks.csv`) |
| Rendering / I/O | none inside timed regions |

**Noise warning.** This is a laptop with frequency scaling and background processes. Some timing rows have a std of 30–55 % of the median (for example DFS dense V=3200: 38.4 ± 21.0 ms). Use the operation counts (vertices visited, edges examined, comparisons, heap operations) as the reliable evidence of growth rate, and treat times as indicative only.

Files: `expN_raw.csv` (every timed run), `expN_summary.csv` (aggregates), `expN_*.png` (charts), `exp5_topk.csv`.

---

## Experiment 1 — BFS and DFS

Random geometric road graphs, V ∈ {100, 200, 400, 800, 1600, 3200}. Sparse: k = 2 nearest neighbours, E ≈ 2.2 V. Dense: k = 8, E ≈ 5.6 V.

* Both traversals visit all V vertices of a connected graph. DFS examines exactly 2E adjacency entries (each undirected road is seen from both ends): for example V = 3200 dense has E = 17 809 and 35 618 edges examined. BFS stops when it reaches the target, so it examines slightly fewer. The work counted therefore grows as V + E.
* Time per (V + E) stays between roughly 0.7 and 2.9 µs across a 32× range of sizes with no upward trend. That fits O(V + E) within the noise; it is not a precise linear fit.
* Correctness: BFS edge count equals unit-weight Dijkstra on every size (12/12). DFS found exactly the planted number of components (1, 3, 5), found no cycle in a tree and found a cycle in a road graph.

## Experiment 2 — Dijkstra and A*

Instances: the 3 game circuits, 1 procedurally generated circuit, and random graphs with V ∈ {100, 300, 1000, 3000}. 6 random source/target pairs per graph, under two cost functions: pure distance and the Balanced preset.

| Group | A* expanded fewer / equal / more | Expanded vertices, A* ÷ Dijkstra |
|---|---|---|
| Game circuits, distance | 21 / 3 / 0 | 0.56 |
| Game circuits, Balanced | 21 / 3 / 0 | 0.62 |
| Random graphs, distance | 23 / 1 / 0 | 0.38 |
| Random graphs, Balanced | 23 / 1 / 0 | 0.63 |

* **A\* returned the same optimal cost as Dijkstra in all 96 queries.** It never expanded more vertices than Dijkstra.
* With **distance** cost the heuristic is tight. A* had the lower median time on every graph: 1.1–1.7× faster on the game circuits and 1.6–6.3× faster on random graphs. On V = 3000 it expanded 970 vertices on average against 2436 for Dijkstra.
* With **Balanced** cost the heuristic is weaker, because it has to stay a lower bound on a mixed cost. A* still expands fewer vertices, but every expansion also evaluates the heuristic. In this run A* had the lower wall time in only 2 of 24 circuit queries and 8 of 24 random-graph queries. On the game circuits A* took 1.0–1.4× as long as Dijkstra, a gap of at most 0.05 ms. Across random sizes the Dijkstra ÷ A* time ratio ranged from 0.59 to 1.13. **With a weak heuristic, A\* expands fewer vertices but does not reliably beat Dijkstra in time.**

## Experiment 3 — Nitro DP and Greedy

27 cases: the supplied A/B/C example, 2 team-designed counterexamples, and 24 random instances (m ∈ {5, 10, 14, 20, 40, 80} × B ∈ {20, 50, 100, 200}). Exhaustive search runs whenever m ≤ 16.

* **DP matched exhaustive search in all 15 cases where both ran.**
* **Greedy (benefit / cost ratio) was strictly worse in 9 of 27 cases:**

| Case | DP benefit | Greedy benefit | Loss |
|---|---|---|---|
| Supplied example (A 6/30, B 5/24, C 5/24, B = 10) | 48 (B + C) | 30 (A) | 37.5 % |
| Team case 1 (X 7/21, Y 4/11, Z 4/11, B = 8) | 22 (Y + Z) | 21 (X) | 4.5 % |
| Team case 2 (4 items, B = 20) | 10.4 | 8.5 | 18.3 % |
| 6 random instances | — | — | 0.5 – 8.3 % |

* Runtime: DP grows with m × B (DP states = (m + 1)(B + 1), from 44 up to 16 281). Exhaustive grows as 2^m: at m = 14, B = 200 it took 36.4 ms against 0.84 ms for DP. Greedy stays below 0.2 ms everywhere because it only sorts the items.
* The in-game planner uses the capacity-bounded DP (at most 3 charges). Its equivalence with exhaustive search is covered by the unit tests (150 random instances).

## Experiment 4 — Event priority queue

n ∈ {100, 1 000, 10 000, 50 000} events with random times (0.1 s resolution, so many equal timestamps), priorities 1–6 and all six event types.

| n | Insert, µs/op | Extract, µs/op | Extract ÷ log₂ n |
|---|---|---|---|
| 100 | 1.06 | 2.28 | 0.34 |
| 1 000 | 1.18 | 3.57 | 0.36 |
| 10 000 | 3.55 | 9.72 | 0.73 |
| 50 000 | 2.91 | 11.52 | 0.74 |

* Heap operations are exactly 2n (n pushes + n pops) at every n, because nothing was cancelled in these runs.
* Cost per extract grows slowly with n, in line with O(log n). The jump between 1 000 and 10 000 is larger than log n alone predicts, which is most likely cache and memory effects in CPython; we do not claim a precise fit.
* Correctness: every pop order is sorted by (time, priority, sequence). With equal times, the lower priority number fires first, then the lower sequence. A cancelled event is skipped through lazy deletion (1 discard). When one of two effects on the same road expires, the other stays active.

## Experiment 5 — Sorting and top-k

ChampionshipEntry lists with n ∈ {100, 500, 1 000, 5 000, 10 000}. Four input orders: random, already sorted, reverse sorted, and duplicate-heavy (3 point values, 2 win values).

Comparisons ÷ (n log₂ n) at n = 10 000:

| Input | Merge | Quick | Heap |
|---|---|---|---|
| random | 0.91 | 1.13 | 1.77 |
| sorted | 0.49 | 1.14 | 1.84 |
| reverse | 0.52 | 1.15 | 1.71 |
| duplicates | 0.88 | 1.16 | 1.78 |

* All three sorts produced the same order on all 20 inputs, and every output is non-decreasing under the championship comparator.
* Merge sort needs about half the comparisons on sorted and reverse input, because one run is used up early in each merge. Heap sort makes the most comparisons on every input.
* **Top-k (size-k heap) against a full merge sort, n = 10 000:** top-k is 7–13× faster for k ≤ 100 and 2.7× faster at k = 1 000. It is about equal at k = 5 000 and slower at k = n (140 ms against 94 ms), where it amounts to a heap sort with extra overhead. Top-k pays off only when k ≪ n.

### Two defects found by this experiment, then fixed

1. **QuickSort degraded on sorted and reverse input.** Before the fix, sorted input at n = 10 000 needed 736 419 comparisons (5.5 × n log₂ n) and 812 ms, against 91 ms for merge sort, and the ratio kept growing with n. The cause: median-of-three used **fixed positions** (low, mid, high), and the three-way partition reorders the right-hand part into a pattern that defeats those positions, so each call removed only 2–5 elements. Fix: take the median of three **sampled** positions using a fixed-seed generator, so runs stay reproducible. After the fix the same case needs 150 913 comparisons (1.14 × n log₂ n). A regression test now checks this (`tests/test_part10_coverage.py`).
2. **Top-k under-counted comparisons.** Only the root tests were counted, so k = n reported 0. The final ordering step also used Python's built-in sort instead of the heap. Now every comparator call inside the heap is counted, and the result is produced by popping the size-k heap (O(k log k)).

The numbers in this file come from the corrected code.
