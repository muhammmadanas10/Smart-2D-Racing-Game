# Smart Racing Championship: The Algorithmic Racing Challenge

Design and Analysis of Algorithms, semester project.

A 2D top-down racing game built around graph, dynamic-programming, greedy, backtracking, MST, heap and sorting algorithms. You race one car against three deterministic computer opponents over three circuits. The Track Explorer and Algorithm Lab screens run the same algorithm code that the race uses.

| No. | Roll number |
|---|---|
| 1 | i243088 |
| 2 | i243137 |
| 3 | i243164 |

Section: C

---

## 1. Requirements

| Item | Version |
|---|---|
| Python | 3.14 (tested with CPython 3.14.6 on Windows 10, 64-bit) |
| Tkinter | ships with the standard Windows/macOS Python installer |
| Python packages | listed in `requirements.txt` |

`requirements.txt` contains:

| Package | Used for | Needed to |
|---|---|---|
| `Pillow` | loading, scaling and rotating sprites | run the game |
| `numpy` | sprite processing, experiments | run the game |
| `matplotlib` | experiment charts | run the experiments |
| `pytest` | unit and integration tests | run the tests |
| `pygame-ce` | sound and music only | optional: without it the game runs silently |

On Linux, install Tkinter separately if it is missing (for example `sudo apt install python3-tk`).

## 2. Installation

From the project folder (the one containing `main.py`):

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Windows (cmd)
.venv\Scripts\activate.bat
# macOS / Linux
source .venv/bin/activate
```

Install the packages:

```bash
pip install -r requirements.txt
```

A virtual environment is recommended but not required.

## 3. Running the game

```bash
python main.py
```

The window opens at 1280 × 800. Press **F8** to toggle full screen and **M** to mute or unmute.

### Main menu

| Option | What it does |
|---|---|
| **Start Championship** | 3 races in fixed order (Monza → Alpine → Cyber City). Each race has a briefing, the race and a results screen; a champion is declared after the last race |
| **Quick Race** | one race on a circuit you choose |
| **Track Explorer** | the route planner: graph view, BFS / DFS / Dijkstra / A*, route comparison, presets, track generator |
| **Algorithm Lab** | step through each algorithm on the current circuit, with live counters |
| **Championship Dashboard** | standings sorted with Merge / Quick / Heap Sort, plus top-k heap retrieval |
| **Controls / Manual** | key bindings and game rules |

Use the footer of the main menu to set the number of laps (1, 2 or 3).

### Controls

| Key | During the race |
|---|---|
| `1` `2` `3` `4` | route preset: Balanced, Speed, Economy, Safety |
| `N` | fire nitro (1.5× speed, 2× fuel burn) |
| `P` | add a pit stop this lap (up to 40 fuel) |
| `Space` | pause / resume |
| `+` `-` | simulation speed 1× to 8× |
| `Esc` | pause menu |

When a road on your route closes, a popup offers: `1` preset re-route (A*), `2` shortest-distance route (Dijkstra), `3` hold position until the road reopens. Press `Enter` to take the recommended option.

| Input | Track Explorer and Algorithm Lab |
|---|---|
| Left click on a node | set start node A |
| Right click on a node | set target node B |
| **Shift + click on a road** | block / unblock that road (Track Explorer), then the current action runs again |
| `←` `→` | step back / forward (Algorithm Lab) |
| Arrow keys + `Enter`, `Esc` | navigate menus, go back |

#### Demonstrating an unreachable target

In the Track Explorer, Shift+click the road that leads to a dead-end node to block it, then right-click that node to make it the target. BFS, Dijkstra and A* report **UNREACHABLE**, and the COMPONENTS count goes from 1 to 2.

#### Dashboard note

The Championship Dashboard is filled from the current season. Play at least one race first; before that it shows "NO SEASON DATA".

## 4. Running the tests

```bash
python -m pytest -q
```

There are 124 tests, which take about 40–60 s. They cover graph models, BFS/DFS, Dijkstra/A*, Knapsack DP, refuelling DP, greedy, the event heap, MST and track generation, the three sorts and top-k, the race engine, opponents and championship scoring. Test files are in `tests/` and are named by project part (`test_part1_models.py` … `test_part11_gameplay_rules.py`).

## 5. Running the experiments (Section 7)

```bash
python experiments/run_experiments.py           # full run, about 2 minutes
python experiments/run_experiments.py --quick   # smaller sizes, quick check
```

Output goes to `experiments/results/`:

| File | Contents |
|---|---|
| `expN_raw.csv` | every timed run (N = 1…5) |
| `expN_summary.csv` | mean / median / std / min per measurement |
| `expN_*.png` | charts |
| `exp5_topk.csv` | top-k vs full sort |
| `correctness_checks.csv` | correctness checks, run separately from timing |
| `environment.json` | machine, OS and interpreter used |
| `SUMMARY.md` | written results and interpretation |

Operation counts are identical between runs because the seeds are fixed. Wall-clock times vary with the machine.

## 6. Project structure

```
main.py                     entry point (python main.py)
requirements.txt
README.md
docs/                       Project_Specification.pdf (course brief), AI_Art_Prompts.md (art prompts)
report/                     Technical_Report.pdf and build_report.py (python report/build_report.py)
src/
  models/                   Graph (adjacency lists), Vertex/Edge, cost model and presets, records
  algorithms/               bfs, dfs, dijkstra, a_star, route_planner (checkpoint-aware),
                            knapsack_dp, refuel_dp, greedy_planner, exhaustive_search,
                            mst (Kruskal + union-find), track_generator (MST + backtracking),
                            merge_sort, quick_sort, heap_sort, top_k, comparator, championship_sorter
  simulation/               race_engine, event_heap (min-heap, lazy deletion), event_manager,
                            ai_opponents (3 deterministic strategies), strategy_advisor (DP/greedy
                            in gameplay), car_physics, race_scripts, championship_session
  tracks/                   track_builder (3 circuits), track_validator, circuit_*.json
  gui/                      Tkinter screens: main menu, track explorer, algorithm lab, dashboard,
                            championship/ (briefing, race, results, champion screens)
tests/                      pytest suite
experiments/                run_experiments.py and results/
scripts/                    asset pipeline cited in the report (not needed to play)
assets/
  ui/                       splash and menu art, logo, BMW turntable frames, splash smoke, song cover cards
  championship/sprites/     cars, props, scenery, effects and textures used in the race
  championship/raw/         the two menu-screen backdrops (bg_paddock, bg_pitwall)
  championship/plates/      pre-rendered circuit plates (cache; rebuilt automatically if missing)
  sounds/                   music and event effects (SOUNDS.md lists each file); sfx/ holds short UI tones
```

Only files the game, tests, experiments or report actually use are included.

## 7. Rules and parameters (frozen before testing)

| Parameter | Value |
|---|---|
| Fuel tank | 100 units, full at the start |
| Fuel per road | `fuelCost × (1.0 + 0.1 × (difficulty − 1))` |
| Refuel | up to 40 units per stop, fixed 5 s stop time plus the detour |
| Nitro | start with 1, carry at most 3; 1.5× speed for 4 s, 2× fuel while active |
| Low-fuel rule (opponents) | below 25 units |
| Laps | 1–3 (default 2); a lap counts only after checkpoints 1…10 are visited in order and the finish is crossed |
| Points | 25-18-15-12-10-8-6-4-2-1, plus 1 bonus point for the fastest lap |
| Standings tie-break | points → wins → lower sum of finishing positions → lower best lap → lower racer ID |
| Recovery rule | a car with no open route waits in place; it is DNF after 40 s of continuous waiting |

## 8. Acknowledgements

* **Libraries:** Python standard library (Tkinter, heapq, etc.), Pillow, NumPy, Matplotlib, pygame-ce, pytest.
* **Font:** Bahnschrift (Windows system font); Arial or the default font is used where it is not available.
* **Artwork:** car, track, prop and background images were generated with AI image tools (Google Gemini; some early drafts with Pollinations). The prompts are in `docs/AI_Art_Prompts.md`. They were cut out and processed with `scripts/process_ai_assets.py` and `scripts/build_championship_assets.py` (the raw AI source images they read are not included here; only the processed results the game loads).
* **Sound effects:** short UI and start-light tones in `assets/sounds/sfx/` are synthesised by `scripts/make_placeholder_sounds.py`. Other effects: _source and licence for each file in `assets/sounds/` (see `assets/sounds/SOUNDS.md`)_.
* **Music:** _list each track with its source and licence_.

All algorithms are implemented by the group; no algorithm library is used.
