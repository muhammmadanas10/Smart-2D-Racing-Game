"""
Part 8: Championship flow, strategy integration and circuit design rules.
"""

from collections import deque
import pytest

from src.tracks.track_builder import TrackBuilder
from src.models.cost_model import CostModel, CostPreset
from src.models.records import Racer, StrategyType
from src.algorithms.route_planner import RoutePlanner
from src.algorithms.dijkstra import Dijkstra
from src.algorithms.a_star import AStar
from src.simulation.championship_session import ChampionshipSession
from src.simulation.strategy_advisor import StrategyAdvisor
from src.simulation.race_engine import RaceEngine, RaceConfig


def _reach(g, s, t, banned):
    q, seen = deque([s]), {s}
    while q:
        u = q.popleft()
        if u == t:
            return True
        for v, _ in g.get_neighbors(u):
            if v not in seen and v not in banned:
                seen.add(v)
                q.append(v)
    return False


@pytest.mark.parametrize("idx", [1, 2, 3])
def test_every_shortcut_is_legal(idx):
    """A shortcut must be usable between two consecutive checkpoints without skipping one."""
    g = TrackBuilder.build_by_index(idx)
    anchors = [g.get_start_vertex().id] + [c.id for c in g.get_checkpoints()] + [g.get_finish_vertex().id]
    for e in g.edges.values():
        if not e.is_shortcut:
            continue
        legal = False
        for a, b in zip(anchors, anchors[1:]):
            banned = set(anchors) - {a, b}
            for u, v in ((e.from_node, e.to_node), (e.to_node, e.from_node)):
                if u in banned or v in banned:
                    continue
                if _reach(g, a, u, banned | {v}) and _reach(g, v, b, banned | {u}):
                    legal = True
        assert legal, f"shortcut {e.id} skips a mandatory checkpoint"


@pytest.mark.parametrize("idx", [1, 2, 3])
def test_distances_keep_a_star_admissible(idx):
    g = TrackBuilder.build_by_index(idx)
    for e in g.edges.values():
        a, b = g.get_vertex(e.from_node), g.get_vertex(e.to_node)
        assert e.distance + 1e-9 >= a.distance_to(b)
    cm = CostModel(CostPreset.SPEED)
    ids = sorted(g.vertices)
    for s in ids[::4]:
        for t in ids[::5]:
            d, a_ = Dijkstra.find_path(g, s, t, cost_model=cm), AStar.find_path(g, s, t, cost_model=cm)
            assert d.found == a_.found
            if d.found:
                assert d.total_cost == pytest.approx(a_.total_cost, rel=1e-6)


def test_presets_choose_different_routes_on_monza():
    g = TrackBuilder.build_circuit_1()
    paths = {p: tuple(RoutePlanner.plan_checkpoint_route(g, 1, 1, cost_model=CostModel(p)).full_path) for p in CostPreset}
    assert paths[CostPreset.SPEED] != paths[CostPreset.ECONOMY]


@pytest.mark.parametrize("laps", [1, 2, 3])
def test_full_season_no_fuel_dnfs_and_sorts_agree(laps):
    s = ChampionshipSession(laps=laps)
    while True:
        eng = s.start_round()
        res = eng.run_race_to_completion()
        assert len(res) == 4
        assert not any(r.is_dnf for r in eng.racers), [(r.name, r.dnf_reason) for r in eng.racers if r.is_dnf]
        s.record_round(res)
        if not s.advance():
            break
    assert s.is_complete
    assert s.verify_rankings()
    assert s.champion() is not None
    pts = [e.total_points for e in s.sorted_standings()]
    assert pts == sorted(pts, reverse=True)


def test_refuel_dp_plan_is_feasible_and_followed():
    g = TrackBuilder.build_circuit_1()
    racer = Racer(id=1, name="P", is_human=True, strategy_type=StrategyType.HUMAN, current_vertex=1, fuel=100.0)
    racer.laps_target = 3
    nitro, pits = StrategyAdvisor.apply_lap_strategy(g, racer, CostPreset.BALANCED, 3)
    assert pits.feasible
    assert pits.fuel_needed > 100           # 3 laps cannot be done on one tank...
    assert sum(len(d) for d in pits.lap_targets) >= 1   # ...so the DP schedules stops
    assert nitro.dp.total_benefit >= nitro.greedy.total_benefit


def test_shortcut_bot_does_not_backtrack():
    """Opponent 2 used to loop backwards through shortcuts after pit stops."""
    s = ChampionshipSession(laps=2)
    s.advance()  # Alpine
    eng = s.start_round()
    eng.run_race_to_completion()
    bot = next(r for r in eng.racers if r.strategy_type == StrategyType.OPPONENT_2_SHORTCUT)
    assert bot.laps_completed == 2
    assert bot.pit_stops <= 4


def test_player_commands_follow_engine_rules():
    g = TrackBuilder.build_circuit_1()
    racers = [Racer(id=1, name="P", is_human=True, strategy_type=StrategyType.HUMAN, current_vertex=1)]
    eng = RaceEngine(g, racers, RaceConfig(total_laps=1))
    assert eng.arm_nitro() is True
    rec = eng.step_racer(eng.human)
    assert rec.used_nitro is True
    assert rec.fuel_before - rec.fuel_on_arrival == pytest.approx(2 * g.get_edge(rec.edge_id).effective_fuel_cost)
    assert eng.request_pit() is not None
    assert eng.human.pit_targets


def test_gui_championship_screens_exist():
    import tkinter as tk
    from src.gui.app import SmartRacingApp
    try:
        root = tk.Tk()
        root.withdraw()
    except tk.TclError as err:
        pytest.skip(f"no display: {err}")
    try:
        app = SmartRacingApp(root=root)
        for name in ("season", "briefing", "racing", "results", "champion"):
            assert name in app.screens
        app.start_championship()
        app.show_screen("briefing")
        app.show_screen("racing")
        assert app.screens["racing"].engine is not None
    finally:
        root.destroy()
