"""
Unit Tests for Part 7: Full GUI Application & Unified Algorithm Lab
Verifies the existence and operational stability of all 5 required GUI screens:
1. Screen 1: Main Menu
2. Screen 2: Track Explorer & Route Planner
3. Screen 3: Racing Screen
4. Screen 4: Algorithm Lab
5. Screen 5: Championship Dashboard
"""

import pytest
import tkinter as tk
from src.gui.app import SmartRacingApp
from src.models.records import ChampionshipEntry


@pytest.fixture
def app_instance():
    """Provides an initialized Tkinter app instance and cleans it up after test."""
    try:
        root = tk.Tk()
        root.withdraw()  # Run headless without opening window on screen
        app = SmartRacingApp(root=root)
        yield app
        root.destroy()
    except tk.TclError as err:
        pytest.skip(f"Tkinter display not available: {err}")


def test_gui_all_five_screens_exist(app_instance):
    """Section 2.1: Verify all 5 required GUI screens are present in the app."""
    required_screens = ["menu", "explorer", "racing", "lab", "dashboard"]
    for s_name in required_screens:
        assert s_name in app_instance.screens
        assert app_instance.screens[s_name] is not None


def test_gui_screen_transitions(app_instance):
    """Verify seamless transitions across all 5 screens."""
    app_instance.show_screen("menu")
    app_instance.show_screen("explorer")
    app_instance.show_screen("racing", mode="quick")
    app_instance.show_screen("lab")
    app_instance.show_screen("dashboard")


def test_gui_track_explorer_operations(app_instance):
    """Verify Track Explorer routing and analysis triggers."""
    explorer = app_instance.screens["explorer"]
    explorer._run_dijkstra()
    assert len(explorer.highlighted_path) > 0

    explorer._run_bfs()
    assert len(explorer.highlighted_path) > 0

    explorer._run_full_lap_route()
    assert len(explorer.highlighted_path) >= 10


def test_gui_algo_lab_operations(app_instance):
    """Verify Algorithm Lab step trace initialization and navigation."""
    lab = app_instance.screens["lab"]
    lab._initialize_algorithm_trace()
    assert len(lab.recorded_steps) > 0

    # Step forward and back
    lab._step_forward()
    assert lab.current_step_index == 1
    lab._step_back()
    assert lab.current_step_index == 0


def test_gui_dashboard_sorting_switch(app_instance):
    """Verify Championship Dashboard sorting switch and top-k filtering."""
    dashboard = app_instance.screens["dashboard"]
    # Seed standings (no fabricated sample data is shown by default anymore).
    dashboard.entries = [ChampionshipEntry(racer_id=i, racer_name=f"D{i}", total_points=10 * i,
                                          wins=0, sum_of_finish_positions=i, best_fastest_lap=30.0 + i)
                         for i in range(1, 6)]
    dashboard.sort_combo.set("Quick Sort (3-Way Partition)")
    dashboard._refresh_standings()

    dashboard.k_scale.set(3)
    dashboard._refresh_standings()
    # Treeview has top 3 items
    children = dashboard.tree.get_children()
    assert len(children) == 3


def test_gui_splash_screen_loading_and_skip(app_instance):
    """Verify Splash Screen animation, algorithmic telemetry, and user skip."""
    splash = app_instance.screens["splash"]
    assert splash is not None
    assert splash.canvas is not None

    # Step through animation
    splash.start_loading()
    assert splash.is_active is True
    for _ in range(30):
        splash._tick_animation()

    assert 0.0 < splash.progress < 1.0
    status_text = splash._get_status_text()
    assert len(status_text) > 5

    # Test user skip
    splash._on_skip()
    assert splash.progress == 1.0
    assert splash.is_active is False


def test_gui_main_menu_redesign_controls(app_instance):
    """Verify Main Menu segmented lap toggle, hover states, and unified Rules modal."""
    menu = app_instance.screens["menu"]
    assert menu.get_selected_laps() == 2

    menu._set_laps(3)
    assert menu.get_selected_laps() == 3

    menu._on_btn_hover(0, True)
    assert menu._hovered_idx == 0
    menu._on_btn_hover(0, False)
    assert menu._hovered_idx is None

    menu._open_rules_modal()
    assert menu._rules_open is True
    assert len(menu._modal_items) > 0
    menu._close_rules_modal()
    assert menu._rules_open is False


