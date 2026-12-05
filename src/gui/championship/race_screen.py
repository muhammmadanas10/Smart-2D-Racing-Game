"""
Race Screen
The circuit fills the screen to the right of a sidebar that holds the whole HUD
(round / lap / clock, live standings, your car, strategy controls, race control feed),
so nothing is drawn over the racing. A short-lived radio toast appears in the map corner.

Everything the cars do comes from RaceEngine StepRecords (exact depart / arrive / ready times);
the screen only interpolates positions along the same road geometry painted on the plate.

Controls: 1-4 preset | N nitro | P pit | V/Z zoom view | SPACE pause | +/- sim speed
ESC pause menu (resume, restart, sound options, manual, controls, main menu)
"""

from __future__ import annotations
import math
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import tkinter as tk
from PIL import Image, ImageTk

from src.gui.sound import SOUND, ENGINE_VOLUME, OTHER_CARS_VOLUME, VOLUME_STEP
from src.models.cost_model import CostPreset
from src.models.graph import EdgeStatus, VertexType
from src.models.records import EventType
from src.simulation.championship_session import ChampionshipSession
from src.simulation.race_engine import RaceEngine, StepRecord
from src.gui.championship import plates
from src.gui.championship.fx import RaceFX
from src.gui.championship.art import ROAD_WIDTH, _edge_kind
from src.gui.championship.base import glass, plate_button
from src.gui.championship.geometry import RoadGeometry, WorldTransform
from src.gui.championship.sprites import rotated_car, icon, car_side, scaled, dimmed
from src.gui.championship.style import C, COND, SEMI, REG, mix, load_image

PRESETS = [CostPreset.BALANCED, CostPreset.SPEED, CostPreset.ECONOMY, CostPreset.SAFETY]
SPEEDS = [1.0, 2.0, 4.0, 8.0]
ZOOM_IN_FACTOR = 2.4
LANES = [-0.27, -0.09, 0.09, 0.27]          # lateral lane per car (fraction of road width)
EVENT_STYLE = {
    EventType.ROAD_BLOCKAGE: (C.RED, "ROAD CLOSED", "barrier"),
    EventType.SHORTCUT_TOGGLE: (C.AMBER, "SHORTCUT", "barrier"),
    EventType.OIL_SPILL: (C.AMBER, "YELLOW FLAG", "oil"),
    EventType.SPEED_RESTRICTION: (C.AMBER, "SLOW ZONE", "slow"),
    EventType.FUEL_STATION_TOGGLE: (C.CYAN, "PIT LANE", "fuel"),
    EventType.NITRO_BOOSTER: (C.PURPLE, "NITRO", "nitro"),
}
TRAIL_COLORS = ["#ffffff", "#c9f1ff", "#7fd4ff", "#4aa8ff", "#5a7dff", "#7b5cff", "#9b4dff", "#b06cff"]


def px(size: float, k: float, minimum: int = 7) -> int:
    return -max(minimum, int(round(size * k)))


class RaceScreen(tk.Frame):
    TICK_MS = 30

    def __init__(self, parent, app):
        super().__init__(parent, bg=C.INK)
        self.app = app
        self.canvas = tk.Canvas(self, bg=C.INK, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.session: Optional[ChampionshipSession] = None
        self.engine: Optional[RaceEngine] = None
        self.geo: Optional[RoadGeometry] = None
        self.mapper: Optional[plates.ScreenMapper] = None
        self.design_tf = None
        self.plate_img: Optional[Image.Image] = None
        self._imgs: Dict[str, Any] = {}
        self._car_photos: Dict[Tuple, ImageTk.PhotoImage] = {}
        self._btn_photos: Dict[Tuple[str, int, int, bool], ImageTk.PhotoImage] = {}
        self._loop_id: Optional[str] = None
        self._resize_id: Optional[str] = None
        self._size = (0, 0)
        self._buttons: List[Dict[str, Any]] = []
        self._hover: Optional[str] = None
        self.sb_w, self.k = 300, 1.0
        self.zoom_mode = "out"
        self.reset_state()

        cv = self.canvas
        cv.bind("<Configure>", self._on_configure)
        for key in ("1", "2", "3", "4"):
            cv.bind(key, lambda e, k=key: self._key_number(int(k)))
        for key in ("n", "N"):
            cv.bind(f"<KeyPress-{key}>", lambda e: self._cmd_nitro())
        for key in ("p", "P"):
            cv.bind(f"<KeyPress-{key}>", lambda e: self._cmd_pit())
        for key in ("g", "G"):
            cv.bind(f"<KeyPress-{key}>", lambda e: self._cmd_grab())
        for key in ("v", "V", "z", "Z"):
            cv.bind(f"<KeyPress-{key}>", lambda e: self._toggle_zoom())
        cv.bind("<space>", lambda e: self._toggle_pause())
        cv.bind("<plus>", lambda e: self._set_speed(min(3, self.speed_idx + 1)))
        cv.bind("<equal>", lambda e: self._set_speed(min(3, self.speed_idx + 1)))
        cv.bind("<minus>", lambda e: self._set_speed(max(0, self.speed_idx - 1)))
        cv.bind("<Escape>", lambda e: self._on_escape())
        cv.bind("<Return>", lambda e: self._on_enter())
        for key in ("<Up>", "<Left>"):
            cv.bind(key, lambda e: self._menu_move(-1))
        for key in ("<Down>", "<Right>"):
            cv.bind(key, lambda e: self._menu_move(1))
        cv.bind("<Button-1>", self._on_click)
        cv.bind("<Motion>", self._on_motion)

    # ==================================================================
    # Lifecycle
    # ==================================================================
    def reset_state(self):
        self.phase = "idle"   # idle | loading | grid | lights | racing | decision | finished
        self.sim_t = 0.0
        self.speed_idx = 1
        self.paused = False
        self._menu_open = False
        self._sound_open = False
        self._snd_vals: List[int] = []
        self._snd_fills: List[tuple] = []
        self._last_real = None
        self.timeline: Dict[int, List[StepRecord]] = {}
        self.ptr: Dict[int, int] = {}
        self.applied: Dict[int, int] = {}
        self.vis: Dict[int, Dict[str, Any]] = {}
        self.trails: Dict[int, deque] = {}
        self.feed: List[Dict[str, Any]] = []
        self._events_seen = 0
        self._cancels_seen = 0
        self._reroutes_seen = 0
        self._lights_t0 = 0.0
        self._decision_t0 = 0.0
        self._radio = ""
        self._radio_t = -99.0
        self._route_sig = None
        self._overlay_sig = None
        self._route_world_pts: List[Tuple[float, float]] = []
        self._ovl_items: List[Tuple[int, bool, List[Tuple[float, float]], Tuple[float, float]]] = []
        self._cam_x: Optional[float] = None
        self._cam_y: Optional[float] = None
        self._last_plate_xy: Optional[Tuple[float, float]] = None
        self._cam_t: Optional[float] = None
        self._lamps: List[int] = []
        self._btn_state: Dict[str, str] = {}
        self._menu_focus = 0

    def start(self, session: ChampionshipSession):
        self._stop_loop()
        for key in ("engine", "other_engines", "road_closed"):
            SOUND.stop_loop(key, 150)
        self.reset_state()
        self.session = session
        self.engine = session.start_round()
        self.geo = RoadGeometry(self.engine.graph)
        self._kind = {e.id: _edge_kind(self.engine.graph, e) for e in self.engine.graph.edges.values()}
        self.phase = "loading"
        self.canvas.delete("all")
        w, h = max(400, self.canvas.winfo_width()), max(300, self.canvas.winfo_height())
        self.canvas.create_text(w / 2, h / 2, text=session.current_round.short_name, fill=C.WHITE, font=(COND, -34, "italic"))
        idx = session.current_round.index
        if plates.is_ready(idx):
            self._plate_ready(idx)
        else:
            plates.prepare_async(idx, on_done=lambda: self.after(0, lambda: self._plate_ready(idx)))
        self.canvas.focus_set()

    def stop(self):
        for key in ("engine", "other_engines", "road_closed", "crowd"):
            SOUND.stop_loop(key)
        self._stop_loop()

    def resume(self):
        """Come back from the manual/controls pages without restarting the race."""
        if self.engine is None or self.phase in ("idle", "loading"):
            return
        self.paused = True
        self._sound_open = False
        self._menu_open = True
        self._build_menu()
        self._start_loop()

    def _plate_ready(self, idx: int):
        if self.session is None or self.session.current_round.index != idx:
            return
        self.plate_img, self.design_tf = plates.get_plate(idx)
        for r in self.engine.racers:
            self.timeline[r.id], self.ptr[r.id], self.applied[r.id] = [], 0, 0
            self.trails[r.id] = deque(maxlen=len(TRAIL_COLORS))
            self.vis[r.id] = {"x": 0.0, "y": 0.0, "hd": 0.0, "laps": 0, "cps": 0, "fuel": r.fuel, "nitro": r.nitro_charges,
                              "finished": False, "dnf": False, "finish_t": None, "passages": {}, "pitting": False,
                              "on_nitro": False, "next_cp": 1, "best_lap": None}
        self._place_grid()
        self.phase = "grid"
        self._build_scene()
        plan = self.engine.pit_plan
        if plan is not None and plan.feasible:
            stops = [(lap, amt) for lap, d in enumerate(plan.lap_targets) for _, amt in d.items()]
            if stops:
                self._say(f"Box on lap {stops[0][0] + 1} for +{stops[0][1]:.0f} fuel. "
                          f"{len(stops)} stop{'s' if len(stops) > 1 else ''} planned.")
            else:
                self._say("No stop needed, the tank covers it. Push!")
        self._start_loop()

    def _place_grid(self):
        g = self.engine.graph
        st, fin = g.get_start_vertex(), g.get_finish_vertex()
        lap = next((e for e in g.edges.values() if e.directed and e.from_node == fin.id), None)
        self._grid_path = self.geo.path(lap.id, fin.id) if lap else None
        hd = self._grid_path.at(1.0)[2] if self._grid_path else 0.0
        self._disp_off = {}
        self._grouped = set()
        for r in self.engine.racers:
            v = self.vis[r.id]
            v["x"], v["y"], v["hd"], v["path"] = st.x, st.y, hd, None

    # ==================================================================
    # Loop
    # ==================================================================
    def _start_loop(self):
        self._last_real = time.perf_counter()
        if self._loop_id is None:
            self._loop_id = self.after(self.TICK_MS, self._tick)

    def _stop_loop(self):
        if self._loop_id is not None:
            try:
                self.after_cancel(self._loop_id)
            except Exception:
                pass
            self._loop_id = None

    def _tick(self):
        self._loop_id = None
        now = time.perf_counter()
        dt = min(0.1, now - (self._last_real or now))
        self._last_real = now
        try:
            if not self.paused:
                SOUND.poll_pending()
            self._update(dt, now)
            self._render(now)
        except tk.TclError:
            return
        self._loop_id = self.after(self.TICK_MS, self._tick)

    def _update(self, dt: float, now: float):
        eng = self.engine
        if eng is None:
            return
        if self.phase == "decision":
            if eng.pending_decision is None:
                self.phase = "racing"
                SOUND.stop_loop("road_closed")
                self._sync_engine_audio()
            elif now - self._decision_t0 > 12.0:
                rec = next((o for o in eng.pending_decision.options if o.recommended), eng.pending_decision.options[0])
                self._resolve(rec.key)
        if self.phase != "racing" or self.paused or self._menu_open:
            return
        self.sim_t += dt * SPEEDS[self.speed_idx]
        for rec in eng.advance_until(self.sim_t):
            self.timeline[rec.racer_id].append(rec)
        self._consume_events()
        while self._reroutes_seen < len(eng.auto_reroutes):
            _, edge_id = eng.auto_reroutes[self._reroutes_seen]
            self._reroutes_seen += 1
            self._say(f"{self._label_for_edge(edge_id)}. Re-routed automatically.")
        if eng.pending_decision is not None:
            self.phase = "decision"
            self._decision_t0 = now
            # The route call owns the screen: cut the car audio, then loop the
            # alarm for exactly the 12 s window (or until _resolve answers).
            SOUND.stop_loop("engine")
            SOUND.stop_loop("other_engines")
            SOUND.play_bounded("road_closed", duration=12.0, loop=True, key="road_closed", volume=0.9)
            self._build_decision()
            return
        self._advance_visuals()
        if eng.all_done and all(self.applied[r.id] >= len(self.timeline[r.id]) for r in eng.racers):
            self.phase = "finished"
            SOUND.stop_loop("engine")
            SOUND.stop_loop("other_engines")
            SOUND.play("finish_flag")
            hid = eng.human.id
            order = self._order()
            hp = order.index(hid) + 1 if hid in order else 99
            hv = self.vis.get(hid, {})
            if hv.get("finished") and hp <= 3:
                # The crowd file is 16 s: only let it ring for a few seconds.
                SOUND.play_bounded("crowd_cheer", duration=5.0, volume=0.9, key="crowd")
                self.after(4200, lambda: SOUND.stop_loop("crowd", 500))
            if hv.get("finished") and hp == 1:
                SOUND.play_bounded("victory", duration=6.0, volume=1.0)
            self._build_finish()

    # ==================================================================
    # Visual state
    # ==================================================================
    def _advance_visuals(self):
        t = self.sim_t
        hid = self.engine.human.id
        for i, r in enumerate(self.engine.racers):
            tl, v = self.timeline[r.id], self.vis[r.id]
            while self.applied[r.id] < len(tl) and tl[self.applied[r.id]].arrive_time <= t:
                rec = tl[self.applied[r.id]]
                self.applied[r.id] += 1
                self._apply_arrival(r, rec, v, r.id == hid)
            while self.ptr[r.id] + 1 < len(tl) and tl[self.ptr[r.id] + 1].depart_time <= t:
                self.ptr[r.id] += 1
            if not tl or tl[self.ptr[r.id]].depart_time > t:
                continue
            rec = tl[self.ptr[r.id]]
            v["on_nitro"] = False
            v["path"] = None
            v["edge"] = rec.edge_id if (rec.kind == "move" and t < rec.arrive_time) else None
            if rec.kind == "move" and t < rec.arrive_time:
                if rec.boost_start is not None:
                    # Road progress in "normal seconds": 1.5x inside the 4 s window, 1x outside it
                    bs, be = rec.boost_start, rec.boost_end
                    v["boost_start"], v["boost_end"] = bs, be
                    span0 = max(1e-6, rec.arrive_time - rec.depart_time + 0.5 * (be - bs))
                    inside = min(max(t, bs), be) - bs
                    frac = (t - rec.depart_time + 0.5 * inside) / span0
                    v["on_nitro"] = bs <= t < be
                else:
                    frac = (t - rec.depart_time) / max(1e-6, rec.arrive_time - rec.depart_time)
                frac = min(1.0, max(0.0, frac))
                path = self.geo.path(rec.edge_id, rec.from_vertex)
                x, y, hd = path.at(frac)
                v["x"], v["y"], v["hd"] = x, y, hd
                v["path"], v["frac"] = path, frac
                v["road"] = ROAD_WIDTH[self._kind.get(rec.edge_id, "main")]
                v["fuel"] = rec.fuel_before + (rec.fuel_on_arrival - rec.fuel_before) * frac
                v["pitting"] = False
            elif rec.kind == "move":
                vx = self.engine.graph.get_vertex(rec.to_vertex)
                v["x"], v["y"] = vx.x, vx.y
                if rec.ready_time > rec.arrive_time and t < rec.ready_time:
                    f = (t - rec.arrive_time) / max(1e-6, rec.ready_time - rec.arrive_time)
                    v["fuel"] = rec.fuel_on_arrival + (rec.fuel_after - rec.fuel_on_arrival) * f
                    v["pitting"] = True
                else:
                    v["fuel"], v["pitting"] = rec.fuel_after, False
            if rec.kind == "dnf" and not v["dnf"]:
                v["dnf"] = True
                self._push_feed("OUT", f"{self.session.drivers[r.id].code} RETIRES", C.RED, "barrier")
                mine = (r.id == self.engine.human.id)
                SOUND.play_bounded("retire", duration=3.0, volume=1.0 if mine else 0.7)

    def _apply_arrival(self, racer, rec: StepRecord, v: Dict, mine: bool):
        code = self.session.drivers[racer.id].code
        if rec.nitro_collected:
            v["nitro"] = min(3, v["nitro"] + 1)
            SOUND.play("pickup_nitro", 1.0 if mine else 0.8)
            if mine:
                self._push_feed("YOU", "NITRO COLLECTED", C.PURPLE, "nitro")
                self._say("Nitro bottle collected.")
        if rec.used_nitro and not rec.fired_mid_road:
            v["nitro"] = max(0, v["nitro"] - 1)
        if rec.refuel_amount > 0:
            self._push_feed("PIT", f"{code}  +{rec.refuel_amount:.0f} FUEL", C.GREEN if mine else C.MUTED, "fuel")
            # Pit stop lasts 5 simulation seconds; scale to real time so the nozzle audio
            # ends exactly when the car is released.  Opponents are audible too, quieter.
            sim_left = max(0.0, rec.ready_time - max(self.sim_t, rec.arrive_time))
            real_left = sim_left / SPEEDS[self.speed_idx]
            if real_left > 0.05:
                SOUND.play_bounded("pit_refuel", duration=real_left, loop=True,
                                   volume=1.0 if mine else 0.8)
            if mine:
                self._say(f"Good stop, +{rec.refuel_amount:.0f} fuel.")
        if rec.checkpoint_passed is not None:
            v["cps"] += 1
            v["next_cp"] = rec.checkpoint_passed + 1
            v["passages"][(v["laps"], rec.checkpoint_passed)] = rec.arrive_time
        if rec.lap_completed:
            v["laps"] += 1
            v["next_cp"] = 1
            v["best_lap"] = rec.lap_time if v["best_lap"] is None else min(v["best_lap"], rec.lap_time)
            if rec.race_finished:
                v["finished"], v["finish_t"] = True, rec.arrive_time
                pos = sum(1 for o in self.vis.values() if o["finished"])
                self._push_feed("FINISH", f"P{pos}  {code}", C.GOLD if pos == 1 else C.WHITE, "flag")
            elif mine:
                self._say(f"Lap {v['laps']} done, {rec.lap_time:.1f}s.")

    def _label_for_edge(self, edge_id: str) -> str:
        for ev in reversed(self.engine.fired_events):
            if str(ev.target_id) == edge_id and not ev.payload.get("is_expiry"):
                return self.session.event_labels.get(ev.event_id, "Road closed ahead").capitalize()
        return "Road closed ahead"

    def _consume_events(self):
        cans = self.engine.event_manager.cancellations
        while self._cancels_seen < len(cans):
            c = cans[self._cancels_seen]
            self._cancels_seen += 1
            label = self.session.event_labels.get(c["event_id"])
            if label:                                   # scripted race-control cancellation
                self._push_feed("CANCELLED", f"{label} - {c['reason']}", C.GREEN, "flag")
                self._say(f"Race control: {label.lower()} cancelled.")
            self._overlay_sig = None
        evs = self.engine.fired_events
        plan_edges = {e.id for e in (self.engine.human_plan.full_edges if self.engine.human_plan else [])}
        while self._events_seen < len(evs):
            ev = evs[self._events_seen]
            self._events_seen += 1
            col, cat, ico = EVENT_STYLE.get(ev.event_type, (C.WHITE, "RACE CONTROL", "warning"))
            if ev.payload.get("is_expiry"):
                if ev.event_type == EventType.NITRO_BOOSTER:
                    continue
                label = self.session.event_labels.get(ev.payload.get("parent_id", ""), "")
                self._push_feed("CLEAR", f"{label} - CLEARED", C.GREEN, "flag")
            else:
                status = next((l["status"] for l in self.engine.event_manager.event_log if l["event_id"] == ev.event_id), "applied")
                if status != "applied":
                    continue
                label = self.session.event_labels.get(ev.event_id, ev.event_type.value)
                self._push_feed(cat, label, col, ico)
                SOUND.play("event_alert", 0.7)
                if str(ev.target_id) in plan_edges and ev.event_type in (EventType.OIL_SPILL, EventType.SPEED_RESTRICTION):
                    self._say(f"{label.capitalize()} on our line. Re-routing if it's faster.")
                if ev.event_type == EventType.FUEL_STATION_TOGGLE:
                    self._say("Fuel station offline - pit plan updated.")
            self._overlay_sig = None

    # ==================================================================
    # Scene
    # ==================================================================
    def _on_configure(self, event):
        if event.width < 50 or event.height < 50 or (event.width, event.height) == self._size:
            return
        self._size = (event.width, event.height)
        if self._resize_id:
            self.after_cancel(self._resize_id)
        self._resize_id = self.after(60, self._build_scene)

    def _build_scene(self):
        self._resize_id = None
        if self.plate_img is None or self.engine is None:
            return
        w, h = max(400, self.canvas.winfo_width()), max(300, self.canvas.winfo_height())
        self._size = (w, h)
        self.mapper = plates.ScreenMapper(w, h, self.design_tf)
        self.sb_w = max(250, int(plates.SIDEBAR_W * self.mapper.s - self.mapper.cx))
        self.k = self.sb_w / plates.SIDEBAR_W
        cv = self.canvas
        cv.delete("all")
        self._buttons, self._imgs, self._btn_state = [], {}, {}
        self._ovl_items, self._route_world_pts, self._last_plate_xy = [], [], None
        self._imgs["plate_out"] = ImageTk.PhotoImage(self.mapper.plate_for_window(self.plate_img))
        self._s_in = self.mapper.s * ZOOM_IN_FACTOR
        self._plate_in_size = (
            max(1, int(round(plates.DESIGN_W * self._s_in))),
            max(1, int(round(plates.DESIGN_H * self._s_in))),
        )
        self._road_px_out = ROAD_WIDTH["main"] * self.mapper.world.scale
        self._car_len_out = max(22, int(self._road_px_out * 1.25))
        self._road_px_in = ROAD_WIDTH["main"] * (self.design_tf.scale * self._s_in)
        self._car_len_in = max(22, int(self._road_px_in * 1.25))
        self._fx_out = RaceFX(cv, self._car_len_out, self._road_px_out)
        self._fx_in = None
        if self.zoom_mode == "in":
            self._ensure_zoom_plate()
            plate_ph = self._imgs["plate_in"]
            self._road_px, self._car_len, self.fx = self._road_px_in, self._car_len_in, self._fx_in
        else:
            plate_ph = self._imgs["plate_out"]
            self._road_px, self._car_len, self.fx = self._road_px_out, self._car_len_out, self._fx_out
        cv.create_image(0, 0, image=plate_ph, anchor="nw", tags=("plate",))
        u = self.design_tf.scale * self._s_in if self.zoom_mode == "in" else self.mapper.world.scale
        cv.create_line(0, 0, 0, 0, tags=("route_glow",), fill="#0a2a5c", width=max(5, int(8 * u)), capstyle="round")
        cv.create_line(0, 0, 0, 0, tags=("route",), fill=C.CYAN, width=max(2, int(3 * u)), dash=(8, 6), capstyle="round")
        cv.create_line(0, 0, 0, 0, tags=("closed_flash",), fill=C.RED, width=max(6, int(14 * u)), capstyle="round", state="hidden")
        cv.create_oval(0, 0, 0, 0, outline=C.CYAN, width=max(2, int(3 * u)), tags=("beacon",))
        for r in self.engine.racers:
            d = self.session.drivers[r.id]
            for j in range(len(TRAIL_COLORS)):
                cv.create_oval(0, 0, 0, 0, fill=TRAIL_COLORS[j], outline="", state="hidden", tags=(f"trail{r.id}_{j}", "trail"))
            cv.create_image(0, 0, tags=(f"flame{r.id}", "trail"), state="hidden")
            cv.create_image(0, 0, tags=(f"car{r.id}", "car"))
            cv.create_rectangle(0, 0, 0, 0, fill="#070b14", outline=d.color, width=1, tags=(f"tagbg{r.id}", "cartag"))
            cv.create_text(0, 0, text=d.code, fill=C.WHITE, font=(COND, px(12, self.k)), tags=(f"tagtx{r.id}", "cartag"))
            cv.create_text(0, 0, text="PIT", fill=C.GREEN, font=(COND, px(12, self.k)), tags=(f"pit{r.id}", "cartag"), state="hidden")
        self._build_sidebar()
        self._build_radio()
        self._overlay_sig = self._route_sig = None
        if self._menu_open:
            self._build_menu()
        elif self.phase == "grid":
            self._build_grid_prompt()
        elif self.phase == "lights":
            self._build_lights()
        elif self.phase == "decision":
            self._build_decision()
        elif self.phase == "finished":
            self._build_finish()
        self._render(time.perf_counter())

    # ---------------- sidebar --------------------------------------------
    def _build_sidebar(self):
        cv, k, (w, h) = self.canvas, self.k, self._size
        sw = self.sb_w
        self._imgs["sidebar"] = ImageTk.PhotoImage(Image.new("RGBA", (sw, h), (6, 9, 16, 244)))
        cv.create_image(0, 0, image=self._imgs["sidebar"], anchor="nw", tags=("hud",))
        cv.create_line(sw, 0, sw, h, fill="#1d63d6", width=2, tags=("hud",))
        pad = int(14 * k)
        inner = sw - 2 * pad
        y = pad
        # --- header
        logo = load_image("ui", "apex_rush_logo.png")
        lh = int(58 * k)
        tx = pad
        if logo is not None:
            lw = int(logo.width * lh / logo.height)
            self._imgs["logo"] = ImageTk.PhotoImage(logo.resize((lw, lh), Image.BILINEAR))
            cv.create_image(pad, y, image=self._imgs["logo"], anchor="nw", tags=("hud",))
            tx = pad + lw + int(10 * k)
        s = self.session
        rnd = "QUICK RACE" if s.mode == "quick" else f"ROUND {s.current_round_pos + 1} / {s.total_rounds}"
        cv.create_text(tx, y + int(14 * k), text=rnd, anchor="w", fill=C.GOLD, font=(SEMI, px(11, k)), tags=("hud",))
        cv.create_text(tx, y + int(38 * k), text=s.current_round.short_name, anchor="w", fill=C.WHITE,
                       font=(COND, px(18, k), "italic"), width=sw - tx - pad, tags=("hud",))
        y += lh + int(12 * k)
        cv.create_text(pad, y + int(18 * k), text="", anchor="w", fill=C.WHITE, font=(COND, px(30, k), "italic"), tags=("hud", "lap_big"))
        cv.create_text(sw - pad, y + int(10 * k), text="00:00.0", anchor="e", fill=C.WHITE, font=(REG, px(20, k)), tags=("hud", "clock"))
        cv.create_text(sw - pad, y + int(32 * k), text="", anchor="e", fill=C.MUTED, font=(SEMI, px(10, k)), tags=("hud", "clock_sub"))
        y += int(52 * k)
        # --- standings
        rh = int(38 * k)
        self._imgs["row"] = ImageTk.PhotoImage(glass(inner, rh, 120, 6))
        self._imgs["row_me"] = self._btn_photo("primary", inner, rh)
        self._row_cars = {r.id: ImageTk.PhotoImage(car_side(s.drivers[r.id].livery, int(58 * k))) for r in self.engine.racers}
        self._rows = []
        for i in range(len(self.engine.racers)):
            ry = y + i * (rh + int(4 * k))
            self._rows.append({
                "bg": cv.create_image(pad, ry, image=self._imgs["row"], anchor="nw", tags=("hud",)),
                "pos": cv.create_text(pad + int(rh * 1.0), ry + rh / 2, text="", fill=C.WHITE, font=(COND, px(19, k), "italic"), tags=("hud",)),
                "car": cv.create_image(pad + int(rh * 1.0) + int(48 * k), ry + rh / 2, tags=("hud",)),
                "code": cv.create_text(pad + int(rh * 1.0) + int(84 * k), ry + rh / 2, anchor="w", text="", fill=C.WHITE, font=(COND, px(18, k)), tags=("hud",)),
                "gap": cv.create_text(pad + inner - int(rh * 0.95), ry + rh / 2, anchor="e", text="", fill=C.TEXT, font=(REG, px(13, k)), tags=("hud",)),
            })
        y += 4 * (rh + int(4 * k)) + int(10 * k)
        # --- your car
        ch = int(104 * k)
        self._imgs["me_card"] = ImageTk.PhotoImage(glass(inner, ch, 150, 8))
        cv.create_image(pad, y, image=self._imgs["me_card"], anchor="nw", tags=("hud",))
        cv.create_text(pad + int(12 * k), y + int(18 * k), text="P-", anchor="w", fill=C.WHITE, font=(COND, px(26, k), "italic"), tags=("hud", "t_pos"))
        cv.create_text(pad + int(62 * k), y + int(18 * k), text="", anchor="w", fill=C.CYAN, font=(SEMI, px(11, k)), tags=("hud", "t_sub"))
        fy = y + int(48 * k)
        self._imgs["can"] = ImageTk.PhotoImage(scaled("item_fuel", height=int(30 * k)))
        cv.create_image(pad + int(22 * k), fy, image=self._imgs["can"], tags=("hud",))
        bx0, bx1 = pad + int(42 * k), pad + inner - int(52 * k)
        cv.create_rectangle(bx0, fy - int(7 * k), bx1, fy + int(7 * k), fill="#141b2a", outline="", tags=("hud",))
        cv.create_rectangle(bx0, fy - int(7 * k), bx0, fy + int(7 * k), fill=C.GREEN, outline="", tags=("hud", "fuel_bar"))
        self._fuel_bar = (bx0, bx1, fy, int(7 * k))
        cv.create_text(pad + inner - int(10 * k), fy, text="100", anchor="e", fill=C.WHITE, font=(REG, px(16, k)), tags=("hud", "t_fuel"))
        ny = y + int(80 * k)
        on = scaled("item_nitro", height=int(30 * k))
        self._imgs["nos_on"] = ImageTk.PhotoImage(on)
        self._imgs["nos_off"] = ImageTk.PhotoImage(dimmed("item_nitro", on.width))
        self._nos = [cv.create_image(pad + int(22 * k) + j * int(28 * k), ny, image=self._imgs["nos_off"], tags=("hud",)) for j in range(3)]
        cv.create_text(pad + int(110 * k), ny, text="", anchor="w", fill=C.GOLD, font=(SEMI, px(11, k)),
                       width=inner - int(116 * k), tags=("hud", "t_plan"))
        y += ch + int(12 * k)
        # --- controls
        bw2 = (inner - int(6 * k)) // 2
        bh = int(36 * k)
        for i, p in enumerate(PRESETS):
            self._add_button(f"preset_{i}", pad + (i % 2) * (bw2 + int(6 * k)), y + (i // 2) * (bh + int(6 * k)),
                             bw2, bh, f"{i + 1}  {p.value.upper()}", lambda pp=p: self._cmd_preset(pp))
        y += 2 * (bh + int(6 * k)) + int(4 * k)
        bw3 = (inner - 2 * int(6 * k)) // 3
        self._add_button("nitro", pad, y, bw3, int(42 * k), "N  NITRO", self._cmd_nitro, size=14)
        self._add_button("grab", pad + bw3 + int(6 * k), y, bw3, int(42 * k), "G  GRAB", self._cmd_grab, size=14)
        self._add_button("pit", pad + 2 * (bw3 + int(6 * k)), y, bw3, int(42 * k), "P  PIT", self._cmd_pit, size=14)
        y += int(48 * k)
        cw = (inner - 4 * int(4 * k)) // 5
        for i, sp in enumerate(SPEEDS):
            self._add_button(f"spd_{i}", pad + i * (cw + int(4 * k)), y, cw, int(30 * k), f"{int(sp)}x",
                             lambda kk=i: self._set_speed(kk), size=13)
        self._add_button("pause", pad + 4 * (cw + int(4 * k)), y, cw, int(30 * k), "II", self._toggle_pause, size=14)
        y += int(36 * k)
        vh = int(28 * k)
        self._add_button("zoom_out", pad, y, bw2, vh, "V  ZOOM OUT", lambda: self._set_zoom("out"), size=12)
        self._add_button("zoom_in", pad + bw2 + int(6 * k), y, bw2, vh, "V  ZOOM IN", lambda: self._set_zoom("in"), size=12)
        y += vh + int(10 * k)
        # --- race control feed
        cv.create_text(pad, y, text="RACE CONTROL", anchor="w", fill=C.GOLD, font=(COND, px(14, k), "italic"), tags=("hud",))
        y += int(14 * k)
        fh = int(44 * k)
        self._imgs["feed"] = ImageTk.PhotoImage(glass(inner, fh, 140, 6))
        self._feed_icons = {kk: ImageTk.PhotoImage(icon(kk, int(28 * k))) for kk in ("barrier", "oil", "slow", "fuel", "nitro", "flag", "warning", "pit")}
        n = max(1, min(6, int((h - y - pad) // (fh + int(4 * k)))))
        self._feed_slots = []
        for j in range(n):
            fy2 = y + j * (fh + int(4 * k))
            self._feed_slots.append({
                "bg": cv.create_image(pad, fy2, image=self._imgs["feed"], anchor="nw", tags=("hud",), state="hidden"),
                "stripe": cv.create_rectangle(pad, fy2 + 3, pad + 3, fy2 + fh - 3, fill=C.WHITE, outline="", tags=("hud",), state="hidden"),
                "ic": cv.create_image(pad + int(24 * k), fy2 + fh / 2, tags=("hud",), state="hidden"),
                "cat": cv.create_text(pad + int(46 * k), fy2 + int(13 * k), anchor="w", text="", fill=C.MUTED, font=(SEMI, px(9, k)), tags=("hud",), state="hidden"),
                "tx": cv.create_text(pad + int(46 * k), fy2 + int(30 * k), anchor="w", text="", fill=C.WHITE, font=(COND, px(13, k)),
                                     width=inner - int(52 * k), tags=("hud",), state="hidden"),
            })
        self._refresh_buttons(force=True)

    def _build_radio(self):
        cv, k, (w, h) = self.canvas, self.k, self._size
        rw, rh = int(430 * k), int(58 * k)
        x0, y0 = w - rw - int(16 * k), int(16 * k)
        self._imgs["radio"] = ImageTk.PhotoImage(glass(rw, rh, 200, 10))
        cv.create_image(x0, y0, image=self._imgs["radio"], anchor="nw", tags=("radio",), state="hidden")
        cv.create_text(x0 + int(14 * k), y0 + int(14 * k), text="RADIO", anchor="w", fill=C.CYAN, font=(SEMI, px(10, k)), tags=("radio",), state="hidden")
        cv.create_text(x0 + int(14 * k), y0 + int(36 * k), text="", anchor="w", fill=C.WHITE, font=(SEMI, px(12, k)),
                       width=rw - int(24 * k), tags=("radio", "radio_tx"), state="hidden")

    def _btn_photo(self, style: str, w: int, h: int, hover: bool = False) -> ImageTk.PhotoImage:
        """Reuse one PhotoImage for every button that shares style + size."""
        key = (style, int(w), int(h), bool(hover))
        ph = self._btn_photos.get(key)
        if ph is None:
            ph = ImageTk.PhotoImage(plate_button(style, int(w), int(h), hover))
            self._btn_photos[key] = ph
        return ph

    def _add_button(self, key, x, y, w, h, label, cmd, size=13):
        cv, k = self.canvas, self.k
        self._imgs[f"{key}_n"] = self._btn_photo("dark", w, h)
        self._imgs[f"{key}_h"] = self._btn_photo("dark", w, h, hover=True)
        self._imgs[f"{key}_on"] = self._btn_photo("primary", w, h)
        img = cv.create_image(x, y, image=self._imgs[f"{key}_n"], anchor="nw", tags=("hud",))
        cv.create_text(x + w / 2, y + h / 2, text=label, fill=C.WHITE, font=(COND, px(size, k), "italic"), tags=("hud",))
        self._buttons.append({"key": key, "box": (x, y, x + w, y + h), "img": img, "cmd": cmd})

    def _button_on(self, key: str) -> bool:
        eng = self.engine
        h = eng.human if eng else None
        if key.startswith("preset_"):
            return eng.config.human_preset == PRESETS[int(key.split("_")[1])]
        if key.startswith("spd_"):
            return int(key.split("_")[1]) == self.speed_idx
        if key == "nitro":
            return bool(h and (h.nitro_request or self.vis.get(h.id, {}).get("on_nitro")))
        if key == "pit":
            return bool(h and (h.pit_request or h.pit_targets))
        if key == "grab":
            return bool(h and h.forced_pickups)
        if key == "pause":
            return self.paused
        if key == "zoom_out":
            return self.zoom_mode == "out"
        if key == "zoom_in":
            return self.zoom_mode == "in"
        return False

    def _refresh_buttons(self, force: bool = False):
        for b in self._buttons:
            if b.get("modal"):
                continue
            st = "on" if self._button_on(b["key"]) else ("h" if self._hover == b["key"] else "n")
            if force or self._btn_state.get(b["key"]) != st:
                self._btn_state[b["key"]] = st
                self.canvas.itemconfig(b["img"], image=self._imgs[f"{b['key']}_{st}"])

    # ==================================================================
    # Camera / Zoom
    # ==================================================================
    def _ensure_zoom_plate(self):
        if "plate_in" not in self._imgs and self.plate_img is not None:
            big = self.plate_img.resize(self._plate_in_size, Image.BICUBIC)
            self._imgs["plate_in"] = ImageTk.PhotoImage(big)
        if getattr(self, "_fx_in", None) is None:
            self._fx_in = RaceFX(self.canvas, self._car_len_in, self._road_px_in)

    def _toggle_zoom(self):
        if self.phase in ("idle", "loading"):
            return
        self._set_zoom("in" if self.zoom_mode == "out" else "out")

    def _set_zoom(self, mode: str):
        if mode not in ("out", "in") or self.zoom_mode == mode:
            return
        if self.phase in ("idle", "loading") or self.mapper is None:
            self.zoom_mode = mode
            return
        old_fx = getattr(self, "fx", None)
        if old_fx is not None:
            old_fx.clear()
        for tr in self.trails.values():
            tr.clear()
        self.zoom_mode = mode
        cv = self.canvas
        if mode == "in":
            self._ensure_zoom_plate()
            hv = self.vis.get(self.engine.human.id) if self.engine else None
            if hv is not None:
                self._cam_x, self._cam_y = hv["x"], hv["y"]
            self._cam_t = time.perf_counter()
            self._last_plate_xy = None
            cv.itemconfig("plate", image=self._imgs["plate_in"])
            self._road_px, self._car_len, self.fx = self._road_px_in, self._car_len_in, self._fx_in
            u = self.design_tf.scale * self._s_in
        else:
            self._last_plate_xy = None
            cv.itemconfig("plate", image=self._imgs["plate_out"])
            cv.coords("plate", 0, 0)
            self._road_px, self._car_len, self.fx = self._road_px_out, self._car_len_out, self._fx_out
            u = self.mapper.world.scale
        cv.itemconfig("route_glow", width=max(5, int(8 * u)))
        cv.itemconfig("route", width=max(2, int(3 * u)))
        cv.itemconfig("closed_flash", width=max(6, int(14 * u)))
        cv.itemconfig("beacon", width=max(2, int(3 * u)))
        self._overlay_sig = None
        self._route_sig = None
        if self.phase == "decision" and self.engine and self.engine.pending_decision is not None:
            pts = self.geo.points(self.engine.pending_decision.edge_id)
            tf_dec = self._zoom_plate_and_tf()[2] if mode == "in" else self.mapper.world
            cv.coords("closed_flash", *[c for p in pts for c in tf_dec.pt(*p)])
        self._refresh_buttons(force=True)
        self._render(time.perf_counter())

    def _zoom_plate_and_tf(self) -> Tuple[float, float, WorldTransform]:
        dtf = self.design_tf
        s_in = self._s_in
        w, h = self._size
        nw_in, nh_in = self._plate_in_size
        vx, vy = self._map_center()
        hv = self.vis.get(self.engine.human.id) if self.engine else None
        cx_w = self._cam_x if self._cam_x is not None else (hv["x"] if hv else 0.0)
        cy_w = self._cam_y if self._cam_y is not None else (hv["y"] if hv else 0.0)
        cam_dx = (cx_w * dtf.scale + dtf.ox) * s_in
        cam_dy = (cy_w * dtf.scale + dtf.oy) * s_in
        plate_x = min(float(self.sb_w), max(float(w - nw_in), vx - cam_dx))
        plate_y = min(0.0, max(float(h - nh_in), vy - cam_dy))
        tf = WorldTransform(dtf.scale * s_in, plate_x + dtf.ox * s_in, plate_y + dtf.oy * s_in)
        return plate_x, plate_y, tf

    def _active_camera(self, now: float) -> Tuple[WorldTransform, float, float, bool]:
        if self.zoom_mode != "in":
            return self.mapper.world, 0.0, 0.0, False
        self._ensure_zoom_plate()
        hv = self.vis.get(self.engine.human.id) if self.engine else None
        if hv is not None:
            tx, ty = hv["x"], hv["y"]
            if self._cam_x is None or self._cam_y is None:
                self._cam_x, self._cam_y = tx, ty
            else:
                dt_cam = min(0.1, max(0.0, now - (self._cam_t or now)))
                alpha = min(1.0, dt_cam * 12.0)
                self._cam_x += (tx - self._cam_x) * alpha
                self._cam_y += (ty - self._cam_y) * alpha
        self._cam_t = now
        plate_x, plate_y, tf = self._zoom_plate_and_tf()
        self.canvas.coords("plate", plate_x, plate_y)
        if self._last_plate_xy is None:
            dpx, dpy = 0.0, 0.0
        else:
            dpx, dpy = plate_x - self._last_plate_xy[0], plate_y - self._last_plate_xy[1]
        self._last_plate_xy = (plate_x, plate_y)
        moved = abs(dpx) > 1e-4 or abs(dpy) > 1e-4
        return tf, dpx, dpy, moved

    # ==================================================================
    # Per-frame
    # ==================================================================
    def _render(self, now: float):
        if self.mapper is None or self.engine is None:
            return
        cv, k = self.canvas, self.k
        tf, dpx, dpy, moved = self._active_camera(now)
        if moved:
            if getattr(self, "fx", None):
                for p in self.fx._puffs:
                    p["x"] += dpx
                    p["y"] += dpy
            for r_id, tr in self.trails.items():
                if tr:
                    self.trails[r_id] = deque(((tx + dpx, ty + dpy) for tx, ty in tr), maxlen=tr.maxlen)
            if self.phase == "decision" and self.engine.pending_decision is not None:
                pts = self.geo.points(self.engine.pending_decision.edge_id)
                cv.coords("closed_flash", *[c for p in pts for c in tf.pt(*p)])
        self._render_overlays(tf, force_move=moved)
        self._render_route(tf, force_move=moved)
        pulse = 0.5 + 0.5 * math.sin(now * 6.0)
        spread = self._spread_positions()
        for r in self.engine.racers:
            v = self.vis[r.id]
            wx, wy, hd = spread[r.id]
            sx, sy = tf.pt(wx, wy)
            livery = self.session.drivers[r.id].livery
            key = (livery, self._car_len, int(round(hd / 4.0)) % 90)
            ph = self._car_photos.get(key)
            if ph is None:
                ph = self._car_photos[key] = ImageTk.PhotoImage(rotated_car(livery, self._car_len, hd))
            cv.itemconfig(f"car{r.id}", image=ph, state="hidden" if v["dnf"] else "normal")
            cv.coords(f"car{r.id}", sx, sy)
            ty = sy - self._car_len * 0.55 - 10 * k
            cv.coords(f"tagbg{r.id}", sx - 17 * k, ty - 8 * k, sx + 17 * k, ty + 8 * k)
            cv.coords(f"tagtx{r.id}", sx, ty)
            cv.itemconfig(f"pit{r.id}", state="normal" if v["pitting"] else "hidden")
            cv.coords(f"pit{r.id}", sx, sy + self._car_len * 0.55 + 8 * k)
            # nitro: glowing particle trail along the recent path
            trail = self.trails[r.id]
            a = math.radians(hd)
            tail = (sx - math.cos(a) * self._car_len * 0.48, sy - math.sin(a) * self._car_len * 0.48)
            if v["on_nitro"]:
                trail.appendleft(tail)
            elif trail:
                trail.pop()
            # Nitro is audible for every car: yours loud, opponents' blended lower.
            if v["on_nitro"] and not v.get("_nitro_was", False):
                be = v.get("boost_end")
                sim_left = max(0.15, be - self.sim_t) if be is not None else 4.0
                # Yours is the loud cue; the three bots fire nitro constantly and
                # at a high level that roar buried fuel/pickup cues, so keep it
                # well under the player's mixed by the engine bed.
                vol = 1.0 if r.id == self.engine.human.id else 0.3
                SOUND.play_bounded("nitro_fire", duration=sim_left / SPEEDS[self.speed_idx], volume=vol)
            v["_nitro_was"] = v["on_nitro"]
            fx = getattr(self, "fx", None)
            flame = fx.flame(hd, int(now * 14) + r.id) if (fx and v["on_nitro"] and not v["dnf"]) else None
            if flame is not None:
                fl = fx.flame_len(int(now * 14) + r.id)
                cv.itemconfig(f"flame{r.id}", image=flame, state="normal")
                cv.coords(f"flame{r.id}", tail[0] - math.cos(a) * fl * 0.42, tail[1] - math.sin(a) * fl * 0.42)
            else:
                cv.itemconfig(f"flame{r.id}", state="hidden")
            if fx and not v["dnf"] and self.phase == "racing":
                eid = v.get("edge")
                oily = False
                if eid:
                    e = self.engine.graph.get_edge(eid)
                    oily = e is not None and any(ef.effect_type == "OilSpill" for ef in e.active_effects.values())
                if oily or (self.sim_t < 2.2 and eid):
                    fx.spawn_smoke(r.id, tail[0], tail[1], now, every=0.07 if oily else 0.11)
            for j in range(len(TRAIL_COLORS)):
                tag = f"trail{r.id}_{j}"
                if j < len(trail):
                    x, y = trail[j]
                    rad = max(1.5, self._car_len * 0.17 * (1 - j / len(TRAIL_COLORS)) * (0.8 + 0.4 * pulse))
                    cv.coords(tag, x - rad, y - rad, x + rad, y + rad)
                    cv.itemconfig(tag, state="normal")
                else:
                    cv.itemconfig(tag, state="hidden")
        if getattr(self, "fx", None):
            self.fx.update(now)
        hv = self.vis[self.engine.human.id]
        cp = next((c for c in self.engine.graph.get_checkpoints() if c.checkpoint_order == hv["next_cp"]), None)
        if cp is None and not hv["finished"]:
            cp = self.engine.graph.get_finish_vertex()
        if cp is not None and not hv["finished"]:
            bx, by = tf.pt(cp.x, cp.y)
            r1 = self._road_px * (0.55 + 0.15 * pulse)
            cv.coords("beacon", bx - r1, by - r1, bx + r1, by + r1)
            cv.itemconfig("beacon", state="normal", outline=mix(C.CYAN, C.BLUE_HI, pulse))
        else:
            cv.itemconfig("beacon", state="hidden")
        cv.itemconfig("closed_flash", state="normal" if self.phase == "decision" else "hidden", fill=mix(C.RED, "#ffd0d0", pulse))
        for tag in ("route_glow", "route", "ovl", "closed_flash", "beacon", "smoke", "trail", "car", "cartag", "hud", "radio", "modal"):
            cv.tag_raise(tag)
        self._render_sidebar(now)
        self._render_phase(now)

    def _back_along(self, rid: int, dist: float) -> Tuple[float, float, float]:
        """Point `dist` world units BEHIND car rid, following the roads it is on (never cutting a corner)."""
        v = self.vis[rid]
        path = v.get("path")
        if path is not None and path.length > 1e-6:
            s_ = v.get("frac", 0.0) * path.length - dist
            if s_ >= 0:
                return path.at(s_ / path.length)
            dist, origin = -s_, path.points[0]
        else:
            origin = (v["x"], v["y"])
        gp = getattr(self, "_grid_path", None)
        if gp is not None and gp.length > 1e-6 and math.dist(origin, gp.points[-1]) < 1.0:
            return gp.at(max(0.0, gp.length - dist) / gp.length)
        a = math.radians(v["hd"])
        return origin[0] - math.cos(a) * dist, origin[1] - math.sin(a) * dist, v["hd"]

    def _spread_positions(self) -> Dict[int, Tuple[float, float, float]]:
        """
        Cars that overlap are laid out like a real grid / pack: rows of two side by side (only on
        roads wide enough - single file otherwise), rows spaced along the ROAD itself. The offset
        of every car eases in and out, so cars never snap when they meet or separate.
        Returns {racer id: (x, y, heading)} in world units.
        """
        now = time.perf_counter()
        dt = min(0.1, now - getattr(self, "_spread_t", now))
        self._spread_t = now
        ids = [r.id for r in self.engine.racers if not self.vis[r.id]["dnf"]]
        pos = {rid: (self.vis[rid]["x"], self.vis[rid]["y"]) for rid in self.vis}
        near = 0.8 * self._car_len_out / max(1e-6, self.mapper.world.scale)
        grouped = getattr(self, "_grouped", set())
        # groups with hysteresis: join below `near`, stay together until 1.5 x near
        # Starting grid: rows of two along the road into the start line. During the race cars are
        # NEVER moved backwards or onto another road: only cars on the same road, heading the same way,
        # get a small sideways nudge that keeps them inside the road; otherwise they simply overlap.
        on_grid = self.phase in ("grid", "lights") or (self.sim_t < 0.5 and all(self.vis[r].get("path") is None for r in ids))

        def same_road(a_, b_) -> bool:
            if on_grid:
                return True
            va, vb = self.vis[a_], self.vis[b_]
            if va.get("edge") != vb.get("edge"):
                return False
            if va.get("edge") is None:
                return True                                   # both parked at the same vertex
            dh = abs((va["hd"] - vb["hd"] + 180.0) % 360.0 - 180.0)
            return dh < 35.0

        groups, seen = [], set()
        for rid in ids:
            if rid in seen:
                continue
            grp, stack = [rid], [rid]
            seen.add(rid)
            while stack:
                a_ = stack.pop()
                for o in ids:
                    if o in seen:
                        continue
                    lim = near * (1.4 if (a_ in grouped and o in grouped) else 1.0)
                    if math.dist(pos[a_], pos[o]) < lim and same_road(a_, o):
                        seen.add(o)
                        grp.append(o)
                        stack.append(o)
            groups.append(grp)
        self._grouped = {rid for g_ in groups if len(g_) > 1 for rid in g_}
        rank = {rid: i for i, rid in enumerate(self._order())}
        targets: Dict[int, Tuple[float, float, float]] = {rid: (pos[rid][0], pos[rid][1], self.vis[rid]["hd"]) for rid in self.vis}
        for grp in groups:
            if len(grp) < 2:
                continue
            grp.sort(key=lambda r_: rank.get(r_, r_))           # race leader first (stable lanes)
            road = self.vis[grp[0]].get("road", ROAD_WIDTH["main"])
            two_wide = road >= ROAD_WIDTH["main"] * 0.9
            for j, rid in enumerate(grp):
                x, y, hd = pos[rid][0], pos[rid][1], self.vis[rid]["hd"]
                if on_grid:
                    row, lane = (j // 2, j % 2) if two_wide else (j, 0)
                    lat = (-0.21 + 0.42 * lane) * road if two_wide else 0.0
                    if row:
                        x, y, hd = self._back_along(rid, row * near * 0.95)
                else:
                    # lanes inside the road: |offset| + half a car width stays under half the road width
                    lanes = {2: (-0.17, 0.17), 3: (-0.18, 0.0, 0.18)}.get(len(grp), (-0.18, 0.18))
                    lat = lanes[j % len(lanes)] * road if two_wide else 0.0
                a = math.radians(hd)
                targets[rid] = (x - math.sin(a) * lat, y + math.cos(a) * lat, hd)
        # ease the offset from the car's true position (no snapping)
        off = getattr(self, "_disp_off", {})
        k = min(1.0, dt * 6.0)
        out: Dict[int, Tuple[float, float, float]] = {}
        for rid, (tx, ty, hd) in targets.items():
            bx, by = pos[rid]
            ox, oy = off.get(rid, (tx - bx, ty - by))
            ox += (tx - bx - ox) * k
            oy += (ty - by - oy) * k
            off[rid] = (ox, oy)
            out[rid] = (bx + ox, by + oy, hd)
        self._disp_off = off
        return out

    def _render_route(self, tf: Optional[WorldTransform] = None, force_move: bool = False):
        eng = self.engine
        plan, hv = eng.human_plan, self.vis[eng.human.id]
        sig = (id(plan), len(self.timeline.get(eng.human.id, [])), hv["finished"], self.zoom_mode)
        cv = self.canvas
        tf = tf or self.mapper.world
        if sig != self._route_sig:
            self._route_sig = sig
            wpts: List[Tuple[float, float]] = []
            if plan is not None and plan.is_valid and not hv["finished"]:
                tl = self.timeline.get(eng.human.id, [])
                if tl and tl[-1].kind == "move":
                    wpts.extend(self.geo.path(tl[-1].edge_id, tl[-1].from_vertex).points)
                cur = eng.human.current_vertex
                for e in plan.full_edges[:14]:
                    wpts.extend(self.geo.path(e.id, cur).points)
                    cur = e.to_node if e.from_node == cur else e.from_node
            self._route_world_pts = wpts
        elif not force_move:
            return
        if len(self._route_world_pts) >= 2:
            pts = [c for p in self._route_world_pts for c in tf.pt(*p)]
            cv.coords("route", *pts)
            cv.coords("route_glow", *pts)
        else:
            cv.coords("route", 0, 0, 0, 0)
            cv.coords("route_glow", 0, 0, 0, 0)

    def _render_overlays(self, tf: Optional[WorldTransform] = None, force_move: bool = False):
        g, t = self.engine.graph, self.sim_t
        arriving = set()      # pickups stay visible until the collecting car actually arrives
        for r in self.engine.racers:
            tl = self.timeline[r.id]
            if tl and tl[-1].nitro_collected and t < tl[-1].arrive_time:
                arriving.add(tl[-1].to_vertex)
        sig = tuple((e.id, e.status.value, len(e.active_effects)) for e in g.edges.values() if e.status != EdgeStatus.OPEN or e.active_effects)
        sig += tuple((v.id, v.active or v.id in arriving) for v in g.vertices.values()
                     if v.type in (VertexType.FUEL_STATION, VertexType.NITRO_PICKUP))
        sig += (self.zoom_mode,)
        cv = self.canvas
        tf = tf or self.mapper.world
        if sig == self._overlay_sig:
            if force_move:
                for cid, is_line, wpts, (ox, oy) in self._ovl_items:
                    if is_line:
                        cv.coords(cid, *[c for p in wpts for c in tf.pt(*p)])
                    else:
                        sx, sy = tf.pt(*wpts[0])
                        cv.coords(cid, sx + ox, sy + oy)
            return
        self._overlay_sig = sig
        cv.delete("ovl")
        self._ovl_items = []
        size = max(18, int(self._road_px))
        zm = self.zoom_mode
        for e in g.edges.values():
            if e.status == EdgeStatus.OPEN and not e.active_effects:
                continue
            pts = self.geo.points(e.id)
            flat = [c for p in pts for c in tf.pt(*p)]
            if e.status == EdgeStatus.BLOCKED:
                cid = cv.create_line(*flat, fill=C.RED, width=max(3, int(self._road_px * 0.2)), dash=(8, 6), tags=("ovl",))
                self._ovl_items.append((cid, True, pts, (0.0, 0.0)))
                self._imgs.setdefault(f"ovl_{zm}_barrier", ImageTk.PhotoImage(icon("barrier", int(size * 1.6))))
                for frac in (0.12, 0.88):
                    i0 = int(frac * (len(pts) - 1))
                    i1 = min(len(pts) - 1, i0 + 1) if i0 + 1 < len(pts) else i0 - 1
                    (ax, ay), (bx, by) = tf.pt(*pts[min(i0, i1)]), tf.pt(*pts[max(i0, i1)])
                    rb = self.fx.roadblock(math.degrees(math.atan2(by - ay, bx - ax))) if getattr(self, "fx", None) else None
                    iid = cv.create_image(*tf.pt(*pts[i0]), image=rb or self._imgs[f"ovl_{zm}_barrier"], tags=("ovl",))
                    self._ovl_items.append((iid, False, [pts[i0]], (0.0, 0.0)))
                continue
            kinds = {eff.effect_type for eff in e.active_effects.values()}
            if "OilSpill" in kinds:
                self._imgs.setdefault(f"ovl_{zm}_oil", ImageTk.PhotoImage(icon("oil", int(size * 1.3))))
                wp = pts[len(pts) // 2]
                iid = cv.create_image(*tf.pt(*wp), image=self._imgs[f"ovl_{zm}_oil"], tags=("ovl",))
                self._ovl_items.append((iid, False, [wp], (0.0, 0.0)))
            if "SpeedRestriction" in kinds:
                cid = cv.create_line(*flat, fill="#ffd166", width=max(2, int(self._road_px * 0.12)), dash=(10, 8), tags=("ovl",))
                self._ovl_items.append((cid, True, pts, (0.0, 0.0)))
                self._imgs.setdefault(f"ovl_{zm}_slow", ImageTk.PhotoImage(icon("slow", size)))
                for frac in (0.2, 0.8):
                    wp = pts[int(frac * (len(pts) - 1))]
                    iid = cv.create_image(*tf.pt(*wp), image=self._imgs[f"ovl_{zm}_slow"], tags=("ovl",))
                    self._ovl_items.append((iid, False, [wp], (0.0, 0.0)))
        for v in g.vertices.values():
            x, y = tf.pt(v.x, v.y)
            if v.type == VertexType.FUEL_STATION and not v.active:
                self._imgs.setdefault(f"ovl_{zm}_fuel_off", ImageTk.PhotoImage(icon("fuel", size, "off")))
                self._imgs.setdefault(f"ovl_{zm}_fuel_bar", ImageTk.PhotoImage(icon("barrier", int(size * 1.3))))
                id1 = cv.create_image(x, y - size * 0.25, image=self._imgs[f"ovl_{zm}_fuel_off"], tags=("ovl",))
                id2 = cv.create_image(x, y + size * 0.45, image=self._imgs[f"ovl_{zm}_fuel_bar"], tags=("ovl",))
                self._ovl_items.append((id1, False, [(v.x, v.y)], (0.0, -size * 0.25)))
                self._ovl_items.append((id2, False, [(v.x, v.y)], (0.0, size * 0.45)))
            elif v.type == VertexType.NITRO_PICKUP and (v.active or v.id in arriving):
                self._imgs.setdefault(f"ovl_{zm}_nitro", ImageTk.PhotoImage(icon("pad", int(size * 1.5))))
                iid = cv.create_image(x, y, image=self._imgs[f"ovl_{zm}_nitro"], tags=("ovl",))
                self._ovl_items.append((iid, False, [(v.x, v.y)], (0.0, 0.0)))

    def _order(self) -> List[int]:
        def key(rid):
            v = self.vis[rid]
            if v["dnf"]:
                return (2, 0, 0, 0, rid)
            if v["finished"]:
                return (0, v["finish_t"], 0, 0, rid)
            last = max(v["passages"].values()) if v["passages"] else 0.0
            return (1, -v["laps"], -v["cps"], last, rid)
        return sorted(self.vis.keys(), key=key)

    def _gap_text(self, rid: int, leader: int) -> str:
        v, L = self.vis[rid], self.vis[leader]
        if v["dnf"]:
            return "OUT"
        if v["pitting"]:
            return "PIT"
        if rid == leader:
            return "WINNER" if v["finished"] else "LEADER"
        if v["finished"] and L["finished"]:
            return f"+{v['finish_t'] - L['finish_t']:.1f}"
        total = max(1, self.engine.total_mandatory_checkpoints)
        if L["cps"] - v["cps"] >= total:
            return f"+{(L['cps'] - v['cps']) // total} LAP"
        if v["passages"]:
            kk = max(v["passages"], key=lambda q: v["passages"][q])
            if kk in L["passages"]:
                return f"+{max(0.0, v['passages'][kk] - L['passages'][kk]):.1f}"
        return ""

    def _render_sidebar(self, now: float):
        cv, eng = self.canvas, self.engine
        laps = eng.config.total_laps
        lead = max(v["laps"] for v in self.vis.values())
        done = all(v["finished"] or v["dnf"] for v in self.vis.values())
        cur = min(laps, lead + 1)
        cv.itemconfig("lap_big", text="FINISHED" if done else ("FINAL LAP" if cur == laps and laps > 1 else f"LAP {cur} / {laps}"))
        m = int(self.sim_t // 60)
        cv.itemconfig("clock", text=f"{m:02d}:{self.sim_t - m * 60:04.1f}")
        cv.itemconfig("clock_sub", text="PAUSED" if self.paused else f"{int(SPEEDS[self.speed_idx])}x SPEED")
        order = self._order()
        hid = eng.human.id
        for i, rid in enumerate(order):
            row, d = self._rows[i], self.session.drivers[rid]
            cv.itemconfig(row["bg"], image=self._imgs["row_me" if rid == hid else "row"])
            cv.itemconfig(row["pos"], text=str(i + 1), fill=C.GOLD if i == 0 else C.WHITE)
            cv.itemconfig(row["car"], image=self._row_cars[rid])
            cv.itemconfig(row["code"], text=d.code)
            gap = self._gap_text(rid, order[0])
            cv.itemconfig(row["gap"], text=gap, fill=C.RED if gap == "OUT" else (C.GREEN if gap == "PIT" else (C.GOLD if gap in ("LEADER", "WINNER") else C.TEXT)))
        hv = self.vis[hid]
        cv.itemconfig("t_pos", text=f"P{order.index(hid) + 1}")
        nxt = "FINISH" if hv["next_cp"] > eng.total_mandatory_checkpoints else f"CP {hv['next_cp']}"
        cv.itemconfig("t_sub", text="FINISHED" if hv["finished"] else
                      f"LAP {min(laps, hv['laps'] + 1)}/{laps}  ·  NEXT {nxt}  ·  {eng.config.human_preset.value.upper()}")
        fuel = max(0.0, hv["fuel"])
        x0, x1, fy, r = self._fuel_bar
        cv.coords("fuel_bar", x0, fy - r, x0 + (x1 - x0) * min(1.0, fuel / 100.0), fy + r)
        cv.itemconfig("fuel_bar", fill=C.GREEN if fuel > 50 else (C.AMBER if fuel > 25 else C.RED))
        cv.itemconfig("t_fuel", text=f"{fuel:.0f}")
        for j, it in enumerate(self._nos):
            cv.itemconfig(it, image=self._imgs["nos_on" if j < hv["nitro"] else "nos_off"])
        cv.itemconfig("t_plan", text=self._plan_text())
        items = self.feed[-len(self._feed_slots):][::-1]
        for j, slot in enumerate(self._feed_slots):
            if j < len(items):
                it = items[j]
                for kk in slot:
                    cv.itemconfig(slot[kk], state="normal")
                cv.itemconfig(slot["stripe"], fill=it["color"])
                cv.itemconfig(slot["ic"], image=self._feed_icons.get(it["icon"], self._feed_icons["flag"]))
                cv.itemconfig(slot["cat"], text=it["cat"], fill=it["color"])
                cv.itemconfig(slot["tx"], text=it["text"])
            else:
                for kk in slot:
                    cv.itemconfig(slot[kk], state="hidden")
        show = bool(self._radio) and now - self._radio_t < 6.0
        for item in cv.find_withtag("radio"):
            cv.itemconfig(item, state="normal" if show else "hidden")
        cv.itemconfig("radio_tx", text=self._radio)
        self._refresh_buttons()

    def _plan_text(self) -> str:
        eng, h = self.engine, self.engine.human
        if eng.is_done(h):
            return ""
        if self.vis[h.id]["on_nitro"]:
            return "NITRO BOOST!"
        if h.nitro_request:
            return "NITRO ARMED"
        if h.skip_fuel_lap == h.laps_completed:
            return "PIT SKIPPED  (P TO UNDO)"
        if h.pit_targets:
            return f"PIT THIS LAP  +{next(iter(h.pit_targets.values())):.0f}  (P SKIPS)"
        if eng.pit_plan is not None and eng.pit_plan.feasible:
            later = [i for i, d in enumerate(eng.pit_plan.lap_targets) if d]
            return f"PIT ON LAP {h.laps_completed + later[0] + 1}" if later else "NO PIT NEEDED"
        return "LOW FUEL"

    # ==================================================================
    # Overlays (centred on the map area)
    # ==================================================================
    def _map_center(self) -> Tuple[float, float]:
        w, h = self._size
        return (self.sb_w + w) / 2, h / 2

    def _panel(self, key, cx, cy, w, h, alpha=225):
        self._imgs[key] = ImageTk.PhotoImage(glass(int(w), int(h), alpha, 14))
        return self.canvas.create_image(cx, cy, image=self._imgs[key], tags=("modal",))

    def _modal_button(self, key, x, y, w, h, label, cmd, style="primary", size=17, nav=False):
        self._imgs[key] = self._btn_photo(style, w, h)
        img = self.canvas.create_image(x, y, image=self._imgs[key], anchor="nw", tags=("modal",))
        if label:
            self.canvas.create_text(x + w / 2, y + h / 2, text=label, fill=C.WHITE, font=(COND, px(size, self.k), "italic"), tags=("modal",))
        self._buttons.append({"key": key, "box": (x, y, x + w, y + h), "img": img, "cmd": cmd, "modal": True,
                              "style": style, "w": int(w), "h": int(h), "nav": nav})

    def _clear_modal(self):
        self.canvas.delete("modal")
        self._buttons = [b for b in self._buttons if not b.get("modal")]
        self._menu_focus = 0

    # ---------------- keyboard focus for the in-race menus -------------------
    def _nav_buttons(self) -> List[Dict[str, Any]]:
        return [b for b in self._buttons if b.get("modal") and b.get("nav")]

    def _refresh_modal_focus(self) -> None:
        mods = self._nav_buttons()
        if not mods:
            return
        self._menu_focus %= len(mods)
        for i, b in enumerate(mods):
            photo = self._btn_photo(b["style"], b["w"], b["h"], hover=(i == self._menu_focus))
            self.canvas.itemconfig(b["img"], image=photo)

    def _menu_move(self, delta: int) -> None:
        """Up/Left and Down/Right move the highlight inside the open race menu."""
        if not (self._menu_open or self._sound_open):
            return
        mods = self._nav_buttons()
        if not mods:
            return
        self._menu_focus = (self._menu_focus + delta) % len(mods)
        SOUND.play("ui_hover", 0.35)
        self._refresh_modal_focus()

    def _menu_activate(self) -> bool:
        """Enter opens the highlighted menu option; False when no race menu is open."""
        if not (self._menu_open or self._sound_open):
            return False
        mods = self._nav_buttons()
        if not mods:
            return False
        self._menu_focus %= len(mods)
        button = mods[self._menu_focus]
        SOUND.play("ui_click")
        button["cmd"]()
        return True

    def _build_grid_prompt(self):
        self._clear_modal()
        k = self.k
        cx, cy = self._map_center()
        self._panel("grid_panel", cx, cy, 520 * k, 150 * k)
        self.canvas.create_text(cx, cy - 30 * k, text="CARS ON THE GRID", fill=C.WHITE, font=(COND, px(34, k), "italic"), tags=("modal",))
        self.canvas.create_text(cx, cy + 26 * k, text="PRESS ENTER", fill=C.CYAN, font=(COND, px(18, k), "italic"), tags=("modal", "grid_go"))

    def _start_lights(self):
        self.phase = "lights"
        self._lights_t0 = time.perf_counter()
        # Ignition cue: ends exactly when the lights go out and the engine loop takes over.
        SOUND.play_bounded("engine_start", duration=3.4, volume=0.3)
        self._build_lights()

    def _build_lights(self):
        self._clear_modal()
        k = self.k
        cx, _ = self._map_center()
        y = 90 * k
        self._panel("lights_panel", cx, y, 400 * k, 100 * k, 235)
        self._lamps = []
        for i in range(5):
            lx, r = cx - 2 * 66 * k + i * 66 * k, 22 * k
            self.canvas.create_oval(lx - r - 4, y - r - 4, lx + r + 4, y + r + 4, fill="#11141b", outline="#252a35", tags=("modal",))
            self._lamps.append(self.canvas.create_oval(lx - r, y - r, lx + r, y + r, fill="#2a0d10", outline="", tags=("modal",)))
        self.canvas.create_text(cx, y + 76 * k, text="", fill=C.WHITE, font=(COND, px(30, k), "italic"), tags=("modal", "lights_txt"))

    def _build_decision(self):
        eng = self.engine
        dec = eng.pending_decision
        if dec is None or self.mapper is None:
            return
        self._clear_modal()
        cv, k = self.canvas, self.k
        pts = self.geo.points(dec.edge_id)                       # flash the closed road itself
        tf_dec = self._zoom_plate_and_tf()[2] if self.zoom_mode == "in" else self.mapper.world
        cv.coords("closed_flash", *[c for p in pts for c in tf_dec.pt(*p)])
        cx, cy = self._map_center()
        pw = 640 * k
        ph = 120 * k + len(dec.options) * 74 * k
        self._panel("dec_panel", cx, cy, pw, ph, 235)
        x0, y0 = cx - pw / 2, cy - ph / 2
        self._imgs["dec_icon"] = ImageTk.PhotoImage(icon("barrier", int(56 * k)))
        cv.create_image(x0 + 50 * k, y0 + 48 * k, image=self._imgs["dec_icon"], tags=("modal",))
        cv.create_text(x0 + 92 * k, y0 + 30 * k, anchor="w", text="ROAD CLOSED AHEAD", fill=C.RED, font=(SEMI, px(12, k)), tags=("modal",))
        cv.create_text(x0 + 92 * k, y0 + 58 * k, anchor="w", text=self._label_for_edge(dec.edge_id).upper(), fill=C.WHITE,
                       font=(COND, px(24, k), "italic"), width=pw - 200 * k, tags=("modal",))
        cv.create_text(x0 + pw - 24 * k, y0 + 30 * k, anchor="e", text="", fill=C.AMBER, font=(REG, px(13, k)), tags=("modal", "dec_timer"))
        for i, o in enumerate(dec.options):
            oy = y0 + 96 * k + i * 74 * k
            ox, ow, oh = x0 + 28 * k, pw - 56 * k, 64 * k
            self._modal_button(f"opt_{o.key}", ox, oy, ow, oh, "", (lambda kk=o.key: self._resolve(kk)),
                               style="primary" if o.recommended else "dark")
            cv.create_text(ox + oh * 0.95, oy + oh / 2, text=str(i + 1), fill=C.WHITE, font=(COND, px(28, k), "italic"), tags=("modal",))
            cv.create_text(ox + oh * 1.45, oy + oh / 2, anchor="w", text=o.label, fill=C.WHITE, font=(COND, px(19, k), "italic"), tags=("modal",))
            stats = (f"{o.time:.0f}s  ·  {o.distance:.0f}m  ·  {o.fuel:.1f} fuel  ·  COST {o.cost:.3f}"
                     if o.key != "hold" else f"WAIT {o.time:.0f}s")
            cv.create_text(ox + ow - oh * 1.15, oy + oh / 2, anchor="e", text=stats, fill=C.CYAN, font=(REG, px(13, k)), tags=("modal",))

    def _build_finish(self):
        self._clear_modal()
        cv, k = self.canvas, self.k
        order = self._order()
        winner = self.session.drivers[order[0]]
        cx, cy = self._map_center()
        self._panel("fin_panel", cx, cy, 560 * k, 230 * k, 235)
        self._imgs["fin_car"] = ImageTk.PhotoImage(car_side(winner.livery, int(220 * k)))
        cv.create_image(cx, cy - 56 * k, image=self._imgs["fin_car"], tags=("modal",))
        title = "YOU WIN!" if winner.code == "YOU" else f"{winner.name.upper()} WINS"
        cv.create_text(cx, cy + 10 * k, text=title, fill=C.WHITE, font=(COND, px(32, k), "italic"), tags=("modal",))
        hp = order.index(self.engine.human.id) + 1
        cv.create_text(cx, cy + 40 * k, text=f"YOU FINISHED P{hp}", fill=C.CYAN, font=(SEMI, px(12, k)), tags=("modal",))
        self._modal_button("opt_results", cx - 140 * k, cy + 58 * k, 280 * k, 48 * k, "RACE RESULTS", self._go_results)

    def _build_menu(self):
        self._clear_modal()
        cv, k = self.canvas, self.k
        cx, cy = self._map_center()
        self._panel("menu_panel", cx, cy, 380 * k, 480 * k, 240)
        cv.create_text(cx, cy - 196 * k, text="PAUSED", fill=C.WHITE, font=(COND, px(40, k), "italic"), tags=("modal",))
        rows = (
            ("RESUME", self._toggle_menu),
            ("RESTART RACE", self._restart),
            ("SOUND OPTIONS", self._open_sound_menu),
            ("MANUAL", lambda: self._open_extra("manual")),
            ("CONTROLS", lambda: self._open_extra("controls")),
            ("MAIN MENU", self._retire),
        )
        for i, (label, cmd) in enumerate(rows):
            self._modal_button(f"opt_menu{i}", cx - 140 * k, cy - 148 * k + i * 54 * k, 280 * k, 44 * k, label, cmd,
                               style="primary" if i == 0 else "dark", nav=True)
        self._menu_focus = 0
        self._refresh_modal_focus()

    def _open_sound_menu(self):
        self._menu_open = True
        self._sound_open = True
        self._menu_focus = 0
        self._sync_engine_audio()
        self._build_sound_menu()

    def _build_sound_menu(self):
        """In-race mix panel: a level track per channel, opened from the pause menu."""
        self._clear_modal()
        cv, k = self.canvas, self.k
        cx, cy = self._map_center()
        self._panel("snd_panel", cx, cy, 540 * k, 380 * k, 245)
        cv.create_text(cx, cy - 148 * k, text="SOUND OPTIONS", fill=C.WHITE,
                       font=(COND, px(34, k), "italic"), tags=("modal",))
        cv.create_line(cx - 210 * k, cy - 122 * k, cx + 210 * k, cy - 122 * k,
                       fill="#2a3a52", tags=("modal",))
        cv.create_text(cx, cy - 102 * k, text="RACE MIX", fill=C.GOLD,
                       font=(SEMI, px(9, k)), tags=("modal",))
        self._snd_vals = []
        self._snd_fills = []
        for i, label in enumerate(("MUSIC", "SFX")):
            ry = cy - 52 * k + i * 56 * k
            cv.create_text(cx - 246 * k, ry, anchor="w", text=label, fill=C.TEXT,
                           font=(SEMI, px(13, k)), tags=("modal",))
            self._modal_button(f"snd_m{i}", cx - 84 * k, ry - 18 * k, 40 * k, 36 * k, "\u2212",
                               lambda ii=i: self._snd_adjust(ii, -VOLUME_STEP), style="dark", size=18, nav=True)
            tx0, tw, th = cx - 34 * k, 130 * k, 10 * k
            ty = ry - th / 2
            cv.create_rectangle(tx0, ty, tx0 + tw, ty + th, fill="#101827", outline="", tags=("modal",))
            for frac in (0.25, 0.5, 0.75):
                tx = tx0 + tw * frac
                cv.create_line(tx, ty - 2 * k, tx, ty + th + 2 * k, fill="#22304a", tags=("modal",))
            vol = SOUND.music_volume if i == 0 else SOUND.sfx_volume
            fill = cv.create_rectangle(tx0, ty, tx0 + max(1.0, tw * vol), ty + th,
                                       fill=C.CYAN, outline="", tags=("modal",))
            self._snd_fills.append((fill, tx0, ty, tw, th))
            self._modal_button(f"snd_p{i}", cx + 106 * k, ry - 18 * k, 40 * k, 36 * k, "+",
                               lambda ii=i: self._snd_adjust(ii, VOLUME_STEP), style="dark", size=18, nav=True)
            self._snd_vals.append(cv.create_text(cx + 246 * k, ry, anchor="e", text=self._snd_text(i),
                                                 fill=C.WHITE, font=(COND, px(26, k), "italic"),
                                                 tags=("modal",)))
        cv.create_text(cx, cy + 42 * k, text="RACE MUSIC PLAYS AT 20%   \u00b7   M  MUTES   \u00b7   ESC  BACK",
                       fill=C.MUTED, font=(SEMI, px(9, k)), tags=("modal",))
        self._modal_button("snd_mute", cx - 140 * k, cy + 66 * k, 280 * k, 40 * k, self._snd_mute_text(),
                           self._snd_mute, style="dark", size=13, nav=True)
        self._modal_button("snd_back", cx - 110 * k, cy + 126 * k, 220 * k, 40 * k, "BACK",
                           self._close_sound_menu, style="primary", size=15, nav=True)
        self._refresh_modal_focus()

    def _snd_text(self, idx: int) -> str:
        vol = SOUND.music_volume if idx == 0 else SOUND.sfx_volume
        return f"{int(round(vol * 100))}%"

    def _snd_mute_text(self) -> str:
        return "SOUND MUTED" if SOUND.muted else "SOUND ON"

    def _snd_adjust(self, idx: int, delta: float):
        if idx == 0:
            SOUND.adjust_music(delta)
        else:
            SOUND.adjust_sfx(delta)
        vol = SOUND.music_volume if idx == 0 else SOUND.sfx_volume
        if idx < len(self._snd_vals):
            self.canvas.itemconfig(self._snd_vals[idx], text=self._snd_text(idx))
        if idx < len(self._snd_fills):
            fill, tx0, ty, tw, th = self._snd_fills[idx]
            self.canvas.coords(fill, tx0, ty, tx0 + max(1.0, tw * vol), ty + th)

    def _snd_mute(self):
        focus = self._menu_focus
        SOUND.toggle_mute()
        self._build_sound_menu()
        self._menu_focus = focus
        self._refresh_modal_focus()

    def _close_sound_menu(self):
        self._sound_open = False
        self._build_menu()

    def _open_extra(self, name: str):
        """Open the manual/controls pages, returning to this paused race."""
        self._menu_open = False
        self._sound_open = False
        self._clear_modal()
        self.paused = True
        self._stop_loop()
        SOUND.stop_loop("engine")
        SOUND.stop_loop("other_engines")
        self.app.show_screen(name, back_to="racing")

    def _render_phase(self, now: float):
        cv = self.canvas
        if self.phase == "lights" and self._lamps:
            t = now - self._lights_t0
            lit = min(5, int(t / 0.65) + 1) if t < 3.4 else 0
            if lit > getattr(self, "_lit_prev", 0):
                SOUND.play("lights_beep")
            self._lit_prev = lit
            for i, lamp in enumerate(self._lamps):
                cv.itemconfig(lamp, fill="#ff2236" if i < lit else "#2a0d10")
            if t >= 3.4:
                cv.itemconfig("lights_txt", text="GO GO GO!")
                SOUND.play("lights_go")
                SOUND.loop("engine", "engine_loop", ENGINE_VOLUME)
                SOUND.loop("other_engines", "other_engines", OTHER_CARS_VOLUME)
                self.phase = "racing"
                self._push_feed("START", "LIGHTS OUT", C.GREEN, "flag")
        elif self.phase == "racing" and self._lamps and self.sim_t > 4:
            self._clear_modal()
            self._lamps = []
        if self.phase == "decision" and self.engine.pending_decision is not None:
            cv.itemconfig("dec_timer", text=f"{max(0.0, 12.0 - (now - self._decision_t0)):0.0f}s")
        if self.phase == "grid":
            cv.itemconfig("grid_go", fill=mix(C.CYAN, C.WHITE, 0.5 + 0.5 * math.sin(now * 4)))

    # ==================================================================
    # Commands
    # ==================================================================
    def _on_enter(self):
        if self._menu_open or self._sound_open:
            self._menu_activate()
            return
        if self.phase == "grid":
            self._start_lights()
        elif self.phase == "finished":
            self._go_results()
        elif self.phase == "decision" and self.engine.pending_decision:
            dec = self.engine.pending_decision
            self._resolve(next((o for o in dec.options if o.recommended), dec.options[0]).key)

    def _key_number(self, n: int):
        if self.phase == "decision" and self.engine.pending_decision:
            opts = self.engine.pending_decision.options
            if 1 <= n <= len(opts):
                self._resolve(opts[n - 1].key)
        elif not self._menu_open and 1 <= n <= 4:
            self._cmd_preset(PRESETS[n - 1])

    def _cmd_preset(self, preset: CostPreset):
        if not self.engine or self.phase == "finished" or self.engine.config.human_preset == preset:
            return
        self.engine.set_human_preset(preset)
        self._route_sig = None
        self._say(f"Copy, {preset.value.lower()} mode. Strategy updated.")

    def _cmd_nitro(self):
        if not self.engine or self.phase not in ("racing", "grid", "lights"):
            return
        res = self.engine.fire_nitro_now(self.sim_t)
        h = self.engine.human
        if res == "fired":
            self.vis[h.id]["nitro"] = max(0, self.vis[h.id]["nitro"] - 1)
            self._push_feed("YOU", "NITRO!", C.PURPLE, "nitro")
        elif res == "armed":
            self._say("Nitro armed - it fires as you pull away.")
        else:
            self._say("No nitro left - grab a bottle on track." if h.nitro_charges <= 0 else "Not enough fuel for nitro.")

    def _cmd_grab(self):
        """GRAB NITRO: detour through the nearest active nitro pickup this lap (your call, not the planner's)."""
        if not self.engine or self.phase not in ("racing", "grid", "lights"):
            return
        v, info = self.engine.request_pickup()
        self._route_sig = None
        if v is None:
            self._say("Nitro tank is full - three charges." if info == "full" else "No nitro pickup available this lap.")
        else:
            net = 2.0 - float(info)
            verdict = f"net gain {net:.1f}s" if net > 0 else f"that costs us about {-net:.0f}s overall"
            self._say(f"Copy, grabbing nitro at pickup {v}. Detour {float(info):.0f}s, a charge saves 2s - {verdict}.")
            self._push_feed("YOU", f"DETOUR TO NITRO {v}", C.PURPLE, "nitro")

    def _cmd_pit(self):
        """P: pit this lap - or, if a stop is already planned (or skipped), skip / restore it."""
        eng = self.engine
        if not eng or self.phase not in ("racing", "grid", "lights"):
            return
        h = eng.human
        self._route_sig = None
        if h.pit_targets or h.skip_fuel_lap == h.laps_completed:
            skipping, verdict = eng.skip_pit()
            if not skipping:
                self._say("Copy, pit stop is back on.")
                return
            self._push_feed("YOU", "PIT STOP SKIPPED", C.AMBER, "fuel")
            self._say({"lap_short": "Skipping the stop - but we won't make the end of the lap on this fuel. We'll run dry!",
                       "race_short": "Skipping it. Fuel is fine to the lap line, we'll need a stop next lap.",
                       "ok": "Skipping the stop. Enough fuel to the flag, push!"}[verdict])
            return
        st = eng.request_pit()
        self._say("No fuel station reachable this lap." if st is None else "Box, box! Pit stop this lap.")

    def _resolve(self, key: str):
        eng = self.engine
        if eng is None or eng.pending_decision is None:
            return
        opt = next((o for o in eng.pending_decision.options if o.key == key), None)
        eng.resolve_decision(key)
        SOUND.stop_loop("road_closed")
        self._route_sig = None
        self._clear_modal()
        self.phase = "racing"
        self._sync_engine_audio()
        if opt is not None:
            self._say(f"Understood: {opt.label.lower()}.")

    def _sync_engine_audio(self):
        """Engine beds play only while the race is actually running.

        Pausing, the pause menu, the route-call screen and the finish all cut
        them, and they come back exactly where the race resumes.
        """
        racing = (self.phase == "racing" and not self.paused
                  and not self._menu_open and not self._sound_open)
        if racing:
            SOUND.loop("engine", "engine_loop", ENGINE_VOLUME)
            SOUND.loop("other_engines", "other_engines", OTHER_CARS_VOLUME)
        else:
            SOUND.stop_loop("engine")
            SOUND.stop_loop("other_engines")

    def _toggle_pause(self):
        if self._sound_open:
            return
        if self.phase in ("racing", "decision"):
            self.paused = not self.paused
            self._sync_engine_audio()

    def _set_speed(self, kk: int):
        self.speed_idx = kk

    def _on_escape(self):
        if self._sound_open:
            self._close_sound_menu()
        else:
            self._toggle_menu()

    def _toggle_menu(self):
        if self.phase in ("idle", "loading"):
            return
        self._menu_open = not self._menu_open
        if self._menu_open:
            self.canvas.focus_set()
            self._build_menu()
        else:
            self._clear_modal()
            {"grid": self._build_grid_prompt, "lights": self._build_lights, "decision": self._build_decision,
             "finished": self._build_finish}.get(self.phase, lambda: None)()
        self._sync_engine_audio()

    def _restart(self):
        self._menu_open = False
        self.start(self.session)

    def _retire(self):
        self._menu_open = False
        self._stop_loop()
        self.app.show_screen("menu")

    def _go_results(self):
        if self.phase != "finished":
            return
        self._stop_loop()
        self.session.record_round(self.engine._finalize_results())
        self.app.show_screen("results")

    # ==================================================================
    # Mouse
    # ==================================================================
    def _hit(self, x, y) -> Optional[Dict]:
        modal_only = self.phase in ("decision", "finished") or self._menu_open or self._sound_open
        for b in reversed(self._buttons):
            if modal_only and not b.get("modal"):
                continue
            x0, y0, x1, y1 = b["box"]
            if x0 <= x <= x1 and y0 <= y <= y1:
                return b
        return None

    def _on_click(self, event):
        self.canvas.focus_set()
        b = self._hit(event.x, event.y)
        if b is not None:
            SOUND.play("ui_click")
            b["cmd"]()
        elif self.phase == "grid":
            self._start_lights()

    def _on_motion(self, event):
        b = self._hit(event.x, event.y)
        key = b["key"] if b else None
        if key != self._hover:
            self._hover = key
            self.canvas.configure(cursor="hand2" if b else "")
            if b:
                SOUND.play("ui_hover", 0.35)

    # ==================================================================
    def _push_feed(self, cat: str, text: str, color: str, ico: str):
        self.feed.append({"cat": cat, "text": text, "color": color, "icon": ico, "sim_t": self.sim_t})
        self.feed = self.feed[-30:]

    def _say(self, text: str):
        self._radio = text
        self._radio_t = time.perf_counter()
        SOUND.play("radio_blip", 0.6, min_gap=0.8)
