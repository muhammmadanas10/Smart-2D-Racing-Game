"""
Screen 1: Main Menu
High-impact diagonal-split arcade/rally racing hub matching the exact Apex Rush
Grand Prix reference artwork (NewUImainscreen.jfif) with smooth, non-blocking
interactive controls:
- Left dark diagonal panel:
    * Top-left: "APEX RUSH GRAND PRIX" crest
    * Active slanted electric-blue bar with white circuit icon gliding across options
    * Clean condensed bold-italic navigation options:
      START CHAMPIONSHIP, QUICK RACE, TRACK EXPLORER, ALGORITHM LAB,
      CHAMPIONSHIP DASHBOARD, CONTROLS, MANUAL, QUIT
    * Bottom-left: Subtle Race Distance toggle (1 / 2 / 3 Laps)
- Right dynamic action scene:
    * Hyper-real NFSMW BMW M3 GTR tearing forward with chase pack & sunlit debris
    * Subtle pulsing angel-eye headlight halos (~10 FPS, zero resize/hover stalls)
"""

from __future__ import annotations
import math
import os
import tkinter as tk
from typing import Dict, Any, List, Tuple, Optional, Callable, TYPE_CHECKING
from PIL import Image, ImageDraw, ImageFilter, ImageTk

from src.gui.sound import SOUND, VOLUME_STEP, track_art

if TYPE_CHECKING:
    from src.gui.app import SmartRacingApp


class MainMenuScreen(tk.Frame):
    """Diagonal-split Main Menu powered by clean extracted plates and passive hit-testing."""

    FONT_MENU_BASE = ("Bahnschrift SemiBold Condensed", 18, "italic")
    FONT_LAPS_TITLE = ("Bahnschrift SemiBold", 9)
    FONT_LAPS_VAL = ("Bahnschrift SemiBold", 10)
    FONT_MODAL_TITLE = ("Bahnschrift SemiBold", 18)
    FONT_MODAL_HEAD = ("Bahnschrift SemiBold", 11)
    FONT_MODAL_BODY = ("Segoe UI", 10)

    # Normalized row centers (v = y / 1536) measured from NewUImainscreen.jfif (2752x1536)
    _ROW_VS: Tuple[float, ...] = (0.346, 0.421, 0.478, 0.535, 0.592, 0.650, 0.707, 0.764, 0.821)
    _IDLE_U: float = 0.108
    _BAR_NORM_X1: float = 212 / 2752.0
    _BAR_NORM_Y1: float = 468 / 1536.0
    _BAR_NORM_W: float = 762 / 2752.0
    _BAR_NORM_H: float = 126 / 1536.0
    _BAR_TEXT_OFFSET_U: float = 208 / 2752.0

    def __init__(self, parent: tk.Widget, app: SmartRacingApp):
        super().__init__(parent, bg="#0a0d14")
        self.app = app

        self.selected_laps: int = 2
        self._hovered_idx: Optional[int] = None
        self._active_visual_idx: int = 0
        self._rules_open: bool = False
        self._sound_open: bool = False
        self._sound_items: Dict[str, Any] = {}
        self._sound_bg_photo: Optional[ImageTk.PhotoImage] = None
        self._sound_panel_photo: Optional[ImageTk.PhotoImage] = None
        self._sound_card_photo: Optional[ImageTk.PhotoImage] = None
        self._sound_card_size: Tuple[int, int] = (0, 0)
        self._anim_tick: int = 0
        self._anim_timer: Optional[str] = None
        self._resize_job: Optional[str] = None
        self._current_cursor: str = ""

        # Raw source PIL images
        self._raw_bg: Optional[Image.Image] = None
        self._raw_bar: Optional[Image.Image] = None

        # Cached Tkinter PhotoImages
        self._bg_photo: Optional[ImageTk.PhotoImage] = None
        self._bar_photo: Optional[ImageTk.PhotoImage] = None
        self._glow_photos: List[ImageTk.PhotoImage] = []
        self._modal_bg_photo: Optional[ImageTk.PhotoImage] = None

        # Persistent Canvas item IDs
        self._bg_item: Optional[int] = None
        self._bar_item: Optional[int] = None
        self._glare_l_item: Optional[int] = None
        self._glare_r_item: Optional[int] = None

        self._btn_groups: List[Dict[str, Any]] = []
        self._lap_lbl_item: Optional[int] = None
        self._lap_items: List[Dict[str, Any]] = []
        self._modal_items: List[int] = []

        self._cached_w: int = 0
        self._cached_h: int = 0
        self._hl_l_pos: Tuple[float, float] = (900.0, 440.0)
        self._hl_r_pos: Tuple[float, float] = (1035.0, 424.0)

        # Full-bleed Canvas
        self.canvas = tk.Canvas(self, bg="#0a0d14", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self._load_assets()
        self._build_nav_definitions()
        self._init_canvas_scene()

        # Passive canvas hit-testing avoids Tkinter <Enter>/<Leave> item re-entrancy freezes
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.bind_all("<Escape>", self._on_escape)
        for _key in ("<Up>", "<Left>"):
            self.bind_all(_key, lambda e: self._on_nav_key(-1), add="+")
        for _key in ("<Down>", "<Right>"):
            self.bind_all(_key, lambda e: self._on_nav_key(1), add="+")
        for _key in ("<Return>", "<KP_Enter>", "<space>"):
            self.bind_all(_key, self._on_nav_activate, add="+")

        # Render initial default geometry without activating background timer until on_show()
        self._layout_scene(1200, 800)

    def _load_assets(self):
        """Loads the cleaned NewUImainscreen base plate, active blue highlight bar, and halos."""
        ui_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "assets", "ui"
        )

        for fname in ("menu_base_clean.png", "NewUImainscreen.jfif", "menu_bg_action.jpg"):
            p = os.path.join(ui_dir, fname)
            if os.path.exists(p):
                try:
                    self._raw_bg = Image.open(p).convert("RGB")
                    break
                except Exception:
                    pass

        bar_p = os.path.join(ui_dir, "menu_active_bar.png")
        if os.path.exists(bar_p):
            try:
                self._raw_bar = Image.open(bar_p).convert("RGBA")
                self._bar_photo = ImageTk.PhotoImage(self._raw_bar)
            except Exception:
                pass

        # Pre-render 6 subtle angel-eye headlight pulse halos
        for step in range(6):
            intensity = 0.35 + 0.65 * (step / 5.0)
            gw, gh = 56, 36
            gl = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
            gd = ImageDraw.Draw(gl)
            gd.ellipse([8, 6, gw - 8, gh - 6], fill=(195, 238, 255, int(115 * intensity)))
            gd.ellipse([17, 11, gw - 17, gh - 11], fill=(255, 255, 255, int(195 * intensity)))
            gl = gl.filter(ImageFilter.GaussianBlur(5))
            self._glow_photos.append(ImageTk.PhotoImage(gl))

    def _build_nav_definitions(self):
        """Navigation options matching NewUImainscreen.jfif in exact order."""
        self._nav_specs: List[Tuple[str, Callable[[], None]]] = [
            ("START CHAMPIONSHIP", lambda: self.app.start_championship()),
            ("QUICK RACE", lambda: self.app.start_quick_race()),
            ("TRACK EXPLORER", lambda: self.app.show_screen("explorer")),
            ("ALGORITHM LAB", lambda: self.app.show_screen("lab")),
            ("CHAMPIONSHIP DASHBOARD", lambda: self.app.show_screen("dashboard")),
            ("CONTROLS", lambda: self.app.show_screen("controls")),
            ("MANUAL", lambda: self.app.show_screen("manual")),
            ("SOUND OPTIONS", self._open_sound_modal),
            ("QUIT", self._quit_app),
        ]

    def _init_canvas_scene(self):
        """Creates persistent canvas items cleanly from base image up."""
        self._bg_item = self.canvas.create_image(0, 0, anchor="nw")

        # Subtle angel-eye headlight glow sprites above right BMW M3 GTR
        self._glare_l_item = self.canvas.create_image(
            900, 440, image=self._glow_photos[0] if self._glow_photos else "", anchor="center"
        )
        self._glare_r_item = self.canvas.create_image(
            1035, 424, image=self._glow_photos[0] if self._glow_photos else "", anchor="center"
        )

        # Active slanted electric-blue bar with white circuit icon (moves smoothly on hover)
        self._bar_item = self.canvas.create_image(
            120, 276, image=self._bar_photo if self._bar_photo else "", anchor="nw"
        )

        # Clean condensed bold-italic labels
        for idx, (label, cmd) in enumerate(self._nav_specs):
            txt_id = self.canvas.create_text(
                140, 276 + idx * 45,
                text=label,
                font=self.FONT_MENU_BASE,
                fill="#ffffff" if idx == 0 else "#f1f5f9",
                anchor="w",
            )
            self._btn_groups.append({
                "text": txt_id,
                "label": label,
                "cmd": cmd,
                "idle_x": 140,
                "active_x": 200,
                "y": 276 + idx * 45,
                "hit_box": (100, 250 + idx * 45, 440, 295 + idx * 45),
            })

        # Unobtrusive bottom-left Race Distance selector preserving lap config & reference clarity
        self._lap_lbl_item = self.canvas.create_text(
            130, 750,
            text="DISTANCE:",
            font=self.FONT_LAPS_TITLE,
            fill="#94a3b8",
            anchor="w",
        )

        for idx, lap_num in enumerate((1, 2, 3)):
            is_act = (lap_num == self.selected_laps)
            lbl = f"{lap_num} LAP" if lap_num == 1 else f"{lap_num} LAPS"
            txt_id = self.canvas.create_text(
                205 + idx * 62, 750,
                text=lbl,
                font=self.FONT_LAPS_VAL,
                fill="#38bdf8" if is_act else "#cbd5e1",
                anchor="w",
            )
            line_id = self.canvas.create_line(
                205 + idx * 62, 761, 245 + idx * 62, 761,
                fill="#38bdf8",
                width=2,
                state="normal" if is_act else "hidden",
            )
            self._lap_items.append({
                "lap": lap_num,
                "text": txt_id,
                "line": line_id,
                "hit_box": (198 + idx * 62, 732, 258 + idx * 62, 770),
            })

    def _quit_app(self):
        """Exits the application gracefully."""
        self.on_hide()
        try:
            self.app.root.destroy()
        except Exception:
            pass

    def on_show(self):
        """Starts lightweight headlight pulse animation when Main Menu becomes active."""
        self._start_ambient_loop()

    def on_hide(self):
        """Stops ambient animation and resets transient hover state when leaving Main Menu."""
        self._close_sound_modal()
        self._stop_ambient_loop()
        if self._hovered_idx is not None:
            self._on_btn_hover(self._hovered_idx, False)
        self._set_cursor("")

    def _set_cursor(self, cursor: str):
        """Updates canvas cursor only when it changes to avoid Windows Win32 churn."""
        if cursor != self._current_cursor:
            self._current_cursor = cursor
            self.canvas.configure(cursor=cursor)

    def _hit_test_nav(self, x: int, y: int) -> Optional[int]:
        """Returns index of navigation option under (x, y), or None."""
        for idx, grp in enumerate(self._btn_groups):
            x1, y1, x2, y2 = grp["hit_box"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                return idx
        return None

    def _hit_test_lap(self, x: int, y: int) -> Optional[int]:
        """Returns lap option under (x, y), or None."""
        for item in self._lap_items:
            x1, y1, x2, y2 = item["hit_box"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                return item["lap"]
        return None

    def _on_canvas_motion(self, event):
        """Passive canvas hover handling without Enter/Leave thrashing."""
        if self._rules_open or self._sound_open:
            return

        new_idx = self._hit_test_nav(event.x, event.y)
        if new_idx != self._hovered_idx:
            old_idx = self._hovered_idx
            if old_idx is not None:
                self._on_btn_hover(old_idx, False)
            if new_idx is not None:
                self._on_btn_hover(new_idx, True)

        lap_hit = self._hit_test_lap(event.x, event.y) if new_idx is None else None
        self._set_cursor("hand2" if (new_idx is not None or lap_hit is not None) else "")

    def _on_canvas_leave(self, _event=None):
        """Restores default active highlight on START CHAMPIONSHIP when cursor leaves."""
        if self._hovered_idx is not None:
            self._on_btn_hover(self._hovered_idx, False)
        self._set_cursor("")

    def _on_canvas_click(self, event):
        """Dispatches clicks on navigation items or race distance toggles."""
        if self._rules_open or self._sound_open:
            return
        nav_idx = self._hit_test_nav(event.x, event.y)
        if nav_idx is not None:
            SOUND.play("ui_click")
            self._btn_groups[nav_idx]["cmd"]()
            return
        lap_num = self._hit_test_lap(event.x, event.y)
        if lap_num is not None:
            self._set_laps(lap_num)

    def _sync_active_bar_position(self):
        """Places the slanted blue bar and shifts only the active label text into its slot."""
        vis_idx = self._hovered_idx if self._hovered_idx is not None else 0
        self._active_visual_idx = vis_idx

        for idx, grp in enumerate(self._btn_groups):
            is_active = (idx == vis_idx)
            tx = grp["active_x"] if is_active else grp["idle_x"]
            self.canvas.coords(grp["text"], tx, grp["y"])
            self.canvas.itemconfig(
                grp["text"],
                fill="#ffffff" if is_active else "#e2e8f0",
            )

        if self._bar_item is not None and self._btn_groups:
            ag = self._btn_groups[vis_idx]
            self.canvas.coords(self._bar_item, ag["bar_x"], ag["bar_y"])

    def _on_btn_hover(self, idx: int, entering: bool):
        """Updates hover index and glides active slanted bar to the hovered row."""
        if self._rules_open or not (0 <= idx < len(self._btn_groups)):
            return
        if entering and self._hovered_idx != idx:
            SOUND.play("ui_hover", 0.35)
        if entering and self._hovered_idx == idx:
            return
        if (not entering) and self._hovered_idx != idx:
            return

        self._hovered_idx = idx if entering else None
        self._sync_active_bar_position()
        self._set_cursor("hand2" if entering else "")

    def _set_laps(self, laps: int):
        """Selects race lap count (1, 2, or 3)."""
        self.selected_laps = laps
        for item in self._lap_items:
            is_act = (item["lap"] == laps)
            self.canvas.itemconfig(item["text"], fill="#38bdf8" if is_act else "#cbd5e1")
            self.canvas.itemconfig(item["line"], state="normal" if is_act else "hidden")

    def get_selected_laps(self) -> int:
        """Returns configured race lap count (1, 2, or 3)."""
        return self.selected_laps

    def _on_resize(self, event):
        """Debounces window resize events so Windows Tkinter remains silky-smooth."""
        if event.width <= 10 or event.height <= 10:
            return
        if event.width == self._cached_w and event.height == self._cached_h:
            return

        w, h = event.width, event.height
        if self._sound_open:
            self._close_sound_modal()
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(35, lambda: self._layout_scene(w, h))

    def _layout_scene(self, w: int, h: int):
        """Maps NewUImainscreen base plate, slanted bar, and labels across all resolutions."""
        self._resize_job = None
        self._cached_w = w
        self._cached_h = h

        cx = 0
        cy = 0
        nw = w
        nh = h

        if self._raw_bg and self._bg_item is not None:
            try:
                iw, ih = self._raw_bg.size
                scale = max(w / iw, h / ih)
                nw = int(round(iw * scale))
                nh = int(round(ih * scale))
                # Preserve the left APEX RUSH crest margin cleanly when window aspect < 16:9
                excess_x = max(0, nw - w)
                max_safe_left_crop = int(round(0.055 * nw))
                cx = min(int(round(excess_x * 0.42)), max_safe_left_crop)
                cy = max(0, (nh - h) // 2)

                scaled = self._raw_bg.resize((nw, nh), Image.Resampling.BILINEAR)
                cropped = scaled.crop((cx, cy, cx + w, cy + h))
                self._bg_photo = ImageTk.PhotoImage(cropped)
                self.canvas.itemconfig(self._bg_item, image=self._bg_photo)
            except Exception:
                pass

        # Dynamic font scale matching 1536p reference
        font_pt = max(13, min(22, int(round(nh * 0.0235))))
        opt_font = ("Bahnschrift SemiBold Condensed", font_pt, "italic")

        # Resize active slanted blue highlight bar proportionally (wide enough for longest option)
        bar_w = max(240, int(round(nw * 0.302)))
        bar_h = max(36, int(round(nh * self._BAR_NORM_H)))
        if self._raw_bar and self._bar_item is not None:
            try:
                resized_bar = self._raw_bar.resize((bar_w, bar_h), Image.Resampling.BILINEAR)
                self._bar_photo = ImageTk.PhotoImage(resized_bar)
                self.canvas.itemconfig(self._bar_item, image=self._bar_photo)
            except Exception:
                pass

        idle_x = int(round(self._IDLE_U * nw)) - cx
        bar_base_x = int(round(self._BAR_NORM_X1 * nw)) - cx
        bar_text_off = int(round(self._BAR_TEXT_OFFSET_U * nw))
        active_x = bar_base_x + bar_text_off

        for idx, grp in enumerate(self._btn_groups):
            v = self._ROW_VS[idx] if idx < len(self._ROW_VS) else 0.78
            ry = int(round(v * nh)) - cy
            # Center slanted bar cleanly on row y
            by = ry - (bar_h // 2) + max(1, int(round(nh * 0.002)))
            bx = bar_base_x
            grp["idle_x"] = idle_x
            grp["active_x"] = active_x
            grp["y"] = ry
            grp["bar_x"] = bx
            grp["bar_y"] = by
            half_step = max(18, int(round(nh * 0.027)))
            grp["hit_box"] = (max(10, bx - 10), ry - half_step, bx + bar_w + 15, ry + half_step)
            self.canvas.itemconfig(grp["text"], font=opt_font)

        self._sync_active_bar_position()

        # Subtle Race Distance selector in lower-left corner beside bottom footer
        lap_y = h - max(28, int(round(h * 0.042)))
        lap_x0 = max(24, idle_x)
        if self._lap_lbl_item is not None:
            self.canvas.coords(self._lap_lbl_item, lap_x0, lap_y)
        for idx, item in enumerate(self._lap_items):
            lx = lap_x0 + 72 + idx * 58
            item["hit_box"] = (lx - 6, lap_y - 16, lx + 50, lap_y + 18)
            self.canvas.coords(item["text"], lx, lap_y)
            self.canvas.coords(item["line"], lx, lap_y + 10, lx + 40, lap_y + 10)

        # Anchor headlight halos directly over NewUImainscreen BMW M3 GTR headlights
        self._hl_l_pos = (0.7645 * nw - cx, 0.5497 * nh - cy)
        self._hl_r_pos = (0.8768 * nw - cx, 0.5301 * nh - cy)
        if self._glare_l_item is not None:
            self.canvas.coords(self._glare_l_item, *self._hl_l_pos)
        if self._glare_r_item is not None:
            self.canvas.coords(self._glare_r_item, *self._hl_r_pos)

    def _start_ambient_loop(self):
        """Starts subtle angel-eye headlight pulse."""
        if self._anim_timer is not None:
            return
        self._tick_ambient()

    def _stop_ambient_loop(self):
        """Cancels ambient timer cleanly."""
        if self._anim_timer is not None:
            self.after_cancel(self._anim_timer)
            self._anim_timer = None

    def _tick_ambient(self):
        """Lightweight ~10 FPS headlight pulse on the hero BMW M3 GTR."""
        self._anim_tick += 1
        if self._glow_photos and self._glare_l_item is not None and self._glare_r_item is not None:
            wave = 0.5 + 0.5 * math.sin(self._anim_tick * 0.35)
            g_idx = min(len(self._glow_photos) - 1, int(wave * len(self._glow_photos)))
            self.canvas.itemconfig(self._glare_l_item, image=self._glow_photos[g_idx])
            self.canvas.itemconfig(self._glare_r_item, image=self._glow_photos[g_idx])

        self._anim_timer = self.after(100, self._tick_ambient)

    def _open_rules_modal(self, focus: str = "manual"):
        """Opens the sleek frosted glass Controls / System Architecture overlay."""
        if self._rules_open:
            self._close_rules_modal()
            return
        if self._hovered_idx is not None:
            self._on_btn_hover(self._hovered_idx, False)
        self._rules_open = True
        self._set_cursor("")

        w = self._cached_w if self._cached_w > 10 else 1200
        h = self._cached_h if self._cached_h > 10 else 800

        mw, mh = min(760, w - 80), min(540, h - 80)
        modal_img = Image.new("RGBA", (w, h), (6, 10, 16, 178))
        md = ImageDraw.Draw(modal_img)
        mx1, my1 = (w - mw) // 2, (h - mh) // 2
        mx2, my2 = mx1 + mw, my1 + mh
        md.rounded_rectangle(
            [mx1, my1, mx2, my2],
            radius=18,
            fill=(15, 21, 32, 244),
            outline=(56, 189, 248, 210),
            width=2,
        )
        md.line([(mx1 + 24, my1 + 64), (mx2 - 24, my1 + 64)], fill=(51, 65, 85, 255), width=1)
        cb_x1, cb_y1, cb_x2, cb_y2 = mx2 - 140, my2 - 54, mx2 - 28, my2 - 20
        md.rounded_rectangle(
            [cb_x1, cb_y1, cb_x2, cb_y2],
            radius=8,
            fill=(0, 180, 240, 255),
            outline=(186, 230, 253, 255),
            width=1,
        )

        self._modal_bg_photo = ImageTk.PhotoImage(modal_img)
        bg_id = self.canvas.create_image(0, 0, image=self._modal_bg_photo, anchor="nw")
        self.canvas.tag_bind(bg_id, "<Button-1>", lambda e: self._close_rules_modal())

        title_str = (
            "RACE CONTROLS & GAMEPLAY GUIDE"
            if focus == "controls"
            else "MANUAL  &  SYSTEM ARCHITECTURE"
        )
        t_id = self.canvas.create_text(
            mx1 + 30, my1 + 34,
            text=title_str,
            font=self.FONT_MODAL_TITLE,
            fill="#f8fafc",
            anchor="w",
        )

        if focus == "controls":
            sections = [
                ("MAIN MENU & NAVIGATION", "Hover or click any menu option to launch Championship Season, Quick Race, Track Explorer, Algorithm Lab, or Standings Dashboard. Toggle 1 / 2 / 3 Laps in the bottom-left footer.", "#38bdf8"),
                ("TRACK EXPLORER CONTROLS", "Inspect all 3 circuit topologies, compare Dijkstra vs A* Euclidean shortest paths, visualize heuristic expansion trees, and launch races directly on any circuit.", "#10b981"),
                ("LIVE RACE PIT & NITRO ACTIONS", "Trigger Pit Refuel (+40 fuel with +5s strategic stop penalty) or fire Nitro Boost (1.5x speed for 4s at 2x fuel burn; max 3 charges per race).", "#a855f7"),
                ("DYNAMIC EVENT ALERTS", "Watch the live trackside feed for Min-Heap scheduled road blockages, oil slicks, and speed-cap advisories triggering live A* rerouting.", "#f59e0b"),
                ("SHORTCUTS", "Press [ESC] to close overlays or [ANY KEY] during the Splash Screen to jump directly to the Main Menu.", "#f43f5e"),
            ]
        else:
            sections = [
                ("CIRCUIT TOPOLOGY & ROUTING", "3 playable circuit graphs with intersections, shortcuts, cycles & dead ends. Shortest paths powered by Dijkstra & A* with Euclidean bounds & dynamic rerouting.", "#38bdf8"),
                ("FUEL, REFUEL DP & PICKUPS", "Max tank capacity 100. Base fuel scales with edge difficulty. Pit stops refuel up to 40 units (+5s penalty) planned via backward Dynamic Programming & 0/1 Knapsack.", "#10b981"),
                ("NITRO BOOST SYSTEM", "1.5x speed boost for 4s at 2x fuel consumption (up to 3 charges per race).", "#a855f7"),
                ("MIN-HEAP DYNAMIC EVENTS", "Scheduled road blockages, oil spills, and speed caps dispatched deterministically from a lazy-deletion min-heap.", "#f59e0b"),
                ("DETERMINISTIC AI & SCORING", "3 policy-driven AI opponents (No ML/RL). Official F1 Championship Points (25, 18, 15, 12, 10, 8, 6, 4, 2, 1) ranked via 5-tier comparator & Merge/Quick/Heap Sort.", "#f43f5e"),
            ]

        created_ids = [bg_id, t_id]
        cy = my1 + 88
        for head, body, col in sections:
            dot = self.canvas.create_oval(mx1 + 30, cy + 4, mx1 + 38, cy + 12, fill=col, outline="")
            h_txt = self.canvas.create_text(mx1 + 48, cy + 8, text=head, font=self.FONT_MODAL_HEAD, fill=col, anchor="w")
            b_txt = self.canvas.create_text(
                mx1 + 48, cy + 25,
                text=body,
                font=self.FONT_MODAL_BODY,
                fill="#cbd5e1",
                anchor="nw",
                width=mw - 86,
            )
            created_ids.extend([dot, h_txt, b_txt])
            cy += 76

        close_lbl = self.canvas.create_text(
            (cb_x1 + cb_x2) // 2, (cb_y1 + cb_y2) // 2,
            text="CLOSE  [ESC]",
            font=self.FONT_LAPS_VAL,
            fill="#0b1120",
            anchor="center",
        )
        self.canvas.tag_bind(close_lbl, "<Button-1>", lambda e: self._close_rules_modal())
        created_ids.append(close_lbl)
        self._modal_items = created_ids

    def _close_rules_modal(self):
        """Closes the overlay cleanly."""
        if not self._rules_open:
            return
        for item_id in self._modal_items:
            self.canvas.delete(item_id)
        self._modal_items.clear()
        self._modal_bg_photo = None
        self._rules_open = False

    # ------------------------------------------------------------------
    # SOUND OPTIONS overlay (now playing + music / sfx volume)
    # ------------------------------------------------------------------
    def _open_sound_modal(self):
        if self._sound_open:
            return
        if self._hovered_idx is not None:
            self._on_btn_hover(self._hovered_idx, False)
        self._sound_open = True
        self._set_cursor("")

        w = self._cached_w if self._cached_w > 10 else 1200
        h = self._cached_h if self._cached_h > 10 else 800
        mw = min(700, w - 80)
        card_w = mw - 56

        # The now-playing card is the song's own artwork box, cropped from the
        # per-track sheets in assets/ui/.
        art = track_art(SOUND.current_song_name(), card_w)
        if art is not None:
            self._sound_card_size = art.size
            card_h = art.size[1]
        else:
            self._sound_card_size = (card_w, 0)
            card_h = 46
        mh = min(h - 80, card_h + 276)
        mx1, my1 = (w - mw) // 2, (h - mh) // 2
        mx2 = mx1 + mw
        c = self.canvas
        ids: List[int] = []

        dim = Image.new("RGBA", (w, h), (6, 10, 16, 185))
        self._sound_bg_photo = ImageTk.PhotoImage(dim)
        bg_id = c.create_image(0, 0, image=self._sound_bg_photo, anchor="nw")
        c.tag_bind(bg_id, "<Button-1>", lambda e: self._close_sound_modal())
        ids.append(bg_id)

        panel = Image.new("RGBA", (mw, mh), (0, 0, 0, 0))
        pd = ImageDraw.Draw(panel)
        pd.rounded_rectangle([0, 0, mw - 1, mh - 1], radius=18, fill=(15, 21, 32, 246),
                             outline=(56, 189, 248, 210), width=2)
        pd.line([(24, 56), (mw - 24, 56)], fill=(51, 65, 85, 255), width=1)
        self._sound_panel_photo = ImageTk.PhotoImage(panel)
        ids.append(c.create_image(mx1, my1, image=self._sound_panel_photo, anchor="nw"))

        ids.append(c.create_text(mx1 + 30, my1 + 30, text="SOUND OPTIONS", font=self.FONT_MODAL_TITLE,
                                 fill="#f8fafc", anchor="w"))

        ids.extend(self._sound_button(mx2 - 154, my1 + 14, 44, 34, "<", lambda: self._sound_step(-1)))
        ids.extend(self._sound_button(mx2 - 104, my1 + 14, 44, 34, ">", lambda: self._sound_step(1)))

        card_x, card_y = mx1 + (mw - card_w) // 2, my1 + 74
        card_id: Optional[int] = None
        song_id: Optional[int] = None
        if art is not None:
            self._sound_card_photo = ImageTk.PhotoImage(art)
            card_id = c.create_image(card_x, card_y, image=self._sound_card_photo, anchor="nw")
            ids.append(card_id)
        else:
            song_id = c.create_text(card_x, card_y + 20, text=SOUND.current_song_name(),
                                    font=("Bahnschrift SemiBold", 17),
                                    fill="#ffffff", anchor="w", width=card_w)
            ids.append(song_id)

        music = self._sound_volume_row(mx1, mx2, card_y + card_h + 40, "MUSIC VOLUME", "music")
        sfx = self._sound_volume_row(mx1, mx2, card_y + card_h + 92, "SFX VOLUME", "sfx")
        ids.extend(music["ids"] + sfx["ids"])

        mute_ids = self._sound_button(mx1 + 30, card_y + card_h + 138, 170, 42, "MUTE (M)",
                                      self._sound_toggle_mute)
        close_ids = self._sound_button(mx2 - 200, card_y + card_h + 138, 170, 42, "CLOSE [ESC]",
                                       self._close_sound_modal, primary=True)
        ids.extend(mute_ids + close_ids)

        self._sound_items = {
            "all": ids,
            "song": song_id,
            "card": card_id,
            "card_size": self._sound_card_size,
            "mute_tx": mute_ids[1],
            "music_pct": music["pct"],
            "music_fill": music["fill"],
            "music_geo": music["geo"],
            "sfx_pct": sfx["pct"],
            "sfx_fill": sfx["fill"],
            "sfx_geo": sfx["geo"],
        }
        self._refresh_sound_modal()

    def _sound_volume_row(self, mx1: int, mx2: int, y: int, label: str, kind: str) -> Dict[str, Any]:
        c = self.canvas
        ids: List[int] = []
        ids.append(c.create_text(mx1 + 30, y, text=label, font=self.FONT_MODAL_HEAD,
                                 fill="#cbd5e1", anchor="w"))
        bx = mx1 + 196
        minus = self._sound_button(bx, y - 16, 38, 32, "-", lambda: self._sound_volume(kind, -VOLUME_STEP))
        x0, x1 = bx + 52, mx2 - 120
        ids.append(c.create_rectangle(x0, y - 6, x1, y + 6, fill="#141b2a", outline="#334155"))
        fill = c.create_rectangle(x0, y - 6, x0, y + 6, fill="#38bdf8", outline="")
        ids.append(fill)
        plus = self._sound_button(x1 + 12, y - 16, 38, 32, "+", lambda: self._sound_volume(kind, VOLUME_STEP))
        pct = c.create_text(mx2 - 30, y, text="", font=self.FONT_LAPS_VAL, fill="#ffffff", anchor="e")
        ids.append(pct)
        ids.extend(minus + plus)
        return {"ids": ids, "pct": pct, "fill": fill, "geo": (x0, x1, y - 6, y + 6)}

    def _sound_button(self, x: int, y: int, w: int, h: int, label: str, cmd, primary: bool = False):
        c = self.canvas
        rid = c.create_rectangle(
            x, y, x + w, y + h,
            fill="#00b4f0" if primary else "#1e293b",
            outline="#bae6fd" if primary else "#475569",
            width=1,
        )
        tid = c.create_text(x + w / 2, y + h / 2, text=label, font=self.FONT_LAPS_VAL,
                            fill="#0b1120" if primary else "#e2e8f0")

        def _go(_e=None):
            SOUND.play("ui_click")
            cmd()

        for item in (rid, tid):
            c.tag_bind(item, "<Button-1>", _go)
            c.tag_bind(item, "<Enter>", lambda e: self._set_cursor("hand2"))
            c.tag_bind(item, "<Leave>", lambda e: self._set_cursor(""))
        return [rid, tid]

    def _sound_volume(self, kind: str, delta: float):
        if kind == "music":
            SOUND.adjust_music(delta)
        else:
            SOUND.adjust_sfx(delta)
        self._refresh_sound_modal()

    def _sound_step(self, direction: int):
        if direction > 0:
            SOUND.next_song()
        else:
            SOUND.prev_song()
        self._refresh_sound_modal()

    def _sound_toggle_mute(self):
        SOUND.toggle_mute()
        self._refresh_sound_modal()

    def _sound_art_photo(self, name: str, size: Tuple[int, int]) -> Optional[ImageTk.PhotoImage]:
        """Card artwork for `name`, forced to the panel's card slot size."""
        if size[0] <= 0 or size[1] <= 0:
            return None
        art = track_art(name, size[0])
        if art is None:
            return None
        try:
            if art.size != size:
                art = art.resize(size, Image.LANCZOS)
            return ImageTk.PhotoImage(art)
        except Exception:
            return None

    def _refresh_sound_modal(self):
        if not self._sound_open or not self._sound_items:
            return
        c = self.canvas
        it = self._sound_items
        card_item = it.get("card")
        if card_item is not None:
            photo = self._sound_art_photo(SOUND.current_song_name(), it["card_size"])
            if photo is not None:
                self._sound_card_photo = photo
                c.itemconfig(card_item, image=photo)
        if it.get("song") is not None:
            c.itemconfig(it["song"], text=SOUND.current_song_name())
        for kind in ("music", "sfx"):
            vol = SOUND.music_volume if kind == "music" else SOUND.sfx_volume
            c.itemconfig(it[f"{kind}_pct"], text=f"{int(round(vol * 100))}%")
            x0, x1, y0, y1 = it[f"{kind}_geo"]
            c.coords(it[f"{kind}_fill"], x0, y0, x0 + (x1 - x0) * vol, y1)
        c.itemconfig(it["mute_tx"], text="UNMUTE (M)" if SOUND.muted else "MUTE (M)")

    def _close_sound_modal(self):
        if not self._sound_open:
            return
        self._sound_open = False
        for item_id in self._sound_items.get("all", []):
            try:
                self.canvas.delete(item_id)
            except Exception:
                pass
        self._sound_items = {}
        self._sound_bg_photo = None
        self._sound_panel_photo = None
        self._sound_card_photo = None
        self._set_cursor("")

    def _on_escape(self, event=None):
        """Closes modal on ESC key if open."""
        if self._sound_open:
            self._close_sound_modal()
        elif self._rules_open:
            self._close_rules_modal()

    # ------------------------------------------------------------------
    # Keyboard navigation
    def _menu_active(self) -> bool:
        """True only while the menu itself is up with no overlay open."""
        return (
            getattr(self.app, "current", None) == "menu"
            and not self._rules_open
            and not self._sound_open
        )

    def _on_nav_key(self, step: int):
        """Arrow keys walk the menu options, wrapping at both ends."""
        if not self._menu_active() or not self._btn_groups:
            return
        idx = self._hovered_idx if self._hovered_idx is not None else 0
        self._on_btn_hover((idx + step) % len(self._btn_groups), True)
        return "break"

    def _on_nav_activate(self, _event=None):
        """ENTER / SPACE opens the highlighted menu option."""
        if not self._menu_active() or not self._btn_groups:
            return
        idx = self._hovered_idx if self._hovered_idx is not None else 0
        SOUND.play("ui_click")
        self._btn_groups[idx]["cmd"]()
        return "break"
