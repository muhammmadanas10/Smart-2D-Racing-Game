"""
Splash / Initial Loading Screen
Flicker-free, 30+ FPS animated loading sequence featuring:
- User's mountain circuit & grandstand artwork (NEW BACKGROUND.jfif)
- User's "APEX RUSH GRAND PRIX" logo at the top with spring-zoom entrance & glossy sheen sweep
- Iconic BMW M3 GTR (NFS Most Wanted livery) with 16 pre-rendered spinning wheel frames
- Real illustrated 2D dirt, gravel, dust, and smoke particle sprites billowing from rear wheel
- Ultra-thin full-width progress bar flush along the very bottom edge of the screen
- Zero-flicker persistent Tkinter canvas item pooling (no delete-all tearing)
"""

from __future__ import annotations
import math
import os
import random
import tkinter as tk
from typing import Optional, List, Tuple, Dict, Any, TYPE_CHECKING
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageTk

from src.gui.sound import SOUND, SPLASH_ENGINE_VOLUME, SPLASH_LOADING_VOLUME

if TYPE_CHECKING:
    from src.gui.app import SmartRacingApp


class SplashScreen(tk.Frame):
    """Flicker-free 2D BMW M3 GTR & APEX RUSH logo loading screen."""

    LOADING_STEPS: List[Tuple[float, float, str]] = [
        (0.00, 0.25, "Initializing Circuit Graphs..."),
        (0.25, 0.50, "Calibrating A* Heuristics..."),
        (0.50, 0.75, "Computing DP Refuel Policy..."),
        (0.75, 1.00, "Ready to Race!"),
    ]

    POOL_SIZE = 16
    BAR_HEIGHT = 6

    def __init__(self, parent: tk.Widget, app: SmartRacingApp):
        super().__init__(parent, bg="#0d1117")
        self.app = app

        # Animation state (smooth ~31 FPS, ~7.6 seconds total)
        self.progress: float = 0.0
        self.is_active: bool = False
        self._timer_id: Optional[str] = None
        self._step_counter: int = 0
        self._max_steps: int = 236

        # Particle list
        self.particles: List[Dict[str, Any]] = []

        # Background asset
        self._raw_bg: Optional[Image.Image] = None
        self._bg_photo: Optional[ImageTk.PhotoImage] = None

        # Pre-cached Animated Logo frames (spring zoom entrance + glossy sheen sweep)
        self._logo_intro_photos: List[ImageTk.PhotoImage] = []
        self._logo_sheen_photos: List[ImageTk.PhotoImage] = []
        self._logo_idle_photo: Optional[ImageTk.PhotoImage] = None

        # Pre-cached spinning BMW M3 GTR frames (16 frames, 329x104)
        self._car_photos: List[ImageTk.PhotoImage] = []
        self._car_w: int = 329
        self._car_h: int = 104
        self._shadow_photo: Optional[ImageTk.PhotoImage] = None

        # Pre-cached VFX particle frames: _smoke_photos[frame_0..3][scale_0..2]
        self._smoke_photos: List[List[ImageTk.PhotoImage]] = []

        # Persistent canvas item IDs (prevents canvas teardown flickering)
        self._bg_item: Optional[int] = None
        self._logo_item: Optional[int] = None
        self._particle_pool: List[int] = []
        self._shadow_item: Optional[int] = None
        self._car_item: Optional[int] = None
        self._bar_bg_item: Optional[int] = None
        self._bar_fill_item: Optional[int] = None
        self._bar_tip_item: Optional[int] = None

        self._cached_w: int = 0
        self._cached_h: int = 0

        # Canvas UI
        self.canvas = tk.Canvas(self, bg="#0d1117", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self._load_raw_assets()
        self._init_canvas_items()

        # Bindings
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<Button-1>", self._on_skip)
        self.bind("<Button-1>", self._on_skip)
        self.bind_all("<Key>", self._on_skip)

    def _load_raw_assets(self):
        """Loads background, pre-caches animated APEX RUSH logo, BMW M3 GTR, and VFX."""
        assets_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "assets", "ui"
        )

        # 1. Background image (prioritize NEW BACKGROUND.jfif)
        for fname in ("NEW BACKGROUND.jfif", "Background.jfif", "side_track_strip.jpg"):
            p = os.path.join(assets_dir, fname)
            if os.path.exists(p):
                try:
                    self._raw_bg = Image.open(p).convert("RGB")
                    break
                except Exception:
                    pass

        # 2. APEX RUSH GRAND PRIX Logo + pre-rendered spring zoom & diagonal sheen sweep
        logo_p = os.path.join(assets_dir, "apex_rush_logo.png")
        if os.path.exists(logo_p):
            try:
                base_logo = Image.open(logo_p).convert("RGBA")
                lw, lh = base_logo.size
                self._logo_idle_photo = ImageTk.PhotoImage(base_logo)

                # Smooth spring overshoot scales: 0.62 -> 1.06 -> 1.00
                spring_scales = (0.62, 0.74, 0.85, 0.94, 1.01, 1.05, 1.06, 1.04, 1.02, 1.00)
                for sc in spring_scales:
                    sw = max(1, int(round(lw * sc)))
                    sh = max(1, int(round(lh * sc)))
                    im_s = base_logo.resize((sw, sh), Image.Resampling.LANCZOS)
                    self._logo_intro_photos.append(ImageTk.PhotoImage(im_s))

                # Pre-render 14 diagonal sunlight sheen frames strictly masked to logo alpha
                logo_alpha = base_logo.split()[3]
                num_sheen = 14
                for idx in range(num_sheen):
                    frac = idx / float(num_sheen - 1)
                    cx = -60 + int((lw + 180) * frac)
                    sheen = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
                    sd = ImageDraw.Draw(sheen)
                    # Slanted soft sunlight stripe
                    poly = [(cx - 32, 0), (cx + 12, 0), (cx - 58, lh), (cx - 102, lh)]
                    sd.polygon(poly, fill=(255, 252, 235, 95))
                    sheen = sheen.filter(ImageFilter.GaussianBlur(8))
                    # Mask sheen strictly inside logo shape
                    s_alpha = sheen.split()[3]
                    masked_a = ImageChops.multiply(s_alpha, logo_alpha)
                    sheen.putalpha(masked_a)
                    comp = Image.alpha_composite(base_logo, sheen)
                    self._logo_sheen_photos.append(ImageTk.PhotoImage(comp))
            except Exception:
                pass

        # 3. 16 pre-rendered spinning-wheel BMW M3 GTR frames
        bmw_dir = os.path.join(assets_dir, "bmw_gtr")
        for i in range(16):
            p = os.path.join(bmw_dir, f"bmw_spin_{i}.png")
            if os.path.exists(p):
                try:
                    im = Image.open(p).convert("RGBA")
                    self._car_w, self._car_h = im.size
                    self._car_photos.append(ImageTk.PhotoImage(im))
                except Exception:
                    pass

        if not self._car_photos:
            p = os.path.join(assets_dir, "side_racer.png")
            if os.path.exists(p):
                try:
                    im = Image.open(p).convert("RGBA")
                    self._car_w, self._car_h = im.size
                    self._car_photos.append(ImageTk.PhotoImage(im))
                except Exception:
                    pass

        # Soft ground shadow fitted to BMW M3 GTR wheelbase
        try:
            sh_w, sh_h = self._car_w + 14, 24
            sh = Image.new("RGBA", (sh_w, sh_h), (0, 0, 0, 0))
            sd = ImageDraw.Draw(sh)
            sd.ellipse([8, 5, sh_w - 8, sh_h - 4], fill=(10, 12, 16, 175))
            sh = sh.filter(ImageFilter.GaussianBlur(4))
            self._shadow_photo = ImageTk.PhotoImage(sh)
        except Exception:
            self._shadow_photo = None

        # 4. Pre-cached illustrated dirt / gravel / smoke sprite frames (4 frames x 3 scales)
        vfx_dir = os.path.join(assets_dir, "vfx")
        smoke_scales = (0.55, 0.80, 1.05)
        for i in range(4):
            p = os.path.join(vfx_dir, f"dirt_smoke_{i}.png")
            scale_list: List[ImageTk.PhotoImage] = []
            if os.path.exists(p):
                try:
                    im = Image.open(p).convert("RGBA")
                    for sc in smoke_scales:
                        sw = max(1, int(im.width * sc))
                        sh = max(1, int(im.height * sc))
                        scale_list.append(ImageTk.PhotoImage(im.resize((sw, sh), Image.Resampling.LANCZOS)))
                except Exception:
                    pass
            if scale_list:
                self._smoke_photos.append(scale_list)

    def _init_canvas_items(self):
        """Creates persistent canvas items once so updates never flicker."""
        w, h = 1200, 800

        # 1. Background image item
        self._bg_item = self.canvas.create_image(0, 0, anchor="nw")

        # 2. APEX RUSH Logo in upper sky
        if self._logo_idle_photo:
            self._logo_item = self.canvas.create_image(
                w // 2, 130, image=self._logo_idle_photo, anchor="center"
            )
        else:
            self._logo_item = self.canvas.create_text(
                w // 2, 120, text="APEX RUSH GRAND PRIX",
                font=("Helvetica", 28, "bold"), fill="#ffffff"
            )

        # 3. Pooled VFX dirt/smoke particle items (drawn behind car)
        self._particle_pool = [
            self.canvas.create_image(-200, -200, anchor="center", state="hidden")
            for _ in range(self.POOL_SIZE)
        ]

        # 4. Car ground shadow
        if self._shadow_photo:
            self._shadow_item = self.canvas.create_image(-300, -300, image=self._shadow_photo, anchor="nw")
        else:
            self._shadow_item = self.canvas.create_oval(-300, -300, -290, -290, fill="#111111", outline="")

        # 5. BMW M3 GTR Sprite
        if self._car_photos:
            self._car_item = self.canvas.create_image(-400, -400, image=self._car_photos[0], anchor="nw")
        else:
            self._car_item = self.canvas.create_rectangle(-400, -400, -300, -350, fill="#3b82f6")

        # 6. Ultra-thin progress bar at the very bottom edge
        bh = self.BAR_HEIGHT
        self._bar_bg_item = self.canvas.create_rectangle(0, h - bh, w, h, fill="#0f172a", outline="")
        self._bar_fill_item = self.canvas.create_rectangle(0, h - bh, 0, h, fill="#00d4ff", outline="")
        self._bar_tip_item = self.canvas.create_rectangle(0, h - bh, 0, h, fill="#ffffff", outline="")

    def start_loading(self):
        """Starts or restarts the smooth loading animation."""
        self.progress = 0.0
        self._step_counter = 0
        self.particles.clear()
        for item_id in self._particle_pool:
            self.canvas.itemconfig(item_id, state="hidden")
            self.canvas.coords(item_id, -500, -500)
        self.is_active = True
        if self._timer_id:
            self.after_cancel(self._timer_id)
            self._timer_id = None
        self._start_loading_sounds()
        self._tick_animation()

    def _start_loading_sounds(self):
        """BMW engine drive-by plus the overlapping loading-screen layer.

        Both start with the animation, i.e. while the BMW is still driving from
        the left of the road, and both are mixed down so the loading layer is
        the one you hear.  The loops are retried by poll_pending() on each
        animation tick if the background decoder is still busy, so the splash
        never blocks on MP3s.  The loading-screen file is longer than the
        splash; it is cut with a short fade in stop_loading() so it ends
        exactly with the loading screen.
        """
        self._stop_loading_sounds(fade_ms=40)
        SOUND.loop("splash_engine", "engine_loop", SPLASH_ENGINE_VOLUME)
        SOUND.loop("loading_screen", "loading_screen", SPLASH_LOADING_VOLUME)

    def _stop_loading_sounds(self, fade_ms: int = 220):
        SOUND.stop_loop("splash_engine", fade_ms)
        SOUND.stop_loop("loading_screen", fade_ms)

    def stop_loading(self):
        """Stops the animation cleanly."""
        self.is_active = False
        if self._timer_id:
            self.after_cancel(self._timer_id)
            self._timer_id = None
        self._stop_loading_sounds()

    def _on_skip(self, event=None):
        """Instant skip to Main Menu on user click or keypress."""
        if not self.is_active:
            return
        self.progress = 1.0
        self._render()
        self.stop_loading()
        self.app.show_screen("menu")

    def _on_resize(self, event):
        """Updates aspect-cover background smoothly upon window resize."""
        if event.width <= 10 or event.height <= 10:
            return

        if event.width != self._cached_w or event.height != self._cached_h:
            was_unmapped = self._cached_w <= 10
            self._cached_w = event.width
            self._cached_h = event.height

            if was_unmapped:
                # Clear any pre-layout particles before first mapped frame
                self.particles.clear()
                for item_id in self._particle_pool:
                    self.canvas.itemconfig(item_id, state="hidden")
                    self.canvas.coords(item_id, -500, -500)

            if self._raw_bg and self._bg_item is not None:
                try:
                    iw, ih = self._raw_bg.size
                    scale = max(self._cached_w / iw, self._cached_h / ih)
                    nw, nh = int(iw * scale), int(ih * scale)
                    scaled_bg = self._raw_bg.resize((nw, nh), Image.Resampling.LANCZOS)
                    cx = (nw - self._cached_w) // 2
                    cy = (nh - self._cached_h) // 2
                    cropped_bg = scaled_bg.crop((cx, cy, cx + self._cached_w, cy + self._cached_h))
                    self._bg_photo = ImageTk.PhotoImage(cropped_bg)
                    self.canvas.itemconfig(self._bg_item, image=self._bg_photo)
                except Exception:
                    pass

            self._render()

    def _tick_animation(self):
        """Advances logo spring/sheen, car drive, wheel spin, dirt/smoke VFX, and bottom bar."""
        if not self.is_active:
            return

        SOUND.poll_pending()
        self._step_counter += 1
        t = self._step_counter / float(self._max_steps)

        # Smooth racing acceleration curve
        if t < 0.78:
            self.progress = 0.88 * (t / 0.78) ** 1.15
        else:
            self.progress = min(1.0, 0.88 + 0.12 * ((t - 0.78) / 0.22) ** 0.85)

        self._update_particles()
        self._render()

        if self.progress >= 1.0:
            self.is_active = False
            self._timer_id = self.after(380, self._finish_and_proceed)
        else:
            self._timer_id = self.after(32, self._tick_animation)

    def _finish_and_proceed(self):
        """Transitions smoothly into the Main Menu."""
        self.stop_loading()
        self.app.show_screen("menu")

    def _get_status_text(self) -> str:
        """Compatibility helper for GUI unit tests."""
        for low, high, text in self.LOADING_STEPS:
            if low <= self.progress < high:
                return text
        return self.LOADING_STEPS[-1][2]

    def _spawn_dirt_particle(self, rear_tire_x: float, tire_ground_y: float):
        """Spawns real illustrated dirt/gravel/smoke sprites kicking up behind rear tire."""
        if self.progress >= 1.0 or not self._smoke_photos:
            return

        if len(self.particles) < self.POOL_SIZE and self._step_counter % 2 == 0:
            self.particles.append({
                "x": rear_tire_x + random.uniform(-6, 4),
                "y": tire_ground_y - 6 + random.uniform(-3, 2),
                "vx": random.uniform(-4.6, -2.4),
                "vy": random.uniform(-2.4, -0.9),
                "age": 0,
                "max_age": random.randint(14, 22),
            })

    def _update_particles(self):
        """Updates positions and lifetimes of active VFX particles."""
        alive = []
        for p in self.particles:
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["vx"] *= 0.94
            p["vy"] *= 0.93
            p["age"] += 1
            if p["age"] < p["max_age"]:
                alive.append(p)
        self.particles = alive

    def _get_canvas_size(self) -> Tuple[int, int]:
        """Returns reliable canvas width/height, ignoring unmapped Tkinter 1x1 defaults."""
        if self._cached_w > 10 and self._cached_h > 10:
            return self._cached_w, self._cached_h
        ww, wh = self.winfo_width(), self.winfo_height()
        return (ww if ww > 10 else 1200), (wh if wh > 10 else 800)

    def _render(self):
        """Updates all persistent canvas items in-place (100% flicker-free)."""
        w, h = self._get_canvas_size()

        # -------------------------------------------------------------
        # 1. Animated APEX RUSH GRAND PRIX Logo in Top Sky
        # -------------------------------------------------------------
        if self._logo_item is not None and self._logo_idle_photo is not None:
            logo_cx = w // 2
            logo_base_y = int(h * 0.165)

            if self._step_counter < len(self._logo_intro_photos):
                # Spring zoom-in entrance
                logo_photo = self._logo_intro_photos[self._step_counter]
                float_y = 0.0
            else:
                # Subtle floating motion + periodic sunlight sheen sweep
                float_y = math.sin((self._step_counter - len(self._logo_intro_photos)) * 0.12) * 2.0
                cycle_pos = (self._step_counter - len(self._logo_intro_photos)) % 36
                if cycle_pos < len(self._logo_sheen_photos):
                    logo_photo = self._logo_sheen_photos[cycle_pos]
                else:
                    logo_photo = self._logo_idle_photo

            self.canvas.itemconfig(self._logo_item, image=logo_photo)
            self.canvas.coords(self._logo_item, logo_cx, logo_base_y + float_y)

        # -------------------------------------------------------------
        # 2. BMW M3 GTR Motion & Spinning Wheels on Road Lane
        # -------------------------------------------------------------
        ground_y = int(h * 0.905)
        start_x = 40
        end_x = max(start_x + 120, w - self._car_w - 85)
        car_x = start_x + (end_x - start_x) * self.progress

        vib_y = math.sin(self._step_counter * 1.0) * 0.8 if self.progress < 1.0 else 0.0
        car_y = ground_y - self._car_h + vib_y

        rear_tire_x = car_x + self._car_w * 0.215
        if self.is_active and w > 100 and h > 100:
            self._spawn_dirt_particle(rear_tire_x, ground_y)

        if self._shadow_item is not None and self._shadow_photo:
            self.canvas.coords(self._shadow_item, car_x - 7, ground_y - 14)

        for idx, item_id in enumerate(self._particle_pool):
            if idx < len(self.particles) and self._smoke_photos:
                p = self.particles[idx]
                frac = p["age"] / float(p["max_age"])
                f_idx = min(len(self._smoke_photos) - 1, int(frac * len(self._smoke_photos)))
                scales = self._smoke_photos[f_idx]
                sc_idx = min(len(scales) - 1, int(frac * len(scales)))
                self.canvas.itemconfig(item_id, image=scales[sc_idx], state="normal")
                self.canvas.coords(item_id, p["x"], p["y"])
            else:
                self.canvas.itemconfig(item_id, state="hidden")
                self.canvas.coords(item_id, -500, -500)

        if self._car_item is not None and self._car_photos:
            spin_idx = (self._step_counter * 2) % len(self._car_photos)
            self.canvas.itemconfig(self._car_item, image=self._car_photos[spin_idx])
            self.canvas.coords(self._car_item, car_x, car_y)

        # -------------------------------------------------------------
        # 3. Very Thin Full-Width Progress Bar at the Very Bottom
        # -------------------------------------------------------------
        bh = self.BAR_HEIGHT
        fill_w = max(0, int(w * self.progress))
        tip_w = min(22, fill_w)

        if self._bar_bg_item is not None:
            self.canvas.coords(self._bar_bg_item, 0, h - bh, w, h)
        if self._bar_fill_item is not None:
            self.canvas.coords(self._bar_fill_item, 0, h - bh, fill_w, h)
        if self._bar_tip_item is not None:
            self.canvas.coords(self._bar_tip_item, max(0, fill_w - tip_w), h - bh, fill_w, h)
