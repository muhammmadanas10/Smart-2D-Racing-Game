"""
Race-screen effects built from the round-2 AI art (assets/championship/sprites):
  * fx_flame       - nitro exhaust flame, drawn behind a car only while its 4 s boost window is active
  * fx_smoke_0..5  - smoke puffs (wheelspin at the start, cars driving through an oil spill)
  * obs_roadblock  - closed-road barrier, turned to lie ACROSS the road
Pillow only scales, rotates (4 degree steps, cached) and fades these images.
Every effect is optional: if a sprite is missing the effect is simply skipped.
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageTk

from src.gui.championship.sprites import sprite, has_sprite, sprite_family

SMOKE_LIFE = 1.1          # seconds a puff lives (real time)
SMOKE_MAX = 70            # puffs alive at once
SMOKE_LEVELS = 5          # pre-rendered fade/grow steps


class RaceFX:
    def __init__(self, canvas, car_len: int, road_px: float):
        self.cv = canvas
        self.car_len = car_len
        self.road_px = road_px
        self._photos: Dict[Tuple, ImageTk.PhotoImage] = {}
        self.has_flame = has_sprite("fx_flame")
        self.smoke_names = sprite_family("fx_smoke")
        self.has_roadblock = has_sprite("obs_roadblock")
        self._puffs: List[dict] = []
        self._last_spawn: Dict[int, float] = {}
        self._seq = 0

    # ------------------------------------------------------------------ nitro flame
    def flame_len(self, variant: int) -> float:
        return self.car_len * (1.0, 1.15, 1.3)[variant % 3]

    def flame(self, heading_deg: float, variant: int) -> Optional[ImageTk.PhotoImage]:
        if not self.has_flame:
            return None
        bucket = int(round(heading_deg / 4.0)) % 90
        key = ("flame", bucket, variant % 3)
        ph = self._photos.get(key)
        if ph is None:
            base = sprite("fx_flame")
            L = int(self.flame_len(variant))
            img = base.resize((max(4, L), max(2, int(L * base.height / base.width * 0.9))), Image.LANCZOS)
            img = img.rotate(-bucket * 4.0, resample=Image.BICUBIC, expand=True)
            ph = self._photos[key] = ImageTk.PhotoImage(img)
        return ph

    # ------------------------------------------------------------------ road block
    def roadblock(self, road_heading_deg: float) -> Optional[ImageTk.PhotoImage]:
        if not self.has_roadblock:
            return None
        across = road_heading_deg + 90.0
        bucket = int(round(across / 4.0)) % 90
        key = ("rb", bucket)
        ph = self._photos.get(key)
        if ph is None:
            base = sprite("obs_roadblock")
            W = int(self.road_px * 1.7)
            img = base.resize((max(4, W), max(2, int(W * base.height / base.width))), Image.LANCZOS)
            img = img.rotate(-bucket * 4.0, resample=Image.BICUBIC, expand=True)
            ph = self._photos[key] = ImageTk.PhotoImage(img)
        return ph

    # ------------------------------------------------------------------ smoke
    def _smoke_photo(self, idx: int, level: int) -> ImageTk.PhotoImage:
        key = ("smoke", idx, level)
        ph = self._photos.get(key)
        if ph is None:
            base = sprite(self.smoke_names[idx])
            grow = 0.55 + 0.22 * level
            W = max(6, int(self.car_len * grow))
            img = base.resize((W, max(4, int(W * base.height / base.width))), Image.LANCZOS)
            fade = 0.62 * (1.0 - level / SMOKE_LEVELS)
            img.putalpha(img.getchannel("A").point(lambda v: int(v * fade)))
            ph = self._photos[key] = ImageTk.PhotoImage(img)
        return ph

    def spawn_smoke(self, racer_id: int, x: float, y: float, now: float, every: float = 0.09) -> None:
        if not self.smoke_names or now - self._last_spawn.get(racer_id, -1.0) < every:
            return
        self._last_spawn[racer_id] = now
        if len(self._puffs) >= SMOKE_MAX:
            old = self._puffs.pop(0)
            self.cv.delete(old["item"])
        self._seq += 1
        idx = self._seq % len(self.smoke_names)
        item = self.cv.create_image(x, y, image=self._smoke_photo(idx, 0), tags=("smoke",))
        self._puffs.append({"item": item, "born": now, "idx": idx, "level": 0,
                            "x": x, "y": y, "dx": math.cos(self._seq * 2.4) * 6, "dy": -8.0})

    def update(self, now: float) -> None:
        alive = []
        for p in self._puffs:
            age = now - p["born"]
            if age >= SMOKE_LIFE:
                self.cv.delete(p["item"])
                continue
            level = min(SMOKE_LEVELS - 1, int(age / SMOKE_LIFE * SMOKE_LEVELS))
            if level != p["level"]:
                p["level"] = level
                self.cv.itemconfig(p["item"], image=self._smoke_photo(p["idx"], level))
            self.cv.coords(p["item"], p["x"] + p["dx"] * age, p["y"] + p["dy"] * age)
            alive.append(p)
        self._puffs = alive

    def clear(self) -> None:
        for p in self._puffs:
            self.cv.delete(p["item"])
        self._puffs = []
