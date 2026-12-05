"""
AI-generated sprite library (assets/championship/sprites, produced by scripts/process_ai_assets.py).
Pillow is only used here to scale, rotate (pre-cached angles), tint and mask these images.
"""

from __future__ import annotations
import os
from functools import lru_cache
from typing import Optional, Tuple

from PIL import Image, ImageEnhance

from src.gui.championship.style import CHAMP_DIR

SPRITE_DIR = os.path.join(CHAMP_DIR, "sprites")
RAW_DIR = os.path.join(CHAMP_DIR, "raw")

TEAM_SPRITE = {"bmw": "bmw", "rossa": "rossa", "solaris": "solaris", "verde": "verde"}


@lru_cache(maxsize=128)
def sprite(name: str) -> Image.Image:
    p = os.path.join(SPRITE_DIR, name if name.endswith(".png") else name + ".png")
    if not os.path.exists(p):
        return Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    return Image.open(p).convert("RGBA")


@lru_cache(maxsize=128)
def work_sprite(name: str, max_dim: int = 640) -> Image.Image:
    """Source sprite box-reduced once to a sane working size.

    The AI art is up to ~4000 px wide; every HUD resize from the full image is
    expensive.  Keeping a 640 px working copy makes all later scaling cheap.
    """
    img = sprite(name)
    if max(img.width, img.height) > max_dim:
        img = img.copy()
        img.thumbnail((max_dim, max_dim), Image.BOX)
    return img


@lru_cache(maxsize=256)
def has_sprite(name: str) -> bool:
    return os.path.exists(os.path.join(SPRITE_DIR, name if name.endswith(".png") else name + ".png"))


PRELOAD_SPRITES = (
    "ui_button_blue", "ui_button_dark",
    "car_bmw_top", "car_bmw_side", "car_rossa_top", "car_rossa_side",
    "car_solaris_top", "car_solaris_side", "car_verde_top", "car_verde_side",
    "item_fuel", "item_nitro", "prop_barrier", "obs_oil", "old_oil_spill",
    "obs_roadblock", "obs_slow", "cone_0", "pickup_pad", "prop_booth",
)


def preload_graphics() -> None:
    """Warm the sprite + 640 px working-image caches on a worker thread."""
    for name in PRELOAD_SPRITES:
        try:
            work_sprite(name)
        except Exception:
            pass


def first_sprite(*names: str) -> str:
    """First of several sprite names that exists (round-2 art first, older art as fallback)."""
    for n in names:
        if has_sprite(n):
            return n
    return names[-1]


def sprite_family(prefix: str) -> list:
    """prefix_0, prefix_1, ... that exist."""
    out, i = [], 0
    while has_sprite(f"{prefix}_{i}"):
        out.append(f"{prefix}_{i}")
        i += 1
    return out


@lru_cache(maxsize=16)
def raw_image(name: str) -> Optional[Image.Image]:
    for ext in (".png", ".jpg"):
        p = os.path.join(RAW_DIR, name + ext)
        if os.path.exists(p):
            return Image.open(p).convert("RGB")
    return None


def _fast_resize(img: Image.Image, width: int, height: int) -> Image.Image:
    """Downscale a huge source sprite cheaply: box-reduce first, then BILINEAR.

    The AI source art is up to ~4000 px wide, so a direct resize to a 30 px HUD
    icon scans millions of pixels.  ``reduce`` uses an integer box filter and is
    an order of magnitude faster; the final BILINEAR pass cleans up the result.
    """
    width, height = max(1, int(width)), max(1, int(height))
    if width < img.width and height < img.height:
        f = min(img.width // width, img.height // height)
        if f > 1:
            img = img.reduce(f)
    return img.resize((width, height), Image.BILINEAR)


@lru_cache(maxsize=256)
def scaled(name: str, width: int = 0, height: int = 0) -> Image.Image:
    """Sprite scaled to a width or height (aspect kept)."""
    img = work_sprite(name)
    if width and not height:
        height = max(1, int(img.height * width / img.width))
    elif height and not width:
        width = max(1, int(img.width * height / img.height))
    elif not width and not height:
        return img
    return _fast_resize(img, width, height)


@lru_cache(maxsize=256)
def fit(name: str, box_w: int, box_h: int) -> Image.Image:
    img = work_sprite(name)
    s = min(box_w / img.width, box_h / img.height)
    return _fast_resize(img, max(1, int(img.width * s)), max(1, int(img.height * s)))


def car_side(livery: str, width: int) -> Image.Image:
    return scaled(f"car_{TEAM_SPRITE.get(livery, 'bmw')}_side", width=width)


def car_top(livery: str, length: int) -> Image.Image:
    return scaled(f"car_{TEAM_SPRITE.get(livery, 'bmw')}_top", width=length)


@lru_cache(maxsize=2000)
def car_top_rotated(livery: str, length: int, bucket: int) -> Image.Image:
    """Pre-cached rotation (4 degree steps); sprites face right (+x)."""
    return car_top(livery, length).rotate(-bucket * 4.0, resample=Image.BICUBIC, expand=True)


def rotated_car(livery: str, length: int, angle_deg: float) -> Image.Image:
    return car_top_rotated(livery, length, int(round(angle_deg / 4.0)) % 90)


@lru_cache(maxsize=64)
def dimmed(name: str, width: int, factor: float = 0.35) -> Image.Image:
    img = scaled(name, width=width)
    rgb = ImageEnhance.Brightness(ImageEnhance.Color(img.convert("RGB")).enhance(0.1)).enhance(factor)
    out = rgb.convert("RGBA")
    out.putalpha(img.getchannel("A"))
    return out


def fill_level(name: str, height: int, frac: float, color: Tuple[int, int, int] = (255, 200, 60)) -> Image.Image:
    """Item sprite with its lower `frac` tinted as a fill gauge (e.g. fuel can level)."""
    img = scaled(name, height=height).copy()
    frac = max(0.0, min(1.0, frac))
    cut = int(img.height * (1 - frac))
    base = dimmed(name, img.width, 0.45)
    out = base.copy()
    if cut < img.height:
        out.paste(img.crop((0, cut, img.width, img.height)), (0, cut), img.crop((0, cut, img.width, img.height)))
    return out


ICON_SPRITE = {
    "fuel": ("item_fuel",), "nitro": ("item_nitro",), "oil": ("obs_oil", "old_oil_spill"),
    "barrier": ("prop_barrier",), "roadblock": ("obs_roadblock", "prop_barrier"),
    "slow": ("obs_slow", "cone_0"), "pad": ("pickup_pad", "item_nitro"),
    "pit": ("item_fuel",), "flag": ("prop_booth",), "warning": ("cone_0",),
}


@lru_cache(maxsize=128)
def icon(kind: str, size: int = 26, state: str = "on") -> Image.Image:
    name = first_sprite(*ICON_SPRITE.get(kind, ("cone_0",)))
    img = fit(name, size, size)
    if state != "on":
        return dimmed(name, img.width)
    return img
