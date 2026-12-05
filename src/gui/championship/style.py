"""
Broadcast style kit for the championship screens.
Matches the main menu: carbon-navy surfaces, the slanted electric-blue selection bar,
APEX RUSH crest gold, condensed italic Bahnschrift type.
"""

from __future__ import annotations
import os
from functools import lru_cache
from typing import Optional, Tuple
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ASSET_DIR = os.path.join(ROOT_DIR, "assets")
UI_DIR = os.path.join(ASSET_DIR, "ui")
CHAMP_DIR = os.path.join(ASSET_DIR, "championship")


class C:
    """Colour tokens."""
    INK = "#06080d"
    NAVY_0 = "#080c14"
    NAVY_1 = "#0d1320"
    NAVY_2 = "#131b2b"
    NAVY_3 = "#1b2538"
    LINE = "#26324a"
    BLUE = "#1d63d6"
    BLUE_HI = "#3d8bff"
    BLUE_DEEP = "#123f8c"
    CYAN = "#7fd4ff"
    GOLD = "#d9a441"
    GOLD_HI = "#f3cf7a"
    RED = "#e0313b"
    AMBER = "#f5a524"
    GREEN = "#2fd27a"
    PURPLE = "#b06cff"
    WHITE = "#f4f6fa"
    TEXT = "#dfe5ee"
    MUTED = "#8b97ab"
    DIM = "#56627a"


def rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgba(hex_color: str, a: int) -> Tuple[int, int, int, int]:
    return (*rgb(hex_color), a)


def mix(c1: str, c2: str, t: float) -> str:
    a, b = rgb(c1), rgb(c2)
    return "#%02x%02x%02x" % tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


# Tk font tuples ---------------------------------------------------------------
COND = "Bahnschrift SemiBold Condensed"
COND_LIGHT = "Bahnschrift Light Condensed"
SEMI = "Bahnschrift SemiBold"
REG = "Bahnschrift"
BODY = "Segoe UI"


def f(size: int, family: str = COND, italic: bool = False, bold: bool = False):
    style = []
    if bold:
        style.append("bold")
    if italic:
        style.append("italic")
    return (family, size, " ".join(style)) if style else (family, size)


# PIL fonts --------------------------------------------------------------------
@lru_cache(maxsize=64)
def pil_font(size: int, weight: str = "SemiBold Condensed") -> ImageFont.FreeTypeFont:
    path = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "bahnschrift.ttf")
    try:
        font = ImageFont.truetype(path, size)
        try:
            font.set_variation_by_name(weight)
        except Exception:
            pass
        return font
    except Exception:
        try:
            return ImageFont.truetype("arialbd.ttf", size)
        except Exception:
            return ImageFont.load_default()


# Panel images -----------------------------------------------------------------
def slanted_panel(w: int, h: int, fill: str = "#0d1320", alpha: int = 215,
                  slant: int = 0, border: Optional[str] = None, border_alpha: int = 160,
                  top_accent: Optional[str] = None, accent_h: int = 3, glow: bool = False,
                  left_slant: bool = True, right_slant: bool = True) -> Image.Image:
    """
    Translucent panel with optional slanted ends (the menu's parallelogram language).
    slant = horizontal offset of the slanted edges in px.
    """
    ss = 2
    W, H, S = w * ss, h * ss, slant * ss
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pts = [
        (S if left_slant else 0, 0),
        (W, 0),
        (W - S if right_slant else W, H),
        (0, H),
    ]
    d.polygon(pts, fill=rgba(fill, alpha))
    # soft vertical sheen
    sheen = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sheen)
    for y in range(H):
        a = int(26 * (1 - y / max(1, H - 1)) ** 2)
        sd.line([(0, y), (W, y)], fill=(255, 255, 255, a))
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    img = Image.composite(Image.alpha_composite(img, sheen), img, mask)
    d = ImageDraw.Draw(img)
    if top_accent:
        A = accent_h * ss
        d.polygon([(pts[0][0], 0), (W, 0), (W - (S * A / H if right_slant else 0), A),
                   (pts[0][0] - (S * A / H if left_slant else 0), A)], fill=rgba(top_accent, 255))
    if border:
        d.line(pts + [pts[0]], fill=rgba(border, border_alpha), width=ss)
    img = img.resize((w, h), Image.LANCZOS)
    if glow:
        g = Image.new("RGBA", (w + 24, h + 24), (0, 0, 0, 0))
        g.paste(img, (12, 12), img)
        g = g.filter(ImageFilter.GaussianBlur(8))
        g.paste(img, (12, 12), img)
        return g
    return img


def gradient_bar(w: int, h: int, c1: str, c2: str, slant: int = 0, alpha1: int = 255, alpha2: int = 255) -> Image.Image:
    """Horizontal gradient parallelogram (the menu's blue selection bar)."""
    ss = 2
    W, H, S = w * ss, h * ss, slant * ss
    grad = Image.new("RGBA", (W, H))
    a, b = rgb(c1), rgb(c2)
    gd = ImageDraw.Draw(grad)
    for x in range(W):
        t = x / max(1, W - 1)
        col = tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))
        al = int(alpha1 + (alpha2 - alpha1) * t)
        gd.line([(x, 0), (x, H)], fill=(*col, al))
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon([(S, 0), (W, 0), (W - S, H), (0, H)], fill=255)
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    out.paste(grad, (0, 0), mask)
    # top highlight line
    ImageDraw.Draw(out).line([(S, ss), (W - ss, ss)], fill=(255, 255, 255, 70), width=ss)
    return out.resize((w, h), Image.LANCZOS)


def vignette(w: int, h: int, strength: int = 170) -> Image.Image:
    """Radial dark edge vignette (RGBA overlay)."""
    small = Image.new("L", (64, 40), 0)
    d = ImageDraw.Draw(small)
    for i in range(20):
        a = int(strength * (1 - i / 20) ** 2.2)
        d.rectangle([i * 1.6, i, 64 - i * 1.6, 40 - i], outline=a)
    small = small.filter(ImageFilter.GaussianBlur(3))
    mask = small.resize((w, h), Image.BICUBIC)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.putalpha(mask)
    return out


def load_image(*parts: str) -> Optional[Image.Image]:
    p = os.path.join(ASSET_DIR, *parts)
    if not os.path.exists(p):
        return None
    try:
        return Image.open(p).convert("RGBA")
    except Exception:
        return None


def cover(img: Image.Image, w: int, h: int, focus_x: float = 0.5, focus_y: float = 0.5) -> Image.Image:
    """Scale-to-cover crop (fast box pre-reduce, then BILINEAR)."""
    iw, ih = img.size
    # Backgrounds are huge and then darkened/blurred; a box pre-reduce is
    # visually indistinguishable and avoids scanning millions of pixels.
    f = max(1, min(iw // max(1, w), ih // max(1, h)))
    if f > 1:
        img = img.reduce(f)
        iw, ih = img.size
    s = max(w / iw, h / ih)
    nw, nh = max(1, int(iw * s + 0.5)), max(1, int(ih * s + 0.5))
    im = img.resize((nw, nh), Image.BILINEAR)
    x = int((nw - w) * focus_x)
    y = int((nh - h) * focus_y)
    return im.crop((x, y, x + w, y + h))


def backdrop(w: int, h: int, darkness: int = 200, blur: int = 6, source: str = "menu_bg_action.jpg",
             tint: str = "#060a12") -> Image.Image:
    """Blurred, darkened photographic backdrop in the menu's mood (fallback: navy gradient)."""
    src = load_image("ui", source) or load_image("ui", "menu_bg.jpg")
    if src is None:
        base = Image.new("RGB", (w, h), rgb(C.NAVY_0))
    else:
        base = cover(src, w, h, 0.62, 0.5).convert("RGB").filter(ImageFilter.GaussianBlur(blur))
    overlay = Image.new("RGB", (w, h), rgb(tint))
    base = Image.blend(base, overlay, darkness / 255.0)
    # diagonal light sweep like the menu split
    sweep = Image.new("L", (w, h), 0)
    sd = ImageDraw.Draw(sweep)
    sd.polygon([(int(w * 0.58), 0), (w, 0), (w, h), (int(w * 0.38), h)], fill=26)
    sweep = sweep.filter(ImageFilter.GaussianBlur(40))
    base = Image.composite(Image.new("RGB", (w, h), rgb("#2a4c8c")), base, sweep)
    v = vignette(w, h, 190)
    out = base.convert("RGBA")
    out.alpha_composite(v)
    return out.convert("RGB")
