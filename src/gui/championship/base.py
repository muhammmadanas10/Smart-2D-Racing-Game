"""
Base class for the full-bleed championship screens (season intro, briefing, results, champion).
Backgrounds and button plates are AI-generated images; Pillow only scales / crops / darkens them.
"""

from __future__ import annotations
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Tuple

import tkinter as tk
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageTk

from src.gui.sound import SOUND
from src.gui.championship.style import C, COND, SEMI, cover
from src.gui.championship.sprites import raw_image, work_sprite


def px(size: float, u: float, minimum: int = 7) -> int:
    return -max(minimum, int(round(size * u)))


@lru_cache(maxsize=32)
def ai_backdrop(name: str, w: int, h: int, left_shade: float = 0.72, overall: float = 0.62) -> Image.Image:
    """AI background, cover-cropped, with a soft left-to-right shade so text stays readable."""
    src = raw_image(name)
    if src is None:
        return Image.new("RGB", (w, h), (8, 12, 20))
    img = cover(src.convert("RGBA"), w, h, 0.5, 0.5).convert("RGB")
    img = ImageEnhance.Brightness(img).enhance(overall)
    shade = Image.new("L", (64, 8))
    sd = ImageDraw.Draw(shade)
    for x in range(64):
        sd.line([(x, 0), (x, 8)], fill=int(255 * left_shade * max(0.0, 1 - x / 52) ** 1.4))
    shade = shade.resize((w, h), Image.BILINEAR)
    img = Image.composite(Image.new("RGB", (w, h), (4, 7, 14)), img, shade)
    bottom = Image.new("L", (8, 64))
    bd = ImageDraw.Draw(bottom)
    for y in range(64):
        bd.line([(0, y), (8, y)], fill=int(200 * max(0.0, (y - 34) / 30) ** 1.6))
    return Image.composite(Image.new("RGB", (w, h), (4, 7, 14)), img, bottom.resize((w, h), Image.BILINEAR))


def preload_backdrops(w: int = 1280, h: int = 800) -> None:
    """Warm the two shared AI backdrops used by every menu screen."""
    for name in ("bg_paddock", "bg_pitwall"):
        try:
            ai_backdrop(name, w, h)
        except Exception:
            pass


@lru_cache(maxsize=512)
def plate_button(style: str, w: int, h: int, hover: bool = False) -> Image.Image:
    """AI button plate stretched to size (blue = primary, dark = secondary).

    Cached: screens rebuild often and the same button sizes are reused dozens of
    times.  BILINEAR is used for the small plate slices instead of LANCZOS; at
    button size the difference is invisible but it is several times faster.
    """
    base = work_sprite("ui_button_blue" if style == "primary" else "ui_button_dark")
    w, h = max(1, int(w)), max(1, int(h))
    bw, bh = base.size
    # The source plates are ~3700 px wide.  Pre-reduce them with the fast box
    # filter so the quality resample only touches a few thousand pixels.
    f = max(1, bh // max(1, h))
    if f > 1:
        base = base.reduce(f)
        bw, bh = base.size
    cap = int(bh * 1.0)                       # native width of each slanted end cap
    s = h / bh
    cap_t = int(round(cap * s))
    if w > 2 * cap_t + 4:
        # 3-slice: end caps keep their true slant, only the flat middle stretches
        left = base.crop((0, 0, cap, bh)).resize((cap_t, h), Image.BILINEAR)
        right = base.crop((bw - cap, 0, bw, bh)).resize((cap_t, h), Image.BILINEAR)
        mid = base.crop((cap, 0, bw - cap, bh)).resize((w - 2 * cap_t, h), Image.BILINEAR)
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        img.paste(left, (0, 0))
        img.paste(mid, (cap_t, 0))
        img.paste(right, (w - cap_t, 0))
    else:
        img = base.resize((w, h), Image.BILINEAR)
    if hover:
        rgb = ImageEnhance.Brightness(img.convert("RGB")).enhance(1.45).convert("RGBA")
        rgb.putalpha(img.getchannel("A"))
        img = rgb
    return img


@lru_cache(maxsize=256)
def glass(w: int, h: int, alpha: int = 150, radius: int = 10) -> Image.Image:
    """Dark translucent backing card for content over a photo background."""
    w, h = max(1, int(w)), max(1, int(h))
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=(6, 10, 18, alpha),
                                          outline=(255, 255, 255, 28), width=1)
    return img


class CanvasScreen(tk.Frame):
    BACKDROP = "bg_paddock"

    def __init__(self, parent, app):
        super().__init__(parent, bg=C.INK)
        self.app = app
        self.canvas = tk.Canvas(self, bg=C.INK, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.imgs: Dict[str, Any] = {}
        self._btn_photos: Dict[Tuple[str, int, int, bool], ImageTk.PhotoImage] = {}
        self.buttons: List[Dict[str, Any]] = []
        self._hover: Optional[str] = None
        self._size = (0, 0)
        self._visible = False
        self._resize_id: Optional[str] = None
        self._bg_cache: Dict[Tuple[int, int], Image.Image] = {}
        self.u = 1.0
        self.canvas.bind("<Configure>", self._on_configure)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Return>", lambda e: self.on_enter())
        self.canvas.bind("<Escape>", lambda e: self.on_escape())

    # ---------------------------------------------------------------- hooks
    def on_show(self):
        self._visible = True
        if self._resize_id:
            self.after_cancel(self._resize_id)
            self._resize_id = None
        self.canvas.focus_set()
        self.rebuild()

    def on_hide(self):
        self._visible = False

    def on_enter(self):
        pass

    def on_escape(self):
        pass

    def build(self, w: int, h: int):
        raise NotImplementedError

    # ---------------------------------------------------------------- layout
    def rebuild(self):
        w = max(400, self.canvas.winfo_width())
        h = max(300, self.canvas.winfo_height())
        if w <= 400 and h <= 300:
            w, h = 1280, 800
        self._size = (w, h)
        self.u = min(w / 1600.0, h / 1000.0)
        self.canvas.delete("all")
        self.buttons = []
        self.imgs = {}
        bg = self._bg_cache.get((w, h))
        if bg is None:
            bg = ai_backdrop(self.BACKDROP, w, h)
            self._bg_cache = {(w, h): bg}
        self.imgs["bg"] = ImageTk.PhotoImage(bg)
        self.canvas.create_image(0, 0, image=self.imgs["bg"], anchor="nw")
        self.build(w, h)
        self._refresh_buttons()

    def _on_configure(self, event):
        if event.width < 100 or event.height < 100 or (event.width, event.height) == self._size:
            return
        if self._resize_id:
            self.after_cancel(self._resize_id)
        self._resize_id = self.after(70, self._resize_now)

    def _resize_now(self):
        self._resize_id = None
        # Hidden screens are still mapped (they are stacked behind the visible
        # one), so mapping alone is not enough: only lay out the active screen.
        if not self._visible or not self.winfo_ismapped():
            return
        w = max(400, self.canvas.winfo_width())
        h = max(300, self.canvas.winfo_height())
        if (w, h) == self._size:
            return
        self.rebuild()

    # ---------------------------------------------------------------- helpers
    def photo(self, key: str, img: Image.Image) -> ImageTk.PhotoImage:
        self.imgs[key] = ImageTk.PhotoImage(img)
        return self.imgs[key]

    def text(self, x, y, s, size, color=C.WHITE, family=COND, italic=False, anchor="center", width=None, tags=()):
        font = (family, px(size, self.u), "italic") if italic else (family, px(size, self.u))
        kw = {"width": width} if width else {}
        return self.canvas.create_text(x, y, text=s, fill=color, font=font, anchor=anchor, tags=tags, **kw)

    def card(self, key, x, y, w, h, alpha=150, anchor="nw"):
        return self.canvas.create_image(x, y, image=self.photo(key, glass(int(w), int(h), alpha, int(12 * self.u))), anchor=anchor)

    def _btn_photo(self, style: str, w: int, h: int, hover: bool = False) -> ImageTk.PhotoImage:
        """One PhotoImage per (style, size, hover) so repeated buttons share it."""
        key = (style, int(w), int(h), bool(hover))
        ph = self._btn_photos.get(key)
        if ph is None:
            ph = ImageTk.PhotoImage(plate_button(style, int(w), int(h), hover))
            self._btn_photos[key] = ph
        return ph

    def add_button(self, key: str, x: float, y: float, w: float, h: float, label: str, cmd: Callable[[], None],
                   style: str = "primary", size: float = 18, hint: str = ""):
        u = self.u
        w, h = int(w), int(h)
        self.imgs[f"btn_{key}"] = self._btn_photo(style, w, h)
        self.imgs[f"btn_{key}_h"] = self._btn_photo(style, w, h, hover=True)
        img = self.canvas.create_image(x, y, image=self.imgs[f"btn_{key}"], anchor="nw")
        self.canvas.create_text(x + w / 2, y + h / 2, text=label, fill=C.WHITE, font=(COND, px(size, u), "italic"))
        self.buttons.append({"key": key, "box": (x, y, x + w, y + h), "img": img, "cmd": cmd})

    def _refresh_buttons(self):
        for b in self.buttons:
            name = f"btn_{b['key']}_h" if self._hover == b["key"] else f"btn_{b['key']}"
            if b.get("img") is not None and name in self.imgs:
                self.canvas.itemconfig(b["img"], image=self.imgs[name])

    def _hit(self, x, y) -> Optional[Dict[str, Any]]:
        for b in reversed(self.buttons):
            x0, y0, x1, y1 = b["box"]
            if x0 <= x <= x1 and y0 <= y <= y1:
                return b
        return None

    def _on_motion(self, event):
        b = self._hit(event.x, event.y)
        key = b["key"] if b else None
        if key != self._hover:
            self._hover = key
            self.canvas.configure(cursor="hand2" if b else "")
            if b:
                SOUND.play("ui_hover", 0.35)
            self._refresh_buttons()

    def _on_click(self, event):
        self.canvas.focus_set()
        b = self._hit(event.x, event.y)
        if b:
            SOUND.play("ui_click")
            b["cmd"]()

    def header(self, w: int, kicker: str, title: str):
        u = self.u
        self.text(60 * u, 62 * u, kicker, 14, C.GOLD, SEMI, anchor="w")
        self.text(56 * u, 102 * u, title, 50, C.WHITE, COND, italic=True, anchor="w")
