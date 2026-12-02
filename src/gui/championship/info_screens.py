"""
Controls and Manual pages (same theme as the championship screens).
"""

from __future__ import annotations
from typing import List, Tuple

from PIL import Image

from src.gui.championship.base import CanvasScreen, glass, plate_button
from src.gui.championship.sprites import scaled, car_side, icon
from src.gui.championship.style import C, COND, SEMI, REG

CONTROL_GROUPS: List[Tuple[str, List[Tuple[str, str]]]] = [
    ("DURING THE RACE", [
        ("1 2 3 4", "Strategy: Balanced, Speed, Economy, Safety"),
        ("N", "Fire nitro now (1.5x speed, 2x fuel)"),
        ("P", "Pit stop this lap (fills up to 40)"),
        ("SPACE", "Pause / resume"),
        ("+  -", "Simulation speed 1x to 8x"),
        ("ESC", "Pause menu, then arrow keys + ENTER to choose"),
    ]),
    ("ROAD CLOSED POPUP", [
        ("1 2 3", "Pick reroute, shortest route or hold"),
        ("ENTER", "Take the recommended choice"),
    ]),
    ("MENUS & SCREENS", [
        ("↑ ↓ ← →", "Main menu and in-race menu: move the selection"),
        ("ENTER", "Open the highlighted option"),
        ("F8", "Full screen on / off"),
        ("ENTER", "Continue / start"),
        ("ESC", "Back"),
        ("CLICK", "Track Explorer & Lab: set start node A"),
        ("RIGHT CLICK", "Track Explorer & Lab: set target node B"),
        ("← →", "Algorithm Lab: step back / forward"),
    ]),
]

MANUAL_PAGES = [
    ("THE RACE", "car", [
        "Four cars, 1 to 3 laps on each circuit.",
        "A lap counts only after all checkpoints are passed in order, then the finish line.",
        "Your car drives itself along your strategy's best route - you make the calls.",
        "Finish order is by time. A car that runs out of fuel or is stranded is out (DNF).",
    ]),
    ("STRATEGY", "route", [
        "BALANCED weighs time, fuel, distance and risk evenly.",
        "SPEED takes the fastest roads and gravel shortcuts - burns more fuel.",
        "ECONOMY saves fuel. SAFETY avoids hard roads and hazards.",
        "Switching strategy re-plans your route instantly.",
    ]),
    ("FUEL & PIT STOPS", "fuel", [
        "Tank holds 100. Harder roads burn more fuel.",
        "Before the race a fuel plan picks the cheapest pit stops for the whole race.",
        "A stop adds up to 40 fuel and costs 5 seconds plus the detour.",
        "Press P for an extra stop. If fuel gets critical the car heads to the nearest station.",
    ]),
    ("NITRO", "nitro", [
        "Start with 1 bottle, carry up to 3. Collect more from glowing pickups.",
        "Press N: 1.5x speed on the current road, at double fuel burn.",
        "The briefing plans which pickups are worth the detour.",
        "Booster events bring collected pickups back.",
    ]),
    ("RACE CONTROL", "barrier", [
        "Oil and slow zones: road stays open but slower.",
        "Closed road near you: you choose - reroute, shortest route or hold.",
        "Closed road far ahead: rerouted automatically, the radio tells you.",
        "Fuel stations can go offline for a while - your pit plan adapts.",
    ]),
    ("RIVALS & POINTS", "podium", [
        "FERRANTE drives one fixed main route.  SATO takes every open shortcut.",
        "VOGEL always takes the shortest distance. Same race, same result - no randomness.",
        "Points: 25 18 15 12 10 8 6 4 2 1, plus 1 for the fastest lap.",
        "Ties: wins, then lower position sum, then best lap, then lower ID.",
    ]),
    ("KEYS & DISPLAY", "car", [
        "The game starts full screen. Press F8 at any time to leave or re-enter full screen.",
        "Arrow keys (up, down, left, right) move through the main menu and the in-race pause menu; ENTER opens the highlighted option.",
        "ESC closes an overlay or goes back one screen.",
        "Press M anywhere to mute or unmute all sound.",
    ]),
]


def keycap(text: str, h: int) -> Image.Image:
    w = max(int(h * 1.6), int(h * 0.42 * len(text) + h * 1.1))
    return plate_button("dark", w, h)


class ControlsScreen(CanvasScreen):
    BACKDROP = "bg_paddock"

    def build(self, w: int, h: int):
        u = self.u
        cv = self.canvas
        self.add_button("back", 56 * u, 40 * u, 150 * u, 44 * u, "BACK", self.on_escape, style="dark", size=14)
        self.text(226 * u, 52 * u, "HOW TO DRIVE", 13, C.GOLD, SEMI, anchor="w")
        self.text(224 * u, 86 * u, "CONTROLS", 40, C.WHITE, COND, italic=True, anchor="w")
        x0, y0 = 56 * u, 150 * u
        colw = (w - 112 * u - 40 * u) / 3
        for gi, (title, rows) in enumerate(CONTROL_GROUPS):
            x = x0 + gi * (colw + 20 * u)
            ch = 60 * u + len(rows) * 74 * u
            self.card(f"g{gi}", x, y0, colw, ch, alpha=165)
            self.text(x + 22 * u, y0 + 30 * u, title, 18, C.GOLD, COND, italic=True, anchor="w")
            for ri, (key, desc) in enumerate(rows):
                ry = y0 + 64 * u + ri * 74 * u
                kh = int(46 * u)
                cap = keycap(key, kh)
                cv.create_image(x + 22 * u, ry, image=self.photo(f"k{gi}_{ri}", cap), anchor="nw")
                self.text(x + 22 * u + cap.width / 2, ry + kh / 2, key, 15, C.WHITE, COND, italic=True)
                self.text(x + 36 * u + cap.width, ry + kh / 2, desc, 13, C.TEXT, SEMI, anchor="w",
                          width=int(colw - cap.width - 56 * u))
        # illustration strip
        iy = h - 150 * u
        for j, (name, label) in enumerate((("item_fuel", "PIT  P"), ("item_nitro", "NITRO  N"), ("prop_barrier", "ROAD CLOSED  1 2 3"))):
            ix = x0 + j * 280 * u
            img = scaled(name, height=int(80 * u)) if name != "prop_barrier" else scaled(name, width=int(110 * u))
            cv.create_image(ix + 50 * u, iy + 40 * u, image=self.photo(f"ill{j}", img))
            self.text(ix + 120 * u, iy + 40 * u, label, 18, C.WHITE, COND, italic=True, anchor="w")
        self.add_button("manual", w - 290 * u, h - 100 * u, 240 * u, 60 * u, "MANUAL",
                        lambda: self.app.show_screen("manual", back_to=getattr(self, "_back_to", "menu")), size=18)

    def on_escape(self):
        self._go_back()

    def _go_back(self):
        """Return to the screen this page was opened from (menu by default)."""
        back = getattr(self, "_back_to", "menu")
        if back == "racing":
            self.app.show_screen("racing", resume=True)
        else:
            self.app.show_screen(back if back in self.app.screens else "menu")


class ManualScreen(CanvasScreen):
    BACKDROP = "bg_paddock"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.page = 0
        for key in ("<Up>", "<Left>"):
            self.canvas.bind(key, lambda e: self._go(self.page - 1))
        for key in ("<Down>", "<Right>"):
            self.canvas.bind(key, lambda e: self._go(self.page + 1))

    def _go(self, p: int):
        self.page = p % len(MANUAL_PAGES)
        self.rebuild()

    def build(self, w: int, h: int):
        u = self.u
        cv = self.canvas
        self.add_button("back", 56 * u, 40 * u, 150 * u, 44 * u, "BACK", self.on_escape, style="dark", size=14)
        self.text(226 * u, 52 * u, "GAME MANUAL", 13, C.GOLD, SEMI, anchor="w")
        title, art, lines = MANUAL_PAGES[self.page]
        self.text(224 * u, 86 * u, title, 40, C.WHITE, COND, italic=True, anchor="w")
        # tabs
        x0, y = 56 * u, 150 * u
        tw = 300 * u
        for i, (t, _, _) in enumerate(MANUAL_PAGES):
            self.add_button(f"t{i}", x0, y + i * 62 * u, tw, 54 * u, t, (lambda ii=i: self._go(ii)),
                            style="primary" if i == self.page else "dark", size=16)
        # page card
        px = x0 + tw + 30 * u
        pw, ph = w - px - 56 * u, h - y - 60 * u
        self.card("page", px, y, pw, ph, alpha=165)
        # illustration
        ax, ay = px + pw - 300 * u, y + 40 * u
        if art == "car":
            img = car_side("bmw", int(280 * u))
        elif art == "route":
            img = car_side("solaris", int(280 * u))
        elif art == "fuel":
            img = scaled("item_fuel", height=int(200 * u))
        elif art == "nitro":
            img = scaled("item_nitro", height=int(220 * u))
        elif art == "barrier":
            img = scaled("prop_barrier", width=int(260 * u))
        else:
            img = car_side("rossa", int(280 * u))
        cv.create_image(ax + 140 * u, ay + 110 * u, image=self.photo("art", img))
        if art == "barrier":
            for j, ic in enumerate(("oil", "slow", "fuel")):
                cv.create_image(ax + 50 * u + j * 90 * u, ay + 230 * u, image=self.photo(f"ic{j}", icon(ic, int(64 * u))))
        if art == "podium":
            for j, lv in enumerate(("solaris", "verde")):
                cv.create_image(ax + 140 * u, ay + 200 * u + j * 90 * u, image=self.photo(f"pc{j}", car_side(lv, int(240 * u))))
        # text
        ty = y + 50 * u
        for line in lines:
            cv.create_oval(px + 34 * u, ty - 5 * u, px + 44 * u, ty + 5 * u, fill=C.BLUE_HI, outline="")
            self.text(px + 60 * u, ty, line, 17, C.WHITE, SEMI, anchor="w", width=int(pw - 420 * u))
            ty += 86 * u
        self.text(px + pw - 24 * u, y + ph - 24 * u, f"{self.page + 1} / {len(MANUAL_PAGES)}", 12, C.MUTED, SEMI, anchor="e")
        self.add_button("controls", w - 290 * u, 40 * u, 234 * u, 50 * u, "CONTROLS",
                        lambda: self.app.show_screen("controls", back_to=getattr(self, "_back_to", "menu")),
                        style="dark", size=16)

    def on_escape(self):
        self._go_back()

    def _go_back(self):
        """Return to the screen this page was opened from (menu by default)."""
        back = getattr(self, "_back_to", "menu")
        if back == "racing":
            self.app.show_screen("racing", resume=True)
        else:
            self.app.show_screen(back if back in self.app.screens else "menu")
