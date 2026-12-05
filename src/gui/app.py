"""
Master GUI Application Controller
Manages window lifecycle, screen transitions and the shared championship session.

Flow: splash -> menu -> (START CHAMPIONSHIP) season -> briefing -> racing -> results -> ... -> champion
                     -> (QUICK RACE) briefing -> racing -> results
                     -> explorer / lab / dashboard
"""

from __future__ import annotations
import os
import threading
import tkinter as tk
from typing import Dict, Optional
from PIL import ImageTk
from src.gui.sound import SOUND, TRANSITION_VOLUME, track_art
from src.gui.championship.sprites import preload_graphics
from src.gui.championship.base import preload_backdrops
from src.gui.theme import Theme
from src.gui.splash_screen import SplashScreen
from src.gui.screen_main_menu import MainMenuScreen
from src.gui.screen_track_explorer import TrackExplorerScreen
from src.gui.screen_algo_lab import AlgorithmLabScreen
from src.gui.screen_dashboard import DashboardScreen
from src.gui.championship import RaceScreen, BriefingScreen, SeasonIntroScreen, ResultsScreen, ChampionScreen
from src.gui.championship.info_screens import ControlsScreen, ManualScreen
from src.simulation.championship_session import ChampionshipSession


class SmartRacingApp:
    """Master application class for Smart Racing Championship."""

    def __init__(self, root: Optional[tk.Tk] = None):
        self.root = root if root else tk.Tk()
        self.root.title("Apex Rush Grand Prix — Smart Racing Championship")
        self.root.geometry("1280x800")
        self.root.minsize(1100, 700)
        self.root.configure(bg=Theme.BG_DARK)

        self.session: Optional[ChampionshipSession] = None
        self.current: Optional[str] = None
        for key in ("<KeyPress-m>", "<KeyPress-M>"):
            self.root.bind_all(key, self._on_mute_key, add="+")

        # Full-screen window: the game launches covering the whole screen (no
        # taskbar).  F8 toggles it (F11 works too), and maximising with the
        # title-bar button promotes the maximised window to real full screen.
        self._fullscreen = False
        self._fs_guard = False
        for _fs_key in ("<F8>", "<F11>"):
            self.root.bind_all(_fs_key, self._toggle_fullscreen, add="+")
        self.root.bind("<Configure>", self._on_root_configure, add="+")
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            self.root.after(0, lambda: self._set_fullscreen(True))

        self.container = tk.Frame(self.root, bg=Theme.BG_DARK)
        self.container.pack(fill="both", expand=True)
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

        self.screens: Dict[str, tk.Frame] = {}
        self._init_screens()
        # "Now playing" card: the per-track artwork box, slid in from the
        # top-right on each new song, held three seconds.
        self._now_card = tk.Label(self.root, bd=0, bg=Theme.BG_DARK, highlightthickness=0)
        self._now_photos: Dict[str, ImageTk.PhotoImage] = {}
        self._now_anim_id: Optional[str] = None
        self._now_hide_id: Optional[str] = None
        SOUND.on_song_change = self._on_song_changed
        # Warm the mixer, decode the three splash cues up front (BMW drive-by,
        # loading-screen layer, menu sting), then start the background decoders.
        # The splash retries pending loops each tick as a safety net.
        SOUND.warm_up()
        SOUND.prime_splash()
        threading.Thread(target=SOUND.preload, daemon=True, name="sfx-preload").start()
        threading.Thread(target=preload_graphics, daemon=True, name="gfx-preload").start()
        threading.Thread(target=preload_backdrops, daemon=True, name="bg-preload").start()
        self.show_screen("splash")
        self._music_poll_id = self.root.after(800, self._poll_music)

    def _init_screens(self):
        self.screens["splash"] = SplashScreen(self.container, self)
        self.screens["menu"] = MainMenuScreen(self.container, self)
        self.screens["explorer"] = TrackExplorerScreen(self.container, self)
        self.screens["racing"] = RaceScreen(self.container, self)
        self.screens["lab"] = AlgorithmLabScreen(self.container, self)
        self.screens["dashboard"] = DashboardScreen(self.container, self)
        self.screens["season"] = SeasonIntroScreen(self.container, self)
        self.screens["briefing"] = BriefingScreen(self.container, self)
        self.screens["results"] = ResultsScreen(self.container, self)
        self.screens["champion"] = ChampionScreen(self.container, self)
        self.screens["controls"] = ControlsScreen(self.container, self)
        self.screens["manual"] = ManualScreen(self.container, self)
        for screen in self.screens.values():
            screen.grid(row=0, column=0, sticky="nsew")

    # ------------------------------------------------------------------
    def selected_laps(self) -> int:
        menu = self.screens.get("menu")
        return menu.get_selected_laps() if menu is not None else 2

    def start_championship(self):
        self.session = ChampionshipSession(laps=self.selected_laps(), mode="championship")
        self.show_screen("season")

    def start_quick_race(self, circuit: int = 1):
        self.session = ChampionshipSession(laps=self.selected_laps(), mode="quick", rounds=[circuit])
        self.show_screen("briefing")

    def show_screen(self, screen_name: str, **kwargs):
        """Raises the requested screen and runs its show/hide hooks."""
        if screen_name not in self.screens:
            return
        target = self.screens[screen_name]
        prev = self.screens.get(self.current) if self.current else None

        # hide hooks
        if self.current == "splash" and screen_name != "splash":
            splash = self.screens.get("splash")
            if splash is not None:
                splash.stop_loading()
        if prev is not None and prev is not target:
            if self.current == "racing":
                prev.stop()
            elif hasattr(prev, "on_hide"):
                prev.on_hide()
            # The end-of-race crowd is cut the moment we leave its screen.
            if self.current in ("results", "champion"):
                SOUND.stop_loop("crowd")

        # The splash hands over to the menu with a short sting; the playlist
        # only starts once that sting has died away.
        from_splash = self.current == "splash" and screen_name == "menu"

        self.current = screen_name
        target.tkraise()
        if from_splash:
            # The sting's main hit lands around 1 s; fade it out then so the
            # playlist takes over exactly as it dies away.
            SOUND.play_bounded("transition", duration=2.0, volume=TRANSITION_VOLUME, key="sting")
            self.root.after(1000, self._hand_off_menu_music)
        else:
            SOUND.music_for_screen(screen_name)
        if screen_name in ("controls", "manual"):
            target._back_to = kwargs.get("back_to", "menu")
        if screen_name == "results" or screen_name == "champion":
            self._play_crowd(4.0)
            if screen_name == "champion" and self._human_won("champion"):
                SOUND.play_bounded("victory", duration=6.0, volume=1.0)

        # show hooks
        if screen_name == "splash":
            target.start_loading()
        elif screen_name == "racing":
            mode = kwargs.get("mode")
            if kwargs.get("resume") and target.engine is not None:
                # Coming back from the manual/controls pages: keep the race
                # exactly as it was (paused with the pause menu open).
                target.resume()
                return
            if self.session is None or mode is not None:
                if mode == "championship":
                    self.session = ChampionshipSession(laps=self.selected_laps(), mode="championship")
                else:
                    self.session = ChampionshipSession(laps=self.selected_laps(), mode="quick", rounds=[1])
            target.start(self.session)
        elif hasattr(target, "on_show"):
            target.on_show()

    def run(self):
        self.root.mainloop()

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Full screen
    def _set_fullscreen(self, on: bool):
        try:
            self.root.attributes("-fullscreen", bool(on))
        except tk.TclError:
            return
        self._fullscreen = bool(on)

    def _toggle_fullscreen(self, _event=None):
        self._set_fullscreen(not self._fullscreen)
        return "break"

    def _on_root_configure(self, event=None):
        """Maximising with the title-bar button goes truly full screen.

        A maximised window still leaves the taskbar in front of the game, so a
        window that reports itself as zoomed is promoted to -fullscreen (which
        covers the taskbar).  The guard stops the Configure storm from
        re-entering while the switch is in flight.
        """
        if event is not None and event.widget is not self.root:
            return
        if self._fullscreen or self._fs_guard:
            return
        try:
            if self.root.state() == "zoomed":
                self._fs_guard = True
                self.root.after(80, self._promote_to_fullscreen)
        except tk.TclError:
            pass

    def _promote_to_fullscreen(self):
        self._fs_guard = False
        try:
            if not self._fullscreen and self.root.state() == "zoomed":
                self._set_fullscreen(True)
        except tk.TclError:
            pass

    def _on_mute_key(self, _event=None):
        SOUND.toggle_mute()
        menu = self.screens.get("menu") if getattr(self, "screens", None) else None
        if menu is not None and getattr(menu, "_sound_open", False):
            menu._refresh_sound_modal()

    def _poll_music(self):
        """Keeps the four-song playlist rolling; also resumes it after a race."""
        try:
            SOUND.poll_music()
        except Exception:
            pass
        self._music_poll_id = self.root.after(800, self._poll_music)

    def _play_crowd(self, seconds: float):
        """Short crowd burst that fades out on its own (16 s file is too long)."""
        SOUND.play_bounded("crowd_cheer", duration=seconds + 1.0, volume=0.9, key="crowd")
        self.root.after(int(seconds * 1000) + 200, lambda: SOUND.stop_loop("crowd", 500))

    def _hand_off_menu_music(self):
        """The sting has faded: let the playlist take over on the menu."""
        SOUND.stop_loop("sting", 250)
        if self.current == "menu":
            SOUND.start_playlist()

    # ------------------------------------------------------------------
    # "Now playing" card
    _NOW_CARD_WIDTH = 500

    def _now_photo(self, name: str) -> Optional[ImageTk.PhotoImage]:
        """Card artwork for a song, scaled once and cached."""
        cached = self._now_photos.get(name)
        if cached is not None:
            return cached
        art = track_art(name, self._NOW_CARD_WIDTH)
        if art is None:
            return None
        try:
            photo = ImageTk.PhotoImage(art)
        except tk.TclError:
            return None
        self._now_photos[name] = photo
        return photo

    def _on_song_changed(self, name: str):
        """Slide the card in for three seconds whenever a new song starts."""
        if not name:
            return
        card = getattr(self, "_now_card", None)
        if card is None:
            return
        try:
            photo = self._now_photo(name)
            if photo is None:
                return
            card.configure(image=photo)
            self._cancel_now_anim()
            off = self._NOW_CARD_WIDTH + 20
            card.place(relx=1.0, x=off, y=16, anchor="ne")
            card.lift()
            self._slide_now(off, -20, self._now_hold)
        except tk.TclError:
            pass

    def _cancel_now_anim(self):
        for attr in ("_now_anim_id", "_now_hide_id"):
            aid = getattr(self, attr, None)
            if aid:
                try:
                    self.root.after_cancel(aid)
                except Exception:
                    pass
                setattr(self, attr, None)

    def _slide_now(self, start: int, target: int, done):
        """Ease the card from `start` to `target` (ease-out, 12 frames)."""
        card = self._now_card
        steps = 12

        def step(i: int = 0):
            self._now_anim_id = None
            try:
                t = min(1.0, (i + 1) / steps)
                ease = 1.0 - (1.0 - t) ** 3
                card.place_configure(x=int(start + (target - start) * ease))
                if t < 1.0:
                    self._now_anim_id = self.root.after(14, lambda: step(i + 1))
                else:
                    done()
            except tk.TclError:
                pass

        step()

    def _now_hold(self):
        self._now_hide_id = self.root.after(3000, self._now_leave)

    def _now_leave(self):
        self._now_hide_id = None
        self._slide_now(-20, self._NOW_CARD_WIDTH + 20, self._now_remove)

    def _now_remove(self):
        try:
            self._now_card.place_forget()
        except tk.TclError:
            pass

    def _human_won(self, screen_name: str) -> bool:
        """True when the player (racer 1) won the round or the championship."""
        s = self.session
        if s is None:
            return False
        if screen_name == "champion":
            champ = s.champion()
            return bool(champ and champ.racer_id == 1)
        if s.history:
            results = s.history[-1].results
            return bool(results and results[0].racer_id == 1)
        return False

