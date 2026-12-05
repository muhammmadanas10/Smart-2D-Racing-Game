"""
Optional sound and music (pygame-ce mixer; Tkinter itself has no audio).

Files live in assets/sounds/ (or the music/ and sfx/ sub-folders).  The game asks
for logical names; SFX_ALIASES maps those to the real files you dropped in.

The game never depends on sound:
  * pygame-ce missing, no audio device, or a file missing  -> that sound is silently skipped
  * running under pytest (or SMART_RACING_NO_SOUND=1)       -> the mixer is never started
M toggles mute anywhere in the game.  Volumes are live and can be changed from the
SOUND OPTIONS panel on the main menu.
"""

from __future__ import annotations
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SOUND_DIR = os.path.join(ROOT, "assets", "sounds")
TRACK_ART_DIR = os.path.join(ROOT, "assets", "ui", "tracks")
EXTENSIONS = (".ogg", ".mp3", ".wav", ".flac")
_MISSING = object()

# ---- default volumes (0.0 - 1.0) -----------------------------------------------------------
MUSIC_VOLUME = 0.45
SFX_VOLUME = 1.0
ENGINE_VOLUME = 0.090         # your car: a bed under the nitro/tyres cues
OTHER_CARS_VOLUME = 0.070      # opponents' engine bed
SPLASH_ENGINE_VOLUME = 0.085  # BMW drive-by on the loading screen
SPLASH_LOADING_VOLUME = 0.40  # overlapping loading-screen layer
TRANSITION_VOLUME = 1.0       # loading screen -> main menu sting, a little loud
VOLUME_STEP = 0.1

# The fuel nozzle and nitro recordings are much quieter than the engine beds, so
# their channel volume alone (max 1.0) cannot balance the mix.  These gains scale
# the decoded samples once; the boost is peak-limited so nothing ever distorts.
SFX_BOOST: Dict[str, float] = {
    "pit_refuel": 1.45,        # "Fuel refill" is a very quiet recording
    "pickup_nitro": 1.06,      # nitro bottle: already near full scale
    "nitro_fire": 1.06,        # nitro burner: already near full scale
}

# Seconds skipped from the head of a file when it is decoded.  The loading-screen
# track has ~3 s of near-silence before the music starts, which is most of the
# splash; play the part that is actually audible instead.
SFX_TRIM: Dict[str, float] = {
    "loading_screen": 3.2,
}

# ---- the four songs that loop everywhere except during a race ------------------------------
# Each entry: display name shown in SOUND OPTIONS + the exact file stem in assets/sounds/.
# `art` names the cropped card artwork for that song (assets/ui/tracks/), used by the
# in-game "now playing" card and by the SOUND OPTIONS panel on the main menu.
MUSIC_PLAYLIST: Tuple[Dict[str, str], ...] = (
    {"name": "BANNERS - Shine A Light", "file": "BANNERS - Shine A Light - BannersVEVO",
     "art": "shine_a_light.png"},
    {"name": "BANNERS - Someone To You", "file": "BANNERS - Someone To You - BannersVEVO",
     "art": "someone_to_you.png"},
    {"name": "KANA-BOON - Silhouette (Naruto OP 16)",
     "file": "Naruto Shippuden Opening 16  Silhouette by KANA-BOON - Crunchyroll",
     "art": "silhouette.png"},
    {"name": "TI presents The PC - Da Ya Thang",
     "file": "TI presents The PC - Da Ya Thang - Need for Speed Most Wanted Soundtrack - 1080p - Julius",
     "art": "da_ya_thang.png"},
)


def track_art_path(name: str) -> Optional[str]:
    """Absolute path of the card artwork for a playlist display name."""
    for entry in MUSIC_PLAYLIST:
        if entry["name"] == name and entry.get("art"):
            return os.path.join(TRACK_ART_DIR, entry["art"])
    return None


def track_art(name: str, width: int):
    """The card artwork for `name`, scaled to `width` with its aspect kept."""
    path = track_art_path(name)
    if not path or not os.path.exists(path):
        return None
    try:
        from PIL import Image
        im = Image.open(path).convert("RGB")
        height = max(1, round(im.height * width / im.width))
        return im.resize((width, height), Image.LANCZOS)
    except Exception:
        return None

# Logical effect name -> candidate file stems (first match wins).  The extra spellings make the
# game tolerant of the small differences people use when naming files by hand.
SFX_ALIASES: Dict[str, Tuple[str, ...]] = {
    "engine_loop": ("My Car", "My car"),
    "other_engines": ("Other Cars", "Other cars"),
    "engine_start": ("Engine starting", "Engine Starting", "Engine start"),
    "retire": ("Engine Faliure", "Engine Failure", "engine failure"),
    "pit_refuel": ("Fuel refill", "Fuel Refill", "fuel refill"),
    "nitro_fire": ("Turbo Nitrous High Quality Loop - Audio Nations", "Turbo Nitrous"),
    "pickup_nitro": ("Nitrous Equipment", "Nitrous equipment"),
    "road_closed": ("Road Closed Warning", "Road Closed", "Road closed"),
    "crowd_cheer": ("Crowd cheering", "Crowd Cheering", "Crowd cheer"),
    "victory": ("Victory sound", "Victory Sound", "Victory"),
    # The user's dedicated file wins; Engine starting is a sensible stand-in
    # until a file literally called "Loading screen sound" is dropped in.
    "loading_screen": ("Loading screen sound", "Loading Screen Sound",
                       "Loading screen", "Engine starting", "Engine Starting"),
    "transition": ("Transition sound", "Transition Sound", "Transition"),
}

# Screens that must stay silent.  The playlist starts only after the splash:
# the loading screen has its own engine + loading-screen sound instead.
NO_MUSIC_SCREENS = {"splash"}

# The playlist keeps playing during a race, but as a quiet bed under the engines:
# the set MUSIC VOLUME is scaled by this gain while the racing screen is active.
RACE_MUSIC_GAIN = 0.20


class SoundSystem:
    def __init__(self):
        self.ok = False
        self.muted = False
        self.music_volume = MUSIC_VOLUME
        self._music_gain = 1.0          # extra scale applied on top of music_volume (race bed)
        self.sfx_volume = SFX_VOLUME
        self._tried = False
        self._pg = None
        self._cache: Dict[str, object] = {}
        self._load_lock = threading.Lock()                  # only one Sound decode at a time
        self._loops: Dict[str, Tuple[object, float]] = {}   # key -> (channel, base volume)
        self._pending_loops: Dict[str, Tuple[str, float]] = {}  # loops waiting for a free decoder
        self._last: Dict[str, float] = {}                   # anti-spam: last time each sound started
        # music playlist state
        self._song_idx = 0
        self._playlist_mode = False
        self._music_loaded = False
        self._music_started = 0.0
        self._track_name = MUSIC_PLAYLIST[0]["name"]
        # Called with the display name whenever a new song starts; the app uses
        # it for the short "now playing" toast in the top-right corner.
        self.on_song_change = None

    # ------------------------------------------------------------------ setup
    def warm_up(self) -> bool:
        """Initialise the mixer before the splash asks for its first sound."""
        return self._init()

    def _init(self) -> bool:
        if self._tried:
            return self.ok
        self._tried = True
        if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("SMART_RACING_NO_SOUND"):
            return False
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame
            pygame.mixer.pre_init(44100, -16, 2, 512)
            pygame.mixer.init()
            pygame.mixer.set_num_channels(24)
            self._pg = pygame
            self.ok = True
        except Exception:
            self.ok = False
        return self.ok

    @staticmethod
    def _find_in(folder: str, name: str) -> Optional[str]:
        """Look in assets/sounds/<folder>/ first, then assets/sounds/ itself."""
        for base in (os.path.join(SOUND_DIR, folder), SOUND_DIR):
            for ext in EXTENSIONS:
                p = os.path.join(base, name + ext)
                if os.path.exists(p):
                    return p
        return None

    @classmethod
    def _find_sfx(cls, name: str) -> Optional[str]:
        for stem in SFX_ALIASES.get(name, (name,)):
            path = cls._find_in("sfx", stem)
            if path is not None:
                return path
        return None

    @classmethod
    def _find_music(cls, stem: str) -> Optional[str]:
        return cls._find_in("music", stem)

    def _sound(self, name: str, wait: float = 0.0):
        cached = self._cache.get(name, _MISSING)
        if cached is not _MISSING:
            return cached
        # Never make the UI wait for a long MP3 decode.  The preload thread holds
        # this lock while decoding; if it is busy we return None (and `play` may
        # retry with a short `wait`).
        if wait > 0.0:
            got = self._load_lock.acquire(timeout=wait)
        else:
            got = self._load_lock.acquire(blocking=False)
        if not got:
            return None
        try:
            if name in self._cache:
                return self._cache[name]
            path = self._find_sfx(name)
            try:
                snd = self._pg.mixer.Sound(path) if path else None
            except Exception:
                snd = None
            snd = self._process(name, snd)
            self._cache[name] = snd
            return snd
        finally:
            self._load_lock.release()

    def _process(self, name: str, snd):
        """Trim the leading silence and apply the mix boost to a decoded sound."""
        trim = SFX_TRIM.get(name, 0.0)
        gain = SFX_BOOST.get(name, 1.0)
        if snd is None or (trim <= 0.0 and gain <= 1.0):
            return snd
        try:
            import numpy as np
            raw = self._pg.sndarray.array(snd)
            if not np.issubdtype(raw.dtype, np.integer):
                return snd
            if trim > 0.0:
                samples_per_sec = (self._pg.mixer.get_init() or (44100,))[0]
                start = int(trim * samples_per_sec)
                if 0 < start < len(raw):
                    raw = raw[start:]
            if gain > 1.0:
                info = np.iinfo(raw.dtype)
                peak = float(np.abs(raw.astype(np.float32)).max())
                if peak <= 0.0:
                    return snd
                gain = min(gain, info.max / peak)   # peak-limited: no clipping
                if gain > 1.0:
                    scaled = np.clip(raw.astype(np.float32) * gain, info.min, info.max)
                    raw = scaled.astype(raw.dtype)
            return self._pg.sndarray.make_sound(np.ascontiguousarray(raw))
        except Exception:
            return snd

    def prime_splash(self) -> None:
        """Decode the loading-screen cues before the splash appears.

        The preload thread shares the same decoder, so without this a 2.7 s
        splash would ask for its sounds while that thread is still busy: the
        BMW drive-by would start long after the car pulled away and the sting
        at the end of the loading screen would be dropped entirely.  The three
        files are cheap (~0.5 s) compared with the rest of the startup work.
        """
        if not self._init():
            return
        for name in ("engine_loop", "loading_screen", "transition"):
            self._sound(name)

    def preload(self) -> None:
        """Decode every effect on a worker thread so race start never hitches."""
        if not self._init():
            return
        # The splash asks for its engine drive-by and the loading-screen layer the
        # moment it appears, so those two are decoded first; the menu sting and
        # the race beds come next; one-shot UI sounds can wait.
        order = (
            "engine_loop", "loading_screen", "transition", "other_engines",
            "engine_start", "retire", "road_closed", "crowd_cheer", "victory",
            "pickup_nitro", "pit_refuel", "nitro_fire",
            "ui_click", "ui_hover", "lights_beep", "lights_go", "radio_blip",
        )
        for name in order:
            for _ in range(50):
                if name in self._cache:
                    break
                self._sound(name)
                if name in self._cache:
                    break
                time.sleep(0.02)

    # ------------------------------------------------------------------ volumes
    def _effective_sfx(self, volume: float) -> float:
        return 0.0 if self.muted else max(0.0, min(1.0, self.sfx_volume * volume))

    def _apply_music_volume(self) -> None:
        """Push music_volume * gain to the mixer (0 while muted)."""
        if not self._init():
            return
        try:
            self._pg.mixer.music.set_volume(
                0.0 if self.muted else max(0.0, min(1.0, self.music_volume * self._music_gain)))
        except Exception:
            pass

    def set_music_volume(self, value: float) -> float:
        self.music_volume = max(0.0, min(1.0, round(value, 2)))
        if not self.muted:
            self._apply_music_volume()
        return self.music_volume

    def set_music_gain(self, gain: float) -> None:
        """Scene mix level for the music on top of the user's MUSIC VOLUME setting."""
        self._music_gain = max(0.0, min(1.0, gain))
        self._apply_music_volume()

    def adjust_music(self, delta: float) -> float:
        return self.set_music_volume(self.music_volume + delta)

    def set_sfx_volume(self, value: float) -> float:
        self.sfx_volume = max(0.0, min(1.0, round(value, 2)))
        if self._init():
            try:
                for ch, vol in self._loops.values():
                    ch.set_volume(self._effective_sfx(vol))
            except Exception:
                pass
        return self.sfx_volume

    def adjust_sfx(self, delta: float) -> float:
        return self.set_sfx_volume(self.sfx_volume + delta)

    # ------------------------------------------------------------------ effects
    def play(self, name: str, volume: float = 1.0, min_gap: float = 0.06) -> None:
        """One-shot effect. The same effect is not restarted within `min_gap` seconds."""
        if not self._init() or self.muted:
            return
        now = time.perf_counter()
        if now - self._last.get(name, -1.0) < min_gap:
            return
        snd = self._sound(name)
        if snd is None:
            # The background preloader holds the decoder: give it a short
            # moment instead of silently dropping an event cue.
            snd = self._sound(name, wait=0.15)
        if snd is None:
            return
        self._last[name] = now
        try:
            ch = snd.play()
            if ch is not None:
                ch.set_volume(self._effective_sfx(volume))
        except Exception:
            pass

    def play_bounded(self, name: str, duration: float = 0.0, volume: float = 1.0,
                     loop: bool = False, key: Optional[str] = None):
        """
        Play an effect that is tied to an in-game event of known real-time length.
        `duration` is in REAL seconds: short sounds are looped up to it, long sounds
        are cut at it, so the audio starts and ends with the event itself.
        Returns the pygame Channel (or None).

        No fade-in: pygame's `fade_ms` makes the channel ramp to the *sound's*
        own volume and throws away the channel volume below, so a trimmed cue
        would ignore its mix level entirely.
        """
        if not self._init() or self.muted:
            return None
        snd = self._sound(name)
        if snd is None:
            return None
        if key:
            # A new event owns this key: fade the previous instance out.
            old = self._loops.pop(key, None)
            if old is not None:
                try:
                    old[0].fadeout(150)
                except Exception:
                    pass
        maxtime = int(round(max(0.05, duration) * 1000)) if duration > 0 else 0
        try:
            ch = snd.play(loops=-1 if loop else 0, maxtime=maxtime)
        except Exception:
            return None
        if ch is not None:
            try:
                ch.set_volume(self._effective_sfx(volume))
            except Exception:
                pass
            if key:
                self._loops[key] = (ch, volume)
        return ch

    def poll_pending(self) -> None:
        """Retry loops that were requested while the preloader held the decoder."""
        if not self._pending_loops or not self._init() or self.muted:
            return
        for key, (name, volume) in list(self._pending_loops.items()):
            snd = self._sound(name)
            if snd is None:
                if name in self._cache:      # file is permanently missing
                    self._pending_loops.pop(key, None)
                continue
            self._pending_loops.pop(key, None)
            try:
                ch = snd.play(loops=-1)          # no fade_ms (see play_bounded)
            except Exception:
                continue
            if ch is not None:
                try:
                    ch.set_volume(self._effective_sfx(volume))
                except Exception:
                    pass
                self._loops[key] = (ch, volume)

    def loop(self, key: str, name: str, volume: float = 1.0) -> None:
        """Starts a looping effect (e.g. the engine) under `key` if it is not already running."""
        if not self._init() or self.muted:
            return
        existing = self._loops.get(key)
        if existing is not None:
            try:
                if existing[0].get_busy():
                    return
            except Exception:
                pass
        snd = self._sound(name)
        if snd is None:
            # The background preloader is mid-decode; retry from the race tick
            # instead of blocking the UI or silently losing the engine bed.
            if name not in self._cache:      # don't retry a file that does not exist
                self._pending_loops[key] = (name, volume)
            return
        self._pending_loops.pop(key, None)
        try:
            # pygame's fade_ms ramps to the sound's own volume, discarding the
            # per-channel mix level, so loops start unfaded at their set volume.
            ch = snd.play(loops=-1)
            if ch is not None:
                ch.set_volume(self._effective_sfx(volume))
                self._loops[key] = (ch, volume)
        except Exception:
            pass

    def stop_loop(self, key: str, fade_ms: int = 300) -> None:
        self._pending_loops.pop(key, None)
        item = self._loops.pop(key, None)
        if item:
            try:
                item[0].fadeout(fade_ms)
            except Exception:
                pass

    def stop_all_loops(self, fade_ms: int = 200) -> None:
        self._pending_loops.clear()
        for key in list(self._loops):
            self.stop_loop(key, fade_ms)

    # ------------------------------------------------------------------ music
    def music_for_screen(self, screen: str) -> None:
        """Playlist everywhere except the splash; in a race it plays very quietly."""
        if screen in NO_MUSIC_SCREENS:
            self.stop_music()
            return
        self.set_music_gain(RACE_MUSIC_GAIN if screen == "racing" else 1.0)
        self.start_playlist()

    def start_playlist(self) -> None:
        if not self._init():
            return
        self._playlist_mode = True
        try:
            if self._pg.mixer.music.get_busy():
                return
        except Exception:
            pass
        self._play_song(self._song_idx)

    def stop_music(self, fade_ms: int = 500) -> None:
        self._playlist_mode = False
        if self._init():
            try:
                self._pg.mixer.music.fadeout(fade_ms)
            except Exception:
                pass

    def _play_song(self, idx: int) -> bool:
        if not self._init():
            return False
        self._song_idx = idx % len(MUSIC_PLAYLIST)
        entry = MUSIC_PLAYLIST[self._song_idx]
        self._track_name = entry["name"]
        path = self._find_music(entry["file"])
        self._music_loaded = False
        if path is None:
            return False
        try:
            mus = self._pg.mixer.music
            mus.load(path)
            mus.set_volume(0.0 if self.muted else
                           max(0.0, min(1.0, self.music_volume * self._music_gain)))
            mus.play(loops=0, fade_ms=600)
            self._music_started = time.perf_counter()
            self._music_loaded = True
            if self.on_song_change is not None:
                try:
                    self.on_song_change(self._track_name)
                except Exception:
                    pass
            return True
        except Exception:
            return False

    def poll_music(self) -> None:
        """Advance to the next song when the current one ends (called from the app clock)."""
        if not self._init() or not self._playlist_mode:
            return
        if not self._music_loaded:
            if not self._play_song(self._song_idx):
                self._song_idx = (self._song_idx + 1) % len(MUSIC_PLAYLIST)
            return
        try:
            busy = self._pg.mixer.music.get_busy()
        except Exception:
            return
        if busy:
            return
        if time.perf_counter() - self._music_started < 2.0:
            return
        self._play_song(self._song_idx + 1)

    def next_song(self) -> str:
        self._playlist_mode = True
        self._play_song(self._song_idx + 1)
        return self.current_song_name()

    def prev_song(self) -> str:
        self._playlist_mode = True
        self._play_song(self._song_idx - 1)
        return self.current_song_name()

    def current_song_name(self) -> str:
        return self._track_name

    def current_song_art_path(self) -> Optional[str]:
        return track_art_path(self._track_name)

    def current_song_number(self) -> int:
        return self._song_idx + 1

    @staticmethod
    def song_count() -> int:
        return len(MUSIC_PLAYLIST)

    # ------------------------------------------------------------------ mute
    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self._init():
            try:
                self._pg.mixer.music.set_volume(
                    0.0 if self.muted else max(0.0, min(1.0, self.music_volume * self._music_gain)))
                for ch, vol in self._loops.values():
                    ch.set_volume(self._effective_sfx(vol))
            except Exception:
                pass
        return self.muted


SOUND = SoundSystem()
