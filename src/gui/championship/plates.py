"""
Track plate cache.
Plates are rendered once at a fixed design resolution and stored in
assets/championship/plates/ (keyed by a hash of the circuit geometry + art version), so the
game normally loads them instantly. Missing plates are rendered on a worker thread.
"""

from __future__ import annotations
import hashlib
import json
import os
import threading
from typing import Callable, Dict, Optional, Tuple
from PIL import Image

from src.models.graph import Graph
from src.tracks.track_builder import TrackBuilder
from src.gui.championship.art import TrackArtist
from src.gui.championship.geometry import RoadGeometry, WorldTransform
from src.gui.championship.style import CHAMP_DIR

def _art_version() -> str:
    # bumps automatically when new round-2 art is processed (sprites/round2.txt lists what exists)
    try:
        with open(os.path.join(CHAMP_DIR, "sprites", "round2.txt"), encoding="utf-8") as f:
            extra = hashlib.md5(f.read().encode("utf-8")).hexdigest()[:6]
    except OSError:
        extra = "none"
    return "ai-sprites-v4-" + extra


ART_VERSION = _art_version()
DESIGN_W, DESIGN_H = 1600, 1000
SIDEBAR_W = 360.0                              # race HUD sidebar width (design px)
DESIGN_FIT = (SIDEBAR_W + 14.0, 14.0, 1590.0, 986.0)   # the circuit fills everything right of the sidebar
DESIGN_PAD = 46.0
PLATE_DIR = os.path.join(CHAMP_DIR, "plates")

_mem: Dict[Tuple[int, str], Tuple[Image.Image, WorldTransform]] = {}
_lock = threading.Lock()


def design_transform(graph: Graph) -> WorldTransform:
    return WorldTransform.fit(RoadGeometry(graph).bounds(), DESIGN_FIT, pad=DESIGN_PAD)


def _key(graph: Graph, circuit_index: int) -> str:
    blob = json.dumps(graph.to_dict(), sort_keys=True) + ART_VERSION + str(circuit_index)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()[:10]


def plate_path(circuit_index: int, graph: Optional[Graph] = None) -> str:
    graph = graph or TrackBuilder.build_by_index(circuit_index)
    return os.path.join(PLATE_DIR, f"circuit_{circuit_index}_{_key(graph, circuit_index)}.jpg")


def get_plate(circuit_index: int) -> Tuple[Image.Image, WorldTransform]:
    """Blocking: returns (plate image at design size, world->design transform)."""
    graph = TrackBuilder.build_by_index(circuit_index)
    mkey = (circuit_index, _key(graph, circuit_index))
    with _lock:
        if mkey in _mem:
            return _mem[mkey]
    tf = design_transform(graph)
    path = plate_path(circuit_index, graph)
    img: Optional[Image.Image] = None
    if os.path.exists(path):
        try:
            img = Image.open(path).convert("RGB")
            img.load()
        except Exception:
            img = None
    if img is None:
        img = TrackArtist(graph, circuit_index).plate(DESIGN_W, DESIGN_H, tf)
        try:
            os.makedirs(PLATE_DIR, exist_ok=True)
            for old in os.listdir(PLATE_DIR):
                if old.startswith(f"circuit_{circuit_index}_") and old != os.path.basename(path):
                    os.remove(os.path.join(PLATE_DIR, old))
            img.save(path, quality=93)
        except Exception:
            pass
    with _lock:
        _mem[mkey] = (img, tf)
    return img, tf


def is_ready(circuit_index: int) -> bool:
    graph = TrackBuilder.build_by_index(circuit_index)
    with _lock:
        if (circuit_index, _key(graph, circuit_index)) in _mem:
            return True
    return os.path.exists(plate_path(circuit_index, graph))


def prepare_async(circuit_index: int, on_done: Optional[Callable[[], None]] = None) -> threading.Thread:
    """Renders/loads a plate on a worker thread. on_done is called on that thread."""
    def work():
        get_plate(circuit_index)
        if on_done:
            on_done()
    t = threading.Thread(target=work, daemon=True)
    t.start()
    return t


class ScreenMapper:
    """Maps the design-space plate onto any window size (scale-to-cover, centred crop)."""

    def __init__(self, w: int, h: int, design_tf: WorldTransform):
        self.w, self.h = w, h
        self.s = max(w / DESIGN_W, h / DESIGN_H)
        self.cx = (DESIGN_W * self.s - w) / 2.0
        self.cy = (DESIGN_H * self.s - h) / 2.0
        self.world = WorldTransform(design_tf.scale * self.s,
                                    design_tf.ox * self.s - self.cx,
                                    design_tf.oy * self.s - self.cy)
        self.u = min(w / DESIGN_W, h / DESIGN_H)   # UI scale for HUD elements

    def plate_for_window(self, plate: Image.Image) -> Image.Image:
        nw, nh = int(round(DESIGN_W * self.s)), int(round(DESIGN_H * self.s))
        big = plate.resize((nw, nh), Image.LANCZOS if self.s < 1 else Image.BICUBIC)
        x, y = int(round(self.cx)), int(round(self.cy))
        return big.crop((x, y, x + self.w, y + self.h))


def thumbnail(circuit_index: int, w: int, h: int) -> Image.Image:
    """Card-sized view of the finished track plate (cropped to the circuit, cover-scaled)."""
    img, _ = get_plate(circuit_index)
    x0, y0, x1, y1 = (int(v) for v in DESIGN_FIT)
    crop = img.crop((x0, y0, x1, y1))
    s = max(w / crop.width, h / crop.height)
    big = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))), Image.LANCZOS)
    cx, cy = (big.width - w) // 2, (big.height - h) // 2
    return big.crop((cx, cy, cx + w, cy + h))
