"""
Utility pass over the AI-generated art in assets/championship/raw/ -> assets/championship/sprites/
  * removes plain white / black backgrounds (border flood-fill, so white parts INSIDE a sprite survive)
  * splits sprite sheets into single sprites (connected components)
  * crops to content, makes textures tile-friendly, tones textures
No artwork is drawn here - Pillow is only used to cut, crop and recolour.

Run: python scripts/process_ai_assets.py
"""

import os
import sys
from collections import deque

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "assets", "championship", "raw")
OUT = os.path.join(ROOT, "assets", "championship", "sprites")
OLD = os.path.join(ROOT, "assets", "ui", "racing")


def cut_background(img: Image.Image, bg: str = "white", tol: int = 34) -> Image.Image:
    """Flood-fills the background from the image border and makes it transparent."""
    rgb = np.asarray(img.convert("RGB")).astype(np.int16)
    h, w, _ = rgb.shape
    ref = np.array([255, 255, 255] if bg == "white" else [0, 0, 0])
    close = (np.abs(rgb - ref).max(axis=2) <= tol)
    mask = np.zeros((h, w), bool)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if close[y, x] and not mask[y, x]:
                mask[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if close[y, x] and not mask[y, x]:
                mask[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and close[ny, nx] and not mask[ny, nx]:
                mask[ny, nx] = True
                q.append((ny, nx))
    alpha = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8), "L")
    # soften the cut edge a little (anti-aliasing) and shrink 1px to kill halos
    alpha = alpha.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.8))
    out = img.convert("RGBA")
    out.putalpha(alpha)
    return out


def crop_alpha(img: Image.Image, pad: int = 4) -> Image.Image:
    bbox = img.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
    if not bbox:
        return img
    x0, y0, x1, y1 = bbox
    return img.crop((max(0, x0 - pad), max(0, y0 - pad), min(img.width, x1 + pad), min(img.height, y1 + pad)))


def split_components(img: Image.Image, min_area: int = 2500):
    """Splits an RGBA sheet into separate sprites using connected components of the alpha mask."""
    a = np.asarray(img.getchannel("A")) > 40
    small = Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
    m = np.asarray(small) > 0
    h, w = m.shape
    seen = np.zeros_like(m)
    boxes = []
    for sy in range(0, h, 2):
        for sx in range(0, w, 2):
            if m[sy, sx] and not seen[sy, sx]:
                q = deque([(sy, sx)])
                seen[sy, sx] = True
                y0 = y1 = sy
                x0 = x1 = sx
                n = 0
                while q:
                    y, x = q.popleft()
                    n += 1
                    y0, y1, x0, x1 = min(y0, y), max(y1, y), min(x0, x), max(x1, x)
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            q.append((ny, nx))
                if n >= min_area:
                    boxes.append((x0, y0, x1 + 1, y1 + 1))
    boxes.sort(key=lambda b: (round(b[1] / 80), b[0]))
    return [crop_alpha(img.crop(b)) for b in boxes]


def tileable(img: Image.Image, size: int = 512) -> Image.Image:
    """Makes a texture tile seamlessly by cross-fading it with a half-offset copy."""
    img = img.convert("RGB").resize((size, size), Image.LANCZOS)
    a = np.asarray(img).astype(np.float32)
    b = np.roll(np.roll(a, size // 2, 0), size // 2, 1)
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1)
    edge = np.minimum(np.minimum(xx, 1 - xx), np.minimum(yy, 1 - yy))
    wgt = np.clip(edge / 0.25, 0, 1)[..., None]
    return Image.fromarray((a * wgt + b * (1 - wgt)).astype(np.uint8))


def glow_alpha(img: Image.Image, floor: int = 14) -> Image.Image:
    """For glow art on BLACK (flame, smoke): alpha = brightness, colour un-premultiplied."""
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    lum = a.max(axis=2)
    alpha = np.clip((lum - floor) / (255.0 - floor), 0, 1)
    rgb = np.clip(a / np.maximum(lum, 1)[..., None] * 255.0, 0, 255)
    out = np.dstack([rgb, alpha * 255]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def round2(present):
    """Round-2 Gemini art (PROMPTS.md). Every file is optional: missing ones are skipped."""
    def raw(n):
        q = os.path.join(RAW, n + ".png")
        return Image.open(q) if os.path.exists(q) else None

    def single(n, out, bg="white", tol=34):
        im = raw(n)
        if im is not None:
            save(crop_alpha(cut_background(im, bg, tol)), out + ".png")
            present.append(n)

    def sheet(n, prefix, bg="white", min_area=2500):
        im = raw(n)
        if im is None:
            return []
        parts = split_components(cut_background(im, bg), min_area)
        for i, part in enumerate(parts):
            save(part, f"{prefix}_{i}.png")
        present.append(n)
        return parts

    print("round 2: crowds, pit and paddock")
    single("top_grandstand", "stand_top")
    single("top_fan_zone", "fan_zone")
    single("top_pit_building", "pit_building")
    sheet("sheet_paddock", "paddock")

    print("round 2: effects")
    im = raw("fx_nitro_flame")
    if im is not None:
        save(crop_alpha(glow_alpha(im), 2), "fx_flame.png")
        present.append("fx_nitro_flame")
    im = raw("fx_smoke")
    if im is not None:
        for i, part in enumerate(split_components(glow_alpha(im, 20), 4000)):
            save(part, f"fx_smoke_{i}.png")
        present.append("fx_smoke")
    single("fx_skidmarks", "fx_skid")

    print("round 2: obstacles and pickups")
    single("obstacle_roadblock", "obs_roadblock")
    single("obstacle_oil", "obs_oil")
    single("obstacle_slowzone", "obs_slow")
    single("pickup_nitro_pad", "pickup_pad")

    print("round 2: Cyber City")
    sheet("sheet_city_roofs", "roof")
    sheet("sheet_city_props", "city_prop", min_area=1200)
    for n, size in (("tex_city_ground", 512), ("tex_water", 512)):
        im = raw(n)
        if im is not None:
            save(tileable(im, size), n + ".png")
            present.append(n)

    print("round 2: Alpine")
    sheet("sheet_pines", "pine")
    sheet("sheet_rocks", "rock")
    im = raw("tex_alpine_ground")
    if im is not None:
        save(tileable(im, 512), "tex_alpine_ground.png")
        present.append("tex_alpine_ground")


def save(img: Image.Image, name: str):
    img.save(os.path.join(OUT, name))
    print(f"  {name:28s} {img.size}")


def main():
    os.makedirs(OUT, exist_ok=True)
    print("cars")
    for team in ("bmw", "rossa", "solaris", "verde"):
        for view in ("side", "top"):
            p = os.path.join(RAW, f"car_{team}_{view}.png")
            if os.path.exists(p):
                save(crop_alpha(cut_background(Image.open(p), "white", 26)), f"car_{team}_{view}.png")

    print("items")
    for n in ("item_fuel", "item_nitro"):
        save(crop_alpha(cut_background(Image.open(os.path.join(RAW, n + ".png")), "white")), n + ".png")

    print("textures")
    grass = Image.open(os.path.join(RAW, "tex_grass.png")).convert("RGB")
    grass = ImageEnhance.Color(grass).enhance(0.8)
    grass = ImageEnhance.Brightness(grass).enhance(0.85)
    save(tileable(grass), "tex_grass.png")
    asphalt = ImageEnhance.Brightness(Image.open(os.path.join(RAW, "tex_asphalt.png")).convert("RGB")).enhance(0.92)
    save(tileable(asphalt), "tex_asphalt.png")
    gravel = ImageEnhance.Brightness(Image.open(os.path.join(RAW, "tex_gravel.png")).convert("RGB")).enhance(0.95)
    save(tileable(gravel, 384), "tex_gravel.png")

    print("trees")
    trees = split_components(cut_background(Image.open(os.path.join(RAW, "sheet_trees.png")), "white"))
    for i, t in enumerate(trees):
        save(t, f"tree_{i}.png")

    print("props")
    props = split_components(cut_background(Image.open(os.path.join(RAW, "sheet_props.png")), "white"))
    names = ["prop_tyres", "cone_0", "cone_1", "cone_2", "cone_3", "cone_4", "prop_barrier", "prop_booth", "prop_garage"]
    for i, pimg in enumerate(props):
        save(pimg, (names[i] if i < len(names) else f"prop_{i}") + ".png")
    save(crop_alpha(cut_background(Image.open(os.path.join(RAW, "grandstand_crowd.png")), "white")), "grandstand.png")

    print("ui")
    for src, dst in (("ui-blue", "ui_button_blue"), ("ui-black", "ui_button_dark")):
        p = os.path.join(RAW, src + ".png")
        if os.path.exists(p):
            save(crop_alpha(cut_background(Image.open(p), "black", 12), 0), dst + ".png")

    print("earlier AI props (assets/ui/racing)")
    for n in ("prop_oil_spill", "prop_barricade_h", "prop_fuel_station", "prop_nitro_pickup", "prop_tire_stack"):
        p = os.path.join(OLD, n + ".png")
        if os.path.exists(p):
            save(crop_alpha(Image.open(p).convert("RGBA")), n.replace("prop_", "old_") + ".png")
    present = []
    round2(present)
    with open(os.path.join(OUT, "round2.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(present)))
    print("done ->", OUT)


if __name__ == "__main__":
    sys.exit(main())
