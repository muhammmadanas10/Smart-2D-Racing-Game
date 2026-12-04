"""
Synthesises a few simple placeholder effects (pure tones / clicks) into assets/sounds/sfx/*.wav:
start-light beeps, the GO tone, UI click/hover ticks and the team-radio blip.
These are tones by nature, so synthesis is a fair stand-in. Existing files are never overwritten,
and a real .ogg / .mp3 with the same name takes priority over the .wav (see src/gui/sound.py).

Run:  python scripts/make_placeholder_sounds.py
"""

import os
import wave

import numpy as np

RATE = 44100
OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "sounds", "sfx")


def envelope(n: int, attack: float, release: float) -> np.ndarray:
    env = np.ones(n)
    a, r = max(1, int(attack * RATE)), max(1, int(release * RATE))
    env[:a] = np.linspace(0, 1, a)
    env[-r:] *= np.linspace(1, 0, r)
    return env


def tone(freq: float, dur: float, vol: float = 0.5, attack=0.005, release=0.04, harmonics=(1.0, 0.25)) -> np.ndarray:
    t = np.arange(int(dur * RATE)) / RATE
    sig = sum(h * np.sin(2 * np.pi * freq * (k + 1) * t) for k, h in enumerate(harmonics))
    return vol * sig / max(1e-9, sum(harmonics)) * envelope(len(t), attack, release)


def click(dur: float, vol: float, freq: float) -> np.ndarray:
    n = int(dur * RATE)
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(n) * np.exp(-np.linspace(0, 9, n))
    t = np.arange(n) / RATE
    return vol * (0.55 * noise / 3 + 0.45 * np.sin(2 * np.pi * freq * t) * np.exp(-np.linspace(0, 12, n)))


def save(name: str, mono: np.ndarray) -> None:
    path = os.path.join(OUT, name + ".wav")
    if os.path.exists(path):
        print(f"  keep {name}.wav (already exists)")
        return
    data = (np.clip(mono, -1, 1) * 32767).astype(np.int16)
    stereo = np.column_stack([data, data]).ravel()
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(stereo.tobytes())
    print(f"  made {name}.wav")


def main():
    os.makedirs(OUT, exist_ok=True)
    save("lights_beep", tone(880, 0.20, 0.45))
    save("lights_go", np.concatenate([tone(1320, 0.55, 0.5, release=0.25)]))
    save("ui_click", click(0.035, 0.45, 2200))
    save("ui_hover", click(0.018, 0.22, 3200))
    save("radio_blip", np.concatenate([tone(1200, 0.06, 0.25), tone(1650, 0.08, 0.25)]))


if __name__ == "__main__":
    main()
