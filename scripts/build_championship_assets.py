"""
Builds the championship art from the AI-generated images:
  1. scripts/process_ai_assets.py : raw AI images -> cut-out sprites / tileable textures
  2. track plates                 : AI textures + sprites laid out on each circuit's real road geometry

Run:  python scripts/build_championship_assets.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import process_ai_assets  # noqa: E402
from src.gui.championship import plates  # noqa: E402


def main():
    process_ai_assets.main()
    for idx in (1, 2, 3):
        t = time.time()
        plates.get_plate(idx)
        print(f"plate {idx}: {plates.plate_path(idx)}  ({time.time() - t:.1f}s)")


if __name__ == "__main__":
    main()
