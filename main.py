"""
Smart Racing Championship: The Algorithmic Racing Challenge
Entry Point Application File.
Run: python main.py
"""

import sys
import os

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.gui.app import SmartRacingApp


def main():
    app = SmartRacingApp()
    app.run()


if __name__ == "__main__":
    main()
