"""
UI Theme and Design System
Provides modern dark-mode color palettes, styling constants, and font specifications
for the Smart Racing Championship GUI.
"""

class Theme:
    # Backgrounds
    BG_DARK = "#18181c"
    BG_CARD = "#212128"
    BG_SURFACE = "#282a36"
    BG_HEADER = "#1f222e"

    # Accents & Roles
    ACCENT_CYAN = "#00e5ff"
    ACCENT_BLUE = "#3498db"
    ACCENT_GREEN = "#2ecc71"
    ACCENT_AMBER = "#f39c12"
    ACCENT_RED = "#e74c3c"
    ACCENT_PURPLE = "#9b59b6"
    ACCENT_YELLOW = "#f1c40f"

    # Roads & Highlights
    ROAD_DEFAULT = "#4a5568"
    ROAD_SHORTCUT = "#f39c12"
    ROAD_BLOCKED = "#e74c3c"
    ROAD_RESTRICTED = "#d35400"
    PATH_ACTIVE = "#00e5ff"
    PATH_ALT = "#9b59b6"

    # Vertices
    NODE_START = "#2ecc71"
    NODE_FINISH = "#27ae60"
    NODE_CHECKPOINT = "#3498db"
    NODE_FUEL = "#f1c40f"
    NODE_NITRO = "#9b59b6"
    NODE_DEADEND = "#e74c3c"
    NODE_INTERSECTION = "#718096"

    # Typography
    TEXT_PRIMARY = "#ffffff"
    TEXT_SECONDARY = "#a0aec0"
    TEXT_MUTED = "#718096"
    TEXT_ACCENT = "#00e5ff"

    # Fonts (Standard cross-platform Tkinter font tuples)
    FONT_TITLE = ("Helvetica", 18, "bold")
    FONT_SUBTITLE = ("Helvetica", 14, "bold")
    FONT_HEADING = ("Helvetica", 12, "bold")
    FONT_BODY = ("Helvetica", 10, "normal")
    FONT_BODY_BOLD = ("Helvetica", 10, "bold")
    FONT_SMALL = ("Helvetica", 9, "normal")
    FONT_MONO = ("Consolas", 10, "normal")
    FONT_MONO_BOLD = ("Consolas", 10, "bold")
