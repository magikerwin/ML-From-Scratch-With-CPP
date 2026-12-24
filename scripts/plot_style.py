"""Shared matplotlib styling for GitHub light and dark theme compatibility."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DPI = 160

BG_COLOR = "#FFFFFF"
TITLE_COLOR = "#0F172A"
TEXT_COLOR = "#334155"
MUTED_COLOR = "#64748B"
GRID_COLOR = "#E2E8F0"
BORDER_COLOR = "#CBD5E1"

# Colorblind-friendly palette
PALETTE = {
    "blue": "#2563EB",
    "orange": "#EA580C",
    "teal": "#0D9488",
    "violet": "#7C3AED",
    "amber": "#D97706",
    "slate": "#64748B",
}

OPT_COLORS = {
    "SGD": "#64748B",
    "SGD+Momentum": "#D97706",
    "RMSProp": "#0D9488",
    "Adam": "#2563EB",
    "AdamW": "#7C3AED",
}

OPT_STYLES = {
    "SGD": "--",
    "SGD+Momentum": "-.",
    "RMSProp": ":",
    "Adam": "-",
    "AdamW": (0, (4, 1.5)),
}


def apply_style() -> None:
    """Apply clean, high-contrast white-card matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG_COLOR,
            "savefig.facecolor": BG_COLOR,
            "axes.facecolor": BG_COLOR,
            "axes.edgecolor": BORDER_COLOR,
            "axes.linewidth": 0.9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": TITLE_COLOR,
            "axes.labelsize": 9.5,
            "axes.labelcolor": TEXT_COLOR,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.9,
            "axes.axisbelow": True,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": BORDER_COLOR,
            "legend.framealpha": 0.94,
            "legend.fontsize": 8.2,
            "font.family": "DejaVu Sans",
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
        }
    )
