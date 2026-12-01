"""Shared paths and rendering for the numerical figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FEATURES = DATA / "features"
RESULTS = DATA / "results"
CLOSED_LOOP = DATA / "closed_loop"
OUT = ROOT / "paper/figures"

COL_W, FULL_W = 3.45, 7.05          # inches: IEEE column / text width
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0, "axes.titlesize": 9.0, "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "figure.dpi": 200, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.edgecolor": "#333333",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.color": "#333333", "ytick.color": "#333333",
    "xtick.labelcolor": "black", "ytick.labelcolor": "black",
    "legend.frameon": False,
})
BLUE, ORANGE, GREEN = "#2166ac", "#d6604d", "#1a9850"
LIGHT_ORANGE = "#f4a582"
INK, MUTED = "#222222", "#777777"


def polish(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color="#e2e2e2", linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", dpi=400)
    plt.close(fig)
    print("saved", name)
