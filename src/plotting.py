"""Shared matplotlib style for all report figures (static PNGs).

Categorical colours are used in a fixed order (validated colour-blind-safe order); magnitude
(heatmaps) uses a single-hue light->dark blue ramp. Grid and axes are kept recessive and
text stays in neutral inks.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE_SEQ = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

# fixed colour per model system, so a system keeps its colour in every chart
SYSTEM_COLORS = {
    "v1-flat": SERIES[0], "v1-hier": SERIES[1], "v2-flat": SERIES[2], "v2-hier": SERIES[3],
    "v3-llm": SERIES[4], "v1-hier-hard": SERIES[5], "v2-hier-hard": SERIES[6],
}


def setup():
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8, "axes.labelcolor": TEXT_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "legend.frameon": False, "axes.prop_cycle": plt.cycler(color=SERIES),
    })


def bar_kw():
    """Thin bars with a 2px-ish surface gap between neighbours."""
    return dict(edgecolor="white", linewidth=1.5)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
