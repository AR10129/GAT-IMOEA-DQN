"""Introduction figure: an application scenario, results/figures/scenario.{png,pdf}.

  python scripts/scenario_figure.py

A video analytics application on a camera or phone is a DAG of dependent tasks; each task runs on the
device, an edge server or the cloud; the uncertain quantities are intervals, so the three objectives are
intervals too. Same palette and tier colours as scripts/system_figure.py.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figures"
INK, MUTED, GRID = "#2b2a27", "#6b6a64", "#e4e3dd"
TIER = {"dev": "#1baf7a", "edge": "#eb6834", "cloud": "#2a78d6"}
FILL = {"dev": "#e3f5ee", "edge": "#fdebe3", "cloud": "#e2eefb"}
LANE_Y = {"cloud": 7.7, "edge": 4.95, "dev": 2.2}
LANE_NAME = {"cloud": "Cloud", "edge": "Edge server", "dev": "Camera / phone"}


def task(ax, x, tier, text):
    y = LANE_Y[tier]
    ax.add_patch(FancyBboxPatch((x - 0.78, y - 0.45), 1.56, 0.9, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=FILL[tier], ec=TIER[tier], lw=1.3, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.5, color=INK, zorder=4)
    return (x, y)


def _edge_point(c, d, hw=0.82, hh=0.5):
    """Point where the ray from box centre c towards d leaves the box (half-width hw, half-height hh)."""
    dx, dy = d[0] - c[0], d[1] - c[1]
    t = min(hw / abs(dx) if dx else float("inf"), hh / abs(dy) if dy else float("inf"))
    return (c[0] + t * dx, c[1] + t * dy)


def arrow(ax, a, b, rad=0.0):
    ax.add_patch(FancyArrowPatch(_edge_point(a, b), _edge_point(b, a), arrowstyle="-|>", mutation_scale=10,
                                 color=MUTED, lw=1.0, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}",
                                 zorder=4))


def main() -> int:
    fig, ax = plt.subplots(figsize=(4.9, 3.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.2, 9.0)
    ax.axis("off")
    for tier, y in LANE_Y.items():
        ax.add_patch(FancyBboxPatch((0.05, y - 1.05), 9.9, 2.1, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc="white", ec=GRID, lw=0.9, zorder=0))
        ax.text(0.2, y + 0.8, LANE_NAME[tier], fontsize=8, color=TIER[tier], fontweight="bold", va="center")
    v1 = task(ax, 1.3, "dev", "Decode")
    v2 = task(ax, 3.6, "edge", "Detect")
    v3 = task(ax, 6.2, "edge", "Track")
    v4 = task(ax, 4.9, "cloud", "Re-identify")
    v5 = task(ax, 7.6, "cloud", "Aggregate")
    v6 = task(ax, 8.6, "dev", "Alert")
    for a, b, r in ((v1, v2, 0.0), (v2, v3, 0.0), (v2, v4, 0.0), (v3, v5, 0.0), (v4, v5, 0.0), (v5, v6, 0.0)):
        arrow(ax, a, b, r)
    ax.text(1.95, 3.6, "uplink\n[9, 12] Mbit/s", fontsize=7.5, color=TIER["dev"], ha="right", va="center")
    ax.text(1.25, 4.8, "capacity shared,\nworkload ±30%", fontsize=7.5, color=TIER["edge"], ha="center",
            va="center", bbox=dict(fc="white", ec="none", pad=0.5), zorder=5)
    ax.text(5.05, 0.35, "Minimise:  makespan [s]   device energy [J]   cost [$]   (each an interval)",
            fontsize=7.8, color=INK, ha="center", va="center", bbox=dict(fc="#f4f3ef", ec=GRID, pad=3))
    fig.tight_layout(pad=0.2)
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"scenario.{ext}", dpi=220)
    print("wrote", FIGS / "scenario.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
