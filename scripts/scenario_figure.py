"""Introduction figure: an application scenario, results/figures/scenario.{png,pdf}.

  python scripts/scenario_figure.py

A video analytics application on a camera or phone is a DAG of dependent tasks; each task runs on the
device, an edge server or the cloud; link rates, server capacity and workloads are intervals. Drawn at its
printed size (one column of the two-column layout) in the paper's serif font, so the text prints at the
given point sizes. Tier colours as in scripts/system_figure.py.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figures"
INK, MUTED, GRID = "#2b2a27", "#6b6a64", "#d9d8d2"
TIER = {"dev": "#1baf7a", "edge": "#eb6834", "cloud": "#2a78d6"}
FILL = {"dev": "#e3f5ee", "edge": "#fdebe3", "cloud": "#e2eefb"}
BAND = {"dev": "#f5fbf8", "edge": "#fef8f5", "cloud": "#f5f9fe"}

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5})


# ------------------------------------------------------------------ icons
def cloud_icon(ax, x, y, s=1.0):
    blobs = [(-0.55, -0.05, 0.42), (-0.15, 0.22, 0.52), (0.38, 0.12, 0.45), (0.7, -0.12, 0.32),
             (0.05, -0.2, 0.3)]
    for dx, dy, r in blobs:                                   # outline: edges first, then fills on top
        ax.add_patch(Circle((x + s * dx, y + s * dy), s * r, fc="none", ec=TIER["cloud"], lw=1.4, zorder=3))
    for dx, dy, r in blobs:
        ax.add_patch(Circle((x + s * dx, y + s * dy), s * r - 0.03, fc=FILL["cloud"], ec="none", zorder=4))
    ax.add_patch(Rectangle((x - s * 0.55, y - s * 0.52), s * 1.25, s * 0.3, fc=FILL["cloud"], ec="none", zorder=4))
    ax.plot([x - s * 0.62, x + s * 0.72], [y - s * 0.52, y - s * 0.52], color=TIER["cloud"], lw=1.4, zorder=5,
            solid_capstyle="round")


def server_icon(ax, x, y, w=0.75, h=1.05):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=FILL["edge"], ec=TIER["edge"], lw=1.2, zorder=3))
    for i in range(3):
        yy = y - h / 2 + 0.12 + i * (h - 0.18) / 3
        ax.add_patch(Rectangle((x - w / 2 + 0.08, yy), w - 0.16, (h - 0.36) / 3, fc="white", ec=TIER["edge"],
                               lw=0.7, zorder=4))
        ax.add_patch(Circle((x + w / 2 - 0.17, yy + (h - 0.36) / 6), 0.035, fc=TIER["edge"], ec="none", zorder=5))


def tower_icon(ax, x, y, h=1.15):
    ax.add_patch(Polygon([(x - 0.28, y - h / 2), (x, y + h / 2 - 0.1), (x + 0.28, y - h / 2)], closed=False,
                         fill=False, ec=INK, lw=1.0, zorder=3))
    ax.plot([x - 0.17, x + 0.17], [y - 0.1, y - 0.1], color=INK, lw=0.8, zorder=3)
    ax.add_patch(Circle((x, y + h / 2 - 0.1), 0.06, fc=INK, ec="none", zorder=4))
    for r in (0.22, 0.38):
        for t1, t2 in ((-50, 50), (130, 230)):
            ax.add_patch(Arc((x, y + h / 2 - 0.1), 2 * r, 2 * r, theta1=t1, theta2=t2, color=INK, lw=0.8, zorder=3))


def phone_icon(ax, x, y, w=0.5, h=0.9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=FILL["dev"], ec=TIER["dev"], lw=1.2, zorder=3))
    ax.add_patch(Rectangle((x - w / 2 + 0.06, y - h / 2 + 0.16), w - 0.12, h - 0.3, fc="white", ec=TIER["dev"],
                           lw=0.6, zorder=4))
    ax.add_patch(Circle((x, y - h / 2 + 0.08), 0.035, fc=TIER["dev"], ec="none", zorder=4))


def camera_icon(ax, x, y):
    ax.add_patch(FancyBboxPatch((x - 0.42, y - 0.2), 0.72, 0.42, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=FILL["dev"], ec=TIER["dev"], lw=1.2, zorder=3))
    ax.add_patch(Polygon([(x + 0.3, y + 0.02), (x + 0.5, y + 0.16), (x + 0.5, y - 0.14)], closed=True,
                         fc=FILL["dev"], ec=TIER["dev"], lw=1.2, zorder=3))
    ax.add_patch(Circle((x + 0.42, y + 0.01), 0.05, fc=TIER["dev"], ec="none", zorder=4))
    ax.plot([x - 0.06, x - 0.06], [y - 0.2, y - 0.5], color=TIER["dev"], lw=1.2, zorder=2)
    ax.plot([x - 0.25, x + 0.13], [y - 0.5, y - 0.5], color=TIER["dev"], lw=1.2, zorder=2, solid_capstyle="round")


# ------------------------------------------------------------------ DAG
R = 0.36


def node(ax, x, y, tier, k, name, where="below"):
    ax.add_patch(Circle((x, y), R, fc=FILL[tier], ec=TIER[tier], lw=1.3, zorder=6))
    ax.text(x, y, f"$v_{k}$", ha="center", va="center", fontsize=8, color=INK, zorder=7)
    pos = {"below": (x, y - R - 0.12, "center", "top"), "above": (x, y + R + 0.1, "center", "bottom"),
           "left": (x - R - 0.12, y, "right", "center"), "right": (x + R + 0.12, y, "left", "center")}[where]
    ax.text(pos[0], pos[1], name, ha=pos[2], va=pos[3], fontsize=7, color=MUTED, style="italic", zorder=7)
    return (x, y)


def arrow(ax, a, b, color=MUTED, lw=0.9):
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = (dx * dx + dy * dy) ** 0.5
    p = (a[0] + R * dx / d, a[1] + R * dy / d)
    q = (b[0] - (R + 0.03) * dx / d, b[1] - (R + 0.03) * dy / d)
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=5))


def main() -> int:
    fig = plt.figure(figsize=(3.35, 3.25))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 9.7)
    ax.axis("off")

    bands = {"cloud": (6.65, 9.6), "edge": (3.5, 6.55), "dev": (0.1, 3.4)}
    names = {"cloud": "Cloud", "edge": "Edge", "dev": "Device"}
    for t, (y0, y1) in bands.items():
        ax.add_patch(FancyBboxPatch((0.08, y0), 9.84, y1 - y0, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=BAND[t], ec=GRID, lw=0.7, zorder=0))
        ax.text(0.25, y1 - 0.22, names[t], ha="left", va="top", fontsize=8, color=TIER[t], fontweight="bold")

    # infrastructure (left)
    cloud_icon(ax, 1.55, 7.95, s=0.95)
    tower_icon(ax, 0.85, 4.75)
    server_icon(ax, 2.05, 4.75)
    camera_icon(ax, 0.95, 1.65)
    phone_icon(ax, 2.15, 1.6)
    ax.text(1.5, 0.45, "camera, phone", ha="center", va="center", fontsize=6.5, color=MUTED)
    ax.text(1.45, 3.75, "base station + server", ha="center", va="center", fontsize=6.5, color=MUTED)
    ax.text(1.55, 6.95, "data centre", ha="center", va="center", fontsize=6.5, color=MUTED)
    ax.plot([3.05, 3.05], [0.35, 9.35], color=GRID, lw=0.7, ls=(0, (2, 2)), zorder=1)

    # application DAG (right): where each task runs in one placement
    v1 = node(ax, 4.15, 1.95, "dev", 1, "decode")
    v2 = node(ax, 5.25, 5.2, "edge", 2, "detect", "left")
    v3 = node(ax, 7.2, 5.2, "edge", 3, "track")
    v4 = node(ax, 6.2, 8.25, "cloud", 4, "re-identify", "above")
    v5 = node(ax, 8.4, 8.25, "cloud", 5, "aggregate", "above")
    v6 = node(ax, 8.9, 1.95, "dev", 6, "alert")
    for a, b in ((v2, v3), (v2, v4), (v3, v5), (v4, v5)):
        arrow(ax, a, b)
    arrow(ax, v1, v2, color=TIER["dev"], lw=1.2)
    arrow(ax, v5, v6, color=TIER["dev"], lw=1.2)

    # interval annotations
    ax.text(4.95, 2.75, r"uplink $\tilde R \in [9, 12]$ Mbit/s", ha="left", va="center", fontsize=7,
            color=TIER["dev"])
    ax.text(6.25, 4.05, r"$\tilde f_u$ shared by its tasks", ha="center", va="center", fontsize=7,
            color=TIER["edge"])
    ax.text(4.45, 7.5, r"$\tilde f_C$ per task", ha="center", va="center", fontsize=7, color=TIER["cloud"])
    ax.text(6.55, 1.2, r"workloads $\tilde C_k$ and data $\tilde D_{pk}$" + "\nknown only within bounds",
            ha="center", va="center", fontsize=6.8, color=MUTED)

    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"scenario.{ext}", dpi=300)
    print("wrote", FIGS / "scenario.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
