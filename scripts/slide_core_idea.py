"""Core-idea schematic for the slides: SDDP cuts vs a SAC critic, on a convex and a nonconvex future cost.

  figures/slides/slide_core_idea.{png,pdf}   2 x 2: rows = convex (A, B) / nonconvex (C, head effect),
                                              columns = SDDP cuts / SAC critic fitted to samples

Schematic only: the curves are made up to show the mechanism, not taken from results.

Run: python scripts/slide_core_idea.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ROOT / "figures" / "slides"
SLIDES.mkdir(parents=True, exist_ok=True)

BLUE, GREEN, RED, TRUE, MUTED = "#2B7BD6", "#1DAE7A", "#D64545", "#555555", "#777777"
plt.rcParams.update({"font.family": "Arial", "font.size": 12})

V = np.linspace(0.0, 1.0, 400)


def convex(x):
    return 0.98 - 1.25 * x + 0.62 * x**2


def nonconvex(x):
    return 0.95 - 0.6 * x + 0.09 * np.sin(2.2 * np.pi * x)


def cuts(f, pts):
    out = []
    for p in pts:
        h = 1e-4
        g = (f(p + h) - f(p - h)) / (2 * h)
        out.append(f(p) + g * (V - p))
    return np.array(out)


def panel_sddp(ax, f, pts, note, note_color, shade_color):
    y = f(V)
    c = cuts(f, pts)
    env = c.max(axis=0)
    ax.plot(V, y, "--", color=TRUE, lw=2)
    for row in c:
        ax.plot(V, row, color=BLUE, lw=1, alpha=0.55)
    ax.plot(V, env, color=BLUE, lw=2.6)
    ax.plot(pts, f(np.array(pts)), "o", color=BLUE, ms=5)
    over = env > y + 1e-3
    if over.any():
        ax.fill_between(V, y, env, where=over, color=shade_color, alpha=0.25, lw=0)
    else:
        ax.fill_between(V, env, y, color=shade_color, alpha=0.18, lw=0)
    ax.text(0.97, 0.96, note, transform=ax.transAxes, ha="right", va="top", color=note_color, fontsize=11)


def panel_sac(ax, f, seed, note):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0, 1, 60)
    ys = f(xs) + rng.normal(0, 0.035, 60)
    ax.plot(V, f(V), "--", color=TRUE, lw=2)
    ax.scatter(xs, ys, s=10, color=GREEN, alpha=0.6)
    ax.plot(V, np.polyval(np.polyfit(xs, ys, 5), V), color=GREEN, lw=2.6)
    ax.text(0.97, 0.96, note, transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=11)


def main():
    fig, ax = plt.subplots(2, 2, figsize=(7.4, 4.6), dpi=300, sharex=True)
    panel_sddp(ax[0, 0], convex, [0.1, 0.45, 0.85], "cuts stay below:\nvalid lower bound", BLUE, BLUE)
    panel_sac(ax[0, 1], convex, 3, "fits the samples,\nbut gives no bound")
    panel_sddp(ax[1, 0], nonconvex, [0.12, 0.62, 0.95], "cuts overshoot:\nnot a lower bound", RED, RED)
    panel_sac(ax[1, 1], nonconvex, 4, "same fit,\nany shape")

    ax[0, 0].set_title("SDDP: cuts from LP duals", color=BLUE, fontsize=13, fontweight="bold")
    ax[0, 1].set_title("SAC: critic fitted to samples", color=GREEN, fontsize=13, fontweight="bold")
    ax[0, 0].set_ylabel("Convex (A, B)\nfuture cost", fontsize=12)
    ax[1, 0].set_ylabel("Nonconvex (C)\nfuture cost", fontsize=12)
    for a in ax.flat:
        a.set_xticks([])
        a.set_yticks([])
        a.set_ylim(0.2, 1.1)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    for a in ax[1]:
        a.set_xlabel("storage")
    fig.text(0.5, 0.012, "Schematic. Dashed: true future cost. With a head effect, efficiency rises with storage, "
             "so future cost is not convex.", ha="center", fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.6, w_pad=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(SLIDES / f"slide_core_idea.{ext}", facecolor="white")
    print("wrote", SLIDES / "slide_core_idea.png")


if __name__ == "__main__":
    main()
