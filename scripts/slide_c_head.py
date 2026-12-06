"""Experiment C figure (figures/slides/C_head.{pdf,png}): mean cost above the true DP optimum against the strength
of the head effect, for four SDDP variants and SAC (seed range shaded). Reads results/C/summary.csv and
results/C/sac_seeds.csv only.

Run: python scripts/slide_c_head.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures" / "slides"
OUT.mkdir(parents=True, exist_ok=True)

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SAC_COLOR, DP_COLOR = "#1baf7a", "#52514e"
STYLE = {"SDDP-const": ("#184f95", "-", "s", "SDDP, constant efficiency"),
         "SDDP-const-tuned": ("#2a78d6", "--", "o", "SDDP, tuned constant"),
         "SDDP-envelope": ("#5b9be6", "-.", "^", "SDDP, tuned envelope"),
         "SDDP-head": ("#104281", ":", "D", "SDDP, actual head each month"),
         "SAC": (SAC_COLOR, "-", "o", "SAC")}

plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.6, "pdf.fonttype": 42, "font.family": "serif"})


def main():
    cfg = json.loads((ROOT / "configs" / "expC.json").read_text())
    s = pd.read_csv(RES / "C" / "summary.csv")
    sd = pd.read_csv(RES / "C" / "sac_seeds.csv")
    ps = cfg["persistence"]
    fig, axes = plt.subplots(1, len(ps), figsize=(7.0, 2.9), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, p in zip(axes, ps):
        for m, (c, ls, mk, lab) in STYLE.items():
            d = s[(s.p == p) & (s.method == m)].sort_values("a")
            if not d.empty:
                ax.plot(100 * d.a, d.gap_pct, color=c, ls=ls, marker=mk, ms=4, label=lab, zorder=3 if m == "SAC" else 2)
        r = sd[sd.p == p].groupby("a").gap_pct.agg(["min", "max"])
        ax.fill_between(100 * r.index, r["min"], r["max"], color=SAC_COLOR, alpha=0.2, lw=0)
        ax.axhline(0, color=DP_COLOR, ls="--", lw=1)
        ax.set_title(f"$P(\\mathrm{{stay}})={p}$", fontsize=8.5, loc="left", color=INK)
        ax.set_xlabel("Head effect: efficiency from $1-a$ (empty)\nto $1+a$ (full), $a$ in %")
        ax.set_xticks([100 * a for a in cfg["amplitude"]])
    axes[0].set_ylabel("Mean total cost,\n% above DP optimum")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"C_head.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
