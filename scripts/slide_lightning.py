"""Slide-sized figures for the two lightning-talk slides (drawn at the size they appear, so font sizes are true pt).

  figures/slides/lt_drought.{png,pdf}   slide 2: Brazil inflow energy per year, 1931-2025, recent dry run highlighted
  figures/slides/lt_result.{png,pdf}    slide 3: how good (A, B, C bars) and how fast (SDDP vs SAC on one clock, A and B)

Everything is read from results/ (brazil_inflow_energy.csv, A|B|C/summary.csv, convergence/curves.csv).
Plot helpers and colors come from scripts/slides.py and scripts/slide_motivation.py.

Run: python scripts/slide_lightning.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import slide_motivation as mot  # noqa: E402
import slides as sl  # noqa: E402

plt = sl.plt
RES, OUT = sl.RES, sl.OUT
BLUE, AQUA, INK, INK2, MUTED, GRID = sl.COL["SDDP-informed"], sl.COL["RL-informed"], sl.INK, sl.INK2, sl.MUTED, sl.GRID


def lt_drought():
    """Slide 2, right column (about 5.9 x 3.9 in): Brazil's record with the 2014-2025 run in red."""
    fig, ax = plt.subplots(figsize=(5.9, 3.9))
    m, n_below = mot.brazil(ax, fs=0.85, note=False, old_y=168)
    ax.set_ylim(0, 172)
    ax.set_xticks(range(1940, 2030, 20))
    ax.set_ylabel("% of long-term average", fontsize=11)
    ax.tick_params(labelsize=11)
    for txt in ax.texts:
        if txt.get_text() == "long-term average":
            txt.set_position((1931, 103))
            txt.set_ha("left")
            txt.set_fontsize(11)
            txt.set_bbox(dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax.set_title("Brazil  ·  inflow energy to the grid, per year", loc="left", fontsize=13, color=INK, pad=8)
    ax.text(2025.8, 168, mot.minus(f"2014–2025\n{n_below} of 12 years\nbelow average"), ha="right", va="top",
            fontsize=13, color=mot.DRY, fontweight="bold", linespacing=1.15)
    fig.text(0.01, 0.01, "Sum of four subsystems. MSPPy benchmark record (1931–1999); ONS open data (2000–2025).",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"lt_drought.{ext}", dpi=300)
    plt.close(fig)
    print(f"lt_drought: 2014-2025 mean {m:.0f}% of average, {n_below} of 12 years below")


def bars(ax):
    a = pd.read_csv(RES / "A" / "summary.csv").query("p == 'p085'").set_index("method").mean_total
    b = pd.read_csv(RES / "B" / "summary.csv").query("p == 'pfit'").set_index("method").mean_total
    c = pd.read_csv(RES / "C" / "summary.csv").query("p == 0.85 and a == 0.4").set_index("method").gap_pct
    gA = {"SDDP": 100 * (a["SDDP-informed"] / a["DP-informed"] - 1), "SAC": 100 * (a["RL-informed"] / a["DP-informed"] - 1)}
    gB = {"SDDP": 0.0, "SAC": 100 * (b["RL-informed"] / b["SDDP-informed"] - 1)}
    gC = {"SDDP": c["SDDP-head"], "SAC": c["SAC"], "SDDPc": c["SDDP-const-tuned"]}
    w = 0.27
    for x0, g in [(0.0, gA), (1.0, gB), (2.15, gC)]:
        spec = [("SDDP", BLUE, None), ("SAC", AQUA, None)] + ([("SDDPc", "#d6e6f8", "////")] if "SDDPc" in g else [])
        for k, (key, col, hatch) in enumerate(spec):
            x = x0 + (k - (len(spec) - 1) / 2) * (w + 0.04)
            v = g[key]
            ax.bar(x, max(v, 0.2), width=w, color=col, edgecolor=BLUE if hatch else col, hatch=hatch, lw=1.2, zorder=2)
            lab = "ref." if (x0 == 1.0 and key == "SDDP") else ("≈0%" if v < 0.05 else f"{v:.1f}%")
            ax.text(x, max(v, 0.2) + 0.5, lab, ha="center", va="bottom", fontsize=11.5, color=INK,
                    fontweight="bold" if key == "SAC" else "normal")
    ax.set_xticks([0.0, 1.0, 2.15])
    ax.set_xticklabels(["A · synthetic", "B · Brazil", "C · nonconvex"], fontsize=11.5)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylim(0, 27)
    ax.set_xlim(-0.5, 2.7)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g%%"))
    ax.grid(axis="x", visible=False)
    ax.axvline(1.575, color=GRID, lw=1.2, ls=(0, (3, 3)), zorder=0)
    ax.text(2.15 + (w + 0.04), 16.0 + 2.6, "SDDP,\nconstant\nefficiency", ha="center", va="bottom", fontsize=9.5,
            color=BLUE, linespacing=1.05)
    ax.set_title("How good: cost above the best known policy", loc="left", fontsize=13, fontweight="bold",
                 color=INK, pad=8)


LABEL_AT = {"A": dict(sddp=(25, 0.012, "left"), sac=(378, 7.0, "right")),
            "B": dict(sddp=(160, 0.012, "left"), sac=(355, 150.0, "right"))}


def race(ax, exp, main, title, ylabel=False):
    d = pd.read_csv(RES / "convergence" / "curves.csv")
    e = d[(d.exp == exp) & (d.p == main)]
    lo = 0.01
    s = e[e.method == "SDDP-informed"].sort_values("budget")
    if exp == "B":  # reference is SDDP's own final policy; stop at the first checkpoint at or below it (as slides.py)
        nonpos = np.flatnonzero(s.gap_pct.to_numpy() <= 0)
        s = s.iloc[:nonpos[0]] if len(nonpos) else s
    r = e[e.method == "RL-informed"]
    med = r.groupby("budget")[["train_seconds", "gap_pct"]].median().sort_index()
    band = r.groupby("budget").agg(t=("train_seconds", "median"), a=("gap_pct", "min"), b=("gap_pct", "max")).sort_index()
    ax.fill_between(band.t, np.maximum(band.a, lo), np.maximum(band.b, lo), color=AQUA, alpha=0.18, lw=0, zorder=1)
    ax.plot(s.train_seconds + s.compile_seconds, np.maximum(s.gap_pct, lo), color=BLUE, lw=2.8, zorder=4)
    ax.plot(s.train_seconds, np.maximum(s.gap_pct, lo), color=BLUE, lw=1.2, ls=":", alpha=0.6, zorder=3)
    ax.plot(med.train_seconds, np.maximum(med.gap_pct, lo), color=AQUA, lw=2.8, zorder=4)
    fs, fg = s.iloc[-1], med.iloc[-1]
    sg = "<0.01%" if fs.gap_pct < lo else f"{fs.gap_pct:.2f}%"
    (sx, sy, sha), (gx, gy, gha) = LABEL_AT[exp]["sddp"], LABEL_AT[exp]["sac"]
    ax.text(sx, sy, f"SDDP {sg}\nafter {fs.train_seconds + fs.compile_seconds:.0f} s", fontsize=11, color=BLUE, ha=sha, va="bottom",
            fontweight="bold")
    ax.text(gx, gy, f"SAC {fg.gap_pct:.1f}%\nafter {fg.train_seconds:.0f} s", fontsize=11, color=AQUA, ha=gha,
            va="bottom", fontweight="bold")
    ax.axhline(1.0, color=MUTED, lw=1.0, ls=":", zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 1500)
    ax.set_ylim(0.007, 900)
    ax.set_xticks([0.1, 1, 10, 100, 1000])
    ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.tick_params(labelsize=10.5)
    ax.set_xlabel("training time (s, log)", fontsize=11)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=8)
    if not ylabel:
        ax.tick_params(labelleft=False)


def lt_result():
    """Slide 3 band (12 x 3.15 in): bars | race A | race B."""
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.15), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    bars(axes[0])
    race(axes[1], "A", "p085", "How fast: A, synthetic", ylabel=True)
    race(axes[2], "B", "pfit", "How fast: B, Brazil")
    axes[0].legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=AQUA)],
                   ["SDDP", "SAC (RL)"], loc="upper left", fontsize=11, ncol=1, handlelength=1.2, borderaxespad=0.2)
    fig.text(0.005, 0.01, "Same information and held-out paths. Best known policy: exact DP (A, C), SDDP (B). "
             "A, C at persistence 0.85; B fitted (0.961); C at the strongest head effect. Time: one CPU thread each, SDDP incl. its ~4 s compile; "
             "SAC band = 5 seeds.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=1.6)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"lt_result.{ext}", dpi=300)
    plt.close(fig)
    print("lt_result written")


if __name__ == "__main__":
    lt_drought()
    lt_result()
