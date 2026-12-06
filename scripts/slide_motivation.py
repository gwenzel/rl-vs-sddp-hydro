"""Motivation figures: dry years come in runs (Chile and Brazil annual hydro inflow energy).

  figures/slides/slide_chile_inflow.{png,pdf}   Chile, 1960/61-2019/20, TWh per hydrological year (slide, with title)
  figures/slides/slide_brazil_inflow.{png,pdf}  Brazil, 1931-2025, % of the long-term mean (slide, with title)
  figures/slides/slide_inflow_both.{png,pdf}   Chile above Brazil on one 16:9 slide
  figures/motivation.pdf                        report version: (a) Chile, (b) Brazil, no titles or call-outs

Data (saved, with sources in the file headers):
  results/chile_inflow_energy.csv   read from the chart in CNE (2021), Informe Tecnico Art. 163 LGSE, p. 10
  results/brazil_inflow_energy.csv  MSPPy record 1931-1999, ONS open data 2000-2025

Run: python scripts/slide_motivation.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
SLIDES = FIG / "slides"
SLIDES.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
PAST, DRY, DRY_OLD = "#b4c6dc", "#c8402c", "#e3a397"

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 13, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})


def minus(s: str) -> str:
    return s.replace("-", "−")


def longest_run(below) -> int:
    run = best = 0
    for b in below:
        run = run + 1 if b else 0
        best = max(best, run)
    return best


def chile(ax, fs=1.0, note=True):
    d = pd.read_csv(RES / "chile_inflow_energy.csv", comment="#")
    y, e = d.year.to_numpy(), d.gwh.to_numpy() / 1000.0
    avg, dry = e.mean(), y >= 2010
    ax.bar(y[~dry], e[~dry], width=0.78, color=PAST, zorder=2)
    ax.bar(y[dry], e[dry], width=0.78, color=DRY, zorder=2)
    ax.axhline(avg, color=INK, lw=1.6, ls=(0, (5, 3)), zorder=3)
    ax.text(2014.5, avg + 0.5, f"1960–2019 average\n{avg:.1f} TWh", color=INK, fontsize=13 * fs, va="bottom", ha="center")
    m = e[dry].mean()
    if note:
        ax.text(2014.5, 42.5, minus(f"2010/11–2019/20\nall 10 years below average\nmean {m:.1f} TWh ({100 * (m / avg - 1):+.0f}%)"),
                ha="center", va="top", fontsize=14 * fs, color=DRY, fontweight="bold")
    ax.set_xlim(1958.8, 2020.2)
    ax.set_ylim(0, 43)
    ax.set_xticks(range(1960, 2020, 5))
    ax.set_xticklabels([f"{t}/{(t + 1) % 100:02d}" for t in range(1960, 2020, 5)], fontsize=12 * fs)
    ax.set_ylabel("Inflow energy per year (TWh)")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    return avg, m, longest_run(e[~dry] < avg)


def brazil(ax, fs=1.0, note=True, old_y=159):
    d = pd.read_csv(RES / "brazil_inflow_energy.csv", comment="#")
    y, p = d.year.to_numpy(), d.pct_of_mean.to_numpy()
    recent, old = y >= 2014, (y >= 1948) & (y <= 1956)
    rest = ~(recent | old)
    ax.bar(y[rest], p[rest], width=0.78, color=PAST, zorder=2)
    ax.bar(y[old], p[old], width=0.78, color=DRY_OLD, zorder=2)
    ax.bar(y[recent], p[recent], width=0.78, color=DRY, zorder=2)
    ax.axhline(100, color=INK, lw=1.6, ls=(0, (5, 3)), zorder=3)
    ax.text(2020, 103, "long-term average", color=INK, fontsize=13 * fs, va="bottom", ha="center")
    n_below, m = int((p[recent] < 100).sum()), p[recent].mean()
    if note:
        ax.text(2019.5, 159, minus(f"2014–2025\n{n_below} of {recent.sum()} years below average\nmean {m:.0f}% of average"),
                ha="center", va="top", fontsize=14 * fs, color=DRY, fontweight="bold")
    ax.text(1952, old_y, "1948–1956\n9 dry years in a row", ha="center", va="top", fontsize=13 * fs, color="#b0503f")
    ax.set_xlim(1929.8, 2025.8)
    ax.set_ylim(0, 160)
    ax.set_xticks(range(1935, 2030, 10))
    ax.tick_params(axis="x", labelsize=12 * fs)
    ax.set_ylabel("Inflow energy (% of long-term average)")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    return m, n_below


def slide(fn, name, title, source):
    fig, ax = plt.subplots(figsize=(13.33, 5.6))
    out = fn(ax)
    ax.set_title(title, loc="left", fontsize=17, color=INK, pad=14)
    fig.text(0.01, 0.015, source, fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(SLIDES / f"{name}.{ext}", dpi=220)
    plt.close(fig)
    return out


def slide_both():
    """One 16:9 slide: Chile above Brazil, one-line call-outs."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(13.33, 7.5))
    avg, m, _ = chile(a, fs=0.9, note=False)
    a.set_ylim(0, 50)
    a.set_ylabel("TWh per year")
    a.set_title("Chile  ·  inflow energy per hydrological year", loc="left", fontsize=15, color=INK)
    a.text(2020.2, 49.5, minus(f"2010/11–2019/20: all 10 years below average ({100 * (m / avg - 1):+.0f}%)"),
           ha="right", va="top", fontsize=13, color=DRY, fontweight="bold")
    mb, nb = brazil(b, fs=0.9, note=False, old_y=172)
    b.set_ylim(0, 175)
    b.set_ylabel("% of long-term average")
    b.set_title("Brazil  ·  inflow energy per year, four subsystems", loc="left", fontsize=15, color=INK)
    b.text(2025.8, 173, minus(f"2014–2025: {nb} of 12 years below average ({mb - 100:+.0f}%)"),
           ha="right", va="top", fontsize=13, color=DRY, fontweight="bold")
    fig.suptitle("Dry years come in runs", x=0.012, ha="left", fontsize=20, color=INK, y=0.99)
    fig.text(0.012, 0.012, "Sources: Chile, CNE (2021) Informe Técnico Art. 163° LGSE, p. 10 (values read from its chart). "
             "Brazil, MSPPy benchmark record (1931–1999) and ONS open data (2000–2025).", fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=1.8)
    fig.subplots_adjust(top=0.875)
    for ext in ("png", "pdf"):
        fig.savefig(SLIDES / f"slide_inflow_both.{ext}", dpi=220)
    plt.close(fig)


def main():
    avg, m, best = slide(chile, "slide_chile_inflow", "Chile: hydro inflow energy to the power system, by hydrological year",
                         "Source: CNE (2021), Informe Técnico Art. 163° LGSE, p. 10; values read from its chart "
                         "(±0.25 TWh). Hydrological year = April to March.")
    print(f"Chile: average {avg:.2f} TWh; 2010-19 mean {m:.2f} TWh; longest below-average run before 2010: {best} years")
    mb, nb = slide(brazil, "slide_brazil_inflow", "Brazil: natural inflow energy to the national grid, by year",
                   "Sources: Brazilian hydrothermal benchmark record distributed with MSPPy (1931–1999); ONS open data, "
                   "daily inflow energy by subsystem (2000–2025). Sum of the four subsystems.")
    print(f"Brazil: 2014-2025 mean {mb:.1f}% of average, {nb} years below")

    # report version: Chile above Brazil, no slide titles or call-outs (the caption carries them)
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.8))
    chile(a, fs=0.8, note=False)
    a.set_ylabel("TWh per year")
    a.set_title("(a) Chile: inflow energy per hydrological year (April–March)", loc="left", fontsize=12, color=INK)
    brazil(b, fs=0.8, note=False)
    b.set_ylabel("% of long-term average")
    b.set_title("(b) Brazil: inflow energy per calendar year, four subsystems", loc="left", fontsize=12, color=INK)
    fig.tight_layout(h_pad=1.5)
    fig.savefig(FIG / "motivation.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
    slide_both()
