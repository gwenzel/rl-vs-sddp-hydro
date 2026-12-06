"""Presentation figures (figures/slides/*.png, *.pdf) from saved results only.

  slide_results.png   SDDP vs SAC, Experiments A and B side by side, by persistence
  slide_concept.png   conceptual comparison of the SDDP and SAC approaches
  slide_setups.png    the two experimental systems (single reservoir; four Brazilian regions)
  slide_convergence.png  SDDP vs SAC on one clock: % above the best known policy against training time
  slide_loop.png      the monthly decision loop shared by DP, SDDP and SAC (half-slide, 7.6 x 5 in)
  slide_main.png      main result: % above the best known policy, SDDP vs SAC in A, B and C (8 x 3.7 in)

Run: python scripts/slides.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures" / "slides"
OUT.mkdir(parents=True, exist_ok=True)

# same method colors as the report (reference categorical palette, fixed order)
COL = {"SDDP-informed": "#2a78d6", "SDDP-independent": "#eb6834", "RL-informed": "#1baf7a", "RL-restricted": "#eda100"}
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
LABEL = {"SDDP-informed": "SDDP, with regime signal", "SDDP-independent": "SDDP, without signal",
         "RL-informed": "SAC, with regime signal", "RL-restricted": "SAC, without signal"}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 13, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})


def pk(p):
    return "pfit" if p == "fit" else f"p{int(round(float(p) * 100)):03d}"


def gaps(exp: str, ps: list) -> dict:
    """% above SDDP-informed (mean total cost, test set) per method and persistence; RL with seed min/max."""
    s = pd.read_csv(RES / exp / "summary.csv")
    sd = pd.read_csv(RES / exp / "rl_seeds.csv")
    out = {m: dict(y=[], lo=[], hi=[]) for m in COL}
    for p in ps:
        ref = s[(s.p == pk(p)) & (s.method == "SDDP-informed")].mean_total.iloc[0]
        for m in COL:
            y = s[(s.p == pk(p)) & (s.method == m)].mean_total.iloc[0]
            out[m]["y"].append(100 * (y / ref - 1))
            if m.startswith("RL-"):
                v = sd[(sd.p == pk(p)) & (sd.method == m)].mean_total
                out[m]["lo"].append(100 * (v.min() / ref - 1))
                out[m]["hi"].append(100 * (v.max() / ref - 1))
    return out


def _labels(ax, x, vals, dx, span, bold="RL-informed"):
    """Direct labels right of one x position, nudged apart so they never overlap (text in ink)."""
    placed = []
    for m, y in sorted(vals.items(), key=lambda kv: kv[1]):
        yl = max(y, 0.06 * span)                 # keep labels off the reference line
        for q in placed:
            if abs(yl - q) < 0.11 * span:
                yl = q + 0.11 * span
        placed.append(yl)
        txt = f"+{y:.1f}%" if y >= 0.05 else ("0%" if y > -0.05 else f"{y:.1f}%")
        ax.annotate(txt, (x, y), xytext=(x + dx, yl), fontsize=13, color=INK,
                    va="center", fontweight="bold" if m == bold else "normal")


def slide_results():
    order = ("SDDP-independent", "RL-restricted", "RL-informed")
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6), gridspec_kw=dict(width_ratios=[1.35, 1]))

    # A: four persistence levels, so lines are meaningful
    ax, xs = axes[0], np.array([0.5, 0.7, 0.85, 0.95])
    g = gaps("A", list(xs))
    ax.axhline(0, color=COL["SDDP-informed"], lw=3, zorder=2)
    for m in order:
        d = g[m]
        if m.startswith("RL-"):
            ax.fill_between(xs, d["lo"], d["hi"], color=COL[m], alpha=0.18, lw=0, zorder=1)
        ax.plot(xs, d["y"], marker="o", color=COL[m], lw=2.6, ms=8, mec="white", mew=1.5, zorder=3,
                ls="--" if m == "SDDP-independent" else "-")
    _labels(ax, xs[-1], {m: g[m]["y"][-1] for m in order}, 0.025, 5.4)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0.5", "0.7", "0.85", "0.95"])
    ax.set_xlim(0.46, 1.04)
    ax.set_ylim(-0.4, 5.0)
    ax.set_xlabel("Persistence  P(regime stays the same next month)", fontsize=12)
    ax.set_ylabel("Cost above SDDP with signal (%)", fontsize=12)
    ax.set_title("A  ·  Synthetic single reservoir", loc="left", fontsize=17, fontweight="bold", color=INK, pad=26)
    ax.text(0, 1.02, "SDDP here equals the exact DP optimum", transform=ax.transAxes, fontsize=12, color=INK2)

    # B: two persistence levels only, so two categories with dodged dots, no line between them
    ax, xs = axes[1], np.array([0.0, 1.0])
    g = gaps("B", [0.5, "fit"])
    ax.axhline(0, color=COL["SDDP-informed"], lw=3, zorder=2)
    for k, m in enumerate(order):
        d, xo = g[m], xs + (k - 1) * 0.11
        if m.startswith("RL-"):
            ax.errorbar(xo, d["y"], yerr=[np.subtract(d["y"], d["lo"]), np.subtract(d["hi"], d["y"])], fmt="none",
                        ecolor=COL[m], elinewidth=2.2, capsize=5, alpha=0.6, zorder=2)
        ax.plot(xo, d["y"], "o", color=COL[m], ms=11, mec="white", mew=1.5, zorder=4)
    for j, x in enumerate(xs):
        _labels(ax, x + 0.11, {m: g[m]["y"][j] for m in order}, 0.1, 33)
    ax.set_xticks(xs)
    ax.set_xticklabels(["No persistence\n(P = 0.5)", "Fitted to history\n(P = 0.961)"])
    ax.set_xlim(-0.4, 1.55)
    ax.set_ylim(-2, 31)
    ax.set_title("B  ·  Brazil, four regions", loc="left", fontsize=17, fontweight="bold", color=INK, pad=26)
    ax.text(0, 1.02, "Real system data; regime model fitted to 1931–2013 inflows", transform=ax.transAxes,
            fontsize=12, color=INK2)

    for ax in axes:
        ax.grid(axis="x", visible=False)
        ax.text(0.01, 0.97, "lower is better", transform=ax.transAxes, fontsize=10.5, color=MUTED, va="top")
    handles = [plt.Line2D([], [], color=COL["SDDP-informed"], lw=3, label=LABEL["SDDP-informed"] + " (reference = 0)"),
               plt.Line2D([], [], color=COL["SDDP-independent"], lw=2.6, ls="--", marker="o", ms=7,
                          label=LABEL["SDDP-independent"]),
               plt.Line2D([], [], color=COL["RL-informed"], lw=2.6, marker="o", ms=7, label=LABEL["RL-informed"]),
               plt.Line2D([], [], color=COL["RL-restricted"], lw=2.6, marker="o", ms=7, label=LABEL["RL-restricted"])]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=12, bbox_to_anchor=(0.5, 0.045),
               handlelength=2.4, columnspacing=2.0)
    fig.text(0.5, 0.008, "Mean total cost on held-out test paths. Shading / whiskers: range over 5 SAC seeds.",
             ha="center", va="bottom", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=4)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide_results.{ext}", dpi=220)
    plt.close(fig)


# ------------------------------------------------------------------ concept figure

def box(ax, x, y, w, h, text, fc, ec, fs=12.5, weight="normal", color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", fc=fc, ec=ec, lw=1.6,
                                transform=ax.transAxes, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, fontweight=weight,
            transform=ax.transAxes, zorder=3, linespacing=1.3)


def arrow(ax, p0, p1, color, text=None, rad=0.0, tx=0, ty=0, fs=11):
    ax.add_patch(FancyArrowPatch(p0, p1, transform=ax.transAxes, arrowstyle="-|>,head_length=7,head_width=4.5",
                                 connectionstyle=f"arc3,rad={rad}", color=color, lw=1.8, zorder=1,
                                 shrinkA=2, shrinkB=2))
    if text:
        ax.text((p0[0] + p1[0]) / 2 + tx, (p0[1] + p1[1]) / 2 + ty, text, ha="center", va="center", fontsize=fs,
                color=INK2, transform=ax.transAxes, style="italic")


def slide_concept():
    fig = plt.figure(figsize=(13.33, 7.5))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    blue, aqua = COL["SDDP-informed"], COL["RL-informed"]
    blue_bg, aqua_bg = "#eaf2fc", "#e6f6f0"
    cols = [(0.035, blue, blue_bg, "SDDP", "optimize with the model"),
            (0.525, aqua, aqua_bg, "SAC", "learn from simulated experience")]
    W = 0.44
    for x0, c, bg, name, tag in cols:
        ax.add_patch(FancyBboxPatch((x0, 0.905), W, 0.07, boxstyle="round,pad=0.004,rounding_size=0.012", fc=c, ec=c,
                                    transform=ax.transAxes))
        ax.text(x0 + 0.018, 0.94, name, fontsize=24, fontweight="bold", color="white", va="center",
                transform=ax.transAxes)
        ax.text(x0 + 0.018 + (0.085 if name == "SDDP" else 0.065), 0.94, "—  " + tag, fontsize=16, color="white",
                va="center", transform=ax.transAxes)

    # ---------------- SDDP loop
    x0 = 0.035
    box(ax, x0, 0.79, W, 0.085, "Known model: inflow probabilities by regime\n+ linear water and energy balance",
        blue_bg, blue, fs=12.5)
    box(ax, x0, 0.585, 0.18, 0.145, "Forward pass\nsimulate sampled inflows\nusing the current cuts", "white", blue)
    box(ax, x0 + 0.26, 0.585, 0.18, 0.145, "Backward pass\nsolve each stage LP for\nevery inflow outcome", "white", blue)
    arrow(ax, (x0 + 0.18, 0.69), (x0 + 0.26, 0.69), blue, "visited states", ty=0.025)
    arrow(ax, (x0 + 0.26, 0.625), (x0 + 0.18, 0.625), blue, "new cuts", ty=-0.025)
    arrow(ax, (x0 + 0.09, 0.79), (x0 + 0.09, 0.73), blue)
    arrow(ax, (x0 + 0.35, 0.79), (x0 + 0.35, 0.73), blue)
    # inset: convex cost-to-go and cuts
    ia = fig.add_axes((x0 + 0.03, 0.40, 0.19, 0.15))
    v = np.linspace(0, 10, 200)
    f = 0.18 * (v - 7.5) ** 2 + 2.0
    ia.plot(v, f, color=MUTED, lw=2.2, ls=(0, (4, 2)))
    for vk in (2.0, 5.0, 8.5):
        slope = 0.36 * (vk - 7.5)
        ia.plot(v, 0.18 * (vk - 7.5) ** 2 + 2.0 + slope * (v - vk), color=blue, lw=1.5, alpha=0.9)
    cut = np.max([0.18 * (vk - 7.5) ** 2 + 2.0 + 0.36 * (vk - 7.5) * (v - vk) for vk in (2.0, 5.0, 8.5)], axis=0)
    ia.plot(v, cut, color=blue, lw=3.2)
    ia.set_xlim(0, 10)
    ia.set_ylim(0, 12)
    ia.set_xticks([]), ia.set_yticks([])
    ia.set_xlabel("storage", fontsize=10.5, labelpad=2)
    ia.set_ylabel("future cost", fontsize=10.5, labelpad=2)
    ia.grid(False)
    ax.text(x0 + 0.245, 0.555, "Each cut is a lower bound on\nfuture cost everywhere (from\nthe LP's dual values)",
            fontsize=11.5, color=INK2, transform=ax.transAxes, va="top", linespacing=1.35)
    ax.text(x0 + 0.245, 0.452, "Policy: each month, solve an LP\nusing the cuts", fontsize=11.5, color=INK,
            transform=ax.transAxes, va="top", fontweight="bold", linespacing=1.35)

    # ---------------- SAC loop
    x0 = 0.525
    box(ax, x0, 0.79, W, 0.085, "Simulator only: sample regime and inflow\n(no probabilities needed)", aqua_bg,
        aqua, fs=12.5)
    box(ax, x0, 0.585, 0.18, 0.145, "Actor network\nproposes a storage target;\nstage LP makes it feasible",
        "white", aqua)
    box(ax, x0 + 0.26, 0.585, 0.18, 0.145, "Critic network\nfits value Q(s, a) from\nreplayed samples (TD)",
        "white", aqua)
    arrow(ax, (x0 + 0.18, 0.69), (x0 + 0.26, 0.69), aqua, "transitions", ty=0.025)
    arrow(ax, (x0 + 0.26, 0.625), (x0 + 0.18, 0.625), aqua, "gradient", ty=-0.025)
    arrow(ax, (x0 + 0.09, 0.79), (x0 + 0.09, 0.73), aqua, "state, cost", tx=0.05)
    # inset: noisy samples and a fitted curve
    ib = fig.add_axes((x0 + 0.03, 0.40, 0.19, 0.15))
    rng = np.random.default_rng(3)
    vs = rng.uniform(0, 10, 70)
    ys = 0.18 * (vs - 7.5) ** 2 + 2.0 + rng.normal(0, 1.3, len(vs))
    ib.scatter(vs, ys, s=10, color=aqua, alpha=0.55, lw=0)
    ib.plot(v, f, color=MUTED, lw=2.2, ls=(0, (4, 2)))
    fit = np.polyval(np.polyfit(vs, ys, 4), v)
    ib.plot(v, fit, color=aqua, lw=3)
    ib.set_ylim(0, 12)
    ib.set_xticks([]), ib.set_yticks([])
    ib.set_xlabel("storage", fontsize=10.5, labelpad=2)
    ib.set_ylabel("future cost", fontsize=10.5, labelpad=2)
    ib.grid(False)
    ax.text(x0 + 0.245, 0.555, "The critic is fitted point by point\nto noisy samples; no guarantee\naway from the data",
            fontsize=11.5, color=INK2, transform=ax.transAxes, va="top", linespacing=1.35)
    ax.text(x0 + 0.245, 0.452, "Policy: one network evaluation\n(+ the stage LP)", fontsize=11.5, color=INK,
            transform=ax.transAxes, va="top", fontweight="bold", linespacing=1.35)
    for xx in (0.035, 0.525):
        ax.text(xx + 0.03, 0.343, "dashed: true future-cost curve", fontsize=9.5, color=MUTED, transform=ax.transAxes)

    # ---------------- comparison table
    rows = [("Learns from", "the model: exact average over every inflow outcome",
             "samples: one simulated month at a time"),
            ("Future cost", "cuts from LP duals: valid everywhere", "neural critic: a local fit"),
            ("Quality check", "lower bound gives an optimality gap", "none: judged by simulation"),
            ("Needs", "convex model; independent or small-Markov noise",
             "only a simulator; handles nonconvexity and rich inputs")]
    top, rh = 0.335, 0.072
    for k, (lab, a, b) in enumerate(rows):
        y = top - (k + 1) * rh
        if k % 2 == 0:
            ax.add_patch(plt.Rectangle((0.035, y), 0.93, rh, color="#f3f2ee", transform=ax.transAxes, zorder=0, lw=0))
        ax.text(0.045, y + rh / 2, lab, fontsize=12.5, fontweight="bold", color=INK, va="center", transform=ax.transAxes)
        ax.text(0.175, y + rh / 2, a, fontsize=12.5, color=INK, va="center", transform=ax.transAxes)
        ax.text(0.585, y + rh / 2, b, fontsize=12.5, color=INK, va="center", transform=ax.transAxes)
    ax.add_patch(plt.Rectangle((0.165, top - len(rows) * rh), 0.005, len(rows) * rh, color=blue,
                               transform=ax.transAxes, lw=0))
    ax.add_patch(plt.Rectangle((0.575, top - len(rows) * rh), 0.005, len(rows) * rh, color=aqua,
                               transform=ax.transAxes, lw=0))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide_concept.{ext}", dpi=220)
    plt.close(fig)


# ------------------------------------------------------------------ setup comparison figure

DRY, NORM, WATER, WATER_EDGE = "#e34948", "#2a78d6", "#b7d3f6", "#5598e7"


def reservoir(ax, cx, ytop, w, h, frac, lw=1.6):
    """Trapezoid reservoir (wider at the top) filled to `frac` of its height."""
    dx = 0.18 * w
    xs = [cx - w / 2, cx + w / 2, cx + w / 2 - dx, cx - w / 2 + dx]
    ys = [ytop, ytop, ytop - h, ytop - h]
    yf = ytop - h + frac * h
    k = frac
    wl = (cx - w / 2 + dx) - k * dx, (cx + w / 2 - dx) + k * dx
    ax.add_patch(plt.Polygon(list(zip(xs, ys)), closed=True, fc="white", ec="none", transform=ax.transAxes,
                             zorder=1.8))
    ax.add_patch(plt.Polygon([(cx - w / 2 + dx, ytop - h), (cx + w / 2 - dx, ytop - h), (wl[1], yf), (wl[0], yf)],
                             closed=True, fc=WATER, ec="none", transform=ax.transAxes, zorder=2))
    ax.add_patch(plt.Polygon(list(zip(xs, ys)), closed=True, fc="none", ec=INK2, lw=lw, transform=ax.transAxes,
                             zorder=3))


ASPECT = 7.5 / 13.33        # height / width of the 16:9 canvas: circles in axes units need x-radius * ASPECT


def disc(ax, xy, r, **kw):
    from matplotlib.patches import Ellipse
    ax.add_patch(Ellipse(xy, 2 * r * ASPECT, 2 * r, transform=ax.transAxes, **kw))


def regime_chain(ax, x, y, r=0.042, gap=0.105):
    """Two-state Markov chain glyph: dry and normal discs with stay / switch arrows. Returns the right edge."""
    rx = r * ASPECT
    for cx, c, lab in ((x, DRY, "dry"), (x + gap, NORM, "normal")):
        disc(ax, (cx, y), r, fc=c, ec="white", lw=1.5, zorder=3)
        ax.text(cx, y, lab, ha="center", va="center", fontsize=9.5, color="white", fontweight="bold",
                transform=ax.transAxes, zorder=4)
    for p0, p1 in (((x + rx, y + 0.012), (x + gap - rx, y + 0.012)), ((x + gap - rx, y - 0.012), (x + rx, y - 0.012))):
        ax.add_patch(FancyArrowPatch(p0, p1, transform=ax.transAxes, connectionstyle="arc3,rad=-0.45",
                                     arrowstyle="-|>,head_length=5,head_width=3", color=INK2, lw=1.2, zorder=2))
    return x + gap + rx


def flow(ax, p0, p1, text=None, color=INK2, tx=0.0, ty=0.0, ha="center", fs=11, lw=2.0, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, transform=ax.transAxes, arrowstyle="-|>,head_length=8,head_width=5",
                                 connectionstyle=f"arc3,rad={rad}", color=color, lw=lw, zorder=2, shrinkA=0,
                                 shrinkB=0))
    if text:
        ax.text((p0[0] + p1[0]) / 2 + tx, (p0[1] + p1[1]) / 2 + ty, text, ha=ha, va="center", fontsize=fs,
                color=INK, transform=ax.transAxes)


def slide_loop():
    """The monthly decision loop shared by DP, SDDP and SAC (for the right half of a slide)."""
    SIG = "#1296c9"                                          # the regime signal
    blue, aqua = COL["SDDP-informed"], COL["RL-informed"]
    fig = plt.figure(figsize=(7.6, 5.0))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)

    def frame(x, y, w, h, title, ec=INK2, fc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.02", fc=fc, ec=ec, lw=1.6,
                                    transform=ax.transAxes, zorder=1))
        ax.text(x + 0.018, y + h - 0.035, title, fontsize=12.5, fontweight="bold", color=INK, va="top",
                transform=ax.transAxes, zorder=3)

    def chip(x, y, w, h, text, c, fs=11.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.015", fc=c, ec=c,
                                    transform=ax.transAxes, zorder=3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="white", fontweight="bold",
                transform=ax.transAxes, zorder=4)

    # 1. state
    frame(0.02, 0.40, 0.31, 0.56, "State, month $t$")
    reservoir(ax, 0.095, 0.795, 0.12, 0.13, 0.55)
    ax.add_patch(FancyArrowPatch((0.095, 0.875), (0.095, 0.805), transform=ax.transAxes, color=NORM, lw=2,
                                 arrowstyle="-|>,head_length=6,head_width=4", zorder=4))
    ax.text(0.175, 0.74, "storage $v_t$\ninflow $i_t$\ndemand $d_t$", fontsize=11, color=INK, va="center",
            transform=ax.transAxes, linespacing=1.4)
    ax.add_patch(FancyBboxPatch((0.04, 0.425), 0.27, 0.205, boxstyle="round,pad=0.003,rounding_size=0.015",
                                fc="#e3f3fa", ec=SIG, lw=1.6, ls=(0, (4, 2)), transform=ax.transAxes, zorder=2))
    ax.text(0.175, 0.600, "regime $z_t$  (the signal)", fontsize=11, color=SIG, fontweight="bold", ha="center",
            va="center", transform=ax.transAxes, zorder=3)
    chip(0.06, 0.505, 0.105, 0.06, "dry", DRY, fs=10.5)
    chip(0.185, 0.505, 0.105, 0.06, "normal", NORM, fs=10.5)
    ax.text(0.175, 0.458, "informed variants only", fontsize=9.5, color=SIG, ha="center", va="center",
            transform=ax.transAxes, style="italic", zorder=3)

    # 2. policy
    frame(0.38, 0.40, 0.24, 0.56, "Policy")
    for k, (name, c) in enumerate([("exact DP  (A, C)", INK2), ("SDDP", blue), ("SAC (RL)", aqua)]):
        chip(0.40, 0.755 - k * 0.105, 0.20, 0.08, name, c)
    ax.text(0.50, 0.475, "same inputs,\nsame action", fontsize=10.5, color=INK2, ha="center", va="center",
            transform=ax.transAxes, style="italic")

    # 3. stage LP, with the month's cost
    frame(0.69, 0.40, 0.29, 0.56, "Stage LP")
    ax.text(0.71, 0.835, "turns the storage target\ninto feasible hydro +\nthermal dispatch", fontsize=11,
            color=INK, va="top", transform=ax.transAxes, linespacing=1.4)
    ax.add_patch(FancyBboxPatch((0.71, 0.43), 0.25, 0.11, boxstyle="round,pad=0.003,rounding_size=0.015",
                                fc="#f3f2ee", ec=MUTED, lw=1.2, transform=ax.transAxes, zorder=2))
    ax.text(0.835, 0.485, "reward $r_t = -$cost\n(thermal fuel + shortage)", fontsize=10.5, color=INK, ha="center",
            va="center", transform=ax.transAxes, zorder=3, linespacing=1.3)
    ax.add_patch(FancyArrowPatch((0.71, 0.47), (0.603, 0.565), transform=ax.transAxes, connectionstyle="arc3,rad=-0.35",
                                 arrowstyle="-|>,head_length=6,head_width=4", color=aqua, lw=1.6, ls=(0, (3, 2)),
                                 zorder=5))
    ax.text(0.655, 0.43, "SAC\nlearns\nfrom $r_t$", fontsize=9, color=aqua, ha="center", va="top",
            transform=ax.transAxes, style="italic", fontweight="bold", linespacing=1.1)

    flow(ax, (0.33, 0.68), (0.38, 0.68))
    flow(ax, (0.62, 0.68), (0.69, 0.68))
    ax.text(0.655, 0.735, "storage\ntarget", fontsize=9.5, color=INK2, ha="center", va="bottom",
            transform=ax.transAxes, style="italic", linespacing=1.15)

    # 4. transition back to the state
    ax.add_patch(FancyBboxPatch((0.27, 0.07), 0.71, 0.19, boxstyle="round,pad=0.004,rounding_size=0.02",
                                fc="white", ec=INK2, lw=1.6, transform=ax.transAxes, zorder=1))
    ax.text(0.625, 0.165, "Next month: storage carries over, new inflow,\nregime stays the same with probability $p$",
            fontsize=11.5, color=INK, ha="center", va="center", transform=ax.transAxes, linespacing=1.45)
    flow(ax, (0.835, 0.40), (0.835, 0.26))
    ax.plot([0.27, 0.175], [0.165, 0.165], color=INK2, lw=2.0, transform=ax.transAxes, solid_capstyle="butt")
    flow(ax, (0.175, 0.165), (0.175, 0.40))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide_loop.{ext}", dpi=260)
    plt.close(fig)


def slide_main():
    """Main result for the closing slide: % above the best known policy, A (p=0.85), B (fitted), C (a=0.4, p=0.85)."""
    blue, aqua = COL["SDDP-informed"], COL["RL-informed"]
    a = pd.read_csv(RES / "A" / "summary.csv").query("p == 'p085'").set_index("method").mean_total
    b = pd.read_csv(RES / "B" / "summary.csv").query("p == 'pfit'").set_index("method").mean_total
    c = pd.read_csv(RES / "C" / "summary.csv").query("p == 0.85 and a == 0.4").set_index("method").gap_pct
    gA = {"SDDP": 100 * (a["SDDP-informed"] / a["DP-informed"] - 1), "SAC": 100 * (a["RL-informed"] / a["DP-informed"] - 1)}
    gB = {"SDDP": 0.0, "SAC": 100 * (b["RL-informed"] / b["SDDP-informed"] - 1)}
    gC = {"SDDP": c["SDDP-head"], "SAC": c["SAC"], "SDDPc": c["SDDP-const-tuned"]}

    fig, ax = plt.subplots(figsize=(8.0, 3.7))
    w = 0.26
    groups = [(0.0, gA), (1.0, gB), (2.15, gC)]
    for x0, g in groups:
        bars = [("SDDP", blue, None), ("SAC", aqua, None)] + ([("SDDPc", "#d6e6f8", "////")] if "SDDPc" in g else [])
        n = len(bars)
        for k, (key, col, hatch) in enumerate(bars):
            x = x0 + (k - (n - 1) / 2) * (w + 0.04)
            v = g[key]
            ax.bar(x, max(v, 0.15), width=w, color=col, edgecolor=blue if hatch else col, hatch=hatch, lw=1.2,
                   zorder=2)
            lab = "≈0%" if v < 0.05 else f"{v:.1f}%"
            if x0 == 1.0 and key == "SDDP":
                lab = "reference"
            ax.text(x, max(v, 0.15) + 0.5, lab, ha="center", va="bottom", fontsize=11, color=INK,
                    fontweight="bold" if key == "SAC" else "normal")
    ax.set_xticks([0.0, 1.0, 2.15])
    ax.set_xticklabels(["A  ·  synthetic\nconvex", "B  ·  Brazil\nconvex", "C  ·  head effect\nnonconvex"], fontsize=11.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 25)
    ax.set_xlim(-0.55, 2.75)
    ax.set_ylabel("% cost above best known policy", fontsize=11)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g%%"))
    ax.grid(axis="x", visible=False)
    ax.axvline(1.575, color=GRID, lw=1.2, ls=(0, (3, 3)), zorder=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=blue), plt.Rectangle((0, 0), 1, 1, color=aqua),
               plt.Rectangle((0, 0), 1, 1, fc="#d6e6f8", ec=blue, hatch="////")]
    ax.legend(handles, ["SDDP", "SAC (RL)", "SDDP, constant efficiency"], loc="upper left", fontsize=10.5,
              ncol=3, handlelength=1.4, columnspacing=1.2, bbox_to_anchor=(0.0, 1.17), borderaxespad=0)
    fig.text(0.01, 0.015, "Same information and held-out inflow paths. Best known policy: exact DP in A and C, SDDP in B "
             "(no DP there).\nA and C at persistence 0.85, B at the fitted 0.961; C at the strongest head effect.",
             fontsize=8.5, color=MUTED, linespacing=1.3)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide_main.{ext}", dpi=260)
    plt.close(fig)
    return gA, gB, gC


def slide_setups():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from rlsddp.system import System
    sb = System.load(RES / "B" / "pfit" / "system.json")
    fig = plt.figure(figsize=(13.33, 7.5))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    for x0, w, title in ((0.03, 0.40, "Experiment A — one synthetic reservoir"),
                         (0.47, 0.50, "Experiment B — Brazil, four regions")):
        ax.add_patch(FancyBboxPatch((x0, 0.905), w, 0.07, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    fc=INK2, ec=INK2, transform=ax.transAxes))
        ax.text(x0 + 0.015, 0.94, title, fontsize=18, fontweight="bold", color="white", va="center",
                transform=ax.transAxes)

    # ======================= A
    xe = regime_chain(ax, 0.07, 0.815)
    ax.text(xe + 0.015, 0.83, "regime z (observed or not)", fontsize=11, color=INK, va="center", transform=ax.transAxes)
    ax.text(xe + 0.015, 0.80, "stays with prob. p = 0.5 … 0.95", fontsize=11, color=INK2, va="center",
            transform=ax.transAxes)
    flow(ax, (0.12, 0.775), (0.12, 0.635), color=WATER_EDGE, lw=2.6)
    ax.text(0.132, 0.72, "inflow i\ndry: 0, 1, 2   normal: 2, 3, 4", fontsize=11, color=INK, va="center",
            transform=ax.transAxes, linespacing=1.3)
    reservoir(ax, 0.13, 0.625, 0.15, 0.18, 0.5)
    ax.text(0.13, 0.53, "storage v\n0 – 10\n(starts at 5)", ha="center", va="center", fontsize=11, color=INK,
            transform=ax.transAxes, zorder=4)
    dem = (0.355, 0.535)
    disc(ax, dem, 0.055, fc="#f3f2ee", ec=INK2, lw=1.6, zorder=3)
    ax.text(*dem, "demand\n6", ha="center", va="center", fontsize=11.5, color=INK, transform=ax.transAxes, zorder=4)
    flow(ax, (0.196, 0.535), (0.324, 0.535), "hydro ≤ 3", ty=0.027, lw=2.4, color=WATER_EDGE)
    flow(ax, (0.13, 0.445), (0.13, 0.365), "spill (free)", tx=0.012, ha="left", color=MUTED)
    box(ax, 0.305, 0.655, 0.10, 0.075, "thermal\n≤ 4, cost 3", "white", INK2, fs=11)
    flow(ax, (0.355, 0.655), (0.355, 0.59))
    box(ax, 0.305, 0.34, 0.10, 0.075, "shortage\ncost 20", "white", DRY, fs=11)
    flow(ax, (0.355, 0.415), (0.355, 0.48), color=DRY)
    for k, t in enumerate(["24 months; every month: use water or store it",
                           "Leftover water worth 1 per unit at the end",
                           "Small enough for exact dynamic programming"]):
        ax.text(0.04, 0.215 - k * 0.06, "•  " + t, fontsize=12, color=INK, transform=ax.transAxes)

    # ======================= B (positions roughly geographic)
    xe = regime_chain(ax, 0.505, 0.815)
    ax.text(xe + 0.015, 0.83, "one regime z for all four regions", fontsize=11, color=INK, va="center",
            transform=ax.transAxes)
    ax.text(xe + 0.015, 0.80, "stays with prob. p = 0.961 (fitted to 1931–2013)", fontsize=11, color=INK2,
            va="center", transform=ax.transAxes)
    pos = {"N": (0.60, 0.66), "NE": (0.88, 0.66), "hub": (0.765, 0.575), "SE/CW": (0.68, 0.47), "S": (0.575, 0.35)}
    vmax_all = float(sb.v_max.max())
    dims = {rn: (0.035 + 0.075 * np.sqrt(sb.v_max[r] / vmax_all), 0.04 + 0.08 * np.sqrt(sb.v_max[r] / vmax_all))
            for r, rn in enumerate(sb.regions)}
    center = {rn: (x, y + 0.012 - dims[rn][1] / 2) for rn, (x, y) in pos.items() if rn != "hub"}
    center["hub"] = pos["hub"]
    name = {0: "SE/CW", 1: "S", 2: "N", 3: "NE", 4: "hub"}
    pairs = {}
    for (a, b), cap in zip(sb.edges, sb.edge_cap):          # NE -> hub is effectively unlimited: capped for width
        key = tuple(sorted((a, b)))
        pairs[key] = pairs.get(key, 0) + min(float(cap), 10000.0)
    for (a, b), cap in pairs.items():
        (x1, y1), (x2, y2) = center[name[a]], center[name[b]]
        ax.plot([x1, x2], [y1, y2], color="#d6d5cf", lw=1.5 + 6.0 * cap / 13000, solid_capstyle="round",
                transform=ax.transAxes, zorder=1)
    hx, hy = pos["hub"]
    ax.add_patch(plt.Polygon([(hx, hy + 0.024), (hx + 0.014, hy), (hx, hy - 0.024), (hx - 0.014, hy)],
                             transform=ax.transAxes, fc=INK2, ec="white", zorder=3))
    ax.text(hx + 0.02, hy - 0.035, "transfer hub", fontsize=10, color=INK2, va="center", transform=ax.transAxes)
    side = {"N": "left", "S": "left", "SE/CW": "right", "NE": "below"}
    for r, rn in enumerate(sb.regions):
        x, y = pos[rn]
        w, h = dims[rn]
        reservoir(ax, x, y + 0.012, w, h, float(sb.v0[r] / sb.v_max[r]))
        flow(ax, (x, y + 0.075), (x, y + 0.017), color=WATER_EDGE, lw=2.2)
        th = float(sb.plant_ub[sb.plant_region == r].sum())
        npl = int((sb.plant_region == r).sum())
        txt = (f"$\\bf{{{rn}}}$\nstorage {sb.v_max[r] / 1e3:.1f}\nhydro ≤ {sb.h_max[r] / 1e3:.1f}\n"
               f"thermal {th / 1e3:.1f} ({npl} plants)\ndemand {sb.demand[:, r].mean() / 1e3:.1f}")
        kw = dict(fontsize=10.5, color=INK, transform=ax.transAxes, linespacing=1.25, zorder=4)
        if side[rn] == "left":
            ax.text(x - w / 2 - 0.012, y - h / 2 + 0.01, txt, va="center", ha="right", **kw)
        elif side[rn] == "right":
            ax.text(x + w / 2 + 0.012, y - h / 2 + 0.01, txt, va="center", ha="left", **kw)
        else:
            ax.text(x - w / 2, y - h - 0.005, txt, va="top", ha="left", **kw)
    for k, t in enumerate(["36 months; real plant, demand and network data (MSPPy)",
                           "Reservoir size scales with capacity; fill = starting level",
                           "Energy in GWmonth; link width scales with transfer capacity"]):
        ax.text(0.48, 0.215 - k * 0.06, "•  " + t, fontsize=12, color=INK, transform=ax.transAxes)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide_setups.{ext}", dpi=220)
    plt.close(fig)

# ------------------------------------------------------------------ convergence in time

def slide_convergence():
    """SDDP vs SAC on one clock: % above the best known policy (same validation paths) against training time.
    Bold: primary persistence; thin: the other levels. Band: SAC seed range at the primary level."""
    d = pd.read_csv(RES / "convergence" / "curves.csv")
    cs = d.compile_seconds.max()                                  # Julia's one-off compile, same in every run
    panels = [("A", "p085", ["p050", "p070", "p095"], "A  ·  Synthetic single reservoir",
               "Reference: exact DP optimum.  Bold: persistence 0.85; thin: 0.5, 0.7, 0.95"),
              ("B", "pfit", ["p050"], "B  ·  Brazil, four regions",
               "Reference: SDDP's final policy.  Bold: fitted persistence; thin: 0.5")]
    lo = 0.01
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.9), sharex=True, sharey=True)
    for ax, (exp, main, others, title, sub) in zip(axes, panels):
        for p in others + [main]:
            bold = p == main
            e = d[(d.exp == exp) & (d.p == p)]
            s = e[e.method == "SDDP-informed"].sort_values("budget")
            if exp == "B":
                # the reference is SDDP's own final policy; stop before the first checkpoint at or below it, where
                # the remaining difference is validation noise (1,250 iterations lies 0.1% below)
                nonpos = np.flatnonzero(s.gap_pct.to_numpy() <= 0)
                s = s.iloc[:nonpos[0]] if len(nonpos) else s
            r = e[e.method == "RL-informed"]
            med = r.groupby("budget")[["train_seconds", "gap_pct"]].median().sort_index()
            kw = dict(lw=3.0, zorder=4) if bold else dict(lw=1.3, alpha=0.45, zorder=2)
            st = s.train_seconds + s.compile_seconds                 # SDDP's clock includes Julia's one-off compile
            ax.plot(st, np.maximum(s.gap_pct, lo), color=COL["SDDP-informed"], **kw)
            if bold:
                ax.plot(s.train_seconds, np.maximum(s.gap_pct, lo), color=COL["SDDP-informed"], lw=1.4, ls=":",
                        alpha=0.6, zorder=3)
            ax.plot(med.train_seconds, np.maximum(med.gap_pct, lo), color=COL["RL-informed"], **kw)
            if bold:
                band = r.groupby("budget").agg(t=("train_seconds", "median"), a=("gap_pct", "min"),
                                               b=("gap_pct", "max")).sort_index()
                ax.fill_between(band.t, np.maximum(band.a, lo), np.maximum(band.b, lo), color=COL["RL-informed"],
                                alpha=0.18, lw=0, zorder=1)
                # direct labels: where each method stands at the end of its budget (text in ink)
                fs, fg = s.iloc[-1], med.iloc[-1]
                fst = fs.train_seconds + fs.compile_seconds
                sg = "below 0.01%" if fs.gap_pct < lo else f"{fs.gap_pct:.1g}%"
                ax.annotate(f"SDDP: {sg}\nafter {fst:.0f} s", (fst, max(fs.gap_pct, lo)),
                            xytext=(12, -10), textcoords="offset points", fontsize=12, color=INK, va="center")
                ax.annotate(f"SAC: {fg.gap_pct:.1f}%\nafter {fg.train_seconds:.0f} s", (fg.train_seconds, fg.gap_pct),
                            xytext=(8, 2), textcoords="offset points", fontsize=12, color=INK, va="bottom",
                            fontweight="bold")
                hit = s[s.gap_pct <= 1.0]
                if len(hit):
                    h = hit.iloc[0]
                    ht = h.train_seconds + h.compile_seconds
                    ax.annotate(f"SDDP within 1%\nafter {ht:.2g} s", (ht, 1.0),
                                xytext=(-14, -46), textcoords="offset points", fontsize=11, color=INK2, ha="right",
                                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9))
        ax.axhline(1.0, color=MUTED, lw=1.0, ls=":", zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.05, 3000)
        ax.set_ylim(0.007, 400)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.set_xlabel("Training time (seconds, log scale)", fontsize=12)
        ax.set_title(title, loc="left", fontsize=17, fontweight="bold", color=INK, pad=26)
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=11.5, color=INK2)
    axes[0].set_ylabel("Cost above best known policy (%)\nlog scale, lower is better", fontsize=12)
    handles = [plt.Line2D([], [], color=COL["SDDP-informed"], lw=3, label="SDDP, with regime signal"),
               plt.Line2D([], [], color=COL["SDDP-informed"], lw=1.4, ls=":", alpha=0.6,
                          label=f"SDDP without its one-off ~{cs:.0f} s compile"),
               plt.Line2D([], [], color=COL["RL-informed"], lw=3, label="SAC, with regime signal (median of 5 seeds)"),
               plt.Rectangle((0, 0), 1, 1, color=COL["RL-informed"], alpha=0.18, lw=0, label="SAC seed range")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=12, bbox_to_anchor=(0.5, 0.05),
               handlelength=2.4, columnspacing=2.4)
    fig.text(0.5, 0.008, "Mean total cost on the validation paths, same paths for both methods. Same machine, one CPU "
             f"thread each; SDDP includes Julia's one-off ~{cs:.0f} s compile. Values below 0.01% drawn at 0.01%.",
             ha="center", va="bottom", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=3)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide_convergence.{ext}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    if (RES / "convergence" / "curves.csv").exists():
        slide_convergence()
    slide_results()
    slide_concept()
    slide_setups()
    slide_loop()
    slide_main()
    print("slides:", sorted(f.name for f in OUT.iterdir()))
