"""Figures (figures/*.pdf) from saved results only. Run after `run.py ... collect` for both experiments."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rlsddp.process import load_scenarios  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# one fixed color per method (reference categorical palette, fixed order; DP reference in neutral ink)
COL = {"SDDP-informed": "#2a78d6", "SDDP-independent": "#eb6834", "RL-informed": "#1baf7a",
       "RL-restricted": "#eda100", "Rule-curve": "#e87ba4", "Greedy": "#898781", "DP-belief": "#6250d6",
       "DP-independent": "#e34948", "DP-informed": "#52514e"}
STYLE = {"DP-informed": "--", "DP-belief": ":", "DP-independent": ":", "Greedy": "-."}
SHORT = {"SDDP-informed": "SDDP\ninformed", "SDDP-independent": "SDDP\nindependent", "RL-informed": "RL\ninformed",
         "RL-restricted": "RL\nrestricted", "Rule-curve": "Rule\ncurve", "Greedy": "Greedy"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.6, "pdf.fonttype": 42, "font.family": "serif"})


def pk(p):
    return "pfit" if p == "fit" else f"p{int(round(float(p) * 100)):03d}"


def cfg(exp):
    return json.loads((ROOT / "configs" / f"exp{exp}.json").read_text())


def per_path(exp, p, name):
    f = RES / exp / pk(p) / "methods" / f"{name}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def traj(exp, p, name):
    f = RES / exp / pk(p) / "traj" / f"{name}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def rl_seed_traj(exp, p, variant):
    """Seed-mean of the per-seed trajectories (a seed-averaged storage path for plotting)."""
    out = [traj(exp, p, f"RL-{variant}_seed{s}") for s in cfg(exp)["rl"]["seeds"]]
    out = [o for o in out if o is not None]
    if not out:
        return None
    return {k: np.mean([o[k] for o in out], axis=0) for k in out[0]}


def get_traj(exp, p, name):
    return rl_seed_traj(exp, p, name.split("-")[1]) if name.startswith("RL-") else traj(exp, p, name)


# ------------------------------------------------------------------ A: cost by persistence

def fig_A_persistence():
    c = cfg("A")
    ps = c["persistence"]
    methods = ["SDDP-informed", "SDDP-independent", "DP-belief", "RL-informed", "RL-restricted", "Rule-curve"]
    seeds = pd.read_csv(RES / "A" / "rl_seeds.csv") if (RES / "A" / "rl_seeds.csv").exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, metric, title in ((axes[0], "mean", "Mean total cost"), (axes[1], "cvar", "Upper-tail mean (worst 5%)")):
        for m in methods:
            ys, lo, hi = [], [], []
            for p in ps:
                ref = per_path("A", p, "DP-informed")
                x = per_path("A", p, m)
                if x is None or ref is None:
                    ys.append(np.nan); lo.append(np.nan); hi.append(np.nan)
                    continue
                f = (lambda v: v.mean()) if metric == "mean" else \
                    (lambda v: np.sort(v)[::-1][: int(np.ceil(0.05 * len(v) - 1e-9))].mean())
                r = f(ref["total"].to_numpy())
                ys.append(100 * (f(x["total"].to_numpy()) - r) / r)
                if m.startswith("RL-") and seeds is not None:          # spread over training seeds
                    s = seeds[(seeds.p == pk(p)) & (seeds.method == m)]
                    col = "mean_total" if metric == "mean" else "cvar95_total"
                    v = 100 * (s[col].to_numpy() - r) / r
                    lo.append(v.min()); hi.append(v.max())
                else:
                    lo.append(np.nan); hi.append(np.nan)
            ys = np.array(ys)
            ax.plot(ps, ys, STYLE.get(m, "-"), color=COL[m], marker="o", ms=4, label=m)
            if m.startswith("RL-"):
                ax.fill_between(ps, lo, hi, color=COL[m], alpha=0.15, lw=0)
        ax.axhline(0, color=COL["DP-informed"], ls="--", lw=1)
        ax.set_xlabel("P(stay in regime)")
        ax.set_ylabel(f"{title}\n% above DP-informed")
        ax.set_xticks(ps)
    axes[0].legend(ncol=2, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "A_persistence.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ drought path

def drought_path(exp, p):
    """A drought-onset path: among test paths, the longest run of dry stages that starts after at least 3 normal
    stages (ties: lowest path index). Chosen by this fixed rule before looking at policy costs; an extreme path,
    not a typical one."""
    sc = load_scenarios(RES / exp / pk(p) / "scenarios" / "test.npz")
    z = sc["z"]
    best = (-1, -1, 0)
    for n in range(z.shape[0]):
        t = 3
        while t < z.shape[1]:
            if z[n, t] == 0 and (z[n, t - 3:t] == 1).all():
                r = t
                while r < z.shape[1] and z[n, r] == 0:
                    r += 1
                if r - t > best[0]:
                    best = (r - t, n, t)
                t = r
            t += 1
    run, n, start = best
    return n, sc, f"dry run of {run} months from month {start + 1}, after 3+ normal months"


def fig_drought(exp, p, methods, fname, total=True):
    """Inflow, storage and thermal + unserved energy on one drought-onset path. Policies whose trajectories coincide
    on this path (max difference below 1e-6 of the storage scale) are drawn as one line with a combined label; the
    first method is the reference, drawn underneath as a wide translucent band so near-identical lines stay visible."""
    i, sc, why = drought_path(exp, p)
    T = sc["z"].shape[1]
    sc_div = 1e3 if exp == "B" else 1.0
    unit = ""
    tr = {m: get_traj(exp, p, m) for m in methods}
    tr = {m: v for m, v in tr.items() if v is not None}
    series = {m: (tr[m]["storage_r"][i].sum(axis=-1) / sc_div, (tr[m]["thermal"][i] + tr[m]["unserved"][i]) / sc_div)
              for m in tr}
    tol = 1e-6 * max(float(np.abs(series[m][0]).max()) for m in series)
    groups = []
    for m in series:
        for g in groups:
            r = g[0]
            if (np.abs(series[m][0] - series[r][0]).max() <= tol and np.abs(series[m][1] - series[r][1]).max() <= tol):
                g.append(m)
                break
        else:
            groups.append([m])
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[0.8, 2, 1.6]))
    infl = sc["inflow"][i].sum(axis=-1) / sc_div
    axes[0].bar(np.arange(1, T + 1), infl, color=np.where(sc["z"][i] == 0, "#e34948", "#2a78d6"), width=0.8)
    axes[0].set_ylabel("Inflow" + unit, fontsize=7.5)
    units = "; energy in GWmonth" if exp == "B" else ""
    axes[0].set_title(f"Test path {i}: {why}{units}", fontsize=7.5, color=INK, loc="left")
    for k, g in enumerate(groups):
        m = g[0]
        st, th = series[m]
        label = m if len(g) == 1 else " = ".join(g) + " (identical here)"
        kw = dict(color=COL[m], lw=4.5, alpha=0.35, solid_capstyle="round") if k == 0 else \
            dict(color=COL[m], lw=1.5, ls=STYLE.get(m, "-"))
        axes[1].plot(np.arange(1, T + 2), st, label=label, **kw)
        axes[2].plot(np.arange(1, T + 1), th, **kw)
    axes[1].set_ylabel("Total storage" + unit, fontsize=7.5)
    axes[2].set_ylabel("Thermal +\nunserved" + unit, fontsize=7.5)
    axes[2].set_xlabel("Stage (month)")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=2 if len(groups) > 3 else 3,
               fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1 if len(groups) > 3 else 0.06, 1, 1))
    fig.savefig(FIG / fname)
    plt.close(fig)


# ------------------------------------------------------------------ A: tabular Q-learning on the sample axis

def fig_A_tabq():
    """Exact expected cost of each greedy Q-learning policy (true model) above the DP optimum, by months of
    hydrology seen; mean over seeds with min-max band. SAC points: test-set paired gap at SAC's budget."""
    ps = cfg("A")["persistence"]
    sac_months = cfg("A")["rl"]["steps"]                     # one SAC step = one month of hydrology
    pr = pd.read_csv(RES / "A" / "paired.csv")
    fig, axes = plt.subplots(1, len(ps), figsize=(7.0, 2.5), sharey=True)
    for ax, p in zip(axes, ps):
        c = json.loads((RES / "A" / pk(p) / "tabq_curves.json").read_text())
        J = c["J_dp"]
        for v in ("informed", "restricted"):
            ch = c["chosen"][v]
            runs = [r for r in c["final"] if r["variant"] == v and r["power"] == ch["power"] and r["eps0"] == ch["eps0"]]
            x = np.array([e["months"] for e in runs[0]["curve"]])
            y = np.array([[100 * (e["exact"] / J - 1) for e in r["curve"]] for r in runs])
            y = np.maximum(y, 0.01)
            ax.plot(x, y.mean(0), color=COL[f"RL-{v}"], label=f"Q-learning, {v}")
            ax.fill_between(x, y.min(0), y.max(0), color=COL[f"RL-{v}"], alpha=0.18, lw=0)
            q = pr[(pr.p == pk(p)) & (pr.a == f"RL-{v}") & (pr.b == "DP-informed")]
            if len(q):
                ax.scatter([sac_months], [max(q.pct.iloc[0], 0.01)], marker="D", s=22, color=COL[f"RL-{v}"],
                           edgecolor="white", linewidth=0.8, zorder=4, label=f"SAC, {v} (test)")
        gap = max(100 * (c["J_dp_independent_exact"] / J - 1), 0.01)
        ax.axhline(gap, color=COL["DP-independent"], ls=":", lw=1.2, label="z-blind DP policy")
        ax.axvline(sac_months, color=MUTED, lw=0.6, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.008, 80)
        ax.set_title(f"$P(\\mathrm{{stay}})={p}$", fontsize=8, loc="left", color=INK)
        ax.set_xlabel("Months of hydrology")
    axes[0].set_ylabel("% above DP optimum")
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "A_tabq.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ learning curves and SDDP bounds

def fig_learning(exp, p, fname, dp_value=None, scale=1.0, unit=""):
    d = RES / exp / pk(p)
    curves = json.loads((d / "rl_curves.json").read_text()) if (d / "rl_curves.json").exists() else {}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    ax = axes[0]
    for v in ("informed", "restricted"):
        first = True
        for k, cv in curves.items():
            if k.startswith(v + "_seed"):
                st = [c["step"] for c in cv]
                ax.plot(st, [c["val_mean_total"] / scale for c in cv], color=COL[f"RL-{v}"], lw=1, alpha=0.85,
                        label=f"RL-{v}: validation (1 line per seed)" if first else None)
                first = False
    sddp_lines = []
    for mode in ("informed", "independent"):
        f = RES / exp / pk(p) / "methods" / f"SDDP-{mode}.parquet"
        if f.exists():
            y = pd.read_parquet(f)["total"].mean() / scale
            sddp_lines.append(y)
            ax.axhline(y, color=COL[f"SDDP-{mode}"], ls="-.", lw=1, label=f"SDDP-{mode}: test mean")
    ax.set_xlabel("SAC environment steps (thousands)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:g}"))
    ax.set_ylabel("Validation mean cost" + unit)
    lo = [c["val_mean_total"] / scale for k, cv in curves.items() if "_seed" in k for c in cv]
    if lo:
        bottom = min(lo + sddp_lines)
        ax.set_ylim(bottom - 0.03 * abs(bottom), np.quantile(lo, 0.9))
    ax = axes[1]
    for mode in ("informed", "independent"):
        f = d / f"sddp_{mode}_log.json"
        if not f.exists():
            continue
        lg = json.loads(f.read_text())
        it = np.arange(1, len(lg["bounds"]) + 1)
        ax.plot(it, np.asarray(lg["bounds"]) / scale, color=COL[f"SDDP-{mode}"], label=f"SDDP-{mode}: lower bound")
        sim = np.asarray(lg["sim_values"]) / scale
        w = max(20, len(sim) // 15)
        if len(sim) >= w:
            ax.plot(it[w - 1:], np.convolve(sim, np.ones(w) / w, "valid"), color=COL[f"SDDP-{mode}"], lw=0.8,
                    alpha=0.6, label=f"SDDP-{mode}: forward pass ({w}-it. mean)")
    if dp_value is not None:
        ax.axhline(dp_value, color=COL["DP-informed"], ls="--", lw=1, label="DP-informed optimum (model)")
    ax.set_xlabel("SDDP iteration")
    ax.set_ylabel("Objective (own model)" + unit)
    b = [json.loads((d / f"sddp_{m}_log.json").read_text())["bound"] / scale for m in ("informed", "independent")
         if (d / f"sddp_{m}_log.json").exists()]
    if b:
        ax.set_ylim(min(b) - 0.15 * abs(min(b)), max(b) + 0.25 * abs(max(b)))
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="lower center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.27, 1, 1))
    fig.savefig(FIG / fname)
    plt.close(fig)


# ------------------------------------------------------------------ B: cost by method

def fig_B_costs():
    c = cfg("B")
    methods = ["SDDP-informed", "SDDP-independent", "RL-informed", "RL-restricted", "Rule-curve"]   # Greedy: caption
    seeds = pd.read_csv(RES / "B" / "rl_seeds.csv") if (RES / "B" / "rl_seeds.csv").exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=False)
    for ax, metric, title in ((axes[0], "mean", "Mean total cost"), (axes[1], "cvar", "Upper-tail mean (worst 5%)")):
        w = 0.8 / len(c["persistence"])
        for j, p in enumerate(c["persistence"]):
            for i, m in enumerate(methods):
                x = per_path("B", p, m)
                if x is None:
                    continue
                v = x["total"].to_numpy()
                y = v.mean() if metric == "mean" else np.sort(v)[::-1][: int(np.ceil(0.05 * len(v) - 1e-9))].mean()
                ax.bar(i + (j - 0.5 * (len(c["persistence"]) - 1)) * w, y / 1e6, width=w * 0.92, color=COL[m],
                       alpha=1.0 if j == 0 else 0.45, edgecolor="white", linewidth=0.5)
                if m.startswith("RL-") and seeds is not None:
                    s = seeds[(seeds.p == pk(p)) & (seeds.method == m)]
                    col = "mean_total" if metric == "mean" else "cvar95_total"
                    xs = np.full(len(s), i + (j - 0.5 * (len(c["persistence"]) - 1)) * w)
                    ax.scatter(xs, s[col] / 1e6, s=8, color=INK, zorder=3, lw=0)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, fontsize=6.5, rotation=25, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", pad=1)
        ax.set_ylabel(f"{title}\n(millions of cost units)")
        ax.grid(axis="x", visible=False)
    labels = [("fitted persistence" if p == "fit" else f"P(stay)={p}") for p in c["persistence"]]
    from matplotlib.patches import Patch
    axes[0].legend([Patch(color=MUTED, alpha=a) for a in (1.0, 0.45)], labels, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "B_costs.pdf")
    plt.close(fig)


def fig_B_storage():
    """Mean total storage over all test paths, by regime share; and the regional split for SDDP/RL informed."""
    c = cfg("B")
    p = c["primary_persistence"]
    methods = ["SDDP-informed", "SDDP-independent", "RL-informed", "RL-restricted", "Rule-curve", "Greedy"]
    sc = load_scenarios(RES / "B" / pk(p) / "scenarios" / "test.npz")
    T = sc["z"].shape[1]
    dryfrac = (sc["z"] == 0).mean(axis=1)
    groups = [("paths with >= 2/3 of stages dry", dryfrac >= 2 / 3), ("paths with <= 1/3 dry", dryfrac <= 1 / 3)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, (ttl, sel) in zip(axes, groups):
        for m in methods:
            tr = get_traj("B", p, m)
            if tr is None:
                continue
            ax.plot(np.arange(1, T + 2), tr["storage_r"][sel].sum(axis=-1).mean(axis=0) / 1e3, STYLE.get(m, "-"),
                    color=COL[m], label=m)
        ax.set_title(f"{ttl} (n = {int(sel.sum())})", fontsize=8, loc="left", color=INK)
        ax.set_xlabel("Stage (month, 1 = January)")
    axes[0].set_ylabel("Mean total stored energy (GWmonth)")
    axes[0].legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "B_storage.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ Experiment C: head effect

HEAD_STYLE = {"SDDP-const": ("#184f95", "-", "s", "SDDP, constant efficiency"),
              "SDDP-const-tuned": ("#2a78d6", "--", "o", "SDDP, tuned constant"),
              "SDDP-envelope": ("#5b9be6", "-.", "^", "SDDP, tuned envelope"),
              "SDDP-head": ("#104281", ":", "D", "SDDP, actual head each month"),
              "SAC": (COL["RL-informed"], "-", "o", "SAC")}


def fig_C_head():
    """Gap to the true optimum against the strength of the head effect. One hue for the SDDP variants, told apart by
    line style and marker; SAC: mean and range of the training seeds."""
    s = pd.read_csv(RES / "C" / "summary.csv")
    sd = pd.read_csv(RES / "C" / "sac_seeds.csv")
    ps = cfg("C")["persistence"]
    fig, axes = plt.subplots(1, len(ps), figsize=(7.0, 2.9), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, p in zip(axes, ps):
        for m, (c, ls, mk, lab) in HEAD_STYLE.items():
            d = s[(s.p == p) & (s.method == m)].sort_values("a")
            if d.empty:
                continue
            ax.plot(100 * d.a, d.gap_pct, color=c, ls=ls, marker=mk, ms=4, label=lab, zorder=3 if m == "SAC" else 2)
        r = sd[sd.p == p].groupby("a").gap_pct.agg(["min", "max"])
        ax.fill_between(100 * r.index, r["min"], r["max"], color=COL["RL-informed"], alpha=0.2, lw=0)
        ax.axhline(0, color=COL["DP-informed"], ls="--", lw=1)
        ax.set_title(f"$P(\\mathrm{{stay}})={p}$", fontsize=8.5, loc="left", color=INK)
        ax.set_xlabel("Head effect: efficiency from $1-a$ (empty)\nto $1+a$ (full), $a$ in %")
        ax.set_xticks([100 * a for a in cfg("C")["amplitude"]])
    axes[0].set_ylabel("Mean total cost,\n% above DP optimum")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(FIG / "C_head.pdf")
    plt.close(fig)


def fig_convergence():
    """Validation gap against training time (log-log), SDDP-informed vs SAC (RL-informed). SDDP: the policy after
    each checkpoint iteration count and the lower bound's distance below the DP optimum (A) or the best lower bound
    found by any run, SDDP or BL-SDDP (B).
    SAC: each seed (thin) and the seed median (thick), from step 500 (points before the first logged validation
    come from scripts/convergence.py sac-early). SDDP's time includes Julia's one-off compilation (about 4 s); the
    faint dotted line is the same policy curve without it. Gaps below 0.01% are drawn at 0.01. In B the reference is
    SDDP's own final policy, so the curve stops before the first checkpoint at or below it."""
    d = pd.read_csv(RES / "convergence" / "curves.csv")
    panels = [("A", "p085", "A, $P(\\mathrm{stay})=0.85$"), ("A", "p095", "A, $P(\\mathrm{stay})=0.95$"),
              ("B", "pfit", "B, fitted persistence"), ("B", "p050", "B, $P(\\mathrm{stay})=0.5$")]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.5), sharey=True)
    lo = 0.01
    for ax, (exp, p, title) in zip(axes, panels):
        e = d[(d.exp == exp) & (d.p == p)]
        s = e[e.method == "SDDP-informed"].sort_values("budget")
        sb = s                                  # the bound curve runs to the end of the budget
        if exp == "B":   # the reference is SDDP's own final policy: stop before the first checkpoint at or below it
            nonpos = np.flatnonzero(s.gap_pct.to_numpy() <= 0)
            s = s.iloc[:nonpos[0]] if len(nonpos) else s
        ax.plot(s.train_seconds + s.compile_seconds, np.maximum(s.gap_pct, lo), color=COL["SDDP-informed"],
                marker="o", ms=2.5, label=f"SDDP-informed: policy (incl. ~{d.compile_seconds.max():.0f} s compile)")
        ax.plot(s.train_seconds, np.maximum(s.gap_pct, lo), color=COL["SDDP-informed"], ls=":", lw=0.9, alpha=0.5,
                label="SDDP-informed: policy, excl. compile")
        ax.plot(sb.train_seconds + sb.compile_seconds, np.maximum(-sb.bound_gap_pct, lo), color=COL["SDDP-informed"],
                ls="--", lw=1, label="SDDP-informed: bound, % below ref.")
        r = e[e.method == "RL-informed"]
        for _, rs in r.groupby("seed"):
            rs = rs.sort_values("budget")
            ax.plot(rs.train_seconds, np.maximum(rs.gap_pct, lo), color=COL["RL-informed"], lw=0.6, alpha=0.45)
        med = r.groupby("budget")[["train_seconds", "gap_pct"]].median().sort_index()
        ax.plot(med.train_seconds, np.maximum(med.gap_pct, lo), color=COL["RL-informed"], marker="o", ms=2.5,
                label="SAC (RL-informed): seed median")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.007, 150)
        ax.set_xlim(0.05, 1000)
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.set_xlabel("Training time, s")
    axes[0].set_ylabel("% above reference (validation)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(FIG / "convergence.pdf")
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["A", "B"] + (["C"] if (RES / "C" / "summary.csv").exists() else []) + \
        (["conv"] if (RES / "convergence" / "curves.csv").exists() else [])
    if "conv" in which:
        fig_convergence()
    if "A" in which:
        fig_A_persistence()
        pa = cfg("A")["primary_persistence"]
        fig_drought("A", pa, ["DP-informed", "SDDP-independent", "RL-informed", "RL-restricted", "Rule-curve",
                              "Greedy"], "A_drought_path.pdf")
        J = json.loads((RES / "A" / pk(pa) / "dp_grid.json").read_text())[0]["J_informed"]
        fig_learning("A", pa, "A_learning.pdf", dp_value=J)
        fig_A_tabq()
    if "B" in which:
        pb = cfg("B")["primary_persistence"]
        fig_B_costs()
        fig_B_storage()
        fig_drought("B", pb, ["SDDP-informed", "SDDP-independent", "RL-informed", "RL-restricted", "Rule-curve",
                              "Greedy"], "B_drought_path.pdf")
        fig_learning("B", pb, "B_learning.pdf", scale=1e6, unit=", millions")
    if "C" in which:
        fig_C_head()
    print("figures:", sorted(f.name for f in FIG.glob("*.pdf")))
