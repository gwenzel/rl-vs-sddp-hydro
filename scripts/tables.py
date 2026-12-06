"""LaTeX tables (report/tables/*.tex) and report numbers (report/tables/numbers.tex) from saved results only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

ORDER = ["DP-informed", "DP-belief", "DP-independent", "SDDP-informed", "SDDP-independent", "RL-informed",
         "RL-restricted", "QL-informed", "QL-restricted", "Rule-curve", "Greedy"]
INFO = {"QL-informed": "$v,i,z$", "QL-restricted": "$v,i$", "DP-informed": "$v,i,z$", "DP-belief": "$v,i_{1:t}$", "DP-independent": "$v,i$", "SDDP-informed": "$v,i,z$",
        "SDDP-independent": "$v,i$", "RL-informed": "$v,i,z$", "RL-restricted": "$v,i$", "Rule-curve": "$v,i$",
        "Greedy": "$v,i$"}


def cfg(exp):
    return json.loads((ROOT / "configs" / f"exp{exp}.json").read_text())


def pk(p):
    return "pfit" if p == "fit" else f"p{int(round(float(p) * 100)):03d}"


def fmt(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:,.{d}f}"


def results_table(exp, p, scale=1.0, d=2, unit=""):
    s = pd.read_csv(RES / exp / "summary.csv")
    s = s[s.p == pk(p)].set_index("method")
    pr = pd.read_csv(RES / exp / "paired.csv")
    seeds = pd.read_csv(RES / exp / "rl_seeds.csv") if (RES / exp / "rl_seeds.csv").exists() else pd.DataFrame()
    ref = "DP-informed" if "DP-informed" in s.index else "SDDP-informed"
    lines = []
    for m in ORDER:
        if m not in s.index:
            continue
        r = s.loc[m]
        q = pr[(pr.p == pk(p)) & (pr.a == m) & (pr.b == ref)]
        q2 = pr[(pr.p == pk(p)) & (pr.a == ref) & (pr.b == m)]
        if m == ref:
            diff = "0 (ref.)"
        elif len(q):
            q = q.iloc[0]
            diff = f"{fmt(q.mean_diff / scale, d)} [{fmt(q.ci_lo / scale, d)}, {fmt(q.ci_hi / scale, d)}]"
        elif len(q2):
            q2 = q2.iloc[0]
            diff = f"{fmt(-q2.mean_diff / scale, d)} [{fmt(-q2.ci_hi / scale, d)}, {fmt(-q2.ci_lo / scale, d)}]"
        else:
            b = s.loc[m, "mean_total"] - s.loc[ref, "mean_total"]
            diff = f"{fmt(b / scale, d)}"
        seedtxt = ""
        if m.startswith(("RL-", "QL-")) and len(seeds):
            sv = seeds[(seeds.p == pk(p)) & (seeds.method == m)]["mean_total"] / scale
            seedtxt = f" ({fmt(sv.min(), d)}--{fmt(sv.max(), d)})"
        lines.append(" & ".join([
            m, INFO[m], fmt(r.mean_total / scale, d) + seedtxt, fmt(r.mean_op / scale, d), fmt(r.mean_terminal / scale, d),
            diff, fmt(r.cvar95_total / scale, d), fmt(r.mean_unserved, 0 if exp == "B" else 2),
            fmt(100 * r.frac_any_unserved, 1)]) + r" \\")
    head = (r"\begin{tabular}{llrrrlrrr}" "\n" r"\toprule" "\n"
            r"Method & Obs. & Total$^{a}$ & Operating & Terminal & $\Delta$ vs " + ref.replace("-", "-") +
            r" [95\% CI]$^{b}$ & CVaR$_{95}$$^{c}$ & Unserved$^{d}$ & \% paths short \\" "\n" r"\midrule")
    tail = r"\bottomrule" "\n" r"\end{tabular}"
    return head + "\n" + "\n".join(lines) + "\n" + tail


def persistence_table():
    s = pd.read_csv(RES / "A" / "summary.csv")
    ms = ["DP-informed", "DP-belief", "SDDP-informed", "SDDP-independent", "RL-informed", "RL-restricted",
          "QL-informed", "QL-restricted", "Rule-curve", "Greedy"]
    ps = cfg("A")["persistence"]
    lines = []
    for m in ms:
        row = [m]
        for p in ps:
            r = s[(s.p == pk(p)) & (s.method == m)]
            row.append(f"{fmt(r.mean_total.iloc[0])} / {fmt(r.cvar95_total.iloc[0], 1)}" if len(r) else "--")
        lines.append(" & ".join(row) + r" \\")
    head = (r"\begin{tabular}{l" + "r" * len(ps) + "}\n\\toprule\nMethod & " +
            " & ".join(f"$p={p}$" for p in ps) + r" \\" "\n" r"\midrule")
    return head + "\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}"


def voi_table():
    """Value of the signal: paired differences that isolate information (A, all p; B, all p)."""
    rows = []
    for exp in ("A", "B"):
        if not (RES / exp / "paired.csv").exists():
            continue
        pr = pd.read_csv(RES / exp / "paired.csv")
        sc = 1.0 if exp == "A" else 1e6
        for p in cfg(exp)["persistence"]:
            for a, b, what in (("RL-restricted", "RL-informed", "RL: restricted $-$ informed"),
                               ("SDDP-independent", "SDDP-informed", "SDDP: independent $-$ informed"),
                               ("DP-belief", "DP-informed", "DP: belief $-$ informed"),
                               ("QL-restricted", "QL-informed", "Q-learning: restricted $-$ informed"),
                               ("RL-informed", "SDDP-informed", "RL-informed $-$ SDDP-informed")):
                q = pr[(pr.p == pk(p)) & (((pr.a == a) & (pr.b == b)) | ((pr.a == b) & (pr.b == a)))]
                if not len(q):
                    continue
                q = q.iloc[0]
                sign = 1 if q.a == a else -1
                m, lo, hi = sign * q.mean_diff, *(sorted([sign * q.ci_lo, sign * q.ci_hi]))
                ref = pd.read_csv(RES / exp / "summary.csv")
                ref = ref[(ref.p == pk(p)) & (ref.method == b)].mean_total.iloc[0]
                rows.append(" & ".join([exp, ("fitted" if p == "fit" else str(p)), what,
                                        f"{fmt(m / sc, 3)} [{fmt(lo / sc, 3)}, {fmt(hi / sc, 3)}]",
                                        f"{100 * m / abs(ref):+.2f}\\%"]) + r" \\")
    head = (r"\begin{tabular}{llllr}" "\n" r"\toprule" "\n"
            r"Exp. & $P(\text{stay})$ & Difference (cost of less information / of RL) & Mean [95\% CI] & \% \\"
            "\n" r"\midrule")
    return head + "\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}"


def compute_table():
    rows = []
    for exp in ("A", "B"):
        if not (RES / exp / "summary.csv").exists():
            continue
        c = cfg(exp)
        for p in [c["primary_persistence"]]:
            d = RES / exp / pk(p)
            for mode in ("informed", "independent"):
                f = d / f"sddp_{mode}_log.json"
                if f.exists():
                    lg = json.loads(f.read_text())
                    gap = (lg["inmodel_mean"] - lg["bound"]) / abs(lg["bound"]) * 100
                    rows.append(" & ".join([exp, f"SDDP-{mode}", f"{lg['iterations']} it. ({lg['status'].replace('_', ' ')})",
                                            f"{lg['train_seconds']:.0f}", f"{gap:+.2f}\\% $\\pm$ {196 * lg['inmodel_se'] / abs(lg['bound']):.2f}",
                                            f"{1e3 * lg['test_sim_seconds'] / (c['scenarios']['test'] * c['system']['T']):.2f}"]) + r" \\")
            seeds = pd.read_csv(RES / exp / "rl_seeds.csv") if (RES / exp / "rl_seeds.csv").exists() else None
            for v in ("informed", "restricted"):
                f = d / "methods" / f"RL-{v}.json"
                if not f.exists():
                    continue
                js = json.loads(f.read_text())["seeds"]
                tr = np.mean([s["train_seconds"] for s in js])
                lp = np.mean([s["train_lp_seconds"] for s in js])
                dec = np.mean([s["decision_seconds"] / s["decisions"] for s in js]) * 1e3
                rows.append(" & ".join([exp, f"RL-{v}", f"{js[0]['steps']:,} steps $\\times$ {len(js)} seeds",
                                        f"{tr:.0f} (LP {lp:.0f})", "--", f"{dec:.2f}"]) + r" \\")
    head = (r"\begin{tabular}{lllrrr}" "\n" r"\toprule" "\n"
            r"Exp. & Method & Budget & Train s (per run) & In-model gap$^{e}$ & ms/decision \\" "\n" r"\midrule")
    return head + "\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}"


def dp_grid_table():
    lines = []
    for p in cfg("A")["persistence"]:
        rows = json.loads((RES / "A" / pk(p) / "dp_grid.json").read_text())
        g = [r for r in rows if "J_informed" in r]
        b = [r for r in rows if "J_belief" in r][0]
        lines.append(" & ".join([str(p)] + [f"{r['J_informed']:.4f}" for r in g] + [f"{b['J_belief']:.4f}"]) + r" \\")
        grids = [r["dv"] for r in g]
    head = (r"\begin{tabular}{l" + "r" * (len(grids) + 1) + "}\n\\toprule\n$P(\\text{stay})$ & " +
            " & ".join(f"$\\Delta v={x:g}$" for x in grids) + r" & belief DP \\" "\n" r"\midrule")
    return head + "\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}"


def tabq_table():
    """Experiment A: tabular Q-learning and SAC, % above DP-informed on the test set (paired 95% CI)."""
    pr = pd.read_csv(RES / "A" / "paired.csv")
    sm = pd.read_csv(RES / "A" / "summary.csv")
    ps = cfg("A")["persistence"]
    tq = cfg("A")["tabq"]
    full = tq["checkpoints"][-1] * 24
    rows = [("QL-informed", f"Q-learning, informed ({full / 1e6:.0f}M months)"),
            ("QL-restricted", f"Q-learning, restricted ({full / 1e6:.0f}M months)"),
            (None, "Best z-blind policy found (DP-independent, exact)"),
            ("QL-informed-80k", "Q-learning, informed (80k months)"),
            ("QL-restricted-80k", "Q-learning, restricted (80k months)"),
            ("RL-informed", "SAC, informed (80k months)"), ("RL-restricted", "SAC, restricted (80k months)")]
    lines = []
    for m, label in rows:
        cells = [label]
        for p in ps:
            if m is None:
                c = json.loads((RES / "A" / pk(p) / "tabq_curves.json").read_text())
                cells.append(f"{100 * (c['J_dp_independent_exact'] / c['J_dp'] - 1):+.2f}")
                continue
            q = pr[(pr.p == pk(p)) & (pr.a == m) & (pr.b == "DP-informed")].iloc[0]
            ref = sm[(sm.p == pk(p)) & (sm.method == "DP-informed")].mean_total.iloc[0]
            cells.append(f"{100 * q.mean_diff / ref:+.2f} [{100 * q.ci_lo / ref:.2f}, {100 * q.ci_hi / ref:.2f}]")
        lines.append(" & ".join(cells) + r" \\")
    lines.insert(3, r"\midrule")
    head = (r"\begin{tabular}{l" + "r" * len(ps) + "}\n\\toprule\nMethod (training data) & " +
            " & ".join(f"$p={p}$" for p in ps) + r" \\" "\n" r"\midrule")
    return head + "\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}"


def tabq_selection_table():
    lines = []
    for p in cfg("A")["persistence"]:
        c = json.loads((RES / "A" / pk(p) / "tabq_curves.json").read_text())
        for key, ch in c["chosen"].items():
            v, budget = (key.split("-")[0], "80k" if key.endswith("-80k") else "full")
            ep = cfg("A")["tabq"]["sac_budget_episodes"] if budget == "80k" else cfg("A")["tabq"]["checkpoints"][-1]
            cands = []
            for r in c["tune"]:
                if r["variant"] == v:
                    e = next(x for x in r["curve"] if x["episodes"] == ep)
                    cands.append(f"({r['power']:g}, {r['eps0']:g}): {e['val_mean']:.2f}")
            lines.append(" & ".join([str(p), v, budget, f"{ch['power']:g}", f"{ch['eps0']:g}", "; ".join(cands)])
                         + r" \\")
    head = (r"\begin{tabular}{lllrrl}" "\n" r"\toprule" "\n"
            r"$P(\text{stay})$ & Variant & Budget & $\omega$ & $\epsilon_0$ & candidates $(\omega, \epsilon_0)$: val. mean \\"
            "\n" r"\midrule")
    return head + "\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}"


def rl_selection_table():
    lines = []
    for exp in ("A", "B"):
        for p in cfg(exp)["persistence"]:
            f = RES / exp / pk(p) / "rl_selection.json"
            if not f.exists():
                continue
            sel = json.loads(f.read_text())
            for v in ("informed", "restricted"):
                c = sel[v]["chosen"]
                cands = ", ".join(f"{x['best_val']:.4g}" for x in sel[v]["candidates"])
                lines.append(" & ".join([exp, "fitted" if p == "fit" else str(p), v, f"{c['lam']:g}", f"{c['lr']:g}",
                                         f"{c['best_val']:.5g}", cands]) + r" \\")
    head = (r"\begin{tabular}{lllrrrl}" "\n" r"\toprule" "\n"
            r"Exp. & $P(\text{stay})$ & Variant & $\lambda$ & lr & best val. & all candidates (val.) \\" "\n" r"\midrule")
    return head + "\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}"


def head_table():
    """Experiment C: % above the DP optimum (test set), SAC with the seed range, and paired SAC minus best SDDP."""
    s, sd = pd.read_csv(RES / "C" / "summary.csv"), pd.read_csv(RES / "C" / "sac_seeds.csv")
    pr = pd.read_csv(RES / "C" / "paired.csv")
    ms = [("SAC", "SAC (5 seeds)"), ("SDDP-const", "SDDP, constant efficiency"),
          ("SDDP-const-tuned", "SDDP, tuned constant"), ("SDDP-envelope", "SDDP, tuned envelope"),
          ("SDDP-head", "SDDP, actual head each month")]
    out = []
    for p in sorted(s.p.unique()):
        As = sorted(s.a.unique())
        out.append(r"\multicolumn{%d}{l}{\emph{$P(\mathrm{stay})=%g$}} \\" % (len(As) + 1, p))
        for m, lab in ms:
            cells = [lab]
            for a in As:
                q = s[(s.p == p) & (s.a == a) & (s.method == m)]
                if not len(q):
                    cells.append("--")
                    continue
                c = f"{q.gap_pct.iloc[0]:.2f}".replace("-0.00", "0.00")
                if m == "SAC":
                    g = sd[(sd.p == p) & (sd.a == a)].gap_pct
                    c += f" ({g.min():.2f}--{g.max():.2f})"
                cells.append(c)
            out.append(" & ".join(cells) + r" \\")
        cells = [r"SAC $-$ SDDP, actual head [95\% CI]"]
        for a in As:
            q = pr[(pr.p == p) & (pr.a == a) & (pr.a_method == "SAC") & (pr.b_method == "SDDP-head")].iloc[0]
            cells.append(f"{q.diff_pct:+.2f} [{q.lo_pct:.2f}, {q.hi_pct:.2f}]")
        out.append(" & ".join(cells) + r" \\")
        out.append(r"\midrule")
    As = sorted(s.a.unique())
    head = (r"\begin{tabular}{l" + "r" * len(As) + "}\n\\toprule\nHead effect $a$ & " + " & ".join(f"{a:g}" for a in As) +
            r" \\" "\n" r"\midrule")
    return head + "\n" + "\n".join(out[:-1]) + "\n\\bottomrule\n\\end{tabular}"


def convergence_table():
    """Training time until the validation gap first falls to 5 / 2 / 1%, and the gap at the end of the budget.
    SDDP: one run (iterations in parentheses). SAC: median over the seeds that reach it (seeds reaching it, of 5)."""
    t = pd.read_csv(RES / "convergence" / "time_to_gap.csv")
    names = {("A", "p050"): "A, 0.5", ("A", "p070"): "A, 0.7", ("A", "p085"): "A, 0.85", ("A", "p095"): "A, 0.95",
             ("B", "pfit"): "B, fitted", ("B", "p050"): "B, 0.5"}
    gaps = [5.0, 2.0, 1.0]

    def secs(x):
        return f"{x:,.0f}" if x >= 10 else f"{x:.1f}" if x >= 1 else f"{x:.2f}"
    rows = []
    for (exp, p), d in t.groupby(["exp", "p"], sort=False):
        end = d[d.gap.isna()].iloc[0]
        sd, sc = [names[(exp, p)], "SDDP"], ["", "SAC"]
        for g in gaps:
            q = d[d.gap == g].iloc[0]
            sd.append(f"{secs(q.sddp_seconds)} ({int(q.sddp_iterations)})" if q.sddp_seconds == q.sddp_seconds
                      else "--")
            n = int(q.sac_seeds_reached)
            sc.append(f"{secs(q.sac_median_seconds)} ({n}/5)" if q.sac_median_seconds == q.sac_median_seconds
                      else f"-- ({n}/5)")
        sd.append(f"{secs(end.sddp_seconds)} s, " + ("reference" if exp == "B" else f"{end.sddp_final_gap:.2f}\\%"))
        sc.append(f"{secs(end.sac_median_seconds)} s, {end.sac_final_gap_median:.2f}\\% "
                  f"(best {end.sac_best_gap_median:.2f}\\%)")
        rows += [" & ".join(sd) + r" \\", " & ".join(sc) + r" \\", r"\addlinespace[2pt]"]
    head = ("\\begin{tabular}{llrrrl}\n\\toprule\n"
            "Case & Method & $\\le$5\\% & $\\le$2\\% & $\\le$1\\% & End of budget: time, gap \\\\\n\\midrule")
    return head + "\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}"


def alpha_table():
    """SAC temperature sweep on A (scripts/run_alpha.py): seed-averaged test gap to DP-informed, seed range, and the
    paired informed - restricted difference at each temperature."""
    summ = pd.read_csv(RES / "alpha" / "summary.csv", dtype={"alpha": str})
    pr = pd.read_csv(RES / "alpha" / "paired.csv")
    ps = sorted(summ.p.unique())
    order = sorted((a for a in summ.alpha.unique() if a != "auto"), key=float) + ["auto"]
    rows = []
    for a in order:
        cells = ["learned" if a == "auto" else f"{float(a):g}"]
        for p in ps:
            for v in ("informed", "restricted"):
                r = summ[(summ.p == p) & (summ.variant == v) & (summ.alpha == a)].iloc[0]
                cells.append(f"{r.gap_pct:.2f} ({r.seed_gap_min:.2f}--{r.seed_gap_max:.2f})")
            d = pr[(pr.p == p) & (pr.comparison == f"alpha {a}: informed - restricted")].iloc[0]
            cells.append(f"{d.pct:+.2f} [{d.ci_lo:+.2f}, {d.ci_hi:+.2f}]")
        rows.append(" & ".join(cells) + r" \\")
    rows.insert(-1, r"\midrule")
    head = (r"\begin{tabular}{l" + "lll" * len(ps) + "}\n\\toprule\n"
            + " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{$P(\text{{stay}})={int(p[1:]) / 100:g}$}}" for p in ps)
            + r" \\" + "\n" + "".join(rf"\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}" for k in range(len(ps))) + "\n"
            + r"$\beta$" + " & RL-informed & RL-restricted & informed $-$ restricted" * len(ps) + r" \\" + "\n\\midrule")
    return head + "\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}"


if __name__ == "__main__":
    out = {}
    if (RES / "convergence" / "time_to_gap.csv").exists():
        out["convergence"] = convergence_table()
    if (RES / "A" / "summary.csv").exists():
        out["A_main"] = results_table("A", cfg("A")["primary_persistence"])
        out["A_persistence"] = persistence_table()
        out["A_dpgrid"] = dp_grid_table()
    if (RES / "B" / "summary.csv").exists():
        for p in cfg("B")["persistence"]:
            out[f"B_main_{pk(p)}"] = results_table("B", p, scale=1e6, d=3)
    out["voi"] = voi_table()
    out["compute"] = compute_table()
    out["rlsel"] = rl_selection_table()
    if (RES / "A" / "p085" / "tabq_curves.json").exists():
        out["A_tabq"] = tabq_table()
        out["A_tabqsel"] = tabq_selection_table()
    if (RES / "C" / "summary.csv").exists():
        out["C_head"] = head_table()
    if (RES / "alpha" / "summary.csv").exists():
        out["A_alpha"] = alpha_table()
    for k, v in out.items():
        (OUT / f"{k}.tex").write_text(v + "\n")
    print("tables:", sorted(out))
