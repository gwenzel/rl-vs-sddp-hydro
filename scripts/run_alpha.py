"""SAC entropy-coefficient (alpha) sweep on Experiment A (configs/expAlpha.json).

  python scripts/run_alpha.py train   [--workers 9]   SAC runs with alpha fixed, one per (p, variant, alpha, seed)
  python scripts/run_alpha.py collect [--workers 9]   score every run on A's test set
                                       -> results/alpha/{seeds,summary,paired,curves}.csv, summary.md
  python scripts/run_alpha.py figure                   figures/alpha_sweep.pdf
  python scripts/run_alpha.py smoke                    two short runs and a collect under $RLSDDP_WORK/alpha_smoke

Each run is one of A's final runs (same scenario sets, (lam, lr) from results/A/<p>/rl_selection.json, steps, reward
scale, seed) with SB3's ent_coef fixed instead of "auto". The baseline (alpha = "auto") is A's reported final runs with
the same seeds, already scored on test in results/A/<p>/methods/RL-<variant>_seed<s>.parquet. Gaps are test-set mean
total cost relative to DP-informed on the same paths. Needs run.py's scenarios, dp, rl-final and rl-eval for A.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run import WORK, load_case, load_cfg, pkey, rdir, reward_scale  # noqa: E402
from rlsddp.evaluate import cvar_upper, paired_ci  # noqa: E402

CFG = json.loads((ROOT / "configs" / "expAlpha.json").read_text())
CFGA = load_cfg("A")
RES = ROOT / "results" / "alpha"
FIG = ROOT / "figures"
SMOKE = False


def work() -> Path:
    return WORK / ("alpha_smoke" if SMOKE else "alpha")


def res() -> Path:
    return work() / "results" if SMOKE else RES


def grid():
    g = CFG["smoke"] if SMOKE else CFG
    ps = CFG["persistence"][:1] if SMOKE else CFG["persistence"]
    vs = CFG["variants"][:1] if SMOKE else CFG["variants"]
    return ps, vs, g["ent_coef"], g["seeds"]


def run_dir(p, v, a, s) -> Path:
    return work() / pkey(p) / v / f"a{a:g}_seed{s}"


def chosen(p, v) -> dict:
    return json.loads((rdir("A", p) / "rl_selection.json").read_text())[v]["chosen"]


def job_train(j):
    p, v, a, s, smoke = j
    global SMOKE
    SMOKE = smoke
    from rlsddp.rl import train_sac
    out = run_dir(p, v, a, s)
    if (out / "meta.json").exists():
        return j, "skipped", 0.0
    sysA, _, sc = load_case("A", p)
    c = chosen(p, v)
    steps, every = (CFG["smoke"]["steps"], CFG["smoke"]["eval_every"]) if smoke else \
        (int(CFGA["rl"]["steps"]), int(CFGA["rl"]["eval_every"]))
    t0 = time.perf_counter()
    m = train_sac(sysA, sc["train"], sc["val"], v == "informed", c["lam"], c["lr"], steps, s, out, every,
                  reward_scale("A", p, CFGA), hp=dict(ent_coef=float(a)))
    return j, f"best val {m['best_val']:.6g} at {m['best_step']}", time.perf_counter() - t0


def job_score(j):
    """Test-set per-path totals of one run (a fixed-alpha run, or an A final run when a == 'auto')."""
    p, v, a, s, smoke = j
    global SMOKE
    SMOKE = smoke
    from rlsddp.rl import ent_coef_value, evaluate_sac, load_sac
    sysA, _, sc = load_case("A", p)
    if a == "auto":
        d = WORK / "A" / pkey(p) / "rl" / v / f"final_seed{s}"
        model, _, meta = load_sac(d, sysA)
        pp = pd.read_parquet(rdir("A", p) / "methods" / f"RL-{v}_seed{s}.parquet")
    else:
        d = run_dir(p, v, a, s)
        model, obs_fn, meta = load_sac(d, sysA)
        ev, _, _ = evaluate_sac(model, sysA, sc["test"], obs_fn, meta["lam"], v == "informed")
        pp = ev["per_path"]
    info = dict(p=pkey(p), variant=v, alpha=str(a), seed=s, lam=meta["lam"], lr=meta["lr"],
                best_val=meta["best_val"], best_step=meta["best_step"], alpha_at_best=ent_coef_value(model),
                train_seconds=meta["train_seconds"], mean_track=float(pp["track_mean"].mean()),
                mean_unserved=float(pp["unserved"].mean()), failures=int(pp["failures"].sum()))
    curve = [dict(p=pkey(p), variant=v, alpha=str(a), seed=s, **{k: c[k] for k in ("step", "val_mean_total")},
                  alpha_now=c.get("alpha")) for c in meta["curve"]]
    return info, pp["path"].to_numpy(), pp["total"].to_numpy(), curve


def pool(workers):
    return cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))


def cmd_train(workers):
    ps, vs, alphas, seeds = grid()
    jobs = [(p, v, a, s, SMOKE) for p in ps for v in vs for a in alphas for s in seeds]
    todo = [j for j in jobs if not (run_dir(*j[:4]) / "meta.json").exists()]
    print(f"{len(jobs)} runs, {len(todo)} to train, {workers} workers", flush=True)
    with pool(workers) as ex:
        for k, (j, msg, secs) in enumerate(ex.map(job_train, todo)):
            print(f"{k + 1}/{len(todo)} {pkey(j[0])} {j[1]:10s} alpha {j[2]:<6g} seed {j[3]}: {msg}, {secs:.0f} s",
                  flush=True)


def cmd_collect(workers):
    ps, vs, alphas, seeds = grid()
    jobs = [(p, v, a, s, SMOKE) for p in ps for v in vs for a in ["auto"] + list(alphas) for s in seeds]
    with pool(workers) as ex:
        out = list(ex.map(job_score, jobs))
    seed_rows, curves, per = [], [], {}
    dp = {p: pd.read_parquet(rdir("A", p) / "methods" / "DP-informed.parquet") for p in ps}
    for (p, v, a, s, _), (info, path, tot, cv) in zip(jobs, out):
        assert (path == dp[p]["path"].to_numpy()).all(), "test paths differ from DP-informed's"
        ref = dp[p]["total"].mean()
        seed_rows.append(dict(info, mean_total=float(tot.mean()), gap_pct=100 * float(tot.mean() / ref - 1),
                              cvar95_total=cvar_upper(tot)))
        curves += cv
        per.setdefault((p, v, str(a)), []).append(tot)
    sd = pd.DataFrame(seed_rows)
    rows, pairs = [], []
    for (p, v, a), runs in per.items():
        ref = dp[p]["total"].mean()
        avg = np.mean(runs, axis=0)                     # seed-averaged per-path cost, as in A's RL-<variant>
        g = sd[(sd.p == pkey(p)) & (sd.variant == v) & (sd.alpha == a)]
        rows.append(dict(p=pkey(p), variant=v, alpha=a, n_seeds=len(runs), gap_pct=100 * float(avg.mean() / ref - 1),
                         seed_gap_min=float(g.gap_pct.min()), seed_gap_max=float(g.gap_pct.max()),
                         cvar95_total=cvar_upper(avg), alpha_at_best=float(g.alpha_at_best.mean()),
                         best_step=float(g.best_step.mean()), mean_track=float(g.mean_track.mean()),
                         lam=float(g.lam.iloc[0]), lr=float(g.lr.iloc[0])))
        if a != "auto":                                 # fixed alpha minus learned alpha, same seeds and paths
            m, lo, hi = paired_ci(avg, np.mean(per[(p, v, "auto")], axis=0))
            pairs.append(dict(p=pkey(p), comparison=f"{v}: alpha {a} - auto", pct=100 * m / ref,
                              ci_lo=100 * lo / ref, ci_hi=100 * hi / ref))
    for p in ps:                                        # value of the regime signal to SAC at each alpha
        ref = dp[p]["total"].mean()
        for a in ["auto"] + [str(x) for x in alphas]:
            if all((p, v, a) in per for v in ("informed", "restricted")):
                m, lo, hi = paired_ci(np.mean(per[(p, "informed", a)], axis=0),
                                      np.mean(per[(p, "restricted", a)], axis=0))
                pairs.append(dict(p=pkey(p), comparison=f"alpha {a}: informed - restricted", pct=100 * m / ref,
                                  ci_lo=100 * lo / ref, ci_hi=100 * hi / ref))
    r = res()
    r.mkdir(parents=True, exist_ok=True)
    summ, pr = pd.DataFrame(rows), pd.DataFrame(pairs)
    sd.to_csv(r / "seeds.csv", index=False)
    summ.to_csv(r / "summary.csv", index=False)
    pr.to_csv(r / "paired.csv", index=False)
    pd.DataFrame(curves).to_csv(r / "curves.csv", index=False)
    pd.set_option("display.width", 200)
    with open(r / "summary.md", "w") as fh:
        fh.write("# SAC entropy-coefficient sweep (Experiment A, test set)\n\n"
                 "Gap: seed-averaged per-path cost relative to DP-informed, %. alpha = auto is A's reported runs "
                 f"(same seeds {seeds}, same (lam, lr)). alpha_at_best: alpha at the validation-best checkpoint.\n\n"
                 f"```\n{summ.round(4).to_string(index=False)}\n```\n\n"
                 "## Paired differences (bootstrap 95% CI over test paths, % of DP-informed)\n\n"
                 f"```\n{pr.round(3).to_string(index=False)}\n```\n\n"
                 f"## Seeds\n\n```\n{sd.round(4).to_string(index=False)}\n```\n")
    print((r / "summary.md").read_text())


def cmd_figure(_):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures import COL, INK, MUTED  # noqa: F401  (also applies the report's rcParams)
    r = res()
    summ = pd.read_csv(r / "summary.csv", dtype={"alpha": str})
    ps = sorted(summ.p.unique())
    fig, axes = plt.subplots(1, len(ps), figsize=(3.3 * len(ps), 2.9), sharey=True, squeeze=False)
    x0 = 3e-4                                            # where alpha = 0 is drawn on the log axis
    for ax, p in zip(axes[0], ps):
        for v in ("informed", "restricted"):
            g = summ[(summ.p == p) & (summ.variant == v)]
            fx = g[g.alpha != "auto"].assign(a=lambda d: d.alpha.astype(float)).sort_values("a")
            if fx.empty:
                continue
            x = np.where(fx.a > 0, fx.a, x0)
            c = COL[f"RL-{v}"]
            ax.plot(x, fx.gap_pct, color=c, marker="o", ms=3, label=f"RL-{v}, fixed $\\beta$")
            ax.fill_between(x, fx.seed_gap_min, fx.seed_gap_max, color=c, alpha=0.18, lw=0)
            au = g[g.alpha == "auto"].iloc[0]
            ax.errorbar([au.alpha_at_best], [au.gap_pct], yerr=[[au.gap_pct - au.seed_gap_min],
                        [au.seed_gap_max - au.gap_pct]], color=c, marker="*", ms=8, mec="white", mew=0.5, ls="none",
                        capsize=2, label=f"RL-{v}, learned $\\beta$")
        ax.set_xscale("log")
        ax.axvline(x0 * 1.9, color=MUTED, lw=0.5, ls=":")
        ticks = [x0, 1e-3, 1e-2, 1e-1]
        ax.set_xticks(ticks, ["0", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$"])
        ax.set_xlabel(r"SAC temperature $\beta$ (entropy coefficient)")
        ax.set_title(f"persistence {int(p[1:]) / 100:g}", fontsize=8.5)
    axes[0, 0].set_ylabel("test gap to DP-informed (%)")
    h, lab = axes[0, -1].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    FIG.mkdir(exist_ok=True)
    name = "alpha_sweep_smoke.pdf" if SMOKE else "alpha_sweep.pdf"
    fig.savefig((r if SMOKE else FIG) / name)
    print(f"wrote {(r if SMOKE else FIG) / name}")


def cmd_smoke(workers):
    cmd_train(workers)
    cmd_collect(workers)
    cmd_figure(workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "collect", "figure", "smoke"])
    ap.add_argument("--workers", type=int, default=9)
    x = ap.parse_args()
    SMOKE = x.cmd == "smoke"
    t0 = time.perf_counter()
    {"train": cmd_train, "collect": cmd_collect, "figure": cmd_figure, "smoke": cmd_smoke}[x.cmd](x.workers)
    res().mkdir(parents=True, exist_ok=True)
    with open(res() / "run_log.jsonl", "a") as fh:
        fh.write(json.dumps(dict(cmd=x.cmd, seconds=time.perf_counter() - t0, finished=time.ctime())) + "\n")
