"""Batch Learning SDDP (Ávila, Papavasiliou and Löhndorf, 2024) against plain SDDP.jl in Experiments A and B.

  python scripts/bl_sddp.py run        julia/bl_sddp.jl for every case, schedule and seed (SDDP-informed model)
  python scripts/bl_sddp.py collect    results/bl_sddp/{runs,time_to_gap}.csv and figures/bl_sddp.pdf

Same model, inputs, checkpoints and validation paths as scripts/convergence.py (the SDDP-informed convergence runs);
period 0 is plain SDDP.jl (seed 1 reproduces those runs). BL-SDDP adds full-batch experience replay of all stored
trial trajectories: every `period` iterations ("every") or after period, 2 period, 4 period, ... ("doubling").
"period 100, every" is the paper's spacing (5 iterations of 20 forward samples = 100 trial trajectories).
All runs are single-threaded, run 6 at a time, with Julia's compilation measured separately. In A, gaps are
against the DP optimum (bound) and DP-informed on the same validation paths (policy), from
results/convergence/references.json. In B, which has no DP, they are against the best lower bound and the lowest
validation cost found by any run here (see cmd_collect).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from convergence import CHECKPOINTS, score_dispatch  # noqa: E402
from run import WORK, load_case, load_cfg, pkey, sddp_input  # noqa: E402

OUT = ROOT / "results" / "bl_sddp"
FIG = ROOT / "figures" / "bl_sddp.pdf"
SEEDS = [1, 2, 3]
# (label, period, schedule); period 0 = plain SDDP.jl
VARIANTS = [("SDDP", 0, "every"), ("BL every 100", 100, "every"), ("BL every 20", 20, "every"),
            ("BL doubling 10", 10, "doubling")]
BUDGET = {"A": 20.0, "B": 400.0}      # training seconds; plain SDDP.jl's full run takes 19 s (A) and 390 s (B)
GAPS = {"A": [1.0, 0.1, 0.01], "B": [5.0, 2.0, 1.0, 0.5, 0.1]}


def run_dir(exp, p, label, seed) -> Path:
    return WORK / "bl_sddp" / exp / pkey(p) / f"{label.replace(' ', '_')}_s{seed}"


def cmd_run(workers: int, only: str | None) -> None:
    jobs = []
    for exp in ("A", "B"):
        if only and exp != only:
            continue
        cfg = load_cfg(exp)
        for p in cfg["persistence"]:
            s, pr, sc = load_case(exp, p)
            base = sddp_input(s, pr, "informed", cfg, sc["val"])
            base["scenarios"] = dict(val=base["scenarios"]["test"])      # sddp_input names its set "test"
            base["checkpoints"] = CHECKPOINTS[exp]
            for label, period, schedule in VARIANTS:
                for seed in SEEDS:
                    w = run_dir(exp, p, label, seed)
                    w.mkdir(parents=True, exist_ok=True)
                    inp = dict(base, seed=seed, period=period, schedule=schedule, time_budget=BUDGET[exp])
                    (w / "in.json").write_text(json.dumps(inp))
                    cmd = ["julia", "--project=julia", "julia/bl_sddp.jl", str(w / "in.json"), str(w / "out.json")]
                    jobs.append((exp, p, label, seed, cmd, w / "log.txt"))
    # B first: its runs are the long ones
    jobs.sort(key=lambda j: j[0] != "B")

    def run(job):
        exp, p, label, seed, cmd, logf = job
        t0 = time.perf_counter()
        with open(logf, "w") as fh:
            r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        return job, r.returncode, time.perf_counter() - t0

    with cf.ThreadPoolExecutor(workers) as ex:
        for (exp, p, label, seed, _, logf), rc, secs in ex.map(run, jobs):
            last = logf.read_text().strip().splitlines()[-1] if logf.exists() else ""
            print(f"{exp} {pkey(p)} {label} s{seed}: exit {rc}, {secs:.0f} s; {last}", flush=True)


def cmd_collect() -> None:
    refs = json.loads((ROOT / "results" / "convergence" / "references.json").read_text())["references"]
    rows, trace = [], []
    for exp in ("A", "B"):
        cfg = load_cfg(exp)
        for p in cfg["persistence"]:
            s, pr, sc = load_case(exp, p)
            ref = refs[f"{exp}_{pkey(p)}"]
            for label, period, schedule in VARIANTS:
                for seed in SEEDS:
                    out = json.loads((run_dir(exp, p, label, seed) / "out.json").read_text())
                    for it, secs, bound in out["trace"]:
                        trace.append(dict(exp=exp, p=pkey(p), method=label, seed=seed, iteration=it,
                                          train_seconds=secs, bound=bound))
                    for c in out["checkpoints"]:
                        sm = c["sim_val"]
                        X = np.fromfile(sm["file"], dtype=np.float64).reshape(sm["shape"])
                        m, feas = score_dispatch(s, sc["val"], X)
                        rows.append(dict(exp=exp, p=pkey(p), method=label, period=period, schedule=schedule,
                                         seed=seed, iteration=c["iteration"], train_seconds=c["train_seconds"],
                                         bound=c["bound"], val_mean=m, feasible=feas, replays=c["replays"],
                                         replay_seconds=c["replay_seconds"], replayed_points=c["replayed_points"],
                                         lp_solves=c["lp_solves"], compile_seconds=out["compile_seconds"],
                                         ref=ref["ref"], ref_bound=ref["ref_bound"]))
    df = pd.DataFrame(rows)
    tr = pd.DataFrame(trace)
    # B has no DP. BL-SDDP's bounds end 0.3-0.4% above SDDP's final 1,500-iteration bound (convergence.py's
    # reference), so that bound had not converged. B's references are therefore the best found by any run here:
    # the highest lower bound (every cut is valid, so it is still a lower bound on the optimum) and the lowest
    # validation cost among the checkpointed policies.
    for (e, p), d in df[df.exp == "B"].groupby(["exp", "p"]):
        df.loc[d.index, "ref_bound"] = tr[(tr.exp == e) & (tr.p == p)].bound.max()
        df.loc[d.index, "ref"] = d.val_mean.min()
    df["gap_pct"] = 100 * (df.val_mean / df.ref - 1)
    df["bound_gap_pct"] = 100 * (1 - df.bound / df.ref_bound)      # how far the bound lies below the reference
    rb = {(e, p): float(d.ref_bound.iloc[0]) for (e, p), d in df.groupby(["exp", "p"])}
    tr["bound_gap_pct"] = [100 * (1 - b / rb[(e, p)]) for e, p, b in zip(tr.exp, tr.p, tr.bound)]
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "runs.csv", index=False)
    tr.to_csv(OUT / "bound_trace.csv", index=False)

    # time to first reach each gap: bound (per-iteration trace) and policy (checkpoints); median over seeds
    tt = []
    for (exp, p, method), d in df.groupby(["exp", "p", "method"], sort=False):
        t = tr[(tr.exp == exp) & (tr.p == p) & (tr.method == method)]
        for g in GAPS[exp]:
            row = dict(exp=exp, p=p, method=method, gap=g)
            for kind, src, col in (("bound", t, "bound_gap_pct"), ("policy", d, "gap_pct")):
                times, its = [], []
                for _, ds in src.groupby("seed"):
                    h = ds.sort_values("iteration")
                    h = h[h[col] <= g]
                    if len(h):
                        times.append(h.train_seconds.iloc[0])
                        its.append(h.iteration.iloc[0])
                row[f"{kind}_seeds"] = len(times)
                row[f"{kind}_seconds"] = float(np.median(times)) if len(times) == len(SEEDS) else np.nan
                row[f"{kind}_iterations"] = float(np.median(its)) if len(its) == len(SEEDS) else np.nan
            tt.append(row)
        last = d.sort_values("iteration").groupby("seed").tail(1)
        tt.append(dict(exp=exp, p=p, method=method, gap=np.nan, final_seconds=float(last.train_seconds.median()),
                       final_iterations=float(last.iteration.median()), final_bound_gap=float(last.bound_gap_pct.median()),
                       final_policy_gap=float(last.gap_pct.median()),
                       final_replay_share=float((last.replay_seconds / last.train_seconds).median())))
    tdf = pd.DataFrame(tt)
    tdf.to_csv(OUT / "time_to_gap.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500):
        print(tdf.to_string(index=False))
    figure(df, tr)


def figure(df: pd.DataFrame, tr: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases = [(e, p) for e, p in dict.fromkeys(zip(df.exp, df.p))]
    colors = dict(zip([v[0] for v in VARIANTS], ["#1f77b4", "#d62728", "#ff7f0e", "#2ca02c"]))
    fig, axes = plt.subplots(2, len(cases), figsize=(2.6 * len(cases), 5.0), sharey="row", squeeze=False)
    floor = 1e-3
    for j, (e, p) in enumerate(cases):
        for label in colors:
            t = tr[(tr.exp == e) & (tr.p == p) & (tr.method == label)]
            for k, (_, ds) in enumerate(t.groupby("seed")):
                ds = ds.sort_values("train_seconds")
                axes[0, j].plot(ds.train_seconds, np.maximum(ds.bound_gap_pct, floor), color=colors[label], lw=0.9,
                                alpha=0.8, label=label if k == 0 else None)
            d = df[(df.exp == e) & (df.p == p) & (df.method == label)]
            for k, (_, ds) in enumerate(d.groupby("seed")):
                ds = ds.sort_values("train_seconds")
                axes[1, j].plot(ds.train_seconds, np.maximum(ds.gap_pct, floor), color=colors[label], lw=0.9,
                                marker=".", ms=3, alpha=0.8)
        for i in range(2):
            axes[i, j].set_xscale("log")
            axes[i, j].set_yscale("log")
            axes[i, j].grid(alpha=0.3, which="both", lw=0.4)
        axes[0, j].set_title(f"{e}, {p}", fontsize=9)
        axes[1, j].set_xlabel("training time (s)", fontsize=8)
    axes[0, 0].set_ylabel("bound below reference (%)", fontsize=8)
    axes[1, 0].set_ylabel("validation gap (%)", fontsize=8)
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)
    print("wrote", FIG)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "collect"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", choices=["A", "B"])
    a = ap.parse_args()
    cmd_run(a.workers, a.only) if a.cmd == "run" else cmd_collect()
