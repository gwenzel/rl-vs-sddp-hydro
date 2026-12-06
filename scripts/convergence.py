"""Convergence in training time: SDDP-informed versus SAC (RL-informed), Experiments A and B.

  python scripts/convergence.py sddp     SDDP.jl trained in chunks; validation-path policies at each checkpoint
  python scripts/convergence.py sac-time --exp A|B   one SAC run (primary persistence, seed 1, selected
                                         configuration) to re-time SAC; the logged runs shared the machine with an
                                         unrelated job, so their wall times are inflated (setup, Compute)
  python scripts/convergence.py sac-early   SAC's first eval_every steps again (every case, seed and selected
                                         configuration) with extra validation points before the first logged one
                                         (EARLY); results/convergence/sac_early.csv
  python scripts/convergence.py collect  results/convergence/{curves,time_to_gap}.csv

Both methods are scored the same way: the policy's mean total cost on the validation paths, from the common
evaluator. SDDP's dispatch is re-dispatched through the common stage LP exactly as in run.py's score_sddp. SAC's
curve is its logged validation curve (results/<exp>/<p>/rl_curves.json) plus the points before its first logged one
(sac-early); its training time excludes validation time and is multiplied by the experiment's re-timing factor
(sac-time), because the logged runs shared the machine. Run `sddp --workers 1` and `sac-time` alone on the machine
(other load inflates both clocks, by about 2x when these were first run); SDDP's points carry Julia's compile time (compile_seconds), which the figures add.
The reference in A is the informed DP on the same validation paths; in B, where no DP exists, it is SDDP-informed's
final (1,500-iteration) policy on the same validation paths. SDDP's bound is measured against the DP optimum (A) or
the best lower bound found by any run, SDDP or a separate batch-learning SDDP run, BL-SDDP (B; results/bl_sddp/bound_trace.csv keeps only the best bound;
the BL-SDDP code is not part of this repository),
because SDDP's own final bound had not converged.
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

from run import WORK, load_case, load_cfg, pkey, rdir, sddp_input  # noqa: E402
from rlsddp.dp import SingleGrid  # noqa: E402
from rlsddp.evaluate import evaluate, simulate  # noqa: E402
from rlsddp.policies import DPInformed  # noqa: E402
from rlsddp.stagelp import StageLP  # noqa: E402

OUT = ROOT / "results" / "convergence"
CHECKPOINTS = {"A": [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300],
               "B": [1, 2, 5, 10, 20, 50, 100, 200, 300, 500, 750, 1000, 1250, 1500]}
GAPS = [10.0, 5.0, 2.0, 1.0]
# Extra SAC validation points before the first logged one (eval_every: 5,000 steps in A, 10,000 in B). The run stops
# at eval_every, whose point must reproduce the logged one (same seed and configuration, single-threaded torch).
EARLY = {"A": [500, 1000, 2000, 2500, 3000, 4000], "B": [500, 1000, 2000, 3000, 5000, 7500]}


def cmd_sddp(workers: int) -> None:
    jobs = []
    for exp in ("A", "B"):
        cfg = load_cfg(exp)
        for p in cfg["persistence"]:
            s, pr, sc = load_case(exp, p)
            w = WORK / "convergence" / exp / pkey(p)
            w.mkdir(parents=True, exist_ok=True)
            inp = sddp_input(s, pr, "informed", cfg, sc["val"])
            inp["scenarios"] = dict(val=inp["scenarios"]["test"])      # sddp_input names its set "test"
            inp["checkpoints"] = CHECKPOINTS[exp]
            ip, op = w / "in.json", w / "out.json"
            ip.write_text(json.dumps(inp))
            jobs.append((exp, p, ["julia", "--project=julia", "julia/sddp_hydro.jl", "checkpoints", str(ip), str(op)],
                         w / "log.txt"))

    def run(job):
        exp, p, cmd, logf = job
        t0 = time.perf_counter()
        with open(logf, "w") as fh:
            r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        return job, r.returncode, time.perf_counter() - t0

    with cf.ThreadPoolExecutor(workers) as ex:
        for (exp, p, _, logf), rc, secs in ex.map(run, jobs):
            print(f"{exp} {pkey(p)}: exit {rc}, {secs:.0f} s; {logf.read_text().strip().splitlines()[-1]}")


def cmd_sac_time(exp: str) -> None:
    from rlsddp.rl import train_sac
    from run import reward_scale
    cfg = load_cfg(exp)
    p = cfg["primary_persistence"]
    s, pr, sc = load_case(exp, p)
    sel = json.loads((rdir(exp, p) / "rl_selection.json").read_text())["informed"]["chosen"]
    out = WORK / "convergence" / f"sac_time_{exp}"
    meta = train_sac(s, sc["train"], sc["val"], True, sel["lam"], sel["lr"], cfg["rl"]["steps"], 1, out,
                     cfg["rl"]["eval_every"], reward_scale(exp, p, cfg))
    OUT.mkdir(parents=True, exist_ok=True)
    keep = {k: meta[k] for k in ("lam", "lr", "steps", "seed", "best_val", "best_step", "wall_seconds", "eval_seconds",
                                 "train_seconds", "train_lp_seconds", "curve")}
    keep.update(exp=exp, p=pkey(p))
    (OUT / f"sac_timing_rerun_{exp}.json").write_text(json.dumps(keep, indent=1))
    print(f"SAC rerun: train {meta['train_seconds']:.0f} s, eval {meta['eval_seconds']:.0f} s, "
          f"best val {meta['best_val']:.4f} at {meta['best_step']}")


def _sac_early_job(job):
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from rlsddp.rl import train_sac
    from run import reward_scale
    exp, p, sd, sel = job
    cfg = load_cfg(exp)
    s, pr, sc = load_case(exp, p)
    every = int(cfg["rl"]["eval_every"])
    out = WORK / "convergence" / "sac_early" / f"{exp}_{pkey(p)}_seed{sd}"
    meta = train_sac(s, sc["train"], sc["val"], True, sel["lam"], sel["lr"], every, sd, out, every,
                     reward_scale(exp, p, cfg), eval_at=EARLY[exp])
    return [dict(exp=exp, p=pkey(p), seed=sd, step=c["step"], val_mean=c["val_mean_total"],
                 train_seconds_raw=c["train"]) for c in meta["curve"]]


def cmd_sac_early(workers: int) -> None:
    jobs = []
    for exp in ("A", "B"):
        cfg = load_cfg(exp)
        for p in cfg["persistence"]:
            sel = json.loads((rdir(exp, p) / "rl_selection.json").read_text())["informed"]["chosen"]
            jobs += [(exp, p, sd, sel) for sd in cfg["rl"]["seeds"]]
    rows = []
    with cf.ProcessPoolExecutor(workers) as ex:
        for job, r in zip(jobs, ex.map(_sac_early_job, jobs)):
            rows += r
            print(f"{job[0]} {pkey(job[1])} seed {job[2]}: {len(r)} points, last {r[-1]['val_mean']:.6g} at "
                  f"step {r[-1]['step']} ({r[-1]['train_seconds_raw']:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "sac_early.csv", index=False)


def score_dispatch(s, scen, X):
    """run.score_sddp's repair: SDDP's storage decisions, re-dispatched by the common stage LP (exact tracking)."""
    lp = StageLP(s, 1.5 * s.max_marginal_cost())
    n, T, _ = X.shape
    v = np.tile(s.v0, (n, 1)).astype(float)
    Xr, okr = np.zeros_like(X), np.ones((n, T), bool)
    sv = s.slices["v"]
    for t in range(T):
        Xr[:, t], okr[:, t] = lp.solve_batch(t, v, scen["inflow"][:, t], np.clip(X[:, t, sv], 0, s.v_max))
        v = Xr[:, t, sv]
    ev = evaluate(s, scen, Xr, okr)
    return float(ev["per_path"]["total"].mean()), bool(ev["feas"]["feasible"])


def cmd_collect() -> None:
    rows, refs, factors = [], {}, {}
    early = pd.read_csv(OUT / "sac_early.csv")
    for exp in ("A", "B"):
        cfg = load_cfg(exp)
        # Re-timing factor: the same SAC run (seed 1, selected configuration, primary persistence) trained again on a
        # less loaded machine, divided by its logged training time. It reproduced the logged validation cost.
        rr = json.loads((OUT / f"sac_timing_rerun_{exp}.json").read_text())
        lg = pd.read_csv(ROOT / "results" / exp / "rl_seeds.csv")
        lg = lg[(lg.p == rr["p"]) & (lg.method == "RL-informed") & (lg.seed == 1)].iloc[0]
        factors[exp] = dict(factor=rr["train_seconds"] / lg["train_seconds"], rerun_train_seconds=rr["train_seconds"],
                            logged_train_seconds=float(lg["train_seconds"]), rerun_best_val=rr["best_val"],
                            logged_best_val=float(lg["best_val"]))
        for p in cfg["persistence"]:
            s, pr, sc = load_case(exp, p)
            val = sc["val"]
            out = json.loads((WORK / "convergence" / exp / pkey(p) / "out.json").read_text())
            if exp == "A":
                g = SingleGrid(s, pr, cfg["dp"]["main_grid"])
                pol, J = g.solve_informed()
                sim = simulate(DPInformed(g, pol), s, val)
                ref = float(evaluate(s, val, sim["X"], sim["ok"])["per_path"]["total"].mean())
                ref_kind, ref_bound, ref_bound_kind = "DP-informed, same validation paths", J, "DP optimum (model)"
            sddp = []
            for c in out["checkpoints"]:
                sm = c["sim_val"]
                X = np.fromfile(sm["file"], dtype=np.float64).reshape(sm["shape"])
                m, feas = score_dispatch(s, val, X)
                sddp.append(dict(exp=exp, p=pkey(p), method="SDDP-informed", seed=1, budget=c["iteration"],
                                 train_seconds=c["train_seconds"], val_mean=m, feasible=feas, bound=c["bound"],
                                 compile_seconds=out["compile_seconds"], source="checkpoint"))
            rows += sddp
            if exp == "B":
                # No DP in B, and the 300 validation paths' mean lies below SDDP's bound (an expected cost), so the
                # reference is path-matched: SDDP-informed's final policy on the same validation paths.
                ref, ref_kind = sddp[-1]["val_mean"], "SDDP-informed final policy, same validation paths"
                # SDDP's final bound had not converged: BL-SDDP (not in this repository) ends 0.3-0.4% above it with
                # valid cuts. The bound reference is the highest lower bound found by any run, which is still a
                # lower bound on the optimum.
                tr = pd.read_csv(ROOT / "results" / "bl_sddp" / "bound_trace.csv")
                best = float(tr[(tr.exp == exp) & (tr.p == pkey(p))].bound.max())
                ref_bound = max(best, sddp[-1]["bound"])
                ref_bound_kind = "best lower bound found (SDDP-informed and BL-SDDP runs, results/bl_sddp)"
            refs[(exp, pkey(p))] = dict(ref=ref, ref_kind=ref_kind, ref_bound=ref_bound, ref_bound_kind=ref_bound_kind,
                                        sddp_compile_seconds=out["compile_seconds"])
            curves = json.loads((rdir(exp, p) / "rl_curves.json").read_text())
            seeds = pd.read_csv(ROOT / "results" / exp / "rl_seeds.csv")
            for sd in cfg["rl"]["seeds"]:
                cv = curves[f"informed_seed{sd}"]
                r = seeds[(seeds.p == pkey(p)) & (seeds.method == "RL-informed") & (seeds.seed == sd)].iloc[0]
                per_eval = (cv[-1]["wall"] - r["train_seconds"]) / len(cv)      # validation time per evaluation
                for k, e in enumerate(cv):
                    logged = e["wall"] - k * per_eval
                    rows.append(dict(exp=exp, p=pkey(p), method="RL-informed", seed=sd, budget=e["step"],
                                     train_seconds=logged * factors[exp]["factor"], train_seconds_logged=logged,
                                     val_mean=e["val_mean_total"], feasible=True, bound=np.nan, compile_seconds=0.0,
                                     source="logged"))
                # points before the first logged one (sac-early: same seed and configuration, reproduces the first
                # logged point exactly); their times are scaled so the first logged point keeps its re-timed time
                er = early[(early.exp == exp) & (early.p == pkey(p)) & (early.seed == sd)].sort_values("step")
                first = cv[0]
                anchor = er[er.step == first["step"]].iloc[0]
                assert abs(anchor.val_mean / first["val_mean_total"] - 1) < 1e-9, (exp, p, sd)
                scale = (first["wall"] * factors[exp]["factor"]) / anchor.train_seconds_raw
                for e in er[er.step < first["step"]].itertuples():
                    rows.append(dict(exp=exp, p=pkey(p), method="RL-informed", seed=sd, budget=e.step,
                                     train_seconds=e.train_seconds_raw * scale, train_seconds_logged=np.nan,
                                     val_mean=e.val_mean, feasible=True, bound=np.nan, compile_seconds=0.0,
                                     source="early_rerun"))
    df = pd.DataFrame(rows).sort_values(["exp", "p", "method", "seed", "budget"], kind="stable",
                                       key=lambda c: c.map({"A": 0, "B": 1}) if c.name == "exp" else c)
    df["ref"] = [refs[(e, p)]["ref"] for e, p in zip(df.exp, df.p)]
    df["gap_pct"] = 100 * (df.val_mean / df.ref - 1)
    df["ref_bound"] = [refs[(e, p)]["ref_bound"] for e, p in zip(df.exp, df.p)]
    df["bound_gap_pct"] = 100 * (df.bound / df.ref_bound - 1)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "curves.csv", index=False)
    (OUT / "references.json").write_text(json.dumps(dict(references={f"{e}_{p}": v for (e, p), v in refs.items()},
                                                         sac_time_factors=factors), indent=1))
    print("SAC re-timing factors:", {k: round(v["factor"], 3) for k, v in factors.items()})

    # time to first reach a gap (SDDP: one run; SAC: median over seeds of each seed's first checkpoint, n/5 reached)
    tt = []
    for (exp, p), d in df.groupby(["exp", "p"], sort=False):
        for g in GAPS:
            row = dict(exp=exp, p=p, gap=g)
            sd = d[d.method == "SDDP-informed"].sort_values("budget")
            hit = sd[sd.gap_pct <= g]
            row["sddp_seconds"] = float(hit.train_seconds.iloc[0]) if len(hit) else np.nan
            row["sddp_seconds_with_compile"] = row["sddp_seconds"] + float(sd.compile_seconds.iloc[0])
            row["sddp_iterations"] = int(hit.budget.iloc[0]) if len(hit) else np.nan
            times, steps = [], []
            for _, ds in d[d.method == "RL-informed"].groupby("seed"):
                h = ds.sort_values("budget")
                h = h[h.gap_pct <= g]
                if len(h):
                    times.append(h.train_seconds.iloc[0])
                    steps.append(h.budget.iloc[0])
            row["sac_seeds_reached"] = len(times)
            row["sac_median_seconds"] = float(np.median(times)) if len(times) >= 3 else np.nan
            row["sac_median_steps"] = float(np.median(steps)) if len(steps) >= 3 else np.nan
            tt.append(row)
        fin = d[d.method == "SDDP-informed"].sort_values("budget").iloc[-1]
        sac = d[d.method == "RL-informed"]
        last = sac[sac.budget == sac.budget.max()]
        tt.append(dict(exp=exp, p=p, gap=np.nan, sddp_seconds=fin.train_seconds, sddp_iterations=fin.budget,
                       sddp_final_gap=fin.gap_pct, sac_median_seconds=float(last.train_seconds.median()),
                       sac_median_steps=float(last.budget.median()), sac_final_gap_median=float(last.gap_pct.median()),
                       sac_best_gap_median=float(sac.groupby("seed").gap_pct.min().median())))
    tdf = pd.DataFrame(tt)
    tdf.to_csv(OUT / "time_to_gap.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tdf.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sddp", "sac-time", "sac-early", "collect"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--exp", default="A")
    a = ap.parse_args()
    {"sddp": lambda: cmd_sddp(a.workers), "sac-time": lambda: cmd_sac_time(a.exp),
     "sac-early": lambda: cmd_sac_early(a.workers), "collect": cmd_collect}[a.cmd]()
