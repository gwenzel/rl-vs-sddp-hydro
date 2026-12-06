"""Experiment F pipeline (hidden drought persistence, src/rlsddp/hidden.py, configs/expF.json).

  python scripts/run_f.py pilot [--workers 4]   exact DPs, 18 cases: regime observed (bound), hidden regime with the
                                                Bayes filter (optimum), QMDP, and the fitted inflow models SDDP would
                                                train on -> results/F/pilot.csv, summary.csv, fits.json
  python scripts/run_f.py gridcheck             belief and EWMA grids doubled on two cases -> results/F/gridcheck.csv

Gaps are test-set mean total cost relative to the hidden-regime optimum (Belief). The fitted model's EWMA alpha and
the family "as practiced" are chosen on validation. The DP of each fitted model stands in for converged SDDP on that
model (in Experiment C, SDDP.jl was within 0.08% of such DPs).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.hidden import QMDP, Belief, Hidden, Informed, fit_models, make_process, simulate, solve  # noqa: E402
from rlsddp.system import single_reservoir  # noqa: E402

RES = ROOT / "results" / "F"
CFG = json.loads((ROOT / "configs" / "expF.json").read_text())
FIXED = ["independent", "markov1", "par1", "par2"]
EWMAS = ["par_ewma", "lattice_ewma"]


def cases():
    out = []
    for p, sd, fl in itertools.product(CFG["persistence"], CFG["inflow"]["sd"], CFG["inflow"]["flood"]):
        out.append(dict(p=p, sd=sd, flood=fl))
    return out


def setup(ci, case):
    proc = make_process(CFG["inflow"], case)
    sysF = single_reservoir(CFG["system"])
    h = Hidden(sysF, proc, CFG["dp"]["grid"])
    L = CFG["history"] + sysF.T
    sc = {}
    for k in ("train", "val", "test"):
        s = proc.sample(CFG["scenarios"][k], L, 1000 * CFG["scenarios"]["seed_base"][k] + ci)
        s["ii"] = np.searchsorted(h.ivals, s["inflow"][..., 0])
        assert np.allclose(h.ivals[s["ii"]], s["inflow"][..., 0])
        sc[k] = s
    return h, sc


def score(h, m, G, sc):
    H = CFG["history"]
    return {k: simulate(h, m, G, sc[k]["ii"], sc[k]["z"], H) for k in ("val", "test")}


def run_case(ci, nb=None, ns=None):
    case = cases()[ci]
    nb = nb or CFG["dp"]["belief_grid"]
    ns = ns or CFG["dp"]["ewma_grid"]
    t0 = time.perf_counter()
    h, sc = setup(ci, case)
    tot, info = {}, dict(case=ci, **case)
    inf = Informed(h)
    Gi, _ = solve(h, inf)
    tot["informed"] = score(h, inf, Gi, sc)
    tot["qmdp"] = score(h, QMDP(h, Gi), Gi, sc)
    b = Belief(h, nb)
    tot["belief"] = score(h, b, solve(h, b)[0], sc)
    del Gi
    info["one_month_accuracy"] = float(0.5 * np.maximum(h.pz[0], h.pz[1]).sum())
    info["mean_inflow"] = [float(h.pz[z] @ h.ivals) for z in (0, 1)]
    train = sc["train"]["inflow"][..., 0]
    fits = {}
    for k, a in enumerate(CFG["fitted"]["alpha"]):
        mods = fit_models(h, train, CFG["fitted"], alpha=a, ns=ns)
        for name, m in mods.items():
            if name in FIXED and k > 0:
                continue
            key = name if name in FIXED else f"{name}@{a}"
            tot[key] = score(h, m, solve(h, m)[0], sc)
            if hasattr(m, "coef"):
                fits[key] = [float(c) for c in m.coef]
    info["fits"] = fits
    ref = tot["belief"]
    rows = []
    for key, d in tot.items():
        fam, _, a = key.partition("@")
        diff = d["test"] - ref["test"]
        rows.append(dict(case=ci, **case, policy=key, family=fam, alpha=float(a) if a else None,
                         val_mean=d["val"].mean(), test_mean=d["test"].mean(),
                         gap_pct=100 * diff.mean() / ref["test"].mean(),
                         se_pct=100 * diff.std(ddof=1) / np.sqrt(len(diff)) / ref["test"].mean(),
                         val_gap_pct=100 * (d["val"].mean() / ref["val"].mean() - 1)))
    info["seconds"] = time.perf_counter() - t0
    return rows, info


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    out = []
    gate = CFG["gate"]["gap_pct"]
    for ci, g in d.groupby("case"):
        r = g.set_index("policy")
        row = dict(case=ci, p=r["p"].iloc[0], sd=r["sd"].iloc[0], flood=r["flood"].iloc[0],
                   informed=r.loc["informed", "gap_pct"], qmdp=r.loc["qmdp", "gap_pct"])
        fitted = g[~g["family"].isin(["informed", "qmdp", "belief"])]
        for fam, gf in fitted.groupby("family"):
            best = gf.loc[gf["val_mean"].idxmin()]                     # alpha chosen on validation
            row[fam] = best["gap_pct"]
            if fam in EWMAS:
                row[f"{fam}_alpha"] = best["alpha"]
        chosen = fitted.loc[fitted["val_mean"].idxmin()]
        row["as_practiced"] = chosen["policy"]
        row["as_practiced_gap"] = chosen["gap_pct"]
        row["as_practiced_se"] = chosen["se_pct"]
        row["best_fitted_test_gap"] = fitted["gap_pct"].min()
        row["go"] = bool(chosen["gap_pct"] >= gate)
        out.append(row)
    return pd.DataFrame(out)


def cmd_pilot(workers):
    n = len(cases())
    rows, infos = [], []
    with cf.ProcessPoolExecutor(workers) as ex:
        for r, info in ex.map(run_case, range(n)):
            rows += r
            infos.append(info)
            print(f"case {info['case']:2d} {info['p']} sd={info['sd']} flood={info['flood']}: "
                  f"{info['seconds']:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RES / "pilot.csv", index=False)
    (RES / "fits.json").write_text(json.dumps(infos, indent=1))
    s = summarize(d)
    s.to_csv(RES / "summary.csv", index=False)
    cols = ["case", "p", "sd", "flood", "informed", "qmdp", "independent", "markov1", "par1", "par2", "par_ewma",
            "lattice_ewma", "as_practiced", "as_practiced_gap", "go"]
    print(s[cols].round(2).to_string(index=False))


def cmd_gridcheck():
    names = {(c["p"], c["sd"], c["flood"]): i for i, c in enumerate(cases())}
    gc = CFG["dp"]["grid_check"]
    rows = []
    for key in [(0.98, 2.0, 0.05), (0.95, 1.25, 0.0)]:
        ci = names[key]
        base, _ = run_case(ci)
        fine, _ = run_case(ci, nb=gc["belief_grid"], ns=gc["ewma_grid"])
        b = pd.DataFrame(base).set_index("policy")
        f = pd.DataFrame(fine).set_index("policy")
        for pol in b.index:
            rows.append(dict(case=ci, p=key[0], sd=key[1], flood=key[2], policy=pol,
                             test_mean=b.loc[pol, "test_mean"], test_mean_fine=f.loc[pol, "test_mean"],
                             rel_change_pct=100 * (f.loc[pol, "test_mean"] / b.loc[pol, "test_mean"] - 1)))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "gridcheck.csv", index=False)
    print(d.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "gridcheck"])
    ap.add_argument("--workers", type=int, default=4)
    x = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cmd_pilot(x.workers) if x.cmd == "pilot" else cmd_gridcheck()
    with open(RES / "run_log.jsonl", "a") as fh:
        fh.write(json.dumps(dict(cmd=x.cmd, seconds=time.perf_counter() - t0, finished=time.ctime())) + "\n")
