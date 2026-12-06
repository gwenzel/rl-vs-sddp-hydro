"""Pilot: does SDDP's gap in Experiment C grow with the horizon, or when the head follows average storage?
(src/rlsddp/headx.py, configs/expC_long.json). Exact DPs only; the DP of each convex model stands in for converged
SDDP, as validated in C (bounds within 0.08% for all 74 models).

  python scripts/run_c_long.py pilot      -> results/C_long/pilot.csv, per-case candidates in candidates.csv

Families (each picks its model on validation, then is scored on test against the DP of the true problem):
  const      tuned constant efficiency, its own month cost
  envelope   tuned concave envelope, its own month cost
  head-lp    values of any convex model; the month uses eta(v_t) (an LP; exact month problem in mode start)
  head-true  mode avg only: values of any convex model; the month solves the true nonconvex problem
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.headx import HeadX, HeadXDP, XPolicy, simulate_x  # noqa: E402
from rlsddp.process import simple_process  # noqa: E402
from rlsddp.system import single_reservoir  # noqa: E402

RES = ROOT / "results" / "C_long"
CFG = json.loads((ROOT / "configs" / "expC_long.json").read_text())
CFGA = json.loads((ROOT / "configs" / "expA.json").read_text())


def case(job):
    T, mode, a, p = job
    t0 = time.perf_counter()
    S = single_reservoir(dict(CFGA["system"], T=T))
    pr = simple_process(dict(CFGA["process"], p_stay=p))
    sc = CFG["scenarios"]
    val = pr.sample(sc["val"], T, sc["seed_val"] + 100 * T + round(100 * p))
    test = pr.sample(sc["test"], T, sc["seed_test"] + 100 * T + round(100 * p))
    w = HeadX(S, a, mode)
    dp = HeadXDP(w, pr, CFG["grid"])
    Ws, J = dp.solve()
    ref = simulate_x(w, test, XPolicy(dp, Ws))["total"]
    models = [("const", f"eta {e:g}", dict(eta=e)) for e in CFG["eta"]] + \
             [("envelope", f"envelope x{al:g}", dict(alpha=al)) for al in CFG["alpha"]]
    months = ["own", "lp"] + (["true"] if mode == "avg" else [])
    cands = []
    for fam, lab, kw in models:
        Wc, Jc = dp.solve("own", **kw)
        for mo in months:
            pol = XPolicy(dp, Wc, mo, **(kw if mo == "own" else {}))
            v = float(simulate_x(w, val, pol)["total"].mean())
            family = fam if mo == "own" else f"head-{mo}"
            cands.append(dict(family=family, model=lab, month=mo, val=v, pol=pol))
    rows = [dict(T=T, mode=mode, a=a, p=p, family="DP (true)", model="", gap_pct=0.0, se_pct=0.0,
                 mean_total=float(ref.mean()), dp_value=J)]
    for family in ["const", "envelope", "head-lp"] + (["head-true"] if mode == "avg" else []):
        c = min((c for c in cands if c["family"] == family), key=lambda c: c["val"])
        x = simulate_x(w, test, c["pol"])["total"]
        d = x - ref
        rows.append(dict(T=T, mode=mode, a=a, p=p, family=family, model=c["model"],
                         gap_pct=100 * float(d.mean() / ref.mean()),
                         se_pct=100 * float(d.std() / np.sqrt(len(d)) / ref.mean()),
                         mean_total=float(x.mean()), dp_value=J))
    for c in cands:
        c.pop("pol")
        c.update(T=T, mode=mode, a=a, p=p)
    return rows, cands, time.perf_counter() - t0


def cmd_pilot():
    jobs = [(T, m, a, p) for T in CFG["horizon"] for m in CFG["mode"] for a in CFG["amplitude"] for p in CFG["persistence"]]
    rows, cands = [], []
    with cf.ProcessPoolExecutor(CFG["workers"]) as ex:
        for r, c, sec in ex.map(case, jobs):
            rows += r
            cands += c
            print(r[0]["T"], r[0]["mode"], r[0]["a"], r[0]["p"], f"{sec:.0f}s",
                  {x["family"]: round(x["gap_pct"], 2) for x in r[1:]}, flush=True)
    pd.DataFrame(rows).to_csv(RES / "pilot.csv", index=False)
    pd.DataFrame(cands).to_csv(RES / "candidates.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot"])
    x = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cmd_pilot()
    with open(RES / "run_log.jsonl", "a") as fh:
        fh.write(json.dumps(dict(cmd=x.cmd, seconds=time.perf_counter() - t0, finished=time.ctime())) + "\n")
