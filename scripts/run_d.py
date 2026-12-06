"""Experiment D pipeline (Experiment A plus a level-dependent irrigation rule, src/rlsddp/irrig.py); reuses A's
scenario files.

  python scripts/run_d.py pilot     exact DP of the true model against exact DPs of the convex models that SDDP would
                                    train on (ignore the rule; LP relaxation scaled by s), each deployed with its own
                                    stage cost or with the exact rule in the month's problem -> results/D/pilot.csv

The pilot uses exact DPs of the convex models as stand-ins for converged SDDP: in Experiment C, SDDP.jl's bound was
within 0.08% of the exact DP of the same convex model for all 74 models.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.irrig import Irrig, IrrigDP, IrrigLookahead, simulate_irrig  # noqa: E402
from rlsddp.process import load_scenarios, simple_process  # noqa: E402
from rlsddp.system import single_reservoir  # noqa: E402

RES = ROOT / "results" / "D"
CFG = json.loads((ROOT / "configs" / "expD.json").read_text())
CFGA = json.loads((ROOT / "configs" / "expA.json").read_text())
SYS = single_reservoir(CFGA["system"])


def pk(p):
    return f"p{int(round(100 * p)):03d}"


def cmd_pilot():
    rows = []
    for p in CFG["persistence"]:
        pr = simple_process(dict(CFGA["process"], p_stay=float(p)))
        val = load_scenarios(ROOT / "results" / "A" / pk(p) / "scenarios" / "val.npz")
        test = load_scenarios(ROOT / "results" / "A" / pk(p) / "scenarios" / "test.npz")
        for K in CFG["penalty"]:
            if K == 0:
                continue
            w = Irrig(SYS, K, CFG["threshold"], CFG["season_months"])
            dp = IrrigDP(w, pr, CFG["grid"])
            Ws, J = dp.solve()
            opt = simulate_irrig(w, test, IrrigLookahead(dp, Ws))
            ref = opt["total"].mean()
            rows.append(dict(p=p, K=K, policy="DP (true model)", values="true", month="true", scale=None,
                             mean_total=ref, gap_pct=0.0, mean_penalty=opt["penalty"].mean(), J=J))
            models = [("ignore", None, dict(ignore=True))] + [("relax", s, dict(relax=s)) for s in CFG["sddp"]["relax_scale"]]
            for fam in ("own", "true"):
                best = None
                for name, s, kw in models:
                    W, _ = dp.solve(**kw)
                    month = kw if fam == "own" else {}
                    v = simulate_irrig(w, val, IrrigLookahead(dp, W, **month))["total"].mean()
                    if name == "ignore" or best is None or v < best[0]:
                        cand = (v, name, s, W, month)
                        if name == "ignore":
                            r = simulate_irrig(w, test, IrrigLookahead(dp, W, **month))
                            rows.append(dict(p=p, K=K, policy=f"ignore values, month {fam}", values="ignore",
                                             month=fam, scale=None, mean_total=r["total"].mean(),
                                             gap_pct=100 * (r["total"].mean() / ref - 1),
                                             mean_penalty=r["penalty"].mean(), J=None))
                        else:
                            best = cand
                v, name, s, W, month = best
                r = simulate_irrig(w, test, IrrigLookahead(dp, W, **month))
                rows.append(dict(p=p, K=K, policy=f"relaxed values (s tuned on validation), month {fam}",
                                 values="relax", month=fam, scale=s, mean_total=r["total"].mean(),
                                 gap_pct=100 * (r["total"].mean() / ref - 1), mean_penalty=r["penalty"].mean(), J=None))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "pilot.csv", index=False)
    print(d[["p", "K", "policy", "scale", "gap_pct", "mean_penalty"]].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot"])
    x = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    {"pilot": cmd_pilot}[x.cmd]()
    with open(RES / "run_log.jsonl", "a") as fh:
        fh.write(json.dumps(dict(cmd=x.cmd, seconds=time.perf_counter() - t0, finished=time.ctime())) + "\n")
