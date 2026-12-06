"""Experiment E pipeline (Experiment A plus a joint chance constraint on storage, src/rlsddp/chance.py); reuses A's
test scenarios.

  python scripts/run_e.py pilot     exact constrained-MDP optimum (Lagrangian DP, randomized over two policies) against
                                    the convex models SDDP would train on, each tuned on a separate tuning set
                                    -> results/E/pilot.csv, results/E/frontier.csv

Families (each a set of deterministic policies indexed by its knob):
  exact             Lagrangian DP with multiplier mu (state includes the violation flag)
  hard              convex model with v' >= Y enforced by a very steep penalty (as far as the water allows)
  penalty           convex model, s max(0, Y - v') every month
  penalty+switch    the same while no violation has happened, A's values after one
  penalty+MIP       month's problem with the exact step over the penalty model's values (knobs s, mu)
For each family, "randomized" mixes at most two of its policies (the cheapest mixture whose tuning-set risk is <= eps,
an LP) and "deterministic" takes the cheapest single policy whose tuning-set risk is <= eps. The exact family's
randomized mixture is the reference. Each case is run without and with a required monthly release rmin
(configs/expE.json); a target eps below the lowest reachable risk is skipped. As in Experiment D, exact DPs of the convex models stand in for converged SDDP.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.chance import Chance, ChanceDP, ChancePolicy, mix, simulate_chance  # noqa: E402
from rlsddp.process import load_scenarios, simple_process  # noqa: E402
from rlsddp.system import single_reservoir  # noqa: E402

RES = ROOT / "results" / "E"
CFG = json.loads((ROOT / "configs" / "expE.json").read_text())
CFGA = json.loads((ROOT / "configs" / "expA.json").read_text())
SYS = single_reservoir(CFGA["system"])


def pk(p):
    return f"p{int(round(100 * p)):03d}"


def cmd_pilot():
    rows, front, checks = [], [], []
    for p, rmin in [(p, r) for r in CFG["min_release"] for p in CFG["persistence"]]:
        pr = simple_process(dict(CFGA["process"], p_stay=float(p)))
        tune = pr.sample(CFG["tune_set"]["paths"], SYS.T, CFG["tune_set"]["seed"])
        test = load_scenarios(ROOT / "results" / "A" / pk(p) / "scenarios" / "test.npz")
        w = Chance(SYS, CFG["threshold"], rmin=rmin)
        dp = ChanceDP(w, pr, CFG["grid"])
        W1s, J1 = dp.solve_free()
        big = CFG["deficit_check_mu"]
        Wb, _ = dp.solve_lagrange(big, W1s)
        floor = float(simulate_chance(w, tune, ChancePolicy(dp, "lagrange", W1s=W1s, W0s=Wb, mu=big))["violated"].mean())
        checks.append(dict(p=p, rmin=rmin, what="lowest reachable risk (tuning set)", value=floor))
        feas = [e for e in CFG["eps"] if e >= floor]
        duals = {e: dp.dual(e, W1s, CFG["exact_mu"]) for e in feas}
        mus = sorted(set(CFG["exact_mu"]) | {big} | {round(d["mu"] + x, 3) for d in duals.values() for x in (-0.5, 0, 0.5)})

        fams = {"exact": [], "hard": [], "penalty": [], "penalty+switch": [], "penalty+MIP": []}
        for m in mus:
            W0s, _ = dp.solve_lagrange(m, W1s)
            fams["exact"].append((f"mu={m:g}", ChancePolicy(dp, "lagrange", W1s=W1s, W0s=W0s, mu=m)))
        Wh, _ = dp.solve_penalty(CFG["hard_s"])
        fams["hard"].append((f"s={CFG['hard_s']}", ChancePolicy(dp, "penalty", Wps=Wh, s=CFG["hard_s"])))
        Wp = {}
        for s in sorted(set(CFG["penalty_s"]) | set(CFG["mip_s"])):
            Wp[s] = dp.solve_penalty(s)[0]
        for s in CFG["penalty_s"]:
            fams["penalty"].append((f"s={s:g}", ChancePolicy(dp, "penalty", Wps=Wp[s], s=s)))
            fams["penalty+switch"].append((f"s={s:g}", ChancePolicy(dp, "penalty", Wps=Wp[s], s=s, W1s=W1s, switch=True)))
        for s in CFG["mip_s"]:
            for m in CFG["mip_mu"]:
                fams["penalty+MIP"].append((f"s={s:g}, mu={m:g}", ChancePolicy(dp, "mip", Wps=Wp[s], W1s=W1s, mu=m)))

        ev = {}
        for fam, pols in fams.items():
            for knob, pol in pols:
                a, b = simulate_chance(w, tune, pol), simulate_chance(w, test, pol)
                ev[fam, knob] = dict(tune_risk=a["violated"].mean(), tune_cost=a["total"].mean(),
                                     test_risk=b["violated"].mean(), test_cost=b["total"].mean(), per_path=b["total"],
                                     test_viol=b["violated"])
                front.append(dict(p=p, rmin=rmin, family=fam, knob=knob, **{k: float(v) for k, v in ev[fam, knob].items()
                                                                 if k not in ("per_path", "test_viol")}))
        free = simulate_chance(w, test, fams["exact"][0][1])
        checks.append(dict(p=p, rmin=rmin, what="free policy: test risk", value=float(free["violated"].mean())))
        checks.append(dict(p=p, rmin=rmin, what="free policy: test mean cost", value=float(free["total"].mean())))
        if rmin == 0:
            dfc = Chance(SYS, event="deficit")
            ddp = ChanceDP(dfc, pr, CFG["grid"])
            dW1, _ = ddp.solve_free()
            dW0, _ = ddp.solve_lagrange(big, dW1)
            r = simulate_chance(dfc, tune, ChancePolicy(ddp, "lagrange", W1s=dW1, W0s=dW0, mu=big))
            checks.append(dict(p=p, rmin=rmin, what="deficit event: lowest reachable risk over 24 months (tuning set)",
                               value=float(r["violated"].mean())))

        for e in feas:
            res = {}
            for fam, pols in fams.items():
                keys = [(fam, k) for k, _ in pols]
                tr = np.array([ev[k]["tune_risk"] for k in keys])
                tc = np.array([ev[k]["tune_cost"] for k in keys])
                q = mix(tr, tc, e)
                if q is None:
                    continue
                res[fam, "randomized"] = (q, keys)
                ok = np.flatnonzero(tr <= e)
                j = ok[np.argmin(tc[ok])]
                res[fam, "deterministic"] = (np.eye(len(keys))[j], keys)
            q0, k0 = res["exact", "randomized"]
            ref = sum(qq * ev[k]["test_cost"] for qq, k in zip(q0, k0))
            refpath = sum(qq * ev[k]["per_path"] for qq, k in zip(q0, k0))
            for (fam, how), (q, keys) in res.items():
                used = [(k[1], float(qq)) for qq, k in zip(q, keys) if qq > 0]
                cost = sum(qq * ev[k]["test_cost"] for qq, k in zip(q, keys))
                pp = sum(qq * ev[k]["per_path"] for qq, k in zip(q, keys))
                d = pp - refpath
                rows.append(dict(p=p, rmin=rmin, eps=e, family=fam, how=how, policies="; ".join(f"{k} ({x:.2f})" for k, x in used),
                                 tune_risk=float(sum(qq * ev[k]["tune_risk"] for qq, k in zip(q, keys))),
                                 test_risk=float(sum(qq * ev[k]["test_risk"] for qq, k in zip(q, keys))),
                                 test_cost=float(cost), gap_pct=100 * float(cost / ref - 1),
                                 gap_se_pct=100 * float(d.std() / np.sqrt(len(d)) / ref),
                                 dual_value=duals[e]["value"], dual_mu=duals[e]["mu"], free_value=J1))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "pilot.csv", index=False)
    pd.DataFrame(front).to_csv(RES / "frontier.csv", index=False)
    pd.DataFrame(checks).to_csv(RES / "checks.csv", index=False)
    print(pd.DataFrame(checks).to_string(index=False))
    print(d[["p", "rmin", "eps", "family", "how", "test_risk", "test_cost", "gap_pct", "gap_se_pct", "dual_value"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot"])
    x = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    {"pilot": cmd_pilot}[x.cmd]()
    with open(RES / "run_log.jsonl", "a") as fh:
        fh.write(json.dumps(dict(cmd=x.cmd, seconds=time.perf_counter() - t0, finished=time.ctime())) + "\n")
