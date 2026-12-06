"""Experiment C pipeline (Experiment A plus a head effect, src/rlsddp/head.py); reuses A's scenario files.

  python scripts/run_c.py sddp        train SDDP.jl on every convex model (Julia); saves bounds and cuts
  python scripts/run_c.py rl-tune     SAC tuning runs (lambda x lr, one seed)
  python scripts/run_c.py rl-final    final SAC seeds with each case's validation-best configuration
  python scripts/run_c.py collect     DP, SDDP variants (tuned on validation) and SAC on the test set -> results/C/
  python scripts/run_c.py decompose   how much of SDDP's loss comes from the cuts and from the month's problem
  python scripts/run_c.py convexity   is the exact DP's post-decision value convex in storage? -> results/C/convexity.csv

SDDP variants, all deployed as "choose v', then true dispatch":
  SDDP-const        constant efficiency 1 (the efficiency at half storage), not tuned
  SDDP-const-tuned  constant efficiency tuned on validation
  SDDP-envelope     concave envelope of eta(v) h, scale alpha tuned on validation
  SDDP-head         cuts of any of the above models, but each month's problem uses the true eta(v_t), which is known
                    when the decision is made (still an LP); model tuned on validation
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.evaluate import cvar_upper, paired_ci  # noqa: E402
from rlsddp.head import Head, HeadDP, LookaheadDecision, SACDecision, simulate_head, train_sac_head  # noqa: E402
from rlsddp.process import load_scenarios, simple_process  # noqa: E402
from rlsddp.system import single_reservoir  # noqa: E402

WORK = Path(os.environ.get("RLSDDP_WORK", Path.home() / ".cache" / "rl_sddp")) / "C"
RES = ROOT / "results" / "C"
CFG = json.loads((ROOT / "configs" / "expC.json").read_text())
CFGA = json.loads((ROOT / "configs" / "expA.json").read_text())
SYS = single_reservoir(CFGA["system"])


def pk(p):
    return f"p{int(round(100 * p)):03d}"


def key(a, p):
    return f"{pk(p)}_a{int(round(100 * a)):02d}"


def proc(p):
    return simple_process(dict(CFGA["process"], p_stay=float(p)))


def scen(p):
    d = ROOT / "results" / "A" / pk(p) / "scenarios"
    return {k: load_scenarios(d / f"{k}.npz") for k in ("train", "val", "test")}


# ---------------------------------------------------------------- SDDP

def cmd_sddp(workers):
    jobs = []
    for p in CFG["persistence"]:
        pr = proc(p)
        w = Head(SYS, 0.0)
        models = [dict(eta=e) for e in CFG["sddp"]["eta"]]
        models += [dict(a=a, alpha=al) for a in CFG["amplitude"] if a > 0 for al in CFG["sddp"]["alpha"]]
        base = dict(V=w.V, H=w.H, G=w.G, d=w.d, cg=w.cg, cl=w.cl, ct=w.ct, v0=w.v0, T=w.T, P=pr.P.tolist(),
                    p_init=pr.p_init.tolist(), points=pr.points[0, :, :, 0].tolist(), probs=pr.probs[0].tolist(),
                    iterations=CFG["sddp"]["iterations"], seed=CFG["sddp"]["seed"])
        for k in range(workers):
            part = models[k::workers]
            ip, op = WORK / f"sddp_{pk(p)}_{k}_in.json", WORK / f"sddp_{pk(p)}_{k}_out.json"
            ip.write_text(json.dumps(dict(base, models=part)))
            jobs.append((p, ip, op))

    def run(j):
        r = subprocess.run(["julia", "--project=julia", "julia/sddp_head.jl", str(j[1]), str(j[2])], cwd=ROOT,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return j

    with cf.ThreadPoolExecutor(workers) as ex:
        done = list(ex.map(run, jobs))
    for p in CFG["persistence"]:
        out = [m for j in done if j[0] == p for m in json.loads(j[2].read_text())]
        for m in out:                              # check against exact DP of the same convex model
            kw = dict(eta=m["eta"]) if "eta" in m else dict(alpha=m["alpha"])
            m["dp_model_value"] = HeadDP(Head(SYS, m.get("a", 0.0)), proc(p), CFG["grid"]).solve(**kw)[1]
        gap = [(m["dp_model_value"] - m["bound"]) / m["dp_model_value"] for m in out]
        (RES / f"sddp_{pk(p)}.json").write_text(json.dumps(dict(models=out)))
        print(f"{pk(p)}: {len(out)} models; (DP - bound)/DP from {min(gap):.2e} to {max(gap):.2e}")


# ---------------------------------------------------------------- SAC

def rl_dir(a, p, tag):
    return WORK / key(a, p) / tag


def rl_job(j):
    a, p, lam, lr, seed, tag = j
    sc = scen(p)
    if not (rl_dir(a, p, tag) / "meta.json").exists():
        r = CFG["rl"]
        train_sac_head(Head(SYS, a), sc["train"], sc["val"], lam, lr, r["steps"], seed, rl_dir(a, p, tag),
                       r["eval_every"], r["reward_scale"])
    return j


def launch(jobs, workers):
    with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for k, j in enumerate(ex.map(rl_job, jobs)):
            print(f"{k + 1}/{len(jobs)} {key(j[0], j[1])} {j[5]}", flush=True)


def cases():
    return [(a, p) for p in CFG["persistence"] for a in CFG["amplitude"]]


def tune_cfgs():
    cl = SYS.max_marginal_cost()
    return [(m * cl, lr, f"tune_lam{m:g}_lr{lr:g}") for m in CFG["rl"]["lam_mult"] for lr in CFG["rl"]["lr"]]


def chosen(a, p):
    ms = [json.loads((rl_dir(a, p, tag) / "meta.json").read_text()) for _, _, tag in tune_cfgs()]
    return min(ms, key=lambda m: m["best_val"]), ms


def cmd_rl_tune(workers):
    launch([(a, p, lam, lr, CFG["rl"]["tune_seed"], tag) for a, p in cases() for lam, lr, tag in tune_cfgs()], workers)


def cmd_rl_final(workers):
    jobs = []
    for a, p in cases():
        c, _ = chosen(a, p)
        jobs += [(a, p, c["lam"], c["lr"], s, f"final_seed{s}") for s in CFG["rl"]["seeds"]]
    launch(jobs, workers)


# ---------------------------------------------------------------- collect

def cmd_collect(_):
    from stable_baselines3 import SAC
    from rlsddp.head import HeadEnv
    rows, pairs, cand, seeds, tun, grid = [], [], [], [], [], []
    for a, p in cases():
        w, pr, sc = Head(SYS, a), proc(p), scen(p)
        for dv in CFG["grid_check"]:
            grid.append(dict(p=p, a=a, dv=dv, J=HeadDP(w, pr, dv).solve()[1]))
        dp = HeadDP(w, pr, CFG["grid"])
        Ws, J = dp.solve()
        per, uns, info = {}, {}, {}

        def score(name, decide, **kw):
            s = simulate_head(w, sc["test"], decide)
            per[name], uns[name], info[name] = s["total"], s["unserved"], kw

        score("DP", LookaheadDecision(dp, Ws), exact=J)
        sf = RES / f"sddp_{pk(p)}.json"            # without SDDP runs, only DP and SAC are collected
        ms = [m for m in (json.loads(sf.read_text())["models"] if sf.exists() else [])
              if "eta" in m or abs(m["a"] - a) < 1e-9]
        opts = []
        for m in ms:
            kw = dict(eta=m["eta"]) if "eta" in m else dict(alpha=m["alpha"])
            lab = f"const {m['eta']:g}" if "eta" in m else f"envelope x{m['alpha']:g}"
            Wc = dp.from_cuts(m["cuts"])
            for head in (False, True):
                po = LookaheadDecision(dp, Wc, **({} if head else kw))
                val = simulate_head(w, sc["val"], po)["total"].mean()
                fam = "head" if head else lab.split()[0]
                opts.append(dict(p=p, a=a, model=lab, family=fam, val=float(val), pol=po))
        cand += [{k: v for k, v in o.items() if k != "pol"} for o in opts]
        o = next((o for o in opts if o["model"] == "const 1" and o["family"] == "const"), None)
        if o:
            score("SDDP-const", o["pol"], model=o["model"])
        for name, fam in (("SDDP-const-tuned", "const"), ("SDDP-envelope", "envelope"), ("SDDP-head", "head")):
            sub = [o for o in opts if o["family"] == fam]
            if sub:
                o = min(sub, key=lambda o: o["val"])
                score(name, o["pol"], model=o["model"])
        c, allm = chosen(a, p)
        tun += [dict(p=p, a=a, lam=m["lam"], lr=m["lr"], best_val=m["best_val"], chosen=m is c) for m in allm]
        ss = []
        for s in CFG["rl"]["seeds"]:
            d = rl_dir(a, p, f"final_seed{s}")
            meta = json.loads((d / "meta.json").read_text())
            env = HeadEnv(w, sc["train"], meta["lam"], 1.0)
            r = simulate_head(w, sc["test"], SACDecision(w, SAC.load(d / "best", device="cpu"), env.obs_fn, meta["lam"]))
            ss.append(r)
            seeds.append(dict(p=p, a=a, seed=s, lam=meta["lam"], lr=meta["lr"], best_step=meta["best_step"],
                              mean_total=float(r["total"].mean()), gap_pct=100 * float(r["total"].mean() / per["DP"].mean() - 1),
                              cvar95=cvar_upper(r["total"]), wall_seconds=meta["wall_seconds"]))
        per["SAC"], uns["SAC"] = np.mean([r["total"] for r in ss], axis=0), np.mean([r["unserved"] for r in ss], axis=0)
        info["SAC"] = dict(model=f"lam {c['lam']:g}, lr {c['lr']:g}")
        ref = per["DP"].mean()
        for n, x in per.items():
            rows.append(dict(p=p, a=a, method=n, mean_total=float(x.mean()), gap_pct=100 * float(x.mean() / ref - 1),
                             cvar95=cvar_upper(x), mean_unserved=float(uns[n].mean()), **info[n]))
        for b in per:
            for x in (("SAC", b), (b, "DP")):
                if x[0] != x[1] and not (x == ("SAC", "DP") and b != "DP"):
                    m, lo, hi = paired_ci(per[x[0]], per[x[1]])
                    pairs.append(dict(p=p, a=a, a_method=x[0], b_method=x[1], diff_pct=100 * m / ref,
                                      lo_pct=100 * lo / ref, hi_pct=100 * hi / ref))
        pd.DataFrame(per).to_parquet(RES / f"per_path_{key(a, p)}.parquet")
        print(key(a, p), {n: round(100 * float(x.mean() / ref - 1), 2) for n, x in per.items()}, flush=True)
    pd.DataFrame(rows).to_csv(RES / "summary.csv", index=False)
    pd.DataFrame(pairs).drop_duplicates().to_csv(RES / "paired.csv", index=False)
    pd.DataFrame(cand).to_csv(RES / "sddp_candidates.csv", index=False)
    pd.DataFrame(seeds).to_csv(RES / "sac_seeds.csv", index=False)
    pd.DataFrame(tun).to_csv(RES / "sac_tuning.csv", index=False)
    pd.DataFrame(grid).to_csv(RES / "dp_grid.csv", index=False)


def cmd_decompose(_):
    """Test gap (%) of the untuned cuts (constant efficiency 1) and of the true DP values, each with the constant or the
    true efficiency in the month's problem: separates the error in the cuts from the error in the month's problem."""
    rows = []
    for a, p in cases():
        w, sc = Head(SYS, a), scen(p)
        dp = HeadDP(w, proc(p), CFG["grid"])
        Ws, _ = dp.solve()
        ms = json.loads((RES / f"sddp_{pk(p)}.json").read_text())["models"]
        Wc = dp.from_cuts(next(m for m in ms if m.get("eta") == 1.0)["cuts"])
        c = {(v, k): simulate_head(w, sc["test"], LookaheadDecision(dp, W, **kw))["total"].mean()
             for v, W in (("cuts", Wc), ("true", Ws)) for k, kw in (("const", dict(eta=1.0)), ("true", {}))}
        rows.append(dict(p=p, a=a, **{f"values_{v}_month_{k}": 100 * (x / c["true", "true"] - 1) for (v, k), x in c.items()}))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "decomposition.csv", index=False)
    print(d.round(2).to_string())


def hull_gap(x, y):
    """max over the grid of y minus its lower convex hull (0 iff y is convex on the grid)."""
    h = []
    for k in range(len(x)):
        while len(h) >= 2 and (y[h[-1]] - y[h[-2]]) * (x[k] - x[h[-2]]) >= (y[k] - y[h[-2]]) * (x[h[-1]] - x[h[-2]]):
            h.pop()
        h.append(k)
    return float(np.max(y - np.interp(x, x[h], y[h])))


def cmd_convexity(_):
    """Convexity of the exact post-decision value W_t(v', z) in v' (what SDDP's cuts approximate), every stage and regime:
    the largest distance to its lower convex hull (absolute and in % of W_t's range over storage), and the storage
    interval where the marginal value of water rises with storage (W concave there), at the middle stage, dry regime."""
    rows = []
    for a, p in cases():
        dp = HeadDP(Head(SYS, a), proc(p), CFG["grid"])
        Ws, _ = dp.solve()
        g = np.array([[hull_gap(dp.vg, Ws[t][:, z]) for z in range(2)] for t in range(len(Ws) - 1)])
        rng = np.array([[np.ptp(Ws[t][:, z]) for z in range(2)] for t in range(len(Ws) - 1)])
        tm = (len(Ws) - 1) // 2
        d2 = np.diff(Ws[tm][:, 0], 2) / CFG["grid"] ** 2
        conc = dp.vg[1:-1][d2 < -1e-6]
        rows.append(dict(p=p, a=a, grid=CFG["grid"], stages=len(Ws) - 1, stages_nonconvex=int((g.max(axis=1) > 1e-6).sum()),
                         max_hull_gap=g.max(), max_hull_gap_pct_range=100 * (g / rng).max(), mid_stage=tm + 1,
                         mid_dry_concave_from=conc.min() if len(conc) else np.nan,
                         mid_dry_concave_to=conc.max() if len(conc) else np.nan))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "convexity.csv", index=False)
    print(d.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sddp", "rl-tune", "rl-final", "collect", "decompose", "convexity"])
    ap.add_argument("--workers", type=int, default=9)
    x = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    {"sddp": cmd_sddp, "rl-tune": cmd_rl_tune, "rl-final": cmd_rl_final, "collect": cmd_collect, "decompose": cmd_decompose,
     "convexity": cmd_convexity}[x.cmd](x.workers)
    with open(RES / "run_log.jsonl", "a") as fh:
        fh.write(json.dumps(dict(cmd=x.cmd, seconds=time.perf_counter() - t0, finished=time.ctime())) + "\n")
