"""Experiment pipeline for A (single reservoir) and B (Brazil four-subsystem).

  python scripts/run.py --exp A scenarios      pre-generate train / val / test sets for every persistence level
  python scripts/run.py --exp A dp             (A only) DP references and grid sensitivity
  python scripts/run.py --exp A sddp           SDDP-informed and SDDP-independent (Julia), scored on test
  python scripts/run.py --exp A rules          greedy and validation-tuned rule curve
  python scripts/run.py --exp A rl-tune        SAC tuning runs (one seed per config, both variants)
  python scripts/run.py --exp A rl-final       pick each variant's config on validation, train the final seeds
  python scripts/run.py --exp A rl-eval        score every final seed on test
  python scripts/run.py --exp A tabq           (A only) tabular Q-learning: tune, final seeds, test scoring
  python scripts/run.py --exp A collect        summary tables (results/<exp>/summary.*)

Large intermediates (Julia dispatch binaries, SAC models, logs) go to $RLSDDP_WORK (default ~/.cache/rl_sddp),
outside the synced project folder; results/ holds the small per-path metrics everything else is built from.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.brazil import brazil_system, fit_regime_process  # noqa: E402
from rlsddp.dp import SingleGrid  # noqa: E402
from rlsddp.evaluate import evaluate, paired_ci, simulate, summarize  # noqa: E402
from rlsddp.policies import DPBelief, DPIndependent, DPInformed, GreedyPolicy, RuleCurvePolicy  # noqa: E402
from rlsddp.process import RegimeProcess, load_scenarios, save_scenarios, simple_process  # noqa: E402
from rlsddp.system import System, single_reservoir  # noqa: E402

WORK = Path(os.environ.get("RLSDDP_WORK", Path.home() / ".cache" / "rl_sddp"))
RES = ROOT / "results"
PY = sys.executable


def load_cfg(exp: str) -> dict:
    return json.loads((ROOT / "configs" / f"exp{exp}.json").read_text())


def pkey(p) -> str:
    return "pfit" if p == "fit" else f"p{int(round(float(p) * 100)):03d}"


def build(exp: str, p, cfg: dict) -> tuple[System, RegimeProcess]:
    if exp == "A":
        return single_reservoir(cfg["system"]), simple_process(dict(cfg["process"], p_stay=float(p)))
    sysb = brazil_system(int(cfg["system"]["T"]))
    proc, _ = fit_regime_process(int(cfg["process"]["K"]), int(cfg["process"]["window"]))
    return sysb, (proc if p == "fit" else proc.with_persistence(float(p)))


def rdir(exp, p) -> Path:
    d = RES / exp / pkey(p)
    d.mkdir(parents=True, exist_ok=True)
    return d


def wdir(exp, p) -> Path:
    d = WORK / exp / pkey(p)
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_case(exp, p):
    d = rdir(exp, p)
    s = System.load(d / "system.json")
    pr = RegimeProcess.load(d / "process.json")
    sc = {k: load_scenarios(d / "scenarios" / f"{k}.npz") for k in ("train", "val", "test")}
    return s, pr, sc


def save_method(exp, p, name: str, ev: dict, info: dict) -> None:
    d = rdir(exp, p)
    (d / "methods").mkdir(exist_ok=True)
    (d / "traj").mkdir(exist_ok=True)
    ev["per_path"].to_parquet(d / "methods" / f"{name}.parquet")
    tr = ev["traj"]
    np.savez_compressed(d / "traj" / f"{name}.npz", **{k: tr[k].astype(np.float32) for k in
                                                     ("storage_r", "thermal", "unserved", "stage_cost", "track")})
    meta = dict(name=name, **summarize(ev["per_path"]), feas=ev["feas"], **info)
    (d / "methods" / f"{name}.json").write_text(json.dumps(meta, indent=1, default=float))
    print(f"  {name:28s} mean {meta['mean_total']:.6g}  cvar95 {meta['cvar95_total']:.6g}  "
          f"unserved {meta['mean_unserved']:.4g}  feasible {ev['feas']['feasible']}")


# ============================================================================ scenarios

def cmd_scenarios(exp, cfg):
    for p in cfg["persistence"]:
        s, pr = build(exp, p, cfg)
        d = rdir(exp, p)
        s.save(d / "system.json")
        pr.save(d / "process.json")
        (d / "scenarios").mkdir(exist_ok=True)
        tag = 961 if p == "fit" else int(round(float(p) * 100))
        seeds = {}
        for split in ("train", "val", "test"):
            seed = cfg["scenarios"]["seed_base"][split] * 1000 + tag
            sc = pr.sample(int(cfg["scenarios"][split]), s.T, seed)
            save_scenarios(d / "scenarios" / f"{split}.npz", sc)
            seeds[split] = seed
        info = dict(seeds=seeds, sizes={k: cfg["scenarios"][k] for k in ("train", "val", "test")},
                    p_stay=float(pr.P[0, 0]))
        if exp == "B":
            _, fit = fit_regime_process(int(cfg["process"]["K"]), int(cfg["process"]["window"]))
            info["regime_fit"] = fit
            tr = load_scenarios(d / "scenarios" / "train.npz")
            sub = {k: v[:200] for k, v in tr.items() if k != "seed"}
            ev = evaluate(s, sub, **{k: v for k, v in simulate(GreedyPolicy(s), s, sub).items() if k in ("X", "ok")})
            info["reward_scale"] = float(ev["per_path"]["op_cost"].mean() / s.T)
        (d / "scenarios" / "info.json").write_text(json.dumps(info, indent=1))
        print(f"{exp} {pkey(p)}: scenarios {info['sizes']} seeds {seeds}")


# ============================================================================ DP (A only)

def cmd_dp(exp, cfg):
    assert exp == "A"
    for p in cfg["persistence"]:
        s, pr, sc = load_case(exp, p)
        rows = []
        for dv in cfg["dp"]["grids"]:
            g = SingleGrid(s, pr, dv)
            t0 = time.perf_counter()
            pol, J = g.solve_informed()
            secs = time.perf_counter() - t0
            _, Jind = g.solve_independent()
            ev = evaluate(s, sc["test"], **{k: v for k, v in simulate(DPInformed(g, pol), s, sc["test"]).items()
                                            if k in ("X", "ok")})
            rows.append(dict(dv=dv, n_storage=g.nv, J_informed=J, J_independent_model=Jind, solve_seconds=secs,
                             test_mean_informed=float(ev["per_path"]["total"].mean())))
        g = SingleGrid(s, pr, cfg["dp"]["main_grid"])
        pol, J = g.solve_informed()
        poli, Jind = g.solve_independent()
        t0 = time.perf_counter()
        Jb = g.solve_belief(cfg["dp"]["belief_grid"])
        tb = time.perf_counter() - t0
        rows.append(dict(dv=cfg["dp"]["main_grid"], belief_grid=cfg["dp"]["belief_grid"], J_belief=Jb,
                         belief_seconds=tb))
        (rdir(exp, p) / "dp_grid.json").write_text(json.dumps(rows, indent=1))
        print(f"A {pkey(p)}: DP informed J = {J:.4f}, belief J = {Jb:.4f}, indep-model J = {Jind:.4f}")
        for pol_obj, name, Jm in ((DPInformed(g, pol), "DP-informed", J), (DPIndependent(g, poli), "DP-independent", Jind),
                                  (DPBelief(g), "DP-belief", Jb)):
            sim = simulate(pol_obj, s, sc["test"])
            ev = evaluate(s, sc["test"], sim["X"], sim["ok"])
            save_method(exp, p, name, ev, dict(model_value=Jm, grid=g.dv, decision_seconds=sim["seconds"],
                                               decisions=sim["decisions"], information=
                                               dict(z=name == "DP-informed", past_inflows=name == "DP-belief")))


# ============================================================================ SDDP

def sddp_input(s: System, pr: RegimeProcess, mode: str, cfg: dict, test: dict) -> dict:
    T = s.T
    sc = cfg["sddp"]
    inp = dict(system=s.to_json(), mode=mode, iterations=sc["iterations"], time_limit=sc["time_limit"],
               seed=sc["seed"], sim_paths=sc["sim_paths"], energy_scale=sc.get("energy_scale", 1.0),
               objective_scale=sc.get("objective_scale", 1.0), highs_options=sc.get("highs_options", {}),
               scenarios=dict(test=dict(inflow=test["inflow"].tolist(), z=test["z"].tolist())))
    if mode == "informed":
        inp["transitions"] = [pr.p_init.reshape(1, 2).tolist()] + [pr.P.tolist()] * (T - 1)
        inp["support"] = [[dict(points=pr.points[pr.month(t), z].tolist(), probs=pr.probs[pr.month(t), z].tolist())
                           for z in range(2)] for t in range(T)]
    else:
        marg = pr.regime_marginal(T)
        sup = []
        for t in range(T):
            pts, w = pr.independent_support(t, marg)
            sup.append(dict(points=pts.tolist(), probs=w.tolist()))
        inp["support"] = sup
    return inp


def cmd_sddp(exp, cfg, workers):
    jobs = []
    for p in cfg["persistence"]:
        s, pr, sc = load_case(exp, p)
        for mode in ("informed", "independent"):
            w = wdir(exp, p)
            ip, op = w / f"sddp_{mode}_in.json", w / f"sddp_{mode}_out.json"
            ip.write_text(json.dumps(sddp_input(s, pr, mode, cfg, sc["test"])))
            cmd = ["julia", "--project=julia", "julia/sddp_hydro.jl", "run", str(ip), str(op)]
            jobs.append((p, mode, cmd, w / f"sddp_{mode}.log", op))

    def run(job):
        p, mode, cmd, logf, op = job
        t0 = time.perf_counter()
        with open(logf, "w") as fh:
            r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        return job, r.returncode, time.perf_counter() - t0

    with cf.ThreadPoolExecutor(workers) as ex:
        for job, rc, secs in ex.map(run, jobs):
            p, mode, cmd, logf, op = job
            print(f"{exp} {pkey(p)} SDDP-{mode}: exit {rc}, {secs:.0f} s; {logf.read_text().strip()[-300:]}")
            if rc != 0:
                continue
            score_sddp(exp, p, mode, op, secs)


def score_sddp(exp, p, mode, op: Path, wall: float):
    s, pr, sc = load_case(exp, p)
    out = json.loads(op.read_text())
    sim = out.pop("sim_test")
    X = np.fromfile(sim["file"], dtype=np.float64).reshape(sim["shape"])
    ev_raw = evaluate(s, sc["test"], X)
    jl = np.asarray(sim["objective"])
    mismatch = float(np.abs(jl - ev_raw["per_path"]["total"].to_numpy()).max())
    # Repair: SDDP's own storage decisions v_{t+1}, re-dispatched stage by stage by the common stage LP with a
    # tracking weight above every marginal cost (exact tracking of feasible targets). This removes the LP round-off
    # that SDDP.jl's subproblems accumulate as cuts pile up without changing the rule.
    from rlsddp.stagelp import StageLP
    lp = StageLP(s, 1.5 * s.max_marginal_cost())
    n, T, _ = X.shape
    v = np.tile(s.v0, (n, 1)).astype(float)
    Xr, okr = np.zeros_like(X), np.ones((n, T), bool)
    sv = s.slices["v"]
    for t in range(T):
        u = np.clip(X[:, t, sv], 0, s.v_max)
        Xr[:, t], okr[:, t] = lp.solve_batch(t, v, sc["test"]["inflow"][:, t], u)
        v = Xr[:, t, sv]
    ev = evaluate(s, sc["test"], Xr, okr)
    rep = dict(raw_feas=ev_raw["feas"], raw_mean_total=float(ev_raw["per_path"]["total"].mean()),
               repaired_minus_raw_mean=float((ev["per_path"]["total"] - ev_raw["per_path"]["total"]).mean()),
               repaired_minus_raw_max_abs=float((ev["per_path"]["total"] - ev_raw["per_path"]["total"]).abs().max()),
               max_storage_change=float(np.abs(Xr[:, :, sv] - X[:, :, sv]).max()),
               raw_paths_energy_res_gt_1em3=int((ev_raw["per_path"]["max_energy_res"] > 1e-3).sum()),
               repair_lp_seconds=lp.seconds)
    log = dict(out, wall_seconds=wall, test_sim_seconds=sim["seconds"], objective_mismatch_vs_python=mismatch,
               repair=rep)
    (rdir(exp, p) / f"sddp_{mode}_log.json").write_text(json.dumps(log, indent=1))
    info = dict(bound=out["bound"], inmodel_mean=out["inmodel_mean"], inmodel_se=out["inmodel_se"],
                iterations=out["iterations"], status=out["status"], train_seconds=out["train_seconds"],
                decision_seconds=sim["seconds"], decisions=int(X.shape[0] * X.shape[1]),
                objective_mismatch_vs_python=mismatch, repair=rep,
                information=dict(z=mode == "informed", past_inflows=False))
    save_method(exp, p, f"SDDP-{mode}", ev, info)
    print(f"    raw feasible {ev_raw['feas']['feasible']} (max energy residual {ev_raw['feas']['max_energy_res']:.3g}); "
          f"repaired - raw mean {rep['repaired_minus_raw_mean']:.4g}, max storage change {rep['max_storage_change']:.3g}")
    Path(sim["file"]).unlink(missing_ok=True)


# ============================================================================ rules

def cmd_rules(exp, cfg):
    for p in cfg["persistence"]:
        s, pr, sc = load_case(exp, p)
        sim = simulate(GreedyPolicy(s), s, sc["test"])
        save_method(exp, p, "Greedy", evaluate(s, sc["test"], sim["X"], sim["ok"]),
                    dict(decision_seconds=sim["seconds"], decisions=sim["decisions"], information=dict(z=False)))
        rows = []
        for lm in cfg["rule"]["lam_mult"]:
            lam = lm * s.max_marginal_cost()
            for phi in cfg["rule"]["phi"]:
                sm = simulate(RuleCurvePolicy(s, phi, lam), s, sc["val"])
                ev = evaluate(s, sc["val"], sm["X"], sm["ok"])
                rows.append(dict(phi=phi, lam=lam, lam_mult=lm, val_mean_total=float(ev["per_path"]["total"].mean())))
        tun = pd.DataFrame(rows)
        tun.to_csv(rdir(exp, p) / "rule_tuning.csv", index=False)
        best = tun.loc[tun["val_mean_total"].idxmin()]
        pol = RuleCurvePolicy(s, float(best["phi"]), float(best["lam"]))
        sim = simulate(pol, s, sc["test"])
        save_method(exp, p, "Rule-curve", evaluate(s, sc["test"], sim["X"], sim["ok"]),
                    dict(phi=float(best["phi"]), lam=float(best["lam"]), decision_seconds=sim["seconds"],
                         decisions=sim["decisions"], tuned_on="validation", n_configs=len(rows),
                         information=dict(z=False)))


# ============================================================================ RL

def rl_dir(exp, p, variant, tag) -> Path:
    return WORK / exp / pkey(p) / "rl" / variant / tag


def reward_scale(exp, p, cfg) -> float:
    rs = cfg["rl"]["reward_scale"]
    if isinstance(rs, (int, float)):
        return float(rs)
    return float(json.loads((rdir(exp, p) / "scenarios" / "info.json").read_text())["reward_scale"])


def cmd_rl_job(exp, cfg, a):
    from rlsddp.rl import train_sac
    p = "fit" if a.p == "fit" else float(a.p)
    s, pr, sc = load_case(exp, p)
    out = rl_dir(exp, p, a.variant, a.tag)
    meta = train_sac(s, sc["train"], sc["val"], a.variant == "informed", a.lam, a.lr, int(cfg["rl"]["steps"]),
                     a.seed, out, int(cfg["rl"]["eval_every"]), reward_scale(exp, p, cfg))
    print(f"done {out}: best val {meta['best_val']:.6g} at {meta['best_step']}, {meta['wall_seconds']:.0f} s")


def launch(exp, jobs, workers):
    """jobs: list of (p, variant, lam, lr, seed, tag); skips finished ones; runs as separate processes."""
    todo = [j for j in jobs if not (rl_dir(exp, j[0], j[1], j[5]) / "meta.json").exists()]
    print(f"{len(jobs)} RL jobs, {len(todo)} to run, {workers} workers")

    def run(j):
        p, variant, lam, lr, seed, tag = j
        d = rl_dir(exp, p, variant, tag)
        d.mkdir(parents=True, exist_ok=True)
        cmd = [PY, str(ROOT / "scripts" / "run.py"), "--exp", exp, "rl-job", "--p", str(p), "--variant", variant,
               "--lam", str(lam), "--lr", str(lr), "--seed", str(seed), "--tag", tag]
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        t0 = time.perf_counter()
        with open(d / "stdout.txt", "w") as fh:
            r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
        return j, r.returncode, time.perf_counter() - t0

    with cf.ThreadPoolExecutor(workers) as ex:
        for j, rc, secs in ex.map(run, todo):
            print(f"  {exp} {pkey(j[0])} {j[1]:10s} {j[5]:28s} exit {rc} {secs:.0f} s", flush=True)


def tune_configs(exp, p, cfg):
    s = System.load(rdir(exp, p) / "system.json")
    out = []
    for lm in cfg["rl"]["lam_mult"]:
        for lr in cfg["rl"]["lr"]:
            out.append((lm * s.max_marginal_cost(), lr, f"tune_lam{lm:g}_lr{lr:g}"))
    return out


def cmd_rl_tune(exp, cfg, workers):
    jobs = [(p, v, lam, lr, cfg["rl"]["tune_seed"], tag) for p in cfg["persistence"] for v in ("informed", "restricted")
            for lam, lr, tag in tune_configs(exp, p, cfg)]
    launch(exp, jobs, workers)


def selection(exp, p, cfg) -> dict:
    sel = {}
    for v in ("informed", "restricted"):
        rows = []
        for lam, lr, tag in tune_configs(exp, p, cfg):
            m = json.loads((rl_dir(exp, p, v, tag) / "meta.json").read_text())
            rows.append(dict(tag=tag, lam=lam, lr=lr, best_val=m["best_val"], best_step=m["best_step"],
                             wall=m["wall_seconds"]))
        best = min(rows, key=lambda r: r["best_val"])
        sel[v] = dict(chosen=best, candidates=rows)
    (rdir(exp, p) / "rl_selection.json").write_text(json.dumps(sel, indent=1))
    return sel


def cmd_rl_final(exp, cfg, workers, only=None):
    jobs = []
    for p in cfg["persistence"]:
        if only is not None and pkey(p) != pkey("fit" if only == "fit" else float(only)):
            continue
        sel = selection(exp, p, cfg)
        for v in ("informed", "restricted"):
            c = sel[v]["chosen"]
            jobs += [(p, v, c["lam"], c["lr"], sd, f"final_seed{sd}") for sd in cfg["rl"]["seeds"]]
    launch(exp, jobs, workers)


def cmd_rl_eval(exp, cfg):
    from rlsddp.rl import evaluate_sac, load_sac
    for p in cfg["persistence"]:
        s, pr, sc = load_case(exp, p)
        curves = {}
        for v in ("informed", "restricted"):
            name = f"RL-{v}"
            totals, seeds_meta = [], []
            for sd in cfg["rl"]["seeds"]:
                d = rl_dir(exp, p, v, f"final_seed{sd}")
                if not (d / "meta.json").exists():
                    print(f"  missing {d}")
                    continue
                model, obs_fn, meta = load_sac(d, s)
                ev, sim, pol = evaluate_sac(model, s, sc["test"], obs_fn, meta["lam"], v == "informed")
                info = dict(seed=sd, lam=meta["lam"], lr=meta["lr"], best_step=meta["best_step"],
                            best_val=meta["best_val"], train_seconds=meta["train_seconds"],
                            eval_seconds_during_training=meta["eval_seconds"], wall_seconds=meta["wall_seconds"],
                            train_lp_solves=meta["train_lp_solves"], train_lp_seconds=meta["train_lp_seconds"],
                            train_lp_failures=meta["train_lp_failures"], steps=meta["steps"],
                            decision_seconds=sim["seconds"], decisions=sim["decisions"],
                            test_lp_seconds=pol.lp.seconds, test_lp_failures=pol.lp.failures,
                            information=dict(z=v == "informed", past_inflows=False))
                save_method(exp, p, f"{name}_seed{sd}", ev, info)
                totals.append(ev["per_path"])
                seeds_meta.append(info)
                curves[f"{v}_seed{sd}"] = meta["curve"]
            for lam, lr, tag in tune_configs(exp, p, cfg):
                m = json.loads((rl_dir(exp, p, v, tag) / "meta.json").read_text())
                curves[f"{v}_{tag}"] = m["curve"]
            if totals:                                   # seed-averaged per-path metrics for paired comparisons
                avg = sum(t.drop(columns=["any_unserved"]) for t in totals) / len(totals)
                avg["any_unserved"] = sum(t["any_unserved"].astype(float) for t in totals) / len(totals)
                avg["path"] = totals[0]["path"]
                d = rdir(exp, p) / "methods"
                avg.to_parquet(d / f"{name}.parquet")
                summ = summarize(avg)
                (d / f"{name}.json").write_text(json.dumps(dict(name=name, **summ, seeds=seeds_meta,
                                                                note="per-path metrics averaged over seeds"),
                                                           indent=1, default=float))
        (rdir(exp, p) / "rl_curves.json").write_text(json.dumps(curves))


# ============================================================================ tabular Q-learning (A only)

def tabq_run(job):
    """One learner: (p, variant, power, eps0, seed). Hydrology and exploration streams depend on (seed, p) only, so
    informed and restricted runs with the same seed see the same months (common random numbers)."""
    from rlsddp.tabq import TabularQ, policy_value
    p, variant, power, eps0, seed = job
    cfg = load_cfg("A")
    tq = cfg["tabq"]
    s, pr, sc = load_case("A", p)
    g = SingleGrid(s, pr, tq["grid"])
    _, J = g.solve_informed()
    q = TabularQ(g, informed=variant == "informed")
    rng = np.random.default_rng([7, int(seed), int(round(float(p) * 100))])
    curve, pols, done = [], {}, 0
    for ck in tq["checkpoints"]:
        while done < ck:
            m = min(int(tq["chunk"]), ck - done)
            q.train(pr.sample(m, s.T, int(rng.integers(2**31))), power, eps0, int(rng.integers(2**31)))
            done += m
        pol = q.greedy()
        val = simulate(q.policy(), s, sc["val"])
        vmean = float(evaluate(s, sc["val"], val["X"], val["ok"])["per_path"]["total"].mean())
        curve.append(dict(episodes=ck, months=ck * s.T, exact=policy_value(g, pol), val_mean=vmean,
                          visited_sa=int((q.N > 0).sum()), train_seconds=q.seconds))
        pols[ck] = pol
    return dict(p=p, variant=variant, power=power, eps0=eps0, seed=seed, J_dp=J, curve=curve, pols=pols)


def cmd_tabq(exp, cfg, workers):
    """Tune (power, eps0) on validation with the tuning seed, separately per persistence, variant and budget (the
    full budget and SAC's 80k months); train the final seeds; score the chosen budgets on test."""
    from rlsddp.tabq import policy_value
    assert exp == "A"
    tq = cfg["tabq"]
    grid_cfgs = [(w, e) for w in tq["power"] for e in tq["eps0"]]
    budgets = {"": tq["checkpoints"][-1], "-80k": tq["sac_budget_episodes"]}
    jobs = [(p, v, w, e, tq["tune_seed"]) for p in cfg["persistence"] for v in ("informed", "restricted")
            for w, e in grid_cfgs]
    with cf.ProcessPoolExecutor(workers) as ex:
        tune = list(ex.map(tabq_run, jobs))
    chosen = {}
    for r in tune:
        for suf, ep in budgets.items():
            c = next(c for c in r["curve"] if c["episodes"] == ep)
            k = (pkey(r["p"]), r["variant"], suf)
            if k not in chosen or c["val_mean"] < chosen[k]["val_mean"]:
                chosen[k] = dict(power=r["power"], eps0=r["eps0"], val_mean=c["val_mean"])
    final_jobs = sorted({(p, v, chosen[(pkey(p), v, suf)]["power"], chosen[(pkey(p), v, suf)]["eps0"], sd)
                         for p in cfg["persistence"] for v in ("informed", "restricted") for suf in budgets
                         for sd in tq["seeds"]}, key=str)
    with cf.ProcessPoolExecutor(workers) as ex:
        final = list(ex.map(tabq_run, final_jobs))
    for p in cfg["persistence"]:
        s, pr, sc = load_case(exp, p)
        g = SingleGrid(s, pr, tq["grid"])
        _, J = g.solve_informed()
        poli, _ = g.solve_independent()
        curves = dict(J_dp=J, J_dp_independent_exact=policy_value(g, poli[:, :, None, :]),
                      tune=[{k: r[k] for k in ("variant", "power", "eps0", "seed", "curve")} for r in tune
                            if r["p"] == p],
                      final=[{k: r[k] for k in ("variant", "power", "eps0", "seed", "curve")} for r in final
                             if r["p"] == p],
                      chosen={f"{v}{suf}": chosen[(pkey(p), v, suf)] for v in ("informed", "restricted")
                              for suf in budgets})
        (rdir(exp, p) / "tabq_curves.json").write_text(json.dumps(curves, indent=1, default=float))
        for v in ("informed", "restricted"):
            for suf, ep in budgets.items():
                ch = chosen[(pkey(p), v, suf)]
                name, totals, seeds_meta = f"QL-{v}{suf}", [], []
                for r in final:
                    if not (r["p"] == p and r["variant"] == v and r["power"] == ch["power"] and r["eps0"] == ch["eps0"]):
                        continue
                    pol = r["pols"][ep]
                    pobj = (DPInformed(g, pol, name) if v == "informed" else DPIndependent(g, pol[:, :, 0, :], name))
                    sim = simulate(pobj, s, sc["test"])
                    ev = evaluate(s, sc["test"], sim["X"], sim["ok"])
                    c = next(c for c in r["curve"] if c["episodes"] == ep)
                    np.save(wdir(exp, p) / f"tabq_{name}_seed{r['seed']}_policy.npy", pol)
                    info = dict(seed=r["seed"], power=ch["power"], eps0=ch["eps0"], episodes=ep, months=ep * s.T,
                                best_val=c["val_mean"], best_step=ep * s.T, exact_value=c["exact"],
                                train_seconds=c["train_seconds"], visited_sa=c["visited_sa"],
                                decision_seconds=sim["seconds"], decisions=sim["decisions"],
                                information=dict(z=v == "informed", past_inflows=False))
                    save_method(exp, p, f"{name}_seed{r['seed']}", ev, info)
                    totals.append(ev["per_path"])
                    seeds_meta.append(info)
                avg = sum(t.drop(columns=["any_unserved"]) for t in totals) / len(totals)
                avg["any_unserved"] = sum(t["any_unserved"].astype(float) for t in totals) / len(totals)
                avg["path"] = totals[0]["path"]
                d = rdir(exp, p) / "methods"
                avg.to_parquet(d / f"{name}.parquet")
                (d / f"{name}.json").write_text(json.dumps(dict(name=name, **summarize(avg), seeds=seeds_meta,
                                                                note="per-path metrics averaged over seeds"),
                                                           indent=1, default=float))
        print(f"A {pkey(p)}: tabular Q-learning done, chosen {curves['chosen']}")


# ============================================================================ collect

PAIRS = [("RL-informed", "RL-restricted"), ("RL-informed", "SDDP-informed"), ("SDDP-informed", "SDDP-independent"),
         ("RL-restricted", "SDDP-independent"), ("RL-informed", "Greedy"), ("RL-informed", "Rule-curve"),
         ("SDDP-informed", "Rule-curve"), ("SDDP-informed", "DP-informed"), ("RL-informed", "DP-informed"),
         ("RL-restricted", "DP-belief"), ("DP-belief", "DP-informed"), ("DP-independent", "SDDP-independent"),
         ("QL-informed", "QL-restricted"), ("QL-informed", "DP-informed"), ("QL-restricted", "DP-independent"),
         ("QL-informed-80k", "QL-restricted-80k"), ("QL-informed-80k", "RL-informed"),
         ("QL-restricted-80k", "RL-restricted")]
MAIN = ["DP-informed", "DP-belief", "DP-independent", "SDDP-informed", "SDDP-independent", "RL-informed",
        "RL-restricted", "QL-informed", "QL-restricted", "QL-informed-80k", "QL-restricted-80k", "Rule-curve", "Greedy"]


def cmd_collect(exp, cfg):
    rows, pairs, seeds = [], [], []
    for p in cfg["persistence"]:
        d = rdir(exp, p) / "methods"
        per = {}
        for name in MAIN:
            if not (d / f"{name}.parquet").exists():
                continue
            per[name] = pd.read_parquet(d / f"{name}.parquet")
            meta = json.loads((d / f"{name}.json").read_text())
            row = {k: v for k, v in meta.items() if isinstance(v, (int, float, str, bool))}
            row.update(summarize(per[name]))               # statistics always recomputed from the per-path file
            rows.append(dict(exp=exp, p=pkey(p), method=name, **row))
            if name.startswith(("RL-", "QL-")):
                for sm in meta.get("seeds", []):
                    js = json.loads((d / f"{name}_seed{sm['seed']}.json").read_text())
                    js.update(summarize(pd.read_parquet(d / f"{name}_seed{sm['seed']}.parquet")))
                    seeds.append(dict(exp=exp, p=pkey(p), method=name, seed=sm["seed"], mean_total=js["mean_total"],
                                      cvar95_total=js["cvar95_total"], mean_unserved=js["mean_unserved"],
                                      best_val=sm["best_val"], best_step=sm["best_step"],
                                      train_seconds=sm["train_seconds"], mean_track=js["mean_track"],
                                      feasible=js["feas"]["feasible"], failures=js["failures"]))
        ref = "DP-informed" if "DP-informed" in per else "SDDP-informed"
        extra = [(m, ref) for m in per if m != ref and (m, ref) not in PAIRS and (ref, m) not in PAIRS]
        for a, b in PAIRS + extra:
            if a in per and b in per:
                assert (per[a]["path"].to_numpy() == per[b]["path"].to_numpy()).all()
                m, lo, hi = paired_ci(per[a]["total"].to_numpy(), per[b]["total"].to_numpy())
                ref = per[b]["total"].mean()
                pairs.append(dict(exp=exp, p=pkey(p), a=a, b=b, mean_diff=m, ci_lo=lo, ci_hi=hi,
                                  pct=100 * m / abs(ref), n=len(per[a])))
    out = RES / exp
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(seeds).to_csv(out / "rl_seeds.csv", index=False)
    pd.set_option("display.width", 220)
    with open(out / "summary.md", "w") as fh:
        cols = ["p", "method", "n", "mean_total", "se_total", "median_total", "cvar95_total", "mean_op",
                "mean_terminal", "mean_unserved", "frac_any_unserved", "mean_min_storage", "failures"]
        df = pd.DataFrame(rows)
        fh.write(f"# Experiment {exp} summary (test set)\n\n```\n{df[[c for c in cols if c in df]].to_string(index=False)}\n```\n\n")
        fh.write(f"## Paired differences a - b (bootstrap 95% CI over test paths)\n\n```\n{pd.DataFrame(pairs).to_string(index=False)}\n```\n\n")
        if seeds:
            fh.write(f"## RL seeds\n\n```\n{pd.DataFrame(seeds).to_string(index=False)}\n```\n")
    print((out / "summary.md").read_text())


def cmd_env(exp, cfg):
    import gymnasium, highspy, scipy, stable_baselines3, torch  # noqa: F401
    info = dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                cpu=subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                   text=True).stdout.strip(), ncpu=os.cpu_count(),
                packages={m.__name__: m.__version__ for m in (np, pd, torch, stable_baselines3, gymnasium, scipy)},
                highspy=getattr(highspy, "__version__", "1.16.0 (pip metadata)"),
                julia=subprocess.run(["julia", "--version"], capture_output=True, text=True).stdout.strip())
    (RES / "environment.json").write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["A", "B"])
    ap.add_argument("cmd")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--p")
    ap.add_argument("--variant")
    ap.add_argument("--lam", type=float)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tag")
    a = ap.parse_args()
    cfg = load_cfg(a.exp)
    (RES / a.exp).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    {"scenarios": lambda: cmd_scenarios(a.exp, cfg), "dp": lambda: cmd_dp(a.exp, cfg),
     "sddp": lambda: cmd_sddp(a.exp, cfg, a.workers), "rules": lambda: cmd_rules(a.exp, cfg),
     "rl-tune": lambda: cmd_rl_tune(a.exp, cfg, a.workers), "rl-final": lambda: cmd_rl_final(a.exp, cfg, a.workers, a.p),
     "rl-eval": lambda: cmd_rl_eval(a.exp, cfg), "rl-job": lambda: cmd_rl_job(a.exp, cfg, a),
     "tabq": lambda: cmd_tabq(a.exp, cfg, a.workers), "collect": lambda: cmd_collect(a.exp, cfg), "env": lambda: cmd_env(a.exp, cfg)}[a.cmd]()
    if a.cmd != "rl-job":
        with open(RES / a.exp / "run_log.jsonl", "a") as fh:
            fh.write(json.dumps(dict(cmd=a.cmd, seconds=time.perf_counter() - t0, finished=time.ctime())) + "\n")
