"""Common simulator and evaluator. Every method's trajectory is scored here from its dispatch vectors alone."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .system import System


def simulate(policy, sys: System, scen: dict) -> dict:
    """Roll `policy` forward on the scenario set. At stage t the policy receives only (t, v_t, i_t) and, if
    policy.informed, z_t. Returns X [n, T, ncol], ok [n, T] and timing."""
    inflow, z = scen["inflow"], scen["z"]
    n, T = z.shape
    v = np.tile(sys.v0, (n, 1)).astype(float)
    X = np.zeros((n, T, sys.ncol))
    ok = np.ones((n, T), dtype=bool)
    policy.reset(n)
    t0 = time.perf_counter()
    for t in range(T):
        obs = dict(inflow=inflow[:, t].copy())
        if policy.informed:
            obs["z"] = z[:, t].copy()
        X[:, t], ok[:, t] = policy.decide(t, v.copy(), obs)
        v = np.where(ok[:, t, None], X[:, t, sys.slices["v"]], v)       # a failed solve keeps nothing hidden: flagged
    return dict(X=X, ok=ok, seconds=time.perf_counter() - t0, decisions=n * T)


def evaluate(sys: System, scen: dict, X: np.ndarray, ok: np.ndarray | None = None, tol: float = 1e-5) -> dict:
    """Per-path metrics and feasibility checks recomputed from the dispatch X [n, T, ncol]."""
    n, T, _ = X.shape
    ok = np.ones((n, T), bool) if ok is None else ok
    s = sys.slices
    W, B, U = sys.matrices()
    c = sys.cost_vector()
    v_out = X[:, :, s["v"]]
    v_in = np.concatenate([np.tile(sys.v0, (n, 1))[:, None], v_out[:, :-1]], axis=1)
    water_res = np.einsum("rc,ntc->ntr", W, X) - (v_in + scen["inflow"])
    dem = np.stack([sys.node_demand(t) for t in range(T)])            # [T, nodes]
    energy_res = np.einsum("bc,ntc->ntb", B, X) - dem[None]
    lo = np.stack([sys.bounds(t)[0] for t in range(T)])
    hi = np.stack([sys.bounds(t)[1] for t in range(T)])
    phys = slice(0, sys.n_phys)
    bound_viol = np.maximum(lo[None] - X, 0)[..., phys].max(axis=-1)
    bound_viol = np.maximum(bound_viol, np.maximum(X - hi[None], 0)[..., phys].max(axis=-1))
    stage_cost = X @ c                                                  # [n, T] physical cost (dp, dm priced 0)
    op = stage_cost.sum(axis=1)
    term = -(v_out[:, -1] @ sys.c_terminal)
    unserved = X[:, :, s["l"]].sum(axis=-1)                             # [n, T]
    thermal = X[:, :, s["g"]].sum(axis=-1)
    spill = X[:, :, s["q"]].sum(axis=-1)
    track = (X[:, :, s["dp"]] + X[:, :, s["dm"]]).sum(axis=-1)          # |v_out - u| summed over regions
    stor = np.concatenate([np.tile(sys.v0, (n, 1))[:, None], v_out], axis=1).sum(axis=-1)   # [n, T+1] total
    per_path = pd.DataFrame(dict(
        path=np.arange(n), op_cost=op, terminal=term, total=op + term, unserved=unserved.sum(axis=1),
        any_unserved=(unserved > 1e-6).any(axis=1), thermal=thermal.sum(axis=1), spill=spill.sum(axis=1),
        min_storage=stor.min(axis=1), end_storage=stor[:, -1], track_mean=track.mean(axis=1),
        failures=(~ok).sum(axis=1),
        max_water_res=np.abs(water_res).max(axis=(1, 2)), max_energy_res=np.abs(energy_res).max(axis=(1, 2)),
        max_bound_viol=bound_viol.max(axis=1),
    ))
    feas = dict(
        max_water_res=float(np.nanmax(np.abs(water_res))), max_energy_res=float(np.nanmax(np.abs(energy_res))),
        max_bound_viol=float(np.nanmax(bound_viol)), solver_failures=int((~ok).sum()),
        feasible=bool(np.nanmax(np.abs(water_res)) < tol * max(1, sys.v_max.max())
                      and np.nanmax(np.abs(energy_res)) < tol * max(1, dem.max())
                      and np.nanmax(bound_viol) < tol * max(1, sys.v_max.max()) and ok.all()),
    )
    traj = dict(storage=stor, storage_r=np.concatenate([np.tile(sys.v0, (n, 1))[:, None], v_out], axis=1),
                thermal=thermal, unserved=unserved, spill=spill, stage_cost=stage_cost, track=track)
    return dict(per_path=per_path, feas=feas, traj=traj)


def cvar_upper(x: np.ndarray, alpha: float = 0.95) -> float:
    """Empirical upper-tail mean: average of the worst ceil((1 - alpha) n) values (costs: larger is worse)."""
    x = np.sort(np.asarray(x))[::-1]
    k = max(1, int(np.ceil((1 - alpha) * len(x) - 1e-9)))          # guard against 0.05 * 100 = 5.000...04
    return float(x[:k].mean())


def paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0, level: float = 0.95):
    """Mean of a - b over paired paths with a percentile bootstrap interval (paths resampled jointly)."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(axis=1)
    lo, hi = np.quantile(bs, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(d.mean()), float(lo), float(hi)


def summarize(per_path: pd.DataFrame) -> dict:
    t = per_path["total"].to_numpy()
    return dict(
        n=len(t), mean_total=float(t.mean()), se_total=float(t.std(ddof=1) / np.sqrt(len(t))),
        median_total=float(np.median(t)), cvar95_total=cvar_upper(t, 0.95),
        mean_op=float(per_path["op_cost"].mean()), mean_terminal=float(per_path["terminal"].mean()),
        mean_unserved=float(per_path["unserved"].mean()), total_unserved=float(per_path["unserved"].sum()),
        frac_any_unserved=float(per_path["any_unserved"].mean()), mean_min_storage=float(per_path["min_storage"].mean()),
        mean_end_storage=float(per_path["end_storage"].mean()), mean_track=float(per_path["track_mean"].mean()),
        failures=int(per_path["failures"].sum()),
    )
