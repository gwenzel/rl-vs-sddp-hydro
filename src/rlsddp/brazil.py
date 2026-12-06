"""Experiment B: the four-subsystem Brazilian system from MSPPy's hydro_thermal example (data in data/brazil,
BSD-3, github.com/lingquant/msppy), with our own two-regime
inflow model fitted to the benchmark's 1931-2013 historical inflow record.

Physical parameters (storage and hydro bounds, initial storage, demand by month, thermal plants, deficit tiers,
exchange capacities and costs, spill cost) are the benchmark's. The inflow model is NOT the benchmark's (MSPPy fits a
log-normal periodic AR(1)); it is a regime-switching discretization built here, see fit_regime_process.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .process import DRY, NORMAL, RegimeProcess
from .system import System

DATA = Path(__file__).resolve().parents[2] / "data" / "brazil"
REGIONS = ("SE/CW", "S", "N", "NE")          # MSPPy order 0..3 (Southeast/Central-West, South, North, Northeast)
FILES = ["hydro.csv", "demand.csv", "deficit.csv", "exchange.csv", "exchange_cost.csv"] + \
        [f"thermal_{i}.csv" for i in range(4)] + [f"hist_{i}.csv" for i in range(4)]


def checksums() -> dict:
    return {f: hashlib.sha256((DATA / f).read_bytes()).hexdigest()[:16] for f in FILES}


def load_history() -> np.ndarray:
    """[years, 12, 4] historical monthly inflow energy for complete years (MSPPy's hist_i.csv), and the years."""
    hist = pd.concat([pd.read_csv(DATA / f"hist_{i}.csv", sep=";").set_index("YEAR") for i in range(4)], axis=1,
                     keys=range(4)).dropna()
    arr = np.stack([hist[i].to_numpy(dtype=float) for i in range(4)], axis=-1)
    return arr, hist.index.to_numpy()


def brazil_system(T: int, c_terminal: float | None = None) -> System:
    hydro = pd.read_csv(DATA / "hydro.csv", index_col=0)
    demand = pd.read_csv(DATA / "demand.csv", index_col=0, encoding="utf-8-sig").to_numpy(dtype=float)
    deficit = pd.read_csv(DATA / "deficit.csv", index_col=0, encoding="utf-8-sig")
    ex = pd.read_csv(DATA / "exchange.csv", index_col=0, encoding="utf-8-sig").to_numpy(dtype=float)
    exc = pd.read_csv(DATA / "exchange_cost.csv", index_col=0, encoding="utf-8-sig").to_numpy(dtype=float)
    th = [pd.read_csv(DATA / f"thermal_{i}.csv", index_col=0) for i in range(4)]
    edges = [(i, j) for i in range(5) for j in range(5) if i != j and ex[i, j] > 0]
    preg = np.concatenate([np.full(len(t), i) for i, t in enumerate(th)])
    plb = np.concatenate([t["LB"].to_numpy(float) for t in th])
    pub = np.concatenate([t["UB"].to_numpy(float) for t in th])
    pc = np.concatenate([t["OBJ"].to_numpy(float) for t in th])
    if c_terminal is None:
        c_terminal = float((pc * pub).sum() / pub.sum())          # capacity-weighted mean thermal cost
    return System(
        name="B_brazil4", regions=REGIONS, n_nodes=5, v_max=hydro["UB"].iloc[:4].to_numpy(float),
        h_max=hydro["UB"].iloc[8:12].to_numpy(float), v0=hydro["INITIAL"].iloc[:4].to_numpy(float), spill_cost=0.001,
        plant_region=preg, plant_lb=plb, plant_ub=pub, plant_cost=pc,
        deficit_depth=tuple(deficit["DEPTH"].astype(float).tolist()), deficit_cost=deficit["OBJ"].to_numpy(float),
        edges=tuple(edges), edge_cap=np.array([ex[e] for e in edges]), edge_cost=np.array([exc[e] for e in edges]),
        demand=demand, c_terminal=np.full(4, c_terminal), T=T, month0=0,
        meta=dict(source="MSPPy hydro_thermal example (github.com/lingquant/msppy, BSD-3), via data/brazil",
                  units="energy in MWmonth (MSPPy's units), cost in MSPPy's cost units (not converted to currency)",
                  node4="transshipment node (no demand, no generation), as in MSPPy",
                  c_terminal_rule="capacity-weighted mean thermal cost over all plants (our choice, not MSPPy's)",
                  checksums=checksums()),
    )


def drought_indicator(hist: np.ndarray, window: int = 12) -> np.ndarray:
    """Trailing `window`-month mean of the standardized log total inflow (all regions), month by month, flattened
    chronologically. NaN for the first window - 1 months. Uses only current and past hydrology."""
    tot = np.log(hist.sum(axis=-1))                                    # [years, 12]
    a = (tot - tot.mean(axis=0)) / tot.std(axis=0, ddof=1)
    flat = a.ravel()
    ind = np.full(flat.shape, np.nan)
    for t in range(window - 1, len(flat)):
        ind[t] = flat[t - window + 1: t + 1].mean()
    return ind


def fit_regime_process(K: int = 5, window: int = 12) -> tuple[RegimeProcess, dict]:
    """Two-regime model fitted to the historical record.

    1. z_t = dry when the 12-month trailing standardized total inflow is below its historical median.
    2. Persistence: pooled P(z_{t+1} = z_t), giving a symmetric chain with P(z_1 = dry) = 0.5 (the median split
       makes the stationary distribution ~ (0.5, 0.5)); the separate P(dry|dry), P(normal|normal) are reported.
    3. For every (month, regime), the historical 4-region inflow vectors of that class are sorted by total and split
       into K equal-count groups; each group's mean vector is a support point with probability = group share.
       Joint vectors keep the spatial correlation; given the regime, months are drawn independently.
    """
    hist, years = load_history()
    flat = hist.reshape(-1, 4)
    months = np.tile(np.arange(12), len(years))
    ind = drought_indicator(hist, window)
    valid = ~np.isnan(ind)
    thr = np.nanmedian(ind)
    z = np.where(ind < thr, DRY, NORMAL)
    zs = z[valid]
    same = (zs[1:] == zs[:-1])
    p_stay = float(same.mean())
    p_dd = float(((zs[:-1] == DRY) & (zs[1:] == DRY)).sum() / (zs[:-1] == DRY).sum())
    p_nn = float(((zs[:-1] == NORMAL) & (zs[1:] == NORMAL)).sum() / (zs[:-1] == NORMAL).sum())
    points = np.zeros((12, 2, K, 4))
    probs = np.zeros((12, 2, K))
    counts = np.zeros((12, 2), int)
    for m in range(12):
        for zz in (DRY, NORMAL):
            sel = valid & (months == m) & (z == zz)
            X = flat[sel]
            counts[m, zz] = len(X)
            order = np.argsort(X.sum(axis=1))
            groups = np.array_split(order, K)
            for k, g in enumerate(groups):
                points[m, zz, k] = X[g].mean(axis=0)
                probs[m, zz, k] = len(g) / len(X)
    # run lengths of the dry regime, in months
    runs, cur = [], 0
    for v in zs:
        if v == DRY:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    info = dict(years=[int(years[0]), int(years[-1])], n_years=len(years), months_used=int(valid.sum()),
                threshold=float(thr), frac_dry=float((zs == DRY).mean()), p_stay_pooled=p_stay,
                p_dry_dry=p_dd, p_normal_normal=p_nn, K=K, window=window, class_counts=counts.tolist(),
                mean_dry_run_months=float(np.mean(runs)), max_dry_run_months=int(np.max(runs)),
                hist_mean_by_month=flat.reshape(-1, 12, 4).mean(axis=0).tolist())
    P = np.array([[p_stay, 1 - p_stay], [1 - p_stay, p_stay]])
    proc = RegimeProcess(np.array([0.5, 0.5]), P, points, probs, 0,
                         dict(p_stay=p_stay, fitted=True, description="two-regime model fitted to MSPPy's 1931-2013 "
                              "historical inflows (our construction, not the benchmark's inflow model)"))
    return proc, info
