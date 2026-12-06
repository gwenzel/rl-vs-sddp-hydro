"""Observed two-state climate regime (0 = dry, 1 = normal) with regime- and month-conditional discrete inflows.

Timing (every method): at stage t the regime z_t is drawn from P(. | z_{t-1}) (from p_init at t = 1), then the
inflow vector i_t is drawn from the discrete distribution of (month(t), z_t), independently of everything else
given z_t. A policy deciding at stage t sees at most (v_t, t, i_t, z_t); never z_{t+1}, i_{t+1}, ...
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DRY, NORMAL = 0, 1


@dataclass(frozen=True)
class RegimeProcess:
    p_init: np.ndarray            # [2] distribution of z_1
    P: np.ndarray                 # [2, 2] P[z, z'] = P(z_{t+1} = z' | z_t = z), the same every stage
    points: np.ndarray            # [12, 2, K, R] inflow support by calendar month and regime
    probs: np.ndarray             # [12, 2, K]
    month0: int = 0
    meta: dict | None = None

    @property
    def R(self) -> int:
        return self.points.shape[-1]

    def month(self, t: int) -> int:
        return (self.month0 + t) % 12

    def regime_marginal(self, T: int) -> np.ndarray:
        """[T, 2] marginal P(z_t) implied by p_init and P (t = 0-based stage)."""
        out = np.zeros((T, 2))
        p = self.p_init.copy()
        for t in range(T):
            out[t] = p
            p = p @ self.P
        return out

    def independent_support(self, t: int, marg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Stagewise-independent marginal inflow distribution at stage t: the regime mixture, duplicates merged."""
        m = self.month(t)
        pts = np.concatenate([self.points[m, 0], self.points[m, 1]])
        pr = np.concatenate([marg[t, 0] * self.probs[m, 0], marg[t, 1] * self.probs[m, 1]])
        uniq, inv = np.unique(pts.round(9), axis=0, return_inverse=True)
        w = np.zeros(len(uniq))
        np.add.at(w, inv.ravel(), pr)
        keep = w > 0
        return uniq[keep], w[keep]

    def conditional_mean(self) -> np.ndarray:
        """[12, 2, R] E[i | month, z]."""
        return np.einsum("mzk,mzkr->mzr", self.probs, self.points)

    def sample(self, n: int, T: int, seed: int) -> dict:
        """Scenario set: z [n, T] (int), k [n, T] (support index), inflow [n, T, R]."""
        rng = np.random.default_rng(seed)
        z = np.zeros((n, T), dtype=np.int64)
        k = np.zeros((n, T), dtype=np.int64)
        inflow = np.zeros((n, T, self.R))
        z[:, 0] = (rng.random(n) >= self.p_init[DRY]).astype(np.int64)        # dry with prob p_init[0]
        for t in range(T):
            if t > 0:
                stay_dry = rng.random(n) < self.P[DRY, DRY]
                stay_norm = rng.random(n) < self.P[NORMAL, NORMAL]
                prev = z[:, t - 1]
                z[:, t] = np.where(prev == DRY, np.where(stay_dry, DRY, NORMAL), np.where(stay_norm, NORMAL, DRY))
            m = self.month(t)
            u = rng.random(n)
            for zz in (DRY, NORMAL):
                sel = z[:, t] == zz
                cdf = np.cumsum(self.probs[m, zz])
                kk = np.minimum(np.searchsorted(cdf, u[sel], side="right"), len(cdf) - 1)
                k[sel, t] = kk
                inflow[sel, t] = self.points[m, zz][kk]
        return dict(z=z, k=k, inflow=inflow, seed=seed)

    def with_persistence(self, p_stay: float) -> "RegimeProcess":
        P = np.array([[p_stay, 1 - p_stay], [1 - p_stay, p_stay]])
        return RegimeProcess(self.p_init.copy(), P, self.points, self.probs, self.month0,
                             dict(self.meta or {}, p_stay=p_stay))

    def to_json(self) -> dict:
        return dict(p_init=self.p_init.tolist(), P=self.P.tolist(), points=self.points.tolist(),
                    probs=self.probs.tolist(), month0=self.month0, meta=self.meta or {})

    @staticmethod
    def from_json(d: dict) -> "RegimeProcess":
        return RegimeProcess(np.asarray(d["p_init"], float), np.asarray(d["P"], float),
                             np.asarray(d["points"], float), np.asarray(d["probs"], float), int(d.get("month0", 0)),
                             d.get("meta"))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json()))

    @staticmethod
    def load(path: Path) -> "RegimeProcess":
        return RegimeProcess.from_json(json.loads(Path(path).read_text()))


def simple_process(cfg: dict) -> RegimeProcess:
    """Experiment A: dry {0,1,2}, normal {2,3,4} with probs {.25,.5,.25}, same in every month (or scaled by the
    deterministic month multiplier cfg['season_inflow'] if given)."""
    p = float(cfg["p_stay"])
    pts = np.zeros((12, 2, 3, 1))
    pts[:, DRY, :, 0] = cfg["dry_support"]
    pts[:, NORMAL, :, 0] = cfg["normal_support"]
    if cfg.get("season_inflow"):
        pts = pts * np.asarray(cfg["season_inflow"], float)[:, None, None, None]
    probs = np.tile(np.asarray(cfg["support_probs"], float), (12, 2, 1))
    return RegimeProcess(np.array([cfg["p_dry_init"], 1 - cfg["p_dry_init"]], float),
                         np.array([[p, 1 - p], [1 - p, p]]), pts, probs, 0, dict(p_stay=p, synthetic=True))


def save_scenarios(path: Path, scen: dict) -> None:
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in scen.items()})


def load_scenarios(path: Path) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
