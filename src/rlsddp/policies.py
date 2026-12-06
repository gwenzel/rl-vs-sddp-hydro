"""Policies evaluated by evaluate.simulate. Each sees only (t, v_t, i_t) and, if informed, z_t."""

from __future__ import annotations

import numpy as np

from .dp import SingleGrid
from .stagelp import StageLP
from .system import System


class Policy:
    informed = False
    name = "policy"

    def reset(self, n: int) -> None:
        pass

    def decide(self, t: int, v: np.ndarray, obs: dict):
        raise NotImplementedError


class TargetLPPolicy(Policy):
    """Proposes a storage-target fraction per region; the stage LP turns it into feasible dispatch."""

    def __init__(self, sys: System, lam: float, name: str):
        self.sys, self.lp, self.name = sys, StageLP(sys, lam), name

    def target_fraction(self, t, v, obs) -> np.ndarray:
        raise NotImplementedError

    def decide(self, t, v, obs):
        u = self.target_fraction(t, v, obs) * self.sys.v_max[None]
        return self.lp.solve_batch(t, v, obs["inflow"], u)


class GreedyPolicy(TargetLPPolicy):
    """Myopic: minimize this stage's cost; leftover water is stored (target = full, negligible weight)."""

    def __init__(self, sys: System):
        super().__init__(sys, 1e-6, "Greedy (myopic)")

    def target_fraction(self, t, v, obs):
        return np.ones_like(v)


class RuleCurvePolicy(TargetLPPolicy):
    """Constant storage-target fraction phi in every region and stage (tuned on validation)."""

    def __init__(self, sys: System, phi: float, lam: float):
        super().__init__(sys, lam, f"Rule curve (phi={phi:g})")
        self.phi = phi

    def target_fraction(self, t, v, obs):
        return np.full_like(v, self.phi)


class SACPolicy(TargetLPPolicy):
    def __init__(self, sys: System, model, obs_fn, lam: float, informed: bool, name: str):
        super().__init__(sys, lam, name)
        self.model, self.obs_fn, self.informed = model, obs_fn, informed

    def target_fraction(self, t, v, obs):
        o = self.obs_fn(t, v, obs["inflow"], obs.get("z"))
        a, _ = self.model.predict(o.astype(np.float32), deterministic=True)
        return np.clip(a, 0.0, 1.0)


class DPInformed(Policy):
    informed = True

    def __init__(self, grid: SingleGrid, pol: np.ndarray, name="DP (informed)"):
        self.g, self.pol, self.name = grid, pol, name

    def decide(self, t, v, obs):
        vi, ii = self.g.index(v, obs["inflow"])
        a = self.pol[t, vi, obs["z"], ii]
        return self.g.x_of(vi, ii, a), np.ones(len(vi), bool)


class DPIndependent(Policy):
    informed = False

    def __init__(self, grid: SingleGrid, pol: np.ndarray, name="DP (independent, misspecified)"):
        self.g, self.pol, self.name = grid, pol, name

    def decide(self, t, v, obs):
        vi, ii = self.g.index(v, obs["inflow"])
        a = self.pol[t, vi, ii]
        return self.g.x_of(vi, ii, a), np.ones(len(vi), bool)


class DPBelief(Policy):
    """Does not see z; keeps the Bayes posterior from its own past inflow observations."""
    informed = False

    def __init__(self, grid: SingleGrid, name="DP (belief, inflow history)"):
        self.g, self.name = grid, name

    def reset(self, n):
        self.pi = np.full(n, self.g.proc.p_init[0])

    def decide(self, t, v, obs):
        vi, ii = self.g.index(v, obs["inflow"])
        a, self.pi = self.g.belief_decide(t, vi, ii, self.pi)
        return self.g.x_of(vi, ii, a), np.ones(len(vi), bool)
