"""Tabular Q-learning for Experiment A (finite horizon, undiscounted, model-free).

State (t, v, i) for the restricted learner and (t, v, z, i) for the informed one, on the DP grid of step dv (dv = 1 is
exact for this instance: the DP is identical for dv = 1 ... 0.1). Action: next storage v' on the same grid, restricted
to the feasible set v' <= min(V_max, v + i). The dispatch for (v, i, v') is the DP's cost-minimizing one (equivalently
the stage LP with an exact-tracking weight), so the learner and the DP choose from the same action set and the only
difference is how Q is obtained: from sampled transitions, with no model.

Update after each sampled month (s, a, c, s'):
    Q_t(s, a) <- Q_t(s, a) + n(s, a)^(-w) [c + min_a' Q_{t+1}(s', a') - Q_t(s, a)],    Q_{T+1}(v') = -c_term v'
The restricted learner's observation (t, v, i) is Markov only when P(stay) = 0.5; otherwise its bootstrapped target
mixes regimes according to the visitation distribution, and Q-learning has no convergence guarantee to a good z-blind
policy (Singh, Jaakkola and Jordan 1994).
Exploration: epsilon-greedy with eps(s) = eps0 / sqrt(1 + n(s)) (GLIE). Q starts at 0, below the true cost-to-go
(which is positive except near the end), so untried actions look attractive. Ties go to the largest v', as in dp.py.

The restricted learner's table has no z axis; it never reads z (tests/test_tabq.py checks this).
"""

from __future__ import annotations

import time

import numpy as np
from numba import njit

from .dp import SingleGrid
from .policies import DPIndependent, DPInformed


@njit(cache=True)
def _greedy_action(q, amax):
    best, a = q[0], 0
    for b in range(1, amax + 1):
        if q[b] <= best:                     # ties toward the largest v'
            best, a = q[b], b
    return a, best


@njit(cache=True)
def _train(Q, N, Ns, C, AM, vg, cterm, zobs, ii, v0, power, eps0, seed):
    np.random.seed(seed)
    n, T = ii.shape
    for e in range(n):
        v = v0
        for t in range(T):
            z, i = zobs[e, t], ii[e, t]
            amax = AM[v, i]
            eps = eps0 / np.sqrt(1.0 + Ns[t, v, z, i])
            Ns[t, v, z, i] += 1
            if np.random.random() < eps:
                a = np.random.randint(0, amax + 1)
            else:
                a, _ = _greedy_action(Q[t, v, z, i], amax)
            c = C[v, i, a]
            if t == T - 1:
                target = c - cterm * vg[a]
            else:
                z2, i2 = zobs[e, t + 1], ii[e, t + 1]
                _, nxt = _greedy_action(Q[t + 1, a, z2, i2], AM[a, i2])
                target = c + nxt
            N[t, v, z, i, a] += 1
            Q[t, v, z, i, a] += (target - Q[t, v, z, i, a]) / N[t, v, z, i, a] ** power
            v = a


class TabularQ:
    def __init__(self, grid: SingleGrid, informed: bool):
        g = grid
        self.g, self.informed = g, informed
        self.nz = 2 if informed else 1
        T, nv, ni = g.sys.T, g.nv, len(g.ivals)
        self.Q = np.zeros((T, nv, self.nz, ni, nv))
        self.N = np.zeros((T, nv, self.nz, ni, nv), dtype=np.int64)
        self.Ns = np.zeros((T, nv, self.nz, ni), dtype=np.int64)
        self.AM = np.rint(np.minimum(g.V, g.vg[:, None] + g.ivals[None, :]) / g.dv).astype(np.int64)   # [v, i]
        self.C = np.where(np.isfinite(g.C), g.C, 0.0)                  # infeasible entries are never read
        self.cterm = float(g.sys.c_terminal[0])
        self.v0 = int(round(g.sys.v0[0] / g.dv))
        self.episodes = 0
        self.seconds = 0.0

    def train(self, scen: dict, power: float, eps0: float, seed: int) -> None:
        """One pass over the episodes in scen (z [n, T], inflow [n, T, 1]); learning state carries over."""
        ii = np.searchsorted(self.g.ivals, scen["inflow"][..., 0]).astype(np.int64)
        assert np.allclose(self.g.ivals[ii], scen["inflow"][..., 0])
        zobs = scen["z"].astype(np.int64) if self.informed else np.zeros_like(ii)
        t0 = time.perf_counter()
        _train(self.Q, self.N, self.Ns, self.C, self.AM, self.g.vg, self.cterm, zobs, ii, self.v0, float(power),
               float(eps0), int(seed))
        self.seconds += time.perf_counter() - t0
        self.episodes += len(ii)

    def greedy(self) -> np.ndarray:
        """[T, nv, nz, ni] greedy next-storage index (nz = 1 for the restricted learner)."""
        Q = self.Q.copy()
        mask = np.arange(self.g.nv)[None, None, :] > self.AM[:, :, None]             # [v, i, v'] infeasible
        Q[np.broadcast_to(mask[None, :, None], Q.shape)] = np.inf
        return Q.shape[-1] - 1 - np.argmin(Q[..., ::-1], axis=-1)

    def policy(self, name: str | None = None):
        pol = self.greedy()
        if self.informed:
            return DPInformed(self.g, pol, name or "Q-learning (informed)")
        return DPIndependent(self.g, pol[:, :, 0, :], name or "Q-learning (restricted)")


def policy_value(g: SingleGrid, pol: np.ndarray) -> float:
    """Exact expected total cost of a grid policy pol [T, nv, nz, ni] (nz = 1: z-blind) under the true model."""
    T, P = g.sys.T, g.proc.P
    pol = np.broadcast_to(pol, (T, g.nv, 2, len(g.ivals)))
    vv = np.arange(g.nv)[:, None, None]
    iv = np.arange(len(g.ivals))[None, None, :]
    Vn = None
    for t in reversed(range(T)):
        a = pol[t]                                                    # [v, z, i]
        if t == T - 1:
            cont = np.tile(g.term, (2, 1))                            # [z, v']
        else:
            cont = P @ np.einsum("zvi,zi->zv", Vn, g.pz)
        zz = np.arange(2)[None, :, None]
        V = g.C[vv, iv, a] + cont[zz, a]                              # [v, z, i]
        Vn = V.transpose(1, 0, 2)                                     # [z, v, i]
    v0 = int(round(g.sys.v0[0] / g.dv))
    return float(np.einsum("z,zi,zi->", g.proc.p_init, g.pz, Vn[:, v0, :]))
