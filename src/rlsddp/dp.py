"""Discretized dynamic programming for the single-reservoir system (Experiment A).

Storage and the decision v' = v_{t+1} live on a grid of step dv (v0, V_max and all inflows are multiples of dv, so
trajectories stay on the grid). Given (v, i, v'), the best dispatch is unique in cost: h = min(H_max, d, v + i - v'),
spill q = v + i - v' - h, g = min(G_max, d - h), l = d - h - g. Three DPs:

  informed     V_t(v, z, i) = min_v' c(v, i, v') + E[V_{t+1}(v', z', i') | z]       (true model, z observed)
  independent  V_t(v, i)    = min_v' c(v, i, v') + E_marg[V_{t+1}(v', i')]          (misspecified: iid marginals)
  belief       W_t(v, pi)   = sum_i P(i | pi) min_v' c(v, i, v') + W_{t+1}(v', pi'(pi, i))
               pi = P(z_t = dry | i_1..i_{t-1}): the Bayes-optimal policy that does NOT observe z but remembers
               all past inflows (a history-aware reference for the restricted observation; belief on a grid with
               linear interpolation, hence approximate).
Terminal: V_{T+1}(v) = -c_terminal v.
"""

from __future__ import annotations

import numpy as np

from .process import DRY, RegimeProcess
from .system import System


class SingleGrid:
    def __init__(self, sys: System, proc: RegimeProcess, dv: float):
        assert sys.R == 1 and sys.K == 1 and sys.J == 1 and sys.E == 0
        assert np.allclose(proc.points, proc.points[0:1]), "Experiment A DP assumes month-invariant inflows"
        assert np.allclose(sys.demand, sys.demand[0, 0]), "Experiment A DP assumes constant demand"
        self.sys, self.proc, self.dv = sys, proc, dv
        self.V = float(sys.v_max[0])
        self.nv = int(round(self.V / dv)) + 1
        self.vg = np.arange(self.nv) * dv
        vals = np.unique(proc.points[0, :, :, 0])
        self.ivals = vals
        pz = np.zeros((2, len(vals)))                       # P(i | z) over the union support
        for z in range(2):
            for k, x in enumerate(proc.points[0, z, :, 0]):
                pz[z, np.searchsorted(vals, x)] += proc.probs[0, z, k]
        self.pz = pz
        assert np.allclose(np.round(vals / dv) * dv, vals) and np.isclose(round(sys.v0[0] / dv) * dv, sys.v0[0])
        H, G, d = float(sys.h_max[0]), float(sys.plant_ub[0]), float(sys.demand[0, 0])
        cg, cl = float(sys.plant_cost[0]), float(sys.deficit_cost[0])
        avail = self.vg[:, None, None] + vals[None, :, None]           # [v, i, 1]
        vn = self.vg[None, None, :]                                    # [1, 1, v']
        feas = vn <= np.minimum(self.V, avail) + 1e-9
        h = np.clip(np.minimum(np.minimum(H, d), avail - vn), 0, None)
        g = np.minimum(G, d - h)
        l = d - h - g
        self.C = np.where(feas, cg * g + cl * l, np.inf)              # [v, i, v'] stage cost
        self.h, self.g, self.l = h, g, l
        self.q = np.clip(avail - vn - h, 0, None)
        self.term = -float(sys.c_terminal[0]) * self.vg               # V_{T+1}(v')

    # -------------------------------------------------------------- informed
    def solve_informed(self):
        T, P = self.sys.T, self.proc.P
        pol = np.zeros((T, self.nv, 2, len(self.ivals)), dtype=np.int64)
        Vt = None
        for t in reversed(range(T)):
            if t == T - 1:
                cont = np.tile(self.term, (2, 1))                     # [z, v']
            else:
                EV = np.einsum("zvi,zi->zv", Vt, self.pz)            # E[V_{t+1}(v', z', i') | z'] [z', v']
                cont = P @ EV                                         # [z, v']
            Q = self.C[:, None, :, :] + cont[None, :, None, :]        # [v, z, i, v']
            # ties broken toward keeping more water (largest v')
            a = Q.shape[-1] - 1 - np.argmin(Q[..., ::-1], axis=-1)
            pol[t] = a
            Vt = np.take_along_axis(Q, a[..., None], axis=-1)[..., 0].transpose(1, 0, 2)   # [z, v, i]
        v0 = int(round(self.sys.v0[0] / self.dv))
        J = float(np.einsum("z,zi,zi->", self.proc.p_init, self.pz, Vt[:, v0, :]))
        return pol, J

    # -------------------------------------------------------------- independent (misspecified)
    def solve_independent(self):
        T = self.sys.T
        marg = self.proc.regime_marginal(T)
        pm = marg @ self.pz                                           # [T, i] marginal inflow probabilities
        pol = np.zeros((T, self.nv, len(self.ivals)), dtype=np.int64)
        Vt = None
        for t in reversed(range(T)):
            cont = self.term if t == T - 1 else Vt @ pm[t + 1]        # Vt [v', i']
            Q = self.C + cont[None, None, :]
            a = Q.shape[-1] - 1 - np.argmin(Q[..., ::-1], axis=-1)
            pol[t] = a
            Vt = np.take_along_axis(Q, a[..., None], axis=-1)[..., 0]
        v0 = int(round(self.sys.v0[0] / self.dv))
        return pol, float(Vt[v0] @ pm[0])

    # -------------------------------------------------------------- belief (history-aware, z unobserved)
    def _posterior_next_prior(self, pi):
        """pi [nb] prior P(dry) -> posterior [nb, i] and next prior [nb, i]."""
        num = pi[:, None] * self.pz[DRY][None]
        den = num + (1 - pi[:, None]) * self.pz[1 - DRY][None]
        post = np.where(den > 0, num / np.where(den > 0, den, 1), pi[:, None])
        P = self.proc.P
        nxt = post * P[DRY, DRY] + (1 - post) * P[1 - DRY, DRY]
        return post, nxt, den                                         # den = P(i | pi)

    def solve_belief(self, nb: int = 401):
        T = self.sys.T
        self.bg = np.linspace(0, 1, nb)
        _, nxt, pi_i = self._posterior_next_prior(self.bg)
        W = np.zeros((T + 1, self.nv, nb))
        W[T] = self.term[:, None]
        for t in reversed(range(T)):
            # W_{t+1}(v', pi') interpolated at pi' = nxt[b, i]
            Wn = np.stack([np.stack([np.interp(nxt[:, i], self.bg, W[t + 1, vn]) for i in range(len(self.ivals))], 1)
                           for vn in range(self.nv)], 0)              # [v', b, i]
            Q = self.C[:, None, :, :] + Wn.transpose(1, 2, 0)[None]   # [v, b, i, v']
            best = Q.min(axis=-1)                                     # [v, b, i]
            W[t] = np.einsum("vbi,bi->vb", best, pi_i)
        self.W = W
        v0 = int(round(self.sys.v0[0] / self.dv))
        return float(np.interp(self.proc.p_init[DRY], self.bg, W[0, v0]))

    def belief_decide(self, t: int, vi: np.ndarray, ii: np.ndarray, pi: np.ndarray):
        """Decision and next prior for prior pi [n], storage index vi, inflow index ii."""
        num = pi * self.pz[DRY][ii]
        den = num + (1 - pi) * self.pz[1 - DRY][ii]
        post = num / den
        P = self.proc.P
        nxt = post * P[DRY, DRY] + (1 - post) * P[1 - DRY, DRY]
        Wn = np.stack([np.interp(nxt, self.bg, self.W[t + 1, vn]) for vn in range(self.nv)], 1)   # [n, v']
        Q = self.C[vi, ii] + Wn
        a = Q.shape[-1] - 1 - np.argmin(Q[:, ::-1], axis=-1)
        return a, nxt

    # -------------------------------------------------------------- dispatch vector
    def x_of(self, vi: np.ndarray, ii: np.ndarray, a: np.ndarray) -> np.ndarray:
        s = self.sys.slices
        X = np.zeros((len(vi), self.sys.ncol))
        X[:, s["v"].start] = self.vg[a]
        X[:, s["h"].start] = self.h[vi, ii, a]
        X[:, s["q"].start] = self.q[vi, ii, a]
        X[:, s["g"].start] = self.g[vi, ii, a]
        X[:, s["l"].start] = self.l[vi, ii, a]
        return X

    def index(self, v: np.ndarray, inflow: np.ndarray):
        vi = np.rint(v[:, 0] / self.dv).astype(np.int64)
        assert np.allclose(self.vg[vi], v[:, 0]), "storage left the DP grid"
        ii = np.searchsorted(self.ivals, inflow[:, 0])
        assert np.allclose(self.ivals[ii], inflow[:, 0])
        return vi, ii
