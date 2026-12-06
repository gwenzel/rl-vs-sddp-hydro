"""Experiment C at longer horizons and with a head effect on AVERAGE storage (pilot; exact DPs only).

Experiment C ties efficiency to storage at the start of the month, eta(v_t). Here the head may instead follow the
month's average storage:

    mode "start"    e = eta(v_t) h                       (Experiment C; the month's problem is an LP once v_t is known)
    mode "avg"      e = eta((v_t + v_{t+1}) / 2) h       (the month's problem is itself nonconvex: e is bilinear in the
                                                          decision v_{t+1} and in h = v_t + i_t - v_{t+1})

The convex models SDDP would train on are C's (constant efficiency eta0, or alpha times the concave envelope of
eta(v) h in the START storage). A policy chooses v_{t+1} by minimizing a month cost plus stored post-decision values W;
the dispatch is then the true one. Month costs:
    "own"    the convex model's own cost
    "lp"     eta(v_t) h: the true efficiency at the start of the month (an LP; exact in mode "start")
    "true"   the true month cost of the mode (in mode "avg", a one-dimensional nonconvex problem)

This module is separate from head.py on purpose; it reuses head.Head for the convex models.
"""

from __future__ import annotations

import numpy as np

from .head import Head
from .process import RegimeProcess
from .system import System


class HeadX:
    def __init__(self, sys: System, a: float, mode: str):
        assert mode in ("start", "avg")
        self.h0 = Head(sys, a)
        b = self.h0
        self.sys, self.a, self.mode, self.T = sys, float(a), mode, sys.T
        self.V, self.H, self.G, self.d, self.cg, self.cl, self.ct, self.v0 = b.V, b.H, b.G, b.d, b.cg, b.cl, b.ct, b.v0

    def energy(self, v, vn, h, month="true", eta=None, alpha=None):
        if month == "own":
            return self.h0.model_energy(v, h, eta, alpha)
        if month == "lp" or self.mode == "start":
            return self.h0.eta(v) * h
        return self.h0.eta(0.5 * (v + vn)) * h

    def cost(self, v, i, vn, month="true", eta=None, alpha=None):
        rel = v + i - vn
        h = np.clip(rel, 0, self.H)
        e = np.minimum(self.energy(v, vn, h, month, eta, alpha), self.d)
        g = np.minimum(self.G, self.d - e)
        return np.where((rel < -1e-9) | (vn < -1e-9) | (vn > self.V + 1e-9), np.inf,
                        self.cg * g + self.cl * (self.d - e - g))

    def unserved(self, v, i, vn):
        h = np.clip(v + i - vn, 0, self.H)
        e = np.minimum(self.energy(v, vn, h), self.d)
        return np.maximum(self.d - e - self.G, 0)

    def candidates(self, v, i, month="true", eta=None, alpha=None, fine=None):
        """Next storages to try: kinks of the month cost, full release and full storage, and, when the month cost is
        nonlinear in v' (mode avg, month true), a fine grid (within each piece the objective is convex there, so the
        fine grid's error is of order curvature x step^2)."""
        hi = np.minimum(self.V, v + i)
        if month == "own":
            hs = self.h0.break_releases(v, eta, alpha)
        else:
            hs = self.h0.break_releases(v)
        out = [np.clip(v + i - h, 0, hi) for h in hs] + [hi]
        if self.mode == "avg" and month == "true":
            # h such that eta((v + v')/2) h = d - G with v' = v + i - h: a quadratic in h
            m, A = self.d - self.G, self.a
            c0 = 1 - A + A * (2 * v + i) / self.V                 # eta at v' = v + i, i.e. h = 0
            k = A / self.V                                          # d eta / d h = -k
            disc = np.maximum(c0 ** 2 - 4 * k * m, 0)
            hroot = np.where(k > 0, (c0 - np.sqrt(disc)) / (2 * k + 1e-300), m / np.maximum(c0, 1e-12))
            out.append(np.clip(v + i - np.clip(hroot, 0, self.H), 0, hi))
            out.append(np.broadcast_to(np.minimum(fine, hi), np.broadcast_shapes(np.shape(v), np.shape(fine))))
        return out


class HeadXDP:
    """Post-decision values on a storage grid (as head.HeadDP), for any month cost."""

    def __init__(self, w: HeadX, proc: RegimeProcess, dv: float, fine: float = 0.005):
        self.w, self.P, self.p_init, self.dv = w, proc.P, proc.p_init, dv
        self.vg = np.linspace(0, w.V, int(round(w.V / dv)) + 1)
        self.fine = np.linspace(0, w.V, int(round(w.V / fine)) + 1)
        self.ivals = np.unique(proc.points[0, :, :, 0])
        self.pz = np.zeros((2, len(self.ivals)))
        for z in range(2):
            for k, x in enumerate(proc.points[0, z, :, 0]):
                self.pz[z, np.searchsorted(self.ivals, x)] += proc.probs[0, z, k]

    def term(self):
        return -self.w.ct * self.vg[:, None] * np.ones((1, 2))

    def best(self, v, i, W, month="true", eta=None, alpha=None):
        v, i = np.asarray(v, float)[:, None], np.asarray(i, float)[:, None]
        hi = np.minimum(self.w.V, v + i)
        extra = self.w.candidates(v, i, month, eta, alpha, fine=self.fine[None])
        cand = np.concatenate([np.broadcast_to(self.vg, (len(v), len(self.vg)))]
                              + [np.broadcast_to(x, (len(v), np.shape(x)[-1])) for x in extra], axis=1)
        cand = np.minimum(cand, hi)
        q = self.w.cost(v, i, cand, month, eta, alpha) + np.interp(cand, self.vg, W)
        m = q.min(axis=1, keepdims=True)
        vn = np.where(q <= m + 1e-9, cand, -1.0).max(axis=1)
        return m[:, 0], vn

    def solve(self, month="true", eta=None, alpha=None):
        Ws = [None] * self.w.T
        Ws[-1] = self.term()
        nv, ni = len(self.vg), len(self.ivals)
        vv, ii = np.repeat(self.vg, ni), np.tile(self.ivals, nv)
        for t in reversed(range(1, self.w.T)):
            J = np.stack([self.best(vv, ii, Ws[t][:, z], month, eta, alpha)[0].reshape(nv, ni) for z in range(2)], 2)
            Ws[t - 1] = np.einsum("viz,zi->vz", J, self.pz) @ self.P.T
        J0 = np.stack([self.best(np.full(ni, self.w.v0), self.ivals, Ws[0][:, z], month, eta, alpha)[0]
                       for z in range(2)], 1)
        return Ws, float(np.einsum("iz,zi,z->", J0, self.pz, self.p_init))


class XPolicy:
    def __init__(self, dp: HeadXDP, Ws, month="true", **model):
        self.dp, self.Ws, self.month, self.model = dp, Ws, month, model

    def __call__(self, t, v, i, z):
        out = np.empty(len(v))
        for zz in (0, 1):
            s = z == zz
            if s.any():
                out[s] = self.dp.best(v[s], i[s], self.Ws[t][:, zz], self.month, **self.model)[1]
        return out


def simulate_x(w: HeadX, scen: dict, decide) -> dict:
    n, T = scen["z"].shape
    v = np.full(n, w.v0)
    tot, uns = np.zeros(n), np.zeros(n)
    for t in range(T):
        i = scen["inflow"][:, t, 0]
        vn = decide(t, v, i, scen["z"][:, t])
        c = w.cost(v, i, vn)
        assert np.isfinite(c).all(), "infeasible decision"
        tot += c
        uns += w.unserved(v, i, vn)
        v = vn
    return dict(total=tot - w.ct * v, unserved=uns)
