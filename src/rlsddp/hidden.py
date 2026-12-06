"""Experiment F: hidden drought persistence (configs/expF.json). Pilot: exact DPs only.

One reservoir (A's plant data, more storage, 48 months). A dry/normal regime z with persistence p is never observed.
Monthly inflows are discretized gamma laws (A's regime means 1 and 3, a common sd that sets the overlap), plus an
optional flood that is independent of z. Timing as in A: z_t, then i_t, then the decision v_{t+1} seeing i_t.

Every policy is a DP over (storage v, information state y), where y is what the policy tracks from past inflows and
its MODEL says how y moves:

  V_t(v, y) = min_v' C(v, i(y), v') + G_t(y, v'),     G_t(y, v') = sum_y' M[y, y'] V_{t+1}(v', y'),
  G_{T-1}(y, v') = -c_terminal v'.

M is a sparse row-stochastic matrix (y' off the grid is split linearly between grid neighbors). Models:

  Informed      y = (i, z)            true model, z observed: a bound, not achievable
  Belief        y = (i, b)            true model, b = P(z_t = dry | i_1..i_t) by the exact Bayes filter: the optimum
  QMDP          Informed's G mixed by the filtered b at decision time (the right structure handed to SDDP)
  TableModel    y = i                 P(i' | i): stagewise independent, empirical Markov(1), or PAR(1)
  PAR2          y = (i, i_lag)        PAR(2), residuals independent of the state
  EWMA          y = (i, s)            s = alpha s + (1 - alpha) i;  P(i' | i, s) linear (PAR on (i, s)) or a lattice
                                      P(i' | s node) estimated from the training paths

The fitted models are what SDDP would train on (the DP of each fitted model stands in for converged SDDP, as in the
D and E pilots); each is deployed on the true process with its own y-tracking.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.stats import gamma as gamma_dist

from .dp import SingleGrid
from .process import DRY, NORMAL, RegimeProcess


# ------------------------------------------------------------------ inflow law
def inflow_grid(step: float, cap: float) -> np.ndarray:
    return np.round(np.arange(0.0, cap + step / 2, step), 9)


def emission_pmf(mean, sd, step, cap, flood=0.0, flood_size=6.0):
    """Gamma(mean, sd) mass on [x - step/2, x + step/2) to grid point x (from 0; the tail above cap to cap), then
    with probability `flood` a flood of size flood_size is added (shifted mass above cap goes to cap)."""
    g = inflow_grid(step, cap)
    k, th = (mean / sd) ** 2, sd ** 2 / mean
    edges = np.concatenate([[0.0], g[:-1] + step / 2, [np.inf]])
    p = np.diff(gamma_dist.cdf(edges, k, scale=th))
    if flood > 0:
        sh = int(round(flood_size / step))
        f = np.zeros_like(p)
        f[sh:] = p[:-sh]
        f[-1] += p[len(p) - sh:].sum()
        p = (1 - flood) * p + flood * f
    return g, p / p.sum()


def make_process(icfg: dict, case: dict) -> RegimeProcess:
    pts, prs = [], []
    for z in (DRY, NORMAL):
        g, p = emission_pmf(icfg["mean"][z], case["sd"], icfg["step"], icfg["cap"], case["flood"], icfg["flood_size"])
        pts.append(g)
        prs.append(p)
    points = np.tile(np.stack(pts)[None, :, :, None], (12, 1, 1, 1))
    probs = np.tile(np.stack(prs)[None], (12, 1, 1))
    p = float(case["p"])
    return RegimeProcess(np.array([0.5, 0.5]), np.array([[p, 1 - p], [1 - p, p]]), points, probs, 0,
                         dict(case, synthetic=True, exp="F"))


# ------------------------------------------------------------------ small helpers
def _interp(grid: np.ndarray, x: np.ndarray):
    """Left index j and weight w on grid[j + 1] for linear interpolation (x clipped to the grid)."""
    x = np.clip(x, grid[0], grid[-1])
    j = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
    w = (x - grid[j]) / (grid[j + 1] - grid[j])
    return j, w


def push_linear(mean: np.ndarray, rv: np.ndarray, rp: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """pmf [n, len(grid)] of clip(mean + e, grid) with e ~ (rv, rp), split linearly onto the grid."""
    x = mean[:, None] + rv[None, :]
    j, w = _interp(grid, x)
    out = np.zeros((len(mean), len(grid)))
    rows = np.broadcast_to(np.arange(len(mean))[:, None], x.shape)
    np.add.at(out, (rows, j), (1 - w) * rp[None, :])
    np.add.at(out, (rows, j + 1), w * rp[None, :])
    return out


def fit_ar(X: np.ndarray, y: np.ndarray):
    """OLS with intercept: coef = [a, phi_1, ...], residuals."""
    A = np.column_stack([np.ones(len(y)), X])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return coef, y - A @ coef


def resid_law(res: np.ndarray, bin_: float):
    c = np.round(res / bin_) * bin_
    v, n = np.unique(np.round(c, 9), return_counts=True)
    return v, n / n.sum()


def _sparse(rows, cols, vals, n):
    return sp.csr_matrix((np.ravel(vals), (np.ravel(rows), np.ravel(cols))), shape=(n, n))


# ------------------------------------------------------------------ problem
class Hidden:
    """Costs and the true inflow law on A's discretization (src/rlsddp/dp.py SingleGrid)."""

    def __init__(self, sys, proc: RegimeProcess, dv: float):
        g = SingleGrid(sys, proc, dv)
        self.C, self.vg, self.ivals, self.pz, self.term = g.C, g.vg, g.ivals, g.pz, g.term
        self.P, self.p_init, self.T = proc.P, proc.p_init, sys.T
        self.nv, self.ni = len(self.vg), len(self.ivals)
        self.v0i = int(round(float(sys.v0[0]) / dv))


def solve(h: Hidden, model, block: int = 1024):
    """Backward recursion. Returns G [T, ny, nv'] and V_0 [ny, nv]."""
    T, nv, ny = h.T, h.nv, model.ny
    G = np.empty((T, ny, nv))
    groups = [np.flatnonzero(model.icur == i) for i in range(h.ni)]
    Vn = None
    for t in reversed(range(T)):
        G[t] = h.term[None, :] if t == T - 1 else model.M @ Vn
        Vn = np.empty((ny, nv))
        for i, ys in enumerate(groups):
            for a in range(0, len(ys), block):
                yy = ys[a:a + block]
                Vn[yy] = (h.C[None, :, i, :] + G[t, yy, None, :]).min(-1)
    return G, Vn


def decide(h: Hidden, vi, ii, Gy):
    Q = h.C[vi, ii] + Gy
    return Q.shape[1] - 1 - np.argmin(Q[:, ::-1], axis=1)              # ties toward keeping more water


def simulate(h: Hidden, model, G, ii, z, H: int, return_storage: bool = False):
    """Deploy on paths with inflow indices ii [n, H + T] and regimes z (only Informed reads z). Returns totals [n]."""
    n = ii.shape[0]
    st = model.init(n)
    for t in range(H):
        st = model.step(st, ii[:, t], z[:, t])
    vi = np.full(n, h.v0i)
    cost = np.zeros(n)
    V = np.zeros((n, h.T + 1))
    V[:, 0] = h.vg[vi]
    for t in range(h.T):
        c = H + t
        st = model.step(st, ii[:, c], z[:, c])
        a = decide(h, vi, ii[:, c], model.lookup(G, t, st, ii[:, c], z[:, c]))
        cost += h.C[vi, ii[:, c], a]
        vi = a
        V[:, t + 1] = h.vg[vi]
    tot = cost + h.term[vi]
    return (tot, V) if return_storage else tot


# ------------------------------------------------------------------ models
class _Model:
    def init(self, n):
        return {}

    def step(self, st, ii, z):
        return st

    def lookup(self, G, t, st, ii, z):
        idx, w = self.weights(st, ii, z)
        return w[:, :1] * G[t, idx[:, 0]] + w[:, 1:] * G[t, idx[:, 1]]

    @staticmethod
    def _exact(idx):
        return np.stack([idx, idx], 1), np.column_stack([np.ones(len(idx)), np.zeros(len(idx))])


class Informed(_Model):
    def __init__(self, h: Hidden):
        ni = h.ni
        self.ny = 2 * ni
        self.icur = np.repeat(np.arange(ni), 2)
        zz = np.tile([0, 1], ni)
        row = h.P[zz][:, :, None] * h.pz[None, :, :]                   # [y, z', i']
        cols = (np.arange(ni)[None, None, :] * 2 + np.arange(2)[None, :, None]).repeat(self.ny, 0)
        rows = np.broadcast_to(np.arange(self.ny)[:, None, None], cols.shape)
        self.M = _sparse(rows, cols, row, self.ny)

    def weights(self, st, ii, z):
        return self._exact(ii * 2 + z)


class TableModel(_Model):
    """y = i with a row-stochastic P(i' | i)."""

    def __init__(self, h: Hidden, Pmat: np.ndarray):
        self.ny = h.ni
        self.icur = np.arange(h.ni)
        self.M = sp.csr_matrix(Pmat)

    def weights(self, st, ii, z):
        return self._exact(ii)


class PAR2(_Model):
    def __init__(self, h: Hidden, pred: np.ndarray):
        """pred [ni * ni, ni]: P(i' | y = (i, i_lag)), y = i * ni + i_lag."""
        ni = h.ni
        self.ni, self.ny = ni, ni * ni
        self.icur = np.repeat(np.arange(ni), ni)
        cols = np.arange(ni)[None, :] * ni + self.icur[:, None]
        rows = np.broadcast_to(np.arange(self.ny)[:, None], cols.shape)
        self.M = _sparse(rows, cols, pred, self.ny)

    def init(self, n):
        return dict(cur=None, lag=None)

    def step(self, st, ii, z):
        return dict(cur=ii, lag=ii if st["cur"] is None else st["cur"])

    def weights(self, st, ii, z):
        return self._exact(ii * self.ni + st["lag"])


class _Continuous(_Model):
    """y = (i, k) with k a node of a 1-D grid `cg` for a tracked scalar; M from P(i' | y) and the scalar's update."""

    def _build(self, h: Hidden, cg: np.ndarray, pred: np.ndarray, nxt: np.ndarray):
        """pred [ny, ni] P(i' | y); nxt [ny, ni] value of the scalar after observing i'."""
        ni, nc = h.ni, len(cg)
        self.cg, self.nc, self.ny = cg, nc, ni * nc
        self.icur = np.repeat(np.arange(ni), nc)
        j, w = _interp(cg, nxt)
        base = np.arange(ni)[None, :] * nc
        rows = np.broadcast_to(np.arange(self.ny)[:, None], j.shape)
        r = np.concatenate([rows.ravel(), rows.ravel()])
        c = np.concatenate([(base + j).ravel(), (base + j + 1).ravel()])
        v = np.concatenate([(pred * (1 - w)).ravel(), (pred * w).ravel()])
        self.M = _sparse(r, c, v, self.ny)

    def weights(self, st, ii, z):
        j, w = _interp(self.cg, st["x"])
        idx = ii * self.nc + j
        return np.stack([idx, idx + 1], 1), np.column_stack([1 - w, w])


class Belief(_Continuous):
    def __init__(self, h: Hidden, nb: int):
        self.h = h
        bg = np.linspace(0.0, 1.0, nb)
        prior = bg * h.P[DRY, DRY] + (1 - bg) * h.P[NORMAL, DRY]       # P(z_{t+1} = dry | b_t)
        pk = prior[:, None] * h.pz[DRY][None] + (1 - prior[:, None]) * h.pz[NORMAL][None]   # [nb, i']
        post = np.where(pk > 0, prior[:, None] * h.pz[DRY][None] / np.where(pk > 0, pk, 1), prior[:, None])
        self._build(h, bg, np.tile(pk, (h.ni, 1)), np.tile(post, (h.ni, 1)))

    def init(self, n):
        return dict(x=None)

    def step(self, st, ii, z):
        h = self.h
        prior = np.full(len(ii), h.p_init[DRY]) if st["x"] is None else \
            st["x"] * h.P[DRY, DRY] + (1 - st["x"]) * h.P[NORMAL, DRY]
        num = prior * h.pz[DRY, ii]
        den = num + (1 - prior) * h.pz[NORMAL, ii]
        b = np.where(den > 0, num / np.where(den > 0, den, 1), prior)
        return dict(x=b, b=b)


class QMDP(Belief):
    """Informed's G (regime cuts) mixed by the filtered belief at decision time."""

    def __init__(self, h: Hidden, G_informed: np.ndarray):
        self.h, self.Gi = h, G_informed

    def lookup(self, G, t, st, ii, z):
        b = st["b"][:, None]
        return b * self.Gi[t, ii * 2 + DRY] + (1 - b) * self.Gi[t, ii * 2 + NORMAL]


class EWMA(_Continuous):
    def __init__(self, h: Hidden, alpha: float, sg: np.ndarray, pred: np.ndarray, s0: float, kind: str):
        """pred [ni * ns, ni]: P(i' | i, s node)."""
        self.h, self.alpha, self.s0, self.kind = h, alpha, s0, kind
        nxt = alpha * np.tile(sg, h.ni)[:, None] + (1 - alpha) * h.ivals[None, :]
        self._build(h, sg, pred, nxt)

    def init(self, n):
        return dict(x=np.full(n, self.s0))

    def step(self, st, ii, z):
        return dict(x=self.alpha * st["x"] + (1 - self.alpha) * self.h.ivals[ii])


def ewma_series(x: np.ndarray, alpha: float, s0: float) -> np.ndarray:
    s = np.empty_like(x)
    prev = np.full(x.shape[0], s0)
    for t in range(x.shape[1]):
        prev = alpha * prev + (1 - alpha) * x[:, t]
        s[:, t] = prev
    return s


# ------------------------------------------------------------------ fitting (what SDDP would train on)
def fit_models(h: Hidden, inflow: np.ndarray, fcfg: dict, alpha: float, ns: int, burn: int = 12) -> dict:
    """Fit every family to training inflow paths [n, L] (values on h.ivals). EWMA families use `alpha`."""
    ni, g = h.ni, h.ivals
    ii = np.searchsorted(g, inflow)
    assert np.allclose(g[ii], inflow)
    kap = float(fcfg["lattice_smoothing"])
    marg = np.bincount(ii.ravel(), minlength=ni) / ii.size
    out = dict(independent=TableModel(h, np.tile(marg, (ni, 1))))
    cnt = np.zeros((ni, ni))
    np.add.at(cnt, (ii[:, :-1].ravel(), ii[:, 1:].ravel()), 1)
    out["markov1"] = TableModel(h, (cnt + kap * marg) / (cnt.sum(1, keepdims=True) + kap))
    rb = float(fcfg["resid_bin"])
    coef, res = fit_ar(inflow[:, :-1].reshape(-1, 1), inflow[:, 1:].ravel())
    out["par1"] = TableModel(h, push_linear(coef[0] + coef[1] * g, *resid_law(res, rb), g))
    out["par1"].coef = coef
    X = np.column_stack([inflow[:, 1:-1].ravel(), inflow[:, :-2].ravel()])
    coef, res = fit_ar(X, inflow[:, 2:].ravel())
    I, L = np.meshgrid(g, g, indexing="ij")
    out["par2"] = PAR2(h, push_linear((coef[0] + coef[1] * I + coef[2] * L).ravel(), *resid_law(res, rb), g))
    out["par2"].coef = coef
    s0 = float(inflow.mean())
    s = ewma_series(inflow, alpha, s0)
    sg = np.linspace(0.0, float(s[:, burn:].max()), ns)
    Xs = np.column_stack([inflow[:, burn:-1].ravel(), s[:, burn:-1].ravel()])
    coef, res = fit_ar(Xs, inflow[:, burn + 1:].ravel())
    I, S = np.meshgrid(g, sg, indexing="ij")
    out["par_ewma"] = EWMA(h, alpha, sg, push_linear((coef[0] + coef[1] * I + coef[2] * S).ravel(),
                                                     *resid_law(res, rb), g), s0, "par")
    out["par_ewma"].coef = coef
    j, w = _interp(sg, s[:, burn:-1].ravel())
    nxt = ii[:, burn + 1:].ravel()
    lc = np.zeros((ns, ni))
    np.add.at(lc, (j, nxt), 1 - w)
    np.add.at(lc, (j + 1, nxt), w)
    lat = (lc + kap * marg) / (lc.sum(1, keepdims=True) + kap)
    out["lattice_ewma"] = EWMA(h, alpha, sg, np.tile(lat, (ni, 1)), s0, "lattice")
    return out
