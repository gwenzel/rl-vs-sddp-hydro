"""Experiment E: Experiment A plus a reliability criterion on storage, a joint chance constraint over the horizon:

    P( v_{t+1} < Y for some month t ) <= eps          (v_{t+1}: storage at the END of month t; Y: security level)

The objective is A's expected cost; only the feasible set changes. Probabilistic criteria of this kind are used in
planning (Brazil's 5% annual deficit-risk criterion, security curves for storage). event="deficit" replaces "ends below
Y" by "demand is not met"; in A's system no policy gets that risk below 53%, so it is used only as a check.

Exact solution (constrained MDP). Add a flag f = 1 once storage has fallen below Y. With a multiplier mu >= 0 the
Lagrangian problem charges mu at the FIRST violation:

    stage cost + mu 1[f = 0] 1[v' < Y]

and is an ordinary MDP on (t, v, i, z, f), solved exactly by DP on a storage grid (f = 1 is Experiment A). Its value
J(mu) is concave in mu with slope P_mu(violation) (Danskin). For a single constraint, the optimum over policies that may
randomize is the dual value  max_mu J(mu) - mu eps,  attained by mixing at most two deterministic Lagrangian policies
(Altman 1999, ch. 3). The optimal policy is not a curve: it protects storage on most paths and, on the driest ones,
gives up and lets storage fall, after which it runs as in A. A convex model cannot represent the switch.

Convex models (what SDDP would train on):
  penalty           s max(0, Y - v') every month (a security-curve penalty); s is the knob, no flag
  penalty+switch    the same values while f = 0; after a violation, A's values (both are free at decision time)
  penalty+MIP       the month's problem uses the exact step: v' >= Y continues with the penalty model's values,
                    v' < Y pays mu and continues with A's values (a one-month MIP over convex cuts); knobs s, mu

Every policy chooses next storage v'; the dispatch is then A's.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

from .head import Head
from .process import RegimeProcess
from .rl import ObsFn
from .system import System

TOL = 1e-9


class Chance:
    """event 'storage': a month violates if it ends below Y. event 'deficit': a month violates if demand is not met."""

    def __init__(self, sys: System, Y: float | None = None, event: str = "storage", rmin: float = 0.0):
        self.base = Head(sys, 0.0)
        b = self.base
        self.sys, self.T, self.V, self.H, self.G, self.d = sys, b.T, b.V, b.H, b.G, b.d
        self.cg, self.cl, self.ct, self.v0 = b.cg, b.cl, b.ct, b.v0
        self.event, self.Y = event, (None if Y is None else float(Y))
        self.need = float(np.clip(self.d - self.G, 0, self.H))          # release below which demand is not met
        self.rmin = float(rmin)                                          # required release (all water if less)
        assert 0 <= self.rmin <= self.H
        assert event in ("storage", "deficit")
        assert event == "deficit" or 0 < self.Y <= self.v0 <= self.V

    def viol(self, v, i, vn):
        vn = np.asarray(vn, float)
        if self.event == "storage":
            return vn < self.Y - TOL
        return np.asarray(v, float) + i - vn < self.need - TOL

    def pen(self, v, i, vn):
        """The convex penalty of the event: storage below Y, or unserved energy."""
        if self.event == "storage":
            return np.maximum(0.0, self.Y - np.asarray(vn, float))
        return self.unserved(v, i, vn)

    def top(self, v, i):
        """Highest feasible next storage: the reservoir's capacity, and at least rmin released (or all the water)."""
        return np.minimum(self.V, np.maximum(0.0, np.asarray(v, float) + i - self.rmin))

    def cost(self, v, i, vn):
        c = self.base.cost(v, i, vn)
        return np.where(np.asarray(vn, float) > self.top(v, i) + TOL, np.inf, c) if self.rmin else c

    def unserved(self, v, i, vn):
        return self.base.unserved(v, i, vn)

    def candidates(self, v, i):
        """Next storages where the stage cost has a kink, the security level Y and just below it, and full storage
        (all clipped to [0, min(V, v + i)])."""
        hi = self.top(v, i)
        br = [np.clip(v + i - h, 0, hi) for h in self.base.break_releases(v)]
        if self.event == "storage":
            Y = np.full(np.shape(v), self.Y)
            br += [np.clip(Y, 0, hi), np.clip(Y - 1e-7, 0, hi)]
        else:
            br += [np.clip(v + i - self.need + 1e-7, 0, hi)]
        return br + [hi]

    def track(self, v, i, u, lam, f, mu):
        """SAC's month problem: argmin over v' of cost + mu 1[f = 0] 1[violation] + lam |v' - u|. On each side of the
        event's threshold the objective is convex piecewise linear, so u, the kinks, 0 and the threshold suffice."""
        hi = self.top(v, i)
        cand = np.stack([np.clip(u, 0, hi), np.zeros_like(v)] + self.candidates(v, i))
        obj = (self.cost(v[None], i[None], cand) + mu * (f[None] == 0) * self.viol(v[None], i[None], cand)
               + lam * np.abs(cand - u[None]))
        return np.take_along_axis(cand, np.argmin(np.round(obj, 9), axis=0)[None], axis=0)[0]


class ChanceDP:
    """Post-decision values W_t(v', z) on a storage grid (Y a node), as head.HeadDP. A decision minimizes the stage cost
    plus a continuation c(v') over grid nodes and the stage cost's kinks; c is piecewise linear on each side of Y."""

    def __init__(self, w: Chance, proc: RegimeProcess, dv: float):
        self.w, self.P, self.p_init, self.dv = w, proc.P, proc.p_init, dv
        self.vg = np.linspace(0, w.V, int(round(w.V / dv)) + 1)
        assert w.Y is None or np.isclose(self.vg, w.Y).any(), "the security level must be a grid node"
        self.ivals = np.unique(proc.points[0, :, :, 0])
        self.pz = np.zeros((2, len(self.ivals)))
        for z in range(2):
            for k, x in enumerate(proc.points[0, z, :, 0]):
                self.pz[z, np.searchsorted(self.ivals, x)] += proc.probs[0, z, k]

    def term(self):
        return -self.w.ct * self.vg[:, None] * np.ones((1, 2))

    def cont(self, v, i, cand, W=None, s=0.0, W0=None, W1=None, mu=None):
        """Continuation of the decisions cand. W: one value column, plus s times the event's convex penalty. W0, W1,
        mu: the step: no violation -> W0, violation -> mu + W1."""
        if W0 is None:
            out = np.interp(cand, self.vg, W)
            return out + s * self.w.pen(v, i, cand) if s else out
        return np.where(self.w.viol(v, i, cand), mu + np.interp(cand, self.vg, W1), np.interp(cand, self.vg, W0))

    def best(self, v, i, **c):
        """min over v' of cost(v, i, v') + cont(v'); value and v' (ties toward more water)."""
        v, i = np.asarray(v, float)[:, None], np.asarray(i, float)[:, None]
        hi = self.w.top(v, i)
        cand = np.concatenate([np.broadcast_to(self.vg, (len(v), len(self.vg)))] + self.w.candidates(v, i), axis=1)
        cand = np.minimum(cand, hi)
        q = self.w.cost(v, i, cand) + self.cont(v, i, cand, **c)
        m = q.min(axis=1, keepdims=True)
        vn = np.where(q <= m + TOL, cand, -1.0).max(axis=1)
        return m[:, 0], vn

    def _recurse(self, conts):
        """Backward recursion; conts(t, z, Ws_next) -> keyword arguments of cont for month t."""
        Ws = [None] * self.w.T
        Ws[-1] = self.term()
        nv, ni = len(self.vg), len(self.ivals)
        vv, ii = np.repeat(self.vg, ni), np.tile(self.ivals, nv)
        for t in reversed(range(1, self.w.T)):
            J = np.stack([self.best(vv, ii, **conts(t, z, Ws[t][:, z]))[0].reshape(nv, ni) for z in range(2)], axis=2)
            Ws[t - 1] = np.einsum("viz,zi->vz", J, self.pz) @ self.P.T
        ni = len(self.ivals)
        J0 = np.stack([self.best(np.full(ni, self.w.v0), self.ivals, **conts(0, z, Ws[0][:, z]))[0] for z in range(2)], 1)
        return Ws, float(np.einsum("iz,zi,z->", J0, self.pz, self.p_init))

    def solve_free(self):
        """Experiment A (no criterion): the values after a violation."""
        return self._recurse(lambda t, z, W: dict(W=W))

    def solve_penalty(self, s):
        """Convex model: stage cost + s times the event's convex penalty."""
        return self._recurse(lambda t, z, W: dict(W=W, s=s))

    def solve_lagrange(self, mu, W1s):
        """Values W0 while f = 0 for multiplier mu; J(mu) is the Lagrangian value from (v0, f = 0)."""
        return self._recurse(lambda t, z, W: dict(W0=W, W1=W1s[t][:, z], mu=mu))

    def dual(self, eps, W1s, mus):
        """max over mu of J(mu) - mu eps by golden-section search on [0, max(mus)] after a scan of mus (J is concave)."""
        f = {}

        def g(m):
            if m not in f:
                f[m] = self.solve_lagrange(m, W1s)[1] - m * eps
            return f[m]

        k = int(np.argmax([g(m) for m in mus]))
        lo, hi = mus[max(k - 1, 0)], mus[min(k + 1, len(mus) - 1)]
        r = (np.sqrt(5) - 1) / 2
        for _ in range(40):
            a, b = hi - r * (hi - lo), lo + r * (hi - lo)
            if g(a) >= g(b):
                hi = b
            else:
                lo = a
        m = max(f, key=f.get)
        return dict(mu=float(m), value=float(f[m]))


class ChancePolicy:
    """v' from the stored values; kind 'lagrange' (W0s, W1s, mu), 'penalty' (Wps, s; switch: W1s after a violation)
    or 'mip' (Wps, W1s, mu)."""

    def __init__(self, dp: ChanceDP, kind: str, W1s=None, Wps=None, W0s=None, s=0.0, mu=0.0, switch=False):
        self.dp, self.kind, self.W1s, self.Wps, self.W0s, self.s, self.mu, self.switch = dp, kind, W1s, Wps, W0s, s, mu, switch

    def conts(self, t, z, f):
        if f == 1 and (self.kind != "penalty" or self.switch):
            return dict(W=self.W1s[t][:, z])
        if self.kind == "lagrange":
            return dict(W0=self.W0s[t][:, z], W1=self.W1s[t][:, z], mu=self.mu)
        if self.kind == "penalty":
            return dict(W=self.Wps[t][:, z], s=self.s)
        return dict(W0=self.Wps[t][:, z], W1=self.W1s[t][:, z], mu=self.mu)

    def __call__(self, t, v, i, z, f):
        out = np.empty(len(v))
        for zz in (0, 1):
            for ff in (0, 1):
                k = (z == zz) & (f == ff)
                if k.any():
                    out[k] = self.dp.best(v[k], i[k], **self.conts(t, zz, ff))[1]
        return out


class ChanceSAC:
    def __init__(self, w: Chance, model, obs_fn, lam, mu):
        self.w, self.model, self.obs_fn, self.lam, self.mu = w, model, obs_fn, lam, mu

    def __call__(self, t, v, i, z, f):
        o = self.obs_fn(t, v, i, z, f)
        a = np.clip(np.asarray(self.model.predict(o, deterministic=True)[0], float)[:, 0], 0, 1)
        return self.w.track(v, i, a * self.w.V, self.lam, f, self.mu)


def simulate_chance(w: Chance, scen: dict, decide) -> dict:
    """Physical cost (A's, terminal value included), violation indicator, month of the first violation (-1: none),
    unserved energy and storage on every path."""
    n, T = scen["z"].shape
    v, f = np.full(n, w.v0), np.zeros(n, dtype=np.int64)
    tot, uns, first, stor = np.zeros(n), np.zeros(n), np.full(n, -1), np.zeros((n, T + 1))
    stor[:, 0] = v
    for t in range(T):
        i = scen["inflow"][:, t, 0]
        vn = decide(t, v, i, scen["z"][:, t], f)
        c = w.cost(v, i, vn)
        assert np.isfinite(c).all(), "infeasible decision"
        tot += c
        uns += w.unserved(v, i, vn)
        new = (f == 0) & w.viol(v, i, vn)
        first[new] = t
        f = np.where(new, 1, f)
        v = vn
        stor[:, t + 1] = v
    return dict(total=tot - w.ct * v, violated=f.astype(bool), first=first, unserved=uns, storage=stor)


def mix(risk, cost, eps):
    """Cheapest randomization over policies k (weights q) with sum q risk <= eps: an LP whose solution uses at most
    two policies. Returns q, or None if every policy is riskier than eps."""
    from scipy.optimize import linprog
    risk, cost = np.asarray(risk, float), np.asarray(cost, float)
    if risk.min() > eps:
        return None
    r = linprog(cost, A_ub=risk[None], b_ub=[eps], A_eq=np.ones((1, len(cost))), b_eq=[1.0], bounds=(0, 1),
                method="highs")
    assert r.status == 0
    q = np.where(r.x > 1e-9, r.x, 0.0)
    return q / q.sum()


class ChanceObs:
    """Experiment A's informed observation plus the violation flag (+1 after a violation, -1 before)."""

    def __init__(self, sys: System, inflow_scale):
        self.base = ObsFn(sys, inflow_scale, informed=True)
        self.dim = self.base.dim + 1

    def __call__(self, t, v, i, z, f):
        o = self.base(t, np.asarray(v, float)[:, None], np.asarray(i, float)[:, None], np.asarray(z)[:, None])
        return np.concatenate([o, (2.0 * np.asarray(f, float) - 1)[:, None]], axis=1).astype(np.float32)


class ChanceEnv(gym.Env):
    """Experiment A's SAC environment with the flag in the observation; the reward is minus the Lagrangian cost
    (cost + mu at the first violation), divided by reward_scale."""

    def __init__(self, w: Chance, scen: dict, lam: float, mu: float, reward_scale: float):
        self.w, self.scen, self.lam, self.mu, self.scale = w, scen, lam, float(mu), float(reward_scale)
        self.obs_fn = ChanceObs(w.sys, scen["inflow"].reshape(-1, 1).max(axis=0))
        self.observation_space = gym.spaces.Box(-5, 5, shape=(self.obs_fn.dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)

    def _obs(self):
        s = self.scen
        return self.obs_fn(self.t, [self.v], s["inflow"][self.p, self.t, :1], s["z"][self.p, self.t:self.t + 1],
                           [self.f])[0]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.p, self.t, self.v, self.f = int(self.np_random.integers(len(self.scen["z"]))), 0, self.w.v0, 0
        return self._obs(), {}

    def step(self, action):
        i = float(self.scen["inflow"][self.p, self.t, 0])
        u = float(np.clip(action[0], 0, 1)) * self.w.V
        vn = float(self.w.track(np.array([self.v]), np.array([i]), np.array([u]), self.lam, np.array([self.f]),
                                self.mu)[0])
        c = float(self.w.cost(self.v, i, vn))
        if self.f == 0 and self.w.viol(self.v, i, vn):
            c += self.mu
            self.f = 1
        self.v, self.t = vn, self.t + 1
        done = self.t == self.w.T
        if done:
            c -= self.w.ct * self.v
        return (np.zeros(self.obs_fn.dim, np.float32) if done else self._obs()), -c / self.scale, done, False, {}


def train_sac_chance(w: Chance, train: dict, val: dict, lam: float, mu: float, lr: float, steps: int, seed: int,
                     out: Path, eval_every: int, reward_scale: float) -> dict:
    """SAC with Experiment A's hyperparameters on the Lagrangian reward; keeps the checkpoint with the lowest validation
    Lagrangian cost (mean cost + mu P(violation))."""
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    env = ChanceEnv(w, train, lam, mu, reward_scale)
    model = SAC("MlpPolicy", env, learning_rate=lr, buffer_size=300_000, learning_starts=2_000, batch_size=256,
                tau=0.005, gamma=1.0, train_freq=1, gradient_steps=1, policy_kwargs=dict(net_arch=[256, 256]), seed=seed,
                verbose=0, device="cpu")
    curve, best, t0 = [], dict(val=np.inf, step=-1), time.perf_counter()

    class CB(BaseCallback):
        def _on_step(self) -> bool:
            if self.num_timesteps % eval_every == 0:
                r = simulate_chance(w, val, ChanceSAC(w, self.model, env.obs_fn, lam, mu))
                c, p = float(r["total"].mean()), float(r["violated"].mean())
                curve.append(dict(step=self.num_timesteps, val_mean_total=c, val_risk=p, val_lagrangian=c + mu * p))
                if c + mu * p < best["val"]:
                    best.update(val=c + mu * p, step=self.num_timesteps)
                    self.model.save(out / "best")
            return True

    model.learn(total_timesteps=steps, callback=CB())
    meta = dict(event=w.event, Y=w.Y, mu=mu, lam=lam, lr=lr, seed=seed, steps=steps, best_val=best["val"], best_step=best["step"],
                curve=curve, wall_seconds=time.perf_counter() - t0)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta
