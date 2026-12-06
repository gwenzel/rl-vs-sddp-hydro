"""Experiment C: Experiment A plus a head effect. One unit of released water yields

    eta(v) = 1 - a + 2 a v / V_max      (mean 1 at half storage; v = storage at the start of the month)

units of energy, so hydro energy is eta(v) h: bilinear in the state v and the decision h, which makes the cost-to-go
nonconvex. Once v is known, eta(v) is a constant and the stage problem is an LP again: the nonconvexity is only in how
today's storage changes tomorrow's efficiency.

  true model        e = eta(v) h
  convex models     constant efficiency  e = eta0 h,   or the concave envelope of eta(v) h on [0, V_max] x [0, H_max]
                    times alpha:  e = alpha min(eta_max h,  eta_min h + H_max (eta(v) - eta_min))

Every policy chooses next storage v'. The true dispatch is then h = min(H_max, v + i - v'), the rest is spilled,
g = min(G_max, d - e), l = d - e - g.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

from .process import RegimeProcess
from .rl import ObsFn
from .system import System


class Head:
    def __init__(self, sys: System, a: float):
        assert sys.R == 1 and sys.K == 1 and sys.J == 1 and sys.E == 0 and 0 <= a < 1
        self.sys, self.a, self.T = sys, float(a), sys.T
        self.V, self.H, self.G = float(sys.v_max[0]), float(sys.h_max[0]), float(sys.plant_ub[0])
        self.d, self.cg, self.cl = float(sys.demand[0, 0]), float(sys.plant_cost[0]), float(sys.deficit_cost[0])
        self.ct, self.v0 = float(sys.c_terminal[0]), float(sys.v0[0])
        assert (1 + self.a) * self.H <= self.d                 # hydro alone never exceeds demand

    def eta(self, v):
        return 1 - self.a + 2 * self.a * v / self.V

    def model_energy(self, v, h, eta=None, alpha=None):
        """Hydro energy in the true model (no argument), with constant efficiency eta, or with the scaled envelope."""
        if eta is not None:
            return eta * h
        if alpha is not None:
            lo, hi = 1 - self.a, 1 + self.a
            return alpha * np.minimum(hi * h, lo * h + self.H * (self.eta(v) - lo))
        return self.eta(v) * h

    def cost(self, v, i, vn, eta=None, alpha=None):
        rel = v + i - vn
        e = np.minimum(self.model_energy(v, np.clip(rel, 0, self.H), eta, alpha), self.d)
        g = np.minimum(self.G, self.d - e)
        return np.where((rel < -1e-9) | (vn < -1e-9) | (vn > self.V + 1e-9), np.inf,
                        self.cg * g + self.cl * (self.d - e - g))

    def break_releases(self, v, eta=None, alpha=None):
        """Turbined volumes h at which the stage cost has a kink: h = H, the h that just avoids shedding, and, for the
        envelope, the h where its two planes meet."""
        m, lo, hi = self.d - self.G, 1 - self.a, 1 + self.a
        if eta is not None:
            hs = [m / eta]
        elif alpha is not None:
            hs = [m / (alpha * hi), (m / alpha - self.H * (self.eta(v) - lo)) / lo, self.H * v / self.V]
        else:
            hs = [m / self.eta(v)]
        return [np.broadcast_to(np.clip(h, 0, self.H), np.shape(v)) for h in hs + [self.H]]

    def unserved(self, v, i, vn):
        e = np.minimum(self.model_energy(v, np.clip(v + i - vn, 0, self.H)), self.d)
        return np.maximum(self.d - e - self.G, 0)

    def track(self, v, i, u, lam):
        """argmin over v' of cost(v, i, v') + lam |v' - u|: the stage LP of Experiment A with efficiency eta(v). The
        objective is convex piecewise linear in v', so a breakpoint is optimal."""
        hi = np.minimum(self.V, v + i)
        need = np.clip((self.d - self.G) / self.eta(v), 0, self.H)
        cand = np.stack([np.clip(x, 0, hi) for x in (u, v + i - self.H, v + i - need, np.zeros_like(v), hi)])
        obj = self.cost(v[None], i[None], cand) + lam * np.abs(cand - u[None])
        return np.take_along_axis(cand, np.argmin(np.round(obj, 9), axis=0)[None], axis=0)[0]


class HeadDP:
    """DP with continuous decisions. The post-decision value W_t(v', z) = E[V_{t+1}(v', i', z') | z_t = z] is stored on a
    storage grid and interpolated linearly. Stage cost and W are piecewise linear in v', so for a given (v, i, z) the
    minimum is attained at a grid node or at a breakpoint of the stage cost; both are tried."""

    def __init__(self, w: Head, proc: RegimeProcess, dv: float):
        self.w, self.P, self.p_init, self.dv = w, proc.P, proc.p_init, dv
        self.vg = np.linspace(0, w.V, int(round(w.V / dv)) + 1)
        self.ivals = np.unique(proc.points[0, :, :, 0])
        self.pz = np.zeros((2, len(self.ivals)))
        for z in range(2):
            for k, x in enumerate(proc.points[0, z, :, 0]):
                self.pz[z, np.searchsorted(self.ivals, x)] += proc.probs[0, z, k]

    def term(self):
        return -self.w.ct * self.vg[:, None] * np.ones((1, 2))

    def best(self, v, i, W, model):
        """min over v' of cost(v, i, v') + W(v') (W: [grid] values): value and v', ties toward more water."""
        v, i = np.asarray(v, float)[:, None], np.asarray(i, float)[:, None]
        hi = np.minimum(self.w.V, v + i)
        br = [np.clip(v + i - h, 0, hi) for h in self.w.break_releases(v, **model)] + [hi]
        cand = np.concatenate([np.broadcast_to(self.vg, (len(v), len(self.vg)))] + br, axis=1)
        wv = np.concatenate([np.broadcast_to(W, (len(v), len(W)))] + [np.interp(b, self.vg, W) for b in br], axis=1)
        q = self.w.cost(v, i, cand, **model) + wv
        m = q.min(axis=1, keepdims=True)
        vn = np.where(q <= m + 1e-9, cand, -1.0).max(axis=1)
        return m[:, 0], vn

    def solve(self, **model):
        """Post-decision values Ws[t] [grid, z] and expected cost of the model (true, eta=..., or alpha=...)."""
        Ws = [None] * self.w.T
        Ws[-1] = self.term()
        nv, ni = len(self.vg), len(self.ivals)
        vv, ii = np.repeat(self.vg, ni), np.tile(self.ivals, nv)
        for t in reversed(range(1, self.w.T)):
            J = np.stack([self.best(vv, ii, Ws[t][:, z], model)[0].reshape(nv, ni) for z in range(2)], axis=2)
            Ws[t - 1] = np.einsum("viz,zi->vz", J, self.pz) @ self.P.T
        J0 = np.stack([self.best(np.full(ni, self.w.v0), self.ivals, Ws[0][:, z], model)[0] for z in range(2)], axis=1)
        return Ws, float(np.einsum("iz,zi,z->", J0, self.pz, self.p_init))

    def from_cuts(self, cuts):
        """Post-decision values given by SDDP cuts: cuts[t][z] = [(intercept, slope), ...]; the last is terminal."""
        Ws = []
        for t in range(self.w.T - 1):
            c = [np.asarray(cuts[t][z]) for z in range(2)]
            Ws.append(np.stack([(x[:, :1] + x[:, 1:] * self.vg[None]).max(axis=0) for x in c], axis=1))
        return Ws + [self.term()]


class LookaheadDecision:
    """v' = argmin of the stage cost of `model` (empty: the true one) plus the stored post-decision value."""

    def __init__(self, dp: HeadDP, Ws, **model):
        self.dp, self.Ws, self.model = dp, Ws, model

    def __call__(self, t, v, i, z):
        out = np.empty(len(v))
        for zz in (0, 1):
            s = z == zz
            if s.any():
                out[s] = self.dp.best(v[s], i[s], self.Ws[t][:, zz], self.model)[1]
        return out


class SACDecision:
    def __init__(self, w: Head, model, obs_fn, lam):
        self.w, self.model, self.obs_fn, self.lam = w, model, obs_fn, lam

    def __call__(self, t, v, i, z):
        o = self.obs_fn(t, v[:, None], i[:, None], z[:, None]).astype(np.float32)
        a = np.clip(np.asarray(self.model.predict(o, deterministic=True)[0], float)[:, 0], 0, 1)
        return self.w.track(v, i, a * self.w.V, self.lam)


def simulate_head(w: Head, scen: dict, decide) -> dict:
    """True cost, unserved energy and storage of a policy on every path (common to all methods)."""
    n, T = scen["z"].shape
    v = np.full(n, w.v0)
    tot, uns, stor = np.zeros(n), np.zeros(n), np.zeros((n, T + 1))
    stor[:, 0] = v
    for t in range(T):
        i = scen["inflow"][:, t, 0]
        vn = decide(t, v, i, scen["z"][:, t])
        c = w.cost(v, i, vn)
        assert np.isfinite(c).all(), "infeasible decision"
        tot += c
        uns += w.unserved(v, i, vn)
        v = vn
        stor[:, t + 1] = v
    return dict(total=tot - w.ct * v, unserved=uns, storage=stor)


class HeadEnv(gym.Env):
    """Experiment A's SAC environment (same observation, action and reward scaling) with the true head effect."""

    def __init__(self, w: Head, scen: dict, lam: float, reward_scale: float):
        self.w, self.scen, self.lam, self.scale = w, scen, lam, float(reward_scale)
        self.obs_fn = ObsFn(w.sys, scen["inflow"].reshape(-1, 1).max(axis=0), informed=True)
        self.observation_space = gym.spaces.Box(-5, 5, shape=(self.obs_fn.dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)

    def _obs(self):
        s = self.scen
        return self.obs_fn(self.t, np.array([[self.v]]), s["inflow"][self.p, self.t][None],
                           s["z"][self.p, self.t:self.t + 1])[0].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.p, self.t, self.v = int(self.np_random.integers(len(self.scen["z"]))), 0, self.w.v0
        return self._obs(), {}

    def step(self, action):
        i = float(self.scen["inflow"][self.p, self.t, 0])
        u = float(np.clip(action[0], 0, 1)) * self.w.V
        vn = float(self.w.track(np.array([self.v]), np.array([i]), np.array([u]), self.lam)[0])
        c = float(self.w.cost(self.v, i, vn))
        self.v, self.t = vn, self.t + 1
        done = self.t == self.w.T
        if done:
            c -= self.w.ct * self.v
        return (np.zeros(self.obs_fn.dim, np.float32) if done else self._obs()), -c / self.scale, done, False, {}


def train_sac_head(w: Head, train: dict, val: dict, lam: float, lr: float, steps: int, seed: int, out: Path,
                   eval_every: int, reward_scale: float) -> dict:
    """SAC with Experiment A's hyperparameters (rl.train_sac); keeps the checkpoint with the lowest validation cost."""
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    env = HeadEnv(w, train, lam, reward_scale)
    model = SAC("MlpPolicy", env, learning_rate=lr, buffer_size=300_000, learning_starts=2_000, batch_size=256,
                tau=0.005, gamma=1.0, train_freq=1, gradient_steps=1, policy_kwargs=dict(net_arch=[256, 256]), seed=seed,
                verbose=0, device="cpu")
    curve, best, t0 = [], dict(val=np.inf, step=-1), time.perf_counter()

    class CB(BaseCallback):
        def _on_step(self) -> bool:
            if self.num_timesteps % eval_every == 0:
                m = float(simulate_head(w, val, SACDecision(w, self.model, env.obs_fn, lam))["total"].mean())
                curve.append(dict(step=self.num_timesteps, val_mean_total=m))
                if m < best["val"]:
                    best.update(val=m, step=self.num_timesteps)
                    self.model.save(out / "best")
            return True

    model.learn(total_timesteps=steps, callback=CB())
    meta = dict(a=w.a, lam=lam, lr=lr, seed=seed, steps=steps, best_val=best["val"], best_step=best["step"], curve=curve,
                wall_seconds=time.perf_counter() - t0)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta
