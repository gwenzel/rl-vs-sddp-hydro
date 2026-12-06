"""Experiment D: Experiment A plus a level-dependent irrigation rule (in the style of Chile's Laja and Maule
agreements). In an irrigation-season month t, if storage at the END of the month v' is below the threshold Y,
irrigation rights are curtailed and a fixed compensation K is charged:

    stage cost(t, v, i, v') = A's cost(v, i, v') + K 1[t in season] 1[v' < Y]

Irrigation water is taken downstream of the turbines, so the water balance is A's. The step sits on the decision v',
so it cannot be removed by fixing today's state (unlike the head effect of Experiment C).

  true model        the step above (a binary variable in a MIP)
  relaxed model     s K max(0, 1 - v'/Y): the LP relaxation of  min K b  s.t.  v' >= Y (1 - b),  0 <= b <= 1,
                    scaled by s (s = 1 is the convex envelope of the step)
  ignore            no penalty (A's model)

Every policy chooses next storage v'; the dispatch is then A's (h = min(H, v + i - v'), rest spilled).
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


class Irrig:
    def __init__(self, sys: System, K: float, Y: float, season):
        self.base = Head(sys, 0.0)
        b = self.base
        self.sys, self.T, self.V, self.H, self.G, self.d = sys, b.T, b.V, b.H, b.G, b.d
        self.cg, self.cl, self.ct, self.v0 = b.cg, b.cl, b.ct, b.v0
        self.K, self.Y, self.season = float(K), float(Y), set(int(m) for m in season)
        assert 0 < self.Y < self.V

    def active(self, t) -> bool:
        return self.K > 0 and (int(t) % 12) in self.season

    def penalty(self, t, vn, relax=None, ignore=False):
        vn = np.asarray(vn, float)
        if ignore or not self.active(t):
            return np.zeros_like(vn)
        if relax is not None:
            return relax * self.K * np.maximum(0.0, 1.0 - vn / self.Y)
        return np.where(vn < self.Y - 1e-9, self.K, 0.0)

    def cost(self, t, v, i, vn, relax=None, ignore=False):
        return self.base.cost(v, i, vn) + self.penalty(t, vn, relax, ignore)

    def unserved(self, v, i, vn):
        return self.base.unserved(v, i, vn)

    def candidates(self, v, i):
        """Next storages at which A's stage cost has a kink, plus the threshold Y (all clipped to [0, min(V, v+i)])."""
        hi = np.minimum(self.V, v + i)
        br = [np.clip(v + i - h, 0, hi) for h in self.base.break_releases(v)]
        return br + [np.clip(np.full(np.shape(v), self.Y), 0, hi), hi]

    def track(self, t, v, i, u, lam):
        """argmin over v' of the true cost(t, v, i, v') + lam |v' - u|. On each side of Y the objective is convex
        piecewise linear, and approaching Y from below is never better than Y itself, so the kinks, u and Y suffice."""
        hi = np.minimum(self.V, v + i)
        cand = np.stack([np.clip(u, 0, hi), np.zeros_like(v)] + self.candidates(v, i))
        obj = self.cost(t, v[None], i[None], cand) + lam * np.abs(cand - u[None])
        return np.take_along_axis(cand, np.argmin(np.round(obj, 9), axis=0)[None], axis=0)[0]


class IrrigDP:
    """DP with continuous decisions, as head.HeadDP: post-decision values W_t(v', z) on a storage grid (Y on the grid),
    minimum over grid nodes and the stage cost's kinks. The step is lower semicontinuous from the right at Y, so the
    infimum below Y is never needed."""

    def __init__(self, w: Irrig, proc: RegimeProcess, dv: float):
        self.w, self.P, self.p_init, self.dv = w, proc.P, proc.p_init, dv
        self.vg = np.linspace(0, w.V, int(round(w.V / dv)) + 1)
        assert np.isclose(self.vg, w.Y).any(), "the threshold must be a grid node"
        self.ivals = np.unique(proc.points[0, :, :, 0])
        self.pz = np.zeros((2, len(self.ivals)))
        for z in range(2):
            for k, x in enumerate(proc.points[0, z, :, 0]):
                self.pz[z, np.searchsorted(self.ivals, x)] += proc.probs[0, z, k]

    def term(self):
        return -self.w.ct * self.vg[:, None] * np.ones((1, 2))

    def best(self, t, v, i, W, model):
        v, i = np.asarray(v, float)[:, None], np.asarray(i, float)[:, None]
        hi = np.minimum(self.w.V, v + i)
        br = self.w.candidates(v, i)
        cand = np.concatenate([np.broadcast_to(self.vg, (len(v), len(self.vg)))] + br, axis=1)
        cand = np.minimum(cand, hi)
        wv = np.interp(cand, self.vg, W)
        q = self.w.cost(t, v, i, cand, **model) + wv
        m = q.min(axis=1, keepdims=True)
        vn = np.where(q <= m + 1e-9, cand, -1.0).max(axis=1)
        return m[:, 0], vn

    def solve(self, **model):
        Ws = [None] * self.w.T
        Ws[-1] = self.term()
        nv, ni = len(self.vg), len(self.ivals)
        vv, ii = np.repeat(self.vg, ni), np.tile(self.ivals, nv)
        for t in reversed(range(1, self.w.T)):
            J = np.stack([self.best(t, vv, ii, Ws[t][:, z], model)[0].reshape(nv, ni) for z in range(2)], axis=2)
            Ws[t - 1] = np.einsum("viz,zi->vz", J, self.pz) @ self.P.T
        J0 = np.stack([self.best(0, np.full(ni, self.w.v0), self.ivals, Ws[0][:, z], model)[0] for z in range(2)], 1)
        return Ws, float(np.einsum("iz,zi,z->", J0, self.pz, self.p_init))

    def from_cuts(self, cuts):
        Ws = []
        for t in range(self.w.T - 1):
            c = [np.asarray(cuts[t][z]) for z in range(2)]
            Ws.append(np.stack([(x[:, :1] + x[:, 1:] * self.vg[None]).max(axis=0) for x in c], axis=1))
        return Ws + [self.term()]


class IrrigLookahead:
    """v' = argmin of the stage cost of `model` (empty: the true rule) plus the stored post-decision value."""

    def __init__(self, dp: IrrigDP, Ws, **model):
        self.dp, self.Ws, self.model = dp, Ws, model

    def __call__(self, t, v, i, z):
        out = np.empty(len(v))
        for zz in (0, 1):
            s = z == zz
            if s.any():
                out[s] = self.dp.best(t, v[s], i[s], self.Ws[t][:, zz], self.model)[1]
        return out


class IrrigSAC:
    def __init__(self, w: Irrig, model, obs_fn, lam):
        self.w, self.model, self.obs_fn, self.lam = w, model, obs_fn, lam

    def __call__(self, t, v, i, z):
        o = self.obs_fn(t, v[:, None], i[:, None], z[:, None]).astype(np.float32)
        a = np.clip(np.asarray(self.model.predict(o, deterministic=True)[0], float)[:, 0], 0, 1)
        return self.w.track(t, v, i, a * self.w.V, self.lam)


def simulate_irrig(w: Irrig, scen: dict, decide) -> dict:
    n, T = scen["z"].shape
    v = np.full(n, w.v0)
    tot, uns, pen, stor = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros((n, T + 1))
    stor[:, 0] = v
    for t in range(T):
        i = scen["inflow"][:, t, 0]
        vn = decide(t, v, i, scen["z"][:, t])
        c = w.cost(t, v, i, vn)
        assert np.isfinite(c).all(), "infeasible decision"
        tot += c
        pen += w.penalty(t, vn)
        uns += w.unserved(v, i, vn)
        v = vn
        stor[:, t + 1] = v
    return dict(total=tot - w.ct * v, unserved=uns, penalty=pen, storage=stor)


class IrrigEnv(gym.Env):
    """Experiment A's SAC environment with the irrigation rule in the stage problem and in the reward."""

    def __init__(self, w: Irrig, scen: dict, lam: float, reward_scale: float):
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
        vn = float(self.w.track(self.t, np.array([self.v]), np.array([i]), np.array([u]), self.lam)[0])
        c = float(self.w.cost(self.t, self.v, i, vn))
        self.v, self.t = vn, self.t + 1
        done = self.t == self.w.T
        if done:
            c -= self.w.ct * self.v
        return (np.zeros(self.obs_fn.dim, np.float32) if done else self._obs()), -c / self.scale, done, False, {}


def train_sac_irrig(w: Irrig, train: dict, val: dict, lam: float, lr: float, steps: int, seed: int, out: Path,
                    eval_every: int, reward_scale: float) -> dict:
    """SAC with Experiment A's hyperparameters; keeps the checkpoint with the lowest validation cost."""
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    env = IrrigEnv(w, train, lam, reward_scale)
    model = SAC("MlpPolicy", env, learning_rate=lr, buffer_size=300_000, learning_starts=2_000, batch_size=256,
                tau=0.005, gamma=1.0, train_freq=1, gradient_steps=1, policy_kwargs=dict(net_arch=[256, 256]), seed=seed,
                verbose=0, device="cpu")
    curve, best, t0 = [], dict(val=np.inf, step=-1), time.perf_counter()

    class CB(BaseCallback):
        def _on_step(self) -> bool:
            if self.num_timesteps % eval_every == 0:
                m = float(simulate_irrig(w, val, IrrigSAC(w, self.model, env.obs_fn, lam))["total"].mean())
                curve.append(dict(step=self.num_timesteps, val_mean_total=m))
                if m < best["val"]:
                    best.update(val=m, step=self.num_timesteps)
                    self.model.save(out / "best")
            return True

    model.learn(total_timesteps=steps, callback=CB())
    meta = dict(K=w.K, lam=lam, lr=lr, seed=seed, steps=steps, best_val=best["val"], best_step=best["step"], curve=curve,
                wall_seconds=time.perf_counter() - t0)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta
