"""SAC (Stable-Baselines3) with the stage-LP feasibility layer.

Episode = one pre-generated training trajectory (sampled uniformly with the env's seeded RNG). The observation at
stage t is built only from (t, v_t, i_t) and, for the informed variant, z_t. The action is a storage-target fraction
per region in [0, 1]; the stage LP (stagelp.StageLP) returns the dispatch; the reward is minus the physical stage
cost (and, at the true horizon, minus the terminal adjustment), divided by a fixed reward scale. The episode
terminates (not truncates) at t = T, so the critic's bootstrap target is zero there.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

from .evaluate import evaluate, simulate
from .policies import SACPolicy
from .stagelp import StageLP
from .system import System


class ObsFn:
    """Fixed affine scaling of the observation to about [-1, 1], from known bounds and training-set inflow maxima."""

    def __init__(self, sys: System, inflow_scale: np.ndarray, informed: bool):
        self.sys, self.iscale, self.informed = sys, np.asarray(inflow_scale, float), informed
        self.dscale = sys.demand.max(axis=0)
        self.dim = 3 * sys.R + 3 + int(informed)

    def __call__(self, t: int, v: np.ndarray, inflow: np.ndarray, z: np.ndarray | None) -> np.ndarray:
        n = v.shape[0]
        m = self.sys.month(t)
        parts = [2 * v / self.sys.v_max - 1, 2 * inflow / self.iscale - 1,
                 np.tile(2 * self.sys.demand_at(t) / self.dscale - 1, (n, 1)),
                 np.full((n, 1), 2 * t / max(self.sys.T - 1, 1) - 1),
                 np.full((n, 1), np.sin(2 * np.pi * m / 12)), np.full((n, 1), np.cos(2 * np.pi * m / 12))]
        if self.informed:
            assert z is not None, "informed observation needs z_t"
            parts.append((1.0 - 2.0 * z.reshape(n, 1)))              # dry = +1, normal = -1
        return np.concatenate(parts, axis=1)


class HydroEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sys: System, scen: dict, obs_fn: ObsFn, lam: float, reward_scale: float):
        self.sys, self.scen, self.obs_fn = sys, scen, obs_fn
        self.lp = StageLP(sys, lam)
        self.scale = float(reward_scale)
        self.observation_space = gym.spaces.Box(-5, 5, shape=(obs_fn.dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(0.0, 1.0, shape=(sys.R,), dtype=np.float32)
        self.n_paths = scen["z"].shape[0]
        self.lp_failures = 0
        self.track = []

    def _obs(self):
        z = self.scen["z"][self.p, self.t:self.t + 1] if self.obs_fn.informed else None
        o = self.obs_fn(self.t, self.v[None], self.scen["inflow"][self.p, self.t][None], z)
        return o[0].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.p = int(self.np_random.integers(self.n_paths))
        self.t = 0
        self.v = self.sys.v0.astype(float).copy()
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, float), 0, 1)
        u = a * self.sys.v_max
        x, ok = self.lp.solve(self.t, self.v, self.scen["inflow"][self.p, self.t], u)
        if not ok:                                 # never expected (spill and shortage make every stage feasible)
            self.lp_failures += 1
            return self._obs(), -1e3, True, False, {"lp_failure": True}
        s = self.sys.slices
        cost = float(x @ self.lp.phys_cost)
        self.track.append(float(np.abs(x[s["v"]] - u).sum()))
        self.v = x[s["v"]].copy()
        self.t += 1
        terminated = self.t == self.sys.T
        if terminated:
            cost -= float(self.sys.c_terminal @ self.v)            # terminal adjustment at the true horizon
            obs = np.zeros(self.obs_fn.dim, np.float32)
        else:
            obs = self._obs()
        return obs, -cost / self.scale, terminated, False, {"cost": cost}


def ent_coef_value(model) -> float:
    """SAC's current entropy coefficient alpha (learned when ent_coef = "auto", else the fixed value)."""
    import torch
    if model.log_ent_coef is not None:
        return float(torch.exp(model.log_ent_coef.detach()).item())
    return float(model.ent_coef_tensor)


def evaluate_sac(model, sys, scen, obs_fn, lam, informed, name="SAC"):
    pol = SACPolicy(sys, model, obs_fn, lam, informed, name)
    sim = simulate(pol, sys, scen)
    ev = evaluate(sys, scen, sim["X"], sim["ok"])
    return ev, sim, pol


def train_sac(sys: System, train: dict, val: dict, informed: bool, lam: float, lr: float, steps: int, seed: int,
              outdir: Path, eval_every: int, reward_scale: float, hp: dict | None = None,
              eval_at: list[int] | None = None) -> dict:
    """eval_at: extra steps at which to score the policy on the validation paths (besides every eval_every)."""
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    hp = dict(net_arch=[256, 256], batch_size=256, buffer_size=300_000, learning_starts=2_000, tau=0.005,
              gamma=1.0, train_freq=1, gradient_steps=1, **(hp or {}))
    iscale = train["inflow"].reshape(-1, sys.R).max(axis=0)                    # training statistics only
    obs_fn = ObsFn(sys, iscale, informed)
    env = HydroEnv(sys, train, obs_fn, lam, reward_scale)
    model = SAC("MlpPolicy", env, learning_rate=lr, buffer_size=hp["buffer_size"],
                learning_starts=hp["learning_starts"], batch_size=hp["batch_size"], tau=hp["tau"], gamma=hp["gamma"],
                train_freq=hp["train_freq"], gradient_steps=hp["gradient_steps"],
                ent_coef=hp.get("ent_coef", "auto"),        # SB3 default "auto": learned, target entropy -dim(A)
                policy_kwargs=dict(net_arch=hp["net_arch"]), seed=seed, verbose=0, device="cpu")
    curve = []
    best = dict(val=np.inf, step=-1)
    t_start = time.perf_counter()
    eval_seconds = [0.0]

    def do_eval(step):
        te = time.perf_counter()
        ev, sim, _ = evaluate_sac(model, sys, val, obs_fn, lam, informed)
        m = float(ev["per_path"]["total"].mean())
        curve.append(dict(step=step, val_mean_total=m, val_unserved=float(ev["per_path"]["unserved"].mean()),
                          val_track=float(ev["per_path"]["track_mean"].mean()), alpha=ent_coef_value(model),
                          wall=time.perf_counter() - t_start, train=te - t_start - eval_seconds[0]))
        if m < best["val"]:
            best.update(val=m, step=step)
            model.save(outdir / "best")
        eval_seconds[0] += time.perf_counter() - te

    class CB(BaseCallback):
        def _on_step(self) -> bool:
            if self.num_timesteps % eval_every == 0 or self.num_timesteps in extra:
                do_eval(self.num_timesteps)
            return True

    extra = set(eval_at or ())
    model.learn(total_timesteps=steps, callback=CB())
    if not curve or curve[-1]["step"] != steps:
        do_eval(steps)
    wall = time.perf_counter() - t_start
    meta = dict(informed=informed, lam=lam, lr=lr, steps=steps, seed=seed, reward_scale=reward_scale,
                eval_every=eval_every, hp=hp, inflow_scale=iscale.tolist(), best_val=best["val"],
                best_step=best["step"], wall_seconds=wall, eval_seconds=eval_seconds[0],
                train_seconds=wall - eval_seconds[0], train_lp_solves=env.lp.n_solves,
                train_lp_seconds=env.lp.seconds, train_lp_failures=env.lp.failures + env.lp_failures,
                train_track_mean=float(np.mean(env.track)) if env.track else None, final_alpha=ent_coef_value(model),
                curve=curve,
                torch_threads=torch.get_num_threads())
    (outdir / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def load_sac(outdir: Path, sys: System):
    from stable_baselines3 import SAC
    meta = json.loads((Path(outdir) / "meta.json").read_text())
    model = SAC.load(Path(outdir) / "best", device="cpu")
    obs_fn = ObsFn(sys, np.asarray(meta["inflow_scale"]), meta["informed"])
    return model, obs_fn, meta
