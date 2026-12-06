"""Experiment C (head effect). Run: python -m pytest tests/test_head.py -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.dp import SingleGrid  # noqa: E402
from rlsddp.head import Head, HeadDP, HeadEnv, LookaheadDecision, SACDecision, simulate_head  # noqa: E402
from rlsddp.process import simple_process  # noqa: E402
from rlsddp.system import single_reservoir  # noqa: E402

CFG = json.loads((ROOT / "configs" / "expA.json").read_text())
SYS = single_reservoir(CFG["system"])


def proc(p=0.85):
    return simple_process(dict(CFG["process"], p_stay=p))


def test_hand_computed_stage_costs():
    w = Head(SYS, 0.4)
    assert w.cost(10.0, 2.0, 9.0) == pytest.approx(3 * (6 - 4.2))          # eta(10) = 1.4, h = 3
    assert w.cost(0.0, 2.0, 2.0) == pytest.approx(3 * 4 + 20 * 2)          # no release: thermal 4, shed 2
    assert w.cost(0.0, 2.0, 0.0) == pytest.approx(3 * 4 + 20 * 0.8)        # eta(0) = 0.6, h = 2
    assert w.cost(5.0, 4.0, 2.0) == pytest.approx(3 * 3)                   # eta(5) = 1, h capped at 3, rest spilled
    assert np.isinf(w.cost(5.0, 1.0, 6.5))                                 # more than the available water


@pytest.mark.parametrize("p", [0.5, 0.95])
def test_zero_amplitude_is_experiment_A(p):
    J = SingleGrid(SYS, proc(p), 0.25).solve_informed()[1]
    assert HeadDP(Head(SYS, 0.0), proc(p), 0.25).solve()[1] == pytest.approx(J, abs=1e-9)


def test_decisions_are_optimal_between_grid_points():
    """The breakpoint search equals a brute-force search over v' 0.0005 apart, for every model."""
    w, rng = Head(SYS, 0.4), np.random.default_rng(1)
    dp = HeadDP(w, proc(), 0.25)
    fine = np.linspace(0, 10, 20001)
    for model in (dict(), dict(eta=1.3), dict(alpha=0.85)):
        Ws, _ = dp.solve(**model)
        for k in range(20):
            v, i, z, t = rng.random() * 10, float(rng.integers(5)), int(rng.integers(2)), int(rng.integers(24))
            got, vn = dp.best([v], [i], Ws[t][:, z], model)
            brute = (w.cost(v, i, fine, **model) + np.interp(fine, dp.vg, Ws[t][:, z])).min()
            assert got[0] <= brute + 1e-9 and got[0] >= brute - 0.05
            assert 0 <= vn[0] <= min(10, v + i) + 1e-12


def test_dp_converges_and_matches_simulation():
    w, pr = Head(SYS, 0.4), proc()
    J = [HeadDP(w, pr, dv).solve()[1] for dv in (0.1, 0.05)]
    assert abs(J[0] - J[1]) < 1e-3 * J[1]
    dp = HeadDP(w, pr, 0.05)
    Ws, Jt = dp.solve()
    x = simulate_head(w, pr.sample(4000, 24, 5), LookaheadDecision(dp, Ws))["total"]
    assert abs(x.mean() - Jt) < 4 * x.std() / np.sqrt(len(x))


def test_envelope_bounds_energy_and_touches_corners():
    w = Head(SYS, 0.3)
    v, h = np.meshgrid(np.linspace(0, 10, 41), np.linspace(0, 3, 31), indexing="ij")
    env = w.model_energy(v, h, alpha=1.0)
    assert (env >= w.eta(v) * h - 1e-12).all()
    for vv in (0.0, 10.0):
        for hh in (0.0, 3.0):
            assert w.model_energy(vv, hh, alpha=1.0) == pytest.approx(w.eta(vv) * hh)
    mid = w.model_energy((v[:-1] + v[1:]) / 2, (h[:-1] + h[1:]) / 2, alpha=1.0)
    assert (mid >= (env[:-1] + env[1:]) / 2 - 1e-12).all()                 # concave along storage


@pytest.mark.parametrize("lam", [5.0, 30.0])
@pytest.mark.parametrize("a", [0.0, 0.4])
def test_target_layer_is_the_stage_lp(lam, a):
    """Closed form of min cost + lam |v' - u| against a linear program (eta(v) is a constant once v is known)."""
    w, rng = Head(SYS, a), np.random.default_rng(0)
    for k in range(60):
        v, i, u = rng.random() * 10, float(rng.integers(5)), rng.random() * 10
        # v', h, q, g, l, dp, dm
        r = linprog([0, 0, 0, 3, 20, lam, lam], A_eq=[[1, 1, 1, 0, 0, 0, 0], [0, w.eta(v), 0, 1, 1, 0, 0],
                                                      [1, 0, 0, 0, 0, -1, 1]], b_eq=[v + i, 6, u],
                    bounds=[(0, 10), (0, 3), (0, None), (0, 4), (0, None), (0, None), (0, None)])
        vn = float(w.track(np.array([v]), np.array([i]), np.array([u]), lam)[0])
        assert w.cost(v, i, vn) + lam * abs(vn - u) == pytest.approx(r.fun, abs=1e-7)


def test_env_return_matches_simulator_and_hides_the_future():
    pr = proc()
    sc = pr.sample(50, 24, 3)
    w = Head(SYS, 0.3)

    class Const:
        def predict(self, o, deterministic=True):
            return np.full((len(o), 1), 0.6, np.float32), None

    env = HeadEnv(w, sc, 30.0, 10.0)
    cost = simulate_head(w, sc, SACDecision(w, Const(), env.obs_fn, 30.0))["total"]
    for s in range(5):
        o, _ = env.reset(seed=s)
        assert o.shape == env.observation_space.shape
        tot, done = 0.0, False
        while not done:
            _, r, done, _, _ = env.step(np.array([0.6], np.float32))
            tot -= 10.0 * r
        assert tot == pytest.approx(cost[env.p], abs=1e-6)
    sc2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in sc.items()}
    sc2["inflow"][:, 12:] = 4
    sc2["z"][:, 12:] = 1
    a = simulate_head(w, sc, SACDecision(w, Const(), env.obs_fn, 30.0))["storage"]
    b = simulate_head(w, sc2, SACDecision(w, Const(), env.obs_fn, 30.0))["storage"]
    assert np.array_equal(a[:, :13], b[:, :13])


def test_sddp_cuts_if_present():
    """Saved SDDP.jl models: the bound is below and close to the DP optimum of the same convex model."""
    fs = sorted((ROOT / "results" / "C").glob("sddp_p*.json"))
    if not fs:
        pytest.skip("run scripts/run_c.py sddp first")
    for f in fs:
        d = json.loads(f.read_text())
        for m in d["models"]:
            assert m["bound"] <= m["dp_model_value"] + 0.02
            assert m["dp_model_value"] - m["bound"] < 2e-3 * m["dp_model_value"]


def test_sddp_cut_values_if_present():
    """The cuts themselves, not only the bound: they lie below the DP post-decision values of the same convex model
    everywhere and reproduce the reported bound at the root. Guards against misreading SDDP.jl's cut files, where the
    "intercept" is the cut's height at its sampled state and not at v = 0."""
    fs = sorted((ROOT / "results" / "C").glob("sddp_p*.json"))
    if not fs:
        pytest.skip("run scripts/run_c.py sddp first")
    for f in fs:
        p = int(f.stem[-3:]) / 100
        ms = json.loads(f.read_text())["models"]
        pick = [m for m in ms if m.get("eta") in (0.7, 1.0) or (m.get("a"), m.get("alpha")) in ((0.2, 0.9), (0.4, 0.8))]
        assert len(pick) == 4
        for m in pick:
            w = Head(SYS, m.get("a", 0.0))
            kw = dict(eta=m["eta"]) if "eta" in m else dict(alpha=m["alpha"])
            dp = HeadDP(w, proc(p), 0.05)
            Ws, _ = dp.solve(**kw)
            Wc = [x - w.ct * w.V for x in dp.from_cuts(m["cuts"])[:-1]]
            assert max((c - x).max() for c, x in zip(Wc, Ws)) < 0.05
            J0 = np.stack([dp.best(np.full(len(dp.ivals), w.v0), dp.ivals, Wc[0][:, z], kw)[0] for z in range(2)], 1)
            assert float(np.einsum("iz,zi,z->", J0, dp.pz, dp.p_init)) == pytest.approx(m["bound"], rel=1e-3)


def test_sddp_policy_is_optimal_without_head_effect_if_present():
    fs = sorted((ROOT / "results" / "C").glob("sddp_p*.json"))
    if not fs:
        pytest.skip("run scripts/run_c.py sddp first")
    for f in fs:
        p = int(f.stem[-3:]) / 100
        m = next(m for m in json.loads(f.read_text())["models"] if m.get("eta") == 1.0)
        w, dp = Head(SYS, 0.0), HeadDP(Head(SYS, 0.0), proc(p), 0.05)
        sc = proc(p).sample(2000, 24, 5)
        opt = simulate_head(w, sc, LookaheadDecision(dp, dp.solve()[0]))["total"].mean()
        pol = simulate_head(w, sc, LookaheadDecision(dp, dp.from_cuts(m["cuts"]), eta=1.0))["total"].mean()
        assert pol == pytest.approx(opt, rel=5e-4)
