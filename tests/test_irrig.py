"""Experiment D (level-dependent irrigation rule). Run: python -m pytest tests/test_irrig.py -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import milp, LinearConstraint, Bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.dp import SingleGrid  # noqa: E402
from rlsddp.irrig import Irrig, IrrigDP, IrrigEnv, IrrigLookahead, IrrigSAC, simulate_irrig  # noqa: E402
from rlsddp.process import simple_process  # noqa: E402
from rlsddp.system import single_reservoir  # noqa: E402

CFG = json.loads((ROOT / "configs" / "expA.json").read_text())
SYS = single_reservoir(CFG["system"])
SEASON = list(range(6))


def proc(p=0.85):
    return simple_process(dict(CFG["process"], p_stay=p))


def irr(K=12.0, Y=3.0):
    return Irrig(SYS, K, Y, SEASON)


def test_hand_computed_stage_costs():
    w = irr()
    # A's stage cost: release 3 -> thermal 3 (cost 9); end at 2 < Y in season -> + K
    assert w.cost(0, 5.0, 0.0, 2.0) == pytest.approx(9 + 12)
    assert w.cost(6, 5.0, 0.0, 2.0) == pytest.approx(9)                    # month 6 is out of season
    assert w.cost(0, 5.0, 0.0, 3.0) == pytest.approx(3 * 4 + 20 * 0)        # exactly at Y: no penalty; release 2
    assert w.cost(12, 5.0, 0.0, 2.9) == pytest.approx(3 * 3.9 + 12)        # month 12 is in season again
    assert np.isinf(w.cost(0, 5.0, 1.0, 6.5))                              # more than the available water
    # convex relaxation: s K max(0, 1 - v'/Y); ignore: no penalty
    assert w.cost(0, 5.0, 0.0, 1.5, relax=2.0) == pytest.approx(3 * 3 + 2.0 * 12 * 0.5)
    assert w.cost(0, 5.0, 0.0, 2.0, ignore=True) == pytest.approx(9)


def test_relaxation_is_the_lp_relaxation_of_the_binary_rule():
    """min K b s.t. v' >= Y (1 - b), 0 <= b <= 1 equals K max(0, 1 - v'/Y): the convex envelope of the step."""
    w = irr()
    for vn in np.linspace(0, 10, 41):
        b = max(0.0, 1 - vn / 3.0)
        assert w.penalty(0, vn, relax=1.0) == pytest.approx(12 * b)
        assert w.penalty(0, vn, relax=1.0) <= w.penalty(0, vn) + 1e-12      # below the step everywhere


@pytest.mark.parametrize("p", [0.5, 0.95])
def test_zero_penalty_is_experiment_A(p):
    J = SingleGrid(SYS, proc(p), 0.25).solve_informed()[1]
    assert IrrigDP(irr(K=0.0), proc(p), 0.25).solve()[1] == pytest.approx(J, abs=1e-9)


def test_out_of_season_rule_never_binds():
    """With an empty season the model is A, whatever K."""
    J = IrrigDP(Irrig(SYS, 24.0, 3.0, []), proc(), 0.25).solve()[1]
    assert J == pytest.approx(SingleGrid(SYS, proc(), 0.25).solve_informed()[1], abs=1e-9)


def test_decisions_are_optimal_between_grid_points():
    """The breakpoint search equals a brute-force search over v' 0.0005 apart, for every model and month type."""
    w, rng = irr(K=24.0), np.random.default_rng(1)
    dp = IrrigDP(w, proc(), 0.25)
    fine = np.linspace(0, 10, 20001)
    for model in (dict(), dict(relax=1.5), dict(ignore=True)):
        Ws, _ = dp.solve(**model)
        for k in range(30):
            v, i, z, t = rng.random() * 10, float(rng.integers(5)), int(rng.integers(2)), int(rng.integers(24))
            got, vn = dp.best(t, [v], [i], Ws[t][:, z], model)
            brute = (w.cost(t, v, i, fine, **model) + np.interp(fine, dp.vg, Ws[t][:, z])).min()
            assert got[0] <= brute + 1e-9 and got[0] >= brute - 0.05
            assert 0 <= vn[0] <= min(10, v + i) + 1e-12


def test_dp_value_grows_with_the_penalty_and_matches_simulation():
    Js = [IrrigDP(irr(K=K), proc(), 0.1).solve()[1] for K in (0.0, 6.0, 12.0, 24.0)]
    assert all(b >= a - 1e-9 for a, b in zip(Js, Js[1:]))
    w = irr(K=24.0)
    dp = IrrigDP(w, proc(), 0.05)
    Ws, Jt = dp.solve()
    assert abs(IrrigDP(w, proc(), 0.1).solve()[1] - Jt) < 2e-3 * Jt
    x = simulate_irrig(w, proc().sample(4000, 24, 5), IrrigLookahead(dp, Ws))["total"]
    assert abs(x.mean() - Jt) < 4 * x.std() / np.sqrt(len(x))


@pytest.mark.parametrize("lam", [5.0, 30.0])
@pytest.mark.parametrize("t", [0, 7])
def test_target_layer_is_the_stage_milp(lam, t):
    """min cost + lam |v' - u| with the binary rule, against a MILP solver."""
    w, rng = irr(K=12.0), np.random.default_rng(0)
    for k in range(60):
        v, i, u = rng.random() * 10, float(rng.integers(5)), rng.random() * 10
        K = 12.0 if t % 12 < 6 else 0.0
        # x = v', h, q, g, l, dp, dm, b
        c = [0, 0, 0, 3, 20, lam, lam, K]
        A = [[1, 1, 1, 0, 0, 0, 0, 0], [0, 1, 0, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, -1, 1, 0], [1, 0, 0, 0, 0, 0, 0, 3.0]]
        r = milp(c, constraints=LinearConstraint(A, [v + i, 6, u, 3.0], [v + i, 6, u, np.inf]),
                 bounds=Bounds([0, 0, 0, 0, 0, 0, 0, 0], [10, 3, np.inf, 4, np.inf, np.inf, np.inf, 1]),
                 integrality=[0, 0, 0, 0, 0, 0, 0, 1])
        vn = float(w.track(t, np.array([v]), np.array([i]), np.array([u]), lam)[0])
        assert w.cost(t, v, i, vn) + lam * abs(vn - u) == pytest.approx(r.fun, abs=1e-6)


def test_env_return_matches_simulator_and_hides_the_future():
    pr = proc()
    sc = pr.sample(50, 24, 3)
    w = irr(K=24.0)

    class Const:
        def predict(self, o, deterministic=True):
            return np.full((len(o), 1), 0.35, np.float32), None

    env = IrrigEnv(w, sc, 30.0, 10.0)
    cost = simulate_irrig(w, sc, IrrigSAC(w, Const(), env.obs_fn, 30.0))["total"]
    for s in range(5):
        o, _ = env.reset(seed=s)
        assert o.shape == env.observation_space.shape
        tot, done = 0.0, False
        while not done:
            _, r, done, _, _ = env.step(np.array([0.35], np.float32))
            tot -= 10.0 * r
        assert tot == pytest.approx(cost[env.p], abs=1e-6)
    sc2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in sc.items()}
    sc2["inflow"][:, 12:] = 4
    sc2["z"][:, 12:] = 1
    a = simulate_irrig(w, sc, IrrigSAC(w, Const(), env.obs_fn, 30.0))["storage"]
    b = simulate_irrig(w, sc2, IrrigSAC(w, Const(), env.obs_fn, 30.0))["storage"]
    assert np.array_equal(a[:, :13], b[:, :13])


def test_sddp_cuts_if_present():
    """Saved SDDP.jl models: convex ones have a bound within 0.2% of the DP of the same model; every bound (SDDiP's
    included) is below the DP optimum of the true model."""
    fs = sorted((ROOT / "results" / "D").glob("sddp_p*.json"))
    if not fs:
        pytest.skip("run scripts/run_d.py sddp first")
    for f in fs:
        for m in json.loads(f.read_text())["models"]:
            assert m["bound"] <= m["dp_true_value"] + 0.02
            if m["kind"] != "sddip":
                assert abs(m["dp_model_value"] - m["bound"]) < 2e-3 * m["dp_model_value"]
