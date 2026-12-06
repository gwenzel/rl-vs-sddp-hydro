"""Experiment E (chance constraint on storage). Run: python -m pytest tests/test_chance.py -q"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.chance import Chance, ChanceDP, ChanceEnv, ChancePolicy, ChanceSAC, mix, simulate_chance  # noqa: E402
from rlsddp.dp import SingleGrid  # noqa: E402
from rlsddp.process import simple_process  # noqa: E402
from rlsddp.system import single_reservoir  # noqa: E402

CFG = json.loads((ROOT / "configs" / "expA.json").read_text())
SYS = single_reservoir(CFG["system"])


def proc(p=0.85):
    return simple_process(dict(CFG["process"], p_stay=p))


def test_hand_computed_events_and_penalties():
    w = Chance(SYS, 3.0)
    assert w.cost(5.0, 0.0, 2.0) == pytest.approx(9)                       # A's cost: release 3, thermal 3
    assert w.viol(5.0, 0.0, 2.0) and not w.viol(5.0, 0.0, 3.0)              # ends below Y = 3 / exactly at Y
    assert w.pen(5.0, 0.0, 1.5) == pytest.approx(1.5) and w.pen(5.0, 0.0, 4.0) == 0
    d = Chance(SYS, event="deficit")                                         # demand 6, thermal 4: hydro must give 2
    assert d.viol(5.0, 0.0, 3.5) and not d.viol(5.0, 0.0, 3.0)
    assert d.pen(5.0, 0.0, 3.5) == pytest.approx(0.5)


@pytest.mark.parametrize("p", [0.5, 0.95])
def test_zero_multiplier_and_zero_penalty_are_experiment_A(p):
    J = SingleGrid(SYS, proc(p), 0.25).solve_informed()[1]
    dp = ChanceDP(Chance(SYS, 3.0), proc(p), 0.25)
    W1s, J1 = dp.solve_free()
    assert J1 == pytest.approx(J, abs=1e-9)
    assert dp.solve_lagrange(0.0, W1s)[1] == pytest.approx(J, abs=1e-9)
    assert dp.solve_penalty(0.0)[1] == pytest.approx(J, abs=1e-9)


@pytest.mark.parametrize("event", ["storage", "deficit"])
def test_values_before_violation_are_at_most_mu_above_free_values(event):
    """W0 <= mu + W1: from f = 0 one can run A's policy and pay mu at most once. This is why a violating decision
    approaching the threshold never beats the threshold itself, so the candidate set is complete."""
    w = Chance(SYS, 3.0 if event == "storage" else None, event)
    dp = ChanceDP(w, proc(), 0.25)
    W1s, _ = dp.solve_free()
    for mu in (5.0, 40.0, 200.0):
        W0s, _ = dp.solve_lagrange(mu, W1s)
        for t in range(w.T):
            assert (W0s[t] <= mu + W1s[t] + 1e-9).all() and (W0s[t] >= W1s[t] - 1e-9).all()


def test_lagrangian_value_is_concave_with_slope_the_violation_probability():
    w, pr = Chance(SYS, 3.0), proc()
    dp = ChanceDP(w, pr, 0.1)
    W1s, _ = dp.solve_free()
    mus = [0.0, 20.0, 40.0, 50.0, 60.0, 80.0, 150.0]
    Js = [dp.solve_lagrange(m, W1s)[1] for m in mus]
    sl = np.diff(Js) / np.diff(mus)
    assert (sl >= -1e-9).all() and (np.diff(sl) <= 1e-9).all()
    sc = pr.sample(20000, 24, 7)
    risks = []
    for m in mus:
        W0s, J = dp.solve_lagrange(m, W1s)
        r = simulate_chance(w, sc, ChancePolicy(dp, "lagrange", W1s=W1s, W0s=W0s, mu=m))
        x = r["total"] + m * r["violated"]
        assert abs(x.mean() - J) < 4 * x.std() / np.sqrt(len(x)) + 0.02 * J * 0.01   # grid error is below 0.02%
        risks.append(r["violated"].mean())
    se = 0.01
    for k in range(len(mus) - 1):                                           # P(mu_hi) <= slope <= P(mu_lo)
        assert risks[k + 1] - se <= sl[k] <= risks[k] + se


@pytest.mark.parametrize("event,rmin", [("storage", 0.0), ("deficit", 0.0), ("storage", 1.0)])
def test_decisions_are_optimal_between_grid_points(event, rmin):
    """The candidate search equals a brute-force search over v' 0.0005 apart, for every kind of continuation."""
    w = Chance(SYS, 3.0 if event == "storage" else None, event, rmin)
    dp, rng = ChanceDP(w, proc(), 0.25), np.random.default_rng(1)
    W1s, _ = dp.solve_free()
    W0s, _ = dp.solve_lagrange(40.0, W1s)
    Wps, _ = dp.solve_penalty(8.0)
    fine = np.linspace(0, 10, 20001)
    for k in range(40):
        v, i, z, t = rng.random() * 10, float(rng.integers(5)), int(rng.integers(2)), int(rng.integers(24))
        for c in (dict(W=Wps[t][:, z], s=8.0), dict(W0=W0s[t][:, z], W1=W1s[t][:, z], mu=40.0),
                  dict(W0=Wps[t][:, z], W1=W1s[t][:, z], mu=25.0)):
            got, vn = dp.best([v], [i], **c)
            brute = (w.cost(v, i, fine) + dp.cont(v, i, fine, **c)).min()
            assert got[0] <= brute + 1e-9 and got[0] >= brute - 0.05
            assert 0 <= vn[0] <= w.top(v, i) + 1e-12


def test_required_release():
    w = Chance(SYS, 3.0, rmin=1.0)
    assert w.top(5.0, 0.0) == pytest.approx(4.0) and w.top(0.5, 0.0) == 0.0 and w.top(9.5, 2.0) == 10.0
    assert np.isinf(w.cost(5.0, 0.0, 4.5)) and np.isfinite(w.cost(5.0, 0.0, 4.0))
    assert w.cost(0.5, 0.0, 0.0) == pytest.approx(3 * 4 + 20 * 1.5)      # all water released, still short


def test_free_policy_never_pays_and_lagrangian_policy_switches_after_a_violation():
    w, pr = Chance(SYS, 3.0), proc()
    dp = ChanceDP(w, pr, 0.25)
    W1s, _ = dp.solve_free()
    W0s, _ = dp.solve_lagrange(50.0, W1s)
    pol = ChancePolicy(dp, "lagrange", W1s=W1s, W0s=W0s, mu=50.0)
    free = ChancePolicy(dp, "penalty", Wps=W1s, s=0.0)
    v, i, z = np.array([2.0, 2.0]), np.array([1.0, 1.0]), np.array([0, 0])
    after = pol(3, v, i, z, np.array([1, 1]))
    assert np.allclose(after, free(3, v, i, z, np.array([0, 0])))


@pytest.mark.parametrize("event,rmin", [("storage", 0.0), ("deficit", 0.0), ("storage", 1.0)])
@pytest.mark.parametrize("f", [0, 1])
def test_target_layer_is_the_stage_milp(event, rmin, f):
    """min cost + mu 1[f = 0] 1[violation] + lam |v' - u|, against a MILP solver."""
    w = Chance(SYS, 3.0 if event == "storage" else None, event, rmin)
    rng, lam, mu = np.random.default_rng(0), 30.0, 40.0
    for k in range(60):
        v, i, u = rng.random() * 10, float(rng.integers(5)), rng.random() * 10
        # x = v', h, q, g, l, dp, dm, b
        c = [0, 0, 0, 3, 20, lam, lam, mu if f == 0 else 0.0]
        row = [1, 0, 0, 0, 0, 0, 0, 3.0] if event == "storage" else [0, 1, 0, 0, 0, 0, 0, 2.0]
        A = [[1, 1, 1, 0, 0, 0, 0, 0], [0, 1, 0, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, -1, 1, 0], row,
             [0, 1, 1, 0, 0, 0, 0, 0]]
        lo4 = 3.0 if event == "storage" else 2.0
        r = milp(c, constraints=LinearConstraint(A, [v + i, 6, u, lo4, min(rmin, v + i)], [v + i, 6, u, np.inf, np.inf]),
                 bounds=Bounds([0] * 8, [10, 3, np.inf, 4, np.inf, np.inf, np.inf, 1]),
                 integrality=[0, 0, 0, 0, 0, 0, 0, 1])
        vn = float(w.track(np.array([v]), np.array([i]), np.array([u]), lam, np.array([f]), mu)[0])
        got = w.cost(v, i, vn) + (mu if f == 0 and w.viol(v, i, vn) else 0.0) + lam * abs(vn - u)
        assert got == pytest.approx(r.fun, abs=1e-6)


def test_mix_is_the_cheapest_randomization():
    rng = np.random.default_rng(3)
    for k in range(30):
        risk, cost = rng.random(6), rng.random(6) * 10
        eps = rng.random() * 0.8 + 0.1
        q = mix(risk, cost, eps)
        if risk.min() > eps:
            assert q is None
            continue
        best = min(cost[a] for a in range(6) if risk[a] <= eps)
        for a, b in itertools.combinations(range(6), 2):
            if risk[a] != risk[b] and min(risk[a], risk[b]) <= eps <= max(risk[a], risk[b]):
                x = (eps - risk[b]) / (risk[a] - risk[b])
                best = min(best, x * cost[a] + (1 - x) * cost[b])
        assert q @ risk <= eps + 1e-9 and q @ cost == pytest.approx(best, abs=1e-9)


def test_simulator_flags_the_first_violation():
    w = Chance(SYS, 3.0)
    sc = dict(z=np.zeros((1, 24), int), inflow=np.zeros((1, 24, 1)))
    targets = [4.0, 2.0, 1.0] + [0.0] * 21                                   # v0 = 5 -> 4 -> 2 -> ...

    def decide(t, v, i, z, f):
        return np.minimum(np.array([targets[t]]), v + i)

    r = simulate_chance(w, sc, decide)
    assert r["violated"][0] and r["first"][0] == 1


def test_env_return_matches_simulator_and_hides_the_future():
    pr = proc()
    sc = pr.sample(50, 24, 3)
    w, mu = Chance(SYS, 3.0), 5.0                                           # below lam |Y - u|: the layer violates

    class Const:
        def predict(self, o, deterministic=True):
            return np.full((len(o), 1), 0.25, np.float32), None

    env = ChanceEnv(w, sc, 30.0, mu, 10.0)
    r = simulate_chance(w, sc, ChanceSAC(w, Const(), env.obs_fn, 30.0, mu))
    lag = r["total"] + mu * r["violated"]
    assert r["violated"].any()
    for s in range(8):
        o, _ = env.reset(seed=s)
        assert o.shape == env.observation_space.shape and o[-1] == -1
        tot, done = 0.0, False
        while not done:
            o, rew, done, _, _ = env.step(np.array([0.25], np.float32))
            tot -= 10.0 * rew
            if not done:
                assert o[-1] == (1 if env.f else -1)
        assert tot == pytest.approx(lag[env.p], abs=1e-6)
    sc2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in sc.items()}
    sc2["inflow"][:, 12:] = 4
    sc2["z"][:, 12:] = 1
    a = simulate_chance(w, sc, ChanceSAC(w, Const(), env.obs_fn, 30.0, mu))["storage"]
    b = simulate_chance(w, sc2, ChanceSAC(w, Const(), env.obs_fn, 30.0, mu))["storage"]
    assert np.array_equal(a[:, :13], b[:, :13])
