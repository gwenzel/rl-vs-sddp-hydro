"""Experiment F (hidden drought persistence). Run: python -m pytest tests/test_hidden.py -q"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.dp import SingleGrid  # noqa: E402
from rlsddp.hidden import (EWMA, PAR2, QMDP, Belief, Hidden, Informed, TableModel, emission_pmf, fit_ar,  # noqa: E402
                           fit_models, make_process, push_linear, simulate, solve)
from rlsddp.process import DRY, simple_process  # noqa: E402
from rlsddp.system import single_reservoir  # noqa: E402

CFGA = json.loads((ROOT / "configs" / "expA.json").read_text())
CFGF = json.loads((ROOT / "configs" / "expF.json").read_text())
SYSA = single_reservoir(CFGA["system"])


def procA(p):
    return simple_process(dict(CFGA["process"], p_stay=p))


def start_value(h, model, V0):
    """E[V_0(v0, y_0)] with no history: the first inflow is drawn from the initial regime law."""
    pi = h.p_init @ h.pz                                                   # P(i_0)
    n = h.ni
    ii = np.arange(n)
    if isinstance(model, Informed):
        return float(sum(h.p_init[z] * h.pz[z] @ V0[ii * 2 + z, h.v0i] for z in (0, 1)))
    st = model.step(model.init(n), ii, np.zeros(n, dtype=np.int64))
    idx, w = model.weights(st, ii, np.zeros(n, dtype=np.int64))
    v = w[:, 0] * V0[idx[:, 0], h.v0i] + w[:, 1] * V0[idx[:, 1], h.v0i]
    return float(pi @ v)


# ------------------------------------------------------------------ inflow law
@pytest.mark.parametrize("mean,sd", [(1.0, 0.75), (3.0, 1.25), (1.0, 2.0)])
def test_emission_pmf_is_a_pmf_with_the_right_mean(mean, sd):
    g, p = emission_pmf(mean, sd, 0.5, 16.0)
    assert np.all(p >= 0) and p.sum() == pytest.approx(1)
    assert g[0] == 0 and g[-1] == 16 and np.allclose(np.diff(g), 0.5)
    assert p @ g == pytest.approx(mean, rel=0.03)                     # binning error only
    _, pf = emission_pmf(mean, sd, 0.5, 16.0, flood=0.05, flood_size=6.0)
    assert pf @ g == pytest.approx(p @ g + 0.3, abs=0.01)              # flood adds 0.05 x 6 (cap hardly binds)


def test_make_process_shapes_and_persistence():
    pr = make_process(CFGF["inflow"], dict(p=0.95, sd=1.25, flood=0.05))
    assert pr.points.shape == (12, 2, 33, 1) and np.allclose(pr.probs.sum(-1), 1)
    assert np.allclose(pr.P, [[0.95, 0.05], [0.05, 0.95]]) and np.allclose(pr.p_init, 0.5)


# ------------------------------------------------------------------ helpers
def test_push_linear_preserves_mean_and_clips():
    grid = np.arange(0, 10.5, 0.5)
    rv, rp = np.array([-1.0, 0.0, 1.3]), np.array([0.25, 0.5, 0.25])
    p = push_linear(np.array([4.1, -5.0, 30.0]), rv, rp, grid)
    assert np.allclose(p.sum(1), 1)
    assert p[0] @ grid == pytest.approx(4.1 + rv @ rp)                 # interior: linear split keeps the mean
    assert p[1, 0] == pytest.approx(1) and p[2, -1] == pytest.approx(1)


def test_fit_ar_recovers_coefficients():
    rng = np.random.default_rng(0)
    x = np.zeros(20000)
    for t in range(1, len(x)):
        x[t] = 1.0 + 0.6 * x[t - 1] + rng.normal()
    coef, res = fit_ar(x[:-1, None], x[1:])
    assert coef == pytest.approx([1.0, 0.6], abs=0.03) and res.std() == pytest.approx(1.0, abs=0.03)


def test_filter_matches_brute_force_enumeration():
    h = Hidden(SYSA, procA(0.85), 0.25)
    m = Belief(h, 51)
    rng = np.random.default_rng(1)
    for _ in range(5):
        seq = rng.integers(0, h.ni, 5)
        st = m.init(1)
        for i in seq:
            st = m.step(st, np.array([i]), np.zeros(1, dtype=np.int64))
        num = den = 0.0
        for zs in itertools.product((0, 1), repeat=5):
            pr = h.p_init[zs[0]] * h.pz[zs[0], seq[0]]
            for t in range(1, 5):
                pr *= h.P[zs[t - 1], zs[t]] * h.pz[zs[t], seq[t]]
            den += pr
            num += pr * (zs[-1] == DRY)
        if den > 0:
            assert st["b"][0] == pytest.approx(num / den)


# ------------------------------------------------------------------ DP against Experiment A's code
@pytest.mark.parametrize("p", [0.5, 0.95])
def test_informed_and_independent_match_experiment_A(p):
    h = Hidden(SYSA, procA(p), 0.25)
    g = SingleGrid(SYSA, procA(p), 0.25)
    m = Informed(h)
    _, V0 = solve(h, m)
    assert start_value(h, m, V0) == pytest.approx(g.solve_informed()[1], rel=1e-12)
    m = TableModel(h, np.tile(h.p_init @ h.pz, (h.ni, 1)))
    _, V0 = solve(h, m)
    assert start_value(h, m, V0) == pytest.approx(g.solve_independent()[1], rel=1e-12)


def test_belief_without_persistence_is_independent():
    h = Hidden(SYSA, procA(0.5), 0.25)
    b, ind = Belief(h, 51), TableModel(h, np.tile(h.p_init @ h.pz, (h.ni, 1)))
    assert start_value(h, b, solve(h, b)[1]) == pytest.approx(start_value(h, ind, solve(h, ind)[1]), rel=1e-12)


def test_belief_matches_experiment_A_and_is_ordered():
    h = Hidden(SYSA, procA(0.95), 0.25)
    g = SingleGrid(SYSA, procA(0.95), 0.25)
    Jb = start_value(h, Belief(h, 401), solve(h, Belief(h, 401))[1])
    Ji = g.solve_informed()[1]
    assert Jb == pytest.approx(g.solve_belief(401), rel=2e-3)          # both interpolate the belief, differently
    assert Ji - 1e-9 <= Jb                  # independent's own value is a model value, not a bound


def test_transitions_are_stochastic_and_par2_shifts_the_lag():
    pr = make_process(CFGF["inflow"], dict(p=0.95, sd=1.25, flood=0.05))
    sysF = single_reservoir(dict(CFGF["system"], T=6))
    h = Hidden(sysF, pr, 0.5)
    tr = pr.sample(200, 40, 5)
    mods = fit_models(h, tr["inflow"][..., 0], CFGF["fitted"], alpha=0.75, ns=21)
    mods.update(informed=Informed(h), belief=Belief(h, 51))
    for name, m in mods.items():
        rs = np.asarray(m.M.sum(1)).ravel()
        assert np.allclose(rs, 1), name
    m = mods["par2"]
    M = m.M.tocoo()
    i_from = m.icur[M.row]
    assert np.all(M.col % h.ni == i_from)                              # next lag is today's inflow
    assert isinstance(mods["par_ewma"], EWMA) and isinstance(m, PAR2)


def test_simulation_matches_dp_value():
    h = Hidden(SYSA, procA(0.85), 0.25)
    sc = procA(0.85).sample(4000, SYSA.T, 9)
    ii = np.searchsorted(h.ivals, sc["inflow"][..., 0])
    for m in (Informed(h), Belief(h, 201)):
        G, V0 = solve(h, m)
        tot = simulate(h, m, G, ii, sc["z"], 0)
        J = start_value(h, m, V0)
        assert abs(tot.mean() - J) < 4 * tot.std() / np.sqrt(len(tot)) + 2e-3 * abs(J)


def test_qmdp_is_between_informed_and_independent_in_simulation():
    h = Hidden(SYSA, procA(0.95), 0.25)
    sc = procA(0.95).sample(3000, SYSA.T, 10)
    ii = np.searchsorted(h.ivals, sc["inflow"][..., 0])
    inf = Informed(h)
    Gi, _ = solve(h, inf)
    q = QMDP(h, Gi)
    ind = TableModel(h, np.tile(h.p_init @ h.pz, (h.ni, 1)))
    Gn, _ = solve(h, ind)
    a = simulate(h, inf, Gi, ii, sc["z"], 0).mean()
    b = simulate(h, q, Gi, ii, sc["z"], 0).mean()
    c = simulate(h, ind, Gn, ii, sc["z"], 0).mean()
    assert a <= b <= c + 0.5
