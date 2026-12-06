"""Tabular Q-learning on Experiment A (written before rlsddp/tabq.py). Run: python -m pytest tests -q"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.dp import SingleGrid  # noqa: E402
from rlsddp.evaluate import evaluate, simulate  # noqa: E402
from rlsddp.process import simple_process  # noqa: E402
from rlsddp.system import single_reservoir  # noqa: E402
from rlsddp.tabq import TabularQ, policy_value  # noqa: E402

CFG = json.loads((ROOT / "configs" / "expA.json").read_text())


def case(T=24, p=0.85, **proc):
    s = single_reservoir(dict(CFG["system"], T=T))
    pr = simple_process(dict(CFG["process"], p_stay=p, **proc))
    return s, pr, SingleGrid(s, pr, 1.0)


def test_policy_value_of_dp_policy_is_dp_optimum():
    for p in (0.5, 0.95):
        _, _, g = case(p=p)
        pol, J = g.solve_informed()
        assert policy_value(g, pol) == pytest.approx(J, abs=1e-9)
        poli, _ = g.solve_independent()                         # z-blind policy evaluated under the true model
        assert policy_value(g, poli[:, :, None, :]) >= J - 1e-9


def test_first_update_by_hand():
    # T = 1, inflow always 2, v = 5. Q starts at 0, so the greedy tie-break picks the largest feasible v' = 7:
    # h = 0, g = 4 (cost 12), shed 2 (cost 40), terminal -7. With step 1/n^w and n = 1 the new Q is the target 45.
    s, pr, g = case(T=1, dry_support=[2, 2, 2], normal_support=[2, 2, 2])
    q = TabularQ(g, informed=True)
    scen = pr.sample(1, 1, 0)
    q.train(scen, power=0.7, eps0=0.0, seed=0)
    i2 = int(np.searchsorted(g.ivals, 2.0))
    z = int(scen["z"][0, 0])
    assert q.Q[0, 5, z, i2, 7] == pytest.approx(45.0)
    assert q.N[0, 5, z, i2].sum() == 1
    assert np.count_nonzero(q.Q) == 1


def test_restricted_learner_ignores_z_and_informed_uses_it():
    _, pr, g = case(T=6)
    scen = pr.sample(2000, 6, 1)
    flipped = dict(scen, z=1 - scen["z"])
    a, b = TabularQ(g, informed=False), TabularQ(g, informed=False)
    a.train(scen, power=0.7, eps0=0.5, seed=3)
    b.train(flipped, power=0.7, eps0=0.5, seed=3)
    assert a.Q.shape[2] == 1 and np.array_equal(a.Q, b.Q)
    c, d = TabularQ(g, informed=True), TabularQ(g, informed=True)
    c.train(scen, power=0.7, eps0=0.5, seed=3)
    d.train(flipped, power=0.7, eps0=0.5, seed=3)
    assert c.Q.shape[2] == 2 and not np.array_equal(c.Q, d.Q)


def test_greedy_policy_is_feasible_and_scored_by_common_evaluator():
    s, pr, g = case(T=6)
    q = TabularQ(g, informed=True)
    q.train(pr.sample(3000, 6, 2), power=0.7, eps0=0.5, seed=4)
    pol = q.greedy()
    amax = np.rint(np.minimum(g.V, g.vg[:, None] + g.ivals[None, :]) / g.dv).astype(int)   # [v, i]
    assert (pol <= amax[None, :, None, :]).all() and (pol >= 0).all()
    test = pr.sample(500, 6, 5)
    sim = simulate(q.policy(), s, test)
    ev = evaluate(s, test, sim["X"], sim["ok"])
    assert ev["feas"]["feasible"]
    # the simulated mean agrees with the exact policy value up to sampling error
    se = ev["per_path"]["total"].std() / np.sqrt(500)
    assert abs(ev["per_path"]["total"].mean() - policy_value(g, pol)) < 4 * se


def test_converges_to_dp_on_a_short_horizon():
    _, pr, g = case(T=4, p=0.9)
    _, J = g.solve_informed()
    q = TabularQ(g, informed=True)
    q.train(pr.sample(200_000, 4, 6), power=0.6, eps0=1.0, seed=7)
    assert policy_value(g, q.greedy()) == pytest.approx(J, rel=2e-3)
    r = TabularQ(g, informed=False)
    r.train(pr.sample(200_000, 4, 6), power=0.6, eps0=1.0, seed=7)
    assert policy_value(g, r.greedy()) >= J - 1e-9

