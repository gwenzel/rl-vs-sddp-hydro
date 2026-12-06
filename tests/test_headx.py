"""C at longer horizons / head on average storage (src/rlsddp/headx.py). Run: python -m pytest tests/test_headx.py -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.head import Head, HeadDP  # noqa: E402
from rlsddp.headx import HeadX, HeadXDP, XPolicy, simulate_x  # noqa: E402
from rlsddp.process import simple_process  # noqa: E402
from rlsddp.system import single_reservoir  # noqa: E402

CFG = json.loads((ROOT / "configs" / "expA.json").read_text())


def sysT(T):
    return single_reservoir(dict(CFG["system"], T=T))


def proc(p=0.85):
    return simple_process(dict(CFG["process"], p_stay=p))


@pytest.mark.parametrize("a", [0.0, 0.4])
def test_start_mode_is_experiment_C(a):
    S = sysT(24)
    J = HeadDP(Head(S, a), proc(), 0.1).solve()[1]
    assert HeadXDP(HeadX(S, a, "start"), proc(), 0.1).solve()[1] == pytest.approx(J, abs=1e-9)
    for kw in (dict(eta=1.1), dict(alpha=0.85)):
        Jc = HeadDP(Head(S, a), proc(), 0.1).solve(**kw)[1]
        assert HeadXDP(HeadX(S, a, "start"), proc(), 0.1).solve("own", **kw)[1] == pytest.approx(Jc, abs=1e-9)


def test_avg_mode_without_head_effect_is_A():
    S = sysT(24)
    J = HeadDP(Head(S, 0.0), proc(), 0.1).solve()[1]
    assert HeadXDP(HeadX(S, 0.0, "avg"), proc(), 0.1).solve()[1] == pytest.approx(J, abs=1e-6)


def test_avg_cost_by_hand():
    w = HeadX(sysT(24), 0.4, "avg")
    # v = 8, i = 0, v' = 6: h = 2, average storage 7, eta = 0.6 + 0.8 * 0.7 = 1.16, e = 2.32, thermal 3.68
    assert w.cost(8.0, 0.0, 6.0) == pytest.approx(3 * 3.68)
    assert w.cost(8.0, 0.0, 6.0, month="lp") == pytest.approx(3 * (6 - 2 * (0.6 + 0.8 * 0.8)))


def test_avg_decisions_match_brute_force():
    w = HeadX(sysT(24), 0.4, "avg")
    dp, rng = HeadXDP(w, proc(), 0.25), np.random.default_rng(2)
    Ws, _ = dp.solve()
    fine = np.linspace(0, 10, 40001)
    for k in range(40):
        v, i, z, t = rng.random() * 10, float(rng.integers(5)), int(rng.integers(2)), int(rng.integers(24))
        got, vn = dp.best([v], [i], Ws[t][:, z])
        brute = (w.cost(v, i, fine) + np.interp(fine, dp.vg, Ws[t][:, z])).min()
        assert abs(got[0] - brute) < 2e-3                         # brute force is itself a 0.00025 grid


def test_value_matches_simulation_at_long_horizon():
    w = HeadX(sysT(60), 0.4, "avg")
    dp = HeadXDP(w, proc(), 0.1)
    Ws, J = dp.solve()
    x = simulate_x(w, proc().sample(3000, 60, 9), XPolicy(dp, Ws))["total"]
    assert abs(x.mean() - J) < 4 * x.std() / np.sqrt(len(x)) + 1e-3 * abs(J)
