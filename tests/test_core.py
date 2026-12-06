"""Correctness checks. Run: python -m pytest tests -q"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.brazil import brazil_system, fit_regime_process  # noqa: E402
from rlsddp.dp import SingleGrid  # noqa: E402
from rlsddp.evaluate import cvar_upper, evaluate, paired_ci, simulate  # noqa: E402
from rlsddp.policies import DPBelief, DPInformed, GreedyPolicy, Policy, RuleCurvePolicy  # noqa: E402
from rlsddp.process import RegimeProcess, simple_process  # noqa: E402
from rlsddp.rl import HydroEnv, ObsFn  # noqa: E402
from rlsddp.stagelp import StageLP  # noqa: E402
from rlsddp.system import single_reservoir  # noqa: E402

CFG = json.loads((ROOT / "configs" / "expA.json").read_text())


def sysA(**kw):
    return single_reservoir(dict(CFG["system"], **kw))


def procA(p=0.85, **kw):
    return simple_process(dict(CFG["process"], p_stay=p, **kw))


def deterministic(value: float) -> RegimeProcess:
    return procA(dry_support=[value] * 3, normal_support=[value] * 3)


# ------------------------------------------------------------------ hand-calculated cases

def test_one_stage_greedy_hand_calculation():
    s = sysA(T=1)
    scen = deterministic(2.0).sample(1, 1, 0)
    sim = simulate(GreedyPolicy(s), s, scen)
    ev = evaluate(s, scen, sim["X"], sim["ok"])
    r = ev["per_path"].iloc[0]
    # v=5, i=2: h=3, g=3 (cost 9), l=0, v'=4, terminal -1*4
    assert r.op_cost == pytest.approx(9.0)
    assert r.terminal == pytest.approx(-4.0)
    assert r.total == pytest.approx(5.0)
    assert ev["feas"]["feasible"]


def test_two_stage_dp_hand_calculation():
    # inflow 1 each stage, c_terminal 1 < c_g 3: use all hydro. Stage 1: h=3, g=3; stage 2: h=3, g=3; v_3 = 1.
    s = sysA(T=2)
    g = SingleGrid(s, deterministic(1.0), 0.5)
    pol, J = g.solve_informed()
    assert J == pytest.approx(9 + 9 - 1)
    scen = deterministic(1.0).sample(3, 2, 0)
    ev = evaluate(s, scen, **{k: v for k, v in simulate(DPInformed(g, pol), s, scen).items() if k in ("X", "ok")})
    assert np.allclose(ev["per_path"]["total"], 17.0)


def test_two_stage_shortage_and_terminal_value():
    # v0 = 0, no inflow: h = 0, g = 4, l = 2 each stage -> 2 * (12 + 40) = 104, terminal 0
    s = sysA(T=2, v1=0)
    g = SingleGrid(s, deterministic(0.0), 1.0)
    _, J = g.solve_informed()
    assert J == pytest.approx(104.0)
    # high terminal value: storing beats generating when c_terminal > c_l
    s2 = sysA(T=1, c_terminal=25)
    g2 = SingleGrid(s2, deterministic(0.0), 1.0)
    _, J2 = g2.solve_informed()
    assert J2 == pytest.approx(4 * 3 + 2 * 20 - 25 * 5)        # keep all 5 units: shortage 2 costs 40 < 125


# ------------------------------------------------------------------ balances, bounds, evaluator

def test_evaluator_detects_violations():
    s, pr = sysA(), procA()
    scen = pr.sample(20, s.T, 1)
    sim = simulate(GreedyPolicy(s), s, scen)
    ev = evaluate(s, scen, sim["X"], sim["ok"])
    assert ev["feas"]["feasible"] and ev["feas"]["max_water_res"] < 1e-9
    X = sim["X"].copy()
    X[0, 3, s.slices["h"]] += 0.5                       # breaks water and energy balance
    bad = evaluate(s, scen, X, sim["ok"])
    assert not bad["feas"]["feasible"] and bad["feas"]["max_water_res"] == pytest.approx(0.5)
    X = sim["X"].copy()
    X[1, 2, s.slices["v"]] = s.v_max + 1                # storage bound violation
    assert evaluate(s, scen, X, sim["ok"])["feas"]["max_bound_viol"] == pytest.approx(1.0)


def test_stage_lp_empty_and_full_storage():
    s = sysA()
    lp = StageLP(s, 30.0)
    x, ok = lp.solve(0, np.array([0.0]), np.array([0.0]), np.array([5.0]))
    sl = s.slices
    assert ok and x[sl["h"]][0] == pytest.approx(0) and x[sl["l"]][0] == pytest.approx(2)    # forced shortage
    x, ok = lp.solve(0, np.array([10.0]), np.array([4.0]), np.array([10.0]))
    assert ok and x[sl["v"]][0] == pytest.approx(10) and x[sl["q"]][0] + x[sl["h"]][0] == pytest.approx(4)
    # target above reachable storage: tracking error is reported, never a constraint violation
    x, ok = lp.solve(0, np.array([1.0]), np.array([0.0]), np.array([10.0]))
    assert ok and x[sl["dp"]][0] + x[sl["dm"]][0] == pytest.approx(9.0)


def test_large_lambda_tracks_feasible_targets_exactly():
    s = sysA()
    lp = StageLP(s, 1.5 * s.max_marginal_cost())
    for u in (2.0, 5.0, 7.0):
        x, ok = lp.solve(0, np.array([5.0]), np.array([2.0]), np.array([u]))
        assert ok and x[s.slices["v"]][0] == pytest.approx(u)


def test_brazil_nodal_balance_and_edges():
    s = brazil_system(36)
    assert s.R == 4 and s.n_nodes == 5 and s.E == 10
    W, B, U = s.matrices()
    # every directed edge leaves one node and enters another; no double counting
    fcols = B[:, s.slices["f"]]
    assert np.allclose(fcols.sum(axis=0), 0) and (np.abs(fcols).sum(axis=0) == 2).all()
    lp = StageLP(s, 1e-6)
    x, ok = lp.solve(5, s.v0, np.zeros(4), s.v0)
    assert ok
    assert np.allclose(B @ x, s.node_demand(5), atol=1e-6)
    assert np.allclose(W @ x, s.v0, atol=1e-6)


# ------------------------------------------------------------------ process

def test_process_transitions_and_marginals():
    pr = procA(0.85)
    sc = pr.sample(20000, 24, 3)
    z = sc["z"]
    same = (z[:, 1:] == z[:, :-1]).mean()
    assert same == pytest.approx(0.85, abs=0.01)
    assert (z[:, 0] == 0).mean() == pytest.approx(0.5, abs=0.02)
    dry = sc["inflow"][..., 0][z == 0]
    assert set(np.unique(dry)) <= {0, 1, 2} and dry.mean() == pytest.approx(1.0, abs=0.02)
    marg = pr.regime_marginal(24)
    pts, w = pr.independent_support(5, marg)
    assert w.sum() == pytest.approx(1) and np.allclose(pts[:, 0], [0, 1, 2, 3, 4])
    assert np.allclose(w, [0.125, 0.25, 0.25, 0.25, 0.125])


def test_brazil_regime_fit_is_consistent():
    pr, info = fit_regime_process()
    assert 0.5 < pr.P[0, 0] < 1 and np.allclose(pr.probs.sum(-1), 1)
    assert (pr.points >= 0).all()
    cm = pr.conditional_mean()
    assert (cm[:, 0].sum(-1) < cm[:, 1].sum(-1)).all()          # dry regime has less total inflow every month
    assert info["frac_dry"] == pytest.approx(0.5, abs=0.02)


def test_scenario_generation_is_seeded():
    a, b = procA().sample(50, 24, 9), procA().sample(50, 24, 9)
    assert np.array_equal(a["inflow"], b["inflow"]) and np.array_equal(a["z"], b["z"])


# ------------------------------------------------------------------ information structure

class Spy(Policy):
    """Records what it sees; restricted policies must never see z."""

    def __init__(self, s, informed):
        self.s, self.informed, self.seen = s, informed, []

    def decide(self, t, v, obs):
        self.seen.append(set(obs))
        g = GreedyPolicy(self.s)
        return g.decide(t, v, obs)


def test_restricted_policies_never_see_z_and_informed_do():
    s, pr = sysA(), procA()
    scen = pr.sample(5, s.T, 4)
    r, i = Spy(s, False), Spy(s, True)
    simulate(r, s, scen)
    simulate(i, s, scen)
    assert all(k == {"inflow"} for k in r.seen) and all(k == {"inflow", "z"} for k in i.seen)
    assert ObsFn(s, np.ones(1), False).dim + 1 == ObsFn(s, np.ones(1), True).dim


@pytest.mark.parametrize("make", ["belief", "rule", "dp"])
def test_no_access_to_future_inflows(make):
    s, pr = sysA(), procA()
    scen = pr.sample(40, s.T, 5)
    tau = 10
    alt = {k: np.copy(v) for k, v in scen.items()}
    alt["inflow"][:, tau + 1:] = 4 - alt["inflow"][:, tau + 1:]      # change the future only
    alt["z"][:, tau + 1:] = 1 - alt["z"][:, tau + 1:]
    g = SingleGrid(s, pr, 0.25)
    if make == "belief":
        g.solve_belief(101)
        pols = [DPBelief(g), DPBelief(g)]
    elif make == "rule":
        pols = [RuleCurvePolicy(s, 0.6, 5.0), RuleCurvePolicy(s, 0.6, 5.0)]
    else:
        pol, _ = g.solve_informed()
        pols = [DPInformed(g, pol), DPInformed(g, pol)]
    X1 = simulate(pols[0], s, scen)["X"]
    X2 = simulate(pols[1], s, alt)["X"]
    assert np.allclose(X1[:, : tau + 1], X2[:, : tau + 1])


# ------------------------------------------------------------------ environment

def test_env_reset_step_terminal_and_reward():
    s, pr = sysA(), procA()
    scen = pr.sample(30, s.T, 6)
    obs_fn = ObsFn(s, np.full(1, 4.0), True)
    env = HydroEnv(s, scen, obs_fn, 30.0, 10.0)
    o, _ = env.reset(seed=123)
    p = env.p
    rng = np.random.default_rng(0)
    acts, rew, steps = [], 0.0, 0
    while True:
        a = rng.random(1).astype(np.float32)
        acts.append(a)
        o, r, term, trunc, info = env.step(a)
        rew += r
        steps += 1
        assert not trunc
        if term:
            break
    assert steps == s.T
    # replay the same targets through the common evaluator: reward = -(operating + terminal) / scale

    class Replay(RuleCurvePolicy):
        def target_fraction(self, t, v, obs):
            return np.asarray(acts[t], float).reshape(1, 1)

    one = {k: v[p:p + 1] for k, v in scen.items() if k != "seed"}
    sim = simulate(Replay(s, 0.0, 30.0), s, one)
    ev = evaluate(s, one, sim["X"], sim["ok"])
    assert -rew * 10.0 == pytest.approx(ev["per_path"]["total"].iloc[0], rel=1e-9)
    env2 = HydroEnv(s, scen, obs_fn, 30.0, 10.0)
    o2, _ = env2.reset(seed=123)
    assert env2.p == p


# ------------------------------------------------------------------ DP / stats

def test_dp_grid_convergence_and_sddp_agreement():
    s, pr = sysA(), procA()
    Js = [SingleGrid(s, pr, dv).solve_informed()[1] for dv in (1.0, 0.5, 0.25)]
    assert max(Js) - min(Js) < 1e-9
    log = ROOT / "results" / "A" / "p085" / "sddp_informed_log.json"
    if log.exists():                                   # SDDP bound vs the DP optimum of the same model
        b = json.loads(log.read_text())["bound"]
        assert b <= Js[0] + 1e-6 and (Js[0] - b) / Js[0] < 1e-3


def test_belief_dp_between_informed_and_independent():
    s, pr = sysA(), procA(0.95)
    g = SingleGrid(s, pr, 0.5)
    _, Ji = g.solve_informed()
    Jb = g.solve_belief(201)
    assert Ji <= Jb + 1e-6


def test_stats_helpers():
    x = np.arange(100.0)
    assert cvar_upper(x, 0.95) == pytest.approx(np.mean([95, 96, 97, 98, 99]))
    m, lo, hi = paired_ci(x + 1, x)
    assert m == pytest.approx(1) and lo == pytest.approx(1) and hi == pytest.approx(1)


def test_crosscheck_results_if_present():
    f = ROOT / "results" / "crosscheck.json"
    if not f.exists():
        pytest.skip("run scripts/crosscheck.py first")
    c = json.loads(f.read_text())
    assert c["msppy3"]["rel_err"] < 1e-5
    for k in ("stage_A", "stage_B"):
        assert c[k]["all_optimal"] and c[k]["max_rel_obj_diff"] < 1e-6
