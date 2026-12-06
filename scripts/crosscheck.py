"""Cross-implementation checks (results/crosscheck.json):

1. msppy3: the reused Brazil data and the generalized Julia block reproduce MSPPy's 3-stage optimum (782,309.19).
2. stage: the Python HiGHS stage LP (src/rlsddp/stagelp.py) and the Julia/JuMP block agree on objective and
   physical cost for random states, inflows, targets and lambdas, including empty/full storage and extreme targets,
   for both systems.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlsddp.brazil import DATA, brazil_system, load_history  # noqa: E402
from rlsddp.stagelp import StageLP  # noqa: E402
from rlsddp.system import System, single_reservoir  # noqa: E402

WORK = Path.home() / ".cache" / "rl_sddp" / "crosscheck"
WORK.mkdir(parents=True, exist_ok=True)


def julia(*args):
    r = subprocess.run(["julia", "--project=julia", "julia/sddp_hydro.jl", *map(str, args)], cwd=ROOT,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stdout + r.stderr)
    return r.stdout


def msppy3() -> dict:
    s = brazil_system(3)
    hist, years = load_history()
    hs = [[hist[y, mo].tolist() for y in range(len(years))] for mo in (1, 2)]      # Feb, Mar, joint by year
    inp = dict(system=s.to_json(), hist_scenarios=hs, discount=0.9906,
               inflow0=[39717.5640, 6632.5141, 15897.1830, 2525.2938])          # MSPPy notebook's initial inflow
    (WORK / "msppy3.json").write_text(json.dumps(inp))
    print(julia("msppy3", WORK / "msppy3.json", WORK / "msppy3_out.json").strip())
    out = json.loads((WORK / "msppy3_out.json").read_text())
    out["rel_err"] = abs(out["sddp_bound"] - out["msppy"]) / out["msppy"]
    out["data_dir"] = str(DATA.relative_to(ROOT))
    return out


def stage_cases(s: System, n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    cases = []
    for k in range(n):
        frac = rng.random(s.R) if k >= 4 else np.full(s.R, [0.0, 1.0, 0.0, 1.0][k])   # empty / full storage
        ufrac = rng.random(s.R) if k % 3 else np.full(s.R, float(k % 2))               # targets at the bounds
        inflow = rng.random(s.R) * (s.h_max * 1.5)
        lam = float(rng.choice([1e-6, 0.25 * s.max_marginal_cost(), 1.5 * s.max_marginal_cost()]))
        cases.append(dict(t=int(rng.integers(s.T)), v_in=(frac * s.v_max).tolist(), inflow=inflow.tolist(),
                          u=(ufrac * s.v_max).tolist(), lam=lam))
    return cases


def stage_check(s: System, n: int, seed: int) -> dict:
    cases = stage_cases(s, n, seed)
    tag = s.name
    (WORK / f"stage_{tag}.json").write_text(json.dumps(dict(system=s.to_json(), cases=cases)))
    julia("stage", WORK / f"stage_{tag}.json", WORK / f"stage_{tag}_out.json")
    jl = json.loads((WORK / f"stage_{tag}_out.json").read_text())
    rows = []
    lps = {}
    for c, j in zip(cases, jl):
        lp = lps.setdefault(c["lam"], StageLP(s, c["lam"]))
        x, ok = lp.solve(c["t"], np.array(c["v_in"]), np.array(c["inflow"]), np.array(c["u"]))
        obj_py = float(x @ lp.cost)
        rows.append(dict(ok=ok, status=j["status"], obj_py=obj_py, obj_jl=j["objective"],
                         rel_obj=abs(obj_py - j["objective"]) / max(1.0, abs(j["objective"])),
                         phys_py=float(x @ lp.phys_cost), phys_jl=j["phys_cost"]))
    df = pd.DataFrame(rows)
    return dict(system=tag, n=len(df), all_optimal=bool(df["ok"].all() and (df["status"] == "OPTIMAL").all()),
                max_rel_obj_diff=float(df["rel_obj"].max()),
                max_rel_phys_diff_alt_optima_possible=float((abs(df["phys_py"] - df["phys_jl"]) /
                                                   df["phys_jl"].abs().clip(lower=1)).max()))


if __name__ == "__main__":
    cfgA = json.loads((ROOT / "configs" / "expA.json").read_text())
    out = dict(msppy3=msppy3(), stage_A=stage_check(single_reservoir(cfgA["system"]), 200, 1),
               stage_B=stage_check(brazil_system(36), 200, 2))
    (ROOT / "results" / "crosscheck.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
