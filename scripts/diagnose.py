"""Diagnostic for Experiment A (results/A/diagnostics.csv): how each policy's end-of-stage storage and shortage
depend on the observed regime and inflow, from saved trajectories only."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rlsddp.process import load_scenarios

def traj(d, name):
    if name.startswith("RL-"):
        ts = [np.load(d / "traj" / f"{name}_seed{s}.npz") for s in range(1, 6)]
        return {k: np.mean([t[k] for t in ts], axis=0) for k in ("storage_r", "unserved", "thermal")}
    return dict(np.load(d / "traj" / f"{name}.npz"))

rows = []
for p in ("p050", "p070", "p085", "p095"):
    d = ROOT / "results" / "A" / p
    sc = load_scenarios(d / "scenarios" / "test.npz")
    z, i = sc["z"], sc["inflow"][..., 0]
    for m in ("DP-informed", "DP-belief", "SDDP-independent", "RL-informed", "RL-restricted"):
        tr = traj(d, m)
        vout = tr["storage_r"][:, 1:, 0]
        for zz, zn in ((0, "dry"), (1, "normal")):
            for ival in (2.0,):
                sel = (z == zz) & (i == ival)
                sel[:, -1] = False                        # exclude the last stage (terminal-value effects)
                rows.append(dict(p=p, method=m, regime=zn, inflow=ival, n=int(sel.sum()),
                                 mean_v_next=float(vout[sel].mean()), mean_unserved=float(tr["unserved"][sel].mean())))
            sel = (z == zz)
            sel[:, -1] = False
            rows.append(dict(p=p, method=m, regime=zn, inflow="all", n=int(sel.sum()),
                             mean_v_next=float(vout[sel].mean()), mean_unserved=float(tr["unserved"][sel].mean())))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results" / "A" / "diagnostics.csv", index=False)
pd.set_option("display.width", 200)
print(df[df.inflow.astype(str) == "2.0"].pivot_table(index=["p", "regime"], columns="method", values="mean_v_next").round(2))
print(df[df.inflow.astype(str) == "all"].pivot_table(index=["p", "regime"], columns="method", values="mean_v_next").round(2))
