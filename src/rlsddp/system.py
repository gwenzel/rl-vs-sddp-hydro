"""A generic multi-region energy-equivalent hydrothermal system and the column layout shared by every method.

Every policy (DP, SDDP, RL, rules) produces, at every stage, one vector x in the column layout below. The
evaluator recomputes costs, balances and bounds from x, so all methods are scored by the same code.

Columns (in order):
  v_out[r]      storage at the end of the stage (= v_{t+1}),           0 <= v_out <= v_max[r]
  h[r]          hydro generation,                                      0 <= h <= h_max[r]
  q[r]          spill,                                                 q >= 0, cost spill_cost
  g[k]          thermal plant k (region plant_region[k]),              lb_k <= g <= ub_k, cost c_k
  l[r, j]       unserved energy tier j in region r,                    0 <= l <= depth_j * d_r (inf if depth None)
  f[e]          directed transfer on edge e = (from, to),              0 <= f <= cap_e, cost c_e
  dp[r], dm[r]  positive/negative deviation from the RL storage target (only the RL stage LP prices them)

Rows: water balance per region  v_out + h + q = v_in + inflow
      energy balance per node     h + sum g + sum l + sum_in f - sum_out f = d   (regions; transshipment nodes: d = 0
                                                                               and no h/g/l)
      target row per region       v_out - dp + dm = u
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class System:
    name: str
    regions: tuple[str, ...]
    n_nodes: int                          # regions are nodes 0..R-1; nodes R..n_nodes-1 are transshipment nodes
    v_max: np.ndarray                     # [R]
    h_max: np.ndarray                     # [R]
    v0: np.ndarray                        # [R] initial storage
    spill_cost: float
    plant_region: np.ndarray              # [K] int
    plant_lb: np.ndarray                  # [K]
    plant_ub: np.ndarray                  # [K]
    plant_cost: np.ndarray                # [K]
    deficit_depth: tuple                  # [J] fraction of demand or None (unbounded)
    deficit_cost: np.ndarray              # [J]
    edges: tuple[tuple[int, int], ...]    # [E] (from node, to node)
    edge_cap: np.ndarray                  # [E]
    edge_cost: np.ndarray                 # [E]
    demand: np.ndarray                    # [12, R] demand by calendar month (energy per stage)
    c_terminal: np.ndarray                # [R] value of stored energy at the end of the horizon
    T: int
    month0: int = 0                       # calendar month (0 = January) of stage 1
    meta: dict = field(default_factory=dict, compare=False)

    # ------------------------------------------------------------------ layout
    @property
    def R(self) -> int:
        return len(self.regions)

    @property
    def K(self) -> int:
        return len(self.plant_cost)

    @property
    def J(self) -> int:
        return len(self.deficit_cost)

    @property
    def E(self) -> int:
        return len(self.edges)

    @property
    def slices(self) -> dict[str, slice]:
        R, K, J, E = self.R, self.K, self.J, self.E
        sizes = [("v", R), ("h", R), ("q", R), ("g", K), ("l", R * J), ("f", E), ("dp", R), ("dm", R)]
        out, k = {}, 0
        for n, s in sizes:
            out[n] = slice(k, k + s)
            k += s
        return out

    @property
    def ncol(self) -> int:
        return self.slices["dm"].stop

    @property
    def n_phys(self) -> int:
        """Number of physical (non-target) columns."""
        return self.slices["dp"].start

    def month(self, t: int) -> int:
        """Calendar month (0-11) of stage t (0-based stage index)."""
        return (self.month0 + t) % 12

    def demand_at(self, t: int) -> np.ndarray:
        return self.demand[self.month(t)]

    def cost_vector(self) -> np.ndarray:
        """Physical stage cost coefficients over all columns (dp, dm priced at 0)."""
        c = np.zeros(self.ncol)
        s = self.slices
        c[s["q"]] = self.spill_cost
        c[s["g"]] = self.plant_cost
        c[s["l"]] = np.tile(self.deficit_cost, self.R)          # l is ordered [r, j]
        c[s["f"]] = self.edge_cost
        return c

    def bounds(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        s, d = self.slices, self.demand_at(t)
        lo, hi = np.zeros(self.ncol), np.full(self.ncol, np.inf)
        hi[s["v"]] = self.v_max
        hi[s["h"]] = self.h_max
        lo[s["g"]], hi[s["g"]] = self.plant_lb, self.plant_ub
        lh = np.full((self.R, self.J), np.inf)
        for j, dep in enumerate(self.deficit_depth):
            if dep is not None:
                lh[:, j] = dep * d
        hi[s["l"]] = lh.ravel()
        hi[s["f"]] = self.edge_cap
        return lo, hi

    def matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dense (W [R, ncol], B [n_nodes, ncol], U [R, ncol]) for the water, energy and target rows."""
        R, s = self.R, self.slices
        W = np.zeros((R, self.ncol))
        B = np.zeros((self.n_nodes, self.ncol))
        U = np.zeros((R, self.ncol))
        for r in range(R):
            W[r, s["v"].start + r] = W[r, s["h"].start + r] = W[r, s["q"].start + r] = 1.0
            B[r, s["h"].start + r] = 1.0
            B[r, s["l"].start + r * self.J: s["l"].start + (r + 1) * self.J] = 1.0
            U[r, s["v"].start + r] = 1.0
            U[r, s["dp"].start + r] = -1.0
            U[r, s["dm"].start + r] = 1.0
        for k, r in enumerate(self.plant_region):
            B[r, s["g"].start + k] = 1.0
        for e, (a, b) in enumerate(self.edges):
            B[a, s["f"].start + e] -= 1.0
            B[b, s["f"].start + e] += 1.0
        return W, B, U

    def node_demand(self, t: int) -> np.ndarray:
        d = np.zeros(self.n_nodes)
        d[: self.R] = self.demand_at(t)
        return d

    def max_marginal_cost(self) -> float:
        return float(max(self.deficit_cost.max(), self.plant_cost.max(initial=0.0)))

    # ------------------------------------------------------------------ io
    def to_json(self) -> dict:
        return dict(
            name=self.name, regions=list(self.regions), n_nodes=self.n_nodes, v_max=self.v_max.tolist(),
            h_max=self.h_max.tolist(), v0=self.v0.tolist(), spill_cost=self.spill_cost,
            plant_region=self.plant_region.tolist(), plant_lb=self.plant_lb.tolist(),
            plant_ub=self.plant_ub.tolist(), plant_cost=self.plant_cost.tolist(),
            deficit_depth=list(self.deficit_depth), deficit_cost=self.deficit_cost.tolist(),
            edges=[list(e) for e in self.edges], edge_cap=self.edge_cap.tolist(), edge_cost=self.edge_cost.tolist(),
            demand=self.demand.tolist(), c_terminal=self.c_terminal.tolist(), T=self.T, month0=self.month0,
            meta=self.meta,
        )

    @staticmethod
    def from_json(d: dict) -> "System":
        a = lambda k, dt=float: np.asarray(d[k], dtype=dt)  # noqa: E731
        return System(
            name=d["name"], regions=tuple(d["regions"]), n_nodes=int(d["n_nodes"]), v_max=a("v_max"),
            h_max=a("h_max"), v0=a("v0"), spill_cost=float(d["spill_cost"]), plant_region=a("plant_region", int),
            plant_lb=a("plant_lb"), plant_ub=a("plant_ub"), plant_cost=a("plant_cost"),
            deficit_depth=tuple(None if x is None else float(x) for x in d["deficit_depth"]),
            deficit_cost=a("deficit_cost"), edges=tuple(tuple(int(v) for v in e) for e in d["edges"]),
            edge_cap=a("edge_cap"), edge_cost=a("edge_cost"), demand=a("demand").reshape(12, -1),
            c_terminal=a("c_terminal"), T=int(d["T"]), month0=int(d.get("month0", 0)), meta=d.get("meta", {}),
        )

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @staticmethod
    def load(path: Path) -> "System":
        return System.from_json(json.loads(Path(path).read_text()))


def single_reservoir(cfg: dict) -> System:
    """Experiment A: one reservoir, one thermal unit, one unbounded shortage tier, no transfers."""
    d = np.full((12, 1), float(cfg["demand"]))
    if cfg.get("season"):
        d = d * np.asarray(cfg["season"], dtype=float)[:, None]
    return System(
        name="A_single", regions=("R",), n_nodes=1, v_max=np.array([cfg["V_max"]], float),
        h_max=np.array([cfg["H_max"]], float), v0=np.array([cfg["v1"]], float), spill_cost=float(cfg["spill_cost"]),
        plant_region=np.array([0]), plant_lb=np.array([0.0]), plant_ub=np.array([cfg["G_max"]], float),
        plant_cost=np.array([cfg["c_g"]], float), deficit_depth=(None,), deficit_cost=np.array([cfg["c_l"]], float),
        edges=(), edge_cap=np.zeros(0), edge_cost=np.zeros(0), demand=d,
        c_terminal=np.array([cfg["c_terminal"]], float), T=int(cfg["T"]), month0=0,
        meta=dict(units="arbitrary energy-equivalent units; cost in model cost units", synthetic=True),
    )
