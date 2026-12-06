"""The RL feasibility layer: one stage dispatch LP, built once in HiGHS and re-solved with new right-hand sides.

    minimize   c' x  +  lam * sum_r (dp_r + dm_r)
    subject to water, energy and target rows of system.System (target row: v_out - dp + dm = u)

c' x is the physical stage cost (thermal, shortage, spill, transfer). The deviation |v_out - u| is linearized by
dp, dm >= 0. The reward the agent receives is -c' x (plus the terminal value at the end), never the lam term.
"""

from __future__ import annotations

import time

import highspy
import numpy as np

from .system import System


class StageLP:
    def __init__(self, sys: System, lam: float):
        self.sys, self.lam = sys, float(lam)
        W, B, U = sys.matrices()
        self.A = np.vstack([W, B, U])
        self.nw, self.nb = W.shape[0], B.shape[0]
        self.nrow, self.ncol = self.A.shape
        s = sys.slices
        cost = sys.cost_vector()
        cost[s["dp"]] = cost[s["dm"]] = self.lam
        self.cost = cost
        self.phys_cost = sys.cost_vector()
        lo, hi = sys.bounds(0)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("presolve", "off")
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = self.ncol, self.nrow
        lp.col_cost_ = cost
        lp.col_lower_, lp.col_upper_ = lo, np.where(np.isinf(hi), highspy.kHighsInf, hi)
        lp.row_lower_ = np.zeros(self.nrow)
        lp.row_upper_ = np.zeros(self.nrow)
        A = self.A
        starts, idx, val = [0], [], []
        for j in range(self.ncol):
            nz = np.nonzero(A[:, j])[0]
            idx.extend(nz.tolist())
            val.extend(A[nz, j].tolist())
            starts.append(len(idx))
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = np.asarray(starts, dtype=np.int32)
        lp.a_matrix_.index_ = np.asarray(idx, dtype=np.int32)
        lp.a_matrix_.value_ = np.asarray(val, dtype=float)
        h.passModel(lp)
        self.h = h
        self._cur_month = None
        self.rows = np.arange(self.nrow, dtype=np.int32)
        self.cols = np.arange(self.ncol, dtype=np.int32)
        self.n_solves, self.seconds, self.failures = 0, 0.0, 0

    def _set_month(self, t: int) -> None:
        m = self.sys.month(t)
        if m != self._cur_month:
            lo, hi = self.sys.bounds(t)
            self.h.changeColsBounds(self.ncol, self.cols, lo, np.where(np.isinf(hi), highspy.kHighsInf, hi))
            self._cur_month = m

    def solve(self, t: int, v_in: np.ndarray, inflow: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, bool]:
        """One stage. Returns (x, ok). t is the 0-based stage."""
        t0 = time.perf_counter()
        self._set_month(t)
        rhs = np.concatenate([v_in + inflow, self.sys.node_demand(t), u])
        self.h.changeRowsBounds(self.nrow, self.rows, rhs, rhs)
        self.h.run()
        ok = self.h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        if not ok:                                   # retry once from scratch before declaring a failure
            self.h.clearSolver()
            self.h.run()
            ok = self.h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        x = np.asarray(self.h.getSolution().col_value, dtype=float) if ok else np.full(self.ncol, np.nan)
        self.n_solves += 1
        self.failures += int(not ok)
        self.seconds += time.perf_counter() - t0
        return x, ok

    def solve_batch(self, t: int, v_in: np.ndarray, inflow: np.ndarray, u: np.ndarray):
        """v_in, inflow, u: [n, R]. Returns x [n, ncol], ok [n]."""
        n = v_in.shape[0]
        X = np.empty((n, self.ncol))
        ok = np.empty(n, dtype=bool)
        for j in range(n):
            X[j], ok[j] = self.solve(t, v_in[j], inflow[j], u[j])
        return X, ok
