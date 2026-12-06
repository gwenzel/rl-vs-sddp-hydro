# BL-SDDP vs SDDP.jl in Experiments A and B (2026-12-05)

Question: is Batch Learning SDDP (Ávila, Papavasiliou and Löhndorf, IEEE TPWRS 39(1), 2024) faster than plain
SDDP on our convex experiments?

## Setup

- `julia/bl_sddp.jl`: the paper's Algorithm 3 with full-batch replay (their "F"). Each forward trajectory is stored;
  at replay, for t = T-1, ..., 1, a cut is added at every stored trial point, using SDDP.jl 1.15.0's own
  `solve_all_children` / `refine_bellman_function` (and its cut sharing across the regimes of a stage).
- Same model, inputs (SDDP-informed), checkpoints, validation paths and evaluator as `scripts/convergence.py`.
- Variants: plain SDDP.jl; replay every 100 iterations (the paper's spacing: 5 iterations x 20 forward samples);
  every 20; doubling (after 10, 20, 40, ... iterations; our variant).
- 3 seeds each; single-threaded; 6 runs at a time; Julia compilation excluded; training budget 20 s (A), 400 s (B).
- Check: plain SDDP seed 1 reproduces the stored convergence runs exactly (87 checkpoints, bound and validation cost).
- Check: in A no BL bound exceeds the DP optimum (largest: 1.6e-12 % above, round-off), so replayed cuts are valid.
- References: A, the DP optimum (bound) and DP-informed on the validation paths (policy). B has no DP: the best
  lower bound and lowest validation cost found by any run here (see "B reference" below).

Tables: `time_to_gap.csv` (median over 3 seeds of the first time each seed reaches the gap; blank if not all seeds
do), `runs.csv` (checkpoints), `bound_trace.csv` (bound per iteration). Figure: `figures/bl_sddp.pdf`.

## Results (median seconds of training)

**Lower bound, time to reach within x% of the reference**

| case | gap | SDDP | BL every 100 | BL every 20 | BL doubling |
|---|---|---|---|---|---|
| A (4 cases) | 1% | 0.8-4.0 | 0.8-4.0 | 0.8-2.1 | 0.8-2.6 |
| A (4 cases) | 0.1% | 6.4-10.2 | 9.3-10.0 | 4.6-5.3 | 3.9-5.8 |
| A (4 cases) | 0.01% | 15.3-15.6 (2 of 4 cases) | 9.3-10.0 | 11.0-13.4 (2 of 4) | 8.2-12.1 |
| B pfit | 1% | 160 | 96 | 114 | 100 |
| B pfit | 0.5% | 317 | 96 | n/r | 239 |
| B p050 | 1% | 119 | 39 | 70 | 88 |
| B p050 | 0.5% | 278 | 115 | 218 | 204 |

At the end of the budget, SDDP's bound is 0.42% (pfit) and 0.36% (p050) below the best bound; BL every 100 is
0.11% and 0.08% below at the same 400 s.

**Policy (validation cost), time to reach within x% of the reference**

| case | gap | SDDP | BL every 100 | BL every 20 | BL doubling |
|---|---|---|---|---|---|
| A (4 cases) | 1% | 0.24-0.50 | 0.27-0.45 | 0.25-0.48 | 0.22-0.51 |
| A (4 cases) | 0.1% | 0.82-1.52 | 0.82-1.47 | 0.83-2.42 | 0.93-1.57 |
| B pfit | 1% | 151 | 55 | 253 | 111 |
| B pfit | 0.5% | 218 | 122 | n/r | 293 |
| B p050 | 1% | 62 | 64 | 221 | 117 |
| B p050 | 0.5% | 109 | 145 | 223 | 266 |

Final policy gaps at the 400 s budget: B pfit SDDP 0.12%, BL every 100 0.15%; B p050 SDDP 0.02%, BL every 100 0.20%.
Replay takes 51-87% of BL's training time.

## Reading

- **Bound: yes, faster.** With the paper's spacing, BL-SDDP reaches a 1% bound gap in B 1.7-3x sooner and a 0.5%
  gap 2.4-3.3x sooner, and it ends the budget with a bound 0.3% tighter. In A it reaches 0.1% about 2x sooner
  (every 20 or doubling). This matches the paper's claim, which is about the bound (optimality gap).
- **Policy: no consistent gain.** In A the policy is within 1% after 2-7 iterations, before any replay happens, so
  BL cannot help. In B the paper's spacing is faster in pfit (1%: 55 s vs 151 s) and slower in p050 (0.5%: 145 s vs
  109 s), and frequent replay (every 20) is slower in both because it spends 86% of its time replaying and runs only
  241 forward passes. A tighter bound here does not translate into a better policy within the budget.
- **Schedule matters.** Every 20 is too frequent (quadratic replay cost); every 100 is best for B's bound; doubling
  is best for A's bound and the tightest bound in B, but needs 570-650 s.

## B reference

convergence.py measured B's bound against SDDP's own final (1,500-iteration) bound. Every BL variant ends above that
bound (by 0.3-0.4%), and a BL bound is still a valid lower bound, so SDDP had not converged: against the best bound
found here, SDDP's bound reaches 1% only after 538-784 iterations (119-160 s), not 300-500. Fixed the same day:
`scripts/convergence.py` now uses the best lower bound found here as B's bound reference (`results/convergence/`
and `figures/convergence.pdf` regenerated; only B's bound gaps changed), `report/results_time.tex` says the bound is
slower than the policy and summarizes BL-SDDP, and `report/results_B.tex` states the 0.3-0.4% bound gap.

## Limits

- Serial only. The paper's other claim, better parallel efficiency, is not tested.
- Policy checkpoints are coarse (B: 50, 100, 200, 300, 500, ... iterations), so policy times are step values.
- 3 seeds; B's references are the best found, not a proven optimum.
- Our model is small (T = 24 or 36, 2 regimes, 3-5 inflow points); the paper's cases have 120 stages and 100
  realizations per stage, where SDDP struggles more.
