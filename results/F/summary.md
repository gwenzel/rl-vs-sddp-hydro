# Experiment F pilot: hidden drought persistence (2026-12-05)

Config `configs/expF.json` (fixed before any run), code `src/rlsddp/hidden.py`, `scripts/run_f.py`, tests
`tests/test_hidden.py` (14). One reservoir with A's plant data, V_max = 30, T = 48, 24 months of observed history.
The dry/normal regime (means 1 and 3, persistence 0.90/0.95/0.98) is never observed; monthly inflows are discretized
gamma laws with common sd 0.75/1.25/2.0, with or without a regime-independent flood (prob 0.05, size 6). 18 cases.

Gaps are % of mean total test cost (5,000 paths) above the hidden-regime optimum (Bayes-filter DP); paired standard
errors are 0.003-0.06%. Fitted models are fitted to 2,000 simulated training paths; the EWMA weight and the family
"as practiced" are chosen on 1,000 validation paths. The DP of each fitted model stands in for converged SDDP.

| | range over the 18 cases |
|---|---|
| Regime observed (bound) | -0.14% to 0.00% |
| Right structure: regime cuts + filter (QMDP) | -0.00% to +0.01% |
| Stagewise independent | +0.08% to +1.07% |
| PAR(1) / PAR(2) | +0.09% to +0.82% / +0.06% to +0.58% |
| PAR on (i, EWMA) / lattice on EWMA | +0.06% to +0.52% / +0.00% to +0.46% |
| Empirical Markov(1) | +0.00% to +0.36% |
| **Model chosen on validation ("as practiced")** | **+0.00% to +0.36%** |

Gate (>= 5%): fails in all 18 cases. SDDP.jl and SAC were not run.

Diagnosis: the stakes are real but do not depend on the regime. A myopic policy is 25-29% above the optimum, the
optimal policy empties the reservoir on 37-47% of test paths, and the median longest drought is 18-21 months (cases 9
and 17). But storage itself carries almost all the information a policy needs: with a two-tier cost (water is worth
c_g = 3 or c_l = 20), the optimal rule is close to a storage threshold, and knowing the regime exactly is worth at most
0.14%. Hiding the regime more (larger sd) or adding floods widens the gaps of the LINEAR models (PAR) as expected, but
an empirical Markov(1) or an EWMA lattice, both standard SDDP inflow models, stays within 0.36%.

Grid check (`gridcheck.csv`): belief grid 201 -> 401 and EWMA grid 41 -> 81 on cases 8 and 17 change no belief, QMDP,
informed or fixed-family decision, and the EWMA lattice's cost by at most 0.001%.
