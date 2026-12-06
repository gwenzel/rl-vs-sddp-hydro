# Failures, fixes and deviations (chronological, 2026-11-25)

1. **SDDP simulation recorder type (A, first SDDP run).** `SDDP.simulate` rejected `Dict(:x => f)` (needs
   `Dict{Symbol, Function}`). Training had finished; no results were produced. Fixed in `julia/sddp_hydro.jl`, rerun.
2. **MSPPy 3-stage check via the deterministic equivalent timed out** (600 s build limit while the machine was loaded;
   an earlier run on an idle machine took 22 s). Replaced by SDDP.jl's converged lower bound after 500 iterations (the 3-stage
   problem has finitely many scenarios, so the bound converges to the optimum): 782,309.06 vs MSPPy 782,309.19
   (relative error 1.7e-7). `results/crosscheck.json`.
3. **`termination_status` name clash** between SDDP and JuMP in the Julia stage cross-check; qualified as `JuMP.`.
4. **Empirical CVaR off by one path** (`ceil(0.05 * n)` evaluated to `n/20 + 1` through floating point, e.g. 101 of
   2000). Fixed in `src/rlsddp/evaluate.py` with a tolerance; `collect` recomputes every summary from the per-path
   parquet files, so no reported number uses the old value.
5. **SDDP numerical failure on Experiment B** (all four runs): HiGHS returned OPTIMAL with a primal-infeasible point
   at node (33, dry) after a "bounds range contains large coefficients" warning. The first formulation used the raw
   terminal term -c'v_{T+1} with lower bound -c'V_max = -6.8e7. Fix: the equivalent nonnegative term
   c'(V_max - v_{T+1}), lower bound 0, and the constant c'V_max subtracted from every reported bound and objective.
   Experiment A SDDP was rerun with the same code so both experiments use one formulation.
   **This did not fix B**: the rerun failed the same way at stages 33-34. Diagnosis: poor scaling (storage up to
   2e5 MWmonth, deficit costs up to 5,846, objective ~1e8). Second fix: inside Julia only, energy is expressed in
   GWmonth (x 1e-3) and the objective in millions (x 1e-6), so cost coefficients become c x 1e-3; all outputs are
   converted back (`energy_scale`, `objective_scale` in `configs/expB.json`). A 400-iteration test and the full
   1,500-iteration runs then completed. Experiment A uses scale 1.
8. **SDDP dispatch round-off on Experiment B after 1,500 iterations.** With many cuts per node, HiGHS reported
   OPTIMAL for subproblems whose unscaled solutions violated balances: median residual 6e-5 MWmonth, but 100-200
   of 1,000 test paths above 1e-3 and 1-14 per run above 1 MWmonth (worst 78 MWmonth, 0.17% of SE demand). At 500
   iterations the worst residual was 0.006; tighter HiGHS tolerances (1e-9) did not change this and presolve off
   failed outright. Fix used for every reported SDDP number (A and B): SDDP's storage decisions are kept and each
   stage is re-dispatched by the common Python stage LP with tracking weight 1.5 x the largest marginal cost (exact
   tracking). On a 500-iteration test this changed mean cost by 1e-10 relative and storage by < 1e-4 MWmonth. The raw
   residuals, raw mean cost and the change are stored in `results/<exp>/<p>/sddp_<mode>_log.json` under `repair`.
6. **Compute contention.** During all runs an unrelated job (10 Julia threads) shared the
   10-core machine. Wall-clock times are therefore inflated
   and are reported as measured, not as clean benchmarks.
7. **Reduced tuning grid for Experiment B.** To bound wall time, B tunes only lambda (2 values) with the learning rate
   fixed at 3e-4; A tunes lambda x learning rate (4 configurations). In both experiments the RL-informed and
   RL-restricted variants receive identical grids, steps and seeds.
9. **Tabular Q-learning added after the main runs (2026-11-26).** Two choices were made with knowledge of results:
   (a) the 10M-episode budget was set after a pilot at p = 0.85 / 0.95 that looked at exact policy values (informed
   within 0.1-0.4% of DP by 3M episodes); (b) a Monte Carlo control variant (every-visit, same exploration and step
   sizes), tried as a diagnostic for the restricted learner's non-Markov state, did not converge even at p = 0.5
   (8-10% above DP after 3M episodes, where Q-learning reaches 0.02-0.04%), so it could not separate bootstrapping
   bias from slow MC control and was dropped; it is not reported. Configs (omega, eps0) were chosen on validation
   only, as for SAC.
10. **Restricted Q-learning does not converge to a good policy at high persistence.** At p = 0.85 / 0.95 it stalls
   1.6% / 11.7% above DP after 240M months and at p = 0.95 gets worse after about 7M months, while the exact
   DP-independent policy (also z-blind and memoryless) is within 0.25% / 0.29%. Reported as a finding, not fixed:
   it is the known failure of TD learning on aliased observations.
11. **Experiment C added after A and B (2026-11-29), chosen with knowledge of a pilot.** The question was when RL could
   beat SDDP. A scratch pilot tried three nonconvexities on A: a head effect (kept), a fixed cost below a storage
   threshold (tuned SDDP lost at most 0.6%) and a fixed charge for rationing (at most 0.05% once the charge is in the
   monthly problem). The head strengths (a up to 0.4, strong and synthetic) were picked to span the crossover seen in the
   pilot. Only SAC-informed was run; no nonconvex SDDP (SDDiP, Lagrangian cuts) was run.
12. **Pilot SAC action layer.** The pilot's SAC used only a weak tracking weight and was 22% above DP at a = 0.4. The best
   possible policy through that no-shedding layer is itself 20-21% above DP, so the cause was the layer, not training.
   C tunes lambda in {5, 30} as A does; lambda = 30 is chosen for every a >= 0.3 (and at a = 0.2, p = 0.95).
13. **C: grid decisions.** The first C DP and SDDP policies used grid decisions and were about 0.5% worse than with
   continuous ones, which favored SAC. Decisions are now continuous (grid nodes plus cost kinks), and the DP value
   changes by < 0.006% from step 0.1 to 0.05.
14. **C: SDDP cut files misread (found and fixed 2026-11-29, before any C number was reported).** SDDP.jl writes the height
   of each cut at its sampled state in the field "intercept"; `julia/sddp_head.jl` used it as the intercept at v = 0.
   Lower bounds were right, so the bound test passed, but every SDDP policy in C was too weak (SDDP gaps up to 6 points
   too high, in SAC's favor; e.g. SDDP-head at p = 0.85, a = 0.4 went from 4.1% to 1.9%). The a = 0 control exposed it:
   0.42% above DP instead of A's 0.01%. Added two tests of the cuts themselves, which fail on the old files. All SDDP
   models were retrained and scored again. SAC and DP do not use cuts and did not change. Experiments A and B simulate
   inside SDDP.jl and never read cut files.
15. **C: the first explanation was wrong.** A draft credited 80-99% of the recovered gap to using the true efficiency in
   the month's LP. With the cuts held fixed (`results/C/decomposition.csv`) that step removes about half (47-58% for
   a >= 0.2); the rest comes from better cuts. The report uses the decomposition.
16. **Logged SAC wall times inflated (quantified 2026-12-04).** The logged SAC runs shared the machine with an unrelated
   10-thread job. Re-training seed 1 of the selected configuration (A p = 0.85 and B fitted) reproduced the logged
   validation cost exactly in 380 s instead of 851 s (A) and 354 s instead of 1,386 s (B). The convergence comparison
   (`scripts/convergence.py`, report Appendix B) multiplied every logged SAC time by these factors (0.45, 0.26)
   until item 24 replaced them. That
   assumes a uniform slowdown; seeds differ by at most 3.2% within a case, but B's two persistence levels differ by 14%.
   Tables of logged times (compute table) are unchanged. Superseded for the convergence comparison by 24.
17. **Convergence comparison, B reference.** B's 300 validation paths average below SDDP's lower bound (87.3M against
   90.2M at the fitted persistence): the bound is an expected cost and the sample is noisy. Gaps against the bound were
   negative, so B's curves use a path-matched reference, SDDP-informed's final policy on the same paths. The SDDP
   checkpoint runs were trained in chunks; their final bounds match the report's runs within 0.01%.
18. **Experiment D pilot: a level-dependent irrigation rule is easy for convex SDDP (2026-12-05).** D adds to A a
   Laja/Maule-style rule: in the 6 irrigation-season months of each year, ending a month below storage Y = 3 costs a
   fixed compensation K (6, 12, 24; `configs/expD.json`, `src/rlsddp/irrig.py`). The step sits on the decision, so it
   cannot be fixed at decision time as the head effect of C could. Before any SDDP.jl or SAC run we compared the exact
   DP of the true model with exact DPs of the convex models SDDP would train on (`scripts/run_d.py pilot`,
   `results/D/pilot.csv`; in C, SDDP.jl matched such DPs within 0.08%). Ignoring the rule costs 1.4-21.5%, but the LP
   relaxation K max(0, 1 - v'/Y), scaled by s chosen on validation, is within 0.07% of the optimum in all six cases,
   with its own stage cost or with the exact rule in the month's problem. The optimal policy almost never pays the
   penalty (0.2-3.8 cost units over 24 months): it keeps storage above Y in season, which a steep linear penalty
   reproduces. SAC's own estimation error in A is already 1.6-4.0%, so D cannot show an RL advantage at these settings.
   SDDP.jl and SAC were not run for D.
19. **Experiment E pilot: a chance constraint on storage is easy for convex SDDP (2026-12-05).** E adds to A a joint
   chance constraint: P(storage ends some month of the 24 below Y = 3) <= eps, eps = 5% and 10%, fixed before any run
   (`configs/expE.json`, `src/rlsddp/chance.py`). The exact optimum is a constrained MDP: a violation flag in the state,
   a Lagrangian DP per multiplier, and a mixture of two of its policies (`scripts/run_e.py pilot`, `results/E/`).
   Knobs were chosen on a separate 5,000-path tuning set and scored on A's test set. Unconstrained, A's optimal policy
   violates on 76-82% of test paths. Keeping storage at or above Y on every path (risk 0) costs only 0.7-1.5% more
   than the optimum, so that is the most any method can gain from the risk allowance. A tuned penalty s max(0, Y - v'),
   randomized over two of its policies as the optimum is, is within 0.11-0.27% (standard errors about 0.06%); a flag
   switch or a one-month MIP adds little (0.10-0.13% for the MIP). Without randomization the penalty cannot aim at
   eps: risk jumps from 19-30% to 0 when s passes the shortage cost (20), so its best deterministic policy is the
   risk-0 one; the best deterministic Lagrangian policy found is 0.3-1.2% above the optimum, about 0.4 points better.
   That is below SAC's own error in A (1.6-4.0%), so SDDP.jl and SAC were not run for E. Brazil's actual criterion is
   on deficit risk; in A's system no policy gets the 24-month deficit risk below 53% (p = 0.85) or 59% (p = 0.95), so
   that version is infeasible at any eps of interest.
   **Follow-up: required release (same day).** To test whether E failed only because storage is fully controllable in
   A, the pilot was rerun with a required monthly release rmin (environmental flow or downstream rights): 0.5 and 1.0,
   25% and 50% of the mean inflow, levels fixed before running them. Storage can then fall below Y against the
   operator's will. With rmin = 1.0 no policy gets the risk below 5.6% (p = 0.85) or 11.9% (p = 0.95), so only eps = 10%
   at p = 0.85 is feasible there: five cases in all. The gap opens: never letting storage fall below Y (as far as the
   water allows) is now 2.3-9.9% above the optimum, and the plain penalty is 0.5-1.7% above it (0.6-1.8% as a single
   policy). But the corrections that are free at decision time absorb most of it: switching to A's values after a
   violation gives 0.2-0.8% (0.3-1.5% single), and the one-month MIP gives 0.1-0.7% (0.3-1.0% single). The best single
   Lagrangian policy is within 0.1% of the optimum, so randomization no longer matters. All of this is still below
   SAC's error in A (1.6-4.0%), so SDDP.jl and SAC were again not run. The MIP family's grid (s <= 32, mu <= 120) did
   not reach the rmin cases' risk levels or multipliers (up to 262) at first and was widened (s <= 256, mu <= 1000);
   the other families were unchanged.
20. **B's SDDP bound reference had not converged (2026-12-05).** Batch Learning SDDP (Ávila et al., 2024; full-batch
   experience replay of stored trial points, `julia/bl_sddp.jl`, `scripts/bl_sddp.py`) ends every B run with a valid
   lower bound 0.3-0.4% above SDDP.jl's final 1,500-iteration bound, which `scripts/convergence.py` used as B's
   bound reference. Against the best bound found, SDDP's bound reaches 1% after 538-784 iterations (119-160 s), not
   the 300-500 the convergence section implies. BL-SDDP reaches 1% 1.7-3x sooner (paper's spacing), but its policy
   is not consistently better on the clock (faster in pfit, slower in p050), and in A the policy is within 1% before
   any replay happens. `results/bl_sddp/summary.md`.
21. **Experiment F pilot: hidden drought persistence is worth almost nothing in a single reservoir (2026-12-05).** F
   asked whether SAC could win where SDDP's inflow model is wrong rather than where its costs are nonconvex: a
   dry/normal regime that no method observes (persistence 0.90-0.98, overlapping gamma inflows, optional floods that
   say nothing about the regime), one reservoir with 30 units of storage and 48 months, 24 months of history.
   `configs/expF.json` was fixed before any run (18 cases); `src/rlsddp/hidden.py`, `scripts/run_f.py`,
   `tests/test_hidden.py`. The pilot compares the exact hidden-regime optimum (Bayes filter DP) with exact DPs of
   the inflow models SDDP would train on, each fitted to the same simulated training paths and deployed on the true
   process. The fitted model chosen on validation is 0.00-0.36% above the optimum (gate 5%), and knowing the regime
   exactly is worth at most 0.14%, although a myopic policy is 25-29% worse and the optimal policy empties the
   reservoir on 37-47% of paths. Storage carries the information: with a two-tier cost the optimal rule is close
   to a storage threshold. Linear PAR models do lose more as the regime is hidden and floods are added (up to 0.82%),
   but an empirical Markov(1) or an EWMA lattice stays within 0.36%. SDDP.jl and SAC were not run. Doubling the belief
   and EWMA grids changed no decision (`results/F/gridcheck.csv`). `results/F/summary.md`.
22. **C at longer horizons and with the head on average storage: SDDP's gap grows only slowly (2026-12-05).** Pilot
   with exact DPs only (`src/rlsddp/headx.py`, `scripts/run_c_long.py`, `configs/expC_long.json`,
   `results/C_long/pilot.csv`): horizons 24, 60 and 120 months; efficiency on start-of-month storage (C) or on the
   month's average storage, where the month's own problem is nonconvex; a = 0.2 and 0.4; persistence 0.85 and 0.95; new
   val/test sets per horizon; convex models picked on validation. At T = 24 with start-of-month head the stand-ins
   reproduce C (SDDP with the actual head 2.1% and 4.6% at a = 0.4, against 1.9% and 4.8% in C). SDDP's gap grows with
   the horizon mainly at high persistence: with the actual head in the month's LP, 4.6 -> 5.6 -> 6.1% at a = 0.4,
   p = 0.95, and 2.1 -> 2.5% at p = 0.85 (a = 0.2: at most 1.3%). With the head on average storage, an LP correction at
   start-of-month efficiency leaves 3.0% (p = 0.85) and 4.6-5.9% (p = 0.95) at a = 0.4; solving the month's
   one-dimensional nonconvex problem exactly brings this to 1.1% and 3.4-4.8%. SAC was 6.2% and 7.0% above the optimum at
   a = 0.4, T = 24, and its error is likely to grow with the horizon (B, 36 months: 11-22% behind SDDP), so these margins
   do not suggest an RL win; SAC was not run. Caveats: in three average-head cases the chosen envelope scale is the grid's
   upper end (1.0); the stand-ins are DPs of the convex models, not SDDP.jl runs (validated only at T = 24 in C).
23. **Two other SAC action designs: a water-value action on A ties the storage target, a correction on SDDP in C makes
   SDDP worse (2026-12-05).** (The code and results of this experiment are not part of this repository.) Design fixed before the runs, same SAC hyperparameters,
   80k steps, lr tuned on one seed, 5 final seeds, best validation checkpoint, C's 2,000 test paths.
   (a) *Water value on A* (a = 0, p = 0.85 / 0.95). Instead of a storage target, the actor sets the marginal value of
   stored water and the month's LP minimizes cost minus that value: one slope (wv1, the form of a one-cut future cost)
   or a two-piece convex value with a kink the actor places (wv2, which contains the target layer). wv1 is 1.58% /
   1.48% above the optimum (seeds 1.0-2.0% / 1.3-1.6%), against 1.65% / 3.98% for the storage-target SAC of C, so it
   halves the error at p = 0.95; wv2 is 1.78% / 2.81%. SDDP with the same information is 0.02% / 0.00%, and every
   paired CI against it is above zero (wv1: [1.49, 1.65] and [1.37, 1.59] points). At p = 0.95 three of the five
   wv1 seeds keep their first checkpoint (5,000 steps): one slope gets close fast and training does not improve it.
   The action changes how fast SAC gets there, not who wins.
   (b) *Correction on SDDP in C* (a = 0, 0.2, 0.4). The actor sees SDDP's decision (convex cuts, true efficiency in the
   month's LP) and shifts its storage target by up to delta in {1, 3} units (capacity 10), tracked exactly; zero
   correction is SDDP. The learned correction is worse than none in all six cases: 2.96-5.92% above the optimum
   against SDDP's 0.00-4.77%, paired difference 1.1-5.7 points with no CI reaching zero. Against the
   storage-target SAC it wins at p = 0.95 (by 1.0-3.4 points), ties at a = 0.4, p = 0.85 and loses at p = 0.85,
   a <= 0.2; at a = 0.4, p = 0.95 its CVaR95 is lower than SDDP's (743 vs 761). On validation, SDDP's own cost was beaten by only two seeds,
   both at a = 0.4, p = 0.95, by 0.2-1.7 units. Likely cause: the critic starts from scratch, so the first updates push the
   actor off zero, and even the untrained actor's small corrections (mean |d| 0.05-0.08) cost 1.4-2.2% on validation at a = 0
   (two seeds). In 16 of the 30 final runs the best checkpoint is the first one (5,000 steps): training then only made
   it worse (all five seeds at p = 0.95, a = 0).
   Zero-initializing the last layer or keeping SDDP as a checkpoint candidate would return SDDP by construction; we
   did not tune further, because that would not be an RL gain.
24. **Convergence clock redone; SAC's "late start" was a logging artifact (2026-12-06).** In the convergence figure SAC
   started at 11-15 s (A) while SDDP started at 0.07 s. Two causes, neither about learning: SAC was first scored at its
   first logged validation (step 5,000 in A, 10,000 in B), and SDDP's time left out Julia's compile. Fixes:
   (a) `scripts/convergence.py sac-early` reruns each case's first 5,000 / 10,000 steps (5 seeds, selected
   configuration) and scores at steps 500 ... 4,000 / 7,500; all 30 runs reproduce the first logged validation cost
   exactly, and their times are scaled so that point keeps its re-timed time. SAC at step 500, before any gradient
   step (`learning_starts` = 2,000), is already 5-8% above the DP optimum in A (the untrained actor's mid-range target
   plus the stage LP), but 1,300-1,500% above in B. (b) The figures now place SDDP at training time plus its compile
   (dotted: without it). (c) Both clocks were inflated: re-running alone on 2026-12-06, SAC took 182 s instead of 380 s
   (A, the 2026-12-04 re-timing) and 286 s instead of 354 s (B); SDDP's checkpoint runs, originally six at once, took
   9.6-10.1 s instead of 18.7-19.4 s (A) and 212-219 s instead of 389-397 s (B), with bit-identical bounds, and Julia
   compiled in 3.9-4.1 s instead of 8.8-9.2 s. All SDDP runs were re-timed one at a time and SAC's factors are now 0.214
   (A) and 0.207 (B). The 2026-12-04 numbers are kept (`results/convergence/sac_timing_rerun_*_2026-12-04.json`).
   Result: SDDP reaches SAC's end-of-budget quality 19-49 times sooner counting the compile (was 12-42). The report now
   carries this comparison in Appendix B (Fig. 12, Table 9) and the new ratio in the discussion.
