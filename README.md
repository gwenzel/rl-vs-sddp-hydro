# Does a persistent-drought signal help? RL versus SDDP for hydrothermal scheduling

Code, data and results behind the MIT 6.7920 (Reinforcement Learning, Fall 2026) final project presentation.
The full write-up is [`report/report.pdf`](report/report.pdf) (22 pages: main body, then appendices on setup,
additional results including convergence in training time, SAC, and reproducibility).

**Question.** Dry years come in runs. Can a reinforcement-learning policy learn when to save reservoir water during
persistent dry spells as well as stochastic dual dynamic programming (SDDP), when both see the same information?

**Methods.** Every month the operator picks next month's storage. Two variants of each method: *informed* (sees the
dry/normal regime z, a two-state Markov chain with persistence p = P(stay)) and *restricted / independent* (does not).

- **SDDP** (SDDP.jl): cuts on the cost-to-go, conditioned on the regime.
- **SAC** (Stable-Baselines3): the actor proposes a storage target; a stage linear program (HiGHS) makes it feasible.
- **Exact DP** on a fine grid as the reference where it is tractable (A, C), plus a belief DP, a greedy rule and a
  tuned rule curve.
- All methods are scored by one evaluator on the same held-out inflow paths: mean total cost, CVaR95, unserved energy.

## Main findings

| | Result |
|---|---|
| **A**, synthetic single reservoir, p = 0.5 ... 0.95 | SDDP with the signal matches exact DP. SAC with it is 1.0-4.0% above the optimum. The signal is worth at most 0.3%, because inflows already reveal the regime. |
| **B**, four-subsystem Brazilian data, our fitted regime model (p = 0.961) | The signal is worth 11.5% to SDDP. SAC ends 21.7% above SDDP (10.9% at p = 0.5). |
| **Time**, A and B | SDDP reaches SAC's final quality 19-49 times sooner, counting Julia's ~4 s compile. SAC starts fair (5-8% above the optimum in A before any training) but then improves slowly. |
| **Tabular Q** on A | With 240M months the informed table reaches the optimum (within 0.13%); at SAC's 80k months both tables are 21-33% above it. The gap comes from the learner, not the problem. |
| **SAC temperature** on A | Fixing the entropy coefficient anywhere from 0 to 0.3 moves SAC less than the spread across seeds. |
| **C**, A plus a nonconvex head effect (efficiency 1 - a empty to 1 + a full) | At a = 0.4, SAC is 6.2% / 7.0% above the optimum (p = 0.85 / 0.95). SDDP with a tuned constant efficiency is 16% / 20% above, but SDDP that uses the actual efficiency each month is 1.9% / 4.8% above. |
| **Pilots** D (irrigation rule), E (chance constraint), F (hidden regime), C at longer horizons | Exact DP showed a cheap convex fix to SDDP within 0.07-0.36% of the optimum, below SAC's own error, so SAC was not run. C at T = 24 ... 120 months: SDDP with the actual head drifts from 4.6% to 6.1% above the optimum. |

**Takeaway.** SDDP is hard to beat on its own ground. RL's opening is where SDDP's structure breaks (nonconvex
physics, simulator-only dynamics), but in every case we built, a simple fix to SDDP still won on mean cost.

Scope: risk-neutral monthly scheduling with an observed two-state regime. B uses our own regime inflow model, not
the official Brazilian planning model. RL budgets are small (80k-120k environment steps). C is one synthetic reservoir.

## Slide figures and where they come from

The slide figures are not committed. These scripts rebuild them into `figures/slides/` from the saved summaries in
`results/` (no training needed):

| Slide | Figure | Script |
|---|---|---|
| Lightning talk 1: dry years come in runs | `lt_drought` | `scripts/slide_lightning.py` |
| Lightning talk 2: main result and the race in time | `lt_result`, `slide_main` | `scripts/slide_lightning.py`, `scripts/slides.py` |
| Motivation, energy inflows in Chile and Brazil | `slide_inflow_both` (and the per-country versions) | `scripts/slide_motivation.py` |
| Core idea: SDDP cuts vs a SAC critic | `slide_core_idea` | `scripts/slide_core_idea.py` |
| Main result, A and B by persistence | `slide_results` | `scripts/slides.py` |
| Supporting evidence, head effect (C) | `C_head` | `scripts/slide_c_head.py` |
| Appendix: SDDP vs SAC, setups, decision loop, convergence | `slide_concept`, `slide_setups`, `slide_loop`, `slide_convergence` | `scripts/slides.py` |

```bash
for s in slides slide_lightning slide_motivation slide_core_idea slide_c_head; do python scripts/$s.py; done
```

## Layout

```
configs/          one JSON per experiment: model parameters, scenario sizes and seeds, solver and RL budgets
                  (expA, expB, expC, expC_long, expD, expE, expF, expAlpha)
src/rlsddp/       system.py     column layout shared by every method
                  process.py    regime inflow process
                  stagelp.py    HiGHS stage LP (the SAC feasibility layer and the common dispatch)
                  evaluate.py   common simulator, evaluator and statistics
                  dp.py         exact DP: informed, independent, belief (A)
                  policies.py   DP, greedy, rule-curve and SAC policies
                  rl.py         SAC environment and training
                  tabq.py       tabular Q-learning with exact policy evaluation (A)
                  brazil.py     Brazilian data loader and regime fit (B)
                  head.py       head effect: model, DP, SDDP decisions, SAC environment (C)
                  headx.py      C at longer horizons
                  irrig.py, chance.py, hidden.py   pilots D, E, F
julia/            sddp_hydro.jl (SDDP.jl for A and B), sddp_head.jl (SDDP on C's convex models),
                  bl_sddp.jl (batch-learning SDDP: experience replay of stored trial points),
                  Project.toml + Manifest.toml (pinned)
scripts/          run.py (A and B pipeline), run_c.py, run_c_long.py, run_d.py, run_e.py, run_f.py,
                  run_alpha.py (SAC temperature sweep), convergence.py (SDDP vs SAC in training time),
                  bl_sddp.py (batch-learning SDDP vs SDDP.jl), crosscheck.py (Python vs Julia stage LP;
                  MSPPy 3-stage optimum), figures.py and tables.py (report figures and tables),
                  diagnose.py (A: storage and shortage by regime), slide scripts
tests/            correctness tests (DP, stage LP, evaluator, environments, head effect, pilots, tabular Q)
report/report.pdf the report (PDF only)
data/brazil/      four-subsystem Brazilian hydrothermal data from MSPPy's hydro_thermal example
results/          saved summaries: <exp>/summary.csv, summary.md, paired.csv, rl_seeds.csv, per-method JSON,
                  SDDP cuts for C, convergence curves, pilot tables, inflow-energy series for the motivation slide;
                  failures.md logs every failure, fix and deviation in order
```

Per-path parquet files, trajectories and scenario files are not included (they are regenerated by the pipeline).
Large intermediates (SAC models, SDDP cut files for A and B, logs) go to `$RLSDDP_WORK`, default `~/.cache/rl_sddp`.

## Setup

- Python 3.14: `python -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Julia 1.13: `julia --project=julia -e 'using Pkg; Pkg.instantiate()'` (SDDP 1.15.0, JuMP 1.32.1, HiGHS 1.26.1).
  No commercial solver is needed.

Run everything from the repository root.

```bash
python -m pytest tests -q          # about 30 s
```

## Full reproduction

Times are on a 9-core laptop.

```bash
python scripts/crosscheck.py                       # Python vs Julia stage LP; MSPPy 3-stage optimum
for E in A B; do python scripts/run.py --exp $E scenarios; done
python scripts/run.py --exp A dp
for E in A B; do python scripts/run.py --exp $E sddp --workers 4; python scripts/run.py --exp $E rules; done
for E in A B; do
  python scripts/run.py --exp $E rl-tune --workers 8
  python scripts/run.py --exp $E rl-final --workers 8
  python scripts/run.py --exp $E rl-eval
  [ $E = A ] && python scripts/run.py --exp A tabq --workers 8
  python scripts/run.py --exp $E collect
done
for S in sddp rl-tune rl-final collect decompose convexity; do OMP_NUM_THREADS=1 python scripts/run_c.py $S; done   # C, about 2.5 h
python scripts/convergence.py sddp --workers 1     # SDDP vs SAC in time, one run at a time, about 15 min
python scripts/convergence.py sac-time --exp A; python scripts/convergence.py sac-time --exp B   # alone on the machine
python scripts/convergence.py sac-early --workers 2 # SAC's first 5k / 10k steps again, scored from step 500
python scripts/convergence.py collect
python scripts/bl_sddp.py run; python scripts/bl_sddp.py collect   # batch-learning SDDP vs SDDP.jl
OMP_NUM_THREADS=1 python scripts/run_alpha.py train --workers 9; python scripts/run_alpha.py collect   # about 2 h
for S in run_c_long run_d run_e run_f; do python scripts/$S.py pilot; done   # pilots (exact DPs)
python scripts/figures.py; python scripts/tables.py   # report figures (figures/) and tables (report/tables/)
```

RL jobs skip any run whose `meta.json` already exists, so an interrupted `rl-tune` or `rl-final` can be re-issued.
Each script's docstring lists its sub-commands.

## Seeds

| What | Seed |
|---|---|
| A scenarios (train / val / test) | 11000 + 100p / 22000 + 100p / 33000 + 100p (e.g. 11085 for p = 0.85) |
| B scenarios (train / val / test) | 44961 / 55961 / 66961 (fitted p) and 44050 / 55050 / 66050 (p = 0.5) |
| SDDP.jl training / in-model simulation | 1 / 2 |
| SAC tuning / final | 100 / 1-5 |
| Tabular Q-learning tuning / final | 100 / 1-5 |
| Bootstrap | 0 (5,000 resamples) |

## Data and provenance

- **A and C** are synthetic, in arbitrary units.
- **B** physical data: MSPPy's hydro_thermal example (github.com/lingquant/msppy, BSD-3), in `data/brazil/`. Checked
  by reproducing MSPPy's published 3-stage optimum (782,309.19; our SDDP bound 782,309.06, `results/crosscheck.json`).
  Units are MSPPy's (MWmonth; costs in model units). The two-regime inflow model is ours: a month is dry when the
  12-month trailing standardized total inflow is below its median; pooled persistence; 5 equal-count support points
  per month and regime (`src/rlsddp/brazil.py`). Terminal value: the capacity-weighted mean thermal cost (236.8 per
  MWmonth) in every region.
- **Motivation slide**: Chile's annual inflow energy was read from a chart in CNE (2021), Informe Técnico Art. 163
  LGSE, p. 10; Brazil's is the MSPPy record (1931-1999) and ONS open data (2000-2025). Both are in `results/*.csv`.
- **Timing** in the convergence figure: every SDDP run and one SAC run per experiment were timed alone on the
  machine (earlier runs that shared it were about 2x slower). The other SAC runs' logged times are scaled by that
  re-timing factor, and their points before step 5,000 (A) / 10,000 (B) come from reruns that reproduce the logged
  costs exactly. SDDP's time includes Julia's one-off compile (about 4 s); the dotted line leaves it out.
- **B's lower bound** in the convergence figure uses the best bound found by any run, including batch-learning
  SDDP (`julia/bl_sddp.jl`, `scripts/bl_sddp.py`; results in `results/bl_sddp/`, summary in `summary.md` there).
