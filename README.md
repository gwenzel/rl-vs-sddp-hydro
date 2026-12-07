# Does a persistent-drought signal help? RL versus SDDP for hydrothermal scheduling

Code, data and results for the MIT 6.7920 (Reinforcement Learning, Fall 2026) final project.
The write-up is [`report/report.pdf`](report/report.pdf).

**Question.** Dry years come in runs. When both see the same information, can a reinforcement-learning policy learn
when to save water during a long dry spell as well as stochastic dual dynamic programming (SDDP)?

**Setup.** Each month the operator picks next month's storage. Each method comes in two versions: one sees the
dry/normal regime (a two-state Markov chain that stays put with probability p), the other does not. We compare
SDDP (SDDP.jl), SAC (Stable-Baselines3, with a linear program that keeps its decisions feasible) and exact DP where it
is tractable. One evaluator scores all of them on the same held-out inflow paths.

## Findings

- **A, one synthetic reservoir:** SDDP matches exact DP; SAC ends 1-4% above it. The regime signal is worth at most
  0.3%, because recent inflows already reveal the regime.
- **B, four-region Brazilian data:** the signal is worth 11.5% to SDDP. SAC ends 22% above SDDP.
- **Training time:** SDDP reaches SAC's final quality 19-49 times sooner.
- **C, A plus a nonconvex head effect:** SAC (6-7% above the optimum) beats SDDP with a constant efficiency (16-20%),
  but SDDP that uses the actual efficiency each month does better still (2-5%).
- **Pilots D, E, F** (irrigation rule, chance constraint, hidden regime): a simple convex fix to SDDP came within
  0.4% of the optimum, so SAC was not run.

**Takeaway.** SDDP is hard to beat on its own ground. RL's opening is where SDDP's assumptions break, but in every
case we built, a simple fix to SDDP still won on mean cost.

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
python -m pytest tests -q          # about 30 s
```

Python 3.14 and Julia 1.13. No commercial solver is needed. Run everything from the repository root.

## Reproduce

Times are on a 9-core laptop. Each script's docstring lists its sub-commands. RL jobs skip runs that already
finished, so an interrupted command can be re-issued.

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
python scripts/convergence.py sddp --workers 1     # SDDP vs SAC in time, about 15 min
python scripts/convergence.py sac-time --exp A; python scripts/convergence.py sac-time --exp B
python scripts/convergence.py sac-early --workers 2
python scripts/convergence.py collect
python scripts/bl_sddp.py run; python scripts/bl_sddp.py collect   # batch-learning SDDP vs SDDP.jl
OMP_NUM_THREADS=1 python scripts/run_alpha.py train --workers 9; python scripts/run_alpha.py collect   # about 2 h
for S in run_c_long run_d run_e run_f; do python scripts/$S.py pilot; done   # pilots
python scripts/figures.py; python scripts/tables.py   # report figures and tables
```

The slide figures are not committed; `scripts/slide*.py` rebuild them into `figures/slides/` from `results/`.

## Layout

```
configs/       one JSON per experiment (parameters, seeds, budgets)
src/rlsddp/    model, stage LP, evaluator, DP, SAC, tabular Q, Brazil data, head effect, pilots
julia/         SDDP.jl models, pinned Project.toml and Manifest.toml
scripts/       experiment pipelines, figures, tables, slides
tests/         correctness tests
data/brazil/   Brazilian hydrothermal data
results/       saved summaries per experiment; failures.md logs every failure and fix
report/        report.pdf
```

Large intermediates (SAC models, SDDP cuts, logs) go to `$RLSDDP_WORK`, default `~/.cache/rl_sddp`.

## Data

A and C are synthetic. B uses the hydro_thermal example from [MSPPy](https://github.com/lingquant/msppy) (BSD-3),
checked by reproducing MSPPy's published 3-stage optimum; the two-regime inflow model on top of it is ours, not the
official Brazilian planning model. Seeds, timing method and other details are in the report's appendices.
