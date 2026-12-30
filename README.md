# Self-Tuning CEI Scheduler — Reproducibility Package

Reproducibility artifact for the IEMCON 2026 paper "Self-Tuning Governance of
the Energy-Resilience Tradeoff in GPU Cluster Scheduling" (Prawal Pokharel,
Iverson Cloud).

## Main trade-off
On the Philly trace, CEI-adaptive uses about 5% less energy per job than spread,
and its SLA-violation rate is 8.3% against 1.2% for spread. A simple baseline
that is not in the paper does better on both: packing jobs onto a node only up to
5 of its 8 GPUs saves 23.8% with 1.6% violations.

| Policy | Energy per job vs. spread | SLA violations |
|---|---|---|
| spread | baseline | 1.2% |
| default-k8s | -0.3% | 1.6% |
| CEI-static (&lambda;=0.15) | -1.8% | 5.7% |
| CEI-adaptive | -5.3% | 8.3% |
| bin-packing | -19.1% | 83.2% |
| CEI-static (&lambda;=0.65) | -20.2% | 50.8% |
| capped packing, 5 GPUs (not in the paper) | -23.8% | 1.6% |
| carbon-only | -34.9% | 84.0% |
| energy-only | -35.0% | 84.2% |

Means over the 10 windows in `results/e1_philly_final.csv` and
`results/e10_capped_packing.csv`. The 10 windows are 5 trace days with 2 overlapping
job subsamples each, so there are 5 independent days at most. The 95% t interval
over the 5 days is -0.2% to 9.8% for CEI-adaptive's saving. In individual windows
that saving ranges from 0.6% to 13.1% and the violation rate from 0.4% to 24.2%.

On all 49 trace days that can supply the target load, CEI-adaptive saves 3.4% with
10.2% violations and capped packing saves 22.9% with 5.9% (spread: 5.3%
violations). At twice the load, CEI-adaptive saves 1.3% with 58.1% violations,
against 49.8% for spread. See Notes for how a violation is counted.

## Changes since the paper
The published numbers came from a version of `sim.py` with four defects, now fixed.
Results in this repository therefore differ slightly from the paper's tables.
- CEI could move the same job twice in one epoch, which raised its migration count
  by about a fifth.
- energy-only and carbon-only kept the moves of a drain that could not be completed.
- CEI's release cap could hold a deferred job past its 4-hour limit.
- Runs stopped at 48 hours even if jobs were unfinished.

## Contents
- `sim.py` — discrete-event cluster simulator: 40 nodes x 8 GPUs, 5-min epochs,
  calibrated power/thermal model, all seven schedulers (bin-packing, spread,
  default-Kubernetes, energy-only, carbon-only, CEI-static, CEI-adaptive with
  the hysteresis-band governance controller), failure injection, and
  per-epoch migration recording.
- `philly_adapter.py` — parses the Microsoft Philly trace and replays 24-hour
  windows scaled to a 320-GPU cluster.
- `download_trace.py` — fetches the Philly trace (CC-BY, msr-fiddle/philly-traces).
- `data/ercot_20260719_raw.csv` — measured ERCOT fuel mix, 2026-07-19,
  5-minute resolution (ERCOT public dashboard). Carbon intensity is derived
  with IPCC AR5 lifecycle emission factors in `experiments/run_all.py`.
- `experiments/run_all.py` — regenerates the paper's results:
  `python experiments/run_all.py [e1|e2|e3|e4|e5|tuned|convergence|sensitivity|all]`
    - `e1` &rarr; Table II (scheduler comparison, Philly)
    - `e3` &rarr; Table I (frontier sweep, Philly)
    - `e2` &rarr; carbon–resilience data (Fig. 2); `e4` &rarr; oscillation + failure (Figs. 3–4)
    - `e5` &rarr; synthetic-workload sweep (the &lambda;=0.65 synthetic knee)
    - `tuned` &rarr; synthetic scheduler comparison (the "tuned on synthetic" point)
    - `convergence` &rarr; Section VI-C convergence readout (prints)
    - `sensitivity` &rarr; Table III (clip-floor / dead-band sweep) &rarr; `results/e6_sensitivity.csv`
- `experiments/failure_scenarios.py` — not in the paper. Repeats the `e4` failure
  test on the four other 8-node racks, on random sets of 8 nodes, and with the
  central tier placed on random nodes, and reports GPU-hours lost next to jobs lost
  (`results/e7_failure_scenarios.csv`). When the central tier fails, CEI-adaptive
  loses fewer jobs than spread (3.9 vs 18.7), but they are larger, and GPU-hours
  lost show no reduction (116 vs 88). The published setup favours CEI, because the
  other policies break ties towards low node numbers and the central tier is nodes
  0-7. With the tier on random nodes the figures are 4.0 vs 15.1 jobs and 115 vs
  73 GPU-hours. When another rack fails, CEI-adaptive loses more jobs than spread
  (18.4 vs 14.7). Averaged over all five racks every policy loses 15.5 jobs, so CEI
  helps only if the tier it avoids is more likely to fail than the others.
- `experiments/capped_packing.py` — not in the paper. The capped-packing baseline on
  the paper's windows and on all 49 usable trace days, with and without a failure
  (`results/e10_capped_packing.csv`). It loses more jobs than spread when the central
  tier fails (27.8 vs 18.7). A version that also avoids central nodes loses 1.7,
  with 24.0% saving and 8.1% violations.
- `experiments/make_figures.py` — regenerates the four figures from the result
  CSVs: `python experiments/make_figures.py`
- `experiments/migration_costs.py` — not in the paper. Adds energy for migrations,
  node starts and empty nodes, and downtime for migrations
  (`results/e9_migration_costs.csv`). At 100 Wh per migration, energy-only's saving
  over spread falls from 35.0% to 2.6%, and CEI-static (&lambda;=0.65) saves the
  most of the policies tested there (18.3%). CEI-adaptive moves larger jobs, so its
  result depends on the unit: its 5.3% saving falls to 4.7% at 100 Wh per migration
  and to 3.1% at 50 Wh per GPU migrated. Every one of its intervals over the 5 trace
  days includes zero. The cost levels are assumptions.
- `results/` — CSV output of every experiment. The Philly comparisons use the 10 paired
  windows described above; the other files have their own counts.
- `experiments/service_metrics.py` — not in the paper. Reports queue delay and
  slowdown next to the SLA-violation rate (`results/e8_service_metrics.csv`). In
  the paper's model the packing policies' high violation rates do not show up as
  delay: mean slowdown is 1.00 for bin-packing and energy-only and 1.01 for spread
  and CEI-adaptive. An optional setting makes hot nodes run slower. At half speed
  at the hard threshold, mean slowdown is 1.28 for energy-only, 1.16 for
  bin-packing, 1.02 for spread and 1.01 for CEI-adaptive. That setting is an assumption
  and uses the same soft threshold as the SLA metric.
- `figures/` — `make_figures.py` output for the current results.
  `figures/paper/` holds the four figures as published. In the published governance
  map the CEI-adaptive point (about 8% saving, 20% violations) does not match
  Table II or any committed result file (5.2%, 8.0%).
- `tests/` — `python -m pytest tests -q` (needs `pip install pytest`, not the trace).

## Setup
```
pip install -r requirements.txt
python download_trace.py
python experiments/run_all.py all
for s in failure_scenarios service_metrics migration_costs capped_packing; do
  python experiments/$s.py
done
python experiments/make_figures.py
```
Every reported number regenerates from the fixed seeds in the scripts.

## Notes
- An SLA violation here means that a job's node was above the soft thermal threshold
  for at least one epoch. It does not mean the job was slowed or late. Only
  differences between policies are meaningful, not the absolute rates.
- Only jobs that passed are replayed, with the length of their last attempt cut at
  24 hours. Windows start empty, and a lost job is never restarted.
- The Philly trace is not redistributed here; `download_trace.py` retrieves it
  from the original CC-BY source.
- Reproduction fidelity: at commit 40577cc, before the fixes above, every result file
  regenerates to within 1e-9. Table III uses 3 windows without a spread baseline, so
  it does not show that the result is insensitive to the clip floor and dead band.
