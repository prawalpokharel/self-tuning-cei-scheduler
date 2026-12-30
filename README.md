# Self-Tuning CEI Scheduler — Reproducibility Package

Reproducibility artifact for the IEMCON 2026 paper "Self-Tuning Governance of
the Energy-Resilience Tradeoff in GPU Cluster Scheduling" (Prawal Pokharel,
Iverson Cloud).

## Main trade-off
On the Philly trace, CEI-adaptive uses about 5% less energy per job than spread,
and its SLA-violation rate is 8.0% against 1.2% for spread. The policies that
save more energy violate far more often:

| Policy | Energy per job vs. spread | SLA violations |
|---|---|---|
| spread | baseline | 1.2% |
| default-k8s | -0.3% | 1.6% |
| CEI-static (&lambda;=0.15) | -1.8% | 5.5% |
| CEI-adaptive | -5.2% | 8.0% |
| bin-packing | -19.1% | 83.2% |
| CEI-static (&lambda;=0.65) | -19.9% | 51.7% |
| energy-only | -34.9% | 84.8% |
| carbon-only | -34.9% | 84.2% |

Means over the 10 replications in `results/e1_philly_final.csv`. In individual
replications the CEI-adaptive saving ranges from 0.5% to 13.1% and its violation
rate from 0.4% to 24.2%. See Notes for how a violation is counted.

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
  test on the four other 8-node racks and on random sets of 8 nodes, and reports
  GPU-hours lost next to jobs lost (`results/e7_failure_scenarios.csv`). When the
  central tier fails, CEI-adaptive loses fewer jobs than spread (3.6 vs 18.7), but
  the jobs are larger and the GPU-hours lost are not lower (104 vs 88 for spread
  and 46 for bin-packing). When another rack fails, it loses more jobs than spread
  (18.5 vs 14.7).
- `experiments/make_figures.py` — regenerates the four figures from the result
  CSVs: `python experiments/make_figures.py`
- `experiments/migration_costs.py` — not in the paper. Adds energy for migrations,
  node starts and empty nodes, and downtime for migrations
  (`results/e9_migration_costs.csv`). At 100 Wh per migration, energy-only's saving
  over spread falls from 34.9% to 0.6%, and CEI-static (&lambda;=0.65) saves the
  most (17.8%). CEI-adaptive moves larger jobs, so its result depends on the unit:
  its 5.2% saving falls to 3.9% at 100 Wh per migration and to 0.4% at 50 Wh per
  GPU migrated. The cost levels are assumptions.
- `results/` — CSV output of every experiment (10 paired replications; the means
  and dispersions in the paper derive from these files).
- `experiments/service_metrics.py` — not in the paper. Reports queue delay and
  slowdown next to the SLA-violation rate (`results/e8_service_metrics.csv`). In
  the paper's model the packing policies' high violation rates do not show up as
  delay: mean slowdown is 1.00 for bin-packing and energy-only and 1.01 for spread
  and CEI-adaptive. An optional setting makes hot nodes run slower. At half speed
  at the hard threshold, mean slowdown is 1.28 for energy-only, 1.16 for
  bin-packing and 1.02 for spread and CEI-adaptive. That setting is an assumption
  and uses the same soft threshold as the SLA metric.
- `figures/` — the four figures as they appear in the paper (regenerable via
  `make_figures.py`).

## Setup
```
pip install -r requirements.txt
python download_trace.py
python experiments/run_all.py all
python experiments/make_figures.py
```
Every reported number regenerates from the fixed seeds in the scripts.

## Notes
- The SLA-violation metric is conservative (any epoch above the soft thermal
  threshold marks every job on that node); absolute rates are meaningful as
  paired comparisons under a common model.
- The Philly trace is not redistributed here; `download_trace.py` retrieves it
  from the original CC-BY source.
- Reproduction fidelity: Table II (scheduler comparison) and the synthetic knee
  (`e5`, &lambda;=0.65) regenerate to the reported values, as does the energy
  column of Table III. Table III's loaded-phase &lambda;-bar, time-at-floor, and
  violation figures regenerate within ~1–3 points of the reported table and
  preserve every qualitative conclusion (the delivered operating point is
  insensitive to the clip floor and dead band).
