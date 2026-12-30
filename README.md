# Self-Tuning CEI Scheduler — Reproducibility Package

Reproducibility artifact for the IEMCON 2026 paper "Self-Tuning Governance of
the Energy-Resilience Tradeoff in GPU Cluster Scheduling" (Prawal Pokharel,
Iverson Cloud).

CEI (Centrality-Entropy Index) scores each placement by how evenly it spreads load and
how little load it puts on the *central tier*, 8 of the 40 nodes that are treated as most
critical. &lambda; is the weight given to energy instead. CEI-adaptive adjusts &lambda;
as it runs, and CEI-static keeps it fixed.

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
| carbon-only | -34.9% | 84.0% |
| energy-only | -35.0% | 84.2% |
| CEI-adaptive with the 5-GPU cap (not in the paper) | -6.9% | 1.6% |
| CEI-static (&lambda;=0.65) with the 5-GPU cap (not in the paper) | -18.4% | 1.7% |
| capped packing, 5 GPUs (not in the paper) | -23.8% | 1.6% |

These compare mean energy per job over 10 windows (`results/e1_philly_final.csv`,
`results/e10_capped_packing.csv`). The 10 windows are 5 trace days with 2 overlapping
job subsamples each, so there are 5 independent days at most. Averaging CEI-adaptive's
daily savings instead gives 4.8%, with a 95% t interval of -0.2% to 9.8%. In
individual windows its saving ranges from 0.6% to 13.1% and its violation rate from
0.4% to 24.2%.

**The 5-GPU cap is specific to this model.** It follows from the simulator's thermal
threshold, which also defines an SLA violation, so real hardware would need its own cap.

**These savings require empty nodes to be switched off.** The model charges 0 W for an
empty node. If an empty node draws 300 W, CEI-adaptive's saving falls to 1.6% and
capped packing's to 7.2%. If it draws the 550 W idle power, bin-packing, energy-only,
capped packing, CEI-static (&lambda;=0.65) and CEI-adaptive all use more energy than spread
on average.

**More trace days give the same ranking.** 60 trace days have enough work for the target
load. On the 49 of them with at least 200 sampled jobs, differences from spread are as
follows (mean of daily values, with a 95% bootstrap interval over 11 weeks). Spread's
violation rate on these days is 5.3%.

| Policy | Energy saving | Extra SLA violations | Extra GPU-hours lost if the central tier fails |
|---|---|---|---|
| CEI-adaptive | 3.4% [2.6, 4.2] | 4.9 points [1.5, 9.6] | -17 [-49, 18] |
| CEI-static (&lambda;=0.65) with the 5-GPU cap | 17.7% [15.6, 19.8] | 0.5 points [-0.1, 1.3] | -47 [-69, -18] |
| capped packing, 5 GPUs | 22.5% [20.6, 24.7] | 0.6 points [-0.1, 1.6] | 53 [42, 69] |

## Failures
**When the central tier fails, CEI-adaptive loses fewer jobs than spread, but not clearly
fewer GPU-hours.** The jobs it leaves on those nodes are fewer but larger, and have run for
longer. Means over the 10 windows:

| 8 nodes that fail at 12 h | Jobs lost, CEI-adaptive | Jobs lost, spread | GPU-hours lost, CEI-adaptive | GPU-hours lost, spread |
|---|---|---|---|---|
| central tier | 3.9 | 18.7 | 116 | 88 |
| central tier placed on random nodes | 4.0 | 15.1 | 115 | 73 |
| another rack (mean of four) | 18.4 | 14.7 | 64 | 70 |
| random nodes | 15.8 | 15.6 | 71 | 73 |

- The central tier is one of five 8-node racks. Averaged over all five, every policy loses
  about 15.5 jobs. That must be so, because the racks make up the whole cluster. CEI
  helps only if the tier it avoids is more likely to fail than the others.
- The GPU-hours result changes with the time of failure: 32 vs 29 at 6 h and 72 vs 128 at
  18 h. The intervals for the central tier include zero at all three times.
- Capped packing loses more jobs than spread when the central tier fails (27.8 vs 18.7).
  A version that also avoids central nodes loses 1.7, with 24.0% saving and 8.1%
  violations.

## Migration costs
The paper's model charges nothing for a migration. Energy saving vs. spread when it does
(`results/e9_migration_costs.csv`):

| Cost | energy-only | CEI-static (&lambda;=0.65) | CEI-adaptive | capped packing |
|---|---|---|---|---|
| none | 35.0% | 20.2% | 5.3% | 23.8% |
| 2 Wh per GPU moved | 34.1% | 20.1% | 5.2% | 23.7% |
| 5 Wh per GPU moved | 32.7% | 19.9% | 5.1% | 23.5% |
| 10 Wh per GPU moved | 30.5% | 19.5% | 4.8% | 23.3% |
| 50 Wh per GPU moved | 14.1% | 17.1% | 3.1% | 21.2% |
| 100 Wh per migration | 2.6% | 18.3% | 4.7% | 23.1% |
| 5 min downtime | 26.3% | 19.2% | 4.2% | 22.7% |
| 5 min downtime and 10 Wh per GPU moved | 21.3% | 18.4% | 3.5% | 22.0% |

- The 2 to 10 Wh levels come from measured migration times of 28 to 141 seconds
  ([Singularity](https://arxiv.org/abs/2202.07848), Table 5), or 1.5 to 7.3 Wh per GPU at
  this model's peak node power. Those were 16- and 32-GPU jobs on V100 servers, so this is
  a rough guide and not a measurement of migration energy. The other levels are
  assumptions.
- The 5-minute downtime is pessimistic: about twice the longest of those times.
- CEI-adaptive's 95% intervals over the 5 trace days include zero at every migration cost.

## Queue delay and slowdown
In the paper's model heat never slows a job, so high violation rates cannot appear as
slowdown. Almost no job waits, and mean slowdown is 1.00 to 1.01 for every policy tested.
An optional setting makes hot nodes run slower (`results/e8_service_metrics.csv`).
Mean slowdown by the speed lost at the hard threshold:

| Speed lost | energy-only | bin-packing | spread | CEI-adaptive | capped packing |
|---|---|---|---|---|---|
| 15% | 1.06 | 1.04 | 1.01 | 1.01 | 1.00 |
| 25% | 1.11 | 1.07 | 1.02 | 1.01 | 1.00 |
| 50% | 1.28 | 1.16 | 1.02 | 1.01 | 1.00 |

The setting is an assumption and starts at the same soft threshold as the SLA metric. At
twice the load, CEI-adaptive saves 1.3% with 58.1% violations and capped packing 8.8% with
52.4%, against 49.8% violations for spread. Two of the 5 days have too few jobs for
twice the load, so they use every job.

## Changes since the paper
The published numbers came from a version of `sim.py` with four defects, now fixed.
Results in this repository therefore differ slightly from the paper's tables.
- CEI could move the same job twice in one epoch, which raised CEI-adaptive's
  migration count by about a fifth.
- energy-only and carbon-only kept the moves of a drain that could not be completed.
- CEI's release cap could hold a deferred job past its 4-hour limit, and counted
  releases that found no free node.
- Runs stopped at 48 hours even if jobs were unfinished.

In the published governance map, the CEI-adaptive point (about 8% saving, 20% violations)
does not match Table II or any committed result file (5.2%, 8.0%). The current map leaves
out the published map's "safe operating region", which has no stated definition.

## Contents
- `sim.py` — discrete-event cluster simulator: 40 nodes x 8 GPUs, 5-min epochs,
  power/thermal model, all seven schedulers (bin-packing, spread,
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
- `experiments/capped_packing.py` — the 5-GPU baseline and the 49 trace days. Not in the
  paper, like the next three scripts.
- `experiments/failure_scenarios.py` — failures of other racks and of random nodes
  (`results/e7_failure_scenarios.csv`).
- `experiments/migration_costs.py` — energy and downtime for migrations, node starts and
  empty nodes.
- `experiments/service_metrics.py` — queue delay and slowdown.
- `experiments/make_figures.py` — draws the four figures into `figures/`. The figures as
  published are in `figures/paper/`.
- `results/` — CSV output of every experiment.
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
The CSVs, figures and printed intervals regenerate from the fixed seeds in the scripts.

## Notes
- An SLA violation here means that a job's node was above the soft thermal threshold
  for at least one epoch. It does not mean the job was slowed or late. A job of 6 or
  more GPUs crosses the threshold even alone on a node, unless it is short. Weighted by
  GPU-hours, the rates are 33% for spread, 34% for capped packing and 46% for
  CEI-adaptive.
- Only jobs that passed are replayed, with the length of their last attempt cut at
  24 hours and their size at 8 GPUs. This leaves out most of the trace's GPU-hours.
  Windows start empty, and a lost job is never restarted.
- The power, thermal and migration constants are assumptions, not measurements.
- CEI's consolidation step (used when &lambda; is above 0.45) never moved a job in the
  Philly and synthetic runs checked (&lambda; = 0.65, 0.8 and CEI-adaptive). The gain in
  its score was always smaller than the migration penalty.
- The Philly trace is not redistributed here; `download_trace.py` retrieves it
  from the original CC-BY source.
- Reproduction fidelity: at commit 40577cc, before the fixes above, every result file
  regenerates to within 1e-9. Table III uses 3 windows without a spread baseline, so
  it does not show that the result is insensitive to the clip floor and dead band.

## Acknowledgements
Thanks to Adam Amzar Bin Mohamad Najmin, whose feedback led to the failure tests outside
the central tier, the queue delay and slowdown results, the migration cost analysis and
the clearer statement of the energy and SLA trade-off. Adam has not reviewed the results.
