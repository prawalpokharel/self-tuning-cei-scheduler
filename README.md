# Self-Tuning CEI Scheduler — Reproducibility Package

Reproducibility artifact for the IEMCON 2026 paper "Self-Tuning Governance of
the Energy-Resilience Tradeoff in GPU Cluster Scheduling" (Prawal Pokharel,
Iverson Cloud).

CEI (Centrality-Entropy Index) scores each placement by how evenly it spreads load and
how little load it puts on the *central tier*, 8 of the 40 nodes that are treated as most
critical. &lambda; is the weight given to energy instead. CEI-adaptive adjusts &lambda;
as it runs, and CEI-static keeps it fixed.

## Quick start
```
pip install -r requirements.txt pytest
python -m pytest tests -q              # a few seconds, no trace needed
python download_trace.py               # 1.06 GB download; keeps one 39 MB file
python experiments/run_all.py e1       # the scheduler comparison below
```
`results/` already holds every output, so the numbers here can be checked without running
anything. [Setup](#setup) lists the commands for all experiments.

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

Holding back training jobs until the grid is cleaner (deferral) raises CEI-adaptive's
carbon saving from 5.4% to 11.8%, and its violation rate from 8.3% to 21.5%. Over a year of
grid days the added saving is smaller: 2.9 points with average emission factors and 1.2 with
marginal ones. The held-back jobs pay for it in delay: 85 minutes per job on average over all
jobs. Capped packing saves 24.1% of carbon with no delay. See
[Carbon and deferral](#carbon-and-deferral).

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
| CEI-adaptive | 3.4% [2.6, 4.2] | 4.9 points [1.5, 9.6] | 10 [-9, 31] |
| CEI-adaptive with the 5-GPU cap | 3.5% [2.7, 4.2] | 0.2 points [-0.1, 0.6] | 2 [-17, 24] |
| CEI-static (&lambda;=0.65) with the 5-GPU cap | 17.7% [15.6, 19.8] | 0.5 points [-0.1, 1.3] | -27 [-39, -14] |
| capped packing, 5 GPUs | 22.5% [20.6, 24.7] | 0.6 points [-0.1, 1.6] | 0 [-8, 7] |

The last column places the central tier on random nodes (mean of 3 placements), for the
reason given under [Failures](#failures). Adding the cap to CEI-adaptive removes nearly all
of its extra violations and costs no energy.

**The ranking holds for other power and thermal constants, but the size of the saving does
not.** Energy saving over the 49 days with one constant changed
(`results/e14_power_sensitivity.csv`):

| Setting | CEI-adaptive | CEI-static (&lambda;=0.65) with the cap | capped packing |
|---|---|---|---|
| model as published: 550 W idle, exponent 1.2 | 3.4% | 17.7% | 22.5% |
| active node idles at 300 W | 1.4% | 7.4% | 13.6% |
| active node idles at 800 W | 4.9% | 25.0% | 28.5% |
| power exponent 1.0 | 3.6% | 18.8% | 23.3% |
| power exponent 0.7 | 4.2% | 21.3% | 25.7% |
| soft / hard thermal threshold 0.70 / 0.84 | 3.3% | 18.0% | 22.5% |
| soft / hard thermal threshold 0.85 / 0.92 | 3.6% | 18.0% | 22.5% |

CEI-adaptive adds 3.4 to 5.0 points of violations in these settings, and capped packing 0.2
to 0.6. With the soft threshold at 0.85 the cap can rise to 6 GPUs, which saves 25.0% and
adds 0.4 points.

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
- The second row is the fair comparison. Ties between equal nodes go to the lowest node
  number, so with the central tier at nodes 0 to 7 the policies that ignore it fill it first.
- Capped packing loses about as many jobs as spread when the central tier is on random nodes
  (15.3 vs 15.1). Its higher loss with the tier at nodes 0 to 7 (27.8 vs 18.7) comes from
  that node numbering.
- CEI-static (&lambda;=0.65) with the 5-GPU cap is the policy in the 49-day table that loses
  clearly fewer GPU-hours than spread. Capped packing that also avoids central nodes does
  too, but with 4.0 points more violations than spread.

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
slowdown. For the policies that start jobs at once, almost no job waits and mean slowdown is
1.00 to 1.01. Policies that defer jobs do delay them: mean slowdown is 2.06 for carbon-only
and 2.54 for CEI-adaptive with deferral (see [Carbon and deferral](#carbon-and-deferral)).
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

## Carbon and deferral
**Deferral roughly doubles CEI-adaptive's carbon saving in the paper's windows, but delays
jobs, adds SLA violations and saves far less than capped packing.** With deferral, training
jobs wait up to 4 hours while the grid's carbon intensity is above its median for the day.
Savings are vs. spread, on the measured ERCOT day (`results/e2_ercot_final.csv` and
`results/e13_carbon_controls.csv`, 10 windows):

| Policy | Energy saving | Carbon saving | SLA violations | Mean wait, min | Mean slowdown |
|---|---|---|---|---|---|
| CEI-adaptive | 5.3% | 5.4% | 8.3% | 0 | 1.01 |
| CEI-adaptive with deferral | 9.4% | 11.8% | 21.5% | 85 | 2.54 |
| capped packing, 5 GPUs | 23.8% | 24.1% | 1.6% | 0 | 1.00 |
| capped packing with deferral | 23.7% | 25.9% | 23.3% | 71 | 2.28 |

**Most of the added saving in these windows is not from cleaner power.** Carbon per job is
energy per job times the carbon intensity of that energy. On a log scale, 62% of the added
saving comes from lower energy per job and 38% from lower carbon intensity. The energy part
comes mostly from the controller: holding jobs back cools the cluster, and CEI-adaptive then
gives energy more weight. With &lambda; held to the path it takes without deferral, deferral
raises the energy saving from 5.3% to 6.2%, and not to 9.4%.

**The gain is uneven across days.** Means of the 2 subsamples of each trace day:

| Trace day (October 2017) | Carbon saving | With deferral | Added saving, points | Added violations, points |
|---|---|---|---|---|
| 10 | 3.6% | 8.5% | 4.9 | 6.3 |
| 11 | 1.2% | 1.8% | 0.5 | 4.5 |
| 12 | 8.0% | 12.8% | 4.8 | 10.7 |
| 17 | 1.2% | 14.4% | 13.2 | 32.1 |
| 18 | 10.4% | 18.8% | 8.4 | 12.4 |
| mean of days [95% t interval] | 4.9% [-0.2, 10.0] | 11.3% [3.2, 19.3] | 6.4 [0.5, 12.2] | 13.2 [-0.5, 26.9] |

**Over 49 trace days the gain is smaller but consistent.** Deferral adds 3.4 points of
carbon saving [2.6, 4.3], from 3.4% to 6.8%, and lowers carbon on 45 of the 49 days. It adds
2.6 points of violations [-0.8, 6.0]. Here 48% of the added saving comes from lower energy
and 52% from lower carbon intensity (`results/e11_carbon_days.csv`; means of daily values
with 95% bootstrap intervals over 11 weeks, except the split, which uses mean carbon and
energy per job).

All of the results above use one grid day, 2026-07-19.

**Over a year of ERCOT days the gain holds with average emission factors, but shrinks to
less than half with marginal ones.** Each of the 49 trace days was run on 73 grid days,
every fifth day from December 2025 to November 2026 (`results/e12_grid_days.csv`). An
average factor covers all generation. A marginal factor covers only the extra emissions
from extra demand, which is closer to what moving a job changes. Savings vs. spread, with
95% bootstrap intervals over trace weeks and grid days:

| | CEI-adaptive | With deferral | Added by deferral, points |
|---|---|---|---|
| Energy | 3.4% [2.5, 4.2] | 4.6% [3.7, 5.5] | 1.2 [0.8, 1.7] |
| Carbon, average factor | 3.5% [2.6, 4.3] | 6.4% [5.2, 7.5] | 2.9 [2.3, 3.6] |
| Carbon, marginal factor | 3.4% [2.6, 4.2] | 4.6% [3.7, 5.6] | 1.2 [0.8, 1.7] |
| SLA violations | 10.2% | 12.8% | 2.6 [-0.5, 5.7] |

- With marginal factors, the added carbon saving equals the added energy saving: this rule,
  which waits for a low average factor, gains almost nothing from the timing itself. The
  marginal factor hardly changes with the hour (487 to 634 g/kWh by season and hour), while
  the average factor ranges from 100 to 489 g/kWh over the year.
- With average factors, deferral lowers carbon on 66 of the 73 grid days. The added saving
  ranges from -1.8 to 8.6 points by grid day, and is smallest in spring (1.8) and largest
  in winter (3.7).
- The marginal factors are estimates, from a regression of hourly changes in emissions on
  hourly changes in demand. They assume that thermal plants meet the extra demand, which is
  wrong in hours when wind or solar is curtailed (see below).
- Emission factors are lifecycle values per fuel, and battery discharge counts as zero.

**Curtailment could raise the marginal-factor gain.** When wind or solar is being curtailed,
extra demand adds almost no emissions. ERCOT's fuel data does not show those hours, so this is
a bound: with the marginal factor set to 0 in the 5%, 10% or 20% of intervals with the most
wind and solar, deferral adds 2.0 [1.3, 2.9], 2.4 [1.5, 3.5] or 3.2 [1.9, 4.8] points to
CEI-adaptive's carbon saving, against 1.6 [1.1, 2.1] without that change (49 trace days on 15
grid days).

**Four days of continuous arrivals give a similar gain.** The runs above start with an empty
cluster and one day of jobs. With four trace days submitted without a break (7 blocks on 15
grid days, `results/e15_multi_day.csv`), deferral adds 3.0 points of carbon saving [2.1, 4.1]
with average factors and 1.0 [0.4, 1.6] with marginal ones. The 7 blocks fall in 5 weeks, so
these intervals are rough.

| Continuous days | Energy saving | Carbon saving, average factor | Carbon saving, marginal factor | SLA violations | Mean wait, min |
|---|---|---|---|---|---|
| CEI-adaptive | 2.5% | 2.5% | 2.5% | 12.5% | 0 |
| with deferral | 3.4% | 5.5% | 3.4% | 15.9% | 59 |
| capped packing, 5 GPUs | 19.1% | 19.4% | 19.1% | 8.7% | 0 |
| capped packing with deferral | 18.9% | 20.8% | 18.9% | 22.1% | 46 |

**Controls.** The same 49 trace days on 15 of the grid days (every 25th day,
`results/e13_carbon_controls.csv`). On these days deferral adds slightly more than on all 73:

| | Energy saving | Carbon saving, average factor | Carbon saving, marginal factor | SLA violations | Mean wait, min |
|---|---|---|---|---|---|
| CEI-adaptive | 3.4% | 3.5% | 3.4% | 10.2% | 0 |
| with deferral | 5.0% | 7.2% | 5.0% | 13.2% | 51 |
| with deferral, &lambda; held to its path without deferral | 3.4% | 5.6% | 3.4% | 11.1% | 51 |
| with deferral that reads the grid 12 hours off | 3.8% | 3.7% | 3.8% | 10.6% | 35 |
| capped packing, 5 GPUs | 22.5% | 22.8% | 22.5% | 5.9% | 0 |
| capped packing with deferral | 22.2% | 24.1% | 22.2% | 13.8% | 42 |

- The average-factor gain depends on the real grid signal. Deferral adds 3.7 points
  [2.9, 4.6] with the true signal and 0.2 [-0.4, 0.8] with one that is 12 hours off. The
  shifted signal also holds jobs back for less time.
- The energy gain comes from the controller. With &lambda; held, deferral adds 0.0 points of
  energy saving [-0.6, 0.4] and 2.0 points of average-factor carbon [1.2, 2.9].
- Capped packing saves over three times as much carbon as CEI-adaptive with deferral, without
  delaying jobs. Adding deferral to it gives 1.3 more points with average factors [0.7, 1.8],
  none with marginal ones (-0.3 [-0.6, 0.1]), and 7.9 points more violations [2.0, 14.9].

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
- `data/ercot_15min_2025-12_2026-11.csv.gz` — ERCOT generation by fuel for 365 days,
  15-minute resolution, from ERCOT's Interval Generation by Fuel reports. October and
  November 2026 are initial settlement values. `download_ercot.py` rebuilds it (needs
  `pip install openpyxl`).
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
  paper, like the next eight scripts.
- `experiments/carbon_breakdown.py` — splits deferral's carbon saving into energy and carbon
  intensity, by trace day and over the 49 days.
- `experiments/grid_days.py` — deferral on 73 ERCOT days, with average and marginal
  emission factors.
- `experiments/carbon_controls.py` — deferral against capped packing, with &lambda; held and
  with a shifted grid signal, and the curtailment bound.
- `experiments/multi_day.py` — deferral on four days of continuous arrivals.
- `experiments/power_sensitivity.py` — energy savings with other power and thermal constants.
- `experiments/failure_scenarios.py` — failures of other racks and of random nodes
  (`results/e7_failure_scenarios.csv`).
- `experiments/migration_costs.py` — energy and downtime for migrations, node starts and
  empty nodes.
- `experiments/service_metrics.py` — queue delay and slowdown.
- `experiments/make_figures.py` — draws the four figures into `figures/`. The figures as
  published are in `figures/paper/`.
- `results/` — CSV output of every experiment.
- `tests/` — `python -m pytest tests -q` (needs `pip install pytest`, not the trace). They also
  check the README's result tables against `results/`, and run on every pull request.

## Setup
```
pip install -r requirements.txt
python download_trace.py
python experiments/run_all.py all
for s in failure_scenarios service_metrics migration_costs capped_packing carbon_breakdown grid_days \
    carbon_controls multi_day power_sensitivity; do
  python experiments/$s.py
done
python experiments/make_figures.py
```
The CSVs, figures and printed intervals regenerate from the fixed seeds in the scripts.
Everything after the download takes about 6.5 minutes on an 18-core laptop. The longest
steps are `run_all.py all` (1.5 minutes on one core), `grid_days.py` and `carbon_controls.py`
(1.5 minutes each on all cores). The results were generated with Python 3.9, numpy 2.0 and
pandas 2.3. The tests also pass with Python 3.12, numpy 2.6 and pandas 3.1.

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
