# Self-Tuning CEI Scheduler — Reproducibility Package

Reproducibility artifact for the IEMCON 2026 paper "Self-Tuning Governance of
the Energy-Resilience Tradeoff in GPU Cluster Scheduling" (Prawal Pokharel,
Iverson Cloud).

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
- `experiments/make_figures.py` — regenerates the four figures from the result
  CSVs: `python experiments/make_figures.py`
- `results/` — CSV output of every experiment (10 paired replications; the means
  and dispersions in the paper derive from these files).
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
- `experiments/service_metrics.py` adds queue delay and slowdown
  (`results/e8_service_metrics.csv`). At the paper's load almost no job waits
  under any of the four policies tested, so queue delay does not separate them.
  If hot nodes are also assumed to run slower (`Cluster.throttle`, off by
  default), it is the packing policies that slow down: with half speed at the
  hard threshold, mean slowdown is 1.36 for energy-only, 1.24 for bin-packing
  and 1.02 for both spread and CEI-adaptive. The throttle levels are assumptions.
- The Philly trace is not redistributed here; `download_trace.py` retrieves it
  from the original CC-BY source.
- Reproduction fidelity: Table II (scheduler comparison) and the synthetic knee
  (`e5`, &lambda;=0.65) regenerate to the reported values, as does the energy
  column of Table III. Table III's loaded-phase &lambda;-bar, time-at-floor, and
  violation figures regenerate within ~1–3 points of the reported table and
  preserve every qualitative conclusion (the delivered operating point is
  insensitive to the clip floor and dead band).
