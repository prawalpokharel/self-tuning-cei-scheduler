"""Queue delay and slowdown next to the SLA-violation rate.

The SLA metric marks every job on a node above the soft thermal threshold, so
policies that pack nodes score badly by construction. This script measures what
jobs experience: time waiting to start, and slowdown (turnaround / ideal
runtime). It sweeps
  - load:     target trace load as a multiple of the paper's (0.35 utilization).
              Oct 10 and 18 have too few jobs for 2x, so they use every job.
  - throttle: speed a node loses at the hard threshold, linear from the soft
              one. 0 is the paper's model, where heat costs jobs no time. The
              non-zero values are assumptions, and they penalize packing for
              the same reason the SLA metric does.

    python experiments/service_metrics.py       # run from the repo root

Writes results/e8_service_metrics.csv (one row per window x setting x policy).
"""
import datetime as dt
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import pandas as pd  # noqa: E402
from Runall import WINDOWS  # noqa: E402
from capped_packing import CappedPacking  # noqa: E402
from philly_adapter import load_philly, window_workload  # noqa: E402
from sim import CEI, BinPacking, Cluster, EnergyOnly, Spread, run  # noqa: E402

BASE_GPU_MIN = 0.35 * 320 * 24 * 60      # window_workload's default target
SETTINGS = [(1.0, 0.0), (2.0, 0.0), (1.0, 0.15), (1.0, 0.25), (1.0, 0.5)]  # (load, throttle)
POLICIES = {'bin-packing': (BinPacking, {}), 'spread': (Spread, {}),
            'energy-only': (EnergyOnly, {}),
            'capped-5': (CappedPacking, dict(cap=5)),
            'CEI-adaptive': (CEI, dict(lam=0.35, adaptive=True))}
METRICS = ['energy_per_job', 'sla_viol', 'sla_viol_gpu_h', 'wait_mean_min', 'wait_p95_min',
           'slowdown_mean', 'slowdown_p95', 'jobs_done', 'jobs_unfinished']


def one(task):
    i, jobs, load, throttle, policy = task
    cls, kw = POLICIES[policy]
    r = run(cls, seed=(i // 2) * 10 + i % 2, jobs=jobs,
            cluster=Cluster(throttle=throttle), **kw)
    return dict(window=i, load=load, throttle=throttle, policy=policy,
                **{m: r[m] for m in METRICS})


def main():
    raw = load_philly()
    ws = {(i, load): window_workload(raw, dt.datetime(2017, 10, d), seed=ss,
                                     target_gpu_min=load * BASE_GPU_MIN)
          for i, (d, ss) in enumerate(WINDOWS) for load in {s[0] for s in SETTINGS}}
    tasks = [(i, ws[i, load], load, th, p) for load, th in SETTINGS
             for i in range(len(WINDOWS)) for p in POLICIES]
    with Pool() as pool:
        df = pd.DataFrame(pool.map(one, tasks, chunksize=2))
    df.to_csv('results/e8_service_metrics.csv', index=False)
    print(df.groupby(['load', 'throttle', 'policy'], sort=False)[METRICS]
          .mean().round(2).to_string())


if __name__ == '__main__':
    main()
