"""What deferral adds to CEI-adaptive's carbon saving. Not in the paper.

Carbon per job is energy per job times the mean carbon intensity of that energy, so
the change that deferral makes splits exactly into two parts on a log scale:
  - energy:    fewer kWh per job. This part is mostly the controller raising lambda
               when deferral cools the cluster (see carbon_controls.py).
  - intensity: the same kWh drawn when the grid is cleaner.
The script applies the split to the paper's 10 windows (results/e2_ercot_final.csv,
from `run_all.py e2`) and to the 49 trace days of capped_packing.py. All of them use
the one ERCOT day in data/, so they vary the workload and not the grid.

    python experiments/carbon_breakdown.py      # run from the repo root

Writes results/e11_carbon_days.csv (one row per trace day x policy).
"""
import datetime as dt
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from Runall import ercot_ci  # noqa: E402
from capped_packing import week_bootstrap  # noqa: E402
from philly_adapter import load_philly, window_workload  # noqa: E402
from sim import CEI, Spread, run  # noqa: E402

CI = ercot_ci()
BASE, DEFER = 'CEI-adaptive (no deferral)', 'CEI-adaptive + deferral'
POLICIES = {'spread': (Spread, {}),
            BASE: (CEI, dict(lam=0.35, adaptive=True)),
            DEFER: (CEI, dict(lam=0.35, adaptive=True, carbon=True,
                              defer_thresh=np.percentile(CI, 50)))}
METRICS = ['energy_per_job', 'carbon_per_job', 'sla_viol', 'wait_mean_min', 'jobs_unfinished']


def grid(epoch):
    return CI[min(int(epoch), 287)]


def one(task):
    day, jobs, policy = task
    cls, kw = POLICIES[policy]
    r = run(cls, seed=0, jobs=jobs, carbon_fn=grid, **kw)
    return dict(day=day, policy=policy, **{m: r[m] for m in METRICS})


def split(energy0, carbon0, energy1, carbon1):
    """Shares (%) of the change in carbon per job due to energy and to intensity."""
    total = np.log(carbon1 / carbon0)
    part = np.log(energy1 / energy0)
    return 100 * part / total, 100 * (total - part) / total


def summary(energy, carbon, viol):
    """Per-row savings vs. spread (%), and violation rates."""
    e, c = (100 * (1 - x.div(x['spread'], axis=0)) for x in (energy, carbon))
    return pd.DataFrame({'carbon, no deferral': c[BASE], 'carbon, deferral': c[DEFER],
                         'added carbon': c[DEFER] - c[BASE], 'added energy': e[DEFER] - e[BASE],
                         'viol, no deferral': viol[BASE], 'viol, deferral': viol[DEFER],
                         'added viol': viol[DEFER] - viol[BASE]})


def ratio_of_means(energy, carbon):
    e, c = energy.mean(), carbon.mean()
    shares = split(e[BASE], c[BASE], e[DEFER], c[DEFER])
    for p in (BASE, DEFER):
        print(f"{p:28s} energy saving {100 * (1 - e[p] / e['spread']):.1f}%  "
              f"carbon saving {100 * (1 - c[p] / c['spread']):.1f}%")
    print(f"share of the added carbon saving: energy {shares[0]:.0f}%, intensity {shares[1]:.0f}%")


def main():
    raw = load_philly()
    d = pd.read_csv('results/e10_capped_packing.csv')
    days = sorted(d[d.part == 'all days'].day.unique())
    tasks = [(day, w, p) for day in days for w in
             [window_workload(raw, dt.datetime.fromisoformat(day), seed=0)] for p in POLICIES]
    tasks.sort(key=lambda t: t[2] == 'spread')
    with Pool() as pool:
        df = pd.DataFrame(pool.map(one, tasks, chunksize=1))
    df = df.sort_values(['day', 'policy']).reset_index(drop=True)
    df.to_csv('results/e11_carbon_days.csv', index=False)

    e2 = pd.read_csv('results/e2_ercot_final.csv')
    paper = [e2.pivot(index='seed', columns='scheduler', values=m)
             for m in ('energy_per_job', 'carbon_per_job', 'sla_viol')]
    print("paper's 10 windows, ratio of means")
    ratio_of_means(*paper[:2])
    s = summary(*paper).groupby(lambda seed: (10, 11, 12, 17, 18)[seed // 10]).mean()
    print("\nby trace day in October 2017 (mean of 2 subsamples)\n" + s.round(1).to_string())
    half = 2.776 * s.std(ddof=1) / 5 ** 0.5                  # 95% t interval, 5 trace days
    for k in s:
        print(f"{k:20s} {s[k].mean():.1f} [{s[k].mean() - half[k]:.1f}, {s[k].mean() + half[k]:.1f}]")

    many = [df.pivot(index='day', columns='policy', values=m)
            for m in ('energy_per_job', 'carbon_per_job', 'sla_viol')]
    print(f"\n{len(days)} trace days, ratio of means")
    ratio_of_means(*many[:2])
    s = summary(*many)
    print("\nmean of daily values [95% interval over weeks]")
    for k in s:
        print(f"{k:20s} {week_bootstrap(s[k])}")
    a = s['added carbon']
    print(f"deferral lowers carbon on {(a > 0).sum()} of {len(a)} days; "
          f"quartiles of the added saving {a.quantile([.25, .5, .75]).round(1).tolist()}")


if __name__ == '__main__':
    main()
