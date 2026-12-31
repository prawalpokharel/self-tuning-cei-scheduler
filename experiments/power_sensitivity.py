"""Do the savings depend on the assumed power and thermal constants? Not in the paper.

Repeats the 49 trace days of capped_packing.py with one constant changed at a time:
idle power of an active node, the exponent of the power curve, and the thermal
thresholds. The 5-GPU cap is kept, although a higher soft threshold would allow 6.

    python experiments/power_sensitivity.py     # run from the repo root

Writes results/e14_power_sensitivity.csv (one row per setting x trace day x policy).
"""
import datetime as dt
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import pandas as pd  # noqa: E402
from capped_packing import POLICIES, week_bootstrap  # noqa: E402
from philly_adapter import load_philly, window_workload  # noqa: E402
from sim import Cluster, run  # noqa: E402

SETTINGS = {'model as published': {}, 'idle 300 W': dict(p_idle=300.0), 'idle 800 W': dict(p_idle=800.0),
            'exponent 0.7': dict(k=0.7), 'exponent 1.0': dict(k=1.0),
            'thresholds 0.70 / 0.84': dict(soft_T=0.70, hard_T=0.84),
            'thresholds 0.85 / 0.92': dict(soft_T=0.85, hard_T=0.92)}
NAMES = ['spread', 'CEI-adaptive', 'CEI-adaptive + cap 5', 'CEI-static-0.65 + cap 5', 'capped-5', 'capped-6']


def one(task):
    setting, day, jobs, policy = task
    cls, kw = POLICIES[policy]
    r = run(cls, seed=0, jobs=jobs, cluster=Cluster(**SETTINGS[setting]), **kw)
    return dict(setting=setting, day=day, policy=policy,
                energy_per_job=r['energy_per_job'], sla_viol=r['sla_viol'])


def main():
    raw = load_philly()
    d = pd.read_csv('results/e10_capped_packing.csv')
    jobs = {day: window_workload(raw, dt.datetime.fromisoformat(day), seed=0)
            for day in sorted(d[d.part == 'all days'].day.unique())}
    tasks = [(s, day, w, p) for s in SETTINGS for day, w in jobs.items() for p in NAMES]
    with Pool() as pool:
        df = pd.DataFrame(pool.map(one, tasks, chunksize=2))
    df.to_csv('results/e14_power_sensitivity.csv', index=False)
    print("difference from spread: mean of daily values [95% interval over weeks]")
    for s, t in df.groupby('setting', sort=False):
        t = t.pivot(index='day', columns='policy')
        e, v = t.energy_per_job, t.sla_viol
        print(f"\n{s}: spread violations {v.spread.mean():.1f}%")
        for p in NAMES[1:]:
            print(f"  {p:26s} saving % {week_bootstrap(100 * (1 - e[p] / e.spread))}"
                  f"  violations, points {week_bootstrap(v[p] - v.spread)}")


if __name__ == '__main__':
    main()
