"""Deferral on four days of continuous arrivals. Not in the paper.

The other experiments start with an empty cluster, submit one day of jobs and let them
drain, so part of each run is the empty start and the tail. Here four consecutive trace
days are submitted without a break: 7 separate blocks of the 49 trace days, on the 15 grid
days of carbon_controls.py and the days that follow each. Deferral compares each hour with
the median carbon intensity of its own day.

    python experiments/multi_day.py     # run from the repo root

Writes results/e15_multi_day.csv (one row per block x grid day x policy).
"""
import datetime as dt
import os
import sys
from dataclasses import replace
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from capped_packing import CappedPacking  # noqa: E402
from carbon_controls import COLS, STEP, CappedDefer  # noqa: E402
from grid_days import ADAPTIVE, AVG, GRID, MARG, STARTS, factors, two_way  # noqa: E402
from philly_adapter import load_philly, window_workload  # noqa: E402
from sim import CEI, EPOCH_H, Spread, run  # noqa: E402

DAYS, DAY = 4, 288
DEFER = dict(carbon=True, defer_thresh=0.0, **ADAPTIVE)
POLICIES = {'spread': (Spread, {}), 'CEI-adaptive': (CEI, ADAPTIVE), 'CEI-adaptive + deferral': (CEI, DEFER),
            'capped-5': (CappedPacking, dict(cap=5)),
            'capped-5 + deferral': (CappedDefer, dict(cap=5, defer_thresh=0.0))}


def blocks(days):
    """Non-overlapping runs of DAYS consecutive dates (sorted ISO strings)."""
    out, cur = [], []
    for d in map(dt.date.fromisoformat, days):
        cur = cur + [d] if cur and (d - cur[-1]).days == 1 else [d]
        if len(cur) == DAYS:
            out.append(cur)
            cur = []
    return out


def continuous(raw, block):
    """Jobs of consecutive days, each day sampled as in window_workload, on one clock."""
    jobs = []
    for k, day in enumerate(block):
        for j in window_workload(raw, dt.datetime.combine(day, dt.time()), seed=0):
            jobs.append(replace(j, jid=len(jobs), arrival=j.arrival + k * DAY))
    return jobs


def excess(start, n):
    """Average factor minus the median of its own grid day, for n epochs."""
    day = np.searchsorted(STARTS, np.arange(len(AVG)), side='right') - 1
    median = pd.Series(AVG).groupby(day).transform('median').to_numpy()
    return factors(AVG - median, start, n)


def one(task):
    block, start, jobs, policy = task
    cls, kw = POLICIES[policy]
    horizon = DAYS * DAY
    signal = excess(start, horizon * 6)
    r = run(cls, seed=0, jobs=jobs, horizon=horizon, record_power=True,
            carbon_fn=lambda t: signal[int(t)], **kw)
    assert r['jobs_unfinished'] == 0
    kwh = np.array(r['ts_power']) * EPOCH_H / 1000 / r['jobs_done']
    return dict(block=block[0].isoformat(), grid_day=GRID.date[start], policy=policy, kwh=kwh.sum(),
                kg_avg=(kwh * factors(AVG, start, len(kwh))).sum() / 1000,
                kg_marg=(kwh * factors(MARG, start, len(kwh))).sum() / 1000,
                sla_viol=r['sla_viol'], wait_mean_min=r['wait_mean_min'], slowdown_mean=r['slowdown_mean'])


def main():
    raw = load_philly()
    d = pd.read_csv('results/e10_capped_packing.csv')
    bs = blocks(sorted(d[d.part == 'all days'].day.unique()))
    tasks = [(b, start, jobs, p) for b in bs for jobs in [continuous(raw, b)]
             for start in STARTS[::STEP] for p in POLICIES]
    tasks.sort(key=lambda t: 'CEI' not in t[3])
    with Pool() as pool:
        df = pd.DataFrame(pool.map(one, tasks, chunksize=1))
    df = df.sort_values(['block', 'grid_day', 'policy']).reset_index(drop=True)
    df.round(6).to_csv('results/e15_multi_day.csv', index=False)

    y = df.pivot(index=['block', 'grid_day'], columns='policy')
    print(f"{len(bs)} blocks of {DAYS} days x {df.grid_day.nunique()} grid days, mean [95% interval over weeks and grid days]")
    save = {c: 100 * (1 - y[k].div(y[k]['spread'], axis=0)) for c, k in zip(COLS, ('kwh', 'kg_avg', 'kg_marg'))}
    for p, base in [(p, 'spread') for p in list(POLICIES)[1:]] + [
            ('CEI-adaptive + deferral', 'CEI-adaptive'), ('capped-5 + deferral', 'capped-5')]:
        print(f"{p} minus {base}:", *(f"{c} {two_way((save[c][p] - save[c][base]).unstack())}" for c in COLS),
              f"violations {two_way((y.sla_viol[p] - y.sla_viol[base]).unstack())}", sep='  ')
    print(df.groupby('policy')[['sla_viol', 'wait_mean_min', 'slowdown_mean']].mean().round(2).to_string())


if __name__ == '__main__':
    main()
