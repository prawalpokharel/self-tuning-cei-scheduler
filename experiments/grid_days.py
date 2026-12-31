"""Deferral over a year of ERCOT grid days, with average and marginal factors.
Not in the paper.

carbon_breakdown.py varies the workload on one grid day. This script also varies the
grid: the 49 trace days are each run on 73 grid days, every fifth day from December
2025 to November 2026 (data/ercot_15min_2025-12_2026-11.csv.gz, see download_ercot.py).
Deferral uses the same rule as run_all.py e2: training jobs wait up to 4 h while the
average carbon intensity is above that day's median. Work that runs past midnight sees
the grid of the days that follow.

Each run is then charged in two ways:
  - average factor:  emissions of all generation divided by all generation.
  - marginal factor: extra emissions per extra MWh of demand, by season and hour. It is
    the slope of hourly changes in emissions on hourly changes in demand, with changes
    in wind plus solar and in storage as controls. It therefore assumes that thermal
    plants meet the extra demand, and misses hours when wind or solar is being curtailed.

    python experiments/grid_days.py       # run from the repo root, about 1.5 minutes on 18 cores

Writes results/e12_grid_days.csv (one row per trace day x grid day).
"""
import datetime as dt
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from philly_adapter import load_philly, window_workload  # noqa: E402
from sim import CEI, EPOCH_H, Spread, run  # noqa: E402

DATA = 'data/ercot_15min_2025-12_2026-11.csv.gz'
# gCO2/kWh, as in Runall.py. ERCOT's "Other" is almost all battery discharge here:
# with 0 this file matches the 5-minute data in data/ for 2026-07-19.
EF = {'Coal': 820, 'Gas': 490, 'Gas-CC': 490, 'Biomass': 230, 'Solar': 48, 'Wind': 11,
      'Nuclear': 12, 'Hydro': 24, 'Other': 0}
SEASONS = ['Dec-Feb', 'Mar-May', 'Jun-Aug', 'Sep-Nov']
STEP = 5                 # every fifth day covers all weekdays and seasons
PER_INTERVAL = 3         # 5-minute epochs per 15-minute interval


def season(dates):
    return (pd.to_datetime(dates).dt.month % 12 // 3).to_numpy()


def average_factor(df):
    gen = df[list(EF)].clip(lower=0)
    return ((gen * pd.Series(EF)).sum(axis=1) / gen.sum(axis=1)).to_numpy()


def marginal_table(df):
    """Marginal factor (gCO2/kWh) by season (rows) and hour of day (columns), and R2."""
    gen = df[list(EF)].clip(lower=0)
    x = pd.DataFrame({'demand': gen.sum(axis=1) + df.WSL, 'renewable': df.Wind + df.Solar,
                      'storage': df.Other + df.WSL}).diff(4)
    y = (gen * pd.Series(EF)).sum(axis=1).diff(4)
    x['const'] = 1.0
    cell = season(df.date) * 24 + (df.interval // 4).clip(upper=23).to_numpy()
    table, fitted = np.zeros(96), np.zeros(len(df))
    for c in range(96):
        k = (cell == c) & y.notna().to_numpy()
        b = np.linalg.lstsq(x[k].to_numpy(), y[k].to_numpy(), rcond=None)[0]
        table[c], fitted[k] = b[0], x[k].to_numpy() @ b
    ok = y.notna()
    r2 = 1 - ((y - fitted)[ok] ** 2).sum() / ((y - y.mean())[ok] ** 2).sum()
    return table.reshape(4, 24), r2


def load_grid():
    df = pd.read_csv(DATA)
    table, r2 = marginal_table(df)
    hour = (df.interval // 4).clip(upper=23).to_numpy()
    starts = df.index[df.interval == 0].to_numpy()
    return df, average_factor(df), table[season(df.date), hour], starts, table, r2


GRID, AVG, MARG, STARTS, TABLE, R2 = load_grid()
ADAPTIVE = dict(lam=0.35, adaptive=True)


def factors(series, start, n):
    """Factor in each of n epochs from the start of a grid day."""
    return series[np.minimum(start + np.arange(n) // PER_INTERVAL, len(series) - 1)]


def one(task):
    """A run without deferral (start None, same on every grid day) or with it."""
    day, start, policy, jobs = task
    if start is None:
        r = run(policy, seed=0, jobs=jobs, record_power=True,
                **(ADAPTIVE if policy is CEI else {}))
    else:
        g = factors(AVG, start, 288 * 6)
        r = run(CEI, seed=0, jobs=jobs, record_power=True, carbon=True, carbon_fn=lambda t: g[int(t)],
                defer_thresh=np.median(AVG[start:start + 96]), **ADAPTIVE)
    assert r['jobs_unfinished'] == 0
    return (day, start, policy), (np.array(r['ts_power']), r['sla_viol'], r['jobs_done'])


def charge(power, start):
    """kWh and kg CO2 (average, marginal factor) of a power series on a grid day."""
    kwh = power * EPOCH_H / 1000
    return [kwh.sum()] + [float((kwh * factors(f, start, len(kwh))).sum()) / 1000 for f in (AVG, MARG)]


def two_way(t, n=5_000):
    """Mean of a trace day x grid day table; 95% interval over trace weeks and grid days."""
    rng = np.random.default_rng(0)
    week = pd.factorize(pd.to_datetime(t.index).to_period('W').astype(str))[0]
    hits = np.eye(week.max() + 1)[week]                    # trace day x week
    x, m = t.to_numpy(), []
    for _ in range(n):
        w = hits @ np.bincount(rng.integers(0, hits.shape[1], hits.shape[1]), minlength=hits.shape[1])
        g = np.bincount(rng.integers(0, x.shape[1], x.shape[1]), minlength=x.shape[1])
        m.append((x * w[:, None] * g).sum() / (w.sum() * g.sum()))
    lo, hi = np.percentile(m, [2.5, 97.5])
    return f"{x.mean():.1f} [{lo:.1f}, {hi:.1f}]"


def main():
    raw = load_philly()
    d = pd.read_csv('results/e10_capped_packing.csv')
    jobs = {day: window_workload(raw, dt.datetime.fromisoformat(day), seed=0)
            for day in sorted(d[d.part == 'all days'].day.unique())}
    grid = STARTS[::STEP]
    tasks = [(day, start, CEI, w) for day, w in jobs.items() for start in grid]
    tasks += [(day, None, p, w) for day, w in jobs.items() for p in (CEI, Spread)]
    with Pool() as pool:
        out = dict(pool.imap_unordered(one, tasks, chunksize=8))
    rows = []
    for day in jobs:
        for start in grid:
            row = dict(trace_day=day, grid_day=GRID.date[start])
            for label, key in (('spread', (day, None, Spread)), ('cei', (day, None, CEI)),
                               ('defer', (day, start, CEI))):
                power, viol, done = out[key]
                for k, v in zip(('kwh', 'kg_avg', 'kg_marg'), charge(power, start)):
                    row[f'{label}_{k}'] = v / done
                row[f'{label}_viol'] = viol
            rows.append(row)
    df = pd.DataFrame(rows)
    df.round(6).to_csv('results/e12_grid_days.csv', index=False)

    print(f"average factor over the year: mean {AVG.mean():.0f}, range {AVG.min():.0f} to {AVG.max():.0f} g/kWh")
    print(f"marginal factor by season and hour: mean {TABLE.mean():.0f}, "
          f"range {TABLE.min():.0f} to {TABLE.max():.0f} g/kWh, R2 {R2:.3f}")
    print(f"\n{len(jobs)} trace days x {len(grid)} grid days, mean [95% interval]")
    save = {}
    for k, name in (('kwh', 'energy'), ('kg_avg', 'carbon, average'), ('kg_marg', 'carbon, marginal')):
        for p in ('cei', 'defer'):
            save[name, p] = 100 * (1 - df[f'{p}_{k}'] / df[f'spread_{k}'])
        save[name, 'added'] = save[name, 'defer'] - save[name, 'cei']
    save['violations', 'added'] = df.defer_viol - df.cei_viol
    s = pd.DataFrame({' / '.join(k): v for k, v in save.items()})
    for c in s:
        print(f"{c:28s} {two_way(pd.concat([df[['trace_day', 'grid_day']], s[c].rename('v')], axis=1).pivot(index='trace_day', columns='grid_day', values='v'))}")
    print(f"violations: no deferral {df.cei_viol.mean():.1f}%, deferral {df.defer_viol.mean():.1f}%")

    m = s.groupby(df.grid_day).mean()
    for c in ('carbon, average / added', 'carbon, marginal / added'):
        q = m[c].quantile([0, .25, .5, .75, 1]).round(1).tolist()
        print(f"\n{c}, by grid day: min, quartiles, max {q}; above 0 on {(m[c] > 0).sum()} of {len(m)}")
        print(m[c].groupby(season(m.index.to_series())).mean().round(1).set_axis(SEASONS).to_dict())
    print("\n2026-07-19:", m.loc['2026-07-19'].round(1).to_dict())


if __name__ == '__main__':
    main()
