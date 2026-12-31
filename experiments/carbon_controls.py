"""Where deferral's saving comes from, and how it compares with packing. Not in the paper.

Runs on the paper's 10 windows (grid day 2026-07-19, as in run_all.py e2) and on the 49
trace days x 15 grid days (every 25th day of the year in grid_days.py):
  - capped-5, with and without deferral: does a simple packing rule save more carbon?
  - lambda held: CEI-adaptive defers, but its energy weight follows the path it took
    without deferral. The difference is what the controller adds by reacting.
  - signal 12 h off: the same rule reads the grid 12 hours later, so jobs are held back
    at the wrong times (and for somewhat less time). Carbon is still that of the true grid.

It also bounds the effect of curtailment. When wind or solar is being curtailed, extra
demand adds almost no emissions, which the marginal factors of grid_days.py miss. ERCOT's
fuel data does not show curtailment, so the bound sets the marginal factor to 0 in the 5, 10
or 20% of the year's intervals with the highest share of wind and solar.

    python experiments/carbon_controls.py     # run from the repo root

Writes results/e13_carbon_controls.csv (one row per trace day x grid day x policy).
"""
import datetime as dt
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from Runall import WINDOWS, ercot_ci, workloads  # noqa: E402
from capped_packing import CappedPacking  # noqa: E402
from grid_days import ADAPTIVE, AVG, EF, GRID, MARG, STARTS, factors, two_way  # noqa: E402
from philly_adapter import load_philly, window_workload  # noqa: E402
from sim import CEI, EPOCH_H, Spread, run  # noqa: E402

STEP, HALF_DAY, EPOCHS = 25, 48, 288 * 6      # grid days, 15-minute intervals, epochs
COLS = ['energy', 'carbon, average', 'carbon, marginal']
CURTAILED = [5, 10, 20]                       # % of intervals with a marginal factor of 0


def curtailed_marginal(pct):
    """Marginal factor with 0 in the pct% of intervals with the most wind and solar."""
    gen = GRID[list(EF)].clip(lower=0)
    share = ((gen.Wind + gen.Solar) / gen.sum(axis=1)).to_numpy()
    return np.where(share >= np.percentile(share, 100 - pct), 0.0, MARG)


class RecordingCEI(CEI):
    """CEI-adaptive that appends its lambda after every epoch to `path`."""
    def __init__(self, cl, seed=0, path=None, **kw):
        super().__init__(cl, seed, **kw)
        self.path = path

    def recalibrate(self, T):
        super().recalibrate(T)
        self.path.append(self.lam)


class ReplayCEI(RecordingCEI):
    """CEI whose lambda follows a recorded path and ignores its own temperatures."""
    epoch = 0

    def recalibrate(self, T):
        self.lam = self.path[min(self.epoch, len(self.path) - 1)]
        self.epoch += 1


class CappedDefer(CappedPacking):
    def wants_defer(self, job, epoch, g):
        return job.deferrable and g(epoch) > self.kw['defer_thresh']


def signals(part, start):
    """Per-epoch average factor, marginal factor and 12-hour-off signal, and the threshold."""
    if part == 'paper':
        ci = ercot_ci()
        epoch = np.minimum(np.arange(EPOCHS), 287)
        return ci[epoch], np.full(EPOCHS, np.nan), ci[(epoch + 144) % 288], np.percentile(ci, 50)
    return (factors(AVG, start, EPOCHS), factors(MARG, start, EPOCHS),
            factors(AVG, start + HALF_DAY, EPOCHS), np.median(AVG[start:start + 96]))


def one(task):
    part, day, sub, seed, start, jobs = task
    avg, marg, off, thresh = signals(part, start)
    zeroed = {} if part == 'paper' else {p: factors(curtailed_marginal(p), start, EPOCHS) for p in CURTAILED}
    path, rows = [], []

    def go(policy, cls, signal=avg, **kw):
        r = run(cls, seed=seed, jobs=jobs, record_power=True, carbon_fn=lambda t: signal[int(t)], **kw)
        assert r['jobs_unfinished'] == 0
        kwh = np.array(r['ts_power']) * EPOCH_H / 1000 / r['jobs_done']
        n = len(kwh)
        rows.append(dict(part=part, trace_day=day, subsample=sub,
                         grid_day='2026-07-19' if part == 'paper' else GRID.date[start], policy=policy,
                         kwh=kwh.sum(), kg_avg=(kwh * avg[:n]).sum() / 1000,
                         kg_marg=(kwh * marg[:n]).sum() / 1000, sla_viol=r['sla_viol'],
                         wait_mean_min=r['wait_mean_min'], slowdown_mean=r['slowdown_mean'],
                         **{f'kg_marg_curt{p}': (kwh * z[:n]).sum() / 1000 for p, z in zeroed.items()}))

    defer = dict(carbon=True, defer_thresh=thresh)
    go('spread', Spread)
    go('CEI-adaptive', RecordingCEI, path=path, **ADAPTIVE)
    go('CEI-adaptive + deferral', CEI, **defer, **ADAPTIVE)
    go('  lambda held', ReplayCEI, path=path, **defer, **ADAPTIVE)
    go('  signal 12 h off', CEI, signal=off, **defer, **ADAPTIVE)
    go('capped-5', CappedPacking, cap=5)
    go('capped-5 + deferral', CappedDefer, cap=5, defer_thresh=thresh)
    return rows


def main():
    raw = load_philly()
    d = pd.read_csv('results/e10_capped_packing.csv')
    ws = workloads(raw)
    tasks = [('paper', f'2017-10-{w[0]}', w[1], (i // 2) * 10 + w[1], 0, ws[w])
             for i, w in enumerate(WINDOWS)]
    for day in sorted(d[d.part == 'all days'].day.unique()):
        jobs = window_workload(raw, dt.datetime.fromisoformat(day), seed=0)
        tasks += [('year', day, 0, 0, start, jobs) for start in STARTS[::STEP]]
    with Pool() as pool:
        df = pd.DataFrame([r for rows in pool.imap(one, tasks, chunksize=4) for r in rows])
    df.round(6).to_csv('results/e13_carbon_controls.csv', index=False)

    order = list(dict.fromkeys(df.policy))
    service = ['sla_viol', 'wait_mean_min', 'slowdown_mean']
    m = df.groupby(['part', 'policy'])[['kwh', 'kg_avg', 'kg_marg'] + service].mean()
    for part in ('paper', 'year'):
        t = m.loc[part].loc[order]
        t[['kwh', 'kg_avg', 'kg_marg']] = 100 * (1 - t[['kwh', 'kg_avg', 'kg_marg']] / t.loc['spread', ['kwh', 'kg_avg', 'kg_marg']])
        print(f"\n{part}: saving vs. spread (%, ratio of means) and service\n{t.round(2).to_string()}")

    y = df[df.part == 'year'].pivot(index=['trace_day', 'grid_day'], columns='policy')
    save = {c: 100 * (1 - y[k].div(y[k]['spread'], axis=0)) for c, k in zip(COLS, ('kwh', 'kg_avg', 'kg_marg'))}
    print("\nyear: mean of trace day x grid day values [95% interval]")
    pairs = [(p, None) for p in order[1:]] + [
        ('CEI-adaptive + deferral', 'CEI-adaptive'), ('  lambda held', 'CEI-adaptive'),
        ('  signal 12 h off', 'CEI-adaptive'), ('capped-5 + deferral', 'capped-5')]
    for p, base in pairs:
        out = [f"{c} {two_way((save[c][p] - (save[c][base] if base else 0)).unstack())}" for c in COLS]
        v = y.sla_viol[p] - y.sla_viol[base or 'spread']
        print(f"{p.strip() + (' minus ' + base if base else ''):42s}", *out, f"violations {two_way(v.unstack())}", sep='  ')

    print("\nadded by deferral, marginal factor, with 0 in the windiest and sunniest intervals (points)")
    for pct in CURTAILED:
        s = 100 * (1 - y[f'kg_marg_curt{pct}'].div(y[f'kg_marg_curt{pct}']['spread'], axis=0))
        print(f"{pct:3d}% of intervals:", *(f"{b} {two_way((s[p] - s[b]).unstack())}" for p, b in
              (('CEI-adaptive + deferral', 'CEI-adaptive'), ('capped-5 + deferral', 'capped-5'))), sep='  ')


if __name__ == '__main__':
    main()
