"""A simple thermal-aware baseline, and more trace days (audit addition, not in the paper).

CappedPacking places a job on the fullest node that ends at or below CAP GPUs, else
on the emptiest node. It never migrates by itself. Steady-state temperature in
sim.py is 1.08 x utilization, so the soft threshold (0.78) is reached at 5.78 GPUs;
CAP = 5 follows from that and is not tuned. Caps 4 and 6 are shown for sensitivity.
CappedCEI gives CEI the same cap as a placement filter, to separate the effect of the
cap from the effect of the CEI score.

    python experiments/capped_packing.py        # run from the repo root

Writes results/e10_capped_packing.csv: the paper's 10 windows and every trace day
with enough work for the 0.35 load target and at least 200 sampled jobs (49 of 60).
"""
import datetime as dt
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from Runall import WINDOWS  # noqa: E402
from philly_adapter import load_philly, window_workload  # noqa: E402
from sim import CEI, Cluster, Scheduler, Spread, fit_nodes, run  # noqa: E402


class CappedPacking(Scheduler):
    name = 'capped-packing'

    def place(self, job, used, T):
        f = fit_nodes(job.demand, used, self.cl)
        outside = f[~np.isin(f, self.cl.tier)]
        if self.kw.get('avoid_central') and len(outside):
            f = outside
        if len(f) == 0:
            return -1
        ok = f[used[f] + job.demand <= self.kw['cap'] + 1e-9]
        return ok[np.argmax(used[ok])] if len(ok) else f[np.argmin(used[f])]


class CappedCEI(CEI):
    def place(self, job, used, T, g_epoch=None):
        ok = self.cl.avail & (used + job.demand <= 5 + 1e-9)
        if not ok.any():
            return super().place(job, used, T, g_epoch)
        avail, self.cl.avail = self.cl.avail, ok
        try:
            return super().place(job, used, T, g_epoch)
        finally:
            self.cl.avail = avail


POLICIES = {'spread': (Spread, {}), 'CEI-adaptive': (CEI, dict(lam=0.35, adaptive=True)),
            'capped-4': (CappedPacking, dict(cap=4)), 'capped-5': (CappedPacking, dict(cap=5)),
            'capped-6': (CappedPacking, dict(cap=6)),
            'capped-5 avoiding central': (CappedPacking, dict(cap=5, avoid_central=True)),
            'CEI-static-0.65 + cap 5': (CappedCEI, dict(lam=0.65)),
            'CEI-adaptive + cap 5': (CappedCEI, dict(lam=0.35, adaptive=True))}


def one(task):
    part, day, sub, jobs, policy = task
    cls, kw = POLICIES[policy]
    r = run(cls, seed=0, jobs=jobs, **kw)
    f = run(cls, seed=0, jobs=jobs, fail_epoch=144, **kw)
    racks = [f] + [run(cls, seed=0, jobs=jobs, fail_epoch=144, cluster=Cluster(
        fail_nodes=tuple(range(8 * k, 8 * k + 8))), **kw) for k in range(1, 5)] if part == 'paper' else []
    return dict(part=part, day=day, subsample=sub, policy=policy, n_jobs=len(jobs),
                energy_per_job=r['energy_per_job'], sla_viol=r['sla_viol'],
                sla_viol_gpu_h=r['sla_viol_gpu_h'],
                empty_node_h_per_job=r['empty_node_epochs'] / 12 / r['jobs_done'],
                migrations_per_job=r['migrations'] / r['jobs_done'], wait_mean_min=r['wait_mean_min'],
                jobs_unfinished=r['jobs_unfinished'],
                central_jobs_lost=f['jobs_lost'], central_gpu_h_lost=f['gpu_h_lost'],
                any_rack_jobs_lost=np.mean([x['jobs_lost'] for x in racks]) if racks else None,
                any_rack_gpu_h_lost=np.mean([x['gpu_h_lost'] for x in racks]) if racks else None)


def main():
    raw = load_philly()
    sets = [('paper', dt.datetime(2017, 10, d), ss) for d, ss in WINDOWS]
    first, last = (f(j[0] for j in raw).date() for f in (min, max))
    work = {}
    for s, g, d in raw:
        work[s.date()] = work.get(s.date(), 0) + g * min(d, 1440)
    day = dt.datetime.combine(first, dt.time())
    while day.date() <= last:
        if work.get(day.date(), 0) >= 0.35 * 320 * 1440:
            sets.append(('all days', day, 0))
        day += dt.timedelta(days=1)
    jobs = [(p, d, s, window_workload(raw, d, seed=s)) for p, d, s in sets]
    tasks = [(p, d.date().isoformat(), s, w, pol) for p, d, s, w in jobs
             if p == 'paper' or len(w) >= 200 for pol in POLICIES]
    tasks.sort(key=lambda t: 'CEI' not in t[4])
    with Pool() as pool:
        df = pd.DataFrame(pool.map(one, tasks, chunksize=1))
    df = df.sort_values(['part', 'day', 'subsample', 'policy']).reset_index(drop=True)
    df.to_csv('results/e10_capped_packing.csv', index=False)
    for part, d in df.groupby('part', sort=False):
        m = d.groupby('policy').mean(numeric_only=True).drop(columns=['subsample', 'n_jobs'])
        m.insert(0, 'saving_%', 100 * (1 - m.energy_per_job / m.energy_per_job['spread']))
        print(f"\n{part}: {d.groupby(['day', 'subsample']).ngroups} windows\n{m.round(2).to_string()}")


if __name__ == '__main__':
    main()
