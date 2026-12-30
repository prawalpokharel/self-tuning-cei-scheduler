"""Energy comparison when migrations and node restarts are not free.

The paper's model charges nothing for a migration, for bringing an empty node
back, or for an empty node's standby draw. This script adds
  - migration energy, node-start energy and standby power. These do not change
    any scheduling decision, so they are applied to the run's counters.
  - migration downtime: progress lost per move while the GPUs stay held. This
    does change the run, so it is simulated.
The cost levels are assumptions, not measurements of migration energy. It
is charged per move or per GPU moved, because the policies move jobs of very
different sizes and the choice of unit changes the comparison.

    python experiments/migration_costs.py       # run from the repo root

Writes results/e9_migration_costs.csv (one row per window x downtime x policy).
"""
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import pandas as pd  # noqa: E402
from Runall import WINDOWS, workloads  # noqa: E402
from capped_packing import CappedPacking  # noqa: E402
from philly_adapter import load_philly  # noqa: E402
from sim import CEI, EPOCH_H, BinPacking, Cluster, EnergyOnly, Spread, run  # noqa: E402

DOWNTIME_MIN = [0.0, 5.0]       # whole epochs, so no rounding
# label: (Wh per migration, Wh per GPU migrated, Wh per node start, W per empty node)
# 2, 5 and 10 Wh/GPU: a move of 28 to 141 s at peak node power (1500 W / 8 GPUs) is
# 1.5 to 7.3 Wh/GPU. The times are for V100 jobs in Singularity (arXiv:2202.07848,
# Table 5). The other levels are far above that range, as stress tests.
COSTS = {'free (paper)': (0, 0, 0, 0), '2 Wh/GPU migrated': (0, 2, 0, 0),
         '5 Wh/GPU migrated': (0, 5, 0, 0), '10 Wh/GPU migrated': (0, 10, 0, 0),
         '25 Wh/migration': (25, 0, 0, 0),
         '100 Wh/migration': (100, 0, 0, 0), '25 Wh/GPU migrated': (0, 25, 0, 0),
         '50 Wh/GPU migrated': (0, 50, 0, 0), '100 Wh/node start': (0, 0, 100, 0),
         '100 W standby': (0, 0, 0, 100),
         '300 W standby': (0, 0, 0, 300), '550 W (left on)': (0, 0, 0, 550)}
COUNTS = ['migrations_per_job', 'gpus_migrated_per_job', 'node_starts_per_job',
          'empty_node_h_per_job']
POLICIES = {'spread': (Spread, {}), 'bin-packing': (BinPacking, {}),
            'energy-only': (EnergyOnly, {}),
            'capped-5': (CappedPacking, dict(cap=5)),
            'CEI-static-0.65': (CEI, dict(lam=0.65)),
            'CEI-adaptive': (CEI, dict(lam=0.35, adaptive=True))}


def one(task):
    i, jobs, down, policy = task
    cls, kw = POLICIES[policy]
    r = run(cls, seed=(i // 2) * 10 + i % 2, jobs=jobs,
            cluster=Cluster(migration_downtime_min=down), **kw)
    n = r['jobs_done']
    return dict(window=i, downtime_min=down, policy=policy, jobs_done=n,
                jobs_unfinished=r['jobs_unfinished'],
                energy_per_job=r['energy_per_job'], sla_viol=r['sla_viol'],
                migrations_per_job=r['migrations'] / n,
                gpus_migrated_per_job=r['gpus_migrated'] / n,
                node_starts_per_job=r['node_starts'] / n,
                empty_node_h_per_job=r['empty_node_epochs'] * EPOCH_H / n)


def main():
    ws = workloads(load_philly())
    tasks = [(i, ws[w], down, p) for down in DOWNTIME_MIN
             for i, w in enumerate(WINDOWS) for p in POLICIES]
    with Pool() as pool:
        df = pd.DataFrame(pool.map(one, tasks, chunksize=2))
    df.to_csv('results/e9_migration_costs.csv', index=False)

    print(df.groupby(['downtime_min', 'policy'], sort=False).mean(numeric_only=True)
          .drop(columns='window').round(2).to_string())
    for down in DOWNTIME_MIN:
        d = df[df.downtime_min == down].set_index(['policy', 'window'])
        print(f"\nEnergy saving vs. spread (%), {down:g} min downtime per migration"
              "\nratio of means (windows of 10 with a saving) [95% t interval of day savings]")
        for label, cost in COSTS.items():
            e = (d['energy_per_job'] + (d[COUNTS] * list(cost)).sum(axis=1)).unstack('window')
            save = 100 * (1 - e.mean(axis=1) / e.loc['spread'].mean())
            wins = (e < e.loc['spread']).sum(axis=1)
            day = (100 * (1 - e / e.loc['spread'])).T.groupby(lambda w: w // 2).mean()
            half = 2.776 * day.std(ddof=1) / 5 ** 0.5     # 95% t interval, 5 trace days
            print(f"{label:20s}", *(f"{p} {save[p]:.1f} ({wins[p]}) "
                                    f"[{day[p].mean() - half[p]:.1f}, {day[p].mean() + half[p]:.1f}]"
                                    for p in POLICIES if p != 'spread'), sep='  ')
    # capped-5 migrates about as often as spread, so it has no meaningful break-even
    print("\nBreak-even vs. spread, no downtime (Wh, ratio of means; point estimates only)")
    m = df[df.downtime_min == 0].groupby('policy')[['energy_per_job'] + COUNTS].mean()
    d = m - m.loc['spread']
    for unit in COUNTS[:2]:
        print(f"{unit:22s}", *(f"{p} {-d.energy_per_job[p] / d[unit][p]:.0f}"
                               for p in POLICIES if p not in ('spread', 'capped-5')), sep='  ')


if __name__ == '__main__':
    main()
