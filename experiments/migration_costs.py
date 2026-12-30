"""Energy comparison when migrations and node restarts are not free.

The paper's model charges nothing for a migration, for bringing an empty node
back, or for an empty node's standby draw. This script adds
  - migration energy, node-start energy and standby power. These do not change
    any scheduling decision, so they are applied to the run's counters.
  - migration downtime: progress lost per move while the GPUs stay held. This
    does change the run, so it is simulated.
The cost levels are illustrative assumptions, not measurements. The break-even
column needs none of them: it is the energy per migration at which a policy's
saving over spread disappears.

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
from philly_adapter import load_philly  # noqa: E402
from sim import CEI, EPOCH_H, BinPacking, Cluster, EnergyOnly, Spread, run  # noqa: E402

DOWNTIME_MIN = [0.0, 1.0, 5.0]
# label: (Wh per migration, Wh per node start, W standby per empty node)
COSTS = {'free (paper)': (0, 0, 0), 'migration 25 Wh': (25, 0, 0),
         'migration 100 Wh': (100, 0, 0), 'node start 100 Wh': (0, 100, 0),
         'standby 100 W': (0, 0, 100), 'all: 25 Wh, 100 Wh, 100 W': (25, 100, 100)}
POLICIES = {'spread': (Spread, {}), 'bin-packing': (BinPacking, {}),
            'energy-only': (EnergyOnly, {}),
            'CEI-static-0.65': (CEI, dict(lam=0.65)),
            'CEI-adaptive': (CEI, dict(lam=0.35, adaptive=True))}


def one(task):
    i, jobs, down, policy = task
    cls, kw = POLICIES[policy]
    r = run(cls, seed=(i // 2) * 10 + i % 2, jobs=jobs,
            cluster=Cluster(migration_downtime_min=down), **kw)
    n = r['jobs_done']
    return dict(window=i, downtime_min=down, policy=policy, jobs_done=n,
                energy_per_job=r['energy_per_job'], sla_viol=r['sla_viol'],
                migrations_per_job=r['migrations'] / n,
                node_starts_per_job=r['node_starts'] / n,
                empty_node_h_per_job=r['empty_node_epochs'] * EPOCH_H / n)


def main():
    ws = workloads(load_philly())
    tasks = [(i, ws[w], down, p) for down in DOWNTIME_MIN
             for i, w in enumerate(WINDOWS) for p in POLICIES]
    with Pool() as pool:
        df = pd.DataFrame(pool.map(one, tasks, chunksize=2))
    df.to_csv('results/e9_migration_costs.csv', index=False)

    m = df.groupby(['downtime_min', 'policy'], sort=False).mean(numeric_only=True)
    print(m.drop(columns='window').round(2).to_string())
    for down in DOWNTIME_MIN:
        g = m.loc[down]
        table = pd.DataFrame({label: g['energy_per_job'] + cm * g['migrations_per_job']
                              + cs * g['node_starts_per_job'] + w * g['empty_node_h_per_job']
                              for label, (cm, cs, w) in COSTS.items()})
        save = 100 * (1 - table / table.loc['spread'])
        d = g.loc['spread'] - g
        save['break-even Wh/migration'] = d['energy_per_job'] / -d['migrations_per_job']
        print(f"\nEnergy saving vs. spread (%), downtime {down:g} min per migration")
        print(save.drop('spread').round(1).T.to_string())


if __name__ == '__main__':
    main()
