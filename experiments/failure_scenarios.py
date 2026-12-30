"""Failures the scheduler was not designed around (extends e4b).

e4b fails exactly the high-centrality tier that CEI avoids. This script fails
the same number of nodes (8 of 40) at the same epoch, but also as
  - rack:   each of the four contiguous 8-node racks outside the central tier
  - random: eight nodes drawn uniformly from the whole cluster (5 draws per
            window, the same draws for every policy)
and reports GPU-hours lost next to jobs lost.

    python experiments/failure_scenarios.py     # run from the repo root

Writes results/e7_failure_scenarios.csv (one row per window x scenario x policy).
"""
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from Runall import WINDOWS, workloads  # noqa: E402
from philly_adapter import load_philly  # noqa: E402
from sim import CEI, BinPacking, Cluster, Spread, run  # noqa: E402

FAIL_EPOCH, RACK, DRAWS = 144, 8, 5
POLICIES = {'bin-packing': (BinPacking, {}), 'spread': (Spread, {}),
            'CEI (no centrality)': (CEI, dict(lam=0.35, adaptive=True, gamma=0.0)),
            'CEI-adaptive (full)': (CEI, dict(lam=0.35, adaptive=True))}


def scenarios(window):
    n = Cluster.n_nodes
    yield 'central', 0, tuple(range(RACK))
    for r in range(1, n // RACK):
        yield 'rack', r, tuple(range(r * RACK, (r + 1) * RACK))
    for k in range(DRAWS):
        rng = np.random.default_rng([window, k])
        yield 'random', k, tuple(int(x) for x in rng.choice(n, RACK, replace=False))


def one(task):
    i, jobs, kind, k, nodes, policy = task
    cls, kw = POLICIES[policy]
    r = run(cls, seed=i, jobs=jobs, fail_epoch=FAIL_EPOCH,
            cluster=Cluster(fail_nodes=nodes), **kw)
    return dict(window=i, scenario=kind, instance=k, policy=policy,
                load_failed=r['load_failed_pre'], jobs_lost=r['jobs_lost'],
                gpu_h_lost=r['lost_gpu_h_done'], gpu_h_unfinished=r['lost_gpu_h_left'])


def main():
    ws = workloads(load_philly())
    tasks = [(i, ws[w], kind, k, nodes, p) for i, w in enumerate(WINDOWS)
             for kind, k, nodes in scenarios(i) for p in POLICIES]
    with Pool() as pool:
        df = pd.DataFrame(pool.map(one, tasks, chunksize=4))
    df.to_csv('results/e7_failure_scenarios.csv', index=False)
    cols = ['load_failed', 'jobs_lost', 'gpu_h_lost', 'gpu_h_unfinished']
    # average instances within a window first, so each window has equal weight
    per = df.groupby(['scenario', 'policy', 'window'], sort=False)[cols].mean()
    print(per.groupby(['scenario', 'policy'], sort=False).mean().round(1).to_string())
    print("\nWindows (of 10) where CEI-adaptive loses less than spread:")
    cei, spr = (per.xs(p, level='policy') for p in ('CEI-adaptive (full)', 'spread'))
    print((cei < spr).groupby('scenario', sort=False).sum().to_string())


if __name__ == '__main__':
    main()
