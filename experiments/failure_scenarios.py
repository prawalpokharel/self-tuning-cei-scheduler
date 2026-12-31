"""Failure test for the central tier, the other racks and random nodes (extends e4b).

e4b fails exactly the high-centrality tier that CEI avoids. This script fails
the same number of nodes (8 of 40) at the same epoch, but also as
  - moved:  the central tier placed on 8 random nodes (5 placements), known to CEI,
            and failed. Every deterministic policy breaks ties towards low node
            ids, so with the tier at nodes 0-7 the others fill it first. This is
            the fair comparison between CEI and policies that ignore the tier.
  - central 6h, central 18h: the same test 6 h and 18 h into the day (default: 12 h)
  - rack:   each of the four contiguous 8-node racks outside the central tier
  - random: eight nodes drawn uniformly from the whole cluster (5 draws per
            window, the same draws for every policy)
and reports GPU-hours lost next to jobs lost. It also prints the mean over all five
racks, which is the expected loss if every rack is equally likely to fail.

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
from capped_packing import CappedCEI, CappedPacking  # noqa: E402
from philly_adapter import load_philly  # noqa: E402
from sim import CEI, BinPacking, Cluster, DefaultK8s, Spread, run  # noqa: E402

FAIL_EPOCH, RACK, DRAWS = 144, 8, 5
EPOCHS = {'central 6h': 72, 'central 18h': 216}     # the same test at other times of day
POLICIES = {'bin-packing': (BinPacking, {}), 'spread': (Spread, {}),
            'default-k8s': (DefaultK8s, {}),
            'CEI (no centrality)': (CEI, dict(lam=0.35, adaptive=True, gamma=0.0)),
            'CEI-adaptive (full)': (CEI, dict(lam=0.35, adaptive=True)),
            'capped-5': (CappedPacking, dict(cap=5)),
            'CEI-static-0.65 + cap 5': (CappedCEI, dict(lam=0.65))}


def scenarios(window):
    n = Cluster.n_nodes
    for kind in ('central', *EPOCHS):
        yield kind, 0, tuple(range(RACK))
    for k in range(DRAWS):
        rng = np.random.default_rng([window, k, 1])
        yield 'moved', k, tuple(int(x) for x in rng.choice(n, RACK, replace=False))
    for r in range(1, n // RACK):
        yield 'rack', r, tuple(range(r * RACK, (r + 1) * RACK))
    for k in range(DRAWS):
        rng = np.random.default_rng([window, k])
        yield 'random', k, tuple(int(x) for x in rng.choice(n, RACK, replace=False))


def day_ci(diff):
    """95% t interval for a per-window difference, using the 5 trace-day means
    (windows 2k and 2k+1 are overlapping subsamples of the same day)."""
    day = diff.groupby(diff.index // 2).mean().to_numpy()
    half = 2.776 * day.std(ddof=1) / len(day) ** 0.5      # t quantile, 4 df
    return day.mean() - half, day.mean() + half


def one(task):
    i, jobs, kind, k, nodes, policy = task
    cls, kw = POLICIES[policy]
    cl = Cluster(central_nodes=nodes) if kind == 'moved' else Cluster(fail_nodes=nodes)
    r = run(cls, seed=i, jobs=jobs, fail_epoch=EPOCHS.get(kind, FAIL_EPOCH), cluster=cl, **kw)
    return dict(window=i, scenario=kind, instance=k, policy=policy,
                load_failed=r['load_failed_pre'], jobs_lost=r['jobs_lost'],
                gpu_h_lost=r['gpu_h_lost'], gpu_h_unfinished=r['gpu_h_unfinished'])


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
    per = per.sort_index()
    print("\nMean over all five racks (central + 4 others):")
    print(((per.loc['central'] + 4 * per.loc['rack']) / 5).groupby('policy').mean().round(1).to_string())
    print("\nCEI-adaptive minus the other policy: mean [95% t interval, 5 trace days]")
    for kind in ('central', *EPOCHS, 'moved', 'rack', 'random'):
        for other in ('spread', 'bin-packing'):
            diff = per.loc[kind, 'CEI-adaptive (full)'] - per.loc[kind, other]
            print(f"{kind:12s}{other:12s}", *(
                "{}: {:+.1f} [{:.1f}, {:.1f}]".format(c, diff[c].mean(), *day_ci(diff[c]))
                for c in cols[1:]), sep='  ')


if __name__ == '__main__':
    main()
