"""Trace parsing, grid data and statistics. Run from the repo root; no trace needed."""
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'experiments')]
from philly_adapter import load_philly, window_workload  # noqa: E402
from sim import CEI, Cluster, Job, run  # noqa: E402

DAY = dt.datetime(2017, 10, 10)


def attempt(start, end, gpus):
    return dict(start_time=start, end_time=end, detail=[dict(ip='m', gpus=[f'g{i}' for i in range(n)]) for n in gpus])


def test_load_philly_keeps_the_last_attempt_of_passed_jobs(tmp_path):
    t = '2017-10-10 0{}:00:00'.format
    good = dict(status='Pass', submitted_time=t(0), attempts=[
        attempt(t(1), t(2), [1]), attempt(t(3), t(6), [2, 1])])
    wide = dict(status='Pass', submitted_time=t(1), attempts=[attempt(t(1), t(2), [8, 8])])
    skipped = [dict(good, status='Failed'), dict(good, attempts=[]),
               dict(good, attempts=[attempt(t(1), None, [1])]), dict(good, attempts=[attempt(t(1), t(1), [1])]),
               dict(good, attempts=[attempt(t(1), t(2), [])])]
    path = tmp_path / 'log'
    path.write_text(json.dumps([good, wide] + skipped))
    assert load_philly(path) == [(DAY, 3.0, 180.0), (DAY + dt.timedelta(hours=1), 8.0, 60.0)]


def test_window_workload_maps_jobs_to_epochs():
    m = lambda x: DAY + dt.timedelta(minutes=x)  # noqa: E731
    raw = [(m(-1), 1.0, 60), (m(0), 2.0, 25), (m(14), 4.0, 30), (m(1439), 8.0, 5000), (m(1440), 1.0, 60)]
    jobs = window_workload(raw, DAY, seed=0)
    assert [(j.arrival, j.demand, j.duration, j.jtype, j.deferrable, j.defer_limit) for j in jobs] == [
        (0, 2.0, 5, 'inference', False, 0), (2, 4.0, 6, 'training', True, 48), (287, 8.0, 288, 'training', True, 48)]


def test_window_workload_samples_down_to_the_target_load():
    raw = [(DAY, 1.0, 60.0)] * 20_000
    target = 0.35 * 320 * 24 * 60
    for scale in (1, 2):
        kw = {} if scale == 1 else dict(target_gpu_min=2 * target)
        got = sum(j.demand * j.duration * 5 for j in window_workload(raw, DAY, seed=0, **kw))
        assert got == pytest.approx(scale * target, rel=0.05)


def test_ercot_intensity_by_hand():
    from Runall import ercot_ci
    # first row of the file: coal, hydro, nuclear, other, storage, solar, wind, gas (MW)
    mw = [10620.005859375, 196.0, 4984.66259765625, 50.2999992370605, 1073.19873046875,
          0.0430590584874153, 12492.95703125, 33973.8176727295]
    assert ercot_ci()[0] == pytest.approx(np.dot(mw, [820, 24, 12, 490, 0, 48, 11, 490]) / sum(mw))


def test_the_two_ercot_files_agree():
    from Runall import ercot_ci
    from grid_days import AVG, GRID
    a, b = AVG[(GRID.date == '2026-07-19').to_numpy()], ercot_ci().reshape(96, 3).mean(axis=1)
    assert np.corrcoef(a, b)[0, 1] > 0.999 and abs(a - b).max() < 5


def test_day_interval_by_hand():
    from failure_scenarios import day_ci
    # day means 1..5: mean 3, sd 1.5811, t(0.975, 4 df) = 2.776
    x = pd.Series(np.repeat([1.0, 2, 3, 4, 5], 2) + np.tile([-0.5, 0.5], 5))
    assert day_ci(x) == pytest.approx((3 - 1.963, 3 + 1.963), abs=1e-3)


def test_week_bootstrap_interval():
    from capped_packing import week_bootstrap
    days = pd.date_range('2017-10-02', periods=70).strftime('%Y-%m-%d')      # 10 whole weeks
    weekly = np.random.default_rng(1).normal(10, 2, 10)
    out = week_bootstrap(pd.Series(np.repeat(weekly, 7), index=days))
    mean, lo, hi = (float(x) for x in out.replace('[', '').replace(']', '').replace(',', '').split())
    half = 1.96 * weekly.std() / 10 ** 0.5                 # normal approximation
    assert mean == pytest.approx(weekly.mean(), abs=0.06)
    assert lo == pytest.approx(weekly.mean() - half, abs=0.3) and hi == pytest.approx(weekly.mean() + half, abs=0.3)


def test_two_way_interval():
    from grid_days import two_way
    days = pd.date_range('2017-10-02', periods=70).strftime('%Y-%m-%d')
    grid = np.random.default_rng(2).normal(5, 1, 40)
    out = two_way(pd.DataFrame(np.tile(grid, (70, 1)), index=days))         # only the grid varies
    mean, lo, hi = (float(x) for x in out.replace('[', '').replace(']', '').replace(',', '').split())
    half = 1.96 * grid.std() / 40 ** 0.5
    assert mean == pytest.approx(grid.mean(), abs=0.06)
    assert lo == pytest.approx(grid.mean() - half, abs=0.12) and hi == pytest.approx(grid.mean() + half, abs=0.12)


def test_migration_costs_count_gpus_and_moves(monkeypatch):
    import migration_costs as mc
    fake = dict(jobs_done=10, jobs_unfinished=0, energy_per_job=100.0, sla_viol=0.0, migrations=20,
                gpus_migrated=80.0, node_starts=5, empty_node_epochs=240)
    monkeypatch.setattr(mc, 'run', lambda *a, **k: fake)
    r = mc.one((0, [], 0.0, 'spread'))
    assert [r[c] for c in mc.COUNTS] == [2.0, 8.0, 0.5, 2.0]
    assert sum(r[c] * w for c, w in zip(mc.COUNTS, mc.COSTS['10 Wh/GPU migrated'])) == 80
    assert sum(r[c] * w for c, w in zip(mc.COUNTS, mc.COSTS['100 Wh/migration'])) == 200


def test_grid_days_defer_above_the_median_of_the_day(monkeypatch):
    import grid_days as gd
    seen = {}

    def fake(*a, **k):
        seen.update(k)
        return dict(jobs_unfinished=0, ts_power=[0.0], sla_viol=0.0, jobs_done=1)
    monkeypatch.setattr(gd, 'run', fake)
    start = gd.STARTS[40]
    gd.one(('d', start, CEI, []))
    day = gd.AVG[start:start + 96]
    assert seen['defer_thresh'] == np.median(day)
    assert [seen['carbon_fn'](t) for t in (0, 2, 3, 287)] == [day[0], day[0], day[1], day[95]]


def test_curtailed_marginal_zeroes_the_right_share():
    from carbon_controls import curtailed_marginal
    from grid_days import GRID, MARG
    z = curtailed_marginal(10)
    assert np.mean(z == 0) == pytest.approx(0.10, abs=0.001) and np.array_equal(z[z > 0], MARG[z > 0])
    green = (GRID.Wind + GRID.Solar).to_numpy()
    assert green[z == 0].mean() > green[z > 0].mean()


def test_multi_day_blocks_and_clock():
    import multi_day as md
    dates = [f'2017-10-{d:02d}' for d in (1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20)]
    assert [b[0].day for b in md.blocks(dates)] == [3, 7]
    block = md.blocks(dates)[0]
    raw = [(dt.datetime.combine(d, dt.time(1)), 1.0, 60.0) for d in block]
    jobs = md.continuous(raw, block)
    assert [j.arrival for j in jobs] == [12, 300, 588, 876] and len({j.jid for j in jobs}) == 4


def test_multi_day_threshold_is_each_days_median():
    import multi_day as md
    x = md.excess(md.STARTS[30], 4 * 288).reshape(4, 288)
    assert np.allclose(np.median(x, axis=1), 0)


@pytest.mark.parametrize('lam,floor', [(0.15, 100.0), (0.35, 0.0)])
def test_time_at_floor(lam, floor):
    r = run(CEI, 0, jobs=[Job(0, 0, 1.0, 10, 'inference', False, 0)], lam=lam, record_lam=True)
    assert (r['lam_bar'], r['floor_pct']) == (pytest.approx(lam), floor)


def test_cei_consolidates_only_when_the_gain_beats_the_penalty():
    def moves(**kw):
        cl = Cluster()
        used, jobs = np.zeros(40), []
        for i, (node, demand) in enumerate(((10, 4.0), (11, 1.0))):
            j = Job(i, 0, demand, 10, 'inference', False, 0)
            j.node = node
            used[node] += demand
            jobs.append(j)
        return [(j.jid, int(t)) for j, t in CEI(cl, 0, gamma=0.0, **kw).rebalance(jobs, used, np.zeros(40), 0, lambda t: 0.0)]
    assert moves(lam=0.98, w_m=0.0) == [(1, 10)]      # the lighter node is emptied
    assert moves(lam=0.98, w_m=0.5) == []             # not worth the penalty
    assert moves(lam=0.45, w_m=0.0) == []             # only when lambda is above 0.45
