"""Run from the repo root: python -m pytest tests -q   (no trace needed)"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'experiments')]
import sim  # noqa: E402
from sim import CEI, Cluster, EnergyOnly, Job, Scheduler, node_power, run  # noqa: E402

POLICIES = dict(sim.SCHEDULERS, **{'CEI-static-0.65': (CEI, dict(lam=0.65))})
each = pytest.mark.parametrize('name', POLICIES)


def job(i, arrival=0, demand=1.0, duration=10, defer=False):
    return Job(i, arrival, demand, duration, 'training' if defer else 'inference', defer, 48 if defer else 0)


def go(name, jobs, **kw):
    cls, k = POLICIES[name]
    return run(cls, 0, jobs=jobs, **k, **kw)


@pytest.fixture
def ledger(monkeypatch):
    """Record every accepted migration and check the plan each time a policy rebalances."""
    seen = []
    for cls in (EnergyOnly, CEI):
        plan = cls.rebalance

        def checked(self, running, used, T, epoch, g, plan=plan):
            true = np.zeros(self.cl.n_nodes)
            for j in running:
                true[j.node] += j.demand
            assert np.allclose(true, used) and (used <= self.cl.cap + 1e-9).all()
            assert len({j.jid for j in running}) == len(running)
            assert all(self.cl.avail[j.node] for j in running)
            moves = plan(self, running, used, T, epoch, g)
            assert len({j.jid for j, _ in moves}) == len(moves), 'a job is moved twice in one epoch'
            for j, dst in moves:
                true[j.node] -= j.demand
                true[dst] += j.demand
            assert (true <= self.cl.cap + 1e-9).all() and (true >= -1e-9).all()
            if isinstance(self, EnergyOnly):
                for n in {j.node for j, _ in moves}:
                    assert {j.jid for j in running if j.node == n} <= {j.jid for j, _ in moves}, 'partial drain'
            seen.extend(moves)
            return moves
        monkeypatch.setattr(cls, 'rebalance', checked)
    return seen


@each
def test_invariants_and_conservation_on_synthetic_load(name, ledger):
    jobs = sim.synthetic_workload(1)
    before = [vars(j).copy() for j in jobs]
    r = go(name, jobs)
    assert r['jobs_done'] + r['jobs_unfinished'] == len(jobs) and r['jobs_unfinished'] == 0
    assert [vars(j) for j in jobs] == before, 'input jobs were mutated'
    assert go(name, jobs)['energy_per_job'] == r['energy_per_job']


@each
def test_one_job_energy_wait_slowdown_by_hand(name):
    r = go(name, [job(0, demand=2.0, duration=12)])
    assert r['energy_per_job'] == pytest.approx(550 + 950 * 0.25 ** 1.2)       # 12 epochs = 1 h
    assert (r['wait_mean_min'], r['slowdown_mean'], r['node_starts']) == (0, 1, 1)
    # a run always covers the 288-epoch day plus the epoch that finds the cluster empty
    assert r['empty_node_epochs'] == 40 * 289 - 12 and r['migrations'] == 0


@each
def test_zero_failures_and_empty_failure_set_change_nothing(name):
    jobs = sim.synthetic_workload(2)
    a, b = go(name, jobs), go(name, jobs, fail_epoch=100, cluster=Cluster(fail_nodes=()))
    assert a['energy_per_job'] == b['energy_per_job'] and b['jobs_lost'] == 0 == b['gpu_h_lost']


@each
def test_all_nodes_fail(name):
    r = go(name, [job(i, demand=2.0, duration=50) for i in range(10)], fail_epoch=20,
           cluster=Cluster(fail_nodes=tuple(range(40))))
    assert r['jobs_lost'] == 10 and r['jobs_done'] == 0 and np.isnan(r['energy_per_job'])
    assert r['gpu_h_lost'] == pytest.approx(10 * 2 * 20 / 12)
    assert r['gpu_h_unfinished'] == pytest.approx(10 * 2 * 30 / 12)


@each
def test_random_failure_never_reuses_failed_nodes(name, ledger):
    jobs = sim.synthetic_workload(3)
    r = go(name, jobs, fail_epoch=90, cluster=Cluster(fail_nodes=(3, 11, 12, 20, 39)))
    assert r['jobs_done'] + r['jobs_lost'] + r['jobs_unfinished'] == len(jobs)


@each
def test_exhausted_capacity_queues_jobs(name):
    r = go(name, [job(i, demand=8.0, duration=6) for i in range(41)])
    assert r['jobs_done'] == 41
    assert r['wait_mean_min'] == pytest.approx(6 * 5 / 41)
    assert r['slowdown_mean'] == pytest.approx((40 + 2) / 41)


def test_job_larger_than_a_node_stays_unfinished():
    r = go('spread', [job(0, demand=9.0), job(1)])
    assert (r['jobs_done'], r['jobs_unfinished']) == (1, 1)


def test_no_jobs_gives_undefined_per_job_metrics():
    r = go('spread', [])
    assert r['jobs_done'] == 0 and np.isnan(r['energy_per_job']) and np.isnan(r['slowdown_mean'])


def test_cei_never_moves_a_lone_job_twice(ledger):
    go('CEI-static', [job(0, demand=8.0, duration=100)])
    assert ledger            # it does migrate; the fixture checks that no epoch moves it twice


def test_deferral_limit_is_respected():
    jobs = [job(i, demand=1.0, duration=6, defer=True) for i in range(300)]
    r = run(CEI, 0, jobs=jobs, carbon=True, carbon_fn=lambda t: 1e9)
    assert r['jobs_unfinished'] == 0 and r['wait_mean_min'] == 48 * 5


class Shuttle(Scheduler):
    """Keeps every job on its own node, then moves all of them together once."""
    def place(self, job, used, T):
        return job.jid

    def rebalance(self, running, used, T, epoch, g):
        return [(j, j.node + 20) for j in running] if epoch == 2 else []


@pytest.mark.parametrize('down,epochs', [(0.0, 12), (5.0, 13), (10.0, 14)])
def test_simultaneous_migrations_downtime_and_node_starts(down, epochs):
    r = run(Shuttle, 0, jobs=[job(i, demand=4.0, duration=12) for i in range(5)],
            cluster=Cluster(migration_downtime_min=down))
    assert (r['migrations'], r['gpus_migrated'], r['node_starts']) == (5, 20, 10)
    assert r['slowdown_mean'] == pytest.approx(epochs / 12)
    assert r['energy_per_job'] == pytest.approx(epochs / 12 * node_power(np.array([.5]), Cluster())[0])


def test_throttle_by_hand():
    """One 6-GPU job, warm but below the shed threshold; speed drops linearly above 0.78."""
    r = run(sim.Spread, 0, jobs=[job(0, demand=6.0, duration=40)], cluster=Cluster(throttle=0.5))
    left, T, t = 40.0, 0.0, 0
    while True:
        T = 0.7 * T + 0.3 * 0.75 * 1.08
        speed = 1 - 0.5 * min(1, max(0, (T - 0.78) / 0.14))
        if left <= speed + 1e-12:
            break
        left, t = left - speed, t + 1
    assert r['slowdown_mean'] == pytest.approx((t + left / speed) / 40)


@pytest.mark.parametrize('bad', [-0.1, 1.0, 2.0])
def test_bad_throttle_is_rejected(bad):
    with pytest.raises(ValueError):
        Cluster(throttle=bad)


def test_moving_the_central_tier():
    c = Cluster(central_nodes=(5, 30))
    assert list(np.flatnonzero(c.centrality == c.c_high)) == [5, 30]
    assert list(Cluster().tier) == list(range(8))


# ---------------- policies, thermal metrics and controller, checked by hand

def scheduler(name, **kw):
    cls, k = POLICIES[name]
    return cls(Cluster(), 0, **{**k, **kw})


@pytest.mark.parametrize('name,nodes', [
    ('bin-packing', {10}), ('energy-only', {10}), ('carbon-only', {10}), ('spread', {0}),
    ('default-k8s', set(range(40)) - {10, 20})])
def test_placement_choice(name, nodes):
    used = np.zeros(40)
    used[10], used[20] = 6, 2
    s = scheduler(name)
    assert {int(s.place(job(0, demand=2.0), used, np.zeros(40))) for _ in range(400)} == nodes


@pytest.mark.parametrize('lam', [0.05, 0.35, 0.65, 0.9])
def test_cei_maximises_its_stated_objective(lam):
    rng = np.random.default_rng(1)
    for _ in range(10):
        used = rng.integers(0, 7, 40) * (rng.random(40) < 0.6) * 1.0
        value = []
        for n in range(40):
            load = used.copy()
            load[n] += 2
            share = [x / load.sum() for x in load if x > 0]
            spread = -sum(p * np.log(p) for p in share) / np.log(40)
            central = (load[:8].sum() + 0.2 * load[8:].sum()) / load.sum()
            power = sum(550 + 950 * (x / 8) ** 1.2 for x in load if x > 0) / 40 / 1500
            value.append((1 - lam) * (spread - 0.5 * central) - lam * power if load[n] <= 8 else -9)
        got = scheduler('CEI-static', lam=lam).place(job(0, demand=2.0), used, np.zeros(40))
        assert value[got] == pytest.approx(max(value), abs=1e-12)


def test_controller_steps():
    s, T = scheduler('CEI-adaptive', lam=0.35), np.zeros(40)
    s.recalibrate(T)
    assert s.lam == pytest.approx(0.37)
    T[3] = 0.75                 # between 0.92 x 0.78 and 0.78: hold
    s.recalibrate(T)
    assert s.lam == pytest.approx(0.37)
    T[3] = 0.79                 # above 0.78: back off
    s.recalibrate(T)
    assert s.lam == pytest.approx(0.25)


def test_violation_rates_carbon_and_pue_by_hand():
    """T(t) = 0.81 (1 - 0.7^t) for the 6-GPU job, so only that job exceeds 0.78."""
    r = go('spread', [job(0, demand=6.0, duration=40), job(1, demand=1.0, duration=40)],
           carbon_fn=lambda t: 500.0)
    assert r['sla_viol'] == 50 and r['sla_viol_gpu_h'] == pytest.approx(100 * 6 / 7)
    assert r['carbon_per_job'] == pytest.approx(r['energy_per_job'] / 1000 * 500)
    T, excess = 0.0, 0.0
    for t in range(289):
        T = 0.7 * T + 0.3 * (0.81 if t < 40 else 0)
        excess += max(0, T - 0.6)
    assert r['pue'] == pytest.approx(1.05 + 0.9 * excess / (289 * 40))
    assert go('spread', [job(0, demand=5.0, duration=40)])['sla_viol'] == 0


def test_forced_shed_by_hand():
    """A full node passes 0.92 after 6 epochs (1.08 (1 - 0.7^6) = 0.953), so a lone
    8-GPU job moves to a cold node every 6 epochs: 16 times in 100."""
    r = go('spread', [job(0, demand=8.0, duration=100)])
    assert (r['migrations'], r['gpus_migrated'], r['node_starts']) == (16, 128, 17)


def test_release_cap():
    jobs = [job(i, duration=6, defer=True) for i in range(20)]
    r = run(CEI, 0, jobs=jobs, carbon=True, carbon_fn=lambda t: 1e9 if t < 10 else 0.0)
    assert r['wait_mean_min'] == pytest.approx(5 * np.mean([10, 11, 12, 13, 14]))


def test_long_job_runs_to_the_end():
    r = go('spread', [job(0, duration=700)])
    assert (r['jobs_done'], r['jobs_unfinished'], r['slowdown_mean']) == (1, 0, 1)


def test_load_on_failed_nodes():
    r = go('spread', [job(i, duration=50) for i in range(40)], fail_epoch=20,
           cluster=Cluster(fail_nodes=(1, 2)))
    assert r['load_failed_pre'] == pytest.approx(5) and r['load_central_pre'] == pytest.approx(20)


def test_small_cluster():
    assert run(sim.Spread, 0, jobs=[job(0)], cluster=Cluster(n_nodes=4))['jobs_done'] == 1


def test_capped_packing_placement():
    from capped_packing import CappedPacking
    s, used = CappedPacking(Cluster(), 0, cap=5), np.zeros(40)
    used[10], used[20] = 4, 3
    assert s.place(job(0, demand=2.0), used, None) == 20
    used[:] = 4
    used[30] = 3.5
    assert s.place(job(0, demand=2.0), used, None) == 30


def test_shed_goes_to_the_coolest_node():
    r = go('spread', [job(0, demand=7.0, duration=20), job(1, demand=1.0, duration=20)])
    assert (r['migrations'], r['node_starts']) == (1, 3)       # an empty node, not the warm one


def test_shed_pays_downtime():
    r = go('spread', [job(0, demand=8.0, duration=100)], cluster=Cluster(migration_downtime_min=5.0))
    assert r['migrations'] == 19 and r['slowdown_mean'] == pytest.approx(1.19)


def test_wait_counts_from_arrival():
    r = go('spread', [job(i, arrival=30, demand=8.0, duration=6) for i in range(41)])
    assert r['wait_mean_min'] == pytest.approx(6 * 5 / 41)


def test_failed_nodes_go_cold():
    r = go('spread', [job(0, demand=6.0, duration=40)], fail_epoch=20)
    T = np.array([0.81 * (1 - 0.7 ** (t + 1)) for t in range(20)])     # one warm node of 40
    assert r['thermal_var'] == pytest.approx((T ** 2).sum() * (1 / 40 - 1 / 1600) / 289)


# ---------------- CEI placement, migration and release rules

def test_failed_placements_do_not_use_the_release_cap():
    """Four 9-GPU jobs never fit. The four small jobs behind them still start at epoch 10."""
    jobs = [job(i, demand=9.0 if i < 4 else 1.0, duration=6, defer=True) for i in range(8)]
    r = run(CEI, 0, jobs=jobs, carbon=True, carbon_fn=lambda t: 1e9 if t < 10 else 0.0)
    assert (r['jobs_done'], r['wait_mean_min']) == (4, 50)


def test_cei_skips_a_move_worth_less_than_its_penalty():
    used, T = np.full(40, 4.0), np.zeros(40)
    used[10], T[10] = 6, 0.8
    j = job(0)
    j.node = 10
    s = scheduler('CEI-static')
    gain = s._J_after(used, j, 10, 11, 0) - s._J(used)
    assert 0 < gain < s.w_m
    assert s.rebalance([j], used, T, 0, lambda t: 0.0) == []


def test_cei_avoids_warm_nodes():
    s, used, T = scheduler('CEI-static'), np.zeros(40), np.zeros(40)
    first = s.place(job(0), used, T)
    T[first] = 0.75             # above 0.95 x 0.78
    assert s.place(job(0), used, T) != first


@pytest.mark.parametrize('carbon,wait', [(301.0, 48 * 5), (299.0, 0)])
def test_carbon_only_defers_when_carbon_is_high(carbon, wait):
    r = go('carbon-only', [job(0, duration=6, defer=True)], carbon_fn=lambda t: carbon)
    assert r['wait_mean_min'] == wait


def test_carbon_uses_each_epochs_intensity():
    r = go('spread', [job(0, demand=8.0, duration=5)], carbon_fn=lambda t: 100.0 * t)
    assert r['carbon_per_job'] == pytest.approx(1500 / 12 / 1000 * 100 * (0 + 1 + 2 + 3 + 4))


def test_queued_time_is_not_lost_work():
    r = go('spread', [job(0, demand=8.0, duration=6), job(1, demand=8.0, duration=50)],
           fail_epoch=20, cluster=Cluster(n_nodes=1))
    assert r['gpu_h_lost'] == pytest.approx(8 * (20 - 6) / 12)


def test_p95_wait():
    r = go('spread', [job(i, demand=8.0, duration=6) for i in range(3)], cluster=Cluster(n_nodes=1))
    assert r['wait_p95_min'] == pytest.approx(57)       # waits of 0, 30 and 60 minutes


def test_capped_cei_and_avoiding_the_central_tier():
    from capped_packing import CappedCEI, CappedPacking
    used = np.full(40, 5.0)
    used[3] = 3
    assert CEI(Cluster(), 0).place(job(0, demand=2.0), used, np.zeros(40)) != 3
    assert CappedCEI(Cluster(), 0).place(job(0, demand=2.0), used, np.zeros(40)) == 3
    used[:] = 0
    used[2], used[20] = 3, 2
    assert CappedPacking(Cluster(), 0, cap=5).place(job(0), used, None) == 2
    assert CappedPacking(Cluster(), 0, cap=5, avoid_central=True).place(job(0), used, None) == 20


def test_carbon_split_separates_energy_from_intensity():
    from carbon_breakdown import split
    assert np.allclose(split(100, 40, 80, 32), (100, 0))       # less energy, same grid mix
    assert np.allclose(split(100, 40, 100, 30), (0, 100))      # same energy, cleaner grid
    assert np.allclose(split(100, 40, 90, 32.4), (50, 50))     # 10% less of each


def test_marginal_factor_recovers_a_known_response():
    """Gas meets every change in demand, so the marginal factor is gas's factor."""
    import pandas as pd
    from grid_days import EF, marginal_table
    rng = np.random.default_rng(0)
    days = pd.date_range('2026-01-01', periods=365).strftime('%Y-%m-%d')
    df = pd.DataFrame({'date': np.repeat(days, 96), 'interval': np.tile(np.arange(96), 365)})
    for fuel in list(EF) + ['WSL']:
        df[fuel] = 100.0
    demand = 2000 + 200 * rng.random(len(df))
    df['Wind'], df['WSL'] = 300 * rng.random(len(df)), -50 * rng.random(len(df))
    others = [f for f in EF if f != 'Gas']
    df['Gas'] = demand - df[others + ['WSL']].sum(axis=1)
    table, r2 = marginal_table(df)
    assert np.allclose(table, EF['Gas']) and r2 > 0.999


def test_grid_day_carbon_matches_the_simulator():
    from grid_days import AVG, STARTS, charge, factors
    start = STARTS[100]
    g = factors(AVG, start, 288 * 6)
    r = run(CEI, 0, jobs=sim.synthetic_workload(1), carbon=True, defer_thresh=300, adaptive=True,
            record_power=True, carbon_fn=lambda t: g[t])
    kwh, kg, _ = charge(np.array(r['ts_power']), start)
    assert np.isclose(1000 * kwh / r['jobs_done'], r['energy_per_job'])
    assert np.isclose(1000 * kg / r['jobs_done'], r['carbon_per_job'])


def test_held_lambda_replays_the_recorded_run():
    from carbon_controls import RecordingCEI, ReplayCEI
    jobs, path = sim.synthetic_workload(2), []
    a = run(RecordingCEI, 0, jobs=jobs, path=path, adaptive=True)
    b = run(ReplayCEI, 0, jobs=jobs, path=path, adaptive=True)
    c = run(CEI, 0, jobs=jobs, adaptive=True)
    assert len(set(path)) > 3 and a['energy_per_job'] == b['energy_per_job'] == c['energy_per_job']
    fixed = run(ReplayCEI, 0, jobs=jobs, path=[0.35], adaptive=True)      # a different path matters
    assert fixed['energy_per_job'] != a['energy_per_job']


def test_shifted_signal_is_twelve_hours_off():
    from carbon_controls import signals
    from grid_days import STARTS
    for part, start in (('year', STARTS[10]), ('paper', 0)):
        true, _, off, thresh = signals(part, start)
        assert np.array_equal(off[:144], true[144:288]) and true[:288].min() < thresh < true[:288].max()


def test_central_tier_placements_are_shared_and_not_the_low_nodes():
    from capped_packing import tiers
    a = tiers('2017-10-12')
    assert a == tiers('2017-10-12') and len(set(a)) == 3
    assert all(len(set(t)) == 8 and max(t) > 7 for t in a)
