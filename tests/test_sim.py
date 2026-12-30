"""Run from the repo root: python -m pytest tests -q   (no trace needed)"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
                left = {j.node for j in running} - {j.node for j, _ in moves}
                for n in {j.node for j, _ in moves}:
                    assert n not in left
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
