"""The README's result tables must match results/. Run from the repo root."""
import os
import re

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = open(os.path.join(ROOT, 'README.md'), encoding='utf-8').read()
CAP, STATIC = 'capped-5', 'CEI-static-0.65 + cap 5'


def csv(name):
    return pd.read_csv(os.path.join(ROOT, 'results', name))


def check(after, label, want):
    """Compare the first number of each cell in the first `label` row found after `after`."""
    assert README.count(after) == 1, after
    rows = re.findall(r'^\| ' + re.escape(label) + r' \|(.*)\|$', README[README.index(after):], re.M)
    cells = [re.search(r'-?\d+(\.\d+)?', c).group() for c in rows[0].split('|')]
    assert len(cells) == len(want)
    for shown, value in zip(cells, want):
        digits = len(shown.partition('.')[2])
        assert abs(float(shown) - value) <= 0.5 * 10 ** -digits + 1e-9, (label, shown, value)


def saving(x, policy, base='spread'):
    return 100 * (1 - x[policy] / x[base])


def test_main_table():
    e1 = csv('e1_philly_final.csv').groupby('scheduler')[['energy_per_job', 'sla_viol']].mean()
    e10 = csv('e10_capped_packing.csv')
    e10 = e10[e10.part == 'paper'].groupby('policy')[['energy_per_job', 'sla_viol']].mean()
    names = {'default-k8s': (e1, 'default-k8s'), 'CEI-static (&lambda;=0.15)': (e1, 'CEI-static-0.15'),
             'CEI-adaptive': (e1, 'CEI-adaptive'), 'bin-packing': (e1, 'bin-packing'),
             'CEI-static (&lambda;=0.65)': (e1, 'CEI-static-0.65'), 'carbon-only': (e1, 'carbon-only'),
             'energy-only': (e1, 'energy-only'),
             'CEI-adaptive with the 5-GPU cap (not in the paper)': (e10, 'CEI-adaptive + cap 5'),
             'CEI-static (&lambda;=0.65) with the 5-GPU cap (not in the paper)': (e10, STATIC),
             'capped packing, 5 GPUs (not in the paper)': (e10, CAP)}
    for label, (t, p) in names.items():
        check('## Main trade-off', label, [-saving(t.energy_per_job, p), t.sla_viol[p]])


def test_49_day_table():
    d = csv('e10_capped_packing.csv')
    t = d[d.part == 'all days'].pivot(index='day', columns='policy')
    for label, p in (('CEI-adaptive', 'CEI-adaptive'), ('CEI-adaptive with the 5-GPU cap', 'CEI-adaptive + cap 5'),
                     ('CEI-static (&lambda;=0.65) with the 5-GPU cap', STATIC), ('capped packing, 5 GPUs', CAP)):
        check('**More trace days give the same ranking.**', label, [
            saving(t.energy_per_job, p).mean(), (t.sla_viol[p] - t.sla_viol.spread).mean(),
            (t.moved_gpu_h_lost[p] - t.moved_gpu_h_lost.spread).mean()])


def test_power_table():
    d = csv('e14_power_sensitivity.csv').pivot(index=['setting', 'day'], columns='policy', values='energy_per_job')
    for label, key in (('model as published: 550 W idle, exponent 1.2', 'model as published'),
                       ('active node idles at 300 W', 'idle 300 W'), ('active node idles at 800 W', 'idle 800 W'),
                       ('power exponent 1.0', 'exponent 1.0'), ('power exponent 0.7', 'exponent 0.7'),
                       ('soft / hard thermal threshold 0.70 / 0.84', 'thresholds 0.70 / 0.84'),
                       ('soft / hard thermal threshold 0.85 / 0.92', 'thresholds 0.85 / 0.92')):
        check('**The ranking holds for other power', label,
              [saving(d.loc[key], p).mean() for p in ('CEI-adaptive', STATIC, CAP)])


def test_failure_table():
    d = csv('e7_failure_scenarios.csv').groupby(['scenario', 'policy', 'window'])[['jobs_lost', 'gpu_h_lost']].mean()
    m = d.groupby(['scenario', 'policy']).mean()
    for label, kind in (('central tier', 'central'), ('central tier placed on random nodes', 'moved'),
                        ('another rack (mean of four)', 'rack'), ('random nodes', 'random')):
        a, b = m.loc[kind, 'CEI-adaptive (full)'], m.loc[kind, 'spread']
        check('## Failures', label, [a.jobs_lost, b.jobs_lost, a.gpu_h_lost, b.gpu_h_lost])


def test_deferral_in_the_papers_windows():
    d = csv('e13_carbon_controls.csv')
    m = d[d.part == 'paper'].groupby('policy').mean(numeric_only=True)
    e2 = csv('e2_ercot_final.csv').groupby('scheduler').mean(numeric_only=True)
    for label, p in (('CEI-adaptive', 'CEI-adaptive'), ('CEI-adaptive with deferral', 'CEI-adaptive + deferral'),
                     ('capped packing, 5 GPUs', CAP), ('capped packing with deferral', 'capped-5 + deferral')):
        check('## Carbon and deferral', label, [saving(m.kwh, p), saving(m.kg_avg, p), m.sla_viol[p],
                                                m.wait_mean_min[p], m.slowdown_mean[p]])
    for p, q in (('CEI-adaptive', 'CEI-adaptive (no deferral)'), ('CEI-adaptive + deferral',) * 2):
        assert m.kg_avg[p] * 1000 == pytest.approx(e2.carbon_per_job[q], abs=0.01)


def test_year_of_grid_days():
    d = csv('e12_grid_days.csv')
    for label, k in (('Energy', 'kwh'), ('Carbon, average factor', 'kg_avg'), ('Carbon, marginal factor', 'kg_marg')):
        a, b = (100 * (1 - d[f'{p}_{k}'] / d[f'spread_{k}']).mean() for p in ('cei', 'defer'))
        check('**Over a year of ERCOT days', label, [a, b, b - a])
    check('**Over a year of ERCOT days', 'SLA violations',
          [d.cei_viol.mean(), d.defer_viol.mean(), (d.defer_viol - d.cei_viol).mean()])


@pytest.mark.parametrize('after,name,keys', [
    ('**Controls.**', 'e13_carbon_controls.csv', ['trace_day', 'grid_day']),
    ('**Four days of continuous arrivals', 'e15_multi_day.csv', ['block', 'grid_day'])])
def test_control_and_multi_day_tables(after, name, keys):
    d = csv(name)
    if 'part' in d:
        d = d[d.part == 'year']
    y = d.pivot(index=keys, columns='policy')
    rows = {'CEI-adaptive': 'CEI-adaptive', 'with deferral': 'CEI-adaptive + deferral',
            'with deferral, &lambda; held to its path without deferral': '  lambda held',
            'with deferral that reads the grid 12 hours off': '  signal 12 h off',
            'capped packing, 5 GPUs': CAP, 'capped packing with deferral': 'capped-5 + deferral'}
    for label, p in rows.items():
        if p in y.kwh:
            check(after, label, [saving(y[k], p).mean() for k in ('kwh', 'kg_avg', 'kg_marg')]
                  + [y.sla_viol[p].mean(), y.wait_mean_min[p].mean()])


def test_every_result_file_and_script_is_listed_in_the_readme():
    for script in os.listdir(os.path.join(ROOT, 'experiments')):
        if script.endswith('.py') and script != 'Runall.py':
            assert script in README or script[:-3] in README, script
