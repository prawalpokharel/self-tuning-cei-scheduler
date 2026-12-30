"""Reproduce every figure and table in the paper. Run download_trace.py first.
Usage: python experiments/run_all.py [e1|e2|e3|e4|convergence|all]
"""
import sys, datetime as dt, numpy as np, pandas as pd
sys.path.insert(0, '.')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sim import *
from philly_adapter import load_philly, window_workload

WINDOWS = [(d, ss) for d in (10, 11, 12, 17, 18) for ss in range(2)]
EF = {'Coal and Lignite': 820, 'Natural Gas': 490, 'Other': 490,
      'Solar': 48, 'Wind': 11, 'Nuclear': 12, 'Hydro': 24, 'Power Storage': 0}

def ercot_ci():
    raw = pd.read_csv('data/ercot_20260719_raw.csv')
    gen = raw.drop(columns='time').clip(lower=0)
    return (sum(gen[c] * EF[c] for c in gen.columns) / gen.sum(axis=1)).to_numpy()

def workloads(jobs):
    return {(d, ss): window_workload(jobs, dt.datetime(2017, 10, d), seed=ss)
            for d, ss in WINDOWS}

def e1(jobs):
    ws = workloads(jobs)
    sched = {'bin-packing': (BinPacking, {}), 'spread': (Spread, {}),
             'default-k8s': (DefaultK8s, {}), 'energy-only': (EnergyOnly, {}),
             'carbon-only': (CarbonOnly, {}),
             'CEI-static-0.15': (CEI, dict(lam=0.15)),
             'CEI-static-0.65': (CEI, dict(lam=0.65)),
             'CEI-adaptive': (CEI, dict(lam=0.35, adaptive=True))}
    rows = []
    for i, (d, ss) in enumerate(WINDOWS):
        for name, (c, k) in sched.items():
            r = run(c, seed=(WINDOWS.index((d, ss)) // 2) * 10 + ss, jobs=ws[(d, ss)], **k)
            r['scheduler'] = name; rows.append(r)
    pd.DataFrame(rows).to_csv('results/e1_philly_final.csv', index=False)

def e2(jobs):
    ci = ercot_ci(); g = lambda e: ci[min(int(e), 287)]
    th50 = np.percentile(ci, 50)
    class CarbonOnlyErcot(CarbonOnly):      # keeps the default threshold for tuned()
        defer_thresh = np.percentile(ci, 40)
    ws = workloads(jobs)
    sched = {'energy-only': (EnergyOnly, {}), 'carbon-only': (CarbonOnlyErcot, {}),
             'spread': (Spread, {}),
             'CEI-adaptive (no deferral)': (CEI, dict(lam=0.35, adaptive=True, carbon=False)),
             'CEI-adaptive + deferral': (CEI, dict(lam=0.35, adaptive=True, carbon=True, defer_thresh=th50))}
    rows = []
    for i, (d, ss) in enumerate(WINDOWS):
        for name, (c, k) in sched.items():
            r = run(c, seed=(WINDOWS.index((d, ss)) // 2) * 10 + ss,
                    jobs=ws[(d, ss)], carbon_fn=g, **k)
            r['scheduler'] = name; rows.append(r)
    pd.DataFrame(rows).to_csv('results/e2_ercot_final.csv', index=False)

def e3(jobs):
    ws = workloads(jobs); rows = []
    for lam in [0.05, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8]:
        for i, (d, ss) in enumerate(WINDOWS):
            r = run(CEI, seed=i, jobs=ws[(d, ss)], lam=lam)
            r['lam'] = lam; rows.append(r)
    pd.DataFrame(rows).to_csv('results/e3_frontier_10rep.csv', index=False)

def convergence(jobs):
    ws3 = [window_workload(jobs, dt.datetime(2017, 10, d), seed=0) for d in (10, 12, 17)]
    for st in [0.15, 0.35, 0.65, 0.90]:
        rs = [run(CEI, seed=i, jobs=w, lam=st, adaptive=True) for i, w in enumerate(ws3)]
        print(f"start={st:.2f} E={np.mean([r['energy_per_job'] for r in rs]):.1f} "
              f"viol={np.mean([r['sla_viol'] for r in rs]):.1f}% "
              f"lam_f={np.mean([r['lam_final'] for r in rs]):.2f}")

def e4(jobs):
    raw = load_philly()
    def ramp(day0, seed, base_keep=0.30):
        rng = np.random.default_rng(seed); out, jid = [], 0
        for (s, g, d) in raw:
            if not (day0 <= s < day0 + dt.timedelta(hours=24)): continue
            arr = int(((s - day0).total_seconds() / 60.0) // EPOCH_MIN)
            if rng.random() > min(1.0, base_keep * (0.5 + 1.5 * arr / 288)): continue
            dur = max(1, int(round(min(d, 24 * 60) / EPOCH_MIN)))
            out.append(Job(jid, arr, g, dur, 'training' if dur >= 6 else 'inference',
                           dur >= 6, 48 if dur >= 6 else 0)); jid += 1
        return out
    cfgs = {'energy-only': (EnergyOnly, {}), 'CEI-static': (CEI, dict(lam=0.35)),
            'CEI-adaptive': (CEI, dict(lam=0.35, adaptive=True))}
    series = {k: [] for k in cfgs}
    for i, d in enumerate((10, 12, 17)):
        w = ramp(dt.datetime(2017, 10, d), seed=i)
        for name, (c, k) in cfgs.items():
            r = run(c, seed=i, jobs=w, record_ts=True, **k)
            ts = np.array(r['ts_migr'][:288], float)
            series[name].append(np.pad(ts, (0, 288 - len(ts))))
    pd.DataFrame({k: np.mean(v, axis=0) for k, v in series.items()}
                 ).to_csv('results/e4a_ramp_series.csv', index=False)
    ws = workloads(jobs); rows = []
    pol = {'bin-packing': (BinPacking, {}), 'spread': (Spread, {}),
           'CEI (no centrality)': (CEI, dict(lam=0.35, adaptive=True, gamma=0.0)),
           'CEI-adaptive (full)': (CEI, dict(lam=0.35, adaptive=True))}
    for i, (d, ss) in enumerate(WINDOWS):
        for name, (c, k) in pol.items():
            r = run(c, seed=i, jobs=ws[(d, ss)], fail_epoch=144, **k)
            rows.append(dict(policy=name, load_central=r['load_central_pre'], lost=r['jobs_lost']))
    pd.DataFrame(rows).to_csv('results/e4b_failure_10rep.csv', index=False)

def e5(jobs):
    """Synthetic-workload frontier sweep — the cross-workload comparison that
    establishes the synthetic knee (lambda=0.65). jobs is unused: run() with
    jobs=None replays the synthetic Poisson stream (sim.synthetic_workload)."""
    rows = []
    for lam in [0.05, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 0.95]:
        for seed in range(10):
            r = run(CEI, seed=seed, lam=lam)
            r['lam'] = lam
            rows.append(r)
    pd.DataFrame(rows).to_csv('results/e5 synthetic sweep 10seed.csv', index=False)


def tuned(jobs):
    """Scheduler comparison on the synthetic workload (the operating point 'tuned
    on synthetic'); CEI-static uses the synthetic-optimal lambda=0.65."""
    sched = {'bin-packing': (BinPacking, {}), 'spread': (Spread, {}),
             'default-k8s': (DefaultK8s, {}), 'energy-only': (EnergyOnly, {}),
             'carbon-only': (CarbonOnly, {}),
             'CEI-static': (CEI, dict(lam=0.65)),
             'CEI-adaptive': (CEI, dict(lam=0.35, adaptive=True))}
    rows = []
    for seed in range(5):
        for name, (c, k) in sched.items():
            r = run(c, seed=seed, **k)
            r['scheduler'] = name
            rows.append(r)
    pd.DataFrame(rows).to_csv('results/tuned_synthetic_5seed.csv', index=False)


def sensitivity(jobs):
    """Controller sensitivity (paper Table III): sweep the clip floor lam_min and
    the dead-band fraction on the same three trace windows as convergence().
    Reports loaded-phase lam-bar and time-at-floor alongside violations and
    energy. (lam0 = 0.35; the eta sweep is described in the paper's prose.)"""
    ws3 = [window_workload(jobs, dt.datetime(2017, 10, d), seed=0) for d in (10, 12, 17)]
    configs = [('lam_min=0.05', dict(lam_min=0.05)),
               ('lam_min=0.10', dict(lam_min=0.10)),
               ('lam_min=0.15', dict(lam_min=0.15)),
               ('lam_min=0.20', dict(lam_min=0.20)),
               ('band b=0.85', dict(band=0.85)),
               ('no band (b=1.00)', dict(band=1.00))]
    rows = []
    for label, kw in configs:
        for i, w in enumerate(ws3):
            r = run(CEI, seed=i, jobs=w, lam=0.35, adaptive=True, record_lam=True, **kw)
            r['config'] = label
            rows.append(r)
    df = pd.DataFrame(rows)
    summ = df.groupby('config', sort=False).agg(
        lam_bar=('lam_bar', 'mean'), floor_pct=('floor_pct', 'mean'),
        sla_viol=('sla_viol', 'mean'), energy_per_job=('energy_per_job', 'mean')).round(2)
    summ.to_csv('results/e6_sensitivity.csv')
    print(summ)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    jobs = load_philly()
    steps = dict(e1=e1, e2=e2, e3=e3, e4=e4, e5=e5, tuned=tuned,
                 convergence=convergence, sensitivity=sensitivity)
    for k, f in steps.items():
        if which in (k, 'all'):
            print(f"--- {k}"); f(jobs)
