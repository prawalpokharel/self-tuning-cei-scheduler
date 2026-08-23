"""Adapter: Microsoft Philly trace -> simulator Job stream.
Picks a 24h window, maps each job to (arrival epoch, GPU demand, duration),
caps demand at node capacity (8), classifies short jobs as inference-like
(non-deferrable) and long jobs as training-like (deferrable, 4h window),
and subsamples to fit the 40-node x 8-GPU simulated cluster.
"""
import json, datetime as dt
import numpy as np
from sim import Job, EPOCH_MIN

def load_philly(path='trace-data/cluster_job_log'):
    raw = json.load(open(path))
    jobs = []
    for r in raw:
        if r['status'] != 'Pass' or not r['attempts']:
            continue
        a = r['attempts'][-1]
        try:
            sub = dt.datetime.strptime(r['submitted_time'], '%Y-%m-%d %H:%M:%S')
            st = dt.datetime.strptime(a['start_time'], '%Y-%m-%d %H:%M:%S')
            en = dt.datetime.strptime(a['end_time'], '%Y-%m-%d %H:%M:%S')
        except (TypeError, ValueError):
            continue
        gpus = sum(len(m['gpus']) for m in a['detail'])
        dur_min = (en - st).total_seconds() / 60.0
        if gpus < 1 or dur_min < 1:
            continue
        jobs.append((sub, min(float(gpus), 8.0), dur_min))
    return jobs

def window_workload(jobs, day0, seed, horizon=288, target_gpu_min=None):
    """Jobs submitted in [day0, day0+24h), subsampled to a load the
    320-GPU simulated cluster can host at moderate utilization."""
    rng = np.random.default_rng(seed)
    w = [(s, g, d) for (s, g, d) in jobs
         if day0 <= s < day0 + dt.timedelta(hours=24)]
    # target total GPU-minutes ~ 35% mean utilization of 320 GPUs over 24h
    cap_gpu_min = target_gpu_min or 0.35 * 320 * 24 * 60
    tot = sum(g * min(d, 24 * 60) for (_, g, d) in w)
    keep_p = min(1.0, cap_gpu_min / max(tot, 1))
    out, jid = [], 0
    for (s, g, d) in w:
        if rng.random() > keep_p:
            continue
        arr = int(((s - day0).total_seconds() / 60.0) // EPOCH_MIN)
        dur = max(1, int(round(min(d, 24 * 60) / EPOCH_MIN)))
        if dur >= 6:   # >=30 min: training-like, deferrable up to 4h
            out.append(Job(jid, arr, g, dur, 'training', True, 48))
        else:          # short: inference-like, latency-sensitive
            out.append(Job(jid, arr, g, dur, 'inference', False, 0))
        jid += 1
    return out

if __name__ == '__main__':
    jobs = load_philly()
    subs = [j[0] for j in jobs]
    print(f"parsed {len(jobs)} completed jobs, span {min(subs)} .. {max(subs)}")
    day0 = dt.datetime(2017, 10, 10)
    w = window_workload(jobs, day0, seed=0)
    dem = np.array([j.demand for j in w]); dur = np.array([j.duration for j in w])
    print(f"window {day0.date()}: {len(w)} jobs after subsample, "
          f"mean demand {dem.mean():.2f} GPUs, median dur {np.median(dur)*5:.0f} min, "
          f"{(dem>=4).mean()*100:.0f}% multi-GPU>=4")
