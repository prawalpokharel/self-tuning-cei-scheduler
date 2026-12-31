"""Centrality-Entropy Index (CEI) energy-governed scheduling simulator.
Rebuilt from the paper spec: 40 nodes x 8 GPUs, 5-min epochs, 24h horizon,
P_idle=550W, P_peak=1500W, k=1.2, first-order thermal inertia, soft/hard
thermal thresholds, high-centrality node tier.
"""
import numpy as np
from dataclasses import dataclass, field, replace

EPOCH_MIN = 5.0
EPOCH_H = EPOCH_MIN / 60.0

@dataclass
class Job:
    jid: int
    arrival: int          # epoch index
    demand: float         # GPUs
    duration: int         # epochs
    jtype: str            # 'inference' | 'training'
    deferrable: bool
    defer_limit: int      # max epochs of deferral
    start: int = -1
    node: int = -1
    remaining: int = 0
    violated: bool = False
    finish: float = -1.0  # completion time in epochs (fractional if throttled)
    migrations: int = 0

@dataclass
class Cluster:
    n_nodes: int = 40
    cap: float = 8.0
    p_idle: float = 550.0
    p_peak: float = 1500.0
    k: float = 1.2
    migration_downtime_min: float = 0.0   # lost progress per migration (GPUs stay held)
    alpha_T: float = 0.7        # thermal inertia
    soft_T: float = 0.78        # service-degrading threshold
    hard_T: float = 0.92        # forced shed threshold
    throttle: float = 0.0       # fraction of speed lost at hard_T, < 1 (linear from soft_T)
    n_central: int = 8          # high-centrality tier
    c_low: float = 0.2
    c_high: float = 1.0
    central_nodes: tuple = None # ids of the central tier (None: nodes 0..n_central-1)
    fail_nodes: tuple = None    # nodes lost at fail_epoch (None: the central tier)
    def __post_init__(self):
        self.centrality = np.full(self.n_nodes, self.c_low)
        self.tier = (np.arange(min(self.n_central, self.n_nodes)) if self.central_nodes is None
                     else np.asarray(self.central_nodes, dtype=int))
        self.centrality[self.tier] = self.c_high
        if not 0.0 <= self.throttle < 1.0:
            raise ValueError('throttle must be in [0, 1)')
        self.avail = np.ones(self.n_nodes, dtype=bool)

def node_power(u, cl):
    u = np.clip(u, 0.0, 1.0)
    return np.where(u > 1e-9, cl.p_idle + (cl.p_peak - cl.p_idle) * u ** cl.k, 0.0)

def diurnal_carbon(epoch):
    """gCO2/kWh, diurnal: dirty evening peak, clean early afternoon (solar)."""
    h = (epoch * EPOCH_MIN / 60.0) % 24
    return 300 + 120 * np.sin((h - 17) / 24 * 2 * np.pi) - 60 * np.exp(-((h - 13) ** 2) / 8)

# ---------------- workload ----------------
def synthetic_workload(seed, horizon=288, target_jobs=500):
    rng = np.random.default_rng(seed)
    rate = target_jobs / horizon
    jobs, jid = [], 0
    for t in range(horizon):
        for _ in range(rng.poisson(rate)):
            if rng.random() < 0.7:   # inference: short, bursty, not deferrable
                d = rng.choice([0.25, 0.5, 1.0], p=[0.4, 0.35, 0.25])
                dur = max(1, int(rng.exponential(4)))
                jobs.append(Job(jid, t, d, dur, 'inference', False, 0))
            else:                    # training: long, deferrable up to 4h
                d = rng.choice([1.0, 2.0, 4.0, 8.0], p=[0.35, 0.35, 0.2, 0.1])
                dur = max(6, int(rng.exponential(40)))
                jobs.append(Job(jid, t, d, dur, 'training', True, 48))
            jid += 1
    return jobs

# ---------------- schedulers ----------------
def load_shares(used):
    tot = used.sum()
    return used / tot if tot > 0 else np.zeros_like(used)

def entropy(p):
    q = p[p > 0]
    return -(q * np.log(q)).sum()

def resilience(p, cl, gamma=0.5):
    n = cl.n_nodes
    Hmax = np.log(n)
    H = entropy(p) / Hmax if Hmax > 0 else 0.0
    Phi = (cl.centrality * p).sum() / cl.centrality.max()
    return H - gamma * Phi

def norm_energy(used, cl):
    u = used / cl.cap
    e = node_power(u, cl).sum()
    return e / (cl.n_nodes * cl.p_peak)

class Scheduler:
    name = 'base'
    def __init__(self, cl, seed=0, **kw):
        self.cl, self.rng = cl, np.random.default_rng(seed)
        self.kw = kw
    def place(self, job, used, T):          # -> node or -1 (reject/queue)
        raise NotImplementedError
    def rebalance(self, running, used, T, epoch, g):   # -> list of (job, new_node)
        return []
    def wants_defer(self, job, epoch, g):
        return False

def fit_nodes(demand, used, cl):
    return np.where((cl.cap - used >= demand - 1e-9) & cl.avail)[0]

class BinPacking(Scheduler):
    name = 'bin-packing'
    def place(self, job, used, T):
        f = fit_nodes(job.demand, used, self.cl)
        if len(f) == 0: return -1
        return f[np.argmax(used[f])]          # most-loaded feasible node

class Spread(Scheduler):
    name = 'spread'
    def place(self, job, used, T):
        f = fit_nodes(job.demand, used, self.cl)
        if len(f) == 0: return -1
        return f[np.argmin(used[f])]

class DefaultK8s(Scheduler):
    name = 'default-k8s'
    def place(self, job, used, T):            # least-requested scorer
        f = fit_nodes(job.demand, used, self.cl)
        if len(f) == 0: return -1
        score = (self.cl.cap - used[f]) / self.cl.cap
        best = f[score >= score.max() - 1e-9]
        return self.rng.choice(best)

class EnergyOnly(Scheduler):
    name = 'energy-only'
    def place(self, job, used, T):
        f = fit_nodes(job.demand, used, self.cl)
        if len(f) == 0: return -1
        active = f[used[f] > 0]
        return (active[np.argmax(used[active])] if len(active)
                else f[np.argmax(used[f])])
    def rebalance(self, running, used, T, epoch, g):
        # greedy reconsolidation each epoch: drain lightest active node
        moves = []
        u = used.copy()
        for _ in range(3):
            act = np.where(u > 0)[0]
            if len(act) <= 1: break
            light = act[np.argmin(u[act])]
            vict = [j for j in running if j.node == light]
            ok, planned = True, len(moves)
            for j in vict:
                tg = [i for i in act if i != light and self.cl.cap - u[i] >= j.demand]
                if not tg: ok = False; break
                t = max(tg, key=lambda i: u[i])
                moves.append((j, t)); u[t] += j.demand; u[light] -= j.demand
            if not ok:
                del moves[planned:]     # the node cannot be emptied, so move nothing
                break
        return moves

class CarbonOnly(EnergyOnly):
    name = 'carbon-only'
    defer_thresh = 300.0
    def wants_defer(self, job, epoch, g):
        return job.deferrable and g(epoch) > self.defer_thresh

class CEI(Scheduler):
    name = 'CEI-static'
    def __init__(self, cl, seed=0, lam=0.35, gamma=0.5, w_m=0.02,
                 adaptive=False, carbon=False, eta=0.02, target_head=0.15,
                 defer_thresh=330.0, lam_min=0.15, lam_max=0.90, band=0.92):
        super().__init__(cl, seed)
        self.lam, self.gamma, self.w_m = lam, gamma, w_m
        self.adaptive, self.carbon = adaptive, carbon
        self.eta, self.target_head = eta, target_head
        self.defer_thresh = defer_thresh
        # clip bounds + hysteresis dead-band fraction, exposed for the Table III
        # sensitivity sweep. Defaults reproduce the paper's fixed configuration.
        self.lam_min, self.lam_max, self.band = lam_min, lam_max, band
        self.release_cap = 4
        if adaptive: self.name = 'CEI-adaptive'
    def _J(self, used, g_epoch=None):
        p = load_shares(used)
        R = resilience(p, self.cl, self.gamma)
        E = norm_energy(used, self.cl)
        return (1 - self.lam) * R - self.lam * E
    def place(self, job, used, T, g_epoch=None):
        f = fit_nodes(job.demand, used, self.cl)
        if len(f) == 0: return -1
        f = f[T[f] < self.cl.soft_T * 0.95] if (T[f] < self.cl.soft_T * 0.95).any() else f
        best, bJ = -1, -1e18
        for i in f:
            u2 = used.copy(); u2[i] += job.demand
            J = self._J(u2, g_epoch)
            if J > bJ: bJ, best = J, i
        return best
    def rebalance(self, running, used, T, epoch, g):
        moves, u = [], used.copy()
        base = self._J(u, g(epoch))
        for _ in range(2):
            hot = np.where(T > self.cl.soft_T)[0]
            if len(hot) == 0: break
            h = hot[np.argmax(T[hot])]
            # j.node is only updated after rebalance() returns, so skip jobs already moved
            vict = sorted([j for j in running if j.node == h and all(j is not m[0] for m in moves)],
                          key=lambda j: j.demand)
            if not vict: break
            j = vict[0]
            tg = [i for i in range(self.cl.n_nodes)
                  if i != h and self.cl.avail[i] and self.cl.cap - u[i] >= j.demand and T[i] < self.cl.soft_T * 0.9]
            if not tg: break
            t = max(tg, key=lambda i: (self._J_after(u, j, h, i, g(epoch))))
            gain = self._J_after(u, j, h, t, g(epoch)) - base - self.w_m
            if gain <= 0: break
            moves.append((j, t)); u[h] -= j.demand; u[t] += j.demand
            base = self._J(u, g(epoch))
        # consolidation drain: retire lightest active node when governance favors it
        if self.lam > 0.45:
            for _ in range(2):
                act = np.where(u > 0)[0]
                if len(act) <= 1: break
                light = act[np.argmin(u[act])]
                vict = [j for j in running if j.node == light and all(j is not m[0] for m in moves)]
                if not vict or u[light] > 0.35 * self.cl.cap: break
                plan, u2, ok = [], u.copy(), True
                for j in vict:
                    tg = [i for i in act if i != light and self.cl.cap - u2[i] >= j.demand
                          and T[i] < self.cl.soft_T * 0.85]
                    if not tg: ok = False; break
                    t2 = max(tg, key=lambda i: u2[i])
                    plan.append((j, t2)); u2[t2] += j.demand; u2[light] -= j.demand
                if not ok: break
                gain = self._J(u2, g(epoch)) - base - self.w_m * len(plan)
                if gain <= 0: break
                for (j, t2) in plan:
                    moves.append((j, t2)); u[j.node] -= j.demand; u[t2] += j.demand
                base = self._J(u, g(epoch))
        return moves
    def _J_after(self, u, j, src, dst, ge):
        u2 = u.copy(); u2[src] -= j.demand; u2[dst] += j.demand
        return self._J(u2, ge)
    def recalibrate(self, T):
        if not self.adaptive: return
        soft = self.cl.soft_T
        if (T > soft).any():             step = -6.0 * self.eta  # violation: back off hard
        elif (T > soft * self.band).any(): step = 0.0             # near the edge: hold
        else:                            step = self.eta         # cool: consolidate more
        self.lam = float(np.clip(self.lam + step, self.lam_min, self.lam_max))
    def wants_defer(self, job, epoch, g):
        if not (self.carbon and job.deferrable): return False
        return g(epoch) > self.defer_thresh

# ---------------- engine ----------------
def run(scheduler_cls, seed, jobs=None, horizon=288, carbon_fn=diurnal_carbon,
        record_ts=False, record_lam=False, record_power=False, fail_epoch=None, cluster=None, **kw):
    cl = replace(cluster) if cluster is not None else Cluster()   # fresh state per run
    sched = scheduler_cls(cl, seed=seed, **kw)
    if jobs is None:
        jobs = synthetic_workload(seed, horizon)
    jobs = [Job(**{**j.__dict__}) for j in jobs]      # deep copy
    by_arrival = {}
    for j in jobs: by_arrival.setdefault(j.arrival, []).append(j)
    used = np.zeros(cl.n_nodes); T = np.zeros(cl.n_nodes)
    running, queue, done = [], [], []
    ts_migr = []; ts_power = []; lam_traj = []; load_central_pre = None; jobs_lost = 0
    load_failed_pre = None; gpu_h_lost = gpu_h_unfinished = 0.0
    energy_wh = 0.0; carbon_g = 0.0; migrations = 0
    viol_epochs = 0; thermal_var = []; epochs_run = 0
    cool_excess = 0.0
    gpus_migrated = 0.0; node_starts = 0; empty_node_epochs = 0; was_on = np.zeros(cl.n_nodes, dtype=bool)
    for t in range(horizon * 6):                     # drain; stops once all jobs finish
        epochs_run += 1
        m0 = migrations
        if fail_epoch is not None and t == fail_epoch:
            tier = cl.tier
            tot = used.sum()
            load_central_pre = 100.0 * used[tier].sum() / tot if tot > 0 else 0.0
            failed = tier if cl.fail_nodes is None else np.asarray(cl.fail_nodes, dtype=int)
            load_failed_pre = 100.0 * used[failed].sum() / tot if tot > 0 else 0.0
            dead = [j for j in running if j.node in failed]
            jobs_lost = len(dead)
            # GPU-hours already spent on the lost jobs, and what they still had to run
            gpu_h_lost = sum(j.demand * (t - j.start) for j in dead) * EPOCH_H
            gpu_h_unfinished = sum(j.demand * j.remaining for j in dead) * EPOCH_H
            for j in dead:
                running.remove(j)
            used[failed] = 0.0; T[failed] = 0.0
            cl.avail[failed] = False
        arrivals = by_arrival.get(t, [])
        queue.extend(arrivals)
        nq = []; released = 0
        for j in queue:
            was_deferred = getattr(j, '_was_def', False)
            if sched.wants_defer(j, t, carbon_fn) and t - j.arrival < j.defer_limit:
                j._was_def = True; nq.append(j); continue
            if (was_deferred and t - j.arrival < j.defer_limit
                    and isinstance(sched, CEI) and released >= getattr(sched,'release_cap',4)):
                nq.append(j); continue          # resilience-capped release
            node = (sched.place(j, used, T, carbon_fn(t)) if isinstance(sched, CEI)
                    else sched.place(j, used, T))
            if node < 0: nq.append(j); continue
            if was_deferred: released += 1
            j.node, j.start, j.remaining = node, t, j.duration
            used[node] += j.demand; running.append(j)
        queue = nq
        # rebalance / migrations
        for (j, dst) in sched.rebalance(running, used, T, t, carbon_fn):
            used[j.node] -= j.demand; used[dst] += j.demand
            j.node = dst; j.migrations += 1; migrations += 1
            j.remaining += cl.migration_downtime_min / EPOCH_MIN; gpus_migrated += j.demand
        # hard threshold: forced shed
        for i in np.where(T > cl.hard_T)[0]:
            vict = [j for j in running if j.node == i]
            for j in vict[: max(1, len(vict)//2)]:
                tg = [x for x in range(cl.n_nodes) if x != i and cl.avail[x] and cl.cap - used[x] >= j.demand]
                if tg:
                    dst = min(tg, key=lambda x: T[x])
                    used[i] -= j.demand; used[dst] += j.demand
                    j.node = dst; j.migrations += 1; migrations += 1
                    j.remaining += cl.migration_downtime_min / EPOCH_MIN; gpus_migrated += j.demand
        # thermal update
        u = used / cl.cap
        T = cl.alpha_T * T + (1 - cl.alpha_T) * (u * 1.08)
        # metrics
        pw = node_power(u, cl).sum()
        is_on = u > 1e-9
        node_starts += int((is_on & ~was_on).sum()); empty_node_epochs += int((~is_on).sum())
        was_on = is_on
        energy_wh += pw * EPOCH_H
        if record_power: ts_power.append(float(pw))
        carbon_g += pw * EPOCH_H / 1000.0 * carbon_fn(t)
        hot = T > cl.soft_T
        if hot.any():
            viol_epochs += 1
            for j in running:
                if hot[j.node]: j.violated = True
        # progress a throttled node fails to make this epoch (0 when throttle is 0)
        lost = cl.throttle * np.clip((T - cl.soft_T) / (cl.hard_T - cl.soft_T), 0.0, 1.0)
        for j in running:
            j.finish = t + min(1.0, j.remaining / (1.0 - lost[j.node]))   # final if it ends here
            j.remaining += lost[j.node]
        cool_excess += np.clip(T - 0.6, 0, None).sum()
        thermal_var.append(T.var())
        # progress jobs
        still = []
        for j in running:
            j.remaining -= 1
            if j.remaining <= 1e-9:
                used[j.node] -= j.demand; done.append(j)
            else: still.append(j)
        running = still
        if record_ts: ts_migr.append(migrations - m0)
        # record the governance weight actually used this LOADED epoch (before the
        # end-of-epoch recalibration; the post-workload drain is excluded so the
        # loaded-phase lam-bar / floor statistics of Table III can be reconstructed)
        if record_lam and isinstance(sched, CEI) and t < horizon and (used.sum() > 0 or queue):
            lam_traj.append(sched.lam)
        if isinstance(sched, CEI): sched.recalibrate(T)
        if t >= horizon and not running and not queue: break
    n_done = len(done) or np.nan         # per-job metrics are undefined with no completed job
    viol_rate = 100.0 * sum(j.violated for j in done) / n_done
    size = np.array([j.demand * j.duration for j in done] or [np.nan])
    viol_gpu_h = 100.0 * float(size @ np.array([j.violated for j in done] or [0])) / size.sum()
    # service metrics over completed jobs; slowdown = turnaround / ideal runtime
    wait = np.array([j.start - j.arrival for j in done] or [np.nan]) * EPOCH_MIN
    slow = np.array([(j.finish - j.arrival) / j.duration for j in done] or [np.nan])
    pue = 1.05 + 0.9 * cool_excess / (epochs_run * cl.n_nodes)
    lam_min = getattr(sched, 'lam_min', 0.15)
    lam_bar = float(np.mean(lam_traj)) if lam_traj else None
    floor_pct = (100.0 * float(np.mean([1.0 if x <= lam_min + 1e-9 else 0.0
                                        for x in lam_traj])) if lam_traj else None)
    return dict(scheduler=sched.name, seed=seed,
                energy_per_job=energy_wh / n_done,
                pue=pue, sla_viol=viol_rate, sla_viol_gpu_h=viol_gpu_h,
                oscillation=migrations / epochs_run,
                migrations=migrations, gpus_migrated=gpus_migrated, node_starts=node_starts,
                empty_node_epochs=empty_node_epochs,
                thermal_var=float(np.mean(thermal_var)),
                carbon_per_job=carbon_g / n_done,
                jobs_done=len(done), lam_final=getattr(sched, 'lam', None),
                jobs_unfinished=len(jobs) - len(done) - jobs_lost,
                wait_mean_min=float(wait.mean()), wait_p95_min=float(np.percentile(wait, 95)),
                slowdown_mean=float(slow.mean()), slowdown_p95=float(np.percentile(slow, 95)),
                lam_bar=lam_bar, floor_pct=floor_pct,
                ts_migr=ts_migr if record_ts else None,
                load_central_pre=load_central_pre, jobs_lost=jobs_lost,
                load_failed_pre=load_failed_pre,
                gpu_h_lost=gpu_h_lost, gpu_h_unfinished=gpu_h_unfinished,
                **(dict(ts_power=ts_power) if record_power else {}))

SCHEDULERS = {
    'bin-packing': (BinPacking, {}),
    'spread': (Spread, {}),
    'default-k8s': (DefaultK8s, {}),
    'energy-only': (EnergyOnly, {}),
    'carbon-only': (CarbonOnly, {}),
    'CEI-static': (CEI, dict(lam=0.35)),
    'CEI-adaptive': (CEI, dict(lam=0.35, adaptive=True, carbon=True)),
}

if __name__ == '__main__':
    import pandas as pd, sys
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
    rows = [run(c, s, **k) for s in seeds for c, k in SCHEDULERS.values()]
    df = pd.DataFrame(rows)
    print(df.groupby('scheduler')[['energy_per_job','sla_viol','oscillation',
          'thermal_var','carbon_per_job','pue']].mean().round(2))
