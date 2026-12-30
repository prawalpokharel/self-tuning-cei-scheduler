#!/usr/bin/env python3
"""Draw the paper's four figures from the current results CSVs.

    python experiments/make_figures.py            # run from the repo root

Reads the CSVs written by run_all.py and capped_packing.py and writes four PNGs into
figures/. The figures as published are in figures/paper/. The governance map differs
from the published one: it adds capped packing and has no "safe operating region".
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R, F = "results", "figures"
os.makedirs(F, exist_ok=True)

# ERCOT fuel-mix -> carbon intensity (same factors as run_all.ercot_ci)
EF = {"Coal and Lignite": 820, "Natural Gas": 490, "Other": 490, "Solar": 48,
      "Wind": 11, "Nuclear": 12, "Hydro": 24, "Power Storage": 0}


def _savings_resilience(csv):
    df = pd.read_csv(csv)
    g = df.groupby("scheduler").agg(E=("energy_per_job", "mean"),
                                    V=("sla_viol", "mean"))
    spread_e = g.loc["spread", "E"] if "spread" in g.index else g["E"].max()
    g["save"] = 100 * (spread_e - g["E"]) / spread_e
    g["resil"] = 100 - g["V"]
    return g, spread_e


def fig_governance_map():
    g, spread_e = _savings_resilience(f"{R}/e1_philly_final.csv")
    e3 = pd.read_csv(f"{R}/e3_frontier_10rep.csv").groupby("lam").agg(
        E=("energy_per_job", "mean"), V=("sla_viol", "mean"))
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.plot(100 * (spread_e - e3["E"]) / spread_e, 100 - e3["V"], "-o",
            color="steelblue", ms=4, lw=1.2, label="CEI governed sweep", zorder=2)
    style = {"spread": ("^", "green"), "default-k8s": ("s", "purple"),
             "energy-only": ("v", "magenta"), "carbon-only": ("s", "red"),
             "bin-packing": ("D", "black"), "CEI-adaptive": ("*", "orange")}
    for name, (m, c) in style.items():
        if name in g.index:
            ax.scatter(g.loc[name, "save"], g.loc[name, "resil"], marker=m,
                       s=260 if name == "CEI-adaptive" else 70, color=c,
                       edgecolor="k", linewidth=0.4, zorder=3, label=name)
    e10 = pd.read_csv(f"{R}/e10_capped_packing.csv")
    c = e10[e10.part == "paper"].groupby("policy")[["energy_per_job", "sla_viol"]].mean()
    ax.scatter(100 * (1 - c.energy_per_job["capped-5"] / spread_e),
               100 - c.sla_viol["capped-5"], marker="P", s=70, color="teal",
               edgecolor="k", linewidth=0.4, zorder=3, label="capped packing (5 GPUs)")
    ax.set_xlabel("Energy savings vs. spread (%)")
    ax.set_ylabel("Resilience (100 - SLA violations %)")
    ax.set_title("The Governance Map: Microsoft Philly Production Trace",
                 fontsize=8.5)
    ax.legend(fontsize=6, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{F}/fig_e3_governance_map.png", dpi=200)
    plt.close(fig)


def fig_carbon():
    raw = pd.read_csv(f"{R.replace('results', 'data')}/ercot_20260719_raw.csv")
    gen = raw.drop(columns="time").clip(lower=0)
    ci = (sum(gen[c] * EF[c] for c in gen.columns) / gen.sum(axis=1)).to_numpy()
    hours = np.arange(len(ci)) * 5 / 60.0
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.1))
    a1.plot(hours, ci, color="green", lw=1.2)
    a1.axhline(np.percentile(ci, 50), ls="--", color="gray", lw=0.9,
               label="deferral threshold (p50)")
    a1.set_xlabel("Hour (CT), 2026-07-19")
    a1.set_ylabel("gCO2/kWh")
    a1.set_title("ERCOT grid carbon intensity (real, 5-min)", fontsize=8.5)
    a1.legend(fontsize=6)
    a1.grid(alpha=0.3)
    e2 = pd.read_csv(f"{R}/e2_ercot_final.csv").groupby("scheduler").agg(
        C=("carbon_per_job", "mean"), V=("sla_viol", "mean"))
    for name, row in e2.iterrows():
        a2.scatter(row["C"], row["V"], s=70, label=name)
    a2.set_xlabel("Carbon per job (gCO2)")
    a2.set_ylabel("SLA violation rate (%)")
    a2.set_title("Carbon-resilience exchange on Philly workload", fontsize=8.5)
    a2.legend(fontsize=6)
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{F}/fig_e2_carbon_ercot.png", dpi=200)
    plt.close(fig)


def fig_oscillation():
    s = pd.read_csv(f"{R}/e4a_ramp_series.csv")
    fig, ax = plt.subplots(figsize=(5.0, 3.1))
    win = 9
    for col, c in [("energy-only", "red"), ("CEI-static", "steelblue"),
                   ("CEI-adaptive", "orange")]:
        if col in s.columns:
            sm = s[col].rolling(win, min_periods=1, center=True).mean()
            ax.plot(sm.index, sm, color=c, lw=1.3, label=col)
    ax.set_xlabel("Epoch (trace-derived load ramping 0.5x -> 2x)")
    ax.set_ylabel("Migrations per epoch (smoothed)")
    ax.set_title("Scheduling Oscillation Under Load Ramp (Philly trace)",
                 fontsize=8.5)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{F}/fig_e4a_oscillation.png", dpi=200)
    plt.close(fig)


def fig_failure():
    d = pd.read_csv(f"{R}/e4b_failure_10rep.csv")
    g = d.groupby("policy").agg(lost_m=("lost", "mean"), lost_s=("lost", "std"),
                                load=("load_central", "mean")).fillna(0)
    order = [p for p in ["bin-packing", "spread", "CEI (no centrality)",
                         "CEI-adaptive (full)"] if p in g.index]
    g = g.loc[order] if order else g
    fig, ax = plt.subplots(figsize=(5.0, 3.3))
    x = np.arange(len(g))
    ax.bar(x, g["lost_m"], yerr=g["lost_s"], capsize=4, color="crimson",
           alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(g.index, fontsize=7, rotation=10)
    ax.set_ylabel("Jobs lost to correlated failure")
    ax.set_title("Robustness to Correlated Failure of High-Centrality Nodes",
                 fontsize=8.5)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{F}/fig_e4b_failure.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_governance_map, fig_carbon, fig_oscillation, fig_failure):
        fn()
        print(f"wrote {fn.__name__}")
    print("figures/ regenerated.")
