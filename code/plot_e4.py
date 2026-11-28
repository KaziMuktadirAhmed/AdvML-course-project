"""E4: shot cost to reach a target energy (results/e4_shots_runs.csv -> results/e4_summary.csv,
figures/e4_shot_cost.{png,pdf}). Targets: 70% and 80% of E0 (decided on the exact energy of the current parameters).
shots = 0 is exact expectations; its "shots to target" is undefined, so only steps / circuit executions are reported.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "figures")
COL = {"gaussian": "#d62728", "uniform": "#1f77b4", "zero": "#2ca02c"}
FRACS = (0.7, 0.8)

df = pd.read_csv(os.path.join(RES, "e4_shots_runs.csv"))
E0, n, blocks, P = df.E0.iloc[0], df.qubits.iloc[0], df.blocks.iloc[0], df.params.iloc[0]
runs = []
for (init, shots, seed), d in df.groupby(["init", "shots", "seed"]):
    d = d.sort_values("step")
    r = {"init": init, "shots": shots, "seed": seed, "E_final": d.energy_exact.iloc[-1]}
    for fr in FRACS:
        hit = d[d.energy_exact <= fr * E0]
        tag = f"{int(fr * 100)}"
        r[f"steps_to_{tag}"] = hit.step.iloc[0] if len(hit) else np.nan
        r[f"execs_to_{tag}"] = hit.circuit_execs.iloc[0] if len(hit) else np.nan
        r[f"shots_to_{tag}"] = hit.total_shots.iloc[0] if (len(hit) and shots > 0) else np.nan
    runs.append(r)
runs = pd.DataFrame(runs)
agg = {"seeds": ("seed", "size"), "E_final_mean": ("E_final", "mean"), "E_final_std": ("E_final", "std")}
for fr in FRACS:
    tag = f"{int(fr * 100)}"
    agg.update({f"steps_to_{tag}_mean": (f"steps_to_{tag}", "mean"), f"reached_{tag}": (f"steps_to_{tag}", "count"),
                f"execs_to_{tag}_mean": (f"execs_to_{tag}", "mean"), f"shots_to_{tag}_mean": (f"shots_to_{tag}", "mean")})
summ = runs.groupby(["init", "shots"]).agg(**agg).reset_index()
summ.to_csv(os.path.join(RES, "e4_summary.csv"), index=False)
pd.set_option("display.width", 250)
print(f"N = {n}, {blocks} blocks, {P} params, E0 = {E0:.3f}; per step: {3 * (2 * P + 1)} circuit executions")
print(summ.round(2).to_string())

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
ax = axes[0]
for init, c in COL.items():
    for shots, ls in ((0, "-"), (100, ":"), (1000, "--")):
        d = df[(df.init == init) & (df.shots == shots)].groupby("step").energy_exact.mean()
        if not d.empty:
            ax.plot(d.index, d.values, color=c, ls=ls, label=f"{init}, {'exact' if shots == 0 else f'{shots} shots'}")
for fr in FRACS:
    ax.axhline(fr * E0, color="grey", ls="-.", lw=0.8)
ax.axhline(E0, color="k", ls=":", lw=1)
ax.set_xlabel("GD step"); ax.set_ylabel("energy (exact, of current parameters)")
ax.set_title(f"(a) training curves, N = {n}, {blocks} blocks (targets 70%/80% of $E_0$ dash-dot)", fontsize=9)
ax.legend(fontsize=6, ncol=2); ax.grid(alpha=0.3)
for ax, fr in zip(axes[1:], FRACS):
    tag = f"{int(fr * 100)}"
    for init, c in COL.items():
        d = summ[(summ.init == init) & (summ.shots > 0)].sort_values("shots")
        ax.plot(d.shots, d[f"shots_to_{tag}_mean"], color=c, marker="o", label=init)
        for _, r in d.iterrows():
            if r[f"reached_{tag}"] < r.seeds:
                ax.annotate(f"{int(r[f'reached_{tag}'])}/{int(r.seeds)}", (r.shots, r[f"shots_to_{tag}_mean"]),
                            fontsize=7, color=c, xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=0.3, which="both")
    ax.set_xlabel("shots per circuit"); ax.set_ylabel("total shots to reach target")
    ax.set_title(f"({'b' if tag == '70' else 'c'}) total shots to reach {tag}% of $E_0$ ({fr * E0:.2f}); "
                 "label = runs reaching it", fontsize=9)
    ax.legend(fontsize=7)
fig.suptitle(f"E4: measurement cost, finite-shot parameter-shift GD (lr 0.01), {3 * (2 * P + 1)} circuit executions per "
             "step, mean over 3 seeds", fontsize=9)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"e4_shot_cost.{ext}"), dpi=150)
print("saved figures/e4_shot_cost.png/.pdf, results/e4_summary.csv")
