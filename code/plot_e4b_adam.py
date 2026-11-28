"""E4b extension: GD vs Adam under device noise (FakeManilaV2, N = 5, blocks 2/4/6/8).
results/e4b_runs*.csv (GD) + results/e4b_adam_runs*.csv (Adam) -> results/e4b_adam_summary.csv,
figures/e4b_gd_vs_adam_5q.{png,pdf}. Zero init without noise is excluded (round-off artifact, see plot_e4b.py).
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "figures")
COL = {"gaussian": "#d62728", "uniform": "#1f77b4", "zero": "#2ca02c"}
BLOCKS = [2, 4, 6, 8]
key = ["opt", "blocks", "init", "noise", "seed"]

gd = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RES, "e4b_runs*.csv"))]).assign(opt="gd")
ad = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RES, "e4b_adam_runs*.csv"))])
df = pd.concat([gd, ad], ignore_index=True)
df = df[(df.qubits == 5) & (df.blocks.isin(BLOCKS))].drop_duplicates(key + ["step"])
df = df[~((df.init == "zero") & (df.noise == "off"))]
E0 = df.E0.iloc[0]
last = df[df.step == df.step.max()]
clean_last = df.dropna(subset=["energy_noiseless"]).sort_values("step").groupby(key).tail(1)
runs = last[key + ["energy"]].merge(clean_last[key + ["energy_noiseless"]], on=key)
summ = runs.groupby(["opt", "blocks", "init", "noise"]).agg(
    seeds=("seed", "size"), E_final_mean=("energy", "mean"), E_final_std=("energy", "std"),
    E_clean_mean=("energy_noiseless", "mean"), E_clean_std=("energy_noiseless", "std")).reset_index()
summ.to_csv(os.path.join(RES, "e4b_adam_summary.csv"), index=False)
piv = summ[summ.noise == "on"].pivot_table(index=["opt", "blocks"], columns="init", values="E_final_mean")
piv["gap_G_minus_U"] = piv["gaussian"] - piv["uniform"]
print("Final NOISY loss (noise on):\n", piv.round(3).to_string())
pc = summ[summ.noise == "on"].pivot_table(index=["opt", "blocks"], columns="init", values="E_clean_mean")
print("Noiseless energy of parameters trained WITH noise:\n", pc.round(3).to_string())
po = summ[summ.noise == "off"].pivot_table(index=["opt", "blocks"], columns="init", values="E_final_mean")
print("Final loss, noise OFF:\n", po.round(3).to_string())

fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
panels = [(axes[0, 1], "on", "E_final_mean", "E_final_std", "(b) final NOISY training loss vs depth"),
          (axes[1, 0], "on", "E_clean_mean", "E_clean_std", "(c) NOISELESS energy of parameters trained with noise"),
          (axes[1, 1], "off", "E_final_mean", "E_final_std", "(d) control: final loss with noise OFF")]
for ax, noise, col, err, title in panels:
    for init, c in COL.items():
        for opt, ls, mk in (("gd", "-", "o"), ("adam", "--", "^")):
            d = summ[(summ.opt == opt) & (summ.init == init) & (summ.noise == noise)].sort_values("blocks")
            if d.empty:
                continue
            ax.errorbar(d.blocks, d[col], yerr=d[err].fillna(0), color=c, ls=ls, marker=mk, capsize=2,
                        label=f"{init}, {opt.upper()}")
    ax.axhline(E0, color="k", ls=":", lw=1)
    ax.set_title(title, fontsize=9); ax.set_xlabel("blocks"); ax.set_xticks(BLOCKS); ax.grid(alpha=0.3)
axes[0, 1].legend(fontsize=7)
ax = axes[0, 0]
for init, c in COL.items():
    for opt, ls in (("gd", "-"), ("adam", "--")):
        d = df[(df.opt == opt) & (df.blocks == 8) & (df.init == init) & (df.noise == "on")]
        m = d.groupby("step").energy.agg(["mean", "std"])
        ax.plot(m.index, m["mean"], color=c, ls=ls, label=f"{init}, {opt.upper()}")
        ax.fill_between(m.index, m["mean"] - m["std"].fillna(0), m["mean"] + m["std"].fillna(0), color=c, alpha=0.12)
ax.set_title("(a) noisy training loss at 8 blocks (154 two-qubit gates)", fontsize=9)
ax.set_xlabel("step"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
fig.suptitle("E4b extension: GD (solid) vs Adam (dashed), lr 0.01, FakeManilaV2 noise model, N = 5, 100 steps; "
             "mean $\\pm$ std over 3 seeds (zero init: 1 run)", fontsize=9)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"e4b_gd_vs_adam_5q.{ext}"), dpi=150)
print("saved figures/e4b_gd_vs_adam_5q.png/.pdf, results/e4b_adam_summary.csv")
