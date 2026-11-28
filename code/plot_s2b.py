"""S2b vs S2: summary table and figures (claude/s2b-dense-encoding-plan.md, Sec. 4).
Inputs : results/s2_train.csv, results/s2b_train_*.csv, results/s2_gradsweep_raw.csv, results/s2b_gradsweep_raw.csv,
         results/s2b_baselines.csv
Outputs: results/s2b_summary.csv (per opt/init, both studies), results/s2b_paired.csv,
         figures/s2b_training.{png,pdf} (S2b curves, same layout as S2), figures/s2b_dense_vs_angle.{png,pdf}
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
INITS = ("gaussian", "uniform", "zero")

s2 = pd.read_csv(os.path.join(RES, "s2_train.csv")).assign(study="S2: 12 q, 12 features")
s2b = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, "s2b_train_*.csv")))],
                ignore_index=True).assign(study="S2b: 15 q, 30 features")
t = pd.concat([s2, s2b], ignore_index=True)
ev = t.dropna(subset=["test_mse"])
last = t.step.max()

runs = []
for (study, opt, init, seed), d in ev.groupby(["study", "opt", "init", "seed"]):
    d = d.sort_values("step")
    hit = d[d.test_mse <= 0.35]
    runs.append({"study": study, "opt": opt, "init": init, "seed": seed,
                 "test_acc0": d.test_acc.iloc[0], "test_mse0": d.test_mse.iloc[0],
                 "test_acc": d.test_acc.iloc[-1], "test_mse": d.test_mse.iloc[-1],
                 "train_mse": d.train_mse.iloc[-1], "steps_to_mse_0p35": hit.step.iloc[0] if len(hit) else np.nan})
runs = pd.DataFrame(runs)
summ = runs.groupby(["study", "opt", "init"]).agg(
    seeds=("seed", "size"), test_acc0=("test_acc0", "mean"), test_mse0=("test_mse0", "mean"),
    test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
    test_mse_mean=("test_mse", "mean"), test_mse_std=("test_mse", "std"), train_mse_mean=("train_mse", "mean"),
    steps_to_mse_0p35=("steps_to_mse_0p35", "mean"), runs_reaching_0p35=("steps_to_mse_0p35", "count")).reset_index()
summ.to_csv(os.path.join(RES, "s2b_summary.csv"), index=False)

paired = []
for (study, opt), d in runs.groupby(["study", "opt"]):
    w = d.pivot(index="seed", columns="init", values="test_mse")
    for other in ("uniform", "zero"):
        if {"gaussian", other} <= set(w.columns):
            diff = (w["gaussian"] - w[other]).dropna()
            paired.append({"study": study, "opt": opt, "comparison": f"gaussian - {other} (final test MSE)",
                           "n": len(diff), "mean_diff": diff.mean(), "std_diff": diff.std(),
                           "gaussian_better_in": int((diff < 0).sum())})
paired = pd.DataFrame(paired)
paired.to_csv(os.path.join(RES, "s2b_paired.csv"), index=False)

ga = pd.read_csv(os.path.join(RES, "s2_gradsweep_raw.csv")).assign(study="S2 (1 feature/qubit)")
gb = pd.read_csv(os.path.join(RES, "s2b_gradsweep_raw.csv")).assign(study="S2b (2 features/qubit)")
gs = pd.concat([ga, gb]).groupby(["study", "qubits", "init"]).sq_norm.agg(["mean", "sem", "size"]).reset_index()
gs.to_csv(os.path.join(RES, "s2b_gradsweep_summary.csv"), index=False)

pd.set_option("display.width", 250)
print(summ.round(3).to_string(index=False))
print(paired.round(3).to_string(index=False))
print(gs[gs.qubits >= 12].round(4).to_string(index=False))

# ---- figure 1: S2b training curves (same layout as figures/s2_training.png) ----
opts = [o for o in ("adam", "gd") if o in s2b.opt.unique()]
fig, axes = plt.subplots(len(opts), 3, figsize=(14, 3.6 * len(opts)), squeeze=False)
evb = s2b.dropna(subset=["test_mse"])
for i, opt in enumerate(opts):
    for j, (col, lab, src) in enumerate([("test_mse", "test MSE", evb), ("test_acc", "test accuracy", evb),
                                         ("batch_grad_sq", r"batch $\|\nabla\|^2$", s2b.dropna(subset=["batch_grad_sq"]))]):
        ax = axes[i, j]
        for init, c in COL.items():
            d = src[(src.opt == opt) & (src.init == init)].groupby("step")[col].agg(["mean", "std"]).reset_index()
            if d.empty:
                continue
            if col == "batch_grad_sq":
                d["mean"] = d["mean"].rolling(5, min_periods=1).mean()
            ax.plot(d.step, d["mean"], color=c, label=init)
            if col != "batch_grad_sq":
                ax.fill_between(d.step, d["mean"] - d["std"].fillna(0), d["mean"] + d["std"].fillna(0), color=c, alpha=0.2)
        if col == "batch_grad_sq":
            ax.set_yscale("log")
        ax.set_title(f"{opt.upper()}: {lab}", fontsize=9); ax.grid(alpha=0.3); ax.set_xlabel("step")
axes[0, 0].legend(fontsize=8)
fig.suptitle("S2b: QNN classifier, digits 3 vs 8, 15 qubits, dense encoding RY(PC q) RX(PC 15+q) = 30 features, "
             "300 params, lr 0.01, batch 16; mean $\\pm$ 1 std over seeds", fontsize=9)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"s2b_training.{ext}"), dpi=150)

# ---- figure 2: S2 vs S2b comparison ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, opt in zip(axes[:2], ("adam", "gd")):
    x = np.arange(3)
    for k, (study, hatch) in enumerate((("S2: 12 q, 12 features", ""), ("S2b: 15 q, 30 features", "//"))):
        d = summ[(summ.study == study) & (summ.opt == opt)].set_index("init").reindex(INITS)
        ax.bar(x + (k - 0.5) * 0.38, d.test_mse_mean, 0.38, yerr=d.test_mse_std.fillna(0), capsize=3,
               color=[COL[i] for i in INITS], hatch=hatch, edgecolor="k", alpha=0.85, label=study)
    ax.set_xticks(x); ax.set_xticklabels(INITS); ax.set_ylabel("final test MSE (100 steps)")
    ax.set_title(f"{opt.upper()}: final test MSE (plain = S2, hatched = S2b)", fontsize=9); ax.grid(alpha=0.3, axis="y")
ax = axes[2]
for study, mk in (("S2 (1 feature/qubit)", "o"), ("S2b (2 features/qubit)", "s")):
    for init in INITS:
        d = gs[(gs.study == study) & (gs.init == init)]
        ax.errorbar(d.qubits, d["mean"], yerr=d["sem"], color=COL[init], marker=mk, ls="-" if mk == "o" else "none",
                    ms=7 if mk == "s" else 4, capsize=2, label=f"{init}, {study.split(' ')[0]}")
ax.set_yscale("log"); ax.set_xlabel("qubits"); ax.set_ylabel(r"$\mathbb{E}\|\nabla \mathrm{MSE}\|^2$ at init")
ax.set_title("gradient at initialization (S2 sweep: lines; S2b at 15 q: squares)", fontsize=9)
ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3, which="both")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"s2b_dense_vs_angle.{ext}"), dpi=150)
print("saved figures/s2b_training.*, figures/s2b_dense_vs_angle.*, results/s2b_summary.csv, results/s2b_paired.csv")
