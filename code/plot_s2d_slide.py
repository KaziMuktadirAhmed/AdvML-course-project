"""Slide figure for S2d: the plotting block of run_s2d.py (report stage), run on results/s2d_train.csv."""
import os, sys
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(ROOT, "results", "s2d_train.csv"))
INITS = ("gaussian", "uniform", "zero")
steps = int(d.step.max())
P = {"fig": os.path.join(ROOT, "figures", "s2d_training"), "slide_fig": os.path.join(ROOT, "figures", "slides", "slide_s2d")}
C = {"gaussian": "#d62728", "uniform": "#1f77b4", "zero": "#2ca02c"}
plt.rcParams.update({"font.size": 20, "axes.titlesize": 22, "axes.labelsize": 21, "xtick.labelsize": 18,
                     "ytick.labelsize": 18, "legend.fontsize": 18, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 3, "axes.grid": True, "grid.alpha": 0.25})
opts = [o for o in ("gd", "adam") if o in set(d.opt)]
fig, axs = plt.subplots(1, len(opts), figsize=(6.25 * len(opts), 6.4), sharey=True, squeeze=False)
for ax, opt in zip(axs[0], opts):
    e = d[d.opt == opt].dropna(subset=["test_mse"])
    for init in INITS:
        g = e[e.init == init].groupby("step").test_mse
        if not len(g):
            continue
        mu, sd = g.mean(), g.std().fillna(0)
        ax.plot(mu.index, mu, marker="o", ms=7, color=C[init], label=init.capitalize())
        ax.fill_between(mu.index, mu - sd, mu + sd, color=C[init], alpha=0.18, lw=0)
    ax.axhline(1.0, ls=":", color="0.4", lw=2)
    if opt == opts[0]:
        ax.text(0.98 * steps, 1.03, "chance level", ha="right", va="bottom", fontsize=16, color="0.35")
    ax.set_title("Gradient descent" if opt == "gd" else "Adam")
    ax.set_xlabel("Training step")
    ax.set_xlim(0, steps)
axs[0][0].set_ylabel("Test MSE")
axs[0][-1].legend(loc="upper right")
fig.suptitle("QNN classifier on MNIST 3 vs 8 (784 pixels → 30 PCA features), 15 qubits", fontsize=20, y=1.02)
for path in (P["fig"], P["slide_fig"]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
