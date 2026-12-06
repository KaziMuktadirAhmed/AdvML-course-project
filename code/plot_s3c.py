"""Re-plot the S3c figure (classifier under device noise) from results/s3c_train.csv.

Same panels as run_s3c.py's report stage; the legend now sits above the panels so it never covers a curve.
Usage: python code/plot_s3c.py   (writes figures/s3c_noisy_classifier.{png,pdf} and figures/slides/slide_s3c.{png,pdf})
Report mode (Dec 6): REPORT_NO_TITLES=1 leaves out the figure title (it goes in the LaTeX caption), puts the legend
under the panels, and writes only report/figures/s3c_noisy_classifier.{png,pdf}. Run it through run_report_figs.py.
"""
import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if len(sys.argv) < 2 else sys.argv[1]
REPORT = os.environ.get("REPORT_NO_TITLES") == "1"
d = pd.read_csv(os.path.join(ROOT, "results", "s3c_train.csv"))
INITS = ("gaussian", "uniform", "zero")
C = {"gaussian": "#d62728", "uniform": "#1f77b4", "zero": "#2ca02c"}
plt.rcParams.update({"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 19, "xtick.labelsize": 16,
                     "ytick.labelsize": 16, "legend.fontsize": 18, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 3, "axes.grid": True, "grid.alpha": 0.25})
blocks = int(d.blocks.max())
d = d[d.blocks == blocks]
N, BACKEND, steps = int(d.qubits.iloc[0]), d.backend.iloc[0], int(d.step.max())
noises = [nz for nz in ("off", "on") if nz in set(d.noise)]
opts = [o for o in ("gd", "adam") if o in set(d.opt)]
fig, axs = plt.subplots(len(noises), len(opts), figsize=(6.25 * len(opts), 4.6 * len(noises) + 0.9), sharey=True,
                        sharex=True, squeeze=False)
for r, noise in enumerate(noises):
    for c, opt in enumerate(opts):
        ax = axs[r][c]
        e = d[(d.opt == opt) & (d.noise == noise)].dropna(subset=["test_mse"])
        for init in INITS:
            g = e[e.init == init].groupby("step").test_mse
            if not len(g):
                continue
            mu, sd = g.mean(), g.std().fillna(0)
            ax.plot(mu.index, mu, marker="o", ms=6, color=C[init], label=init.capitalize())
            ax.fill_between(mu.index, mu - sd, mu + sd, color=C[init], alpha=0.18, lw=0)
        ax.axhline(1.0, ls=":", color="0.4", lw=2)
        ax.set_title(f"{'Gradient descent' if opt == 'gd' else 'Adam'}, device noise {noise}")
        ax.set_xlim(0, steps)
        if r == len(noises) - 1:
            ax.set_xlabel("Training step")
        if c == 0:
            ax.set_ylabel("Test MSE")
axs[0][0].text(0.98 * steps, 1.02, "chance level", ha="right", va="bottom", fontsize=14, color="0.35")
handles, labels = axs[0][0].get_legend_handles_labels()
if REPORT:
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    paths = ("report/figures/s3c_noisy_classifier",)
else:
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(f"QNN classifier, MNIST 3 vs 8, {N} qubits, {blocks} blocks, {BACKEND} noise model", fontsize=19, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    paths = ("figures/s3c_noisy_classifier", "figures/slides/slide_s3c")
for path in paths:
    full = os.path.join(ROOT, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{full}.{ext}", dpi=200, bbox_inches="tight")
print("ok")
