"""A3 slide figure (MNIST 3 vs 8 classifier under device noise), drawn in the same style as the A2 (E4b) figure.

Same data and panels as plot_s3c.py; 2x2 grid, small default text, one legend, panel letters added by slide_fig_style.
Usage: python run_slide_figs.py <out dir>   (writes slide_s3c.pdf)
"""
import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if len(sys.argv) < 2 else sys.argv[1]
d = pd.read_csv(os.path.join(ROOT, "results", "s3c_train.csv"))
COL = {"gaussian": "#d62728", "uniform": "#1f77b4", "zero": "#2ca02c"}
blocks = int(d.blocks.max())
d = d[d.blocks == blocks]
steps = int(d.step.max())
OPT = {"gd": "gradient descent", "adam": "Adam"}
fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True, sharey=True)
for r, noise in enumerate(("off", "on")):
    for c, opt in enumerate(("gd", "adam")):
        ax = axes[r, c]
        e = d[(d.opt == opt) & (d.noise == noise)].dropna(subset=["test_mse"])
        for init, col in COL.items():
            g = e[e.init == init].groupby("step").test_mse
            mu, sd = g.mean(), g.std().fillna(0)
            ax.plot(mu.index, mu, color=col, marker="o", ms=4, label=init)
            ax.fill_between(mu.index, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
        ax.axhline(1.0, color="k", ls=":", lw=1, label="chance level (MSE = 1)")
        letter = "abcd"[2 * r + c]
        ax.set_title(f"({letter}) {OPT[opt]}, device noise {noise}", fontsize=9)
        ax.set_xlabel("training step"); ax.set_xlim(0, steps); ax.grid(alpha=0.3)
        ax.tick_params(labelleft=True, labelbottom=True)
axes[0, 0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figures", "slides", "slide_s3c.pdf"))
print("ok")
