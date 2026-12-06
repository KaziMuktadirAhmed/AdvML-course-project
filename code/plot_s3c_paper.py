"""Report figure: the VQC classifier under noisy hardware simulation (report Sec. V-E, Step 14).

Input : results/s3c_train.csv  (from run_s3c.py; 5 qubits, 4 blocks, FakeManilaV2, 3 seeds)
Output: figures/paper/s3c_noisy.png and .pdf  (include at \\columnwidth)

Same look as the S3c / appendix A3 figure (plot_s3c.py), trimmed for one IEEE column:
  - only the device-noise-ON row: (a) gradient descent, (b) Adam. The noiseless classifier is covered by the
    15-qubit figure, so the noise-off row is left out;
  - colours match the other report figures: Gaussian blue, uniform grey, zero orange;
  - no text inside the plot (peer feedback): the dotted line at MSE = 1 is explained in the caption.
Lines = mean test MSE over 3 seeds, bands = +-1 SD.
Suggested caption: "Test MSE of the 5-qubit VQC classifier under noisy hardware simulation (FakeManilaV2),
  trained with (a) gradient descent and (b) Adam. Lines show the mean over 3 seeds and bands one standard
  deviation. The dotted line marks MSE = 1, the loss of a constant zero output."
Usage : python code/plot_s3c_paper.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
INITS = ("gaussian", "uniform", "zero")
COLORS = {"gaussian": "#0072BD", "uniform": "#4D4D4D", "zero": "#D95319"}   # as in paper_fig_style.py
LABELS = {"gaussian": "Gaussian", "uniform": "Uniform", "zero": "Zero"}


def main():
    d = pd.read_csv(os.path.join(ROOT, "results", "s3c_train.csv"))
    d = d[(d.blocks == d.blocks.max()) & (d.noise == "on")]
    steps = int(d.step.max())

    plt.rcdefaults()
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.linewidth": 1.2, "axes.grid": True,
                         "grid.alpha": 0.25, "grid.linewidth": 0.5, "savefig.dpi": 300})
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
    for ax, opt, title in zip(axs, ("gd", "adam"), ("(a) Gradient descent", "(b) Adam")):
        e = d[d.opt == opt].dropna(subset=["test_mse"])
        for init in INITS:
            g = e[e.init == init].groupby("step").test_mse
            mu, sd = g.mean(), g.std().fillna(0)
            ax.plot(mu.index, mu, marker="o", ms=2.2, color=COLORS[init], label=LABELS[init])
            ax.fill_between(mu.index, mu - sd, mu + sd, color=COLORS[init], alpha=0.18, lw=0)
        ax.axhline(1.0, ls=":", color="0.4", lw=0.9)
        ax.set_title(title)
        ax.set_xlim(0, steps)
        ax.set_xticks([0, steps // 2, steps])
        ax.set_xlabel("Training step")
    axs[0].set_ylabel("Test MSE")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.tight_layout(pad=0.2, w_pad=0.8, rect=(0, 0, 1, 0.88))
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))

    out = os.path.join(ROOT, "figures", "paper")
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"s3c_noisy.{ext}"), bbox_inches="tight", pad_inches=0.01)
    print(f"saved {os.path.join(out, 's3c_noisy')}.png / .pdf")

    # numbers for the text: final full-test accuracy and MSE (mean over seeds)
    last = d[d.step == steps]
    print("\nnoise on, step", steps, "(full test set, mean over seeds):")
    for opt in ("gd", "adam"):
        for init in INITS:
            r = last[(last.opt == opt) & (last.init == init)]
            print(f"  {opt:4s} {init:8s} acc {100 * r.test_acc_full.mean():.1f}%  MSE {r.test_mse_full.mean():.3f}"
                  f" +- {r.test_mse_full.std():.3f}")


if __name__ == "__main__":
    main()
