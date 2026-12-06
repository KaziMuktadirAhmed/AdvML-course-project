"""Paper figure: classifier output before training, by initialization (report Sec. V-D).

Input : results/output_spread_raw.npz  (from code/output_spread.py)
Output: figures/paper/output_spread.png and .pdf (include at \\columnwidth). Numbers for the text are printed.

Default (--style bars): the Block 7 Figure 1 look (study block 7), on MNIST, with its two panels merged into
        one. Number of the 1,984 test images per output bin of width 0.05, for one draw (--draw, default 0) of
        each initialization, overlaid. Colour = initialization (Gaussian blue, uniform grey), digit 8 hatched.
--style sorted / hist: alternatives kept for reference (sorted outputs per draw; log-scale step histograms).
Style : bars = Block 7 style (own rcParams below); sorted / hist = paper_fig_style.
Suggested caption: "Circuit output before training for the 1,984 MNIST test images, for one draw of
        Gaussian and of uniform initialization. Hatched bars are digit 8."
Usage : python code/plot_output_spread.py [--style bars|sorted|hist]
"""
import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import paper_fig_style as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
INITS = ("gaussian", "uniform", "zero")
LS = {"gaussian": "-", "uniform": "--", "zero": "-."}


def plot_sorted(ax, d):
    for init in INITS:
        F = np.sort(d[init], axis=1)                        # (draws, images), each draw sorted
        x = np.linspace(0, 100, F.shape[1])
        c = st.COLORS[init]
        if len(F) > 1:
            ax.fill_between(x, F.min(0), F.max(0), color=c, alpha=0.15, linewidth=0)
        ax.plot(x, np.median(F, 0), color=c, ls=LS[init], lw=1.0)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_ylim(-1, 1)
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(["$-1$", "0", "1"])
    ax.set_yticks([-0.5, 0.5], minor=True)


def plot_bars(d, draw):
    """Block 7 Figure 1 style (study block 7, make_block7_figs.py), with its two panels merged into one.
    Number of test images per output bin (width 0.05) for ONE draw of each initialization, overlaid.
    Colour = initialization (Gaussian blue, uniform grey, as in the other report figures).
    Digit 8 = same colour, hatched. Everything else as in Block 7."""
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "mathtext.fontset": "stixsans", "hatch.linewidth": 0.5, "savefig.dpi": 300})
    y = d["y_test"]
    bins = np.linspace(-1, 1, 41)
    fig, ax = plt.subplots(figsize=(st.COLUMN_IN, 1.9))
    for init, alpha in (("gaussian", 0.75), ("uniform", 0.6)):
        f, c = d[init][draw], st.COLORS[init]
        ax.hist(f[y == 1], bins=bins, color=c, alpha=alpha)
        ax.hist(f[y == -1], bins=bins, color=c, alpha=0.45 * alpha / 0.6, hatch="////")
    ax.set_xlim(-1, 1)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["$-1.0$", "$-0.5$", "0.0", "0.5", "1.0"])
    ax.set_xlabel(r"circuit output $\langle Z_1\rangle$ before training")
    ax.set_ylabel("number of test images")
    from matplotlib.patches import Patch
    handles = [Patch(color=st.COLORS["gaussian"], alpha=0.75, label=r"Gaussian, $\gamma^2=1/80$"),
               Patch(color=st.COLORS["uniform"], alpha=0.6, label=r"uniform on $[0,2\pi]$"),
               Patch(facecolor="white", edgecolor="#63666A", hatch="////", label="digit 8 (hatched)")]
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(pad=0.2)
    return fig


def plot_hist(ax, d):
    bins = np.linspace(-1, 1, 81)
    for init in INITS:
        f = d[init].ravel()
        h, _ = np.histogram(f, bins=bins)
        ax.stairs(np.maximum(h / len(f), 1e-6), bins, color=st.COLORS[init], ls=LS[init], lw=1.0)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.5)
    ax.set_xlim(-1, 1)
    ax.set_xticks([-1, 0, 1])
    ax.set_xticklabels(["$-1$", "0", "1"])
    ax.set_xticks([-0.5, 0.5], minor=True)
    ax.set_xlabel("Output before training")
    ax.set_ylabel("Fraction")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", choices=("bars", "sorted", "hist"), default="bars")
    ap.add_argument("--draw", type=int, default=0, help="which of the 12 draws the bar chart shows")
    args = ap.parse_args()

    d = np.load(os.path.join(ROOT, "results", "output_spread_raw.npz"))
    y = d["y_test"]
    if args.style != "bars":
        st.apply()
    # single-chart figure: no title and no axis labels (ICC rule); the caption names the axes
    if args.style == "bars":
        fig = plot_bars(d, args.draw)
        name = "output_spread"
    else:
        fig, ax = plt.subplots(figsize=(st.COLUMN_IN, 1.35))
        (plot_sorted if args.style == "sorted" else plot_hist)(ax, d)
        handles = [Line2D([], [], color=st.COLORS[i], ls=LS[i], lw=1.0) for i in INITS]
        st.legend_below(fig, handles, [st.LABELS[i] for i in INITS])
        name = f"output_spread_{args.style}"
    out = os.path.join(ROOT, "figures", "paper")
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"saved {os.path.join(out, name)}.png / .pdf")

    # numbers for the text (mean over all draws)
    print("\nper initialization, mean over draws (std of f across test images, mean |f|, sign accuracy, test MSE):")
    sd = {}
    for init in INITS:
        F = d[init]
        sd[init] = F.std(1)
        print(f"  {init:8s} ({len(F):2d} draws): std {sd[init].mean():.4f} (range {sd[init].min():.4f}-{sd[init].max():.4f}), "
              f"mean|f| {np.abs(F).mean():.4f}, acc {np.mean(np.sign(F) == y, 1).mean():.3f}, "
              f"MSE {np.mean((F - y) ** 2, 1).mean():.4f}")
    print(f"  std ratio Gaussian/uniform {sd['gaussian'].mean() / sd['uniform'].mean():.1f}x, "
          f"variance ratio {np.mean(sd['gaussian'] ** 2) / np.mean(sd['uniform'] ** 2):.0f}x, "
          f"every Gaussian draw wider than every uniform draw: {bool(sd['gaussian'].min() > sd['uniform'].max())}")


if __name__ == "__main__":
    main()
