"""Shared style for the REPORT / PAPER figures (not the slides; those use slide_fig_style.py).

Rules (Kazi's ICC figure rules, report plan Sec. 7):
  - One figure = full \\columnwidth (3.5 in), wide and short. Printed size = script size, so FONT is the printed pt.
  - No figure titles. Short panel labels only.
  - Peer feedback on the slide plots (Nov 25, claude/peer-feedback.md), applied to every paper figure:
    full box (all four spines meet), ticks INSIDE, no grids, no comments or value labels inside plots,
    dark colours with a legend for every colour, extra distance between axis labels and tick numbers,
    overlapping lines told apart by line style (solid vs dashed), proper math subscripts, one font.
  - Legend below the axes, in rows (legend_below).
  - Thin lines (0.5 pt). Error bars / bands = SD across seeds.
  - One meaning per colour in every figure: Gaussian blue, uniform grey/black, zero orange.
    Noiseless = dashed, noisy = solid.
  - Save PNG at 300 dpi with no padding (Kazi sets spacing in LaTeX), plus a PDF copy.
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt

COLUMN_IN = 3.5          # IEEEtran \columnwidth = 252 pt
FONT = 9                 # printed size in pt (IEEEtran body text is 10 pt; captions are 8 pt)
LW = 0.5

COLORS = {"gaussian": "#0072BD", "uniform": "#4D4D4D", "zero": "#D95319"}
LABELS = {"gaussian": "Gaussian", "uniform": "Uniform", "zero": "Zero"}


def apply():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT,
        "xtick.labelsize": FONT, "ytick.labelsize": FONT, "legend.fontsize": FONT,
        "axes.linewidth": LW, "lines.linewidth": 1.0, "patch.linewidth": LW, "hatch.linewidth": LW,
        "xtick.major.width": LW, "ytick.major.width": LW, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.minor.width": LW, "ytick.minor.width": LW, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
        "axes.labelpad": 4.0, "xtick.major.pad": 3.0, "ytick.major.pad": 3.0,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.2,
        "savefig.dpi": 300,
    })


def legend_below(fig, handles, labels, ncol=None):
    fig.tight_layout(pad=0.1)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.03),
               ncol=ncol or len(labels), frameon=False)


def save(fig, name, outdir):
    os.makedirs(outdir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"saved {os.path.join(outdir, name)}.png / .pdf")
