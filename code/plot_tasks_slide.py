"""Slide 8 figure: the two tasks side by side, (a) Heisenberg chain and (b) MNIST 3 vs 8.
Run on its own from the Project folder (not through run_slide_figs.py, which only saves the figures it knows):
    python code/plot_tasks_slide.py   -> figures/slides/slide8_tasks.pdf
Drawn for an 840 x 560 bp slot, so 18 pt text shows at about 20 bp and 22 pt titles at about 24 bp.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch

for f in ("GOTHIC.TTF", "GOTHICB.TTF", "GOTHICI.TTF", "GOTHICBI.TTF"):
    for d in (os.path.expanduser("~/.fonts"), "C:/Windows/Fonts"):
        if os.path.exists(os.path.join(d, f)):
            font_manager.fontManager.addfont(os.path.join(d, f)); break
plt.rcParams.update({"font.family": ["Century Gothic", "DejaVu Sans"], "mathtext.fontset": "custom",
                     "mathtext.rm": "Century Gothic", "mathtext.it": "Century Gothic:italic"})
INK, GREY, ACC, LG = "#222222", "#63666A", "#862633", "#b9babc"   # deck ink, MUN grey, MUN claret, light grey

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = np.load(os.path.join(ROOT, "data", "mnist_3v8.npz")); X, y = d["X_train"], d["y_train"]
i3 = np.flatnonzero(y == 3)[:4]; i8 = np.flatnonzero(y == 8)[:4]

def chain(ax, x0, x1, yc, n, r):
    """n spins in a row, joined by a line, arrows alternating up and down."""
    xs = np.linspace(x0, x1, n)
    for i in range(n - 1):
        ax.plot([xs[i], xs[i + 1]], [yc, yc], color=LG, lw=2.5, zorder=1)
    for i, x in enumerate(xs):
        ax.add_patch(Circle((x, yc), r, fc="white", ec=INK, lw=2, zorder=3))
        up = i % 2 == 0; h = r * 0.7
        ax.add_patch(FancyArrowPatch((x, yc - h if up else yc + h), (x, yc + h if up else yc - h),
                     arrowstyle="-|>", mutation_scale=11, color=ACC, lw=1.8, zorder=4))

fig = plt.figure(figsize=(10.5, 7))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 21); ax.set_ylim(0, 14); ax.axis("off")
ax.text(5.0, 12.6, "(a) Heisenberg chain", ha="center", fontsize=22, color=INK, weight="bold")
ax.text(15.8, 12.6, "(b) MNIST 3 vs 8", ha="center", fontsize=22, color=INK, weight="bold")
# 15 qubits as one chain folded into two rows (8 + 7) so it fits half the width
chain(ax, 1.0, 9.0, 9.6, 8, 0.42); chain(ax, 1.57, 8.43, 7.4, 7, 0.42)
ax.plot([9.0, 9.4, 9.4, 8.43], [9.6, 9.6, 7.4, 7.4], color=LG, lw=2.5, zorder=1)
ax.text(5.0, 5.2, "15 qubits, neighbours coupled", ha="center", fontsize=18, color=GREY)
ax.text(5.0, 3.9, "loss = energy, target $E_0$ = −25.67", ha="center", fontsize=18, color=GREY)
for k, idx in enumerate(list(i3) + list(i8)):
    a = fig.add_axes([0.53 + (k % 4) * 0.115, 0.62 - (k // 4) * 0.2, 0.1, 0.16])
    a.imshow(X[idx].reshape(28, 28), cmap="gray_r"); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_color(LG)
ax.text(15.8, 5.2, "784 pixels → 30 features", ha="center", fontsize=18, color=GREY)
ax.text(15.8, 3.9, "sign of ⟨Z₀⟩ = class, loss = MSE", ha="center", fontsize=18, color=GREY)
ax.plot([10.5, 10.5], [3.2, 13.2], color=LG, lw=1.2)
out = os.path.join(ROOT, "figures", "slides", "slide8_tasks.pdf")
os.makedirs(os.path.dirname(out), exist_ok=True)
from matplotlib.transforms import Bbox   # crop to the drawn content: y = 3.0 .. 13.6 of 14 data units
fig.savefig(out, bbox_inches=Bbox([[0.1, 3.0 / 14 * 7], [10.4, 13.6 / 14 * 7]])); plt.close(fig)
print("saved", out)
