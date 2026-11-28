import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
INK, GREY, ACC, RED = "#172033", "#536174", "#2563a6", "#d62728"
d = np.load("data/mnist_3v8.npz")
X, y = d["X_train"], d["y_train"]
fig = plt.figure(figsize=(10.5, 7))
# Task 1 panel
ax = fig.add_axes([0, 0.52, 1, 0.48]); ax.set_xlim(0, 21); ax.set_ylim(0, 7); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.3, 0.3), 20.4, 6.4, boxstyle="round,pad=0.05,rounding_size=0.5", fc="#eef3f9", ec="none"))
ax.text(0.9, 5.8, "Task 1 · the paper's benchmark: Heisenberg spin chain", fontsize=19, color=INK, weight="bold", va="center")
n = 15; xs = np.linspace(1.4, 19.6, n)
for i in range(n - 1):
    ax.plot([xs[i], xs[i + 1]], [3.0, 3.0], color="#9fb3c8", lw=3, zorder=1)
rng = np.random.default_rng(3)
for i, x in enumerate(xs):
    ax.add_patch(Circle((x, 3.0), 0.42, fc="white", ec=ACC, lw=2.5, zorder=3))
    up = (i % 2 == 0)
    ax.add_patch(FancyArrowPatch((x, 3.0 - 0.28 if up else 3.0 + 0.28), (x, 3.0 + 0.32 if up else 3.0 - 0.32), arrowstyle="-|>", mutation_scale=13, color=ACC, lw=2, zorder=4))
ax.text(10.5, 1.35, "15 qubits · loss = energy ⟨H⟩ · target = ground energy E₀ = −25.67", ha="center", fontsize=16, color=GREY)
# Task 2 panel
ax2 = fig.add_axes([0, 0.0, 1, 0.5]); ax2.set_xlim(0, 21); ax2.set_ylim(0, 7); ax2.axis("off")
ax2.add_patch(FancyBboxPatch((0.3, 0.3), 20.4, 6.4, boxstyle="round,pad=0.05,rounding_size=0.5", fc="#fdf0ef", ec="none"))
ax2.text(0.9, 5.8, "Task 2 · machine learning: MNIST 3 vs 8 classifier", fontsize=19, color=INK, weight="bold", va="center")
i3 = np.flatnonzero(y == 3)[:4]; i8 = np.flatnonzero(y == 8)[:4]
for k, idx in enumerate(list(i3) + list(i8)):
    a = fig.add_axes([0.04 + k * 0.118, 0.12, 0.1, 0.25])
    a.imshow(X[idx].reshape(28, 28), cmap="gray_r"); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_color("#d9b8b5")
ax2.text(10.5, 0.75, "15 qubits · 784 pixels → 30 PCA features · output ⟨Z₀⟩, sign = class · loss = MSE", ha="center", fontsize=16, color=GREY)
fig.savefig("slide5_tasks.png", dpi=170); plt.close(fig)
print("ok")
