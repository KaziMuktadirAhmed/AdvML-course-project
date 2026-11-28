import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
RED, BLUE, GREEN, INK, GREY, ACC = "#d62728", "#1f77b4", "#2ca02c", "#172033", "#536174", "#2563a6"
plt.rcParams.update({"font.size": 18, "axes.spines.top": False, "axes.spines.right": False})

# ---------- Slide 2: gradient vanishes, shots explode ----------
N = np.arange(2, 31)
g = 2.0 ** (-N / 2)          # typical gradient ~ sqrt(Var) ~ 2^(-N/2)
shots = 2.0 ** N             # shots ~ 1/g^2
fig, ax = plt.subplots(figsize=(10.5, 7))
ax.semilogy(N, g, color=BLUE, lw=4)
ax.set_xlabel("Number of qubits N", fontsize=20); ax.set_ylabel("Typical gradient size", color=BLUE, fontsize=20)
ax.tick_params(axis="y", colors=BLUE)
ax2 = ax.twinx(); ax2.semilogy(N, shots, color=RED, lw=4, ls="--"); ax2.spines["top"].set_visible(False)
ax2.set_ylabel("Shots per parameter per step", color=RED, fontsize=20); ax2.tick_params(axis="y", colors=RED)
ax.axvline(15, color=GREY, ls=":", lw=2)
ax.plot([15], [2**-7.5], "o", color=BLUE, ms=14); ax2.plot([15], [2**15], "o", color=RED, ms=14)
ax.annotate("≈ 0.005", (15, 2**-7.5), (17.5, 2**-5.2), fontsize=20, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE, lw=2))
ax2.annotate("≈ 33,000 shots", (15, 2**15), (16.5, 2**10.5), fontsize=20, color=RED, arrowprops=dict(arrowstyle="->", color=RED, lw=2))
ax.text(15.3, 2**-1.3, "15 qubits", color=GREY, fontsize=17)
ax.set_title("Uniform start: gradient vs. cost", fontsize=21, pad=14)
ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig("slide2_vanishing.png", dpi=170); plt.close(fig)

# ---------- Slide 3: neural network <-> quantum circuit ----------
fig, ax = plt.subplots(figsize=(10.5, 7)); ax.set_xlim(0, 21); ax.set_ylim(0, 14); ax.axis("off")
# left: small NN
ax.text(4.5, 13.2, "Neural network", ha="center", fontsize=22, color=INK, weight="bold")
layers = [[3, 6, 9], [2, 4.5, 7, 9.5], [6]]
xs = [1.5, 4.5, 7.5]
for x, ys in zip(xs, layers):
    for y in ys:
        ax.add_patch(Circle((x, y + 1.5), 0.45, fc="white", ec=ACC, lw=2.5, zorder=3))
for i in range(2):
    for y1 in layers[i]:
        for y2 in layers[i + 1]:
            ax.plot([xs[i], xs[i + 1]], [y1 + 1.5, y2 + 1.5], color="#9fb3c8", lw=1.5, zorder=1)
ax.text(4.5, 1.6, "weights w", ha="center", fontsize=18, color=GREY)
# right: small circuit
ax.text(16, 13.2, "Quantum circuit", ha="center", fontsize=22, color=INK, weight="bold")
wy = [10.5, 8.5, 6.5, 4.5]
for y in wy:
    ax.plot([11.5, 20.3], [y, y], color=INK, lw=2)
    ax.text(11.0, y, "|0⟩", ha="right", va="center", fontsize=16, color=INK)
def gate(x, y, t, c="#c0392b"):
    ax.add_patch(FancyBboxPatch((x - 0.6, y - 0.55), 1.2, 1.1, boxstyle="round,pad=0.05", fc=c, ec="none", zorder=3))
    ax.text(x, y, t, ha="center", va="center", color="white", fontsize=14, weight="bold", zorder=4)
for y in wy: gate(13.0, y, "RX")
for (a, b) in [(0, 1), (1, 2), (2, 3)]:
    x = 14.6 + 0.5 * a
    ax.plot([x, x], [wy[a], wy[b]], color=ACC, lw=2.5, zorder=2)
    for yy in (wy[a], wy[b]): ax.add_patch(Circle((x, yy), 0.17, color=ACC, zorder=4))
for y in wy: gate(17.3, y, "RY")
ax.add_patch(FancyBboxPatch((19.0, wy[0] - 0.6), 1.2, 1.2, boxstyle="round,pad=0.05", fc=GREY, ec="none", zorder=3))
ax.text(19.6, wy[0], "⟨Z⟩", ha="center", va="center", color="white", fontsize=13, weight="bold", zorder=4)
ax.text(16, 1.6, "angles θ", ha="center", fontsize=18, color=GREY)
# mapping arrows
rows = [("weights", "angles θ", 9.6), ("loss", "measured energy", 7.6), ("backprop", "parameter shift (2 runs)", 5.6), ("vanishing grads (depth)", "barren plateau (qubits)", 3.6)]
fig.savefig("tmp.png"); plt.close(fig)

# Slide 3 version 2: cleaner side-by-side table of icons
fig, ax = plt.subplots(figsize=(10.5, 7)); ax.set_xlim(0, 21); ax.set_ylim(0, 14); ax.axis("off")
ax.text(5, 13.0, "Deep learning", ha="center", fontsize=22, color=INK, weight="bold")
ax.text(16, 13.0, "Quantum circuit", ha="center", fontsize=22, color=INK, weight="bold")
pairs = [("weights  w", "angles  θ"), ("loss  L(w)", "energy  ⟨H⟩(θ)"), ("backprop: 1 pass", "parameter shift: 2 runs / weight"), ("vanishing gradients\n(more layers)", "barren plateau\n(more qubits)")]
for i, (l, r) in enumerate(pairs):
    y = 10.6 - i * 3.0
    for x, t, c in ((5, l, "#e8eef6"), (16, r, "#fde8e8")):
        ax.add_patch(FancyBboxPatch((x - 4.4, y - 1.05), 8.8, 2.1, boxstyle="round,pad=0.1,rounding_size=0.4", fc=c, ec="none"))
        ax.text(x, y, t, ha="center", va="center", fontsize=19, color=INK)
    ax.add_patch(FancyArrowPatch((9.7, y), (11.3, y), arrowstyle="<->", mutation_scale=22, lw=2.5, color=GREY))
fig.tight_layout(); fig.savefig("slide3_analogy.png", dpi=170); plt.close(fig)

# ---------- Slide 4: Gaussian vs uniform angle distributions ----------
x = np.linspace(-0.6, 2 * np.pi + 0.3, 2000)
s = np.sqrt(1 / 160)
gpdf = np.exp(-x**2 / (2 * s**2)) / (s * np.sqrt(2 * np.pi))
updf = np.where((x >= 0) & (x <= 2 * np.pi), 1 / (2 * np.pi), 0)
fig, ax = plt.subplots(figsize=(10.5, 7))
ax.fill_between(x, gpdf, color=RED, alpha=0.25); ax.plot(x, gpdf, color=RED, lw=3.5, label="Gaussian, γ² = 1/160 (σ ≈ 0.08 rad)")
ax.fill_between(x, updf, color=BLUE, alpha=0.25); ax.plot(x, updf, color=BLUE, lw=3.5, label="Uniform on [0, 2π] (variance 3.29)")
ax.set_xlabel("Initial angle θ (radians)", fontsize=20); ax.set_ylabel("Probability density", fontsize=20)
ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi], ["0", "π/2", "π", "3π/2", "2π"])
ax.legend(fontsize=17, loc="upper right", frameon=False)
ax.annotate("526× smaller variance:\nthe circuit starts\nnear the identity", (0.12, 3.0), (1.3, 3.2), fontsize=19, color=RED,
            arrowprops=dict(arrowstyle="->", color=RED, lw=2))
ax.set_ylim(0, 5.4); ax.grid(alpha=0.25)
ax.set_title("Where the starting angles come from", fontsize=21, pad=12)
fig.tight_layout(); fig.savefig("slide4_distributions.png", dpi=170); plt.close(fig)
print("ok")
