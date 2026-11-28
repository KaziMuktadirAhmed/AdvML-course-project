"""Backup figure: Gaussian-init gradient vs the Theorem 4.1 floor (one Z1Z2 term)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ["R"]
d = pd.read_csv(os.path.join(R, "e1_summary.csv"))
z = d[(d.observable == "Z1Z2") & (d.init == "gaussian")]
g = (z.groupby("L")
       .agg(lo=("mean_sq_norm", "min"), hi=("mean_sq_norm", "max"),
            mean=("mean_sq_norm", "mean"), mn=("min_meas_sq", "min"),
            bound=("thm41_bound", "first"))
       .reset_index())

S = 2
Ls = np.linspace(2, 38, 200)
floor = Ls / (S**S * (Ls + 2) ** (S + 1))

fig, ax = plt.subplots(figsize=(9.2, 6.5))
ax.fill_between(g.L, g.lo, g.hi, color="#d62728", alpha=0.18, lw=0)
ax.plot(g.L, g["mean"], "o-", color="#d62728", lw=2.5, ms=8,
        label="measured average (100 draws, 4 to 14 qubits)")
ax.plot(g.L, g.mn, "s", color="#d62728", mfc="white", ms=8, mew=2,
        label="smallest single draw")
ax.plot(Ls, floor, "--", color="#172033", lw=2.5, label="Theorem 4.1 floor")
for L, m, b in zip(g.L, g["mean"], g.bound):
    ax.annotate("", (L, b * 1.15), (L, m / 1.15),
                arrowprops=dict(arrowstyle="<->", color="#536174", lw=1.3))
    ax.text(L * 1.06, np.sqrt(m * b) / 4, f"{m / b:,.0f}×", color="#536174", fontsize=13, va="center")

ax.set_xscale("log")
ax.set_yscale("log")
ax.minorticks_off()
ax.set_xticks([2, 8, 18, 38])
ax.set_xticklabels(["2\n(2 blocks)", "8\n(5)", "18\n(10)", "38\n(20)"])
ax.set_xlim(1.6, 60)
ax.set_ylim(5e-5, 2e3)
ax.set_xlabel("Depth L (blocks)", fontsize=15)
ax.set_ylabel(r"$\mathbb{E}\,\|\nabla\mathcal{L}\|^2$ at the start (one $Z_1Z_2$ term)", fontsize=14)
ax.set_title("Gaussian init vs the Theorem 4.1 floor", fontsize=16)
ax.tick_params(labelsize=13)
ax.grid(alpha=0.3)
ax.legend(fontsize=12.5, loc="upper left", frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("/home/claude/beamer/figures/thm41_check.pdf")
fig.savefig("/home/claude/viz/thm41_check.png", dpi=110)
