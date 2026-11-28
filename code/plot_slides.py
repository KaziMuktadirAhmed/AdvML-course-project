"""Slide-ready figures (16:9-friendly, large fonts, consistent colours).
Output: figures/slides/*.png (200 dpi) and *.pdf. Sized for a 980x640 px slot."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda f: os.path.join(ROOT, "results", f)
OUT = os.path.join(ROOT, "figures", "slides"); os.makedirs(OUT, exist_ok=True)
C = {"gaussian": "#d62728", "uniform": "#1f77b4", "zero": "#2ca02c"}
LBL = {"gaussian": "Gaussian", "uniform": "Uniform", "zero": "Zero"}
plt.rcParams.update({"font.size": 20, "axes.titlesize": 22, "axes.labelsize": 21,
    "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 3,
    "axes.grid": True, "grid.alpha": 0.25, "savefig.bbox": "tight"})
FS = (9.8, 6.4)

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200)
    plt.close(fig); print("saved", name)

# ---- E1: gradient vs qubits, Heisenberg H, 20 blocks
e1 = pd.read_csv(R("e1_summary.csv")); d = e1[(e1.observable == "H") & (e1.blocks == 20)]
fig, ax = plt.subplots(figsize=FS)
for init in ("gaussian", "uniform"):
    s = d[d.init == init].sort_values("qubits")
    ax.errorbar(s.qubits, s.mean_per_param, yerr=s.sem_per_param, marker="o", ms=10,
                color=C[init], label=LBL[init], capsize=4)
g14 = d[(d.init == "gaussian") & (d.qubits == 14)].mean_per_param.item()
u14 = d[(d.init == "uniform") & (d.qubits == 14)].mean_per_param.item()
ax.set_yscale("log"); ax.set_xlabel("Number of qubits N")
ax.set_ylabel("Mean squared gradient\nper parameter")
ax.set_title("Gradient at initialization (20 blocks)")
ax.annotate("", xy=(14.25, g14), xytext=(14.25, u14),
            arrowprops=dict(arrowstyle="<->", lw=2.5, color="0.3"))
ax.text(13.85, np.sqrt(g14 * u14), f"~{g14/u14:.0f}×", ha="right", va="center", fontsize=22, color="0.2")
ax.set_xticks([4, 6, 8, 10, 12, 14]); ax.set_xlim(3.5, 15)
from matplotlib.lines import Line2D   # legend shows marker + line only (the SEM bars are too small to see)
ax.legend([Line2D([], [], color=C[i], marker="o", ms=10) for i in ("gaussian", "uniform")], [LBL[i] for i in ("gaussian", "uniform")], loc="center left"); save(fig, "slide_e1")

# ---- E2: GD training curves, 15 qubits, exact gradients
e2 = pd.read_csv(R("e2_runs.csv")); d = e2[(e2.opt == "gd") & (e2.noise_var == 0)]
E0 = d.E0.iloc[0]
fig, ax = plt.subplots(figsize=FS)
for init in ("gaussian", "uniform", "zero"):
    g = d[d.init == init].groupby("step").energy; m, s = g.mean(), g.std()
    ax.plot(m.index, m, color=C[init], label=LBL[init])
    ax.fill_between(m.index, m - s, m + s, color=C[init], alpha=0.18, lw=0)
ax.axhline(E0, ls="--", color="0.35", lw=2); ax.text(100, E0 + 0.6, f"ground energy E₀ = {E0:.2f}", ha="right", fontsize=17, color="0.3")
ax.set_xlabel("Gradient-descent step"); ax.set_ylabel("Energy")
ax.set_title("15-qubit Heisenberg, gradient descent (5 seeds)")
ax.set_xlim(0, 100); ax.legend(loc="center right"); ax.text(50, 14.6, "zero init: stuck at 14 (gradient = 0)", ha="center", va="bottom", fontsize=17, color=C["zero"]); ax.set_ylim(-27.5, 17.5); save(fig, "slide_e2")

# ---- S2b: test MSE vs step, GD | Adam
fig, axs = plt.subplots(1, 2, figsize=(12.5, 6.4), sharey=True)
for ax, (opt, f) in zip(axs, (("Gradient descent", "s2b_train_gd.csv"), ("Adam", "s2b_train_adam.csv"))):
    d = pd.read_csv(R(f)).dropna(subset=["test_mse"])
    for init in ("gaussian", "uniform", "zero"):
        g = d[d.init == init].groupby("step").test_mse; m, s = g.mean(), g.std()
        ax.plot(m.index, m, marker="o", ms=7, color=C[init], label=LBL[init])
        ax.fill_between(m.index, m - s, m + s, color=C[init], alpha=0.18, lw=0)
    ax.axhline(1.0, ls=":", color="0.4", lw=2); ax.set_title(opt); ax.set_xlabel("Training step")
    ax.set_xlim(0, 100)
axs[0].text(98, 1.03, "chance level", ha="right", va="bottom", fontsize=16, color="0.35")
axs[0].set_ylabel("Test MSE"); axs[1].legend(loc="upper right")
fig.suptitle("QNN classifier, digits 3 vs 8, 15 qubits: every init starts at chance", fontsize=20, y=1.02)
save(fig, "slide_s2b")

# ---- E4b: final noisy energy vs depth, FakeManilaV2 5q
e4b = pd.read_csv(R("e4b_summary.csv")); d = e4b[e4b.backend == "FakeManilaV2"]
fig, ax = plt.subplots(figsize=FS)
for init in ("gaussian", "uniform", "zero"):
    s = d[(d.init == init) & (d.noise == "on")].sort_values("blocks")
    ax.errorbar(s.blocks, s.E_final_mean, yerr=s.E_final_std.fillna(0), marker="o", ms=10, color=C[init],
                label=f"{LBL[init]}, with noise", capsize=4)
for init in ("gaussian", "uniform"):
    s = d[(d.init == init) & (d.noise == "off")].sort_values("blocks")
    ax.plot(s.blocks, s.E_final_mean, ls="--", lw=2.2, marker="s", ms=6, color=C[init], alpha=0.6,
            label=f"{LBL[init]}, no noise")
ax.axhline(d.E0.iloc[0], ls=":", color="0.35", lw=2)
ax.text(1.0, d.E0.iloc[0] + 0.12, "ground energy E₀", fontsize=16, color="0.3", va="bottom")
ax.set_xlabel("Circuit depth (blocks)"); ax.set_ylabel("Final energy")
ax.set_title("5 qubits, IBM FakeManilaV2 noise model (GD)")
ax.set_xticks([1, 2, 3, 4, 6, 8]); ax.set_ylim(d.E0.iloc[0] - 0.4, 0.3); ax.legend(loc="upper left", fontsize=15, framealpha=0.95)
save(fig, "slide_e4b")

# ---- E4b-Adam: gap (uniform - Gaussian) under noise vs depth
a = pd.read_csv(R("e4b_adam_summary.csv")); a = a[a.noise == "on"]
fig, ax = plt.subplots(figsize=FS)
for opt, mk, col in (("gd", "o", "0.15"), ("adam", "D", "#9467bd")):
    p = a[a.opt == opt].pivot(index="blocks", columns="init", values="E_final_mean")
    gap = p["uniform"] - p["gaussian"]
    ax.plot(gap.index, gap.values, marker=mk, ms=11, color=col, label="Gradient descent" if opt == "gd" else "Adam")
    ax.text(gap.index[-1] + 0.15, gap.values[-1], f"{gap.values[-1]:.2f}", va="center", fontsize=19, color=col)
ax.axhline(0, color="0.5", lw=1.5)
ax.set_xlabel("Circuit depth (blocks)"); ax.set_ylabel("Gaussian advantage under noise\n$E_{\\mathrm{uniform}} - E_{\\mathrm{Gaussian}}$")
ax.set_title("With device noise (5 qubits): Adam narrows the gap", fontsize=20)
ax.set_xticks([2, 4, 6, 8]); ax.set_xlim(1.5, 8.9); ax.legend(loc="upper left"); save(fig, "slide_e4b_adam")

# ---- E4: shots to reach 70% of E0 at 1000 shots/circuit
e4 = pd.read_csv(R("e4_summary.csv")); d = e4[e4.shots == 1000].set_index("init")
order = ["gaussian", "zero", "uniform"]; vals = [d.loc[i, "shots_to_70_mean"] / 1e6 for i in order]
fig, ax = plt.subplots(figsize=FS)
bars = ax.bar([LBL[i] for i in order], vals, color=[C[i] for i in order], width=0.6)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f} M", ha="center", va="bottom", fontsize=22)
ax.set_ylabel("Total shots to reach 70% of E₀\n(millions)")
ax.set_title("8 qubits, 1,000 shots per circuit (3 seeds)")
ax.set_ylim(0, max(vals) * 1.2); ax.grid(axis="x", visible=False)
save(fig, "slide_e4")
