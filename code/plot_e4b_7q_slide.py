"""Appendix A2 slide figure: E4b Heisenberg chain at 7 qubits, IBM FakeNairobiV2 noise model.

Same four panels as plot_e4b.py, laid out for a full slide: one shared legend above the panels, integer depth
ticks, no figure title (the slide caption says what the figure is). Reads results/e4b_runs*.csv and
results/e4b_summary.csv (written by plot_e4b.py).
"""
import glob
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
COL = {"gaussian": "#d62728", "uniform": "#1f77b4", "zero": "#2ca02c"}
LS = {"on": "-", "off": "--"}
MK = {"on": "o", "off": "s"}
BACKEND, N = "FakeNairobiV2", 7

df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, "e4b_runs*.csv")))], ignore_index=True)
df = df.drop_duplicates(subset=["backend", "qubits", "blocks", "init", "noise", "seed", "step"])
df = df[(df.backend == BACKEND) & (df.qubits == N)]
S = pd.read_csv(os.path.join(RES, "e4b_summary.csv"))
S = S[(S.backend == BACKEND) & (S.qubits == N)]
E0 = S.E0.iloc[0]
blocks = sorted(S.blocks.unique())
bmax = max(blocks)

plt.rcParams.update({"font.size": 16, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 2.5, "axes.grid": True, "grid.alpha": 0.3})
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
show = [(i, nz) for i in COL for nz in ("on", "off") if not (i == "zero" and nz == "off")]

# (a) training curves at the deepest circuit
ax = axes[0, 0]
for init, noise in show:
    d = df[(df.blocks == bmax) & (df.init == init) & (df.noise == noise)]
    if d.empty:
        continue
    m = d.groupby("step").energy.agg(["mean", "std"])
    ax.plot(m.index, m["mean"], color=COL[init], ls=LS[noise])
    ax.fill_between(m.index, m["mean"] - m["std"].fillna(0), m["mean"] + m["std"].fillna(0), color=COL[init], alpha=0.15)
ax.axhline(E0, color="k", ls=":", lw=1.5)
ax.set_title(f"(a) Training at {bmax} blocks")
ax.set_xlabel("Gradient-descent step"); ax.set_ylabel("Energy")

# (b) final training energy and (c) noiseless energy of the learned weights, vs depth
for ax, col, err, title, ylab in ((axes[0, 1], "E_final_mean", "E_final_std", "(b) Final training energy", "Energy"),
                                  (axes[1, 0], "E_clean_mean", "E_clean_std",
                                   "(c) Noiseless energy of the learned weights", "Energy")):
    for init, noise in show:
        d = S[(S.init == init) & (S.noise == noise)].sort_values("blocks")
        ax.errorbar(d.blocks, d[col], yerr=d[err].fillna(0), color=COL[init], ls=LS[noise], marker=MK[noise], capsize=4)
    ax.axhline(E0, color="k", ls=":", lw=1.5)
    ax.set_title(title); ax.set_xlabel("Circuit depth (blocks)"); ax.set_ylabel(ylab)

# (d) gradient at initialization vs depth
ax = axes[1, 1]
for init, noise in show:
    if init == "zero":
        continue
    d = S[(S.init == init) & (S.noise == noise)].sort_values("blocks")
    ax.plot(d.blocks, d.grad_sq0, color=COL[init], ls=LS[noise], marker=MK[noise])
ax.set_yscale("log"); ax.set_title("(d) Squared gradient at the start")
ax.set_xlabel("Circuit depth (blocks)"); ax.set_ylabel(r"$\|\nabla E\|^2$")

for ax in (axes[0, 1], axes[1, 0], axes[1, 1]):
    ax.set_xticks(blocks); ax.set_xlim(min(blocks) - 0.15, max(blocks) + 0.15)

handles = [Line2D([], [], color=COL[i], ls=LS[nz], marker=MK[nz], label=f"{i.capitalize()}, noise {nz}") for i, nz in show]
handles.append(Line2D([], [], color="k", ls=":", lw=1.5, label=f"ground energy $E_0$ = {E0:.2f}"))
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(ROOT, "figures", "slides", "slide_e4b_7q.pdf"))
print("ok")
