"""Slide figure for the ansatz screen (Q5): accuracy after 200 Adam steps and the Gaussian/uniform starting
gradient ratio, for the six circuits. Redraws figures/slides/slide_ansatz_screen with the same content and look
as the Nov 22 version, from results/ansatz_screen_{train,grad}.csv."""
import os
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda f: os.path.join(ROOT, "results", f)
t, g = pd.read_csv(R("ansatz_screen_train.csv")), pd.read_csv(R("ansatz_screen_grad.csv"))
cands = [("paper", "Paper"), ("strong", "Strongly entangling"),
         ("paper_mean", "Paper, full readout"), ("reupload_scaled", "Re-upload, scaled"),
         ("product", "No entanglement"), ("reupload", "Re-upload, plain")]
last = t[t.step == t.step.max()].groupby("cand").test_acc_full
acc, sd = last.mean() * 100, last.std() * 100
r = g.groupby(["cand", "init"]).sq_norm.mean().unstack(); ratio = r.gaussian / r.uniform

PAL = {"paper": "#862633", "strong": "#2b2b2b", "paper_mean": "#555555", "reupload_scaled": "#7f7f7f", "product": "#a6a6a6", "reupload": "#cfcfcf"}
HATCH = {"paper": "", "strong": "", "paper_mean": "//", "reupload_scaled": "", "product": "..", "reupload": "\\"}
plt.rcParams.update({"font.size": 18, "axes.spines.top": False, "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 9.1), gridspec_kw={"wspace": 0.08})
y = np.arange(len(cands))[::-1]
cols = [PAL[c] for c, _ in cands]
bars = a1.barh(y, [acc[c] for c, _ in cands], color=cols, hatch=[HATCH[c] for c, _ in cands], edgecolor="black", lw=0.6, height=0.8,
        xerr=[sd[c] for c, _ in cands], error_kw=dict(ecolor="black", capsize=5, elinewidth=1.8))
for yi, (c, _) in zip(y, cands):
    a1.text(acc[c] + sd[c] + 1, yi, f"{acc[c]:.1f}%", va="center", ha="left", fontsize=18)
a1.set_yticks([]); a1.set_xlim(50, 110); a1.set_xticks(range(50, 101, 10)); a1.set_ylim(-0.6, 5.6)
a1.set_xlabel("Test accuracy (%)"); a1.set_title("Accuracy")
vals = [ratio[c] for c, _ in cands]
a2.barh(y, [v - 1 for v in vals], left=1, color=cols, hatch=[HATCH[c] for c, _ in cands], edgecolor="black", lw=0.6, height=0.8)
a2.set_xscale("log"); a2.set_xlim(0.18, 250); a2.set_ylim(-0.6, 5.6); a2.axvline(1, color="0.3", lw=2.5)
for yi, v in zip(y, vals):
    lab = f"{v:.0f}×" if v >= 10 else (f"{v:.2f}×" if v < 1 and v > 0.5 else f"{v:.1f}×")
    a2.text(max(v, 1) * 1.12, yi, lab, va="center", ha="left", fontsize=18)   # <1 labels sit right of the 1x line
a2.set_yticks([]); a2.set_xlabel("Gaussian / uniform (log)")
a2.set_title("Starting gradient gain")
fig.suptitle("MNIST 3 vs 8, 10 qubits, Adam, 200 steps, 3 seeds", fontsize=20)
from matplotlib.patches import Patch
fig.legend([Patch(facecolor=PAL[c], hatch=HATCH[c], edgecolor="black", lw=0.6) for c, _ in cands], [n for _, n in cands], loc="lower center", ncol=3,
           frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.15, 1, 1))
out = os.path.join(ROOT, "figures", "slides", "slide_ansatz_screen")
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=150)
print({c: (round(acc[c], 1), round(ratio[c], 2)) for c, _ in cands})
