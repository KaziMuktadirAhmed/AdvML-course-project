"""Figures for Study Block 5 (run from the latex folder: python figs/make_block5_figs.py)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
RED, BLUE, GREY, GREEN = "#862633", "#1f4e8c", "#63666A", "#2e7d5b"

# 1. Lemma B.1: E[cos^2 2theta] exactly vs the bound 1 - 4 gamma^2 (case Tr[iGO rho] = 0), and E[sin^2 2theta] vs 4g(1-4g)
g2 = np.linspace(0, 0.12, 200)
exact_c = (1 + np.exp(-8 * g2)) / 2; exact_s = (1 - np.exp(-8 * g2)) / 2
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.1))
axs[0].plot(g2, exact_c, color=RED, lw=2, label=r"exact $\mathbb{E}[\cos^2 2\theta]=\frac{1+e^{-8\gamma^2}}{2}$")
axs[0].plot(g2, 1 - 4 * g2, "--", color=GREY, label=r"Lemma B.1 bound $1-4\gamma^2$")
axs[0].axvline(1 / 160, color=BLUE, lw=1, ls=":"); axs[0].text(1 / 160 + 0.002, 0.62, r"$\gamma^2=1/160$" + "\nexact 0.97561", color=BLUE, fontsize=8.5)
axs[0].set_xlabel(r"$\gamma^2$"); axs[0].legend(frameon=False, fontsize=8.5, loc="lower left")
axs[1].plot(g2, exact_s, color=RED, lw=2, label=r"exact $\mathbb{E}[\sin^2 2\theta]=\frac{1-e^{-8\gamma^2}}{2}$")
axs[1].plot(g2, 4 * g2 * (1 - 4 * g2), "--", color=GREY, label=r"Lemma B.1 bound $4\gamma^2(1-4\gamma^2)$")
axs[1].set_xlabel(r"$\gamma^2$"); axs[1].legend(frameon=False, fontsize=8.5, loc="upper left")
fig.tight_layout(); fig.savefig("figs/b5_lemmaB1.pdf"); plt.close(fig)
print("E[cos^2] at 1/160:", (1 + np.exp(-8 / 160)) / 2)

# 2. Theorem 4.1 floor vs our measured E1 gradient (single Z1Z2 term, Gaussian init), against depth L
L_meas = np.array([2, 8, 18, 38]); meas = np.array([3.4, 8.7, 17.0, 33.0])   # results log, E1 (flat in N)
bound = lambda L, S: L / (S ** S * (L + 2) ** (S + 1))
Ls = np.arange(1, 80)
fig, ax = plt.subplots(figsize=(6.2, 3.4))
for S, c, ls in ((1, GREEN, "-"), (2, RED, "-"), (4, GREY, "--")):
    ax.semilogy(Ls, bound(Ls, S), ls, color=c, lw=1.6, label=f"Theorem 4.1 floor, $S={S}$")
ax.semilogy(L_meas, meas, "o", color=BLUE, ms=7, label=r"our E1: measured $\mathbb{E}\|\nabla f\|^2$, $Z_1Z_2$ ($S=2$)")
for L, m in zip(L_meas, meas):
    ax.annotate(f"{m / bound(L, 2):,.0f}×", (L, m), textcoords="offset points", xytext=(-4, 8), fontsize=8.5, ha="center", color=BLUE)
ax.set_xlabel("depth $L$ (rotation layers)"); ax.set_ylabel(r"$\mathbb{E}\|\nabla_\theta f\|^2$")
ax.set_ylim(1e-11, 3e2); ax.legend(frameon=False, fontsize=8.5, loc="lower left"); fig.tight_layout(); fig.savefig("figs/b5_bound_vs_measured.pdf"); plt.close(fig)
for L, m in zip(L_meas, meas): print(L, bound(L, 2), m / bound(L, 2))
print("per-derivative chain S=2 L=18:", 4 * (1 / 40) ** 3 * (1 - 1 / 40) ** 40, "loosened", 1 / (8 * 20 ** 3), "x36 =", 36 / (8 * 20 ** 3))
print("classifier S=1 L=18 floor:", bound(18, 1))
