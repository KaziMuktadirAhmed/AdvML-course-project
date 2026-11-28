"""Figures and numbers for Study Block 4 (run from the latex folder: python figs/make_block4_figs.py)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
RED, BLUE, GREY, GREEN = "#862633", "#1f4e8c", "#63666A", "#2e7d5b"
rng = np.random.default_rng(0); out = {}

# 1. concentration of measure: <Z_1> in Haar-random states
def haar_state(n, k):
    v = rng.normal(size=(k, 2 ** n)) + 1j * rng.normal(size=(k, 2 ** n))
    return v / np.linalg.norm(v, axis=1, keepdims=True)
def expZ1(psi, n):
    p = np.abs(psi) ** 2; half = 2 ** (n - 1)
    return p[:, :half].sum(1) - p[:, half:].sum(1)      # qubit 1 = most significant bit
Ns = list(range(1, 15)); var = []
for n in Ns:
    var.append(expZ1(haar_state(n, 4000 if n < 12 else 800), n).var())
out["haar_var"] = {n: (round(v, 6), round(1 / (2 ** n + 1), 6)) for n, v in zip(Ns, var)}
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.2))
for n, c in ((2, BLUE), (6, GREY), (12, RED)):
    axs[0].hist(expZ1(haar_state(n, 3000 if n < 12 else 800), n), bins=60, range=(-1, 1), density=True, alpha=0.6, color=c, label=f"$N={n}$")
axs[0].set_xlabel(r"$\langle Z_1\rangle$ in a random state"); axs[0].set_ylabel("density"); axs[0].legend(frameon=False, fontsize=9)
axs[1].semilogy(Ns, var, "o", color=RED, label="sampled")
axs[1].semilogy(Ns, [1 / (2 ** n + 1) for n in Ns], "-", color=GREY, label=r"$1/(2^N+1)$")
axs[1].set_xlabel("qubits $N$"); axs[1].set_ylabel(r"$\mathrm{Var}\,\langle Z_1\rangle$"); axs[1].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig("figs/b4_concentration.pdf"); plt.close(fig)

# 2. global vs local cost on a single layer of R_Y rotations (no entanglement), uniform angles
def grads(n, k):
    th = rng.uniform(0, 2 * np.pi, (k, n)); c2 = np.cos(th / 2) ** 2
    gG = 0.5 * np.sin(th[:, 0]) * np.prod(c2[:, 1:], axis=1)         # dC_G/dtheta_1, C_G = 1 - prod cos^2
    gL = 0.5 * np.sin(th[:, 0]) / n                                   # dC_L/dtheta_1, C_L = 1 - mean cos^2
    return gG.var(), gL.var()
Ns2 = list(range(1, 21)); vG, vL = zip(*[grads(n, 200000) for n in Ns2])
out["global_vs_local"] = {n: (float(f"{a:.3g}"), float(f"{(1/8)*(3/8)**(n-1):.3g}"), float(f"{b:.3g}"), float(f"{1/(8*n*n):.3g}")) for n, a, b in zip(Ns2, vG, vL) if n in (1, 5, 10, 15, 20)}
fig, ax = plt.subplots(figsize=(5.6, 3.3))
ax.semilogy(Ns2, vG, "o", color=RED, ms=5, label="global cost, sampled")
ax.semilogy(Ns2, [(1 / 8) * (3 / 8) ** (n - 1) for n in Ns2], "-", color=RED, lw=1, label=r"$\frac{1}{8}(3/8)^{N-1}$")
ax.semilogy(Ns2, vL, "s", color=BLUE, ms=5, label="local cost, sampled")
ax.semilogy(Ns2, [1 / (8 * n * n) for n in Ns2], "-", color=BLUE, lw=1, label=r"$1/(8N^2)$")
ax.set_xlabel("qubits $N$"); ax.set_ylabel(r"$\mathrm{Var}[\partial_{\theta_1}C]$"); ax.legend(frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig("figs/b4_global_local.pdf"); plt.close(fig)

# 3. classical comparison: first-layer gradient of a deep tanh MLP vs depth and vs width
def first_layer_grad_sq(depth, width, gain, trials=30):
    vals = []
    for _ in range(trials):
        x = rng.normal(size=width); Ws = [rng.normal(0, gain / np.sqrt(width), (width, width)) for _ in range(depth)]
        w_out = rng.normal(0, 1 / np.sqrt(width), width)
        hs = [x]; zs = []
        for W in Ws: z = W @ hs[-1]; zs.append(z); hs.append(np.tanh(z))
        delta = w_out * (1 - np.tanh(zs[-1]) ** 2)                 # dy/dz_L for y = w_out . h_L
        for l in range(depth - 1, 0, -1): delta = (Ws[l].T @ delta) * (1 - np.tanh(zs[l - 1]) ** 2)
        vals.append(np.sum(np.outer(delta, hs[0]) ** 2) / width ** 2)   # mean squared entry of dy/dW_1
    return np.mean(vals)
depths = [1, 2, 5, 10, 20, 40]; widths = [16, 64, 256, 1024]
dep = {g: [first_layer_grad_sq(d, 128, g) for d in depths] for g in (0.5, 1.0)}
wid = [first_layer_grad_sq(10, w, 1.0, trials=10) for w in widths]
out["mlp_depth"] = {g: [float(f"{v:.3g}") for v in vals] for g, vals in dep.items()}; out["mlp_width_depth10"] = [float(f"{v:.3g}") for v in wid]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.1))
axs[0].semilogy(depths, dep[0.5], "o-", color=RED, label="weights too small (gain 0.5)")
axs[0].semilogy(depths, dep[1.0], "s-", color=BLUE, label="Xavier-scaled (gain 1)")
axs[0].set_xlabel("depth (layers), width 128"); axs[0].set_ylabel("mean squared first-layer gradient"); axs[0].legend(frameon=False, fontsize=8.5)
axs[1].loglog(widths, wid, "s-", color=BLUE); axs[1].set_xlabel("width, depth 10, Xavier-scaled"); axs[1].set_ylabel("mean squared gradient per weight")
fig.tight_layout(); fig.savefig("figs/b4_classical.pdf"); plt.close(fig)
for k, v in out.items(): print(k, v)
