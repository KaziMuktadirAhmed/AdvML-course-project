"""Figures and numbers for Study Block 8 (optimisation on flat landscapes, device noise).

Every number marked "computed" in block8_optimisation_noise.tex comes from this script.

Circuit: the paper's ansatz. Input |0...0>; each block = CZ ring -> RX layer -> RY layer,
paper convention R_P(theta) = exp(-i theta P) (library angle 2*theta). Observable: open-chain
Heisenberg H = sum_i X_i X_{i+1} + Y_i Y_{i+1} + Z_i Z_{i+1}. Gradients: parameter-shift rule
in the paper convention, df/dtheta = f(theta + pi/4) - f(theta - pi/4), evaluated in one batch.
Gaussian variance gamma^2 = 1/(4 S (L+2)) with S = 2 and L = 2*blocks - 2, i.e. 1/(16*blocks).

Part A: 8 qubits, 8 blocks, exact statevector; GD vs Adam, Gaussian vs uniform, 3 seeds.
Part B: 5 qubits, density matrices, local depolarising noise on every qubit after each CZ ring.
Part C: how three single-qubit channels deform the Bloch ball.

Run: python make_block8_figs.py   (a few minutes)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLARET, GREY, LIGHT = "#862633", "#63666A", "#B9BBBE"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "mathtext.fontset": "stixsans", "savefig.bbox": "tight"})
out = []
def log(s):
    print(s, flush=True); out.append(s)

I2 = np.eye(2); X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1.0 + 0j, -1])
def rx(t): return np.array([[np.cos(t/2), -1j*np.sin(t/2)], [-1j*np.sin(t/2), np.cos(t/2)]])
def ry(t): return np.array([[np.cos(t/2), -np.sin(t/2)], [np.sin(t/2), np.cos(t/2)]], complex)

def heisenberg(n):
    def op(P, i):
        m = np.array([[1.0 + 0j]])
        for k in range(n):
            m = np.kron(m, P if k == i else I2)
        return m
    H = np.zeros((2**n, 2**n), complex)
    for i in range(n - 1):
        for P in (X, Y, Z):
            H += op(P, i) @ op(P, i + 1)
    return H

def cz_ring_phase(n):
    idx = np.arange(2**n)
    bits = (idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
    return (-1.0) ** np.sum(bits * np.roll(bits, -1, axis=1), axis=1)

# ======================================================================= Part A: statevector
def sv_energy(thetas, n, H, czp):
    """thetas: (B, blocks, 2, n) paper convention. Returns energies (B,)."""
    B, nb = thetas.shape[0], thetas.shape[1]
    psi = np.zeros((B, 2**n), complex); psi[:, 0] = 1
    for b in range(nb):
        psi = psi * czp
        for layer, gate in ((0, rx), (1, ry)):
            for q in range(n):
                t = 2 * thetas[:, b, layer, q]
                c, s = np.cos(t/2), np.sin(t/2)
                v = psi.reshape(B, 2**q, 2, 2**(n-q-1))
                a0, a1 = v[:, :, 0, :], v[:, :, 1, :]
                if layer == 0:
                    n0 = c[:, None, None]*a0 - 1j*s[:, None, None]*a1
                    n1 = -1j*s[:, None, None]*a0 + c[:, None, None]*a1
                else:
                    n0 = c[:, None, None]*a0 - s[:, None, None]*a1
                    n1 = s[:, None, None]*a0 + c[:, None, None]*a1
                psi = np.stack([n0, n1], axis=2).reshape(B, 2**n)
    return np.real(np.einsum("bi,ij,bj->b", psi.conj(), H, psi))

def shift_batch(theta):
    P = theta.size
    flat = theta.ravel()
    batch = np.tile(flat, (2*P + 1, 1))
    batch[1:P+1][np.arange(P), np.arange(P)] += np.pi/4
    batch[P+1:][np.arange(P), np.arange(P)] -= np.pi/4
    return batch.reshape((2*P + 1,) + theta.shape)

def value_and_grad(theta, energy_fn):
    e = energy_fn(shift_batch(theta))
    P = theta.size
    return e[0], (e[1:P+1] - e[P+1:]).reshape(theta.shape)

nA, blocksA = 8, 8
HA, czA = heisenberg(nA), cz_ring_phase(nA)
E0A = np.linalg.eigvalsh(HA)[0]
fA = lambda th: sv_energy(th, nA, HA, czA)
gammaA = np.sqrt(1 / (16 * blocksA))
log(f"Part A: {nA} qubits, {blocksA} blocks, P = {2*blocksA*nA}; E0 = {E0A:.4f}; gamma^2 = 1/{16*blocksA}")

# check the shift rule against central finite differences
rng = np.random.default_rng(3)
th = rng.normal(0, 0.3, (blocksA, 2, nA))
_, g = value_and_grad(th, fA)
k = (2, 1, 5); h = 1e-5
tp, tm = th.copy(), th.copy(); tp[k] += h; tm[k] -= h
fd = (fA(tp[None])[0] - fA(tm[None])[0]) / (2*h)
log(f"shift rule vs finite difference on one parameter: {g[k]:.10f} vs {fd:.10f}")

# zero init: eigenstate, zero gradient
e_zero, g_zero = value_and_grad(np.zeros((blocksA, 2, nA)), fA)
log(f"zero init: energy {e_zero:.6f} (top of spectrum {np.linalg.eigvalsh(HA)[-1]:.6f}), max |grad| {np.abs(g_zero).max():.2e}")

def train(init, opt, seed, steps=150, lr=0.01, noise_var=0.0):
    r = np.random.default_rng(seed)
    if init == "gaussian":
        th = r.normal(0, gammaA, (blocksA, 2, nA))
    elif init == "uniform":
        th = r.uniform(0, 2*np.pi, (blocksA, 2, nA))
    else:
        th = np.zeros((blocksA, 2, nA))
    nr = np.random.default_rng(1000 + seed)
    m = np.zeros_like(th); v = np.zeros_like(th); b1, b2, eps = 0.9, 0.999, 1e-8
    E, steplen, gnorm = [], [], []
    for t in range(1, steps + 1):
        e, g = value_and_grad(th, fA)
        if noise_var > 0:
            g = g + nr.normal(0, np.sqrt(noise_var), g.shape)
        E.append(e); gnorm.append(np.linalg.norm(g))
        if opt == "gd":
            d = -lr * g
        else:
            m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g*g
            d = -lr * (m/(1-b1**t)) / (np.sqrt(v/(1-b2**t)) + eps)
        th = th + d
        steplen.append(np.linalg.norm(d))
    E.append(fA(th[None])[0])
    return np.array(E), np.array(steplen), np.array(gnorm)

runs = {}
for init in ["gaussian", "uniform"]:
    for opt in ["gd", "adam"]:
        res = [train(init, opt, s) for s in range(3)]
        runs[(init, opt)] = res
        Ef = np.array([r_[0][-1] for r_ in res])
        st = np.array([r_[1] for r_ in res])
        gn = np.array([r_[2] for r_ in res])
        def first(Es, target):
            i = np.where(Es <= target)[0]
            return i[0] if len(i) else None
        t70 = [first(r_[0], 0.7*E0A) for r_ in res]
        log(f"{init:8s} {opt:4s}: E(0) {np.mean([r_[0][0] for r_ in res]):+.3f}, E(150) {Ef.mean():+.3f} +- {Ef.std():.3f}; "
            f"|grad| at step 1 {gn[:,0].mean():.3f}; step length step 1 {st[:,0].mean():.4f}, "
            f"mean over steps 1-20 {st[:,:20].mean():.4f}; steps to 70% E0: {t70}")
# predicted first-step decrease for GD: lr*|g|^2
for init in ["gaussian", "uniform"]:
    res = runs[(init, "gd")]
    pred = np.mean([0.01*r_[2][0]**2 for r_ in res]); actual = np.mean([r_[0][0]-r_[0][1] for r_ in res])
    log(f"GD {init}: predicted first-step decrease lr*|g|^2 = {pred:.4f}, actual {actual:.4f}")
# zero init with gradient noise
for opt in ["gd", "adam"]:
    res = [train("zero", opt, s, noise_var=0.01) for s in range(3)]
    log(f"zero init, {opt}, gradient noise var 0.01: E(150) {np.mean([r_[0][-1] for r_ in res]):+.3f}; "
        f"E(20) {np.mean([r_[0][20] for r_ in res]):+.3f}")

fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.3))
sty = {("gaussian", "gd"): dict(color=CLARET, ls="-"), ("gaussian", "adam"): dict(color=CLARET, ls="--"),
       ("uniform", "gd"): dict(color=GREY, ls="-"), ("uniform", "adam"): dict(color=GREY, ls="--")}
lab = {("gaussian", "gd"): "Gaussian, GD", ("gaussian", "adam"): "Gaussian, Adam",
       ("uniform", "gd"): "uniform, GD", ("uniform", "adam"): "uniform, Adam"}
for key, res in runs.items():
    Em = np.mean([r_[0] for r_ in res], axis=0)
    Sm = np.mean([r_[1] for r_ in res], axis=0)
    axs[0].plot(Em, lw=1.8, label=lab[key], **sty[key])
    axs[1].semilogy(np.arange(1, len(Sm)+1), Sm, lw=1.8, **sty[key])
axs[0].axhline(E0A, color="k", lw=0.8, ls=":")
axs[0].text(148, E0A + 0.3, "$E_0$", ha="right", va="bottom", fontsize=9)
axs[0].set_xlabel("step"); axs[0].set_ylabel("energy $\\langle H\\rangle$")
axs[0].set_title("(a) energy", fontsize=10, loc="left")
axs[1].set_xlabel("step"); axs[1].set_ylabel("step length $\\|\\Delta\\theta\\|$")
axs[1].set_title("(b) how far each update moves", fontsize=10, loc="left")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, -0.06), fontsize=9)
fig.tight_layout(w_pad=3, rect=(0, 0.06, 1, 1))
fig.savefig("b8_gd_vs_adam.pdf"); plt.close(fig)

# ======================================================================= Part B: density matrices
nB = 5
HB = heisenberg(nB); czB = cz_ring_phase(nB)
log(f"Part B: {nB} qubits, E0 = {np.linalg.eigvalsh(HB)[0]:.4f}")

def dm_energy(thetas, p):
    """Local depolarising D(rho) = (1-p) rho + p Tr_q(rho) (x) I/2 on every qubit after each CZ ring."""
    B, nb = thetas.shape[0], thetas.shape[1]
    d = 2**nB
    rho = np.zeros((B, d, d), complex); rho[:, 0, 0] = 1
    phase = np.outer(czB, czB)
    for b in range(nb):
        rho = rho * phase
        if p > 0:
            for q in range(nB):
                t = rho.reshape(B, 2**q, 2, 2**(nB-q-1), 2**q, 2, 2**(nB-q-1))
                tr = t[:, :, 0, :, :, 0, :] + t[:, :, 1, :, :, 1, :]
                new = (1 - p) * t
                new[:, :, 0, :, :, 0, :] += p * 0.5 * tr
                new[:, :, 1, :, :, 1, :] += p * 0.5 * tr
                rho = new.reshape(B, d, d)
        for layer in (0, 1):
            for q in range(nB):
                tt = 2 * thetas[:, b, layer, q]
                G = np.array([rx(x) if layer == 0 else ry(x) for x in tt])  # (B,2,2)
                t = rho.reshape(B, 2**q, 2, 2**(nB-q-1), 2**q, 2, 2**(nB-q-1))
                t = np.einsum("bij,bajcdke->baicdke", G, t)
                t = np.einsum("bkl,bajcdle->bajcdke", G.conj(), t)
                rho = t.reshape(B, d, d)
    return np.real(np.einsum("ij,bji->b", HB, rho))

# sanity: p = 0 density matrix equals the statevector result
thc = np.random.default_rng(5).normal(0, 0.4, (3, 2, nB))
log(f"density-matrix (p=0) vs statevector: {dm_energy(thc[None], 0.0)[0]:.12f} vs {sv_energy(thc[None], nB, HB, czB)[0]:.12f}")

ps = [0.0, 0.01, 0.03]
depths = list(range(1, 11))
draws = 16
G2 = {(init, p): [] for init in ["gaussian", "uniform"] for p in ps}
ratio = {(init, p): [] for init in ["gaussian", "uniform"] for p in ps[1:]}
for nb in depths:
    gam = np.sqrt(1 / (16 * nb))
    for init in ["gaussian", "uniform"]:
        r = np.random.default_rng(200 + nb)
        vals = {p: [] for p in ps}
        for k in range(draws):
            th = r.normal(0, gam, (nb, 2, nB)) if init == "gaussian" else r.uniform(0, 2*np.pi, (nb, 2, nB))
            for p in ps:
                _, g = value_and_grad(th, lambda T: dm_energy(T, p))
                vals[p].append(np.sum(g**2))
        for p in ps:
            G2[(init, p)].append(np.mean(vals[p]))
        for p in ps[1:]:
            ratio[(init, p)].append(np.mean(vals[p]) / np.mean(vals[0.0]))
    log(f"blocks {nb:2d}: E|grad|^2 Gaussian p=0/0.01/0.03 = " +
        " / ".join(f"{G2[('gaussian', p)][-1]:.2f}" for p in ps) +
        "; uniform = " + " / ".join(f"{G2[('uniform', p)][-1]:.3f}" for p in ps) +
        f"; per parameter at p=0.03: G {G2[('gaussian', 0.03)][-1]/(2*nB*nb):.3f}, U {G2[('uniform', 0.03)][-1]/(2*nB*nb):.3f}"
        f"; kept fraction at p=0.03: G {ratio[('gaussian', 0.03)][-1]:.3f}, U {ratio[('uniform', 0.03)][-1]:.3f}")

fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.3))
lss = {0.0: "-", 0.01: "--", 0.03: ":"}
mk = {0.0: "o", 0.01: "s", 0.03: "^"}
for init, col in (("gaussian", CLARET), ("uniform", GREY)):
    for p in ps:
        axs[0].semilogy(depths, np.array(G2[(init, p)]) / (2*nB*np.array(depths)), ls=lss[p], marker=mk[p], ms=3.5, color=col, lw=1.5)
    for p in ps[1:]:
        axs[1].plot(depths, ratio[(init, p)], ls=lss[p], marker=mk[p], ms=3.5, color=col, lw=1.5)
axs[0].set_xlabel("blocks"); axs[0].set_ylabel(r"$\mathbb{E}\,(\partial_k E)^2$ per parameter, at the start")
axs[0].set_title("(a) gradient at initialisation", fontsize=10, loc="left")
axs[1].set_xlabel("blocks"); axs[1].set_ylabel("noisy / noiseless gradient$^2$")
axs[1].set_title("(b) fraction of the gradient that survives noise", fontsize=10, loc="left")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=CLARET, lw=2, label="Gaussian"), Line2D([], [], color=GREY, lw=2, label="uniform")] + \
    [Line2D([], [], color="k", ls=lss[p], marker=mk[p], ms=3.5, label=f"$p={p:g}$") for p in ps]
fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=9)
fig.tight_layout(w_pad=3, rect=(0, 0.06, 1, 1))
fig.savefig("b8_noise_gradients.pdf"); plt.close(fig)

# ======================================================================= Part C: channels on the Bloch ball
phi = np.linspace(0, 2*np.pi, 400)
x, z = np.sin(phi), np.cos(phi)
s = 0.3
fig, axs = plt.subplots(1, 3, figsize=(8.8, 3.0))
chans = [("depolarising", (1-s)*x, (1-s)*z), ("dephasing ($T_2$)", (1-2*s)*x, z),
         ("amplitude damping ($T_1$)", np.sqrt(1-s)*x, s + (1-s)*z)]
for ax, (name, xn, zn) in zip(axs, chans):
    ax.plot(x, z, color=LIGHT, lw=1.2)
    ax.fill(xn, zn, color=CLARET, alpha=0.15); ax.plot(xn, zn, color=CLARET, lw=1.8)
    ax.plot([0], [1], "k.", ms=5); ax.text(0.06, 1.02, r"$|0\rangle$", fontsize=9)
    ax.plot([0], [-1], "k.", ms=5); ax.text(0.06, -1.12, r"$|1\rangle$", fontsize=9)
    ax.set_aspect("equal"); ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.25, 1.2)
    ax.set_xlabel("$x$"); ax.set_ylabel("$z$"); ax.set_title(name, fontsize=10)
fig.tight_layout(w_pad=1.5)
fig.savefig("b8_channels.pdf"); plt.close(fig)

with open("make_block8_figs_output.txt", "w") as fh:
    fh.write("\n".join(out) + "\n")
