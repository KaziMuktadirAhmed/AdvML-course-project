"""Figures and numbers for Study Block 7 (quantum machine learning classification).

Every number quoted in block7_qml_classification.tex as "computed" comes from this
script. Data: scikit-learn 8x8 digits, classes 3 vs 8 (the S2b dataset), stratified
70/30 split with random_state=0, PCA to 30 components fitted on the training set,
min-max scaled to [0, pi] with training ranges (the S2b pipeline).

Model: the S2b/S2d circuit at 15 qubits. Qubit q gets RY(PC q) then RX(PC 15+q)
(library angles, e^{-i a P/2}); then 10 blocks of [CZ ring -> RX -> RY] with the
paper convention R_P(theta) = e^{-i theta P}; readout <Z> on qubit 0.

Run:  python make_block7_figs.py   (about a minute on a laptop)
"""
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

CLARET = "#862633"
GREY = "#63666A"
LIGHT = "#B9BBBE"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "mathtext.fontset": "stixsans", "savefig.bbox": "tight",
})
out = []
def log(s):
    print(s); out.append(s)

# ------------------------------------------------------------------ data
d = load_digits()
mask = np.isin(d.target, [3, 8])
X, y = d.data[mask], np.where(d.target[mask] == 3, 1, -1)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
log(f"train {len(ytr)}, test {len(yte)}")
NQ = 15
pca = PCA(n_components=2 * NQ).fit(Xtr)
log(f"PCA 64 -> 30 keeps {pca.explained_variance_ratio_.sum():.3f} of the variance")
Ztr, Zte = pca.transform(Xtr), pca.transform(Xte)
lo, hi = Ztr.min(0), Ztr.max(0)
Atr = np.pi * (Ztr - lo) / (hi - lo)
Ate = np.pi * (Zte - lo) / (hi - lo)
log(f"test angles outside [0, pi]: {np.mean((Ate < 0) | (Ate > np.pi)):.3f} of entries")
# qubit q: a = PC q (index q), b = PC 15+q (index 15+q)
a_tr, b_tr = Atr[:, :NQ], Atr[:, NQ:]
a_te, b_te = Ate[:, :NQ], Ate[:, NQ:]

def bloch(a, b):
    """Bloch vector after RY(a) then RX(b) on |0>: (sin a, -cos a sin b, cos a cos b)."""
    return np.stack([np.sin(a), -np.cos(a) * np.sin(b), np.cos(a) * np.cos(b)], -1)

# ------------------------------------------------------------------ baselines
def acc(pred, yy):
    return np.mean(np.sign(pred) == yy)

f0_te = np.cos(a_te[:, 0]) * np.cos(b_te[:, 0])
f0_tr = np.cos(a_tr[:, 0]) * np.cos(b_tr[:, 0])
log(f"zero-init rule cos(PC1)cos(PC16): train acc {acc(f0_tr, ytr):.3f}, test acc {acc(f0_te, yte):.3f}, "
    f"test MSE {np.mean((f0_te - yte)**2):.3f}")
log(f"PC1 alone cos(PC1): test acc {acc(np.cos(a_te[:,0]), yte):.3f}")
lr = LogisticRegression(max_iter=5000).fit(Atr, ytr)
log(f"logistic regression on the 30 scaled angles: test acc {lr.score(Ate, yte):.3f}")
Btr = bloch(a_tr, b_tr).reshape(len(ytr), -1)
Bte = bloch(a_te, b_te).reshape(len(yte), -1)
lrb = LogisticRegression(max_iter=5000).fit(Btr, ytr)
log(f"logistic regression on the 45 Bloch components: test acc {lrb.score(Bte, yte):.3f}")
blind = np.mean(np.abs(np.cos(a_tr)) < 0.2, axis=0)
log("blind-spot fraction |cos a_q| < 0.2 per qubit (train): " +
    " ".join(f"{v:.2f}" for v in blind) + f"; mean {blind.mean():.3f}")

# ------------------------------------------------------------------ check: Pauli expansion on 3 qubits
def kron_all(ms):
    r = np.array([[1.0 + 0j]])
    for m in ms:
        r = np.kron(r, m)
    return r
I2 = np.eye(2); Xp = np.array([[0, 1], [1, 0]]); Yp = np.array([[0, -1j], [1j, 0]]); Zp = np.diag([1, -1])
PAULI = [I2, Xp, Yp, Zp]
def rx(t): return np.array([[np.cos(t/2), -1j*np.sin(t/2)], [-1j*np.sin(t/2), np.cos(t/2)]])
def ry(t): return np.array([[np.cos(t/2), -np.sin(t/2)], [np.sin(t/2), np.cos(t/2)]])
rng = np.random.default_rng(7)
n3 = 3
U = np.eye(2**n3, dtype=complex)
cz = np.ones(2**n3)
for idx in range(2**n3):
    bits = [(idx >> (n3-1-k)) & 1 for k in range(n3)]
    cz[idx] = (-1) ** sum(bits[k] * bits[(k+1) % n3] for k in range(n3))
for blk in range(2):
    th = rng.uniform(0, 2*np.pi, (2, n3))
    U = np.diag(cz) @ U
    U = kron_all([rx(2*t) for t in th[0]]) @ U
    U = kron_all([ry(2*t) for t in th[1]]) @ U
M = U.conj().T @ kron_all([Zp, I2, I2]) @ U
coef = {}
for P in itertools.product(range(4), repeat=n3):
    coef[P] = np.real(np.trace(M @ kron_all([PAULI[p] for p in P]))) / 2**n3
xa, xb = rng.uniform(0, np.pi, n3), rng.uniform(0, np.pi, n3)
psi = kron_all([(rx(xb[q]) @ ry(xa[q]))[:, [0]] for q in range(n3)])
f_direct = np.real(psi.conj().T @ M @ psi)[0, 0]
nv = bloch(xa, xb)
f_exp = sum(c * np.prod([1.0 if p == 0 else nv[q, p-1] for q, p in enumerate(P)]) for P, c in coef.items())
log(f"Pauli-expansion check (3 qubits, random circuit): direct {f_direct:.12f}, expansion {f_exp:.12f}, "
    f"sum of squared coefficients {sum(c*c for c in coef.values()):.12f}")

# ------------------------------------------------------------------ 15-qubit simulator
N = NQ
dim = 2 ** N
bits = ((np.arange(dim)[:, None] >> (N - 1 - np.arange(N))[None, :]) & 1)
cz_ring = (-1.0) ** np.sum(bits * np.roll(bits, -1, axis=1), axis=1)
z0 = 1.0 - 2.0 * bits[:, 0]

def encode(a, b):
    # RY(a)|0> = (c, s); RX(b)(c, s) = (cb c - i sb s, -i sb c + cb s)
    c, s, cb, sb = np.cos(a/2), np.sin(a/2), np.cos(b/2), np.sin(b/2)
    v = np.stack([cb*c - 1j*sb*s, -1j*sb*c + cb*s], -1)  # shape (B, N, 2)
    psi = v[:, 0, :]
    for q in range(1, N):
        psi = (psi[:, :, None] * v[:, q, None, :]).reshape(len(a), -1)
    return psi

def apply_1q(psi, G, q):
    B = psi.shape[0]
    t = psi.reshape(B, 2**q, 2, 2**(N-q-1))
    t = np.einsum("ij,bajc->baic", G, t)
    return t.reshape(B, dim)

def model(theta, a, b):
    """theta shape (blocks, 2, N) in the paper convention."""
    psi = encode(a, b)
    for blk in range(theta.shape[0]):
        psi = psi * cz_ring
        for q in range(N):
            psi = apply_1q(psi, rx(2*theta[blk, 0, q]), q)
        for q in range(N):
            psi = apply_1q(psi, ry(2*theta[blk, 1, q]), q)
    return np.real(np.sum(np.abs(psi)**2 * z0, axis=1))

f_zero = model(np.zeros((10, 2, N)), a_te, b_te)
log(f"15-qubit simulator, theta = 0: max |f - cos(PC1)cos(PC16)| = {np.max(np.abs(f_zero - f0_te)):.2e}")

gamma = np.sqrt(1/80)
draws = 12
import os
CACHE = "b7_sim_cache.npz"
if os.path.exists(CACHE):
    z = np.load(CACHE)
    spread = {"gaussian": z["sg"], "uniform": z["su"]}
    examples = {"gaussian": z["eg"], "uniform": z["eu"]}
else:
    spread = {"gaussian": [], "uniform": []}
    examples = {}
    for init in ["gaussian", "uniform"]:
        r = np.random.default_rng(100)
        for k in range(draws):
            th = r.normal(0, gamma, (10, 2, N)) if init == "gaussian" else r.uniform(0, 2*np.pi, (10, 2, N))
            f = model(th, a_te, b_te)
            spread[init].append((np.std(f), np.mean(np.abs(f))))
            if k == 0:
                examples[init] = f
        spread[init] = np.array(spread[init])
    np.savez(CACHE, sg=spread["gaussian"], su=spread["uniform"], eg=examples["gaussian"], eu=examples["uniform"])
for init in ["gaussian", "uniform"]:
    s_ = np.array(spread[init])
    log(f"{init:8s}: std over test images of f(x), mean over {draws} draws = {s_[:,0].mean():.4f} "
        f"(range {s_[:,0].min():.4f}-{s_[:,0].max():.4f}); mean |f| = {s_[:,1].mean():.4f}")
for init in ["gaussian", "uniform"]:
    f = examples[init]
    log(f"{init:8s} draw 0: accuracy of sign(f) {acc(f, yte):.3f}, corr(f, y) {np.corrcoef(f, yte)[0,1]:.3f}")

# ------------------------------------------------------------------ quantum product kernel
def product_kernel(a1, b1, a2, b2, c=1.0):
    n1, n2 = bloch(c*a1, c*b1), bloch(c*a2, c*b2)
    # per-qubit fidelity (1 + n.n')/2, product over qubits
    dots = np.einsum("iqk,jqk->ijq", n1, n2)
    return np.prod((1 + dots) / 2, axis=2)

K_tr = product_kernel(a_tr, b_tr, a_tr, b_tr)
off = K_tr[~np.eye(len(ytr), dtype=bool)]
log(f"product kernel, bandwidth 1: off-diagonal mean {off.mean():.2e}, median {np.median(off):.2e}")
pq = (1 + np.einsum("iqk,jqk->ijq", bloch(a_tr, b_tr), bloch(a_tr, b_tr))) / 2
log(f"mean per-qubit fidelity between training images (bandwidth 1): {pq[~np.eye(len(ytr), dtype=bool)].mean():.3f}")
conc = {}
for c in [1.0, 3.0]:
    rows = []
    for nq in range(1, N + 1):
        Kq = product_kernel(a_tr[:, :nq], b_tr[:, :nq], a_tr[:, :nq], b_tr[:, :nq], c)
        o = Kq[~np.eye(len(ytr), dtype=bool)]
        rows.append((nq, o.mean()))
    conc[c] = np.array(rows)
    log(f"bandwidth {c}: mean off-diagonal kernel at 1, 5, 10, 15 qubits = " +
        ", ".join(f"{conc[c][i-1,1]:.2e}" for i in [1, 5, 10, 15]))
cs = np.geomspace(0.03, 8.0, 24)
bw = []
for c in cs:
    Ktr = product_kernel(a_tr, b_tr, a_tr, b_tr, c)
    Kte = product_kernel(a_te, b_te, a_tr, b_tr, c)
    m1 = SVC(kernel="precomputed", C=1).fit(Ktr, ytr)
    bw.append((c, m1.score(Kte, yte), m1.score(Ktr, ytr)))
for c, te, trn in bw:
    log(f"  bandwidth {c:.3f}: SVM C=1 test {te:.3f}, train {trn:.3f}")
rbf = max(SVC(kernel="rbf", C=C, gamma="scale").fit(Atr, ytr).score(Ate, yte) for C in [1, 10, 100])
log(f"classical RBF SVM on the 30 angles (best C): test acc {rbf:.3f}")

# ------------------------------------------------------------------ figures
# (1) zero-init rule
fig, ax = plt.subplots(figsize=(5.2, 4.0))
g = np.linspace(0, np.pi, 300)
GA, GB = np.meshgrid(g, g)
im = ax.contourf(GA, GB, np.cos(GA) * np.cos(GB), levels=21, cmap="Greys", alpha=0.55)
ax.contour(GA, GB, np.cos(GA) * np.cos(GB), levels=[0], colors="k", linewidths=1.2)
ax.axvspan(np.arccos(0.2), np.arccos(-0.2), color=CLARET, alpha=0.12, lw=0)
ax.text(np.pi/2, 0.06, "blind spot $|\\cos a|<0.2$", ha="center", va="bottom", fontsize=8, color=CLARET,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
ax.scatter(a_te[yte == 1, 0], b_te[yte == 1, 0], s=16, c=CLARET, marker="o", label="digit 3 (label +1)")
ax.scatter(a_te[yte == -1, 0], b_te[yte == -1, 0], s=18, c="k", marker="x", label="digit 8 (label $-1$)")
ax.set_xlabel("$a$ = scaled PC1 (RY angle on qubit 1)")
ax.set_ylabel("$b$ = scaled PC16 (RX angle on qubit 1)")
cb = fig.colorbar(im, ax=ax); cb.set_label(r"$f(x)=\cos a\,\cos b$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8)
fig.savefig("b7_zero_rule.pdf"); plt.close(fig)

# (2) losses vs margin
m = np.linspace(-1, 1, 400)
fig, ax = plt.subplots(figsize=(5.0, 3.2))
ax.plot(m, (1 - m)**2, color=CLARET, lw=2, label=r"MSE $(1-m)^2$ (ours)")
ax.plot(m, np.maximum(0, 1 - m), color="k", lw=1.5, ls="--", label=r"hinge $\max(0,1-m)$")
ax.plot(m, np.log1p(np.exp(-4*m)) / np.log(2), color=GREY, lw=1.5, ls=":",
        label=r"logistic $\log_2(1+e^{-4m})$")
ax.axvline(0, color=LIGHT, lw=0.8)
ax.set_xlabel(r"margin $m = y\,f(x)$  (circuit output times label)")
ax.set_ylabel("loss")
ax.text(0.03, 3.6, "right side of 0:\ncorrect sign", fontsize=8, color=GREY)
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.savefig("b7_losses.pdf"); plt.close(fig)

# (3) kernel concentration and bandwidth
bw = np.array(bw)
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2))
axs[0].semilogy(conc[1.0][:, 0], conc[1.0][:, 1], "o-", color=CLARET, ms=4, label="angles in $[0,\\pi]$ (ours)")
axs[0].semilogy(conc[3.0][:, 0], conc[3.0][:, 1], "s--", color=GREY, ms=3.5, label="angles in $[0,3\\pi]$")
axs[0].legend(frameon=False, fontsize=8, loc="lower left")
axs[0].set_xlabel("number of qubits used (2 features each)")
axs[0].set_ylabel(r"mean off-diagonal $k(x,x')$")
axs[0].set_title("(a) kernel values concentrate", fontsize=10, loc="left")
axs[1].semilogx(bw[:, 0], bw[:, 1], "o-", color=CLARET, ms=4, label="test accuracy")
axs[1].semilogx(bw[:, 0], bw[:, 2], "s--", color=GREY, ms=3.5, label="train accuracy")
axs[1].axhline(lr.score(Ate, yte), color="k", lw=0.9, ls=":", label="logistic regression")
axs[1].set_xlabel(r"bandwidth $c$ (angles multiplied by $c$)")
axs[1].set_ylabel("accuracy (SVM, $C=1$)")
axs[1].set_title("(b) bandwidth: underfit to overfit", fontsize=10, loc="left")
axs[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.66))
fig.tight_layout(w_pad=3)
fig.savefig("b7_kernel.pdf"); plt.close(fig)

# (4) output spread at initialisation
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
for ax, init, title in zip(axs, ["gaussian", "uniform"],
                           [r"(a) Gaussian start, $\gamma^2=1/80$", r"(b) uniform start on $[0,2\pi]$"]):
    f = examples[init]
    bins = np.linspace(-1, 1, 41)
    ax.hist(f[yte == 1], bins=bins, color=CLARET, alpha=0.75, label="digit 3")
    ax.hist(f[yte == -1], bins=bins, color=GREY, alpha=0.6, hatch="//", label="digit 8")
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel(r"circuit output $f(x)=\langle Z_1\rangle$ before training")
axs[0].set_ylabel("number of test images")
axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout(w_pad=2)
fig.savefig("b7_output_spread.pdf"); plt.close(fig)

with open("make_block7_figs_output.txt", "w") as fh:
    fh.write("\n".join(out) + "\n")
