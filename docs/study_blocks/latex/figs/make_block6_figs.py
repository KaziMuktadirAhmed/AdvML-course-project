"""Exact-diagonalisation numbers and figures for Study Block 6 (run from the latex folder)."""
import numpy as np, matplotlib
from scipy.sparse import kron, identity, csr_matrix
from scipy.sparse.linalg import eigsh
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
RED, BLUE, GREY, GREEN = "#862633", "#1f4e8c", "#63666A", "#2e7d5b"
X = csr_matrix([[0, 1], [1, 0]]); Y = csr_matrix(np.array([[0, -1j], [1j, 0]])); Z = csr_matrix([[1, 0], [0, -1]])
def op(P, i, n):
    m = identity(1, format="csr")
    for k in range(n): m = kron(m, P if k == i else identity(2, format="csr"), format="csr")
    return m
def H(n): return sum(op(P, i, n) @ op(P, i + 1, n) for i in range(n - 1) for P in (X, Y, Z)).real
out = {}; Ns = list(range(2, 17)); E0s, gaps, degs = [], [], []
for n in Ns:
    w = np.sort(eigsh(H(n), k=min(6, 2 ** n - 2), which="SA", return_eigenvectors=False)) if n > 3 else np.linalg.eigvalsh(H(n).toarray())
    E0s.append(w[0]); deg = int(np.sum(np.abs(w - w[0]) < 1e-8)); degs.append(deg)
    gaps.append(w[deg] - w[0])
out["E0"] = {n: round(e, 4) for n, e in zip(Ns, E0s)}; out["deg"] = dict(zip(Ns, degs)); out["gap"] = {n: round(g, 4) for n, g in zip(Ns, gaps)}
einf = 1 - 4 * np.log(2); out["einf_per_bond"] = einf
# entanglement entropy and correlations in the ground state, N = 14 (even, unique ground state)
n = 14; w, v = eigsh(H(n), k=1, which="SA"); g = v[:, 0]
def half_entropy(state, n, cut):
    M = state.reshape(2 ** cut, 2 ** (n - cut)); s = np.linalg.svd(M, compute_uv=False) ** 2; s = s[s > 1e-14]
    return float(-(s * np.log2(s)).sum())
out["S_half_14"] = round(half_entropy(g, n, n // 2), 4)
cuts = list(range(1, n)); Sc = [half_entropy(g, n, c) for c in cuts]
z0 = 3; corr = [float((g.conj() @ (op(Z, z0, n) @ op(Z, z0 + r, n) @ g)).real) for r in range(1, n - z0)]
out["corr_from_site3"] = [round(c, 4) for c in corr]
neel_E = lambda n: -(n - 1)
out["neel_vs_exact"] = {m: (neel_E(m), round(E0s[Ns.index(m)], 3)) for m in (5, 7, 8, 10, 15)}
# figures
fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.2))
axs[0].plot(Ns, [e / (m - 1) for e, m in zip(E0s, Ns)], "o-", color=RED, ms=4, label="exact, open chain")
axs[0].axhline(einf, color="k", ls=":", lw=1); axs[0].text(16, einf + 0.06, r"$1-4\ln 2=-1.773$", ha="right", fontsize=9)
axs[0].axhline(-1, color=GREY, ls="--", lw=1); axs[0].text(16, -0.94, "best product state: $-1$", ha="right", fontsize=9, color=GREY)
axs[0].set_xlabel("qubits $N$"); axs[0].set_ylabel("ground energy per bond"); axs[0].set_ylim(-3.2, -0.7)
axs[1].plot([1 / m for m in Ns], gaps, "o", color=BLUE, ms=4)
axs[1].set_xlabel("$1/N$"); axs[1].set_ylabel(r"gap $\Delta=E_1-E_0$"); axs[1].set_xlim(0, 0.52)
axs[2].plot(cuts, Sc, "o-", color=GREEN, ms=4); axs[2].set_xlabel("cut position (qubits on the left)")
axs[2].set_ylabel("entanglement entropy (bits)"); axs[2].set_title("ground state, $N=14$", fontsize=10)
fig.tight_layout(); fig.savefig("figs/b6_ed.pdf"); plt.close(fig)
fig, ax = plt.subplots(figsize=(5.4, 3.0)); rr = np.arange(1, len(corr) + 1)
ax.bar(rr, corr, color=[RED if c < 0 else BLUE for c in corr])
ax.axhline(0, color="k", lw=0.8); ax.set_xlabel(r"distance $r$"); ax.set_ylabel(r"$\langle Z_4 Z_{4+r}\rangle$")
ax.set_title("ground state, $N=14$: alternating, slowly decaying", fontsize=10)
fig.tight_layout(); fig.savefig("figs/b6_correlations.pdf"); plt.close(fig)
for k, v in out.items(): print(k, v)
