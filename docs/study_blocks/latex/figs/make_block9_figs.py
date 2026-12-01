"""Every number and figure in Study Block 9 (Hamiltonians). Run from the latex folder:
    python figs/make_block9_figs.py
Prints the numbers quoted in the text and writes figs/b9_*.pdf.
Qubit order: qubit 1 is the LEFTMOST factor of the Kronecker product (most significant bit),
the same order as the paper's X_i = I^(i-1) (x) X (x) I^(N-i) and PennyLane's wire_order=range(N).
"""
import numpy as np, matplotlib
from scipy.linalg import expm
from scipy.sparse import kron as skron, identity as sid, csr_matrix
from scipy.sparse.linalg import eigsh
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
RED, BLUE, GREY, GREEN = "#862633", "#1f4e8c", "#63666A", "#2e7d5b"
np.set_printoptions(precision=4, suppress=True)

I2 = np.eye(2); X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1.0 + 0j, -1])
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}

def pauli_string(s):                       # "XZI" -> X (x) Z (x) I
    M = np.array([[1.0 + 0j]])
    for ch in s: M = np.kron(M, PAULI[ch])
    return M

def heisenberg_terms(n):                   # list of (coefficient, Pauli string), like qml.Hamiltonian
    terms = []
    for i in range(n - 1):
        for P in "XYZ":
            s = ["I"] * n; s[i] = P; s[i + 1] = P
            terms.append((1.0, "".join(s)))
    return terms

def dense(terms): return sum(c * pauli_string(s) for c, s in terms)

def expval(H, psi): return float(np.real(psi.conj() @ H @ psi))

def ket(bits): v = np.zeros(2 ** len(bits), complex); v[int(bits, 2)] = 1; return v

print("=== 1. Hermitian example M = [[1,-2i],[2i,1]]")
M = np.array([[1, -2j], [2j, 1]])
print("M == M^dagger:", np.allclose(M, M.conj().T))
w, v = np.linalg.eigh(M); print("eigenvalues", w); print("eigenvectors (columns)\n", v)
print("M (1,i):", M @ np.array([1, 1j]), " M (1,-i):", M @ np.array([1, -1j]))
print("M == I + 2Y:", np.allclose(M, I2 + 2 * Y))

print("\n=== 2. One-qubit Hamiltonian H1 = [[3, 1-2i],[1+2i,-1]]")
H1 = np.array([[3, 1 - 2j], [1 + 2j, -1]])
coef = {P: np.trace(PAULI[P].conj().T @ H1).real / 2 for P in "IXYZ"}
print("Pauli coefficients (Tr(P H)/2):", coef)
w1, v1 = np.linalg.eigh(H1); print("eigenvalues", w1)
print("ground state", v1[:, 0], " |amp|^2", np.abs(v1[:, 0]) ** 2)
for name, psi in [("|0>", ket("0")), ("|1>", ket("1")), ("|+>", np.array([1, 1]) / np.sqrt(2)),
                  ("|+i>", np.array([1, 1j]) / np.sqrt(2)), ("ground", v1[:, 0])]:
    print(f"<{name}|H1|{name}> = {expval(H1, psi):.4f}")
# eq.(14) check on |0>: sum lambda |<v|psi>|^2
p = np.abs(v1.conj().T @ ket("0")) ** 2; print("probabilities of the two energies in |0>:", p, " weighted avg", (w1 * p).sum())

print("\n=== 3. Kronecker products")
for s in ["ZI", "IZ", "ZZ", "XX", "YY"]:
    print(s, "\n", pauli_string(s).real if s != "YY" else pauli_string(s))
H2 = dense(heisenberg_terms(2)); print("H for N=2 (real part):\n", H2.real, " imag max", np.abs(H2.imag).max())
w2, v2 = np.linalg.eigh(H2); print("N=2 eigenvalues", w2); print("N=2 ground vector", v2[:, 0])

print("\n=== 4. Energies of states, N=2")
sing = (ket("01") - ket("10")) / np.sqrt(2); trip0 = (ket("01") + ket("10")) / np.sqrt(2)
plus = np.array([1, 1]) / np.sqrt(2)
for name, psi in [("00", ket("00")), ("01", ket("01")), ("++", np.kron(plus, plus)), ("singlet", sing), ("triplet0", trip0)]:
    parts = [expval(pauli_string(s), psi) for s in ("XX", "YY", "ZZ")]
    print(f"{name}: <XX>,<YY>,<ZZ> = {np.round(parts, 4)}  total {sum(parts):.4f}")
# best product state: scan
rng = np.random.default_rng(0); best = 9
for _ in range(20000):
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)); a /= np.linalg.norm(a, axis=1, keepdims=True)
    best = min(best, expval(H2, np.kron(a[0], a[1])))
print("lowest energy over 20000 random product states:", round(best, 4))

print("\n=== 5. N=3: classical (ZZ only) vs full Heisenberg")
Hzz3 = dense([(1.0, "ZZI"), (1.0, "IZZ")])
for b in range(8):
    bits = format(b, "03b"); print(bits, int(Hzz3[b, b].real))
H3 = dense(heisenberg_terms(3)); w3 = np.linalg.eigvalsh(H3); print("Heisenberg N=3 eigenvalues", np.round(w3, 4))
print("diagonal of H3 equals Hzz3:", np.allclose(np.diag(H3), np.diag(Hzz3)), " off-diagonal nonzeros:", int(np.sum(np.abs(H3 - np.diag(np.diag(H3))) > 1e-12)))

print("\n=== 6. Constant shift")
print("eig(H2 + 5I) =", np.linalg.eigvalsh(H2 + 5 * np.eye(4)))

print("\n=== 7. Matrix exponential / time evolution")
t = np.pi / 4
print("expm(-i X pi/4) =\n", expm(-1j * X * t), "\n cos I - i sin X =\n", np.cos(t) * I2 - 1j * np.sin(t) * X)
print("expm(-i Z t), t=0.3:\n", expm(-1j * Z * 0.3))
# via eigendecomposition
U_eig = v1 @ np.diag(np.exp(-1j * w1 * 0.5)) @ v1.conj().T
print("H1 evolution t=0.5 via eig == expm:", np.allclose(U_eig, expm(-1j * H1 * 0.5)))
ts = np.linspace(0, 3, 301); psi0 = ket("0")
E_t, Z_t = [], []
for tt in ts:
    psi = expm(-1j * H1 * tt) @ psi0; E_t.append(expval(H1, psi)); Z_t.append(expval(Z, psi))
print("energy under its own evolution: min %.6f max %.6f" % (min(E_t), max(E_t)))
for tt in (0, 0.5, 1.0):
    psi = expm(-1j * H1 * tt) @ psi0; print(f"t={tt}: <H1>={expval(H1, psi):.4f}, <Z>={expval(Z, psi):.4f}, p(0)={abs(psi[0])**2:.4f}")
print("is H2 unitary?", np.allclose(H2 @ H2.conj().T, np.eye(4)), " is expm(-i H2) unitary?", np.allclose(expm(-1j * H2) @ expm(-1j * H2).conj().T, np.eye(4)))

print("\n=== 8. VQE on H1 with a too-small ansatz R_Y(theta)|0>")
th = np.linspace(-np.pi, np.pi, 721)
def ry(a): return np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])
def rx(a): return np.array([[np.cos(a / 2), -1j * np.sin(a / 2)], [-1j * np.sin(a / 2), np.cos(a / 2)]])
f = np.array([expval(H1, ry(a) @ psi0) for a in th])
print("min over theta of <H1> with R_Y only: %.4f at theta=%.4f; formula 1 - sqrt(5) = %.4f" % (f.min(), th[f.argmin()], 1 - np.sqrt(5)))
print("check f = 1 + sin + 2cos at 0.5:", expval(H1, ry(0.5) @ psi0), 1 + np.sin(0.5) + 2 * np.cos(0.5))
# two-parameter ansatz R_X(phi) R_Y(theta)|0>: can reach every state (up to phase)
best2 = min(expval(H1, rx(b) @ ry(a) @ psi0) for a in np.linspace(-np.pi, np.pi, 361) for b in np.linspace(-np.pi, np.pi, 361))
print("min with R_X R_Y (grid):", round(best2, 4))

print("\n=== 9. Sizes and the 15-qubit chain")
for n in (2, 3, 4, 10, 15, 20, 30, 50):
    d = 2 ** n; print(f"N={n}: dim {d:,}; dense complex128 H = {16 * d * d:,.0f} bytes; state vector = {16 * d:,.0f} bytes; terms {3 * (n - 1)}")
sX, sY, sZ = (csr_matrix(P) for P in (X, Y, Z))
def op(P, i, n):
    m = sid(1, format="csr")
    for k in range(n): m = skron(m, P if k == i else sid(2, format="csr"), format="csr")
    return m
def Hs(n): return sum(op(P, i, n) @ op(P, i + 1, n) for i in range(n - 1) for P in (sX, sY, sZ)).real.tocsr()
for n in (4, 15):
    Hn = Hs(n); Hn.eliminate_zeros(); wn = eigsh(Hn, k=3, which="SA", return_eigenvectors=False)
    z = np.zeros(2 ** n); z[0] = 1; neel = np.zeros(2 ** n); neel[int("01" * (n // 2) + "0" * (n % 2), 2)] = 1
    print(f"N={n}: nnz {Hn.nnz:,} of {(2**n)**2:,} ({Hn.nnz / 4**n:.2e}); sparse bytes ~{Hn.nnz * 12 + (2**n + 1) * 4:,}; lowest eigenvalues {np.sort(wn)}; <0..0|H|0..0> = {z @ Hn @ z}; <0101..|H|0101..> = {neel @ Hn @ neel}")
H4 = dense(heisenberg_terms(4)).real; w4 = np.linalg.eigvalsh(H4); d4 = np.diag(H4)
print("N=4 full spectrum", np.round(w4, 4)); print("N=4 diagonal (classical ZZ energies)", np.sort(d4))
H15sp = Hs(15)
print("check from-terms vs project: E0(15) =", round(float(eigsh(H15sp, k=1, which='SA', return_eigenvectors=False)[0]), 4))

print("\n=== 10. Measuring <H> from three settings, N=4, random product state")
st = [np.array([np.cos(a), np.exp(1j * b) * np.sin(a)]) for a, b in rng.uniform(0, 3, size=(4, 2))]
psi4 = st[0]
for s in st[1:]: psi4 = np.kron(psi4, s)
terms = heisenberg_terms(4); vals = {s: expval(pauli_string(s), psi4) for _, s in terms}
print("sum of 9 term averages", round(sum(vals.values()), 6), " direct <H>", round(expval(dense(terms), psi4), 6))

# ---------------- figures ----------------
# Fig 1: spectra N=4, classical vs quantum
fig, ax = plt.subplots(figsize=(6.2, 3.4))
for x0, levels, col, lab in [(0, np.sort(d4), GREY, "only the $ZZ$ terms\n(diagonal: a lookup table)"), (1, w4, RED, "full Heisenberg\n$XX+YY+ZZ$")]:
    vals_, counts = np.unique(np.round(levels, 6), return_counts=True)
    for e, c in zip(vals_, counts):
        ax.hlines(e, x0 - 0.3, x0 + 0.3, color=col, lw=2)
        ax.text(x0 + 0.34, e, f"{e:+.3f}" + (f"  (x{c})" if c > 1 else ""), va="center", fontsize=8.5, color=col)
ax.set_xticks([0, 1]); ax.set_xticklabels(["only the $ZZ$ terms\n(diagonal: a lookup table)", "full Heisenberg\n$XX+YY+ZZ$"])
ax.set_xlim(-0.5, 1.95); ax.set_ylabel("energy (eigenvalue)"); ax.set_title("all 16 energy levels, $N = 4$", fontsize=10)
fig.tight_layout(); fig.savefig("figs/b9_spectrum.pdf"); plt.close(fig)
# Fig 2: (a) evolution conserves energy; (b) ansatz limitation
fig, axs = plt.subplots(1, 2, figsize=(11, 3.3))
axs[0].plot(ts, E_t, color=RED, lw=2, label=r"energy $\langle H_1\rangle$")
axs[0].plot(ts, Z_t, color=BLUE, lw=1.5, ls="--", label=r"$\langle Z\rangle$")
axs[0].set_xlabel("time $t$"); axs[0].set_title(r"(a) $|\psi(t)\rangle = e^{-iH_1t}|0\rangle$", fontsize=10); axs[0].legend(fontsize=9, frameon=False, loc="center right")
axs[1].plot(th, f, color=RED, lw=2, label=r"$\langle H_1\rangle$ for $R_Y(\theta)|0\rangle$")
axs[1].axhline(w1[0], color="k", ls=":", lw=1.2); axs[1].text(-0.6, w1[0] - 0.42, r"ground energy $E_0=-2$", fontsize=9)
axs[1].axhline(f.min(), color=GREY, ls="--", lw=1); axs[1].text(-0.6, f.min() + 0.15, r"best $R_Y$ alone can do: $1-\sqrt{5}=-1.236$", fontsize=9, color=GREY)
axs[1].axhline(w1[1], color="k", ls=":", lw=1.2); axs[1].text(-3.1, w1[1] + 0.15, r"highest energy $E_{\max}=4$", fontsize=9)
axs[1].set_xlabel(r"$\theta$"); axs[1].set_ylabel(r"$\langle H_1\rangle$ of $R_Y(\theta)|0\rangle$")
axs[1].set_title(r"(b) every trial energy stays between $E_0$ and $E_{\max}$", fontsize=10)
axs[1].set_ylim(-2.7, 4.7)
axs[0].set_ylabel("value")
fig.tight_layout(); fig.savefig("figs/b9_evolution_and_bound.pdf"); plt.close(fig)
print("\nfigures written")
