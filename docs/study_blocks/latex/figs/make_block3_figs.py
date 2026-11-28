"""Figures and numbers for Study Block 3 (run from the latex folder: python figs/make_block3_figs.py).
Exact small-system simulations: real vs imaginary time, Trotter error, adiabatic preparation, operator spreading."""
import numpy as np, matplotlib
from functools import reduce
from scipy.linalg import expm
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
RED, BLUE, GREY, GREEN = "#862633", "#1f4e8c", "#63666A", "#2e7d5b"
I2 = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1.])
def op(P, i, n): return reduce(np.kron, [P if k == i else I2 for k in range(n)])
def heis(n, groups=False):
    G = [sum(op(P, i, n) @ op(P, i + 1, n) for i in range(n - 1)) for P in (X, Y, Z)]
    return G if groups else sum(G)
def basis(bits): v = np.zeros(2 ** len(bits), complex); v[int("".join(map(str, bits)), 2)] = 1; return v
out = {}

# ---------- 1-2. real time vs imaginary time, 6 qubits, from the Neel state |101010>
n = 6; H = heis(n); E, V = np.linalg.eigh(H); E0 = E[0]
psi0 = basis([1, 0, 1, 0, 1, 0]); out["E0_6"] = E0; out["Eneel_6"] = (psi0.conj() @ H @ psi0).real
ts = np.linspace(0, 6, 241); Ereal, Z1 = [], []
for t in ts:
    s = V @ (np.exp(-1j * E * t) * (V.conj().T @ psi0))
    Ereal.append((s.conj() @ H @ s).real); Z1.append((s.conj() @ op(Z, 0, n) @ s).real)
taus = np.linspace(0, 3, 241); Eimag = []
for tau in taus:
    s = V @ (np.exp(-(E - E0) * tau) * (V.conj().T @ psi0)); s /= np.linalg.norm(s)
    Eimag.append((s.conj() @ H @ s).real)
out["Eimag_tau1"] = Eimag[80]; out["Eimag_tau3"] = Eimag[-1]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.2))
axs[0].plot(ts, Ereal, color=RED, lw=2, label=r"energy $\langle H\rangle$")
axs[0].plot(ts, Z1, color=BLUE, lw=1.3, label=r"$\langle Z_1\rangle$ (one spin)")
axs[0].axhline(E0, color="k", ls=":", lw=1); axs[0].text(6, E0 + 0.25, rf"ground energy $E_0={E0:.2f}$", ha="right", fontsize=9)
axs[0].set_xlabel("real time $t$"); axs[0].set_title(r"real time: $e^{-iHt}$", fontsize=10.5); axs[0].legend(fontsize=8.5, frameon=False, loc="center right")
axs[1].plot(taus, Eimag, color=GREEN, lw=2, label=r"energy $\langle H\rangle$")
axs[1].axhline(E0, color="k", ls=":", lw=1); axs[1].set_xlabel(r"imaginary time $\tau$")
axs[1].set_title(r"imaginary time: $e^{-\tau H}$, renormalised", fontsize=10.5); axs[1].legend(fontsize=8.5, frameon=False)
fig.tight_layout(); fig.savefig("figs/b3_real_vs_imag.pdf"); plt.close(fig)

# ---------- 3. Trotter error, 6 qubits, H = A_X + A_Y + A_Z, t = 1
GX, GY, GZ = heis(n, groups=True); Uex = expm(-1j * H * 1.0)
ns = [1, 2, 4, 8, 16, 32, 64]; err1, err2 = [], []
for m in ns:
    dt = 1.0 / m
    S1 = expm(-1j * GX * dt) @ expm(-1j * GY * dt) @ expm(-1j * GZ * dt)
    S2 = expm(-1j * GZ * dt / 2) @ expm(-1j * GY * dt / 2) @ expm(-1j * GX * dt) @ expm(-1j * GY * dt / 2) @ expm(-1j * GZ * dt / 2)
    err1.append(np.linalg.norm(np.linalg.matrix_power(S1, m) - Uex, 2))
    err2.append(np.linalg.norm(np.linalg.matrix_power(S2, m) - Uex, 2))
out["trotter1"] = dict(zip(ns, np.round(err1, 4))); out["trotter2"] = dict(zip(ns, np.round(err2, 5)))
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.loglog(ns, err1, "o-", color=RED, label="first order (Lie–Trotter)")
ax.loglog(ns, err2, "s-", color=BLUE, label="second order (symmetric)")
ax.loglog(ns, err1[0] / np.array(ns), ":", color=GREY, label=r"$\propto 1/n$")
ax.loglog(ns, err2[0] / np.array(ns) ** 2, "--", color=GREY, label=r"$\propto 1/n^2$")
ax.set_xlabel("Trotter steps $n$"); ax.set_ylabel(r"$\|U_{\rm Trotter}-e^{-iHt}\|$"); ax.legend(fontsize=8.5, frameon=False)
fig.tight_layout(); fig.savefig("figs/b3_trotter.pdf"); plt.close(fig)

# ---------- 4. adiabatic preparation: H(s) = (1-s) H0 + s H, H0 = sum_i (-1)^i Z_i, start in its ground state |101010>
H0 = sum((-1) ** i * op(Z, i, n) for i in range(n))
gs0 = basis([1, 0, 1, 0, 1, 0]); assert np.isclose((gs0 @ H0 @ gs0).real, np.linalg.eigvalsh(H0)[0])
gaps = [np.diff(np.linalg.eigvalsh((1 - s) * H0 + s * H)[:2])[0] for s in np.linspace(0, 1, 101)]
fig, ax = plt.subplots(figsize=(5.6, 3.2)); res = {}
for Ttot, c in ((1, BLUE), (5, GREY), (20, GREEN), (60, RED)):
    steps = int(40 * Ttot); dt = Ttot / steps; s_ = np.array(gs0); Es = []
    for k in range(steps):
        sv = (k + 0.5) / steps; Hs = (1 - sv) * H0 + sv * H
        w, U = np.linalg.eigh(Hs); s_ = U @ (np.exp(-1j * w * dt) * (U.conj().T @ s_))
        Es.append((s_.conj() @ H @ s_).real)
    res[Ttot] = (Es[-1], abs(V[:, 0].conj() @ s_) ** 2)
    ax.plot(np.linspace(0, 1, steps), Es, color=c, lw=1.6, label=f"$T={Ttot}$: final {Es[-1]:.2f}, overlap {res[Ttot][1]:.2f}")
ax.axhline(E0, color="k", ls=":", lw=1); ax.set_xlabel("schedule $s=t/T$"); ax.set_ylabel(r"$\langle H\rangle$ of target")
ax.legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig("figs/b3_adiabatic.pdf"); plt.close(fig)
out["adiabatic"] = {k: (round(v[0], 3), round(v[1], 3)) for k, v in res.items()}; out["min_gap"] = round(min(gaps), 3)

# ---------- 5. operator spreading: Pauli-weight distribution of U^dag Z_1 U
def pauli_weights(O, n):
    """mass of O on Pauli strings of each weight; O normalised so that sum of masses = 1"""
    B = np.array([I2, X, Y, Z]) / 2.0
    T = O.reshape([2] * (2 * n))
    for q in range(n):                     # contract qubit q's row and column axes with the 4 Paulis
        T = np.tensordot(T, B, axes=([0, n - q], [2, 1]))   # Tr(P O)/2 per qubit
    c = T.reshape(-1)                      # coefficient on each Pauli string (index order: qubits 0..n-1, base 4)
    idx = np.indices([4] * n).reshape(n, -1)
    wt = (idx != 0).sum(0)
    mass = np.bincount(wt, weights=np.abs(c) ** 2, minlength=n + 1)
    return mass / mass.sum()
def RXl(t): return np.cos(t / 2) * I2 - 1j * np.sin(t / 2) * X
def RYl(t): return np.cos(t / 2) * I2 - 1j * np.sin(t / 2) * Y
nq, blocks = 8, 4
def layer1(gates): return reduce(np.kron, gates)
def ring(n, kind):
    U = np.eye(2 ** n, dtype=complex)
    for i in range(n):
        j = (i + 1) % n
        if kind == "CZ":
            d = np.ones(2 ** n); bits = (np.arange(2 ** n)[:, None] >> (n - 1 - np.array([i, j]))) & 1
            d[(bits[:, 0] == 1) & (bits[:, 1] == 1)] = -1; G = np.diag(d)
        else:
            G = np.zeros((2 ** n, 2 ** n)); 
            for b in range(2 ** n):
                cb = (b >> (n - 1 - i)) & 1; G[b ^ ((1 << (n - 1 - j)) if cb else 0), b] = 1
        U = G @ U
    return U
def circuit(thetas, kind):
    U = np.eye(2 ** nq, dtype=complex); R = ring(nq, kind); k = 0
    for _ in range(blocks):
        U = R @ U
        U = layer1([RXl(2 * thetas[k + q]) for q in range(nq)]) @ U; k += nq      # paper units: R(2 theta)
        U = layer1([RYl(2 * thetas[k + q]) for q in range(nq)]) @ U; k += nq
    return U
P = 2 * nq * blocks; L = 2 * blocks - 2; gam = np.sqrt(1 / (4 * 1 * (L + 2)))
rng = np.random.default_rng(0); Zm = op(Z, 0, nq)
cases = {"CZ ring, Gaussian start": ("CZ", lambda: rng.normal(0, gam, P)),
         "CZ ring, uniform start": ("CZ", lambda: rng.uniform(0, 2 * np.pi, P)),
         "CNOT ring, Gaussian start": ("CNOT", lambda: rng.normal(0, gam, P))}
masses = {}
for name, (kind, draw) in cases.items():
    ms = []
    for _ in range(6):                       # 6 random draws per case
        U = circuit(draw(), kind)
        ms.append(pauli_weights(U.conj().T @ Zm @ U, nq))   # Heisenberg picture: U^dag Z_1 U
    masses[name] = np.mean(ms, axis=0)
out["gamma2_8q4b"] = 1 / (4 * (L + 2)); out["mean_weight"] = {k: round(float((np.arange(nq + 1) * v).sum()), 2) for k, v in masses.items()}
out["weight1_mass"] = {k: round(float(v[1]), 3) for k, v in masses.items()}
fig, ax = plt.subplots(figsize=(6.4, 3.2)); w = np.arange(nq + 1); bw = 0.27
for (name, m), c, off in zip(masses.items(), (RED, BLUE, GREY), (-bw, 0, bw)):
    ax.bar(w + off, m, width=bw, color=c, label=f"{name} (mean weight {(w*m).sum():.1f})")
ax.set_xlabel(r"Pauli weight (number of qubits the term touches)"); ax.set_ylabel("share of the operator")
ax.set_xticks(w); ax.legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig("figs/b3_operator_weight.pdf"); plt.close(fig)

# CNOT-network spreading of Z on qubit 0 at theta = 0, strongly entangling layers (PennyLane ranges), 10 qubits
def sel_support(n, layers):
    S = {0}; hist = [1]
    for l in reversed(range(layers)):
        r = (l % (n - 1)) + 1
        for i in reversed(range(n)):
            c, t = i, (i + r) % n
            if t in S: S ^= {c}
        hist.append(len(S))
    return hist
out["sel_support_by_layer"] = sel_support(10, 10)
for k, v in out.items(): print(k, v)
