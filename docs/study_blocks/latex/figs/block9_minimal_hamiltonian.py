import numpy as np

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
PAULI = {"I": I, "X": X, "Y": Y, "Z": Z}

def pauli_string(s):                  # "XXI" -> X kron X kron I
    M = np.array([[1]])
    for ch in s:
        M = np.kron(M, PAULI[ch])
    return M

def heisenberg(n):                    # the Hamiltonian as data: (coefficient, string)
    terms = []
    for i in range(n - 1):
        for p in "XYZ":
            s = ["I"] * n
            s[i] = s[i + 1] = p
            terms.append((1.0, "".join(s)))
    return terms

def to_matrix(terms):                 # dense 2^n x 2^n matrix
    return sum(c * pauli_string(s) for c, s in terms)

def energy(H, psi):                   # <psi|H|psi>
    return (psi.conj() @ H @ psi).real

n = 4
terms = heisenberg(n)
H = to_matrix(terms)
print(len(terms), terms[:3])
print(H.shape, np.allclose(H, H.conj().T))      # Hermitian?

zeros = np.zeros(2**n); zeros[0b0000] = 1       # |0000>
neel = np.zeros(2**n); neel[0b0101] = 1         # |0101>
print(energy(H, zeros), energy(H, neel))

E, V = np.linalg.eigh(H)                        # all energies, ascending
print(np.round(E[:3], 4), round(energy(H, V[:, 0]), 4))
