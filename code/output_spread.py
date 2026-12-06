"""Output spread at initialization for the S2d classifier (paper figure, Dec 5).

What : the untrained circuit output f(x) = <Z_0> for every MNIST 3-vs-8 TEST image (1,984), under Gaussian,
       uniform and zero initialization. Same model as S2d (run_s2d.py): 15 qubits, dense encoding
       (RY(PC q+1) then RX(PC n+q+1) on qubit q), 10 blocks of [CZ ring -> RX -> RY], paper angle convention
       (angle_scale = 2), Gaussian variance gamma^2 = 1/(4 S (L+2)) = 1/80 (S = 1, L = 18).
Draws: 12 per random initialization, from the SAME RNG streams as the S2d gradient-at-initialization stage
       (np.random.default_rng([N, BLOCKS, init_index, 7])), so these are the first 12 of its 100 draws.
Sim  : batched numpy statevector in complex64. The encoding is a product state, the CZ ring is one diagonal, and
       RX then RY on two neighbouring qubits is one 4x4 gate. About 13x faster than calling PennyLane per image.
       Every run first checks it against the PennyLane model (qnn.make_model) on 8 test images per init and
       stops if they differ by more than 1e-5 (expected ~1e-7, the complex64 rounding).
Time : about 30-60 s per draw on a laptop, so 5-15 min for all 25 draws (12 Gaussian, 12 uniform, 1 zero).
Out  : results/output_spread_raw.npz, results/output_spread_summary.csv, results/output_spread_log.txt
Usage (from the Project folder, .venv active):
       python code/output_spread.py --check    (PennyLane agreement only, ~10 s)
       python code/output_spread.py            (full run, then: python code/plot_output_spread.py)
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mnist_data as md                      # noqa: E402
from ansatz import param_shape, theorem_L    # noqa: E402
from inits import gamma2, init_params        # noqa: E402

ROOT = os.path.dirname(HERE)
N, BLOCKS, S, ANGLE_SCALE = 15, 10, 1, 2.0
INITS = ("gaussian", "uniform", "zero")      # same order as run_s2d.INITS (sets the RNG stream)
DRAWS = 12
CHUNK = 128


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rx(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def cz_ring_diag(n):
    bits = (np.arange(2 ** n)[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1   # wire 0 = most significant
    par = sum(bits[:, q] * bits[:, (q + 1) % n] for q in range(n))
    return np.where(par % 2 == 0, 1.0, -1.0)


DIAG = cz_ring_diag(N)
Z0 = np.where(np.arange(2 ** N) >> (N - 1) & 1, -1.0, 1.0)


def encode(X):
    """Product state RX(b_q) RY(a_q)|0> on every qubit -> (B, 2^N)."""
    a, b = X[:, :N], X[:, N:]
    ca, sa, cb, sb = np.cos(a / 2), np.sin(a / 2), np.cos(b / 2), np.sin(b / 2)
    v0 = cb * ca - 1j * sb * sa          # RX(b) @ [ca, sa]
    v1 = -1j * sb * ca + cb * sa
    psi = np.stack([v0[:, 0], v1[:, 0]], 1)
    for q in range(1, N):
        psi = (psi[:, :, None] * np.stack([v0[:, q], v1[:, q]], 1)[:, None, :]).reshape(len(X), -1)
    return psi


def gates(theta):
    """Per block: list of (first qubit, matrix, size). RY(2 phi) RX(2 chi) per qubit, fused in neighbouring pairs."""
    out = []
    for b in range(BLOCKS):
        U = [ry(ANGLE_SCALE * theta[b, 1, q]) @ rx(ANGLE_SCALE * theta[b, 0, q]) for q in range(N)]
        g = [(q, np.kron(U[q], U[q + 1]).astype(np.complex64), 4) for q in range(0, N - 1, 2)]
        if N % 2:
            g.append((N - 1, U[N - 1].astype(np.complex64), 2))
        out.append(g)
    return out


def outputs(theta, X):
    """<Z_0> for every row of X (angles, shape (B, 2N))."""
    out = np.empty(len(X))
    G, D = gates(theta), DIAG.astype(np.float32)
    for i in range(0, len(X), CHUNK):
        psi = encode(X[i:i + CHUNK]).astype(np.complex64)
        B = len(psi)
        for b in range(BLOCKS):
            psi *= D                                          # CZ ring
            for q, M, k in G[b]:                              # RX then RY, two qubits at a time
                psi = np.matmul(M, psi.reshape(B * 2 ** q, k, -1)).reshape(B, -1)
        out[i:i + B] = (np.abs(psi) ** 2).astype(np.float64) @ Z0
    return out


def draws(init):
    rng = np.random.default_rng([N, BLOCKS, INITS.index(init), 7])
    var = gamma2(S, theorem_L(BLOCKS))
    k = 1 if init == "zero" else DRAWS
    return [init_params(init, param_shape(N, BLOCKS), rng, var=var) for _ in range(k)]


def check(Xte, log):
    import qnn
    circuit = qnn.make_model(N, BLOCKS, encoding="dense")
    worst = 0.0
    for init in INITS:
        th = draws(init)[0]
        ref = np.asarray(qnn.predict(circuit, th, Xte[:8]))
        err = np.max(np.abs(outputs(th, Xte[:8]) - ref))
        worst = max(worst, err)
        log(f"check {init:8s}: max |numpy - PennyLane| over 8 test images = {err:.1e}")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    logf = open(os.path.join(ROOT, "results", "output_spread_log.txt"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    Xtr, ytr, Xte, yte, _ = md.load(N)
    log(f"\noutput_spread ({time.strftime('%Y-%m-%d %H:%M')}): {len(Xte)} test images, {N} qubits, {BLOCKS} blocks, "
        f"gamma^2 = {gamma2(S, theorem_L(BLOCKS)):.5f}")
    worst = check(Xte, log)
    if worst > 1e-5:
        raise SystemExit("numpy simulator disagrees with PennyLane")
    if args.check:
        return
    raw, rows = {}, []
    for init in INITS:
        fs = []
        for d, th in enumerate(draws(init)):
            t0 = time.time()
            f = outputs(th, Xte)
            fs.append(f)
            log(f"{init:8s} draw {d:2d}: std {f.std():.4f}, mean|f| {np.abs(f).mean():.4f}, "
                f"acc(sign) {np.mean(np.sign(f) == yte):.3f}, test MSE {np.mean((f - yte) ** 2):.4f}  [{time.time() - t0:.0f} s]")
        fs = np.array(fs)
        raw[init] = fs
        sd = fs.std(1)
        rows.append({"init": init, "draws": len(fs), "std_mean": sd.mean(), "std_min": sd.min(), "std_max": sd.max(),
                     "var_mean": (sd ** 2).mean(), "abs_mean": np.abs(fs).mean(1).mean(),
                     "acc_mean": np.mean(np.sign(fs) == yte, 1).mean(),
                     "mse_mean": np.mean((fs - yte) ** 2, 1).mean()})
    np.savez_compressed(os.path.join(ROOT, "results", "output_spread_raw.npz"), y_test=yte, **raw)
    with open(os.path.join(ROOT, "results", "output_spread_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    g, u = rows[0], rows[1]
    log(f"std ratio Gaussian/uniform = {g['std_mean'] / u['std_mean']:.1f}x, "
        f"variance ratio = {g['var_mean'] / u['var_mean']:.0f}x")


if __name__ == "__main__":
    main()
