"""S2c: QNN classifier on ALL 64 raw pixels with data re-uploading (decision of Nov 21).

Goal: keep every original feature (no PCA) and make the model the VQC alone (no classical layers).

Data : sklearn 8x8 digits, classes 3 vs 8 (labels +1 / -1), the SAME stratified 70/30 split as S2/S2b
       (random_state 0). Pixel values 0..16 are mapped to angles x = pi * pixel / 16. This is a fixed rule:
       nothing is fitted to the data (S2/S2b fitted PCA and min-max ranges on the training set).
Qubits: 16. The image is cut into 16 non-overlapping 2x2 patches; qubit q = 4*pr + pc owns patch (pr, pc).
Model: re-uploading circuit with 2 uploads, 10 blocks in total:
         upload 1: RY(top-left pixel), RX(top-right pixel) on every qubit  -> 2 blocks (CZ ring -> RX -> RY)
         upload 2: RY(bottom-left pixel), RX(bottom-right pixel)          -> 8 blocks
       Why 2 + 8 and not 5 + 5: each CZ-ring block widens the readout's light cone by one qubit on each side.
       Data uploaded with only 5 blocks left can reach Z_0 from qubits 0 +- 5 only, so the second-half pixels of
       qubits 6..10 would never affect the output (the sanity check in run_s2c.py caught this). 8 blocks after
       the last upload cover the whole 16-qubit ring (ring distance <= 8).
       output = <Z_0>, prediction = sign(<Z_0>), loss = MSE to the +-1 labels. 320 trainable angles, nothing else.
Init : same as S2/S2b: observable Z_0 -> S = 1, theorem L = 2*10 - 2 = 18 -> gamma^2 = 1/80.
       Caveat: Theorem 4.1 assumes the data enters only through the input state; here data also enters
       between blocks, so this run is an empirical extension of the theorem, not a direct test.
Head start: qubit 0 owns the top-left patch, which is (almost) blank for every digit. Near theta = 0 the output
       therefore carries no class information, so every initialization starts at chance accuracy.
Feature order in X (64 columns): [upload1 RY (16) | upload1 RX (16) | upload2 RY (16) | upload2 RX (16)],
       column k*16 + q belongs to qubit q.
"""
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from ansatz import apply_blocks, make_device

CLASSES = (3, 8)
S = 1
N_QUBITS = 16
UPLOADS = 2
SPLIT = (2, 8)            # blocks after upload 1, after upload 2 (sum = 10)
N_FEATURES = 64


def patch_pixel_order():
    """Flat pixel index (row*8 + col) for each of the 64 feature columns, in the order described above."""
    cols = []
    for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):          # TL -> RY1, TR -> RX1, BL -> RY2, BR -> RX2
        for q in range(N_QUBITS):
            pr, pc = divmod(q, 4)
            cols.append((2 * pr + dr) * 8 + (2 * pc + dc))
    assert sorted(cols) == list(range(64))
    return np.array(cols)


def load_data(seed=0):
    X, y = load_digits(return_X_y=True)
    m = np.isin(y, CLASSES)
    X, y = X[m], np.where(y[m] == CLASSES[0], 1.0, -1.0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    order = patch_pixel_order()
    to_angle = lambda P: np.pi * P[:, order] / 16.0
    return to_angle(Xtr), ytr, to_angle(Xte), yte


def make_model(blocks=10, angle_scale=2.0, dev=None, n=N_QUBITS):
    """circuit(params, X) -> <Z_0> for every row of X; params shape (blocks, 2, n)."""
    split = SPLIT if blocks == sum(SPLIT) else (blocks // 2, blocks - blocks // 2)
    starts = np.cumsum((0,) + split)
    dev = dev if dev is not None else make_device(n)
    diff = "adjoint" if dev.name.startswith("lightning") else "backprop"

    @qml.qnode(dev, diff_method=diff)
    def circuit(params, X):
        for u in range(UPLOADS):
            for q in range(n):
                qml.RY(X[..., (2 * u) * n + q], wires=q)       # data: not trainable
                qml.RX(X[..., (2 * u + 1) * n + q], wires=q)
            apply_blocks(params[starts[u]:starts[u + 1]], n, split[u], angle_scale)
        return qml.expval(qml.PauliZ(0))

    return circuit


def mse(circuit, params, X, y):
    return pnp.mean((circuit(params, X) - y) ** 2)


def metrics(circuit, params, X, y):
    out = np.asarray(circuit(np.asarray(params), X), dtype=float)
    return float(np.mean((out - y) ** 2)), float(np.mean(np.sign(out) == y))
