"""MNIST 3 vs 8 for S2d (15 qubits, noiseless) and S3c (5 qubits, device noise). Data file: code/get_mnist.py.

Data : data/mnist_3v8.npz, the standard MNIST split restricted to the digits 3 and 8
       (11,982 training and 1,984 test images, 28 x 28 = 784 pixels). Labels: 3 -> +1, 8 -> -1 (as S2/S2b/S2c).
Prep : pixels / 255, PCA to 2n components fitted on the TRAINING images only, each component min-max scaled to
       [0, pi] using training ranges (test values outside are clipped), exactly as qnn.load_data does for S2/S2b.
       Dense encoding (S2b): qubit q gets RY(PC q+1) then RX(PC n+q+1).
Why PCA: 784 pixels at 2 angles per qubit would need 392 qubits; a laptop simulator handles about 16-18 for
       training, so the 784 pixels must be compressed. explained_variance(k) reports how much variance k PCs keep.
Eval subsets: evaluating all 11,982 + 1,984 images every 10 steps would cost more than the training itself, so
       intermediate evaluations use fixed stratified subsets; the final step is evaluated on the full test set.
"""
import os

import numpy as np
from sklearn.decomposition import PCA

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PATH = os.path.join(ROOT, "data", "mnist_3v8.npz")
CLASSES = (3, 8)


def raw():
    if not os.path.exists(PATH):
        raise FileNotFoundError(f"{PATH} not found: run  python code/get_mnist.py  first")
    d = np.load(PATH)
    to_pm = lambda y: np.where(y == CLASSES[0], 1.0, -1.0)
    return (d["X_train"].astype(float) / 255.0, to_pm(d["y_train"]),
            d["X_test"].astype(float) / 255.0, to_pm(d["y_test"]))


def load(n_qubits, seed=0):
    """(Xtr, ytr, Xte, yte, pca): 2 * n_qubits PCA features per image, scaled to [0, pi]."""
    Xtr, ytr, Xte, yte = raw()
    pca = PCA(n_components=2 * n_qubits, random_state=seed).fit(Xtr)
    Ztr, Zte = pca.transform(Xtr), pca.transform(Xte)
    lo, hi = Ztr.min(0), Ztr.max(0)

    def scale(Z):
        return np.clip((Z - lo) / (hi - lo), 0, 1) * np.pi

    return scale(Ztr), ytr, scale(Zte), yte, pca


def explained_variance(ks=(10, 12, 15, 30, 50, 100)):
    Xtr = raw()[0]
    c = np.cumsum(PCA(n_components=max(ks)).fit(Xtr).explained_variance_ratio_)
    return {k: float(c[k - 1]) for k in ks}


def subset(y, n, seed):
    """Indices of a fixed stratified subset of size n (same class shares as y)."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in (1.0, -1.0):
        pool = np.flatnonzero(y == c)
        idx.append(rng.choice(pool, int(round(n * len(pool) / len(y))), replace=False))
    return np.sort(np.concatenate(idx))
