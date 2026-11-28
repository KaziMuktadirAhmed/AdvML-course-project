"""Download MNIST once and save only the digits 3 and 8 (for S2d).

Usage (from the Project folder, .venv active):
    python code/get_mnist.py

Output: data/mnist_3v8.npz with X_train, y_train, X_test, y_test
        (pixels 0-255 as uint8, 784 per image; labels are the digits 3 and 8).
Uses the standard split: the first 60,000 images are training, the last 10,000 test.
"""
import os
import numpy as np
from sklearn.datasets import fetch_openml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
out = os.path.join(ROOT, "data", "mnist_3v8.npz")
os.makedirs(os.path.dirname(out), exist_ok=True)

print("Loading MNIST from openml.org or the local cache (parsing takes a few minutes)...")
# parser="liac-arff": sklearn's default pandas parser crashes with recent pandas ("expected string ... got 'int'").
# It is slower (a few minutes for 70,000 images) but works with any pandas version.
X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True, parser="liac-arff",
                    data_home=os.path.join(ROOT, "data", "openml_cache"))
X, y = X.astype(np.uint8), y.astype(int)
Xtr, ytr, Xte, yte = X[:60000], y[:60000], X[60000:], y[60000:]
keep_tr, keep_te = np.isin(ytr, [3, 8]), np.isin(yte, [3, 8])
np.savez_compressed(out, X_train=Xtr[keep_tr], y_train=ytr[keep_tr], X_test=Xte[keep_te], y_test=yte[keep_te])

print(f"Saved {out}")
print(f"  train: {keep_tr.sum()} images (3s: {(ytr[keep_tr] == 3).sum()}, 8s: {(ytr[keep_tr] == 8).sum()})")
print(f"  test : {keep_te.sum()} images (3s: {(yte[keep_te] == 3).sum()}, 8s: {(yte[keep_te] == 8).sum()})")
