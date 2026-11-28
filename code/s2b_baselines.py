"""S2b-1: classical baselines and the encoding diagnostic (claude/s2b-dense-encoding-plan.md, Sec. 3).
- Logistic regression on the SAME scaled PCA features the QNNs see: 12 features (S2) vs 30 features (S2b).
  MSE is computed on 2 p - 1 (in [-1, 1]) so it is comparable to the QNN's <Z_0> output.
- Fixed rules equal to the untrained (zero-init) QNNs: cos(x_PC1) (S2) and cos(x_PC1) cos(x_PC16) (S2b).
- Blind-spot diagnostic: fraction of training values with |cos a| < 0.2 in the RY slots (RX feature nearly hidden).
Writes results/s2b_baselines.csv.
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from qnn import load_data

HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for name, (Xtr, ytr, Xte, yte) in (("12 features (S2 input)", load_data(12)),
                                   ("30 features (S2b input)", load_data(15, encoding="dense"))):
    lr = LogisticRegression(max_iter=10000).fit(Xtr, ytr)
    out = 2 * lr.predict_proba(Xte)[:, list(lr.classes_).index(1.0)] - 1
    rows.append({"model": f"logistic regression, {name}", "test_acc": np.mean(np.sign(out) == yte),
                 "test_mse": np.mean((out - yte) ** 2), "train_acc": lr.score(Xtr, ytr)})
Xtr, ytr, Xte, yte = load_data(15, encoding="dense")
for name, f in (("rule cos(x_PC1) = untrained S2 QNN", lambda X: np.cos(X[:, 0])),
                ("rule cos(x_PC1) cos(x_PC16) = untrained S2b QNN", lambda X: np.cos(X[:, 0]) * np.cos(X[:, 15]))):
    out = f(Xte)
    rows.append({"model": name, "test_acc": np.mean(np.sign(out) == yte), "test_mse": np.mean((out - yte) ** 2),
                 "train_acc": np.mean(np.sign(f(Xtr)) == ytr)})
df = pd.DataFrame(rows)
blind = np.mean(np.abs(np.cos(Xtr[:, :15])) < 0.2, axis=0)
df.to_csv(os.path.join(HERE, "..", "results", "s2b_baselines.csv"), index=False)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
print("\nBlind spot: fraction of training images with |cos(RY angle)| < 0.2 (RX feature nearly hidden), per qubit:")
print("  " + " ".join(f"{v:.2f}" for v in blind), f"| mean {blind.mean():.2f}")
with open(os.path.join(HERE, "..", "results", "s2b_baselines.csv"), "a") as fh:
    fh.write(f"# blind-spot fraction per qubit (|cos a|<0.2): {' '.join(f'{v:.3f}' for v in blind)}; mean {blind.mean():.3f}\n")
