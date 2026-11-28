"""S2b-0: validation of the dense (RY + RX) encoding before any S2b run (claude/s2b-dense-encoding-plan.md, Sec. 3).
Writes results/s2b_validation.txt. The backward-compatibility check (angle encoding reproduces a stored S2 run)
is run separately with --compat because it takes ~60 s.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp

from ansatz import param_shape, n_params, theorem_L
from inits import gamma2, init_params
from qnn import S, load_data, make_model, mse, metrics

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "s2b_validation.txt")
lines, ok_all = [], True


def report(name, ok, detail):
    global ok_all
    ok_all &= bool(ok)
    s = f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}"
    print(s, flush=True)
    lines.append(s)


ap = argparse.ArgumentParser()
ap.add_argument("--compat", action="store_true")
a = ap.parse_args()

if a.compat:
    import s2_train as st
    args = argparse.Namespace(qubits=12, blocks=10, steps=100, batch=16, lr=0.01, eval_every=10)
    recs = st.run(make_model(12, 10), load_data(12), "uniform", "gd", 3, args)
    new = pd.DataFrame(recs).dropna(subset=["test_mse"]).test_mse.values
    old = pd.read_csv(os.path.join(HERE, "..", "results", "s2_train.csv")).query(
        "opt=='gd' and init=='uniform' and seed==3").dropna(subset=["test_mse"]).sort_values("step").test_mse.values
    report("Backward compatibility: angle encoding reproduces stored S2 run (GD/uniform/seed 3)",
           np.max(np.abs(new - old)) < 1e-12, f"max |test MSE diff| {np.max(np.abs(new - old)):.1e}")
    with open(OUT, "a") as fh:
        fh.write("\n".join(lines) + "\n")
    sys.exit(0)

# 1. single-qubit algebra: <Z> after RY(a) RX(b) = cos a cos b
dev1 = qml.device("default.qubit", wires=1)


@qml.qnode(dev1)
def one(a_, b_):
    qml.RY(a_, wires=0)
    qml.RX(b_, wires=0)
    return qml.expval(qml.PauliZ(0))


g = np.linspace(0, np.pi, 13)
A, B = np.meshgrid(g, g)
z = np.asarray(one(A.ravel(), B.ravel()))
report("Single qubit: <Z> after RY(a)RX(b) = cos a cos b (13x13 grid)",
       np.max(np.abs(z - np.cos(A.ravel()) * np.cos(B.ravel()))) < 1e-12,
       f"max diff {np.max(np.abs(z - np.cos(A.ravel()) * np.cos(B.ravel()))):.1e}")

# data shapes
n, blocks = 15, 10
Xtr, ytr, Xte, yte = load_data(n, encoding="dense")
report("Dense data: 30 PCA features, 249 train / 108 test, scaled to [0, pi]",
       Xtr.shape == (249, 30) and Xte.shape == (108, 30) and Xtr.min() >= 0 and Xtr.max() <= np.pi + 1e-12,
       f"train {Xtr.shape}, test {Xte.shape}")
X12 = load_data(12)[0]
same = np.max(np.abs(np.abs(Xtr[:, :12] - X12)))
report("First 12 dense features equal the S2 features (same PCA components)", same < 1e-8,
       f"max diff {same:.1e} (PCA sign conventions identical)")

c = make_model(n, blocks, encoding="dense")
shape = param_shape(n, blocks)
# 2. broadcast vs loop
p = init_params("uniform", shape, np.random.default_rng(0))
bc = np.asarray(c(p, Xte[:6]))
lp = np.array([float(c(p, x)) for x in Xte[:6]])
report("Broadcast over batch equals per-image loop (15 q, dense)", np.max(np.abs(bc - lp)) < 1e-12,
       f"max diff {np.max(np.abs(bc - lp)):.1e}")
# 3. zero-init output = cos(PC1) cos(PC16)
out0 = np.asarray(c(np.zeros(shape), Xte))
pred = np.cos(Xte[:, 0]) * np.cos(Xte[:, n])
report("Zero init outputs cos(x_PC1) * cos(x_PC16) on every test image", np.max(np.abs(out0 - pred)) < 1e-12,
       f"max diff {np.max(np.abs(out0 - pred)):.1e}")
# 4. counts
report("Parameter count 300, L = 18, gamma^2 = 1/80", n_params(n, blocks) == 300 and theorem_L(blocks) == 18
       and abs(gamma2(S, theorem_L(blocks)) - 1 / 80) < 1e-15, f"{n_params(n, blocks)} params")
# 6. timing
pg = pnp.array(init_params("gaussian", shape, np.random.default_rng(1), var=1 / 80), requires_grad=True)
gr = qml.grad(lambda pp: mse(c, pp, Xtr[:16], ytr[:16]))
gr(pg)
t0 = time.perf_counter(); gr(pg); tg = time.perf_counter() - t0
t0 = time.perf_counter(); metrics(c, pg, Xte, yte); te = time.perf_counter() - t0
t0 = time.perf_counter(); metrics(c, pg, Xtr, ytr); ttr = time.perf_counter() - t0
est = 100 * tg + 11 * (te + ttr)
report("Timing at 15 q dense", True, f"{tg:.2f} s per batch-16 gradient, {te:.2f} s test eval, {ttr:.2f} s train eval "
       f"-> ~{est:.0f} s per 100-step run")
lines.append(f"\nOverall: {'ALL PASS' if ok_all else 'SOME CHECKS FAILED'} ({time.strftime('%Y-%m-%d %H:%M')})")
print(lines[-1])
with open(OUT, "w") as fh:
    fh.write("\n".join(lines) + "\n")
