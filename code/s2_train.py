"""S2 training: QNN classifier (digits 3 vs 8) at N = 12 qubits, 10 blocks (240 params).

Grid: init {gaussian 1/80, uniform, zero} x seeds 0-4, optimizer Adam (plan) and optionally GD, lr 0.01, 100 steps,
mini-batch 16. Pairing: within a seed, all inits see the SAME mini-batch sequence, so the comparison is paired.
Logged every step: exact batch-gradient squared norm. Every 10 steps: full train and test MSE / accuracy.
Output: results/s2_train.csv (one row per logged step); resumable per run (a run is written when it completes).

Usage: python s2_train.py [--opts adam gd] [--max-seconds 160]
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from ansatz import param_shape, theorem_L
from inits import gamma2, init_params
from qnn import S, load_data, make_model, metrics, mse
from train import make_optimizer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "s2_train.csv")
CKPT = os.path.join(HERE, "..", "results", "s2b_ckpt")
INITS = ("gaussian", "uniform", "zero")
FIELDS = ["qubits", "blocks", "init", "opt", "lr", "seed", "batch", "step", "batch_grad_sq", "train_mse", "train_acc",
          "test_mse", "test_acc", "wall_s"]


def run(circuit, data, init, opt_name, seed, a, deadline=None, ckpt=None):
    """One training run. With ckpt + deadline (S2b), the run is checkpointed at step level (parameters, optimizer
    state, mini-batch RNG state, records) and resumed exactly; returns None if it stopped at the deadline."""
    Xtr, ytr, Xte, yte = data
    n, blocks = a.qubits, a.blocks
    p = init_params(init, param_shape(n, blocks), np.random.default_rng([seed, INITS.index(init)]),
                    var=gamma2(S, theorem_L(blocks)))
    batch_rng = np.random.default_rng([seed, 11])       # same batches for every init
    opt = make_optimizer(opt_name, a.lr)
    recs, wall0, t_first = [], 0.0, 0
    if ckpt is not None and os.path.exists(ckpt):
        st = json.load(open(ckpt))
        p, recs, wall0, t_first = np.array(st["p"]), st["recs"], st["wall"], len(st["recs"])
        batch_rng.bit_generator.state = st["rng"]
        if st.get("adam_t", 0) > 0:
            opt.m, opt.v, opt.t = np.array(st["adam_m"]), np.array(st["adam_v"]), st["adam_t"]
    t0 = time.perf_counter()
    for t in range(t_first, a.steps + 1):
        if deadline is not None and time.perf_counter() > deadline:
            st = {"p": p.tolist(), "recs": recs, "wall": wall0 + time.perf_counter() - t0,
                  "rng": batch_rng.bit_generator.state}
            if getattr(opt, "t", 0) > 0:
                st.update(adam_m=opt.m.tolist(), adam_v=opt.v.tolist(), adam_t=opt.t)
            json.dump(st, open(ckpt, "w"))
            return None
        idx = batch_rng.choice(len(Xtr), a.batch, replace=False)
        rec = {"step": t}
        if t % a.eval_every == 0 or t == a.steps:
            rec["train_mse"], rec["train_acc"] = metrics(circuit, p, Xtr, ytr)
            rec["test_mse"], rec["test_acc"] = metrics(circuit, p, Xte, yte)
        if t < a.steps:
            Xb, yb = Xtr[idx], ytr[idx]
            g = np.asarray(qml.grad(lambda pp: mse(circuit, pp, Xb, yb))(pnp.array(p, requires_grad=True)))
            rec["batch_grad_sq"] = float(np.sum(g ** 2))
            p = opt.step(p, g)
        rec["wall_s"] = wall0 + time.perf_counter() - t0
        recs.append(rec)
    if ckpt is not None and os.path.exists(ckpt):
        os.replace(ckpt, ckpt + ".done")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubits", type=int, default=12)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--opts", nargs="+", default=["adam"])
    ap.add_argument("--max-seconds", type=float, default=1e9)
    ap.add_argument("--encoding", choices=["angle", "dense"], default="angle",
                    help="angle = S2 (1 feature/qubit); dense = S2b (RY + RX, 2 features/qubit, separate output files)")
    ap.add_argument("--tag", default="", help="output-file suffix for parallel processes (dense runs)")
    a = ap.parse_args()
    global OUT
    if a.encoding == "dense":
        OUT = os.path.join(HERE, "..", "results", f"s2b_train{a.tag}.csv")
    t_start = time.perf_counter()

    done = set()
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT)):
            if int(r["step"]) == a.steps and int(r["qubits"]) == a.qubits:
                done.add((r["init"], r["opt"], int(r["seed"])))
    new = not os.path.exists(OUT)
    fh = open(OUT, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        w.writeheader()

    data = load_data(a.qubits, encoding=a.encoding)
    circuit = make_model(a.qubits, a.blocks, encoding=a.encoding)
    last = 0.0
    for opt_name in a.opts:
        for seed in a.seeds:
            for init in INITS:
                if (init, opt_name, seed) in done:
                    continue
                if a.encoding == "angle" and time.perf_counter() - t_start + 1.2 * last > a.max_seconds:
                    print("Stopping before the time limit; re-run to resume.", flush=True)
                    return
                if a.encoding == "dense" and time.perf_counter() - t_start > a.max_seconds:
                    print("Time budget used; re-run to resume.", flush=True)
                    return
                t0 = time.perf_counter()
                if a.encoding == "dense":    # S2b runs (~170 s) exceed one shell call: checkpoint at step level
                    os.makedirs(CKPT, exist_ok=True)
                    ck = os.path.join(CKPT, f"{a.encoding}_{a.qubits}q_{opt_name}_{init}_s{seed}.json")
                    recs = run(circuit, data, init, opt_name, seed, a, deadline=t_start + a.max_seconds, ckpt=ck)
                    if recs is None:
                        print(f"checkpoint {opt_name} {init} seed {seed}; re-run to resume.", flush=True)
                        fh.close()
                        return
                else:
                    recs = run(circuit, data, init, opt_name, seed, a)
                w.writerows({"qubits": a.qubits, "blocks": a.blocks, "init": init, "opt": opt_name, "lr": a.lr,
                             "seed": seed, "batch": a.batch, **r} for r in recs)
                fh.flush()
                last = time.perf_counter() - t0
                print(f"{opt_name:4s} seed {seed} {init:8s}: test acc {recs[0]['test_acc']:.3f} -> "
                      f"{recs[-1]['test_acc']:.3f}, test MSE {recs[0]['test_mse']:.3f} -> {recs[-1]['test_mse']:.3f} "
                      f"({last:.0f} s)", flush=True)
    fh.close()
    print("S2 training done.")


if __name__ == "__main__":
    main()
