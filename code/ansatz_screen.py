"""Ansatz screen for the MNIST 3 vs 8 classifier (which circuit architecture works best?).

Everything is held fixed except the circuit: MNIST 3 vs 8, PCA to 2n features fitted on training images, scaled
to [0, pi] (mnist_data.py), MSE loss on +-1 labels, Adam lr 0.01, batch 16, paired mini-batches per seed,
Gaussian init with the paper's rule (S = 1 for single-qubit Z readouts), paper angle convention for trained angles.

Candidates (n qubits, B blocks):
  paper        dense encoding once (RY x_q, RX x_{n+q}) -> B x (CZ ring -> RX -> RY) -> <Z_0>      [S2d model]
  paper_mean   same circuit, readout = mean over q of <Z_q> (uses every qubit, no classical weights)
  reupload     dense encoding before EVERY block (Perez-Salinas et al. 2020) -> <Z_0>
  reupload_scaled  re-uploading with each upload scaled by 1/B, so the total data angle near theta = 0 equals x
               (plain re-uploading adds up to B*x: very high input frequencies, see the screen results)
  reupload_scaled_mean  scaled re-uploading + mean readout
  strong       dense encoding once -> B x StronglyEntanglingLayers-style block (Rot(3 angles) per qubit,
               CNOT ring with range r = 1 + layer mod (n-1)) -> <Z_0>   (1.5x the parameters per block)
  product      no entangling gates at all: dense encoding -> B x (RX -> RY) -> mean <Z_q>
               (control: Bowles, Ahmed & Schuld 2024 found entanglement often does not help)

Measured per candidate: E||grad||^2 at init (Gaussian vs uniform, 20 draws) and training curves (3 seeds).
Output: results/ansatz_screen_{grad,train}.csv. Resumable per (candidate, seed).
Usage: python code/ansatz_screen.py --qubits 10 --blocks 10 --steps 200 [--cands paper reupload ...]
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from inits import gamma2, init_params          # noqa: E402
from train import make_optimizer               # noqa: E402
import mnist_data as md                        # noqa: E402

ROOT = os.path.dirname(HERE)
CANDS = ("paper", "paper_mean", "reupload", "reupload_scaled", "reupload_scaled_mean", "strong", "product")


def shape(cand, n, B):
    return (B, 3, n) if cand == "strong" else (B, 2, n)


def make(cand, n, B):
    dev = qml.device("lightning.qubit", wires=n)

    k = B if cand.startswith("reupload_scaled") else 1     # scaled re-uploading: x / B at each of the B uploads,

    def encode(X):                                           # so near theta = 0 the total angle is x, as in "paper"
        for q in range(n):
            qml.RY(X[..., q] / k, wires=q)
            qml.RX(X[..., n + q] / k, wires=q)

    @qml.qnode(dev, diff_method="adjoint")
    def circuit(p, X):
        encode(X)
        for b in range(B):
            if cand.startswith("reupload") and b > 0:
                encode(X)
            if cand == "strong":
                for q in range(n):
                    qml.Rot(2 * p[b, 0, q], 2 * p[b, 1, q], 2 * p[b, 2, q], wires=q)
                r = 1 + b % (n - 1)
                for q in range(n):
                    qml.CNOT(wires=[q, (q + r) % n])
                continue
            if cand != "product":
                for q in range(n):
                    qml.CZ(wires=[q, (q + 1) % n])
            for q in range(n):
                qml.RX(2 * p[b, 0, q], wires=q)
            for q in range(n):
                qml.RY(2 * p[b, 1, q], wires=q)
        if cand.endswith("_mean") or cand == "product":
            return [qml.expval(qml.PauliZ(q)) for q in range(n)]
        return qml.expval(qml.PauliZ(0))

    mean_out = cand.endswith("_mean") or cand == "product"

    def f(p, X):
        out = circuit(p, X)
        if mean_out:
            return sum(out) / n
        return out

    return f


def mse(f, p, X, y):
    return pnp.mean((f(p, X) - y) ** 2)


def metrics(f, p, X, y, chunk=512):
    out = np.concatenate([np.asarray(f(np.asarray(p), X[i:i + chunk]), dtype=float) for i in range(0, len(X), chunk)])
    return float(np.mean((out - y) ** 2)), float(np.mean(np.sign(out) == y))


def grad(f, p, X, y):
    return np.asarray(qml.grad(lambda q: mse(f, q, X, y))(pnp.array(p, requires_grad=True)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubits", type=int, default=10)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--cands", nargs="+", default=list(CANDS))
    ap.add_argument("--init", default="gaussian")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--grad-draws", type=int, default=20)
    ap.add_argument("--max-seconds", type=float, default=1e9)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t_start = time.perf_counter()
    n, B = a.qubits, a.blocks
    Xtr, ytr, Xte, yte, _ = md.load(n)
    ie, it = md.subset(yte, 500, seed=1), md.subset(ytr, 250, seed=2)
    var = gamma2(1, 2 * B - 2)
    res = os.path.join(ROOT, "results")
    G, T = os.path.join(res, f"ansatz_screen{a.tag}_grad.csv"), os.path.join(res, f"ansatz_screen{a.tag}_train.csv")

    gdone = set()
    if os.path.exists(G):
        gdone = {(r["cand"], int(r["qubits"])) for r in csv.DictReader(open(G))}
    tdone = set()
    if os.path.exists(T):
        tdone = {(r["cand"], int(r["qubits"]), r["init"], int(r["seed"])) for r in csv.DictReader(open(T))
                 if int(r["step"]) == a.steps}
    gnew, tnew = not os.path.exists(G), not os.path.exists(T)
    gf, tf = open(G, "a", newline=""), open(T, "a", newline="")
    gw = csv.DictWriter(gf, fieldnames=["cand", "qubits", "blocks", "params", "init", "draw", "sq_norm"])
    tw = csv.DictWriter(tf, fieldnames=["cand", "qubits", "blocks", "params", "init", "opt", "lr", "seed", "step",
                                        "batch_grad_sq", "test_mse", "test_acc", "train_mse", "train_acc",
                                        "test_mse_full", "test_acc_full", "wall_s"])
    if gnew:
        gw.writeheader()
    if tnew:
        tw.writeheader()

    for cand in a.cands:
        f = make(cand, n, B)
        shp = shape(cand, n, B)
        P = int(np.prod(shp))
        if (cand, n) not in gdone:
            for init in ("gaussian", "uniform"):
                rng = np.random.default_rng([n, B, 7, ("gaussian", "uniform").index(init)])
                vals = []
                for d in range(a.grad_draws):
                    p = init_params(init, shp, rng, var=var)
                    idx = rng.choice(len(Xtr), 16, replace=False)
                    vals.append(float(np.sum(grad(f, p, Xtr[idx], ytr[idx]) ** 2)))
                    gw.writerow({"cand": cand, "qubits": n, "blocks": B, "params": P, "init": init, "draw": d,
                                 "sq_norm": vals[-1]})
                gf.flush()
                print(f"{cand:14s} {init:8s} E||grad||^2 = {np.mean(vals):.3e}", flush=True)
        for seed in a.seeds:
            if (cand, n, a.init, seed) in tdone:
                continue
            if time.perf_counter() - t_start > a.max_seconds:
                print("time budget used; re-run to resume", flush=True)
                return
            p = init_params(a.init, shp, np.random.default_rng([seed, 0]), var=var)
            brng = np.random.default_rng([seed, 11])
            opt = make_optimizer("adam", a.lr)
            recs, t0 = [], time.perf_counter()
            for t in range(a.steps + 1):
                idx = brng.choice(len(Xtr), 16, replace=False)
                rec = {"step": t}
                if t % 20 == 0:
                    rec["test_mse"], rec["test_acc"] = metrics(f, p, Xte[ie], yte[ie])
                    rec["train_mse"], rec["train_acc"] = metrics(f, p, Xtr[it], ytr[it])
                if t == a.steps:
                    rec["test_mse_full"], rec["test_acc_full"] = metrics(f, p, Xte, yte)
                if t < a.steps:
                    g = grad(f, p, Xtr[idx], ytr[idx])
                    rec["batch_grad_sq"] = float(np.sum(g ** 2))
                    p = opt.step(p, g)
                rec["wall_s"] = time.perf_counter() - t0
                recs.append(rec)
            tw.writerows({"cand": cand, "qubits": n, "blocks": B, "params": P, "init": a.init, "opt": "adam",
                          "lr": a.lr, "seed": seed, **r} for r in recs)
            tf.flush()
            print(f"{cand:14s} seed {seed}: full-test acc {recs[-1]['test_acc_full']:.3f}, "
                  f"MSE {recs[-1]['test_mse_full']:.3f}  ({recs[-1]['wall_s']:.0f} s)", flush=True)
    print("screen done", flush=True)


if __name__ == "__main__":
    main()
