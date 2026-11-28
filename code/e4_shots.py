"""E4: measurement (shot) cost of training, the hardware axis (plan Sec. 5, E4).

Heisenberg VQE trained with GD (lr 0.01) on FINITE-SHOT parameter-shift gradients, as on real hardware without
device noise. H = sum XX + YY + ZZ is measured in three bases (all-X, all-Y, all-Z), so one energy estimate costs
3 circuit executions x S shots. One gradient = 2P shifted energies (paper Eq. 2), plus 1 energy for monitoring:
3 (2P + 1) circuit executions and 3 (2P + 1) S shots per step.
Shots are simulated exactly: the basis-measurement distribution of each circuit is computed (statevector), and a
multinomial sample of S shots is drawn from it. shots = 0 means exact expectations (the noiseless baseline).
Logged per step: exact energy of the current parameters (used for "reached the target"), the shot estimate,
cumulative circuit executions and shots. The target energy is fixed per (N, blocks) via --target-frac (x E0).

Output: results/e4_shots_runs.csv, resumable per run.
Usage: python e4_shots.py [--qubits 8 --blocks 4] [--shots 0 100 1000 10000] [--steps 200] [--max-seconds 160]
"""
import argparse
import csv
import os
import time

import numpy as np
import pennylane as qml

from ansatz import param_shape, theorem_L
from hamiltonians import heisenberg_open_chain, ground_energy
from inits import gamma2, init_params

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "e4_shots_runs.csv")
INITS = ("gaussian", "uniform", "zero")
FIELDS = ["qubits", "blocks", "params", "init", "shots", "seed", "lr", "E0", "target", "step", "energy_exact",
          "energy_est", "grad_sq_est", "circuit_execs", "total_shots", "wall_s"]


def make_probs_fn(n, blocks, angle_scale=2.0):
    dev = qml.device("default.qubit", wires=n)

    def circuit_for(basis):
        @qml.qnode(dev)
        def f(P):                               # P: (batch, blocks, 2, n) -> probs (batch, 2^n)
            for b in range(blocks):
                for q in range(n):
                    qml.CZ(wires=[q, (q + 1) % n])
                for q in range(n):
                    qml.RX(angle_scale * P[:, b, 0, q], wires=q)
                for q in range(n):
                    qml.RY(angle_scale * P[:, b, 1, q], wires=q)
            for q in range(n):                  # rotate the measurement basis
                if basis == "X":
                    qml.Hadamard(wires=q)
                elif basis == "Y":
                    qml.adjoint(qml.S(wires=q)); qml.Hadamard(wires=q)
            return qml.probs(wires=range(n))
        return f

    fns = {B: circuit_for(B) for B in "XYZ"}
    # eigenvalue of sum_i P_i P_{i+1} on each computational-basis outcome (same for all three rotated bases)
    bits = (np.arange(2 ** n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
    s = 1 - 2 * bits
    val = np.sum(s[:, :-1] * s[:, 1:], axis=1).astype(float)
    return fns, val


def energies(fns, val, rows, shots, rng):
    """Exact and shot-estimated energies for each parameter row."""
    ex = np.zeros(len(rows)); est = np.zeros(len(rows))
    for B in "XYZ":
        pr = np.clip(np.asarray(fns[B](rows), dtype=float), 0, None)
        pr /= pr.sum(axis=1, keepdims=True)
        ex += pr @ val
        est += (rng.multinomial(shots, pr) @ val) / shots if shots > 0 else pr @ val
    return ex, est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubits", type=int, default=8)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--shots", type=int, nargs="+", default=[0, 100, 1000, 10000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--inits", nargs="+", default=list(INITS))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--target-frac", type=float, default=0.7)
    ap.add_argument("--max-seconds", type=float, default=1e9)
    a = ap.parse_args()
    t_start = time.perf_counter()

    n, blocks = a.qubits, a.blocks
    shape = param_shape(n, blocks)
    P = int(np.prod(shape))
    E0 = ground_energy(heisenberg_open_chain(n), n)
    target = a.target_frac * E0
    fns, val = make_probs_fn(n, blocks)

    done = set()
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT)):
            if int(r["step"]) == a.steps:
                done.add((int(r["qubits"]), int(r["blocks"]), r["init"], int(r["shots"]), int(r["seed"])))
    new = not os.path.exists(OUT)
    fh = open(OUT, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        w.writeheader()

    eye = np.eye(P).reshape((P,) + shape)
    last = 0.0
    for shots in a.shots:
        for seed in a.seeds:
            for init in a.inits:
                if (n, blocks, init, shots, seed) in done:
                    continue
                if init == "zero" and shots == 0 and seed != a.seeds[0]:
                    continue            # deterministic: exact zero init never moves
                if time.perf_counter() - t_start + 1.2 * last > a.max_seconds:
                    print("Stopping before the time limit; re-run to resume.", flush=True)
                    fh.close()
                    return
                t0 = time.perf_counter()
                p = init_params(init, shape, np.random.default_rng([seed, INITS.index(init), blocks, n]),
                                var=gamma2(2, theorem_L(blocks)))
                rng = np.random.default_rng([seed, INITS.index(init), shots, 5])
                recs, execs, tot = [], 0, 0
                for t in range(a.steps + 1):
                    rows = np.concatenate([p[None], p[None] + np.pi / 4 * eye, p[None] - np.pi / 4 * eye])
                    ex, est = energies(fns, val, rows, shots, rng)
                    g = (est[1:P + 1] - est[P + 1:]).reshape(shape)
                    execs += 3 * (2 * P + 1)
                    tot += 3 * (2 * P + 1) * shots
                    recs.append({"step": t, "energy_exact": ex[0], "energy_est": est[0],
                                 "grad_sq_est": float(np.sum(g ** 2)), "circuit_execs": execs, "total_shots": tot,
                                 "wall_s": time.perf_counter() - t0})
                    if t < a.steps:
                        p = p - a.lr * g
                w.writerows({"qubits": n, "blocks": blocks, "params": P, "init": init, "shots": shots, "seed": seed,
                             "lr": a.lr, "E0": E0, "target": target, **r} for r in recs)
                fh.flush()
                last = time.perf_counter() - t0
                hit = next((r["step"] for r in recs if r["energy_exact"] <= target), None)
                print(f"N={n} blocks={blocks} shots {shots:5d} seed {seed} {init:8s}: E {recs[0]['energy_exact']:7.3f}"
                      f" -> {recs[-1]['energy_exact']:7.3f} (target {target:.2f}: "
                      f"{'step ' + str(hit) if hit is not None else 'not reached'})  [{last:.0f} s]", flush=True)
    fh.close()
    print("E4 done.")


if __name__ == "__main__":
    main()
