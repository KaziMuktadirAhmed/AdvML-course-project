"""S3c driver: the QNN classifier under calibrated device noise (Qiskit Aer, FakeManilaV2), MNIST 3 vs 8.

Why: E4b showed the Gaussian advantage under device noise for the Heisenberg VQE. S3c asks the same question for
the classifier. A 15-qubit noisy simulation is out of reach (a density matrix is 4^15 x 16 B = 17 GB, and
parameter-shift needs 2P + 1 circuits per image), so S3c uses the 5-qubit device:
  data   MNIST 3 vs 8, PCA 784 -> 10 (about 49% of the pixel variance), dense encoding on 5 qubits (mnist_data.py)
  model  dense encoding + 4 blocks (CZ ring -> RX -> RY), 40 weights, output <Z_0>, MSE loss (noisy_qnn.py)
  init   Gaussian gamma^2 = 1/(4 S (L+2)) with S = 1, L = 2*4 - 2 = 6 -> 1/32; uniform [0, 2 pi]; zero
  train  {GD, Adam} x {gaussian, uniform, zero} x seeds 0-2 x device noise {off, on}; lr 0.01, 100 steps, batch 16.
         The noise-on and noise-off runs of a (opt, init, seed) share the starting point AND the mini-batches.
  eval   every 10 steps on fixed stratified subsets (500 test, 250 train images), under the run's own noise
         setting; noise-on runs also log the NOISELESS test MSE of the current weights (how good the learned
         weights are once the noise is removed). The final step is also evaluated on the full test set.
Caveat for the talk: at 5 qubits there is no barren plateau from width, so any Gaussian advantage here comes
from noise and depth (as in E4b), not from the Theorem 4.1 scaling in N.

Stages:
  check     Qiskit (noise off) = PennyLane: outputs and MSE gradient on a batch must agree to 1e-10;
            the transpiled circuit's 2-qubit gate count and depth; timing -> run-time estimate
  train     the grid above; resumable per run (a finished run is written to disk at once)
  baseline  logistic regression on the same 10 PCA features; majority class
  report    summary, paired differences, figure (rows: noise off / on; columns: GD / Adam)

Usage (from the Project folder, .venv active; needs qiskit, qiskit-aer, qiskit-ibm-runtime):
  python code/run_s3c.py --quick                    # 3-minute smoke test, writes to results/_scratch/ only
  python code/run_s3c.py                            # full grid, about 5-6 h on the laptop
  python code/run_s3c.py --noise off                # only the fast noiseless half (~40 min)
  python code/run_s3c.py --stages report            # rebuild the summary and figure only
Outputs: results/s3c_{check.txt, train.csv, baselines.csv, summary.csv, paired.csv, log.txt},
         figures/s3c_noisy_classifier.{png,pdf}, figures/slides/slide_s3c.{png,pdf}
"""
import argparse
import csv
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ansatz import param_shape, theorem_L                      # noqa: E402
from inits import gamma2, init_params                           # noqa: E402
from train import make_optimizer                                # noqa: E402
import mnist_data as md                                         # noqa: E402

ROOT = os.path.dirname(HERE)
INITS = ("gaussian", "uniform", "zero")
BACKEND, N, BATCH, LR, EVAL_EVERY, S = "FakeManilaV2", 5, 16, 0.01, 10, 1
FIELDS = ["backend", "qubits", "blocks", "params", "two_qubit_gates", "depth", "init", "opt", "noise", "seed", "lr",
          "batch", "step", "batch_loss", "batch_grad_sq", "train_mse", "train_acc", "test_mse", "test_acc",
          "test_mse_noiseless", "test_acc_noiseless", "test_mse_full", "test_acc_full", "circuit_evals", "wall_s"]


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")


def stage_check(P, log, model, D, blocks):
    import pennylane as qml
    from pennylane import numpy as pnp
    import qnn
    Xtr, ytr, Xte, yte, pca = D["data"]
    lines = [f"S3c check  ({time.strftime('%Y-%m-%d %H:%M')}, {BACKEND}, {N} qubits, {blocks} blocks)",
             f"data: train {Xtr.shape}, test {Xte.shape}; PCA 784 -> {Xtr.shape[1]} keeps "
             f"{pca.explained_variance_ratio_.sum():.3f} of the pixel variance",
             f"transpiled circuit: {model.two_qubit_gates} two-qubit gates, depth {model.depth}, "
             f"{model.P} weights + {2 * N} data angles"]
    c = qnn.make_model(N, blocks, encoding="dense", dev=qml.device("default.qubit", wires=N))
    th = np.random.default_rng(1).uniform(0, 2 * np.pi, param_shape(N, blocks))
    Xb, yb = Xtr[:BATCH], ytr[:BATCH]
    f_err = np.max(np.abs(np.asarray(c(th, Xb)) - model.predict(th.reshape(-1), Xb, "off")))
    g_pl = np.asarray(qml.grad(lambda q: qnn.mse(c, q, Xb, yb))(pnp.array(th, requires_grad=True))).reshape(-1)
    L, g_q = model.loss_and_grad(th.reshape(-1), Xb, yb, "off")
    g_err = np.max(np.abs(g_pl - g_q))
    lines.append(f"Qiskit (noise off) vs PennyLane: output max error {f_err:.1e}, MSE-gradient max error {g_err:.1e}")
    ok = f_err < 1e-10 and g_err < 1e-10
    t = {}
    for noise in ("off", "on"):
        t0 = time.perf_counter()
        model.loss_and_grad(th.reshape(-1), Xb, yb, noise)
        t[noise] = time.perf_counter() - t0
        t0 = time.perf_counter()
        model.metrics(th.reshape(-1), Xte[:200], yte[:200], noise)
        t[noise + "_img"] = (time.perf_counter() - t0) / 200
    n_eval = (D["n_test"] + D["n_train"]) * (D["steps"] // EVAL_EVERY + 1) + 2 * len(Xte)
    run = {nz: D["steps"] * t[nz] + n_eval * t[nz + "_img"] for nz in ("off", "on")}
    run["on"] += D["n_test"] * (D["steps"] // EVAL_EVERY + 1) * t["off_img"]
    n_runs = len(D["opts"]) * len(D["seeds"]) * len(D["inits"])
    total = sum(run[nz] for nz in D["noise"]) * n_runs
    lines.append(f"time per training step (batch {BATCH}, {BATCH * (2 * model.P + 1)} circuits): noise off "
                 f"{t['off']:.2f} s, noise on {t['on']:.2f} s -> per run ~{run['off'] / 60:.1f} / "
                 f"~{run['on'] / 60:.1f} min; this grid ({n_runs} runs per noise setting, noise {D['noise']}) "
                 f"~{total / 3600:.1f} h")
    lines.append("CHECK " + ("PASSED" if ok else "FAILED"))
    for s in lines:
        log(s)
    open(P["check"], "w").write("\n".join(lines) + "\n")
    return ok


def train_run(model, D, init, opt_name, seed, noise, steps, blocks):
    Xtr, ytr, Xte, yte, _ = D["data"]
    it, ie = D["train_idx"], D["test_idx"]
    p = init_params(init, param_shape(N, blocks), np.random.default_rng([seed, INITS.index(init), blocks]),
                    var=gamma2(S, theorem_L(blocks))).reshape(-1)
    batch_rng = np.random.default_rng([seed, 11])          # same batches for every init and noise setting
    opt = make_optimizer(opt_name, LR)
    recs, t0, evals0 = [], time.perf_counter(), model.circuit_evals
    for t in range(steps + 1):
        idx = batch_rng.choice(len(Xtr), BATCH, replace=False)
        rec = {"step": t}
        if t % EVAL_EVERY == 0 or t == steps:
            rec["train_mse"], rec["train_acc"] = model.metrics(p, Xtr[it], ytr[it], noise)
            rec["test_mse"], rec["test_acc"] = model.metrics(p, Xte[ie], yte[ie], noise)
            if noise == "on":
                rec["test_mse_noiseless"], rec["test_acc_noiseless"] = model.metrics(p, Xte[ie], yte[ie], "off")
        if t in (0, steps):
            rec["test_mse_full"], rec["test_acc_full"] = model.metrics(p, Xte, yte, noise)
        if t < steps:
            loss, g = model.loss_and_grad(p, Xtr[idx], ytr[idx], noise)
            rec["batch_loss"], rec["batch_grad_sq"] = loss, float(g @ g)
            p = opt.step(p, g)
        rec["circuit_evals"] = model.circuit_evals - evals0
        rec["wall_s"] = time.perf_counter() - t0
        recs.append(rec)
    return recs


def stage_train(P, log, model, D, steps, blocks):
    done = set()
    if os.path.exists(P["train"]):
        for r in csv.DictReader(open(P["train"])):
            if int(r["step"]) == steps:
                done.add((int(r["blocks"]), r["init"], r["opt"], r["noise"], int(r["seed"])))
    new = not os.path.exists(P["train"])
    fh = open(P["train"], "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        w.writeheader()
    # noise off first (fast), so a complete noiseless reference exists early
    todo = [(nz, o, s, i) for nz in sorted(D["noise"], key=lambda v: v != "off") for o in D["opts"]
            for s in D["seeds"] for i in D["inits"] if (blocks, i, o, nz, s) not in done]
    log(f"train: {len(todo)} runs to do ({len(done)} already on disk)")
    for k, (noise, opt, seed, init) in enumerate(todo, 1):
        t0 = time.perf_counter()
        recs = train_run(model, D, init, opt, seed, noise, steps, blocks)
        meta = {"backend": BACKEND, "qubits": N, "blocks": blocks, "params": model.P,
                "two_qubit_gates": model.two_qubit_gates, "depth": model.depth, "init": init, "opt": opt,
                "noise": noise, "seed": seed, "lr": LR, "batch": BATCH}
        w.writerows({**meta, **r} for r in recs)
        fh.flush()
        extra = (f", noiseless test MSE of the learned weights {recs[-1]['test_mse_noiseless']:.3f}"
                 if noise == "on" else "")
        log(f"[{k:2d}/{len(todo)}] noise {noise:3s} {opt:4s} seed {seed} {init:8s}: full-test acc "
            f"{recs[0]['test_acc_full']:.3f} -> {recs[-1]['test_acc_full']:.3f}, MSE {recs[0]['test_mse_full']:.3f} "
            f"-> {recs[-1]['test_mse_full']:.3f}{extra} ({(time.perf_counter() - t0) / 60:.1f} min)")
    fh.close()


def stage_baseline(P, log, D):
    from sklearn.linear_model import LogisticRegression
    Xtr, ytr, Xte, yte, _ = D["data"]
    lr = LogisticRegression(max_iter=5000).fit(Xtr, ytr)
    out = 2 * lr.predict_proba(Xte)[:, list(lr.classes_).index(1.0)] - 1
    maj = 1.0 if np.mean(ytr == 1) >= 0.5 else -1.0
    rows = [{"model": f"logistic regression, {Xtr.shape[1]} PCA features (QNN input)", "test_acc": lr.score(Xte, yte),
             "test_mse": np.mean((out - yte) ** 2), "train_acc": lr.score(Xtr, ytr)},
            {"model": "majority class", "test_acc": np.mean(yte == maj), "test_mse": 1.0,
             "train_acc": np.mean(ytr == maj)}]
    with open(P["baselines"], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        log(f"baseline {r['model']}: test acc {r['test_acc']:.3f}, test MSE {r['test_mse']:.3f}")


def stage_report(P, log, steps):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not os.path.exists(P["train"]):
        log("report: no training results yet")
        return
    d = pd.read_csv(P["train"])
    rows = []
    for (blocks, noise, opt, init), g in d.groupby(["blocks", "noise", "opt", "init"]):
        fin, start = g[g.step == steps], g[g.step == 0]
        rows.append({"blocks": blocks, "noise": noise, "opt": opt, "init": init, "seeds": fin.seed.nunique(),
                     "test_acc0": start.test_acc_full.mean(), "test_mse0": start.test_mse_full.mean(),
                     "test_acc_mean": fin.test_acc_full.mean(), "test_acc_std": fin.test_acc_full.std(),
                     "test_mse_mean": fin.test_mse_full.mean(), "test_mse_std": fin.test_mse_full.std(),
                     "test_mse_noiseless_of_learned": fin.test_mse_noiseless.mean() if noise == "on" else np.nan,
                     "grad_sq_step0": g[g.step == 0].batch_grad_sq.mean()})
    summ = pd.DataFrame(rows)
    summ.to_csv(P["summary"], index=False)
    pd.set_option("display.width", 250)
    log("\nfinal numbers on the FULL test set (1,984 images), under each run's own noise setting")
    log(summ.round(3).to_string(index=False))
    f = d[d.step == steps].pivot_table(index=["blocks", "noise", "opt", "seed"], columns="init", values="test_mse_full")
    prow = []
    for key in sorted({k[:3] for k in f.index}):
        x = f.loc[key]
        for other in ("uniform", "zero"):
            if "gaussian" in x and other in x:
                diff = (x["gaussian"] - x[other]).dropna()
                prow.append({"blocks": key[0], "noise": key[1], "opt": key[2], "vs": other, "mean_diff": diff.mean(),
                             "std_diff": diff.std(), "gaussian_better": int((diff < 0).sum()), "seeds": len(diff)})
    if prow:
        pr = pd.DataFrame(prow)
        pr.to_csv(P["paired"], index=False)
        log("\npaired final full-test MSE, Gaussian minus other init (negative = Gaussian better)")
        log(pr.round(3).to_string(index=False))

    C = {"gaussian": "#d62728", "uniform": "#1f77b4", "zero": "#2ca02c"}
    plt.rcParams.update({"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 19, "xtick.labelsize": 16,
                         "ytick.labelsize": 16, "legend.fontsize": 16, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.linewidth": 3, "axes.grid": True, "grid.alpha": 0.25})
    blocks = int(d.blocks.max())
    d = d[d.blocks == blocks]
    noises = [nz for nz in ("off", "on") if nz in set(d.noise)]
    opts = [o for o in ("gd", "adam") if o in set(d.opt)]
    fig, axs = plt.subplots(len(noises), len(opts), figsize=(6.25 * len(opts), 4.6 * len(noises)), sharey=True,
                            sharex=True, squeeze=False)
    for r, noise in enumerate(noises):
        for c, opt in enumerate(opts):
            ax = axs[r][c]
            e = d[(d.opt == opt) & (d.noise == noise)].dropna(subset=["test_mse"])
            for init in INITS:
                g = e[e.init == init].groupby("step").test_mse
                if not len(g):
                    continue
                mu, sd = g.mean(), g.std().fillna(0)
                ax.plot(mu.index, mu, marker="o", ms=6, color=C[init], label=init.capitalize())
                ax.fill_between(mu.index, mu - sd, mu + sd, color=C[init], alpha=0.18, lw=0)
            ax.axhline(1.0, ls=":", color="0.4", lw=2)
            ax.set_title(f"{'Gradient descent' if opt == 'gd' else 'Adam'}, device noise {noise}")
            ax.set_xlim(0, steps)
            if r == len(noises) - 1:
                ax.set_xlabel("Training step")
            if c == 0:
                ax.set_ylabel("Test MSE")
    axs[0][0].text(0.98 * steps, 1.02, "chance level", ha="right", va="bottom", fontsize=14, color="0.35")
    axs[0][-1].legend(loc="lower left")
    fig.suptitle(f"QNN classifier, MNIST 3 vs 8, {N} qubits, {blocks} blocks, {BACKEND} noise model",
                 fontsize=19, y=1.01)
    fig.tight_layout()
    for path in (P["fig"], P["slide_fig"]):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"figures: {P['fig']}.png, {P['slide_fig']}.png")


def keep_awake():
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["check", "train", "baseline", "report"])
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 2 steps, small evals, scratch outputs")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--opts", nargs="+", default=["gd", "adam"])
    ap.add_argument("--inits", nargs="+", default=list(INITS))
    ap.add_argument("--noise", nargs="+", default=["off", "on"])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--eval-test", type=int, default=500)
    ap.add_argument("--eval-train", type=int, default=250)
    a = ap.parse_args()
    res, fig = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
    steps = a.steps
    if a.quick:
        res = fig = os.path.join(ROOT, "results", "_scratch", "s3c_quick")
        a.seeds, steps, a.eval_test, a.eval_train, a.opts = [0], 2, 100, 50, ["adam"]
    os.makedirs(res, exist_ok=True)
    P = {"check": os.path.join(res, "s3c_check.txt"), "train": os.path.join(res, "s3c_train.csv"),
         "baselines": os.path.join(res, "s3c_baselines.csv"), "summary": os.path.join(res, "s3c_summary.csv"),
         "paired": os.path.join(res, "s3c_paired.csv"), "fig": os.path.join(fig, "s3c_noisy_classifier"),
         "slide_fig": os.path.join(fig, "slides", "slide_s3c")}
    log = Tee(os.path.join(res, "s3c_log.txt"))
    awake = keep_awake()
    log(f"=== run_s3c {'(quick)' if a.quick else ''} [sleep blocked: {awake}] started "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}, stages {a.stages}, blocks {a.blocks}, noise {a.noise}")
    data = md.load(N)
    D = {"data": data, "steps": steps, "n_test": a.eval_test, "n_train": a.eval_train, "noise": a.noise,
         "opts": a.opts, "seeds": a.seeds, "inits": a.inits,
         "test_idx": md.subset(data[3], a.eval_test, seed=1), "train_idx": md.subset(data[1], a.eval_train, seed=2)}
    t0 = time.perf_counter()
    model = None
    if any(s in a.stages for s in ("check", "train")):
        from noisy_qnn import NoisyQNN
        model = NoisyQNN(BACKEND, N, a.blocks)
    if "check" in a.stages and not stage_check(P, log, model, D, a.blocks):
        log("Stopping: sanity check failed (see s3c_check.txt).")
        sys.exit(1)
    if "train" in a.stages:
        stage_train(P, log, model, D, steps, a.blocks)
    if "baseline" in a.stages:
        stage_baseline(P, log, D)
    if "report" in a.stages:
        stage_report(P, log, steps)
    log(f"=== run_s3c finished in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
