"""S2d driver: the S2b classifier (15 qubits, 30 PCA features, dense encoding, 10 blocks) on MNIST 3 vs 8.

Same model, initializations, optimizers, learning rate, batch size and pairing as S2b; only the data changes:
MNIST 3 vs 8 (11,982 training / 1,984 test images, 784 pixels) instead of sklearn's 8x8 digits. PCA 784 -> 30
(fitted on the training images only) keeps about 73% of the pixel variance. Data prep: code/mnist_data.py.

Stages (run in order; every stage is resumable, so re-running the same command continues where it stopped):
  check     data shapes and PCA variance; zero-init output = cos(x_PC1) cos(x_PC16) exactly; every feature
            reaches the output; gradients finite; untrained test accuracy; timing -> run-time estimate
  gradinit  gradient at initialization: 100 draws Gaussian / uniform, 10 draws zero, batch of 16 training images
  train     5 seeds x {Gaussian, uniform, zero} x {GD, Adam}; lr 0.01, 100 steps, batch 16 (paired batches)
            evaluation every 10 steps on fixed stratified subsets (500 test, 250 train images);
            the final step is also evaluated on the FULL test set (1,984 images) -> test_mse_full, test_acc_full
  baseline  classical references: logistic regression on the same 30 PCA features and on all 784 raw pixels
  report    summary table (final numbers on the full test set), paired differences, slide figure

Usage (from the Project folder, .venv active):
  python code/run_s2d.py --quick          # 2-minute smoke test, writes to results/_scratch/ only
  python code/run_s2d.py                  # full run (all stages), about 2-2.5 h on the laptop
  python code/run_s2d.py --stages report  # rebuild the summary and figures only
Outputs: results/s2d_{check.txt, gradinit_raw.csv, train.csv, baselines.csv, summary.csv, paired.csv, log.txt},
         figures/s2d_training.{png,pdf}, figures/slides/slide_s2d.{png,pdf}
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
from ansatz import param_shape, theorem_L                      # noqa: E402
from inits import gamma2, init_params                           # noqa: E402
from train import make_optimizer                                # noqa: E402
import mnist_data as md                                         # noqa: E402
import qnn                                                      # noqa: E402

ROOT = os.path.dirname(HERE)
INITS = ("gaussian", "uniform", "zero")
N, BLOCKS, BATCH, LR, EVAL_EVERY, S = 15, 10, 16, 0.01, 10, 1
TRAIN_FIELDS = ["qubits", "blocks", "init", "opt", "lr", "seed", "batch", "step", "batch_grad_sq", "train_mse",
                "train_acc", "test_mse", "test_acc", "test_mse_full", "test_acc_full", "wall_s"]


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")


def metrics(circuit, p, X, y, chunk=256):
    out = np.concatenate([np.asarray(circuit(np.asarray(p), X[i:i + chunk]), dtype=float)
                          for i in range(0, len(X), chunk)])
    return float(np.mean((out - y) ** 2)), float(np.mean(np.sign(out) == y))


def grad_mse(circuit, p, Xb, yb):
    return np.asarray(qml.grad(lambda q: qnn.mse(circuit, q, Xb, yb))(pnp.array(p, requires_grad=True)))


def stage_check(P, log, circuit, D):
    Xtr, ytr, Xte, yte, pca = D["data"]
    lines = [f"S2d check  ({time.strftime('%Y-%m-%d %H:%M')}, PennyLane {qml.__version__}, device {circuit.device.name})",
             f"data: train {Xtr.shape}, test {Xte.shape}, angles in [{Xtr.min():.2f}, {Xtr.max():.2f}], "
             f"class-3 share train {np.mean(ytr == 1):.3f}, test {np.mean(yte == 1):.3f}",
             f"PCA 784 -> {Xtr.shape[1]}: {pca.explained_variance_ratio_.sum():.3f} of the pixel variance kept"]
    ok = Xtr.shape[1] == 2 * N and Xtr.min() >= 0 and Xtr.max() <= np.pi + 1e-9
    z = np.zeros(param_shape(N, BLOCKS))
    err = np.max(np.abs(np.asarray(circuit(z, Xte[:64])) - np.cos(Xte[:64, 0]) * np.cos(Xte[:64, N])))
    lines.append(f"zero-init output = cos(x_PC1) cos(x_PC16): max error {err:.1e}")
    ok &= err < 1e-10
    p = np.random.default_rng(0).uniform(0, 2 * np.pi, param_shape(N, BLOCKS))
    x0 = Xtr[:1].copy()
    base = float(np.asarray(circuit(p, x0))[0])
    dead = []
    for k in range(2 * N):
        x1 = x0.copy()
        x1[0, k] = (x1[0, k] + 1.0) % np.pi
        if abs(float(np.asarray(circuit(p, x1))[0]) - base) < 1e-9:
            dead.append(k)
    lines.append(f"feature reach: {2 * N - len(dead)}/{2 * N} features change the output at random parameters"
                 + (f" (dead: {dead})" if dead else ""))
    ok &= not dead
    var = gamma2(S, theorem_L(BLOCKS))
    for init in INITS:
        pp = init_params(init, param_shape(N, BLOCKS), np.random.default_rng([0, INITS.index(init)]), var=var)
        g = grad_mse(circuit, pp, Xtr[:BATCH], ytr[:BATCH])
        te_mse, te_acc = metrics(circuit, pp, Xte, yte)
        lines.append(f"{init:8s}: |grad|^2 = {np.sum(g ** 2):.3e} (finite: {np.all(np.isfinite(g))}), "
                     f"untrained full-test acc {te_acc:.3f}, test MSE {te_mse:.3f}")
        ok &= bool(np.all(np.isfinite(g)))
    t0 = time.perf_counter()
    grad_mse(circuit, p, Xtr[:BATCH], ytr[:BATCH])
    sec = time.perf_counter() - t0
    t0 = time.perf_counter()
    metrics(circuit, p, Xte[:256], yte[:256])
    fwd = (time.perf_counter() - t0) / 256
    n_eval = (D["n_test"] + D["n_train"]) * (D["steps"] // EVAL_EVERY + 1) + 2 * len(Xte)
    run_s = D["steps"] * sec + n_eval * fwd
    lines.append(f"time per batch-16 gradient {sec:.2f} s, per forward pass {1000 * fwd:.1f} ms/image -> "
                 f"~{run_s / 60:.1f} min per run, ~{30 * run_s / 3600:.1f} h for 30 runs "
                 f"(+ gradinit ~ {sec * 210 / 60:.0f} min)")
    lines.append("CHECK " + ("PASSED" if ok else "FAILED"))
    for s in lines:
        log(s)
    open(P["check"], "w").write("\n".join(lines) + "\n")
    return ok


def stage_gradinit(P, log, circuit, D, draws):
    Xtr, ytr = D["data"][0], D["data"][1]
    done = {}
    if os.path.exists(P["gradinit"]):
        for r in csv.DictReader(open(P["gradinit"])):
            done[r["init"]] = done.get(r["init"], 0) + 1
    new = not os.path.exists(P["gradinit"])
    fh = open(P["gradinit"], "a", newline="")
    w = csv.DictWriter(fh, fieldnames=["qubits", "blocks", "init", "var", "draw", "sq_norm", "sec_per_grad"])
    if new:
        w.writeheader()
    var = gamma2(S, theorem_L(BLOCKS))
    for init in INITS:
        want = max(1, draws // 10) if init == "zero" else draws
        have = done.get(init, 0)
        if have >= want:
            continue
        rng = np.random.default_rng([N, BLOCKS, INITS.index(init), 7])
        vals = []
        for d in range(want):
            p = init_params(init, param_shape(N, BLOCKS), rng, var=var)
            idx = rng.choice(len(Xtr), BATCH, replace=False)
            if d < have:                    # replay the RNG for draws already on disk
                continue
            t0 = time.perf_counter()
            g = grad_mse(circuit, p, Xtr[idx], ytr[idx])
            vals.append(float(np.sum(g ** 2)))
            w.writerow({"qubits": N, "blocks": BLOCKS, "init": init, "var": var if init == "gaussian" else "",
                        "draw": d, "sq_norm": vals[-1], "sec_per_grad": time.perf_counter() - t0})
            fh.flush()
        log(f"gradinit {init:8s}: E||grad||^2 = {np.mean(vals):.4e} over draws {have}-{want - 1}")
    fh.close()


def train_run(circuit, D, init, opt_name, seed, steps):
    """Same loop as s2_train.run (S2/S2b): same init RNG and the same mini-batch sequence for every init."""
    Xtr, ytr, Xte, yte, _ = D["data"]
    it, ie = D["train_idx"], D["test_idx"]
    p = init_params(init, param_shape(N, BLOCKS), np.random.default_rng([seed, INITS.index(init)]),
                    var=gamma2(S, theorem_L(BLOCKS)))
    batch_rng = np.random.default_rng([seed, 11])
    opt = make_optimizer(opt_name, LR)
    recs, t0 = [], time.perf_counter()
    for t in range(steps + 1):
        idx = batch_rng.choice(len(Xtr), BATCH, replace=False)
        rec = {"step": t}
        if t % EVAL_EVERY == 0 or t == steps:
            rec["train_mse"], rec["train_acc"] = metrics(circuit, p, Xtr[it], ytr[it])
            rec["test_mse"], rec["test_acc"] = metrics(circuit, p, Xte[ie], yte[ie])
        if t in (0, steps):
            rec["test_mse_full"], rec["test_acc_full"] = metrics(circuit, p, Xte, yte)
        if t < steps:
            g = grad_mse(circuit, p, Xtr[idx], ytr[idx])
            rec["batch_grad_sq"] = float(np.sum(g ** 2))
            p = opt.step(p, g)
        rec["wall_s"] = time.perf_counter() - t0
        recs.append(rec)
    return recs


def stage_train(P, log, circuit, D, seeds, steps, opts, inits):
    done = set()
    if os.path.exists(P["train"]):
        for r in csv.DictReader(open(P["train"])):
            if int(r["step"]) == steps:
                done.add((r["init"], r["opt"], int(r["seed"])))
    new = not os.path.exists(P["train"])
    fh = open(P["train"], "a", newline="")
    w = csv.DictWriter(fh, fieldnames=TRAIN_FIELDS)
    if new:
        w.writeheader()
    todo = [(o, s, i) for o in opts for s in seeds for i in inits if (i, o, s) not in done]
    log(f"train: {len(todo)} runs to do ({len(done)} already on disk)")
    for k, (opt, seed, init) in enumerate(todo, 1):
        t0 = time.perf_counter()
        recs = train_run(circuit, D, init, opt, seed, steps)
        w.writerows({"qubits": N, "blocks": BLOCKS, "init": init, "opt": opt, "lr": LR, "seed": seed,
                     "batch": BATCH, **r} for r in recs)
        fh.flush()
        log(f"[{k:2d}/{len(todo)}] {opt:4s} seed {seed} {init:8s}: full-test acc {recs[0]['test_acc_full']:.3f} -> "
            f"{recs[-1]['test_acc_full']:.3f}, test MSE {recs[0]['test_mse_full']:.3f} -> "
            f"{recs[-1]['test_mse_full']:.3f} ({(time.perf_counter() - t0) / 60:.1f} min)")
    fh.close()


def stage_baseline(P, log, D):
    from sklearn.linear_model import LogisticRegression
    Xtr, ytr, Xte, yte, _ = D["data"]
    Rtr, _, Rte, _ = md.raw()
    rows = []
    for name, A, B in (("logistic regression, 30 PCA features (QNN input)", Xtr, Xte),
                       ("logistic regression, 784 raw pixels", Rtr, Rte)):
        lr = LogisticRegression(max_iter=5000).fit(A, ytr)
        out = 2 * lr.predict_proba(B)[:, list(lr.classes_).index(1.0)] - 1
        rows.append({"model": name, "test_acc": lr.score(B, yte), "test_mse": np.mean((out - yte) ** 2),
                     "train_acc": lr.score(A, ytr)})
    maj = 1.0 if np.mean(ytr == 1) >= 0.5 else -1.0
    rows.append({"model": "majority class", "test_acc": np.mean(yte == maj), "test_mse": 1.0,
                 "train_acc": np.mean(ytr == maj)})
    rule = np.cos(Xte[:, 0]) * np.cos(Xte[:, N])
    rows.append({"model": "rule cos(x_PC1) cos(x_PC16) = untrained zero-init QNN", "test_acc": np.mean(np.sign(rule) == yte),
                 "test_mse": np.mean((rule - yte) ** 2), "train_acc": ""})
    with open(P["baselines"], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "test_acc", "test_mse", "train_acc"])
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
    for (opt, init), g in d.groupby(["opt", "init"]):
        fin, start = g[g.step == steps], g[g.step == 0]
        reach = []
        for s, gs in g.dropna(subset=["test_mse"]).groupby("seed"):
            hit = gs[gs.test_mse <= 0.35].step
            reach.append(hit.min() if len(hit) else np.nan)
        rows.append({"opt": opt, "init": init, "seeds": fin.seed.nunique(),
                     "test_acc0": start.test_acc_full.mean(), "test_mse0": start.test_mse_full.mean(),
                     "test_acc_mean": fin.test_acc_full.mean(), "test_acc_std": fin.test_acc_full.std(),
                     "test_mse_mean": fin.test_mse_full.mean(), "test_mse_std": fin.test_mse_full.std(),
                     "train_mse_mean": fin.train_mse.mean(),
                     "steps_to_mse_0p35": np.nanmean(reach) if np.any(np.isfinite(reach)) else np.nan,
                     "runs_reaching_0p35": int(np.sum(np.isfinite(reach)))})
    summ = pd.DataFrame(rows)
    if os.path.exists(P["gradinit"]):
        gi = pd.read_csv(P["gradinit"]).groupby("init").sq_norm.mean()
        summ["grad_sq_init_mean"] = summ.init.map(gi)
    summ.to_csv(P["summary"], index=False)
    pd.set_option("display.width", 250)
    log("\nfinal numbers on the FULL test set (1,984 images); steps_to_mse_0p35 on the 500-image test subset")
    log(summ.round(3).to_string(index=False))
    if os.path.exists(P["gradinit"]):
        gi = pd.read_csv(P["gradinit"]).groupby("init").sq_norm.mean()
        if gi.get("uniform", 0) > 0:
            log(f"gradient gap at init (Gaussian / uniform): {gi['gaussian'] / gi['uniform']:.0f}x")
    f = d[d.step == steps].pivot_table(index=["opt", "seed"], columns="init", values="test_mse_full")
    prow = []
    for opt in f.index.get_level_values(0).unique():
        x = f.loc[opt]
        for other in ("uniform", "zero"):
            if "gaussian" in x and other in x:
                diff = (x["gaussian"] - x[other]).dropna()
                prow.append({"opt": opt, "vs": other, "mean_diff": diff.mean(), "std_diff": diff.std(),
                             "gaussian_better": int((diff < 0).sum()), "seeds": len(diff)})
    if prow:
        pr = pd.DataFrame(prow)
        pr.to_csv(P["paired"], index=False)
        log("\npaired final full-test MSE, Gaussian minus other init (negative = Gaussian better)")
        log(pr.round(3).to_string(index=False))

    C = {"gaussian": "#d62728", "uniform": "#1f77b4", "zero": "#2ca02c"}
    plt.rcParams.update({"font.size": 20, "axes.titlesize": 22, "axes.labelsize": 21, "xtick.labelsize": 18,
                         "ytick.labelsize": 18, "legend.fontsize": 18, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.linewidth": 3, "axes.grid": True, "grid.alpha": 0.25})
    opts = [o for o in ("gd", "adam") if o in set(d.opt)]
    fig, axs = plt.subplots(1, len(opts), figsize=(6.25 * len(opts), 6.4), sharey=True, squeeze=False)
    for ax, opt in zip(axs[0], opts):
        e = d[d.opt == opt].dropna(subset=["test_mse"])
        for init in INITS:
            g = e[e.init == init].groupby("step").test_mse
            if not len(g):
                continue
            mu, sd = g.mean(), g.std().fillna(0)
            ax.plot(mu.index, mu, marker="o", ms=7, color=C[init], label=init.capitalize())
            ax.fill_between(mu.index, mu - sd, mu + sd, color=C[init], alpha=0.18, lw=0)
        ax.axhline(1.0, ls=":", color="0.4", lw=2)
        if opt == opts[0]:
            ax.text(0.98 * steps, 1.03, "chance level", ha="right", va="bottom", fontsize=16, color="0.35")
        ax.set_title("Gradient descent" if opt == "gd" else "Adam")
        ax.set_xlabel("Training step")
        ax.set_xlim(0, steps)
    axs[0][0].set_ylabel("Test MSE (lower is better)")
    axs[0][-1].legend(loc="upper right")
    fig.suptitle("QNN classifier on MNIST 3 vs 8 (784 pixels → 30 PCA features), 15 qubits", fontsize=20, y=1.02)
    for path in (P["fig"], P["slide_fig"]):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"figures: {P['fig']}.png, {P['slide_fig']}.png")


def keep_awake():
    """Windows: stop the laptop from sleeping while this process runs (released automatically on exit)."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["check", "gradinit", "train", "baseline", "report"])
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 3 steps, 4 draws, scratch outputs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--opts", nargs="+", default=["gd", "adam"])
    ap.add_argument("--inits", nargs="+", default=list(INITS))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--eval-test", type=int, default=500, help="test-subset size for intermediate evaluations")
    ap.add_argument("--eval-train", type=int, default=250, help="train-subset size for intermediate evaluations")
    a = ap.parse_args()
    res, fig = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
    steps, draws = a.steps, 100
    if a.quick:
        res = fig = os.path.join(ROOT, "results", "_scratch", "s2d_quick")
        a.seeds, steps, draws = [0], 3, 4
    os.makedirs(res, exist_ok=True)
    P = {"check": os.path.join(res, "s2d_check.txt"), "gradinit": os.path.join(res, "s2d_gradinit_raw.csv"),
         "train": os.path.join(res, "s2d_train.csv"), "baselines": os.path.join(res, "s2d_baselines.csv"),
         "summary": os.path.join(res, "s2d_summary.csv"), "paired": os.path.join(res, "s2d_paired.csv"),
         "fig": os.path.join(fig, "s2d_training"), "slide_fig": os.path.join(fig, "slides", "slide_s2d")}
    log = Tee(os.path.join(res, "s2d_log.txt"))
    awake = keep_awake()
    log(f"=== run_s2d {'(quick)' if a.quick else ''} [sleep blocked: {awake}] started "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}, stages {a.stages}")
    data = md.load(N)
    D = {"data": data, "steps": steps, "n_test": a.eval_test, "n_train": a.eval_train,
         "test_idx": md.subset(data[3], a.eval_test, seed=1), "train_idx": md.subset(data[1], a.eval_train, seed=2)}
    circuit = qnn.make_model(N, BLOCKS, encoding="dense")
    t0 = time.perf_counter()
    if "check" in a.stages and not stage_check(P, log, circuit, D):
        log("Stopping: sanity check failed (see s2d_check.txt).")
        sys.exit(1)
    if "gradinit" in a.stages:
        stage_gradinit(P, log, circuit, D, draws)
    if "train" in a.stages:
        stage_train(P, log, circuit, D, a.seeds, steps, a.opts, a.inits)
    if "baseline" in a.stages:
        stage_baseline(P, log, D)
    if "report" in a.stages:
        stage_report(P, log, steps)
    log(f"=== run_s2d finished in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
