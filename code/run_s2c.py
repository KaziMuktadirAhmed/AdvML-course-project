"""S2c driver: all 64 raw pixels, 16 qubits, data re-uploading (model and data in s2c_reupload.py).

Stages (run in order; every stage is resumable, so re-running the same command continues where it stopped):
  check     sanity checks: data, every pixel reaches the output, gradients finite, untrained accuracy
  gradinit  gradient at initialization: 100 draws Gaussian / uniform, 10 draws zero, batch of 16 images
  train     5 seeds x {Gaussian, uniform, zero} x {GD, Adam}; lr 0.01, 100 steps, batch 16 (paired batches)
  baseline  classical reference on the same raw pixels (logistic regression)
  report    summary table, console report, slide figure

Usage (from the Project folder):
  python code/run_s2c.py --quick          # 1-minute smoke test, writes to results/_scratch/ only
  python code/run_s2c.py                  # full run (all stages)
  python code/run_s2c.py --stages report  # rebuild the summary and figures only
  python code/run_s2c.py --stages train report --opts adam --steps 300 --tag _adam300
                                          # longer Adam run (Nov 21); writes s2c_adam300_* files, leaves the 100-step files alone
Outputs: results/s2c_{check.txt, gradinit_raw.csv, train.csv, baselines.csv, summary.csv, log.txt},
         figures/s2c_training.{png,pdf}, figures/slides/slide_s2c.{png,pdf}
"""
import argparse
import csv
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ansatz import param_shape, theorem_L                     # noqa: E402
from inits import gamma2, init_params                          # noqa: E402
from s2_train import run as train_run                          # noqa: E402  (same loop as S2/S2b: paired batches)
import s2c_reupload as m                                       # noqa: E402

ROOT = os.path.dirname(HERE)
INITS = ("gaussian", "uniform", "zero")
BLOCKS, STEPS, BATCH, LR, EVAL_EVERY = 10, 100, 16, 0.01, 10
TRAIN_FIELDS = ["qubits", "blocks", "init", "opt", "lr", "seed", "batch", "step", "batch_grad_sq", "train_mse",
                "train_acc", "test_mse", "test_acc", "wall_s"]


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")


def stage_check(P, log, circuit, data):
    Xtr, ytr, Xte, yte = data
    lines = [f"S2c check  ({time.strftime('%Y-%m-%d %H:%M')}, PennyLane {qml.__version__}, device {circuit.device.name})"]
    lines.append(f"data: train {Xtr.shape}, test {Xte.shape}, angles in [{Xtr.min():.2f}, {Xtr.max():.2f}], "
                 f"class-3 share train {np.mean(ytr == 1):.3f}")
    ok = Xtr.shape[1] == 64 and Xtr.min() >= 0 and Xtr.max() <= np.pi + 1e-9
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 2 * np.pi, param_shape(m.N_QUBITS, BLOCKS))
    x0 = Xtr[:1].copy()
    base = float(circuit(p, x0)[0])
    dead = []
    for k in range(64):                                   # each pixel must change the output
        x1 = x0.copy()
        x1[0, k] = (x1[0, k] + 1.0) % np.pi
        if abs(float(circuit(p, x1)[0]) - base) < 1e-9:
            dead.append(k)
    lines.append(f"pixel reach: {64 - len(dead)}/64 feature columns change the output at random parameters"
                 + (f" (dead: {dead})" if dead else ""))
    ok &= not dead
    var = gamma2(m.S, theorem_L(BLOCKS))
    for init in INITS:
        pp = init_params(init, param_shape(m.N_QUBITS, BLOCKS), np.random.default_rng([0, INITS.index(init)]),
                         var=var)
        g = np.asarray(qml.grad(lambda q: m.mse(circuit, q, Xtr[:BATCH], ytr[:BATCH]))(pnp.array(pp, requires_grad=True)))
        te_mse, te_acc = m.metrics(circuit, pp, Xte, yte)
        lines.append(f"{init:8s}: |grad|^2 = {np.sum(g**2):.3e} (finite: {np.all(np.isfinite(g))}), "
                     f"untrained test acc {te_acc:.3f}, test MSE {te_mse:.3f}")
        ok &= bool(np.all(np.isfinite(g)))
    t0 = time.perf_counter()
    qml.grad(lambda q: m.mse(circuit, q, Xtr[:BATCH], ytr[:BATCH]))(pnp.array(p, requires_grad=True))
    sec = time.perf_counter() - t0
    lines.append(f"time per batch-16 gradient: {sec:.2f} s  ->  estimated full training run ~ "
                 f"{(sec * 1.15 * 3000) / 3600:.1f} h for 30 runs (+ gradinit ~ {sec * 210 / 60:.0f} min)")
    lines.append("CHECK " + ("PASSED" if ok else "FAILED"))
    for s in lines:
        log(s)
    open(P["check"], "w").write("\n".join(lines) + "\n")
    return ok


def stage_gradinit(P, log, circuit, data, draws):
    Xtr, ytr, _, _ = data
    done = {}
    if os.path.exists(P["gradinit"]):
        for r in csv.DictReader(open(P["gradinit"])):
            done[r["init"]] = done.get(r["init"], 0) + 1
    new = not os.path.exists(P["gradinit"])
    fh = open(P["gradinit"], "a", newline="")
    w = csv.DictWriter(fh, fieldnames=["qubits", "blocks", "init", "var", "draw", "sq_norm", "sec_per_grad"])
    if new:
        w.writeheader()
    var = gamma2(m.S, theorem_L(BLOCKS))
    for init in INITS:
        want = max(1, draws // 10) if init == "zero" else draws
        if done.get(init, 0) >= want:
            continue
        rng = np.random.default_rng([m.N_QUBITS, BLOCKS, INITS.index(init), 7])
        vals = []
        for d in range(want):
            p = pnp.array(init_params(init, param_shape(m.N_QUBITS, BLOCKS), rng, var=var), requires_grad=True)
            idx = rng.choice(len(Xtr), BATCH, replace=False)
            t0 = time.perf_counter()
            g = np.asarray(qml.grad(lambda q: m.mse(circuit, q, Xtr[idx], ytr[idx]))(p))
            vals.append(float(np.sum(g ** 2)))
            w.writerow({"qubits": m.N_QUBITS, "blocks": BLOCKS, "init": init, "var": var if init == "gaussian" else "",
                        "draw": d, "sq_norm": vals[-1], "sec_per_grad": time.perf_counter() - t0})
            fh.flush()
        log(f"gradinit {init:8s}: mean |grad L|^2 over {want} draws = {np.mean(vals):.4e}")
    fh.close()


def stage_train(P, log, circuit, data, seeds, steps, opts):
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
    a = SimpleNamespace(qubits=m.N_QUBITS, blocks=BLOCKS, lr=LR, steps=steps, batch=BATCH, eval_every=EVAL_EVERY)
    total = len(opts) * len(seeds) * len(INITS)
    k = len(done)
    for opt in opts:
        for seed in seeds:
            for init in INITS:
                if (init, opt, seed) in done:
                    continue
                t0 = time.perf_counter()
                recs = train_run(circuit, data, init, opt, seed, a)   # S = 1 / theorem L are the same as S2/S2b
                w.writerows({"qubits": m.N_QUBITS, "blocks": BLOCKS, "init": init, "opt": opt, "lr": LR,
                             "seed": seed, "batch": BATCH, **r} for r in recs)
                fh.flush()
                k += 1
                log(f"[{k:2d}/{total}] {opt:4s} seed {seed} {init:8s}: test acc {recs[0]['test_acc']:.3f} -> "
                    f"{recs[-1]['test_acc']:.3f}, test MSE {recs[0]['test_mse']:.3f} -> {recs[-1]['test_mse']:.3f} "
                    f"({(time.perf_counter() - t0) / 60:.1f} min)")
    fh.close()


def stage_baseline(P, log, data):
    from sklearn.linear_model import LogisticRegression
    Xtr, ytr, Xte, yte = data
    rows = []
    lr = LogisticRegression(max_iter=10000).fit(Xtr, ytr)
    out = 2 * lr.predict_proba(Xte)[:, list(lr.classes_).index(1.0)] - 1
    rows.append({"model": "logistic regression, 64 raw pixels", "test_acc": np.mean(np.sign(out) == yte),
                 "test_mse": np.mean((out - yte) ** 2), "train_acc": lr.score(Xtr, ytr)})
    rows.append({"model": "majority class", "test_acc": max(np.mean(yte == 1), np.mean(yte == -1)),
                 "test_mse": 1.0, "train_acc": max(np.mean(ytr == 1), np.mean(ytr == -1))})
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
    for (opt, init), g in d.groupby(["opt", "init"]):
        fin, start = g[g.step == steps], g[g.step == 0]
        seeds_done = fin.seed.nunique()
        reach = []
        for s, gs in g.dropna(subset=["test_mse"]).groupby("seed"):
            hit = gs[gs.test_mse <= 0.35].step
            reach.append(hit.min() if len(hit) else np.nan)
        rows.append({"opt": opt, "init": init, "seeds": seeds_done,
                     "test_acc0": start.test_acc.mean(), "test_mse0": start.test_mse.mean(),
                     "test_acc_mean": fin.test_acc.mean(), "test_acc_std": fin.test_acc.std(),
                     "test_mse_mean": fin.test_mse.mean(), "test_mse_std": fin.test_mse.std(),
                     "steps_to_mse_0p35": np.nanmean(reach) if np.any(np.isfinite(reach)) else np.nan,
                     "runs_reaching_0p35": int(np.sum(np.isfinite(reach)))})
    summ = pd.DataFrame(rows)
    if os.path.exists(P["gradinit"]):
        gi = pd.read_csv(P["gradinit"]).groupby("init").sq_norm.mean()
        summ["grad_sq_init_mean"] = summ.init.map(gi)
    summ.to_csv(P["summary"], index=False)
    pd.set_option("display.width", 220)
    log("\n" + summ.round(3).to_string(index=False))
    if os.path.exists(P["gradinit"]):
        gi = pd.read_csv(P["gradinit"]).groupby("init").sq_norm.mean()
        if gi.get("uniform", 0) > 0:
            log(f"gradient gap at init (Gaussian / uniform): {gi['gaussian'] / gi['uniform']:.0f}x")

    C = {"gaussian": "#d62728", "uniform": "#1f77b4", "zero": "#2ca02c"}
    plt.rcParams.update({"font.size": 20, "axes.titlesize": 22, "axes.labelsize": 21, "xtick.labelsize": 18,
                         "ytick.labelsize": 18, "legend.fontsize": 18, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.linewidth": 3, "axes.grid": True, "grid.alpha": 0.25})
    opts = [o for o in ("gd", "adam") if o in set(d.opt)]
    fig, axs = plt.subplots(1, len(opts), figsize=(6.25 * len(opts), 6.4), sharey=True, squeeze=False)
    for ax, opt in zip(axs[0], opts):
        e = d[(d.opt == opt)].dropna(subset=["test_mse"])
        for init in INITS:
            g = e[e.init == init].groupby("step").test_mse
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
    fig.suptitle("QNN classifier on all 64 raw pixels, 16 qubits, data re-uploading", fontsize=20, y=1.02)
    for path in (P["fig"], P["slide_fig"]):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"figures: {P['fig']}.png, {P['slide_fig']}.png")


def keep_awake():
    """Windows: stop the PC from going to sleep while this process runs (reverts automatically on exit).
    The screen may still turn off; closing the laptop lid can still force sleep."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["check", "gradinit", "train", "baseline", "report"])
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 3 steps, 4 draws, scratch outputs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--opts", nargs="+", default=["gd", "adam"])
    ap.add_argument("--steps", type=int, default=STEPS, help="training steps per run (default 100)")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _adam300; the init-gradient file is shared")
    a = ap.parse_args()
    res, fig = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
    if a.quick:
        res = fig = os.path.join(ROOT, "results", "_scratch", "s2c_quick")
        a.seeds, steps, draws = [0], 3, 4
    else:
        steps, draws = a.steps, 100
    os.makedirs(res, exist_ok=True)
    t = a.tag
    P = {"check": os.path.join(res, f"s2c{t}_check.txt"), "gradinit": os.path.join(res, "s2c_gradinit_raw.csv"),
         "train": os.path.join(res, f"s2c{t}_train.csv"), "baselines": os.path.join(res, "s2c_baselines.csv"),
         "summary": os.path.join(res, f"s2c{t}_summary.csv"), "fig": os.path.join(fig, f"s2c{t}_training"),
         "slide_fig": os.path.join(fig, "slides", f"slide_s2c{t}")}
    log = Tee(os.path.join(res, f"s2c{t}_log.txt"))
    awake = keep_awake()
    log(f"=== run_s2c {'(quick)' if a.quick else ''} [sleep blocked: {awake}] started {time.strftime('%Y-%m-%d %H:%M:%S')}, stages {a.stages}")
    data = m.load_data()
    circuit = m.make_model(BLOCKS)
    t0 = time.perf_counter()
    if "check" in a.stages and not stage_check(P, log, circuit, data):
        log("Stopping: sanity check failed (see s2c_check.txt).")
        sys.exit(1)
    if "gradinit" in a.stages:
        stage_gradinit(P, log, circuit, data, draws)
    if "train" in a.stages:
        stage_train(P, log, circuit, data, a.seeds, steps, a.opts)
    if "baseline" in a.stages:
        stage_baseline(P, log, data)
    if "report" in a.stages:
        stage_report(P, log, steps)
    log(f"=== run_s2c finished in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
