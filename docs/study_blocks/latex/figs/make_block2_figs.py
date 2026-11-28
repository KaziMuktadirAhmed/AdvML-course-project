"""Figures for Study Block 2 (run from the latex folder: python figs/make_block2_figs.py)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
RED, BLUE, GREY, GREEN = "#862633", "#1f4e8c", "#63666A", "#2e7d5b"

# 1. f(theta1) slice, shift points, tangent
t2 = 0.5
th = np.linspace(-np.pi, np.pi, 400)
f = lambda a: np.cos(a) * np.cos(t2)
t1 = 0.3; s = np.pi / 2
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(th, f(th), color=GREY, lw=2, label=r"$f(\theta_1)=\cos\theta_1\cos\theta_2$, $\theta_2=0.5$")
for x, c, lab in ((t1 + s, RED, r"$f(\theta_1+\pi/2)=-0.259$"), (t1 - s, BLUE, r"$f(\theta_1-\pi/2)=+0.259$")):
    ax.plot(x, f(x), "o", color=c, ms=8, label=lab); ax.vlines(x, -1, f(x), color=c, ls=":", lw=1)
g = -np.sin(t1) * np.cos(t2)
xx = np.linspace(t1 - 1, t1 + 1, 10)
ax.plot(xx, f(t1) + g * (xx - t1), color="k", lw=1.2, ls="--", label=rf"tangent at $\theta_1=0.3$: slope $={g:.3f}$")
ax.plot(t1, f(t1), "ko", ms=6)
ax.set_xlabel(r"$\theta_1$"); ax.set_ylabel(r"$f$"); ax.set_ylim(-1, 1.05)
ax.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi], [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
ax.legend(fontsize=8.5, loc="lower left", frameon=False)
fig.tight_layout(); fig.savefig("figs/b2_shift_rule.pdf"); plt.close(fig)

# 2. shot noise: finite differences vs parameter shift, T = 1000 shots per circuit
rng = np.random.default_rng(0)
def sample(mu, T, n):  # n repeated estimates of <Z> from T shots each
    p = (1 + mu) / 2
    return 2 * rng.binomial(T, p, size=n) / T - 1
T, n = 1000, 4000
ps = 0.5 * (sample(f(t1 + s), T, n) - sample(f(t1 - s), T, n))
fd = {}
for h in (0.1, 0.01):
    fd[h] = (sample(f(t1 + h), T, n) - sample(f(t1 - h), T, n)) / (2 * h)
fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.9), sharey=True)
for ax, (vals, title, c) in zip(axs, ((ps, r"parameter shift, $s=\pi/2$", RED),
                                      (fd[0.1], r"finite difference, $h=0.1$", BLUE),
                                      (fd[0.01], r"finite difference, $h=0.01$", GREY))):
    ax.hist(vals, bins=60, color=c, alpha=0.8)
    ax.axvline(g, color="k", lw=1.2, ls="--")
    ax.set_title(f"{title}\nmean {vals.mean():+.3f}, sd {vals.std():.3f}", fontsize=9.5)
    ax.set_xlabel("gradient estimate")
axs[0].set_ylabel(f"count ({n} repeats)")
fig.tight_layout(); fig.savefig("figs/b2_shot_noise.pdf"); plt.close(fig)
print("ps sd", ps.std(), "fd0.1 sd", fd[0.1].std(), "fd0.01 sd", fd[0.01].std(), "fd0.1 mean", fd[0.1].mean())

# 3. encoding and frequencies: single upload vs 10 uploads vs 10 scaled uploads (theta ~ 0)
x = np.linspace(0, np.pi, 600)
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.plot(x, np.cos(x), color=RED, lw=2, label=r"one upload: $\cos x$ (frequency 1)")
ax.plot(x, np.cos(10 * x), color=BLUE, lw=1.3, label=r"10 plain uploads: $\cos 10x$ (frequency 10)")
ax.plot(x, np.cos(10 * x / 10), color=GREEN, lw=1, ls="--", label=r"10 uploads of $x/10$: $\cos x$ again")
ax.set_xlabel(r"feature value $x$ (angle in $[0,\pi]$)"); ax.set_ylabel(r"$\langle Z\rangle$ at $\theta\approx0$")
ax.set_xticks([0, np.pi/2, np.pi], ["0", r"$\pi/2$", r"$\pi$"])
ax.legend(fontsize=8.5, frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig("figs/b2_reupload_frequency.pdf"); plt.close(fig)
print("ok")
