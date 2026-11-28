"""Figures for Study Block 1 (run from the latex folder: python figs/make_block1_figs.py)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})
RED, BLUE, GREY = "#862633", "#1f4e8c", "#63666A"

# Bloch sphere with |0>, |1>, |+>, and the example state (theta = pi/3, phi = 0)
fig = plt.figure(figsize=(4.2, 4.2)); ax = fig.add_subplot(projection="3d")
u, v = np.mgrid[0:2*np.pi:60j, 0:np.pi:30j]
ax.plot_wireframe(np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v), color="0.85", lw=0.4)
t = np.linspace(0, 2*np.pi, 200); ax.plot(np.cos(t), np.sin(t), 0, color="0.6", lw=0.8)
for vec, lab in (((0,0,1.25), r"$|0\rangle$"), ((0,0,-1.3), r"$|1\rangle$"), ((1.3,0,0), r"$|+\rangle$  ($X$)"), ((0,1.3,0), r"$Y$")):
    ax.text(*vec, lab, ha="center")
for d in ((1,0,0),(0,1,0),(0,0,1)):
    ax.plot([-d[0], d[0]], [-d[1], d[1]], [-d[2], d[2]], color="0.7", lw=0.6, ls="--")
th = np.pi/3; s = (np.sin(th), 0, np.cos(th))
ax.quiver(0, 0, 0, *s, color=RED, lw=2.2, arrow_length_ratio=0.12)
ax.text(s[0]+0.08, 0, s[2]+0.1, r"$0.866|0\rangle+0.5|1\rangle$", color=RED, fontsize=9)
a = np.linspace(0, th, 30); ax.plot(0.35*np.sin(a), 0*a, 0.35*np.cos(a), color=RED, lw=1)
ax.text(0.2, 0, 0.55, r"$\vartheta=\pi/3$", color=RED, fontsize=9)
ax.set_box_aspect((1,1,1)); ax.set_axis_off(); ax.view_init(elev=18, azim=-60)
fig.tight_layout(); fig.savefig("figs/b1_bloch.pdf", bbox_inches="tight"); plt.close(fig)

# shot histogram: 1000 shots of the example state, repeated many times
rng = np.random.default_rng(1)
est = 2*rng.binomial(1000, 0.75, size=5000)/1000 - 1
fig, ax = plt.subplots(figsize=(5.2, 2.6))
ax.hist(est, bins=50, color=BLUE, alpha=0.85)
ax.axvline(0.5, color="k", ls="--", lw=1.2)
ax.set_xlabel(r"estimate of $\langle Z\rangle$ from $T=1000$ shots"); ax.set_ylabel("count (5000 repeats)")
ax.set_title(f"true value 0.5; spread (sd) {est.std():.4f}, theory {np.sqrt(0.75)/np.sqrt(1000):.4f}", fontsize=9.5)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig("figs/b1_shot_histogram.pdf"); plt.close(fig)
print("sd", est.std(), "theory", np.sqrt(1-0.25)/np.sqrt(1000))
