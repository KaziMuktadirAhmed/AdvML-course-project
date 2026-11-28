# ENGI 9882 Project — Results Log

Companion to `claude/project-plan-gaussian-init.md`. One entry per working session, newest first: what ran, the key numbers, and where the files are. All paths are relative to `Project/` in the course folder. All runs use the paper angle convention (`--angle-scale 2`, i.e. circuits apply 2θ).

*Consolidated Nov 22, 2026. This file now includes S2c, S2d, S3c and the ansatz screen, which were first written up in `claude/results-s2c-s2d.md`, `claude/results-s3c.md` and `claude/ansatz-screen-nov21.md`. A copy is kept on the laptop at `Project/docs/results_log.md`.*

---

## Current timeline (updated Nov 22)

| Date | Work | Status |
|---|---|---|
| Thu Nov 19 | S2b (30-feature dense encoding) | ✅ done |
| Fri Nov 20 | Slide storyline, slide-style figures | ✅ done |
| Sat Nov 21 | S2c (64 raw pixels), S2d (MNIST), ansatz screen; Canva deck v1 rebuilt | ✅ done |
| Sun Nov 22 | S3c (noisy classifier); ML-focus deck (DAHbnNgW7_Y) with figures and speaker notes; study Blocks B–D | runs ✅; study today |
| Mon Nov 23 | Full draft review | |
| Tue Nov 24 | Timed run-through (15 ± 1 min) | |
| Wed Nov 25 | Final polish / buffer | |
| **Thu Nov 26** | **Slides due** | |
| Fri Nov 27 | Paper day: read the base paper end to end | |
| Sat Nov 28 – Tue Dec 1 | Assignment 3 (submit Tue Dec 1), mock Q&A | |
| Wed Dec 2 | Final rehearsal | |
| **Thu Dec 3** | **Presentation** (15 min + Q&A); A3 hard deadline 23:59 | |
| After Dec 3 | Report (deadline per the Nov 5 plan: Mon Dec 7, to confirm) | |

**Experiments by date:**
- **Nov 9:** core plan (E0, E1, E2, S2, E4b at 5 and 7 qubits).
- **Nov 17:** Adam under device noise, E4 shot cost.
- **Nov 19:** S2b.
- **Nov 21:** S2c, S2d, ansatz screen.
- **Nov 22:** S3c.

All outputs up to S2b pass `code/sanity_check.py`. S2c, S2d and S3c have their own check stages (below); `sanity_check.py` does not cover them yet.

---

## Nov 22, 2026 — S3c: noisy QNN classifier (MNIST 3 vs 8, 5 qubits, FakeManilaV2)

**Code:** `code/noisy_qnn.py` (circuit, Aer Estimator, parameter-shift MSE gradient) and `code/run_s3c.py` (stages check, train, baseline, report; resumable per run).

**Setup:**
- Data: MNIST 3 vs 8, PCA 784 → 10 (49% of the variance), dense encoding on 5 qubits.
- Model: 4 blocks, 40 weights, γ² = 1/32 (S = 1, L = 6), output ⟨Z₀⟩, MSE.
- Transpiled circuit: 74 two-qubit gates, depth 188.
- Training: GD and Adam, lr 0.01, 100 steps, batch 16, seeds 0–2, device noise off/on. Noise-on and noise-off runs share starting points and mini-batches.
- Exact density-matrix expectations, no shot noise. The whole batch is one Estimator call: 16 × 81 = 1,296 circuits per step, 3.75 s per noisy step on the laptop.
- 36 runs, 143.8 min.

**Check:** Qiskit (noise off) = PennyLane to 8 × 10⁻¹⁵ (outputs) and 1 × 10⁻¹⁴ (MSE gradient).

**Baseline:** logistic regression on the same 10 PCs: 94.6%.

**Final full-test MSE** (1,984 images, each run's own noise setting; mean ± sd over 3 seeds):

| Noise | Opt | Gaussian | Uniform | Zero | Noiseless MSE of the learned weights (G / U / Z) |
|---|---|---|---|---|---|
| off | GD | 0.654 ± 0.061 | 0.799 ± 0.073 | 0.599 ± 0.004 | — |
| off | Adam | 0.526 ± 0.058 | 0.551 ± 0.033 | 0.478 ± 0.009 | — |
| on | GD | **0.790 ± 0.065** | **0.932 ± 0.059** | 0.662 ± 0.002 | 0.713 / 0.887 / 0.614 |
| on | Adam | 0.664 ± 0.054 | 0.708 ± 0.036 | 0.615 ± 0.002 | 0.520 / 0.578 / 0.488 |

**Accuracy at step 100** (Gaussian / uniform / zero):
- Noise on: GD 76.9 / 66.5 / 78.9%; Adam 85.4 / 83.5 / 85.4%.
- Noise off: GD 80.0 / 78.3 / 79.4%; Adam 87.6 / 86.5 / 89.3%.

**Paired difference, Gaussian − uniform:**
- Noise off: GD −0.145 (3 of 3), Adam −0.024 (2 of 3).
- Noise on: GD −0.142 (3 of 3), Adam −0.044 (3 of 3).

**Paired difference, Gaussian − zero:** positive in every setting, i.e. zero is better. With noise on: GD +0.127 (0 of 3), Adam +0.048 (1 of 3).

**Mean batch-gradient norm² over training:** noise off G 0.99 / U 0.54 / Z 1.37; noise on G 0.52 / U 0.17 / Z 0.83.

**Findings:**
1. **Gaussian beats uniform in every setting; the gap is large only with GD.** With GD and noise on, uniform barely moves (test MSE 1.02 → 0.93, 66.5% accuracy).
2. **Noise widens the gap only slightly,** and only with Adam (−0.024 → −0.044). At 5 qubits and 4 blocks there is no barren plateau from width; this is consistent with E4b's small gaps at ≤ 4 blocks.
3. **Gaussian starts below chance** (MSE 1.24–1.36, about 32% accuracy): its near-identity start is anti-correlated with the labels on these 10 features. It overtakes uniform around step 30–40.
4. **Zero init is best here in every setting.** The data encoding breaks its symmetry. Small-angle starts beat uniform; Gaussian's random spread brings no extra advantage at this size.
5. **Noise robustness (weak support for E4b finding 2):** with Adam, Gaussian's learned weights lose nothing from being trained under noise (0.520 vs 0.526), while uniform's lose 0.027.

**Status for the slides:** supporting/backup result (ML-focus deck, backup slide 22, plus one line on slide 11).

**Files:**
- `results/`: `s3c_{check.txt, train.csv, baselines.csv, summary.csv, paired.csv, log.txt}`
- `figures/`: `s3c_noisy_classifier.{png,pdf}`, `figures/slides/slide_s3c.{png,pdf}`

---

## Nov 21, 2026 — Ansatz screen: which circuit works best on MNIST 3 vs 8? (cloud sandbox)

**Code:** `code/ansatz_screen.py`.

**Setup:** 10 qubits, 20 PCA features (dense encoding), 10 blocks, Adam lr 0.01, 200 steps, batch 16, Gaussian init (paper rule, S = 1), 3 seeds. Only the circuit changes. Accuracy is on the full test set; the gradient at the start is E‖∇MSE‖² over 20 draws.

**Context:** Bowles, Ahmed & Schuld (arXiv:2403.07059) benchmarked 12 popular QML models on 160 datasets. Out-of-the-box classical models won, and removing entanglement often did not hurt. There is no "best ansatz" in the literature, hence an empirical screen.

| Circuit | Params | Test acc (mean ± sd; min) | Test MSE | Grad at start: Gaussian / uniform | Ratio |
|---|---|---|---|---|---|
| Strongly entangling (Rot + CNOT ring with varying range) | 300 | **0.928 ± 0.013** (0.913) | 0.743 | 0.165 / 0.225 | **0.73×** |
| Paper circuit (⟨Z₀⟩) | 200 | 0.894 ± 0.012 (0.885) | **0.459** | 5.91 / 0.108 | **55×** |
| Paper + mean ⟨Z⟩ readout | 200 | 0.887 ± 0.057 (0.821) | 0.675 | 0.310 / 0.011 | 28× |
| Scaled re-uploading (x/10 per upload) | 200 | 0.854 ± 0.014 (0.841) | 0.499 | 3.44 / 0.081 | 43× |
| Scaled re-uploading + mean readout | 200 | 0.837 ± 0.107 (0.717) | 0.729 | 0.146 / 0.008 | 18× |
| No entanglement (product) | 200 | 0.732 ± 0.066 (0.682) | 0.844 | 0.800 / 0.537 | 1.5× |
| Plain re-uploading (x at each of 10 uploads) | 200 | 0.591 ± 0.020 | 0.984 | 0.070 / 0.233 | 0.30× |

**Findings:**
1. **Strongly entangling layers have the best accuracy (+3.4 points), but it is not a clean win.** They have 50% more parameters, low-confidence outputs (MSE 0.74 vs 0.46), and **Gaussian init gives them no gradient advantage (0.73×)**. The paper's variance rule was derived for its own ansatz.
2. **The paper circuit has the best MSE, the most consistent seeds, and the largest Gaussian effect (55×).** It is the right choice for the reproduction.
3. **All-qubit readout:** similar mean accuracy, much less stable across seeds.
4. **Plain re-uploading fails:** at θ ≈ 0, 10 uploads add up to a 10·x rotation, so the output oscillates too fast to fit. Scaling each upload by 1/10 fixes trainability but doesn't beat single encoding in 200 steps.
5. **Entanglement helps on this task:** the no-entanglement control is the worst trainable model.
6. **Both top circuits have plateaued:** step 100 → 200 on the 500-image subset, the paper circuit went 0.881 → 0.884 and strong 0.921 → 0.921.

**Status for the slides:** backup slide 23 ("is the advantage ansatz-specific?"), plus one Limitations bullet. The ansatz stays fixed for the reproduction.

**Files:** `results/ansatz_screen_{grad,train}.csv`, `results/ansatz_screen_log.txt`; figure `slide_ansatz_screen.png` (made Nov 22, uploaded to Canva).

---

## Nov 21, 2026 — S2d: the S2b classifier on MNIST 3 vs 8 (15 qubits)

**Code:**
- `code/get_mnist.py` → `data/mnist_3v8.npz`: 11,982 training (6,131 threes / 5,851 eights) and 1,984 test (1,010 / 974) images. It needs `parser="liac-arff"` because pandas 3 + Python 3.14 breaks sklearn's default parser.
- `code/mnist_data.py`: PCA fitted on the training images only, [0, π] scaling, fixed stratified evaluation subsets.
- `code/run_s2d.py`: stages check, gradinit, train, baseline, report.

**Setup:** the S2b model.
- Data: PCA 784 → 30 (73.1% of the variance).
- Model: dense encoding, 10 blocks, 300 parameters, γ² = 1/80.
- Training: lr 0.01, 100 steps, batch 16, GD and Adam, 5 seeds, paired mini-batches.
- Evaluation every 10 steps on fixed subsets (500 test, 250 train images); final numbers on the full test set.
- Run: 111 min on Windows (0.69 s per gradient, 11.9 ms per forward pass).

**PCA variance kept on the 3s and 8s:** 10 PCs 49%, 12 PCs 53%, 30 PCs 73%, 50 PCs 83%, 85 PCs 90%, 100 PCs 92%. Keeping 90% would need 43 qubits; raw pixels would need 392.

**Check:** passed. Zero-init output = cos(x_PC1)·cos(x_PC16) to 2 × 10⁻¹⁵; 30/30 features reach the output.

**Gradient at initialization** (100 draws; zero 10): Gaussian 5.92, uniform 0.031, zero 10.8 → **189×** (S2b: 314×).

**Baselines (full test set):**

| Model | Test accuracy | Test MSE |
|---|---|---|
| Logistic regression, 30 PCA features | 0.965 | 0.117 |
| Logistic regression, 784 raw pixels | 0.966 | 0.103 |
| Majority class | 0.509 | 1.000 |
| Untrained zero-init QNN = cos·cos rule | 0.451 | 1.078 |

**Training (full test set):**

| Opt | Init | Test acc at 0 → 100 | Test MSE at 0 → 100 | Train MSE at 100 |
|---|---|---|---|---|
| GD | Gaussian | 0.440 → **0.825 ± 0.012** | 1.176 → **0.559 ± 0.020** | 0.572 |
| GD | Uniform | 0.466 → **0.588 ± 0.114** (stuck) | 1.004 → **0.985 ± 0.024** | 0.986 |
| GD | Zero | 0.451 → 0.796 ± 0.004 | 1.078 → 0.596 ± 0.005 | 0.595 |
| Adam | Gaussian | 0.440 → 0.868 ± 0.009 | 1.176 → 0.483 ± 0.007 | 0.527 |
| Adam | Uniform | 0.466 → 0.875 ± 0.010 | 1.004 → 0.514 ± 0.021 | 0.562 |
| Adam | Zero | 0.451 → 0.879 ± 0.016 | 1.078 → 0.467 ± 0.016 | 0.512 |

**Paired difference in final full-test MSE, Gaussian minus another init:**

| | vs uniform | vs zero |
|---|---|---|
| GD | **−0.425 ± 0.037; 5 of 5** | −0.037 ± 0.022; 5 of 5 |
| Adam | −0.031 ± 0.018; 5 of 5 | +0.017 ± 0.014; zero better in 5 of 5 |

**Findings:**
1. **The S2b result reproduces on MNIST.** All inits start at chance. With GD, uniform is stuck: its batch gradient stays at 0.04 for all 100 steps, and it ends at 59% ± 11%. Gaussian reaches 82.5%.
2. **Adam rescues uniform, but late.** Uniform's batch gradient grows from 0.06 (steps 0–10) to about 1.0 (steps 90–100). It reaches test MSE 0.65 at step 40, against 0.51 for Gaussian. Final accuracy is equal; Gaussian has the lower MSE in 5 of 5 seeds.
3. **Zero vs Gaussian depends on the optimizer.** With GD, zero plateaus at about 0.61 from step 40 while Gaussian keeps improving (Gaussian better in 5 of 5; the curves cross near step 50). With Adam, zero is slightly better.
4. **The gap to classical models is large (87% vs 96.5%) and does not depend on init.** The QNN is underfitting (train ≈ test MSE): Adam + Gaussian test MSE went 0.493 → 0.484 over steps 60–100. Likely limits: single encoding (one frequency per feature), single-qubit readout, 300 weights, and 1,600 images seen.

**Status for the slides:** the main classifier result (ML-focus deck, slides 8–9).

**Files:**
- `results/`: `s2d_{check.txt, gradinit_raw.csv, train.csv, baselines.csv, summary.csv, paired.csv, log.txt}`
- `figures/`: `s2d_training.{png,pdf}`, `figures/slides/slide_s2d.{png,pdf}`; circuit diagram `figures/vqc_s2d_15q.png` (script `code/draw_vqc.py`)

---

## Nov 21, 2026 — S2c: all 64 raw pixels, data re-uploading (16 qubits)

**Code:** `code/s2c_reupload.py` (data + model) and `code/run_s2c.py` (stages check → gradinit → train → baseline → report; resumable; `--quick`; `--steps` and `--tag` added Nov 21).

**Setup:**
- Data: sklearn digits 3 vs 8, the same split as S2/S2b (249 train / 108 test). **No PCA:** angle = π·pixel/16, with nothing fitted.
- Model: 16 qubits, qubit q owns 2×2 patch q. Upload 1 (RY top-left, RX top-right) → 2 blocks; upload 2 (RY bottom-left, RX bottom-right) → 8 blocks. 10 blocks in total, 320 parameters, output ⟨Z₀⟩, MSE, γ² = 1/80.
- The 2 + 8 split is needed because with 5 + 5 the readout's light cone missed qubits 6–10 from upload 2 (54/64 pixels reached). With 2 + 8, all 64 reach.
- Run: 129.7 min on Windows.

**Gradient at initialization:** Gaussian 8.81, uniform 0.058, zero 2.37 → **152×**.

| Opt | Init | Test acc at 100 | Test MSE at 0 → 100 |
|---|---|---|---|
| GD | Gaussian | 0.717 ± 0.019 | 1.479 → 0.779 ± 0.033 |
| GD | Uniform | 0.489 ± 0.071 (stuck) | 1.008 → 0.999 ± 0.009 |
| GD | Zero | 0.689 ± 0.032 | 1.958 → 0.858 ± 0.027 |
| Adam | Gaussian | 0.770 ± 0.038 | 1.479 → 0.681 ± 0.042 |
| Adam | Uniform | 0.770 ± 0.018 | 1.008 → 0.717 ± 0.027 |
| Adam | Zero | 0.719 ± 0.039 | 1.958 → 0.760 ± 0.032 |

**Paired difference, Gaussian minus another init:**
- vs uniform: GD −0.219 ± 0.024 (5 of 5); Adam −0.036 ± 0.054 (3 of 5).
- vs zero: GD −0.079 ± 0.053 (4 of 5); Adam −0.079 ± 0.062 (5 of 5).

**Baseline:** logistic regression on the 64 raw pixels: 99.1%.

**Findings:**
- Same qualitative story as S2b/S2d, but under-trained. GD + Gaussian levels off at about 0.78 (train MSE 0.77, underfitting: it needs a higher learning rate, not more steps). Adam is still improving at step 100.
- Gaussian and zero start *above* chance in MSE (1.48, 1.96) while their accuracy is at chance. Unlike S2b, Gaussian beats zero here.
- Caveat: Theorem 4.1 assumes the data enters only through the input state; re-uploading is an empirical extension.

**Status:** backup material, superseded by S2d. A 300-step Adam run is ready but not run (`python code/run_s2c.py --stages train report --opts adam --steps 300 --tag _adam300`).

**Files:** `results/s2c_{check.txt, gradinit_raw.csv, train.csv, baselines.csv, summary.csv, log.txt}`; `figures/s2c_training.png`, `figures/slides/slide_s2c.png` (with the "chance level" label since Nov 21).

---

## Nov 19, 2026 — S2b: 30-feature dense encoding (15 qubits)

Plan: `claude/s2b-dense-encoding-plan.md` (all steps done).

**Code changes:**
- `qnn.py`: `encoding="dense"` gives RY(PC q) then RX(PC 15+q) on qubit q. The default `"angle"` is unchanged and reproduces a stored S2 run to 1 × 10⁻¹⁶.
- `s2_gradsweep.py`, `s2_train.py`: new `--encoding` and `--tag` options. Dense runs write to new `s2b_*` files and are checkpointed at step level (parameters, optimizer state, mini-batch RNG state). A resumed run equals an uninterrupted one exactly.
- New scripts: `s2b_validate.py`, `s2b_baselines.py`, `plot_s2b.py`. `sanity_check.py` now covers S2b.

**Outputs:**
- `results/`: `s2b_validation.txt`, `s2b_baselines.csv`, `s2b_gradsweep_raw.csv`, `s2b_train_adam.csv`, `s2b_train_gd.csv`, `s2b_summary.csv`, `s2b_paired.csv`, `s2b_gradsweep_summary.csv`
- `figures/`: `s2b_training.{png,pdf}` (same layout as S2) and `s2b_dense_vs_angle.{png,pdf}` (S2 vs S2b)

**Setup:**
- 15 qubits, 30 PCA features (the first 12 are identical to S2's).
- 300 parameters, γ² = 1/80 (S = 1).
- lr 0.01, 100 steps, batch 16.
- Adam and GD, Gaussian/uniform/zero init, 5 seeds each (30 runs).
- About 166 s per run (1.12 s per batch-16 gradient).

### Validation (S2b-0): all 8 checks pass
- ⟨Z⟩ after RY(a)RX(b) = cos a · cos b, to 2 × 10⁻¹⁶.
- Broadcasting over the batch equals a per-image loop.
- The zero-init output is exactly cos(x_PC1) · cos(x_PC16), to 2 × 10⁻¹⁵.
- 300 parameters, γ² = 1/80.
- Backward compatibility with S2.

### Classical baselines (S2b-1), test set
| Model | Test accuracy | Test MSE |
|---|---|---|
| Logistic regression, 12 features (S2 input) | 0.981 | 0.099 |
| Logistic regression, 30 features (S2b input) | 0.981 | 0.094 |
| Rule cos(x_PC1) = untrained S2 QNN | 0.861 | 0.339 |
| Rule cos(x_PC1) · cos(x_PC16) = untrained S2b QNN | **0.509** (chance) | 1.072 |

**Blind spot:** 24% of the RY-slot values (8–30% per qubit) have |cos a| < 0.2, so the RX feature on that qubit is nearly hidden for those images.

### Gradient at initialization (S2b-2), 15 qubits, E‖∇MSE‖²
| Init | S2, 12 qubits | S2, 14 qubits | **S2b, 15 qubits** |
|---|---|---|---|
| Gaussian | 6.49 | 8.58 | **12.74** |
| uniform | 0.091 | 0.086 | **0.0405** |
| zero | 0.50 | 0.95 | **28.2** |
| Gaussian / uniform | 71× | 100× | **314×** |

### Training (S2b-3), mean ± std over 5 seeds, with S2 for comparison
| Opt | Init | S2b test acc at 0 → 100 | S2b test MSE at 0 → 100 | S2b steps to test MSE ≤ 0.35 | S2 final test MSE |
|---|---|---|---|---|---|
| Adam | Gaussian | 0.437 → 0.911 ± 0.014 | 1.208 → **0.305 ± 0.008** | 38 (5 of 5 runs) | 0.251 |
| Adam | uniform | 0.424 → 0.917 ± 0.011 | 1.007 → **0.348 ± 0.048** | 73 (3 of 5 runs) | 0.273 |
| Adam | zero | 0.509 → 0.913 ± 0.008 | 1.072 → 0.305 ± 0.006 | 28 (5 of 5) | 0.260 |
| GD | Gaussian | 0.437 → 0.893 ± 0.011 | 1.208 → **0.348 ± 0.010** | 78 (4 of 5) | 0.281 |
| GD | uniform | 0.424 → **0.624 ± 0.156** | 1.007 → **0.968 ± 0.053** | never | 0.921 |
| GD | zero | 0.509 → 0.883 ± 0.005 | 1.072 → 0.354 ± 0.002 | never (ends at 0.354) | 0.289 |

Paired difference in final test MSE, Gaussian minus another init, with the same mini-batches per seed:

| | vs uniform | vs zero |
|---|---|---|
| Adam | −0.043 ± 0.042; Gaussian better in 4 of 5 (S2: −0.022, 5 of 5) | 0.000 ± 0.006 |
| GD | **−0.620 ± 0.063; 5 of 5** (S2: −0.639) | −0.006 ± 0.011 |

### Findings
1. **The head-start confound of S2 is gone, and the trainability result holds.** With two features per qubit, the untrained model outputs cos(x₁) · cos(x₁₆), which is at chance (50.9%). All three inits now start at 42–51% test accuracy and test MSE 1.0–1.2. Gaussian and zero init still train quickly. So the S2 advantage is **trainability**, not just a lucky starting function.
2. **The barren plateau is stronger at 15 qubits:** uniform's gradient is 0.0405 (S2 at 14 qubits: 0.086), and the Gaussian/uniform ratio is 314× (S2: 100×).
3. **GD: uniform init still fails completely.** Test MSE goes from 1.007 to only 0.968, its batch gradient stays around 0.06–0.08 for all 100 steps, and test accuracy is 0.62 ± 0.16. Gaussian reaches 0.348, and is better in 5 of 5 seeds.
4. **Adam: it still mostly rescues uniform, but less reliably than at 12 qubits.** The MSE gap doubles (0.043 vs 0.022), uniform's spread across seeds is 6× larger (std 0.048 vs 0.008), and only 3 of 5 uniform runs reach MSE ≤ 0.35 (in 73 steps, vs 38 for Gaussian). Final *accuracy* is the same (0.917 vs 0.911), so the gap shows in MSE, not accuracy.
5. **30 features do not improve accuracy.** Logistic regression gets 98.1% with both 12 and 30 features. The Gaussian/Adam QNN gets 0.911 (S2b) vs 0.931 (S2). Likely reasons: training starts from chance instead of 86%, 100 steps may not be enough, and the blind spot. This doesn't affect the initialization question.
6. **Zero init ≈ Gaussian** (paired difference 0.000 ± 0.006 with Adam). The data encoding breaks the zero-gradient symmetry, and zero's initial gradient (28.2) is even larger than Gaussian's.

**Hypotheses from the plan:**
- **H1 (gradient):** ✅ confirmed.
- **H2 (GD):** ✅ confirmed.
- **H3 (Adam at 15 qubits):** partly. The gap widens and uniform becomes unreliable, but Adam still mostly rescues it.
- **H4 (accuracy):** ✗. More features didn't help classically or quantumly.

**Status (Nov 22):** in the ML-focus deck, S2b moved to backup (slide 17); S2d replaces it on the main slides.

---

## Nov 17, 2026 — Optional extensions: Adam under device noise, E4 shot cost

New code: `e4b_train.py --opt adam` (Adam state is checkpointed; a resumed run equals an uninterrupted one exactly, and the GD path is unchanged to 7 × 10⁻¹⁵), `plot_e4b_adam.py`, `e4_shots.py`, `plot_e4.py`. `sanity_check.py` now covers both.

### E4b-Adam: does Adam close the gap under device noise?
Setup: FakeManilaV2, N = 5, blocks {2, 4, 6, 8}, Adam with lr 0.01, 100 steps, Gaussian/uniform × 3 seeds plus zero (1 run), noise on/off. 56 runs. These are compared with the GD runs of the main E4b grid, which share the same starting points. Output: `results/e4b_adam_runs_a1.csv`, `results/e4b_adam_runs_a2.csv`, `results/e4b_adam_summary.csv`, `figures/e4b_gd_vs_adam_5q.{png,pdf}`.

| Blocks | Final noisy loss, GD (G / U / Z) | Final noisy loss, Adam (G / U / Z) | Gap G − U, GD → Adam | Noiseless energy of params trained with noise, Adam (G / U) | Noise off, Adam (G / U) |
|---|---|---|---|---|---|
| 2 | −4.47 / −4.10 / −4.59 | −4.53 / −4.41 / −4.47 | −0.37 → −0.11 | −5.67 / −5.65 | −5.68 / −5.67 |
| 4 | −4.16 / −3.48 / −4.25 | −4.23 / −3.84 / −4.36 | −0.68 → −0.39 | −6.53 / −6.74 | −6.83 / −6.96 |
| 6 | −3.57 / −1.98 / −3.64 | −3.69 / −2.84 / −3.78 | −1.59 → −0.85 | −6.60 / **−7.20** | −7.10 / −7.36 |
| 8 | −3.19 / −1.00 / −3.25 | **−3.39 / −1.73** / −3.10 | −2.19 → **−1.66** | −6.88 / **−7.37** | −7.31 / −7.64 |

**Findings:**
1. **Adam narrows the gap under device noise but does not close it.** At 8 blocks Gaussian is still 1.66 lower in noisy loss (GD: 2.19). Gaussian is better at every depth with both optimizers. This differs from E2/S2 (no device noise), where Adam largely closed the gap.
2. **With Adam the failure mode of uniform init changes.** Under GD, uniform init *fails to train*: its parameters are also poor without noise (−5.53 at 8 blocks). Under Adam, uniform's parameters are actually *better without noise* (−7.37 vs Gaussian −6.88), yet its noisy energy is much worse (−1.73 vs −3.39). So uniform finds a good noiseless solution that is **fragile under device noise**: noise costs it 5.6 at 8 blocks, against 3.5 for Gaussian. Gaussian stays near the identity, which keeps each term's light cone small, so fewer noisy gates affect it. This supports the plan's light-cone hypothesis for E4b.
3. **The take-away for the slides:** the Gaussian advantage under device noise has two parts, trainability (visible with GD) and noise robustness of the solution reached (visible with Adam).
4. **Zero init with Adam and no noise is again the round-off artifact, and it is worse than with GD:** Adam normalizes the ~10⁻²⁸ gradients, so these runs escape at every depth ≥ 4 blocks. They are excluded.

### E4: shot cost to reach a target energy (the hardware axis)
Setup (plan E4): N = 8, 4 blocks (P = 64; Gaussian γ² = 1/64), E₀ = −13.500. GD with lr 0.01 on finite-shot parameter-shift gradients (paper Eq. 2), 200 steps. H is measured in 3 bases (XX, YY, ZZ groups), so each step costs 3(2P + 1) = **387 circuit executions** × S shots. Shots are simulated exactly by multinomial sampling of each circuit's measurement distribution (no device noise). The exact energy matches PennyLane to 4 × 10⁻¹⁶. S ∈ {exact, 100, 1,000, 10,000}, Gaussian/uniform/zero, 3 seeds; 34 runs. Targets: 70% of E₀ (−9.45) and 80% of E₀ (−10.80), judged on the exact energy of the current parameters. Output: `results/e4_shots_runs.csv`, `results/e4_summary.csv`, `figures/e4_shot_cost.{png,pdf}`.

| Init | Steps to 70% (any S) | Shots to 70%, S = 100 / 1,000 / 10,000 | Steps to 80% | Shots to 80% at S = 1,000 | Final exact energy (200 steps) |
|---|---|---|---|---|---|
| Gaussian | **15** | 0.62 M / **6.3 M** / 62 M | 73–80 | 29.5 M | −11.60 ± 0.06 |
| uniform | **55–61** | 2.18 M / **24.0 M** / 231 M | 128–153 | 57.3 M | −11.04 ± 0.18 |
| zero (with shot noise) | 22–24 | 0.88 M / 9.8 M / 97 M | 94–99 | 38.8 M | −11.30 to −11.38 |
| zero (exact) | never (stuck at +7) | — | never | — | 7.00 |

**Findings:**
1. **Gaussian init needs about 3.8× fewer shots to reach 70% of E₀** at every shot budget: 6.3 M vs 24.0 M at 1,000 shots per circuit, i.e. **about 18 M shots saved**. To 80% the saving is about 1.9× (29.5 M vs 57.3 M).
2. **The number of steps barely depends on S:** 100 shots per circuit already trains as fast as exact gradients at this size, because the gradients (norm 3–28) are much larger than the shot noise. So the total shot cost scales linearly with S, and the cheapest budget tested (100 shots) wins: 0.62 M shots for Gaussian. This is consistent with Corollary 4.3 (few measurements suffice when the gradient is large). Caveat: at larger N, where uniform's gradients become very small (E1), uniform would also need *more* shots per step, so its shot cost would grow faster. That is not tested here.
3. **Zero init is stuck forever with exact gradients, but shot noise alone breaks the symmetry.** It then reaches 70% in 22–24 steps, the shot-noise analogue of the paper's gradient-noise escape.
4. **Hardware numbers for the slides:** 387 circuit executions per step; Gaussian reaches 70% of E₀ in about 5,900 circuit executions vs about 22,600 for uniform.

---

## Nov 9, 2026 — Shared code, E0, E1, E2, S2, E4b

### Code (`Project/code/`)
| File | Purpose |
|---|---|
| `hamiltonians.py` | Heisenberg open chain (Eq. 10), single `Z_iZ_j`, exact ground energy |
| `ansatz.py` | 10 × (CZ ring → RX → RY) ansatz, `theorem_L = 2·blocks − 2`, QNode factory |
| `inits.py` | Gaussian γ² = 1/(4S(L+2)) (with `var_mult` for E3), uniform [0, 2π], zero |
| `train.py` | GD/Adam (PennyLane-equivalent), optional N(0, σ²) gradient noise; CLI for single E2 runs |
| `e0_validate.py` | E0 checks → `results/e0_validation.txt` |
| `e1_gradnorm.py`, `plot_e1.py` | E1 sweep → `results/e1_*.csv`, `figures/e1_gradnorm.{png,pdf}` |
| `e2_heisenberg.py`, `plot_e2.py` | E2 grid → `results/e2_*.csv`, `figures/e2_training.{png,pdf}` |
| `qnn.py` | S2 classifier: data (digits 3 vs 8, PCA, [0, π] scaling), model with batch broadcasting, MSE, metrics |
| `s2_gradsweep.py`, `s2_train.py`, `plot_s2.py` | S2 sweep and training → `results/s2_*.csv`, `figures/s2_gradsweep.*`, `figures/s2_training.*` |
| `noisy.py` | E4b: Qiskit ansatz, transpile once to a fake backend, Aer EstimatorV2 (density matrix with noise; statevector without), batched parameter-shift gradient |
| `e4b_train.py`, `plot_e4b.py` | E4b training grid, checkpointed at step level → `results/e4b_runs*.csv`, `results/e4b_summary.csv`, `figures/e4b_noise_<backend>_<N>q.{png,pdf}` |
| `sanity_check.py` | Completeness, headline-number and compile checks → `results/sanity_check.txt` |

*Added later: `s2c_reupload.py`, `run_s2c.py` (Nov 21); `get_mnist.py`, `mnist_data.py`, `run_s2d.py`, `noisy_qnn.py`, `run_s3c.py`, `ansatz_screen.py`, `draw_vqc.py` (Nov 21–22).*

Ran in the Linux shell on Kazi's laptop (PennyLane 0.42.3, scikit-learn 1.7.2, Qiskit 2.6.2, qiskit-aer 0.17.2, qiskit-ibm-runtime 0.52.0, Python 3.10, 2 cores). The Windows venv has PennyLane 0.45.1, Qiskit 2.6.1 and qiskit-aer 0.18.2 (Python 3.14); the Nov 21–22 runs used Windows. Long jobs on the Linux side ran in chunks of under 3 minutes per shell call. Every experiment script is resumable.

### E0: all 11 checks pass
- Lemma B.1: E[⟨Z⟩²] = 0.97561 ± 0.00011 (exact 0.97561). The wrong convention gives 0.99379, so it's clearly distinguishable.
- E₀ = −17.03214 (N = 10) and −25.66768 (N = 15). There are 300 parameters and L = 18. Zero init gives ⟨H⟩ = 14 and a gradient of exactly 0.
- The adjoint gradient matches finite differences (6.5 × 10⁻¹⁰) and the paper's Eq. (2) shift rule (1.8 × 10⁻¹⁵).
- Regression against the Nov 5 smoke test: 385.63 vs 385.6.

### E1: gradient at initialization vs qubits and depth
Grid: N ∈ {4, …, 14} × blocks ∈ {2, 5, 10, 20} × observable {H, Z₁Z₂} × init (100 draws each; zero init 1 draw). Total machine time was about 6 min.

**Uniform init shows a barren plateau that gets steeper with depth.** Per-qubit decay factor of the per-parameter E[g²], from a log-linear fit over N = 4–14:

| Blocks (L) | H | Z₁Z₂ |
|---|---|---|
| 2 (2) | 1.02 (no decay) | 0.87 |
| 5 (8) | 0.90 | 0.77 |
| 10 (18) | 0.70 | 0.60 |
| 20 (38) | **0.57** | **0.50 ≈ 2^−N** |

At 10 blocks the decay levels off between 12 and 14 qubits. That suggests 10 blocks isn't deep enough to look fully random at that width; at 20 blocks the decay continues.

**Gaussian init has no decay in N.** The factor is about 1.0 per qubit. For Z₁Z₂ the total ‖∇f‖² is flat in N: about 3.4, 8.7, 17 and 33 at 2, 5, 10 and 20 blocks.

**Gaussian/uniform ratio of the per-parameter E[g²] at N = 14:**

| Blocks | 2 | 5 | 10 | 20 |
|---|---|---|---|---|
| H | 2.4× | 9.1× | 68× | **586×** |
| Z₁Z₂ | 3.0× | 11.6× | 96× | **610×** |

(The slides say ~590×, matching the 586× in the slide figure.)

**Theorem 4.1 holds, with a lot of room to spare.** For Z₁Z₂, even the *minimum* over 100 draws on the measured qubits (0.07–8) is above the bound (7.8 × 10⁻³ down to 1.5 × 10⁻⁴). The mean is 4–5 orders of magnitude above it. The bound shrinks with L, but the measured gradient *grows* with L, so the bound is loose.

**Zero init:** the gradient is exactly 0 in every cell.

**Hardware axis:** at N = 14 an adjoint gradient takes 0.021, 0.047, 0.089 and 0.178 s at 2, 5, 10 and 20 blocks. Time is linear in the parameter count.

### E2: Heisenberg training, reproducing Fig. 2
Setup: N = 15, 10 blocks, lr 0.01, 100 iterations. The grid is {GD, Adam} × {exact, noise variance 0.01} × 3 inits × 5 seeds = 60 runs, about 22 s each. Each seed's initial point is shared across settings. Plots show mean ± 1 std. **The figure matches Fig. 2 panel by panel.**

| Opt | Noise | Init | ‖∇f‖ at start | f at 10 | f at 100 (± std) | Iters to −20 |
|---|---|---|---|---|---|---|
| GD | 0 | Gaussian | 27.9 | −19.0 | −22.85 ± 0.20 | **16.8** |
| GD | 0 | uniform | 3.4 | −1.2 | −21.77 ± 0.31 | **71.4** |
| GD | 0 | zero | 0 | 14.0 | 14.00 (stuck) | — |
| GD | 0.01 | Gaussian | 27.9 | −19.0 | −22.86 ± 0.21 | 16.8 |
| GD | 0.01 | uniform | 3.4 | −1.2 | −21.73 ± 0.49 | 72.8 |
| GD | 0.01 | zero | 0 | −18.0 | −22.38 ± 0.07 | 18.0 |
| Adam | 0 | Gaussian | 27.9 | −13.1 | −22.97 ± 0.29 | 31.8 |
| Adam | 0 | uniform | 3.4 | −4.3 | **−23.50 ± 0.22** | 39.2 |
| Adam | 0.01 | Gaussian | 27.9 | −13.1 | −22.94 ± 0.34 | 31.8 |
| Adam | 0.01 | uniform | 3.4 | −3.8 | −23.24 ± 0.36 | 41.2 |
| Adam | 0.01 | zero | 0 | −12.2 | −22.36 ± 0.16 | 39.6 |

(Adam with zero init and exact gradients is stuck at 14, as with GD.) Against Fig. 2(a,c): Gaussian GD gives −19.0 at 10 and −22.85 at 100 (paper: about −19 and −22.8); uniform GD gives −21.8 at 100 (paper: about −20).

**Findings:**
- With GD, Gaussian reaches −20 about 4.3× faster than uniform.
- With Adam, Gaussian reaches −20 first, but uniform ends lower at 100 iterations. The paper's Fig. 2(e) shows the same crossover near iteration 40.
- Zero init escapes only with noise, then tracks Gaussian.
- Noise of variance 0.01 barely matters.
- No run gets within 1.0 of E₀ in 100 iterations (gaps of 2.2–3.9), so f ≤ −20 is used as the speed metric. Measuring within-1.0 would need the 500-iteration extension.

### S2: QNN classifier (digits 3 vs 8)
Setup: 249 training and 108 test images. The input is PCA to N features scaled to [0, π], encoded with RY. The model is 10 blocks of the ansatz with output ⟨Z₀⟩ and MSE loss on ±1 labels. Gaussian variance γ² = 1/80 (S = 1).

**Gradient sweep:** N = 4–14, 100 draws (zero: 10), each draw with a fresh batch of 16. Values are E‖∇MSE‖².

| N | 4 | 6 | 8 | 10 | 12 | 14 |
|---|---|---|---|---|---|---|
| Gaussian | 7.78 | 6.98 | 7.10 | 6.57 | 6.49 | 8.58 |
| uniform | 7.34 | 2.10 | 0.548 | 0.171 | 0.091 | 0.086 |
| zero | 1.39 | 0.72 | 1.01 | 0.95 | 0.50 | 0.95 |
| Gauss/uniform | 1.1× | 3.3× | 13× | 39× | **71×** | **100×** |

- Uniform falls 80× from 4 to 12 qubits (fitted factor 0.63 per qubit) and levels off at 12–14, as in E1 at 10 blocks. Gaussian stays flat (1.00 per qubit).
- Same order as the Nov 5 feasibility numbers (a 65× fall and a 147× ratio, from only 5 draws).
- **Zero init has a nonzero gradient here**, unlike Heisenberg: the data encoding breaks the symmetry.

**Training:** N = 12, 240 parameters, lr 0.01, 100 steps, batch 16, 3 inits × 5 seeds, Adam (the plan) plus GD (extension). Within a seed, all inits see the same mini-batches, so comparisons are paired. About 61 s per run. Values are mean ± std over 5 seeds.

| Opt | Init | Test acc at 0 | Test MSE at 0 | Test acc at 100 | Test MSE at 100 | Train MSE at 100 | Steps to test MSE ≤ 0.30 |
|---|---|---|---|---|---|---|---|
| Adam | Gaussian | 0.843 | 0.622 | **0.931 ± 0.021** | **0.251 ± 0.015** | 0.206 | 18 |
| Adam | uniform | 0.422 | 1.011 | 0.911 ± 0.014 | 0.273 ± 0.023 | 0.214 | 55 (4 of 5 runs) |
| Adam | zero | 0.861 | 0.339 | 0.919 ± 0.025 | 0.260 ± 0.012 | 0.210 | 12 |
| GD | Gaussian | 0.843 | 0.622 | 0.906 ± 0.008 | 0.281 ± 0.013 | 0.219 | 62 |
| GD | uniform | 0.422 | 1.011 | **0.804 ± 0.119** | **0.921 ± 0.048** | 0.913 | never |
| GD | zero | 0.861 | 0.339 | 0.898 ± 0.000 | 0.289 ± 0.005 | 0.222 | 58 |

Paired difference in final test MSE, Gaussian minus another init (negative means Gaussian is better):

| Opt | vs uniform | vs zero |
|---|---|---|
| Adam | −0.022 ± 0.009; Gaussian better in 5 of 5 seeds | −0.009 ± 0.008; 4 of 5 |
| GD | **−0.64 ± 0.05; 5 of 5** | −0.008 ± 0.009; 3 of 5 |

**Findings:**
- **With GD, uniform init barely trains:** test MSE goes from 1.01 to 0.92 in 100 steps, and its batch gradient stays around 0.1–0.2. Gaussian reaches 0.28. This is the barren plateau showing up as a training failure on an ML task.
- **Adam again narrows the gap**, as in E2. Uniform catches up by about step 50 and ends only 0.022 worse in test MSE, though Gaussian is still better in 5 of 5 seeds.
- **A caveat to state in the report:** a near-identity circuit outputs roughly cos(x₀), i.e., a classifier on the first PCA feature, which already gets 86% test accuracy. So Gaussian and zero init start with a *useful function* as well as large gradients. Gaussian and zero end statistically indistinguishable. **S2b (Nov 19) and S2d (Nov 21) remove this caveat:** with dense encoding all inits start at chance, and the result still holds.
- **Accuracy and MSE can disagree.** For example, GD uniform seed 3 reaches 0.972 accuracy but an MSE of 0.842. Use MSE as the primary metric.

### E4b / S3: noisy hardware simulation (main contribution)
**Setup:** Heisenberg VQE, GD with lr 0.01, 100 steps. Exact density-matrix expectations with the fake backend's noise model (gate errors, T1/T2, readout, real connectivity and SWAPs); no shot noise. Gradients use the parameter-shift rule (paper Eq. 2), with 2P + 1 circuits per step.
- FakeManilaV2: N = 5 (E₀ = −7.712), blocks {1, 2, 3, 4} (plan core) plus {6, 8} (extension).
- FakeNairobiV2: N = 7 (E₀ = −11.345), blocks {2, 3}.
- Inits: Gaussian, uniform and zero; noise on and off; seeds 0–2. Zero init uses seed 0 only, because it is deterministic. Noise-on and noise-off runs of the same seed share their starting point. 116 runs in total.

**Validation:**
- Noiseless Qiskit on the transpiled circuit equals PennyLane to 10⁻¹⁵ (energy and gradient).
- Re-running the Nov 5 depth sweep reproduces the plan's E4b table to every printed digit (`results/noise_depth_sweep_FakeManilaV2_5q_scale2.csv`).

**N = 5, FakeManilaV2.** Mean over 3 seeds; the first two value columns show Gaussian / uniform / zero.

| Blocks | 2-qubit gates | Final noisy loss, noise on | Final loss, noise off (G / U) | Noiseless energy of params trained with noise (G / U) | Noise penalty (G / U) | ‖∇f‖² at init, noise on (G / U) |
|---|---|---|---|---|---|---|
| 1 | 17 | −3.50 / −3.49 / −3.57 | −3.79 / −3.84 | −3.83 / −3.82 | −0.04 / 0.02 | 12.2 / 15.0 |
| 2 | 34 | −4.47 / −4.10 / −4.59 | −5.68 / −5.32 | −5.57 / −5.27 | 0.11 / 0.05 | 27.1 / 6.7 |
| 3 | 57 | −4.52 / −4.00 / −4.53 | −6.58 / −6.64 | −6.37 / −6.29 | 0.20 / 0.35 | 26.8 / 5.2 |
| 4 | 74 | −4.16 / −3.48 / −4.25 | −6.89 / −6.89 | −6.43 / −6.36 | 0.46 / 0.54 | 45.9 / 5.6 |
| 6 | 114 | −3.57 / **−1.98** / −3.64 | −7.05 / −7.17 | −6.54 / −5.99 | 0.50 / **1.18** | 44.1 / 2.4 |
| 8 | 154 | **−3.19 ± 0.10 / −1.00 ± 0.13** / −3.25 | −7.23 / **−7.54** | **−6.70 ± 0.005 / −5.53 ± 0.46** | 0.53 / **2.01** | 38.7 / 1.5 |

The noise penalty is the noiseless energy of the parameters trained with noise, minus the final energy of the noise-off run.

**N = 7, FakeNairobiV2:**

| Blocks | 2-qubit gates | Final noisy loss, noise on (G / U / Z) | Final loss, noise off (G / U) | Noiseless energy of params trained with noise (G / U) | Noise penalty (G / U) | ‖∇f‖² at init, noise on (G / U) |
|---|---|---|---|---|---|---|
| 2 | 41 | −6.56 ± 0.03 / −5.94 ± 0.54 / −6.57 | −8.60 / −8.08 | −8.45 / −7.70 | 0.15 / 0.38 | 60.0 / 10.1 |
| 3 | 63 | −6.50 ± 0.05 / −5.70 ± 0.35 / −6.37 | −9.32 / −8.93 | −9.10 / −8.50 | 0.22 / 0.43 | 35.6 / 10.6 |

**Findings (the headline for the slides and report):**
1. **Without noise, at 5 qubits, initialization barely matters.** Uniform even ends slightly lower at 6–8 blocks (−7.54 vs −7.23 at 8 blocks), because barren plateaus haven't set in at N = 5.
2. **With device noise, a Gaussian advantage appears and grows with depth.** The gap in final noisy loss (Gaussian minus uniform) goes from 0.0 at 1 block to 0.37 at 2, 0.52 at 3, 0.68 at 4, 1.59 at 6 and **2.19 at 8 blocks**. It is consistent across seeds: at 8 blocks the Gaussian std is 0.10 and the uniform std 0.13. *Noise reverses the noiseless ranking at depth.*
3. **Gaussian-trained parameters are more robust to noise.** Evaluated without noise, they lose only 0.46–0.53 relative to noiseless training at 4–8 blocks, while uniform loses up to 2.01. At 8 blocks Gaussian runs are also far more consistent (std 0.005 vs 0.46).
4. **Gaussian degrades gracefully with depth; uniform collapses.** Under noise, Gaussian's final loss goes from −4.5 (2–3 blocks) to −3.2 (8 blocks); uniform's goes from −4.1 to −1.0. For both, the best depth under noise is 2–3 blocks: the noise-induced barren plateau (Wang et al. 2021) sets a depth optimum.
5. **Gradients at init agree with the Nov 5 sweep.** With noise, the Gaussian/uniform ratio is 8×, 18× and 25× at 4, 6 and 8 blocks, while it stays around 2–5× without noise.
6. **The 7-qubit results agree.** Gaussian beats uniform with and without noise, the gap under noise is larger (0.62 and 0.80), Gaussian's seed spread is about 10× smaller, and the noise penalty is about half.
7. **Zero init with device noise behaves like Gaussian, after a delay.** The exact zero-gradient symmetry is broken by the non-unital noise (T1, readout); the initial gradient is about 10⁻³ to 10⁻². The loss sits on a plateau for about 15–20 steps (8 blocks at 5 qubits; 7 qubits) and then drops to Gaussian's level. This is the device-noise analogue of the paper's "variance accumulation" with gradient noise.

**Caveats:**
- **Zero init without noise in Qiskit is a numerical artifact.** It should stay at f = N − 1 forever. In the transpiled circuit the gradient is about 10⁻³⁰ to 10⁻²⁷ (round-off), and GD amplifies it exponentially away from the saddle. It escapes at ≥ 4 blocks (5 qubits) after about 40–60 steps. Those runs are excluded from the comparisons and plots; PennyLane gives an exact 0.
- **Scope:** one backend per size, one transpile seed/layout, 3 seeds, GD only (Adam added Nov 17, above), 100 steps (not converged), no shot noise, gradients at N ≤ 7 (no barren plateau from width).
- **Wall times are not clean hardware numbers:** most runs ran two processes in parallel on 2 cores. For the hardware axis use the gate counts and circuit evaluations: 2P + 1 per step, e.g. 161 per step and 16,100 per run at 8 blocks with 5 qubits. Standalone times: about 1.8 s per noisy gradient at 5 qubits / 8 blocks, and 3.1 s at 7 qubits / 3 blocks.

**Novelty framing (from the plan's Nov 5 check, still to verify on Google Scholar):** to our knowledge, this is the first test of Zhang et al.'s depth-scaled Gaussian rule under calibrated device noise. Contrast with Shen et al. (arXiv:2611.04198), which uses depolarizing noise and a small-angle uniform start.

### Sanity check (Nov 9; extended Nov 17 and Nov 19)
**All files are present and every grid is complete:**
- Nov 9: E1 9,648 draws, E2 60 runs, S2 1,260 draws + 30 runs, E4b 116 runs.
- Nov 17: E4b-Adam 56 runs, E4 34 runs.
- Nov 19: S2b 210 draws + 30 runs, plus the S2b validation file.
- (Nov 21–22, own checks: S2c 210 draws + 30 runs; S2d 210 draws + 30 runs; S3c 36 runs; ansatz screen 280 draws + 21 runs.)

**Results reproduce:** the headline numbers recomputed from raw data match. E0, plus one run from each of E1, E2, S2 and E4b, re-run from scratch, match the stored data to ≤ 10⁻¹³. Details in `results/sanity_check.txt`.

---

## Where each result is used (ML-focus deck DAHbnNgW7_Y, Nov 22)
| Slide | Result |
|---|---|
| 6 | E1 |
| 7 | E2 |
| 8–9 | S2d (classifier setup + results) |
| 10 | E4b |
| 11 | E4b-Adam (+ one S3c line) |
| 12 | E4 |
| 17 (backup) | S2b |
| 18–21 (backup) | S2 vs S2b, E4b 7 qubits, Theorem 4.1 bound, angle convention |
| 22 (backup) | S3c |
| 23 (backup) | Ansatz screen |

**Not planned:** E2 at 500 iterations, S2 at 20 blocks, the S2c 300-step run (optional). **Report:** starts after the Dec 3 presentation.
