# Report Outline: every paragraph, what goes in it

**Gaussian Initialization for Quantum Neural Networks: Reproduction and Extensions**
ENGI 9882 final report, IEEE Transactions template, 6 pages including references. Due Mon Dec 7.

How to use this file:
- **The paragraphs are listed in the order we write them** (Dec 6), not the order they appear in the report. Each step says where the paragraph goes. Methodology and Conclusion come first, then Results, Problem Setting, Related Work, Introduction, and the abstract last. Lead-ins are written after the paragraphs they introduce.
- One block per paragraph. Each block gives the paragraph's **job** in the story, its **key points**, the **numbers** (checked against the result files), the **citations**, and the **hand-off** line that leads into the next paragraph.
- Write the paragraph, then send it to Claude to polish. Tick the box when it's in Overleaf.
- Word counts are targets. The whole text must stay near **3,400 words**, or the report goes past 6 pages (space test, Dec 5).
- Style: formal IEEE register, short separate sentences, one idea per sentence. Define each term at first use. Use the fixed vocabulary in `REPORT_PLAN.md` §2 (for example "noisy hardware simulation", "block", "squared gradient norm at initialization").
- What we can and can't claim: `REPORT_PLAN.md` §3. Every comparison is "in k of n seeds". No significance claims.

---

## The narrative arc

The report tells one story: **a guarantee on paper, tested against practice, one realistic condition at a time.**

| Act | Where | What the reader learns |
|---|---|---|
| **Setup: the problem** | I-P1 | VQCs lose their gradient as they grow wider. Where training starts decides whether it can succeed. |
| **The promise** | I-P2, IV-B | A depth-scaled Gaussian initialization comes with a proof that the starting gradient survives. |
| **The question** | I-P3, II-P4 | A proof about the starting gradient is not a promise about training. Does it hold under the conditions a practitioner meets? |
| **Rising action: five stress tests, each more realistic** | V-B → V-G | 1. Check the guarantee itself (V-B). 2. Reproduce the paper's success (V-C). 3. Move to a real ML task (V-D). 4. Add device noise (V-E). 5. Count the hardware cost (V-F). |
| **Climax: the strongest result** | V-E, V-G | Under noise the advantage *grows* with depth, and Adam, the obvious fix, cannot remove it. |
| **Twist: the limit** | V-H | The benefit belongs to the paper's circuit. It does not transfer to every design. |
| **Resolution** | VI | A useful default for the circuit family it was derived for, with a known scope, not a universal remedy. |

**Rule for every Results subsection:** open with the question it answers, say what we ran, point to the figure, give the numbers, state the answer in one sentence, then raise the next question. That last sentence is what carries the story forward.

---

## Writing order at a glance

| Step | Paragraph | Goes in | Words |
|---|---|---|---|
| 1 | IV-A-P1 | IV. Methodology › A. Model and Losses | 120 |
| 2 | IV-B-P1 | IV. Methodology › B. Gaussian Initialization | 110 |
| 3 | IV-B-P2 | IV. Methodology › B. Gaussian Initialization | 120 |
| 4 | IV-C-P1 | IV. Methodology › C. Training and Gradient Estimation | 110 |
| 5 | IV-Lead-in | IV. Methodology | 25 |
| 6 | VI-P1 | VI. Conclusion | 150 |
| 7 | V-A-P1 | V. Simulation Results › A. Simulation Settings | 130 |
| 8 | V-A-P2 | V. Simulation Results › A. Simulation Settings | 120 |
| 9 | V-B-P1 | V. Simulation Results › B. Gradient Magnitude at Initialization | 200 |
| 10 | V-C-P1 | V. Simulation Results › C. Training on the Heisenberg Task | 200 |
| 11 | V-D-P1 | V. Simulation Results › D. Training the VQC Classifier | 100 |
| 12 | V-D-P2 | V. Simulation Results › D. Training the VQC Classifier | 150 |
| 13 | V-E-P1 | V. Simulation Results › E. Robustness to Device Noise | 150 |
| 14 | V-E-P2 | V. Simulation Results › E. Robustness to Device Noise | 120 |
| 15 | V-F-P1 | V. Simulation Results › F. Measurement and Wall-Clock Cost | 150 |
| 16 | V-G-P1 | V. Simulation Results › G. Interaction with Adaptive Optimizers | 150 |
| 17 | V-H-P1 | V. Simulation Results › H. Dependence on Circuit Design | 110 |
| 18 | V-H-P2 | V. Simulation Results › H. Dependence on Circuit Design | 40 |
| 19 | V-Lead-in | V. Simulation Results | 40 |
| 20 | III-P1 | III. Problem Setting | 90 |
| 21 | III-P2 | III. Problem Setting | 100 |
| 22 | III-P3 | III. Problem Setting | 80 |
| 23 | III-Lead-in | III. Problem Setting | 30 |
| 24 | II-P1 | II. Related Work | 70 |
| 25 | II-P2 | II. Related Work | 80 |
| 26 | II-P3 | II. Related Work | 90 |
| 27 | II-P4 | II. Related Work | 60 |
| 28 | I-P1 | I. Introduction | 150 |
| 29 | I-P2 | I. Introduction | 130 |
| 30 | I-P3 | I. Introduction | 130 |
| 31 | I-Contributions | I. Introduction | 70 |
| 32 | Abstract | Abstract | 180 |
| 33 | Code availability, captions, keywords | end of report, figures | — |

---

## Part: IV. Methodology (~420 words, lead-in + 3 subsections, 5 paragraphs, Eqs. 1–6). **Verified Dec 6** against the paper notes (`claude/paper-explained-zhang2022.md`) and the code

*Methodology first: it fixes the notation and the promise every later section refers to.*

**Narrative job:** turn Section III's plain-language model into the formal object the theorem talks about, state the promise precisely (the rule and its guarantee), and say exactly what the promise does *not* cover. That last part sets up every extension in Section V.

**Fixed notation (use these and nothing else):**
- θ for the angles and P for the number of angles.
- N qubits, L rotation layers, and S for how many qubits a measured term acts on.
- f for the circuit output, ℒ for a loss, and ρ for a state.
- Z₁ is the Pauli Z on the first qubit (the figure uses this).
- Gate convention: R_P(θ) = e^{−iθP} (the original study's, no ½).

**Subsection: A. Model and Losses**

### Step 1 · IV-A-P1
*Goes in: IV. Methodology › A. Model and Losses*

- [ ] **Step 1 · IV-A-P1 (~120 words), Eqs. (1)–(3)**
  - **Job:** one equation covers both tasks, so the reader sees they are the same object.
  - **Key points:**
    - **General form, Eq. (1):** f(θ) = Tr[O V(θ) ρ_in V(θ)†]. You prepare ρ_in, run the circuit V(θ) of Section III, and measure O. This is the original study's Eq. (1); cite it.
    - **Gate convention:** rotations are R_P(θ) = e^{−iθP}, as in the original study. All variances below are in these units. (PennyLane and Qiskit use e^{−iθP/2}, so the code doubles every angle. Put that in V-A, not here.)
    - **Heisenberg task, Eq. (2):** ρ_in = |0…0⟩ and O = H = Σᵢ₌₁^{N−1} (XᵢXᵢ₊₁ + YᵢYᵢ₊₁ + ZᵢZᵢ₊₁), an open chain. The loss is ℒ = f, the energy. At N = 15, H has 42 terms, and the ground energy is E₀ = −25.67, from exact diagonalization.
    - **Classifier, Eq. (3):** ρ_in = ρ(x), the state that encodes image x. O = Z₁, so the output f(x; θ) ∈ [−1, 1]. The prediction is sign(f). The loss is the MSE against labels y = ±1: ℒ = (1/B) Σ (f(xᵦ; θ) − yᵦ)² over a batch of B images.
    - **Define S here:** the number of qubits one measured term acts on. S = 2 for every term of H, and S = 1 for Z₁.
  - **Hand-off:** S and the circuit depth decide the initialization.

**Subsection: B. Gaussian Initialization**

### Step 2 · IV-B-P1
*Goes in: IV. Methodology › B. Gaussian Initialization*

- [ ] **Step 2 · IV-B-P1 · The rule (~110 words), Eq. (4)**
  - **Key points:**
    - **Rule, Eq. (4):** θⱼ ~ N(0, γ²) independently, with γ² = 1/(4S(L+2)).
    - **L counts rotation layers before the last two.** Each block has two rotation layers (R_X then R_Y), so 10 blocks give 20 layers and L = 20 − 2 = 18. This matches the original study's "(S, L) = (2, 18)" and `ansatz.py` (L = 2·blocks − 2).
    - **Worked values:**
      - Heisenberg: γ² = 1/(4·2·20) = 1/160, so σ ≈ 0.079 rad. That's about 526× less variance than uniform on [0, 2π], whose variance is (2π)²/12 ≈ 3.29.
      - Classifier: γ² = 1/(4·1·20) = 1/80.
    - **Analogy:** like Xavier and He, the architecture sets the variance. A deeper circuit gets a narrower start.
    - **Intuition, one sentence:** small angles start every gate near the identity, so each measured term at first depends on only a few gates.
  - **Hand-off:** "The rule comes with a guarantee."

### Step 3 · IV-B-P2
*Goes in: IV. Methodology › B. Gaussian Initialization*

- [ ] **Step 3 · IV-B-P2 · The guarantee and what it leaves out (~120 words), Eq. (5)**
  - **Key points:**
    - **Theorem 4.1 of the original study, Eq. (5)**, for a single measured Pauli term σ acting on S qubits: E_θ‖∇_θ f‖² ≥ L / (S^S (L+2)^{S+1}) · Tr[σ′ ρ_in]². Here σ′ replaces each non-identity Pauli in σ by Z. The expectation is over the random initialization.
    - **No N appears.** The bound does not shrink as qubits are added.
    - **Heisenberg:** ρ_in = |0…0⟩ makes the trace factor 1, so the bound is 18/(4·20³) ≈ 5.6×10⁻⁴.
    - **⚠ Classifier: the factor is not 1.** It is ⟨Z₁⟩² of the encoded input, which depends on the image. So the rule fixes the variance, but the guaranteed level varies per input, at most 4.5×10⁻². Say this plainly. It's the first place the theory and our ML task part ways.
    - **Limit 1:** the bound falls like S^−S, so it needs local measurements. Both tasks use local terms.
    - **Corollary 4.3**, one sentence: with gradients estimated from finitely many measurements, the expected squared gradient stays within a (1 − ε) factor of the noiseless one, once the number of measurements is large enough. Our shot study (V-F) measures cost, not this inequality.
    - **Limit 2, end on it:** the guarantee concerns the noiseless gradient at the start of training. It says nothing about device noise, the optimizer, or other circuit designs.
  - **Hand-off:** these gaps are what Section V tests.

**Subsection: C. Training and Gradient Estimation**

### Step 4 · IV-C-P1
*Goes in: IV. Methodology › C. Training and Gradient Estimation*

- [ ] **Step 4 · IV-C-P1 (~110 words), Eq. (6)**
  - **Key points:**
    - **Parameter-shift rule, Eq. (6)**, in the gate convention above: ∂f/∂θⱼ = f(θ + (π/4)eⱼ) − f(θ − (π/4)eⱼ), where eⱼ shifts only angle j. It is exact, not a finite difference. This is the original study's Eq. (2); cite it, and Schuld 2019.
    - **Cost:** two circuit evaluations per angle. A step of the Heisenberg task measures 3 Pauli settings, so it costs 3(2P + 1) circuit evaluations, which is 387 for P = 64. Each evaluation is repeated over many shots.
    - **Updates:**
      - GD: θ ← θ − η∇ℒ.
      - Adam rescales each component by running estimates of its mean and size (β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸).
      - Learning rate η = 0.01 for both. Cite Kingma & Ba.
      - Both optimizers use the same gradients, so they cost the same per step.
    - **Key sentence for V-F:** the initialization changes the number of steps, not the cost of a step.
    - **How gradients are obtained, by run type:**
      - Noisy runs and the shot study use the parameter-shift rule.
      - Noiseless runs use exact simulator gradients (adjoint differentiation or backpropagation), which give the same values faster.
    - **Original study's noisy-gradient variant:** following that study, some Heisenberg runs add independent N(0, 0.01) noise to every gradient component.

**Corrections to the Dec 6 outline (now fixed above):**
1. **Parameter-shift formula.** It is ±π/4 with no ½ in our convention, not [f(θ+π/2) − f(θ−π/2)]/2 (that is PennyLane's convention). Mixing the two would make γ² inconsistent with Eq. (6).
2. **Theorem 4.1 has a trace factor**, Tr[σ′ρ_in]². It is 1 for Heisenberg, but data-dependent for the classifier. So "4.5×10⁻² for the classifier" is an upper value, not the bound.
3. **V-C:** `gnorm0` in `e2_summary.csv` is the **norm** (`plot_e2.py`: grad_norm = √grad_sq_norm). Squared, the Gaussian/uniform ratio is about (27.9/3.36)² ≈ 69×. Quote squared values everywhere.
4. Added the gate convention and the noisy-gradient variant, which the outline lacked.

### Step 5 · IV-Lead-in
*Goes in: IV. Methodology*

- [ ] **Step 5 · IV-Lead-in (~25 words)**
  - **Key points:** this section states the model and losses formally, then the initialization rule and its guarantee, then how gradients are computed and used.

---

## Part: VI. Conclusion (~150 words, 1 paragraph). **Claims checked Dec 6** against REPORT_PLAN §3

*Conclusion second, while the claims list is fresh: it pins down what Results must support.*

**Narrative job:** close the arc. Promise → tested → where it holds → where it stops → what's next. No numbers, no p-values, nothing new.

### Step 6 · VI-P1
*Goes in: VI. Conclusion*

- [ ] **Step 6 · VI-P1 (~150 words)**
  1. **Restate the question (1 sentence):** whether a guarantee on the starting gradient of a VQC translates into trainability under the conditions of practical use.
  2. **What held (2–3 sentences), each true as stated:**
     - The guarantee holds in simulation, and the original training results reproduce.
     - With gradient descent, Gaussian initialization makes a deep VQC classifier trainable where uniform initialization is not.
     - Under noisy hardware simulation of the Heisenberg task, its advantage grows with circuit depth, and it reaches a target energy with fewer measurement shots.
     - ⚠ Scope: the depth growth is shown on the **Heisenberg task**. On the noisy classifier the gap does not widen at 5 qubits.
  3. **Where it stops (2 sentences):**
     - Adam largely closes the gap in noiseless training, but not under noise.
     - The gradient benefit is tied to the circuit family the rule was derived for. Strongly entangling layers gain nothing.
     - ⚠ Don't write "Adam removes the advantage". Without noise, Gaussian still has lower classifier MSE than uniform in 5 of 5 seeds. "Largely closes" is accurate.
  4. **Take-away (1 sentence):** Gaussian initialization is a sound default for the circuit family it was derived for, especially with plain gradient descent or on noisy devices, but not a general remedy for barren plateaus.
  5. **Future work (1–2 sentences, directions only, each tied to a limitation stated in V-H):**
     - a real hardware run (we only simulated noise);
     - noisy simulation at more qubits (we stopped at 7);
     - initialization rules for other circuit families (from V-H);
     - richer readouts or encodings to close the gap to logistic regression (from V-D).
     - Write "will test" or "could extend". Never "will generalize".
  - **Don't:** repeat numbers from the abstract, introduce anything not in Section V, or reuse the abstract's sentences word for word.

---

## Part: V. Simulation Results (~1,600 words, lead-in + A–H)

*Results next: the facts are fixed, and each subsection follows the same pattern. Lead-in last, once the subsections exist.*

**Subsection: A. Simulation Settings (~250 words, Table I)**

### Step 7 · V-A-P1
*Goes in: V. Simulation Results › A. Simulation Settings*

- [ ] **Step 7 · V-A-P1 · Settings and baselines (~130 words)**
  - **Key points:**
    - Point to **Table I** for every parameter. Don't repeat the table in prose.
    - **Data:** MNIST 3 vs 8, 11,982 training and 1,984 test images. PCA fitted on training images only, 30 features (73% of the variance), scaled to [0, π]. Raw pixels would need 392 qubits.
    - **Baselines, one sentence each, names in italics:**
      - *Uniform*: angles on [0, 2π], the standard random start.
      - *Zero*: all angles 0.
      - *Logistic regression* on the same 30 features: 96.5%.
      - *Majority class*: 50.9%.
    - **Optimizers:** GD and Adam, learning rate 0.01.

### Step 8 · V-A-P2
*Goes in: V. Simulation Results › A. Simulation Settings*

- [ ] **Step 8 · V-A-P2 · Protocol and software (~120 words)**
  - **Key points:**
    - Each initialization uses the same data and the same seeds. Error bars are SD across seeds.
    - Comparisons are reported as **k of n seeds**: 5 seeds noiseless, 3 under noise. The seed counts are too small for significance tests.
    - **Statistical performance:** steps to a target, final energy, test accuracy and MSE.
    - **Hardware performance:** shots and circuit evaluations to a target, and wall-clock time per step. The course outline asks for this.
    - **Software:** PennyLane for noiseless runs. Qiskit Aer density-matrix simulation with IBM FakeManilaV2 (5 qubits) and FakeNairobiV2 (7 qubits) for noise. Density-matrix memory grows as 4^N, which caps noisy runs at 7 qubits. The two simulators agree to 10⁻¹⁴ on the classifier.
- **Table I:** every parameter, grouped as circuit / data / training / noise / evaluation, with the metric definitions in the table.

**Subsection: B. Gradient Magnitude at Initialization (~200 words, Fig. 2). *Stress test 1: does the guarantee hold?***

### Step 9 · V-B-P1
*Goes in: V. Simulation Results › B. Gradient Magnitude at Initialization*

- [ ] **Step 9 · V-B-P1 (~200 words)**
  - **Opening question:** does Gaussian initialization keep the starting gradient from vanishing as qubits are added?
  - **What we ran:** Heisenberg loss, 20 blocks, 4–14 qubits. Squared gradient norm per parameter at initialization, averaged over random draws.
  - **Fig. 2:**
    - Under uniform initialization, the value **halves with each added qubit**, as the barren-plateau theory predicts.
    - Under Gaussian it stays **flat**.
    - At 14 qubits Gaussian is **~590× larger** (586× in the data).
  - **Theorem check**, single Z₁Z₂ term, 4–14 qubits:
    - every sampled value is above the bound;
    - at our depth (L = 18) the mean exceeds the bound by ~31,000×.
  - **Answer:** the guarantee holds, and it is loose. The measured gradient is far above the bound.
  - **Hand-off:** "A larger starting gradient, however, matters only if it leads to better training."
  - Optional, if space allows: the 437× (L = 2) and 223,000× (L = 38) multiples, showing that the gap grows with depth.

**Subsection: C. Training on the Heisenberg Task (~200 words, Fig. 3). *Stress test 2: does it reproduce?***

### Step 10 · V-C-P1
*Goes in: V. Simulation Results › C. Training on the Heisenberg Task*

- [ ] **Step 10 · V-C-P1 (~200 words)**
  - **Opening question:** does the larger gradient give faster training, as the original study reports?
  - **What we ran:** 15 qubits, 10 blocks, 100 steps, 5 seeds.
  - **Fig. 3, GD:**
    - Gaussian reaches −22.85 after 100 steps, which matches the original Fig. 2(a) at about −22.8. Cite the paper's figure.
    - It reaches −20 in about 17 steps, against about 71 for uniform, so about 4× fewer steps.
  - **Zero initialization** stays at +14. With every angle at zero, the gradient is exactly zero, a symmetric saddle point.
    - Optional, one sentence: with the original study's gradient noise (variance 0.01), zero escapes and reaches −22.4.
  - **With Adam:** uniform catches up and ends lower (−23.50 vs −22.97). The original Fig. 2 shows the same crossover.
  - **Answer:** the training result reproduces.
  - **Hand-off:** "These results concern a physics task. The question for machine learning is whether the same holds when the circuit is a classifier."
  - **Confirmed Dec 6:** `gnorm0` in `e2_summary.csv` is the gradient **norm** (`plot_e2.py`). Squared, Gaussian vs uniform is about 69× (27.9² vs 3.36²). Quote the squared value, so it matches V-B and V-D.

**Subsection: D. Training the VQC Classifier (~250 words, Fig. 4 spread + Table II; no training-curve figure). *Stress test 3: a real ML task (first extension)***

### Step 11 · V-D-P1
*Goes in: V. Simulation Results › D. Training the VQC Classifier*

- [ ] **Step 11 · V-D-P1 · Before training (~100 words), Fig. 4 (output spread)**
  - **Opening question:** what changes when the circuit is a classifier?
  - **Fig. 4**, the circuit output on all 1,984 test images before training:
    - Under **uniform** initialization, every image gives an output near 0. The spread across images is 0.011.
    - Under **Gaussian** the outputs spread over about −0.7 to +0.4. The spread is 0.232, about 20× larger, and every Gaussian draw is wider than every uniform draw.
    - **Both start at chance:** about 50% sign accuracy.
  - **Why it matters:** an output stuck at 0 for every input gives MSE ≈ (0 − 1)² = 1 (measured 1.001), and the gradient has almost nothing to follow.
  - The squared gradient norm at initialization is 5.92 vs 0.031 (189×).
  - Wording: Gaussian's output **responds to the input**. Don't say it starts better (its MSE before training is 1.09).
  - **Hand-off:** "Table II shows the consequence for training."

### Step 12 · V-D-P2
*Goes in: V. Simulation Results › D. Training the VQC Classifier*

- [ ] **Step 12 · V-D-P2 · Training (~150 words), Table II** (Dec 6: the 15-qubit training-curve figure is dropped. The only classifier training figure is the 5-qubit Fig. 6 in V-E. Give the 15-qubit numbers from Table II.)
  - **With GD:**
    - Uniform stays at MSE ≈ 1 for all 100 steps and ends at 58.8%.
    - Gaussian reaches 82.5%, with lower test MSE than uniform in 5 of 5 seeds.
  - **Zero** also trains (79.6%), because the data encoding breaks its symmetry. Its output spread before training (0.218) is close to Gaussian's.
    - Gaussian still has lower MSE than zero in 5 of 5 seeds with GD.
    - Say plainly that zero's starting gradient is larger (10.8 vs 5.92).
  - **With Adam:** all three end at 87–88% (a tie). Gaussian has lower MSE than uniform in 5 of 5 seeds. Zero has lower MSE than Gaussian in 5 of 5 seeds.
  - **Logistic regression** reaches 96.5%. The information is in the features. The question here is trainability, not accuracy.
  - **Answer:** with GD, Gaussian initialization turns an untrainable classifier into a trainable one.
  - **Hand-off:** "All of these results assume a noiseless device."
- **Table II:** opt × init: squared gradient norm at start, test accuracy, test MSE. Plus the logistic regression and majority-class rows.

**Subsection: E. Robustness to Device Noise (~270 words, Figs. 5–6). *Stress test 4: noise. The climax.***

### Step 13 · V-E-P1
*Goes in: V. Simulation Results › E. Robustness to Device Noise*

- [ ] **Step 13 · V-E-P1 · Heisenberg under noise (~150 words), Fig. 5**
  - **Opening question:** does the advantage survive device noise, which the theory ignores?
  - **What we ran:** 5 qubits, FakeManilaV2 noise model, GD, 1–8 blocks, 3 seeds. E₀ = −7.71.
  - **Fig. 5:**
    - **Without noise** (dashed), the three initializations end close together. At 5 qubits there is no width-driven plateau to escape.
    - **With noise** (solid), Gaussian ends lower, and **the gap grows with depth**: from about 0 at 1 block to **2.19** at 8 blocks (−3.19 vs −1.00).
    - Zero follows Gaussian after a short delay.
  - **Interpretation**, written as "consistent with", not proven: a near-identity start keeps each measured term dependent on few gates, so fewer noisy gates affect it.
  - **7 qubits** (FakeNairobiV2, 2 and 3 blocks), one sentence: gaps of 0.62 and 0.80, with about 10× smaller spread across seeds. So the 5-qubit result is not a fluke.

### Step 14 · V-E-P2
*Goes in: V. Simulation Results › E. Robustness to Device Noise*

- [ ] **Step 14 · V-E-P2 · The classifier under noise (~120 words), Fig. 6** (Dec 6: the only classifier training figure, used as is)
  - **What we ran:** 5 qubits, 10 PCA features (49% of the variance), 4 blocks (40 weights), FakeManilaV2 noise model, GD and Adam, 100 steps, 3 seeds.
  - **Fig. 6** (`figures/s3c_noisy_classifier.pdf`, the original S3c figure, as is): test MSE over training in all four settings, GD and Adam, noise off (top row) and on (bottom row). Point the reader to the comparison between rows: noise slows uniform under GD, and Adam narrows the gap.
  - Say once that this is the 5-qubit, 4-block classifier. The 15-qubit classifier of V-D is in Table II.
  - **Results (full test set, step 100):**
    - **GD:** Gaussian 76.9% vs uniform 66.5% (MSE 0.790 vs 0.932), Gaussian better in 3 of 3 seeds. Uniform barely moves: test MSE 1.02 → 0.93 in 100 steps.
    - **Adam:** 85.4% vs 83.5% (MSE 0.664 vs 0.708), Gaussian lower MSE in 3 of 3 seeds.
    - Over training, noise cuts uniform's mean squared gradient norm about 3× (0.54 → 0.17). This is the mean over training, not the value at the start.
  - **Honest parts, one sentence each:**
    - Gaussian starts **below chance** here (about 32% accuracy, MSE 1.24). Its near-identity start points the wrong way on these 10 features, and it only overtakes uniform around step 40 with GD.
    - Zero initialization does best in every setting (GD 78.9%, Adam 85.4%, lowest MSE).
    - With GD, noise does not widen the Gaussian–uniform gap (−0.145 without noise, −0.142 with). It widens slightly with Adam (−0.024 → −0.044).
  - A 15-qubit noisy run would need a 17 GB density matrix. Say so once.
  - **Answer:** under noise the advantage over uniform holds on the classifier too. On the physics task it also grows with depth, which is exactly where deep circuits are needed.
  - **Hand-off:** "Noise also has a price in measurements."

**Subsection: F. Measurement and Wall-Clock Cost (~150 words, Fig. 7). *Stress test 5: hardware cost***

### Step 15 · V-F-P1
*Goes in: V. Simulation Results › F. Measurement and Wall-Clock Cost*

- [ ] **Step 15 · V-F-P1 (~150 words)**
  - **Opening question:** what does the initialization save in hardware terms? This is the course's "hardware performance" comparison.
  - **Key principle first:** the cost of one step is the same for every initialization, so savings come only from fewer steps.
  - **Shots (Fig. 7):**
    - 8 qubits, 4 blocks, 64 weights, gradients estimated from sampled shots. One step = 387 circuit evaluations.
    - At 1,000 shots per circuit, reaching 70% of E₀ takes **6.3M shots with Gaussian, 9.8M with zero and 24.0M with uniform**, so 3.8× fewer for Gaussian.
    - The ordering is the same at 100 and 10,000 shots.
  - **Wall-clock (simulator):**
    - About 0.22 s per step on the 15-qubit Heisenberg task for every initialization. So reaching −20 takes about 3.7 s with Gaussian vs about 15.7 s with uniform.
    - Density-matrix noise makes each 5-qubit run about 4–5× slower.
  - **Answer:** fewer steps translate directly into fewer shots and less device time.
  - **Hand-off:** "One might argue that a better optimizer gives the same savings without changing the initialization."

**Subsection: G. Interaction with Adaptive Optimizers (~150 words, Fig. 8). *The obvious objection***

### Step 16 · V-G-P1
*Goes in: V. Simulation Results › G. Interaction with Adaptive Optimizers*

- [ ] **Step 16 · V-G-P1 (~150 words)**
  - **Opening question:** does Adam make initialization irrelevant? Adam divides each gradient by its running size, so even tiny gradients give full-size steps.
  - **Without noise:** largely yes. Uniform catches up on both tasks (V-C, V-D).
  - **With noise (Fig. 8):** no.
    - Adam shrinks the 8-block gap from 2.19 to **1.66**, but doesn't close it, and the gap still grows with depth.
    - These noisy runs used exact gradients, so the remaining gap is not caused by noisy gradient estimates.
  - **Why: uniform's Adam solution is fragile.**
    - Evaluated without noise, uniform's learned weights score −7.37, better than Gaussian's −6.88.
    - Under noise they score −1.73, against Gaussian's −3.39.
  - **Answer:** on noisy devices the starting point still matters with a good optimizer.
  - **Hand-off:** "All results so far use the circuit from the original study. Whether the benefit carries over to other designs is the final question."

**Subsection: H. Dependence on Circuit Design (~150 words, Fig. 9 + limitations). *The twist***

### Step 17 · V-H-P1
*Goes in: V. Simulation Results › H. Dependence on Circuit Design*

- [ ] **Step 17 · V-H-P1 (~110 words), Fig. 9**
  - **Opening question:** does the benefit transfer to other circuit designs?
  - **What we ran:** six designs on MNIST, 10 qubits, Adam, 200 steps, 3 seeds. One line each:
    1. the circuit from the original study;
    2. strongly entangling layers;
    3. the original circuit with its output averaged over all qubits;
    4. data re-uploading scaled by 1/10;
    5. no entanglement;
    6. plain data re-uploading.
  - **Results (accuracy, gradient gain over uniform):**
    - strongly entangling: **highest accuracy (92.8%), no gain (0.73×)**;
    - original circuit: 89.4%, **55×**, and the lowest MSE;
    - all-qubit readout: 88.7%, 28×;
    - scaled re-uploading: 85.4%, 43×;
    - no entanglement: 73.2%, 1.5×;
    - plain re-uploading: 59.1%, 0.3×.
  - **Answer:** the variance rule was derived for one circuit family, and its benefit does not transfer automatically.
  - **Citations:** Schuld 2020 (strongly entangling), Pérez-Salinas 2020 (re-uploading).

### Step 18 · V-H-P2
*Goes in: V. Simulation Results › H. Dependence on Circuit Design*

- [ ] **Step 18 · V-H-P2 · Limitations (~40 words)**
  - One sentence each, kept short:
    - noise is simulated, not run on hardware, and only up to 7 qubits;
    - seed counts are small (3–5);
    - the LiH experiment and Theorem 4.2 of the original study were not reproduced.
  - The classical-simulability caveat goes here if it isn't in II-P4.

### Step 19 · V-Lead-in
*Goes in: V. Simulation Results*

- [ ] **Step 19 · V-Lead-in (~40 words)**
  - The section evaluates Gaussian initialization against uniform and zero initialization, on both tasks, in five stress tests of increasing realism. It ends where the benefit stops.
  - One sentence for the course grader: which results reproduce the original study (V-B, V-C) and which extend it (V-D to V-H).

---

## Part: III. Problem Setting (~300 words, lead-in + 3 paragraphs, Fig. 1). **No equations or symbols here.**

*Problem Setting after Results: you now know exactly which terms the reader needs. Lead-in last.*

### Step 20 · III-P1
*Goes in: III. Problem Setting*

- [ ] **Step 20 · III-P1 · The model (~90 words), Fig. 1**
  - **Key points:**
    - Qubits are the model's units. N qubits are described by 2^N numbers, which is why laptop simulation stops at about 15–18 qubits.
    - Each **block** has two layers. First, controlled-Z (CZ) gates link each qubit to its neighbour in a ring; they make the qubits interact. Then every qubit gets two rotation gates, R_X and R_Y, with trainable angles.
    - Blocks repeat in depth. This is the circuit from the original study.
    - **Cite Fig. 1 in the text** ("as in Fig. 1").
  - **Fig. 1:** the circuit, one block with the encoding. Use `vqc_s2d_15q_1block`, redrawn in paper style if time allows.

### Step 21 · III-P2
*Goes in: III. Problem Setting*

- [ ] **Step 21 · III-P2 · Output and cost (~100 words)**
  - **Key points:**
    - **Output:** measuring a qubit gives +1 or −1. The circuit's output is the average over repeated runs (shots), and its error shrinks like 1/√shots.
    - **Gradients:** backpropagation can't run on a quantum device, because the intermediate state can't be stored or copied. The parameter-shift rule gives the exact gradient from two extra circuit runs per weight. So P weights cost 2P circuit evaluations per step.
    - **Noise:** real devices add gate errors, decay of the quantum state (T₁, T₂) and readout errors. IBM publishes noise models calibrated from its chips, so their effect can be simulated.
  - **Citations:** Nielsen & Chuang, Schuld 2019 (parameter shift), Javadi-Abhari 2024 (Qiskit).

### Step 22 · III-P3
*Goes in: III. Problem Setting*

- [ ] **Step 22 · III-P3 · Two tasks (~80 words)**
  - **Key points:**
    - **Heisenberg task (the original study's):** find the lowest-energy state of a chain of interacting spins. The loss is the energy, and the target is the known ground energy.
    - **MNIST task (ours):** separate handwritten 3s from 8s. Images are compressed by PCA, and each feature sets one rotation angle. The prediction is read from one qubit, with **no classical layers** after the circuit, so the circuit does all the learning.
    - One sentence on why both: the physics task links to the original study, and the ML task is the new test.

### Step 23 · III-Lead-in
*Goes in: III. Problem Setting*

- [ ] **Step 23 · III-Lead-in (~30 words)**
  - "In this work, a VQC refers to …". Then one sentence on what the section covers: the model, how it is evaluated and trained on a device, and the two tasks.

---

## Part: II. Related Work (~300 words, 4 paragraphs)

*Related Work after that. Verify the papers first (see the section note).*

Tell it as a story: what the field knows → the closest work → what it leaves open → the gap. Lead with the idea, not the author. **Before writing P2–P4, verify each description against the paper itself.** Rahman 2026, Shen 2026, Grant 2019 and Wang 2021 are still unchecked.

### Step 24 · II-P1
*Goes in: II. Related Work*

- [ ] **Step 24 · II-P1 · Causes of barren plateaus (~70 words)**
  - **Key points:**
    - The plateau has three known sources: random deep circuits (McClean 2018), global cost functions that measure many qubits at once (Cerezo 2021 cost), and hardware noise (Wang 2021).
    - Initialization addresses only the first.
    - Mention the second because it explains why the bound needs local measurements (IV-B).
  - **Hand-off:** "Initialization targets the first cause."

### Step 25 · II-P2
*Goes in: II. Related Work*

- [ ] **Step 25 · II-P2 · Initialization strategies (~80 words)**
  - **Key points:**
    - Identity-block initialization makes the circuit start as the identity (Grant 2019).
    - The depth-scaled Gaussian adds a provable bound (Zhang 2022).
    - Zhang et al. evaluate it on a Heisenberg spin chain and the LiH molecule. They model noise as Gaussian noise added to gradients, and train with GD and Adam on these physics tasks.
  - **Hand-off:** what this evaluation leaves out (ML tasks, device noise).

### Step 26 · II-P3
*Goes in: II. Related Work*

- [ ] **Step 26 · II-P3 · The closest lines of work (~90 words)**
  - **Key points:**
    - Benchmarks of mitigation strategies on image classifiers exist (Rahman 2026). Characterize them by what they use: shallow circuits, where no severe plateau appears, and no noise. Verify this.
    - The closest study that combines noise and initialization (Shen 2026) uses idealized depolarizing noise and a different small-angle initialization. Verify this.
    - State each as good work, then name the one thing it does not do.

### Step 27 · II-P4
*Goes in: II. Related Work*

- [ ] **Step 27 · II-P4 · The gap and a caveat (~60 words)**
  - **Key points:**
    - The gap in one sentence: none of these studies tests a depth-scaled initialization on a deep classifier, under calibrated device noise, with both GD and Adam.
    - Caveat: circuits that provably avoid barren plateaus may also be efficiently simulable classically (Cerezo 2025). This is an open question for the whole line of work, including this one.
  - **Open:** decide whether the caveat stays here or moves to the Conclusion.

---

## Part: I. Introduction (~480 words, 3 paragraphs + contribution list)

*Introduction near the end: it promises what the report delivers, so write it once the report exists.*

ICC rules: no arguments about prior work (those go to Section II), no result numbers (the abstract has them), no organization paragraph.

### Step 28 · I-P1
*Goes in: I. Introduction*

- [ ] **Step 28 · I-P1 · The problem (~150 words)**
  - **Job:** establish the stakes in ML terms. End on "the starting point decides trainability".
  - **Key points:**
    - A variational quantum circuit (VQC) is a parameterized quantum circuit trained like a neural network. Rotation angles are the weights, and a measured average is the output. Define "measured average over repeated runs (shots)" here in one clause.
    - VQCs are a leading candidate for machine learning on near-term quantum devices.
    - Their training has a failure mode, the **barren plateau**: with random initial angles, gradient variance shrinks exponentially in the number of qubits.
    - It resembles vanishing gradients in deep networks, with one difference. It is driven by **width (qubits)**, not depth.
    - The consequence: a vanishing gradient can't be resolved from a finite number of shots, so training stalls before it starts.
    - Classifiers built from VQCs inherit the problem.
  - **Citations:** Cerezo 2021 (VQA review), McClean 2018, Thanasilp 2023, Nielsen & Chuang (shots).
  - **Hand-off:** "Where training starts therefore decides whether a VQC can be trained at all."

### Step 29 · I-P2
*Goes in: I. Introduction*

- [ ] **Step 29 · I-P2 · The promise (~130 words)**
  - **Job:** introduce the object of study as a principled fix, by analogy to deep learning.
  - **Key points:**
    - In deep learning, the analogous problem was eased partly by initialization. Xavier and He scale the initial weights to the architecture.
    - Zhang et al. propose the quantum counterpart. Each angle is drawn from a zero-mean Gaussian whose variance shrinks with circuit depth.
    - They prove a lower bound on the expected squared gradient norm at initialization that **does not depend on the number of qubits**.
    - That gives a guarantee, which is rare in this area.
  - ⚠ Describe the method only. "They only tested Heisenberg and LiH" belongs in Related Work (II-P2).
  - **Citations:** Glorot 2010, He 2015, Zhang 2022.
  - **Hand-off:** "A guarantee on the starting gradient, however, is not a guarantee on training."

### Step 30 · I-P3
*Goes in: I. Introduction*

- [ ] **Step 30 · I-P3 · The question (~130 words)**
  - **Job:** turn the promise into testable questions. Each property of real use maps to one experiment. This paragraph is the map of Section V.
  - **Key points:** the bound speaks only about the gradient at the start of noiseless training. Practical use adds five conditions, one sentence each:
    1. **Real data:** a classifier's inputs change what every gate sees, so the conditions differ from a physics task → the MNIST classifier (V-D).
    2. **Device noise:** gate errors compound with depth, and the bound ignores them → noisy hardware simulation (V-E).
    3. **Finite measurements:** gradients are estimated from shots, which cost device time → shot and wall-clock cost (V-F).
    4. **Adaptive optimizers:** Adam rescales small gradients, which might make initialization irrelevant → Adam (V-G).
    5. **Circuit choice:** the bound was derived for one circuit family → six circuit designs (V-H).
  - End: "This work tests the initialization under each of these conditions."

### Step 31 · I-Contributions
*Goes in: I. Introduction*

- [ ] **Step 31 · I-Contributions (~70 words, 4–5 bullets, no numbers)**
  - An independent reproduction of the original gradient-scaling and training results.
  - A test on a deep VQC classifier for MNIST, where every initialization starts at chance accuracy.
  - An evaluation under noisy hardware simulation with calibrated IBM noise models, with the cost in shots and wall-clock time.
  - An analysis of how the initialization interacts with the Adam optimizer, with and without noise.
  - A comparison across six circuit designs showing where the benefit stops.

---

## Part: Abstract (~180 words, 1 paragraph)

*Abstract last, from the final numbers.*

### Step 32 · Abstract
*Goes in: Abstract*

- [ ] **Step 32 · Abstract**
  - **Job:** the whole arc in miniature. Problem → promise → our tests → what held → where it stops.
  - **Key points:**
    - VQCs are trained by gradient-based optimization. Their gradients can vanish exponentially with the number of qubits.
    - A depth-scaled Gaussian initialization was proposed, with a proof that the initial gradient does not vanish with qubit count.
    - This work reproduces its central results, then tests it in four settings beyond the original study: a deep VQC classifier on MNIST, noisy hardware simulation, the Adam optimizer, and alternative circuit designs.
    - Headline numbers, as ranges where they vary:
      - ~590× larger squared gradient norm at 14 qubits;
      - 82.5% vs 58.8% test accuracy with GD;
      - under noise the advantage grows with depth;
      - 3.8× fewer measurement shots to a target energy.
    - Limits: Adam equalizes the initializations without noise, but not under noise. The gradient gain depends on circuit design (0.3–55× across six designs).
  - **Draft to start from:** Claude's Dec 5 version (in chat). Three choices are still open:
    1. Name Zhang et al. or not.
    2. Keep the "reproduction confirms" sentence.
    3. End with a take-away sentence or not.
  - **Write it last**, once the numbers in Results are final.

**Keywords:** Variational quantum circuits, parameter initialization, barren plateaus, quantum machine learning, noisy simulation.

---

## Part: Finishing

### Step 33 · Code availability, captions, keywords
- [ ] **Step 33 · Code availability:** one line with the GitHub link. Make the repo public, or share it with the instructor, before submitting.
- [ ] **Captions:** one per figure and table. Name the exhibit and stop. Fig. 3 cites the original Fig. 2(a).
- [ ] **Keywords:** Variational quantum circuits, parameter initialization, barren plateaus, quantum machine learning, noisy simulation.

---

## Figures and tables in order (Dec 6: 9 figures)

| # | Section | Content | Source | Status |
|---|---|---|---|---|
| Fig. 1 | III-P1 | Circuit, one block with encoding | `vqc_s2d_15q_1block` | slide version |
| Fig. 2 | V-B | Squared gradient norm at init vs qubits | `results/e1_*` | slide version |
| Fig. 3 | V-C | Heisenberg energy vs step (cites original Fig. 2a) | `results/e2_*` | slide version |
| Fig. 4 | V-D-P1 | Classifier output before training (15 qubits) | `output_spread.py` → `plot_output_spread.py` | done |
| Table I | V-A | Every parameter, with metric definitions | — | in skeleton, needs regrouping |
| Table II | V-D-P2 | 15-qubit classifier results + baselines | `s2d_summary.csv` | in skeleton |
| Fig. 5 | V-E-P1 | Final energy vs depth, noiseless / noisy | `results/e4b_*` | slide version |
| Fig. 6 | V-E-P2 | **The** classifier training figure: 5 qubits, GD/Adam × noise off/on | `figures/s3c_noisy_classifier.pdf` (original, as is) | done |
| Fig. 7 | V-F | Shots to 70% of E₀ | `results/e4_*` | slide version |
| Fig. 8 | V-G | Noisy gap vs depth, GD and Adam | `results/e4b_adam_*` | slide version |
| Fig. 9 | V-H | Circuit designs: accuracy and gradient gain | `results/ansatz_screen_*` | slide version |

**Dec 6 decision:** one classifier training figure (Fig. 6, all four settings). The 15-qubit training-curve figure (`slide_s2d`) and the one-row noisy version (`plot_s3c_paper.py`) are dropped. Figures are kept as they are. Still 9 figures, so the Dec 5 space test (6 pages, ~150 words of slack) still applies. The 2×2 figure is a bit taller than the figure it replaces, so expect the slack to shrink slightly.

## Word budget check

| Section | Target |
|---|---|
| Abstract | 180 |
| I | 480 |
| II | 300 |
| III | 300 |
| IV | 400 |
| V-lead-in + A | 290 |
| V-B to V-H | 1,350 |
| VI | 150 |
| **Total** | **~3,450** |

At this total, with 9 figures and 2 tables, the space test came out at 6 pages with ~150 words to spare.
