# Study blocks, revised Nov 22, updated Nov 25 (replaces Blocks B and C of `claude/presentation-prep-plan.md`)

*Nov 25 update: slide numbers now follow the Beamer deck (`slides_beamer/slides.pdf`, 23 slides, organised around questions Q1–Q5), the Theorem 4.1 numbers are corrected, and **Block E (how a VQC is trained and used)** and **Block F (the Heisenberg experiments in detail)** are new. Saturday went to new runs (S2c, S2d, S3c, the ansatz screen), so Block B moves to Sunday and the classifier part of Block C is rewritten for MNIST. Format per result: what to say, the key numbers, and the question to be ready for. All numbers are in `docs/results_log.md` (project: `claude/results-log.md`). The same points are in the speaker notes (`docs/speaker_notes.md`).*

## Sunday Nov 22

### Block B — reproduction (~1.5 h, morning)
**E1 = Q1: gradient vs qubits and depth** (`figures/e1_gradnorm`, slide 8; bound check in Appendix A1, slide 21)
- **Say:** "With uniform init the gradient halves with every extra qubit; with Gaussian init it stays flat."
- **Numbers:** at 20 blocks uniform decays ×0.50 per qubit. At 14 qubits Gaussian is about 590× larger (586× for H in the figure). Theorem 4.1's floor holds at every depth: for one Z₁Z₂ term the measured average is 437× the floor at L = 2, 4,341× at L = 8, **~31,000× at L = 18 (our circuit)** and ~223,000× at L = 38. No single draw out of 2,400 falls below it. The floor shrinks with depth while the measured gradient grows (3.4 → 33), so the bound is correct but loose.
- **Be ready for:** "Why does the decay level off at 10 blocks between 12 and 14 qubits?" *10 blocks isn't deep enough to look fully random at that width.*

**E2 = Q2 (physics): the paper's Fig. 2 reproduced** (`figures/e2_training`, slide 9)
- **Say:** "Our 15-qubit training curves match the paper panel by panel."
- **Numbers:** Gaussian GD gives −19.0 at step 10 and −22.85 at 100 (paper ≈ −19 and −22.8). It reaches −20 in 17 steps, vs 71 for uniform. Zero init stays stuck at 14.
- **Be ready for:** "With Adam, uniform ends lower; doesn't that contradict the paper?" *No: Fig. 2(e) shows the same crossover. At 15 qubits uniform's gradient (3.4) hasn't vanished, and Adam rescales it.*

### Block C — the classifier and device noise (~1.5 h, afternoon)
**The setup, in ML language** (slide 10)
- MNIST 3 vs 8: 11,982 training and 1,984 test images.
- 784 pixels → PCA to 30 features (73% of the variance), fitted on the training images only, then mapped to angles in [0, π].
- 15 qubits, 2 features per qubit (RY then RX).
- The model: 10 blocks of CZ ring → RX → RY, i.e. 300 weights. The output is ⟨Z₀⟩ ∈ [−1, 1], and its sign is the class.
- Loss: MSE to ±1 labels.
- **Why PCA:** 784 pixels would need 392 qubits, and 90% of the variance would need 43. A laptop simulator trains up to about 16–18 qubits (memory and time both double per qubit; 43 qubits ≈ 140 TB of memory).
- **Be ready for:** "Why MSE and not cross-entropy?" *It's the paper's style of loss (an expectation value), and it's bounded and simple. Accuracy is reported too.*

**S2d = Q2 (ML): the main classifier result** (`figures/slides/slide_s2d`, slide 11)
- **Say:** "Same model, same data, same optimizer; only the starting point changes. With plain gradient descent, uniform never trains; Gaussian does."
- **Numbers:**
  - Gradient at the start: 189× larger for Gaussian (5.92 vs 0.031).
  - All inits start at chance (44–47%).
  - GD: Gaussian 82.5%, MSE 0.56; uniform 58.8%, MSE 0.985 (its gradient stays at 0.04). Paired difference −0.425, 5 of 5 seeds.
  - Adam: all 87–88%; Gaussian still has the lower MSE in 5 of 5 seeds; uniform's gradient climbs from 0.06 to about 1.0.
  - Logistic regression on the same 30 features: 96.5%.
- **Be ready for:**
  - "Why is the QNN worse than logistic regression?" *Small model, single encoding, single-qubit readout. The question is trainability, not beating classical models. The baseline shows the information is in the features.*
  - "Zero init?" *With GD it levels off at about 0.6 while Gaussian keeps improving; with Adam it's slightly better than Gaussian. Data encoding breaks its symmetry.*

**E4b = Q3 and E4b-Adam = Q4: device noise, the main contribution** (`figures/slides/slide_e4b`, `slide_e4b_adam`, slides 12 and 14; 7 qubits in Appendix A2, slide 22)
- **Say:** "Without noise, at 5 qubits, init barely matters. With realistic device noise, Gaussian wins, and the gap grows with depth. Adam narrows the gap but doesn't close it."
- **Numbers:**
  - The gap grows from 0.0 (1 block) to 2.19 (8 blocks): −3.19 vs −1.00.
  - With Adam the 8-block gap is 1.66.
  - Uniform+Adam finds better noiseless weights (−7.37 vs −6.88), but they're fragile under noise (−1.73 vs −3.39).
- **Be ready for:**
  - "Why does noise favour Gaussian?" *A near-identity circuit keeps each term's light cone small, so fewer noisy gates affect it.*
  - "Real hardware?" *No: IBM fake-backend noise models, exact density matrices, no shot noise.*

**E4 = Q3: shot cost** (`figures/slides/slide_e4`, slide 13)
- **Say:** "Gaussian init needs about 3.8× fewer measurements to reach the target."
- **Numbers:** 8 qubits, 387 circuit runs per step. Shots to reach 70% of E₀ at 1,000 shots per circuit: 6.3 M vs 24.0 M (zero: 9.8 M).

### Block D — extras and backup material (~45 min, evening)
**S3c: noisy classifier, 5 qubits, Qiskit + FakeManilaV2** (`figures/slides/slide_s3c`, Appendix A3, slide 23)
- **Say (one line or a backup slide):** "Under device noise the classifier shows the same pattern: with GD, uniform barely trains while small-angle starts do."
- **Numbers:**
  - GD with noise: Gaussian 0.79 MSE (76.9%) vs uniform 0.93 (66.5%), 3 of 3 seeds.
  - Noise cuts uniform's gradient by about 3×.
- **Be honest about it:**
  - Noise barely widens the gap at this size (no barren plateau at 5 qubits).
  - Gaussian starts below chance.
  - Zero init is best here.
- **Why only 5 qubits?** *A noisy simulation stores a density matrix (4ⁿ entries; 15 qubits = 17 GB), and parameter-shift needs 2P + 1 circuits per image: 601 at 15 qubits, 81 for the 5-qubit model.*

**Ansatz screen = Q5** (10 qubits; circuit sketches on slide 15, results on slide 16)
- **Say:** "Gaussian init's advantage is ansatz-specific."
- **Numbers:**
  - Strongly entangling layers reach the best accuracy (92.8%), but Gaussian gives them *no* gradient advantage (0.73×).
  - The paper's circuit: 89.4%, best MSE, 55× gradient advantage.
  - No entanglement: 73%.
  - Plain re-uploading fails (59%).
- **Be ready for:** "Why not use the best circuit?" *It's a reproduction, so the ansatz is held fixed, and the paper's variance rule was derived for its circuit.*

**Validation facts to have ready**
- Qiskit = PennyLane to 10⁻¹⁴–10⁻¹⁵.
- The angle convention: the paper uses e^(−iθX), the libraries use e^(−iθX/2), so our circuits use 2θ.

**Self-check (end of Sunday), out loud without notes:**
1. One sentence each: what changed between GD and Adam in E2, S2d and E4b?
2. Why does PCA have to happen, with numbers?
3. Where does zero init train, and where is it stuck? (Heisenberg: stuck. Classifier: trains, because the data breaks the symmetry. Device noise: escapes after a delay.)
4. What's the one result that's ours and not the paper's? (E4b: device noise.)
5. What is a measured term, what is S for each of our tasks, and why would S = N bring the barren plateau back? (Block E, §1.)
6. Walk through one training step of the classifier, and then through classifying one new image, without notes. (Block E, §§3–5.)
7. Explain the Heisenberg model and why −14 vs −25.67 shows it needs entanglement. Then give the E2, E4b and E4 headline numbers. (Block F.)

## Block E — how a VQC is trained and used (~1.5 h, new Nov 25)

*Goal: be able to explain, at the whiteboard and with numbers, what the circuit outputs, how one training step works, and what you do with the trained circuit afterwards. Slides 3, 5 and 10 rely on this.*

### 1. What a "measured term" is
At the end of the circuit you measure qubits. Each measured qubit gives **+1 or −1** per run (a "shot"). A **measured term** is one quantity built from those outcomes and averaged over many shots.

- **One-qubit term ⟨Z₀⟩ (our classifier).** Measure qubit 0 every shot and average. Example: 1,000 shots, 700 × (+1) and 300 × (−1), so ⟨Z₀⟩ = (700 − 300)/1000 = **0.40**.
- **Two-qubit term ⟨Z₆Z₇⟩ (Heisenberg).** Each shot, measure qubits 6 and 7 and **multiply** the two outcomes: (+1)(+1) = +1, (+1)(−1) = −1, and so on. Then average the products.
- **X and Y terms.** Measuring always gives Z-type outcomes, so for ⟨XᵢXᵢ₊₁⟩ you first rotate each qubit into the X basis (one extra gate), then measure and multiply as above. The same goes for Y.
- **The Heisenberg energy** is a sum of 42 measured terms: ⟨H⟩ = Σᵢ ⟨XᵢXᵢ₊₁⟩ + ⟨YᵢYᵢ₊₁⟩ + ⟨ZᵢZᵢ₊₁⟩ (14 pairs × 3). Terms of the same type can be read from the same shots: one Z-basis setting gives all 14 ZZ terms, and likewise for X and Y. So **one energy value needs 3 measurement settings**.

**S = the number of qubits inside one term** (its "locality"). It is *not* how many qubits are measured overall.

| Task | Measured term(s) | S | Gaussian variance γ² = 1/(4S(L+2)), L = 18 |
|---|---|---|---|
| Heisenberg | 42 terms, each on a neighbouring pair | 2 | 1/160 |
| Classifier | one term, ⟨Z₀⟩ | 1 | 1/80 |
| Ansatz screen, circuit 3 ("mean readout") | 10 separate terms ⟨Z_q⟩, averaged | 1 each | — still local |
| Hypothetical global term | ⟨Z₀Z₁⋯Z₁₄⟩, one product of all 15 outcomes | 15 = N | — not used |

**Why S = N is bad (slide 5).** A term's value is the average of a product of S outcomes, and every extra qubit in the product multiplies in another factor that pulls the average toward 0. Rough picture: if each qubit's own ⟨Z⟩ were 0.9 and the qubits were independent, a 1-qubit term is 0.9, a 2-qubit term 0.9² = 0.81, and a 15-qubit term 0.9¹⁵ ≈ 0.21. The gradient of the term shrinks even faster, and that is exactly the S-dependence in Theorem 4.1's floor L / (Sˢ (L+2)ˢ⁺¹):

| S | Floor at L = 18 |
|---|---|
| 1 | 4.5 × 10⁻² |
| 2 | 5.6 × 10⁻⁴ |
| 4 | 2.2 × 10⁻⁸ |
| 15 | 6 × 10⁻³⁸ |

N (the number of qubits) and the 2ᴺ-number state never appear in the floor; only S and L do. That is why the Gaussian start avoids the barren plateau **for local terms**. With one global term (S = N) the floor is uselessly small, so the guarantee no longer protects you and gradients can vanish again ("back to square one"). Both of our tasks use local terms.

### 2. The forward pass (classifier)
For one image x (after PCA to 30 features, scaled to [0, π]):
1. **Encode:** on each qubit q, apply R_Y(x_q) then R_X(x₁₅₊q). The image is now "loaded" as rotation angles.
2. **Process:** apply 10 trained blocks (CZ ring → R_X(θ) → R_Y(θ)), 300 weights θ in total.
3. **Read out:** f(x; θ) = ⟨Z₀⟩ ∈ [−1, 1].
4. **Predict:** ŷ = sign f(x). Labels: **3 → +1, 8 → −1**.

For Heisenberg there is no data: start from |0⋯0⟩, apply the 10 blocks, and the output is the energy ⟨H⟩(θ).

### 3. One training step (the classifier, 300 weights, batch of 16)
1. **Forward:** compute f(xᵢ; θ) for the 16 images in the batch.
2. **Loss:** ℒ(θ) = (1/16) Σᵢ (f(xᵢ) − yᵢ)², with yᵢ = ±1.
3. **Gradient by the chain rule:** ∂ℒ/∂θⱼ = (2/16) Σᵢ (f(xᵢ) − yᵢ) · ∂f(xᵢ)/∂θⱼ.
   - The first factor is ordinary ML (the error on image i).
   - The second factor is the derivative of the **measured term** with respect to one angle. That is the only quantum part.
   - **On hardware** (and in our noisy Qiskit runs) it comes from the parameter-shift rule: 2 circuits per weight, so 1 + 2·300 = **601 circuits per image** (81 for the 5-qubit noisy model).
   - **In the noiseless PennyLane simulations** we use **adjoint differentiation**: the same exact gradient from one forward and one backward pass through the simulated state. It is possible only in a simulator, because it needs the full state vector.
4. **Update:**
   - Gradient descent: θ ← θ − η ∇ℒ, with η = 0.01.
   - Adam: the same direction, but each component is scaled by running averages of its own past gradients and squared gradients, so a tiny gradient still produces a step of about η. That is why Adam rescues uniform init without noise (Q4).
5. **Repeat** for 100 steps with a new batch each time. All initializations see the same batches ("paired"), so differences come only from the starting point.

**For Heisenberg** step 2 is just ℒ(θ) = ⟨H⟩(θ), and step 3 is ∂ℒ/∂θⱼ = Σ over the 42 terms of ∂⟨term⟩/∂θⱼ. With 3 measurement settings, one parameter-shift gradient costs 2 · P · 3 circuit settings, plus 3 for the energy itself:
- 8 qubits, 4 blocks, P = 64: 2·64·3 + 3 = **387 circuit runs per step** (the E4 number on slide 13);
- 15 qubits, 10 blocks, P = 300: 2·300·3 + 3 = 1,803.

### 4. One step with real numbers (one qubit, one weight)
Start in |0⟩, apply R_Y(θ) and measure Z. In the paper's convention f(θ) = cos 2θ. Label y = −1, start at θ = 0.3, learning rate 0.01.

| Step | Calculation | Value |
|---|---|---|
| Forward | f = cos(0.6) | 0.825 |
| Loss | (0.825 − (−1))² | 3.331 |
| Shift-rule derivative | f(0.3 + π/4) − f(0.3 − π/4) = −0.565 − 0.565 | −1.129 (exact: −2 sin 0.6 = −1.129 ✓) |
| Chain rule | ∂ℒ/∂θ = 2(f − y) · f′ = 2 (1.825)(−1.129) | −4.12 |
| Update | θ ← 0.3 − 0.01 · (−4.12) | 0.341 |
| New forward and loss | f = cos(0.682) = 0.776; ℒ = 1.776² | **3.155** (down from 3.331) |

The real classifier does exactly this, for 300 weights at once, averaged over 16 images.

**Link to the initialization.** The step size is η · ∂ℒ/∂θ. In a barren plateau ∂f/∂θ is around 10⁻⁵ or smaller: the step does nothing, and on hardware the gradient is smaller than the shot noise in estimating it (≈ 1/√shots per circuit). Theorem 4.1 says that with local terms and the Gaussian start, ∂f/∂θ starts large enough for the steps to matter.

### 5. After training: using the circuit
Training ends with fixed weights θ*. The circuit is now a fixed function; nothing is trained at prediction time.

**Classifier: classifying a new image**
1. **Pre-process with the training-set transforms:** the same PCA (the 30 components fitted on training images) and the same scaling to [0, π]. Never refit them on test data.
2. **Run the circuit once** with θ* and the encoded image, for T shots, and estimate ⟨Z₀⟩.
3. **Decide:** ⟨Z₀⟩ > 0 → "3", ⟨Z₀⟩ < 0 → "8". |⟨Z₀⟩| works as a confidence score.

**How many shots per prediction?** The estimate's standard error is √(1 − f²)/√T.
- f = 0.40, T = 1,000: SE = √0.84 / 31.6 ≈ 0.029, so f is about 14 standard errors from 0 and the sign is certain.
- f = 0.03, T = 1,000: SE ≈ 0.032, about 1 SE from 0, so the prediction could flip. Either take more shots (T = 10,000 gives SE ≈ 0.01) or report it as low-confidence.
- Cost: **1 circuit × T shots per image.** Prediction is far cheaper than training, which needs 601 circuits per image per step.
- In our experiments, accuracy is computed from exact expectation values (simulator, no shot noise): 82.5% (GD) and 87–88% (Adam) on 1,984 test images.

**Heisenberg (VQE): what the trained circuit gives you**
- **An energy estimate.** Measure ⟨H⟩ at θ* with many shots. Ours: −22.85 vs the exact −25.67, i.e. 89% of the ground energy after 100 GD steps.
- **An approximate ground state.** Running the circuit with θ* prepares the state on the device, and you can measure other properties of it (magnetization, correlations between spins) without retraining.
- **A warm start.** For a nearby problem (slightly different couplings), start from θ* instead of a fresh initialization.

**On real hardware (not done in this project):** the circuit is compiled to the device's native gates and qubit layout (we did this for the noise models with Qiskit's transpiler), and readout-error mitigation is usually applied to the measured averages.

### 6. Be ready for
- "What does the circuit output?" *An average of ±1 measurement outcomes, ⟨Z₀⟩ ∈ [−1, 1]; its sign is the class.*
- "Isn't averaging all 10 qubits (circuit 3) a global measurement?" *No: it is 10 separate one-qubit terms, each S = 1. A global term is one product of all outcomes.*
- "How do you get gradients on hardware?" *Parameter shift: 2 circuits per weight. In noiseless simulation we use adjoint differentiation, which gives the same numbers faster.*
- "How expensive is training vs prediction?" *Training: 601 circuits per image per step at 15 qubits. Prediction: 1 circuit per image, about 1,000 shots.*
- "Why MSE on ±1 labels?" *The output is already in [−1, 1], so MSE to ±1 is natural and matches the paper's expectation-value losses.*

## Block F — the Heisenberg experiments in detail (~1.5 h, new Nov 25)

*Everything on slides 8, 9, 12, 13 and 14 (and Appendix A1, A2) is the Heisenberg task. Goal: explain what the model is, why it's a good test, what we ran, and what came out, with the numbers.*

### 1. What the Heisenberg model is
- **A chain of spins.** Picture 15 tiny magnets in a row. Each one is a qubit. Neighbouring magnets interact; the far ones don't (an "open chain": qubit 15 is not linked back to qubit 1).
- **The energy (the Hamiltonian):** H = Σᵢ (XᵢXᵢ₊₁ + YᵢYᵢ₊₁ + ZᵢZᵢ₊₁) over the 14 neighbouring pairs = **42 measured terms**, each on 2 qubits (S = 2).
  - Each term is +1 when the two neighbours point the same way along that axis and −1 when they point opposite ways. So every term "wants" neighbours to be opposite, in all three directions at once.
- **The goal:** find the state with the lowest energy, the **ground state**. Its energy, the **ground energy E₀ = −25.67** for 15 qubits, we computed exactly by diagonalizing H (possible at 15 qubits: a 32,768 × 32,768 sparse matrix).
- **In ML language:** there is no data and no labels. The circuit is the model, its angles θ are the weights, and the loss is the measured energy ⟨H⟩(θ). Training = minimizing the loss. This kind of algorithm is called **VQE** (variational quantum eigensolver).

**Why it's a hard, honest benchmark (worked numbers, 15 qubits):**

| State | ZZ terms | XX and YY terms | Energy |
|---|---|---|---|
| All qubits \|0⟩ (= zero init) | 14 × (+1) | 0 | **+14** |
| Alternating up/down \|0101…⟩, the best "classical" pattern | 14 × (−1) | 0 | **−14** |
| Exact ground state | — | — | **−25.67** |

The best arrangement without entanglement only reaches −14. Getting below that requires the neighbours to be **entangled**, so the circuit has to learn genuinely quantum structure. Our Gaussian GD run reaches −22.85, far below −14.

**Why this task:** it's the paper's own benchmark (their Fig. 2), the exact answer is known, and each term is local (S = 2), which is exactly the setting of Theorem 4.1. Gaussian variance: γ² = 1/(4·2·(18+2)) = **1/160**.

### 2. The circuit and the three starting points
- Input: all qubits in |0⟩ (no data). Then 10 blocks of CZ ring → R_X → R_Y: 300 angles. L = 18.
- **Gaussian:** every angle from 𝒩(0, 1/160), so σ ≈ 0.08 rad.
- **Uniform:** every angle anywhere in [0, 2π].
- **Zero:** every angle exactly 0. The circuit is then the identity, the state stays |0⋯0⟩, the energy is +14, and **the gradient is exactly 0**: a symmetric saddle point. With exact gradients, zero init can never move. (On the classifier, the data breaks this symmetry; here there is no data.)

### 3. E1 → Q1: gradient at the start vs qubits and depth (slide 8, Appendix A1)
- **What we did:** for N = 4, 6, …, 14 qubits and 2, 5, 10, 20 blocks, drew 100 random starting points per initialization and computed the gradient size 𝔼‖∇ℒ‖², for the full H and for a single Z₁Z₂ term. No training. About 9,600 gradients, 6 minutes.
- **Uniform:** a barren plateau that gets steeper with depth. Per extra qubit the per-parameter squared gradient is multiplied by 1.02 (2 blocks, no decay), 0.90 (5), 0.70 (10) and **0.57 (20 blocks)**; for one Z₁Z₂ term at 20 blocks, 0.50, i.e. exactly halving: 2⁻ᴺ.
- **Gaussian:** factor ≈ 1.0 per qubit, i.e. flat. At 14 qubits Gaussian / uniform = 2.4× (2 blocks), 9.1× (5), 68× (10), **586× (20)**.
- **Theorem 4.1 check (Appendix A1):** on one Z₁Z₂ term, the measured average sits 437× (L = 2) to 223,000× (L = 38) above the floor, about 31,000× at L = 18. No single draw out of 2,400 falls below it.
- **Zero:** exactly 0 in every cell.
- **Be ready for:** "Why does uniform level off between 12 and 14 qubits at 10 blocks?" *10 blocks isn't deep enough to look fully random at that width; at 20 blocks the decay continues.*

### 4. E2 → Q2 and Q4: training, reproducing the paper's Fig. 2 (slides 9 and 14)
- **What we did:** 15 qubits, 10 blocks, 100 steps, learning rate 0.01. Grid: {GD, Adam} × {exact gradients, gradients with added noise of variance 0.01, as in the paper} × {Gaussian, uniform, zero} × 5 seeds = 60 runs, ~22 s each. Each seed's starting point is shared across settings.
- **Key numbers (mean over 5 seeds):**

| Optimizer | Init | ‖∇‖ at start | Energy at step 10 | Energy at step 100 | Steps to reach −20 |
|---|---|---|---|---|---|
| GD | Gaussian | 27.9 | −19.0 | **−22.85** | **17** |
| GD | Uniform | 3.4 | −1.2 | −21.77 | **71** |
| GD | Zero | 0 | +14.0 | +14.0 (stuck) | never |
| Adam | Gaussian | 27.9 | −13.1 | −22.97 | 32 |
| Adam | Uniform | 3.4 | −4.3 | **−23.50** | 39 |

- **Match to the paper:** Gaussian GD −19.0 at step 10 and −22.85 at step 100; paper Fig. 2: about −19 and −22.8.
- **Gaussian with GD reaches −20 about 4× faster** than uniform (17 vs 71 steps).
- **With Adam, uniform catches up and ends slightly lower** (−23.50 vs −22.97). The paper's Fig. 2(e) shows the same crossover near step 40. This is the "without noise, mostly yes" half of Q4.
- **Gradient noise (variance 0.01) barely matters** for Gaussian and uniform. It lets zero init escape: the noise pushes the angles off exactly 0, then it tracks Gaussian (−22.38 at step 100).
- **Caveat:** nobody gets within 1.0 of E₀ in 100 steps (gaps 2.2–3.9), so "steps to −20" is the speed metric.

### 5. E4b → Q3: device noise, our main contribution (slide 12, Appendix A2)
- **What device noise is:** a real chip's gates are imperfect (each gate has a small error rate), qubits slowly lose their state (T1 and T2 decay), readout sometimes reports the wrong bit, and qubits that aren't physically connected need extra SWAP gates. We used IBM's **FakeManilaV2** (5 qubits) and **FakeNairobiV2** (7 qubits) noise models in Qiskit Aer, calibrated from real IBM devices, with exact density-matrix simulation (no shot noise).
- **What we did:** Heisenberg on 5 qubits (E₀ = −7.71), depth 1, 2, 3, 4, 6, 8 blocks; GD, lr 0.01, 100 steps; Gaussian / uniform / zero; noise on and off; 3 seeds. Plus 7 qubits (E₀ = −11.35) at 2 and 3 blocks. 116 runs. Gradients by parameter shift: 2P + 1 circuits per step.
- **The gap** = uniform's final energy − Gaussian's final energy (positive means Gaussian is better).

| Blocks | 2-qubit gates | Noise on: Gaussian / uniform | Gap |
|---|---|---|---|
| 1 | 17 | −3.50 / −3.49 | 0.0 |
| 2 | 34 | −4.47 / −4.10 | 0.37 |
| 4 | 74 | −4.16 / −3.48 | 0.68 |
| 6 | 114 | −3.57 / −1.98 | 1.59 |
| 8 | 154 | **−3.19 / −1.00** | **2.19** |

- **Without noise** at 5 qubits, initialization barely matters (uniform even ends slightly lower at 8 blocks: −7.54 vs −7.23), because 5 qubits is too few for a width barren plateau.
- **With noise, the gap grows with depth** and is consistent across seeds (std 0.10 and 0.13 at 8 blocks). Noise reverses the noiseless ranking.
- **Robustness:** take the angles trained with noise and evaluate them without noise. Gaussian loses only 0.46–0.53 vs noiseless training at 4–8 blocks; uniform loses up to 2.01.
- **Best depth under noise is 2–3 blocks** for both: deeper circuits collect more noise (the noise-induced barren plateau of Wang et al. 2021). Gaussian degrades gracefully (−4.5 → −3.2); uniform collapses (−4.1 → −1.0).
- **7 qubits (Appendix A2):** same picture; gap 0.62 (2 blocks) and 0.80 (3 blocks), and Gaussian's spread across seeds is about 10× smaller.
- **Zero init with noise** behaves like Gaussian after a delay of ~15–20 steps: the noise itself breaks the symmetry.
- **Why Gaussian wins (hypothesis):** a near-identity start keeps each measured term's "light cone" (the set of gates that can affect it) small, so fewer noisy gates corrupt it.
- **Caveats:** simulated noise, not a real chip; one noise model per size; no shot noise; 3 seeds; 100 steps.

### 6. E4b-Adam → Q4: does Adam close the gap under noise? (slide 14)
- Same 5-qubit noisy setup, blocks 2, 4, 6, 8, now with Adam. 56 runs.
- Gap at 8 blocks: **2.19 with GD → 1.66 with Adam**. Adam narrows it at every depth but never closes it.
- **Uniform + Adam finds a good but fragile solution:** without noise its angles give −7.37 (better than Gaussian's −6.88), but with noise they give −1.73 vs Gaussian's −3.39. Noise costs uniform 5.6 and Gaussian 3.5.
- **Take-away:** under noise, Gaussian helps in two ways: it trains (visible with GD), and what it finds is robust to noise (visible with Adam).

### 7. E4 → Q3: shot cost (slide 13)
- **What we did:** 8 qubits, 4 blocks, 64 angles (γ² = 1/64), E₀ = −13.50. GD on gradients estimated from a finite number of shots per circuit: 100, 1,000 or 10,000. Energy measured in 3 settings (XX, YY, ZZ groups), so each step costs 3·(2·64 + 1) = **387 circuit runs**. 200 steps, 3 seeds, 34 runs. No device noise.
- **Results at 1,000 shots per circuit:**

| Init | Steps to 70% of E₀ | Shots to 70% of E₀ | Final energy (200 steps) |
|---|---|---|---|
| Gaussian | **15** | **6.3 M** | −11.60 |
| Zero (escapes via shot noise) | 22–24 | 9.8 M | −11.30 to −11.38 |
| Uniform | 55–61 | **24.0 M** | −11.04 |

- **3.8× fewer shots** for Gaussian (about 18 M saved). To 80% of E₀: 29.5 M vs 57.3 M (1.9×).
- **100 shots per circuit already train as fast as exact gradients** at this size, because the gradients are much larger than the shot noise. This is the practical face of Corollary 4.3.
- Zero init is stuck with exact gradients, but the shot noise alone breaks the symmetry.

### 8. Heisenberg vs the classifier, side by side

| | Heisenberg (physics) | MNIST classifier (ML) |
|---|---|---|
| Input | \|0⋯0⟩, no data | Image encoded as R_Y, R_X angles |
| Loss | Energy ⟨H⟩, 42 two-qubit terms | MSE of ⟨Z₀⟩ vs ±1 labels |
| S, γ² | 2, 1/160 | 1, 1/80 |
| Zero init | Stuck (exact zero gradient) | Trains (the data breaks the symmetry) |
| Target | E₀ = −25.67 (known exactly) | 100% accuracy (logistic regression: 96.5%) |

### 9. Be ready for
- "What is the Heisenberg model, in one sentence?" *A chain of interacting quantum magnets; the loss is its energy, and the lowest energy is known exactly, so it's a clean test of whether training works.*
- "Why not just compute the ground state classically?" *At 15 qubits we can, and that's why we can check our answer. The point of the benchmark is trainability, not beating a classical solver. The cost doubles with each qubit, so at 50+ qubits exact diagonalization becomes impossible.*
- "Why does the energy start at +14 for zero init?" *All-|0⟩ makes every ZZ term +1 (14 pairs) and every XX, YY term 0.*
- "What does −22.85 mean?" *89% of the exact ground energy after 100 GD steps; well below −14, the best possible without entanglement.*
- "Is the noise real hardware?" *No: IBM's calibrated noise models, exact density matrices, no shot noise.*

## Unchanged
- Mon–Wed: slide review, run-throughs, polish. **Thu Nov 26: submit slides.**
- Fri Nov 27: paper day (prep plan §6).
- Nov 28 – Dec 1: Assignment 3 plus mock Q&A.
- Dec 2: final rehearsal. Dec 3: presentation.
