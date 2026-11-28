# Block E — how a VQC is trained and used (~1.5 h)

*Slide numbers follow the current 24-slide deck (agenda on slide 2; appendix A1–A3 on slides 22–24). All numbers are in `docs/results_log.md` (project: `claude/results-log.md`).*

*Goal: be able to explain, at the whiteboard and with numbers, what the circuit outputs, how one training step works, and what you do with the trained circuit afterwards. Slides 4, 6 and 11 rely on this.*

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

**Why S = N is bad (slide 6).** A term's value is the average of a product of S outcomes, and every extra qubit in the product multiplies in another factor that pulls the average toward 0. Rough picture: if each qubit's own ⟨Z⟩ were 0.9 and the qubits were independent, a 1-qubit term is 0.9, a 2-qubit term 0.9² = 0.81, and a 15-qubit term 0.9¹⁵ ≈ 0.21. The gradient of the term shrinks even faster, and that is exactly the S-dependence in Theorem 4.1's floor L / (Sˢ (L+2)ˢ⁺¹):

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
- 8 qubits, 4 blocks, P = 64: 2·64·3 + 3 = **387 circuit runs per step** (the E4 number on slide 14);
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
