# Block F — the Heisenberg experiments in detail (~1.5 h)

*Slide numbers follow the current 24-slide deck (agenda on slide 2; appendix A1–A3 on slides 22–24). All numbers are in `docs/results_log.md` (project: `claude/results-log.md`).*

*Everything on slides 9, 10, 13, 14 and 15 (and Appendix A1, A2) is the Heisenberg task. Goal: explain what the model is, why it's a good test, what we ran, and what came out, with the numbers.*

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

### 3. E1 → Q1: gradient at the start vs qubits and depth (slide 9, Appendix A1)
- **What we did:** for N = 4, 6, …, 14 qubits and 2, 5, 10, 20 blocks, drew 100 random starting points per initialization and computed the gradient size 𝔼‖∇ℒ‖², for the full H and for a single Z₁Z₂ term. No training. About 9,600 gradients, 6 minutes.
- **Uniform:** a barren plateau that gets steeper with depth. Per extra qubit the per-parameter squared gradient is multiplied by 1.02 (2 blocks, no decay), 0.90 (5), 0.70 (10) and **0.57 (20 blocks)**; for one Z₁Z₂ term at 20 blocks, 0.50, i.e. exactly halving: 2⁻ᴺ.
- **Gaussian:** factor ≈ 1.0 per qubit, i.e. flat. At 14 qubits Gaussian / uniform = 2.4× (2 blocks), 9.1× (5), 68× (10), **586× (20)**.
- **Theorem 4.1 check (Appendix A1):** on one Z₁Z₂ term, the measured average sits 437× (L = 2) to 223,000× (L = 38) above the floor, about 31,000× at L = 18. No single draw out of 2,400 falls below it.
- **Zero:** exactly 0 in every cell.
- **Be ready for:** "Why does uniform level off between 12 and 14 qubits at 10 blocks?" *10 blocks isn't deep enough to look fully random at that width; at 20 blocks the decay continues.*

### 4. E2 → Q2 and Q4: training, reproducing the paper's Fig. 2 (slides 10 and 15)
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

### 5. E4b → Q3: device noise, our main contribution (slide 13, Appendix A2)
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

### 6. E4b-Adam → Q4: does Adam close the gap under noise? (slide 15)
- Same 5-qubit noisy setup, blocks 2, 4, 6, 8, now with Adam. 56 runs.
- Gap at 8 blocks: **2.19 with GD → 1.66 with Adam**. Adam narrows it at every depth but never closes it.
- **Uniform + Adam finds a good but fragile solution:** without noise its angles give −7.37 (better than Gaussian's −6.88), but with noise they give −1.73 vs Gaussian's −3.39. Noise costs uniform 5.6 and Gaussian 3.5.
- **Take-away:** under noise, Gaussian helps in two ways: it trains (visible with GD), and what it finds is robust to noise (visible with Adam).

### 7. E4 → Q3: shot cost (slide 14)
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
