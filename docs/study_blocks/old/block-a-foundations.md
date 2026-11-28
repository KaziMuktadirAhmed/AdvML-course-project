# Block A — foundations (~2 h)

*Slide numbers follow the current 24-slide deck (agenda on slide 2; appendix A1–A3 on slides 22–24). Slides 3–6 rely on this block. Do it first: every later block assumes it.*

## What to read

| Read | Where | Goal |
|---|---|---|
| Barren plateaus vs classical vanishing gradients, all of it | `Claude outputs/study-barren-plateaus-vs-vanishing-gradients.md` (project: `claude/study-barren-plateaus-vs-vanishing-gradients.md`) | Explain *why* barren plateaus happen and how they differ from vanishing gradients |
| The paper explained, §2–4: observables, locality S, the variance formula | `Project/Paper_Explained.md` (project: `claude/paper-explained-zhang2022.md`) | Explain γ² = 1/(4S(L+2)) with numbers |
| The paper itself: Abstract and §4.1 | `Project/NeurIPS-2022-escaping-from-the-barren-plateau-…-Paper-Conference.pdf` | Uniform vs zero vs Gaussian, and why near-identity helps |

## 1. The problem: barren plateaus (slide 3)
- **Say:** "With a random start, the gradient of a quantum circuit shrinks exponentially with the number of qubits."
- **Numbers:**
  - McClean et al. [1]: with uniform random angles, Var[∂θℒ] ∝ 2⁻ᴺ. Each extra qubit halves it.
  - At 15 qubits a typical gradient is about 0.005.
  - Estimating a number that small takes about 33,000 shots per weight, every step. Shot noise is ≈ 1/√shots, so you need 1/√T to be well below 0.005.
  - In our E1 (slide 9) the uniform gradient falls by 0.50× per qubit for one Z₁Z₂ term at 20 blocks: exactly 2⁻ᴺ.
- **Why it happens (one picture):** a deep circuit with random angles scrambles the state almost uniformly over a space of 2ᴺ dimensions. The loss is then almost the same at every random point (it "concentrates" around its average), so its slope is tiny everywhere. More qubits mean a bigger space, so the landscape gets flatter.

## 2. How it differs from vanishing gradients (slide 4)
| | Classical vanishing gradients | Barren plateau |
|---|---|---|
| Gets worse with | **depth** (more layers) | **width** (more qubits) |
| Cause | Products of many small derivatives through layers | The random circuit spreads the state over 2ᴺ dimensions |
| Classical fixes | Xavier/He init, ReLU, residual connections, normalisation | No activations to change, so the start (and the measurement) are the main levers |
| Does a wider classical net suffer? | No: Xavier/He scale the variance with the layer width to compensate | Yes: that's the default for random deep circuits |

- **Be ready for:** "Does a classical network ever have this problem?" *Only for special hard problems, such as learning parity functions. For quantum circuits it's the default for random deep circuits, which is why initialization matters much more.*

## 3. The quantum vocabulary as ML (slide 4)
- **Angles θ = weights.** Our circuit: 10 blocks, 300 angles.
- **Loss = a measured average.** Each run gives ±1 per qubit read, averaged over many shots. Block E §1 covers this with the 700/300-shot example.
- **No backprop on hardware.** Use the parameter-shift rule: 2 circuit runs per weight, so 600 runs per gradient for 300 weights.
- **N qubits need 2ᴺ numbers.** 15 qubits = 32,768 amplitudes, which is why we simulate up to about 15.

## 4. The paper's idea: the variance formula, with numbers (slide 5)
**γ² = 1 / (4 S (L + 2))**
- **S** = the number of qubits in one measured term:
  - 2 for Heisenberg (XX, YY, ZZ on neighbouring pairs);
  - 1 for the classifier (⟨Z₀⟩).
- **L** = the depth count from the paper's Figure 1:
  - one block is CZ ring → R_X layer → R_Y layer, so 10 blocks have 2 × 10 = **20 rotation layers**;
  - the last two (the final R_X, R_Y) aren't counted, so **L = 20 − 2 = 18**;
  - parameters = 20 layers × 15 qubits = 300 ✓.

| Task | S | L | γ² | σ = γ |
|---|---|---|---|---|
| Heisenberg | 2 | 18 | 1/(4·2·20) = **1/160** = 0.00625 | ≈ 0.079 rad |
| Classifier | 1 | 18 | 1/(4·1·20) = **1/80** = 0.0125 | ≈ 0.112 rad |

- **Uniform on [0, 2π]:** variance (2π)²/12 = **3.29**, so it's **526×** the Gaussian's 1/160.
- **Small angles mean near-identity gates.** At θ = 0.08 a rotation barely changes the state, so the circuit starts close to "do nothing". Each measured term then depends on only a few gates, and its gradient stays large.
- **Same spirit as Xavier/He:** the architecture (here S and L) sets the variance. The deeper the circuit, the smaller γ².
- **Why this exact formula (intuition from the supplement's proof):**
  - Each gate on the path to a measured qubit blurs the signal by about (1 − 4γ²), and the proof multiplies S(L + 2) such factors.
  - With γ² = 1/(4S(L+2)), the total blur is (1 − 1/(S(L+2)))^(S(L+2)). For S(L+2) = 40: (1 − 1/40)⁴⁰ = 0.363 ≈ e⁻¹.
  - So however deep the circuit, the total blur stays about e⁻¹. A deeper circuit means each gate must blur less, so the variance is smaller.
- **The guarantee (Theorem 4.1):** with this γ², the expected squared gradient at the start is at least a floor that depends on S and L, **not on N**. For S = 2, L = 18 the floor is 5.6 × 10⁻⁴. Our measured value is ~31,000× above it (Appendix A1, slide 22).

## 5. Uniform vs zero vs Gaussian
| Start | What the circuit looks like | Gradient at the start | Our result |
|---|---|---|---|
| Uniform on [0, 2π] | Random, scrambles the state | ∝ 2⁻ᴺ: vanishes | Heisenberg GD: −20 in 71 steps; classifier GD stuck at chance |
| Zero (all θ = 0) | Exactly the identity | **Exactly 0** on Heisenberg: a symmetric saddle point | Stuck at +14 forever (Heisenberg) |
| Gaussian, γ² = 1/160 | Near the identity, slightly random | Large, and independent of N | −20 in 17 steps; −22.85 after 100 |

- **Why zero is stuck but Gaussian isn't:**
  - At θ = 0 every gradient component cancels by symmetry, and gradient descent never moves.
  - The small random angles of the Gaussian break that symmetry while staying near the identity.
  - "Near zero is good; exactly zero is a saddle point."
- **On the classifier, zero init does train:** the data encoding already rotates the qubits, which breaks the symmetry (Block C).

## 6. Why S matters: local vs global (slide 6)
- The floor L / (Sˢ (L+2)ˢ⁺¹) shrinks quickly as S grows, at L = 18: 4.5 × 10⁻² (S = 1), 5.6 × 10⁻⁴ (S = 2), 2.2 × 10⁻⁸ (S = 4), 6 × 10⁻³⁸ (S = 15 = N).
- Worked example for S = 2: 18 / (2² · 20³) = 18 / 32,000 ≈ 5.6 × 10⁻⁴. Doubling the depth to L = 38 gives 38 / (4 · 40³) ≈ 1.5 × 10⁻⁴: the floor falls polynomially with depth, not exponentially with qubits.
- So the guarantee needs **local** measured terms. A global term (S = N) brings the barren plateau back. Both our tasks use local terms. Block E §1 has the worked numbers.

## Self-check (out loud, no notes)
1. Why does uniform init give 2⁻ᴺ gradients, while classical wide networks don't?
2. What are S and L for our Heisenberg circuit, and for our classifier? Compute γ² for both.
3. Why is zero init stuck on Heisenberg, and why does it train on the classifier?
4. Why is 1/160 called "near-identity"? Give σ in radians and compare it with uniform's variance.
5. What does Theorem 4.1 guarantee, and what doesn't it cover? (Device noise and the optimizer: our Q3 and Q4.)
