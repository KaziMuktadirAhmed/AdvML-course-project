# Speaker notes: 8-minute version (Dec 2)

For the same 24-slide deck as the 10-minute version. The slides don't change, only the speech. The 10-minute notes and the full notes stay as backup for Q&A.

- **Target:** about 7:15 spoken, which leaves about 45 seconds of slack for pointing at plots and slide changes.
- **Length:** about 875 words. That's about 7:00 at a relaxed 125 words a minute, plus pauses at the plots.
- **The split:** about 2:20 for background and setup (slides 1–8), about 4:20 for results (slides 9–17), and about 35 seconds to close (slides 18–19).
- Slides 2, 4, 7, 11 and 16 are "pass-through" slides: one sentence, then move on.
- Appendix slides 22–24 are for Q&A only.
- *Dec 2 evening fixes:* slide 5 ("the proof"), slide 6 (0.05, not 10⁻²), slide 8 (one line on what the Heisenberg chain is), slide 12 (Gaussian beats uniform, but zero has the lowest Adam loss), slide 19 (the shot saving had no device noise). Q&A sheet: `docs/qa_prep_dec3.md`.
- *Dec 3:* added the 387 calculation under slide 14, for Q&A only (not spoken).

| Part | Slides | Time |
|---|---|---|
| Opening and background | 1–8 | 2:20 |
| Reproduction (Q1, Q2) | 9–12 | 1:55 |
| Extensions (Q3–Q5) | 13–17 | 2:25 |
| Limitations and conclusion | 18–19 | 0:35 |
| **Total** | | **7:15** |

---

**1 · Title** [0:08]
Good morning, I'm Kazi. I reproduced Zhang et al., NeurIPS 2022: a Gaussian initialization that avoids barren plateaus. Then I tested it on an ML task and under device noise.

**2 · Agenda** [0:05]
I'll keep the background short and spend most of the time on results.

**3 · Why quantum neural networks are hard to train** [0:15]
With random starting angles, a quantum circuit's gradient shrinks like 2 to the minus N in the number of qubits. That's a barren plateau. Can a better start fix it, like Xavier and He initialization did for deep learning?

**4 · Quantum background through ML analogies** [0:05]
This slide maps the quantum terms to ML terms. I'll leave it for reference.

**5 · The paper's idea** [0:30]
The paper's fix is to draw every angle from a small Gaussian. The circuit sets its variance, just like Xavier and He. For our circuit, the standard deviation is about 0.08 radians, so every gate starts close to the identity. The paper proves this gives a floor on the starting gradient that doesn't depend on the number of qubits. The proof doesn't cover device noise or the optimizer. Those are my Q3 and Q4.

**6 · What is a measured term** [0:40]
So what's a measured term? On each run, every measured qubit gives plus or minus one. A measured term multiplies the outcomes of a few qubits, then averages over many runs. Heisenberg's terms use two neighbouring qubits, and our classifier uses one. The floor depends on how many qubits are in one term, not on the total. With one qubit it's about 0.05, but with all 15 in one term it's 10 to the minus 38. So the guarantee needs local terms, meaning only a few qubits each.

**7 · Research questions** [0:10]
Five questions. Q1 and Q2 reproduce the paper. Q3 to Q5 go beyond it: device noise, the Adam optimizer, and other circuits.

**8 · Experimental setup** [0:28]
Two tasks, both on 15 qubits. The first is the paper's Heisenberg chain. It models 15 interacting quantum magnets in a row, and the goal is to find their lowest-energy state. So the loss is the energy, and the target is minus 25.67. The second is MNIST 3 versus 8. Both use the same 300-weight circuit. I compare three starts, Gaussian, uniform and zero, with five seeds each.

**9 · Q1: Does Gaussian init stop gradients vanishing?** [0:35]
This is the starting gradient size versus the number of qubits, on a log scale.
- Uniform, in blue, halves with every extra qubit. That's the barren plateau.
- Gaussian, in red, stays flat. At 14 qubits the gap is about 590 times.

The theorem's floor also holds. We're well above it, and that check is in Appendix A1. So yes: the Gaussian start keeps the gradient.

**10 · Q2: Does a bigger gradient mean faster training?** [0:35]
This reproduces the paper's Figure 2.
- Gaussian reaches minus 22.85 after 100 steps. The paper reports about minus 22.8.
- It reaches minus 20 in 17 steps. Uniform needs 71, so Gaussian is about four times faster.
- Zero init is stuck at plus 14. With every angle exactly zero, the gradient is exactly zero.

So near zero is good, but exactly zero is a trap.

**11 · Q2: The same question on an ML task** [0:10]
For the ML task, PCA compresses each image to 30 features, and we load them into the same circuit. The sign of one qubit's output is the class.

**12 · Q2: Classifier results** [0:35]
Everyone starts at chance, but Gaussian's starting gradient is 189 times larger.
- **Gradient descent, left:** uniform stays flat for all 100 steps and ends at 58.8 percent. Gaussian trains to 82.5 percent, and it wins in all five seeds.
- **Adam, right:** everyone ends at 87 to 88 percent, and Gaussian still has a lower loss than uniform.

Logistic regression gets 96.5 percent, so the information is in the features. With a uniform start and gradient descent, the circuit just can't find it.

**13 · Q3: Does the advantage survive device noise?** [0:40]
Q3 is my main contribution, because the paper doesn't test noise. I used an IBM noise model calibrated from a real chip, on 5 qubits, with depth from 1 to 8 blocks.
- **Dashed, no noise:** the start barely matters at this size.
- **Solid, with noise:** Gaussian degrades gracefully and uniform collapses. The gap grows from zero at 1 block to 2.19 at 8 blocks.

My explanation is that a near-identity start lets fewer noisy gates affect each measurement. The 7-qubit model shows the same thing.

**14 · Q3: What does it cost in measurements?** [0:25]
On real hardware, every gradient is estimated from repeated measurements, called shots. To reach 70 percent of the target energy, Gaussian needs 6.3 million shots and uniform needs 24 million. That's 3.8 times fewer.

> **If asked: where does "387 circuit runs per step" come from?** *(Q&A only, don't say this in the talk)*
>
> | Step | Count | Result |
> |---|---|---|
> | 1. Weights | 8 qubits × 4 blocks × 2 rotations (RX, RY) | **64** |
> | 2. Shifted circuits | 2 per weight (shift up, shift down) = 64 × 2 | **128** |
> | 3. Add the unshifted circuit | to measure the current energy: 128 + 1 | **129** |
> | 4. Measurement settings | X, Y and Z, because a shot measures each qubit in only one basis: 3 × 129 | **387** |
>
> - Formula: 3 × (2P + 1), with P = 64.
> - Each setting gives all 7 neighbour terms of its type (all XX, all YY or all ZZ) from the same shots.
> - Each run uses 1,000 shots, so one step is 387 × 1,000 = **387,000 shots**.
> - Check: 6.3M ÷ 387,000 ≈ 16 steps for Gaussian. 24M ÷ 387,000 ≈ 62 steps for uniform.
> - **Say:** "64 weights, two shifted runs each plus one unshifted run, makes 129. Each is measured in three settings, X, Y and Z. So that's 387."

**15 · Q4: Does Adam make the initialization irrelevant?** [0:25]
Q4: doesn't Adam fix this?
- **Without noise:** mostly yes. Uniform with Adam catches up.
- **With noise:** no. Adam narrows the gap from 2.19 to 1.66, but it doesn't close it.

**16 · Q5: Circuit variants** [0:05]
Q5 asks if this works for other circuits. I trained six on MNIST.

**17 · Q5: Does it work for any circuit?** [0:25]
Strongly entangling layers get the best accuracy, 92.8 percent, but Gaussian gives them no gradient advantage. The paper's circuit gets 89.4 percent with a 55 times advantage. So the variance rule belongs to the circuit it was derived for.

**18 · Limitations** [0:15]
The two main limitations: the noise is simulated at 5 to 7 qubits, so real hardware is the next step. And this is about trainability, not quantum advantage. The rest are on the slide.

**19 · Conclusion** [0:20]
To wrap up: Gaussian initialization stops gradients vanishing and trains faster with gradient descent on both tasks. Under device noise, its advantage grows with depth and survives Adam. It also needs about four times fewer shots. But it's tied to the paper's circuit.

Thank you, I'm happy to take questions.

---

## What moved to Q&A (compared with the 10-minute version)

- **Slide 3:** the "angles are weights, trained with gradient descent" framing, the 0.005 gradient at 15 qubits, and the ~33,000 shots per weight.
- **Slide 4:** the whole bullet list (2^N numbers, ±1 measurements, two circuit runs per gradient component).
- **Slide 5:** the variance formula 1/(4S(L+2)) = 1/160, and the names Theorem 4.1 and Corollary 4.3.
- **Slide 6:** the middle rows of the floor table (S = 2: 5.6 × 10⁻⁴; S = 4: 2 × 10⁻⁸).
- **Slide 8:** 10 blocks, the GD/Adam pairing, PennyLane and Qiskit Aer.
- **Slide 9:** 20 blocks, and the "31,000× above the floor" figure.
- **Slide 11:** the 392-qubit argument, two features per qubit, MSE loss.
- **Slide 12:** the 44–47% starting accuracy.
- **Slide 13:** the FakeManila name and the light-cone wording.
- **Slide 14:** 8 qubits and 387 circuit runs per step (calculation in the box under slide 14).
- **Slide 15:** uniform's fragile Adam solution (−7.37 without noise, −1.73 with it).
- **Slide 17:** the 0.73× figure for strongly entangling layers.
- **Slide 18:** zero init is stuck only on Heisenberg, and Cerezo et al. on classical simulability.
