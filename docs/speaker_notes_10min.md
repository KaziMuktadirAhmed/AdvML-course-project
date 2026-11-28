# Speaker notes: 10-minute version (draft, Nov 28)

For the current 24-slide deck (slides unchanged). The full notes in `slides_notes.pdf` stay as backup for Q&A.

- **Target:** about 9:15 spoken, which leaves ~45 s of slack.
- **Length:** ~1,150 words. That's about 8:15 at a brisk 140 words a minute, or about 9:15 at a relaxed 125 with pauses to point at the plots.
- The time in brackets is the budget for each slide.
- Slides 2, 16 and 11 are "pass-through" slides: one or two sentences, then move on.
- Appendix slides 22–24 are for Q&A only.

| Part | Slides | Time |
|---|---|---|
| Opening | 1–2 | 0:20 |
| Problem and background | 3–6 | 2:20 |
| Questions and setup | 7–8 | 0:50 |
| Reproduction (Q1, Q2) | 9–12 | 2:15 |
| Extensions (Q3–Q5) | 13–17 | 2:30 |
| Limitations and conclusion | 18–19 | 1:00 |
| **Total** | | **9:15** |

---

**1 · Title** [0:10]
Good morning, I'm Kazi. I'm presenting a reproduction of Zhang et al., NeurIPS 2022: a Gaussian initialization that avoids barren plateaus in deep quantum circuits. I also test it on an ML task and under device noise.

**2 · Agenda** [0:10]
The plan: the problem, the paper's idea, five questions, the results, and what didn't match.

**3 · Why quantum neural networks are hard to train** [0:40]
A variational quantum circuit can stand in for a neural network: the rotation angles are the weights, a measured value is the output, and we train it with gradient descent.

The problem: McClean et al. showed that with random starting angles, the gradient shrinks like 2 to the minus N in the number of qubits. At 15 qubits it's about 0.005, and estimating that takes around 33,000 shots per weight, every step.

Deep learning fixed vanishing gradients partly with better initialization, like Xavier and He. Can a better start do the same here?

**4 · Quantum background through ML analogies** [0:30]
Quickly, the vocabulary.
- N qubits need 2 to the N numbers, so we simulate up to about 15.
- Angles are the weights.
- The loss is a measured average: each run gives plus or minus one, and we average over many shots.
- There's no backprop on hardware, so each gradient component costs two circuit runs.
- A barren plateau is a vanishing gradient caused by more qubits, not more layers.

**5 · The paper's idea** [0:45]
The paper's fix: draw every angle from a Gaussian with variance 1 over 4 S times L plus 2. S is how many qubits a measured term touches, and L is the number of rotation layers. For our Heisenberg circuit that's 1 over 160, a standard deviation of about 0.08 radians, so every gate starts close to the identity. Like Xavier and He, the architecture sets the variance.

Theorem 4.1 then guarantees a floor on the starting gradient that depends on depth, not on the number of qubits. Corollary 4.3 says a finite number of shots is enough. Neither covers device noise or the optimizer. Those are my Q3 and Q4.

**6 · What is a measured term** [0:25]
The key word is *local*. The floor depends on S, not on N. Heisenberg terms touch 2 qubits, and our classifier reads 1. But the floor falls fast as S grows: from 10 to the minus 2 at S = 1, to 10 to the minus 38 if one term measured all 15 qubits. So the guarantee needs local measurements, and both our tasks use them.

**7 · Research questions** [0:20]
Five questions. Q1 and Q2 reproduce the paper: do gradients stop vanishing, and does that mean faster training? Q3 to Q5 go beyond it: device noise, whether Adam makes the start irrelevant, and whether it works for other circuits.

**8 · Experimental setup** [0:30]
Two tasks, both on 15 qubits:
- The paper's Heisenberg chain. The loss is the energy, and the target is minus 25.67.
- MNIST 3 versus 8.

The same circuit for both: 10 blocks, 300 weights. Three starts, Gaussian, uniform and zero, with gradient descent and Adam, five seeds each. PennyLane for noiseless runs, and Qiskit Aer with IBM noise models for noisy ones.

**9 · Q1: Does Gaussian init stop gradients vanishing?** [0:40]
This is the average squared gradient at the start versus the number of qubits, at 20 blocks, on a log scale.
- Uniform, in blue, halves with every extra qubit: McClean's 2 to the minus N.
- Gaussian, in red, stays flat. At 14 qubits the gap is about 590 times.

I also checked the theorem's floor directly. We're about 31,000 times above it, so it holds, but it's loose. That's in Appendix A1. So yes: the Gaussian start keeps the gradient.

**10 · Q2: Does a bigger gradient mean faster training?** [0:35]
This reproduces the paper's Figure 2.
- Gaussian reaches minus 22.85 after 100 steps; the paper reports about minus 22.8.
- It reaches minus 20 in 17 steps. Uniform needs 71, so Gaussian is about four times faster.
- Zero init is stuck at plus 14: every angle exactly zero gives a gradient of exactly zero.

So near zero is good, but exactly zero is a saddle point.

**11 · Q2: The same question on an ML task** [0:20]
Now the ML task. 784 pixels would need 392 qubits, so PCA compresses each image to 30 features, two per qubit as rotation angles. Then the same 10 blocks. The output is Z on qubit 0, and its sign is the class. The loss is MSE.

**12 · Q2: Classifier results** [0:40]
Everyone starts at chance, 44 to 47 percent, but Gaussian's starting gradient is 189 times larger.
- **Gradient descent, left:** uniform stays flat at chance-level MSE for all 100 steps and ends at 58.8 percent. Gaussian trains to 82.5 percent, in all 5 seeds.
- **Adam, right:** everyone ends at 87 to 88 percent, and Gaussian still has the lowest MSE.

Logistic regression gets 96.5 percent, so the information is in the features. With a uniform start and gradient descent, the circuit just can't find it.

**13 · Q3: Does the advantage survive device noise?** [0:45]
Q3 is my main contribution: realistic device noise, which the paper doesn't test. I used IBM's FakeManila noise model, calibrated from a real chip, with Heisenberg on 5 qubits and depth from 1 to 8 blocks.
- **Dashed, no noise:** the start barely matters at 5 qubits.
- **Solid, with noise:** Gaussian degrades gracefully and uniform collapses. The gap grows from zero at 1 block to 2.19 at 8 blocks.

My explanation: a near-identity start keeps each measured term's light cone small, so fewer noisy gates affect it. The 7-qubit model shows the same; that's Appendix A2.

**14 · Q3: What does it cost in measurements?** [0:30]
The other half of Q3 is cost. On hardware, gradients come from shots, and at 8 qubits each training step costs 387 circuit runs. To reach 70 percent of the ground energy, Gaussian needs 6.3 million shots and uniform 24 million: 3.8 times fewer.

**15 · Q4: Does Adam make the initialization irrelevant?** [0:30]
Q4: doesn't Adam fix this?
- **Without noise:** mostly yes. Uniform with Adam catches up, as in the paper's own Figure 2.
- **With noise:** no. Adam narrows the 8-block gap from 2.19 to 1.66 but doesn't close it.

And uniform's Adam solution is fragile: minus 7.37 without noise, but minus 1.73 with it.

**16 · Q5: Circuit variants** [0:10]
Q5: is this specific to the paper's circuit? I trained six circuits on MNIST at 10 qubits, and only the circuit changes.

**17 · Q5: Does it work for any circuit?** [0:35]
Strongly entangling layers reach the best accuracy, 92.8 percent, but Gaussian gives them no gradient advantage: 0.73 times. The paper's circuit gets 89.4 percent with a 55 times advantage. So the variance rule belongs to the circuit it was derived for. That's why I keep the paper's circuit everywhere else.

**18 · Limitations** [0:30]
Limitations:
- The classifier trails logistic regression. This is about trainability, not quantum advantage.
- The noise is simulated, at 5 to 7 qubits, so real hardware is the next step.
- Zero init is stuck only on Heisenberg.
- Cerezo et al. point out that circuits that avoid barren plateaus may be classically simulable.

**19 · Conclusion** [0:30]
To wrap up:
- Gaussian initialization stops gradients vanishing, and that means faster training with gradient descent on both tasks.
- Under device noise the advantage grows with depth and saves shots, and Adam doesn't remove it.
- But it's tied to the paper's circuit.

Thank you; I'm happy to take questions.

---

## What was cut, and where it went

These are left out of the talk but kept for Q&A. They're all in the full notes and the study blocks.

- **Slide 4, how the measured average becomes each loss:** sum to the energy for Heisenberg, or MSE on ⟨Z₀⟩ for the classifier. See Block E §1.
- **Slide 5:** the 526× variance ratio vs uniform, γ² = 1/80 for the classifier, the 5.6 × 10⁻⁴ floor, and the detail of Corollary 4.3.
- **Slide 6:** the full floor table (S = 2: 5.6 × 10⁻⁴; S = 4: 2 × 10⁻⁸). See Block E §1.
- **Slide 8:** learning rate 0.01, and the list of metrics.
- **Slide 10:** −19.0 at step 10, and the Adam crossover (it's on slide 15 now).
- **Slide 11:** 11,982 / 1,984 images, PCA fitted on training images only (73% of the variance), angles in [0, π], the 16–18-qubit simulator limit, batch 16.
- **Slide 12:** zero init with GD levels off at ~0.6 MSE; Adam at step 40, 0.65 vs 0.51.
- **Slide 13:** gate errors, T1/T2 and readout, and zero init escaping after a delay.
- **Slide 14:** zero init needs 9.8 M shots, and ~18 M shots are saved.
- **Slide 16:** the walk-through of all six circuit sketches and the legend.
- **Slide 17:** no entanglement 73%, plain re-uploading 59%.
- **Slide 18:** Theorem 4.2 and the chemistry experiment not reproduced.
- **Slide 19:** next steps beyond real hardware.
