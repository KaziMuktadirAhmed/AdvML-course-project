# Speaker notes: ML-focus deck

*Canva design DAHbnNgW7_Y, "Quantum ML Reproduction (ML focus)". Exported Nov 22, 2026. These notes are also in each slide's presenter notes in Canva; if you edit them there, this file goes out of date.*

**Timing plan (main talk ≈ 15:20, at about 130 words per minute):**

| # | Slide | Time |
|---|---|---|
| 1 | Title | 0:20 |
| 2 | Why quantum neural networks are hard to train | 1:00 |
| 3 | Quantum background through ML analogies | 1:00 |
| 4 | The paper's idea | 1:15 |
| 5 | Setup: two tasks, three initializations | 1:00 |
| 6 | E1 | 1:15 |
| 7 | E2 | 1:15 |
| 8 | A quantum classifier on MNIST | 1:30 |
| 9 | Classifier results | 1:45 |
| 10 | E4b: device noise | 1:45 |
| 11 | Does Adam close the gap under noise? | 1:00 |
| 12 | E4: shot cost | 0:50 |
| 13 | Limitations | 1:00 |
| 14 | Conclusion | 0:45 |

If the run-through is long, merge slide 11 into 10 (saves ~1:00) or shorten slide 3 to 0:40.

---

## Main talk

### 1. Title [~20 s]
Good morning. I'm Kazi. Today I'm presenting a reproduction of Zhang et al., NeurIPS 2022, which proposes a Gaussian initialization to avoid barren plateaus in deep variational quantum circuits. I'll also show two extensions: a machine-learning task, and simulated device noise.

### 2. Why quantum neural networks are hard to train [~1:00]
A variational quantum circuit is a quantum neural network: the rotation angles are its weights, a measured value is its output, and we train it with gradient descent.

The problem: McClean et al. showed that with random initialization the gradient variance shrinks like 2 to the minus N, where N is the number of qubits. At 15 qubits a typical gradient is about 0.005. Estimating a number that small from measurements takes about 33,000 shots per parameter per step.

So this is the quantum version of vanishing gradients, except it happens in the width, the number of qubits, not the depth. Deep learning fixed its version partly with better initialization, like Xavier and He. The paper asks: can a better starting point do the same for quantum circuits?

### 3. Quantum background through ML analogies [~1:00]
Only the quantum terms I need, each mapped to an ML idea.

N qubits are described by 2 to the N numbers. That is why simulating them is expensive, and why we stop at about 15 qubits.

The rotation angles play the role of weights. The measured energy, or more generally an observable, plays the role of the loss.

Gradients: on hardware we can't backpropagate, so we use the parameter-shift rule. Each gradient component costs two circuit runs, so a model with P weights needs 2P runs per step. That's why gradients are expensive, and why tiny gradients are a real problem.

And a barren plateau is like vanishing gradients, but caused by the number of qubits.

### 4. The paper's idea: a depth-aware Gaussian initialization [~1:15]
The fix the paper proposes: draw every angle from a Gaussian with mean zero and variance gamma squared equals 1 over 4 S times (L plus 2).

S is how many qubits each term of the observable touches: 2 for the Heisenberg nearest-neighbour terms, 1 for our classifier's single-qubit readout. L is the depth.

For our 15-qubit circuit, S = 2 and L = 18, so gamma squared is 1 over 160: a standard deviation of about 0.08 radians, under 5 degrees. A uniform start on 0 to 2 pi has variance 3.29, so it's 526 times wider.

Small angles mean the circuit starts close to the identity. This is the same spirit as Xavier or He initialization: the variance is set by the architecture.

Theorem 4.1 then says the gradient's lower bound shrinks only polynomially with depth, not exponentially with qubits.

### 5. Setup: two tasks, three initializations [~1:00]
I test this on two tasks.

Task 1 is the paper's own benchmark: a 15-qubit Heisenberg chain. The loss is the energy, and the target is the ground energy, minus 25.67.

Task 2 is a machine-learning task: classifying MNIST 3s versus 8s, also on 15 qubits. I'll describe it in a moment.

Both use the same circuit family: 10 blocks of a CZ ring followed by RX and RY rotations, which is 300 weights.

I compare three initializations, Gaussian, uniform and zero, with plain gradient descent and with Adam, learning rate 0.01, five seeds each.

I measure gradient size, steps to a target, test accuracy and MSE, and hardware cost in shots and circuit runs. PennyLane for noiseless runs; Qiskit Aer with an IBM device noise model for noisy ones.

### 6. E1: the barren plateau is real, and Gaussian init removes it [~1:15]
First: is the barren plateau real in our setup?

This is the gradient at initialization versus the number of qubits, at 20 blocks, on a log scale.

Blue is uniform initialization: the gradient halves with every extra qubit. That's exactly the 2 to the minus N behaviour McClean predicted.

Red is Gaussian: flat. It doesn't care how many qubits there are.

At 14 qubits the gap is about 590 times.

I also checked the paper's Theorem 4.1 bound: the measured gradients sit 4 to 5 orders of magnitude above it, so the bound holds but is loose. That's in the backup slides.

Take-away: with a random start, the signal needed for training disappears exponentially; the Gaussian start keeps it.

### 7. E2: the paper's Figure 2, reproduced [~1:15]
Next, I reproduced the paper's Figure 2: training the 15-qubit Heisenberg model with gradient descent.

Red, Gaussian, drops fast: minus 19.0 after 10 steps and minus 22.85 after 100. The paper reports about minus 19 and minus 22.8, so it matches.

Gaussian reaches minus 20 in 17 steps; blue, uniform, needs 71. About four times faster.

Green, zero initialization, is stuck at 14 forever. With every angle exactly zero, the gradient is exactly zero: a symmetric saddle point.

So near zero is good, but exactly zero is bad. The Gaussian's small random spread is what breaks the symmetry.

One honest note: with Adam, uniform catches up and even ends slightly lower. The paper's Figure 2 shows the same crossover. I come back to it under limitations.

### 8. A quantum classifier on MNIST [~1:30]
Now the machine-learning task.

MNIST, digits 3 versus 8. They share curves on the right, so it isn't trivial. That's 11,982 training images and 1,984 test images.

Each image has 784 pixels. If I encode two values per qubit as rotation angles, 784 pixels would need 392 qubits. A laptop simulator can train about 16 to 18 qubits, because memory and time double with every qubit.

So I compress with PCA to 30 features. PCA is fitted on the training images only, keeps 73% of the variance, and each feature is mapped to an angle between 0 and pi.

The circuit: each qubit gets two features, as an RY and an RX rotation. Then the same 10 blocks as before, 300 weights. The output is the measured Z value on qubit 0, a number between minus 1 and 1; its sign is the predicted class. Loss is MSE against plus or minus 1 labels, 100 steps, batch 16.

No classical layers after the circuit: the quantum circuit does all the learning.

### 9. Classifier: only the starting point changes [~1:45]
Results. First: every initialization starts at chance, 44 to 47% test accuracy, so nobody gets a head start. But the gradient at the start is 189 times larger with Gaussian.

Left panel, gradient descent. Blue, uniform, is a flat line at MSE 1, which is chance, for all 100 steps. Its gradient stays around 0.04, and it ends at 58.8% accuracy. Red, Gaussian, trains: 82.5%, better in all 5 seeds. Green, zero, also trains here, because the data encoding breaks its symmetry, but it levels off around 0.6 while Gaussian keeps improving.

Right panel, Adam. Adam rescales small gradients, so uniform does escape, but late: at step 40 it's at MSE 0.65 when Gaussian is at 0.51. All three end at 87 to 88% accuracy, and Gaussian still has the lower MSE in 5 of 5 seeds.

For reference, logistic regression on the same 30 features gets 96.5%. So the information is in the features. The question is whether the quantum model can find it, and with a uniform start and gradient descent, it can't.

### 10. E4b: under device noise, the gap grows with depth [~1:45]
This is my main contribution, something the paper doesn't test: realistic device noise.

I used IBM's FakeManilaV2 noise model, which is calibrated from a real device: gate errors, T1 and T2 decay, readout errors and the real qubit connectivity. Heisenberg model, 5 qubits, and I vary the depth from 1 to 8 blocks.

Dashed lines, no noise: initialization barely matters. At 5 qubits there's no barren plateau from width.

Solid lines, with noise: Gaussian, red, degrades gracefully as the circuit gets deeper. Uniform, blue, collapses. The gap grows from zero at 1 block to 2.19 at 8 blocks: minus 3.19 versus minus 1.00.

Why? A circuit that starts near the identity keeps each measured term's light cone small, so fewer noisy gates affect it.

Green, zero init, behaves like Gaussian after a short delay: the noise itself breaks the symmetry.

### 11. Does Adam close the gap under noise? [~1:00]
Since Adam closed the gap without noise, does it close it with noise?

This plots the gap, uniform minus Gaussian energy, against depth. Black is gradient descent, purple is Adam.

Adam narrows it but doesn't close it: 1.66 instead of 2.19 at 8 blocks.

And something interesting happens: with Adam, uniform finds parameters that are actually better without noise, minus 7.37, but fall apart with noise, minus 1.73. Its solutions are fragile.

I also ran the classifier under device noise, on 5 qubits; it's in the backup. Same pattern with gradient descent: 76.9% for Gaussian versus 66.5% for uniform.

### 12. E4: fewer measurements, the hardware axis [~0:50]
Finally, the hardware cost. On a real device gradients come from repeated measurements, called shots.

At 8 qubits and 4 blocks, every training step costs 387 circuit runs.

To reach 70% of the ground energy at 1,000 shots per circuit: Gaussian needs 6.3 million shots, zero init 9.8 million, and uniform 24 million.

That's 3.8 times fewer shots with Gaussian initialization, about 18 million shots saved.

### 13. Limitations and what didn't match [~1:00]
Some honest limitations.

With Adam, uniform catches up. That's consistent with the paper's own Figure 2, and on the classifier the final accuracies are equal.

The classifier is small: 87 to 88% versus 96.5% for logistic regression. This project studies trainability, not quantum advantage.

The advantage depends on the circuit: for strongly entangling layers, a small-angle start gives no larger gradient. That's in the backup.

Zero init trains on the classifier, because the data breaks its symmetry; it's only stuck on Heisenberg.

And the noisy simulations are limited to 5 to 7 qubits, without shot noise. Cerezo et al. also point out that circuits that provably avoid barren plateaus may be classically simulable.

### 14. Conclusion and future work [~0:45]
To wrap up, three take-aways.

One: I reproduced the paper. Gaussian initialization avoids the barren plateau, and the training curves match.

Two: on a real machine-learning task where every initialization starts at chance, Gaussian trains with plain gradient descent while uniform stays stuck.

Three, my main new result: under realistic device noise the advantage grows with depth, and it saves measurements.

Next steps would be a run on real hardware, data re-uploading and multi-qubit readout to raise the accuracy, and initialization rules for other circuit designs.

Thank you. I'm happy to take questions.

---

## Not presented / Q&A

### 15. References
Not presented: skip straight to the Thank-you slide. Leave this up only if someone asks for a source.

### 16. Thank you · Questions
Quick answers to have ready:
- **Why does Gaussian help?** It starts near the identity, so each gradient depends on only a few gates and stays large.
- **Why not zero init?** Exactly zero is a symmetric saddle on Heisenberg: the gradient is exactly zero.
- **Is the noise real hardware?** No: IBM's calibrated fake-backend noise models, exact density matrices, no shot noise.
- **Why is the classifier worse than logistic regression?** It's a small model with one encoding and one-qubit readout; the question is trainability, not beating classical models.
- **What's new versus the paper?** The device-noise study (E4b) and the ML task where every init starts at chance.

### 17. Backup: the same classifier on 8×8 digits (S2b)
*Use if asked whether the classifier result depends on the dataset, or about the earlier digits experiment.*

Before MNIST I ran the same 15-qubit classifier on scikit-learn's 8 by 8 digits: 249 training images and 108 test images, 30 PCA features. Same picture: the gradient at the start is 314 times larger with Gaussian; with gradient descent uniform is stuck at MSE 0.968 while Gaussian reaches 0.348; Adam narrows the gap. MNIST is about 50 times more data and a standard benchmark, so it became the main slide.

### 18. Backup: S2 vs S2b classifier
*Use if asked about a head start, or why the classifier has two features per qubit.*

My first classifier, S2, put one feature per qubit. Near zero angles that circuit outputs roughly cos of the first PCA feature, which on its own is already an 86% classifier. So Gaussian and zero init started with a useful function, not just a large gradient: a confound. With two features per qubit, the near-identity output is cos(x1) times cos(x16), which is at chance, about 51%. Every init then starts at chance, and Gaussian still trains while uniform doesn't. That's why the main results use the two-feature encoding.

### 19. Backup: noisy simulation at 7 qubits
*Use if asked whether the device-noise result holds beyond 5 qubits.*

Same experiment on a 7-qubit IBM noise model, FakeNairobiV2, at 2 and 3 blocks. Gaussian beats uniform both with and without noise. Under noise the gap is larger than at 5 qubits, 0.62 and 0.80, Gaussian's spread across seeds is about 10 times smaller, and the noise penalty on the learned parameters is about half. Larger noisy simulations aren't feasible on a laptop: a density matrix grows as 4 to the N.

### 20. Backup: Theorem 4.1 bound check
*Use if asked whether Theorem 4.1 actually holds.*

Theorem 4.1 gives a lower bound on the gradient norm under Gaussian initialization. I checked it for a two-qubit ZZ observable across 4 to 14 qubits and 2 to 20 blocks. Even the smallest gradient out of 100 random draws stays above the bound, and the average sits 4 to 5 orders of magnitude above it. So the bound holds but is loose: it shrinks with depth, while the measured gradient actually grows with depth.

### 21. Backup: angle convention
*Use if asked why the gate angles are 2θ, or about matching the paper's variance.*

The paper defines a rotation as e to the minus i theta X. PennyLane and Qiskit define it as e to the minus i theta X over 2. So one paper unit is two library units, and my circuits apply 2 theta. I keep all parameters in the paper's units, so the variance 1 over 160, the learning rate and the gradient norms are directly comparable with the paper. I verified this against Lemma B.1 in the paper's appendix: the wrong convention gives a clearly different value, 0.994 instead of 0.976.

### 22. Backup: the classifier under device noise (S3c)
*Use if asked whether the classifier was tested under device noise.*

Yes, on 5 qubits. A 15-qubit noisy simulation would need a 17-gigabyte density matrix and 601 circuits per image per step. MNIST 3 versus 8, 10 PCA features, 4 blocks, IBM FakeManilaV2 noise, 3 seeds. With gradient descent and noise, Gaussian reaches 76.9% and uniform 66.5%, better in all 3 seeds, and noise cuts uniform's gradient about three times. Being honest: at 5 qubits noise barely widens the gap, Gaussian starts below chance, and zero init does best here. I also checked that the Qiskit circuit matches PennyLane to 10 to the minus 14.

### 23. Backup: is the advantage ansatz-specific?
*Use if asked why I didn't use a better circuit, or whether the result depends on the circuit.*

I compared six circuit designs at 10 qubits on MNIST, with only the circuit changing. Strongly entangling layers reach the best accuracy, 92.8%, but for them Gaussian initialization gives no larger gradient than uniform: 0.73 times. The paper's circuit reaches 89.4%, has the best MSE, and a 55-times gradient advantage. Without entanglement it drops to 73%, and plain data re-uploading fails at 59%. So the advantage is specific to the circuit the variance rule was derived for, which is why I keep the paper's circuit: it's a reproduction.
