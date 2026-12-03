# Q&A prep and final rehearsal (Dec 3 talk)

*For the 8-minute talk. The speech is `claude/speaker-notes-8min.md` (local: `docs/speaker_notes_8min.md`). All numbers come from `claude/results-log.md`. Appendix: A1 = slide 22 (Theorem 4.1 check), A2 = slide 23 (7-qubit noise), A3 = slide 24 (noisy classifier).*

## Tonight's rehearsal

1. **Timed run 1, with notes.** Write down where you are at three checkpoints:
   - starting slide 9: about **2:15**
   - starting slide 13: about **4:15**
   - starting slide 18: about **6:30**
   - The per-slide times in the notes add up to about 6:45. The table says 7:10. Trust the stopwatch, not the table.
2. **Timed run 2, notes only for slides 1–8.** Slides 9–17 are the results, and you should be able to say them while looking at the plots.
3. **Mock Q&A.** Pick 10 questions below at random. Answer each one out loud in **under 30 seconds**, then check the answer here.
4. **If you run over 7:30,** cut these in order:
   - Slide 9: "The theorem's floor also holds…" (A1 covers it)
   - Slide 13: "The 7-qubit model shows the same thing." (A2 covers it)
   - Slide 12: the logistic regression sentence (slide 18 says it)

### The four fixes made tonight (say the new version)
- **Slide 5:** "*The proof* doesn't cover device noise or the optimizer." The paper *does* run Adam in its Figure 2, without noise. Only the theorem says nothing about it.
- **Slide 6:** the one-qubit floor is **0.05** (4.5 × 10⁻²), not 10⁻². The slide's table says 4.5 × 10⁻², so the speech now matches it.
- **Slide 12:** with Adam, Gaussian has a lower loss than **uniform**, but **zero init has the lowest** (MSE 0.467 vs 0.483). The old line "Gaussian still has the lowest loss" was wrong.
- **Slide 19:** the shot saving (slide 14) had **no device noise**, only shot noise. So it's no longer listed "under noise".

---

## Background and theory (slides 3–6)

**"Is it the gradient that shrinks like 2⁻ᴺ, or its variance?"**
The average gradient is zero, so what shrinks is the average *squared* gradient. Every "×" in my talk is a ratio of squared gradients (slide 8 says so). So 590× in squared gradient is about √590 ≈ **24× in size**, and 189× is about 14×.

**"Where does 0.08 radians come from? Is it the same for the classifier?"**
γ² = 1 / (4S(L + 2)), with L = 18 rotation layers for 10 blocks.
- Heisenberg, S = 2: γ² = 1/160, so σ ≈ 0.079.
- Classifier, S = 1: γ² = 1/80, so σ ≈ 0.11.
- A uniform start on [0, 2π] has variance π²/3 ≈ 3.3. That's 526× more than 1/160.
- *Trap:* the paper's circuits apply 2θ, so the actual rotation angle has a spread of about 0.16 rad.

**"Isn't this just 'start near the identity'? That sounds trivial."**
Starting *exactly* at the identity is a trap: zero init sits at +14 forever on Heisenberg (slide 10). The small random spread breaks that symmetry. The paper's contribution is the variance that does this with a guarantee that depends on depth, not on the number of qubits.

**"Heisenberg measures all 15 qubits. Why is S = 2?"**
S counts the qubits multiplied together in *one* term, not the qubits measured per shot. We measure all 15 every shot, in 3 settings (X, Y, Z). But each of the 42 terms multiplies just 2 neighbours. Adding terms up doesn't shrink the signal. Multiplying more qubits into one term does. Floor at S = 2: 5.6 × 10⁻⁴. At S = 15: 6 × 10⁻³⁸.

**"Your Q5 'all-qubit readout' averages every qubit. Isn't that global?"**
No. It averages 10 separate one-qubit terms, so S = 1 for each. Its gradient advantage was 28×, against 55× for the single readout. It's still local.

**"Does Theorem 4.1 actually hold?"** → A1 (slide 22)
Yes, with a lot of room. On a single ZZ term the measured average is about 31,000× above the floor at our depth. Not one of 100 random draws falls below it. So the bound is correct but loose.

**"Is a barren plateau just the vanishing-gradient problem?"**
No. Classical vanishing gradients come from *depth*: many small factors multiplied by the chain rule. Better init or residual connections fix them. A barren plateau comes from *width*: N qubits describe 2ᴺ numbers, and a random circuit spreads the signal over all of them. That's why it scales with qubits.

---

## Reproduction (slides 9–10)

**"Why is Q1 plotted at 20 blocks when you train at 10?"**
At 10 blocks the uniform curve levels off between 12 and 14 qubits. The circuit isn't deep enough to look fully random at that width, and the ratio at 14 qubits is 68×. At 20 blocks it keeps falling, by a factor of about 0.57 per qubit, and the ratio is 586×.

**"On Heisenberg, uniform with Adam ends lower than Gaussian. Doesn't that hurt your case?"**
It does end lower: −23.50 against −22.97 at 100 steps. Gaussian still gets to −20 first, in about 32 steps against 39. The paper's own Figure 2 shows the same crossover. That's exactly why Q4 asks what happens with noise.

**"Why not train until you reach the ground energy?"**
No run gets within 1.0 of −25.67 in 100 steps. The gaps are 2.2 to 3.9. I kept the paper's 100 iterations and used "reach −20" as the speed measure.

**"Did you reproduce the paper's gradient-noise runs?"**
Yes, noise with variance 0.01 added to every gradient. It barely changes Gaussian or uniform. It does free zero init, which then tracks Gaussian and ends at −22.38.

---

## Classifier (slides 11–12)

**"Why only 82–88% when logistic regression gets 96.5%?"**
The circuit underfits: train and test MSE are about the same. It encodes each feature once, reads one qubit, has 300 weights, and sees only 1,600 images (100 steps × 16). The project tests trainability, not accuracy.

**"Why PCA, and why 30 features?"**
Two pixels per qubit would need 392 qubits for 784 pixels. A laptop can simulate about 16 to 18. Thirty features fit on 15 qubits and keep 73% of the variance.

**"Doesn't Gaussian just start with a lucky function?"**
In my first version it did. A near-identity circuit output cos(x₁), which already got 86% before training. Feeding two features per qubit removed that. Now every start begins at 44–47%, which is chance, and the gap remains.

**"What about zero init on the classifier?"**
It trains, because the image data breaks its symmetry. With GD it reaches 79.6% and Gaussian beats it in 5 of 5 seeds. With Adam zero is slightly best, MSE 0.467 against 0.483. I say that honestly on the limitations slide.

**"How many circuit runs does one training step cost?"**
With parameter shift it's 1 + 2 × 300 = 601 runs per image, × 16 images = 9,616 per step. My noiseless runs used adjoint differentiation instead, which only works in a simulator.

---

## Device noise and shots (slides 13–14)

**"What's in the noise model?"**
FakeManilaV2 is a snapshot of a real IBM 5-qubit chip's calibration. It has gate errors, T1 and T2 decay, readout errors, and the real wiring, so extra SWAP gates get added. At 8 blocks the circuit has 154 two-qubit gates. I computed exact density matrices, with no shot noise.

**"At 5 qubits there's no barren plateau. So why does Gaussian help under noise?"**
Two pieces of evidence:
- Under noise the starting gradient is 25× larger with Gaussian at 8 blocks (38.7 against 1.5).
- Gaussian's trained weights lose much less to noise: 0.53 against 2.01 at 8 blocks.

My explanation is the light cone. Near the identity, each measured term depends on only a few gates, so fewer noisy gates affect it. *Say "my explanation". I didn't measure the light cone directly.*

**"Only 3 seeds for the noise runs?"**
Yes, because density-matrix simulation is slow. But the gap of 2.19 is large next to the spread across seeds: 0.10 for Gaussian and 0.13 for uniform. The 7-qubit model agrees (A2).

**"What does zero init do under noise?"**
The noise itself breaks the symmetry. Zero sits on a plateau for about 15 to 20 steps, then drops to Gaussian's level.

**"Was the shot-cost experiment run with device noise?"** *(likely trap)*
No. That's 8 qubits and 4 blocks, with shot noise only and no device noise. Each step costs 387 circuit runs, at 1,000 shots each. The 3.8× comes from steps: Gaussian reaches 70% in 15 steps, uniform in 55 to 61. At this size even 100 shots per circuit train as fast as exact gradients.

**"Where does 387 circuit runs per step come from?"** (slide 14)
It's 3 measurement settings × 129 circuits per setting.

| Step | Count | Result |
|---|---|---|
| 1. Weights | 8 qubits × 4 blocks × 2 rotations (RX, RY) | **64** |
| 2. Shifted circuits | 2 per weight (shift up, shift down) = 64 × 2 | **128** |
| 3. Add the unshifted circuit | to measure the current energy: 128 + 1 | **129** |
| 4. Measurement settings | X, Y and Z: 3 × 129 | **387** |

- Formula: 3 × (2P + 1), with P = 64.
- **Why 3 settings:** a shot measures each qubit in only one basis. The energy has XX, YY and ZZ terms. One Z-basis shot gives all 7 ZZ neighbour terms at once, and the same goes for X and Y.
- **Why the +1:** the gradient needs only the 128 shifted circuits. The unshifted one measures the energy itself, which training records every step.
- **Shots per step:** 387 × 1,000 = **387,000**.
- **Check against slide 14:** 6.3M ÷ 387,000 ≈ 16 steps for Gaussian, and 24M ÷ 387,000 ≈ 62 steps for uniform. The results log says Gaussian reaches 70% in "15 steps", so the count is off by one somewhere. If asked, say "about 15 to 16 steps".
- **Compare the classifier:** one qubit in one basis, so 1 setting. With 300 weights that's 1 × (2 × 300 + 1) = 601 runs per image.
- **Say:** "64 weights, two shifted runs each plus one unshifted run, makes 129. Each is measured in three settings, X, Y and Z. So that's 387."

**"What's a shot, and what's a circuit run?"** (slide 14)
A circuit run is one set of angles measured in one setting. A shot is one execution of it: prepare the qubits, apply the gates, and measure each qubit once to get +1 or −1. Each circuit run is repeated for 1,000 shots, and averaging gives the expectation value. For example, if Z₀Z₁ comes out +1 in 620 shots and −1 in 380, the estimate is (620 − 380) / 1,000 = 0.24, with an error of about ±0.03.

**"Why not run on real hardware?"**
One noisy run at 8 blocks is 16,100 circuit runs, times the shots for each. That's the obvious next step, and it's the first limitation on slide 18.

**"Does the noisy classifier show the same thing?"** → A3 (slide 24)
Partly. Gaussian beats uniform in every setting, but the gap is large only with GD: with noise, 76.9% against 66.5%. Noise widened the gap only slightly, and zero init was best there. At 5 qubits and 4 blocks the circuit is too small for a strong effect.

---

## Adam (slide 15) → Block G

**"Backprop doesn't work on quantum hardware. So how do you use Adam?"**
Adam needs a gradient, not backprop. The parameter-shift rule gives an exact gradient from two extra circuit runs per weight. Adam's update is then the same as in deep learning.

**"Why doesn't Adam close the gap under noise? Is it noisy gradients?"**
No. Those runs had exact gradients, with no shot noise. Uniform with Adam finds weights that are good *without* noise (−7.37, better than Gaussian's −6.88) but fall apart *with* it (−1.73 against −3.39). Its solution is fragile.

**"Wouldn't shot noise on real hardware make it worse?"** *(say "I'd expect", it's untested)*
I'd expect so. With 1,000 shots each gradient component has an error of about ±0.02. If the true gradient is 10⁻⁴, the sign is close to random. Adam would still turn that into a full-size step, in a mostly random direction.

---

## Circuits (slides 16–17)

**"Strongly entangling layers are more accurate. Why not use them?"**
This is a reproduction, and the variance rule was derived for the paper's circuit. For strongly entangling layers Gaussian gives no gradient boost (0.73×). They also use 50% more weights and give less confident outputs: MSE 0.74 against 0.46.

**"Slide 17 says 89.4%, but slide 12 says about 87%. Why?"**
It's a different setup: 10 qubits, 20 features, Adam for 200 steps, 3 seeds.

**"Why does plain re-uploading fail?"**
With weights near zero, 10 uploads add up to a rotation of 10 × x. The output then swings too fast to fit. Scaling each upload by 1/10 fixes it.

---

## Big picture

**"What's new compared with the paper?"**
The device-noise test. To my knowledge it's the first test of this depth-scaled Gaussian rule under a calibrated device noise model. Shen et al. used simple depolarizing noise and a different small-angle start. Adam under noise and the shot cost are also mine.

**"Doesn't avoiding barren plateaus make the circuit easy to simulate classically?"**
Cerezo et al. raise that point for circuits that provably avoid barren plateaus. It's an open question, and I'm not claiming any quantum advantage, only trainability.

**"What would you do next?"**
Run on real hardware, test noise at more qubits, add shot noise to the Adam runs, and work out the right variance for other circuits like strongly entangling layers.

**If you don't know:** "I didn't test that. My guess is … because …" That's better than guessing a number.
