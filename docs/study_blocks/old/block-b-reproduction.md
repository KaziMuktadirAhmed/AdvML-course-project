# Block B — reproduction: Q1 and Q2 on the Heisenberg task (~1.5 h)

*Slide numbers follow the current 24-slide deck (agenda on slide 2; appendix A1–A3 on slides 22–24). All numbers are in `docs/results_log.md` (project: `claude/results-log.md`).*

**E1 = Q1: gradient vs qubits and depth** (`figures/e1_gradnorm`, slide 9; bound check in Appendix A1, slide 22)
- **Say:** "With uniform init the gradient halves with every extra qubit; with Gaussian init it stays flat."
- **Numbers:** at 20 blocks uniform decays ×0.50 per qubit. At 14 qubits Gaussian is about 590× larger (586× for H in the figure). Theorem 4.1's floor holds at every depth: for one Z₁Z₂ term the measured average is 437× the floor at L = 2, 4,341× at L = 8, **~31,000× at L = 18 (our circuit)** and ~223,000× at L = 38. No single draw out of 2,400 falls below it. The floor shrinks with depth while the measured gradient grows (3.4 → 33), so the bound is correct but loose.
- **Be ready for:** "Why does the decay level off at 10 blocks between 12 and 14 qubits?" *10 blocks isn't deep enough to look fully random at that width.*

**E2 = Q2 (physics): the paper's Fig. 2 reproduced** (`figures/e2_training`, slide 10)
- **Say:** "Our 15-qubit training curves match the paper panel by panel."
- **Numbers:** Gaussian GD gives −19.0 at step 10 and −22.85 at 100 (paper ≈ −19 and −22.8). It reaches −20 in 17 steps, vs 71 for uniform. Zero init stays stuck at 14.
- **Be ready for:** "With Adam, uniform ends lower; doesn't that contradict the paper?" *No: Fig. 2(e) shows the same crossover. At 15 qubits uniform's gradient (3.4) hasn't vanished, and Adam rescales it.*
