# Block C — the classifier and device noise (~1.5 h)

*Slide numbers follow the current 24-slide deck (agenda on slide 2; appendix A1–A3 on slides 22–24). All numbers are in `docs/results_log.md` (project: `claude/results-log.md`).*

**The setup, in ML language** (slide 11)
- MNIST 3 vs 8: 11,982 training and 1,984 test images.
- 784 pixels → PCA to 30 features (73% of the variance), fitted on the training images only, then mapped to angles in [0, π].
- 15 qubits, 2 features per qubit (RY then RX).
- The model: 10 blocks of CZ ring → RX → RY, i.e. 300 weights. The output is ⟨Z₀⟩ ∈ [−1, 1], and its sign is the class.
- Loss: MSE to ±1 labels.
- **Why PCA:** 784 pixels would need 392 qubits, and 90% of the variance would need 43. A laptop simulator trains up to about 16–18 qubits (memory and time both double per qubit; 43 qubits ≈ 140 TB of memory).
- **Be ready for:** "Why MSE and not cross-entropy?" *It's the paper's style of loss (an expectation value), and it's bounded and simple. Accuracy is reported too.*

**S2d = Q2 (ML): the main classifier result** (`figures/slides/slide_s2d`, slide 12)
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

**E4b = Q3 and E4b-Adam = Q4: device noise, the main contribution** (`figures/slides/slide_e4b`, `slide_e4b_adam`, slides 13 and 15; 7 qubits in Appendix A2, slide 23)
- **Say:** "Without noise, at 5 qubits, init barely matters. With realistic device noise, Gaussian wins, and the gap grows with depth. Adam narrows the gap but doesn't close it."
- **Numbers:**
  - The gap grows from 0.0 (1 block) to 2.19 (8 blocks): −3.19 vs −1.00.
  - With Adam the 8-block gap is 1.66.
  - Uniform+Adam finds better noiseless weights (−7.37 vs −6.88), but they're fragile under noise (−1.73 vs −3.39).
- **Be ready for:**
  - "Why does noise favour Gaussian?" *A near-identity circuit keeps each term's light cone small, so fewer noisy gates affect it.*
  - "Real hardware?" *No: IBM fake-backend noise models, exact density matrices, no shot noise.*

**E4 = Q3: shot cost** (`figures/slides/slide_e4`, slide 14)
- **Say:** "Gaussian init needs about 3.8× fewer measurements to reach the target."
- **Numbers:** 8 qubits, 387 circuit runs per step. Shots to reach 70% of E₀ at 1,000 shots per circuit: 6.3 M vs 24.0 M (zero: 9.8 M).
