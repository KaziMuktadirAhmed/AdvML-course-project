# Block D — extras and backup material (~45 min)

*Slide numbers follow the current 24-slide deck (agenda on slide 2; appendix A1–A3 on slides 22–24). All numbers are in `docs/results_log.md` (project: `claude/results-log.md`).*

**S3c: noisy classifier, 5 qubits, Qiskit + FakeManilaV2** (`figures/slides/slide_s3c`, Appendix A3, slide 24)
- **Say (one line or a backup slide):** "Under device noise the classifier shows the same pattern: with GD, uniform barely trains while small-angle starts do."
- **Numbers:**
  - GD with noise: Gaussian 0.79 MSE (76.9%) vs uniform 0.93 (66.5%), 3 of 3 seeds.
  - Noise cuts uniform's gradient by about 3×.
- **Be honest about it:**
  - Noise barely widens the gap at this size (no barren plateau at 5 qubits).
  - Gaussian starts below chance.
  - Zero init is best here.
- **Why only 5 qubits?** *A noisy simulation stores a density matrix (4ⁿ entries; 15 qubits = 17 GB), and parameter-shift needs 2P + 1 circuits per image: 601 at 15 qubits, 81 for the 5-qubit model.*

**Ansatz screen = Q5** (10 qubits; circuit sketches on slide 16, results on slide 17)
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
