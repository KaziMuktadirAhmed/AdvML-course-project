# Study blocks: index

One file per block. The order below builds up: foundations first, then the results, then the deeper material for Q&A.

*Updated Nov 28 for the current 24-slide deck and the 10-minute talk. Rehearse from `docs/speaker_notes_10min.md`; the full notes in `slides_beamer/slides_notes.pdf` are the Q&A backup. All numbers are in `docs/results_log.md`.*

| Block | File | Time | Covers | Slides |
|---|---|---|---|---|
| A | `block-a-foundations.md` | ~2 h | Barren plateaus vs vanishing gradients, the variance formula with numbers, uniform vs zero vs Gaussian, local vs global terms | 3–6 |
| B | `block-b-reproduction.md` | ~1.5 h | Q1 (gradient vs qubits) and Q2 on Heisenberg (the paper's Fig. 2) | 9, 10, 22 |
| C | `block-c-classifier-and-noise.md` | ~1.5 h | The MNIST classifier (Q2), device noise (Q3), Adam under noise (Q4), shot cost (Q3) | 11–15, 23 |
| D | `block-d-extras-and-backup.md` | ~45 min | The noisy classifier (A3), the ansatz screen (Q5), validation facts | 16, 17, 24 |
| E | `block-e-training-a-vqc.md` | ~1.5 h | What a measured term is, one training step with real numbers, using the trained circuit | 4, 6, 11 |
| F | `block-f-heisenberg-in-detail.md` | ~1.5 h | The Heisenberg model and every Heisenberg experiment in detail | 8, 9, 10, 13–15 |

Total: about 9 hours.

## Suggested schedule (Assignment 3 is done, so Nov 28 – Dec 2 are free)

| Day | Study | Talk |
|---|---|---|
| Sat Nov 28 | Block A | One untimed read-through with the 10-minute notes |
| Sun Nov 29 | Blocks B and C | Mock Q&A round 1 (Q1–Q3) |
| Mon Nov 30 | Blocks D and E | Timed rehearsal 1; mock Q&A round 2 (Q4, Q5, limitations) |
| Tue Dec 1 | Block F; the self-check below | Timed rehearsal 2 |
| Wed Dec 2 | Light review only | Final rehearsal |
| Thu Dec 3 | — | **Presentation** (10 min) |

If you haven't done the paper day yet, read §4 of the paper (Theorem 4.1, Corollary 4.3) alongside Block A.

## Self-check after all blocks (out loud, no notes)
1. Why does uniform init give 2⁻ᴺ gradients, while classical wide networks don't? Compute γ² for both tasks. (Block A)
2. One sentence each: what changed between GD and Adam in E2, S2d and E4b? (Blocks B, C)
3. Why does PCA have to happen, with numbers? (Block C)
4. Where does zero init train, and where is it stuck? (Heisenberg: stuck. Classifier: trains, because the data breaks the symmetry. Device noise: escapes after a delay.)
5. What's the one result that's ours and not the paper's? (E4b: device noise.)
6. What is a measured term, what is S for each of our tasks, and why would S = N bring the barren plateau back? (Block E §1)
7. Walk through one training step of the classifier, and then through classifying one new image. (Block E §§3–5)
8. Explain the Heisenberg model and why −14 vs −25.67 shows it needs entanglement. Then give the E2, E4b and E4 headline numbers. (Block F)
