# Report Plan v3 (ENGI 9882, due Mon Dec 7, 23:59)

**Dec 6, 22:30.** The structure has changed since v2, so this plan is updated to match. **The step-by-step plan for every paragraph, in writing order, is `REPORT_OUTLINE.md` (Steps 1–30).** This file holds the rules: constraints, vocabulary, claims, structure, figures, space and open items. `report.tex` follows the same structure.

The report is still written to paper standard (Kazi's **icc-paper-rewrite** and **academic-section-writing** skills), so it can later become a submission.

---

## 0. What changed from v2 (Dec 5 → Dec 6)

| Where | v2 said | v3 says | Why |
|---|---|---|---|
| Related Work | Its own section (~300 words) | **Merged into the Introduction as I-P3** (~170 words, prior work and the gap) | Kazi, Dec 6. Saves a heading and about 130 words. This breaks the ICC rule against prior-work arguments in the introduction on purpose; for an ICC submission, I-P3 lifts out again |
| Sections | I. Intro, II. Related Work, III. Problem Setting, IV. Methodology, V. Results, VI. Conclusion | **I. Introduction, II. Problem Setting, III. Methodology, IV. Simulation Results, V. Conclusion** | Follows from the merge |
| Methodology | Formulas plus worked values | **Formulas and the theorem only, no numbers.** The numbers moved to IV-A / Table I and IV-B | Kazi, Dec 6 |
| Methodology details | Parameter shift with ½ and ±π/2; Theorem 4.1 without its trace factor | Parameter shift **±π/4 with no ½** (the paper's gate convention); Theorem 4.1 **with Tr[σ′ρ_in]²** | Checked against the paper and code, Dec 6 |
| Simulability caveat (Cerezo 2025) | End of Related Work | **Limitations paragraph** at the end of IV-H | The caveat isn't part of the gap |
| Classifier figures | 15-qubit training curves + output spread | **Output spread (15 qubits)** + **one training figure: the 2×2 noisy-classifier figure** (5 qubits, GD/Adam × noise off/on). The 15-qubit training results are in Table II only | Kazi, Dec 6: one classifier training figure, no redundancy |
| Figure style | Regenerate everything in a new paper style | **Keep the slide figures as they are, with the in-image titles removed** (`run_report_figs.py`). Titles live in the LaTeX captions, and outside legends sit at the bottom | Kazi, Dec 6: the redrawn figures looked worse, and titles waste space |
| Working method | Claude drafts with 2–3 wordings | **Kazi writes, Claude polishes.** Everything stays on the PC | Kazi, Dec 6 |
| Word budget | ~3,400 words | **~3,240 words** | The merge saves about 130 words |

v1 → v2 changes (Dec 5), still in force: Problem Setting holds the plain-language terms; Settings sit inside Results with one parameter table; Results subsections are named by finding; statistics are given as k of n seeds; the register is formal IEEE in short sentences; numbers are recomputed from the raw files before submission.

---

## 1. Constraints

**Course** (`project guidance.pdf` and the course outline):
- 6 pages in the IEEE Transactions template (IEEEtran journal). Not following the template costs 50%.
- IEEE references. Emphasise the contribution. Negative results are fine.
- Cite any figure or theorem taken from the paper.
- Compare against a baseline on both statistical performance and **hardware performance** (throughput or wall-clock).
- Submissions are checked for unauthorized AI use. The submitted prose must be Kazi's own.

**Paper** (later):
- The venue isn't decided yet. Most IEEE conferences (ICC, QCE, Globecom) use 6 pages in the conference template, so this draft moves over by changing the class option.
- What a submission needs beyond this report is listed in §9.

**Working method** (updated Dec 6):
- **Everything stays on Kazi's PC.** All files live in the course folder. Computations are scripts Kazi runs.
- **Kazi writes each paragraph himself**, following `REPORT_OUTLINE.md` step by step. Claude then polishes it: grammar, word choice and dressed-up phrasing only. No added sentences and no restructuring, and the changes are listed.
- Claude keeps `report.tex` and the outline in sync with what Kazi applies, and recompiles `report_skeleton_preview.pdf` on the PC.

---

## 2. Fixed vocabulary (sweep for these at the end)

| Use | Never |
|---|---|
| variational quantum circuit (VQC). "VQC classifier" for the MNIST model | QNN after the first mention, "quantum model", "ansatz" in prose. "Circuit design" in IV-H |
| Gaussian initialization, uniform initialization, zero initialization | "init", "Gaussian start" |
| block (one CZ ring plus an R_X R_Y layer) | "layer" for a block. Reserve "layer" for L in the theorem |
| Heisenberg task, MNIST task | "E2", "S2d", any experiment ID |
| squared gradient norm at initialization | "starting gradient", "gradient size" |
| shots, circuit evaluations | "runs" (ambiguous with training runs) |
| noisy hardware simulation (IBM fake-backend runs) | "hardware results", "on hardware" |
| real hardware run (only if one happens) | |
| logistic regression baseline | "classical baseline" ("classical" already means non-quantum) |
| device noise | "hardware noise" when we mean the simulation |
| gradient descent (GD), Adam | "vanilla", "SGD" (the batches are mini-batches, but call the optimizer GD) |

---

## 3. What we can and cannot claim

Every number comes from the raw result files. Error bars are SD across seeds.
- **Q2 and Q4 (noiseless)** use 5 seeds.
- **Q3 and Q5** use 3 seeds.

A paired Wilcoxon test at n = 5 cannot go below p = 0.0625 (two-sided). So **we report win counts and make no significance claims.**

**Can claim**

| # | Claim | Scope we must state |
|---|---|---|
| C1 | Under uniform initialization, the squared gradient norm at initialization falls roughly by half per added qubit. Under Gaussian initialization it stays flat. The ratio is about 590× at 14 qubits | Heisenberg loss, 20 blocks, 4–14 qubits |
| C2 | Every sampled gradient lies above the Theorem 4.1 bound. The mean exceeds the bound by 437×, 31,000× and 223,000× at L = 2, 18 and 38 | Z₁Z₂ term, 4–14 qubits, 100 draws per point (**check the draw count**) |
| C3 | Gaussian initialization reaches about −22.8 on the 15-qubit Heisenberg task with GD, matching the paper's Fig. 2(a) | "approximately", because the paper's value is read off its figure |
| C4 | With GD it reaches −20 in about 17 steps, against about 71 for uniform initialization | Mean over 5 seeds |
| C5 | MNIST with GD: test accuracy 82.5% against 58.8%, and lower test MSE than uniform initialization in 5 of 5 seeds | 15 qubits, 10 blocks, 100 steps |
| C6 | MNIST with GD: lower test MSE than zero initialization in 5 of 5 seeds | Same |
| C7 | With Adam and no noise, accuracy is comparable across all three initializations (86.8–87.9%). Gaussian has lower MSE than uniform in 5 of 5 seeds. Zero has lower MSE than Gaussian in 5 of 5 seeds | **Comparable is a tie. Don't write "slightly"** |
| C8 | Under noisy hardware simulation, the final-energy gap between uniform and Gaussian grows with depth, from about 0 at 1 block to 2.19 at 8 blocks | 5 qubits, FakeManilaV2, GD, 3 seeds |
| C9 | The same ordering holds at 7 qubits, with gaps of 0.62 and 0.80 | FakeNairobiV2, **2 and 3 blocks only (check)** |
| C10 | Noisy VQC classifier: Gaussian beats uniform in 3 of 3 seeds (GD 76.9% against 66.5%; Adam 85.4% against 83.5%). Zero initialization does best. With GD, noise does not widen the gap | 5 qubits, 10 PCA features, 4 blocks. Gaussian starts **below chance** here (about 32%) |
| C11 | To reach 70% of E₀ at 1,000 shots per circuit, Gaussian needs 3.8× fewer shots than uniform, with the same ordering at 100 and 10,000 shots | 8 qubits, 4 blocks, **at the 70% threshold only** |
| C12 | Per-step cost is the same for every initialization, so savings in wall-clock time and circuit evaluations follow the step count | Simulator wall-clock only |
| C13 | Adam reduces the 8-block noisy gap from 2.19 to 1.66 but doesn't close it | 5 qubits, 3 seeds |
| C14 | The gain in squared gradient norm depends on the circuit design: 55× for the paper's circuit, 0.73× for strongly entangling layers | 10 qubits, Adam, 3 seeds |
| C15 | Before training, uniform outputs sit near 0 for every test image (spread 0.011 vs 0.232 for Gaussian, about 20×; every Gaussian draw wider than every uniform draw), so its MSE starts at about 1 | 15-qubit classifier, 12 draws, 1,984 test images. **Both start at chance**: don't say Gaussian "starts better" (its MSE before training is 1.09) |
| C16 | Heisenberg, 15 qubits: squared gradient norm at initialization about 69× larger for Gaussian | `gnorm0` in `e2_summary.csv` is a **norm**; square it (27.9² vs 3.36²) |

**Cannot claim**
- Any quantum advantage, or any advantage over classical ML (the logistic regression baseline gets 96.5%).
- Statistical significance, or "consistently" without k-of-n counts.
- Any behaviour beyond 15 qubits noiseless or 7 qubits noisy. No "scales to".
- Anything about real hardware. Write "noisy hardware simulation".
- "Gaussian initialization is the best initialization". Zero matches or beats it on the classifier.
- The light-cone mechanism as proven. Write "consistent with".
- "Adam makes initialization irrelevant" or "removes the advantage". Even noiseless, Gaussian keeps lower classifier MSE than uniform in 5 of 5 seeds. Write "largely closes the gap without noise".
- That the noise advantage grows with depth on the classifier. That is shown on the Heisenberg task only.
- That we verified Corollary 4.3. We measured total shot cost, not the inequality.
- "The first" unless the prior-work paragraph (I-P3) has been checked against Rahman 2026 and Shen 2026. Even then, "to our knowledge".
- Speed-up at any threshold other than the one stated.

---

## 4. Structure and budget (6 pages including references)

| Section | Words | Floats |
|---|---|---|
| Abstract | ~180 | |
| I. Introduction: P1 problem, P2 promise, **P3 prior work and the gap**, P4 the question, contribution bullets | ~550 | |
| II. Problem Setting (plain text, no symbols) | ~300 | Fig. 1 circuit |
| III. Methodology (formulas and theorem only) | ~400 | Eqs. (1)–(6) |
| IV. Simulation Results: lead-in + A. Simulation Settings | ~290 | Table I |
| IV-B … IV-H (seven findings, limitations at the end of H) | ~1,370 | Figs. 2–9, Table II |
| V. Conclusion (one paragraph) | ~150 | |
| **Text** | **~3,240** | 9 figures + 2 tables, references ≈ 0.5 page |

**Space:** the Dec 5 space test (9 figures, ~3,450 words) came out at 6 pages with ~150 words of slack. Since then the 2×2 classifier figure replaced a shorter one (+), the merge saved ~130 words (−), and the figure titles were removed (−). Re-check the page count once real text is in.

---

## 5. Paragraph plan

**See `REPORT_OUTLINE.md`.** Every paragraph has a step there with its job, key points, numbers, citations and hand-off, in writing order. In short:

| Section | Paragraphs | Outline steps |
|---|---|---|
| III. Methodology | A. Model and Losses · B. Gaussian Initialization (rule; Theorem 4.1 and its limits) · C. Training and Gradient Estimation · lead-in | 1–5 |
| V. Conclusion | one paragraph | 6 |
| IV. Simulation Results | A. Settings (2 paras) · B. Gradient Magnitude at Initialization · C. Training on the Heisenberg Task · D. Training the VQC Classifier (2 paras) · E. Robustness to Device Noise (2 paras) · F. Measurement and Wall-Clock Cost · G. Interaction with Adaptive Optimizers · H. Dependence on Circuit Design + limitations · lead-in | 7–19 |
| II. Problem Setting | model (Fig. 1) · output and cost · the two tasks · lead-in | 20–23 |
| I. Introduction | problem · promise · prior work and the gap · the question · contributions | 24–28 |
| Abstract | one paragraph | 29 |
| Finishing | code availability, captions, keywords | 30 |

**Narrative arc:** a guarantee on paper, tested against practice one realistic condition at a time. Problem (I-P1) → promise (I-P2, III-B) → the question (I-P3, I-P4) → five stress tests (IV-B to IV-F) → the objection, "just use Adam" (IV-G) → the twist, it doesn't transfer to other circuits (IV-H) → resolution, a sound default with a known scope (V).

---

## 6. If we run over 6 pages: what to cut, in order
1. Sentences that restate Table I, the abstract or a contribution bullet.
2. The optional sentences already marked in the outline: the 437× and 223,000× multiples (IV-B), and the zero-escape-with-noise sentence (IV-C).
3. The 7-qubit result becomes a clause in IV-E-P1.
4. Merge II-P2 (output and cost) into II-P1.
5. The Corollary 4.3 sentence in III-B.

Never cut by shrinking figures, fonts or margins.

---

## 7. Figures (Dec 6)

**Kept as they are, without in-image titles.** `python run_report_figs.py` rebuilds the slide figures through the same scripts, with titles off and outside legends at the bottom, into `report/figures/`. The slide versions aren't touched. Every title is in its LaTeX `\caption`.

| Fig. | Section | Content | File in `report/figures/` | Made by |
|---|---|---|---|---|
| 1 | II | Circuit, one block with encoding | `vqc_s2d_15q_1block.pdf` | `draw_vqc_slide.py` (slide diagram, no title) |
| 2 | IV-B | Squared gradient norm at initialization vs qubits | `slide_e1.pdf` | `run_report_figs.py` |
| 3 | IV-C | Heisenberg energy vs step, GD (cites the original Fig. 2a) | `slide_e2.pdf` | `run_report_figs.py` |
| 4 | IV-D | Classifier output before training, 15 qubits | `output_spread.png` | `output_spread.py` → `plot_output_spread.py` |
| 5 | IV-E | Final energy vs depth, noiseless / noisy | `slide_e4b.pdf` | `run_report_figs.py` |
| 6 | IV-E | **The** classifier training figure, 5 qubits, GD/Adam × noise off/on | `s3c_noisy_classifier.pdf` | `run_report_figs.py` (via `plot_s3c.py`) |
| 7 | IV-F | Shots to 70% of E₀ | `slide_e4.pdf` | `run_report_figs.py` |
| 8 | IV-G | Noisy gap vs depth, GD and Adam | `slide_e4b_adam.pdf` | `run_report_figs.py` |
| 9 | IV-H | Circuit designs: accuracy and gradient gain | `slide_ansatz_screen.pdf` | `run_report_figs.py` |
| Table I | IV-A | Experiment settings (to regroup by circuit / data / training / noise / evaluation) | in `report.tex` | — |
| Table II | IV-D | 15-qubit classifier results + baselines | in `report.tex` | `s2d_summary.csv` |

**Captions:** name the exhibit and the setup, say what lines, bands and dashes mean, then one sentence on what to notice. No symbol definitions. Fig. 3 cites the original Fig. 2(a).

**Known leftovers, fix only if there's time:** in-plot notes ("~586×", "chance level", bar values). Your colleague flagged comments inside plots on the slides.

---

## 8. Workflow and schedule

**Per paragraph:**
1. Kazi writes the paragraph from its outline step.
2. Claude polishes it, without restructuring, and lists the changes.
3. Claude updates `report.tex` on the PC and recompiles the preview.

| When | Do |
|---|---|
| **Sun Dec 6, night** | Steps 1–6: Methodology, Conclusion |
| **Mon Dec 7, morning** | Steps 7–19: Results. Steps 20–23: Problem Setting |
| **Mon Dec 7, afternoon** | Verify Rahman 2026 and Shen 2026, then Steps 24–28 (Introduction) and 29 (abstract) |
| **Mon Dec 7, evening** | Step 30 (captions, keywords, code link), space pass, sanity check (ICC §8), submit on Brightspace before 23:59 |

---

## 9. Open items

**Before the course submission**
- [ ] Recompute every number from the raw result files by script, and record which directory is authoritative.
- [x] L = 18 for 10 blocks: `code/ansatz.py` gives L = 2·blocks − 2. This matches the paper's "(S, L) = (2, 18)" (checked Dec 6).
- [x] Theorem 4.1 statement and the parameter-shift convention checked against the paper (Dec 6).
- [x] `gnorm0` in `e2_summary.csv` is a norm (`plot_e2.py`). Use squared values (Dec 6).
- [ ] Check the Q1 draw count and the 7-qubit block counts.
- [ ] Read Rahman 2026, Shen 2026, Thanasilp 2023, Grant 2019 and Wang 2021, and check our one-line description of each (MUN proxy). These are needed for I-P3. Prefer published versions.
- [x] Figures for the report: slide figures without titles (`run_report_figs.py`), the output spread, and the 2×2 classifier figure (Dec 6).
- [ ] Regroup Table I (circuit / data / training / noise / evaluation) and drop its Q1–Q5 column.
- [ ] Make the GitHub repo public, or share it with the instructor.
- [ ] Run the ICC §8 sanity check: numbers, Table I against the code, claim consistency, captions, references, spellcheck, page count.

**Before a paper submission** (not needed for the course)
- [ ] ≥10 seeds per condition, so a paired Wilcoxon test is meaningful.
- [ ] Noisy hardware simulation at more qubits (MPS or trajectory simulation), or a real hardware run.
- [ ] Move I-P3 back out into a Related Work section (ICC rule).
- [ ] Choose a venue and switch the template to conference mode.
- [ ] Decide whether the reproduction stays the frame, or the paper leads with the extensions.
