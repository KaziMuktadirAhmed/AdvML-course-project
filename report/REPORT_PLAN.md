# Report Plan v2: written as a future paper (ENGI 9882, due Mon Dec 7, 23:59)

**Dec 5, 00:10.** The report is now written as the first draft of a paper submission. It follows two of Kazi's skills:
- **icc-paper-rewrite:** structure, style, claims, figures, space, sanity check. Its rules win wherever the two skills disagree.
- **academic-section-writing:** plan each section first, then draft one paragraph at a time, and check every sentence about another paper against that paper.

The course rules from v1 still hold. See §1.

---

## 0. What changed from v1

| Where | v1 said | v2 says | Rule (skill) |
|---|---|---|---|
| Introduction | Funnel with problem, method, gap; "33,000 shots" in P1 | 4 paragraphs, ~480 words. **No prior-work argument and no result numbers** | ICC §2 |
| Gap ("the paper only tested Heisenberg/LiH") | Introduction P2–P3 | **Related Work**, which ends on the gap | ICC §2 |
| Quantum terms | One clause each, scattered | Defined in **III. Problem Setting**, plain text with no notation. Symbols go in **IV** | ICC §2 (System Model) |
| Setup | Its own section | **V-A Simulation Settings** inside Results, with **one table holding every parameter and the metric definitions** | ICC §2 |
| Discussion and Limitations | Its own section | One **limitations sentence** in Results. The rest goes into a one-paragraph Conclusion | ICC §2 |
| Results subsections | Named by question (Q1–Q5) | **Named by finding**. Q1–Q5 stay only as the logic of the contribution bullets | ICC §2 |
| Figures | Slide figures with titles and large fonts | **Regenerated paper figures**: no titles, legend below, muted colours, PNG at full `\columnwidth` | ICC §5 |
| Statistics | "5/5 seeds" here and there | Every comparison states **k of n seeds**, ties are written as ties, no p-values (see §3) | ICC §4 |
| Tone | Conversational plain sentences | **Formal IEEE register, in short separate sentences**, one idea each | ICC §3 |
| Numbers | Taken from summaries and slides | **Recomputed by script from the raw result files** before submission | ICC §4, §8 |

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

**Working method** (ICC §0):
- Kazi edits Overleaf. Claude keeps `report.tex` as the local mirror and gives numbered find/replace instructions.
- For each paragraph, Claude offers 2–3 wordings. Claude states word counts before and after any replacement.
- When Kazi sends his own text, Claude only polishes it: grammar and word choice, no restructuring.

---

## 2. Fixed vocabulary (sweep for these at the end)

| Use | Never |
|---|---|
| variational quantum circuit (VQC). "VQC classifier" for the MNIST model | QNN after the first mention, "quantum model", "ansatz" in prose. "Circuit design" in V-H |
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
| C10 | Noisy VQC classifier: Gaussian beats uniform in 3 of 3 seeds (76.9% against 66.5%). Zero initialization does best | 5 qubits, 10 PCA features, 4 blocks |
| C11 | To reach 70% of E₀ at 1,000 shots per circuit, Gaussian needs 3.8× fewer shots than uniform, with the same ordering at 100 and 10,000 shots | 8 qubits, 4 blocks, **at the 70% threshold only** |
| C12 | Per-step cost is the same for every initialization, so savings in wall-clock time and circuit evaluations follow the step count | Simulator wall-clock only |
| C13 | Adam reduces the 8-block noisy gap from 2.19 to 1.66 but doesn't close it | 5 qubits, 3 seeds |
| C14 | The gain in squared gradient norm depends on the circuit design: 55× for the paper's circuit, 0.73× for strongly entangling layers | 10 qubits, Adam, 3 seeds |

**Cannot claim**
- Any quantum advantage, or any advantage over classical ML (the logistic regression baseline gets 96.5%).
- Statistical significance, or "consistently" without k-of-n counts.
- Any behaviour beyond 15 qubits noiseless or 7 qubits noisy. No "scales to".
- Anything about real hardware. Write "noisy hardware simulation".
- "Gaussian initialization is the best initialization". Zero matches or beats it on the classifier.
- The light-cone mechanism as proven. Write "consistent with".
- "Adam makes initialization irrelevant" in general. That holds only noiseless, at these sizes.
- That we verified Corollary 4.3. We measured total shot cost, not the inequality.
- "The first" unless Related Work has been checked against Rahman 2026 and Shen 2026. Even then, "to our knowledge".
- Speed-up at any threshold other than the one stated.

---

## 4. Structure and budget (6 pages including references)

| Section | Words | Floats |
|---|---|---|
| Abstract | ~170 | |
| I. Introduction (4 paragraphs + contribution bullets) | ~480 | |
| II. Related Work | ~300 | |
| III. Problem Setting (plain text, no notation) | ~300 | Fig. 1 circuit (`vqc_s2d_15q_1block`) |
| IV. Methodology | ~400 | Eq. (1)–(4) |
| V. Simulation Results: lead-in + A. Simulation Settings | ~250 | Table I (every parameter, grouped, with metric definitions) |
| V-B … V-H (seven findings) | ~1,350 | Figs. 2–8, Table II |
| VI. Conclusion (one paragraph) | ~150 | |
| **Text** | **~3,400** | 8 figures + 2 tables ≈ 2 pages, references ≈ 0.5 page |

**Space risk:** 9 figures in 6 pages is tight (output-spread figure added Dec 5; pay for it by keeping only the L = 18 multiple of Theorem 4.1 in V-B). Figures are never the lever (ICC §6), so if we run over, prose gets cut first. The order to cut is in §6.

---

## 5. Paragraph plan

Each line is **[idea] → what it does → citations → hand-off to the next paragraph**.

### Abstract (~170 words, one paragraph)
- Problem: VQCs lose their gradient as qubits are added.
- The method in one sentence.
- What we do: reproduce, then test on a classifier, under noisy hardware simulation, with Adam, and across circuits.
- Headline numbers **as ranges across conditions**, e.g. "gaps of 0.6–2.2 that grow with depth".
- One-line take-away.
- Define every term inside the abstract itself.

### I. Introduction (~480 words)
1. **[VQCs are trained like neural networks, and their gradients vanish as they get wider]** → *establishes* → Cerezo 2021 VQA, McClean 2018, Thanasilp 2023 → ends on "the starting point of training decides whether a VQC can be trained at all."
2. **[Initialization is the cheapest lever, and a depth-scaled Gaussian initialization comes with a qubit-independent guarantee]** → *introduces the object of study* → Glorot 2010, He 2015, Zhang 2022 → ends on "this paper asks whether that guarantee translates into trainability under conditions an ML practitioner faces."
   - ⚠ **Your call:** this paragraph names Zhang et al.'s method. That's unavoidable in a reproduction paper. But "they only tested X" stays out of it; that sentence belongs in Related Work.
3. **[Five properties of the practical setting, each mapped to one experiment]** → *narrows* → no citations, or one each → ends on the evaluation approach.
   - Real tasks have data inputs, which break the symmetry of a zero start → the classifier.
   - Devices are noisy, and noise compounds with depth → noisy hardware simulation.
   - Gradients come from shots → shot cost.
   - Practitioners use adaptive optimizers → Adam.
   - The theory covers one circuit family → the circuit comparison.
4. **[Contributions]** → bullets, each about as short as a Q line, **no numbers**:
   - an independent reproduction;
   - the deep-classifier test;
   - noisy hardware simulation and shot cost;
   - the Adam interaction;
   - the circuit-design dependence.

   No organization paragraph.

### II. Related Work (~300 words, a story, idea first and author second)
1. **[Barren plateaus have several causes]**: width, global costs, noise. Ends on "initialization targets the first."
   - McClean 2018, Cerezo 2021 cost, Wang 2021.
2. **[Initialization strategies]**: identity blocks (Grant 2019), the depth-scaled Gaussian (Zhang 2022). What Zhang et al. evaluated: Heisenberg and LiH, Gaussian gradient noise, GD and Adam on physics tasks.
3. **[Closest lines of work]**:
   - Classifier benchmarks of initializations use shallow circuits without a severe plateau and without noise (Rahman 2026).
   - The nearest noise-plus-initialization study uses idealized depolarizing noise and a different small-angle start (Shen 2026).
   - **Both must be verified against the papers before drafting.**
4. **[Gap, then caveat]**: none of them tests a depth-scaled initialization on a deep classifier under calibrated device noise with both optimizers. Then the caveat: provably trainable circuits may be classically simulable (Cerezo 2025).
   - Kazi decides whether the caveat stays here or moves to the Conclusion.

### III. Problem Setting (~300 words, plain text, NO symbols)
- **Lead-in:** "In this work, a VQC refers to …", and what the section covers.
- **P1 [the model]:**
  - rotation gates with trainable angles;
  - CZ gates between neighbouring qubits;
  - a block structure repeated in depth;
  - cite Fig. 1 in the text.
- **P2 [output and cost]:**
  - the output is a measured average over shots;
  - gradients come from the parameter-shift rule, at two circuit evaluations per weight;
  - device noise (gate errors, decay, readout) and the IBM calibrated noise models.
- **P3 [the two tasks in words]:**
  - the Heisenberg task: find the lowest energy of a spin chain;
  - the MNIST task: separate digits 3 and 8 after PCA, with the circuit's only output read from one qubit and no classical layers after it.

### IV. Methodology (~400 words + equations)
- **Lead-in:** one sentence.
- **A. Loss Functions**:
  - the Heisenberg energy, Eq. (1);
  - the classifier output and MSE loss, Eq. (2);
  - define S here as the number of qubits one measured term touches.
- **B. Gaussian Initialization**:
  - the rule, Eq. (3), with its worked values (1/160 and 1/80, and 526× less variance than uniform);
  - Theorem 4.1, Eq. (4), with floors of 5.6×10⁻⁴ and 4.5×10⁻²;
  - the S^-S caveat;
  - Corollary 4.3 in one sentence;
  - what the theory does not cover.
- **C. Training and Gradient Estimation**:
  - the parameter-shift formula;
  - the GD and Adam updates in one line each;
  - the cost per step, 3(2P+1) circuit evaluations for the Heisenberg task;
  - that the initialization changes the step count, not the cost per step.

### V. Simulation Results
- **Lead-in:** what is evaluated, on which tasks, and against which baselines.
- **A. Simulation Settings (~250 words + Table I).**
  - **Table I**, grouped as circuit / tasks and data / training / noise / evaluation / metrics:
    - every parameter: qubits, blocks, weights, learning rate, steps, batch, seeds, PCA dimension, shots, backends;
    - the metric definitions: gradient ratio, steps-to-target, test accuracy and MSE, shots-to-target, wall-clock per step.
  - **Prose:**
    - the data split;
    - the baselines in one sentence each, names in italics: *uniform*, *zero*, *logistic regression*, *majority class*;
    - the protocol: same data, same seeds across initializations; error bars are SD across seeds; comparisons are reported as k of n seeds;
    - the software, and the Qiskit–PennyLane agreement to 10⁻¹⁴.
  - **Never repeat the table in prose.**
- **Findings**, each subsection opening with its figure reference:

| Sub | Title (by finding) | Claims | Floats | Words |
|---|---|---|---|---|
| B | Gradient Magnitude at Initialization | C1, C2 | Fig. 2 | ~200 |
| C | Training on the Heisenberg Task | C3, C4, Adam crossover | Fig. 3 | ~200 |
| D | Training the VQC Classifier | C5, C6, C7, output spread (numbers from `plot_output_spread.py`) | Fig. 4, Fig. 4b, Table II | ~250 |
| E | Robustness to Device Noise | C8, C9, C10 | Fig. 5 | ~250 |
| F | Measurement and Wall-Clock Cost | C11, C12 | Fig. 6 | ~150 |
| G | Interaction with Adaptive Optimizers | C13, uniform's fragility (−7.37 clean against −1.73 noisy) | Fig. 7 | ~150 |
| H | Dependence on Circuit Design | C14 | Fig. 8 | ~150 |

- **Limitations sentence** at the end of H: noise is simulated, sizes are small, seed counts are small, LiH and Theorem 4.2 are not reproduced.

### VI. Conclusion (~150 words, one paragraph)
- Restate the question.
- Give the findings as plain statements without numbers or p-values.
- Future work as directions, each following from a limitation already stated:
  - a real hardware run;
  - more qubits under noise;
  - initialization rules for other circuit families;
  - richer readouts.

---

## 6. If we run over 6 pages: what to cut, in order
1. Sentences that restate Table I, the abstract or a contribution bullet.
2. Merge the closest-work paragraph (II-3) into the gap paragraph (II-4).
3. Merge III P2 into P1.
4. The Corollary 4.3 sentence in IV-B.
5. The 7-qubit sentence (C9) becomes a clause in E.

Never cut by shrinking figures, fonts or margins.

---

## 7. Figures (ICC §5)

Regenerate every result figure with a new `code/plot_paper.py`, one function per figure. **Style rules:**
- No titles on single-panel figures. No rotated y-labels. The metric goes in the panel title or the caption.
- The legend sits below, in rows.
- Line width 0.4–0.6 pt. Error bars show SD across seeds.
- **Colours, one meaning across all figures:**
  - Gaussian: blue `#0072BD`;
  - uniform: black / grey;
  - zero: orange `#D95319`;
  - noiseless: dashed; noisy: solid.
- Output is PNG with `pad_inches=0`, included at full `\columnwidth`.
- Check the printed font size is at least body size.

| Fig. | Content | Data | Replaces |
|---|---|---|---|
| 1 | Circuit, one block with encoding | `vqc_s2d_15q_1block.pdf` (check the style) | new |
| 2 | Squared gradient norm at initialization against qubits | `results/e1_*` | slide_e1 |
| 3 | Heisenberg energy against step, GD (panel a) and Adam (panel b) | `results/e2_*` | slide_e2 |
| 4 | Classifier test MSE against step, GD and Adam | `results/s2d_*` | slide_s2d |
| 4b | **Classifier output before training, Gaussian vs uniform** (Dec 5): uniform squeezes every image to ≈0, so MSE ≈ (0 − 1)² = 1, which explains the flat uniform GD curve | `results/output_spread_*` from `code/output_spread.py`, plot `code/plot_output_spread.py` (paper style, `paper_fig_style.py`) | new; replaces the Block 7 digits version |
| 5 | Final energy against depth, noiseless dashed and noisy solid | `results/e4b_*` | slide_e4b |
| 6 | Shots to 70% of E₀ | `results/e4_*` | slide_e4 |
| 7 | Noisy gap against depth, GD and Adam | `results/e4b_adam_*` | slide_e4b_adam |
| 8 | Circuit designs: accuracy and gradient gain | `results/ansatz_screen_*` | slide_ansatz_screen |

**Captions:** name the exhibit, the metric and the x-axis, and what the bars and dashes mean. No symbol definitions. Fig. 3 cites the paper's Fig. 2(a).

---

## 8. Workflow and schedule

**Per section:**
1. Claude shows the paragraph plan from §5 for that section, updated against the current text, and waits for an OK.
2. Claude drafts **one paragraph** with 2–3 wordings for the choices that matter, then gives the LaTeX and numbered Overleaf find/replace steps.
3. Kazi writes or chooses his version in Overleaf and says what he applied. Claude syncs the mirror.
4. Next paragraph. Results go one subsection at a time.

**Order:** abstract (Kazi's choice, revisited at the end) → V-A Settings and Table I → V-B to V-H → IV Methodology → III Problem Setting → II Related Work → I Introduction → VI Conclusion → captions.

| When | Do |
|---|---|
| **Sat Dec 5** | Abstract. Regenerate figures and recompute numbers (Claude, in parallel). V-A to V-E |
| **Sun Dec 6** | V-F to V-H, IV, III. Verify Rahman 2026 and Shen 2026. Then II, I, VI. First full compile |
| **Mon Dec 7** | Space pass, final sanity check (ICC §8), submit |

---

## 9. Open items

**Before the course submission**
- [ ] Recompute every number from the raw result files by script, and record which directory is authoritative.
- [x] Check L = 18 for 10 blocks against the code. `code/ansatz.py`: rotation layers = 2·blocks = L + 2, so L = 2·blocks − 2 = 18 (Dec 5). Still confirm it against the paper's own definition of L when writing IV-B.
- [ ] Check the Q1 draw count and the 7-qubit block counts.
- [ ] Read Rahman 2026, Shen 2026, Thanasilp 2023, Grant 2019 and Wang 2021, and check our one-line description of each (MUN proxy). Prefer published versions.
- [ ] Regenerate figures in paper style (§7).
- [ ] Make the GitHub repo public, or share it with the instructor.
- [ ] Run the ICC §8 sanity check: numbers, Table I against the code, claim consistency, captions, a notation script, references, spellcheck, page count.

**Before a paper submission** (not needed for the course)
- [ ] ≥10 seeds per condition, so a paired Wilcoxon test is meaningful.
- [ ] Noisy hardware simulation at more qubits (MPS or trajectory simulation), or a real hardware run.
- [ ] Choose a venue and switch the template to conference mode.
- [ ] Decide whether the reproduction stays the frame, or the paper leads with the extensions.
