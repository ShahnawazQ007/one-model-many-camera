# Expert review of manuscript v9 ("One Model, Any Camera")

Verdict before fixes: **minor revision**. The science is now strong:
- main effect with repeated CV (10/10 folds),
- physics ablation on three datasets,
- two real second sensors,
- leakage-controlled protocol,
- verified references.

The remaining issues are consistency, statistical reporting and polish. No new experiment is needed.

## Global (every agent, in its own files)
- G1 Spelling: use British spelling consistently (-ise/-isation, colour, modelling). Keep two exceptions: "domain randomization" (an established term) and "fertilizer" (the dataset's target name). Do not change citation keys, labels, file names or numbers.
- G2 Tone: confident and precise. Add no limitation or weakness sentences. Change no numbers unless the item says so, and trace every number you write to `tables/*.tex` or `data/*`.

## A. Front matter + Introduction + Related work (`sections/00_front.tex`, `01_introduction.tex`, `02_related.tex`)
- A1 Consistency: the abstract gives the five-fold numbers (0.38 → 0.72), while Highlight 2 gives the ten-fold numbers (0.39 vs 0.73). Make Highlight 2 consistent with the abstract and Table 5. For example: "Cultivar accuracy 0.72 vs. 0.38 on unseen cameras; gain reproduced in 10 of 10 folds." Each highlight must be at most 85 characters including spaces; there are at most 5 highlights.
- A2 Abstract (must stay at most 250 words; count it): keep every number. Check the sentence order: problem → method → main result → robustness → ablation → real camera → take-away.
- A3 Introduction, contribution 5: make it precise and consistent with Section 4.6:
  - HyperLeaf: ahead in 5 of 5 folds for cultivar and fertilizer.
  - Spectral datasets: 15 of 15 paired runs on broad-band cameras.
  - No claim beyond that.

## B. Methods (`sections/03_methods.tex`, plus `refs.bib`, which only this agent may edit)
- B1 Metrics and statistics: add the repeated-CV test, i.e. the corrected resampled test with J = 10 paired folds (two partitions × five folds). Add that, treating the four HyperLeaf traits as one family, p-values of the repeated CV are also judged with Holm's step-down correction (Holm 1979, Scandinavian Journal of Statistics 6(2):65–70). Verify the reference with WebSearch before adding it to refs.bib (key `holm1979`).
- B2 Implementation: add a short reproducibility sentence.
  - Each fold trains on one NVIDIA T4 in about 1–3.5 h; this comes from the Kaggle logs in `kaggle_runs/*.log`, where the "ok in N min" lines range from about 58 to 195 min.
  - All run logs and per-camera result files are released with the code.
- B3 The "Augmentation baselines" paragraph must state that on HyperLeaf the edge bands (first and last) are excluded from channel subsampling (`experiments/train_svct.py`, `draw_virtual`). Verify this in the code.

## C. Results (`sections/04_results.tex`)
- C1 Repeated cross-validation paragraph: add the Holm-adjusted result over the four traits, computed from `data/cv_all_cameras.csv` and `data/cv_all_cameras_seed1.csv` using the same corrected-p computation as `make_repeat_table.py`. State which traits stay significant, ideal and drift + calibration separately. Write a script in /tmp/agentC2/ to compute it, and report exactly what it gives.
- C2 Check every float's order of first citation in Results after your edits. Elsevier numbers tables and figures in citation order.
- C3 Section 4.2: the sentence "SVCT is better in every fold on every trait (Table 6); the gains are large … and significant after the cross-validation correction (cultivar …, fertilizer …)" is correct. Add one clause that grain weight and ΦPSII are better in every fold but not individually significant after correction over five folds (Table 6), and that the repeated CV resolves ΦPSII (corrected p = 0.010). Positive framing, accurate numbers.

## D. Discussion + Conclusion (`sections/05_discussion.tex`, `06_conclusion.tex`)
- D1 Conclusion: add the two new pieces of evidence in one sentence each:
  - the gain is reproduced in 10 of 10 folds of a repeated cross-validation;
  - physically simulated cameras beat physics-free channel subsampling on all three datasets.

  Keep it short (at most 8 sentences).
- D2 Replace the remaining "camera-independent" (DOFA objection) with "camera-agnostic".
- D3 Objection "This is only data augmentation": add the HyperLeaf drift + calibration result (cultivar +0.086 in 5 of 5 folds, corrected p = 0.038; source `data/ablation_hyperleaf.json`).
- D4 Data and code availability: also mention that the Kaggle run logs (`kaggle_runs/`) and all per-camera result files are in the repository.

---
## Resolution (manuscript v10)
All items in G, A, B, C and D are resolved.
- Holm-adjusted p-values were verified independently from the data (stored in `paper/data/cv_stats_2seeds.json`).
- Every decimal number in every section was traced to its source; 0 numbers are unmatched apart from the code constant 1.25.
- Tables 1–15 and Figures 1–9 appear in order of first citation.
- The manuscript compiles with 0 errors and 0 undefined references; it is 23 pages.
- A flattened single-file version (`manuscript_flat.tex`) gives identical text.
