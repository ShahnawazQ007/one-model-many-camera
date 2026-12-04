# Senior review: "One Model, Any Camera" (manuscript v5)

Target: Computers and Electronics in Agriculture. Verdict before revision: **major revision**. The idea is clear, the evidence is strong (5/5 folds, corrected tests, two real second cameras), and the defence is well referenced. The issues below are ones a careful reviewer would raise. None needs a new experiment. All of them are fixable in the text, the tables or the float order.

## A. Front matter, Introduction, Related work (`sections/00_front.tex`, `01_introduction.tex`, `02_related.tex`)
- A1 (minor) Related work, sensor-agnostic paragraph: "both are pre-trained on large multi-sensor collections" now follows three models (Panopticon, DOFA, SMARTIES). The word "both" is wrong.
- A2 (major) The Introduction has no evidence that growers actually use cheap multispectral, phone or satellite sensors. Add 1–2 verified references, e.g. a review of UAV multispectral use in precision agriculture.
- A3 (major) Related work, simulation paragraph: the claim "SRF-based simulation of broad-band sensors from hyperspectral data is standard in remote sensing" cites only Panopticon. Add a classic vegetation example, e.g. Clevers & Gitelson 2013 (simulating Sentinel-2/3 red-edge bands from field spectra for chlorophyll and nitrogen). Verify every bibliographic detail.
- A4 (check) Elsevier limits: each Highlight is at most 85 characters including spaces, the abstract is at most 250 words, and there are at most 6 keywords. Count them and tighten if needed without losing numbers.
- A5 (minor) Contribution 1 calls the setup "a benchmark". Make clear that it is released as code (camera profiles, splits, scripts).

## B. Methods (`sections/03_methods.tex`)
- B1 (major) Inconsistency: Section 3.2 says the measured per-band gain differences of 0.86–1.35 "set" the calibration-error range, but the range used is [0.8, 1.25]. Since 1.35 > 1.25, a reviewer will spot this. Reword accurately: the range was chosen to be of the same order as the measured differences, and a factor of 1.25 either way covers the typical inter-camera differences. Do not claim that it covers 1.35.
- B2 (major) Figure order: Section 3.2 cites Fig. `fig:sim`, which is placed in Results (Section 4.6). Elsevier numbers figures in order of first citation, so this breaks the numbering. Refer to "Section 4.6" only, not to the figure.
- B3 (major, reproducibility) The stem formula uses "rms" undefined, and the hypernetwork size, number of Fourier frequencies, and the MLP and token-model sizes are not given. Take the exact values from the code (`anycam/svct.py`, `anycam/spectral1d.py`, `scripts/` or `experiments/`) and state them briefly.
- B4 (minor) The corrected resampled t-test needs its settings stated: k = 5 folds and test/train ratio n2/n1 = 1/4.
- B5 (minor) Rationale, "A standard pretrained CNN": keep it, but note that ConvNeXt-T was higher on fertilizer and grain (Table 4), so the claim should be explicitly about cultivar accuracy (it already is) and the choice about cost. No change in tone needed.

## C. Results (`sections/04_results.tex`)
- C1 (major) Table numbering order: in 4.2 the text cites `tab:cv` first, then `fig:percamera`, `tab:stats`, `tab:cvpc`, `tab:official`, but the source order is cvpc, official, cv, figure, stats. Reorder the float environments to match the order of first citation: tab:cv, fig:percamera, tab:stats, tab:cvpc, tab:official.
- C2 (major) Mixed protocols: "approaching models trained separately for each camera (0.757 and 0.765 on the official split)" compares a CV mean with an official-split reference. Make the comparison explicit and fair: say the camera-specific reference comes from the official split, and give the official-split SVCT numbers next to it (Table `tab:official`: stem 0.670 / 0.582, interp 0.732 / 0.468 vs 0.757 / 0.765).
- C3 (major) "0.253 for the phone, the level of chance for four cultivars": the classes are not balanced (official test rows: 220, 270, 130, 200; majority 270/820 = 0.33). Reword as "close to the 0.25 expected from uniform guessing".
- C4 (major, factual) Training curves: "the SVCT models ... keep improving for 72 (stem) and 150 (interpolation) epochs". `data/training_curves.json` only stores total epochs (stem 72, interp 150) under early stopping with patience 50, so the stem's best epoch was about 22. Check `paper/make_extra_figures.py` and the source notebooks (`kaggle_runs/05c_step7_round3.ipynb` cells 2 and 3) for the actual best epochs, and state what is true, e.g. "SVCT trains longer (72 and 150 epochs with early stopping) because every batch shows a new camera". Never invent an epoch number.
- C5 (minor) The Estrada simulated-phone claim "far better" needs its numbers: the crop accuracy on the phone camera from the confusion figure, seed 0, is 0.427 → 0.782 (`data/confusion_summary.json`).
- C6 (minor) Model size: "SVCT adds no inference cost to a standard ResNet18" is true for the interpolation variant (identical architecture). The stem adds 0.43 M parameters but is faster on few bands. Say exactly that (Table `tab:cost`: 11.60 M vs 11.81 M parameters; 164 ms vs 55 ms).
- C7 (check) Every number in Results must match `tables/*.tex` and `data/*.json`. Run a check.

## D. Discussion and Conclusion (`sections/05_discussion.tex`, `06_conclusion.tex`)
- D1 (minor) 5.1 has an over-long line merge: "...camera-independent one. Camera-specific models show..." Split it into a clean paragraph flow.
- D2 (minor) Objection 1 cites Section `sec:sim` for simulator validation. After B2 the validation lives in 4.6 (`sec:real`), so point there.
- D3 (minor) "camera-independent" is used as a strong absolute. Use "camera-agnostic" or "works across cameras" once or twice to avoid an overclaim, keeping the confident tone.
- D4 (minor) Conclusion: add one sentence on the practical take-away (only band centres and widths are needed), consistent with 5.3.

## E. Outside the text (for the author)
- E1 The data and code statement points to the GitHub repository, which is currently private. Make it public, or provide a Zenodo DOI, before submission.
- E2 The SLR is cited as an unpublished manuscript. If it gets accepted before submission, update the reference.

---
## Resolution (manuscript v6)
All items A1–A5, B1–B5, C1–C7 and D1–D4 are resolved. Final review checks:
- All decimal numbers in every section are traced to `tables/`, `data/`, the code (`anycam/svct.py` gain range) or `docs/STEP4_SIMULATOR_CHECK.md` (measured gains 0.86–1.35). 0 unmatched.
- Figures 1–9 and Tables 1–12 are numbered in order of first citation, and all Results floats are inside Results.
- Extra fix from the final review: the Estrada real-MicaSense sentence mixed two SVCT variants. It now gives ranges over both (chlorophyll 0.425–0.465, crop 0.524–0.543).
- One stricter p-value report: corrected p ≤ 0.0084 (cultivar) and ≤ 0.0226 (fertilizer).
- Compiles with 0 errors and 0 undefined references; 21 pages.
- Still to do by the author before submission: E1 (make the repository public, or add a Zenodo DOI) and E2.
