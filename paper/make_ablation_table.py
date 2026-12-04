"""Ablation table on the two spectral datasets (results/step10_ablation): physics-based virtual cameras vs. generic
augmentation and physics-free channel subsampling. Reads data/ablation_means.json (written from the all-folds CSVs)."""
import json
m = json.load(open("data/ablation_means.json"))
ROWS = [("\\multicolumn{10}{@{}l}{\\textit{Bands interpolated to the training grid (MLP)}}", None),
        ("\\quad No augmentation", "full"), ("\\quad Calibration errors only", "calaug"),
        ("\\quad Channel subsampling, no SRF", "chansub"), ("\\quad SVCT without calibration errors", "svct_nocal"),
        ("\\quad SVCT", "svct"),
        ("\\multicolumn{10}{@{}l}{\\textit{Wavelength tokens}}", None),
        ("\\quad Channel subsampling, no SRF$^\\dagger$", "tok_chansub"), ("\\quad SVCT", "svct_tok")]
COLS = [("deephs_bb", ["fruit_acc", "sugar_R2", "log_firmness_R2"]), ("estrada_sim", ["crop_acc", "chlorophyll_R2", "water_FMC_R2"]),
        ("estrada_rm", ["crop_acc", "chlorophyll_R2", "water_FMC_R2"])]
best = {(g, c): max(m[g][k][c] for _, k in ROWS if k) for g, cs in COLS for c in cs}
f = lambda v: f"$-${abs(v):.3f}" if v < 0 else f"{v:.3f}"
L = ["\\begin{tabular}{@{}lccccccccc@{}}", "\\toprule",
     " & \\multicolumn{3}{c}{DeepHS: real Corning $\\rightarrow$ 7 profiles} & \\multicolumn{3}{c}{Estrada: 7 simulated cameras}"
     " & \\multicolumn{3}{c}{Estrada: real MicaSense} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}",
     "Training & Fruit acc. & Sugar $R^2$ & Firmn.\\ $R^2$ & Crop acc. & Chl.\\ $R^2$ & Water $R^2$ & Crop acc. & Chl.\\ $R^2$ & Water $R^2$ \\\\",
     "\\midrule"]
for name, k in ROWS:
    if k is None:
        L.append(name + " \\\\"); continue
    cells = []
    for g, cs in COLS:
        for c in cs:
            v = m[g][k][c]; s = f(v)
            cells.append(f"\\textbf{{{s}}}" if abs(v - best[(g, c)]) < 1e-9 else s)
    L.append(name + " & " + " & ".join(cells) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open("tables/tab_ablation1d.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))
