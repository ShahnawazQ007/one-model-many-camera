"""HyperLeaf ablation table (5-fold CV, seed 0): SVCT vs. calibration-errors-only and physics-free channel subsampling.
Sources: data/cv_all_cameras.csv (Step 9) + ../results/step10_ablation/hyperleaf/cv_all_cameras_ablation.csv (Kaggle 07a/07b)."""
import pandas as pd
a = pd.read_csv("../results/step10_ablation/hyperleaf/cv_all_cameras_ablation.csv")
c = pd.read_csv("data/cv_all_cameras.csv")
d = pd.concat([a, c[a.columns]])
REAL = ['dji_p4_multispectral', 'generic_rgb', 'generic_rgb_nir', 'micasense_no_red_edge', 'micasense_rededge_mx',
        'parrot_sequoia', 'sentinel2a_vnir']
ROWS = [("204-band model, no augmentation", "204-band baseline"), ("Calibration errors only", "Calibration errors only"),
        ("Channel subsampling, no SRF", "Channel subsampling (no SRF)"), ("SVCT, interpolation", "SVCT (interp)"),
        ("SVCT, wavelength stem", "SVCT (wavelength stem)")]
def agg(cond, cams, col):
    m = d[d.camera.isin(cams) & (d.condition == cond)].groupby(["method", "fold"])[col].mean().groupby("method")
    return m.mean(), m.std()
COLS = [("nominal", REAL, "cultivar_acc"), ("nominal", REAL, "Fertilizer_R2"), ("nominal", REAL, "GrainWeight_R2"),
        ("nominal", REAL, "PhiPS2_R2"), ("drift+radio", REAL, "cultivar_acc"), ("drift+radio", REAL, "Fertilizer_R2"),
        ("nominal", ["hyperspectral_204"], "cultivar_acc")]
stats = [agg(*k) for k in COLS]
f = lambda v: f"$-${abs(v):.3f}" if v < 0 else f"{v:.3f}"
L = ["\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
     " & \\multicolumn{4}{c}{7 unseen cameras, ideal} & \\multicolumn{2}{c}{Drift + calibration} & Original \\\\",
     "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-8}",
     "Training & Cultivar acc. & Fertilizer $R^2$ & Grain $R^2$ & $\\Phi_{PSII}$ $R^2$ & Cultivar acc. & Fertilizer $R^2$ & Cultivar acc. \\\\",
     "\\midrule"]
for i, (name, key) in enumerate(ROWS):
    if i == 3: L.append("\\midrule")
    best = []
    cells = []
    for j, (mu, sd) in enumerate(stats):
        top = max(mu[k] for _, k in ROWS[1:]) if j < 6 else None
        s = f"{f(mu[key])}$\\pm${sd[key]:.3f}"
        cells.append(f"\\textbf{{{s}}}" if top is not None and abs(mu[key] - top) < 1e-9 else s)
    L.append(name + " & " + " & ".join(cells) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open("tables/tab_ablation_hl.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))
