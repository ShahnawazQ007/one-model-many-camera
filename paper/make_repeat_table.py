"""Repeated plot-grouped CV (2 random partitions x 5 folds): 204-band model vs SVCT (interpolation).
Sources: data/cv_all_cameras.csv (seed 0, Step 9) + data/cv_all_cameras_seed1.csv (seed 1, Kaggle 07c/07d)."""
import pandas as pd, numpy as np
from scipy import stats
s0 = pd.read_csv("data/cv_all_cameras.csv"); s1 = pd.read_csv("data/cv_all_cameras_seed1.csv")
d = pd.concat([s0, s1[s0.columns]])
REAL = ['dji_p4_multispectral', 'generic_rgb', 'generic_rgb_nir', 'micasense_no_red_edge', 'micasense_rededge_mx',
        'parrot_sequoia', 'sentinel2a_vnir']
T = [("cultivar_acc", "Cultivar acc."), ("Fertilizer_R2", "Fertilizer $R^2$"), ("GrainWeight_R2", "Grain $R^2$"),
     ("PhiPS2_R2", "$\\Phi_{PSII}$ $R^2$")]
f = lambda v: f"$-${abs(v):.3f}" if v < 0 else f"{v:.3f}"
def pfmt(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"
L = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
     "Condition & Trait & 204-band model & SVCT & Gain (folds better) & Corrected $p$ & $d_z$ \\\\", "\\midrule"]
for cond, cname in [("nominal", "Ideal"), ("drift+radio", "Drift + calibration")]:
    m = d[d.camera.isin(REAL) & (d.condition == cond) & d.method.isin(["204-band baseline", "SVCT (interp)"])] \
        .groupby(["method", "seed", "fold"])[[t for t, _ in T]].mean()
    for i, (t, tn) in enumerate(T):
        a, b = m.loc["SVCT (interp)"][t], m.loc["204-band baseline"][t]
        g = (a - b); J = len(g)
        tc = g.mean() / np.sqrt((1 / J + 0.25) * g.var(ddof=1)); pc = 2 * stats.t.sf(abs(tc), J - 1)
        L.append(f"{cname if i == 0 else ''} & {tn} & {f(b.mean())}$\\pm${b.std():.3f} & {f(a.mean())}$\\pm${a.std():.3f}"
                 f" & $+${g.mean():.3f} ({(g > 0).sum()}/{J}) & {pfmt(pc)} & {g.mean() / g.std(ddof=1):.1f} \\\\")
    if cond == "nominal": L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]
open("tables/tab_repeat.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L))
