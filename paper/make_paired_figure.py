"""Per-fold paired comparison figure (fig_paired_folds.pdf).
(a, b) Repeated plot-grouped CV, 2 partitions x 5 folds: 204-band model vs SVCT (interpolation), mean over the seven
unseen cameras, ideal condition. (c) HyperLeaf ablation, 5 folds (seed 0): physics-free channel subsampling vs SVCT.
Sources: data/cv_all_cameras.csv, data/cv_all_cameras_seed1.csv,
../results/step10_ablation/hyperleaf/cv_all_cameras_ablation.csv."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
REAL = ['dji_p4_multispectral', 'generic_rgb', 'generic_rgb_nir', 'micasense_no_red_edge', 'micasense_rededge_mx',
        'parrot_sequoia', 'sentinel2a_vnir']

s0 = pd.read_csv("data/cv_all_cameras.csv"); s1 = pd.read_csv("data/cv_all_cameras_seed1.csv")
rep = pd.concat([s0, s1[s0.columns]])
rep = rep[rep.camera.isin(REAL) & (rep.condition == "nominal")].groupby(["method", "seed", "fold"]).mean(numeric_only=True)
ab = pd.read_csv("../results/step10_ablation/hyperleaf/cv_all_cameras_ablation.csv")
abl = pd.concat([ab, s0[ab.columns]])
abl = abl[abl.camera.isin(REAL) & (abl.condition == "nominal") & (abl.seed == 0)] \
    .groupby(["method", "fold"]).mean(numeric_only=True)

panels = [
    ("(a) Cultivar accuracy, 10 folds", rep, "204-band baseline", "SVCT (interp)", "cultivar_acc",
     ("204-band\nmodel", "SVCT"), S1),
    ("(b) Fertilizer $R^2$, 10 folds", rep, "204-band baseline", "SVCT (interp)", "Fertilizer_R2",
     ("204-band\nmodel", "SVCT"), S1),
    ("(c) Cultivar accuracy, ablation, 5 folds", abl, "Channel subsampling (no SRF)", "SVCT (interp)", "cultivar_acc",
     ("Channel\nsubsampling", "SVCT"), S3),
]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
out = {}
for ax, (title, df, ma, mb, col, labs, c0) in zip(axes, panels):
    a, b = df.loc[ma][col], df.loc[mb][col]
    a, b = a.align(b, join="inner")
    for va, vb in zip(a, b):
        ax.plot([0, 1], [va, vb], color=GRID if vb > va else S2, lw=1.0, zorder=1)
    ax.scatter(np.zeros(len(a)), a, s=22, color=c0, zorder=2, edgecolors="white", linewidths=0.8)
    ax.scatter(np.ones(len(b)), b, s=22, color=S2, zorder=2, edgecolors="white", linewidths=0.8)
    ax.plot([0, 1], [a.mean(), b.mean()], color=INK, lw=1.8, zorder=3)
    ax.text(1.08, b.mean(), f"mean\n{b.mean():.3f}", va="center", fontsize=6.5, color=INK2)
    ax.text(-0.08, a.mean(), f"mean\n{a.mean():.3f}", va="center", ha="right", fontsize=6.5, color=INK2)
    ax.set_xlim(-0.55, 1.55); ax.set_xticks([0, 1]); ax.set_xticklabels(labs, fontsize=7.5)
    n_up = int((b > a).sum()); ax.grid(axis="x", visible=False)
    ax.set_title(f"{title}\nSVCT higher in {n_up}/{len(a)} folds", fontsize=8, loc="left", color=INK)
    out[title] = (round(a.mean(), 3), round(b.mean(), 3), n_up, len(a))
axes[0].set_ylabel("Mean over the seven unseen cameras")
fig.tight_layout(); fig.savefig("figures/fig_paired_folds.pdf"); plt.close(fig)
print(out)
