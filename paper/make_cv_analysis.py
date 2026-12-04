"""Manuscript analyses from saved results only (no training):
- 5-fold CV per-camera table + figure, statistics (paired t, Nadeau-Bengio corrected t, Cohen's d_z, fold wins)
- accuracy vs number of bands on random unseen cameras (CV)
- simulator agreement: two real hyperspectral cameras (DeepHS) vs real drone camera (Estrada)
python paper/make_cv_analysis.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG, TAB, DAT = ROOT / "paper/figures", ROOT / "paper/tables", ROOT / "paper/data"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
CAMS = ["generic_rgb", "generic_rgb_nir", "dji_p4_multispectral", "micasense_rededge_mx", "micasense_no_red_edge",
        "parrot_sequoia", "sentinel2a_vnir"]
SHORT = {"generic_rgb": "Phone RGB\n(3)", "generic_rgb_nir": "RGB+NIR\n(4)", "dji_p4_multispectral": "DJI P4M\n(5)",
         "micasense_rededge_mx": "MicaSense\n(5)", "micasense_no_red_edge": "MicaSense\nno RE (4)",
         "parrot_sequoia": "Sequoia\n(4)", "sentinel2a_vnir": "Sentinel-2\n(10)"}
NAME = {"generic_rgb": "Phone RGB", "generic_rgb_nir": "RGB+NIR", "dji_p4_multispectral": "DJI P4M",
        "micasense_rededge_mx": "MicaSense", "micasense_no_red_edge": "MicaSense, no RE", "parrot_sequoia": "Sequoia",
        "sentinel2a_vnir": "Sentinel-2"}
B, ST, IN = "204-band baseline", "SVCT (wavelength stem)", "SVCT (interp)"
f3 = lambda v: f"{v:.3f}".replace("-", "$-$")

cv = pd.read_csv(DAT / "cv_all_cameras.csv")
real = cv[cv.camera.isin(CAMS)]
pf = real.groupby(["method", "condition", "fold"])[["cultivar_acc", "Fertilizer_R2", "GrainWeight_R2", "PhiPS2_R2"]].mean().reset_index()
off = pd.read_csv(DAT / "per_camera.csv")
oracle = off[(off.method == "oracle")].set_index("camera")

# ---------------------------------------------------------------- per-camera CV table
nom = real[real.condition == "nominal"]
pc = nom.groupby(["camera", "method"])[["cultivar_acc", "Fertilizer_R2"]].agg(["mean", "std"])
rows = []
for c in CAMS:
    cells = []
    for col in ("cultivar_acc", "Fertilizer_R2"):
        best = max(pc.loc[(c, m), (col, "mean")] for m in (ST, IN))
        for m in (B, ST, IN):
            v = pc.loc[(c, m), (col, "mean")]
            s = f3(v)
            cells.append(("\\textbf{" + s + "}") if (m != B and np.isclose(v, best)) else s)
        cells.append(f3(oracle.loc[c, col]))
    rows.append(f"{NAME[c]} & " + " & ".join(cells) + " \\\\")
(TAB / "tab_cv_per_camera.tex").write_text(
    "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n & \\multicolumn{4}{c}{Cultivar accuracy} & \\multicolumn{4}{c}{Fertilizer $R^2$} \\\\\n"
    "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}\nCamera & Base & Stem & Interp & Own$^\\dagger$ & Base & Stem & Interp & Own$^\\dagger$ \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- statistics
k, ratio = 5, 1 / 4  # 5 folds: n_test / n_train ~ 1/4 (Nadeau & Bengio 2003 correction)
st_rows, js = [], {}
for col, lab in [("cultivar_acc", "Cultivar accuracy"), ("Fertilizer_R2", "Fertilizer $R^2$"),
                 ("GrainWeight_R2", "Grain weight $R^2$"), ("PhiPS2_R2", "$\\Phi_{PSII}$ $R^2$")]:
    for cond in ("nominal", "drift+radio"):
        P = pf[pf.condition == cond].pivot(index="fold", columns="method", values=col)
        for m, ml in ((ST, "Stem"), (IN, "Interp")):
            d = (P[m] - P[B]).to_numpy()
            mu, sd = d.mean(), d.std(ddof=1)
            t_p = stats.ttest_rel(P[m], P[B]).pvalue
            t_c = mu / np.sqrt((1 / k + ratio) * sd ** 2)
            p_c = 2 * stats.t.sf(abs(t_c), k - 1)
            dz = mu / sd
            js[f"{col}|{cond}|{ml}"] = dict(gain=mu, p=t_p, p_corr=p_c, dz=dz, wins=int((d > 0).sum()))
            if cond == "nominal" or col in ("cultivar_acc", "Fertilizer_R2"):
                cl = "ideal" if cond == "nominal" else "drift + calib."
                st_rows.append(f"{lab} & {cl} & {ml} & {f3(mu)} & {int((d > 0).sum())}/5 & {t_p:.4f} & {p_c:.4f} & {dz:.1f} \\\\")
(TAB / "tab_stats.tex").write_text(
    "\\begin{tabular}{@{}lllccccc@{}}\n\\toprule\nMetric & Condition & SVCT & Mean gain & Folds better & $p$ (paired $t$) & $p$ (corrected) & $d_z$ \\\\\n\\midrule\n"
    + "\n".join(st_rows) + "\n\\bottomrule\n\\end{tabular}\n")
json.dump(js, open(DAT / "cv_stats.json", "w"), indent=1)

# ---------------------------------------------------------------- figure: per-camera CV
fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True)
for ax, col, yl, lim in [(axes[0], "cultivar_acc", "Cultivar accuracy", (0, 1)), (axes[1], "Fertilizer_R2", "Fertilizer $R^2$", (-1.0, 1))]:
    x = np.arange(len(CAMS)); w = 0.2
    for kk, (m, c, lab) in enumerate([(B, S1, "204-band model"), (ST, S2, "SVCT + wavelength stem"), (IN, S3, "SVCT + interpolation")]):
        mu = [pc.loc[(cm, m), (col, "mean")] for cm in CAMS]; sd = [pc.loc[(cm, m), (col, "std")] for cm in CAMS]
        ax.bar(x + (kk - 1.5) * w, mu, w * 0.92, yerr=sd, color=c, label=lab, edgecolor="white", linewidth=0.5,
               error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK2))
    ax.bar(x + 1.5 * w, [oracle.loc[cm, col] for cm in CAMS], w * 0.92, color="none", edgecolor=S4, hatch="////",
           linewidth=0.8, label="model trained per camera$^\\dagger$")
    ax.set_ylim(*lim); ax.set_ylabel(yl); ax.axhline(0, color=INK2, lw=0.6); ax.grid(axis="x", visible=False)
axes[0].axhline(0.25, color=INK2, lw=0.6, ls=":"); axes[0].text(6.55, 0.27, "chance", fontsize=6.5, color=INK2, ha="right")
axes[1].set_xticks(np.arange(len(CAMS))); axes[1].set_xticklabels([SHORT[c] for c in CAMS])
axes[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=7)
fig.savefig(FIG / "fig4_cv_per_camera.pdf"); plt.close(fig)

# ---------------------------------------------------------------- figure: accuracy vs number of bands (random unseen cameras)
rnd = cv[cv.camera.str.startswith("random_") & (cv.condition == "nominal")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
bs = {}
for ax, col, yl in [(axes[0], "cultivar_acc", "Cultivar accuracy"), (axes[1], "Fertilizer_R2", "Fertilizer $R^2$")]:
    for m, c, lab in [(ST, S2, "SVCT + stem"), (IN, S3, "SVCT + interpolation")]:
        d = rnd[rnd.method == m]
        jit = (0.18 if m == ST else -0.18)
        ax.scatter(d.n_bands + jit, d[col], s=7, color=c, alpha=0.35, linewidths=0)
        g = d.groupby("n_bands")[col].agg(["mean", "count"])
        ax.plot(g.index, g["mean"], color=c, lw=2, marker="o", ms=4, label=lab)
        bs[f"{m}|{col}"] = {int(i): [float(r["mean"]), int(r["count"])] for i, r in g.iterrows()}
    bl = pf[(pf.method == B) & (pf.condition == "nominal")][col].mean()
    ax.axhline(bl, color=S1, lw=1.2, ls="--", label="204-band model, mean over 7 real cameras")
    ax.set_xlabel("Number of bands of the unseen camera"); ax.set_ylabel(yl); ax.set_xticks(range(3, 13))
axes[1].set_ylim(-0.6, 1)
axes[0].legend(fontsize=6.6, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig5_bands.pdf"); plt.close(fig)
json.dump(bs, open(DAT / "bands_curve.json", "w"), indent=1)

# ---------------------------------------------------------------- figure: simulator agreement
dh = pd.read_csv(ROOT / "results/step04_simulator_check/deephs_fx10_vs_corning_simulated.csv")
dh = dh[(dh.camera == "micasense_rededge_mx") & (dh.scope == "all")].set_index("band")
es = pd.read_csv(ROOT / "results/step04_simulator_check/estrada_simulated_vs_real.csv")
es = es[es.scope == "all crops"].set_index("simulated_band")
bands = ["blue", "green", "red", "red_edge", "nir"]
fig, ax = plt.subplots(figsize=(7.2, 2.5))
x = np.arange(len(bands)); w = 0.36
a = [dh.loc[b, "pearson_r"] for b in bands]; e = [es.loc[b, "pearson_r"] for b in bands]
ax.bar(x - w / 2, a, w * 0.92, color=S1, label="Two real hyperspectral cameras (DeepHS: FX10 vs Corning), same simulated MicaSense band")
ax.bar(x + w / 2, e, w * 0.92, color=S2, label="Simulated vs real MicaSense image (Estrada, uncalibrated digital numbers)")
for i in range(len(bands)):
    ax.text(x[i] - w / 2, a[i] + 0.02, f"{a[i]:.2f}", ha="center", fontsize=6.5, color=INK2)
    ax.text(x[i] + w / 2, max(e[i], 0) + 0.02, f"{e[i]:.2f}", ha="center", fontsize=6.5, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(["Blue", "Green", "Red", "Red edge", "NIR"]); ax.set_ylim(0, 1.15)
ax.set_ylabel("Pearson $r$"); ax.grid(axis="x", visible=False); ax.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, 1.32))
fig.savefig(FIG / "fig8_sim_agreement.pdf"); plt.close(fig)
json.dump({"deephs": dict(zip(bands, a)), "estrada": dict(zip(bands, e))}, open(DAT / "sim_agreement.json", "w"), indent=1)

print(json.dumps({k_: {kk: round(v, 4) for kk, v in d_.items()} for k_, d_ in js.items()}, indent=0)[:2500])
print(pc.round(3).to_string())
print(json.dumps(bs)[:800])

# ---------------------------------------------------------------- main CV table (replaces make_tables' version)
pm = lambda s: f"{s.mean():.3f} $\\pm$ {s.std():.3f}".replace("-", "$-$").replace("$\\pm$ $-$", "$\\pm$ ")
full = cv[(cv.camera == "hyperspectral_204") & (cv.condition == "nominal")]
rows = []
for m, l in [(B, "204-band model (bands interpolated)"), (ST, "SVCT + wavelength stem"), (IN, "SVCT + interpolation")]:
    a = pf[(pf.method == m) & (pf.condition == "nominal")]; r = pf[(pf.method == m) & (pf.condition == "drift+radio")]
    f_ = full[full.method == m]
    rows.append(f"{l} & {pm(a.cultivar_acc)} & {pm(a.Fertilizer_R2)} & {pm(a.GrainWeight_R2)} & {pm(a.PhiPS2_R2)} & "
                f"{pm(r.cultivar_acc)} & {pm(r.Fertilizer_R2)} & {pm(f_.cultivar_acc)} & {pm(f_.Fertilizer_R2)} \\\\")
(TAB / "tab_cv.tex").write_text(
    "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n & \\multicolumn{4}{c}{Seven unseen cameras, ideal} & \\multicolumn{2}{c}{Drift + calibration error} & \\multicolumn{2}{c}{Original camera (204 bands)} \\\\\n"
    "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}\nMethod & Cultivar acc. & Fert.\\ $R^2$ & Grain $R^2$ & $\\Phi_{PSII}$ $R^2$ & Cultivar acc. & Fert.\\ $R^2$ & Cultivar acc. & Fert.\\ $R^2$ \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print(open(TAB / "tab_cv.tex").read())
