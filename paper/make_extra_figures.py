"""Figures extracted from the experiments for the manuscript:
- training curves (parsed from the executed Kaggle notebooks)
- reference model on the original camera: cultivar confusion matrix (counts from the Step 5 run) + trait scatter plots
- confusion matrices on real second cameras and a simulated phone camera (DeepHS, Estrada; out-of-fold predictions)
- workflow overview figure
python paper/make_extra_figures.py
"""
import json
import pathlib
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "paper/figures"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def epochs(nb_path, cell):
    nb = json.load(open(ROOT / nb_path))
    out = "".join("".join(o.get("text", "")) for o in nb["cells"][cell].get("outputs", []))
    rows = []
    for line in out.splitlines():
        m = re.match(r"\s*epoch\s+(\d+) train ([\d.]+) val ([\d.]+)(?: acc ([\d.]+) mse ([\d.]+))?", line)
        if m:
            rows.append([float(v) if v is not None else np.nan for v in m.groups()])
    return pd.DataFrame(rows, columns=["epoch", "train", "val", "acc", "mse"])


# ---------------------------------------------------------------- workflow overview
shutil.copy(ROOT / "submission/workflow.jpg", FIG / "fig1_workflow.jpg")

# ---------------------------------------------------------------- training curves
A = epochs("new_baseline_kaggle.ipynb", 2)
S = epochs("kaggle_runs/05c_step7_round3.ipynb", 2)
I = epochs("kaggle_runs/05c_step7_round3.ipynb", 3)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
ax[0].plot(A.epoch, A.train, color=S1, label="training"); ax[0].plot(A.epoch, A.val, color=S1, ls="--", label="validation")
best = int(A.val.idxmin()); ax[0].axvline(A.epoch[best], color=INK2, lw=0.7, ls=":")
ax[0].set_title("(a) 204-band model: loss", fontsize=8, loc="left")
for d, c, n in [(S, S2, "SVCT + stem"), (I, S3, "SVCT + interpolation")]:
    ax[1].plot(d.epoch, d.train, color=c, label=f"{n}, training"); ax[1].plot(d.epoch, d.val, color=c, ls="--", label=f"{n}, validation")
    ax[2].plot(d.epoch, d.acc, color=c, label=n)
ax[1].set_title("(b) SVCT: loss", fontsize=8, loc="left")
ax[2].set_title("(c) SVCT: validation cultivar accuracy", fontsize=8, loc="left"); ax[2].set_ylim(0, 1)
for a_ in ax:
    a_.set_xlabel("epoch")
ax[0].legend(fontsize=6.5)
from matplotlib.lines import Line2D
ax[1].legend(handles=[Line2D([], [], color=S2, label="SVCT + stem"), Line2D([], [], color=S3, label="SVCT + interp."),
                      Line2D([], [], color=INK2, label="training"), Line2D([], [], color=INK2, ls="--", label="validation")],
             fontsize=6, ncol=2, loc="upper right")
ax[1].set_ylim(0, 4)
ax[2].legend(fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig_training_curves.pdf"); plt.close(fig)
json.dump({"baseline_best_epoch": int(A.epoch[best]), "baseline_epochs": len(A), "stem_epochs": len(S), "interp_epochs": len(I)},
          open(ROOT / "paper/data/training_curves.json", "w"))

# ---------------------------------------------------------------- reference model (official split): confusion matrix + traits
CULT = ["Heerup", "Kvium", "Rembrandt", "Sheriff"]
CM = np.array([[190, 5, 19, 6], [11, 232, 25, 2], [15, 3, 104, 8], [6, 3, 44, 147]])  # Step 5 run A (820 test leaves)
assert CM.sum() == 820 and abs(np.trace(CM) / CM.sum() - 0.821) < 5e-4


def cm_plot(ax, cm, labels, title, norm=True):
    m = cm / cm.sum(1, keepdims=True) if norm else cm
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if norm else m.max())
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7,
                    color="white" if m[i, j] > 0.55 * (1 if norm else m.max()) else INK)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("predicted", fontsize=7.5); ax.set_ylabel("true", fontsize=7.5); ax.grid(False)
    acc = np.trace(cm) / cm.sum()
    ax.set_title(f"{title}\naccuracy {acc:.3f}", fontsize=7.5, loc="left")


fig, (a0, a1) = plt.subplots(1, 2, figsize=(5.6, 2.5), gridspec_kw={"width_ratios": [1, 1.1]})
cm_plot(a0, CM, CULT, "(a) Confusion matrix, 820 test leaves")
pc = np.diag(CM) / CM.sum(1)
a1.bar(range(4), pc, color=S1, width=0.6)
for i, v in enumerate(pc):
    a1.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, color=INK2)
a1.set_xticks(range(4)); a1.set_xticklabels(CULT, fontsize=7); a1.set_ylim(0, 1.05); a1.grid(axis="x", visible=False)
a1.set_title("(b) Recall per cultivar", fontsize=7.5, loc="left")
fig.tight_layout()
fig.savefig(FIG / "fig_reference_model.pdf"); plt.close(fig)

# ---------------------------------------------------------------- confusion matrices on other cameras
FRUITS = ["Kaki", "Mango", "Papaya"]
CROPS = ["Avocado", "Olive", "Vineyard"]
dp = ROOT / "results/step08_deephs/preds_seed0/deephs_e4_predictions.csv"
ep = ROOT / "results/step08_estrada/preds_seed0/estrada_e6_predictions.csv"
summary = {}
if dp.exists() and ep.exists():
    d = pd.read_csv(dp); e = pd.read_csv(ep)

    def cmat(df, t, p, k):
        m = np.zeros((k, k), int)
        for a_, b_ in zip(df[t], df[p]):
            m[a_, b_] += 1
        return m
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.2))
    spec = [(d, "REAL Corning (full)", "full", "fruit", FRUITS, "(a) FX10-trained plain model\non real Corning"),
            (d, "REAL Corning (full)", "svct", "fruit", FRUITS, "(b) FX10-trained SVCT\non real Corning"),
            (d, "REAL Corning (full)", "corning_oracle", "fruit", FRUITS, "(c) Corning-trained model\non real Corning"),
            (e, "sim_generic_rgb", "full", "crop", CROPS, "(d) Spectrometer-trained plain\nmodel on a phone camera"),
            (e, "sim_generic_rgb", "svct", "crop", CROPS, "(e) Spectrometer-trained SVCT\non a phone camera"),
            (e, "REAL_micasense", "svct", "crop", CROPS, "(f) Spectrometer-trained SVCT\non real MicaSense")]
    for a_, (df, test, model, task, labels, title) in zip(axes.ravel(), spec):
        s_ = df[(df.test == test) & (df.model == model)]
        m = cmat(s_, f"{task}_true", f"{task}_pred", len(labels))
        cm_plot(a_, m, labels, title)
        summary[title.replace("\n", " ")] = float(np.trace(m) / m.sum())
    fig.tight_layout(); fig.savefig(FIG / "fig_confusion_other_cameras.pdf"); plt.close(fig)
    json.dump(summary, open(ROOT / "paper/data/confusion_summary.json", "w"), indent=1)
print("done", summary)
