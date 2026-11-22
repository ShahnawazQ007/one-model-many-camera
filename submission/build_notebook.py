"""Builds the course submission notebook (Results). python submission/build_notebook.py <out.ipynb>"""
import sys
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# One Model, Any Camera: Benchmarking and Mitigating Spectral Configuration Shift in Hyperspectral Plant Phenotyping

**Advanced Computer Vision — Semester Research Project: Results**

| | |
|---|---|
| **Student** | Shahnawaz Qureshi |
| **Roll No.** | `ROLLNO` |
| **Program** | MS/PhD Computer Science, Sukkur IBA University |
| **Code & results** | https://github.com/ShahnawazQ007/one-model-many-camera |

**How to read this notebook.** All numbers are produced by the code cells below from the saved result files of the
experiments (trained on Kaggle GPUs), and one real-camera experiment is **re-trained live** inside the notebook (Section 5.8).
Set `RUN_FULL_TRAINING = True` in Section 4.4 to re-run the GPU training itself (instructions in Section 8).
""")

md(r"""
## 1. Project Title & Abstract

**Title (as approved):** *One Model, Any Camera: Benchmarking and Mitigating Spectral Configuration Shift in Hyperspectral Plant Phenotyping*

**Abstract.** Deep models for plant phenotyping are trained on one research-grade hyperspectral camera, but farmers and
labs use cheaper sensors with a few broad bands (phones, drone multispectral cameras, satellites). A model expecting 204
bands cannot use them, and retraining per camera needs new labelled data. We call this *spectral configuration shift*.
We propose **Stochastic Virtual Camera Training (SVCT)**: every training mini-batch is rendered through a random virtual
camera (3–12 bands, random centres/widths) with random calibration errors, so one model learns to accept any band
layout, fed either through a *wavelength-conditioned stem* or by *interpolating* the bands back to the training grid. On
HyperLeaf2024 (2,410 wheat leaves) with seven real camera profiles held out from training, a standard 204-band ResNet18
falls from 0.821 to 0.522 cultivar accuracy and gives negative R² for fertilizer; one SVCT model recovers 90% of the
cultivar gap and 84% of the fertilizer gap to camera-specific models. Over 5 plot-grouped cross-validation folds, SVCT
beats the baseline in every fold (cultivar 0.72 vs 0.38; fertilizer R² 0.53–0.55 vs −0.02; paired p ≤ 0.006). On a
real second hyperspectral camera (DeepHS fruit, FX10 → Corning) SVCT trained only on FX10 predicts sugar content as well
as a Corning-trained model (R² 0.794 vs 0.793). Limitations: lower accuracy on the original 204-band camera and a large
gap on uncalibrated real drone images. Contribution: a leakage-free benchmark, the SVCT training recipe, and real-camera
evidence. *(~220 words)*
""")

md(r"""
## 2. Implemented Methodology

### 2.1 Problem
A hyperspectral leaf image $x \in \mathbb{R}^{204\times H\times W}$ (400–1000 nm) is labelled once. A new camera $k$ has
$B_k$ bands with spectral responses $S_{k,b}(\lambda)$. We simulate it per pixel as $y = M_k x$, where each row of $M_k$
is the band's (Gaussian, centre/FWHM from data sheets) response, normalised to sum to 1. At test time the model gets an
**unseen** camera's bands and its nominal centres/widths, and **no labels or data** from that camera.

### 2.2 Workflow (implemented)
""")
code(r"""
# System workflow diagram (drawn here with matplotlib)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(13, 4.2)); ax.set_xlim(0, 100); ax.set_ylim(-3, 36); ax.axis('off')
def box(x, y, w, h, title, body, fc='#f3f2ee', ec='#52514e'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=ec, lw=1))
    ax.text(x + w/2, y + h - 2, title, ha='center', va='top', fontsize=10.5, weight='bold')
    ax.text(x + w/2, y + h - 7.5, body, ha='center', va='top', fontsize=9, color='#52514e', linespacing=1.4)
def arrow(x0, x1, y=19): ax.annotate('', (x1, y), (x0, y), arrowprops=dict(arrowstyle='-|>', color='#52514e', lw=1.2))
box(1, 6, 15, 26, 'Hyperspectral\ntraining data', '204 bands\n400–1000 nm\nlabelled once')
box(20.5, 6, 22, 26, 'Virtual camera\nper mini-batch', '3–12 bands, random\ncentres & widths;\nRGB-like / multispectral /\nrandom; 30% full 204;\n7 real cameras held out')
box(47, 6, 17, 26, 'Calibration\nerrors', 'gain 0.8–1.25\noffset ±0.02\nnoise 20–50 dB\n(p = 0.5)')
box(68.5, 19, 30, 13.5, '(a) wavelength-conditioned stem', 'filters generated from band\ncentre & width', fc='#e9f1fb', ec='#2a78d6')
box(68.5, 3.5, 30, 13.5, '(b) interpolate to 204 bands', 'plain 204-band ResNet18', fc='#fdeee7', ec='#eb6834')
arrow(16.5, 20); arrow(43, 46.5); arrow(64.5, 68, 26); arrow(64.5, 68, 10)
ax.text(83.5, -2.5, '→ ResNet18 (ImageNet) → cultivar (4 classes) + 4 trait regressions', ha='center', fontsize=9.5)
plt.show()
""")
md(r"""
### 2.3 Datasets and preprocessing
| Dataset | Role | Content | Split (no leakage) |
|---|---|---|---|
| **HyperLeaf2024** [1] | main benchmark | 2,410 wheat flag leaves, 204×48×352, Specim IQ; 4 cultivars × 3 fertilizer levels × 3 plots; targets cultivar, grain weight, g<sub>sw</sub>, Φ<sub>PSII</sub>, fertilizer | official plot split (+3 validation plots); 5-fold plot-grouped CV |
| **DeepHS Fruit v2** [2,3] | real 2nd camera | 110 fruits (kaki, mango, papaya), each recorded by **two real cameras**: Specim FX10 (224 bands) and Corning microHSI 410 (249 bands); fruit type, ripeness, sugar, firmness | fruit-grouped 5-fold × 3 seeds |
| **Estrada leaves** [4] | real drone camera | 319 leaves × 5 drying stages; ASD spectrometer + **real MicaSense RedEdge** images; crop, stage, chlorophyll, water (FMC) | leaf-grouped 5-fold × 3 seeds |

Preprocessing: leaf mask; per-band standardisation with training statistics. For any camera matrix $M$ the band statistics
follow from the 204-band mean $\mu$ and covariance $\Sigma$: $\mu_M = M\mu$, $\sigma^2_M=\mathrm{diag}(M\Sigma M^\top)$ — no data
from the new camera is needed. Augmentation: flips, small shifts, per-band gain and noise. Input upscaled 2×.

### 2.4 Proposed method: Stochastic Virtual Camera Training (SVCT)
* **Virtual camera sampler.** p=0.3: full 204 bands. Else one of three families: *RGB-like* (3 wide visible bands, +NIR
  with p=0.3; weight 0.45), *multispectral* (4–5 bands from blue/green/red/red-edge/NIR slots; 0.35), *random* (3–12
  bands, FWHM 10–100 nm; 0.2). **Held-out rule:** a virtual camera within 15 nm of any of the 7 test cameras is rejected.
* **Calibration errors** (p=0.5 per sample): per-band gain 0.8–1.25, offset ±0.02, Gaussian noise at SNR 20–50 dB.
* **(a) Wavelength-conditioned stem:** the first ResNet18 convolution is generated per band:
  $W_b = \tfrac{3}{B}\,(W^{RGB}(\lambda_b) + \mathrm{rms}\cdot g_\theta(\lambda_b, w_b))$ — the ImageNet RGB filters interpolated at the band
  centre plus a Fourier-feature MLP correction (zero-initialised).
* **(b) Interpolation:** bands are linearly interpolated back to the 204 wavelengths (using nominal centres) and fed to a
  plain 204-band ResNet18.
* **Loss:** cross-entropy (cultivar) + MSE on standardised regression targets.

### 2.5 Training strategy and hyper-parameters
AdamW, lr 3e-4, weight decay 0.05, cosine schedule, batch 32, mixed precision, ImageNet-pretrained ResNet18 (timm), 2×
input. Baseline: ≤50 epochs (early stopping, patience 12, selection on validation loss). SVCT: ≤150 epochs (patience 50),
checkpoint chosen by validation accuracy − 0.25·MSE averaged over the full camera and 5 fixed virtual validation cameras
(never the test cameras). Hardware: Kaggle, 2× NVIDIA T4.

### 2.6 Deviations from the proposal (and why)
| Proposal | Implemented | Reason |
|---|---|---|
| Stem with FiLM + attention pooling over bands | Hyper-network stem that generates the first-layer filters from band centre/width | keeps ImageNet weights exactly usable for RGB; simpler, fewer parameters |
| Consistency loss between two camera views | **Removed** | lowered cultivar accuracy in two rounds (Section 5.5) |
| — | Added interpolation variant (b) | tests whether the training distribution alone is enough — it is |
| WHU-Hi UAV replication | Replaced by **real second-camera** tests (DeepHS FX10→Corning, Estrada ASD→MicaSense) | real cameras answer the "simulation only" criticism better than another simulated scene |
| CARL / Hyve / DANN baselines, integrated gradients | **Not done** | GPU budget (Kaggle 30 h/week) spent on 5-fold CV and real-camera tests; listed as future work |
| 3 seeds × repeated CV | 5-fold CV × 1 seed (HyperLeaf); 5-fold × 3 seeds (DeepHS, Estrada) | compute budget |
""")

md(r"""
## 3. Experimental Setup
### 3.1 Environment (printed)
""")
code(r"""
import os, sys, platform, pathlib, subprocess, json, re, io, random, time
import numpy as np, pandas as pd, torch, matplotlib, scipy
# repository with code + saved results (cloned if this notebook is opened elsewhere)
ROOT = pathlib.Path.cwd()
while not (ROOT / 'anycam').exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
if not (ROOT / 'anycam').exists():
    subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/ShahnawazQ007/one-model-many-camera.git', 'anycam_repo'], check=True)
    ROOT = pathlib.Path('anycam_repo').resolve()
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
import timm
print('Python    ', platform.python_version(), '|', platform.platform())
print('PyTorch   ', torch.__version__, '| timm', timm.__version__, '| numpy', np.__version__, '| pandas', pd.__version__,
      '| scipy', scipy.__version__, '| matplotlib', matplotlib.__version__)
print('CUDA GPU  ', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none in this session (CPU)')
print('CPU cores ', os.cpu_count())
print('Repo      ', ROOT, '| commit', subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip())
print('Training of the image models was done on Kaggle: 2x NVIDIA Tesla T4 (see kaggle_runs/*.ipynb, which print "GPU: Tesla T4").')
""")
md(r"""
### 3.2 Splits and evaluation protocol
* **HyperLeaf2024:** official split — training and test **plots are disjoint**; 3 training plots for validation.
  Step 9: **5-fold cross-validation grouped by plot**, stratified by cultivar.
* **Held-out cameras** (never used in training): phone RGB, RGB+NIR, DJI P4 Multispectral, MicaSense RedEdge-MX,
  MicaSense without red edge (control), Parrot Sequoia, Sentinel-2A (10 VNIR bands).
* **Test conditions per camera:** *ideal* (nominal responses); *drift* (centres ±10 nm, widths ±25%, model told the
  nominal values; 3 draws); *radiometric* (gain/offset/noise); *drift+radio*. Also 20 random unseen virtual cameras.
* **Metrics:** accuracy and macro-F1 (cultivar), R² and RMSE (regressions), parameters and CPU latency.
  **Gap closed** = (SVCT − baseline)/(camera-specific model − baseline).
""")
code(r"""
from anycam.cameras import load_camera
CAMS = ['generic_rgb','generic_rgb_nir','dji_p4_multispectral','micasense_rededge_mx','micasense_no_red_edge','parrot_sequoia','sentinel2a_vnir']
SHORT = {'generic_rgb':'Phone RGB','generic_rgb_nir':'RGB+NIR','dji_p4_multispectral':'DJI P4M','micasense_rededge_mx':'MicaSense',
         'micasense_no_red_edge':'MicaSense no RE','parrot_sequoia':'Sequoia','sentinel2a_vnir':'Sentinel-2'}
pd.DataFrame([{'camera': SHORT[c], 'type': load_camera(c).type, 'bands': len(load_camera(c)),
               'centre/FWHM (nm)': ', '.join(f'{b.center:g}/{b.fwhm:g}' for b in load_camera(c).bands)} for c in CAMS])
""")
md(r"""
### 3.3 Baselines
| Model | Configuration | Needs data from the new camera? |
|---|---|---|
| **204-band model** (main baseline) | ResNet18, first conv widened to 204 bands, 2× input, strong augmentation; a new camera's bands are interpolated back to 204 | no |
| **One model per camera** (upper reference, "oracle") | same ResNet18 trained on each camera's simulated bands with the same labels | **yes** (labels for each camera) |
| ResNet18 plain / ConvNeXt-T | Step 5 alternatives on the original camera | — |
| Point-spectrum MLP (DeepHS/Estrada) | 2×256 MLP on the training sensor; references trained on the target camera's labelled data | no / yes |
""")

md("## 4. Implementation\n### 4.1 Data loading and camera simulation")
code(r"""
import inspect
from anycam.simulate import srf_matrix
from anycam.data import hyperleaf
print(inspect.getsource(srf_matrix))
print([n for n in dir(hyperleaf) if not n.startswith('_')])
""")
code(r"""
# Camera simulation on a REAL spectrum (DeepHS kaki, Specim FX10): 224 bands -> 5 MicaSense bands
from anycam.data import deephs
sp = pd.read_csv('results/step04_simulator_check/deephs_mean_spectra.csv')
row = sp[sp.camera == 'VIS'].iloc[0]; x = np.array(row.spectrum.split(), float)
_, WLS0 = deephs.load_labels('data/raw/deephs_fruit/labels'); WL_FX = np.asarray(WLS0['VIS'])
cam = load_camera('micasense_rededge_mx'); M = srf_matrix(WL_FX, cam)
y = M @ x
plt.figure(figsize=(9, 3)); plt.plot(WL_FX, x, color='#52514e', label=f'FX10 spectrum ({len(x)} bands)')
for b, v in zip(cam.bands, y): plt.plot([b.center - b.fwhm/2, b.center + b.fwhm/2], [v, v], color='#2a78d6', lw=4)
plt.plot([], [], color='#2a78d6', lw=4, label='simulated MicaSense bands'); plt.xlabel('wavelength (nm)'); plt.ylabel('reflectance')
plt.legend(frameon=False); plt.title(f'{row.fruit_id} ({row.fruit})'); plt.show()
print('M shape', M.shape, '| rows sum to', M.sum(1).round(3))
""")
md("### 4.2 Proposed method: virtual camera sampler and wavelength-conditioned stem (model definition)")
code(r"""
from anycam import svct
print(inspect.getsource(svct.sample_structured_camera))
print(inspect.getsource(svct.WavelengthStem))
print(inspect.getsource(svct.SVCTNet))
""")
code(r"""
# Sample a few virtual training cameras (seeded) - none is close to the 7 held-out cameras
HELD = [load_camera(c) for c in CAMS]
rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(4, 1, figsize=(9, 4), sharex=True)
lam = np.linspace(400, 1000, 601)
for ax in axes:
    vc = svct.sample_structured_camera(rng, held_out=HELD, weights=(0.45, 0.35, 0.2))
    for b in vc.bands:
        g = np.exp(-4 * np.log(2) * ((lam - b.center) / b.fwhm) ** 2); ax.fill_between(lam, 0, g, alpha=.4, color='#eb6834')
    ax.set_yticks([]); ax.text(1.01, .4, f'{len(vc)} bands', transform=ax.transAxes)
axes[-1].set_xlabel('wavelength (nm)'); axes[0].set_title('Random virtual training cameras'); plt.show()
""")
code(r"""
# Instantiate both models (random init here; training used ImageNet weights) - parameters and CPU latency
from anycam.models import MultiTaskNet, n_params
torch.set_num_threads(4)
base = MultiTaskNet(204, pretrained=False, upscale=2.0).eval()
stem = svct.SVCTNet(pretrained=False, upscale=2.0).eval()
x204 = torch.randn(1, 204, 48, 352); x5 = torch.randn(1, 5, 48, 352)
ms = load_camera('micasense_rededge_mx'); c, w = svct.camera_tensors(ms, 'cpu')
def latency(f, n=10):
    with torch.no_grad():
        f(); t = time.perf_counter()
        for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1000
rows = [dict(model='204-band ResNet18 (baseline, also SVCT-interp)', params_M=n_params(base)/1e6, input='204 bands', cpu_ms=latency(lambda: base(x204))),
        dict(model='SVCT wavelength-stem ResNet18', params_M=n_params(stem)/1e6, input='5 MicaSense bands', cpu_ms=latency(lambda: stem(x5, c, w))),
        dict(model='SVCT wavelength-stem ResNet18', params_M=n_params(stem)/1e6, input='204 bands', cpu_ms=latency(lambda: stem(x204, *svct.camera_tensors(svct.full_camera(np.linspace(400,1000,204)), 'cpu'))))]
with torch.no_grad():
    o = stem(x5, c, w); print('stem output shapes:', [t.shape for t in o])
pd.DataFrame(rows).round(2)
""")
md(r"""
### 4.3 Training loop
The training loops are in `experiments/train_baseline.py` and `experiments/train_svct.py`. The core of one SVCT
training step is shown below; the full file is printed for reference.
""")
code(r"""
src = open('experiments/train_svct.py').read()
start = src.index('for ep in range'); print(src[start:start + 2600])
""")
md("### 4.4 Training calls with visible hyper-parameters (GPU; skipped by default)")
code(r"""
RUN_FULL_TRAINING = False     # True = re-train everything (needs HyperLeaf2024 + a GPU; ~10 GPU-hours per CV fold set)
DATA = '/kaggle/input/competitions/HyperLeaf2024'
BASELINE = dict(upscale=2, aug='strong', epochs=50, patience=12, lr=3e-4, wd=0.05, batch=32, backbone='resnet18', seed=0)
SVCT_HP = dict(stem='hyper|interp', views=1, p_full=0.3, radio=0.5, sampler='mixed', family_weights='0.45,0.35,0.2',
               select='acc', epochs=150, patience=50, lr=3e-4, wd=0.05, batch=32, seed=0)
cmds = [f"python experiments/train_baseline.py --data {DATA} --split official --upscale 2 --aug strong --out runs/A_resnet18_up2_strong",
        f"python experiments/eval_cameras.py --data {DATA} --run runs/A_resnet18_up2_strong --out runs/step6",
        f"python experiments/train_svct.py --data {DATA} --stem hyper --views 1 --p-full 0.3 --radio 0.5 --sampler mixed --family-weights 0.45,0.35,0.2 --select acc --epochs 150 --patience 50 --out runs/svct_final",
        f"python experiments/train_svct.py --data {DATA} --stem interp --views 1 --p-full 0.3 --radio 0.5 --sampler mixed --family-weights 0.45,0.35,0.2 --select acc --epochs 150 --patience 50 --out runs/svct_final_interp",
        f"python scripts/run_cv.py --data {DATA} --folds 0 1 2 3 4 --out runs/cv"]
print('Baseline:', BASELINE); print('SVCT:', SVCT_HP); print(*cmds, sep='\n')
if RUN_FULL_TRAINING:
    for c_ in cmds: subprocess.run(c_, shell=True, check=True)
""")
md("### 4.5 Inference / evaluation code")
code(r"""
from anycam import camera_tf
print(inspect.getsource(camera_tf.back_to_full_matrix))
ev = open('experiments/eval_cameras.py').read(); print(ev[ev.index('def '):ev.index('def ') + 1800])
""")

md(r"""
## 5. Results
### 5.1 Baseline on the original camera (Step 5, official split)
""")
code(r"""
b = pd.read_csv('results/step05_baseline/comparison_official.csv')
b[['run','cultivar_acc','cultivar_F1','GrainWeight_R2','Gsw_R2','PhiPS2_R2','Fertilizer_R2','best_epoch']].round(3)
""")
code(r"""
# Training / validation curves, parsed from the saved Kaggle run logs
def epochs_from(nb_path, cell):
    nb = json.load(open(nb_path)); out = ''.join(''.join(o.get('text', '')) for o in nb['cells'][cell].get('outputs', []))
    rows = [re.findall(r'[-\d.]+', l) for l in out.splitlines() if re.match(r'\s*epoch', l)]
    return pd.DataFrame([[float(v) for v in r[:5]] for r in rows])
A = epochs_from('new_baseline_kaggle.ipynb', 2)
S = epochs_from('kaggle_runs/05c_step7_round3.ipynb', 2); I = epochs_from('kaggle_runs/05c_step7_round3.ipynb', 3)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
ax[0].plot(A[0], A[1], label='train'); ax[0].plot(A[0], A[2], label='validation'); ax[0].set_title('204-band baseline: loss')
for d, n, col in [(S, 'SVCT stem', '#2a78d6'), (I, 'SVCT interp', '#eb6834')]:
    ax[1].plot(d[0], d[1], color=col, label=f'{n} train'); ax[1].plot(d[0], d[2], color=col, ls='--', label=f'{n} validation')
    ax[2].plot(d[0], d[3], color=col, label=n)
ax[1].set_title('SVCT: loss (validation = full + 5 virtual cameras)'); ax[2].set_title('SVCT: validation cultivar accuracy')
for a in ax: a.set_xlabel('epoch'); a.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
""")
code(r"""
# Confusion matrix and per-trait plots of the baseline on the original camera (figure saved by the training run)
from IPython.display import Image, display
display(Image('results/step05_baseline/A_resnet18_up2_strong_figures.png', width=1100))
""")
md("### 5.2 The camera gap (Step 6): baseline on the 7 held-out cameras vs. one model per camera")
code(r"""
COLS = ['cultivar_acc', 'Fertilizer_R2', 'GrainWeight_R2', 'PhiPS2_R2']
s6 = pd.read_csv('results/step06_camera_test/camera_eval.csv')
s7s = pd.read_csv('results/step07_svct_round3/svct_final_camera_eval.txt', sep=r'\s+')
s7i = pd.read_csv('results/step07_svct_round3/svct_final_interp_camera_eval.txt', sep=r'\s+')
orc = s6[s6.condition == 'trained_on_this_camera'].set_index('camera')[COLS].copy()
for f in sorted(pathlib.Path('results/step07_svct_round2').glob('oracle_*_metrics.json')):
    m = json.load(open(f)); orc.loc[m['camera']] = [m['cultivar']['accuracy'], m['Fertilizer']['R2'], m['GrainWeight']['R2'], m['PhiPS2']['R2']]
rows = []
for name, df in [('204-band baseline', s6), ('SVCT stem', s7s), ('SVCT interp', s7i)]:
    for cond in ['nominal', 'drift', 'radiometric', 'drift+radio']:
        for cam_ in CAMS:
            r = df[(df.camera == cam_) & (df.condition == cond)]
            rows.append(dict(method=name, condition=cond, camera=cam_, **r.iloc[0][COLS].to_dict()))
for cam_ in CAMS: rows.append(dict(method='one model per camera', condition='nominal', camera=cam_, **orc.loc[cam_].to_dict()))
R = pd.DataFrame(rows)
nom = R[R.condition == 'nominal']
print('Cultivar accuracy, ideal cameras'); display(nom.pivot(index='camera', columns='method', values='cultivar_acc').rename(index=SHORT).round(3))
print('Fertilizer R2, ideal cameras'); display(nom.pivot(index='camera', columns='method', values='Fertilizer_R2').rename(index=SHORT).round(3))
""")
md("### 5.3 Comparison against baselines: one SVCT model on all 7 unseen cameras (Step 7, official split)")
code(r"""
T = R.groupby(['method', 'condition'])[COLS].mean().round(3)
display(T)
m = nom.groupby('method')[COLS].mean()
gap = ((m.loc[['SVCT stem', 'SVCT interp']] - m.loc['204-band baseline']) / (m.loc['one model per camera'] - m.loc['204-band baseline']) * 100).round(0)
print('Gap closed to the camera-specific models (%):'); display(gap)
full = pd.concat([d[(d.camera == 'hyperspectral_204') & (d.condition == 'nominal')].assign(method=n) for n, d in [('SVCT stem', s7s), ('SVCT interp', s7i)]])
print('On the full 204 bands (original camera):'); display(full[['method'] + COLS].round(3))
print('204-band baseline on 204 bands: cultivar 0.821, fertilizer 0.759 (Section 5.1)')
""")
code(r"""
CL = {'204-band baseline': '#2a78d6', 'SVCT stem': '#eb6834', 'SVCT interp': '#1baf7a', 'one model per camera': '#eda100'}
fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
for ax, col, lim in [(axes[0], 'cultivar_acc', (0, 1)), (axes[1], 'Fertilizer_R2', (-1.5, 1))]:
    for k, mth in enumerate(CL):
        v = [nom[(nom.camera == c_) & (nom.method == mth)][col].iloc[0] for c_ in CAMS]
        ax.bar(np.arange(7) + (k - 1.5) * .2, v, .18, color=CL[mth], label=mth, hatch='///' if 'per camera' in mth else None, edgecolor='white')
    ax.axhline(0, color='k', lw=.6); ax.set_ylim(*lim); ax.set_ylabel(col)
axes[0].axhline(.25, ls=':', color='gray'); axes[0].legend(ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.22))
axes[1].set_xticks(range(7)); axes[1].set_xticklabels([SHORT[c_] for c_ in CAMS]); plt.show()
""")
md("### 5.4 Robustness: drift and calibration errors, and random unseen cameras")
code(r"""
rob = R[R.method != 'one model per camera'].groupby(['method', 'condition'])[['cultivar_acc', 'Fertilizer_R2']].mean().unstack('condition')
display(rob.round(3))
# 20 random unseen virtual cameras: official split (summary printed by the Kaggle run) ...
txt = open('results/step07_svct_round3/summary.txt').read()
print(txt[txt.index('Random unseen'):txt.index('saved runs')])
""")
md(r"""
### 5.5 Ablation study (development rounds; each isolates one design choice)
Same split, same 7 held-out cameras (ideal), mean over cameras. Round 1: uniform random sampler, two camera views
with a symmetric consistency loss. Round 2: structured sampler, teacher-distillation consistency. Round 3 (final): no
consistency loss, 30% full-band batches, phone-weighted sampler, 150 epochs.
""")
code(r"""
def mean7(path):
    d = pd.read_csv(path, sep=r'\s+' if path.endswith('.txt') else ',')
    n_ = d[(d.condition == 'nominal') & d.camera.isin(CAMS)][COLS].mean()
    f_ = d[(d.condition == 'nominal') & (d.camera == 'hyperspectral_204')][['cultivar_acc', 'Fertilizer_R2']].iloc[0]
    return {**n_.to_dict(), 'cultivar_on_204': f_.cultivar_acc, 'fert_on_204': f_.Fertilizer_R2}
AB = [('R1', 'stem + 2 views + symmetric consistency', 'results/step07_svct_round1/svct_main_camera_eval.csv'),
      ('R1', 'stem, consistency removed', 'results/step07_svct_round1/svct_nocons_camera_eval.csv'),
      ('R1', 'interp + consistency', 'results/step07_svct_round1/svct_interp_camera_eval.csv'),
      ('R2', 'stem + teacher distillation, structured sampler', 'results/step07_svct_round2/svct_r2_camera_eval.csv'),
      ('R2', 'stem, structured sampler, no consistency', 'results/step07_svct_round2/svct_r2_nocons_camera_eval.csv'),
      ('R2', 'interp + teacher distillation', 'results/step07_svct_round2/svct_r2_interp_camera_eval.csv'),
      ('R3', 'FINAL stem (no consistency, p_full 0.3, 150 ep)', 'results/step07_svct_round3/svct_final_camera_eval.txt'),
      ('R3', 'FINAL interp', 'results/step07_svct_round3/svct_final_interp_camera_eval.txt')]
abl = pd.DataFrame([dict(round=r_, variant=v, **mean7(p)) for r_, v, p in AB])
abl.loc[len(abl)] = dict(round='-', variant='204-band baseline (no SVCT)', **{k: m.loc['204-band baseline', k] for k in COLS}, cultivar_on_204=0.821, fert_on_204=0.759)
abl.round(3)
""")
md(r"""
**Reading the ablation.** (i) *SVCT itself* is the main effect: baseline 0.522 → 0.67–0.73 cultivar and −0.36 → 0.47–0.58
fertilizer R². (ii) The *consistency loss hurts*: removing it raises cultivar accuracy 0.502 → 0.639 (R1) and 0.551 → 0.664
(R2). (iii) *Structured sampler + more full-band batches + longer training* (R2→R3) improves regression (fertilizer
0.527 → 0.582). (iv) *Stem vs interpolation*: interpolation is better for cultivar, the stem for regression on this split —
but not significantly different over 5 folds (5.6).
""")
md("### 5.6 Five-fold plot-grouped cross-validation (Step 9) with paired significance tests")
code(r"""
def cv_from_notebook(path):
    nb = json.load(open(path))
    txt = ''.join(''.join(o.get('text', '')) for c_ in nb['cells'] if c_['cell_type'] == 'code' for o in c_.get('outputs', []))
    lines = txt.split('=== CV_ALL_CAMERAS_CSV ===')[1].strip().splitlines()
    keep = [lines[0]] + [l for l in lines[1:] if l.count(',') == lines[0].count(',')]
    return pd.read_csv(io.StringIO('\n'.join(keep)))
cv = pd.concat([cv_from_notebook('kaggle_runs/06a_step9_cv.ipynb'), cv_from_notebook('kaggle_runs/06b_step9_cv.ipynb')])
cvn = cv[cv.camera.isin(CAMS)]
pf = cvn.groupby(['method', 'condition', 'fold'])[COLS].mean().reset_index()
summ = pf.groupby(['method', 'condition'])[COLS].agg(lambda v: f'{v.mean():.3f} ± {v.std():.3f}')
rnd = cv[cv.camera.str.startswith('random_') & (cv.condition == 'nominal')].groupby(['method', 'fold'])[['cultivar_acc', 'Fertilizer_R2']].mean().groupby('method').mean().round(3)
print('Mean ± s.d. over 5 folds (mean over the 7 held-out cameras):'); display(summ)
P = pf[pf.condition == 'nominal'].pivot(index='fold', columns='method', values=COLS)
display(P[['cultivar_acc', 'Fertilizer_R2']].round(3))
print('20 random unseen virtual cameras per fold (SVCT runs), mean over 5 folds:'); display(rnd)
from scipy import stats
tests = []
for col in COLS:
    for mth in ['SVCT (wavelength stem)', 'SVCT (interp)']:
        d = P[(col, mth)] - P[(col, '204-band baseline')]
        tests.append(dict(metric=col, comparison=f'{mth} vs baseline', mean_gain=d.mean(), folds_better=f'{(d > 0).sum()}/5',
                          paired_t_p=stats.ttest_rel(P[(col, mth)], P[(col, '204-band baseline')]).pvalue))
    tests.append(dict(metric=col, comparison='stem vs interp', mean_gain=(P[(col, 'SVCT (wavelength stem)')] - P[(col, 'SVCT (interp)')]).mean(),
                      folds_better='', paired_t_p=stats.ttest_rel(P[(col, 'SVCT (wavelength stem)')], P[(col, 'SVCT (interp)')]).pvalue))
pd.DataFrame(tests).round(4)
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
cl = {'204-band baseline': '#2a78d6', 'SVCT (wavelength stem)': '#eb6834', 'SVCT (interp)': '#1baf7a'}
for ax, col in zip(axes, ['cultivar_acc', 'Fertilizer_R2']):
    for mth, c_ in cl.items(): ax.plot(P.index, P[(col, mth)], 'o-', color=c_, label=mth)
    ax.set_xticks(P.index); ax.set_xlabel('fold'); ax.set_title(col + ' (mean over 7 cameras)'); ax.axhline(0, color='k', lw=.5)
axes[0].legend(frameon=False, fontsize=8); plt.show()
""")
md("### 5.7 Real second cameras (Step 8): saved 5-fold × 3-seed results")
code(r"""
d4 = pd.read_csv('results/step08_deephs/deephs_e4_all_folds.csv')
DC = ['fruit_acc', 'ripeness_acc', 'sugar_R2', 'log_firmness_R2']
key = d4[d4.test.isin(['FX10 (same camera)', 'REAL Corning (full)'])]
print('DeepHS fruit: trained on Specim FX10 only; tested on unseen fruits (15 folds, mean ± s.d.)')
display(key.groupby(['test', 'model'])[DC].agg(lambda v: f'{v.mean():.3f} ± {v.std():.3f}'))
sim = d4[d4.test.str.startswith('REAL Corning -> ')].groupby('model')[DC].mean().round(3)
print('Real Corning recordings reduced to the 7 camera profiles (mean):'); display(sim)
e6 = pd.read_csv('results/step08_estrada/estrada_e6_all_folds.csv')
EC = ['crop_acc', 'stage_acc', 'chlorophyll_R2', 'water_FMC_R2']
print('Estrada leaves: trained on ASD spectrometer; tested on unseen leaves (15 folds)')
display(e6[e6.test.isin(['full_spectrum', 'REAL_micasense'])].groupby(['test', 'model'])[EC].agg(lambda v: f'{v.mean():.3f} ± {v.std():.3f}'))
print('Simulated cameras (mean over the 7 profiles):'); display(e6[e6.test.str.startswith('sim_')].groupby('model')[EC].mean().round(3))
cal = e6[e6.model == 'calibration'][[f'band{i}' for i in range(1, 6)]].mean().round(3)
print('Agreement (R2) between REAL and simulated MicaSense bands after empirical-line calibration:', dict(zip(['blue','green','red','NIR','red edge'], cal.values)))
""")
md(r"""
### 5.8 Live re-training in this notebook: FX10 → real Corning camera (one fold, CPU)
This cell **trains three models from scratch here** (fold 0, seed 0 of the fruit-grouped split; same code as
`experiments/deephs_e4.py`): a plain MLP on FX10, SVCT on FX10, and a model trained on labelled Corning data. All are
tested on the **real Corning recordings** of unseen fruits. (Labels: `python scripts/get_deephs_labels.py`.)
""")
code(r"""
from anycam.spectral1d import MLP, Spectral1D, cam_tensors, evaluate, fit, grid_camera, svct_camera
from anycam.data.group_splits import grouped_cv
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
torch.manual_seed(SEED); torch.set_num_threads(4)
lab, WLS = deephs.load_labels('data/raw/deephs_fruit/labels')
sp['vec'] = sp.spectrum.map(lambda s: np.array(s.split(), float))
df = sp.drop(columns='spectrum').merge(lab[['data_file', 'ripeness_idx', 'sugar', 'firmness']], on='data_file')
fx = df[df.camera == 'VIS'].set_index(['fruit_id', 'side']); co = df[df.camera == 'VIS_COR'].set_index(['fruit_id', 'side'])
pairs = fx.join(co[['vec']], rsuffix='_co', how='inner').reset_index()
XF, XC = np.stack(pairs.vec), np.stack(pairs.vec_co); FR = list(deephs.FRUITS)
YF = pairs.fruit.map({f: i for i, f in enumerate(FR)}).to_numpy(); YR = pairs.ripeness_idx.to_numpy()
REG = np.stack([pairs.sugar.to_numpy(float), np.log1p(pairs.firmness.to_numpy(float))], 1)
WL_FX, WL_CO = WLS['VIS'], WLS['VIS_COR']; CORNING = grid_camera(WL_CO, 'corning')
spl = grouped_cv(pairs.assign(r=pairs.ripeness_idx), 'fruit_id', 'r', n_folds=5, seeds=(0,))[0]
tr, te = np.array(spl['train'] + spl['val']), np.array(spl['test'])
print(f'{len(pairs)} paired recordings | train {len(tr)} / test {len(te)} recordings | test fruits never seen in training')
S1 = Spectral1D(WL_FX, XF[tr]); Sc = Spectral1D(WL_CO, XC[tr])
rmean, rstd = REG[tr].mean(0), REG[tr].std(0)
yc = [torch.tensor(YF), torch.tensor(YR)]; yr = torch.tensor((REG - rmean) / rstd, dtype=torch.float32)
Xf, Xc = torch.tensor(XF, dtype=torch.float32), torch.tensor(XC, dtype=torch.float32)
gen = torch.Generator().manual_seed(SEED); crng = np.random.default_rng(SEED); HELDC = [load_camera(c_) for c_ in CAMS]
def batches(feat):
    return lambda b: (*feat(tr[b]), [c_[tr[b]] for c_ in yc], yr[tr[b]])
full_in = S1.model_input(Xf, S1.full, 'interp'); co_in = Sc.model_input(Xc, Sc.full, 'interp')
def svct_feat(r_):
    cam_ = svct_camera(crng, S1.full, HELDC)
    return S1.model_input(S1.bands(Xf[r_], cam_, radio=0.5, gen=gen), cam_, 'interp'), ()
t0 = time.time(); EP = 200
models = {'plain MLP (FX10 only)': fit(MLP(len(WL_FX), [3, 3, 2]), batches(lambda r_: (full_in[r_], ())), len(tr), EP, SEED, 2),
          'SVCT (FX10 only)': fit(MLP(len(WL_FX), [3, 3, 2]), batches(svct_feat), len(tr), EP, SEED, 2),
          'trained on Corning labels': fit(MLP(len(WL_CO), [3, 3, 2]), batches(lambda r_: (co_in[r_], ())), len(tr), EP, SEED, 2)}
print(f'trained 3 models x {EP} epochs in {time.time() - t0:.0f}s')
test_in = {'plain MLP (FX10 only)': S1.model_input(Xc[te], CORNING, 'interp'), 'SVCT (FX10 only)': S1.model_input(Xc[te], CORNING, 'interp'),
           'trained on Corning labels': co_in[te]}
res, preds = [], {}
with torch.no_grad():
    for n_, mdl in models.items():
        out = mdl(test_in[n_]); preds[n_] = out[0].argmax(1).numpy()
        res.append(dict(model=n_, **evaluate(out, [YF[te], YR[te]], REG[te], rmean, rstd, ['fruit', 'ripeness'], ['sugar', 'log_firmness'])))
display(pd.DataFrame(res).set_index('model').round(3))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (n_, p_) in zip(axes, preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(YF[te], p_, labels=[0, 1, 2]), display_labels=FR).plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'{n_}\non REAL Corning', fontsize=9)
plt.tight_layout(); plt.show()
""")
md(r"""
*One fold only; the 15-fold numbers in 5.7 are the reported results. Small differences to 5.7 are expected (single fold).*
""")

md(r"""
## 6. Analysis & Discussion
**Why SVCT works.** The 204-band model has only ever seen one exact band layout; interpolated phone or drone bands are
far outside that distribution, so it fails (phone ≈ chance; negative R² for the physiological traits). Yet camera-specific
models trained on those few bands do well — the information is in the bands. SVCT exposes the network to thousands of
band layouts and calibration errors during training (domain randomisation [9]), so a new camera is just another sample
from a familiar distribution. The ablation shows that **the training distribution, not the architecture, carries the
effect**: the plain interpolation variant is as good as the wavelength-conditioned stem over 5 folds (p > 0.2).

**Strengths.** One model for 7 unseen cameras, no data from them; robust to band drift and calibration errors (only
−0.03 accuracy); significant in every CV fold; on a *real* second camera, sugar prediction equals a camera-specific model.

**Weaknesses and failure cases.**
* **Cost on the original camera:** on the full 204 bands SVCT is below the specialised model (CV: 0.749/0.674 vs 0.765
  cultivar; fertilizer much lower). Practical solution: keep the specialised model for the hyperspectral camera.
* **Real drone camera (Estrada):** SVCT improves on the plain model but stays far below a model trained on the drone's own
  labels; even a model trained on *simulated* MicaSense bands fails (crop 0.593) because the released images are
  uncalibrated (real-vs-simulated band R² 0.01–0.61). Radiometric calibration is a precondition.
* **Hardest traits:** stomatal conductance is unpredictable even on the original camera; fruit ripeness ≈ 0.58 for all
  models including the Corning-trained one (a label limit, not a camera limit).
* **Consistency losses hurt** cultivar accuracy (Section 5.5) — a negative result we report.
* Stem variant is less stable across folds for regression on the full camera.

**Limitations.** HyperLeaf cameras are simulated (Gaussian responses; phone profile approximate); one field and season;
HyperLeaf CV uses one seed per fold and camera-specific models only on the official split; CARL/Hyve not compared.

**Was the research gap addressed?** Yes for the main gap: we *quantified* the degradation of hyperspectral plant models on
realistic affordable cameras with leakage-free evaluation, showed that physiological traits collapse more than cultivar
(negative R² vs. above-chance accuracy), and provided a lightweight method that lets a standard pretrained CNN work on
unseen cameras without target data — confirmed by cross-validation and on a real second camera.
""")
md(r"""
## 7. Expected vs. Achieved Contribution
| Expected (proposal) | Achieved | Supported by results? |
|---|---|---|
| **Benchmark** of spectral configuration shift with realistic cameras, perturbations and leakage-free splits | 7 camera profiles, drift/calibration conditions, plot-grouped splits + 5-fold CV, real 2nd-camera tests | ✅ Yes (Sections 3, 5) |
| **Degradation analysis:** do spectral traits degrade more than cultivar? | Yes: cultivar 0.821 → 0.522 (still > chance) while fertilizer, grain, Φ<sub>PSII</sub> become negative R² | ✅ Yes (5.2) |
| Red-edge matters more than band count | MicaSense with vs. without red edge differ little for the baseline; not systematically analysed | ⚠️ Not established |
| **Method (SVCT)** so one model generalises to unseen cameras | 90% (cultivar) / 84% (fertilizer) of gap closed; 5/5 CV folds, p ≤ 0.006; real Corning sugar = oracle | ✅ Yes (5.3–5.8) |
| Wavelength-conditioned stem is the key component | Stem ≈ interpolation over 5 folds; the training distribution is the key | ❌ Not supported (revised claim) |
| Consistency loss helps | It hurts | ❌ Refuted (5.5) |
| Lighter than large camera-agnostic transformers (FLOPs/latency) | ResNet18-size models, latency measured (4.2); no direct comparison with CARL | ⚠️ Partly |
| Field-scale replication (WHU-Hi) and spectral attribution | Replaced by real-camera tests; attribution not done | ⚠️ Changed / not done |

**Claims we make:** SVCT lets one model work on unseen simulated cameras and on a real second hyperspectral camera
without target data. **Claims we do not make:** robustness across sites/seasons; superiority over CARL/Hyve; success on
uncalibrated real drone imagery.
""")
md(r"""
## 8. Reproducibility & Resources
* **Code, splits, camera profiles, all result files:** https://github.com/ShahnawazQ007/one-model-many-camera
  (`anycam/` package, `experiments/`, `scripts/`, `results/`, executed Kaggle notebooks in `kaggle_runs/`).
* **Run this notebook:** `pip install torch timm tifffile imagecodecs pandas scipy scikit-learn matplotlib` → open the
  notebook inside the cloned repository (it also clones the repository itself if needed) → *Run All* (CPU, ~5 min).
* **DeepHS labels** for 5.8: `python scripts/get_deephs_labels.py` (downloads the public label files).
* **Full GPU re-training:** Kaggle notebook with input *HyperLeaf2024* (competition data), GPU T4 ×2; set
  `RUN_FULL_TRAINING = True` (4.4) or run `kaggle/03b…`, `04…`, `05c…`, `06a/06b…` notebooks. Seeds are fixed (seed 0).
* **Datasets:** HyperLeaf2024 [1] (Kaggle competition), DeepHS Fruit v2 [2,3], Estrada leaves [4].
* **Pretrained models / third-party code:** ImageNet-pretrained ResNet18 [5,6] via timm [7]; PyTorch [8]; scikit-learn.
""")
md(r"""
## 9. Conclusion & Future Work
Training with random virtual cameras turns a hyperspectral plant model that fails on cheaper cameras into **one model**
that works on seven unseen camera profiles (cultivar 0.72 vs 0.38 over 5 folds; fertilizer R² 0.53–0.55 vs −0.02) and on
a real second hyperspectral camera (sugar R² equal to a camera-specific model), without any data from those cameras. The
simple interpolation variant is as good as the wavelength-conditioned stem. Open problems are the accuracy cost on the
original camera and uncalibrated real drone images.

**Future work:** comparison with CARL [10] and Hyve [11]; more seeds and per-fold camera-specific models; measured phone
spectral responses; calibrated field data (hyperspectral + real drone/phone with reflectance panels); spectral
attribution; an open AnyCam package/app that takes a camera's band list and returns predictions.
""")
md(r"""
## 10. References
[1] W. M. Laprade *et al.*, "HyperLeaf2024 – A hyperspectral imaging dataset for classification and regression of wheat leaves," in *Proc. IEEE/CVF CVPR Workshops*, 2024, pp. 1234–1243.
[2] L. A. Varga, J. Makowski, and A. Zell, "Measuring the ripeness of fruit with hyperspectral imaging and deep learning," in *Proc. IJCNN*, 2021.
[3] H. Frank, L. A. Varga, and A. Zell, "Hyperspectral benchmark: Bridging the gap between HSI applications through comprehensive dataset and pretraining," arXiv:2309.11122, 2023.
[4] J. S. Estrada *et al.*, "A multi-spectral and hyperspectral image dataset for evaluating chemical traits and the water status of avocado, olive and grape through leaf dehydration under laboratory conditions," *Scientific Reports*, 2025, doi: 10.1038/s41598-025-85714-8.
[5] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE CVPR*, 2016, pp. 770–778.
[6] J. Deng *et al.*, "ImageNet: A large-scale hierarchical image database," in *Proc. IEEE CVPR*, 2009, pp. 248–255.
[7] R. Wightman, "PyTorch Image Models," GitHub repository, 2019. https://github.com/huggingface/pytorch-image-models
[8] A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Proc. NeurIPS*, 2019.
[9] J. Tobin *et al.*, "Domain randomization for transferring deep neural networks from simulation to the real world," in *Proc. IEEE/RSJ IROS*, 2017, pp. 23–30.
[10] A. Baumann *et al.*, "CARL: Camera-agnostic representation learning for spectral image analysis," arXiv:2504.19223, 2025.
[11] L. A. Varga, M. Messmer, N. Benbarka, and A. Zell, "Wavelength-aware 2D convolutions for hyperspectral imaging," in *Proc. IEEE/CVF WACV*, 2023, pp. 3788–3797.
[12] T. U. Rehman and J. Jin, "Deep adversarial domain adaptation for hyperspectral calibration model transfer among plant phenotyping systems," *Biosystems Engineering*, 2022, pp. 246–258.
[13] M. Tancik *et al.*, "Fourier features let networks learn high frequency functions in low dimensional domains," in *Proc. NeurIPS*, 2020, pp. 7537–7547.
[14] D. Ha, A. Dai, and Q. V. Le, "HyperNetworks," in *Proc. ICLR*, 2017.
[15] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.
[16] S. Qureshi *et al.*, "A systematic review of cross-domain generalization in agricultural AI: Degradation, adaptation, and deployment-aware evaluation," manuscript submitted, 2026.
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, sys.argv[1])
print("cells:", len(C))
