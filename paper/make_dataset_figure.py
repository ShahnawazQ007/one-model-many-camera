"""Dataset overview figure (fig_datasets.pdf) built from the raw datasets.
(a) One HyperLeaf2024 leaf seen through the 204-band camera and three simulated cameras (Gaussian SRFs).
(b) One DeepHS kaki fruit: mean spectrum recorded by the two real hyperspectral cameras.
(c) Estrada: mean fresh-leaf spectrum per crop, with the MicaSense RedEdge bands.
(d) A real MicaSense RedEdge image of an Estrada leaf (bands 3-2-1)."""
import sys, json, zipfile, pathlib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, tifffile, scipy.io as sio

D = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2])
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})

def srf(wl, cams):
    M = np.stack([np.exp(-4 * np.log(2) * (wl - c) ** 2 / w ** 2) for c, w in cams])
    return M / M.sum(1, keepdims=True)

PHONE = [(460, 80), (540, 80), (610, 70)]
MICA = [(475, 32), (560, 27), (668, 16), (717, 12), (842, 57)]
S2 = [(442.7, 20), (492.7, 65), (559.8, 35), (664.6, 30), (704.1, 14), (740.5, 14), (782.8, 19), (832.8, 105),
      (864.7, 21), (945.1, 19)]

# ---------------- (a) HyperLeaf leaf
wl = np.linspace(397.32, 1003.58, 204)
x = tifffile.imread(D / "raw/hyperleaf2024/images/00001.tiff").astype(np.float32) / 65535.0   # (204, 48, 352)
mask = x.sum(0) > 0
ys, xs = np.where(mask); y0, y1, x0, x1 = max(ys.min() - 2, 0), ys.max() + 3, max(xs.min() - 4, 0), xs.max() + 5
x = x[:, y0:y1, x0:x1]; mask = mask[y0:y1, x0:x1]
print("leaf crop", x.shape)
def comp(bands):
    rgb = np.stack(bands, -1)
    lo, hi = np.percentile(rgb[mask], 1, 0), np.percentile(rgb[mask], 99, 0)
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-9), 0, 1); rgb[~mask] = 1.0
    return rgb
def sim(cams):
    return np.einsum("bc,chw->bhw", srf(wl, cams), x)
idx = lambda nm: int(np.argmin(abs(wl - nm)))
ph, mc, s2 = sim(PHONE), sim(MICA), sim(S2)
views = [("204-band camera, RGB rendering (640/550/460 nm)", comp([x[idx(640)], x[idx(550)], x[idx(460)]])),
         ("Simulated phone camera, 3 bands (R, G, B)", comp([ph[2], ph[1], ph[0]])),
         ("Simulated MicaSense, 5 bands (NIR, red, green)", comp([mc[4], mc[2], mc[1]])),
         ("Simulated Sentinel-2, 10 bands (B7, B5, B4)", comp([s2[6], s2[4], s2[3]]))]

# ---------------- (b) DeepHS kaki: same fruit, two cameras
recs, wls = {}, {}
for f in ("train_only_labeled_v2.json", "val_v2.json", "test_v2.json"):
    d = json.load(open(D / "raw/deephs_fruit/labels" / f))
    for c in d["cameras"]: wls[c["id"]] = np.asarray(c["wavelengths"], float)
    for r in d["records"]:
        if r["fruit"] == "Kaki" and r["camera_type"] in ("VIS", "VIS_COR"):
            recs.setdefault(pathlib.Path(r["files"]["data_file"]).stem, {})[r["camera_type"]] = r
z = zipfile.ZipFile(D / "data/Kaki.zip")
def envi(r):
    h = {k.strip().lower(): v.strip() for k, v in (l.split("=", 1) for l in
         z.read("Kaki/" + r["files"]["header_file"].split("Kaki/", 1)[-1]).decode().splitlines() if "=" in l)}
    L, Sm, B = int(h["lines"]), int(h["samples"]), int(h["bands"])
    dt = np.dtype({4: np.float32, 12: np.uint16, 2: np.int16}[int(h["data type"])]).newbyteorder(
        ">" if h.get("byte order", "0") == "1" else "<")
    a = np.frombuffer(z.read("Kaki/" + r["files"]["data_file"].split("Kaki/", 1)[-1]), dt,
                      offset=int(h.get("header offset", 0)), count=L * Sm * B)
    il = h.get("interleave", "bip").lower()
    a = {"bip": lambda: a.reshape(L, Sm, B).transpose(2, 0, 1), "bil": lambda: a.reshape(L, B, Sm).transpose(1, 0, 2),
         "bsq": lambda: a.reshape(B, L, Sm)}[il]().astype(np.float32)
    c = a[:, L // 4:3 * L // 4, Sm // 4:3 * Sm // 4]
    envi.cube = a
    return np.median(c.reshape(B, -1), 1), r["camera_id"] if "camera_id" in r else None
pair = None
for stem, v in recs.items():
    if "VIS" in v and "VIS_COR" in v:
        pair = v; break
if pair is None:   # stems differ between cameras: match on fruit/day/number/side
    key = lambda r: (r["day"], pathlib.Path(r["files"]["data_file"]).stem.split("_")[-2], r["side"])
    allr = [r for v in recs.values() for r in v.values()]
    vis = {key(r): r for r in allr if r["camera_type"] == "VIS"}
    for r in allr:
        if r["camera_type"] == "VIS_COR" and key(r) in vis:
            pair = {"VIS": vis[key(r)], "VIS_COR": r}; break
spec = {}
for cam in ("VIS", "VIS_COR"):
    s, _ = envi(pair[cam]); cid = pair[cam].get("camera_id") or pair[cam].get("camera")
    w = wls.get(cid)
    if w is None or len(w) != len(s):
        w = next(v for v in wls.values() if len(v) == len(s))
    spec[cam] = (w, s)
    if cam == "VIS":
        cube = envi.cube; j = lambda nm: int(np.argmin(abs(w - nm)))
        th = np.stack([cube[j(640)], cube[j(550)], cube[j(460)]], -1)
        lo, hi = np.percentile(th, 1), np.percentile(th, 99.5)   # one stretch for all channels keeps the colour balance
        thumb = np.clip((th - lo) / (hi - lo + 1e-9), 0, 1) ** 0.8
print("DeepHS pair:", pair["VIS"]["files"]["data_file"], "|", pair["VIS_COR"]["files"]["data_file"])

# ---------------- (c) Estrada spectra and (d) real MicaSense image
E = D / "raw/estrada_leaves/DATASET"
ewl = np.arange(350, 2501)
crops = [("Avocado", "avocado", S1), ("Olive", "olive", S3), ("Vineyard", "vineyard", S2 if isinstance(S2, str) else "#eb6834")]
espec = {}
for folder, name, col in crops:
    m = sio.loadmat(next((E / folder).glob("Spectral_*.mat")))
    k = next(k for k in m if k.startswith("fresh"))
    espec[folder] = m[k].mean(0)
nir = tifffile.imread(E / "Avocado/Multispectral Images" / "leaf000d0_4.tif").astype(np.float32)
lo, hi = np.percentile(nir, 1), np.percentile(nir, 99.5)
mrgb = np.clip((nir - lo) / (hi - lo + 1e-9), 0, 1)

# ---------------- layout
fig = plt.figure(figsize=(7.2, 5.0))
gs = fig.add_gridspec(2, 1, height_ratios=[0.6, 1.25], hspace=0.28)
top = gs[0].subgridspec(2, 2, hspace=0.35, wspace=0.05)
for i, (t, im) in enumerate(views):
    ax = fig.add_subplot(top[i // 2, i % 2]); ax.imshow(im, aspect="equal", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(("(a) " if i == 0 else "") + t, fontsize=7.2, loc="left", color=INK, pad=2)
bot = gs[1].subgridspec(1, 3, width_ratios=[1, 1.15, 0.75], wspace=0.38)
ax = fig.add_subplot(bot[0])
for cam, lab, col in (("VIS", "Specim FX10", S1), ("VIS_COR", "Corning microHSI 410", S2 if isinstance(S2, str) else "#eb6834")):
    w, s = spec[cam]; ax.plot(w, s, color=col, lw=1.6, label=lab)
ax.set_xlim(400, 1000); ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Reflectance")
ax.set_title("(b) DeepHS: one kaki,\ntwo real cameras", fontsize=7.2, loc="left", color=INK)
ax.legend(fontsize=6.3, loc="lower right")
ins = ax.inset_axes([0.60, 0.28, 0.38, 0.38]); ins.imshow(thumb); ins.set_xticks([]); ins.set_yticks([]); ins.grid(False)
for sp in ins.spines.values(): sp.set_visible(True); sp.set_color(INK2); sp.set_linewidth(0.6)
ax = fig.add_subplot(bot[1])
for c, w in MICA: ax.axvspan(c - w / 2, c + w / 2, color=GRID, alpha=0.8, lw=0)
for folder, name, col in crops:
    sel = (ewl >= 400) & (ewl <= 1000); ax.plot(ewl[sel], espec[folder][sel], color=col, lw=1.6,
                                                 label={"Vineyard": "Grape"}.get(folder, folder))
ax.set_xlim(400, 1000); ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Reflectance")
ax.set_title("(c) Estrada leaves (grey:\nMicaSense bands)", fontsize=7.2, loc="left", color=INK)
ax.legend(fontsize=6.3, loc="upper left")
ax = fig.add_subplot(bot[2]); ax.imshow(mrgb, cmap="gray"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("(d) Real MicaSense\n(avocado leaf, NIR band)", fontsize=7.2, loc="left", color=INK)
fig.savefig(OUT / "fig_datasets.pdf"); fig.savefig(OUT / "fig_datasets.png", dpi=150)
print("saved", mrgb.shape)
