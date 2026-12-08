"""Export trained HyperLeaf models for the in-browser AnyCam demo.

For each run directory (SVCT interpolation model and the 204-band model, both MultiTaskNet with 204 inputs):
  * model ONNX (opset 17), weights stored as per-channel int8 + DequantizeLinear (weight-only; activations fp32)
  * spectral statistics (mean, std on the 204-band grid) and target statistics (to undo standardisation)
Plus a few official-test leaves (leaf pixels only, uint16, gzip) and PyTorch reference predictions for every
leaf x camera x model, so the browser pipeline can be checked against PyTorch.

python scripts/export_demo.py --data DATA --svct runs/demo_svct --base runs/demo_base --out demo_export
"""
import argparse
import gzip
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from anycam.cameras import list_cameras, load_camera  # noqa: E402
from anycam.data import hyperleaf, splits as S  # noqa: E402
from anycam.models import MultiTaskNet  # noqa: E402
from anycam.svct import GPURenderer, SpectralStats, full_camera  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--svct", required=True, help="run dir of SVCT (interp stem)")
p.add_argument("--base", required=True, help="run dir of the 204-band model (interp stem, no virtual cameras)")
p.add_argument("--splits", default=str(ROOT / "data/splits/hyperleaf_splits.json"))
p.add_argument("--out", default="demo_export")
p.add_argument("--n-per-class", type=int, default=2)
p.add_argument("--check-leaves", type=int, default=40)
p.add_argument("--leaf-ids", type=int, nargs="*", default=None, help="force these ImageIds (local tests)")
a = p.parse_args()

out = pathlib.Path(a.out); (out / "leaves").mkdir(parents=True, exist_ok=True)
WL = hyperleaf.WAVELENGTHS
FULL = full_camera(WL)
CAMS = {"hyperspectral_204": FULL, **{n: load_camera(n) for n in list_cameras()}}
labels = hyperleaf.load_labels(a.data)
sp = pathlib.Path(a.splits)
allsp = S.load_splits(sp) if sp.exists() else {"official": S.official_split(labels)}
split = allsp["official"]
tmean, tstd = hyperleaf.target_stats(labels, split["train"])
images = hyperleaf.HyperLeafImages(a.data)


# ------------------------------------------------------------------ ONNX export + weight-only int8
def export_onnx(model, path):
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    x = torch.zeros(1, 204, 48, 352)
    tmp = path.with_suffix(".fp32.onnx")
    kw = dict(input_names=["cube"], output_names=["logits", "reg"], opset_version=17, do_constant_folding=True)
    try:
        torch.onnx.export(model, x, tmp, dynamo=False, **kw)
    except TypeError:                                    # older torch without the `dynamo` argument
        torch.onnx.export(model, x, tmp, **kw)
    m = onnx.load(tmp)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    new_nodes = []
    for node in g.node:
        if node.op_type not in ("Conv", "Gemm", "MatMul") or len(node.input) < 2:
            continue
        name = node.input[1]
        if name not in inits:
            continue
        W = numpy_helper.to_array(inits[name]).astype(np.float32)
        if W.ndim < 2 or W.size < 4096:
            continue
        axis = 1 if node.op_type == "MatMul" else 0
        if node.op_type == "Gemm":
            tb = next((at.i for at in node.attribute if at.name == "transB"), 0)
            axis = 0 if tb else 1
        red = tuple(i for i in range(W.ndim) if i != axis)
        scale = np.maximum(np.abs(W).max(axis=red), 1e-12) / 127.0
        shp = [1] * W.ndim; shp[axis] = -1
        q = np.clip(np.round(W / scale.reshape(shp)), -127, 127).astype(np.int8)
        g.initializer.remove(inits[name])
        g.initializer.extend([numpy_helper.from_array(q, name + "_q"),
                              numpy_helper.from_array(scale.astype(np.float32), name + "_s"),
                              numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), name + "_z")])
        new_nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_s", name + "_z"], [name],
                                          axis=axis, name=name + "_deq"))
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(new_nodes + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, path)
    tmp.unlink()
    return path.stat().st_size


def load_run(d):
    d = pathlib.Path(d)
    model = MultiTaskNet(204, backbone="resnet18", pretrained=False, upscale=2.0)
    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    model.eval()
    stats = SpectralStats.from_state(json.load(open(d / "spectral_stats.json")))
    return model, stats


models = {}
meta_models = {}
for key, d in (("svct", a.svct), ("base", a.base)):
    model, stats = load_run(d)
    size = export_onnx(model, out / f"{key}.onnx")
    models[key] = (model, stats)
    ev = {}
    ce = pathlib.Path(d) / "camera_eval.csv"
    if ce.exists():
        import pandas as pd
        df = pd.read_csv(ce)
        for _, r in df[df.condition == "nominal"].iterrows():
            if not str(r.camera).startswith("random_"):
                ev[r.camera] = {"cultivar_acc": round(float(r.cultivar_acc), 4),
                                "Fertilizer_R2": round(float(r.Fertilizer_R2), 4)}
    meta_models[key] = {"file": f"{key}.onnx", "bytes": size,
                        "spectral_mean": [float(v) for v in stats.mean],
                        "spectral_std": [float(v) for v in np.sqrt(np.diag(stats.cov))],
                        "official_test_eval": ev}
    print(f"{key}: {size / 1e6:.1f} MB", flush=True)

# ------------------------------------------------------------------ sample leaves (largest leaf area per cultivar)
te = labels.iloc[split["test"]]
if a.leaf_ids:
    chosen = [int(i) for i in a.leaf_ids]
else:
    chosen = []
    for c in range(4):
        sub = te[te.cultivar_idx == c]
        area = [(int((images(i).sum(0) > 0).sum()), int(i)) for i in sub.ImageId.sample(min(30, len(sub)), random_state=c)]
        chosen += [i for _, i in sorted(area, reverse=True)[:a.n_per_class]]

render = {k: GPURenderer(st, WL, "cpu") for k, (_, st) in models.items()}
leaves = []
for iid in chosen:
    cube = images(iid)                                   # (204, 48, 352) float32 reflectance
    mask = cube.sum(0) > 0
    raw = np.round(cube[:, mask].T * 65535.0).astype(np.uint16)   # (P, 204), exact HyperLeaf values
    buf = np.array([cube.shape[1], cube.shape[2], int(mask.sum())], np.uint32).tobytes() + \
        mask.astype(np.uint8).tobytes() + raw.tobytes()
    (out / "leaves" / f"{iid:05d}.bin.gz").write_bytes(gzip.compress(buf, 9))
    r = labels[labels.ImageId == iid].iloc[0]
    ref = {}
    x = torch.from_numpy(cube)[None]
    with torch.no_grad():
        for k, (model, _) in models.items():
            ref[k] = {}
            for cname, cam in CAMS.items():
                lc, lr = model(render[k].render(x, cam, to_full=True))
                ref[k][cname] = {"probs": [round(float(v), 5) for v in torch.softmax(lc, 1)[0]],
                                 "reg": [round(float(v), 5) for v in (lr[0].numpy() * tstd + tmean)]}
    leaves.append({"id": int(iid), "file": f"leaves/{iid:05d}.bin.gz", "cultivar": r.cultivar,
                   "targets": {t: float(r[t]) for t in hyperleaf.REGRESSION_TARGETS},
                   "leaf_pixels": int(mask.sum()), "reference": ref})
    print("leaf", iid, r.cultivar, int(mask.sum()), "px", flush=True)

# ------------------------------------------------------------------ check int8 ONNX vs PyTorch fp32
import onnxruntime as ort  # noqa: E402
check = {}
ids = te.ImageId.sample(min(a.check_leaves, len(te)), random_state=7).tolist() if not a.leaf_ids else chosen
for k, (model, _) in models.items():
    sess = ort.InferenceSession(str(out / f"{k}.onnx"), providers=["CPUExecutionProvider"])
    agree, n, maxd = 0, 0, 0.0
    for iid in ids:
        x = torch.from_numpy(images(iid))[None]
        for cname in ("generic_rgb", "micasense_rededge_mx", "sentinel2a_vnir"):
            inp = render[k].render(x, CAMS[cname], to_full=True)
            with torch.no_grad():
                lc, lr = model(inp)
            o = sess.run(None, {"cube": inp.numpy()})
            agree += int(o[0].argmax() == lc.argmax().item()); n += 1
            maxd = max(maxd, float(np.abs(torch.softmax(torch.from_numpy(o[0]), 1).numpy() - torch.softmax(lc, 1).numpy()).max()))
    check[k] = {"argmax_agreement": agree / n, "max_prob_diff": round(maxd, 4), "n": n}
    print(f"int8 check {k}: argmax agreement {agree}/{n}, max prob diff {maxd:.4f}", flush=True)

meta = {"wavelengths": [float(v) for v in WL], "cultivars": hyperleaf.CULTIVARS,
        "targets": hyperleaf.REGRESSION_TARGETS, "target_mean": [float(v) for v in tmean],
        "target_std": [float(v) for v in tstd], "input": [1, 204, 48, 352],
        "cameras": {n: {"display": getattr(c, "display_name", n) or n, "type": c.type,
                        "bands": [{"name": b.name, "center": b.center, "fwhm": b.fwhm} for b in c.bands]}
                    for n, c in CAMS.items() if n != "hyperspectral_204"},
        "models": meta_models, "leaves": leaves, "int8_check": check,
        "n_test_leaves": int(len(te))}
json.dump(meta, open(out / "meta.json", "w"))
print("saved", out, sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6, "MB", flush=True)
