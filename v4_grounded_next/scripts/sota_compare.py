"""Table for the SOTA slide: image-only classifiers vs JF on the same test images.

FracAtlas: pooled AP / AUROC over the 4,013 out-of-fold test images; JF - model AP with the paired
bootstrap of output/ieee_access_jf_20261122/analysis/compare_methods.py (components resampled within
each fold, 2,000 resamples, seed 20261122).
BTXRD: pooled test (1,395 images). JF = mean over the 5 fold models (as in the thesis, Table 4.41);
classifier = one model. Paired bootstrap over pseudo-patient groups (1,000 resamples):
d = mean_f metric(JF_f) - metric(model).

Run: yolo_pilot/venv/bin/python -I v4_grounded_next/scripts/sota_compare.py
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path("/Users/uyen/Downloads/BONEVQA"); R = ROOT / "refactor_v2/reports"; IB = R / "access_v1/image_baselines"
Y = ROOT / "v4_grounded_next/runs/yolo_ablation"; JP = ROOT / "v4_grounded_next/runs/joint_pooled"; O = ROOT / "v4_grounded_next/runs/sota_baselines"
FOLDS = "01234"; ARCHS = []; V = ROOT / "v4_grounded_next/runs/vlm_zeroshot"
VLM = {t: [json.loads(l) for l in open(V / f"{t}.jsonl")] for t in ("qwen25vl3b", "qwen25vl7b", "llavamed") if (V / f"{t}.jsonl").exists()}
VLM = {t: {r["key"]: r for r in rs} for t, rs in VLM.items()}
DIAG = ["osteochondroma", "osteosarcoma", "multiple osteochondromas", "simple bone cyst", "other benign bone tumor",
        "synovial osteochondroma", "giant cell tumor", "osteofibroma", "other malignant bone tumor"]
comp = {im: k for k, c in enumerate(json.load(open(ROOT / ".evaluation_runtime/data/fracatlas_component_cv_v3/manifest.json"))["components"]) for im in c}
def read(p): return json.load(open(p))


def ap(y, p):
    o = np.argsort(-p, kind="mergesort"); y = y[o]; p = p[o]; tp = np.cumsum(y); fp = np.cumsum(1 - y)
    last = np.r_[np.where(np.diff(p))[0], len(p) - 1]; tp, fp = tp[last], fp[last]
    return float(np.sum(np.diff(np.r_[0.0, tp / y.sum()]) * tp / (tp + fp)))


def auroc(y, p):
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True); r = np.cumsum(np.r_[0, cnt[:-1]])[inv] + (cnt[inv] - 1) / 2.0
    n1 = y.sum(); n0 = len(y) - n1; return float((r[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


res = {"fracatlas": {}, "btxrd": {}}
# ---------------- FracAtlas
src = {"BiomedCLIP-LR": lambda f: read(IB / "biomedclip_lr.json")[f], "MobileNetV3": lambda f: read(IB / f"mobilenet_fold{f}.json")["p_yes"],
       "JF": lambda f: {r["image_id"]: float(r["p_final"]) for r in read(Y / f"fold_{f}/JF_v4cf_yolojoint_btxrd_r0.02_test.json")["rows"]}}
for a in ARCHS:
    if all((O / f"fa_{a}_fold{f}.json").exists() for f in FOLDS): src[a] = (lambda a: lambda f: read(O / f"fa_{a}_fold{f}.json")["p_yes"])(a)
for t, d in VLM.items():
    if sum(k.startswith("fa:") for k in d) == 4013: src[t] = (lambda d: lambda f: {k[3:]: r["p_yes"] for k, r in d.items() if k.startswith("fa:")})(d)
ids, fo, yv = [], [], []; Pm = {k: [] for k in src}
for f in FOLDS:
    got = {k: g(f) for k, g in src.items()}; lab = {r["image_id"]: int(r["y"]) for r in read(Y / f"fold_{f}/A_v4_sealed_frcnn_test.json")["rows"]}
    for im in sorted(lab):
        ids.append(im); fo.append(int(f)); yv.append(lab[im])
        for k in src: Pm[k].append(got[k][im])
y = np.array(yv); fo = np.array(fo); Pm = {k: np.array(v) for k, v in Pm.items()}; cid = np.array([comp[i] for i in ids])
groups = [[np.where((fo == f) & (cid == c))[0] for c in np.unique(cid[fo == f])] for f in range(5)]
rng = np.random.default_rng(20261122)
boots = [np.concatenate([g[j] for g in groups for j in rng.integers(0, len(g), len(g))]) for _ in range(2000)]
BJ = np.array([ap(y[b], Pm["JF"][b]) for b in boots])
for k, p in Pm.items():
    z = p >= .5; d = BJ - np.array([ap(y[b], p[b]) for b in boots]) if k != "JF" else None
    res["fracatlas"][k] = dict(ap=ap(y, p), auroc=auroc(y, p), sens=float(z[y == 1].mean()), spec=float((~z[y == 0]).mean()),
                               mean_fold_ap=float(np.mean([ap(y[fo == f], p[fo == f]) for f in range(5)])),
                               jf_minus=None if d is None else dict(diff=ap(y, Pm["JF"]) - ap(y, p), ci=[float(x) for x in np.percentile(d, [2.5, 97.5])]))
# ---------------- BTXRD
jf = []
for f in FOLDS:
    rows = {}
    for role in ("test", "external"):
        pass
    d = read(JP / f"fold_{f}/JF_v4cf_yolojoint_btxrd_r0.02_btxrd_test.json")["rows"]
    jf.append({"tumor": {r["image_id"]: r["p_yes"] for r in d["tumor"]}, "malignancy": {r["image_id"]: r["p_yes"] for r in d["malignancy"]},
               "diagnosis": {r["image_id"]: bool(r["correct"]) for r in d["diagnosis"]}})
vqa = {}
for role in ("test", "external"):
    for r in read(ROOT / f"yolo_pilot/datasets/btxrd_vqa/vqa_{role}.json"): vqa.setdefault(r["image_id"], r)
KEY = {"tumor": "bt_tumor:", "malignancy": "bt_malig:", "diagnosis": "bt_diag:"}
for a in list(VLM) + ["_jf_only"]:
    if a != "_jf_only" and sum(k.startswith("bt_") for k in VLM[a]) < 2977: continue
    m = VLM[a] if a != "_jf_only" else None
    out = {}
    for ep in ("tumor", "malignancy", "diagnosis"):
        im = sorted(jf[0][ep]); assert all(sorted(j[ep]) == im for j in jf)
        grp = np.array([f'{vqa[i]["center"]}:{vqa[i]["group"]}' for i in im]); ug, inv = np.unique(grp, return_inverse=True)
        idx = [np.where(inv == g)[0] for g in range(len(ug))]
        if ep == "tumor": yy = np.array([vqa[i]["tumor"] for i in im])
        if ep == "malignancy": yy = np.array([vqa[i]["malignant"] for i in im])
        def met_jf(s):
            if ep == "diagnosis": return float(np.mean([np.mean([j[ep][im[k]] for k in s]) for j in jf]))
            return float(np.mean([auroc(yy[s], np.array([j[ep][im[k]] for k in s])) for j in jf]))
        if m is not None:
            if ep == "diagnosis": mv = np.array([m[KEY[ep] + i]["pred"] == vqa[i]["diagnosis"] for i in im])
            else: mv = np.array([m[KEY[ep] + i]["p_yes"] for i in im])
            def met_m(s): return float(mv[s].mean()) if ep == "diagnosis" else auroc(yy[s], mv[s])
        all_ = np.arange(len(im)); rng = np.random.default_rng(20261215); B = []
        for _ in range(1000):
            s = np.concatenate([idx[g] for g in rng.integers(0, len(idx), len(idx))]); B.append((met_jf(s), met_m(s) if m is not None else np.nan))
        B = np.array(B)
        out[ep] = dict(jf=met_jf(all_), n=len(im))
        if m is not None:
            out[ep].update(model=met_m(all_), model_ci=[float(x) for x in np.nanpercentile(B[:, 1], [2.5, 97.5])],
                           jf_minus=met_jf(all_) - met_m(all_), jf_minus_ci=[float(x) for x in np.nanpercentile(B[:, 0] - B[:, 1], [2.5, 97.5])])
    res["btxrd"][a] = out
(O / "sota_compare.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
