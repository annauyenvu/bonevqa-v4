"""Fold-0 comparison: JF vs zero-shot VLMs vs LoRA fine-tuned VLMs (21/12).

FracAtlas: fold-0 test, 803 images, canonical fracture question. AP and AUROC;
  paired bootstrap JF - model AP, components resampled (2,000, seed 20261122), as sota_compare.py.
BTXRD: pooled test (1,395 tumour / 791 malignancy and diagnosis images). JF = fold-0 model only.
  tumour and malignancy AUROC, diagnosis accuracy; paired bootstrap over centre:group (1,000, seed 20261215).
Fine-tuned predictions: runs/vlm_lora/<tag>/test.jsonl (copied from Drive bonevqa_vlm/<tag>/test.jsonl).

Run: yolo_pilot/venv/bin/python -I v4_grounded_next/scripts/vlm_lora_compare.py
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path("/Users/uyen/Downloads/BONEVQA"); VG = ROOT / "v4_grounded_next"
Y = VG / "runs/yolo_ablation/fold_0"; JP = VG / "runs/joint_pooled/fold_0"; ZS = VG / "runs/vlm_zeroshot"; FT = VG / "runs/vlm_lora"
read = lambda p: json.load(open(p))
jl = lambda p: {r["key"]: r for r in map(json.loads, open(p))}
comp = {im: k for k, c in enumerate(read(ROOT / ".evaluation_runtime/data/fracatlas_component_cv_v3/manifest.json")["components"]) for im in c}


def ap(y, p):
    o = np.argsort(-p, kind="mergesort"); y = y[o]; p = p[o]; tp = np.cumsum(y); fp = np.cumsum(1 - y)
    last = np.r_[np.where(np.diff(p))[0], len(p) - 1]; tp, fp = tp[last], fp[last]
    return float(np.sum(np.diff(np.r_[0.0, tp / y.sum()]) * tp / (tp + fp)))


def auroc(y, p):
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True); r = np.cumsum(np.r_[0, cnt[:-1]])[inv] + (cnt[inv] - 1) / 2.0
    n1 = y.sum(); n0 = len(y) - n1; return float((r[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


models = {}
for t in ("qwen25vl3b", "llavamed"):
    if (ZS / f"{t}.jsonl").exists(): models[f"{t} zero-shot"] = jl(ZS / f"{t}.jsonl")
    if (FT / t / "test.jsonl").exists(): models[f"{t} LoRA"] = jl(FT / t / "test.jsonl")

res = {"fracatlas": {}, "btxrd": {}}
# ---------------- FracAtlas fold 0
jf = {r["image_id"]: float(r["p_final"]) for r in read(Y / "JF_v4cf_yolojoint_btxrd_r0.02_test.json")["rows"]}
lab = {r["image_id"]: int(r["y"]) for r in read(Y / "A_v4_sealed_frcnn_test.json")["rows"]}
ids = sorted(lab); y = np.array([lab[i] for i in ids]); cid = np.array([comp[i] for i in ids])
P = {"JF": np.array([jf[i] for i in ids])}
for k, d in models.items():
    if all(f"fa:{i}" in d for i in ids): P[k] = np.array([d[f"fa:{i}"]["p_yes"] for i in ids])
grp = [np.where(cid == c)[0] for c in np.unique(cid)]; rng = np.random.default_rng(20261122)
boots = [np.concatenate([grp[j] for j in rng.integers(0, len(grp), len(grp))]) for _ in range(2000)]
BJ = np.array([ap(y[b], P["JF"][b]) for b in boots])
for k, p in P.items():
    e = dict(n=len(ids), ap=ap(y, p), auroc=auroc(y, p))
    if k != "JF":
        d = BJ - np.array([ap(y[b], p[b]) for b in boots])
        e["jf_minus_ap"] = dict(diff=ap(y, P["JF"]) - e["ap"], ci=[float(x) for x in np.percentile(d, [2.5, 97.5])])
    res["fracatlas"][k] = e

# ---------------- BTXRD pooled test, fold-0 JF
J = read(JP / "JF_v4cf_yolojoint_btxrd_r0.02_btxrd_test.json")["rows"]
vqa = {}
for r in read(VG / "runs/joint_pooled/btxrd_vqa/vqa_test.json"): vqa.setdefault(r["image_id"], r)
KEY = {"tumor": "bt_tumor:", "malignancy": "bt_malig:", "diagnosis": "bt_diag:"}
for ep in ("tumor", "malignancy", "diagnosis"):
    im = sorted(r["image_id"] for r in J[ep])
    jv = {r["image_id"]: (bool(r["correct"]) if ep == "diagnosis" else r["p_yes"]) for r in J[ep]}
    yy = np.array([vqa[i]["tumor" if ep == "tumor" else "malignant"] for i in im]) if ep != "diagnosis" else None
    g = np.array([f'{vqa[i]["center"]}:{vqa[i]["group"]}' for i in im]); ug, inv = np.unique(g, return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(len(ug))]; rng = np.random.default_rng(20261215)
    bs = [np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))]) for _ in range(1000)]
    met = (lambda v, s: float(v[s].mean())) if ep == "diagnosis" else (lambda v, s: auroc(yy[s], v[s]))
    V = {"JF": np.array([jv[i] for i in im], dtype=float)}
    for k, d in models.items():
        if all(KEY[ep] + i in d for i in im):
            V[k] = np.array([d[KEY[ep] + i]["pred"] == vqa[i]["diagnosis"] for i in im], dtype=float) if ep == "diagnosis" \
                else np.array([d[KEY[ep] + i]["p_yes"] for i in im])
    BJ = np.array([met(V["JF"], s) for s in bs]); allx = np.arange(len(im))
    out = {}
    for k, v in V.items():
        e = dict(n=len(im), metric="accuracy" if ep == "diagnosis" else "auroc", value=met(v, allx))
        if k != "JF":
            d = BJ - np.array([met(v, s) for s in bs])
            e["jf_minus"] = dict(diff=met(V["JF"], allx) - e["value"], ci=[float(x) for x in np.percentile(d, [2.5, 97.5])])
        out[k] = e
    res["btxrd"][ep] = out

(FT / "compare_fold0.json").write_text(json.dumps(res, indent=1))
# Vietnamese table
L = ["| Mô hình | FA AP | FA AUROC | JF − AP [CI 95%] | U AUROC | Ác tính AUROC | Chẩn đoán acc |", "|---|---|---|---|---|---|---|"]
for k in ["JF"] + list(models):
    fa = res["fracatlas"].get(k); bt = {ep: res["btxrd"][ep].get(k) for ep in res["btxrd"]}
    f = lambda e, key="value": "–" if not e else f"{e[key]:.3f}"
    ci = "–" if not fa or "jf_minus_ap" not in fa else f"{fa['jf_minus_ap']['diff']:+.3f} [{fa['jf_minus_ap']['ci'][0]:+.3f}, {fa['jf_minus_ap']['ci'][1]:+.3f}]"
    L.append(f"| {k} | {f(fa, 'ap')} | {f(fa, 'auroc')} | {ci} | {f(bt['tumor'])} | {f(bt['malignancy'])} | {f(bt['diagnosis'])} |")
(FT / "compare_fold0.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
