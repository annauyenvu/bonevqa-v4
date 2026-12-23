"""Near-duplicate audit across roles and datasets (review point 3). Same two criteria as the FracAtlas grouping:
64-bit DCT perceptual hash (Hamming <= 8) and Pearson correlation of the 64x64 normalised image >= 0.985; a looser pair of
thresholds (<= 12, >= 0.95) is used for the sensitivity analysis.   yolo_pilot/venv/bin/python -I dup_check.py"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
R = Path("/Users/uyen/Downloads/BONEVQA"); OUT = Path(__file__).resolve().parents[1] / "results/dup_check.json"
N = 32; k = np.arange(N); DCT = np.cos(np.pi * (2 * k[None] + 1) * k[:, None] / (2 * N))
def feat(a):
    from PIL import Image, ImageOps
    i, p = a
    im = ImageOps.exif_transpose(Image.open(p))
    if im.mode.startswith("I"): x = np.asarray(im, float); im = Image.fromarray((x / (65535. if x.max() > 255 else 255.) * 255).astype(np.uint8))
    im = im.convert("L"); s = np.asarray(im.resize((N, N), Image.LANCZOS), float); d = (DCT @ s @ DCT.T)[:8, :8].ravel(); h = d > np.median(d[1:])
    v = np.asarray(im.resize((64, 64), Image.BILINEAR), np.float32).ravel(); v = (v - v.mean()) / (np.linalg.norm(v - v.mean()) + 1e-6)
    return i, h, v
if __name__ == "__main__":
    S = {}
    for f in (0,):
        for p in (R / "yolo_pilot/datasets/fa_fold0/images").rglob("*.*"):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"): S[("FA", p.stem)] = str(p)
    role = {}; grp = {}
    for s in ("train", "val", "test", "external"):
        for r in json.load(open(R / f"yolo_pilot/datasets/btxrd_vqa/vqa_{s}.json")):
            S[("BT", r["image_id"])] = str(R / "yolo_pilot/data_raw/btxrd/BTXRD" / r["image"]); role[r["image_id"]] = "test" if s == "external" else s; grp[r["image_id"]] = (r["center"], r["group"])
    for p in (R / "v4_grounded_next/cache/grazped8").glob("*.png"): S[("GZ", p.stem)] = str(p)
    for p in (R / "v4_grounded_next/cache/mura8").glob("*.png"): S[("MU", p.stem)] = str(p)
    keys = list(S)
    with Pool(5) as po: F = po.map(feat, [(i, S[k_]) for i, k_ in enumerate(keys)], chunksize=32)
    H = np.array([x[1] for x in F]); V = np.array([x[2] for x in F]); ds = np.array([k_[0] for k_ in keys]); X = np.where(H, 1., -1.).astype(np.float32)
    comp = {im: k_ for k_, c in enumerate(json.load(open(R / ".evaluation_runtime/data/fracatlas_component_cv_v3/manifest.json"))["components"]) for im in c}
    pairs = []
    for a in range(0, len(keys), 1000):
        ham = (64 - X[a:a+1000] @ X.T) / 2; cor = V[a:a+1000] @ V.T
        for i, j in zip(*np.where((ham <= 12.01) & (cor >= 0.95))):
            if a + i < j: pairs.append((a + int(i), int(j), int(round(float(ham[i, j]))), float(cor[i, j])))
    res = {"n": {d: int((ds == d).sum()) for d in ("FA", "BT", "GZ", "MU")}}
    for nm, h, c in (("strict", 8, .985), ("loose", 12, .95)):
        t = {}; list_fa = set(); list_bt = set()
        for i, j, hh, cc in pairs:
            if hh > h or cc < c: continue
            a, b = keys[i], keys[j]; k_ = "-".join(sorted((a[0], b[0])))
            t[k_] = t.get(k_, 0) + 1
            if a[0] == b[0] == "FA" and comp[a[1]] != comp[b[1]]: t["FA across components"] = t.get("FA across components", 0) + 1; list_fa |= {a[1], b[1]}
            if a[0] == b[0] == "BT" and role[a[1]] != role[b[1]] and "test" in (role[a[1]], role[b[1]]):
                t["BT test vs train/val"] = t.get("BT test vs train/val", 0) + 1; list_bt |= {x for x in (a[1], b[1]) if role[x] == "test"}
        res[nm] = {"pairs": t, "fa_images_with_cross_component_neighbour": sorted(list_fa), "bt_test_images_with_train_neighbour": sorted(list_bt)}
        print(nm, t, len(list_fa), len(list_bt))
    res["cross_dataset_pairs_strict"] = [(keys[i], keys[j], h, c) for i, j, h, c in pairs if keys[i][0] != keys[j][0] and h <= 8 and c >= .985]
    OUT.write_text(json.dumps(res, indent=1))
