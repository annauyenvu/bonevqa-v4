"""Same-protocol image-only SOTA classifiers for the defence slides (15/12).

FracAtlas: per outer fold, train on TRAIN, pick the epoch with the best AP on model-val,
score the outer test (canonical fracture question == image label).
BTXRD: one multitask model per architecture (tumour / malignant / 9-class diagnosis), train on
BTXRD train (centre 1), pick the epoch on val, score the pooled test (centre-1 test + centres 2-3).
Nothing is selected on test. MPS for CNNs (no attention).

Run: yolo_pilot/venv/bin/python -I v4_grounded_next/scripts/sota_baselines.py cache
     yolo_pilot/venv/bin/python -I v4_grounded_next/scripts/sota_baselines.py run densenet121 [convnext_tiny ...]
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
OUT = ROOT / "v4_grounded_next/runs/sota_baselines"
FA_ROOT = ROOT / ".evaluation_runtime/data/fracatlas/FracAtlas"
FA_META = json.load(open(ROOT / "refactor_v2/reports/local_noaux_refinement_v1/metadata.json"))
BT_ROOT = ROOT / "yolo_pilot/data_raw/btxrd/BTXRD"
BT_VQA = ROOT / "yolo_pilot/datasets/btxrd_vqa"
CACHE, CROP, EPOCHS, BS, SEED = 352, 320, 10, 16, 20261215
DIAG = ["osteochondroma", "osteosarcoma", "multiple osteochondromas", "simple bone cyst", "other benign bone tumor",
        "synovial osteochondroma", "giant cell tumor", "osteofibroma", "other malignant bone tumor"]
dev = torch.device("mps")


def letterbox(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB"); w, h = im.size; s = CACHE / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    c = Image.new("RGB", (CACHE, CACHE)); c.paste(im, ((CACHE - im.size[0]) // 2, (CACHE - im.size[1]) // 2))
    return np.asarray(c, np.uint8)


def fa_records():
    lab = {}
    for f in FA_META:
        for role, v in FA_META[f]["roles"].items():
            for r in json.load(open(v["path"])):
                lab[r["image_id"]] = (r["image"], int(r["fractured"]))
    return lab


def bt_records():
    lab = {}
    for role in ("train", "val", "test", "external"):
        for r in json.load(open(BT_VQA / f"vqa_{role}.json")):
            d = r.get("diagnosis") if r["tumor"] == 1 else None
            lab[r["image_id"]] = dict(image=r["image"], role=role, center=r["center"], tumor=int(r["tumor"]),
                                      malignant=None if r["tumor"] != 1 else int(r["malignant"]),
                                      diag=DIAG.index(d) if d in DIAG else -1)
    return lab


def cache():
    fa = fa_records(); ids = sorted(fa)
    with ProcessPoolExecutor(10) as ex: X = list(ex.map(letterbox, [FA_ROOT / fa[i][0] for i in ids], chunksize=16))
    np.savez(OUT / "cache_fracatlas.npz", ids=np.array(ids), X=np.stack(X)); print("fa", len(ids), flush=True)
    bt = bt_records(); ids = sorted(bt)
    with ProcessPoolExecutor(10) as ex: X = list(ex.map(letterbox, [BT_ROOT / bt[i]["image"] for i in ids], chunksize=16))
    np.savez(OUT / "cache_btxrd.npz", ids=np.array(ids), X=np.stack(X)); print("bt", len(ids), flush=True)


MEAN = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)


def batch(X, idx, train, rng):
    x = torch.from_numpy(X[idx]).to(dev).permute(0, 3, 1, 2).float() / 255
    if train:
        out = []
        for k in range(len(idx)):
            i, j = rng.integers(0, CACHE - CROP + 1, 2); xi = x[k:k + 1, :, i:i + CROP, j:j + CROP]
            if rng.random() < .5: xi = xi.flip(3)
            out.append(xi * float(rng.uniform(.9, 1.1)))
        x = torch.cat(out).clamp(0, 1)
    else:
        o = (CACHE - CROP) // 2; x = x[:, :, o:o + CROP, o:o + CROP]
    return (x - MEAN) / STD


def build(arch, n_out):
    from torchvision import models
    m = getattr(models, arch)(weights="IMAGENET1K_V1")
    if arch.startswith("densenet"): m.classifier = torch.nn.Linear(m.classifier.in_features, n_out)
    else: m.classifier[-1] = torch.nn.Linear(m.classifier[-1].in_features, n_out)
    return m.to(dev)


def predict(m, X, idx):
    m.eval(); out = []
    with torch.no_grad():
        for k in range(0, len(idx), 32): out.append(m(batch(X, idx[k:k + 32], False, None)).float().cpu())
    return torch.cat(out).numpy()


def ap(y, p):
    y = np.asarray(y); p = np.asarray(p); o = np.argsort(-p, kind="mergesort"); y = y[o]; p = p[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y); last = np.r_[np.where(np.diff(p))[0], len(p) - 1]; tp, fp = tp[last], fp[last]
    return float(np.sum(np.diff(np.r_[0.0, tp / y.sum()]) * tp / (tp + fp)))


def auc(y, p):
    y = np.asarray(y); _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = np.cumsum(np.r_[0, cnt[:-1]])[inv] + (cnt[inv] - 1) / 2.0; n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


def train_loop(m, n, loss_fn, val_score, label):
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=.05); steps = EPOCHS * -(-n // BS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=steps, pct_start=.05)
    rng = np.random.default_rng(SEED); best, best_state, hist, t0 = -1, None, [], time.time()
    for e in range(EPOCHS):
        m.train(); perm = rng.permutation(n)
        for k in range(0, n, BS):
            loss = loss_fn(perm[k:k + BS], rng); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        s = val_score(); hist.append(s)
        if s > best: best, best_state = s, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        print(label, e, round(float(loss), 3), round(s, 4), round(time.time() - t0), flush=True)
    m.load_state_dict(best_state); return dict(val_history=hist, best_epoch=int(np.argmax(hist)), seconds=time.time() - t0)


def run_fracatlas(arch, fold):
    dest = OUT / f"fa_{arch}_fold{fold}.json"
    if dest.exists(): return
    torch.manual_seed(SEED); z = np.load(OUT / "cache_fracatlas.npz"); pos = {i: k for k, i in enumerate(z["ids"].tolist())}; X = z["X"]
    roles = {r: sorted({x["image_id"]: int(x["fractured"]) for x in json.load(open(v["path"]))}.items()) for r, v in FA_META[fold]["roles"].items()}
    tr = np.array([pos[i] for i, _ in roles["train"]]); ytr = torch.tensor([y for _, y in roles["train"]], dtype=torch.float32)
    va = np.array([pos[i] for i, _ in roles["model_val"]]); yva = np.array([y for _, y in roles["model_val"]])
    te = np.array([pos[i] for i, _ in roles["test"]])
    m = build(arch, 1); pw = torch.tensor((1 - ytr.mean()) / ytr.mean(), device=dev)
    def loss_fn(b, rng): return torch.nn.functional.binary_cross_entropy_with_logits(m(batch(X, tr[b], True, rng)).squeeze(1), ytr[b].to(dev), pos_weight=pw)
    info = train_loop(m, len(tr), loss_fn, lambda: ap(yva, predict(m, X, va)[:, 0]), f"fa {arch} f{fold}")
    p = 1 / (1 + np.exp(-predict(m, X, te)[:, 0]))
    dest.write_text(json.dumps(dict(arch=arch, fold=fold, crop=CROP, epochs=EPOCHS, **info, p_yes={i: float(x) for (i, _), x in zip(roles["test"], p)})))


def run_btxrd(arch):
    dest = OUT / f"bt_{arch}.json"
    if dest.exists(): return
    torch.manual_seed(SEED); z = np.load(OUT / "cache_btxrd.npz"); ids = z["ids"].tolist(); X = z["X"]; lab = bt_records()
    idx = {r: np.array([k for k, i in enumerate(ids) if lab[i]["role"] in r]) for r in (("train",), ("val",), ("test", "external"))}
    T = torch.tensor([lab[i]["tumor"] for i in ids], dtype=torch.float32); Mg = torch.tensor([-1 if lab[i]["malignant"] is None else lab[i]["malignant"] for i in ids], dtype=torch.float32)
    D = torch.tensor([lab[i]["diag"] for i in ids]); tr = idx[("train",)]
    m = build(arch, 11)
    def loss_fn(b, rng):
        g = tr[b]; o = m(batch(X, g, True, rng)); t, mg, d = T[g].to(dev), Mg[g].to(dev), D[g].to(dev)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(o[:, 0], t); k = mg >= 0
        if k.any(): loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(o[k, 1], mg[k], pos_weight=torch.tensor(4.0, device=dev))
        k = d >= 0
        if k.any(): loss = loss + torch.nn.functional.cross_entropy(o[k, 2:], d[k])
        return loss
    def scores(g):
        o = predict(m, X, g); t, mg, d = T[g].numpy(), Mg[g].numpy(), D[g].numpy(); k = mg >= 0; kd = d >= 0
        return o, dict(tumor_auroc=auc(t, o[:, 0]), malignancy_auroc=auc(mg[k], o[k, 1]), diagnosis_acc=float((o[kd, 2:].argmax(1) == d[kd]).mean()))
    def val_score():
        s = scores(idx[("val",)])[1]; return (s["tumor_auroc"] + s["malignancy_auroc"] + s["diagnosis_acc"]) / 3
    info = train_loop(m, len(tr), loss_fn, val_score, f"bt {arch}")
    g = idx[("test", "external")]; o, s = scores(g)
    rows = {ids[k]: dict(center=lab[ids[k]]["center"], tumor=lab[ids[k]]["tumor"], malignant=lab[ids[k]]["malignant"], diag=lab[ids[k]]["diag"],
                         p_tumor=float(1 / (1 + np.exp(-o[j, 0]))), p_malignant=float(1 / (1 + np.exp(-o[j, 1]))), diag_logits=o[j, 2:].round(4).tolist())
            for j, k in enumerate(g)}
    dest.write_text(json.dumps(dict(arch=arch, crop=CROP, epochs=EPOCHS, **info, pooled_test=s, rows=rows)))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "cache": cache()
    else:
        for arch in sys.argv[2:]:
            for f in "01234": run_fracatlas(arch, f)
            run_btxrd(arch)
