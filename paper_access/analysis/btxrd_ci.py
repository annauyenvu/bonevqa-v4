"""BTXRD (exploratory): mean of the five JF checkpoints on the same 1,395 test images. The folds reuse the same patients, so one set of
resampled pseudo-patients is applied to all five checkpoints at once.   yolo_pilot/venv/bin/python -I btxrd_ci.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
OUT = Path(__file__).resolve().parents[1] / "results/btxrd_ci.json"; J = ROOT / "v4_grounded_next/runs/joint"; NM = "JF_v4cf_yolojoint_btxrd_r0.02_btxrd_"
grp = {}; dx = {}
for s in ("test", "external"):
    for r in json.load(open(ROOT / f"yolo_pilot/datasets/btxrd_vqa/vqa_{s}.json")): grp[r["image_id"]] = (r["center"], r["group"])
D_ = [{ep: {x["image_id"]: x for s in ("test", "external") for x in json.load(open(J / f"fold_{f}/{NM}{s}.json"))["rows"][ep]} for ep in ("tumor", "malignancy", "diagnosis")} for f in range(5)]
R = {}; rng = np.random.default_rng(20261223)
for ep in ("tumor", "malignancy", "diagnosis"):
    ids = sorted(D_[0][ep]); g = np.unique([str(grp[i]) for i in ids], return_inverse=True)[1]; by = [np.where(g == k)[0] for k in range(g.max() + 1)]; c1 = np.array([grp[i][0] == 1 for i in ids])
    if ep == "diagnosis":
        S = np.array([[float(d[ep][i]["correct"]) for i in ids] for d in D_]); gt = np.array([D_[0][ep][i]["gt"] for i in ids]); cls = sorted(set(gt)); pr = np.array([[d[ep][i]["pred"] for i in ids] for d in D_])
        stat = lambda ix: float(S[:, ix].mean())
        R["diagnosis_classes"] = {c: dict(n=int((gt == c).sum()), recall=float(S[:, gt == c].mean()), predicted=float((pr == c).sum() / 5)) for c in cls}
        R["diagnosis_balanced"] = float(np.mean([S[:, gt == c].mean() for c in cls]))
    else:
        y = np.array([D_[0][ep][i]["y"] for i in ids]); S = np.array([[d[ep][i]["p_yes"] for i in ids] for d in D_]); stat = lambda ix: float(np.mean([auroc(y[ix], s[ix]) for s in S]))
    B = [np.concatenate([by[k] for k in rng.integers(0, len(by), len(by))]) for _ in range(1000)]; a = np.arange(len(ids)); e = {"n": len(ids), "groups": len(by)}
    for nm, s in (("pooled", np.ones(len(ids), bool)), ("center 1", c1), ("centers 2-3", ~c1)): e[nm] = [stat(a[s]), *ci([stat(b[s[b]]) for b in B])]
    R[ep] = e
OUT.write_text(json.dumps(R, indent=1)); print(json.dumps(R))
