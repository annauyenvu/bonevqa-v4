"""BTXRD tumor questions without the four test images that have a near-duplicate in training or validation data.  yolo_pilot/venv/bin/python -I analysis/revision_v9_btxrd.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
RES = Path(__file__).resolve().parents[1] / "results"; J = ROOT / "v4_grounded_next/runs/joint"; NM = "JF_v4cf_yolojoint_btxrd_r0.02_btxrd_"
DUP = set(json.load(open(RES / "dup_check.json"))["strict"]["bt_test_images_with_train_neighbour"]); LO = {}
grp = {}; [grp.update({r["image_id"]: (r["center"], r["group"]) for r in json.load(open(ROOT / f"yolo_pilot/datasets/btxrd_vqa/vqa_{s}.json"))}) for s in ("test", "external")]
D_ = [{ep: {x["image_id"]: x for s in ("test", "external") for x in json.load(open(J / f"fold_{f}/{NM}{s}.json"))["rows"][ep]} for ep in ("tumor", "malignancy", "diagnosis")} for f in range(5)]; R = {"dropped": sorted(DUP)}; rng = np.random.default_rng(20261224)
for ep in ("tumor", "malignancy", "diagnosis"):
    for nm, drop in (("all", set()), ("without", DUP)):
        ids = [i for i in sorted(D_[0][ep]) if i not in drop]; g = np.unique([str(grp[i]) for i in ids], return_inverse=True)[1]; by = [np.where(g == k)[0] for k in range(g.max() + 1)]
        if ep == "diagnosis": S = np.array([[float(d[ep][i]["correct"]) for i in ids] for d in D_]); stat = lambda ix: float(S[:, ix].mean())
        else: y = np.array([D_[0][ep][i]["y"] for i in ids]); S = np.array([[d[ep][i]["p_yes"] for i in ids] for d in D_]); stat = lambda ix: float(np.mean([auroc(y[ix], s[ix]) for s in S]))
        R[f"{ep}|{nm}"] = [len(ids), stat(np.arange(len(ids))), *ci([stat(np.concatenate([by[k] for k in rng.integers(0, len(by), len(by))])) for _ in range(500)])]
json.dump(R, open(RES / "revision_v9_btxrd.json", "w"), indent=1); print(json.dumps(R, indent=0))
