"""AUROC của độ tin cậy (đúng/sai) có và không có điểm detector, BoneVQA, trung bình 5 fold; bootstrap theo nhóm, 2.000 lần."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
T = Path(__file__).resolve().parents[1]; ROOT = Path("/Users/uyen/Downloads/BONEVQA"); VG = ROOT / "v4_grounded_next"; sys.path.insert(0, str(VG))
from vg import trust as TL
N = "JF_v4cf_yolojoint_btxrd_r0.02"; rd = lambda p: json.load(open(p)); D = {}
comp = {str(i).rsplit(".", 1)[0]: g for g, m in enumerate(rd(ROOT / ".evaluation_runtime/data/fracatlas_component_cv_v3/manifest.json")["components"]) for i in m}
gt = rd(ROOT / "yolo_pilot/datasets/btxrd_pilot/gt.json")
for f in range(5):
    L = TL.TrustLayer.load(VG / f"runs/joint/fold_{f}/trust_{N}.json"); cf = VG / "runs/crossfit_yolo_joint"
    fa = rd(cf / f"fold_{f}/proposals_fold{f}.json"); bt = rd(cf / ("btxrd" if f == 0 else f"btxrd_fold{f}") / "proposals_btxrd_insample.json"); btp = {**bt["test"], **bt["external"]}
    E = {"fracture": [(r["p_final"], r["y"], TL.top_box_score(fa["test"][r["image_id"]]), comp[r["image_id"]]) for r in rd(VG / f"runs/yolo_ablation/fold_{f}/{N}_test.json")["rows"]]}
    R = rd(VG / f"runs/joint_pooled/fold_{f}/{N}_btxrd_test.json")["rows"]
    for ep in ("tumor", "malignancy"): E[ep] = [(r["p_yes"], r["y"], TL.top_box_score(btp[r["image_id"]]), f'{gt[r["image_id"]].get("center")}_{gt[r["image_id"]]["group"]}') for r in R[ep]]
    for ep, rows in E.items():
        p, y, s, g = zip(*rows); p, y, s = map(np.array, (p, y, s))
        D.setdefault(ep, []).append(((p >= .5) == (y == 1), L.confidence(ep, p, s, "head"), L.confidence(ep, p, s, "head_detector"), np.array(g), L.threshold(ep, .8), L.threshold(ep, .8, "head")))
rng = np.random.default_rng(20261222); out = {}
def idx(g, pick, mem): return np.concatenate([mem[k] for k in pick])
for ep, F in D.items():
    au = lambda ok, c: roc_auc_score(ok, c)
    base = np.mean([[au(o, a), au(o, b)] for o, a, b, *_ in F], 0); share = ep != "fracture"; boot = []
    mems = []
    for o, a, b, g, *_ in F:
        m = defaultdict(list); [m[k].append(i) for i, k in enumerate(g)]; mems.append({k: np.array(v) for k, v in m.items()})
    for _ in range(2000):
        ds = []; pick = None
        for (o, a, b, g, *_), m in zip(F, mems):
            ks = list(m)
            if pick is None or not share: pick = [ks[i] for i in rng.integers(0, len(ks), len(ks))]
            ix = idx(g, pick, m)
            if 0 < o[ix].sum() < len(ix): ds.append(au(o[ix], b[ix]) - au(o[ix], a[ix]))
        boot.append(np.mean(ds))
    q = np.percentile(boot, [2.5, 97.5]); out[ep] = dict(head=base[0], head_detector=base[1], diff=base[1] - base[0], ci=list(q),
        err_deferred_head=float(np.mean([(~o & (a < th)).sum() / (~o).sum() for o, a, b, g, t, th in F])), err_deferred_det=float(np.mean([(~o & (b < t)).sum() / (~o).sum() for o, a, b, g, t, th in F])))
    print(ep, {k: (np.round(v, 3).tolist() if not isinstance(v, float) else round(v, 3)) for k, v in out[ep].items()})
(T / "analysis/trust_ci.json").write_text(json.dumps(out, default=float))
