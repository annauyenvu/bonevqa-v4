"""Detector statistics computed only from the boxes that BoneVQA receives (proposal set B(I), score >= tau(0.02), top 3).
In S(I) of common.detector_feats, s_max and the top-3 sum use every fracture box of the detector (floor 0.001), including boxes below tau.
Written 23 Dec. 2026 (evening), post hoc.  OMP_NUM_THREADS=4 yolo_pilot/venv/bin/python -I stats_same_boxes.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
OUT = Path(__file__).resolve().parents[1] / "results/stats_same_boxes.json"; V = ROOT / "v4_grounded_next/runs"
D, _ = load_all(); y, fo, cid, m = D["y"], D["fold"], D["cid"], D["m"].astype(bool); R = {}
def feats_tau(f, I):
    B = json.load(open(PRED / f"{'' if f == 0 else f'f{f}_'}fa_btxrd_cls0.json"))["boxes"]; t = json.load(open(SW / f"fold_{f}/proposals_fold{f}.json"))["thresholds"]["outer"]; o = []
    for i in I:
        s = sorted((b[4] for b in B.get(i, []) if b[4] >= t), reverse=True)[:3]; o.append([float(bool(s)), len(s), s[0] if s else 0.0, sum(s)])
    return np.array(o)
def fuse(fe):
    q = np.zeros(len(y))
    for f in range(5):
        ids = list(D["id"][fo == f]); bf = base_probs(f, "calibration") | base_probs(f, "model_val"); fit = sorted(bf)
        w = fit_lr(np.c_[logit(np.array([bf[i] for i in fit])), fe(f, fit)], np.array([int(GT[f][i]["fractured"]) for i in fit])); q[fo == f] = apply_lr(w, np.c_[logit(D["base"][fo == f].astype(float)), fe(f, ids)])
    return q
P = {"stau": fuse(feats_tau), "presence": fuse(lambda f, I: feats_tau(f, I)[:, :1]), "mn": fuse(lambda f, I: feats_tau(f, I)[:, :2]), "s": D["stats"], "jf": D["jf"].astype(float), "jf43": D["jf43"].astype(float), "base": D["base"].astype(float)}
assert (feats_tau(0, list(D["id"][fo == 0]))[:, 0].astype(bool) == m[fo == 0]).all() and np.concatenate([feats_tau(f, list(D["id"][fo == f]))[:, 1] for f in range(5)]).astype(int).tolist() == D["n"].astype(int).tolist()
BB = boots(D, 2000); at = lambda y, p, s=.95: float((p[y == 1] > np.quantile(p[y == 0], s, method="higher")).mean())
bs = {k: np.array([mean_ap(y, p, fo, b) for b in BB]) for k, p in P.items()}; pf = {k: [ap(y[fo == f], p[fo == f]) for f in range(5)] for k, p in P.items()}
R["models"] = {k: dict(folds=pf[k], auprc=float(np.mean(pf[k])), auroc=auroc(y, p), sens=float((p[y == 1] >= .5).mean()), spec=float((p[y == 0] < .5).mean()), s95=at(y, p), sens_no_box=float((p[~m & (y == 1)] >= .5).mean()), yes_false_box=float((p[m & (y == 0)] >= .5).mean()), auroc_with_box=auroc(y[m], p[m])) for k, p in P.items()}
def s95(p, sp=.95):                                  # sensitivity at matched specificity as in strata_reliability.py (per fold, then averaged)
    return float(np.mean([(p[(fo == f) & (y == 1)] > np.quantile(p[(fo == f) & (y == 0)], sp, method="higher")).mean() for f in range(5)]))
for k, p in P.items(): R["models"][k].update(auroc_folds=float(np.mean([auroc(y[fo == f], p[fo == f]) for f in range(5)])), s95_strata=s95(p))
for a, b in (("jf", "stau"), ("jf43", "stau"), ("s", "stau"), ("stau", "base"), ("jf", "s"), ("jf43", "s"), ("jf", "presence"), ("jf", "mn")):
    d = bs[a] - bs[b]; R[f"{a}-{b}"] = dict(diff=float(np.mean(pf[a]) - np.mean(pf[b])), folds=[u - v for u, v in zip(pf[a], pf[b])], ci95=ci(d), ci90=ci(d, 90))
# the other models, two-fold cross-fitted fusion inside each test fold (same procedure as vlm_fusion.py and strata_reliability.py)
IB = ROOT / "refactor_v2/reports/access_v1/image_baselines"; lr = json.load(open(IB / "biomedclip_lr.json"))
FT = np.concatenate([feats_tau(f, list(D["id"][fo == f])) for f in range(5)]); half = cid % 2
def two(p, fs):
    q = np.zeros(len(p[0])); yy, ff, hh, F = p[1:]
    for f in fs:
        for h in (0, 1): tr, te = (ff == f) & (hh != h), (ff == f) & (hh == h); q[te] = apply_lr(fit_lr(np.c_[logit(p[0][tr]), F[tr]], yy[tr]), np.c_[logit(p[0][te]), F[te]])
    return q
cl = {"BiomedCLIP-LR": np.concatenate([[lr[str(f)][i] for i in D["id"][fo == f]] for f in range(5)]), "MobileNetV3": np.concatenate([[json.load(open(IB / f"mobilenet_fold{f}.json"))["p_yes"][i] for i in D["id"][fo == f]] for f in range(5)]), "Base": P["base"]}
R["five_folds"] = {}
for k, p in cl.items(): q = two((p, y, fo, half, FT), range(5)); R["five_folds"][k] = dict(alone=mean_ap(y, p, fo), plus=mean_ap(y, q, fo), jf_minus=[mean_ap(y, P["jf"], fo) - mean_ap(y, q, fo), *ci([mean_ap(y, P["jf"], fo, b) - mean_ap(y, q, fo, b) for b in BB[:1000]])])
s = fo == 0; ids = list(D["id"][s]); y0, c0, F0 = y[s], cid[s], FT[s]
def load(p):
    o = {r["key"][3:]: r["p_yes"] for r in map(json.loads, open(p)) if r["key"].startswith("fa:") and r["task"] == "fracture"}; return np.array([o[i] for i in ids])
P0 = {"Base": P["base"][s], "JF": P["jf"][s], "Qwen2.5-VL-3B LoRA": load(V / "vlm_lora/qwen25vl3b/test.jsonl"), "LLaVA-Med LoRA": load(V / "vlm_lora/llavamed/test.jsonl"), "Qwen2.5-VL-3B zero-shot": load(V / "vlm_zeroshot/qwen25vl3b.jsonl"), "LLaVA-Med zero-shot": load(V / "vlm_zeroshot/llavamed.jsonl")}
u = np.unique(c0); g = [np.where(c0 == k)[0] for k in u]; rng = np.random.default_rng(1); B0 = [np.concatenate([g[k] for k in rng.integers(0, len(u), len(u))]) for _ in range(1000)]; R["fold0"] = {}
for k, p in P0.items(): q = two((p, y0, np.zeros(len(y0)), c0 % 2, F0), [0]); R["fold0"][k] = dict(alone=ap(y0, p), plus=ap(y0, q), gain=[ap(y0, q) - ap(y0, p), *ci([ap(y0[b], q[b]) - ap(y0[b], p[b]) for b in B0])], jf_minus=[ap(y0, P0["JF"]) - ap(y0, q), *ci([ap(y0[b], P0["JF"][b]) - ap(y0[b], q[b]) for b in B0])])
OUT.write_text(json.dumps(R, indent=1))
rd = lambda o: {k: rd(v) for k, v in o.items()} if isinstance(o, dict) else [rd(v) for v in o] if isinstance(o, list) else round(o, 4)
for k, v in rd(R).items(): print(k, *( [f"\n   {a} {b}" for a, b in v.items()] if isinstance(v, dict) and k in ("models", "five_folds", "fold0") else [v]))
