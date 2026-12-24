"""Part A: detector statistics added to every model under one protocol (logistic regression fitted on calibration + model-val, applied once to the test fold).
    yolo_pilot/venv/bin/python -I analysis/revision_v9_fusion.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
RES = Path(__file__).resolve().parents[1] / "results"; V = ROOT / "v4_grounded_next/runs"; P = V / "revision_v9/preds"; D, _ = load_all(); y, fo, ids, cid = D["y"], D["fold"], D["id"], D["cid"]; jf = D["jf"].astype(float)
def feats(f, I, tau):
    if not tau: return detector_feats(f, I)[:, :4]
    B = json.load(open(PRED / f"{'' if f == 0 else f'f{f}_'}fa_btxrd_cls0.json"))["boxes"]; t = json.load(open(SW / f"fold_{f}/proposals_fold{f}.json"))["thresholds"]["outer"]; o = []
    for i in I: s = sorted((b[4] for b in B.get(i, []) if b[4] >= t), reverse=True)[:3]; o.append([float(bool(s)), len(s), s[0] if s else 0.0, sum(s)])
    return np.array(o)
def zs(tag): return {l["key"].split(":")[1]: l["p_yes"] for l in map(json.loads, open(P / f"zs_{tag}_calval0.jsonl"))}
def zt(p): return {r["key"][3:]: r["p_yes"] for r in map(json.loads, open(p)) if r["key"].startswith("fa:") and r["task"] == "fracture"}
SRC = {}; lr = json.load(open(P / "biomedclip_lr.json")); SRC["BiomedCLIP-LR"] = {f: (lr[str(f)]["test"], lr[str(f)]["calibration"] | lr[str(f)]["model_val"]) for f in range(5)}
mb = {f: json.load(open(P / f"mobilenet_fold{f}.json")) for f in range(5) if (P / f"mobilenet_fold{f}.json").exists()}
if len(mb) == 5: SRC["MobileNetV3"] = {f: (d["p_yes"]["test"], d["p_yes"]["calibration"] | d["p_yes"]["model_val"]) for f, d in mb.items()}; print("MobileNet max diff to stored", [d["max_abs_diff_to_stored_test"] for d in mb.values()])
SRC["Base"] = {f: (base_probs(f, "test"), base_probs(f, "calibration") | base_probs(f, "model_val")) for f in range(5)}
SRC["BoneVQA"] = {f: ({i: p for i, p in zip(ids[fo == f], jf[fo == f])}, (lambda q: q["calibration"] | q["model_val"])(json.load(open(P / f"jf_calval_fold{f}.json"))["p"])) for f in range(5)}
ZS = {"Qwen2.5-VL-3B zero-shot": ("qwen25vl3b", "qwen25vl3b.jsonl"), "LLaVA-Med zero-shot": ("llavamed", "llavamed.jsonl")}
for n, (t, p) in ZS.items():
    if (P / f"zs_{t}_calval0.jsonl").exists() and len(zs(t)) == 642: SRC[n] = {0: (zt(V / f"vlm_zeroshot/{p}"), zs(t))}
def fuse(S, tau):
    q = np.full(len(y), np.nan)
    for f, (te, fit) in S.items():
        I = sorted(fit); w = fit_lr(np.c_[logit(np.array([fit[i] for i in I])), feats(f, I, tau)], np.array([int(GT[f][i]["fractured"]) for i in I])); J = list(ids[fo == f]); q[fo == f] = apply_lr(w, np.c_[logit(np.array([te[i] for i in J])), feats(f, J, tau)])
    return q
BB = boots(D, 2000); R = {}
def mean(p, fs, b=None): w = [np.where(fo == f)[0] for f in fs] if b is None else [b[fo[b] == f] for f in fs]; return float(np.mean([ap(y[x], p[x]) for x in w]))
for n, S in SRC.items():
    for fs, tg in (((0, 1, 2, 3, 4), "five folds"), ((0,), "fold 0")):
        if not set(fs) <= set(S): continue
        al = np.full(len(y), np.nan)
        for f, (te, _) in S.items(): al[fo == f] = [te[i] for i in ids[fo == f]]
        bj = np.array([mean(jf, fs, b) for b in BB]); ba = np.array([mean(al, fs, b) for b in BB]); e = {"alone": mean(al, fs)}
        for tau in (False, True):
            q = fuse(S, tau); bq = np.array([mean(q, fs, b) for b in BB]); m = mean(q, fs); e["S_tau" if tau else "S"] = dict(plus=m, folds=[mean(q, (f,)) for f in fs], gain=[m - e["alone"], *ci(bq - ba)], jf_minus=[mean(jf, fs) - m, *ci(bj - bq)])
        R[f"{n}|{tg}"] = e; print(n, tg, json.dumps(e))
a, b = fuse(SRC["BoneVQA"], False), fuse(SRC["Base"], False); d = np.array([mean(a, range(5), x) - mean(b, range(5), x) for x in BB]); R["BoneVQA+S - Base+S|five folds"] = dict(diff=mean(a, range(5)) - mean(b, range(5)), ci95=ci(d), ci90=ci(d, 90), folds=[mean(a, (f,)) - mean(b, (f,)) for f in range(5)]); print(R["BoneVQA+S - Base+S|five folds"])
json.dump(R, open(RES / "revision_v9_fusion.json", "w"), indent=1)
