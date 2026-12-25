"""Base on the joint schedule against Base, flag and BoneVQA: v4_grounded_next/runs/jf_controls/AMENDMENT_2_BASE_JOINT.md (written before the runs finished).
OMP_NUM_THREADS=4 yolo_pilot/venv/bin/python -I base_joint.py          (--dry-run uses the flag predictions in place of Base-Joint, prints only)"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
DRY = "--dry-run" in sys.argv; NAME = "JFctrl_flag" if DRY else "JFctrl_base"
D, _ = load_all(); y, fo, m = D["y"], D["fold"], D["m"].astype(bool); col = lambda n: np.concatenate([[rows_named(f, n)[i] for i in D["id"][fo == f]] for f in range(5)])
def feats_tau(f, I):
    B = json.load(open(PRED / f"{'' if f == 0 else f'f{f}_'}fa_btxrd_cls0.json"))["boxes"]; t = json.load(open(SW / f"fold_{f}/proposals_fold{f}.json"))["thresholds"]["outer"]; o = []
    for i in I: s = sorted((b[4] for b in B.get(i, []) if b[4] >= t), reverse=True)[:3]; o.append([float(bool(s)), len(s), s[0] if s else 0.0, sum(s)])
    return np.array(o)
def fuse(test, fit_probs, k):
    q = np.zeros(len(y))
    for f in range(5):
        bf = fit_probs(f); fit = sorted(bf); w = fit_lr(np.c_[logit(np.array([bf[i] for i in fit])), feats_tau(f, fit)[:, :k]], np.array([int(GT[f][i]["fractured"]) for i in fit]))
        q[fo == f] = apply_lr(w, np.c_[logit(test[fo == f]), feats_tau(f, list(D["id"][fo == f]))[:, :k]])
    return q
base_fit = lambda f: base_probs(f, "calibration") | base_probs(f, "model_val")
bj_fit = lambda f: rows_named(f, NAME, "calibration") | ({} if DRY else rows_named(f, NAME, "model_val"))
P = {"base": D["base"].astype(float), "base_joint": col(NAME), "flag": col("JFctrl_flag"), "jf": D["jf"].astype(float)}
P |= {"base+presence": fuse(P["base"], base_fit, 1), "base+stau": fuse(P["base"], base_fit, 4), "base_joint+presence": fuse(P["base_joint"], bj_fit, 1), "base_joint+stau": fuse(P["base_joint"], bj_fit, 4)}
BB = boots(D, 2000); pf = {k: [ap(y[fo == f], p[fo == f]) for f in range(5)] for k, p in P.items()}; bs = {k: np.array([mean_ap(y, p, fo, b) for b in BB]) for k, p in P.items()}
R = {"models": {k: dict(folds=pf[k], auprc=float(np.mean(pf[k])), auroc=auroc(y, p), sens=float((p[y == 1] >= .5).mean()), spec=float((p[y == 0] < .5).mean()), sens_no_box=float((p[~m & (y == 1)] >= .5).mean())) for k, p in P.items()}}
for n, a, b in (("B1", "jf", "base_joint"), ("B2", "base_joint", "base"), ("B3", "flag", "base_joint"), ("B4", "jf", "base_joint+presence"), ("B5", "jf", "base_joint+stau"), ("ref", "jf", "base")):
    d = bs[a] - bs[b]; c90 = ci(d, 90); R[f"{n} {a} - {b}"] = dict(diff=float(np.mean(pf[a]) - np.mean(pf[b])), ci95=ci(d), ci90=c90, within_margin=bool(c90[0] > -.02 and c90[1] < .02), folds=[u - v for u, v in zip(pf[a], pf[b])])
if not DRY: (Path(__file__).resolve().parents[1] / "results/base_joint.json").write_text(json.dumps(R, indent=1))
rd = lambda o: {k: rd(v) for k, v in o.items()} if isinstance(o, dict) else [rd(v) for v in o] if isinstance(o, list) else round(o, 4) if isinstance(o, float) else o
for k, v in rd(R).items(): print(k, *([f"\n   {a} {b}" for a, b in v.items()] if k == "models" else [v]))
