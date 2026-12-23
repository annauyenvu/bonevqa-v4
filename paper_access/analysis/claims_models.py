"""JF against models without a detector, five folds: difference of mean per-fold AUPRC, component bootstrap.  yolo_pilot/venv/bin/python -I claims_models.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
D, _ = load_all(); y, fo, ids = D["y"], D["fold"], D["id"]; BB = boots(D, 2000)
def read(p): return json.load(open(p))
M_ = ROOT / "refactor_v2/reports/v5_studies/access_v1_methods"; IB = ROOT / "refactor_v2/reports/access_v1/image_baselines"
def can(p):
    r = read(p); r = r["records"] if isinstance(r, dict) else r
    return {x["image_id"]: float(x["p_yes"]) for x in r if x["question"] == CAN}
SRC = {"BiomedCLIP-LR": lambda f: read(IB / "biomedclip_lr.json")[str(f)], "MobileNetV3": lambda f: read(IB / f"mobilenet_fold{f}.json")["p_yes"],
       "FAVP-style": lambda f: can(M_ / f"fold_{f}/V_seed42/test_predictions.json"), "LaPA-style": lambda f: can(M_ / f"fold_{f}/P_seed42/test_predictions.json"), "Lens-style": lambda f: can(M_ / f"fold_{f}/L_seed42/test_predictions.json")}
R = {}; jf = D["jf"].astype(float); J_ = np.array([mean_ap(y, jf, fo, b) for b in BB])
for n, g in SRC.items():
    T = {f: g(f) for f in range(5)}
    if isinstance(T[0], list): sys.exit(f"{n}: list form {T[0][:2]}")
    p = np.array([float(T[f][i]) for f, i in zip(fo, ids)]); pf = [ap(y[fo == f], p[fo == f]) for f in range(5)]; jp = [ap(y[fo == f], jf[fo == f]) for f in range(5)]
    R[n] = dict(auprc=float(np.mean(pf)), folds=pf, jf_minus=float(np.mean(jp) - np.mean(pf)), ci=ci(J_ - np.array([mean_ap(y, p, fo, b) for b in BB])), wins=int(sum(a > b for a, b in zip(jp, pf))))
    print(n, json.dumps(R[n]))
(Path(__file__).resolve().parents[1] / "results/claims_models.json").write_text(json.dumps(R, indent=1))
