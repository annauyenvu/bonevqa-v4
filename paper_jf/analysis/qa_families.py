"""Exact-match accuracy of JF and of the sealed V4 on every FracAtlas question family (test role, five folds),
through one inference path for both arms (closed questions: canonical fracture head or closed-answer head;
open questions: greedy generation). Sealed V4 env:

    source v4_grounded_next/env.sh && $PY qa_families.py run <arm> <fold>        # arm: JF | V4; without -I (needs env.sh PYTHONPATH)
    $PY -I qa_families.py analyze
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path("/Users/uyen/Downloads/BONEVQA")
sys.path[:0] = [str(ROOT / "v4_grounded_next"), str(ROOT / "refactor_v2")]
OUT = ROOT / "v4_grounded_next/runs/qa_families"
RES = Path(__file__).resolve().parents[1] / "results/qa_families.json"
CAN = "Is there a fracture in this X-ray?"


def norm(s):
    return " ".join(re.sub(r"[^\w\s]", " ", str(s).lower()).split())


def family(q, t):
    ql = q.lower()
    if q == CAN: return "Fracture presence (canonical)"
    if ql.startswith("is the") and "fractured" in ql: return "Region fractured (yes/no)"
    if "multiple fractures" in ql: return "Multiple fractures (yes/no)"
    if "how many" in ql: return "Fracture count (open)"
    if "where is the fracture" in ql: return "Fracture location (open)"
    if "abnormality" in ql: return "Abnormality (open)"
    if "describe" in ql: return "Description (open)"
    if "body region" in ql: return "Body region (open)"
    if "x-ray of the" in ql: return "Body region (yes/no)"
    if "view" in ql: return "View (yes/no)"
    if "more than one scan" in ql: return "Multiple scans (yes/no)"
    if "hardware" in ql: return "Hardware (yes/no)"
    if "type of imaging" in ql: return "Modality (open)"
    return "Other"


def run(arm, fold):
    import torch
    from scripts.mechanism_tests import load_sealed_v4
    from vg.kg import load_kg_arm
    from vg.trainer import FoldData
    dest = OUT / f"{arm}_fold{fold}.json"
    if dest.exists():
        return
    OUT.mkdir(parents=True, exist_ok=True); torch.set_num_threads(6)
    if arm == "JF":
        model, _, sha = load_kg_arm(f"final_fold{fold}/V4-CF_yolojoint_btxrd_r0.02", str(fold), "cpu")
        data = FoldData(str(fold), "insample_v4", str(ROOT / f"v4_grounded_next/runs/crossfit_yolo_joint_sweep/r0.02/fold_{fold}/proposals_fold{fold}.json"))
    else:
        model, _, sha = load_sealed_v4(str(fold), "cpu")
        data = FoldData(str(fold), "insample_v4", None)
    recs = data.ds["test"].records
    closed = [i for i, r in enumerate(recs) if r["answer_type"] == "CLOSED"]; opened = [i for i, r in enumerate(recs) if r["answer_type"] == "OPEN"]
    out = []; t0 = time.time()
    with torch.no_grad():
        for kind, idx in (("CLOSED", closed), ("OPEN", opened)):
            for off in range(0, len(idx), 8):
                rr, ims, b = data.eval_batch("test", idx[off:off + 8])
                r = model.infer(b)
                if kind == "OPEN":
                    gen = model.generate_open(r["core"], r["core"]["q_texts"]); preds = [g["text"] for g in gen]
                else:
                    pr = torch.softmax(r["logits_closed"], -1); preds = []
                    for j, rec in enumerate(rr):
                        preds.append(("yes" if float(r["p_final"][j]) >= 0.5 else "no") if rec["question"] == CAN else model.answer_vocab[int(pr[j].argmax())])
                for rec, pd in zip(rr, preds):
                    out.append({"image_id": rec["image_id"], "question": rec["question"], "answer_type": rec["answer_type"], "gt": rec["answer"], "pred": pd})
                if off % 400 == 0:
                    print(arm, fold, kind, off, len(idx), round(time.time() - t0), flush=True)
    dest.write_text(json.dumps({"arm": arm, "fold": str(fold), "checkpoint_sha256": sha, "seconds": time.time() - t0, "records": out}))


def analyze():
    import numpy as np
    arms = {a: [] for a in ("JF", "V4")}
    for a in arms:
        for f in range(5):
            arms[a] += json.load(open(OUT / f"{a}_fold{f}.json"))["records"]
    key = lambda r: (r["image_id"], r["question"])
    V = {key(r): r for r in arms["V4"]}; J = {key(r): r for r in arms["JF"]}
    keys = sorted(set(V) & set(J)); assert len(keys) == len(J) == len(V)
    fam = np.array([family(k[1], J[k]["answer_type"]) for k in keys]); img = np.array([k[0] for k in keys])
    cj = np.array([norm(J[k]["pred"]) == norm(J[k]["gt"]) for k in keys], float); cv = np.array([norm(V[k]["pred"]) == norm(V[k]["gt"]) for k in keys], float)
    uimg = np.unique(img); pos = {u: np.where(img == u)[0] for u in uimg}; rng = np.random.default_rng(20261203)
    boots = [np.concatenate([pos[u] for u in rng.choice(uimg, len(uimg))]) for _ in range(2000)]
    res = {}
    for F in sorted(set(fam)) + ["All questions"]:
        sel = np.ones(len(keys), bool) if F == "All questions" else fam == F
        d = []
        for ix in boots:
            s = ix[sel[ix]]; d.append(cj[s].mean() - cv[s].mean())
        res[F] = {"n": int(sel.sum()), "V4": float(cv[sel].mean()), "JF": float(cj[sel].mean()),
                  "diff": float(cj[sel].mean() - cv[sel].mean()), "ci95": [float(x) for x in np.percentile(d, [2.5, 97.5])]}
    RES.write_text(json.dumps(res, indent=1))
    for F, r in sorted(res.items(), key=lambda kv: -kv[1]["n"]):
        print(f"{F:32s} n {r['n']:5d} V4 {r['V4']:.3f} JF {r['JF']:.3f} diff {r['diff']:+.3f} [{r['ci95'][0]:+.3f};{r['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    analyze() if sys.argv[1] == "analyze" else run(sys.argv[2], int(sys.argv[3]))
