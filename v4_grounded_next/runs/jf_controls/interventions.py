"""Part B and C of runs/jf_controls/PROTOCOL.md (inference only; trained JF checkpoints; sealed V4 interpreter).

    source v4_grounded_next/env.sh
    $PY runs/jf_controls/interventions.py content <fold> <seed>      # B: conditions 1-10 on the canonical question
    $PY runs/jf_controls/interventions.py families <fold> <JF|B> <blank|swap>   # C: all question families
"""
import json, random, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path("/Users/uyen/Downloads/BONEVQA"); VG = ROOT / "v4_grounded_next"
sys.path[:0] = [str(VG), str(ROOT / "refactor_v2")]
from PIL import Image, ImageOps
from vg.kg import load_kg_arm
from vg.trainer import FoldData
OUT = VG / "runs/jf_controls/preds"; OUT.mkdir(exist_ok=True)
SW = VG / "runs/crossfit_yolo_joint_sweep/r0.02"; TH = 3; DRAWS = 5; CAN = "Is there a fracture in this X-ray?"

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    i = w * h; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)

def jf(fold, seed):
    tag = f"final_fold{fold}{'' if seed == 42 else '_s43'}/V4-CF_yolojoint_btxrd_r0.02"
    m, _, sha = load_kg_arm(tag, str(fold), "cpu")
    return m, FoldData(str(fold), "insample_v4", str(SW / f"fold_{fold}/proposals_fold{fold}.json")), sha

def content(fold, seed):
    dest = OUT / f"content_fold{fold}_s{seed}.json"
    if dest.exists(): return
    t0 = time.time(); model, data, sha = jf(fold, seed); rng = random.Random(20261223 + fold)
    gt = json.load(open(ROOT / f"yolo_pilot/datasets/fa_fold{fold}/gt.json"))
    P = data.props["test"]; idx = data.canonical_indices("test"); recs = data.ds["test"].records
    orig = model._crop_tokens; state = {}
    @torch.no_grad()
    def tokens(role, ids):                                   # crop tokens per image: list of (4, d)
        T = {}
        for k in range(0, len(ids), 8):
            r, ims, b = data.eval_batch(role, ids[k:k+8]); fe, va, *_ = orig(ims, b["proposals"])
            for j, x in enumerate(r): T[x["image_id"]] = [fe[j, s].clone() for s in range(4) if bool(va[j, s])]
        return T
    cal = [i for i in data.canonical_indices("calibration") if data.props["calibration"][data.ds["calibration"].records[i]["image_id"]]]
    TC = tokens("calibration", cal); const = torch.stack([t for v in TC.values() for t in v]).mean(0)
    with1 = [i for i in idx if P[recs[i]["image_id"]]]; with0 = [i for i in idx if not P[recs[i]["image_id"]]]
    TT = tokens("test", with1)
    pool = {"any": [], "fp": [], "tp": []}
    for iid, ts in TT.items():
        for t, bx in zip(ts, P[iid]):
            pool["any"].append((iid, t))
            if not gt[iid]["fractured"]: pool["fp"].append((iid, t))
            elif any(iou(bx, g) >= 0.3 for g in gt[iid]["boxes"]): pool["tp"].append((iid, t))
    def patched(images, proposals):
        fe, va, sc, fo, bu = orig(images, proposals); fn = state.get("fn")
        if fn is not None:
            for j in range(fe.shape[0]):
                for s in range(4):
                    if bool(va[j, s]): fe[j, s] = fn(state["ids"][j])
        return fe, va, sc, fo, bu
    model._crop_tokens = patched
    @torch.no_grad()
    def run(ids, props=None, fn=None, pix=None):
        out = {}; state["fn"] = fn
        for k in range(0, len(ids), 8):
            r, ims, b = data.eval_batch("test", ids[k:k+8]); state["ids"] = [x["image_id"] for x in r]
            if props is not None: b["proposals"] = [props[x["image_id"]] for x in r]
            for x, p in zip(r, model.infer(b)["p_final"].tolist()): out[x["image_id"]] = p
        state["fn"] = None; return out
    donor = lambda kind: (lambda iid: rng.choice([t for j, t in pool[kind] if j != iid]))
    C = {"real": [run(with1)], "constant": [run(with1, fn=lambda i: const)]}
    with torch.no_grad(): grey = model.visual(model.visual.preprocess([Image.new("RGB", (224, 224), (127, 127, 127))], "cpu"))["tokens"]
    from vg.model import pool_patches
    grey = pool_patches(grey, 2)[0]; C["grey"] = [run(with1, fn=lambda i: grey)]
    for kind in ("any", "fp", "tp"): C["swap_" + kind] = [run(with1, fn=donor(kind)) for _ in range(DRAWS)]
    for kind in ("placebo", "oracleloc"):
        C[kind] = [run(with1, props=json.load(open(SW / f"fold_{fold}/proposals_fold{fold}_{kind}.json"))["test"])]
    C["removed"] = [run(with1, props={recs[i]["image_id"]: [] for i in with1})]
    print(fold, seed, "with", len(with1), round(time.time() - t0), flush=True)
    # images without a proposal: one added box, sizes drawn from this fold's test proposals (relative size)
    folder = ROOT / f"yolo_pilot/datasets/fa_fold{fold}/images/test"; rel = []
    for iid, v in P.items():
        W, H = gt[iid]["size"]
        rel += [((b[2]-b[0])/W, (b[3]-b[1])/H, b[4]) for b in v]
    def add():
        A = {}
        for i in with0:
            iid = recs[i]["image_id"]; im = data.ds["test"][i]["image"].convert("L"); w, h = im.size; a = np.asarray(im.resize((max(1, w//8), max(1, h//8))))
            for _ in range(400):
                rw, rh, s = rng.choice(rel); bw, bh = min(rw*w, w-1), min(rh*h, h-1); x, y = rng.uniform(0, w-bw), rng.uniform(0, h-bh); c = [x, y, x+bw, y+bh]
                q = a[int(y)//8:int(y+bh)//8+1, int(x)//8:int(x+bw)//8+1]
                if q.size and q.mean() > 40 and not any(iou(c, g) > 0 for g in gt[iid]["boxes"]): break
            A[iid] = [c + [s]]
        return A
    N = {"real": [run(with0)]}; A = add(); N["added"] = [run(with0, props=A)]; N["added_constant"] = [run(with0, props=A, fn=lambda i: const)]
    dest.write_text(json.dumps({"fold": fold, "seed": seed, "checkpoint_sha256": sha, "pool": {k: len(v) for k, v in pool.items()},
                                "y": {recs[i]["image_id"]: int(bool(recs[i]["fractured"])) for i in idx}, "with": C, "without": N, "seconds": time.time() - t0}))
    print("done", fold, seed, round(time.time() - t0), flush=True)

def families(fold, arm, kind):
    dest = OUT / f"families_{arm}_{kind}_fold{fold}.json"
    if dest.exists(): return
    t0 = time.time(); comp = {im: k for k, c in enumerate(json.load(open(ROOT / ".evaluation_runtime/data/fracatlas_component_cv_v3/manifest.json"))["components"]) for im in c}
    if arm == "JF": model, data, sha = jf(fold, 42)
    else:
        from experiments.vnext_model_v1 import VNextModel
        model = VNextModel.load(str(ROOT / f"refactor_v2/reports/local_noaux_refinement_v1/fold_{fold}/B/LAST.pt"), device="cpu").eval(); sha = None
        data = FoldData(str(fold), "insample_v4", str(SW / f"fold_{fold}/proposals_fold{fold}.json"))
    recs = data.ds["test"].records; ids = sorted({r["image_id"] for r in recs}); first = {}
    for i, r in enumerate(recs): first.setdefault(r["image_id"], i)
    rng = random.Random(777 + fold); don = ids[:]
    while True:
        rng.shuffle(don); bad = [k for k, (a, b) in enumerate(zip(ids, don)) if comp[a] == comp[b]]
        for k in bad:
            j = rng.randrange(len(ids)); don[k], don[j] = don[j], don[k]
        if not any(comp[a] == comp[b] for a, b in zip(ids, don)): break
    D = dict(zip(ids, don)); blank = Image.new("RGB", (512, 512), (127, 127, 127)); P = data.props["test"]
    if kind == "blank":                                      # the answer depends on the question only
        todo = {}
        for i, r in enumerate(recs): todo.setdefault((r["question"], r["answer_type"]), i)
        todo = list(todo.values())
    else: todo = list(range(len(recs)))
    todo.sort(key=lambda i: recs[i]["answer_type"]); A = {}
    with torch.no_grad():
        for t in ("CLOSED", "OPEN"):
            I = [i for i in todo if recs[i]["answer_type"] == t]
            for k in range(0, len(I), 8):
                r = [recs[i] for i in I[k:k+8]]; q = [x["question"] for x in r]
                if kind == "blank": ims = [blank] * len(r); pr = [[]] * len(r)
                else: ims = [data.ds["test"][first[D[x["image_id"]]]]["image"] for x in r]; pr = [P[D[x["image_id"]]] for x in r]
                if arm == "JF":
                    z = model.infer({"images": ims, "questions": q, "proposals": pr, "proposal_source": ["detector_full"] * len(r), "image_ids": [f"x{j}" for j in range(len(r))], "component_ids": None})
                    if t == "OPEN": o = [g["text"] for g in model.generate_open(z["core"], z["core"]["q_texts"])]
                    else:
                        s = z["logits_closed"].argmax(-1).tolist(); o = [("yes" if float(z["p_final"][j]) >= 0.5 else "no") if q[j] == CAN else model.answer_vocab[s[j]] for j in range(len(r))]
                else: o = [x["answer"] for x in model.predict_batch({"images": ims, "questions": q})]
                for x, a in zip(r, o): A[(x["question"], x["answer_type"]) if kind == "blank" else (x["question"], x["image_id"])] = a
    rows = [{"image_id": r["image_id"], "question": r["question"], "answer_type": r["answer_type"], "gt": r["answer"],
             "pred": A[(r["question"], r["answer_type"]) if kind == "blank" else (r["question"], r["image_id"])]} for r in recs]
    dest.write_text(json.dumps({"fold": fold, "arm": arm, "kind": kind, "seconds": time.time() - t0, "records": rows})); print("done", arm, kind, fold, round(time.time() - t0), flush=True)

torch.set_num_threads(TH)
if sys.argv[1] == "content": content(int(sys.argv[2]), int(sys.argv[3]))
else: families(int(sys.argv[2]), sys.argv[3], sys.argv[4])
