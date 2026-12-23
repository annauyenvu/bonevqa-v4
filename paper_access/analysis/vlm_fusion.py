"""Fold 0, post hoc: does adding the four detector statistics help a large fine-tuned VLM as much as it helps Base? Logistic fusion fitted by
two-fold cross-fitting inside the test fold (no calibration predictions of the VLMs exist).  yolo_pilot/venv/bin/python -I vlm_fusion.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
OUT = Path(__file__).resolve().parents[1] / "results/vlm_fusion.json"; V = ROOT / "v4_grounded_next/runs"
D, _ = load_all(); s = D["fold"] == 0; ids = list(D["id"][s]); y = D["y"][s]; c = D["cid"][s]; F = detector_feats(0, ids)[:, :4]; h = c % 2; R = {}
def load(p):
    o = {}
    for l in open(p):
        r = json.loads(l)
        if r["key"].startswith("fa:") and r["task"] == "fracture": o[r["key"][3:]] = r["p_yes"]
    return np.array([o[i] for i in ids])
P = {"Base": D["base"][s], "JF": D["jf"][s], "Qwen2.5-VL-3B LoRA": load(V / "vlm_lora/qwen25vl3b/test.jsonl"), "LLaVA-Med LoRA": load(V / "vlm_lora/llavamed/test.jsonl"), "Qwen2.5-VL-3B zero-shot": load(V / "vlm_zeroshot/qwen25vl3b.jsonl"), "LLaVA-Med zero-shot": load(V / "vlm_zeroshot/llavamed.jsonl")}
Q = {}
for a, p in P.items():
    q = np.zeros(len(y))
    for k in (0, 1): q[h == k] = apply_lr(fit_lr(np.c_[logit(p[h != k]), F[h != k]], y[h != k]), np.c_[logit(p[h == k]), F[h == k]])
    Q[a] = q
u = np.unique(c); g = [np.where(c == k)[0] for k in u]; rng = np.random.default_rng(1); B = [np.concatenate([g[k] for k in rng.integers(0, len(u), len(u))]) for _ in range(1000)]
for a in P: R[a] = dict(alone=ap(y, P[a]), plus=ap(y, Q[a]), gain_ci=[ap(y, Q[a]) - ap(y, P[a]), *ci([ap(y[b], Q[a][b]) - ap(y[b], P[a][b]) for b in B])], jf_minus_plus=[ap(y, P["JF"]) - ap(y, Q[a]), *ci([ap(y[b], P["JF"][b]) - ap(y[b], Q[a][b]) for b in B])])
OUT.write_text(json.dumps(R, indent=1)); [print(a, json.dumps(v)) for a, v in R.items()]
