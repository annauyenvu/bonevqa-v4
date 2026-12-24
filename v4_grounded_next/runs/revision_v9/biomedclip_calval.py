"""Part A: BiomedCLIP features + logistic regression, refitted on TRAIN with the original settings; adds calibration / model-val predictions."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
R = Path("/Users/uyen/Downloads/BONEVQA/refactor_v2/reports"); meta = json.load(open(R / "local_noaux_refinement_v1/metadata.json")); I = R / "access_v1/image_baselines"; CAN = "Is there a fracture in this X-ray?"
role = lambda f, n: [r for r in json.load(open(meta[f]["roles"][n]["path"])) if r["question"] == CAN]
z = np.load(I / "biomedclip_cls.npz"); E = dict(zip(z["ids"].tolist(), z["F"])); old = json.load(open(I / "biomedclip_lr.json")); out = {}
for f in "01234":
    tr = role(f, "train"); clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(np.stack([E[r["image_id"]] for r in tr]), [r["answer"] == "yes" for r in tr]); out[f] = {}
    for s in ("test", "calibration", "model_val"):
        te = role(f, s); out[f][s] = dict(zip([r["image_id"] for r in te], clf.predict_proba(np.stack([E[r["image_id"]] for r in te]))[:, 1].astype(float)))
    print(f, "max diff to stored test", max(abs(old[f][i] - out[f]["test"][i]) for i in old[f]), {s: len(v) for s, v in out[f].items()})
json.dump(out, open(Path(__file__).resolve().parent / "preds/biomedclip_lr.json", "w"))
