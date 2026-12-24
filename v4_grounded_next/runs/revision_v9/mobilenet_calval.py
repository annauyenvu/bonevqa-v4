"""Part A: rerun of refactor_v2/experiments/access_image_baselines_v1.py::mobilenet (same seed, two threads), keeping calibration / model-val predictions and weights.
source v4_grounded_next/env.sh; $PY runs/revision_v9/mobilenet_calval.py <fold>   (nothing is written under refactor_v2)"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/Users/uyen/Downloads/BONEVQA/refactor_v2")
from experiments.access_image_baselines_v1 import role, load, OUT as OLD
from torchvision import models, transforms as T
fold = sys.argv[1]; D = Path(__file__).resolve().parent; dest = D / f"preds/mobilenet_fold{fold}.json"
if dest.exists(): sys.exit()
torch.set_num_threads(2); torch.manual_seed(20261103); np.random.seed(20261103)
norm = T.Normalize([.485, .456, .406], [.229, .224, .225])
aug = T.Compose([T.Resize((224, 224)), T.RandomHorizontalFlip(), T.ColorJitter(.1, .1), T.ToTensor(), norm]); plain = T.Compose([T.Resize((224, 224)), T.ToTensor(), norm])
m = models.mobilenet_v3_large(weights='IMAGENET1K_V1'); m.classifier[-1] = torch.nn.Linear(m.classifier[-1].in_features, 1)
tr = role(fold, 'train'); y = np.array([r['answer'] == 'yes' for r in tr], np.float32); pw = torch.tensor((1 - y.mean()) / y.mean())
X = [load(r['image']).resize((256, 256)) for r in tr]; opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=.01); start = time.time()
for e in range(10):
    m.train(); perm = np.random.permutation(len(tr))
    for k in range(0, len(perm), 16):
        b = perm[k:k + 16]; loss = torch.nn.functional.binary_cross_entropy_with_logits(m(torch.stack([aug(X[i]) for i in b])).squeeze(1), torch.tensor(y[b]), pos_weight=pw)
        opt.zero_grad(); loss.backward(); opt.step()
    print(fold, e, round(float(loss), 3), round(time.time() - start), flush=True)
m.eval(); out = {}
for s in ("test", "calibration", "model_val"):
    te = role(fold, s); out[s] = {}
    for k in range(0, len(te), 32):
        b = te[k:k + 32]
        with torch.no_grad(): p = torch.sigmoid(m(torch.stack([plain(load(r['image'])) for r in b]))).squeeze(1).tolist()
        out[s].update({r['image_id']: float(x) for r, x in zip(b, p)})
old = json.load(open(OLD / f"mobilenet_fold{fold}.json"))["p_yes"]; dm = max(abs(old[i] - out["test"][i]) for i in old)
torch.save(m.state_dict(), D / f"preds/mobilenet_fold{fold}.pt"); dest.write_text(json.dumps(dict(seconds=time.time() - start, max_abs_diff_to_stored_test=dm, p_yes=out))); print("done", fold, "max diff to stored test", dm, flush=True)
