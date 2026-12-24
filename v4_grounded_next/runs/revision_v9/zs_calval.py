"""Part A: zero-shot p(yes) on calibration + model-val images of fold 0, same prompt and scoring as scripts/vlm_zeroshot.py.  .venv_vlm/bin/python zs_calval.py <tag>"""
import json, sys, time, importlib.util
from pathlib import Path
D = Path(__file__).resolve().parent; sp = importlib.util.spec_from_file_location("z", D.parents[1] / "scripts/vlm_zeroshot.py"); z = importlib.util.module_from_spec(sp); sp.loader.exec_module(z)
tag = sys.argv[1]; dest = D / f"preds/zs_{tag}_calval0.jsonl"; done = {json.loads(l)["key"] for l in dest.open()} if dest.exists() else set()
it = [dict(key=f"{role}:{r['image_id']}", path=str(z.FA_ROOT / r["image"]), task="fracture", q=r["question"] + z.YN) for role in ("calibration", "model_val") for r in json.load(open(z.META["0"]["roles"][role]["path"])) if r["question"] == "Is there a fracture in this X-ray?"]
chk = [x for x in z.items("fa") if x["fold"] == "0"][:5]; run = z.Runner(tag); t0 = time.time(); old = {json.loads(l)["key"]: json.loads(l).get("p_yes") for l in (z.OUT / f"{tag}.jsonl").open()}
print("parity with stored test scores", [(round(run.score(x)["p_yes"], 6), round(old[x["key"]], 6)) for x in chk], len(it), flush=True)
with dest.open("a") as fh:
    for k, x in enumerate(it):
        if x["key"] in done: continue
        fh.write(json.dumps(dict(key=x["key"], **run.score(x))) + "\n"); fh.flush()
        if k % 100 == 0: print(tag, k, len(it), round((time.time() - t0) / (k + 1), 2), flush=True)
print("done", tag, round(time.time() - t0), flush=True)
