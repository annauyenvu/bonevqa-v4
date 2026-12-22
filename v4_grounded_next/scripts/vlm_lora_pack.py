"""Pack JF fold-0 data for LoRA fine-tuning of VLMs on Colab (21/12).

Same splits as JF fold 0:
  train: FracAtlas fold_0 vqa_train (11,502 QA) + BTXRD vqa_train (11,144 QA), all question types;
  val (checkpoint choice by loss): FracAtlas fold_0 vqa_model_val + BTXRD vqa_val;
  test: FracAtlas fold_0 test, canonical fracture question (803 images);
        BTXRD pooled test (runs/joint_pooled/btxrd_vqa/vqa_test.json, 1,395 images):
        tumour (all), malignancy and diagnosis (tumour images).
Images: EXIF-transposed, RGB, longest side <= 1024, JPEG q92 (both VLM processors downsample further).

Writes runs/vlm_lora/pkg/bonevqa_vlm_fold0.zip containing images/, train.jsonl, val.jsonl, test.jsonl.
Run: .venv_vlm/bin/python -I scripts/vlm_lora_pack.py
"""
import json, random, zipfile
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path("/Users/uyen/Downloads/BONEVQA"); VG = ROOT / "v4_grounded_next"
FA_ROOT = ROOT / ".evaluation_runtime/data/fracatlas/FracAtlas"; BT_ROOT = ROOT / "yolo_pilot/data_raw/btxrd/BTXRD"
META = json.load(open(ROOT / "refactor_v2/reports/local_noaux_refinement_v1/metadata.json"))["0"]["roles"]
BTV = ROOT / "yolo_pilot/datasets/btxrd_vqa"; BTP = VG / "runs/joint_pooled/btxrd_vqa"
OUT = VG / "runs/vlm_lora/pkg"; OUT.mkdir(parents=True, exist_ok=True)
read = lambda p: json.load(open(p))


def qa(rows, src):
    return [dict(img=f"{src}/{r['image_id']}.jpg", q=r["question"], a=str(r["answer"])) for r in rows]


images = {}  # zip name -> source path
def add(rows, src, root):
    for r in rows: images[f"{src}/{r['image_id']}.jpg"] = root / r["image"]


fa = {k: read(META[k]["path"]) for k in ("train", "model_val", "test")}
bt = {"train": read(BTV / "vqa_train.json"), "val": read(BTV / "vqa_val.json"), "test": read(BTP / "vqa_test.json")}
for k, v in fa.items(): add(v, "fa", FA_ROOT)
for k, v in bt.items(): add(v, "bt", BT_ROOT)

train = qa(fa["train"], "fa") + qa(bt["train"], "bt")
val = qa(fa["model_val"], "fa") + qa(bt["val"], "bt")
random.Random(42).shuffle(train); random.Random(42).shuffle(val)

test = []
for r in fa["test"]:
    if r["question"] == "Is there a fracture in this X-ray?":
        test.append(dict(key=f"fa:{r['image_id']}", img=f"fa/{r['image_id']}.jpg", task="fracture", q=r["question"], y=int(r["fractured"])))
seen = {}
for r in bt["test"]: seen.setdefault(r["image_id"], r)
for i, r in sorted(seen.items()):
    p = f"bt/{i}.jpg"
    test.append(dict(key=f"bt_tumor:{i}", img=p, task="tumor", q="Is there a bone tumor in this X-ray?", y=int(r["tumor"])))
    if r["tumor"] == 1:
        test.append(dict(key=f"bt_malig:{i}", img=p, task="malignancy", q="Is the bone lesion malignant?", y=int(r["malignant"])))
        test.append(dict(key=f"bt_diag:{i}", img=p, task="diagnosis", q="What is the most likely diagnosis?", y=r["diagnosis"]))

assert not {x["img"] for x in train} & {x["img"] for x in test}, "train/test image overlap"
counts = dict(train=len(train), val=len(val), test=len(test), images=len(images),
              test_tasks={t: sum(x["task"] == t for x in test) for t in ("fracture", "tumor", "malignancy", "diagnosis")})
print(counts)

zp = OUT / "bonevqa_vlm_fold0.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for name, src in sorted(images.items()):
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB"); im.thumbnail((1024, 1024), Image.BICUBIC)
        tmp = OUT / "_tmp.jpg"; im.save(tmp, quality=92); z.write(tmp, f"images/{name}")
    for n, rows in (("train", train), ("val", val), ("test", test)):
        z.writestr(f"{n}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    z.writestr("counts.json", json.dumps(counts, indent=1))
(OUT / "_tmp.jpg").unlink()
print(zp, round(zp.stat().st_size / 1e6), "MB")
