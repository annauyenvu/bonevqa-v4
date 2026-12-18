"""Zero-shot medical / general VLMs on the thesis test sets (defence slide 5.3, 15/12).

One forward pass per (image, question); the answer score is read from next-token logits:
  yes/no questions: p(yes) = softmax over {yes-variants, no-variants} (logsumexp within each);
  diagnosis: 9 lettered options, prediction = argmax over option letters A-I.
Questions are the thesis canonical wording plus a short answer-format instruction.
FracAtlas: the 4,013 out-of-fold test images (canonical fracture question).
BTXRD: pooled test (centre-1 test + centres 2-3): tumour (1,395), malignant and diagnosis (791 tumour images).
Results are appended to runs/vlm_zeroshot/<tag>.jsonl (resumable).

Run: .venv_vlm/bin/python -I scripts/vlm_zeroshot.py qwen25vl3b [fa|bt|all] [limit]
"""
import json, sys, time
from pathlib import Path
import torch
from PIL import Image, ImageOps

ROOT = Path("/Users/uyen/Downloads/BONEVQA"); OUT = ROOT / "v4_grounded_next/runs/vlm_zeroshot"; OUT.mkdir(parents=True, exist_ok=True)
FA_ROOT = ROOT / ".evaluation_runtime/data/fracatlas/FracAtlas"; BT_ROOT = ROOT / "yolo_pilot/data_raw/btxrd/BTXRD"
META = json.load(open(ROOT / "refactor_v2/reports/local_noaux_refinement_v1/metadata.json"))
DIAG = ["osteochondroma", "osteosarcoma", "multiple osteochondromas", "simple bone cyst", "other benign bone tumor",
        "synovial osteochondroma", "giant cell tumor", "osteofibroma", "other malignant bone tumor"]
LET = "ABCDEFGHI"
YN = " Answer with yes or no."
MODELS = {"qwen25vl3b": "Qwen/Qwen2.5-VL-3B-Instruct", "qwen25vl7b": "Qwen/Qwen2.5-VL-7B-Instruct",
          "llavamed": "chaoyinshe/llava-med-v1.5-mistral-7b-hf"}
dev = torch.device("mps"); DT = torch.float16


def items(which):
    out = []
    if which in ("fa", "all"):
        for f in "01234":
            for r in json.load(open(META[f]["roles"]["test"]["path"])):
                if r["question"] == "Is there a fracture in this X-ray?":
                    out.append(dict(key=f"fa:{r['image_id']}", path=str(FA_ROOT / r["image"]), task="fracture", q=r["question"] + YN, fold=f))
    if which in ("bt", "all"):
        seen = {}
        for role in ("test", "external"):
            for r in json.load(open(ROOT / f"yolo_pilot/datasets/btxrd_vqa/vqa_{role}.json")): seen.setdefault(r["image_id"], r)
        for i, r in sorted(seen.items()):
            p = str(BT_ROOT / r["image"])
            out.append(dict(key=f"bt_tumor:{i}", path=p, task="tumor", q="Is there a bone tumor in this X-ray?" + YN))
            if r["tumor"] == 1:
                out.append(dict(key=f"bt_malig:{i}", path=p, task="malignancy", q="Is the bone lesion malignant?" + YN))
                opts = " ".join(f"{LET[k]}. {d}" for k, d in enumerate(DIAG))
                out.append(dict(key=f"bt_diag:{i}", path=p, task="diagnosis",
                                q=f"What is the most likely diagnosis of the bone lesion? Options: {opts}. Answer with the letter only."))
    return out


def first_ids(tok, words):
    ids = set()
    for w in words:
        t = tok.encode(w, add_special_tokens=False)
        if t: ids.add(t[0])
    return sorted(ids)


class Runner:
    def __init__(self, tag):
        from transformers import AutoProcessor
        name = MODELS[tag]; self.tag = tag
        if tag.startswith("qwen"):
            from transformers import Qwen2_5_VLForConditionalGeneration as M
            self.proc = AutoProcessor.from_pretrained(name, min_pixels=128 * 28 * 28, max_pixels=400 * 28 * 28)
        else:
            from transformers import LlavaForConditionalGeneration as M
            self.proc = AutoProcessor.from_pretrained(name)
        self.model = M.from_pretrained(name, torch_dtype=DT).to(dev).eval()
        tok = self.proc.tokenizer
        self.yes = first_ids(tok, ["Yes", "yes", " Yes", " yes", "YES"]); self.no = first_ids(tok, ["No", "no", " No", " no", "NO"])
        self.let = [first_ids(tok, [c, " " + c]) for c in LET]
        assert not set(self.yes) & set(self.no), (self.yes, self.no)

    def prompt(self, q):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        if getattr(self.proc, "chat_template", None):
            return self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        return f"[INST] <image>\n{q} [/INST]"

    @torch.no_grad()
    def score(self, it):
        im = ImageOps.exif_transpose(Image.open(it["path"])).convert("RGB")
        enc = self.proc(text=[self.prompt(it["q"])], images=[im], return_tensors="pt").to(dev)
        if "pixel_values" in enc: enc["pixel_values"] = enc["pixel_values"].to(DT)
        out = self.model(**enc, output_hidden_states=True, logits_to_keep=1)
        h = out.hidden_states[-1][0, -1].float()
        W = self.model.get_output_embeddings().weight
        need = sorted(set(self.yes + self.no + sum(self.let, [])))
        sub = (W[need].float() @ h).cpu()  # fp32 head on the needed rows only (bf16 logits tie)
        coarse = out.logits[0, -1].float().cpu()
        assert torch.allclose(sub, coarse[need], atol=0.5), (sub[:4], coarse[need][:4])
        logit = coarse.clone(); logit[need] = sub
        if it["task"] == "diagnosis":
            s = [float(torch.logsumexp(logit[l], 0)) for l in self.let]
            return dict(scores=s, pred=DIAG[max(range(9), key=lambda k: s[k])])
        ly, ln = torch.logsumexp(logit[self.yes], 0), torch.logsumexp(logit[self.no], 0)
        top = int(logit.argmax())
        return dict(p_yes=float(torch.sigmoid(ly - ln)), top_is_yn=top in self.yes + self.no)


if __name__ == "__main__":
    tag, which = sys.argv[1], sys.argv[2]; limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    dest = OUT / f"{tag}.jsonl"; done = set()
    if dest.exists(): done = {json.loads(l)["key"] for l in dest.open()}
    todo = [it for it in items(which) if it["key"] not in done][:limit]
    run = Runner(tag); t0 = time.time()
    with dest.open("a") as fh:
        for k, it in enumerate(todo):
            r = run.score(it); fh.write(json.dumps(dict(key=it["key"], task=it["task"], **r)) + "\n"); fh.flush()
            if k % 50 == 0: print(tag, k, len(todo), round((time.time() - t0) / (k + 1), 2), "s/it", flush=True)
    print(tag, "done", len(todo), round(time.time() - t0), flush=True)
