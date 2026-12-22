"""LoRA fine-tuning + test scoring of a VLM on JF fold-0 data, for Colab (21/12).

Data: /content/data from bonevqa_vlm_fold0.zip (scripts/vlm_lora_pack.py).
Model: language-model linear layers get LoRA (r=16, alpha=32, dropout 0.05); vision tower and projector frozen.
Training: one (image, question, answer) per sample, loss on answer tokens + end token only;
          2 epochs (Qwen2.5-VL-3B) / 1 epoch (LLaVA-Med, decided 21/12), effective batch 16, lr 1e-4 cosine, 3% warm-up, bf16, seed 42.
          Validation loss on a fixed 1,000-QA subset of val every ~1/4 epoch; the best checkpoint is kept.
Scoring (test):
  yes/no tasks: p(yes) = sigmoid(logit[yes] - logit[no]) on the first answer token, exactly as trained;
  diagnosis: sum log-probability of each of the 9 diagnosis strings (+ end token); prediction = argmax.
Checkpoints and outputs go to Drive (resumable after a disconnect):
  /content/drive/MyDrive/bonevqa_vlm/<tag>/{ck/, adapter/, test.jsonl, train_log.json}

Run: python vlm_lora_colab.py qwen25vl3b|llavamed [smoke]
"""
import json, math, os, random, sys, time
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset

MODELS = {"qwen25vl3b": "Qwen/Qwen2.5-VL-3B-Instruct", "llavamed": "chaoyinshe/llava-med-v1.5-mistral-7b-hf"}
DIAG = ["osteochondroma", "osteosarcoma", "multiple osteochondromas", "simple bone cyst", "other benign bone tumor",
        "synovial osteochondroma", "giant cell tumor", "osteofibroma", "other malignant bone tumor"]
DATA = Path(os.environ.get("VLM_DATA", "/content/data")); DRIVE = Path(os.environ.get("VLM_OUT", "/content/drive/MyDrive/bonevqa_vlm"))
tag = sys.argv[1]; MODE = sys.argv[2] if len(sys.argv) > 2 else "full"; SMOKE = MODE == "smoke"
# 21/12: Qwen2.5-VL-3B 2 epochs, LLaVA-Med 1 epoch (L4 only; fits one 24 h Colab session)
EPOCHS = int(os.environ.get("VLM_EPOCHS", "1" if tag == "llavamed" else "2"))
CHECK = MODE == "check"  # local logic check on the Mac: base model, one labelled batch + 3 test items, no training
OUT = DRIVE / (tag + ("" if MODE == "full" else "_" + MODE)); OUT.mkdir(parents=True, exist_ok=True)
if CHECK:
    DEV, DT = torch.device("mps"), torch.float16
else:
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "need an Ampere+ GPU (A100/L4); T4 is not supported"
    DEV, DT = torch.device("cuda"), torch.bfloat16
    GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2**30
    print("GPU", torch.cuda.get_device_name(0), round(GPU_GB), "GB", flush=True)
random.seed(42); torch.manual_seed(42)


def rows(n): return [json.loads(l) for l in open(DATA / f"{n}.jsonl")]
def image(p): return Image.open(DATA / "images" / p).convert("RGB")


from transformers import AutoProcessor, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, PeftModel

name = MODELS[tag]
if tag.startswith("qwen"):
    from transformers import Qwen2_5_VLForConditionalGeneration as M
    proc = AutoProcessor.from_pretrained(name, min_pixels=128 * 28 * 28, max_pixels=400 * 28 * 28)
else:
    from transformers import LlavaForConditionalGeneration as M
    proc = AutoProcessor.from_pretrained(name)
tok = proc.tokenizer
END = tok.convert_tokens_to_ids("<|im_end|>") if tag.startswith("qwen") else tok.eos_token_id
PAD = tok.pad_token_id if tok.pad_token_id is not None else END


def prompt(q):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    if getattr(proc, "chat_template", None): return proc.apply_chat_template(msgs, add_generation_prompt=True)
    return f"[INST] <image>\n{q} [/INST]"


def answer_ids(a): return tok(a, add_special_tokens=False)["input_ids"] + [END]


YES, NO = answer_ids("yes")[0], answer_ids("no")[0]; assert YES != NO
print("prompt example:", repr(prompt("Is there a fracture in this X-ray?")), "yes/no ids", YES, NO, flush=True)


def encode(q, im):
    return proc(text=[prompt(q)], images=[im], return_tensors="pt")


def pack(encs, tails, labels_on=True):
    """Concatenate each prompt encoding with its answer tokens; right-pad; merge image tensors."""
    ids, lab = [], []
    for e, t in zip(encs, tails):
        p = e["input_ids"][0].tolist(); ids.append(p + t); lab.append([-100] * len(p) + t)
    L = max(map(len, ids))
    b = dict(input_ids=torch.tensor([x + [PAD] * (L - len(x)) for x in ids]),
             attention_mask=torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids]))
    if labels_on: b["labels"] = torch.tensor([x + [-100] * (L - len(x)) for x in lab])
    b["pixel_values"] = torch.cat([e["pixel_values"] for e in encs])
    if "image_grid_thw" in encs[0]: b["image_grid_thw"] = torch.cat([e["image_grid_thw"] for e in encs])
    if "image_sizes" in encs[0]: b["image_sizes"] = torch.cat([e["image_sizes"] for e in encs])
    return b


class QA(Dataset):
    def __init__(self, r): self.r = r
    def __len__(self): return len(self.r)
    def __getitem__(self, i): return self.r[i]


def collate(batch):
    return pack([encode(b["q"], image(b["img"])) for b in batch], [answer_ids(b["a"]) for b in batch])


if CHECK:  # processor-level check only (no weights): prompts, label masking, batch packing
    tr = rows("train"); b = collate(tr[:3])
    print({k: tuple(v.shape) for k, v in b.items()}, flush=True)
    for i in range(3):
        keep = b["labels"][i][b["labels"][i] != -100].tolist()
        print(repr(tr[i]["q"]), "->", repr(tok.decode(keep)), "| last prompt tokens:", repr(tok.decode(b["input_ids"][i][b["labels"][i] == -100][-6:])))
    print("diag candidates:", [tok.convert_ids_to_tokens(c) for c in [answer_ids(d) for d in DIAG][:2]])
    sys.exit(0)

# ------------------------------------------------------------------ model
model = M.from_pretrained(name, dtype=DT, attn_implementation="sdpa").to(DEV)
targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
done_adapter = (OUT / "adapter" / "adapter_config.json").exists()
if done_adapter:
    model = PeftModel.from_pretrained(model, str(OUT / "adapter")); print("loaded finished adapter", flush=True)
else:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM"))
    lora = [n for n, _ in model.named_modules() if n.endswith("lora_A")]
    assert lora and not any(("visual" in n or "vision" in n or "projector" in n) for n in lora), lora[:5]
    model.print_trainable_parameters()

    train, val = rows("train"), rows("val")[:1000]
    if SMOKE: train, val = train[:64], val[:32]
    bs = 4 if GPU_GB >= 39 else (2 if tag.startswith("qwen") else 1)
    steps_ep = math.ceil(len(train) / 16); total = EPOCHS * steps_ep; ev = max(1, steps_ep // 4)
    args = TrainingArguments(
        output_dir=str(OUT / "ck"), per_device_train_batch_size=bs, per_device_eval_batch_size=bs,
        gradient_accumulation_steps=16 // bs, num_train_epochs=EPOCHS, learning_rate=1e-4, lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.03 * total)), weight_decay=0.0, bf16=True, logging_steps=10,
        eval_strategy="steps", eval_steps=ev, save_strategy="steps", save_steps=ev, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        dataloader_num_workers=4, remove_unused_columns=False, report_to="none", seed=42)
    tr = Trainer(model=model, args=args, train_dataset=QA(train), eval_dataset=QA(val), data_collator=collate)
    resume = any((OUT / "ck").glob("checkpoint-*"))
    print(f"epochs {EPOCHS} train {len(train)} val {len(val)} bs {bs}x{16 // bs} steps {total} eval every {ev} resume={resume}", flush=True)
    t0 = time.time(); tr.train(resume_from_checkpoint=resume or None)
    (OUT / "train_log.json").write_text(json.dumps(dict(epochs=EPOCHS, seconds=time.time() - t0, best=tr.state.best_model_checkpoint,
                                                        best_eval_loss=tr.state.best_metric, log=tr.state.log_history), indent=1))
    model.save_pretrained(str(OUT / "adapter"))
    print("best", tr.state.best_model_checkpoint, tr.state.best_metric, "train min", round((time.time() - t0) / 60), flush=True)

# ------------------------------------------------------------------ test scoring
model.eval(); model.config.use_cache = False
try: model.gradient_checkpointing_disable()
except Exception: pass
CAND = [answer_ids(d) for d in DIAG]


@torch.no_grad()
def score(it):
    im = image(it["img"]); e = encode(it["q"], im)
    if it["task"] != "diagnosis":
        b = {k: v.to(DEV) for k, v in pack([e], [[]], labels_on=False).items()}
        b["pixel_values"] = b["pixel_values"].to(DT)
        lg = model(**b, logits_to_keep=1).logits[0, -1].float()
        return dict(p_yes=float(torch.sigmoid(lg[YES] - lg[NO])), top_is_yn=int(lg.argmax()) in (YES, NO))
    b = {k: v.to(DEV) for k, v in pack([e] * 9, CAND, labels_on=False).items()}
    b["pixel_values"] = b["pixel_values"].to(DT)
    P = e["input_ids"].shape[1]; Lm = max(map(len, CAND))
    lg = model(**b, logits_to_keep=Lm + 1).logits.float().log_softmax(-1)  # positions P-1 .. P+Lm-1
    s = [float(sum(lg[k, j, c[j]] for j in range(len(c)))) for k, c in enumerate(CAND)]
    return dict(scores=s, pred=DIAG[max(range(9), key=lambda k: s[k])])


test = rows("test")
if SMOKE: test = [t for t in test if t["task"] == "fracture"][:5] + [t for t in test if t["task"] == "diagnosis"][:3]
if CHECK: test = [t for t in test if t["task"] == "fracture"][:1] + [t for t in test if t["task"] == "tumor"][:1] + [t for t in test if t["task"] == "diagnosis"][:1]
dest = OUT / "test.jsonl"; done = {json.loads(l)["key"] for l in open(dest)} if dest.exists() else set()
todo = [t for t in test if t["key"] not in done]; t0 = time.time()
with open(dest, "a") as fh:
    for k, it in enumerate(todo):
        fh.write(json.dumps(dict(key=it["key"], task=it["task"], y=it["y"], **score(it))) + "\n")
        if k % 200 == 0: fh.flush(); print("test", k, len(todo), round((time.time() - t0) / (k + 1), 3), "s/it", flush=True)
print("DONE", tag, "test items", len(todo), "min", round((time.time() - t0) / 60, 1), flush=True)
