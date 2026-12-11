"""v2: fine-tuned biomedical BERT, flat or 2-step hierarchical.

Architecture: one shared encoder ([CLS] vector) with two heads
  category head  (H -> C)   trained with CE(category)                       [hier only]
  disease head   (H -> D)   hier: CE over the diseases of the GOLD category  = P(disease | category)
                            flat: CE over all D diseases
Inference (hier) uses src.hierarchy exactly like v1: score(d) = P(cat(d)) * P(d | cat(d)).

Notes longer than max_len use head+tail truncation (first 128 tokens + the end of the note).

Usage (Colab GPU):
  python -m src.v2_bert --variant hier --out models/v2/hier
  python -m src.v2_bert --variant flat --out models/v2/flat
CPU smoke test (Docker):
  python -m src.v2_bert --variant hier --subset 300 --max_steps 5 --bs 4 --max_len 128 --out models/v2/smoke
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src import config
from src.data import label_space, load_split
from src.hierarchy import category_probs_from_diseases, conditional_softmax, hard_scores, soft_scores


# ---------------------------------------------------------------- data
def encode_head_tail(tok, texts, max_len, head=config.BERT_HEAD_TOKENS):
    body = max_len - 2
    head = min(head, body)
    ids = tok(list(texts), add_special_tokens=False, truncation=False)["input_ids"]
    out = []
    for x in ids:
        if len(x) > body:
            x = x[:head] + x[len(x) - (body - head):]
        out.append([tok.cls_token_id] + x + [tok.sep_token_id])   # BERT-style [CLS] ... [SEP]
    return out


class NotesDataset(Dataset):
    def __init__(self, input_ids, labels=None, cats=None):
        self.ids, self.labels, self.cats = input_ids, labels, cats

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        item = {"input_ids": self.ids[i]}
        if self.labels is not None:
            item["label"], item["cat"] = int(self.labels[i]), int(self.cats[i])
        return item


def collate(pad_id):
    def fn(batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, :len(b["input_ids"])] = torch.tensor(b["input_ids"])
            mask[i, :len(b["input_ids"])] = 1
        out = {"input_ids": ids, "attention_mask": mask}
        if "label" in batch[0]:
            out["label"] = torch.tensor([b["label"] for b in batch])
            out["cat"] = torch.tensor([b["cat"] for b in batch])
        return out
    return fn


# ---------------------------------------------------------------- model
class HierClassifier(nn.Module):
    def __init__(self, encoder, n_cats, n_dis, dis2cat, flat=False, dropout=0.1):
        super().__init__()
        self.encoder, self.flat = encoder, flat
        h = encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.cat_head = nn.Linear(h, n_cats)
        self.dis_head = nn.Linear(h, n_dis)
        # cat_mask[c, d] = True if disease d belongs to category c
        mask = torch.zeros(n_cats, n_dis, dtype=torch.bool)
        mask[torch.as_tensor(dis2cat), torch.arange(n_dis)] = True
        self.register_buffer("cat_mask", mask, persistent=False)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        h = self.drop(h)
        return self.cat_head(h), self.dis_head(h)

    def loss(self, cat_logits, dis_logits, cat, label, dis_weight=None):
        if self.flat:
            return F.cross_entropy(dis_logits, label, weight=dis_weight)
        masked = dis_logits.masked_fill(~self.cat_mask[cat], torch.finfo(dis_logits.dtype).min)
        return F.cross_entropy(cat_logits, cat) + F.cross_entropy(masked, label, weight=dis_weight)


# ---------------------------------------------------------------- train
def run_inference(model, loader, device, amp):
    model.eval()
    cat_out, dis_out = [], []
    with torch.no_grad():
        for b in loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                c, d = model(b["input_ids"].to(device), b["attention_mask"].to(device))
            cat_out.append(c.float().cpu())
            dis_out.append(d.float().cpu())
    return torch.cat(cat_out).numpy(), torch.cat(dis_out).numpy()


def to_systems(cat_logits, dis_logits, dis2cat, n_cats, flat, prefix="v2"):
    if flat:
        p = torch.softmax(torch.from_numpy(dis_logits), 1).numpy()
        return {f"{prefix}-flat": (category_probs_from_diseases(p, dis2cat, n_cats), p)}
    p_cat = torch.softmax(torch.from_numpy(cat_logits), 1).numpy()
    p_cond = conditional_softmax(dis_logits, dis2cat, n_cats)
    return {f"{prefix}-hier": (p_cat, soft_scores(p_cat, p_cond, dis2cat)),
            f"{prefix}-hier-hard": (p_cat, hard_scores(p_cat, p_cond, dis2cat))}


def train(args):
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    flat = args.variant == "flat"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    diseases, cats, dis2cat = label_space()
    tr, va = load_split("train"), load_split("val")
    if args.subset:
        tr = tr.sample(min(args.subset, len(tr)), random_state=config.SEED)
        va = va.sample(min(max(args.subset // 5, 50), len(va)), random_state=config.SEED)

    tok = AutoTokenizer.from_pretrained(args.model_name)
    t0 = time.time()
    tr_ids = encode_head_tail(tok, tr["text"], args.max_len)
    va_ids = encode_head_tail(tok, va["text"], args.max_len)
    print(f"[v2] tokenised train {len(tr_ids):,} / val {len(va_ids):,} in {time.time()-t0:.0f}s  device={device}")

    ytr = tr["label"].to_numpy()
    tr_ds = NotesDataset(tr_ids, ytr, dis2cat[ytr])
    va_ds = NotesDataset(va_ids, va["label"].to_numpy(), dis2cat[va["label"].to_numpy()])
    tr_dl = DataLoader(tr_ds, batch_size=args.bs, shuffle=True, collate_fn=collate(tok.pad_token_id),
                       num_workers=2 if amp else 0)
    va_dl = DataLoader(va_ds, batch_size=args.bs * 2, collate_fn=collate(tok.pad_token_id))

    model = HierClassifier(AutoModel.from_pretrained(args.model_name), len(cats), len(diseases),
                           dis2cat, flat=flat).to(device)
    dis_weight = None
    if args.class_weighted:
        counts = np.bincount(ytr, minlength=len(diseases)).astype(float)
        w = 1.0 / np.sqrt(np.maximum(counts, 1))
        dis_weight = torch.tensor(w / w.mean(), dtype=torch.float, device=device)

    head_params = list(model.cat_head.parameters()) + list(model.dis_head.parameters())
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=0.01)
    steps_per_epoch = math.ceil(len(tr_dl) / args.grad_accum)
    total = args.max_steps or steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler(enabled=amp)

    best, step, history = -1.0, 0, []
    for epoch in range(args.epochs):
        model.train()
        t_ep, run_loss = time.time(), 0.0
        for i, b in enumerate(tr_dl):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                c, d = model(b["input_ids"].to(device), b["attention_mask"].to(device))
            loss = model.loss(c.float(), d.float(), b["cat"].to(device), b["label"].to(device), dis_weight)
            scaler.scale(loss / args.grad_accum).backward()
            run_loss += loss.item()
            if (i + 1) % args.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % args.log_every == 0:
                    print(f"[v2] epoch {epoch+1} step {step}/{total} loss {run_loss/(i+1):.4f} "
                          f"({time.time()-t_ep:.0f}s)", flush=True)
                if args.max_steps and step >= args.max_steps:
                    break
        cl, dl = run_inference(model, va_dl, device, amp)
        name, (p_cat, scores) = next(iter(to_systems(cl, dl, dis2cat, len(cats), flat).items()))
        yva = va["label"].to_numpy()
        val = {"epoch": epoch + 1, "step": step, "train_loss": run_loss / max(1, i + 1),
               "val_top1": float((scores.argmax(1) == yva).mean()),
               "val_top5": float((np.argsort(-scores, 1)[:, :5] == yva[:, None]).any(1).mean()),
               "val_category_acc": float((p_cat.argmax(1) == dis2cat[yva]).mean())}
        history.append(val)
        print(f"[v2] {json.dumps(val)}", flush=True)
        if val["val_top1"] > best:
            best = val["val_top1"]
            save(model, tok, out, args, diseases, cats, dis2cat, history)
            print(f"[v2] saved best model -> {out}")
        if args.max_steps and step >= args.max_steps:
            break
    (out / "history.json").write_text(json.dumps(history, indent=2))


def save(model, tok, out, args, diseases, cats, dis2cat, history):
    model.encoder.save_pretrained(out / "encoder")
    tok.save_pretrained(out / "encoder")
    torch.save({"cat_head": model.cat_head.state_dict(), "dis_head": model.dis_head.state_dict()},
               out / "heads.pt")
    meta = {"variant": args.variant, "base_model": args.model_name, "max_len": args.max_len,
            "diseases": diseases, "cats": cats, "dis2cat": [int(x) for x in dis2cat], "history": history}
    (out / "meta.json").write_text(json.dumps(meta))


# ---------------------------------------------------------------- inference
_CACHE = {}


def load(model_dir):
    if model_dir not in _CACHE:
        d = Path(model_dir)
        meta = json.loads((d / "meta.json").read_text())
        dis2cat = np.array(meta["dis2cat"])
        model = HierClassifier(AutoModel.from_pretrained(d / "encoder"), len(meta["cats"]),
                               len(meta["diseases"]), dis2cat, flat=meta["variant"] == "flat")
        heads = torch.load(d / "heads.pt", map_location="cpu")
        model.cat_head.load_state_dict(heads["cat_head"])
        model.dis_head.load_state_dict(heads["dis_head"])
        _CACHE[model_dir] = (model, AutoTokenizer.from_pretrained(d / "encoder"), meta, dis2cat)
    return _CACHE[model_dir]


def predict_scores(texts, model_dir, bs=16):
    model, tok, meta, dis2cat = load(model_dir)
    _, cats, cur_d2c = label_space()
    assert list(cur_d2c) == list(dis2cat), "label space changed since this model was trained"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    ids = encode_head_tail(tok, texts, meta["max_len"])
    dl = DataLoader(NotesDataset(ids), batch_size=bs, collate_fn=collate(tok.pad_token_id))
    cl, dlog = run_inference(model, dl, device, device.type == "cuda")
    return to_systems(cl, dlog, dis2cat, len(meta["cats"]), meta["variant"] == "flat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["hier", "flat"], default="hier")
    ap.add_argument("--model_name", default=config.BERT_MODEL)
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--max_len", type=int, default=config.BERT_MAX_LEN)
    ap.add_argument("--class_weighted", action="store_true")
    ap.add_argument("--subset", type=int, default=0, help="train on a random subset (smoke test)")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=100)
    a = ap.parse_args()
    a.out = a.out or str(config.MODELS / "v2" / a.variant)
    if a.max_steps:
        a.log_every = 1
    train(a)
