"""Step 1: fine-tune GPT-2 on the query-generation corpus (Section 2.3 / 3.1.4)."""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpt4rec.data import build_prompt, load_json  # noqa: E402


class Corpus(Dataset):
    def __init__(self, texts, tok, max_len):
        self.ids = [tok(t, truncation=True, max_length=max_len)["input_ids"] for t in texts]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i]


def collate(batch, pad_id):
    n = max(len(x) for x in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, x in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        mask[i, : len(x)] = 1
    labels = ids.clone()
    labels[mask == 0] = -100
    return ids, mask, labels


def make_texts(users, sequences, titles, tok, max_len, append_eos=False):
    texts, trimmed = [], 0
    suffix = tok.eos_token if append_eos else ""
    for u in users:
        seq = sequences[str(u)]
        hist = [titles[i] for i in seq[:-1]]
        target = titles[seq[-1]]
        while True:
            t = build_prompt(hist) + " " + target + suffix
            if len(tok(t)["input_ids"]) <= max_len or not hist:
                break
            hist = hist[1:]
            trimmed += 1
        texts.append(t)
    return texts, trimmed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/data/xulianming/gpt4rec/data")
    ap.add_argument("--model", default="/data/xulianming/gpt4rec/models/gpt2")
    ap.add_argument("--out-dir", default="/data/xulianming/gpt4rec/outputs/gpt2_ft")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", default="fp16", choices=["fp16", "no"])
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--append-eos", action="store_true", help="append EOS to each training text so the model learns to stop after the target title")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    items = load_json(os.path.join(args.data_dir, "items.json"))
    titles = [it["title"] for it in items]
    sequences = load_json(os.path.join(args.data_dir, "sequences.json"))
    splits = load_json(os.path.join(args.data_dir, "splits.json"))

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    pad_id = tok.eos_token_id

    train_texts, trimmed = make_texts(splits["train"], sequences, titles, tok, args.max_len, args.append_eos)
    val_texts, _ = make_texts(splits["val"], sequences, titles, tok, args.max_len, args.append_eos)
    print(f"train={len(train_texts)} val={len(val_texts)} trimmed_history={trimmed} append_eos={args.append_eos}", flush=True)
    print(f"last train text tail: {train_texts[0][-80:]!r}", flush=True)
    lens = [len(tok(t)["input_ids"]) for t in train_texts]
    print(
        f"token len mean={sum(lens)/len(lens):.1f} max={max(lens)} p95={sorted(lens)[int(len(lens)*0.95)]}",
        flush=True,
    )

    train_ds = Corpus(train_texts, tok, args.max_len)
    val_ds = Corpus(val_texts, tok, args.max_len)
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, pad_id),
        num_workers=2,
        drop_last=False,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate(b, pad_id),
        num_workers=2,
    )

    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.config.pad_token_id = pad_id
    model.config.use_cache = False
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
    model.cuda()
    n_all = sum(p.numel() for p in model.parameters())
    print(f"model={args.model} class={model.__class__.__name__} params={n_all/1e6:.1f}M "
          f"grad_checkpoint={args.grad_checkpoint}", flush=True)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        low = n.lower()
        (no_decay if p.ndim < 2 or "ln" in low or "norm" in low else decay).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    steps_per_epoch = math.ceil(len(train_dl) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, args.warmup, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp == "fp16")
    print(
        f"micro/epoch={len(train_dl)} accum={args.grad_accum} "
        f"opt steps/epoch={steps_per_epoch} total={total_steps}",
        flush=True,
    )

    history = []
    step = 0
    micro = 0
    t_start = time.time()
    opt.zero_grad(set_to_none=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        run_loss, run_n, t_ep = 0.0, 0, time.time()
        n_batches = len(train_dl)
        for bi, (ids, mask, labels) in enumerate(train_dl):
            ids, mask, labels = ids.cuda(), mask.cuda(), labels.cuda()
            with torch.amp.autocast("cuda", enabled=args.amp == "fp16", dtype=torch.float16):
                out = model(input_ids=ids, attention_mask=mask, labels=labels)
            scaler.scale(out.loss / args.grad_accum).backward()
            micro += 1
            run_loss += out.loss.item()
            run_n += 1
            if (bi + 1) % args.grad_accum == 0 or (bi + 1) == n_batches:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    el = time.time() - t_start
                    sps = step / el
                    eta = (total_steps - step) / sps
                    print(
                        f"ep {ep} step {step}/{total_steps} loss {run_loss/run_n:.4f} "
                        f"lr {sched.get_last_lr()[0]:.2e} {sps:.2f} step/s "
                        f"elapsed {el/60:.1f}min ETA {eta/60:.1f}min",
                        flush=True,
                    )
                    run_loss, run_n = 0.0, 0

        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for ids, mask, labels in val_dl:
                ids, mask, labels = ids.cuda(), mask.cuda(), labels.cuda()
                with torch.amp.autocast("cuda", enabled=args.amp == "fp16", dtype=torch.float16):
                    o = model(input_ids=ids, attention_mask=mask, labels=labels)
                vl += o.loss.item()
                vn += 1
        rec = {
            "epoch": ep,
            "step": step,
            "val_loss": vl / max(vn, 1),
            "epoch_sec": round(time.time() - t_ep, 1),
            "elapsed_sec": round(time.time() - t_start, 1),
        }
        history.append(rec)
        print("VAL " + json.dumps(rec), flush=True)
        with open(os.path.join(args.out_dir, "train_history.json"), "w") as f:
            json.dump(history, f, indent=2)

        if ep % args.save_every == 0 or ep == args.epochs:
            d = os.path.join(args.out_dir, f"epoch{ep:02d}")
            model.config.use_cache = True
            model.save_pretrained(d, safe_serialization=True)
            tok.save_pretrained(d)
            model.config.use_cache = False
            print(f"saved {d}", flush=True)

    print(f"DONE total {(time.time()-t_start)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()