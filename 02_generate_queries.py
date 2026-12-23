"""Step 2: multi-query beam-search generation (Section 2.1)."""
import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpt4rec.data import build_prompt, load_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/data/xulianming/gpt4rec/data")
    ap.add_argument("--model", required=True, help="fine-tuned checkpoint dir")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="0 = all users of the split")
    ap.add_argument("--beams", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--min-new-tokens", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4, help="users per batch")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--out", required=True)
    ap.add_argument("--amp", default="fp16", choices=["fp16", "no"])
    ap.add_argument("--length-penalty", type=float, default=1.0)
    ap.add_argument("--num-beam-groups", type=int, default=1)
    ap.add_argument("--diversity-penalty", type=float, default=0.0)
    args = ap.parse_args()

    if args.beams % args.num_beam_groups:
        raise SystemExit("--beams must be divisible by --num-beam-groups")

    items = load_json(os.path.join(args.data_dir, "items.json"))
    titles = [it["title"] for it in items]
    sequences = load_json(os.path.join(args.data_dir, "sequences.json"))
    splits = load_json(os.path.join(args.data_dir, "splits.json"))
    users = splits[args.split]
    if args.limit:
        users = users[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.config.pad_token_id = tok.eos_token_id
    model.eval().cuda()

    prompts, targets = [], []
    for u in users:
        seq = sequences[str(u)]
        hist = [titles[i] for i in seq[:-1]]
        while len(tok(build_prompt(hist))["input_ids"]) > args.max_len - args.max_new_tokens and hist:
            hist = hist[1:]
        prompts.append(build_prompt(hist))
        targets.append(seq[-1])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results = {}
    t0 = time.time()
    done = 0
    for s in range(0, len(prompts), args.batch_size):
        chunk = prompts[s : s + args.batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_len - args.max_new_tokens)
        enc = {k: v.cuda() for k, v in enc.items()}
        plen = enc["input_ids"].shape[1]
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=args.amp == "fp16", dtype=torch.float16):
            gen = model.generate(
                **enc,
                do_sample=False,
                num_beams=args.beams,
                num_return_sequences=args.beams,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                early_stopping=True,
                length_penalty=args.length_penalty,
                num_beam_groups=args.num_beam_groups,
                diversity_penalty=args.diversity_penalty,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
            )
        seqs = gen.sequences[:, plen:].cpu()
        scores = gen.sequences_scores.float().cpu().tolist()
        texts = tok.batch_decode(seqs, skip_special_tokens=True)
        for bi, u in enumerate(users[s : s + len(chunk)]):
            qs = texts[bi * args.beams : (bi + 1) * args.beams]
            ss = scores[bi * args.beams : (bi + 1) * args.beams]
            results[str(u)] = {
                "target": targets[s + bi],
                "queries": [q.strip() for q in qs],
                "scores": ss,
            }
        done += len(chunk)
        if (s // args.batch_size) % 20 == 0 or done == len(prompts):
            el = time.time() - t0
            ups = done / el
            eta = (len(prompts) - done) / max(ups, 1e-9)
            print(
                f"{done}/{len(prompts)} users  {ups:.2f} user/s  "
                f"elapsed {el/60:.1f}min  ETA {eta/60:.1f}min",
                flush=True,
            )
            with open(args.out, "w") as f:
                json.dump({"config": vars(args), "results": results}, f)

    with open(args.out, "w") as f:
        json.dump({"config": vars(args), "results": results}, f)
    print(f"DONE {len(results)} users in {(time.time()-t0)/60:.1f}min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()