"""Decode-hyperparameter sweep on the validation split (extension, not a paper step).

Loads the model and BM25 index once, then screens decoding configs on val users.
Selection happens on val only; the chosen config is afterwards run on the full test
split by 02_generate_queries.py + 04_evaluate.py.
"""
import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpt4rec.bm25 import BM25  # noqa: E402
from gpt4rec.data import build_prompt, load_json  # noqa: E402
from gpt4rec.metrics import combine_queries, recall_at_k  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/data/xulianming/gpt4rec/data")
    ap.add_argument("--model", required=True)
    ap.add_argument("--bm25", required=True, help="grid json supplying k1/b")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--beams", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=60)
    ap.add_argument("--configs", required=True, help="JSON list of {lp,maxlen,groups,div}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="cfg")
    args = ap.parse_args()

    cfgs = json.loads(args.configs)
    items = load_json(os.path.join(args.data_dir, "items.json"))
    titles = [it["title"] for it in items]
    sequences = load_json(os.path.join(args.data_dir, "sequences.json"))
    splits = load_json(os.path.join(args.data_dir, "splits.json"))
    users = splits[args.split][: args.limit] if args.limit else splits[args.split]

    best = load_json(args.bm25)["best"]
    bm25 = BM25(titles)
    bm25.set_params(best["k1"], best["b"])
    print(f"BM25 k1={best['k1']} b={best['b']} docs={bm25.n_docs}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.config.pad_token_id = tok.eos_token_id
    model.eval().cuda()
    print(f"model={args.model} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M "
          f"users={len(users)} beams={args.beams} configs={len(cfgs)}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    outdir = os.path.dirname(args.out)
    rows = []
    t_all = time.time()
    for ci, c in enumerate(cfgs):
        lp = float(c.get("lp", 1.0))
        maxlen = int(c.get("maxlen", 32))
        groups = int(c.get("groups", 1))
        dpen = float(c.get("div", 0.0))
        if args.beams % groups:
            raise SystemExit(f"beams {args.beams} not divisible by groups {groups}")

        prompts, targets = [], []
        for u in users:
            seq = sequences[str(u)]
            hist = [titles[i] for i in seq[:-1]]
            while len(tok(build_prompt(hist))["input_ids"]) > args.max_len - maxlen and hist:
                hist = hist[1:]
            prompts.append(build_prompt(hist))
            targets.append(seq[-1])

        results = {}
        t0 = time.time()
        for s in range(0, len(prompts), args.batch_size):
            chunk = prompts[s : s + args.batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                      max_length=args.max_len - maxlen)
            enc = {k: v.cuda() for k, v in enc.items()}
            plen = enc["input_ids"].shape[1]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                gen = model.generate(
                    **enc, do_sample=False,
                    num_beams=args.beams, num_return_sequences=args.beams,
                    max_new_tokens=maxlen, min_new_tokens=4,
                    early_stopping=True, length_penalty=lp,
                    num_beam_groups=groups, diversity_penalty=dpen,
                    output_scores=True, return_dict_in_generate=True,
                    pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
                )
            seqs = gen.sequences[:, plen:].cpu()
            scores = gen.sequences_scores.float().cpu().tolist()
            texts = tok.batch_decode(seqs, skip_special_tokens=True)
            for bi, u in enumerate(users[s : s + len(chunk)]):
                results[str(u)] = {
                    "target": targets[s + bi],
                    "queries": [q.strip() for q in texts[bi * args.beams : (bi + 1) * args.beams]],
                    "scores": scores[bi * args.beams : (bi + 1) * args.beams],
                }
            done = s + len(chunk)
            if (s // args.batch_size) % 200 == 0:
                el = time.time() - t0
                ups = done / el
                print(f"  cfg{ci} {done}/{len(prompts)} {ups:.2f} user/s "
                      f"ETA {(len(prompts)-done)/max(ups,1e-9)/60:.1f}min", flush=True)
        gen_min = (time.time() - t0) / 60

        qpath = os.path.join(outdir, f"{args.tag}{ci}_val_m{args.beams}.json")
        with open(qpath, "w") as f:
            json.dump({"config": {"lp": lp, "maxlen": maxlen, "groups": groups, "div": dpen,
                                  "beams": args.beams, "model": args.model, "split": args.split,
                                  "limit": len(users)}, "results": results}, f)

        flat, spans = [], []
        for u in users:
            r = results[str(u)]
            spans.append((len(flat), len(r["queries"])))
            flat.extend(r["queries"])
        idx, _ = bm25.search(flat, args.topk)
        hits = {20: [], 40: []}
        for i, u in enumerate(users):
            st, n = spans[i]
            r = results[str(u)]
            for K in (20, 40):
                rec = combine_queries(idx[st : st + n], r["scores"], K, args.beams)
                hits[K].append(recall_at_k(rec, r["target"], K))

        nq, single, cap, lens, pref = 0, 0, 0, [], []
        for u in users:
            qs = results[str(u)]["queries"]
            pref.append(len(set(" ".join(q.lower().split()[:3]) for q in qs)))
            for q in qs:
                nq += 1
                body = q[:-1] if q.endswith(".") else q
                if ". " not in body:
                    single += 1
                L = len(tok(q)["input_ids"])
                lens.append(L)
                if L >= maxlen:
                    cap += 1
        row = {
            "cfg": ci, "lp": lp, "maxlen": maxlen, "groups": groups, "div": dpen,
            "n_users": len(users), "beams": args.beams,
            "R@20": sum(hits[20]) / len(hits[20]), "R@40": sum(hits[40]) / len(hits[40]),
            "tok_mean": sum(lens) / len(lens), "at_cap": cap / nq, "single": single / nq,
            "uniq_3word_prefix": sum(pref) / len(pref),
            "gen_min": round(gen_min, 2), "queries_file": qpath,
        }
        rows.append(row)
        print("CFG " + json.dumps(row), flush=True)
        with open(args.out, "w") as f:
            json.dump({"bm25": {"k1": best["k1"], "b": best["b"]}, "split": args.split,
                       "n_users": len(users), "rows": rows}, f, indent=2)

    bestrow = max(rows, key=lambda r: r["R@40"])
    print("BEST " + json.dumps(bestrow), flush=True)
    print(f"SWEEP_DONE {len(rows)} configs in {(time.time()-t_all)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()