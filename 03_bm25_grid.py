"""Step 3: grid-search BM25 k1 / b on validation queries (Section 2.3)."""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpt4rec.bm25 import BM25  # noqa: E402
from gpt4rec.data import load_json  # noqa: E402
from gpt4rec.metrics import combine_queries, recall_at_k  # noqa: E402


def evaluate(bm25, results, combos, topk):
    users = list(results)
    flat_q, spans = [], []
    for u in users:
        r = results[u]
        spans.append((len(flat_q), len(r["queries"])))
        flat_q.extend(r["queries"])
    idx, _ = bm25.search(flat_q, topk)
    out = {}
    for K, m in combos:
        hits = 0
        for i, u in enumerate(users):
            s, n = spans[i]
            lists = idx[s : s + min(m, n)]
            rec = combine_queries(lists, results[u]["scores"][: min(m, n)], K, min(m, n))
            hits += recall_at_k(rec, results[u]["target"], K)
        out[f"R@{K}_m{m}"] = hits / len(users)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/data/xulianming/gpt4rec/data")
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k1", default="0,0.3,0.6,0.9,1.2,1.5,1.8,2.1,2.4,2.7,3.0")
    ap.add_argument("--b", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    ap.add_argument("--topk", type=int, default=60)
    args = ap.parse_args()

    items = load_json(os.path.join(args.data_dir, "items.json"))
    q = json.load(open(args.queries))
    results = q["results"]
    m = q["config"]["beams"]
    combos = [(K, m) for K in (10, 20, 40) if K >= m]
    print(f"val users={len(results)} beams={m} combos={combos}", flush=True)

    bm25 = BM25([it["title"] for it in items])
    print(f"BM25 docs={bm25.n_docs} terms={bm25.n_terms} avg_len={bm25.avg_len:.1f}", flush=True)

    k1s = [float(x) for x in args.k1.split(",")]
    bs = [float(x) for x in args.b.split(",")]
    grid, best = [], None
    t0 = time.time()
    for i, (k1, b) in enumerate(itertools.product(k1s, bs)):
        bm25.set_params(k1, b)
        r = evaluate(bm25, results, combos, args.topk)
        obj = float(np.mean(list(r.values())))
        grid.append({"k1": k1, "b": b, "objective": obj, **r})
        if best is None or obj > best["objective"]:
            best = grid[-1]
        if i % 10 == 0:
            el = time.time() - t0
            print(
                f"{i+1}/{len(k1s)*len(bs)} k1={k1} b={b} obj={obj:.5f} "
                f"best={best['objective']:.5f} elapsed {el/60:.1f}min "
                f"ETA {el/(i+1)*(len(k1s)*len(bs)-i-1)/60:.1f}min",
                flush=True,
            )
    grid.sort(key=lambda x: -x["objective"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"best": best, "grid": grid, "n_val_users": len(results)}, f, indent=2)
    print("BEST " + json.dumps(best), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()