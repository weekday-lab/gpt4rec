"""Step 4: full-catalog evaluation - Recall / Diversity / Coverage (Section 3.1.2)."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpt4rec.bm25 import BM25  # noqa: E402
from gpt4rec.data import categories_of, load_json  # noqa: E402
from gpt4rec.metrics import combine_queries, coverage_at_k, diversity_at_k, recall_at_k  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/data/xulianming/gpt4rec/data")
    ap.add_argument("--queries", nargs="+", required=True, help="one json per beam count")
    ap.add_argument("--bm25", required=True, help="grid-search json from step 3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=60)
    ap.add_argument("--cat-level", type=int, default=2, help="category granularity for Div/Cov")
    args = ap.parse_args()

    items = load_json(os.path.join(args.data_dir, "items.json"))
    sequences = load_json(os.path.join(args.data_dir, "sequences.json"))
    best = load_json(args.bm25)["best"]
    k1, b = best["k1"], best["b"]
    cats = [categories_of(it, args.cat_level) for it in items]
    cats_full = [categories_of(it) for it in items]

    bm25 = BM25([it["title"] for it in items])
    bm25.set_params(k1, b)
    print(f"BM25 k1={k1} b={b} docs={bm25.n_docs}", flush=True)

    table = {}
    t0 = time.time()
    for path in args.queries:
        q = json.load(open(path))
        results = q["results"]
        m = q["config"]["beams"]
        users = list(results)
        flat, spans = [], []
        for u in users:
            spans.append((len(flat), len(results[u]["queries"])))
            flat.extend(results[u]["queries"])
        idx, _ = bm25.search(flat, args.topk)
        print(f"m={m}: searched {len(flat)} queries for {len(users)} users "
              f"({(time.time()-t0)/60:.1f}min)", flush=True)
        for K in (5, 10, 20, 40):
            if K < m:
                continue
            rec_hits, div, cov, div_f, cov_f = [], [], [], [], []
            for i, u in enumerate(users):
                s, n = spans[i]
                lists = idx[s : s + n]
                rec = combine_queries(lists, results[u]["scores"], K, m)
                rec_hits.append(recall_at_k(rec, results[u]["target"], K))
                rc = [cats[j] for j in rec]
                hist = [cats[j] for j in sequences[u][:-1]]
                div.append(diversity_at_k(rc, K))
                cov.append(coverage_at_k(rc, hist))
                rf = [cats_full[j] for j in rec]
                hf = [cats_full[j] for j in sequences[u][:-1]]
                div_f.append(diversity_at_k(rf, K))
                cov_f.append(coverage_at_k(rf, hf))
            key = f"K{K}_m{m}"
            table[key] = {
                "K": K, "m": m, "n_users": len(users),
                "recall": sum(rec_hits) / len(rec_hits),
                "diversity": sum(div) / len(div),
                "coverage": sum(cov) / len(cov),
                "diversity_fullpath": sum(div_f) / len(div_f),
                "coverage_fullpath": sum(cov_f) / len(cov_f),
            }
            print(f"{key}: " + json.dumps(table[key]), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(
            {"bm25": {"k1": k1, "b": b}, "cat_level": args.cat_level,
             "n_items": len(items), "metrics": table},
            f, indent=2,
        )
    print(f"DONE {(time.time()-t0)/60:.1f}min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()