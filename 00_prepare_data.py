"""Step 0: rebuild Beauty under GPT4Rec's own preprocessing rules (Section 3.1.1)."""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpt4rec.data import (  # noqa: E402
    clean_sequence,
    load_items,
    load_sequences,
    save_json,
    title_ok,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiger-data", default="/data/xulianming/tiger/data")
    ap.add_argument("--out-dir", default="/data/xulianming/gpt4rec/data")
    ap.add_argument("--max-title-chars", type=int, default=400)
    ap.add_argument("--max-len", type=int, default=15)
    ap.add_argument("--min-len", type=int, default=5)
    ap.add_argument("--dedup", choices=["all", "consecutive", "none"], default="all")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_items = load_items(os.path.join(args.tiger_data, "beauty_items.jsonl"))
    raw_seqs = load_sequences(os.path.join(args.tiger_data, "Beauty.txt"))

    valid = {i for i, d in raw_items.items() if title_ok(d.get("title"), args.max_title_chars)}
    dropped_title = len(raw_items) - len(valid)

    stats = {
        "source_users": len(raw_seqs),
        "source_items": len(raw_items),
        "source_interactions": sum(len(s) for s in raw_seqs.values()),
        "items_dropped_bad_title": dropped_title,
        "dedup": args.dedup,
        "max_len": args.max_len,
        "min_len": args.min_len,
    }

    cleaned = {}
    for u, s in raw_seqs.items():
        c = clean_sequence(s, valid, args.max_len, args.dedup)
        if len(c) >= args.min_len:
            cleaned[u] = c

    used = sorted({i for s in cleaned.values() for i in s})
    remap = {old: new for new, old in enumerate(used)}
    items = []
    for old in used:
        d = raw_items[old]
        items.append(
            {
                "item_id": remap[old],
                "asin": d.get("asin"),
                "title": d["title"].strip(),
                "brand": d.get("brand"),
                "categories": d.get("categories") or [],
            }
        )

    users = sorted(cleaned)
    rng = random.Random(args.seed)
    rng.shuffle(users)
    n = len(users)
    n_tr, n_va = int(n * 0.8), int(n * 0.1)
    splits = {
        "train": users[:n_tr],
        "val": users[n_tr : n_tr + n_va],
        "test": users[n_tr + n_va :],
    }
    sequences = {u: [remap[i] for i in cleaned[u]] for u in users}

    lens = [len(s) for s in sequences.values()]
    stats.update(
        {
            "num_users": n,
            "num_items": len(items),
            "num_interactions": sum(lens),
            "avg_len": round(sum(lens) / n, 3),
            "max_len_observed": max(lens),
            "n_train": len(splits["train"]),
            "n_val": len(splits["val"]),
            "n_test": len(splits["test"]),
            "seed": args.seed,
        }
    )

    os.makedirs(args.out_dir, exist_ok=True)
    save_json(items, os.path.join(args.out_dir, "items.json"))
    save_json(sequences, os.path.join(args.out_dir, "sequences.json"))
    save_json(splits, os.path.join(args.out_dir, "splits.json"))
    save_json(stats, os.path.join(args.out_dir, "stats.json"))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()