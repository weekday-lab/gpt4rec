"""Rank-based multi-query fusion (Section 2.2) and metrics (Section 3.1.2)."""
import numpy as np


def combine_queries(ranked_lists, scores, K, m):
    """queries ordered by generation score; take K/m fresh items from each."""
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    per_q = max(1, K // m)
    picked, seen = [], set()
    for qi in order[:m]:
        added = 0
        for item in ranked_lists[qi]:
            if item in seen:
                continue
            picked.append(int(item))
            seen.add(item)
            added += 1
            if added >= per_q or len(picked) >= K:
                break
        if len(picked) >= K:
            break
    if len(picked) < K:
        for qi in order[:m]:
            for item in ranked_lists[qi]:
                if item in seen:
                    continue
                picked.append(int(item))
                seen.add(item)
                if len(picked) >= K:
                    break
            if len(picked) >= K:
                break
    return picked[:K]


def jaccard(a, b):
    if not a and not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def diversity_at_k(rec_cats, K):
    n = min(K, len(rec_cats))
    if n < 2:
        return 0.0
    total = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            total += jaccard(rec_cats[i], rec_cats[j])
    return 1.0 - total / (n * (n - 1))


def coverage_at_k(rec_cats, hist_cats):
    hist = set().union(*hist_cats) if hist_cats else set()
    if not hist:
        return 0.0
    rec = set().union(*rec_cats) if rec_cats else set()
    return len(rec & hist) / len(hist)


def recall_at_k(rec, target, K):
    return 1.0 if target in rec[:K] else 0.0