"""Data preparation for GPT4Rec (arXiv:2304.03879v1) on Amazon Beauty."""
import json
import os
import re

PROMPT_HEAD = "Previously, the customer has bought:\n"
PROMPT_TAIL = "\nIn the future, the customer wants to buy"

BAD_TITLES = {"", "unknown", "nan", "none", "null"}


def load_items(path):
    items = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            items[int(d["item_id"])] = d
    return items


def title_ok(title, max_chars=400):
    t = (title or "").strip()
    if t.lower() in BAD_TITLES:
        return False
    return len(t) <= max_chars


def load_sequences(path):
    seqs = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            seqs[int(parts[0])] = [int(x) for x in parts[1:]]
    return seqs


def clean_sequence(seq, valid_items, max_len=15, dedup="all"):
    out = []
    for i in seq:
        if i not in valid_items:
            continue
        if dedup == "all":
            if i in out:
                continue
        elif dedup == "consecutive":
            if out and out[-1] == i:
                continue
        out.append(i)
    return out[-max_len:]


def build_prompt(titles):
    body = ". ".join(t.rstrip(". ") for t in titles)
    return PROMPT_HEAD + body + "." + PROMPT_TAIL


def categories_of(item, level=None):
    cats = set()
    for path in item.get("categories") or []:
        if not path:
            continue
        if level == -1:
            p = path[-1:]
        elif level == -2:
            cats.update(path)
            continue
        elif level:
            p = path[:level]
        else:
            p = path
        cats.add(" > ".join(p))
    return cats


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def load_json(path):
    with open(path) as f:
        return json.load(f)


_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _WORD.findall((text or "").lower())