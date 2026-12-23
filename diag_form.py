import json, statistics as st
from transformers import AutoTokenizer
root = "/data/xulianming/gpt4rec"
tok = AutoTokenizer.from_pretrained(root + "/models/gpt2")
LEAK = ["in the future", "previously, the customer", "the customer has bought", "wants to buy"]
def load(p):
    return json.load(open(p))["results"]
def stats(m):
    u = load(f"{root}/results_eos/test_m{m}.json")
    n=per=single=leak=eos=cap=0; lens=[]
    for k, rec in u.items():
        for q in rec["queries"]:
            n += 1; s = q.strip(); low = s.lower()
            if s.endswith("."): per += 1
            body = s[:-1] if s.endswith(".") else s
            if ". " not in body: single += 1
            if any(x in low for x in LEAK): leak += 1
            if "<|endoftext|>" in q: eos += 1
            L = len(tok(s)["input_ids"]); lens.append(L)
            if L >= 32: cap += 1
    print(f"EOS m={m}: n={n} period={per/n:.3%} single={single/n:.3%} leak={leak/n:.3%} eos_visible={eos/n:.3%} tok_mean={st.mean(lens):.1f} at32cap={cap/n:.3%}", flush=True)
for m in [5,10,20,40]: stats(m)
u = load(f"{root}/results_eos/test_m40.json")
u20 = load(f"{root}/results_eos/test_m20.json")
uniq=[]; pref=[]; ov=[]
for k, rec in u.items():
    qs=[q.strip() for q in rec["queries"]]
    uniq.append(len(set(qs)))
    pref.append(len(set(" ".join(q.lower().split()[:3]) for q in qs)))
    ov.append(len(set(qs) & set(q.strip() for q in u20[k]["queries"])))
print(f"EOS m=40 uniq_str={st.mean(uniq):.2f} uniq_3word_prefix={st.mean(pref):.2f} overlap_m20={st.mean(ov):.2f}/20", flush=True)
print("FORM_DONE", flush=True)
