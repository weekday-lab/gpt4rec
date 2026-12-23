import json,sys,re,os,time
sys.path.insert(0,"/data/xulianming/gpt4rec")
os.chdir("/data/xulianming/gpt4rec")
from gpt4rec.bm25 import BM25
from gpt4rec.metrics import combine_queries, recall_at_k
items=json.load(open("data/items.json")); titles=[i["title"] for i in items]
bm=BM25(titles); g=json.load(open("results/bm25_grid.json"))["best"]; bm.set_params(g["k1"],g["b"])
def cut_nl(q): return q.split("\n")[0]
def cut_prompt(q): return re.split(r"In the future|Previously, the customer", q)[0]
def cut_sent(q): return re.split(r"\.\s", q)[0]
def cut_all(q): return cut_sent(cut_prompt(cut_nl(q)))
VAR={"raw":lambda q:q,"cut_newline":cut_nl,"cut_prompt":cut_prompt,"cut_first_sentence":cut_sent,"cut_all":cut_all}
out={}
t0=time.time()
for mm,K in ((10,10),(20,40),(40,40)):
    d=json.load(open(f"results/test_m{mm}.json"))["results"]; us=list(d)
    for name,fn in VAR.items():
        flat=[];sp=[]
        for u in us:
            qs=[fn(q).strip() for q in d[u]["queries"]]
            sp.append((len(flat),len(qs))); flat.extend(qs)
        ix,_=bm.search(flat,60)
        h=0
        for i,u in enumerate(us):
            s,n=sp[i]
            rec=combine_queries(ix[s:s+n],d[u]["scores"],K,mm)
            h+=recall_at_k(rec,d[u]["target"],K)
        r=h/len(us); out[f"m{mm}_K{K}_{name}"]=r
        print(f"m={mm} K={K} {name:20s} R={r:.4f}  elapsed {(time.time()-t0)/60:.1f}min",flush=True)
json.dump(out,open("results/diag_querycut.json","w"),indent=2)
print("DIAG_DONE",flush=True)
