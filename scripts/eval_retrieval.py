#!/usr/bin/env python3
"""eval_retrieval.py: BM25 baseline aur aap ke model ka muqabla (Recall@1/5/10, MRR), zubaan ke hisaab se.
  python scripts/eval_retrieval.py                 -> sirf TEST sawal jin par keep=y likha hai (asli, insan-tasdeeq shuda)
  python scripts/eval_retrieval.py --split val     -> val sawal (AI masauda, tasdeeq ke baghair; sirf andaza)
  python scripts/eval_retrieval.py --retriever my_retriever   -> BM25 ke saath AAP KA model bhi
"""
import argparse, csv, json, sys, collections
sys.path.insert(0, ".")
from ulex.data import doc_text
from ulex.bm25 import BM25

ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--all", action="store_true", help="keep=y ki shart hataein")
ap.add_argument("--retriever", default="", help="apne model wali module ka naam, jaise my_retriever"); a = ap.parse_args()
secs = [json.loads(l) for l in open("data/clean/sections.jsonl", encoding="utf-8")]
ids = [s["id"] for s in secs]; docs = [doc_text(s) for s in secs]
import os
qpath = "data/qa/questions_clean.csv" if os.path.exists("data/qa/questions_clean.csv") else "data/qa/questions.csv"
allrows = list(csv.DictReader(open(qpath, encoding="utf-8-sig")))
keep_set = None
if a.split == "test" and not a.all and os.path.exists("data/qa/test_review.csv"):
    keep_set = {(r["section_id"], r["question"].strip()) for r in csv.DictReader(open("data/qa/test_review.csv", encoding="utf-8-sig")) if r["keep"].strip().lower() == "y"}
def _ok(r):
    if a.all or a.split != "test": return True
    return (r["section_id"], r["question"].strip()) in keep_set if keep_set is not None else r["keep"].strip().lower() == "y"
rows = [r for r in allrows if r["split"] == a.split and _ok(r)]
print(f"{len(rows)} sawal ({a.split})"); assert rows, "Koi sawal nahi. Test ke liye questions.csv mein keep=y likhein, ya --all / --split val use karein."

def metrics(ranked_lists):
    out = {}
    for lang in ["all"] + sorted({r["lang"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if lang == "all" or r["lang"] == lang]; n = len(idx); m = collections.Counter(); mrr = 0
        for i in idx:
            ranked = ranked_lists[i]; g = ids.index(rows[i]["section_id"]); pos = ranked.index(g) + 1 if g in ranked else 10**9
            for k in (1, 5, 10): m[k] += pos <= k
            mrr += 1 / pos if pos < 10**9 else 0
        out[lang] = (n, m[1] / n, m[5] / n, m[10] / n, mrr / n)
    return out

bm = BM25(docs)
res = {"BM25 (baseline)": metrics([bm.top(r["question"], 100)[0] for r in rows])}
if a.retriever:
    # Aap ka apna model: my_retriever.py (isi folder mein) jis mein do functions hon:
    #   encode_queries(list_of_str) -> numpy array [N, D]   (L2-normalized)
    #   encode_docs(list_of_str)    -> numpy array [M, D]   (L2-normalized)
    import importlib, numpy as np
    sys.path.insert(0, ".")
    mod = importlib.import_module(a.retriever)
    D = np.asarray(mod.encode_docs(docs)); Q = np.asarray(mod.encode_queries([r["question"] for r in rows]))
    dense = Q @ D.T
    res["Apna model"] = metrics([list(np.argsort(-dense[i])[:100]) for i in range(len(rows))])
    fused = []
    for i, r in enumerate(rows):
        a1 = bm.top(r["question"], 100)[0]; a2 = list(np.argsort(-dense[i])[:100]); sc = collections.Counter()
        for lst in (a1, a2):
            for rk, d in enumerate(lst): sc[int(d)] += 1 / (60 + rk)
        fused.append([d for d, _ in sc.most_common(100)])
    res["BM25 + Apna model"] = metrics(fused)
print(f"\n{'Method':<22}{'Zubaan':<8}{'N':>5}{'R@1':>8}{'R@5':>8}{'R@10':>8}{'MRR':>8}")
for name, d in res.items():
    for lang, (n, r1, r5, r10, mrr) in d.items(): print(f"{name:<22}{lang:<8}{n:>5}{r1:>8.3f}{r5:>8.3f}{r10:>8.3f}{mrr:>8.3f}")
