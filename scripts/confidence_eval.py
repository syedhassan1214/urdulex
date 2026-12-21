#!/usr/bin/env python3
"""confidence_eval.py: "Pata nahi" kehne ka faida naapna (abstention / selective prediction).

Har test sawal ka top jawab, uska score, aur sahi/ghalat save karta hai. Phir threshold badal kar dekhta hai:
  coverage  = kitne sawalon par system ne jawab diya
  precision = jawab diye huay sawalon mein se kitne sahi (rank-1 par)

  python scripts/confidence_eval.py --retriever my_retriever
  python scripts/confidence_eval.py --retriever my_retriever --split val     (andaza, test sirf aakhir mein)

Output (folder results/):
  confidence_per_question.csv   har sawal ka top score aur sahi/ghalat
  confidence_curve.csv          coverage vs precision, har method aur signal ke liye
  confidence_curve.png          graph
"""
import argparse, csv, json, os, sys, collections
sys.path.insert(0, ".")
import numpy as np
from ulex.data import doc_text
from ulex.bm25 import BM25

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--all", action="store_true", help="keep=y ki shart hataein")
ap.add_argument("--retriever", default="my_retriever", help="apne model wali module ka naam")
ap.add_argument("--out", default="results")
a = ap.parse_args()

# ---- data (eval_retrieval.py jaisa hi) ----
secs = [json.loads(l) for l in open("data/clean/sections.jsonl", encoding="utf-8")]
ids = [s["id"] for s in secs]; docs = [doc_text(s) for s in secs]
qpath = "data/qa/questions_clean.csv" if os.path.exists("data/qa/questions_clean.csv") else "data/qa/questions.csv"
allrows = list(csv.DictReader(open(qpath, encoding="utf-8-sig")))
keep_set = None
if a.split == "test" and not a.all and os.path.exists("data/qa/test_review.csv"):
    keep_set = {(r["section_id"], r["question"].strip()) for r in csv.DictReader(open("data/qa/test_review.csv", encoding="utf-8-sig")) if r["keep"].strip().lower() == "y"}
def _ok(r):
    if a.all or a.split != "test": return True
    return (r["section_id"], r["question"].strip()) in keep_set if keep_set is not None else r["keep"].strip().lower() == "y"
rows = [r for r in allrows if r["split"] == a.split and _ok(r)]
assert rows, "Koi sawal nahi mila."
print(f"{len(rows)} sawal ({a.split})")
gold = [ids.index(r["section_id"]) for r in rows]
langs = np.array([r["lang"] for r in rows])

# ---- scores ----
bm = BM25(docs)
bm_all = np.array([bm.scores(r["question"]) for r in rows])            # [N, M]
import importlib
mod = importlib.import_module(a.retriever)
D = np.asarray(mod.encode_docs(docs)); Q = np.asarray(mod.encode_queries([r["question"] for r in rows]))
dn_all = Q @ D.T                                                       # cosine, [N, M]

def rrf(sc_a, sc_b, k=60):
    """Reciprocal rank fusion (eval_retrieval.py jaisa, k=60). Poori list par, [M] score deta hai."""
    out = np.zeros(len(sc_a))
    for sc in (sc_a, sc_b):
        order = np.argsort(-sc)
        out[order] += 1.0 / (k + np.arange(len(sc)))
    return out
fu_all = np.array([rrf(bm_all[i], dn_all[i]) for i in range(len(rows))])

def top_info(S):
    """Har sawal: top index, top score, margin (top1 - top2)."""
    part = np.sort(S, axis=1)
    top = S.argmax(axis=1)
    return top, part[:, -1], part[:, -1] - part[:, -2]

methods = {"BM25": bm_all, "Apna model": dn_all, "BM25 + Apna model": fu_all}
info = {}
for name, S in methods.items():
    top, score, margin = top_info(S)
    correct = np.array([int(top[i] == gold[i]) for i in range(len(rows))])
    info[name] = dict(top=top, score=score, margin=margin, correct=correct)

# ---- per-question CSV ----
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "confidence_per_question.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    head = ["question", "lang", "gold"]
    for n in methods: head += [f"{n}:top", f"{n}:score", f"{n}:margin", f"{n}:correct"]
    w.writerow(head)
    for i, r in enumerate(rows):
        line = [r["question"], r["lang"], ids[gold[i]]]
        for n in methods:
            d = info[n]; line += [ids[d["top"][i]], f"{d['score'][i]:.4f}", f"{d['margin'][i]:.4f}", d["correct"][i]]
        w.writerow(line)

# ---- coverage / precision curve ----
def curve(conf, correct, steps=40):
    """Sab se ooncha confidence wale sawal pehle. Har coverage par precision."""
    order = np.argsort(-conf, kind="stable"); c = correct[order]; n = len(c)
    cum = np.cumsum(c)
    ks = sorted({max(1, int(round(n * f))) for f in np.linspace(0.05, 1.0, steps)})
    return [(k / n, cum[k - 1] / k) for k in ks]

signals = {"score": "score", "margin": "margin"}
curve_rows = []
for n, d in info.items():
    for sname, key in signals.items():
        for cov, prec in curve(d[key], d["correct"]):
            curve_rows.append((n, sname, cov, prec))
with open(os.path.join(a.out, "confidence_curve.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["method", "signal", "coverage", "precision"])
    for n, s, cov, prec in curve_rows: w.writerow([n, s, f"{cov:.4f}", f"{prec:.4f}"])

# ---- terminal table ----
print(f"\nPrecision@1, sirf unchi confidence wale sawalon par jawab dene par (signal = top score):")
print(f"{'Method':<22}" + "".join(f"{int(c*100):>6}%" for c in (1.0, 0.75, 0.5, 0.25, 0.1)))
for n, d in info.items():
    cells = []
    for c in (1.0, 0.75, 0.5, 0.25, 0.1):
        k = max(1, int(round(len(rows) * c))); order = np.argsort(-d["score"], kind="stable")[:k]
        cells.append(d["correct"][order].mean())
    print(f"{n:<22}" + "".join(f"{x:>7.3f}" for x in cells))
print("\n(Upar wali line mein 100% = sab sawalon par jawab = R@1.)")

# AURC jaisa ek number: curve ke neeche ka area (zyada = behtar confidence signal)
print("\nConfidence signal kitna acha hai (curve ka average precision; zyada behtar; random signal = R@1 ke qareeb):")
for n, d in info.items():
    for sname, key in signals.items():
        pts = curve(d[key], d["correct"]); print(f"  {n:<22}{sname:<8}{np.mean([p for _, p in pts]):.3f}")

# ---- graph ----
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"BM25": "#257de0", "Apna model": "#f47230", "BM25 + Apna model": "#00b894"}
    for n in methods:
        pts = [(c, p) for m, s, c, p in curve_rows if m == n and s == "score"]
        ax.plot([c for c, _ in pts], [p for _, p in pts], label=n, color=colors[n], linewidth=2)
    ax.set_xlabel("Coverage (kitne sawalon par jawab diya)"); ax.set_ylabel("Precision@1 (jawab diye unmein sahi)")
    ax.set_title("Kam score par chup rehne ka faida"); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "confidence_curve.png"), dpi=160)
    print(f"\nGraph: {a.out}/confidence_curve.png")
except ImportError:
    print("matplotlib nahi mila: pip install matplotlib, phir dobara chalayein (CSV ban chuki hai).")
