#!/usr/bin/env python3
"""search.py: qanooni dafaat mein dhoondhna (BM25).
Chalayein (urdulex folder se):
  python rag\\search.py                      -> sawal poochte rahein (band karne ke liye khali Enter)
  python rag\\search.py "notice before eviction of tenant"
Data: data\\clean\\combined_legal_dataset.csv (columns: Query, Response)
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from bm25 import BM25

PATH = os.environ.get("LAW_CSV", os.path.join("data", "clean", "combined_legal_dataset.csv"))

def load():
    rows = list(csv.DictReader(open(PATH, encoding="utf-8")))
    docs = [f"{r['Query']} {r['Response']}" for r in rows]
    return rows, BM25(docs)

def show(rows, bm, q, k=5):
    idx, sc = bm.top(q, k)
    for rank, i in enumerate(idx, 1):
        if sc[i] <= 0: break
        print(f"\n[{rank}] score={sc[i]:.2f}\n  {rows[i]['Query']}\n  {rows[i]['Response'][:350]}...")
    if not idx or sc[idx[0]] <= 0: print("Kuch nahi mila. Sawal English mein likhein (data English hai).")

if __name__ == "__main__":
    rows, bm = load()
    print(f"{len(rows)} dafaat load hue.")
    if len(sys.argv) > 1: show(rows, bm, " ".join(sys.argv[1:]))
    else:
        while True:
            q = input("\nSawal: ").strip()
            if not q: break
            show(rows, bm, q)
