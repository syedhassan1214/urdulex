#!/usr/bin/env python3
"""prepare.py: CSV -> data/clean/sections.jsonl (dafaat) + data/clean/qa_lawyers.jsonl (wakeelon ke sawal-jawab).
Chalayein: python scripts/prepare.py"""
import json, os, sys, collections
sys.path.insert(0, ".")
from ulex.data import load_sections
src = os.environ.get("LAW_CSV", "data/clean/combined_legal_dataset.csv")
secs, qa = load_sections(src)
with open("data/clean/sections.jsonl", "w", encoding="utf-8") as f:
    for s in secs: f.write(json.dumps(s, ensure_ascii=False) + "\n")
with open("data/clean/qa_lawyers.jsonl", "w", encoding="utf-8") as f:
    for q in qa: f.write(json.dumps(q, ensure_ascii=False) + "\n")
print(f"{len(secs)} dafaat, {len(qa)} wakeelon ke sawal-jawab")
for act, n in collections.Counter(s["act"] for s in secs).most_common(): print(f"  {n:4d}  {act}")
