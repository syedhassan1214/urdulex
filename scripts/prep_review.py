#!/usr/bin/env python3
"""prep_review.py: questions.csv ko saaf karta hai aur TEST ke sawal haath se verify karne ke liye review file banata hai.
Chalayein (urdulex folder mein):  python scripts/prep_review.py
Banta hai:
  data/qa/questions_clean.csv  : kharab sawal (Urdu/Hindi harf, 'section N' ka zikr) nikal kar
  data/qa/test_review.csv      : test dafaat ke sawal + dafa ka text. 'keep' column mein sahi sawal par y likhein.
"""
import csv, json, re, sys, collections, random
sys.path.insert(0, ".")
Q, S = "data/qa/questions.csv", "data/clean/sections.jsonl"
BAD = re.compile(r"[\u0600-\u06FF\u0900-\u097F\u4E00-\u9FFF]")
LEAK = re.compile(r"\bsections?\s*\d+|\bdafa\s*\d+|\bdaf'?a\s*\d+", re.I)
rows = list(csv.DictReader(open(Q, encoding="utf-8")))
good = [r for r in rows if not BAD.search(r["question"]) and not LEAK.search(r["question"])]
print(f"{len(rows)} sawal mein se {len(rows)-len(good)} kharab hataye, {len(good)} bache")
with open("data/qa/questions_clean.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(good)
secs = {}
for l in open(S, encoding="utf-8"):
    s = json.loads(l); secs[s["id"]] = s
random.seed(7)
by = collections.defaultdict(list)
for r in good:
    if r["split"] == "test": by[(r["section_id"], r["lang"])].append(r)
out = []
for (sid, lang), qs in sorted(by.items()):
    q = random.choice(qs); s = secs.get(sid, {})
    out.append({"section_id": sid, "lang": lang, "question": q["question"], "dafa": f"{s.get('act','')} s.{s.get('section','')} {s.get('title','')}",
                "dafa_text": (s.get("text", "") or "")[:350], "keep": ""})
with open("data/qa/test_review.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["section_id", "lang", "question", "dafa", "dafa_text", "keep"]); w.writeheader(); w.writerows(out)
print(f"test_review.csv: {len(out)} sawal ({len({o['section_id'] for o in out})} dafaat). 'keep' mein y likhein (kam az kam 100).")
