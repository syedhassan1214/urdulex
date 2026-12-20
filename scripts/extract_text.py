#!/usr/bin/env python3
"""extract_text.py: data/raw ke PDFs se text nikaal kar data/clean/acts.jsonl banata hai.
Install: pip install pypdf   (scanned/tasveer wali PDF ke liye baad mein OCR chahiye hoga)
"""
import csv, json, os, re, sys, unicodedata
from pypdf import PdfReader
raw, out = "data/raw", "data/clean"; os.makedirs(out, exist_ok=True)
meta = {r["file"]: r for r in csv.DictReader(open(f"{raw}/manifest.csv", encoding="utf-8"))}
norm = lambda s: re.sub(r"[ \t]+", " ", unicodedata.normalize("NFKC", s).replace("ك", "ک").replace("ي", "ی")).strip()
bad = 0
with open(f"{out}/acts.jsonl", "w", encoding="utf-8") as f:
    for fn, m in meta.items():
        try: pages = [p.extract_text() or "" for p in PdfReader(f"{raw}/{fn}").pages]
        except Exception as e: print("FAIL", fn, e); bad += 1; continue
        text = norm("\n".join(pages))
        if len(text) < 200: print("KHALI/scanned:", fn); bad += 1; continue
        f.write(json.dumps({"file": fn, "title": m["title"], "url": m["url"], "text": text}, ensure_ascii=False) + "\n")
print("Mukammal. Masla wali files:", bad)
