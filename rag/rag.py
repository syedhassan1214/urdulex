#!/usr/bin/env python3
"""rag.py: ek hi file mein poora RAG (BM25 search + Gemini jawab). urdulex folder mein rakhein.
Data: data\\clean\\combined_legal_dataset.csv
  python rag.py search "notice to terminate monthly lease"     (bina AI, sirf dafaat)
  set GEMINI_API_KEY=aapki_key
  python rag.py ask "Kiraydaar ko nikalne se pehle kitna notice dena parta hai?"
Ye qanooni mashwara nahi, sirf maloomat hai.
"""
import csv, json, math, os, re, sys, urllib.request, urllib.error
from collections import Counter
try:
    import truststore; truststore.inject_into_ssl()
except Exception: pass

TOKEN = re.compile(r"[A-Za-z0-9\u0600-\u06FF]+")
STOP = set("the of and to in a is or for by be any shall may this that it as on at with from are was which under such have has not".split())

def tokenize(text):
    return [t for t in (w.lower() for w in TOKEN.findall(text)) if t not in STOP and len(t) > 1]

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(1, len(docs))
        df = Counter()
        for c in self.tf: df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query):
        q = tokenize(query); out = []
        for i, c in enumerate(self.tf):
            s, norm = 0.0, self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            for t in q:
                f = c.get(t)
                if f: s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out

    def top(self, query, k=5):
        sc = self.scores(query)
        return sorted(range(len(sc)), key=lambda i: -sc[i])[:k], sc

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


KEY = os.environ.get("GEMINI_API_KEY", "").strip()
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
BASE = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")

def llm(system, user, max_tokens=900):
    # Gemini ka apna seedha raasta (x-goog-api-key). 2.5 models "sochne" mein tokens kharch karte hain, is liye thinking band.
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": max(max_tokens, 1024), "thinkingConfig": {"thinkingBudget": 0}}}
    req = urllib.request.Request(f"{BASE}/models/{MODEL}:generateContent", json.dumps(body).encode(),
                                 {"x-goog-api-key": KEY, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            j = json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"Gemini error {e.code}: {e.read()[:300].decode('utf-8', 'ignore')}")
    parts = (j.get("candidates") or [{}])[0].get("content", {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts).strip()

def answer(rows, bm, question):
    q_en = llm("Translate the user's legal question into a short English search query. Output only the query.", question, 80)
    idx, sc = bm.top(q_en, 5)
    ctx = [rows[i] for i in idx if sc[i] > 0]
    if not ctx: return "Mujhe is sawal ka jawab diye gaye dafaat mein nahi mila.", []
    ctx_txt = "\n\n".join(f"[{n}] {c['Query']}\n{c['Response']}" for n, c in enumerate(ctx, 1))
    sys_p = ("You answer questions about Pakistani law ONLY from the numbered sources given. Cite sources like [1]. "
             "If the sources do not answer it, say so. Answer in the language of the question (Roman Urdu if the question is Roman Urdu). "
             "End with: 'Ye maloomat ke liye hai, qanooni mashwara nahi.'")
    return llm(sys_p, f"Sources:\n{ctx_txt}\n\nQuestion: {question}"), ctx


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("search", "ask"): sys.exit("Istemal: python rag.py search \"sawal\"   ya   python rag.py ask \"sawal\"")
    if mode == "ask" and not KEY: sys.exit("GEMINI_API_KEY set nahi. Pehle: set GEMINI_API_KEY=aapki_key")
    rows, bm = load(); print(f"{len(rows)} dafaat load hue.")
    qs = [" ".join(sys.argv[2:])] if len(sys.argv) > 2 else []
    while True:
        q = qs.pop() if qs else input("\nSawal (khali Enter = band): ").strip()
        if not q: break
        if mode == "search": show(rows, bm, q)
        else:
            a, ctx = answer(rows, bm, q)
            print("\n" + a + "\n\nHawale:"); [print(" -", c["Query"][:110]) for c in ctx]
        if len(sys.argv) > 2: break
