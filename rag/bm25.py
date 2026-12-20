"""bm25.py: BM25 khud likha hua (koi library nahi). Yahi hamari baseline hai, baad mein apne model se muqabla karenge."""
import math, re
from collections import Counter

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
