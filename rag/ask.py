#!/usr/bin/env python3
"""ask.py: RAG agent. Sawal -> BM25 se top dafaat -> Gemini jawab likhta hai, sirf in dafaat ke hawale se.
Pehle apni key set karein (sirf is Command Prompt window ke liye, kahin file mein mat likhein):
  set GEMINI_API_KEY=aapki_key
Phir:  python rag\\ask.py "Can a landlord evict a tenant without notice?"
Sawal Urdu/Roman Urdu mein bhi de sakte hain: Gemini pehle use English search mein badalta hai.
Ye qanooni mashwara nahi, sirf maloomat hai.
"""
import json, os, sys, urllib.request, urllib.error
sys.path.insert(0, os.path.dirname(__file__))
try:
    import truststore; truststore.inject_into_ssl()
except Exception: pass
from search import load

KEY = os.environ.get("GEMINI_API_KEY", "").strip()
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
BASE = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")

def llm_gemini(system, user, max_tokens=900):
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

GROQ_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_BASE = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
PROVIDER = os.environ.get("LLM_PROVIDER", "").strip().lower() or ("groq" if GROQ_KEY and not KEY else "gemini")

def llm_groq(system, user, max_tokens=900):
    body = {"model": GROQ_MODEL, "temperature": 0.1, "max_completion_tokens": max(max_tokens, 1024),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(f"{GROQ_BASE}/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json", "User-Agent": "urdulex/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return (json.load(r)["choices"][0]["message"].get("content") or "").strip()
    except urllib.error.HTTPError as e:
        sys.exit(f"Groq error {e.code}: {e.read()[:300].decode('utf-8', 'ignore')}")

def llm(system, user, max_tokens=900):
    return (llm_groq if PROVIDER == "groq" else llm_gemini)(system, user, max_tokens)

def answer(rows, bm, question):
    # 1) sawal se 3 English search queries (qanooni alfaaz ke saath): BM25 sirf lafz milata hai, matlab nahi
    qs_txt = llm("You help search an English corpus of Pakistani statutes: Penal Code, Code of Criminal Procedure, Transfer of Property Act, Qanun-e-Shahadat Order, Limitation Act, Muslim Family Laws Ordinance, Police law. "
                 "Entries look like 'Section 106 of Transfer of Property Act (Duration of certain leases in absence of written contract)'. "
                 "First recall which Act and which sections would actually answer the user's question. Then output exactly 3 search lines, one per line, "
                 "each in the form '<Act name> <section title words>' (for a tenant eviction notice: 'Transfer of Property Act Duration of certain leases notice to quit', "
                 "'Transfer of Property Act Determination of lease', 'Transfer of Property Act section 106 111'). Output only the 3 lines.", question, 200)
    queries = [q.strip(" -*0123456789.") for q in qs_txt.splitlines() if q.strip()][:3] or [question]
    # 2) har query ka top 8, phir Reciprocal Rank Fusion se milana
    fused = {}
    for q in queries:
        idx, sc = bm.top(q, 8)
        for rank, i in enumerate(idx):
            if sc[i] > 0: fused[i] = fused.get(i, 0) + 1 / (60 + rank)
    top = sorted(fused, key=lambda i: -fused[i])[:8]
    ctx = [rows[i] for i in top]
    if not ctx: return "Mujhe is sawal ka jawab diye gaye dafaat mein nahi mila.", []
    ctx_txt = "\n\n".join(f"[{n}] {c['Query']}\n{c['Response'][:900]}" for n, c in enumerate(ctx, 1))
    sys_p = ("You answer questions about Pakistani law ONLY from the numbered sources given. Cite sources like [1]. "
             "If the sources answer it only partly, say what they do say and clearly state what is missing; if they do not answer it, say so. "
             "Answer in the language of the question (Roman Urdu if the question is Roman Urdu). "
             "End with: 'Ye maloomat ke liye hai, qanooni mashwara nahi.'")
    return llm(sys_p, f"Sources:\n{ctx_txt}\n\nQuestion: {question}", 1200), ctx

if __name__ == "__main__":
    if not (GROQ_KEY if PROVIDER == "groq" else KEY): sys.exit("Key set nahi. Command Prompt mein: set GROQ_API_KEY=aapki_key   (ya set GEMINI_API_KEY=...)")
    rows, bm = load()
    qs = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else None
    while True:
        q = qs.pop() if qs else input("\nSawal (khali Enter = band): ").strip()
        if not q: break
        a, ctx = answer(rows, bm, q)
        print("\n" + a + "\n\nHawale:"); [print(" -", c["Query"][:130]) for c in ctx]
        if qs is not None and not qs: break
