"""data.py: combined_legal_dataset.csv (Query, Response) ko dafaat (sections) aur wakeelon ke sawal-jawab mein todta hai."""
import csv, json, re, hashlib

SEC = re.compile(r"Section\s+([0-9][0-9.]*[A-Za-z-]*)\s+(?:of|in|from)\s+(?:Chapter\s+([IVXLC0-9]+(?:-[A-Z])?)\s+(?:of|in)\s+)?(.+?)\s*\((.+?)\)", re.I | re.S)

def clean(t): return re.sub(r"\s+", " ", t or "").strip()

ACTS = [("penal code", "Pakistan Penal Code, 1860"), ("criminal procedure", "Code of Criminal Procedure, 1898"),
        ("police", "Police Law"), ("shahadat", "Qanun-e-Shahadat Order, 1984"), ("evidence", "Qanun-e-Shahadat Order, 1984"),
        ("transfer of property", "Transfer of Property Act, 1882"), ("limitation", "Limitation Act, 1908"),
        ("muslim family", "Muslim Family Laws Ordinance, 1961")]

def canon_act(a):  # ek act ke alag alag naam ek kar do
    low = a.lower()
    for k, v in ACTS:
        if k in low: return v
    return a

def parse_row(q, r):
    m = SEC.search(q)
    if not m: return None
    sec, chap, act, title = m.groups()
    sec = sec[:-2] if sec.endswith(".0") else sec
    return {"act": canon_act(clean(act).strip(" ,")), "chapter": chap or "", "section": sec, "title": clean(title).strip(" ."), "text": clean(r)}

def load_sections(path):
    secs, qa, seen = [], [], set()
    for row in csv.DictReader(open(path, encoding="utf-8")):
        q, r = row["Query"], row["Response"]
        s = parse_row(q, r)
        if s:
            s["id"] = f"{re.sub(r'[^a-z0-9]+', '-', s['act'].lower()).strip('-')[:40]}#{s['section']}"
            if s["id"] in seen: s["id"] += f"-{len(seen)}"
            seen.add(s["id"]); secs.append(s)
        else:
            qa.append({"question": clean(q), "answer": clean(r)})
    return secs, qa

def doc_text(s):  # retrieval mein jo text dikhta hai
    return f"{s['act']} section {s['section']} {s['title']}. {s['text']}"

def split_of(section_id, test_frac=0.15, val_frac=0.10):
    h = int(hashlib.md5(section_id.encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test_frac else "val" if h < test_frac + val_frac else "train"