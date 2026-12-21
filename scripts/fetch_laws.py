#!/usr/bin/env python3
"""fetch_laws.py: kisi website se qawaneen ke PDF aaram se download karta hai (apne laptop par chalayein).
 - robots.txt maanta hai, har request ke beech delay, resume (jo file ban chuki dobara nahi), manifest.csv banata hai.
 - Sirf wohi host jahan se shuru kiya (same-host), depth tak links follow karta hai.
Misal:
  python scripts/fetch_laws.py --start https://na.gov.pk/en/acts.php --depth 0
  python scripts/fetch_laws.py --start https://www.pakistancode.gov.pk/english/index.php --depth 2 --max-pdfs 1000
Pehle site ke Terms of Use parh lein. Download ki hui files sirf apni research ke liye rakhein; publish se pehle ijazat dekhein.
"""
import argparse, csv, hashlib, os, re, sys, time, urllib.parse, urllib.request, urllib.robotparser
from html.parser import HTMLParser
try:
    import truststore; truststore.inject_into_ssl()  # Windows ke certificate system se (SSL masla theek)
except Exception: pass

UA = "UrduLexResearchBot/0.1 (personal research; contact: hassannawaiz12@gmail.com)"

class Links(HTMLParser):
    def __init__(self): super().__init__(); self.links = []; self._href = None; self._txt = []
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href = dict(attrs).get("href"); self._txt = []
    def handle_data(self, d):
        if self._href: self._txt.append(d)
    def handle_endtag(self, tag):
        if tag == "a" and self._href:
            self.links.append((self._href, " ".join("".join(self._txt).split()))); self._href = None

def get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.headers.get("Content-Type", "")

def safe_name(url, title):
    base = os.path.basename(urllib.parse.urlparse(url).path) or "file.pdf"
    tag = re.sub(r"[^A-Za-z0-9]+", "-", title)[:60].strip("-")
    h = hashlib.sha1(url.encode()).hexdigest()[:8]
    return f"{tag + '_' if tag else ''}{h}_{base}" if base.lower().endswith(".pdf") else f"{tag}_{h}.pdf"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True); ap.add_argument("--out", default="data/raw")
    ap.add_argument("--depth", type=int, default=1); ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--max-pdfs", type=int, default=2000); ap.add_argument("--max-pages", type=int, default=300)
    a = ap.parse_args()
    host = urllib.parse.urlparse(a.start).netloc
    rp = urllib.robotparser.RobotFileParser(); rp.set_url(f"{urllib.parse.urlparse(a.start).scheme}://{host}/robots.txt")
    try: rp.read()
    except Exception: rp = None
    ok = lambda u: (rp is None) or rp.can_fetch(UA, u)
    os.makedirs(a.out, exist_ok=True)
    mpath = os.path.join(a.out, "manifest.csv"); new = not os.path.exists(mpath)
    mf = open(mpath, "a", newline="", encoding="utf-8"); mw = csv.writer(mf)
    if new: mw.writerow(["file", "url", "title", "found_on", "sha256"])
    done = {r[1] for r in csv.reader(open(mpath, encoding="utf-8"))} if not new else set()
    seen, queue, pdfs, pages = set(), [(a.start, 0)], 0, 0
    while queue and pdfs < a.max_pdfs and pages < a.max_pages:
        url, d = queue.pop(0)
        if url in seen or not ok(url): continue
        seen.add(url); pages += 1
        try: body, ctype = get(url); time.sleep(a.delay)
        except Exception as e: print("SKIP page", url, e); continue
        if "html" not in ctype.lower(): continue
        p = Links(); p.feed(body.decode("utf-8", "ignore"))
        for href, title in p.links:
            u = urllib.parse.urldefrag(urllib.parse.urljoin(url, href))[0]
            if urllib.parse.urlparse(u).scheme not in ("http", "https"): continue
            if u.lower().split("?")[0].endswith(".pdf"):
                if u in done or not ok(u) or pdfs >= a.max_pdfs or urllib.parse.urlparse(u).netloc != host: continue  # sirf usi site se
                try: data, _ = get(u, 90); time.sleep(a.delay)
                except Exception as e: print("FAIL", u, e); continue
                if not data.startswith(b"%PDF"): print("PDF nahi:", u); continue
                fn = safe_name(u, title); open(os.path.join(a.out, fn), "wb").write(data)
                mw.writerow([fn, u, title, url, hashlib.sha256(data).hexdigest()]); mf.flush(); done.add(u); pdfs += 1
                print(f"[{pdfs}] {fn}")
            elif d < a.depth and urllib.parse.urlparse(u).netloc == host and u not in seen:
                queue.append((u, d + 1))
    print(f"Khatam: {pdfs} PDF, {pages} pages dekhe. manifest: {mpath}")

if __name__ == "__main__":
    main()
