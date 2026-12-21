# UrduLex

Pakistani legal text retrieval: a benchmark of everyday (English and Roman Urdu) questions mapped to statute sections,
a BM25 baseline, and a retriever model written from scratch.

> **Status: work in progress.** Results will be added here as experiments finish.
> This project provides information, not legal advice.

## What is here
| Path | Purpose |
|---|---|
| `scripts/prepare.py` | Split the section dataset into sections (act, section, title, text) |
| `scripts/draft_questions.py` | LLM-drafted lay questions per section (drafts only; the test set is human-reviewed) |
| `scripts/eval_retrieval.py` | Recall@1/5/10 and MRR for BM25 and your own model, per language |
| `ulex/bm25.py` | BM25 implemented from scratch (baseline) |
| `rag/`, `rag.py` | Simple RAG demo: BM25 retrieval, then an LLM answers from the retrieved sections only |
| `scripts/fetch_laws.py`, `extract_text.py` | Optional polite PDF downloader and text extractor (respects robots.txt) |
| `GUIDE.md` | Step-by-step plan (in Roman Urdu) |

## Data
The section text comes from the **Pakistani Law Dataset** (Ahmed, U., 2026, Zenodo,
DOI 10.5281/zenodo.20509007, licence CC BY 4.0). It is **not** redistributed in this repository; download it from Zenodo and put
`combined_legal_dataset.csv` in `data/clean/`.

## Quick start
```bash
pip install -r requirements.txt
python scripts/prepare.py
python scripts/eval_retrieval.py          # BM25 baseline (needs data/qa/questions.csv)
python rag.py search "notice to terminate a monthly lease"
```
For the LLM answer: set `GROQ_API_KEY` (or `GEMINI_API_KEY`) in your shell, never in a file, then `python rag.py ask "..."`.

## Results
_To be filled: BM25 vs own model vs BM25+model (English / Roman Urdu), with failure analysis._

## Limits
Only the statutes present in the dataset are covered (Penal Code, CrPC, Transfer of Property Act, Qanun-e-Shahadat, Limitation Act,
Muslim Family Laws Ordinance, Police law). Rent-control statutes are not included.
