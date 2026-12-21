# UrduLex data card

## What is in `data/`

| File | What it is |
|---|---|
| `data/clean/combined_legal_dataset.csv` | The source CSV from Zenodo (unchanged). `scripts/prepare.py` parses it into 1,395 sections (id, act, chapter, section, title, text) in `data/clean/sections.jsonl` |
| `data/clean/Legal_QA_dataset_From_lawyers.csv`, `data/clean/manifest.csv` | Lawyer-answered Q&A rows and a manifest from the same source collection |
| `data/qa/questions_clean.csv` | 5,266 everyday questions (English and Roman Urdu), each mapped to one section, with `split` (train / val / test) and `lang` |
| `data/qa/test_review.csv` | AI review of the test split: 382 candidates, 339 kept (`keep=y`), 43 rejected |

## Where it comes from

- **Statute text:** Pakistani Law Dataset, Ahmed, U. (2026), Zenodo, DOI 10.5281/zenodo.20509007, licence CC BY 4.0.
- **Changes made by this project:** the source CSV is included unchanged. `scripts/prepare.py` parses its rows into sections (act, chapter, section number, title, text), gives them ids and normalises act names. The legal text itself is not rewritten.
- **Questions:** drafted with an LLM per section, then filtered (28 removed for non-Latin script or a leaked "section N"). These are drafts, not lawyer-written questions.
- **Test split:** the 339 test questions are **AI-reviewed, not human-verified.** A human spot-check is recommended.
- **Split rule:** by section id (md5 hash), so questions about the same section never appear in both train and test. Train 3,952, validation 559, test 339.

## Acts covered

PPC (502), CrPC (379), Police Law (186), Qanun-e-Shahadat (165), Transfer of Property (124), Limitation (28), MFLO (11). No labour, consumer or rent-control law.

## Known limits

- Questions are synthetic. Real users may phrase things differently.
- Roman Urdu spelling varies a lot; the drafts do not cover every spelling.
- Not legal advice. Statute text may be out of date or contain extraction errors; check an official source.

## Licence and citation

Data: CC BY 4.0, same as the source. If you use it, please credit this repo and the original Zenodo dataset above.
