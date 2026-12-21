# UrduLex

Pakistani legal text retrieval: a benchmark of everyday questions (English and Roman Urdu) mapped to the statute section that answers them, a BM25 baseline, and a small retriever model written from scratch.

This is not a "first benchmark" (others exist for Urdu and Pakistani legal text). The angle here is **Roman Urdu, everyday-language questions**. This project provides information, not legal advice.

## Results (test set, 339 questions)

| Method | Language | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|
| BM25 | all | 0.257 | 0.493 | 0.581 | 0.365 |
| BM25 | English | 0.324 | 0.587 | 0.648 | 0.439 |
| BM25 | Roman Urdu | 0.181 | 0.388 | 0.506 | 0.282 |
| Own model alone | all | 0.168 | 0.434 | 0.543 | 0.291 |
| Own model alone | English | 0.207 | 0.503 | 0.620 | 0.343 |
| Own model alone | Roman Urdu | 0.125 | 0.356 | 0.456 | 0.232 |
| BM25 + own model | all | 0.316 | 0.543 | 0.634 | 0.421 |
| BM25 + own model | English | 0.374 | 0.626 | 0.732 | 0.488 |
| BM25 + own model | Roman Urdu | 0.250 | 0.450 | 0.525 | 0.347 |

**Honest reading:** the own model alone is weaker than BM25. Combining them (reciprocal rank fusion) improves every metric, for example Roman Urdu R@5 from 0.388 to 0.450, but the gain is modest because the training set is small. The test set was evaluated once, with the best epoch chosen on the validation set. No pretrained multilingual model has been compared yet.

## Abstaining when unsure (confidence)

For legal questions a wrong answer can cost more than no answer, so `scripts/confidence_eval.py` measures what happens if the system says "I don't know" when its top score is low. Precision@1 (the top section is the right one) when answering only the highest-confidence questions, using the top score as the signal:

| Method | All 339 | Top 75% | Top 50% | Top 25% | Top 10% |
|---|---|---|---|---|---|
| BM25 | 0.257 | 0.311 | 0.382 | 0.459 | 0.618 |
| Own model alone | 0.168 | 0.217 | 0.235 | 0.282 | 0.382 |
| BM25 + own model | 0.313 | 0.390 | 0.471 | 0.635 | 0.618 |

![Coverage vs precision](results/confidence_curve.png)

**Reading:** answering every question, the combined system puts a wrong section at rank 1 about 69% of the time. Answering only the 50% most confident questions raises precision to about 47%, and the top 25% to about 64%. So the score carries some signal, but it is not enough on its own for legal use. Caveats: the top 10% is only 34 questions, so that column is noisy; the test set is AI-reviewed and a section counted wrong may sometimes be an acceptable alternative; only one confidence signal per method is shown here (the margin between rank 1 and rank 2 is also saved in `results/`), and calibration (how well scores match real correctness) was not measured. The 100% column matches R@1 (the fusion figure differs from the table above by one question because this script fuses full score lists, not the top 100).

## About the test set

The 339 test questions are **AI-reviewed, not human-verified.** Each drafted question was checked by an AI model for whether the mapped section really answers it; 43 of 382 candidates were rejected (see `data/qa/test_review.csv`). A human spot-check (for example 30 rows) is recommended before relying on the numbers for anything serious.

## The own model (not a transformer)

Character 3-gram tokens, an embedding-bag encoder with idf weighting, one residual linear layer, L2 normalisation. Trained with a full-corpus softmax over all 1,395 sections, token dropout 0.2, and label-free pseudo-queries cut from the statute text. About 5 MB. Trained on a Colab T4 (30 epochs, batch 64, dim 256); the best epoch was chosen by validation MRR.

Files: `my_tokenizer.py`, `my_model.py`, `my_train.py`, `my_retriever.py`, weights in `model.pt` and `vocab.json`.

## What is here

| Path | Purpose |
|---|---|
| `scripts/prepare.py` | Build `data/clean/sections.jsonl` (act, section, title, text) from `data/clean/combined_legal_dataset.csv` |
| `scripts/draft_questions.py` | LLM-drafted lay questions per section (drafts only; the test set is AI-reviewed) |
| `scripts/eval_retrieval.py` | Recall@1/5/10 and MRR for BM25 and the own model, per language |
| `scripts/confidence_eval.py` | Coverage vs precision when abstaining on low scores; writes `results/` (per-question scores, curve CSV, graph) |
| `ulex/bm25.py` | BM25 implemented from scratch (baseline) |
| `my_*.py`, `model.pt`, `vocab.json` | The own retriever and its trained weights |
| `data/clean/combined_legal_dataset.csv`, `data/qa/questions_clean.csv`, `data/qa/test_review.csv` | Source dataset, questions and the AI review of the test split (see `DATA.md`) |
| `rag/`, `rag.py` | Simple RAG demo: BM25 retrieval, then an LLM answers from the retrieved sections only |
| `scripts/fetch_laws.py`, `extract_text.py` | Optional polite PDF downloader and text extractor (respects robots.txt) |
| `GUIDE.md` | Step-by-step plan (in Roman Urdu) |
| `DATA.md` | Data card: sources, changes, split rule, limits |

## Data

The section text comes from the Pakistani Law Dataset (Ahmed, U., 2026, Zenodo, DOI 10.5281/zenodo.20509007, licence CC BY 4.0). The source CSV is included in `data/clean/` under the same licence, with attribution; `scripts/prepare.py` parses it into sections and ids, and the legal text itself is not rewritten. The questions are in `data/qa/questions_clean.csv` and `data/qa/test_review.csv`; see `DATA.md` for the full data card. Please cite the original dataset if you use this work.

The benchmark covers 1,395 sections from 7 Acts: PPC (502), CrPC (379), Police Law (186), Qanun-e-Shahadat (165), Transfer of Property (124), Limitation (28), MFLO (11). There are 5,266 drafted questions after removing 28 that used a non-Latin script or leaked the section number. The split is by section: train 3,952, validation 559, test 339 questions.

## Quick start

```bash
pip install -r requirements.txt
python scripts/prepare.py                                     # builds data/clean/sections.jsonl
python scripts/eval_retrieval.py                              # BM25 baseline on the reviewed test set
python scripts/eval_retrieval.py --retriever my_retriever     # adds the own model and the fusion
python scripts/confidence_eval.py --retriever my_retriever    # abstention curve, writes results/
python rag.py search "notice to terminate a monthly lease"
```

For the LLM answer: set `GROQ_API_KEY` (or `GEMINI_API_KEY`) in your shell, never in a file, then `python rag.py ask "..."`.

## Limits

- The test set is AI-reviewed, not human-verified.
- Only the statutes present in the dataset are covered (Penal Code, CrPC, Transfer of Property Act, Qanun-e-Shahadat, Limitation Act, Muslim Family Laws Ordinance, Police law). Rent-control, labour and consumer statutes are not included.
- Small training set; retrieval only, not legal advice.

## Credits and AI assistance

- Statute data: Ahmed, U. (2026), *Pakistani Law Dataset*, Zenodo, DOI 10.5281/zenodo.20509007, CC BY 4.0.
- The tokenizer, model and training code were written with the help of Claude (Anthropic).
- The test-set review was done with AI assistance.

## License

Code: MIT, see `LICENSE`. Data in `data/`: CC BY 4.0 (same as the source dataset); credit this repo and the original Zenodo dataset.
