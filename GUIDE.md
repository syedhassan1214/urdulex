# UrduLex: tarteeb (model aap khud likhenge, ye guide sirf raasta dikhati hai)

## A. Data tayyar (scripts ready hain)
1. `data\clean\combined_legal_dataset.csv` maujood ho.
2. `python scripts\prepare.py`  -> `data\clean\sections.jsonl` (dafaat) aur `qa_lawyers.jsonl`.
   Dekhein ke dafaat ki tadaad aur har Act ki ginti theek hai. Jo dafaat "repealed" hain unhein train se hata sakte hain.
3. Key set karke (`set GROQ_API_KEY=...`): `python scripts\draft_questions.py --limit 50`, theek chale to bina limit ke.
   -> `data\qa\questions.csv` (har dafa ke 4 sawal: 2 English, 2 Roman Urdu). Ye sirf AI MASAUDA hai.
4. **Test set aap ka asal hathiyar hai.** `split=test` wali rows mein se kam az kam 100 khud parhein: ghalat/ajeeb sawal theek ya delete karein,
   aur theek wali par `keep` column mein `y` likhein. Apne haath se 30-50 nayi Roman Urdu sawal bhi jodein (source=manual).
   Test dafaat training mein kabhi nahi jate (split dafa ke hisaab se hota hai).

## B. Baseline
`python scripts\eval_retrieval.py` -> BM25 ka Recall@1/5/10 aur MRR, English aur Roman Urdu alag. Ye number note kar lein.

## C. Apna model (aap likhein)
Tarteeb: 1) tokenizer (BPE ya character n-gram, khud) 2) encoder (embedding + positional + self-attention + FFN, `nn.Transformer` nahi)
3) mean pooling + normalize 4) contrastive loss (InfoNCE) 5) training loop (AdamW, warmup, val par best checkpoint).
Pehle 20-30 jodiyon par overfit karwa kar dekhein (loss ~0 hona chahiye), phir poore data par.
Train jodiyan: `split=train` ke sawal -> dafa ka text (`ulex.data.doc_text`). Same dafa ke do sawal ek batch mein hon to usay "ghalat" na ginein.
Colab/Kaggle GPU par chalayein.

## D. Apne model ko naapna
Ek file `my_retriever.py` banayein jis mein ye 2 functions hon (output L2-normalized numpy array):
    encode_queries(list_of_str)  ->  [N, D]
    encode_docs(list_of_str)     ->  [M, D]
Phir: `python scripts\eval_retrieval.py --retriever my_retriever`
Table mein BM25, Apna model, aur BM25+Apna model teeno ayenge.

## E. Experiments (har ek ka alag row results mein)
layers 2 vs 4 | dimension 128 vs 256 | sirf AI sawal vs AI + title jodiyan | hard negatives (BM25 ke ghalat top nateeje) ke saath/baghair.
Failure analysis: 20 sawal jahan model ghalat tha, aur wajah (Roman Urdu spelling? bohat milte-julte dafaat?).

## F. Publish
GitHub (README: masla, data ka source aur licence CC BY 4.0 + Zenodo ka link, results table, failure analysis), Hugging Face (weights + demo),
LinkedIn article. Jo dataset Zenodo se liya uska hawala zaroor dein: Ahmed, U. (2026) Pakistani Law Dataset, Zenodo, DOI 10.5281/zenodo.20509007.
Ye qanooni mashwara nahi, sirf maloomat hai: README mein saaf likhein.
