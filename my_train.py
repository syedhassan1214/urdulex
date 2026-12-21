import json, random
import torch
import torch.nn.functional as F
from my_tokenizer import build_vocab, encode
from my_model import Encoder, pack, make_idf

DOC_MAX = 800     # dafa ke shuru ke itne tukre
Q_MAX = 120


def _ids(text, vocab, mx):
    return encode(text, vocab)[:mx]


def evaluate(model, vocab, pairs, sec_ids, doc_ids, dev):
    """val/test pairs par Recall@1/5/10 aur MRR (sab dafaat ke muqable)."""
    model.eval()
    with torch.no_grad():
        D = model(*pack(doc_ids, dev))
        Q = model(*pack([_ids(p[0], vocab, Q_MAX) for p in pairs], dev))
        S = Q @ D.T
        gold = torch.tensor([sec_ids.index(p[2]) for p in pairs], device=dev)
        rank = (S > S.gather(1, gold[:, None])).sum(1) + 1
    r = rank.float()
    return {"R@1": (r <= 1).float().mean().item(), "R@5": (r <= 5).float().mean().item(),
            "R@10": (r <= 10).float().mean().item(), "MRR": (1 / r).mean().item()}


def pseudo_query(text, rng, lo=5, hi=18):
    """Dafa ke andar se ek chhota hissa (label-free): is se model dafa ke tukron ko seekhta hai."""
    w = text.split()
    if len(w) <= lo: return text
    k = rng.randint(lo, min(hi, len(w)))
    s = rng.randint(0, len(w) - k)
    return " ".join(w[s:s + k])


def train(train_pairs, val_pairs, sec_text, dim=256, epochs=30, batch=64, lr=3e-3, tok_drop=0.2,
          pseudo=True, seed=0, out_prefix="."):
    rng = random.Random(seed); torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sec_ids = list(sec_text.keys())
    # vocabulary: train sawal + saari dafaat ka text (bina label ke). Val/test sawal shamil NAHI.
    vocab = build_vocab([p[0] for p in train_pairs] + list(sec_text.values()), min_count=2, max_size=60000)
    json.dump(vocab, open(f"{out_prefix}/vocab.json", "w"), ensure_ascii=False)
    print("vocab size:", len(vocab))
    doc_ids = [_ids(sec_text[s], vocab, DOC_MAX) for s in sec_ids]
    idf = make_idf(vocab, doc_ids + [_ids(p[0], vocab, Q_MAX) for p in train_pairs])
    D_pack = pack(doc_ids, dev)
    real = [(_ids(p[0], vocab, Q_MAX), sec_ids.index(p[2])) for p in train_pairs]
    texts = [sec_text[s] for s in sec_ids]
    model = Encoder(len(vocab), dim, idf).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    per_epoch = len(real) + (len(texts) if pseudo else 0)
    steps = (per_epoch + batch - 1) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    best, best_ep = -1, 0
    for ep in range(1, epochs + 1):
        data = list(real)
        if pseudo:
            data += [(_ids(pseudo_query(t, rng), vocab, Q_MAX), j) for j, t in enumerate(texts)]
        rng.shuffle(data); model.train(); tot = 0
        for b in range(0, len(data), batch):
            chunk = data[b:b + batch]
            qs = [[t for t in q if rng.random() > tok_drop] for q, _ in chunk]
            Q = model(*pack(qs, dev)); D = model(*D_pack)
            logits = model.logit_scale.exp().clamp(max=100) * (Q @ D.T)
            loss = F.cross_entropy(logits, torch.tensor([g for _, g in chunk], device=dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        if ep % 2 == 0 or ep == epochs:
            m = evaluate(model, vocab, val_pairs, sec_ids, doc_ids, dev)
            print(f"epoch {ep:3d} | loss {tot/steps:.3f} | val R@1 {m['R@1']:.3f} R@5 {m['R@5']:.3f} R@10 {m['R@10']:.3f} MRR {m['MRR']:.3f}")
            if m["MRR"] > best:
                best, best_ep = m["MRR"], ep
                torch.save({"state": model.state_dict(), "dim": dim, "vocab_size": len(vocab)}, f"{out_prefix}/model.pt")
    print("best val MRR", round(best, 3), "epoch", best_ep, "-> model.pt save ho gaya")
