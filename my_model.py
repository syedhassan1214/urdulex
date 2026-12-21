import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """Tukron ke numbers -> ek vector (L2-normalized). Sawal aur dafa dono isi se guzarte hain.
    Har tukre ka wazan idf se (nadir tukre zyada ahem), bilkul BM25 ki tarah, lekin embedding seekhi hui."""

    def __init__(self, vocab_size, dim=256, idf=None):
        super().__init__()
        self.dim = dim
        self.emb = nn.EmbeddingBag(vocab_size + 1, dim, mode="sum", padding_idx=0)
        self.proj = nn.Linear(dim, dim)
        self.logit_scale = nn.Parameter(torch.tensor(3.0))   # exp(3) ~ 20
        w = torch.ones(vocab_size + 1) if idf is None else torch.as_tensor(idf, dtype=torch.float32)
        w[0] = 0.0
        self.register_buffer("idf", w)

    def forward(self, ids, offsets):
        x = self.emb(ids, offsets, per_sample_weights=self.idf[ids])
        x = x + self.proj(x)
        return F.normalize(x, dim=-1)


def make_idf(vocab, texts_ids):
    """texts_ids: har dafa/sawal ke token-id lists. idf = log(N/df) + 1."""
    df = [0] * (len(vocab) + 1)
    for ids in texts_ids:
        for t in set(ids):
            df[t] += 1
    n = max(1, len(texts_ids))
    return [0.0] + [math.log((n + 1) / (df[i] + 1)) + 1.0 for i in range(1, len(vocab) + 1)]


def pack(id_lists, device="cpu"):
    """Alag alag lambai ki lists ko EmbeddingBag ke format (ids, offsets) mein badlo."""
    lens = [len(x) for x in id_lists]
    offsets = torch.tensor([0] + lens[:-1], dtype=torch.long).cumsum(0)
    flat = [i for x in id_lists for i in x] or [0]
    return torch.tensor(flat, dtype=torch.long, device=device), offsets.to(device)
