import json
import numpy as np
import torch
from my_tokenizer import encode
from my_model import Encoder, pack

_dev = "cuda" if torch.cuda.is_available() else "cpu"
_vocab = json.load(open("vocab.json", encoding="utf-8"))
_ck = torch.load("model.pt", map_location=_dev)
_model = Encoder(_ck["vocab_size"], _ck["dim"]).to(_dev)   # idf buffer state se aata hai
_model.load_state_dict(_ck["state"]); _model.eval()


def _enc(texts, mx):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            ids = [encode(t, _vocab)[:mx] for t in texts[i:i + 256]]
            out.append(_model(*pack(ids, _dev)).cpu().numpy())
    return np.concatenate(out)


def encode_queries(texts):
    return _enc(list(texts), 120)


def encode_docs(texts):
    return _enc(list(texts), 800)
