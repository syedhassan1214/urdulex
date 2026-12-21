import re
from collections import Counter


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def ngrams(word, n=3):
    w = "<" + word + ">"
    return [w[i:i + n] for i in range(len(w) - n + 1)]


def tokens(text, n=3):
    out = []
    for w in normalize(text).split():
        out += ngrams(w, n)
    return out


def build_vocab(texts, min_count=2, max_size=30000):
    cnt = Counter()
    for t in texts:
        cnt.update(tokens(t))
    keep = [tok for tok, c in cnt.most_common(max_size) if c >= min_count]
    return {tok: i for i, tok in enumerate(keep, start=1)}   # 0 = unknown


def encode(text, vocab):
    return [vocab.get(t, 0) for t in tokens(text)]
