"""
indexing.py - Inverted index: term -> postings list.

Struktur:  postings[term] = {doc_id: tf, ...}
  - Kunci dictionary    = term (kamus / vocabulary)
  - Isi postings list   = dokumen yang memuat term + Term Frequency (TF)
  - Document Frequency  = panjang postings list = len(postings[term])
"""
import json
from collections import Counter


class InvertedIndex:
    def __init__(self):
        self.postings = {}      # term -> {doc_id: tf}
        self.doc_len = {}       # doc_id -> jumlah token (panjang dokumen)
        self.doc_order = {}     # doc_id -> urutan (untuk tie-break yang konsisten)

    @property
    def N(self):
        return len(self.doc_len)

    @property
    def avgdl(self):
        return sum(self.doc_len.values()) / self.N if self.N else 0.0

    @classmethod
    def build(cls, docs_tokens):
        """docs_tokens: dict {doc_id: [token, ...]}"""
        idx = cls()
        for pos, (doc_id, tokens) in enumerate(docs_tokens.items()):
            idx.doc_order[doc_id] = pos
            idx.doc_len[doc_id] = len(tokens)
            for term, tf in Counter(tokens).items():
                idx.postings.setdefault(term, {})[doc_id] = tf
        idx.postings = dict(sorted(idx.postings.items()))
        return idx

    def df(self, term):
        return len(self.postings.get(term, {}))

    def tf(self, term, doc_id):
        return self.postings.get(term, {}).get(doc_id, 0)

    def postings_list(self, term):
        return list(self.postings.get(term, {}).keys())

    def describe(self, term):
        p = self.postings.get(term, {})
        return {"term": term, "df": len(p), "postings": list(p.keys()), "tf": dict(p)}

    def save(self, path):
        data = {"N": self.N, "avgdl": self.avgdl, "doc_len": self.doc_len,
                "index": {t: {"df": len(p), "postings": p} for t, p in self.postings.items()}}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        idx = cls()
        idx.doc_len = data["doc_len"]
        idx.doc_order = {d: i for i, d in enumerate(idx.doc_len)}
        idx.postings = {t: v["postings"] for t, v in data["index"].items()}
        return idx
