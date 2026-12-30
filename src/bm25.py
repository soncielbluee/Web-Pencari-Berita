"""
bm25.py - BM25 (Okapi BM25) implementasi sendiri.

    score(q,d) = sum_{t in q} IDF(t) * [ tf(t,d) * (k1 + 1) ] / [ tf(t,d) + k1 * (1 - b + b * |d|/avgdl) ]
    IDF(t)     = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )      (varian Lucene: selalu >= 0)

    k1 : mengatur saturasi TF  (k1 kecil -> saturasi cepat; k1 = 0 -> TF diabaikan)
    b  : mengatur normalisasi panjang dokumen (b = 0 -> tanpa normalisasi; b = 1 -> penuh)
    Default: k1 = 1.2, b = 0.75
"""
import math


class BM25Retriever:
    def __init__(self, index, k1=1.2, b=0.75):
        self.index = index
        self.k1, self.b = k1, b
        N = index.N
        self.idf = {t: math.log(1 + (N - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in index.postings.items()}

    def term_score(self, term, tf, dl):
        """Kontribusi satu term pada satu dokumen."""
        norm = 1 - self.b + self.b * dl / self.index.avgdl
        return self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * norm)

    def score(self, q_tokens):
        terms = [t for t in dict.fromkeys(q_tokens) if t in self.idf]   # term unik, urutan terjaga
        acc = {}
        for t in terms:
            for d, tf in self.index.postings[t].items():
                acc[d] = acc.get(d, 0.0) + self.term_score(t, tf, self.index.doc_len[d])
        ranked = [(d, s) for d, s in acc.items() if s > 0]
        ranked.sort(key=lambda x: (-x[1], self.index.doc_order[x[0]]))
        return ranked

    def explain(self, q_tokens, doc_id):
        """Rincian skor per term untuk satu dokumen (berguna untuk analisis)."""
        rows = []
        dl = self.index.doc_len[doc_id]
        for t in dict.fromkeys(q_tokens):
            if t not in self.idf:
                continue
            tf = self.index.tf(t, doc_id)
            rows.append({"term": t, "tf": tf, "df": self.index.df(t), "idf": self.idf[t],
                         "doc_len": dl, "avgdl": self.index.avgdl,
                         "skor_term": self.term_score(t, tf, dl) if tf else 0.0})
        return rows
