"""
tfidf_retrieval.py - TF-IDF + Vector Space Model + Cosine Similarity (implementasi sendiri),
plus pembanding dengan scikit-learn.

Rumus yang dipakai:
    TF (log-scaled)  : w_tf(t,d) = 1 + log10(tf(t,d))   jika tf > 0, selain itu 0
    IDF              : idf(t)    = log10(N / df(t))
    TF-IDF           : w(t,d)    = w_tf(t,d) * idf(t)
    Query            : w(t,q)    = (1 + log10(tf(t,q))) * idf(t)   (skema yang sama dengan dokumen)
    Cosine           : cos(q,d)  = sum_t w(t,q)*w(t,d) / ( ||q|| * ||d|| )
"""
import math
from collections import Counter


def tf_weight(tf):
    return 1.0 + math.log10(tf) if tf > 0 else 0.0


class TfidfRetriever:
    def __init__(self, index):
        self.index = index
        N = index.N
        self.idf = {t: math.log10(N / len(p)) for t, p in index.postings.items()}

        # Vektor dokumen (sparse): doc_id -> {term: bobot tf-idf}
        self.doc_vectors = {d: {} for d in index.doc_len}
        for t, plist in index.postings.items():
            for d, tf in plist.items():
                self.doc_vectors[d][t] = tf_weight(tf) * self.idf[t]
        self.doc_norm = {d: math.sqrt(sum(w * w for w in v.values()))
                         for d, v in self.doc_vectors.items()}

    def query_vector(self, q_tokens):
        counts = Counter(q_tokens)
        return {t: tf_weight(c) * self.idf[t] for t, c in counts.items() if t in self.idf}

    def score(self, q_tokens):
        """
        Retrieval kandidat lewat inverted index (hanya dokumen yang memuat >= 1 term query),
        lalu hitung cosine similarity. Return: [(doc_id, skor)] urut skor menurun.
        """
        qv = self.query_vector(q_tokens)
        q_norm = math.sqrt(sum(w * w for w in qv.values()))
        if q_norm == 0:
            return []
        dot = {}
        for t, qw in qv.items():
            for d in self.index.postings[t]:
                dot[d] = dot.get(d, 0.0) + qw * self.doc_vectors[d][t]
        scores = [(d, s / (q_norm * self.doc_norm[d])) for d, s in dot.items()
                  if self.doc_norm[d] > 0 and s > 0]
        scores.sort(key=lambda x: (-x[1], self.index.doc_order[x[0]]))
        return scores


class SklearnTfidfRetriever:
    """Pembanding: TfidfVectorizer + cosine_similarity dari scikit-learn.
    (Rumusnya sedikit berbeda: tf mentah, idf = ln((1+N)/(1+df))+1, vektor di-L2-normalize.)"""
    def __init__(self, docs_tokens):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.doc_ids = list(docs_tokens)
        self.vec = TfidfVectorizer(analyzer=lambda toks: toks)   # input sudah berupa token
        self.matrix = self.vec.fit_transform([docs_tokens[d] for d in self.doc_ids])

    def score(self, q_tokens):
        from sklearn.metrics.pairwise import cosine_similarity
        sims = cosine_similarity(self.vec.transform([q_tokens]), self.matrix).ravel()
        ranked = [(self.doc_ids[i], float(s)) for i, s in enumerate(sims) if s > 0]
        ranked.sort(key=lambda x: -x[1])
        return ranked
