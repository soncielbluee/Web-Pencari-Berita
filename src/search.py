"""
search.py - Inti pencarian, setara dengan sel notebook (tanpa ketergantungan Streamlit).

Berisi: pemuatan koleksi, chunking, cache embedding, empat metode pencarian,
metrik evaluasi, dan pembuatan lembar penilaian (pooling).
"""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from bm25 import BM25Retriever
from indexing import InvertedIndex
from preprocessing import Preprocessor, prepare_collection
from tfidf_retrieval import TfidfRetriever

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "dataset_crawling_ir.csv"
ALT_DATA_PATH = ROOT / "dataset_crawling_ir.csv"
EMB_PATH = ROOT / "data" / "chunk_embeddings.npy"
EMB_META_PATH = ROOT / "data" / "chunk_embeddings.meta.json"
SHEET_PATH = ROOT / "evaluation" / "lembar_penilaian.csv"

MODEL_NAME = "intfloat/multilingual-e5-base"
CHUNK_WORDS, OVERLAP = 200, 40
BM25_K1, BM25_B = 1.2, 0.75
RRF_K = 60
POOL_DEPTH = 10
K = 5

METHOD_NAMES = ["TF-IDF", "BM25", "Semantic", "Hybrid"]
METRIC_COLS = [f"P@{K}", f"R@{K}", "MRR@10", "MAP@10"]

QUERIES = [
    ("Q01", "pembelajaran mesin", "tugas2"),
    ("Q02", "jaringan saraf tiruan", "tugas2"),
    ("Q03", "pemrosesan bahasa alami", "tugas2"),
    ("Q04", "visi komputer", "tugas2"),
    ("Q05", "etika kecerdasan buatan", "tugas2"),
    ("Q06", "model bahasa besar", "tugas2"),
    ("Q07", "robot", "tugas2"),
    ("Q08", "chatbot", "tugas2"),
    ("Q09", "algoritma", "tugas2"),
    ("Q10", "penerapan kecerdasan buatan dalam bidang kesehatan", "tugas2"),
    ("Q11", "dampak kecerdasan buatan terhadap pekerjaan manusia", "tugas2"),
    ("Q12", "program yang bisa diajak mengobrol seperti manusia", "parafrasa"),
    ("Q13", "kendaraan yang bisa berjalan sendiri tanpa sopir", "parafrasa"),
    ("Q14", "bahaya jika mesin pintar tidak lagi bisa diatur manusia", "parafrasa"),
    ("Q15", "komputer mengarang jawaban yang tidak sesuai fakta", "parafrasa"),
]


class SemanticUnavailable(RuntimeError):
    """Model atau embedding tidak bisa disiapkan."""


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_dataset():
    """Lokasi dataset (data/ atau folder utama); None jika tidak ada."""
    for p in (DATA_PATH, ALT_DATA_PATH):
        if p.exists():
            return p
    return None


def chunk_words(text, size=CHUNK_WORDS, overlap=OVERLAP):
    w = text.split()
    out, i = [], 0
    while True:
        out.append(" ".join(w[i:i + size]))
        if i + size >= len(w):
            return out
        i += size - overlap


class Corpus:
    """Koleksi dokumen beserta indeks klasik dan potongan teks."""

    def __init__(self, data_path):
        df_raw = pd.read_csv(data_path)
        self.pre = Preprocessor()
        docs, self.stats = prepare_collection(df_raw, self.pre)
        if docs.empty:
            raise ValueError("Tidak ada dokumen yang tersisa setelah pembersihan.")
        self.docs = docs.set_index("doc_id", drop=False)
        self.doc_ids = list(self.docs["doc_id"])
        self.index = InvertedIndex.build(dict(zip(self.docs["doc_id"], self.docs["tokens"])))
        self.tfidf = TfidfRetriever(self.index)
        self.bm25 = BM25Retriever(self.index, k1=BM25_K1, b=BM25_B)

        self.chunk_doc, self.chunk_text, self.chunk_input = [], [], []
        for r in self.docs.itertuples():
            for c in chunk_words(r.content):
                self.chunk_doc.append(r.doc_id)
                self.chunk_text.append(c)
                self.chunk_input.append(f"passage: {r.title}. {c}")
        self.chunk_rows = {d: [] for d in self.doc_ids}
        for i, d in enumerate(self.chunk_doc):
            self.chunk_rows[d].append(i)

    def fingerprint(self):
        """Sidik jari isi yang di-embed; berubah jika dataset atau chunking berubah."""
        h = hashlib.sha256(MODEL_NAME.encode())
        for t in self.chunk_input:
            h.update(t.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()


def load_embeddings(corpus, model, emb_path=EMB_PATH, meta_path=EMB_META_PATH):
    """Muat embedding dari disk bila masih cocok; selain itu hitung ulang dan simpan."""
    fp = corpus.fingerprint()
    if os.path.exists(emb_path) and os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            emb = np.load(emb_path)
            if meta.get("fingerprint") == fp and len(emb) == len(corpus.chunk_input):
                return emb
        except (OSError, ValueError):
            pass    # cache rusak: hitung ulang
    emb = model.encode(corpus.chunk_input, batch_size=32, normalize_embeddings=True,
                       show_progress_bar=True)
    os.makedirs(os.path.dirname(emb_path), exist_ok=True)
    np.save(emb_path, emb)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL_NAME, "fingerprint": fp, "chunks": len(emb)}, f)
    return emb


def encode_query(model, query):
    return model.encode([f"query: {query}"], normalize_embeddings=True)[0]


def semantic_full(corpus, emb, q_vec):
    """[(doc_id, skor, indeks_potongan_terbaik)] urut skor menurun."""
    sim = emb @ q_vec
    res = []
    for d in corpus.doc_ids:
        best = max(corpus.chunk_rows[d], key=lambda i: sim[i])
        res.append((d, float(sim[best]), best))
    return sorted(res, key=lambda x: -x[1])


def rrf(corpus, rankings, k=RRF_K):
    score = {}
    for ranking in rankings:
        for r, (d, _) in enumerate(ranking, 1):
            score[d] = score.get(d, 0.0) + 1 / (k + r)
    return sorted(score.items(), key=lambda x: (-x[1], corpus.index.doc_order[x[0]]))


def rank(corpus, method, query, semantic=None):
    """
    Peringkat lengkap [(doc_id, skor)] untuk satu metode.
    `semantic` = hasil semantic_full(); wajib untuk Semantic dan Hybrid.
    """
    if method == "TF-IDF":
        return corpus.tfidf.score(corpus.pre.preprocess(query))
    if method == "BM25":
        return corpus.bm25.score(corpus.pre.preprocess(query))
    if semantic is None:
        raise SemanticUnavailable("Hasil semantik belum tersedia.")
    sem = [(d, s) for d, s, _ in semantic]
    if method == "Semantic":
        return sem
    if method == "Hybrid":
        return rrf(corpus, (rank(corpus, "BM25", query), sem))
    raise ValueError(f"Metode tidak dikenal: {method}")


def lexical_chunk(corpus, doc_id, query):
    """Cadangan cuplikan bila model tidak tersedia: potongan dengan kata query terbanyak."""
    stems = set(corpus.pre.preprocess(query))

    def hits(i):
        words = re.findall(r"\w+", corpus.chunk_text[i])
        return sum(corpus.pre.stem_word(w) in stems for w in words)

    return max(corpus.chunk_rows[doc_id], key=hits)


# ---------------------------------------------------------------- evaluasi
def read_sheet(source):
    return pd.read_csv(source, sep=None, engine="python", encoding="utf-8-sig")


def check_sheet(sheet):
    """(labels, jumlah_baris_belum_valid). ValueError bila kolom wajib tidak ada."""
    missing = [c for c in ("query_id", "doc_id", "label") if c not in sheet.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ada pada lembar penilaian: {', '.join(missing)}")
    labels = pd.to_numeric(sheet["label"], errors="coerce")
    return labels, int((~labels.isin([0, 1])).sum())


def metrics(ranked, rel):
    top = ranked[:10]
    hits, ap, rr = 0, 0.0, 0.0
    for i, d in enumerate(top, 1):
        if d in rel:
            hits += 1
            ap += hits / i
            rr = rr or 1 / i
    n = sum(d in rel for d in ranked[:K])
    return {f"P@{K}": n / K, f"R@{K}": n / len(rel), "MRR@10": rr, "MAP@10": ap / min(len(rel), 10)}


def qrels_from_sheet(sheet, labels):
    return {q: set(sheet[(sheet.query_id == q) & (labels == 1)].doc_id) for q, _, _ in QUERIES}


def evaluate(rank_fn, qrels):
    """
    rank_fn(method, query) -> [(doc_id, skor)].
    Return (per_query, rata, rata_kelompok, query_tanpa_relevan).
    """
    rows = []
    kosong = [q for q, v in qrels.items() if not v]
    for qid, text, kelompok in QUERIES:
        if qrels[qid]:
            for m in METHOD_NAMES:
                rows.append({"query_id": qid, "kelompok": kelompok, "metode": m,
                             "n_relevan": len(qrels[qid]),
                             **metrics([d for d, _ in rank_fn(m, text)], qrels[qid])})
    if not rows:
        return None, None, None, kosong
    per_query = pd.DataFrame(rows)
    rata = per_query.groupby("metode")[METRIC_COLS].mean().reindex(METHOD_NAMES)
    rata_kelompok = per_query.groupby(["kelompok", "metode"])[METRIC_COLS].mean()
    return per_query, rata, rata_kelompok, kosong


def build_sheet(corpus, rank_fn, semantic_fn):
    """Lembar penilaian KOSONG (pooling Top-10 keempat metode), sama seperti notebook."""
    rows = []
    for qid, text, _ in QUERIES:
        pool = set()
        for m in METHOD_NAMES:
            pool |= {d for d, _ in rank_fn(m, text)[:POOL_DEPTH]}
        best = {d: i for d, _, i in semantic_fn(text)}
        for d in sorted(pool):
            rows.append({"query_id": qid, "query": text, "doc_id": d,
                         "judul": corpus.docs.loc[d, "title"], "url": corpus.docs.loc[d, "url"],
                         "awal_artikel": corpus.docs.loc[d, "content"][:300],
                         "potongan_paling_mirip": corpus.chunk_text[best[d]][:500], "label": ""})
    return pd.DataFrame(rows).sample(frac=1, random_state=42).sort_values("query_id", kind="stable")
