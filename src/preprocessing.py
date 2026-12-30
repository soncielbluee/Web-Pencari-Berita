"""
preprocessing.py - Prapemrosesan teks Bahasa Indonesia untuk Temu Kembali Informasi.

Urutan tahap (dipakai SAMA PERSIS untuk dokumen dan query):
    1. Case folding        : huruf kecil semua
    2. Normalisasi         : buang URL, aksen, tanda baca; pisahkan tanda hubung
    3. Tokenisasi          : pecah teks menjadi token (kata)
    4. Filtering           : buang stopword, angka murni, token 1 huruf
    5. Stemming (Sastrawi) : ubah kata ke bentuk dasar (mis. "pembelajaran" -> "ajar")
"""
import re
import unicodedata

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Stopword tambahan di luar daftar bawaan Sastrawi (alasan: kata fungsi yang sangat
# sering muncul di artikel ensiklopedia sehingga tidak membedakan satu dokumen dari lainnya).
EXTRA_STOPWORDS = {"dimana", "yakni", "ialah", "tsb", "dll", "dsb", "dst", "dkk"}

# Kata yang sengaja TIDAK dibuang walaupun ada di daftar stopword (isi bila perlu).
KEEP_WORDS = set()


class Preprocessor:
    def __init__(self, use_stemming=True, extra_stopwords=EXTRA_STOPWORDS,
                 keep_words=KEEP_WORDS, min_len=2):
        self.use_stemming = use_stemming
        self.min_len = min_len
        self.stemmer = StemmerFactory().create_stemmer() if use_stemming else None
        base = set(StopWordRemoverFactory().get_stop_words())
        self.stopwords = (base | set(extra_stopwords)) - set(keep_words)
        self._stem_cache = {}          # cache: stemming Sastrawi cukup lambat

    # ---- 1. case folding ----
    @staticmethod
    def case_folding(text):
        return str(text).lower()

    # ---- 2. normalisasi ----
    @staticmethod
    def normalize(text):
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)            # buang URL
        text = unicodedata.normalize("NFKD", text)                     # "é" -> "e" + aksen
        text = "".join(c for c in text if not unicodedata.combining(c))  # buang aksen
        text = re.sub(r"[-–—_/]", " ", text)                           # "machine-learning" -> 2 kata
        text = re.sub(r"[^a-z0-9\s]", " ", text)                       # buang tanda baca/simbol
        return re.sub(r"\s+", " ", text).strip()

    # ---- 3. tokenisasi ----
    @staticmethod
    def tokenize(text):
        return text.split()

    # ---- 4. filtering ----
    def remove_stopwords(self, tokens):
        return [t for t in tokens
                if t not in self.stopwords and not t.isdigit() and len(t) >= self.min_len]

    # ---- 5. stemming ----
    def stem_word(self, word):
        """Stem satu kata (dengan cache). Dipakai juga untuk membuat snippet."""
        word = re.sub(r"[^a-z0-9]", "", self.case_folding(word))
        if not word or not self.use_stemming:
            return word
        if word not in self._stem_cache:
            self._stem_cache[word] = self.stemmer.stem(word)
        return self._stem_cache[word]

    def stem_tokens(self, tokens):
        return [self.stem_word(t) for t in tokens]

    # ---- pipeline lengkap ----
    def preprocess(self, text):
        """Teks mentah -> list token akhir (siap diindeks / dipakai sebagai query)."""
        tokens = self.tokenize(self.normalize(self.case_folding(text)))
        tokens = self.remove_stopwords(tokens)
        tokens = self.stem_tokens(tokens)
        return [t for t in tokens if t]

    def steps(self, text):
        """Hasil tiap tahap (untuk ditampilkan sebagai contoh sebelum/sesudah)."""
        s1 = self.case_folding(text)
        s2 = self.normalize(s1)
        s3 = self.tokenize(s2)
        s4 = self.remove_stopwords(s3)
        s5 = [t for t in self.stem_tokens(s4) if t]
        return {"1_case_folding": s1, "2_normalisasi": s2, "3_tokenisasi": s3,
                "4_stopword_removal": s4, "5_stemming": s5}


def prepare_collection(df, pre, min_tokens=5):
    """
    Membersihkan koleksi dokumen hasil Tugas 1 lalu menghasilkan token tiap dokumen.
    Penanganan: nilai kosong, duplikat (url/judul/isi), dan dokumen tanpa token.
    Teks yang diindeks = judul + isi (judul biasanya memuat istilah paling penting).
    """
    need = ["doc_id", "title", "url", "content"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ada di dataset: {missing}")

    stats = {"awal": len(df)}
    d = df.copy()
    d["title"] = d["title"].fillna("").astype(str).str.strip()
    d["content"] = d["content"].fillna("").astype(str).str.strip()
    d = d[(d["title"] != "") & (d["content"] != "")]
    stats["setelah_hapus_kosong"] = len(d)

    d = d.drop_duplicates(subset="url").drop_duplicates(subset="title").drop_duplicates(subset="content")
    stats["setelah_hapus_duplikat"] = len(d)

    d["text_index"] = d["title"] + ". " + d["content"]
    d["text_clean"] = d["text_index"].map(lambda t: pre.normalize(pre.case_folding(t)))
    d["tokens"] = d["text_index"].map(pre.preprocess)
    d["n_tokens"] = d["tokens"].map(len)
    d = d[d["n_tokens"] >= min_tokens]
    stats["setelah_hapus_tanpa_token"] = len(d)
    return d.reset_index(drop=True), stats
