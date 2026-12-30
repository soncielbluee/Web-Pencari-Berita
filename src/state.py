"""state.py - Cache Streamlit untuk koleksi, model, dan embedding."""
from contextlib import contextmanager

import streamlit as st

import search
import ui


@st.cache_resource(show_spinner=False, max_entries=1)
def _corpus(path, data_hash):
    return search.Corpus(path)


@st.cache_resource(show_spinner=False)
def load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(search.MODEL_NAME)


@st.cache_resource(show_spinner=False, max_entries=1)
def _embeddings(data_hash, _corpus_obj):
    return search.load_embeddings(_corpus_obj, load_model())


@st.cache_data(show_spinner=False, max_entries=500)
def _query_vector(query):
    return search.encode_query(load_model(), query)


@contextmanager
def loading(text):
    """Animasi orbit selama proses berjalan."""
    slot = st.empty()
    slot.html(ui.orbit(text))
    try:
        yield
    finally:
        slot.empty()


def get_corpus():
    """Koleksi dokumen; menghentikan halaman dengan pesan jelas bila dataset bermasalah."""
    path = search.find_dataset()
    if path is None:
        st.error("**File dataset tidak ditemukan.** Letakkan `dataset_crawling_ir.csv` di folder "
                 "`data/`, atau unggah di bawah ini.")
        up = st.file_uploader("Unggah dataset_crawling_ir.csv", type="csv")
        if up is not None:
            search.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            search.DATA_PATH.write_bytes(up.getvalue())
            st.rerun()
        st.stop()
    try:
        data_hash = search.file_hash(path)
        with loading("Membaca dan mengindeks dokumen…"):
            corpus = _corpus(str(path), data_hash)
    except Exception as e:  # noqa: BLE001 - tampilkan penyebabnya kepada pengguna
        st.error(f"Dataset `{path.name}` tidak bisa diproses: {e}")
        st.info("Kolom wajib: `doc_id`, `title`, `url`, `content`. "
                "Perbaiki atau ganti file, lalu muat ulang halaman.")
        st.stop()
    st.session_state["data_hash"] = data_hash
    return corpus


def get_embeddings(corpus):
    try:
        with loading("Menyiapkan model semantik… (pertama kali bisa beberapa menit)"):
            return _embeddings(st.session_state["data_hash"], corpus)
    except Exception as e:  # noqa: BLE001
        raise search.SemanticUnavailable(str(e)) from e


def semantic(corpus, query):
    emb = get_embeddings(corpus)
    try:
        with loading("Model sedang memahami query…"):
            return search.semantic_full(corpus, emb, _query_vector(query))
    except Exception as e:  # noqa: BLE001
        raise search.SemanticUnavailable(str(e)) from e


def rank(corpus, method, query):
    sem = semantic(corpus, query) if method in ("Semantic", "Hybrid") else None
    return search.rank(corpus, method, query, sem)


def semantic_error(e):
    st.error("**Model semantik tidak bisa disiapkan.** Pastikan `sentence-transformers` terpasang "
             "dan komputer tersambung ke internet saat pertama kali menjalankan (untuk mengunduh "
             "model). Metode TF-IDF dan BM25 tetap bisa dipakai.")
    st.caption(f"Rincian: {e}")
