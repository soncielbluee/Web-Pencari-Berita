import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import search
import state
import ui
from bm25 import BM25Retriever


def _tokens_html(tokens):
    return "".join(f'<span class="chip">{ui.esc(t)}</span>' for t in tokens) or "<i>(kosong)</i>"


def render():
    ui.title("Bedah Query", "Lihat bagaimana query diproses, diindeks, dan diberi skor.")
    corpus = state.get_corpus()
    query = st.text_input("Query", value="penerapan kecerdasan buatan dalam bidang kesehatan").strip()
    if not query:
        st.warning("Query masih kosong.")
        return
    t1, t2, t3 = st.tabs(["1 · Preprocessing", "2 · Inverted index", "3 · Skor BM25"])
    steps = corpus.pre.steps(query)
    tokens = steps["5_stemming"]
    terms = list(dict.fromkeys(tokens))

    with t1:
        for name, key in [("Case folding", "1_case_folding"), ("Normalisasi", "2_normalisasi"),
                          ("Tokenisasi", "3_tokenisasi"), ("Stopword removal", "4_stopword_removal"),
                          ("Stemming (Sastrawi)", "5_stemming")]:
            v = steps[key]
            body = _tokens_html(v) if isinstance(v, list) else ui.esc(v) or "<i>(kosong)</i>"
            st.html(f'<div class="box step"><h5>{name}</h5><div class="scroll">{body}</div></div>')

    if not tokens:
        for tab in (t2, t3):
            tab.info("Tidak ada token tersisa setelah preprocessing (mis. hanya stopword atau angka).")
        return

    with t2:
        st.dataframe(pd.DataFrame([{"term": t, "DF": corpus.index.df(t),
                                    "IDF (BM25)": corpus.bm25.idf.get(t)} for t in terms]),
                     hide_index=True, width="stretch")
        term = st.selectbox("Lihat postings list untuk term", terms)
        info = corpus.index.describe(term)
        if not info["df"]:
            st.info("Term ini tidak ada di kamus, sehingga tidak punya postings.")
        else:
            st.caption(f"DF = {info['df']} dari {corpus.index.N} dokumen")
            st.dataframe(pd.DataFrame(
                [{"doc_id": d, "judul": corpus.docs.loc[d, "title"], "TF": tf} for d, tf in info["tf"].items()]
            ).sort_values("TF", ascending=False, kind="stable"), hide_index=True, width="stretch")

    with t3:
        st.caption("Eksperimen parameter. Slider hanya berlaku di halaman ini; pencarian dan evaluasi "
                   f"tetap memakai k1={search.BM25_K1}, b={search.BM25_B}.")
        c1, c2 = st.columns(2)
        k1 = c1.slider("k1 (saturasi TF)", 0.0, 3.0, search.BM25_K1, 0.1)
        b = c2.slider("b (normalisasi panjang)", 0.0, 1.0, search.BM25_B, 0.05)
        exp = BM25Retriever(corpus.index, k1=k1, b=b)
        ranked = exp.score(tokens)[:10]
        if not ranked:
            st.info("Tidak ada dokumen yang memuat kata pada query.")
            return
        base = {d: i for i, (d, _) in enumerate(corpus.bm25.score(tokens), 1)}
        st.markdown("**Top-10 dengan parameter eksperimen**")
        st.dataframe(pd.DataFrame([
            {"rank": i, "doc_id": d, "judul": corpus.docs.loc[d, "title"], "skor": round(s, 4),
             "rank default": base[d], "perubahan": "tetap" if base[d] == i else
             (f"▲ {base[d] - i}" if base[d] > i else f"▼ {i - base[d]}")}
            for i, (d, s) in enumerate(ranked, 1)]), hide_index=True, width="stretch")

        doc = st.selectbox("Rincian skor per term untuk dokumen", [d for d, _ in ranked],
                           format_func=lambda d: f"{d} · {corpus.docs.loc[d, 'title']}")
        detail = pd.DataFrame(exp.explain(tokens, doc))
        fig = go.Figure(go.Bar(x=detail["term"], y=detail["skor_term"],
                               marker=dict(color=ui.TEAL, cornerradius=4),
                               hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
        fig.update_yaxes(title="Kontribusi skor")
        fig.update_xaxes(type="category")
        ui.chart(fig, 300)
        st.dataframe(detail, hide_index=True, width="stretch")
        st.caption(f"Total skor = {detail['skor_term'].sum():.4f}")
