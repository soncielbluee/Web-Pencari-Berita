import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

import search
import state
import ui

SYMBOLS = ["circle", "square", "diamond", "cross", "triangle-up", "x", "pentagon", "star", "hexagon"]


@st.cache_resource(show_spinner=False, max_entries=1)
def _projection(data_hash, _corpus, _emb):
    """Vektor dokumen = rata-rata vektor potongannya (hanya untuk visualisasi)."""
    vecs = np.vstack([_emb[_corpus.chunk_rows[d]].mean(axis=0) for d in _corpus.doc_ids])
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    pca = PCA(n_components=2, random_state=42).fit(vecs)
    return pca, pca.transform(vecs)


def render():
    ui.title("Peta Semantik", "Seluruh dokumen diproyeksikan ke 2D. Titik yang berdekatan cenderung bermakna mirip.")
    corpus = state.get_corpus()
    if len(corpus.doc_ids) < 3:
        st.info("Butuh minimal 3 dokumen untuk membuat peta.")
        return
    query = st.text_input("Query yang ingin dipetakan", value="kendaraan yang bisa berjalan sendiri tanpa sopir").strip()
    try:
        emb = state.get_embeddings(corpus)
        sem = state.semantic(corpus, query) if query else None
        pca, xy = _projection(st.session_state["data_hash"], corpus, emb)
    except search.SemanticUnavailable as e:
        state.semantic_error(e)
        return

    df = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "doc_id": corpus.doc_ids,
                       "judul": corpus.docs["title"].values})
    df["kategori"] = (corpus.docs["topic_category"].fillna("Tanpa kategori").astype(str).values
                      if "topic_category" in corpus.docs.columns else "Dokumen")
    top_cats = list(df["kategori"].value_counts().index)
    if len(top_cats) > len(ui.CATEGORY_COLORS):
        top_cats = top_cats[:len(ui.CATEGORY_COLORS)]
        df.loc[~df["kategori"].isin(top_cats), "kategori"] = "Lainnya"
        top_cats.append("Lainnya")
    colors = [*ui.CATEGORY_COLORS, "#8A8FA8"]

    fig = go.Figure()
    for i, cat in enumerate(top_cats):
        part = df[df["kategori"] == cat]
        color = "#8A8FA8" if cat == "Lainnya" else colors[i]
        fig.add_trace(go.Scatter(
            x=part.x, y=part.y, mode="markers", name=ui.esc(cat),
            marker=dict(size=9, color=color, symbol=SYMBOLS[i % len(SYMBOLS)],
                        line=dict(width=1, color=ui.CARD)),
            customdata=[[ui.esc(j), ui.esc(d)] for j, d in zip(part.judul, part.doc_id)],
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>"))

    if sem:
        qx, qy = pca.transform(search.encode_query(state.load_model(), query)[None, :])[0]
        pos = {d: i for i, d in enumerate(corpus.doc_ids)}
        for d, _, _ in sem[:5]:
            fig.add_trace(go.Scatter(x=[qx, xy[pos[d], 0]], y=[qy, xy[pos[d], 1]], mode="lines",
                                     line=dict(color="rgba(31,42,55,.45)", width=1, dash="dot"),
                                     hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=[qx], y=[qy], mode="markers+text", name="Query", text=["Query"],
                                 textposition="top center",
                                 marker=dict(size=19, color=ui.MUSTARD, symbol="star",
                                             line=dict(width=2, color=ui.INK)),
                                 hovertemplate="Posisi query<extra></extra>"))
    fig.update_xaxes(title="Komponen utama 1")
    fig.update_yaxes(title="Komponen utama 2")
    ui.chart(fig, 600)
    st.caption(f"PCA 2D menjelaskan {pca.explained_variance_ratio_.sum():.1%} variasi, jadi jarak di peta "
               "hanya perkiraan. Peringkat pencarian dihitung di ruang 768 dimensi memakai potongan "
               "terbaik, bukan dari posisi di peta. Garis putus-putus menuju Top-5 Semantic.")
    if sem:
        st.dataframe(pd.DataFrame([{"rank": i, "doc_id": d, "judul": corpus.docs.loc[d, "title"],
                                    "cosine": round(s, 4)} for i, (d, s, _) in enumerate(sem[:5], 1)]),
                     hide_index=True, width="stretch")
