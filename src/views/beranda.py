import plotly.graph_objects as go
import streamlit as st

import state
import ui


def render():
    ui.hero()
    corpus = state.get_corpus()
    words = corpus.docs["content"].str.split().str.len()
    ui.stats([
        ("Jumlah dokumen", f"{len(corpus.docs):,}".replace(",", ".")),
        ("Vocabulary", f"{len(corpus.index.postings):,}".replace(",", ".")),
        ("Potongan (chunk)", f"{len(corpus.chunk_input):,}".replace(",", ".")),
        ("Rata-rata kata per dokumen", f"{words.mean():.0f}"),
        ("Rata-rata token terindeks (avgdl)", f"{corpus.index.avgdl:.1f}"),
    ])

    st.subheader("Kategori topik")
    if "topic_category" in corpus.docs.columns:
        counts = corpus.docs["topic_category"].fillna("Tanpa kategori").value_counts().sort_values()
        fig = go.Figure(go.Bar(
            x=counts.values, y=[str(c) for c in counts.index], orientation="h",
            marker=dict(color=ui.TEAL, cornerradius=4), text=counts.values, textposition="outside",
            cliponaxis=False, hovertemplate="%{y}: %{x} dokumen<extra></extra>"))
        fig.update_xaxes(title="Jumlah dokumen")
        fig.update_yaxes(automargin=True, type="category")
        ui.chart(fig, height=max(280, 34 * len(counts) + 90))
    else:
        st.info("Kolom `topic_category` tidak ada di dataset, sehingga grafik kategori dilewati.")

    with st.expander("Ringkasan pembersihan data dan panjang dokumen"):
        s = corpus.stats
        ui.stats([("Baris awal", s["awal"]), ("Setelah hapus kosong", s["setelah_hapus_kosong"]),
                  ("Setelah hapus duplikat", s["setelah_hapus_duplikat"]),
                  ("Setelah hapus tanpa token", s["setelah_hapus_tanpa_token"])])
        st.write(f"Panjang dokumen (kata): min {words.min()}, median {words.median():.0f}, "
                 f"rata-rata {words.mean():.0f}, maks {words.max()}.")
