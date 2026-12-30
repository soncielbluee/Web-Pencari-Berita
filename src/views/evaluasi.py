import plotly.graph_objects as go
import streamlit as st

import search
import state
import ui


def _chart(table, heading):
    fig = go.Figure()
    for m in table.index:
        fig.add_trace(go.Bar(name=m, x=list(table.columns), y=table.loc[m].values,
                             marker=dict(color=ui.METHOD_COLORS[m], cornerradius=4),
                             hovertemplate=m + " · %{x}: %{y:.3f}<extra></extra>"))
    fig.update_layout(title=heading, barmode="group", bargroupgap=0.08)
    fig.update_yaxes(range=[0, 1.05])
    ui.chart(fig)


def _download(label, df, name, index=True):
    st.download_button(label, df.to_csv(index=index).encode("utf-8-sig"), file_name=name,
                       mime="text/csv", on_click="ignore")


def _blank_sheet(corpus):
    with st.expander("Belum punya lembar penilaian? Buat lembar kosong"):
        st.write("Pooling Top-10 keempat metode untuk 15 query. Urutan diacak dan kolom `label` "
                 "dikosongkan. Isi dengan `1` (relevan) atau `0` (tidak relevan), lalu unggah di atas.")
        st.markdown("- **1**: pokok bahasan artikel menjawab query, atau ada bagian berarti "
                    "(definisi/subbagian) tentang query.\n- **0**: topik hanya disebut sekilas, "
                    "atau artikel membahas hal lain.")
        if st.button("Siapkan lembar kosong"):
            try:
                sheet = search.build_sheet(corpus, lambda m, q: state.rank(corpus, m, q),
                                           lambda q: state.semantic(corpus, q))
            except search.SemanticUnavailable as e:
                state.semantic_error(e)
                return
            _download(f"Unduh lembar_penilaian.csv ({len(sheet)} baris)", sheet,
                      "lembar_penilaian.csv", index=False)


def render():
    ui.title("Evaluasi", "Precision@5, Recall@5, MRR@10, dan MAP@10 dari penilaian manual.")
    corpus = state.get_corpus()
    up = st.file_uploader("Unggah lembar penilaian (CSV)", type="csv")
    source = up if up is not None else (search.SHEET_PATH if search.SHEET_PATH.exists() else None)
    _blank_sheet(corpus)
    if source is None:
        st.info("File `evaluation/lembar_penilaian.csv` tidak ditemukan. Unggah lembar yang sudah "
                "dinilai untuk melihat hasil evaluasi.")
        return
    st.caption(f"Sumber: {'file unggahan' if up is not None else 'evaluation/lembar_penilaian.csv'}")

    try:
        if up is not None:
            up.seek(0)
        sheet = search.read_sheet(source)
        labels, invalid = search.check_sheet(sheet)
    except Exception as e:  # noqa: BLE001
        st.error(f"Lembar penilaian tidak bisa dibaca: {e}")
        return
    if sheet.empty:
        st.warning("Lembar penilaian tidak berisi baris.")
        return
    if invalid:
        st.warning(f"**Belum bisa dievaluasi:** {invalid} dari {len(sheet)} baris belum berlabel 0/1. "
                   "Lengkapi lembar penilaian; tidak ada angka yang dihitung.")
        bad = sheet[~labels.isin([0, 1])]
        st.dataframe(bad[[c for c in ("query_id", "doc_id", "judul", "label") if c in bad.columns]].head(100),
                     hide_index=True, width="stretch")
        return

    unknown = set(sheet["doc_id"]) - set(corpus.doc_ids)
    if unknown:
        st.warning(f"{len(unknown)} doc_id pada lembar tidak ada di dataset saat ini. "
                   "Pastikan lembar dibuat dari dataset yang sama.")
    qrels = search.qrels_from_sheet(sheet, labels)
    if not any(qrels.values()):
        st.warning("Tidak ada satu pun dokumen berlabel 1 untuk Q01–Q15, jadi tidak ada yang bisa dihitung.")
        return
    try:
        per_query, rata, kelompok, kosong = search.evaluate(
            lambda m, q: state.rank(corpus, m, q), qrels)
    except search.SemanticUnavailable as e:
        state.semantic_error(e)
        return
    if kosong:
        st.info("Query tanpa dokumen relevan (dikeluarkan dari rata-rata): " + ", ".join(kosong))

    t1, t2, t3 = st.tabs(["Rata-rata", "Per kelompok", "Per query"])
    with t1:
        _chart(rata, "Perbandingan metode (seluruh query)")
        st.dataframe(rata.round(3), width="stretch")
        _download("Unduh hasil_rata_rata.csv", rata, "hasil_rata_rata.csv")
    with t2:
        for name in kelompok.index.get_level_values(0).unique():
            _chart(kelompok.loc[name].reindex(search.METHOD_NAMES), f"Kelompok: {name}")
        st.dataframe(kelompok.round(3), width="stretch")
        _download("Unduh hasil_per_kelompok.csv", kelompok, "hasil_per_kelompok.csv")
    with t3:
        metric = st.selectbox("Metrik", search.METRIC_COLS, index=3)
        pivot = per_query.pivot(index="query_id", columns="metode", values=metric)[search.METHOD_NAMES]
        fig = go.Figure(go.Heatmap(z=pivot.values, x=list(pivot.columns), y=list(pivot.index),
                                   zmin=0, zmax=1, colorscale=[[0, ui.CARD], [1, "#7FCBC6"]],
                                   xgap=2, ygap=2, texttemplate="%{z:.2f}",
                                   textfont=dict(color=ui.INK),
                                   hovertemplate="%{y} · %{x}: %{z:.3f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        ui.chart(fig, 520)
        st.dataframe(per_query.round(3), hide_index=True, width="stretch")
        _download("Unduh hasil_per_query.csv", per_query, "hasil_per_query.csv", index=False)
