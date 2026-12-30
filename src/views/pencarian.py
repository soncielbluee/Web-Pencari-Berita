import pandas as pd
import streamlit as st

import search
import state
import ui

EXAMPLES = [search.QUERIES[i][1] for i in (0, 6, 9, 11, 12, 14)]


def _run(query, method, k):
    """Callback: isi form sekaligus jalankan pencarian."""
    st.session_state.update(q_input=query, m_input=method, k_input=k)
    st.session_state["active"] = (query, method, k)


def _remember(item):
    history = [h for h in st.session_state.get("history", []) if h != item]
    st.session_state["history"] = [item, *history][:8]


def render():
    ui.title("Pencarian", "Ketik pertanyaan atau kata kunci, lalu pilih metode pencarian.")
    corpus = state.get_corpus()
    ss = st.session_state
    q, m, k = ss.get("active", ("", "Semantic", 5))
    ss.setdefault("q_input", q)
    ss.setdefault("m_input", m)
    ss.setdefault("k_input", k)

    with st.form("cari"):
        st.text_input("Query", key="q_input", placeholder="contoh: kendaraan tanpa sopir")
        c1, c2 = st.columns([3, 2])
        c1.radio("Metode", search.METHOD_NAMES, key="m_input", horizontal=True)
        c2.slider("Jumlah hasil", 5, 10, key="k_input")
        submitted = st.form_submit_button("Cari", type="primary")
    if submitted:
        ss["active"] = (ss.q_input.strip(), ss.m_input, ss.k_input)

    st.caption("Contoh query")
    with st.container(horizontal=True):
        for i, ex in enumerate(EXAMPLES):
            st.button(ex, key=f"ex{i}", on_click=_run, args=(ex, ss.m_input, ss.k_input))

    if ss.get("history"):
        with st.expander("Riwayat pencarian"):
            for i, (hq, hm, hk) in enumerate(ss["history"]):
                st.button(f"{hq}  ·  {hm}  ·  Top-{hk}", key=f"h{i}", on_click=_run, args=(hq, hm, hk))
            st.button("Hapus riwayat", on_click=lambda: ss.pop("history", None))

    if "active" not in ss:
        st.info("Masukkan query atau klik salah satu contoh untuk mulai.")
        return
    query, method, k = ss["active"]
    if not query:
        st.warning("Query masih kosong. Masukkan kata atau kalimat terlebih dahulu.")
        return

    best = None
    try:
        sem = state.semantic(corpus, query)
        best = {d: i for d, _, i in sem}
    except search.SemanticUnavailable as e:
        state.semantic_error(e)
        if method in ("Semantic", "Hybrid"):
            return
        sem = None
    result = search.rank(corpus, method, query, sem)[:k]

    if (submitted or ss.get("last") != ss["active"]):
        ss["last"] = ss["active"]
        if not ss.get("history") or ss["history"][0] != ss["active"]:
            _remember(ss["active"])
            st.rerun()

    if not result:
        st.info("Tidak ada dokumen yang memuat kata pada query. Coba kata lain atau metode Semantic.")
        return

    st.subheader(f"Top-{len(result)} · {method}")
    ui.score_note()
    stems = set(corpus.pre.preprocess(query))
    top = max(result[0][1], 1e-9)
    cards, rows = [], []
    for i, (d, s) in enumerate(result, 1):
        chunk = best[d] if best else search.lexical_chunk(corpus, d, query)
        snippet = corpus.chunk_text[chunk][:450]
        doc = corpus.docs.loc[d]
        cards.append(ui.result_card(i, d, doc["title"], s, max(0.0, min(100.0, 100 * s / top)),
                                    doc["url"], ui.highlight(snippet, stems, corpus.pre), 0.09 * (i - 1)))
        rows.append({"query": query, "metode": method, "rank": i, "doc_id": d, "judul": doc["title"],
                     "skor": s, "url": doc["url"], "cuplikan": snippet})
    st.html("".join(cards))
    st.caption(
        "Cuplikan adalah potongan dokumen yang vektornya paling dekat dengan vektor query. "
        "Kata yang disorot memiliki kata dasar yang sama dengan kata pada query."
        if best else "Model tidak tersedia: cuplikan dipilih dari potongan dengan kata query terbanyak.")
    st.download_button("Unduh hasil (CSV)", pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
                       file_name="hasil_pencarian.csv", mime="text/csv", on_click="ignore")
