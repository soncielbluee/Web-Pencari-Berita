from collections import Counter

import pandas as pd
import streamlit as st

import search
import state
import ui

CUSTOM = "Query sendiri (ketik bebas)"


def render():
    ui.title("Arena Perbandingan", "Top-5 keempat metode, berdampingan.")
    corpus = state.get_corpus()
    options = [f"{q} · {t}" for q, t, _ in search.QUERIES] + [CUSTOM]
    choice = st.selectbox("Pilih query (Q01–Q15) atau tulis sendiri", options)
    if choice == CUSTOM:
        query = st.text_input("Query sendiri", placeholder="contoh: mobil tanpa pengemudi").strip()
        if not query:
            st.info("Tulis query untuk mulai membandingkan.")
            return
    else:
        qid, query, kelompok = search.QUERIES[options.index(choice)]
        st.caption(f"Kelompok: {kelompok}")

    try:
        sem = state.semantic(corpus, query)
    except search.SemanticUnavailable as e:
        state.semantic_error(e)
        sem = None
    methods = search.METHOD_NAMES if sem else ["TF-IDF", "BM25"]
    tops = {m: search.rank(corpus, m, query, sem)[:5] for m in methods}
    seen = Counter(d for res in tops.values() for d, _ in res)

    st.html('<span class="chip hit2">muncul di 2 metode</span><span class="chip hit3">3 metode</span>'
            '<span class="chip hit4">4 metode</span>')
    for col, m in zip(st.columns(len(methods)), methods):
        cards = []
        for i, (d, s) in enumerate(tops[m], 1):
            cls = f"hit{seen[d]}" if seen[d] > 1 else ""
            tag = f" · {seen[d]} metode" if seen[d] > 1 else ""
            cards.append(f'<div class="box mini {cls}" style="animation-delay:{.07 * i:.2f}s">'
                         f'<b>{i}. {ui.esc(corpus.docs.loc[d, "title"])}</b><br>'
                         f'<span class="meta">{ui.esc(d)} · {s:.4f}{tag}</span></div>')
        with col:
            st.subheader(m)
            st.html("".join(cards) or '<div class="box mini">Tidak ada hasil: tidak ada dokumen '
                                      'yang memuat kata pada query.</div>')
    ui.score_note()
    if not sem:
        return

    st.subheader("Irisan BM25 dan Semantic")
    bm, se = [d for d, _ in tops["BM25"]], [d for d, _ in tops["Semantic"]]
    both = [d for d in bm if d in se]
    ui.stats([("Dokumen sama di Top-5", f"{len(both)}/5"),
              ("Hanya BM25", len(bm) - len(both)), ("Hanya Semantic", len(se) - len(both))])
    for label, ids in [("Keduanya", both), ("Hanya BM25", [d for d in bm if d not in se]),
                       ("Hanya Semantic", [d for d in se if d not in bm])]:
        chips = "".join(f'<span class="chip">{ui.esc(corpus.docs.loc[d, "title"])}</span>' for d in ids)
        st.html(f"<b>{label}:</b> {chips or '—'}")

    with st.expander("Irisan Top-5 untuk seluruh 15 query"):
        if st.checkbox("Hitung irisan Q01–Q15"):
            rows = []
            for qid, text, kel in search.QUERIES:
                s = state.semantic(corpus, text)
                a = {d for d, _ in search.rank(corpus, "BM25", text)[:5]}
                b = {d for d, _ in search.rank(corpus, "Semantic", text, s)[:5]}
                rows.append({"query_id": qid, "query": text, "kelompok": kel, "irisan (dari 5)": len(a & b)})
            st.dataframe(pd.DataFrame(rows).sort_values("irisan (dari 5)", kind="stable"),
                         hide_index=True, width="stretch")
